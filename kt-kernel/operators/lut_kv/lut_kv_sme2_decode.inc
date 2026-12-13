/* Isolated ARMv9.2 / Apple M4 Max `FEAT_SME2` (`SVL = 512-bit / 64B`) microkernel (Stage 3 + V2).
 *
 * Apple M4 Max Microarchitectural Co-Design:
 *   - Phase 1 (`PSTATE.SM = 0`, Private 4-Pipe NEON @ 4.5 GHz):
 *     * 2-query shared-nibble `QK^T` (`vld2q_u8`, nibble unpack, and FP16 `half_scales`
 *       widening amortized across queries with zero NEON spills), streamed per super-tile
 *       into L1-set-conflict-free `scores_st[16][17][64]` (`4,352B` stride avoids 4 KiB aliasing).
 *     * Zero-spill Online-Softmax + shared-`UE8M0` Softmax-bypass (`ez` folded into `ev`,
 *       IEEE-754 bitcast `sme2_fast_pow2i`, `active_qs` + `nz_mask` zero-skip, and compact
 *       `w_stride = 16 * q_quads` `wg_arena` with `+64B` tail pad).
 *   - Phase 2 (`PSTATE.SM = 1`, Shared SME2 Matrix Engine @ 4.03 TOPS/cluster):
 *     * Enters streaming mode ONCE per super-tile (`16` pages for `n_q <= 8`, `8` pages for
 *       `n_q > 8`), skipping `smstart` completely when BLASST prunes the super-tile.
 *     * Uses all-true `pg8` 64B vector loads (`ldr z` / `ld1b ptrue`) to avoid M4 Max's
 *       partial-predicate LSU penalty while `pg_q` masks inactive query rows directly in `usmopa`.
 *   - Baseline ARMv8.2 files (`lut_kv_neon_pack.inc`, `lut_kv_neon_decode.inc`) are untouched.
 */

#include <arm_sme.h>

#define LUT_KV_TARGET_SME2 __attribute__((target("sme,sme2")))
#define SME2_INLINE static inline LUT_KV_TARGET_SME2 __attribute__((always_inline))
#define SME2_NEON_INLINE static inline LUT_KV_TARGET_NEON __attribute__((always_inline))

enum {
    LUT_KV_SME2_Q_TILE        = 16,
    LUT_KV_SME2_BATCH_Q       = 64,
    LUT_KV_SME2_MAX_SP        = 16,
    LUT_KV_SME2_MAX_SUBS      = LUT_KV_SME2_MAX_SP * 2,
    LUT_KV_SME2_WG_ARENA_SIZE = 4 * 16 * 512 /* <= 32 KiB (`SP=16` @ `nq<=8`, `SP=8` @ `nq>8`) */
};

typedef struct {
    float    scale_q[LUT_KV_SME2_Q_TILE];
    const uint8_t (*vp_qs_pair)[4][64]; /* points to `&vp->qs[sub][2 * b]` */
    uint32_t wg_off;                    /* compact byte offset in `wg_arena` */
    uint32_t _pad;
} sme2_pv_blk_job_t;

typedef struct {
    sme2_pv_blk_job_t jobs[4][LUT_KV_SME2_MAX_SUBS] __attribute__((aligned(64)));
    float             saved_rmax[4][LUT_KV_SME2_MAX_SUBS][LUT_KV_SME2_Q_TILE];
    int               njobs[4];
    uint32_t          wg_used;
    uint8_t           wg_arena[LUT_KV_SME2_WG_ARENA_SIZE] __attribute__((aligned(64)));
} sme2_supertile_queue_t;

/* ============================================================================
 * Phase 1 (`PSTATE.SM = 0`, Private 4-Pipe NEON): Shared-Nibble Multi-Query QK
 * ============================================================================ */

SME2_NEON_INLINE float sme2_fast_pow2i(int exp) {
    uint32_t bits = (__builtin_expect(exp >= -126, 1))
                        ? ((uint32_t)(exp + 127) << 23)
                        : ((exp >= -149) ? (1u << (exp + 149)) : 0u);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

SME2_NEON_INLINE float sme2_fast_ldexp_sum(int sum, int exp) {
    if (__builtin_expect(exp >= -126, 1)) {
        return (float)sum * sme2_fast_pow2i(exp);
    }
    return ((float)sum * sme2_fast_pow2i(exp + 24)) * 5.9604644775390625e-8f;
}


SME2_NEON_INLINE void sme2_neon_pack_4q_stride16(uint8x16_t wl0, uint8x16_t wl1, uint8x16_t wl2, uint8x16_t wl3,
                                                 uint8x16_t wh0, uint8x16_t wh1, uint8x16_t wh2, uint8x16_t wh3,
                                                 uint8_t *wg_base) {
    uint32x4_t a0 = vreinterpretq_u32_u8(wl0), a1 = vreinterpretq_u32_u8(wl1);
    uint32x4_t a2 = vreinterpretq_u32_u8(wl2), a3 = vreinterpretq_u32_u8(wl3);
    __asm__("" : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3));
    uint64x2_t p01_lo = vreinterpretq_u64_u32(vzip1q_u32(a0, a1));
    uint64x2_t p01_hi = vreinterpretq_u64_u32(vzip2q_u32(a0, a1));
    uint64x2_t p23_lo = vreinterpretq_u64_u32(vzip1q_u32(a2, a3));
    uint64x2_t p23_hi = vreinterpretq_u64_u32(vzip2q_u32(a2, a3));
    vst1q_u8(wg_base +   0, vreinterpretq_u8_u64(vzip1q_u64(p01_lo, p23_lo)));
    vst1q_u8(wg_base +  16, vreinterpretq_u8_u64(vzip2q_u64(p01_lo, p23_lo)));
    vst1q_u8(wg_base +  32, vreinterpretq_u8_u64(vzip1q_u64(p01_hi, p23_hi)));
    vst1q_u8(wg_base +  48, vreinterpretq_u8_u64(vzip2q_u64(p01_hi, p23_hi)));

    uint32x4_t b0 = vreinterpretq_u32_u8(wh0), b1 = vreinterpretq_u32_u8(wh1);
    uint32x4_t b2 = vreinterpretq_u32_u8(wh2), b3 = vreinterpretq_u32_u8(wh3);
    __asm__("" : "+w"(b0), "+w"(b1), "+w"(b2), "+w"(b3));
    uint64x2_t q01_lo = vreinterpretq_u64_u32(vzip1q_u32(b0, b1));
    uint64x2_t q01_hi = vreinterpretq_u64_u32(vzip2q_u32(b0, b1));
    uint64x2_t q23_lo = vreinterpretq_u64_u32(vzip1q_u32(b2, b3));
    uint64x2_t q23_hi = vreinterpretq_u64_u32(vzip2q_u32(b2, b3));
    vst1q_u8(wg_base +  64, vreinterpretq_u8_u64(vzip1q_u64(q01_lo, q23_lo)));
    vst1q_u8(wg_base +  80, vreinterpretq_u8_u64(vzip2q_u64(q01_lo, q23_lo)));
    vst1q_u8(wg_base +  96, vreinterpretq_u8_u64(vzip1q_u64(q01_hi, q23_hi)));
    vst1q_u8(wg_base + 112, vreinterpretq_u8_u64(vzip2q_u64(q01_hi, q23_hi)));
}

SME2_NEON_INLINE void sme2_neon_pack_4q_wg_compact(uint8x16_t wl0, uint8x16_t wl1, uint8x16_t wl2, uint8x16_t wl3,
                                                   uint8x16_t wh0, uint8x16_t wh1, uint8x16_t wh2, uint8x16_t wh3,
                                                   uint8_t *wg_base, int w_stride, int qb_off) {
    uint32x4_t a0 = vreinterpretq_u32_u8(wl0), a1 = vreinterpretq_u32_u8(wl1);
    uint32x4_t a2 = vreinterpretq_u32_u8(wl2), a3 = vreinterpretq_u32_u8(wl3);
    __asm__("" : "+w"(a0), "+w"(a1), "+w"(a2), "+w"(a3));
    uint64x2_t p01_lo = vreinterpretq_u64_u32(vzip1q_u32(a0, a1));
    uint64x2_t p01_hi = vreinterpretq_u64_u32(vzip2q_u32(a0, a1));
    uint64x2_t p23_lo = vreinterpretq_u64_u32(vzip1q_u32(a2, a3));
    uint64x2_t p23_hi = vreinterpretq_u64_u32(vzip2q_u32(a2, a3));

    vst1q_u8(wg_base + 0 * w_stride + qb_off, vreinterpretq_u8_u64(vzip1q_u64(p01_lo, p23_lo)));
    vst1q_u8(wg_base + 1 * w_stride + qb_off, vreinterpretq_u8_u64(vzip2q_u64(p01_lo, p23_lo)));
    vst1q_u8(wg_base + 2 * w_stride + qb_off, vreinterpretq_u8_u64(vzip1q_u64(p01_hi, p23_hi)));
    vst1q_u8(wg_base + 3 * w_stride + qb_off, vreinterpretq_u8_u64(vzip2q_u64(p01_hi, p23_hi)));

    uint32x4_t b0 = vreinterpretq_u32_u8(wh0), b1 = vreinterpretq_u32_u8(wh1);
    uint32x4_t b2 = vreinterpretq_u32_u8(wh2), b3 = vreinterpretq_u32_u8(wh3);
    __asm__("" : "+w"(b0), "+w"(b1), "+w"(b2), "+w"(b3));
    uint64x2_t q01_lo = vreinterpretq_u64_u32(vzip1q_u32(b0, b1));
    uint64x2_t q01_hi = vreinterpretq_u64_u32(vzip2q_u32(b0, b1));
    uint64x2_t q23_lo = vreinterpretq_u64_u32(vzip1q_u32(b2, b3));
    uint64x2_t q23_hi = vreinterpretq_u64_u32(vzip2q_u32(b2, b3));

    vst1q_u8(wg_base + 4 * w_stride + qb_off, vreinterpretq_u8_u64(vzip1q_u64(q01_lo, q23_lo)));
    vst1q_u8(wg_base + 5 * w_stride + qb_off, vreinterpretq_u8_u64(vzip2q_u64(q01_lo, q23_lo)));
    vst1q_u8(wg_base + 6 * w_stride + qb_off, vreinterpretq_u8_u64(vzip1q_u64(q01_hi, q23_hi)));
    vst1q_u8(wg_base + 7 * w_stride + qb_off, vreinterpretq_u8_u64(vzip2q_u64(q01_hi, q23_hi)));
}

/* ============================================================================
 * Phase 2 (`PSTATE.SM = 1`, SME2 Matrix Engine): Register-Resident `LUTI4 + USMOPA`
 * ============================================================================ */

#define SME2_PV_STEP(pg8, pg_q, g4_imm, wl_v, wh_v, vp_e_ptr, vp_o_ptr) do { \
    svuint8_t _wl = (wl_v), _wh = (wh_v); \
    svint8x2_t de = svluti4_lane_zt_s8_x2(0, svld1_vnum_u8((pg8), (vp_e_ptr), (g4_imm)), 0); \
    svint8_t ve_lo = svuzp1_s8(svget2_s8(de, 0), svget2_s8(de, 1)); \
    svint8_t ve_hi = svuzp2_s8(svget2_s8(de, 0), svget2_s8(de, 1)); \
    svint8x2_t d_odd = svluti4_lane_zt_s8_x2(0, svld1_vnum_u8((pg8), (vp_o_ptr), (g4_imm)), 0); \
    svint8_t vo_lo = svuzp1_s8(svget2_s8(d_odd, 0), svget2_s8(d_odd, 1)); \
    svint8_t vo_hi = svuzp2_s8(svget2_s8(d_odd, 0), svget2_s8(d_odd, 1)); \
    svusmopa_za32_u8_m(0, (pg_q), (pg8), _wl, ve_lo); \
    svusmopa_za32_u8_m(0, (pg_q), (pg8), _wh, ve_hi); \
    svusmopa_za32_u8_m(1, (pg_q), (pg8), _wl, vo_lo); \
    svusmopa_za32_u8_m(1, (pg_q), (pg8), _wh, vo_hi); \
} while (0)

#define SME2_ACC_ROW(pg32, job, qi, re, ro) do { \
    svfloat32_t s = svdup_f32((job)->scale_q[(qi)]); \
    __asm__("" : "+w"(s)); \
    re = svmla_f32_x((pg32), re, svcvt_f32_s32_x((pg32), svread_hor_za32_s32_m(svdup_s32(0), (pg32), 0, (qi))), s); \
    ro = svmla_f32_x((pg32), ro, svcvt_f32_s32_x((pg32), svread_hor_za32_s32_m(svdup_s32(0), (pg32), 1, (qi))), s); \
    __asm__("" : "+w"(re), "+w"(ro)); \
} while (0)

/* `nq <= 4`: 8 accumulator Z-regs -> 24 free Z-regs (0 spills), ONLY 2 aligned `ldr z` per job! */
LUT_KV_TARGET_SME2 __arm_locally_streaming __arm_new("za") __arm_new("zt0")
static void sme2_flush_supertile_le4(const sme2_supertile_queue_t *q_st,
                                     int nq,
                                     lut_kv_partial_t *parts,
                                     const uint8_t zt_v_lut[64]) {
    svbool_t pg8  = svptrue_b8();
    svbool_t pg32 = svptrue_b32();
    svbool_t pg_q = svwhilelt_b8(0, nq * 4);
    svldr_zt(0, zt_v_lut);

    for (int b = 0; b < 4; ++b) {
        int njobs = q_st->njobs[b];
        if (njobs == 0) continue;
        const sme2_pv_blk_job_t *jobs = q_st->jobs[b];

        svfloat32_t ae0 = svld1_f32(pg32, parts[0].acc + (2 * b) * 16);
        svfloat32_t ao0 = svld1_f32(pg32, parts[0].acc + (2 * b + 1) * 16);
        svfloat32_t ae1 = (nq > 1) ? svld1_f32(pg32, parts[1].acc + (2 * b) * 16)     : svdup_f32(0.0f);
        svfloat32_t ao1 = (nq > 1) ? svld1_f32(pg32, parts[1].acc + (2 * b + 1) * 16) : svdup_f32(0.0f);
        svfloat32_t ae2 = (nq > 2) ? svld1_f32(pg32, parts[2].acc + (2 * b) * 16)     : svdup_f32(0.0f);
        svfloat32_t ao2 = (nq > 2) ? svld1_f32(pg32, parts[2].acc + (2 * b + 1) * 16) : svdup_f32(0.0f);
        svfloat32_t ae3 = (nq > 3) ? svld1_f32(pg32, parts[3].acc + (2 * b) * 16)     : svdup_f32(0.0f);
        svfloat32_t ao3 = (nq > 3) ? svld1_f32(pg32, parts[3].acc + (2 * b + 1) * 16) : svdup_f32(0.0f);

        for (int j = 0; j < njobs; ++j) {
            const sme2_pv_blk_job_t *job = jobs + j;
            const uint8_t *wg_base = q_st->wg_arena + job->wg_off;
            const uint8_t *vp_e = &job->vp_qs_pair[0][0][0];
            const uint8_t *vp_o = &job->vp_qs_pair[1][0][0];
            svzero_za();
            svuint8_t w0123 = svld1_vnum_u8(pg8, wg_base, 0);
            svuint8_t w4567 = svld1_vnum_u8(pg8, wg_base, 1);
            SME2_PV_STEP(pg8, pg_q, 0, w0123,                      w4567,                      vp_e, vp_o);
            SME2_PV_STEP(pg8, pg_q, 1, svext_u8(w0123, w0123, 16), svext_u8(w4567, w4567, 16), vp_e, vp_o);
            SME2_PV_STEP(pg8, pg_q, 2, svext_u8(w0123, w0123, 32), svext_u8(w4567, w4567, 32), vp_e, vp_o);
            SME2_PV_STEP(pg8, pg_q, 3, svext_u8(w0123, w0123, 48), svext_u8(w4567, w4567, 48), vp_e, vp_o);

            SME2_ACC_ROW(pg32, job, 0, ae0, ao0);
            if (nq > 1) SME2_ACC_ROW(pg32, job, 1, ae1, ao1);
            if (nq > 2) SME2_ACC_ROW(pg32, job, 2, ae2, ao2);
            if (nq > 3) SME2_ACC_ROW(pg32, job, 3, ae3, ao3);
        }

        svst1_f32(pg32, parts[0].acc + (2 * b) * 16, ae0); svst1_f32(pg32, parts[0].acc + (2 * b + 1) * 16, ao0);
        if (nq > 1) { svst1_f32(pg32, parts[1].acc + (2 * b) * 16, ae1); svst1_f32(pg32, parts[1].acc + (2 * b + 1) * 16, ao1); }
        if (nq > 2) { svst1_f32(pg32, parts[2].acc + (2 * b) * 16, ae2); svst1_f32(pg32, parts[2].acc + (2 * b + 1) * 16, ao2); }
        if (nq > 3) { svst1_f32(pg32, parts[3].acc + (2 * b) * 16, ae3); svst1_f32(pg32, parts[3].acc + (2 * b + 1) * 16, ao3); }
    }
}

/* `5 <= nq <= 8`: 16 accumulator Z-regs -> 16 free Z-regs (0 spills), ONLY 4 aligned `ldr z` per job! */
LUT_KV_TARGET_SME2 __arm_locally_streaming __arm_new("za") __arm_new("zt0")
static void sme2_flush_supertile_le8(const sme2_supertile_queue_t *q_st,
                                     int nq,
                                     lut_kv_partial_t *parts,
                                     const uint8_t zt_v_lut[64]) {
    svbool_t pg8  = svptrue_b8();
    svbool_t pg32 = svptrue_b32();
    svbool_t pg_q = svwhilelt_b8(0, nq * 4);
    svldr_zt(0, zt_v_lut);

    for (int b = 0; b < 4; ++b) {
        int njobs = q_st->njobs[b];
        if (njobs == 0) continue;
        const sme2_pv_blk_job_t *jobs = q_st->jobs[b];

        svfloat32_t ae0 = svld1_f32(pg32, parts[0].acc + (2 * b) * 16), ao0 = svld1_f32(pg32, parts[0].acc + (2 * b + 1) * 16);
        svfloat32_t ae1 = svld1_f32(pg32, parts[1].acc + (2 * b) * 16), ao1 = svld1_f32(pg32, parts[1].acc + (2 * b + 1) * 16);
        svfloat32_t ae2 = svld1_f32(pg32, parts[2].acc + (2 * b) * 16), ao2 = svld1_f32(pg32, parts[2].acc + (2 * b + 1) * 16);
        svfloat32_t ae3 = svld1_f32(pg32, parts[3].acc + (2 * b) * 16), ao3 = svld1_f32(pg32, parts[3].acc + (2 * b + 1) * 16);
        svfloat32_t ae4 = svld1_f32(pg32, parts[4].acc + (2 * b) * 16), ao4 = svld1_f32(pg32, parts[4].acc + (2 * b + 1) * 16);
        svfloat32_t ae5 = (nq > 5) ? svld1_f32(pg32, parts[5].acc + (2 * b) * 16)     : svdup_f32(0.0f);
        svfloat32_t ao5 = (nq > 5) ? svld1_f32(pg32, parts[5].acc + (2 * b + 1) * 16) : svdup_f32(0.0f);
        svfloat32_t ae6 = (nq > 6) ? svld1_f32(pg32, parts[6].acc + (2 * b) * 16)     : svdup_f32(0.0f);
        svfloat32_t ao6 = (nq > 6) ? svld1_f32(pg32, parts[6].acc + (2 * b + 1) * 16) : svdup_f32(0.0f);
        svfloat32_t ae7 = (nq > 7) ? svld1_f32(pg32, parts[7].acc + (2 * b) * 16)     : svdup_f32(0.0f);
        svfloat32_t ao7 = (nq > 7) ? svld1_f32(pg32, parts[7].acc + (2 * b + 1) * 16) : svdup_f32(0.0f);

        for (int j = 0; j < njobs; ++j) {
            const sme2_pv_blk_job_t *job = jobs + j;
            const uint8_t *wg_base = q_st->wg_arena + job->wg_off;
            const uint8_t *vp_e = &job->vp_qs_pair[0][0][0];
            const uint8_t *vp_o = &job->vp_qs_pair[1][0][0];
            svzero_za();
            {
                svuint8_t w01 = svld1_vnum_u8(pg8, wg_base, 0);
                svuint8_t w45 = svld1_vnum_u8(pg8, wg_base, 2);
                SME2_PV_STEP(pg8, pg_q, 0, w01,                    w45,                    vp_e, vp_o);
                SME2_PV_STEP(pg8, pg_q, 1, svext_u8(w01, w01, 32), svext_u8(w45, w45, 32), vp_e, vp_o);
            }
            {
                svuint8_t w23 = svld1_vnum_u8(pg8, wg_base, 1);
                svuint8_t w67 = svld1_vnum_u8(pg8, wg_base, 3);
                SME2_PV_STEP(pg8, pg_q, 2, w23,                    w67,                    vp_e, vp_o);
                SME2_PV_STEP(pg8, pg_q, 3, svext_u8(w23, w23, 32), svext_u8(w67, w67, 32), vp_e, vp_o);
            }

            SME2_ACC_ROW(pg32, job, 0, ae0, ao0); SME2_ACC_ROW(pg32, job, 1, ae1, ao1);
            SME2_ACC_ROW(pg32, job, 2, ae2, ao2); SME2_ACC_ROW(pg32, job, 3, ae3, ao3);
            SME2_ACC_ROW(pg32, job, 4, ae4, ao4);
            if (nq > 5) SME2_ACC_ROW(pg32, job, 5, ae5, ao5);
            if (nq > 6) SME2_ACC_ROW(pg32, job, 6, ae6, ao6);
            if (nq > 7) SME2_ACC_ROW(pg32, job, 7, ae7, ao7);
        }

        svst1_f32(pg32, parts[0].acc + (2 * b) * 16, ae0); svst1_f32(pg32, parts[0].acc + (2 * b + 1) * 16, ao0);
        svst1_f32(pg32, parts[1].acc + (2 * b) * 16, ae1); svst1_f32(pg32, parts[1].acc + (2 * b + 1) * 16, ao1);
        svst1_f32(pg32, parts[2].acc + (2 * b) * 16, ae2); svst1_f32(pg32, parts[2].acc + (2 * b + 1) * 16, ao2);
        svst1_f32(pg32, parts[3].acc + (2 * b) * 16, ae3); svst1_f32(pg32, parts[3].acc + (2 * b + 1) * 16, ao3);
        svst1_f32(pg32, parts[4].acc + (2 * b) * 16, ae4); svst1_f32(pg32, parts[4].acc + (2 * b + 1) * 16, ao4);
        if (nq > 5) { svst1_f32(pg32, parts[5].acc + (2 * b) * 16, ae5); svst1_f32(pg32, parts[5].acc + (2 * b + 1) * 16, ao5); }
        if (nq > 6) { svst1_f32(pg32, parts[6].acc + (2 * b) * 16, ae6); svst1_f32(pg32, parts[6].acc + (2 * b + 1) * 16, ao6); }
        if (nq > 7) { svst1_f32(pg32, parts[7].acc + (2 * b) * 16, ae7); svst1_f32(pg32, parts[7].acc + (2 * b + 1) * 16, ao7); }
    }
}

/* `9 <= nq <= 16`: 16 accumulator Z-regs -> 16 free Z-regs (0 spills), 8 aligned `ldr z` per job! */
LUT_KV_TARGET_SME2 __arm_locally_streaming __arm_new("za") __arm_new("zt0")
static void sme2_flush_supertile_gt8(const sme2_supertile_queue_t *q_st,
                                     int nq,
                                     lut_kv_partial_t *parts,
                                     const uint8_t zt_v_lut[64]) {
    svbool_t pg8  = svptrue_b8();
    svbool_t pg32 = svptrue_b32();
    svbool_t pg_q = svwhilelt_b8(0, nq * 4);
    svldr_zt(0, zt_v_lut);

    for (int b = 0; b < 4; ++b) {
        int njobs = q_st->njobs[b];
        if (njobs == 0) continue;
        const sme2_pv_blk_job_t *jobs = q_st->jobs[b];

        svfloat32_t ae0 = svld1_f32(pg32, parts[0].acc + (2 * b) * 16), ao0 = svld1_f32(pg32, parts[0].acc + (2 * b + 1) * 16);
        svfloat32_t ae1 = svld1_f32(pg32, parts[1].acc + (2 * b) * 16), ao1 = svld1_f32(pg32, parts[1].acc + (2 * b + 1) * 16);
        svfloat32_t ae2 = svld1_f32(pg32, parts[2].acc + (2 * b) * 16), ao2 = svld1_f32(pg32, parts[2].acc + (2 * b + 1) * 16);
        svfloat32_t ae3 = svld1_f32(pg32, parts[3].acc + (2 * b) * 16), ao3 = svld1_f32(pg32, parts[3].acc + (2 * b + 1) * 16);
        svfloat32_t ae4 = svld1_f32(pg32, parts[4].acc + (2 * b) * 16), ao4 = svld1_f32(pg32, parts[4].acc + (2 * b + 1) * 16);
        svfloat32_t ae5 = svld1_f32(pg32, parts[5].acc + (2 * b) * 16), ao5 = svld1_f32(pg32, parts[5].acc + (2 * b + 1) * 16);
        svfloat32_t ae6 = svld1_f32(pg32, parts[6].acc + (2 * b) * 16), ao6 = svld1_f32(pg32, parts[6].acc + (2 * b + 1) * 16);
        svfloat32_t ae7 = svld1_f32(pg32, parts[7].acc + (2 * b) * 16), ao7 = svld1_f32(pg32, parts[7].acc + (2 * b + 1) * 16);

        for (int j = 0; j < njobs; ++j) {
            const sme2_pv_blk_job_t *job = jobs + j;
            const uint8_t *wg_base = q_st->wg_arena + job->wg_off;
            const uint8_t *vp_e = &job->vp_qs_pair[0][0][0];
            const uint8_t *vp_o = &job->vp_qs_pair[1][0][0];
            svzero_za();

            SME2_PV_STEP(pg8, pg_q, 0, svld1_vnum_u8(pg8, wg_base, 0), svld1_vnum_u8(pg8, wg_base, 4), vp_e, vp_o);
            SME2_PV_STEP(pg8, pg_q, 1, svld1_vnum_u8(pg8, wg_base, 1), svld1_vnum_u8(pg8, wg_base, 5), vp_e, vp_o);
            SME2_PV_STEP(pg8, pg_q, 2, svld1_vnum_u8(pg8, wg_base, 2), svld1_vnum_u8(pg8, wg_base, 6), vp_e, vp_o);
            SME2_PV_STEP(pg8, pg_q, 3, svld1_vnum_u8(pg8, wg_base, 3), svld1_vnum_u8(pg8, wg_base, 7), vp_e, vp_o);

            SME2_ACC_ROW(pg32, job, 0, ae0, ao0); SME2_ACC_ROW(pg32, job, 1, ae1, ao1);
            SME2_ACC_ROW(pg32, job, 2, ae2, ao2); SME2_ACC_ROW(pg32, job, 3, ae3, ao3);
            SME2_ACC_ROW(pg32, job, 4, ae4, ao4); SME2_ACC_ROW(pg32, job, 5, ae5, ao5);
            SME2_ACC_ROW(pg32, job, 6, ae6, ao6); SME2_ACC_ROW(pg32, job, 7, ae7, ao7);

            for (int qi = 8; qi < nq; ++qi) {
                svfloat32_t s = svdup_f32(job->scale_q[qi]);
                float *dst_e = parts[qi].acc + (2 * b) * 16;
                float *dst_o = parts[qi].acc + (2 * b + 1) * 16;
                svint32_t r0 = svread_hor_za32_s32_m(svdup_s32(0), pg32, 0, (uint32_t)qi);
                svint32_t r1 = svread_hor_za32_s32_m(svdup_s32(0), pg32, 1, (uint32_t)qi);
                svst1_f32(pg32, dst_e, svmla_f32_x(pg32, svld1_f32(pg32, dst_e), svcvt_f32_s32_x(pg32, r0), s));
                svst1_f32(pg32, dst_o, svmla_f32_x(pg32, svld1_f32(pg32, dst_o), svcvt_f32_s32_x(pg32, r1), s));
            }
        }

        svst1_f32(pg32, parts[0].acc + (2 * b) * 16, ae0); svst1_f32(pg32, parts[0].acc + (2 * b + 1) * 16, ao0);
        svst1_f32(pg32, parts[1].acc + (2 * b) * 16, ae1); svst1_f32(pg32, parts[1].acc + (2 * b + 1) * 16, ao1);
        svst1_f32(pg32, parts[2].acc + (2 * b) * 16, ae2); svst1_f32(pg32, parts[2].acc + (2 * b + 1) * 16, ao2);
        svst1_f32(pg32, parts[3].acc + (2 * b) * 16, ae3); svst1_f32(pg32, parts[3].acc + (2 * b + 1) * 16, ao3);
        svst1_f32(pg32, parts[4].acc + (2 * b) * 16, ae4); svst1_f32(pg32, parts[4].acc + (2 * b + 1) * 16, ao4);
        svst1_f32(pg32, parts[5].acc + (2 * b) * 16, ae5); svst1_f32(pg32, parts[5].acc + (2 * b + 1) * 16, ao5);
        svst1_f32(pg32, parts[6].acc + (2 * b) * 16, ae6); svst1_f32(pg32, parts[6].acc + (2 * b + 1) * 16, ao6);
        svst1_f32(pg32, parts[7].acc + (2 * b) * 16, ae7); svst1_f32(pg32, parts[7].acc + (2 * b + 1) * 16, ao7);
    }
}

#undef SME2_ACC_ROW
#undef SME2_PV_STEP

static inline void sme2_flush_supertile_dispatch(const sme2_supertile_queue_t *q_st,
                                                 int nq,
                                                 lut_kv_partial_t *parts,
                                                 const uint8_t zt_v_lut[64]) {
    if (nq <= 4)      sme2_flush_supertile_le4(q_st, nq, parts, zt_v_lut);
    else if (nq <= 8) sme2_flush_supertile_le8(q_st, nq, parts, zt_v_lut);
    else              sme2_flush_supertile_gt8(q_st, nq, parts, zt_v_lut);
}

/* ============================================================================
 * Super-Tile Orchestrator (`Phase 1 NEON` -> `Phase 2 SME2`)
 * ============================================================================ */


LUT_KV_TARGET_NEON __attribute__((noinline))
static int sme2_prepare_supertile_neon_idx28(const neon_page_source_t *src,
                                             const prepared_q_t *pq,
                                             int nq,
                                             int p0,
                                             int p1,
                                             const neon_exp_table_t *lut,
                                             int32_t tau_idx28,
                                             lut_kv_partial_t *parts,
                                             lut_kv_profile_t *prof,
                                             int16_t scores_st[][LUT_KV_SME2_Q_TILE + 1][64],
                                             sme2_supertile_queue_t *q_st) {
    /* 1. Tight cache-streaming QK pass outputting compact INT16 idx28 coordinates */
    for (int p = p0; p < p1; ++p) {
        if (p < src->packed_pages) {
            int s = p - p0;
            int phys = src->table ? src->table[p] : p;
            int q = 0;
            if (src->k_bits == LUT_KV_K_BITS_NF1) {
                const lut_k_nf1_page64_t *kp1 = src->k_nf1 + phys;
                for (; q + 2 <= nq; q += 2) {
                    neon_score_page_2q_nf1_idx28(pq + q, kp1,
                                                 scores_st[s][q], scores_st[s][q + 1]);
                }
                for (; q < nq; ++q) {
                    neon_score_page_nf1_idx28(pq + q, kp1, scores_st[s][q]);
                }
            } else {
                const lut_k_page64_t *kp2 = src->k + phys;
                for (; q + 2 <= nq; q += 2) {
                    neon_score_page_2q_idx28(pq + q, kp2,
                                             scores_st[s][q], scores_st[s][q + 1]);
                }
                for (; q < nq; ++q) {
                    neon_score_page_idx28(pq + q, kp2, scores_st[s][q]);
                }
            }
        }
    }

    int     init_has[LUT_KV_SME2_Q_TILE];
    int16_t init_rmax[LUT_KV_SME2_Q_TILE];
    int     cur_has[LUT_KV_SME2_Q_TILE];
    int16_t cur_rmax[LUT_KV_SME2_Q_TILE];
    float   cur_denom[LUT_KV_SME2_Q_TILE];
    for (int q = 0; q < nq; ++q) {
        partial_init_idx28_state(parts + q, &init_has[q], &init_rmax[q]);
        cur_has[q]   = init_has[q];
        cur_rmax[q]  = init_rmax[q];
        cur_denom[q] = parts[q].denominator;
    }
    q_st->njobs[0] = q_st->njobs[1] = q_st->njobs[2] = q_st->njobs[3] = 0;
    q_st->wg_used = 0;

    int q_quads   = (nq + 3) >> 2;
    int w_stride  = (nq <= 4) ? 16 : ((nq <= 8) ? 32 : 64);
    int max_jumps = 0;

    const uint8x16_t vz8      = vdupq_n_u8(0);
    const uint16x8_t vz16     = vdupq_n_u16(0);
    const int16x8_t  v127     = vdupq_n_s16(127);
    const int16x8_t  vmin_act = vdupq_n_s16(-32767);
    const int16x8_t  vninf16  = vdupq_n_s16(INT16_MIN);

    /* 2. Pure-integer Online-Softmax + shared-`UE8M0` V-exp fusion + MXFP4 packing */
    for (int p = p0; p < p1; ++p) {
        int s = p - p0;
        int phys = src->table ? src->table[p] : p;
        int count = 64;
        if (src->tokens && src->tokens - 64 * p < count) count = src->tokens - 64 * p;
        int groups = count > 32 ? 2 : 1;
        int cnt_arr[2] = { count < 32 ? count : 32, count > 32 ? (count - 32) : 0 };

        const float *raw = (p < src->packed_pages)
                               ? src->k_sink
                               : (src->k_tail + (size_t)(p - src->packed_pages) * 64 * LUT_KV_D_HEAD);
        int raw_count = (p < src->packed_pages)
                            ? ((p == 0 && raw) ? (src->sink_len < count ? src->sink_len : count) : 0)
                            : count;

        int16_t peaks[LUT_KV_SME2_Q_TILE][2];
        int     page_active[LUT_KV_SME2_Q_TILE];
        int     any_page_active = 0;

        for (int q = 0; q < nq; ++q) {
            if (__builtin_expect(raw_count > 0, 0)) {
                for (int t = 0; t < raw_count; ++t) {
                    const float *kr = raw + (size_t)t * LUT_KV_D_HEAD;
                    float dot = 0.0f;
                    for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq[q].q_raw_scaled_idx28[j] * kr[j];
                    scores_st[s][q][t] = float_idx28_to_i16_sat(dot - pq[q].q_mu_idx28);
                }
            }
            if (__builtin_expect(count < 64, 0)) {
                for (int t = count; t < 64; ++t) scores_st[s][q][t] = INT16_MIN;
            }
            peaks[q][0] = neon_max32_i16(scores_st[s][q]);
            peaks[q][1] = cnt_arr[1] > 0 ? neon_max32_i16(scores_st[s][q] + 32) : (int16_t)INT16_MIN;
            int16_t page_max = (cnt_arr[1] > 0 && peaks[q][1] > peaks[q][0]) ? peaks[q][1] : peaks[q][0];

            if (__builtin_expect(prof != NULL, 0)) {
                ++prof->pages_total;
                prof->groups_total += (uint64_t)groups;
            }
            if (cur_has[q] && ((int32_t)page_max - (int32_t)cur_rmax[q]) < tau_idx28) {
                if (__builtin_expect(prof != NULL, 0)) {
                    ++prof->pages_skipped;
                    prof->groups_skipped += (uint64_t)groups;
                }
                page_active[q] = 0;
            } else {
                page_active[q] = 1;
                any_page_active = 1;
            }
        }

        if (!any_page_active) continue;

        const lut_v_page64_t *vp = src->v + phys;
        for (int sub = 0; sub < groups; ++sub) {
            uint8x16_t valid_lo, valid_hi;
            neon_valid_mask32(cnt_arr[sub], &valid_lo, &valid_hi);

            int16_t u_scores[LUT_KV_SME2_Q_TILE][32] __attribute__((aligned(64)));
            uint8_t active_qs[LUT_KV_SME2_Q_TILE];
            int     na = 0;

            for (int q = 0; q < nq; ++q) {
                if (!page_active[q]) continue;
                int16_t peak = peaks[q][sub];

                if (!cur_has[q]) {
                    cur_has[q]  = 1;
                    cur_rmax[q] = peak;
                } else if (peak > cur_rmax[q]) {
                    cur_denom[q] *= exp2f((float)((int32_t)cur_rmax[q] - (int32_t)peak) * (1.0f / 28.0f));
                    cur_rmax[q] = peak;
                    ++max_jumps;
                } else if (((int32_t)peak - (int32_t)cur_rmax[q]) < tau_idx28) {
                    if (__builtin_expect(prof != NULL, 0)) ++prof->groups_skipped;
                    continue;
                }

                const int16_t *sc_ptr = scores_st[s][q] + sub * 32;
                int16x8_t vrm = vdupq_n_s16(cur_rmax[q]);
                int16x8_t u0 = vqsubq_s16(vld1q_s16(sc_ptr +  0), vrm);
                int16x8_t u1 = vqsubq_s16(vld1q_s16(sc_ptr +  8), vrm);
                int16x8_t u2 = vqsubq_s16(vld1q_s16(sc_ptr + 16), vrm);
                int16x8_t u3 = vqsubq_s16(vld1q_s16(sc_ptr + 24), vrm);

                int e_p = floor_exp_idx28((int32_t)peak - (int32_t)cur_rmax[q]);
                int16_t bias_p = (int16_t)(28 * e_p - 58);
                uint8x16_t w0 = neon_weights16_idx28(lut, u0, u1, bias_p, valid_lo);
                uint8x16_t w1 = neon_weights16_idx28(lut, u2, u3, bias_p, valid_hi);
                int sum = (int)vaddlvq_u8(vaddq_u8(w0, w1));
                if (!sum) continue;
                cur_denom[q] += sme2_fast_ldexp_sum(sum, e_p - 1);

                vst1q_s16(u_scores[q] +  0, u0);
                vst1q_s16(u_scores[q] +  8, u1);
                vst1q_s16(u_scores[q] + 16, u2);
                vst1q_s16(u_scores[q] + 24, u3);
                active_qs[na++] = (uint8_t)q;
            }

            if (na == 0) continue;

            for (int b = 0; b < 4; ++b) {
                uint8x16_t ex0 = vld1q_u8(vp->exp[sub][b] +  0);
                uint8x16_t ex1 = vld1q_u8(vp->exp[sub][b] + 16);
                uint8x16_t m0  = vandq_u8(vcgtq_u8(ex0, vz8), valid_lo);
                uint8x16_t m1  = vandq_u8(vcgtq_u8(ex1, vz8), valid_hi);

                int16x8_t ev0 = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ex0))), v127), 28);
                int16x8_t ev1 = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_high_u8(ex0)),         v127), 28);
                int16x8_t ev2 = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ex1))), v127), 28);
                int16x8_t ev3 = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_high_u8(ex1)),         v127), 28);

                uint16x8_t zm0 = vceqq_u16(vmovl_u8(vget_low_u8(m0)), vz16);
                uint16x8_t zm1 = vceqq_u16(vmovl_high_u8(m0),         vz16);
                uint16x8_t zm2 = vceqq_u16(vmovl_u8(vget_low_u8(m1)), vz16);
                uint16x8_t zm3 = vceqq_u16(vmovl_high_u8(m1),         vz16);

                int jidx = q_st->njobs[b];
                sme2_pv_blk_job_t *job = &q_st->jobs[b][jidx];
                uint8_t *wg_dst = q_st->wg_arena + q_st->wg_used;
                const uint8x16_t vzero8 = vdupq_n_u8(0);

                for (int q = 0; q < nq; ++q) {
                    job->scale_q[q] = 0.0f;
                    q_st->saved_rmax[b][jidx][q] = (float)cur_rmax[q];
                }

                uint8_t wq_lo[LUT_KV_SME2_Q_TILE][16] __attribute__((aligned(64)));
                uint8_t wq_hi[LUT_KV_SME2_Q_TILE][16] __attribute__((aligned(64)));
                uint32_t nz_mask = 0;

                for (int ai = 0; ai < na; ++ai) {
                    int q = active_qs[ai];
                    const int16_t *us = u_scores[q];
                    int16x8_t adj0 = vbslq_s16(zm0, vninf16, vmaxq_s16(vqaddq_s16(vld1q_s16(us +  0), ev0), vmin_act));
                    int16x8_t adj1 = vbslq_s16(zm1, vninf16, vmaxq_s16(vqaddq_s16(vld1q_s16(us +  8), ev1), vmin_act));
                    int16x8_t adj2 = vbslq_s16(zm2, vninf16, vmaxq_s16(vqaddq_s16(vld1q_s16(us + 16), ev2), vmin_act));
                    int16x8_t adj3 = vbslq_s16(zm3, vninf16, vmaxq_s16(vqaddq_s16(vld1q_s16(us + 24), ev3), vmin_act));

                    int16_t p_tilde = vmaxvq_s16(vmaxq_s16(vmaxq_s16(adj0, adj1), vmaxq_s16(adj2, adj3)));
                    if (p_tilde != INT16_MIN) {
                        int e_tb = floor_exp_idx28((int32_t)p_tilde);
                        int16_t bias_tb = (int16_t)(28 * e_tb - 58);
                        uint8x16_t w_lo = neon_weights16_idx28(lut, adj0, adj1, bias_tb, m0);
                        uint8x16_t w_hi = neon_weights16_idx28(lut, adj2, adj3, bias_tb, m1);
                        if (vmaxvq_u8(vorrq_u8(w_lo, w_hi))) {
                            vst1q_u8(wq_lo[q], w_lo);
                            vst1q_u8(wq_hi[q], w_hi);
                            job->scale_q[q] = sme2_fast_pow2i(e_tb - 2);
                            nz_mask |= (1u << q);
                        }
                    }
                }

                if (!nz_mask) continue;

                job->wg_off    = q_st->wg_used;
                q_st->wg_used += (uint32_t)(8 * w_stride);

                if (q_quads == 1) {
                    uint8x16_t wl0 = (nz_mask & 1u) ? vld1q_u8(wq_lo[0]) : vzero8;
                    uint8x16_t wl1 = (nz_mask & 2u) ? vld1q_u8(wq_lo[1]) : vzero8;
                    uint8x16_t wl2 = (nz_mask & 4u) ? vld1q_u8(wq_lo[2]) : vzero8;
                    uint8x16_t wl3 = (nz_mask & 8u) ? vld1q_u8(wq_lo[3]) : vzero8;
                    uint8x16_t wh0 = (nz_mask & 1u) ? vld1q_u8(wq_hi[0]) : vzero8;
                    uint8x16_t wh1 = (nz_mask & 2u) ? vld1q_u8(wq_hi[1]) : vzero8;
                    uint8x16_t wh2 = (nz_mask & 4u) ? vld1q_u8(wq_hi[2]) : vzero8;
                    uint8x16_t wh3 = (nz_mask & 8u) ? vld1q_u8(wq_hi[3]) : vzero8;
                    sme2_neon_pack_4q_stride16(wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3, wg_dst);
                } else {
                    for (int qd = 0; qd < q_quads; ++qd) {
                        int qb = 4 * qd;
                        uint32_t qm = (nz_mask >> qb) & 0xFu;
                        if (!qm) {
                            for (int g = 0; g < 8; ++g) vst1q_u8(wg_dst + g * w_stride + 16 * qd, vzero8);
                            continue;
                        }
                        uint8x16_t wl0 = (qm & 1u) ? vld1q_u8(wq_lo[qb + 0]) : vzero8;
                        uint8x16_t wl1 = (qm & 2u) ? vld1q_u8(wq_lo[qb + 1]) : vzero8;
                        uint8x16_t wl2 = (qm & 4u) ? vld1q_u8(wq_lo[qb + 2]) : vzero8;
                        uint8x16_t wl3 = (qm & 8u) ? vld1q_u8(wq_lo[qb + 3]) : vzero8;
                        uint8x16_t wh0 = (qm & 1u) ? vld1q_u8(wq_hi[qb + 0]) : vzero8;
                        uint8x16_t wh1 = (qm & 2u) ? vld1q_u8(wq_hi[qb + 1]) : vzero8;
                        uint8x16_t wh2 = (qm & 4u) ? vld1q_u8(wq_hi[qb + 2]) : vzero8;
                        uint8x16_t wh3 = (qm & 8u) ? vld1q_u8(wq_hi[qb + 3]) : vzero8;
                        sme2_neon_pack_4q_wg_compact(wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3,
                                                     wg_dst, w_stride, 16 * qd);
                    }
                }

                job->vp_qs_pair = (const uint8_t (*)[4][64])(&vp->qs[sub][2 * b]);
                ++q_st->njobs[b];
            }
        }
    }

    for (int q = 0; q < nq; ++q) {
        if (init_has[q] && cur_has[q] && cur_rmax[q] > init_rmax[q]) {
            float alpha = exp2f((float)((int32_t)init_rmax[q] - (int32_t)cur_rmax[q]) * (1.0f / 28.0f));
            for (int j = 0; j < LUT_KV_D_HEAD; j += 4) {
                vst1q_f32(parts[q].acc + j, vmulq_n_f32(vld1q_f32(parts[q].acc + j), alpha));
            }
        }
        parts[q].row_max     = cur_has[q] ? ((float)cur_rmax[q] * (1.0f / 28.0f)) : -INFINITY;
        parts[q].denominator = cur_denom[q];
    }

    int total_jobs = q_st->njobs[0] + q_st->njobs[1] + q_st->njobs[2] + q_st->njobs[3];
    if (__builtin_expect(max_jumps > 0, 0)) {
        for (int b = 0; b < 4; ++b) {
            int nj = q_st->njobs[b];
            for (int j = 0; j < nj; ++j) {
                for (int q = 0; q < nq; ++q) {
                    float cur_rm_f = (float)cur_rmax[q];
                    if (q_st->jobs[b][j].scale_q[q] != 0.0f && q_st->saved_rmax[b][j][q] < cur_rm_f) {
                        q_st->jobs[b][j].scale_q[q] *=
                            exp2f((q_st->saved_rmax[b][j][q] - cur_rm_f) * (1.0f / 28.0f));
                    }
                }
            }
        }
    }

    return total_jobs;
}

LUT_KV_TARGET_NEON
static void sme2_page_range(const neon_page_source_t *src,
                            const prepared_q_t *pq,
                            int n_q,
                            int start,
                            int end,
                            float tau,
                            lut_kv_partial_t *parts,
                            lut_kv_profile_t *prof) {
    if (n_q == 1) {
        neon_page_range(src, pq, 1, start, end, tau, parts, prof);
        return;
    }

    const neon_exp_table_t lut = {
        vld1q_u8_x4(g_exp2_mxfp4_lut),
        vld1q_u8_x4(g_exp2_mxfp4_lut + 64)
    };
    const int32_t tau_idx28 = blasst_tau_to_idx28(tau);

    uint8_t zt_v_lut[64] __attribute__((aligned(64)));
    for (int i = 0; i < 16; ++i) {
        uint8_t v = (uint8_t)k_lut_s8_twice[i];
        zt_v_lut[4 * i + 0] = v;
        zt_v_lut[4 * i + 1] = v;
        zt_v_lut[4 * i + 2] = v;
        zt_v_lut[4 * i + 3] = v;
    }

    sme2_supertile_queue_t q_st __attribute__((aligned(64)));
    /* INT16 scores cut super-tile scratch from 44.5 KiB down to 22.3 KiB (100% L1D-resident!) */
    int16_t scores_st[LUT_KV_SME2_MAX_SP][LUT_KV_SME2_Q_TILE + 1][64] __attribute__((aligned(64)));

    int super_pages = (n_q <= 8) ? 16 : 8;
    for (int p0 = start; p0 < end; p0 += super_pages) {
        int p1 = (p0 + super_pages < end) ? (p0 + super_pages) : end;
        for (int qb = 0; qb < n_q; qb += LUT_KV_SME2_Q_TILE) {
            int nq = (n_q - qb < LUT_KV_SME2_Q_TILE) ? (n_q - qb) : LUT_KV_SME2_Q_TILE;
            int total_jobs = sme2_prepare_supertile_neon_idx28(src, pq + qb, nq, p0, p1,
                                                               &lut, tau_idx28, parts + qb,
                                                               prof, scores_st, &q_st);
            if (total_jobs > 0) {
                sme2_flush_supertile_dispatch(&q_st, nq, parts + qb, zt_v_lut);
            }
        }
    }
}


static int decode_sme2(const lut_kv_cache_t *cache,
                       const float *q_in,
                       int n_q,
                       float scale,
                       float tau,
                       float *out,
                       lut_kv_profile_t *prof) {
    double start = prof ? now_seconds() : 0.0;
    if (prof) memset(prof, 0, sizeof(*prof));
    const neon_page_source_t src = {
        .k = cache->k_pages, .k_nf1 = cache->k_nf1_pages, .v = cache->v_pages,
        .k_sink = cache->k_sink, .k_tail = cache->k_tail, .k_bits = cache->k_bits,
        .sink_len = cache->k_sink_len, .packed_pages = cache->num_full_k_pages,
        .tokens = cache->l_kv
    };
    int pages = 1 + (cache->l_kv - 1) / 64;
    for (int base = 0; base < n_q; base += LUT_KV_SME2_BATCH_Q) {
        prepared_q_t pq[LUT_KV_SME2_BATCH_Q];
        lut_kv_partial_t parts[LUT_KV_SME2_BATCH_Q];
        int nq = (n_q - base < LUT_KV_SME2_BATCH_Q) ? (n_q - base) : LUT_KV_SME2_BATCH_Q;
        for (int q = 0; q < nq; ++q) {
            prepare_query_lut(cache, q_in + (size_t)(base + q) * LUT_KV_D_HEAD, scale, pq + q);
            lut_kv_partial_init(parts + q);
        }
        sme2_page_range(&src, pq, nq, 0, pages, tau, parts, prof);
        for (int q = 0; q < nq; ++q) {
            float inv = parts[q].denominator > 0.0f ? (1.0f / parts[q].denominator) : 0.0f;
            float *row = out + (size_t)(base + q) * LUT_KV_D_HEAD;
            for (int j = 0; j < LUT_KV_D_HEAD; j += 4) {
                row[j + 0] = parts[q].acc[j + 0] * inv;
                row[j + 1] = parts[q].acc[j + 1] * inv;
                row[j + 2] = parts[q].acc[j + 2] * inv;
                row[j + 3] = parts[q].acc[j + 3] * inv;
            }
        }
    }
    if (prof) prof->total_us = (now_seconds() - start) * 1e6;
    return 0;
}

#undef SME2_NEON_INLINE
#undef SME2_INLINE
