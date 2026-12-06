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

SME2_NEON_INLINE void sme2_neon_accum_scaled(float32x4_t dst[2],
                                             uint16x8_t sum,
                                             float32x4_t hs_lo,
                                             float32x4_t hs_hi,
                                             float qscale) {
    int16x8_t z = vreinterpretq_s16_u16(vsubq_u16(sum, vdupq_n_u16(1008)));
    float32x4_t z0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(z)));
    float32x4_t z1 = vcvtq_f32_s32(vmovl_high_s16(z));
    float32x4_t p0 = vmulq_f32(z0, vmulq_n_f32(hs_lo, qscale));
    __asm__("" : "+w"(p0));
    dst[0] = vaddq_f32(dst[0], p0);
    float32x4_t p1 = vmulq_f32(z1, vmulq_n_f32(hs_hi, qscale));
    __asm__("" : "+w"(p1));
    dst[1] = vaddq_f32(dst[1], p1);
}

/* Score 2 queries simultaneously on one K-page (fits 100% in 28 NEON registers, zero stack spills!). */
LUT_KV_TARGET_NEON
static void sme2_neon_score_page_2q(const prepared_q_t *pq2,
                                    const lut_k_page64_t *kp,
                                    float scores2[2][64]) {
    const uint8x16_t mask15 = vdupq_n_u8(15);
    for (int t = 0; t < 32; t += 16) {
        float32x4_t ev0[4] = {0}, od0[4] = {0};
        float32x4_t ev1[4] = {0}, od1[4] = {0};

        for (int b = 0; b < 4; ++b) {
            uint16x8_t e0_0 = vdupq_n_u16(0), e1_0 = e0_0, o0_0 = e0_0, o1_0 = e0_0;
            uint16x8_t e0_1 = e0_0,           e1_1 = e0_0, o0_1 = e0_0, o1_1 = e0_0;

            #pragma clang loop unroll(full)
            for (int sg = 0; sg < 8; ++sg) {
                uint8x16x2_t codes = vld2q_u8(&kp->codes[b][sg][2 * t]);
                uint8x16_t ce_lo = vandq_u8(codes.val[0], mask15);
                uint8x16_t ce_hi = vshrq_n_u8(codes.val[0], 4);
                uint8x16_t co_lo = vandq_u8(codes.val[1], mask15);
                uint8x16_t co_hi = vshrq_n_u8(codes.val[1], 4);

                uint8x16_t l0 = vld1q_u8(pq2[0].lut_u8[b][sg]);
                uint8x16_t l1 = vld1q_u8(pq2[1].lut_u8[b][sg]);

                uint8x16_t u0 = vaddq_u8(vqtbl1q_u8(l0, ce_lo), vshlq_n_u8(vqtbl1q_u8(l0, ce_hi), 1));
                uint8x16_t v0 = vaddq_u8(vqtbl1q_u8(l0, co_lo), vshlq_n_u8(vqtbl1q_u8(l0, co_hi), 1));
                e0_0 = vaddw_u8(e0_0, vget_low_u8(u0)); e1_0 = vaddw_high_u8(e1_0, u0);
                o0_0 = vaddw_u8(o0_0, vget_low_u8(v0)); o1_0 = vaddw_high_u8(o1_0, v0);

                uint8x16_t u1 = vaddq_u8(vqtbl1q_u8(l1, ce_lo), vshlq_n_u8(vqtbl1q_u8(l1, ce_hi), 1));
                uint8x16_t v1 = vaddq_u8(vqtbl1q_u8(l1, co_lo), vshlq_n_u8(vqtbl1q_u8(l1, co_hi), 1));
                e0_1 = vaddw_u8(e0_1, vget_low_u8(u1)); e1_1 = vaddw_high_u8(e1_1, u1);
                o0_1 = vaddw_u8(o0_1, vget_low_u8(v1)); o1_1 = vaddw_high_u8(o1_1, v1);
            }

            const uint16_t *hs = &kp->half_scales[b][t];
            float16x8_t h_e0 = vreinterpretq_f16_u16(vld1q_u16(hs +  0));
            float16x8_t h_e1 = vreinterpretq_f16_u16(vld1q_u16(hs +  8));
            float16x8_t h_o0 = vreinterpretq_f16_u16(vld1q_u16(hs + 32));
            float16x8_t h_o1 = vreinterpretq_f16_u16(vld1q_u16(hs + 40));

            float32x4_t f_e00 = vcvt_f32_f16(vget_low_f16(h_e0)),  f_e01 = vcvt_f32_f16(vget_high_f16(h_e0));
            float32x4_t f_e10 = vcvt_f32_f16(vget_low_f16(h_e1)),  f_e11 = vcvt_f32_f16(vget_high_f16(h_e1));
            float32x4_t f_o00 = vcvt_f32_f16(vget_low_f16(h_o0)),  f_o01 = vcvt_f32_f16(vget_high_f16(h_o0));
            float32x4_t f_o10 = vcvt_f32_f16(vget_low_f16(h_o1)),  f_o11 = vcvt_f32_f16(vget_high_f16(h_o1));

            float ls0 = pq2[0].lut_scale_log2[b];
            sme2_neon_accum_scaled(ev0 + 0, e0_0, f_e00, f_e01, ls0);
            sme2_neon_accum_scaled(ev0 + 2, e1_0, f_e10, f_e11, ls0);
            sme2_neon_accum_scaled(od0 + 0, o0_0, f_o00, f_o01, ls0);
            sme2_neon_accum_scaled(od0 + 2, o1_0, f_o10, f_o11, ls0);

            float ls1 = pq2[1].lut_scale_log2[b];
            sme2_neon_accum_scaled(ev1 + 0, e0_1, f_e00, f_e01, ls1);
            sme2_neon_accum_scaled(ev1 + 2, e1_1, f_e10, f_e11, ls1);
            sme2_neon_accum_scaled(od1 + 0, o0_1, f_o00, f_o01, ls1);
            sme2_neon_accum_scaled(od1 + 2, o1_1, f_o10, f_o11, ls1);
        }

        for (int i = 0; i < 4; ++i) {
            vst1q_f32(scores2[0] + t + 4 * i, ev0[i]); vst1q_f32(scores2[0] + t + 32 + 4 * i, od0[i]);
            vst1q_f32(scores2[1] + t + 4 * i, ev1[i]); vst1q_f32(scores2[1] + t + 32 + 4 * i, od1[i]);
        }
    }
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
static int sme2_prepare_supertile_neon(const neon_page_source_t *src,
                                       const prepared_q_t *pq,
                                       int nq,
                                       int p0,
                                       int p1,
                                       const neon_exp_table_t *lut,
                                       float tau,
                                       lut_kv_partial_t *parts,
                                       lut_kv_profile_t *prof,
                                       float scores_st[][LUT_KV_SME2_Q_TILE + 1][64],
                                       sme2_supertile_queue_t *q_st) {
    /* 1. Tight cache-streaming QK pass across all packed K-pages in `[p0, p1)` */
    for (int p = p0; p < p1; ++p) {
        if (p < src->packed_pages) {
            int s = p - p0;
            int phys = src->table ? src->table[p] : p;
            int q = 0;
            for (; q + 2 <= nq; q += 2) {
                sme2_neon_score_page_2q(pq + q, src->k + phys, scores_st[s] + q);
            }
            for (; q < nq; ++q) {
                neon_score_page(pq + q, src->k + phys, scores_st[s][q]);
            }
        }
    }

    float init_rmax[LUT_KV_SME2_Q_TILE];
    float cur_rmax[LUT_KV_SME2_Q_TILE];
    float cur_denom[LUT_KV_SME2_Q_TILE];
    for (int q = 0; q < nq; ++q) {
        init_rmax[q] = parts[q].row_max;
        cur_rmax[q]  = parts[q].row_max;
        cur_denom[q] = parts[q].denominator;
    }
    q_st->njobs[0] = q_st->njobs[1] = q_st->njobs[2] = q_st->njobs[3] = 0;
    q_st->wg_used = 0;

    int q_quads  = (nq + 3) >> 2;
    int w_stride = (nq <= 4) ? 16 : ((nq <= 8) ? 32 : 64);
    int max_jumps = 0;

    /* 2. Zero-spill Online-Softmax + shared-`UE8M0` Softmax-bypass packing */
    for (int p = p0; p < p1; ++p) {
        int s = p - p0;
        int phys = src->table ? src->table[p] : p;
        int count = 64;
        if (src->tokens && src->tokens - 64 * p < count) count = src->tokens - 64 * p;
        int groups = count > 32 ? 2 : 1;

        const float *raw = (p < src->packed_pages)
                               ? src->k_sink
                               : (src->k_tail + (size_t)(p - src->packed_pages) * 64 * LUT_KV_D_HEAD);
        int raw_count = (p < src->packed_pages)
                            ? ((p == 0 && raw) ? src->sink_len : 0)
                            : count;

        float peaks[LUT_KV_SME2_Q_TILE][2];
        int any_page_active = 0;

        for (int q = 0; q < nq; ++q) {
            if (__builtin_expect(raw_count > 0, 0)) {
                for (int t = 0; t < raw_count; ++t) {
                    const float *kr = raw + (size_t)t * LUT_KV_D_HEAD;
                    float dot = 0.0f;
                    for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq[q].q_raw_scaled[j] * kr[j];
                    scores_st[s][q][t] = dot - pq[q].q_mu_log2;
                }
            }
            if (__builtin_expect(count < 64, 0)) {
                for (int t = count; t < 64; ++t) scores_st[s][q][t] = -INFINITY;
            }
            peaks[q][0] = neon_max32(scores_st[s][q]);
            peaks[q][1] = neon_max32(scores_st[s][q] + 32);

            if (__builtin_expect(prof != NULL, 0)) {
                ++prof->pages_total;
                prof->groups_total += (uint64_t)groups;
            }
            if (cur_rmax[q] > -INFINITY && fmaxf(peaks[q][0], peaks[q][1]) - cur_rmax[q] < tau) {
                if (__builtin_expect(prof != NULL, 0)) {
                    ++prof->pages_skipped;
                    prof->groups_skipped += (uint64_t)groups;
                }
                peaks[q][0] = -INFINITY;
                peaks[q][1] = -INFINITY;
            } else {
                any_page_active = 1;
            }
        }

        if (!any_page_active) continue;

        const lut_v_page64_t *vp = src->v + phys;
        for (int sub = 0; sub < groups; ++sub) {
            float   u_scores[LUT_KV_SME2_Q_TILE][32] __attribute__((aligned(64)));
            uint8_t active_qs[LUT_KV_SME2_Q_TILE];
            int     na = 0;

            for (int q = 0; q < nq; ++q) {
                float peak = peaks[q][sub];
                if (!(peak > -INFINITY)) continue;

                if (peak > cur_rmax[q]) {
                    if (cur_rmax[q] > -INFINITY) {
                        cur_denom[q] *= exp2f(cur_rmax[q] - peak);
                        ++max_jumps;
                    }
                    cur_rmax[q] = peak;
                } else if (peak - cur_rmax[q] < tau) {
                    if (__builtin_expect(prof != NULL, 0)) ++prof->groups_skipped;
                    continue;
                }

                const float *sc_ptr = scores_st[s][q] + sub * 32;
                float32x4_t sv[8];
                for (int i = 0; i < 8; ++i) sv[i] = vld1q_f32(sc_ptr + 4 * i);

                int e_p = floor_exp_mxfp4(peak - cur_rmax[q]);
                float bias = cur_rmax[q] + (float)e_p;
                uint8x16_t w0 = neon_weights16(lut, sv, bias);
                uint8x16_t w1 = neon_weights16(lut, sv + 4, bias);
                int sum = vaddlvq_u8(vaddq_u8(w0, w1));
                if (!sum) continue;
                cur_denom[q] += sme2_fast_ldexp_sum(sum, e_p - 1);

                float32x4_t vrm = vdupq_n_f32(cur_rmax[q]);
                for (int i = 0; i < 8; ++i) {
                    vst1q_f32(u_scores[q] + 4 * i, vsubq_f32(sv[i], vrm));
                }
                active_qs[na++] = (uint8_t)q;
            }

            if (na == 0) continue;

            for (int b = 0; b < 4; ++b) {
                float32x4_t ev[8];
                const int32x4_t   v127   = vdupq_n_s32(127);
                const uint32x4_t  vz0    = vdupq_n_u32(0);
                const float32x4_t vneg30 = vdupq_n_f32(-1e30f);
                for (int half = 0; half < 2; ++half) {
                    uint8x16_t exps = vld1q_u8(vp->exp[sub][b] + half * 16);
                    uint16x8_t low  = vmovl_u8(vget_low_u8(exps));
                    uint16x8_t high = vmovl_high_u8(exps);
                    uint32x4_t e0 = vmovl_u16(vget_low_u16(low));
                    uint32x4_t e1 = vmovl_high_u16(low);
                    uint32x4_t e2 = vmovl_u16(vget_low_u16(high));
                    uint32x4_t e3 = vmovl_high_u16(high);
                    int i = half * 4;
                    ev[i + 0] = vbslq_f32(vceqq_u32(e0, vz0), vneg30, vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(e0), v127)));
                    ev[i + 1] = vbslq_f32(vceqq_u32(e1, vz0), vneg30, vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(e1), v127)));
                    ev[i + 2] = vbslq_f32(vceqq_u32(e2, vz0), vneg30, vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(e2), v127)));
                    ev[i + 3] = vbslq_f32(vceqq_u32(e3, vz0), vneg30, vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(e3), v127)));
                }

                int jidx = q_st->njobs[b];
                sme2_pv_blk_job_t *job = &q_st->jobs[b][jidx];
                uint8_t *wg_dst = q_st->wg_arena + q_st->wg_used;
                const uint8x16_t vzero8 = vdupq_n_u8(0);

                for (int q = 0; q < nq; ++q) {
                    job->scale_q[q] = 0.0f;
                    q_st->saved_rmax[b][jidx][q] = cur_rmax[q];
                }

                uint8_t wq_lo[LUT_KV_SME2_Q_TILE][16] __attribute__((aligned(64)));
                uint8_t wq_hi[LUT_KV_SME2_Q_TILE][16] __attribute__((aligned(64)));
                uint32_t nz_mask = 0;

                #pragma clang loop unroll(disable)
                for (int ai = 0; ai < na; ++ai) {
                    int q = active_qs[ai];
                    const float *us = u_scores[q];
                    float32x4_t adj0 = vaddq_f32(vld1q_f32(us +  0), ev[0]);
                    float32x4_t adj1 = vaddq_f32(vld1q_f32(us +  4), ev[1]);
                    float32x4_t adj2 = vaddq_f32(vld1q_f32(us +  8), ev[2]);
                    float32x4_t adj3 = vaddq_f32(vld1q_f32(us + 12), ev[3]);
                    float32x4_t adj4 = vaddq_f32(vld1q_f32(us + 16), ev[4]);
                    float32x4_t adj5 = vaddq_f32(vld1q_f32(us + 20), ev[5]);
                    float32x4_t adj6 = vaddq_f32(vld1q_f32(us + 24), ev[6]);
                    float32x4_t adj7 = vaddq_f32(vld1q_f32(us + 28), ev[7]);
                    float32x4_t vm0  = vmaxq_f32(vmaxq_f32(adj0, adj1), vmaxq_f32(adj2, adj3));
                    float32x4_t vm1  = vmaxq_f32(vmaxq_f32(adj4, adj5), vmaxq_f32(adj6, adj7));
                    float p_tilde    = vmaxvq_f32(vmaxq_f32(vm0, vm1));
                    if (p_tilde > -1e20f) {
                        int e_tb = floor_exp_mxfp4(p_tilde);
                        float32x4_t ad_lo[4] = { adj0, adj1, adj2, adj3 };
                        float32x4_t ad_hi[4] = { adj4, adj5, adj6, adj7 };
                        uint8x16_t w_lo = neon_weights16(lut, ad_lo, (float)e_tb);
                        uint8x16_t w_hi = neon_weights16(lut, ad_hi, (float)e_tb);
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
        if (init_rmax[q] > -INFINITY && cur_rmax[q] > init_rmax[q]) {
            float alpha = exp2f(init_rmax[q] - cur_rmax[q]);
            for (int j = 0; j < LUT_KV_D_HEAD; j += 4) {
                vst1q_f32(parts[q].acc + j, vmulq_n_f32(vld1q_f32(parts[q].acc + j), alpha));
            }
        }
        parts[q].row_max     = cur_rmax[q];
        parts[q].denominator = cur_denom[q];
    }

    int total_jobs = q_st->njobs[0] + q_st->njobs[1] + q_st->njobs[2] + q_st->njobs[3];
    if (__builtin_expect(max_jumps > 0, 0)) {
        for (int b = 0; b < 4; ++b) {
            int nj = q_st->njobs[b];
            for (int j = 0; j < nj; ++j) {
                for (int q = 0; q < nq; ++q) {
                    if (q_st->jobs[b][j].scale_q[q] != 0.0f && q_st->saved_rmax[b][j][q] < cur_rmax[q]) {
                        q_st->jobs[b][j].scale_q[q] *= exp2f(q_st->saved_rmax[b][j][q] - cur_rmax[q]);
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
    const neon_exp_table_t lut = {
        vld1q_u8_x4(g_exp2_mxfp4_lut),
        vld1q_u8_x4(g_exp2_mxfp4_lut + 64)
    };
    if (n_q == 1) {
        for (int p = start; p < end; ++p) {
            neon_attend_page(src, p, pq, &lut, tau, parts, prof);
        }
        return;
    }

    uint8_t zt_v_lut[64] __attribute__((aligned(64)));
    for (int i = 0; i < 16; ++i) {
        uint8_t v = (uint8_t)k_lut_s8_twice[i];
        zt_v_lut[4 * i + 0] = v;
        zt_v_lut[4 * i + 1] = v;
        zt_v_lut[4 * i + 2] = v;
        zt_v_lut[4 * i + 3] = v;
    }

    sme2_supertile_queue_t q_st __attribute__((aligned(64)));
    /* `+1` row padding (`17 * 64 * 4 = 4,352B` stride) prevents 4 KiB L1D set aliasing across `s = 0..15` */
    float scores_st[LUT_KV_SME2_MAX_SP][LUT_KV_SME2_Q_TILE + 1][64] __attribute__((aligned(64)));

    int super_pages = (n_q <= 8) ? 16 : 8;
    for (int p0 = start; p0 < end; p0 += super_pages) {
        int p1 = (p0 + super_pages < end) ? (p0 + super_pages) : end;
        for (int qb = 0; qb < n_q; qb += LUT_KV_SME2_Q_TILE) {
            int nq = (n_q - qb < LUT_KV_SME2_Q_TILE) ? (n_q - qb) : LUT_KV_SME2_Q_TILE;
            int total_jobs = sme2_prepare_supertile_neon(src, pq + qb, nq, p0, p1, &lut, tau,
                                                         parts + qb, prof, scores_st, &q_st);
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
        .k = cache->k_pages, .v = cache->v_pages, .k_sink = cache->k_sink,
        .k_tail = cache->k_tail, .sink_len = cache->k_sink_len,
        .packed_pages = cache->num_full_k_pages, .tokens = cache->l_kv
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
