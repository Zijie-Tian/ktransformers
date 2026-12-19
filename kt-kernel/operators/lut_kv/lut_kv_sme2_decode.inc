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

#if defined(__cplusplus)
#define LUT_KV_SME2_TLS thread_local
#else
#define LUT_KV_SME2_TLS _Thread_local
#endif

enum {
    LUT_KV_SME2_Q_TILE        = 16,
    LUT_KV_SME2_BATCH_Q       = 64,
    LUT_KV_SME2_MAX_SP        = 32,
    LUT_KV_SME2_MAX_SUBS      = LUT_KV_SME2_MAX_SP * 2,
    LUT_KV_SME2_WG_ARENA_SIZE = 4 * 32 * 1024 + 2048, /* 130 KiB in TLS (SP=32 for all n_q) */

    /* All-Integer 32..128-page super-tile workspace (`32` direct-mapped octave bins per query = 512
     * primary bins covering a full 32-octave `2^-33..2^-2` window + 1024 overflow replay bins). */
    LUT_KV_SME2_I32_MAX_QK_SP = 128,
    LUT_KV_SME2_I32_PRIM_BINS = 16 * 32,
    LUT_KV_SME2_I32_MAX_SUBS  = 256,
    LUT_KV_SME2_I32_BMASK_W   = 24,
    LUT_KV_SME2_I32_MAX_BINS  = LUT_KV_SME2_I32_BMASK_W * 64, /* 1536 = 512 primary + 1024 overflow */
    LUT_KV_SME2_I32_MAX_EVTS  = 1024,
    LUT_KV_SME2_I32_WG_BYTES  = 256 * 1024 + 2048
};

/* Weighted least-squares rational scale mapping `INT8` `{-10, -3, +3, +10}` to `NF2-IP`
 * `[-1.51041761, -0.45278003, +0.45278003, +1.51041761]` (`0.45278003 / 1.51041761 = 0.29977142`,
 * continued fraction `[0; 3, 2, 1, 437]` -> `3/10` within `0.012%` on `±C2` and `0.064%` on `±C1`). */
#define LUT_KV_SME2_NF2_K10_ALPHA 0.15102360f

static inline void sme2_init_zt_v_lut(uint8_t zt_v_lut[64]) {
    for (int i = 0; i < 16; ++i) {
        uint8_t v = (uint8_t)k_lut_s8_twice[i];
        zt_v_lut[4 * i + 0] = v;
        zt_v_lut[4 * i + 1] = v;
        zt_v_lut[4 * i + 2] = v;
        zt_v_lut[4 * i + 3] = v;
    }
}

static inline void sme2_init_zt_nf2_k10(uint8_t zt_k_lut[64]) {
    static const int8_t k_lv[4] = { -10, -3, +3, +10 };
    memset(zt_k_lut, 0, 64);
    for (int i = 0; i < 4; ++i) {
        uint8_t v = (uint8_t)k_lv[i];
        zt_k_lut[4 * i + 0] = v;
        zt_k_lut[4 * i + 1] = v;
        zt_k_lut[4 * i + 2] = v;
        zt_k_lut[4 * i + 3] = v;
    }
}

typedef struct {
    int8_t  q_vnni[4][8][64]                  __attribute__((aligned(64)));
    int16_t w_i32[4][LUT_KV_SME2_Q_TILE]      __attribute__((aligned(64)));
    int32_t neg_rshift32[LUT_KV_SME2_Q_TILE]  __attribute__((aligned(64)));
} sme2_qk_qtile_i32_t;

static inline void sme2_prefetch_v_page_l2(const lut_v_page64_t *vp) {
    const uint8_t *base = (const uint8_t *)vp;
    for (int off = 0; off < 4352; off += 256) {
        __builtin_prefetch(base + off, 0, 2);
    }
}

/* ============================================================================
 * All-Integer Exponent-Bucketed SME2 Workspace (`LUTI4 + USMOPA -> 16 KiB L1D Bins`)
 *   - Zero FP instructions in `SM = 1` (`0` `scvtf`, `0` `fmla`, `0` `exp2f`).
 *   - Accumulates up to 128 pages (256 sub-pages) directly inside 16 KiB L1D
 *     `local_bins[16][8][32]` using 512-bit SSVE `svadd_s32` and merges touched
 *     bins once per super-tile into `panel->dot[0..7]`.
 * ============================================================================ */
typedef struct {
    int      new_key;
    uint16_t old_bin; /* 0..1151 if dirty bin needs accumulation before merge, 0xFFFF if clean */
    uint8_t  qi;
    uint8_t  sl;
} sme2_i32_key_evt_t;

typedef struct {
    const uint8_t     (*vp_qs_pair[4][LUT_KV_SME2_I32_MAX_SUBS])[4][64];
    uint32_t            wg_off[4][LUT_KV_SME2_I32_MAX_SUBS];
    uint16_t            nz_mask[4][LUT_KV_SME2_I32_MAX_SUBS];
    uint16_t            bin_id[4][LUT_KV_SME2_I32_MAX_SUBS][LUT_KV_SME2_Q_TILE];
    sme2_i32_key_evt_t  evts[4][LUT_KV_SME2_I32_MAX_EVTS];
    uint16_t            bin_owner[4][LUT_KV_SME2_I32_MAX_BINS]; /* (qi << 5) | sl */
    int                 njobs[4];
    int                 nevts[4];
    int                 nextra[4];
    uint64_t            dirty_bmask[4][LUT_KV_SME2_I32_BMASK_W];
    uint32_t            wg_used;
    int32_t             local_bins[4][LUT_KV_SME2_I32_MAX_BINS][32] __attribute__((aligned(64)));
    uint8_t             wg_arena[LUT_KV_SME2_I32_WG_BYTES] __attribute__((aligned(64)));
    int16_t             qk_scores_st[LUT_KV_SME2_I32_MAX_QK_SP][LUT_KV_SME2_Q_TILE + 1][64] __attribute__((aligned(64)));
    int32_t             qk_acc32_scr[LUT_KV_SME2_Q_TILE][80] __attribute__((aligned(64)));
} sme2_i32_supertile_ws_t;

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

/* Phase 3 (`qs_sme2` pre-permuted V-page layout): `LUTI4_x2` directly outputs
 * `de.0 == ve_lo` and `de.1 == ve_hi` with ZERO `svuzp1_s8 / svuzp2_s8` permutes! */
#define SME2_PV_STEP_DIRECT(pg8, pg_q, g4_imm, wl_v, wh_v, vp_e_ptr, vp_o_ptr) do { \
    svuint8_t _wl = (wl_v), _wh = (wh_v); \
    svint8x2_t de    = svluti4_lane_zt_s8_x2(0, svld1_vnum_u8((pg8), (vp_e_ptr), (g4_imm)), 0); \
    svint8x2_t d_odd = svluti4_lane_zt_s8_x2(0, svld1_vnum_u8((pg8), (vp_o_ptr), (g4_imm)), 0); \
    svusmopa_za32_u8_m(0, (pg_q), (pg8), _wl, svget2_s8(de,    0)); \
    svusmopa_za32_u8_m(0, (pg_q), (pg8), _wh, svget2_s8(de,    1)); \
    svusmopa_za32_u8_m(1, (pg_q), (pg8), _wl, svget2_s8(d_odd, 0)); \
    svusmopa_za32_u8_m(1, (pg_q), (pg8), _wh, svget2_s8(d_odd, 1)); \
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

/* ============================================================================
 * Phase 2B (`PSTATE.SM = 1`, Zero-FP All-Integer Bucketed PV):
 *   `ZT0 + LUTI4 + USMOPA` accumulating across 64..128-page super-tiles directly
 *   inside 32 KiB L1D `local_bins[256][32]` via 512-bit SSVE `svadd_s32`.
 *   128 overflow bins eliminate intra-supertile mod-8 collision `smstop` flushes.
 * ============================================================================ */

#define SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bins_j, nm, qi) do { \
    if ((nm) & (uint16_t)(1u << (qi))) { \
        int32_t *_dst = &(bins_b)[(bins_j)[(qi)]][0]; \
        svint32_t _r0 = svread_hor_za32_s32_m((zzero), (pg32), 0, (qi)); \
        svint32_t _r1 = svread_hor_za32_s32_m((zzero), (pg32), 1, (qi)); \
        svst1_s32((pg32), _dst +  0, svadd_s32_x((pg32), svld1_s32((pg32), _dst +  0), _r0)); \
        svst1_s32((pg32), _dst + 16, svadd_s32_x((pg32), svld1_s32((pg32), _dst + 16), _r1)); \
    } \
} while (0)

#define SME2_I32_CLEAR_DIRTY_BINS(pg32, zzero, ws_ptr, b_idx) do { \
    const int _max_w = (LUT_KV_SME2_I32_PRIM_BINS + (ws_ptr)->nextra[(b_idx)] + 63) >> 6; \
    for (int _w = 0; _w < _max_w; ++_w) { \
        uint64_t _dm = (ws_ptr)->dirty_bmask[(b_idx)][_w]; \
        while (_dm) { \
            int _bit = __builtin_ctzll(_dm); \
            _dm &= (_dm - 1ULL); \
            int _bid = (_w << 6) + _bit; \
            svst1_s32((pg32), &(ws_ptr)->local_bins[(b_idx)][_bid][ 0], (zzero)); \
            svst1_s32((pg32), &(ws_ptr)->local_bins[(b_idx)][_bid][16], (zzero)); \
        } \
    } \
} while (0)

#define SME2_I32_PREFETCH_V(ws_ptr, b_idx, j_idx, njobs_val) do { \
    if ((j_idx) + 3 < (njobs_val)) { \
        const uint8_t *_pf = &(ws_ptr)->vp_qs_pair[(b_idx)][(j_idx) + 3][0][0][0]; \
        __builtin_prefetch(_pf +   0, 0, 3); \
        __builtin_prefetch(_pf + 128, 0, 3); \
        __builtin_prefetch(_pf + 256, 0, 3); \
        __builtin_prefetch(_pf + 384, 0, 3); \
    } \
} while (0)

#define DEFINE_SME2_I32_FLUSH_KERNELS(SUFFIX, STEP_MACRO) \
LUT_KV_TARGET_SME2 __arm_locally_streaming __arm_new("za") __arm_new("zt0") \
static void sme2_i32_flush_supertile_le4##SUFFIX(sme2_i32_supertile_ws_t *ws, \
                                                 int nq, \
                                                 const uint8_t zt_v_lut[64]) { \
    svbool_t pg8    = svptrue_b8(); \
    svbool_t pg32   = svptrue_b32(); \
    svbool_t pg_q   = svwhilelt_b8(0, nq * 4); \
    svint32_t zzero = svdup_s32(0); \
    svldr_zt(0, zt_v_lut); \
    for (int b = 0; b < 4; ++b) { \
        int njobs = ws->njobs[b]; \
        if (njobs == 0) continue; \
        SME2_I32_CLEAR_DIRTY_BINS(pg32, zzero, ws, b); \
        for (int j = 0; j < njobs; ++j) { \
            uint16_t nm = ws->nz_mask[b][j]; \
            if (!nm) continue; \
            SME2_I32_PREFETCH_V(ws, b, j, njobs); \
            const uint8_t *wg_base = ws->wg_arena + ws->wg_off[b][j]; \
            const uint8_t *vp_e = &ws->vp_qs_pair[b][j][0][0][0]; \
            const uint8_t *vp_o = &ws->vp_qs_pair[b][j][1][0][0]; \
            svzero_za(); \
            svuint8_t w0123 = svld1_vnum_u8(pg8, wg_base, 0); \
            svuint8_t w4567 = svld1_vnum_u8(pg8, wg_base, 1); \
            STEP_MACRO(pg8, pg_q, 0, w0123,                      w4567,                      vp_e, vp_o); \
            STEP_MACRO(pg8, pg_q, 1, svext_u8(w0123, w0123, 16), svext_u8(w4567, w4567, 16), vp_e, vp_o); \
            STEP_MACRO(pg8, pg_q, 2, svext_u8(w0123, w0123, 32), svext_u8(w4567, w4567, 32), vp_e, vp_o); \
            STEP_MACRO(pg8, pg_q, 3, svext_u8(w0123, w0123, 48), svext_u8(w4567, w4567, 48), vp_e, vp_o); \
            int32_t (*bins_b)[32] = ws->local_bins[b]; \
            const uint16_t *bj = ws->bin_id[b][j]; \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 0); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 1); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 2); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 3); \
        } \
    } \
} \
\
LUT_KV_TARGET_SME2 __arm_locally_streaming __arm_new("za") __arm_new("zt0") \
static void sme2_i32_flush_supertile_le8##SUFFIX(sme2_i32_supertile_ws_t *ws, \
                                                 int nq, \
                                                 const uint8_t zt_v_lut[64]) { \
    svbool_t pg8    = svptrue_b8(); \
    svbool_t pg32   = svptrue_b32(); \
    svbool_t pg_q   = svwhilelt_b8(0, nq * 4); \
    svint32_t zzero = svdup_s32(0); \
    svldr_zt(0, zt_v_lut); \
    for (int b = 0; b < 4; ++b) { \
        int njobs = ws->njobs[b]; \
        if (njobs == 0) continue; \
        SME2_I32_CLEAR_DIRTY_BINS(pg32, zzero, ws, b); \
        for (int j = 0; j < njobs; ++j) { \
            uint16_t nm = ws->nz_mask[b][j]; \
            if (!nm) continue; \
            SME2_I32_PREFETCH_V(ws, b, j, njobs); \
            const uint8_t *wg_base = ws->wg_arena + ws->wg_off[b][j]; \
            const uint8_t *vp_e = &ws->vp_qs_pair[b][j][0][0][0]; \
            const uint8_t *vp_o = &ws->vp_qs_pair[b][j][1][0][0]; \
            svzero_za(); \
            { \
                svuint8_t w01 = svld1_vnum_u8(pg8, wg_base, 0); \
                svuint8_t w45 = svld1_vnum_u8(pg8, wg_base, 2); \
                STEP_MACRO(pg8, pg_q, 0, w01,                    w45,                    vp_e, vp_o); \
                STEP_MACRO(pg8, pg_q, 1, svext_u8(w01, w01, 32), svext_u8(w45, w45, 32), vp_e, vp_o); \
            } \
            { \
                svuint8_t w23 = svld1_vnum_u8(pg8, wg_base, 1); \
                svuint8_t w67 = svld1_vnum_u8(pg8, wg_base, 3); \
                STEP_MACRO(pg8, pg_q, 2, w23,                    w67,                    vp_e, vp_o); \
                STEP_MACRO(pg8, pg_q, 3, svext_u8(w23, w23, 32), svext_u8(w67, w67, 32), vp_e, vp_o); \
            } \
            int32_t (*bins_b)[32] = ws->local_bins[b]; \
            const uint16_t *bj = ws->bin_id[b][j]; \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 0); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 1); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 2); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 3); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 4); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 5); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 6); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 7); \
        } \
    } \
} \
\
LUT_KV_TARGET_SME2 __arm_locally_streaming __arm_new("za") __arm_new("zt0") \
static void sme2_i32_flush_supertile_gt8##SUFFIX(sme2_i32_supertile_ws_t *ws, \
                                                 int nq, \
                                                 const uint8_t zt_v_lut[64]) { \
    svbool_t pg8    = svptrue_b8(); \
    svbool_t pg32   = svptrue_b32(); \
    svbool_t pg_q   = svwhilelt_b8(0, nq * 4); \
    svint32_t zzero = svdup_s32(0); \
    svldr_zt(0, zt_v_lut); \
    for (int b = 0; b < 4; ++b) { \
        int njobs = ws->njobs[b]; \
        if (njobs == 0) continue; \
        SME2_I32_CLEAR_DIRTY_BINS(pg32, zzero, ws, b); \
        for (int j = 0; j < njobs; ++j) { \
            uint16_t nm = ws->nz_mask[b][j]; \
            if (!nm) continue; \
            SME2_I32_PREFETCH_V(ws, b, j, njobs); \
            const uint8_t *wg_base = ws->wg_arena + ws->wg_off[b][j]; \
            const uint8_t *vp_e = &ws->vp_qs_pair[b][j][0][0][0]; \
            const uint8_t *vp_o = &ws->vp_qs_pair[b][j][1][0][0]; \
            svzero_za(); \
            STEP_MACRO(pg8, pg_q, 0, svld1_vnum_u8(pg8, wg_base, 0), svld1_vnum_u8(pg8, wg_base, 4), vp_e, vp_o); \
            STEP_MACRO(pg8, pg_q, 1, svld1_vnum_u8(pg8, wg_base, 1), svld1_vnum_u8(pg8, wg_base, 5), vp_e, vp_o); \
            STEP_MACRO(pg8, pg_q, 2, svld1_vnum_u8(pg8, wg_base, 2), svld1_vnum_u8(pg8, wg_base, 6), vp_e, vp_o); \
            STEP_MACRO(pg8, pg_q, 3, svld1_vnum_u8(pg8, wg_base, 3), svld1_vnum_u8(pg8, wg_base, 7), vp_e, vp_o); \
            int32_t (*bins_b)[32] = ws->local_bins[b]; \
            const uint16_t *bj = ws->bin_id[b][j]; \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm,  0); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm,  1); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm,  2); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm,  3); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm,  4); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm,  5); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm,  6); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm,  7); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm,  8); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm,  9); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 10); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 11); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 12); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 13); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 14); \
            SME2_I32_ACC_LOCAL_BIN(pg32, zzero, bins_b, bj, nm, 15); \
        } \
    } \
}

DEFINE_SME2_I32_FLUSH_KERNELS(_uzp,    SME2_PV_STEP)
DEFINE_SME2_I32_FLUSH_KERNELS(_direct, SME2_PV_STEP_DIRECT)

#undef DEFINE_SME2_I32_FLUSH_KERNELS
#undef SME2_I32_PREFETCH_V
#undef SME2_I32_CLEAR_DIRTY_BINS
#undef SME2_I32_ACC_LOCAL_BIN
#undef SME2_PV_STEP_DIRECT
#undef SME2_PV_STEP

static inline void sme2_i32_flush_supertile_dispatch(sme2_i32_supertile_ws_t *ws,
                                                     int nq,
                                                     const uint8_t zt_v_lut[64],
                                                     int v_sme2_layout) {
    if (v_sme2_layout) {
        if (nq <= 4)      sme2_i32_flush_supertile_le4_direct(ws, nq, zt_v_lut);
        else if (nq <= 8) sme2_i32_flush_supertile_le8_direct(ws, nq, zt_v_lut);
        else              sme2_i32_flush_supertile_gt8_direct(ws, nq, zt_v_lut);
    } else {
        if (nq <= 4)      sme2_i32_flush_supertile_le4_uzp(ws, nq, zt_v_lut);
        else if (nq <= 8) sme2_i32_flush_supertile_le8_uzp(ws, nq, zt_v_lut);
        else              sme2_i32_flush_supertile_gt8_uzp(ws, nq, zt_v_lut);
    }
}

/* ============================================================================
 * Phase 2A (`PSTATE.SM = 1`, Zero-FP All-Integer 2D Matrix `QK^T`):
 *   `ZT0 + LUTI2 + SMOPA` directly over unmodified `lut_k_page64_t::codes[b][sg][64]`
 *   (`0` `uzp/and/lsr` unpack instructions in `sg = 0..7` + 4-row `svread_hor_za32_s32_vg4`
 *   drain + `svmullb/svmullt` free subpage 0/1 deinterleave).
 *   Bounds: `|q_i8| <= 102`, `|k_i8| <= 10` -> `|D_b| <= 32,640 <= INT16_MAX`,
 *   `|w_i32| <= 16,383` -> `4 * 32,640 * 16,383 = 2.139e9 < INT32_MAX` (zero overflow).
 * ============================================================================ */

LUT_KV_TARGET_NEON
static void sme2_prepare_qk_qtile_i32(const prepared_q_t *pq,
                                      int nq,
                                      sme2_qk_qtile_i32_t *qt) {
    float sign[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    lut_kv_hadamard_sign128(sign);
    memset(qt, 0, sizeof(*qt));

    for (int qi = 0; qi < nq; ++qi) {
        float q_rot[LUT_KV_D_HEAD] __attribute__((aligned(64)));
        for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
            vst1q_f32(q_rot + i,
                      vmulq_f32(vld1q_f32(pq[qi].q_raw_scaled_idx28 + i), vld1q_f32(sign + i)));
        }
        fwht128_neon(q_rot);

        float q_sc[4], peak_sc = 0.0f;
        for (int b = 0; b < 4; ++b) {
            const float *qb = q_rot + 32 * b;
            float32x4_t m0 = vmaxq_f32(vabsq_f32(vld1q_f32(qb +  0)), vabsq_f32(vld1q_f32(qb +  4)));
            float32x4_t m1 = vmaxq_f32(vabsq_f32(vld1q_f32(qb +  8)), vabsq_f32(vld1q_f32(qb + 12)));
            float32x4_t m2 = vmaxq_f32(vabsq_f32(vld1q_f32(qb + 16)), vabsq_f32(vld1q_f32(qb + 20)));
            float32x4_t m3 = vmaxq_f32(vabsq_f32(vld1q_f32(qb + 24)), vabsq_f32(vld1q_f32(qb + 28)));
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
            if (amax <= 1e-30f) {
                q_sc[b] = 0.0f;
            } else {
                float inv = 102.0f / amax;
                q_sc[b] = amax * (LUT_KV_SME2_NF2_K10_ALPHA / 102.0f);
                if (q_sc[b] > peak_sc) peak_sc = q_sc[b];
                for (int sg = 0; sg < 8; ++sg) {
                    int32x4_t r = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(qb + 4 * sg), inv));
                    int16x4_t s16 = vmax_s16(vdup_n_s16(-102), vmin_s16(vdup_n_s16(102), vqmovn_s32(r)));
                    qt->q_vnni[b][sg][4 * qi + 0] = (int8_t)vget_lane_s16(s16, 0);
                    qt->q_vnni[b][sg][4 * qi + 1] = (int8_t)vget_lane_s16(s16, 1);
                    qt->q_vnni[b][sg][4 * qi + 2] = (int8_t)vget_lane_s16(s16, 2);
                    qt->q_vnni[b][sg][4 * qi + 3] = (int8_t)vget_lane_s16(s16, 3);
                }
            }
        }
        int k_frac = (int)pq[qi].qk_k_frac;
        int e = 0;
        frexpf(peak_sc, &e);
        int f32 = (peak_sc == 0.0f || (k_frac - e - 1) > 24) ? 24 : (k_frac - e - 1);
        if (f32 < -12) f32 = -12;
        float g32 = ldexpf(1.0f, f32 + 15 - k_frac);
        while (nearbyintf(peak_sc * g32) > 16383.0f) {
            --f32;
            g32 *= 0.5f;
        }
        for (int b = 0; b < 4; ++b) {
            qt->w_i32[b][qi] = (int16_t)nearbyintf(q_sc[b] * g32);
        }
        qt->neg_rshift32[qi] = -f32;
    }
}

LUT_KV_TARGET_SME2 __arm_locally_streaming __arm_new("za") __arm_new("zt0") __attribute__((noinline))
static void sme2_score_qk_tile_i32(const lut_k_page64_t *k_pool,
                                   const lut_v_page64_t *v_pool,
                                   const int32_t *table,
                                   int p_start,
                                   int np,
                                   int p_end_total,
                                   const sme2_qk_qtile_i32_t *qt,
                                   int nq,
                                   const uint8_t zt_k_lut[64],
                                   int16_t scores_st[][LUT_KV_SME2_Q_TILE + 1][64],
                                   int32_t acc32_scr[LUT_KV_SME2_Q_TILE][80]) {
    svbool_t pg8   = svptrue_b8();
    svbool_t pg16  = svptrue_b16();
    svbool_t pg32  = svptrue_b32();
    svbool_t pg_q  = svwhilelt_b8(0, nq * 4);
    const int nq_quads = (nq + 3) >> 2;
    svldr_zt(0, zt_k_lut);

    for (int s = 0; s < np; ++s) {
        int p_cur = p_start + s;
        int phys  = table ? (int)table[p_cur] : p_cur;
        if (p_cur + 3 < p_end_total) {
            int pf = table ? (int)table[p_cur + 3] : (p_cur + 3);
            const uint8_t *kb = (const uint8_t *)&k_pool[pf];
            for (int off = 0; off < 2560; off += 256) __builtin_prefetch(kb + off, 0, 2);
        }
        if (v_pool) {
            const uint8_t *ve = (const uint8_t *)v_pool[phys].exp;
            __builtin_prefetch(ve +   0, 0, 2);
            __builtin_prefetch(ve + 128, 0, 2);
        }
        const lut_k_page64_t *kp = &k_pool[phys];

        for (int b = 0; b < 4; ++b) {
            svzero_za();
            #pragma clang loop unroll(full)
            for (int sg = 0; sg < 8; ++sg) {
                svint8_t   qv = svld1_s8(pg8, qt->q_vnni[b][sg]);
                svint8x4_t kv = svluti2_lane_zt_s8_x4(0, svld1_u8(pg8, kp->codes[b][sg]), 0);
                svmopa_za32_s8_m(0, pg_q, pg8, qv, svget4_s8(kv, 0));
                svmopa_za32_s8_m(1, pg_q, pg8, qv, svget4_s8(kv, 1));
                svmopa_za32_s8_m(2, pg_q, pg8, qv, svget4_s8(kv, 2));
                svmopa_za32_s8_m(3, pg_q, pg8, qv, svget4_s8(kv, 3));
            }
            svint16_t hs0  = svld1_s16(pg16, kp->fixed_scales[b] +  0);
            svint16_t hs1  = svld1_s16(pg16, kp->fixed_scales[b] + 32);
            svint16_t h_01 = svzip1_s16(hs0, hs1);
            svint16_t h_23 = svzip2_s16(hs0, hs1);

            for (int qd = 0; qd < nq_quads; ++qd) {
                uint32_t qb = (uint32_t)(4 * qd);
                svint32x4_t t0 = svread_hor_za32_s32_vg4(0, qb);
                svint32x4_t t1 = svread_hor_za32_s32_vg4(1, qb);
                svint32x4_t t2 = svread_hor_za32_s32_vg4(2, qb);
                svint32x4_t t3 = svread_hor_za32_s32_vg4(3, qb);

                #define SME2_QK_DRAIN_LANE(ln) do { \
                    int qi_ = (int)qb + (ln); \
                    if (qi_ < nq) { \
                        int16_t w_ = qt->w_i32[b][qi_]; \
                        svint16_t m01_ = svqrdmulh_n_s16(h_01, w_); \
                        svint16_t m23_ = svqrdmulh_n_s16(h_23, w_); \
                        svint16_t d01_ = svuzp1_s16(svreinterpret_s16_s32(svget4_s32(t0, (ln))), \
                                                    svreinterpret_s16_s32(svget4_s32(t1, (ln)))); \
                        svint16_t d23_ = svuzp1_s16(svreinterpret_s16_s32(svget4_s32(t2, (ln))), \
                                                    svreinterpret_s16_s32(svget4_s32(t3, (ln)))); \
                        if (b == 0) { \
                            svst1_s32(pg32, acc32_scr[qi_] +  0, svmullb_s32(d01_, m01_)); \
                            svst1_s32(pg32, acc32_scr[qi_] + 16, svmullt_s32(d01_, m01_)); \
                            svst1_s32(pg32, acc32_scr[qi_] + 32, svmullb_s32(d23_, m23_)); \
                            svst1_s32(pg32, acc32_scr[qi_] + 48, svmullt_s32(d23_, m23_)); \
                        } else if (b < 3) { \
                            svst1_s32(pg32, acc32_scr[qi_] +  0, svmlalb_s32(svld1_s32(pg32, acc32_scr[qi_] +  0), d01_, m01_)); \
                            svst1_s32(pg32, acc32_scr[qi_] + 16, svmlalt_s32(svld1_s32(pg32, acc32_scr[qi_] + 16), d01_, m01_)); \
                            svst1_s32(pg32, acc32_scr[qi_] + 32, svmlalb_s32(svld1_s32(pg32, acc32_scr[qi_] + 32), d23_, m23_)); \
                            svst1_s32(pg32, acc32_scr[qi_] + 48, svmlalt_s32(svld1_s32(pg32, acc32_scr[qi_] + 48), d23_, m23_)); \
                        } else { \
                            svint32_t vsh_ = svdup_s32(qt->neg_rshift32[qi_]); \
                            svint32_t s0l_ = svqrshl_s32_x(pg32, svmlalb_s32(svld1_s32(pg32, acc32_scr[qi_] +  0), d01_, m01_), vsh_); \
                            svint32_t s1l_ = svqrshl_s32_x(pg32, svmlalt_s32(svld1_s32(pg32, acc32_scr[qi_] + 16), d01_, m01_), vsh_); \
                            svint32_t s0h_ = svqrshl_s32_x(pg32, svmlalb_s32(svld1_s32(pg32, acc32_scr[qi_] + 32), d23_, m23_), vsh_); \
                            svint32_t s1h_ = svqrshl_s32_x(pg32, svmlalt_s32(svld1_s32(pg32, acc32_scr[qi_] + 48), d23_, m23_), vsh_); \
                            svst1_s16(pg16, scores_st[s][qi_] +  0, svmax_n_s16_x(pg16, svuzp1_s16(svqxtnb_s32(s0l_), svqxtnb_s32(s0h_)), -32767)); \
                            svst1_s16(pg16, scores_st[s][qi_] + 32, svmax_n_s16_x(pg16, svuzp1_s16(svqxtnb_s32(s1l_), svqxtnb_s32(s1h_)), -32767)); \
                        } \
                    } \
                } while (0)
                SME2_QK_DRAIN_LANE(0);
                SME2_QK_DRAIN_LANE(1);
                SME2_QK_DRAIN_LANE(2);
                SME2_QK_DRAIN_LANE(3);
                #undef SME2_QK_DRAIN_LANE
            }
        }
    }
}

static inline void sme2_flush_supertile_dispatch(const sme2_supertile_queue_t *q_st,
                                                 int nq,
                                                 lut_kv_partial_t *parts,
                                                 const uint8_t zt_v_lut[64]) {
    if (nq <= 4)      sme2_flush_supertile_le4(q_st, nq, parts, zt_v_lut);
    else if (nq <= 8) sme2_flush_supertile_le8(q_st, nq, parts, zt_v_lut);
    else              sme2_flush_supertile_gt8(q_st, nq, parts, zt_v_lut);
}

/* ============================================================================
 * Super-Tile Orchestrator (`Phase 1 NEON` -> `Phase 2 SME2`, FP32-partial path)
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
    int16_t peaks_st[LUT_KV_SME2_MAX_SP][LUT_KV_SME2_Q_TILE][2];

    /* 1. Tight cache-streaming 4Q/3Q/2Q/1Q QK pass with K-page prefetch & in-register peaks */
    for (int p = p0; p < p1; ++p) {
        if (p + 2 < src->packed_pages) {
            int pf_k = src->table ? src->table[p + 2] : (p + 2);
            if (src->k_bits == LUT_KV_K_BITS_NF1) prefetch_k_nf1_page_neon(src->k_nf1 + pf_k);
            else                                  prefetch_k_page_neon(src->k + pf_k);
            if (tau_idx28 == INT32_MIN)           sme2_prefetch_v_page_l2(src->v + pf_k);
        }
        if (p < src->packed_pages) {
            int s = p - p0;
            int phys = src->table ? src->table[p] : p;
            int q = 0;
            if (src->k_bits == LUT_KV_K_BITS_NF1) {
                const lut_k_nf1_page64_t *kp1 = src->k_nf1 + phys;
                for (; q + 4 <= nq; q += 4) {
                    neon_score_page_4q_nf1_peaks_idx28(pq + q, kp1, &scores_st[s][q], &peaks_st[s][q]);
                }
                if (q + 3 <= nq) {
                    neon_score_page_3q_nf1_peaks_idx28(pq + q, kp1, &scores_st[s][q], &peaks_st[s][q]);
                    q += 3;
                }
                for (; q + 2 <= nq; q += 2) {
                    neon_score_page_2q_nf1_peaks_idx28(pq + q, kp1,
                                                       scores_st[s][q], scores_st[s][q + 1],
                                                       peaks_st[s][q], peaks_st[s][q + 1]);
                }
                for (; q < nq; ++q) {
                    neon_score_page_1q_nf1_peaks_idx28(pq + q, kp1, scores_st[s][q], peaks_st[s][q]);
                }
            } else {
                const lut_k_page64_t *kp2 = src->k + phys;
                for (; q + 4 <= nq; q += 4) {
                    neon_score_page_4q_peaks_idx28(pq + q, kp2, &scores_st[s][q], &peaks_st[s][q]);
                }
                if (q + 3 <= nq) {
                    neon_score_page_3q_peaks_idx28(pq + q, kp2, &scores_st[s][q], &peaks_st[s][q]);
                    q += 3;
                }
                for (; q + 2 <= nq; q += 2) {
                    neon_score_page_2q_peaks_idx28(pq + q, kp2,
                                                   scores_st[s][q], scores_st[s][q + 1],
                                                   peaks_st[s][q], peaks_st[s][q + 1]);
                }
                for (; q < nq; ++q) {
                    neon_score_page_1q_peaks_idx28(pq + q, kp2, scores_st[s][q], peaks_st[s][q]);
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

    const int q_quads   = (nq + 3) >> 2;
    const int w_stride  = (nq <= 4) ? 16 : ((nq <= 8) ? 32 : 64);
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
        const int have_peaks = (p < src->packed_pages && raw_count == 0 && count == 64);

        if (__builtin_expect(!have_peaks, 0)) {
            for (int q = 0; q < nq; ++q) {
                for (int t = 0; t < raw_count; ++t) {
                    const float *kr = raw + (size_t)t * LUT_KV_D_HEAD;
                    float dot = 0.0f;
                    for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq[q].q_raw_scaled_idx28[j] * kr[j];
                    scores_st[s][q][t] = float_idx28_to_i16_sat(dot - pq[q].q_mu_idx28);
                }
                for (int t = count; t < 64; ++t) scores_st[s][q][t] = INT16_MIN;
                peaks_st[s][q][0] = neon_max32_i16(scores_st[s][q]);
                peaks_st[s][q][1] = cnt_arr[1] > 0 ? neon_max32_i16(scores_st[s][q] + 32) : (int16_t)INT16_MIN;
            }
        }

        int page_active[LUT_KV_SME2_Q_TILE];
        int any_page_active = 0;

        for (int q = 0; q < nq; ++q) {
            int16_t p0_pk = peaks_st[s][q][0];
            int16_t p1_pk = cnt_arr[1] > 0 ? peaks_st[s][q][1] : (int16_t)INT16_MIN;
            int16_t page_max = (cnt_arr[1] > 0 && p1_pk > p0_pk) ? p1_pk : p0_pk;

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

            int16x8_t u_reg[LUT_KV_SME2_Q_TILE][4];
            uint8_t   active_qs[LUT_KV_SME2_Q_TILE];
            int       na = 0;

            for (int q = 0; q < nq; ++q) {
                if (!page_active[q]) continue;
                int16_t peak = peaks_st[s][q][sub];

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

                int32_t delta_p = (int32_t)peak - (int32_t)cur_rmax[q];
                if (delta_p < -3612) continue;

                const int16_t *sc_ptr = scores_st[s][q] + sub * 32;
                int16x8_t vrm = vdupq_n_s16(cur_rmax[q]);
                int16x8_t u0 = vqsubq_s16(vld1q_s16(sc_ptr +  0), vrm);
                int16x8_t u1 = vqsubq_s16(vld1q_s16(sc_ptr +  8), vrm);
                int16x8_t u2 = vqsubq_s16(vld1q_s16(sc_ptr + 16), vrm);
                int16x8_t u3 = vqsubq_s16(vld1q_s16(sc_ptr + 24), vrm);

                int e_p = floor_exp_idx28(delta_p);
                int16_t bias_p = (int16_t)(28 * e_p - 58);
                uint8x16_t w0 = neon_weights16_idx28(lut, u0, u1, bias_p, valid_lo);
                uint8x16_t w1 = neon_weights16_idx28(lut, u2, u3, bias_p, valid_hi);
                int sum = (int)vaddlvq_u8(vaddq_u8(w0, w1));
                if (!sum) continue;
                cur_denom[q] += sme2_fast_ldexp_sum(sum, e_p - 1);

                u_reg[na][0] = u0;
                u_reg[na][1] = u1;
                u_reg[na][2] = u2;
                u_reg[na][3] = u3;
                active_qs[na++] = (uint8_t)q;
            }

            if (na == 0) continue;

            for (int b = 0; b < 4; ++b) {
                uint8x16_t ex0 = vld1q_u8(vp->exp[sub][b] +  0);
                uint8x16_t ex1 = vld1q_u8(vp->exp[sub][b] + 16);
                uint8x16_t m0  = vandq_u8(vcgtq_u8(ex0, vz8), valid_lo);
                uint8x16_t m1  = vandq_u8(vcgtq_u8(ex1, vz8), valid_hi);
                if (!vmaxvq_u8(vorrq_u8(m0, m1))) continue;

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

                uint8x16_t wq_lo_v[LUT_KV_SME2_Q_TILE];
                uint8x16_t wq_hi_v[LUT_KV_SME2_Q_TILE];
                uint32_t nz_mask = 0;

                for (int ai = 0; ai < na; ++ai) {
                    int q = active_qs[ai];
                    int16x8_t adj0 = vbslq_s16(zm0, vninf16, vmaxq_s16(vqaddq_s16(u_reg[ai][0], ev0), vmin_act));
                    int16x8_t adj1 = vbslq_s16(zm1, vninf16, vmaxq_s16(vqaddq_s16(u_reg[ai][1], ev1), vmin_act));
                    int16x8_t adj2 = vbslq_s16(zm2, vninf16, vmaxq_s16(vqaddq_s16(u_reg[ai][2], ev2), vmin_act));
                    int16x8_t adj3 = vbslq_s16(zm3, vninf16, vmaxq_s16(vqaddq_s16(u_reg[ai][3], ev3), vmin_act));

                    int16_t p_tilde = vmaxvq_s16(vmaxq_s16(vmaxq_s16(adj0, adj1), vmaxq_s16(adj2, adj3)));
                    if (p_tilde >= -3612) {
                        int e_tb = floor_exp_idx28((int32_t)p_tilde);
                        int16_t bias_tb = (int16_t)(28 * e_tb - 58);
                        wq_lo_v[q] = neon_weights16_idx28(lut, adj0, adj1, bias_tb, m0);
                        wq_hi_v[q] = neon_weights16_idx28(lut, adj2, adj3, bias_tb, m1);
                        job->scale_q[q] = sme2_fast_pow2i(e_tb - 2);
                        nz_mask |= (1u << q);
                    }
                }

                if (!nz_mask) continue;

                job->wg_off    = q_st->wg_used;
                q_st->wg_used += (uint32_t)(8 * w_stride);

                if (q_quads == 1) {
                    uint8x16_t wl0 = (nz_mask & 1u) ? wq_lo_v[0] : vzero8;
                    uint8x16_t wl1 = (nz_mask & 2u) ? wq_lo_v[1] : vzero8;
                    uint8x16_t wl2 = (nz_mask & 4u) ? wq_lo_v[2] : vzero8;
                    uint8x16_t wl3 = (nz_mask & 8u) ? wq_lo_v[3] : vzero8;
                    uint8x16_t wh0 = (nz_mask & 1u) ? wq_hi_v[0] : vzero8;
                    uint8x16_t wh1 = (nz_mask & 2u) ? wq_hi_v[1] : vzero8;
                    uint8x16_t wh2 = (nz_mask & 4u) ? wq_hi_v[2] : vzero8;
                    uint8x16_t wh3 = (nz_mask & 8u) ? wq_hi_v[3] : vzero8;
                    sme2_neon_pack_4q_stride16(wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3, wg_dst);
                } else {
                    for (int qd = 0; qd < q_quads; ++qd) {
                        int qb = 4 * qd;
                        uint32_t qm = (nz_mask >> qb) & 0xFu;
                        if (!qm) {
                            for (int g = 0; g < 8; ++g) vst1q_u8(wg_dst + g * w_stride + 16 * qd, vzero8);
                            continue;
                        }
                        uint8x16_t wl0 = (qm & 1u) ? wq_lo_v[qb + 0] : vzero8;
                        uint8x16_t wl1 = (qm & 2u) ? wq_lo_v[qb + 1] : vzero8;
                        uint8x16_t wl2 = (qm & 4u) ? wq_lo_v[qb + 2] : vzero8;
                        uint8x16_t wl3 = (qm & 8u) ? wq_lo_v[qb + 3] : vzero8;
                        uint8x16_t wh0 = (qm & 1u) ? wq_hi_v[qb + 0] : vzero8;
                        uint8x16_t wh1 = (qm & 2u) ? wq_hi_v[qb + 1] : vzero8;
                        uint8x16_t wh2 = (qm & 4u) ? wq_hi_v[qb + 2] : vzero8;
                        uint8x16_t wh3 = (qm & 8u) ? wq_hi_v[qb + 3] : vzero8;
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
    sme2_init_zt_v_lut(zt_v_lut);

    static LUT_KV_SME2_TLS sme2_supertile_queue_t tls_q_st __attribute__((aligned(64)));
    static LUT_KV_SME2_TLS int16_t tls_scores_st[LUT_KV_SME2_MAX_SP][LUT_KV_SME2_Q_TILE + 1][64] __attribute__((aligned(64)));

    const int super_pages = LUT_KV_SME2_MAX_SP;
    for (int p0 = start; p0 < end; p0 += super_pages) {
        int p1 = (p0 + super_pages < end) ? (p0 + super_pages) : end;
        for (int qb = 0; qb < n_q; qb += LUT_KV_SME2_Q_TILE) {
            int nq = (n_q - qb < LUT_KV_SME2_Q_TILE) ? (n_q - qb) : LUT_KV_SME2_Q_TILE;
            int total_jobs = sme2_prepare_supertile_neon_idx28(src, pq + qb, nq, p0, p1,
                                                               &lut, tau_idx28, parts + qb,
                                                               prof, tls_scores_st, &tls_q_st);
            if (total_jobs > 0) {
                sme2_flush_supertile_dispatch(&tls_q_st, nq, parts + qb, zt_v_lut);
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
            if (prepare_query_lut(cache, q_in + (size_t)(base + q) * LUT_KV_D_HEAD, scale, pq + q)) return -1;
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
