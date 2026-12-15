/* Linux AArch64 page kernels. All functions that use the optional ISA are
 * target-specific so the public dispatcher and C reference can use Armv8-A. */

typedef struct {
    const lut_k_page64_t *k;
    const lut_k_nf1_page64_t *k_nf1;
    const lut_v_page64_t *v;
    const int32_t *table;
    const float *k_sink;
    const float *k_tail;
    int k_bits;
    int sink_len;
    int packed_pages;
    int tokens;                 /* zero for a range containing only full pages */
} neon_page_source_t;

typedef struct {
    uint8x16x4_t lo;
    uint8x16x4_t hi;
} neon_exp_table_t;

#define NEON_INLINE static inline LUT_KV_TARGET_NEON __attribute__((always_inline))

NEON_INLINE uint8x16_t neon_lut_sum(uint8x16_t codes, uint8x16_t lut_lo, uint8x16_t lut_hi) {
    uint8x16_t lo = vqtbl1q_u8(lut_lo, vandq_u8(codes, vdupq_n_u8(15)));
    uint8x16_t hi = vqtbl1q_u8(lut_hi, vshrq_n_u8(codes, 4));
    return vaddq_u8(lo, hi);  /* maximum 126 + 126 = 252 */
}

NEON_INLINE void neon_scale_scores(float32x4_t dst[2], uint16x8_t sum,
                                   const uint16_t *scales, float qscale) {
    int16x8_t z = vreinterpretq_s16_u16(vsubq_u16(sum, vdupq_n_u16(1008)));
    float16x8_t hs = vreinterpretq_f16_u16(vld1q_u16(scales));
    float32x4_t z0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(z)));
    float32x4_t z1 = vcvtq_f32_s32(vmovl_high_s16(z));
    dst[0] = vfmaq_f32(dst[0], z0, vmulq_n_f32(vcvt_f32_f16(vget_low_f16(hs)), qscale));
    dst[1] = vfmaq_f32(dst[1], z1, vmulq_n_f32(vcvt_f32_f16(vget_high_f16(hs)), qscale));
}

NEON_INLINE void neon_scale_scores_nf1(float32x4_t dst[2], uint16x8_t sum,
                                       const uint16_t *scales, float qscale) {
    int16x8_t z = vreinterpretq_s16_u16(vsubq_u16(sum, vdupq_n_u16(504)));
    float16x8_t hs = vreinterpretq_f16_u16(vld1q_u16(scales));
    float32x4_t z0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(z)));
    float32x4_t z1 = vcvtq_f32_s32(vmovl_high_s16(z));
    dst[0] = vfmaq_f32(dst[0], z0, vmulq_n_f32(vcvt_f32_f16(vget_low_f16(hs)), qscale));
    dst[1] = vfmaq_f32(dst[1], z1, vmulq_n_f32(vcvt_f32_f16(vget_high_f16(hs)), qscale));
}

NEON_INLINE void neon_update_max(lut_kv_partial_t *part, float peak) {
    if (part->row_max > -INFINITY) {
        float alpha = exp2f(part->row_max - peak);
        part->denominator *= alpha;
        for (int j = 0; j < LUT_KV_D_HEAD; j += 4)
            vst1q_f32(part->acc + j, vmulq_n_f32(vld1q_f32(part->acc + j), alpha));
    }
    part->row_max = peak;
}


enum { LUT_KV_NEON_Q_TILE = 8 };

static const uint8_t k_neon_iota32[32] __attribute__((aligned(32))) = {
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
};

NEON_INLINE int16x8_t neon_f32x8_to_s16_idx28(float32x4_t lo, float32x4_t hi) {
    int16x8_t s = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(lo)),
                               vqmovn_s32(vcvtnq_s32_f32(hi)));
    return vmaxq_s16(s, vdupq_n_s16(-32767));
}

NEON_INLINE void neon_accum_scaled_pre_f32(float32x4_t dst[2],
                                           uint16x8_t sum,
                                           float32x4_t hs_lo,
                                           float32x4_t hs_hi,
                                           float qscale) {
    int16x8_t z = vreinterpretq_s16_u16(vsubq_u16(sum, vdupq_n_u16(1008)));
    float32x4_t z0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(z)));
    float32x4_t z1 = vcvtq_f32_s32(vmovl_high_s16(z));
    dst[0] = vfmaq_f32(dst[0], z0, vmulq_n_f32(hs_lo, qscale));
    dst[1] = vfmaq_f32(dst[1], z1, vmulq_n_f32(hs_hi, qscale));
}

NEON_INLINE void neon_accum_scaled_pre_f32_nf1(float32x4_t dst[2],
                                               uint16x8_t sum,
                                               float32x4_t hs_lo,
                                               float32x4_t hs_hi,
                                               float qscale) {
    int16x8_t z = vreinterpretq_s16_u16(vsubq_u16(sum, vdupq_n_u16(504)));
    float32x4_t z0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(z)));
    float32x4_t z1 = vcvtq_f32_s32(vmovl_high_s16(z));
    dst[0] = vfmaq_f32(dst[0], z0, vmulq_n_f32(hs_lo, qscale));
    dst[1] = vfmaq_f32(dst[1], z1, vmulq_n_f32(hs_hi, qscale));
}

/* SRSHL rounds half up. Subtract one on a tie when the lower integer is even. */
NEON_INLINE int32x4_t neon_qk_rne(int32x4_t x, int f) {
    int32x4_t half = vdupq_n_s32(1 << (f - 1));
    int32x4_t mask = vdupq_n_s32((1 << (f + 1)) - 1);
    int32x4_t corr = vreinterpretq_s32_u32(vceqq_s32(vandq_s32(x, mask), half));
    return vaddq_s32(vrshlq_s32(x, vdupq_n_s32(-f)), corr);
}

NEON_INLINE void neon_fold_qk_i32(int32x4_t acc[8], const uint16x8_t sums[4], const int16_t *h,
                                   const prepared_q_t *pq, int b) {
    for (int i = 0; i < 4; ++i) {
        int offset = (i / 2) * 32 + (i % 2) * 8;
        int16x8_t m = vqrdmulhq_n_s16(vld1q_s16(h + offset), pq->qk_i32_w[b]);
        int16x8_t z = vreinterpretq_s16_u16(vsubq_u16(sums[i], vdupq_n_u16(1008)));
        int32x4_t lo = b ? acc[2 * i] : vdupq_n_s32(0);
        int32x4_t hi = b ? acc[2 * i + 1] : vdupq_n_s32(0);
        acc[2 * i]     = vmlal_s16(lo, vget_low_s16(z), vget_low_s16(m));
        acc[2 * i + 1] = vmlal_high_s16(hi, z, m);
    }
}

NEON_INLINE void neon_finish_qk_i32(const int32x4_t acc[8], int f,
                                    int16_t *scores_t,
                                    int16_t *max_ev, int16_t *max_od) {
    int16x8_t result[4];
    for (int i = 0; i < 4; ++i) {
        int32x4_t lo = neon_qk_rne(acc[2 * i], f);
        int32x4_t hi = neon_qk_rne(acc[2 * i + 1], f);
        int16x8_t s = vqmovn_high_s32(vqmovn_s32(lo), hi);
        result[i] = vmaxq_s16(s, vdupq_n_s16(-32767));
        vst1q_s16(scores_t + (i / 2) * 32 + (i % 2) * 8, result[i]);
    }
    int16_t me = vmaxvq_s16(vmaxq_s16(result[0], result[1]));
    int16_t mo = vmaxvq_s16(vmaxq_s16(result[2], result[3]));
    if (me > *max_ev) *max_ev = me;
    if (mo > *max_od) *max_od = mo;
}

LUT_KV_TARGET_NEON
static void neon_score_page_1q_peaks_idx28(const prepared_q_t *pq,
                                           const lut_k_page64_t *kp,
                                           int16_t scores[64],
                                           int16_t peaks[2]) {
    const int fixed = (pq->qk_i32_shift != 0);
    int16_t max_ev = INT16_MIN, max_od = INT16_MIN;
    for (int t = 0; t < 32; t += 16) {
        float32x4_t even[4] = {0}, odd[4] = {0};
        int32x4_t ibuf[8];
        for (int b = 0; b < 4; ++b) {
            uint16x8_t e0 = vdupq_n_u16(0), e1 = e0, o0 = e0, o1 = e0;
            for (int sg = 0; sg < 8; ++sg) {
                uint8x16x2_t codes = vld2q_u8(&kp->codes[b][sg][2 * t]);
                uint8x16_t lut_lo = vld1q_u8(pq->lut_u8[b][2 * sg]);
                uint8x16_t lut_hi = vld1q_u8(pq->lut_u8[b][2 * sg + 1]);
                uint8x16_t u = neon_lut_sum(codes.val[0], lut_lo, lut_hi);
                uint8x16_t v = neon_lut_sum(codes.val[1], lut_lo, lut_hi);
                e0 = vaddw_u8(e0, vget_low_u8(u));
                e1 = vaddw_high_u8(e1, u);
                o0 = vaddw_u8(o0, vget_low_u8(v));
                o1 = vaddw_high_u8(o1, v);
            }
            if (fixed) {
                neon_fold_qk_i32(ibuf, (uint16x8_t[]){e0, e1, o0, o1},
                                 kp->fixed_scales[b] + t, pq, b);
                continue;
            }
            const uint16_t *hs = &kp->half_scales[b][t];
            float ls = pq->lut_scale_idx28[b];
            neon_scale_scores(even, e0, hs, ls);
            neon_scale_scores(even + 2, e1, hs + 8, ls);
            neon_scale_scores(odd, o0, hs + 32, ls);
            neon_scale_scores(odd + 2, o1, hs + 40, ls);
        }
        if (fixed) {
            neon_finish_qk_i32(ibuf, pq->qk_i32_shift, scores + t, &max_ev, &max_od);
            continue;
        }
        int16x8_t se0 = neon_f32x8_to_s16_idx28(even[0], even[1]);
        int16x8_t se1 = neon_f32x8_to_s16_idx28(even[2], even[3]);
        int16x8_t so0 = neon_f32x8_to_s16_idx28(odd[0],  odd[1]);
        int16x8_t so1 = neon_f32x8_to_s16_idx28(odd[2],  odd[3]);
        vst1q_s16(scores + t +  0, se0);
        vst1q_s16(scores + t +  8, se1);
        vst1q_s16(scores + t + 32, so0);
        vst1q_s16(scores + t + 40, so1);
        int16_t me = vmaxvq_s16(vmaxq_s16(se0, se1));
        int16_t mo = vmaxvq_s16(vmaxq_s16(so0, so1));
        if (me > max_ev) max_ev = me;
        if (mo > max_od) max_od = mo;
    }
    if (peaks) {
        peaks[0] = max_ev;
        peaks[1] = max_od;
    }
}

LUT_KV_TARGET_NEON
static void neon_score_page_idx28(const prepared_q_t *pq,
                                  const lut_k_page64_t *kp,
                                  int16_t scores[64]) {
    neon_score_page_1q_peaks_idx28(pq, kp, scores, NULL);
}

/* Score 2 GQA queries simultaneously on one K-page, sharing K-page loads, `vld2q_u8`
 * even/odd deinterleave, nibble mask/shift unpacking, and FP16->FP32 RMS scale widening
 * across queries while outputting compact `int16_t` `idx28` lookup coordinates and peaks.
 */
LUT_KV_TARGET_NEON __attribute__((noinline))
static void neon_score_page_2q_peaks_idx28(const prepared_q_t *pq2,
                                           const lut_k_page64_t *kp,
                                           int16_t scores0[64],
                                           int16_t scores1[64],
                                           int16_t peaks0[2],
                                           int16_t peaks1[2]) {
    const int fixed = (pq2[0].qk_i32_shift != 0);
    const uint8x16_t mask15 = vdupq_n_u8(15);
    int16_t max_ev0 = INT16_MIN, max_od0 = INT16_MIN;
    int16_t max_ev1 = INT16_MIN, max_od1 = INT16_MIN;
    for (int t = 0; t < 32; t += 16) {
        float32x4_t ev0[4] = {0}, od0[4] = {0};
        float32x4_t ev1[4] = {0}, od1[4] = {0};
        int32x4_t ibuf[2][8];

        for (int b = 0; b < 4; ++b) {
            uint16x8_t e0_0 = vdupq_n_u16(0), e1_0 = e0_0, o0_0 = e0_0, o1_0 = e0_0;
            uint16x8_t e0_1 = e0_0,           e1_1 = e0_0, o0_1 = e0_0, o1_1 = e0_0;

            for (int sg = 0; sg < 8; ++sg) {
                uint8x16x2_t codes = vld2q_u8(&kp->codes[b][sg][2 * t]);
                uint8x16_t ce_lo = vandq_u8(codes.val[0], mask15);
                uint8x16_t ce_hi = vshrq_n_u8(codes.val[0], 4);
                uint8x16_t co_lo = vandq_u8(codes.val[1], mask15);
                uint8x16_t co_hi = vshrq_n_u8(codes.val[1], 4);

                uint8x16_t l0_lo = vld1q_u8(pq2[0].lut_u8[b][2 * sg]);
                uint8x16_t l0_hi = vld1q_u8(pq2[0].lut_u8[b][2 * sg + 1]);
                uint8x16_t u0 = vaddq_u8(vqtbl1q_u8(l0_lo, ce_lo), vqtbl1q_u8(l0_hi, ce_hi));
                uint8x16_t v0 = vaddq_u8(vqtbl1q_u8(l0_lo, co_lo), vqtbl1q_u8(l0_hi, co_hi));
                e0_0 = vaddw_u8(e0_0, vget_low_u8(u0)); e1_0 = vaddw_high_u8(e1_0, u0);
                o0_0 = vaddw_u8(o0_0, vget_low_u8(v0)); o1_0 = vaddw_high_u8(o1_0, v0);

                uint8x16_t l1_lo = vld1q_u8(pq2[1].lut_u8[b][2 * sg]);
                uint8x16_t l1_hi = vld1q_u8(pq2[1].lut_u8[b][2 * sg + 1]);
                uint8x16_t u1 = vaddq_u8(vqtbl1q_u8(l1_lo, ce_lo), vqtbl1q_u8(l1_hi, ce_hi));
                uint8x16_t v1 = vaddq_u8(vqtbl1q_u8(l1_lo, co_lo), vqtbl1q_u8(l1_hi, co_hi));
                e0_1 = vaddw_u8(e0_1, vget_low_u8(u1)); e1_1 = vaddw_high_u8(e1_1, u1);
                o0_1 = vaddw_u8(o0_1, vget_low_u8(v1)); o1_1 = vaddw_high_u8(o1_1, v1);
            }

            if (fixed) {
                const int16_t *h = kp->fixed_scales[b] + t;
                neon_fold_qk_i32(ibuf[0], (uint16x8_t[]){e0_0, e1_0, o0_0, o1_0}, h, pq2 + 0, b);
                neon_fold_qk_i32(ibuf[1], (uint16x8_t[]){e0_1, e1_1, o0_1, o1_1}, h, pq2 + 1, b);
                continue;
            }

            const uint16_t *hs = &kp->half_scales[b][t];
            float16x8_t h_e0 = vreinterpretq_f16_u16(vld1q_u16(hs +  0));
            float16x8_t h_e1 = vreinterpretq_f16_u16(vld1q_u16(hs +  8));
            float16x8_t h_o0 = vreinterpretq_f16_u16(vld1q_u16(hs + 32));
            float16x8_t h_o1 = vreinterpretq_f16_u16(vld1q_u16(hs + 40));

            float32x4_t f_e00 = vcvt_f32_f16(vget_low_f16(h_e0)), f_e01 = vcvt_f32_f16(vget_high_f16(h_e0));
            float32x4_t f_e10 = vcvt_f32_f16(vget_low_f16(h_e1)), f_e11 = vcvt_f32_f16(vget_high_f16(h_e1));
            float32x4_t f_o00 = vcvt_f32_f16(vget_low_f16(h_o0)), f_o01 = vcvt_f32_f16(vget_high_f16(h_o0));
            float32x4_t f_o10 = vcvt_f32_f16(vget_low_f16(h_o1)), f_o11 = vcvt_f32_f16(vget_high_f16(h_o1));

            float ls0 = pq2[0].lut_scale_idx28[b];
            neon_accum_scaled_pre_f32(ev0 + 0, e0_0, f_e00, f_e01, ls0);
            neon_accum_scaled_pre_f32(ev0 + 2, e1_0, f_e10, f_e11, ls0);
            neon_accum_scaled_pre_f32(od0 + 0, o0_0, f_o00, f_o01, ls0);
            neon_accum_scaled_pre_f32(od0 + 2, o1_0, f_o10, f_o11, ls0);

            float ls1 = pq2[1].lut_scale_idx28[b];
            neon_accum_scaled_pre_f32(ev1 + 0, e0_1, f_e00, f_e01, ls1);
            neon_accum_scaled_pre_f32(ev1 + 2, e1_1, f_e10, f_e11, ls1);
            neon_accum_scaled_pre_f32(od1 + 0, o0_1, f_o00, f_o01, ls1);
            neon_accum_scaled_pre_f32(od1 + 2, o1_1, f_o10, f_o11, ls1);
        }

        if (fixed) {
            neon_finish_qk_i32(ibuf[0], pq2[0].qk_i32_shift, scores0 + t, &max_ev0, &max_od0);
            neon_finish_qk_i32(ibuf[1], pq2[1].qk_i32_shift, scores1 + t, &max_ev1, &max_od1);
            continue;
        }

        int16x8_t se0_0 = neon_f32x8_to_s16_idx28(ev0[0], ev0[1]);
        int16x8_t se1_0 = neon_f32x8_to_s16_idx28(ev0[2], ev0[3]);
        int16x8_t so0_0 = neon_f32x8_to_s16_idx28(od0[0], od0[1]);
        int16x8_t so1_0 = neon_f32x8_to_s16_idx28(od0[2], od0[3]);
        vst1q_s16(scores0 + t +  0, se0_0);
        vst1q_s16(scores0 + t +  8, se1_0);
        vst1q_s16(scores0 + t + 32, so0_0);
        vst1q_s16(scores0 + t + 40, so1_0);
        int16_t me0 = vmaxvq_s16(vmaxq_s16(se0_0, se1_0));
        int16_t mo0 = vmaxvq_s16(vmaxq_s16(so0_0, so1_0));
        if (me0 > max_ev0) max_ev0 = me0;
        if (mo0 > max_od0) max_od0 = mo0;

        int16x8_t se0_1 = neon_f32x8_to_s16_idx28(ev1[0], ev1[1]);
        int16x8_t se1_1 = neon_f32x8_to_s16_idx28(ev1[2], ev1[3]);
        int16x8_t so0_1 = neon_f32x8_to_s16_idx28(od1[0], od1[1]);
        int16x8_t so1_1 = neon_f32x8_to_s16_idx28(od1[2], od1[3]);
        vst1q_s16(scores1 + t +  0, se0_1);
        vst1q_s16(scores1 + t +  8, se1_1);
        vst1q_s16(scores1 + t + 32, so0_1);
        vst1q_s16(scores1 + t + 40, so1_1);
        int16_t me1 = vmaxvq_s16(vmaxq_s16(se0_1, se1_1));
        int16_t mo1 = vmaxvq_s16(vmaxq_s16(so0_1, so1_1));
        if (me1 > max_ev1) max_ev1 = me1;
        if (mo1 > max_od1) max_od1 = mo1;
    }
    if (peaks0) {
        peaks0[0] = max_ev0;
        peaks0[1] = max_od0;
    }
    if (peaks1) {
        peaks1[0] = max_ev1;
        peaks1[1] = max_od1;
    }
}

LUT_KV_TARGET_NEON
static void neon_score_page_2q_idx28(const prepared_q_t *pq2,
                                     const lut_k_page64_t *kp,
                                     int16_t scores0[64],
                                     int16_t scores1[64]) {
    neon_score_page_2q_peaks_idx28(pq2, kp, scores0, scores1, NULL, NULL);
}

/* Share K-page loads and nibble unpacking across 4 queries. The two noinline
 * callers specialize the fold at compile time; no format test inside the loop. */
NEON_INLINE void neon_score_page_4q_core(const prepared_q_t *pq4, const lut_k_page64_t *kp,
                                         int16_t scores[4][64], int16_t peaks[4][2], int fixed) {
    const uint8x16_t mask15 = vdupq_n_u8(15);
    int16_t max_ev[4] = { INT16_MIN, INT16_MIN, INT16_MIN, INT16_MIN };
    int16_t max_od[4] = { INT16_MIN, INT16_MIN, INT16_MIN, INT16_MIN };

    for (int t = 0; t < 32; t += 16) {
        float f_buf[4][32] __attribute__((aligned(64)));
        int32x4_t i_buf[4][8];

        for (int b = 0; b < 4; ++b) {
            uint16x8_t e0_0 = vdupq_n_u16(0), e1_0 = e0_0, o0_0 = e0_0, o1_0 = e0_0;
            uint16x8_t e0_1 = e0_0,           e1_1 = e0_0, o0_1 = e0_0, o1_1 = e0_0;
            uint16x8_t e0_2 = e0_0,           e1_2 = e0_0, o0_2 = e0_0, o1_2 = e0_0;
            uint16x8_t e0_3 = e0_0,           e1_3 = e0_0, o0_3 = e0_0, o1_3 = e0_0;

            for (int sg = 0; sg < 8; ++sg) {
                uint8x16x2_t codes = vld2q_u8(&kp->codes[b][sg][2 * t]);
                uint8x16_t ce_lo = vandq_u8(codes.val[0], mask15);
                uint8x16_t ce_hi = vshrq_n_u8(codes.val[0], 4);
                uint8x16_t co_lo = vandq_u8(codes.val[1], mask15);
                uint8x16_t co_hi = vshrq_n_u8(codes.val[1], 4);

#define NEON_4Q_LUT_ACC(qi, ea, eb, oa, ob) do { \
                    uint8x16_t l_lo = vld1q_u8(pq4[qi].lut_u8[b][2 * sg]); \
                    uint8x16_t l_hi = vld1q_u8(pq4[qi].lut_u8[b][2 * sg + 1]); \
                    uint8x16_t u = vaddq_u8(vqtbl1q_u8(l_lo, ce_lo), vqtbl1q_u8(l_hi, ce_hi)); \
                    uint8x16_t v = vaddq_u8(vqtbl1q_u8(l_lo, co_lo), vqtbl1q_u8(l_hi, co_hi)); \
                    (ea) = vaddw_u8((ea), vget_low_u8(u)); (eb) = vaddw_high_u8((eb), u); \
                    (oa) = vaddw_u8((oa), vget_low_u8(v)); (ob) = vaddw_high_u8((ob), v); \
                } while (0)

                NEON_4Q_LUT_ACC(0, e0_0, e1_0, o0_0, o1_0);
                NEON_4Q_LUT_ACC(1, e0_1, e1_1, o0_1, o1_1);
                NEON_4Q_LUT_ACC(2, e0_2, e1_2, o0_2, o1_2);
                NEON_4Q_LUT_ACC(3, e0_3, e1_3, o0_3, o1_3);
#undef NEON_4Q_LUT_ACC
            }

            if (fixed) {
                const int16_t *h = kp->fixed_scales[b] + t;
#define NEON_I32_FOLD(q) \
                neon_fold_qk_i32(i_buf[q], (uint16x8_t[]){e0_##q, e1_##q, o0_##q, o1_##q}, \
                                 h, pq4 + q, b)
                NEON_I32_FOLD(0);
                NEON_I32_FOLD(1);
                NEON_I32_FOLD(2);
                NEON_I32_FOLD(3);
#undef NEON_I32_FOLD
                continue;
            }

            const uint16_t *hs = &kp->half_scales[b][t];
            float16x8_t h_e0 = vreinterpretq_f16_u16(vld1q_u16(hs +  0));
            float16x8_t h_e1 = vreinterpretq_f16_u16(vld1q_u16(hs +  8));
            float16x8_t h_o0 = vreinterpretq_f16_u16(vld1q_u16(hs + 32));
            float16x8_t h_o1 = vreinterpretq_f16_u16(vld1q_u16(hs + 40));

            float32x4_t f_e00 = vcvt_f32_f16(vget_low_f16(h_e0)), f_e01 = vcvt_f32_f16(vget_high_f16(h_e0));
            float32x4_t f_e10 = vcvt_f32_f16(vget_low_f16(h_e1)), f_e11 = vcvt_f32_f16(vget_high_f16(h_e1));
            float32x4_t f_o00 = vcvt_f32_f16(vget_low_f16(h_o0)), f_o01 = vcvt_f32_f16(vget_high_f16(h_o0));
            float32x4_t f_o10 = vcvt_f32_f16(vget_low_f16(h_o1)), f_o11 = vcvt_f32_f16(vget_high_f16(h_o1));

#define NEON_4Q_FOLD(qi, ea, eb, oa, ob) do { \
                float ls = pq4[qi].lut_scale_idx28[b]; \
                float32x4_t s_e00 = vmulq_n_f32(f_e00, ls), s_e01 = vmulq_n_f32(f_e01, ls); \
                float32x4_t s_e10 = vmulq_n_f32(f_e10, ls), s_e11 = vmulq_n_f32(f_e11, ls); \
                float32x4_t s_o00 = vmulq_n_f32(f_o00, ls), s_o01 = vmulq_n_f32(f_o01, ls); \
                float32x4_t s_o10 = vmulq_n_f32(f_o10, ls), s_o11 = vmulq_n_f32(f_o11, ls); \
                int16x8_t ze0 = vreinterpretq_s16_u16(vsubq_u16((ea), vdupq_n_u16(1008))); \
                int16x8_t ze1 = vreinterpretq_s16_u16(vsubq_u16((eb), vdupq_n_u16(1008))); \
                int16x8_t zo0 = vreinterpretq_s16_u16(vsubq_u16((oa), vdupq_n_u16(1008))); \
                int16x8_t zo1 = vreinterpretq_s16_u16(vsubq_u16((ob), vdupq_n_u16(1008))); \
                float32x4_t q_e00 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(ze0))); \
                float32x4_t q_e01 = vcvtq_f32_s32(vmovl_high_s16(ze0)); \
                float32x4_t q_e10 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(ze1))); \
                float32x4_t q_e11 = vcvtq_f32_s32(vmovl_high_s16(ze1)); \
                float32x4_t q_o00 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(zo0))); \
                float32x4_t q_o01 = vcvtq_f32_s32(vmovl_high_s16(zo0)); \
                float32x4_t q_o10 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(zo1))); \
                float32x4_t q_o11 = vcvtq_f32_s32(vmovl_high_s16(zo1)); \
                if (b == 0) { \
                    vst1q_f32(f_buf[qi] +  0, vmulq_f32(q_e00, s_e00)); \
                    vst1q_f32(f_buf[qi] +  4, vmulq_f32(q_e01, s_e01)); \
                    vst1q_f32(f_buf[qi] +  8, vmulq_f32(q_e10, s_e10)); \
                    vst1q_f32(f_buf[qi] + 12, vmulq_f32(q_e11, s_e11)); \
                    vst1q_f32(f_buf[qi] + 16, vmulq_f32(q_o00, s_o00)); \
                    vst1q_f32(f_buf[qi] + 20, vmulq_f32(q_o01, s_o01)); \
                    vst1q_f32(f_buf[qi] + 24, vmulq_f32(q_o10, s_o10)); \
                    vst1q_f32(f_buf[qi] + 28, vmulq_f32(q_o11, s_o11)); \
                } else if (b < 3) { \
                    vst1q_f32(f_buf[qi] +  0, vfmaq_f32(vld1q_f32(f_buf[qi] +  0), q_e00, s_e00)); \
                    vst1q_f32(f_buf[qi] +  4, vfmaq_f32(vld1q_f32(f_buf[qi] +  4), q_e01, s_e01)); \
                    vst1q_f32(f_buf[qi] +  8, vfmaq_f32(vld1q_f32(f_buf[qi] +  8), q_e10, s_e10)); \
                    vst1q_f32(f_buf[qi] + 12, vfmaq_f32(vld1q_f32(f_buf[qi] + 12), q_e11, s_e11)); \
                    vst1q_f32(f_buf[qi] + 16, vfmaq_f32(vld1q_f32(f_buf[qi] + 16), q_o00, s_o00)); \
                    vst1q_f32(f_buf[qi] + 20, vfmaq_f32(vld1q_f32(f_buf[qi] + 20), q_o01, s_o01)); \
                    vst1q_f32(f_buf[qi] + 24, vfmaq_f32(vld1q_f32(f_buf[qi] + 24), q_o10, s_o10)); \
                    vst1q_f32(f_buf[qi] + 28, vfmaq_f32(vld1q_f32(f_buf[qi] + 28), q_o11, s_o11)); \
                } else { \
                    int16x8_t se0 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] +  0), q_e00, s_e00), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] +  4), q_e01, s_e01)); \
                    int16x8_t se1 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] +  8), q_e10, s_e10), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 12), q_e11, s_e11)); \
                    int16x8_t so0 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 16), q_o00, s_o00), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 20), q_o01, s_o01)); \
                    int16x8_t so1 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 24), q_o10, s_o10), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 28), q_o11, s_o11)); \
                    vst1q_s16(scores[qi] + t +  0, se0); \
                    vst1q_s16(scores[qi] + t +  8, se1); \
                    vst1q_s16(scores[qi] + t + 32, so0); \
                    vst1q_s16(scores[qi] + t + 40, so1); \
                    int16_t me = vmaxvq_s16(vmaxq_s16(se0, se1)); \
                    int16_t mo = vmaxvq_s16(vmaxq_s16(so0, so1)); \
                    if (me > max_ev[qi]) max_ev[qi] = me; \
                    if (mo > max_od[qi]) max_od[qi] = mo; \
                } \
            } while (0)

            NEON_4Q_FOLD(0, e0_0, e1_0, o0_0, o1_0);
            NEON_4Q_FOLD(1, e0_1, e1_1, o0_1, o1_1);
            NEON_4Q_FOLD(2, e0_2, e1_2, o0_2, o1_2);
            NEON_4Q_FOLD(3, e0_3, e1_3, o0_3, o1_3);
#undef NEON_4Q_FOLD
        }
        if (fixed) {
            for (int q = 0; q < 4; ++q) {
                neon_finish_qk_i32(i_buf[q], pq4[q].qk_i32_shift, scores[q] + t,
                                   &max_ev[q], &max_od[q]);
            }
        }
    }

    for (int q = 0; q < 4; ++q) {
        peaks[q][0] = max_ev[q];
        peaks[q][1] = max_od[q];
    }
}

LUT_KV_TARGET_NEON __attribute__((noinline))
static void neon_score_page_4q_peaks_idx28_i32(const prepared_q_t *pq4, const lut_k_page64_t *kp,
                                            int16_t scores[4][64], int16_t peaks[4][2]) {
    neon_score_page_4q_core(pq4, kp, scores, peaks, 1);
}

LUT_KV_TARGET_NEON __attribute__((noinline))
static void neon_score_page_4q_peaks_idx28_fp(const prepared_q_t *pq4, const lut_k_page64_t *kp,
                                            int16_t scores[4][64], int16_t peaks[4][2]) {
    neon_score_page_4q_core(pq4, kp, scores, peaks, 0);
}

NEON_INLINE void neon_score_page_4q_peaks_idx28(const prepared_q_t *pq4, const lut_k_page64_t *kp,
                                            int16_t scores[4][64], int16_t peaks[4][2]) {
    if (pq4->qk_i32_shift) neon_score_page_4q_peaks_idx28_i32(pq4, kp, scores, peaks);
    else neon_score_page_4q_peaks_idx28_fp(pq4, kp, scores, peaks);
}

/* Score 3 GQA queries simultaneously on one K-page (`GQA = 3`, e.g. Llama-3.2-3B 24Q/8KV),
 * sharing K-page `vld2q_u8` loads, nibble unpacking, and FP16->FP32 RMS scale widening 3x
 * across sibling queries with zero inner-loop spills (21/32 NEON registers) and in-register `peaks[3][2]`.
 */
LUT_KV_TARGET_NEON __attribute__((noinline))
static void neon_score_page_3q_peaks_idx28(const prepared_q_t *pq3,
                                           const lut_k_page64_t *kp,
                                           int16_t scores[3][64],
                                           int16_t peaks[3][2]) {
    const int fixed = (pq3[0].qk_i32_shift != 0);
    const uint8x16_t mask15 = vdupq_n_u8(15);
    int16_t max_ev[3] = { INT16_MIN, INT16_MIN, INT16_MIN };
    int16_t max_od[3] = { INT16_MIN, INT16_MIN, INT16_MIN };

    for (int t = 0; t < 32; t += 16) {
        float f_buf[3][32] __attribute__((aligned(64)));
        int32x4_t i_buf[3][8];

        for (int b = 0; b < 4; ++b) {
            uint16x8_t e0_0 = vdupq_n_u16(0), e1_0 = e0_0, o0_0 = e0_0, o1_0 = e0_0;
            uint16x8_t e0_1 = e0_0,           e1_1 = e0_0, o0_1 = e0_0, o1_1 = e0_0;
            uint16x8_t e0_2 = e0_0,           e1_2 = e0_0, o0_2 = e0_0, o1_2 = e0_0;

            for (int sg = 0; sg < 8; ++sg) {
                uint8x16x2_t codes = vld2q_u8(&kp->codes[b][sg][2 * t]);
                uint8x16_t ce_lo = vandq_u8(codes.val[0], mask15);
                uint8x16_t ce_hi = vshrq_n_u8(codes.val[0], 4);
                uint8x16_t co_lo = vandq_u8(codes.val[1], mask15);
                uint8x16_t co_hi = vshrq_n_u8(codes.val[1], 4);

#define NEON_3Q_LUT_ACC(qi, ea, eb, oa, ob) do { \
                    uint8x16_t l_lo = vld1q_u8(pq3[qi].lut_u8[b][2 * sg]); \
                    uint8x16_t l_hi = vld1q_u8(pq3[qi].lut_u8[b][2 * sg + 1]); \
                    uint8x16_t u = vaddq_u8(vqtbl1q_u8(l_lo, ce_lo), vqtbl1q_u8(l_hi, ce_hi)); \
                    uint8x16_t v = vaddq_u8(vqtbl1q_u8(l_lo, co_lo), vqtbl1q_u8(l_hi, co_hi)); \
                    (ea) = vaddw_u8((ea), vget_low_u8(u)); (eb) = vaddw_high_u8((eb), u); \
                    (oa) = vaddw_u8((oa), vget_low_u8(v)); (ob) = vaddw_high_u8((ob), v); \
                } while (0)

                NEON_3Q_LUT_ACC(0, e0_0, e1_0, o0_0, o1_0);
                NEON_3Q_LUT_ACC(1, e0_1, e1_1, o0_1, o1_1);
                NEON_3Q_LUT_ACC(2, e0_2, e1_2, o0_2, o1_2);
#undef NEON_3Q_LUT_ACC
            }

            if (fixed) {
                const int16_t *h = kp->fixed_scales[b] + t;
                neon_fold_qk_i32(i_buf[0], (uint16x8_t[]){e0_0, e1_0, o0_0, o1_0}, h, pq3 + 0, b);
                neon_fold_qk_i32(i_buf[1], (uint16x8_t[]){e0_1, e1_1, o0_1, o1_1}, h, pq3 + 1, b);
                neon_fold_qk_i32(i_buf[2], (uint16x8_t[]){e0_2, e1_2, o0_2, o1_2}, h, pq3 + 2, b);
                continue;
            }

            const uint16_t *hs = &kp->half_scales[b][t];
            float16x8_t h_e0 = vreinterpretq_f16_u16(vld1q_u16(hs +  0));
            float16x8_t h_e1 = vreinterpretq_f16_u16(vld1q_u16(hs +  8));
            float16x8_t h_o0 = vreinterpretq_f16_u16(vld1q_u16(hs + 32));
            float16x8_t h_o1 = vreinterpretq_f16_u16(vld1q_u16(hs + 40));

            float32x4_t f_e00 = vcvt_f32_f16(vget_low_f16(h_e0)), f_e01 = vcvt_f32_f16(vget_high_f16(h_e0));
            float32x4_t f_e10 = vcvt_f32_f16(vget_low_f16(h_e1)), f_e11 = vcvt_f32_f16(vget_high_f16(h_e1));
            float32x4_t f_o00 = vcvt_f32_f16(vget_low_f16(h_o0)), f_o01 = vcvt_f32_f16(vget_high_f16(h_o0));
            float32x4_t f_o10 = vcvt_f32_f16(vget_low_f16(h_o1)), f_o11 = vcvt_f32_f16(vget_high_f16(h_o1));

#define NEON_3Q_FOLD(qi, ea, eb, oa, ob) do { \
                float ls = pq3[qi].lut_scale_idx28[b]; \
                float32x4_t s_e00 = vmulq_n_f32(f_e00, ls), s_e01 = vmulq_n_f32(f_e01, ls); \
                float32x4_t s_e10 = vmulq_n_f32(f_e10, ls), s_e11 = vmulq_n_f32(f_e11, ls); \
                float32x4_t s_o00 = vmulq_n_f32(f_o00, ls), s_o01 = vmulq_n_f32(f_o01, ls); \
                float32x4_t s_o10 = vmulq_n_f32(f_o10, ls), s_o11 = vmulq_n_f32(f_o11, ls); \
                int16x8_t ze0 = vreinterpretq_s16_u16(vsubq_u16((ea), vdupq_n_u16(1008))); \
                int16x8_t ze1 = vreinterpretq_s16_u16(vsubq_u16((eb), vdupq_n_u16(1008))); \
                int16x8_t zo0 = vreinterpretq_s16_u16(vsubq_u16((oa), vdupq_n_u16(1008))); \
                int16x8_t zo1 = vreinterpretq_s16_u16(vsubq_u16((ob), vdupq_n_u16(1008))); \
                float32x4_t q_e00 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(ze0))); \
                float32x4_t q_e01 = vcvtq_f32_s32(vmovl_high_s16(ze0)); \
                float32x4_t q_e10 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(ze1))); \
                float32x4_t q_e11 = vcvtq_f32_s32(vmovl_high_s16(ze1)); \
                float32x4_t q_o00 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(zo0))); \
                float32x4_t q_o01 = vcvtq_f32_s32(vmovl_high_s16(zo0)); \
                float32x4_t q_o10 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(zo1))); \
                float32x4_t q_o11 = vcvtq_f32_s32(vmovl_high_s16(zo1)); \
                if (b == 0) { \
                    vst1q_f32(f_buf[qi] +  0, vmulq_f32(q_e00, s_e00)); \
                    vst1q_f32(f_buf[qi] +  4, vmulq_f32(q_e01, s_e01)); \
                    vst1q_f32(f_buf[qi] +  8, vmulq_f32(q_e10, s_e10)); \
                    vst1q_f32(f_buf[qi] + 12, vmulq_f32(q_e11, s_e11)); \
                    vst1q_f32(f_buf[qi] + 16, vmulq_f32(q_o00, s_o00)); \
                    vst1q_f32(f_buf[qi] + 20, vmulq_f32(q_o01, s_o01)); \
                    vst1q_f32(f_buf[qi] + 24, vmulq_f32(q_o10, s_o10)); \
                    vst1q_f32(f_buf[qi] + 28, vmulq_f32(q_o11, s_o11)); \
                } else if (b < 3) { \
                    vst1q_f32(f_buf[qi] +  0, vfmaq_f32(vld1q_f32(f_buf[qi] +  0), q_e00, s_e00)); \
                    vst1q_f32(f_buf[qi] +  4, vfmaq_f32(vld1q_f32(f_buf[qi] +  4), q_e01, s_e01)); \
                    vst1q_f32(f_buf[qi] +  8, vfmaq_f32(vld1q_f32(f_buf[qi] +  8), q_e10, s_e10)); \
                    vst1q_f32(f_buf[qi] + 12, vfmaq_f32(vld1q_f32(f_buf[qi] + 12), q_e11, s_e11)); \
                    vst1q_f32(f_buf[qi] + 16, vfmaq_f32(vld1q_f32(f_buf[qi] + 16), q_o00, s_o00)); \
                    vst1q_f32(f_buf[qi] + 20, vfmaq_f32(vld1q_f32(f_buf[qi] + 20), q_o01, s_o01)); \
                    vst1q_f32(f_buf[qi] + 24, vfmaq_f32(vld1q_f32(f_buf[qi] + 24), q_o10, s_o10)); \
                    vst1q_f32(f_buf[qi] + 28, vfmaq_f32(vld1q_f32(f_buf[qi] + 28), q_o11, s_o11)); \
                } else { \
                    int16x8_t se0 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] +  0), q_e00, s_e00), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] +  4), q_e01, s_e01)); \
                    int16x8_t se1 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] +  8), q_e10, s_e10), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 12), q_e11, s_e11)); \
                    int16x8_t so0 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 16), q_o00, s_o00), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 20), q_o01, s_o01)); \
                    int16x8_t so1 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 24), q_o10, s_o10), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 28), q_o11, s_o11)); \
                    vst1q_s16(scores[qi] + t +  0, se0); \
                    vst1q_s16(scores[qi] + t +  8, se1); \
                    vst1q_s16(scores[qi] + t + 32, so0); \
                    vst1q_s16(scores[qi] + t + 40, so1); \
                    int16_t me = vmaxvq_s16(vmaxq_s16(se0, se1)); \
                    int16_t mo = vmaxvq_s16(vmaxq_s16(so0, so1)); \
                    if (me > max_ev[qi]) max_ev[qi] = me; \
                    if (mo > max_od[qi]) max_od[qi] = mo; \
                } \
            } while (0)

            NEON_3Q_FOLD(0, e0_0, e1_0, o0_0, o1_0);
            NEON_3Q_FOLD(1, e0_1, e1_1, o0_1, o1_1);
            NEON_3Q_FOLD(2, e0_2, e1_2, o0_2, o1_2);
#undef NEON_3Q_FOLD
        }
        if (fixed) {
            for (int q = 0; q < 3; ++q) {
                neon_finish_qk_i32(i_buf[q], pq3[q].qk_i32_shift, scores[q] + t,
                                   &max_ev[q], &max_od[q]);
            }
        }
    }

    for (int q = 0; q < 3; ++q) {
        peaks[q][0] = max_ev[q];
        peaks[q][1] = max_od[q];
    }
}

NEON_INLINE void prefetch_k_page_neon(const lut_k_page64_t *kp) {
    const char *p = (const char *)kp;
    __builtin_prefetch(p +    0, 0, 0);
    __builtin_prefetch(p +  512, 0, 0);
    __builtin_prefetch(p + 1024, 0, 0);
    __builtin_prefetch(p + 1536, 0, 0);
    __builtin_prefetch(p + 2048, 0, 0);
}

NEON_INLINE void prefetch_k_nf1_page_neon(const lut_k_nf1_page64_t *kp) {
    const char *p = (const char *)kp;
    __builtin_prefetch(p +    0, 0, 0);
    __builtin_prefetch(p +  512, 0, 0);
    __builtin_prefetch(p + 1024, 0, 0);
}

LUT_KV_TARGET_NEON
static void neon_score_page_1q_nf1_peaks_idx28(const prepared_q_t *pq,
                                               const lut_k_nf1_page64_t *kp,
                                               int16_t scores[64],
                                               int16_t peaks[2]) {
    int16_t max_ev = INT16_MIN, max_od = INT16_MIN;
    for (int t = 0; t < 32; t += 16) {
        float32x4_t even[4] = {0}, odd[4] = {0};
        for (int b = 0; b < 4; ++b) {
            uint16x8_t e0 = vdupq_n_u16(0), e1 = e0, o0 = e0, o1 = e0;
            for (int sg = 0; sg < 4; ++sg) {
                uint8x16x2_t codes = vld2q_u8(&kp->codes[b][sg][2 * t]);
                uint8x16_t lut_lo = vld1q_u8(pq->lut_u8[b][2 * sg]);
                uint8x16_t lut_hi = vld1q_u8(pq->lut_u8[b][2 * sg + 1]);
                uint8x16_t u = neon_lut_sum(codes.val[0], lut_lo, lut_hi);
                uint8x16_t v = neon_lut_sum(codes.val[1], lut_lo, lut_hi);
                e0 = vaddw_u8(e0, vget_low_u8(u));
                e1 = vaddw_high_u8(e1, u);
                o0 = vaddw_u8(o0, vget_low_u8(v));
                o1 = vaddw_high_u8(o1, v);
            }
            const uint16_t *hs = &kp->half_scales[b][t];
            float ls = pq->lut_scale_idx28[b];
            neon_scale_scores_nf1(even, e0, hs, ls);
            neon_scale_scores_nf1(even + 2, e1, hs + 8, ls);
            neon_scale_scores_nf1(odd, o0, hs + 32, ls);
            neon_scale_scores_nf1(odd + 2, o1, hs + 40, ls);
        }
        int16x8_t se0 = neon_f32x8_to_s16_idx28(even[0], even[1]);
        int16x8_t se1 = neon_f32x8_to_s16_idx28(even[2], even[3]);
        int16x8_t so0 = neon_f32x8_to_s16_idx28(odd[0],  odd[1]);
        int16x8_t so1 = neon_f32x8_to_s16_idx28(odd[2],  odd[3]);
        vst1q_s16(scores + t +  0, se0);
        vst1q_s16(scores + t +  8, se1);
        vst1q_s16(scores + t + 32, so0);
        vst1q_s16(scores + t + 40, so1);
        int16_t me = vmaxvq_s16(vmaxq_s16(se0, se1));
        int16_t mo = vmaxvq_s16(vmaxq_s16(so0, so1));
        if (me > max_ev) max_ev = me;
        if (mo > max_od) max_od = mo;
    }
    if (peaks) {
        peaks[0] = max_ev;
        peaks[1] = max_od;
    }
}

LUT_KV_TARGET_NEON
static void neon_score_page_nf1_idx28(const prepared_q_t *pq,
                                      const lut_k_nf1_page64_t *kp,
                                      int16_t scores[64]) {
    neon_score_page_1q_nf1_peaks_idx28(pq, kp, scores, NULL);
}

LUT_KV_TARGET_NEON __attribute__((noinline))
static void neon_score_page_2q_nf1_peaks_idx28(const prepared_q_t *pq2,
                                               const lut_k_nf1_page64_t *kp,
                                               int16_t scores0[64],
                                               int16_t scores1[64],
                                               int16_t peaks0[2],
                                               int16_t peaks1[2]) {
    const uint8x16_t mask15 = vdupq_n_u8(15);
    int16_t max_ev0 = INT16_MIN, max_od0 = INT16_MIN;
    int16_t max_ev1 = INT16_MIN, max_od1 = INT16_MIN;
    for (int t = 0; t < 32; t += 16) {
        float32x4_t ev0[4] = {0}, od0[4] = {0};
        float32x4_t ev1[4] = {0}, od1[4] = {0};

        for (int b = 0; b < 4; ++b) {
            uint16x8_t e0_0 = vdupq_n_u16(0), e1_0 = e0_0, o0_0 = e0_0, o1_0 = e0_0;
            uint16x8_t e0_1 = e0_0,           e1_1 = e0_0, o0_1 = e0_0, o1_1 = e0_0;

            for (int sg = 0; sg < 4; ++sg) {
                uint8x16x2_t codes = vld2q_u8(&kp->codes[b][sg][2 * t]);
                uint8x16_t ce_lo = vandq_u8(codes.val[0], mask15);
                uint8x16_t ce_hi = vshrq_n_u8(codes.val[0], 4);
                uint8x16_t co_lo = vandq_u8(codes.val[1], mask15);
                uint8x16_t co_hi = vshrq_n_u8(codes.val[1], 4);

                uint8x16_t l0_lo = vld1q_u8(pq2[0].lut_u8[b][2 * sg]);
                uint8x16_t l0_hi = vld1q_u8(pq2[0].lut_u8[b][2 * sg + 1]);
                uint8x16_t u0 = vaddq_u8(vqtbl1q_u8(l0_lo, ce_lo), vqtbl1q_u8(l0_hi, ce_hi));
                uint8x16_t v0 = vaddq_u8(vqtbl1q_u8(l0_lo, co_lo), vqtbl1q_u8(l0_hi, co_hi));
                e0_0 = vaddw_u8(e0_0, vget_low_u8(u0)); e1_0 = vaddw_high_u8(e1_0, u0);
                o0_0 = vaddw_u8(o0_0, vget_low_u8(v0)); o1_0 = vaddw_high_u8(o1_0, v0);

                uint8x16_t l1_lo = vld1q_u8(pq2[1].lut_u8[b][2 * sg]);
                uint8x16_t l1_hi = vld1q_u8(pq2[1].lut_u8[b][2 * sg + 1]);
                uint8x16_t u1 = vaddq_u8(vqtbl1q_u8(l1_lo, ce_lo), vqtbl1q_u8(l1_hi, ce_hi));
                uint8x16_t v1 = vaddq_u8(vqtbl1q_u8(l1_lo, co_lo), vqtbl1q_u8(l1_hi, co_hi));
                e0_1 = vaddw_u8(e0_1, vget_low_u8(u1)); e1_1 = vaddw_high_u8(e1_1, u1);
                o0_1 = vaddw_u8(o0_1, vget_low_u8(v1)); o1_1 = vaddw_high_u8(o1_1, v1);
            }

            const uint16_t *hs = &kp->half_scales[b][t];
            float16x8_t h_e0 = vreinterpretq_f16_u16(vld1q_u16(hs +  0));
            float16x8_t h_e1 = vreinterpretq_f16_u16(vld1q_u16(hs +  8));
            float16x8_t h_o0 = vreinterpretq_f16_u16(vld1q_u16(hs + 32));
            float16x8_t h_o1 = vreinterpretq_f16_u16(vld1q_u16(hs + 40));

            float32x4_t f_e00 = vcvt_f32_f16(vget_low_f16(h_e0)), f_e01 = vcvt_f32_f16(vget_high_f16(h_e0));
            float32x4_t f_e10 = vcvt_f32_f16(vget_low_f16(h_e1)), f_e11 = vcvt_f32_f16(vget_high_f16(h_e1));
            float32x4_t f_o00 = vcvt_f32_f16(vget_low_f16(h_o0)), f_o01 = vcvt_f32_f16(vget_high_f16(h_o0));
            float32x4_t f_o10 = vcvt_f32_f16(vget_low_f16(h_o1)), f_o11 = vcvt_f32_f16(vget_high_f16(h_o1));

            float ls0 = pq2[0].lut_scale_idx28[b];
            neon_accum_scaled_pre_f32_nf1(ev0 + 0, e0_0, f_e00, f_e01, ls0);
            neon_accum_scaled_pre_f32_nf1(ev0 + 2, e1_0, f_e10, f_e11, ls0);
            neon_accum_scaled_pre_f32_nf1(od0 + 0, o0_0, f_o00, f_o01, ls0);
            neon_accum_scaled_pre_f32_nf1(od0 + 2, o1_0, f_o10, f_o11, ls0);

            float ls1 = pq2[1].lut_scale_idx28[b];
            neon_accum_scaled_pre_f32_nf1(ev1 + 0, e0_1, f_e00, f_e01, ls1);
            neon_accum_scaled_pre_f32_nf1(ev1 + 2, e1_1, f_e10, f_e11, ls1);
            neon_accum_scaled_pre_f32_nf1(od1 + 0, o0_1, f_o00, f_o01, ls1);
            neon_accum_scaled_pre_f32_nf1(od1 + 2, o1_1, f_o10, f_o11, ls1);
        }

        int16x8_t se0_0 = neon_f32x8_to_s16_idx28(ev0[0], ev0[1]);
        int16x8_t se1_0 = neon_f32x8_to_s16_idx28(ev0[2], ev0[3]);
        int16x8_t so0_0 = neon_f32x8_to_s16_idx28(od0[0], od0[1]);
        int16x8_t so1_0 = neon_f32x8_to_s16_idx28(od0[2], od0[3]);
        vst1q_s16(scores0 + t +  0, se0_0);
        vst1q_s16(scores0 + t +  8, se1_0);
        vst1q_s16(scores0 + t + 32, so0_0);
        vst1q_s16(scores0 + t + 40, so1_0);
        int16_t me0 = vmaxvq_s16(vmaxq_s16(se0_0, se1_0));
        int16_t mo0 = vmaxvq_s16(vmaxq_s16(so0_0, so1_0));
        if (me0 > max_ev0) max_ev0 = me0;
        if (mo0 > max_od0) max_od0 = mo0;

        int16x8_t se0_1 = neon_f32x8_to_s16_idx28(ev1[0], ev1[1]);
        int16x8_t se1_1 = neon_f32x8_to_s16_idx28(ev1[2], ev1[3]);
        int16x8_t so0_1 = neon_f32x8_to_s16_idx28(od1[0], od1[1]);
        int16x8_t so1_1 = neon_f32x8_to_s16_idx28(od1[2], od1[3]);
        vst1q_s16(scores1 + t +  0, se0_1);
        vst1q_s16(scores1 + t +  8, se1_1);
        vst1q_s16(scores1 + t + 32, so0_1);
        vst1q_s16(scores1 + t + 40, so1_1);
        int16_t me1 = vmaxvq_s16(vmaxq_s16(se0_1, se1_1));
        int16_t mo1 = vmaxvq_s16(vmaxq_s16(so0_1, so1_1));
        if (me1 > max_ev1) max_ev1 = me1;
        if (mo1 > max_od1) max_od1 = mo1;
    }
    if (peaks0) {
        peaks0[0] = max_ev0;
        peaks0[1] = max_od0;
    }
    if (peaks1) {
        peaks1[0] = max_ev1;
        peaks1[1] = max_od1;
    }
}

LUT_KV_TARGET_NEON
static void neon_score_page_2q_nf1_idx28(const prepared_q_t *pq2,
                                         const lut_k_nf1_page64_t *kp,
                                         int16_t scores0[64],
                                         int16_t scores1[64]) {
    neon_score_page_2q_nf1_peaks_idx28(pq2, kp, scores0, scores1, NULL, NULL);
}

LUT_KV_TARGET_NEON __attribute__((noinline))
static void neon_score_page_4q_nf1_peaks_idx28(const prepared_q_t *pq4,
                                               const lut_k_nf1_page64_t *kp,
                                               int16_t scores[4][64],
                                               int16_t peaks[4][2]) {
    const uint8x16_t mask15 = vdupq_n_u8(15);
    int16_t max_ev[4] = { INT16_MIN, INT16_MIN, INT16_MIN, INT16_MIN };
    int16_t max_od[4] = { INT16_MIN, INT16_MIN, INT16_MIN, INT16_MIN };

    for (int t = 0; t < 32; t += 16) {
        float f_buf[4][32] __attribute__((aligned(64)));

        for (int b = 0; b < 4; ++b) {
            uint16x8_t e0_0 = vdupq_n_u16(0), e1_0 = e0_0, o0_0 = e0_0, o1_0 = e0_0;
            uint16x8_t e0_1 = e0_0,           e1_1 = e0_0, o0_1 = e0_0, o1_1 = e0_0;
            uint16x8_t e0_2 = e0_0,           e1_2 = e0_0, o0_2 = e0_0, o1_2 = e0_0;
            uint16x8_t e0_3 = e0_0,           e1_3 = e0_0, o0_3 = e0_0, o1_3 = e0_0;

            for (int sg = 0; sg < 4; ++sg) {
                uint8x16x2_t codes = vld2q_u8(&kp->codes[b][sg][2 * t]);
                uint8x16_t ce_lo = vandq_u8(codes.val[0], mask15);
                uint8x16_t ce_hi = vshrq_n_u8(codes.val[0], 4);
                uint8x16_t co_lo = vandq_u8(codes.val[1], mask15);
                uint8x16_t co_hi = vshrq_n_u8(codes.val[1], 4);

#define NEON_4Q_NF1_LUT_ACC(qi, ea, eb, oa, ob) do { \
                    uint8x16_t l_lo = vld1q_u8(pq4[qi].lut_u8[b][2 * sg]); \
                    uint8x16_t l_hi = vld1q_u8(pq4[qi].lut_u8[b][2 * sg + 1]); \
                    uint8x16_t u = vaddq_u8(vqtbl1q_u8(l_lo, ce_lo), vqtbl1q_u8(l_hi, ce_hi)); \
                    uint8x16_t v = vaddq_u8(vqtbl1q_u8(l_lo, co_lo), vqtbl1q_u8(l_hi, co_hi)); \
                    (ea) = vaddw_u8((ea), vget_low_u8(u)); (eb) = vaddw_high_u8((eb), u); \
                    (oa) = vaddw_u8((oa), vget_low_u8(v)); (ob) = vaddw_high_u8((ob), v); \
                } while (0)

                NEON_4Q_NF1_LUT_ACC(0, e0_0, e1_0, o0_0, o1_0);
                NEON_4Q_NF1_LUT_ACC(1, e0_1, e1_1, o0_1, o1_1);
                NEON_4Q_NF1_LUT_ACC(2, e0_2, e1_2, o0_2, o1_2);
                NEON_4Q_NF1_LUT_ACC(3, e0_3, e1_3, o0_3, o1_3);
#undef NEON_4Q_NF1_LUT_ACC
            }

            const uint16_t *hs = &kp->half_scales[b][t];
            float16x8_t h_e0 = vreinterpretq_f16_u16(vld1q_u16(hs +  0));
            float16x8_t h_e1 = vreinterpretq_f16_u16(vld1q_u16(hs +  8));
            float16x8_t h_o0 = vreinterpretq_f16_u16(vld1q_u16(hs + 32));
            float16x8_t h_o1 = vreinterpretq_f16_u16(vld1q_u16(hs + 40));

            float32x4_t f_e00 = vcvt_f32_f16(vget_low_f16(h_e0)), f_e01 = vcvt_f32_f16(vget_high_f16(h_e0));
            float32x4_t f_e10 = vcvt_f32_f16(vget_low_f16(h_e1)), f_e11 = vcvt_f32_f16(vget_high_f16(h_e1));
            float32x4_t f_o00 = vcvt_f32_f16(vget_low_f16(h_o0)), f_o01 = vcvt_f32_f16(vget_high_f16(h_o0));
            float32x4_t f_o10 = vcvt_f32_f16(vget_low_f16(h_o1)), f_o11 = vcvt_f32_f16(vget_high_f16(h_o1));

#define NEON_4Q_NF1_FOLD(qi, ea, eb, oa, ob) do { \
                float ls = pq4[qi].lut_scale_idx28[b]; \
                float32x4_t s_e00 = vmulq_n_f32(f_e00, ls), s_e01 = vmulq_n_f32(f_e01, ls); \
                float32x4_t s_e10 = vmulq_n_f32(f_e10, ls), s_e11 = vmulq_n_f32(f_e11, ls); \
                float32x4_t s_o00 = vmulq_n_f32(f_o00, ls), s_o01 = vmulq_n_f32(f_o01, ls); \
                float32x4_t s_o10 = vmulq_n_f32(f_o10, ls), s_o11 = vmulq_n_f32(f_o11, ls); \
                int16x8_t ze0 = vreinterpretq_s16_u16(vsubq_u16((ea), vdupq_n_u16(504))); \
                int16x8_t ze1 = vreinterpretq_s16_u16(vsubq_u16((eb), vdupq_n_u16(504))); \
                int16x8_t zo0 = vreinterpretq_s16_u16(vsubq_u16((oa), vdupq_n_u16(504))); \
                int16x8_t zo1 = vreinterpretq_s16_u16(vsubq_u16((ob), vdupq_n_u16(504))); \
                float32x4_t q_e00 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(ze0))); \
                float32x4_t q_e01 = vcvtq_f32_s32(vmovl_high_s16(ze0)); \
                float32x4_t q_e10 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(ze1))); \
                float32x4_t q_e11 = vcvtq_f32_s32(vmovl_high_s16(ze1)); \
                float32x4_t q_o00 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(zo0))); \
                float32x4_t q_o01 = vcvtq_f32_s32(vmovl_high_s16(zo0)); \
                float32x4_t q_o10 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(zo1))); \
                float32x4_t q_o11 = vcvtq_f32_s32(vmovl_high_s16(zo1)); \
                if (b == 0) { \
                    vst1q_f32(f_buf[qi] +  0, vmulq_f32(q_e00, s_e00)); \
                    vst1q_f32(f_buf[qi] +  4, vmulq_f32(q_e01, s_e01)); \
                    vst1q_f32(f_buf[qi] +  8, vmulq_f32(q_e10, s_e10)); \
                    vst1q_f32(f_buf[qi] + 12, vmulq_f32(q_e11, s_e11)); \
                    vst1q_f32(f_buf[qi] + 16, vmulq_f32(q_o00, s_o00)); \
                    vst1q_f32(f_buf[qi] + 20, vmulq_f32(q_o01, s_o01)); \
                    vst1q_f32(f_buf[qi] + 24, vmulq_f32(q_o10, s_o10)); \
                    vst1q_f32(f_buf[qi] + 28, vmulq_f32(q_o11, s_o11)); \
                } else if (b < 3) { \
                    vst1q_f32(f_buf[qi] +  0, vfmaq_f32(vld1q_f32(f_buf[qi] +  0), q_e00, s_e00)); \
                    vst1q_f32(f_buf[qi] +  4, vfmaq_f32(vld1q_f32(f_buf[qi] +  4), q_e01, s_e01)); \
                    vst1q_f32(f_buf[qi] +  8, vfmaq_f32(vld1q_f32(f_buf[qi] +  8), q_e10, s_e10)); \
                    vst1q_f32(f_buf[qi] + 12, vfmaq_f32(vld1q_f32(f_buf[qi] + 12), q_e11, s_e11)); \
                    vst1q_f32(f_buf[qi] + 16, vfmaq_f32(vld1q_f32(f_buf[qi] + 16), q_o00, s_o00)); \
                    vst1q_f32(f_buf[qi] + 20, vfmaq_f32(vld1q_f32(f_buf[qi] + 20), q_o01, s_o01)); \
                    vst1q_f32(f_buf[qi] + 24, vfmaq_f32(vld1q_f32(f_buf[qi] + 24), q_o10, s_o10)); \
                    vst1q_f32(f_buf[qi] + 28, vfmaq_f32(vld1q_f32(f_buf[qi] + 28), q_o11, s_o11)); \
                } else { \
                    int16x8_t se0 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] +  0), q_e00, s_e00), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] +  4), q_e01, s_e01)); \
                    int16x8_t se1 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] +  8), q_e10, s_e10), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 12), q_e11, s_e11)); \
                    int16x8_t so0 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 16), q_o00, s_o00), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 20), q_o01, s_o01)); \
                    int16x8_t so1 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 24), q_o10, s_o10), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 28), q_o11, s_o11)); \
                    vst1q_s16(scores[qi] + t +  0, se0); \
                    vst1q_s16(scores[qi] + t +  8, se1); \
                    vst1q_s16(scores[qi] + t + 32, so0); \
                    vst1q_s16(scores[qi] + t + 40, so1); \
                    int16_t me = vmaxvq_s16(vmaxq_s16(se0, se1)); \
                    int16_t mo = vmaxvq_s16(vmaxq_s16(so0, so1)); \
                    if (me > max_ev[qi]) max_ev[qi] = me; \
                    if (mo > max_od[qi]) max_od[qi] = mo; \
                } \
            } while (0)

            NEON_4Q_NF1_FOLD(0, e0_0, e1_0, o0_0, o1_0);
            NEON_4Q_NF1_FOLD(1, e0_1, e1_1, o0_1, o1_1);
            NEON_4Q_NF1_FOLD(2, e0_2, e1_2, o0_2, o1_2);
            NEON_4Q_NF1_FOLD(3, e0_3, e1_3, o0_3, o1_3);
#undef NEON_4Q_NF1_FOLD
        }
    }

    if (peaks) {
        for (int q = 0; q < 4; ++q) {
            peaks[q][0] = max_ev[q];
            peaks[q][1] = max_od[q];
        }
    }
}

LUT_KV_TARGET_NEON __attribute__((noinline))
static void neon_score_page_3q_nf1_peaks_idx28(const prepared_q_t *pq3,
                                               const lut_k_nf1_page64_t *kp,
                                               int16_t scores[3][64],
                                               int16_t peaks[3][2]) {
    const uint8x16_t mask15 = vdupq_n_u8(15);
    int16_t max_ev[3] = { INT16_MIN, INT16_MIN, INT16_MIN };
    int16_t max_od[3] = { INT16_MIN, INT16_MIN, INT16_MIN };

    for (int t = 0; t < 32; t += 16) {
        float f_buf[3][32] __attribute__((aligned(64)));

        for (int b = 0; b < 4; ++b) {
            uint16x8_t e0_0 = vdupq_n_u16(0), e1_0 = e0_0, o0_0 = e0_0, o1_0 = e0_0;
            uint16x8_t e0_1 = e0_0,           e1_1 = e0_0, o0_1 = e0_0, o1_1 = e0_0;
            uint16x8_t e0_2 = e0_0,           e1_2 = e0_0, o0_2 = e0_0, o1_2 = e0_0;

            for (int sg = 0; sg < 4; ++sg) {
                uint8x16x2_t codes = vld2q_u8(&kp->codes[b][sg][2 * t]);
                uint8x16_t ce_lo = vandq_u8(codes.val[0], mask15);
                uint8x16_t ce_hi = vshrq_n_u8(codes.val[0], 4);
                uint8x16_t co_lo = vandq_u8(codes.val[1], mask15);
                uint8x16_t co_hi = vshrq_n_u8(codes.val[1], 4);

#define NEON_3Q_NF1_LUT_ACC(qi, ea, eb, oa, ob) do { \
                    uint8x16_t l_lo = vld1q_u8(pq3[qi].lut_u8[b][2 * sg]); \
                    uint8x16_t l_hi = vld1q_u8(pq3[qi].lut_u8[b][2 * sg + 1]); \
                    uint8x16_t u = vaddq_u8(vqtbl1q_u8(l_lo, ce_lo), vqtbl1q_u8(l_hi, ce_hi)); \
                    uint8x16_t v = vaddq_u8(vqtbl1q_u8(l_lo, co_lo), vqtbl1q_u8(l_hi, co_hi)); \
                    (ea) = vaddw_u8((ea), vget_low_u8(u)); (eb) = vaddw_high_u8((eb), u); \
                    (oa) = vaddw_u8((oa), vget_low_u8(v)); (ob) = vaddw_high_u8((ob), v); \
                } while (0)

                NEON_3Q_NF1_LUT_ACC(0, e0_0, e1_0, o0_0, o1_0);
                NEON_3Q_NF1_LUT_ACC(1, e0_1, e1_1, o0_1, o1_1);
                NEON_3Q_NF1_LUT_ACC(2, e0_2, e1_2, o0_2, o1_2);
#undef NEON_3Q_NF1_LUT_ACC
            }

            const uint16_t *hs = &kp->half_scales[b][t];
            float16x8_t h_e0 = vreinterpretq_f16_u16(vld1q_u16(hs +  0));
            float16x8_t h_e1 = vreinterpretq_f16_u16(vld1q_u16(hs +  8));
            float16x8_t h_o0 = vreinterpretq_f16_u16(vld1q_u16(hs + 32));
            float16x8_t h_o1 = vreinterpretq_f16_u16(vld1q_u16(hs + 40));

            float32x4_t f_e00 = vcvt_f32_f16(vget_low_f16(h_e0)), f_e01 = vcvt_f32_f16(vget_high_f16(h_e0));
            float32x4_t f_e10 = vcvt_f32_f16(vget_low_f16(h_e1)), f_e11 = vcvt_f32_f16(vget_high_f16(h_e1));
            float32x4_t f_o00 = vcvt_f32_f16(vget_low_f16(h_o0)), f_o01 = vcvt_f32_f16(vget_high_f16(h_o0));
            float32x4_t f_o10 = vcvt_f32_f16(vget_low_f16(h_o1)), f_o11 = vcvt_f32_f16(vget_high_f16(h_o1));

#define NEON_3Q_NF1_FOLD(qi, ea, eb, oa, ob) do { \
                float ls = pq3[qi].lut_scale_idx28[b]; \
                float32x4_t s_e00 = vmulq_n_f32(f_e00, ls), s_e01 = vmulq_n_f32(f_e01, ls); \
                float32x4_t s_e10 = vmulq_n_f32(f_e10, ls), s_e11 = vmulq_n_f32(f_e11, ls); \
                float32x4_t s_o00 = vmulq_n_f32(f_o00, ls), s_o01 = vmulq_n_f32(f_o01, ls); \
                float32x4_t s_o10 = vmulq_n_f32(f_o10, ls), s_o11 = vmulq_n_f32(f_o11, ls); \
                int16x8_t ze0 = vreinterpretq_s16_u16(vsubq_u16((ea), vdupq_n_u16(504))); \
                int16x8_t ze1 = vreinterpretq_s16_u16(vsubq_u16((eb), vdupq_n_u16(504))); \
                int16x8_t zo0 = vreinterpretq_s16_u16(vsubq_u16((oa), vdupq_n_u16(504))); \
                int16x8_t zo1 = vreinterpretq_s16_u16(vsubq_u16((ob), vdupq_n_u16(504))); \
                float32x4_t q_e00 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(ze0))); \
                float32x4_t q_e01 = vcvtq_f32_s32(vmovl_high_s16(ze0)); \
                float32x4_t q_e10 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(ze1))); \
                float32x4_t q_e11 = vcvtq_f32_s32(vmovl_high_s16(ze1)); \
                float32x4_t q_o00 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(zo0))); \
                float32x4_t q_o01 = vcvtq_f32_s32(vmovl_high_s16(zo0)); \
                float32x4_t q_o10 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(zo1))); \
                float32x4_t q_o11 = vcvtq_f32_s32(vmovl_high_s16(zo1)); \
                if (b == 0) { \
                    vst1q_f32(f_buf[qi] +  0, vmulq_f32(q_e00, s_e00)); \
                    vst1q_f32(f_buf[qi] +  4, vmulq_f32(q_e01, s_e01)); \
                    vst1q_f32(f_buf[qi] +  8, vmulq_f32(q_e10, s_e10)); \
                    vst1q_f32(f_buf[qi] + 12, vmulq_f32(q_e11, s_e11)); \
                    vst1q_f32(f_buf[qi] + 16, vmulq_f32(q_o00, s_o00)); \
                    vst1q_f32(f_buf[qi] + 20, vmulq_f32(q_o01, s_o01)); \
                    vst1q_f32(f_buf[qi] + 24, vmulq_f32(q_o10, s_o10)); \
                    vst1q_f32(f_buf[qi] + 28, vmulq_f32(q_o11, s_o11)); \
                } else if (b < 3) { \
                    vst1q_f32(f_buf[qi] +  0, vfmaq_f32(vld1q_f32(f_buf[qi] +  0), q_e00, s_e00)); \
                    vst1q_f32(f_buf[qi] +  4, vfmaq_f32(vld1q_f32(f_buf[qi] +  4), q_e01, s_e01)); \
                    vst1q_f32(f_buf[qi] +  8, vfmaq_f32(vld1q_f32(f_buf[qi] +  8), q_e10, s_e10)); \
                    vst1q_f32(f_buf[qi] + 12, vfmaq_f32(vld1q_f32(f_buf[qi] + 12), q_e11, s_e11)); \
                    vst1q_f32(f_buf[qi] + 16, vfmaq_f32(vld1q_f32(f_buf[qi] + 16), q_o00, s_o00)); \
                    vst1q_f32(f_buf[qi] + 20, vfmaq_f32(vld1q_f32(f_buf[qi] + 20), q_o01, s_o01)); \
                    vst1q_f32(f_buf[qi] + 24, vfmaq_f32(vld1q_f32(f_buf[qi] + 24), q_o10, s_o10)); \
                    vst1q_f32(f_buf[qi] + 28, vfmaq_f32(vld1q_f32(f_buf[qi] + 28), q_o11, s_o11)); \
                } else { \
                    int16x8_t se0 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] +  0), q_e00, s_e00), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] +  4), q_e01, s_e01)); \
                    int16x8_t se1 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] +  8), q_e10, s_e10), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 12), q_e11, s_e11)); \
                    int16x8_t so0 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 16), q_o00, s_o00), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 20), q_o01, s_o01)); \
                    int16x8_t so1 = neon_f32x8_to_s16_idx28( \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 24), q_o10, s_o10), \
                        vfmaq_f32(vld1q_f32(f_buf[qi] + 28), q_o11, s_o11)); \
                    vst1q_s16(scores[qi] + t +  0, se0); \
                    vst1q_s16(scores[qi] + t +  8, se1); \
                    vst1q_s16(scores[qi] + t + 32, so0); \
                    vst1q_s16(scores[qi] + t + 40, so1); \
                    int16_t me = vmaxvq_s16(vmaxq_s16(se0, se1)); \
                    int16_t mo = vmaxvq_s16(vmaxq_s16(so0, so1)); \
                    if (me > max_ev[qi]) max_ev[qi] = me; \
                    if (mo > max_od[qi]) max_od[qi] = mo; \
                } \
            } while (0)

            NEON_3Q_NF1_FOLD(0, e0_0, e1_0, o0_0, o1_0);
            NEON_3Q_NF1_FOLD(1, e0_1, e1_1, o0_1, o1_1);
            NEON_3Q_NF1_FOLD(2, e0_2, e1_2, o0_2, o1_2);
#undef NEON_3Q_NF1_FOLD
        }
    }

    if (peaks) {
        for (int q = 0; q < 3; ++q) {
            peaks[q][0] = max_ev[q];
            peaks[q][1] = max_od[q];
        }
    }
}

NEON_INLINE void neon_valid_mask32(int valid_cnt, uint8x16_t *m_lo, uint8x16_t *m_hi) {
    if (__builtin_expect(valid_cnt >= 32, 1)) {
        *m_lo = vdupq_n_u8(0xFFu);
        *m_hi = vdupq_n_u8(0xFFu);
    } else {
        uint8x16_t vc = vdupq_n_u8((uint8_t)valid_cnt);
        *m_lo = vcgtq_u8(vc, vld1q_u8(k_neon_iota32));
        *m_hi = vcgtq_u8(vc, vld1q_u8(k_neon_iota32 + 16));
    }
}

/* Pure-integer `int16 -> uint8 -> 128B MXFP4 LUT` (0 floating-point instructions!). */
NEON_INLINE uint8x16_t neon_weights16_idx28(const neon_exp_table_t *lut,
                                            int16x8_t x_lo,
                                            int16x8_t x_hi,
                                            int16_t bias28,
                                            uint8x16_t valid_mask) {
    int16x8_t vb = vdupq_n_s16(bias28);
    uint8x16_t idx = vcombine_u8(vqmovun_s16(vqsubq_s16(x_lo, vb)),
                                 vqmovun_s16(vqsubq_s16(x_hi, vb)));
    idx = vminq_u8(idx, vdupq_n_u8(127));
    uint8x16_t w = vqtbx4q_u8(vqtbl4q_u8(lut->lo, idx),
                              lut->hi,
                              vsubq_u8(idx, vdupq_n_u8(64)));
    return vandq_u8(w, valid_mask);
}

NEON_INLINE int16_t neon_max32_i16(const int16_t *scores) {
    int16x8_t m0 = vmaxq_s16(vld1q_s16(scores +  0), vld1q_s16(scores +  8));
    int16x8_t m1 = vmaxq_s16(vld1q_s16(scores + 16), vld1q_s16(scores + 24));
    return vmaxvq_s16(vmaxq_s16(m0, m1));
}

NEON_INLINE void neon_update_max_idx28(lut_kv_partial_t *part,
                                       int *has_max,
                                       int16_t *rmax_i16,
                                       int16_t peak_i16) {
    if (*has_max) {
        float alpha = exp2f((float)((int32_t)(*rmax_i16) - (int32_t)peak_i16) * (1.0f / 28.0f));
        part->denominator *= alpha;
        for (int j = 0; j < LUT_KV_D_HEAD; j += 4)
            vst1q_f32(part->acc + j, vmulq_n_f32(vld1q_f32(part->acc + j), alpha));
    } else {
        *has_max = 1;
    }
    *rmax_i16 = peak_i16;
}

#if defined(__clang__) && !defined(vdotq_laneq_s32)
#define NEON_SDOT(acc, values, weights, lane) \
    __asm__("sdot %0.4s, %1.16b, %2.4b[%c3]" \
            : "+w"(acc) : "w"(values), "w"(weights), "i"(lane))
#else
#define NEON_SDOT(acc, values, weights, lane) \
    ((acc) = vdotq_laneq_s32((acc), (values), (weights), (lane)))
#endif

NEON_INLINE void neon_dot_channels(const uint8_t qs[4][64], int8x16_t table,
                                   int8x16_t w_lo, int8x16_t w_hi, float scale, float *out) {
    for (int c = 0; c < 16; c += 4) {
        int32x4_t dot = vdupq_n_s32(0);
#define LUT_KV_DOT_LANE(lane) do { \
            uint8x16_t bytes = vld1q_u8(qs[lane] + 4*c); \
            int8x16_t lo = vqtbl1q_s8(table, vandq_u8(bytes, vdupq_n_u8(15))); \
            int8x16_t hi = vqtbl1q_s8(table, vshrq_n_u8(bytes, 4)); \
            NEON_SDOT(dot, lo, w_lo, lane); \
            NEON_SDOT(dot, hi, w_hi, lane); \
        } while (0)
        LUT_KV_DOT_LANE(0);
        LUT_KV_DOT_LANE(1);
        LUT_KV_DOT_LANE(2);
        LUT_KV_DOT_LANE(3);
#undef LUT_KV_DOT_LANE
        vst1q_f32(out + c, vfmaq_n_f32(vld1q_f32(out + c), vcvtq_f32_s32(dot), scale));
    }
}

/* Shared-V-unpack multi-query SDOT microkernel for ARMv8.2-A (e.g. Cortex-A78AE on AGX Orin):
 * Loads and unpacks MXFP4 VNNI nibbles ONCE across `nb` active GQA queries and dual-issues
 * independent SDOT chains across query pairs `(qi, qi + 1)`.
 */
NEON_INLINE void neon_dot_channels_multiq(const uint8_t qs[4][64],
                                          int8x16_t table,
                                          const int8x16_t *w_lo,
                                          const int8x16_t *w_hi,
                                          const float *scales,
                                          float * const *outs,
                                          int nb) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    for (int c = 0; c < 16; c += 4) {
        uint8x16_t b0 = vld1q_u8(qs[0] + 4 * c);
        uint8x16_t b1 = vld1q_u8(qs[1] + 4 * c);
        uint8x16_t b2 = vld1q_u8(qs[2] + 4 * c);
        uint8x16_t b3 = vld1q_u8(qs[3] + 4 * c);

        int8x16_t lo0 = vqtbl1q_s8(table, vandq_u8(b0, m15));
        int8x16_t hi0 = vqtbl1q_s8(table, vshrq_n_u8(b0, 4));
        int8x16_t lo1 = vqtbl1q_s8(table, vandq_u8(b1, m15));
        int8x16_t hi1 = vqtbl1q_s8(table, vshrq_n_u8(b1, 4));
        int8x16_t lo2 = vqtbl1q_s8(table, vandq_u8(b2, m15));
        int8x16_t hi2 = vqtbl1q_s8(table, vshrq_n_u8(b2, 4));
        int8x16_t lo3 = vqtbl1q_s8(table, vandq_u8(b3, m15));
        int8x16_t hi3 = vqtbl1q_s8(table, vshrq_n_u8(b3, 4));

        int qi = 0;
        for (; qi + 1 < nb; qi += 2) {
            int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
            int8x16_t wlo0 = w_lo[qi],     whi0 = w_hi[qi];
            int8x16_t wlo1 = w_lo[qi + 1], whi1 = w_hi[qi + 1];
            NEON_SDOT(d0, lo0, wlo0, 0); NEON_SDOT(d1, lo0, wlo1, 0);
            NEON_SDOT(d0, hi0, whi0, 0); NEON_SDOT(d1, hi0, whi1, 0);
            NEON_SDOT(d0, lo1, wlo0, 1); NEON_SDOT(d1, lo1, wlo1, 1);
            NEON_SDOT(d0, hi1, whi0, 1); NEON_SDOT(d1, hi1, whi1, 1);
            NEON_SDOT(d0, lo2, wlo0, 2); NEON_SDOT(d1, lo2, wlo1, 2);
            NEON_SDOT(d0, hi2, whi0, 2); NEON_SDOT(d1, hi2, whi1, 2);
            NEON_SDOT(d0, lo3, wlo0, 3); NEON_SDOT(d1, lo3, wlo1, 3);
            NEON_SDOT(d0, hi3, whi0, 3); NEON_SDOT(d1, hi3, whi1, 3);
            float *o0 = outs[qi] + c;
            float *o1 = outs[qi + 1] + c;
            vst1q_f32(o0, vfmaq_n_f32(vld1q_f32(o0), vcvtq_f32_s32(d0), scales[qi]));
            vst1q_f32(o1, vfmaq_n_f32(vld1q_f32(o1), vcvtq_f32_s32(d1), scales[qi + 1]));
        }
        if (qi < nb) {
            int32x4_t d0 = vdupq_n_s32(0);
            int8x16_t wlo0 = w_lo[qi], whi0 = w_hi[qi];
            NEON_SDOT(d0, lo0, wlo0, 0); NEON_SDOT(d0, hi0, whi0, 0);
            NEON_SDOT(d0, lo1, wlo0, 1); NEON_SDOT(d0, hi1, whi0, 1);
            NEON_SDOT(d0, lo2, wlo0, 2); NEON_SDOT(d0, hi2, whi0, 2);
            NEON_SDOT(d0, lo3, wlo0, 3); NEON_SDOT(d0, hi3, whi0, 3);
            float *o0 = outs[qi] + c;
            vst1q_f32(o0, vfmaq_n_f32(vld1q_f32(o0), vcvtq_f32_s32(d0), scales[qi]));
        }
    }
}
#undef NEON_SDOT

LUT_KV_TARGET_NEON
static void neon_eval_sub_idx28(const int16_t scores[32],
                                int valid_cnt,
                                int16_t peak_i16,
                                int16_t rmax_i16,
                                const lut_v_page64_t *vp,
                                int sub,
                                const neon_exp_table_t *lut,
                                lut_kv_partial_t *part) {
    uint8x16_t valid_lo, valid_hi;
    neon_valid_mask32(valid_cnt, &valid_lo, &valid_hi);

    const int16x8_t vrmax = vdupq_n_s16(rmax_i16);
    int16x8_t u0 = vqsubq_s16(vld1q_s16(scores +  0), vrmax);
    int16x8_t u1 = vqsubq_s16(vld1q_s16(scores +  8), vrmax);
    int16x8_t u2 = vqsubq_s16(vld1q_s16(scores + 16), vrmax);
    int16x8_t u3 = vqsubq_s16(vld1q_s16(scores + 24), vrmax);

    int e_p = floor_exp_idx28((int32_t)peak_i16 - (int32_t)rmax_i16);
    int16_t bias_p = (int16_t)(28 * e_p - 58);
    uint8x16_t w0 = neon_weights16_idx28(lut, u0, u1, bias_p, valid_lo);
    uint8x16_t w1 = neon_weights16_idx28(lut, u2, u3, bias_p, valid_hi);
    int sum = (int)vaddlvq_u8(vaddq_u8(w0, w1));
    if (!sum) return;
    part->denominator += fast_ldexp_sum_f32(sum, e_p - 1);

    const int8x16_t   table    = vld1q_s8(k_lut_s8_twice);
    const uint8x16_t  vz8      = vdupq_n_u8(0);
    const uint16x8_t  vz16     = vdupq_n_u16(0);
    const int16x8_t   v127     = vdupq_n_s16(127);
    const int16x8_t   vmin_act = vdupq_n_s16(-32767);
    const int16x8_t   vninf16  = vdupq_n_s16(INT16_MIN);

    for (int b = 0; b < 4; ++b) {
        uint8x16_t ex0 = vld1q_u8(vp->exp[sub][b] +  0);
        uint8x16_t ex1 = vld1q_u8(vp->exp[sub][b] + 16);
        uint8x16_t m0  = vandq_u8(vcgtq_u8(ex0, vz8), valid_lo);
        uint8x16_t m1  = vandq_u8(vcgtq_u8(ex1, vz8), valid_hi);

        int16x8_t ev0 = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ex0))),  v127), 28);
        int16x8_t ev1 = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_high_u8(ex0)),          v127), 28);
        int16x8_t ev2 = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ex1))),  v127), 28);
        int16x8_t ev3 = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(vmovl_high_u8(ex1)),          v127), 28);

        int16x8_t adj0 = vbslq_s16(vceqq_u16(vmovl_u8(vget_low_u8(m0)), vz16), vninf16,
                                   vmaxq_s16(vqaddq_s16(u0, ev0), vmin_act));
        int16x8_t adj1 = vbslq_s16(vceqq_u16(vmovl_high_u8(m0),         vz16), vninf16,
                                   vmaxq_s16(vqaddq_s16(u1, ev1), vmin_act));
        int16x8_t adj2 = vbslq_s16(vceqq_u16(vmovl_u8(vget_low_u8(m1)), vz16), vninf16,
                                   vmaxq_s16(vqaddq_s16(u2, ev2), vmin_act));
        int16x8_t adj3 = vbslq_s16(vceqq_u16(vmovl_high_u8(m1),         vz16), vninf16,
                                   vmaxq_s16(vqaddq_s16(u3, ev3), vmin_act));

        int16_t p_tilde = vmaxvq_s16(vmaxq_s16(vmaxq_s16(adj0, adj1), vmaxq_s16(adj2, adj3)));
        if (p_tilde == INT16_MIN) continue;

        int e_tb = floor_exp_idx28((int32_t)p_tilde);
        int16_t bias_tb = (int16_t)(28 * e_tb - 58);
        uint8x16_t w_lo = neon_weights16_idx28(lut, adj0, adj1, bias_tb, m0);
        uint8x16_t w_hi = neon_weights16_idx28(lut, adj2, adj3, bias_tb, m1);
        if (!vmaxvq_u8(vorrq_u8(w_lo, w_hi))) continue;

        float scale = fast_pow2i_f32(e_tb - 2);
        for (int dp = 2 * b; dp < 2 * b + 2; ++dp)
            neon_dot_channels(vp->qs[sub][dp], table, vreinterpretq_s8_u8(w_lo),
                              vreinterpretq_s8_u8(w_hi), scale, part->acc + dp * 16);
    }
}

LUT_KV_TARGET_NEON
static void neon_attend_page_1q_idx28(const neon_page_source_t *src,
                                      int p,
                                      const prepared_q_t *pq,
                                      const neon_exp_table_t *lut,
                                      int32_t tau_idx28,
                                      lut_kv_partial_t *part,
                                      int *has_max,
                                      int16_t *rmax_i16,
                                      lut_kv_profile_t *prof) {
    int phys = src->table ? src->table[p] : p;
    int count = 64;
    if (src->tokens && src->tokens - 64 * p < count) count = src->tokens - 64 * p;
    int16_t scores[64] __attribute__((aligned(64)));
    int16_t peaks[2];
    const float *raw;
    int raw_count;
    int have_peaks = 0;
    if (p < src->packed_pages) {
        if (src->k_bits == LUT_KV_K_BITS_NF1) {
            neon_score_page_1q_nf1_peaks_idx28(pq, src->k_nf1 + phys, scores, peaks);
        } else {
            neon_score_page_1q_peaks_idx28(pq, src->k + phys, scores, peaks);
        }
        raw = src->k_sink;
        raw_count = (p == 0 && raw) ? (src->sink_len < count ? src->sink_len : count) : 0;
        have_peaks = (raw_count == 0 && count == 64);
    } else {
        raw = src->k_tail + (size_t)(p - src->packed_pages) * 64 * LUT_KV_D_HEAD;
        raw_count = count;
    }
    int cnt_arr[2] = { count < 32 ? count : 32, count > 32 ? (count - 32) : 0 };
    if (__builtin_expect(!have_peaks, 0)) {
        for (int t = 0; t < raw_count; ++t) {
            const float *kr = raw + (size_t)t * LUT_KV_D_HEAD;
            float dot = 0.0f;
            for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq->q_raw_scaled_idx28[j] * kr[j];
            scores[t] = float_idx28_to_i16_sat(dot - pq->q_mu_idx28);
        }
        for (int t = count; t < 64; ++t) scores[t] = INT16_MIN;
        peaks[0] = neon_max32_i16(scores);
        peaks[1] = cnt_arr[1] > 0 ? neon_max32_i16(scores + 32) : (int16_t)INT16_MIN;
    }
    int16_t page_max = (cnt_arr[1] > 0 && peaks[1] > peaks[0]) ? peaks[1] : peaks[0];
    int groups = count > 32 ? 2 : 1;
    if (prof) {
        ++prof->pages_total;
        prof->groups_total += (uint64_t)groups;
    }
    if (*has_max && ((int32_t)page_max - (int32_t)(*rmax_i16)) < tau_idx28) {
        if (prof) {
            ++prof->pages_skipped;
            prof->groups_skipped += (uint64_t)groups;
        }
        return;
    }
    for (int sub = 0; sub < groups; ++sub) {
        int16_t peak = peaks[sub];
        if (!(*has_max) || peak > *rmax_i16) {
            neon_update_max_idx28(part, has_max, rmax_i16, peak);
        } else if (((int32_t)peak - (int32_t)(*rmax_i16)) < tau_idx28) {
            if (prof) ++prof->groups_skipped;
            continue;
        }
        neon_eval_sub_idx28(scores + sub * 32, cnt_arr[sub], peak, *rmax_i16,
                            src->v + phys, sub, lut, part);
    }
}

LUT_KV_TARGET_NEON
static void neon_attend_page_multiq_idx28(const neon_page_source_t *src,
                                          int p,
                                          const prepared_q_t *pq,
                                          int nq,
                                          const neon_exp_table_t *lut,
                                          int32_t tau_idx28,
                                          lut_kv_partial_t *parts,
                                          int *has_max,
                                          int16_t *rmax_i16,
                                          lut_kv_profile_t *prof) {
    int phys = src->table ? src->table[p] : p;
    int count = 64;
    if (src->tokens && src->tokens - 64 * p < count) count = src->tokens - 64 * p;
    int groups = count > 32 ? 2 : 1;
    int cnt_arr[2] = { count < 32 ? count : 32, count > 32 ? (count - 32) : 0 };

    int16_t scores[LUT_KV_NEON_Q_TILE][64] __attribute__((aligned(64)));
    int16_t peaks[LUT_KV_NEON_Q_TILE][2];
    int     page_active[LUT_KV_NEON_Q_TILE];
    int     any_page_active = 0;

    if (p < src->packed_pages) {
        int q = 0;
        if (src->k_bits == LUT_KV_K_BITS_NF1) {
            const lut_k_nf1_page64_t *kp1 = src->k_nf1 + phys;
            for (; q + 4 <= nq; q += 4) {
                neon_score_page_4q_nf1_peaks_idx28(pq + q, kp1, &scores[q], &peaks[q]);
            }
            if (q + 3 <= nq) {
                neon_score_page_3q_nf1_peaks_idx28(pq + q, kp1, &scores[q], &peaks[q]);
                q += 3;
            }
            for (; q + 2 <= nq; q += 2) {
                neon_score_page_2q_nf1_peaks_idx28(pq + q, kp1, scores[q], scores[q + 1], peaks[q], peaks[q + 1]);
            }
            for (; q < nq; ++q) {
                neon_score_page_1q_nf1_peaks_idx28(pq + q, kp1, scores[q], peaks[q]);
            }
        } else {
            const lut_k_page64_t *kp2 = src->k + phys;
            for (; q + 4 <= nq; q += 4) {
                neon_score_page_4q_peaks_idx28(pq + q, kp2, &scores[q], &peaks[q]);
            }
            if (q + 3 <= nq) {
                neon_score_page_3q_peaks_idx28(pq + q, kp2, &scores[q], &peaks[q]);
                q += 3;
            }
            for (; q + 2 <= nq; q += 2) {
                neon_score_page_2q_peaks_idx28(pq + q, kp2, scores[q], scores[q + 1], peaks[q], peaks[q + 1]);
            }
            for (; q < nq; ++q) {
                neon_score_page_1q_peaks_idx28(pq + q, kp2, scores[q], peaks[q]);
            }
        }
    }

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
                scores[q][t] = float_idx28_to_i16_sat(dot - pq[q].q_mu_idx28);
            }
            for (int t = count; t < 64; ++t) scores[q][t] = INT16_MIN;
            peaks[q][0] = neon_max32_i16(scores[q]);
            peaks[q][1] = cnt_arr[1] > 0 ? neon_max32_i16(scores[q] + 32) : (int16_t)INT16_MIN;
        }
    }

    for (int q = 0; q < nq; ++q) {
        int16_t page_max = (cnt_arr[1] > 0 && peaks[q][1] > peaks[q][0]) ? peaks[q][1] : peaks[q][0];

        if (prof) {
            ++prof->pages_total;
            prof->groups_total += (uint64_t)groups;
        }
        if (has_max[q] && ((int32_t)page_max - (int32_t)rmax_i16[q]) < tau_idx28) {
            if (prof) {
                ++prof->pages_skipped;
                prof->groups_skipped += (uint64_t)groups;
            }
            page_active[q] = 0;
        } else {
            page_active[q] = 1;
            any_page_active = 1;
        }
    }

    if (!any_page_active) return;

    const lut_v_page64_t *vp = src->v + phys;
    const int8x16_t  v_table  = vld1q_s8(k_lut_s8_twice);
    const uint8x16_t vz8      = vdupq_n_u8(0);
    const uint16x8_t vz16     = vdupq_n_u16(0);
    const int16x8_t  v127     = vdupq_n_s16(127);
    const int16x8_t  vmin_act = vdupq_n_s16(-32767);
    const int16x8_t  vninf16  = vdupq_n_s16(INT16_MIN);

    for (int sub = 0; sub < groups; ++sub) {
        uint8x16_t valid_lo, valid_hi;
        neon_valid_mask32(cnt_arr[sub], &valid_lo, &valid_hi);

        int       active_qs[LUT_KV_NEON_Q_TILE];
        int16x8_t u_shifted[LUT_KV_NEON_Q_TILE][4];
        int       na = 0;

        for (int q = 0; q < nq; ++q) {
            if (!page_active[q]) continue;
            int16_t peak = peaks[q][sub];

            if (!has_max[q] || peak > rmax_i16[q]) {
                neon_update_max_idx28(parts + q, &has_max[q], &rmax_i16[q], peak);
            } else if (((int32_t)peak - (int32_t)rmax_i16[q]) < tau_idx28) {
                if (prof) ++prof->groups_skipped;
                continue;
            }

            const int16_t *sq = scores[q] + sub * 32;
            const int16x8_t vrm = vdupq_n_s16(rmax_i16[q]);
            int16x8_t u0 = vqsubq_s16(vld1q_s16(sq +  0), vrm);
            int16x8_t u1 = vqsubq_s16(vld1q_s16(sq +  8), vrm);
            int16x8_t u2 = vqsubq_s16(vld1q_s16(sq + 16), vrm);
            int16x8_t u3 = vqsubq_s16(vld1q_s16(sq + 24), vrm);

            int e_p = floor_exp_idx28((int32_t)peak - (int32_t)rmax_i16[q]);
            int16_t bias_p = (int16_t)(28 * e_p - 58);
            uint8x16_t w0 = neon_weights16_idx28(lut, u0, u1, bias_p, valid_lo);
            uint8x16_t w1 = neon_weights16_idx28(lut, u2, u3, bias_p, valid_hi);
            int sum = (int)vaddlvq_u8(vaddq_u8(w0, w1));
            if (!sum) continue;
            parts[q].denominator += fast_ldexp_sum_f32(sum, e_p - 1);

            u_shifted[na][0] = u0;
            u_shifted[na][1] = u1;
            u_shifted[na][2] = u2;
            u_shifted[na][3] = u3;
            active_qs[na++] = q;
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

            int8x16_t w_lo_arr[LUT_KV_NEON_Q_TILE];
            int8x16_t w_hi_arr[LUT_KV_NEON_Q_TILE];
            float     blk_scales[LUT_KV_NEON_Q_TILE];
            float    *outs_even[LUT_KV_NEON_Q_TILE];
            float    *outs_odd[LUT_KV_NEON_Q_TILE];
            int       nb = 0;

            for (int ai = 0; ai < na; ++ai) {
                int q = active_qs[ai];
                int16x8_t adj0 = vbslq_s16(zm0, vninf16, vmaxq_s16(vqaddq_s16(u_shifted[ai][0], ev0), vmin_act));
                int16x8_t adj1 = vbslq_s16(zm1, vninf16, vmaxq_s16(vqaddq_s16(u_shifted[ai][1], ev1), vmin_act));
                int16x8_t adj2 = vbslq_s16(zm2, vninf16, vmaxq_s16(vqaddq_s16(u_shifted[ai][2], ev2), vmin_act));
                int16x8_t adj3 = vbslq_s16(zm3, vninf16, vmaxq_s16(vqaddq_s16(u_shifted[ai][3], ev3), vmin_act));

                int16_t p_tilde = vmaxvq_s16(vmaxq_s16(vmaxq_s16(adj0, adj1), vmaxq_s16(adj2, adj3)));
                if (p_tilde == INT16_MIN) continue;

                int e_tb = floor_exp_idx28((int32_t)p_tilde);
                int16_t bias_tb = (int16_t)(28 * e_tb - 58);
                uint8x16_t wl = neon_weights16_idx28(lut, adj0, adj1, bias_tb, m0);
                uint8x16_t wh = neon_weights16_idx28(lut, adj2, adj3, bias_tb, m1);
                if (!vmaxvq_u8(vorrq_u8(wl, wh))) continue;

                w_lo_arr[nb]   = vreinterpretq_s8_u8(wl);
                w_hi_arr[nb]   = vreinterpretq_s8_u8(wh);
                blk_scales[nb] = fast_pow2i_f32(e_tb - 2);
                outs_even[nb]  = parts[q].acc + (2 * b) * 16;
                outs_odd[nb]   = parts[q].acc + (2 * b + 1) * 16;
                ++nb;
            }

            if (nb == 0) continue;

            neon_dot_channels_multiq(vp->qs[sub][2 * b],     v_table, w_lo_arr, w_hi_arr, blk_scales, outs_even, nb);
            neon_dot_channels_multiq(vp->qs[sub][2 * b + 1], v_table, w_lo_arr, w_hi_arr, blk_scales, outs_odd,  nb);
        }
    }
}

LUT_KV_TARGET_NEON
static void neon_page_range(const neon_page_source_t *src, const prepared_q_t *pq, int n_q,
                            int start, int end, float tau, lut_kv_partial_t *parts,
                            lut_kv_profile_t *prof) {
    const neon_exp_table_t lut = { vld1q_u8_x4(g_exp2_mxfp4_lut),
                                   vld1q_u8_x4(g_exp2_mxfp4_lut + 64) };
    const int32_t tau_idx28 = blasst_tau_to_idx28(tau);

    if (n_q == 1) {
        int has_max = 0;
        int16_t rmax_i16 = 0;
        partial_init_idx28_state(parts, &has_max, &rmax_i16);
        for (int p = start; p < end; ++p) {
            if (p + 2 < end && p + 2 < src->packed_pages) {
                int pf_k = src->table ? src->table[p + 2] : (p + 2);
                if (src->k_bits == LUT_KV_K_BITS_NF1) prefetch_k_nf1_page_neon(src->k_nf1 + pf_k);
                else                                  prefetch_k_page_neon(src->k + pf_k);
            }
            neon_attend_page_1q_idx28(src, p, pq, &lut, tau_idx28, parts, &has_max, &rmax_i16, prof);
        }
        parts->row_max = has_max ? ((float)rmax_i16 * (1.0f / 28.0f)) : -INFINITY;
        return;
    }

    if (n_q <= LUT_KV_NEON_Q_TILE) {
        int has_max[LUT_KV_NEON_Q_TILE];
        int16_t rmax_i16[LUT_KV_NEON_Q_TILE];
        for (int q = 0; q < n_q; ++q) {
            partial_init_idx28_state(parts + q, &has_max[q], &rmax_i16[q]);
        }
        for (int p = start; p < end; ++p) {
            if (p + 2 < end && p + 2 < src->packed_pages) {
                int pf_k = src->table ? src->table[p + 2] : (p + 2);
                if (src->k_bits == LUT_KV_K_BITS_NF1) prefetch_k_nf1_page_neon(src->k_nf1 + pf_k);
                else                                  prefetch_k_page_neon(src->k + pf_k);
            }
            neon_attend_page_multiq_idx28(src, p, pq, n_q, &lut, tau_idx28,
                                          parts, has_max, rmax_i16, prof);
        }
        for (int q = 0; q < n_q; ++q) {
            parts[q].row_max = has_max[q] ? ((float)rmax_i16[q] * (1.0f / 28.0f)) : -INFINITY;
        }
        return;
    }

    /* For large multi-query bundles (`9..64` queries), keep 16 KV pages (`110.6 KiB`) warm in
     * private L2 across 8-query GQA tiles while sharing K & V unpacks within each 8-query tile.
     */
    for (int l2p = start; l2p < end; l2p += 16) {
        int l2_end = end - l2p < 16 ? end : l2p + 16;
        for (int qb = 0; qb < n_q; qb += LUT_KV_NEON_Q_TILE) {
            int q_cnt = (n_q - qb < LUT_KV_NEON_Q_TILE) ? (n_q - qb) : LUT_KV_NEON_Q_TILE;
            int has_max[LUT_KV_NEON_Q_TILE];
            int16_t rmax_i16[LUT_KV_NEON_Q_TILE];
            for (int q = 0; q < q_cnt; ++q) {
                partial_init_idx28_state(parts + qb + q, &has_max[q], &rmax_i16[q]);
            }
            if (q_cnt == 1) {
                for (int p = l2p; p < l2_end; ++p) {
                    neon_attend_page_1q_idx28(src, p, pq + qb, &lut, tau_idx28,
                                              parts + qb, &has_max[0], &rmax_i16[0], prof);
                }
            } else {
                for (int p = l2p; p < l2_end; ++p) {
                    neon_attend_page_multiq_idx28(src, p, pq + qb, q_cnt, &lut, tau_idx28,
                                                  parts + qb, has_max, rmax_i16, prof);
                }
            }
            for (int q = 0; q < q_cnt; ++q) {
                parts[qb + q].row_max = has_max[q] ? ((float)rmax_i16[q] * (1.0f / 28.0f)) : -INFINITY;
            }
        }
    }
}

LUT_KV_TARGET_NEON
static int decode_neon(const lut_kv_cache_t *cache, const float *q_in, int n_q, float scale,
                       float tau, float *out, lut_kv_profile_t *prof) {
    double start = prof ? now_seconds() : 0.0;
    if (prof) memset(prof, 0, sizeof(*prof));
    const neon_page_source_t src = {
        .k = cache->k_pages, .k_nf1 = cache->k_nf1_pages, .v = cache->v_pages,
        .k_sink = cache->k_sink, .k_tail = cache->k_tail, .k_bits = cache->k_bits,
        .sink_len = cache->k_sink_len, .packed_pages = cache->num_full_k_pages,
        .tokens = cache->l_kv
    };
    int pages = 1 + (cache->l_kv - 1) / 64;
    for (int base = 0; base < n_q;) {
        enum { tile = LUT_KV_NEON_Q_TILE };
        prepared_q_t pq[tile];
        lut_kv_partial_t parts[tile];
        int nq = n_q - base < tile ? n_q - base : tile;
        for (int q = 0; q < nq; ++q) {
            if (prepare_query_lut(cache, q_in + (size_t)(base + q) * LUT_KV_D_HEAD, scale, pq + q)) return -1;
            lut_kv_partial_init(parts + q);
        }
        neon_page_range(&src, pq, nq, 0, pages, tau, parts, prof);
        for (int q = 0; q < nq; ++q) {
            float inv = parts[q].denominator > 0.0f ? 1.0f / parts[q].denominator : 0.0f;
            float *row = out + (size_t)(base + q) * LUT_KV_D_HEAD;
            for (int j = 0; j < LUT_KV_D_HEAD; j += 4)
                vst1q_f32(row + j, vmulq_n_f32(vld1q_f32(parts[q].acc + j), inv));
        }
        base += nq;
    }
    if (prof) prof->total_us = (now_seconds() - start) * 1e6;
    return 0;
}


LUT_KV_TARGET_NEON
static void neon_raw_tail(const float *k, const float *v, int count, const prepared_q_t *pq,
                          int n_q, lut_kv_partial_t *parts) {
    for (int q = 0; q < n_q; ++q) {
        lut_kv_partial_t *part = parts + q;
        float scores[LUT_KV_DEFAULT_RESIDUAL_K], peak = -INFINITY;
        for (int t = 0; t < count; ++t) {
            const float *row = k + (size_t)t*LUT_KV_D_HEAD;
            float32x4_t sum = vdupq_n_f32(0);
            for (int j = 0; j < LUT_KV_D_HEAD; j += 4)
                sum = vfmaq_f32(sum, vld1q_f32(row + j), vld1q_f32(pq[q].q_raw_scaled + j));
            scores[t] = vaddvq_f32(sum) - pq[q].q_mu_log2;
            if (scores[t] > peak) peak = scores[t];
        }
        if (peak > part->row_max) neon_update_max(part, peak);
        for (int t = 0; t < count; ++t) {
            float w = exp2f(scores[t] - part->row_max);
            part->denominator += w;
            const float *row = v + (size_t)t*LUT_KV_D_HEAD;
            for (int j = 0; j < LUT_KV_D_HEAD; j += 4)
                vst1q_f32(part->acc + j, vfmaq_n_f32(vld1q_f32(part->acc + j), vld1q_f32(row + j), w));
        }
    }
}

LUT_KV_TARGET_NEON
static int qk_decode_neon(const lut_kv_cache_t *cache,
                          const float *q_in,
                          int n_q,
                          float scale,
                          int16_t *scores_idx28_out) {
    const int total_pages  = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    const int full_k_pages = cache->num_full_k_pages;
    const size_t q_stride  = (size_t)total_pages * (size_t)LUT_KV_PAGE_TOKENS;
    const int is_nf1       = (cache->k_bits == LUT_KV_K_BITS_NF1);

    for (int base = 0; base < n_q; base += LUT_KV_NEON_Q_TILE) {
        prepared_q_t pq[LUT_KV_NEON_Q_TILE];
        int nq = (n_q - base < LUT_KV_NEON_Q_TILE) ? (n_q - base) : LUT_KV_NEON_Q_TILE;
        for (int q = 0; q < nq; ++q) {
            if (prepare_query_lut(cache, q_in + (size_t)(base + q) * LUT_KV_D_HEAD, scale, pq + q)) return -1;
        }

        int16_t scores[LUT_KV_NEON_Q_TILE][64] __attribute__((aligned(64)));
        int16_t peaks[LUT_KV_NEON_Q_TILE][2];
        for (int p = 0; p < total_pages; ++p) {
            if (p + 2 < full_k_pages) {
                if (is_nf1) prefetch_k_nf1_page_neon(&cache->k_nf1_pages[p + 2]);
                else        prefetch_k_page_neon(&cache->k_pages[p + 2]);
            }
            int base_tok = p * LUT_KV_PAGE_TOKENS;
            int count = (cache->l_kv - base_tok < LUT_KV_PAGE_TOKENS)
                            ? (cache->l_kv - base_tok)
                            : LUT_KV_PAGE_TOKENS;
            if (p < full_k_pages) {
                int q = 0;
                if (is_nf1) {
                    const lut_k_nf1_page64_t *kp1 = &cache->k_nf1_pages[p];
                    for (; q + 4 <= nq; q += 4) neon_score_page_4q_nf1_peaks_idx28(pq + q, kp1, &scores[q], &peaks[q]);
                    if (q + 3 <= nq) { neon_score_page_3q_nf1_peaks_idx28(pq + q, kp1, &scores[q], &peaks[q]); q += 3; }
                    for (; q + 2 <= nq; q += 2) neon_score_page_2q_nf1_peaks_idx28(pq + q, kp1, scores[q], scores[q + 1], peaks[q], peaks[q + 1]);
                    for (; q < nq; ++q) neon_score_page_1q_nf1_peaks_idx28(pq + q, kp1, scores[q], peaks[q]);
                } else {
                    const lut_k_page64_t *kp2 = &cache->k_pages[p];
                    for (; q + 4 <= nq; q += 4) neon_score_page_4q_peaks_idx28(pq + q, kp2, &scores[q], &peaks[q]);
                    if (q + 3 <= nq) { neon_score_page_3q_peaks_idx28(pq + q, kp2, &scores[q], &peaks[q]); q += 3; }
                    for (; q + 2 <= nq; q += 2) neon_score_page_2q_peaks_idx28(pq + q, kp2, scores[q], scores[q + 1], peaks[q], peaks[q + 1]);
                    for (; q < nq; ++q) neon_score_page_1q_peaks_idx28(pq + q, kp2, scores[q], peaks[q]);
                }
                if (__builtin_expect(p == 0 && cache->k_sink_len > 0, 0)) {
                    int sink_cnt = cache->k_sink_len < count ? cache->k_sink_len : count;
                    for (int q = 0; q < nq; ++q) {
                        for (int t = 0; t < sink_cnt; ++t) {
                            const float *kr = cache->k_sink + (size_t)t * LUT_KV_D_HEAD;
                            float dot = 0.0f;
                            for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq[q].q_raw_scaled_idx28[j] * kr[j];
                            scores[q][t] = float_idx28_to_i16_sat(dot - pq[q].q_mu_idx28);
                        }
                    }
                }
            } else {
                const float *raw = cache->k_tail + (size_t)(p - full_k_pages) * 64 * LUT_KV_D_HEAD;
                for (int q = 0; q < nq; ++q) {
                    for (int t = 0; t < count; ++t) {
                        const float *kr = raw + (size_t)t * LUT_KV_D_HEAD;
                        float dot = 0.0f;
                        for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq[q].q_raw_scaled_idx28[j] * kr[j];
                        scores[q][t] = float_idx28_to_i16_sat(dot - pq[q].q_mu_idx28);
                    }
                }
            }
            for (int q = 0; q < nq; ++q) {
                for (int t = count; t < 64; ++t) scores[q][t] = INT16_MIN;
                memcpy(scores_idx28_out + (size_t)(base + q) * q_stride + (size_t)p * LUT_KV_PAGE_TOKENS,
                       scores[q],
                       64 * sizeof(int16_t));
            }
        }
    }
    return 0;
}

#undef NEON_INLINE
