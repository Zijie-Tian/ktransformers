/* NEON packers for canonical `lutattn` (`NF2-IP` / `NF1-IP` K + zero-search MXFP4 V). */
#define NEON_PACK_INLINE static inline LUT_KV_TARGET_NEON __attribute__((always_inline))

static const uint8_t k_nf1_bit_weights16[16] __attribute__((aligned(16))) = {
    1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
    1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u
};

NEON_PACK_INLINE float pack_max_abs32_neon(const float *values) {
    float32x4_t p0 = vmaxq_f32(vabsq_f32(vld1q_f32(values +  0)),
                               vabsq_f32(vld1q_f32(values +  4)));
    float32x4_t p1 = vmaxq_f32(vabsq_f32(vld1q_f32(values +  8)),
                               vabsq_f32(vld1q_f32(values + 12)));
    float32x4_t p2 = vmaxq_f32(vabsq_f32(vld1q_f32(values + 16)),
                               vabsq_f32(vld1q_f32(values + 20)));
    float32x4_t p3 = vmaxq_f32(vabsq_f32(vld1q_f32(values + 24)),
                               vabsq_f32(vld1q_f32(values + 28)));
    return vmaxvq_f32(vmaxq_f32(vmaxq_f32(p0, p1), vmaxq_f32(p2, p3)));
}

LUT_KV_TARGET_NEON
static void fwht128_neon(float v[LUT_KV_D_HEAD]) {
    /* Stages len = 1 and len = 2 in scalar/register pairs, then vectorized len = 4..64. */
    for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
        float x0 = v[i + 0], x1 = v[i + 1], x2 = v[i + 2], x3 = v[i + 3];
        float a0 = x0 + x1, a1 = x0 - x1;
        float a2 = x2 + x3, a3 = x2 - x3;
        v[i + 0] = a0 + a2;
        v[i + 1] = a1 + a3;
        v[i + 2] = a0 - a2;
        v[i + 3] = a1 - a3;
    }
    for (int len = 4; len < LUT_KV_D_HEAD; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < LUT_KV_D_HEAD; i += step) {
            for (int j = 0; j < len; j += 4) {
                float32x4_t a = vld1q_f32(v + i + j);
                float32x4_t b = vld1q_f32(v + i + j + len);
                vst1q_f32(v + i + j, vaddq_f32(a, b));
                vst1q_f32(v + i + j + len, vsubq_f32(a, b));
            }
        }
    }
    const float32x4_t inv_sqrt = vdupq_n_f32(0.08838834764831844f);
    for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
        vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), inv_sqrt));
    }
}

/* Single-pass pure-register NEON NF2-IP group encoder (`G = 32`):
 *   1. Exact 512->256->128->scalar pairwise sum-of-squares tree matching Scalar & AVX-512 bit-for-bit.
 *   2. RMS threshold `T_b = 0.98159882f * sqrt(sq_sum / 32 + 1e-12f)` assigns fixed NF2 codes `c`.
 *   3. Exact pairwise `<y, c>` inner-product projection -> FP16 IP scale `sq_sum / <y, c>`.
 */
NEON_PACK_INLINE uint32x4_t nf2_idx4_u32_neon(float32x4_t vy,
                                              float32x4_t v_neg_thr,
                                              float32x4_t v_zero,
                                              float32x4_t v_pos_thr) {
    uint32x4_t c = vdupq_n_u32(0u);
    c = vsubq_u32(c, vcgtq_f32(vy, v_neg_thr));
    c = vsubq_u32(c, vcgtq_f32(vy, v_zero));
    c = vsubq_u32(c, vcgtq_f32(vy, v_pos_thr));
    return c;
}

NEON_PACK_INLINE float32x4_t nf2_levels_from_idx4_neon(uint32x4_t idx4,
                                                       uint8x16_t v_lv_tbl,
                                                       uint32x4_t v_mul4,
                                                       uint32x4_t v_b0123) {
    uint32x4_t bidx = vmlaq_u32(v_b0123, idx4, v_mul4);
    return vreinterpretq_f32_u8(vqtbl1q_u8(v_lv_tbl, vreinterpretq_u8_u32(bidx)));
}

NEON_PACK_INLINE void pack_nf2_k_token_neon(const float y[LUT_KV_D_HEAD],
                                            int t,
                                            lut_k_page64_t *restrict dst) {
    const int byte_slot = k_tok_byte_slot(t);
    const float32x4_t v_zero   = vdupq_n_f32(0.0f);
    const uint32x4_t  v_magic  = vdupq_n_u32(0x01041040u);
    const uint8x16_t  v_lv_tbl = vreinterpretq_u8_f32(vld1q_f32(k_nf2_levels));
    const uint32x4_t  v_mul4   = vdupq_n_u32(0x04040404u);
    const uint32x4_t  v_b0123  = vdupq_n_u32(0x03020100u);

    for (int b = 0; b < 4; ++b) {
        const float *grp = y + 32 * b;
        float32x4_t x0 = vld1q_f32(grp +  0), x1 = vld1q_f32(grp +  4);
        float32x4_t x2 = vld1q_f32(grp +  8), x3 = vld1q_f32(grp + 12);
        float32x4_t x4 = vld1q_f32(grp + 16), x5 = vld1q_f32(grp + 20);
        float32x4_t x6 = vld1q_f32(grp + 24), x7 = vld1q_f32(grp + 28);

        float32x4_t p04 = vfmaq_f32(vmulq_f32(x4, x4), x0, x0);
        float32x4_t p15 = vfmaq_f32(vmulq_f32(x5, x5), x1, x1);
        float32x4_t p26 = vfmaq_f32(vmulq_f32(x6, x6), x2, x2);
        float32x4_t p37 = vfmaq_f32(vmulq_f32(x7, x7), x3, x3);
        float32x4_t v4  = vaddq_f32(vaddq_f32(p04, p26), vaddq_f32(p15, p37));
        float sq_sum = (vgetq_lane_f32(v4, 0) + vgetq_lane_f32(v4, 2)) +
                       (vgetq_lane_f32(v4, 1) + vgetq_lane_f32(v4, 3));

        if (!(sq_sum > 0.0f)) {
            dst->half_scales[b][t] = 0u;
            for (int sg = 0; sg < 8; ++sg) {
                dst->codes[b][sg][byte_slot] = 0u;
            }
            continue;
        }

        float sigma = sqrtf(sq_sum * (1.0f / 32.0f) + LUT_KV_NF2_RMS_EPS);
        float thr   = LUT_KV_NF2_TAU_POS * sigma;
        float32x4_t v_pos_thr = vdupq_n_f32(thr);
        float32x4_t v_neg_thr = vdupq_n_f32(-thr);

        uint32x4_t i0 = nf2_idx4_u32_neon(x0, v_neg_thr, v_zero, v_pos_thr);
        uint32x4_t i1 = nf2_idx4_u32_neon(x1, v_neg_thr, v_zero, v_pos_thr);
        uint32x4_t i2 = nf2_idx4_u32_neon(x2, v_neg_thr, v_zero, v_pos_thr);
        uint32x4_t i3 = nf2_idx4_u32_neon(x3, v_neg_thr, v_zero, v_pos_thr);
        uint32x4_t i4 = nf2_idx4_u32_neon(x4, v_neg_thr, v_zero, v_pos_thr);
        uint32x4_t i5 = nf2_idx4_u32_neon(x5, v_neg_thr, v_zero, v_pos_thr);
        uint32x4_t i6 = nf2_idx4_u32_neon(x6, v_neg_thr, v_zero, v_pos_thr);
        uint32x4_t i7 = nf2_idx4_u32_neon(x7, v_neg_thr, v_zero, v_pos_thr);

        float32x4_t c0 = nf2_levels_from_idx4_neon(i0, v_lv_tbl, v_mul4, v_b0123);
        float32x4_t c1 = nf2_levels_from_idx4_neon(i1, v_lv_tbl, v_mul4, v_b0123);
        float32x4_t c2 = nf2_levels_from_idx4_neon(i2, v_lv_tbl, v_mul4, v_b0123);
        float32x4_t c3 = nf2_levels_from_idx4_neon(i3, v_lv_tbl, v_mul4, v_b0123);
        float32x4_t c4 = nf2_levels_from_idx4_neon(i4, v_lv_tbl, v_mul4, v_b0123);
        float32x4_t c5 = nf2_levels_from_idx4_neon(i5, v_lv_tbl, v_mul4, v_b0123);
        float32x4_t c6 = nf2_levels_from_idx4_neon(i6, v_lv_tbl, v_mul4, v_b0123);
        float32x4_t c7 = nf2_levels_from_idx4_neon(i7, v_lv_tbl, v_mul4, v_b0123);

        float32x4_t d04 = vfmaq_f32(vmulq_f32(x4, c4), x0, c0);
        float32x4_t d15 = vfmaq_f32(vmulq_f32(x5, c5), x1, c1);
        float32x4_t d26 = vfmaq_f32(vmulq_f32(x6, c6), x2, c2);
        float32x4_t d37 = vfmaq_f32(vmulq_f32(x7, c7), x3, c3);
        float32x4_t d4  = vaddq_f32(vaddq_f32(d04, d26), vaddq_f32(d15, d37));
        float proj = (vgetq_lane_f32(d4, 0) + vgetq_lane_f32(d4, 2)) +
                     (vgetq_lane_f32(d4, 1) + vgetq_lane_f32(d4, 3));
        float ip_scale = (proj > 0.0f) ? (sq_sum / proj) : 0.0f;
        float16x4_t h_vec = vcvt_f16_f32(vdupq_n_f32(ip_scale));
        dst->half_scales[b][t] = vget_lane_u16(vreinterpret_u16_f16(h_vec), 0);

        uint16x8_t u16_01 = vcombine_u16(vmovn_u32(i0), vmovn_u32(i1));
        uint16x8_t u16_23 = vcombine_u16(vmovn_u32(i2), vmovn_u32(i3));
        uint16x8_t u16_45 = vcombine_u16(vmovn_u32(i4), vmovn_u32(i5));
        uint16x8_t u16_67 = vcombine_u16(vmovn_u32(i6), vmovn_u32(i7));
        uint8x16_t idx_lo = vcombine_u8(vmovn_u16(u16_01), vmovn_u16(u16_23));
        uint8x16_t idx_hi = vcombine_u8(vmovn_u16(u16_45), vmovn_u16(u16_67));
        uint32x4_t pk_lo  = vshrq_n_u32(vmulq_u32(vreinterpretq_u32_u8(idx_lo), v_magic), 24);
        uint32x4_t pk_hi  = vshrq_n_u32(vmulq_u32(vreinterpretq_u32_u8(idx_hi), v_magic), 24);
        uint8_t pk_bytes[8];
        vst1_u8(pk_bytes, vmovn_u16(vcombine_u16(vmovn_u32(pk_lo), vmovn_u32(pk_hi))));
        for (int sg = 0; sg < 8; ++sg) {
            dst->codes[b][sg][byte_slot] = pk_bytes[sg];
        }
    }
}

NEON_PACK_INLINE void pack_nf1_k_token_neon(const float y[LUT_KV_D_HEAD],
                                            int t,
                                            lut_k_nf1_page64_t *restrict dst) {
    const int byte_slot = k_tok_byte_slot(t);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const uint8x16_t  v_bw   = vld1q_u8(k_nf1_bit_weights16);

    for (int b = 0; b < 4; ++b) {
        const float *grp = y + 32 * b;
        float32x4_t x0 = vld1q_f32(grp +  0), x1 = vld1q_f32(grp +  4);
        float32x4_t x2 = vld1q_f32(grp +  8), x3 = vld1q_f32(grp + 12);
        float32x4_t x4 = vld1q_f32(grp + 16), x5 = vld1q_f32(grp + 20);
        float32x4_t x6 = vld1q_f32(grp + 24), x7 = vld1q_f32(grp + 28);

        float32x4_t p04 = vfmaq_f32(vmulq_f32(x4, x4), x0, x0);
        float32x4_t p15 = vfmaq_f32(vmulq_f32(x5, x5), x1, x1);
        float32x4_t p26 = vfmaq_f32(vmulq_f32(x6, x6), x2, x2);
        float32x4_t p37 = vfmaq_f32(vmulq_f32(x7, x7), x3, x3);
        float32x4_t v4  = vaddq_f32(vaddq_f32(p04, p26), vaddq_f32(p15, p37));
        float sq_sum = (vgetq_lane_f32(v4, 0) + vgetq_lane_f32(v4, 2)) +
                       (vgetq_lane_f32(v4, 1) + vgetq_lane_f32(v4, 3));

        float32x4_t a04 = vaddq_f32(vabsq_f32(x0), vabsq_f32(x4));
        float32x4_t a15 = vaddq_f32(vabsq_f32(x1), vabsq_f32(x5));
        float32x4_t a26 = vaddq_f32(vabsq_f32(x2), vabsq_f32(x6));
        float32x4_t a37 = vaddq_f32(vabsq_f32(x3), vabsq_f32(x7));
        float32x4_t a4  = vaddq_f32(vaddq_f32(a04, a26), vaddq_f32(a15, a37));
        float l1_sum = (vgetq_lane_f32(a4, 0) + vgetq_lane_f32(a4, 2)) +
                       (vgetq_lane_f32(a4, 1) + vgetq_lane_f32(a4, 3));

        if (!(sq_sum > 0.0f) || !(l1_sum > 0.0f)) {
            dst->half_scales[b][t] = 0u;
            for (int sg = 0; sg < 4; ++sg) {
                dst->codes[b][sg][byte_slot] = 0u;
            }
            continue;
        }

        float16x4_t h_vec = vcvt_f16_f32(vdupq_n_f32(sq_sum / l1_sum));
        dst->half_scales[b][t] = vget_lane_u16(vreinterpret_u16_f16(h_vec), 0);

        uint16x8_t m01 = vcombine_u16(vmovn_u32(vcgtq_f32(x0, v_zero)),
                                      vmovn_u32(vcgtq_f32(x1, v_zero)));
        uint16x8_t m23 = vcombine_u16(vmovn_u32(vcgtq_f32(x2, v_zero)),
                                      vmovn_u32(vcgtq_f32(x3, v_zero)));
        uint16x8_t m45 = vcombine_u16(vmovn_u32(vcgtq_f32(x4, v_zero)),
                                      vmovn_u32(vcgtq_f32(x5, v_zero)));
        uint16x8_t m67 = vcombine_u16(vmovn_u32(vcgtq_f32(x6, v_zero)),
                                      vmovn_u32(vcgtq_f32(x7, v_zero)));
        uint8x16_t p_lo = vandq_u8(vcombine_u8(vmovn_u16(m01), vmovn_u16(m23)), v_bw);
        uint8x16_t p_hi = vandq_u8(vcombine_u8(vmovn_u16(m45), vmovn_u16(m67)), v_bw);
        uint8x16_t s1   = vpaddq_u8(p_lo, p_hi);
        uint8x16_t s2   = vpaddq_u8(s1, s1);
        uint8x16_t s3   = vpaddq_u8(s2, s2);
        uint32_t pk4 = vgetq_lane_u32(vreinterpretq_u32_u8(s3), 0);
        dst->codes[b][0][byte_slot] = (uint8_t)(pk4 >>  0);
        dst->codes[b][1][byte_slot] = (uint8_t)(pk4 >>  8);
        dst->codes[b][2][byte_slot] = (uint8_t)(pk4 >> 16);
        dst->codes[b][3][byte_slot] = (uint8_t)(pk4 >> 24);
    }
}

LUT_KV_TARGET_NEON
static void pack_k_page64_slots_lutattn_neon(const float *restrict k_rows,
                                             int start_tok,
                                             int count,
                                             int zero_dst,
                                             const float *restrict mu_k,
                                             const float *restrict inv_sigma_k,
                                             lut_k_page64_t *restrict dst) {
    if (zero_dst) memset(dst, 0, sizeof(*dst));
    if (count <= 0) return;
    float sign[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    lut_kv_hadamard_sign128(sign);
    if (inv_sigma_k) {
        for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
            vst1q_f32(sign + i, vmulq_f32(vld1q_f32(sign + i), vld1q_f32(inv_sigma_k + i)));
        }
    }

    for (int idx = 0; idx < count; ++idx) {
        const int t = start_tok + idx;
        const float *row = k_rows + (size_t)idx * LUT_KV_D_HEAD;
        float y[LUT_KV_D_HEAD] __attribute__((aligned(64)));
        if (mu_k) {
            for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
                float32x4_t x = vsubq_f32(vld1q_f32(row + i), vld1q_f32(mu_k + i));
                vst1q_f32(y + i, vmulq_f32(x, vld1q_f32(sign + i)));
            }
        } else {
            for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
                vst1q_f32(y + i, vmulq_f32(vld1q_f32(row + i), vld1q_f32(sign + i)));
            }
        }
        fwht128_neon(y);
        pack_nf2_k_token_neon(y, t, dst);
    }
}

LUT_KV_TARGET_NEON
static void pack_k_nf1_page64_slots_lutattn_neon(const float *restrict k_rows,
                                                 int start_tok,
                                                 int count,
                                                 int zero_dst,
                                                 const float *restrict mu_k,
                                                 const float *restrict inv_sigma_k,
                                                 lut_k_nf1_page64_t *restrict dst) {
    if (zero_dst) memset(dst, 0, sizeof(*dst));
    if (count <= 0) return;
    float sign[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    lut_kv_hadamard_sign128(sign);
    if (inv_sigma_k) {
        for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
            vst1q_f32(sign + i, vmulq_f32(vld1q_f32(sign + i), vld1q_f32(inv_sigma_k + i)));
        }
    }

    for (int idx = 0; idx < count; ++idx) {
        const int t = start_tok + idx;
        const float *row = k_rows + (size_t)idx * LUT_KV_D_HEAD;
        float y[LUT_KV_D_HEAD] __attribute__((aligned(64)));
        if (mu_k) {
            for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
                float32x4_t x = vsubq_f32(vld1q_f32(row + i), vld1q_f32(mu_k + i));
                vst1q_f32(y + i, vmulq_f32(x, vld1q_f32(sign + i)));
            }
        } else {
            for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
                vst1q_f32(y + i, vmulq_f32(vld1q_f32(row + i), vld1q_f32(sign + i)));
            }
        }
        fwht128_neon(y);
        pack_nf1_k_token_neon(y, t, dst);
    }
}

/* Magnitudes up to two form a uniform half-step grid. The three remaining
 * cutoffs alternate exclusive/inclusive/exclusive to implement even ties. */
NEON_PACK_INLINE uint32x4_t encode_four_values_neon(float32x4_t values, float inv_scale) {
    float32x4_t mag = vmulq_n_f32(vabsq_f32(values), inv_scale);
    float32x4_t small = vminq_f32(mag, vdupq_n_f32(2.0f));
    uint32x4_t codes = vcvtnq_u32_f32(vaddq_f32(small, small));
    codes = vsubq_u32(codes, vcgtq_f32(mag, vdupq_n_f32(2.5f)));
    codes = vsubq_u32(codes, vcgeq_f32(mag, vdupq_n_f32(3.5f)));
    codes = vsubq_u32(codes, vcgtq_f32(mag, vdupq_n_f32(5.0f)));
    uint32x4_t sign = vshlq_n_u32(vshrq_n_u32(vreinterpretq_u32_f32(values), 31), 3);
    return vorrq_u32(codes, sign);
}

NEON_PACK_INLINE uint8x16_t encode_16_values_neon(const float *values, float inv_scale) {
    uint16x8_t lo = vcombine_u16(vmovn_u32(encode_four_values_neon(vld1q_f32(values), inv_scale)),
                                 vmovn_u32(encode_four_values_neon(vld1q_f32(values + 4), inv_scale)));
    uint16x8_t hi = vcombine_u16(vmovn_u32(encode_four_values_neon(vld1q_f32(values + 8), inv_scale)),
                                 vmovn_u32(encode_four_values_neon(vld1q_f32(values + 12), inv_scale)));
    return vcombine_u8(vmovn_u16(lo), vmovn_u16(hi));
}

/* Exact IEEE-754 integer exponent extraction for `eb = clamp(ceil(log2(peak / 6.0f)), -126, 126)`
 * and `inv = 2^(-eb)`, eliminating external `libm` calls (`log2f`, `ceilf`, `ldexpf`).
 */
NEON_PACK_INLINE void mxfp4_scale_from_peak_neon(float peak,
                                                 uint8_t *exp_out,
                                                 float *inv_out) {
    float q = peak / 6.0f;
    uint32_t qu;
    memcpy(&qu, &q, sizeof(qu));
    int eb;
    if (__builtin_expect(qu >= 0x00800000u, 1)) {
        int e = (int)((qu >> 23) & 0xFFu) - 127;
        eb = e + ((qu & 0x007FFFFFu) != 0u ? 1 : 0);
        if (eb > 126) eb = 126;
    } else {
        eb = -126;
    }
    *exp_out = (uint8_t)(127 + eb);
    uint32_t inv_bits = (uint32_t)(127 - eb) << 23;
    memcpy(inv_out, &inv_bits, sizeof(*inv_out));
}

static void pack_v_page64_scalar(const float *restrict, int, int, lut_v_page64_t *restrict);

LUT_KV_TARGET_NEON
static void pack_v_page64_nosearch_neon(const float *restrict v_rows, int count,
                                        lut_v_page64_t *restrict dst) {
    memset(dst->exp, 0, sizeof(dst->exp));
    for (int sub = 0; sub < 2; ++sub) {
        uint8_t codes[32][128];
        int valid = count - 32*sub;
        if (valid < 0) valid = 0;
        if (valid > 32) valid = 32;
        if (valid < 32) memset(codes[valid], 0, (size_t)(32-valid)*128);
        for (int t = 0; t < valid; ++t) {
            const float *row = v_rows + (size_t)(32*sub+t) * LUT_KV_D_HEAD;
            for (int b = 0; b < 4; ++b) {
                const float *group = row + 32*b;
                float peak = pack_max_abs32_neon(group);
                if (peak == 0.0f) {
                    memset(codes[t] + 32*b, 0, 32);
                    continue;
                }
                if (!(peak < 1e18f)) {
                    pack_v_page64_scalar(v_rows, count, 0, dst);
                    return;
                }
                float inv;
                mxfp4_scale_from_peak_neon(peak, &dst->exp[sub][b][t], &inv);
                vst1q_u8(codes[t] + 32*b, encode_16_values_neon(group, inv));
                vst1q_u8(codes[t] + 32*b+16, encode_16_values_neon(group+16, inv));
            }
        }
        for (int dp = 0; dp < 8; ++dp) {
            for (int g4 = 0; g4 < 4; ++g4) {
                uint8x16x4_t rows;
                for (int lane = 0; lane < 4; ++lane) {
                    int t = 4*g4 + lane;
                    uint8x16_t low = vld1q_u8(codes[t] + dp*16);
                    uint8x16_t high = vld1q_u8(codes[t+16] + dp*16);
                    rows.val[lane] = vorrq_u8(low, vshlq_n_u8(high, 4));
                }
                /* ST4 performs the 4-token by 16-channel transpose on store. */
                vst4q_u8(dst->qs[sub][dp][g4], rows);
            }
        }
    }
}

LUT_KV_TARGET_NEON
static int encode_v_row_nosearch_neon(const float *restrict row,
                                      uint8_t exp_out[4],
                                      uint8_t codes_out[LUT_KV_D_HEAD]) {
    for (int b = 0; b < 4; ++b) {
        const float *group = row + 32 * b;
        float peak = pack_max_abs32_neon(group);
        if (peak == 0.0f) {
            exp_out[b] = 0u;
            memset(codes_out + 32 * b, 0, 32);
            continue;
        }
        if (!(peak < 1e18f)) {
            return 0;
        }
        float inv;
        mxfp4_scale_from_peak_neon(peak, &exp_out[b], &inv);
        vst1q_u8(codes_out + 32 * b, encode_16_values_neon(group, inv));
        vst1q_u8(codes_out + 32 * b + 16, encode_16_values_neon(group + 16, inv));
    }
    return 1;
}

#undef NEON_PACK_INLINE
