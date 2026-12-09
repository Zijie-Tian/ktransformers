/* NEON packers for canonical `lutattn` (`NF2-RMS` K + zero-search MXFP4 V). */
#define NEON_PACK_INLINE static inline LUT_KV_TARGET_NEON __attribute__((always_inline))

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

/* Single-pass pure-register NEON NF2-RMS group encoder (`G = 32`):
 *   1. Exact 512->256->128->scalar pairwise sum-of-squares tree matching Scalar & AVX-512 bit-for-bit.
 *   2. Hardware FP16 conversion of `sigma_b = sqrt(sq_sum / 32 + 1e-12f)` (`0` when `sq_sum == 0`).
 *   3. Threshold comparison `idx_j = (y_j > -T_b) + (y_j > 0) + (y_j > +T_b)` packed via
 *      `0x01041040u` multiplier into adjacent 2-channel 4-bit nibbles `lo | (hi << 4)`.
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

NEON_PACK_INLINE uint8x8_t nf2_pack_group32_bytes_neon(float32x4_t x0, float32x4_t x1,
                                                       float32x4_t x2, float32x4_t x3,
                                                       float32x4_t x4, float32x4_t x5,
                                                       float32x4_t x6, float32x4_t x7,
                                                       float thr) {
    const float32x4_t v_zero    = vdupq_n_f32(0.0f);
    const float32x4_t v_pos_thr = vdupq_n_f32(thr);
    const float32x4_t v_neg_thr = vdupq_n_f32(-thr);
    const uint32x4_t  v_magic   = vdupq_n_u32(0x01041040u);

    uint16x8_t u16_01 = vcombine_u16(vmovn_u32(nf2_idx4_u32_neon(x0, v_neg_thr, v_zero, v_pos_thr)),
                                     vmovn_u32(nf2_idx4_u32_neon(x1, v_neg_thr, v_zero, v_pos_thr)));
    uint16x8_t u16_23 = vcombine_u16(vmovn_u32(nf2_idx4_u32_neon(x2, v_neg_thr, v_zero, v_pos_thr)),
                                     vmovn_u32(nf2_idx4_u32_neon(x3, v_neg_thr, v_zero, v_pos_thr)));
    uint16x8_t u16_45 = vcombine_u16(vmovn_u32(nf2_idx4_u32_neon(x4, v_neg_thr, v_zero, v_pos_thr)),
                                     vmovn_u32(nf2_idx4_u32_neon(x5, v_neg_thr, v_zero, v_pos_thr)));
    uint16x8_t u16_67 = vcombine_u16(vmovn_u32(nf2_idx4_u32_neon(x6, v_neg_thr, v_zero, v_pos_thr)),
                                     vmovn_u32(nf2_idx4_u32_neon(x7, v_neg_thr, v_zero, v_pos_thr)));

    uint8x16_t idx_lo = vcombine_u8(vmovn_u16(u16_01), vmovn_u16(u16_23));
    uint8x16_t idx_hi = vcombine_u8(vmovn_u16(u16_45), vmovn_u16(u16_67));

    uint32x4_t pk_lo = vshrq_n_u32(vmulq_u32(vreinterpretq_u32_u8(idx_lo), v_magic), 24);
    uint32x4_t pk_hi = vshrq_n_u32(vmulq_u32(vreinterpretq_u32_u8(idx_hi), v_magic), 24);
    return vmovn_u16(vcombine_u16(vmovn_u32(pk_lo), vmovn_u32(pk_hi)));
}

NEON_PACK_INLINE void pack_nf2_k_token_neon(const float y[LUT_KV_D_HEAD],
                                            int t,
                                            lut_k_page64_t *restrict dst) {
    const int byte_slot = k_tok_byte_slot(t);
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
        float16x4_t h_vec = vcvt_f16_f32(vdupq_n_f32(sigma));
        dst->half_scales[b][t] = vget_lane_u16(vreinterpret_u16_f16(h_vec), 0);

        float thr = LUT_KV_NF2_TAU_POS * sigma;
        uint8_t pk_bytes[8];
        vst1_u8(pk_bytes, nf2_pack_group32_bytes_neon(x0, x1, x2, x3, x4, x5, x6, x7, thr));
        for (int sg = 0; sg < 8; ++sg) {
            dst->codes[b][sg][byte_slot] = pk_bytes[sg];
        }
    }
}

LUT_KV_TARGET_NEON
static void pack_k_page64_slots_lutattn_neon(const float *restrict k_rows,
                                             int start_tok,
                                             int count,
                                             int zero_dst,
                                             const float *restrict mu_k,
                                             lut_k_page64_t *restrict dst) {
    if (zero_dst) memset(dst, 0, sizeof(*dst));
    if (count <= 0) return;
    float sign[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    lut_kv_hadamard_sign128(sign);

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
