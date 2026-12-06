/* NEON packers for canonical `lutattn` (`had_score` K + zero-search MXFP4 V). */
LUT_KV_TARGET_NEON
static inline float pack_max_abs32_neon(const float *values) {
    float32x4_t peak = vabsq_f32(vld1q_f32(values));
    for (int i = 4; i < 32; i += 4) {
        peak = vmaxq_f32(peak, vabsq_f32(vld1q_f32(values + i)));
    }
    return vmaxvq_f32(peak);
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

LUT_KV_TARGET_NEON
static void scorefit_normal_rhs_neon(const float y[LUT_KV_D_HEAD],
                                     const float codes[LUT_KV_D_HEAD],
                                     const float *restrict score_metric,
                                     double normal[4][4],
                                     double rhs[4]) {
    float u[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    for (int i = 0; i < 4; ++i) {
        const float *zi = codes + 32 * i;
        /* Process 128 columns in two 64-float halves (16 NEON accumulators live per half)
         * so all accumulators stay in registers without spilling on 32-register AArch64.
         */
        for (int half = 0; half < 2; ++half) {
            const int base_d = half * 64;
            float32x4_t acc0  = vdupq_n_f32(0.0f), acc1  = vdupq_n_f32(0.0f);
            float32x4_t acc2  = vdupq_n_f32(0.0f), acc3  = vdupq_n_f32(0.0f);
            float32x4_t acc4  = vdupq_n_f32(0.0f), acc5  = vdupq_n_f32(0.0f);
            float32x4_t acc6  = vdupq_n_f32(0.0f), acc7  = vdupq_n_f32(0.0f);
            float32x4_t acc8  = vdupq_n_f32(0.0f), acc9  = vdupq_n_f32(0.0f);
            float32x4_t acc10 = vdupq_n_f32(0.0f), acc11 = vdupq_n_f32(0.0f);
            float32x4_t acc12 = vdupq_n_f32(0.0f), acc13 = vdupq_n_f32(0.0f);
            float32x4_t acc14 = vdupq_n_f32(0.0f), acc15 = vdupq_n_f32(0.0f);
            for (int k = 0; k < 32; ++k) {
                const float *w_row = score_metric + (size_t)(32 * i + k) * LUT_KV_D_HEAD + base_d;
                float zik = zi[k];
                acc0  = vfmaq_n_f32(acc0,  vld1q_f32(w_row +  0), zik);
                acc1  = vfmaq_n_f32(acc1,  vld1q_f32(w_row +  4), zik);
                acc2  = vfmaq_n_f32(acc2,  vld1q_f32(w_row +  8), zik);
                acc3  = vfmaq_n_f32(acc3,  vld1q_f32(w_row + 12), zik);
                acc4  = vfmaq_n_f32(acc4,  vld1q_f32(w_row + 16), zik);
                acc5  = vfmaq_n_f32(acc5,  vld1q_f32(w_row + 20), zik);
                acc6  = vfmaq_n_f32(acc6,  vld1q_f32(w_row + 24), zik);
                acc7  = vfmaq_n_f32(acc7,  vld1q_f32(w_row + 28), zik);
                acc8  = vfmaq_n_f32(acc8,  vld1q_f32(w_row + 32), zik);
                acc9  = vfmaq_n_f32(acc9,  vld1q_f32(w_row + 36), zik);
                acc10 = vfmaq_n_f32(acc10, vld1q_f32(w_row + 40), zik);
                acc11 = vfmaq_n_f32(acc11, vld1q_f32(w_row + 44), zik);
                acc12 = vfmaq_n_f32(acc12, vld1q_f32(w_row + 48), zik);
                acc13 = vfmaq_n_f32(acc13, vld1q_f32(w_row + 52), zik);
                acc14 = vfmaq_n_f32(acc14, vld1q_f32(w_row + 56), zik);
                acc15 = vfmaq_n_f32(acc15, vld1q_f32(w_row + 60), zik);
            }
            vst1q_f32(u + base_d +  0, acc0);  vst1q_f32(u + base_d +  4, acc1);
            vst1q_f32(u + base_d +  8, acc2);  vst1q_f32(u + base_d + 12, acc3);
            vst1q_f32(u + base_d + 16, acc4);  vst1q_f32(u + base_d + 20, acc5);
            vst1q_f32(u + base_d + 24, acc6);  vst1q_f32(u + base_d + 28, acc7);
            vst1q_f32(u + base_d + 32, acc8);  vst1q_f32(u + base_d + 36, acc9);
            vst1q_f32(u + base_d + 40, acc10); vst1q_f32(u + base_d + 44, acc11);
            vst1q_f32(u + base_d + 48, acc12); vst1q_f32(u + base_d + 52, acc13);
            vst1q_f32(u + base_d + 56, acc14); vst1q_f32(u + base_d + 60, acc15);
        }

        for (int j = 0; j < 4; ++j) {
            double dot = 0.0;
            const float *uj = u + 32 * j;
            const float *zj = codes + 32 * j;
            for (int d = 0; d < 32; ++d) dot += (double)uj[d] * (double)zj[d];
            normal[i][j] = dot;
        }
        double r_val = 0.0;
        for (int d = 0; d < LUT_KV_D_HEAD; ++d) r_val += (double)u[d] * (double)y[d];
        rhs[i] = r_val;
    }
}

static void encode_group32_3seed_mse_scalar(const float grp[32],
                                            float best_z[32],
                                            float *best_scale_out);
static void scorefit_refit_from_normal(double normal[4][4],
                                       const double rhs[4],
                                       float codes[LUT_KV_D_HEAD],
                                       float scales[4]);

/* 4-token batched `scorefit` normal/rhs accumulation: streams the 64 KiB `score_metric`
 * once per 4 tokens (4x L1d/L2 bandwidth reduction on Cortex-A78AE) while executing the
 * exact same per-element FMA reduction order `k = 0..31` as `scorefit_normal_rhs_neon`
 * so bulk packing and 1-by-1 decode remain bitwise identical.
 */
LUT_KV_TARGET_NEON
static void scorefit_normal_rhs_4tok_neon(const float y4[4][LUT_KV_D_HEAD],
                                          const float codes4[4][LUT_KV_D_HEAD],
                                          const float *restrict score_metric,
                                          double normal4[4][4][4],
                                          double rhs4[4][4]) {
    float u4[4][LUT_KV_D_HEAD] __attribute__((aligned(64)));
    for (int i = 0; i < 4; ++i) {
        const float *z0 = codes4[0] + 32 * i;
        const float *z1 = codes4[1] + 32 * i;
        const float *z2 = codes4[2] + 32 * i;
        const float *z3 = codes4[3] + 32 * i;

        for (int col = 0; col < LUT_KV_D_HEAD; col += 16) {
            float32x4_t a0_0 = vdupq_n_f32(0.0f), a0_1 = vdupq_n_f32(0.0f);
            float32x4_t a0_2 = vdupq_n_f32(0.0f), a0_3 = vdupq_n_f32(0.0f);
            float32x4_t a1_0 = vdupq_n_f32(0.0f), a1_1 = vdupq_n_f32(0.0f);
            float32x4_t a1_2 = vdupq_n_f32(0.0f), a1_3 = vdupq_n_f32(0.0f);
            float32x4_t a2_0 = vdupq_n_f32(0.0f), a2_1 = vdupq_n_f32(0.0f);
            float32x4_t a2_2 = vdupq_n_f32(0.0f), a2_3 = vdupq_n_f32(0.0f);
            float32x4_t a3_0 = vdupq_n_f32(0.0f), a3_1 = vdupq_n_f32(0.0f);
            float32x4_t a3_2 = vdupq_n_f32(0.0f), a3_3 = vdupq_n_f32(0.0f);

            for (int k = 0; k < 32; ++k) {
                const float *w_row = score_metric + (size_t)(32 * i + k) * LUT_KV_D_HEAD + col;
                float32x4_t w0 = vld1q_f32(w_row +  0);
                float32x4_t w1 = vld1q_f32(w_row +  4);
                float32x4_t w2 = vld1q_f32(w_row +  8);
                float32x4_t w3 = vld1q_f32(w_row + 12);

                float c0 = z0[k], c1 = z1[k], c2 = z2[k], c3 = z3[k];
                a0_0 = vfmaq_n_f32(a0_0, w0, c0); a0_1 = vfmaq_n_f32(a0_1, w1, c0);
                a0_2 = vfmaq_n_f32(a0_2, w2, c0); a0_3 = vfmaq_n_f32(a0_3, w3, c0);

                a1_0 = vfmaq_n_f32(a1_0, w0, c1); a1_1 = vfmaq_n_f32(a1_1, w1, c1);
                a1_2 = vfmaq_n_f32(a1_2, w2, c1); a1_3 = vfmaq_n_f32(a1_3, w3, c1);

                a2_0 = vfmaq_n_f32(a2_0, w0, c2); a2_1 = vfmaq_n_f32(a2_1, w1, c2);
                a2_2 = vfmaq_n_f32(a2_2, w2, c2); a2_3 = vfmaq_n_f32(a2_3, w3, c2);

                a3_0 = vfmaq_n_f32(a3_0, w0, c3); a3_1 = vfmaq_n_f32(a3_1, w1, c3);
                a3_2 = vfmaq_n_f32(a3_2, w2, c3); a3_3 = vfmaq_n_f32(a3_3, w3, c3);
            }

            vst1q_f32(u4[0] + col +  0, a0_0); vst1q_f32(u4[0] + col +  4, a0_1);
            vst1q_f32(u4[0] + col +  8, a0_2); vst1q_f32(u4[0] + col + 12, a0_3);
            vst1q_f32(u4[1] + col +  0, a1_0); vst1q_f32(u4[1] + col +  4, a1_1);
            vst1q_f32(u4[1] + col +  8, a1_2); vst1q_f32(u4[1] + col + 12, a1_3);
            vst1q_f32(u4[2] + col +  0, a2_0); vst1q_f32(u4[2] + col +  4, a2_1);
            vst1q_f32(u4[2] + col +  8, a2_2); vst1q_f32(u4[2] + col + 12, a2_3);
            vst1q_f32(u4[3] + col +  0, a3_0); vst1q_f32(u4[3] + col +  4, a3_1);
            vst1q_f32(u4[3] + col +  8, a3_2); vst1q_f32(u4[3] + col + 12, a3_3);
        }

        for (int m = 0; m < 4; ++m) {
            for (int j = 0; j < 4; ++j) {
                double dot = 0.0;
                const float *uj = u4[m] + 32 * j;
                const float *zj = codes4[m] + 32 * j;
                for (int d = 0; d < 32; ++d) dot += (double)uj[d] * (double)zj[d];
                normal4[m][i][j] = dot;
            }
            double r_val = 0.0;
            for (int d = 0; d < LUT_KV_D_HEAD; ++d) r_val += (double)u4[m][d] * (double)y4[m][d];
            rhs4[m][i] = r_val;
        }
    }
}

LUT_KV_TARGET_NEON
static void pack_k_page64_slots_lutattn_neon(const float *restrict k_rows,
                                             int start_tok,
                                             int count,
                                             int zero_dst,
                                             const float *restrict mu_k,
                                             const float *restrict score_metric,
                                             lut_k_page64_t *restrict dst) {
    if (zero_dst) memset(dst, 0, sizeof(*dst));
    if (count <= 0) return;
    float sign[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    lut_kv_hadamard_sign128(sign);

    int idx = 0;
    if (score_metric) {
        for (; idx + 4 <= count; idx += 4) {
            float y4[4][LUT_KV_D_HEAD] __attribute__((aligned(64)));
            float codes4[4][LUT_KV_D_HEAD] __attribute__((aligned(64)));
            float scales4[4][4];
            for (int m = 0; m < 4; ++m) {
                const float *row = k_rows + (size_t)(idx + m) * LUT_KV_D_HEAD;
                if (mu_k) {
                    for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
                        float32x4_t x = vsubq_f32(vld1q_f32(row + i), vld1q_f32(mu_k + i));
                        vst1q_f32(y4[m] + i, vmulq_f32(x, vld1q_f32(sign + i)));
                    }
                } else {
                    for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
                        vst1q_f32(y4[m] + i, vmulq_f32(vld1q_f32(row + i), vld1q_f32(sign + i)));
                    }
                }
                fwht128_neon(y4[m]);
                for (int b = 0; b < 4; ++b) {
                    encode_group32_3seed_mse_scalar(y4[m] + 32 * b, codes4[m] + 32 * b, &scales4[m][b]);
                }
            }
            double normal4[4][4][4];
            double rhs4[4][4];
            scorefit_normal_rhs_4tok_neon(y4, codes4, score_metric, normal4, rhs4);
            for (int m = 0; m < 4; ++m) {
                scorefit_refit_from_normal(normal4[m], rhs4[m], codes4[m], scales4[m]);
                write_k_token_to_page(codes4[m], scales4[m], start_tok + idx + m, dst);
            }
        }
    }

    for (; idx < count; ++idx) {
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

        float codes[LUT_KV_D_HEAD];
        float scales[4];
        for (int b = 0; b < 4; ++b) {
            encode_group32_3seed_mse_scalar(y + 32 * b, codes + 32 * b, &scales[b]);
        }

        if (score_metric) {
            double normal[4][4];
            double rhs[4];
            scorefit_normal_rhs_neon(y, codes, score_metric, normal, rhs);
            scorefit_refit_from_normal(normal, rhs, codes, scales);
        }

        write_k_token_to_page(codes, scales, t, dst);
    }
}

/* Magnitudes up to two form a uniform half-step grid. The three remaining
 * cutoffs alternate exclusive/inclusive/exclusive to implement even ties. */
LUT_KV_TARGET_NEON
static inline uint32x4_t encode_four_values_neon(float32x4_t values, float inv_scale) {
    float32x4_t mag = vmulq_n_f32(vabsq_f32(values), inv_scale);
    float32x4_t small = vminq_f32(mag, vdupq_n_f32(2.0f));
    uint32x4_t codes = vcvtnq_u32_f32(vaddq_f32(small, small));
    codes = vsubq_u32(codes, vcgtq_f32(mag, vdupq_n_f32(2.5f)));
    codes = vsubq_u32(codes, vcgeq_f32(mag, vdupq_n_f32(3.5f)));
    codes = vsubq_u32(codes, vcgtq_f32(mag, vdupq_n_f32(5.0f)));
    uint32x4_t sign = vshlq_n_u32(vshrq_n_u32(vreinterpretq_u32_f32(values), 31), 3);
    return vorrq_u32(codes, sign);
}

LUT_KV_TARGET_NEON
static inline uint8x16_t encode_16_values_neon(const float *values, float inv_scale) {
    uint16x8_t lo = vcombine_u16(vmovn_u32(encode_four_values_neon(vld1q_f32(values), inv_scale)),
                                 vmovn_u32(encode_four_values_neon(vld1q_f32(values + 4), inv_scale)));
    uint16x8_t hi = vcombine_u16(vmovn_u32(encode_four_values_neon(vld1q_f32(values + 8), inv_scale)),
                                 vmovn_u32(encode_four_values_neon(vld1q_f32(values + 12), inv_scale)));
    return vcombine_u8(vmovn_u16(lo), vmovn_u16(hi));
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
                if (peak == 0) {
                    memset(codes[t] + 32*b, 0, 32);
                    continue;
                }
                /* The scalar packer can reject its only candidate if the
                 * reconstruction error overflows or the input is nonfinite. */
                if (!(peak < 1e18f)) {
                    pack_v_page64_scalar(v_rows, count, 0, dst);
                    return;
                }
                int eb = (int)fminf(126.0f, fmaxf(-126.0f, ceilf(log2f(peak / 6.0f))));
                dst->exp[sub][b][t] = (uint8_t)(127 + eb);
                float inv = ldexpf(1.0f, -eb);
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
        int eb = (int)fminf(126.0f, fmaxf(-126.0f, ceilf(log2f(peak / 6.0f))));
        exp_out[b] = (uint8_t)(127 + eb);
        float inv = ldexpf(1.0f, -eb);
        vst1q_u8(codes_out + 32 * b, encode_16_values_neon(group, inv));
        vst1q_u8(codes_out + 32 * b + 16, encode_16_values_neon(group + 16, inv));
    }
    return 1;
}
