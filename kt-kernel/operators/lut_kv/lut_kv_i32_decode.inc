/* All-integer Online-Softmax denominator + exponent-bucketed PV microkernel
 * for repacked NF2-IP caches (`cache->qk_i32 == 1`, `G = 32`, `D_HEAD = 128`).
 *
 * Keeps the existing fixed-point QK `int16 idx28` scores, online running max,
 * 128-entry `g_exp2_mxfp4_lut`, and unrotated MXFP4 V pages unchanged:
 *   1. Each 32-token PV block has absolute binary scale `2^(key / 28)` with
 *      `key = rmax_idx28 + 28 * (e_tb - 2)`.
 *   2. Blocks sharing the same `key` accumulate directly in `int32_t` inside
 *      an 8-way direct-mapped bin table (`slot = e_tb & 7`) per 32-dim panel,
 *      with zero rescaling when `rmax_idx28` updates.
 *   3. On bin collision or shard completion, bins merge into a 22-fractional-bit
 *      `int64_t` panel accumulator via power-of-two shifts and a 28-entry Q30
 *      fractional-exponent table (`phase_q30`), while the Softmax denominator
 *      accumulates in Q36 `int64_t` using the same decomposition.
 *   4. Floating-point arithmetic is deferred until shard export or final
 *      cross-shard normalization (`lut_kv_i32_finalize`).
 *
 * Per-token product magnitude is bounded by `12 * 12 = 144`, so a single bin
 * safely accumulates up to `I32_MAX_PAGES` 64-token pages without `int32_t`
 * overflow (~14.9M tokens per shard).
 */

enum {
    LUT_KV_I32_PV_BINS   = 32,
    LUT_KV_I32_MAX_PAGES = INT32_MAX / (LUT_KV_PAGE_TOKENS * 144)
};

typedef struct {
    int32_t  dot[LUT_KV_I32_PV_BINS][32] __attribute__((aligned(64)));
    int      key[LUT_KV_I32_PV_BINS];
    int64_t  combined[32];
    int      exponent;
    uint32_t active_mask;
} lut_i32_panel_t;

typedef struct {
    int             peak;
    int             exponent;
    uint32_t        phase;
    int64_t         den;
    lut_i32_panel_t panel[4];
} lut_i32_row_t;

/* `round(2^(r / 28) * 2^30)` for `r = 0..27`. */
static const uint32_t k_lut_i32_phase_q30[28] = {
    1073741824u, 1100654317u, 1128241350u, 1156519830u,
    1185507088u, 1215220889u, 1245679443u, 1276901417u,
    1308905945u, 1341712641u, 1375341611u, 1409813464u,
    1445149328u, 1481370857u, 1518500250u, 1556560262u,
    1595574218u, 1635566029u, 1676560203u, 1718581863u,
    1761656763u, 1805811301u, 1851072539u, 1897468213u,
    1945026759u, 1993777322u, 2043749779u, 2094974757u
};

static inline int64_t i32_rshift64(int64_t x, int n) {
    if (n <= 0) return x;
    if (n >= 63) return 0;
    return (x + (INT64_C(1) << (n - 1))) >> n;
}

static inline double i32_fast_pow2i_f64(int e) {
    if (__builtin_expect(e >= -1022 && e <= 1023, 1)) {
        uint64_t bits = (uint64_t)(e + 1023) << 52;
        double d;
        memcpy(&d, &bits, sizeof(d));
        return d;
    }
    return ldexp(1.0, e);
}

#if defined(__cplusplus)
#define LUT_KV_I32_TLS thread_local
#else
#define LUT_KV_I32_TLS _Thread_local
#endif

static inline void i32_row_init(lut_i32_row_t *s) {
    s->peak     = INT16_MIN;
    s->exponent = INT_MIN;
    s->phase    = 0u;
    s->den      = 0;
    for (int b = 0; b < 4; ++b) {
        lut_i32_panel_t *p = &s->panel[b];
        for (int i = 0; i < LUT_KV_I32_PV_BINS; ++i) p->key[i] = INT_MIN;
        p->exponent    = INT_MIN;
        p->active_mask = 0u;
    }
}

__attribute__((noinline))
static void i32_merge_bin(lut_i32_panel_t *panel, int slot) {
    int any_nz = 0;
    for (int j = 0; j < 32; ++j) any_nz |= (panel->dot[slot][j] != 0);
    if (!any_nz) return;

    int key = panel->key[slot];
    int exp = floor_div28_i32(key);
    int64_t phase = (int64_t)k_lut_i32_phase_q30[key - 28 * exp];
    if (panel->exponent == INT_MIN) {
        panel->exponent = exp;
        for (int j = 0; j < 32; ++j) {
            panel->combined[j] = i32_rshift64((int64_t)panel->dot[slot][j] * phase, 8);
        }
        return;
    }
    if (panel->exponent < exp) {
        int shift = exp - panel->exponent;
        for (int j = 0; j < 32; ++j) {
            panel->combined[j] = i32_rshift64(panel->combined[j], shift);
        }
        panel->exponent = exp;
    }
    /* Q22 fixed-point mantissa + 1 shared binary exponent per 32 channels. */
    const int shift = 8 + panel->exponent - exp;
    for (int j = 0; j < 32; ++j) {
        panel->combined[j] += i32_rshift64((int64_t)panel->dot[slot][j] * phase, shift);
    }
}

static inline int32_t *i32_get_bin(lut_i32_row_t *s, int b, int e_tb) {
    lut_i32_panel_t *panel = &s->panel[b];
    int slot = (int)((unsigned)e_tb & (LUT_KV_I32_PV_BINS - 1));
    int key  = s->peak + 28 * (e_tb - 2);
    if (__builtin_expect(panel->key[slot] != key, 0)) {
        if (panel->key[slot] != INT_MIN) i32_merge_bin(panel, slot);
        panel->key[slot]    = key;
        panel->active_mask |= (1u << slot);
        memset(panel->dot[slot], 0, sizeof(panel->dot[slot]));
    }
    return panel->dot[slot];
}

static inline int i32_update_row(lut_i32_row_t *s, int peak) {
    if (__builtin_expect(peak > s->peak, 0)) {
        int e = floor_div28_i32(peak);
        if (s->peak != INT16_MIN && e > s->exponent) {
            s->den = i32_rshift64(s->den, e - s->exponent);
        }
        s->exponent = e;
        s->phase    = k_lut_i32_phase_q30[peak - 28 * e];
        s->peak     = peak;
    }
    return floor_exp_idx28(peak - s->peak);
}

static inline void i32_add_mass(lut_i32_row_t *s, int sum, int e_p) {
    /* Absolute denominator = `den * 2^(exponent - 36)`. Note `e_p <= -2`. */
    s->den += i32_rshift64((int64_t)sum * (int64_t)s->phase * 64, 1 - e_p);
}

static void i32_flush_row_bins(lut_i32_row_t *s) {
    for (int b = 0; b < 4; ++b) {
        lut_i32_panel_t *p = &s->panel[b];
        uint32_t m = p->active_mask;
        while (m) {
            int i = __builtin_ctz(m);
            m &= (m - 1u);
            i32_merge_bin(p, i);
            p->key[i] = INT_MIN;
        }
        p->active_mask = 0u;
    }
}

static void i32_export(lut_i32_row_t *s, lut_kv_i32_partial_t *part, int pages) {
    i32_flush_row_bins(s);
    part->pages       = pages;
    part->denominator = s->den;
    part->den_exp     = s->exponent - 36;
    for (int b = 0; b < 4; ++b) {
        const lut_i32_panel_t *p = &s->panel[b];
        if (p->exponent == INT_MIN) {
            part->acc_exp[b] = INT_MIN;
            memset(part->acc + 32 * b, 0, sizeof(p->combined));
        } else {
            part->acc_exp[b] = p->exponent - 22;
            memcpy(part->acc + 32 * b, p->combined, sizeof(p->combined));
        }
    }
}

static void i32_merge_into_fp_partial(lut_i32_row_t *s, lut_kv_partial_t *dst) {
    if (s->peak == INT16_MIN || s->den <= 0) return;

    const double inv_phase = 1.0 / (double)s->phase;
    lut_kv_partial_t cur;
    cur.row_max     = (float)s->peak * (1.0f / 28.0f);
    cur.denominator = (float)((double)s->den * (inv_phase * (1.0 / 64.0)));
    for (int b = 0; b < 4; ++b) {
        lut_i32_panel_t *p = &s->panel[b];
        float *out_b = cur.acc + 32 * b;
        if (p->exponent == INT_MIN) {
            memset(out_b, 0, 32 * sizeof(float));
            uint32_t m = p->active_mask;
            while (m) {
                int i = __builtin_ctz(m);
                m &= (m - 1u);
                int key = p->key[i];
                int exp = floor_div28_i32(key);
                double ph = (double)k_lut_i32_phase_q30[key - 28 * exp];
                float gain = (float)(ph * inv_phase * i32_fast_pow2i_f64(exp - s->exponent));
                const int32_t *dot = p->dot[i];
                for (int j = 0; j < 32; ++j) {
                    out_b[j] += (float)dot[j] * gain;
                }
                p->key[i] = INT_MIN;
            }
            p->active_mask = 0u;
        } else {
            uint32_t m = p->active_mask;
            while (m) {
                int i = __builtin_ctz(m);
                m &= (m - 1u);
                i32_merge_bin(p, i);
                p->key[i] = INT_MIN;
            }
            p->active_mask = 0u;
            double gain = inv_phase * i32_fast_pow2i_f64(p->exponent - s->exponent + 8);
            for (int j = 0; j < 32; ++j) {
                out_b[j] = (float)((double)p->combined[j] * gain);
            }
        }
    }

    if (dst->denominator <= 0.0f || !(dst->row_max > -INFINITY)) {
        if (dst->row_max > cur.row_max) {
            float wc = exp2f(cur.row_max - dst->row_max);
            dst->denominator = cur.denominator * wc;
            for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
                dst->acc[j] = cur.acc[j] * wc;
            }
        } else {
            *dst = cur;
        }
        return;
    }

    float m  = (dst->row_max >= cur.row_max) ? dst->row_max : cur.row_max;
    float wd = (dst->row_max == m) ? 1.0f : exp2f(dst->row_max - m);
    float wc = (cur.row_max  == m) ? 1.0f : exp2f(cur.row_max  - m);
    dst->row_max     = m;
    dst->denominator = dst->denominator * wd + cur.denominator * wc;
    for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
        dst->acc[j] = dst->acc[j] * wd + cur.acc[j] * wc;
    }
}

int lut_kv_i32_finalize(const lut_kv_i32_partial_t * LUT_KV_RESTRICT parts,
                        int n_parts,
                        float out[LUT_KV_D_HEAD]) {
    if (!parts || !out || n_parts < 1) return -1;
    int pages = 0;
    int den_exp = INT_MIN;
    int exps[4] = { INT_MIN, INT_MIN, INT_MIN, INT_MIN };
    for (int i = 0; i < n_parts; ++i) {
        const lut_kv_i32_partial_t *p = &parts[i];
        if (p->pages < 1 || p->pages > LUT_KV_I32_MAX_PAGES - pages || p->denominator <= 0) {
            return -1;
        }
        pages += p->pages;
        if (p->den_exp > den_exp) den_exp = p->den_exp;
        for (int b = 0; b < 4; ++b) {
            if (p->acc_exp[b] > exps[b]) exps[b] = p->acc_exp[b];
        }
    }
    int64_t den = 0;
    for (int i = 0; i < n_parts; ++i) {
        den += i32_rshift64(parts[i].denominator, den_exp - parts[i].den_exp);
    }
    if (den <= 0) return -1;
    const float inv = 1.0f / (float)den;
    for (int b = 0; b < 4; ++b) {
        if (exps[b] == INT_MIN) {
            memset(out + 32 * b, 0, 32 * sizeof(float));
            continue;
        }
        int64_t a[32] = {0};
        for (int i = 0; i < n_parts; ++i) {
            const lut_kv_i32_partial_t *p = &parts[i];
            if (p->acc_exp[b] == INT_MIN) continue;
            int shift = exps[b] - p->acc_exp[b];
            for (int j = 0; j < 32; ++j) {
                a[j] += i32_rshift64(p->acc[32 * b + j], shift);
            }
        }
        int exp_diff = exps[b] - den_exp;
        for (int j = 0; j < 32; ++j) {
            out[32 * b + j] = ldexpf((float)a[j] * inv, exp_diff);
        }
    }
    return 0;
}

/* Portable C11 scalar integer reference matching NEON / AVX-512 bit-for-bit
 * on full pages, and supporting `< 64`-token partial quantized pages or
 * non-multiple-of-4 query counts. */
static void i32_eval_page_scalar_nq(const lut_k_page64_t * LUT_KV_RESTRICT kp,
                                    const lut_v_page64_t * LUT_KV_RESTRICT vp,
                                    const prepared_q_t * LUT_KV_RESTRICT pq,
                                    int nq,
                                    int page_cnt,
                                    lut_i32_row_t * LUT_KV_RESTRICT state) {
    const int v_sme2 = (pq[0].v_sme2_layout != 0);
    if (page_cnt <= 0) return;
    int cnt_arr[2] = {
        page_cnt < 32 ? page_cnt : 32,
        page_cnt > 32 ? (page_cnt - 32) : 0
    };
    int n_subs = (cnt_arr[1] > 0) ? 2 : 1;

    int16_t scores[4][64];
    for (int q = 0; q < nq; ++q) {
        score_k_page_nf2_scalar(&pq[q], kp, page_cnt, scores[q]);
    }

    for (int sub = 0; sub < n_subs; ++sub) {
        int valid_cnt = cnt_arr[sub];
        int16_t u[4][32];
        for (int q = 0; q < nq; ++q) {
            const int16_t *sc = scores[q] + sub * 32;
            int16_t peak = INT16_MIN;
            for (int t = 0; t < valid_cnt; ++t) {
                if (sc[t] > peak) peak = sc[t];
            }
            int ep = i32_update_row(&state[q], peak);
            int16_t bias_p = (int16_t)(28 * ep - 58);
            int sum_p2 = 0;
            for (int t = 0; t < valid_cnt; ++t) {
                u[q][t] = sat_i32_to_i16((int32_t)sc[t] - (int32_t)state[q].peak);
                sum_p2 += (int)lookup_exp2_mxfp4_idx28_scalar(u[q][t], bias_p);
            }
            i32_add_mass(&state[q], sum_p2, ep);
        }

        for (int b = 0; b < 4; ++b) {
            int any_nz = 0;
            for (int t = 0; t < valid_cnt; ++t) {
                if (vp->exp[sub][b][t] != 0u) { any_nz = 1; break; }
            }
            if (!any_nz) continue;

            for (int q = 0; q < nq; ++q) {
                int16_t u_tilde[32];
                int16_t p_tilde = INT16_MIN;
                for (int t = 0; t < valid_cnt; ++t) {
                    uint8_t ue_v = vp->exp[sub][b][t];
                    if (ue_v == 0u) {
                        u_tilde[t] = INT16_MIN;
                    } else {
                        int32_t ev28 = 28 * ((int32_t)ue_v - 127);
                        int16_t val  = sat_active_idx28_i16((int32_t)u[q][t] + ev28);
                        u_tilde[t]   = val;
                        if (val > p_tilde) p_tilde = val;
                    }
                }
                int et = floor_exp_idx28((int32_t)p_tilde);
                int16_t bias_tb = (int16_t)(28 * et - 58);
                uint8_t pv_u8[32];
                for (int t = 0; t < valid_cnt; ++t) {
                    pv_u8[t] = (u_tilde[t] == INT16_MIN)
                                   ? 0u
                                   : lookup_exp2_mxfp4_idx28_scalar(u_tilde[t], bias_tb);
                }
                for (int t = valid_cnt; t < 32; ++t) pv_u8[t] = 0u;

                int32_t *dst = i32_get_bin(&state[q], b, et);
                for (int half = 0; half < 2; ++half) {
                    int dp = 2 * b + half;
                    for (int c = 0; c < 16; ++c) {
                        int32_t acc_i32 = 0;
                        for (int g4 = 0; g4 < 4; ++g4) {
                            const uint8_t *qvec = vp->qs[sub][dp][g4];
                            if (!v_sme2) {
                                for (int k4 = 0; k4 < 4; ++k4) {
                                    uint8_t byte  = qvec[4 * c + k4];
                                    int8_t  tv_lo = k_lut_s8_twice[byte & 0x0Fu];
                                    int8_t  tv_hi = k_lut_s8_twice[(byte >> 4) & 0x0Fu];
                                    acc_i32 += (int32_t)pv_u8[4 * g4 + k4] * (int32_t)tv_lo;
                                    acc_i32 += (int32_t)pv_u8[16 + 4 * g4 + k4] * (int32_t)tv_hi;
                                }
                            } else {
                                uint8_t b_lo01 = qvec[2 * c + 0];
                                uint8_t b_lo23 = qvec[2 * c + 1];
                                uint8_t b_hi01 = qvec[32 + 2 * c + 0];
                                uint8_t b_hi23 = qvec[32 + 2 * c + 1];
                                acc_i32 += (int32_t)pv_u8[4 * g4 + 0]      * (int32_t)k_lut_s8_twice[b_lo01 & 0x0Fu];
                                acc_i32 += (int32_t)pv_u8[4 * g4 + 1]      * (int32_t)k_lut_s8_twice[(b_lo01 >> 4) & 0x0Fu];
                                acc_i32 += (int32_t)pv_u8[4 * g4 + 2]      * (int32_t)k_lut_s8_twice[b_lo23 & 0x0Fu];
                                acc_i32 += (int32_t)pv_u8[4 * g4 + 3]      * (int32_t)k_lut_s8_twice[(b_lo23 >> 4) & 0x0Fu];
                                acc_i32 += (int32_t)pv_u8[16 + 4 * g4 + 0] * (int32_t)k_lut_s8_twice[b_hi01 & 0x0Fu];
                                acc_i32 += (int32_t)pv_u8[16 + 4 * g4 + 1] * (int32_t)k_lut_s8_twice[(b_hi01 >> 4) & 0x0Fu];
                                acc_i32 += (int32_t)pv_u8[16 + 4 * g4 + 2] * (int32_t)k_lut_s8_twice[b_hi23 & 0x0Fu];
                                acc_i32 += (int32_t)pv_u8[16 + 4 * g4 + 3] * (int32_t)k_lut_s8_twice[(b_hi23 >> 4) & 0x0Fu];
                            }
                        }
                        dst[half * 16 + c] += acc_i32;
                    }
                }
            }
        }
    }
}

static void i32_scalar_pages_nq(const lut_k_page64_t * LUT_KV_RESTRICT k_pool,
                                const lut_v_page64_t * LUT_KV_RESTRICT v_pool,
                                const int32_t * LUT_KV_RESTRICT table,
                                const prepared_q_t * LUT_KV_RESTRICT pq,
                                int nq,
                                int start,
                                int end,
                                lut_i32_row_t * LUT_KV_RESTRICT state) {
    for (int p = start; p < end; ++p) {
        int phys = table ? (int)table[p] : p;
        i32_eval_page_scalar_nq(&k_pool[phys], &v_pool[phys], pq, nq,
                                LUT_KV_PAGE_TOKENS, state);
    }
}

#if LUT_KV_NEON_BUILD
LUT_KV_TARGET_NEON __attribute__((noinline))
static void i32_merge_bin_neon(lut_i32_panel_t *panel, int slot) {
    const int32_t *dot = panel->dot[slot];
    uint32x4_t o0 = vorrq_u32(vld1q_u32((const uint32_t *)(dot +  0)),
                              vld1q_u32((const uint32_t *)(dot +  4)));
    uint32x4_t o1 = vorrq_u32(vld1q_u32((const uint32_t *)(dot +  8)),
                              vld1q_u32((const uint32_t *)(dot + 12)));
    uint32x4_t o2 = vorrq_u32(vld1q_u32((const uint32_t *)(dot + 16)),
                              vld1q_u32((const uint32_t *)(dot + 20)));
    uint32x4_t o3 = vorrq_u32(vld1q_u32((const uint32_t *)(dot + 24)),
                              vld1q_u32((const uint32_t *)(dot + 28)));
    if (!vmaxvq_u32(vorrq_u32(vorrq_u32(o0, o1), vorrq_u32(o2, o3)))) return;

    const int key = panel->key[slot];
    const int exp = floor_div28_i32(key);
    const int32_t phase32 = (int32_t)k_lut_i32_phase_q30[key - 28 * exp];

    if (panel->exponent == INT_MIN) {
        panel->exponent = exp;
        for (int j = 0; j < 32; j += 4) {
            int32x4_t d = vld1q_s32(dot + j);
            int64x2_t p_lo = vmull_n_s32(vget_low_s32(d), phase32);
            int64x2_t p_hi = vmull_high_n_s32(d, phase32);
            vst1q_s64(panel->combined + j + 0, vrshrq_n_s64(p_lo, 8));
            vst1q_s64(panel->combined + j + 2, vrshrq_n_s64(p_hi, 8));
        }
        return;
    }
    if (panel->exponent < exp) {
        int rshift = exp - panel->exponent;
        panel->exponent = exp;
        if (rshift >= 63) {
            memset(panel->combined, 0, sizeof(panel->combined));
        } else {
            int64x2_t vneg = vdupq_n_s64(-(int64_t)rshift);
            for (int j = 0; j < 32; j += 4) {
                vst1q_s64(panel->combined + j + 0, vrshlq_s64(vld1q_s64(panel->combined + j + 0), vneg));
                vst1q_s64(panel->combined + j + 2, vrshlq_s64(vld1q_s64(panel->combined + j + 2), vneg));
            }
        }
    }
    const int shift = 8 + panel->exponent - exp;
    if (shift >= 63) return;
    const int64x2_t vneg = vdupq_n_s64(-(int64_t)shift);
    for (int j = 0; j < 32; j += 4) {
        int32x4_t d = vld1q_s32(dot + j);
        int64x2_t p_lo = vmull_n_s32(vget_low_s32(d), phase32);
        int64x2_t p_hi = vmull_high_n_s32(d, phase32);
        vst1q_s64(panel->combined + j + 0, vaddq_s64(vld1q_s64(panel->combined + j + 0), vrshlq_s64(p_lo, vneg)));
        vst1q_s64(panel->combined + j + 2, vaddq_s64(vld1q_s64(panel->combined + j + 2), vrshlq_s64(p_hi, vneg)));
    }
}

static inline LUT_KV_TARGET_NEON int32_t *i32_get_bin_neon(lut_i32_row_t *s, int b, int e_tb) {
    lut_i32_panel_t *panel = &s->panel[b];
    int slot = (int)((unsigned)e_tb & (LUT_KV_I32_PV_BINS - 1));
    int key  = s->peak + 28 * (e_tb - 2);
    if (__builtin_expect(panel->key[slot] != key, 0)) {
        if (panel->key[slot] != INT_MIN) i32_merge_bin_neon(panel, slot);
        panel->key[slot]    = key;
        panel->active_mask |= (1u << slot);
        const int32x4_t vz = vdupq_n_s32(0);
        for (int c = 0; c < 32; c += 4) vst1q_s32(panel->dot[slot] + c, vz);
    }
    return panel->dot[slot];
}

LUT_KV_TARGET_NEON __attribute__((noinline))
static void i32_neon_dot(const uint8_t qs[4][64], int8x16_t table,
                         int8x16_t w[4][2], int32_t *dst[4], int offset) {
    for (int j = 0; j < 16; j += 4) {
        int32x4_t a[4];
        for (int q = 0; q < 4; ++q) a[q] = vld1q_s32(dst[q] + offset + j);
        #pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            uint8x16_t data = vld1q_u8(qs[k] + 4 * j);
            int8x16_t lo = vqtbl1q_s8(table, vandq_u8(data, vdupq_n_u8(15)));
            int8x16_t hi = vqtbl1q_s8(table, vshrq_n_u8(data, 4));
            for (int q = 0; q < 4; ++q) {
                int8x16_t wl = w[q][0], wh = w[q][1];
                switch (k) {
#define I32_DOT(i) case i: a[q] = vdotq_laneq_s32(a[q], lo, wl, i); a[q] = vdotq_laneq_s32(a[q], hi, wh, i); break
                    I32_DOT(0); I32_DOT(1); I32_DOT(2); I32_DOT(3);
#undef I32_DOT
                }
            }
        }
        for (int q = 0; q < 4; ++q) vst1q_s32(dst[q] + offset + j, a[q]);
    }
}

LUT_KV_TARGET_NEON __attribute__((noinline))
static void i32_neon_dot_v_sme2(const uint8_t qs[4][64], int8x16_t table,
                                int8x16_t w[4][2], int32_t *dst[4], int offset) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    for (int j = 0; j < 16; j += 8) {
        int32x4_t a0[4], a1[4];
        for (int q = 0; q < 4; ++q) {
            a0[q] = vld1q_s32(dst[q] + offset + j);
            a1[q] = vld1q_s32(dst[q] + offset + j + 4);
        }
        #pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            uint8x16_t bl = vld1q_u8(qs[k] + 2 * j);
            uint8x16_t bh = vld1q_u8(qs[k] + 32 + 2 * j);
            int8x16_t el = vqtbl1q_s8(table, vandq_u8(bl, m15));
            int8x16_t ol = vqtbl1q_s8(table, vshrq_n_u8(bl, 4));
            int8x16_t lo0 = vzip1q_s8(el, ol);
            int8x16_t lo1 = vzip2q_s8(el, ol);
            int8x16_t eh = vqtbl1q_s8(table, vandq_u8(bh, m15));
            int8x16_t oh = vqtbl1q_s8(table, vshrq_n_u8(bh, 4));
            int8x16_t hi0 = vzip1q_s8(eh, oh);
            int8x16_t hi1 = vzip2q_s8(eh, oh);
            for (int q = 0; q < 4; ++q) {
                int8x16_t wl = w[q][0], wh = w[q][1];
                switch (k) {
#define I32_DOT8(i) case i: \
                    a0[q] = vdotq_laneq_s32(a0[q], lo0, wl, i); \
                    a1[q] = vdotq_laneq_s32(a1[q], lo1, wl, i); \
                    a0[q] = vdotq_laneq_s32(a0[q], hi0, wh, i); \
                    a1[q] = vdotq_laneq_s32(a1[q], hi1, wh, i); \
                    break
                    I32_DOT8(0); I32_DOT8(1); I32_DOT8(2); I32_DOT8(3);
#undef I32_DOT8
                }
            }
        }
        for (int q = 0; q < 4; ++q) {
            vst1q_s32(dst[q] + offset + j,     a0[q]);
            vst1q_s32(dst[q] + offset + j + 4, a1[q]);
        }
    }
}

static inline LUT_KV_TARGET_NEON __attribute__((always_inline))
void i32_neon_pages_core(const lut_k_page64_t *k_pool,
                                     const lut_v_page64_t *v_pool,
                                     const int32_t *table,
                                     const prepared_q_t *pq,
                                     int start,
                                     int end,
                                     lut_i32_row_t *state,
                                     int use_table) {
    const neon_exp_table_t lut = {
        vld1q_u8_x4(g_exp2_mxfp4_lut),
        vld1q_u8_x4(g_exp2_mxfp4_lut + 64)
    };
    const int8x16_t v_table = vld1q_s8(k_lut_s8_twice);
    const uint8x16_t all = vdupq_n_u8(255);
    const int v_sme2 = (pq[0].v_sme2_layout != 0);
    for (int p = start; p < end; ++p) {
        if (p + 2 < end) {
            int pf = use_table ? (int)table[p + 2] : (p + 2);
            prefetch_k_page_neon(&k_pool[pf]);
        }
        int phys = use_table ? (int)table[p] : p;
        const lut_v_page64_t *v = &v_pool[phys];
        int16_t scores[4][64] __attribute__((aligned(64))), peaks[4][2];
        neon_score_page_4q_peaks_idx28_i32(pq, &k_pool[phys], scores, peaks);
        for (int sub = 0; sub < 2; ++sub) {
            int16x8_t u[4][4];
            for (int q = 0; q < 4; ++q) {
                int ep = i32_update_row(&state[q], peaks[q][sub]);
                int16x8_t r = vdupq_n_s16((int16_t)state[q].peak);
                for (int k = 0; k < 4; ++k) {
                    u[q][k] = vqsubq_s16(vld1q_s16(scores[q] + 32 * sub + 8 * k), r);
                }
                uint8x16_t lo = neon_weights16_idx28(&lut, u[q][0], u[q][1], (int16_t)(28 * ep - 58), all);
                uint8x16_t hi = neon_weights16_idx28(&lut, u[q][2], u[q][3], (int16_t)(28 * ep - 58), all);
                i32_add_mass(&state[q], (int)vaddlvq_u8(vaddq_u8(lo, hi)), ep);
            }
            for (int b = 0; b < 4; ++b) {
                int16x8_t ev[4];
                uint16x8_t nz[4];
                for (int k = 0; k < 4; ++k) {
                    uint16x8_t raw = vmovl_u8(vld1_u8(v->exp[sub][b] + 8 * k));
                    ev[k] = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(raw), vdupq_n_s16(127)), 28);
                    nz[k] = vcgtq_u16(raw, vdupq_n_u16(0));
                }
                if (!vmaxvq_u16(vorrq_u16(vorrq_u16(nz[0], nz[1]), vorrq_u16(nz[2], nz[3])))) continue;
                int8x16_t w[4][2];
                int32_t *dst[4];
                for (int q = 0; q < 4; ++q) {
                    int16x8_t a[4];
                    for (int k = 0; k < 4; ++k) {
                        a[k] = vbslq_s16(nz[k],
                                         vmaxq_s16(vqaddq_s16(u[q][k], ev[k]), vdupq_n_s16(-32767)),
                                         vdupq_n_s16(INT16_MIN));
                    }
                    int pt = vmaxvq_s16(vmaxq_s16(vmaxq_s16(a[0], a[1]), vmaxq_s16(a[2], a[3])));
                    int et = floor_exp_idx28(pt);
                    w[q][0] = vreinterpretq_s8_u8(neon_weights16_idx28(&lut, a[0], a[1], (int16_t)(28 * et - 58), all));
                    w[q][1] = vreinterpretq_s8_u8(neon_weights16_idx28(&lut, a[2], a[3], (int16_t)(28 * et - 58), all));
                    dst[q]  = i32_get_bin_neon(&state[q], b, et);
                }
                if (__builtin_expect(v_sme2, 1)) {
                    i32_neon_dot_v_sme2(v->qs[sub][2 * b],     v_table, w, dst, 0);
                    i32_neon_dot_v_sme2(v->qs[sub][2 * b + 1], v_table, w, dst, 16);
                } else {
                    i32_neon_dot(v->qs[sub][2 * b],     v_table, w, dst, 0);
                    i32_neon_dot(v->qs[sub][2 * b + 1], v_table, w, dst, 16);
                }
            }
        }
    }
}

LUT_KV_TARGET_NEON __attribute__((noinline))
static void i32_neon_pages_contig(const lut_k_page64_t *k_pool, const lut_v_page64_t *v_pool,
                                  const prepared_q_t *pq, int start, int end, lut_i32_row_t *state) {
    i32_neon_pages_core(k_pool, v_pool, NULL, pq, start, end, state, 0);
}

LUT_KV_TARGET_NEON __attribute__((noinline))
static void i32_neon_pages_paged(const lut_k_page64_t *k_pool, const lut_v_page64_t *v_pool,
                                 const int32_t *table, const prepared_q_t *pq,
                                 int start, int end, lut_i32_row_t *state) {
    i32_neon_pages_core(k_pool, v_pool, table, pq, start, end, state, 1);
}

LUT_KV_TARGET_NEON __attribute__((noinline))
static void i32_neon_dot_nb(const uint8_t qs[4][64], int8x16_t table,
                            const int8x16_t *w_lo, const int8x16_t *w_hi,
                            int32_t * const *dst, int nb, int offset) {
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
            int32x4_t a0 = vld1q_s32(dst[qi] + offset + c);
            int32x4_t a1 = vld1q_s32(dst[qi + 1] + offset + c);
            int8x16_t wlo0 = w_lo[qi],     whi0 = w_hi[qi];
            int8x16_t wlo1 = w_lo[qi + 1], whi1 = w_hi[qi + 1];
            a0 = vdotq_laneq_s32(a0, lo0, wlo0, 0); a1 = vdotq_laneq_s32(a1, lo0, wlo1, 0);
            a0 = vdotq_laneq_s32(a0, hi0, whi0, 0); a1 = vdotq_laneq_s32(a1, hi0, whi1, 0);
            a0 = vdotq_laneq_s32(a0, lo1, wlo0, 1); a1 = vdotq_laneq_s32(a1, lo1, wlo1, 1);
            a0 = vdotq_laneq_s32(a0, hi1, whi0, 1); a1 = vdotq_laneq_s32(a1, hi1, whi1, 1);
            a0 = vdotq_laneq_s32(a0, lo2, wlo0, 2); a1 = vdotq_laneq_s32(a1, lo2, wlo1, 2);
            a0 = vdotq_laneq_s32(a0, hi2, whi0, 2); a1 = vdotq_laneq_s32(a1, hi2, whi1, 2);
            a0 = vdotq_laneq_s32(a0, lo3, wlo0, 3); a1 = vdotq_laneq_s32(a1, lo3, wlo1, 3);
            a0 = vdotq_laneq_s32(a0, hi3, whi0, 3); a1 = vdotq_laneq_s32(a1, hi3, whi1, 3);
            vst1q_s32(dst[qi] + offset + c, a0);
            vst1q_s32(dst[qi + 1] + offset + c, a1);
        }
        if (qi < nb) {
            int32x4_t a0 = vld1q_s32(dst[qi] + offset + c);
            int8x16_t wlo0 = w_lo[qi], whi0 = w_hi[qi];
            a0 = vdotq_laneq_s32(a0, lo0, wlo0, 0); a0 = vdotq_laneq_s32(a0, hi0, whi0, 0);
            a0 = vdotq_laneq_s32(a0, lo1, wlo0, 1); a0 = vdotq_laneq_s32(a0, hi1, whi0, 1);
            a0 = vdotq_laneq_s32(a0, lo2, wlo0, 2); a0 = vdotq_laneq_s32(a0, hi2, whi0, 2);
            a0 = vdotq_laneq_s32(a0, lo3, wlo0, 3); a0 = vdotq_laneq_s32(a0, hi3, whi0, 3);
            vst1q_s32(dst[qi] + offset + c, a0);
        }
    }
}

LUT_KV_TARGET_NEON __attribute__((noinline))
static void i32_neon_dot_nb_v_sme2(const uint8_t qs[4][64], int8x16_t table,
                                   const int8x16_t *w_lo, const int8x16_t *w_hi,
                                   int32_t * const *dst, int nb, int offset) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    for (int c = 0; c < 16; c += 8) {
        int8x16_t lo_a[4], lo_b[4], hi_a[4], hi_b[4];
        #pragma GCC unroll 4
        for (int g = 0; g < 4; ++g) {
            uint8x16_t bl = vld1q_u8(qs[g] + 2 * c);
            uint8x16_t bh = vld1q_u8(qs[g] + 32 + 2 * c);
            int8x16_t el = vqtbl1q_s8(table, vandq_u8(bl, m15));
            int8x16_t ol = vqtbl1q_s8(table, vshrq_n_u8(bl, 4));
            lo_a[g] = vzip1q_s8(el, ol);
            lo_b[g] = vzip2q_s8(el, ol);
            int8x16_t eh = vqtbl1q_s8(table, vandq_u8(bh, m15));
            int8x16_t oh = vqtbl1q_s8(table, vshrq_n_u8(bh, 4));
            hi_a[g] = vzip1q_s8(eh, oh);
            hi_b[g] = vzip2q_s8(eh, oh);
        }

        for (int qi = 0; qi < nb; ++qi) {
            int32x4_t a0 = vld1q_s32(dst[qi] + offset + c);
            int32x4_t a1 = vld1q_s32(dst[qi] + offset + c + 4);
            int8x16_t wlo = w_lo[qi], whi = w_hi[qi];
            a0 = vdotq_laneq_s32(a0, lo_a[0], wlo, 0); a1 = vdotq_laneq_s32(a1, lo_b[0], wlo, 0);
            a0 = vdotq_laneq_s32(a0, hi_a[0], whi, 0); a1 = vdotq_laneq_s32(a1, hi_b[0], whi, 0);
            a0 = vdotq_laneq_s32(a0, lo_a[1], wlo, 1); a1 = vdotq_laneq_s32(a1, lo_b[1], wlo, 1);
            a0 = vdotq_laneq_s32(a0, hi_a[1], whi, 1); a1 = vdotq_laneq_s32(a1, hi_b[1], whi, 1);
            a0 = vdotq_laneq_s32(a0, lo_a[2], wlo, 2); a1 = vdotq_laneq_s32(a1, lo_b[2], wlo, 2);
            a0 = vdotq_laneq_s32(a0, hi_a[2], whi, 2); a1 = vdotq_laneq_s32(a1, hi_b[2], whi, 2);
            a0 = vdotq_laneq_s32(a0, lo_a[3], wlo, 3); a1 = vdotq_laneq_s32(a1, lo_b[3], wlo, 3);
            a0 = vdotq_laneq_s32(a0, hi_a[3], whi, 3); a1 = vdotq_laneq_s32(a1, hi_b[3], whi, 3);
            vst1q_s32(dst[qi] + offset + c,     a0);
            vst1q_s32(dst[qi] + offset + c + 4, a1);
        }
    }
}

/* General 1..4Q NEON all-integer page loop supporting both trailing non-4Q tiles
 * (`tau_idx28 == INT32_MIN`) and BLASST dynamic block pruning (`tau_idx28 > INT32_MIN`).
 * When seeded for BLASST Split-KV, initialize `state[q]` via `i32_update_row(&state[q], seed_peak)`
 * before calling (`state[q].den` remains `0` until an unpruned block contributes mass). */
LUT_KV_TARGET_NEON __attribute__((noinline))
static void i32_neon_pages_nq(const lut_k_page64_t *k_pool,
                              const lut_v_page64_t *v_pool,
                              const int32_t *table,
                              const prepared_q_t *pq,
                              int nq,
                              int start,
                              int end,
                              int32_t tau_idx28,
                              lut_i32_row_t *state) {
    const neon_exp_table_t lut = {
        vld1q_u8_x4(g_exp2_mxfp4_lut),
        vld1q_u8_x4(g_exp2_mxfp4_lut + 64)
    };
    const int8x16_t v_table = vld1q_s8(k_lut_s8_twice);
    const uint8x16_t all = vdupq_n_u8(255);
    const int has_tau = (tau_idx28 > INT32_MIN);
    const int v_sme2 = (pq[0].v_sme2_layout != 0);

    for (int p = start; p < end; ++p) {
        if (p + 2 < end) {
            int pf = table ? (int)table[p + 2] : (p + 2);
            prefetch_k_page_neon(&k_pool[pf]);
        }
        int phys = table ? (int)table[p] : p;
        int16_t scores[4][64] __attribute__((aligned(64))), peaks[4][2];
        if (nq == 4) {
            neon_score_page_4q_peaks_idx28_i32(pq, &k_pool[phys], scores, peaks);
        } else if (nq == 3) {
            neon_score_page_3q_peaks_idx28(pq, &k_pool[phys], scores, peaks);
        } else if (nq == 2) {
            neon_score_page_2q_peaks_idx28(pq, &k_pool[phys], scores[0], scores[1], peaks[0], peaks[1]);
        } else {
            neon_score_page_1q_peaks_idx28(pq, &k_pool[phys], scores[0], peaks[0]);
        }

        int page_active[4] = {1, 1, 1, 1};
        if (has_tau) {
            int any_page = 0;
            for (int q = 0; q < nq; ++q) {
                int16_t pmax = (peaks[q][1] > peaks[q][0]) ? peaks[q][1] : peaks[q][0];
                if (state[q].peak != INT16_MIN && ((int32_t)pmax - (int32_t)state[q].peak) < tau_idx28) {
                    page_active[q] = 0;
                } else {
                    any_page = 1;
                }
            }
            if (!any_page) continue;
        }

        const lut_v_page64_t *v = &v_pool[phys];
        for (int sub = 0; sub < 2; ++sub) {
            int16x8_t u_act[4][4];
            int act_q[4];
            int na = 0;
            for (int q = 0; q < nq; ++q) {
                if (!page_active[q]) continue;
                int16_t pk = peaks[q][sub];
                if (has_tau && state[q].peak != INT16_MIN && pk <= state[q].peak &&
                    ((int32_t)pk - (int32_t)state[q].peak) < tau_idx28) {
                    continue;
                }
                int ep = i32_update_row(&state[q], pk);
                int16x8_t r = vdupq_n_s16((int16_t)state[q].peak);
                for (int k = 0; k < 4; ++k) {
                    u_act[na][k] = vqsubq_s16(vld1q_s16(scores[q] + 32 * sub + 8 * k), r);
                }
                uint8x16_t lo = neon_weights16_idx28(&lut, u_act[na][0], u_act[na][1], (int16_t)(28 * ep - 58), all);
                uint8x16_t hi = neon_weights16_idx28(&lut, u_act[na][2], u_act[na][3], (int16_t)(28 * ep - 58), all);
                int sum = (int)vaddlvq_u8(vaddq_u8(lo, hi));
                if (!sum) continue;
                i32_add_mass(&state[q], sum, ep);
                act_q[na++] = q;
            }
            if (na == 0) continue;

            for (int b = 0; b < 4; ++b) {
                int16x8_t ev[4];
                uint16x8_t nz[4];
                for (int k = 0; k < 4; ++k) {
                    uint16x8_t raw = vmovl_u8(vld1_u8(v->exp[sub][b] + 8 * k));
                    ev[k] = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(raw), vdupq_n_s16(127)), 28);
                    nz[k] = vcgtq_u16(raw, vdupq_n_u16(0));
                }
                if (!vmaxvq_u16(vorrq_u16(vorrq_u16(nz[0], nz[1]), vorrq_u16(nz[2], nz[3])))) continue;

                int8x16_t w_lo[4], w_hi[4];
                int32_t *dst[4];
                int nb = 0;
                for (int ai = 0; ai < na; ++ai) {
                    int q = act_q[ai];
                    int16x8_t a[4];
                    for (int k = 0; k < 4; ++k) {
                        a[k] = vbslq_s16(nz[k],
                                         vmaxq_s16(vqaddq_s16(u_act[ai][k], ev[k]), vdupq_n_s16(-32767)),
                                         vdupq_n_s16(INT16_MIN));
                    }
                    int pt = vmaxvq_s16(vmaxq_s16(vmaxq_s16(a[0], a[1]), vmaxq_s16(a[2], a[3])));
                    if (pt == INT16_MIN) continue;
                    int et = floor_exp_idx28(pt);
                    w_lo[nb] = vreinterpretq_s8_u8(neon_weights16_idx28(&lut, a[0], a[1], (int16_t)(28 * et - 58), all));
                    w_hi[nb] = vreinterpretq_s8_u8(neon_weights16_idx28(&lut, a[2], a[3], (int16_t)(28 * et - 58), all));
                    dst[nb]  = i32_get_bin_neon(&state[q], b, et);
                    ++nb;
                }
                if (nb == 0) continue;
                if (__builtin_expect(v_sme2, 1)) {
                    i32_neon_dot_nb_v_sme2(v->qs[sub][2 * b],     v_table, w_lo, w_hi, dst, nb, 0);
                    i32_neon_dot_nb_v_sme2(v->qs[sub][2 * b + 1], v_table, w_lo, w_hi, dst, nb, 16);
                } else {
                    i32_neon_dot_nb(v->qs[sub][2 * b],     v_table, w_lo, w_hi, dst, nb, 0);
                    i32_neon_dot_nb(v->qs[sub][2 * b + 1], v_table, w_lo, w_hi, dst, nb, 16);
                }
            }
        }
    }
}

#if LUT_KV_SME2_BUILD
static volatile int g_i32_sme2_auto_leases = 0;

static inline void i32_sme2_get_pcore_topology(int *pcores_out, int *clusters_out) {
#if defined(__APPLE__) && defined(__aarch64__)
    static int cached_pack = 0;
    int pack = __atomic_load_n(&cached_pack, __ATOMIC_RELAXED);
    if (__builtin_expect(pack == 0, 0)) {
        int pc = apple_sysctl_flag("hw.perflevel0.physicalcpu");
        int cl = apple_sysctl_flag("hw.perflevel0.cpusperl2");
        if (pc <= 0) pc = 6;
        if (cl <= 0) cl = 6;
        int nc = (pc + cl - 1) / cl;
        if (nc < 1) nc = 1;
        pack = (pc << 8) | (nc & 0xFF);
        __atomic_store_n(&cached_pack, pack, __ATOMIC_RELAXED);
    }
    *pcores_out   = (pack >> 8);
    *clusters_out = (pack & 0xFF);
#else
    *pcores_out   = 6;
    *clusters_out = 1;
#endif
}

static inline int i32_try_acquire_sme2(int nq, int n_pages, int32_t tau_idx28, int v_sme2, int *leased_out) {
    *leased_out = 0;
    if (nq < 2 || n_pages < 1 || !lut_kv_has_sme2()) return 0;
    int mode = get_configured_backend_mode();
    if (__builtin_expect(mode != LUT_KV_BACKEND_AUTO, 0)) {
        return (mode == LUT_KV_BACKEND_SME2) ? 1 : 0;
    }
    const int min_pages = v_sme2 ? ((nq <= 4) ? 48 : 8) : 128;
    if (n_pages < min_pages) return 0;
    const int has_tau = (tau_idx28 > INT32_MIN);
    const int min_nq  = (has_tau || v_sme2) ? 3 : 5;
    if (nq < min_nq) return 0;

    /* Apple Silicon P-core cluster co-scheduling: each P-core has private 4-pipe 4.5 GHz NEON
     * units, while each P-core L2 cluster shares 1 physical SME2 matrix unit (e.g. M4 Max:
     * 12 P-cores = 2 clusters x 6 P-cores = 2 SME2 engines).
     * Lease 1 active SME2 worker per cluster (`n_clusters`) so both SME2 engines run at 100%
     * uncontended throughput while all remaining P-cores execute concurrently on their private
     * 4.5 GHz NEON pipes with zero cluster arbitration stalls. */
    int n_pcores = 6, n_clusters = 1;
    i32_sme2_get_pcore_topology(&n_pcores, &n_clusters);
    (void)n_pcores;
    const int max_leases = n_clusters;
    int cur = __atomic_load_n(&g_i32_sme2_auto_leases, __ATOMIC_RELAXED);
    while (cur < max_leases) {
        if (__atomic_compare_exchange_n(&g_i32_sme2_auto_leases, &cur, cur + 1,
                                        1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            *leased_out = 1;
            return 1;
        }
    }
    return 0;
}

static inline void i32_release_sme2(int leased) {
    if (leased) {
        __atomic_fetch_sub(&g_i32_sme2_auto_leases, 1, __ATOMIC_RELAXED);
    }
}

typedef struct {
    int      peak;
    int      exponent;
    uint32_t phase;
    int64_t  den;
} i32_sme2_row_hdr_t;

static inline int i32_sme2_update_hdr(i32_sme2_row_hdr_t *h, int peak) {
    if (__builtin_expect(peak > h->peak, 0)) {
        int e = floor_div28_i32(peak);
        if (h->peak != INT16_MIN && e > h->exponent) {
            h->den = i32_rshift64(h->den, e - h->exponent);
        }
        h->exponent = e;
        h->phase    = k_lut_i32_phase_q30[peak - 28 * e];
        h->peak     = peak;
    }
    return floor_exp_idx28(peak - h->peak);
}

static inline void i32_sme2_add_mass(i32_sme2_row_hdr_t *h, int sum, int e_p) {
    h->den += i32_rshift64((int64_t)sum * (int64_t)h->phase * 64, 1 - e_p);
}

static inline LUT_KV_TARGET_NEON void i32_sme2_ensure_bin_key(lut_i32_panel_t *panel, int slot, int key) {
    if (__builtin_expect(panel->key[slot] != key, 0)) {
        if (panel->key[slot] != INT_MIN) i32_merge_bin_neon(panel, slot);
        panel->key[slot]    = key;
        panel->active_mask |= (1u << slot);
        const int32x4_t vz = vdupq_n_s32(0);
        for (int c = 0; c < 32; c += 4) vst1q_s32(panel->dot[slot] + c, vz);
    }
}

typedef struct {
    int16x8_t  ev[4][4];
    uint16x8_t nz[4][4];
    int32_t    max_ev[4];
    int32_t    max_ev_sub;
    uint8_t    blk_valid;
} i32_sme2_vexp_sub_t;

static inline LUT_KV_TARGET_NEON __attribute__((always_inline))
void i32_sme2_expand_vexp_sub(const lut_v_page64_t *vp, int sub, i32_sme2_vexp_sub_t *out) {
    const uint16x8_t vz16 = vdupq_n_u16(0);
    const int16x8_t  v127 = vdupq_n_s16(127);
    uint8_t vm = 0;
    int32_t mev_sub = INT32_MIN / 2;
    for (int b = 0; b < 4; ++b) {
        uint8x16_t ex0 = vld1q_u8(vp->exp[sub][b] +  0);
        uint8x16_t ex1 = vld1q_u8(vp->exp[sub][b] + 16);
        uint8_t max_ue = vmaxvq_u8(vmaxq_u8(ex0, ex1));
        if (!max_ue) continue;
        vm |= (uint8_t)(1u << b);
        int32_t mev = 28 * ((int32_t)max_ue - 127);
        out->max_ev[b] = mev;
        if (mev > mev_sub) mev_sub = mev;
        uint16x8_t r0 = vmovl_u8(vget_low_u8(ex0)), r1 = vmovl_high_u8(ex0);
        uint16x8_t r2 = vmovl_u8(vget_low_u8(ex1)), r3 = vmovl_high_u8(ex1);
        out->ev[b][0] = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(r0), v127), 28);
        out->ev[b][1] = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(r1), v127), 28);
        out->ev[b][2] = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(r2), v127), 28);
        out->ev[b][3] = vmulq_n_s16(vsubq_s16(vreinterpretq_s16_u16(r3), v127), 28);
        out->nz[b][0] = vcgtq_u16(r0, vz16);
        out->nz[b][1] = vcgtq_u16(r1, vz16);
        out->nz[b][2] = vcgtq_u16(r2, vz16);
        out->nz[b][3] = vcgtq_u16(r3, vz16);
    }
    out->max_ev_sub = mev_sub;
    out->blk_valid  = vm;
}

static inline LUT_KV_TARGET_NEON __attribute__((always_inline))
void i32_sme2_softpack_quad_sub(const int16_t scores_q[][64],
                                const int16_t peaks_q[][2],
                                int sub,
                                int lanes,
                                uint32_t page_act_q4,
                                int has_tau,
                                int32_t tau_idx28,
                                const i32_sme2_vexp_sub_t *vx,
                                const neon_exp_table_t *lut,
                                i32_sme2_row_hdr_t *hdr_q,
                                uint8_t * const wg_ptrs[4],
                                int w_stride,
                                int qd,
                                int q_quads,
                                int qb,
                                const int cur_key[LUT_KV_SME2_Q_TILE][4][LUT_KV_I32_PV_BINS],
                                int *any_key_diff_io,
                                int key_out[4][LUT_KV_SME2_Q_TILE],
                                uint8_t slot_out[4][LUT_KV_SME2_Q_TILE],
                                uint16_t nz_out[4],
                                uint8_t written_quads[4]) {
    const uint8x16_t all      = vdupq_n_u8(255);
    const uint8x16_t vzero8   = vdupq_n_u8(0);
    const int16x8_t  vmin_act = vdupq_n_s16(-32767);
    const int16x8_t  vninf16  = vdupq_n_s16(INT16_MIN);
    const int32_t    mev_sub  = vx->max_ev_sub;

    int16x8_t u0_0 = vninf16, u0_1 = vninf16, u0_2 = vninf16, u0_3 = vninf16;
    int16x8_t u1_0 = vninf16, u1_1 = vninf16, u1_2 = vninf16, u1_3 = vninf16;
    int16x8_t u2_0 = vninf16, u2_1 = vninf16, u2_2 = vninf16, u2_3 = vninf16;
    int16x8_t u3_0 = vninf16, u3_1 = vninf16, u3_2 = vninf16, u3_3 = vninf16;
    int32_t   dp[4]    = { INT32_MIN / 2, INT32_MIN / 2, INT32_MIN / 2, INT32_MIN / 2 };
    uint32_t  lane_act = 0;

#define I32_SME2_PREP_LANE(lane, ua, ub, uc, ud) do { \
    if (lanes > (lane) && (page_act_q4 & (1u << (lane)))) { \
        int16_t pk = peaks_q[(lane)][sub]; \
        if (!(has_tau && hdr_q[(lane)].peak != INT16_MIN && pk <= hdr_q[(lane)].peak && \
              ((int32_t)pk - (int32_t)hdr_q[(lane)].peak) < tau_idx28)) { \
            int ep = i32_sme2_update_hdr(&hdr_q[(lane)], pk); \
            int32_t delta = (int32_t)pk - (int32_t)hdr_q[(lane)].peak; \
            dp[(lane)] = delta; \
            if (!has_tau && ep <= -47 && (delta + mev_sub) < -3612) { \
                /* Both denominator AND all 4 V blocks mathematically underflow to 0 (`pt < -3612`)! */ \
                lane_act |= (1u << (lane)); \
            } else { \
                int16x8_t r = vdupq_n_s16((int16_t)hdr_q[(lane)].peak); \
                const int16_t *sq = scores_q[(lane)] + 32 * sub; \
                ua = vqsubq_s16(vld1q_s16(sq +  0), r); \
                ub = vqsubq_s16(vld1q_s16(sq +  8), r); \
                uc = vqsubq_s16(vld1q_s16(sq + 16), r); \
                ud = vqsubq_s16(vld1q_s16(sq + 24), r); \
                if (!has_tau && ep <= -47) { \
                    lane_act |= (1u << (lane)); \
                } else { \
                    uint8x16_t lo = neon_weights16_idx28(lut, ua, ub, (int16_t)(28 * ep - 58), all); \
                    uint8x16_t hi = neon_weights16_idx28(lut, uc, ud, (int16_t)(28 * ep - 58), all); \
                    int sum = (int)vaddlvq_u8(vaddq_u8(lo, hi)); \
                    if (!has_tau || sum > 0) { \
                        i32_sme2_add_mass(&hdr_q[(lane)], sum, ep); \
                        lane_act |= (1u << (lane)); \
                    } \
                } \
            } \
        } \
    } \
} while (0)

    I32_SME2_PREP_LANE(0, u0_0, u0_1, u0_2, u0_3);
    I32_SME2_PREP_LANE(1, u1_0, u1_1, u1_2, u1_3);
    I32_SME2_PREP_LANE(2, u2_0, u2_1, u2_2, u2_3);
    I32_SME2_PREP_LANE(3, u3_0, u3_1, u3_2, u3_3);
#undef I32_SME2_PREP_LANE

    if (!lane_act) {
        for (int b = 0; b < 4; ++b) {
            if (!(vx->blk_valid & (1u << b))) continue;
            for (int l = 0; l < lanes; ++l) slot_out[b][qb + l] = 0xFFu;
        }
        return;
    }

    const int pk0 = hdr_q[0].peak;
    const int pk1 = (lanes > 1) ? hdr_q[1].peak : 0;
    const int pk2 = (lanes > 2) ? hdr_q[2].peak : 0;
    const int pk3 = (lanes > 3) ? hdr_q[3].peak : 0;

    int akd = *any_key_diff_io;
    const int qb_off = 16 * qd;

    for (int b = 0; b < 4; ++b) {
        if (!(vx->blk_valid & (1u << b))) continue;
        const int32_t max_ev_b = vx->max_ev[b];
        int16x8_t  ev0 = vx->ev[b][0], ev1 = vx->ev[b][1], ev2 = vx->ev[b][2], ev3 = vx->ev[b][3];
        uint16x8_t nz0 = vx->nz[b][0], nz1 = vx->nz[b][1], nz2 = vx->nz[b][2], nz3 = vx->nz[b][3];

        uint8x16_t wl0 = vzero8, wh0 = vzero8, wl1 = vzero8, wh1 = vzero8;
        uint8x16_t wl2 = vzero8, wh2 = vzero8, wl3 = vzero8, wh3 = vzero8;
        uint16_t m_b = 0;

#define I32_SME2_COMP_W(lane, pk_val, ua, ub, uc, ud, wlo, who) do { \
    if (lanes > (lane)) { \
        int qi = qb + (lane); \
        if (!(lane_act & (1u << (lane)))) { \
            slot_out[b][qi] = 0xFFu; \
        } else if (!has_tau && (dp[(lane)] + max_ev_b) < -3612) { \
            const uint8_t sl127 = (uint8_t)((unsigned)(-127) & (LUT_KV_I32_PV_BINS - 1)); \
            int ky = (pk_val) - 3612; \
            key_out[b][qi]  = ky; \
            slot_out[b][qi] = sl127; \
            if (__builtin_expect(cur_key[qi][b][sl127] != ky, 0)) akd = 1; \
        } else { \
            int16x8_t a0 = vbslq_s16(nz0, vmaxq_s16(vqaddq_s16(ua, ev0), vmin_act), vninf16); \
            int16x8_t a1 = vbslq_s16(nz1, vmaxq_s16(vqaddq_s16(ub, ev1), vmin_act), vninf16); \
            int16x8_t a2 = vbslq_s16(nz2, vmaxq_s16(vqaddq_s16(uc, ev2), vmin_act), vninf16); \
            int16x8_t a3 = vbslq_s16(nz3, vmaxq_s16(vqaddq_s16(ud, ev3), vmin_act), vninf16); \
            int pt = vmaxvq_s16(vmaxq_s16(vmaxq_s16(a0, a1), vmaxq_s16(a2, a3))); \
            if (has_tau && pt == INT16_MIN) { \
                slot_out[b][qi] = 0xFFu; \
            } else { \
                int et = floor_exp_idx28(pt); \
                int ky = (pk_val) + 28 * (et - 2); \
                uint8_t sl = (uint8_t)((unsigned)et & (LUT_KV_I32_PV_BINS - 1)); \
                key_out[b][qi]  = ky; \
                slot_out[b][qi] = sl; \
                if (__builtin_expect(cur_key[qi][b][sl] != ky, 0)) akd = 1; \
                if (pt >= -3612) { \
                    m_b |= (uint16_t)(1u << qi); \
                    wlo = neon_weights16_idx28(lut, a0, a1, (int16_t)(28 * et - 58), all); \
                    who = neon_weights16_idx28(lut, a2, a3, (int16_t)(28 * et - 58), all); \
                } \
            } \
        } \
    } \
} while (0)

        I32_SME2_COMP_W(0, pk0, u0_0, u0_1, u0_2, u0_3, wl0, wh0);
        I32_SME2_COMP_W(1, pk1, u1_0, u1_1, u1_2, u1_3, wl1, wh1);
        I32_SME2_COMP_W(2, pk2, u2_0, u2_1, u2_2, u2_3, wl2, wh2);
        I32_SME2_COMP_W(3, pk3, u3_0, u3_1, u3_2, u3_3, wl3, wh3);
#undef I32_SME2_COMP_W

        if (m_b) {
            nz_out[b]        |= m_b;
            written_quads[b] |= (uint8_t)(1u << qd);
            if (q_quads == 1) {
                sme2_neon_pack_4q_stride16(wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3, wg_ptrs[b]);
            } else {
                sme2_neon_pack_4q_wg_compact(wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3,
                                             wg_ptrs[b], w_stride, qb_off);
            }
        }
    }

    *any_key_diff_io = akd;
}

static LUT_KV_SME2_TLS sme2_i32_supertile_ws_t g_i32_sme2_tls_ws __attribute__((aligned(64)));

static inline LUT_KV_TARGET_NEON
void i32_sme2_init_supertile_state(sme2_i32_supertile_ws_t *ws,
                                   int *prim_inited,
                                   uint16_t active_bin[LUT_KV_SME2_Q_TILE][4][LUT_KV_I32_PV_BINS]) {
    for (int b = 0; b < 4; ++b) {
        for (int w = 0; w < LUT_KV_SME2_I32_BMASK_W; ++w) ws->dirty_bmask[b][w] = 0ULL;
        ws->njobs[b]  = 0;
        ws->nevts[b]  = 0;
        ws->nextra[b] = 0;
    }
    ws->wg_used = 0;
    if (__builtin_expect(!*prim_inited, 0)) {
        for (int q = 0; q < LUT_KV_SME2_Q_TILE; ++q) {
            for (int b = 0; b < 4; ++b) {
                for (int sl = 0; sl < LUT_KV_I32_PV_BINS; ++sl) {
                    uint16_t bid = (uint16_t)(sl * LUT_KV_SME2_Q_TILE + q);
                    active_bin[q][b][sl]  = bid;
                    ws->bin_owner[b][bid] = (uint16_t)((q << 5) | sl);
                }
            }
        }
        *prim_inited = 1;
    }
}

static inline LUT_KV_TARGET_NEON
void i32_sme2_reset_supertile_state(sme2_i32_supertile_ws_t *ws,
                                    int nq,
                                    uint16_t active_bin[LUT_KV_SME2_Q_TILE][4][LUT_KV_I32_PV_BINS]) {
    for (int b = 0; b < 4; ++b) {
        const int ne_extra = ws->nextra[b];
        const int max_w = (LUT_KV_SME2_I32_PRIM_BINS + ne_extra + 63) >> 6;
        for (int w = 0; w < max_w; ++w) ws->dirty_bmask[b][w] = 0ULL;
        ws->njobs[b]  = 0;
        ws->nevts[b]  = 0;
        ws->nextra[b] = 0;
        if (__builtin_expect(ne_extra > 0, 0)) {
            for (int q = 0; q < nq; ++q) {
                for (int sl = 0; sl < LUT_KV_I32_PV_BINS; ++sl) {
                    active_bin[q][b][sl] = (uint16_t)(sl * LUT_KV_SME2_Q_TILE + q);
                }
            }
        }
    }
    ws->wg_used = 0;
}

static LUT_KV_TARGET_NEON __attribute__((noinline))
void i32_sme2_commit_supertile(sme2_i32_supertile_ws_t *ws,
                               int nq,
                               int any_dirty,
                               uint16_t active_bin[LUT_KV_SME2_Q_TILE][4][LUT_KV_I32_PV_BINS],
                               lut_i32_row_t *state,
                               const uint8_t zt_v_lut[64],
                               int v_sme2_layout) {
    if (any_dirty) {
        sme2_i32_flush_supertile_dispatch(ws, nq, zt_v_lut, v_sme2_layout);
    }
    for (int b = 0; b < 4; ++b) {
        const int ne = ws->nevts[b];
        for (int e = 0; e < ne; ++e) {
            const sme2_i32_key_evt_t *ev = &ws->evts[b][e];
            lut_i32_panel_t *panel = &state[ev->qi].panel[b];
            if (ev->old_bin != 0xFFFFu) {
                int32_t *dst = panel->dot[ev->sl];
                const int32_t *src = ws->local_bins[b][ev->old_bin];
                for (int c = 0; c < 32; c += 4) {
                    vst1q_s32(dst + c, vaddq_s32(vld1q_s32(dst + c), vld1q_s32(src + c)));
                }
                ws->dirty_bmask[b][ev->old_bin >> 6] &= ~(1ULL << (ev->old_bin & 63));
            }
            i32_sme2_ensure_bin_key(panel, ev->sl, ev->new_key);
        }
        if (any_dirty) {
            const int max_w = (LUT_KV_SME2_I32_PRIM_BINS + ws->nextra[b] + 63) >> 6;
            for (int w = 0; w < max_w; ++w) {
                uint64_t dm = ws->dirty_bmask[b][w];
                while (dm) {
                    int bit = __builtin_ctzll(dm);
                    dm &= (dm - 1ULL);
                    int bid = (w << 6) + bit;
                    uint16_t own = ws->bin_owner[b][bid];
                    int q  = (int)(own >> 5);
                    int sl = (int)(own & (LUT_KV_I32_PV_BINS - 1));
                    int32_t *dst = state[q].panel[b].dot[sl];
                    const int32_t *src = ws->local_bins[b][bid];
                    for (int c = 0; c < 32; c += 4) {
                        vst1q_s32(dst + c, vaddq_s32(vld1q_s32(dst + c), vld1q_s32(src + c)));
                    }
                }
            }
        }
    }
    i32_sme2_reset_supertile_state(ws, nq, active_bin);
}

/* Super-tiled 2..16Q All-Integer Phase 2 SME2 microkernel
 * (`ZT0 + LUTI2 + SMOPA` 2D QK^T + `ZT0 + LUTI4 + USMOPA` 32-Bin Bucketed PV):
 *   - `PSTATE.SM = 1` (Phase 2A QK^T): Enters streaming mode once per 64..128 pages,
 *     scoring all `nq` queries directly over unmodified `lut_k_page64_t::codes` via
 *     `LUTI2 + SMOPA` + `svread_hor_za32_s32_vg4` (`0` FP ops, `0` `uzp/and/lsr` unpacks).
 *   - `PSTATE.SM = 0` (Online-Softmax): Private 4.5 GHz 4-pipe NEON Q36 INT64 Softmax +
 *     V-page L2 stream prefetch + mathematical underflow bypass + 1024-bin overflow replay.
 *   - `PSTATE.SM = 1` (Phase 2B PV): Enters streaming mode once per 64..128 pages, running
 *     zero-FP `LUTI4 + USMOPA` into `_Thread_local` `local_bins` (`0` stack-probe bytes). */
LUT_KV_TARGET_NEON __attribute__((noinline))
static void i32_sme2_pages_nq(const lut_k_page64_t *k_pool,
                              const lut_v_page64_t *v_pool,
                              const int32_t *table,
                              const prepared_q_t *pq,
                              int nq,
                              int start,
                              int end,
                              int32_t tau_idx28,
                              lut_i32_row_t *state) {
    if (start >= end) return;
    if (nq <= 1) {
        i32_neon_pages_nq(k_pool, v_pool, table, pq, nq, start, end, tau_idx28, state);
        return;
    }

    const neon_exp_table_t lut = {
        vld1q_u8_x4(g_exp2_mxfp4_lut),
        vld1q_u8_x4(g_exp2_mxfp4_lut + 64)
    };
    const uint8x16_t vzero8 = vdupq_n_u8(0);
    const int v_sme2 = (pq[0].v_sme2_layout != 0);
    uint8_t zt_v_lut[64] __attribute__((aligned(64)));
    uint8_t zt_k_lut[64] __attribute__((aligned(64)));
    sme2_init_zt_v_lut(zt_v_lut);
    sme2_init_zt_nf2_k10(zt_k_lut);

    sme2_qk_qtile_i32_t qt __attribute__((aligned(64)));
    sme2_prepare_qk_qtile_i32(pq, nq, &qt);

    sme2_i32_supertile_ws_t *ws = &g_i32_sme2_tls_ws;

    i32_sme2_row_hdr_t hdr[LUT_KV_SME2_Q_TILE];
    int cur_key[LUT_KV_SME2_Q_TILE][4][LUT_KV_I32_PV_BINS];
    static LUT_KV_SME2_TLS uint16_t active_bin[LUT_KV_SME2_Q_TILE][4][LUT_KV_I32_PV_BINS];
    static LUT_KV_SME2_TLS int prim_inited = 0;
    for (int q = 0; q < nq; ++q) {
        hdr[q].peak     = state[q].peak;
        hdr[q].exponent = state[q].exponent;
        hdr[q].phase    = state[q].phase;
        hdr[q].den      = state[q].den;
        for (int b = 0; b < 4; ++b) {
            for (int i = 0; i < LUT_KV_I32_PV_BINS; ++i) {
                cur_key[q][b][i] = state[q].panel[b].key[i];
            }
        }
    }

    const int has_tau        = (tau_idx28 > INT32_MIN);
    const int q_quads        = (nq + 3) >> 2;
    const uint8_t full_qmask = (uint8_t)((1u << q_quads) - 1u);
    const int w_stride       = (nq <= 4) ? 16 : ((nq <= 8) ? 32 : 64);
    const uint32_t job_bytes = (uint32_t)(8 * w_stride);
    const int max_sp         = (nq <= 8) ? 128 : 64;
    i32_sme2_init_supertile_state(ws, &prim_inited, active_bin);
    int pages_queued = 0;
    int any_dirty    = 0;
    int any_evts     = 0;

    for (int p0 = start; p0 < end; p0 += max_sp) {
        int np = (end - p0 < max_sp) ? (end - p0) : max_sp;

        sme2_score_qk_tile_i32(k_pool, has_tau ? NULL : v_pool, table, p0, np, end,
                               &qt, nq, zt_k_lut, ws->qk_scores_st, ws->qk_acc32_scr);

        if (!has_tau && p0 == start) {
            for (int vpf = 0; vpf < 6 && vpf < np; ++vpf) {
                int pf_v = table ? (int)table[p0 + vpf] : (p0 + vpf);
                sme2_prefetch_v_page_l2(&v_pool[pf_v]);
            }
        }

        for (int s = 0; s < np; ++s) {
            int p = p0 + s;
            if (!has_tau && p + 6 < end) {
                int pf_v = table ? (int)table[p + 6] : (p + 6);
                sme2_prefetch_v_page_l2(&v_pool[pf_v]);
            }
            int phys = table ? (int)table[p] : p;

            int16_t peaks_page[LUT_KV_SME2_Q_TILE][2];
            for (int qi = 0; qi < nq; ++qi) {
                const int16_t *sc = ws->qk_scores_st[s][qi];
                int16x8_t a0 = vmaxq_s16(vld1q_s16(sc +  0), vld1q_s16(sc +  8));
                int16x8_t a1 = vmaxq_s16(vld1q_s16(sc + 16), vld1q_s16(sc + 24));
                int16x8_t b0 = vmaxq_s16(vld1q_s16(sc + 32), vld1q_s16(sc + 40));
                int16x8_t b1 = vmaxq_s16(vld1q_s16(sc + 48), vld1q_s16(sc + 56));
                peaks_page[qi][0] = vmaxvq_s16(vmaxq_s16(a0, a1));
                peaks_page[qi][1] = vmaxvq_s16(vmaxq_s16(b0, b1));
            }

            uint32_t page_active_mask = (1u << nq) - 1u;
            if (has_tau) {
                uint32_t m = 0;
                for (int qi = 0; qi < nq; ++qi) {
                    int16_t p0_pk = peaks_page[qi][0];
                    int16_t p1_pk = peaks_page[qi][1];
                    int16_t pmax  = (p1_pk > p0_pk) ? p1_pk : p0_pk;
                    if (!(hdr[qi].peak != INT16_MIN &&
                          ((int32_t)pmax - (int32_t)hdr[qi].peak) < tau_idx28)) {
                        m |= (1u << qi);
                    }
                }
                if (!m) continue;
                page_active_mask = m;
            }

            const lut_v_page64_t *vp = &v_pool[phys];
            for (int sub = 0; sub < 2; ++sub) {
                if (__builtin_expect((ws->nevts[0] + nq > LUT_KV_SME2_I32_MAX_EVTS) ||
                                     (ws->nevts[1] + nq > LUT_KV_SME2_I32_MAX_EVTS) ||
                                     (ws->nevts[2] + nq > LUT_KV_SME2_I32_MAX_EVTS) ||
                                     (ws->nevts[3] + nq > LUT_KV_SME2_I32_MAX_EVTS) ||
                                     (ws->nextra[0] + nq > (LUT_KV_SME2_I32_MAX_BINS - LUT_KV_SME2_I32_PRIM_BINS)) ||
                                     (ws->nextra[1] + nq > (LUT_KV_SME2_I32_MAX_BINS - LUT_KV_SME2_I32_PRIM_BINS)) ||
                                     (ws->nextra[2] + nq > (LUT_KV_SME2_I32_MAX_BINS - LUT_KV_SME2_I32_PRIM_BINS)) ||
                                     (ws->nextra[3] + nq > (LUT_KV_SME2_I32_MAX_BINS - LUT_KV_SME2_I32_PRIM_BINS)), 0)) {
                    if (any_dirty || any_evts) {
                        i32_sme2_commit_supertile(ws, nq, any_dirty, active_bin, state, zt_v_lut, v_sme2);
                    } else {
                        i32_sme2_reset_supertile_state(ws, nq, active_bin);
                    }
                    pages_queued = 0;
                    any_dirty    = 0;
                    any_evts     = 0;
                }

                i32_sme2_vexp_sub_t vx;
                i32_sme2_expand_vexp_sub(vp, sub, &vx);
                uint8_t bv = vx.blk_valid;

                if (__builtin_expect(!bv, 0)) {
                    const uint8x16_t all = vdupq_n_u8(255);
                    for (int qi = 0; qi < nq; ++qi) {
                        if (!(page_active_mask & (1u << qi))) continue;
                        int16_t pk = peaks_page[qi][sub];
                        if (has_tau && hdr[qi].peak != INT16_MIN && pk <= hdr[qi].peak &&
                            ((int32_t)pk - (int32_t)hdr[qi].peak) < tau_idx28) {
                            continue;
                        }
                        int ep = i32_sme2_update_hdr(&hdr[qi], pk);
                        if (!has_tau && ep <= -47) continue;
                        int16x8_t r = vdupq_n_s16((int16_t)hdr[qi].peak);
                        const int16_t *sq = ws->qk_scores_st[s][qi] + 32 * sub;
                        int16x8_t u0 = vqsubq_s16(vld1q_s16(sq +  0), r);
                        int16x8_t u1 = vqsubq_s16(vld1q_s16(sq +  8), r);
                        int16x8_t u2 = vqsubq_s16(vld1q_s16(sq + 16), r);
                        int16x8_t u3 = vqsubq_s16(vld1q_s16(sq + 24), r);
                        uint8x16_t lo = neon_weights16_idx28(&lut, u0, u1, (int16_t)(28 * ep - 58), all);
                        uint8x16_t hi = neon_weights16_idx28(&lut, u2, u3, (int16_t)(28 * ep - 58), all);
                        int sum = (int)vaddlvq_u8(vaddq_u8(lo, hi));
                        if (has_tau && !sum) continue;
                        i32_sme2_add_mass(&hdr[qi], sum, ep);
                    }
                    continue;
                }

                uint8_t *wg_ptrs[4];
                uint32_t wg_offs[4];
                uint32_t stage_wg = ws->wg_used;
                for (int b = 0; b < 4; ++b) {
                    if (bv & (1u << b)) {
                        wg_offs[b] = stage_wg;
                        wg_ptrs[b] = ws->wg_arena + stage_wg;
                        stage_wg  += job_bytes;
                    }
                }

                int      key_sub[4][LUT_KV_SME2_Q_TILE];
                uint8_t  slot_sub[4][LUT_KV_SME2_Q_TILE];
                uint16_t nz_sub[4]        = {0, 0, 0, 0};
                uint8_t  written_quads[4] = {0, 0, 0, 0};
                int      any_key_diff     = 0;

                for (int qd = 0; qd < q_quads; ++qd) {
                    int qb = 4 * qd;
                    int lanes = (nq - qb < 4) ? (nq - qb) : 4;
                    uint32_t pact4 = (page_active_mask >> qb) & 0xFu;
                    i32_sme2_softpack_quad_sub(&ws->qk_scores_st[s][qb], &peaks_page[qb], sub, lanes,
                                               pact4, has_tau, tau_idx28, &vx, &lut, hdr + qb,
                                               wg_ptrs, w_stride, qd, q_quads, qb,
                                               cur_key, &any_key_diff,
                                               key_sub, slot_sub, nz_sub, written_quads);
                }

                if (q_quads > 1) {
                    for (int b = 0; b < 4; ++b) {
                        if (nz_sub[b] && written_quads[b] != full_qmask) {
                            uint8_t missing = (uint8_t)(full_qmask & ~written_quads[b]);
                            while (missing) {
                                int mqd = __builtin_ctz(missing);
                                missing &= (uint8_t)(missing - 1u);
                                uint8_t *zptr = wg_ptrs[b] + 16 * mqd;
                                for (int g = 0; g < 8; ++g) vst1q_u8(zptr + g * w_stride, vzero8);
                            }
                        }
                    }
                }

                if (__builtin_expect(any_key_diff, 0)) {
                    for (int b = 0; b < 4; ++b) {
                        if (!(bv & (1u << b))) continue;
                        for (int qi = 0; qi < nq; ++qi) {
                            uint8_t sl = slot_sub[b][qi];
                            if (sl >= LUT_KV_I32_PV_BINS) continue;
                            int ky = key_sub[b][qi];
                            if (cur_key[qi][b][sl] != ky) {
                                uint16_t cur_bid = active_bin[qi][b][sl];
                                int is_dirty = (int)((ws->dirty_bmask[b][cur_bid >> 6] >> (cur_bid & 63)) & 1ULL);
                                int ei = ws->nevts[b]++;
                                ws->evts[b][ei].new_key = ky;
                                ws->evts[b][ei].qi      = (uint8_t)qi;
                                ws->evts[b][ei].sl      = sl;
                                if (is_dirty) {
                                    ws->evts[b][ei].old_bin = cur_bid;
                                    uint16_t new_bid = (uint16_t)(LUT_KV_SME2_I32_PRIM_BINS + ws->nextra[b]++);
                                    active_bin[qi][b][sl]   = new_bid;
                                    ws->bin_owner[b][new_bid] = (uint16_t)((qi << 5) | sl);
                                } else {
                                    ws->evts[b][ei].old_bin = 0xFFFFu;
                                }
                                cur_key[qi][b][sl] = ky;
                                any_evts = 1;
                            }
                        }
                    }
                }

                for (int b = 0; b < 4; ++b) {
                    if (!(bv & (1u << b))) continue;
                    uint16_t nm = nz_sub[b];
                    if (!nm) continue;
                    int j = ws->njobs[b]++;
                    uint16_t *bj = ws->bin_id[b][j];
                    uint16_t m_iter = nm;
                    while (m_iter) {
                        int qi = __builtin_ctz(m_iter);
                        m_iter &= (uint16_t)(m_iter - 1u);
                        uint16_t bid = active_bin[qi][b][slot_sub[b][qi]];
                        bj[qi] = bid;
                        ws->dirty_bmask[b][bid >> 6] |= (1ULL << (bid & 63));
                    }
                    uint32_t dst_off = ws->wg_used;
                    if (__builtin_expect(dst_off != wg_offs[b], 0)) {
                        memmove(ws->wg_arena + dst_off, ws->wg_arena + wg_offs[b], job_bytes);
                    }
                    ws->wg_off[b][j]     = dst_off;
                    ws->vp_qs_pair[b][j] = (const uint8_t (*)[4][64])(&vp->qs[sub][2 * b]);
                    ws->nz_mask[b][j]    = nm;
                    ws->wg_used += job_bytes;
                    any_dirty    = 1;
                }
            }

            pages_queued++;
            if (pages_queued == max_sp) {
                if (any_dirty || any_evts) {
                    i32_sme2_commit_supertile(ws, nq, any_dirty, active_bin, state, zt_v_lut, v_sme2);
                }
                pages_queued = 0;
                any_dirty    = 0;
                any_evts     = 0;
            }
        }
    }

    if (any_dirty || any_evts) {
        i32_sme2_commit_supertile(ws, nq, any_dirty, active_bin, state, zt_v_lut, v_sme2);
    }

    for (int q = 0; q < nq; ++q) {
        state[q].peak     = hdr[q].peak;
        state[q].exponent = hdr[q].exponent;
        state[q].phase    = hdr[q].phase;
        state[q].den      = hdr[q].den;
    }
}
#endif /* LUT_KV_SME2_BUILD */
#endif

#if LUT_KV_AVX512_BUILD
LUT_KV_ALWAYS_INLINE void i32_avx512_dot_pair32(const uint8_t qs_even[4][64],
                                                const uint8_t qs_odd[4][64],
                                                __m512i table,
                                                uint32_t w[4][8],
                                                int32_t *dst[4]) {
    __m512i ae0 = _mm512_load_si512(dst[0] +  0), ao0 = _mm512_load_si512(dst[0] + 16);
    __m512i ae1 = _mm512_load_si512(dst[1] +  0), ao1 = _mm512_load_si512(dst[1] + 16);
    __m512i ae2 = _mm512_load_si512(dst[2] +  0), ao2 = _mm512_load_si512(dst[2] + 16);
    __m512i ae3 = _mm512_load_si512(dst[3] +  0), ao3 = _mm512_load_si512(dst[3] + 16);
    const __m512i mask = _mm512_set1_epi8(15);

    #pragma GCC unroll 4
    for (int k = 0; k < 4; ++k) {
        __m512i de  = _mm512_load_si512(qs_even[k]);
        __m512i do_ = _mm512_load_si512(qs_odd[k]);
        __m512i elo = _mm512_shuffle_epi8(table, _mm512_and_si512(de, mask));
        __m512i ehi = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(de, 4), mask));
        __m512i olo = _mm512_shuffle_epi8(table, _mm512_and_si512(do_, mask));
        __m512i ohi = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(do_, 4), mask));

        __m512i w0l = _mm512_set1_epi32((int)w[0][k]), w0h = _mm512_set1_epi32((int)w[0][k + 4]);
        ae0 = _mm512_dpbusd_epi32(ae0, w0l, elo); ae0 = _mm512_dpbusd_epi32(ae0, w0h, ehi);
        ao0 = _mm512_dpbusd_epi32(ao0, w0l, olo); ao0 = _mm512_dpbusd_epi32(ao0, w0h, ohi);

        __m512i w1l = _mm512_set1_epi32((int)w[1][k]), w1h = _mm512_set1_epi32((int)w[1][k + 4]);
        ae1 = _mm512_dpbusd_epi32(ae1, w1l, elo); ae1 = _mm512_dpbusd_epi32(ae1, w1h, ehi);
        ao1 = _mm512_dpbusd_epi32(ao1, w1l, olo); ao1 = _mm512_dpbusd_epi32(ao1, w1h, ohi);

        __m512i w2l = _mm512_set1_epi32((int)w[2][k]), w2h = _mm512_set1_epi32((int)w[2][k + 4]);
        ae2 = _mm512_dpbusd_epi32(ae2, w2l, elo); ae2 = _mm512_dpbusd_epi32(ae2, w2h, ehi);
        ao2 = _mm512_dpbusd_epi32(ao2, w2l, olo); ao2 = _mm512_dpbusd_epi32(ao2, w2h, ohi);

        __m512i w3l = _mm512_set1_epi32((int)w[3][k]), w3h = _mm512_set1_epi32((int)w[3][k + 4]);
        ae3 = _mm512_dpbusd_epi32(ae3, w3l, elo); ae3 = _mm512_dpbusd_epi32(ae3, w3h, ehi);
        ao3 = _mm512_dpbusd_epi32(ao3, w3l, olo); ao3 = _mm512_dpbusd_epi32(ao3, w3h, ohi);
    }

    _mm512_store_si512(dst[0] +  0, ae0); _mm512_store_si512(dst[0] + 16, ao0);
    _mm512_store_si512(dst[1] +  0, ae1); _mm512_store_si512(dst[1] + 16, ao1);
    _mm512_store_si512(dst[2] +  0, ae2); _mm512_store_si512(dst[2] + 16, ao2);
    _mm512_store_si512(dst[3] +  0, ae3); _mm512_store_si512(dst[3] + 16, ao3);
}

LUT_KV_ALWAYS_INLINE void i32_avx512_pages_core(const lut_k_page64_t *k_pool,
                                                const lut_v_page64_t *v_pool,
                                                const int32_t *table,
                                                const prepared_q_t *pq,
                                                int start,
                                                int end,
                                                lut_i32_row_t *state,
                                                int use_table) {
    const __m512i lut_lo = _mm512_load_si512(g_exp2_mxfp4_lut);
    const __m512i lut_hi = _mm512_load_si512(g_exp2_mxfp4_lut + 64);
    const __m512i v_table = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)k_lut_s8_twice));
    for (int p = start; p < end; ++p) {
        if (p + 2 < end) {
            int pf_k = use_table ? (int)table[p + 2] : (p + 2);
            prefetch_k_page_avx512(&k_pool[pf_k]);
        }
        if (p + 1 < end) {
            int pf_v = use_table ? (int)table[p + 1] : (p + 1);
            prefetch_v_page_avx512(&v_pool[pf_v]);
        }
        int phys = use_table ? (int)table[p] : p;
        const lut_v_page64_t *v = &v_pool[phys];
        int16_t scores[4][64] __attribute__((aligned(64)));
        score_k_page64_4q_idx28_avx512_i32(pq, &k_pool[phys], scores);
        for (int sub = 0; sub < 2; ++sub) {
            __m512i u[4];
            int ep[4];
            for (int q = 0; q < 4; ++q) {
                __m512i s = _mm512_load_si512(&scores[q][sub * 32]);
                ep[q] = i32_update_row(&state[q], hmax_epi16_512(s));
                u[q]  = _mm512_subs_epi16(s, _mm512_set1_epi16((int16_t)state[q].peak));
            }
            for (int q = 0; q < 4; q += 2) {
                int x, y;
                encode_64_denom_sums_idx28_avx512(u[q], (int16_t)(28 * ep[q] - 58), ~0u,
                                                  u[q + 1], (int16_t)(28 * ep[q + 1] - 58), ~0u,
                                                  lut_lo, lut_hi, &x, &y);
                i32_add_mass(&state[q], x, ep[q]);
                i32_add_mass(&state[q + 1], y, ep[q + 1]);
            }
            for (int b = 0; b < 4; ++b) {
                uint32_t w[4][8] __attribute__((aligned(64)));
                int32_t *dst[4];
                __m256i raw = _mm256_loadu_si256((const __m256i *)v->exp[sub][b]);
                __mmask32 nz = _mm256_cmpneq_epu8_mask(raw, _mm256_setzero_si256());
                if (!nz) continue;
                __m512i ev = _mm512_mullo_epi16(
                    _mm512_sub_epi16(_mm512_cvtepu8_epi16(raw), _mm512_set1_epi16(127)),
                    _mm512_set1_epi16(28));
                __m512i a[4];
                int et[4];
                for (int q = 0; q < 4; ++q) {
                    __m512i sum = _mm512_max_epi16(_mm512_adds_epi16(u[q], ev),
                                                   _mm512_set1_epi16(-32767));
                    a[q]  = _mm512_mask_mov_epi16(_mm512_set1_epi16(INT16_MIN), nz, sum);
                    et[q] = floor_exp_idx28(hmax_epi16_512(a[q]));
                }
                for (int q = 0; q < 4; q += 2) {
                    encode_64_mxfp4_weights_idx28_avx512(
                        a[q], (int16_t)(28 * et[q] - 58), nz,
                        a[q + 1], (int16_t)(28 * et[q + 1] - 58), nz,
                        lut_lo, lut_hi, (uint8_t *)w[q]);
                }
                for (int q = 0; q < 4; ++q) {
                    dst[q] = i32_get_bin(&state[q], b, et[q]);
                }
                i32_avx512_dot_pair32(v->qs[sub][2 * b], v->qs[sub][2 * b + 1], v_table, w, dst);
            }
        }
    }
}

LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void i32_avx512_pages_contig(const lut_k_page64_t *k_pool, const lut_v_page64_t *v_pool,
                                    const prepared_q_t *pq, int start, int end, lut_i32_row_t *state) {
    i32_avx512_pages_core(k_pool, v_pool, NULL, pq, start, end, state, 0);
    _mm256_zeroupper();
}

LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void i32_avx512_pages_paged(const lut_k_page64_t *k_pool, const lut_v_page64_t *v_pool,
                                   const int32_t *table, const prepared_q_t *pq,
                                   int start, int end, lut_i32_row_t *state) {
    i32_avx512_pages_core(k_pool, v_pool, table, pq, start, end, state, 1);
    _mm256_zeroupper();
}

LUT_KV_ALWAYS_INLINE void i32_avx512_dot_pair32_nb(const uint8_t qs_even[4][64],
                                                   const uint8_t qs_odd[4][64],
                                                   __m512i table,
                                                   uint32_t w[4][8],
                                                   int32_t *dst[4],
                                                   int nb) {
    if (nb == 4) {
        i32_avx512_dot_pair32(qs_even, qs_odd, table, w, dst);
        return;
    }
    __m512i ae0 = _mm512_load_si512(dst[0] + 0), ao0 = _mm512_load_si512(dst[0] + 16);
    __m512i ae1 = (nb >= 2) ? _mm512_load_si512(dst[1] + 0)  : _mm512_setzero_si512();
    __m512i ao1 = (nb >= 2) ? _mm512_load_si512(dst[1] + 16) : _mm512_setzero_si512();
    __m512i ae2 = (nb >= 3) ? _mm512_load_si512(dst[2] + 0)  : _mm512_setzero_si512();
    __m512i ao2 = (nb >= 3) ? _mm512_load_si512(dst[2] + 16) : _mm512_setzero_si512();
    const __m512i mask = _mm512_set1_epi8(15);
    #pragma GCC unroll 4
    for (int k = 0; k < 4; ++k) {
        __m512i de  = _mm512_load_si512(qs_even[k]);
        __m512i do_ = _mm512_load_si512(qs_odd[k]);
        __m512i elo = _mm512_shuffle_epi8(table, _mm512_and_si512(de, mask));
        __m512i ehi = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(de, 4), mask));
        __m512i olo = _mm512_shuffle_epi8(table, _mm512_and_si512(do_, mask));
        __m512i ohi = _mm512_shuffle_epi8(table, _mm512_and_si512(_mm512_srli_epi16(do_, 4), mask));

        __m512i w0l = _mm512_set1_epi32((int)w[0][k]), w0h = _mm512_set1_epi32((int)w[0][k + 4]);
        ae0 = _mm512_dpbusd_epi32(ae0, w0l, elo); ae0 = _mm512_dpbusd_epi32(ae0, w0h, ehi);
        ao0 = _mm512_dpbusd_epi32(ao0, w0l, olo); ao0 = _mm512_dpbusd_epi32(ao0, w0h, ohi);
        if (nb >= 2) {
            __m512i w1l = _mm512_set1_epi32((int)w[1][k]), w1h = _mm512_set1_epi32((int)w[1][k + 4]);
            ae1 = _mm512_dpbusd_epi32(ae1, w1l, elo); ae1 = _mm512_dpbusd_epi32(ae1, w1h, ehi);
            ao1 = _mm512_dpbusd_epi32(ao1, w1l, olo); ao1 = _mm512_dpbusd_epi32(ao1, w1h, ohi);
        }
        if (nb >= 3) {
            __m512i w2l = _mm512_set1_epi32((int)w[2][k]), w2h = _mm512_set1_epi32((int)w[2][k + 4]);
            ae2 = _mm512_dpbusd_epi32(ae2, w2l, elo); ae2 = _mm512_dpbusd_epi32(ae2, w2h, ehi);
            ao2 = _mm512_dpbusd_epi32(ao2, w2l, olo); ao2 = _mm512_dpbusd_epi32(ao2, w2h, ohi);
        }
    }
    _mm512_store_si512(dst[0] + 0, ae0); _mm512_store_si512(dst[0] + 16, ao0);
    if (nb >= 2) { _mm512_store_si512(dst[1] + 0, ae1); _mm512_store_si512(dst[1] + 16, ao1); }
    if (nb >= 3) { _mm512_store_si512(dst[2] + 0, ae2); _mm512_store_si512(dst[2] + 16, ao2); }
}

/* General 1..4Q AVX-512 all-integer page loop supporting both trailing non-4Q tiles
 * (`tau_idx28 == INT32_MIN`) and BLASST dynamic block pruning (`tau_idx28 > INT32_MIN`).
 * When seeded for BLASST Split-KV, initialize `state[q]` via `i32_update_row(&state[q], seed_peak)`
 * before calling (`state[q].den` remains `0` until an unpruned block contributes mass). */
LUT_KV_TARGET_AVX512 __attribute__((noinline))
static void i32_avx512_pages_nq(const lut_k_page64_t *k_pool,
                                const lut_v_page64_t *v_pool,
                                const int32_t *table,
                                const prepared_q_t *pq,
                                int nq,
                                int start,
                                int end,
                                int32_t tau_idx28,
                                lut_i32_row_t *state) {
    const __m512i lut_lo  = _mm512_load_si512(g_exp2_mxfp4_lut);
    const __m512i lut_hi  = _mm512_load_si512(g_exp2_mxfp4_lut + 64);
    const __m512i v_table = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)k_lut_s8_twice));
    const int has_tau     = (tau_idx28 > INT32_MIN);

    for (int p = start; p < end; ++p) {
        if (p + 2 < end) {
            int pf_k = table ? (int)table[p + 2] : (p + 2);
            prefetch_k_page_avx512(&k_pool[pf_k]);
        }
        if (!has_tau && p + 1 < end) {
            int pf_v = table ? (int)table[p + 1] : (p + 1);
            prefetch_v_page_avx512(&v_pool[pf_v]);
        }
        int phys = table ? (int)table[p] : p;
        int16_t scores[4][64] __attribute__((aligned(64)));
        if (nq == 4) {
            score_k_page64_4q_idx28_avx512_i32(pq, &k_pool[phys], scores);
        } else if (nq == 3) {
            score_k_page64_3q_idx28_avx512(pq, &k_pool[phys], scores);
        } else if (nq == 2) {
            score_k_page64_2q_idx28_avx512(pq, &k_pool[phys], scores);
        } else {
            __m512i s0, s1;
            score_k_page64_1q_idx28_avx512(pq, &k_pool[phys], &s0, &s1);
            _mm512_store_si512((__m512i *)(scores[0] +  0), s0);
            _mm512_store_si512((__m512i *)(scores[0] + 32), s1);
        }

        __m512i s_vec[4][2];
        int16_t peaks[4][2];
        int page_active[4] = {1, 1, 1, 1};
        int any_page = 0;
        for (int q = 0; q < nq; ++q) {
            s_vec[q][0] = _mm512_load_si512(&scores[q][0]);
            s_vec[q][1] = _mm512_load_si512(&scores[q][32]);
            peaks[q][0] = hmax_epi16_512(s_vec[q][0]);
            peaks[q][1] = hmax_epi16_512(s_vec[q][1]);
            if (has_tau) {
                int16_t pmax = (peaks[q][1] > peaks[q][0]) ? peaks[q][1] : peaks[q][0];
                if (state[q].peak != INT16_MIN && ((int32_t)pmax - (int32_t)state[q].peak) < tau_idx28) {
                    page_active[q] = 0;
                } else {
                    any_page = 1;
                }
            } else {
                any_page = 1;
            }
        }
        if (!any_page) continue;

        const lut_v_page64_t *v = &v_pool[phys];
        for (int sub = 0; sub < 2; ++sub) {
            __m512i u_cand[4];
            int     ep_cand[4];
            int16_t bias_cand[4];
            int     q_cand[4];
            int     nc = 0;
            for (int q = 0; q < nq; ++q) {
                if (!page_active[q]) continue;
                int16_t pk = peaks[q][sub];
                if (has_tau && state[q].peak != INT16_MIN && pk <= state[q].peak &&
                    ((int32_t)pk - (int32_t)state[q].peak) < tau_idx28) {
                    continue;
                }
                int ep = i32_update_row(&state[q], pk);
                u_cand[nc]    = _mm512_subs_epi16(s_vec[q][sub], _mm512_set1_epi16((int16_t)state[q].peak));
                ep_cand[nc]   = ep;
                bias_cand[nc] = (int16_t)(28 * ep - 58);
                q_cand[nc]    = q;
                ++nc;
            }
            if (nc == 0) continue;

            __m512i u_act[4];
            int     act_q[4];
            int     na = 0;
            int     ci = 0;
            for (; ci + 1 < nc; ci += 2) {
                int s0 = 0, s1 = 0;
                encode_64_denom_sums_idx28_avx512(
                    u_cand[ci + 0], bias_cand[ci + 0], ~0u,
                    u_cand[ci + 1], bias_cand[ci + 1], ~0u,
                    lut_lo, lut_hi, &s0, &s1);
                if (s0 > 0) {
                    int q0 = q_cand[ci + 0];
                    i32_add_mass(&state[q0], s0, ep_cand[ci + 0]);
                    u_act[na]   = u_cand[ci + 0];
                    act_q[na++] = q0;
                }
                if (s1 > 0) {
                    int q1 = q_cand[ci + 1];
                    i32_add_mass(&state[q1], s1, ep_cand[ci + 1]);
                    u_act[na]   = u_cand[ci + 1];
                    act_q[na++] = q1;
                }
            }
            if (ci < nc) {
                int s0 = encode_32_denom_sum_idx28_avx512(u_cand[ci], bias_cand[ci], ~0u, lut_lo, lut_hi);
                if (s0 > 0) {
                    int q0 = q_cand[ci];
                    i32_add_mass(&state[q0], s0, ep_cand[ci]);
                    u_act[na]   = u_cand[ci];
                    act_q[na++] = q0;
                }
            }
            if (na == 0) continue;

            for (int b = 0; b < 4; ++b) {
                __m256i raw = _mm256_loadu_si256((const __m256i *)v->exp[sub][b]);
                __mmask32 nz = _mm256_cmpneq_epu8_mask(raw, _mm256_setzero_si256());
                if (!nz) continue;

                __m512i ev = _mm512_mullo_epi16(
                    _mm512_sub_epi16(_mm512_cvtepu8_epi16(raw), _mm512_set1_epi16(127)),
                    _mm512_set1_epi16(28));

                __m512i  ut_arr[4];
                int      et_arr[4];
                int16_t  b_arr[4];
                uint32_t w[4][8] __attribute__((aligned(64)));
                int32_t *dst[4];
                for (int ai = 0; ai < na; ++ai) {
                    __m512i sum = _mm512_max_epi16(_mm512_adds_epi16(u_act[ai], ev),
                                                   _mm512_set1_epi16(-32767));
                    __m512i r   = _mm512_mask_mov_epi16(_mm512_set1_epi16(INT16_MIN), nz, sum);
                    ut_arr[ai]  = r;
                    et_arr[ai]  = floor_exp_idx28((int32_t)hmax_epi16_512(r));
                    b_arr[ai]   = (int16_t)(28 * et_arr[ai] - 58);
                }
                int ai = 0;
                for (; ai + 1 < na; ai += 2) {
                    encode_64_mxfp4_weights_idx28_avx512(
                        ut_arr[ai + 0], b_arr[ai + 0], nz,
                        ut_arr[ai + 1], b_arr[ai + 1], nz,
                        lut_lo, lut_hi, (uint8_t *)w[ai]);
                }
                if (ai < na) {
                    encode_32_mxfp4_weights_idx28_avx512(
                        ut_arr[ai], b_arr[ai], nz, lut_lo, lut_hi, (uint8_t *)w[ai]);
                }
                for (int k = 0; k < na; ++k) {
                    dst[k] = i32_get_bin(&state[act_q[k]], b, et_arr[k]);
                }
                i32_avx512_dot_pair32_nb(v->qs[sub][2 * b], v->qs[sub][2 * b + 1], v_table, w, dst, na);
            }
        }
    }
    _mm256_zeroupper();
}
#endif

static void i32_dispatch_4q_pages(const lut_k_page64_t *k_pool,
                                  const lut_v_page64_t *v_pool,
                                  const int32_t *table,
                                  const prepared_q_t pq[4],
                                  int start,
                                  int end,
                                  lut_i32_row_t state[4]) {
    if (start >= end) return;
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR) {
#if LUT_KV_AVX512_BUILD
        if (lut_kv_has_avx512()) {
            if (table) i32_avx512_pages_paged(k_pool, v_pool, table, pq, start, end, state);
            else       i32_avx512_pages_contig(k_pool, v_pool, pq, start, end, state);
            return;
        }
#elif LUT_KV_NEON_BUILD
#if LUT_KV_SME2_BUILD
        {
            int sme_lease = 0;
            if (i32_try_acquire_sme2(4, end - start, INT32_MIN, pq[0].v_sme2_layout != 0, &sme_lease)) {
                i32_sme2_pages_nq(k_pool, v_pool, table, pq, 4, start, end, INT32_MIN, state);
                i32_release_sme2(sme_lease);
                return;
            }
        }
#endif
        if (lut_kv_has_neon_dotprod()) {
            if (table) i32_neon_pages_paged(k_pool, v_pool, table, pq, start, end, state);
            else       i32_neon_pages_contig(k_pool, v_pool, pq, start, end, state);
            return;
        }
#endif
    }
    i32_scalar_pages_nq(k_pool, v_pool, table, pq, 4, start, end, state);
}

int lut_kv_attention_i32_4q_range(const lut_kv_cache_t * LUT_KV_RESTRICT cache,
                                  const lut_kv_prepared_q_t pq[4],
                                  int p_start,
                                  int p_end,
                                  lut_kv_i32_partial_t parts[4]) {
    if (!cache || !pq || !parts || !cache->k_pages || !cache->v_pages ||
        !cache->qk_i32 || cache->k_bits != LUT_KV_K_BITS_NF2 ||
        (cache->k_sink_len > 0 && p_start == 0) ||
        p_start < 0 || p_end <= p_start ||
        p_end > cache->l_kv / LUT_KV_PAGE_TOKENS ||
        p_end > cache->num_full_k_pages ||
        p_end > cache->num_full_v_pages ||
        p_end - p_start > LUT_KV_I32_MAX_PAGES) {
        return -1;
    }
    init_static_tables();
    static LUT_KV_I32_TLS lut_i32_row_t state[4];
    for (int q = 0; q < 4; ++q) {
        if (pq[q].qk_i32_shift <= 0 || pq[q].qk_i32_shift > 24) return -1;
        i32_row_init(&state[q]);
    }
    i32_dispatch_4q_pages(cache->k_pages, cache->v_pages, NULL, pq, p_start, p_end, state);
    for (int q = 0; q < 4; ++q) {
        i32_export(&state[q], &parts[q], p_end - p_start);
    }
    return 0;
}

static int decode_i32_allint_cache(const lut_kv_cache_t * LUT_KV_RESTRICT cache,
                                   const float * LUT_KV_RESTRICT q_in,
                                   int n_q,
                                   float scale,
                                   float * LUT_KV_RESTRICT out) {
    int total_pages = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    if (total_pages <= 0 || total_pages > LUT_KV_I32_MAX_PAGES ||
        total_pages > cache->num_full_k_pages) {
        return -1;
    }
    int full_pages = cache->l_kv / LUT_KV_PAGE_TOKENS;
    int tail_cnt   = cache->l_kv % LUT_KV_PAGE_TOKENS;

    int q_base = 0;
#if LUT_KV_NEON_BUILD && LUT_KV_SME2_BUILD
    while (full_pages > 0 && q_base < n_q) {
        int tile_nq = (n_q - q_base < LUT_KV_SME2_Q_TILE) ? (n_q - q_base) : LUT_KV_SME2_Q_TILE;
        int sme_lease = 0;
        if (!i32_try_acquire_sme2(tile_nq, full_pages, INT32_MIN, cache->v_sme2_layout != 0, &sme_lease)) break;
        prepared_q_t pq[LUT_KV_SME2_Q_TILE];
        static LUT_KV_SME2_TLS lut_i32_row_t state[LUT_KV_SME2_Q_TILE];
        for (int q = 0; q < tile_nq; ++q) {
            if (prepare_query_lut(cache, q_in + (size_t)(q_base + q) * LUT_KV_D_HEAD, scale, &pq[q])) {
                i32_release_sme2(sme_lease);
                return -1;
            }
            i32_row_init(&state[q]);
        }
        i32_sme2_pages_nq(cache->k_pages, cache->v_pages, NULL, pq, tile_nq,
                          0, full_pages, INT32_MIN, state);
        i32_release_sme2(sme_lease);
        if (tail_cnt > 0) {
            for (int tq = 0; tq < tile_nq; tq += 4) {
                int sub_nq = (tile_nq - tq < 4) ? (tile_nq - tq) : 4;
                i32_eval_page_scalar_nq(&cache->k_pages[full_pages], &cache->v_pages[full_pages],
                                        pq + tq, sub_nq, tail_cnt, state + tq);
            }
        }
        for (int q = 0; q < tile_nq; ++q) {
            lut_kv_i32_partial_t part;
            i32_export(&state[q], &part, total_pages);
            if (lut_kv_i32_finalize(&part, 1, out + (size_t)(q_base + q) * LUT_KV_D_HEAD)) {
                return -1;
            }
        }
        q_base += tile_nq;
    }
#endif
    for (; q_base + 4 <= n_q; q_base += 4) {
        prepared_q_t pq[4];
        static LUT_KV_I32_TLS lut_i32_row_t state[4];
        for (int q = 0; q < 4; ++q) {
            if (prepare_query_lut(cache, q_in + (size_t)(q_base + q) * LUT_KV_D_HEAD, scale, &pq[q])) {
                return -1;
            }
            i32_row_init(&state[q]);
        }
        if (full_pages > 0) {
            i32_dispatch_4q_pages(cache->k_pages, cache->v_pages, NULL, pq, 0, full_pages, state);
        }
        if (tail_cnt > 0) {
            i32_eval_page_scalar_nq(&cache->k_pages[full_pages], &cache->v_pages[full_pages],
                                    pq, 4, tail_cnt, state);
        }
        for (int q = 0; q < 4; ++q) {
            lut_kv_i32_partial_t part;
            i32_export(&state[q], &part, total_pages);
            if (lut_kv_i32_finalize(&part, 1, out + (size_t)(q_base + q) * LUT_KV_D_HEAD)) {
                return -1;
            }
        }
    }

    int rem = n_q - q_base;
    if (rem > 0) {
        prepared_q_t pq[3];
        static LUT_KV_I32_TLS lut_i32_row_t state[3];
        for (int q = 0; q < rem; ++q) {
            if (prepare_query_lut(cache, q_in + (size_t)(q_base + q) * LUT_KV_D_HEAD, scale, &pq[q])) {
                return -1;
            }
            i32_row_init(&state[q]);
        }
        if (full_pages > 0) {
#if LUT_KV_AVX512_BUILD
            if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) {
                i32_avx512_pages_nq(cache->k_pages, cache->v_pages, NULL, pq, rem, 0, full_pages,
                                    INT32_MIN, state);
            } else {
                i32_scalar_pages_nq(cache->k_pages, cache->v_pages, NULL, pq, rem, 0, full_pages, state);
            }
#elif LUT_KV_NEON_BUILD
            if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_neon_dotprod()) {
                i32_neon_pages_nq(cache->k_pages, cache->v_pages, NULL, pq, rem, 0, full_pages,
                                  INT32_MIN, state);
            } else {
                i32_scalar_pages_nq(cache->k_pages, cache->v_pages, NULL, pq, rem, 0, full_pages, state);
            }
#else
            i32_scalar_pages_nq(cache->k_pages, cache->v_pages, NULL, pq, rem, 0, full_pages, state);
#endif
        }
        if (tail_cnt > 0) {
            i32_eval_page_scalar_nq(&cache->k_pages[full_pages], &cache->v_pages[full_pages],
                                    pq, rem, tail_cnt, state);
        }
        for (int q = 0; q < rem; ++q) {
            lut_kv_i32_partial_t part;
            i32_export(&state[q], &part, total_pages);
            if (lut_kv_i32_finalize(&part, 1, out + (size_t)(q_base + q) * LUT_KV_D_HEAD)) {
                return -1;
            }
        }
    }
    return 0;
}

static void i32_paged_range_tiles(const lut_k_page64_t *k_pool,
                                  const lut_v_page64_t *v_pool,
                                  const int32_t *page_table,
                                  const prepared_q_t *pq_arr,
                                  int n_q,
                                  int first_full,
                                  int full_end,
                                  float tau_log2,
                                  lut_kv_partial_t *parts) {
    const int32_t tau_idx28 = blasst_tau_to_idx28(tau_log2);
    int qb = 0;
#if LUT_KV_NEON_BUILD && LUT_KV_SME2_BUILD
    while (qb < n_q) {
        int tile_nq = (n_q - qb < LUT_KV_SME2_Q_TILE) ? (n_q - qb) : LUT_KV_SME2_Q_TILE;
        int sme_lease = 0;
        if (!i32_try_acquire_sme2(tile_nq, full_end - first_full, tau_idx28, pq_arr[qb].v_sme2_layout != 0, &sme_lease)) break;
        static LUT_KV_SME2_TLS lut_i32_row_t state[LUT_KV_SME2_Q_TILE];
        for (int q = 0; q < tile_nq; ++q) {
            i32_row_init(&state[q]);
            if (tau_idx28 > INT32_MIN && parts[qb + q].row_max > -INFINITY) {
                (void)i32_update_row(&state[q], float_idx28_to_i16_sat(parts[qb + q].row_max * 28.0f));
            }
        }
        i32_sme2_pages_nq(k_pool, v_pool, page_table, pq_arr + qb, tile_nq,
                          first_full, full_end, tau_idx28, state);
        i32_release_sme2(sme_lease);
        for (int q = 0; q < tile_nq; ++q) {
            i32_merge_into_fp_partial(&state[q], &parts[qb + q]);
        }
        qb += tile_nq;
    }
#endif
    if (n_q - qb >= 8) {
        /* Multi-4Q L1D-blocked sweep (`16` pages = `110 KiB < 128 KiB` L1D): keeps K & V pages
         * hot in L1D across all sibling 4Q groups (`e.g. GQA = 16`), cutting DRAM reads by 4x. */
        int n_groups4 = (n_q - qb) >> 2;
        if (n_groups4 > 16) n_groups4 = 16;
        static LUT_KV_I32_TLS lut_i32_row_t state_grp[16][4];
        for (int g = 0; g < n_groups4; ++g) {
            for (int q = 0; q < 4; ++q) {
                i32_row_init(&state_grp[g][q]);
                if (tau_idx28 > INT32_MIN && parts[qb + 4 * g + q].row_max > -INFINITY) {
                    (void)i32_update_row(&state_grp[g][q],
                                         float_idx28_to_i16_sat(parts[qb + 4 * g + q].row_max * 28.0f));
                }
            }
        }
        for (int p0 = first_full; p0 < full_end; p0 += 16) {
            int p1 = (full_end - p0 < 16) ? full_end : (p0 + 16);
            for (int g = 0; g < n_groups4; ++g) {
                const prepared_q_t *pq_g = pq_arr + qb + 4 * g;
                if (tau_idx28 == INT32_MIN) {
#if LUT_KV_AVX512_BUILD
                    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) {
                        if (page_table) i32_avx512_pages_paged(k_pool, v_pool, page_table, pq_g, p0, p1, state_grp[g]);
                        else            i32_avx512_pages_contig(k_pool, v_pool, pq_g, p0, p1, state_grp[g]);
                    } else {
                        i32_scalar_pages_nq(k_pool, v_pool, page_table, pq_g, 4, p0, p1, state_grp[g]);
                    }
#elif LUT_KV_NEON_BUILD
                    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_neon_dotprod()) {
                        if (page_table) i32_neon_pages_paged(k_pool, v_pool, page_table, pq_g, p0, p1, state_grp[g]);
                        else            i32_neon_pages_contig(k_pool, v_pool, pq_g, p0, p1, state_grp[g]);
                    } else {
                        i32_scalar_pages_nq(k_pool, v_pool, page_table, pq_g, 4, p0, p1, state_grp[g]);
                    }
#else
                    i32_scalar_pages_nq(k_pool, v_pool, page_table, pq_g, 4, p0, p1, state_grp[g]);
#endif
                } else {
#if LUT_KV_AVX512_BUILD
                    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) {
                        i32_avx512_pages_nq(k_pool, v_pool, page_table, pq_g, 4, p0, p1, tau_idx28, state_grp[g]);
                    }
#elif LUT_KV_NEON_BUILD
                    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_neon_dotprod()) {
                        i32_neon_pages_nq(k_pool, v_pool, page_table, pq_g, 4, p0, p1, tau_idx28, state_grp[g]);
                    }
#endif
                }
            }
        }
        for (int g = 0; g < n_groups4; ++g) {
            for (int q = 0; q < 4; ++q) {
                i32_merge_into_fp_partial(&state_grp[g][q], &parts[qb + 4 * g + q]);
            }
        }
        qb += 4 * n_groups4;
    }
    for (; qb + 4 <= n_q; qb += 4) {
        static LUT_KV_I32_TLS lut_i32_row_t state[4];
        for (int q = 0; q < 4; ++q) i32_row_init(&state[q]);
        if (tau_idx28 == INT32_MIN) {
            i32_dispatch_4q_pages(k_pool, v_pool, page_table, pq_arr + qb, first_full, full_end, state);
        } else {
#if LUT_KV_AVX512_BUILD
            if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) {
                for (int q = 0; q < 4; ++q) {
                    if (parts[qb + q].row_max > -INFINITY) {
                        (void)i32_update_row(&state[q], float_idx28_to_i16_sat(parts[qb + q].row_max * 28.0f));
                    }
                }
                i32_avx512_pages_nq(k_pool, v_pool, page_table, pq_arr + qb, 4,
                                    first_full, full_end, tau_idx28, state);
            }
#elif LUT_KV_NEON_BUILD
            if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_neon_dotprod()) {
                for (int q = 0; q < 4; ++q) {
                    if (parts[qb + q].row_max > -INFINITY) {
                        (void)i32_update_row(&state[q], float_idx28_to_i16_sat(parts[qb + q].row_max * 28.0f));
                    }
                }
                i32_neon_pages_nq(k_pool, v_pool, page_table, pq_arr + qb, 4,
                                  first_full, full_end, tau_idx28, state);
            }
#endif
        }
        for (int q = 0; q < 4; ++q) {
            i32_merge_into_fp_partial(&state[q], &parts[qb + q]);
        }
    }
#if LUT_KV_AVX512_BUILD
    {
        int rem = n_q - qb;
        if (rem > 0 && get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) {
            static LUT_KV_I32_TLS lut_i32_row_t state[3];
            for (int q = 0; q < rem; ++q) {
                i32_row_init(&state[q]);
                if (tau_idx28 > INT32_MIN && parts[qb + q].row_max > -INFINITY) {
                    (void)i32_update_row(&state[q], float_idx28_to_i16_sat(parts[qb + q].row_max * 28.0f));
                }
            }
            i32_avx512_pages_nq(k_pool, v_pool, page_table, pq_arr + qb, rem,
                                first_full, full_end, tau_idx28, state);
            for (int q = 0; q < rem; ++q) {
                i32_merge_into_fp_partial(&state[q], &parts[qb + q]);
            }
        }
    }
#elif LUT_KV_NEON_BUILD
    {
        int rem = n_q - qb;
        if (rem > 0 && get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_neon_dotprod()) {
            static LUT_KV_I32_TLS lut_i32_row_t state[3];
            for (int q = 0; q < rem; ++q) {
                i32_row_init(&state[q]);
                if (tau_idx28 > INT32_MIN && parts[qb + q].row_max > -INFINITY) {
                    (void)i32_update_row(&state[q], float_idx28_to_i16_sat(parts[qb + q].row_max * 28.0f));
                }
            }
            i32_neon_pages_nq(k_pool, v_pool, page_table, pq_arr + qb, rem,
                              first_full, full_end, tau_idx28, state);
            for (int q = 0; q < rem; ++q) {
                i32_merge_into_fp_partial(&state[q], &parts[qb + q]);
            }
        }
    }
#endif
}
