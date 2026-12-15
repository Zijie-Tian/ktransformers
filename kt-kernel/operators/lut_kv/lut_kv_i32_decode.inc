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
    LUT_KV_I32_PV_BINS   = 8,
    LUT_KV_I32_MAX_PAGES = INT32_MAX / (LUT_KV_PAGE_TOKENS * 144)
};

typedef struct {
    int32_t dot[LUT_KV_I32_PV_BINS][32] __attribute__((aligned(64)));
    int     key[LUT_KV_I32_PV_BINS];
    int64_t combined[32];
    int     exponent;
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

static inline void i32_row_init(lut_i32_row_t *s) {
    s->peak     = INT16_MIN;
    s->exponent = INT_MIN;
    s->phase    = 0u;
    s->den      = 0;
    for (int b = 0; b < 4; ++b) {
        lut_i32_panel_t *p = &s->panel[b];
        for (int i = 0; i < LUT_KV_I32_PV_BINS; ++i) p->key[i] = INT_MIN;
        p->exponent = INT_MIN;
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
        panel->key[slot] = key;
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
        for (int i = 0; i < LUT_KV_I32_PV_BINS; ++i) {
            if (p->key[i] != INT_MIN) {
                i32_merge_bin(p, i);
                p->key[i] = INT_MIN;
            }
        }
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
            for (int i = 0; i < LUT_KV_I32_PV_BINS; ++i) {
                if (p->key[i] == INT_MIN) continue;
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
        } else {
            for (int i = 0; i < LUT_KV_I32_PV_BINS; ++i) {
                if (p->key[i] != INT_MIN) {
                    i32_merge_bin(p, i);
                    p->key[i] = INT_MIN;
                }
            }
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
                            for (int k4 = 0; k4 < 4; ++k4) {
                                uint8_t byte  = qvec[4 * c + k4];
                                int8_t  tv_lo = k_lut_s8_twice[byte & 0x0Fu];
                                int8_t  tv_hi = k_lut_s8_twice[(byte >> 4) & 0x0Fu];
                                acc_i32 += (int32_t)pv_u8[4 * g4 + k4] * (int32_t)tv_lo;
                                acc_i32 += (int32_t)pv_u8[16 + 4 * g4 + k4] * (int32_t)tv_hi;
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
                    dst[q]  = i32_get_bin(&state[q], b, et);
                }
                i32_neon_dot(v->qs[sub][2 * b], v_table, w, dst, 0);
                i32_neon_dot(v->qs[sub][2 * b + 1], v_table, w, dst, 16);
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
                    dst[nb]  = i32_get_bin(&state[q], b, et);
                    ++nb;
                }
                if (nb == 0) continue;
                i32_neon_dot_nb(v->qs[sub][2 * b],     v_table, w_lo, w_hi, dst, nb, 0);
                i32_neon_dot_nb(v->qs[sub][2 * b + 1], v_table, w_lo, w_hi, dst, nb, 16);
            }
        }
    }
}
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
    lut_i32_row_t state[4];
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
    for (; q_base + 4 <= n_q; q_base += 4) {
        prepared_q_t pq[4];
        lut_i32_row_t state[4];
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
        lut_i32_row_t state[3];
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
    for (; qb + 4 <= n_q; qb += 4) {
        lut_i32_row_t state[4];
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
            lut_i32_row_t state[3];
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
            lut_i32_row_t state[3];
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
