/* Linux AArch64 page kernels. All functions that use the optional ISA are
 * target-specific so the public dispatcher and C reference can use Armv8-A. */

typedef struct {
    const lut_k_page64_t *k;
    const lut_v_page64_t *v;
    const int32_t *table;
    const float *k_sink;
    const float *k_tail;
    int sink_len;
    int packed_pages;
    int tokens;                 /* zero for a range containing only full pages */
} neon_page_source_t;

typedef struct {
    uint8x16x4_t lo;
    uint8x16x4_t hi;
} neon_exp_table_t;

#define NEON_INLINE static inline LUT_KV_TARGET_NEON __attribute__((always_inline))

NEON_INLINE uint8x16_t neon_lut_sum(uint8x16_t codes, uint8x16_t lut) {
    uint8x16_t lo = vqtbl1q_u8(lut, vandq_u8(codes, vdupq_n_u8(15)));
    uint8x16_t hi = vqtbl1q_u8(lut, vshrq_n_u8(codes, 4));
    return vaddq_u8(lo, vshlq_n_u8(hi, 1));  /* maximum 84 + 2*84 = 252 */
}

NEON_INLINE void neon_scale_scores(float32x4_t dst[2], uint16x8_t sum,
                                    const uint16_t *scales, float qscale) {
    int16x8_t z = vreinterpretq_s16_u16(vsubq_u16(sum, vdupq_n_u16(1008)));
    float16x8_t hs = vreinterpretq_f16_u16(vld1q_u16(scales));
    float32x4_t z0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(z)));
    float32x4_t z1 = vcvtq_f32_s32(vmovl_high_s16(z));
    /* A single ULP can select a different softmax code. Round the product
     * before adding it, as in the ARM scalar scorer. The register barriers
     * prevent contraction and emit no instructions. */
    float32x4_t product0 = vmulq_f32(z0, vmulq_n_f32(vcvt_f32_f16(vget_low_f16(hs)), qscale));
    __asm__("" : "+w"(product0));
    dst[0] = vaddq_f32(dst[0], product0);
    float32x4_t product1 = vmulq_f32(z1, vmulq_n_f32(vcvt_f32_f16(vget_high_f16(hs)), qscale));
    __asm__("" : "+w"(product1));
    dst[1] = vaddq_f32(dst[1], product1);
}

LUT_KV_TARGET_NEON
static void neon_score_page(const prepared_q_t *pq, const lut_k_page64_t *kp, float scores[64]) {
    for (int t = 0; t < 32; t += 16) {
        float32x4_t even[4] = {0}, odd[4] = {0};
        for (int b = 0; b < 4; ++b) {
            uint16x8_t e0 = vdupq_n_u16(0), e1 = e0, o0 = e0, o1 = e0;
            for (int sg = 0; sg < 8; ++sg) {
                uint8x16x2_t codes = vld2q_u8(&kp->codes[b][sg][2*t]);
                uint8x16_t lut = vld1q_u8(pq->lut_u8[b][sg]);
                uint8x16_t u = neon_lut_sum(codes.val[0], lut);
                uint8x16_t v = neon_lut_sum(codes.val[1], lut);
                e0 = vaddw_u8(e0, vget_low_u8(u));
                e1 = vaddw_high_u8(e1, u);
                o0 = vaddw_u8(o0, vget_low_u8(v));
                o1 = vaddw_high_u8(o1, v);
            }
            const uint16_t *hs = &kp->half_scales[b][t];
            float ls = pq->lut_scale_log2[b];
            neon_scale_scores(even, e0, hs, ls);
            neon_scale_scores(even + 2, e1, hs + 8, ls);
            neon_scale_scores(odd, o0, hs + 32, ls);
            neon_scale_scores(odd + 2, o1, hs + 40, ls);
        }
        for (int i = 0; i < 4; ++i) {
            vst1q_f32(scores + t + 4*i, even[i]);
            vst1q_f32(scores + t + 32 + 4*i, odd[i]);
        }
    }
}

NEON_INLINE uint16x4_t neon_exp_indices(float32x4_t x) {
    float32x4_t index = vfmaq_n_f32(vdupq_n_f32(58.0f), x, 28.0f);
    return vqmovun_s32(vcvtnq_s32_f32(index));
}

/* Invalid scores are -infinity. Saturating conversion maps them to index 0,
 * whose table entry is zero. UE8M0 zeroes use the same mask in the numerator. */
NEON_INLINE uint8x16_t neon_weights16(const neon_exp_table_t *lut,
                                      const float32x4_t x[4], float bias) {
    uint16x4_t i0 = neon_exp_indices(vsubq_f32(x[0], vdupq_n_f32(bias)));
    uint16x4_t i1 = neon_exp_indices(vsubq_f32(x[1], vdupq_n_f32(bias)));
    uint16x4_t i2 = neon_exp_indices(vsubq_f32(x[2], vdupq_n_f32(bias)));
    uint16x4_t i3 = neon_exp_indices(vsubq_f32(x[3], vdupq_n_f32(bias)));
    uint8x16_t idx = vcombine_u8(vqmovn_u16(vcombine_u16(i0,i1)), vqmovn_u16(vcombine_u16(i2,i3)));
    idx = vminq_u8(idx, vdupq_n_u8(127));
    return vqtbx4q_u8(vqtbl4q_u8(lut->lo, idx), lut->hi, vsubq_u8(idx, vdupq_n_u8(64)));
}

NEON_INLINE float32x4_t neon_add_exponent(float32x4_t score, uint32x4_t exp, float row_max) {
    int32x4_t offset = vsubq_s32(vreinterpretq_s32_u32(exp), vdupq_n_s32(127));
    float32x4_t adjusted = vaddq_f32(vsubq_f32(score, vdupq_n_f32(row_max)), vcvtq_f32_s32(offset));
    return vbslq_f32(vceqq_u32(exp, vdupq_n_u32(0)), vdupq_n_f32(-INFINITY), adjusted);
}

/* Clang 14 hides the lane intrinsic when the translation unit targets
 * baseline Armv8-A, even inside a DotProd target function. */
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
        /* SDOT lane is an immediate. The two nibbles hold tokens 16 apart. */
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
#undef NEON_SDOT

LUT_KV_TARGET_NEON
static void neon_eval_sub(const float scores[32], float peak, const lut_v_page64_t *vp,
                          int sub, const neon_exp_table_t *lut, lut_kv_partial_t *part) {
    float32x4_t s[8];
    for (int i = 0; i < 8; ++i) s[i] = vld1q_f32(scores + 4*i);
    int e_p = floor_exp_mxfp4(peak - part->row_max);
    float bias = part->row_max + (float)e_p;
    uint8x16_t w0 = neon_weights16(lut, s, bias);
    uint8x16_t w1 = neon_weights16(lut, s + 4, bias);
    int sum = vaddlvq_u8(vaddq_u8(w0, w1));
    if (!sum) return;
    part->denominator += ldexpf((float)sum, e_p - 1);

    int8x16_t table = vld1q_s8(k_lut_s8_twice);
    for (int b = 0; b < 4; ++b) {
        float32x4_t adjusted[8], vmax = vdupq_n_f32(-INFINITY);
        for (int half = 0; half < 2; ++half) {
            uint8x16_t exps = vld1q_u8(vp->exp[sub][b] + half*16);
            uint16x8_t low = vmovl_u8(vget_low_u8(exps));
            uint16x8_t high = vmovl_high_u8(exps);
            int i = half*4;
            adjusted[i]   = neon_add_exponent(s[i], vmovl_u16(vget_low_u16(low)), part->row_max);
            adjusted[i+1] = neon_add_exponent(s[i+1], vmovl_high_u16(low), part->row_max);
            adjusted[i+2] = neon_add_exponent(s[i+2], vmovl_u16(vget_low_u16(high)), part->row_max);
            adjusted[i+3] = neon_add_exponent(s[i+3], vmovl_high_u16(high), part->row_max);
            vmax = vmaxq_f32(vmax, vmaxq_f32(vmaxq_f32(adjusted[i], adjusted[i+1]),
                                             vmaxq_f32(adjusted[i+2], adjusted[i+3])));
        }
        float p_tilde = vmaxvq_f32(vmax);
        if (!(p_tilde > -1e20f)) continue;
        int e_tb = floor_exp_mxfp4(p_tilde);
        uint8x16_t w_lo = neon_weights16(lut, adjusted, (float)e_tb);
        uint8x16_t w_hi = neon_weights16(lut, adjusted + 4, (float)e_tb);
        if (!vmaxvq_u8(vorrq_u8(w_lo, w_hi))) continue;
        float scale = ldexpf(1.0f, e_tb - 2);
        for (int dp = 2*b; dp < 2*b + 2; ++dp)
            neon_dot_channels(vp->qs[sub][dp], table, vreinterpretq_s8_u8(w_lo),
                              vreinterpretq_s8_u8(w_hi), scale, part->acc + dp*16);
    }
}

NEON_INLINE float neon_max32(const float *scores) {
    float32x4_t m = vld1q_f32(scores);
    for (int t = 4; t < 32; t += 4) m = vmaxq_f32(m, vld1q_f32(scores + t));
    return vmaxvq_f32(m);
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

NEON_INLINE void neon_score_raw_rows(const float *q, const float *raw, int count, float scores[64]) {
    for (int t = 0; t < count; ++t) {
        /* Keep the scalar score summation order near pruning/LUT boundaries. */
        const float *kr = raw + (size_t)t*LUT_KV_D_HEAD;
        float dot = 0.0f;
        for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += q[j] * kr[j];
        scores[t] = dot;
    }
}

NEON_INLINE void neon_accumulate_scores(const float scores[64], int count, const lut_v_page64_t *vp,
                                        const neon_exp_table_t *lut, float tau, lut_kv_partial_t *part,
                                        lut_kv_profile_t *prof) {
    float peaks[2] = {neon_max32(scores), neon_max32(scores + 32)};
    int groups = count > 32 ? 2 : 1;
    if (prof) {
        ++prof->pages_total;
        prof->groups_total += groups;
    }
    if (part->row_max > -INFINITY && fmaxf(peaks[0], peaks[1]) - part->row_max < tau) {
        if (prof) {
            ++prof->pages_skipped;
            prof->groups_skipped += groups;
        }
        return;
    }
    for (int sub = 0; sub < groups; ++sub) {
        float peak = peaks[sub];
        if (peak > part->row_max) {
            neon_update_max(part, peak);
        } else if (peak - part->row_max < tau) {
            if (prof) ++prof->groups_skipped;
            continue;
        }
        neon_eval_sub(scores + sub*32, peak, vp, sub, lut, part);
    }
}

LUT_KV_TARGET_NEON
static void neon_attend_page(const neon_page_source_t *src, int p, const prepared_q_t *pq,
                             const neon_exp_table_t *lut, float tau, lut_kv_partial_t *part,
                             lut_kv_profile_t *prof) {
    int phys = src->table ? src->table[p] : p;
    int count = 64;
    if (src->tokens && src->tokens - 64*p < count) count = src->tokens - 64*p;
    float scores[64];
    const float *raw;
    int raw_count;
    if (p < src->packed_pages) {
        neon_score_page(pq, src->k + phys, scores);
        raw = src->k_sink;
        raw_count = (p == 0 && raw) ? src->sink_len : 0;
    } else {
        raw = src->k_tail + (size_t)(p - src->packed_pages)*64*LUT_KV_D_HEAD;
        raw_count = count;
    }
    neon_score_raw_rows(pq->q_perm, raw, raw_count, scores);
    for (int t = count; t < 64; ++t) scores[t] = -INFINITY;
    neon_accumulate_scores(scores, count, src->v + phys, lut, tau, part, prof);
}

LUT_KV_TARGET_NEON
static float neon_score_sealed(const lut_k_page64_t *kp, const float *sink, int n_sink,
                               const prepared_q_t *pq, float scores[64]) {
    neon_score_page(pq, kp, scores);
    neon_score_raw_rows(pq->q_perm, sink, n_sink, scores);
    return fmaxf(neon_max32(scores), neon_max32(scores + 32));
}

LUT_KV_TARGET_NEON
static void neon_consume_sealed(const lut_v_page64_t *vp, const float scores[64], float tau,
                                lut_kv_partial_t *part, lut_kv_profile_t *prof) {
    const neon_exp_table_t lut = { vld1q_u8_x4(g_exp2_mxfp4_lut),
                                   vld1q_u8_x4(g_exp2_mxfp4_lut + 64) };
    neon_accumulate_scores(scores, 64, vp, &lut, tau, part, prof);
}

LUT_KV_TARGET_NEON
static void neon_page_range(const neon_page_source_t *src, const prepared_q_t *pq, int n_q,
                            int start, int end, float tau, lut_kv_partial_t *parts,
                            lut_kv_profile_t *prof) {
    const neon_exp_table_t lut = { vld1q_u8_x4(g_exp2_mxfp4_lut),
                                   vld1q_u8_x4(g_exp2_mxfp4_lut + 64) };
    if (n_q == 1) {
        for (int p = start; p < end; ++p)
            neon_attend_page(src, p, pq, &lut, tau, parts, prof);
        return;
    }
    for (int sp = start; sp < end;) {
        int next = end - sp < 2 ? end : sp + 2;
        for (int q = 0; q < n_q; ++q)
            for (int p = sp; p < next; ++p)
                neon_attend_page(src, p, pq + q, &lut, tau, parts + q, prof);
        sp = next;
    }
}

LUT_KV_TARGET_NEON
static int decode_neon(const lut_kv_cache_t *cache, const float *q_in, int n_q, float scale,
                       float tau, float *out, lut_kv_profile_t *prof) {
    double start = prof ? now_seconds() : 0.0;
    if (prof) memset(prof, 0, sizeof(*prof));
    const neon_page_source_t src = {
        .k = cache->k_pages, .v = cache->v_pages, .k_sink = cache->k_sink,
        .k_tail = cache->k_tail, .sink_len = cache->k_sink_len,
        .packed_pages = cache->num_full_k_pages, .tokens = cache->l_kv
    };
    int pages = 1 + (cache->l_kv - 1) / 64;
    for (int base = 0; base < n_q;) {
        enum { tile = 8 };
        prepared_q_t pq[tile];
        lut_kv_partial_t parts[tile];
        int nq = n_q - base < tile ? n_q - base : tile;
        for (int q = 0; q < nq; ++q) {
            prepare_query_lut(cache, q_in + (size_t)(base + q)*LUT_KV_D_HEAD, scale, pq + q);
            lut_kv_partial_init(parts + q);
        }
        neon_page_range(&src, pq, nq, 0, pages, tau, parts, prof);
        for (int q = 0; q < nq; ++q) {
            float inv = parts[q].denominator > 0.0f ? 1.0f / parts[q].denominator : 0.0f;
            float *row = out + (size_t)(base + q)*LUT_KV_D_HEAD;
            for (int j = 0; j < LUT_KV_D_HEAD; j += 4)
                vst1q_f32(row + j, vmulq_n_f32(vld1q_f32(parts[q].acc + j), inv));
        }
        base += nq;
    }
    if (prof) prof->total_us = (now_seconds() - start)*1e6;
    return 0;
}

LUT_KV_TARGET_NEON
static void neon_raw_tail(const float *k, const float *v, int count, const prepared_q_t *pq,
                          int n_q, lut_kv_partial_t *parts) {
    for (int q = 0; q < n_q; ++q) {
        lut_kv_partial_t *part = parts + q;
        float scores[64], peak = -INFINITY;
        for (int t = 0; t < count; ++t) {
            const float *row = k + (size_t)t*LUT_KV_D_HEAD;
            float32x4_t sum = vdupq_n_f32(0);
            for (int j = 0; j < LUT_KV_D_HEAD; j += 4)
                sum = vfmaq_f32(sum, vld1q_f32(row + j), vld1q_f32(pq[q].q_perm + j));
            scores[t] = vaddvq_f32(sum);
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

#undef NEON_INLINE
