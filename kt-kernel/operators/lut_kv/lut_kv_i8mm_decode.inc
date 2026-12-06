/* Isolated ARMv8.6-A (`FEAT_I8MM`) multi-query shared-V-unpack microkernel (Stage 2).
 * Leaves the baseline ARMv8.2 path in `lut_kv_neon_decode.inc` completely untouched.
 */

#if defined(__clang__)
#define LUT_KV_TARGET_I8MM __attribute__((target("i8mm,dotprod,fullfp16")))
#else
#define LUT_KV_TARGET_I8MM __attribute__((target("arch=armv8.6-a+i8mm+dotprod+fp16")))
#endif

#define I8MM_INLINE static inline LUT_KV_TARGET_I8MM __attribute__((always_inline))

enum { LUT_KV_I8MM_Q_TILE = 16 };

/* Unpack a 16-channel x 32-token V panel ONCE and accumulate into `nb` active Q heads
 * in pairs via `vusmmlaq_s32` (32 MACs/instruction, 2x NEON SDOT throughput).
 */
I8MM_INLINE void i8mm_dot_panel16_multiq(const uint8_t qs[4][64],
                                         int8x16_t table,
                                         const uint8x16_t *w_lo,
                                         const uint8x16_t *w_hi,
                                         const float *scales,
                                         float * const *outs,
                                         int nb) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    for (int cg = 0; cg < 4; ++cg) {
        const int off = 16 * cg;
        uint8x16_t b0 = vld1q_u8(qs[0] + off);
        uint8x16_t b1 = vld1q_u8(qs[1] + off);
        uint8x16_t b2 = vld1q_u8(qs[2] + off);
        uint8x16_t b3 = vld1q_u8(qs[3] + off);

        int32x4_t lo0 = vreinterpretq_s32_s8(vqtbl1q_s8(table, vandq_u8(b0, m15)));
        int32x4_t lo1 = vreinterpretq_s32_s8(vqtbl1q_s8(table, vandq_u8(b1, m15)));
        int32x4_t lo2 = vreinterpretq_s32_s8(vqtbl1q_s8(table, vandq_u8(b2, m15)));
        int32x4_t lo3 = vreinterpretq_s32_s8(vqtbl1q_s8(table, vandq_u8(b3, m15)));

        int32x4_t hi0 = vreinterpretq_s32_s8(vqtbl1q_s8(table, vshrq_n_u8(b0, 4)));
        int32x4_t hi1 = vreinterpretq_s32_s8(vqtbl1q_s8(table, vshrq_n_u8(b1, 4)));
        int32x4_t hi2 = vreinterpretq_s32_s8(vqtbl1q_s8(table, vshrq_n_u8(b2, 4)));
        int32x4_t hi3 = vreinterpretq_s32_s8(vqtbl1q_s8(table, vshrq_n_u8(b3, 4)));

        /* Transpose 4x2 int32 blocks into [ch_even: 8 tok, ch_odd: 8 tok] for USMMLA */
        int8x16_t vk0_c01 = vreinterpretq_s8_s32(vzip1q_s32(lo0, lo1));
        int8x16_t vk0_c23 = vreinterpretq_s8_s32(vzip2q_s32(lo0, lo1));
        int8x16_t vk1_c01 = vreinterpretq_s8_s32(vzip1q_s32(lo2, lo3));
        int8x16_t vk1_c23 = vreinterpretq_s8_s32(vzip2q_s32(lo2, lo3));
        int8x16_t vk2_c01 = vreinterpretq_s8_s32(vzip1q_s32(hi0, hi1));
        int8x16_t vk2_c23 = vreinterpretq_s8_s32(vzip2q_s32(hi0, hi1));
        int8x16_t vk3_c01 = vreinterpretq_s8_s32(vzip1q_s32(hi2, hi3));
        int8x16_t vk3_c23 = vreinterpretq_s8_s32(vzip2q_s32(hi2, hi3));

        int qi = 0;
        for (; qi + 1 < nb; qi += 2) {
            uint64x2_t wlo_a = vreinterpretq_u64_u8(w_lo[qi]);
            uint64x2_t wlo_b = vreinterpretq_u64_u8(w_lo[qi + 1]);
            uint64x2_t whi_a = vreinterpretq_u64_u8(w_hi[qi]);
            uint64x2_t whi_b = vreinterpretq_u64_u8(w_hi[qi + 1]);

            uint8x16_t wk0 = vreinterpretq_u8_u64(vzip1q_u64(wlo_a, wlo_b));
            uint8x16_t wk1 = vreinterpretq_u8_u64(vzip2q_u64(wlo_a, wlo_b));
            uint8x16_t wk2 = vreinterpretq_u8_u64(vzip1q_u64(whi_a, whi_b));
            uint8x16_t wk3 = vreinterpretq_u8_u64(vzip2q_u64(whi_a, whi_b));

            int32x4_t acc01 = vusmmlaq_s32(vdupq_n_s32(0), wk0, vk0_c01);
            int32x4_t acc23 = vusmmlaq_s32(vdupq_n_s32(0), wk0, vk0_c23);
            acc01 = vusmmlaq_s32(acc01, wk1, vk1_c01);
            acc23 = vusmmlaq_s32(acc23, wk1, vk1_c23);
            acc01 = vusmmlaq_s32(acc01, wk2, vk2_c01);
            acc23 = vusmmlaq_s32(acc23, wk2, vk2_c23);
            acc01 = vusmmlaq_s32(acc01, wk3, vk3_c01);
            acc23 = vusmmlaq_s32(acc23, wk3, vk3_c23);

            int32x4_t d0 = vcombine_s32(vget_low_s32(acc01), vget_low_s32(acc23));
            int32x4_t d1 = vcombine_s32(vget_high_s32(acc01), vget_high_s32(acc23));

            float *o0 = outs[qi] + 4 * cg;
            float *o1 = outs[qi + 1] + 4 * cg;
            vst1q_f32(o0, vfmaq_n_f32(vld1q_f32(o0), vcvtq_f32_s32(d0), scales[qi]));
            vst1q_f32(o1, vfmaq_n_f32(vld1q_f32(o1), vcvtq_f32_s32(d1), scales[qi + 1]));
        }

        if (qi < nb) {
            uint64x2_t wlo_a = vreinterpretq_u64_u8(w_lo[qi]);
            uint64x2_t whi_a = vreinterpretq_u64_u8(w_hi[qi]);

            uint8x16_t wk0 = vreinterpretq_u8_u64(vdupq_laneq_u64(wlo_a, 0));
            uint8x16_t wk1 = vreinterpretq_u8_u64(vdupq_laneq_u64(wlo_a, 1));
            uint8x16_t wk2 = vreinterpretq_u8_u64(vdupq_laneq_u64(whi_a, 0));
            uint8x16_t wk3 = vreinterpretq_u8_u64(vdupq_laneq_u64(whi_a, 1));

            int32x4_t acc01 = vusmmlaq_s32(vdupq_n_s32(0), wk0, vk0_c01);
            int32x4_t acc23 = vusmmlaq_s32(vdupq_n_s32(0), wk0, vk0_c23);
            acc01 = vusmmlaq_s32(acc01, wk1, vk1_c01);
            acc23 = vusmmlaq_s32(acc23, wk1, vk1_c23);
            acc01 = vusmmlaq_s32(acc01, wk2, vk2_c01);
            acc23 = vusmmlaq_s32(acc23, wk2, vk2_c23);
            acc01 = vusmmlaq_s32(acc01, wk3, vk3_c01);
            acc23 = vusmmlaq_s32(acc23, wk3, vk3_c23);

            int32x4_t d0 = vcombine_s32(vget_low_s32(acc01), vget_low_s32(acc23));
            float *o0 = outs[qi] + 4 * cg;
            vst1q_f32(o0, vfmaq_n_f32(vld1q_f32(o0), vcvtq_f32_s32(d0), scales[qi]));
        }
    }
}

LUT_KV_TARGET_I8MM
static void i8mm_attend_page_multiq(const neon_page_source_t *src,
                                    int p,
                                    const prepared_q_t *pq,
                                    int nq,
                                    const neon_exp_table_t *lut,
                                    float tau,
                                    lut_kv_partial_t *parts,
                                    lut_kv_profile_t *prof) {
    int phys = src->table ? src->table[p] : p;
    int count = 64;
    if (src->tokens && src->tokens - 64 * p < count) count = src->tokens - 64 * p;
    int groups = count > 32 ? 2 : 1;

    float scores[LUT_KV_I8MM_Q_TILE][64] __attribute__((aligned(64)));
    float peaks[LUT_KV_I8MM_Q_TILE][2];
    int any_page_active = 0;

    const float *raw = (p < src->packed_pages)
                           ? src->k_sink
                           : (src->k_tail + (size_t)(p - src->packed_pages) * 64 * LUT_KV_D_HEAD);
    int raw_count = (p < src->packed_pages)
                        ? ((p == 0 && raw) ? src->sink_len : 0)
                        : count;

    for (int q = 0; q < nq; ++q) {
        if (p < src->packed_pages) {
            neon_score_page(pq + q, src->k + phys, scores[q]);
        }
        for (int t = 0; t < raw_count; ++t) {
            const float *kr = raw + (size_t)t * LUT_KV_D_HEAD;
            float dot = 0.0f;
            for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq[q].q_raw_scaled[j] * kr[j];
            scores[q][t] = dot - pq[q].q_mu_log2;
        }
        for (int t = count; t < 64; ++t) scores[q][t] = -INFINITY;

        peaks[q][0] = neon_max32(scores[q]);
        peaks[q][1] = neon_max32(scores[q] + 32);

        if (prof) {
            ++prof->pages_total;
            prof->groups_total += (uint64_t)groups;
        }
        if (parts[q].row_max > -INFINITY && fmaxf(peaks[q][0], peaks[q][1]) - parts[q].row_max < tau) {
            if (prof) {
                ++prof->pages_skipped;
                prof->groups_skipped += (uint64_t)groups;
            }
            peaks[q][0] = -INFINITY;
            peaks[q][1] = -INFINITY;
        } else {
            any_page_active = 1;
        }
    }

    if (!any_page_active) return;

    const lut_v_page64_t *vp = src->v + phys;
    const int8x16_t v_table = vld1q_s8(k_lut_s8_twice);

    for (int sub = 0; sub < groups; ++sub) {
        int active_qs[LUT_KV_I8MM_Q_TILE];
        float32x4_t s_shifted[LUT_KV_I8MM_Q_TILE][8];
        int na = 0;

        for (int q = 0; q < nq; ++q) {
            float peak = peaks[q][sub];
            if (!(peak > -INFINITY)) continue;

            if (peak > parts[q].row_max) {
                neon_update_max(parts + q, peak);
            } else if (peak - parts[q].row_max < tau) {
                if (prof) ++prof->groups_skipped;
                continue;
            }

            const float *sq = scores[q] + sub * 32;
            float32x4_t sv[8];
            for (int i = 0; i < 8; ++i) sv[i] = vld1q_f32(sq + 4 * i);

            int e_p = floor_exp_mxfp4(peak - parts[q].row_max);
            float bias = parts[q].row_max + (float)e_p;
            uint8x16_t w0 = neon_weights16(lut, sv, bias);
            uint8x16_t w1 = neon_weights16(lut, sv + 4, bias);
            int sum = vaddlvq_u8(vaddq_u8(w0, w1));
            if (!sum) continue;
            parts[q].denominator += ldexpf((float)sum, e_p - 1);

            float32x4_t vrmax = vdupq_n_f32(parts[q].row_max);
            for (int i = 0; i < 8; ++i) s_shifted[na][i] = vsubq_f32(sv[i], vrmax);
            active_qs[na++] = q;
        }

        if (na == 0) continue;

        for (int b = 0; b < 4; ++b) {
            /* Widen UE8M0 V exponents ONCE across all active Q heads */
            float32x4_t ev_vec[8];
            uint32x4_t  zero_mask[8];
            for (int half = 0; half < 2; ++half) {
                uint8x16_t exps = vld1q_u8(vp->exp[sub][b] + half * 16);
                uint16x8_t low  = vmovl_u8(vget_low_u8(exps));
                uint16x8_t high = vmovl_high_u8(exps);
                uint32x4_t u0 = vmovl_u16(vget_low_u16(low));
                uint32x4_t u1 = vmovl_high_u16(low);
                uint32x4_t u2 = vmovl_u16(vget_low_u16(high));
                uint32x4_t u3 = vmovl_high_u16(high);
                int idx = half * 4;
                const int32x4_t c127 = vdupq_n_s32(127);
                const uint32x4_t uz  = vdupq_n_u32(0);
                ev_vec[idx + 0] = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(u0), c127));
                ev_vec[idx + 1] = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(u1), c127));
                ev_vec[idx + 2] = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(u2), c127));
                ev_vec[idx + 3] = vcvtq_f32_s32(vsubq_s32(vreinterpretq_s32_u32(u3), c127));
                zero_mask[idx + 0] = vceqq_u32(u0, uz);
                zero_mask[idx + 1] = vceqq_u32(u1, uz);
                zero_mask[idx + 2] = vceqq_u32(u2, uz);
                zero_mask[idx + 3] = vceqq_u32(u3, uz);
            }

            uint8x16_t w_lo_arr[LUT_KV_I8MM_Q_TILE];
            uint8x16_t w_hi_arr[LUT_KV_I8MM_Q_TILE];
            float      blk_scales[LUT_KV_I8MM_Q_TILE];
            float     *outs_even[LUT_KV_I8MM_Q_TILE];
            float     *outs_odd[LUT_KV_I8MM_Q_TILE];
            int        nb = 0;

            const float32x4_t vninf = vdupq_n_f32(-INFINITY);
            for (int ai = 0; ai < na; ++ai) {
                int q = active_qs[ai];
                float32x4_t adj[8];
                float32x4_t vmax = vninf;
                for (int i = 0; i < 8; ++i) {
                    adj[i] = vbslq_f32(zero_mask[i], vninf, vaddq_f32(s_shifted[ai][i], ev_vec[i]));
                    vmax = vmaxq_f32(vmax, adj[i]);
                }
                float p_tilde = vmaxvq_f32(vmax);
                if (!(p_tilde > -1e20f)) continue;
                int e_tb = floor_exp_mxfp4(p_tilde);
                uint8x16_t wl = neon_weights16(lut, adj, (float)e_tb);
                uint8x16_t wh = neon_weights16(lut, adj + 4, (float)e_tb);
                if (!vmaxvq_u8(vorrq_u8(wl, wh))) continue;

                w_lo_arr[nb]   = wl;
                w_hi_arr[nb]   = wh;
                blk_scales[nb] = ldexpf(1.0f, e_tb - 2);
                outs_even[nb]  = parts[q].acc + (2 * b) * 16;
                outs_odd[nb]   = parts[q].acc + (2 * b + 1) * 16;
                ++nb;
            }

            if (nb == 0) continue;

            i8mm_dot_panel16_multiq(vp->qs[sub][2 * b],     v_table, w_lo_arr, w_hi_arr, blk_scales, outs_even, nb);
            i8mm_dot_panel16_multiq(vp->qs[sub][2 * b + 1], v_table, w_lo_arr, w_hi_arr, blk_scales, outs_odd,  nb);
        }
    }
}

LUT_KV_TARGET_I8MM
static void i8mm_page_range(const neon_page_source_t *src,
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
    const neon_exp_table_t lut = { vld1q_u8_x4(g_exp2_mxfp4_lut),
                                   vld1q_u8_x4(g_exp2_mxfp4_lut + 64) };
    for (int qb = 0; qb < n_q; qb += LUT_KV_I8MM_Q_TILE) {
        int nq = (n_q - qb < LUT_KV_I8MM_Q_TILE) ? (n_q - qb) : LUT_KV_I8MM_Q_TILE;
        for (int p = start; p < end; ++p) {
            i8mm_attend_page_multiq(src, p, pq + qb, nq, &lut, tau, parts + qb, prof);
        }
    }
}

LUT_KV_TARGET_I8MM
static int decode_i8mm(const lut_kv_cache_t *cache,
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
    for (int base = 0; base < n_q; base += LUT_KV_I8MM_Q_TILE) {
        prepared_q_t pq[LUT_KV_I8MM_Q_TILE];
        lut_kv_partial_t parts[LUT_KV_I8MM_Q_TILE];
        int nq = (n_q - base < LUT_KV_I8MM_Q_TILE) ? (n_q - base) : LUT_KV_I8MM_Q_TILE;
        for (int q = 0; q < nq; ++q) {
            prepare_query_lut(cache, q_in + (size_t)(base + q) * LUT_KV_D_HEAD, scale, pq + q);
            lut_kv_partial_init(parts + q);
        }
        i8mm_page_range(&src, pq, nq, 0, pages, tau, parts, prof);
        for (int q = 0; q < nq; ++q) {
            float inv = parts[q].denominator > 0.0f ? (1.0f / parts[q].denominator) : 0.0f;
            float *row = out + (size_t)(base + q) * LUT_KV_D_HEAD;
            for (int j = 0; j < LUT_KV_D_HEAD; j += 4) {
                vst1q_f32(row + j, vmulq_n_f32(vld1q_f32(parts[q].acc + j), inv));
            }
        }
    }
    if (prof) prof->total_us = (now_seconds() - start) * 1e6;
    return 0;
}

#undef I8MM_INLINE
