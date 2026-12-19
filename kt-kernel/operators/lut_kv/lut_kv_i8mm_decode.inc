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
static void i8mm_attend_page_multiq_idx28(const neon_page_source_t *src,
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

    int16_t scores[LUT_KV_I8MM_Q_TILE][64] __attribute__((aligned(64)));
    int16_t peaks[LUT_KV_I8MM_Q_TILE][2];
    int     page_active[LUT_KV_I8MM_Q_TILE];
    int     any_page_active = 0;

    if (p < src->packed_pages) {
        int q = 0;
        if (src->k_bits == LUT_KV_K_BITS_NF1) {
            const lut_k_nf1_page64_t *kp1 = src->k_nf1 + phys;
            for (; q + 2 <= nq; q += 2) {
                neon_score_page_2q_nf1_idx28(pq + q, kp1, scores[q], scores[q + 1]);
            }
            for (; q < nq; ++q) {
                neon_score_page_nf1_idx28(pq + q, kp1, scores[q]);
            }
        } else {
            const lut_k_page64_t *kp2 = src->k + phys;
            for (; q + 2 <= nq; q += 2) {
                neon_score_page_2q_idx28(pq + q, kp2, scores[q], scores[q + 1]);
            }
            for (; q < nq; ++q) {
                neon_score_page_idx28(pq + q, kp2, scores[q]);
            }
        }
    }

    const float *raw = (p < src->packed_pages)
                           ? src->k_sink
                           : (src->k_tail + (size_t)(p - src->packed_pages) * 64 * LUT_KV_D_HEAD);
    int raw_count = (p < src->packed_pages)
                        ? ((p == 0 && raw) ? (src->sink_len < count ? src->sink_len : count) : 0)
                        : count;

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

        int       active_qs[LUT_KV_I8MM_Q_TILE];
        int16x8_t s_shifted[LUT_KV_I8MM_Q_TILE][4];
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
            const int16x8_t vrmax = vdupq_n_s16(rmax_i16[q]);
            int16x8_t u0 = vqsubq_s16(vld1q_s16(sq +  0), vrmax);
            int16x8_t u1 = vqsubq_s16(vld1q_s16(sq +  8), vrmax);
            int16x8_t u2 = vqsubq_s16(vld1q_s16(sq + 16), vrmax);
            int16x8_t u3 = vqsubq_s16(vld1q_s16(sq + 24), vrmax);

            int e_p = floor_exp_idx28((int32_t)peak - (int32_t)rmax_i16[q]);
            int16_t bias_p = (int16_t)(28 * e_p - 58);
            uint8x16_t w0 = neon_weights16_idx28(lut, u0, u1, bias_p, valid_lo);
            uint8x16_t w1 = neon_weights16_idx28(lut, u2, u3, bias_p, valid_hi);
            int sum = (int)vaddlvq_u8(vaddq_u8(w0, w1));
            if (!sum) continue;
            parts[q].denominator += fast_ldexp_sum_f32(sum, e_p - 1);

            s_shifted[na][0] = u0;
            s_shifted[na][1] = u1;
            s_shifted[na][2] = u2;
            s_shifted[na][3] = u3;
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

            uint8x16_t w_lo_arr[LUT_KV_I8MM_Q_TILE];
            uint8x16_t w_hi_arr[LUT_KV_I8MM_Q_TILE];
            float      blk_scales[LUT_KV_I8MM_Q_TILE];
            float     *outs_even[LUT_KV_I8MM_Q_TILE];
            float     *outs_odd[LUT_KV_I8MM_Q_TILE];
            int        nb = 0;

            for (int ai = 0; ai < na; ++ai) {
                int q = active_qs[ai];
                int16x8_t adj0 = vbslq_s16(zm0, vninf16, vmaxq_s16(vqaddq_s16(s_shifted[ai][0], ev0), vmin_act));
                int16x8_t adj1 = vbslq_s16(zm1, vninf16, vmaxq_s16(vqaddq_s16(s_shifted[ai][1], ev1), vmin_act));
                int16x8_t adj2 = vbslq_s16(zm2, vninf16, vmaxq_s16(vqaddq_s16(s_shifted[ai][2], ev2), vmin_act));
                int16x8_t adj3 = vbslq_s16(zm3, vninf16, vmaxq_s16(vqaddq_s16(s_shifted[ai][3], ev3), vmin_act));

                int16_t p_tilde = vmaxvq_s16(vmaxq_s16(vmaxq_s16(adj0, adj1), vmaxq_s16(adj2, adj3)));
                if (p_tilde == INT16_MIN) continue;

                int e_tb = floor_exp_idx28((int32_t)p_tilde);
                int16_t bias_tb = (int16_t)(28 * e_tb - 58);
                uint8x16_t wl = neon_weights16_idx28(lut, adj0, adj1, bias_tb, m0);
                uint8x16_t wh = neon_weights16_idx28(lut, adj2, adj3, bias_tb, m1);
                if (!vmaxvq_u8(vorrq_u8(wl, wh))) continue;

                w_lo_arr[nb]   = wl;
                w_hi_arr[nb]   = wh;
                blk_scales[nb] = fast_pow2i_f32(e_tb - 2);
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
    const int32_t tau_idx28 = blasst_tau_to_idx28(tau);
    for (int qb = 0; qb < n_q; qb += LUT_KV_I8MM_Q_TILE) {
        int nq = (n_q - qb < LUT_KV_I8MM_Q_TILE) ? (n_q - qb) : LUT_KV_I8MM_Q_TILE;
        int has_max[LUT_KV_I8MM_Q_TILE];
        int16_t rmax_i16[LUT_KV_I8MM_Q_TILE];
        for (int q = 0; q < nq; ++q) {
            partial_init_idx28_state(parts + qb + q, &has_max[q], &rmax_i16[q]);
        }
        for (int p = start; p < end; ++p) {
            i8mm_attend_page_multiq_idx28(src, p, pq + qb, nq, &lut, tau_idx28,
                                          parts + qb, has_max, rmax_i16, prof);
        }
        for (int q = 0; q < nq; ++q) {
            parts[qb + q].row_max = has_max[q] ? ((float)rmax_i16[q] * (1.0f / 28.0f)) : -INFINITY;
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
        .k = cache->k_pages, .k_nf1 = cache->k_nf1_pages, .v = cache->v_pages,
        .k_sink = cache->k_sink, .k_tail = cache->k_tail, .k_bits = cache->k_bits,
        .sink_len = cache->k_sink_len, .packed_pages = cache->num_full_k_pages,
        .tokens = cache->l_kv
    };
    int pages = 1 + (cache->l_kv - 1) / 64;
    for (int base = 0; base < n_q; base += LUT_KV_I8MM_Q_TILE) {
        prepared_q_t pq[LUT_KV_I8MM_Q_TILE];
        lut_kv_partial_t parts[LUT_KV_I8MM_Q_TILE];
        int nq = (n_q - base < LUT_KV_I8MM_Q_TILE) ? (n_q - base) : LUT_KV_I8MM_Q_TILE;
        for (int q = 0; q < nq; ++q) {
            if (prepare_query_lut(cache, q_in + (size_t)(base + q) * LUT_KV_D_HEAD, scale, pq + q)) return -1;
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
