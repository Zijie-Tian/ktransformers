/* Single-Core SIMD Hybrid KV-Cache Attention (`D_HEAD = 128`):
 *   - Portable C11 scalar reference (`lut_kv_attention_decode_scalar`)
 *   - AArch64 Advanced SIMD + DotProd + FP16 microkernel
 *   - Ice Lake-SP AVX-512F/BW/DQ/VL/VBMI/VNNI/FMA/F16C microkernel (`lut_kv_attention_decode`)
 *
 * Perf-guided v2 microarchitectural optimizations (Intel Xeon Silver 4310 / Sunny Cove):
 *   1. Even/Odd Token Byte Interleave (`2*t` = token `t`, `2*t+1` = token `t+32`) in
 *      `lut_k_page64_t`: replaces 24 Port-5-locked `vextracti64x4` + `vpmovzxbw` per block
 *      with Port-0-friendly `vpandd 0x00FF` + `vpsrlw 8`, freeing Port 5 exclusively for
 *      512-bit `vpshufb` LUT lookups.
 *   2. Register-pinned `f0..f7` accumulators (dedicated `n_q == 1` zero-spill fast path +
 *      L2-resident 512-token super-tiled GQA loop) with < 3 KiB stack frame (zero stack-clash
 *      probe loops, zero per-group accumulator stack loads/stores).
 *   3. Pure register `vpsadbw` horizontal reduction + SSE register scalar extracts (eliminates
 *      store-to-load forwarding stalls in `encode_64_mxfp4_weights_avx512`).
 *   4. Zero-branch hot path when `prof == NULL` (no `rdtsc` `%rax/%rdx` clobbers in inner loop).
 */
#define _POSIX_C_SOURCE 200809L

#include "lut_kv_attention.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <x86intrin.h>
#define LUT_KV_AVX512_BUILD 1
#define LUT_KV_TARGET_AVX512 \
    __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vnni,fma,f16c")))
#define LUT_KV_ALWAYS_INLINE \
    LUT_KV_TARGET_AVX512 __attribute__((always_inline)) static inline
#elif defined(__aarch64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#define LUT_KV_AVX512_BUILD 0
#define LUT_KV_NEON_BUILD 1
#if defined(__clang__)
#define LUT_KV_TARGET_NEON __attribute__((target("dotprod,fullfp16")))
#else
#define LUT_KV_TARGET_NEON __attribute__((target("arch=armv8.2-a+dotprod+fp16")))
#endif
#else
#define LUT_KV_AVX512_BUILD 0
#endif
#ifndef LUT_KV_NEON_BUILD
#define LUT_KV_NEON_BUILD 0
#endif

#define LOG2_E_F 1.4426950408889634f
#define LN2_F    0.6931471805599453f

static const int8_t k_lut_s8_twice[16] __attribute__((aligned(16))) = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

static const float k_mxfp4_midpoints[7] = {
    0.25f, 0.75f, 1.25f, 1.75f, 2.50f, 3.50f, 5.00f
};

static const float k_mxfp4_levels[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

static const float k_int2_clip_ratios[7] = {
    1.00f, 0.88f, 0.78f, 0.70f, 0.64f, 0.58f, 0.52f
};

static uint8_t g_exp2_mxfp4_lut[128] __attribute__((aligned(64)));
static int g_tables_ready = 0;
static volatile int g_tables_lock = 0;

static void init_static_tables(void) {
    if (__builtin_expect(__atomic_load_n(&g_tables_ready, __ATOMIC_ACQUIRE), 1)) return;
    while (__atomic_test_and_set(&g_tables_lock, __ATOMIC_ACQUIRE)) {
        /* spin during one-time init */
    }
    if (!__atomic_load_n(&g_tables_ready, __ATOMIC_RELAXED)) {
        double log_edges[7];
        for (int i = 0; i < 7; ++i) {
            log_edges[i] = log2((double)k_mxfp4_midpoints[i]);
        }
        static const uint8_t twice_mag[8] = {0, 1, 2, 3, 4, 6, 8, 12};
        for (int idx = 0; idx < 128; ++idx) {
            double x = ((double)idx - 58.0) / 28.0;
            int code = 7;
            for (int c = 0; c < 7; ++c) {
                if (x < log_edges[c]) {
                    code = c;
                    break;
                }
            }
            g_exp2_mxfp4_lut[idx] = twice_mag[code];
        }
        __atomic_store_n(&g_tables_ready, 1, __ATOMIC_RELEASE);
    }
    __atomic_clear(&g_tables_lock, __ATOMIC_RELEASE);
}

static inline double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

__attribute__((cold))
static void *alloc_aligned64_zero(size_t bytes) {
    void *ptr = NULL;
    size_t sz = (bytes + 63u) & ~(size_t)63u;
    if (sz == 0) sz = 64;
    if (posix_memalign(&ptr, 64, sz) != 0) return NULL;
    memset(ptr, 0, sz);
    return ptr;
}

static inline uint16_t fp32_to_fp16_bits(float f) {
    union { float f; uint32_t u; } v = { f };
    uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = v.u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half_m & 1u))) half_m++;
        return (uint16_t)(sign | half_m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t half_m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        half_m++;
        if (half_m == 0x0400u) {
            half_m = 0;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | half_m);
}

static inline float fp16_bits_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } v = { u };
    return v.f;
}

int lut_kv_has_avx512(void) {
#if LUT_KV_AVX512_BUILD
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vbmi") &&
           __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("fma");
#else
    return 0;
#endif
}

int lut_kv_has_neon_dotprod(void) {
#if LUT_KV_NEON_BUILD
    const unsigned long required = HWCAP_ASIMD | HWCAP_ASIMDDP | HWCAP_FPHP | HWCAP_ASIMDHP;
    return (getauxval(AT_HWCAP) & required) == required;
#else
    return 0;
#endif
}

/* Map logical token `t in [0..63]` to physical byte slot in `kp->codes[b][sg]`:
 * Even bytes `2*k` store tokens `k in [0..31]`; odd bytes `2*k + 1` store `k + 32 in [32..63]`.
 */
static inline int k_tok_byte_slot(int t) {
    return (t < 32) ? (2 * t) : (2 * (t - 32) + 1);
}

/* ========================================================================== *
 * 1. Offline Fixed 4x32 Post-RoPE Calibration (Center + Ascending-Range Perm)*
 * ========================================================================== */

typedef struct {
    float   range;
    uint8_t ch;
} ch_range_pair_t;

static int cmp_ch_range_pair(const void *a, const void *b) {
    const ch_range_pair_t *pa = (const ch_range_pair_t *)a;
    const ch_range_pair_t *pb = (const ch_range_pair_t *)b;
    if (pa->range < pb->range) return -1;
    if (pa->range > pb->range) return 1;
    return (int)pa->ch - (int)pb->ch;
}

int lut_kv_calibrate_fixed4x32(const float * restrict k_calib,
                               int n_tokens,
                               int sink_tokens,
                               lut_kv_calib_t * restrict calib_out) {
    if (!k_calib || !calib_out || n_tokens <= 0 || sink_tokens < 0) return -1;

    int start_t = (n_tokens > sink_tokens) ? sink_tokens : 0;
    int count   = n_tokens - start_t;

    double sum[LUT_KV_D_HEAD];
    float  cmin[LUT_KV_D_HEAD];
    float  cmax[LUT_KV_D_HEAD];
    for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
        sum[j]  = 0.0;
        cmin[j] = FLT_MAX;
        cmax[j] = -FLT_MAX;
    }

    for (int t = start_t; t < n_tokens; ++t) {
        const float *row = k_calib + (size_t)t * LUT_KV_D_HEAD;
        for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
            float v = row[j];
            if (!isfinite(v)) return -1;
            sum[j] += (double)v;
            if (v < cmin[j]) cmin[j] = v;
            if (v > cmax[j]) cmax[j] = v;
        }
    }

    ch_range_pair_t pairs[LUT_KV_D_HEAD];
    for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
        calib_out->mu_k[j] = (float)(sum[j] / (double)count);
        pairs[j].range     = cmax[j] - cmin[j];
        pairs[j].ch        = (uint8_t)j;
    }

    qsort(pairs, LUT_KV_D_HEAD, sizeof(ch_range_pair_t), cmp_ch_range_pair);
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
        calib_out->perm[i]                = pairs[i].ch;
        calib_out->inv_perm[pairs[i].ch]  = (uint8_t)i;
    }
    return 0;
}

int lut_kv_cache_set_calib(lut_kv_cache_t * restrict cache,
                           const lut_kv_calib_t * restrict calib) {
    if (!cache) return -1;
    if (!calib) {
        for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
            cache->mu_k[j]     = 0.0f;
            cache->perm[j]     = (uint8_t)j;
            cache->inv_perm[j] = (uint8_t)j;
        }
        cache->has_calib = 0;
        return 0;
    }

    uint8_t seen[LUT_KV_D_HEAD];
    memset(seen, 0, sizeof(seen));
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
        if (!isfinite(calib->mu_k[i])) return -1;
        uint8_t p = calib->perm[i];
        if (p >= LUT_KV_D_HEAD || seen[p]) return -1;
        seen[p] = 1u;
    }

    for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
        cache->mu_k[i]                = calib->mu_k[i];
        cache->perm[i]                = calib->perm[i];
        cache->inv_perm[calib->perm[i]] = (uint8_t)i;
    }
    cache->has_calib = 1;
    return 0;
}

static void center_permute_rows128(const float * restrict src,
                                   const float mu_k[LUT_KV_D_HEAD],
                                   const uint8_t perm[LUT_KV_D_HEAD],
                                   int n_rows,
                                   float * restrict dst) {
    for (int t = 0; t < n_rows; ++t) {
        const float *s = src + (size_t)t * LUT_KV_D_HEAD;
        float       *d = dst + (size_t)t * LUT_KV_D_HEAD;
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            uint8_t c = perm[i];
            d[i] = s[c] - mu_k[c];
        }
    }
}

/* ========================================================================== *
 * 2. Hybrid KV Cache Allocation & Quantized Page Builders                    *
 * ========================================================================== */

int lut_kv_cache_init(lut_kv_cache_t * restrict cache,
                      int max_tokens,
                      int sink_tokens,
                      int residual_k) {
    if (!cache || max_tokens <= 0 || residual_k < 0 ||
        sink_tokens < 0 || sink_tokens > LUT_KV_MAX_SINK) {
        return -1;
    }
    init_static_tables();
    memset(cache, 0, sizeof(*cache));

    int max_pages = (max_tokens + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    int max_tail  = residual_k + LUT_KV_PAGE_TOKENS;

    cache->k_pages = (lut_k_page64_t *)alloc_aligned64_zero((size_t)max_pages * sizeof(lut_k_page64_t));
    cache->v_pages = (lut_v_page64_t *)alloc_aligned64_zero((size_t)max_pages * sizeof(lut_v_page64_t));
    cache->k_tail  = (float *)alloc_aligned64_zero((size_t)max_tail * LUT_KV_D_HEAD * sizeof(float));
    if (sink_tokens > 0) {
        cache->k_sink = (float *)alloc_aligned64_zero((size_t)sink_tokens * LUT_KV_D_HEAD * sizeof(float));
    }
    if (!cache->k_pages || !cache->v_pages || !cache->k_tail || (sink_tokens > 0 && !cache->k_sink)) {
        lut_kv_cache_free(cache);
        return -1;
    }
    for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
        cache->mu_k[j]     = 0.0f;
        cache->perm[j]     = (uint8_t)j;
        cache->inv_perm[j] = (uint8_t)j;
    }
    cache->has_calib   = 0;
    cache->sink_tokens = sink_tokens;
    cache->max_tokens  = max_tokens;
    cache->residual_k  = residual_k;
    return 0;
}

void lut_kv_cache_free(lut_kv_cache_t * restrict cache) {
    if (!cache) return;
    free(cache->k_pages);
    free(cache->v_pages);
    free(cache->k_sink);
    free(cache->k_tail);
    free(cache->k_pending_raw);
    free(cache->v_pending_raw);
    memset(cache, 0, sizeof(*cache));
}

size_t lut_kv_cache_bytes(const lut_kv_cache_t * restrict cache) {
    if (!cache || cache->l_kv <= 0) return 0;
    size_t fp16_k_tokens = (size_t)(cache->k_sink_len + cache->k_tail_len);
    size_t qk_tokens     = (size_t)cache->l_kv - fp16_k_tokens;
    size_t qv_tokens     = (size_t)cache->l_kv;
    return qk_tokens * 40u + fp16_k_tokens * 256u + qv_tokens * 68u;
}

double lut_kv_cache_bpw(const lut_kv_cache_t * restrict cache) {
    if (!cache || cache->l_kv <= 0) return 0.0;
    double total_elems = 2.0 * (double)cache->l_kv * (double)LUT_KV_D_HEAD;
    return (8.0 * (double)lut_kv_cache_bytes(cache)) / total_elems;
}

static inline uint8_t encode_mxfp4_nibble(float val, float inv_scale) {
    float s = fabsf(val) * inv_scale;
    uint8_t mag = 7;
    for (int i = 0; i < 7; ++i) {
        if (s < k_mxfp4_midpoints[i] || (s == k_mxfp4_midpoints[i] && (i & 1) == 0)) {
            mag = (uint8_t)i;
            break;
        }
    }
    return (uint8_t)(mag | (signbit(val) ? 8u : 0u));
}

static void pack_k_page64_scalar(const float * restrict k_rows,
                                 int count,
                                 int skip_prefix,
                                 int mse_clip_search,
                                 lut_k_page64_t * restrict dst) {
    memset(dst, 0, sizeof(*dst));

    for (int t = skip_prefix; t < count; ++t) {
        int byte_slot = k_tok_byte_slot(t);
        const float *row = k_rows + (size_t)t * LUT_KV_D_HEAD;
        for (int b = 0; b < 4; ++b) {
            const float *grp = row + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = fabsf(grp[j]);
                if (a > amax) amax = a;
            }
            if (amax == 0.0f) {
                dst->half_scales[b][t] = 0u;
                continue;
            }

            uint16_t best_hscale_bits = 0u;
            uint8_t best_u2[32] = {0};

            if (!mse_clip_search) {
                /* Canonical zero-search Fixed 4x32 path (c = 0.70 + single-pass h*). */
                float sc = fp16_bits_to_fp32(
                    fp32_to_fp16_bits((amax * LUT_KV_DEFAULT_CLIP_RATIO) / 1.5f));
                float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 1.0f;
                best_hscale_bits = fp32_to_fp16_bits(0.5f * sc);

                float g_norm2 = 0.0f, z_norm2 = 0.0f, gz_dot = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    int q = (int)nearbyintf(grp[j] * inv_sc + 1.5f);
                    if (q < 0) q = 0;
                    else if (q > 3) q = 3;
                    best_u2[j] = (uint8_t)q;
                    float zf = (float)(2 * q - 3);
                    g_norm2 += grp[j] * grp[j];
                    z_norm2 += zf * zf;
                    gz_dot  += grp[j] * zf;
                }
                if (gz_dot > 0.0f && z_norm2 > 0.0f) {
                    float hs_ip = g_norm2 / gz_dot;
                    float hs_np = sqrtf(g_norm2 / z_norm2);
                    best_hscale_bits = fp32_to_fp16_bits(0.5f * (hs_ip + hs_np));
                }
            } else {
                float best_err = FLT_MAX;
                for (int r = 0; r < 7; ++r) {
                    float sc = fp16_bits_to_fp32(
                        fp32_to_fp16_bits((amax * k_int2_clip_ratios[r]) / 1.5f));
                    float hs = 0.5f * sc;
                    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 1.0f;
                    float err = 0.0f;
                    uint8_t cand_u2[32];
                    for (int j = 0; j < 32; ++j) {
                        int q = (int)nearbyintf(grp[j] * inv_sc + 1.5f);
                        if (q < 0) q = 0;
                        else if (q > 3) q = 3;
                        cand_u2[j] = (uint8_t)q;
                        float rec = (sc > 0.0f) ? ((float)(2 * q - 3) * hs) : 0.0f;
                        float d = rec - grp[j];
                        err += d * d;
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_hscale_bits = fp32_to_fp16_bits(hs);
                        memcpy(best_u2, cand_u2, 32);
                    }
                }
                float g_norm2 = 0.0f, z_norm2 = 0.0f, gz_dot = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    float zf = (float)(2 * (int)best_u2[j] - 3);
                    g_norm2 += grp[j] * grp[j];
                    z_norm2 += zf * zf;
                    gz_dot  += grp[j] * zf;
                }
                if (gz_dot > 0.0f && z_norm2 > 0.0f) {
                    float hs_ip = g_norm2 / gz_dot;
                    float hs_np = sqrtf(g_norm2 / z_norm2);
                    best_hscale_bits = fp32_to_fp16_bits(0.5f * (hs_ip + hs_np));
                }
            }

            dst->half_scales[b][t] = best_hscale_bits;
            for (int sg = 0; sg < 8; ++sg) {
                uint8_t u0 = best_u2[4 * sg + 0];
                uint8_t u1 = best_u2[4 * sg + 1];
                uint8_t u2 = best_u2[4 * sg + 2];
                uint8_t u3 = best_u2[4 * sg + 3];
                uint8_t bit0 = (uint8_t)(((u0 & 1u) << 0) | ((u1 & 1u) << 1) |
                                         ((u2 & 1u) << 2) | ((u3 & 1u) << 3));
                uint8_t bit1 = (uint8_t)(((u0 >> 1) << 0) | ((u1 >> 1) << 1) |
                                         ((u2 >> 1) << 2) | ((u3 >> 1) << 3));
                dst->codes[b][sg][byte_slot] = (uint8_t)(bit0 | (bit1 << 4));
            }
        }
    }
}

#if LUT_KV_AVX512_BUILD
LUT_KV_TARGET_AVX512
static void pack_k_page64_nosearch_avx512(const float * restrict k_rows,
                                          int count,
                                          int skip_prefix,
                                          lut_k_page64_t * restrict dst) {
    memset(dst, 0, sizeof(*dst));
    const __m512  v_1p5 = _mm512_set1_ps(1.5f);
    const __m512  v_2f  = _mm512_set1_ps(2.0f);
    const __m512  v_3f  = _mm512_set1_ps(3.0f);
    const __m512i v_0i  = _mm512_setzero_si512();
    const __m512i v_1i  = _mm512_set1_epi32(1);
    const __m512i v_2i  = _mm512_set1_epi32(2);
    const __m512i v_3i  = _mm512_set1_epi32(3);
    const float clip_div_mid = LUT_KV_DEFAULT_CLIP_RATIO / 1.5f;

    for (int t = skip_prefix; t < count; ++t) {
        int byte_slot = k_tok_byte_slot(t);
        const float *row = k_rows + (size_t)t * LUT_KV_D_HEAD;
        for (int b = 0; b < 4; ++b) {
            const float *grp = row + b * 32;
            __m512 lo = _mm512_loadu_ps(grp);
            __m512 hi = _mm512_loadu_ps(grp + 16);
            __m512 vmax = _mm512_max_ps(_mm512_abs_ps(lo), _mm512_abs_ps(hi));
            __m256 m256 = _mm256_max_ps(_mm512_castps512_ps256(vmax),
                                        _mm512_extractf32x8_ps(vmax, 1));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m256),
                                     _mm256_extractf128_ps(m256, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
            float amax = _mm_cvtss_f32(m128);
            if (!(amax > 0.0f)) {
                dst->half_scales[b][t] = 0u;
                continue;
            }

            float sc = fp16_bits_to_fp32(fp32_to_fp16_bits(amax * clip_div_mid));
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 1.0f;
            __m512 v_inv = _mm512_set1_ps(inv_sc);

            __m512i q_lo = _mm512_cvt_roundps_epi32(
                _mm512_fmadd_ps(lo, v_inv, v_1p5),
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m512i q_hi = _mm512_cvt_roundps_epi32(
                _mm512_fmadd_ps(hi, v_inv, v_1p5),
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            q_lo = _mm512_min_epi32(v_3i, _mm512_max_epi32(v_0i, q_lo));
            q_hi = _mm512_min_epi32(v_3i, _mm512_max_epi32(v_0i, q_hi));

            __m512 z_lo = _mm512_fmsub_ps(_mm512_cvtepi32_ps(q_lo), v_2f, v_3f);
            __m512 z_hi = _mm512_fmsub_ps(_mm512_cvtepi32_ps(q_hi), v_2f, v_3f);

            float g_norm2 = _mm512_reduce_add_ps(_mm512_fmadd_ps(lo, lo, _mm512_mul_ps(hi, hi)));
            float gz_dot  = _mm512_reduce_add_ps(_mm512_fmadd_ps(lo, z_lo, _mm512_mul_ps(hi, z_hi)));
            float z_norm2 = _mm512_reduce_add_ps(_mm512_fmadd_ps(z_lo, z_lo, _mm512_mul_ps(z_hi, z_hi)));

            float hs = 0.5f * sc;
            if (gz_dot > 0.0f && z_norm2 > 0.0f) {
                hs = 0.5f * (g_norm2 / gz_dot + sqrtf(g_norm2 / z_norm2));
            }
            dst->half_scales[b][t] = fp32_to_fp16_bits(hs);

            uint16_t b0_lo = (uint16_t)_mm512_test_epi32_mask(q_lo, v_1i);
            uint16_t b1_lo = (uint16_t)_mm512_test_epi32_mask(q_lo, v_2i);
            uint16_t b0_hi = (uint16_t)_mm512_test_epi32_mask(q_hi, v_1i);
            uint16_t b1_hi = (uint16_t)_mm512_test_epi32_mask(q_hi, v_2i);

            dst->codes[b][0][byte_slot] = (uint8_t)(((b0_lo >>  0) & 0xFu) | (((b1_lo >>  0) & 0xFu) << 4));
            dst->codes[b][1][byte_slot] = (uint8_t)(((b0_lo >>  4) & 0xFu) | (((b1_lo >>  4) & 0xFu) << 4));
            dst->codes[b][2][byte_slot] = (uint8_t)(((b0_lo >>  8) & 0xFu) | (((b1_lo >>  8) & 0xFu) << 4));
            dst->codes[b][3][byte_slot] = (uint8_t)(((b0_lo >> 12) & 0xFu) | (((b1_lo >> 12) & 0xFu) << 4));
            dst->codes[b][4][byte_slot] = (uint8_t)(((b0_hi >>  0) & 0xFu) | (((b1_hi >>  0) & 0xFu) << 4));
            dst->codes[b][5][byte_slot] = (uint8_t)(((b0_hi >>  4) & 0xFu) | (((b1_hi >>  4) & 0xFu) << 4));
            dst->codes[b][6][byte_slot] = (uint8_t)(((b0_hi >>  8) & 0xFu) | (((b1_hi >>  8) & 0xFu) << 4));
            dst->codes[b][7][byte_slot] = (uint8_t)(((b0_hi >> 12) & 0xFu) | (((b1_hi >> 12) & 0xFu) << 4));
        }
    }
    _mm256_zeroupper();
}
#endif

#if LUT_KV_NEON_BUILD
#include "lut_kv_neon_pack.inc"
#endif

static void pack_k_page64(const float * restrict k_rows,
                          int count,
                          int skip_prefix,
                          int mse_clip_search,
                          lut_k_page64_t * restrict dst) {
#if LUT_KV_AVX512_BUILD
    if (!mse_clip_search && lut_kv_has_avx512()) {
        pack_k_page64_nosearch_avx512(k_rows, count, skip_prefix, dst);
        return;
    }
#elif LUT_KV_NEON_BUILD
    if (!mse_clip_search && lut_kv_has_neon_dotprod()) {
        pack_k_page64_nosearch_neon(k_rows, count, skip_prefix, dst);
        return;
    }
#endif
    pack_k_page64_scalar(k_rows, count, skip_prefix, mse_clip_search, dst);
}

static void pack_v_page64_scalar(const float * restrict v_rows,
                                 int count,
                                 int mse_scale_search,
                                 lut_v_page64_t * restrict dst) {
    memset(dst, 0, sizeof(*dst));
    uint8_t raw_codes[64][128];
    memset(raw_codes, 0, sizeof(raw_codes));

    int n_deltas = mse_scale_search ? 3 : 1;

    for (int t = 0; t < count; ++t) {
        int sub = t >> 5;
        int tr  = t & 31;
        const float *row = v_rows + (size_t)t * LUT_KV_D_HEAD;

        for (int b = 0; b < 4; ++b) {
            const float *grp = row + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = fabsf(grp[j]);
                if (a > amax) amax = a;
            }
            if (amax == 0.0f) {
                dst->exp[sub][b][tr] = 0u;
                continue;
            }

            int eb_ceil = isfinite(amax)
                ? (int)fminf(126.0f, fmaxf(-126.0f, ceilf(log2f(amax / 6.0f))))
                : -126;

            float best_err = FLT_MAX;
            int best_eb = eb_ceil;
            uint8_t best_c[32] = {0};

            for (int d_idx = 0; d_idx < n_deltas; ++d_idx) {
                int cand_eb = eb_ceil - d_idx;
                if (cand_eb < -126) cand_eb = -126;
                float sc = ldexpf(1.0f, cand_eb);
                float inv_sc = ldexpf(1.0f, -cand_eb);
                float err = 0.0f;
                uint8_t cand_c[32];
                for (int j = 0; j < 32; ++j) {
                    uint8_t c = encode_mxfp4_nibble(grp[j], inv_sc);
                    cand_c[j] = c;
                    float mag = k_mxfp4_levels[c & 7u];
                    float rec = ((c & 8u) ? -mag : mag) * sc;
                    float diff = rec - grp[j];
                    err += diff * diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_eb = cand_eb;
                    memcpy(best_c, cand_c, 32);
                }
            }

            dst->exp[sub][b][tr] = (uint8_t)(127 + best_eb);
            memcpy(raw_codes[t] + b * 32, best_c, 32);
        }
    }

    for (int sub = 0; sub < 2; ++sub) {
        int base_t = sub * 32;
        for (int dp = 0; dp < 8; ++dp) {
            int base_c = dp * 16;
            for (int g4 = 0; g4 < 4; ++g4) {
                uint8_t *dst_vec = dst->qs[sub][dp][g4];
                for (int c = 0; c < 16; ++c) {
                    for (int k4 = 0; k4 < 4; ++k4) {
                        uint8_t lo = raw_codes[base_t + 4 * g4 + k4][base_c + c] & 0x0Fu;
                        uint8_t hi = raw_codes[base_t + 16 + 4 * g4 + k4][base_c + c] & 0x0Fu;
                        dst_vec[4 * c + k4] = (uint8_t)(lo | (hi << 4));
                    }
                }
            }
        }
    }
}

#if LUT_KV_AVX512_BUILD
/*
 * Convert four token-major 16-byte vectors into one channel-major 64-byte
 * vector.  The resulting order is
 *   ch0:{t0,t1,t2,t3}, ch1:{t0,t1,t2,t3}, ..., ch15:{t0,t1,t2,t3}.
 * A second vector for tokens 16..19 is shifted into the high nibble before the
 * two vectors are combined.  This lets a complete VNNI cache line be written
 * once instead of updated by eight read/modify/write operations.
 */
static const uint8_t k_transpose_4x16_idx[64] __attribute__((aligned(64))) = {
     0, 16, 32, 48,  1, 17, 33, 49,  2, 18, 34, 50,  3, 19, 35, 51,
     4, 20, 36, 52,  5, 21, 37, 53,  6, 22, 38, 54,  7, 23, 39, 55,
     8, 24, 40, 56,  9, 25, 41, 57, 10, 26, 42, 58, 11, 27, 43, 59,
    12, 28, 44, 60, 13, 29, 45, 61, 14, 30, 46, 62, 15, 31, 47, 63
};

LUT_KV_ALWAYS_INLINE
__m128i encode_mxfp4_16_avx512(__m512 values, __m512 inv_scale) {
    const __m512 abs_scaled = _mm512_mul_ps(_mm512_abs_ps(values), inv_scale);
    /* Levels 0, 0.5, 1, 1.5 and 2 form a uniform grid with even ties.
     * Clamp before conversion so candidate scales that saturate stay finite. */
    const __m512 small = _mm512_min_ps(abs_scaled, _mm512_set1_ps(2.0f));
    __m512i codes = _mm512_cvt_roundps_epi32(
        _mm512_add_ps(small, small), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i one = _mm512_set1_epi32(1);
    codes = _mm512_mask_add_epi32(
        codes, _mm512_cmp_ps_mask(abs_scaled, _mm512_set1_ps(2.50f), _CMP_GT_OQ),
        codes, one);
    codes = _mm512_mask_add_epi32(
        codes, _mm512_cmp_ps_mask(abs_scaled, _mm512_set1_ps(3.50f), _CMP_GE_OQ),
        codes, one);
    codes = _mm512_mask_add_epi32(
        codes, _mm512_cmp_ps_mask(abs_scaled, _mm512_set1_ps(5.00f), _CMP_GT_OQ),
        codes, one);

    const __mmask16 negative = _mm512_movepi32_mask(_mm512_castps_si512(values));
    codes = _mm512_mask_or_epi32(
        codes, negative, codes, _mm512_set1_epi32(8));
    return _mm512_cvtepi32_epi8(codes);
}

LUT_KV_ALWAYS_INLINE
float max_abs_32_avx512(__m512 lo, __m512 hi) {
    __m512 maximum = _mm512_max_ps(_mm512_abs_ps(lo), _mm512_abs_ps(hi));
    __m256 m256 = _mm256_max_ps(
        _mm512_castps512_ps256(maximum), _mm512_extractf32x8_ps(maximum, 1));
    __m128 m128 = _mm_max_ps(
        _mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
    return _mm_cvtss_f32(m128);
}

LUT_KV_ALWAYS_INLINE
float mxfp4_power_of_two(int eb) {
    union { uint32_t u; float f; } scale = { (uint32_t)(127 + eb) << 23 };
    return scale.f;
}

LUT_KV_ALWAYS_INLINE
__m512i transpose_4x16_bytes_avx512(const uint8_t *row0,
                                    const uint8_t *row1,
                                    const uint8_t *row2,
                                    const uint8_t *row3) {
    __m512i rows = _mm512_castsi128_si512(
        _mm_loadu_si128((const __m128i *)row0));
    rows = _mm512_inserti32x4(
        rows, _mm_loadu_si128((const __m128i *)row1), 1);
    rows = _mm512_inserti32x4(
        rows, _mm_loadu_si128((const __m128i *)row2), 2);
    rows = _mm512_inserti32x4(
        rows, _mm_loadu_si128((const __m128i *)row3), 3);
    const __m512i indices =
        _mm512_load_si512((const __m512i *)k_transpose_4x16_idx);
    return _mm512_permutexvar_epi8(indices, rows);
}

LUT_KV_ALWAYS_INLINE
float approximate_mxfp4_error32_avx512(
        __m512 low_values,
        __m512 high_values,
        __m128i low_codes_u8,
        __m128i high_codes_u8,
        float scale) {
    const __m512 levels = _mm512_setr_ps(
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f);
    const __m512 scale_vec = _mm512_set1_ps(scale);
    const __m512 reconstructed_low = _mm512_mul_ps(
        _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(low_codes_u8), levels),
        scale_vec);
    const __m512 reconstructed_high = _mm512_mul_ps(
        _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(high_codes_u8), levels),
        scale_vec);
    const __m512 difference_low = _mm512_sub_ps(reconstructed_low, low_values);
    const __m512 difference_high = _mm512_sub_ps(reconstructed_high, high_values);
    const __m512 squared_error = _mm512_fmadd_ps(
        difference_low, difference_low,
        _mm512_mul_ps(difference_high, difference_high));
    return _mm512_reduce_add_ps(squared_error);
}

LUT_KV_ALWAYS_INLINE
void pack_v_group32_mse_avx512(const float * restrict group, __m512 lo, __m512 hi,
                               int eb_ceil, uint8_t *exponent_out,
                               uint8_t * restrict codes_out) {
    int candidate_exponents[3];
    float approximate_errors[3];
    uint8_t candidate_codes[3][32] __attribute__((aligned(32)));

    for (int delta = 0; delta < 3; ++delta) {
        int candidate_eb = eb_ceil - delta;
        if (candidate_eb < -126) candidate_eb = -126;
        candidate_exponents[delta] = candidate_eb;

        const float scale = mxfp4_power_of_two(candidate_eb);
        const __m512 inverse_scale_vec = _mm512_set1_ps(mxfp4_power_of_two(-candidate_eb));
        const __m128i low_codes =
            encode_mxfp4_16_avx512(lo, inverse_scale_vec);
        const __m128i high_codes =
            encode_mxfp4_16_avx512(hi, inverse_scale_vec);
        _mm_storeu_si128((__m128i *)candidate_codes[delta], low_codes);
        _mm_storeu_si128(
            (__m128i *)(candidate_codes[delta] + 16), high_codes);
        approximate_errors[delta] = approximate_mxfp4_error32_avx512(
            lo, hi, low_codes, high_codes, scale);
    }

    int best_delta = 0;
    int second_delta = 1;
    if (approximate_errors[second_delta] < approximate_errors[best_delta]) {
        int temporary = best_delta;
        best_delta = second_delta;
        second_delta = temporary;
    }
    if (approximate_errors[2] < approximate_errors[best_delta]) {
        second_delta = best_delta;
        best_delta = 2;
    } else if (approximate_errors[2] < approximate_errors[second_delta]) {
        second_delta = 2;
    }

    /*
     * The tree reduction above differs from the scalar reference's 32-step
     * accumulation.  IEEE-754 rounding can only change the winner when two
     * errors are very close.  In that narrow case, recompute all candidates
     * with the original order.  1e-4 is over 25 times the conservative
     * forward-error bound for these 32 nonnegative terms.
     */
    const float largest_error = fmaxf(
        approximate_errors[0],
        fmaxf(approximate_errors[1], approximate_errors[2]));
    const float winner_gap =
        approximate_errors[second_delta] - approximate_errors[best_delta];
    const float fallback_threshold = largest_error * 1.0e-4f + FLT_MIN * 128.0f;
    if (!isfinite(largest_error) || largest_error > FLT_MAX * 0.5f ||
            winner_gap <= fallback_threshold) {
        float exact_best_error = FLT_MAX;
        best_delta = -1;
        for (int delta = 0; delta < 3; ++delta) {
            const float scale = ldexpf(1.0f, candidate_exponents[delta]);
            float exact_error = 0.0f;
            for (int channel = 0; channel < 32; ++channel) {
                const uint8_t code = candidate_codes[delta][channel];
                const float magnitude = k_mxfp4_levels[code & 7u];
                const float reconstructed =
                    ((code & 8u) ? -magnitude : magnitude) * scale;
                const float difference = reconstructed - group[channel];
                exact_error += difference * difference;
            }
            if (exact_error < exact_best_error) {
                exact_best_error = exact_error;
                best_delta = delta;
            }
        }
        if (best_delta < 0) {
            *exponent_out = (uint8_t)(127 + eb_ceil);
            _mm256_storeu_si256(
                (__m256i *)codes_out, _mm256_setzero_si256());
            return;
        }
    }

    *exponent_out = (uint8_t)(127 + candidate_exponents[best_delta]);
    _mm256_storeu_si256(
        (__m256i *)codes_out,
        _mm256_loadu_si256((const __m256i *)candidate_codes[best_delta]));
}

LUT_KV_TARGET_AVX512
static void pack_v_page64_avx512(const float * restrict v_rows,
                                 int count, int search,
                                 lut_v_page64_t * restrict dst) {
    memset(dst, 0, sizeof(*dst));

    /*
     * One 32-token panel is enough to complete all nibble pairs in a VNNI
     * sub-page.  Keeping only one panel live bounds the staging footprint at
     * 4 KiB and makes every final qs write a full aligned cache line.
     */
    uint8_t raw_codes[32][128] __attribute__((aligned(64)));

    for (int sub = 0; sub < 2; ++sub) {
        const int base_t = sub * 32;
        int panel_count = count - base_t;
        if (panel_count <= 0) break;
        if (panel_count > 32) panel_count = 32;
        memset(raw_codes, 0, sizeof(raw_codes));

        for (int tr = 0; tr < panel_count; ++tr) {
            const float *row =
                v_rows + (size_t)(base_t + tr) * LUT_KV_D_HEAD;
            for (int b = 0; b < 4; ++b) {
                __m512 lo = _mm512_loadu_ps(row + b * 32);
                __m512 hi = _mm512_loadu_ps(row + b * 32 + 16);
                const __mmask16 nonfinite_lo =
                    _mm512_cmp_ps_mask(lo, lo, _CMP_UNORD_Q) |
                    _mm512_cmp_ps_mask(
                        _mm512_abs_ps(lo), _mm512_set1_ps(INFINITY), _CMP_GE_OQ);
                const __mmask16 nonfinite_hi =
                    _mm512_cmp_ps_mask(hi, hi, _CMP_UNORD_Q) |
                    _mm512_cmp_ps_mask(
                        _mm512_abs_ps(hi), _mm512_set1_ps(INFINITY), _CMP_GE_OQ);
                if (nonfinite_lo | nonfinite_hi) {
                    _mm256_zeroupper();
                    pack_v_page64_scalar(v_rows, count, search, dst);
                    return;
                }
                float amax = max_abs_32_avx512(lo, hi);
                if (amax <= 0.0f) continue;
                /*
                 * The established scalar path leaves a group's codes at zero
                 * when its FP32 squared-error accumulator overflows.  Such
                 * magnitudes are far outside model activations, but retain
                 * that historical behavior by taking the scalar path before
                 * overflow is possible.
                 */
                if (amax > sqrtf(FLT_MAX) * (1.0f / 32.0f)) {
                    _mm256_zeroupper();
                    pack_v_page64_scalar(v_rows, count, search, dst);
                    return;
                }

                int eb = (int)fmaxf(-126.0f, ceilf(log2f(amax / 6.0f)));
                if (search) {
                    pack_v_group32_mse_avx512(row + b * 32, lo, hi, eb,
                                              &dst->exp[sub][b][tr], raw_codes[tr] + b * 32);
                    continue;
                }
                dst->exp[sub][b][tr] = (uint8_t)(127 + eb);

                __m512 inv_scale = _mm512_set1_ps(mxfp4_power_of_two(-eb));
                _mm_storeu_si128(
                    (__m128i *)(raw_codes[tr] + b * 32),
                    encode_mxfp4_16_avx512(lo, inv_scale));
                _mm_storeu_si128(
                    (__m128i *)(raw_codes[tr] + b * 32 + 16),
                    encode_mxfp4_16_avx512(hi, inv_scale));
            }
        }

        for (int dp = 0; dp < 8; ++dp) {
            const int base_c = dp * 16;
            for (int g4 = 0; g4 < 4; ++g4) {
                const int lo_t = 4 * g4;
                const int hi_t = lo_t + 16;
                __m512i lo = transpose_4x16_bytes_avx512(
                    raw_codes[lo_t + 0] + base_c,
                    raw_codes[lo_t + 1] + base_c,
                    raw_codes[lo_t + 2] + base_c,
                    raw_codes[lo_t + 3] + base_c);
                __m512i hi = transpose_4x16_bytes_avx512(
                    raw_codes[hi_t + 0] + base_c,
                    raw_codes[hi_t + 1] + base_c,
                    raw_codes[hi_t + 2] + base_c,
                    raw_codes[hi_t + 3] + base_c);
                _mm512_store_si512(
                    (__m512i *)dst->qs[sub][dp][g4],
                    _mm512_or_si512(lo, _mm512_slli_epi16(hi, 4)));
            }
        }
    }
    _mm256_zeroupper();
}
#endif

static void pack_v_page64(const float * restrict v_rows,
                          int count,
                          int mse_scale_search,
                          lut_v_page64_t * restrict dst) {
#if LUT_KV_AVX512_BUILD
    if (lut_kv_has_avx512()) {
        pack_v_page64_avx512(v_rows, count, mse_scale_search, dst);
        return;
    }
#elif LUT_KV_NEON_BUILD
    if (!mse_scale_search && lut_kv_has_neon_dotprod()) {
        pack_v_page64_nosearch_neon(v_rows, count, dst);
        return;
    }
#endif
    pack_v_page64_scalar(v_rows, count, mse_scale_search, dst);
}

int lut_kv_cache_build(lut_kv_cache_t * restrict cache,
                       const float * restrict k_in,
                       const float * restrict v_in,
                       int n_tokens,
                       int mse_clip_search) {
    if (!cache || !k_in || !v_in || n_tokens <= 0 || n_tokens > cache->max_tokens) return -1;
    init_static_tables();

    float *k_work_buf = NULL;
    if (cache->has_calib) {
        k_work_buf = (float *)alloc_aligned64_zero(64u * LUT_KV_D_HEAD * sizeof(float));
        if (!k_work_buf) return -1;
    }

    int k_quant_pages = 0;
    int qk_tokens     = 0;
    if (cache->residual_k == 0) {
        k_quant_pages = (n_tokens + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
        qk_tokens     = n_tokens;
    } else {
        int quantizable_k = n_tokens > cache->residual_k ? (n_tokens - cache->residual_k) : 0;
        k_quant_pages     = quantizable_k / LUT_KV_PAGE_TOKENS;
        qk_tokens         = k_quant_pages * LUT_KV_PAGE_TOKENS;
    }
    int tail_k_tokens = n_tokens - qk_tokens;

    /* BOS Sink tokens [0 .. k_sink_len) stay FP16 in centered+permuted space when page 0
     * is quantized (`k_quant_pages > 0`). When `k_quant_pages == 0`, all tokens already sit
     * in FP16 `k_tail`.
     */
    int k_sink_len = 0;
    if (k_quant_pages > 0 && cache->sink_tokens > 0) {
        k_sink_len = (qk_tokens < cache->sink_tokens) ? qk_tokens : cache->sink_tokens;
        for (int t = 0; t < k_sink_len; ++t) {
            const float *src_row = k_in + (size_t)t * LUT_KV_D_HEAD;
            float       *dst_row = cache->k_sink + (size_t)t * LUT_KV_D_HEAD;
            if (cache->has_calib) {
                for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
                    uint8_t c = cache->perm[i];
                    dst_row[i] = fp16_bits_to_fp32(fp32_to_fp16_bits(src_row[c] - cache->mu_k[c]));
                }
            } else {
                for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
                    dst_row[i] = fp16_bits_to_fp32(fp32_to_fp16_bits(src_row[i]));
                }
            }
        }
    }

    for (int p = 0; p < k_quant_pages; ++p) {
        int base = p * LUT_KV_PAGE_TOKENS;
        int cnt  = (qk_tokens - base < LUT_KV_PAGE_TOKENS) ? (qk_tokens - base) : LUT_KV_PAGE_TOKENS;
        int skip_prefix = (p == 0) ? k_sink_len : 0;
        const float *k_src = k_in + (size_t)base * LUT_KV_D_HEAD;
        if (cache->has_calib) {
            center_permute_rows128(k_src, cache->mu_k, cache->perm, cnt, k_work_buf);
            pack_k_page64(k_work_buf, cnt, skip_prefix, mse_clip_search, &cache->k_pages[p]);
        } else {
            pack_k_page64(k_src, cnt, skip_prefix, mse_clip_search, &cache->k_pages[p]);
        }
    }

    for (int t = 0; t < tail_k_tokens; ++t) {
        const float *src_row = k_in + (size_t)(qk_tokens + t) * LUT_KV_D_HEAD;
        float       *dst_row = cache->k_tail + (size_t)t * LUT_KV_D_HEAD;
        if (cache->has_calib) {
            for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
                uint8_t c = cache->perm[i];
                dst_row[i] = fp16_bits_to_fp32(fp32_to_fp16_bits(src_row[c] - cache->mu_k[c]));
            }
        } else {
            for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
                dst_row[i] = fp16_bits_to_fp32(fp32_to_fp16_bits(src_row[i]));
            }
        }
    }

    /* Value pages are packed directly without rotation (zero copy, zero FWHT). */
    int total_v_pages = (n_tokens + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    for (int p = 0; p < total_v_pages; ++p) {
        int base = p * LUT_KV_PAGE_TOKENS;
        int cnt  = (n_tokens - base < LUT_KV_PAGE_TOKENS) ? (n_tokens - base) : LUT_KV_PAGE_TOKENS;
        pack_v_page64(v_in + (size_t)base * LUT_KV_D_HEAD, cnt, mse_clip_search, &cache->v_pages[p]);
    }

    cache->k_sink_len       = k_sink_len;
    cache->num_full_k_pages = k_quant_pages;
    cache->num_full_v_pages = n_tokens / LUT_KV_PAGE_TOKENS;
    cache->k_tail_len       = tail_k_tokens;
    cache->v_tail_len       = n_tokens % LUT_KV_PAGE_TOKENS;
    cache->l_kv             = n_tokens;

    free(k_work_buf);
    return 0;
}

/* ========================================================================== *
 * 3. Shared Query T-MAC LUT Preparation (Fixed 4x32 Perm, Zero Rotation)     *
 * ========================================================================== */

typedef lut_kv_prepared_q_t prepared_q_t;

static void prepare_query_lut_raw(const uint8_t * restrict perm,
                                  int has_calib,
                                  const float * restrict q_row,
                                  float scale,
                                  prepared_q_t * restrict pq) {
    float score_log2_scale = scale * LOG2_E_F;
    if (has_calib && perm) {
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            pq->q_perm[i] = q_row[perm[i]];
        }
    } else {
        memcpy(pq->q_perm, q_row, LUT_KV_D_HEAD * sizeof(float));
    }

    for (int b = 0; b < 4; ++b) {
        const float *qb = pq->q_perm + b * 32;
        float max_abssum = 0.0f;
        for (int sg = 0; sg < 8; ++sg) {
            float s = fabsf(qb[4 * sg + 0]) + fabsf(qb[4 * sg + 1]) +
                      fabsf(qb[4 * sg + 2]) + fabsf(qb[4 * sg + 3]);
            if (s > max_abssum) max_abssum = s;
        }
        if (max_abssum == 0.0f) {
            pq->lut_scale_log2[b] = 0.0f;
            memset(pq->lut_u8[b], 42, sizeof(pq->lut_u8[b]));
        } else {
            float ls = max_abssum / 42.0f;
            float inv_ls = 42.0f / max_abssum;
            pq->lut_scale_log2[b] = ls * score_log2_scale;
            for (int sg = 0; sg < 8; ++sg) {
                float q0 = qb[4 * sg + 0], q1 = qb[4 * sg + 1];
                float q2 = qb[4 * sg + 2], q3 = qb[4 * sg + 3];
                for (int m = 0; m < 16; ++m) {
                    float sum = ((m & 1) ? q0 : -q0) +
                                ((m & 2) ? q1 : -q1) +
                                ((m & 4) ? q2 : -q2) +
                                ((m & 8) ? q3 : -q3);
                    int qi = (int)nearbyintf(sum * inv_ls);
                    if (qi < -42) qi = -42;
                    else if (qi > 42) qi = 42;
                    pq->lut_u8[b][sg][m] = (uint8_t)(qi + 42);
                }
            }
        }
    }
    for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
        pq->q_perm[j] *= score_log2_scale;
    }
}

static void prepare_query_lut(const lut_kv_cache_t * restrict cache,
                              const float * restrict q_row,
                              float scale,
                              prepared_q_t * restrict pq) {
    prepare_query_lut_raw(cache->perm, cache->has_calib, q_row, scale, pq);
}

/* ========================================================================== *
 * 4. Standard BLASST Threshold & Portable C11 Scalar Reference               *
 * ========================================================================== */

float lut_kv_blasst_log2_thresh(float threshold_scale_factor, int l_kv) {
    if (!isfinite(threshold_scale_factor) || threshold_scale_factor < 0.0f || l_kv <= 0) {
        return NAN;
    }
    if (threshold_scale_factor == 0.0f) {
        return -INFINITY;
    }
    double lambda = (double)threshold_scale_factor / (double)l_kv;
    if (lambda >= 1.0) {
        return 0.0f;
    }
    return (float)log2(lambda);
}

static inline float accumulate_k_score(float score, int centered_sum, float scale) {
    float product = (float)centered_sum * scale;
#if LUT_KV_NEON_BUILD
    /* Keep the rounding boundary identical to neon_scale_scores on GCC and Clang. */
    __asm__("" : "+w"(product));
#endif
    return score + product;
}

static inline uint8_t lookup_exp2_mxfp4_scalar(float x) {
    float idx = nearbyintf(x * 28.0f + 58.0f);
    /* A zero UE8M0 scale can yield a large negative sentinel. Clamp in
     * floating point before converting it to an integer table index. */
    if (!(idx > 0.0f)) return g_exp2_mxfp4_lut[0];
    if (idx >= 127.0f) return g_exp2_mxfp4_lut[127];
    return g_exp2_mxfp4_lut[(int)idx];
}

static inline int floor_exp_mxfp4(float peak_val) {
    float fl = floorf(peak_val) - 2.0f;
    if (fl < -127.0f) fl = -127.0f;
    else if (fl > 127.0f) fl = 127.0f;
    return (int)fl;
}

static void eval_sub32_softp_pv_scalar(const float scores32[32],
                                       int valid_cnt,
                                       float p_sub,
                                       float row_max,
                                       const lut_v_page64_t * restrict vp,
                                       int sub,
                                       float * restrict denominator,
                                       float acc_out[128]) {
    int e_p = floor_exp_mxfp4(p_sub - row_max);
    float bias_p = row_max + (float)e_p;
    int sum_p2 = 0;
    for (int t = 0; t < valid_cnt; ++t) {
        sum_p2 += (int)lookup_exp2_mxfp4_scalar(scores32[t] - bias_p);
    }
    if (sum_p2 == 0) {
        return;
    }
    *denominator += ldexpf((float)sum_p2, e_p - 1);

    for (int b = 0; b < 4; ++b) {
        float u_tilde[32];
        float p_tilde = -INFINITY;
        for (int t = 0; t < valid_cnt; ++t) {
            uint8_t ue_v = vp->exp[sub][b][t];
            if (ue_v == 0u) {
                u_tilde[t] = -1e30f;
            } else {
                float ev = (float)((int)ue_v - 127);
                float val = (scores32[t] - row_max) + ev;
                u_tilde[t] = val;
                if (val > p_tilde) p_tilde = val;
            }
        }
        for (int t = valid_cnt; t < 32; ++t) u_tilde[t] = -1e30f;
        if (!(p_tilde > -1e20f)) continue;

        int e_tb = floor_exp_mxfp4(p_tilde);
        uint8_t pv_u8[32];
        int nz_sum = 0;
        for (int t = 0; t < valid_cnt; ++t) {
            uint8_t w = lookup_exp2_mxfp4_scalar(u_tilde[t] - (float)e_tb);
            pv_u8[t] = w;
            nz_sum += (int)w;
        }
        for (int t = valid_cnt; t < 32; ++t) pv_u8[t] = 0u;
        if (nz_sum == 0) continue;

        float blk_scale = ldexpf(1.0f, e_tb - 2);
        for (int dp = 2 * b; dp <= 2 * b + 1; ++dp) {
            for (int c = 0; c < 16; ++c) {
                int32_t acc_i32 = 0;
                for (int g4 = 0; g4 < 4; ++g4) {
                    const uint8_t *qvec = vp->qs[sub][dp][g4];
                    for (int k4 = 0; k4 < 4; ++k4) {
                        uint8_t byte = qvec[4 * c + k4];
                        int8_t tv_lo = k_lut_s8_twice[byte & 0x0Fu];
                        int8_t tv_hi = k_lut_s8_twice[(byte >> 4) & 0x0Fu];
                        acc_i32 += (int32_t)pv_u8[4 * g4 + k4] * (int32_t)tv_lo;
                        acc_i32 += (int32_t)pv_u8[16 + 4 * g4 + k4] * (int32_t)tv_hi;
                    }
                }
                acc_out[dp * 16 + c] += (float)acc_i32 * blk_scale;
            }
        }
    }
}

int lut_kv_attention_decode_scalar(const lut_kv_cache_t * restrict cache,
                                   const float * restrict q_in,
                                   int n_q,
                                   float scale,
                                   float blasst_threshold_scale_factor,
                                   float * restrict out,
                                   lut_kv_profile_t * restrict prof) {
    if (!cache || !q_in || !out || n_q <= 0 || cache->l_kv <= 0) return -1;
    float tau_log2 = lut_kv_blasst_log2_thresh(blasst_threshold_scale_factor, cache->l_kv);
    if (isnan(tau_log2)) return -1;
    init_static_tables();
    double t_start = prof ? now_seconds() : 0.0;
    if (prof) memset(prof, 0, sizeof(*prof));

    int total_pages = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    int full_k_pages = cache->num_full_k_pages;

    for (int qi = 0; qi < n_q; ++qi) {
        prepared_q_t pq;
        prepare_query_lut(cache, q_in + (size_t)qi * LUT_KV_D_HEAD, scale, &pq);

        float row_max = -INFINITY;
        float denominator = 0.0f;
        float acc_out[128];
        memset(acc_out, 0, sizeof(acc_out));

        for (int p = 0; p < total_pages; ++p) {
            int base_tok = p * LUT_KV_PAGE_TOKENS;
            int page_cnt = (cache->l_kv - base_tok < LUT_KV_PAGE_TOKENS)
                               ? (cache->l_kv - base_tok)
                               : LUT_KV_PAGE_TOKENS;
            float scores[64];

            if (p < full_k_pages) {
                const lut_k_page64_t *kp = &cache->k_pages[p];
                for (int t = 0; t < page_cnt; ++t) scores[t] = 0.0f;
                for (int b = 0; b < 4; ++b) {
                    float ls = pq.lut_scale_log2[b];
                    for (int t = 0; t < page_cnt; ++t) {
                        int slot = k_tok_byte_slot(t);
                        int sum_u = 0;
                        for (int sg = 0; sg < 8; ++sg) {
                            uint8_t pk = kp->codes[b][sg][slot];
                            uint8_t u0 = pq.lut_u8[b][sg][pk & 0x0Fu];
                            uint8_t u1 = pq.lut_u8[b][sg][(pk >> 4) & 0x0Fu];
                            sum_u += (int)u0 + 2 * (int)u1;
                        }
                        float hs = fp16_bits_to_fp32(kp->half_scales[b][t]);
                        scores[t] = accumulate_k_score(scores[t], sum_u - 1008, hs * ls);
                    }
                }
                if (p == 0 && cache->k_sink_len > 0) {
                    for (int t = 0; t < cache->k_sink_len; ++t) {
                        const float *kr = cache->k_sink + (size_t)t * LUT_KV_D_HEAD;
                        float dot = 0.0f;
                        for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq.q_perm[j] * kr[j];
                        scores[t] = dot;
                    }
                }
                for (int t = page_cnt; t < 64; ++t) scores[t] = -INFINITY;
            } else {
                int tail_offset = (p - full_k_pages) * LUT_KV_PAGE_TOKENS;
                for (int t = 0; t < page_cnt; ++t) {
                    const float *kr = cache->k_tail + (size_t)(tail_offset + t) * LUT_KV_D_HEAD;
                    float dot = 0.0f;
                    for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq.q_perm[j] * kr[j];
                    scores[t] = dot;
                }
                for (int t = page_cnt; t < 64; ++t) scores[t] = -INFINITY;
            }

            float p_sub0 = -INFINITY, p_sub1 = -INFINITY;
            int cnt0 = page_cnt < 32 ? page_cnt : 32;
            int cnt1 = page_cnt > 32 ? (page_cnt - 32) : 0;
            for (int t = 0; t < cnt0; ++t) if (scores[t] > p_sub0) p_sub0 = scores[t];
            for (int t = 0; t < cnt1; ++t) if (scores[32 + t] > p_sub1) p_sub1 = scores[32 + t];
            float page_max = p_sub0 > p_sub1 ? p_sub0 : p_sub1;

            int n_subs = (cnt1 > 0) ? 2 : 1;
            if (prof) prof->pages_total++;

            /* Zero-error page-level V-load skip fast path for exact B_c = 32 BLASST Algorithm 1:
             * Since tau_log2 <= 0, `page_max - row_max < tau_log2` iff every valid 32-token
             * block in page `p` skips without modifying `row_max`.
             */
            if (p > 0 && (page_max - row_max) < tau_log2) {
                if (prof) {
                    prof->pages_skipped++;
                    prof->groups_total   += (uint64_t)n_subs;
                    prof->groups_skipped += (uint64_t)n_subs;
                }
                continue;
            }

            const lut_v_page64_t *vp = &cache->v_pages[p];
            int   cnt_arr[2]   = {cnt0, cnt1};
            float p_sub_arr[2] = {p_sub0, p_sub1};
            for (int sub = 0; sub < n_subs; ++sub) {
                float p_sub = p_sub_arr[sub];
                if (prof) prof->groups_total++;

                /* Exact BLASST Algorithm 1 (lines 7-14) on 32-token block j = 2*p + sub. */
                if (p == 0 && sub == 0) {
                    row_max = p_sub;
                } else if (p_sub > row_max) {
                    float alpha = exp2f(row_max - p_sub);
                    denominator *= alpha;
                    for (int j = 0; j < 128; ++j) acc_out[j] *= alpha;
                    row_max = p_sub;
                } else if ((p_sub - row_max) < tau_log2) {
                    if (prof) prof->groups_skipped++;
                    continue;
                }

                eval_sub32_softp_pv_scalar(scores + sub * 32, cnt_arr[sub], p_sub, row_max,
                                           vp, sub, &denominator, acc_out);
            }
        }

        float inv_den = denominator > 0.0f ? (1.0f / denominator) : 0.0f;
        float *out_row = out + (size_t)qi * LUT_KV_D_HEAD;
        for (int j = 0; j < 128; ++j) out_row[j] = acc_out[j] * inv_den;
    }

    if (prof) prof->total_us = (now_seconds() - t_start) * 1e6;
    return 0;
}

/* ========================================================================== *
 * 5. Ice Lake AVX-512F/BW/DQ/VL/VBMI/VNNI/FMA/F16C Fused Microkernel (v2)    *
 * ========================================================================== */

#if LUT_KV_AVX512_BUILD

LUT_KV_ALWAYS_INLINE float hmax_ps_512(__m512 v) {
    __m256 lo = _mm512_castps512_ps256(v);
    __m256 hi = _mm512_extractf32x8_ps(v, 1);
    __m256 m256 = _mm256_max_ps(lo, hi);
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
    return _mm_cvtss_f32(m128);
}

/* Port-balanced 64-token INT2 T-MAC scorer:
 *   - Even bytes (`& 0x00FF`, Port 0/5) = tokens `0..31` directly in `uint16`!
 *   - Odd bytes (`srli_epi16(8)`, Port 0!) = tokens `32..63` directly in `uint16`!
 *   - Eliminates ALL 24 Port-5-only `vextracti64x4` + `vpmovzxbw` per 32-dim block!
 * CPUID: AVX512F, AVX512BW, AVX512VL, FMA, F16C
 */
LUT_KV_ALWAYS_INLINE void score_k_page64_avx512(const prepared_q_t * restrict pq,
                                                const lut_k_page64_t * restrict kp,
                                                __m512 *s0, __m512 *s1,
                                                __m512 *s2, __m512 *s3) {
    const __m512i v_0f   = _mm512_set1_epi8(0x0F);
    const __m512i v_00ff = _mm512_set1_epi16(0x00FF);
    const __m512i v_bias = _mm512_set1_epi16(1008);

    __m512 f0 = _mm512_setzero_ps(), f1 = _mm512_setzero_ps();
    __m512 f2 = _mm512_setzero_ps(), f3 = _mm512_setzero_ps();

    for (int b = 0; b < 4; ++b) {
        __m512i acc_lo = _mm512_setzero_si512(); /* tokens 0..31  (even bytes) */
        __m512i acc_hi = _mm512_setzero_si512(); /* tokens 32..63 (odd bytes)  */

        #pragma GCC unroll 8
        for (int sg = 0; sg < 8; ++sg) {
            __m512i zlut = _mm512_broadcast_i32x4(
                _mm_load_si128((const __m128i *)pq->lut_u8[b][sg]));
            __m512i pk   = _mm512_load_si512(kp->codes[b][sg]);
            __m512i idx0 = _mm512_and_si512(pk, v_0f);
            __m512i idx1 = _mm512_and_si512(_mm512_srli_epi16(pk, 4), v_0f);

            __m512i u0 = _mm512_shuffle_epi8(zlut, idx0);
            __m512i u1 = _mm512_shuffle_epi8(zlut, idx1);
            __m512i u  = _mm512_add_epi8(u0, _mm512_add_epi8(u1, u1));

            acc_lo = _mm512_add_epi16(acc_lo, _mm512_and_si512(u, v_00ff));
            acc_hi = _mm512_add_epi16(acc_hi, _mm512_srli_epi16(u, 8));
        }

        __m512i s_lo16 = _mm512_sub_epi16(acc_lo, v_bias);
        __m512i s_hi16 = _mm512_sub_epi16(acc_hi, v_bias);

        __m512 v_ls = _mm512_set1_ps(pq->lut_scale_log2[b]);
        __m512 hs0 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] +  0))));
        __m512 hs1 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 16))));
        __m512 hs2 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 32))));
        __m512 hs3 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 48))));

        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s_lo16))),      hs0, f0);
        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s_lo16, 1))), hs1, f1);
        f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s_hi16))),      hs2, f2);
        f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s_hi16, 1))), hs3, f3);
    }

    *s0 = f0; *s1 = f1; *s2 = f2; *s3 = f3;
}

LUT_KV_TARGET_AVX512
static void score_k_tail_avx512(const float * restrict q_perm_scaled,
                                const float * restrict k_tail,
                                int page_cnt,
                                __m512 *s0, __m512 *s1, __m512 *s2, __m512 *s3) {
    float scores[64] __attribute__((aligned(64)));
    __m512 q0 = _mm512_load_ps(q_perm_scaled +   0), q1 = _mm512_load_ps(q_perm_scaled +  16);
    __m512 q2 = _mm512_load_ps(q_perm_scaled +  32), q3 = _mm512_load_ps(q_perm_scaled +  48);
    __m512 q4 = _mm512_load_ps(q_perm_scaled +  64), q5 = _mm512_load_ps(q_perm_scaled +  80);
    __m512 q6 = _mm512_load_ps(q_perm_scaled +  96), q7 = _mm512_load_ps(q_perm_scaled + 112);

    for (int t = 0; t < page_cnt; ++t) {
        const float *kr = k_tail + (size_t)t * 128;
        __m512 a0 = _mm512_mul_ps(q0, _mm512_load_ps(kr +   0));
        __m512 a1 = _mm512_mul_ps(q1, _mm512_load_ps(kr +  16));
        __m512 a2 = _mm512_mul_ps(q2, _mm512_load_ps(kr +  32));
        __m512 a3 = _mm512_mul_ps(q3, _mm512_load_ps(kr +  48));
        a0 = _mm512_fmadd_ps(q4, _mm512_load_ps(kr +  64), a0);
        a1 = _mm512_fmadd_ps(q5, _mm512_load_ps(kr +  80), a1);
        a2 = _mm512_fmadd_ps(q6, _mm512_load_ps(kr +  96), a2);
        a3 = _mm512_fmadd_ps(q7, _mm512_load_ps(kr + 112), a3);
        __m512 sum = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
        scores[t] = _mm512_reduce_add_ps(sum);
    }
    for (int t = page_cnt; t < 64; ++t) scores[t] = -INFINITY;
    *s0 = _mm512_load_ps(scores +  0);
    *s1 = _mm512_load_ps(scores + 16);
    *s2 = _mm512_load_ps(scores + 32);
    *s3 = _mm512_load_ps(scores + 48);
}

/* Pure register `vpsadbw` horizontal reduction (zero stack store-forwarding stalls!).
 * CPUID: AVX512F, AVX512BW, AVX512VBMI
 */
LUT_KV_ALWAYS_INLINE void encode_64_mxfp4_weights_avx512(
    __m512 ua_lo, __m512 ua_hi, float ep_a, __mmask16 mask_a_lo, __mmask16 mask_a_hi,
    __m512 ub_lo, __m512 ub_hi, float ep_b, __mmask16 mask_b_lo, __mmask16 mask_b_hi,
    __m512i lut_lo, __m512i lut_hi,
    uint8_t * restrict dst64, int * restrict sum_a, int * restrict sum_b) {
    const __m512  v_28   = _mm512_set1_ps(28.0f);
    const __m512  v_58   = _mm512_set1_ps(58.0f);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_127  = _mm512_set1_epi8(127);

    __m512 v_epa = _mm512_set1_ps(ep_a);
    __m512 v_epb = _mm512_set1_ps(ep_b);

    __m512i i0 = _mm512_max_epi32(v_zero, _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_sub_ps(ua_lo, v_epa), v_28, v_58)));
    __m512i i1 = _mm512_max_epi32(v_zero, _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_sub_ps(ua_hi, v_epa), v_28, v_58)));
    __m512i i2 = _mm512_max_epi32(v_zero, _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_sub_ps(ub_lo, v_epb), v_28, v_58)));
    __m512i i3 = _mm512_max_epi32(v_zero, _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_sub_ps(ub_hi, v_epb), v_28, v_58)));

    __m128i u8_0 = _mm512_cvtusepi32_epi8(i0);
    __m128i u8_1 = _mm512_cvtusepi32_epi8(i1);
    __m128i u8_2 = _mm512_cvtusepi32_epi8(i2);
    __m128i u8_3 = _mm512_cvtusepi32_epi8(i3);

    __m512i idx = _mm512_castsi128_si512(u8_0);
    idx = _mm512_inserti32x4(idx, u8_1, 1);
    idx = _mm512_inserti32x4(idx, u8_2, 2);
    idx = _mm512_inserti32x4(idx, u8_3, 3);
    idx = _mm512_min_epu8(idx, v_127);

    __mmask64 valid_m = ((uint64_t)mask_a_lo) |
                        (((uint64_t)mask_a_hi) << 16) |
                        (((uint64_t)mask_b_lo) << 32) |
                        (((uint64_t)mask_b_hi) << 48);
    __m512i p2 = _mm512_maskz_permutex2var_epi8(valid_m, lut_lo, idx, lut_hi);
    _mm512_store_si512(dst64, p2);

    __m512i sad    = _mm512_sad_epu8(p2, v_zero);
    __m256i sad_lo = _mm512_castsi512_si256(sad);
    __m256i sad_hi = _mm512_extracti64x4_epi64(sad, 1);
    __m128i a128   = _mm_add_epi64(_mm256_castsi256_si128(sad_lo), _mm256_extracti128_si256(sad_lo, 1));
    __m128i b128   = _mm_add_epi64(_mm256_castsi256_si128(sad_hi), _mm256_extracti128_si256(sad_hi, 1));
    *sum_a = (int)_mm_cvtsi128_si64(a128) + (int)_mm_extract_epi64(a128, 1);
    *sum_b = (int)_mm_cvtsi128_si64(b128) + (int)_mm_extract_epi64(b128, 1);
}

/* Single 32-element denominator mass lookup in YMM/ZMM without touching memory. */
LUT_KV_ALWAYS_INLINE int encode_32_denom_sum_avx512(
    __m512 u_lo, __m512 u_hi, float ep, __mmask16 mask_lo, __mmask16 mask_hi,
    __m512i lut_lo, __m512i lut_hi) {
    const __m512  v_28   = _mm512_set1_ps(28.0f);
    const __m512  v_58   = _mm512_set1_ps(58.0f);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m256i v_127y = _mm256_set1_epi8(127);
    __m512 v_ep = _mm512_set1_ps(ep);

    __m512i i0 = _mm512_max_epi32(v_zero, _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_sub_ps(u_lo, v_ep), v_28, v_58)));
    __m512i i1 = _mm512_max_epi32(v_zero, _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_sub_ps(u_hi, v_ep), v_28, v_58)));
    __m128i u8_0 = _mm512_cvtusepi32_epi8(i0);
    __m128i u8_1 = _mm512_cvtusepi32_epi8(i1);
    __m256i idx256 = _mm256_min_epu8(
        _mm256_inserti128_si256(_mm256_castsi128_si256(u8_0), u8_1, 1), v_127y);

    __mmask64 valid_m = ((uint64_t)mask_lo) | (((uint64_t)mask_hi) << 16);
    __m512i p2 = _mm512_maskz_permutex2var_epi8(valid_m, lut_lo, _mm512_castsi256_si512(idx256), lut_hi);
    __m256i sad_lo = _mm256_sad_epu8(_mm512_castsi512_si256(p2), _mm256_setzero_si256());
    __m128i a128   = _mm_add_epi64(_mm256_castsi256_si128(sad_lo), _mm256_extracti128_si256(sad_lo, 1));
    return (int)_mm_cvtsi128_si64(a128) + (int)_mm_extract_epi64(a128, 1);
}

/* Execute TWO 16-channel panels (`2*b` and `2*b+1`) back-to-back while broadcasting `pa8[0..7]` ONCE!
 * CPUID: AVX512F, AVX512BW, AVX512VNNI, FMA
 */
LUT_KV_ALWAYS_INLINE void vnni_pv_pair32_avx512(__m512 *acc_even,
                                                __m512 *acc_odd,
                                                const uint32_t * restrict pa8,
                                                const uint8_t qs_even[4][64],
                                                const uint8_t qs_odd[4][64],
                                                float blk_scale,
                                                __m512i v_s8_lut,
                                                __m512i v_0f) {
    __m512i p0 = _mm512_set1_epi32((int32_t)pa8[0]);
    __m512i p1 = _mm512_set1_epi32((int32_t)pa8[1]);
    __m512i p2 = _mm512_set1_epi32((int32_t)pa8[2]);
    __m512i p3 = _mm512_set1_epi32((int32_t)pa8[3]);
    __m512i p4 = _mm512_set1_epi32((int32_t)pa8[4]);
    __m512i p5 = _mm512_set1_epi32((int32_t)pa8[5]);
    __m512i p6 = _mm512_set1_epi32((int32_t)pa8[6]);
    __m512i p7 = _mm512_set1_epi32((int32_t)pa8[7]);

    __m512i ia = _mm512_setzero_si512();
    __m512i ib = _mm512_setzero_si512();

    #define STEP_G4(g, p_lo, p_hi) do { \
        __m512i _ze = _mm512_load_si512(qs_even[g]); \
        __m512i _zo = _mm512_load_si512(qs_odd[g]);  \
        __m512i _be_lo = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_ze, v_0f)); \
        __m512i _be_hi = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_mm512_srli_epi16(_ze, 4), v_0f)); \
        __m512i _bo_lo = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_zo, v_0f)); \
        __m512i _bo_hi = _mm512_shuffle_epi8(v_s8_lut, _mm512_and_si512(_mm512_srli_epi16(_zo, 4), v_0f)); \
        ia = _mm512_dpbusd_epi32(ia, (p_lo), _be_lo); \
        ia = _mm512_dpbusd_epi32(ia, (p_hi), _be_hi); \
        ib = _mm512_dpbusd_epi32(ib, (p_lo), _bo_lo); \
        ib = _mm512_dpbusd_epi32(ib, (p_hi), _bo_hi); \
    } while (0)

    STEP_G4(0, p0, p4);
    STEP_G4(1, p1, p5);
    STEP_G4(2, p2, p6);
    STEP_G4(3, p3, p7);
    #undef STEP_G4

    __m512 v_sc = _mm512_set1_ps(blk_scale);
    *acc_even = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ia), v_sc, *acc_even);
    *acc_odd  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ib), v_sc, *acc_odd);
}

LUT_KV_ALWAYS_INLINE void fuse_v_exp32_avx512(__m512 u_lo, __m512 u_hi,
                                              const uint8_t exp32[32],
                                              __mmask16 valid_lo, __mmask16 valid_hi,
                                              __m512 *ut_lo, __m512 *ut_hi,
                                              __mmask16 *nz_lo, __mmask16 *nz_hi,
                                              float *p_tilde_out) {
    const __m512i v_127i = _mm512_set1_epi32(127);
    const __m512  v_ninf = _mm512_set1_ps(-1e30f);
    __m128i raw_lo = _mm_loadu_si128((const __m128i *)(exp32 +  0));
    __m128i raw_hi = _mm_loadu_si128((const __m128i *)(exp32 + 16));

    __mmask16 m_lo = valid_lo & _mm_cmpneq_epu8_mask(raw_lo, _mm_setzero_si128());
    __mmask16 m_hi = valid_hi & _mm_cmpneq_epu8_mask(raw_hi, _mm_setzero_si128());

    __m512 ev_lo = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(raw_lo), v_127i));
    __m512 ev_hi = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(raw_hi), v_127i));

    __m512 r_lo = _mm512_mask_add_ps(v_ninf, m_lo, u_lo, ev_lo);
    __m512 r_hi = _mm512_mask_add_ps(v_ninf, m_hi, u_hi, ev_hi);

    *ut_lo = r_lo;
    *ut_hi = r_hi;
    *nz_lo = m_lo;
    *nz_hi = m_hi;
    *p_tilde_out = hmax_ps_512(_mm512_max_ps(r_lo, r_hi));
}

/* Zero-spill register-pinned super-tile worker over pages `[p_start, p_end)` for 1 query.
 * Every helper inside is `always_inline` and the 2 sub-groups run in a single `for (sub=0..1)`
 * loop so `f0..f7` stay 100% in ZMM registers with zero stack spills or ABI calls!
 */
LUT_KV_TARGET_AVX512
static void decode_query_page_range_avx512(const lut_kv_cache_t * restrict cache,
                                           const prepared_q_t * restrict pq,
                                           int p_start, int p_end,
                                           float tau_log2,
                                           float * restrict row_max_io,
                                           float * restrict denom_io,
                                           float acc_mem[128],
                                           lut_kv_profile_t * restrict prof) {
    const __m512i lut_lo   = _mm512_load_si512(g_exp2_mxfp4_lut + 0);
    const __m512i lut_hi   = _mm512_load_si512(g_exp2_mxfp4_lut + 64);
    const __m512i v_s8_lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)k_lut_s8_twice));
    const __m512i v_0f     = _mm512_set1_epi8(0x0F);
    const __m512  v_ninf   = _mm512_set1_ps(-INFINITY);

    __m512 f0 = _mm512_load_ps(acc_mem +   0), f1 = _mm512_load_ps(acc_mem +  16);
    __m512 f2 = _mm512_load_ps(acc_mem +  32), f3 = _mm512_load_ps(acc_mem +  48);
    __m512 f4 = _mm512_load_ps(acc_mem +  64), f5 = _mm512_load_ps(acc_mem +  80);
    __m512 f6 = _mm512_load_ps(acc_mem +  96), f7 = _mm512_load_ps(acc_mem + 112);

    float row_max     = *row_max_io;
    float denominator = *denom_io;
    int full_k_pages  = cache->num_full_k_pages;

    for (int p = p_start; p < p_end; ++p) {
        if (p + 2 < full_k_pages) {
            _mm_prefetch((const char *)&cache->k_pages[p + 2], _MM_HINT_T1);
        }

        int base_tok = p * LUT_KV_PAGE_TOKENS;
        int page_cnt = (cache->l_kv - base_tok < LUT_KV_PAGE_TOKENS)
                           ? (cache->l_kv - base_tok)
                           : LUT_KV_PAGE_TOKENS;
        int cnt_arr[2] = {
            page_cnt < 32 ? page_cnt : 32,
            page_cnt > 32 ? (page_cnt - 32) : 0
        };

        __m512 s_vec[4];
        if (p < full_k_pages) {
            score_k_page64_avx512(pq, &cache->k_pages[p],
                                  &s_vec[0], &s_vec[1], &s_vec[2], &s_vec[3]);
            if (__builtin_expect(p == 0 && cache->k_sink_len > 0, 0)) {
                float s0_buf[16] __attribute__((aligned(64)));
                _mm512_store_ps(s0_buf, s_vec[0]);
                __m512 q0 = _mm512_load_ps(pq->q_perm +   0), q1 = _mm512_load_ps(pq->q_perm +  16);
                __m512 q2 = _mm512_load_ps(pq->q_perm +  32), q3 = _mm512_load_ps(pq->q_perm +  48);
                __m512 q4 = _mm512_load_ps(pq->q_perm +  64), q5 = _mm512_load_ps(pq->q_perm +  80);
                __m512 q6 = _mm512_load_ps(pq->q_perm +  96), q7 = _mm512_load_ps(pq->q_perm + 112);
                for (int t = 0; t < cache->k_sink_len; ++t) {
                    const float *kr = cache->k_sink + (size_t)t * LUT_KV_D_HEAD;
                    __m512 a0 = _mm512_mul_ps(q0, _mm512_load_ps(kr +   0));
                    __m512 a1 = _mm512_mul_ps(q1, _mm512_load_ps(kr +  16));
                    __m512 a2 = _mm512_mul_ps(q2, _mm512_load_ps(kr +  32));
                    __m512 a3 = _mm512_mul_ps(q3, _mm512_load_ps(kr +  48));
                    a0 = _mm512_fmadd_ps(q4, _mm512_load_ps(kr +  64), a0);
                    a1 = _mm512_fmadd_ps(q5, _mm512_load_ps(kr +  80), a1);
                    a2 = _mm512_fmadd_ps(q6, _mm512_load_ps(kr +  96), a2);
                    a3 = _mm512_fmadd_ps(q7, _mm512_load_ps(kr + 112), a3);
                    s0_buf[t] = _mm512_reduce_add_ps(
                        _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
                }
                s_vec[0] = _mm512_load_ps(s0_buf);
            }
        } else {
            int tail_offset = (p - full_k_pages) * LUT_KV_PAGE_TOKENS;
            score_k_tail_avx512(pq->q_perm,
                                cache->k_tail + (size_t)tail_offset * LUT_KV_D_HEAD,
                                page_cnt, &s_vec[0], &s_vec[1], &s_vec[2], &s_vec[3]);
        }

        if (__builtin_expect(page_cnt < 64, 0)) {
            __mmask16 m0 = cnt_arr[0] >= 16 ? 0xFFFFu : (__mmask16)((1u << cnt_arr[0]) - 1u);
            __mmask16 m1 = cnt_arr[0] > 16 ? (__mmask16)((1u << (cnt_arr[0] - 16)) - 1u) : 0u;
            __mmask16 m2 = cnt_arr[1] >= 16 ? 0xFFFFu : (__mmask16)((1u << cnt_arr[1]) - 1u);
            __mmask16 m3 = cnt_arr[1] > 16 ? (__mmask16)((1u << (cnt_arr[1] - 16)) - 1u) : 0u;
            s_vec[0] = _mm512_mask_mov_ps(v_ninf, m0, s_vec[0]);
            s_vec[1] = _mm512_mask_mov_ps(v_ninf, m1, s_vec[1]);
            s_vec[2] = _mm512_mask_mov_ps(v_ninf, m2, s_vec[2]);
            s_vec[3] = _mm512_mask_mov_ps(v_ninf, m3, s_vec[3]);
        }

        float p_sub_arr[2];
        p_sub_arr[0] = hmax_ps_512(_mm512_max_ps(s_vec[0], s_vec[1]));
        p_sub_arr[1] = cnt_arr[1] > 0 ? hmax_ps_512(_mm512_max_ps(s_vec[2], s_vec[3])) : -INFINITY;
        float page_max = p_sub_arr[0] > p_sub_arr[1] ? p_sub_arr[0] : p_sub_arr[1];

        int n_subs = (cnt_arr[1] > 0) ? 2 : 1;
        if (__builtin_expect(prof != NULL, 0)) prof->pages_total++;

        /* Zero-error page-level V-load skip fast path for exact B_c = 32 BLASST Algorithm 1:
         * Since tau_log2 <= 0, `page_max - row_max < tau_log2` iff both 32-token blocks skip
         * without changing `row_max`, avoiding any load from `cache->v_pages[p]`.
         */
        if (p > 0 && (page_max - row_max) < tau_log2) {
            if (__builtin_expect(prof != NULL, 0)) {
                prof->pages_skipped++;
                prof->groups_total   += (uint64_t)n_subs;
                prof->groups_skipped += (uint64_t)n_subs;
            }
            continue;
        }

        const lut_v_page64_t *vp = &cache->v_pages[p];
        for (int sub = 0; sub < n_subs; ++sub) {
            int valid_cnt = cnt_arr[sub];
            float p_sub   = p_sub_arr[sub];
            if (__builtin_expect(prof != NULL, 0)) prof->groups_total++;

            /* Exact BLASST Algorithm 1 (lines 7-14) on 32-token block j = 2*p + sub. */
            if (__builtin_expect(p == 0 && sub == 0, 0)) {
                row_max = p_sub;
            } else if (__builtin_expect(p_sub > row_max, 0)) {
                float alpha = exp2f(row_max - p_sub);
                denominator *= alpha;
                __m512 valpha = _mm512_set1_ps(alpha);
                f0 = _mm512_mul_ps(f0, valpha); f1 = _mm512_mul_ps(f1, valpha);
                f2 = _mm512_mul_ps(f2, valpha); f3 = _mm512_mul_ps(f3, valpha);
                f4 = _mm512_mul_ps(f4, valpha); f5 = _mm512_mul_ps(f5, valpha);
                f6 = _mm512_mul_ps(f6, valpha); f7 = _mm512_mul_ps(f7, valpha);
                row_max = p_sub;
            } else if ((p_sub - row_max) < tau_log2) {
                if (__builtin_expect(prof != NULL, 0)) prof->groups_skipped++;
                continue;
            }

            __mmask16 m_lo = 0xFFFFu, m_hi = 0xFFFFu;
            if (__builtin_expect(valid_cnt < 32, 0)) {
                m_lo = valid_cnt >= 16 ? 0xFFFFu : (__mmask16)((1u << valid_cnt) - 1u);
                m_hi = valid_cnt > 16 ? (__mmask16)((1u << (valid_cnt - 16)) - 1u) : 0u;
            }

            __m512 v_rmax = _mm512_set1_ps(row_max);
            __m512 u_lo   = _mm512_sub_ps(s_vec[2 * sub + 0], v_rmax);
            __m512 u_hi   = _mm512_sub_ps(s_vec[2 * sub + 1], v_rmax);

            float fl_p = _mm_cvtss_f32(
                _mm_round_ss(_mm_setzero_ps(), _mm_set_ss(p_sub - row_max),
                             _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)) - 2.0f;
            if (fl_p < -127.0f) fl_p = -127.0f;
            else if (fl_p > 127.0f) fl_p = 127.0f;

            int sum_p2 = encode_32_denom_sum_avx512(u_lo, u_hi, fl_p, m_lo, m_hi, lut_lo, lut_hi);
            if (sum_p2 == 0) {
                continue;
            }
            denominator += _mm_cvtss_f32(
                _mm_scalef_ss(_mm_set_ss((float)sum_p2), _mm_set_ss(fl_p - 1.0f)));

            /* Pair (b=0, b=1) -> panels (f0,f1) & (f2,f3) */
            {
                __m512 ut0_lo, ut0_hi, ut1_lo, ut1_hi;
                __mmask16 nz0_lo, nz0_hi, nz1_lo, nz1_hi;
                float pt0, pt1;
                fuse_v_exp32_avx512(u_lo, u_hi, vp->exp[sub][0], m_lo, m_hi,
                                    &ut0_lo, &ut0_hi, &nz0_lo, &nz0_hi, &pt0);
                fuse_v_exp32_avx512(u_lo, u_hi, vp->exp[sub][1], m_lo, m_hi,
                                    &ut1_lo, &ut1_hi, &nz1_lo, &nz1_hi, &pt1);

                __m128 v_et = _mm_sub_ps(
                    _mm_round_ps(_mm_setr_ps(pt0, pt1, 0.0f, 0.0f), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC),
                    _mm_set1_ps(2.0f));
                v_et = _mm_max_ps(_mm_set1_ps(-127.0f), _mm_min_ps(_mm_set1_ps(127.0f), v_et));
                float et0 = _mm_cvtss_f32(v_et);
                float et1 = _mm_cvtss_f32(_mm_movehdup_ps(v_et));

                uint8_t pv64[64] __attribute__((aligned(64)));
                int sum0 = 0, sum1 = 0;
                encode_64_mxfp4_weights_avx512(
                    ut0_lo, ut0_hi, et0, nz0_lo, nz0_hi,
                    ut1_lo, ut1_hi, et1, nz1_lo, nz1_hi,
                    lut_lo, lut_hi, pv64, &sum0, &sum1);

                if (sum0 > 0 && pt0 > -1e20f) {
                    float sc0 = _mm_cvtss_f32(_mm_scalef_ss(_mm_set_ss(1.0f), _mm_set_ss(et0 - 2.0f)));
                    vnni_pv_pair32_avx512(&f0, &f1, (const uint32_t *)(pv64 +  0),
                                          vp->qs[sub][0], vp->qs[sub][1], sc0, v_s8_lut, v_0f);
                }
                if (sum1 > 0 && pt1 > -1e20f) {
                    float sc1 = _mm_cvtss_f32(_mm_scalef_ss(_mm_set_ss(1.0f), _mm_set_ss(et1 - 2.0f)));
                    vnni_pv_pair32_avx512(&f2, &f3, (const uint32_t *)(pv64 + 32),
                                          vp->qs[sub][2], vp->qs[sub][3], sc1, v_s8_lut, v_0f);
                }
            }

            /* Pair (b=2, b=3) -> panels (f4,f5) & (f6,f7) */
            {
                __m512 ut2_lo, ut2_hi, ut3_lo, ut3_hi;
                __mmask16 nz2_lo, nz2_hi, nz3_lo, nz3_hi;
                float pt2, pt3;
                fuse_v_exp32_avx512(u_lo, u_hi, vp->exp[sub][2], m_lo, m_hi,
                                    &ut2_lo, &ut2_hi, &nz2_lo, &nz2_hi, &pt2);
                fuse_v_exp32_avx512(u_lo, u_hi, vp->exp[sub][3], m_lo, m_hi,
                                    &ut3_lo, &ut3_hi, &nz3_lo, &nz3_hi, &pt3);

                __m128 v_et = _mm_sub_ps(
                    _mm_round_ps(_mm_setr_ps(pt2, pt3, 0.0f, 0.0f), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC),
                    _mm_set1_ps(2.0f));
                v_et = _mm_max_ps(_mm_set1_ps(-127.0f), _mm_min_ps(_mm_set1_ps(127.0f), v_et));
                float et2 = _mm_cvtss_f32(v_et);
                float et3 = _mm_cvtss_f32(_mm_movehdup_ps(v_et));

                uint8_t pv64[64] __attribute__((aligned(64)));
                int sum2 = 0, sum3 = 0;
                encode_64_mxfp4_weights_avx512(
                    ut2_lo, ut2_hi, et2, nz2_lo, nz2_hi,
                    ut3_lo, ut3_hi, et3, nz3_lo, nz3_hi,
                    lut_lo, lut_hi, pv64, &sum2, &sum3);

                if (sum2 > 0 && pt2 > -1e20f) {
                    float sc2 = _mm_cvtss_f32(_mm_scalef_ss(_mm_set_ss(1.0f), _mm_set_ss(et2 - 2.0f)));
                    vnni_pv_pair32_avx512(&f4, &f5, (const uint32_t *)(pv64 +  0),
                                          vp->qs[sub][4], vp->qs[sub][5], sc2, v_s8_lut, v_0f);
                }
                if (sum3 > 0 && pt3 > -1e20f) {
                    float sc3 = _mm_cvtss_f32(_mm_scalef_ss(_mm_set_ss(1.0f), _mm_set_ss(et3 - 2.0f)));
                    vnni_pv_pair32_avx512(&f6, &f7, (const uint32_t *)(pv64 + 32),
                                          vp->qs[sub][6], vp->qs[sub][7], sc3, v_s8_lut, v_0f);
                }
            }
        }
    }

    _mm512_store_ps(acc_mem +   0, f0); _mm512_store_ps(acc_mem +  16, f1);
    _mm512_store_ps(acc_mem +  32, f2); _mm512_store_ps(acc_mem +  48, f3);
    _mm512_store_ps(acc_mem +  64, f4); _mm512_store_ps(acc_mem +  80, f5);
    _mm512_store_ps(acc_mem +  96, f6); _mm512_store_ps(acc_mem + 112, f7);
    *row_max_io = row_max;
    *denom_io   = denominator;
}

#define GQA_TILE_MAX 4
#define SUPER_PAGES  2 /* 2 pages * 64 tok = 128 tok (~13.5 KiB K+V < 48 KiB L1d across 4 GQA heads!) */

LUT_KV_TARGET_AVX512
static int lut_kv_attention_decode_avx512_impl(const lut_kv_cache_t * restrict cache,
                                               const float * restrict q_in,
                                               int n_q,
                                               float scale,
                                               float tau_log2,
                                               float * restrict out,
                                               lut_kv_profile_t * restrict prof) {
    double t_start = prof ? now_seconds() : 0.0;
    if (prof) memset(prof, 0, sizeof(*prof));

    int total_pages = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;

    for (int q_base = 0; q_base < n_q; q_base += GQA_TILE_MAX) {
        int q_cnt = (n_q - q_base < GQA_TILE_MAX) ? (n_q - q_base) : GQA_TILE_MAX;
        prepared_q_t pq[GQA_TILE_MAX];
        float row_max[GQA_TILE_MAX];
        float denominator[GQA_TILE_MAX];
        float acc_mem[GQA_TILE_MAX][128] __attribute__((aligned(64)));

        for (int q = 0; q < q_cnt; ++q) {
            prepare_query_lut(cache, q_in + (size_t)(q_base + q) * LUT_KV_D_HEAD, scale, &pq[q]);
            row_max[q]     = -INFINITY;
            denominator[q] = 0.0f;
            memset(acc_mem[q], 0, sizeof(acc_mem[q]));
        }

        if (q_cnt == 1) {
            /* MHA single-query fast path: f0..f7 stay in ZMM registers across ALL pages! */
            decode_query_page_range_avx512(cache, &pq[0], 0, total_pages, tau_log2,
                                           &row_max[0], &denominator[0], acc_mem[0], prof);
        } else {
            /* GQA multi-query L1d-super-tiled path: 128-token super-tiles stay warm in L1d
             * across all `q_cnt` GQA heads while `f0..f7` stay in registers!
             */
            for (int sp = 0; sp < total_pages; sp += SUPER_PAGES) {
                int p_end = (sp + SUPER_PAGES < total_pages) ? (sp + SUPER_PAGES) : total_pages;
                for (int q = 0; q < q_cnt; ++q) {
                    decode_query_page_range_avx512(cache, &pq[q], sp, p_end, tau_log2,
                                                   &row_max[q], &denominator[q], acc_mem[q], prof);
                }
            }
        }

        for (int q = 0; q < q_cnt; ++q) {
            float inv_den = denominator[q] > 0.0f ? (1.0f / denominator[q]) : 0.0f;
            __m512 v_inv = _mm512_set1_ps(inv_den);
            __m512 o0 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +   0), v_inv);
            __m512 o1 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +  16), v_inv);
            __m512 o2 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +  32), v_inv);
            __m512 o3 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +  48), v_inv);
            __m512 o4 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +  64), v_inv);
            __m512 o5 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +  80), v_inv);
            __m512 o6 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] +  96), v_inv);
            __m512 o7 = _mm512_mul_ps(_mm512_load_ps(acc_mem[q] + 112), v_inv);

            /* No inverse FWHT needed: V cache is unrotated! */
            float *dst = out + (size_t)(q_base + q) * LUT_KV_D_HEAD;
            _mm512_storeu_ps(dst +   0, o0); _mm512_storeu_ps(dst +  16, o1);
            _mm512_storeu_ps(dst +  32, o2); _mm512_storeu_ps(dst +  48, o3);
            _mm512_storeu_ps(dst +  64, o4); _mm512_storeu_ps(dst +  80, o5);
            _mm512_storeu_ps(dst +  96, o6); _mm512_storeu_ps(dst + 112, o7);
        }
    }

    _mm256_zeroupper();

    if (prof) prof->total_us = (now_seconds() - t_start) * 1e6;
    return 0;
}

#elif LUT_KV_NEON_BUILD
#include "lut_kv_neon_decode.inc"
#endif

int lut_kv_attention_decode(const lut_kv_cache_t * restrict cache,
                            const float * restrict q_in,
                            int n_q,
                            float scale,
                            float blasst_threshold_scale_factor,
                            float * restrict out,
                            lut_kv_profile_t * restrict prof) {
    if (!cache || !q_in || !out || n_q <= 0 || cache->l_kv <= 0) return -1;
    float tau_log2 = lut_kv_blasst_log2_thresh(blasst_threshold_scale_factor, cache->l_kv);
    if (isnan(tau_log2)) return -1;
    init_static_tables();
#if LUT_KV_AVX512_BUILD
    if (lut_kv_has_avx512()) {
        return lut_kv_attention_decode_avx512_impl(
            cache, q_in, n_q, scale, tau_log2, out, prof);
    }
#elif LUT_KV_NEON_BUILD
    if (lut_kv_has_neon_dotprod())
        return decode_neon(cache, q_in, n_q, scale, tau_log2, out, prof);
#endif
    return lut_kv_attention_decode_scalar(
        cache, q_in, n_q, scale, blasst_threshold_scale_factor, out, prof);
}

/* ========================================================================== *
 * 6. Page-Level Pack & Paged / Split-KV Attention Primitives                 *
 * ========================================================================== */

void lut_kv_center_permute_rows(const float * restrict k_src,
                                int n_rows,
                                const lut_kv_calib_t * restrict calib,
                                float * restrict dst) {
    if (!k_src || !dst || n_rows <= 0) return;
    if (calib) {
        center_permute_rows128(k_src, calib->mu_k, calib->perm, n_rows, dst);
    } else {
        memcpy(dst, k_src, (size_t)n_rows * LUT_KV_D_HEAD * sizeof(float));
    }
}

int lut_kv_pack_k_page64(const float * restrict k_rows,
                         int count,
                         int skip_prefix,
                         const lut_kv_calib_t * restrict calib,
                         int mse_clip_search,
                         lut_k_page64_t * restrict dst) {
    if (!k_rows || !dst || count <= 0 || count > LUT_KV_PAGE_TOKENS ||
        skip_prefix < 0 || skip_prefix > count) {
        return -1;
    }
    init_static_tables();
    if (calib) {
        float k_work[LUT_KV_PAGE_TOKENS * LUT_KV_D_HEAD] __attribute__((aligned(64)));
        center_permute_rows128(k_rows, calib->mu_k, calib->perm, count, k_work);
        pack_k_page64(k_work, count, skip_prefix, mse_clip_search, dst);
    } else {
        pack_k_page64(k_rows, count, skip_prefix, mse_clip_search, dst);
    }
    return 0;
}

int lut_kv_pack_v_page64(const float * restrict v_rows,
                         int count,
                         int mse_scale_search,
                         lut_v_page64_t * restrict dst) {
    if (!v_rows || !dst || count <= 0 || count > LUT_KV_PAGE_TOKENS) {
        return -1;
    }
    init_static_tables();
    pack_v_page64(v_rows, count, mse_scale_search, dst);
    return 0;
}

int lut_kv_pack_sink_k(const float * restrict k_rows,
                       int n_sink,
                       const lut_kv_calib_t * restrict calib,
                       float * restrict k_sink_dst) {
    if (n_sink < 0 || n_sink > LUT_KV_MAX_SINK) return -1;
    if (n_sink == 0) return 0;
    if (!k_rows || !k_sink_dst) return -1;
    for (int t = 0; t < n_sink; ++t) {
        const float *src_row = k_rows + (size_t)t * LUT_KV_D_HEAD;
        float       *dst_row = k_sink_dst + (size_t)t * LUT_KV_D_HEAD;
        if (calib) {
            for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
                uint8_t c = calib->perm[i];
                dst_row[i] = fp16_bits_to_fp32(fp32_to_fp16_bits(src_row[c] - calib->mu_k[c]));
            }
        } else {
            for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
                dst_row[i] = fp16_bits_to_fp32(fp32_to_fp16_bits(src_row[i]));
            }
        }
    }
    return 0;
}

void lut_kv_prepare_q(const lut_kv_calib_t * restrict calib,
                      const float * restrict q_row,
                      float scale,
                      lut_kv_prepared_q_t * restrict pq_out) {
    if (!q_row || !pq_out) return;
    prepare_query_lut_raw(calib ? calib->perm : NULL, calib != NULL, q_row, scale, pq_out);
}

void lut_kv_partial_init(lut_kv_partial_t * restrict part) {
    if (!part) return;
    memset(part->acc, 0, sizeof(part->acc));
    part->row_max     = -INFINITY;
    part->denominator = 0.0f;
}

static void score_sealed_scalar(const lut_k_page64_t *kp, const float *k_sink, int k_sink_len,
                                const lut_kv_prepared_q_t *pq, float scores[64]) {
    memset(scores, 0, 64 * sizeof(float));

    for (int b = 0; b < 4; ++b) {
        float ls = pq->lut_scale_log2[b];
        for (int t = 0; t < 64; ++t) {
            int slot = k_tok_byte_slot(t);
            int sum_u = 0;
            for (int sg = 0; sg < 8; ++sg) {
                uint8_t pk = kp->codes[b][sg][slot];
                uint8_t u0 = pq->lut_u8[b][sg][pk & 0x0Fu];
                uint8_t u1 = pq->lut_u8[b][sg][(pk >> 4) & 0x0Fu];
                sum_u += (int)u0 + 2 * (int)u1;
            }
            float hs = fp16_bits_to_fp32(kp->half_scales[b][t]);
            scores[t] = accumulate_k_score(scores[t], sum_u - 1008, hs * ls);
        }
    }
    if (k_sink_len > 0) {
        for (int t = 0; t < k_sink_len; ++t) {
            const float *kr = k_sink + (size_t)t * LUT_KV_D_HEAD;
            float dot = 0.0f;
            for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq->q_perm[j] * kr[j];
            scores[t] = dot;
        }
    }
}

static void consume_sealed_scalar(const lut_v_page64_t *vp, const float scores[64], float tau_log2,
                                  lut_kv_partial_t *part, lut_kv_profile_t *prof) {
    float row_max = part->row_max, denominator = part->denominator;
    float *acc_out = part->acc;
    float p_sub0 = -INFINITY, p_sub1 = -INFINITY;
    for (int t = 0; t < 32; ++t) if (scores[t] > p_sub0) p_sub0 = scores[t];
    for (int t = 0; t < 32; ++t) if (scores[32 + t] > p_sub1) p_sub1 = scores[32 + t];
    float page_max = p_sub0 > p_sub1 ? p_sub0 : p_sub1;

    if (prof) prof->pages_total++;
    if (row_max > -INFINITY && (page_max - row_max) < tau_log2) {
        if (prof) {
            prof->pages_skipped++;
            prof->groups_total   += 2u;
            prof->groups_skipped += 2u;
        }
        return;
    }

    float p_sub_arr[2] = {p_sub0, p_sub1};
    for (int sub = 0; sub < 2; ++sub) {
        float p_sub = p_sub_arr[sub];
        if (prof) prof->groups_total++;
        if (!(row_max > -INFINITY)) {
            row_max = p_sub;
        } else if (p_sub > row_max) {
            float alpha = exp2f(row_max - p_sub);
            denominator *= alpha;
            for (int j = 0; j < LUT_KV_D_HEAD; ++j) acc_out[j] *= alpha;
            row_max = p_sub;
        } else if ((p_sub - row_max) < tau_log2) {
            if (prof) prof->groups_skipped++;
            continue;
        }
        eval_sub32_softp_pv_scalar(scores + sub * 32, 32, p_sub, row_max,
                                   vp, sub, &denominator, acc_out);
    }
    part->row_max = row_max;
    part->denominator = denominator;
}

static void decode_query_paged_full_scalar(const lut_k_page64_t * restrict k_pool,
                                           const lut_v_page64_t * restrict v_pool,
                                           const int32_t * restrict page_table,
                                           const float * restrict k_sink,
                                           int k_sink_len,
                                           const lut_kv_prepared_q_t * restrict pq,
                                           int p_start,
                                           int p_end,
                                           float tau_log2,
                                           lut_kv_partial_t * restrict part,
                                           lut_kv_profile_t * restrict prof) {
    for (int p = p_start; p < p_end; ++p) {
        int phys = page_table ? page_table[p] : p;
        float scores[64];
        score_sealed_scalar(k_pool + phys, k_sink, p == 0 && k_sink ? k_sink_len : 0, pq, scores);
        consume_sealed_scalar(v_pool + phys, scores, tau_log2, part, prof);
    }
}

#if LUT_KV_AVX512_BUILD

LUT_KV_ALWAYS_INLINE void score_sealed_avx512(const lut_k_page64_t *kp, const float *k_sink,
                                               int k_sink_len, const prepared_q_t *pq, __m512 s_vec[4]) {
    score_k_page64_avx512(pq, kp,
                          &s_vec[0], &s_vec[1], &s_vec[2], &s_vec[3]);

    if (__builtin_expect(k_sink_len > 0, 0)) {
        float s0_buf[16] __attribute__((aligned(64)));
        _mm512_store_ps(s0_buf, s_vec[0]);
        __m512 q0 = _mm512_load_ps(pq->q_perm +   0), q1 = _mm512_load_ps(pq->q_perm +  16);
        __m512 q2 = _mm512_load_ps(pq->q_perm +  32), q3 = _mm512_load_ps(pq->q_perm +  48);
        __m512 q4 = _mm512_load_ps(pq->q_perm +  64), q5 = _mm512_load_ps(pq->q_perm +  80);
        __m512 q6 = _mm512_load_ps(pq->q_perm +  96), q7 = _mm512_load_ps(pq->q_perm + 112);
        for (int t = 0; t < k_sink_len; ++t) {
            const float *kr = k_sink + (size_t)t * LUT_KV_D_HEAD;
            __m512 a0 = _mm512_mul_ps(q0, _mm512_load_ps(kr +   0));
            __m512 a1 = _mm512_mul_ps(q1, _mm512_load_ps(kr +  16));
            __m512 a2 = _mm512_mul_ps(q2, _mm512_load_ps(kr +  32));
            __m512 a3 = _mm512_mul_ps(q3, _mm512_load_ps(kr +  48));
            a0 = _mm512_fmadd_ps(q4, _mm512_load_ps(kr +  64), a0);
            a1 = _mm512_fmadd_ps(q5, _mm512_load_ps(kr +  80), a1);
            a2 = _mm512_fmadd_ps(q6, _mm512_load_ps(kr +  96), a2);
            a3 = _mm512_fmadd_ps(q7, _mm512_load_ps(kr + 112), a3);
            s0_buf[t] = _mm512_reduce_add_ps(
                _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
        }
        s_vec[0] = _mm512_load_ps(s0_buf);
    }
}

LUT_KV_ALWAYS_INLINE void consume_scores_avx512(const lut_v_page64_t *vp, const __m512 s_vec[4],
                                                 float tau_log2, __m512 f[8], float *running_max,
                                                 float *running_den, lut_kv_profile_t *prof) {
    const __m512i lut_lo   = _mm512_load_si512(g_exp2_mxfp4_lut + 0);
    const __m512i lut_hi   = _mm512_load_si512(g_exp2_mxfp4_lut + 64);
    const __m512i v_s8_lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)k_lut_s8_twice));
    const __m512i v_0f     = _mm512_set1_epi8(0x0F);

    float row_max = *running_max, denominator = *running_den;
    float p_sub_arr[2];
    p_sub_arr[0] = hmax_ps_512(_mm512_max_ps(s_vec[0], s_vec[1]));
    p_sub_arr[1] = hmax_ps_512(_mm512_max_ps(s_vec[2], s_vec[3]));
    float page_max = p_sub_arr[0] > p_sub_arr[1] ? p_sub_arr[0] : p_sub_arr[1];

    if (__builtin_expect(prof != NULL, 0)) prof->pages_total++;
    if (row_max > -INFINITY && (page_max - row_max) < tau_log2) {
        if (__builtin_expect(prof != NULL, 0)) {
            prof->pages_skipped++;
            prof->groups_total   += 2u;
            prof->groups_skipped += 2u;
        }
        return;
    }

    for (int sub = 0; sub < 2; ++sub) {
        float p_sub = p_sub_arr[sub];
        if (__builtin_expect(prof != NULL, 0)) prof->groups_total++;

        if (__builtin_expect(!(row_max > -INFINITY), 0)) {
            row_max = p_sub;
        } else if (__builtin_expect(p_sub > row_max, 0)) {
            float alpha = exp2f(row_max - p_sub);
            denominator *= alpha;
            __m512 valpha = _mm512_set1_ps(alpha);
            f[0] = _mm512_mul_ps(f[0], valpha); f[1] = _mm512_mul_ps(f[1], valpha);
            f[2] = _mm512_mul_ps(f[2], valpha); f[3] = _mm512_mul_ps(f[3], valpha);
            f[4] = _mm512_mul_ps(f[4], valpha); f[5] = _mm512_mul_ps(f[5], valpha);
            f[6] = _mm512_mul_ps(f[6], valpha); f[7] = _mm512_mul_ps(f[7], valpha);
            row_max = p_sub;
        } else if ((p_sub - row_max) < tau_log2) {
            if (__builtin_expect(prof != NULL, 0)) prof->groups_skipped++;
            continue;
        }

        const __mmask16 m_lo = 0xFFFFu, m_hi = 0xFFFFu;
        __m512 v_rmax = _mm512_set1_ps(row_max);
        __m512 u_lo   = _mm512_sub_ps(s_vec[2 * sub + 0], v_rmax);
        __m512 u_hi   = _mm512_sub_ps(s_vec[2 * sub + 1], v_rmax);

        float fl_p = _mm_cvtss_f32(
            _mm_round_ss(_mm_setzero_ps(), _mm_set_ss(p_sub - row_max),
                         _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)) - 2.0f;
        if (fl_p < -127.0f) fl_p = -127.0f;
        else if (fl_p > 127.0f) fl_p = 127.0f;

        int sum_p2 = encode_32_denom_sum_avx512(u_lo, u_hi, fl_p, m_lo, m_hi, lut_lo, lut_hi);
        if (sum_p2 == 0) continue;
        denominator += _mm_cvtss_f32(
            _mm_scalef_ss(_mm_set_ss((float)sum_p2), _mm_set_ss(fl_p - 1.0f)));

        {
            __m512 ut0_lo, ut0_hi, ut1_lo, ut1_hi;
            __mmask16 nz0_lo, nz0_hi, nz1_lo, nz1_hi;
            float pt0, pt1;
            fuse_v_exp32_avx512(u_lo, u_hi, vp->exp[sub][0], m_lo, m_hi,
                                &ut0_lo, &ut0_hi, &nz0_lo, &nz0_hi, &pt0);
            fuse_v_exp32_avx512(u_lo, u_hi, vp->exp[sub][1], m_lo, m_hi,
                                &ut1_lo, &ut1_hi, &nz1_lo, &nz1_hi, &pt1);

            __m128 v_et = _mm_sub_ps(
                _mm_round_ps(_mm_setr_ps(pt0, pt1, 0.0f, 0.0f), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC),
                _mm_set1_ps(2.0f));
            v_et = _mm_max_ps(_mm_set1_ps(-127.0f), _mm_min_ps(_mm_set1_ps(127.0f), v_et));
            float et0 = _mm_cvtss_f32(v_et);
            float et1 = _mm_cvtss_f32(_mm_movehdup_ps(v_et));

            uint8_t pv64[64] __attribute__((aligned(64)));
            int sum0 = 0, sum1 = 0;
            encode_64_mxfp4_weights_avx512(
                ut0_lo, ut0_hi, et0, nz0_lo, nz0_hi,
                ut1_lo, ut1_hi, et1, nz1_lo, nz1_hi,
                lut_lo, lut_hi, pv64, &sum0, &sum1);

            if (sum0 > 0 && pt0 > -1e20f) {
                float sc0 = _mm_cvtss_f32(_mm_scalef_ss(_mm_set_ss(1.0f), _mm_set_ss(et0 - 2.0f)));
                vnni_pv_pair32_avx512(&f[0], &f[1], (const uint32_t *)(pv64 +  0),
                                      vp->qs[sub][0], vp->qs[sub][1], sc0, v_s8_lut, v_0f);
            }
            if (sum1 > 0 && pt1 > -1e20f) {
                float sc1 = _mm_cvtss_f32(_mm_scalef_ss(_mm_set_ss(1.0f), _mm_set_ss(et1 - 2.0f)));
                vnni_pv_pair32_avx512(&f[2], &f[3], (const uint32_t *)(pv64 + 32),
                                      vp->qs[sub][2], vp->qs[sub][3], sc1, v_s8_lut, v_0f);
            }
        }
        {
            __m512 ut2_lo, ut2_hi, ut3_lo, ut3_hi;
            __mmask16 nz2_lo, nz2_hi, nz3_lo, nz3_hi;
            float pt2, pt3;
            fuse_v_exp32_avx512(u_lo, u_hi, vp->exp[sub][2], m_lo, m_hi,
                                &ut2_lo, &ut2_hi, &nz2_lo, &nz2_hi, &pt2);
            fuse_v_exp32_avx512(u_lo, u_hi, vp->exp[sub][3], m_lo, m_hi,
                                &ut3_lo, &ut3_hi, &nz3_lo, &nz3_hi, &pt3);

            __m128 v_et = _mm_sub_ps(
                _mm_round_ps(_mm_setr_ps(pt2, pt3, 0.0f, 0.0f), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC),
                _mm_set1_ps(2.0f));
            v_et = _mm_max_ps(_mm_set1_ps(-127.0f), _mm_min_ps(_mm_set1_ps(127.0f), v_et));
            float et2 = _mm_cvtss_f32(v_et);
            float et3 = _mm_cvtss_f32(_mm_movehdup_ps(v_et));

            uint8_t pv64[64] __attribute__((aligned(64)));
            int sum2 = 0, sum3 = 0;
            encode_64_mxfp4_weights_avx512(
                ut2_lo, ut2_hi, et2, nz2_lo, nz2_hi,
                ut3_lo, ut3_hi, et3, nz3_lo, nz3_hi,
                lut_lo, lut_hi, pv64, &sum2, &sum3);

            if (sum2 > 0 && pt2 > -1e20f) {
                float sc2 = _mm_cvtss_f32(_mm_scalef_ss(_mm_set_ss(1.0f), _mm_set_ss(et2 - 2.0f)));
                vnni_pv_pair32_avx512(&f[4], &f[5], (const uint32_t *)(pv64 +  0),
                                      vp->qs[sub][4], vp->qs[sub][5], sc2, v_s8_lut, v_0f);
            }
            if (sum3 > 0 && pt3 > -1e20f) {
                float sc3 = _mm_cvtss_f32(_mm_scalef_ss(_mm_set_ss(1.0f), _mm_set_ss(et3 - 2.0f)));
                vnni_pv_pair32_avx512(&f[6], &f[7], (const uint32_t *)(pv64 + 32),
                                      vp->qs[sub][6], vp->qs[sub][7], sc3, v_s8_lut, v_0f);
            }
        }
    }
    *running_max = row_max;
    *running_den = denominator;
}

LUT_KV_TARGET_AVX512
static float avx_score_to_buffer(const lut_k_page64_t *kp, const float *sink, int n_sink,
                                 const prepared_q_t *pq, float scores[64]) {
    __m512 s[4];
    score_sealed_avx512(kp, sink, n_sink, pq, s);
    for (int i = 0; i < 4; ++i) _mm512_storeu_ps(scores + 16*i, s[i]);
    return hmax_ps_512(_mm512_max_ps(_mm512_max_ps(s[0], s[1]), _mm512_max_ps(s[2], s[3])));
}

LUT_KV_TARGET_AVX512
static void avx_consume_buffer(const lut_v_page64_t *vp, const float scores[64], float tau,
                               lut_kv_partial_t *part, lut_kv_profile_t *prof) {
    __m512 s[4];
    for (int i = 0; i < 4; ++i) s[i] = _mm512_loadu_ps(scores + 16*i);
    __m512 f[8];
    for (int i = 0; i < 8; ++i) f[i] = _mm512_load_ps(part->acc + 16*i);
    consume_scores_avx512(vp, s, tau, f, &part->row_max, &part->denominator, prof);
    for (int i = 0; i < 8; ++i) _mm512_store_ps(part->acc + 16*i, f[i]);
}

LUT_KV_TARGET_AVX512
static void decode_query_paged_full_avx512(const lut_k_page64_t * restrict k_pool,
                                           const lut_v_page64_t * restrict v_pool,
                                           const int32_t * restrict page_table,
                                           const float * restrict k_sink,
                                           int k_sink_len,
                                           const lut_kv_prepared_q_t * restrict pq,
                                           int p_start,
                                           int p_end,
                                           float tau_log2,
                                           lut_kv_partial_t * restrict part,
                                           lut_kv_profile_t * restrict prof) {
    __m512 f[8];
    for (int i = 0; i < 8; ++i) f[i] = _mm512_load_ps(part->acc + 16*i);
    float row_max     = part->row_max;
    float denominator = part->denominator;

    for (int p = p_start; p < p_end; ++p) {
        if (p + 2 < p_end) {
            int pf_p = page_table ? (int)page_table[p + 2] : (p + 2);
            _mm_prefetch((const char *)&k_pool[pf_p], _MM_HINT_T1);
        }

        int phys_p = page_table ? (int)page_table[p] : p;
        __m512 s_vec[4];
        score_sealed_avx512(&k_pool[phys_p], k_sink, p == 0 && k_sink ? k_sink_len : 0, pq, s_vec);
        consume_scores_avx512(v_pool + phys_p, s_vec, tau_log2, f, &row_max, &denominator, prof);
    }
    for (int i = 0; i < 8; ++i) _mm512_store_ps(part->acc + 16*i, f[i]);
    part->row_max = row_max;
    part->denominator = denominator;
}

LUT_KV_TARGET_AVX512
static void decode_paged_full_avx512_impl(const lut_k_page64_t * restrict k_pool,
                                          const lut_v_page64_t * restrict v_pool,
                                          const int32_t * restrict page_table,
                                          const float * restrict k_sink,
                                          int k_sink_len,
                                          const lut_kv_prepared_q_t * restrict pq_arr,
                                          int n_q,
                                          int p_start,
                                          int p_end,
                                          float tau_log2,
                                          lut_kv_partial_t * restrict parts,
                                          lut_kv_profile_t * restrict prof) {
    for (int q_base = 0; q_base < n_q; q_base += GQA_TILE_MAX) {
        int q_cnt = (n_q - q_base < GQA_TILE_MAX) ? (n_q - q_base) : GQA_TILE_MAX;
        if (q_cnt == 1) {
            decode_query_paged_full_avx512(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                           &pq_arr[q_base], p_start, p_end, tau_log2,
                                           &parts[q_base], prof);
        } else {
            for (int sp = p_start; sp < p_end; sp += SUPER_PAGES) {
                int sp_end = (sp + SUPER_PAGES < p_end) ? (sp + SUPER_PAGES) : p_end;
                for (int q = 0; q < q_cnt; ++q) {
                    decode_query_paged_full_avx512(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                                   &pq_arr[q_base + q], sp, sp_end, tau_log2,
                                                   &parts[q_base + q], prof);
                }
            }
        }
    }
    _mm256_zeroupper();
}

LUT_KV_TARGET_AVX512
static void attend_raw_tail_avx512_impl(const float * restrict k_tail_cp,
                                        const float * restrict v_tail_raw,
                                        int tail_len,
                                        const lut_kv_prepared_q_t * restrict pq_arr,
                                        int n_q,
                                        lut_kv_partial_t * restrict parts) {
    for (int qi = 0; qi < n_q; ++qi) {
        const float *qp = pq_arr[qi].q_perm;
        __m512 q0 = _mm512_load_ps(qp +   0), q1 = _mm512_load_ps(qp +  16);
        __m512 q2 = _mm512_load_ps(qp +  32), q3 = _mm512_load_ps(qp +  48);
        __m512 q4 = _mm512_load_ps(qp +  64), q5 = _mm512_load_ps(qp +  80);
        __m512 q6 = _mm512_load_ps(qp +  96), q7 = _mm512_load_ps(qp + 112);

        float scores[LUT_KV_PAGE_TOKENS];
        float tail_max = -INFINITY;
        for (int t = 0; t < tail_len; ++t) {
            const float *kr = k_tail_cp + (size_t)t * LUT_KV_D_HEAD;
            __m512 a0 = _mm512_mul_ps(q0, _mm512_loadu_ps(kr +   0));
            __m512 a1 = _mm512_mul_ps(q1, _mm512_loadu_ps(kr +  16));
            __m512 a2 = _mm512_mul_ps(q2, _mm512_loadu_ps(kr +  32));
            __m512 a3 = _mm512_mul_ps(q3, _mm512_loadu_ps(kr +  48));
            a0 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(kr +  64), a0);
            a1 = _mm512_fmadd_ps(q5, _mm512_loadu_ps(kr +  80), a1);
            a2 = _mm512_fmadd_ps(q6, _mm512_loadu_ps(kr +  96), a2);
            a3 = _mm512_fmadd_ps(q7, _mm512_loadu_ps(kr + 112), a3);
            float s = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
            scores[t] = s;
            if (s > tail_max) tail_max = s;
        }

        lut_kv_partial_t *part = &parts[qi];
        __m512 f0 = _mm512_load_ps(part->acc +   0), f1 = _mm512_load_ps(part->acc +  16);
        __m512 f2 = _mm512_load_ps(part->acc +  32), f3 = _mm512_load_ps(part->acc +  48);
        __m512 f4 = _mm512_load_ps(part->acc +  64), f5 = _mm512_load_ps(part->acc +  80);
        __m512 f6 = _mm512_load_ps(part->acc +  96), f7 = _mm512_load_ps(part->acc + 112);

        float row_max = part->row_max;
        float denom   = part->denominator;
        if (!(row_max > -INFINITY)) {
            row_max = tail_max;
        } else if (tail_max > row_max) {
            float alpha = exp2f(row_max - tail_max);
            denom *= alpha;
            __m512 va = _mm512_set1_ps(alpha);
            f0 = _mm512_mul_ps(f0, va); f1 = _mm512_mul_ps(f1, va);
            f2 = _mm512_mul_ps(f2, va); f3 = _mm512_mul_ps(f3, va);
            f4 = _mm512_mul_ps(f4, va); f5 = _mm512_mul_ps(f5, va);
            f6 = _mm512_mul_ps(f6, va); f7 = _mm512_mul_ps(f7, va);
            row_max = tail_max;
        }

        for (int t = 0; t < tail_len; ++t) {
            float w = exp2f(scores[t] - row_max);
            denom += w;
            __m512 vw = _mm512_set1_ps(w);
            const float *vr = v_tail_raw + (size_t)t * LUT_KV_D_HEAD;
            f0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +   0), f0);
            f1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +  16), f1);
            f2 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +  32), f2);
            f3 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +  48), f3);
            f4 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +  64), f4);
            f5 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +  80), f5);
            f6 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr +  96), f6);
            f7 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(vr + 112), f7);
        }

        _mm512_store_ps(part->acc +   0, f0); _mm512_store_ps(part->acc +  16, f1);
        _mm512_store_ps(part->acc +  32, f2); _mm512_store_ps(part->acc +  48, f3);
        _mm512_store_ps(part->acc +  64, f4); _mm512_store_ps(part->acc +  80, f5);
        _mm512_store_ps(part->acc +  96, f6); _mm512_store_ps(part->acc + 112, f7);
        part->row_max     = row_max;
        part->denominator = denom;
    }
    _mm256_zeroupper();
}

#endif /* LUT_KV_AVX512_BUILD */

float lut_kv_score_page64(const lut_k_page64_t *kp, const float *sink, int n_sink,
                          const lut_kv_prepared_q_t *pq, float scores[64]) {
#if LUT_KV_AVX512_BUILD
    if (lut_kv_has_avx512()) return avx_score_to_buffer(kp, sink, n_sink, pq, scores);
#elif LUT_KV_NEON_BUILD
    if (lut_kv_has_neon_dotprod()) return neon_score_sealed(kp, sink, n_sink, pq, scores);
#endif
    score_sealed_scalar(kp, sink, n_sink, pq, scores);
    float peak = -INFINITY;
    for (int t = 0; t < 64; ++t) if (scores[t] > peak) peak = scores[t];
    return peak;
}

void lut_kv_accumulate_scores64(const lut_v_page64_t *vp, const float scores[64], float tau_log2,
                                lut_kv_partial_t *part, lut_kv_profile_t *prof) {
    init_static_tables();
#if LUT_KV_AVX512_BUILD
    if (lut_kv_has_avx512()) { avx_consume_buffer(vp, scores, tau_log2, part, prof); return; }
#elif LUT_KV_NEON_BUILD
    if (lut_kv_has_neon_dotprod()) { neon_consume_sealed(vp, scores, tau_log2, part, prof); return; }
#endif
    consume_sealed_scalar(vp, scores, tau_log2, part, prof);
}

int lut_kv_attention_paged_full_pages(const lut_k_page64_t * restrict k_pool,
                                      const lut_v_page64_t * restrict v_pool,
                                      const int32_t * restrict page_table,
                                      const float * restrict k_sink,
                                      int k_sink_len,
                                      const lut_kv_prepared_q_t * restrict pq_arr,
                                      int n_q,
                                      int p_start,
                                      int p_end,
                                      float tau_log2,
                                      lut_kv_partial_t * restrict parts,
                                      lut_kv_profile_t * restrict prof) {
    if (!k_pool || !v_pool || !pq_arr || !parts || n_q <= 0 ||
        p_start < 0 || p_end < p_start || isnan(tau_log2) ||
        k_sink_len < 0 || k_sink_len > LUT_KV_MAX_SINK) {
        return -1;
    }
    if (p_start == p_end) return 0;
    init_static_tables();
#if LUT_KV_AVX512_BUILD
    if (lut_kv_has_avx512()) {
        decode_paged_full_avx512_impl(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                      pq_arr, n_q, p_start, p_end, tau_log2, parts, prof);
        return 0;
    }
#elif LUT_KV_NEON_BUILD
    if (lut_kv_has_neon_dotprod()) {
        const neon_page_source_t source = {
            .k = k_pool, .v = v_pool, .table = page_table,
            .k_sink = k_sink, .sink_len = k_sink_len, .packed_pages = p_end
        };
        neon_page_range(&source, pq_arr, n_q, p_start, p_end, tau_log2, parts, prof);
        return 0;
    }
#endif
    for (int qi = 0; qi < n_q; ++qi) {
        decode_query_paged_full_scalar(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                       &pq_arr[qi], p_start, p_end, tau_log2,
                                       &parts[qi], prof);
    }
    return 0;
}

int lut_kv_attention_raw_tail(const float * restrict k_tail_cp,
                              const float * restrict v_tail_raw,
                              int tail_len,
                              const lut_kv_prepared_q_t * restrict pq_arr,
                              int n_q,
                              lut_kv_partial_t * restrict parts) {
    if (!pq_arr || !parts || n_q <= 0 || tail_len < 0 || tail_len > LUT_KV_PAGE_TOKENS) {
        return -1;
    }
    if (tail_len == 0) return 0;
    if (!k_tail_cp || !v_tail_raw) return -1;
#if LUT_KV_AVX512_BUILD
    if (lut_kv_has_avx512()) {
        attend_raw_tail_avx512_impl(k_tail_cp, v_tail_raw, tail_len, pq_arr, n_q, parts);
        return 0;
    }
#elif LUT_KV_NEON_BUILD
    if (lut_kv_has_neon_dotprod()) {
        neon_raw_tail(k_tail_cp, v_tail_raw, tail_len, pq_arr, n_q, parts);
        return 0;
    }
#endif
    for (int qi = 0; qi < n_q; ++qi) {
        const float *qp = pq_arr[qi].q_perm;
        float scores[LUT_KV_PAGE_TOKENS];
        float tail_max = -INFINITY;
        for (int t = 0; t < tail_len; ++t) {
            const float *kr = k_tail_cp + (size_t)t * LUT_KV_D_HEAD;
            float dot = 0.0f;
            for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += qp[j] * kr[j];
            scores[t] = dot;
            if (dot > tail_max) tail_max = dot;
        }
        lut_kv_partial_t *part = &parts[qi];
        if (!(part->row_max > -INFINITY)) {
            part->row_max = tail_max;
        } else if (tail_max > part->row_max) {
            float alpha = exp2f(part->row_max - tail_max);
            part->denominator *= alpha;
            for (int j = 0; j < LUT_KV_D_HEAD; ++j) part->acc[j] *= alpha;
            part->row_max = tail_max;
        }
        for (int t = 0; t < tail_len; ++t) {
            float w = exp2f(scores[t] - part->row_max);
            part->denominator += w;
            const float *vr = v_tail_raw + (size_t)t * LUT_KV_D_HEAD;
            for (int j = 0; j < LUT_KV_D_HEAD; ++j) part->acc[j] += w * vr[j];
        }
    }
    return 0;
}

void lut_kv_partial_merge(const lut_kv_partial_t *restrict parts, int n_parts,
                          lut_kv_partial_t *restrict result) {
    if (!parts || !result || n_parts <= 0) return;
    float global_max = result->row_max;
    for (int s = 0; s < n_parts; ++s) {
        if (parts[s].denominator > 0.0f && parts[s].row_max > global_max) {
            global_max = parts[s].row_max;
        }
    }
    if (!(global_max > -INFINITY)) return;
    if (result->denominator > 0.0f && result->row_max != global_max) {
        float w = exp2f(result->row_max - global_max);
        result->denominator *= w;
        for (int j = 0; j < LUT_KV_D_HEAD; ++j) result->acc[j] *= w;
    }
    result->row_max = global_max;
    for (int s = 0; s < n_parts; ++s) {
        if (parts[s].denominator <= 0.0f || !(parts[s].row_max > -INFINITY)) continue;
        float w = (parts[s].row_max == global_max) ? 1.0f : exp2f(parts[s].row_max - global_max);
        result->denominator += parts[s].denominator * w;
        for (int j = 0; j < LUT_KV_D_HEAD; ++j) result->acc[j] += parts[s].acc[j] * w;
    }
}

void lut_kv_partial_finalize(const lut_kv_partial_t *restrict parts, int n_parts,
                             float *restrict out, float *restrict lse_out) {
    if (!parts || !out || n_parts <= 0) return;
    lut_kv_partial_t merged;
    if (n_parts == 1 && parts->denominator > 0.0f && parts->row_max > -INFINITY) {
        merged = *parts;
    } else {
        lut_kv_partial_init(&merged);
        lut_kv_partial_merge(parts, n_parts, &merged);
    }
    float inv_den = merged.denominator > 0.0f ? 1.0f / merged.denominator : 0.0f;
    for (int j = 0; j < LUT_KV_D_HEAD; ++j) out[j] = merged.acc[j] * inv_den;
    if (lse_out) *lse_out = merged.denominator > 0.0f ?
        (merged.row_max + log2f(merged.denominator)) * LN2_F : -INFINITY;
}
