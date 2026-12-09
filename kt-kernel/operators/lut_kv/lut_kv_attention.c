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
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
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
#elif defined(__aarch64__) && (defined(__linux__) || defined(__APPLE__)) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>
#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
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
#ifndef LUT_KV_I8MM_BUILD
#define LUT_KV_I8MM_BUILD 0
#endif
#ifndef LUT_KV_SME2_BUILD
#define LUT_KV_SME2_BUILD 0
#endif

static int g_lut_kv_backend_mode = -1;

static int get_configured_backend_mode(void) {
    int mode = __atomic_load_n(&g_lut_kv_backend_mode, __ATOMIC_RELAXED);
    if (__builtin_expect(mode >= 0, 1)) return mode;
    mode = LUT_KV_BACKEND_AUTO;
    const char *env = getenv("LUT_KV_BACKEND");
    if (env && env[0]) {
        if (strcmp(env, "scalar") == 0 || strcmp(env, "SCALAR") == 0) mode = LUT_KV_BACKEND_SCALAR;
        else if (strcmp(env, "neon") == 0 || strcmp(env, "NEON") == 0) mode = LUT_KV_BACKEND_ARMV8_NEON;
        else if (strcmp(env, "i8mm") == 0 || strcmp(env, "I8MM") == 0) mode = LUT_KV_BACKEND_ARMV86_I8MM;
        else if (strcmp(env, "sme2") == 0 || strcmp(env, "SME2") == 0) mode = LUT_KV_BACKEND_SME2;
    }
    int expected = -1;
    if (!__atomic_compare_exchange_n(&g_lut_kv_backend_mode, &expected, mode, 0,
                                     __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        return expected;
    }
    return mode;
}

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

static const float k_nf2_levels[4] __attribute__((aligned(16))) = {
    -LUT_KV_NF2_C2, -LUT_KV_NF2_C1, LUT_KV_NF2_C1, LUT_KV_NF2_C2
};

/* Deterministic 128-bit sign mask matching `torch.Generator().manual_seed(314159 + 128)`.
 * Bit i == 1 -> +1.0f, bit i == 0 -> -1.0f.
 */
static const uint64_t k_lut_had_sign128_lo = UINT64_C(0xda3d85648636b424);
static const uint64_t k_lut_had_sign128_hi = UINT64_C(0x4a1e359c651c88fb);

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

#if defined(__APPLE__) && defined(__aarch64__)
static int apple_sysctl_flag(const char *name) {
    int val = 0;
    size_t sz = sizeof(val);
    if (sysctlbyname(name, &val, &sz, NULL, 0) != 0) return -1;
    return val;
}
#endif

int lut_kv_has_neon_dotprod(void) {
#if LUT_KV_NEON_BUILD && defined(__linux__)
    static int cached = -1;
    int c = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (__builtin_expect(c >= 0, 1)) return c;
    const unsigned long required = HWCAP_ASIMD | HWCAP_ASIMDDP | HWCAP_FPHP | HWCAP_ASIMDHP;
    c = ((getauxval(AT_HWCAP) & required) == required) ? 1 : 0;
    __atomic_store_n(&cached, c, __ATOMIC_RELAXED);
    return c;
#elif LUT_KV_NEON_BUILD && defined(__APPLE__)
    static int cached = -1;
    int c = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (__builtin_expect(c >= 0, 1)) return c;
    int advsimd = apple_sysctl_flag("hw.optional.arm.AdvSIMD");
    if (advsimd < 0) advsimd = 1;
    int dotprod = apple_sysctl_flag("hw.optional.arm.FEAT_DotProd");
    int fp16    = apple_sysctl_flag("hw.optional.arm.FEAT_FP16");
    if (fp16 <= 0) fp16 = apple_sysctl_flag("hw.optional.arm.AdvSIMD_HPFPCvt");
    if (fp16 <= 0) fp16 = apple_sysctl_flag("hw.optional.neon_fp16");
    c = (advsimd > 0 && dotprod > 0 && fp16 > 0) ? 1 : 0;
    __atomic_store_n(&cached, c, __ATOMIC_RELAXED);
    return c;
#else
    return 0;
#endif
}

int lut_kv_has_i8mm(void) {
#if LUT_KV_I8MM_BUILD && defined(__APPLE__) && defined(__aarch64__)
    static int cached = -1;
    int c = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (__builtin_expect(c >= 0, 1)) return c;
    c = (lut_kv_has_neon_dotprod() && apple_sysctl_flag("hw.optional.arm.FEAT_I8MM") > 0) ? 1 : 0;
    __atomic_store_n(&cached, c, __ATOMIC_RELAXED);
    return c;
#elif LUT_KV_I8MM_BUILD && defined(__linux__) && defined(__aarch64__) && defined(AT_HWCAP2) && defined(HWCAP2_I8MM)
    static int cached = -1;
    int c = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (__builtin_expect(c >= 0, 1)) return c;
    c = (lut_kv_has_neon_dotprod() && ((getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0)) ? 1 : 0;
    __atomic_store_n(&cached, c, __ATOMIC_RELAXED);
    return c;
#else
    return 0;
#endif
}

int lut_kv_has_sme2(void) {
#if LUT_KV_SME2_BUILD && defined(__APPLE__) && defined(__aarch64__)
    static int cached = -1;
    int c = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (__builtin_expect(c >= 0, 1)) return c;
    int sme  = apple_sysctl_flag("hw.optional.arm.FEAT_SME");
    int sme2 = apple_sysctl_flag("hw.optional.arm.FEAT_SME2");
    int svl  = apple_sysctl_flag("hw.optional.arm.sme_max_svl_b");
    c = (lut_kv_has_neon_dotprod() && sme > 0 && sme2 > 0 && svl == 64) ? 1 : 0;
    __atomic_store_n(&cached, c, __ATOMIC_RELAXED);
    return c;
#else
    return 0;
#endif
}

static inline int resolve_active_backend(void) {
    int mode = get_configured_backend_mode();
    if (__builtin_expect(mode == LUT_KV_BACKEND_AUTO, 1)) {
        if (lut_kv_has_sme2())         return LUT_KV_BACKEND_SME2;
        if (lut_kv_has_i8mm())         return LUT_KV_BACKEND_ARMV86_I8MM;
        if (lut_kv_has_neon_dotprod()) return LUT_KV_BACKEND_ARMV8_NEON;
        return LUT_KV_BACKEND_SCALAR;
    }
    if (mode == LUT_KV_BACKEND_SME2 && lut_kv_has_sme2())               return LUT_KV_BACKEND_SME2;
    if (mode == LUT_KV_BACKEND_ARMV86_I8MM && lut_kv_has_i8mm())        return LUT_KV_BACKEND_ARMV86_I8MM;
    if (mode == LUT_KV_BACKEND_ARMV8_NEON && lut_kv_has_neon_dotprod()) return LUT_KV_BACKEND_ARMV8_NEON;
    return LUT_KV_BACKEND_SCALAR;
}

static inline int resolve_active_backend_for_call(int n_q, int n_pages, float tau_log2) {
    int mode = get_configured_backend_mode();
    if (__builtin_expect(mode != LUT_KV_BACKEND_AUTO, 0)) {
        return resolve_active_backend();
    }
    if (n_q <= 1) {
        if (lut_kv_has_i8mm())         return LUT_KV_BACKEND_ARMV86_I8MM;
        if (lut_kv_has_neon_dotprod()) return LUT_KV_BACKEND_ARMV8_NEON;
        return LUT_KV_BACKEND_SCALAR;
    }
    if (tau_log2 > -INFINITY) {
        if (lut_kv_has_sme2() &&
            ((n_pages >= 256 && n_q >= 16) ||
             (n_pages >= 1024 && n_q >= 8) ||
             (n_pages >= 2048 && n_q >= 4))) {
            return LUT_KV_BACKEND_SME2;
        }
        if (lut_kv_has_neon_dotprod()) return LUT_KV_BACKEND_ARMV8_NEON;
    }
    if (n_q == 2 && lut_kv_has_neon_dotprod()) {
        return LUT_KV_BACKEND_ARMV8_NEON;
    }
    if (lut_kv_has_i8mm())         return LUT_KV_BACKEND_ARMV86_I8MM;
    if (lut_kv_has_sme2())         return LUT_KV_BACKEND_SME2;
    if (lut_kv_has_neon_dotprod()) return LUT_KV_BACKEND_ARMV8_NEON;
    return LUT_KV_BACKEND_SCALAR;
}

void lut_kv_set_backend(int backend_mode) {
    if (backend_mode < LUT_KV_BACKEND_AUTO || backend_mode > LUT_KV_BACKEND_SME2) {
        backend_mode = LUT_KV_BACKEND_AUTO;
    }
    __atomic_store_n(&g_lut_kv_backend_mode, backend_mode, __ATOMIC_RELAXED);
}

int lut_kv_get_backend(void) {
    return get_configured_backend_mode();
}

const char *lut_kv_active_backend_name(void) {
#if LUT_KV_AVX512_BUILD
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) return "AVX-512";
    return "Scalar";
#elif LUT_KV_NEON_BUILD
    switch (resolve_active_backend()) {
        case LUT_KV_BACKEND_SME2:        return "SME2";
        case LUT_KV_BACKEND_ARMV86_I8MM: return "NEON+I8MM";
        case LUT_KV_BACKEND_ARMV8_NEON:  return "NEON+DotProd";
        default:                         return "Scalar";
    }
#else
    return "Scalar";
#endif
}

/* Map logical token `t in [0..63]` to physical byte slot in `kp->codes[b][sg]`:
 * Even bytes `2*k` store tokens `k in [0..31]`; odd bytes `2*k + 1` store `k + 32 in [32..63]`.
 */
static inline int k_tok_byte_slot(int t) {
    return (t < 32) ? (2 * t) : (2 * (t - 32) + 1);
}

/* ========================================================================== *
 * 1. Signed FWHT & Offline LUTAttn (`NF2-RMS`) Post-RoPE Calibration         *
 * ========================================================================== */

void lut_kv_hadamard_sign128(float sign_out[LUT_KV_D_HEAD]) {
    if (!sign_out) return;
    for (int i = 0; i < 64; ++i) {
        sign_out[i] = ((k_lut_had_sign128_lo >> (unsigned)i) & 1u) ? 1.0f : -1.0f;
    }
    for (int i = 0; i < 64; ++i) {
        sign_out[64 + i] = ((k_lut_had_sign128_hi >> (unsigned)i) & 1u) ? 1.0f : -1.0f;
    }
}

void lut_kv_fwht128(float v[LUT_KV_D_HEAD]) {
    if (!v) return;
    for (int len = 1; len < LUT_KV_D_HEAD; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < LUT_KV_D_HEAD; i += step) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv_sqrt128 = 0.08838834764831844f; /* 1 / sqrt(128) */
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
        v[i] *= inv_sqrt128;
    }
}

static void transform_k_row128(const float * restrict src,
                               const float * restrict mu_k,
                               const float sign[LUT_KV_D_HEAD],
                               float dst[LUT_KV_D_HEAD]) {
    if (mu_k) {
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            dst[i] = (src[i] - mu_k[i]) * sign[i];
        }
    } else {
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            dst[i] = src[i] * sign[i];
        }
    }
    lut_kv_fwht128(dst);
}

void lut_kv_transform_k_rows(const float * restrict k_src,
                             int n_rows,
                             const lut_kv_calib_t * restrict calib,
                             float * restrict dst) {
    if (!k_src || !dst || n_rows <= 0) return;
    float sign[LUT_KV_D_HEAD];
    lut_kv_hadamard_sign128(sign);
    const float *mu = calib ? calib->mu_k : NULL;
    for (int t = 0; t < n_rows; ++t) {
        transform_k_row128(k_src + (size_t)t * LUT_KV_D_HEAD,
                           mu,
                           sign,
                           dst + (size_t)t * LUT_KV_D_HEAD);
    }
}

void lut_kv_calib_init_identity(lut_kv_calib_t * restrict calib_out) {
    if (!calib_out) return;
    memset(calib_out, 0, sizeof(*calib_out));
}

int lut_kv_calib_from_mu(const float * restrict mu_k,
                         lut_kv_calib_t * restrict calib_out) {
    if (!calib_out) return -1;
    if (mu_k) {
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            if (!isfinite(mu_k[i])) return -1;
        }
        if (calib_out->mu_k != mu_k) {
            memcpy(calib_out->mu_k, mu_k, sizeof(calib_out->mu_k));
        }
    } else {
        memset(calib_out, 0, sizeof(*calib_out));
    }
    return 0;
}

#if LUT_KV_AVX512_BUILD
LUT_KV_TARGET_AVX512
static int calibrate_mu_k_avx512(const float * restrict k_calib,
                                 int start_t,
                                 int n_k_tokens,
                                 float mu_k_out[LUT_KV_D_HEAD]) {
    const int count = n_k_tokens - start_t;
    const __m512 v_inf = _mm512_set1_ps(INFINITY);
    __mmask16 bad_mask = 0;

    __m512d s0  = _mm512_setzero_pd(), s1  = _mm512_setzero_pd();
    __m512d s2  = _mm512_setzero_pd(), s3  = _mm512_setzero_pd();
    __m512d s4  = _mm512_setzero_pd(), s5  = _mm512_setzero_pd();
    __m512d s6  = _mm512_setzero_pd(), s7  = _mm512_setzero_pd();
    __m512d s8  = _mm512_setzero_pd(), s9  = _mm512_setzero_pd();
    __m512d s10 = _mm512_setzero_pd(), s11 = _mm512_setzero_pd();
    __m512d s12 = _mm512_setzero_pd(), s13 = _mm512_setzero_pd();
    __m512d s14 = _mm512_setzero_pd(), s15 = _mm512_setzero_pd();

    for (int t = start_t; t < n_k_tokens; ++t) {
        const float *row = k_calib + (size_t)t * LUT_KV_D_HEAD;
        for (int g = 0; g < LUT_KV_D_HEAD; g += 16) {
            __m512 v = _mm512_loadu_ps(row + g);
            bad_mask |= _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q) |
                        _mm512_cmp_ps_mask(_mm512_abs_ps(v), v_inf, _CMP_GE_OQ);
        }
        s0  = _mm512_add_pd(s0,  _mm512_cvtps_pd(_mm256_loadu_ps(row +   0)));
        s1  = _mm512_add_pd(s1,  _mm512_cvtps_pd(_mm256_loadu_ps(row +   8)));
        s2  = _mm512_add_pd(s2,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  16)));
        s3  = _mm512_add_pd(s3,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  24)));
        s4  = _mm512_add_pd(s4,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  32)));
        s5  = _mm512_add_pd(s5,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  40)));
        s6  = _mm512_add_pd(s6,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  48)));
        s7  = _mm512_add_pd(s7,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  56)));
        s8  = _mm512_add_pd(s8,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  64)));
        s9  = _mm512_add_pd(s9,  _mm512_cvtps_pd(_mm256_loadu_ps(row +  72)));
        s10 = _mm512_add_pd(s10, _mm512_cvtps_pd(_mm256_loadu_ps(row +  80)));
        s11 = _mm512_add_pd(s11, _mm512_cvtps_pd(_mm256_loadu_ps(row +  88)));
        s12 = _mm512_add_pd(s12, _mm512_cvtps_pd(_mm256_loadu_ps(row +  96)));
        s13 = _mm512_add_pd(s13, _mm512_cvtps_pd(_mm256_loadu_ps(row + 104)));
        s14 = _mm512_add_pd(s14, _mm512_cvtps_pd(_mm256_loadu_ps(row + 112)));
        s15 = _mm512_add_pd(s15, _mm512_cvtps_pd(_mm256_loadu_ps(row + 120)));
    }
    if (bad_mask) {
        _mm256_zeroupper();
        return -1;
    }

    const __m512d v_inv_k = _mm512_set1_pd(1.0 / (double)count);
    _mm256_storeu_ps(mu_k_out +   0, _mm512_cvtpd_ps(_mm512_mul_pd(s0,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +   8, _mm512_cvtpd_ps(_mm512_mul_pd(s1,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  16, _mm512_cvtpd_ps(_mm512_mul_pd(s2,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  24, _mm512_cvtpd_ps(_mm512_mul_pd(s3,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  32, _mm512_cvtpd_ps(_mm512_mul_pd(s4,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  40, _mm512_cvtpd_ps(_mm512_mul_pd(s5,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  48, _mm512_cvtpd_ps(_mm512_mul_pd(s6,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  56, _mm512_cvtpd_ps(_mm512_mul_pd(s7,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  64, _mm512_cvtpd_ps(_mm512_mul_pd(s8,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  72, _mm512_cvtpd_ps(_mm512_mul_pd(s9,  v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  80, _mm512_cvtpd_ps(_mm512_mul_pd(s10, v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  88, _mm512_cvtpd_ps(_mm512_mul_pd(s11, v_inv_k)));
    _mm256_storeu_ps(mu_k_out +  96, _mm512_cvtpd_ps(_mm512_mul_pd(s12, v_inv_k)));
    _mm256_storeu_ps(mu_k_out + 104, _mm512_cvtpd_ps(_mm512_mul_pd(s13, v_inv_k)));
    _mm256_storeu_ps(mu_k_out + 112, _mm512_cvtpd_ps(_mm512_mul_pd(s14, v_inv_k)));
    _mm256_storeu_ps(mu_k_out + 120, _mm512_cvtpd_ps(_mm512_mul_pd(s15, v_inv_k)));
    _mm256_zeroupper();
    return 0;
}
#elif LUT_KV_NEON_BUILD
LUT_KV_TARGET_NEON
static int calibrate_mu_k_neon(const float * restrict k_calib,
                               int start_t,
                               int n_k_tokens,
                               float mu_k_out[LUT_KV_D_HEAD]) {
    const int count = n_k_tokens - start_t;
    const uint32x4_t v_exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t bad_any = vdupq_n_u32(0u);
    double sum[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    memset(sum, 0, sizeof(sum));

    for (int t = start_t; t < n_k_tokens; ++t) {
        const float *row = k_calib + (size_t)t * LUT_KV_D_HEAD;
        for (int j = 0; j < LUT_KV_D_HEAD; j += 8) {
            float32x4_t v0 = vld1q_f32(row + j);
            float32x4_t v1 = vld1q_f32(row + j + 4);
            bad_any = vorrq_u32(bad_any, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), v_exp_mask), v_exp_mask));
            bad_any = vorrq_u32(bad_any, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), v_exp_mask), v_exp_mask));

            vst1q_f64(sum + j + 0, vaddq_f64(vld1q_f64(sum + j + 0), vcvt_f64_f32(vget_low_f32(v0))));
            vst1q_f64(sum + j + 2, vaddq_f64(vld1q_f64(sum + j + 2), vcvt_high_f64_f32(v0)));
            vst1q_f64(sum + j + 4, vaddq_f64(vld1q_f64(sum + j + 4), vcvt_f64_f32(vget_low_f32(v1))));
            vst1q_f64(sum + j + 6, vaddq_f64(vld1q_f64(sum + j + 6), vcvt_high_f64_f32(v1)));
        }
    }
    if (vmaxvq_u32(bad_any) != 0u) return -1;

    const double inv_k = 1.0 / (double)count;
    for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
        mu_k_out[j] = (float)(sum[j] * inv_k);
    }
    return 0;
}
#endif

int lut_kv_calibrate_lutattn(const float * restrict k_calib,
                             int n_k_tokens,
                             int calib_skip_tokens,
                             lut_kv_calib_t * restrict calib_out) {
    if (!k_calib || !calib_out || n_k_tokens <= 0 || calib_skip_tokens < 0) return -1;

    int start_t = (n_k_tokens > calib_skip_tokens) ? calib_skip_tokens : 0;
    int count   = n_k_tokens - start_t;

    float mu_k[LUT_KV_D_HEAD];

#if LUT_KV_AVX512_BUILD
    if (lut_kv_has_avx512()) {
        if (calibrate_mu_k_avx512(k_calib, start_t, n_k_tokens, mu_k) != 0) {
            return -1;
        }
        return lut_kv_calib_from_mu(mu_k, calib_out);
    }
#elif LUT_KV_NEON_BUILD
    if (lut_kv_has_neon_dotprod()) {
        if (calibrate_mu_k_neon(k_calib, start_t, n_k_tokens, mu_k) != 0) {
            return -1;
        }
        return lut_kv_calib_from_mu(mu_k, calib_out);
    }
#endif

    double sum[LUT_KV_D_HEAD];
    for (int j = 0; j < LUT_KV_D_HEAD; ++j) sum[j] = 0.0;

    for (int t = start_t; t < n_k_tokens; ++t) {
        const float *row = k_calib + (size_t)t * LUT_KV_D_HEAD;
        for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
            float v = row[j];
            if (!isfinite(v)) return -1;
            sum[j] += (double)v;
        }
    }

    for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
        mu_k[j] = (float)(sum[j] / (double)count);
    }
    return lut_kv_calib_from_mu(mu_k, calib_out);
}

int lut_kv_cache_set_calib(lut_kv_cache_t * restrict cache,
                           const lut_kv_calib_t * restrict calib) {
    if (!cache) return -1;
    if (!calib) {
        memset(cache->mu_k, 0, sizeof(cache->mu_k));
        cache->has_calib = 0;
        return 0;
    }

    for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
        if (!isfinite(calib->mu_k[i])) return -1;
    }
    memcpy(cache->mu_k, calib->mu_k, sizeof(cache->mu_k));
    cache->has_calib = 1;
    return 0;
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
    memset(cache->mu_k, 0, sizeof(cache->mu_k));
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
    /* Pure steady-state quantized format bitwidth (strictly excluding head `S` & tail `R`):
     * K = 2560B / 64 tok = 2.50 bpw, V = 4352B / 64 tok = 4.25 bpw, KV = 3.375 bpw.
     */
    const double page_bits = 8.0 * (double)(sizeof(lut_k_page64_t) + sizeof(lut_v_page64_t));
    const double page_elems = 2.0 * (double)LUT_KV_PAGE_TOKENS * (double)LUT_KV_D_HEAD;
    return page_bits / page_elems;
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

static void pack_nf2_k_token_scalar(const float y[LUT_KV_D_HEAD],
                                    int t,
                                    lut_k_page64_t * restrict dst) {
    const int byte_slot = k_tok_byte_slot(t);
    for (int b = 0; b < 4; ++b) {
        const float *grp = y + 32 * b;
        float v4[4];
        for (int c = 0; c < 4; ++c) {
            float p04 = fmaf(grp[c +  0], grp[c +  0], grp[c + 16] * grp[c + 16]);
            float p15 = fmaf(grp[c +  4], grp[c +  4], grp[c + 20] * grp[c + 20]);
            float p26 = fmaf(grp[c +  8], grp[c +  8], grp[c + 24] * grp[c + 24]);
            float p37 = fmaf(grp[c + 12], grp[c + 12], grp[c + 28] * grp[c + 28]);
            v4[c] = (p04 + p26) + (p15 + p37);
        }
        float sq_sum = (v4[0] + v4[2]) + (v4[1] + v4[3]);
        if (!(sq_sum > 0.0f)) {
            dst->half_scales[b][t] = 0u;
            for (int sg = 0; sg < 8; ++sg) {
                dst->codes[b][sg][byte_slot] = 0u;
            }
            continue;
        }
        float sigma = sqrtf(sq_sum * (1.0f / 32.0f) + LUT_KV_NF2_RMS_EPS);
        dst->half_scales[b][t] = fp32_to_fp16_bits(sigma);
        float thr = LUT_KV_NF2_TAU_POS * sigma;
        for (int sg = 0; sg < 8; ++sg) {
            uint8_t pk = 0u;
            for (int j = 0; j < 4; ++j) {
                float yj = grp[4 * sg + j];
                uint8_t idx = (uint8_t)((yj > -thr) + (yj > 0.0f) + (yj > thr));
                pk |= (uint8_t)(idx << (2 * j));
            }
            dst->codes[b][sg][byte_slot] = pk;
        }
    }
}

static void pack_k_page64_slots_scalar(const float * restrict k_rows,
                                       int start_tok,
                                       int count,
                                       int zero_dst,
                                       const float * restrict mu_k,
                                       lut_k_page64_t * restrict dst) {
    if (zero_dst) memset(dst, 0, sizeof(*dst));
    if (count <= 0) return;
    float sign[LUT_KV_D_HEAD];
    lut_kv_hadamard_sign128(sign);

    for (int idx = 0; idx < count; ++idx) {
        const int t = start_tok + idx;
        const float *row = k_rows + (size_t)idx * LUT_KV_D_HEAD;
        float y[LUT_KV_D_HEAD];
        transform_k_row128(row, mu_k, sign, y);
        pack_nf2_k_token_scalar(y, t, dst);
    }
}

#if LUT_KV_AVX512_BUILD
LUT_KV_TARGET_AVX512
static void fwht128_avx512(float v[LUT_KV_D_HEAD]) {
    /* Stages len = 1, 2, 4, 8 in scalar pairs, then 512-bit vector stages len = 16, 32, 64. */
    for (int len = 1; len < 16; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < LUT_KV_D_HEAD; i += step) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    __m512 r0 = _mm512_load_ps(v +   0), r1 = _mm512_load_ps(v +  16);
    __m512 r2 = _mm512_load_ps(v +  32), r3 = _mm512_load_ps(v +  48);
    __m512 r4 = _mm512_load_ps(v +  64), r5 = _mm512_load_ps(v +  80);
    __m512 r6 = _mm512_load_ps(v +  96), r7 = _mm512_load_ps(v + 112);

    /* len = 16 */
    __m512 t0 = _mm512_add_ps(r0, r1), t1 = _mm512_sub_ps(r0, r1);
    __m512 t2 = _mm512_add_ps(r2, r3), t3 = _mm512_sub_ps(r2, r3);
    __m512 t4 = _mm512_add_ps(r4, r5), t5 = _mm512_sub_ps(r4, r5);
    __m512 t6 = _mm512_add_ps(r6, r7), t7 = _mm512_sub_ps(r6, r7);
    /* len = 32 */
    r0 = _mm512_add_ps(t0, t2); r2 = _mm512_sub_ps(t0, t2);
    r1 = _mm512_add_ps(t1, t3); r3 = _mm512_sub_ps(t1, t3);
    r4 = _mm512_add_ps(t4, t6); r6 = _mm512_sub_ps(t4, t6);
    r5 = _mm512_add_ps(t5, t7); r7 = _mm512_sub_ps(t5, t7);
    /* len = 64 + normalize by 1/sqrt(128) */
    const __m512 v_inv = _mm512_set1_ps(0.08838834764831844f);
    _mm512_store_ps(v +   0, _mm512_mul_ps(_mm512_add_ps(r0, r4), v_inv));
    _mm512_store_ps(v +  16, _mm512_mul_ps(_mm512_add_ps(r1, r5), v_inv));
    _mm512_store_ps(v +  32, _mm512_mul_ps(_mm512_add_ps(r2, r6), v_inv));
    _mm512_store_ps(v +  48, _mm512_mul_ps(_mm512_add_ps(r3, r7), v_inv));
    _mm512_store_ps(v +  64, _mm512_mul_ps(_mm512_sub_ps(r0, r4), v_inv));
    _mm512_store_ps(v +  80, _mm512_mul_ps(_mm512_sub_ps(r1, r5), v_inv));
    _mm512_store_ps(v +  96, _mm512_mul_ps(_mm512_sub_ps(r2, r6), v_inv));
    _mm512_store_ps(v + 112, _mm512_mul_ps(_mm512_sub_ps(r3, r7), v_inv));
}

LUT_KV_ALWAYS_INLINE
void pack_nf2_k_token_avx512(const float y[LUT_KV_D_HEAD],
                             int t,
                             lut_k_page64_t * restrict dst) {
    const int byte_slot = k_tok_byte_slot(t);
    const __m512  v_zero   = _mm512_setzero_ps();
    const __m512i v_one32  = _mm512_set1_epi32(1);
    const __m256i v_magic  = _mm256_set1_epi32(0x01041040);

    for (int b = 0; b < 4; ++b) {
        const float *grp = y + 32 * b;
        __m512 lo = _mm512_load_ps(grp +  0);
        __m512 hi = _mm512_load_ps(grp + 16);

        __m512 sq16 = _mm512_fmadd_ps(lo, lo, _mm512_mul_ps(hi, hi));
        __m256 sq8  = _mm256_add_ps(_mm512_castps512_ps256(sq16), _mm512_extractf32x8_ps(sq16, 1));
        __m128 v4   = _mm_add_ps(_mm256_castps256_ps128(sq8), _mm256_extractf128_ps(sq8, 1));
        __m128 v2   = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
        float sq_sum = _mm_cvtss_f32(_mm_add_ss(v2, _mm_movehdup_ps(v2)));

        if (!(sq_sum > 0.0f)) {
            dst->half_scales[b][t] = 0u;
            for (int sg = 0; sg < 8; ++sg) {
                dst->codes[b][sg][byte_slot] = 0u;
            }
            continue;
        }

        float sigma = sqrtf(sq_sum * (1.0f / 32.0f) + LUT_KV_NF2_RMS_EPS);
        __m128i h_sc = _mm_cvtps_ph(_mm_set_ss(sigma), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        dst->half_scales[b][t] = (uint16_t)_mm_extract_epi16(h_sc, 0);

        float thr = LUT_KV_NF2_TAU_POS * sigma;
        __m512 v_pos_thr = _mm512_set1_ps(thr);
        __m512 v_neg_thr = _mm512_set1_ps(-thr);

        __m512i c_lo = _mm512_setzero_si512();
        c_lo = _mm512_mask_add_epi32(c_lo, _mm512_cmp_ps_mask(lo, v_neg_thr, _CMP_GT_OQ), c_lo, v_one32);
        c_lo = _mm512_mask_add_epi32(c_lo, _mm512_cmp_ps_mask(lo, v_zero,    _CMP_GT_OQ), c_lo, v_one32);
        c_lo = _mm512_mask_add_epi32(c_lo, _mm512_cmp_ps_mask(lo, v_pos_thr, _CMP_GT_OQ), c_lo, v_one32);

        __m512i c_hi = _mm512_setzero_si512();
        c_hi = _mm512_mask_add_epi32(c_hi, _mm512_cmp_ps_mask(hi, v_neg_thr, _CMP_GT_OQ), c_hi, v_one32);
        c_hi = _mm512_mask_add_epi32(c_hi, _mm512_cmp_ps_mask(hi, v_zero,    _CMP_GT_OQ), c_hi, v_one32);
        c_hi = _mm512_mask_add_epi32(c_hi, _mm512_cmp_ps_mask(hi, v_pos_thr, _CMP_GT_OQ), c_hi, v_one32);

        __m256i idx32 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm512_cvtepi32_epi8(c_lo)),
            _mm512_cvtepi32_epi8(c_hi), 1);
        __m256i pk32 = _mm256_srli_epi32(_mm256_mullo_epi32(idx32, v_magic), 24);
        uint8_t pk_bytes[8];
        _mm_storel_epi64((__m128i *)pk_bytes, _mm256_cvtepi32_epi8(pk32));
        for (int sg = 0; sg < 8; ++sg) {
            dst->codes[b][sg][byte_slot] = pk_bytes[sg];
        }
    }
}

LUT_KV_TARGET_AVX512
static void pack_k_page64_slots_lutattn_avx512(const float * restrict k_rows,
                                               int start_tok,
                                               int count,
                                               int zero_dst,
                                               const float * restrict mu_k,
                                               lut_k_page64_t * restrict dst) {
    if (zero_dst) memset(dst, 0, sizeof(*dst));
    if (count <= 0) return;
    float sign[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    lut_kv_hadamard_sign128(sign);

    for (int idx = 0; idx < count; ++idx) {
        const int t = start_tok + idx;
        const float *row = k_rows + (size_t)idx * LUT_KV_D_HEAD;
        float y[LUT_KV_D_HEAD] __attribute__((aligned(64)));
        if (mu_k) {
            for (int i = 0; i < LUT_KV_D_HEAD; i += 16) {
                __m512 vx = _mm512_sub_ps(_mm512_loadu_ps(row + i), _mm512_loadu_ps(mu_k + i));
                _mm512_store_ps(y + i, _mm512_mul_ps(vx, _mm512_load_ps(sign + i)));
            }
        } else {
            for (int i = 0; i < LUT_KV_D_HEAD; i += 16) {
                _mm512_store_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(row + i), _mm512_load_ps(sign + i)));
            }
        }
        fwht128_avx512(y);
        pack_nf2_k_token_avx512(y, t, dst);
    }
    _mm256_zeroupper();
}
#endif

#if LUT_KV_NEON_BUILD
#include "lut_kv_neon_pack.inc"
#endif

static void pack_k_page64_slots(const float * restrict k_rows,
                                int start_tok,
                                int count,
                                int zero_dst,
                                const float * restrict mu_k,
                                lut_k_page64_t * restrict dst) {
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR) {
#if LUT_KV_AVX512_BUILD
        if (lut_kv_has_avx512()) {
            pack_k_page64_slots_lutattn_avx512(k_rows, start_tok, count, zero_dst, mu_k, dst);
            return;
        }
#elif LUT_KV_NEON_BUILD
        if (lut_kv_has_neon_dotprod()) {
            pack_k_page64_slots_lutattn_neon(k_rows, start_tok, count, zero_dst, mu_k, dst);
            return;
        }
#endif
    }
    pack_k_page64_slots_scalar(k_rows, start_tok, count, zero_dst, mu_k, dst);
}

static void pack_k_page64(const float * restrict k_rows,
                          int count,
                          int skip_prefix,
                          const float * restrict mu_k,
                          lut_k_page64_t * restrict dst) {
    pack_k_page64_slots(k_rows + (size_t)skip_prefix * LUT_KV_D_HEAD,
                        skip_prefix,
                        count - skip_prefix,
                        1,
                        mu_k,
                        dst);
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
int mxfp4_eb_ceil_from_amax(float amax) {
    float q = amax / 6.0f;
    uint32_t qu;
    memcpy(&qu, &q, sizeof(qu));
    if (__builtin_expect(qu >= 0x00800000u, 1)) {
        int e = (int)((qu >> 23) & 0xFFu) - 127;
        int eb = e + ((qu & 0x007FFFFFu) != 0u ? 1 : 0);
        return (eb > 126) ? 126 : eb;
    }
    return -126;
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
            const float scale = mxfp4_power_of_two(candidate_exponents[delta]);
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

                int eb = mxfp4_eb_ceil_from_amax(amax);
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

LUT_KV_TARGET_AVX512
static int encode_v_row_nosearch_avx512(const float * restrict row,
                                        uint8_t exp_out[4],
                                        uint8_t codes_out[LUT_KV_D_HEAD]) {
    const __m512 v_inf = _mm512_set1_ps(INFINITY);
    const float max_safe = sqrtf(FLT_MAX) * (1.0f / 32.0f);
    for (int b = 0; b < 4; ++b) {
        __m512 lo = _mm512_loadu_ps(row + b * 32);
        __m512 hi = _mm512_loadu_ps(row + b * 32 + 16);
        __mmask16 nonfinite =
            _mm512_cmp_ps_mask(lo, lo, _CMP_UNORD_Q) |
            _mm512_cmp_ps_mask(_mm512_abs_ps(lo), v_inf, _CMP_GE_OQ) |
            _mm512_cmp_ps_mask(hi, hi, _CMP_UNORD_Q) |
            _mm512_cmp_ps_mask(_mm512_abs_ps(hi), v_inf, _CMP_GE_OQ);
        if (nonfinite) {
            _mm256_zeroupper();
            return 0;
        }
        float amax = max_abs_32_avx512(lo, hi);
        if (amax <= 0.0f) {
            exp_out[b] = 0u;
            memset(codes_out + b * 32, 0, 32);
            continue;
        }
        if (amax > max_safe) {
            _mm256_zeroupper();
            return 0;
        }
        int eb = mxfp4_eb_ceil_from_amax(amax);
        exp_out[b] = (uint8_t)(127 + eb);
        __m512 inv_scale = _mm512_set1_ps(mxfp4_power_of_two(-eb));
        _mm_storeu_si128((__m128i *)(codes_out + b * 32),
                         encode_mxfp4_16_avx512(lo, inv_scale));
        _mm_storeu_si128((__m128i *)(codes_out + b * 32 + 16),
                         encode_mxfp4_16_avx512(hi, inv_scale));
    }
    _mm256_zeroupper();
    return 1;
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
                       int v_mse_scale_search) {
    if (!cache || !k_in || !v_in || n_tokens <= 0 || n_tokens > cache->max_tokens) return -1;
    init_static_tables();

    int k_quant_pages = 0;
    int qk_tokens     = 0;
    if (cache->residual_k == 0) {
        k_quant_pages = (n_tokens + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
        qk_tokens     = n_tokens;
    } else if ((cache->residual_k % LUT_KV_PAGE_TOKENS) == 0) {
        /* Standard LUTAttn block-flush cadence: flush complete `residual_k`-token blocks
         * (e.g., 128 tokens = 2 x 64-token pages); trailing `< residual_k` tokens stay raw FP16.
         */
        qk_tokens     = (n_tokens / cache->residual_k) * cache->residual_k;
        k_quant_pages = qk_tokens / LUT_KV_PAGE_TOKENS;
    } else {
        int quantizable_k = n_tokens > cache->residual_k ? (n_tokens - cache->residual_k) : 0;
        k_quant_pages     = quantizable_k / LUT_KV_PAGE_TOKENS;
        qk_tokens         = k_quant_pages * LUT_KV_PAGE_TOKENS;
    }
    int tail_k_tokens = n_tokens - qk_tokens;

    /* Optional sink tokens [0 .. k_sink_len) stay raw FP16 when page 0 is quantized. */
    int k_sink_len = 0;
    if (k_quant_pages > 0 && cache->sink_tokens > 0) {
        k_sink_len = (qk_tokens < cache->sink_tokens) ? qk_tokens : cache->sink_tokens;
        for (int t = 0; t < k_sink_len; ++t) {
            const float *src_row = k_in + (size_t)t * LUT_KV_D_HEAD;
            float       *dst_row = cache->k_sink + (size_t)t * LUT_KV_D_HEAD;
            for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
                dst_row[i] = fp16_bits_to_fp32(fp32_to_fp16_bits(src_row[i]));
            }
        }
    }

    const float *mu_ptr = cache->has_calib ? cache->mu_k : NULL;
    for (int p = 0; p < k_quant_pages; ++p) {
        int base = p * LUT_KV_PAGE_TOKENS;
        int cnt  = (qk_tokens - base < LUT_KV_PAGE_TOKENS) ? (qk_tokens - base) : LUT_KV_PAGE_TOKENS;
        int skip_prefix = (p == 0) ? k_sink_len : 0;
        const float *k_src = k_in + (size_t)base * LUT_KV_D_HEAD;
        pack_k_page64(k_src, cnt, skip_prefix, mu_ptr, &cache->k_pages[p]);
    }

    /* Trailing `< residual_k` K tokens stay raw unrotated FP16 (neither centered nor rotated). */
    for (int t = 0; t < tail_k_tokens; ++t) {
        const float *src_row = k_in + (size_t)(qk_tokens + t) * LUT_KV_D_HEAD;
        float       *dst_row = cache->k_tail + (size_t)t * LUT_KV_D_HEAD;
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            dst_row[i] = fp16_bits_to_fp32(fp32_to_fp16_bits(src_row[i]));
        }
    }

    /* Value pages are packed directly without rotation (zero copy, zero FWHT). */
    int total_v_pages = (n_tokens + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    for (int p = 0; p < total_v_pages; ++p) {
        int base = p * LUT_KV_PAGE_TOKENS;
        int cnt  = (n_tokens - base < LUT_KV_PAGE_TOKENS) ? (n_tokens - base) : LUT_KV_PAGE_TOKENS;
        pack_v_page64(v_in + (size_t)base * LUT_KV_D_HEAD, cnt, v_mse_scale_search, &cache->v_pages[p]);
    }

    cache->k_sink_len       = k_sink_len;
    cache->num_full_k_pages = k_quant_pages;
    cache->num_full_v_pages = n_tokens / LUT_KV_PAGE_TOKENS;
    cache->k_tail_len       = tail_k_tokens;
    cache->v_tail_len       = n_tokens % LUT_KV_PAGE_TOKENS;
    cache->l_kv             = n_tokens;
    return 0;
}

/* ========================================================================== *
 * 3. Shared Query T-MAC LUT Preparation (Signed FWHT + Raw Tail Shift)       *
 * ========================================================================== */

typedef lut_kv_prepared_q_t prepared_q_t;

static void prepare_query_lut_raw_scalar(const float * restrict mu_k,
                                         int has_calib,
                                         const float * restrict q_row,
                                         float scale,
                                         prepared_q_t * restrict pq) {
    float score_log2_scale  = scale * LOG2_E_F;
    float score_idx28_scale = score_log2_scale * 28.0f;
    float sign[LUT_KV_D_HEAD];
    float q_rot[LUT_KV_D_HEAD];
    lut_kv_hadamard_sign128(sign);

    double q_mu_dot = 0.0;
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
        q_rot[i] = q_row[i] * sign[i];
        pq->q_raw_scaled[i]       = q_row[i] * score_log2_scale;
        pq->q_raw_scaled_idx28[i] = q_row[i] * score_idx28_scale;
        if (has_calib && mu_k) {
            q_mu_dot += (double)q_row[i] * (double)mu_k[i];
        }
    }
    pq->q_mu_log2  = (float)(q_mu_dot * (double)score_log2_scale);
    pq->q_mu_idx28 = (float)(q_mu_dot * (double)score_idx28_scale);
    lut_kv_fwht128(q_rot);

    for (int b = 0; b < 4; ++b) {
        const float *qb = q_rot + b * 32;
        float max_pair_sum = 0.0f;
        for (int p = 0; p < 16; ++p) {
            float s = fabsf(qb[2 * p + 0]) + fabsf(qb[2 * p + 1]);
            if (s > max_pair_sum) max_pair_sum = s;
        }
        float m_peak = LUT_KV_NF2_C2 * max_pair_sum;
        if (m_peak == 0.0f) {
            pq->lut_scale_idx28[b] = 0.0f;
            memset(pq->lut_u8[b], 63, sizeof(pq->lut_u8[b]));
        } else {
            float delta_q = m_peak / 63.0f;
            float inv_delta = 63.0f / m_peak;
            pq->lut_scale_idx28[b] = delta_q * score_idx28_scale;
            for (int p = 0; p < 16; ++p) {
                float q0 = qb[2 * p + 0], q1 = qb[2 * p + 1];
                float a[4], b_arr[4];
                for (int k = 0; k < 4; ++k) {
                    a[k]     = q0 * k_nf2_levels[k];
                    b_arr[k] = q1 * k_nf2_levels[k];
                }
                for (int i1 = 0; i1 < 4; ++i1) {
                    for (int i0 = 0; i0 < 4; ++i0) {
                        float tm = (a[i0] + b_arr[i1]) * inv_delta;
                        float r = nearbyintf(fmaxf(-64.0f, fminf(64.0f, tm)));
                        int qi = (int)r;
                        if (qi < -63) qi = -63;
                        else if (qi > 63) qi = 63;
                        pq->lut_u8[b][p][4 * i1 + i0] = (uint8_t)(qi + 63);
                    }
                }
            }
        }
    }
}

#if LUT_KV_AVX512_BUILD
LUT_KV_TARGET_AVX512
static void prepare_query_lut_raw_avx512(const float * restrict mu_k,
                                         int has_calib,
                                         const float * restrict q_row,
                                         float scale,
                                         prepared_q_t * restrict pq) {
    float score_log2_scale  = scale * LOG2_E_F;
    float score_idx28_scale = score_log2_scale * 28.0f;
    float sign[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    float q_rot[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    lut_kv_hadamard_sign128(sign);

    const __m512 v_sls    = _mm512_set1_ps(score_log2_scale);
    const __m512 v_sidx28 = _mm512_set1_ps(score_idx28_scale);
    for (int i = 0; i < LUT_KV_D_HEAD; i += 16) {
        __m512 vq = _mm512_loadu_ps(q_row + i);
        _mm512_store_ps(q_rot + i, _mm512_mul_ps(vq, _mm512_load_ps(sign + i)));
        _mm512_store_ps(pq->q_raw_scaled + i,       _mm512_mul_ps(vq, v_sls));
        _mm512_store_ps(pq->q_raw_scaled_idx28 + i, _mm512_mul_ps(vq, v_sidx28));
    }
    double q_mu_dot = 0.0;
    if (has_calib && mu_k) {
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            q_mu_dot += (double)q_row[i] * (double)mu_k[i];
        }
    }
    pq->q_mu_log2  = (float)(q_mu_dot * (double)score_log2_scale);
    pq->q_mu_idx28 = (float)(q_mu_dot * (double)score_idx28_scale);
    fwht128_avx512(q_rot);

    const __m512 vc_i0 = _mm512_setr_ps(
        -LUT_KV_NF2_C2, -LUT_KV_NF2_C1, LUT_KV_NF2_C1, LUT_KV_NF2_C2,
        -LUT_KV_NF2_C2, -LUT_KV_NF2_C1, LUT_KV_NF2_C1, LUT_KV_NF2_C2,
        -LUT_KV_NF2_C2, -LUT_KV_NF2_C1, LUT_KV_NF2_C1, LUT_KV_NF2_C2,
        -LUT_KV_NF2_C2, -LUT_KV_NF2_C1, LUT_KV_NF2_C1, LUT_KV_NF2_C2);
    const __m512 vc_i1 = _mm512_setr_ps(
        -LUT_KV_NF2_C2, -LUT_KV_NF2_C2, -LUT_KV_NF2_C2, -LUT_KV_NF2_C2,
        -LUT_KV_NF2_C1, -LUT_KV_NF2_C1, -LUT_KV_NF2_C1, -LUT_KV_NF2_C1,
         LUT_KV_NF2_C1,  LUT_KV_NF2_C1,  LUT_KV_NF2_C1,  LUT_KV_NF2_C1,
         LUT_KV_NF2_C2,  LUT_KV_NF2_C2,  LUT_KV_NF2_C2,  LUT_KV_NF2_C2);
    const __m512  v_minf  = _mm512_set1_ps(-64.0f);
    const __m512  v_maxf  = _mm512_set1_ps(64.0f);
    const __m512i v_min63 = _mm512_set1_epi32(-63);
    const __m512i v_max63 = _mm512_set1_epi32(63);

    for (int b = 0; b < 4; ++b) {
        const float *qb = q_rot + b * 32;
        float max_pair_sum = 0.0f;
        for (int p = 0; p < 16; ++p) {
            float s = fabsf(qb[2 * p + 0]) + fabsf(qb[2 * p + 1]);
            if (s > max_pair_sum) max_pair_sum = s;
        }
        float m_peak = LUT_KV_NF2_C2 * max_pair_sum;
        if (m_peak == 0.0f) {
            pq->lut_scale_idx28[b] = 0.0f;
            memset(pq->lut_u8[b], 63, sizeof(pq->lut_u8[b]));
        } else {
            float delta_q = m_peak / 63.0f;
            __m512 v_inv = _mm512_set1_ps(63.0f / m_peak);
            pq->lut_scale_idx28[b] = delta_q * score_idx28_scale;
            for (int p = 0; p < 16; ++p) {
                __m512 va = _mm512_mul_ps(_mm512_set1_ps(qb[2 * p + 0]), vc_i0);
                __m512 vb = _mm512_mul_ps(_mm512_set1_ps(qb[2 * p + 1]), vc_i1);
                __m512 tm = _mm512_mul_ps(_mm512_add_ps(va, vb), v_inv);
                tm = _mm512_max_ps(v_minf, _mm512_min_ps(v_maxf, tm));
                __m512i qi = _mm512_cvt_roundps_epi32(
                    tm, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                qi = _mm512_add_epi32(_mm512_max_epi32(v_min63, _mm512_min_epi32(v_max63, qi)), v_max63);
                _mm_store_si128((__m128i *)pq->lut_u8[b][p], _mm512_cvtepi32_epi8(qi));
            }
        }
    }
    _mm256_zeroupper();
}
#elif LUT_KV_NEON_BUILD
LUT_KV_TARGET_NEON
static void prepare_query_lut_raw_neon(const float * restrict mu_k,
                                       int has_calib,
                                       const float * restrict q_row,
                                       float scale,
                                       prepared_q_t * restrict pq) {
    float score_log2_scale  = scale * LOG2_E_F;
    float score_idx28_scale = score_log2_scale * 28.0f;
    float sign[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    float q_rot[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    lut_kv_hadamard_sign128(sign);

    for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
        float32x4_t vq = vld1q_f32(q_row + i);
        vst1q_f32(q_rot + i, vmulq_f32(vq, vld1q_f32(sign + i)));
        vst1q_f32(pq->q_raw_scaled + i,       vmulq_n_f32(vq, score_log2_scale));
        vst1q_f32(pq->q_raw_scaled_idx28 + i, vmulq_n_f32(vq, score_idx28_scale));
    }
    double q_mu_dot = 0.0;
    if (has_calib && mu_k) {
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            q_mu_dot += (double)q_row[i] * (double)mu_k[i];
        }
    }
    pq->q_mu_log2  = (float)(q_mu_dot * (double)score_log2_scale);
    pq->q_mu_idx28 = (float)(q_mu_dot * (double)score_idx28_scale);
    fwht128_neon(q_rot);

    const float32x4_t vc      = vld1q_f32(k_nf2_levels);
    const int16x8_t   vmin_63 = vdupq_n_s16(-63);
    const int16x8_t   vmax_63 = vdupq_n_s16(63);
    const uint8x16_t  v63_u8  = vdupq_n_u8(63);

    for (int b = 0; b < 4; ++b) {
        const float *qb = q_rot + b * 32;
        float32x4x2_t pr0 = vld2q_f32(qb +  0);
        float32x4x2_t pr1 = vld2q_f32(qb +  8);
        float32x4x2_t pr2 = vld2q_f32(qb + 16);
        float32x4x2_t pr3 = vld2q_f32(qb + 24);
        float32x4_t s0 = vaddq_f32(vabsq_f32(pr0.val[0]), vabsq_f32(pr0.val[1]));
        float32x4_t s1 = vaddq_f32(vabsq_f32(pr1.val[0]), vabsq_f32(pr1.val[1]));
        float32x4_t s2 = vaddq_f32(vabsq_f32(pr2.val[0]), vabsq_f32(pr2.val[1]));
        float32x4_t s3 = vaddq_f32(vabsq_f32(pr3.val[0]), vabsq_f32(pr3.val[1]));
        float max_pair_sum = vmaxvq_f32(vmaxq_f32(vmaxq_f32(s0, s1), vmaxq_f32(s2, s3)));
        float m_peak = LUT_KV_NF2_C2 * max_pair_sum;

        if (m_peak == 0.0f) {
            pq->lut_scale_idx28[b] = 0.0f;
            for (int p = 0; p < 16; ++p) {
                vst1q_u8(pq->lut_u8[b][p], v63_u8);
            }
        } else {
            float delta_q = m_peak / 63.0f;
            float inv_delta = 63.0f / m_peak;
            pq->lut_scale_idx28[b] = delta_q * score_idx28_scale;
            for (int p = 0; p < 16; ++p) {
                float32x4_t va = vmulq_n_f32(vc, qb[2 * p + 0]);
                float32x4_t vb = vmulq_n_f32(vc, qb[2 * p + 1]);
                int32x4_t r0 = vcvtnq_s32_f32(vmulq_n_f32(vaddq_f32(va, vdupq_laneq_f32(vb, 0)), inv_delta));
                int32x4_t r1 = vcvtnq_s32_f32(vmulq_n_f32(vaddq_f32(va, vdupq_laneq_f32(vb, 1)), inv_delta));
                int32x4_t r2 = vcvtnq_s32_f32(vmulq_n_f32(vaddq_f32(va, vdupq_laneq_f32(vb, 2)), inv_delta));
                int32x4_t r3 = vcvtnq_s32_f32(vmulq_n_f32(vaddq_f32(va, vdupq_laneq_f32(vb, 3)), inv_delta));
                int16x8_t q01 = vcombine_s16(vqmovn_s32(r0), vqmovn_s32(r1));
                int16x8_t q23 = vcombine_s16(vqmovn_s32(r2), vqmovn_s32(r3));
                q01 = vaddq_s16(vmaxq_s16(vmin_63, vminq_s16(vmax_63, q01)), vmax_63);
                q23 = vaddq_s16(vmaxq_s16(vmin_63, vminq_s16(vmax_63, q23)), vmax_63);
                vst1q_u8(pq->lut_u8[b][p], vcombine_u8(vqmovun_s16(q01), vqmovun_s16(q23)));
            }
        }
    }
}
#endif

static void prepare_query_lut_raw(const float * restrict mu_k,
                                  int has_calib,
                                  const float * restrict q_row,
                                  float scale,
                                  prepared_q_t * restrict pq) {
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR) {
#if LUT_KV_AVX512_BUILD
        if (lut_kv_has_avx512()) {
            prepare_query_lut_raw_avx512(mu_k, has_calib, q_row, scale, pq);
            return;
        }
#elif LUT_KV_NEON_BUILD
        if (lut_kv_has_neon_dotprod()) {
            prepare_query_lut_raw_neon(mu_k, has_calib, q_row, scale, pq);
            return;
        }
#endif
    }
    prepare_query_lut_raw_scalar(mu_k, has_calib, q_row, scale, pq);
}

static void prepare_query_lut(const lut_kv_cache_t * restrict cache,
                              const float * restrict q_row,
                              float scale,
                              prepared_q_t * restrict pq) {
    prepare_query_lut_raw(cache->has_calib ? cache->mu_k : NULL, cache->has_calib, q_row, scale, pq);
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
    return fmaf((float)centered_sum, scale, score);
}

static inline int16_t float_idx28_to_i16_sat(float x) {
    if (!(x > -32767.0f)) return (int16_t)-32767;
    if (x >= 32767.0f) return (int16_t)32767;
    return (int16_t)nearbyintf(x);
}

static inline int16_t sat_i32_to_i16(int32_t x) {
    if (x < -32768) return (int16_t)-32768;
    if (x > 32767)  return (int16_t)32767;
    return (int16_t)x;
}

static inline int16_t sat_active_idx28_i16(int32_t x) {
    if (x < -32767) return (int16_t)-32767;
    if (x > 32767)  return (int16_t)32767;
    return (int16_t)x;
}

static inline int floor_div28_i32(int32_t x) {
    return (x >= 0) ? (int)(x / 28) : (int)((x - 27) / 28);
}

static inline int floor_exp_idx28(int32_t peak_idx28) {
    int e = floor_div28_i32(peak_idx28) - 2;
    if (e < -127) e = -127;
    else if (e > 127) e = 127;
    return e;
}

static inline int32_t blasst_tau_to_idx28(float tau_log2) {
    if (!(tau_log2 > -100000.0f)) return INT32_MIN;
    return (int32_t)ceilf(tau_log2 * 28.0f);
}

static inline float fast_pow2i_f32(int exp) {
    if (__builtin_expect(exp > 127, 0)) return INFINITY;
    uint32_t bits = (__builtin_expect(exp >= -126, 1))
                        ? ((uint32_t)(exp + 127) << 23)
                        : ((exp >= -149) ? (1u << (exp + 149)) : 0u);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float fast_ldexp_sum_f32(int sum, int exp) {
    if (__builtin_expect(exp >= -126, 1)) {
        return (float)sum * fast_pow2i_f32(exp);
    }
    return ((float)sum * fast_pow2i_f32(exp + 24)) * 5.9604644775390625e-8f;
}

static inline void partial_init_idx28_state(lut_kv_partial_t * restrict part,
                                            int * restrict has_max_out,
                                            int16_t * restrict rmax_i16_out) {
    if (part->row_max > -INFINITY) {
        int16_t rmax_i16 = float_idx28_to_i16_sat(part->row_max * 28.0f);
        float snapped = (float)rmax_i16 * (1.0f / 28.0f);
        if (part->denominator > 0.0f && part->row_max != snapped) {
            float alpha = exp2f(part->row_max - snapped);
            part->denominator *= alpha;
            for (int j = 0; j < LUT_KV_D_HEAD; ++j) part->acc[j] *= alpha;
        }
        *has_max_out  = 1;
        *rmax_i16_out = rmax_i16;
    } else {
        *has_max_out  = 0;
        *rmax_i16_out = 0;
    }
}


static inline uint8_t lookup_exp2_mxfp4_idx28_scalar(int16_t x_i16, int16_t bias28) {
    int32_t idx = (int32_t)x_i16 - (int32_t)bias28;
    if (idx <= 0) return g_exp2_mxfp4_lut[0];
    if (idx >= 127) return g_exp2_mxfp4_lut[127];
    return g_exp2_mxfp4_lut[idx];
}

static void eval_sub32_softp_pv_idx28_scalar(const int16_t scores32[32],
                                             int valid_cnt,
                                             int16_t p_sub_i16,
                                             int16_t row_max_i16,
                                             const lut_v_page64_t * restrict vp,
                                             int sub,
                                             float * restrict denominator,
                                             float acc_out[128]) {
    int16_t u_i16[32];
    for (int t = 0; t < valid_cnt; ++t) {
        u_i16[t] = sat_i32_to_i16((int32_t)scores32[t] - (int32_t)row_max_i16);
    }

    int e_p = floor_exp_idx28((int32_t)p_sub_i16 - (int32_t)row_max_i16);
    int16_t bias_p = (int16_t)(28 * e_p - 58);
    int sum_p2 = 0;
    for (int t = 0; t < valid_cnt; ++t) {
        sum_p2 += (int)lookup_exp2_mxfp4_idx28_scalar(u_i16[t], bias_p);
    }
    if (sum_p2 == 0) {
        return;
    }
    *denominator += fast_ldexp_sum_f32(sum_p2, e_p - 1);

    for (int b = 0; b < 4; ++b) {
        int16_t u_tilde[32];
        int16_t p_tilde = INT16_MIN;
        for (int t = 0; t < valid_cnt; ++t) {
            uint8_t ue_v = vp->exp[sub][b][t];
            if (ue_v == 0u) {
                u_tilde[t] = INT16_MIN;
            } else {
                int32_t ev28 = 28 * ((int32_t)ue_v - 127);
                int16_t val = sat_active_idx28_i16((int32_t)u_i16[t] + ev28);
                u_tilde[t] = val;
                if (val > p_tilde) p_tilde = val;
            }
        }
        if (p_tilde == INT16_MIN) continue;

        int e_tb = floor_exp_idx28((int32_t)p_tilde);
        int16_t bias_tb = (int16_t)(28 * e_tb - 58);
        uint8_t pv_u8[32];
        int nz_sum = 0;
        for (int t = 0; t < valid_cnt; ++t) {
            uint8_t w = (u_tilde[t] == INT16_MIN)
                            ? 0u
                            : lookup_exp2_mxfp4_idx28_scalar(u_tilde[t], bias_tb);
            pv_u8[t] = w;
            nz_sum += (int)w;
        }
        for (int t = valid_cnt; t < 32; ++t) pv_u8[t] = 0u;
        if (nz_sum == 0) continue;

        float blk_scale = fast_pow2i_f32(e_tb - 2);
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
                acc_out[dp * 16 + c] = fmaf((float)acc_i32, blk_scale, acc_out[dp * 16 + c]);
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
    int32_t tau_idx28 = blasst_tau_to_idx28(tau_log2);
    init_static_tables();
    double t_start = prof ? now_seconds() : 0.0;
    if (prof) memset(prof, 0, sizeof(*prof));

    int total_pages  = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    int full_k_pages = cache->num_full_k_pages;

    for (int qi = 0; qi < n_q; ++qi) {
        prepared_q_t pq;
        prepare_query_lut(cache, q_in + (size_t)qi * LUT_KV_D_HEAD, scale, &pq);

        int     has_max     = 0;
        int16_t row_max_i16 = 0;
        float   denominator = 0.0f;
        float   acc_out[128];
        memset(acc_out, 0, sizeof(acc_out));

        for (int p = 0; p < total_pages; ++p) {
            int base_tok = p * LUT_KV_PAGE_TOKENS;
            int page_cnt = (cache->l_kv - base_tok < LUT_KV_PAGE_TOKENS)
                               ? (cache->l_kv - base_tok)
                               : LUT_KV_PAGE_TOKENS;
            int16_t scores[64];

            if (p < full_k_pages) {
                const lut_k_page64_t *kp = &cache->k_pages[p];
                float f_scores[64];
                for (int t = 0; t < page_cnt; ++t) f_scores[t] = 0.0f;
                for (int b = 0; b < 4; ++b) {
                    float ls = pq.lut_scale_idx28[b];
                    for (int t = 0; t < page_cnt; ++t) {
                        int slot = k_tok_byte_slot(t);
                        int sum_u = 0;
                        for (int sg = 0; sg < 8; ++sg) {
                            uint8_t pk = kp->codes[b][sg][slot];
                            uint8_t u0 = pq.lut_u8[b][2 * sg][pk & 0x0Fu];
                            uint8_t u1 = pq.lut_u8[b][2 * sg + 1][(pk >> 4) & 0x0Fu];
                            sum_u += (int)u0 + (int)u1;
                        }
                        float hs = fp16_bits_to_fp32(kp->half_scales[b][t]);
                        f_scores[t] = accumulate_k_score(f_scores[t], sum_u - 1008, hs * ls);
                    }
                }
                for (int t = 0; t < page_cnt; ++t) {
                    scores[t] = float_idx28_to_i16_sat(f_scores[t]);
                }
                if (p == 0 && cache->k_sink_len > 0) {
                    int sink_cnt = cache->k_sink_len < page_cnt ? cache->k_sink_len : page_cnt;
                    for (int t = 0; t < sink_cnt; ++t) {
                        const float *kr = cache->k_sink + (size_t)t * LUT_KV_D_HEAD;
                        float dot = 0.0f;
                        for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq.q_raw_scaled_idx28[j] * kr[j];
                        scores[t] = float_idx28_to_i16_sat(dot - pq.q_mu_idx28);
                    }
                }
            } else {
                int tail_offset = (p - full_k_pages) * LUT_KV_PAGE_TOKENS;
                for (int t = 0; t < page_cnt; ++t) {
                    const float *kr = cache->k_tail + (size_t)(tail_offset + t) * LUT_KV_D_HEAD;
                    float dot = 0.0f;
                    for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq.q_raw_scaled_idx28[j] * kr[j];
                    scores[t] = float_idx28_to_i16_sat(dot - pq.q_mu_idx28);
                }
            }
            for (int t = page_cnt; t < 64; ++t) scores[t] = INT16_MIN;

            int cnt0 = page_cnt < 32 ? page_cnt : 32;
            int cnt1 = page_cnt > 32 ? (page_cnt - 32) : 0;
            int16_t p_sub0 = INT16_MIN, p_sub1 = INT16_MIN;
            for (int t = 0; t < cnt0; ++t) if (scores[t] > p_sub0) p_sub0 = scores[t];
            for (int t = 0; t < cnt1; ++t) if (scores[32 + t] > p_sub1) p_sub1 = scores[32 + t];
            int16_t page_max = (cnt1 > 0 && p_sub1 > p_sub0) ? p_sub1 : p_sub0;

            int n_subs = (cnt1 > 0) ? 2 : 1;
            if (prof) prof->pages_total++;

            if (has_max && ((int32_t)page_max - (int32_t)row_max_i16) < tau_idx28) {
                if (prof) {
                    prof->pages_skipped++;
                    prof->groups_total   += (uint64_t)n_subs;
                    prof->groups_skipped += (uint64_t)n_subs;
                }
                continue;
            }

            const lut_v_page64_t *vp = &cache->v_pages[p];
            int     cnt_arr[2]   = {cnt0, cnt1};
            int16_t p_sub_arr[2] = {p_sub0, p_sub1};
            for (int sub = 0; sub < n_subs; ++sub) {
                int16_t p_sub = p_sub_arr[sub];
                if (prof) prof->groups_total++;

                if (!has_max) {
                    row_max_i16 = p_sub;
                    has_max     = 1;
                } else if (p_sub > row_max_i16) {
                    float alpha = exp2f((float)((int32_t)row_max_i16 - (int32_t)p_sub) * (1.0f / 28.0f));
                    denominator *= alpha;
                    for (int j = 0; j < 128; ++j) acc_out[j] *= alpha;
                    row_max_i16 = p_sub;
                } else if (((int32_t)p_sub - (int32_t)row_max_i16) < tau_idx28) {
                    if (prof) prof->groups_skipped++;
                    continue;
                }

                eval_sub32_softp_pv_idx28_scalar(scores + sub * 32, cnt_arr[sub], p_sub, row_max_i16,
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

#define GQA_TILE_MAX 4
#define SUPER_PAGES  2 /* 2 pages * 64 tok = 128 tok (~13.5 KiB K+V < 48 KiB L1d across 4 GQA heads!) */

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


LUT_KV_ALWAYS_INLINE int16_t hmax_epi16_512(__m512i v) {
    __m256i m256 = _mm256_max_epi16(_mm512_castsi512_si256(v),
                                    _mm512_extracti64x4_epi64(v, 1));
    __m128i m128 = _mm_max_epi16(_mm256_castsi256_si128(m256),
                                 _mm256_extracti128_si256(m256, 1));
    m128 = _mm_max_epi16(m128, _mm_shuffle_epi32(m128, _MM_SHUFFLE(1, 0, 3, 2)));
    m128 = _mm_max_epi16(m128, _mm_shuffle_epi32(m128, _MM_SHUFFLE(2, 3, 0, 1)));
    m128 = _mm_max_epi16(m128, _mm_shufflelo_epi16(m128, _MM_SHUFFLE(2, 3, 0, 1)));
    return (int16_t)_mm_extract_epi16(m128, 0);
}

LUT_KV_ALWAYS_INLINE __m512i pack_f32x32_to_s16_idx28_avx512(__m512 f_lo, __m512 f_hi) {
    const __m512 vmin = _mm512_set1_ps(-32767.0f);
    const __m512 vmax = _mm512_set1_ps( 32767.0f);
    __m256i s0 = _mm512_cvtsepi32_epi16(_mm512_cvt_roundps_epi32(
        _mm512_max_ps(vmin, _mm512_min_ps(vmax, f_lo)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    __m256i s1 = _mm512_cvtsepi32_epi16(_mm512_cvt_roundps_epi32(
        _mm512_max_ps(vmin, _mm512_min_ps(vmax, f_hi)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    return _mm512_inserti64x4(_mm512_castsi256_si512(s0), s1, 1);
}

/* Single-query QK scorer outputting 64 INT16 idx28 lookup coordinates in ONLY 2 ZMM registers! */
LUT_KV_ALWAYS_INLINE void score_k_page64_idx28_avx512(const prepared_q_t * restrict pq,
                                                      const lut_k_page64_t * restrict kp,
                                                      __m512i *sub0_i16,
                                                      __m512i *sub1_i16) {
    const __m512i v_0f   = _mm512_set1_epi8(0x0F);
    const __m512i v_00ff = _mm512_set1_epi16(0x00FF);
    const __m512i v_bias = _mm512_set1_epi16(1008);

    __m512 f0 = _mm512_setzero_ps(), f1 = _mm512_setzero_ps();
    __m512 f2 = _mm512_setzero_ps(), f3 = _mm512_setzero_ps();

    for (int b = 0; b < 4; ++b) {
        __m512i acc_lo = _mm512_setzero_si512();
        __m512i acc_hi = _mm512_setzero_si512();

        #pragma GCC unroll 8
        for (int sg = 0; sg < 8; ++sg) {
            __m512i zlut0 = _mm512_broadcast_i32x4(
                _mm_load_si128((const __m128i *)pq->lut_u8[b][2 * sg]));
            __m512i zlut1 = _mm512_broadcast_i32x4(
                _mm_load_si128((const __m128i *)pq->lut_u8[b][2 * sg + 1]));
            __m512i pk   = _mm512_load_si512(kp->codes[b][sg]);
            __m512i idx0 = _mm512_and_si512(pk, v_0f);
            __m512i idx1 = _mm512_and_si512(_mm512_srli_epi16(pk, 4), v_0f);

            __m512i u0 = _mm512_shuffle_epi8(zlut0, idx0);
            __m512i u1 = _mm512_shuffle_epi8(zlut1, idx1);
            __m512i u  = _mm512_add_epi8(u0, u1);

            acc_lo = _mm512_add_epi16(acc_lo, _mm512_and_si512(u, v_00ff));
            acc_hi = _mm512_add_epi16(acc_hi, _mm512_srli_epi16(u, 8));
        }

        __m512i s_lo16 = _mm512_sub_epi16(acc_lo, v_bias);
        __m512i s_hi16 = _mm512_sub_epi16(acc_hi, v_bias);

        __m512 v_ls = _mm512_set1_ps(pq->lut_scale_idx28[b]);
        __m512 hs0 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] +  0))));
        __m512 hs1 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 16))));
        __m512 hs2 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 32))));
        __m512 hs3 = _mm512_mul_ps(v_ls, _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 48))));

        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s_lo16))),      hs0, f0);
        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s_lo16, 1))), hs1, f1);
        f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s_hi16))),      hs2, f2);
        f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s_hi16, 1))), hs3, f3);
    }

    *sub0_i16 = pack_f32x32_to_s16_idx28_avx512(f0, f1);
    *sub1_i16 = pack_f32x32_to_s16_idx28_avx512(f2, f3);
}

/* 2-Query GQA shared-K-load & shared-nibble/FP16-scale-unpack scorer (0 ZMM spills!). */
LUT_KV_ALWAYS_INLINE void score_k_page64_2q_idx28_avx512(const prepared_q_t * restrict pq2,
                                                         const lut_k_page64_t * restrict kp,
                                                         __m512i s_out[2][2]) {
    const __m512i v_0f   = _mm512_set1_epi8(0x0F);
    const __m512i v_00ff = _mm512_set1_epi16(0x00FF);
    const __m512i v_bias = _mm512_set1_epi16(1008);

    __m512 f0_0 = _mm512_setzero_ps(), f0_1 = _mm512_setzero_ps();
    __m512 f0_2 = _mm512_setzero_ps(), f0_3 = _mm512_setzero_ps();
    __m512 f1_0 = _mm512_setzero_ps(), f1_1 = _mm512_setzero_ps();
    __m512 f1_2 = _mm512_setzero_ps(), f1_3 = _mm512_setzero_ps();

    for (int b = 0; b < 4; ++b) {
        __m512i acc0_lo = _mm512_setzero_si512(), acc0_hi = _mm512_setzero_si512();
        __m512i acc1_lo = _mm512_setzero_si512(), acc1_hi = _mm512_setzero_si512();

        #pragma GCC unroll 8
        for (int sg = 0; sg < 8; ++sg) {
            __m512i pk   = _mm512_load_si512(kp->codes[b][sg]);
            __m512i idx0 = _mm512_and_si512(pk, v_0f);
            __m512i idx1 = _mm512_and_si512(_mm512_srli_epi16(pk, 4), v_0f);

            __m512i l0_0 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)pq2[0].lut_u8[b][2 * sg]));
            __m512i l0_1 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)pq2[0].lut_u8[b][2 * sg + 1]));
            __m512i u_q0 = _mm512_add_epi8(_mm512_shuffle_epi8(l0_0, idx0), _mm512_shuffle_epi8(l0_1, idx1));
            acc0_lo = _mm512_add_epi16(acc0_lo, _mm512_and_si512(u_q0, v_00ff));
            acc0_hi = _mm512_add_epi16(acc0_hi, _mm512_srli_epi16(u_q0, 8));

            __m512i l1_0 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)pq2[1].lut_u8[b][2 * sg]));
            __m512i l1_1 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)pq2[1].lut_u8[b][2 * sg + 1]));
            __m512i u_q1 = _mm512_add_epi8(_mm512_shuffle_epi8(l1_0, idx0), _mm512_shuffle_epi8(l1_1, idx1));
            acc1_lo = _mm512_add_epi16(acc1_lo, _mm512_and_si512(u_q1, v_00ff));
            acc1_hi = _mm512_add_epi16(acc1_hi, _mm512_srli_epi16(u_q1, 8));
        }

        __m512 h0 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] +  0)));
        __m512 h1 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 16)));
        __m512 h2 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 32)));
        __m512 h3 = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(kp->half_scales[b] + 48)));

        __m512i s0_lo = _mm512_sub_epi16(acc0_lo, v_bias), s0_hi = _mm512_sub_epi16(acc0_hi, v_bias);
        __m512 ls0 = _mm512_set1_ps(pq2[0].lut_scale_idx28[b]);
        f0_0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s0_lo))),      _mm512_mul_ps(ls0, h0), f0_0);
        f0_1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s0_lo, 1))), _mm512_mul_ps(ls0, h1), f0_1);
        f0_2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s0_hi))),      _mm512_mul_ps(ls0, h2), f0_2);
        f0_3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s0_hi, 1))), _mm512_mul_ps(ls0, h3), f0_3);

        __m512i s1_lo = _mm512_sub_epi16(acc1_lo, v_bias), s1_hi = _mm512_sub_epi16(acc1_hi, v_bias);
        __m512 ls1 = _mm512_set1_ps(pq2[1].lut_scale_idx28[b]);
        f1_0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s1_lo))),      _mm512_mul_ps(ls1, h0), f1_0);
        f1_1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s1_lo, 1))), _mm512_mul_ps(ls1, h1), f1_1);
        f1_2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(s1_hi))),      _mm512_mul_ps(ls1, h2), f1_2);
        f1_3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(s1_hi, 1))), _mm512_mul_ps(ls1, h3), f1_3);
    }

    s_out[0][0] = pack_f32x32_to_s16_idx28_avx512(f0_0, f0_1);
    s_out[0][1] = pack_f32x32_to_s16_idx28_avx512(f0_2, f0_3);
    s_out[1][0] = pack_f32x32_to_s16_idx28_avx512(f1_0, f1_1);
    s_out[1][1] = pack_f32x32_to_s16_idx28_avx512(f1_2, f1_3);
}

LUT_KV_TARGET_AVX512
static void score_k_tail_idx28_avx512(const float * restrict q_raw_scaled_idx28,
                                      float q_mu_idx28,
                                      const float * restrict k_tail,
                                      int page_cnt,
                                      __m512i *sub0_i16,
                                      __m512i *sub1_i16) {
    int16_t scores[64] __attribute__((aligned(64)));
    for (int t = 0; t < page_cnt; ++t) {
        const float *kr = k_tail + (size_t)t * 128;
        float dot = 0.0f;
        for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += q_raw_scaled_idx28[j] * kr[j];
        scores[t] = float_idx28_to_i16_sat(dot - q_mu_idx28);
    }
    for (int t = page_cnt; t < 64; ++t) scores[t] = INT16_MIN;
    *sub0_i16 = _mm512_load_si512((const __m512i *)(scores +  0));
    *sub1_i16 = _mm512_load_si512((const __m512i *)(scores + 32));
}

/* Pure-integer 64-weight MXFP4 encoder using lane-preserving `_mm512_cvtusepi16_epi8` (0 FP ops!). */
LUT_KV_ALWAYS_INLINE void encode_64_mxfp4_weights_idx28_avx512(
    __m512i ut_a, int16_t bias_a, __mmask32 nz_a,
    __m512i ut_b, int16_t bias_b, __mmask32 nz_b,
    __m512i lut_lo, __m512i lut_hi,
    uint8_t * restrict dst64, int * restrict sum_a, int * restrict sum_b) {
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_127  = _mm512_set1_epi8(127);

    __m256i idx_a = _mm512_cvtusepi16_epi8(
        _mm512_max_epi16(_mm512_subs_epi16(ut_a, _mm512_set1_epi16(bias_a)), v_zero));
    __m256i idx_b = _mm512_cvtusepi16_epi8(
        _mm512_max_epi16(_mm512_subs_epi16(ut_b, _mm512_set1_epi16(bias_b)), v_zero));

    __m512i idx = _mm512_min_epu8(
        _mm512_inserti64x4(_mm512_castsi256_si512(idx_a), idx_b, 1), v_127);

    __mmask64 valid_m = ((uint64_t)nz_a) | (((uint64_t)nz_b) << 32);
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

LUT_KV_ALWAYS_INLINE int encode_32_denom_sum_idx28_avx512(
    __m512i u_i16, int16_t bias28, __mmask32 valid_m,
    __m512i lut_lo, __m512i lut_hi) {
    const __m512i v_zero = _mm512_setzero_si512();
    const __m256i v_127y = _mm256_set1_epi8(127);

    __m256i idx256 = _mm256_min_epu8(
        _mm512_cvtusepi16_epi8(_mm512_max_epi16(_mm512_subs_epi16(u_i16, _mm512_set1_epi16(bias28)), v_zero)),
        v_127y);

    __m512i p2 = _mm512_maskz_permutex2var_epi8((__mmask64)valid_m, lut_lo,
                                                _mm512_castsi256_si512(idx256), lut_hi);
    __m256i sad_lo = _mm256_sad_epu8(_mm512_castsi512_si256(p2), _mm256_setzero_si256());
    __m128i a128   = _mm_add_epi64(_mm256_castsi256_si128(sad_lo), _mm256_extracti128_si256(sad_lo, 1));
    return (int)_mm_cvtsi128_si64(a128) + (int)_mm_extract_epi64(a128, 1);
}

LUT_KV_ALWAYS_INLINE void fuse_v_exp32_idx28_avx512(__m512i u_i16,
                                                    const uint8_t exp32[32],
                                                    __mmask32 valid_m,
                                                    __m512i *ut_out,
                                                    __mmask32 *nz_out,
                                                    int16_t *p_tilde_out) {
    __m256i raw = _mm256_loadu_si256((const __m256i *)exp32);
    __mmask32 nz = valid_m & _mm256_cmpneq_epu8_mask(raw, _mm256_setzero_si256());
    __m512i ev28 = _mm512_mullo_epi16(
        _mm512_sub_epi16(_mm512_cvtepu8_epi16(raw), _mm512_set1_epi16(127)),
        _mm512_set1_epi16(28));
    __m512i sum = _mm512_max_epi16(_mm512_adds_epi16(u_i16, ev28), _mm512_set1_epi16(-32767));
    __m512i r = _mm512_mask_mov_epi16(_mm512_set1_epi16(INT16_MIN), nz, sum);
    *ut_out = r;
    *nz_out = nz;
    *p_tilde_out = hmax_epi16_512(r);
}

LUT_KV_ALWAYS_INLINE void eval_page_softp_pv_idx28_avx512(
    __m512i sub0_i16, __m512i sub1_i16, int page_cnt,
    const lut_v_page64_t * restrict vp,
    int32_t tau_idx28,
    __m512i lut_lo, __m512i lut_hi, __m512i v_s8_lut, __m512i v_0f,
    int * restrict has_max_io, int16_t * restrict row_max_io,
    float * restrict denom_io,
    __m512 *f0, __m512 *f1, __m512 *f2, __m512 *f3,
    __m512 *f4, __m512 *f5, __m512 *f6, __m512 *f7,
    lut_kv_profile_t * restrict prof) {
    int cnt_arr[2] = { page_cnt < 32 ? page_cnt : 32, page_cnt > 32 ? (page_cnt - 32) : 0 };
    __mmask32 vm0 = cnt_arr[0] >= 32 ? 0xFFFFFFFFu : ((1u << cnt_arr[0]) - 1u);
    __mmask32 vm1 = cnt_arr[1] >= 32 ? 0xFFFFFFFFu : (cnt_arr[1] > 0 ? ((1u << cnt_arr[1]) - 1u) : 0u);
    if (__builtin_expect(page_cnt < 64, 0)) {
        const __m512i vninf = _mm512_set1_epi16(INT16_MIN);
        sub0_i16 = _mm512_mask_mov_epi16(vninf, vm0, sub0_i16);
        sub1_i16 = _mm512_mask_mov_epi16(vninf, vm1, sub1_i16);
    }

    int16_t p_sub_arr[2] = {
        hmax_epi16_512(sub0_i16),
        cnt_arr[1] > 0 ? hmax_epi16_512(sub1_i16) : (int16_t)INT16_MIN
    };
    int16_t page_max = (cnt_arr[1] > 0 && p_sub_arr[1] > p_sub_arr[0]) ? p_sub_arr[1] : p_sub_arr[0];
    int n_subs = (cnt_arr[1] > 0) ? 2 : 1;

    if (__builtin_expect(prof != NULL, 0)) prof->pages_total++;

    int     has_max     = *has_max_io;
    int16_t row_max_i16 = *row_max_io;
    float   denominator = *denom_io;

    if (has_max && ((int32_t)page_max - (int32_t)row_max_i16) < tau_idx28) {
        if (__builtin_expect(prof != NULL, 0)) {
            prof->pages_skipped++;
            prof->groups_total   += (uint64_t)n_subs;
            prof->groups_skipped += (uint64_t)n_subs;
        }
        return;
    }

    __m512i sub_vecs[2]   = { sub0_i16, sub1_i16 };
    __mmask32 vm_arr[2]   = { vm0, vm1 };
    for (int sub = 0; sub < n_subs; ++sub) {
        int16_t p_sub = p_sub_arr[sub];
        if (__builtin_expect(prof != NULL, 0)) prof->groups_total++;

        if (__builtin_expect(!has_max, 0)) {
            row_max_i16 = p_sub;
            has_max     = 1;
        } else if (__builtin_expect(p_sub > row_max_i16, 0)) {
            float alpha = exp2f((float)((int32_t)row_max_i16 - (int32_t)p_sub) * (1.0f / 28.0f));
            denominator *= alpha;
            __m512 va = _mm512_set1_ps(alpha);
            *f0 = _mm512_mul_ps(*f0, va); *f1 = _mm512_mul_ps(*f1, va);
            *f2 = _mm512_mul_ps(*f2, va); *f3 = _mm512_mul_ps(*f3, va);
            *f4 = _mm512_mul_ps(*f4, va); *f5 = _mm512_mul_ps(*f5, va);
            *f6 = _mm512_mul_ps(*f6, va); *f7 = _mm512_mul_ps(*f7, va);
            row_max_i16 = p_sub;
        } else if (((int32_t)p_sub - (int32_t)row_max_i16) < tau_idx28) {
            if (__builtin_expect(prof != NULL, 0)) prof->groups_skipped++;
            continue;
        }

        __mmask32 vm  = vm_arr[sub];
        __m512i u_i16 = _mm512_subs_epi16(sub_vecs[sub], _mm512_set1_epi16(row_max_i16));
        int e_p = floor_exp_idx28((int32_t)p_sub - (int32_t)row_max_i16);
        int16_t bias_p = (int16_t)(28 * e_p - 58);

        int sum_p2 = encode_32_denom_sum_idx28_avx512(u_i16, bias_p, vm, lut_lo, lut_hi);
        if (sum_p2 == 0) continue;
        denominator += fast_ldexp_sum_f32(sum_p2, e_p - 1);

        {
            __m512i ut0, ut1;
            __mmask32 nz0, nz1;
            int16_t pt0, pt1;
            fuse_v_exp32_idx28_avx512(u_i16, vp->exp[sub][0], vm, &ut0, &nz0, &pt0);
            fuse_v_exp32_idx28_avx512(u_i16, vp->exp[sub][1], vm, &ut1, &nz1, &pt1);

            int et0 = (pt0 != INT16_MIN) ? floor_exp_idx28((int32_t)pt0) : -127;
            int et1 = (pt1 != INT16_MIN) ? floor_exp_idx28((int32_t)pt1) : -127;
            uint8_t pv64[64] __attribute__((aligned(64)));
            int sum0 = 0, sum1 = 0;
            encode_64_mxfp4_weights_idx28_avx512(
                ut0, (int16_t)(28 * et0 - 58), nz0,
                ut1, (int16_t)(28 * et1 - 58), nz1,
                lut_lo, lut_hi, pv64, &sum0, &sum1);

            if (sum0 > 0 && pt0 != INT16_MIN) {
                vnni_pv_pair32_avx512(f0, f1, (const uint32_t *)(pv64 +  0),
                                      vp->qs[sub][0], vp->qs[sub][1], fast_pow2i_f32(et0 - 2), v_s8_lut, v_0f);
            }
            if (sum1 > 0 && pt1 != INT16_MIN) {
                vnni_pv_pair32_avx512(f2, f3, (const uint32_t *)(pv64 + 32),
                                      vp->qs[sub][2], vp->qs[sub][3], fast_pow2i_f32(et1 - 2), v_s8_lut, v_0f);
            }
        }
        {
            __m512i ut2, ut3;
            __mmask32 nz2, nz3;
            int16_t pt2, pt3;
            fuse_v_exp32_idx28_avx512(u_i16, vp->exp[sub][2], vm, &ut2, &nz2, &pt2);
            fuse_v_exp32_idx28_avx512(u_i16, vp->exp[sub][3], vm, &ut3, &nz3, &pt3);

            int et2 = (pt2 != INT16_MIN) ? floor_exp_idx28((int32_t)pt2) : -127;
            int et3 = (pt3 != INT16_MIN) ? floor_exp_idx28((int32_t)pt3) : -127;
            uint8_t pv64[64] __attribute__((aligned(64)));
            int sum2 = 0, sum3 = 0;
            encode_64_mxfp4_weights_idx28_avx512(
                ut2, (int16_t)(28 * et2 - 58), nz2,
                ut3, (int16_t)(28 * et3 - 58), nz3,
                lut_lo, lut_hi, pv64, &sum2, &sum3);

            if (sum2 > 0 && pt2 != INT16_MIN) {
                vnni_pv_pair32_avx512(f4, f5, (const uint32_t *)(pv64 +  0),
                                      vp->qs[sub][4], vp->qs[sub][5], fast_pow2i_f32(et2 - 2), v_s8_lut, v_0f);
            }
            if (sum3 > 0 && pt3 != INT16_MIN) {
                vnni_pv_pair32_avx512(f6, f7, (const uint32_t *)(pv64 + 32),
                                      vp->qs[sub][6], vp->qs[sub][7], fast_pow2i_f32(et3 - 2), v_s8_lut, v_0f);
            }
        }
    }

    *has_max_io = has_max;
    *row_max_io = row_max_i16;
    *denom_io   = denominator;
}

LUT_KV_TARGET_AVX512
static void apply_raw_sink_idx28_avx512(const prepared_q_t * restrict pq,
                                        const float * restrict k_sink,
                                        int sink_cnt,
                                        __m512i *sub0_io) {
    int16_t s0_buf[32] __attribute__((aligned(64)));
    _mm512_store_si512((__m512i *)s0_buf, *sub0_io);
    for (int t = 0; t < sink_cnt; ++t) {
        const float *kr = k_sink + (size_t)t * LUT_KV_D_HEAD;
        float dot = 0.0f;
        for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq->q_raw_scaled_idx28[j] * kr[j];
        s0_buf[t] = float_idx28_to_i16_sat(dot - pq->q_mu_idx28);
    }
    *sub0_io = _mm512_load_si512((const __m512i *)s0_buf);
}

LUT_KV_TARGET_AVX512
static void decode_query_page_range_idx28_avx512(const lut_kv_cache_t * restrict cache,
                                                 const prepared_q_t * restrict pq,
                                                 int p_start, int p_end,
                                                 int32_t tau_idx28,
                                                 int * restrict has_max_io,
                                                 int16_t * restrict row_max_io,
                                                 float * restrict denom_io,
                                                 float acc_mem[128],
                                                 lut_kv_profile_t * restrict prof) {
    const __m512i lut_lo   = _mm512_load_si512(g_exp2_mxfp4_lut + 0);
    const __m512i lut_hi   = _mm512_load_si512(g_exp2_mxfp4_lut + 64);
    const __m512i v_s8_lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)k_lut_s8_twice));
    const __m512i v_0f     = _mm512_set1_epi8(0x0F);

    __m512 f0 = _mm512_load_ps(acc_mem +   0), f1 = _mm512_load_ps(acc_mem +  16);
    __m512 f2 = _mm512_load_ps(acc_mem +  32), f3 = _mm512_load_ps(acc_mem +  48);
    __m512 f4 = _mm512_load_ps(acc_mem +  64), f5 = _mm512_load_ps(acc_mem +  80);
    __m512 f6 = _mm512_load_ps(acc_mem +  96), f7 = _mm512_load_ps(acc_mem + 112);

    int full_k_pages = cache->num_full_k_pages;
    for (int p = p_start; p < p_end; ++p) {
        if (p + 2 < full_k_pages) {
            _mm_prefetch((const char *)&cache->k_pages[p + 2], _MM_HINT_T1);
        }
        int base_tok = p * LUT_KV_PAGE_TOKENS;
        int page_cnt = (cache->l_kv - base_tok < LUT_KV_PAGE_TOKENS)
                           ? (cache->l_kv - base_tok)
                           : LUT_KV_PAGE_TOKENS;
        __m512i sub0_i16, sub1_i16;
        if (p < full_k_pages) {
            score_k_page64_idx28_avx512(pq, &cache->k_pages[p], &sub0_i16, &sub1_i16);
            if (__builtin_expect(p == 0 && cache->k_sink_len > 0, 0)) {
                int sink_cnt = cache->k_sink_len < page_cnt ? cache->k_sink_len : page_cnt;
                apply_raw_sink_idx28_avx512(pq, cache->k_sink, sink_cnt, &sub0_i16);
            }
        } else {
            int tail_offset = (p - full_k_pages) * LUT_KV_PAGE_TOKENS;
            score_k_tail_idx28_avx512(pq->q_raw_scaled_idx28, pq->q_mu_idx28,
                                      cache->k_tail + (size_t)tail_offset * LUT_KV_D_HEAD,
                                      page_cnt, &sub0_i16, &sub1_i16);
        }
        eval_page_softp_pv_idx28_avx512(
            sub0_i16, sub1_i16, page_cnt, &cache->v_pages[p], tau_idx28,
            lut_lo, lut_hi, v_s8_lut, v_0f,
            has_max_io, row_max_io, denom_io,
            &f0, &f1, &f2, &f3, &f4, &f5, &f6, &f7, prof);
    }

    _mm512_store_ps(acc_mem +   0, f0); _mm512_store_ps(acc_mem +  16, f1);
    _mm512_store_ps(acc_mem +  32, f2); _mm512_store_ps(acc_mem +  48, f3);
    _mm512_store_ps(acc_mem +  64, f4); _mm512_store_ps(acc_mem +  80, f5);
    _mm512_store_ps(acc_mem +  96, f6); _mm512_store_ps(acc_mem + 112, f7);
}

LUT_KV_TARGET_AVX512
static void decode_multiq_supertile_idx28_avx512(const lut_k_page64_t * restrict k_pool,
                                                 const lut_v_page64_t * restrict v_pool,
                                                 const int32_t * restrict page_table,
                                                 const float * restrict k_sink,
                                                 int k_sink_len,
                                                 const float * restrict k_tail,
                                                 int full_k_pages,
                                                 int total_tokens,
                                                 const prepared_q_t * restrict pq,
                                                 int q_cnt,
                                                 int p_start,
                                                 int p_end,
                                                 int32_t tau_idx28,
                                                 int has_max[GQA_TILE_MAX],
                                                 int16_t row_max[GQA_TILE_MAX],
                                                 float denom[GQA_TILE_MAX],
                                                 float (*acc_ptrs[GQA_TILE_MAX]),
                                                 lut_kv_profile_t * restrict prof) {
    const __m512i lut_lo   = _mm512_load_si512(g_exp2_mxfp4_lut + 0);
    const __m512i lut_hi   = _mm512_load_si512(g_exp2_mxfp4_lut + 64);
    const __m512i v_s8_lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)k_lut_s8_twice));
    const __m512i v_0f     = _mm512_set1_epi8(0x0F);

    /* 1. Shared K-page load & unpack across GQA query pairs into compact L1-resident INT16 buffer */
    int16_t s_buf[SUPER_PAGES][GQA_TILE_MAX][64] __attribute__((aligned(64)));
    int n_pages = p_end - p_start;
    for (int idx = 0; idx < n_pages; ++idx) {
        int p = p_start + idx;
        int phys_p = page_table ? (int)page_table[p] : p;
        int page_cnt = 64;
        if (total_tokens > 0 && total_tokens - 64 * p < page_cnt) page_cnt = total_tokens - 64 * p;
        if (page_cnt <= 0) continue;

        if (p < full_k_pages) {
            int q = 0;
            for (; q + 2 <= q_cnt; q += 2) {
                __m512i s2[2][2];
                score_k_page64_2q_idx28_avx512(pq + q, &k_pool[phys_p], s2);
                _mm512_store_si512((__m512i *)(s_buf[idx][q + 0] +  0), s2[0][0]);
                _mm512_store_si512((__m512i *)(s_buf[idx][q + 0] + 32), s2[0][1]);
                _mm512_store_si512((__m512i *)(s_buf[idx][q + 1] +  0), s2[1][0]);
                _mm512_store_si512((__m512i *)(s_buf[idx][q + 1] + 32), s2[1][1]);
            }
            for (; q < q_cnt; ++q) {
                __m512i s0, s1;
                score_k_page64_idx28_avx512(pq + q, &k_pool[phys_p], &s0, &s1);
                _mm512_store_si512((__m512i *)(s_buf[idx][q] +  0), s0);
                _mm512_store_si512((__m512i *)(s_buf[idx][q] + 32), s1);
            }
            if (__builtin_expect(p == 0 && k_sink != NULL && k_sink_len > 0, 0)) {
                int sink_cnt = k_sink_len < page_cnt ? k_sink_len : page_cnt;
                for (int q = 0; q < q_cnt; ++q) {
                    __m512i s0 = _mm512_load_si512((const __m512i *)(s_buf[idx][q] + 0));
                    apply_raw_sink_idx28_avx512(pq + q, k_sink, sink_cnt, &s0);
                    _mm512_store_si512((__m512i *)(s_buf[idx][q] + 0), s0);
                }
            }
        } else {
            int tail_offset = (p - full_k_pages) * LUT_KV_PAGE_TOKENS;
            for (int q = 0; q < q_cnt; ++q) {
                __m512i s0, s1;
                score_k_tail_idx28_avx512(pq[q].q_raw_scaled_idx28, pq[q].q_mu_idx28,
                                          k_tail + (size_t)tail_offset * LUT_KV_D_HEAD,
                                          page_cnt, &s0, &s1);
                _mm512_store_si512((__m512i *)(s_buf[idx][q] +  0), s0);
                _mm512_store_si512((__m512i *)(s_buf[idx][q] + 32), s1);
            }
        }
    }

    /* 2. Pure-integer Softmax + V-exp fusion + VNNI PV across L1-warm V super-tile */
    for (int q = 0; q < q_cnt; ++q) {
        float *acc_mem = acc_ptrs[q];
        __m512 f0 = _mm512_load_ps(acc_mem +   0), f1 = _mm512_load_ps(acc_mem +  16);
        __m512 f2 = _mm512_load_ps(acc_mem +  32), f3 = _mm512_load_ps(acc_mem +  48);
        __m512 f4 = _mm512_load_ps(acc_mem +  64), f5 = _mm512_load_ps(acc_mem +  80);
        __m512 f6 = _mm512_load_ps(acc_mem +  96), f7 = _mm512_load_ps(acc_mem + 112);

        for (int idx = 0; idx < n_pages; ++idx) {
            int p = p_start + idx;
            int page_cnt = 64;
            if (total_tokens > 0 && total_tokens - 64 * p < page_cnt) page_cnt = total_tokens - 64 * p;
            if (page_cnt <= 0) break;
            int phys_p = page_table ? (int)page_table[p] : p;
            __m512i sub0 = _mm512_load_si512((const __m512i *)(s_buf[idx][q] +  0));
            __m512i sub1 = _mm512_load_si512((const __m512i *)(s_buf[idx][q] + 32));
            eval_page_softp_pv_idx28_avx512(
                sub0, sub1, page_cnt, &v_pool[phys_p], tau_idx28,
                lut_lo, lut_hi, v_s8_lut, v_0f,
                &has_max[q], &row_max[q], &denom[q],
                &f0, &f1, &f2, &f3, &f4, &f5, &f6, &f7, prof);
        }

        _mm512_store_ps(acc_mem +   0, f0); _mm512_store_ps(acc_mem +  16, f1);
        _mm512_store_ps(acc_mem +  32, f2); _mm512_store_ps(acc_mem +  48, f3);
        _mm512_store_ps(acc_mem +  64, f4); _mm512_store_ps(acc_mem +  80, f5);
        _mm512_store_ps(acc_mem +  96, f6); _mm512_store_ps(acc_mem + 112, f7);
    }
}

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
    int32_t tau_idx28 = blasst_tau_to_idx28(tau_log2);

    for (int q_base = 0; q_base < n_q; q_base += GQA_TILE_MAX) {
        int q_cnt = (n_q - q_base < GQA_TILE_MAX) ? (n_q - q_base) : GQA_TILE_MAX;
        prepared_q_t pq[GQA_TILE_MAX];
        int     has_max[GQA_TILE_MAX];
        int16_t row_max[GQA_TILE_MAX];
        float   denominator[GQA_TILE_MAX];
        float   acc_mem[GQA_TILE_MAX][128] __attribute__((aligned(64)));
        float  *acc_ptrs[GQA_TILE_MAX];

        for (int q = 0; q < q_cnt; ++q) {
            prepare_query_lut(cache, q_in + (size_t)(q_base + q) * LUT_KV_D_HEAD, scale, &pq[q]);
            has_max[q]     = 0;
            row_max[q]     = 0;
            denominator[q] = 0.0f;
            memset(acc_mem[q], 0, sizeof(acc_mem[q]));
            acc_ptrs[q] = acc_mem[q];
        }

        if (q_cnt == 1) {
            decode_query_page_range_idx28_avx512(cache, &pq[0], 0, total_pages, tau_idx28,
                                                 &has_max[0], &row_max[0], &denominator[0],
                                                 acc_mem[0], prof);
        } else {
            for (int sp = 0; sp < total_pages; sp += SUPER_PAGES) {
                int p_end = (sp + SUPER_PAGES < total_pages) ? (sp + SUPER_PAGES) : total_pages;
                decode_multiq_supertile_idx28_avx512(
                    cache->k_pages, cache->v_pages, NULL,
                    cache->k_sink, cache->k_sink_len, cache->k_tail,
                    cache->num_full_k_pages, cache->l_kv,
                    pq, q_cnt, sp, p_end, tau_idx28,
                    has_max, row_max, denominator, acc_ptrs, prof);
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
#if LUT_KV_I8MM_BUILD
#include "lut_kv_i8mm_decode.inc"
#endif
#if LUT_KV_SME2_BUILD
#include "lut_kv_sme2_decode.inc"
#endif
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
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) {
        return lut_kv_attention_decode_avx512_impl(
            cache, q_in, n_q, scale, tau_log2, out, prof);
    }
#elif LUT_KV_NEON_BUILD
    switch (resolve_active_backend_for_call(n_q, 1 + (cache->l_kv - 1) / 64, tau_log2)) {
#if LUT_KV_SME2_BUILD
        case LUT_KV_BACKEND_SME2:
            return decode_sme2(cache, q_in, n_q, scale, tau_log2, out, prof);
#endif
#if LUT_KV_I8MM_BUILD
        case LUT_KV_BACKEND_ARMV86_I8MM:
            return decode_i8mm(cache, q_in, n_q, scale, tau_log2, out, prof);
#endif
        case LUT_KV_BACKEND_ARMV8_NEON:
            return decode_neon(cache, q_in, n_q, scale, tau_log2, out, prof);
        default:
            break;
    }
#endif
    return lut_kv_attention_decode_scalar(
        cache, q_in, n_q, scale, blasst_threshold_scale_factor, out, prof);
}

/* ========================================================================== *
 * 6. Page-Level Pack & Paged / Split-KV Attention Primitives                 *
 * ========================================================================== */

int lut_kv_pack_k_page64(const float * restrict k_rows,
                         int count,
                         int skip_prefix,
                         const lut_kv_calib_t * restrict calib,
                         lut_k_page64_t * restrict dst) {
    if (!k_rows || !dst || count <= 0 || count > LUT_KV_PAGE_TOKENS ||
        skip_prefix < 0 || skip_prefix > count) {
        return -1;
    }
    init_static_tables();
    const float *mu_ptr = calib ? calib->mu_k : NULL;
    pack_k_page64(k_rows, count, skip_prefix, mu_ptr, dst);
    return 0;
}

int lut_kv_pack_k_page64_range(const float * restrict k_rows,
                               int start_tok,
                               int count,
                               const lut_kv_calib_t * restrict calib,
                               lut_k_page64_t * restrict dst) {
    if (!k_rows || !dst || start_tok < 0 || count <= 0 ||
        start_tok + count > LUT_KV_PAGE_TOKENS) {
        return -1;
    }
    init_static_tables();
    const float *mu_ptr = calib ? calib->mu_k : NULL;
    pack_k_page64_slots(k_rows, start_tok, count, start_tok == 0, mu_ptr, dst);
    return 0;
}

static void encode_v_row_scalar(const float * restrict row,
                                int mse_scale_search,
                                uint8_t exp_out[4],
                                uint8_t codes_out[LUT_KV_D_HEAD]) {
    int n_deltas = mse_scale_search ? 3 : 1;
    for (int b = 0; b < 4; ++b) {
        const float *grp = row + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = fabsf(grp[j]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            exp_out[b] = 0u;
            memset(codes_out + b * 32, 0, 32);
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
        exp_out[b] = (uint8_t)(127 + best_eb);
        memcpy(codes_out + b * 32, best_c, 32);
    }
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

int lut_kv_pack_v_page64_range(const float * restrict v_rows,
                               int start_tok,
                               int count,
                               int mse_scale_search,
                               lut_v_page64_t * restrict dst) {
    if (!v_rows || !dst || start_tok < 0 || count <= 0 ||
        start_tok + count > LUT_KV_PAGE_TOKENS) {
        return -1;
    }
    if (start_tok == 0) {
        return lut_kv_pack_v_page64(v_rows, count, mse_scale_search, dst);
    }
    init_static_tables();
#if LUT_KV_AVX512_BUILD
    const int use_avx512 = (!mse_scale_search && lut_kv_has_avx512());
#elif LUT_KV_NEON_BUILD
    const int use_neon = (!mse_scale_search && lut_kv_has_neon_dotprod());
#endif
    for (int idx = 0; idx < count; ++idx) {
        const int t = start_tok + idx;
        const int sub = t >> 5;
        const int tr = t & 31;
        const float *row = v_rows + (size_t)idx * LUT_KV_D_HEAD;
        uint8_t exp_b[4];
        uint8_t tok_codes[LUT_KV_D_HEAD];
        int encoded = 0;
#if LUT_KV_AVX512_BUILD
        if (use_avx512) {
            encoded = encode_v_row_nosearch_avx512(row, exp_b, tok_codes);
        }
#elif LUT_KV_NEON_BUILD
        if (use_neon) {
            encoded = encode_v_row_nosearch_neon(row, exp_b, tok_codes);
        }
#endif
        if (!encoded) {
            encode_v_row_scalar(row, mse_scale_search, exp_b, tok_codes);
        }
        for (int b = 0; b < 4; ++b) {
            dst->exp[sub][b][tr] = exp_b[b];
        }
        const int g4 = (tr & 15) >> 2;
        const int k4 = tr & 3;
        if (tr < 16) {
            for (int dp = 0; dp < 8; ++dp) {
                const uint8_t *src_c = tok_codes + dp * 16;
                uint8_t *dst_vec = dst->qs[sub][dp][g4];
                for (int c = 0; c < 16; ++c) {
                    dst_vec[4 * c + k4] = (uint8_t)(src_c[c] & 0x0Fu);
                }
            }
        } else {
            for (int dp = 0; dp < 8; ++dp) {
                const uint8_t *src_c = tok_codes + dp * 16;
                uint8_t *dst_vec = dst->qs[sub][dp][g4];
                for (int c = 0; c < 16; ++c) {
                    uint8_t *cell = &dst_vec[4 * c + k4];
                    *cell = (uint8_t)((*cell & 0x0Fu) | ((src_c[c] & 0x0Fu) << 4));
                }
            }
        }
    }
    return 0;
}

int lut_kv_pack_sink_k(const float * restrict k_rows,
                       int n_sink,
                       float * restrict k_sink_dst) {
    if (n_sink < 0 || n_sink > LUT_KV_MAX_SINK) return -1;
    if (n_sink == 0) return 0;
    if (!k_rows || !k_sink_dst) return -1;
    for (int t = 0; t < n_sink; ++t) {
        const float *src_row = k_rows + (size_t)t * LUT_KV_D_HEAD;
        float       *dst_row = k_sink_dst + (size_t)t * LUT_KV_D_HEAD;
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            dst_row[i] = fp16_bits_to_fp32(fp32_to_fp16_bits(src_row[i]));
        }
    }
    return 0;
}

void lut_kv_prepare_q(const lut_kv_calib_t * restrict calib,
                      const float * restrict q_row,
                      float scale,
                      lut_kv_prepared_q_t * restrict pq_out) {
    if (!q_row || !pq_out) return;
    prepare_query_lut_raw(calib ? calib->mu_k : NULL, calib != NULL, q_row, scale, pq_out);
}

void lut_kv_partial_init(lut_kv_partial_t * restrict part) {
    if (!part) return;
    memset(part->acc, 0, sizeof(part->acc));
    part->row_max     = -INFINITY;
    part->denominator = 0.0f;
}

static void decode_query_paged_full_scalar(const lut_k_page64_t * restrict k_pool,
                                           const lut_v_page64_t * restrict v_pool,
                                           const int32_t * restrict page_table,
                                           const float * restrict k_sink,
                                           int k_sink_len,
                                           const lut_kv_prepared_q_t * restrict pq,
                                           int p_start,
                                           int p_end,
                                           int total_tokens,
                                           float tau_log2,
                                           lut_kv_partial_t * restrict part,
                                           lut_kv_profile_t * restrict prof) {
    int     has_max     = 0;
    int16_t row_max_i16 = 0;
    partial_init_idx28_state(part, &has_max, &row_max_i16);
    float  denominator = part->denominator;
    float *acc_out     = part->acc;
    int32_t tau_idx28  = blasst_tau_to_idx28(tau_log2);

    for (int p = p_start; p < p_end; ++p) {
        int page_cnt = 64;
        if (total_tokens > 0 && total_tokens - 64 * p < page_cnt) {
            page_cnt = total_tokens - 64 * p;
        }
        if (page_cnt <= 0) break;

        int phys_p = page_table ? (int)page_table[p] : p;
        const lut_k_page64_t *kp = &k_pool[phys_p];
        float   f_scores[64];
        int16_t scores[64];
        for (int t = 0; t < page_cnt; ++t) f_scores[t] = 0.0f;

        for (int b = 0; b < 4; ++b) {
            float ls = pq->lut_scale_idx28[b];
            for (int t = 0; t < page_cnt; ++t) {
                int slot = k_tok_byte_slot(t);
                int sum_u = 0;
                for (int sg = 0; sg < 8; ++sg) {
                    uint8_t pk = kp->codes[b][sg][slot];
                    uint8_t u0 = pq->lut_u8[b][2 * sg][pk & 0x0Fu];
                    uint8_t u1 = pq->lut_u8[b][2 * sg + 1][(pk >> 4) & 0x0Fu];
                    sum_u += (int)u0 + (int)u1;
                }
                float hs = fp16_bits_to_fp32(kp->half_scales[b][t]);
                f_scores[t] = accumulate_k_score(f_scores[t], sum_u - 1008, hs * ls);
            }
        }
        for (int t = 0; t < page_cnt; ++t) {
            scores[t] = float_idx28_to_i16_sat(f_scores[t]);
        }
        if (p == 0 && k_sink && k_sink_len > 0) {
            int sink_cnt = k_sink_len < page_cnt ? k_sink_len : page_cnt;
            for (int t = 0; t < sink_cnt; ++t) {
                const float *kr = k_sink + (size_t)t * LUT_KV_D_HEAD;
                float dot = 0.0f;
                for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += pq->q_raw_scaled_idx28[j] * kr[j];
                scores[t] = float_idx28_to_i16_sat(dot - pq->q_mu_idx28);
            }
        }
        for (int t = page_cnt; t < 64; ++t) scores[t] = INT16_MIN;

        int cnt0 = page_cnt < 32 ? page_cnt : 32;
        int cnt1 = page_cnt > 32 ? (page_cnt - 32) : 0;
        int16_t p_sub0 = INT16_MIN, p_sub1 = INT16_MIN;
        for (int t = 0; t < cnt0; ++t) if (scores[t] > p_sub0) p_sub0 = scores[t];
        for (int t = 0; t < cnt1; ++t) if (scores[32 + t] > p_sub1) p_sub1 = scores[32 + t];
        int16_t page_max = (cnt1 > 0 && p_sub1 > p_sub0) ? p_sub1 : p_sub0;
        int n_subs = (cnt1 > 0) ? 2 : 1;

        if (prof) prof->pages_total++;
        if (has_max && ((int32_t)page_max - (int32_t)row_max_i16) < tau_idx28) {
            if (prof) {
                prof->pages_skipped++;
                prof->groups_total   += (uint64_t)n_subs;
                prof->groups_skipped += (uint64_t)n_subs;
            }
            continue;
        }

        const lut_v_page64_t *vp = &v_pool[phys_p];
        int     cnt_arr[2]   = {cnt0, cnt1};
        int16_t p_sub_arr[2] = {p_sub0, p_sub1};
        for (int sub = 0; sub < n_subs; ++sub) {
            int16_t p_sub = p_sub_arr[sub];
            if (prof) prof->groups_total++;
            if (!has_max) {
                row_max_i16 = p_sub;
                has_max     = 1;
            } else if (p_sub > row_max_i16) {
                float alpha = exp2f((float)((int32_t)row_max_i16 - (int32_t)p_sub) * (1.0f / 28.0f));
                denominator *= alpha;
                for (int j = 0; j < LUT_KV_D_HEAD; ++j) acc_out[j] *= alpha;
                row_max_i16 = p_sub;
            } else if (((int32_t)p_sub - (int32_t)row_max_i16) < tau_idx28) {
                if (prof) prof->groups_skipped++;
                continue;
            }
            eval_sub32_softp_pv_idx28_scalar(scores + sub * 32, cnt_arr[sub], p_sub, row_max_i16,
                                             vp, sub, &denominator, acc_out);
        }
    }

    part->row_max     = has_max ? ((float)row_max_i16 * (1.0f / 28.0f)) : -INFINITY;
    part->denominator = denominator;
}

#if LUT_KV_AVX512_BUILD


LUT_KV_TARGET_AVX512
static void decode_query_paged_full_idx28_avx512(const lut_k_page64_t * restrict k_pool,
                                                 const lut_v_page64_t * restrict v_pool,
                                                 const int32_t * restrict page_table,
                                                 const float * restrict k_sink,
                                                 int k_sink_len,
                                                 const lut_kv_prepared_q_t * restrict pq,
                                                 int p_start,
                                                 int p_end,
                                                 int total_tokens,
                                                 int32_t tau_idx28,
                                                 lut_kv_partial_t * restrict part,
                                                 lut_kv_profile_t * restrict prof) {
    const __m512i lut_lo   = _mm512_load_si512(g_exp2_mxfp4_lut + 0);
    const __m512i lut_hi   = _mm512_load_si512(g_exp2_mxfp4_lut + 64);
    const __m512i v_s8_lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)k_lut_s8_twice));
    const __m512i v_0f     = _mm512_set1_epi8(0x0F);

    int     has_max     = 0;
    int16_t row_max_i16 = 0;
    partial_init_idx28_state(part, &has_max, &row_max_i16);
    float   denominator = part->denominator;

    __m512 f0 = _mm512_load_ps(part->acc +   0), f1 = _mm512_load_ps(part->acc +  16);
    __m512 f2 = _mm512_load_ps(part->acc +  32), f3 = _mm512_load_ps(part->acc +  48);
    __m512 f4 = _mm512_load_ps(part->acc +  64), f5 = _mm512_load_ps(part->acc +  80);
    __m512 f6 = _mm512_load_ps(part->acc +  96), f7 = _mm512_load_ps(part->acc + 112);

    for (int p = p_start; p < p_end; ++p) {
        int page_cnt = 64;
        if (total_tokens > 0 && total_tokens - 64 * p < page_cnt) {
            page_cnt = total_tokens - 64 * p;
        }
        if (page_cnt <= 0) break;

        if (p + 2 < p_end) {
            int pf_p = page_table ? (int)page_table[p + 2] : (p + 2);
            _mm_prefetch((const char *)&k_pool[pf_p], _MM_HINT_T1);
        }

        int phys_p = page_table ? (int)page_table[p] : p;
        __m512i sub0_i16, sub1_i16;
        score_k_page64_idx28_avx512(pq, &k_pool[phys_p], &sub0_i16, &sub1_i16);
        if (__builtin_expect(p == 0 && k_sink != NULL && k_sink_len > 0, 0)) {
            int sink_cnt = k_sink_len < page_cnt ? k_sink_len : page_cnt;
            apply_raw_sink_idx28_avx512(pq, k_sink, sink_cnt, &sub0_i16);
        }

        eval_page_softp_pv_idx28_avx512(
            sub0_i16, sub1_i16, page_cnt, &v_pool[phys_p], tau_idx28,
            lut_lo, lut_hi, v_s8_lut, v_0f,
            &has_max, &row_max_i16, &denominator,
            &f0, &f1, &f2, &f3, &f4, &f5, &f6, &f7, prof);
    }

    _mm512_store_ps(part->acc +   0, f0); _mm512_store_ps(part->acc +  16, f1);
    _mm512_store_ps(part->acc +  32, f2); _mm512_store_ps(part->acc +  48, f3);
    _mm512_store_ps(part->acc +  64, f4); _mm512_store_ps(part->acc +  80, f5);
    _mm512_store_ps(part->acc +  96, f6); _mm512_store_ps(part->acc + 112, f7);
    part->row_max     = has_max ? ((float)row_max_i16 * (1.0f / 28.0f)) : -INFINITY;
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
                                          int total_tokens,
                                          float tau_log2,
                                          lut_kv_partial_t * restrict parts,
                                          lut_kv_profile_t * restrict prof) {
    int32_t tau_idx28 = blasst_tau_to_idx28(tau_log2);
    for (int q_base = 0; q_base < n_q; q_base += GQA_TILE_MAX) {
        int q_cnt = (n_q - q_base < GQA_TILE_MAX) ? (n_q - q_base) : GQA_TILE_MAX;
        if (q_cnt == 1) {
            decode_query_paged_full_idx28_avx512(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                                 &pq_arr[q_base], p_start, p_end, total_tokens,
                                                 tau_idx28, &parts[q_base], prof);
        } else {
            int     has_max[GQA_TILE_MAX];
            int16_t row_max[GQA_TILE_MAX];
            float   denom[GQA_TILE_MAX];
            float  *acc_ptrs[GQA_TILE_MAX];
            for (int q = 0; q < q_cnt; ++q) {
                partial_init_idx28_state(&parts[q_base + q], &has_max[q], &row_max[q]);
                denom[q]    = parts[q_base + q].denominator;
                acc_ptrs[q] = parts[q_base + q].acc;
            }
            for (int sp = p_start; sp < p_end; sp += SUPER_PAGES) {
                int sp_end = (sp + SUPER_PAGES < p_end) ? (sp + SUPER_PAGES) : p_end;
                decode_multiq_supertile_idx28_avx512(
                    k_pool, v_pool, page_table, k_sink, k_sink_len, NULL,
                    p_end, total_tokens,
                    &pq_arr[q_base], q_cnt, sp, sp_end, tau_idx28,
                    has_max, row_max, denom, acc_ptrs, prof);
            }
            for (int q = 0; q < q_cnt; ++q) {
                parts[q_base + q].row_max     = has_max[q] ? ((float)row_max[q] * (1.0f / 28.0f)) : -INFINITY;
                parts[q_base + q].denominator = denom[q];
            }
        }
    }
    _mm256_zeroupper();
}


LUT_KV_TARGET_AVX512
static void attend_raw_tail_avx512_impl(const float * restrict k_tail_raw,
                                        const float * restrict v_tail_raw,
                                        int tail_len,
                                        const lut_kv_prepared_q_t * restrict pq_arr,
                                        int n_q,
                                        lut_kv_partial_t * restrict parts) {
    for (int qi = 0; qi < n_q; ++qi) {
        const float *qp = pq_arr[qi].q_raw_scaled;
        const float q_mu = pq_arr[qi].q_mu_log2;
        __m512 q0 = _mm512_load_ps(qp +   0), q1 = _mm512_load_ps(qp +  16);
        __m512 q2 = _mm512_load_ps(qp +  32), q3 = _mm512_load_ps(qp +  48);
        __m512 q4 = _mm512_load_ps(qp +  64), q5 = _mm512_load_ps(qp +  80);
        __m512 q6 = _mm512_load_ps(qp +  96), q7 = _mm512_load_ps(qp + 112);

        float scores[LUT_KV_DEFAULT_RESIDUAL_K];
        float tail_max = -INFINITY;
        for (int t = 0; t < tail_len; ++t) {
            const float *kr = k_tail_raw + (size_t)t * LUT_KV_D_HEAD;
            __m512 a0 = _mm512_mul_ps(q0, _mm512_loadu_ps(kr +   0));
            __m512 a1 = _mm512_mul_ps(q1, _mm512_loadu_ps(kr +  16));
            __m512 a2 = _mm512_mul_ps(q2, _mm512_loadu_ps(kr +  32));
            __m512 a3 = _mm512_mul_ps(q3, _mm512_loadu_ps(kr +  48));
            a0 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(kr +  64), a0);
            a1 = _mm512_fmadd_ps(q5, _mm512_loadu_ps(kr +  80), a1);
            a2 = _mm512_fmadd_ps(q6, _mm512_loadu_ps(kr +  96), a2);
            a3 = _mm512_fmadd_ps(q7, _mm512_loadu_ps(kr + 112), a3);
            float s = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3))) - q_mu;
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

int lut_kv_attention_paged_range(const lut_k_page64_t * restrict k_pool,
                                 const lut_v_page64_t * restrict v_pool,
                                 const int32_t * restrict page_table,
                                 const float * restrict k_sink,
                                 int k_sink_len,
                                 const lut_kv_prepared_q_t * restrict pq_arr,
                                 int n_q,
                                 int p_start,
                                 int p_end,
                                 int total_tokens,
                                 float tau_log2,
                                 lut_kv_partial_t * restrict parts,
                                 lut_kv_profile_t * restrict prof) {
    if (!k_pool || !v_pool || !pq_arr || !parts || n_q <= 0 ||
        p_start < 0 || p_end < p_start || total_tokens < 0 || isnan(tau_log2) ||
        k_sink_len < 0 || k_sink_len > LUT_KV_MAX_SINK) {
        return -1;
    }
    if (total_tokens > 0) {
        int max_end = (total_tokens + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
        if (p_end > max_end) p_end = max_end;
    }
    if (p_start >= p_end) return 0;
    init_static_tables();
#if LUT_KV_AVX512_BUILD
    if (lut_kv_has_avx512()) {
        decode_paged_full_avx512_impl(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                      pq_arr, n_q, p_start, p_end, total_tokens, tau_log2, parts, prof);
        return 0;
    }
#elif LUT_KV_NEON_BUILD
    {
        int active = resolve_active_backend_for_call(n_q, p_end - p_start, tau_log2);
        const neon_page_source_t source = {
            .k = k_pool, .v = v_pool, .table = page_table,
            .k_sink = k_sink, .sink_len = k_sink_len,
            .packed_pages = p_end, .tokens = total_tokens
        };
#if LUT_KV_SME2_BUILD
        if (active == LUT_KV_BACKEND_SME2) {
            sme2_page_range(&source, pq_arr, n_q, p_start, p_end, tau_log2, parts, prof);
            return 0;
        }
#endif
#if LUT_KV_I8MM_BUILD
        if (active == LUT_KV_BACKEND_ARMV86_I8MM) {
            i8mm_page_range(&source, pq_arr, n_q, p_start, p_end, tau_log2, parts, prof);
            return 0;
        }
#endif
        if (active == LUT_KV_BACKEND_ARMV8_NEON) {
            neon_page_range(&source, pq_arr, n_q, p_start, p_end, tau_log2, parts, prof);
            return 0;
        }
    }
#endif
    for (int qi = 0; qi < n_q; ++qi) {
        decode_query_paged_full_scalar(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                       &pq_arr[qi], p_start, p_end, total_tokens, tau_log2,
                                       &parts[qi], prof);
    }
    return 0;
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
    return lut_kv_attention_paged_range(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                        pq_arr, n_q, p_start, p_end, 0, tau_log2, parts, prof);
}

int lut_kv_attention_raw_tail(const float * restrict k_tail_raw,
                              const float * restrict v_tail_raw,
                              int tail_len,
                              const lut_kv_prepared_q_t * restrict pq_arr,
                              int n_q,
                              lut_kv_partial_t * restrict parts) {
    if (!pq_arr || !parts || n_q <= 0 || tail_len < 0 || tail_len > LUT_KV_DEFAULT_RESIDUAL_K) {
        return -1;
    }
    if (tail_len == 0) return 0;
    if (!k_tail_raw || !v_tail_raw) return -1;
#if LUT_KV_AVX512_BUILD
    if (lut_kv_has_avx512()) {
        attend_raw_tail_avx512_impl(k_tail_raw, v_tail_raw, tail_len, pq_arr, n_q, parts);
        return 0;
    }
#elif LUT_KV_NEON_BUILD
    if (lut_kv_has_neon_dotprod()) {
        neon_raw_tail(k_tail_raw, v_tail_raw, tail_len, pq_arr, n_q, parts);
        return 0;
    }
#endif
    for (int qi = 0; qi < n_q; ++qi) {
        const float *qp = pq_arr[qi].q_raw_scaled;
        const float q_mu = pq_arr[qi].q_mu_log2;
        float scores[LUT_KV_DEFAULT_RESIDUAL_K];
        float tail_max = -INFINITY;
        for (int t = 0; t < tail_len; ++t) {
            const float *kr = k_tail_raw + (size_t)t * LUT_KV_D_HEAD;
            float dot = 0.0f;
            for (int j = 0; j < LUT_KV_D_HEAD; ++j) dot += qp[j] * kr[j];
            float s = dot - q_mu;
            scores[t] = s;
            if (s > tail_max) tail_max = s;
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

void lut_kv_partial_finalize(const lut_kv_partial_t * restrict parts,
                             int n_parts,
                             float * restrict out,
                             float * restrict lse_out) {
    if (!parts || !out || n_parts <= 0) return;
    float global_max = -INFINITY;
    for (int s = 0; s < n_parts; ++s) {
        if (parts[s].denominator > 0.0f && parts[s].row_max > global_max) {
            global_max = parts[s].row_max;
        }
    }
    if (!(global_max > -INFINITY)) {
        memset(out, 0, LUT_KV_D_HEAD * sizeof(float));
        if (lse_out) *lse_out = -INFINITY;
        return;
    }

    float acc[LUT_KV_D_HEAD];
    memset(acc, 0, sizeof(acc));
    float total_denom = 0.0f;
    for (int s = 0; s < n_parts; ++s) {
        if (parts[s].denominator <= 0.0f || !(parts[s].row_max > -INFINITY)) continue;
        float w = (parts[s].row_max == global_max) ? 1.0f : exp2f(parts[s].row_max - global_max);
        total_denom += parts[s].denominator * w;
        for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
            acc[j] += parts[s].acc[j] * w;
        }
    }
    float inv_den = total_denom > 0.0f ? (1.0f / total_denom) : 0.0f;
    for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
        out[j] = acc[j] * inv_den;
    }
    if (lse_out) {
        *lse_out = (total_denom > 0.0f) ? ((global_max + log2f(total_denom)) * LN2_F) : -INFINITY;
    }
}
