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
#include <limits.h>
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
    (void)n_pages;
    (void)tau_log2;
    if (n_q <= 1 && lut_kv_has_i8mm()) {
        return LUT_KV_BACKEND_ARMV86_I8MM;
    }
    /* Note: All-integer `qk_i32 == 1` (`decode_i32_allint_cache` / `i32_paged_range_tiles`)
     * dispatches directly to the zero-FP `i32_sme2_pages_nq` super-tile via `i32_should_use_sme2`
     * for `n_q >= 7`. For the legacy FP16-scale / `prof != NULL` path (`qk_i32 == 0`), private
     * 4.5 GHz NEON shared-V unpack avoids `SM=0 <-> SM=1` transitions on FP32 accumulators. */
    if (lut_kv_has_neon_dotprod()) return LUT_KV_BACKEND_ARMV8_NEON;
    if (lut_kv_has_i8mm())         return LUT_KV_BACKEND_ARMV86_I8MM;
    if (lut_kv_has_sme2())         return LUT_KV_BACKEND_SME2;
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
                               const float * restrict inv_sigma_k,
                               const float sign[LUT_KV_D_HEAD],
                               float dst[LUT_KV_D_HEAD]) {
    if (inv_sigma_k) {
        if (mu_k) {
            for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
                dst[i] = (src[i] - mu_k[i]) * (inv_sigma_k[i] * sign[i]);
            }
        } else {
            for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
                dst[i] = src[i] * (inv_sigma_k[i] * sign[i]);
            }
        }
    } else if (mu_k) {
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
    const float *mu        = calib ? calib->mu_k : NULL;
    const float *inv_sigma = (calib && calib->has_sigma) ? calib->inv_sigma_k : NULL;
    for (int t = 0; t < n_rows; ++t) {
        transform_k_row128(k_src + (size_t)t * LUT_KV_D_HEAD,
                           mu,
                           inv_sigma,
                           sign,
                           dst + (size_t)t * LUT_KV_D_HEAD);
    }
}

void lut_kv_calib_init_identity(lut_kv_calib_t * restrict calib_out) {
    if (!calib_out) return;
    memset(calib_out->mu_k, 0, sizeof(calib_out->mu_k));
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
        calib_out->sigma_k[i]     = 1.0f;
        calib_out->inv_sigma_k[i] = 1.0f;
    }
    calib_out->has_sigma = 0;
}

int lut_kv_calib_from_mu_sigma(const float * restrict mu_k,
                               const float * restrict sigma_k,
                               lut_kv_calib_t * restrict calib_out) {
    if (!calib_out) return -1;
    if (mu_k) {
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            if (!isfinite(mu_k[i])) return -1;
        }
    }
    if (sigma_k) {
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            if (!isfinite(sigma_k[i]) || sigma_k[i] < 0.0f) return -1;
        }
    }
    if (mu_k) {
        if (calib_out->mu_k != mu_k) {
            memcpy(calib_out->mu_k, mu_k, sizeof(calib_out->mu_k));
        }
    } else {
        memset(calib_out->mu_k, 0, sizeof(calib_out->mu_k));
    }
    if (sigma_k) {
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            float s = (sigma_k[i] > LUT_KV_SIGMA_MIN) ? sigma_k[i] : LUT_KV_SIGMA_MIN;
            calib_out->sigma_k[i]     = s;
            calib_out->inv_sigma_k[i] = 1.0f / s;
        }
        calib_out->has_sigma = 1;
    } else {
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            calib_out->sigma_k[i]     = 1.0f;
            calib_out->inv_sigma_k[i] = 1.0f;
        }
        calib_out->has_sigma = 0;
    }
    return 0;
}

int lut_kv_calib_from_mu(const float * restrict mu_k,
                         lut_kv_calib_t * restrict calib_out) {
    return lut_kv_calib_from_mu_sigma(mu_k, NULL, calib_out);
}

#if LUT_KV_AVX512_BUILD
static void pack_v_page64_scalar(const float * restrict v_rows,
                                 int count,
                                 int mse_scale_search,
                                 lut_v_page64_t * restrict dst);
#include "lut_kv_avx512_pack.inc"
#elif LUT_KV_NEON_BUILD
LUT_KV_TARGET_NEON
static int calibrate_mu_sigma_k_neon(const float * restrict k_calib,
                                     int start_t,
                                     int n_k_tokens,
                                     float mu_k_out[LUT_KV_D_HEAD],
                                     float sigma_k_out[LUT_KV_D_HEAD]) {
    const int count = n_k_tokens - start_t;
    const uint32x4_t v_exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t bad_any = vdupq_n_u32(0u);
    double sum[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    double var_sum[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    memset(sum, 0, sizeof(sum));
    memset(var_sum, 0, sizeof(var_sum));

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

    for (int t = start_t; t < n_k_tokens; ++t) {
        const float *row = k_calib + (size_t)t * LUT_KV_D_HEAD;
        for (int j = 0; j < LUT_KV_D_HEAD; j += 8) {
            float32x4_t v0 = vld1q_f32(row + j);
            float32x4_t v1 = vld1q_f32(row + j + 4);
            float32x4_t m0 = vld1q_f32(mu_k_out + j);
            float32x4_t m1 = vld1q_f32(mu_k_out + j + 4);
            float64x2_t d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(v0)),  vcvt_f64_f32(vget_low_f32(m0)));
            float64x2_t d1 = vsubq_f64(vcvt_high_f64_f32(v0),           vcvt_high_f64_f32(m0));
            float64x2_t d2 = vsubq_f64(vcvt_f64_f32(vget_low_f32(v1)),  vcvt_f64_f32(vget_low_f32(m1)));
            float64x2_t d3 = vsubq_f64(vcvt_high_f64_f32(v1),           vcvt_high_f64_f32(m1));
            vst1q_f64(var_sum + j + 0, vfmaq_f64(vld1q_f64(var_sum + j + 0), d0, d0));
            vst1q_f64(var_sum + j + 2, vfmaq_f64(vld1q_f64(var_sum + j + 2), d1, d1));
            vst1q_f64(var_sum + j + 4, vfmaq_f64(vld1q_f64(var_sum + j + 4), d2, d2));
            vst1q_f64(var_sum + j + 6, vfmaq_f64(vld1q_f64(var_sum + j + 6), d3, d3));
        }
    }
    for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
        sigma_k_out[j] = (float)sqrt(var_sum[j] * inv_k);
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
    float sigma_k[LUT_KV_D_HEAD];

#if LUT_KV_AVX512_BUILD
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) {
        if (calibrate_mu_sigma_k_avx512(k_calib, start_t, n_k_tokens, mu_k, sigma_k) != 0) {
            return -1;
        }
        return lut_kv_calib_from_mu_sigma(mu_k, sigma_k, calib_out);
    }
#elif LUT_KV_NEON_BUILD
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_neon_dotprod()) {
        if (calibrate_mu_sigma_k_neon(k_calib, start_t, n_k_tokens, mu_k, sigma_k) != 0) {
            return -1;
        }
        return lut_kv_calib_from_mu_sigma(mu_k, sigma_k, calib_out);
    }
#endif

    double sum[LUT_KV_D_HEAD];
    double var_sum[LUT_KV_D_HEAD];
    for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
        sum[j] = 0.0;
        var_sum[j] = 0.0;
    }

    for (int t = start_t; t < n_k_tokens; ++t) {
        const float *row = k_calib + (size_t)t * LUT_KV_D_HEAD;
        for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
            float v = row[j];
            if (!isfinite(v)) return -1;
            sum[j] += (double)v;
        }
    }

    const double inv_k = 1.0 / (double)count;
    for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
        mu_k[j] = (float)(sum[j] * inv_k);
    }

    for (int t = start_t; t < n_k_tokens; ++t) {
        const float *row = k_calib + (size_t)t * LUT_KV_D_HEAD;
        for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
            double d = (double)row[j] - (double)mu_k[j];
            var_sum[j] += d * d;
        }
    }

    for (int j = 0; j < LUT_KV_D_HEAD; ++j) {
        sigma_k[j] = (float)sqrt(var_sum[j] * inv_k);
    }
    return lut_kv_calib_from_mu_sigma(mu_k, sigma_k, calib_out);
}

int lut_kv_cache_set_calib(lut_kv_cache_t * restrict cache,
                           const lut_kv_calib_t * restrict calib) {
    if (!cache) return -1;
    if (!calib) {
        memset(cache->mu_k, 0, sizeof(cache->mu_k));
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            cache->sigma_k[i]     = 1.0f;
            cache->inv_sigma_k[i] = 1.0f;
        }
        cache->has_calib = 0;
        cache->has_sigma = 0;
        return 0;
    }

    for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
        if (!isfinite(calib->mu_k[i])) return -1;
    }
    if (calib->has_sigma) {
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            if (!isfinite(calib->sigma_k[i]) || calib->sigma_k[i] < 0.0f) return -1;
        }
    }
    memcpy(cache->mu_k, calib->mu_k, sizeof(cache->mu_k));
    if (calib->has_sigma) {
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            float s = (calib->sigma_k[i] > LUT_KV_SIGMA_MIN) ? calib->sigma_k[i] : LUT_KV_SIGMA_MIN;
            cache->sigma_k[i]     = s;
            cache->inv_sigma_k[i] = 1.0f / s;
        }
        cache->has_sigma = 1;
    } else {
        for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
            cache->sigma_k[i]     = 1.0f;
            cache->inv_sigma_k[i] = 1.0f;
        }
        cache->has_sigma = 0;
    }
    cache->has_calib = 1;
    return 0;
}

/* ========================================================================== *
 * 2. Hybrid KV Cache Allocation & Quantized Page Builders                    *
 * ========================================================================== */

int lut_kv_cache_init_kbits(lut_kv_cache_t * restrict cache,
                            int max_tokens,
                            int sink_tokens,
                            int residual_k,
                            int k_bits) {
    if (!cache || max_tokens <= 0 || residual_k < 0 ||
        sink_tokens < 0 || sink_tokens > LUT_KV_MAX_SINK ||
        (k_bits != LUT_KV_K_BITS_NF1 && k_bits != LUT_KV_K_BITS_NF2)) {
        return -1;
    }
    init_static_tables();
    memset(cache, 0, sizeof(*cache));

    int max_pages = (max_tokens + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    int max_tail  = residual_k + LUT_KV_PAGE_TOKENS;

    if (k_bits == LUT_KV_K_BITS_NF1) {
        cache->k_nf1_pages = (lut_k_nf1_page64_t *)alloc_aligned64_zero(
            (size_t)max_pages * sizeof(lut_k_nf1_page64_t));
    } else {
        cache->k_pages = (lut_k_page64_t *)alloc_aligned64_zero(
            (size_t)max_pages * sizeof(lut_k_page64_t));
    }
    cache->v_pages = (lut_v_page64_t *)alloc_aligned64_zero((size_t)max_pages * sizeof(lut_v_page64_t));
    cache->k_tail  = (float *)alloc_aligned64_zero((size_t)max_tail * LUT_KV_D_HEAD * sizeof(float));
    if (sink_tokens > 0) {
        cache->k_sink = (float *)alloc_aligned64_zero((size_t)sink_tokens * LUT_KV_D_HEAD * sizeof(float));
    }
    const int k_alloc_ok = (k_bits == LUT_KV_K_BITS_NF1) ? (cache->k_nf1_pages != NULL)
                                                         : (cache->k_pages != NULL);
    if (!k_alloc_ok || !cache->v_pages || !cache->k_tail || (sink_tokens > 0 && !cache->k_sink)) {
        lut_kv_cache_free(cache);
        return -1;
    }
    memset(cache->mu_k, 0, sizeof(cache->mu_k));
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
        cache->sigma_k[i]     = 1.0f;
        cache->inv_sigma_k[i] = 1.0f;
    }
    cache->k_bits      = k_bits;
    cache->has_calib   = 0;
    cache->has_sigma   = 0;
    cache->sink_tokens = sink_tokens;
    cache->max_tokens  = max_tokens;
    cache->residual_k  = residual_k;
    return 0;
}

int lut_kv_cache_init(lut_kv_cache_t * restrict cache,
                      int max_tokens,
                      int sink_tokens,
                      int residual_k) {
    return lut_kv_cache_init_kbits(cache, max_tokens, sink_tokens, residual_k, LUT_KV_DEFAULT_K_BITS);
}

void lut_kv_cache_free(lut_kv_cache_t * restrict cache) {
    if (!cache) return;
    free(cache->k_pages);
    free(cache->k_nf1_pages);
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
    size_t k_tok_bytes   = (cache->k_bits == LUT_KV_K_BITS_NF1) ? 24u : 40u;
    return qk_tokens * k_tok_bytes + fp16_k_tokens * 256u + qv_tokens * 68u;
}

double lut_kv_cache_bpw(const lut_kv_cache_t * restrict cache) {
    if (!cache || cache->l_kv <= 0) return 0.0;
    /* Pure steady-state quantized format bitwidth (strictly excluding head `S` & tail `R`):
     *   - NF2-IP (`k_bits == 2`): K = 2560B / 64 tok = 2.50 bpw, V = 4.25 bpw, KV = 3.375 bpw.
     *   - NF1-IP (`k_bits == 1`): K = 1536B / 64 tok = 1.50 bpw, V = 4.25 bpw, KV = 2.875 bpw.
     */
    size_t k_page_bytes = (cache->k_bits == LUT_KV_K_BITS_NF1)
                              ? sizeof(lut_k_nf1_page64_t)
                              : sizeof(lut_k_page64_t);
    const double page_bits = 8.0 * (double)(k_page_bytes + sizeof(lut_v_page64_t));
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
        float thr = LUT_KV_NF2_TAU_POS * sigma;
        float lv[32];
        for (int sg = 0; sg < 8; ++sg) {
            uint8_t pk = 0u;
            for (int j = 0; j < 4; ++j) {
                float yj = grp[4 * sg + j];
                uint8_t idx = (uint8_t)((yj > -thr) + (yj > 0.0f) + (yj > thr));
                lv[4 * sg + j] = k_nf2_levels[idx];
                pk |= (uint8_t)(idx << (2 * j));
            }
            dst->codes[b][sg][byte_slot] = pk;
        }
        float d4[4];
        for (int c = 0; c < 4; ++c) {
            float d04 = fmaf(grp[c +  0], lv[c +  0], grp[c + 16] * lv[c + 16]);
            float d15 = fmaf(grp[c +  4], lv[c +  4], grp[c + 20] * lv[c + 20]);
            float d26 = fmaf(grp[c +  8], lv[c +  8], grp[c + 24] * lv[c + 24]);
            float d37 = fmaf(grp[c + 12], lv[c + 12], grp[c + 28] * lv[c + 28]);
            d4[c] = (d04 + d26) + (d15 + d37);
        }
        float proj = (d4[0] + d4[2]) + (d4[1] + d4[3]);
        float ip_scale = (proj > 0.0f) ? (sq_sum / proj) : 0.0f;
        dst->half_scales[b][t] = fp32_to_fp16_bits(ip_scale);
    }
}

static void pack_nf1_k_token_scalar(const float y[LUT_KV_D_HEAD],
                                    int t,
                                    lut_k_nf1_page64_t * restrict dst) {
    const int byte_slot = k_tok_byte_slot(t);
    for (int b = 0; b < 4; ++b) {
        const float *grp = y + 32 * b;
        float v4[4], a4[4];
        for (int c = 0; c < 4; ++c) {
            float p04 = fmaf(grp[c +  0], grp[c +  0], grp[c + 16] * grp[c + 16]);
            float p15 = fmaf(grp[c +  4], grp[c +  4], grp[c + 20] * grp[c + 20]);
            float p26 = fmaf(grp[c +  8], grp[c +  8], grp[c + 24] * grp[c + 24]);
            float p37 = fmaf(grp[c + 12], grp[c + 12], grp[c + 28] * grp[c + 28]);
            v4[c] = (p04 + p26) + (p15 + p37);

            float a04 = fabsf(grp[c +  0]) + fabsf(grp[c + 16]);
            float a15 = fabsf(grp[c +  4]) + fabsf(grp[c + 20]);
            float a26 = fabsf(grp[c +  8]) + fabsf(grp[c + 24]);
            float a37 = fabsf(grp[c + 12]) + fabsf(grp[c + 28]);
            a4[c] = (a04 + a26) + (a15 + a37);
        }
        float sq_sum = (v4[0] + v4[2]) + (v4[1] + v4[3]);
        float l1_sum = (a4[0] + a4[2]) + (a4[1] + a4[3]);
        if (!(sq_sum > 0.0f) || !(l1_sum > 0.0f)) {
            dst->half_scales[b][t] = 0u;
            for (int sg = 0; sg < 4; ++sg) {
                dst->codes[b][sg][byte_slot] = 0u;
            }
            continue;
        }
        dst->half_scales[b][t] = fp32_to_fp16_bits(sq_sum / l1_sum);
        for (int sg = 0; sg < 4; ++sg) {
            uint8_t pk = 0u;
            for (int j = 0; j < 8; ++j) {
                uint8_t bit = (uint8_t)(grp[8 * sg + j] > 0.0f);
                pk |= (uint8_t)(bit << j);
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
                                       const float * restrict inv_sigma_k,
                                       lut_k_page64_t * restrict dst) {
    if (zero_dst) memset(dst, 0, sizeof(*dst));
    if (count <= 0) return;
    float sign[LUT_KV_D_HEAD];
    lut_kv_hadamard_sign128(sign);

    for (int idx = 0; idx < count; ++idx) {
        const int t = start_tok + idx;
        const float *row = k_rows + (size_t)idx * LUT_KV_D_HEAD;
        float y[LUT_KV_D_HEAD];
        transform_k_row128(row, mu_k, inv_sigma_k, sign, y);
        pack_nf2_k_token_scalar(y, t, dst);
    }
}

static void pack_k_nf1_page64_slots_scalar(const float * restrict k_rows,
                                           int start_tok,
                                           int count,
                                           int zero_dst,
                                           const float * restrict mu_k,
                                           const float * restrict inv_sigma_k,
                                           lut_k_nf1_page64_t * restrict dst) {
    if (zero_dst) memset(dst, 0, sizeof(*dst));
    if (count <= 0) return;
    float sign[LUT_KV_D_HEAD];
    lut_kv_hadamard_sign128(sign);

    for (int idx = 0; idx < count; ++idx) {
        const int t = start_tok + idx;
        const float *row = k_rows + (size_t)idx * LUT_KV_D_HEAD;
        float y[LUT_KV_D_HEAD];
        transform_k_row128(row, mu_k, inv_sigma_k, sign, y);
        pack_nf1_k_token_scalar(y, t, dst);
    }
}


#if LUT_KV_NEON_BUILD
#include "lut_kv_neon_pack.inc"
#endif

static void pack_k_page64_slots(const float * restrict k_rows,
                                int start_tok,
                                int count,
                                int zero_dst,
                                const float * restrict mu_k,
                                const float * restrict inv_sigma_k,
                                lut_k_page64_t * restrict dst) {
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR) {
#if LUT_KV_AVX512_BUILD
        if (lut_kv_has_avx512()) {
            pack_k_page64_slots_lutattn_avx512(k_rows, start_tok, count, zero_dst, mu_k, inv_sigma_k, dst);
            return;
        }
#elif LUT_KV_NEON_BUILD
        if (lut_kv_has_neon_dotprod()) {
            pack_k_page64_slots_lutattn_neon(k_rows, start_tok, count, zero_dst, mu_k, inv_sigma_k, dst);
            return;
        }
#endif
    }
    pack_k_page64_slots_scalar(k_rows, start_tok, count, zero_dst, mu_k, inv_sigma_k, dst);
}

static void pack_k_page64(const float * restrict k_rows,
                          int count,
                          int skip_prefix,
                          const float * restrict mu_k,
                          const float * restrict inv_sigma_k,
                          lut_k_page64_t * restrict dst) {
    pack_k_page64_slots(k_rows + (size_t)skip_prefix * LUT_KV_D_HEAD,
                        skip_prefix,
                        count - skip_prefix,
                        1,
                        mu_k,
                        inv_sigma_k,
                        dst);
}

static void pack_k_nf1_page64_slots(const float * restrict k_rows,
                                    int start_tok,
                                    int count,
                                    int zero_dst,
                                    const float * restrict mu_k,
                                    const float * restrict inv_sigma_k,
                                    lut_k_nf1_page64_t * restrict dst) {
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR) {
#if LUT_KV_AVX512_BUILD
        if (lut_kv_has_avx512()) {
            pack_k_nf1_page64_slots_lutattn_avx512(k_rows, start_tok, count, zero_dst, mu_k, inv_sigma_k, dst);
            return;
        }
#elif LUT_KV_NEON_BUILD
        if (lut_kv_has_neon_dotprod()) {
            pack_k_nf1_page64_slots_lutattn_neon(k_rows, start_tok, count, zero_dst, mu_k, inv_sigma_k, dst);
            return;
        }
#endif
    }
    pack_k_nf1_page64_slots_scalar(k_rows, start_tok, count, zero_dst, mu_k, inv_sigma_k, dst);
}

static void pack_k_nf1_page64(const float * restrict k_rows,
                              int count,
                              int skip_prefix,
                              const float * restrict mu_k,
                              const float * restrict inv_sigma_k,
                              lut_k_nf1_page64_t * restrict dst) {
    pack_k_nf1_page64_slots(k_rows + (size_t)skip_prefix * LUT_KV_D_HEAD,
                            skip_prefix,
                            count - skip_prefix,
                            1,
                            mu_k,
                            inv_sigma_k,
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

    const float *mu_ptr        = cache->has_calib ? cache->mu_k : NULL;
    const float *inv_sigma_ptr = (cache->has_calib && cache->has_sigma) ? cache->inv_sigma_k : NULL;
    if (cache->k_bits == LUT_KV_K_BITS_NF1) {
        for (int p = 0; p < k_quant_pages; ++p) {
            int base = p * LUT_KV_PAGE_TOKENS;
            int cnt  = (qk_tokens - base < LUT_KV_PAGE_TOKENS) ? (qk_tokens - base) : LUT_KV_PAGE_TOKENS;
            int skip_prefix = (p == 0) ? k_sink_len : 0;
            const float *k_src = k_in + (size_t)base * LUT_KV_D_HEAD;
            pack_k_nf1_page64(k_src, cnt, skip_prefix, mu_ptr, inv_sigma_ptr, &cache->k_nf1_pages[p]);
        }
    } else {
        for (int p = 0; p < k_quant_pages; ++p) {
            int base = p * LUT_KV_PAGE_TOKENS;
            int cnt  = (qk_tokens - base < LUT_KV_PAGE_TOKENS) ? (qk_tokens - base) : LUT_KV_PAGE_TOKENS;
            int skip_prefix = (p == 0) ? k_sink_len : 0;
            const float *k_src = k_in + (size_t)base * LUT_KV_D_HEAD;
            pack_k_page64(k_src, cnt, skip_prefix, mu_ptr, inv_sigma_ptr, &cache->k_pages[p]);
        }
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
    cache->qk_i32           = 0;
    cache->k_frac           = 0;
    cache->v_sme2_layout    = 0;
    return 0;
}

int lut_kv_cache_repack_qk_i32(lut_kv_cache_t *cache) {
    if (!cache || cache->k_bits != LUT_KV_K_BITS_NF2 || !cache->k_pages ||
        cache->qk_i32 || cache->num_full_k_pages <= 0) return -1;

    /* Nonnegative binary16 bit patterns have the same order as their values.
     * Check the entire head before mutating any page. No per-token exponents. */
    uint16_t peak = 0;
    for (int p = 0; p < cache->num_full_k_pages; ++p) {
        const lut_k_page64_t *page = &cache->k_pages[p];
        for (int b = 0; b < 4; ++b)
            for (int t = 0; t < 64; ++t)
                if (page->half_scales[b][t] > peak) peak = page->half_scales[b][t];
    }
    if (peak >= 0x7c00u) return -1;
    int e = 0;
    frexpf(fp16_bits_to_fp32(peak), &e);
    const float gain = ldexpf(1.0f, 15 - e);
    for (int p = 0; p < cache->num_full_k_pages; ++p) {
        lut_k_page64_t *page = &cache->k_pages[p];
        for (int b = 0; b < 4; ++b) {
            for (int t = 0; t < 64; ++t) {
                float h = fp16_bits_to_fp32(page->half_scales[b][t]);
                page->fixed_scales[b][t] = (int16_t)nearbyintf(h * gain);
            }
        }
    }
    cache->k_frac        = 15 - e;
    cache->qk_i32        = 1;
    cache->v_sme2_layout = 0;
#if LUT_KV_SME2_BUILD
    if (lut_kv_has_sme2() && cache->v_pages && cache->l_kv > 0) {
        int total_v_pages = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
        for (int p = 0; p < total_v_pages; ++p) {
            lut_kv_repack_v_page64_to_sme2(&cache->v_pages[p]);
        }
        cache->v_sme2_layout = 1;
    }
#endif
    return 0;
}

/* ========================================================================== *
 * 3. Shared Query T-MAC LUT Preparation (Signed FWHT + Raw Tail Shift)       *
 * ========================================================================== */

typedef lut_kv_prepared_q_t prepared_q_t;

static void prepare_query_lut_raw_scalar(const float * restrict mu_k,
                                         const float * restrict sigma_k,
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
        q_rot[i] = sigma_k ? (q_row[i] * (sigma_k[i] * sign[i])) : (q_row[i] * sign[i]);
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

static void prepare_query_lut_nf1_raw_scalar(const float * restrict mu_k,
                                             const float * restrict sigma_k,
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
        q_rot[i] = sigma_k ? (q_row[i] * (sigma_k[i] * sign[i])) : (q_row[i] * sign[i]);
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
        float m_peak = 0.0f;
        for (int p = 0; p < 8; ++p) {
            float s = (fabsf(qb[4 * p + 0]) + fabsf(qb[4 * p + 1])) +
                      (fabsf(qb[4 * p + 2]) + fabsf(qb[4 * p + 3]));
            if (s > m_peak) m_peak = s;
        }
        if (m_peak == 0.0f) {
            pq->lut_scale_idx28[b] = 0.0f;
            memset(pq->lut_u8[b], 63, sizeof(pq->lut_u8[b]));
        } else {
            float delta_q = m_peak / 63.0f;
            float inv_delta = 63.0f / m_peak;
            pq->lut_scale_idx28[b] = delta_q * score_idx28_scale;
            for (int p = 0; p < 8; ++p) {
                float q0 = qb[4 * p + 0], q1 = qb[4 * p + 1];
                float q2 = qb[4 * p + 2], q3 = qb[4 * p + 3];
                float a[4], b_arr[4];
                a[0]     = (-q0) + (-q1);
                a[1]     = q0 + (-q1);
                a[2]     = (-q0) + q1;
                a[3]     = q0 + q1;
                b_arr[0] = (-q2) + (-q3);
                b_arr[1] = q2 + (-q3);
                b_arr[2] = (-q2) + q3;
                b_arr[3] = q2 + q3;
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
            memset(pq->lut_u8[b][8], 63, 8 * 16);
        }
    }
}

#if LUT_KV_NEON_BUILD
LUT_KV_TARGET_NEON
static void prepare_query_lut_nf1_raw_neon(const float * restrict mu_k,
                                           const float * restrict sigma_k,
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
        float32x4_t vs = vld1q_f32(sign + i);
        if (sigma_k) vs = vmulq_f32(vs, vld1q_f32(sigma_k + i));
        vst1q_f32(q_rot + i, vmulq_f32(vq, vs));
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

    static const uint32_t k_s0_bits[4] = { 0x80000000u, 0u, 0x80000000u, 0u };
    static const uint32_t k_s1_bits[4] = { 0x80000000u, 0x80000000u, 0u, 0u };
    const uint32x4_t vs0     = vld1q_u32(k_s0_bits);
    const uint32x4_t vs1     = vld1q_u32(k_s1_bits);
    const int16x8_t  vmin_63 = vdupq_n_s16(-63);
    const int16x8_t  vmax_63 = vdupq_n_s16(63);
    const uint8x16_t v63_u8  = vdupq_n_u8(63);

    for (int b = 0; b < 4; ++b) {
        const float *qb = q_rot + b * 32;
        float32x4x4_t qd0 = vld4q_f32(qb +  0);
        float32x4x4_t qd1 = vld4q_f32(qb + 16);
        float32x4_t s0 = vaddq_f32(vaddq_f32(vabsq_f32(qd0.val[0]), vabsq_f32(qd0.val[1])),
                                   vaddq_f32(vabsq_f32(qd0.val[2]), vabsq_f32(qd0.val[3])));
        float32x4_t s1 = vaddq_f32(vaddq_f32(vabsq_f32(qd1.val[0]), vabsq_f32(qd1.val[1])),
                                   vaddq_f32(vabsq_f32(qd1.val[2]), vabsq_f32(qd1.val[3])));
        float m_peak = vmaxvq_f32(vmaxq_f32(s0, s1));

        if (m_peak == 0.0f) {
            pq->lut_scale_idx28[b] = 0.0f;
            for (int p = 0; p < 16; ++p) {
                vst1q_u8(pq->lut_u8[b][p], v63_u8);
            }
        } else {
            float delta_q = m_peak / 63.0f;
            float inv_delta = 63.0f / m_peak;
            pq->lut_scale_idx28[b] = delta_q * score_idx28_scale;
            for (int p = 0; p < 8; ++p) {
                float32x4_t q0v = vreinterpretq_f32_u32(
                    veorq_u32(vreinterpretq_u32_f32(vdupq_n_f32(qb[4 * p + 0])), vs0));
                float32x4_t q1v = vreinterpretq_f32_u32(
                    veorq_u32(vreinterpretq_u32_f32(vdupq_n_f32(qb[4 * p + 1])), vs1));
                float32x4_t q2v = vreinterpretq_f32_u32(
                    veorq_u32(vreinterpretq_u32_f32(vdupq_n_f32(qb[4 * p + 2])), vs0));
                float32x4_t q3v = vreinterpretq_f32_u32(
                    veorq_u32(vreinterpretq_u32_f32(vdupq_n_f32(qb[4 * p + 3])), vs1));
                float32x4_t va = vaddq_f32(q0v, q1v);
                float32x4_t vb = vaddq_f32(q2v, q3v);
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
            for (int p = 8; p < 16; ++p) {
                vst1q_u8(pq->lut_u8[b][p], v63_u8);
            }
        }
    }
}
#endif

#if LUT_KV_NEON_BUILD
LUT_KV_TARGET_NEON
static void prepare_query_lut_raw_neon(const float * restrict mu_k,
                                       const float * restrict sigma_k,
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
        float32x4_t vs = vld1q_f32(sign + i);
        if (sigma_k) vs = vmulq_f32(vs, vld1q_f32(sigma_k + i));
        vst1q_f32(q_rot + i, vmulq_f32(vq, vs));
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
                                  const float * restrict sigma_k,
                                  int has_calib,
                                  const float * restrict q_row,
                                  float scale,
                                  prepared_q_t * restrict pq) {
    pq->qk_i32_shift  = 0;
    pq->qk_k_frac     = 0;
    pq->v_sme2_layout = 0;
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR) {
#if LUT_KV_AVX512_BUILD
        if (lut_kv_has_avx512()) {
            prepare_query_lut_raw_avx512(mu_k, sigma_k, has_calib, q_row, scale, pq);
            return;
        }
#elif LUT_KV_NEON_BUILD
        if (lut_kv_has_neon_dotprod()) {
            prepare_query_lut_raw_neon(mu_k, sigma_k, has_calib, q_row, scale, pq);
            return;
        }
#endif
    }
    prepare_query_lut_raw_scalar(mu_k, sigma_k, has_calib, q_row, scale, pq);
}

static void prepare_query_lut_nf1_raw(const float * restrict mu_k,
                                      const float * restrict sigma_k,
                                      int has_calib,
                                      const float * restrict q_row,
                                      float scale,
                                      prepared_q_t * restrict pq) {
    pq->qk_i32_shift  = 0;
    pq->qk_k_frac     = 0;
    pq->v_sme2_layout = 0;
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR) {
#if LUT_KV_AVX512_BUILD
        if (lut_kv_has_avx512()) {
            prepare_query_lut_nf1_raw_avx512(mu_k, sigma_k, has_calib, q_row, scale, pq);
            return;
        }
#elif LUT_KV_NEON_BUILD
        if (lut_kv_has_neon_dotprod()) {
            prepare_query_lut_nf1_raw_neon(mu_k, sigma_k, has_calib, q_row, scale, pq);
            return;
        }
#endif
    }
    prepare_query_lut_nf1_raw_scalar(mu_k, sigma_k, has_calib, q_row, scale, pq);
}

/* H = round(h * 2^k_frac), W = round(lut_scale_idx28 * 2^(15+F-k_frac)).
 * Thus mulhrs(H,W) has F fractional bits, common to all groups and tokens
 * of this query. Bound the shift to keep the rounding bias in int32. */
static int prepare_i32_scales(int k_frac, prepared_q_t *pq) {
    float peak = 0.0f;
    for (int b = 0; b < 4; ++b) {
        const float x = fabsf(pq->lut_scale_idx28[b]);
        if (!isfinite(x)) return -1;
        if (x > peak) peak = x;
    }
    int e = 0;
    frexpf(peak, &e);
    int f = (peak == 0.0f || k_frac - e > 24) ? 24 : k_frac - e;
    if (f < 1) return -1;
    float gain = ldexpf(1.0f, f + 15 - k_frac);
    if (nearbyintf(peak * gain) > 32767.0f) {
        if (--f < 1) return -1;
        gain *= 0.5f;
    }
    for (int b = 0; b < 4; ++b)
        pq->qk_i32_w[b] = (int16_t)nearbyintf(pq->lut_scale_idx28[b] * gain);
    pq->qk_i32_shift = f;
    pq->qk_k_frac    = (int16_t)k_frac;
    return 0;
}

static int prepare_query_lut(const lut_kv_cache_t * restrict cache,
                             const float * restrict q_row,
                             float scale,
                             prepared_q_t * restrict pq) {
    const float *mu_ptr    = cache->has_calib ? cache->mu_k : NULL;
    const float *sigma_ptr = (cache->has_calib && cache->has_sigma) ? cache->sigma_k : NULL;
    if (cache->k_bits == LUT_KV_K_BITS_NF1) {
        prepare_query_lut_nf1_raw(mu_ptr, sigma_ptr, cache->has_calib, q_row, scale, pq);
    } else {
        prepare_query_lut_raw(mu_ptr, sigma_ptr, cache->has_calib, q_row, scale, pq);
        if (cache->qk_i32) {
            int rc = prepare_i32_scales(cache->k_frac, pq);
            if (rc == 0) pq->v_sme2_layout = (uint8_t)(cache->v_sme2_layout != 0);
            return rc;
        }
    }
    return 0;
}

int lut_kv_prepare_q_from_cache(const lut_kv_cache_t * restrict cache,
                               const float * restrict q_row, float scale,
                               prepared_q_t * restrict pq) {
    if (!cache || !q_row || !pq) return -1;
    return prepare_query_lut(cache, q_row, scale, pq);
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
    int eff_l = (l_kv < LUT_KV_BLASST_MAX_EFF_LEN) ? l_kv : LUT_KV_BLASST_MAX_EFF_LEN;
    double lambda = (double)threshold_scale_factor / (double)eff_l;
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
                                             int v_sme2_layout,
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
                    if (!v_sme2_layout) {
                        for (int k4 = 0; k4 < 4; ++k4) {
                            uint8_t byte = qvec[4 * c + k4];
                            int8_t tv_lo = k_lut_s8_twice[byte & 0x0Fu];
                            int8_t tv_hi = k_lut_s8_twice[(byte >> 4) & 0x0Fu];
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
                acc_out[dp * 16 + c] = fmaf((float)acc_i32, blk_scale, acc_out[dp * 16 + c]);
            }
        }
    }
}

static void score_k_page_nf2_scalar(const prepared_q_t * restrict pq,
                                    const lut_k_page64_t * restrict kp,
                                    int page_cnt,
                                    int16_t scores[64]) {
    float f_scores[64];
    int32_t i_scores[64];
    const int f = pq->qk_i32_shift;
    if (f) memset(i_scores, 0, sizeof(i_scores));
    else memset(f_scores, 0, sizeof(f_scores));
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
            if (f) {
                /* Signed rounding multiply-high, matching SQRDMULH / VPMULHRSW.
                 * abs(sum_i z_i*M_i) <= 4*1008*32767 < 2^27. */
                int32_t m = (kp->fixed_scales[b][t] * pq->qk_i32_w[b] + 16384) >> 15;
                i_scores[t] += (sum_u - 1008) * m;
            } else {
                float hs = fp16_bits_to_fp32(kp->half_scales[b][t]);
                f_scores[t] = accumulate_k_score(f_scores[t], sum_u - 1008, hs * ls);
            }
        }
    }
    for (int t = 0; t < page_cnt; ++t) {
        if (f) {
            const int32_t a = i_scores[t];
            const int32_t bias = (1 << (f - 1)) - 1 + ((a >> f) & 1);
            scores[t] = sat_active_idx28_i16((a + bias) >> f);
        } else {
            scores[t] = float_idx28_to_i16_sat(f_scores[t]);
        }
    }
}

static void score_k_page_nf1_scalar(const prepared_q_t * restrict pq,
                                    const lut_k_nf1_page64_t * restrict kp,
                                    int page_cnt,
                                    int16_t scores[64]) {
    float f_scores[64];
    for (int t = 0; t < page_cnt; ++t) f_scores[t] = 0.0f;
    for (int b = 0; b < 4; ++b) {
        float ls = pq->lut_scale_idx28[b];
        for (int t = 0; t < page_cnt; ++t) {
            int slot = k_tok_byte_slot(t);
            int sum_u = 0;
            for (int sg = 0; sg < 4; ++sg) {
                uint8_t pk = kp->codes[b][sg][slot];
                uint8_t u0 = pq->lut_u8[b][2 * sg][pk & 0x0Fu];
                uint8_t u1 = pq->lut_u8[b][2 * sg + 1][(pk >> 4) & 0x0Fu];
                sum_u += (int)u0 + (int)u1;
            }
            float hs = fp16_bits_to_fp32(kp->half_scales[b][t]);
            f_scores[t] = accumulate_k_score(f_scores[t], sum_u - 504, hs * ls);
        }
    }
    for (int t = 0; t < page_cnt; ++t) {
        scores[t] = float_idx28_to_i16_sat(f_scores[t]);
    }
}

int lut_kv_qk_decode_scalar(const lut_kv_cache_t * restrict cache,
                            const float * restrict q_in,
                            int n_q,
                            float scale,
                            int16_t * restrict scores_idx28_out) {
    if (!cache || !q_in || !scores_idx28_out || n_q <= 0 || cache->l_kv <= 0) return -1;
    init_static_tables();

    const int total_pages  = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    const int full_k_pages = cache->num_full_k_pages;
    const size_t q_stride  = (size_t)total_pages * (size_t)LUT_KV_PAGE_TOKENS;

    for (int qi = 0; qi < n_q; ++qi) {
        prepared_q_t pq;
        if (prepare_query_lut(cache, q_in + (size_t)qi * LUT_KV_D_HEAD, scale, &pq)) return -1;
        int16_t *q_scores = scores_idx28_out + (size_t)qi * q_stride;

        for (int p = 0; p < total_pages; ++p) {
            int base_tok = p * LUT_KV_PAGE_TOKENS;
            int page_cnt = (cache->l_kv - base_tok < LUT_KV_PAGE_TOKENS)
                               ? (cache->l_kv - base_tok)
                               : LUT_KV_PAGE_TOKENS;
            int16_t *scores = q_scores + (size_t)p * LUT_KV_PAGE_TOKENS;

            if (p < full_k_pages) {
                if (cache->k_bits == LUT_KV_K_BITS_NF1) {
                    score_k_page_nf1_scalar(&pq, &cache->k_nf1_pages[p], page_cnt, scores);
                } else {
                    score_k_page_nf2_scalar(&pq, &cache->k_pages[p], page_cnt, scores);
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
        }
    }
    return 0;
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
        if (prepare_query_lut(cache, q_in + (size_t)qi * LUT_KV_D_HEAD, scale, &pq)) return -1;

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
                if (cache->k_bits == LUT_KV_K_BITS_NF1) {
                    score_k_page_nf1_scalar(&pq, &cache->k_nf1_pages[p], page_cnt, scores);
                } else {
                    score_k_page_nf2_scalar(&pq, &cache->k_pages[p], page_cnt, scores);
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
                                                 vp, sub, cache->v_sme2_layout != 0, &denominator, acc_out);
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
#include "lut_kv_avx512_decode.inc"
#elif LUT_KV_NEON_BUILD
#include "lut_kv_neon_decode.inc"
#if LUT_KV_I8MM_BUILD
#include "lut_kv_i8mm_decode.inc"
#endif
#if LUT_KV_SME2_BUILD
#include "lut_kv_sme2_decode.inc"
#endif
#endif

#include "lut_kv_i32_decode.inc"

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
    if (cache->qk_i32 && blasst_threshold_scale_factor == 0.0f && prof == NULL &&
        cache->k_bits == LUT_KV_K_BITS_NF2 &&
        cache->k_sink_len == 0 && cache->k_tail_len == 0) {
        if (decode_i32_allint_cache(cache, q_in, n_q, scale, out) == 0) {
            return 0;
        }
    }
#if LUT_KV_AVX512_BUILD
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) {
        return lut_kv_attention_decode_avx512_impl(
            cache, q_in, n_q, scale, tau_log2, out, prof);
    }
#elif LUT_KV_NEON_BUILD
    int active = resolve_active_backend_for_call(n_q, 1 + (cache->l_kv - 1) / 64, tau_log2);
    if (cache->qk_i32 && active != LUT_KV_BACKEND_SCALAR) {
        if (cache->v_sme2_layout) {
            if (prof == NULL && cache->k_sink_len == 0 && cache->k_tail_len == 0) {
                prepared_q_t *pq_tmp = (prepared_q_t *)malloc((size_t)n_q * sizeof(prepared_q_t));
                lut_kv_partial_t *pt_tmp = (lut_kv_partial_t *)malloc((size_t)n_q * sizeof(lut_kv_partial_t));
                if (!pq_tmp || !pt_tmp) {
                    free(pq_tmp); free(pt_tmp);
                    return -1;
                }
                int n_pages = (cache->l_kv + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
                for (int q = 0; q < n_q; ++q) {
                    if (prepare_query_lut(cache, q_in + (size_t)q * LUT_KV_D_HEAD, scale, &pq_tmp[q])) {
                        free(pq_tmp); free(pt_tmp);
                        return -1;
                    }
                    lut_kv_partial_init(&pt_tmp[q]);
                }
                int rc = lut_kv_attention_paged_range(cache->k_pages, cache->v_pages, NULL, NULL, 0,
                                                      pq_tmp, n_q, 0, n_pages, cache->l_kv, tau_log2, pt_tmp, NULL);
                if (rc == 0) {
                    for (int q = 0; q < n_q; ++q) {
                        lut_kv_partial_finalize(&pt_tmp[q], 1, out + (size_t)q * LUT_KV_D_HEAD, NULL);
                    }
                }
                free(pq_tmp); free(pt_tmp);
                return rc;
            }
            active = LUT_KV_BACKEND_SCALAR;
        } else {
            active = LUT_KV_BACKEND_ARMV8_NEON;
        }
    }
    switch (active) {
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

int lut_kv_qk_decode(const lut_kv_cache_t * restrict cache,
                     const float * restrict q_in,
                     int n_q,
                     float scale,
                     int16_t * restrict scores_idx28_out) {
    if (!cache || !q_in || !scores_idx28_out || n_q <= 0 || cache->l_kv <= 0) return -1;
    init_static_tables();
#if LUT_KV_AVX512_BUILD
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) {
        return lut_kv_qk_decode_avx512_impl(cache, q_in, n_q, scale, scores_idx28_out);
    }
#elif LUT_KV_NEON_BUILD
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_neon_dotprod()) {
        return qk_decode_neon(cache, q_in, n_q, scale, scores_idx28_out);
    }
#endif
    return lut_kv_qk_decode_scalar(cache, q_in, n_q, scale, scores_idx28_out);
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
    const float *mu_ptr        = calib ? calib->mu_k : NULL;
    const float *inv_sigma_ptr = (calib && calib->has_sigma) ? calib->inv_sigma_k : NULL;
    pack_k_page64(k_rows, count, skip_prefix, mu_ptr, inv_sigma_ptr, dst);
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
    const float *mu_ptr        = calib ? calib->mu_k : NULL;
    const float *inv_sigma_ptr = (calib && calib->has_sigma) ? calib->inv_sigma_k : NULL;
    pack_k_page64_slots(k_rows, start_tok, count, start_tok == 0, mu_ptr, inv_sigma_ptr, dst);
    return 0;
}

int lut_kv_pack_k_nf1_page64(const float * restrict k_rows,
                             int count,
                             int skip_prefix,
                             const lut_kv_calib_t * restrict calib,
                             lut_k_nf1_page64_t * restrict dst) {
    if (!k_rows || !dst || count <= 0 || count > LUT_KV_PAGE_TOKENS ||
        skip_prefix < 0 || skip_prefix > count) {
        return -1;
    }
    init_static_tables();
    const float *mu_ptr        = calib ? calib->mu_k : NULL;
    const float *inv_sigma_ptr = (calib && calib->has_sigma) ? calib->inv_sigma_k : NULL;
    pack_k_nf1_page64(k_rows, count, skip_prefix, mu_ptr, inv_sigma_ptr, dst);
    return 0;
}

int lut_kv_pack_k_nf1_page64_range(const float * restrict k_rows,
                                   int start_tok,
                                   int count,
                                   const lut_kv_calib_t * restrict calib,
                                   lut_k_nf1_page64_t * restrict dst) {
    if (!k_rows || !dst || start_tok < 0 || count <= 0 ||
        start_tok + count > LUT_KV_PAGE_TOKENS) {
        return -1;
    }
    init_static_tables();
    const float *mu_ptr        = calib ? calib->mu_k : NULL;
    const float *inv_sigma_ptr = (calib && calib->has_sigma) ? calib->inv_sigma_k : NULL;
    pack_k_nf1_page64_slots(k_rows, start_tok, count, start_tok == 0, mu_ptr, inv_sigma_ptr, dst);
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

#if LUT_KV_NEON_BUILD
LUT_KV_TARGET_NEON
static void repack_v_page64_to_sme2_neon(lut_v_page64_t * restrict vp) {
    for (int sub = 0; sub < 2; ++sub) {
        for (int dp = 0; dp < 8; ++dp) {
            for (int g4 = 0; g4 < 4; ++g4) {
                uint8_t *qvec = vp->qs[sub][dp][g4];
                uint8x16x4_t r = vld4q_u8(qvec);
                uint8x16x2_t p_lo, p_hi;
                p_lo.val[0] = vsliq_n_u8(r.val[0], r.val[1], 4);
                p_lo.val[1] = vsliq_n_u8(r.val[2], r.val[3], 4);
                p_hi.val[0] = vsriq_n_u8(r.val[1], r.val[0], 4);
                p_hi.val[1] = vsriq_n_u8(r.val[3], r.val[2], 4);
                vst2q_u8(qvec +  0, p_lo);
                vst2q_u8(qvec + 32, p_hi);
            }
        }
    }
}

LUT_KV_TARGET_NEON
static void pack_v_page64_nosearch_sme2_neon(const float * restrict v_rows,
                                             int count,
                                             lut_v_page64_t * restrict dst) {
    memset(dst->exp, 0, sizeof(dst->exp));
    for (int sub = 0; sub < 2; ++sub) {
        uint8_t codes[32][128];
        int valid = count - 32 * sub;
        if (valid < 0) valid = 0;
        if (valid > 32) valid = 32;
        if (valid < 32) memset(codes[valid], 0, (size_t)(32 - valid) * 128);
        for (int t = 0; t < valid; ++t) {
            const float *row = v_rows + (size_t)(32 * sub + t) * LUT_KV_D_HEAD;
            for (int b = 0; b < 4; ++b) {
                const float *group = row + 32 * b;
                float peak = pack_max_abs32_neon(group);
                if (peak == 0.0f) {
                    memset(codes[t] + 32 * b, 0, 32);
                    continue;
                }
                if (!(peak < 1e18f)) {
                    pack_v_page64_scalar(v_rows, count, 0, dst);
                    repack_v_page64_to_sme2_neon(dst);
                    return;
                }
                float inv;
                mxfp4_scale_from_peak_neon(peak, &dst->exp[sub][b][t], &inv);
                vst1q_u8(codes[t] + 32 * b,      encode_16_values_neon(group,      inv));
                vst1q_u8(codes[t] + 32 * b + 16, encode_16_values_neon(group + 16, inv));
            }
        }
        for (int dp = 0; dp < 8; ++dp) {
            for (int g4 = 0; g4 < 4; ++g4) {
                int tl = 4 * g4;
                int th = 16 + 4 * g4;
                uint8x16x2_t p_lo, p_hi;
                p_lo.val[0] = vorrq_u8(vld1q_u8(codes[tl + 0] + dp * 16),
                                       vshlq_n_u8(vld1q_u8(codes[tl + 1] + dp * 16), 4));
                p_lo.val[1] = vorrq_u8(vld1q_u8(codes[tl + 2] + dp * 16),
                                       vshlq_n_u8(vld1q_u8(codes[tl + 3] + dp * 16), 4));
                p_hi.val[0] = vorrq_u8(vld1q_u8(codes[th + 0] + dp * 16),
                                       vshlq_n_u8(vld1q_u8(codes[th + 1] + dp * 16), 4));
                p_hi.val[1] = vorrq_u8(vld1q_u8(codes[th + 2] + dp * 16),
                                       vshlq_n_u8(vld1q_u8(codes[th + 3] + dp * 16), 4));
                vst2q_u8(dst->qs[sub][dp][g4] +  0, p_lo);
                vst2q_u8(dst->qs[sub][dp][g4] + 32, p_hi);
            }
        }
    }
}
#endif

int lut_kv_repack_v_page64_to_sme2(lut_v_page64_t * restrict vp) {
    if (!vp) return -1;
#if LUT_KV_NEON_BUILD
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_neon_dotprod()) {
        repack_v_page64_to_sme2_neon(vp);
        return 0;
    }
#endif
    for (int sub = 0; sub < 2; ++sub) {
        for (int dp = 0; dp < 8; ++dp) {
            for (int g4 = 0; g4 < 4; ++g4) {
                uint8_t tmp[64];
                memcpy(tmp, vp->qs[sub][dp][g4], 64);
                uint8_t *dst = vp->qs[sub][dp][g4];
                for (int c = 0; c < 16; ++c) {
                    uint8_t b0 = tmp[4 * c + 0], b1 = tmp[4 * c + 1];
                    uint8_t b2 = tmp[4 * c + 2], b3 = tmp[4 * c + 3];
                    dst[2 * c + 0]      = (uint8_t)((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
                    dst[2 * c + 1]      = (uint8_t)((b2 & 0x0Fu) | ((b3 & 0x0Fu) << 4));
                    dst[32 + 2 * c + 0] = (uint8_t)((b0 >> 4)    | (b1 & 0xF0u));
                    dst[32 + 2 * c + 1] = (uint8_t)((b2 >> 4)    | (b3 & 0xF0u));
                }
            }
        }
    }
    return 0;
}

int lut_kv_pack_v_page64_sme2_range(const float * restrict v_rows,
                                    int start_tok,
                                    int count,
                                    int mse_scale_search,
                                    lut_v_page64_t * restrict dst) {
    if (!v_rows || !dst || start_tok < 0 || count <= 0 ||
        start_tok + count > LUT_KV_PAGE_TOKENS) {
        return -1;
    }
    init_static_tables();
    if (start_tok == 0) {
#if LUT_KV_NEON_BUILD
        if (!mse_scale_search && get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR &&
            lut_kv_has_neon_dotprod()) {
            pack_v_page64_nosearch_sme2_neon(v_rows, count, dst);
            return 0;
        }
#endif
        pack_v_page64_scalar(v_rows, count, mse_scale_search, dst);
        return lut_kv_repack_v_page64_to_sme2(dst);
    }

#if LUT_KV_AVX512_BUILD
    const int use_avx512 = (!mse_scale_search && lut_kv_has_avx512());
#elif LUT_KV_NEON_BUILD
    const int use_neon = (!mse_scale_search && lut_kv_has_neon_dotprod());
#endif
    for (int idx = 0; idx < count; ++idx) {
        const int t   = start_tok + idx;
        const int sub = t >> 5;
        const int tr  = t & 31;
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
        const int half_off = (tr >= 16) ? 32 : 0;
        const int g4       = (tr & 15) >> 2;
        const int k4       = tr & 3;
        const int pair_off = k4 >> 1;
        if ((k4 & 1) == 0) {
            for (int dp = 0; dp < 8; ++dp) {
                const uint8_t *src_c = tok_codes + dp * 16;
                uint8_t *dst_vec = dst->qs[sub][dp][g4] + half_off;
                for (int c = 0; c < 16; ++c) {
                    dst_vec[2 * c + pair_off] = (uint8_t)(src_c[c] & 0x0Fu);
                }
            }
        } else {
            for (int dp = 0; dp < 8; ++dp) {
                const uint8_t *src_c = tok_codes + dp * 16;
                uint8_t *dst_vec = dst->qs[sub][dp][g4] + half_off;
                for (int c = 0; c < 16; ++c) {
                    uint8_t *cell = &dst_vec[2 * c + pair_off];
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
    const float *mu_ptr    = calib ? calib->mu_k : NULL;
    const float *sigma_ptr = (calib && calib->has_sigma) ? calib->sigma_k : NULL;
    prepare_query_lut_raw(mu_ptr, sigma_ptr, calib != NULL, q_row, scale, pq_out);
}

void lut_kv_prepare_q_nf1(const lut_kv_calib_t * restrict calib,
                          const float * restrict q_row,
                          float scale,
                          lut_kv_prepared_q_t * restrict pq_out) {
    if (!q_row || !pq_out) return;
    const float *mu_ptr    = calib ? calib->mu_k : NULL;
    const float *sigma_ptr = (calib && calib->has_sigma) ? calib->sigma_k : NULL;
    prepare_query_lut_nf1_raw(mu_ptr, sigma_ptr, calib != NULL, q_row, scale, pq_out);
}

void lut_kv_prepare_q_kbits(const lut_kv_calib_t * restrict calib,
                            const float * restrict q_row,
                            float scale,
                            int k_bits,
                            lut_kv_prepared_q_t * restrict pq_out) {
    if (k_bits == LUT_KV_K_BITS_NF1) {
        lut_kv_prepare_q_nf1(calib, q_row, scale, pq_out);
    } else {
        lut_kv_prepare_q(calib, q_row, scale, pq_out);
    }
}

int lut_kv_choose_nf2_k_frac_from_fp16(uint16_t peak_fp16, float headroom) {
    uint16_t mag = (uint16_t)(peak_fp16 & 0x7fffu);
    if (mag >= 0x7c00u) return -999;
    float h_val = fp16_bits_to_fp32(mag);
    float mult = (isfinite(headroom) && headroom > 1.0f) ? headroom : 1.0f;
    float target = h_val * mult;
    if (!(target > 0.0f)) return 11;
    if (target > 65504.0f) target = 65504.0f;
    int e = 0;
    frexpf(target, &e);
    int kf = 15 - e;
    if (kf > 14) kf = 14;
    if (kf < -1) kf = -1;
    while (kf > -1 && nearbyintf(target * ldexpf(1.0f, kf)) > 32767.0f) {
        --kf;
    }
    return kf;
}

uint16_t lut_kv_max_k_page64_fp16_scales_range(const lut_k_page64_t * restrict page,
                                               int start_tok,
                                               int count) {
    if (!page || start_tok < 0 || count <= 0 || start_tok + count > LUT_KV_PAGE_TOKENS) return 0u;
    uint16_t peak = 0u;
    for (int b = 0; b < 4; ++b) {
        const uint16_t *hs = page->half_scales[b] + start_tok;
        for (int i = 0; i < count; ++i) {
            uint16_t m = (uint16_t)(hs[i] & 0x7fffu);
            if (m > peak) peak = m;
        }
    }
    return peak;
}

int lut_kv_calibrate_nf2_k_frac(const float * restrict k_calib,
                                int n_k_tokens,
                                int calib_skip_tokens,
                                const lut_kv_calib_t * restrict calib,
                                float headroom,
                                int * restrict k_frac_out) {
    if (!k_calib || !k_frac_out || n_k_tokens <= 0 || calib_skip_tokens < 0) return -1;
    init_static_tables();
    int start_t = (n_k_tokens > calib_skip_tokens) ? calib_skip_tokens : 0;
    const float *mu_ptr        = calib ? calib->mu_k : NULL;
    const float *inv_sigma_ptr = (calib && calib->has_sigma) ? calib->inv_sigma_k : NULL;
    lut_k_page64_t tmp_page __attribute__((aligned(64)));
    uint16_t peak = 0u;
    for (int base = start_t; base < n_k_tokens; base += LUT_KV_PAGE_TOKENS) {
        int cnt = (n_k_tokens - base < LUT_KV_PAGE_TOKENS) ? (n_k_tokens - base) : LUT_KV_PAGE_TOKENS;
        pack_k_page64_slots(k_calib + (size_t)base * LUT_KV_D_HEAD, 0, cnt, 0, mu_ptr, inv_sigma_ptr, &tmp_page);
        uint16_t p_max = lut_kv_max_k_page64_fp16_scales_range(&tmp_page, 0, cnt);
        if (p_max > peak) peak = p_max;
    }
    int kf = lut_kv_choose_nf2_k_frac_from_fp16(peak, headroom);
    if (kf < -1) return -1;
    *k_frac_out = kf;
    return 0;
}

#if LUT_KV_AVX512_BUILD
LUT_KV_TARGET_AVX512
static void convert_k_page64_scales_full_avx512(lut_k_page64_t * restrict dst, float gain) {
    const __m512 v_gain = _mm512_set1_ps(gain);
    for (int b = 0; b < 4; ++b) {
        for (int t = 0; t < 64; t += 16) {
            __m256i vh = _mm256_loadu_si256((const __m256i *)&dst->half_scales[b][t]);
            __m512  vf = _mm512_mul_ps(_mm512_cvtph_ps(vh), v_gain);
            __m512i vi = _mm512_cvt_roundps_epi32(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_storeu_si256((__m256i *)&dst->fixed_scales[b][t], _mm512_cvtsepi32_epi16(vi));
        }
    }
    _mm256_zeroupper();
}
#elif LUT_KV_NEON_BUILD
LUT_KV_TARGET_NEON
static void convert_k_page64_scales_full_neon(lut_k_page64_t * restrict dst, float gain) {
    for (int b = 0; b < 4; ++b) {
        for (int t = 0; t < 64; t += 8) {
            float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(&dst->half_scales[b][t]));
            int32x4_t lo = vcvtnq_s32_f32(vmulq_n_f32(vcvt_f32_f16(vget_low_f16(vh)), gain));
            int32x4_t hi = vcvtnq_s32_f32(vmulq_n_f32(vcvt_f32_f16(vget_high_f16(vh)), gain));
            vst1q_s16(&dst->fixed_scales[b][t], vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)));
        }
    }
}
#endif

int lut_kv_convert_k_page64_scales_range(lut_k_page64_t * restrict dst,
                                         int start_tok,
                                         int count,
                                         int k_frac,
                                         uint16_t * restrict peak_fp16_out) {
    if (!dst || start_tok < 0 || count <= 0 || start_tok + count > LUT_KV_PAGE_TOKENS ||
        k_frac < -1 || k_frac > 14) {
        return -1;
    }
    uint16_t peak = lut_kv_max_k_page64_fp16_scales_range(dst, start_tok, count);
    if (peak_fp16_out) *peak_fp16_out = peak;
    if (peak >= 0x7c00u) return -1;
    const float gain = ldexpf(1.0f, k_frac);
    if (nearbyintf(fp16_bits_to_fp32(peak) * gain) > 32767.0f) {
        return 1;
    }
#if LUT_KV_AVX512_BUILD
    if (start_tok == 0 && count == LUT_KV_PAGE_TOKENS &&
        get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) {
        convert_k_page64_scales_full_avx512(dst, gain);
        return 0;
    }
#elif LUT_KV_NEON_BUILD
    if (start_tok == 0 && count == LUT_KV_PAGE_TOKENS &&
        get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_neon_dotprod()) {
        convert_k_page64_scales_full_neon(dst, gain);
        return 0;
    }
#endif
    for (int b = 0; b < 4; ++b) {
        for (int t = start_tok; t < start_tok + count; ++t) {
            float h = fp16_bits_to_fp32(dst->half_scales[b][t]);
            dst->fixed_scales[b][t] = (int16_t)nearbyintf(h * gain);
        }
    }
    return 0;
}

int lut_kv_rshift_k_page64_fixed_scales_range(lut_k_page64_t * restrict dst,
                                              int start_tok,
                                              int count,
                                              int dk) {
    if (!dst || start_tok < 0 || count <= 0 || start_tok + count > LUT_KV_PAGE_TOKENS || dk <= 0) {
        return -1;
    }
    for (int b = 0; b < 4; ++b) {
        int16_t *fs = dst->fixed_scales[b] + start_tok;
        if (dk >= 16) {
            memset(fs, 0, (size_t)count * sizeof(int16_t));
        } else {
            const int32_t half_m1 = (1 << (dk - 1)) - 1;
            for (int i = 0; i < count; ++i) {
                int32_t x = fs[i];
                int32_t bias = half_m1 + ((x >> dk) & 1);
                fs[i] = (int16_t)((x + bias) >> dk);
            }
        }
    }
    return 0;
}

int lut_kv_prepare_q_nf2_i32(const lut_kv_calib_t * restrict calib,
                             const float * restrict q_row,
                             float scale,
                             int k_frac,
                             lut_kv_prepared_q_t * restrict pq_out) {
    if (!q_row || !pq_out || k_frac < -1 || k_frac > 14) return -1;
    const float *mu_ptr    = calib ? calib->mu_k : NULL;
    const float *sigma_ptr = (calib && calib->has_sigma) ? calib->sigma_k : NULL;
    prepare_query_lut_raw(mu_ptr, sigma_ptr, calib != NULL, q_row, scale, pq_out);
    return prepare_i32_scales(k_frac, pq_out);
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
        int16_t scores[64];
        score_k_page_nf2_scalar(pq, kp, page_cnt, scores);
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
                                             vp, sub, pq->v_sme2_layout != 0, &denominator, acc_out);
        }
    }

    part->row_max     = has_max ? ((float)row_max_i16 * (1.0f / 28.0f)) : -INFINITY;
    part->denominator = denominator;
}


static void decode_query_paged_full_nf1_scalar(const lut_k_nf1_page64_t * restrict k_pool,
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
        const lut_k_nf1_page64_t *kp = &k_pool[phys_p];
        int16_t scores[64];
        score_k_page_nf1_scalar(pq, kp, page_cnt, scores);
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
                                             vp, sub, 0, &denominator, acc_out);
        }
    }

    part->row_max     = has_max ? ((float)row_max_i16 * (1.0f / 28.0f)) : -INFINITY;
    part->denominator = denominator;
}

static void paged_range_dispatch_fp_pv(const lut_k_page64_t * restrict k_pool,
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
                                       int fixed,
                                       lut_kv_partial_t * restrict parts,
                                       lut_kv_profile_t * restrict prof) {
    (void)fixed;
    if (p_start >= p_end) return;
#if LUT_KV_AVX512_BUILD
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) {
        decode_paged_full_avx512_impl(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                      pq_arr, n_q, p_start, p_end, total_tokens, tau_log2, parts, prof);
        return;
    }
#elif LUT_KV_NEON_BUILD
    {
        int active = resolve_active_backend_for_call(n_q, p_end - p_start, tau_log2);
        if (fixed && active != LUT_KV_BACKEND_SCALAR) {
            active = pq_arr[0].v_sme2_layout ? LUT_KV_BACKEND_SCALAR : LUT_KV_BACKEND_ARMV8_NEON;
        }
        const neon_page_source_t source = {
            .k = k_pool, .k_nf1 = NULL, .v = v_pool, .table = page_table,
            .k_sink = k_sink, .k_bits = LUT_KV_K_BITS_NF2, .sink_len = k_sink_len,
            .packed_pages = p_end, .tokens = total_tokens
        };
#if LUT_KV_SME2_BUILD
        if (active == LUT_KV_BACKEND_SME2) {
            sme2_page_range(&source, pq_arr, n_q, p_start, p_end, tau_log2, parts, prof);
            return;
        }
#endif
#if LUT_KV_I8MM_BUILD
        if (active == LUT_KV_BACKEND_ARMV86_I8MM) {
            i8mm_page_range(&source, pq_arr, n_q, p_start, p_end, tau_log2, parts, prof);
            return;
        }
#endif
        if (active == LUT_KV_BACKEND_ARMV8_NEON) {
            neon_page_range(&source, pq_arr, n_q, p_start, p_end, tau_log2, parts, prof);
            return;
        }
    }
#endif
    for (int qi = 0; qi < n_q; ++qi) {
        decode_query_paged_full_scalar(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                       &pq_arr[qi], p_start, p_end, total_tokens, tau_log2,
                                       &parts[qi], prof);
    }
}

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
    const int fixed  = pq_arr[0].qk_i32_shift != 0;
    const int v_sme2 = pq_arr[0].v_sme2_layout != 0;
    if (v_sme2 && !fixed) return -1;
    for (int q = 0; q < n_q; ++q) {
        int shift = pq_arr[q].qk_i32_shift;
        if (shift < 0 || shift > 24 || (shift != 0) != fixed ||
            (pq_arr[q].v_sme2_layout != 0) != v_sme2) return -1;
    }
    int can_allint = 0;
    if (fixed && prof == NULL) {
        if ((n_q % 4 == 0) && !(tau_log2 > -100000.0f)) {
            can_allint = 1;
        }
#if LUT_KV_AVX512_BUILD
        if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) {
            can_allint = 1;
        }
#elif LUT_KV_NEON_BUILD
        if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_neon_dotprod()) {
            can_allint = 1;
        }
#endif
    }
    if (can_allint) {
        int first_full = (p_start == 0 && k_sink != NULL && k_sink_len > 0) ? 1 : p_start;
        int full_end   = p_end;
        if (total_tokens > 0) {
            int full_lim = total_tokens / LUT_KV_PAGE_TOKENS;
            if (full_end > full_lim) full_end = full_lim;
        }
        const int min_full = v_sme2 ? 1 : 2;
        if (first_full + min_full <= full_end && (full_end - first_full) <= LUT_KV_I32_MAX_PAGES) {
            if (p_start < first_full) {
                paged_range_dispatch_fp_pv(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                           pq_arr, n_q, p_start, first_full, total_tokens,
                                           tau_log2, fixed, parts, NULL);
            }
            i32_paged_range_tiles(k_pool, v_pool, page_table, pq_arr, n_q,
                                  first_full, full_end, tau_log2, parts);
            if (full_end < p_end) {
                paged_range_dispatch_fp_pv(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                           pq_arr, n_q, full_end, p_end, total_tokens,
                                           tau_log2, fixed, parts, NULL);
            }
            return 0;
        }
    }
    paged_range_dispatch_fp_pv(k_pool, v_pool, page_table, k_sink, k_sink_len,
                               pq_arr, n_q, p_start, p_end, total_tokens,
                               tau_log2, fixed, parts, prof);
    return 0;
}

int lut_kv_attention_paged_range_nf1(const lut_k_nf1_page64_t * restrict k_pool,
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
    if (get_configured_backend_mode() != LUT_KV_BACKEND_SCALAR && lut_kv_has_avx512()) {
        decode_paged_full_nf1_avx512_impl(k_pool, v_pool, page_table, k_sink, k_sink_len,
                                          pq_arr, n_q, p_start, p_end, total_tokens, tau_log2, parts, prof);
        return 0;
    }
#elif LUT_KV_NEON_BUILD
    {
        int active = resolve_active_backend_for_call(n_q, p_end - p_start, tau_log2);
        const neon_page_source_t source = {
            .k = NULL, .k_nf1 = k_pool, .v = v_pool, .table = page_table,
            .k_sink = k_sink, .k_bits = LUT_KV_K_BITS_NF1, .sink_len = k_sink_len,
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
        decode_query_paged_full_nf1_scalar(k_pool, v_pool, page_table, k_sink, k_sink_len,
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

int lut_kv_attention_paged_full_pages_nf1(const lut_k_nf1_page64_t * restrict k_pool,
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
    return lut_kv_attention_paged_range_nf1(k_pool, v_pool, page_table, k_sink, k_sink_len,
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
