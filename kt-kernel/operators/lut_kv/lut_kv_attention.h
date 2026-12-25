#ifndef LUT_KV_ATTENTION_H
#define LUT_KV_ATTENTION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#if defined(__GNUC__) || defined(__clang__)
#define LUT_KV_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define LUT_KV_RESTRICT __restrict
#else
#define LUT_KV_RESTRICT
#endif
extern "C" {
#else
#define LUT_KV_RESTRICT restrict
#endif

/* ========================================================================== *
 * Single-Core SIMD Hybrid KV-Cache Attention (`LUTAttn`, `D_HEAD = 128`)     *
 *                                                                            *
 * Implements the canonical `lutattn` (`NF2-IP` 2-bit / `NF1-IP` 1-bit K +    *
 * unrotated MXFP4 V) KV-cache quantization and fused SIMD decode pipeline:   *
 *   1. Steady-State Format : `G = 32`                                        *
 *                            - `NF2-IP` (`k_bits = 2`): `K = 2.50 bpw`,      *
 *                              `V = 4.25 bpw`, `KV = 3.375 bpw`.             *
 *                            - `NF1-IP` (`k_bits = 1`): `K = 1.50 bpw`,      *
 *                              `V = 4.25 bpw`, `KV = 2.875 bpw`.             *
 *   2. Runtime/Per-Ch.     : Subtract per-head post-RoPE channel mean `mu_k[128]` *
 *      Pre-Whitening         and divide by clamped per-channel std                *
 *                            `sigma_k[128] = max(std_k, 1e-3)` during K packing,  *
 *                            and fold `q_w = q * sigma_k` into decode query prep  *
 *                            (zero overhead in decode QK/Softmax/PV hot loops;    *
 *                            raw sink/tail compensated via `q_mu_log2 =           *
 *                            (q . mu_k) * scale * log2e`, exact under Softmax).   *
 *   3. Signed FWHT (`had`) : Model-agnostic orthogonal transform                  *
 *                            `y = (((k - mu_k) / sigma_k) * s) @ H` via O(D log D)*
 *                            FWHT with fixed seed `314159 + D` sign vector `s`.   *
 *   4. Inner-Product K     : 4 x 32-dim groups with FP16 IP scale            *
 *                            `scale_b = ||y_b||^2 / <y_b, c_b>` (0 if zero): *
 *                            - `NF2-IP`: RMS-thresholded 4-level Lloyd-Max   *
 *                              codebook `[-1.51041761, -0.45278003,          *
 *                              +0.45278003, +1.51041761]`, 2 channels/nibble,*
 *                              scored via 1024B INT8 LUT.                    *
 *                            - `NF1-IP`: sign codebook `{-1, +1}`            *
 *                              (`c = y > 0 ? +1 : -1`, `scale = ||y||_2^2 /  *
 *                              ||y||_1`), 4 channels/nibble, scored via      *
 *                              512B INT8 LUT (half K codes & half lookups).  *
 *   5. MXFP4 V + BLASST    : 100% unrotated zero-search OCP MXFP4 V          *
 *                            (`4.25 bpw`) + `expf`-free 128-entry LUT        *
 *                            Softmax + optional BLASST (arXiv:2512.12087)    *
 *                            block pruning (disabled / Exact by default).    *
 * ========================================================================== */

enum {
    LUT_KV_D_HEAD             = 128,
    LUT_KV_GROUP              = 32,
    LUT_KV_PAGE_TOKENS        = 64,
    LUT_KV_K_BITS_NF1         = 1,
    LUT_KV_K_BITS_NF2         = 2,
    LUT_KV_DEFAULT_K_BITS     = 2,
    LUT_KV_DEFAULT_SINK       = 0,
    LUT_KV_DEFAULT_RESIDUAL_K = 128,
    LUT_KV_DEFAULT_CALIB_SKIP = 4,
    LUT_KV_MAX_SINK           = 16
};

#define LUT_KV_NF2_C1               0.45278003f
#define LUT_KV_NF2_C2               1.51041761f
#define LUT_KV_NF2_TAU_POS          0.98159882f  /* 0.5f * (C1 + C2) */
#define LUT_KV_NF2_RMS_EPS          1.0e-12f
#define LUT_KV_SIGMA_MIN            1.0e-3f      /* Minimum per-channel K std clamp for pre-whitening */

#define LUT_KV_BLASST_DISABLED      0.0f  /* Exact mode (lambda = 0, tau = -inf) */
#define LUT_KV_BLASST_DEFAULT_SCALE 1.0f  /* lambda = a / min(L_kv, 4096) (log2 floor = -12 @ a=1) */
#define LUT_KV_BLASST_MAX_EFF_LEN   4096  /* Precision-floor effective length cap for quantized LUTAttn */

/* Per-KV-head calibration state for `lutattn` Post-RoPE K centering + pre-whitening:
 *   k_w = (k - mu_k) / max(sigma_k, LUT_KV_SIGMA_MIN)
 *   q_w = q * max(sigma_k, LUT_KV_SIGMA_MIN)
 * When `has_sigma == 0`, `sigma_k[i] == inv_sigma_k[i] == 1.0f` (pure `mu_k` centering).
 */
typedef struct {
    float mu_k[LUT_KV_D_HEAD];        /* Per-channel post-RoPE K mean                           */
    float sigma_k[LUT_KV_D_HEAD];     /* Clamped per-channel post-RoPE K std (>= 1e-3, def 1.0) */
    float inv_sigma_k[LUT_KV_D_HEAD]; /* Precomputed 1.0f / sigma_k[i] for K packing            */
    int   has_sigma;                  /* 0 = unit sigma (1.0f), 1 = active per-channel sigma_k  */
} lut_kv_calib_t;

/* 64-token NF2-IP (2-bit) quantized Key page: 2048B codes + 512B FP16 IP scales = 2560B (2.50 bpw).
 * `codes[b][sg]` uses an even/odd byte interleave (`2*k` = tok `k`, `2*k+1` = tok `k+32`)
 * and pairs adjacent 2-bit NF2 indices into 4-bit nibbles:
 *   `lo = idx[4*sg + 0] | (idx[4*sg + 1] << 2)`
 *   `hi = idx[4*sg + 2] | (idx[4*sg + 3] << 2)`
 *   `codes[b][sg][slot] = lo | (hi << 4)`.
 */
typedef struct {
    uint8_t  codes[4][8][64];       /* [b=0..3 (G=32)][sg=0..7 (g=4)][even/odd interleaved 64B] */
    union {
        uint16_t half_scales[4][64]; /* Default IEEE FP16 group IP scales */
        int16_t  fixed_scales[4][64]; /* Only after lut_kv_cache_repack_qk_i32() */
    };
} lut_k_page64_t;

/* 64-token NF1-IP (1-bit) quantized Key page: 1024B codes + 512B FP16 IP scales = 1536B (1.50 bpw).
 * `codes[b][sg]` uses the same even/odd token byte interleave (`2*k` = tok `k`, `2*k+1` = tok `k+32`)
 * and packs 8 consecutive 1-bit sign indices (`s_m = (y > 0.0f) ? 1 : 0`) into two 4-bit nibbles:
 *   `lo = s[8*sg + 0] | (s[8*sg + 1] << 1) | (s[8*sg + 2] << 2) | (s[8*sg + 3] << 3)`
 *   `hi = s[8*sg + 4] | (s[8*sg + 5] << 1) | (s[8*sg + 6] << 2) | (s[8*sg + 7] << 3)`
 *   `codes[b][sg][slot] = lo | (hi << 4)`.
 */
typedef struct {
    uint8_t  codes[4][4][64];       /* [b=0..3 (G=32)][sg=0..3 (g=8)][even/odd interleaved 64B] */
    uint16_t half_scales[4][64];    /* IEEE FP16 group IP scale per [b=0..3][t=0..63]           */
} lut_k_nf1_page64_t;

/* 64-token quantized Value page: 4096B VNNI nibbles + 256B UE8M0 = 4352B (4.25 bpw). */
typedef struct {
    uint8_t qs[2][8][4][64];        /* [sub=0..1 (32 tok)][dp=0..7 (16 ch)][g4=0..3][64B VNNI]  */
    uint8_t exp[2][4][32];          /* [sub=0..1 (32 tok)][b=0..3 (32 ch)][t=0..31] UE8M0       */
} lut_v_page64_t;

/* Multi-page single-KV-head cache container for `lutattn` NF1-IP / NF2-IP K + Unrotated MXFP4 V. */
typedef struct {
    lut_k_page64_t     *k_pages;     /* 64B-aligned array of 64-token NF2-IP K pages (k_bits==2) */
    lut_k_nf1_page64_t *k_nf1_pages; /* 64B-aligned array of 64-token NF1-IP K pages (k_bits==1) */
    lut_v_page64_t     *v_pages;     /* 64B-aligned array of quantized 64-token V pages          */
    float              *k_sink;      /* 64B-aligned raw FP16-rounded sink K [sink_tokens*128]    */
    float              *k_tail;      /* 64B-aligned raw FP16-rounded tail K [max_tail*128]       */
    float              *k_pending_raw; /* Reserved staging pointer for incremental page sealing  */
    float              *v_pending_raw; /* Reserved staging pointer for incremental page sealing  */
    float               mu_k[LUT_KV_D_HEAD];        /* Channel mean (original channel order)     */
    float               sigma_k[LUT_KV_D_HEAD];     /* Clamped channel std (>= 1e-3, def 1.0)    */
    float               inv_sigma_k[LUT_KV_D_HEAD]; /* Precomputed 1.0f / sigma_k (def 1.0)      */
    int                 k_bits;      /* 1 = NF1-IP (1.50 bpw K), 2 = NF2-IP (2.50 bpw K, def)   */
    int                 has_calib;   /* 0 = identity, 1 = calibrated                             */
    int                 has_sigma;   /* 0 = unit sigma (1.0f), 1 = active per-channel sigma_k    */
    int                 sink_tokens; /* Configured sink token count (`0..LUT_KV_MAX_SINK`, def 0)*/
    int                 k_sink_len;  /* Active FP16 sink tokens overriding page 0 `[0..k_sink_len)`*/
    int                 num_full_k_pages;
    int                 num_full_v_pages;
    int                 k_tail_len;  /* Active raw unrotated FP16 tail K tokens                  */
    int                 v_tail_len;  /* Partial V tokens (<64) packed into trailing v_pages slot */
    int                 l_kv;        /* Total cached tokens                                      */
    int                 max_tokens;
    int                 residual_k;  /* K flush unit / FP16 residual window (default 128; 0=none)*/
    int16_t             qk_i32;       /* Opt-in fixed point NF2 scales */
    int16_t             k_frac;       /* h = fixed_scales[b][t] * 2^(-k_frac) */
    int16_t             v_sme2_layout;/* 1 when v_pages use Phase 3 SME2 zero-UZP nibble layout */
} lut_kv_cache_t;

/* Optional runtime telemetry for BLASST pruning & timing breakdown. */
typedef struct {
    uint64_t pages_total;
    uint64_t pages_skipped;
    uint64_t groups_total;
    uint64_t groups_skipped;
    double   qk_us;
    double   softp_pv_us;
    double   total_us;
} lut_kv_profile_t;

/* Return 1 if current CPU supports Ice Lake AVX-512 (F/BW/DQ/VL/VBMI/VNNI/FMA). */
int lut_kv_has_avx512(void);

/* AArch64 runtime checks for NEON+DotProd+FP16, ARMv8.6 I8MM, and ARMv9/M4 SME2 (SVL=64B). */
int lut_kv_has_neon_dotprod(void);
int lut_kv_has_i8mm(void);
int lut_kv_has_sme2(void);

/* Optional runtime backend selector for A/B benchmarking and cross-backend verification.
 * Default `LUT_KV_BACKEND_AUTO` selects the highest supported backend at runtime
 * (`SME2 -> ARMV86_I8MM -> ARMV8_NEON -> AVX-512 -> SCALAR`) without altering lower paths.
 */
enum {
    LUT_KV_BACKEND_AUTO        = 0,
    LUT_KV_BACKEND_SCALAR      = 1,
    LUT_KV_BACKEND_ARMV8_NEON  = 2,
    LUT_KV_BACKEND_ARMV86_I8MM = 3,
    LUT_KV_BACKEND_SME2        = 4
};
void        lut_kv_set_backend(int backend_mode);
int         lut_kv_get_backend(void);
const char *lut_kv_active_backend_name(void);

/* Write the deterministic {-1, +1}^128 Hadamard sign vector (seed 314159 + 128). */
void lut_kv_hadamard_sign128(float sign_out[LUT_KV_D_HEAD]);

/* In-place normalized 128-point Sylvester Walsh-Hadamard transform (H^T = H, H^2 = I). */
void lut_kv_fwht128(float vec[LUT_KV_D_HEAD]);

/* Transform `n_rows` post-RoPE K rows into rotated LUTAttn coordinates:
 *   y = (((k - mu_k) / sigma_k) * s) @ H   (`mu_k = 0, sigma_k = 1` when `calib == NULL`).
 */
void lut_kv_transform_k_rows(const float * LUT_KV_RESTRICT k_src,
                             int n_rows,
                             const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                             float * LUT_KV_RESTRICT dst);

/* Initialize `calib_out` to identity (`mu_k = 0`, `sigma_k = inv_sigma_k = 1`, `has_sigma = 0`). */
void lut_kv_calib_init_identity(lut_kv_calib_t * LUT_KV_RESTRICT calib_out);

/* Build `lut_kv_calib_t` from `mu_k[128]` with unit `sigma_k = 1.0f` (backward-compatible).
 * `mu_k == NULL` initializes identity. Returns 0 on success, -1 on invalid or non-finite `mu_k`.
 */
int lut_kv_calib_from_mu(const float * LUT_KV_RESTRICT mu_k,
                         lut_kv_calib_t * LUT_KV_RESTRICT calib_out);

/* Build `lut_kv_calib_t` from optional `mu_k[128]` (zero if NULL) and optional `sigma_k[128]`
 * (unit 1.0f / `has_sigma = 0` if NULL; otherwise clamped to `>= LUT_KV_SIGMA_MIN` and
 * `inv_sigma_k[i] = 1.0f / sigma_k[i]`, `has_sigma = 1`).
 * Returns 0 on success, -1 on invalid/non-finite `mu_k` or negative/non-finite `sigma_k`.
 */
int lut_kv_calib_from_mu_sigma(const float * LUT_KV_RESTRICT mu_k,
                               const float * LUT_KV_RESTRICT sigma_k,
                               lut_kv_calib_t * LUT_KV_RESTRICT calib_out);

/* Calibrate per-head LUTAttn `(mu_k, sigma_k)` from post-RoPE K `[n_k_tokens, 128]`:
 *   - Computes per-channel mean `mu_k` and population std `sigma_k = max(std_k, LUT_KV_SIGMA_MIN)`
 *     over `k_calib[start_t .. n_k_tokens)` where
 *     `start_t = (n_k_tokens > calib_skip_tokens) ? calib_skip_tokens : 0`.
 * Returns 0 on success, -1 on invalid or non-finite arguments.
 */
int lut_kv_calibrate_lutattn(const float * LUT_KV_RESTRICT k_calib,
                             int n_k_tokens,
                             int calib_skip_tokens,
                             lut_kv_calib_t * LUT_KV_RESTRICT calib_out);

/* Allocate and initialize a single-KV-head cache for up to `max_tokens`.
 * `lut_kv_cache_init` defaults to `k_bits = 2` (`NF2-IP`); use `lut_kv_cache_init_kbits`
 * to select `k_bits = 1` (`NF1-IP`, 1.50 bpw K) or `k_bits = 2` (`NF2-IP`, 2.50 bpw K).
 * Recommended defaults: `sink_tokens = LUT_KV_DEFAULT_SINK` (0),
 * `residual_k = LUT_KV_DEFAULT_RESIDUAL_K` (128).
 */
int  lut_kv_cache_init(lut_kv_cache_t * LUT_KV_RESTRICT cache,
                       int max_tokens,
                       int sink_tokens,
                       int residual_k);
int  lut_kv_cache_init_kbits(lut_kv_cache_t * LUT_KV_RESTRICT cache,
                             int max_tokens,
                             int sink_tokens,
                             int residual_k,
                             int k_bits);
void lut_kv_cache_free(lut_kv_cache_t * LUT_KV_RESTRICT cache);

/* Install offline LUTAttn calibration (`mu_k`) on `cache`.
 * Pass `NULL` to reset to zero mean.
 */
int lut_kv_cache_set_calib(lut_kv_cache_t * LUT_KV_RESTRICT cache,
                           const lut_kv_calib_t * LUT_KV_RESTRICT calib);

/* Quantize and pack `n_tokens` contiguous `[n_tokens, 128]` K and V rows into `cache`:
 *   - Cold K flushes complete `residual_k`-token blocks (`floor(n_tokens / residual_k) * residual_k`
 *     when `residual_k > 0` and divisible by 64, or all tokens when `residual_k == 0`) using
 *     the single-pass analytical `NF2-RMS` encoder (`2.50 bpw`).
 *   - Trailing `< residual_k` K tokens stay raw unrotated FP16 in `cache->k_tail`.
 *   - All Value tokens are packed directly into unrotated OCP MXFP4 (`4.25 bpw`;
 *     `v_mse_scale_search == 0` is the canonical zero-search mode).
 */
int lut_kv_cache_build(lut_kv_cache_t * LUT_KV_RESTRICT cache,
                       const float * LUT_KV_RESTRICT k_in,
                       const float * LUT_KV_RESTRICT v_in,
                       int n_tokens,
                       int v_mse_scale_search);

/* Experimental, standalone NF2 only. Convert a built cache's FP16 scales in place.
 * O(L), once per KV head, outside decode. The next cache_build restores FP16.
 * Do not append FP16 pages or use ordinary lut_kv_prepare_q with converted pages.
 * Enables fixed-point QK scoring AND all-integer Online-Softmax denominator +
 * exponent-bucketed PV accumulation on Exact NF2 decode / paged ranges (4Q tiles
 * dispatch to NEON or AVX-512; remaining queries fall back to the C11 integer
 * reference). Returns -1 for invalid or already converted data. */
int lut_kv_cache_repack_qk_i32(lut_kv_cache_t *cache);

/* Physical compressed footprint in bytes, and pure steady-state quantized format bitwidth
 * (`bpw`, strictly excluding head FP16 sink `S` and tail FP16 residual `R`: `3.375 bpw`).
 */
size_t lut_kv_cache_bytes(const lut_kv_cache_t * LUT_KV_RESTRICT cache);
double lut_kv_cache_bpw(const lut_kv_cache_t * LUT_KV_RESTRICT cache);

/* Compute the base-2 BLASST (arXiv:2512.12087, Eq. 3) block-pruning threshold with a
 * quantization precision-floor cap at `LUT_KV_BLASST_MAX_EFF_LEN` (4096):
 *   eff_l    = min(l_kv, LUT_KV_BLASST_MAX_EFF_LEN)
 *   lambda   = min(threshold_scale_factor / eff_l, 1.0)
 *   tau_log2 = log2(lambda) <= 0.0
 *
 * Returns `-INFINITY` when `threshold_scale_factor == 0.0f` (Exact mode / BLASST disabled).
 * Returns `NAN` on invalid inputs (`threshold_scale_factor < 0`, non-finite, or `l_kv <= 0`).
 */
float lut_kv_blasst_log2_thresh(float threshold_scale_factor, int l_kv);

/* Portable C11 scalar reference decode for `n_q` queries (`[n_q, 128]`) sharing `cache`. */
int lut_kv_attention_decode_scalar(const lut_kv_cache_t * LUT_KV_RESTRICT cache,
                                   const float * LUT_KV_RESTRICT q_in,
                                   int n_q,
                                   float scale,
                                   float blasst_threshold_scale_factor,
                                   float * LUT_KV_RESTRICT out,
                                   lut_kv_profile_t * LUT_KV_RESTRICT prof);

/* Single-core SIMD decode with runtime dispatch to AVX-512, NEON + DotProd, I8MM, SME2, or scalar. */
int lut_kv_attention_decode(const lut_kv_cache_t * LUT_KV_RESTRICT cache,
                            const float * LUT_KV_RESTRICT q_in,
                            int n_q,
                            float scale,
                            float blasst_threshold_scale_factor,
                            float * LUT_KV_RESTRICT out,
                            lut_kv_profile_t * LUT_KV_RESTRICT prof);

/* Pure QK^T scoring (`prepare_q` + quantized K-page LUT scoring + optional FP16 sink/tail)
 * writing compact `int16_t` `idx28` scores (`1` unit = `(1/28) * log2`, padded with `INT16_MIN`
 * up to `ceil(l_kv / 64) * 64` per query) into `scores_idx28_out` (`[n_q, n_pages * 64]`).
 * Isolates K-cache bandwidth & LUT QK compute without loading V pages or running Softmax/PV.
 */
int lut_kv_qk_decode_scalar(const lut_kv_cache_t * LUT_KV_RESTRICT cache,
                            const float * LUT_KV_RESTRICT q_in,
                            int n_q,
                            float scale,
                            int16_t * LUT_KV_RESTRICT scores_idx28_out);

int lut_kv_qk_decode(const lut_kv_cache_t * LUT_KV_RESTRICT cache,
                     const float * LUT_KV_RESTRICT q_in,
                     int n_q,
                     float scale,
                     int16_t * LUT_KV_RESTRICT scores_idx28_out);

/* ========================================================================== *
 * Page-Level Pack & Paged / Split-KV Attention Primitives                    *
 * ========================================================================== */

/* Precomputed 1024B INT8 double-LUT (`Q x NF2 Codebook` for 4 x 16 channel pairs)
 * + direct `idx28` (`1` unit = `(1/28) * log2`) scales & raw base-2-scaled Q / shift scalar.
 * Exact 64B-aligned size (`2112 B = 33 * 64 B`).
 */
typedef struct {
    uint8_t lut_u8[4][16][16] __attribute__((aligned(64)));
    float   q_raw_scaled[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    float   q_raw_scaled_idx28[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    float   lut_scale_idx28[4];
    float   q_mu_idx28;
    float   q_mu_log2;
    int16_t qk_i32_w[4];           /* Query multipliers for converted NF2 pages */
    int32_t qk_i32_shift;          /* Positive shared fractional bits, or 0 for FP16 pages */
    int16_t qk_k_frac;             /* Fixed-point binary exponent of K `fixed_scales` */
    uint8_t v_sme2_layout;         /* 1 when target V pages use Phase 3 SME2 zero-UZP layout */
    uint8_t _pad[25];
} lut_kv_prepared_q_t;

/* Prepare one query for the corresponding cache, including its scale encoding.
 * Use this instead of lut_kv_prepare_q for a repacked cache's paged ranges. */
int lut_kv_prepare_q_from_cache(const lut_kv_cache_t * LUT_KV_RESTRICT cache,
                               const float * LUT_KV_RESTRICT q_row,
                               float scale,
                               lut_kv_prepared_q_t * LUT_KV_RESTRICT pq);

/* Unnormalized Online-Softmax partial state (base-2 log space) for Split-KV / Chunk merge. */
typedef struct {
    float acc[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    float row_max;      /* Running max in base-2 log space (-INFINITY when empty) */
    float denominator;  /* Running sum of 2^(s - row_max)                         */
} lut_kv_partial_t;

/* All-integer Split-KV partial state for repacked NF2 caches (`cache->qk_i32 == 1`).
 * `acc` (Q22 + `acc_exp[b]`) and `denominator` (Q36 + `den_exp`) stay in 64-bit
 * fixed-point with shared power-of-two exponents until `lut_kv_i32_finalize`. */
typedef struct {
    int64_t acc[LUT_KV_D_HEAD];
    int64_t denominator;
    int     acc_exp[4];
    int     den_exp;
    int     pages;
} lut_kv_i32_partial_t;

/* Stream a contiguous range `[p_start, p_end)` of full quantized NF2 pages for
 * four sibling queries (`pq[0..3]` prepared via `lut_kv_prepare_q_from_cache`)
 * with zero floating-point operations in the page loop (BLASST disabled).
 * Dispatches to AVX-512, NEON+DotProd, or C11 scalar integer reference. */
int lut_kv_attention_i32_4q_range(const lut_kv_cache_t * LUT_KV_RESTRICT cache,
                                  const lut_kv_prepared_q_t pq[4],
                                  int p_start,
                                  int p_end,
                                  lut_kv_i32_partial_t parts[4]);

/* Merge `n_parts` integer Split-KV partials of one query in `int64_t` and
 * perform the single final FP32 normalization into `out[128]`. Total tokens
 * across merged partials must not exceed `INT32_MAX / 144`. */
int lut_kv_i32_finalize(const lut_kv_i32_partial_t * LUT_KV_RESTRICT parts,
                        int n_parts,
                        float out[LUT_KV_D_HEAD]);

/* Pack `count` (`1..64`) raw post-RoPE K rows into a single 64-token NF2-IP Key page (`dst`).
 * `skip_prefix` (`0..count`): optional prefix tokens left zeroed in page 0.
 * Zero heap allocations (thread-safe for parallel multi-page packing).
 */
int lut_kv_pack_k_page64(const float * LUT_KV_RESTRICT k_rows,
                         int count,
                         int skip_prefix,
                         const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                         lut_k_page64_t * LUT_KV_RESTRICT dst);

/* Pack `count` (`1..64 - start_tok`) raw post-RoPE K rows into slots `[start_tok .. start_tok + count)`
 * of `dst` (NF2-IP). Zero-initializes `dst` when `start_tok == 0`; preserves `[0 .. start_tok)` otherwise.
 */
int lut_kv_pack_k_page64_range(const float * LUT_KV_RESTRICT k_rows,
                               int start_tok,
                               int count,
                               const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                               lut_k_page64_t * LUT_KV_RESTRICT dst);

/* Pack `count` (`1..64`) raw post-RoPE K rows into a single 64-token NF1-IP 1-bit Key page (`dst`). */
int lut_kv_pack_k_nf1_page64(const float * LUT_KV_RESTRICT k_rows,
                             int count,
                             int skip_prefix,
                             const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                             lut_k_nf1_page64_t * LUT_KV_RESTRICT dst);

/* Pack `count` (`1..64 - start_tok`) raw post-RoPE K rows into slots `[start_tok .. start_tok + count)`
 * of `dst` (NF1-IP 1-bit). Zero-initializes `dst` when `start_tok == 0`; preserves `[0 .. start_tok)` otherwise.
 */
int lut_kv_pack_k_nf1_page64_range(const float * LUT_KV_RESTRICT k_rows,
                                   int start_tok,
                                   int count,
                                   const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                                   lut_k_nf1_page64_t * LUT_KV_RESTRICT dst);

/* Pack `count` (`1..64`) raw V rows into a single 64-token unrotated OCP MXFP4 Value page (`dst`). */
int lut_kv_pack_v_page64(const float * LUT_KV_RESTRICT v_rows,
                         int count,
                         int mse_scale_search,
                         lut_v_page64_t * LUT_KV_RESTRICT dst);

/* Pack `count` (`1..64 - start_tok`) raw V rows into slots `[start_tok .. start_tok + count)` of `dst`.
 * Zero-initializes `dst` when `start_tok == 0`; preserves `[0 .. start_tok)` otherwise.
 */
int lut_kv_pack_v_page64_range(const float * LUT_KV_RESTRICT v_rows,
                               int start_tok,
                               int count,
                               int mse_scale_search,
                               lut_v_page64_t * LUT_KV_RESTRICT dst);

/* Repack an existing canonical 64-token V page in-place into Phase 3 SME2 zero-UZP
 * nibble layout (`qs_sme2`, preserving `4352 B = 4.25 bpw`). */
int lut_kv_repack_v_page64_to_sme2(lut_v_page64_t * LUT_KV_RESTRICT vp);

/* Pack `count` (`1..64 - start_tok`) raw V rows directly into slots `[start_tok .. start_tok + count)`
 * of `dst` in Phase 3 SME2 zero-UZP nibble layout (`qs_sme2`).
 * Zero-initializes `dst` when `start_tok == 0`; preserves `[0 .. start_tok)` otherwise. */
int lut_kv_pack_v_page64_sme2_range(const float * LUT_KV_RESTRICT v_rows,
                                    int start_tok,
                                    int count,
                                    int mse_scale_search,
                                    lut_v_page64_t * LUT_KV_RESTRICT dst);

/* Pack `n_sink` (`0..LUT_KV_MAX_SINK`) raw K rows into FP16-rounded raw sink buffer. */
int lut_kv_pack_sink_k(const float * LUT_KV_RESTRICT k_rows,
                       int n_sink,
                       float * LUT_KV_RESTRICT k_sink_dst);

/* Prepare a query row (`[128]`) into a reusable rotated 1024B NF2 INT8 double-LUT + raw scaled Q + `q_mu_log2`. */
void lut_kv_prepare_q(const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                      const float * LUT_KV_RESTRICT q_row,
                      float scale,
                      lut_kv_prepared_q_t * LUT_KV_RESTRICT pq_out);

/* Prepare a query row (`[128]`) into a reusable rotated 512B NF1 1-bit INT8 LUT + raw scaled Q + `q_mu_log2`. */
void lut_kv_prepare_q_nf1(const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                          const float * LUT_KV_RESTRICT q_row,
                          float scale,
                          lut_kv_prepared_q_t * LUT_KV_RESTRICT pq_out);

/* Prepare a query row (`[128]`) for `k_bits` (`1` = NF1, `2` = NF2). */
void lut_kv_prepare_q_kbits(const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                            const float * LUT_KV_RESTRICT q_row,
                            float scale,
                            int k_bits,
                            lut_kv_prepared_q_t * LUT_KV_RESTRICT pq_out);

/* Streaming NF2 fixed-point K-scale primitives (`fixed_scales[b][t] = round(h * 2^k_frac)`):
 *   - `lut_kv_choose_nf2_k_frac_from_fp16`: select `k_frac` in `[-1, 14]` so
 *     `fp16_to_f32(peak_fp16) * headroom * 2^k_frac <= 32767` (returns `< -1` on Inf/NaN).
 *   - `lut_kv_calibrate_nf2_k_frac`: pack calibration K rows in 64-token chunks and select
 *     `k_frac` with multiplicative `headroom` (e.g. `1.5f`).
 *   - `lut_kv_max_k_page64_fp16_scales_range`: maximum magnitude FP16 bit pattern (`h & 0x7fffu`)
 *     across `b = 0..3`, `t in [start_tok .. start_tok + count)`.
 *   - `lut_kv_convert_k_page64_scales_range`: convert `half_scales[b][start_tok .. +count)`
 *     in-place to `fixed_scales` at `k_frac`. Returns `0` on success, `1` (without mutating
 *     `dst`) if any entry rounds above `32767` (writing peak FP16 bits to `*peak_fp16_out` if
 *     non-NULL), or `-1` on invalid arguments / non-finite FP16.
 *   - `lut_kv_rshift_k_page64_fixed_scales_range`: round-to-nearest-even right-shift already
 *     converted `fixed_scales[b][start_tok .. +count)` in-place by `dk > 0` bits.
 *   - `lut_kv_prepare_q_nf2_i32`: prepare an NF2 query together with `qk_i32_w[4]` and
 *     `qk_i32_shift` for pages converted at `k_frac`.
 */
int      lut_kv_choose_nf2_k_frac_from_fp16(uint16_t peak_fp16, float headroom);
int      lut_kv_calibrate_nf2_k_frac(const float * LUT_KV_RESTRICT k_calib,
                                     int n_k_tokens,
                                     int calib_skip_tokens,
                                     const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                                     float headroom,
                                     int * LUT_KV_RESTRICT k_frac_out);
uint16_t lut_kv_max_k_page64_fp16_scales_range(const lut_k_page64_t * LUT_KV_RESTRICT page,
                                               int start_tok,
                                               int count);
int      lut_kv_convert_k_page64_scales_range(lut_k_page64_t * LUT_KV_RESTRICT dst,
                                              int start_tok,
                                              int count,
                                              int k_frac,
                                              uint16_t * LUT_KV_RESTRICT peak_fp16_out);
int      lut_kv_rshift_k_page64_fixed_scales_range(lut_k_page64_t * LUT_KV_RESTRICT dst,
                                                   int start_tok,
                                                   int count,
                                                   int dk);
int      lut_kv_prepare_q_nf2_i32(const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                                  const float * LUT_KV_RESTRICT q_row,
                                  float scale,
                                  int k_frac,
                                  lut_kv_prepared_q_t * LUT_KV_RESTRICT pq_out);

/* Initialize an empty partial accumulator (`row_max = -INFINITY`, `denominator = 0`, `acc = 0`). */
void lut_kv_partial_init(lut_kv_partial_t * LUT_KV_RESTRICT part);

/* Accumulate 64-token pages `[p_start, p_end)` indexed via `page_table` (identity if NULL)
 * into `parts[0..n_q-1]` for `n_q` prepared queries (`pq_arr[0..n_q-1]`).
 * When `total_tokens > 0`, any page `p` whose trailing slots exceed `total_tokens` masks
 * slots `[total_tokens - 64*p .. 64)` to `-INFINITY` (pass `total_tokens = 0` when all pages are full).
 */
int lut_kv_attention_paged_range(const lut_k_page64_t * LUT_KV_RESTRICT k_pool,
                                 const lut_v_page64_t * LUT_KV_RESTRICT v_pool,
                                 const int32_t * LUT_KV_RESTRICT page_table,
                                 const float * LUT_KV_RESTRICT k_sink,
                                 int k_sink_len,
                                 const lut_kv_prepared_q_t * LUT_KV_RESTRICT pq_arr,
                                 int n_q,
                                 int p_start,
                                 int p_end,
                                 int total_tokens,
                                 float tau_log2,
                                 lut_kv_partial_t * LUT_KV_RESTRICT parts,
                                 lut_kv_profile_t * LUT_KV_RESTRICT prof);

/* Accumulate full 64-token NF2-IP pages `[p_start, p_end)` indexed via `page_table` (identity if NULL)
 * into `parts[0..n_q-1]` for `n_q` prepared queries (`pq_arr[0..n_q-1]`).
 */
int lut_kv_attention_paged_full_pages(const lut_k_page64_t * LUT_KV_RESTRICT k_pool,
                                      const lut_v_page64_t * LUT_KV_RESTRICT v_pool,
                                      const int32_t * LUT_KV_RESTRICT page_table,
                                      const float * LUT_KV_RESTRICT k_sink,
                                      int k_sink_len,
                                      const lut_kv_prepared_q_t * LUT_KV_RESTRICT pq_arr,
                                      int n_q,
                                      int p_start,
                                      int p_end,
                                      float tau_log2,
                                      lut_kv_partial_t * LUT_KV_RESTRICT parts,
                                      lut_kv_profile_t * LUT_KV_RESTRICT prof);

/* Accumulate 64-token NF1-IP 1-bit K pages `[p_start, p_end)` indexed via `page_table` (identity if NULL)
 * into `parts[0..n_q-1]` for `n_q` NF1-prepared queries (`pq_arr[0..n_q-1]`).
 */
int lut_kv_attention_paged_range_nf1(const lut_k_nf1_page64_t * LUT_KV_RESTRICT k_pool,
                                     const lut_v_page64_t * LUT_KV_RESTRICT v_pool,
                                     const int32_t * LUT_KV_RESTRICT page_table,
                                     const float * LUT_KV_RESTRICT k_sink,
                                     int k_sink_len,
                                     const lut_kv_prepared_q_t * LUT_KV_RESTRICT pq_arr,
                                     int n_q,
                                     int p_start,
                                     int p_end,
                                     int total_tokens,
                                     float tau_log2,
                                     lut_kv_partial_t * LUT_KV_RESTRICT parts,
                                     lut_kv_profile_t * LUT_KV_RESTRICT prof);

int lut_kv_attention_paged_full_pages_nf1(const lut_k_nf1_page64_t * LUT_KV_RESTRICT k_pool,
                                          const lut_v_page64_t * LUT_KV_RESTRICT v_pool,
                                          const int32_t * LUT_KV_RESTRICT page_table,
                                          const float * LUT_KV_RESTRICT k_sink,
                                          int k_sink_len,
                                          const lut_kv_prepared_q_t * LUT_KV_RESTRICT pq_arr,
                                          int n_q,
                                          int p_start,
                                          int p_end,
                                          float tau_log2,
                                          lut_kv_partial_t * LUT_KV_RESTRICT parts,
                                          lut_kv_profile_t * LUT_KV_RESTRICT prof);

/* Accumulate an unsealed raw tail (`0..128` tokens) into `parts`:
 *   - `k_tail_raw`: `[tail_len, 128]` raw unrotated FP32/FP16-rounded K
 *   - `v_tail_raw`: `[tail_len, 128]` raw unrotated FP32 V
 */
int lut_kv_attention_raw_tail(const float * LUT_KV_RESTRICT k_tail_raw,
                              const float * LUT_KV_RESTRICT v_tail_raw,
                              int tail_len,
                              const lut_kv_prepared_q_t * LUT_KV_RESTRICT pq_arr,
                              int n_q,
                              lut_kv_partial_t * LUT_KV_RESTRICT parts);

/* Merge `n_parts` Online-Softmax partials into normalized `out[128]` and optional natural-log `lse_out`. */
void lut_kv_partial_finalize(const lut_kv_partial_t * LUT_KV_RESTRICT parts,
                             int n_parts,
                             float * LUT_KV_RESTRICT out,
                             float * LUT_KV_RESTRICT lse_out);

#ifdef __cplusplus
}
#endif

#endif /* LUT_KV_ATTENTION_H */
