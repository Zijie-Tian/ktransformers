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
 * Implements the canonical `lutattn` (`had_score` K + unrotated MXFP4 V)     *
 * KV-cache quantization and fused SIMD decode pipeline:                      *
 *   1. Cache Cadence      : `sink_tokens = 0`, `residual_k = 128`, `G = 32`. *
 *                           Cold K flushes in complete 128-token blocks      *
 *                           (2 x 64-token pages); trailing `< 128` tokens    *
 *                           stay raw unrotated FP16.                         *
 *   2. Offline Centering  : Subtract static per-head post-RoPE channel mean  *
 *                           `mu_k[128]` (compensated in raw tail via single  *
 *                           scalar `q_mu_log2 = (q . mu_k) * scale * log2e`, *
 *                           exact under Softmax shift invariance).           *
 *   3. Signed FWHT (`had`): Model-agnostic orthogonal transform              *
 *                           `y = ((k - mu_k) * s) @ H` via O(D log D) FWHT   *
 *                           with fixed seed `314159 + D` sign vector `s`.    *
 *   4. Score-Fit INT2 K   : 4 x 32-dim groups; 3-seed (1.0/0.74/0.5) x 2-iter*
 *                           odd-grid `{-3, -1, +1, +3}` MSE code selection   *
 *                           followed by joint 4x4 Query-weighted half-scale  *
 *                           refit `(Z^T W Z) h = Z^T W y` with FP16 monotone *
 *                           guard (2.50 bpw, zero zero-point), scored via    *
 *                           64-token AVX-512 / NEON T-MAC LUT microkernel.   *
 *   5. MXFP4 V + BLASST   : 100% unrotated zero-search OCP MXFP4 V           *
 *                           (`4.25 bpw`, `R_v = 0`) + `expf`-free 128-entry  *
 *                           LUT Softmax + optional BLASST (arXiv:2512.12087) *
 *                           block pruning (disabled / Exact by default).     *
 * ========================================================================== */

enum {
    LUT_KV_D_HEAD             = 128,
    LUT_KV_GROUP              = 32,
    LUT_KV_PAGE_TOKENS        = 64,
    LUT_KV_DEFAULT_SINK       = 0,
    LUT_KV_DEFAULT_RESIDUAL_K = 128,
    LUT_KV_DEFAULT_CALIB_SKIP = 4,
    LUT_KV_MAX_SINK           = 16
};

#define LUT_KV_SCOREFIT_RIDGE       0.08f
#define LUT_KV_BLASST_DISABLED      0.0f  /* Exact mode (lambda = 0, tau = -inf) */
#define LUT_KV_BLASST_DEFAULT_SCALE 1.0f  /* lambda = 1.0 / L_kv (e.g. log2 = -12 @ 4K) */

/* Offline per-KV-head calibration state for `lutattn` (`had_score`) Post-RoPE K. */
typedef struct {
    float mu_k[LUT_KV_D_HEAD];                           /* Per-channel post-RoPE K mean            */
    float score_metric[LUT_KV_D_HEAD][LUT_KV_D_HEAD];    /* Rotated-space W = C'/mean(diag)+0.08 I  */
    int   has_score_metric;                              /* 1 = use 4x4 scorefit; 0 = MSE fallback  */
} lut_kv_calib_t;

/* 64-token quantized Key page: 2048B codes + 512B FP16 half-scales = 2560B (2.50 bpw).
 * `codes[b][sg]` uses an even/odd byte interleave (`2*k` = tok `k`, `2*k+1` = tok `k+32`)
 * so AVX-512 unpacks 64 tokens into `uint16` via Port-0 shifts/masks with zero lane extracts.
 */
typedef struct {
    uint8_t  codes[4][8][64];       /* [b=0..3 (G=32)][sg=0..7 (g=4)][even/odd interleaved 64B]  */
    uint16_t half_scales[4][64];    /* IEEE FP16 score-fitted half-scale h per [b=0..3][t=0..63] */
} lut_k_page64_t;

/* 64-token quantized Value page: 4096B VNNI nibbles + 256B UE8M0 = 4352B (4.25 bpw). */
typedef struct {
    uint8_t qs[2][8][4][64];        /* [sub=0..1 (32 tok)][dp=0..7 (16 ch)][g4=0..3][64B VNNI]   */
    uint8_t exp[2][4][32];          /* [sub=0..1 (32 tok)][b=0..3 (32 ch)][t=0..31] UE8M0        */
} lut_v_page64_t;

/* Multi-page single-KV-head cache container for `lutattn` INT2-K + Unrotated MXFP4-V. */
typedef struct {
    lut_k_page64_t *k_pages;        /* 64B-aligned array of quantized 64-token K pages           */
    lut_v_page64_t *v_pages;        /* 64B-aligned array of quantized 64-token V pages           */
    float          *k_sink;         /* 64B-aligned raw FP16-rounded sink K [sink_tokens*128]     */
    float          *k_tail;         /* 64B-aligned raw FP16-rounded tail K [max_tail*128]        */
    float          *k_pending_raw;  /* Reserved staging pointer for incremental page sealing     */
    float          *v_pending_raw;  /* Reserved staging pointer for incremental page sealing     */
    float           mu_k[LUT_KV_D_HEAD]; /* Offline channel mean (original channel order)        */
    float          *score_metric;   /* 64B-aligned [128*128] rotated score metric W (or NULL)    */
    int             has_calib;      /* 0 = zero mean, 1 = calibrated                             */
    int             has_score_metric; /* 0 = identity metric (had_mse), 1 = Q-weighted scorefit  */
    int             sink_tokens;    /* Configured sink token count (`0..LUT_KV_MAX_SINK`, def 0) */
    int             k_sink_len;     /* Active FP16 sink tokens overriding page 0 `[0..k_sink_len)`*/
    int             num_full_k_pages;
    int             num_full_v_pages;
    int             k_tail_len;     /* Active raw unrotated FP16 tail K tokens                   */
    int             v_tail_len;     /* Partial V tokens (<64) packed into trailing v_pages slot  */
    int             l_kv;           /* Total cached tokens                                       */
    int             max_tokens;
    int             residual_k;     /* K flush unit / FP16 residual window (default 128; 0=none) */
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
 *   y = ((k - mu_k) * s) @ H   (mu_k = 0 when `calib == NULL`).
 */
void lut_kv_transform_k_rows(const float * LUT_KV_RESTRICT k_src,
                             int n_rows,
                             const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                             float * LUT_KV_RESTRICT dst);

/* Initialize `calib_out` to zero mean and identity score metric (`has_score_metric = 0`). */
void lut_kv_calib_init_identity(lut_kv_calib_t * LUT_KV_RESTRICT calib_out);

/* Build `lut_kv_calib_t` directly from offline `mu_k[128]` and `q_cov[128*128] = E[Q^T Q]`.
 * Either `mu_k` or `q_cov_128x128` may be NULL (zero mean / identity metric fallback).
 * Returns 0 on success, -1 on invalid or non-finite arguments.
 */
int lut_kv_calib_from_q_cov(const float * LUT_KV_RESTRICT mu_k,
                            const float * LUT_KV_RESTRICT q_cov_128x128,
                            lut_kv_calib_t * LUT_KV_RESTRICT calib_out);

/* Calibrate offline per-head LUTAttn statistics from post-RoPE K `[n_k_tokens, 128]` and
 * optional post-RoPE Q `[n_q_tokens, 128]`:
 *   - Computes `mu_k` over `k_calib[start_t .. n_k_tokens)` where
 *     `start_t = (n_k_tokens > calib_skip_tokens) ? calib_skip_tokens : 0`.
 *   - When `q_calib != NULL && n_q_tokens > 0`, computes `C = (1/n_q) Q^T Q` and derives
 *     the rotated-space metric `W = C' / mean(diag(C')) + 0.08 I`.
 * Returns 0 on success, -1 on invalid arguments.
 */
int lut_kv_calibrate_lutattn(const float * LUT_KV_RESTRICT k_calib,
                             int n_k_tokens,
                             const float * LUT_KV_RESTRICT q_calib,
                             int n_q_tokens,
                             int calib_skip_tokens,
                             lut_kv_calib_t * LUT_KV_RESTRICT calib_out);

/* Allocate and initialize a single-KV-head cache for up to `max_tokens`.
 * Recommended defaults: `sink_tokens = LUT_KV_DEFAULT_SINK` (0),
 * `residual_k = LUT_KV_DEFAULT_RESIDUAL_K` (128).
 */
int  lut_kv_cache_init(lut_kv_cache_t * LUT_KV_RESTRICT cache,
                       int max_tokens,
                       int sink_tokens,
                       int residual_k);
void lut_kv_cache_free(lut_kv_cache_t * LUT_KV_RESTRICT cache);

/* Install offline LUTAttn calibration (`mu_k` + optional rotated `score_metric`) on `cache`.
 * Pass `NULL` to reset to zero mean and identity score metric.
 */
int lut_kv_cache_set_calib(lut_kv_cache_t * LUT_KV_RESTRICT cache,
                           const lut_kv_calib_t * LUT_KV_RESTRICT calib);

/* Quantize and pack `n_tokens` contiguous `[n_tokens, 128]` K and V rows into `cache`:
 *   - Cold K flushes complete `residual_k`-token blocks (`floor(n_tokens / residual_k) * residual_k`
 *     when `residual_k > 0` and divisible by 64, or all tokens when `residual_k == 0`) using
 *     the canonical LUTAttn (`had_score`) 3-seed + 4x4 scorefit encoder (`2.50 bpw`).
 *   - Trailing `< residual_k` K tokens stay raw unrotated FP16 in `cache->k_tail`.
 *   - All Value tokens are packed directly into unrotated OCP MXFP4 (`4.25 bpw`;
 *     `v_mse_scale_search == 0` is the canonical zero-search mode).
 */
int lut_kv_cache_build(lut_kv_cache_t * LUT_KV_RESTRICT cache,
                       const float * LUT_KV_RESTRICT k_in,
                       const float * LUT_KV_RESTRICT v_in,
                       int n_tokens,
                       int v_mse_scale_search);

/* Physical compressed footprint in bytes and effective bits per KV element. */
size_t lut_kv_cache_bytes(const lut_kv_cache_t * LUT_KV_RESTRICT cache);
double lut_kv_cache_bpw(const lut_kv_cache_t * LUT_KV_RESTRICT cache);

/* Compute the base-2 BLASST (arXiv:2512.12087, Eq. 3) block-pruning threshold:
 *   lambda   = min(threshold_scale_factor / l_kv, 1.0)
 *   tau_log2 = log2(lambda) <= 0.0
 *
 * Returns `-INFINITY` when `threshold_scale_factor == 0.0f` (Exact mode / BLASST disabled).
 * Returns `NAN` on invalid inputs (`threshold_scale_factor < 0`, non-finite, or `l_kv <= 0`).
 */
float lut_kv_blasst_log2_thresh(float threshold_scale_factor, int l_kv);

/* Portable C11 scalar reference decode for `n_q` queries (`[n_q, 128]`) sharing `cache`.
 * `blasst_threshold_scale_factor`: standard BLASST parameter `a >= 0`:
 *   - `0.0f` (`LUT_KV_BLASST_DISABLED`, recommended default): exact MXFP4 Softmax (0% skip).
 *   - `> 0.0f` (e.g., `1.0f`): dynamic block pruning with `lambda = min(a / l_kv, 1)`.
 * Returns 0 on success, -1 on invalid arguments.
 */
int lut_kv_attention_decode_scalar(const lut_kv_cache_t * LUT_KV_RESTRICT cache,
                                   const float * LUT_KV_RESTRICT q_in,
                                   int n_q,
                                   float scale,
                                   float blasst_threshold_scale_factor,
                                   float * LUT_KV_RESTRICT out,
                                   lut_kv_profile_t * LUT_KV_RESTRICT prof);

/* Single-core SIMD decode with runtime dispatch to AVX-512, NEON + DotProd, or scalar.
 * Supports MHA and GQA with queries sharing the same KV head.
 */
int lut_kv_attention_decode(const lut_kv_cache_t * LUT_KV_RESTRICT cache,
                            const float * LUT_KV_RESTRICT q_in,
                            int n_q,
                            float scale,
                            float blasst_threshold_scale_factor,
                            float * LUT_KV_RESTRICT out,
                            lut_kv_profile_t * LUT_KV_RESTRICT prof);

/* ========================================================================== *
 * Page-Level Pack & Paged / Split-KV Attention Primitives                    *
 * ========================================================================== */

/* Precomputed T-MAC LUT (from rotated q' = (q * s) H) + raw base-2-scaled Q & shift scalar. */
typedef struct {
    uint8_t lut_u8[4][8][16] __attribute__((aligned(64)));
    float   lut_scale_log2[4];
    float   q_raw_scaled[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    float   q_mu_log2;
} lut_kv_prepared_q_t;

/* Unnormalized Online-Softmax partial state (base-2 log space) for Split-KV / Chunk merge. */
typedef struct {
    float acc[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    float row_max;      /* Running max in base-2 log space (-INFINITY when empty) */
    float denominator;  /* Running sum of 2^(s - row_max)                         */
} lut_kv_partial_t;

/* Pack `count` (`1..64`) raw post-RoPE K rows into a single 64-token LUTAttn Key page (`dst`).
 * `skip_prefix` (`0..count`): optional prefix tokens left zeroed in page 0.
 * Zero heap allocations (thread-safe for parallel multi-page packing).
 */
int lut_kv_pack_k_page64(const float * LUT_KV_RESTRICT k_rows,
                         int count,
                         int skip_prefix,
                         const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                         lut_k_page64_t * LUT_KV_RESTRICT dst);

/* Pack `count` (`1..64 - start_tok`) raw post-RoPE K rows into slots `[start_tok .. start_tok + count)`
 * of `dst`. Zero-initializes `dst` when `start_tok == 0`; preserves `[0 .. start_tok)` otherwise.
 */
int lut_kv_pack_k_page64_range(const float * LUT_KV_RESTRICT k_rows,
                               int start_tok,
                               int count,
                               const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                               lut_k_page64_t * LUT_KV_RESTRICT dst);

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

/* Pack `n_sink` (`0..LUT_KV_MAX_SINK`) raw K rows into FP16-rounded raw sink buffer. */
int lut_kv_pack_sink_k(const float * LUT_KV_RESTRICT k_rows,
                       int n_sink,
                       float * LUT_KV_RESTRICT k_sink_dst);

/* Prepare a query row (`[128]`) into a reusable rotated T-MAC LUT + raw scaled Q + `q_mu_log2`. */
void lut_kv_prepare_q(const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                      const float * LUT_KV_RESTRICT q_row,
                      float scale,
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

/* Accumulate full 64-token pages `[p_start, p_end)` indexed via `page_table` (identity if NULL)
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
