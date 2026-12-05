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
 * Single-Core SIMD Hybrid KV-Cache Attention (`D_HEAD = 128`)                *
 *                                                                            *
 * Implements the canonical rotation-free, search-free 3.375-bpw Fixed 4x32   *
 * KV-cache quantization and fused AVX-512 decode pipeline:                   *
 *   1. BOS Sink Protection : First `sink_tokens` (default 4, max 16) Key     *
 *                            tokens stay FP16 (centered + permuted) and are  *
 *                            excluded from offline calibration.              *
 *   2. Offline Centering   : Subtract static per-head channel mean `mu_k`    *
 *                            (exact under Softmax shift invariance; zero     *
 *                            decode overhead and zero per-group zero-point). *
 *   3. Fixed 4x32 Reorder  : Head-local static permutation `perm[128]`       *
 *                            sorted ascending by channel dynamic range       *
 *                            `max(K_c) - min(K_c)`, partitioning 128 dims    *
 *                            into 4 fixed G=32 groups (`G0..G2` clean,       *
 *                            `G3` outlier-isolated).                         *
 *   4. Zero-Search Sym-INT2: Fixed clip `c = 0.70` -> odd codes              *
 *                            `z in {-3, -1, +1, +3}` + single-pass closed-   *
 *                            form unbiased-IP / norm-preserving FP16 half-   *
 *                            scale `h* = 0.5 * (||g||^2/<g,z> + ||g||/||z||)`*
 *                            (2.50 bpw), scored via 64-tok AVX-512 T-MAC LUT.*
 *   5. BLASST + MXFP4 V    : Standard BLASST (arXiv:2512.12087, Algorithm 1 & *
 *                            Eq. 3) dynamic block sparsity (B_c = 32 with    *
 *                            exact 64-tok page V-load skip fast path,        *
 *                            lambda = min(threshold_scale_factor / L_kv, 1)) *
 *                            + `expf`-free 128-entry `vpermi2b` LUT + 100%   *
 *                            unrotated zero-search OCP MXFP4 V (4.25 bpw).   *
 * ========================================================================== */

enum {
    LUT_KV_D_HEAD       = 128,
    LUT_KV_GROUP        = 32,
    LUT_KV_PAGE_TOKENS  = 64,
    LUT_KV_DEFAULT_SINK = 4,
    LUT_KV_MAX_SINK     = 16
};

#define LUT_KV_DEFAULT_CLIP_RATIO   0.70f
#define LUT_KV_BLASST_DISABLED      0.0f  /* Exact mode (lambda = 0, tau = -inf) */
#define LUT_KV_BLASST_DEFAULT_SCALE 1.0f  /* lambda = 1.0 / L_kv (e.g. log2 = -12 @ 4K) */

/* Offline per-KV-head calibration state for Fixed 4x32 Post-RoPE K quantization. */
typedef struct {
    float   mu_k[LUT_KV_D_HEAD];      /* Per-channel mean calibrated on t >= sink_tokens       */
    uint8_t perm[LUT_KV_D_HEAD];      /* Ascending-range Fixed 4x32 gather permutation [0..127]*/
    uint8_t inv_perm[LUT_KV_D_HEAD];  /* Inverse permutation (`perm[inv_perm[c]] == c`)        */
} lut_kv_calib_t;

/* 64-token quantized Key page: 2048B codes + 512B FP16 half-scales = 2560B (2.50 bpw).
 * `codes[b][sg]` uses an even/odd byte interleave (`2*k` = tok `k`, `2*k+1` = tok `k+32`)
 * so AVX-512 unpacks 64 tokens into `uint16` via Port-0 shifts/masks with zero lane extracts.
 */
typedef struct {
    uint8_t  codes[4][8][64];       /* [b=0..3 (G=32)][sg=0..7 (g=4)][even/odd interleaved 64B]  */
    uint16_t half_scales[4][64];    /* IEEE FP16 closed-form half-scale h* per [b=0..3][t=0..63] */
} lut_k_page64_t;

/* 64-token quantized Value page: 4096B VNNI nibbles + 256B UE8M0 = 4352B (4.25 bpw). */
typedef struct {
    uint8_t qs[2][8][4][64];        /* [sub=0..1 (32 tok)][dp=0..7 (16 ch)][g4=0..3][64B VNNI]   */
    uint8_t exp[2][4][32];          /* [sub=0..1 (32 tok)][b=0..3 (32 ch)][t=0..31] UE8M0        */
} lut_v_page64_t;

/* Multi-page single-KV-head cache container for Fixed 4x32 K + Unrotated MXFP4 V. */
typedef struct {
    lut_k_page64_t *k_pages;        /* 64B-aligned array of quantized 64-token K pages           */
    lut_v_page64_t *v_pages;        /* 64B-aligned array of quantized 64-token V pages           */
    float          *k_sink;         /* 64B-aligned FP16-rounded BOS sink K [sink_tokens*128]     */
    float          *k_tail;         /* 64B-aligned FP16-rounded tail K [max_tail*128]            */
    float          *k_pending_raw;  /* Reserved staging pointer for incremental page sealing     */
    float          *v_pending_raw;  /* Reserved staging pointer for incremental page sealing     */
    float           mu_k[LUT_KV_D_HEAD];     /* Offline channel mean (original channel order)     */
    uint8_t         perm[LUT_KV_D_HEAD];     /* Fixed 4x32 gather perm (`k'[i]=k[perm[i]]-mu`)    */
    uint8_t         inv_perm[LUT_KV_D_HEAD]; /* Inverse permutation                               */
    int             has_calib;      /* 0 = zero mean + identity perm, 1 = calibrated             */
    int             sink_tokens;    /* Configured BOS sink token count (`0..LUT_KV_MAX_SINK`)    */
    int             k_sink_len;     /* Active FP16 sink tokens overriding page 0 `[0..k_sink_len)`*/
    int             num_full_k_pages;
    int             num_full_v_pages;
    int             k_tail_len;     /* Active unquantized tail K tokens                          */
    int             v_tail_len;     /* Partial V tokens (<64) packed into trailing v_pages slot  */
    int             l_kv;           /* Total cached tokens                                       */
    int             max_tokens;
    int             residual_k;     /* Recent K residual window (e.g., 0 or 128)                 */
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

/* Linux AArch64 runtime check for NEON, DotProd, and scalar/vector FP16. */
int lut_kv_has_neon_dotprod(void);

/* Calibrate offline per-head Fixed 4x32 statistics from `[n_tokens, 128]` post-RoPE K:
 *   - Excludes `[0 .. sink_tokens - 1]` when `n_tokens > sink_tokens` (falls back to all rows
 *     if `n_tokens <= sink_tokens`).
 *   - Computes per-channel mean `mu_k[c]` and dynamic range `max_t K[t,c] - min_t K[t,c]`.
 *   - Sorts channels ascending by range into `perm[128]` (4 fixed 32-channel groups).
 * Returns 0 on success, -1 on invalid arguments.
 */
int lut_kv_calibrate_fixed4x32(const float * LUT_KV_RESTRICT k_calib,
                               int n_tokens,
                               int sink_tokens,
                               lut_kv_calib_t * LUT_KV_RESTRICT calib_out);

/* Allocate and initialize a single-KV-head cache for up to `max_tokens`.
 * `sink_tokens` must be in `[0, LUT_KV_MAX_SINK]` (recommended: `LUT_KV_DEFAULT_SINK = 4`).
 */
int  lut_kv_cache_init(lut_kv_cache_t * LUT_KV_RESTRICT cache,
                       int max_tokens,
                       int sink_tokens,
                       int residual_k);
void lut_kv_cache_free(lut_kv_cache_t * LUT_KV_RESTRICT cache);

/* Install offline Fixed 4x32 calibration (`mu_k` + `perm`) on `cache` before build/decode.
 * Pass `NULL` to reset to identity permutation and zero mean.
 */
int lut_kv_cache_set_calib(lut_kv_cache_t * LUT_KV_RESTRICT cache,
                           const lut_kv_calib_t * LUT_KV_RESTRICT calib);

/* Quantize and pack `n_tokens` contiguous `[n_tokens, 128]` K and V rows into `cache`.
 *   - `mse_clip_search == 0` (recommended canonical mode): zero-search fixed clip `c = 0.70`
 *     with single-pass closed-form `unbiased_ip_np` half-scale `h*` on K, and zero-search
 *     `eb_ceil` OCP MXFP4 on V.
 *   - `mse_clip_search != 0`: optional 7-candidate K / 3-candidate V MSE search for ablations.
 */
int lut_kv_cache_build(lut_kv_cache_t * LUT_KV_RESTRICT cache,
                       const float * LUT_KV_RESTRICT k_in,
                       const float * LUT_KV_RESTRICT v_in,
                       int n_tokens,
                       int mse_clip_search);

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
 * `blasst_threshold_scale_factor`: standard BLASST / TensorRT-LLM / FlashInfer parameter `a >= 0`:
 *   - `0.0f` (`LUT_KV_BLASST_DISABLED`): exact MXFP4 Softmax (0% skip).
 *   - `> 0.0f` (e.g., `1.0f` or `0.0625f`): dynamic block pruning with `lambda = min(a / l_kv, 1)`.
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
 * Uses the exact same `blasst_threshold_scale_factor` semantics as `lut_kv_attention_decode_scalar`.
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
 *                                                                            *
 * Designed for multi-core Paged KV-Cache integration (e.g., KTransformers):  *
 *   - Zero heap allocations inside page packing and attention workers        *
 *   - Supports arbitrary physical `page_table[logical_p] -> phys_p`          *
 *   - Supports Page-0 Seeded Split-KV and incremental unsealed raw tail      *
 * ========================================================================== */

/* Precomputed T-MAC LUT + permuted base-2-scaled Q vector (reusable across splits). */
typedef struct {
    uint8_t lut_u8[4][8][16] __attribute__((aligned(64)));
    float   lut_scale_log2[4];
    float   q_perm[LUT_KV_D_HEAD] __attribute__((aligned(64)));
} lut_kv_prepared_q_t;

/* Unnormalized Online-Softmax partial state (base-2 log space) for Split-KV / Chunk merge. */
typedef struct {
    float acc[LUT_KV_D_HEAD] __attribute__((aligned(64)));
    float row_max;      /* Running max in base-2 log space (-INFINITY when empty) */
    float denominator;  /* Running sum of 2^(s - row_max)                         */
} lut_kv_partial_t;

/* Center (`k - mu_k`) and permute (`perm`) `n_rows` raw K rows into `dst` (identity if `calib == NULL`). */
void lut_kv_center_permute_rows(const float * LUT_KV_RESTRICT k_src,
                                int n_rows,
                                const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                                float * LUT_KV_RESTRICT dst);

/* Pack `count` (`1..64`) raw K rows into a single 64-token quantized Key page (`dst`).
 * `skip_prefix` (`0..count`): skip quantizing BOS sink tokens `[0..skip_prefix)` on logical page 0.
 * Zero heap allocations (thread-safe for parallel multi-page packing).
 */
int lut_kv_pack_k_page64(const float * LUT_KV_RESTRICT k_rows,
                         int count,
                         int skip_prefix,
                         const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                         int mse_clip_search,
                         lut_k_page64_t * LUT_KV_RESTRICT dst);

/* Pack `count` (`1..64`) raw V rows into a single 64-token unrotated OCP MXFP4 Value page (`dst`). */
int lut_kv_pack_v_page64(const float * LUT_KV_RESTRICT v_rows,
                         int count,
                         int mse_scale_search,
                         lut_v_page64_t * LUT_KV_RESTRICT dst);

/* Pack `n_sink` (`0..LUT_KV_MAX_SINK`) raw BOS sink K rows into FP16-rounded centered+permuted space. */
int lut_kv_pack_sink_k(const float * LUT_KV_RESTRICT k_rows,
                       int n_sink,
                       const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                       float * LUT_KV_RESTRICT k_sink_dst);

/* Prepare a query row (`[128]`) into a reusable T-MAC LUT + log2-scaled permuted Q vector. */
void lut_kv_prepare_q(const lut_kv_calib_t * LUT_KV_RESTRICT calib,
                      const float * LUT_KV_RESTRICT q_row,
                      float scale,
                      lut_kv_prepared_q_t * LUT_KV_RESTRICT pq_out);

/* Initialize an empty partial accumulator (`row_max = -INFINITY`, `denominator = 0`, `acc = 0`). */
void lut_kv_partial_init(lut_kv_partial_t * LUT_KV_RESTRICT part);

/* Two phases of the sealed-page kernel. The caller owns 64 scores and provides
 * 0..LUT_KV_MAX_SINK sink rows on logical subblock zero only. Scores include
 * this override. The returned maximum can be used for a causal prefix scan.
 * Accumulate uses the same group quantization, skip decisions and counters as
 * the fused page kernel, starting from the incoming part->row_max. */
float lut_kv_score_page64(const lut_k_page64_t *kp, const float *sink, int n_sink,
                          const lut_kv_prepared_q_t *pq, float scores[64]);
void lut_kv_accumulate_scores64(const lut_v_page64_t *vp, const float scores[64], float tau_log2,
                                lut_kv_partial_t *part, lut_kv_profile_t *prof);

/* Merge disjoint unnormalized partials into an initialized, non-aliasing result. */
void lut_kv_partial_merge(const lut_kv_partial_t *LUT_KV_RESTRICT parts, int n_parts,
                          lut_kv_partial_t *LUT_KV_RESTRICT result);

/* Accumulate full 64-token pages `[p_start, p_end)` indexed via `page_table` (identity if NULL)
 * into `parts[0..n_q-1]` for `n_q` prepared queries (`pq_arr[0..n_q-1]`).
 *   - Logical page `p == 0` overrides `[0..k_sink_len)` scores with `k_sink` if `k_sink != NULL`.
 *   - For Page-0 Seeded Split-KV: evaluate `[0, 1)` first, seed split `s` with
 *     `part_s.row_max = part0.row_max; part_s.denominator = 0; memset(part_s.acc, 0, ...)`,
 *     then call over `[p_start_s, p_end_s)`.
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

/* Accumulate an unsealed raw tail (`1..64` tokens, not yet packed into a 64-token page) into `parts`.
 *   - `k_tail_cp`: `[tail_len, 128]` centered + permuted FP32 K (via `lut_kv_center_permute_rows`).
 *   - `v_tail_raw`: `[tail_len, 128]` unrotated FP32 V.
 */
int lut_kv_attention_raw_tail(const float * LUT_KV_RESTRICT k_tail_cp,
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
