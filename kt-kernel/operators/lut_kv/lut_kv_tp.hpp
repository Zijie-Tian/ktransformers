#ifndef CPUINFER_OPERATOR_LUT_KV_TP_HPP
#define CPUINFER_OPERATOR_LUT_KV_TP_HPP

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#include <stdlib.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "lut_kv_config.hpp"

namespace kt_lut_kv {

static_assert(sizeof(lut_kv_prepared_q_t) % 64 == 0, "lut_kv_prepared_q_t must be 64-byte aligned");
static_assert(sizeof(lut_kv_partial_t) % 64 == 0, "lut_kv_partial_t must be 64-byte aligned");

constexpr int kMaxDecodeSplits = 64;
constexpr int kMaxDecodeQGroup = 16;
// Multi-core aggregate L2/L3 cache holds <=4K contexts (~3.4 MiB across 8 KV heads);
// switch multi-core decode from GQA subdivision to GQA-grouped Split-KV at >=8K (128 pages).
constexpr int kMultiCoreSplitMinPages = 128;

inline void* alloc_aligned64(size_t bytes) {
  if (bytes == 0) return nullptr;
  size_t aligned_bytes = (bytes + 63u) & ~size_t(63u);
  void* ptr = nullptr;
  if (posix_memalign(&ptr, 64, aligned_bytes) != 0 || ptr == nullptr) {
    throw std::bad_alloc();
  }
  // Zero-initialize immediately on the calling NUMA thread to guarantee first-touch local pages.
  std::memset(ptr, 0, aligned_bytes);
  return ptr;
}

inline void free_aligned64(void* ptr) {
  if (ptr != nullptr) {
    free(ptr);
  }
}

inline float fp16_bits_to_f32_scalar(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
  uint32_t mant = (uint32_t)(h & 0x03FFu);
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 127 - 14;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        exp--;
      }
      mant &= 0x03FFu;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline uint16_t f32_to_fp16_bits_scalar(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFu;
  if (((bits >> 23) & 0xFFu) == 0xFFu) {
    return (uint16_t)(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
  }
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    mant |= 0x00800000u;
    uint32_t shift = (uint32_t)(14 - exp);
    uint32_t round_bit = 1u << (shift - 1);
    uint32_t sticky = mant & (round_bit - 1);
    uint32_t half_mant = mant >> shift;
    if ((mant & round_bit) && (sticky || (half_mant & 1u))) half_mant++;
    return (uint16_t)(sign | half_mant);
  }
  if (exp >= 31) {
    return (uint16_t)(sign | 0x7C00u);
  }
  uint32_t round_bit = 0x00001000u;
  uint32_t sticky = mant & 0x00000FFFu;
  uint32_t half_mant = mant >> 13;
  if ((mant & round_bit) && (sticky || (half_mant & 1u))) {
    half_mant++;
    if (half_mant == 0x0400u) {
      half_mant = 0;
      exp++;
      if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
  }
  return (uint16_t)(sign | ((uint32_t)exp << 10) | half_mant);
}

inline float bf16_bits_to_f32_scalar(uint16_t b) {
  uint32_t bits = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16_bits_scalar(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return (uint16_t)((u >> 16) | 0x0040u);
  }
  uint32_t lsb = (u >> 16) & 1u;
  uint32_t rounded = u + 0x7FFFu + lsb;
  return (uint16_t)(rounded >> 16);
}

inline void load_row128_to_f32(const void* src_base, size_t row_idx, LUTKVDtype dtype, float* dst) {
  if (dtype == LUTKVDtype::FP32) {
    const float* p = reinterpret_cast<const float*>(src_base) + row_idx * LUT_KV_D_HEAD;
    std::memcpy(dst, p, LUT_KV_D_HEAD * sizeof(float));
  } else if (dtype == LUTKVDtype::FP16) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(src_base) + row_idx * LUT_KV_D_HEAD;
#if defined(__AVX512F__) && defined(__F16C__)
    for (int i = 0; i < LUT_KV_D_HEAD; i += 16) {
      __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
      _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(vh));
    }
#elif defined(__AVX2__) && defined(__F16C__)
    for (int i = 0; i < LUT_KV_D_HEAD; i += 8) {
      __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
      _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(vh));
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (int i = 0; i < LUT_KV_D_HEAD; i += 8) {
      float16x8_t half = vreinterpretq_f16_u16(vld1q_u16(p + i));
      vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(half)));
      vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(half)));
    }
#else
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) dst[i] = fp16_bits_to_f32_scalar(p[i]);
#endif
  } else {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(src_base) + row_idx * LUT_KV_D_HEAD;
#if defined(__AVX512F__)
    for (int i = 0; i < LUT_KV_D_HEAD; i += 16) {
      __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
      __m512i vu = _mm512_slli_epi32(_mm512_cvtepu16_epi32(vb), 16);
      _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(vu));
    }
#elif defined(__AVX2__)
    for (int i = 0; i < LUT_KV_D_HEAD; i += 8) {
      __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
      __m256i vu = _mm256_slli_epi32(_mm256_cvtepu16_epi32(vb), 16);
      _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(vu));
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
      vst1q_f32(dst + i, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p + i), 16)));
    }
#else
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) dst[i] = bf16_bits_to_f32_scalar(p[i]);
#endif
  }
}

inline void store_f32_to_row128(const float* src, void* dst_base, size_t row_idx, LUTKVDtype dtype) {
  if (dtype == LUTKVDtype::FP32) {
    float* p = reinterpret_cast<float*>(dst_base) + row_idx * LUT_KV_D_HEAD;
    std::memcpy(p, src, LUT_KV_D_HEAD * sizeof(float));
  } else if (dtype == LUTKVDtype::FP16) {
    uint16_t* p = reinterpret_cast<uint16_t*>(dst_base) + row_idx * LUT_KV_D_HEAD;
#if defined(__AVX512F__) && defined(__F16C__)
    for (int i = 0; i < LUT_KV_D_HEAD; i += 16) {
      __m512 vf = _mm512_loadu_ps(src + i);
      __m256i vh = _mm512_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + i), vh);
    }
#elif defined(__AVX2__) && defined(__F16C__)
    for (int i = 0; i < LUT_KV_D_HEAD; i += 8) {
      __m256 vf = _mm256_loadu_ps(src + i);
      __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(p + i), vh);
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (int i = 0; i < LUT_KV_D_HEAD; i += 8) {
      float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
      float16x8_t half = vcvt_high_f16_f32(lo, vld1q_f32(src + i + 4));
      vst1q_u16(p + i, vreinterpretq_u16_f16(half));
    }
#else
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) p[i] = f32_to_fp16_bits_scalar(src[i]);
#endif
  } else {
    uint16_t* p = reinterpret_cast<uint16_t*>(dst_base) + row_idx * LUT_KV_D_HEAD;
#if defined(__AVX512F__)
    const __m512i v_abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i v_exp_inf = _mm512_set1_epi32(0x7F800000);
    const __m512i v_one = _mm512_set1_epi32(1);
    const __m512i v_bias = _mm512_set1_epi32(0x7FFF);
    const __m512i v_qnan_bit = _mm512_set1_epi32(0x0040);
    for (int i = 0; i < LUT_KV_D_HEAD; i += 16) {
      __m512i vu = _mm512_castps_si512(_mm512_loadu_ps(src + i));
      __mmask16 nan_mask = _mm512_cmpgt_epu32_mask(_mm512_and_si512(vu, v_abs_mask), v_exp_inf);
      __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(vu, 16), v_one);
      __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(vu, _mm512_add_epi32(v_bias, lsb)), 16);
      __m512i qnan = _mm512_or_si512(_mm512_srli_epi32(vu, 16), v_qnan_bit);
      __m512i res32 = _mm512_mask_mov_epi32(rounded, nan_mask, qnan);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + i), _mm512_cvtepi32_epi16(res32));
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    for (int i = 0; i < LUT_KV_D_HEAD; i += 4) {
      uint32x4_t bits = vreinterpretq_u32_f32(vld1q_f32(src + i));
      uint32x4_t mag = vandq_u32(bits, vdupq_n_u32(0x7fffffff));
      uint32x4_t nan = vcgtq_u32(mag, vdupq_n_u32(0x7f800000));
      uint32x4_t upper = vshrq_n_u32(bits, 16);
      uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7fff), vandq_u32(upper, vdupq_n_u32(1)));
      uint32x4_t rounded = vshrq_n_u32(vaddq_u32(bits, bias), 16);
      uint32x4_t quiet_nan = vorrq_u32(upper, vdupq_n_u32(0x40));
      vst1_u16(p + i, vmovn_u32(vbslq_u32(nan, quiet_nan, rounded)));
    }
#else
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) p[i] = f32_to_bf16_bits_scalar(src[i]);
#endif
  }
}

inline void gather_head_rows_to_f32(const void* tensor_base, int kv_head_num, int head_idx, int tok_start, int n_tok,
                                    LUTKVDtype dtype, float* dst) {
  for (int t = 0; t < n_tok; ++t) {
    size_t row = (size_t)(tok_start + t) * (size_t)kv_head_num + (size_t)head_idx;
    load_row128_to_f32(tensor_base, row, dtype, dst + (size_t)t * LUT_KV_D_HEAD);
  }
}

struct alignas(64) AlignedAtomicF32 {
  std::atomic<uint32_t> bits;
};
static_assert(std::is_trivially_destructible<AlignedAtomicF32>::value,
              "AlignedAtomicF32 must be trivially destructible");

inline float atomic_load_f32(const std::atomic<uint32_t>& a) {
  uint32_t u = a.load(std::memory_order_relaxed);
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline void atomic_store_f32(std::atomic<uint32_t>& a, float val) {
  uint32_t u;
  std::memcpy(&u, &val, sizeof(u));
  a.store(u, std::memory_order_relaxed);
}

inline void atomic_max_f32(std::atomic<uint32_t>& a, float val) {
  uint32_t cur_u = a.load(std::memory_order_relaxed);
  float cur_f;
  std::memcpy(&cur_f, &cur_u, sizeof(cur_f));
  if (!(val > cur_f)) return;
  uint32_t new_u;
  std::memcpy(&new_u, &val, sizeof(new_u));
  while (val > cur_f) {
    if (a.compare_exchange_weak(cur_u, new_u, std::memory_order_relaxed, std::memory_order_relaxed)) {
      break;
    }
    std::memcpy(&cur_f, &cur_u, sizeof(cur_f));
  }
}

// Golden-ratio coprime stride over `[0..m)` so early BLASST Split-KV waves sample uniformly
// across the full sequence and broadcast interior peaks to remaining splits via `shared_row_max`.
inline int blasst_coprime_stride(int m) {
  if (m <= 2) return 1;
  auto gcd_i = [](int a, int b) {
    while (b != 0) {
      int t = a % b;
      a = b;
      b = t;
    }
    return a;
  };
  int target = std::max(1, static_cast<int>(std::lround(static_cast<double>(m) * 0.6180339887498949)));
  for (int d = 0; d < m; ++d) {
    int c1 = target + d;
    if (c1 > 0 && c1 < m && gcd_i(c1, m) == 1) return c1;
    int c2 = target - d;
    if (c2 > 0 && c2 < m && gcd_i(c2, m) == 1) return c2;
  }
  return 1;
}

struct LUTKVProfile {
  uint64_t pages_total = 0;
  uint64_t pages_skipped = 0;
  uint64_t groups_total = 0;
  uint64_t groups_skipped = 0;
};

}  // namespace kt_lut_kv

class LUT_KV_TP {
 public:
  LUT_KV_TP(const LUTKVConfig& cfg, int tp_idx_, int tp_count_)
      : config(cfg), tp_idx(tp_idx_), tp_count(tp_count_) {
    gqa_ratio = config.q_head_num / config.kv_head_num;
    int base = config.kv_head_num / tp_count;
    int rem = config.kv_head_num % tp_count;
    local_kv_head_start = tp_idx * base + std::min(tp_idx, rem);
    local_kv_head_num = base + (tp_idx < rem ? 1 : 0);
    local_q_head_start = local_kv_head_start * gqa_ratio;
    local_q_head_num = local_kv_head_num * gqa_ratio;
    local_threads = config.pool->config.subpool_thread_count[tp_idx];
    subpages_per_page = config.page_size / LUT_KV_PAGE_TOKENS;
    max_subpages = config.max_pages * subpages_per_page;

    layer_kv_len.assign((size_t)config.layer_num, 0);

    if (local_kv_head_num <= 0) {
      return;
    }

    const size_t total_heads = (size_t)config.layer_num * (size_t)local_kv_head_num;
    const size_t total_subpages = total_heads * (size_t)max_subpages;
    const bool is_nf1 = (config.k_bits == LUT_KV_K_BITS_NF1);
    const size_t k_subpage_bytes = is_nf1 ? sizeof(lut_k_nf1_page64_t) : sizeof(lut_k_page64_t);

    if (is_nf1) {
      k_nf1_pool =
          static_cast<lut_k_nf1_page64_t*>(kt_lut_kv::alloc_aligned64(total_subpages * sizeof(lut_k_nf1_page64_t)));
    } else {
      k_pool = static_cast<lut_k_page64_t*>(kt_lut_kv::alloc_aligned64(total_subpages * sizeof(lut_k_page64_t)));
    }
    v_pool = static_cast<lut_v_page64_t*>(kt_lut_kv::alloc_aligned64(total_subpages * sizeof(lut_v_page64_t)));

    pq_decode = static_cast<lut_kv_prepared_q_t*>(
        kt_lut_kv::alloc_aligned64((size_t)local_q_head_num * sizeof(lut_kv_prepared_q_t)));
    split_parts = static_cast<lut_kv_partial_t*>(kt_lut_kv::alloc_aligned64(
        (size_t)local_q_head_num * (size_t)kt_lut_kv::kMaxDecodeSplits * sizeof(lut_kv_partial_t)));
    shared_row_max = static_cast<kt_lut_kv::AlignedAtomicF32*>(
        kt_lut_kv::alloc_aligned64((size_t)local_q_head_num * sizeof(kt_lut_kv::AlignedAtomicF32)));
    for (int i = 0; i < local_q_head_num; ++i) {
      new (&shared_row_max[i]) kt_lut_kv::AlignedAtomicF32();
      kt_lut_kv::atomic_store_f32(shared_row_max[i].bits, -INFINITY);
    }
    subpage_table_buf.assign((size_t)max_subpages, 0);

    const char* dis_int = std::getenv("LUT_KV_DISABLE_INT");
    use_int_nf2 = (!is_nf1) && !(dis_int != nullptr && dis_int[0] == '1');
    const char* env_v_sme2 = std::getenv("LUT_KV_SME2_V");
    const char* dis_v_sme2 = std::getenv("LUT_KV_DISABLE_SME2_V");
    if (use_int_nf2 && (lut_kv_has_sme2() != 0)) {
      if (dis_v_sme2 != nullptr && dis_v_sme2[0] == '1') {
        use_sme2_v_layout = false;
      } else if (env_v_sme2 != nullptr && env_v_sme2[0] != '\0') {
        use_sme2_v_layout = (env_v_sme2[0] != '0');
      } else {
        /* Enable Phase 3 zero-UZP V layout automatically whenever SME2 executes the
         * majority of KV shards (`local_threads <= 2`, or `gqa_ratio >= 12` within a single
         * 6-P-core cluster); keep canonical V layout when >= 10 out of 12 P-cores run 128-bit
         * NEON (`local_threads > 6`) so NEON co-workers pay zero extra `vzip` ops. */
        use_sme2_v_layout = (local_threads <= 2 || (gqa_ratio >= 12 && local_threads <= 6));
      }
    } else {
      use_sme2_v_layout = false;
    }

    calibs.resize(total_heads);
    has_calib.assign(total_heads, 0);
    head_k_frac.assign(total_heads, 11);
    has_k_frac.assign(total_heads, 0);
    k_frac_from_calib.assign(total_heads, 0);
    for (size_t i = 0; i < total_heads; ++i) {
      lut_kv_calib_init_identity(&calibs[i]);
    }

    allocated_bytes_ = total_subpages * (k_subpage_bytes + sizeof(lut_v_page64_t));
  }

  ~LUT_KV_TP() {
    kt_lut_kv::free_aligned64(k_pool);
    kt_lut_kv::free_aligned64(k_nf1_pool);
    kt_lut_kv::free_aligned64(v_pool);
    kt_lut_kv::free_aligned64(pq_decode);
    kt_lut_kv::free_aligned64(split_parts);
    kt_lut_kv::free_aligned64(shared_row_max);
  }

  LUT_KV_TP(const LUT_KV_TP&) = delete;
  LUT_KV_TP& operator=(const LUT_KV_TP&) = delete;

  size_t allocated_bytes() const { return allocated_bytes_; }

  void set_profile_enabled(bool enabled) { profile_enabled = enabled; }
  bool get_profile_enabled() const { return profile_enabled; }

  void reset_profile() {
    prof_pages_total.store(0, std::memory_order_relaxed);
    prof_pages_skipped.store(0, std::memory_order_relaxed);
    prof_groups_total.store(0, std::memory_order_relaxed);
    prof_groups_skipped.store(0, std::memory_order_relaxed);
  }

  kt_lut_kv::LUTKVProfile get_profile() const {
    kt_lut_kv::LUTKVProfile out;
    out.pages_total = prof_pages_total.load(std::memory_order_relaxed);
    out.pages_skipped = prof_pages_skipped.load(std::memory_order_relaxed);
    out.groups_total = prof_groups_total.load(std::memory_order_relaxed);
    out.groups_skipped = prof_groups_skipped.load(std::memory_order_relaxed);
    return out;
  }

  bool owns_kv_head(int global_hk) const {
    return global_hk >= local_kv_head_start && global_hk < local_kv_head_start + local_kv_head_num;
  }

  void set_calib(int layer_idx, int global_hk, const float* mu_k, const float* sigma_k = nullptr) {
    if (!owns_kv_head(global_hk)) return;
    int lhk = global_hk - local_kv_head_start;
    size_t h_idx = head_index(layer_idx, lhk);
    has_k_frac[h_idx] = 0;
    k_frac_from_calib[h_idx] = 0;
    if (mu_k == nullptr && sigma_k == nullptr) {
      lut_kv_calib_init_identity(&calibs[h_idx]);
      has_calib[h_idx] = 0;
      return;
    }
    if (lut_kv_calib_from_mu_sigma(mu_k, sigma_k, &calibs[h_idx]) != 0) {
      throw std::invalid_argument("LUT_KV_TP::set_calib: invalid or non-finite mu_k / sigma_k");
    }
    has_calib[h_idx] = 1;
  }

  void clear_calib_layer(int layer_idx) {
    for (int lhk = 0; lhk < local_kv_head_num; ++lhk) {
      size_t h_idx = head_index(layer_idx, lhk);
      lut_kv_calib_init_identity(&calibs[h_idx]);
      has_calib[h_idx] = 0;
      has_k_frac[h_idx] = 0;
      k_frac_from_calib[h_idx] = 0;
    }
  }

  void calibrate_layer(int layer_idx, const void* k_calib, int n_tokens, LUTKVDtype dtype,
                       int calib_skip_tokens = LUT_KV_DEFAULT_CALIB_SKIP, bool calibrate_k_frac = true) {
    if (local_kv_head_num <= 0) return;
    InNumaPool* subpool = config.pool->get_subpool(tp_idx);
    int calib_failed = 0;
    auto calib_fn = [this, layer_idx, k_calib, n_tokens, dtype, calib_skip_tokens, calibrate_k_frac,
                     &calib_failed](int lhk) {
      int global_hk = local_kv_head_start + lhk;
      std::vector<float> k_tmp((size_t)n_tokens * LUT_KV_D_HEAD);
      kt_lut_kv::gather_head_rows_to_f32(k_calib, config.kv_head_num, global_hk, 0, n_tokens, dtype, k_tmp.data());

      size_t h_idx = head_index(layer_idx, lhk);
      int rc = lut_kv_calibrate_lutattn(k_tmp.data(), n_tokens, calib_skip_tokens, &calibs[h_idx]);
      if (rc == 0) {
        if (use_int_nf2 && calibrate_k_frac) {
          int kf = 11;
          rc = lut_kv_calibrate_nf2_k_frac(k_tmp.data(), n_tokens, calib_skip_tokens, &calibs[h_idx], 1.5f, &kf);
          if (rc == 0) {
            head_k_frac[h_idx] = (int16_t)kf;
            has_k_frac[h_idx] = 1;
            k_frac_from_calib[h_idx] = 1;
          }
        } else {
          has_k_frac[h_idx] = 0;
          k_frac_from_calib[h_idx] = 0;
        }
      }
      if (rc == 0) {
        has_calib[h_idx] = 1;
      } else {
        __atomic_store_n(&calib_failed, 1, __ATOMIC_RELAXED);
      }
    };

    if (local_kv_head_num > 1 && local_threads > 1) {
      subpool->do_work_stealing_job(local_kv_head_num, calib_fn);
    } else {
      for (int lhk = 0; lhk < local_kv_head_num; ++lhk) calib_fn(lhk);
    }
    if (calib_failed) {
      throw std::invalid_argument("LUT_KV_TP::calibrate_layer: non-finite or invalid calibration inputs");
    }
  }

  void reset_layer(int layer_idx) {
    layer_kv_len[(size_t)layer_idx] = 0;
    for (int lhk = 0; lhk < local_kv_head_num; ++lhk) {
      size_t h_idx = head_index(layer_idx, lhk);
      if (!k_frac_from_calib[h_idx]) has_k_frac[h_idx] = 0;
    }
  }

  void reset_all() {
    std::fill(layer_kv_len.begin(), layer_kv_len.end(), 0);
    for (size_t i = 0; i < has_k_frac.size(); ++i) {
      if (!k_frac_from_calib[i]) has_k_frac[i] = 0;
    }
  }

  int get_layer_kv_len(int layer_idx) const { return layer_kv_len[(size_t)layer_idx]; }

  void crop_layer(int layer_idx, int new_kv_len) {
    if (new_kv_len < 0) {
      throw std::invalid_argument("LUT_KV_TP::crop_layer: new_kv_len must be >= 0");
    }
    if (new_kv_len >= layer_kv_len[(size_t)layer_idx]) return;
    layer_kv_len[(size_t)layer_idx] = new_kv_len;
  }

  void append_kv(int layer_idx, const void* k_in, const void* v_in, int q_len, const int32_t* page_table,
                 int kv_len_before, LUTKVDtype dtype) {
    if (local_kv_head_num <= 0 || q_len <= 0) return;

    const int kv_len_after = kv_len_before + q_len;
    const int n_logical_pages_after = (kv_len_after + config.page_size - 1) / config.page_size;
    if (n_logical_pages_after > config.max_pages) {
      throw std::out_of_range("LUT_KV_TP::append_kv: required pages exceed max_pages");
    }

    const int sp_first = kv_len_before / LUT_KV_PAGE_TOKENS;
    const int sp_last = (kv_len_after - 1) / LUT_KV_PAGE_TOKENS;
    const int n_spans = sp_last - sp_first + 1;

    if (page_table != nullptr) {
      const int lp_first = sp_first / subpages_per_page;
      const int lp_last = sp_last / subpages_per_page;
      for (int lp = lp_first; lp <= lp_last; ++lp) {
        (void)resolve_phys_page(page_table, lp);
      }
    }

    InNumaPool* subpool = config.pool->get_subpool(tp_idx);
    const int total_tasks = local_kv_head_num * n_spans;

    uint8_t stack_conv[256];
    std::vector<uint8_t> heap_conv;
    uint8_t* span_converted = stack_conv;
    if (use_int_nf2 && total_tasks > 256) {
      heap_conv.assign((size_t)total_tasks, 0);
      span_converted = heap_conv.data();
    }
    uint16_t stack_peak[64] = {0};
    std::vector<uint16_t> heap_peak;
    uint16_t* head_peak_fp16 = stack_peak;
    if (use_int_nf2 && local_kv_head_num > 64) {
      heap_peak.assign((size_t)local_kv_head_num, 0);
      head_peak_fp16 = heap_peak.data();
    }
    int scale_err = 0;
    bool any_uninit_k_frac = false;
    if (use_int_nf2) {
      for (int lhk = 0; lhk < local_kv_head_num; ++lhk) {
        size_t h_idx = head_index(layer_idx, lhk);
        if (!has_k_frac[h_idx]) {
          if (kv_len_before == 0) {
            any_uninit_k_frac = true;
          } else {
            has_k_frac[h_idx] = 1;
          }
        }
      }
    }

    auto pack_task = [this, layer_idx, k_in, v_in, page_table, kv_len_before, kv_len_after, sp_first, dtype,
                      span_converted, head_peak_fp16, &scale_err](int tid) {
      const int span_idx = tid / local_kv_head_num;
      const int lhk = tid % local_kv_head_num;
      const int global_hk = local_kv_head_start + lhk;
      const int sp = sp_first + span_idx;
      const int seg_start = std::max(kv_len_before, sp * LUT_KV_PAGE_TOKENS);
      const int seg_end = std::min(kv_len_after, (sp + 1) * LUT_KV_PAGE_TOKENS);
      const int start_tok = seg_start - sp * LUT_KV_PAGE_TOKENS;
      const int cnt = seg_end - seg_start;
      const int in_off = seg_start - kv_len_before;

      const int lp = sp / subpages_per_page;
      const int sub_off = sp % subpages_per_page;
      const int phys_lp = page_table ? page_table[lp] : lp;
      const int phys_sp = phys_lp * subpages_per_page + sub_off;

      const size_t h_idx = head_index(layer_idx, lhk);
      const lut_kv_calib_t* cp = calib_ptr(h_idx);

      alignas(64) float page_buf[LUT_KV_PAGE_TOKENS * LUT_KV_D_HEAD];
      kt_lut_kv::gather_head_rows_to_f32(k_in, config.kv_head_num, global_hk, in_off, cnt, dtype, page_buf);
      pack_k_subpage_range(h_idx, phys_sp, page_buf, start_tok, cnt, cp);
      if (use_int_nf2) {
        if (has_k_frac[h_idx]) {
          uint16_t local_pk = 0;
          int crc = lut_kv_convert_k_page64_scales_range(
              k_page_ptr(h_idx, phys_sp), start_tok, cnt, head_k_frac[h_idx], &local_pk);
          if (__builtin_expect(crc == 0, 1)) {
            span_converted[tid] = 1;
          } else if (crc == 1) {
            span_converted[tid] = 0;
            uint16_t prev = __atomic_load_n(&head_peak_fp16[lhk], __ATOMIC_RELAXED);
            while (local_pk > prev &&
                   !__atomic_compare_exchange_n(&head_peak_fp16[lhk], &prev, local_pk, true,
                                                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            }
          } else {
            __atomic_store_n(&scale_err, 1, __ATOMIC_RELAXED);
          }
        } else {
          span_converted[tid] = 0;
          uint16_t local_pk = lut_kv_max_k_page64_fp16_scales_range(k_page_ptr(h_idx, phys_sp), start_tok, cnt);
          if (local_pk >= 0x7c00u) {
            __atomic_store_n(&scale_err, 1, __ATOMIC_RELAXED);
          } else {
            uint16_t prev = __atomic_load_n(&head_peak_fp16[lhk], __ATOMIC_RELAXED);
            while (local_pk > prev &&
                   !__atomic_compare_exchange_n(&head_peak_fp16[lhk], &prev, local_pk, true,
                                                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            }
          }
        }
      }

      kt_lut_kv::gather_head_rows_to_f32(v_in, config.kv_head_num, global_hk, in_off, cnt, dtype, page_buf);
      if (use_sme2_v_layout) {
        lut_kv_pack_v_page64_sme2_range(page_buf, start_tok, cnt, 0, v_page_ptr(h_idx, phys_sp));
      } else {
        lut_kv_pack_v_page64_range(page_buf, start_tok, cnt, 0, v_page_ptr(h_idx, phys_sp));
      }
    };

    if (total_tasks > 1 && local_threads > 1) {
      subpool->do_work_stealing_job(total_tasks, pack_task);
    } else {
      for (int t = 0; t < total_tasks; ++t) pack_task(t);
    }

    if (use_int_nf2) {
      if (scale_err) {
        throw std::domain_error("LUT_KV_TP::append_kv: non-finite NF2 K scale");
      }
      if (any_uninit_k_frac) {
        const float hr = (q_len >= 256) ? 1.5f : 2.0f;
        for (int lhk = 0; lhk < local_kv_head_num; ++lhk) {
          size_t h_idx = head_index(layer_idx, lhk);
          if (!has_k_frac[h_idx]) {
            int kf = lut_kv_choose_nf2_k_frac_from_fp16(head_peak_fp16[lhk], hr);
            if (kf < -1) {
              throw std::domain_error("LUT_KV_TP::append_kv: non-finite NF2 K scale during initial calibration");
            }
            head_k_frac[h_idx] = (int16_t)kf;
            has_k_frac[h_idx] = 1;
            head_peak_fp16[lhk] = 0;
          }
        }
        auto init_conv_task = [this, layer_idx, page_table, kv_len_before, kv_len_after, sp_first,
                               span_converted, head_peak_fp16, &scale_err](int tid) {
          if (span_converted[tid]) return;
          const int span_idx = tid / local_kv_head_num;
          const int lhk = tid % local_kv_head_num;
          if (head_peak_fp16[lhk] != 0) return;
          const int sp = sp_first + span_idx;
          const int seg_start = std::max(kv_len_before, sp * LUT_KV_PAGE_TOKENS);
          const int seg_end = std::min(kv_len_after, (sp + 1) * LUT_KV_PAGE_TOKENS);
          const int start_tok = seg_start - sp * LUT_KV_PAGE_TOKENS;
          const int cnt = seg_end - seg_start;
          const int lp = sp / subpages_per_page;
          const int sub_off = sp % subpages_per_page;
          const int phys_lp = page_table ? page_table[lp] : lp;
          const int phys_sp = phys_lp * subpages_per_page + sub_off;
          const size_t h_idx = head_index(layer_idx, lhk);
          if (lut_kv_convert_k_page64_scales_range(k_page_ptr(h_idx, phys_sp), start_tok, cnt, head_k_frac[h_idx],
                                                   nullptr) != 0) {
            __atomic_store_n(&scale_err, 1, __ATOMIC_RELAXED);
          } else {
            span_converted[tid] = 1;
          }
        };
        if (total_tasks > 1 && local_threads > 1) {
          subpool->do_work_stealing_job(total_tasks, init_conv_task);
        } else {
          for (int t = 0; t < total_tasks; ++t) init_conv_task(t);
        }
        if (scale_err) {
          throw std::domain_error("LUT_KV_TP::append_kv: initial NF2 fixed-scale conversion failed");
        }
      }

      for (int lhk = 0; lhk < local_kv_head_num; ++lhk) {
        if (__builtin_expect(head_peak_fp16[lhk] == 0, 1)) continue;
        size_t h_idx = head_index(layer_idx, lhk);
        int old_kf = head_k_frac[h_idx];
        int new_kf = lut_kv_choose_nf2_k_frac_from_fp16(head_peak_fp16[lhk], 2.0f);
        if (new_kf < -1) {
          throw std::domain_error("LUT_KV_TP::append_kv: non-finite outlier NF2 K scale");
        }
        if (new_kf >= old_kf) new_kf = std::max(-1, old_kf - 1);
        const int dk = old_kf - new_kf;
        if (dk > 0) {
          for (int sp = 0; sp * LUT_KV_PAGE_TOKENS < kv_len_before; ++sp) {
            const int prev_cnt = std::min((int)LUT_KV_PAGE_TOKENS, kv_len_before - sp * LUT_KV_PAGE_TOKENS);
            const int lp = sp / subpages_per_page;
            const int sub_off = sp % subpages_per_page;
            const int phys_lp = page_table ? page_table[lp] : lp;
            const int phys_sp = phys_lp * subpages_per_page + sub_off;
            lut_kv_rshift_k_page64_fixed_scales_range(k_page_ptr(h_idx, phys_sp), 0, prev_cnt, dk);
          }
        }
        for (int span_idx = 0; span_idx < n_spans; ++span_idx) {
          const int tid = span_idx * local_kv_head_num + lhk;
          const int sp = sp_first + span_idx;
          const int seg_start = std::max(kv_len_before, sp * LUT_KV_PAGE_TOKENS);
          const int seg_end = std::min(kv_len_after, (sp + 1) * LUT_KV_PAGE_TOKENS);
          const int start_tok = seg_start - sp * LUT_KV_PAGE_TOKENS;
          const int cnt = seg_end - seg_start;
          const int lp = sp / subpages_per_page;
          const int sub_off = sp % subpages_per_page;
          const int phys_lp = page_table ? page_table[lp] : lp;
          const int phys_sp = phys_lp * subpages_per_page + sub_off;
          if (span_converted[tid]) {
            if (dk > 0) {
              lut_kv_rshift_k_page64_fixed_scales_range(k_page_ptr(h_idx, phys_sp), start_tok, cnt, dk);
            }
          } else {
            if (lut_kv_convert_k_page64_scales_range(k_page_ptr(h_idx, phys_sp), start_tok, cnt, new_kf, nullptr) !=
                0) {
              throw std::domain_error("LUT_KV_TP::append_kv: outlier NF2 fixed-scale conversion failed");
            }
          }
        }
        head_k_frac[h_idx] = (int16_t)new_kf;
      }
    }

    layer_kv_len[(size_t)layer_idx] = kv_len_after;
  }

  void append_and_forward(int layer_idx, const void* q_in, const void* k_in, const void* v_in, void* out,
                          float* attn_lse, int q_len, const int32_t* page_table, int kv_len_before, float scale,
                          float blasst_a, LUTKVDtype dtype) {
    append_kv(layer_idx, k_in, v_in, q_len, page_table, kv_len_before, dtype);
    forward(layer_idx, q_in, out, attn_lse, q_len, page_table, kv_len_before + q_len, scale, blasst_a, dtype);
  }

  void forward(int layer_idx, const void* q_in, void* out, float* attn_lse, int q_len, const int32_t* page_table,
               int kv_len, float scale, float blasst_a, LUTKVDtype dtype) {
    if (local_q_head_num <= 0 || q_len <= 0 || kv_len <= 0) return;

    const int n_logical_pages = (kv_len + config.page_size - 1) / config.page_size;
    if (n_logical_pages > config.max_pages) {
      throw std::out_of_range("LUT_KV_TP::forward: kv_len pages exceed max_pages");
    }
    const int n_subpages = (kv_len + LUT_KV_PAGE_TOKENS - 1) / LUT_KV_PAGE_TOKENS;
    const int32_t* sp_table = prepare_subpage_table(page_table, n_logical_pages, n_subpages);

    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt((float)LUT_KV_D_HEAD));
    const float eff_blasst_a = (blasst_a >= 0.0f) ? blasst_a : config.blasst_a;
    const bool use_blasst = (eff_blasst_a > 0.0f);
    const float tau_log2 = lut_kv_blasst_log2_thresh(eff_blasst_a, kv_len);

    if (q_len == 1) {
      forward_decode(layer_idx, q_in, out, attn_lse, sp_table, n_subpages, kv_len, eff_scale, use_blasst, tau_log2,
                     dtype);
    } else {
      forward_multi_q(layer_idx, q_in, out, attn_lse, q_len, sp_table, n_subpages, kv_len, eff_scale, tau_log2, dtype);
    }
  }

 private:
  size_t head_index(int layer_idx, int lhk) const {
    return (size_t)layer_idx * (size_t)local_kv_head_num + (size_t)lhk;
  }

  const lut_kv_calib_t* calib_ptr(size_t h_idx) const { return has_calib[h_idx] ? &calibs[h_idx] : nullptr; }

  lut_k_page64_t* k_page_base(size_t h_idx) const { return k_pool + h_idx * (size_t)max_subpages; }
  lut_k_nf1_page64_t* k_nf1_page_base(size_t h_idx) const { return k_nf1_pool + h_idx * (size_t)max_subpages; }
  lut_v_page64_t* v_page_base(size_t h_idx) const { return v_pool + h_idx * (size_t)max_subpages; }
  lut_k_page64_t* k_page_ptr(size_t h_idx, int phys_sp) const { return k_page_base(h_idx) + (size_t)phys_sp; }
  lut_k_nf1_page64_t* k_nf1_page_ptr(size_t h_idx, int phys_sp) const {
    return k_nf1_page_base(h_idx) + (size_t)phys_sp;
  }
  lut_v_page64_t* v_page_ptr(size_t h_idx, int phys_sp) const { return v_page_base(h_idx) + (size_t)phys_sp; }

  void pack_k_subpage_range(size_t h_idx, int phys_sp, const float* page_buf, int start_tok, int cnt,
                            const lut_kv_calib_t* cp) {
    if (config.k_bits == LUT_KV_K_BITS_NF1) {
      lut_kv_pack_k_nf1_page64_range(page_buf, start_tok, cnt, cp, k_nf1_page_ptr(h_idx, phys_sp));
    } else {
      lut_kv_pack_k_page64_range(page_buf, start_tok, cnt, cp, k_page_ptr(h_idx, phys_sp));
    }
  }

  void prepare_q_head(size_t h_idx, const lut_kv_calib_t* cp, const float* q_ptr, float scale,
                      lut_kv_prepared_q_t* pq) const {
    if (use_int_nf2) {
      if (lut_kv_prepare_q_nf2_i32(cp, q_ptr, scale, head_k_frac[h_idx], pq) != 0) {
        throw std::domain_error("LUT_KV_TP::prepare_q_head: non-finite or out-of-range query");
      }
      pq->v_sme2_layout = use_sme2_v_layout ? 1u : 0u;
    } else {
      lut_kv_prepare_q_kbits(cp, q_ptr, scale, config.k_bits, pq);
    }
  }

  void attend_paged_range(size_t h_idx, const int32_t* sp_table, const lut_kv_prepared_q_t* pq_arr, int n_q,
                          int p_start, int p_end, int kv_len, float tau_log2, lut_kv_partial_t* parts,
                          lut_kv_profile_t* prof_ptr) const {
    if (config.k_bits == LUT_KV_K_BITS_NF1) {
      lut_kv_attention_paged_range_nf1(k_nf1_page_base(h_idx), v_page_base(h_idx), sp_table, nullptr, 0, pq_arr, n_q,
                                       p_start, p_end, kv_len, tau_log2, parts, prof_ptr);
    } else {
      lut_kv_attention_paged_range(k_page_base(h_idx), v_page_base(h_idx), sp_table, nullptr, 0, pq_arr, n_q, p_start,
                                   p_end, kv_len, tau_log2, parts, prof_ptr);
    }
  }

  int resolve_phys_page(const int32_t* page_table, int logical_p) const {
    int phys_p = page_table ? page_table[logical_p] : logical_p;
    if (phys_p < 0 || phys_p >= config.max_pages) {
      throw std::out_of_range("LUT_KV_TP: physical page index out of bounds (" + std::to_string(phys_p) +
                              ", max_pages=" + std::to_string(config.max_pages) + ")");
    }
    return phys_p;
  }

  const int32_t* prepare_subpage_table(const int32_t* page_table, int n_logical_pages, int n_subpages) {
    if (page_table == nullptr) return nullptr;
    bool is_identity = true;
    for (int lp = 0; lp < n_logical_pages; ++lp) {
      const int phys_lp = resolve_phys_page(page_table, lp);
      if (phys_lp != lp) is_identity = false;
      const int sp_base = lp * subpages_per_page;
      const int phys_sp_base = phys_lp * subpages_per_page;
      for (int s = 0; s < subpages_per_page && sp_base + s < n_subpages; ++s) {
        subpage_table_buf[(size_t)(sp_base + s)] = (int32_t)(phys_sp_base + s);
      }
    }
    return is_identity ? nullptr : subpage_table_buf.data();
  }

  // Restore exact uncentered natural-log LSE (`log sum exp(q·k*scale)`) when K was centered by `mu_k`.
  static float q_mu_lse_shift(const lut_kv_calib_t* cp, const float* q_f32, float scale) {
    if (cp == nullptr) return 0.0f;
    double dot = 0.0;
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
      dot += (double)q_f32[i] * (double)cp->mu_k[i];
    }
    return (float)(dot * (double)scale);
  }

  struct DecodePlan {
    int q_group;
    int n_splits;
  };

  int max_valid_q_group() const {
    const int limit = std::min(gqa_ratio, kt_lut_kv::kMaxDecodeQGroup);
    for (int g = limit; g >= 1; --g) {
      if (gqa_ratio % g == 0) return g;
    }
    return 1;
  }

  double calc_wave_util(int tasks) const {
    if (tasks <= 0 || local_threads <= 0) return 1.0;
    const int waves = (tasks + local_threads - 1) / local_threads;
    return (double)tasks / (double)(waves * local_threads);
  }

  DecodePlan choose_decode_plan(int n_full, bool use_blasst) const {
    const int g_max = max_valid_q_group();
    if (local_q_head_num <= 0 || local_threads <= 1) {
      return {g_max, 1};
    }

    // In multi-thread work-stealing, having multiple waves of tasks absorbs worker wakeup
    // jitter and caller-core overlap (4 waves for <=1K sub-150us calls, 2 waves otherwise).
    const int min_mt_tasks = (n_full <= 16 ? 4 : 2) * local_threads;
    const int base_groups = local_q_head_num / g_max;
    const double base_util = calc_wave_util(base_groups);

    // Design 1 (Long sequence >= 8K tokens / 128 subpages where KV exceeds multi-core L2/L3):
    // keep the full GQA group fused in L1d (`q_group = g_max`) for BOTH Exact and BLASST so each
    // KV subpage is streamed from DRAM at most once across sibling Q heads, and split along KV
    // subpages instead. BLASST targets finer work-stealing waves (`4x-16x local_threads`) so
    // dynamic work-stealing smoothly load-balances sparse vs dense heads/slices and OS jitter.
    if (config.enable_split_kv && n_full >= kt_lut_kv::kMultiCoreSplitMinPages) {
      const int target_waves =
          !use_blasst ? (n_full >= 8192 ? 8 : (n_full >= 2048 ? 4 : 2))
                      : (n_full >= 8192 ? 16 : (n_full >= 4096 ? 12 : (n_full >= 2048 ? 8 : (n_full >= 1024 ? 6 : 4))));
      const int target_tasks = target_waves * local_threads;

      if (!use_blasst && base_groups >= target_tasks && base_util >= 0.95) {
        return {g_max, 1};
      }

      const int seed_pages = (use_blasst && n_full >= 2) ? 2 : 0;
      const int usable_pages = std::max(1, n_full - seed_pages);
      const int min_pages_per_split = use_blasst ? 16 : 8;
      const int max_s = std::min(kt_lut_kv::kMaxDecodeSplits, std::max(1, usable_pages / min_pages_per_split));
      if (max_s >= 2) {
        int best_s = 1;
        double best_score = (!use_blasst && base_groups >= target_tasks) ? base_util : -1.0;
        for (int s = 2; s <= max_s; ++s) {
          const int tasks = base_groups * s;
          const double u = calc_wave_util(tasks);
          const double score = (tasks >= target_tasks) ? u : ((tasks >= min_mt_tasks) ? (u - 0.08) : (u - 0.25));
          if (score > best_score + 1e-6) {
            best_score = score;
            best_s = s;
            if (tasks >= target_tasks && u >= 0.98) break;
          }
        }
        if (best_s > 1 && (use_blasst || base_groups < min_mt_tasks || (best_score - base_util) >= 0.10)) {
          return {g_max, best_s};
        }
      }
    }

    if (base_groups >= min_mt_tasks && base_util >= 0.95) {
      return {g_max, 1};
    }

    // Design 2 (Short/medium sequence < 8K tokens where KV fits in multi-core L2/L3, or when
    // Split-KV is disabled): keep n_splits = 1 and subdivide q_group along GQA divisors until
    // tasks >= min_mt_tasks with high wave utilization.
    int best_g = g_max;
    double best_score = (base_groups >= min_mt_tasks) ? base_util : (base_util - 0.25);
    for (int g = g_max - 1; g >= 1; --g) {
      if (gqa_ratio % g != 0) continue;
      const int tasks = local_q_head_num / g;
      const double u = calc_wave_util(tasks);
      const double score = (tasks >= min_mt_tasks) ? u : (u - 0.25);
      if (score > best_score + 0.02) {
        best_score = score;
        best_g = g;
        if (tasks >= min_mt_tasks && u >= 0.98) break;
      }
    }
    return {best_g, 1};
  }

  void forward_decode(int layer_idx, const void* q_in, void* out, float* attn_lse, const int32_t* sp_table,
                      int n_subpages, int kv_len, float scale, bool use_blasst, float tau_log2, LUTKVDtype dtype) {
    InNumaPool* subpool = config.pool->get_subpool(tp_idx);
    const DecodePlan plan = choose_decode_plan(n_subpages, use_blasst);
    const int q_group = plan.q_group;
    const int n_splits = plan.n_splits;

    if (n_splits == 1) {
      const int n_groups = local_q_head_num / q_group;
      auto group_task = [this, layer_idx, q_in, out, attn_lse, sp_table, n_subpages, kv_len, scale, tau_log2, q_group,
                         dtype](int gid) {
        const int lhq0 = gid * q_group;
        const int lhk = lhq0 / gqa_ratio;
        const size_t h_idx = head_index(layer_idx, lhk);
        const lut_kv_calib_t* cp = calib_ptr(h_idx);

        alignas(64) lut_kv_partial_t parts[kt_lut_kv::kMaxDecodeQGroup];
        float lse_shifts[kt_lut_kv::kMaxDecodeQGroup];
        alignas(64) float q_f32[LUT_KV_D_HEAD];

        lut_kv_prepared_q_t* pq_base = &pq_decode[lhq0];
        for (int g = 0; g < q_group; ++g) {
          const int global_hq = local_q_head_start + lhq0 + g;
          const float* q_ptr;
          if (dtype == LUTKVDtype::FP32) {
            q_ptr = reinterpret_cast<const float*>(q_in) + (size_t)global_hq * LUT_KV_D_HEAD;
          } else {
            kt_lut_kv::load_row128_to_f32(q_in, (size_t)global_hq, dtype, q_f32);
            q_ptr = q_f32;
          }
          prepare_q_head(h_idx, cp, q_ptr, scale, &pq_base[g]);
          lut_kv_partial_init(&parts[g]);
          lse_shifts[g] = (attn_lse != nullptr) ? q_mu_lse_shift(cp, q_ptr, scale) : 0.0f;
        }

        if (n_subpages > 0) {
          lut_kv_profile_t local_prof{};
          lut_kv_profile_t* prof_ptr = profile_enabled ? &local_prof : nullptr;
          attend_paged_range(h_idx, sp_table, pq_base, q_group, 0, n_subpages, kv_len, tau_log2, parts, prof_ptr);
          if (prof_ptr) record_profile(local_prof);
        }

        for (int g = 0; g < q_group; ++g) {
          const int global_hq = local_q_head_start + lhq0 + g;
          float* lse_ptr = attn_lse ? (attn_lse + global_hq) : nullptr;
          if (dtype == LUTKVDtype::FP32) {
            float* out_ptr = reinterpret_cast<float*>(out) + (size_t)global_hq * LUT_KV_D_HEAD;
            lut_kv_partial_finalize(&parts[g], 1, out_ptr, lse_ptr);
          } else {
            alignas(64) float out_f32[LUT_KV_D_HEAD];
            lut_kv_partial_finalize(&parts[g], 1, out_f32, lse_ptr);
            kt_lut_kv::store_f32_to_row128(out_f32, out, (size_t)global_hq, dtype);
          }
          if (lse_ptr != nullptr) {
            *lse_ptr += lse_shifts[g];
          }
        }
      };

      if (n_groups > 1 && local_threads > 1) {
        subpool->do_work_stealing_job(n_groups, group_task);
      } else {
        for (int gid = 0; gid < n_groups; ++gid) group_task(gid);
      }
      return;
    }

    // Multi-split Decode (`n_splits >= 2`).
    if (!use_blasst) {
      // Exact mode: single dispatch over `n_groups * n_splits` GQA-grouped KV slices.
      const int n_groups = local_q_head_num / q_group;
      const int grouped_tasks = n_groups * n_splits;

      for (int lhq = 0; lhq < local_q_head_num; ++lhq) {
        const int global_hq = local_q_head_start + lhq;
        const int lhk = lhq / gqa_ratio;
        const size_t h_idx = head_index(layer_idx, lhk);
        alignas(64) float q_f32[LUT_KV_D_HEAD];
        const float* q_ptr;
        if (dtype == LUTKVDtype::FP32) {
          q_ptr = reinterpret_cast<const float*>(q_in) + (size_t)global_hq * LUT_KV_D_HEAD;
        } else {
          kt_lut_kv::load_row128_to_f32(q_in, (size_t)global_hq, dtype, q_f32);
          q_ptr = q_f32;
        }
        prepare_q_head(h_idx, calib_ptr(h_idx), q_ptr, scale, &pq_decode[lhq]);
      }

      subpool->do_work_stealing_job(
          grouped_tasks,
          [this, layer_idx, sp_table, n_subpages, kv_len, tau_log2, q_group, n_groups, n_splits](int task_id) {
            const int s = task_id / n_groups;
            const int gid = task_id % n_groups;
            const int lhq0 = gid * q_group;
            const int lhk = lhq0 / gqa_ratio;
            const size_t h_idx = head_index(layer_idx, lhk);

            const int p_start = (n_subpages * s) / n_splits;
            const int p_end = (n_subpages * (s + 1)) / n_splits;

            alignas(64) lut_kv_partial_t local_parts[kt_lut_kv::kMaxDecodeQGroup];
            for (int g = 0; g < q_group; ++g) {
              lut_kv_partial_init(&local_parts[g]);
            }
            if (p_end > p_start) {
              lut_kv_profile_t local_prof{};
              lut_kv_profile_t* prof_ptr = profile_enabled ? &local_prof : nullptr;
              attend_paged_range(h_idx, sp_table, &pq_decode[lhq0], q_group, p_start, p_end, kv_len, tau_log2,
                                 local_parts, prof_ptr);
              if (prof_ptr) record_profile(local_prof);
            }
            for (int g = 0; g < q_group; ++g) {
              split_parts[(size_t)(lhq0 + g) * (size_t)n_splits + (size_t)s] = local_parts[g];
            }
          });
    } else {
      const int n_groups = local_q_head_num / q_group;
      const int total_tasks = n_groups * n_splits;
      // BLASST mode: Grouped Dual-Boundary Seeded Split-KV with dynamic shared `row_max`
      // propagation across coprime-strided split waves.
      // Step 1: Prepare Q + evaluate both logical subpage 0 (BOS sink) and subpage `n_subpages - 1`
      // (most recent local window) per GQA group to seed `shared_row_max[lhq]`.
      auto seed_task = [this, layer_idx, q_in, sp_table, n_subpages, kv_len, scale, tau_log2, n_splits, q_group,
                        dtype](int gid) {
        const int lhq0 = gid * q_group;
        const int lhk = lhq0 / gqa_ratio;
        const size_t h_idx = head_index(layer_idx, lhk);
        const lut_kv_calib_t* cp = calib_ptr(h_idx);

        alignas(64) lut_kv_partial_t local_parts[kt_lut_kv::kMaxDecodeQGroup];
        alignas(64) float q_f32[LUT_KV_D_HEAD];

        for (int g = 0; g < q_group; ++g) {
          const int lhq = lhq0 + g;
          const int global_hq = local_q_head_start + lhq;
          const float* q_ptr;
          if (dtype == LUTKVDtype::FP32) {
            q_ptr = reinterpret_cast<const float*>(q_in) + (size_t)global_hq * LUT_KV_D_HEAD;
          } else {
            kt_lut_kv::load_row128_to_f32(q_in, (size_t)global_hq, dtype, q_f32);
            q_ptr = q_f32;
          }
          prepare_q_head(h_idx, cp, q_ptr, scale, &pq_decode[lhq]);
          lut_kv_partial_init(&local_parts[g]);
        }

        lut_kv_profile_t local_prof{};
        lut_kv_profile_t* prof_ptr = profile_enabled ? &local_prof : nullptr;
        attend_paged_range(h_idx, sp_table, &pq_decode[lhq0], q_group, 0, 1, kv_len, tau_log2, local_parts, prof_ptr);
        if (n_subpages >= 2) {
          lut_kv_profile_t local_prof2{};
          attend_paged_range(h_idx, sp_table, &pq_decode[lhq0], q_group, n_subpages - 1, n_subpages, kv_len, tau_log2,
                             local_parts, profile_enabled ? &local_prof2 : nullptr);
          if (prof_ptr) {
            local_prof.pages_total += local_prof2.pages_total;
            local_prof.pages_skipped += local_prof2.pages_skipped;
            local_prof.groups_total += local_prof2.groups_total;
            local_prof.groups_skipped += local_prof2.groups_skipped;
          }
        }
        if (prof_ptr) record_profile(local_prof);
        for (int g = 0; g < q_group; ++g) {
          const int lhq = lhq0 + g;
          split_parts[(size_t)lhq * (size_t)n_splits] = local_parts[g];
          kt_lut_kv::atomic_store_f32(shared_row_max[lhq].bits, local_parts[g].row_max);
        }
      };

      if (n_groups > 1 && local_threads > 1) {
        subpool->do_work_stealing_job(n_groups, seed_task);
      } else {
        for (int gid = 0; gid < n_groups; ++gid) seed_task(gid);
      }

      // Step 2: Partition remaining interior subpages `[1 .. n_subpages - 1)` across `n_splits` splits
      // dispatched in golden-ratio coprime order so early waves probe across the full sequence and
      // lock-free publish any interior peak via `shared_row_max` to all subsequent splits.
      const int rem_pages = (n_subpages >= 2) ? (n_subpages - 2) : 0;
      const int split_stride = kt_lut_kv::blasst_coprime_stride(n_splits - 1);
      subpool->do_work_stealing_job(
          total_tasks,
          [this, layer_idx, sp_table, rem_pages, kv_len, tau_log2, n_splits, split_stride, q_group,
           n_groups](int task_id) {
            const int s_ord = task_id / n_groups;
            const int s = (s_ord == 0) ? 0 : (1 + ((s_ord - 1) * split_stride) % (n_splits - 1));
            const int gid = task_id % n_groups;
            const int lhq0 = gid * q_group;
            const int lhk = lhq0 / gqa_ratio;
            const size_t h_idx = head_index(layer_idx, lhk);

            const int p_start = 1 + (rem_pages * s) / n_splits;
            const int p_end = 1 + (rem_pages * (s + 1)) / n_splits;

            alignas(64) lut_kv_partial_t local_parts[kt_lut_kv::kMaxDecodeQGroup];
            for (int g = 0; g < q_group; ++g) {
              const int lhq = lhq0 + g;
              if (s == 0) {
                local_parts[g] = split_parts[(size_t)lhq * (size_t)n_splits];
              } else {
                std::memset(local_parts[g].acc, 0, sizeof(local_parts[g].acc));
                local_parts[g].row_max = kt_lut_kv::atomic_load_f32(shared_row_max[lhq].bits);
                local_parts[g].denominator = 0.0f;
              }
            }
            if (p_end > p_start) {
              lut_kv_profile_t local_prof{};
              lut_kv_profile_t* prof_ptr = profile_enabled ? &local_prof : nullptr;
              attend_paged_range(h_idx, sp_table, &pq_decode[lhq0], q_group, p_start, p_end, kv_len, tau_log2,
                                 local_parts, prof_ptr);
              if (prof_ptr) record_profile(local_prof);
            }
            for (int g = 0; g < q_group; ++g) {
              const int lhq = lhq0 + g;
              kt_lut_kv::atomic_max_f32(shared_row_max[lhq].bits, local_parts[g].row_max);
              split_parts[(size_t)lhq * (size_t)n_splits + (size_t)s] = local_parts[g];
            }
          });
    }

    // Step 3: Merge `n_splits` partials per head inline on the NUMA shard master thread.
    for (int lhq = 0; lhq < local_q_head_num; ++lhq) {
      const int global_hq = local_q_head_start + lhq;
      const int lhk = lhq / gqa_ratio;
      const size_t h_idx = head_index(layer_idx, lhk);
      const lut_kv_partial_t* head_parts = &split_parts[(size_t)lhq * (size_t)n_splits];
      float* lse_ptr = attn_lse ? (attn_lse + global_hq) : nullptr;
      if (dtype == LUTKVDtype::FP32) {
        float* out_ptr = reinterpret_cast<float*>(out) + (size_t)global_hq * LUT_KV_D_HEAD;
        lut_kv_partial_finalize(head_parts, n_splits, out_ptr, lse_ptr);
      } else {
        alignas(64) float out_f32[LUT_KV_D_HEAD];
        lut_kv_partial_finalize(head_parts, n_splits, out_f32, lse_ptr);
        kt_lut_kv::store_f32_to_row128(out_f32, out, (size_t)global_hq, dtype);
      }
      if (lse_ptr != nullptr && has_calib[h_idx]) {
        alignas(64) float q_f32[LUT_KV_D_HEAD];
        const float* q_ptr;
        if (dtype == LUTKVDtype::FP32) {
          q_ptr = reinterpret_cast<const float*>(q_in) + (size_t)global_hq * LUT_KV_D_HEAD;
        } else {
          kt_lut_kv::load_row128_to_f32(q_in, (size_t)global_hq, dtype, q_f32);
          q_ptr = q_f32;
        }
        *lse_ptr += q_mu_lse_shift(calib_ptr(h_idx), q_ptr, scale);
      }
    }
  }

  void forward_multi_q(int layer_idx, const void* q_in, void* out, float* attn_lse, int q_len, const int32_t* sp_table,
                       int n_subpages, int kv_len, float scale, float tau_log2, LUTKVDtype dtype) {
    InNumaPool* subpool = config.pool->get_subpool(tp_idx);

    // Bundle GQA sibling heads (up to 16) with query-token blocking (up to 64 queries per scan)
    // so KV subpages stay hot in L1d/L2 across both GQA heads and consecutive query tokens
    // while filling 16x16 SME2 ZA tiles in a single KV DRAM pass.
    int q_group = 1;
    for (int g = std::min(gqa_ratio, kt_lut_kv::kMaxDecodeQGroup); g >= 1; --g) {
      if (gqa_ratio % g == 0) {
        q_group = g;
        break;
      }
    }

    int blk_sz = std::min(std::max(1, 64 / q_group), q_len);
    const int min_tasks = std::max(1, 2 * local_threads);
    while (blk_sz > 1) {
      int n_qb = (q_len + blk_sz - 1) / blk_sz;
      int tasks = (local_q_head_num / q_group) * n_qb;
      if (tasks >= min_tasks && (calc_wave_util(tasks) >= 0.94 || tasks >= 8 * local_threads)) break;
      blk_sz = (blk_sz + 1) / 2;
    }
    if (local_threads > 1 && n_subpages < kt_lut_kv::kMultiCoreSplitMinPages) {
      int n_qb = (q_len + blk_sz - 1) / blk_sz;
      while (q_group > 1 && (local_q_head_num / q_group) * n_qb < min_tasks) {
        int next_g = 1;
        for (int g = q_group - 1; g >= 1; --g) {
          if (gqa_ratio % g == 0) {
            next_g = g;
            break;
          }
        }
        q_group = next_g;
      }
    }

    const int n_groups = local_q_head_num / q_group;
    const int n_qb = (q_len + blk_sz - 1) / blk_sz;
    const int total_tasks = n_groups * n_qb;

    auto qblock_task = [this, layer_idx, q_in, out, attn_lse, q_len, sp_table, n_subpages, kv_len, scale, tau_log2,
                        q_group, n_groups, blk_sz, dtype](int task_id) {
      const int qb = task_id / n_groups;
      const int gid = task_id % n_groups;
      const int lhq0 = gid * q_group;
      const int lhk = lhq0 / gqa_ratio;
      const size_t h_idx = head_index(layer_idx, lhk);
      const lut_kv_calib_t* cp = calib_ptr(h_idx);

      const int q0 = qb * blk_sz;
      const int blk = std::min(blk_sz, q_len - q0);
      const int n_bundle = q_group * blk;

      alignas(64) lut_kv_prepared_q_t pq_arr[64];
      alignas(64) lut_kv_partial_t parts[64];
      float lse_shifts[64];
      alignas(64) float q_f32[LUT_KV_D_HEAD];

      for (int g = 0; g < q_group; ++g) {
        const int global_hq = local_q_head_start + lhq0 + g;
        for (int i = 0; i < blk; ++i) {
          const int idx = g * blk + i;
          size_t row = (size_t)(q0 + i) * (size_t)config.q_head_num + (size_t)global_hq;
          const float* q_ptr;
          if (dtype == LUTKVDtype::FP32) {
            q_ptr = reinterpret_cast<const float*>(q_in) + row * LUT_KV_D_HEAD;
          } else {
            kt_lut_kv::load_row128_to_f32(q_in, row, dtype, q_f32);
            q_ptr = q_f32;
          }
          prepare_q_head(h_idx, cp, q_ptr, scale, &pq_arr[idx]);
          lut_kv_partial_init(&parts[idx]);
          lse_shifts[idx] = (attn_lse != nullptr) ? q_mu_lse_shift(cp, q_ptr, scale) : 0.0f;
        }
      }

      if (n_subpages > 0) {
        lut_kv_profile_t local_prof{};
        lut_kv_profile_t* prof_ptr = profile_enabled ? &local_prof : nullptr;
        attend_paged_range(h_idx, sp_table, pq_arr, n_bundle, 0, n_subpages, kv_len, tau_log2, parts, prof_ptr);
        if (prof_ptr) record_profile(local_prof);
      }

      for (int g = 0; g < q_group; ++g) {
        const int global_hq = local_q_head_start + lhq0 + g;
        for (int i = 0; i < blk; ++i) {
          const int idx = g * blk + i;
          size_t row = (size_t)(q0 + i) * (size_t)config.q_head_num + (size_t)global_hq;
          float* lse_ptr = attn_lse ? (attn_lse + row) : nullptr;
          if (dtype == LUTKVDtype::FP32) {
            float* out_ptr = reinterpret_cast<float*>(out) + row * LUT_KV_D_HEAD;
            lut_kv_partial_finalize(&parts[idx], 1, out_ptr, lse_ptr);
          } else {
            alignas(64) float out_f32[LUT_KV_D_HEAD];
            lut_kv_partial_finalize(&parts[idx], 1, out_f32, lse_ptr);
            kt_lut_kv::store_f32_to_row128(out_f32, out, row, dtype);
          }
          if (lse_ptr != nullptr) {
            *lse_ptr += lse_shifts[idx];
          }
        }
      }
    };

    if (total_tasks > 1 && local_threads > 1) {
      subpool->do_work_stealing_job(total_tasks, qblock_task);
    } else {
      for (int t = 0; t < total_tasks; ++t) qblock_task(t);
    }
  }

  void record_profile(const lut_kv_profile_t& p) {
    prof_pages_total.fetch_add(p.pages_total, std::memory_order_relaxed);
    prof_pages_skipped.fetch_add(p.pages_skipped, std::memory_order_relaxed);
    prof_groups_total.fetch_add(p.groups_total, std::memory_order_relaxed);
    prof_groups_skipped.fetch_add(p.groups_skipped, std::memory_order_relaxed);
  }

  LUTKVConfig config;
  int tp_idx = 0;
  int tp_count = 1;
  int gqa_ratio = 1;
  int local_kv_head_start = 0;
  int local_kv_head_num = 0;
  int local_q_head_start = 0;
  int local_q_head_num = 0;
  int local_threads = 1;
  int subpages_per_page = 2;
  int max_subpages = 0;
  size_t allocated_bytes_ = 0;

  lut_k_page64_t* k_pool = nullptr;
  lut_k_nf1_page64_t* k_nf1_pool = nullptr;
  lut_v_page64_t* v_pool = nullptr;

  lut_kv_prepared_q_t* pq_decode = nullptr;
  lut_kv_partial_t* split_parts = nullptr;
  kt_lut_kv::AlignedAtomicF32* shared_row_max = nullptr;
  std::vector<int32_t> subpage_table_buf;

  bool profile_enabled = false;
  std::atomic<uint64_t> prof_pages_total{0};
  std::atomic<uint64_t> prof_pages_skipped{0};
  std::atomic<uint64_t> prof_groups_total{0};
  std::atomic<uint64_t> prof_groups_skipped{0};

  bool use_int_nf2 = false;
  bool use_sme2_v_layout = false;
  std::vector<int> layer_kv_len;
  std::vector<lut_kv_calib_t> calibs;
  std::vector<uint8_t> has_calib;
  std::vector<int16_t> head_k_frac;
  std::vector<uint8_t> has_k_frac;
  std::vector<uint8_t> k_frac_from_calib;
};

#endif  // CPUINFER_OPERATOR_LUT_KV_TP_HPP
