#ifndef CPUINFER_OPERATOR_LUT_KV_TP_HPP
#define CPUINFER_OPERATOR_LUT_KV_TP_HPP

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#include <stdlib.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "lut_kv_config.hpp"

namespace kt_lut_kv {

constexpr int kMaxDecodeSplits = 16;
constexpr int kMaxDecodeQGroup = 8;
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
    sink_stride = std::max(1, config.sink_tokens);

    layer_kv_len.assign((size_t)config.layer_num, 0);
    layer_tail_len.assign((size_t)config.layer_num, 0);
    layer_sink_len.assign((size_t)config.layer_num, 0);

    if (local_kv_head_num <= 0) {
      return;
    }

    const size_t total_heads = (size_t)config.layer_num * (size_t)local_kv_head_num;
    const size_t total_pages = total_heads * (size_t)config.max_pages;

    k_pool = static_cast<lut_k_page64_t*>(kt_lut_kv::alloc_aligned64(total_pages * sizeof(lut_k_page64_t)));
    v_pool = static_cast<lut_v_page64_t*>(kt_lut_kv::alloc_aligned64(total_pages * sizeof(lut_v_page64_t)));
    k_sink = static_cast<float*>(
        kt_lut_kv::alloc_aligned64(total_heads * (size_t)sink_stride * LUT_KV_D_HEAD * sizeof(float)));
    raw_k_tail = static_cast<float*>(
        kt_lut_kv::alloc_aligned64(total_heads * LUT_KV_PAGE_TOKENS * LUT_KV_D_HEAD * sizeof(float)));
    raw_k_tail_cp = static_cast<float*>(
        kt_lut_kv::alloc_aligned64(total_heads * LUT_KV_PAGE_TOKENS * LUT_KV_D_HEAD * sizeof(float)));
    raw_v_tail = static_cast<float*>(
        kt_lut_kv::alloc_aligned64(total_heads * LUT_KV_PAGE_TOKENS * LUT_KV_D_HEAD * sizeof(float)));

    pq_decode = static_cast<lut_kv_prepared_q_t*>(
        kt_lut_kv::alloc_aligned64((size_t)local_q_head_num * sizeof(lut_kv_prepared_q_t)));
    split_parts = static_cast<lut_kv_partial_t*>(kt_lut_kv::alloc_aligned64(
        (size_t)local_q_head_num * (size_t)kt_lut_kv::kMaxDecodeSplits * sizeof(lut_kv_partial_t)));
    seed_row_max.assign((size_t)local_q_head_num, 0.0f);

    calibs.resize(total_heads);
    has_calib.assign(total_heads, 0);
    for (size_t i = 0; i < total_heads; ++i) {
      reset_calib_identity(calibs[i]);
    }

    allocated_bytes_ = total_pages * (sizeof(lut_k_page64_t) + sizeof(lut_v_page64_t)) +
                       total_heads * (size_t)sink_stride * LUT_KV_D_HEAD * sizeof(float) +
                       total_heads * 3u * LUT_KV_PAGE_TOKENS * LUT_KV_D_HEAD * sizeof(float);
  }

  ~LUT_KV_TP() {
    kt_lut_kv::free_aligned64(k_pool);
    kt_lut_kv::free_aligned64(v_pool);
    kt_lut_kv::free_aligned64(k_sink);
    kt_lut_kv::free_aligned64(raw_k_tail);
    kt_lut_kv::free_aligned64(raw_k_tail_cp);
    kt_lut_kv::free_aligned64(raw_v_tail);
    kt_lut_kv::free_aligned64(pq_decode);
    kt_lut_kv::free_aligned64(split_parts);
  }

  LUT_KV_TP(const LUT_KV_TP&) = delete;
  LUT_KV_TP& operator=(const LUT_KV_TP&) = delete;

  size_t allocated_bytes() const { return allocated_bytes_; }

  bool owns_kv_head(int global_hk) const {
    return global_hk >= local_kv_head_start && global_hk < local_kv_head_start + local_kv_head_num;
  }

  void set_calib(int layer_idx, int global_hk, const float* mu_k, const uint8_t* perm) {
    if (!owns_kv_head(global_hk)) return;
    int lhk = global_hk - local_kv_head_start;
    size_t h_idx = head_index(layer_idx, lhk);
    if (mu_k == nullptr || perm == nullptr) {
      reset_calib_identity(calibs[h_idx]);
      has_calib[h_idx] = 0;
      return;
    }
    uint8_t seen[LUT_KV_D_HEAD] = {0};
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
      if (perm[i] >= LUT_KV_D_HEAD || seen[perm[i]]) {
        throw std::invalid_argument("LUT_KV_TP::set_calib: invalid permutation of 0..127");
      }
      seen[perm[i]] = 1;
      calibs[h_idx].perm[i] = perm[i];
      calibs[h_idx].inv_perm[perm[i]] = (uint8_t)i;
      calibs[h_idx].mu_k[i] = mu_k[i];
    }
    has_calib[h_idx] = 1;
  }

  void calibrate_layer(int layer_idx, const void* k_calib, int n_tokens, LUTKVDtype dtype) {
    if (local_kv_head_num <= 0) return;
    InNumaPool* subpool = config.pool->get_subpool(tp_idx);
    subpool->do_work_stealing_job(local_kv_head_num, [this, layer_idx, k_calib, n_tokens, dtype](int lhk) {
      int global_hk = local_kv_head_start + lhk;
      std::vector<float> tmp((size_t)n_tokens * LUT_KV_D_HEAD);
      kt_lut_kv::gather_head_rows_to_f32(k_calib, config.kv_head_num, global_hk, 0, n_tokens, dtype, tmp.data());
      size_t h_idx = head_index(layer_idx, lhk);
      int rc = lut_kv_calibrate_fixed4x32(tmp.data(), n_tokens, config.sink_tokens, &calibs[h_idx]);
      if (rc == 0) {
        has_calib[h_idx] = 1;
      }
    });
  }

  void reset_layer(int layer_idx) {
    layer_kv_len[(size_t)layer_idx] = 0;
    layer_tail_len[(size_t)layer_idx] = 0;
    layer_sink_len[(size_t)layer_idx] = 0;
  }

  void reset_all() {
    std::fill(layer_kv_len.begin(), layer_kv_len.end(), 0);
    std::fill(layer_tail_len.begin(), layer_tail_len.end(), 0);
    std::fill(layer_sink_len.begin(), layer_sink_len.end(), 0);
  }

  int get_layer_kv_len(int layer_idx) const { return layer_kv_len[(size_t)layer_idx]; }

  void crop_layer(int layer_idx, int new_kv_len) {
    if (new_kv_len < 0) {
      throw std::invalid_argument("LUT_KV_TP::crop_layer: new_kv_len must be >= 0");
    }
    const int cur_len = layer_kv_len[(size_t)layer_idx];
    if (new_kv_len >= cur_len) return;
    if (new_kv_len == 0) {
      reset_layer(layer_idx);
      return;
    }
    const int cur_full = cur_len / LUT_KV_PAGE_TOKENS;
    const int new_full = new_kv_len / LUT_KV_PAGE_TOKENS;
    const int new_tail = new_kv_len % LUT_KV_PAGE_TOKENS;
    if (new_full == cur_full && new_tail <= layer_tail_len[(size_t)layer_idx]) {
      layer_tail_len[(size_t)layer_idx] = new_tail;
      layer_kv_len[(size_t)layer_idx] = new_kv_len;
      return;
    }
    if (new_tail == 0 && new_full <= cur_full) {
      layer_tail_len[(size_t)layer_idx] = 0;
      layer_sink_len[(size_t)layer_idx] = (new_full > 0) ? config.sink_tokens : 0;
      layer_kv_len[(size_t)layer_idx] = new_kv_len;
      return;
    }
    throw std::invalid_argument("LUT_KV_TP::crop_layer: cannot crop into the middle of a sealed 64-token page "
                                "(new_kv_len=" +
                                std::to_string(new_kv_len) + ", cur_len=" + std::to_string(cur_len) + ")");
  }

  void append_kv(int layer_idx, const void* k_in, const void* v_in, int q_len, const int32_t* page_table,
                 int kv_len_before, LUTKVDtype dtype) {
    if (local_kv_head_num <= 0 || q_len <= 0) return;

    if (kv_len_before == 0) {
      layer_kv_len[(size_t)layer_idx] = 0;
      layer_tail_len[(size_t)layer_idx] = 0;
      layer_sink_len[(size_t)layer_idx] = 0;
    }

    const int tail0 = kv_len_before % LUT_KV_PAGE_TOKENS;
    if (tail0 != layer_tail_len[(size_t)layer_idx]) {
      throw std::invalid_argument("LUT_KV_TP::append_kv: kv_len_before % 64 (" + std::to_string(tail0) +
                                  ") != cached tail_len (" + std::to_string(layer_tail_len[(size_t)layer_idx]) + ")");
    }

    const int kv_len_after = kv_len_before + q_len;
    const int n_full_after = kv_len_after / LUT_KV_PAGE_TOKENS;
    if (n_full_after > config.max_pages) {
      throw std::out_of_range("LUT_KV_TP::append_kv: required pages exceed max_pages");
    }

    // Fast path: single-token decode append without page seal (avoid subpool barrier for 4-head tiny copy).
    if (q_len == 1 && tail0 < LUT_KV_PAGE_TOKENS - 1) {
      for (int lhk = 0; lhk < local_kv_head_num; ++lhk) {
        int global_hk = local_kv_head_start + lhk;
        size_t h_idx = head_index(layer_idx, lhk);
        float* rk = raw_k_head(h_idx) + (size_t)tail0 * LUT_KV_D_HEAD;
        float* rkc = raw_k_cp_head(h_idx) + (size_t)tail0 * LUT_KV_D_HEAD;
        float* rv = raw_v_head(h_idx) + (size_t)tail0 * LUT_KV_D_HEAD;
        kt_lut_kv::load_row128_to_f32(k_in, (size_t)global_hk, dtype, rk);
        kt_lut_kv::load_row128_to_f32(v_in, (size_t)global_hk, dtype, rv);
        lut_kv_center_permute_rows(rk, 1, calib_ptr(h_idx), rkc);
      }
      layer_tail_len[(size_t)layer_idx] = tail0 + 1;
      layer_kv_len[(size_t)layer_idx] = kv_len_after;
      return;
    }

    InNumaPool* subpool = config.pool->get_subpool(tp_idx);
    int pos = 0;
    int cur_t = kv_len_before;

    // Segment 1: Fill / optionally seal existing partial tail page.
    if (tail0 > 0) {
      const int need = LUT_KV_PAGE_TOKENS - tail0;
      const int take = std::min(q_len, need);
      const bool seals_page = (tail0 + take == LUT_KV_PAGE_TOKENS);
      const int lp_seal = cur_t / LUT_KV_PAGE_TOKENS;
      const int phys_p = seals_page ? resolve_phys_page(page_table, lp_seal) : -1;

      auto seg1_fn = [this, layer_idx, k_in, v_in, tail0, take, seals_page, lp_seal, phys_p, dtype](int lhk) {
        int global_hk = local_kv_head_start + lhk;
        size_t h_idx = head_index(layer_idx, lhk);
        float* rk_base = raw_k_head(h_idx);
        float* rkc_base = raw_k_cp_head(h_idx);
        float* rv_base = raw_v_head(h_idx);
        kt_lut_kv::gather_head_rows_to_f32(k_in, config.kv_head_num, global_hk, 0, take, dtype,
                                           rk_base + (size_t)tail0 * LUT_KV_D_HEAD);
        kt_lut_kv::gather_head_rows_to_f32(v_in, config.kv_head_num, global_hk, 0, take, dtype,
                                           rv_base + (size_t)tail0 * LUT_KV_D_HEAD);
        const lut_kv_calib_t* cp = calib_ptr(h_idx);
        if (seals_page) {
          int skip_prefix = 0;
          if (lp_seal == 0 && config.sink_tokens > 0) {
            skip_prefix = config.sink_tokens;
            lut_kv_pack_sink_k(rk_base, skip_prefix, cp, sink_head(h_idx));
          }
          lut_kv_pack_k_page64(rk_base, LUT_KV_PAGE_TOKENS, skip_prefix, cp, 0, k_page_ptr(h_idx, phys_p));
          lut_kv_pack_v_page64(rv_base, LUT_KV_PAGE_TOKENS, 0, v_page_ptr(h_idx, phys_p));
        } else {
          lut_kv_center_permute_rows(rk_base + (size_t)tail0 * LUT_KV_D_HEAD, take, cp,
                                     rkc_base + (size_t)tail0 * LUT_KV_D_HEAD);
        }
      };

      if (seals_page && local_kv_head_num > 1 && local_threads > 1) {
        subpool->do_work_stealing_job(local_kv_head_num, seg1_fn);
      } else {
        for (int lhk = 0; lhk < local_kv_head_num; ++lhk) seg1_fn(lhk);
      }

      pos += take;
      cur_t += take;
      if (seals_page) {
        layer_tail_len[(size_t)layer_idx] = 0;
        if (lp_seal == 0) {
          layer_sink_len[(size_t)layer_idx] = config.sink_tokens;
        }
      } else {
        layer_tail_len[(size_t)layer_idx] = tail0 + take;
      }
    }

    // Segment 2: Bulk pack aligned full 64-token pages in parallel across (local_kv_head_num * n_bulk_pages).
    const int rem_after_seg1 = q_len - pos;
    const int n_bulk_pages = rem_after_seg1 / LUT_KV_PAGE_TOKENS;
    if (n_bulk_pages > 0) {
      const int lp_start = cur_t / LUT_KV_PAGE_TOKENS;
      // Validate page table bounds before launching parallel workers.
      for (int dp = 0; dp < n_bulk_pages; ++dp) {
        (void)resolve_phys_page(page_table, lp_start + dp);
      }

      const int total_tasks = local_kv_head_num * n_bulk_pages;
      auto pack_task = [this, layer_idx, k_in, v_in, pos, lp_start, n_bulk_pages, page_table, dtype](int task_id) {
        const int dp = task_id / local_kv_head_num;
        const int lhk = task_id % local_kv_head_num;
        const int global_hk = local_kv_head_start + lhk;
        const int lp = lp_start + dp;
        const int phys_p = page_table ? page_table[lp] : lp;
        const int tok_off = pos + dp * LUT_KV_PAGE_TOKENS;
        const size_t h_idx = head_index(layer_idx, lhk);
        const lut_kv_calib_t* cp = calib_ptr(h_idx);

        alignas(64) float page_buf[LUT_KV_PAGE_TOKENS * LUT_KV_D_HEAD];

        kt_lut_kv::gather_head_rows_to_f32(k_in, config.kv_head_num, global_hk, tok_off, LUT_KV_PAGE_TOKENS, dtype,
                                           page_buf);
        int skip_prefix = 0;
        if (lp == 0 && config.sink_tokens > 0) {
          skip_prefix = config.sink_tokens;
          lut_kv_pack_sink_k(page_buf, skip_prefix, cp, sink_head(h_idx));
        }
        lut_kv_pack_k_page64(page_buf, LUT_KV_PAGE_TOKENS, skip_prefix, cp, 0, k_page_ptr(h_idx, phys_p));

        kt_lut_kv::gather_head_rows_to_f32(v_in, config.kv_head_num, global_hk, tok_off, LUT_KV_PAGE_TOKENS, dtype,
                                           page_buf);
        lut_kv_pack_v_page64(page_buf, LUT_KV_PAGE_TOKENS, 0, v_page_ptr(h_idx, phys_p));
      };

      if (total_tasks > 1 && local_threads > 1) {
        subpool->do_work_stealing_job(total_tasks, pack_task);
      } else {
        for (int t = 0; t < total_tasks; ++t) pack_task(t);
      }

      if (lp_start == 0) {
        layer_sink_len[(size_t)layer_idx] = config.sink_tokens;
      }
      pos += n_bulk_pages * LUT_KV_PAGE_TOKENS;
      cur_t += n_bulk_pages * LUT_KV_PAGE_TOKENS;
    }

    // Segment 3: Trailing remainder (< 64 tokens) staged into raw_k_tail / raw_k_tail_cp / raw_v_tail.
    const int rem_tail = q_len - pos;
    if (rem_tail > 0) {
      auto seg3_fn = [this, layer_idx, k_in, v_in, pos, rem_tail, dtype](int lhk) {
        const int global_hk = local_kv_head_start + lhk;
        const size_t h_idx = head_index(layer_idx, lhk);
        float* rk = raw_k_head(h_idx);
        float* rkc = raw_k_cp_head(h_idx);
        float* rv = raw_v_head(h_idx);
        kt_lut_kv::gather_head_rows_to_f32(k_in, config.kv_head_num, global_hk, pos, rem_tail, dtype, rk);
        kt_lut_kv::gather_head_rows_to_f32(v_in, config.kv_head_num, global_hk, pos, rem_tail, dtype, rv);
        lut_kv_center_permute_rows(rk, rem_tail, calib_ptr(h_idx), rkc);
      };
      if (rem_tail >= 8 && local_kv_head_num > 1 && local_threads > 1) {
        subpool->do_work_stealing_job(local_kv_head_num, seg3_fn);
      } else {
        for (int lhk = 0; lhk < local_kv_head_num; ++lhk) seg3_fn(lhk);
      }
      layer_tail_len[(size_t)layer_idx] = rem_tail;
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

    const int n_full = kv_len / LUT_KV_PAGE_TOKENS;
    const int tail_len = kv_len % LUT_KV_PAGE_TOKENS;
    if (n_full > config.max_pages) {
      throw std::out_of_range("LUT_KV_TP::forward: kv_len pages exceed max_pages");
    }
    if (page_table != nullptr && n_full > 0) {
      for (int p = 0; p < n_full; ++p) {
        (void)resolve_phys_page(page_table, p);
      }
    }
    if (tail_len > layer_tail_len[(size_t)layer_idx]) {
      throw std::invalid_argument("LUT_KV_TP::forward: kv_len tail (" + std::to_string(tail_len) +
                                  ") exceeds cached raw tail (" + std::to_string(layer_tail_len[(size_t)layer_idx]) +
                                  ")");
    }

    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt((float)LUT_KV_D_HEAD));
    const float eff_blasst_a = (blasst_a >= 0.0f) ? blasst_a : config.blasst_a;
    const bool use_blasst = (eff_blasst_a > 0.0f);
    const float tau_log2 = lut_kv_blasst_log2_thresh(eff_blasst_a, kv_len);
    const int active_sink_len = (n_full > 0) ? layer_sink_len[(size_t)layer_idx] : 0;

    if (q_len == 1) {
      forward_decode(layer_idx, q_in, out, attn_lse, page_table, n_full, tail_len, active_sink_len, eff_scale,
                     use_blasst, tau_log2, dtype);
    } else {
      forward_multi_q(layer_idx, q_in, out, attn_lse, q_len, page_table, n_full, tail_len, active_sink_len, eff_scale,
                      tau_log2, dtype);
    }
  }

 private:
  size_t head_index(int layer_idx, int lhk) const {
    return (size_t)layer_idx * (size_t)local_kv_head_num + (size_t)lhk;
  }

  const lut_kv_calib_t* calib_ptr(size_t h_idx) const { return has_calib[h_idx] ? &calibs[h_idx] : nullptr; }

  lut_k_page64_t* k_page_base(size_t h_idx) const { return k_pool + h_idx * (size_t)config.max_pages; }
  lut_v_page64_t* v_page_base(size_t h_idx) const { return v_pool + h_idx * (size_t)config.max_pages; }
  lut_k_page64_t* k_page_ptr(size_t h_idx, int phys_p) const { return k_page_base(h_idx) + (size_t)phys_p; }
  lut_v_page64_t* v_page_ptr(size_t h_idx, int phys_p) const { return v_page_base(h_idx) + (size_t)phys_p; }
  float* sink_head(size_t h_idx) const { return k_sink + h_idx * (size_t)sink_stride * LUT_KV_D_HEAD; }
  float* raw_k_head(size_t h_idx) const { return raw_k_tail + h_idx * LUT_KV_PAGE_TOKENS * LUT_KV_D_HEAD; }
  float* raw_k_cp_head(size_t h_idx) const { return raw_k_tail_cp + h_idx * LUT_KV_PAGE_TOKENS * LUT_KV_D_HEAD; }
  float* raw_v_head(size_t h_idx) const { return raw_v_tail + h_idx * LUT_KV_PAGE_TOKENS * LUT_KV_D_HEAD; }

  int resolve_phys_page(const int32_t* page_table, int logical_p) const {
    int phys_p = page_table ? page_table[logical_p] : logical_p;
    if (phys_p < 0 || phys_p >= config.max_pages) {
      throw std::out_of_range("LUT_KV_TP: physical page index out of bounds (" + std::to_string(phys_p) +
                              ", max_pages=" + std::to_string(config.max_pages) + ")");
    }
    return phys_p;
  }

  static void reset_calib_identity(lut_kv_calib_t& c) {
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
      c.mu_k[i] = 0.0f;
      c.perm[i] = (uint8_t)i;
      c.inv_perm[i] = (uint8_t)i;
    }
  }

  // Restore exact uncentered natural-log LSE (`log sum exp(q·k*scale)`) when K was centered by `mu_k`.
  static float q_mu_lse_shift(const lut_kv_calib_t* cp, const float* q_f32, float scale) {
    if (cp == nullptr) return 0.0f;
    float dot = 0.0f;
    for (int i = 0; i < LUT_KV_D_HEAD; ++i) {
      dot += q_f32[i] * cp->mu_k[i];
    }
    return dot * scale;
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

  int choose_decode_splits(int n_full, bool use_blasst) const {
    if (!config.enable_split_kv || local_threads <= 1 || local_q_head_num <= 0) return 1;
    const int min_pages_total = use_blasst ? 32 : 16;
    if (n_full < min_pages_total) return 1;

    const double base_util = calc_wave_util(local_q_head_num);
    if (base_util >= 0.95) return 1;

    const int usable_pages = use_blasst ? (n_full - 1) : n_full;
    const int min_pages_per_split = use_blasst ? 16 : 8;
    const int max_s = std::min(kt_lut_kv::kMaxDecodeSplits, std::max(1, usable_pages / min_pages_per_split));
    if (max_s < 2) return 1;

    int best_s = 1;
    double best_util = base_util;
    // For BLASST, Step-1 Page-0 seed adds a second dispatch, so require a stronger utilization gain
    // unless sequence length is long (>= 128 pages = 8K tokens) where the extra dispatch is negligible.
    const double min_gain = (use_blasst && n_full < 128) ? 0.15 : 0.10;

    for (int s = 2; s <= max_s; ++s) {
      double u = calc_wave_util(local_q_head_num * s);
      if (u > best_util + 1e-6) {
        best_util = u;
        best_s = s;
        if (u >= 0.98) break;
      }
    }

    if (best_s > 1 && (best_util - base_util) >= min_gain) {
      return best_s;
    }
    return 1;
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

    if (!use_blasst) {
      if (base_groups >= min_mt_tasks && base_util >= 0.95) {
        return {g_max, 1};
      }

      // Design 1 (Long sequence >= 8K tokens / 128 pages where KV exceeds multi-core L2/L3):
      // keep full GQA group fused in L1d and split along KV pages to provide >= 2 balanced waves.
      if (config.enable_split_kv && n_full >= kt_lut_kv::kMultiCoreSplitMinPages) {
        const int min_pages_per_split = 8;
        const int max_s = std::min(kt_lut_kv::kMaxDecodeSplits, std::max(1, n_full / min_pages_per_split));
        int best_s = 1;
        double best_score = (base_groups >= min_mt_tasks) ? base_util : -1.0;
        for (int s = 2; s <= max_s; ++s) {
          const int tasks = base_groups * s;
          const double u = calc_wave_util(tasks);
          const double score = (tasks >= min_mt_tasks) ? u : (u - 0.25);
          if (score > best_score + 1e-6) {
            best_score = score;
            best_s = s;
            if (tasks >= min_mt_tasks && u >= 0.98) break;
          }
        }
        if (best_s > 1 && (base_groups < min_mt_tasks || (best_score - base_util) >= 0.10)) {
          return {g_max, best_s};
        }
      }

      // Design 2 (Short/medium sequence < 8K tokens where KV fits in multi-core L2/L3, or when
      // Split-KV is disabled): keep n_splits = 1 and subdivide q_group along GQA divisors until
      // tasks >= 2 * local_threads with high wave utilization.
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

    // BLASST mode: keep multi-split Page-0 Seeded Split-KV unchanged when n_splits >= 2;
    // reuse grouped single-split execution when n_splits == 1 (preferring >= 2 waves on multi-core).
    const int blasst_splits = choose_decode_splits(n_full, /*use_blasst=*/true);
    if (blasst_splits >= 2) {
      return {1, blasst_splits};
    }
    if (base_groups >= min_mt_tasks && base_util >= 0.95) {
      return {g_max, 1};
    }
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

  void forward_decode(int layer_idx, const void* q_in, void* out, float* attn_lse, const int32_t* page_table,
                      int n_full, int tail_len, int active_sink_len, float scale, bool use_blasst, float tau_log2,
                      LUTKVDtype dtype) {
    InNumaPool* subpool = config.pool->get_subpool(tp_idx);
    const DecodePlan plan = choose_decode_plan(n_full, use_blasst);
    const int q_group = plan.q_group;
    const int n_splits = plan.n_splits;

    if (n_splits == 1) {
      const int n_groups = local_q_head_num / q_group;
      auto group_task = [this, layer_idx, q_in, out, attn_lse, page_table, n_full, tail_len, active_sink_len, scale,
                         tau_log2, q_group, dtype](int gid) {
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
          lut_kv_prepare_q(cp, q_ptr, scale, &pq_base[g]);
          lut_kv_partial_init(&parts[g]);
          lse_shifts[g] = (attn_lse != nullptr) ? q_mu_lse_shift(cp, q_ptr, scale) : 0.0f;
        }

        if (n_full > 0) {
          lut_kv_attention_paged_full_pages(k_page_base(h_idx), v_page_base(h_idx), page_table,
                                            active_sink_len > 0 ? sink_head(h_idx) : nullptr, active_sink_len, pq_base,
                                            q_group, 0, n_full, tau_log2, parts, nullptr);
        }
        if (tail_len > 0) {
          lut_kv_attention_raw_tail(raw_k_cp_head(h_idx), raw_v_head(h_idx), tail_len, pq_base, q_group, parts);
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
        lut_kv_prepare_q(calib_ptr(h_idx), q_ptr, scale, &pq_decode[lhq]);
      }

      subpool->do_work_stealing_job(
          grouped_tasks, [this, layer_idx, page_table, n_full, tail_len, active_sink_len, tau_log2, q_group, n_groups,
                          n_splits](int task_id) {
            const int s = task_id / n_groups;
            const int gid = task_id % n_groups;
            const int lhq0 = gid * q_group;
            const int lhk = lhq0 / gqa_ratio;
            const size_t h_idx = head_index(layer_idx, lhk);

            const int p_start = (n_full * s) / n_splits;
            const int p_end = (n_full * (s + 1)) / n_splits;

            alignas(64) lut_kv_partial_t local_parts[kt_lut_kv::kMaxDecodeQGroup];
            for (int g = 0; g < q_group; ++g) {
              lut_kv_partial_init(&local_parts[g]);
            }
            if (p_end > p_start) {
              lut_kv_attention_paged_full_pages(k_page_base(h_idx), v_page_base(h_idx), page_table,
                                                active_sink_len > 0 ? sink_head(h_idx) : nullptr, active_sink_len,
                                                &pq_decode[lhq0], q_group, p_start, p_end, tau_log2, local_parts,
                                                nullptr);
            }
            if (s == 0 && tail_len > 0) {
              lut_kv_attention_raw_tail(raw_k_cp_head(h_idx), raw_v_head(h_idx), tail_len, &pq_decode[lhq0], q_group,
                                        local_parts);
            }
            for (int g = 0; g < q_group; ++g) {
              split_parts[(size_t)(lhq0 + g) * (size_t)n_splits + (size_t)s] = local_parts[g];
            }
          });
    } else {
      const int total_tasks = local_q_head_num * n_splits;
      // BLASST mode: Page-0 Seeded Split-KV!
      // Step 1: Prepare Q + evaluate logical Page 0 (BOS sink anchor) + raw tail to seed `seed_row_max[lhq]`.
      auto seed_task = [this, layer_idx, q_in, page_table, tail_len, active_sink_len, scale, tau_log2, n_splits,
                        dtype](int lhq) {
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
        lut_kv_prepare_q(calib_ptr(h_idx), q_ptr, scale, &pq_decode[lhq]);

        lut_kv_partial_t* part0 = &split_parts[(size_t)lhq * (size_t)n_splits];
        lut_kv_partial_init(part0);
        lut_kv_attention_paged_full_pages(k_page_base(h_idx), v_page_base(h_idx), page_table,
                                          active_sink_len > 0 ? sink_head(h_idx) : nullptr, active_sink_len,
                                          &pq_decode[lhq], 1, 0, 1, tau_log2, part0, nullptr);
        if (tail_len > 0) {
          lut_kv_attention_raw_tail(raw_k_cp_head(h_idx), raw_v_head(h_idx), tail_len, &pq_decode[lhq], 1, part0);
        }
        // Snapshot immutable row_max so Step-2 splits s > 0 read it with zero data race against split 0.
        seed_row_max[(size_t)lhq] = part0->row_max;
      };

      if (local_q_head_num >= 8 && local_threads > 1) {
        subpool->do_work_stealing_job(local_q_head_num, seed_task);
      } else {
        for (int lhq = 0; lhq < local_q_head_num; ++lhq) seed_task(lhq);
      }

      // Step 2: Partition remaining pages `[1 .. n_full)` evenly across all `n_splits` splits.
      const int rem_pages = n_full - 1;
      subpool->do_work_stealing_job(
          total_tasks, [this, layer_idx, page_table, rem_pages, tau_log2, n_splits](int task_id) {
            const int s = task_id / local_q_head_num;
            const int lhq = task_id % local_q_head_num;
            const int lhk = lhq / gqa_ratio;
            const size_t h_idx = head_index(layer_idx, lhk);

            const int p_start = 1 + (rem_pages * s) / n_splits;
            const int p_end = 1 + (rem_pages * (s + 1)) / n_splits;

            lut_kv_partial_t* part = &split_parts[(size_t)lhq * (size_t)n_splits + (size_t)s];
            if (s > 0) {
              std::memset(part->acc, 0, sizeof(part->acc));
              part->row_max = seed_row_max[(size_t)lhq];
              part->denominator = 0.0f;
            }
            if (p_end > p_start) {
              lut_kv_attention_paged_full_pages(k_page_base(h_idx), v_page_base(h_idx), page_table, nullptr, 0,
                                                &pq_decode[lhq], 1, p_start, p_end, tau_log2, part, nullptr);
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

  void forward_multi_q(int layer_idx, const void* q_in, void* out, float* attn_lse, int q_len,
                       const int32_t* page_table, int n_full, int tail_len, int active_sink_len, float scale,
                       float tau_log2, LUTKVDtype dtype) {
    InNumaPool* subpool = config.pool->get_subpool(tp_idx);

    // Bundle GQA sibling heads (up to 4) with query-token blocking (up to 4 -> max 16 queries per scan)
    // so 2 KV pages (13.5 KiB) stay hot in L1d across both GQA heads and consecutive query tokens.
    int q_group = 1;
    for (int g = std::min(gqa_ratio, 4); g >= 1; --g) {
      if (gqa_ratio % g == 0) {
        q_group = g;
        break;
      }
    }

    int blk_sz = std::min(4, q_len);
    const int min_tasks = std::max(1, 2 * local_threads);
    while (blk_sz > 1) {
      int n_qb = (q_len + blk_sz - 1) / blk_sz;
      if ((local_q_head_num / q_group) * n_qb >= min_tasks) break;
      blk_sz = (blk_sz + 1) / 2;
    }
    if (local_threads > 1 && n_full < kt_lut_kv::kMultiCoreSplitMinPages) {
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

    auto qblock_task = [this, layer_idx, q_in, out, attn_lse, q_len, page_table, n_full, tail_len, active_sink_len,
                        scale, tau_log2, q_group, n_groups, blk_sz, dtype](int task_id) {
      const int qb = task_id / n_groups;
      const int gid = task_id % n_groups;
      const int lhq0 = gid * q_group;
      const int lhk = lhq0 / gqa_ratio;
      const size_t h_idx = head_index(layer_idx, lhk);
      const lut_kv_calib_t* cp = calib_ptr(h_idx);

      const int q0 = qb * blk_sz;
      const int blk = std::min(blk_sz, q_len - q0);
      const int n_bundle = q_group * blk;

      alignas(64) lut_kv_prepared_q_t pq_arr[16];
      alignas(64) lut_kv_partial_t parts[16];
      float lse_shifts[16];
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
          lut_kv_prepare_q(cp, q_ptr, scale, &pq_arr[idx]);
          lut_kv_partial_init(&parts[idx]);
          lse_shifts[idx] = (attn_lse != nullptr) ? q_mu_lse_shift(cp, q_ptr, scale) : 0.0f;
        }
      }

      if (n_full > 0) {
        lut_kv_attention_paged_full_pages(k_page_base(h_idx), v_page_base(h_idx), page_table,
                                          active_sink_len > 0 ? sink_head(h_idx) : nullptr, active_sink_len, pq_arr,
                                          n_bundle, 0, n_full, tau_log2, parts, nullptr);
      }
      if (tail_len > 0) {
        lut_kv_attention_raw_tail(raw_k_cp_head(h_idx), raw_v_head(h_idx), tail_len, pq_arr, n_bundle, parts);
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

  LUTKVConfig config;
  int tp_idx = 0;
  int tp_count = 1;
  int gqa_ratio = 1;
  int local_kv_head_start = 0;
  int local_kv_head_num = 0;
  int local_q_head_start = 0;
  int local_q_head_num = 0;
  int local_threads = 1;
  int sink_stride = 1;
  size_t allocated_bytes_ = 0;

  lut_k_page64_t* k_pool = nullptr;
  lut_v_page64_t* v_pool = nullptr;
  float* k_sink = nullptr;
  float* raw_k_tail = nullptr;
  float* raw_k_tail_cp = nullptr;
  float* raw_v_tail = nullptr;

  lut_kv_prepared_q_t* pq_decode = nullptr;
  lut_kv_partial_t* split_parts = nullptr;
  std::vector<float> seed_row_max;

  std::vector<int> layer_kv_len;
  std::vector<int> layer_tail_len;
  std::vector<int> layer_sink_len;
  std::vector<lut_kv_calib_t> calibs;
  std::vector<uint8_t> has_calib;
};

#endif  // CPUINFER_OPERATOR_LUT_KV_TP_HPP
