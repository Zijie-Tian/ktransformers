/**
 * @Description  : T-MAC Lookup-Table (LUT) Mixed-Precision Linear Operator for KT-Kernel
 *                 Implements closed-form online GPTQ weight bit-slicing/interleaving,
 *                 multi-socket NUMA-local weight sharding, and macro-dispatched
 *                 AVX-512BW / AVX2 / ARM NEON LUT-based GEMV & GEMM kernels.
 **/
#include "tmac_gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(__linux__)
#include <numa.h>
#endif

// Preprocessor macro dispatch for SIMD lookup-table path:
// - Hosts supporting AVX-512BW + AVX-512F + AVX-512VL compile the 512-bit `_mm512_shuffle_epi8` path
//   (can be forced back to AVX2 for A/B verification via `-DTMAC_FORCE_AVX2`).
// - Hosts supporting only AVX2 compile the 256-bit `_mm256_shuffle_epi8` path.
// - AArch64 hosts (e.g. Jetson AGX Orin Cortex-A78AE) compile the 128-bit ARM64 NEON `vqtbl1q_s8` path.
// - `-DTMAC_FORCE_SCALAR` forces the portable scalar reference path on any architecture.
#if defined(__AVX512BW__) && defined(__AVX512F__) && defined(__AVX512VL__) && !defined(TMAC_FORCE_AVX2) && \
    !defined(TMAC_FORCE_SCALAR)
#define TMAC_SIMD_AVX512BW 1
#define TMAC_SIMD_AVX2 0
#define TMAC_SIMD_NEON 0
#elif defined(__AVX2__) && !defined(TMAC_FORCE_SCALAR)
#define TMAC_SIMD_AVX512BW 0
#define TMAC_SIMD_AVX2 1
#define TMAC_SIMD_NEON 0
#elif (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__aarch64__) && !defined(TMAC_FORCE_SCALAR)
#define TMAC_SIMD_AVX512BW 0
#define TMAC_SIMD_AVX2 0
#define TMAC_SIMD_NEON 1
#else
#define TMAC_SIMD_AVX512BW 0
#define TMAC_SIMD_AVX2 0
#define TMAC_SIMD_NEON 0
#endif

#define TMAC_HAS_SIMD_KERNEL (TMAC_SIMD_AVX512BW || TMAC_SIMD_AVX2 || TMAC_SIMD_NEON)

#if TMAC_SIMD_AVX512BW || TMAC_SIMD_AVX2
#include <immintrin.h>
#elif TMAC_SIMD_NEON
#include <arm_neon.h>
#endif

#if defined(__clang__)
#define TMAC_UNROLL _Pragma("unroll")
#elif defined(__GNUC__)
#define TMAC_UNROLL _Pragma("GCC unroll 16")
#else
#define TMAC_UNROLL
#endif

namespace {

constexpr size_t kCacheLineAlign = 64;

void* aligned_alloc_64(size_t bytes) {
  if (bytes == 0) {
    return nullptr;
  }
  const size_t padded = ((bytes + kCacheLineAlign - 1) / kCacheLineAlign) * kCacheLineAlign;
  void* ptr = nullptr;
  if (posix_memalign(&ptr, kCacheLineAlign, padded) != 0 || ptr == nullptr) {
    throw std::bad_alloc();
  }
  std::memset(ptr, 0, padded);
  return ptr;
}

void aligned_free_64(void* ptr) {
  if (ptr != nullptr) {
    std::free(ptr);
  }
}

int count_pool_threads(const WorkerPool* pool) {
  if (pool == nullptr) {
    return 1;
  }
  int total = 0;
  for (int t : pool->config.subpool_thread_count) {
    total += std::max(0, t);
  }
  return std::max(1, total);
}

template <typename Fn>
void run_parallel_tasks(WorkerPool* pool, int num_tasks, Fn&& fn) {
  if (num_tasks <= 0) {
    return;
  }
  if (pool == nullptr || num_tasks == 1) {
    for (int i = 0; i < num_tasks; ++i) {
      fn(i);
    }
    return;
  }
  const int subpools = pool->config.subpool_count;
  if (subpools <= 1) {
    pool->get_subpool(0)->do_work_stealing_job(num_tasks, nullptr, std::forward<Fn>(fn), nullptr);
    return;
  }

  const int total_threads = count_pool_threads(pool);
  std::vector<int> offsets(static_cast<size_t>(subpools) + 1, 0);
  int assigned_threads = 0;
  for (int s = 0; s < subpools; ++s) {
    assigned_threads += std::max(0, pool->config.subpool_thread_count[static_cast<size_t>(s)]);
    offsets[static_cast<size_t>(s) + 1] =
        static_cast<int>((static_cast<int64_t>(num_tasks) * assigned_threads) / total_threads);
  }
  offsets[static_cast<size_t>(subpools)] = num_tasks;

  pool->dispense_backend()->do_numa_job([&](int sub_id) {
    const int begin = offsets[static_cast<size_t>(sub_id)];
    const int count = offsets[static_cast<size_t>(sub_id) + 1] - begin;
    if (count > 0) {
      pool->get_subpool(sub_id)->do_work_stealing_job(
          count, nullptr, [&](int local_idx) { fn(begin + local_idx); }, nullptr);
    }
  });
}

// Software IEEE FP16 <-> FP32 & BF16 <-> FP32 helpers for portable weight loading and non-F16C fallbacks
inline float fp16_to_fp32_scalar(uint16_t h) {
#if defined(__F16C__) && (TMAC_SIMD_AVX512BW || TMAC_SIMD_AVX2)
  return _cvtsh_ss(h);
#elif TMAC_SIMD_NEON
  const uint16x4_t v = vdup_n_u16(h);
  return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(v)), 0);
#else
  const uint32_t w = static_cast<uint32_t>(h) << 16;
  const uint32_t sign = w & UINT32_C(0x80000000);
  const uint32_t two_w = w + w;
  const uint32_t exp_offset = UINT32_C(0xE0) << 23;
  const float exp_scale = 0x1.0p-112f;
  uint32_t norm_bits = (two_w >> 4) + exp_offset;
  float norm_val;
  std::memcpy(&norm_val, &norm_bits, sizeof(float));
  norm_val *= exp_scale;
  const uint32_t magic_mask = UINT32_C(126) << 23;
  const float magic_bias = 0.5f;
  uint32_t denorm_bits = (two_w >> 17) | magic_mask;
  float denorm_val;
  std::memcpy(&denorm_val, &denorm_bits, sizeof(float));
  denorm_val -= magic_bias;
  const uint32_t denorm_cutoff = UINT32_C(1) << 27;
  uint32_t res_bits;
  if (two_w < denorm_cutoff) {
    std::memcpy(&res_bits, &denorm_val, sizeof(uint32_t));
  } else {
    std::memcpy(&res_bits, &norm_val, sizeof(uint32_t));
  }
  res_bits |= sign;
  float out;
  std::memcpy(&out, &res_bits, sizeof(float));
  return out;
#endif
}

inline uint16_t fp32_to_fp16_scalar(float f) {
#if defined(__F16C__) && (TMAC_SIMD_AVX512BW || TMAC_SIMD_AVX2)
  return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#elif TMAC_SIMD_NEON
  const float16x4_t h = vcvt_f16_f32(vdupq_n_f32(f));
  return vget_lane_u16(vreinterpret_u16_f16(h), 0);
#else
  uint32_t x;
  std::memcpy(&x, &f, sizeof(uint32_t));
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t odd = (mant >> shift) & 1u;
    return static_cast<uint16_t>(sign | ((mant + half_bit - 1u + odd) >> shift));
  } else if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  const uint32_t odd = (mant >> 13) & 1u;
  mant += 0x00000FFFu + odd;
  if (mant & 0x00800000u) {
    mant = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
#endif
}

inline float bf16_to_fp32_scalar(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

inline uint16_t fp32_to_bf16_scalar(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(uint32_t));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

inline size_t dtype_elem_bytes(TMACDtype dt) {
  switch (dt) {
    case TMACDtype::FP32:
      return 4;
    case TMACDtype::FP16:
    case TMACDtype::BF16:
      return 2;
  }
  return 2;
}

inline float read_elem_as_fp32(const void* base, size_t idx, TMACDtype dt) {
  switch (dt) {
    case TMACDtype::FP32:
      return static_cast<const float*>(base)[idx];
    case TMACDtype::FP16:
      return fp16_to_fp32_scalar(static_cast<const uint16_t*>(base)[idx]);
    case TMACDtype::BF16:
      return bf16_to_fp32_scalar(static_cast<const uint16_t*>(base)[idx]);
  }
  return 0.0f;
}

inline void write_fp32_as_elem(void* base, size_t idx, float val, TMACDtype dt) {
  switch (dt) {
    case TMACDtype::FP32:
      static_cast<float*>(base)[idx] = val;
      return;
    case TMACDtype::FP16:
      static_cast<uint16_t*>(base)[idx] = fp32_to_fp16_scalar(val);
      return;
    case TMACDtype::BF16:
      static_cast<uint16_t*>(base)[idx] = fp32_to_bf16_scalar(val);
      return;
  }
}

// Unpack GPTQ int32 qweight [K_packed, M] or qzeros [K/gs, M_packed] for bits in {1, 2, 3, 4}
inline uint8_t unpack_gptq_qweight(const int32_t* qweight, int M, int bits, int ik, int im) {
  if (bits == 1 || bits == 2 || bits == 4) {
    const int pack_factor = 32 / bits;
    const uint32_t mask = (1u << bits) - 1u;
    const uint32_t word = static_cast<uint32_t>(qweight[static_cast<size_t>(ik / pack_factor) * M + im]);
    return static_cast<uint8_t>((word >> ((ik % pack_factor) * bits)) & mask);
  }
  // 3-bit AutoGPTQ / GPTQModel packing: 32 3-bit values packed into 3 int32 words (96 bits)
  const int blk = ik / 32;
  const int rem = ik % 32;
  const int bit_pos = rem * 3;
  const int word_idx = blk * 3 + (bit_pos / 32);
  const int shift = bit_pos % 32;
  uint64_t val = static_cast<uint32_t>(qweight[static_cast<size_t>(word_idx) * M + im]) >> shift;
  if (shift > 29) {
    const uint64_t hi = static_cast<uint32_t>(qweight[static_cast<size_t>(word_idx + 1) * M + im]);
    val |= (hi << (32 - shift));
  }
  return static_cast<uint8_t>(val & 0x7u);
}

inline uint8_t unpack_gptq_qzero(const int32_t* qzeros, int M, int bits, int ig, int im) {
  if (bits == 1 || bits == 2 || bits == 4) {
    const int pack_factor = 32 / bits;
    const int m_packed = M / pack_factor;
    const uint32_t mask = (1u << bits) - 1u;
    const uint32_t word = static_cast<uint32_t>(qzeros[static_cast<size_t>(ig) * m_packed + (im / pack_factor)]);
    return static_cast<uint8_t>((word >> ((im % pack_factor) * bits)) & mask);
  }
  // 3-bit packing along M: 32 channels -> 3 int32 words
  const int m_words = (M / 32) * 3;
  const int blk = im / 32;
  const int rem = im % 32;
  const int bit_pos = rem * 3;
  const int word_idx = blk * 3 + (bit_pos / 32);
  const int shift = bit_pos % 32;
  const int32_t* row = qzeros + static_cast<size_t>(ig) * m_words;
  uint64_t val = static_cast<uint32_t>(row[word_idx]) >> shift;
  if (shift > 29) {
    val |= (static_cast<uint64_t>(static_cast<uint32_t>(row[word_idx + 1])) << (32 - shift));
  }
  return static_cast<uint8_t>(val & 0x7u);
}

#if TMAC_SIMD_AVX512BW || TMAC_SIMD_AVX2

inline __m256 load8_as_fp32_avx2(const void* ptr, TMACDtype dt) {
  if (dt == TMACDtype::FP32) {
    return _mm256_loadu_ps(static_cast<const float*>(ptr));
  } else if (dt == TMACDtype::FP16) {
#if defined(__F16C__)
    return _mm256_cvtph_ps(_mm_loadu_si128(static_cast<const __m128i*>(ptr)));
#else
    alignas(32) float tmp[8];
    const uint16_t* p = static_cast<const uint16_t*>(ptr);
    for (int i = 0; i < 8; ++i) tmp[i] = fp16_to_fp32_scalar(p[i]);
    return _mm256_load_ps(tmp);
#endif
  } else {
    const __m128i bf = _mm_loadu_si128(static_cast<const __m128i*>(ptr));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf), 16));
  }
}

inline void store8_from_fp32_avx2(void* ptr, __m256 v, TMACDtype dt) {
  if (dt == TMACDtype::FP32) {
    _mm256_storeu_ps(static_cast<float*>(ptr), v);
  } else if (dt == TMACDtype::FP16) {
#if defined(__F16C__)
    _mm_storeu_si128(static_cast<__m128i*>(ptr), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
#else
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, v);
    uint16_t* p = static_cast<uint16_t*>(ptr);
    for (int i = 0; i < 8; ++i) p[i] = fp32_to_fp16_scalar(tmp[i]);
#endif
  } else {
    // Round-to-nearest-even BF16 conversion
    const __m256i bits = _mm256_castps_si256(v);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const __m256i rounded = _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb));
    const __m256i shifted = _mm256_srli_epi32(rounded, 16);
    const __m128i lo = _mm256_castsi256_si128(shifted);
    const __m128i hi = _mm256_extracti128_si256(shifted, 1);
    _mm_storeu_si128(static_cast<__m128i*>(ptr), _mm_packus_epi32(lo, hi));
  }
}

inline float hsum256_ps_avx2(__m256 v) {
  __m128 res = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  res = _mm_add_ps(res, _mm_movehl_ps(res, res));
  res = _mm_add_ss(res, _mm_movehdup_ps(res));
  return _mm_cvtss_f32(res);
}

inline float hmax256_ps_avx2(__m256 v) {
  __m128 res = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  res = _mm_max_ps(res, _mm_movehl_ps(res, res));
  res = _mm_max_ss(res, _mm_movehdup_ps(res));
  return _mm_cvtss_f32(res);
}

// Deinterleave 32 consecutive elements (8 groups of 4) into vec_b0..vec_b3 without vpgatherdd
inline void load_deinterleave_32_g4_avx2(const uint8_t* base_bytes, TMACDtype dt, __m256& b0, __m256& b1, __m256& b2,
                                         __m256& b3) {
  const size_t step8 = 8 * dtype_elem_bytes(dt);
  const __m256 u0 = load8_as_fp32_avx2(base_bytes + 0 * step8, dt);
  const __m256 u1 = load8_as_fp32_avx2(base_bytes + 1 * step8, dt);
  const __m256 u2 = load8_as_fp32_avx2(base_bytes + 2 * step8, dt);
  const __m256 u3 = load8_as_fp32_avx2(base_bytes + 3 * step8, dt);

  const __m256 r0 = _mm256_permute2f128_ps(u0, u2, 0x20);
  const __m256 r1 = _mm256_permute2f128_ps(u0, u2, 0x31);
  const __m256 r2 = _mm256_permute2f128_ps(u1, u3, 0x20);
  const __m256 r3 = _mm256_permute2f128_ps(u1, u3, 0x31);

  const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
  const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
  const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
  const __m256 t3 = _mm256_unpackhi_ps(r2, r3);

  b0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  b1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  b2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  b3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
}

inline void quantize_store_lut_chunk32_avx2(__m256 b0, __m256 b1, __m256 b2, __m256 b3, float inv_scale,
                                            int8_t* qlut_dst, float& bias_acc) {
  __m256 vec_lut[16];
  const __m256 zero = _mm256_setzero_ps();

  const __m256 s01_p = _mm256_add_ps(b0, b1);
  const __m256 s01_m = _mm256_sub_ps(b0, b1);
  const __m256 s23_p = _mm256_add_ps(b2, b3);
  const __m256 s23_m = _mm256_sub_ps(b2, b3);

  // Odd indices g = 1, 3, ..., 15 (bit0 = +b0, bit1 = +-b1, bit2 = +-b2, bit3 = +-b3)
  vec_lut[1] = _mm256_sub_ps(s01_m, s23_p);   // +b0 - b1 - b2 - b3
  vec_lut[3] = _mm256_sub_ps(s01_p, s23_p);   // +b0 + b1 - b2 - b3
  vec_lut[5] = _mm256_add_ps(s01_m, s23_m);   // +b0 - b1 + b2 - b3
  vec_lut[7] = _mm256_add_ps(s01_p, s23_m);   // +b0 + b1 + b2 - b3
  vec_lut[9] = _mm256_sub_ps(s01_m, s23_m);   // +b0 - b1 - b2 + b3
  vec_lut[11] = _mm256_sub_ps(s01_p, s23_m);  // +b0 + b1 - b2 + b3
  vec_lut[13] = _mm256_add_ps(s01_m, s23_p);  // +b0 - b1 + b2 + b3
  vec_lut[15] = _mm256_add_ps(s01_p, s23_p);  // +b0 + b1 + b2 + b3

  TMAC_UNROLL
  for (int g = 0; g < 16; g += 2) {
    vec_lut[g] = _mm256_sub_ps(zero, vec_lut[15 - g]);
  }

  bias_acc += hsum256_ps_avx2(vec_lut[0]);

  const __m256 vscale = _mm256_set1_ps(inv_scale);
  const __m256i shuf = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13,
                                        2, 6, 10, 14, 3, 7, 11, 15);
  __m256i vec_qlut[4];
  TMAC_UNROLL
  for (int g = 0; g < 4; ++g) {
    __m256i i0 = _mm256_cvtps_epi32(
        _mm256_round_ps(_mm256_mul_ps(vec_lut[g * 4 + 0], vscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    __m256i i1 = _mm256_cvtps_epi32(
        _mm256_round_ps(_mm256_mul_ps(vec_lut[g * 4 + 1], vscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    __m256i i2 = _mm256_cvtps_epi32(
        _mm256_round_ps(_mm256_mul_ps(vec_lut[g * 4 + 2], vscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    __m256i i3 = _mm256_cvtps_epi32(
        _mm256_round_ps(_mm256_mul_ps(vec_lut[g * 4 + 3], vscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));

    i0 = _mm256_packs_epi32(i0, i1);
    i2 = _mm256_packs_epi32(i2, i3);
    i0 = _mm256_packs_epi16(i0, i2);
    vec_qlut[g] = _mm256_shuffle_epi8(i0, shuf);
  }

  // In-lane 4x4 epi32 transpose + 4x 256-bit stores (replaces 32x _mm256_extract_epi32)
  const __m256i u0 = _mm256_unpacklo_epi32(vec_qlut[0], vec_qlut[1]);
  const __m256i u1 = _mm256_unpackhi_epi32(vec_qlut[0], vec_qlut[1]);
  const __m256i u2 = _mm256_unpacklo_epi32(vec_qlut[2], vec_qlut[3]);
  const __m256i u3 = _mm256_unpackhi_epi32(vec_qlut[2], vec_qlut[3]);

  const __m256i row04 = _mm256_unpacklo_epi64(u0, u2);
  const __m256i row15 = _mm256_unpackhi_epi64(u0, u2);
  const __m256i row26 = _mm256_unpacklo_epi64(u1, u3);
  const __m256i row37 = _mm256_unpackhi_epi64(u1, u3);

  _mm256_storeu_si256(reinterpret_cast<__m256i*>(qlut_dst + 0), _mm256_permute2x128_si256(row04, row15, 0x20));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(qlut_dst + 32), _mm256_permute2x128_si256(row26, row37, 0x20));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(qlut_dst + 64), _mm256_permute2x128_si256(row04, row15, 0x31));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(qlut_dst + 96), _mm256_permute2x128_si256(row26, row37, 0x31));
}

void lut_ctor_one_group_avx2(const uint8_t* b_group_bytes, TMACDtype io_dtype, int act_group_size, int8_t* qlut_group,
                             float* out_scale, float* out_bias) {
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  const size_t bytes32 = 32 * dtype_elem_bytes(io_dtype);

  if (act_group_size == 64) {
    __m256 b0_0, b1_0, b2_0, b3_0;
    __m256 b0_1, b1_1, b2_1, b3_1;
    load_deinterleave_32_g4_avx2(b_group_bytes, io_dtype, b0_0, b1_0, b2_0, b3_0);
    load_deinterleave_32_g4_avx2(b_group_bytes + bytes32, io_dtype, b0_1, b1_1, b2_1, b3_1);

    const __m256 abssum0 = _mm256_add_ps(_mm256_add_ps(_mm256_andnot_ps(sign_mask, b0_0),
                                                       _mm256_andnot_ps(sign_mask, b1_0)),
                                         _mm256_add_ps(_mm256_andnot_ps(sign_mask, b2_0),
                                                       _mm256_andnot_ps(sign_mask, b3_0)));
    const __m256 abssum1 = _mm256_add_ps(_mm256_add_ps(_mm256_andnot_ps(sign_mask, b0_1),
                                                       _mm256_andnot_ps(sign_mask, b1_1)),
                                         _mm256_add_ps(_mm256_andnot_ps(sign_mask, b2_1),
                                                       _mm256_andnot_ps(sign_mask, b3_1)));
    const float scale = hmax256_ps_avx2(_mm256_max_ps(abssum0, abssum1)) / 127.0f;
    const float inv_scale = (scale != 0.0f) ? (1.0f / scale) : 0.0f;
    float bias = 0.0f;
    quantize_store_lut_chunk32_avx2(b0_0, b1_0, b2_0, b3_0, inv_scale, qlut_group, bias);
    quantize_store_lut_chunk32_avx2(b0_1, b1_1, b2_1, b3_1, inv_scale, qlut_group + 128, bias);
    *out_scale = scale;
    *out_bias = bias;
  } else {
    // General multiple of 32 (e.g. act_group_size == 32)
    __m256 vmax = _mm256_setzero_ps();
    const int chunks = act_group_size / 32;
    for (int c = 0; c < chunks; ++c) {
      __m256 b0, b1, b2, b3;
      load_deinterleave_32_g4_avx2(b_group_bytes + static_cast<size_t>(c) * bytes32, io_dtype, b0, b1, b2, b3);
      const __m256 abssum = _mm256_add_ps(
          _mm256_add_ps(_mm256_andnot_ps(sign_mask, b0), _mm256_andnot_ps(sign_mask, b1)),
          _mm256_add_ps(_mm256_andnot_ps(sign_mask, b2), _mm256_andnot_ps(sign_mask, b3)));
      vmax = _mm256_max_ps(vmax, abssum);
    }
    const float scale = hmax256_ps_avx2(vmax) / 127.0f;
    const float inv_scale = (scale != 0.0f) ? (1.0f / scale) : 0.0f;
    float bias = 0.0f;
    for (int c = 0; c < chunks; ++c) {
      __m256 b0, b1, b2, b3;
      load_deinterleave_32_g4_avx2(b_group_bytes + static_cast<size_t>(c) * bytes32, io_dtype, b0, b1, b2, b3);
      quantize_store_lut_chunk32_avx2(b0, b1, b2, b3, inv_scale, qlut_group + c * 128, bias);
    }
    *out_scale = scale;
    *out_bias = bias;
  }
}

inline __m256 load8_fp16_ptr_avx2(const uint16_t* ptr) {
#if defined(__F16C__)
  return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
#else
  alignas(32) float tmp[8];
  for (int i = 0; i < 8; ++i) tmp[i] = fp16_to_fp32_scalar(ptr[i]);
  return _mm256_load_ps(tmp);
#endif
}

// Fast-math-safe AVX2 exp(x) + SiLU(gate) * up (~2e-6 max relative error, clamped so -ffast-math never produces NaN)
inline __m256 silu_mul_ps_avx2(__m256 gate, __m256 up) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 one = _mm256_set1_ps(1.0f);
  __m256 x = _mm256_sub_ps(zero, gate);
  x = _mm256_max_ps(_mm256_set1_ps(-87.3f), _mm256_min_ps(_mm256_set1_ps(87.3f), x));

  const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
  const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);

  const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(n, ln2_hi, x);
  r = _mm256_fnmadd_ps(n, ln2_lo, r);

  __m256 p = _mm256_set1_ps(1.0f / 120.0f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
  p = _mm256_fmadd_ps(p, r, one);
  p = _mm256_fmadd_ps(p, r, one);

  const __m256i pow2n = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
  const __m256 exp_neg_g = _mm256_mul_ps(p, _mm256_castsi256_ps(pow2n));
  const __m256 silu_g = _mm256_div_ps(gate, _mm256_add_ps(one, exp_neg_g));
  return _mm256_mul_ps(silu_g, up);
}

inline __m256 gather_one_g8_avx2(int bits, const float* cbits, int g8) {
  const __m256 vhalf = _mm256_set1_ps(0.5f);
  if (bits == 2) {
    return _mm256_fmadd_ps(_mm256_load_ps(cbits + g8 * 16 + 0), vhalf, _mm256_load_ps(cbits + g8 * 16 + 8));
  } else if (bits == 4) {
    __m256 acc = _mm256_fmadd_ps(_mm256_load_ps(cbits + g8 * 32 + 0), vhalf, _mm256_load_ps(cbits + g8 * 32 + 8));
    acc = _mm256_fmadd_ps(_mm256_load_ps(cbits + g8 * 32 + 16), _mm256_set1_ps(2.0f), acc);
    return _mm256_fmadd_ps(_mm256_load_ps(cbits + g8 * 32 + 24), _mm256_set1_ps(4.0f), acc);
  } else if (bits == 3) {
    __m256 acc = _mm256_fmadd_ps(_mm256_load_ps(cbits + g8 * 24 + 0), vhalf, _mm256_load_ps(cbits + g8 * 24 + 8));
    return _mm256_fmadd_ps(_mm256_load_ps(cbits + g8 * 24 + 16), _mm256_set1_ps(2.0f), acc);
  } else {
    return _mm256_mul_ps(_mm256_load_ps(cbits + g8 * 8), vhalf);
  }
}

#if TMAC_SIMD_AVX512BW

inline void store16_from_fp32_avx512(void* ptr, __m512 v, TMACDtype dt) {
  if (dt == TMACDtype::FP32) {
    _mm512_storeu_ps(static_cast<float*>(ptr), v);
  } else if (dt == TMACDtype::FP16) {
    _mm256_storeu_si256(static_cast<__m256i*>(ptr), _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
  } else {
    const __m512i bits = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    const __m512i rounded = _mm512_add_epi32(bits, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    const __m512i shifted = _mm512_srli_epi32(rounded, 16);
    _mm256_storeu_si256(static_cast<__m256i*>(ptr), _mm512_cvtepi32_epi16(shifted));
  }
}

inline __m512 load16_pair_fp16_avx512(const uint16_t* ptr_lo8, const uint16_t* ptr_hi8) {
  if (ptr_lo8 == ptr_hi8) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr_lo8));
    return _mm512_cvtph_ps(_mm256_broadcastsi128_si256(h));
  }
  const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr_lo8));
  const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr_hi8));
  return _mm512_cvtph_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(h0), h1, 1));
}

// Port-balanced 512-bit AVX-512BW T-MAC table-lookup kernel (`_mm512_shuffle_epi8`, 64 lookups/inst)
template <int Kfactor, int Bits, int ActK, bool ZeroPoint, bool OneScale, int NTok>
inline void tbl_g4_int8_float_update_avx512bw(int bm, float* __restrict__ cbits_base, int cbits_stride,
                                              const int8_t* const* __restrict__ luts, const uint8_t* __restrict__ a,
                                              const uint16_t* __restrict__ scales, float one_scale_val,
                                              const float* const* __restrict__ lut_scales,
                                              const float* const* __restrict__ lut_biases) {
  const __m512i nib_shift = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4);
  const __m512i nib_mask = _mm512_set1_epi8(0x0f);
  const __m512i ones_u8 = _mm512_set1_epi8(1);
  const __m512i perm_0123 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
  const __m512i perm_4567 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);

  __m512i vec_lut[NTok][Kfactor];
  TMAC_UNROLL
  for (int t = 0; t < NTok; ++t) {
  TMAC_UNROLL
    for (int k = 0; k < Kfactor; ++k) {
      vec_lut[t][k] =
          _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(luts[t] + k * 16)));
    }
  }

  const int blk64_count = (bm + 63) / 64;
  for (int blk64 = 0; blk64 < blk64_count; ++blk64) {
    const uint8_t* a_blk = a + static_cast<size_t>(blk64) * static_cast<size_t>(Kfactor) * 32;
    const int bit_off = blk64 * 64;
    const int b8_base = blk64 * 8;
    const bool full64 = (bit_off + 64 <= bm);

    const __mmask16 m01 = static_cast<__mmask16>((((b8_base + 0) % Bits == 0) ? 0x00FFu : 0u) |
                                                 (((b8_base + 1) % Bits == 0) ? 0xFF00u : 0u));
    const __mmask16 m23 = static_cast<__mmask16>((((b8_base + 2) % Bits == 0) ? 0x00FFu : 0u) |
                                                 (((b8_base + 3) % Bits == 0) ? 0xFF00u : 0u));
    const __mmask16 m45 = static_cast<__mmask16>((((b8_base + 4) % Bits == 0) ? 0x00FFu : 0u) |
                                                 (((b8_base + 5) % Bits == 0) ? 0xFF00u : 0u));
    const __mmask16 m67 = static_cast<__mmask16>((((b8_base + 6) % Bits == 0) ? 0x00FFu : 0u) |
                                                 (((b8_base + 7) % Bits == 0) ? 0xFF00u : 0u));

    __m512 vec_c0[NTok], vec_c1[NTok], vec_c2[NTok], vec_c3[NTok];
    float partial_sum[NTok];
  TMAC_UNROLL
    for (int t = 0; t < NTok; ++t) {
      partial_sum[t] = -0.0f;
    }

    for (int kk = 0; kk < Kfactor; kk += ActK) {
      __m512i acc_even[NTok];
      __m512i acc_odd[NTok];

  TMAC_UNROLL
      for (int k = 0; k < ActK; k += 2) {
        const __m512i raw0 = _mm512_broadcast_i64x4(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_blk + (kk + k) * 32)));
        const __m512i raw1 = _mm512_broadcast_i64x4(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_blk + (kk + k + 1) * 32)));
        const __m512i vec_a0 = _mm512_and_si512(_mm512_srlv_epi32(raw0, nib_shift), nib_mask);
        const __m512i vec_a1 = _mm512_and_si512(_mm512_srlv_epi32(raw1, nib_shift), nib_mask);

  TMAC_UNROLL
        for (int t = 0; t < NTok; ++t) {
          const __m512i v0 = _mm512_shuffle_epi8(vec_lut[t][kk + k], vec_a0);
          const __m512i v1 = _mm512_shuffle_epi8(vec_lut[t][kk + k + 1], vec_a1);
          const __m512i pe = _mm512_maddubs_epi16(ones_u8, _mm512_unpacklo_epi8(v0, v1));
          const __m512i po = _mm512_maddubs_epi16(ones_u8, _mm512_unpackhi_epi8(v0, v1));
          if (k == 0) {
            acc_even[t] = pe;
            acc_odd[t] = po;
          } else {
            acc_even[t] = _mm512_add_epi16(acc_even[t], pe);
            acc_odd[t] = _mm512_add_epi16(acc_odd[t], po);
          }
        }
      }

  TMAC_UNROLL
      for (int t = 0; t < NTok; ++t) {
        const __m512i p0123 = _mm512_permutex2var_epi64(acc_even[t], perm_0123, acc_odd[t]);
        const __m512i p4567 = _mm512_permutex2var_epi64(acc_even[t], perm_4567, acc_odd[t]);

        const __m512 v01 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(p0123)));
        const __m512 v23 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(p0123, 1)));
        const __m512 v45 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(p4567)));
        const __m512 v67 = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(p4567, 1)));

        const float lut_s = lut_scales[t][kk / ActK];
        const float lut_b = lut_biases[t][kk / ActK];
        if constexpr (ZeroPoint) {
          partial_sum[t] += lut_b;
        }
        const __m512 vs = _mm512_set1_ps(lut_s);
        const __m512 vb = _mm512_set1_ps(lut_b);

        const __m512 r0 = (m01 == 0) ? _mm512_mul_ps(v01, vs) : _mm512_fmadd_ps(v01, vs, _mm512_maskz_mov_ps(m01, vb));
        const __m512 r1 = (m23 == 0) ? _mm512_mul_ps(v23, vs) : _mm512_fmadd_ps(v23, vs, _mm512_maskz_mov_ps(m23, vb));
        const __m512 r2 = (m45 == 0) ? _mm512_mul_ps(v45, vs) : _mm512_fmadd_ps(v45, vs, _mm512_maskz_mov_ps(m45, vb));
        const __m512 r3 = (m67 == 0) ? _mm512_mul_ps(v67, vs) : _mm512_fmadd_ps(v67, vs, _mm512_maskz_mov_ps(m67, vb));

        if (kk == 0) {
          vec_c0[t] = r0;
          vec_c1[t] = r1;
          vec_c2[t] = r2;
          vec_c3[t] = r3;
        } else {
          vec_c0[t] = _mm512_add_ps(vec_c0[t], r0);
          vec_c1[t] = _mm512_add_ps(vec_c1[t], r1);
          vec_c2[t] = _mm512_add_ps(vec_c2[t], r2);
          vec_c3[t] = _mm512_add_ps(vec_c3[t], r3);
        }
      }
    }

    if constexpr (ZeroPoint) {
      const uint16_t* s0_lo = scales + ((b8_base + 0) / Bits) * 16;
      const uint16_t* s0_hi = scales + ((b8_base + 1) / Bits) * 16;
      const uint16_t* s1_lo = scales + ((b8_base + 2) / Bits) * 16;
      const uint16_t* s1_hi = scales + ((b8_base + 3) / Bits) * 16;
      const __m512 vec_s0 = load16_pair_fp16_avx512(s0_lo, s0_hi);
      const __m512 vec_z0 = load16_pair_fp16_avx512(s0_lo + 8, s0_hi + 8);
      const __m512 vec_s1 = load16_pair_fp16_avx512(s1_lo, s1_hi);
      const __m512 vec_z1 = load16_pair_fp16_avx512(s1_lo + 8, s1_hi + 8);

      __m512 vec_s2 = _mm512_setzero_ps();
      __m512 vec_z2 = _mm512_setzero_ps();
      __m512 vec_s3 = _mm512_setzero_ps();
      __m512 vec_z3 = _mm512_setzero_ps();
      if (full64) {
        const uint16_t* s2_lo = scales + ((b8_base + 4) / Bits) * 16;
        const uint16_t* s2_hi = scales + ((b8_base + 5) / Bits) * 16;
        const uint16_t* s3_lo = scales + ((b8_base + 6) / Bits) * 16;
        const uint16_t* s3_hi = scales + ((b8_base + 7) / Bits) * 16;
        vec_s2 = load16_pair_fp16_avx512(s2_lo, s2_hi);
        vec_z2 = load16_pair_fp16_avx512(s2_lo + 8, s2_hi + 8);
        vec_s3 = load16_pair_fp16_avx512(s3_lo, s3_hi);
        vec_z3 = load16_pair_fp16_avx512(s3_lo + 8, s3_hi + 8);
      }

  TMAC_UNROLL
      for (int t = 0; t < NTok; ++t) {
        float* c = cbits_base + t * cbits_stride + bit_off;
        const __m512 vps = _mm512_set1_ps(partial_sum[t] * 2.0f);
        __m512 c0 = _mm512_fmadd_ps(vec_c0[t], vec_s0, _mm512_load_ps(c + 0));
        __m512 c1 = _mm512_fmadd_ps(vec_c1[t], vec_s1, _mm512_load_ps(c + 16));
        if (m01 != 0) c0 = _mm512_mask3_fmadd_ps(vec_z0, vps, c0, m01);
        if (m23 != 0) c1 = _mm512_mask3_fmadd_ps(vec_z1, vps, c1, m23);
        _mm512_store_ps(c + 0, c0);
        _mm512_store_ps(c + 16, c1);

        if (full64) {
          __m512 c2 = _mm512_fmadd_ps(vec_c2[t], vec_s2, _mm512_load_ps(c + 32));
          __m512 c3 = _mm512_fmadd_ps(vec_c3[t], vec_s3, _mm512_load_ps(c + 48));
          if (m45 != 0) c2 = _mm512_mask3_fmadd_ps(vec_z2, vps, c2, m45);
          if (m67 != 0) c3 = _mm512_mask3_fmadd_ps(vec_z3, vps, c3, m67);
          _mm512_store_ps(c + 32, c2);
          _mm512_store_ps(c + 48, c3);
        }
      }
    } else if constexpr (OneScale) {
      const __m512 vec_s = _mm512_set1_ps(one_scale_val);
  TMAC_UNROLL
      for (int t = 0; t < NTok; ++t) {
        float* c = cbits_base + t * cbits_stride + bit_off;
        _mm512_store_ps(c + 0, _mm512_fmadd_ps(vec_c0[t], vec_s, _mm512_load_ps(c + 0)));
        _mm512_store_ps(c + 16, _mm512_fmadd_ps(vec_c1[t], vec_s, _mm512_load_ps(c + 16)));
        if (full64) {
          _mm512_store_ps(c + 32, _mm512_fmadd_ps(vec_c2[t], vec_s, _mm512_load_ps(c + 32)));
          _mm512_store_ps(c + 48, _mm512_fmadd_ps(vec_c3[t], vec_s, _mm512_load_ps(c + 48)));
        }
      }
    } else {
      const __m512 vec_s0 = load16_pair_fp16_avx512(scales + ((b8_base + 0) / Bits) * 8,
                                                    scales + ((b8_base + 1) / Bits) * 8);
      const __m512 vec_s1 = load16_pair_fp16_avx512(scales + ((b8_base + 2) / Bits) * 8,
                                                    scales + ((b8_base + 3) / Bits) * 8);
      __m512 vec_s2 = _mm512_setzero_ps();
      __m512 vec_s3 = _mm512_setzero_ps();
      if (full64) {
        vec_s2 = load16_pair_fp16_avx512(scales + ((b8_base + 4) / Bits) * 8,
                                         scales + ((b8_base + 5) / Bits) * 8);
        vec_s3 = load16_pair_fp16_avx512(scales + ((b8_base + 6) / Bits) * 8,
                                         scales + ((b8_base + 7) / Bits) * 8);
      }
  TMAC_UNROLL
      for (int t = 0; t < NTok; ++t) {
        float* c = cbits_base + t * cbits_stride + bit_off;
        _mm512_store_ps(c + 0, _mm512_fmadd_ps(vec_c0[t], vec_s0, _mm512_load_ps(c + 0)));
        _mm512_store_ps(c + 16, _mm512_fmadd_ps(vec_c1[t], vec_s1, _mm512_load_ps(c + 16)));
        if (full64) {
          _mm512_store_ps(c + 32, _mm512_fmadd_ps(vec_c2[t], vec_s2, _mm512_load_ps(c + 32)));
          _mm512_store_ps(c + 48, _mm512_fmadd_ps(vec_c3[t], vec_s3, _mm512_load_ps(c + 48)));
        }
      }
    }
  }
}

// Fast-math-safe 512-bit AVX-512F exp(x) + SiLU(gate) * up (16 channels per instruction)
inline __m512 silu_mul_ps_avx512(__m512 gate, __m512 up) {
  const __m512 zero = _mm512_setzero_ps();
  const __m512 one = _mm512_set1_ps(1.0f);
  __m512 x = _mm512_sub_ps(zero, gate);
  x = _mm512_max_ps(_mm512_set1_ps(-87.3f), _mm512_min_ps(_mm512_set1_ps(87.3f), x));

  const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
  const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
  const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);

  const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(n, ln2_hi, x);
  r = _mm512_fnmadd_ps(n, ln2_lo, r);

  __m512 p = _mm512_set1_ps(1.0f / 120.0f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
  p = _mm512_fmadd_ps(p, r, one);
  p = _mm512_fmadd_ps(p, r, one);

  const __m512i pow2n = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23);
  const __m512 exp_neg_g = _mm512_mul_ps(p, _mm512_castsi512_ps(pow2n));
  const __m512 silu_g = _mm512_div_ps(gate, _mm512_add_ps(one, exp_neg_g));
  return _mm512_mul_ps(silu_g, up);
}

inline __m512 gather_one_g16_avx512(int bits, const float* cbits, int g16) {
  const __m512 vhalf = _mm512_set1_ps(0.5f);
  if (bits == 2) {
    const __m512 u0 = _mm512_load_ps(cbits + g16 * 32 + 0);
    const __m512 u1 = _mm512_load_ps(cbits + g16 * 32 + 16);
    const __m512 b0 = _mm512_shuffle_f32x4(u0, u1, _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 b1 = _mm512_shuffle_f32x4(u0, u1, _MM_SHUFFLE(3, 2, 3, 2));
    return _mm512_fmadd_ps(b0, vhalf, b1);
  } else if (bits == 4) {
    const __m512 u0 = _mm512_load_ps(cbits + g16 * 64 + 0);
    const __m512 u1 = _mm512_load_ps(cbits + g16 * 64 + 16);
    const __m512 u2 = _mm512_load_ps(cbits + g16 * 64 + 32);
    const __m512 u3 = _mm512_load_ps(cbits + g16 * 64 + 48);
    const __m512 b0 = _mm512_shuffle_f32x4(u0, u2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 b1 = _mm512_shuffle_f32x4(u0, u2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m512 b2 = _mm512_shuffle_f32x4(u1, u3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 b3 = _mm512_shuffle_f32x4(u1, u3, _MM_SHUFFLE(3, 2, 3, 2));
    __m512 acc = _mm512_fmadd_ps(b0, vhalf, b1);
    acc = _mm512_fmadd_ps(b2, _mm512_set1_ps(2.0f), acc);
    return _mm512_fmadd_ps(b3, _mm512_set1_ps(4.0f), acc);
  } else {
    return _mm512_mul_ps(_mm512_load_ps(cbits + g16 * 16), vhalf);
  }
}

inline void gather_cbits_and_store_avx512bw(int m_tile, int bits, const float* cbits, uint8_t* out_tile_bytes,
                                            TMACDtype io_dtype) {
  if (bits == 3) {
    const size_t step8 = 8 * dtype_elem_bytes(io_dtype);
    for (int g8 = 0; g8 < m_tile / 8; ++g8) {
      store8_from_fp32_avx2(out_tile_bytes + static_cast<size_t>(g8) * step8, gather_one_g8_avx2(3, cbits, g8),
                            io_dtype);
    }
    return;
  }
  const size_t step16 = 16 * dtype_elem_bytes(io_dtype);
  for (int g16 = 0; g16 < m_tile / 16; ++g16) {
    store16_from_fp32_avx512(out_tile_bytes + static_cast<size_t>(g16) * step16,
                             gather_one_g16_avx512(bits, cbits, g16), io_dtype);
  }
}

inline void gather_cbits_swiglu_and_store_avx512bw(int m_tile, int bits, const float* cbits_gate, const float* cbits_up,
                                                   uint8_t* out_tile_bytes, TMACDtype io_dtype) {
  if (bits == 3) {
    const size_t step8 = 8 * dtype_elem_bytes(io_dtype);
    for (int g8 = 0; g8 < m_tile / 8; ++g8) {
      const __m256 vg = gather_one_g8_avx2(3, cbits_gate, g8);
      const __m256 vu = gather_one_g8_avx2(3, cbits_up, g8);
      store8_from_fp32_avx2(out_tile_bytes + static_cast<size_t>(g8) * step8, silu_mul_ps_avx2(vg, vu), io_dtype);
    }
    return;
  }
  const size_t step16 = 16 * dtype_elem_bytes(io_dtype);
  for (int g16 = 0; g16 < m_tile / 16; ++g16) {
    const __m512 vg = gather_one_g16_avx512(bits, cbits_gate, g16);
    const __m512 vu = gather_one_g16_avx512(bits, cbits_up, g16);
    store16_from_fp32_avx512(out_tile_bytes + static_cast<size_t>(g16) * step16, silu_mul_ps_avx512(vg, vu), io_dtype);
  }
}

#elif TMAC_SIMD_AVX2

// Port-balanced AVX2 T-MAC table-lookup kernel for N_TOK in {1, 2, 4} tokens simultaneously
template <int Kfactor, int Bits, int ActK, bool ZeroPoint, bool OneScale, int NTok>
inline void tbl_g4_int8_float_update_avx2(int bm, float* __restrict__ cbits_base, int cbits_stride,
                                          const int8_t* const* __restrict__ luts, const uint8_t* __restrict__ a,
                                          const uint16_t* __restrict__ scales, float one_scale_val,
                                          const float* const* __restrict__ lut_scales,
                                          const float* const* __restrict__ lut_biases) {
  const __m256i nib_shift = _mm256_set_epi32(4, 4, 4, 4, 0, 0, 0, 0);
  const __m256i nib_mask = _mm256_set1_epi8(0x0f);
  const __m256i ones_u8 = _mm256_set1_epi8(1);

  __m256i vec_lut[NTok][Kfactor];
  TMAC_UNROLL
  for (int t = 0; t < NTok; ++t) {
  TMAC_UNROLL
    for (int k = 0; k < Kfactor; ++k) {
      vec_lut[t][k] = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(luts[t] + k * 16)));
    }
  }

  for (int i = 0; i < bm / 2; i += 16) {
    __m256 vec_c0[NTok], vec_c1[NTok], vec_c2[NTok], vec_c3[NTok];
    float partial_sum[NTok];
  TMAC_UNROLL
    for (int t = 0; t < NTok; ++t) {
      partial_sum[t] = -0.0f;
    }

    for (int kk = 0; kk < Kfactor; kk += ActK) {
      __m256i acc02[NTok];
      __m256i acc13[NTok];

  TMAC_UNROLL
      for (int k = 0; k < ActK; k += 2) {
        const __m256i raw0 = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i * Kfactor + (kk + k) * 16)));
        const __m256i raw1 = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i * Kfactor + (kk + k + 1) * 16)));
        const __m256i vec_a0 = _mm256_and_si256(_mm256_srlv_epi32(raw0, nib_shift), nib_mask);
        const __m256i vec_a1 = _mm256_and_si256(_mm256_srlv_epi32(raw1, nib_shift), nib_mask);

  TMAC_UNROLL
        for (int t = 0; t < NTok; ++t) {
          const __m256i v0 = _mm256_shuffle_epi8(vec_lut[t][kk + k], vec_a0);
          const __m256i v1 = _mm256_shuffle_epi8(vec_lut[t][kk + k + 1], vec_a1);
          const __m256i p02 = _mm256_maddubs_epi16(ones_u8, _mm256_unpacklo_epi8(v0, v1));
          const __m256i p13 = _mm256_maddubs_epi16(ones_u8, _mm256_unpackhi_epi8(v0, v1));
          if (k == 0) {
            acc02[t] = p02;
            acc13[t] = p13;
          } else {
            acc02[t] = _mm256_add_epi16(acc02[t], p02);
            acc13[t] = _mm256_add_epi16(acc13[t], p13);
          }
        }
      }

      const int b8_0 = (i / 4);
      const int b8_1 = (i / 4 + 1);
      const int b8_2 = (i / 4 + 2);
      const int b8_3 = (i / 4 + 3);

  TMAC_UNROLL
      for (int t = 0; t < NTok; ++t) {
        const __m256 v_ll = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc02[t])));
        const __m256 v_lh = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc13[t])));
        const __m256 v_hl = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc02[t], 1)));
        const __m256 v_hh = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc13[t], 1)));

        const float lut_s = lut_scales[t][kk / ActK];
        const float lut_b = lut_biases[t][kk / ActK];
        if constexpr (ZeroPoint) {
          partial_sum[t] += lut_b;
        }
        const __m256 vs = _mm256_set1_ps(lut_s);
        const __m256 vb = _mm256_set1_ps(lut_b);

        const __m256 r0 = (b8_0 % Bits != 0) ? _mm256_mul_ps(v_ll, vs) : _mm256_fmadd_ps(v_ll, vs, vb);
        const __m256 r1 = (b8_1 % Bits != 0) ? _mm256_mul_ps(v_lh, vs) : _mm256_fmadd_ps(v_lh, vs, vb);
        const __m256 r2 = (b8_2 % Bits != 0) ? _mm256_mul_ps(v_hl, vs) : _mm256_fmadd_ps(v_hl, vs, vb);
        const __m256 r3 = (b8_3 % Bits != 0) ? _mm256_mul_ps(v_hh, vs) : _mm256_fmadd_ps(v_hh, vs, vb);

        if (kk == 0) {
          vec_c0[t] = r0;
          vec_c1[t] = r1;
          vec_c2[t] = r2;
          vec_c3[t] = r3;
        } else {
          vec_c0[t] = _mm256_add_ps(vec_c0[t], r0);
          vec_c1[t] = _mm256_add_ps(vec_c1[t], r1);
          vec_c2[t] = _mm256_add_ps(vec_c2[t], r2);
          vec_c3[t] = _mm256_add_ps(vec_c3[t], r3);
        }
      }
    }

    const int b8_0 = (i / 4);
    const int b8_1 = (i / 4 + 1);
    const int b8_2 = (i / 4 + 2);
    const int b8_3 = (i / 4 + 3);

    if constexpr (ZeroPoint) {
      const __m256 vec_s0 = load8_fp16_ptr_avx2(scales + (b8_0 / Bits) * 16);
      const __m256 vec_s1 = load8_fp16_ptr_avx2(scales + (b8_1 / Bits) * 16);
      const __m256 vec_s2 = load8_fp16_ptr_avx2(scales + (b8_2 / Bits) * 16);
      const __m256 vec_s3 = load8_fp16_ptr_avx2(scales + (b8_3 / Bits) * 16);
      const __m256 vec_z0 = load8_fp16_ptr_avx2(scales + (b8_0 / Bits) * 16 + 8);
      const __m256 vec_z1 = load8_fp16_ptr_avx2(scales + (b8_1 / Bits) * 16 + 8);
      const __m256 vec_z2 = load8_fp16_ptr_avx2(scales + (b8_2 / Bits) * 16 + 8);
      const __m256 vec_z3 = load8_fp16_ptr_avx2(scales + (b8_3 / Bits) * 16 + 8);

  TMAC_UNROLL
      for (int t = 0; t < NTok; ++t) {
        float* c = cbits_base + t * cbits_stride;
        __m256 c0 = _mm256_fmadd_ps(vec_c0[t], vec_s0, _mm256_load_ps(c + i * 2));
        __m256 c1 = _mm256_fmadd_ps(vec_c1[t], vec_s1, _mm256_load_ps(c + i * 2 + 8));
        __m256 c2 = _mm256_fmadd_ps(vec_c2[t], vec_s2, _mm256_load_ps(c + i * 2 + 16));
        __m256 c3 = _mm256_fmadd_ps(vec_c3[t], vec_s3, _mm256_load_ps(c + i * 2 + 24));
        const __m256 vps = _mm256_set1_ps(partial_sum[t] * 2.0f);
        if (b8_0 % Bits == 0) c0 = _mm256_fmadd_ps(vec_z0, vps, c0);
        if (b8_1 % Bits == 0) c1 = _mm256_fmadd_ps(vec_z1, vps, c1);
        if (b8_2 % Bits == 0) c2 = _mm256_fmadd_ps(vec_z2, vps, c2);
        if (b8_3 % Bits == 0) c3 = _mm256_fmadd_ps(vec_z3, vps, c3);
        _mm256_store_ps(c + i * 2, c0);
        _mm256_store_ps(c + i * 2 + 8, c1);
        _mm256_store_ps(c + i * 2 + 16, c2);
        _mm256_store_ps(c + i * 2 + 24, c3);
      }
    } else if constexpr (OneScale) {
      const __m256 vec_s = _mm256_set1_ps(one_scale_val);
  TMAC_UNROLL
      for (int t = 0; t < NTok; ++t) {
        float* c = cbits_base + t * cbits_stride;
        _mm256_store_ps(c + i * 2, _mm256_fmadd_ps(vec_c0[t], vec_s, _mm256_load_ps(c + i * 2)));
        _mm256_store_ps(c + i * 2 + 8, _mm256_fmadd_ps(vec_c1[t], vec_s, _mm256_load_ps(c + i * 2 + 8)));
        _mm256_store_ps(c + i * 2 + 16, _mm256_fmadd_ps(vec_c2[t], vec_s, _mm256_load_ps(c + i * 2 + 16)));
        _mm256_store_ps(c + i * 2 + 24, _mm256_fmadd_ps(vec_c3[t], vec_s, _mm256_load_ps(c + i * 2 + 24)));
      }
    } else {
      const __m256 vec_s0 = load8_fp16_ptr_avx2(scales + (b8_0 / Bits) * 8);
      const __m256 vec_s1 = load8_fp16_ptr_avx2(scales + (b8_1 / Bits) * 8);
      const __m256 vec_s2 = load8_fp16_ptr_avx2(scales + (b8_2 / Bits) * 8);
      const __m256 vec_s3 = load8_fp16_ptr_avx2(scales + (b8_3 / Bits) * 8);
  TMAC_UNROLL
      for (int t = 0; t < NTok; ++t) {
        float* c = cbits_base + t * cbits_stride;
        _mm256_store_ps(c + i * 2, _mm256_fmadd_ps(vec_c0[t], vec_s0, _mm256_load_ps(c + i * 2)));
        _mm256_store_ps(c + i * 2 + 8, _mm256_fmadd_ps(vec_c1[t], vec_s1, _mm256_load_ps(c + i * 2 + 8)));
        _mm256_store_ps(c + i * 2 + 16, _mm256_fmadd_ps(vec_c2[t], vec_s2, _mm256_load_ps(c + i * 2 + 16)));
        _mm256_store_ps(c + i * 2 + 24, _mm256_fmadd_ps(vec_c3[t], vec_s3, _mm256_load_ps(c + i * 2 + 24)));
      }
    }
  }
}

inline void gather_cbits_and_store_avx2(int m_tile, int bits, const float* cbits, uint8_t* out_tile_bytes,
                                        TMACDtype io_dtype) {
  const size_t step8 = 8 * dtype_elem_bytes(io_dtype);
  const __m256 vhalf = _mm256_set1_ps(0.5f);
  const __m256 vtwo = _mm256_set1_ps(2.0f);
  const __m256 vfour = _mm256_set1_ps(4.0f);

  if (bits == 2) {
    for (int g8 = 0; g8 < m_tile / 8; ++g8) {
      const __m256 b0 = _mm256_load_ps(cbits + g8 * 16 + 0);
      const __m256 b1 = _mm256_load_ps(cbits + g8 * 16 + 8);
      store8_from_fp32_avx2(out_tile_bytes + static_cast<size_t>(g8) * step8, _mm256_fmadd_ps(b0, vhalf, b1),
                            io_dtype);
    }
  } else if (bits == 4) {
    for (int g8 = 0; g8 < m_tile / 8; ++g8) {
      const __m256 b0 = _mm256_load_ps(cbits + g8 * 32 + 0);
      const __m256 b1 = _mm256_load_ps(cbits + g8 * 32 + 8);
      const __m256 b2 = _mm256_load_ps(cbits + g8 * 32 + 16);
      const __m256 b3 = _mm256_load_ps(cbits + g8 * 32 + 24);
      __m256 acc = _mm256_fmadd_ps(b0, vhalf, b1);
      acc = _mm256_fmadd_ps(b2, vtwo, acc);
      acc = _mm256_fmadd_ps(b3, vfour, acc);
      store8_from_fp32_avx2(out_tile_bytes + static_cast<size_t>(g8) * step8, acc, io_dtype);
    }
  } else if (bits == 3) {
    for (int g8 = 0; g8 < m_tile / 8; ++g8) {
      const __m256 b0 = _mm256_load_ps(cbits + g8 * 24 + 0);
      const __m256 b1 = _mm256_load_ps(cbits + g8 * 24 + 8);
      const __m256 b2 = _mm256_load_ps(cbits + g8 * 24 + 16);
      __m256 acc = _mm256_fmadd_ps(b0, vhalf, b1);
      acc = _mm256_fmadd_ps(b2, vtwo, acc);
      store8_from_fp32_avx2(out_tile_bytes + static_cast<size_t>(g8) * step8, acc, io_dtype);
    }
  } else {
    for (int g8 = 0; g8 < m_tile / 8; ++g8) {
      const __m256 b0 = _mm256_load_ps(cbits + g8 * 8);
      store8_from_fp32_avx2(out_tile_bytes + static_cast<size_t>(g8) * step8, _mm256_mul_ps(b0, vhalf), io_dtype);
    }
  }
}

inline void gather_cbits_swiglu_and_store_avx2(int m_tile, int bits, const float* cbits_gate, const float* cbits_up,
                                               uint8_t* out_tile_bytes, TMACDtype io_dtype) {
  const size_t step8 = 8 * dtype_elem_bytes(io_dtype);
  for (int g8 = 0; g8 < m_tile / 8; ++g8) {
    const __m256 vg = gather_one_g8_avx2(bits, cbits_gate, g8);
    const __m256 vu = gather_one_g8_avx2(bits, cbits_up, g8);
    store8_from_fp32_avx2(out_tile_bytes + static_cast<size_t>(g8) * step8, silu_mul_ps_avx2(vg, vu), io_dtype);
  }
}

#endif  // TMAC_SIMD_AVX512BW / TMAC_SIMD_AVX2

#endif  // TMAC_SIMD_AVX512BW || TMAC_SIMD_AVX2

#if TMAC_SIMD_NEON

inline void store8_from_fp32_neon(void* ptr, float32x4_t lo, float32x4_t hi, TMACDtype dt) {
  if (dt == TMACDtype::FP32) {
    float* p = static_cast<float*>(ptr);
    vst1q_f32(p + 0, lo);
    vst1q_f32(p + 4, hi);
  } else if (dt == TMACDtype::FP16) {
    const float16x8_t h = vcvt_high_f16_f32(vcvt_f16_f32(lo), hi);
    vst1q_u16(static_cast<uint16_t*>(ptr), vreinterpretq_u16_f16(h));
  } else {
    // Round-to-nearest-even BF16 conversion
    const uint32x4_t b_lo = vreinterpretq_u32_f32(lo);
    const uint32x4_t b_hi = vreinterpretq_u32_f32(hi);
    const uint32x4_t c7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t one = vdupq_n_u32(1u);
    const uint32x4_t r_lo = vaddq_u32(b_lo, vaddq_u32(c7fff, vandq_u32(vshrq_n_u32(b_lo, 16), one)));
    const uint32x4_t r_hi = vaddq_u32(b_hi, vaddq_u32(c7fff, vandq_u32(vshrq_n_u32(b_hi, 16), one)));
    const uint16x8_t bf = vshrn_high_n_u32(vshrn_n_u32(r_lo, 16), r_hi, 16);
    vst1q_u16(static_cast<uint16_t*>(ptr), bf);
  }
}

// Hardware 4-way deinterleave (`vld4q`) of 32 consecutive activations (8 groups of g=4)
inline void load_deinterleave_32_g4_neon(const uint8_t* base_bytes, TMACDtype dt, float32x4_t& b0_lo,
                                         float32x4_t& b1_lo, float32x4_t& b2_lo, float32x4_t& b3_lo,
                                         float32x4_t& b0_hi, float32x4_t& b1_hi, float32x4_t& b2_hi,
                                         float32x4_t& b3_hi) {
  if (dt == TMACDtype::FP32) {
    const float* p = reinterpret_cast<const float*>(base_bytes);
    const float32x4x4_t d0 = vld4q_f32(p);
    const float32x4x4_t d1 = vld4q_f32(p + 16);
    b0_lo = d0.val[0];
    b1_lo = d0.val[1];
    b2_lo = d0.val[2];
    b3_lo = d0.val[3];
    b0_hi = d1.val[0];
    b1_hi = d1.val[1];
    b2_hi = d1.val[2];
    b3_hi = d1.val[3];
  } else if (dt == TMACDtype::FP16) {
    const uint16x8x4_t h = vld4q_u16(reinterpret_cast<const uint16_t*>(base_bytes));
    const float16x8_t f0 = vreinterpretq_f16_u16(h.val[0]);
    const float16x8_t f1 = vreinterpretq_f16_u16(h.val[1]);
    const float16x8_t f2 = vreinterpretq_f16_u16(h.val[2]);
    const float16x8_t f3 = vreinterpretq_f16_u16(h.val[3]);
    b0_lo = vcvt_f32_f16(vget_low_f16(f0));
    b0_hi = vcvt_high_f32_f16(f0);
    b1_lo = vcvt_f32_f16(vget_low_f16(f1));
    b1_hi = vcvt_high_f32_f16(f1);
    b2_lo = vcvt_f32_f16(vget_low_f16(f2));
    b2_hi = vcvt_high_f32_f16(f2);
    b3_lo = vcvt_f32_f16(vget_low_f16(f3));
    b3_hi = vcvt_high_f32_f16(f3);
  } else {
    const uint16x8x4_t h = vld4q_u16(reinterpret_cast<const uint16_t*>(base_bytes));
    b0_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h.val[0]), 16));
    b0_hi = vreinterpretq_f32_u32(vshll_high_n_u16(h.val[0], 16));
    b1_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h.val[1]), 16));
    b1_hi = vreinterpretq_f32_u32(vshll_high_n_u16(h.val[1], 16));
    b2_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h.val[2]), 16));
    b2_hi = vreinterpretq_f32_u32(vshll_high_n_u16(h.val[2], 16));
    b3_lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h.val[3]), 16));
    b3_hi = vreinterpretq_f32_u32(vshll_high_n_u16(h.val[3], 16));
  }
}

// Quantize & transpose 4 groups of 4 activations (16 inputs -> 64 bytes of int8 LUT)
inline void quantize_store_lut_chunk16_neon(float32x4_t b0, float32x4_t b1, float32x4_t b2, float32x4_t b3,
                                            float inv_scale, int8_t* qlut_dst64, float& bias_acc) {
  float32x4_t vec_lut[16];
  const float32x4_t s01_p = vaddq_f32(b0, b1);
  const float32x4_t s01_m = vsubq_f32(b0, b1);
  const float32x4_t s23_p = vaddq_f32(b2, b3);
  const float32x4_t s23_m = vsubq_f32(b2, b3);

  vec_lut[1] = vsubq_f32(s01_m, s23_p);   // +b0 - b1 - b2 - b3
  vec_lut[3] = vsubq_f32(s01_p, s23_p);   // +b0 + b1 - b2 - b3
  vec_lut[5] = vaddq_f32(s01_m, s23_m);   // +b0 - b1 + b2 - b3
  vec_lut[7] = vaddq_f32(s01_p, s23_m);   // +b0 + b1 + b2 - b3
  vec_lut[9] = vsubq_f32(s01_m, s23_m);   // +b0 - b1 - b2 + b3
  vec_lut[11] = vsubq_f32(s01_p, s23_m);  // +b0 + b1 - b2 + b3
  vec_lut[13] = vaddq_f32(s01_m, s23_p);  // +b0 - b1 + b2 + b3
  vec_lut[15] = vaddq_f32(s01_p, s23_p);  // +b0 + b1 + b2 + b3

  TMAC_UNROLL
  for (int g = 0; g < 16; g += 2) {
    vec_lut[g] = vnegq_f32(vec_lut[15 - g]);
  }

  bias_acc += vaddvq_f32(vec_lut[0]);

  static constexpr uint8_t kShuf4x4[16] = {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
  const uint8x16_t shuf = vld1q_u8(kShuf4x4);
  int32x4_t t[4];
  TMAC_UNROLL
  for (int g = 0; g < 4; ++g) {
    const int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(vec_lut[g * 4 + 0], inv_scale));
    const int32x4_t i1 = vcvtnq_s32_f32(vmulq_n_f32(vec_lut[g * 4 + 1], inv_scale));
    const int32x4_t i2 = vcvtnq_s32_f32(vmulq_n_f32(vec_lut[g * 4 + 2], inv_scale));
    const int32x4_t i3 = vcvtnq_s32_f32(vmulq_n_f32(vec_lut[g * 4 + 3], inv_scale));
    const int16x8_t p01 = vqmovn_high_s32(vqmovn_s32(i0), i1);
    const int16x8_t p23 = vqmovn_high_s32(vqmovn_s32(i2), i3);
    const int8x16_t p0123 = vqmovn_high_s16(vqmovn_s16(p01), p23);
    t[g] = vreinterpretq_s32_s8(vqtbl1q_s8(p0123, shuf));
  }

  const int64x2_t u0 = vreinterpretq_s64_s32(vtrn1q_s32(t[0], t[1]));
  const int64x2_t u1 = vreinterpretq_s64_s32(vtrn2q_s32(t[0], t[1]));
  const int64x2_t u2 = vreinterpretq_s64_s32(vtrn1q_s32(t[2], t[3]));
  const int64x2_t u3 = vreinterpretq_s64_s32(vtrn2q_s32(t[2], t[3]));

  vst1q_s8(qlut_dst64 + 0, vreinterpretq_s8_s64(vtrn1q_s64(u0, u2)));
  vst1q_s8(qlut_dst64 + 16, vreinterpretq_s8_s64(vtrn1q_s64(u1, u3)));
  vst1q_s8(qlut_dst64 + 32, vreinterpretq_s8_s64(vtrn2q_s64(u0, u2)));
  vst1q_s8(qlut_dst64 + 48, vreinterpretq_s8_s64(vtrn2q_s64(u1, u3)));
}

void lut_ctor_one_group_neon(const uint8_t* b_group_bytes, TMACDtype io_dtype, int act_group_size, int8_t* qlut_group,
                             float* out_scale, float* out_bias) {
  const size_t bytes32 = 32 * dtype_elem_bytes(io_dtype);
  auto abssum4_neon = [](float32x4_t b0, float32x4_t b1, float32x4_t b2, float32x4_t b3) {
    return vaddq_f32(vaddq_f32(vabsq_f32(b0), vabsq_f32(b1)), vaddq_f32(vabsq_f32(b2), vabsq_f32(b3)));
  };

  if (act_group_size == 64) {
    float32x4_t b0_0l, b1_0l, b2_0l, b3_0l, b0_0h, b1_0h, b2_0h, b3_0h;
    float32x4_t b0_1l, b1_1l, b2_1l, b3_1l, b0_1h, b1_1h, b2_1h, b3_1h;
    load_deinterleave_32_g4_neon(b_group_bytes, io_dtype, b0_0l, b1_0l, b2_0l, b3_0l, b0_0h, b1_0h, b2_0h, b3_0h);
    load_deinterleave_32_g4_neon(b_group_bytes + bytes32, io_dtype, b0_1l, b1_1l, b2_1l, b3_1l, b0_1h, b1_1h, b2_1h,
                                 b3_1h);

    const float32x4_t m0 =
        vmaxq_f32(abssum4_neon(b0_0l, b1_0l, b2_0l, b3_0l), abssum4_neon(b0_0h, b1_0h, b2_0h, b3_0h));
    const float32x4_t m1 =
        vmaxq_f32(abssum4_neon(b0_1l, b1_1l, b2_1l, b3_1l), abssum4_neon(b0_1h, b1_1h, b2_1h, b3_1h));
    const float scale = vmaxvq_f32(vmaxq_f32(m0, m1)) / 127.0f;
    const float inv_scale = (scale != 0.0f) ? (1.0f / scale) : 0.0f;
    float bias = 0.0f;
    quantize_store_lut_chunk16_neon(b0_0l, b1_0l, b2_0l, b3_0l, inv_scale, qlut_group + 0, bias);
    quantize_store_lut_chunk16_neon(b0_0h, b1_0h, b2_0h, b3_0h, inv_scale, qlut_group + 64, bias);
    quantize_store_lut_chunk16_neon(b0_1l, b1_1l, b2_1l, b3_1l, inv_scale, qlut_group + 128, bias);
    quantize_store_lut_chunk16_neon(b0_1h, b1_1h, b2_1h, b3_1h, inv_scale, qlut_group + 192, bias);
    *out_scale = scale;
    *out_bias = bias;
  } else {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    const int chunks = act_group_size / 32;
    for (int c = 0; c < chunks; ++c) {
      float32x4_t b0l, b1l, b2l, b3l, b0h, b1h, b2h, b3h;
      load_deinterleave_32_g4_neon(b_group_bytes + static_cast<size_t>(c) * bytes32, io_dtype, b0l, b1l, b2l, b3l, b0h,
                                   b1h, b2h, b3h);
      vmax = vmaxq_f32(vmax, vmaxq_f32(abssum4_neon(b0l, b1l, b2l, b3l), abssum4_neon(b0h, b1h, b2h, b3h)));
    }
    const float scale = vmaxvq_f32(vmax) / 127.0f;
    const float inv_scale = (scale != 0.0f) ? (1.0f / scale) : 0.0f;
    float bias = 0.0f;
    for (int c = 0; c < chunks; ++c) {
      float32x4_t b0l, b1l, b2l, b3l, b0h, b1h, b2h, b3h;
      load_deinterleave_32_g4_neon(b_group_bytes + static_cast<size_t>(c) * bytes32, io_dtype, b0l, b1l, b2l, b3l, b0h,
                                   b1h, b2h, b3h);
      quantize_store_lut_chunk16_neon(b0l, b1l, b2l, b3l, inv_scale, qlut_group + c * 128 + 0, bias);
      quantize_store_lut_chunk16_neon(b0h, b1h, b2h, b3h, inv_scale, qlut_group + c * 128 + 64, bias);
    }
    *out_scale = scale;
    *out_bias = bias;
  }
}

inline void load8_fp16_ptr_neon(const uint16_t* ptr, float32x4_t& lo, float32x4_t& hi) {
  const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(ptr));
  lo = vcvt_f32_f16(vget_low_f16(h));
  hi = vcvt_high_f32_f16(h);
}

// Fast-math-safe ARM64 NEON exp(-gate) + SiLU(gate) * up
inline float32x4_t silu_mul_ps_neon(float32x4_t gate, float32x4_t up) {
  const float32x4_t one = vdupq_n_f32(1.0f);
  float32x4_t x = vnegq_f32(gate);
  x = vmaxq_f32(vdupq_n_f32(-87.3f), vminq_f32(vdupq_n_f32(87.3f), x));

  const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.4426950408889634f));
  float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693145751953125f));
  r = vfmsq_f32(r, n, vdupq_n_f32(1.428606765330187e-6f));

  float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vfmaq_f32(one, p, r);
  p = vfmaq_f32(one, p, r);

  const int32x4_t pow2n = vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(n), vdupq_n_s32(127)), 23);
  const float32x4_t exp_neg_g = vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
  const float32x4_t silu_g = vdivq_f32(gate, vaddq_f32(one, exp_neg_g));
  return vmulq_f32(silu_g, up);
}

inline void gather_one_g8_neon(int bits, const float* cbits, int g8, float32x4_t& out_lo, float32x4_t& out_hi) {
  if (bits == 2) {
    const float* base = cbits + g8 * 16;
    out_lo = vfmaq_n_f32(vld1q_f32(base + 8), vld1q_f32(base + 0), 0.5f);
    out_hi = vfmaq_n_f32(vld1q_f32(base + 12), vld1q_f32(base + 4), 0.5f);
  } else if (bits == 4) {
    const float* base = cbits + g8 * 32;
    float32x4_t acc_lo = vfmaq_n_f32(vld1q_f32(base + 8), vld1q_f32(base + 0), 0.5f);
    float32x4_t acc_hi = vfmaq_n_f32(vld1q_f32(base + 12), vld1q_f32(base + 4), 0.5f);
    acc_lo = vfmaq_n_f32(acc_lo, vld1q_f32(base + 16), 2.0f);
    acc_hi = vfmaq_n_f32(acc_hi, vld1q_f32(base + 20), 2.0f);
    out_lo = vfmaq_n_f32(acc_lo, vld1q_f32(base + 24), 4.0f);
    out_hi = vfmaq_n_f32(acc_hi, vld1q_f32(base + 28), 4.0f);
  } else if (bits == 3) {
    const float* base = cbits + g8 * 24;
    float32x4_t acc_lo = vfmaq_n_f32(vld1q_f32(base + 8), vld1q_f32(base + 0), 0.5f);
    float32x4_t acc_hi = vfmaq_n_f32(vld1q_f32(base + 12), vld1q_f32(base + 4), 0.5f);
    out_lo = vfmaq_n_f32(acc_lo, vld1q_f32(base + 16), 2.0f);
    out_hi = vfmaq_n_f32(acc_hi, vld1q_f32(base + 20), 2.0f);
  } else {
    const float* base = cbits + g8 * 8;
    out_lo = vmulq_n_f32(vld1q_f32(base + 0), 0.5f);
    out_hi = vmulq_n_f32(vld1q_f32(base + 4), 0.5f);
  }
}

inline void gather_cbits_and_store_neon(int m_tile, int bits, const float* cbits, uint8_t* out_tile_bytes,
                                        TMACDtype io_dtype) {
  const size_t step8 = 8 * dtype_elem_bytes(io_dtype);
  for (int g8 = 0; g8 < m_tile / 8; ++g8) {
    float32x4_t lo, hi;
    gather_one_g8_neon(bits, cbits, g8, lo, hi);
    store8_from_fp32_neon(out_tile_bytes + static_cast<size_t>(g8) * step8, lo, hi, io_dtype);
  }
}

inline void gather_cbits_swiglu_and_store_neon(int m_tile, int bits, const float* cbits_gate, const float* cbits_up,
                                               uint8_t* out_tile_bytes, TMACDtype io_dtype) {
  const size_t step8 = 8 * dtype_elem_bytes(io_dtype);
  for (int g8 = 0; g8 < m_tile / 8; ++g8) {
    float32x4_t glo, ghi, ulo, uhi;
    gather_one_g8_neon(bits, cbits_gate, g8, glo, ghi);
    gather_one_g8_neon(bits, cbits_up, g8, ulo, uhi);
    store8_from_fp32_neon(out_tile_bytes + static_cast<size_t>(g8) * step8, silu_mul_ps_neon(glo, ulo),
                          silu_mul_ps_neon(ghi, uhi), io_dtype);
  }
}

// Register-balanced ARM64 NEON T-MAC table-lookup kernel (`vqtbl1q_s8` + pairwise `vaddl_s8`, NTok in {1, 2, 4})
template <int Kfactor, int Bits, int ActK, bool ZeroPoint, bool OneScale, int NTok>
inline void tbl_g4_int8_float_update_neon(int bm, float* __restrict__ cbits_base, int cbits_stride,
                                          const int8_t* const* __restrict__ luts, const uint8_t* __restrict__ a,
                                          const uint16_t* __restrict__ scales, float one_scale_val,
                                          const float* const* __restrict__ lut_scales,
                                          const float* const* __restrict__ lut_biases) {
  (void)scales;
  (void)one_scale_val;
  (void)lut_biases;

  const uint8x16_t mask0f = vdupq_n_u8(0x0f);
  int8x16_t vlut_tok0[Kfactor];
  if constexpr (NTok == 1) {
  TMAC_UNROLL
    for (int k = 0; k < Kfactor; ++k) {
      vlut_tok0[k] = vld1q_s8(luts[0] + k * 16);
    }
  }

  for (int i = 0; i < bm / 2; i += 16) {
    const int b8_0 = (i / 4);
    const int b8_1 = b8_0 + 1;
    const int b8_2 = b8_0 + 2;
    const int b8_3 = b8_0 + 3;

    if constexpr (Kfactor == ActK) {
      int16x8_t acc_bot_lo[NTok];
      int16x8_t acc_bot_hi[NTok];
      int16x8_t acc_top_lo[NTok];
      int16x8_t acc_top_hi[NTok];

  TMAC_UNROLL
      for (int k = 0; k < ActK; k += 2) {
        const uint8x16_t vas0 = vld1q_u8(a + i * Kfactor + k * 16);
        const uint8x16_t vas1 = vld1q_u8(a + i * Kfactor + (k + 1) * 16);
        const uint8x16_t idx0_lo = vandq_u8(vas0, mask0f);
        const uint8x16_t idx0_hi = vshrq_n_u8(vas0, 4);
        const uint8x16_t idx1_lo = vandq_u8(vas1, mask0f);
        const uint8x16_t idx1_hi = vshrq_n_u8(vas1, 4);

  TMAC_UNROLL
        for (int t = 0; t < NTok; ++t) {
          int8x16_t vl0, vl1;
          if constexpr (NTok == 1) {
            vl0 = vlut_tok0[k];
            vl1 = vlut_tok0[k + 1];
          } else {
            vl0 = vld1q_s8(luts[t] + k * 16);
            vl1 = vld1q_s8(luts[t] + (k + 1) * 16);
          }
          const int8x16_t vb0 = vqtbl1q_s8(vl0, idx0_lo);
          const int8x16_t vt0 = vqtbl1q_s8(vl0, idx0_hi);
          const int8x16_t vb1 = vqtbl1q_s8(vl1, idx1_lo);
          const int8x16_t vt1 = vqtbl1q_s8(vl1, idx1_hi);

          const int16x8_t p_bot_lo = vaddl_s8(vget_low_s8(vb0), vget_low_s8(vb1));
          const int16x8_t p_bot_hi = vaddl_high_s8(vb0, vb1);
          const int16x8_t p_top_lo = vaddl_s8(vget_low_s8(vt0), vget_low_s8(vt1));
          const int16x8_t p_top_hi = vaddl_high_s8(vt0, vt1);

          if (k == 0) {
            acc_bot_lo[t] = p_bot_lo;
            acc_bot_hi[t] = p_bot_hi;
            acc_top_lo[t] = p_top_lo;
            acc_top_hi[t] = p_top_hi;
          } else {
            acc_bot_lo[t] = vaddq_s16(acc_bot_lo[t], p_bot_lo);
            acc_bot_hi[t] = vaddq_s16(acc_bot_hi[t], p_bot_hi);
            acc_top_lo[t] = vaddq_s16(acc_top_lo[t], p_top_lo);
            acc_top_hi[t] = vaddq_s16(acc_top_hi[t], p_top_hi);
          }
        }
      }

      // Deduplicated FP16 scale & zero-point loads shared across all NTok tokens
      float32x4_t s_lo[4], s_hi[4];
      float32x4_t z_lo[4], z_hi[4];
      if constexpr (ZeroPoint) {
        if constexpr (Bits == 4) {
          load8_fp16_ptr_neon(scales + (b8_0 / 4) * 16, s_lo[0], s_hi[0]);
          load8_fp16_ptr_neon(scales + (b8_0 / 4) * 16 + 8, z_lo[0], z_hi[0]);
          s_lo[1] = s_lo[2] = s_lo[3] = s_lo[0];
          s_hi[1] = s_hi[2] = s_hi[3] = s_hi[0];
          z_lo[1] = z_lo[2] = z_lo[3] = z_lo[0];
          z_hi[1] = z_hi[2] = z_hi[3] = z_hi[0];
        } else if constexpr (Bits == 2) {
          load8_fp16_ptr_neon(scales + (b8_0 / 2) * 16, s_lo[0], s_hi[0]);
          load8_fp16_ptr_neon(scales + (b8_0 / 2) * 16 + 8, z_lo[0], z_hi[0]);
          load8_fp16_ptr_neon(scales + (b8_2 / 2) * 16, s_lo[2], s_hi[2]);
          load8_fp16_ptr_neon(scales + (b8_2 / 2) * 16 + 8, z_lo[2], z_hi[2]);
          s_lo[1] = s_lo[0];
          s_hi[1] = s_hi[0];
          s_lo[3] = s_lo[2];
          s_hi[3] = s_hi[2];
          z_lo[1] = z_lo[0];
          z_hi[1] = z_hi[0];
          z_lo[3] = z_lo[2];
          z_hi[3] = z_hi[2];
        } else {
          const int b8s[4] = {b8_0, b8_1, b8_2, b8_3};
  TMAC_UNROLL
          for (int b = 0; b < 4; ++b) {
            load8_fp16_ptr_neon(scales + (b8s[b] / Bits) * 16, s_lo[b], s_hi[b]);
            load8_fp16_ptr_neon(scales + (b8s[b] / Bits) * 16 + 8, z_lo[b], z_hi[b]);
          }
        }
      } else if constexpr (!OneScale) {
        if constexpr (Bits == 4) {
          load8_fp16_ptr_neon(scales + (b8_0 / 4) * 8, s_lo[0], s_hi[0]);
          s_lo[1] = s_lo[2] = s_lo[3] = s_lo[0];
          s_hi[1] = s_hi[2] = s_hi[3] = s_hi[0];
        } else if constexpr (Bits == 2) {
          load8_fp16_ptr_neon(scales + (b8_0 / 2) * 8, s_lo[0], s_hi[0]);
          load8_fp16_ptr_neon(scales + (b8_2 / 2) * 8, s_lo[2], s_hi[2]);
          s_lo[1] = s_lo[0];
          s_hi[1] = s_hi[0];
          s_lo[3] = s_lo[2];
          s_hi[3] = s_hi[2];
        } else {
          const int b8s[4] = {b8_0, b8_1, b8_2, b8_3};
  TMAC_UNROLL
          for (int b = 0; b < 4; ++b) {
            load8_fp16_ptr_neon(scales + (b8s[b] / Bits) * 8, s_lo[b], s_hi[b]);
          }
        }
      }

      const int b8s[4] = {b8_0, b8_1, b8_2, b8_3};
  TMAC_UNROLL
      for (int t = 0; t < NTok; ++t) {
        const float lut_s = lut_scales[t][0];
        const float lut_b = lut_biases[t][0];
        const float32x4_t vb_vec = vdupq_n_f32(lut_b);
        const float ps2 = lut_b * 2.0f;
        const int16x8_t blks[4] = {acc_bot_lo[t], acc_bot_hi[t], acc_top_lo[t], acc_top_hi[t]};
        float* c = cbits_base + t * cbits_stride + i * 2;

  TMAC_UNROLL
        for (int b = 0; b < 4; ++b) {
          const bool add_bias = (b8s[b] % Bits == 0);
          const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(blks[b])));
          const float32x4_t f1 = vcvtq_f32_s32(vmovl_high_s16(blks[b]));
          const float32x4_t r0 = add_bias ? vfmaq_n_f32(vb_vec, f0, lut_s) : vmulq_n_f32(f0, lut_s);
          const float32x4_t r1 = add_bias ? vfmaq_n_f32(vb_vec, f1, lut_s) : vmulq_n_f32(f1, lut_s);
          float* c_dst = c + b * 8;

          if constexpr (ZeroPoint) {
            float32x4_t c0 = vfmaq_f32(vld1q_f32(c_dst + 0), r0, s_lo[b]);
            float32x4_t c1 = vfmaq_f32(vld1q_f32(c_dst + 4), r1, s_hi[b]);
            if (add_bias) {
              c0 = vfmaq_n_f32(c0, z_lo[b], ps2);
              c1 = vfmaq_n_f32(c1, z_hi[b], ps2);
            }
            vst1q_f32(c_dst + 0, c0);
            vst1q_f32(c_dst + 4, c1);
          } else if constexpr (OneScale) {
            vst1q_f32(c_dst + 0, vfmaq_n_f32(vld1q_f32(c_dst + 0), r0, one_scale_val));
            vst1q_f32(c_dst + 4, vfmaq_n_f32(vld1q_f32(c_dst + 4), r1, one_scale_val));
          } else {
            vst1q_f32(c_dst + 0, vfmaq_f32(vld1q_f32(c_dst + 0), r0, s_lo[b]));
            vst1q_f32(c_dst + 4, vfmaq_f32(vld1q_f32(c_dst + 4), r1, s_hi[b]));
          }
        }
      }
    } else {
      // General path when Kfactor > ActK (e.g. Kfactor == 16, ActK == 8)
      alignas(64) float vc_buf[NTok][32];
      float partial_sum[NTok];
  TMAC_UNROLL
      for (int t = 0; t < NTok; ++t) {
        partial_sum[t] = -0.0f;
      }

      for (int kk = 0; kk < Kfactor; kk += ActK) {
        int16x8_t acc_bot_lo[NTok];
        int16x8_t acc_bot_hi[NTok];
        int16x8_t acc_top_lo[NTok];
        int16x8_t acc_top_hi[NTok];

  TMAC_UNROLL
        for (int k = 0; k < ActK; k += 2) {
          const uint8x16_t vas0 = vld1q_u8(a + i * Kfactor + (kk + k) * 16);
          const uint8x16_t vas1 = vld1q_u8(a + i * Kfactor + (kk + k + 1) * 16);
          const uint8x16_t idx0_lo = vandq_u8(vas0, mask0f);
          const uint8x16_t idx0_hi = vshrq_n_u8(vas0, 4);
          const uint8x16_t idx1_lo = vandq_u8(vas1, mask0f);
          const uint8x16_t idx1_hi = vshrq_n_u8(vas1, 4);

  TMAC_UNROLL
          for (int t = 0; t < NTok; ++t) {
            const int8x16_t vl0 = (NTok == 1) ? vlut_tok0[kk + k] : vld1q_s8(luts[t] + (kk + k) * 16);
            const int8x16_t vl1 = (NTok == 1) ? vlut_tok0[kk + k + 1] : vld1q_s8(luts[t] + (kk + k + 1) * 16);
            const int8x16_t vb0 = vqtbl1q_s8(vl0, idx0_lo);
            const int8x16_t vt0 = vqtbl1q_s8(vl0, idx0_hi);
            const int8x16_t vb1 = vqtbl1q_s8(vl1, idx1_lo);
            const int8x16_t vt1 = vqtbl1q_s8(vl1, idx1_hi);

            const int16x8_t p_bot_lo = vaddl_s8(vget_low_s8(vb0), vget_low_s8(vb1));
            const int16x8_t p_bot_hi = vaddl_high_s8(vb0, vb1);
            const int16x8_t p_top_lo = vaddl_s8(vget_low_s8(vt0), vget_low_s8(vt1));
            const int16x8_t p_top_hi = vaddl_high_s8(vt0, vt1);

            if (k == 0) {
              acc_bot_lo[t] = p_bot_lo;
              acc_bot_hi[t] = p_bot_hi;
              acc_top_lo[t] = p_top_lo;
              acc_top_hi[t] = p_top_hi;
            } else {
              acc_bot_lo[t] = vaddq_s16(acc_bot_lo[t], p_bot_lo);
              acc_bot_hi[t] = vaddq_s16(acc_bot_hi[t], p_bot_hi);
              acc_top_lo[t] = vaddq_s16(acc_top_lo[t], p_top_lo);
              acc_top_hi[t] = vaddq_s16(acc_top_hi[t], p_top_hi);
            }
          }
        }

        const int b8s[4] = {b8_0, b8_1, b8_2, b8_3};
  TMAC_UNROLL
        for (int t = 0; t < NTok; ++t) {
          const float lut_s = lut_scales[t][kk / ActK];
          const float lut_b = lut_biases[t][kk / ActK];
          if constexpr (ZeroPoint) {
            partial_sum[t] += lut_b;
          }
          const float32x4_t vb_vec = vdupq_n_f32(lut_b);
          const int16x8_t blks[4] = {acc_bot_lo[t], acc_bot_hi[t], acc_top_lo[t], acc_top_hi[t]};
  TMAC_UNROLL
          for (int b = 0; b < 4; ++b) {
            const bool add_bias = (b8s[b] % Bits == 0);
            const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(blks[b])));
            const float32x4_t f1 = vcvtq_f32_s32(vmovl_high_s16(blks[b]));
            const float32x4_t r0 = add_bias ? vfmaq_n_f32(vb_vec, f0, lut_s) : vmulq_n_f32(f0, lut_s);
            const float32x4_t r1 = add_bias ? vfmaq_n_f32(vb_vec, f1, lut_s) : vmulq_n_f32(f1, lut_s);
            float* vdst = vc_buf[t] + b * 8;
            if (kk == 0) {
              vst1q_f32(vdst + 0, r0);
              vst1q_f32(vdst + 4, r1);
            } else {
              vst1q_f32(vdst + 0, vaddq_f32(vld1q_f32(vdst + 0), r0));
              vst1q_f32(vdst + 4, vaddq_f32(vld1q_f32(vdst + 4), r1));
            }
          }
        }
      }

      const int b8s[4] = {b8_0, b8_1, b8_2, b8_3};
      for (int b = 0; b < 4; ++b) {
        float32x4_t s_lo = vdupq_n_f32(one_scale_val), s_hi = vdupq_n_f32(one_scale_val);
        float32x4_t z_lo = vdupq_n_f32(0.0f), z_hi = vdupq_n_f32(0.0f);
        if constexpr (ZeroPoint) {
          load8_fp16_ptr_neon(scales + (b8s[b] / Bits) * 16, s_lo, s_hi);
          load8_fp16_ptr_neon(scales + (b8s[b] / Bits) * 16 + 8, z_lo, z_hi);
        } else if constexpr (!OneScale) {
          load8_fp16_ptr_neon(scales + (b8s[b] / Bits) * 8, s_lo, s_hi);
        }
  TMAC_UNROLL
        for (int t = 0; t < NTok; ++t) {
          float* c_dst = cbits_base + t * cbits_stride + i * 2 + b * 8;
          const float32x4_t r0 = vld1q_f32(vc_buf[t] + b * 8 + 0);
          const float32x4_t r1 = vld1q_f32(vc_buf[t] + b * 8 + 4);
          float32x4_t c0 = vfmaq_f32(vld1q_f32(c_dst + 0), r0, s_lo);
          float32x4_t c1 = vfmaq_f32(vld1q_f32(c_dst + 4), r1, s_hi);
          if constexpr (ZeroPoint) {
            if (b8s[b] % Bits == 0) {
              const float ps2 = partial_sum[t] * 2.0f;
              c0 = vfmaq_n_f32(c0, z_lo, ps2);
              c1 = vfmaq_n_f32(c1, z_hi, ps2);
            }
          }
          vst1q_f32(c_dst + 0, c0);
          vst1q_f32(c_dst + 4, c1);
        }
      }
    }
  }
}

#endif  // TMAC_SIMD_NEON

// Portable scalar fallback LUT constructor & GEMV tile kernel (used only on non-SIMD builds or -DTMAC_FORCE_SCALAR)
#if !TMAC_HAS_SIMD_KERNEL
void lut_ctor_one_group_fallback(const uint8_t* b_group_bytes, TMACDtype io_dtype, int act_group_size,
                                 int8_t* qlut_group, float* out_scale, float* out_bias) {
  const int n_grp4 = act_group_size / 4;
  float max_abssum = 0.0f;
  float x_buf[256];
  for (int i = 0; i < act_group_size; ++i) {
    x_buf[i] = read_elem_as_fp32(b_group_bytes, static_cast<size_t>(i), io_dtype);
  }
  for (int j = 0; j < n_grp4; ++j) {
    const float s =
        std::fabs(x_buf[4 * j + 0]) + std::fabs(x_buf[4 * j + 1]) + std::fabs(x_buf[4 * j + 2]) + std::fabs(x_buf[4 * j + 3]);
    max_abssum = std::max(max_abssum, s);
  }
  const float scale = max_abssum / 127.0f;
  const float inv_scale = (scale != 0.0f) ? (1.0f / scale) : 0.0f;
  float bias = 0.0f;
  for (int j = 0; j < n_grp4; ++j) {
    const float x0 = x_buf[4 * j + 0];
    const float x1 = x_buf[4 * j + 1];
    const float x2 = x_buf[4 * j + 2];
    const float x3 = x_buf[4 * j + 3];
    float entries[16];
    for (int g = 1; g < 16; g += 2) {
      float v = x0;
      v += (g & 2) ? x1 : -x1;
      v += (g & 4) ? x2 : -x2;
      v += (g & 8) ? x3 : -x3;
      entries[g] = v;
    }
    for (int g = 0; g < 16; g += 2) {
      entries[g] = -entries[15 - g];
    }
    bias += entries[0];
    for (int g = 0; g < 16; ++g) {
      int q = static_cast<int>(std::nearbyintf(entries[g] * inv_scale));
      q = std::max(-128, std::min(127, q));
      qlut_group[j * 16 + g] = static_cast<int8_t>(q);
    }
  }
  *out_scale = scale;
  *out_bias = bias;
}

void tbl_tile_one_token_fallback(const TMACTilingInfo& ti, const uint8_t* a_tile, const uint16_t* scales_tile,
                                 float one_scale_val, const int8_t* qlut, const float* lut_scales,
                                 const float* lut_biases, int K, uint8_t* out_tile_bytes, TMACDtype io_dtype) {
  const int bm = ti.bm;
  const int bits = ti.bits;
  const int m_tile = bm / bits;
  const int kfactor = ti.kfactor;
  const int actk = ti.actk;
  const int k_outer_max = K / (kfactor * 4);
  const int scale_gs = ti.q_group_size / (kfactor * 4);

  alignas(64) float cbits[512];
  std::memset(cbits, 0, static_cast<size_t>(bm) * sizeof(float));

  for (int k_outer = 0; k_outer < k_outer_max; ++k_outer) {
    const uint8_t* a = a_tile + static_cast<size_t>(k_outer) * (bm * kfactor / 2);
    const uint16_t* sc =
        ti.one_scale ? scales_tile
                     : (ti.has_zero_point ? scales_tile + static_cast<size_t>(k_outer / scale_gs) * m_tile * 2
                                          : scales_tile + static_cast<size_t>(k_outer / scale_gs) * m_tile);
    const int8_t* lut = qlut + static_cast<size_t>(k_outer) * kfactor * 16;
    const float* ls = lut_scales + (k_outer * kfactor * 4 / ti.act_group_size);
    const float* lb = lut_biases + (k_outer * kfactor * 4 / ti.act_group_size);

    for (int i = 0; i < bm / 2; i += 16) {
      float vc[32] = {0.0f};
      float partial_sum = -0.0f;
      for (int kk = 0; kk < kfactor; kk += actk) {
        int16_t acc_bot[16] = {0};
        int16_t acc_top[16] = {0};
        for (int k = 0; k < actk; ++k) {
          const int8_t* cur_lut = lut + (kk + k) * 16;
          const uint8_t* cur_a = a + i * kfactor + (kk + k) * 16;
          for (int lane = 0; lane < 16; ++lane) {
            acc_bot[lane] = static_cast<int16_t>(acc_bot[lane] + cur_lut[cur_a[lane] & 0x0f]);
            acc_top[lane] = static_cast<int16_t>(acc_top[lane] + cur_lut[(cur_a[lane] >> 4) & 0x0f]);
          }
        }
        const float lut_s = ls[kk / actk];
        const float lut_b = lb[kk / actk];
        if (ti.has_zero_point) partial_sum += lut_b;
        for (int b = 0; b < 4; ++b) {
          const int b8 = (i / 4) + b;
          const int16_t* src16 = (b < 2) ? (acc_bot + b * 8) : (acc_top + (b - 2) * 8);
          for (int l = 0; l < 8; ++l) {
            const float val = static_cast<float>(src16[l]) * lut_s + ((b8 % bits == 0) ? lut_b : 0.0f);
            vc[b * 8 + l] = (kk == 0) ? val : (vc[b * 8 + l] + val);
          }
        }
      }
      for (int b = 0; b < 4; ++b) {
        const int b8 = (i / 4) + b;
        for (int l = 0; l < 8; ++l) {
          if (ti.has_zero_point) {
            const float s_val = fp16_to_fp32_scalar(sc[(b8 / bits) * 16 + l]);
            const float z_val = fp16_to_fp32_scalar(sc[(b8 / bits) * 16 + 8 + l]);
            cbits[i * 2 + b * 8 + l] += vc[b * 8 + l] * s_val + ((b8 % bits == 0) ? z_val * partial_sum * 2.0f : 0.0f);
          } else if (ti.one_scale) {
            cbits[i * 2 + b * 8 + l] += vc[b * 8 + l] * one_scale_val;
          } else {
            cbits[i * 2 + b * 8 + l] += vc[b * 8 + l] * fp16_to_fp32_scalar(sc[(b8 / bits) * 8 + l]);
          }
        }
      }
    }
  }

  for (int im = 0; im < m_tile; ++im) {
    const int base = (im / 8) * (8 * bits) + (im % 8);
    float sum = cbits[base] * 0.5f;
    if (bits >= 2) sum += cbits[base + 8];
    if (bits >= 3) sum += cbits[base + 16] * 2.0f;
    if (bits >= 4) sum += cbits[base + 24] * 4.0f;
    write_fp32_as_elem(out_tile_bytes, static_cast<size_t>(im), sum, io_dtype);
  }
}
#endif  // !TMAC_HAS_SIMD_KERNEL

#if TMAC_HAS_SIMD_KERNEL
template <int Bits, bool ZeroPoint, bool OneScale, int NTok>
inline void dispatch_kfactor_actk_simd(const TMACTilingInfo& ti, float* cbits_base, int cbits_stride,
                                       const int8_t* const* luts, const uint8_t* a, const uint16_t* scales,
                                       float one_scale_val, const float* const* lut_scales,
                                       const float* const* lut_biases) {
#if TMAC_SIMD_AVX512BW
  if (ti.kfactor == 16 && ti.actk == 16) {
    tbl_g4_int8_float_update_avx512bw<16, Bits, 16, ZeroPoint, OneScale, NTok>(
        ti.bm, cbits_base, cbits_stride, luts, a, scales, one_scale_val, lut_scales, lut_biases);
  } else if (ti.kfactor == 8 && ti.actk == 8) {
    tbl_g4_int8_float_update_avx512bw<8, Bits, 8, ZeroPoint, OneScale, NTok>(
        ti.bm, cbits_base, cbits_stride, luts, a, scales, one_scale_val, lut_scales, lut_biases);
  } else if (ti.kfactor == 16 && ti.actk == 8) {
    tbl_g4_int8_float_update_avx512bw<16, Bits, 8, ZeroPoint, OneScale, NTok>(
        ti.bm, cbits_base, cbits_stride, luts, a, scales, one_scale_val, lut_scales, lut_biases);
  } else {
    throw std::runtime_error("TMACLinear: unsupported (kfactor, actk) combination");
  }
#elif TMAC_SIMD_AVX2
  if (ti.kfactor == 16 && ti.actk == 16) {
    tbl_g4_int8_float_update_avx2<16, Bits, 16, ZeroPoint, OneScale, NTok>(
        ti.bm, cbits_base, cbits_stride, luts, a, scales, one_scale_val, lut_scales, lut_biases);
  } else if (ti.kfactor == 8 && ti.actk == 8) {
    tbl_g4_int8_float_update_avx2<8, Bits, 8, ZeroPoint, OneScale, NTok>(
        ti.bm, cbits_base, cbits_stride, luts, a, scales, one_scale_val, lut_scales, lut_biases);
  } else if (ti.kfactor == 16 && ti.actk == 8) {
    tbl_g4_int8_float_update_avx2<16, Bits, 8, ZeroPoint, OneScale, NTok>(
        ti.bm, cbits_base, cbits_stride, luts, a, scales, one_scale_val, lut_scales, lut_biases);
  } else {
    throw std::runtime_error("TMACLinear: unsupported (kfactor, actk) combination");
  }
#elif TMAC_SIMD_NEON
  if (ti.kfactor == 16 && ti.actk == 16) {
    tbl_g4_int8_float_update_neon<16, Bits, 16, ZeroPoint, OneScale, NTok>(
        ti.bm, cbits_base, cbits_stride, luts, a, scales, one_scale_val, lut_scales, lut_biases);
  } else if (ti.kfactor == 8 && ti.actk == 8) {
    tbl_g4_int8_float_update_neon<8, Bits, 8, ZeroPoint, OneScale, NTok>(
        ti.bm, cbits_base, cbits_stride, luts, a, scales, one_scale_val, lut_scales, lut_biases);
  } else if (ti.kfactor == 16 && ti.actk == 8) {
    tbl_g4_int8_float_update_neon<16, Bits, 8, ZeroPoint, OneScale, NTok>(
        ti.bm, cbits_base, cbits_stride, luts, a, scales, one_scale_val, lut_scales, lut_biases);
  } else {
    throw std::runtime_error("TMACLinear: unsupported (kfactor, actk) combination");
  }
#endif
}

template <int NTok>
inline void run_tile_ntok_simd(const TMACTilingInfo& ti, const uint8_t* a_tile, const uint16_t* scales_tile,
                               float one_scale_val, const int8_t* qlut_base, const float* lut_scales_base,
                               const float* lut_biases_base, int K, int out_row_stride, int out_col_offset,
                               int tok_start, uint8_t* out_split_base, TMACDtype io_dtype) {
  constexpr int kMaxBm = 512;
  alignas(64) float cbits[NTok][kMaxBm];
  const int bm = ti.bm;
#if TMAC_SIMD_AVX512BW
  const int alloc_bm = std::max(64, bm);
#else
  const int alloc_bm = bm;
#endif
  const int bits = ti.bits;
  const int m_tile = bm / bits;
  const int kfactor = ti.kfactor;
  const int k_outer_max = K / (kfactor * 4);
  const int scale_gs = ti.q_group_size / (kfactor * 4);
  const int lut_groups = K / ti.act_group_size;
  const size_t a_step = static_cast<size_t>(alloc_bm) * static_cast<size_t>(kfactor) / 2;

  for (int t = 0; t < NTok; ++t) {
    std::memset(cbits[t], 0, static_cast<size_t>(alloc_bm) * sizeof(float));
  }

  for (int k_outer = 0; k_outer < k_outer_max; ++k_outer) {
    const uint8_t* a = a_tile + static_cast<size_t>(k_outer) * a_step;
#if TMAC_SIMD_NEON
    if (k_outer + 1 < k_outer_max) {
      __builtin_prefetch(a + a_step, 0, 1);
    }
#endif
    const uint16_t* sc =
        ti.one_scale ? scales_tile
                     : (ti.has_zero_point ? scales_tile + static_cast<size_t>(k_outer / scale_gs) * m_tile * 2
                                          : scales_tile + static_cast<size_t>(k_outer / scale_gs) * m_tile);

    const int8_t* luts[NTok];
    const float* ls[NTok];
    const float* lb[NTok];
    const size_t lut_off = static_cast<size_t>(k_outer) * kfactor * 16;
    const size_t lsb_off = static_cast<size_t>(k_outer * kfactor * 4 / ti.act_group_size);
  TMAC_UNROLL
    for (int t = 0; t < NTok; ++t) {
      const size_t tok = static_cast<size_t>(tok_start + t);
      luts[t] = qlut_base + tok * (static_cast<size_t>(K) * 4) + lut_off;
      ls[t] = lut_scales_base + tok * static_cast<size_t>(lut_groups) + lsb_off;
      lb[t] = lut_biases_base + tok * static_cast<size_t>(lut_groups) + lsb_off;
    }

    if (bits == 2) {
      if (ti.has_zero_point) {
        dispatch_kfactor_actk_simd<2, true, false, NTok>(ti, &cbits[0][0], kMaxBm, luts, a, sc, one_scale_val, ls, lb);
      } else if (ti.one_scale) {
        dispatch_kfactor_actk_simd<2, false, true, NTok>(ti, &cbits[0][0], kMaxBm, luts, a, sc, one_scale_val, ls, lb);
      } else {
        dispatch_kfactor_actk_simd<2, false, false, NTok>(ti, &cbits[0][0], kMaxBm, luts, a, sc, one_scale_val, ls, lb);
      }
    } else if (bits == 4) {
      if (ti.has_zero_point) {
        dispatch_kfactor_actk_simd<4, true, false, NTok>(ti, &cbits[0][0], kMaxBm, luts, a, sc, one_scale_val, ls, lb);
      } else if (ti.one_scale) {
        dispatch_kfactor_actk_simd<4, false, true, NTok>(ti, &cbits[0][0], kMaxBm, luts, a, sc, one_scale_val, ls, lb);
      } else {
        dispatch_kfactor_actk_simd<4, false, false, NTok>(ti, &cbits[0][0], kMaxBm, luts, a, sc, one_scale_val, ls, lb);
      }
    } else if (bits == 3) {
      if (ti.has_zero_point) {
        dispatch_kfactor_actk_simd<3, true, false, NTok>(ti, &cbits[0][0], kMaxBm, luts, a, sc, one_scale_val, ls, lb);
      } else if (ti.one_scale) {
        dispatch_kfactor_actk_simd<3, false, true, NTok>(ti, &cbits[0][0], kMaxBm, luts, a, sc, one_scale_val, ls, lb);
      } else {
        dispatch_kfactor_actk_simd<3, false, false, NTok>(ti, &cbits[0][0], kMaxBm, luts, a, sc, one_scale_val, ls, lb);
      }
    } else if (bits == 1) {
      if (ti.has_zero_point) {
        dispatch_kfactor_actk_simd<1, true, false, NTok>(ti, &cbits[0][0], kMaxBm, luts, a, sc, one_scale_val, ls, lb);
      } else if (ti.one_scale) {
        dispatch_kfactor_actk_simd<1, false, true, NTok>(ti, &cbits[0][0], kMaxBm, luts, a, sc, one_scale_val, ls, lb);
      } else {
        dispatch_kfactor_actk_simd<1, false, false, NTok>(ti, &cbits[0][0], kMaxBm, luts, a, sc, one_scale_val, ls, lb);
      }
    }
  }

  const size_t elem_sz = dtype_elem_bytes(io_dtype);
  for (int t = 0; t < NTok; ++t) {
    uint8_t* dst = out_split_base +
                   (static_cast<size_t>(tok_start + t) * static_cast<size_t>(out_row_stride) +
                    static_cast<size_t>(out_col_offset)) *
                       elem_sz;
#if TMAC_SIMD_AVX512BW
    gather_cbits_and_store_avx512bw(m_tile, bits, cbits[t], dst, io_dtype);
#elif TMAC_SIMD_AVX2
    gather_cbits_and_store_avx2(m_tile, bits, cbits[t], dst, io_dtype);
#elif TMAC_SIMD_NEON
    gather_cbits_and_store_neon(m_tile, bits, cbits[t], dst, io_dtype);
#endif
  }
}

template <int NTok>
inline void run_paired_swiglu_tile_ntok_simd(const TMACTilingInfo& ti, const uint8_t* a_gate,
                                             const uint16_t* sc_gate, const uint8_t* a_up, const uint16_t* sc_up,
                                             float one_scale_val, const int8_t* qlut_base, const float* lut_scales_base,
                                             const float* lut_biases_base, int K, int m_half, int out_col_offset,
                                             int tok_start, uint8_t* out_base, TMACDtype io_dtype) {
  constexpr int kMaxBm = 512;
  alignas(64) float cbits_gate[NTok][kMaxBm];
  alignas(64) float cbits_up[NTok][kMaxBm];
  const int bm = ti.bm;
#if TMAC_SIMD_AVX512BW
  const int alloc_bm = std::max(64, bm);
#else
  const int alloc_bm = bm;
#endif
  const int bits = ti.bits;
  const int m_tile = bm / bits;
  const int kfactor = ti.kfactor;
  const int k_outer_max = K / (kfactor * 4);
  const int scale_gs = ti.q_group_size / (kfactor * 4);
  const int lut_groups = K / ti.act_group_size;
  const size_t a_step = static_cast<size_t>(alloc_bm) * static_cast<size_t>(kfactor) / 2;

  for (int t = 0; t < NTok; ++t) {
    std::memset(cbits_gate[t], 0, static_cast<size_t>(alloc_bm) * sizeof(float));
    std::memset(cbits_up[t], 0, static_cast<size_t>(alloc_bm) * sizeof(float));
  }

  for (int k_outer = 0; k_outer < k_outer_max; ++k_outer) {
    const size_t a_off = static_cast<size_t>(k_outer) * a_step;
    const size_t sc_off = ti.one_scale ? 0
                                       : (ti.has_zero_point ? static_cast<size_t>(k_outer / scale_gs) * m_tile * 2
                                                            : static_cast<size_t>(k_outer / scale_gs) * m_tile);
    const uint8_t* ag = a_gate + a_off;
    const uint8_t* au = a_up + a_off;
#if TMAC_SIMD_NEON
    if (k_outer + 1 < k_outer_max) {
      __builtin_prefetch(ag + a_step, 0, 1);
      __builtin_prefetch(au + a_step, 0, 1);
    }
#endif
    const uint16_t* sg = sc_gate + sc_off;
    const uint16_t* su = sc_up + sc_off;

    const int8_t* luts[NTok];
    const float* ls[NTok];
    const float* lb[NTok];
    const size_t lut_off = static_cast<size_t>(k_outer) * kfactor * 16;
    const size_t lsb_off = static_cast<size_t>(k_outer * kfactor * 4 / ti.act_group_size);
  TMAC_UNROLL
    for (int t = 0; t < NTok; ++t) {
      const size_t tok = static_cast<size_t>(tok_start + t);
      luts[t] = qlut_base + tok * (static_cast<size_t>(K) * 4) + lut_off;
      ls[t] = lut_scales_base + tok * static_cast<size_t>(lut_groups) + lsb_off;
      lb[t] = lut_biases_base + tok * static_cast<size_t>(lut_groups) + lsb_off;
    }

    if (bits == 2) {
      if (ti.has_zero_point) {
        dispatch_kfactor_actk_simd<2, true, false, NTok>(ti, &cbits_gate[0][0], kMaxBm, luts, ag, sg, one_scale_val, ls, lb);
        dispatch_kfactor_actk_simd<2, true, false, NTok>(ti, &cbits_up[0][0], kMaxBm, luts, au, su, one_scale_val, ls, lb);
      } else if (ti.one_scale) {
        dispatch_kfactor_actk_simd<2, false, true, NTok>(ti, &cbits_gate[0][0], kMaxBm, luts, ag, sg, one_scale_val, ls, lb);
        dispatch_kfactor_actk_simd<2, false, true, NTok>(ti, &cbits_up[0][0], kMaxBm, luts, au, su, one_scale_val, ls, lb);
      } else {
        dispatch_kfactor_actk_simd<2, false, false, NTok>(ti, &cbits_gate[0][0], kMaxBm, luts, ag, sg, one_scale_val, ls, lb);
        dispatch_kfactor_actk_simd<2, false, false, NTok>(ti, &cbits_up[0][0], kMaxBm, luts, au, su, one_scale_val, ls, lb);
      }
    } else if (bits == 4) {
      if (ti.has_zero_point) {
        dispatch_kfactor_actk_simd<4, true, false, NTok>(ti, &cbits_gate[0][0], kMaxBm, luts, ag, sg, one_scale_val, ls, lb);
        dispatch_kfactor_actk_simd<4, true, false, NTok>(ti, &cbits_up[0][0], kMaxBm, luts, au, su, one_scale_val, ls, lb);
      } else if (ti.one_scale) {
        dispatch_kfactor_actk_simd<4, false, true, NTok>(ti, &cbits_gate[0][0], kMaxBm, luts, ag, sg, one_scale_val, ls, lb);
        dispatch_kfactor_actk_simd<4, false, true, NTok>(ti, &cbits_up[0][0], kMaxBm, luts, au, su, one_scale_val, ls, lb);
      } else {
        dispatch_kfactor_actk_simd<4, false, false, NTok>(ti, &cbits_gate[0][0], kMaxBm, luts, ag, sg, one_scale_val, ls, lb);
        dispatch_kfactor_actk_simd<4, false, false, NTok>(ti, &cbits_up[0][0], kMaxBm, luts, au, su, one_scale_val, ls, lb);
      }
    } else if (bits == 3) {
      if (ti.has_zero_point) {
        dispatch_kfactor_actk_simd<3, true, false, NTok>(ti, &cbits_gate[0][0], kMaxBm, luts, ag, sg, one_scale_val, ls, lb);
        dispatch_kfactor_actk_simd<3, true, false, NTok>(ti, &cbits_up[0][0], kMaxBm, luts, au, su, one_scale_val, ls, lb);
      } else if (ti.one_scale) {
        dispatch_kfactor_actk_simd<3, false, true, NTok>(ti, &cbits_gate[0][0], kMaxBm, luts, ag, sg, one_scale_val, ls, lb);
        dispatch_kfactor_actk_simd<3, false, true, NTok>(ti, &cbits_up[0][0], kMaxBm, luts, au, su, one_scale_val, ls, lb);
      } else {
        dispatch_kfactor_actk_simd<3, false, false, NTok>(ti, &cbits_gate[0][0], kMaxBm, luts, ag, sg, one_scale_val, ls, lb);
        dispatch_kfactor_actk_simd<3, false, false, NTok>(ti, &cbits_up[0][0], kMaxBm, luts, au, su, one_scale_val, ls, lb);
      }
    } else {
      if (ti.has_zero_point) {
        dispatch_kfactor_actk_simd<1, true, false, NTok>(ti, &cbits_gate[0][0], kMaxBm, luts, ag, sg, one_scale_val, ls, lb);
        dispatch_kfactor_actk_simd<1, true, false, NTok>(ti, &cbits_up[0][0], kMaxBm, luts, au, su, one_scale_val, ls, lb);
      } else if (ti.one_scale) {
        dispatch_kfactor_actk_simd<1, false, true, NTok>(ti, &cbits_gate[0][0], kMaxBm, luts, ag, sg, one_scale_val, ls, lb);
        dispatch_kfactor_actk_simd<1, false, true, NTok>(ti, &cbits_up[0][0], kMaxBm, luts, au, su, one_scale_val, ls, lb);
      } else {
        dispatch_kfactor_actk_simd<1, false, false, NTok>(ti, &cbits_gate[0][0], kMaxBm, luts, ag, sg, one_scale_val, ls, lb);
        dispatch_kfactor_actk_simd<1, false, false, NTok>(ti, &cbits_up[0][0], kMaxBm, luts, au, su, one_scale_val, ls, lb);
      }
    }
  }

  const size_t elem_sz = dtype_elem_bytes(io_dtype);
  for (int t = 0; t < NTok; ++t) {
    uint8_t* dst = out_base +
                   (static_cast<size_t>(tok_start + t) * static_cast<size_t>(m_half) +
                    static_cast<size_t>(out_col_offset)) *
                       elem_sz;
#if TMAC_SIMD_AVX512BW
    gather_cbits_swiglu_and_store_avx512bw(m_tile, bits, cbits_gate[t], cbits_up[t], dst, io_dtype);
#elif TMAC_SIMD_AVX2
    gather_cbits_swiglu_and_store_avx2(m_tile, bits, cbits_gate[t], cbits_up[t], dst, io_dtype);
#elif TMAC_SIMD_NEON
    gather_cbits_swiglu_and_store_neon(m_tile, bits, cbits_gate[t], cbits_up[t], dst, io_dtype);
#endif
  }
}
#endif  // TMAC_HAS_SIMD_KERNEL

}  // namespace

const char* TMACLinear::simd_backend() {
#if TMAC_SIMD_AVX512BW
  return "avx512bw";
#elif TMAC_SIMD_AVX2
  return "avx2";
#elif TMAC_SIMD_NEON
  return "neon";
#else
  return "scalar";
#endif
}

TMACLinear::TMACLinear(TMACLinearConfig config) : config_(config) {
  if (config_.input_size <= 0 || config_.output_size <= 0) {
    throw std::invalid_argument("TMACLinear: input_size and output_size must be positive");
  }
  if (config_.bits < 1 || config_.bits > 4) {
    throw std::invalid_argument("TMACLinear: bits must be in {1, 2, 3, 4}");
  }
  if (config_.input_size % 32 != 0) {
    throw std::invalid_argument("TMACLinear: input_size (K) must be divisible by 32");
  }
  if (config_.output_size % 32 != 0) {
    throw std::invalid_argument("TMACLinear: output_size (M) must be divisible by 32");
  }
  if (config_.group_size == -1 && config_.zero_point) {
    throw std::invalid_argument("TMACLinear: per-tensor single scale (group_size == -1) cannot have zero_point=true");
  }

  select_tiling(count_pool_threads(config_.pool));

  const size_t k = static_cast<size_t>(config_.input_size);
  const size_t m = static_cast<size_t>(config_.output_size);
  qweights_bytes_ = (k * m * static_cast<size_t>(config_.bits)) / 8;

  if (tiling_.one_scale) {
    scales_count_ = 1;
  } else if (tiling_.has_zero_point) {
    scales_count_ = (k / static_cast<size_t>(tiling_.q_group_size)) * m * 2;
  } else {
    scales_count_ = (k / static_cast<size_t>(tiling_.q_group_size)) * m;
  }
  scales_bytes_ = scales_count_ * sizeof(uint16_t);

  init_weight_shards();
  ensure_workspace(std::max(1, config_.max_qlen));
}

TMACLinear::~TMACLinear() {
  for (auto& sh : shards_) {
#if defined(__linux__)
    if (sh.used_numa_alloc) {
      if (sh.qweights != nullptr && sh.qweights_alloc_bytes > 0) {
        numa_free(sh.qweights, sh.qweights_alloc_bytes);
      }
      if (sh.scales != nullptr && sh.scales_alloc_bytes > 0) {
        numa_free(sh.scales, sh.scales_alloc_bytes);
      }
      continue;
    }
#endif
    aligned_free_64(sh.qweights);
    aligned_free_64(sh.scales);
  }
  aligned_free_64(qlut_);
  aligned_free_64(lut_scales_);
  aligned_free_64(lut_biases_);
}

void TMACLinear::select_tiling(int num_threads) {
  tiling_.g = 4;
  tiling_.ngroups_per_elem = 2;
  tiling_.bits = config_.bits;
  tiling_.one_scale = (config_.group_size == -1);
  tiling_.has_zero_point = tiling_.one_scale ? false : config_.zero_point;

  if (tiling_.one_scale) {
    tiling_.q_group_size = (config_.input_size % 64 == 0) ? 64 : 32;
  } else {
    if (config_.group_size <= 0 || config_.input_size % config_.group_size != 0) {
      throw std::invalid_argument("TMACLinear: input_size must be divisible by group_size");
    }
    tiling_.q_group_size = config_.group_size;
  }

  if (tiling_.q_group_size % 64 == 0 && config_.input_size % 64 == 0) {
    tiling_.act_group_size = 64;
    tiling_.actk = 16;
    tiling_.kfactor = 16;
  } else if (tiling_.q_group_size % 32 == 0 && config_.input_size % 32 == 0) {
    tiling_.act_group_size = 32;
    tiling_.actk = 8;
    tiling_.kfactor = 8;
  } else {
    throw std::invalid_argument("TMACLinear: group_size must be a multiple of 32");
  }

  // Normalize and validate optional fused output split_sizes
  if (config_.split_sizes.empty()) {
    split_sizes_ = {config_.output_size};
  } else {
    int sum_splits = 0;
    for (int s : config_.split_sizes) {
      if (s <= 0 || (s % 32) != 0) {
        throw std::invalid_argument("TMACLinear: every split_size must be a positive multiple of 32");
      }
      sum_splits += s;
    }
    if (sum_splits != config_.output_size) {
      throw std::invalid_argument("TMACLinear: sum(split_sizes) must equal output_size");
    }
    split_sizes_ = config_.split_sizes;
  }
  is_paired_2split_ = (split_sizes_.size() == 2 && split_sizes_[0] == split_sizes_[1]);

  // Candidate bm values: must satisfy bm <= 512, bm % 32 == 0, bm % bits == 0,
  // (bm / bits) % 32 == 0 (ensures >= 64B output alignment per tile -> zero cache-line false sharing),
  // (M * bits) % bm == 0, and every split_size % (bm / bits) == 0 so no tile ever crosses a split boundary.
  // For AVX-512BW, prefer bm >= 64 (full 64-bit-row SIMD blocks) whenever m_bits >= 64.
  const int m_bits = config_.output_size * config_.bits;
  const int tiles_per_thread_goal = (config_.input_size <= 8192) ? 4 : 2;
  const int target_tiles = std::max(1, tiles_per_thread_goal * num_threads);

  int chosen_bm = 0;
  int fallback_bm = 0;
  const int m_tile_candidates[] = {256, 128, 64, 32};
  for (int m_tile : m_tile_candidates) {
    const int bm = m_tile * config_.bits;
    if (bm > 512 || bm < 32 || (bm % 32) != 0) {
      continue;
    }
#if TMAC_SIMD_AVX512BW
    if (m_bits >= 64 && bm < 64) {
      continue;
    }
#endif
    if ((m_bits % bm) != 0) {
      continue;
    }
    bool divides_all_splits = true;
    for (int s : split_sizes_) {
      if ((s % m_tile) != 0) {
        divides_all_splits = false;
        break;
      }
    }
    if (!divides_all_splits) {
      continue;
    }
#if TMAC_SIMD_NEON
    // Cortex-A78AE (Jetson AGX Orin) / A76 / Neoverse-N1 cores have 256-512 KiB private L2
    // (256 KiB on AGX Orin). Cap per-task tile working set at 192 KiB (leaving 64 KiB headroom
    // for activation LUTs & outputs) so Weight-Tile-Outer prefill stays 100% L2-resident and
    // 12-core work-stealing achieves <2% tail imbalance.
    const size_t num_qgroups = static_cast<size_t>(config_.input_size / tiling_.q_group_size);
    const size_t qw_b = (static_cast<size_t>(bm) * static_cast<size_t>(config_.input_size)) / 8;
    const size_t sc_b = tiling_.one_scale
                            ? 0
                            : (num_qgroups * static_cast<size_t>(m_tile) * (tiling_.has_zero_point ? 4 : 2));
    const size_t task_working_bytes = (qw_b + sc_b) * (is_paired_2split_ ? 2 : 1);
    if (task_working_bytes > 192 * 1024) {
      if (fallback_bm == 0) {
        fallback_bm = bm;
      }
      continue;
    }
#endif
    fallback_bm = bm;
    const int n_tiles = m_bits / bm;
    const int work_units = is_paired_2split_ ? (n_tiles / 2) : n_tiles;
    if (work_units >= target_tiles) {
      chosen_bm = bm;
      break;
    }
  }
  if (chosen_bm == 0) {
    chosen_bm = fallback_bm;
  }
  if (chosen_bm == 0) {
    throw std::invalid_argument("TMACLinear: failed to find valid bm tile size for output_size and bits");
  }

  tiling_.bm = chosen_bm;
  tiling_.n_tile_num = m_bits / chosen_bm;

  const int chosen_m_tile = chosen_bm / config_.bits;
  tile_split_idx_.resize(static_cast<size_t>(tiling_.n_tile_num));
  tile_split_stride_.resize(static_cast<size_t>(tiling_.n_tile_num));
  tile_local_offset_.resize(static_cast<size_t>(tiling_.n_tile_num));

  int cur_split = 0;
  int split_start = 0;
  for (int tile_m = 0; tile_m < tiling_.n_tile_num; ++tile_m) {
    const int global_m = tile_m * chosen_m_tile;
    while (cur_split + 1 < static_cast<int>(split_sizes_.size()) &&
           global_m >= split_start + split_sizes_[static_cast<size_t>(cur_split)]) {
      split_start += split_sizes_[static_cast<size_t>(cur_split)];
      ++cur_split;
    }
    tile_split_idx_[static_cast<size_t>(tile_m)] = cur_split;
    tile_split_stride_[static_cast<size_t>(tile_m)] = split_sizes_[static_cast<size_t>(cur_split)];
    tile_local_offset_[static_cast<size_t>(tile_m)] = global_m - split_start;
  }
}

void TMACLinear::init_weight_shards() {
  const size_t k = static_cast<size_t>(config_.input_size);
#if TMAC_SIMD_AVX512BW
  const size_t alloc_bm = static_cast<size_t>(std::max(64, tiling_.bm));
#else
  const size_t alloc_bm = static_cast<size_t>(tiling_.bm);
#endif
  const size_t m_tile = static_cast<size_t>(tiling_.bm / tiling_.bits);
  const size_t num_groups = k / static_cast<size_t>(tiling_.q_group_size);

  tile_qw_bytes_ = (alloc_bm * k) / 8;
  tile_sc_elems_ = tiling_.one_scale
                       ? 0
                       : (tiling_.has_zero_point ? num_groups * m_tile * 2 : num_groups * m_tile);

  WorkerPool* pool = config_.pool;
  const int subpools = (pool != nullptr && pool->config.subpool_count > 1) ? pool->config.subpool_count : 1;
  shards_.resize(static_cast<size_t>(subpools));

  if (subpools == 1) {
    shards_[0].numa_node =
        (pool != nullptr && !pool->config.subpool_numa_map.empty()) ? pool->config.subpool_numa_map[0] : -1;
    shards_[0].tiles.resize(static_cast<size_t>(tiling_.n_tile_num));
    for (int t = 0; t < tiling_.n_tile_num; ++t) {
      shards_[0].tiles[static_cast<size_t>(t)] = t;
    }
    if (is_paired_2split_) {
      const int half_tiles = tiling_.n_tile_num / 2;
      shards_[0].pair_tiles.resize(static_cast<size_t>(half_tiles));
      for (int p = 0; p < half_tiles; ++p) {
        shards_[0].pair_tiles[static_cast<size_t>(p)] = p;
      }
    }
  } else {
    const int total_threads = count_pool_threads(pool);
    const int total_units = is_paired_2split_ ? (tiling_.n_tile_num / 2) : tiling_.n_tile_num;
    std::vector<int> offsets(static_cast<size_t>(subpools) + 1, 0);
    int assigned_threads = 0;
    for (int s = 0; s < subpools; ++s) {
      assigned_threads += std::max(0, pool->config.subpool_thread_count[static_cast<size_t>(s)]);
      offsets[static_cast<size_t>(s) + 1] =
          static_cast<int>((static_cast<int64_t>(total_units) * assigned_threads) / total_threads);
    }
    offsets[static_cast<size_t>(subpools)] = total_units;

    const int half_tiles = tiling_.n_tile_num / 2;
    for (int s = 0; s < subpools; ++s) {
      shards_[static_cast<size_t>(s)].numa_node = pool->config.subpool_numa_map[static_cast<size_t>(s)];
      const int u_begin = offsets[static_cast<size_t>(s)];
      const int u_end = offsets[static_cast<size_t>(s) + 1];
      if (is_paired_2split_) {
        // Co-locate paired (gate_tile = p, up_tile = half_tiles + p) on the same physical NUMA node
        shards_[static_cast<size_t>(s)].pair_tiles.reserve(static_cast<size_t>(u_end - u_begin));
        shards_[static_cast<size_t>(s)].tiles.reserve(static_cast<size_t>(2 * (u_end - u_begin)));
        for (int p = u_begin; p < u_end; ++p) {
          shards_[static_cast<size_t>(s)].pair_tiles.push_back(p);
          shards_[static_cast<size_t>(s)].tiles.push_back(p);
          shards_[static_cast<size_t>(s)].tiles.push_back(half_tiles + p);
        }
      } else {
        shards_[static_cast<size_t>(s)].tiles.reserve(static_cast<size_t>(u_end - u_begin));
        for (int t = u_begin; t < u_end; ++t) {
          shards_[static_cast<size_t>(s)].tiles.push_back(t);
        }
      }
    }
  }

  tile_qw_ptrs_.assign(static_cast<size_t>(tiling_.n_tile_num), nullptr);
  tile_sc_ptrs_.assign(static_cast<size_t>(tiling_.n_tile_num), nullptr);

#if defined(__linux__)
  const bool can_numa_alloc = (subpools > 1 && numa_available() >= 0);
#else
  const bool can_numa_alloc = false;
#endif

  for (int s = 0; s < subpools; ++s) {
    auto& sh = shards_[static_cast<size_t>(s)];
    const size_t n_stiles = sh.tiles.size();
    sh.qweights_alloc_bytes = n_stiles * tile_qw_bytes_;
    sh.scales_alloc_bytes =
        tiling_.one_scale ? kCacheLineAlign : (n_stiles * tile_sc_elems_ * sizeof(uint16_t));

#if defined(__linux__)
    if (can_numa_alloc && sh.numa_node >= 0) {
      sh.used_numa_alloc = true;
      if (sh.qweights_alloc_bytes > 0) {
        sh.qweights = static_cast<uint8_t*>(numa_alloc_onnode(sh.qweights_alloc_bytes, sh.numa_node));
        if (sh.qweights == nullptr) {
          throw std::bad_alloc();
        }
      }
      if (sh.scales_alloc_bytes > 0) {
        sh.scales = static_cast<uint16_t*>(numa_alloc_onnode(sh.scales_alloc_bytes, sh.numa_node));
        if (sh.scales == nullptr) {
          throw std::bad_alloc();
        }
      }
    } else
#endif
    {
      sh.used_numa_alloc = false;
      sh.qweights = static_cast<uint8_t*>(aligned_alloc_64(sh.qweights_alloc_bytes));
      sh.scales = static_cast<uint16_t*>(aligned_alloc_64(sh.scales_alloc_bytes));
    }

    for (size_t local_i = 0; local_i < n_stiles; ++local_i) {
      const int tile_m = sh.tiles[local_i];
      tile_qw_ptrs_[static_cast<size_t>(tile_m)] = sh.qweights + local_i * tile_qw_bytes_;
      tile_sc_ptrs_[static_cast<size_t>(tile_m)] =
          tiling_.one_scale ? sh.scales : (sh.scales + local_i * tile_sc_elems_);
    }
  }
}

void TMACLinear::ensure_workspace(int qlen) {
  if (qlen <= workspace_max_qlen_) {
    return;
  }
  aligned_free_64(qlut_);
  aligned_free_64(lut_scales_);
  aligned_free_64(lut_biases_);

  const size_t q = static_cast<size_t>(qlen);
  const size_t k = static_cast<size_t>(config_.input_size);
  const size_t lut_groups = k / static_cast<size_t>(tiling_.act_group_size);

  qlut_ = static_cast<int8_t*>(aligned_alloc_64(q * k * 4 * sizeof(int8_t)));
  lut_scales_ = static_cast<float*>(aligned_alloc_64(q * lut_groups * sizeof(float)));
  lut_biases_ = static_cast<float*>(aligned_alloc_64(q * lut_groups * sizeof(float)));
  workspace_max_qlen_ = qlen;
}

void TMACLinear::load_gptq_weights(intptr_t qweight_ptr, intptr_t scales_ptr, intptr_t qzeros_ptr,
                                   TMACDtype scales_dtype) {
  if (qweight_ptr == 0 || scales_ptr == 0) {
    throw std::invalid_argument("TMACLinear::load_gptq_weights: qweight_ptr and scales_ptr must be non-null");
  }
  if (tiling_.has_zero_point && qzeros_ptr == 0) {
    throw std::invalid_argument("TMACLinear::load_gptq_weights: qzeros_ptr must be non-null when zero_point=true");
  }

  const int32_t* qw = reinterpret_cast<const int32_t*>(qweight_ptr);
  const void* sc_raw = reinterpret_cast<const void*>(scales_ptr);
  const int32_t* qz = reinterpret_cast<const int32_t*>(qzeros_ptr);

  const int K = config_.input_size;
  const int M = config_.output_size;
  const int bits = tiling_.bits;
  const int bm = tiling_.bm;
  const int m_tile = bm / bits;
  const int kfactor = tiling_.kfactor;
  const int k_outer_max = K / (4 * kfactor);
  const int gs = tiling_.q_group_size;
  const int num_groups = K / gs;
  const float default_zero = static_cast<float>(1 << (bits - 1));
  const int zero_add = config_.gptq_v2 ? 0 : 1;

  if (tiling_.one_scale) {
    one_scale_val_ = read_elem_as_fp32(sc_raw, 0, scales_dtype);
    const uint16_t sc_h = fp32_to_fp16_scalar(one_scale_val_);
    for (auto& sh : shards_) {
      if (sh.scales != nullptr) {
        sh.scales[0] = sc_h;
      }
    }
  }

  // Parallelize over tile_m in [0, n_tile_num): every tile writes directly into its NUMA-local
  // shard memory (first-touching pages on its owning socket when multi-NUMA is active).
  auto pack_one_tile = [&](int tile_m) {
    uint8_t* dst_tile_qw = tile_qw_ptrs_[static_cast<size_t>(tile_m)];
    uint16_t* dst_tile_sc = tile_sc_ptrs_[static_cast<size_t>(tile_m)];

#if TMAC_SIMD_AVX512BW
    // 64-bit-row contiguous 32-byte blocks (`low nibbles = bit-rows 0..31`, `high nibbles = bit-rows 32..63`)
    // matched to `_mm512_broadcast_i64x4` + `_mm512_shuffle_epi8` (zero cross-lane permute uops in hot loop)
    const int blk64_count = (bm + 63) / 64;
    for (int blk64 = 0; blk64 < blk64_count; ++blk64) {
      int im_lo[32], ib_lo[32];
      int im_hi[32], ib_hi[32];
      const bool has_hi32 = (blk64 * 64 + 32 < bm);
      for (int isni = 0; isni < 32; ++isni) {
        const int r_lo = tile_m * bm + blk64 * 64 + isni;
        const int g8_lo = r_lo / (8 * bits);
        const int rem_lo = r_lo % (8 * bits);
        ib_lo[isni] = rem_lo / 8;
        im_lo[isni] = g8_lo * 8 + (rem_lo % 8);

        if (has_hi32) {
          const int r_hi = r_lo + 32;
          const int g8_hi = r_hi / (8 * bits);
          const int rem_hi = r_hi % (8 * bits);
          ib_hi[isni] = rem_hi / 8;
          im_hi[isni] = g8_hi * 8 + (rem_hi % 8);
        } else {
          ib_hi[isni] = 0;
          im_hi[isni] = 0;
        }
      }

      for (int ik_outer = 0; ik_outer < k_outer_max; ++ik_outer) {
        for (int ikf = 0; ikf < kfactor; ++ikf) {
          const int ik_base = (ik_outer * kfactor + ikf) * 4;
          uint8_t* dst32 =
              dst_tile_qw + (((static_cast<size_t>(ik_outer) * blk64_count + blk64) * kfactor + ikf) * 32);

          for (int isni = 0; isni < 32; ++isni) {
            const int c_lo = im_lo[isni];
            const int b_lo = ib_lo[isni];
            uint8_t nib_lo = 0;
            for (int j = 0; j < 4; ++j) {
              const uint8_t wv = unpack_gptq_qweight(qw, M, bits, ik_base + j, c_lo);
              nib_lo |= static_cast<uint8_t>(((wv >> b_lo) & 1u) << j);
            }

            uint8_t nib_hi = 0;
            if (has_hi32) {
              const int c_hi = im_hi[isni];
              const int b_hi = ib_hi[isni];
              for (int j = 0; j < 4; ++j) {
                const uint8_t wv = unpack_gptq_qweight(qw, M, bits, ik_base + j, c_hi);
                nib_hi |= static_cast<uint8_t>(((wv >> b_hi) & 1u) << j);
              }
            }

            dst32[isni] = static_cast<uint8_t>(nib_lo | (nib_hi << 4));
          }
        }
      }
    }
#else
    const int blk32_count = bm / 32;
    for (int blk32 = 0; blk32 < blk32_count; ++blk32) {
      int im_lo[16], ib_lo[16];
      int im_hi[16], ib_hi[16];
      for (int isni = 0; isni < 16; ++isni) {
        const int r_lo = tile_m * bm + blk32 * 32 + isni;
        const int g8_lo = r_lo / (8 * bits);
        const int rem_lo = r_lo % (8 * bits);
        ib_lo[isni] = rem_lo / 8;
        im_lo[isni] = g8_lo * 8 + (rem_lo % 8);

        const int r_hi = r_lo + 16;
        const int g8_hi = r_hi / (8 * bits);
        const int rem_hi = r_hi % (8 * bits);
        ib_hi[isni] = rem_hi / 8;
        im_hi[isni] = g8_hi * 8 + (rem_hi % 8);
      }

      for (int ik_outer = 0; ik_outer < k_outer_max; ++ik_outer) {
        for (int ikf = 0; ikf < kfactor; ++ikf) {
          const int ik_base = (ik_outer * kfactor + ikf) * 4;
          uint8_t* dst16 =
              dst_tile_qw + (((static_cast<size_t>(ik_outer) * blk32_count + blk32) * kfactor + ikf) * 16);

          for (int isni = 0; isni < 16; ++isni) {
            const int c_lo = im_lo[isni];
            const int b_lo = ib_lo[isni];
            uint8_t nib_lo = 0;
            for (int j = 0; j < 4; ++j) {
              const uint8_t wv = unpack_gptq_qweight(qw, M, bits, ik_base + j, c_lo);
              nib_lo |= static_cast<uint8_t>(((wv >> b_lo) & 1u) << j);
            }

            const int c_hi = im_hi[isni];
            const int b_hi = ib_hi[isni];
            uint8_t nib_hi = 0;
            for (int j = 0; j < 4; ++j) {
              const uint8_t wv = unpack_gptq_qweight(qw, M, bits, ik_base + j, c_hi);
              nib_hi |= static_cast<uint8_t>(((wv >> b_hi) & 1u) << j);
            }

            dst16[isni] = static_cast<uint8_t>(nib_lo | (nib_hi << 4));
          }
        }
      }
    }
#endif

    // Pack FP16 scales (and fused T-MAC zero points) for channels in [tile_m * m_tile, (tile_m + 1) * m_tile)
    if (!tiling_.one_scale) {
      for (int ig = 0; ig < num_groups; ++ig) {
        if (tiling_.has_zero_point) {
          uint16_t* dst_sc = dst_tile_sc + static_cast<size_t>(ig) * (static_cast<size_t>(m_tile) * 2);
          for (int in_m = 0; in_m < m_tile; ++in_m) {
            const int im = tile_m * m_tile + in_m;
            const size_t sc_idx = static_cast<size_t>(ig) * M + im;
            const float s_val = read_elem_as_fp32(sc_raw, sc_idx, scales_dtype);
            const uint16_t s_fp16 = (scales_dtype == TMACDtype::FP16)
                                        ? static_cast<const uint16_t*>(sc_raw)[sc_idx]
                                        : fp32_to_fp16_scalar(s_val);
            const float z_raw = static_cast<float>(unpack_gptq_qzero(qz, M, bits, ig, im) + zero_add);
            const float z_tmac = (z_raw - default_zero) * s_val;
            const int blk8 = in_m / 8;
            const int lane = in_m % 8;
            dst_sc[blk8 * 16 + lane] = s_fp16;
            dst_sc[blk8 * 16 + 8 + lane] = fp32_to_fp16_scalar(z_tmac);
          }
        } else {
          uint16_t* dst_sc = dst_tile_sc + static_cast<size_t>(ig) * static_cast<size_t>(m_tile);
          for (int in_m = 0; in_m < m_tile; ++in_m) {
            const int im = tile_m * m_tile + in_m;
            const size_t sc_idx = static_cast<size_t>(ig) * M + im;
            dst_sc[in_m] = (scales_dtype == TMACDtype::FP16)
                               ? static_cast<const uint16_t*>(sc_raw)[sc_idx]
                               : fp32_to_fp16_scalar(read_elem_as_fp32(sc_raw, sc_idx, scales_dtype));
          }
        }
      }
    }
  };

  if (config_.pool != nullptr && shards_.size() > 1 &&
      config_.pool->config.subpool_count == static_cast<int>(shards_.size())) {
    config_.pool->dispense_backend()->do_numa_job([&](int sub_id) {
      const auto& stiles = shards_[static_cast<size_t>(sub_id)].tiles;
      if (!stiles.empty()) {
        config_.pool->get_subpool(sub_id)->do_work_stealing_job(
            static_cast<int>(stiles.size()), nullptr, [&](int local_i) { pack_one_tile(stiles[static_cast<size_t>(local_i)]); },
            nullptr);
      }
    });
  } else if (config_.pool != nullptr) {
    run_parallel_tasks(config_.pool, tiling_.n_tile_num, pack_one_tile);
  } else {
    const int hw_threads = std::max(1, std::min<int>(tiling_.n_tile_num, std::thread::hardware_concurrency()));
    if (hw_threads <= 1) {
      for (int t = 0; t < tiling_.n_tile_num; ++t) pack_one_tile(t);
    } else {
      std::vector<std::thread> workers;
      workers.reserve(static_cast<size_t>(hw_threads));
      for (int tid = 0; tid < hw_threads; ++tid) {
        const int begin = (tiling_.n_tile_num * tid) / hw_threads;
        const int end = (tiling_.n_tile_num * (tid + 1)) / hw_threads;
        workers.emplace_back([&, begin, end]() {
          for (int t = begin; t < end; ++t) pack_one_tile(t);
        });
      }
      for (auto& th : workers) th.join();
    }
  }

  weights_loaded_ = true;
}

void TMACLinear::warm_up() {
  if (!weights_loaded_) {
    return;
  }
  std::vector<uint16_t> in_dummy(static_cast<size_t>(config_.input_size), 0);
  std::vector<uint16_t> out_dummy(static_cast<size_t>(config_.output_size), 0);
  forward(1, in_dummy.data(), out_dummy.data(), TMACDtype::FP16, config_.pool);
}

void TMACLinear::forward_binding(int qlen, intptr_t input_ptr, intptr_t output_ptr, TMACDtype io_dtype) {
  forward(qlen, reinterpret_cast<const void*>(input_ptr), reinterpret_cast<void*>(output_ptr), io_dtype, config_.pool);
}

void TMACLinear::forward_split2_binding(int qlen, intptr_t input_ptr, intptr_t out0_ptr, intptr_t out1_ptr,
                                        TMACDtype io_dtype) {
  void* outs[2] = {reinterpret_cast<void*>(out0_ptr), reinterpret_cast<void*>(out1_ptr)};
  forward_split(qlen, reinterpret_cast<const void*>(input_ptr), outs, 2, io_dtype, config_.pool);
}

void TMACLinear::forward_split3_binding(int qlen, intptr_t input_ptr, intptr_t out0_ptr, intptr_t out1_ptr,
                                        intptr_t out2_ptr, TMACDtype io_dtype) {
  void* outs[3] = {reinterpret_cast<void*>(out0_ptr), reinterpret_cast<void*>(out1_ptr),
                   reinterpret_cast<void*>(out2_ptr)};
  forward_split(qlen, reinterpret_cast<const void*>(input_ptr), outs, 3, io_dtype, config_.pool);
}

void TMACLinear::forward_swiglu_binding(int qlen, intptr_t input_ptr, intptr_t output_ptr, TMACDtype io_dtype) {
  forward_swiglu(qlen, reinterpret_cast<const void*>(input_ptr), reinterpret_cast<void*>(output_ptr), io_dtype,
                 config_.pool);
}

void TMACLinear::forward(int qlen, const void* input, void* output, TMACDtype io_dtype, WorkerPool* override_pool) {
  void* outs[1] = {output};
  forward_split(qlen, input, outs, 1, io_dtype, override_pool);
}

void TMACLinear::forward_split(int qlen, const void* input, void* const* outputs, int num_outputs, TMACDtype io_dtype,
                               WorkerPool* override_pool) {
  if (qlen <= 0) {
    return;
  }
  if (!weights_loaded_) {
    throw std::runtime_error("TMACLinear::forward_split called before load_gptq_weights()");
  }
  if (input == nullptr || outputs == nullptr || num_outputs <= 0) {
    throw std::invalid_argument("TMACLinear::forward_split: input and outputs must be non-null");
  }
  const bool use_split_outputs = (num_outputs > 1);
  if (use_split_outputs && num_outputs != static_cast<int>(split_sizes_.size())) {
    throw std::invalid_argument("TMACLinear::forward_split: num_outputs does not match configured split_sizes");
  }
  for (int s = 0; s < num_outputs; ++s) {
    if (outputs[s] == nullptr) {
      throw std::invalid_argument("TMACLinear::forward_split: output pointer is null");
    }
  }

  WorkerPool* pool = (override_pool != nullptr) ? override_pool : config_.pool;
  const bool use_numa_shards =
      (pool != nullptr && shards_.size() > 1 && pool->config.subpool_count == static_cast<int>(shards_.size()));
  const int chunk_max = std::max(1, workspace_max_qlen_);
  const size_t elem_sz = dtype_elem_bytes(io_dtype);
  const int K = config_.input_size;
  const int M = config_.output_size;

  for (int offset = 0; offset < qlen; offset += chunk_max) {
    const int cur_qlen = std::min(chunk_max, qlen - offset);
    const uint8_t* in_bytes = static_cast<const uint8_t*>(input) + static_cast<size_t>(offset) * K * elem_sz;

    // Step 1: Build shared activation LUTs ONCE for cur_qlen tokens across all fused outputs
    const int act_gs = tiling_.act_group_size;
    const int groups_per_tok = K / act_gs;
    const int total_lut_groups = cur_qlen * groups_per_tok;

    auto build_lut_group = [&](int idx) {
      const int tok = idx / groups_per_tok;
      const int grp = idx % groups_per_tok;
      const uint8_t* src_grp =
          in_bytes + (static_cast<size_t>(tok) * K + static_cast<size_t>(grp) * act_gs) * elem_sz;
      int8_t* dst_lut = qlut_ + (static_cast<size_t>(tok) * K * 4) + static_cast<size_t>(grp) * act_gs * 4;
      float* dst_s = lut_scales_ + static_cast<size_t>(tok) * groups_per_tok + grp;
      float* dst_b = lut_biases_ + static_cast<size_t>(tok) * groups_per_tok + grp;
#if TMAC_SIMD_AVX512BW || TMAC_SIMD_AVX2
      lut_ctor_one_group_avx2(src_grp, io_dtype, act_gs, dst_lut, dst_s, dst_b);
#elif TMAC_SIMD_NEON
      lut_ctor_one_group_neon(src_grp, io_dtype, act_gs, dst_lut, dst_s, dst_b);
#else
      lut_ctor_one_group_fallback(src_grp, io_dtype, act_gs, dst_lut, dst_s, dst_b);
#endif
    };

    if (total_lut_groups <= 256 || pool == nullptr) {
      for (int idx = 0; idx < total_lut_groups; ++idx) {
        build_lut_group(idx);
      }
    } else {
      run_parallel_tasks(pool, total_lut_groups, build_lut_group);
    }

    // Step 2: Single WorkerPool dispatch across NUMA-local M-tiles
    const int bm = tiling_.bm;
    const int m_tile = bm / tiling_.bits;

#if TMAC_HAS_SIMD_KERNEL
    struct TokBatch {
      int start;
      int count;
    };
    constexpr int kStackBatchCap = 64;
    TokBatch stack_batches[kStackBatchCap];
    std::vector<TokBatch> heap_batches;
    const int est_batches = (cur_qlen + 3) / 4 + 2;
    TokBatch* batches_ptr = stack_batches;
    if (est_batches > kStackBatchCap) {
      heap_batches.resize(static_cast<size_t>(est_batches));
      batches_ptr = heap_batches.data();
    }
    int n_batches = 0;
    int tok_pos = 0;
    while (tok_pos + 4 <= cur_qlen) {
      batches_ptr[n_batches++] = {tok_pos, 4};
      tok_pos += 4;
    }
    if (tok_pos + 2 <= cur_qlen) {
      batches_ptr[n_batches++] = {tok_pos, 2};
      tok_pos += 2;
    }
    if (tok_pos < cur_qlen) {
      batches_ptr[n_batches++] = {tok_pos, 1};
    }

    auto run_one_tile_batch = [&](int tile_m, const TokBatch& tb) {
      const uint8_t* a_tile = tile_qw_ptrs_[static_cast<size_t>(tile_m)];
      const uint16_t* sc_tile = tile_sc_ptrs_[static_cast<size_t>(tile_m)];

      int out_row_stride = M;
      int out_col_offset = tile_m * m_tile;
      uint8_t* out_split_base = nullptr;
      if (use_split_outputs) {
        const int sp_idx = tile_split_idx_[static_cast<size_t>(tile_m)];
        out_row_stride = tile_split_stride_[static_cast<size_t>(tile_m)];
        out_col_offset = tile_local_offset_[static_cast<size_t>(tile_m)];
        out_split_base =
            static_cast<uint8_t*>(outputs[sp_idx]) + static_cast<size_t>(offset) * out_row_stride * elem_sz;
      } else {
        out_split_base = static_cast<uint8_t*>(outputs[0]) + static_cast<size_t>(offset) * M * elem_sz;
      }

      if (tb.count == 4) {
        run_tile_ntok_simd<4>(tiling_, a_tile, sc_tile, one_scale_val_, qlut_, lut_scales_, lut_biases_, K,
                              out_row_stride, out_col_offset, tb.start, out_split_base, io_dtype);
      } else if (tb.count == 2) {
        run_tile_ntok_simd<2>(tiling_, a_tile, sc_tile, one_scale_val_, qlut_, lut_scales_, lut_biases_, K,
                              out_row_stride, out_col_offset, tb.start, out_split_base, io_dtype);
      } else {
        run_tile_ntok_simd<1>(tiling_, a_tile, sc_tile, one_scale_val_, qlut_, lut_scales_, lut_biases_, K,
                              out_row_stride, out_col_offset, tb.start, out_split_base, io_dtype);
      }
    };

    const bool tile_outer = (n_batches == 1 || tiling_.n_tile_num >= 2 * count_pool_threads(pool));
    if (use_numa_shards) {
      pool->dispense_backend()->do_numa_job([&](int sub_id) {
        const auto& stiles = shards_[static_cast<size_t>(sub_id)].tiles;
        if (stiles.empty()) {
          return;
        }
        if (tile_outer) {
          pool->get_subpool(sub_id)->do_work_stealing_job(
              static_cast<int>(stiles.size()), nullptr,
              [&](int local_i) {
                const int tile_m = stiles[static_cast<size_t>(local_i)];
                for (int b_idx = 0; b_idx < n_batches; ++b_idx) {
                  run_one_tile_batch(tile_m, batches_ptr[b_idx]);
                }
              },
              nullptr);
        } else {
          const int sub_jobs = static_cast<int>(stiles.size()) * n_batches;
          pool->get_subpool(sub_id)->do_work_stealing_job(
              sub_jobs, nullptr,
              [&](int job_id) {
                const int tile_m = stiles[static_cast<size_t>(job_id / n_batches)];
                const int b_idx = job_id % n_batches;
                run_one_tile_batch(tile_m, batches_ptr[b_idx]);
              },
              nullptr);
        }
      });
    } else if (tile_outer) {
      run_parallel_tasks(pool, tiling_.n_tile_num, [&](int tile_m) {
        for (int b_idx = 0; b_idx < n_batches; ++b_idx) {
          run_one_tile_batch(tile_m, batches_ptr[b_idx]);
        }
      });
    } else {
      const int total_jobs = tiling_.n_tile_num * n_batches;
      run_parallel_tasks(pool, total_jobs, [&](int job_id) {
        const int tile_m = job_id / n_batches;
        const int b_idx = job_id % n_batches;
        run_one_tile_batch(tile_m, batches_ptr[b_idx]);
      });
    }
#else
    auto run_fallback_job = [&](int tok, int tile_m) {
      const uint8_t* a_tile = tile_qw_ptrs_[static_cast<size_t>(tile_m)];
      const uint16_t* sc_tile = tile_sc_ptrs_[static_cast<size_t>(tile_m)];
      const int8_t* qlut_tok = qlut_ + static_cast<size_t>(tok) * K * 4;
      const float* ls_tok = lut_scales_ + static_cast<size_t>(tok) * groups_per_tok;
      const float* lb_tok = lut_biases_ + static_cast<size_t>(tok) * groups_per_tok;

      uint8_t* dst = nullptr;
      if (use_split_outputs) {
        const int sp_idx = tile_split_idx_[static_cast<size_t>(tile_m)];
        const int sp_stride = tile_split_stride_[static_cast<size_t>(tile_m)];
        const int sp_col = tile_local_offset_[static_cast<size_t>(tile_m)];
        dst = static_cast<uint8_t*>(outputs[sp_idx]) +
              (static_cast<size_t>(offset + tok) * sp_stride + static_cast<size_t>(sp_col)) * elem_sz;
      } else {
        dst = static_cast<uint8_t*>(outputs[0]) +
              (static_cast<size_t>(offset + tok) * M + static_cast<size_t>(tile_m * m_tile)) * elem_sz;
      }
      tbl_tile_one_token_fallback(tiling_, a_tile, sc_tile, one_scale_val_, qlut_tok, ls_tok, lb_tok, K, dst, io_dtype);
    };

    if (use_numa_shards) {
      pool->dispense_backend()->do_numa_job([&](int sub_id) {
        const auto& stiles = shards_[static_cast<size_t>(sub_id)].tiles;
        const int sub_jobs = cur_qlen * static_cast<int>(stiles.size());
        if (sub_jobs > 0) {
          pool->get_subpool(sub_id)->do_work_stealing_job(
              sub_jobs, nullptr,
              [&](int job_id) {
                const int tok = job_id / static_cast<int>(stiles.size());
                const int tile_m = stiles[static_cast<size_t>(job_id % static_cast<int>(stiles.size()))];
                run_fallback_job(tok, tile_m);
              },
              nullptr);
        }
      });
    } else {
      const int total_jobs = cur_qlen * tiling_.n_tile_num;
      run_parallel_tasks(pool, total_jobs, [&](int job_id) {
        run_fallback_job(job_id / tiling_.n_tile_num, job_id % tiling_.n_tile_num);
      });
    }
#endif
  }
}

void TMACLinear::forward_swiglu(int qlen, const void* input, void* output, TMACDtype io_dtype,
                                WorkerPool* override_pool) {
  if (qlen <= 0) {
    return;
  }
  if (!weights_loaded_) {
    throw std::runtime_error("TMACLinear::forward_swiglu called before load_gptq_weights()");
  }
  if (input == nullptr || output == nullptr) {
    throw std::invalid_argument("TMACLinear::forward_swiglu: input and output pointers must be non-null");
  }
  if (!is_paired_2split_) {
    throw std::invalid_argument("TMACLinear::forward_swiglu requires 2 equal split_sizes (Gate + Up)");
  }

  WorkerPool* pool = (override_pool != nullptr) ? override_pool : config_.pool;
  const bool use_numa_shards =
      (pool != nullptr && shards_.size() > 1 && pool->config.subpool_count == static_cast<int>(shards_.size()));
  const int chunk_max = std::max(1, workspace_max_qlen_);
  const size_t elem_sz = dtype_elem_bytes(io_dtype);
  const int K = config_.input_size;
  const int m_half = split_sizes_[0];
  const int half_tiles = tiling_.n_tile_num / 2;

  for (int offset = 0; offset < qlen; offset += chunk_max) {
    const int cur_qlen = std::min(chunk_max, qlen - offset);
    const uint8_t* in_bytes = static_cast<const uint8_t*>(input) + static_cast<size_t>(offset) * K * elem_sz;
    uint8_t* out_bytes = static_cast<uint8_t*>(output) + static_cast<size_t>(offset) * m_half * elem_sz;

    const int act_gs = tiling_.act_group_size;
    const int groups_per_tok = K / act_gs;
    const int total_lut_groups = cur_qlen * groups_per_tok;

    auto build_lut_group = [&](int idx) {
      const int tok = idx / groups_per_tok;
      const int grp = idx % groups_per_tok;
      const uint8_t* src_grp =
          in_bytes + (static_cast<size_t>(tok) * K + static_cast<size_t>(grp) * act_gs) * elem_sz;
      int8_t* dst_lut = qlut_ + (static_cast<size_t>(tok) * K * 4) + static_cast<size_t>(grp) * act_gs * 4;
      float* dst_s = lut_scales_ + static_cast<size_t>(tok) * groups_per_tok + grp;
      float* dst_b = lut_biases_ + static_cast<size_t>(tok) * groups_per_tok + grp;
#if TMAC_SIMD_AVX512BW || TMAC_SIMD_AVX2
      lut_ctor_one_group_avx2(src_grp, io_dtype, act_gs, dst_lut, dst_s, dst_b);
#elif TMAC_SIMD_NEON
      lut_ctor_one_group_neon(src_grp, io_dtype, act_gs, dst_lut, dst_s, dst_b);
#else
      lut_ctor_one_group_fallback(src_grp, io_dtype, act_gs, dst_lut, dst_s, dst_b);
#endif
    };

    if (total_lut_groups <= 256 || pool == nullptr) {
      for (int idx = 0; idx < total_lut_groups; ++idx) {
        build_lut_group(idx);
      }
    } else {
      run_parallel_tasks(pool, total_lut_groups, build_lut_group);
    }

    const int bm = tiling_.bm;
    const int m_tile = bm / tiling_.bits;

#if TMAC_HAS_SIMD_KERNEL
    struct TokBatch {
      int start;
      int count;
    };
    constexpr int kStackBatchCap = 64;
    TokBatch stack_batches[kStackBatchCap];
    std::vector<TokBatch> heap_batches;
    const int est_batches = (cur_qlen + 3) / 4 + 2;
    TokBatch* batches_ptr = stack_batches;
    if (est_batches > kStackBatchCap) {
      heap_batches.resize(static_cast<size_t>(est_batches));
      batches_ptr = heap_batches.data();
    }
    int n_batches = 0;
    int tok_pos = 0;
    while (tok_pos + 4 <= cur_qlen) {
      batches_ptr[n_batches++] = {tok_pos, 4};
      tok_pos += 4;
    }
    if (tok_pos + 2 <= cur_qlen) {
      batches_ptr[n_batches++] = {tok_pos, 2};
      tok_pos += 2;
    }
    if (tok_pos < cur_qlen) {
      batches_ptr[n_batches++] = {tok_pos, 1};
    }

    auto run_pair_batch = [&](int pair_tile, const TokBatch& tb) {
      const int up_tile = half_tiles + pair_tile;
      const uint8_t* a_gate = tile_qw_ptrs_[static_cast<size_t>(pair_tile)];
      const uint8_t* a_up = tile_qw_ptrs_[static_cast<size_t>(up_tile)];
      const uint16_t* sc_gate = tile_sc_ptrs_[static_cast<size_t>(pair_tile)];
      const uint16_t* sc_up = tile_sc_ptrs_[static_cast<size_t>(up_tile)];
      const int out_col = pair_tile * m_tile;

      if (tb.count == 4) {
        run_paired_swiglu_tile_ntok_simd<4>(tiling_, a_gate, sc_gate, a_up, sc_up, one_scale_val_, qlut_, lut_scales_,
                                            lut_biases_, K, m_half, out_col, tb.start, out_bytes, io_dtype);
      } else if (tb.count == 2) {
        run_paired_swiglu_tile_ntok_simd<2>(tiling_, a_gate, sc_gate, a_up, sc_up, one_scale_val_, qlut_, lut_scales_,
                                            lut_biases_, K, m_half, out_col, tb.start, out_bytes, io_dtype);
      } else {
        run_paired_swiglu_tile_ntok_simd<1>(tiling_, a_gate, sc_gate, a_up, sc_up, one_scale_val_, qlut_, lut_scales_,
                                            lut_biases_, K, m_half, out_col, tb.start, out_bytes, io_dtype);
      }
    };

    const bool tile_outer = (n_batches == 1 || half_tiles >= 2 * count_pool_threads(pool));
    if (use_numa_shards) {
      pool->dispense_backend()->do_numa_job([&](int sub_id) {
        const auto& ptiles = shards_[static_cast<size_t>(sub_id)].pair_tiles;
        if (ptiles.empty()) {
          return;
        }
        if (tile_outer) {
          pool->get_subpool(sub_id)->do_work_stealing_job(
              static_cast<int>(ptiles.size()), nullptr,
              [&](int local_i) {
                const int pair_tile = ptiles[static_cast<size_t>(local_i)];
                for (int b_idx = 0; b_idx < n_batches; ++b_idx) {
                  run_pair_batch(pair_tile, batches_ptr[b_idx]);
                }
              },
              nullptr);
        } else {
          const int sub_jobs = static_cast<int>(ptiles.size()) * n_batches;
          pool->get_subpool(sub_id)->do_work_stealing_job(
              sub_jobs, nullptr,
              [&](int job_id) {
                const int pair_tile = ptiles[static_cast<size_t>(job_id / n_batches)];
                const int b_idx = job_id % n_batches;
                run_pair_batch(pair_tile, batches_ptr[b_idx]);
              },
              nullptr);
        }
      });
    } else if (tile_outer) {
      run_parallel_tasks(pool, half_tiles, [&](int pair_tile) {
        for (int b_idx = 0; b_idx < n_batches; ++b_idx) {
          run_pair_batch(pair_tile, batches_ptr[b_idx]);
        }
      });
    } else {
      const int total_jobs = half_tiles * n_batches;
      run_parallel_tasks(pool, total_jobs, [&](int job_id) {
        const int pair_tile = job_id / n_batches;
        const int b_idx = job_id % n_batches;
        run_pair_batch(pair_tile, batches_ptr[b_idx]);
      });
    }
#else
    (void)use_numa_shards;
    (void)half_tiles;
    (void)bm;
    (void)m_tile;
    std::vector<uint8_t> gate_tmp(static_cast<size_t>(cur_qlen) * m_half * elem_sz);
    std::vector<uint8_t> up_tmp(static_cast<size_t>(cur_qlen) * m_half * elem_sz);
    void* outs[2] = {gate_tmp.data(), up_tmp.data()};
    forward_split(cur_qlen, in_bytes, outs, 2, io_dtype, pool);
    const size_t total_elems = static_cast<size_t>(cur_qlen) * m_half;
    for (size_t idx = 0; idx < total_elems; ++idx) {
      const float g = read_elem_as_fp32(gate_tmp.data(), idx, io_dtype);
      const float u = read_elem_as_fp32(up_tmp.data(), idx, io_dtype);
      const float sg = (g / (1.0f + std::exp(-std::max(-87.3f, std::min(87.3f, g))))) * u;
      write_fp32_as_elem(out_bytes, idx, sg, io_dtype);
    }
#endif
  }
}
