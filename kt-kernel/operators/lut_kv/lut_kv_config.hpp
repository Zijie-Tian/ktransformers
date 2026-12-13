#ifndef CPUINFER_OPERATOR_LUT_KV_CONFIG_HPP
#define CPUINFER_OPERATOR_LUT_KV_CONFIG_HPP

#include <cstdint>

#include "../../cpu_backend/worker_pool.h"
#include "lut_kv_attention.h"

enum class LUTKVDtype : int {
  FP32 = 0,
  FP16 = 1,
  BF16 = 2,
};

inline constexpr int kLUTKVDefaultPageSize = 128;

struct LUTKVConfig {
  int layer_num = 1;
  int q_head_num = 32;
  int kv_head_num = 8;
  int head_dim = LUT_KV_D_HEAD;             // Fixed 128
  int page_size = kLUTKVDefaultPageSize;    // Logical page size (default 128 aligned with Q4_0; multiple of 64)
  int max_pages = 128;                      // Physical logical-pages per KV head per layer
  float blasst_a = LUT_KV_BLASST_DISABLED;
  int enable_split_kv = 1;  // Adaptive Page-0 Seeded Split-KV when local_hq doesn't divide subpool threads
  WorkerPool* pool = nullptr;
  int k_bits = LUT_KV_DEFAULT_K_BITS;  // 2 = NF2-IP (2.50 bpw K, 3.375 bpw KV); 1 = NF1-IP (1.50 bpw K, 2.875 bpw KV)

  LUTKVConfig() = default;
  LUTKVConfig(int layer_num_, int q_head_num_, int kv_head_num_, int max_pages_,
              float blasst_a_ = LUT_KV_BLASST_DISABLED,
              int enable_split_kv_ = 1, WorkerPool* pool_ = nullptr,
              int page_size_ = kLUTKVDefaultPageSize,
              int k_bits_ = LUT_KV_DEFAULT_K_BITS)
      : layer_num(layer_num_),
        q_head_num(q_head_num_),
        kv_head_num(kv_head_num_),
        head_dim(LUT_KV_D_HEAD),
        page_size(page_size_),
        max_pages(max_pages_),
        blasst_a(blasst_a_),
        enable_split_kv(enable_split_kv_),
        pool(pool_),
        k_bits(k_bits_) {}
};

#endif  // CPUINFER_OPERATOR_LUT_KV_CONFIG_HPP
