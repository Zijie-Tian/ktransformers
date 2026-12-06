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
  int sink_tokens = 0;                      // Must be 0 (all-quantized LUTAttn cache)
  float blasst_a = LUT_KV_BLASST_DISABLED;
  int enable_split_kv = 1;  // Adaptive Page-0 Seeded Split-KV when local_hq doesn't divide subpool threads
  WorkerPool* pool = nullptr;

  LUTKVConfig() = default;
  LUTKVConfig(int layer_num_, int q_head_num_, int kv_head_num_, int max_pages_,
              int sink_tokens_ = 0, float blasst_a_ = LUT_KV_BLASST_DISABLED,
              int enable_split_kv_ = 1, WorkerPool* pool_ = nullptr,
              int page_size_ = kLUTKVDefaultPageSize)
      : layer_num(layer_num_),
        q_head_num(q_head_num_),
        kv_head_num(kv_head_num_),
        head_dim(LUT_KV_D_HEAD),
        page_size(page_size_),
        max_pages(max_pages_),
        sink_tokens(sink_tokens_),
        blasst_a(blasst_a_),
        enable_split_kv(enable_split_kv_),
        pool(pool_) {}
};

#endif  // CPUINFER_OPERATOR_LUT_KV_CONFIG_HPP
