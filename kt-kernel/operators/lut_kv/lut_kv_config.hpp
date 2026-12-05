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

namespace kt_lut_kv {
constexpr int kSubpagesPerPage = 2;
constexpr int kPageTokens = kSubpagesPerPage * LUT_KV_PAGE_TOKENS;
}  // namespace kt_lut_kv

struct LUTKVConfig {
  int layer_num = 1;
  int q_head_num = 32;
  int kv_head_num = 8;
  int head_dim = LUT_KV_D_HEAD;        // Fixed 128
  int page_size = kt_lut_kv::kPageTokens;  // 128 tokens, stored in two independently sealed 64-token subpages
  int max_pages = 256;                 // Physical pages per KV head per layer
  int sink_tokens = LUT_KV_DEFAULT_SINK;
  float blasst_a = LUT_KV_BLASST_DISABLED;
  int enable_split_kv = 1;  // Page-parallel decode; zero selects head-only decode
  WorkerPool* pool = nullptr;

  LUTKVConfig() = default;
  LUTKVConfig(int layer_num_, int q_head_num_, int kv_head_num_, int max_pages_,
              int sink_tokens_ = LUT_KV_DEFAULT_SINK, float blasst_a_ = LUT_KV_BLASST_DISABLED,
              int enable_split_kv_ = 1, WorkerPool* pool_ = nullptr)
      : layer_num(layer_num_),
        q_head_num(q_head_num_),
        kv_head_num(kv_head_num_),
        head_dim(LUT_KV_D_HEAD),
        page_size(kt_lut_kv::kPageTokens),
        max_pages(max_pages_),
        sink_tokens(sink_tokens_),
        blasst_a(blasst_a_),
        enable_split_kv(enable_split_kv_),
        pool(pool_) {}
};

#endif  // CPUINFER_OPERATOR_LUT_KV_CONFIG_HPP
