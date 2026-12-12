/**
 * @Description  : T-MAC Lookup-Table (LUT) Mixed-Precision Linear Operator for KT-Kernel
 *                 Supports W{1,2,3,4}A{16,32} GPTQ (symmetric & asymmetric) and BitNet weights
 *                 with macro-dispatched AVX-512BW / AVX2 (x86_64) and ARM NEON (AArch64) backends
 *                 plus multi-socket NUMA-local weight sharding.
 **/
#ifndef CPUINFER_OPERATOR_TMAC_GEMM_HPP
#define CPUINFER_OPERATOR_TMAC_GEMM_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../cpu_backend/worker_pool.h"

enum class TMACDtype : int {
  FP32 = 0,
  FP16 = 1,
  BF16 = 2,
};

struct TMACLinearConfig {
  int input_size = 0;       // K
  int output_size = 0;      // M
  int bits = 2;             // 1, 2, 3, 4
  int group_size = 64;      // 32, 64, 128, 256, or -1 (per-tensor single scale)
  bool zero_point = true;   // true if asymmetric GPTQ (has qzeros)
  bool gptq_v2 = true;      // true for GPTQModel v2 (no +1 offset on qzeros), false for legacy AutoGPTQ
  int max_qlen = 4096;      // pre-allocated activation LUT workspace capacity
  WorkerPool* pool = nullptr;
  std::vector<int> split_sizes;  // optional fused output splits (e.g. {4096, 1024, 1024} for QKV)

  TMACLinearConfig() = default;
  TMACLinearConfig(int input_size_, int output_size_, int bits_, int group_size_, bool zero_point_,
                   bool gptq_v2_ = true, int max_qlen_ = 4096, WorkerPool* pool_ = nullptr,
                   std::vector<int> split_sizes_ = {})
      : input_size(input_size_),
        output_size(output_size_),
        bits(bits_),
        group_size(group_size_),
        zero_point(zero_point_),
        gptq_v2(gptq_v2_),
        max_qlen(max_qlen_),
        pool(pool_),
        split_sizes(std::move(split_sizes_)) {}
};

struct TMACTilingInfo {
  int g = 4;
  int ngroups_per_elem = 2;
  int q_group_size = 64;
  int act_group_size = 64;
  int actk = 16;      // act_group_size / 4
  int kfactor = 16;   // 8 or 16
  int bits = 2;
  int bm = 256;       // bit-rows per tile (m_tile = bm / bits output channels)
  int n_tile_num = 1; // (M * bits) / bm
  bool has_zero_point = true;
  bool one_scale = false;
};

class TMACLinear {
 public:
  explicit TMACLinear(TMACLinearConfig config);
  ~TMACLinear();

  TMACLinear(const TMACLinear&) = delete;
  TMACLinear& operator=(const TMACLinear&) = delete;

  // Pack from HuggingFace GPTQ tensors:
  //   qweight : [K / (32 / bits), M] int32
  //   scales  : [K / group_size, M] (dtype specified by scales_dtype: FP16/BF16/FP32)
  //   qzeros  : [K / group_size, M / (32 / bits)] int32 (ignored if config.zero_point == false)
  void load_gptq_weights(intptr_t qweight_ptr, intptr_t scales_ptr, intptr_t qzeros_ptr,
                         TMACDtype scales_dtype = TMACDtype::FP16);

  // Direct synchronous forward (for pure-CPU Python calls with GIL released)
  void forward(int qlen, const void* input, void* output, TMACDtype io_dtype = TMACDtype::FP16,
               WorkerPool* override_pool = nullptr);

  // Fused shared-LUT multi-output forward (writes directly into disjoint contiguous output tensors, e.g. Q/K/V or Gate/Up)
  void forward_split(int qlen, const void* input, void* const* outputs, int num_outputs,
                     TMACDtype io_dtype = TMACDtype::FP16, WorkerPool* override_pool = nullptr);

  // Fused shared-LUT Gate+Up + in-register SwiGLU: output = SiLU(Gate(input)) * Up(input)
  void forward_swiglu(int qlen, const void* input, void* output, TMACDtype io_dtype = TMACDtype::FP16,
                      WorkerPool* override_pool = nullptr);

  void forward_binding(int qlen, intptr_t input_ptr, intptr_t output_ptr, TMACDtype io_dtype = TMACDtype::FP16);
  void forward_split2_binding(int qlen, intptr_t input_ptr, intptr_t out0_ptr, intptr_t out1_ptr,
                              TMACDtype io_dtype = TMACDtype::FP16);
  void forward_split3_binding(int qlen, intptr_t input_ptr, intptr_t out0_ptr, intptr_t out1_ptr, intptr_t out2_ptr,
                              TMACDtype io_dtype = TMACDtype::FP16);
  void forward_swiglu_binding(int qlen, intptr_t input_ptr, intptr_t output_ptr, TMACDtype io_dtype = TMACDtype::FP16);

  void warm_up();

  static const char* simd_backend();

  size_t packed_weight_bytes() const { return qweights_bytes_ + scales_bytes_; }
  double effective_bpw() const {
    const double elems = static_cast<double>(config_.input_size) * static_cast<double>(config_.output_size);
    return elems > 0.0 ? (static_cast<double>(packed_weight_bytes()) * 8.0) / elems : 0.0;
  }
  int numa_shards() const { return static_cast<int>(shards_.size()); }
  const TMACTilingInfo& tiling() const { return tiling_; }
  const std::vector<int>& split_sizes() const { return split_sizes_; }

 private:
  struct NumaWeightShard {
    int numa_node = -1;
    uint8_t* qweights = nullptr;
    uint16_t* scales = nullptr;
    size_t qweights_alloc_bytes = 0;
    size_t scales_alloc_bytes = 0;
    bool used_numa_alloc = false;
    std::vector<int> tiles;       // tile_m indices owned by this NUMA subpool
    std::vector<int> pair_tiles;  // pair_tile indices [0, half_tiles) owned by this subpool (for Gate+Up SwiGLU)
  };

  void ensure_workspace(int qlen);
  void select_tiling(int num_threads);
  void init_weight_shards();

  TMACLinearConfig config_;
  TMACTilingInfo tiling_;
  bool weights_loaded_ = false;
  bool is_paired_2split_ = false;
  std::vector<int> split_sizes_;
  std::vector<int> tile_split_idx_;
  std::vector<int> tile_split_stride_;
  std::vector<int> tile_local_offset_;

  // NUMA-sharded 64-byte/page-aligned packed weights & FP16 interleaved scales/zeros (2.500 bpw for W2G64)
  std::vector<NumaWeightShard> shards_;
  std::vector<uint8_t*> tile_qw_ptrs_;
  std::vector<uint16_t*> tile_sc_ptrs_;
  size_t tile_qw_bytes_ = 0;
  size_t tile_sc_elems_ = 0;
  float one_scale_val_ = 1.0f;
  size_t qweights_bytes_ = 0;
  size_t scales_bytes_ = 0;
  size_t scales_count_ = 0;

  // Pre-allocated 64-byte aligned workspace for activation LUTs
  int workspace_max_qlen_ = 0;
  int8_t* qlut_ = nullptr;        // [max_qlen, K * 4]
  float* lut_scales_ = nullptr;   // [max_qlen, K / act_group_size]
  float* lut_biases_ = nullptr;   // [max_qlen, K / act_group_size]
};

#endif  // CPUINFER_OPERATOR_TMAC_GEMM_HPP
