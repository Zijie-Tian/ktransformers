/**
 * @Description  :
 * @Author       : chenht2022
 * @Date         : 2024-07-12 10:07:58
 * @Version      : 1.0.0
 * @LastEditors  : chenht2022
 * @LastEditTime : 2024-07-25 10:35:00
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/
#ifndef CPUINFER_OPERATOR_LINEAR_H
#define CPUINFER_OPERATOR_LINEAR_H

#include <cmath>
#include <cstdio>
#include <functional>
#include <mutex>
#include <vector>

#include "../../cpu_backend/shared_mem_buffer.h"
#include "../../cpu_backend/worker_pool.h"
#include "conversion.h"
#include "llama.cpp/ggml-impl.h"
#include "llama.cpp/ggml-quants.h"
#include "llama.cpp/ggml.h"
#include "llamafile/sgemm.h"

struct LinearConfig {
  int input_size;
  int output_size;
  int stride;
  int group_max_len;
  void* proj;
  ggml_type proj_type;
  ggml_type hidden_type;

  LinearConfig() {}

  LinearConfig(int input_size, int output_size, int stride, int group_max_len, void* proj, ggml_type proj_type,
               ggml_type hidden_type)
      : input_size(input_size),
        output_size(output_size),
        stride(stride),
        group_max_len(group_max_len),
        proj(proj),
        proj_type(proj_type),
        hidden_type(hidden_type) {}
};

class Linear {
 public:
  Linear(LinearConfig);
  ~Linear();
  void warm_up(WorkerPool* backend);
  void forward_many(int qlen, const void* input, void* output, WorkerPool* backend);
  void forward(int qlen, const void* input, void* output, WorkerPool* backend);

 private:
  struct NumaProjShard {
    int numa_node = -1;
    int task_begin = 0;
    int task_count = 0;
    uint8_t* proj = nullptr;
    size_t alloc_bytes = 0;
    bool used_numa_alloc = false;
  };

  void ensure_numa_shards(WorkerPool* backend);
  void free_numa_shards();

  LinearConfig config_;
  void* proj_;  // [output_size * input_size ( /32 if quantized)]
  WorkerPool* sharded_pool_ = nullptr;
  std::vector<NumaProjShard> numa_shards_;

  float* input_fp32_;    // [group_max_len * input_size]
  uint8_t* proj_input_;  // [group_max_len * input_size *
                         // ggml_type_size(ggml_internal_get_type_traits(proj_type).vec_dot_type) /
                         // ggml_blck_size(ggml_internal_get_type_traits(proj_type).vec_dot_type)]
  float* proj_output_;   // [group_max_len * output_size]
};

#endif