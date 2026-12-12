/**
 * @Description  :
 * @Author       : chenht2022
 * @Date         : 2024-07-12 10:07:58
 * @Version      : 1.0.0
 * @LastEditors  : kkk1nak0
 * @LastEditTime : 2024-08-15 07:45:18
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/
#include "linear.h"

#include <cstdlib>
#include <cstring>
#if defined(__linux__)
#include <numa.h>
#endif

Linear::Linear(LinearConfig config) {
  config_ = config;
  proj_ = config_.proj;

  MemoryRequest mem_requests;
  mem_requests.append_pointer(&input_fp32_, sizeof(float) * config_.group_max_len * config_.input_size);
  mem_requests.append_pointer(&proj_input_,
                              config_.group_max_len * config_.input_size *
                                  ggml_type_size(ggml_internal_get_type_traits(config_.proj_type).vec_dot_type) /
                                  ggml_blck_size(ggml_internal_get_type_traits(config_.proj_type).vec_dot_type));
  mem_requests.append_pointer(&proj_output_, sizeof(float) * config_.group_max_len * config_.output_size);
  shared_mem_buffer.alloc(this, mem_requests);
}

Linear::~Linear() {
  free_numa_shards();
  shared_mem_buffer.dealloc(this);
}

void Linear::free_numa_shards() {
  for (auto& sh : numa_shards_) {
#if defined(__linux__)
    if (sh.used_numa_alloc && sh.proj != nullptr && sh.alloc_bytes > 0) {
      numa_free(sh.proj, sh.alloc_bytes);
      continue;
    }
#endif
    if (sh.proj != nullptr) {
      std::free(sh.proj);
    }
  }
  numa_shards_.clear();
  sharded_pool_ = nullptr;
}

void Linear::ensure_numa_shards(WorkerPool* backend) {
  if (backend == nullptr || backend->config.subpool_count <= 1) {
    return;
  }
  if (sharded_pool_ == backend && static_cast<int>(numa_shards_.size()) == backend->config.subpool_count) {
    return;
  }
  free_numa_shards();

  const int subpools = backend->config.subpool_count;
  const int nth = config_.output_size / config_.stride;
  const size_t task_bytes = static_cast<size_t>(config_.stride) * static_cast<size_t>(config_.input_size) *
                            ggml_type_size(config_.proj_type) / ggml_blck_size(config_.proj_type);

  int total_threads = 0;
  for (int t : backend->config.subpool_thread_count) {
    total_threads += std::max(0, t);
  }
  total_threads = std::max(1, total_threads);

  numa_shards_.resize(static_cast<size_t>(subpools));
  int assigned_threads = 0;
  int prev_end = 0;
  for (int s = 0; s < subpools; ++s) {
    assigned_threads += std::max(0, backend->config.subpool_thread_count[static_cast<size_t>(s)]);
    const int next_end = (s + 1 == subpools)
                             ? nth
                             : static_cast<int>((static_cast<int64_t>(nth) * assigned_threads) / total_threads);
    auto& sh = numa_shards_[static_cast<size_t>(s)];
    sh.numa_node = backend->config.subpool_numa_map[static_cast<size_t>(s)];
    sh.task_begin = prev_end;
    sh.task_count = std::max(0, next_end - prev_end);
    sh.alloc_bytes = static_cast<size_t>(sh.task_count) * task_bytes;
    prev_end = next_end;

    if (sh.alloc_bytes > 0) {
#if defined(__linux__)
      if (numa_available() >= 0 && sh.numa_node >= 0) {
        sh.proj = static_cast<uint8_t*>(numa_alloc_onnode(sh.alloc_bytes, sh.numa_node));
        if (sh.proj != nullptr) {
          sh.used_numa_alloc = true;
        }
      }
#endif
      if (sh.proj == nullptr) {
        void* p = nullptr;
        if (posix_memalign(&p, 64, sh.alloc_bytes) != 0 || p == nullptr) {
          throw std::bad_alloc();
        }
        sh.proj = static_cast<uint8_t*>(p);
        sh.used_numa_alloc = false;
      }
    }
  }

  backend->dispense_backend()->do_numa_job([&](int sub_id) {
    auto& sh = numa_shards_[static_cast<size_t>(sub_id)];
    if (sh.task_count > 0 && sh.proj != nullptr) {
      backend->get_subpool(sub_id)->do_work_stealing_job(
          sh.task_count, nullptr,
          [&](int local_i) {
            const uint8_t* src =
                static_cast<const uint8_t*>(proj_) + static_cast<size_t>(sh.task_begin + local_i) * task_bytes;
            std::memcpy(sh.proj + static_cast<size_t>(local_i) * task_bytes, src, task_bytes);
          },
          nullptr);
    }
  });
  sharded_pool_ = backend;
}

void Linear::warm_up(WorkerPool* backend) {
  std::vector<float> input_fp32(config_.input_size);
  std::vector<uint8_t> input(config_.input_size * ggml_type_size(config_.hidden_type) /
                             ggml_blck_size(config_.hidden_type));
  std::vector<uint8_t> output(config_.output_size * ggml_type_size(config_.hidden_type) /
                              ggml_blck_size(config_.hidden_type));
  for (int i = 0; i < config_.input_size; i++) {
    input_fp32[i] = 0;
  }
  from_float(input_fp32.data(), input.data(), config_.input_size, config_.hidden_type);
  forward_many(1, input.data(), output.data(), backend);
}

void Linear::forward_many(int qlen, const void* input, void* output, WorkerPool* backend) {
  const void* proj_input_ptr;
  if (config_.hidden_type == ggml_internal_get_type_traits(config_.proj_type).vec_dot_type) {
    proj_input_ptr = input;
  } else {
    to_float(input, input_fp32_, qlen * config_.input_size, config_.hidden_type);
    from_float(input_fp32_, proj_input_, qlen * config_.input_size,
               ggml_internal_get_type_traits(config_.proj_type).vec_dot_type);
    proj_input_ptr = proj_input_;
  }
  int nth = config_.output_size / config_.stride;
  const size_t task_bytes = static_cast<size_t>(config_.stride) * static_cast<size_t>(config_.input_size) *
                            ggml_type_size(config_.proj_type) / ggml_blck_size(config_.proj_type);

  auto run_task = [&](int ith, void* proj_ptr) {
    float* proj_output_ptr = proj_output_ + ith * config_.stride;
    const auto traits = ggml_internal_get_type_traits(config_.proj_type);
    const bool ok = llamafile_sgemm(
        config_.stride, qlen, config_.input_size / ggml_blck_size(config_.proj_type), proj_ptr,
        config_.input_size / ggml_blck_size(config_.proj_type), proj_input_ptr,
        config_.input_size / ggml_blck_size(config_.proj_type), proj_output_ptr, config_.output_size, 0, 1,
        GGML_TASK_TYPE_COMPUTE, config_.proj_type, traits.vec_dot_type, GGML_TYPE_F32, GGML_PREC_DEFAULT);
    if (!ok) {
      // Fallback to GGML's SIMD `vec_dot` when `llamafile_sgemm` declines a shape/type
      // (e.g. `GGML_TYPE_F16` with `qlen == 1` on ARM64 tinyblas).
      const auto vec_dot = traits.vec_dot;
      const size_t w_row_bytes = static_cast<size_t>(config_.input_size) * ggml_type_size(config_.proj_type) /
                                 ggml_blck_size(config_.proj_type);
      const size_t x_row_bytes = static_cast<size_t>(config_.input_size) * ggml_type_size(traits.vec_dot_type) /
                                 ggml_blck_size(traits.vec_dot_type);
      for (int q = 0; q < qlen; ++q) {
        const uint8_t* x_row = static_cast<const uint8_t*>(proj_input_ptr) + static_cast<size_t>(q) * x_row_bytes;
        float* y_row = proj_output_ + static_cast<size_t>(q) * config_.output_size + ith * config_.stride;
        for (int r = 0; r < config_.stride; ++r) {
          const uint8_t* w_row = static_cast<const uint8_t*>(proj_ptr) + static_cast<size_t>(r) * w_row_bytes;
          vec_dot(config_.input_size, &y_row[r], 0, w_row, 0, x_row, 0, 1);
        }
      }
    }
    if (config_.stride % ggml_blck_size(config_.hidden_type) == 0) {
      for (int i = 0; i < qlen; i++) {
        float* output_fp32_ptr = proj_output_ + i * config_.output_size + ith * config_.stride;
        void* output_ptr =
            (uint8_t*)output +
            i * config_.output_size * ggml_type_size(config_.hidden_type) / ggml_blck_size(config_.hidden_type) +
            ith * config_.stride * ggml_type_size(config_.hidden_type) / ggml_blck_size(config_.hidden_type);
        from_float(output_fp32_ptr, output_ptr, config_.stride, config_.hidden_type);
      }
    }
  };

  if (backend != nullptr && backend->config.subpool_count > 1) {
    ensure_numa_shards(backend);
    backend->dispense_backend()->do_numa_job([&](int sub_id) {
      const auto& sh = numa_shards_[static_cast<size_t>(sub_id)];
      if (sh.task_count > 0) {
        backend->get_subpool(sub_id)->do_work_stealing_job(
            sh.task_count, nullptr,
            [&](int local_i) { run_task(sh.task_begin + local_i, sh.proj + static_cast<size_t>(local_i) * task_bytes); },
            nullptr);
      }
    });
  } else {
    backend->do_work_stealing_job(
        nth, nullptr,
        [&](int task_id) { run_task(task_id, static_cast<uint8_t*>(proj_) + static_cast<size_t>(task_id) * task_bytes); },
        nullptr);
  }
  if (config_.stride % ggml_blck_size(config_.hidden_type) != 0) {
    from_float(proj_output_, output, qlen * config_.output_size, config_.hidden_type);
  }
}

void Linear::forward(int qlen, const void* input, void* output, WorkerPool* backend) {
  if (qlen <= 0) {
    return;
  }
  int forward_len = std::min(qlen, config_.group_max_len);
  forward_many(forward_len, input, output, backend);
  forward(qlen - forward_len,
          (uint8_t*)input + forward_len * config_.input_size * ggml_type_size(config_.hidden_type) /
                                ggml_blck_size(config_.hidden_type),
          (uint8_t*)output + forward_len * config_.output_size * ggml_type_size(config_.hidden_type) /
                                 ggml_blck_size(config_.hidden_type),
          backend);
}
