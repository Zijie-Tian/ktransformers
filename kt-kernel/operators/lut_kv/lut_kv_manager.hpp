#ifndef CPUINFER_OPERATOR_LUT_KV_MANAGER_HPP
#define CPUINFER_OPERATOR_LUT_KV_MANAGER_HPP

#include <numa.h>
#include <sched.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "lut_kv_config.hpp"
#include "lut_kv_tp.hpp"

class TP_LUT_KV {
 public:
  explicit TP_LUT_KV(LUTKVConfig cfg) : config(cfg) {
    if (config.pool == nullptr) {
      throw std::invalid_argument("TP_LUT_KV: config.pool must not be null");
    }
    if (config.layer_num <= 0 || config.q_head_num <= 0 || config.kv_head_num <= 0 || config.max_pages <= 0) {
      throw std::invalid_argument("TP_LUT_KV: layer_num, q_head_num, kv_head_num, and max_pages must be positive");
    }
    if (config.head_dim != LUT_KV_D_HEAD) {
      throw std::invalid_argument("TP_LUT_KV: head_dim must be 128");
    }
    if (config.page_size < LUT_KV_PAGE_TOKENS || (config.page_size % LUT_KV_PAGE_TOKENS) != 0) {
      throw std::invalid_argument("TP_LUT_KV: page_size must be a positive multiple of 64 (e.g. 128)");
    }
    if (config.q_head_num % config.kv_head_num != 0) {
      throw std::invalid_argument("TP_LUT_KV: q_head_num must be divisible by kv_head_num");
    }
    if (config.k_bits != LUT_KV_K_BITS_NF1 && config.k_bits != LUT_KV_K_BITS_NF2) {
      throw std::invalid_argument("TP_LUT_KV: k_bits must be 1 (NF1-IP) or 2 (NF2-IP)");
    }

    tp_count = config.pool->config.subpool_count;
    if (tp_count <= 0) {
      throw std::invalid_argument("TP_LUT_KV: WorkerPool subpool_count must be positive");
    }
    subpool0_numa_ = config.pool->config.subpool_numa_map.empty() ? 0 : config.pool->config.subpool_numa_map[0];
    single_numa_host_ = (numa_available() < 0) || (numa_max_node() <= 0 && subpool0_numa_ == 0);

    tps.resize((size_t)tp_count);
    // Construct each shard on its target NUMA node for first-touch local pages, while avoiding
    // redundant NumaJobDistributor handoff when single-shard execution is already NUMA-local.
    dispatch_tp_shards(
        [this](int tp_idx) { tps[(size_t)tp_idx] = std::make_unique<LUT_KV_TP>(config, tp_idx, tp_count); });
  }

  ~TP_LUT_KV() = default;

  TP_LUT_KV(const TP_LUT_KV&) = delete;
  TP_LUT_KV& operator=(const TP_LUT_KV&) = delete;

  const LUTKVConfig& get_config() const { return config; }
  int get_tp_count() const { return tp_count; }
  int get_k_bits() const { return config.k_bits; }
  bool has_avx512() const { return lut_kv_has_avx512() != 0; }
  bool has_neon_dotprod() const { return lut_kv_has_neon_dotprod() != 0; }

  size_t allocated_bytes() const {
    size_t total = 0;
    for (int i = 0; i < tp_count; ++i) {
      total += tps[(size_t)i]->allocated_bytes();
    }
    return total;
  }

  void set_profile_enabled(bool enabled) {
    for (int i = 0; i < tp_count; ++i) {
      tps[(size_t)i]->set_profile_enabled(enabled);
    }
  }

  void reset_profile() {
    for (int i = 0; i < tp_count; ++i) {
      tps[(size_t)i]->reset_profile();
    }
  }

  kt_lut_kv::LUTKVProfile get_profile() const {
    kt_lut_kv::LUTKVProfile total;
    for (int i = 0; i < tp_count; ++i) {
      auto p = tps[(size_t)i]->get_profile();
      total.pages_total += p.pages_total;
      total.pages_skipped += p.pages_skipped;
      total.groups_total += p.groups_total;
      total.groups_skipped += p.groups_skipped;
    }
    return total;
  }

  size_t active_kv_bytes(int kv_len) const {
    if (kv_len <= 0) return 0;
    // Steady-state quantized bytes per token per KV head:
    //   k_bits == 1 (NF1-IP): 24 B/tok K (1.500 bpw) + 68 B/tok MXFP4-V (4.250 bpw) =  92 B/tok (2.875 bpw)
    //   k_bits == 2 (NF2-IP): 40 B/tok K (2.500 bpw) + 68 B/tok MXFP4-V (4.250 bpw) = 108 B/tok (3.375 bpw)
    const size_t bytes_per_tok = (config.k_bits == LUT_KV_K_BITS_NF1) ? 92u : 108u;
    return (size_t)config.kv_head_num * (size_t)kv_len * bytes_per_tok;
  }

  double kv_bpw(int kv_len) const {
    if (kv_len <= 0) return 0.0;
    const double total_elems = 2.0 * (double)config.kv_head_num * (double)kv_len * (double)LUT_KV_D_HEAD;
    return (double)active_kv_bytes(kv_len) * 8.0 / total_elems;
  }

  void set_calib(int layer_idx, int kv_head_idx, const float* mu_k, const float* sigma_k = nullptr) {
    validate_layer(layer_idx);
    if (kv_head_idx < 0 || kv_head_idx >= config.kv_head_num) {
      throw std::out_of_range("TP_LUT_KV::set_calib: kv_head_idx out of range");
    }
    for (int i = 0; i < tp_count; ++i) {
      if (tps[(size_t)i]->owns_kv_head(kv_head_idx)) {
        tps[(size_t)i]->set_calib(layer_idx, kv_head_idx, mu_k, sigma_k);
        return;
      }
    }
  }

  void set_calib_binding(int layer_idx, int kv_head_idx, intptr_t mu_k_ptr, intptr_t sigma_k_ptr = 0) {
    set_calib(layer_idx, kv_head_idx, reinterpret_cast<const float*>(mu_k_ptr),
              reinterpret_cast<const float*>(sigma_k_ptr));
  }

  void clear_calib_layer(int layer_idx) {
    validate_layer(layer_idx);
    for (int i = 0; i < tp_count; ++i) {
      tps[(size_t)i]->clear_calib_layer(layer_idx);
    }
  }

  void calibrate_layer(int layer_idx, const void* k_calib, int n_tokens, LUTKVDtype dtype,
                       int calib_skip_tokens = LUT_KV_DEFAULT_CALIB_SKIP, bool calibrate_k_frac = true) {
    validate_layer(layer_idx);
    if (k_calib == nullptr || n_tokens <= 0) {
      throw std::invalid_argument("TP_LUT_KV::calibrate_layer: k_calib must be non-null and n_tokens > 0");
    }
    if (calib_skip_tokens < 0) {
      throw std::invalid_argument("TP_LUT_KV::calibrate_layer: calib_skip_tokens must be >= 0");
    }
    dispatch_tp_shards([this, layer_idx, k_calib, n_tokens, dtype, calib_skip_tokens, calibrate_k_frac](int tp_idx) {
      tps[(size_t)tp_idx]->calibrate_layer(layer_idx, k_calib, n_tokens, dtype, calib_skip_tokens, calibrate_k_frac);
    });
  }

  void calibrate_layer_binding(int layer_idx, intptr_t k_calib_ptr, int n_tokens, LUTKVDtype dtype = LUTKVDtype::FP32,
                               int calib_skip_tokens = LUT_KV_DEFAULT_CALIB_SKIP, bool calibrate_k_frac = true) {
    calibrate_layer(layer_idx, reinterpret_cast<const void*>(k_calib_ptr), n_tokens, dtype, calib_skip_tokens,
                    calibrate_k_frac);
  }

  void reset_layer(int layer_idx) {
    validate_layer(layer_idx);
    for (int i = 0; i < tp_count; ++i) {
      tps[(size_t)i]->reset_layer(layer_idx);
    }
  }

  void reset_all() {
    for (int i = 0; i < tp_count; ++i) {
      tps[(size_t)i]->reset_all();
    }
  }

  int get_layer_kv_len(int layer_idx) const {
    validate_layer(layer_idx);
    return tps[0]->get_layer_kv_len(layer_idx);
  }

  void crop_layer(int layer_idx, int new_kv_len) {
    validate_layer(layer_idx);
    for (int i = 0; i < tp_count; ++i) {
      tps[(size_t)i]->crop_layer(layer_idx, new_kv_len);
    }
  }

  void append_kv(int layer_idx, const void* k_in, const void* v_in, int q_len, const int32_t* page_table,
                 int kv_len_before, LUTKVDtype dtype) {
    validate_layer(layer_idx);
    if (q_len <= 0) return;
    if (k_in == nullptr || v_in == nullptr) {
      throw std::invalid_argument("TP_LUT_KV::append_kv: k_in and v_in must be non-null");
    }
    if (kv_len_before < 0) {
      throw std::invalid_argument("TP_LUT_KV::append_kv: kv_len_before must be >= 0");
    }
    dispatch_tp_shards(
        [this, layer_idx, k_in, v_in, q_len, page_table, kv_len_before, dtype](int tp_idx) {
          tps[(size_t)tp_idx]->append_kv(layer_idx, k_in, v_in, q_len, page_table, kv_len_before, dtype);
        });
  }

  void append_kv_binding(int layer_idx, intptr_t k_ptr, intptr_t v_ptr, int q_len, intptr_t page_table_ptr,
                         int kv_len_before, LUTKVDtype dtype) {
    append_kv(layer_idx, reinterpret_cast<const void*>(k_ptr), reinterpret_cast<const void*>(v_ptr), q_len,
              reinterpret_cast<const int32_t*>(page_table_ptr), kv_len_before, dtype);
  }

  void forward(int layer_idx, const void* q_in, void* out, float* attn_lse, int q_len, const int32_t* page_table,
               int kv_len, float scale, float blasst_a, LUTKVDtype dtype) {
    validate_layer(layer_idx);
    if (q_len <= 0 || kv_len <= 0) return;
    if (q_in == nullptr || out == nullptr) {
      throw std::invalid_argument("TP_LUT_KV::forward: q_in and out must be non-null");
    }
    dispatch_tp_shards(
        [this, layer_idx, q_in, out, attn_lse, q_len, page_table, kv_len, scale, blasst_a, dtype](int tp_idx) {
          tps[(size_t)tp_idx]->forward(layer_idx, q_in, out, attn_lse, q_len, page_table, kv_len, scale, blasst_a,
                                       dtype);
        });
  }

  void forward_binding(int layer_idx, intptr_t q_ptr, intptr_t out_ptr, intptr_t attn_lse_ptr, int q_len,
                       intptr_t page_table_ptr, int kv_len, float scale, float blasst_a, LUTKVDtype dtype) {
    forward(layer_idx, reinterpret_cast<const void*>(q_ptr), reinterpret_cast<void*>(out_ptr),
            reinterpret_cast<float*>(attn_lse_ptr), q_len, reinterpret_cast<const int32_t*>(page_table_ptr), kv_len,
            scale, blasst_a, dtype);
  }

  void append_and_forward(int layer_idx, const void* q_in, const void* k_in, const void* v_in, void* out,
                          float* attn_lse, int q_len, const int32_t* page_table, int kv_len_before, float scale,
                          float blasst_a, LUTKVDtype dtype) {
    validate_layer(layer_idx);
    if (q_len <= 0) return;
    if (q_in == nullptr || k_in == nullptr || v_in == nullptr || out == nullptr) {
      throw std::invalid_argument("TP_LUT_KV::append_and_forward: q_in, k_in, v_in, and out must be non-null");
    }
    if (kv_len_before < 0) {
      throw std::invalid_argument("TP_LUT_KV::append_and_forward: kv_len_before must be >= 0");
    }
    dispatch_tp_shards(
        [this, layer_idx, q_in, k_in, v_in, out, attn_lse, q_len, page_table, kv_len_before, scale, blasst_a,
         dtype](int tp_idx) {
          tps[(size_t)tp_idx]->append_and_forward(layer_idx, q_in, k_in, v_in, out, attn_lse, q_len, page_table,
                                                  kv_len_before, scale, blasst_a, dtype);
        });
  }

  void append_and_forward_binding(int layer_idx, intptr_t q_ptr, intptr_t k_ptr, intptr_t v_ptr, intptr_t out_ptr,
                                  intptr_t attn_lse_ptr, int q_len, intptr_t page_table_ptr, int kv_len_before,
                                  float scale, float blasst_a, LUTKVDtype dtype) {
    append_and_forward(layer_idx, reinterpret_cast<const void*>(q_ptr), reinterpret_cast<const void*>(k_ptr),
                       reinterpret_cast<const void*>(v_ptr), reinterpret_cast<void*>(out_ptr),
                       reinterpret_cast<float*>(attn_lse_ptr), q_len, reinterpret_cast<const int32_t*>(page_table_ptr),
                       kv_len_before, scale, blasst_a, dtype);
  }

 private:
  bool can_run_single_shard_inline() const {
    if (tp_count != 1) return false;
    if (single_numa_host_) return true;
    int cpu = sched_getcpu();
    return cpu >= 0 && numa_node_of_cpu(cpu) == subpool0_numa_;
  }

  template <typename Fn>
  void dispatch_tp_shards(Fn&& fn) {
    if (can_run_single_shard_inline()) {
      fn(0);
    } else {
      config.pool->dispense_backend()->do_numa_job(std::forward<Fn>(fn));
    }
  }

  void validate_layer(int layer_idx) const {
    if (layer_idx < 0 || layer_idx >= config.layer_num) {
      throw std::out_of_range("TP_LUT_KV: layer_idx out of range (" + std::to_string(layer_idx) + ")");
    }
  }

  LUTKVConfig config;
  int tp_count = 1;
  int subpool0_numa_ = 0;
  bool single_numa_host_ = false;
  std::vector<std::unique_ptr<LUT_KV_TP>> tps;
};

#endif  // CPUINFER_OPERATOR_LUT_KV_MANAGER_HPP
