#ifndef CPUINFER_OPERATOR_LUT_KV_MANAGER_HPP
#define CPUINFER_OPERATOR_LUT_KV_MANAGER_HPP

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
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
    if (config.page_size != kt_lut_kv::kPageTokens) {
      throw std::invalid_argument("TP_LUT_KV: page_size must be 128");
    }
    if (config.max_pages > std::numeric_limits<int32_t>::max() / kt_lut_kv::kSubpagesPerPage) {
      throw std::out_of_range("TP_LUT_KV: physical subpage index exceeds int32");
    }
    if (config.q_head_num % config.kv_head_num != 0) {
      throw std::invalid_argument("TP_LUT_KV: q_head_num must be divisible by kv_head_num");
    }
    if (config.sink_tokens < 0 || config.sink_tokens > LUT_KV_MAX_SINK) {
      throw std::invalid_argument("TP_LUT_KV: sink_tokens must be in [0, 16]");
    }

    tp_count = config.pool->config.subpool_count;
    if (tp_count <= 0) {
      throw std::invalid_argument("TP_LUT_KV: WorkerPool subpool_count must be positive");
    }

    tps.resize((size_t)tp_count);
    // Construct each shard inside its NUMA worker thread so page pools are 100% NUMA first-touch local.
    config.pool->dispense_backend()->do_numa_job(
        [this](int tp_idx) { tps[(size_t)tp_idx] = std::make_unique<LUT_KV_TP>(config, tp_idx, tp_count); });
  }

  ~TP_LUT_KV() = default;

  TP_LUT_KV(const TP_LUT_KV&) = delete;
  TP_LUT_KV& operator=(const TP_LUT_KV&) = delete;

  const LUTKVConfig& get_config() const { return config; }
  int get_tp_count() const { return tp_count; }
  bool has_avx512() const { return lut_kv_has_avx512() != 0; }
  bool has_neon_dotprod() const { return lut_kv_has_neon_dotprod() != 0; }

  size_t allocated_bytes() const {
    size_t total = 0;
    for (int i = 0; i < tp_count; ++i) {
      total += tps[(size_t)i]->allocated_bytes();
    }
    return total;
  }

  size_t active_kv_bytes(int kv_len) const {
    if (kv_len <= 0) return 0;
    const size_t n_full = (size_t)(kv_len / LUT_KV_PAGE_TOKENS);
    const size_t tail = (size_t)(kv_len % LUT_KV_PAGE_TOKENS);
    const size_t per_head_full = n_full * (sizeof(lut_k_page64_t) + sizeof(lut_v_page64_t));
    const size_t per_head_sink =
        (n_full > 0 && config.sink_tokens > 0) ? ((size_t)config.sink_tokens * LUT_KV_D_HEAD * sizeof(uint16_t)) : 0u;
    const size_t per_head_tail = tail * 2u * LUT_KV_D_HEAD * sizeof(uint16_t);
    return (size_t)config.kv_head_num * (per_head_full + per_head_sink + per_head_tail);
  }

  double kv_bpw(int kv_len) const {
    if (kv_len <= 0) return 0.0;
    const double total_elems = 2.0 * (double)config.kv_head_num * (double)kv_len * (double)LUT_KV_D_HEAD;
    return (double)active_kv_bytes(kv_len) * 8.0 / total_elems;
  }

  void set_calib(int layer_idx, int kv_head_idx, const float* mu_k, const uint8_t* perm) {
    validate_layer(layer_idx);
    if (kv_head_idx < 0 || kv_head_idx >= config.kv_head_num) {
      throw std::out_of_range("TP_LUT_KV::set_calib: kv_head_idx out of range");
    }
    for (int i = 0; i < tp_count; ++i) {
      if (tps[(size_t)i]->owns_kv_head(kv_head_idx)) {
        tps[(size_t)i]->set_calib(layer_idx, kv_head_idx, mu_k, perm);
        return;
      }
    }
  }

  void set_calib_binding(int layer_idx, int kv_head_idx, intptr_t mu_k_ptr, intptr_t perm_ptr) {
    set_calib(layer_idx, kv_head_idx, reinterpret_cast<const float*>(mu_k_ptr),
              reinterpret_cast<const uint8_t*>(perm_ptr));
  }

  void calibrate_layer(int layer_idx, const void* k_calib, int n_tokens, LUTKVDtype dtype) {
    validate_layer(layer_idx);
    if (k_calib == nullptr || n_tokens <= 0) {
      throw std::invalid_argument("TP_LUT_KV::calibrate_layer: k_calib must be non-null and n_tokens > 0");
    }
    config.pool->dispense_backend()->do_numa_job(
        [this, layer_idx, k_calib, n_tokens, dtype](int tp_idx) {
          tps[(size_t)tp_idx]->calibrate_layer(layer_idx, k_calib, n_tokens, dtype);
        });
  }

  void calibrate_layer_binding(int layer_idx, intptr_t k_calib_ptr, int n_tokens, LUTKVDtype dtype) {
    calibrate_layer(layer_idx, reinterpret_cast<const void*>(k_calib_ptr), n_tokens, dtype);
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
    const int length = checked_append_length(layer_idx, kv_len_before, q_len);
    page_table = checked_page_table(page_table, kv_len_before, length);
    config.pool->dispense_backend()->do_numa_job(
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
    const int cached = get_layer_kv_len(layer_idx);
    if (kv_len > cached ||
        (kv_len % LUT_KV_PAGE_TOKENS && kv_len / LUT_KV_PAGE_TOKENS != cached / LUT_KV_PAGE_TOKENS)) {
      throw std::invalid_argument("TP_LUT_KV::forward: requested prefix exceeds or has no matching raw tail in cache");
    }
    page_table = checked_page_table(page_table, 0, kv_len);
    config.pool->dispense_backend()->do_numa_job(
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
    const int length = checked_append_length(layer_idx, kv_len_before, q_len);
    page_table = checked_page_table(page_table, 0, length);
    config.pool->dispense_backend()->do_numa_job(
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
  int checked_append_length(int layer_idx, int before, int count) const {
    if (before < 0 || (before != 0 && before != get_layer_kv_len(layer_idx))) {
      throw std::invalid_argument("TP_LUT_KV: append must start at the current cache length or restart at zero");
    }
    const int64_t length = (int64_t)before + count;
    if (length > std::numeric_limits<int>::max() || length > (int64_t)config.max_pages * config.page_size) {
      throw std::out_of_range("TP_LUT_KV: requested length exceeds cache capacity");
    }
    return (int)length;
  }

  // Validate caller-owned entries before dispatch, including a partially
  // filled logical page. This way an invalid later page cannot leave an
  // earlier subpage sealed. Null means identity to every kernel.
  const int32_t* checked_page_table(const int32_t* table, int begin, int end) const {
    if (table == nullptr) return nullptr;
    bool identity = true;
    const int last = (end - 1) / config.page_size;
    for (int p = begin / config.page_size; p <= last; ++p) {
      const int phys = table[p];
      if (phys < 0 || phys >= config.max_pages) {
        throw std::out_of_range("TP_LUT_KV: physical 128-token page index out of bounds");
      }
      identity &= phys == p;
    }
    return identity ? nullptr : table;
  }

  void validate_layer(int layer_idx) const {
    if (layer_idx < 0 || layer_idx >= config.layer_num) {
      throw std::out_of_range("TP_LUT_KV: layer_idx out of range (" + std::to_string(layer_idx) + ")");
    }
  }

  LUTKVConfig config;
  int tp_count = 1;
  std::vector<std::unique_ptr<LUT_KV_TP>> tps;
};

#endif  // CPUINFER_OPERATOR_LUT_KV_MANAGER_HPP
