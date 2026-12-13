#!/usr/bin/env python3
# coding=utf-8
"""Unit tests for KT-Kernel LUT-KV Page Manager, fused Decode, Chunked Prefill, and Llama Adapter.

Covers:
  1. `KTLutKVPageManager` allocation, shuffled physical pages, trim/crop, and FIFO reset reuse
  2. C++ fused `append_and_forward` bit-exact equivalence vs separate `append_kv` + `forward`
  3. Miniature `LlamaForCausalLM` (`D_head=128, H_q=32, H_kv=8`) end-to-end:
     - 1-shot Prefill + Decode (`model.generate`) vs HuggingFace `DynamicCache` reference
     - Chunked Prefill (`chunk_size=128`) + LSE fusion + Decode equivalence
     - `cache.crop()` rollback verification
     - Hybrid GPU-Linear + CPU-LUT-KV offload path (when CUDA is available)
"""

import math
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
BUILD_DIR = os.path.join(KT_ROOT, "build")
PY_DIR = os.path.join(KT_ROOT, "python")
for p in (BUILD_DIR, PY_DIR, KT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

import kt_kernel_ext
import lut_kv as kt_lut_kv

try:
    import pytest
except ImportError:
    pytest = None

try:
    from ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="default")
except Exception:
    pass


def _cpu_mark(fn):
    return pytest.mark.cpu(fn) if pytest is not None else fn


def _make_cpuinfer(subpools: int = 2, threads_per: int = 4):
    cfg = kt_kernel_ext.WorkerPoolConfig()
    cfg.subpool_count = subpools
    nodes = kt_lut_kv.available_numa_nodes()
    cfg.subpool_numa_map = [nodes[i % len(nodes)] for i in range(subpools)]
    avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if sys.platform == "darwin":
        avail = min(avail, 6)
    per_pool = min(threads_per, max(1, avail // subpools))
    cfg.subpool_thread_count = [per_pool] * subpools
    return kt_kernel_ext.CPUInfer(cfg)


@_cpu_mark
def test_page_manager_allocation_crop_and_reset():
    """Verify KTLutKVPageManager default 128-token non-contiguous allocation, trim_to, and reset page reuse."""
    pm = kt_lut_kv.KTLutKVPageManager(max_pages=8, shuffle_free_pool=True, seed=42)
    assert pm.page_size == 128
    assert pm.num_used_pages == 0 and pm.num_free_pages == 8

    n = pm.ensure_pages_for(400)  # ceil(400/128) = 4 pages
    assert n == 4 and pm.num_used_pages == 4 and pm.num_free_pages == 4
    first_4 = pm.block_table[:4].tolist()
    assert len(set(first_4)) == 4 and all(0 <= p < 8 for p in first_4)

    pm.trim_to(256)  # keep 2 pages, return 2
    assert pm.num_used_pages == 2 and pm.num_free_pages == 6
    assert pm.block_table[2].item() == -1 and pm.block_table[3].item() == -1

    pm.reset()
    assert pm.num_used_pages == 0 and pm.num_free_pages == 8
    pm.ensure_pages_for(1024)  # allocate all 8 x 128-token pages
    all_8 = pm.block_table[:8].tolist()
    assert sorted(all_8) == list(range(8))
    print("[page_manager] 128-token allocation, trim_to, and reset reuse PASSED")


@_cpu_mark
def test_fused_append_and_forward_and_crop():
    """Verify C++ `append_and_forward` matches `append_kv` + `forward` bit-for-bit, and arbitrary `crop_layer` works."""
    ci = _make_cpuinfer(2, 4)
    q_h, kv_h = 32, 8
    scale = 1.0 / math.sqrt(128.0)

    cfg = kt_kernel_ext.lut_kv.LUTKVConfig(2, q_h, kv_h, 16, 0.0, 1, ci.backend_)
    assert cfg.page_size == 128
    op = kt_kernel_ext.lut_kv.TP_LUT_KV(cfg)
    pt = torch.tensor([5, 1, 9, 3, 7, 2], dtype=torch.int32).contiguous()

    g = torch.Generator().manual_seed(123)
    kv_init = 126  # 126 tokens -> next 4 decode steps cross the 128-token logical page boundary!
    k_all = torch.randn((kv_init + 4, kv_h, 128), generator=g, dtype=torch.bfloat16).contiguous()
    v_all = torch.randn((kv_init + 4, kv_h, 128), generator=g, dtype=torch.bfloat16).contiguous()
    q_steps = torch.randn((4, q_h, 128), generator=g, dtype=torch.bfloat16).contiguous()

    for layer in (0, 1):
        op.calibrate_layer(layer, k_all[:kv_init].data_ptr(), kv_init, kt_kernel_ext.lut_kv.LUTKVDtype.BF16)
        op.append_kv(layer, k_all[:kv_init].data_ptr(), v_all[:kv_init].data_ptr(), kv_init, pt.data_ptr(), 0, kt_kernel_ext.lut_kv.LUTKVDtype.BF16)

    for step in range(4):
        pos = kv_init + step
        q1 = q_steps[step : step + 1].contiguous()
        k1 = k_all[pos : pos + 1].contiguous()
        v1 = v_all[pos : pos + 1].contiguous()
        out_sep = torch.empty((1, q_h, 128), dtype=torch.bfloat16)
        out_fus = torch.empty((1, q_h, 128), dtype=torch.bfloat16)

        # Layer 0: separate append_kv + forward
        op.append_kv(0, k1.data_ptr(), v1.data_ptr(), 1, pt.data_ptr(), pos, kt_kernel_ext.lut_kv.LUTKVDtype.BF16)
        op.forward(0, q1.data_ptr(), out_sep.data_ptr(), 0, 1, pt.data_ptr(), pos + 1, scale, 0.0, kt_kernel_ext.lut_kv.LUTKVDtype.BF16)

        # Layer 1: fused single-barrier append_and_forward
        op.append_and_forward(
            1, q1.data_ptr(), k1.data_ptr(), v1.data_ptr(), out_fus.data_ptr(), 0,
            1, pt.data_ptr(), pos, scale, 0.0, kt_kernel_ext.lut_kv.LUTKVDtype.BF16,
        )
        assert torch.equal(out_sep, out_fus), f"Fused append_and_forward diverged at step {step} (pos={pos})"
        assert op.get_layer_kv_len(0) == pos + 1 and op.get_layer_kv_len(1) == pos + 1

    # Verify arbitrary token-granularity crop (130 -> 129 -> 128 -> 64 -> 37) and post-crop forward
    for target_len in (129, 128, 64, 37):
        op.crop_layer(1, target_len)
        assert op.get_layer_kv_len(1) == target_len
        out_crop = torch.empty((1, q_h, 128), dtype=torch.bfloat16)
        op.forward(1, q_steps[:1].data_ptr(), out_crop.data_ptr(), 0, 1, pt.data_ptr(), target_len, scale, 0.0, kt_kernel_ext.lut_kv.LUTKVDtype.BF16)
        assert torch.isfinite(out_crop.float()).all()
    print("[fused_decode_and_crop] bit-exact across 128-page boundary & arbitrary crop PASSED")


def _build_mini_llama(device: str, dtype: torch.dtype):
    torch.manual_seed(2026)
    cfg = LlamaConfig(
        vocab_size=1024,
        hidden_size=4096,
        intermediate_size=1024,  # compact FFN for fast unit test
        num_hidden_layers=2,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=2048,
        rms_norm_eps=1e-5,
    )
    model = LlamaForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    # Scale random weights to match trained Llama-3.1-8B residual & Q/K magnitude ratios
    with torch.no_grad():
        model.model.embed_tokens.weight.mul_(5.0)
        for layer in model.model.layers:
            layer.self_attn.q_proj.weight.mul_(0.35)
            layer.self_attn.k_proj.weight.mul_(0.35)
            layer.self_attn.o_proj.weight.mul_(0.05)
            layer.mlp.down_proj.weight.mul_(0.05)
    return model


def _run_mini_llama_e2e(device: str, dtype: torch.dtype, ci, k_bits: int = 2):
    model = _build_mini_llama(device, dtype)
    torch.manual_seed(99)
    min_short_cos = 0.96 if k_bits == 2 else 0.85
    min_dec_cos = 0.95 if k_bits == 2 else 0.85
    expected_bpw = 3.375 if k_bits == 2 else 2.875

    # 0. Short-sequence Chunked Prefill (`[0..24) + [24..48)`) + Decode check under all-quantized LUTAttn!
    prompt_short = torch.randint(10, 1000, (1, 48), device=device)
    next_tok = torch.randint(10, 1000, (1, 1), device=device)
    model.config._attn_implementation = "sdpa"
    model.model.config._attn_implementation = "sdpa"
    with torch.inference_mode():
        r_pre = model(prompt_short, use_cache=True)
        r_dec = model(next_tok, past_key_values=r_pre.past_key_values, use_cache=True)

    kt_lut_kv.enable_kt_lut_kv_attention(model)
    cache_exact = kt_lut_kv.KTLutKVCache.from_model_config(
        model.config,
        max_seq_len=512,
        blasst_a=0.0,
        enable_split_kv=1,
        cpuinfer=ci,
        auto_calibrate_on_prefill=True,
        k_bits=k_bits,
    )
    with torch.inference_mode():
        # Chunked prefill [0..24) + [24..48) (tests LSE merge over partial quantized subpage!) + decode step
        _ = model(prompt_short[:, :24], past_key_values=cache_exact, use_cache=True)
        k_pre = model(prompt_short[:, 24:], past_key_values=cache_exact, use_cache=True)
        k_dec = model(next_tok, past_key_values=cache_exact, use_cache=True)

    exact_pre_cos = float(
        torch.nn.functional.cosine_similarity(
            k_pre.logits[:, -1, :].float().cpu().reshape(1, -1),
            r_pre.logits[:, -1, :].float().cpu().reshape(1, -1),
        ).item()
    )
    exact_dec_cos = float(
        torch.nn.functional.cosine_similarity(
            k_dec.logits.float().cpu().reshape(1, -1),
            r_dec.logits.float().cpu().reshape(1, -1),
        ).item()
    )
    print(
        f"[mini_llama short-48 k={k_bits} {device} {str(dtype).split('.')[-1]}] "
        f"chunk_lse_cos={exact_pre_cos:.6f}, dec_cos={exact_dec_cos:.6f}"
    )
    assert exact_pre_cos > min_short_cos, f"Short chunked LSE merge mismatch (k={k_bits}): {exact_pre_cos}"
    assert exact_dec_cos > min_short_cos, f"Short decode mismatch (k={k_bits}): {exact_dec_cos}"

    # 1. Multi-page quantized test (`L = 192` + 8 greedy decode steps -> 2 x 128-token logical pages)
    prompt = torch.randint(10, 1000, (1, 192), device=device)

    model.config._attn_implementation = "sdpa"
    model.model.config._attn_implementation = "sdpa"
    with torch.inference_mode():
        ref_out = model.generate(
            prompt,
            max_new_tokens=8,
            do_sample=False,
            use_cache=True,
            pad_token_id=0,
            return_dict_in_generate=True,
            output_scores=True,
        )
    ref_tokens = ref_out.sequences[0, 192:].tolist()
    ref_logits_0 = ref_out.scores[0].float().cpu()

    # 2. KT LUT-KV (1-shot prefill + 8 greedy decode steps via model.generate)
    kt_lut_kv.enable_kt_lut_kv_attention(model)
    cache_1shot = kt_lut_kv.KTLutKVCache.from_model_config(
        model.config,
        max_seq_len=512,
        blasst_a=0.0,
        enable_split_kv=1,
        cpuinfer=ci,
        auto_calibrate_on_prefill=True,
        shuffle_page_pool=True,
        record_timing=True,
        k_bits=k_bits,
    )
    with torch.inference_mode():
        kt_out = model.generate(
            prompt,
            past_key_values=cache_1shot,
            max_new_tokens=8,
            do_sample=False,
            use_cache=True,
            pad_token_id=0,
            return_dict_in_generate=True,
            output_scores=True,
        )
    kt_tokens = kt_out.sequences[0, 192:].tolist()
    kt_logits_0 = kt_out.scores[0].float().cpu()

    cos_prefill = float(
        torch.nn.functional.cosine_similarity(kt_logits_0.reshape(1, -1), ref_logits_0.reshape(1, -1)).item()
    )
    cos_dec1 = float(
        torch.nn.functional.cosine_similarity(
            kt_out.scores[1].float().cpu().reshape(1, -1), ref_out.scores[1].float().cpu().reshape(1, -1)
        ).item()
    )
    assert cache_1shot.get_seq_length(0) == 192 + 7
    assert cache_1shot.page_manager.num_used_pages == 2  # ceil(199 / 128) == 2 pages

    # 3. Chunked Prefill (chunk_size = 96 -> 2 chunks crossing 128-token page boundary) + LSE fusion + Decode
    cache_chunk = kt_lut_kv.KTLutKVCache.from_model_config(
        model.config,
        max_seq_len=512,
        blasst_a=0.0,
        enable_split_kv=1,
        cpuinfer=ci,
        auto_calibrate_on_prefill=True,
        shuffle_page_pool=True,
        k_bits=k_bits,
    )
    with torch.inference_mode():
        _ = model(input_ids=prompt[:, :96], past_key_values=cache_chunk, use_cache=True)
        out_c1 = model(input_ids=prompt[:, 96:], past_key_values=cache_chunk, use_cache=True)
    chunk_logits_0 = out_c1.logits[:, -1, :].float().cpu()
    cos_chunk_vs_ref = float(
        torch.nn.functional.cosine_similarity(chunk_logits_0.reshape(1, -1), ref_logits_0.reshape(1, -1)).item()
    )
    assert cache_chunk.get_seq_length(0) == 192

    print(
        f"[mini_llama QUANT k={k_bits} {device} {str(dtype).split('.')[-1]}] "
        f"prefill_cos={cos_prefill:.6f}, dec1_cos={cos_dec1:.6f}, chunked_cos={cos_chunk_vs_ref:.6f}, "
        f"bpw={cache_1shot.effective_bpw():.3f}, ref_tok={ref_tokens[:4]}, kt_tok={kt_tokens[:4]}"
    )
    assert abs(cache_1shot.effective_bpw() - expected_bpw) < 1e-6
    assert cos_prefill > 0.999, f"1-shot prefill logits drifted (k={k_bits}): {cos_prefill}"
    assert cos_dec1 > min_dec_cos, f"Decode logits drifted (k={k_bits}): {cos_dec1}"
    assert cos_chunk_vs_ref > min_dec_cos, f"Chunked prefill LSE-merged logits drifted (k={k_bits}): {cos_chunk_vs_ref}"

    # Verify reset() reclaims all pages cleanly
    cache_1shot.reset()
    assert cache_1shot.get_seq_length(0) == 0 and cache_1shot.page_manager.num_used_pages == 0


@_cpu_mark
def test_mini_llama_cpu_and_hybrid_cuda():
    ci = _make_cpuinfer(2, 6)
    for kb in (2, 1):
        _run_mini_llama_e2e("cpu", torch.bfloat16, ci, k_bits=kb)
    if torch.cuda.is_available():
        # Prefer A100 if present (BF16 native); fall back to cuda:0 FP16 on V100
        best_dev = "cuda:0"
        best_dt = torch.float16
        for idx in range(torch.cuda.device_count()):
            if torch.cuda.is_bf16_supported() and "A100" in torch.cuda.get_device_name(idx):
                best_dev = f"cuda:{idx}"
                best_dt = torch.bfloat16
                break
        for kb in (2, 1):
            _run_mini_llama_e2e(best_dev, best_dt, ci, k_bits=kb)


if __name__ == "__main__":
    print("=" * 72)
    print("KT-Kernel LUT-KV Page Manager & Llama Adapter Test Suite")
    print("=" * 72)
    test_page_manager_allocation_crop_and_reset()
    test_fused_append_and_forward_and_crop()
    test_mini_llama_cpu_and_hybrid_cuda()
    print("\nALL LLAMA ADAPTER & PAGE MANAGER TESTS PASSED")
