#!/usr/bin/env python3
# coding=utf-8
"""Accuracy and integration unit tests for KT-Kernel LUT-KV Attention (`kt_kernel_ext.lut_kv`).

Covers:
  1. Bulk prefill vs incremental (1-by-1 + mixed chunk) `append_kv` equivalence across 64/128-token boundaries
  2. Shuffled 128-token PagedAttention `page_table` + Page-0 Seeded Split-KV (ON vs OFF, Exact & BLASST)
  3. All I/O dtypes: FP32, FP16, BF16 (Decode `q_len=1` and Chunked Prefill `q_len=16` + online `q_calib`)
  4. Async `CPUInfer.submit(append_kv_task / forward_task) + sync()` equivalence
  5. All-quantized edge sequence lengths (`kv_len = 1..257`), `sink_tokens=0` enforcement, and `3.375 bpw` footprint
  6. External `lutattn_v1` calibration (`mu_k` + `q_cov`) & `benchmarks/kv_eval/kv_cache_hooks.py` compatibility
"""

import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
BUILD_DIR = os.path.join(KT_ROOT, "build")
sys.path.append(os.path.join(KT_ROOT, "python"))
if BUILD_DIR not in sys.path:
    sys.path.insert(0, BUILD_DIR)
if KT_ROOT not in sys.path:
    sys.path.insert(0, KT_ROOT)

import torch

try:
    import kt_kernel_ext
except ImportError:
    from kt_kernel import kt_kernel_ext

try:
    import pytest
except ImportError:
    pytest = None

try:
    from ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=60, suite="default")
except Exception:
    pass

from lut_kv import KTLutKVCache, available_numa_nodes, kt_lut_kv_attention_forward

lut_kv = kt_kernel_ext.lut_kv


def _cpu_mark(fn):
    return pytest.mark.cpu(fn) if pytest is not None else fn


def _avail_cpu_count() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def make_worker_pool_config(subpool_count: int, threads_per_pool: int):
    cfg = kt_kernel_ext.WorkerPoolConfig()
    nodes = available_numa_nodes()
    # Preserve multi-shard test coverage on a single NUMA node.
    cfg.subpool_count = subpool_count
    cfg.subpool_numa_map = [nodes[i % len(nodes)] for i in range(subpool_count)]
    cap = 6 // subpool_count if sys.platform == "darwin" else (_avail_cpu_count() // subpool_count)
    cfg.subpool_thread_count = [min(threads_per_pool, max(1, cap))] * subpool_count
    return cfg


def make_realistic_qkv(
    q_len: int,
    kv_len: int,
    q_head_num: int,
    kv_head_num: int,
    seed: int = 42,
    head_seed: int | None = None,
):
    """Generate realistic Llama-3.1 post-RoPE Q/K/V matching `tests/test_lut_kv_attention.c`."""
    gh = torch.Generator(device="cpu").manual_seed(seed if head_seed is None else head_seed)
    g = torch.Generator(device="cpu").manual_seed(seed)
    d_head = 128
    gqa = q_head_num // kv_head_num

    focus_dir = torch.randn((kv_head_num, d_head), generator=gh, dtype=torch.float32)
    dc_bias = torch.full((kv_head_num, d_head), 1.5, dtype=torch.float32)
    dc_bias[:, ::4] = -5.0
    dc_bias[:, [0, 7, 64]] = 14.0

    q = torch.randn((q_len, q_head_num, d_head), generator=g, dtype=torch.float32)
    for hq in range(q_head_num):
        hk = hq // gqa
        q[:, hq, :] += 0.45 * focus_dir[hk]

    # Background tokens + salient tokens (BOS sink, mid-sequence needle span, recent window)
    salient = torch.zeros(kv_len, dtype=torch.bool)
    salient[0] = True
    if kv_len > 180:
        salient[173:181] = True
    elif kv_len > 10:
        salient[kv_len // 2 : min(kv_len, kv_len // 2 + 4)] = True
    salient[max(0, kv_len - 16) :] = True

    dir_w = torch.where(salient, 0.75, -0.15).view(kv_len, 1, 1)
    k = torch.randn((kv_len, kv_head_num, d_head), generator=g, dtype=torch.float32) * 0.8 + dir_w * focus_dir.unsqueeze(0)
    # Realistic post-RoPE outlier channels on {0, 7, 64}: elevated variance (3x) + huge DC bias (removed by mu_k + signed FWHT)
    k[:, :, [0, 7, 64]] = 2.5 * torch.randn((kv_len, kv_head_num, 3), generator=g, dtype=torch.float32)
    # BOS-only spike on channel 12 (excluded from mu_k calibration via calib_skip_tokens=4; dispersed by signed FWHT)
    k[0, :, 12] += 32.0
    k = k + dc_bias.unsqueeze(0)

    v = torch.randn((kv_len, kv_head_num, d_head), generator=g, dtype=torch.float32)
    v[0] *= 0.15
    salient_non_bos = salient.clone()
    salient_non_bos[0] = False
    v[salient_non_bos] += 0.8 * focus_dir.unsqueeze(0)

    return q.contiguous(), k.contiguous(), v.contiguous()


def reference_attention_f32(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float):
    """Exact FP64-accumulated PyTorch reference returning (out [q_len, H_q, 128], lse [q_len, H_q])."""
    q_len, h_q, d = q.shape
    kv_len, h_kv, _ = k.shape
    gqa = h_q // h_kv
    k_rep = k.repeat_interleave(gqa, dim=1)  # [kv_len, H_q, 128]
    v_rep = v.repeat_interleave(gqa, dim=1)

    q_f64 = q.to(torch.float64).transpose(0, 1)  # [H_q, q_len, 128]
    k_f64 = k_rep.to(torch.float64).transpose(0, 1)  # [H_q, kv_len, 128]
    v_f64 = v_rep.to(torch.float64).transpose(0, 1)

    scores = torch.matmul(q_f64, k_f64.transpose(-1, -2)) * float(scale)  # [H_q, q_len, kv_len]
    lse = torch.logsumexp(scores, dim=-1)  # [H_q, q_len]
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_f64)  # [H_q, q_len, 128]
    return out.transpose(0, 1).to(torch.float32).contiguous(), lse.transpose(0, 1).to(torch.float32).contiguous()


def cosine_and_rel_l2(pred: torch.Tensor, ref: torch.Tensor):
    p = pred.to(torch.float64).reshape(-1)
    r = ref.to(torch.float64).reshape(-1)
    cos = float(torch.dot(p, r) / (torch.norm(p) * torch.norm(r) + 1e-12))
    rel_l2 = float(torch.norm(p - r) / (torch.norm(r) + 1e-12))
    return cos, rel_l2


@_cpu_mark
def test_bulk_vs_incremental_exact_equivalence():
    """Bulk prefill append_kv vs mixed 1-by-1 / chunked append_kv across 64-subpage & 128-page boundaries."""
    q_head_num, kv_head_num = 32, 8
    kv_len = 283  # 2 full 128-token pages + 27 tokens in page 2 subpage 0 (5 subpages total)
    scale = 1.0 / math.sqrt(128.0)

    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(2, 4))
    cfg = lut_kv.LUTKVConfig(
        layer_num=2,
        q_head_num=q_head_num,
        kv_head_num=kv_head_num,
        max_pages=16,
        sink_tokens=0,
        blasst_a=0.0,
        enable_split_kv=1,
        pool=cpuinfer.backend_,
    )
    op = lut_kv.TP_LUT_KV(cfg)
    assert op.tp_count() == 2

    q_cal, _, _ = make_realistic_qkv(
        q_len=32, kv_len=64, q_head_num=q_head_num, kv_head_num=kv_head_num, seed=1010, head_seed=101
    )
    q, k, v = make_realistic_qkv(
        q_len=1, kv_len=kv_len, q_head_num=q_head_num, kv_head_num=kv_head_num, seed=101, head_seed=101
    )
    page_table = torch.tensor([11, 3, 14, 7, 2], dtype=torch.int32).contiguous()

    # Calibrate both layers identically with full had_score (mu_k + q_cov)
    op.calibrate_layer(0, k.data_ptr(), kv_len, lut_kv.LUTKVDtype.FP32, q_cal.data_ptr(), 32, 4)
    op.calibrate_layer(1, k.data_ptr(), kv_len, lut_kv.LUTKVDtype.FP32, q_cal.data_ptr(), 32, 4)

    # Layer 0: single bulk append
    op.append_kv(0, k.data_ptr(), v.data_ptr(), kv_len, page_table.data_ptr(), 0, lut_kv.LUTKVDtype.FP32)

    # Layer 1: incremental append crossing subpage-0 (64) AND page-0 (128) one token at a time, then arbitrary chunks
    chunks = [1] * 135 + [13, 64, 20, 51]
    assert sum(chunks) == kv_len
    pos = 0
    for c in chunks:
        kc = k[pos : pos + c].contiguous()
        vc = v[pos : pos + c].contiguous()
        op.append_kv(1, kc.data_ptr(), vc.data_ptr(), c, page_table.data_ptr(), pos, lut_kv.LUTKVDtype.FP32)
        pos += c

    out0 = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    out1 = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    lse0 = torch.empty((1, q_head_num), dtype=torch.float32)
    lse1 = torch.empty((1, q_head_num), dtype=torch.float32)

    op.forward(0, q.data_ptr(), out0.data_ptr(), lse0.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, 0.0, lut_kv.LUTKVDtype.FP32)
    op.forward(1, q.data_ptr(), out1.data_ptr(), lse1.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, 0.0, lut_kv.LUTKVDtype.FP32)

    max_diff = float(torch.max(torch.abs(out0 - out1)))
    lse_diff = float(torch.max(torch.abs(lse0 - lse1)))
    ref_out, ref_lse = reference_attention_f32(q, k, v, scale)
    cos, rel_l2 = cosine_and_rel_l2(out0, ref_out)
    lse_ref_err = float(torch.max(torch.abs(lse0 - ref_lse)))
    print(
        f"[bulk_vs_incremental] max_diff={max_diff:.2e}, lse_diff={lse_diff:.2e}, "
        f"cos={cos:.6f}, rel_l2={rel_l2:.4f}, lse_ref_err={lse_ref_err:.3f}"
    )
    assert max_diff < 1e-5, f"Bulk vs incremental mismatch: {max_diff}"
    assert lse_diff < 1e-5, f"Bulk vs incremental LSE mismatch: {lse_diff}"
    assert cos > 0.97, f"Low cosine similarity vs FP64 ref: {cos}"


@_cpu_mark
def test_shuffled_page_table_and_split_kv():
    """Verify Page-0 Seeded Split-KV (Exact & BLASST) on dual-socket 2x12C with shuffled 128-token page table."""
    q_head_num, kv_head_num = 32, 8
    kv_len = 8349  # 65 full 128-token pages + 29 tail tokens (131 subpages >= 128 triggers Split-KV for Exact & BLASST)
    max_pages = 96
    scale = 1.0 / math.sqrt(128.0)

    # 2 NUMA nodes x 12 threads/socket -> local_hq = 16, local_threads = 12 -> Split-KV active
    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(2, 12))
    cfg_nosplit = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, max_pages, 0, 0.0, 0, cpuinfer.backend_)
    cfg_split = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, max_pages, 0, 0.0, 1, cpuinfer.backend_)
    op_nosplit = lut_kv.TP_LUT_KV(cfg_nosplit)
    op_split = lut_kv.TP_LUT_KV(cfg_split)

    q_cal, _, _ = make_realistic_qkv(
        q_len=32, kv_len=64, q_head_num=q_head_num, kv_head_num=kv_head_num, seed=2020, head_seed=202
    )
    q, k, v = make_realistic_qkv(
        q_len=1, kv_len=kv_len, q_head_num=q_head_num, kv_head_num=kv_head_num, seed=202, head_seed=202
    )
    g = torch.Generator(device="cpu").manual_seed(777)
    page_table = torch.randperm(max_pages, generator=g, dtype=torch.int32).contiguous()

    for op in (op_nosplit, op_split):
        op.calibrate_layer(0, k.data_ptr(), min(kv_len, 2048), lut_kv.LUTKVDtype.FP32, q_cal.data_ptr(), 32, 4)
        op.append_kv(0, k.data_ptr(), v.data_ptr(), kv_len, page_table.data_ptr(), 0, lut_kv.LUTKVDtype.FP32)

    ref_out, ref_lse = reference_attention_f32(q, k, v, scale)

    # 1. Exact mode (`blasst_a = 0.0`)
    out_ns = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    out_sp = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    lse_ns = torch.empty((1, q_head_num), dtype=torch.float32)
    lse_sp = torch.empty((1, q_head_num), dtype=torch.float32)
    op_nosplit.forward(0, q.data_ptr(), out_ns.data_ptr(), lse_ns.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, 0.0, lut_kv.LUTKVDtype.FP32)
    op_split.forward(0, q.data_ptr(), out_sp.data_ptr(), lse_sp.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, 0.0, lut_kv.LUTKVDtype.FP32)

    cos_sp_vs_ns, rel_sp_vs_ns = cosine_and_rel_l2(out_sp, out_ns)
    exact_lse_diff = float(torch.max(torch.abs(lse_ns - lse_sp)))
    cos_ex, rel_ex = cosine_and_rel_l2(out_sp, ref_out)
    cos_ns, _ = cosine_and_rel_l2(out_ns, ref_out)
    print(
        f"[split_kv exact] split_vs_nosplit cos={cos_sp_vs_ns:.6f} rel_l2={rel_sp_vs_ns:.5f} lse_diff={exact_lse_diff:.2e} | "
        f"vs_ref cos={cos_ex:.6f} (nosplit={cos_ns:.6f}) rel_l2={rel_ex:.4f}"
    )
    # Note: unseeded exact splits shift per-subpage MXFP4 E2M1 softmax weight grid slightly (~1e-2) while preserving fidelity.
    assert cos_sp_vs_ns > 0.997, f"Exact Split-KV drifted from nosplit: {cos_sp_vs_ns}"
    assert exact_lse_diff < 0.05, f"Exact Split-KV LSE mismatch: {exact_lse_diff}"
    assert cos_ex > 0.97, f"Exact cosine too low: {cos_ex}"

    # 2. BLASST mode (`blasst_a = 1.0`)
    out_ns_b = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    out_sp_b = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    op_nosplit.forward(0, q.data_ptr(), out_ns_b.data_ptr(), 0, 1, page_table.data_ptr(), kv_len, scale, 1.0, lut_kv.LUTKVDtype.FP32)
    op_split.forward(0, q.data_ptr(), out_sp_b.data_ptr(), 0, 1, page_table.data_ptr(), kv_len, scale, 1.0, lut_kv.LUTKVDtype.FP32)

    cos_b_vs_ns, rel_b_vs_ns = cosine_and_rel_l2(out_sp_b, out_ns_b)
    cos_b_ref, rel_b_ref = cosine_and_rel_l2(out_sp_b, ref_out)
    print(
        f"[split_kv blasst] split_vs_nosplit cos={cos_b_vs_ns:.6f} rel_l2={rel_b_vs_ns:.5f} | "
        f"vs_ref cos={cos_b_ref:.6f} rel_l2={rel_b_ref:.4f}"
    )
    assert cos_b_vs_ns > 0.997, f"BLASST Page-0 Seeded Split-KV drifted from nosplit: {cos_b_vs_ns}"
    assert cos_b_ref > 0.97, f"BLASST cosine vs ref too low: {cos_b_ref}"


@_cpu_mark
def test_all_io_dtypes_fp32_fp16_bf16():
    """Verify FP32, FP16, and BF16 I/O for both Decode (q_len=1) and Chunked Prefill (q_len=16)."""
    q_head_num, kv_head_num = 32, 8
    kv_len = 539  # 8 full pages + 27 tail
    scale = 1.0 / math.sqrt(128.0)
    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(2, 6))

    q_f32, k_f32, v_f32 = make_realistic_qkv(q_len=16, kv_len=kv_len, q_head_num=q_head_num, kv_head_num=kv_head_num, seed=303)
    ref_out_16, _ = reference_attention_f32(q_f32, k_f32, v_f32, scale)
    ref_out_1 = ref_out_16[:1]
    page_table = torch.arange(16, dtype=torch.int32).contiguous()

    dtype_specs = [
        ("FP32", torch.float32, lut_kv.LUTKVDtype.FP32),
        ("FP16", torch.float16, lut_kv.LUTKVDtype.FP16),
        ("BF16", torch.bfloat16, lut_kv.LUTKVDtype.BF16),
    ]

    for name, td, kt_dt in dtype_specs:
        cfg = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, 16, 0, 0.0, 1, cpuinfer.backend_)
        op = lut_kv.TP_LUT_KV(cfg)
        q_t = q_f32.to(td).contiguous()
        k_t = k_f32.to(td).contiguous()
        v_t = v_f32.to(td).contiguous()

        op.calibrate_layer(0, k_t.data_ptr(), kv_len, kt_dt, q_t.data_ptr(), 16, 4)
        op.append_kv(0, k_t.data_ptr(), v_t.data_ptr(), kv_len, page_table.data_ptr(), 0, kt_dt)

        # Decode q_len=1
        out1 = torch.empty((1, q_head_num, 128), dtype=td)
        lse1 = torch.empty((1, q_head_num), dtype=torch.float32)
        q1 = q_t[:1].contiguous()
        op.forward(0, q1.data_ptr(), out1.data_ptr(), lse1.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, 0.0, kt_dt)
        cos1, rel1 = cosine_and_rel_l2(out1.float(), ref_out_1)

        # Chunked Prefill q_len=16
        out16 = torch.empty((16, q_head_num, 128), dtype=td)
        lse16 = torch.empty((16, q_head_num), dtype=torch.float32)
        op.forward(0, q_t.data_ptr(), out16.data_ptr(), lse16.data_ptr(), 16, page_table.data_ptr(), kv_len, scale, 0.0, kt_dt)
        cos16, rel16 = cosine_and_rel_l2(out16.float(), ref_out_16)

        # Row 0 of q_len=16 must match Decode q_len=1 closely (including unshifted LSE)
        row0_diff = float(torch.max(torch.abs(out1.float() - out16[:1].float())))
        lse0_diff = float(torch.max(torch.abs(lse1 - lse16[:1])))
        print(
            f"[dtype {name}] decode cos={cos1:.6f} rel={rel1:.4f} | prefill16 cos={cos16:.6f} rel={rel16:.4f} | "
            f"row0_diff={row0_diff:.2e} lse0_diff={lse0_diff:.2e}"
        )
        assert cos1 > 0.97, f"{name} decode cosine too low: {cos1}"
        assert cos16 > 0.97, f"{name} prefill cosine too low: {cos16}"
        assert row0_diff < (1e-5 if name == "FP32" else 2e-2), f"{name} decode vs prefill row0 mismatch: {row0_diff}"
        assert lse0_diff < 1e-4, f"{name} decode vs prefill LSE row0 mismatch: {lse0_diff}"


@_cpu_mark
def test_async_cpuinfer_submit_and_sync():
    """Verify async `CPUInfer.submit(append_kv_task / forward_task) + sync()` matches direct calls."""
    q_head_num, kv_head_num = 32, 8
    kv_len = 1051
    scale = 1.0 / math.sqrt(128.0)

    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(2, 6))
    cfg = lut_kv.LUTKVConfig(2, q_head_num, kv_head_num, 32, 0, 1.0, 1, cpuinfer.backend_)
    op = lut_kv.TP_LUT_KV(cfg)

    q, k, v = make_realistic_qkv(q_len=32, kv_len=kv_len, q_head_num=q_head_num, kv_head_num=kv_head_num, seed=404)
    page_table = torch.arange(32, dtype=torch.int32).contiguous()

    op.calibrate_layer(0, k.data_ptr(), kv_len, lut_kv.LUTKVDtype.FP32, q.data_ptr(), 32, 4)
    op.calibrate_layer(1, k.data_ptr(), kv_len, lut_kv.LUTKVDtype.FP32, q.data_ptr(), 32, 4)

    # Layer 0: sync direct
    op.append_kv(0, k.data_ptr(), v.data_ptr(), kv_len, page_table.data_ptr(), 0, lut_kv.LUTKVDtype.FP32)
    out_sync_d = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    out_sync_p = torch.empty((32, q_head_num, 128), dtype=torch.float32)
    q1 = q[:1].contiguous()
    op.forward(0, q1.data_ptr(), out_sync_d.data_ptr(), 0, 1, page_table.data_ptr(), kv_len, scale, 1.0, lut_kv.LUTKVDtype.FP32)
    op.forward(0, q.data_ptr(), out_sync_p.data_ptr(), 0, 32, page_table.data_ptr(), kv_len, scale, 1.0, lut_kv.LUTKVDtype.FP32)

    # Layer 1: async submit + sync
    out_async_d = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    out_async_p = torch.empty((32, q_head_num, 128), dtype=torch.float32)
    cpuinfer.submit(op.append_kv_task(1, k.data_ptr(), v.data_ptr(), kv_len, page_table.data_ptr(), 0, lut_kv.LUTKVDtype.FP32))
    cpuinfer.submit(op.forward_task(1, q1.data_ptr(), out_async_d.data_ptr(), 0, 1, page_table.data_ptr(), kv_len, scale, 1.0, lut_kv.LUTKVDtype.FP32))
    cpuinfer.submit(op.forward_task(1, q.data_ptr(), out_async_p.data_ptr(), 0, 32, page_table.data_ptr(), kv_len, scale, 1.0, lut_kv.LUTKVDtype.FP32))
    cpuinfer.sync()

    diff_d = float(torch.max(torch.abs(out_sync_d - out_async_d)))
    diff_p = float(torch.max(torch.abs(out_sync_p - out_async_p)))
    print(f"[async submit] decode_diff={diff_d:.2e}, prefill32_diff={diff_p:.2e}")
    assert diff_d == 0.0, f"Async decode mismatch: {diff_d}"
    assert diff_p == 0.0, f"Async prefill mismatch: {diff_p}"


@_cpu_mark
def test_edge_lengths_and_memory_bpw():
    """Verify all-quantized edge kv_len around subpage (64) & page (128) boundaries + constant 3.375 bpw."""
    q_head_num, kv_head_num = 8, 2
    scale = 1.0 / math.sqrt(128.0)

    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(1, 4))

    # Non-zero sink_tokens must be rejected cleanly under the 100% all-quantized contract.
    try:
        _ = lut_kv.TP_LUT_KV(lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, 8, 4, 0.0, 1, cpuinfer.backend_))
        raise AssertionError("Expected non-zero sink_tokens to raise ValueError")
    except ValueError:
        pass

    cfg = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, 16, 0, 0.0, 1, cpuinfer.backend_)
    assert cfg.page_size == 128
    op = lut_kv.TP_LUT_KV(cfg)

    for kv_len in (1, 4, 17, 63, 64, 65, 127, 128, 129, 257):
        q_cal, k_cal, _ = make_realistic_qkv(
            q_len=32,
            kv_len=128,
            q_head_num=q_head_num,
            kv_head_num=kv_head_num,
            seed=1500 + kv_len,
            head_seed=500 + kv_len,
        )
        q, k, v = make_realistic_qkv(
            q_len=1,
            kv_len=kv_len,
            q_head_num=q_head_num,
            kv_head_num=kv_head_num,
            seed=500 + kv_len,
            head_seed=500 + kv_len,
        )
        op.reset_layer(0)
        op.calibrate_layer(0, k_cal.data_ptr(), 128, lut_kv.LUTKVDtype.FP32, q_cal.data_ptr(), 32, 4)
        op.append_kv(0, k.data_ptr(), v.data_ptr(), kv_len, 0, 0, lut_kv.LUTKVDtype.FP32)
        out = torch.empty((1, q_head_num, 128), dtype=torch.float32)
        lse = torch.empty((1, q_head_num), dtype=torch.float32)
        op.forward(0, q.data_ptr(), out.data_ptr(), lse.data_ptr(), 1, 0, kv_len, scale, 0.0, lut_kv.LUTKVDtype.FP32)
        ref_out, ref_lse = reference_attention_f32(q, k, v, scale)
        cos, rel_l2 = cosine_and_rel_l2(out, ref_out)
        bpw = op.kv_bpw(kv_len)
        lse_err = float(torch.max(torch.abs(lse - ref_lse)))
        print(f"[edge kv_len={kv_len:3d}] quantized cos={cos:.6f}, rel_l2={rel_l2:.4f}, lse_err={lse_err:.3f}, bpw={bpw:.4f}")
        assert abs(bpw - 3.375) < 1e-6, f"Expected constant 3.375 bpw at kv_len={kv_len}, got {bpw}"
        # At kv_len=4, token 0 has a +32.0 BOS outlier spike quantized at 2.5 bpw (sink_tokens=0).
        min_cos = 0.93 if kv_len <= 4 else 0.97
        assert cos > min_cos, f"All-quantized edge cosine too low at kv_len={kv_len}: {cos}"

    bpw_4k = op.kv_bpw(4096)
    print(
        f"[memory] avx512={op.has_avx512()}, neon_dotprod={lut_kv.has_neon_dotprod()}, "
        f"kv_bpw(4096)={bpw_4k:.4f} (expected 3.3750)"
    )
    assert abs(bpw_4k - 3.375) < 1e-6, f"Unexpected bpw at 4K: {bpw_4k}"


@_cpu_mark
def test_benchmark_ignores_dtype():
    # Exercise the real CLI parser without running the entire performance sweep in CI.
    from bench import bench_attention

    with patch.object(bench_attention, "bench_lut_kv") as run:
        for extra in ([], ["--dtype", "fp32"], ["--dtype", "arbitrary"]):
            bench_attention.main(["--backend", "lut-kv", *extra])
            expected_cap = 6 if sys.platform == "darwin" else 24
            run.assert_called_once_with(min(expected_cap, _avail_cpu_count()), False, "")
            run.reset_mock()


@_cpu_mark
def test_attention_benchmark_all_backends():
    """Every advertised CPU backend must run on the same shapes and report sane accuracy."""
    from bench import bench_attention

    lengths = (128, 257)
    expected_formats = {
        "torch-sdpa": {"fp32", "bf16", "fp16"},
        "kvcache": {"fp16", "q4_0", "q8_0"},
        "lut-kv": {"exact", "blasst"},
    }
    accuracy_limits = {
        ("torch-sdpa", "fp32"): (0.99999, 1e-4),
        ("torch-sdpa", "bf16"): (0.999, 0.04),
        ("torch-sdpa", "fp16"): (0.999, 0.02),
        ("kvcache", "fp16"): (0.999, 0.01),
        ("kvcache", "q4_0"): (0.98, 0.16),
        ("kvcache", "q8_0"): (0.999, 0.02),
        ("lut-kv", "exact"): (0.97, 0.28),
        ("lut-kv", "blasst"): (0.96, 0.30),
    }

    with tempfile.TemporaryDirectory(prefix="bench_attention_") as tmp_dir:
        output_path = os.path.join(tmp_dir, "results.json")
        bench_attention.main(
            [
                "--backend",
                "all",
                "--lengths",
                *map(str, lengths),
                "--threads",
                "1",
                "--iterations",
                "2",
                "--warmup",
                "1",
                "--json-out",
                output_path,
            ]
        )
        with open(output_path) as results_file:
            rows = json.load(results_file)["rows"]

    expected_keys = {
        (backend, format_name, kv_len)
        for backend, formats in expected_formats.items()
        for format_name in formats
        for kv_len in lengths
    }
    actual_keys = {(row["backend"], row["format"], row["kv_len"]) for row in rows}
    assert actual_keys == expected_keys, (
        "The benchmark must execute every advertised backend/format/length combination; "
        f"missing={sorted(expected_keys - actual_keys)}, unexpected={sorted(actual_keys - expected_keys)}"
    )
    assert len(rows) == len(expected_keys), "Duplicate benchmark rows hide missing backend executions"

    for row in rows:
        key = (row["backend"], row["format"])
        min_cosine, max_rel_l2 = accuracy_limits[key]
        assert row.get("status", "ok") == "ok", f"Benchmark silently skipped or failed: {row}"
        assert math.isfinite(row["median_us"]) and row["median_us"] > 0, f"Invalid timing: {row}"
        assert math.isfinite(row["cosine"]) and row["cosine"] >= min_cosine, f"Low cosine: {row}"
        assert math.isfinite(row["rel_l2"]) and row["rel_l2"] <= max_rel_l2, f"High relative L2: {row}"


@_cpu_mark
def test_lut_wrapper_prefill_benchmark():
    """Both first prompt and history+chunk must call the wrapper and append exactly once."""
    from bench import bench_attention

    with tempfile.TemporaryDirectory(prefix="bench_wrapper_") as tmp_dir:
        path = os.path.join(tmp_dir, "result.json")
        for history in (0, 65):
            bench_attention.main(["--backend", "lut-kv", "--phase", "prefill", "--threads", "1",
                                  "--lengths", "5", "--history-length", str(history), "--io-dtype", "fp16",
                                  "--warmup", "1", "--iterations", "2", "--json-out", path])
            with open(path) as f:
                result = json.load(f)
            row, = result["rows"]
            assert row["history"] == history and row["q_len"] == 5
            assert len(row["sample_ms"]) == 2 and row["median_ms"] > 0
            assert math.isfinite(row["rel_l2"])
            if history == 0:
                assert row["rel_l2"] < 0.01
            else:
                assert row["cosine"] > 0.97, f"Wrapper chunked prefill cosine too low: {row}"
            assert result["extension"] == os.path.realpath(kt_kernel_ext.__file__)


@_cpu_mark
def test_adaptive_gqa_grouped_decode_plans():
    """Verify 2D (q_group, n_splits) decode across short (<2K) & long (>=2K) sequences and GQA ratios."""
    scale = 1.0 / math.sqrt(128.0)
    max_mt = 6 if sys.platform == "darwin" else 12
    many_threads = min(max_mt, max(2, _avail_cpu_count()))

    pool_1t = kt_kernel_ext.CPUInfer(make_worker_pool_config(1, 1))
    pool_mt = kt_kernel_ext.CPUInfer(make_worker_pool_config(1, many_threads))

    # Test both 4:1 GQA (Llama-8B) and 12:1 GQA (divisor g_max=6 <= 8, must never straddle KV heads)
    for q_head_num, kv_head_num in ((32, 8), (24, 2)):
        for kv_len in (677, 8349):  # 677 (< 8K GQA-subdivided branch) and 8349 (>= 8K GQA-grouped Split-KV branch)
            max_pages = 80
            g = torch.Generator(device="cpu").manual_seed(900 + kv_len + q_head_num)
            page_table = torch.randperm(max_pages, generator=g, dtype=torch.int32).contiguous()
            q_cal, _, _ = make_realistic_qkv(
                16, 64, q_head_num, kv_head_num, seed=1500 + kv_len, head_seed=500 + kv_len
            )
            q, k, v = make_realistic_qkv(
                1, kv_len, q_head_num, kv_head_num, seed=500 + kv_len, head_seed=500 + kv_len
            )
            ref_out, _ = reference_attention_f32(q, k, v, scale)

            op_1t = lut_kv.TP_LUT_KV(lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, max_pages, 0, 0.0, 1, pool_1t.backend_))
            op_mt_ns = lut_kv.TP_LUT_KV(lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, max_pages, 0, 0.0, 0, pool_mt.backend_))
            op_mt_sp = lut_kv.TP_LUT_KV(lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, max_pages, 0, 0.0, 1, pool_mt.backend_))

            for op in (op_1t, op_mt_ns, op_mt_sp):
                op.calibrate_layer(
                    0, k.data_ptr(), min(kv_len, 2048), lut_kv.LUTKVDtype.FP32, q_cal.data_ptr(), 16, 4
                )
                op.append_kv(0, k.data_ptr(), v.data_ptr(), kv_len, page_table.data_ptr(), 0, lut_kv.LUTKVDtype.FP32)

            for blasst_a in (0.0, 1.0):
                out_1t = torch.empty((1, q_head_num, 128), dtype=torch.float32)
                out_ns = torch.empty((1, q_head_num, 128), dtype=torch.float32)
                out_sp = torch.empty((1, q_head_num, 128), dtype=torch.float32)
                lse_1t = torch.empty((1, q_head_num), dtype=torch.float32)
                lse_ns = torch.empty((1, q_head_num), dtype=torch.float32)
                lse_sp = torch.empty((1, q_head_num), dtype=torch.float32)

                op_1t.forward(0, q.data_ptr(), out_1t.data_ptr(), lse_1t.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, blasst_a, lut_kv.LUTKVDtype.FP32)
                op_mt_ns.forward(0, q.data_ptr(), out_ns.data_ptr(), lse_ns.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, blasst_a, lut_kv.LUTKVDtype.FP32)
                op_mt_sp.forward(0, q.data_ptr(), out_sp.data_ptr(), lse_sp.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, blasst_a, lut_kv.LUTKVDtype.FP32)

                # Single-split paths (1T grouped vs MT nosplit subdivided) must be identical within FP rounding
                assert float(torch.max(torch.abs(out_1t - out_ns))) < 1e-6
                assert float(torch.max(torch.abs(lse_1t - lse_ns))) < 1e-6

                # Multi-split vs 1T grouped
                cos_sp, _ = cosine_and_rel_l2(out_sp, out_1t)
                cos_ref, _ = cosine_and_rel_l2(out_sp, ref_out)
                assert cos_sp > 0.997, f"Grouped Split-KV drifted: {cos_sp}"
                assert float(torch.max(torch.abs(lse_sp - lse_1t))) < 0.05
                assert cos_ref > (0.95 if blasst_a > 0 else 0.955), f"Low ref cosine: {cos_ref}"


def _load_external_kv_cache_hooks():
    hooks_path = Path(KT_ROOT).resolve().parents[1] / "benchmarks" / "kv_eval" / "kv_cache_hooks.py"
    if not hooks_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_ext_kv_cache_hooks", hooks_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ext_kv_cache_hooks"] = mod
    spec.loader.exec_module(mod)
    return mod


def _compute_offline_lutattn_stats(q_cal: torch.Tensor, k_cal: torch.Tensor, calib_skip: int = 4):
    """Compute `(mu_k [H_kv, 128], q_cov [H_kv, 128, 128])` matching `calibrate_lutattn_kv`."""
    n_k, h_kv, d = k_cal.shape
    n_q, h_q, _ = q_cal.shape
    gqa = h_q // h_kv
    k_slice = k_cal[calib_skip:] if n_k > calib_skip else k_cal
    mu_k = k_slice.to(torch.float64).mean(dim=0).to(torch.float32).contiguous()
    q_grp = q_cal.to(torch.float64).view(n_q, h_kv, gqa, d).permute(1, 0, 2, 3).reshape(h_kv, n_q * gqa, d)
    q_cov = (torch.matmul(q_grp.transpose(-1, -2), q_grp) / float(n_q * gqa)).to(torch.float32).contiguous()
    return mu_k, q_cov


@_cpu_mark
def test_external_lutattn_v1_compatibility():
    """Verify `lutattn_v1` offline calibration & numerical alignment with `benchmarks/kv_eval/kv_cache_hooks.py`."""
    layer_num = 2
    q_head_num, kv_head_num = 16, 4
    scale = 1.0 / math.sqrt(128.0)
    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(2, 4))
    ext_hooks = _load_external_kv_cache_hooks()

    mu_layers = []
    qcov_layers = []
    for layer_idx in range(layer_num):
        q_cal, k_cal, _ = make_realistic_qkv(
            64, 192, q_head_num, kv_head_num, seed=800 + layer_idx, head_seed=800 + layer_idx
        )
        mu_l, qc_l = _compute_offline_lutattn_stats(q_cal, k_cal, calib_skip=4)
        mu_layers.append(mu_l)
        qcov_layers.append(qc_l)
    mu_k = torch.stack(mu_layers, dim=0).contiguous()
    q_cov = torch.stack(qcov_layers, dim=0).contiguous()

    with tempfile.TemporaryDirectory(prefix="lutattn_v1_") as tmp_dir:
        pt_path = os.path.join(tmp_dir, "lutattn_calib.pt")
        if ext_hooks is not None:
            ext_calib = ext_hooks.LUTAttnCalibration(mu_k=mu_k, q_cov=q_cov, ridge=0.08, meta={"test": True})
            ext_calib.save(pt_path)
        else:
            torch.save(
                {
                    "format": "lutattn_v1",
                    "mu_k": mu_k,
                    "q_cov": q_cov,
                    "ridge": 0.08,
                    "had_sign_seed_base": 314159,
                },
                pt_path,
            )

        # Reject invalid format, ridge, and non-zero sink_tokens
        for bad_payload in (
            {"format": "legacy_v0", "mu_k": mu_k},
            {"format": "lutattn_v1", "mu_k": mu_k, "ridge": 0.25},
            {"format": "lutattn_v1", "mu_k": mu_k, "had_sign_seed_base": 123},
        ):
            try:
                _ = KTLutKVCache(layer_num, q_head_num, kv_head_num, max_seq_len=512, cpuinfer=cpuinfer, calib_path=bad_payload)
                raise AssertionError(f"Expected bad calibration payload to fail: {bad_payload.keys()}")
            except ValueError:
                pass

        # Also verify `q_cov=None` (`had_mse` fallback) loads cleanly
        cache_mse = KTLutKVCache(
            layer_num,
            q_head_num,
            kv_head_num,
            max_seq_len=512,
            cpuinfer=cpuinfer,
            calib_path={"format": "lutattn_v1", "mu_k": mu_k, "q_cov": None, "ridge": 0.08},
        )
        assert all(cache_mse._layer_calibrated)

        # Compare `KTLutKVCache` (128-token shuffled pages, sink=0) vs external `LUTAttnCache(sink=0, residual=0)`
        for blasst_a, min_ext_cos in ((0.0, 0.999), (1.0, 0.995)):
            for kv_len in (53, 97, 128, 205):
                kt_cache = KTLutKVCache(
                    layer_num=layer_num,
                    q_head_num=q_head_num,
                    kv_head_num=kv_head_num,
                    max_seq_len=512,
                    blasst_a=blasst_a,
                    cpuinfer=cpuinfer,
                    calib_path=pt_path,
                    shuffle_page_pool=True,
                )
                assert kt_cache.page_size == 128

                ext_cache = (
                    ext_hooks.LUTAttnCache(calib=ext_calib, group_size=32, residual_length=0, sink_tokens=0)
                    if ext_hooks is not None
                    else None
                )
                ext_mod = SimpleNamespace(
                    config=SimpleNamespace(
                        _lut_blasst_scale_factor=(blasst_a if blasst_a > 0.0 else None),
                        _lut_blasst_stats=None,
                    )
                )

                for layer_idx in range(layer_num):
                    mod = SimpleNamespace(layer_idx=layer_idx)
                    q_all, k_all, v_all = make_realistic_qkv(
                        q_len=kv_len + 1,
                        kv_len=kv_len + 1,
                        q_head_num=q_head_num,
                        kv_head_num=kv_head_num,
                        seed=910 + layer_idx * 31 + kv_len,
                        head_seed=800 + layer_idx,
                    )
                    # [1, H, L, 128] layout matching HuggingFace attention modules
                    q_b = q_all[:kv_len].permute(1, 0, 2).unsqueeze(0).contiguous()
                    k_b = k_all[:kv_len].permute(1, 0, 2).unsqueeze(0).contiguous()
                    v_b = v_all[:kv_len].permute(1, 0, 2).unsqueeze(0).contiguous()
                    q_dec = q_all[kv_len : kv_len + 1].permute(1, 0, 2).unsqueeze(0).contiguous()
                    k_dec = k_all[kv_len : kv_len + 1].permute(1, 0, 2).unsqueeze(0).contiguous()
                    v_dec = v_all[kv_len : kv_len + 1].permute(1, 0, 2).unsqueeze(0).contiguous()

                    kt_cache.update(k_b, v_b, layer_idx)
                    _ = kt_lut_kv_attention_forward(mod, q_b, k_b, v_b, None, scaling=scale)
                    kt_cache.update(k_dec, v_dec, layer_idx)
                    kt_out, _ = kt_lut_kv_attention_forward(mod, q_dec, k_dec, v_dec, None, scaling=scale)

                    ref_out, _ = reference_attention_f32(q_all[kv_len : kv_len + 1], k_all, v_all, scale)
                    cos_ref, _ = cosine_and_rel_l2(kt_out.squeeze(0), ref_out)
                    assert cos_ref > 0.94, f"Low ref cosine at L={kv_len}: {cos_ref}"

                    if ext_cache is not None:
                        ext_cache.update(k_b, v_b, layer_idx)
                        k_full, v_full = ext_cache.update(k_dec, v_dec, layer_idx)
                        ext_out, _ = ext_hooks.vc_mxfp4_attention_forward(
                            ext_mod, q_dec, k_full, v_full, None, scaling=scale
                        )
                        cos_ext, rel_ext = cosine_and_rel_l2(kt_out, ext_out)
                        print(
                            f"[ext_compat a={blasst_a:.1f} L={kv_len:3d} lyr={layer_idx}] "
                            f"kt_vs_ext cos={cos_ext:.6f} rel_l2={rel_ext:.4f} | vs_fp64 cos={cos_ref:.6f}"
                        )
                        assert cos_ext >= min_ext_cos, (
                            f"KT vs external kv_cache_hooks mismatch (a={blasst_a}, L={kv_len}): cos={cos_ext}"
                        )

        # Incremental decode crossing 64 & 128 + mid-subpage crop(73) + chunked prefill (+45 -> 118) + decode(119)
        kt_inc = KTLutKVCache(
            layer_num=1, q_head_num=q_head_num, kv_head_num=kv_head_num, max_seq_len=512,
            blasst_a=0.0, cpuinfer=cpuinfer, calib_path={"format": "lutattn_v1", "mu_k": mu_k[:1], "q_cov": q_cov[:1]},
            shuffle_page_pool=True,
        )
        kt_bulk = KTLutKVCache(
            layer_num=1, q_head_num=q_head_num, kv_head_num=kv_head_num, max_seq_len=512,
            blasst_a=0.0, cpuinfer=cpuinfer, calib_path={"format": "lutattn_v1", "mu_k": mu_k[:1], "q_cov": q_cov[:1]},
            shuffle_page_pool=True,
        )
        mod0 = SimpleNamespace(layer_idx=0)
        q_seq, k_seq, v_seq = make_realistic_qkv(140, 140, q_head_num, kv_head_num, seed=999, head_seed=800)
        q_4d = q_seq.permute(1, 0, 2).unsqueeze(0).contiguous()
        k_4d = k_seq.permute(1, 0, 2).unsqueeze(0).contiguous()
        v_4d = v_seq.permute(1, 0, 2).unsqueeze(0).contiguous()

        # Prefill 53, then 1-by-1 decode to 133 (crossing 64 and 128), crop back to 73, chunk +45 -> 118, decode 119
        kt_inc.update(k_4d[:, :, :53, :], v_4d[:, :, :53, :], 0)
        _ = kt_lut_kv_attention_forward(mod0, q_4d[:, :, :53, :], k_4d[:, :, :53, :], v_4d[:, :, :53, :], None, scaling=scale)
        for step in range(53, 133):
            kt_inc.update(k_4d[:, :, step : step + 1, :], v_4d[:, :, step : step + 1, :], 0)
            _ = kt_lut_kv_attention_forward(
                mod0, q_4d[:, :, step : step + 1, :], k_4d[:, :, step : step + 1, :], v_4d[:, :, step : step + 1, :], None, scaling=scale
            )
        kt_inc.crop(73)
        assert kt_inc.get_seq_length(0) == 73 and kt_inc.page_manager.num_used_pages == 1

        # Chunked prefill +45 tokens [73..118) using exact LSE fusion with mu_k shift
        kt_inc.update(k_4d[:, :, 73:118, :], v_4d[:, :, 73:118, :], 0)
        out_chunk_inc, _ = kt_lut_kv_attention_forward(
            mod0, q_4d[:, :, 73:118, :], k_4d[:, :, 73:118, :], v_4d[:, :, 73:118, :], None, scaling=scale
        )
        ref_full_118, _ = reference_attention_f32(q_seq[:118], k_seq[:118], v_seq[:118], scale)
        # Apply causal mask to reference for rows [73..118)
        for r_idx, pos in enumerate(range(73, 118)):
            ref_row, _ = reference_attention_f32(q_seq[pos : pos + 1], k_seq[: pos + 1], v_seq[: pos + 1], scale)
            ref_full_118[pos] = ref_row[0]
        cos_chunk, _ = cosine_and_rel_l2(out_chunk_inc.squeeze(0), ref_full_118[73:118])
        assert cos_chunk > 0.97, f"Chunked prefill LSE fusion after crop(73) degraded: {cos_chunk}"

        # Final decode at pos 118 (total 119 tokens) vs fresh bulk 118 + decode 119
        kt_inc.update(k_4d[:, :, 118:119, :], v_4d[:, :, 118:119, :], 0)
        out_inc_119, _ = kt_lut_kv_attention_forward(
            mod0, q_4d[:, :, 118:119, :], k_4d[:, :, 118:119, :], v_4d[:, :, 118:119, :], None, scaling=scale
        )

        kt_bulk.update(k_4d[:, :, :118, :], v_4d[:, :, :118, :], 0)
        _ = kt_lut_kv_attention_forward(mod0, q_4d[:, :, :118, :], k_4d[:, :, :118, :], v_4d[:, :, :118, :], None, scaling=scale)
        kt_bulk.update(k_4d[:, :, 118:119, :], v_4d[:, :, 118:119, :], 0)
        out_bulk_119, _ = kt_lut_kv_attention_forward(
            mod0, q_4d[:, :, 118:119, :], k_4d[:, :, 118:119, :], v_4d[:, :, 118:119, :], None, scaling=scale
        )
        crop_diff = float(torch.max(torch.abs(out_inc_119 - out_bulk_119)))
        print(f"[ext_compat crop+chunk] chunk_cos={cos_chunk:.6f}, inc_vs_bulk_max_diff={crop_diff:.2e}")
        assert crop_diff < 1e-5, f"Post-crop(73) + chunked prefill drifted from fresh bulk: {crop_diff}"


if __name__ == "__main__":
    print("=" * 72)
    print("KT-Kernel LUT-KV Attention Accuracy & Integration Test Suite")
    print("=" * 72)
    tests = [
        test_benchmark_ignores_dtype,
        test_attention_benchmark_all_backends,
        test_lut_wrapper_prefill_benchmark,
        test_bulk_vs_incremental_exact_equivalence,
        test_shuffled_page_table_and_split_kv,
        test_adaptive_gqa_grouped_decode_plans,
        test_all_io_dtypes_fp32_fp16_bf16,
        test_async_cpuinfer_submit_and_sync,
        test_edge_lengths_and_memory_bpw,
        test_external_lutattn_v1_compatibility,
    ]
    for fn in tests:
        print(f"\n>>> Running {fn.__name__} ...")
        fn()
        print(f"<<< {fn.__name__}: PASSED")
    print("\n" + "=" * 72)
    print("ALL LUT-KV TESTS PASSED")
    print("=" * 72)
