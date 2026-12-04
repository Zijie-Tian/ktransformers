#!/usr/bin/env python3
# coding=utf-8
"""Accuracy and integration unit tests for KT-Kernel LUT-KV Attention (`kt_kernel_ext.lut_kv`).

Covers:
  1. Bulk prefill vs incremental (1-by-1 + mixed chunk) `append_kv` equivalence across page seals
  2. Shuffled PagedAttention `page_table` + Page-0 Seeded Split-KV (ON vs OFF, Exact & BLASST)
  3. All I/O dtypes: FP32, FP16, BF16 (Decode `q_len=1` and Chunked Prefill `q_len=16`)
  4. Async `CPUInfer.submit(append_kv_task / forward_task) + sync()` equivalence
  5. Edge sequence lengths (`kv_len = 1, 4, 17, 63, 64, 65`) and `kv_bpw` memory footprint
"""

import json
import math
import os
import sys
import tempfile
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

from lut_kv import available_numa_nodes

lut_kv = kt_kernel_ext.lut_kv


def _cpu_mark(fn):
    return pytest.mark.cpu(fn) if pytest is not None else fn


def make_worker_pool_config(subpool_count: int, threads_per_pool: int):
    cfg = kt_kernel_ext.WorkerPoolConfig()
    nodes = available_numa_nodes()
    # Preserve multi-shard test coverage on a single NUMA node.
    cfg.subpool_count = subpool_count
    cfg.subpool_numa_map = [nodes[i % len(nodes)] for i in range(subpool_count)]
    cfg.subpool_thread_count = [min(threads_per_pool, max(1, len(os.sched_getaffinity(0)) // subpool_count))] * subpool_count
    return cfg


def make_realistic_qkv(q_len: int, kv_len: int, q_head_num: int, kv_head_num: int, seed: int = 42):
    """Generate realistic Llama-3.1 post-RoPE Q/K/V matching `tests/test_lut_kv_attention.c`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    d_head = 128
    gqa = q_head_num // kv_head_num

    focus_dir = torch.randn((kv_head_num, d_head), generator=g, dtype=torch.float32)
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
    # Realistic post-RoPE outlier channels on {0, 7, 64}: elevated variance (3x) + huge DC bias (isolated into G3)
    k[:, :, [0, 7, 64]] = 2.5 * torch.randn((kv_len, kv_head_num, 3), generator=g, dtype=torch.float32)
    # BOS-only spike on channel 12 (protected by FP16 k_sink and excluded from calibration)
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
    """Bulk prefill append_kv vs mixed 1-by-1 / chunked append_kv across page-seal boundaries."""
    q_head_num, kv_head_num = 32, 8
    kv_len = 283  # Two 128-token logical pages are full; the third holds 27 raw tokens.
    scale = 1.0 / math.sqrt(128.0)

    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(2, 4))
    cfg = lut_kv.LUTKVConfig(
        layer_num=2,
        q_head_num=q_head_num,
        kv_head_num=kv_head_num,
        max_pages=16,
        sink_tokens=4,
        blasst_a=0.0,
        enable_split_kv=1,
        pool=cpuinfer.backend_,
    )
    op = lut_kv.TP_LUT_KV(cfg)
    assert op.tp_count() == 2

    q, k, v = make_realistic_qkv(q_len=1, kv_len=kv_len, q_head_num=q_head_num, kv_head_num=kv_head_num, seed=101)
    page_table = torch.tensor([11, 3, 14], dtype=torch.int32).contiguous()

    # Calibrate both layers identically
    op.calibrate_layer(0, k.data_ptr(), kv_len, lut_kv.LUTKVDtype.FP32)
    op.calibrate_layer(1, k.data_ptr(), kv_len, lut_kv.LUTKVDtype.FP32)

    # Layer 0: single bulk append
    op.append_kv(0, k.data_ptr(), v.data_ptr(), kv_len, page_table.data_ptr(), 0, lut_kv.LUTKVDtype.FP32)

    # Layer 1: incremental append crossing page-0 seal (64) one token at a time, then arbitrary chunks
    chunks = [1] * 70 + [13, 64, 51, 85]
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
    print(f"[bulk_vs_incremental] max_diff={max_diff:.2e}, lse_diff={lse_diff:.2e}, cos={cos:.6f}, rel_l2={rel_l2:.4f}")
    assert max_diff < 1e-5, f"Bulk vs incremental mismatch: {max_diff}"
    assert lse_diff < 1e-5, f"Bulk vs incremental LSE mismatch: {lse_diff}"
    assert cos > 0.94, f"Low cosine similarity vs FP64 ref: {cos}"


@_cpu_mark
def test_shuffled_page_table_and_split_kv():
    """Compare page-parallel and serial decode with shuffled logical pages and an unsealed tail."""
    q_head_num, kv_head_num = 32, 8
    kv_len = 2139  # 33 sealed 64-token subblocks and a 27-token tail
    scale = 1.0 / math.sqrt(128.0)

    # Exercise multiple logical shards even on a single physical NUMA node.
    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(2, 12))
    cfg_nosplit = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, 64, 4, 0.0, 0, cpuinfer.backend_)
    cfg_split = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, 64, 4, 0.0, 1, cpuinfer.backend_)
    op_nosplit = lut_kv.TP_LUT_KV(cfg_nosplit)
    op_split = lut_kv.TP_LUT_KV(cfg_split)

    q, k, v = make_realistic_qkv(q_len=1, kv_len=kv_len, q_head_num=q_head_num, kv_head_num=kv_head_num, seed=202)
    g = torch.Generator(device="cpu").manual_seed(777)
    page_table = torch.randperm(64, generator=g, dtype=torch.int32).contiguous()

    for op in (op_nosplit, op_split):
        op.calibrate_layer(0, k.data_ptr(), kv_len, lut_kv.LUTKVDtype.FP32)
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
    # Parallel pages use the serial prefix maxima for their quantized weight grids.
    assert cos_sp_vs_ns > 0.999, f"Exact Split-KV drifted from nosplit: {cos_sp_vs_ns}"
    assert exact_lse_diff < 0.05, f"Exact Split-KV LSE mismatch: {exact_lse_diff}"
    assert cos_ex > 0.96, f"Exact cosine too low: {cos_ex}"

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
    assert cos_b_vs_ns > 0.999, f"BLASST Page-0 Seeded Split-KV drifted from nosplit: {cos_b_vs_ns}"
    assert cos_b_ref > 0.94, f"BLASST cosine vs ref too low: {cos_b_ref}"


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
        cfg = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, 16, 4, 0.0, 1, cpuinfer.backend_)
        op = lut_kv.TP_LUT_KV(cfg)
        q_t = q_f32.to(td).contiguous()
        k_t = k_f32.to(td).contiguous()
        v_t = v_f32.to(td).contiguous()

        op.calibrate_layer(0, k_t.data_ptr(), kv_len, kt_dt)
        op.append_kv(0, k_t.data_ptr(), v_t.data_ptr(), kv_len, page_table.data_ptr(), 0, kt_dt)

        # Decode q_len=1
        out1 = torch.empty((1, q_head_num, 128), dtype=td)
        q1 = q_t[:1].contiguous()
        op.forward(0, q1.data_ptr(), out1.data_ptr(), 0, 1, page_table.data_ptr(), kv_len, scale, 0.0, kt_dt)
        cos1, rel1 = cosine_and_rel_l2(out1.float(), ref_out_1)

        # Chunked Prefill q_len=16
        out16 = torch.empty((16, q_head_num, 128), dtype=td)
        op.forward(0, q_t.data_ptr(), out16.data_ptr(), 0, 16, page_table.data_ptr(), kv_len, scale, 0.0, kt_dt)
        cos16, rel16 = cosine_and_rel_l2(out16.float(), ref_out_16)

        # Row 0 of q_len=16 must match Decode q_len=1 closely
        row0_diff = float(torch.max(torch.abs(out1.float() - out16[:1].float())))
        print(f"[dtype {name}] decode cos={cos1:.6f} rel={rel1:.4f} | prefill16 cos={cos16:.6f} rel={rel16:.4f} | row0_diff={row0_diff:.2e}")
        assert cos1 > 0.94, f"{name} decode cosine too low: {cos1}"
        assert cos16 > 0.94, f"{name} prefill cosine too low: {cos16}"
        assert row0_diff < (1e-5 if name == "FP32" else 2e-2), f"{name} decode vs prefill row0 mismatch: {row0_diff}"


@_cpu_mark
def test_async_cpuinfer_submit_and_sync():
    """Verify async `CPUInfer.submit(append_kv_task / forward_task) + sync()` matches direct calls."""
    q_head_num, kv_head_num = 32, 8
    kv_len = 1051
    scale = 1.0 / math.sqrt(128.0)

    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(2, 6))
    cfg = lut_kv.LUTKVConfig(2, q_head_num, kv_head_num, 32, 4, 1.0, 1, cpuinfer.backend_)
    op = lut_kv.TP_LUT_KV(cfg)

    q, k, v = make_realistic_qkv(q_len=32, kv_len=kv_len, q_head_num=q_head_num, kv_head_num=kv_head_num, seed=404)
    page_table = torch.arange(32, dtype=torch.int32).contiguous()

    op.calibrate_layer(0, k.data_ptr(), kv_len, lut_kv.LUTKVDtype.FP32)
    op.calibrate_layer(1, k.data_ptr(), kv_len, lut_kv.LUTKVDtype.FP32)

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
def test_decode_128token_pages_and_64token_seals():
    """One logical ID must address the two 64-token subblocks, including on remap."""
    hq, hk, dim = 8, 2, 128
    lengths = (1, 63, 64, 65, 95, 96, 127, 128, 129, 191, 192, 193, 255, 256, 257, 320, 385)
    ops = kt_kernel_ext.lut_kv
    pool = kt_kernel_ext.CPUInfer(make_worker_pool_config(1, 4))
    cfg = ops.LUTKVConfig(2, hq, hk, 13, 4, 0.0, 1, pool.backend_)
    assert cfg.page_size == 128
    cache = ops.TP_LUT_KV(cfg)
    dtype = ops.LUTKVDtype.FP32
    table = torch.tensor([11, 3, 12, 1], dtype=torch.int32)
    q = torch.zeros((1, hq, dim))
    k = torch.zeros((lengths[-1], hk, dim))
    t = torch.arange(lengths[-1]).view(-1, 1, 1)
    h = torch.arange(hk).view(1, -1, 1)
    d = torch.arange(dim).view(1, 1, -1)
    # ±0.9 rounds to ±1 under this MXFP4 scale. This deliberately exposes
    # whether each 64-token subblock is sealed independently of its 128-token ID.
    v = torch.where((17*t + 11*d + 5*h) % 19 < (3 + 2*((t//64) % 6)), 0.9, -0.9)
    scale = 1.0 / math.sqrt(dim)

    def outputs():
        return torch.full_like(q, float("nan")), torch.full((1, hq), float("nan"))

    def check(out, lse, visible):
        sealed = visible.shape[0] // 64 * 64
        packed_and_raw = torch.cat((visible[:sealed].sign(), visible[sealed:]))
        expected = packed_and_raw.double().mean(0).float().repeat_interleave(hq//hk, dim=0).unsqueeze(0)
        torch.testing.assert_close(out, expected, rtol=0, atol=2e-6)
        torch.testing.assert_close(lse, torch.full_like(lse, math.log(visible.shape[0])), rtol=0, atol=2e-6)

    def decode(layer, length):
        out, lse = outputs()
        cache.forward(layer, q.data_ptr(), out.data_ptr(), lse.data_ptr(), 1, table.data_ptr(),
                      length, scale, 0.0, dtype)
        return out, lse

    previous = 0
    for n in lengths:
        # Layer 0 builds the prefix in bulk. Layer 1 mixes appends and fused single-token decode.
        cache.reset_layer(0)
        cache.append_kv(0, k.data_ptr(), v.data_ptr(), n, table.data_ptr(), 0, dtype)
        if n - previous > 1:
            cache.append_kv(1, k[previous].data_ptr(), v[previous].data_ptr(),
                            n - previous - 1, table.data_ptr(), previous, dtype)
        out, lse = outputs()
        cache.append_and_forward(1, q.data_ptr(), k[n-1].data_ptr(), v[n-1].data_ptr(),
                                 out.data_ptr(), lse.data_ptr(), 1, table.data_ptr(), n-1, scale, 0.0, dtype)
        assert cache.get_layer_kv_len(0) == cache.get_layer_kv_len(1) == n
        check(out, lse, v[:n])
        check(*decode(0, n), v[:n])
        if n in (192, 256):
            # Same table pointer, different content: logical page 1 now reads page 0.
            # At 192 only its first half is visible; at 256 both halves are visible.
            saved = table[1].item()
            table[1] = table[0].item()
            check(*decode(1, n), torch.cat((v[:128], v[:n-128])))
            table[1] = saved
            check(*decode(1, n), v[:n])
        previous = n

    # Crop to the middle of a logical page at a sealed *subblock* boundary,
    # then reclaim its second half and decode a newly appended, distinct raw tail.
    cache.crop_layer(1, 64)
    changed = -v[64:97]
    cache.append_kv(1, k[64].data_ptr(), changed.data_ptr(), 33, table.data_ptr(), 64, dtype)
    cache.crop_layer(1, 96)
    visible = torch.cat((v[:64], changed[:32]))
    check(*decode(1, 96), visible)

    # Crossing 128 touches a new logical entry even if it would contain
    # only a raw token. Validate it before modifying the existing half-page.
    table[1] = -1
    try:
        cache.append_kv(1, k[96].data_ptr(), v[96].data_ptr(), 33, table.data_ptr(), 96, dtype)
    except IndexError:
        pass
    else:
        raise AssertionError("invalid next physical page accepted")
    assert cache.get_layer_kv_len(1) == 96
    check(*decode(1, 96), visible)

    small = ops.TP_LUT_KV(ops.LUTKVConfig(1, hq, hk, 1, 4, 0.0, 0, pool.backend_))
    small.append_kv(0, k.data_ptr(), v.data_ptr(), 128, 0, 0, dtype)
    assert small.get_layer_kv_len(0) == 128
    try:
        small.append_kv(0, k[128].data_ptr(), v[128].data_ptr(), 1, 0, 128, dtype)
    except IndexError:
        pass
    else:
        raise AssertionError("a single logical page accepted a 129th token")
    assert small.get_layer_kv_len(0) == 128


@_cpu_mark
def test_decode_page_parallel_late_peak():
    """A later logical page can raise row_max for all subsequent BLASST decisions."""
    hq, hk, n = 8, 2, 513
    scale = 1.0
    dtype = lut_kv.LUTKVDtype.FP32
    pool = kt_kernel_ext.CPUInfer(make_worker_pool_config(1, 12))
    q = torch.zeros(1, hq, 128)
    q[0, ::2, 0] = 1.0
    q[0, 1::2, 0] = -1.0
    k = torch.zeros(n, hk, 128)
    k[0, :, 0] = 3.0
    k[160:192, :, 0] = 12.0
    v = torch.randn(n, hk, 128, generator=torch.Generator().manual_seed(809))
    table = torch.tensor([7, 1, 9, 2, 5], dtype=torch.int32)
    results = {}
    for parallel in (0, 1):
        config = lut_kv.LUTKVConfig(1, hq, hk, 10, 4, 0., parallel, pool.backend_)
        op = lut_kv.TP_LUT_KV(config)
        op.append_kv(0, k.data_ptr(), v.data_ptr(), n, table.data_ptr(), 0, dtype)
        for a in (0.0, 1.0):
            out = torch.empty_like(q)
            lse = torch.empty(1, hq)
            op.forward(0, q.data_ptr(), out.data_ptr(), lse.data_ptr(), 1, table.data_ptr(), n, scale, a, dtype)
            results[parallel, a] = out, lse
    for a in (0.0, 1.0):
        for serial, parallel in zip(results[0, a], results[1, a]):
            torch.testing.assert_close(parallel, serial, rtol=0, atol=2e-5)


@_cpu_mark
def test_edge_lengths_and_memory_bpw():
    """Verify edge kv_len around sink (4) & page seal (63/64/65) + 3.375 bpw compression ratio."""
    q_head_num, kv_head_num = 8, 2
    scale = 1.0 / math.sqrt(128.0)

    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(1, 4))
    cfg = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, 128, 4, 0.0, 1, cpuinfer.backend_)
    op = lut_kv.TP_LUT_KV(cfg)

    for kv_len in (1, 4, 17, 63, 64, 65):
        q, k, v = make_realistic_qkv(q_len=1, kv_len=kv_len, q_head_num=q_head_num, kv_head_num=kv_head_num, seed=500 + kv_len)
        op.reset_layer(0)
        if kv_len >= 16:
            op.calibrate_layer(0, k.data_ptr(), kv_len, lut_kv.LUTKVDtype.FP32)
        op.append_kv(0, k.data_ptr(), v.data_ptr(), kv_len, 0, 0, lut_kv.LUTKVDtype.FP32)
        out = torch.empty((1, q_head_num, 128), dtype=torch.float32)
        lse = torch.empty((1, q_head_num), dtype=torch.float32)
        op.forward(0, q.data_ptr(), out.data_ptr(), lse.data_ptr(), 1, 0, kv_len, scale, 0.0, lut_kv.LUTKVDtype.FP32)
        ref_out, ref_lse = reference_attention_f32(q, k, v, scale)
        cos, rel_l2 = cosine_and_rel_l2(out, ref_out)
        # For kv_len < 64, all tokens are in exact FP32 raw tail -> near-machine-precision match!
        if kv_len < 64:
            max_err = float(torch.max(torch.abs(out - ref_out)))
            lse_err = float(torch.max(torch.abs(lse - ref_lse)))
            print(f"[edge kv_len={kv_len:2d}] exact raw-tail max_err={max_err:.2e}, lse_err={lse_err:.2e}")
            assert max_err < 1e-4, f"Raw tail mismatch at kv_len={kv_len}: {max_err}"
            assert lse_err < 1e-4, f"Raw tail LSE mismatch at kv_len={kv_len}: {lse_err}"
        else:
            print(f"[edge kv_len={kv_len:2d}] quantized cos={cos:.6f}, rel_l2={rel_l2:.4f}")
            assert cos > 0.97, f"Quantized edge mismatch at kv_len={kv_len}: {cos}"

    bpw_4k = op.kv_bpw(4096)
    print(f"[memory] avx512={op.has_avx512()}, kv_bpw(4096)={bpw_4k:.4f} (expected ~3.38)")
    assert 3.35 <= bpw_4k <= 3.42, f"Unexpected bpw at 4K: {bpw_4k}"


@_cpu_mark
def test_benchmark_ignores_dtype():
    # Exercise the real CLI parser without running the entire performance sweep in CI.
    from bench import bench_attention

    with patch.object(bench_attention, "bench_lut_kv") as run:
        for extra in ([], ["--dtype", "fp32"], ["--dtype", "arbitrary"]):
            bench_attention.main(["--backend", "lut-kv", *extra])
            run.assert_called_once_with(min(24, len(os.sched_getaffinity(0))), False, "")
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
        ("lut-kv", "exact"): (0.90, 0.50),
        ("lut-kv", "blasst"): (0.90, 0.50),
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
            assert result["extension"] == os.path.realpath(kt_kernel_ext.__file__)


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
        test_all_io_dtypes_fp32_fp16_bf16,
        test_async_cpuinfer_submit_and_sync,
        test_decode_128token_pages_and_64token_seals,
        test_decode_page_parallel_late_peak,
        test_edge_lengths_and_memory_bpw,
    ]
    for fn in tests:
        print(f"\n>>> Running {fn.__name__} ...")
        fn()
        print(f"<<< {fn.__name__}: PASSED")
    print("\n" + "=" * 72)
    print("ALL LUT-KV TESTS PASSED")
    print("=" * 72)
