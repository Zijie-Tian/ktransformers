#!/usr/bin/env python
# coding=utf-8
"""Benchmark CPU attention operators.

Use --backend all --lengths 1024 4096 16384 for matched single-query decode.
Each backend reads a prepared, repeatedly accessed cache. Calibration, packing,
layout conversion and the FP32 reference are outside the measured calls.
Use --backend lut-kv alone for its decode, history-only forward and packing sweep.
--backend lut-kv --phase prefill times the full KTLutKVCache wrapper for a first
prompt, or for a new chunk if --history-length is supplied.

Author       : Jianwei Dong
Date         : 2024-08-28 10:32:05
Version      : 1.0.0
LastEditors  : Jianwei Dong
LastEditTime : 2024-08-28 10:32:05
Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
"""
import argparse
import json
import math
import os
import sys
from statistics import median
import time
from pathlib import Path

import torch

KT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KT_ROOT / "build"))
try:
    import kt_kernel_ext
except ImportError:
    from kt_kernel import kt_kernel_ext

sys.path.insert(1, str(KT_ROOT / "python"))


def _available_cpus():
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def make_pool_config(total_threads: int, single_node=False):
    from lut_kv import available_numa_nodes

    nodes = available_numa_nodes()
    count = 1 if single_node or total_threads % 2 else min(2, len(nodes))
    cfg = kt_kernel_ext.WorkerPoolConfig()
    cfg.subpool_count = count
    cfg.subpool_numa_map = nodes[:count]
    cfg.subpool_thread_count = [total_threads // count] * count
    return cfg


def extension_info():
    info = {"extension": str(Path(kt_kernel_ext.__file__).resolve())}
    lut = getattr(kt_kernel_ext, "lut_kv", None)
    for key, probe in (("lut_neon_dotprod", "has_neon_dotprod"), ("lut_avx512", "has_avx512")):
        info[key] = getattr(lut, probe)() if hasattr(lut, probe) else None
    return info


def build_realistic_layer_kv(
    kv_len: int,
    q_head_num: int,
    kv_head_num: int,
    q_len: int,
    dtype: torch.dtype,
    seed: int = 42,
    head_seed: int = 42,
):
    """Build synthetic post-RoPE Q/K/V matching `bench_mha_multicore.c` (~68-74% BLASST skip at a=1.0).

    `head_seed` fixes the layer's head subspaces (`W_Q`/`W_K` directions & post-RoPE channel DC bias),
    while `seed` draws independent token activations so offline calibration (`seed=456`) and test prompts
    (`seed=123`) share the same layer geometry without token leakage.
    """
    gh = torch.Generator(device="cpu").manual_seed(head_seed)
    g = torch.Generator(device="cpu").manual_seed(seed)
    d = 128
    gqa = q_head_num // kv_head_num

    sink_dir = torch.randn((kv_head_num, d), generator=gh, dtype=torch.float32)
    needle_dir = torch.randn((kv_head_num, d), generator=gh, dtype=torch.float32)
    topic_dir = torch.randn((kv_head_num, d), generator=gh, dtype=torch.float32)

    q = torch.randn((q_len, q_head_num, d), generator=g, dtype=torch.float32) * 0.55
    for hq in range(q_head_num):
        hk = hq // gqa
        q[:, hq, :] += 1.00 * sink_dir[hk] + 0.95 * needle_dir[hk] + 0.55 * topic_dir[hk]

    # Cold background blocks (~2/3 of blocks) vs warm topical blocks (every 3rd 32-tok block) -> ~70% BLASST skip
    t_idx = torch.arange(kv_len)
    warm_mask = ((t_idx // 32) % 3) == 0

    base_k = 0.45 * torch.randn((kv_len, kv_head_num, d), generator=g, dtype=torch.float32) - 0.30 * sink_dir.unsqueeze(0)
    warm_k = 0.50 * torch.randn((kv_len, kv_head_num, d), generator=g, dtype=torch.float32) + 0.30 * topic_dir.unsqueeze(0)
    base_k = torch.where(warm_mask.view(kv_len, 1, 1), warm_k, base_k)

    v = torch.randn((kv_len, kv_head_num, d), generator=g, dtype=torch.float32)
    base_k[0] = 0.30 * torch.randn((kv_head_num, d), generator=g, dtype=torch.float32) + 1.15 * sink_dir
    v[0] *= 0.12

    needle_pos = kv_len // 3
    needle_end = min(kv_len, needle_pos + 16)
    base_k[needle_pos:needle_end] = (
        0.35 * torch.randn((needle_end - needle_pos, kv_head_num, d), generator=g, dtype=torch.float32)
        + 1.10 * needle_dir.unsqueeze(0)
    )
    v[needle_pos:needle_end] += 1.10 * needle_dir.unsqueeze(0)

    recent_start = max(1, kv_len - min(64, max(1, kv_len // 4)))
    base_k[recent_start:] = (
        0.45 * torch.randn((kv_len - recent_start, kv_head_num, d), generator=g, dtype=torch.float32)
        + 0.65 * topic_dir.unsqueeze(0)
    )

    k = base_k
    outlier_ch = [0, 7, 41, 96]
    k[:, :, outlier_ch] += 4.5 * torch.randn((kv_len, kv_head_num, len(outlier_ch)), generator=g, dtype=torch.float32)

    return q.to(dtype).contiguous(), k.to(dtype).contiguous(), v.to(dtype).contiguous()


def choose_cold_layers(kv_head_num: int, kv_len: int, target_bytes: int = 160 * 1024 * 1024, k_bits: int = 2):
    """Choose enough layers so total compressed KV pool exceeds 2x dual-socket L3 (72 MiB)."""
    k_page_bytes = 1536 if k_bits == 1 else 2560
    per_layer = kv_head_num * (kv_len // 64) * (k_page_bytes + 4352)
    n = max(2, (target_bytes + per_layer - 1) // per_layer)
    return min(n, 64)


def bench_decode_case(
    cpuinfer,
    q_head_num: int,
    kv_head_num: int,
    kv_len: int,
    layer_num: int,
    blasst_a: float,
    enable_split_kv: int,
    use_async: bool,
    warmup: int = 20,
    iters: int = 120,
    k_bits: int = 2,
):
    td = torch.bfloat16
    kt_dt = kt_kernel_ext.lut_kv.LUTKVDtype.BF16
    max_pages = (kv_len + 127) // 128
    scale = 1.0 / math.sqrt(128.0)

    cfg = kt_kernel_ext.lut_kv.LUTKVConfig(
        layer_num, q_head_num, kv_head_num, max_pages, blasst_a, enable_split_kv, cpuinfer.backend_, 128, k_bits
    )
    op = kt_kernel_ext.lut_kv.TP_LUT_KV(cfg)
    page_table = torch.arange(max_pages, dtype=torch.int32).contiguous()

    q, k, v = build_realistic_layer_kv(kv_len, q_head_num, kv_head_num, 1, td, seed=123)
    for l in range(layer_num):
        op.calibrate_layer(l, k.data_ptr(), min(kv_len, 4096), kt_dt)
        op.append_kv(l, k.data_ptr(), v.data_ptr(), kv_len, page_table.data_ptr(), 0, kt_dt)

    out = torch.empty((1, q_head_num, 128), dtype=td).contiguous()
    q_ptr, out_ptr, pt_ptr = q.data_ptr(), out.data_ptr(), page_table.data_ptr()

    def run_once(layer_idx: int):
        if use_async:
            cpuinfer.submit(op.forward_task(layer_idx, q_ptr, out_ptr, 0, 1, pt_ptr, kv_len, scale, blasst_a, kt_dt))
            cpuinfer.sync()
        else:
            op.forward(layer_idx, q_ptr, out_ptr, 0, 1, pt_ptr, kv_len, scale, blasst_a, kt_dt)

    for i in range(warmup):
        run_once(i % layer_num)

    # Measure per-call latency to report median (robust to OS jitter) and mean
    samples_us = []
    for i in range(iters):
        t0 = time.perf_counter_ns()
        run_once(i % layer_num)
        t1 = time.perf_counter_ns()
        samples_us.append((t1 - t0) / 1000.0)

    samples_us.sort()
    med_us = samples_us[len(samples_us) // 2]
    mean_us = sum(samples_us) / len(samples_us)
    kv_bytes = op.active_kv_bytes(kv_len)
    bw_gbs = (kv_bytes / (med_us * 1e-6)) / 1e9
    return {"median_us": med_us, "mean_us": mean_us, "eff_bw_gbs": bw_gbs, "kv_bytes": kv_bytes, "bpw": op.kv_bpw(kv_len)}


def bench_prefill_case(
    cpuinfer,
    q_head_num: int,
    kv_head_num: int,
    kv_len: int,
    q_len: int,
    layer_num: int,
    blasst_a: float,
    use_async: bool = False,
    warmup: int = 3,
    iters: int = 12,
    k_bits: int = 2,
):
    td = torch.bfloat16
    kt_dt = kt_kernel_ext.lut_kv.LUTKVDtype.BF16
    max_pages = (kv_len + 127) // 128
    scale = 1.0 / math.sqrt(128.0)

    cfg = kt_kernel_ext.lut_kv.LUTKVConfig(
        layer_num, q_head_num, kv_head_num, max_pages, blasst_a, 1, cpuinfer.backend_, 128, k_bits
    )
    op = kt_kernel_ext.lut_kv.TP_LUT_KV(cfg)
    page_table = torch.arange(max_pages, dtype=torch.int32).contiguous()

    q, k, v = build_realistic_layer_kv(kv_len, q_head_num, kv_head_num, q_len, td, seed=456)
    for l in range(layer_num):
        op.calibrate_layer(l, k.data_ptr(), min(kv_len, 4096), kt_dt)
        op.append_kv(l, k.data_ptr(), v.data_ptr(), kv_len, page_table.data_ptr(), 0, kt_dt)

    out = torch.empty((q_len, q_head_num, 128), dtype=td).contiguous()
    q_ptr, out_ptr, pt_ptr = q.data_ptr(), out.data_ptr(), page_table.data_ptr()

    def run_once(layer_idx: int):
        if use_async:
            cpuinfer.submit(op.forward_task(layer_idx, q_ptr, out_ptr, 0, q_len, pt_ptr, kv_len, scale, blasst_a, kt_dt))
            cpuinfer.sync()
        else:
            op.forward(layer_idx, q_ptr, out_ptr, 0, q_len, pt_ptr, kv_len, scale, blasst_a, kt_dt)

    for i in range(warmup):
        run_once(i % layer_num)

    samples_ms = []
    for i in range(iters):
        t0 = time.perf_counter_ns()
        run_once(i % layer_num)
        t1 = time.perf_counter_ns()
        samples_ms.append((t1 - t0) / 1e6)

    samples_ms.sort()
    med_ms = samples_ms[len(samples_ms) // 2]
    tok_s = q_len / (med_ms * 1e-3)
    return {"median_ms": med_ms, "q_tok_per_s": tok_s}


def bench_pack_case(
    cpuinfer, q_head_num: int, kv_head_num: int, kv_len: int, warmup: int = 3, iters: int = 15, k_bits: int = 2
):
    td = torch.bfloat16
    kt_dt = kt_kernel_ext.lut_kv.LUTKVDtype.BF16
    max_pages = (kv_len + 127) // 128 + 1
    cfg = kt_kernel_ext.lut_kv.LUTKVConfig(
        1, q_head_num, kv_head_num, max_pages, 0.0, 1, cpuinfer.backend_, 128, k_bits
    )
    op = kt_kernel_ext.lut_kv.TP_LUT_KV(cfg)
    page_table = torch.arange(max_pages, dtype=torch.int32).contiguous()
    _, k, v = build_realistic_layer_kv(kv_len, q_head_num, kv_head_num, 1, td, seed=789)
    op.calibrate_layer(0, k.data_ptr(), min(kv_len, 4096), kt_dt)

    # Bulk append_kv timing
    for _ in range(warmup):
        op.append_kv(0, k.data_ptr(), v.data_ptr(), kv_len, page_table.data_ptr(), 0, kt_dt)
    bulk_ms = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        op.append_kv(0, k.data_ptr(), v.data_ptr(), kv_len, page_table.data_ptr(), 0, kt_dt)
        t1 = time.perf_counter_ns()
        bulk_ms.append((t1 - t0) / 1e6)
    bulk_ms.sort()

    # Single-token in-place decode append timing across a full 128-token logical page
    k1 = k[:1].contiguous()
    v1 = v[:1].contiguous()
    non_seal_us = []
    seal_us = []
    for _ in range(4):
        op.reset_layer(0)
        for pos in range(128):
            t0 = time.perf_counter_ns()
            op.append_kv(0, k1.data_ptr(), v1.data_ptr(), 1, page_table.data_ptr(), pos, kt_dt)
            t1 = time.perf_counter_ns()
            us = (t1 - t0) / 1000.0
            if pos in (63, 127):
                seal_us.append(us)
            elif pos > 4:
                non_seal_us.append(us)
    non_seal_us.sort()
    seal_us.sort()
    return {
        "bulk_median_ms": bulk_ms[len(bulk_ms) // 2],
        "bulk_ktok_per_s": (kv_len / (bulk_ms[len(bulk_ms) // 2] * 1e-3)) / 1e3,
        "decode_nonseal_us": non_seal_us[len(non_seal_us) // 2],
        "decode_seal64_us": seal_us[len(seal_us) // 2],
    }


def bench_lut_kv(threads, scaling, json_out, k_bits: int = 2):
    torch.set_num_threads(1)
    k_cache_name = "NF1-IP (1.500 bpw)" if k_bits == 1 else "NF2-IP (2.500 bpw)"
    kv_bpw_val = 2.875 if k_bits == 1 else 3.375
    results = {
        "threads": threads,
        "dtype": "BF16",
        "k_bits": k_bits,
        "k_cache": "NF1-IP" if k_bits == 1 else "NF2-IP",
        "v_cache": "MXFP4",
        "steady_state_kv_bpw": kv_bpw_val,
        "decode": [],
        "prefill": [],
        "pack": [],
        "scaling": [],
        **extension_info(),
    }

    print("=" * 98)
    print(f"KT-Kernel LUT-KV Attention Benchmark | Threads={threads} | CPU | "
          f"Q/output=BF16 | K_cache={k_cache_name} | V_cache=MXFP4 (4.250 bpw) | KV={kv_bpw_val:.3f} bpw")
    print("=" * 98)

    cpuinfer = kt_kernel_ext.CPUInfer(make_pool_config(threads))

    # 1. Main Decode Comparison Table (Llama-3.1-8B & 70B @ 4K & 16K)
    print("\n[1] Decode (q_len=1) — Direct Sync vs CPUInfer.submit(), Split-KV OFF vs ON, Warm vs Cold DRAM")
    print(
        f"{'Model':<12} {'L_kv':>5} {'Mode':<7} {'Split':>5} {'Call':<7} | "
        f"{'Warm (us)':>10} {'Cold (us)':>10} {'Cold BW':>10}"
    )
    print("-" * 82)

    decode_configs = [
        ("Llama-8B", 32, 8, 4096),
        ("Llama-8B", 32, 8, 16384),
        ("Llama-70B", 64, 8, 4096),
        ("Llama-70B", 64, 8, 16384),
    ]
    for model_name, hq, hk, l_kv in decode_configs:
        cold_layers = choose_cold_layers(hk, l_kv, k_bits=k_bits)
        for mode_name, ba in [("Exact", 0.0), ("BLASST", 1.0)]:
            for split_flag in (0, 1):
                for call_name, use_async in [("sync", False), ("async", True)]:
                    # Only test async with split=1 to keep runtime tight while still measuring submit overhead
                    if use_async and split_flag == 0:
                        continue
                    w = bench_decode_case(cpuinfer, hq, hk, l_kv, 1, ba, split_flag, use_async, k_bits=k_bits)
                    c = bench_decode_case(cpuinfer, hq, hk, l_kv, cold_layers, ba, split_flag, use_async, k_bits=k_bits)
                    print(
                        f"{model_name:<12} {l_kv:>5} {mode_name:<7} {split_flag:>5} {call_name:<7} | "
                        f"{w['median_us']:>10.1f} {c['median_us']:>10.1f} {c['eff_bw_gbs']:>8.1f} GB/s"
                    )
                    results["decode"].append(
                        {
                            "model": model_name,
                            "q_heads": hq,
                            "kv_heads": hk,
                            "kv_len": l_kv,
                            "mode": mode_name,
                            "split_kv": split_flag,
                            "call": call_name,
                            "cold_layers": cold_layers,
                            "warm_us": w["median_us"],
                            "cold_us": c["median_us"],
                            "cold_bw_gbs": c["eff_bw_gbs"],
                            "bpw": w["bpw"],
                        }
                    )

    # 2. Native history attention used in chunked prefill (no local attention or append)
    print("\n[2] Chunked Prefill: history forward only (Llama-3.1-8B, L_hist=16384, q_len=64)")
    print(f"{'Mode':<8} {'Call':<7} | {'Warm (ms)':>10} {'Cold (ms)':>10} {'Cold Q-tok/s':>13}")
    print("-" * 58)
    cold_layers_16k = choose_cold_layers(8, 16384, k_bits=k_bits)
    for mode_name, ba in [("Exact", 0.0), ("BLASST", 1.0)]:
        for call_name, use_async in [("sync", False), ("async", True)]:
            w = bench_prefill_case(cpuinfer, 32, 8, 16384, 64, 1, ba, use_async, k_bits=k_bits)
            c = bench_prefill_case(cpuinfer, 32, 8, 16384, 64, cold_layers_16k, ba, use_async, k_bits=k_bits)
            print(
                f"{mode_name:<8} {call_name:<7} | {w['median_ms']:>10.2f} {c['median_ms']:>10.2f} {c['q_tok_per_s']:>13.0f}"
            )
            results["prefill"].append(
                {
                    "mode": mode_name,
                    "call": call_name,
                    "warm_ms": w["median_ms"],
                    "cold_ms": c["median_ms"],
                    "cold_q_tok_s": c["q_tok_per_s"],
                }
            )

    # 3. KV Pack (`append_kv`) throughput
    print("\n[3] KV-Cache Pack (`append_kv`, Llama-3.1-8B, H_kv=8)")
    print(f"{'L_kv':>6} {'Dtype':<6} | {'Bulk (ms)':>10} {'Throughput':>13} {'1-tok (us)':>11} {'Seal-64 (us)':>13}")
    print("-" * 68)
    for l_kv in (4096, 16384):
        p = bench_pack_case(cpuinfer, 32, 8, l_kv, k_bits=k_bits)
        print(
            f"{l_kv:>6} {'BF16':<6} | {p['bulk_median_ms']:>10.2f} {p['bulk_ktok_per_s']:>9.1f} ktok/s "
            f"{p['decode_nonseal_us']:>11.1f} {p['decode_seal64_us']:>13.1f}"
        )
        results["pack"].append({"kv_len": l_kv, "dtype": "BF16", **p})

    del cpuinfer

    # 4. Optional Thread Scaling Sweep
    if scaling:
        print("\n[4] Multi-Core Scaling Sweep (Llama-3.1-8B, L_kv=16384, Split-KV=1, sync)")
        print(
            f"{'T':>3} | {'Dec Ex W(us)':>12} {'Dec Ex C(us)':>12} {'Dec BL W(us)':>12} {'Dec BL C(us)':>12} | "
            f"{'Pre64 Ex(ms)':>12} {'Pre64 BL(ms)':>12}"
        )
        print("-" * 88)
        thread_list = [t for t in (1, 4, 8, 12, 16, 24) if t <= threads]
        for t in thread_list:
            ci_t = kt_kernel_ext.CPUInfer(make_pool_config(t))
            w_ex = bench_decode_case(ci_t, 32, 8, 16384, 1, 0.0, 1, False, warmup=10, iters=60, k_bits=k_bits)
            c_ex = bench_decode_case(ci_t, 32, 8, 16384, cold_layers_16k, 0.0, 1, False, warmup=10, iters=60, k_bits=k_bits)
            w_bl = bench_decode_case(ci_t, 32, 8, 16384, 1, 1.0, 1, False, warmup=10, iters=60, k_bits=k_bits)
            c_bl = bench_decode_case(ci_t, 32, 8, 16384, cold_layers_16k, 1.0, 1, False, warmup=10, iters=60, k_bits=k_bits)
            p_ex = bench_prefill_case(ci_t, 32, 8, 16384, 64, 1, 0.0, False, warmup=2, iters=6, k_bits=k_bits)
            p_bl = bench_prefill_case(ci_t, 32, 8, 16384, 64, 1, 1.0, False, warmup=2, iters=6, k_bits=k_bits)
            print(
                f"{t:>3} | {w_ex['median_us']:>12.1f} {c_ex['median_us']:>12.1f} "
                f"{w_bl['median_us']:>12.1f} {c_bl['median_us']:>12.1f} | "
                f"{p_ex['median_ms']:>12.2f} {p_bl['median_ms']:>12.2f}"
            )
            results["scaling"].append(
                {
                    "threads": t,
                    "dec_exact_warm_us": w_ex["median_us"],
                    "dec_exact_cold_us": c_ex["median_us"],
                    "dec_blasst_warm_us": w_bl["median_us"],
                    "dec_blasst_cold_us": c_bl["median_us"],
                    "prefill64_exact_ms": p_ex["median_ms"],
                    "prefill64_blasst_ms": p_bl["median_ms"],
                }
            )
            del ci_t

    if json_out:
        os.makedirs(os.path.dirname(os.path.abspath(json_out)), exist_ok=True)
        with open(json_out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved benchmark JSON to {json_out}")


# Formats here are cache formats supported by a concrete attention implementation.
# `exact` / `blasst` run 2-bit K (`NF2-IP`, 3.375 bpw); `nf1-exact` / `nf1-blasst` run 1-bit K (`NF1-IP`, 2.875 bpw).
FORMATS = {
    "torch-sdpa": ("fp16", "bf16", "fp32"),
    "kvcache": ("fp16", "q4_0", "q8_0"),
    "lut-kv": ("exact", "blasst", "nf1-exact", "nf1-blasst"),
}

FORMAT_STEADY_BPW = {
    ("torch-sdpa", "fp16"): 16.000,
    ("torch-sdpa", "bf16"): 16.000,
    ("torch-sdpa", "fp32"): 32.000,
    ("kvcache", "fp16"): 16.000,
    ("kvcache", "q8_0"): 8.500,
    ("kvcache", "q4_0"): 4.500,
    ("lut-kv", "exact"): 3.375,
    ("lut-kv", "blasst"): 3.375,
    ("lut-kv", "nf1-exact"): 2.875,
    ("lut-kv", "nf1-blasst"): 2.875,
}


def grouped_inputs(q, k, v, dtype):
    # Single-query GQA: the four query heads sharing each KV head are four
    # independent rows. SDPA can consume this layout without replicating KV.
    heads, dim = k.shape[1:]
    return (q.to(dtype).reshape(1, heads, -1, dim),
            k.to(dtype).transpose(0, 1).unsqueeze(0).contiguous(),
            v.to(dtype).transpose(0, 1).unsqueeze(0).contiguous())


def prepare_decode(backend, fmt, q, k, v, cpuinfer, threads):
    length, kv_heads, dim = k.shape
    q_heads = q.shape[1]
    if backend == "torch-sdpa":
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[fmt]
        query, keys, values = grouped_inputs(q, k, v, dtype)

        def torch_forward():
            return torch.nn.functional.scaled_dot_product_attention(query, keys, values)

        return torch_forward

    if backend == "lut-kv":
        ext = kt_kernel_ext.lut_kv
        pages = (length + 127) // 128
        k_bits = 1 if fmt.startswith("nf1-") else 2
        alpha = 1.0 if fmt.endswith("blasst") else 0.0
        config = ext.LUTKVConfig(1, q_heads, kv_heads, pages, alpha, 1, cpuinfer.backend_, 128, k_bits)
        cache = ext.TP_LUT_KV(config)
        dtype = ext.LUTKVDtype.FP16 if q.dtype == torch.float16 else ext.LUTKVDtype.BF16
        table = torch.arange(pages, dtype=torch.int32)
        out = torch.empty_like(q)
        _, k_cal, _ = build_realistic_layer_kv(512, q_heads, kv_heads, 1, q.dtype, seed=456)
        cache.calibrate_layer(0, k_cal.data_ptr(), 512, dtype)
        cache.append_kv(0, k.data_ptr(), v.data_ptr(), length, table.data_ptr(), 0, dtype)

        def lut_forward():
            cache.forward(0, q.data_ptr(), out.data_ptr(), 0, 1, table.data_ptr(), length,
                          1.0 / math.sqrt(dim), alpha, dtype)
            return out

        return lut_forward

    ext = kt_kernel_ext.kvcache
    pages = (length + 127) // 128
    config = ext.KVCacheConfig(1, kv_heads, q_heads, dim, 128, 1, ext.AnchorType.DYNAMIC,
                               getattr(ext.ggml_type, fmt.upper()), ext.RetrievalType.LAYER,
                               1, 1, 0, pages, 1, threads)
    cache = ext.KVCache(config)
    table = torch.arange(pages, dtype=torch.int32)
    empty_len = torch.tensor([0], dtype=torch.int32)
    seq_len = torch.tensor([length], dtype=torch.int32)
    query = q.half()
    out = torch.empty_like(query)
    lse = torch.empty((1, q_heads), dtype=torch.float32)
    # The bulk loader addresses a dense [page_count * page_size, heads, dim] buffer.
    keys = torch.zeros((pages * 128, kv_heads, dim), dtype=torch.float16)
    values = torch.zeros_like(keys)
    keys[:length].copy_(k)
    values[:length].copy_(v)
    cache.get_and_update_kvcache_fp16(keys.data_ptr(), values.data_ptr(), 0, table.data_ptr(),
                                     1, pages, empty_len.data_ptr(), pages * 128, cpuinfer.backend_)
    del keys, values

    def native_forward():
        cache.attn(query.data_ptr(), out.data_ptr(), lse.data_ptr(), 0, 0, 1, 1, pages,
                   table.data_ptr(), seq_len.data_ptr(), -1, -1, -1, cpuinfer.backend_)
        return out

    return native_forward


@torch.inference_mode()
def compare_decode(backends, lengths, threads, warmup, iterations, json_out, io_dtype):
    # Legacy KVCache uses only the first subpool. Give both KT kernels the
    # same single NUMA pool with the full requested worker count.
    os.environ.setdefault("KT_WORKER_SPIN_US", "0")
    torch.set_num_threads(threads)
    print(f"CPU decode | batch=1 | Q/KV heads=32/8 | dim=128 | threads={threads} | "
          f"single layer | warmup={warmup}, iterations={iterations} | median wall time | "
          f"KT_WORKER_SPIN_US={os.environ['KT_WORKER_SPIN_US']}")
    print(f"{'L':>6}  {'backend':<11} {'format':<11} {'bpw':>6} {'us':>10} {'cosine':>9} {'rel-L2':>9}")
    rows = []
    for length in lengths:
        q, k, v = build_realistic_layer_kv(length, 32, 8, 1, torch.bfloat16, seed=123)
        # Use values exactly representable in both BF16 and FP16, including
        # tiny values near the FP16 subnormal boundary.
        q, k, v = (x.half().to(io_dtype) for x in (q, k, v))
        query, keys, values = grouped_inputs(q, k, v, torch.float32)
        weights = ((query @ keys.transpose(-1, -2)) / math.sqrt(k.shape[-1])).softmax(dim=-1)
        reference = (weights @ values).flatten()
        del keys, values, weights
        pool = None
        for backend, formats in backends.items():
            if backend != "torch-sdpa" and pool is None:
                pool = kt_kernel_ext.CPUInfer(make_pool_config(threads, single_node=True))
            for fmt in formats:
                run = prepare_decode(backend, fmt, q, k, v, pool, threads)
                for _ in range(warmup):
                    run()
                samples = []
                for _ in range(iterations):
                    start = time.perf_counter_ns()
                    output = run()
                    samples.append((time.perf_counter_ns() - start) / 1000)
                actual = output.float().flatten()
                cosine = torch.nn.functional.cosine_similarity(actual, reference, dim=0).item()
                rel_l2 = ((actual - reference).norm() / reference.norm()).item()
                if not math.isfinite(rel_l2) or actual.norm().item() == 0:
                    raise RuntimeError(f"Invalid {backend}/{fmt} output at length {length}")
                latency = median(samples)
                bpw = FORMAT_STEADY_BPW[(backend, fmt)]
                rows.append(dict(backend=backend, format=fmt, bpw=bpw, kv_len=length, median_us=latency,
                                 cosine=cosine, rel_l2=rel_l2))
                print(f"{length:6}  {backend:<11} {fmt:<11} {bpw:6.3f} {latency:10.2f} {cosine:9.6f} {rel_l2:9.5f}")
                del run
        del pool
    if json_out:
        path = Path(json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(threads=threads, seed=123, warmup=warmup, iterations=iterations, cpu_affinity=_available_cpus(),
                    kt_worker_spin_us=os.environ["KT_WORKER_SPIN_US"], omp_wait_policy=os.environ.get("OMP_WAIT_POLICY"),
                    torch_version=str(torch.__version__), io_dtype=str(io_dtype), q_heads=32, kv_heads=8,
                    head_dim=128, q_len=1, rows=rows, **extension_info())
        path.write_text(json.dumps(meta, indent=2))


@torch.inference_mode()
def bench_wrapper_prefill(
    lengths, history, threads, dtype, device, alpha, warmup, iterations, json_out, k_bits: int = 2
):
    from lut_kv import KTLutKVCache

    os.environ.setdefault("KT_WORKER_SPIN_US", "0")
    torch.set_num_threads(threads)
    pool = kt_kernel_ext.CPUInfer(make_pool_config(threads, single_node=True))
    hq, hk, d = 32, 8, 128
    scale = 1 / math.sqrt(d)
    rows = []
    print(f"LUT-KV wrapper prefill | k_bits={k_bits} | device={device} | Q/KV heads={hq}/{hk} | {dtype} | "
          f"KT workers={threads} | history={history} | a={alpha} | single layer")
    for length in lengths:
        q, k, v = build_realistic_layer_kv(history + length, hq, hk, length, dtype, seed=123)
        cache = KTLutKVCache(1, hq, hk, max_seq_len=history + length, blasst_a=alpha, cpuinfer=pool, k_bits=k_bits)
        # Fixed calibration for every sample, independent of the future prompt.
        _, k_cal, _ = build_realistic_layer_kv(256, hq, hk, 64, dtype, seed=456)
        cache.calibrate_layer(0, k_cal)
        query, keys, values = (x.to(device).transpose(0, 1).unsqueeze(0)
                               for x in (q, k[history:], v[history:]))
        samples = []
        for i in range(warmup + iterations):
            cache.reset()
            if history:
                # Materialize the same prefix outside each sample. update() reserves its
                # page table; the benchmark needs its K/V but no prior attention outputs.
                hist_k, hist_v = (x[:history].transpose(0, 1).unsqueeze(0) for x in (k, v))
                cache.update(hist_k, hist_v, 0)
                cache._run_append_kv(0, k[:history], v[:history], kv_len_before=0)
                cache.crop(history)  # Discard the pending HF attention step for this prefix.
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter_ns()
            new_k, new_v = cache.update(keys, values, 0)
            out = cache.attention_forward(0, query, new_k, new_v, attention_mask=None, scale=scale)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter_ns() - start) / 1e6
            if cache.get_seq_length() != history + length or cache.op.get_layer_kv_len(0) != history + length:
                raise RuntimeError("Wrapper and native cache must both include the appended chunk")
            if i >= warmup:
                samples.append(elapsed_ms)

        # Check actual token/head layout, visibility and scale against full-history FP32
        # attention at the first, middle and last new queries. Avoid an L x L reference.
        positions = sorted({0, length // 2, length - 1})
        refs = []
        for pos in positions:
            visible = history + pos + 1
            scores = torch.einsum("hgd,thd->hgt", q[pos].float().reshape(hk, hq//hk, d), k[:visible].float())
            refs.append(torch.einsum("hgt,thd->hgd", (scores * scale).softmax(-1), v[:visible].float()).reshape(hq, d))
        ref = torch.stack(refs).flatten()
        if tuple(out.shape) != (1, length, hq, d) or not torch.isfinite(out).all().item():
            raise RuntimeError("Invalid prefill output")
        actual = out[0, positions].float().cpu().flatten()
        rel_l2 = ((actual - ref).norm() / ref.norm()).item()
        cosine = torch.nn.functional.cosine_similarity(actual, ref, dim=0).item()
        ms = median(samples)
        rows.append(dict(history=history, q_len=length, median_ms=ms, sampled_positions=positions,
                         cosine=cosine, rel_l2=rel_l2, sample_ms=samples))
        print(f"history={history}  q_len={length}  median_ms={ms:.3f}  cosine={cosine:.6f}  rel_l2={rel_l2:.6f}")

    if json_out:
        path = Path(json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(
            phase="prefill", backend="lut-kv", k_bits=k_bits, steady_state_kv_bpw=(2.875 if k_bits == 1 else 3.375),
            threads=threads, device=device, io_dtype=str(dtype),
            blasst_a=alpha, seed=123, calibration_seed=456, warmup=warmup, iterations=iterations,
            q_heads=hq, kv_heads=hk, head_dim=d, cpu_affinity=_available_cpus(),
            torch_version=str(torch.__version__),
            scope="update + attention_forward including KV append; fixed calibration and prefix setup excluded",
            rows=rows, **extension_info(),
        )
        path.write_text(json.dumps(metadata, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description="CPU attention operator benchmark", allow_abbrev=False)
    parser.add_argument("--backend", choices=("all", *FORMATS), default="kvcache",
                        help="all compares full-history decode on identical inputs")
    parser.add_argument("--dtype", help="KVCache: fp16/q4_0/q8_0. Torch: fp16/bf16/fp32. Ignored by LUT-KV.")
    parser.add_argument("--threads", type=int,
                        help="Comparison workers on one NUMA node (default 1); standalone LUT-KV uses up to 24 available CPUs")
    parser.add_argument("--scaling", action="store_true", help="Include the standalone LUT-KV scaling sweep")
    parser.add_argument("--json-out", default="")
    parser.add_argument("--lengths", type=int, nargs="+", help="Decode history lengths, or new prompt lengths for --phase prefill (tokens)")
    parser.add_argument("--iterations", type=int, help="Timed calls per comparison (default 30)")
    parser.add_argument("--warmup", type=int, help="Untimed calls per comparison (default 5)")
    parser.add_argument("--phase", choices=("decode", "prefill"), default="decode",
                        help="prefill measures a complete LUT-KV wrapper call including KV append")
    parser.add_argument("--io-dtype", choices=("fp16", "bf16"),
                        help="LUT input/output dtype (matched decode default bf16; wrapper prefill default fp16)")
    parser.add_argument("--history-length", type=int, default=0, help="Prepared history length for wrapper prefill")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Compute device for wrapper prefill")
    parser.add_argument("--blasst-a", type=float, default=0.0, help="LUT history pruning threshold for wrapper prefill")
    parser.add_argument("--k-bits", type=int, choices=(1, 2), default=None,
                        help="LUT-KV K-cache bitwidth: 1 (NF1-IP, 2.875 bpw) or 2 (NF2-IP, 3.375 bpw)")
    args = parser.parse_args(argv)
    if (args.threads is not None and args.threads < 1) or (args.lengths and min(args.lengths) < 1):
        parser.error("threads and lengths must be positive")
    if args.threads is not None and args.threads > len(_available_cpus()):
        parser.error("--threads exceeds the CPUs available to this process")
    if args.phase == "prefill":
        if args.backend != "lut-kv" or args.scaling or args.dtype is not None:
            parser.error("wrapper prefill uses --backend lut-kv; specify its I/O type with --io-dtype")
        if args.history_length < 0 or not math.isfinite(args.blasst_a) or args.blasst_a < 0:
            parser.error("history length and pruning threshold must be non-negative and finite")
        if ((args.lengths and min(args.lengths) <= 1)
                or (args.iterations is not None and args.iterations < 1)
                or (args.warmup is not None and args.warmup < 0)):
            parser.error("prefill needs at least two new tokens, positive iterations and non-negative warmup")
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("--device cuda needs a CUDA-enabled PyTorch and device")
        bench_wrapper_prefill(args.lengths or [128, 512, 1024], args.history_length, args.threads or 1,
                              torch.bfloat16 if args.io_dtype == "bf16" else torch.float16, args.device,
                              args.blasst_a, 1 if args.warmup is None else args.warmup,
                              5 if args.iterations is None else args.iterations, args.json_out,
                              k_bits=(2 if args.k_bits is None else args.k_bits))
        return
    if args.device != "cpu" or args.history_length != 0 or args.blasst_a != 0:
        parser.error("--device cuda, --history-length and --blasst-a apply to wrapper prefill")
    if args.backend == "lut-kv" and args.lengths is None and args.iterations is None and args.warmup is None and args.io_dtype is None:
        default_cap = 6 if sys.platform == "darwin" else 24
        t_val = args.threads or min(default_cap, len(_available_cpus()))
        if args.k_bits is None:
            bench_lut_kv(t_val, args.scaling, args.json_out)
        else:
            bench_lut_kv(t_val, args.scaling, args.json_out, k_bits=args.k_bits)
        return
    if args.scaling:
        parser.error("--scaling applies to the standalone LUT-KV sweep")
    if args.k_bits is not None and args.backend not in ("lut-kv", "all"):
        parser.error("--k-bits applies to lut-kv")
    iterations = 30 if args.iterations is None else args.iterations
    warmup = 5 if args.warmup is None else args.warmup
    if iterations < 1 or warmup < 0:
        parser.error("iterations must be positive and warmup non-negative")
    if args.backend == "all":
        if args.dtype is not None:
            parser.error("--backend all measures every listed format; select a backend to filter --dtype")
        backends = dict(FORMATS)
        if args.k_bits == 1:
            backends["lut-kv"] = ("nf1-exact", "nf1-blasst")
        elif args.k_bits == 2:
            backends["lut-kv"] = ("exact", "blasst")
    elif args.backend == "lut-kv":
        if args.k_bits == 1:
            backends = {"lut-kv": ("nf1-exact", "nf1-blasst")}
        elif args.k_bits == 2:
            backends = {"lut-kv": ("exact", "blasst")}
        else:
            backends = {"lut-kv": FORMATS["lut-kv"]}
    else:
        fmt = (args.dtype or "fp16").lower()
        if fmt not in FORMATS[args.backend]:
            parser.error(f"{args.backend} supports: {', '.join(FORMATS[args.backend])}")
        backends = {args.backend: (fmt,)}
    compare_decode(backends, args.lengths or [1024, 4096, 16384], args.threads or 1, warmup, iterations, args.json_out,
                   torch.float16 if args.io_dtype == "fp16" else torch.bfloat16)


if __name__ == "__main__":
    main()
