#!/usr/bin/env python3
# coding=utf-8
"""Multi-core benchmark for KT-Kernel LUT-KV Attention (`kt_kernel_ext.lut_kv`).

Measures:
  1. Decode (`q_len=1`): Llama-3.1-8B & 70B @ L_kv=4K & 16K
     - Warm L3 (1 layer) vs Cold DRAM (multi-layer rotating working set > 2x L3)
     - Exact (`blasst_a=0.0`) vs BLASST (`blasst_a=1.0`)
     - Split-KV OFF vs ON (Page-0 Seeded Split-KV)
     - Direct `.forward()` vs async `CPUInfer.submit(forward_task) + sync()`
     - Multi-core scaling sweep (`T = 1, 4, 8, 12, 16, 24`)
  2. Chunked Prefill (`q_len=64`, `L_hist=16K`): Llama-3.1-8B Exact & BLASST scaling
  3. KV Pack (`append_kv`): Bulk 4K/16K pack (FP32 & BF16) + 1-token Decode append
"""

import argparse
import json
import math
import os
import sys
import time

os.environ["BLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
BUILD_DIR = os.path.join(KT_ROOT, "build")
if BUILD_DIR not in sys.path:
    sys.path.insert(0, BUILD_DIR)
if KT_ROOT not in sys.path:
    sys.path.insert(0, KT_ROOT)

import torch

try:
    import kt_kernel_ext
except ImportError:
    from kt_kernel import kt_kernel_ext

lut_kv = kt_kernel_ext.lut_kv


def make_pool_config(total_threads: int):
    cfg = kt_kernel_ext.WorkerPoolConfig()
    if total_threads == 1:
        cfg.subpool_count = 1
        cfg.subpool_numa_map = [0]
        cfg.subpool_thread_count = [1]
    elif total_threads % 2 == 0:
        cfg.subpool_count = 2
        cfg.subpool_numa_map = [0, 1]
        cfg.subpool_thread_count = [total_threads // 2, total_threads // 2]
    else:
        cfg.subpool_count = 1
        cfg.subpool_numa_map = [0]
        cfg.subpool_thread_count = [total_threads]
    return cfg


def build_realistic_layer_kv(kv_len: int, q_head_num: int, kv_head_num: int, q_len: int, dtype: torch.dtype, seed: int = 42):
    """Build synthetic post-RoPE Q/K/V matching `bench_mha_multicore.c` (~68-74% BLASST skip at a=1.0)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    d = 128
    gqa = q_head_num // kv_head_num

    sink_dir = torch.randn((kv_head_num, d), generator=g, dtype=torch.float32)
    needle_dir = torch.randn((kv_head_num, d), generator=g, dtype=torch.float32)
    topic_dir = torch.randn((kv_head_num, d), generator=g, dtype=torch.float32)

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

    recent_start = max(1, kv_len - 64)
    base_k[recent_start:] = (
        0.45 * torch.randn((kv_len - recent_start, kv_head_num, d), generator=g, dtype=torch.float32)
        + 0.65 * topic_dir.unsqueeze(0)
    )

    k = base_k
    outlier_ch = [0, 7, 41, 96]
    k[:, :, outlier_ch] += 4.5 * torch.randn((kv_len, kv_head_num, len(outlier_ch)), generator=g, dtype=torch.float32)

    return q.to(dtype).contiguous(), k.to(dtype).contiguous(), v.to(dtype).contiguous()


def choose_cold_layers(kv_head_num: int, kv_len: int, target_bytes: int = 160 * 1024 * 1024):
    """Choose enough layers so total compressed KV pool exceeds 2x dual-socket L3 (72 MiB)."""
    per_layer = kv_head_num * (kv_len // 64) * (2560 + 4352)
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
    dtype_name: str = "FP32",
    warmup: int = 20,
    iters: int = 120,
):
    td = {"FP32": torch.float32, "FP16": torch.float16, "BF16": torch.bfloat16}[dtype_name]
    kt_dt = {"FP32": lut_kv.LUTKVDtype.FP32, "FP16": lut_kv.LUTKVDtype.FP16, "BF16": lut_kv.LUTKVDtype.BF16}[dtype_name]
    max_pages = (kv_len + 63) // 64
    scale = 1.0 / math.sqrt(128.0)

    cfg = lut_kv.LUTKVConfig(layer_num, q_head_num, kv_head_num, max_pages, 4, blasst_a, enable_split_kv, cpuinfer.backend_)
    op = lut_kv.TP_LUT_KV(cfg)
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
    dtype_name: str = "FP32",
    warmup: int = 3,
    iters: int = 12,
):
    td = {"FP32": torch.float32, "FP16": torch.float16, "BF16": torch.bfloat16}[dtype_name]
    kt_dt = {"FP32": lut_kv.LUTKVDtype.FP32, "FP16": lut_kv.LUTKVDtype.FP16, "BF16": lut_kv.LUTKVDtype.BF16}[dtype_name]
    max_pages = (kv_len + 63) // 64
    scale = 1.0 / math.sqrt(128.0)

    cfg = lut_kv.LUTKVConfig(layer_num, q_head_num, kv_head_num, max_pages, 4, blasst_a, 1, cpuinfer.backend_)
    op = lut_kv.TP_LUT_KV(cfg)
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


def bench_pack_case(cpuinfer, q_head_num: int, kv_head_num: int, kv_len: int, dtype_name: str = "FP32", warmup: int = 3, iters: int = 15):
    td = {"FP32": torch.float32, "FP16": torch.float16, "BF16": torch.bfloat16}[dtype_name]
    kt_dt = {"FP32": lut_kv.LUTKVDtype.FP32, "FP16": lut_kv.LUTKVDtype.FP16, "BF16": lut_kv.LUTKVDtype.BF16}[dtype_name]
    max_pages = (kv_len + 63) // 64 + 1
    cfg = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, max_pages, 4, 0.0, 1, cpuinfer.backend_)
    op = lut_kv.TP_LUT_KV(cfg)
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

    # Single-token decode append timing (63 non-sealing + 1 sealing = 1 full cycle of 64 tokens)
    k1 = k[:1].contiguous()
    v1 = v[:1].contiguous()
    non_seal_us = []
    seal_us = []
    for _ in range(5):
        op.reset_layer(0)
        for pos in range(64):
            t0 = time.perf_counter_ns()
            op.append_kv(0, k1.data_ptr(), v1.data_ptr(), 1, page_table.data_ptr(), pos, kt_dt)
            t1 = time.perf_counter_ns()
            us = (t1 - t0) / 1000.0
            if pos == 63:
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


def main():
    parser = argparse.ArgumentParser(description="KT-Kernel LUT-KV Attention Benchmark")
    parser.add_argument("--threads", type=int, default=24, help="Max physical cores (default: 24)")
    parser.add_argument("--dtype", choices=["FP32", "FP16", "BF16"], default="FP32")
    parser.add_argument("--scaling", action="store_true", help="Also run thread scaling sweep (T=1,4,8,12,16,24)")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to dump JSON results")
    args = parser.parse_args()

    results = {"threads": args.threads, "dtype": args.dtype, "decode": [], "prefill": [], "pack": [], "scaling": []}

    print("=" * 98)
    print(f"KT-Kernel LUT-KV Attention Benchmark | Threads={args.threads} (2x{args.threads // 2} NUMA) | I/O={args.dtype}")
    print("=" * 98)

    cpuinfer = kt_kernel_ext.CPUInfer(make_pool_config(args.threads))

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
        cold_layers = choose_cold_layers(hk, l_kv)
        for mode_name, ba in [("Exact", 0.0), ("BLASST", 1.0)]:
            for split_flag in (0, 1):
                for call_name, use_async in [("sync", False), ("async", True)]:
                    # Only test async with split=1 to keep runtime tight while still measuring submit overhead
                    if use_async and split_flag == 0:
                        continue
                    w = bench_decode_case(cpuinfer, hq, hk, l_kv, 1, ba, split_flag, use_async, args.dtype)
                    c = bench_decode_case(cpuinfer, hq, hk, l_kv, cold_layers, ba, split_flag, use_async, args.dtype)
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

    # 2. Chunked Prefill (Llama-3.1-8B, L_hist=16K, q_len=64)
    print("\n[2] Chunked Prefill (Llama-3.1-8B, L_hist=16384, q_len=64)")
    print(f"{'Mode':<8} {'Call':<7} | {'Warm (ms)':>10} {'Cold (ms)':>10} {'Cold Q-tok/s':>13}")
    print("-" * 58)
    cold_layers_16k = choose_cold_layers(8, 16384)
    for mode_name, ba in [("Exact", 0.0), ("BLASST", 1.0)]:
        for call_name, use_async in [("sync", False), ("async", True)]:
            w = bench_prefill_case(cpuinfer, 32, 8, 16384, 64, 1, ba, use_async, args.dtype)
            c = bench_prefill_case(cpuinfer, 32, 8, 16384, 64, cold_layers_16k, ba, use_async, args.dtype)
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
    for dt in ("FP32", "BF16"):
        for l_kv in (4096, 16384):
            p = bench_pack_case(cpuinfer, 32, 8, l_kv, dt)
            print(
                f"{l_kv:>6} {dt:<6} | {p['bulk_median_ms']:>10.2f} {p['bulk_ktok_per_s']:>9.1f} ktok/s "
                f"{p['decode_nonseal_us']:>11.1f} {p['decode_seal64_us']:>13.1f}"
            )
            results["pack"].append({"kv_len": l_kv, "dtype": dt, **p})

    del cpuinfer

    # 4. Optional Thread Scaling Sweep
    if args.scaling:
        print("\n[4] Multi-Core Scaling Sweep (Llama-3.1-8B, L_kv=16384, Split-KV=1, sync)")
        print(
            f"{'T':>3} | {'Dec Ex W(us)':>12} {'Dec Ex C(us)':>12} {'Dec BL W(us)':>12} {'Dec BL C(us)':>12} | "
            f"{'Pre64 Ex(ms)':>12} {'Pre64 BL(ms)':>12}"
        )
        print("-" * 88)
        thread_list = [t for t in (1, 4, 8, 12, 16, 24) if t <= args.threads]
        for t in thread_list:
            ci_t = kt_kernel_ext.CPUInfer(make_pool_config(t))
            w_ex = bench_decode_case(ci_t, 32, 8, 16384, 1, 0.0, 1, False, args.dtype, warmup=10, iters=60)
            c_ex = bench_decode_case(ci_t, 32, 8, 16384, cold_layers_16k, 0.0, 1, False, args.dtype, warmup=10, iters=60)
            w_bl = bench_decode_case(ci_t, 32, 8, 16384, 1, 1.0, 1, False, args.dtype, warmup=10, iters=60)
            c_bl = bench_decode_case(ci_t, 32, 8, 16384, cold_layers_16k, 1.0, 1, False, args.dtype, warmup=10, iters=60)
            p_ex = bench_prefill_case(ci_t, 32, 8, 16384, 64, 1, 0.0, False, args.dtype, warmup=2, iters=6)
            p_bl = bench_prefill_case(ci_t, 32, 8, 16384, 64, 1, 1.0, False, args.dtype, warmup=2, iters=6)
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

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved benchmark JSON to {args.json_out}")


if __name__ == "__main__":
    main()
