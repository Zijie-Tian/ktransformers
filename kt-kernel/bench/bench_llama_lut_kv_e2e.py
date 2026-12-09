#!/usr/bin/env python3
# coding=utf-8
"""End-to-end validation and Prefill/Decode throughput benchmark for Llama-3.1-8B-Instruct
with KT-Kernel LUT-KV Attention (`kt_kernel_ext.lut_kv`).

Modes:
  --mode verify : Coherent generation, logit fidelity, multi-turn / chunked prefill, and
                  4K & 8K Needle-in-a-Haystack Passkey Retrieval against BF16 baseline.
  --mode bench  : End-to-end Prefill tok/s and Decode tok/s across L_prompt = 512..16384:
                    1. Full-GPU BF16 SDPA (upper bound + GPU KV VRAM reference)
                    2. Hybrid GPU (Linear/MLP) + CPU BF16 SDPA Offload (24C baseline)
                    3. Hybrid GPU (Linear/MLP) + CPU KT LUT-KV Exact (24C, 3.38 bpw)
                    4. Hybrid GPU (Linear/MLP) + CPU KT LUT-KV BLASST a=1.0 (24C, 3.38 bpw)
                    5. Hybrid GPU (Linear/MLP) + CPU KT LUT-KV Chunked Prefill (chunk=512)
                    6. Optional Pure-CPU Llama-3.1-8B BF16 (24C) KT LUT-KV vs PyTorch SDPA
  --mode all    : Run both verify and bench.
"""

import argparse
import gc
import json
import math
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
BUILD_DIR = os.path.join(KT_ROOT, "build")
PY_DIR = os.path.join(KT_ROOT, "python")
for p in (BUILD_DIR, PY_DIR, KT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

try:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
except ImportError:
    ALL_MASK_ATTENTION_FUNCTIONS = None

import kt_kernel_ext
import lut_kv as kt_lut_kv


# ---------------------------------------------------------------------------
# Baseline 2: Apples-to-apples Hybrid GPU-Linear + CPU BF16 SDPA KV-Offload
# ---------------------------------------------------------------------------
_ACTIVE_CPU_BF16_CACHE = threading.local()


class CpuBF16OffloadCache(Cache):
    """Uncompressed BF16 KV cache resident in CPU RAM with pinned staging & 24-thread CPU SDPA."""

    def __init__(self, layer_num: int, q_head_num: int, kv_head_num: int, max_seq_len: int, dtype: torch.dtype):
        super().__init__(layers=[])
        self.layer_num = layer_num
        self.q_head_num = q_head_num
        self.kv_head_num = kv_head_num
        self.head_dim = 128
        self.max_seq_len = max_seq_len
        self.dtype = dtype
        self.k_bufs = [
            torch.empty((1, kv_head_num, max_seq_len, 128), dtype=dtype, device="cpu") for _ in range(layer_num)
        ]
        self.v_bufs = [
            torch.empty((1, kv_head_num, max_seq_len, 128), dtype=dtype, device="cpu") for _ in range(layer_num)
        ]
        self._lens = [0] * layer_num
        self._pending: Dict[int, Tuple[int, int]] = {}
        pin = torch.cuda.is_available()
        self._qkv_stage = torch.empty((q_head_num + 2 * kv_head_num, 128), dtype=dtype, pin_memory=pin)
        self._out_stage = torch.empty((q_head_num, 128), dtype=dtype, pin_memory=pin)
        self.decode_attn_s = 0.0
        self.decode_xfer_s = 0.0
        self.prefill_copy_s = 0.0

    def __len__(self) -> int:
        return self.layer_num

    @property
    def is_initialized(self) -> bool:
        return any(l > 0 for l in self._lens)

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_sliding(self) -> List[bool]:
        return [False] * self.layer_num

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._lens[layer_idx] if 0 <= layer_idx < self.layer_num else 0

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return self.max_seq_len

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> Tuple[int, int]:
        return self.get_seq_length(layer_idx) + int(cache_position.shape[0]), 0

    def reset(self) -> None:
        self._lens = [0] * self.layer_num
        self._pending.clear()
        self.decode_attn_s = 0.0
        self.decode_xfer_s = 0.0
        self.prefill_copy_s = 0.0

    def active_kv_bytes(self) -> int:
        return sum(2 * self.kv_head_num * l * 128 * self.dtype.itemsize for l in self._lens)

    def update(self, key_states, value_states, layer_idx: int, cache_kwargs=None):
        q_len = int(key_states.shape[2])
        kv_before = self._lens[layer_idx]
        self._pending[layer_idx] = (kv_before, q_len)
        self._lens[layer_idx] = kv_before + q_len
        _ACTIVE_CPU_BF16_CACHE.cache = self
        return key_states, value_states

    def attention_forward(self, layer_idx: int, query, key, value, attention_mask, scale: float):
        kv_before, q_len = self._pending.pop(layer_idx)
        device = query.device
        is_cuda = device.type == "cuda"
        n_rep = self.q_head_num // self.kv_head_num

        if q_len == 1:
            t0 = time.perf_counter()
            if is_cuda:
                qkv_gpu = torch.cat((query[0, :, 0, :], key[0, :, 0, :], value[0, :, 0, :]), dim=0)
                self._qkv_stage.copy_(qkv_gpu, non_blocking=False)
                q_c = self._qkv_stage[: self.q_head_num].view(1, self.q_head_num, 1, 128)
                k_c = self._qkv_stage[self.q_head_num : self.q_head_num + self.kv_head_num]
                v_c = self._qkv_stage[self.q_head_num + self.kv_head_num :]
            else:
                q_c = query
                k_c = key[0, :, 0, :]
                v_c = value[0, :, 0, :]
            t1 = time.perf_counter()

            self.k_bufs[layer_idx][0, :, kv_before, :].copy_(k_c)
            self.v_bufs[layer_idx][0, :, kv_before, :].copy_(v_c)
            kv_len = kv_before + 1
            # Compute in FP32 on x86 CPU (AVX-512 FP32 SDPA is ~10x faster than emulated CPU FP16 SDPA)
            k_full = kt_lut_kv._repeat_kv(self.k_bufs[layer_idx][:, :, :kv_len, :].float(), n_rep)
            v_full = kt_lut_kv._repeat_kv(self.v_bufs[layer_idx][:, :, :kv_len, :].float(), n_rep)
            out_cpu = F.scaled_dot_product_attention(q_c.float(), k_full, v_full, scale=scale, is_causal=False).to(
                self.dtype
            )
            t2 = time.perf_counter()

            if is_cuda:
                self._out_stage.copy_(out_cpu[0, :, 0, :])
                out_dev = self._out_stage.to(device=device, non_blocking=False).view(1, 1, self.q_head_num, 128)
            else:
                out_dev = out_cpu.transpose(1, 2).contiguous()
            t3 = time.perf_counter()
            self.decode_xfer_s += (t1 - t0) + (t3 - t2)
            self.decode_attn_s += t2 - t1
            return out_dev

        # Prefill: exact causal SDPA on compute device + copy KV to CPU buffer
        # Note: supports chunked prefill if kv_before > 0 by running exact attention over CPU history
        if kv_before == 0:
            k_rep = kt_lut_kv._repeat_kv(key, n_rep)
            v_rep = kt_lut_kv._repeat_kv(value, n_rep)
            attn_out = F.scaled_dot_product_attention(query, k_rep, v_rep, scale=scale, is_causal=True)
            t0 = time.perf_counter()
            self.k_bufs[layer_idx][:, :, :q_len, :].copy_(key, non_blocking=False)
            self.v_bufs[layer_idx][:, :, :q_len, :].copy_(value, non_blocking=False)
            self.prefill_copy_s += time.perf_counter() - t0
            return attn_out.transpose(1, 2).contiguous()

        t0 = time.perf_counter()
        self.k_bufs[layer_idx][:, :, kv_before : kv_before + q_len, :].copy_(key, non_blocking=False)
        self.v_bufs[layer_idx][:, :, kv_before : kv_before + q_len, :].copy_(value, non_blocking=False)
        self.prefill_copy_s += time.perf_counter() - t0
        kv_len = kv_before + q_len
        q_cpu = query.cpu().float()
        k_full = kt_lut_kv._repeat_kv(self.k_bufs[layer_idx][:, :, :kv_len, :].float(), n_rep)
        v_full = kt_lut_kv._repeat_kv(self.v_bufs[layer_idx][:, :, :kv_len, :].float(), n_rep)
        # Build causal mask for chunk [kv_before..kv_len) attending to [0..kv_len)
        row_pos = torch.arange(kv_before, kv_len).unsqueeze(1)
        col_pos = torch.arange(kv_len).unsqueeze(0)
        cmask = col_pos <= row_pos
        out_cpu = F.scaled_dot_product_attention(q_cpu, k_full, v_full, attn_mask=cmask, scale=scale, is_causal=False)
        return out_cpu.to(device=device, dtype=self.dtype).transpose(1, 2).contiguous()


def _cpu_bf16_offload_attn_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    cache = getattr(_ACTIVE_CPU_BF16_CACHE, "cache", None)
    _ACTIVE_CPU_BF16_CACHE.cache = None
    scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(float(query.shape[-1])))
    return cache.attention_forward(module.layer_idx, query, key, value, attention_mask, scale), None


ALL_ATTENTION_FUNCTIONS["cpu_bf16_offload"] = _cpu_bf16_offload_attn_forward
if ALL_MASK_ATTENTION_FUNCTIONS is not None and "sdpa" in ALL_MASK_ATTENTION_FUNCTIONS:
    ALL_MASK_ATTENTION_FUNCTIONS["cpu_bf16_offload"] = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def select_best_cuda_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    import subprocess

    utils: Dict[int, int] = {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2:
                utils[int(parts[0])] = int(parts[1])
    except Exception:
        pass

    best_idx = 0
    best_score = (-1, -1, -1)
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        free_b, _ = torch.cuda.mem_get_info(i)
        is_idle = 1 if utils.get(i, 0) < 20 else 0
        is_a100 = 1 if ("A100" in name or "H100" in name or "H200" in name) else 0
        score = (is_idle, is_a100, free_b)
        if score > best_score:
            best_score = score
            best_idx = i
    return f"cuda:{best_idx}"


def device_supports_native_bf16(device: str) -> bool:
    if device == "cpu":
        return True
    idx = int(device.split(":")[1]) if ":" in device else 0
    major, _ = torch.cuda.get_device_capability(idx)
    return major >= 8


def set_attn_impl(model, impl_name: str) -> None:
    model.config._attn_implementation = impl_name
    model.model.config._attn_implementation = impl_name


def make_passkey_prompt(tokenizer, target_tokens: int, passkey: str = "739241", depth_ratio: float = 0.5) -> torch.Tensor:
    header = (
        "There is an important info hidden inside a lot of irrelevant text. "
        "Find it and memorize it. I will quiz you about the important information there.\n\n"
    )
    filler = (
        "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
        "A quiet wind moves across the valley while distant clouds drift steadily toward the eastern hills. "
    )
    needle = f"\nThe pass key is {passkey}. Remember it. {passkey} is the pass key.\n"
    footer = "\nWhat is the pass key? The pass key is"

    h_ids = tokenizer.encode(header, add_special_tokens=True)
    f_ids = tokenizer.encode(filler, add_special_tokens=False)
    n_ids = tokenizer.encode(needle, add_special_tokens=False)
    q_ids = tokenizer.encode(footer, add_special_tokens=False)

    avail = max(64, target_tokens - len(h_ids) - len(n_ids) - len(q_ids))
    n_before = int(avail * depth_ratio)
    n_after = avail - n_before

    def repeat_to(ids: List[int], length: int) -> List[int]:
        if length <= 0:
            return []
        reps = (length + len(ids) - 1) // len(ids)
        return (ids * reps)[:length]

    full_ids = h_ids + repeat_to(f_ids, n_before) + n_ids + repeat_to(f_ids, n_after) + q_ids
    return torch.tensor([full_ids[:target_tokens]], dtype=torch.long)


def run_prefill_and_decode(
    model,
    input_ids: torch.Tensor,
    cache,
    n_decode: int,
    chunk_size: int = 0,
    sync_cuda: bool = True,
) -> Tuple[List[int], float, float, torch.Tensor]:
    """Run Prefill (1-shot or chunked) + `n_decode` greedy steps, returning (tokens, prefill_s, decode_s, first_logits)."""
    device = input_ids.device
    seq_len = int(input_ids.shape[1])

    with torch.inference_mode():
        if sync_cuda and device.type == "cuda":
            torch.cuda.synchronize(device)
        t_pre0 = time.perf_counter()

        if chunk_size > 0 and chunk_size < seq_len:
            out = None
            for start in range(0, seq_len, chunk_size):
                chunk = input_ids[:, start : min(seq_len, start + chunk_size)]
                out = model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
            first_logits = out.logits[:, -1, :]
        else:
            out = model(input_ids=input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            first_logits = out.logits[:, -1, :]

        next_tok = torch.argmax(first_logits, dim=-1, keepdim=True)
        if sync_cuda and device.type == "cuda":
            torch.cuda.synchronize(device)
        t_pre1 = time.perf_counter()

        gen_tokens = [int(next_tok.item())]
        t_dec0 = time.perf_counter()
        cur_tok = next_tok
        for _ in range(n_decode - 1):
            out = model(input_ids=cur_tok, past_key_values=cache, use_cache=True)
            cur_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            gen_tokens.append(int(cur_tok.item()))
        if sync_cuda and device.type == "cuda":
            torch.cuda.synchronize(device)
        t_dec1 = time.perf_counter()

    return gen_tokens, (t_pre1 - t_pre0), (t_dec1 - t_dec0), first_logits.detach().float().cpu()


# ---------------------------------------------------------------------------
# Verification Suite
# ---------------------------------------------------------------------------
def run_verify(model, tokenizer, device: str, calib_path: str, cpuinfer, threads: int = 12) -> Dict[str, Any]:
    print("\n" + "=" * 92)
    print(f"[VERIFY] End-to-End Llama-3.1-8B-Instruct Accuracy & Passkey Retrieval ({device} + {threads}C CPU LUT-KV)")
    print("=" * 92)
    report: Dict[str, Any] = {}

    # 1. Coherent generation + logit cosine vs BF16 baseline (1-shot, BLASST, Chunked Prefill)
    prompt_text = (
        "Explain in clear technical detail how PagedAttention reduces KV-cache memory fragmentation "
        "during autoregressive large language model serving, and how key-value quantization further "
        "improves decode throughput on CPU-GPU heterogeneous systems.\n\nAnswer:"
    )
    prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    # Pad prompt slightly or repeat context so prompt crosses >128 tokens (2+ quantized pages)
    long_prompt_text = (
        "Background: Modern large language models rely on multi-head or grouped-query self-attention. "
        "During autoregressive decoding, each newly generated token must attend to all previously cached "
        "Key and Value vectors across all layers. As context lengths scale to 16K or 128K tokens, reading "
        "the KV cache from memory becomes the dominant latency bottleneck, especially when KV caches are "
        "offloaded to host DRAM on CPU-GPU heterogeneous servers.\n\n" + prompt_text
    )
    prompt_ids = tokenizer(long_prompt_text, return_tensors="pt").input_ids.to(device)
    prompt_len = int(prompt_ids.shape[1])

    set_attn_impl(model, "sdpa")
    ref_cache = DynamicCache()
    ref_toks, _, _, ref_logits0 = run_prefill_and_decode(model, prompt_ids, ref_cache, n_decode=48)
    ref_text = tokenizer.decode(ref_toks, skip_special_tokens=True)
    # Also compare decode step 1 logits directly by feeding ref_toks[0]
    with torch.inference_mode():
        ref_dec1_cache = DynamicCache()
        _ = model(prompt_ids, past_key_values=ref_dec1_cache, use_cache=True)
        ref_dec1_logits = model(
            torch.tensor([[ref_toks[0]]], device=device), past_key_values=ref_dec1_cache, use_cache=True
        ).logits[:, -1, :].float().cpu()
    del ref_cache, ref_dec1_cache

    print(f"\n[1] Coherent Generation Check (prompt_len={prompt_len}, n_decode=48):")
    print(f"  [BF16 Baseline] : {ref_text[:160].replace(chr(10), ' ')} ...")

    kt_lut_kv.enable_kt_lut_kv_attention(model)
    gen_checks = [
        ("KT Exact (1-shot)", 0.0, 0),
        ("KT BLASST a=1.0 (1-shot)", 1.0, 0),
        ("KT Exact (Chunked=64)", 0.0, 64),
    ]
    report["generation"] = []
    for label, blasst_a, chunk_sz in gen_checks:
        cache = kt_lut_kv.KTLutKVCache.from_model_config(
            model.config,
            max_seq_len=1024,
            blasst_a=blasst_a,
            enable_split_kv=1,
            cpuinfer=cpuinfer,
            calib_path=calib_path or None,
            auto_calibrate_on_prefill=not bool(calib_path),
            shuffle_page_pool=True,
        )
        toks, _, _, logits0 = run_prefill_and_decode(model, prompt_ids, cache, n_decode=48, chunk_size=chunk_sz)
        text = tokenizer.decode(toks, skip_special_tokens=True)
        cos0 = float(F.cosine_similarity(logits0.reshape(1, -1), ref_logits0.reshape(1, -1)).item())

        # Measure teacher-forced decode-step-1 logit cosine against BF16 oracle
        cache.reset()
        with torch.inference_mode():
            if chunk_sz > 0:
                for st in range(0, prompt_len, chunk_sz):
                    _ = model(prompt_ids[:, st : min(prompt_len, st + chunk_sz)], past_key_values=cache, use_cache=True)
            else:
                _ = model(prompt_ids, past_key_values=cache, use_cache=True)
            kt_dec1_logits = model(
                torch.tensor([[ref_toks[0]]], device=device), past_key_values=cache, use_cache=True
            ).logits[:, -1, :].float().cpu()
        cos_dec1 = float(F.cosine_similarity(kt_dec1_logits.reshape(1, -1), ref_dec1_logits.reshape(1, -1)).item())
        top64_idx = torch.topk(ref_dec1_logits.reshape(-1), k=64).indices
        cos_dec1_top64 = float(
            F.cosine_similarity(
                kt_dec1_logits.reshape(-1)[top64_idx].unsqueeze(0),
                ref_dec1_logits.reshape(-1)[top64_idx].unsqueeze(0),
            ).item()
        )
        top1_match = int(torch.argmax(kt_dec1_logits, dim=-1).item() == torch.argmax(ref_dec1_logits, dim=-1).item())
        prefix_match = 0
        for a, b in zip(toks, ref_toks):
            if a == b:
                prefix_match += 1
            else:
                break

        print(
            f"  [{label:<24}] prefill_cos={cos0:.6f}, dec1_cos={cos_dec1:.6f} (top64={cos_dec1_top64:.6f}), "
            f"dec1_top1={top1_match}, prefix_match={prefix_match}/48 | {text[:105].replace(chr(10), ' ')} ..."
        )
        min_cos = 0.92 if chunk_sz > 0 else 0.94
        assert cos_dec1 > min_cos and cos_dec1_top64 > 0.988, (
            f"{label} decode-1 logits cosine too low: full={cos_dec1}, top64={cos_dec1_top64}"
        )
        report["generation"].append(
            {
                "label": label,
                "prefill_cos": cos0,
                "dec1_cos": cos_dec1,
                "dec1_top64_cos": cos_dec1_top64,
                "dec1_top1_match": top1_match,
                "exact_prefix_match_48": prefix_match,
                "sample_text": text[:240],
            }
        )
        del cache

    # 2. Long-Context Passkey Retrieval (4K & 8K)
    print("\n[2] Long-Context Needle-in-a-Haystack Passkey Retrieval:")
    report["passkey"] = []
    passkey_cases = [
        (4096, "739241", "Exact 1-shot", 0.0, 0),
        (4096, "739241", "BLASST a=1.0", 1.0, 0),
        (4096, "739241", "Exact Chunked=512", 0.0, 512),
        (8192, "582914", "Exact 1-shot", 0.0, 0),
        (8192, "582914", "BLASST a=1.0", 1.0, 0),
    ]
    for l_ctx, key_str, label, blasst_a, chunk_sz in passkey_cases:
        p_ids = make_passkey_prompt(tokenizer, target_tokens=l_ctx, passkey=key_str, depth_ratio=0.5).to(device)
        cache = kt_lut_kv.KTLutKVCache.from_model_config(
            model.config,
            max_seq_len=l_ctx + 128,
            blasst_a=blasst_a,
            enable_split_kv=1,
            cpuinfer=cpuinfer,
            calib_path=calib_path or None,
            auto_calibrate_on_prefill=not bool(calib_path),
            shuffle_page_pool=True,
        )
        toks, pre_s, dec_s, _ = run_prefill_and_decode(model, p_ids, cache, n_decode=16, chunk_size=chunk_sz)
        ans = tokenizer.decode(toks, skip_special_tokens=True).strip()
        ok = key_str in ans
        print(
            f"  [L={l_ctx:4d} {label:<18}] pass={'PASS' if ok else 'FAIL'} | expected={key_str} | "
            f"got={ans[:40]!r} | bpw={cache.effective_bpw():.3f} | KV={cache.active_kv_bytes()/1048576:.1f} MiB "
            f"(pages={cache.page_manager.num_used_pages})"
        )
        assert ok, f"Passkey failed for L={l_ctx} {label}: got {ans!r}"
        report["passkey"].append(
            {
                "kv_len": l_ctx,
                "label": label,
                "passkey": key_str,
                "passed": ok,
                "output": ans[:80],
                "bpw": cache.effective_bpw(),
                "kv_mib": cache.active_kv_bytes() / 1048576.0,
            }
        )
        del cache

    print("\n[VERIFY] ALL REAL LLAMA-3.1-8B-INSTRUCT E2E ACCURACY & PASSKEY CHECKS PASSED!")
    return report


# ---------------------------------------------------------------------------
# Performance Benchmark Suite (End-to-End Prefill & Decode Token/s)
# ---------------------------------------------------------------------------
def run_bench(
    model,
    device: str,
    calib_path: str,
    cpuinfer,
    threads: int,
    lengths: List[int],
    n_decode: int,
    include_cpu_only: bool,
    model_path: str,
) -> Dict[str, Any]:
    print("\n" + "=" * 108)
    print(f"[BENCH] Real Llama-3.1-8B-Instruct End-to-End Prefill & Decode Throughput ({device} + {threads}C CPU LUT-KV)")
    print("=" * 108)
    results: Dict[str, Any] = {"device": device, "n_decode": n_decode, "hybrid": [], "chunked": [], "cpu_only": []}

    # Warm up CUDA allocator and kernels once
    warm_ids = torch.randint(100, 10000, (1, 128), device=device)
    set_attn_impl(model, "sdpa")
    _ = run_prefill_and_decode(model, warm_ids, DynamicCache(), n_decode=4)

    # Check free GPU headroom: on 16GB GPUs (e.g., V100 with 15.3GB Llama-8B weights),
    # chunk large prefills (>= 2048) to keep activation peak < 32 MiB and avoid OOM!
    free_gpu_mib = (torch.cuda.mem_get_info(device)[0] / 1048576.0) if device.startswith("cuda") else 1e9
    auto_chunk = 512 if free_gpu_mib < 2048.0 else 0
    if auto_chunk > 0:
        print(f"Note: GPU free headroom after model load is {free_gpu_mib:.0f} MiB -> using chunk_size={auto_chunk} for L >= 2048 to stay within VRAM.")

    print(
        f"\n{'L_prompt':>8} | {'Backend':<28} | {'Prefill':>10} {'(ms)':>7} | {'Decode':>9} {'(ms/t)':>7} | "
        f"{'Attn/Sync':>14} | {'CPU KV':>8} {'GPU KV':>8}"
    )
    print("-" * 108)

    for l_ctx in lengths:
        torch.manual_seed(42 + l_ctx)
        input_ids = torch.randint(100, 30000, (1, l_ctx), device=device)
        bf16_kv_mib = (32 * 2 * 8 * (l_ctx + n_decode) * 128 * 2) / 1048576.0
        eff_chunk = auto_chunk if (auto_chunk > 0 and l_ctx >= 2048) else 0

        # 1. Full-GPU FP16/BF16 SDPA (upper bound reference — catches OOM cleanly on 16GB GPUs!)
        set_attn_impl(model, "sdpa")
        gpu_cache = DynamicCache()
        try:
            _, pre_s, dec_s, _ = run_prefill_and_decode(model, input_ids, gpu_cache, n_decode=n_decode, chunk_size=eff_chunk)
            pre_tps = l_ctx / pre_s
            dec_tps = (n_decode - 1) / dec_s
            dec_ms = (dec_s / (n_decode - 1)) * 1e3
            print(
                f"{l_ctx:>8} | {'Full-GPU SDPA (Ref)':<28} | {pre_tps:>8.0f} t/s {pre_s*1e3:>6.1f} | "
                f"{dec_tps:>7.1f} t/s {dec_ms:>6.2f} | {'(all GPU)':>14} | {0.0:>6.1f} M {bf16_kv_mib:>6.1f} M"
            )
            results["hybrid"].append(
                {
                    "kv_len": l_ctx,
                    "backend": "full_gpu_sdpa",
                    "prefill_tok_s": pre_tps,
                    "prefill_ms": pre_s * 1e3,
                    "decode_tok_s": dec_tps,
                    "decode_ms_per_tok": dec_ms,
                    "cpu_kv_mib": 0.0,
                    "gpu_kv_mib": bf16_kv_mib,
                }
            )
        except torch.cuda.OutOfMemoryError:
            print(
                f"{l_ctx:>8} | {'Full-GPU SDPA (Ref)':<28} | {'OOM':>10} {'---':>7} | "
                f"{'OOM':>9} {'---':>7} | {'(>VRAM)':>14} | {0.0:>6.1f} M {bf16_kv_mib:>6.1f} M"
            )
            results["hybrid"].append(
                {"kv_len": l_ctx, "backend": "full_gpu_sdpa", "oom": True, "gpu_kv_mib": bf16_kv_mib}
            )
        finally:
            del gpu_cache
            torch.cuda.empty_cache()

        # 2. Hybrid GPU-Linear + CPU FP16/BF16 SDPA Offload (multi-thread PyTorch CPU baseline)
        # Let KT WorkerPool finish its 50ms spin window so PyTorch gets all requested cores fairly.
        time.sleep(0.08)
        torch.set_num_threads(threads)
        set_attn_impl(model, "cpu_bf16_offload")
        cpu_sdpa_ndec = min(n_decode, 6 if l_ctx >= 4096 else (16 if l_ctx >= 2048 else 32))
        cpu_bf16_cache = CpuBF16OffloadCache(32, 32, 8, l_ctx + cpu_sdpa_ndec + 16, model.dtype)
        _, pre_s, dec_s, _ = run_prefill_and_decode(
            model, input_ids, cpu_bf16_cache, n_decode=cpu_sdpa_ndec, chunk_size=eff_chunk
        )
        pre_tps = l_ctx / pre_s
        dec_tps = (cpu_sdpa_ndec - 1) / dec_s
        dec_ms = (dec_s / (cpu_sdpa_ndec - 1)) * 1e3
        attn_ms_tok = (cpu_bf16_cache.decode_attn_s / (cpu_sdpa_ndec - 1)) * 1e3
        xfer_ms_tok = (cpu_bf16_cache.decode_xfer_s / (cpu_sdpa_ndec - 1)) * 1e3
        kv_mib = cpu_bf16_cache.active_kv_bytes() / 1048576.0
        sdpa_lbl = f"GPU + CPU SDPA Offload ({threads}C)"
        print(
            f"{l_ctx:>8} | {sdpa_lbl:<28} | {pre_tps:>8.0f} t/s {pre_s*1e3:>6.1f} | "
            f"{dec_tps:>7.1f} t/s {dec_ms:>6.2f} | {attn_ms_tok:>5.1f}/{xfer_ms_tok:<5.1f} ms | {kv_mib:>6.1f} M {0.0:>6.1f} M"
        )
        results["hybrid"].append(
            {
                "kv_len": l_ctx,
                "backend": "hybrid_cpu_sdpa",
                "threads": threads,
                "prefill_tok_s": pre_tps,
                "prefill_ms": pre_s * 1e3,
                "decode_tok_s": dec_tps,
                "decode_ms_per_tok": dec_ms,
                "decode_attn_ms_per_tok": attn_ms_tok,
                "decode_xfer_ms_per_tok": xfer_ms_tok,
                "cpu_kv_mib": kv_mib,
                "gpu_kv_mib": 0.0,
            }
        )
        del cpu_bf16_cache

        # Avoid OpenMP/PyTorch thread contention with KT WorkerPool during KT LUT-KV runs
        torch.set_num_threads(1)

        # 3 & 4. Hybrid GPU-Linear + CPU KT LUT-KV (Exact & BLASST a=1.0)
        kt_lut_kv.enable_kt_lut_kv_attention(model)
        for label, key_name, ba in [
            (f"GPU + KT LUT-KV Exact ({threads}C)", "hybrid_kt_lut_kv_exact", 0.0),
            (f"GPU + KT LUT-KV BLASST ({threads}C)", "hybrid_kt_lut_kv_blasst", 1.0),
        ]:
            cache = kt_lut_kv.KTLutKVCache.from_model_config(
                model.config,
                max_seq_len=l_ctx + n_decode + 64,
                blasst_a=ba,
                enable_split_kv=1,
                cpuinfer=cpuinfer,
                calib_path=calib_path or None,
                auto_calibrate_on_prefill=not bool(calib_path),
                record_timing=True,
            )
            # Warm pinned staging + WorkerPool spin window, then reset and time clean run
            _ = run_prefill_and_decode(model, warm_ids, cache, n_decode=3)
            cache.reset()
            _, pre_s, dec_s, _ = run_prefill_and_decode(
                model, input_ids, cache, n_decode=n_decode, chunk_size=eff_chunk
            )
            pre_tps = l_ctx / pre_s
            dec_tps = (n_decode - 1) / dec_s
            dec_ms = (dec_s / (n_decode - 1)) * 1e3
            kern_ms_tok = (cache.timing.decode_kernel_s / (n_decode - 1)) * 1e3
            xfer_ms_tok = (cache.timing.decode_xfer_s / (n_decode - 1)) * 1e3
            pack_ms = cache.timing.prefill_pack_s * 1e3
            kv_mib = cache.active_kv_bytes() / 1048576.0
            print(
                f"{l_ctx:>8} | {label:<28} | {pre_tps:>8.0f} t/s {pre_s*1e3:>6.1f} | "
                f"{dec_tps:>7.1f} t/s {dec_ms:>6.2f} | {kern_ms_tok:>5.1f}/{xfer_ms_tok:<5.1f} ms | {kv_mib:>6.1f} M {0.0:>6.1f} M"
            )
            results["hybrid"].append(
                {
                    "kv_len": l_ctx,
                    "backend": key_name,
                    "prefill_chunk": eff_chunk,
                    "prefill_tok_s": pre_tps,
                    "prefill_ms": pre_s * 1e3,
                    "prefill_pack_ms": pack_ms,
                    "decode_tok_s": dec_tps,
                    "decode_ms_per_tok": dec_ms,
                    "decode_kernel_ms_per_tok": kern_ms_tok,
                    "decode_xfer_ms_per_tok": xfer_ms_tok,
                    "cpu_kv_mib": kv_mib,
                    "gpu_kv_mib": 0.0,
                    "bpw": cache.effective_bpw(),
                }
            )
            del cache
        print("-" * 108)

    # 5. Chunked Prefill benchmark (chunk_size = 512) at L = 4096 & 8192 (exercises C++ history attn + LSE merge)
    chunk_lens = [l for l in (4096, 8192) if l in lengths]
    if chunk_lens:
        print("\n[Chunked Prefill] GPU-Linear + CPU KT LUT-KV (chunk_size=512, C++ history attn + LSE merge)")
        print(f"{'L_prompt':>8} | {'Mode':<16} | {'Prefill':>10} {'Total(ms)':>10} | {'HistAttn(ms)':>12} {'LocalSDPA':>10} {'Pack(ms)':>9}")
        print("-" * 86)
        kt_lut_kv.enable_kt_lut_kv_attention(model)
        for l_ctx in chunk_lens:
            input_ids = torch.randint(100, 30000, (1, l_ctx), device=device)
            for m_name, ba in [("Exact", 0.0), ("BLASST a=1.0", 1.0)]:
                cache = kt_lut_kv.KTLutKVCache.from_model_config(
                    model.config,
                    max_seq_len=l_ctx + 128,
                    blasst_a=ba,
                    enable_split_kv=1,
                    cpuinfer=cpuinfer,
                    calib_path=calib_path or None,
                    auto_calibrate_on_prefill=not bool(calib_path),
                    record_timing=True,
                )
                _, pre_s, _, _ = run_prefill_and_decode(model, input_ids, cache, n_decode=2, chunk_size=512)
                pre_tps = l_ctx / pre_s
                t = cache.timing
                print(
                    f"{l_ctx:>8} | {m_name:<16} | {pre_tps:>8.0f} t/s {pre_s*1e3:>10.1f} | "
                    f"{t.prefill_hist_attn_s*1e3:>12.1f} {t.prefill_sdpa_s*1e3:>10.1f} {t.prefill_pack_s*1e3:>9.1f}"
                )
                results["chunked"].append(
                    {
                        "kv_len": l_ctx,
                        "mode": m_name,
                        "chunk_size": 512,
                        "prefill_tok_s": pre_tps,
                        "prefill_ms": pre_s * 1e3,
                        "hist_attn_ms": t.prefill_hist_attn_s * 1e3,
                        "local_sdpa_ms": t.prefill_sdpa_s * 1e3,
                        "pack_ms": t.prefill_pack_s * 1e3,
                    }
                )
                del cache

    # 6. Optional Pure-CPU Llama-3.1-8B BF16 check (L_prompt = 4096, n_decode = 8)
    if include_cpu_only:
        print("\n[Pure-CPU E2E] Llama-3.1-8B-Instruct BF16 on 24C Xeon (L_prompt=2048, n_decode=8)")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cpu_model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).to("cpu").eval()
        cpu_ids = torch.randint(100, 30000, (1, 2048), device="cpu")

        torch.set_num_threads(threads)
        set_attn_impl(cpu_model, "sdpa")
        c_ref = DynamicCache()
        _, pre_s, dec_s, _ = run_prefill_and_decode(cpu_model, cpu_ids, c_ref, n_decode=8, sync_cuda=False)
        print(
            f"  Pure-CPU PyTorch BF16 SDPA   : Prefill={2048/pre_s:6.1f} tok/s ({pre_s:.2f}s) | "
            f"Decode={7/dec_s:5.2f} tok/s ({(dec_s/7)*1e3:.1f} ms/tok)"
        )
        results["cpu_only"].append(
            {"backend": "cpu_bf16_sdpa", "kv_len": 2048, "prefill_tok_s": 2048 / pre_s, "decode_tok_s": 7 / dec_s}
        )
        del c_ref

        kt_lut_kv.enable_kt_lut_kv_attention(cpu_model)
        c_kt = kt_lut_kv.KTLutKVCache.from_model_config(
            cpu_model.config,
            max_seq_len=2560,
            blasst_a=1.0,
            enable_split_kv=1,
            cpuinfer=cpuinfer,
            calib_path=calib_path or None,
            auto_calibrate_on_prefill=not bool(calib_path),
            record_timing=True,
        )
        _, pre_s, dec_s, _ = run_prefill_and_decode(cpu_model, cpu_ids, c_kt, n_decode=8, sync_cuda=False)
        print(
            f"  Pure-CPU KT LUT-KV (BLASST)  : Prefill={2048/pre_s:6.1f} tok/s ({pre_s:.2f}s) | "
            f"Decode={7/dec_s:5.2f} tok/s ({(dec_s/7)*1e3:.1f} ms/tok, attn={(c_kt.timing.decode_kernel_s/7)*1e3:.2f} ms/tok)"
        )
        results["cpu_only"].append(
            {
                "backend": "cpu_kt_lut_kv_blasst",
                "kv_len": 2048,
                "prefill_tok_s": 2048 / pre_s,
                "decode_tok_s": 7 / dec_s,
                "decode_attn_ms_per_tok": (c_kt.timing.decode_kernel_s / 7) * 1e3,
            }
        )
        del c_kt, cpu_model

    return results


# ---------------------------------------------------------------------------
# Timed Native PyTorch CPU SDPA wrapper (for exact Attn vs Linear breakdown)
# ---------------------------------------------------------------------------
_SDPA_TIMER = {"attn_s": 0.0, "calls": 0}


def _timed_sdpa_attention_forward(
    module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs
):
    t0 = time.perf_counter()
    out = sdpa_attention_forward(
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs
    )
    _SDPA_TIMER["attn_s"] += time.perf_counter() - t0
    _SDPA_TIMER["calls"] += 1
    return out


ALL_ATTENTION_FUNCTIONS["timed_sdpa"] = _timed_sdpa_attention_forward
if ALL_MASK_ATTENTION_FUNCTIONS is not None and "sdpa" in ALL_MASK_ATTENTION_FUNCTIONS:
    ALL_MASK_ATTENTION_FUNCTIONS["timed_sdpa"] = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]


def run_pure_cpu_bench(
    model,
    calib_path: str,
    cpuinfer,
    threads: int,
    lengths: List[int],
    n_decode: int,
    chunk_lengths: List[int],
) -> Dict[str, Any]:
    """100% Pure-CPU end-to-end Prefill & Decode benchmark (zero GPU participation)."""
    dt_str = str(model.dtype).replace("torch.", "")
    print("\n" + "=" * 116)
    print(
        f"[PURE-CPU BENCH] Real Llama-3.1-8B-Instruct End-to-End ({dt_str}, {threads}C Xeon CPU, 0 GPU, "
        f"KT_WORKER_SPIN_US={os.environ.get('KT_WORKER_SPIN_US', 'default')})"
    )
    print("=" * 116)
    torch.set_num_threads(threads)
    results: Dict[str, Any] = {
        "device": "cpu",
        "dtype": dt_str,
        "threads": threads,
        "n_decode": n_decode,
        "kt_worker_spin_us": os.environ.get("KT_WORKER_SPIN_US", "50000"),
        "pure_cpu": [],
        "chunked": [],
    }

    # Short warmup
    warm_ids = torch.randint(100, 10000, (1, 64), device="cpu")
    set_attn_impl(model, "sdpa")
    _ = run_prefill_and_decode(model, warm_ids, DynamicCache(), n_decode=2, sync_cuda=False)

    print(
        f"\n{'L_prompt':>8} | {'Backend (Pure CPU 24C)':<28} | {'Prefill':>10} {'(s)':>7} | "
        f"{'Decode':>9} {'(ms/t)':>8} | {'Attn / Linear':>17} | {'CPU KV RAM':>10}"
    )
    print("-" * 116)

    n_layers = int(model.config.num_hidden_layers)
    kv_heads = int(model.config.num_key_value_heads)
    elem_bytes = 2 if model.dtype in (torch.bfloat16, torch.float16) else 4

    for l_ctx in lengths:
        torch.manual_seed(42 + l_ctx)
        input_ids = torch.randint(100, 30000, (1, l_ctx), device="cpu")
        sdpa_ndec = min(n_decode, 4 if (l_ctx >= 8192 or (model.dtype == torch.bfloat16 and l_ctx >= 4096)) else 6)
        kt_ndec = min(n_decode, 8)

        # 1. Native PyTorch CPU SDPA + DynamicCache (exact same dtype as model)
        torch.set_num_threads(threads)
        set_attn_impl(model, "timed_sdpa")
        sdpa_cache = DynamicCache()
        with torch.inference_mode():
            _SDPA_TIMER["attn_s"] = 0.0
            _SDPA_TIMER["calls"] = 0
            t0 = time.perf_counter()
            out = model(input_ids=input_ids, past_key_values=sdpa_cache, use_cache=True)
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            pre_s = time.perf_counter() - t0
            pre_attn_s = _SDPA_TIMER["attn_s"]

            # 1 un-timed warmup decode step so steady-state Linear/cache behavior is measured fairly
            out_w = model(input_ids=next_tok, past_key_values=sdpa_cache, use_cache=True)
            cur_tok = torch.argmax(out_w.logits[:, -1, :], dim=-1, keepdim=True)

            _SDPA_TIMER["attn_s"] = 0.0
            _SDPA_TIMER["calls"] = 0
            t0 = time.perf_counter()
            for _ in range(sdpa_ndec - 1):
                out = model(input_ids=cur_tok, past_key_values=sdpa_cache, use_cache=True)
                cur_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            dec_s = time.perf_counter() - t0
            dec_attn_s = _SDPA_TIMER["attn_s"]

        n_steps = sdpa_ndec - 1
        pre_tps = l_ctx / pre_s
        dec_tps = n_steps / dec_s
        dec_ms = (dec_s / n_steps) * 1e3
        attn_ms = (dec_attn_s / n_steps) * 1e3
        lin_ms = max(0.0, dec_ms - attn_ms)
        kv_mib = (n_layers * 2 * kv_heads * (l_ctx + sdpa_ndec) * 128 * elem_bytes) / 1048576.0
        print(
            f"{l_ctx:>8} | {f'PyTorch CPU SDPA ({dt_str})':<28} | {pre_tps:>6.1f} t/s {pre_s:>6.2f}s | "
            f"{dec_tps:>6.2f} t/s {dec_ms:>7.1f} | {attn_ms:>6.1f} / {lin_ms:<6.1f} ms | {kv_mib:>8.1f} M",
            flush=True,
        )
        results["pure_cpu"].append(
            {
                "kv_len": l_ctx,
                "backend": f"cpu_sdpa_{dt_str}",
                "prefill_tok_s": pre_tps,
                "prefill_s": pre_s,
                "prefill_attn_s": pre_attn_s,
                "decode_tok_s": dec_tps,
                "decode_ms_per_tok": dec_ms,
                "decode_attn_ms_per_tok": attn_ms,
                "decode_linear_ms_per_tok": lin_ms,
                "cpu_kv_mib": kv_mib,
                "n_decode_steps": n_steps,
            }
        )
        del sdpa_cache
        gc.collect()

        # 2 & 3. Pure-CPU KT LUT-KV (Exact a=0.0 & BLASST a=1.0)
        # Share the exact same Cold Prefill KV pages via `cache.crop(l_ctx)` so Exact & BLASST
        # decode are timed on 100% identical compressed pages without redundant prefill wait.
        kt_lut_kv.enable_kt_lut_kv_attention(model)
        cache = kt_lut_kv.KTLutKVCache.from_model_config(
            model.config,
            max_seq_len=l_ctx + kt_ndec + 64,
            blasst_a=0.0,
            enable_split_kv=1,
            cpuinfer=cpuinfer,
            calib_path=calib_path or None,
            auto_calibrate_on_prefill=not bool(calib_path),
            record_timing=True,
        )
        with torch.inference_mode():
            t0 = time.perf_counter()
            out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
            first_next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            pre_s = time.perf_counter() - t0
            pre_sdpa_s = cache.timing.prefill_sdpa_s
            pre_pack_s = cache.timing.prefill_pack_s
            pre_tps = l_ctx / pre_s

            # 1 un-timed warmup decode step + crop back to l_ctx so Exact and BLASST both start warm
            _ = model(input_ids=first_next_tok, past_key_values=cache, use_cache=True)
            cache.crop(l_ctx)

            for label, key_name, ba in [
                (f"KT LUT-KV Exact ({dt_str})", f"cpu_kt_lut_kv_exact_{dt_str}", 0.0),
                (f"KT LUT-KV BLASST ({dt_str})", f"cpu_kt_lut_kv_blasst_{dt_str}", 1.0),
            ]:
                cache.blasst_a = ba
                cache.timing.decode_calls = 0
                cache.timing.decode_kernel_s = 0.0
                cache.timing.decode_xfer_s = 0.0
                cur_tok = first_next_tok
                t0 = time.perf_counter()
                for _ in range(kt_ndec - 1):
                    out = model(input_ids=cur_tok, past_key_values=cache, use_cache=True)
                    cur_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                dec_s = time.perf_counter() - t0
                n_steps = kt_ndec - 1
                dec_tps = n_steps / dec_s
                dec_ms = (dec_s / n_steps) * 1e3
                attn_ms = (cache.timing.decode_kernel_s / n_steps) * 1e3
                lin_ms = max(0.0, dec_ms - attn_ms)
                kv_mib = cache.active_kv_bytes() / 1048576.0
                print(
                    f"{l_ctx:>8} | {label:<28} | {pre_tps:>6.1f} t/s {pre_s:>6.2f}s | "
                    f"{dec_tps:>6.2f} t/s {dec_ms:>7.1f} | {attn_ms:>6.1f} / {lin_ms:<6.1f} ms | {kv_mib:>8.1f} M",
                    flush=True,
                )
                results["pure_cpu"].append(
                    {
                        "kv_len": l_ctx,
                        "backend": key_name,
                        "prefill_tok_s": pre_tps,
                        "prefill_s": pre_s,
                        "prefill_sdpa_s": pre_sdpa_s,
                        "prefill_pack_s": pre_pack_s,
                        "decode_tok_s": dec_tps,
                        "decode_ms_per_tok": dec_ms,
                        "decode_attn_ms_per_tok": attn_ms,
                        "decode_linear_ms_per_tok": lin_ms,
                        "cpu_kv_mib": kv_mib,
                        "bpw": cache.effective_bpw(),
                        "n_decode_steps": n_steps,
                    }
                )
                cache.crop(l_ctx)

        del cache
        gc.collect()
        print("-" * 116, flush=True)

    # Pure-CPU Chunked Prefill (chunk_size=512): compares PyTorch SDPA vs KT LUT-KV Exact & BLASST
    valid_chunks = [l for l in chunk_lengths if l > 512]
    if valid_chunks:
        print(f"\n[PURE-CPU CHUNKED PREFILL] chunk_size=512 ({dt_str}, {threads}C Xeon, 0 GPU)")
        print(
            f"{'L_prompt':>8} | {'Backend':<28} | {'Prefill':>10} {'Total(s)':>9} | "
            f"{'HistAttn(s)':>11} {'LocalAttn':>10} {'Pack(s)':>8} | {'CPU KV':>8}"
        )
        print("-" * 108)
        for l_ctx in valid_chunks:
            torch.manual_seed(100 + l_ctx)
            input_ids = torch.randint(100, 30000, (1, l_ctx), device="cpu")
            # Baseline chunked prefill with Native PyTorch CPU SDPA
            set_attn_impl(model, "timed_sdpa")
            c_sdpa = DynamicCache()
            _SDPA_TIMER["attn_s"] = 0.0
            _, pre_s, _, _ = run_prefill_and_decode(model, input_ids, c_sdpa, n_decode=1, chunk_size=512, sync_cuda=False)
            attn_s = _SDPA_TIMER["attn_s"]
            kv_mib = (n_layers * 2 * kv_heads * l_ctx * 128 * elem_bytes) / 1048576.0
            print(
                f"{l_ctx:>8} | {f'PyTorch CPU SDPA ({dt_str})':<28} | {l_ctx/pre_s:>6.1f} t/s {pre_s:>8.2f}s | "
                f"{attn_s:>10.2f}s {'(fused)':>10} {'0.00s':>8} | {kv_mib:>6.1f} M",
                flush=True,
            )
            results["chunked"].append(
                {
                    "kv_len": l_ctx,
                    "backend": f"cpu_sdpa_{dt_str}",
                    "chunk_size": 512,
                    "prefill_tok_s": l_ctx / pre_s,
                    "prefill_s": pre_s,
                    "attn_s": attn_s,
                    "cpu_kv_mib": kv_mib,
                }
            )
            del c_sdpa
            gc.collect()

            kt_lut_kv.enable_kt_lut_kv_attention(model)
            for label, key_name, ba in [
                (f"KT LUT-KV Exact ({dt_str})", f"cpu_kt_lut_kv_exact_{dt_str}", 0.0),
                (f"KT LUT-KV BLASST ({dt_str})", f"cpu_kt_lut_kv_blasst_{dt_str}", 1.0),
            ]:
                c_kt = kt_lut_kv.KTLutKVCache.from_model_config(
                    model.config,
                    max_seq_len=l_ctx + 128,
                    blasst_a=ba,
                    enable_split_kv=1,
                    cpuinfer=cpuinfer,
                    calib_path=calib_path or None,
                    auto_calibrate_on_prefill=not bool(calib_path),
                    record_timing=True,
                )
                _, pre_s, _, _ = run_prefill_and_decode(model, input_ids, c_kt, n_decode=1, chunk_size=512, sync_cuda=False)
                t = c_kt.timing
                kv_mib = c_kt.active_kv_bytes() / 1048576.0
                print(
                    f"{l_ctx:>8} | {label:<28} | {l_ctx/pre_s:>6.1f} t/s {pre_s:>8.2f}s | "
                    f"{t.prefill_hist_attn_s:>10.2f}s {t.prefill_sdpa_s:>9.2f}s {t.prefill_pack_s:>7.2f}s | {kv_mib:>6.1f} M",
                    flush=True,
                )
                results["chunked"].append(
                    {
                        "kv_len": l_ctx,
                        "backend": key_name,
                        "chunk_size": 512,
                        "prefill_tok_s": l_ctx / pre_s,
                        "prefill_s": pre_s,
                        "hist_attn_s": t.prefill_hist_attn_s,
                        "local_sdpa_s": t.prefill_sdpa_s,
                        "pack_s": t.prefill_pack_s,
                        "cpu_kv_mib": kv_mib,
                    }
                )
                del c_kt
                gc.collect()
        print("-" * 108, flush=True)

    return results


def main():
    parser = argparse.ArgumentParser(description="End-to-End Llama-3.1-8B-Instruct KT LUT-KV Verify & Benchmark")
    parser.add_argument("--model", type=str, default=os.path.expanduser("~/models/Llama-3.1-8B-Instruct"))
    parser.add_argument(
        "--calib",
        type=str,
        default="",
        help="Optional path to offline lutattn_nf2_v1 calibration .pt file (empty uses online auto-calibration)",
    )
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda:N")
    parser.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--mode", choices=["verify", "bench", "all"], default="all")
    parser.add_argument("--lengths", type=str, default="512,2048,4096,8192,16384")
    parser.add_argument("--chunk-lengths", type=str, default="4096")
    parser.add_argument("--n-decode", type=int, default=64)
    parser.add_argument("--include-cpu-only", action="store_true")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    device = select_best_cuda_device() if args.device == "auto" else args.device
    if args.dtype == "fp32":
        dtype = torch.float32
    elif args.dtype == "bf16":
        dtype = torch.bfloat16
    elif args.dtype == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.bfloat16 if device_supports_native_bf16(device) else torch.float16

    if device == "cpu":
        torch.set_num_threads(args.threads)

    print(f"Loading model {args.model} on {device} ({dtype}) | calib={args.calib} | CPU threads={args.threads}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    cpuinfer = kt_lut_kv.get_or_create_cpuinfer(cpuinfer_threads=args.threads, threadpool_count=None)

    out_payload: Dict[str, Any] = {"model": args.model, "device": device, "dtype": str(dtype), "threads": args.threads}
    if args.mode in ("verify", "all"):
        out_payload["verify"] = run_verify(model, tokenizer, device, args.calib, cpuinfer, threads=args.threads)

    if args.mode in ("bench", "all"):
        lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
        chunk_lengths = [int(x.strip()) for x in args.chunk_lengths.split(",") if x.strip()]
        if device == "cpu":
            out_payload["bench"] = run_pure_cpu_bench(
                model,
                args.calib,
                cpuinfer,
                threads=args.threads,
                lengths=lengths,
                n_decode=args.n_decode,
                chunk_lengths=chunk_lengths,
            )
        else:
            out_payload["bench"] = run_bench(
                model,
                device,
                args.calib,
                cpuinfer,
                threads=args.threads,
                lengths=lengths,
                n_decode=args.n_decode,
                include_cpu_only=args.include_cpu_only,
                model_path=args.model,
            )

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(out_payload, f, indent=2)
        print(f"\nSaved E2E report to {args.json_out}")


if __name__ == "__main__":
    main()
