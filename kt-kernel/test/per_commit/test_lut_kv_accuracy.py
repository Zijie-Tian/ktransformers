#!/usr/bin/env python3
# coding=utf-8
"""Accuracy and integration unit tests for KT-Kernel LUT-KV Attention (`kt_kernel_ext.lut_kv`).

Covers:
  1. Bulk prefill vs incremental (1-by-1 + mixed chunk) `append_kv` equivalence across 64/128-token boundaries
  2. Shuffled 128-token PagedAttention `page_table` + Page-0 Seeded Split-KV (ON vs OFF, Exact & BLASST)
  3. All I/O dtypes: FP32, FP16, BF16 (Decode `q_len=1` and Chunked Prefill `q_len=16`)
  4. Async `CPUInfer.submit(append_kv_task / forward_task) + sync()` equivalence
  5. All-quantized edge sequence lengths (`kv_len = 1..257`), absence of `S`/`R` adaptation, and `3.375 bpw` footprint
  6. Python Step 2 (`N2 NF2-RMS + INT8 Double-LUT + INT16 idx28 -> V UE8M0 -> 128B MXFP4`) exact reference parity
  7. External `lutattn_nf2_v1` (`mu_k`-only) + `benchmarks/kv_eval/kv_cache_hooks.py` compatibility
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
PY_DIR = os.path.join(KT_ROOT, "python")
for _p in (KT_ROOT, PY_DIR, BUILD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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


_NF2_C1 = 0.45278003
_NF2_C2 = 1.51041761
_NF2_TAU_POS = 0.98159882
_LUTATTN_SIGMA_MIN = 1.0e-3
_NF2_LEVELS = torch.tensor([-_NF2_C2, -_NF2_C1, +_NF2_C1, +_NF2_C2], dtype=torch.float32)
_MXFP4_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.50, 3.50, 5.00)
_MXFP4_TWICE_MAG = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12], dtype=torch.int32)
_LOG2_E_F = float(torch.tensor(1.4426950408889634, dtype=torch.float32).item())
_LN2_F = float(torch.tensor(0.6931471805599453, dtype=torch.float32).item())


def _build_exp2_mxfp4_lut128() -> torch.Tensor:
    log_edges = [math.log2(m) for m in _MXFP4_MIDPOINTS]
    twice = [0, 1, 2, 3, 4, 6, 8, 12]
    lut = []
    for idx in range(128):
        x = (idx - 58.0) / 28.0
        code = 7
        for c, edge in enumerate(log_edges):
            if x < edge:
                code = c
                break
        lut.append(twice[code])
    return torch.tensor(lut, dtype=torch.int32)


_EXP2_MXFP4_LUT128 = _build_exp2_mxfp4_lut128()


def _hadamard_sign_and_matrix128():
    gen = torch.Generator(device="cpu").manual_seed(314159 + 128)
    sign = (2 * torch.randint(0, 2, (128,), generator=gen) - 1).to(torch.float32)
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h * (1.0 / math.sqrt(128.0))
    return sign, h


_SIGN128, _HAD128 = _hadamard_sign_and_matrix128()


def _floor_div28_i32(x: int) -> int:
    q = int(x / 28) if x >= 0 else -int((-x) / 28)
    r = x - q * 28
    return q - (1 if r < 0 else 0)


def _compute_lutattn_mu_sigma(k_cal: torch.Tensor, calib_skip: int = 4):
    """Compute `(mu_k, sigma_k)` matching `lut_kv_calibrate_lutattn` (FP64 two-pass mean/std, clamp >= 1e-3)."""
    n_k = k_cal.shape[0]
    k_slice = (k_cal[calib_skip:] if n_k > calib_skip else k_cal).to(torch.float32)
    mu_k = k_slice.to(torch.float64).mean(dim=0).to(torch.float32).contiguous()
    diff = k_slice.to(torch.float64) - mu_k.to(torch.float64).unsqueeze(0)
    sigma_k = torch.sqrt((diff * diff).mean(dim=0)).to(torch.float32).clamp(min=_LUTATTN_SIGMA_MIN).contiguous()
    return mu_k, sigma_k


def reference_lutattn_nf2_step2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mu_k: torch.Tensor,
    scale: float,
    blasst_a: float = 0.0,
    k_bits: int = 2,
    sigma_k: torch.Tensor | None = None,
):
    """Exact Python reference for Step 2:
    `NF1-IP (k_bits=1, 512B INT8 Quad-LUT)` or `NF2-IP (k_bits=2, 1024B INT8 Double-LUT)` +
    per-channel `(mu_k, sigma_k)` pre-whitening + `INT16 idx28 -> V UE8M0 Fusion -> 128B MXFP4`.
    Returns `(out [q_len, H_q, 128], lse [q_len, H_q])`.
    """
    assert k_bits in (1, 2)
    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    v_f = v.to(torch.float32)
    mu_f = mu_k.to(torch.float32)
    sigma_f = (
        sigma_k.to(torch.float32).clamp(min=_LUTATTN_SIGMA_MIN)
        if sigma_k is not None
        else None
    )
    q_len, h_q, _ = q_f.shape
    kv_len, h_kv, _ = k_f.shape
    gqa = h_q // h_kv

    # 1. Pack NF1-IP / NF2-IP K: y = (((k - mu_k) / sigma_k) * sign) @ H, group FP16 IP scale
    k_centered = k_f - mu_f.unsqueeze(0)
    if sigma_f is not None:
        k_centered = k_centered * (1.0 / sigma_f).unsqueeze(0)
    y_k = (k_centered * _SIGN128) @ _HAD128  # [L, H_kv, 128]
    y_grp = y_k.view(kv_len, h_kv, 4, 32)
    sq_sum = (y_grp * y_grp).sum(dim=-1)
    if k_bits == 1:
        l1_sum = y_grp.abs().sum(dim=-1)
        valid_grp = (sq_sum > 0.0) & (l1_sum > 0.0)
        ip_scale = sq_sum / torch.where(valid_grp, l1_sum, torch.ones_like(l1_sum))
        hs_f16 = torch.where(valid_grp, ip_scale, torch.zeros_like(ip_scale)).to(torch.float16).to(torch.float32)
        k_bit = torch.where(valid_grp.unsqueeze(-1), (y_grp > 0.0).to(torch.int64), torch.zeros(y_grp.shape, dtype=torch.int64))
        nibble_codes = (
            k_bit[..., 0::4]
            + 2 * k_bit[..., 1::4]
            + 4 * k_bit[..., 2::4]
            + 8 * k_bit[..., 3::4]
        )  # [L, H_kv, 4, 8] in [0..15]
    else:
        sigma = torch.sqrt(sq_sum * (1.0 / 32.0) + 1e-12)
        zero_grp = sq_sum <= 0.0
        thr = (_NF2_TAU_POS * sigma).unsqueeze(-1)
        k_idx = ((y_grp > -thr).to(torch.int64) + (y_grp > 0.0).to(torch.int64) + (y_grp > thr).to(torch.int64))
        k_idx = torch.where(zero_grp.unsqueeze(-1), torch.zeros_like(k_idx), k_idx)  # [L, H_kv, 4, 32]
        k_codes = _NF2_LEVELS[k_idx]
        proj = (y_grp * k_codes).sum(dim=-1)
        valid_grp = (~zero_grp) & (proj > 0.0)
        ip_scale = sq_sum / torch.where(valid_grp, proj, torch.ones_like(proj))
        hs_f16 = torch.where(valid_grp, ip_scale, torch.zeros_like(ip_scale)).to(torch.float16).to(torch.float32)
        nibble_codes = k_idx[..., 0::2] + 4 * k_idx[..., 1::2]  # [L, H_kv, 4, 16] in [0..15]

    # 2. Pack unrotated zero-search OCP MXFP4 V: ue_v [L, H_kv, 4], twice_v [L, H_kv, 4, 32] in [-12..+12]
    v_grp = v_f.view(kv_len, h_kv, 4, 32)
    vmax = v_grp.abs().amax(dim=-1)  # [L, H_kv, 4]
    nz_v = vmax > 0.0
    exp_v = torch.ceil(torch.log2(torch.where(nz_v, vmax / 6.0, torch.ones_like(vmax)))).to(torch.int32)
    exp_v = torch.clamp(exp_v, -126, 126)
    ue_v = torch.where(nz_v, exp_v + 127, torch.zeros_like(exp_v))  # [L, H_kv, 4] uint8 semantics
    inv_v_scale = torch.ldexp(torch.ones_like(vmax), -exp_v).unsqueeze(-1)
    v_scaled = v_grp.abs() * inv_v_scale
    v_mag = torch.full(v_grp.shape, 7, dtype=torch.int64)
    for mi in range(6, -1, -1):
        mp = _MXFP4_MIDPOINTS[mi]
        cond = (v_scaled < mp) | ((v_scaled == mp) & ((mi & 1) == 0))
        v_mag = torch.where(cond, torch.full_like(v_mag, mi), v_mag)
    v_twice = _MXFP4_TWICE_MAG[v_mag] * torch.where(v_grp < 0.0, -1, 1)
    v_twice = torch.where(nz_v.unsqueeze(-1), v_twice, torch.zeros_like(v_twice))  # [L, H_kv, 4, 32]

    if blasst_a <= 0.0:
        tau_idx28 = -(1 << 30)
    else:
        eff_l = min(kv_len, 4096)
        lam = min(float(blasst_a) / float(eff_l), 1.0)
        tau_log2 = 0.0 if lam >= 1.0 else math.log2(lam)
        tau_idx28 = int(math.ceil(tau_log2 * 28.0))

    out_all = torch.zeros((q_len, h_q, 128), dtype=torch.float32)
    lse_all = torch.zeros((q_len, h_q), dtype=torch.float32)

    score_idx28_scale = float(scale) * _LOG2_E_F * 28.0
    levels_0 = _NF2_LEVELS.view(1, 4, 1)
    levels_1 = _NF2_LEVELS.view(1, 1, 4)
    nf1_signs = torch.tensor(
        [[(-1.0 if ((m >> bit) & 1) == 0 else 1.0) for bit in range(4)] for m in range(16)],
        dtype=torch.float32,
    )  # [16, 4]

    for qi in range(q_len):
        for hq in range(h_q):
            hk = hq // gqa
            q_row = q_f[qi, hq]
            q_eff = (q_row * sigma_f[hk]) if sigma_f is not None else q_row
            q_rot_full = (q_eff * _SIGN128) @ _HAD128
            f_scores = torch.zeros((kv_len,), dtype=torch.float32)
            if k_bits == 1:
                q_rot = q_rot_full.view(4, 8, 4)
                quad_abs = q_rot.abs().sum(dim=-1)  # [4, 8]
                m_peak = quad_abs.amax(dim=-1)  # [4]
                for b in range(4):
                    mp_b = float(m_peak[b].item())
                    if mp_b == 0.0:
                        lut_b = torch.full((8, 16), 63, dtype=torch.int32)
                        ls_idx28 = 0.0
                    else:
                        dq = mp_b / 63.0
                        inv_dq = 63.0 / mp_b
                        ls_idx28 = float(torch.tensor(dq, dtype=torch.float32).item() * score_idx28_scale)
                        comb = q_rot[b] @ nf1_signs.t()  # [8, 16]
                        lut_b = torch.round(comb * inv_dq).to(torch.int32).clamp(-63, 63) + 63
                    p_idx = nibble_codes[:, hk, b, :]  # [L, 8]
                    u_vals = lut_b[torch.arange(8).unsqueeze(0), p_idx]  # [L, 8]
                    z_sum = (u_vals.sum(dim=-1) - 504).to(torch.float32)
                    f_scores = f_scores + z_sum * (hs_f16[:, hk, b] * ls_idx28)
            else:
                q_rot = q_rot_full.view(4, 16, 2)
                pair_abs = q_rot.abs().sum(dim=-1)  # [4, 16]
                m_peak = _NF2_C2 * pair_abs.amax(dim=-1)  # [4]

                # Build 1024B INT8 double-LUT [4, 16, 16] & score all tokens into int16 idx28
                for b in range(4):
                    mp_b = float(m_peak[b].item())
                    if mp_b == 0.0:
                        lut_b = torch.full((16, 16), 63, dtype=torch.int32)
                        ls_idx28 = 0.0
                    else:
                        dq = mp_b / 63.0
                        inv_dq = 63.0 / mp_b
                        ls_idx28 = float(torch.tensor(dq, dtype=torch.float32).item() * score_idx28_scale)
                        q0 = q_rot[b, :, 0:1].unsqueeze(-1) * levels_0  # [16, 4, 1]
                        q1 = q_rot[b, :, 1:2].unsqueeze(-1) * levels_1  # [16, 1, 4]
                        comb = (q0 + q1).permute(0, 2, 1).reshape(16, 16)  # m = i0 + 4*i1
                        q_int = torch.round(comb * inv_dq).to(torch.int32).clamp(-63, 63) + 63
                        lut_b = q_int
                    p_idx = nibble_codes[:, hk, b, :]  # [L, 16]
                    u_vals = lut_b[torch.arange(16).unsqueeze(0), p_idx]  # [L, 16]
                    z_sum = (u_vals.sum(dim=-1) - 1008).to(torch.float32)
                    f_scores = f_scores + z_sum * (hs_f16[:, hk, b] * ls_idx28)

            s_i16 = torch.clamp(torch.round(f_scores), -32767.0, 32767.0).to(torch.int32)

            has_max = False
            rmax_i16 = 0
            denom = 0.0
            acc = torch.zeros((4, 32), dtype=torch.float32)

            n_pages = (kv_len + 63) // 64
            for pg in range(n_pages):
                p0 = pg * 64
                p1 = min(kv_len, p0 + 64)
                s_pg = s_i16[p0:p1]
                page_max = int(s_pg.max().item())
                if has_max and (page_max - rmax_i16) < tau_idx28:
                    continue
                n_subs = 2 if (p1 - p0) > 32 else 1
                for sub in range(n_subs):
                    st0 = p0 + sub * 32
                    st1 = min(p1, st0 + 32)
                    s_sub = s_i16[st0:st1]
                    peak = int(s_sub.max().item())
                    if (not has_max) or (peak > rmax_i16):
                        if has_max:
                            alpha = math.pow(2.0, (rmax_i16 - peak) / 28.0)
                            denom *= alpha
                            acc *= alpha
                        rmax_i16 = peak
                        has_max = True
                    elif (peak - rmax_i16) < tau_idx28:
                        continue

                    u_sub = torch.clamp(s_sub - rmax_i16, -32768, 32767)
                    e_p = _floor_div28_i32(peak - rmax_i16) - 2
                    bias_p = 28 * e_p - 58
                    idx_p = torch.clamp(u_sub - bias_p, 0, 127)
                    w_p = _EXP2_MXFP4_LUT128[idx_p]
                    sum_p = int(w_p.sum().item())
                    if sum_p == 0:
                        continue
                    denom += math.ldexp(float(sum_p), e_p - 1)

                    for b in range(4):
                        ue_sub = ue_v[st0:st1, hk, b]
                        active_v = ue_sub > 0
                        if not bool(active_v.any().item()):
                            continue
                        u_tilde = torch.clamp(u_sub + 28 * (ue_sub - 127), -32767, 32767)
                        u_tilde_masked = torch.where(active_v, u_tilde, torch.full_like(u_tilde, -32768))
                        p_tilde = int(u_tilde_masked.max().item())
                        if p_tilde == -32768:
                            continue
                        e_tb = _floor_div28_i32(p_tilde) - 2
                        bias_tb = 28 * e_tb - 58
                        idx_tb = torch.clamp(u_tilde_masked - bias_tb, 0, 127)
                        w_v = torch.where(active_v, _EXP2_MXFP4_LUT128[idx_tb], torch.zeros_like(idx_tb))
                        if int(w_v.max().item()) == 0:
                            continue
                        blk_scale = math.ldexp(1.0, e_tb - 2)
                        dot_i32 = (w_v.unsqueeze(-1) * v_twice[st0:st1, hk, b, :]).sum(dim=0)
                        acc[b] = acc[b] + dot_i32.to(torch.float32) * blk_scale

            if denom > 0.0:
                out_all[qi, hq] = acc.reshape(128) / denom
                q_mu_shift = float(torch.dot(q_row.to(torch.float64), mu_f[hk].to(torch.float64)).item() * float(scale))
                lse_all[qi, hq] = (float(rmax_i16) / 28.0) * _LN2_F + math.log(denom) + q_mu_shift
            else:
                lse_all[qi, hq] = float("-inf")

    return out_all, lse_all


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

    # Calibrate both layers with mu_k-only NF2-RMS calibration (default skip=4 vs explicit skip=4)
    op.calibrate_layer(0, k.data_ptr(), kv_len, lut_kv.LUTKVDtype.FP32)
    op.calibrate_layer(1, k.data_ptr(), kv_len, lut_kv.LUTKVDtype.FP32, 4)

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
    mu_k_oracle, sigma_k_oracle = _compute_lutattn_mu_sigma(k, calib_skip=4)
    step2_out, step2_lse = reference_lutattn_nf2_step2(
        q, k, v, mu_k_oracle, scale, blasst_a=0.0, sigma_k=sigma_k_oracle
    )
    step2_diff = float(torch.max(torch.abs(out0 - step2_out)))
    step2_lse_diff = float(torch.max(torch.abs(lse0 - step2_lse)))
    step2_cos, _ = cosine_and_rel_l2(out0, step2_out)
    ref_out, ref_lse = reference_attention_f32(q, k, v, scale)
    cos, rel_l2 = cosine_and_rel_l2(out0, ref_out)
    lse_ref_err = float(torch.max(torch.abs(lse0 - ref_lse)))
    print(
        f"[bulk_vs_incremental] max_diff={max_diff:.2e}, lse_diff={lse_diff:.2e}, "
        f"vs_step2_oracle=(diff={step2_diff:.2e}, lse_diff={step2_lse_diff:.2e}, cos={step2_cos:.8f}), "
        f"cos={cos:.6f}, rel_l2={rel_l2:.4f}, lse_ref_err={lse_ref_err:.3f}"
    )
    assert max_diff < 1e-5, f"Bulk vs incremental mismatch: {max_diff}"
    assert lse_diff < 1e-5, f"Bulk vs incremental LSE mismatch: {lse_diff}"
    use_int_nf2 = os.environ.get("LUT_KV_DISABLE_INT", "0") != "1"
    if use_int_nf2:
        assert step2_cos > 0.9998 and step2_lse_diff < 0.05, (
            f"Step 2 Python oracle mismatch (i32): diff={step2_diff} lse={step2_lse_diff} cos={step2_cos}"
        )
    else:
        assert step2_cos > 0.9999999 and step2_lse_diff < 1e-3, (
            f"Step 2 Python oracle mismatch (fp16): diff={step2_diff} lse={step2_lse_diff} cos={step2_cos}"
        )
    assert cos > 0.95, f"Low cosine similarity vs FP64 ref: {cos}"


@_cpu_mark
def test_shuffled_page_table_and_split_kv():
    """Verify Page-0 Seeded Split-KV (Exact & BLASST) on dual-socket 2x12C with shuffled 128-token page table."""
    q_head_num, kv_head_num = 32, 8
    kv_len = 8349  # 65 full 128-token pages + 29 tail tokens (131 subpages >= 128 triggers Split-KV for Exact & BLASST)
    max_pages = 96
    scale = 1.0 / math.sqrt(128.0)

    # 2 NUMA nodes x 12 threads/socket -> local_hq = 16, local_threads = 12 -> Split-KV active
    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(2, 12))
    cfg_nosplit = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, max_pages, 0.0, 0, cpuinfer.backend_)
    cfg_split = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, max_pages, 0.0, 1, cpuinfer.backend_)
    op_nosplit = lut_kv.TP_LUT_KV(cfg_nosplit)
    op_split = lut_kv.TP_LUT_KV(cfg_split)

    q, k, v = make_realistic_qkv(
        q_len=1, kv_len=kv_len, q_head_num=q_head_num, kv_head_num=kv_head_num, seed=202, head_seed=202
    )
    g = torch.Generator(device="cpu").manual_seed(777)
    page_table = torch.randperm(max_pages, generator=g, dtype=torch.int32).contiguous()

    for op in (op_nosplit, op_split):
        op.calibrate_layer(0, k.data_ptr(), min(kv_len, 2048), lut_kv.LUTKVDtype.FP32)
        op.append_kv(0, k.data_ptr(), v.data_ptr(), kv_len, page_table.data_ptr(), 0, lut_kv.LUTKVDtype.FP32)

    ref_out, ref_lse = reference_attention_f32(q, k, v, scale)
    mu_k_8k, sigma_k_8k = _compute_lutattn_mu_sigma(k[: min(kv_len, 2048)], calib_skip=4)
    step2_ex_out, step2_ex_lse = reference_lutattn_nf2_step2(
        q, k, v, mu_k_8k, scale, blasst_a=0.0, sigma_k=sigma_k_8k
    )
    step2_bl_out, _ = reference_lutattn_nf2_step2(
        q, k, v, mu_k_8k, scale, blasst_a=1.0, sigma_k=sigma_k_8k
    )

    # 1. Exact mode (`blasst_a = 0.0`)
    out_ns = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    out_sp = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    lse_ns = torch.empty((1, q_head_num), dtype=torch.float32)
    lse_sp = torch.empty((1, q_head_num), dtype=torch.float32)
    op_nosplit.forward(0, q.data_ptr(), out_ns.data_ptr(), lse_ns.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, 0.0, lut_kv.LUTKVDtype.FP32)
    op_split.forward(0, q.data_ptr(), out_sp.data_ptr(), lse_sp.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, 0.0, lut_kv.LUTKVDtype.FP32)

    cos_ns_s2, _ = cosine_and_rel_l2(out_ns, step2_ex_out)
    diff_ns_s2 = float(torch.max(torch.abs(out_ns - step2_ex_out)))
    lse_ns_s2 = float(torch.max(torch.abs(lse_ns - step2_ex_lse)))
    cos_sp_vs_ns, rel_sp_vs_ns = cosine_and_rel_l2(out_sp, out_ns)
    exact_lse_diff = float(torch.max(torch.abs(lse_ns - lse_sp)))
    cos_ex, rel_ex = cosine_and_rel_l2(out_sp, ref_out)
    cos_ns, _ = cosine_and_rel_l2(out_ns, ref_out)
    print(
        f"[split_kv exact] nosplit_vs_step2=(cos={cos_ns_s2:.8f}, diff={diff_ns_s2:.2e}, lse={lse_ns_s2:.2e}) | "
        f"split_vs_nosplit cos={cos_sp_vs_ns:.6f} rel_l2={rel_sp_vs_ns:.5f} lse_diff={exact_lse_diff:.2e} | "
        f"vs_fp64 cos={cos_ex:.6f} (nosplit={cos_ns:.6f}) rel_l2={rel_ex:.4f}"
    )
    use_int_nf2 = os.environ.get("LUT_KV_DISABLE_INT", "0") != "1"
    if use_int_nf2:
        assert cos_ns_s2 > 0.9999 and lse_ns_s2 < 0.05, (
            f"Shuffled page_table nosplit diverged from Step 2 oracle (i32): cos={cos_ns_s2} diff={diff_ns_s2}"
        )
    else:
        assert cos_ns_s2 > 0.99999999 and diff_ns_s2 < 5e-4 and lse_ns_s2 < 5e-4, (
            f"Shuffled page_table nosplit diverged from Step 2 oracle (fp16): cos={cos_ns_s2} diff={diff_ns_s2}"
        )
    assert cos_sp_vs_ns > 0.997, f"Exact Split-KV drifted from nosplit: {cos_sp_vs_ns}"
    assert exact_lse_diff < 0.08, f"Exact Split-KV LSE mismatch: {exact_lse_diff}"
    assert cos_ex > 0.93, f"Exact cosine too low: {cos_ex}"

    # 2. BLASST mode (`blasst_a = 1.0`)
    out_ns_b = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    out_sp_b = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    op_nosplit.forward(0, q.data_ptr(), out_ns_b.data_ptr(), 0, 1, page_table.data_ptr(), kv_len, scale, 1.0, lut_kv.LUTKVDtype.FP32)
    op_split.forward(0, q.data_ptr(), out_sp_b.data_ptr(), 0, 1, page_table.data_ptr(), kv_len, scale, 1.0, lut_kv.LUTKVDtype.FP32)

    cos_ns_b_s2, _ = cosine_and_rel_l2(out_ns_b, step2_bl_out)
    diff_ns_b_s2 = float(torch.max(torch.abs(out_ns_b - step2_bl_out)))
    cos_b_vs_ns, rel_b_vs_ns = cosine_and_rel_l2(out_sp_b, out_ns_b)
    cos_b_ref, rel_b_ref = cosine_and_rel_l2(out_sp_b, ref_out)
    print(
        f"[split_kv blasst] nosplit_vs_step2=(cos={cos_ns_b_s2:.8f}, diff={diff_ns_b_s2:.2e}) | "
        f"split_vs_nosplit cos={cos_b_vs_ns:.6f} rel_l2={rel_b_vs_ns:.5f} | "
        f"vs_fp64 cos={cos_b_ref:.6f} rel_l2={rel_b_ref:.4f}"
    )
    if use_int_nf2:
        assert cos_ns_b_s2 > 0.9999, (
            f"BLASST nosplit diverged from Step 2 oracle (i32): cos={cos_ns_b_s2} diff={diff_ns_b_s2}"
        )
    else:
        assert cos_ns_b_s2 > 0.99999999 and diff_ns_b_s2 < 5e-4, (
            f"BLASST nosplit diverged from Step 2 oracle (fp16): cos={cos_ns_b_s2} diff={diff_ns_b_s2}"
        )
    assert cos_b_vs_ns > 0.997, f"BLASST Page-0 Seeded Split-KV drifted from nosplit: {cos_b_vs_ns}"
    assert cos_b_ref > 0.93, f"BLASST cosine vs ref too low: {cos_b_ref}"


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
        cfg = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, 16, 0.0, 1, cpuinfer.backend_)
        op = lut_kv.TP_LUT_KV(cfg)
        q_t = q_f32.to(td).contiguous()
        k_t = k_f32.to(td).contiguous()
        v_t = v_f32.to(td).contiguous()

        op.calibrate_layer(0, k_t.data_ptr(), kv_len, kt_dt)
        op.append_kv(0, k_t.data_ptr(), v_t.data_ptr(), kv_len, page_table.data_ptr(), 0, kt_dt)
        mu_t, sigma_t = _compute_lutattn_mu_sigma(k_t.to(torch.float32), calib_skip=4)
        step2_ref_16, _ = reference_lutattn_nf2_step2(
            q_t.to(torch.float32),
            k_t.to(torch.float32),
            v_t.to(torch.float32),
            mu_t,
            scale,
            0.0,
            sigma_k=sigma_t,
        )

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
        cos_s2_1, _ = cosine_and_rel_l2(out1.float(), step2_ref_16[:1])
        cos_s2_16, _ = cosine_and_rel_l2(out16.float(), step2_ref_16)
        print(
            f"[dtype {name}] decode cos={cos1:.6f} (vs_step2={cos_s2_1:.7f}) | "
            f"prefill16 cos={cos16:.6f} (vs_step2={cos_s2_16:.7f}) | "
            f"row0_diff={row0_diff:.2e} lse0_diff={lse0_diff:.2e}"
        )
        use_int_nf2 = os.environ.get("LUT_KV_DISABLE_INT", "0") != "1"
        s2_lim = 0.9998 if use_int_nf2 else (0.999999 if name == "FP32" else 0.9999)
        assert cos_s2_1 > s2_lim, f"{name} vs Step 2 oracle decode mismatch: {cos_s2_1}"
        assert cos_s2_16 > s2_lim, f"{name} vs Step 2 oracle prefill16 mismatch: {cos_s2_16}"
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
    cfg = lut_kv.LUTKVConfig(2, q_head_num, kv_head_num, 32, 1.0, 1, cpuinfer.backend_)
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
def test_edge_lengths_and_memory_bpw():
    """Verify all-quantized edge kv_len around subpage (64) & page (128) boundaries + constant 3.375 bpw."""
    q_head_num, kv_head_num = 8, 2
    scale = 1.0 / math.sqrt(128.0)

    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(1, 4))

    # KTransformers LUTKVConfig & KTLutKVCache must NEVER expose or adapt `sink_tokens` (`S`) or `residual_length` (`R`).
    assert not hasattr(lut_kv.LUTKVConfig(), "sink_tokens")
    assert not hasattr(lut_kv.LUTKVConfig(), "residual_length")

    for k_bits, expected_bpw, min_cos in ((2, 3.375, 0.85), (1, 2.875, 0.60)):
        cfg = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, 16, 0.0, 1, cpuinfer.backend_, 128, k_bits)
        assert cfg.page_size == 128 and cfg.k_bits == k_bits
        op = lut_kv.TP_LUT_KV(cfg)
        assert op.k_bits() == k_bits

        for kv_len in (1, 4, 17, 63, 64, 65, 127, 128, 129, 257):
            _, k_cal, _ = make_realistic_qkv(
                q_len=1,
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
            op.calibrate_layer(0, k_cal.data_ptr(), 128, lut_kv.LUTKVDtype.FP32)
            op.append_kv(0, k.data_ptr(), v.data_ptr(), kv_len, 0, 0, lut_kv.LUTKVDtype.FP32)
            out = torch.empty((1, q_head_num, 128), dtype=torch.float32)
            lse = torch.empty((1, q_head_num), dtype=torch.float32)
            op.forward(0, q.data_ptr(), out.data_ptr(), lse.data_ptr(), 1, 0, kv_len, scale, 0.0, lut_kv.LUTKVDtype.FP32)
            mu_cal, sigma_cal = _compute_lutattn_mu_sigma(k_cal, calib_skip=4)
            s2_out, s2_lse = reference_lutattn_nf2_step2(
                q, k, v, mu_cal, scale, blasst_a=0.0, k_bits=k_bits, sigma_k=sigma_cal
            )
            s2_cos, _ = cosine_and_rel_l2(out, s2_out)
            s2_diff = float(torch.max(torch.abs(out - s2_out)))
            ref_out, ref_lse = reference_attention_f32(q, k, v, scale)
            cos, rel_l2 = cosine_and_rel_l2(out, ref_out)
            bpw = op.kv_bpw(kv_len)
            lse_err = float(torch.max(torch.abs(lse - ref_lse)))
            print(
                f"[edge k_bits={k_bits} kv_len={kv_len:3d}] vs_step2=(cos={s2_cos:.8f}, diff={s2_diff:.2e}) | "
                f"vs_fp64 cos={cos:.6f}, rel_l2={rel_l2:.4f}, lse_err={lse_err:.3f}, bpw={bpw:.4f}"
            )
            assert abs(bpw - expected_bpw) < 1e-6, f"Expected constant {expected_bpw} bpw at kv_len={kv_len}, got {bpw}"
            use_int_nf2 = (k_bits == 2) and (os.environ.get("LUT_KV_DISABLE_INT", "0") != "1")
            if use_int_nf2:
                assert s2_cos > 0.9995, f"Step 2 oracle mismatch (k_bits={k_bits}, i32) at kv_len={kv_len}: cos={s2_cos}"
            else:
                assert s2_cos > 0.999999 and s2_diff < 5e-3, f"Step 2 oracle mismatch (k_bits={k_bits}) at kv_len={kv_len}: diff={s2_diff}"
            assert cos > min_cos, f"All-quantized edge cosine too low (k_bits={k_bits}) at kv_len={kv_len}: {cos}"

        bpw_4k = op.kv_bpw(4096)
        print(
            f"[memory k_bits={k_bits}] avx512={op.has_avx512()}, neon_dotprod={lut_kv.has_neon_dotprod()}, "
            f"kv_bpw(4096)={bpw_4k:.4f} (expected {expected_bpw:.4f})"
        )
        assert abs(bpw_4k - expected_bpw) < 1e-6, f"Unexpected bpw at 4K: {bpw_4k}"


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
        "lut-kv": {"exact", "blasst", "nf1-exact", "nf1-blasst"},
    }
    accuracy_limits = {
        ("torch-sdpa", "fp32"): (0.99999, 1e-4),
        ("torch-sdpa", "bf16"): (0.999, 0.04),
        ("torch-sdpa", "fp16"): (0.999, 0.02),
        ("kvcache", "fp16"): (0.999, 0.01),
        ("kvcache", "q4_0"): (0.98, 0.16),
        ("kvcache", "q8_0"): (0.999, 0.02),
        ("lut-kv", "exact"): (0.90, 0.46),
        ("lut-kv", "blasst"): (0.90, 0.46),
        ("lut-kv", "nf1-exact"): (0.81, 0.68),
        ("lut-kv", "nf1-blasst"): (0.81, 0.68),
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
                assert row["cosine"] > 0.90, f"Wrapper chunked prefill cosine too low: {row}"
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

            op_1t = lut_kv.TP_LUT_KV(lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, max_pages, 0.0, 1, pool_1t.backend_))
            op_mt_ns = lut_kv.TP_LUT_KV(lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, max_pages, 0.0, 0, pool_mt.backend_))
            op_mt_sp = lut_kv.TP_LUT_KV(lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, max_pages, 0.0, 1, pool_mt.backend_))

            for op in (op_1t, op_mt_ns, op_mt_sp):
                op.calibrate_layer(
                    0, k.data_ptr(), min(kv_len, 2048), lut_kv.LUTKVDtype.FP32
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

                # Single-split paths (1T grouped vs MT nosplit subdivided) must be identical within 1 FP32 ULP
                assert float(torch.max(torch.abs(out_1t - out_ns))) < 5e-6
                assert float(torch.max(torch.abs(lse_1t - lse_ns))) < 5e-6

                # Multi-split vs 1T grouped & Step 2 Python oracle
                mu_gqa, sigma_gqa = _compute_lutattn_mu_sigma(k[: min(kv_len, 2048)], calib_skip=4)
                s2_out, _ = reference_lutattn_nf2_step2(
                    q, k, v, mu_gqa, scale, blasst_a=blasst_a, sigma_k=sigma_gqa
                )
                cos_1t_s2, _ = cosine_and_rel_l2(out_1t, s2_out)
                use_int_nf2 = os.environ.get("LUT_KV_DISABLE_INT", "0") != "1"
                assert cos_1t_s2 > (0.9998 if use_int_nf2 else 0.999999), f"1T grouped diverged from Step 2 oracle: {cos_1t_s2}"
                cos_sp, _ = cosine_and_rel_l2(out_sp, out_1t)
                cos_ref, _ = cosine_and_rel_l2(out_sp, ref_out)
                assert cos_sp > 0.997, f"Grouped Split-KV drifted: {cos_sp}"
                assert float(torch.max(torch.abs(lse_sp - lse_1t))) < 0.08
                assert cos_ref > 0.925, f"Low ref cosine: {cos_ref}"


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


def _compute_offline_lutattn_mu(k_cal: torch.Tensor, calib_skip: int = 4) -> torch.Tensor:
    """Compute `mu_k [H_kv, 128]` matching `calibrate_lutattn_kv` (`lutattn_nf2_v1`)."""
    n_k = k_cal.shape[0]
    k_slice = k_cal[calib_skip:] if n_k > calib_skip else k_cal
    return k_slice.to(torch.float64).mean(dim=0).to(torch.float32).contiguous()


@_cpu_mark
def test_external_lutattn_nf2_compatibility():
    """Verify legacy v1 (`mu_k`-only) & v2 (`mu_k`, `sigma_k`) calibration, runtime prefill pre-whitening
    parity with `benchmarks/kv_eval/kv_cache_hooks.py` (`LUTAttnCache`), and zero cross-sample leakage on `reset()`.
    """
    layer_num = 2
    q_head_num, kv_head_num = 16, 4
    scale = 1.0 / math.sqrt(128.0)
    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(2, 4))
    ext_hooks = _load_external_kv_cache_hooks()

    mu_layers = []
    sigma_layers = []
    for layer_idx in range(layer_num):
        _, k_cal, _ = make_realistic_qkv(
            64, 192, q_head_num, kv_head_num, seed=800 + layer_idx, head_seed=800 + layer_idx
        )
        mu_l, sigma_l = _compute_lutattn_mu_sigma(k_cal, calib_skip=4)
        mu_layers.append(mu_l)
        sigma_layers.append(sigma_l)
    mu_k = torch.stack(mu_layers, dim=0).contiguous()
    sigma_k = torch.stack(sigma_layers, dim=0).contiguous()

    with tempfile.TemporaryDirectory(prefix="lutattn_nf2_v1_") as tmp_dir:
        pt_path = os.path.join(tmp_dir, "lutattn_calib.pt")
        if ext_hooks is not None:
            ext_calib = ext_hooks.LUTAttnCalibration(mu_k=mu_k, meta={"test": True})
            ext_calib.save(pt_path)
        else:
            torch.save(
                {
                    "format": "lutattn_nf2_v1",
                    "mu_k": mu_k,
                    "had_sign_seed_base": 314159,
                },
                pt_path,
            )

        # Reject invalid / legacy format, wrong Hadamard sign seed, and negative sigma_k
        for bad_payload in (
            {"format": "lutattn_v1", "mu_k": mu_k},
            {"format": "lutattn_nf2_v1", "mu_k": mu_k, "had_sign_seed_base": 123},
            {"format": "lutattn_nf2_v2", "mu_k": mu_k, "sigma_k": -sigma_k},
        ):
            try:
                _ = KTLutKVCache(layer_num, q_head_num, kv_head_num, max_seq_len=512, cpuinfer=cpuinfer, calib_path=bad_payload)
                raise AssertionError(f"Expected bad calibration payload to fail: {bad_payload}")
            except ValueError:
                pass

        # 1. Verify legacy `lutattn_nf2_v1` (`mu_k`-only, unit sigma) loads cleanly & matches Step-2 oracle (sigma=None)
        cache_nf2 = KTLutKVCache(
            layer_num,
            q_head_num,
            kv_head_num,
            max_seq_len=512,
            cpuinfer=cpuinfer,
            calib_path=pt_path,
        )
        assert all(cache_nf2._layer_calibrated) and not any(cache_nf2._layer_calib_is_runtime)
        q_v1, k_v1, v_v1 = make_realistic_qkv(1, 97, q_head_num, kv_head_num, seed=855, head_seed=800)
        cache_nf2.op.append_kv(0, k_v1.data_ptr(), v_v1.data_ptr(), 97, 0, 0, lut_kv.LUTKVDtype.FP32)
        out_v1 = torch.empty((1, q_head_num, 128), dtype=torch.float32)
        cache_nf2.op.forward(0, q_v1.data_ptr(), out_v1.data_ptr(), 0, 1, 0, 97, scale, 0.0, lut_kv.LUTKVDtype.FP32)
        s2_v1, _ = reference_lutattn_nf2_step2(q_v1, k_v1, v_v1, mu_k[0], scale, blasst_a=0.0, sigma_k=None)
        cos_v1, _ = cosine_and_rel_l2(out_v1, s2_v1)
        assert cos_v1 > 0.999999, f"Legacy mu_k-only v1 mismatch: cos={cos_v1}"

        # 2. Verify explicit `(mu_k, sigma_k)` v2 payload matches Step-2 oracle with sigma_k
        cache_v2 = KTLutKVCache(
            layer_num,
            q_head_num,
            kv_head_num,
            max_seq_len=512,
            cpuinfer=cpuinfer,
            calib_path={"format": "lutattn_nf2_v2", "mu_k": mu_k, "sigma_k": sigma_k},
        )
        cache_v2.op.append_kv(0, k_v1.data_ptr(), v_v1.data_ptr(), 97, 0, 0, lut_kv.LUTKVDtype.FP32)
        out_v2 = torch.empty((1, q_head_num, 128), dtype=torch.float32)
        cache_v2.op.forward(0, q_v1.data_ptr(), out_v2.data_ptr(), 0, 1, 0, 97, scale, 0.0, lut_kv.LUTKVDtype.FP32)
        s2_v2, _ = reference_lutattn_nf2_step2(q_v1, k_v1, v_v1, mu_k[0], scale, blasst_a=0.0, sigma_k=sigma_k[0])
        cos_v2, _ = cosine_and_rel_l2(out_v2, s2_v2)
        use_int_nf2 = os.environ.get("LUT_KV_DISABLE_INT", "0") != "1"
        assert cos_v2 > (0.9998 if use_int_nf2 else 0.999999), f"Explicit (mu_k, sigma_k) v2 mismatch: cos={cos_v2}"

        # 3. Compare runtime prefill `(mu_k, sigma_k)` `KTLutKVCache(calib_skip_tokens=0)` vs external
        # `LUTAttnCache(sink=0, residual=0)` across both `k_bits=2` (3.375 bpw) and `k_bits=1` (2.875 bpw)
        for k_bits, min_ref_cos in ((2, 0.94), (1, 0.72)):
            for blasst_a, min_ext_cos in ((0.0, 0.999), (1.0, 0.995)):
                for kv_len in (53, 97, 128, 205):
                    kt_cache = KTLutKVCache(
                        layer_num=layer_num,
                        q_head_num=q_head_num,
                        kv_head_num=kv_head_num,
                        max_seq_len=512,
                        blasst_a=blasst_a,
                        cpuinfer=cpuinfer,
                        auto_calibrate_on_prefill=True,
                        calib_skip_tokens=0,
                        shuffle_page_pool=True,
                        k_bits=k_bits,
                    )
                    assert kt_cache.page_size == 128 and kt_cache.k_bits == k_bits

                    ext_cache = (
                        ext_hooks.LUTAttnCache(
                            group_size=32, residual_length=0, sink_tokens=0, k_bits=k_bits
                        )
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
                        assert cos_ref > min_ref_cos, f"Low ref cosine (k_bits={k_bits}) at L={kv_len}: {cos_ref}"

                        if ext_cache is not None:
                            ext_cache.update(k_b, v_b, layer_idx)
                            k_full, v_full = ext_cache.update(k_dec, v_dec, layer_idx)
                            ext_out, _ = ext_hooks.vc_mxfp4_attention_forward(
                                ext_mod, q_dec, k_full, v_full, None, scaling=scale
                            )
                            cos_ext, rel_ext = cosine_and_rel_l2(kt_out, ext_out)
                            print(
                                f"[ext_compat k={k_bits} a={blasst_a:.1f} L={kv_len:3d} lyr={layer_idx}] "
                                f"kt_vs_ext cos={cos_ext:.6f} rel_l2={rel_ext:.4f} | vs_fp64 cos={cos_ref:.6f}"
                            )
                            assert cos_ext >= min_ext_cos, (
                                f"KT vs external kv_cache_hooks mismatch (k={k_bits}, a={blasst_a}, L={kv_len}): cos={cos_ext}"
                            )
                expected_bpw = 2.875 if k_bits == 1 else 3.375
                assert abs(kt_cache.effective_bpw() - expected_bpw) < 1e-6

        # 4. Verify runtime prefill calibration clears completely on reset() (zero cross-sample leakage)
        kt_reuse = KTLutKVCache(
            layer_num=1, q_head_num=q_head_num, kv_head_num=kv_head_num, max_seq_len=512,
            blasst_a=0.0, cpuinfer=cpuinfer, shuffle_page_pool=False,
        )
        assert kt_reuse.auto_calibrate_on_prefill is True
        mod0 = SimpleNamespace(layer_idx=0)
        q_a, k_a, v_a = make_realistic_qkv(65, 65, q_head_num, kv_head_num, seed=1111, head_seed=1111)
        k_a[:, :, 0] *= 25.0
        k_a[:, :, 0] += 80.0
        q_b2, k_b2, v_b2 = make_realistic_qkv(65, 65, q_head_num, kv_head_num, seed=2222, head_seed=2222)
        k_b2[:, :, 7] *= 25.0
        k_b2[:, :, 7] -= 80.0

        for q_s, k_s, v_s in ((q_a, k_a, v_a),):
            q4, k4, v4 = (x.permute(1, 0, 2).unsqueeze(0).contiguous() for x in (q_s, k_s, v_s))
            kt_reuse.update(k4[:, :, :64, :], v4[:, :, :64, :], 0)
            _ = kt_lut_kv_attention_forward(mod0, q4[:, :, :64, :], k4[:, :, :64, :], v4[:, :, :64, :], None, scaling=scale)
            assert kt_reuse._layer_calibrated[0] and kt_reuse._layer_calib_is_runtime[0]

        kt_reuse.reset()
        assert not kt_reuse._layer_calibrated[0] and not kt_reuse._layer_calib_is_runtime[0]

        q4b, k4b, v4b = (x.permute(1, 0, 2).unsqueeze(0).contiguous() for x in (q_b2, k_b2, v_b2))
        kt_reuse.update(k4b[:, :, :64, :], v4b[:, :, :64, :], 0)
        _ = kt_lut_kv_attention_forward(mod0, q4b[:, :, :64, :], k4b[:, :, :64, :], v4b[:, :, :64, :], None, scaling=scale)
        kt_reuse.update(k4b[:, :, 64:65, :], v4b[:, :, 64:65, :], 0)
        out_reused, _ = kt_lut_kv_attention_forward(
            mod0, q4b[:, :, 64:65, :], k4b[:, :, 64:65, :], v4b[:, :, 64:65, :], None, scaling=scale
        )

        kt_fresh = KTLutKVCache(
            layer_num=1, q_head_num=q_head_num, kv_head_num=kv_head_num, max_seq_len=512,
            blasst_a=0.0, cpuinfer=cpuinfer, shuffle_page_pool=False,
        )
        kt_fresh.update(k4b[:, :, :64, :], v4b[:, :, :64, :], 0)
        _ = kt_lut_kv_attention_forward(mod0, q4b[:, :, :64, :], k4b[:, :, :64, :], v4b[:, :, :64, :], None, scaling=scale)
        kt_fresh.update(k4b[:, :, 64:65, :], v4b[:, :, 64:65, :], 0)
        out_fresh, _ = kt_lut_kv_attention_forward(
            mod0, q4b[:, :, 64:65, :], k4b[:, :, 64:65, :], v4b[:, :, 64:65, :], None, scaling=scale
        )
        leak_diff = float(torch.max(torch.abs(out_reused - out_fresh)))
        print(f"[ext_compat reset_no_leak] reused_vs_fresh_max_diff={leak_diff:.2e}")
        assert leak_diff == 0.0, f"Runtime prefill calibration leaked across reset(): diff={leak_diff}"

        # 5. Verify pre-whitening strictly beats mu_k-only on heavy anisotropic outlier channels (both NF2 & NF1)
        # Model realistic LLM/VLM RoPE outlier channels where K has 20x std and Q has 1/20x std (q_i * k_i = O(1)).
        q_aniso, k_aniso, v_aniso = make_realistic_qkv(1, 256, q_head_num, kv_head_num, seed=3141, head_seed=3141)
        k_aniso[:, :, [0, 7, 64]] *= 20.0
        q_aniso[:, :, [0, 7, 64]] /= 20.0
        ref_aniso, _ = reference_attention_f32(q_aniso, k_aniso, v_aniso, scale)
        mu_aniso, sigma_aniso = _compute_lutattn_mu_sigma(k_aniso, calib_skip=4)
        for kb in (2, 1):
            op_mu = lut_kv.TP_LUT_KV(lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, 8, 0.0, 1, cpuinfer.backend_, 128, kb))
            op_pw = lut_kv.TP_LUT_KV(lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, 8, 0.0, 1, cpuinfer.backend_, 128, kb))
            for hk in range(kv_head_num):
                op_mu.set_calib(0, hk, mu_aniso[hk].data_ptr())
            op_pw.calibrate_layer(0, k_aniso.data_ptr(), 256, lut_kv.LUTKVDtype.FP32, 4)
            op_mu.append_kv(0, k_aniso.data_ptr(), v_aniso.data_ptr(), 256, 0, 0, lut_kv.LUTKVDtype.FP32)
            op_pw.append_kv(0, k_aniso.data_ptr(), v_aniso.data_ptr(), 256, 0, 0, lut_kv.LUTKVDtype.FP32)
            out_mu = torch.empty((1, q_head_num, 128), dtype=torch.float32)
            out_pw = torch.empty((1, q_head_num, 128), dtype=torch.float32)
            op_mu.forward(0, q_aniso.data_ptr(), out_mu.data_ptr(), 0, 1, 0, 256, scale, 0.0, lut_kv.LUTKVDtype.FP32)
            op_pw.forward(0, q_aniso.data_ptr(), out_pw.data_ptr(), 0, 1, 0, 256, scale, 0.0, lut_kv.LUTKVDtype.FP32)
            cos_mu, rel_mu = cosine_and_rel_l2(out_mu, ref_aniso)
            cos_pw, rel_pw = cosine_and_rel_l2(out_pw, ref_aniso)
            print(
                f"[aniso prewhiten k={kb}] mu_only=(cos={cos_mu:.6f}, rel={rel_mu:.4f}) -> "
                f"prewhiten=(cos={cos_pw:.6f}, rel={rel_pw:.4f})"
            )
            assert cos_pw > cos_mu and rel_pw < rel_mu, (
                f"Pre-whitening did not improve anisotropic accuracy (k={kb}): "
                f"mu=({cos_mu:.5f},{rel_mu:.4f}) vs pw=({cos_pw:.5f},{rel_pw:.4f})"
            )

        # Incremental decode crossing 64 & 128 + mid-subpage crop(73) + chunked prefill (+45 -> 118) + decode(119)
        kt_inc = KTLutKVCache(
            layer_num=1, q_head_num=q_head_num, kv_head_num=kv_head_num, max_seq_len=512,
            blasst_a=0.0, cpuinfer=cpuinfer,
            calib_path={"format": "lutattn_nf2_v2", "mu_k": mu_k[:1], "sigma_k": sigma_k[:1]},
            shuffle_page_pool=True,
        )
        kt_bulk = KTLutKVCache(
            layer_num=1, q_head_num=q_head_num, kv_head_num=kv_head_num, max_seq_len=512,
            blasst_a=0.0, cpuinfer=cpuinfer,
            calib_path={"format": "lutattn_nf2_v2", "mu_k": mu_k[:1], "sigma_k": sigma_k[:1]},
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
        assert cos_chunk > 0.96, f"Chunked prefill LSE fusion after crop(73) degraded: {cos_chunk}"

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


@_cpu_mark
def test_blasst_longctx_skip_rate_and_shared_max():
    """Verify BLASST precision-floor threshold, shared row_max across Split-KV, and profile telemetry at 16K."""
    q_head_num, kv_head_num = 32, 8
    kv_len = 16384
    max_pages = kv_len // 128 + 2
    scale = 1.0 / math.sqrt(128.0)

    threads = min(8, max(2, _avail_cpu_count()))
    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(1, threads))
    op = lut_kv.TP_LUT_KV(lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, max_pages, 0.0, 1, cpuinfer.backend_))

    q, k, v = make_realistic_qkv(
        q_len=1, kv_len=kv_len, q_head_num=q_head_num, kv_head_num=kv_head_num, seed=1616, head_seed=1616
    )
    # Inject a strong interior needle at L // 3 (invisible to page 0 and page L-1) so Split-KV must
    # propagate `shared_row_max` across coprime-strided waves to prune surrounding background pages.
    needle_pos = kv_len // 3
    for hk in range(kv_head_num):
        q_mean = q[0, hk * 4 : (hk + 1) * 4].mean(dim=0)
        q_unit = q_mean / (q_mean.norm() + 1e-6)
        k[needle_pos, hk] = k[needle_pos, hk] + 18.0 * q_unit

    page_table = torch.arange(max_pages, dtype=torch.int32).contiguous()
    op.calibrate_layer(0, k.data_ptr(), 2048, lut_kv.LUTKVDtype.FP32)
    op.append_kv(0, k.data_ptr(), v.data_ptr(), kv_len, page_table.data_ptr(), 0, lut_kv.LUTKVDtype.FP32)

    out_ex = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    out_bl = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    lse_ex = torch.empty((1, q_head_num), dtype=torch.float32)
    lse_bl = torch.empty((1, q_head_num), dtype=torch.float32)

    op.set_profile_enabled(True)
    op.reset_profile()
    op.forward(0, q.data_ptr(), out_ex.data_ptr(), lse_ex.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, 0.0, lut_kv.LUTKVDtype.FP32)
    prof_ex = op.get_profile()
    assert prof_ex["pages_total"] == q_head_num * (kv_len // 64)
    assert prof_ex["pages_skipped"] == 0 and prof_ex["groups_skipped"] == 0

    op.reset_profile()
    op.forward(0, q.data_ptr(), out_bl.data_ptr(), lse_bl.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, 1.0, lut_kv.LUTKVDtype.FP32)
    prof_bl = op.get_profile()
    pg_skip = prof_bl["pages_skipped"] / max(1, prof_bl["pages_total"])
    grp_skip = prof_bl["groups_skipped"] / max(1, prof_bl["groups_total"])

    # Disable profiling and ensure counters stay frozen on subsequent calls.
    op.set_profile_enabled(False)
    op.forward(0, q.data_ptr(), out_bl.data_ptr(), 0, 1, page_table.data_ptr(), kv_len, scale, 1.0, lut_kv.LUTKVDtype.FP32)
    assert op.get_profile() == prof_bl

    cos_bl_ex, rel_bl_ex = cosine_and_rel_l2(out_bl, out_ex)
    lse_diff = float(torch.max(torch.abs(lse_bl - lse_ex)))
    print(
        f"[blasst 16K interior-needle] page_skip={pg_skip*100:.1f}%, grp_skip={grp_skip*100:.1f}%, "
        f"cos_vs_exact={cos_bl_ex:.6f}, rel_l2={rel_bl_ex:.4f}, lse_diff={lse_diff:.3e}"
    )
    assert grp_skip >= 0.40, f"Expected >= 40% BLASST group skip at 16K with interior peak, got {grp_skip*100:.1f}%"
    assert cos_bl_ex > 0.995, f"BLASST drifted too far from Exact at 16K: cos={cos_bl_ex}"
    assert lse_diff < 0.35, f"BLASST LSE drifted from Exact at 16K: {lse_diff}"


@_cpu_mark
def test_nf1_paged_split_kv_and_multi_q():
    """Verify NF1-IP (k_bits=1, 2.875 bpw) bulk vs incremental append, shuffled Split-KV (Exact & BLASST), and multi-Q."""
    q_head_num, kv_head_num = 32, 8
    kv_len = 8349
    max_pages = 96
    scale = 1.0 / math.sqrt(128.0)

    cpuinfer = kt_kernel_ext.CPUInfer(make_worker_pool_config(2, 12))
    cfg_ns = lut_kv.LUTKVConfig(2, q_head_num, kv_head_num, max_pages, 0.0, 0, cpuinfer.backend_, 128, 1)
    cfg_sp = lut_kv.LUTKVConfig(1, q_head_num, kv_head_num, max_pages, 0.0, 1, cpuinfer.backend_, 128, 1)
    op_ns = lut_kv.TP_LUT_KV(cfg_ns)
    op_sp = lut_kv.TP_LUT_KV(cfg_sp)
    assert op_ns.k_bits() == 1 and op_sp.k_bits() == 1
    assert abs(op_sp.kv_bpw(kv_len) - 2.875) < 1e-6

    q16, k, v = make_realistic_qkv(
        q_len=16, kv_len=kv_len, q_head_num=q_head_num, kv_head_num=kv_head_num, seed=212, head_seed=212
    )
    q = q16[:1].contiguous()
    g = torch.Generator(device="cpu").manual_seed(888)
    page_table = torch.randperm(max_pages, generator=g, dtype=torch.int32).contiguous()

    # Layer 0 bulk vs Layer 1 incremental across 64/128 boundaries on NF1-IP
    op_ns.calibrate_layer(0, k.data_ptr(), 2048, lut_kv.LUTKVDtype.FP32)
    op_ns.calibrate_layer(1, k.data_ptr(), 2048, lut_kv.LUTKVDtype.FP32)
    op_ns.append_kv(0, k.data_ptr(), v.data_ptr(), 283, page_table.data_ptr(), 0, lut_kv.LUTKVDtype.FP32)
    pos = 0
    for c in [1] * 135 + [13, 64, 20, 51]:
        op_ns.append_kv(
            1, k[pos : pos + c].contiguous().data_ptr(), v[pos : pos + c].contiguous().data_ptr(),
            c, page_table.data_ptr(), pos, lut_kv.LUTKVDtype.FP32,
        )
        pos += c
    out_b = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    out_i = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    op_ns.forward(0, q.data_ptr(), out_b.data_ptr(), 0, 1, page_table.data_ptr(), 283, scale, 0.0, lut_kv.LUTKVDtype.FP32)
    op_ns.forward(1, q.data_ptr(), out_i.data_ptr(), 0, 1, page_table.data_ptr(), 283, scale, 0.0, lut_kv.LUTKVDtype.FP32)
    assert float(torch.max(torch.abs(out_b - out_i))) < 1e-5

    # Full 8349-token Split-KV Exact & BLASST + Multi-Q (q_len=16 @ 1051 tokens) vs NF1-IP Step 2 oracle
    op_ns.reset_all()
    for op in (op_ns, op_sp):
        op.calibrate_layer(0, k.data_ptr(), 2048, lut_kv.LUTKVDtype.FP32)
        op.append_kv(0, k.data_ptr(), v.data_ptr(), kv_len, page_table.data_ptr(), 0, lut_kv.LUTKVDtype.FP32)

    mu_k_8k, sigma_k_8k = _compute_lutattn_mu_sigma(k[:2048], calib_skip=4)
    s2_ex_1, s2_ex_lse1 = reference_lutattn_nf2_step2(
        q, k, v, mu_k_8k, scale, blasst_a=0.0, k_bits=1, sigma_k=sigma_k_8k
    )
    s2_bl_1, _ = reference_lutattn_nf2_step2(
        q, k, v, mu_k_8k, scale, blasst_a=1.0, k_bits=1, sigma_k=sigma_k_8k
    )

    out_ns = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    out_sp = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    lse_ns = torch.empty((1, q_head_num), dtype=torch.float32)
    lse_sp = torch.empty((1, q_head_num), dtype=torch.float32)
    op_ns.forward(0, q.data_ptr(), out_ns.data_ptr(), lse_ns.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, 0.0, lut_kv.LUTKVDtype.FP32)
    op_sp.forward(0, q.data_ptr(), out_sp.data_ptr(), lse_sp.data_ptr(), 1, page_table.data_ptr(), kv_len, scale, 0.0, lut_kv.LUTKVDtype.FP32)

    cos_ns_s2, _ = cosine_and_rel_l2(out_ns, s2_ex_1)
    diff_ns_s2 = float(torch.max(torch.abs(out_ns - s2_ex_1)))
    lse_ns_s2 = float(torch.max(torch.abs(lse_ns - s2_ex_lse1)))
    cos_sp_ns, _ = cosine_and_rel_l2(out_sp, out_ns)
    assert cos_ns_s2 > 0.99999999 and diff_ns_s2 < 5e-5 and lse_ns_s2 < 1e-3
    assert cos_sp_ns > 0.997 and float(torch.max(torch.abs(lse_ns - lse_sp))) < 0.08

    out_ns_b = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    out_sp_b = torch.empty((1, q_head_num, 128), dtype=torch.float32)
    op_ns.forward(0, q.data_ptr(), out_ns_b.data_ptr(), 0, 1, page_table.data_ptr(), kv_len, scale, 1.0, lut_kv.LUTKVDtype.FP32)
    op_sp.forward(0, q.data_ptr(), out_sp_b.data_ptr(), 0, 1, page_table.data_ptr(), kv_len, scale, 1.0, lut_kv.LUTKVDtype.FP32)
    cos_ns_b_s2, _ = cosine_and_rel_l2(out_ns_b, s2_bl_1)
    cos_sp_b_ns, _ = cosine_and_rel_l2(out_sp_b, out_ns_b)
    assert cos_ns_b_s2 > 0.99999999 and float(torch.max(torch.abs(out_ns_b - s2_bl_1))) < 5e-5
    assert cos_sp_b_ns > 0.997

    kv_mq = 1051
    s2_ex_16, s2_ex_lse16 = reference_lutattn_nf2_step2(
        q16, k[:kv_mq], v[:kv_mq], mu_k_8k, scale, blasst_a=0.0, k_bits=1, sigma_k=sigma_k_8k
    )
    out_mq = torch.empty((16, q_head_num, 128), dtype=torch.float32)
    lse_mq = torch.empty((16, q_head_num), dtype=torch.float32)
    op_sp.forward(0, q16.data_ptr(), out_mq.data_ptr(), lse_mq.data_ptr(), 16, page_table.data_ptr(), kv_mq, scale, 0.0, lut_kv.LUTKVDtype.FP32)
    cos_mq_s2, _ = cosine_and_rel_l2(out_mq, s2_ex_16)
    lse_mq_diff = float(torch.max(torch.abs(lse_mq - s2_ex_lse16)))
    print(
        f"[nf1 split_kv+multi_q] exact_s2_cos={cos_ns_s2:.8f} split_cos={cos_sp_ns:.6f} "
        f"blasst_split_cos={cos_sp_b_ns:.6f} multi_q16_s2_cos={cos_mq_s2:.8f} lse_diff={lse_mq_diff:.2e}"
    )
    assert cos_mq_s2 > 0.99999999 and lse_mq_diff < 1e-3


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
        test_external_lutattn_nf2_compatibility,
        test_blasst_longctx_skip_rate_and_shared_max,
        test_nf1_paged_split_kv_and_multi_q,
    ]
    for fn in tests:
        print(f"\n>>> Running {fn.__name__} ...")
        fn()
        print(f"<<< {fn.__name__}: PASSED")
    print("\n" + "=" * 72)
    print("ALL LUT-KV TESTS PASSED")
    print("=" * 72)
