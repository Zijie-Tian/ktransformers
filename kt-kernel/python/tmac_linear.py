# KT-Kernel T-MAC Lookup-Table Linear & GPTQ Loader
# SPDX-License-Identifier: Apache-2.0

"""
High-level PyTorch wrappers for KTransformers' CPU T-MAC LUT-based mixed-precision
Linear operator (`kt_kernel_ext.tmac.TMACLinear`) and head-to-head baseline wrapper
for KTransformers' internal `llamafile` GGML `Q4_0` Linear (`kt_kernel_ext.linear.Linear`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import types
from typing import Dict, List, Optional, Sequence, Tuple

from safetensors import safe_open
import torch
import torch.nn as nn

_KT_EXT_CACHE = None


def get_kt_kernel_ext():
    """Load `kt_kernel_ext` from the installed package or local `kt-kernel/build` tree."""
    global _KT_EXT_CACHE
    if _KT_EXT_CACHE is not None:
        return _KT_EXT_CACHE

    if __package__:
        try:
            from . import kt_kernel_ext as _ext  # type: ignore[attr-defined]

            _KT_EXT_CACHE = _ext
            return _ext
        except Exception:
            pass

    try:
        import kt_kernel_ext as _ext

        _KT_EXT_CACHE = _ext
        return _ext
    except ImportError:
        pass

    kt_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    build_dir = os.path.join(kt_root, "build")
    if os.path.isdir(build_dir) and build_dir not in sys.path:
        sys.path.insert(0, build_dir)
    import kt_kernel_ext as _ext

    _KT_EXT_CACHE = _ext
    return _ext


def available_numa_nodes() -> List[int]:
    if not hasattr(os, "sched_getaffinity"):
        return [0]
    cpus = os.sched_getaffinity(0)
    nodes = {
        int(node.name[4:])
        for cpu in cpus
        for node in Path(f"/sys/devices/system/cpu/cpu{cpu}").glob("node[0-9]*")
    }
    return sorted(nodes) or [0]


def create_cpuinfer(
    num_threads: int,
    numa_nodes: Optional[Sequence[int]] = None,
):
    """Create a dedicated `CPUInfer` (`WorkerPool`) pinned to the requested NUMA topology."""
    if num_threads < 1:
        raise ValueError(f"num_threads must be >= 1, got {num_threads}")
    ext = get_kt_kernel_ext()
    cfg = ext.WorkerPoolConfig()
    nodes = list(numa_nodes) if numa_nodes is not None else available_numa_nodes()
    subpool_count = min(len(nodes), num_threads)
    cfg.subpool_count = subpool_count
    cfg.subpool_numa_map = [nodes[i] for i in range(subpool_count)]
    cfg.subpool_thread_count = [
        num_threads // subpool_count + (1 if i < (num_threads % subpool_count) else 0)
        for i in range(subpool_count)
    ]
    return ext.CPUInfer(cfg)


def dequantize_gptq_tensors(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: Optional[torch.Tensor] = None,
    bits: int = 2,
    group_size: int = 64,
    sym: bool = False,
    gptq_v2: bool = True,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """
    Exact reference dequantization of HuggingFace GPTQ tensors into `[out_features, in_features]`.
      - `qweight`: `[K // (32 // bits), M]` int32
      - `scales` : `[K // group_size, M]` float16/bfloat16/float32
      - `qzeros` : `[K // group_size, M // (32 // bits)]` int32 (ignored when `sym=True`)
    """
    if bits not in (1, 2, 4):
        raise ValueError(f"Vectorized GPTQ reference unpack expects bits in {{1, 2, 4}}, got {bits}")
    pack_factor = 32 // bits
    mask = (1 << bits) - 1
    k_packed, m = qweight.shape
    k = k_packed * pack_factor

    shifts = torch.arange(0, 32, bits, device=qweight.device, dtype=torch.int32)
    # [k_packed, pack_factor, M] -> [K, M]
    w_int = ((qweight.unsqueeze(1) >> shifts.view(1, pack_factor, 1)) & mask).reshape(k, m).to(torch.float32)

    sc_f32 = scales.to(torch.float32)  # [K // gs, M]
    if group_size == -1:
        eff_gs = k
    else:
        eff_gs = group_size

    if not sym and qzeros is not None:
        z_int = ((qzeros.unsqueeze(2) >> shifts.view(1, 1, pack_factor)) & mask).reshape(k // eff_gs, m)
        if not gptq_v2:
            z_int = z_int + 1
        z_f32 = z_int.to(torch.float32)
    else:
        z_f32 = torch.full((k // eff_gs, m), float(1 << (bits - 1)), device=qweight.device, dtype=torch.float32)

    sc_expanded = sc_f32.repeat_interleave(eff_gs, dim=0)
    z_expanded = z_f32.repeat_interleave(eff_gs, dim=0)
    w_deq = (w_int - z_expanded) * sc_expanded  # [K, M]
    return w_deq.t().contiguous().to(out_dtype)  # [M, K]


def _torch_dtype_to_tmac(dt: torch.dtype):
    ext = get_kt_kernel_ext()
    if dt == torch.float16:
        return ext.tmac.TMACDtype.FP16
    if dt == torch.bfloat16:
        return ext.tmac.TMACDtype.BF16
    if dt == torch.float32:
        return ext.tmac.TMACDtype.FP32
    raise ValueError(f"Unsupported dtype for KTMACLinear: {dt}")


class KTMACLinear(nn.Module):
    """T-MAC LUT-based mixed-precision Linear module backed by `kt_kernel_ext.tmac.TMACLinear`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int = 2,
        group_size: int = 64,
        zero_point: bool = True,
        gptq_v2: bool = True,
        max_qlen: int = 4096,
        pool=None,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        ext = get_kt_kernel_ext()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.zero_point = zero_point
        self.gptq_v2 = gptq_v2

        cfg = ext.tmac.TMACLinearConfig(
            input_size=in_features,
            output_size=out_features,
            bits=bits,
            group_size=group_size,
            zero_point=zero_point,
            gptq_v2=gptq_v2,
            max_qlen=max_qlen,
            pool=pool,
        )
        self._op = ext.tmac.TMACLinear(cfg)
        if bias is not None:
            self.register_buffer("bias", bias.detach().cpu().contiguous())
        else:
            self.bias = None

    @classmethod
    def from_gptq_tensors(
        cls,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        qzeros: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        bits: int = 2,
        group_size: int = 64,
        sym: bool = False,
        gptq_v2: bool = True,
        max_qlen: int = 4096,
        pool=None,
        warm_up: bool = False,
    ) -> "KTMACLinear":
        if (qweight.shape[0] * 32) % bits != 0:
            raise ValueError(f"qweight rows ({qweight.shape[0]}) * 32 must be divisible by bits ({bits})")
        in_features = (qweight.shape[0] * 32) // bits
        out_features = qweight.shape[1]
        has_zp = (not sym) and (qzeros is not None) and (group_size != -1)

        mod = cls(
            in_features=in_features,
            out_features=out_features,
            bits=bits,
            group_size=group_size,
            zero_point=has_zp,
            gptq_v2=gptq_v2,
            max_qlen=max_qlen,
            pool=pool,
            bias=bias,
        )
        qw_cpu = qweight.detach().cpu().to(torch.int32).contiguous()
        sc_cpu = scales.detach().cpu().contiguous()
        qz_ptr = 0
        qz_cpu = None
        if has_zp:
            assert qzeros is not None
            qz_cpu = qzeros.detach().cpu().to(torch.int32).contiguous()
            qz_ptr = qz_cpu.data_ptr()

        mod._op.load_gptq_weights(
            qw_cpu.data_ptr(),
            sc_cpu.data_ptr(),
            qz_ptr,
            _torch_dtype_to_tmac(sc_cpu.dtype),
        )
        if warm_up:
            mod._op.warm_up()
        return mod

    @property
    def packed_weight_bytes(self) -> int:
        return int(self._op.packed_weight_bytes())

    @property
    def effective_bpw(self) -> float:
        return float(self._op.effective_bpw())

    @property
    def tiling_info(self) -> Dict[str, object]:
        return dict(self._op.tiling_info())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        if orig_shape[-1] != self.in_features:
            raise ValueError(f"Expected input last dim {self.in_features}, got {orig_shape[-1]}")
        x_2d = x.contiguous().view(-1, self.in_features)
        qlen = x_2d.shape[0]
        out_2d = torch.empty((qlen, self.out_features), dtype=x_2d.dtype, device="cpu")
        if qlen > 0:
            self._op.forward(qlen, x_2d.data_ptr(), out_2d.data_ptr(), _torch_dtype_to_tmac(x_2d.dtype))
        if self.bias is not None:
            out_2d.add_(self.bias.to(out_2d.dtype))
        return out_2d.view(*orig_shape[:-1], self.out_features)


class KTMACFusedLinear(nn.Module):
    """
    Shared-LUT fused multi-projection T-MAC Linear module (e.g., fused `QKV` or fused `Gate+Up`).
    Builds the activation LUT once and executes a single `WorkerPool` dispatch that writes directly
    into separate contiguous output tensors (`forward_split2` / `forward_split3`) with zero copies.
    """

    def __init__(
        self,
        in_features: int,
        split_sizes: Sequence[int],
        bits: int = 2,
        group_size: int = 64,
        zero_point: bool = True,
        gptq_v2: bool = True,
        max_qlen: int = 4096,
        pool=None,
        biases: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ):
        super().__init__()
        if len(split_sizes) not in (2, 3):
            raise ValueError(f"KTMACFusedLinear supports 2 or 3 fused projections, got {len(split_sizes)}")
        ext = get_kt_kernel_ext()
        self.in_features = in_features
        self.split_sizes = [int(s) for s in split_sizes]
        self.out_features = sum(self.split_sizes)
        self.bits = bits
        self.group_size = group_size
        self.zero_point = zero_point
        self.gptq_v2 = gptq_v2

        cfg = ext.tmac.TMACLinearConfig(
            input_size=in_features,
            output_size=self.out_features,
            bits=bits,
            group_size=group_size,
            zero_point=zero_point,
            gptq_v2=gptq_v2,
            max_qlen=max_qlen,
            pool=pool,
            split_sizes=self.split_sizes,
        )
        self._op = ext.tmac.TMACLinear(cfg)

        self.has_any_bias = False
        self._biases: List[Optional[torch.Tensor]] = [None] * len(self.split_sizes)
        if biases is not None:
            for idx, b in enumerate(biases):
                if b is not None:
                    b_cpu = b.detach().cpu().contiguous()
                    self.register_buffer(f"bias_{idx}", b_cpu)
                    self._biases[idx] = b_cpu
                    self.has_any_bias = True

        # Transient per-step cache for zero-invasive leader/follower module calls
        self._cached_input: Optional[torch.Tensor] = None
        self._cached_ptr: int = 0
        self._cached_shape: Tuple[int, ...] = ()
        self._cached_dtype: Optional[torch.dtype] = None
        self._cached_version: int = -1
        self._pending_outputs: List[Optional[torch.Tensor]] = [None] * len(self.split_sizes)
        self._pending_remaining: int = 0

    @classmethod
    def from_gptq_tensors_list(
        cls,
        qweights: Sequence[torch.Tensor],
        scales_list: Sequence[torch.Tensor],
        qzeros_list: Optional[Sequence[Optional[torch.Tensor]]] = None,
        biases: Optional[Sequence[Optional[torch.Tensor]]] = None,
        bits: int = 2,
        group_size: int = 64,
        sym: bool = False,
        gptq_v2: bool = True,
        max_qlen: int = 4096,
        pool=None,
        warm_up: bool = False,
    ) -> "KTMACFusedLinear":
        if len(qweights) != len(scales_list) or len(qweights) not in (2, 3):
            raise ValueError("from_gptq_tensors_list expects 2 or 3 matching GPTQ projection tuples")
        k_packed = qweights[0].shape[0]
        if (k_packed * 32) % bits != 0:
            raise ValueError(f"qweight rows ({k_packed}) * 32 must be divisible by bits ({bits})")
        for qw in qweights:
            if qw.shape[0] != k_packed:
                raise ValueError("All fused projections must share the same in_features")
        in_features = (k_packed * 32) // bits
        split_sizes = [int(qw.shape[1]) for qw in qweights]
        has_zp = (not sym) and (qzeros_list is not None) and all(qz is not None for qz in qzeros_list) and (
            group_size != -1
        )

        mod = cls(
            in_features=in_features,
            split_sizes=split_sizes,
            bits=bits,
            group_size=group_size,
            zero_point=has_zp,
            gptq_v2=gptq_v2,
            max_qlen=max_qlen,
            pool=pool,
            biases=biases,
        )

        qw_cat = torch.cat([qw.detach().cpu().to(torch.int32) for qw in qweights], dim=1).contiguous()
        sc_cat = torch.cat([sc.detach().cpu() for sc in scales_list], dim=1).contiguous()
        qz_ptr = 0
        qz_cat = None
        if has_zp:
            assert qzeros_list is not None
            qz_cat = torch.cat([qz.detach().cpu().to(torch.int32) for qz in qzeros_list if qz is not None], dim=1).contiguous()
            qz_ptr = qz_cat.data_ptr()

        mod._op.load_gptq_weights(
            qw_cat.data_ptr(),
            sc_cat.data_ptr(),
            qz_ptr,
            _torch_dtype_to_tmac(sc_cat.dtype),
        )
        if warm_up:
            mod._op.warm_up()
        return mod

    @property
    def packed_weight_bytes(self) -> int:
        return int(self._op.packed_weight_bytes())

    @property
    def effective_bpw(self) -> float:
        return float(self._op.effective_bpw())

    @property
    def tiling_info(self) -> Dict[str, object]:
        return dict(self._op.tiling_info())

    def forward_all(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        orig_shape = x.shape
        if orig_shape[-1] != self.in_features:
            raise ValueError(f"Expected input last dim {self.in_features}, got {orig_shape[-1]}")
        x_2d = x.contiguous().view(-1, self.in_features)
        qlen = x_2d.shape[0]
        dt = x_2d.dtype
        tmac_dt = _torch_dtype_to_tmac(dt)
        lead = orig_shape[:-1]

        # Fast 1-allocation decode path (qlen == 1): 1-row slices are strictly contiguous in PyTorch
        if qlen == 1 and not self.has_any_bias:
            buf = torch.empty((1, self.out_features), dtype=dt, device="cpu")
            self._op.forward(1, x_2d.data_ptr(), buf.data_ptr(), tmac_dt)
            if len(self.split_sizes) == 2:
                m0, m1 = self.split_sizes
                return (
                    buf[:, :m0].view(*lead, m0),
                    buf[:, m0:].view(*lead, m1),
                )
            m0, m1, m2 = self.split_sizes
            return (
                buf[:, :m0].view(*lead, m0),
                buf[:, m0 : m0 + m1].view(*lead, m1),
                buf[:, m0 + m1 :].view(*lead, m2),
            )

        outs_2d = [torch.empty((qlen, m_s), dtype=dt, device="cpu") for m_s in self.split_sizes]
        if qlen > 0:
            if len(outs_2d) == 2:
                self._op.forward_split2(qlen, x_2d.data_ptr(), outs_2d[0].data_ptr(), outs_2d[1].data_ptr(), tmac_dt)
            else:
                self._op.forward_split3(
                    qlen,
                    x_2d.data_ptr(),
                    outs_2d[0].data_ptr(),
                    outs_2d[1].data_ptr(),
                    outs_2d[2].data_ptr(),
                    tmac_dt,
                )
        if self.has_any_bias:
            for idx, b in enumerate(self._biases):
                if b is not None:
                    outs_2d[idx].add_(b.to(dt))
        return tuple(o.view(*lead, self.split_sizes[idx]) for idx, o in enumerate(outs_2d))

    def forward_swiglu(self, x: torch.Tensor) -> torch.Tensor:
        """Fused shared-LUT Gate+Up + in-register AVX2 SwiGLU (`SiLU(Gate(x)) * Up(x)`)."""
        if len(self.split_sizes) != 2 or self.split_sizes[0] != self.split_sizes[1] or self.has_any_bias:
            g, u = self.forward_all(x)
            return torch.nn.functional.silu(g) * u
        orig_shape = x.shape
        if orig_shape[-1] != self.in_features:
            raise ValueError(f"Expected input last dim {self.in_features}, got {orig_shape[-1]}")
        x_2d = x.contiguous().view(-1, self.in_features)
        qlen = x_2d.shape[0]
        m_half = self.split_sizes[0]
        out_2d = torch.empty((qlen, m_half), dtype=x_2d.dtype, device="cpu")
        if qlen > 0:
            self._op.forward_swiglu(qlen, x_2d.data_ptr(), out_2d.data_ptr(), _torch_dtype_to_tmac(x_2d.dtype))
        return out_2d.view(*orig_shape[:-1], m_half)

    def forward_part(self, x: torch.Tensor, split_idx: int) -> torch.Tensor:
        ver = -1 if x.is_inference() else x._version
        same_input = (
            self._cached_input is not None
            and (
                self._cached_input is x
                or (self._cached_ptr == x.data_ptr() and self._cached_shape == x.shape and self._cached_dtype == x.dtype)
            )
            and self._cached_version == ver
        )
        if same_input and self._pending_outputs[split_idx] is not None:
            out = self._pending_outputs[split_idx]
            self._pending_outputs[split_idx] = None
            self._pending_remaining -= 1
            if self._pending_remaining <= 0:
                self._cached_input = None
                self._cached_ptr = 0
                self._pending_remaining = 0
            assert out is not None
            return out

        outs = self.forward_all(x)
        n = len(self.split_sizes)
        self._cached_input = x
        self._cached_ptr = x.data_ptr()
        self._cached_shape = tuple(x.shape)
        self._cached_dtype = x.dtype
        self._cached_version = ver
        self._pending_remaining = n - 1
        for idx in range(n):
            self._pending_outputs[idx] = None if idx == split_idx else outs[idx]
        return outs[split_idx]

    def make_split_modules(self) -> List["KTMACFusedPart"]:
        return [KTMACFusedPart(self, idx) for idx in range(len(self.split_sizes))]


class KTMACFusedPart(nn.Module):
    """
    Drop-in `nn.Linear` replacement representing one output slice of a `KTMACFusedLinear`.
    Allows standard HuggingFace Attention (`q_proj`, `k_proj`, `v_proj`) and MLP (`gate_proj`, `up_proj`)
    to benefit from single-LUT single-dispatch fusion with zero model-class monkey-patching.
    """

    def __init__(self, fused: KTMACFusedLinear, split_idx: int):
        super().__init__()
        self.split_idx = split_idx
        self.in_features = fused.in_features
        self.out_features = fused.split_sizes[split_idx]
        if split_idx == 0:
            # Register as child submodule only on leader so `model.modules()` visits `fused` once
            self.fused = fused
        else:
            object.__setattr__(self, "_fused_ref", fused)

    @property
    def core(self) -> KTMACFusedLinear:
        return self.fused if self.split_idx == 0 else self._fused_ref  # type: ignore[attr-defined]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.core.forward_part(x, self.split_idx)


class KTQ40Linear(nn.Module):
    """
    KTransformers internal GGML `Q4_0` (`4.500 bpw` at `G = 32`) Linear baseline
    backed by `kt_kernel_ext.linear.Linear` (`operators/llamafile/linear.cpp`).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qweight_buf: torch.Tensor,
        pool,
        stride: int = 64,
        group_max_len: int = 4096,
        hidden_dtype: torch.dtype = torch.float16,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if pool is None:
            raise ValueError("KTQ40Linear requires a non-null WorkerPool (`cpuinfer.backend_`)")
        ext = get_kt_kernel_ext()
        self.in_features = in_features
        self.out_features = out_features
        self.pool = pool
        self.hidden_dtype = hidden_dtype
        self.stride = stride

        # Keep strong reference to GGML Q4_0 buffer because C++ Linear stores raw pointer `proj_`
        self.register_buffer("_qweight_buf", qweight_buf.contiguous(), persistent=False)

        if hidden_dtype == torch.float16:
            hidden_ggml = int(ext.linear.GGML_TYPE_F16)
        elif hidden_dtype == torch.bfloat16:
            hidden_ggml = int(ext.linear.GGML_TYPE_BF16)
        elif hidden_dtype == torch.float32:
            hidden_ggml = int(ext.linear.GGML_TYPE_F32)
        else:
            raise ValueError(f"Unsupported hidden_dtype for KTQ40Linear: {hidden_dtype}")

        proj_ggml = int(ext.linear.GGML_TYPE_Q4_0)
        cfg = ext.linear.LinearConfig(
            in_features,
            out_features,
            stride,
            group_max_len,
            self._qweight_buf.data_ptr(),
            proj_ggml,
            hidden_ggml,
        )
        self._op = ext.linear.Linear(cfg)
        if bias is not None:
            self.register_buffer("bias", bias.detach().cpu().contiguous())
        else:
            self.bias = None

    @classmethod
    def from_float_weight(
        cls,
        weight: torch.Tensor,
        pool,
        bias: Optional[torch.Tensor] = None,
        stride: int = 64,
        group_max_len: int = 4096,
        hidden_dtype: torch.dtype = torch.float16,
        warm_up: bool = False,
    ) -> "KTQ40Linear":
        ext = get_kt_kernel_ext()
        out_features, in_features = weight.shape
        # Pick largest cache-line-friendly stride dividing out_features that gives enough tasks
        chosen_stride = stride
        if out_features % chosen_stride != 0:
            for cand in (64, 32, 16):
                if out_features % cand == 0:
                    chosen_stride = cand
                    break
        w_f32 = weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
        ggml_q4_0 = ext.kvcache.ggml_type(int(ext.linear.GGML_TYPE_Q4_0))
        q4_buf = ext.utils.from_float(w_f32.data_ptr(), w_f32.numel(), ggml_q4_0)
        del w_f32
        mod = cls(
            in_features=in_features,
            out_features=out_features,
            qweight_buf=q4_buf,
            pool=pool,
            stride=chosen_stride,
            group_max_len=group_max_len,
            hidden_dtype=hidden_dtype,
            bias=bias,
        )
        if warm_up:
            mod._op.warm_up(pool)
        return mod

    @property
    def packed_weight_bytes(self) -> int:
        return int(self._qweight_buf.numel())

    @property
    def effective_bpw(self) -> float:
        return (self.packed_weight_bytes * 8.0) / float(self.in_features * self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        if x.dtype != self.hidden_dtype:
            x = x.to(self.hidden_dtype)
        x_2d = x.contiguous().view(-1, self.in_features)
        qlen = x_2d.shape[0]
        out_2d = torch.empty((qlen, self.out_features), dtype=self.hidden_dtype, device="cpu")
        if qlen > 0:
            self._op.forward(qlen, x_2d.data_ptr(), out_2d.data_ptr(), self.pool)
        if self.bias is not None:
            out_2d.add_(self.bias.to(out_2d.dtype))
        return out_2d.view(*orig_shape[:-1], self.out_features)


class KTFP16Linear(nn.Module):
    """
    KTransformers internal SIMD `FP16` (`16.000 bpw`) Linear operator backed by
    `kt_kernel_ext.linear.Linear` (`GGML_TYPE_F16`). Supports arbitrary `out_features`
    (including unaligned vocabulary sizes like `lm_head` = 128257) via zero-padded rows.
    """

    def __init__(
        self,
        weight_f16: torch.Tensor,
        pool,
        stride: int = 32,
        group_max_len: int = 4096,
        hidden_dtype: torch.dtype = torch.float16,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if pool is None:
            raise ValueError("KTFP16Linear requires a non-null WorkerPool (`cpuinfer.backend_`)")
        ext = get_kt_kernel_ext()
        out_features, in_features = weight_f16.shape
        self.in_features = in_features
        self.out_features = out_features
        self.padded_out_features = ((out_features + stride - 1) // stride) * stride
        self.pool = pool
        self.hidden_dtype = hidden_dtype
        self.stride = stride

        w_cpu = weight_f16.detach().to(device="cpu", dtype=torch.float16).contiguous()
        if self.padded_out_features != out_features:
            padded = torch.zeros((self.padded_out_features, in_features), dtype=torch.float16)
            padded[:out_features].copy_(w_cpu)
            w_cpu = padded
        self.register_buffer("_weight_buf", w_cpu, persistent=False)

        if hidden_dtype == torch.float16:
            hidden_ggml = int(ext.linear.GGML_TYPE_F16)
        elif hidden_dtype == torch.bfloat16:
            hidden_ggml = int(ext.linear.GGML_TYPE_BF16)
        elif hidden_dtype == torch.float32:
            hidden_ggml = int(ext.linear.GGML_TYPE_F32)
        else:
            raise ValueError(f"Unsupported hidden_dtype for KTFP16Linear: {hidden_dtype}")

        cfg = ext.linear.LinearConfig(
            in_features,
            self.padded_out_features,
            stride,
            group_max_len,
            self._weight_buf.data_ptr(),
            int(ext.linear.GGML_TYPE_F16),
            hidden_ggml,
        )
        self._op = ext.linear.Linear(cfg)
        if bias is not None:
            self.register_buffer("bias", bias.detach().cpu().contiguous())
        else:
            self.bias = None

    @property
    def packed_weight_bytes(self) -> int:
        return self.in_features * self.out_features * 2

    @property
    def effective_bpw(self) -> float:
        return 16.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        if x.dtype != self.hidden_dtype:
            x = x.to(self.hidden_dtype)
        x_2d = x.contiguous().view(-1, self.in_features)
        qlen = x_2d.shape[0]
        out_2d = torch.empty((qlen, self.padded_out_features), dtype=self.hidden_dtype, device="cpu")
        if qlen > 0:
            self._op.forward(qlen, x_2d.data_ptr(), out_2d.data_ptr(), self.pool)
        if self.padded_out_features != self.out_features:
            out_2d = out_2d[:, : self.out_features]
        if self.bias is not None:
            out_2d = out_2d + self.bias.to(out_2d.dtype)
        if out_2d.dtype != orig_dtype:
            out_2d = out_2d.to(orig_dtype)
        return out_2d.view(*orig_shape[:-1], self.out_features)


def _get_submodule(root: nn.Module, dotted_path: str) -> nn.Module:
    cur = root
    for p in dotted_path.split("."):
        cur = getattr(cur, p)
    return cur


def _bind_fused_llama_attn_forward(attn_mod: nn.Module, fused_qkv: KTMACFusedLinear) -> None:
    """Bind a 1-call fused QKV forward onto `LlamaAttention` to eliminate 3x `nn.Module.__call__` overhead."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, eager_attention_forward

    object.__setattr__(attn_mod, "_tmac_qkv", fused_qkv)

    def _fused_attn_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values=None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        if "past_key_value" in kwargs and past_key_values is None:
            past_key_values = kwargs.pop("past_key_value")
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        q, k, v = self._tmac_qkv.forward_all(hidden_states)
        query_states = q.view(hidden_shape).transpose(1, 2)
        key_states = k.view(hidden_shape).transpose(1, 2)
        value_states = v.view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        if hasattr(ALL_ATTENTION_FUNCTIONS, "get_interface"):
            attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )
        else:
            attention_interface = eager_attention_forward
            if self.config._attn_implementation != "eager":
                attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    attn_mod.forward = types.MethodType(_fused_attn_forward, attn_mod)


def _bind_fused_llama_mlp_forward(mlp_mod: nn.Module, fused_gu: KTMACFusedLinear) -> None:
    """Bind a 1-call fused Gate+Up (+ in-register C++ SwiGLU when `hidden_act == 'silu'`) onto `LlamaMLP`."""
    object.__setattr__(mlp_mod, "_tmac_gate_up", fused_gu)
    is_silu = getattr(getattr(mlp_mod, "config", None), "hidden_act", "silu") == "silu" and not fused_gu.has_any_bias

    if is_silu:
        def _fused_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(self._tmac_gate_up.forward_swiglu(x))
    else:
        def _fused_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
            g, u = self._tmac_gate_up.forward_all(x)
            return self.down_proj(self.act_fn(g) * u)

    mlp_mod.forward = types.MethodType(_fused_mlp_forward, mlp_mod)


def _set_submodule(root: nn.Module, dotted_path: str, new_mod: nn.Module) -> None:
    parts = dotted_path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def load_gptq_llama_model(
    model_path: str,
    backend: str = "tmac",
    pool=None,
    dtype: torch.dtype = torch.float16,
    device: str = "cpu",
    max_qlen: int = 4096,
    q40_stride: int = 64,
    fuse_qkv_gate_up: bool = True,
) -> Tuple[nn.Module, Dict[str, object]]:
    """
    Load a GPTQ-quantized `LlamaForCausalLM` checkpoint directly from `safetensors`
    without requiring `gptqmodel` or `auto_gptq`.

    Supported `backend` modes:
      - `"tmac"`     : Pure-CPU `KTMACLinear` (`W2A16` / `W4A16`, online C++ bit-slice packing)
      - `"kt_q4_0"`  : Pure-CPU `KTQ40Linear` (`kt_kernel_ext.linear.Linear` GGML `Q4_0`)
      - `"fp16_ref"` : Exact dequantized `torch.nn.Linear` on `device` (`"cpu"` or `"cuda"`)
    """
    from transformers import AutoConfig, LlamaForCausalLM

    if backend not in ("tmac", "kt_q4_0", "fp16_ref"):
        raise ValueError(f"Unsupported backend={backend!r}; expected 'tmac', 'kt_q4_0', or 'fp16_ref'")
    if backend in ("tmac", "kt_q4_0") and device != "cpu":
        raise ValueError(f"Backend {backend!r} is a pure-CPU operator; expected device='cpu', got {device!r}")

    model_dir = Path(model_path)
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    qcfg = raw_cfg.get("quantization_config", {})
    bits = int(qcfg.get("bits", 2))
    group_size = int(qcfg.get("group_size", 64))
    sym = bool(qcfg.get("sym", False))
    desc_act = bool(qcfg.get("desc_act", False))
    if desc_act:
        raise ValueError("T-MAC requires desc_act=False GPTQ checkpoints")
    ckpt_fmt = str(qcfg.get("checkpoint_format", "gptq_v2")).lower()
    gptq_v2 = ckpt_fmt == "gptq_v2"

    hf_cfg = AutoConfig.from_pretrained(str(model_dir))
    if hasattr(hf_cfg, "quantization_config"):
        delattr(hf_cfg, "quantization_config")
    hf_cfg._attn_implementation = "sdpa"
    hf_cfg.torch_dtype = dtype

    with torch.device("meta"):
        model = LlamaForCausalLM(hf_cfg)

    # Collect safetensors shards
    st_files = sorted(model_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    key_to_file: Dict[str, Path] = {}
    for sf in st_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                key_to_file[k] = sf

    quant_prefixes = sorted(k[: -len(".qweight")] for k in key_to_file if k.endswith(".qweight"))
    quant_prefix_set = set(quant_prefixes)

    total_packed_bytes = 0
    total_quant_weights = 0

    # Open shard handles once
    handles = {sf: safe_open(str(sf), framework="pt", device="cpu") for sf in st_files}

    def get_tensor(name: str) -> torch.Tensor:
        return handles[key_to_file[name]].get_tensor(name)

    # 1. Materialize non-quantized parameters (embeddings, norms, lm_head)
    for name, _ in list(model.named_parameters()):
        if any(name.startswith(p + ".") for p in quant_prefix_set):
            continue
        if name in key_to_file:
            t = get_tensor(name).to(device=device, dtype=dtype).contiguous()
            _set_submodule_param(model, name, nn.Parameter(t, requires_grad=False))
        elif name == "lm_head.weight" and getattr(hf_cfg, "tie_word_embeddings", False):
            model.lm_head.weight = model.model.embed_tokens.weight
        else:
            raise KeyError(f"Missing non-quantized parameter {name!r} in checkpoint {model_dir}")

    # 2. Re-materialize non-persistent buffers (such as rotary_emb.inv_freq) on target device
    if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
        rot_cls = type(model.model.rotary_emb)
        model.model.rotary_emb = rot_cls(config=hf_cfg, device=device)

    # On pure CPU, PyTorch 2.4 has no vectorized FP16 Linear kernel on x86 without AVX512-FP16
    # (~500 ms/tok scalar fallback on 128k-vocab lm_head!). Route CPU `lm_head` through lossless
    # SIMD `KTFP16Linear` on the shared `WorkerPool` so all CPU backends share an identical fast FP16 head.
    if device == "cpu" and pool is not None and hasattr(model, "lm_head"):
        lm_w = model.lm_head.weight.detach()
        lm_b = model.lm_head.bias.detach() if getattr(model.lm_head, "bias", None) is not None else None
        model.lm_head = KTFP16Linear(
            weight_f16=lm_w,
            pool=pool,
            stride=32,
            group_max_len=max_qlen,
            hidden_dtype=dtype,
            bias=lm_b,
        )

    # 3. Replace all quantized linear modules (with optional QKV and Gate+Up shared-LUT fusion for T-MAC)
    dequant_device = "cuda" if (backend == "fp16_ref" and device == "cuda" and torch.cuda.is_available()) else "cpu"
    handled_prefixes = set()
    num_fused_qkv = 0
    num_fused_gate_up = 0

    if backend == "tmac" and fuse_qkv_gate_up:
        for prefix in quant_prefixes:
            if prefix in handled_prefixes:
                continue
            if prefix.endswith(".self_attn.q_proj"):
                base = prefix[: -len(".q_proj")]
                k_pref = f"{base}.k_proj"
                v_pref = f"{base}.v_proj"
                if k_pref in quant_prefix_set and v_pref in quant_prefix_set:
                    tri = [prefix, k_pref, v_pref]
                    qws = [get_tensor(f"{p}.qweight") for p in tri]
                    scs = [get_tensor(f"{p}.scales") for p in tri]
                    qzs = [get_tensor(f"{p}.qzeros") if (not sym and f"{p}.qzeros" in key_to_file) else None for p in tri]
                    bs = [get_tensor(f"{p}.bias") if f"{p}.bias" in key_to_file else None for p in tri]

                    for qw in qws:
                        total_quant_weights += (qw.shape[0] * (32 // bits)) * qw.shape[1]

                    fused_qkv = KTMACFusedLinear.from_gptq_tensors_list(
                        qweights=qws,
                        scales_list=scs,
                        qzeros_list=qzs,
                        biases=bs,
                        bits=bits,
                        group_size=group_size,
                        sym=sym,
                        gptq_v2=gptq_v2,
                        max_qlen=max_qlen,
                        pool=pool,
                        warm_up=False,
                    )
                    total_packed_bytes += fused_qkv.packed_weight_bytes
                    parts = fused_qkv.make_split_modules()
                    for p, part_mod in zip(tri, parts):
                        _set_submodule(model, p, part_mod)
                        handled_prefixes.add(p)
                    _bind_fused_llama_attn_forward(_get_submodule(model, base), fused_qkv)
                    num_fused_qkv += 1

            elif prefix.endswith(".mlp.gate_proj"):
                base = prefix[: -len(".gate_proj")]
                up_pref = f"{base}.up_proj"
                if up_pref in quant_prefix_set:
                    pair = [prefix, up_pref]
                    qws = [get_tensor(f"{p}.qweight") for p in pair]
                    scs = [get_tensor(f"{p}.scales") for p in pair]
                    qzs = [get_tensor(f"{p}.qzeros") if (not sym and f"{p}.qzeros" in key_to_file) else None for p in pair]
                    bs = [get_tensor(f"{p}.bias") if f"{p}.bias" in key_to_file else None for p in pair]

                    for qw in qws:
                        total_quant_weights += (qw.shape[0] * (32 // bits)) * qw.shape[1]

                    fused_gu = KTMACFusedLinear.from_gptq_tensors_list(
                        qweights=qws,
                        scales_list=scs,
                        qzeros_list=qzs,
                        biases=bs,
                        bits=bits,
                        group_size=group_size,
                        sym=sym,
                        gptq_v2=gptq_v2,
                        max_qlen=max_qlen,
                        pool=pool,
                        warm_up=False,
                    )
                    total_packed_bytes += fused_gu.packed_weight_bytes
                    parts = fused_gu.make_split_modules()
                    for p, part_mod in zip(pair, parts):
                        _set_submodule(model, p, part_mod)
                        handled_prefixes.add(p)
                    _bind_fused_llama_mlp_forward(_get_submodule(model, base), fused_gu)
                    num_fused_gate_up += 1

    for prefix in quant_prefixes:
        if prefix in handled_prefixes:
            continue

        qw = get_tensor(f"{prefix}.qweight")
        sc = get_tensor(f"{prefix}.scales")
        qz = get_tensor(f"{prefix}.qzeros") if (not sym and f"{prefix}.qzeros" in key_to_file) else None
        bias = get_tensor(f"{prefix}.bias") if f"{prefix}.bias" in key_to_file else None

        in_features = qw.shape[0] * (32 // bits)
        out_features = qw.shape[1]
        total_quant_weights += in_features * out_features

        if backend == "tmac":
            new_linear = KTMACLinear.from_gptq_tensors(
                qweight=qw,
                scales=sc,
                qzeros=qz,
                bias=bias,
                bits=bits,
                group_size=group_size,
                sym=sym,
                gptq_v2=gptq_v2,
                max_qlen=max_qlen,
                pool=pool,
                warm_up=False,
            )
            total_packed_bytes += new_linear.packed_weight_bytes
        elif backend == "kt_q4_0":
            w_f32 = dequantize_gptq_tensors(
                qw, sc, qz, bits=bits, group_size=group_size, sym=sym, gptq_v2=gptq_v2, out_dtype=torch.float32
            )
            new_linear = KTQ40Linear.from_float_weight(
                weight=w_f32,
                pool=pool,
                bias=bias,
                stride=q40_stride,
                group_max_len=max_qlen,
                hidden_dtype=dtype,
                warm_up=False,
            )
            total_packed_bytes += new_linear.packed_weight_bytes
            del w_f32
        else:
            w_ref = dequantize_gptq_tensors(
                qw.to(dequant_device),
                sc.to(dequant_device),
                qz.to(dequant_device) if qz is not None else None,
                bits=bits,
                group_size=group_size,
                sym=sym,
                gptq_v2=gptq_v2,
                out_dtype=dtype,
            ).to(device)
            if device == "cpu" and pool is not None:
                new_linear = KTFP16Linear(
                    weight_f16=w_ref,
                    pool=pool,
                    stride=q40_stride,
                    group_max_len=max_qlen,
                    hidden_dtype=dtype,
                    bias=bias,
                )
            else:
                lin = nn.Linear(in_features, out_features, bias=(bias is not None), device=device, dtype=dtype)
                lin.weight = nn.Parameter(w_ref, requires_grad=False)
                if bias is not None:
                    lin.bias = nn.Parameter(bias.to(device=device, dtype=dtype), requires_grad=False)
                new_linear = lin
            total_packed_bytes += w_ref.numel() * 2

        _set_submodule(model, prefix, new_linear)
        handled_prefixes.add(prefix)

    ext = get_kt_kernel_ext()
    simd_backend = ext.tmac.simd_backend() if hasattr(ext, "tmac") and hasattr(ext.tmac, "simd_backend") else "unknown"
    numa_shards = int(pool.config.subpool_count) if (pool is not None and hasattr(pool, "config")) else 1

    model.eval()
    meta = {
        "backend": backend,
        "simd_backend": simd_backend if backend == "tmac" else "ggml_llamafile",
        "numa_shards": numa_shards,
        "fuse_qkv_gate_up": bool(backend == "tmac" and fuse_qkv_gate_up),
        "num_fused_qkv": num_fused_qkv,
        "num_fused_gate_up": num_fused_gate_up,
        "num_quant_layers": len(quant_prefixes),
        "bits": bits,
        "group_size": group_size,
        "sym": sym,
        "gptq_v2": gptq_v2,
        "total_quant_weights": total_quant_weights,
        "total_quant_bytes": total_packed_bytes,
        "quant_bpw": (total_packed_bytes * 8.0) / max(1, total_quant_weights),
    }
    return model, meta


def _set_submodule_param(root: nn.Module, dotted_param_name: str, param: nn.Parameter) -> None:
    parts = dotted_param_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], param)
