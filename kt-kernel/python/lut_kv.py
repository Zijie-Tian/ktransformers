# KT-Kernel LUT-KV Attention: Paged KV-Cache Manager & HuggingFace/Llama Adapter
# SPDX-License-Identifier: Apache-2.0

"""
High-level Python wrapper for KTransformers' multi-core SIMD hybrid quantized
KV-Cache Attention operator (`kt_kernel_ext.lut_kv`):
  - Canonical `LUTAttn` (`had_score`) Post-RoPE Sym-INT2 Keys (2.50 bpw, signed FWHT + 4x4 Query-cov refit)
  - Unrotated zero-search OCP MXFP4 Values (4.25 bpw) -> 3.375 bpw total KV
  - Standard BLASST dynamic block sparsity + NUMA-local 128-token Paged KV Pool (aligned with KT Q4_0)

Provides:
  1. `KTLutKVPageManager`: physical 64-token page pool & block-table manager
  2. `KTLutKVCache`: native `transformers.cache_utils.Cache` subclass supporting
     Cold Prefill, Chunked Prefill / Multi-Turn (via exact LSE fusion), and
     fused single-barrier Decode (`append_and_forward`) on both CPU-only and
     Hybrid GPU-Linear + CPU-LUT-KV deployments
  3. `register_kt_lut_kv_attention()` / `enable_kt_lut_kv_attention(model)`:
     zero-monkey-patch registration into `transformers` `ALL_ATTENTION_FUNCTIONS`
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

try:
    from transformers.cache_utils import Cache
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    except ImportError:
        ALL_MASK_ATTENTION_FUNCTIONS = None
    _HAS_TRANSFORMERS = True
except ImportError:
    Cache = object  # type: ignore[assignment,misc]
    sdpa_attention_forward = None  # type: ignore[assignment]
    ALL_ATTENTION_FUNCTIONS = None  # type: ignore[assignment]
    ALL_MASK_ATTENTION_FUNCTIONS = None
    _HAS_TRANSFORMERS = False


_KT_EXT_CACHE = None
_ACTIVE_CACHE = threading.local()
_CPUINFER_SINGLETON = None


def _get_kt_kernel_ext():
    """Load `kt_kernel_ext` from the installed package or local `kt-kernel/build` tree."""
    global _KT_EXT_CACHE
    if _KT_EXT_CACHE is not None:
        return _KT_EXT_CACHE

    # 1. Try package-relative extension if imported inside `kt_kernel`
    if __package__:
        try:
            from . import kt_kernel_ext as _ext  # type: ignore[attr-defined]

            _KT_EXT_CACHE = _ext
            return _ext
        except Exception:
            pass

    # 2. Try direct import (already on sys.path)
    try:
        import kt_kernel_ext as _ext

        _KT_EXT_CACHE = _ext
        return _ext
    except ImportError:
        pass

    # 3. Fallback to source-tree build directory (`<kt-kernel>/build`)
    kt_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    build_dir = os.path.join(kt_root, "build")
    if os.path.isdir(build_dir) and build_dir not in sys.path:
        sys.path.insert(0, build_dir)
    import kt_kernel_ext as _ext

    _KT_EXT_CACHE = _ext
    return _ext


def available_numa_nodes() -> List[int]:
    """NUMA nodes with at least one CPU in this process's affinity mask."""
    if not hasattr(os, "sched_getaffinity"):
        return [0]
    cpus = os.sched_getaffinity(0)
    nodes = {int(node.name[4:]) for cpu in cpus
             for node in Path(f"/sys/devices/system/cpu/cpu{cpu}").glob("node[0-9]*")}
    return sorted(nodes) or [0]


def get_or_create_cpuinfer(
    cpuinfer_threads: Optional[int] = None,
    threadpool_count: Optional[int] = None,
    numa_nodes: Optional[Sequence[int]] = None,
):
    """Return a process-wide shared `CPUInfer` instance (reuses `_MoEBase` singleton if active)."""
    global _CPUINFER_SINGLETON
    # Share singleton with KTMoEWrapper if already created to prevent competing spin pools.
    if __package__:
        try:
            from .experts_base import _MoEBase

            if _MoEBase._cpu_infer_instance is not None:
                return _MoEBase._cpu_infer_instance
        except Exception:
            pass

    if _CPUINFER_SINGLETON is not None:
        return _CPUINFER_SINGLETON

    ext = _get_kt_kernel_ext()
    cfg = ext.WorkerPoolConfig()
    nodes = available_numa_nodes()
    if cpuinfer_threads is None:
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        cpuinfer_threads = min(24, available)
    if threadpool_count is None:
        threadpool_count = len(numa_nodes) if numa_nodes is not None else min(2, len(nodes), cpuinfer_threads)
    if cpuinfer_threads < 1:
        raise ValueError("cpuinfer_threads must be positive")
    if threadpool_count <= 0:
        raise ValueError(f"threadpool_count must be positive, got {threadpool_count}")
    if cpuinfer_threads < threadpool_count:
        threadpool_count = max(1, cpuinfer_threads)

    if numa_nodes is not None:
        if len(numa_nodes) != threadpool_count:
            raise ValueError(
                f"numa_nodes length ({len(numa_nodes)}) must match threadpool_count ({threadpool_count})"
            )
        subpool_numa_map = list(numa_nodes)
    else:
        subpool_numa_map = [nodes[i % len(nodes)] for i in range(threadpool_count)]

    subpool_thread_count = [
        cpuinfer_threads // threadpool_count + (1 if i < cpuinfer_threads % threadpool_count else 0)
        for i in range(threadpool_count)
    ]
    cfg.subpool_count = threadpool_count
    cfg.subpool_numa_map = subpool_numa_map
    cfg.subpool_thread_count = subpool_thread_count
    _CPUINFER_SINGLETON = ext.CPUInfer(cfg)
    return _CPUINFER_SINGLETON


def _torch_dtype_to_lut_kv(dtype: torch.dtype):
    ext = _get_kt_kernel_ext()
    if dtype == torch.float32:
        return ext.lut_kv.LUTKVDtype.FP32
    if dtype == torch.float16:
        return ext.lut_kv.LUTKVDtype.FP16
    if dtype == torch.bfloat16:
        return ext.lut_kv.LUTKVDtype.BF16
    raise TypeError(f"Unsupported LUT-KV I/O dtype: {dtype} (expected float32, float16, or bfloat16)")


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


@dataclass
class KTLutKVTimingStats:
    """Optional fine-grained phase breakdown for end-to-end profiling."""

    prefill_calls: int = 0
    prefill_tokens: int = 0
    prefill_sdpa_s: float = 0.0
    prefill_hist_attn_s: float = 0.0
    prefill_pack_s: float = 0.0
    decode_calls: int = 0
    decode_xfer_s: float = 0.0
    decode_kernel_s: float = 0.0

    def reset(self) -> None:
        self.prefill_calls = 0
        self.prefill_tokens = 0
        self.prefill_sdpa_s = 0.0
        self.prefill_hist_attn_s = 0.0
        self.prefill_pack_s = 0.0
        self.decode_calls = 0
        self.decode_xfer_s = 0.0
        self.decode_kernel_s = 0.0


class KTLutKVPageManager:
    """
    Physical page pool allocator (default 128-token pages aligned with KT Q4_0) and contiguous `int32` block-table manager.

    All Transformer layers for a sequence share the same logical-to-physical
    page table (`block_table[logical_p] -> phys_p`), matching vLLM/SGLang
    PagedAttention semantics while each layer indexes into its own NUMA-local
    `k_pool` and `v_pool` (each 128-token page spans 2 contiguous 64-token subpages).
    """

    def __init__(self, max_pages: int, page_size: int = 128, shuffle_free_pool: bool = False, seed: int = 0) -> None:
        if max_pages <= 0:
            raise ValueError(f"max_pages must be positive, got {max_pages}")
        if page_size < 64 or page_size % 64 != 0:
            raise ValueError(f"page_size must be a positive multiple of 64, got {page_size}")
        self.max_pages = int(max_pages)
        self.page_size = int(page_size)
        page_ids = list(range(self.max_pages))
        if shuffle_free_pool:
            g = torch.Generator(device="cpu").manual_seed(seed)
            perm = torch.randperm(self.max_pages, generator=g).tolist()
            page_ids = [page_ids[i] for i in perm]
        self._free_pages: deque[int] = deque(page_ids)
        self._allocated: List[int] = []
        self._block_table = torch.full((self.max_pages,), -1, dtype=torch.int32, device="cpu").contiguous()

    @property
    def num_used_pages(self) -> int:
        return len(self._allocated)

    @property
    def num_free_pages(self) -> int:
        return len(self._free_pages)

    @property
    def utilization(self) -> float:
        return float(len(self._allocated)) / float(self.max_pages)

    @property
    def block_table(self) -> torch.Tensor:
        return self._block_table

    @property
    def page_table_ptr(self) -> int:
        return int(self._block_table.data_ptr())

    def pages_needed(self, kv_len: int) -> int:
        if kv_len <= 0:
            return 0
        return (int(kv_len) + self.page_size - 1) // self.page_size

    def ensure_pages_for(self, kv_len: int) -> int:
        """Ensure at least `ceil(kv_len / page_size)` physical pages are allocated."""
        needed = self.pages_needed(kv_len)
        if needed > self.max_pages:
            raise RuntimeError(
                f"KTLutKVPageManager out of pages: kv_len={kv_len} needs {needed} pages, max_pages={self.max_pages}"
            )
        while len(self._allocated) < needed:
            phys_p = self._free_pages.popleft()
            logical_p = len(self._allocated)
            self._allocated.append(phys_p)
            self._block_table[logical_p] = phys_p
        return needed

    def trim_to(self, new_kv_len: int) -> None:
        """Release trailing physical pages beyond `ceil(new_kv_len / page_size)`."""
        keep = self.pages_needed(new_kv_len)
        while len(self._allocated) > keep:
            logical_p = len(self._allocated) - 1
            phys_p = self._allocated.pop()
            self._block_table[logical_p] = -1
            self._free_pages.append(phys_p)

    def reset(self) -> None:
        """Return all allocated pages to the free pool (FIFO reuse)."""
        while self._allocated:
            logical_p = len(self._allocated) - 1
            phys_p = self._allocated.pop()
            self._block_table[logical_p] = -1
            self._free_pages.append(phys_p)


class KTLutKVCache(Cache):
    """
    Native HuggingFace `Cache` backed by KTransformers' NUMA-TP `TP_LUT_KV` C++ operator.

    Supports both:
      - Pure-CPU inference (model weights on CPU, zero PCIe transfer)
      - Heterogeneous GPU-Linear + CPU-LUT-KV offload (model projections/MLP on GPU,
        compressed 3.38-bpw KV cache + AVX-512 attention on multi-core CPU with
        fused pinned CPU staging buffers and zero GPU KV VRAM consumption)
    """

    def __init__(
        self,
        layer_num: int,
        q_head_num: int,
        kv_head_num: int,
        max_seq_len: int = 16384,
        sink_tokens: int = 0,
        blasst_a: float = 0.0,
        enable_split_kv: int = 1,
        cpuinfer: Any = None,
        cpuinfer_threads: Optional[int] = None,
        threadpool_count: Optional[int] = None,
        numa_nodes: Optional[Sequence[int]] = None,
        calib_path: Optional[Union[str, os.PathLike, Dict[str, Any]]] = None,
        auto_calibrate_on_prefill: bool = False,
        use_async: bool = False,
        shuffle_page_pool: bool = False,
        record_timing: bool = False,
        page_size: int = 128,
    ) -> None:
        if _HAS_TRANSFORMERS:
            super().__init__(layers=[])
        self.ext = _get_kt_kernel_ext()
        self.layer_num = int(layer_num)
        self.q_head_num = int(q_head_num)
        self.kv_head_num = int(kv_head_num)
        self.head_dim = 128
        self.page_size = int(page_size)
        if self.page_size < 64 or self.page_size % 64 != 0:
            raise ValueError(f"page_size must be a positive multiple of 64, got {self.page_size}")
        self.max_seq_len = int(max_seq_len)
        self.max_pages = max(1, (self.max_seq_len + self.page_size - 1) // self.page_size + 1)
        self.sink_tokens = int(sink_tokens)
        if self.sink_tokens != 0:
            raise ValueError(f"KTLutKVCache uses all-quantized LUTAttn (sink_tokens must be 0, got {self.sink_tokens})")
        self.blasst_a = float(blasst_a)
        self.enable_split_kv = int(enable_split_kv)
        self.auto_calibrate_on_prefill = bool(auto_calibrate_on_prefill)
        self.use_async = bool(use_async)
        self.record_timing = bool(record_timing)
        self.timing = KTLutKVTimingStats()

        self.cpuinfer = (
            cpuinfer
            if cpuinfer is not None
            else get_or_create_cpuinfer(
                cpuinfer_threads=cpuinfer_threads,
                threadpool_count=threadpool_count,
                numa_nodes=numa_nodes,
            )
        )

        self.page_manager = KTLutKVPageManager(
            max_pages=self.max_pages,
            page_size=self.page_size,
            shuffle_free_pool=shuffle_page_pool,
        )

        cfg = self.ext.lut_kv.LUTKVConfig(
            self.layer_num,
            self.q_head_num,
            self.kv_head_num,
            self.max_pages,
            self.sink_tokens,
            self.blasst_a,
            self.enable_split_kv,
            self.cpuinfer.backend_,
            self.page_size,
        )
        self.op = self.ext.lut_kv.TP_LUT_KV(cfg)

        self._layer_kv_lens: List[int] = [0] * self.layer_num
        self._layer_calibrated: List[bool] = [False] * self.layer_num
        self._pending_step: Dict[int, Tuple[int, int]] = {}

        # Lazily allocated reusable pinned CPU & GPU staging buffers (keyed by dtype / device)
        self._pin_available: bool = torch.cuda.is_available()
        self._decode_qkv_stage: Dict[torch.dtype, torch.Tensor] = {}
        self._decode_out_stage: Dict[torch.dtype, torch.Tensor] = {}
        self._decode_qkv_gpu: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
        self._decode_out_gpu: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
        self._prefill_k_stage: Dict[torch.dtype, torch.Tensor] = {}
        self._prefill_v_stage: Dict[torch.dtype, torch.Tensor] = {}
        self._prefill_q_stage: Dict[torch.dtype, torch.Tensor] = {}
        self._prefill_out_stage: Dict[torch.dtype, torch.Tensor] = {}
        self._prefill_lse_stage: Optional[torch.Tensor] = None

        if calib_path is not None:
            self.load_calibration(calib_path)

    @classmethod
    def from_model_config(cls, model_config: Any, **kwargs) -> "KTLutKVCache":
        """Construct a `KTLutKVCache` matching a HuggingFace Llama/Qwen `PretrainedConfig`."""
        layer_num = int(model_config.num_hidden_layers)
        q_head_num = int(model_config.num_attention_heads)
        kv_head_num = int(getattr(model_config, "num_key_value_heads", q_head_num))
        head_dim = int(getattr(model_config, "head_dim", model_config.hidden_size // q_head_num))
        if head_dim != 128:
            raise ValueError(f"KTLutKVCache currently requires head_dim == 128, got {head_dim}")
        return cls(layer_num=layer_num, q_head_num=q_head_num, kv_head_num=kv_head_num, **kwargs)

    # ------------------------------------------------------------------
    # Calibration management
    # ------------------------------------------------------------------
    def load_calibration(self, calib_source: Any) -> None:
        """Load offline `lutattn_v1` calibration (`mu_k`, optional `q_cov`) into all layers/heads."""
        if isinstance(calib_source, (str, os.PathLike)):
            payload = torch.load(os.fspath(calib_source), map_location="cpu", weights_only=False)
        elif hasattr(calib_source, "mu_k"):
            payload = {
                "format": "lutattn_v1",
                "mu_k": calib_source.mu_k,
                "q_cov": getattr(calib_source, "q_cov", None),
                "ridge": getattr(calib_source, "ridge", 0.08),
            }
        else:
            payload = calib_source

        fmt = payload.get("format", "lutattn_v1")
        if fmt != "lutattn_v1":
            raise ValueError(f"Expected lutattn_v1 calibration payload, got format={fmt!r}")
        ridge = float(payload.get("ridge", 0.08))
        if not math.isfinite(ridge) or abs(ridge - 0.08) > 1e-6:
            raise ValueError(f"KTLutKVCache requires ridge == 0.08, got {ridge!r}")
        seed_base = int(payload.get("had_sign_seed_base", 314159))
        if seed_base != 314159:
            raise ValueError(f"KTLutKVCache requires had_sign_seed_base == 314159, got {seed_base}")

        mu_k = payload["mu_k"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        if tuple(mu_k.shape) != (self.layer_num, self.kv_head_num, 128) or not torch.isfinite(mu_k).all():
            raise ValueError(
                f"Calibration mu_k must be finite ({self.layer_num}, {self.kv_head_num}, 128), "
                f"got {tuple(mu_k.shape)}"
            )

        q_cov_raw = payload.get("q_cov")
        q_cov: Optional[torch.Tensor] = None
        if q_cov_raw is not None:
            q_cov = q_cov_raw.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if (
                tuple(q_cov.shape) != (self.layer_num, self.kv_head_num, 128, 128)
                or not torch.isfinite(q_cov).all()
            ):
                raise ValueError(
                    f"Calibration q_cov must be finite ({self.layer_num}, {self.kv_head_num}, 128, 128), "
                    f"got {tuple(q_cov.shape)}"
                )

        for layer_idx in range(self.layer_num):
            for hk in range(self.kv_head_num):
                q_cov_ptr = int(q_cov[layer_idx, hk].data_ptr()) if q_cov is not None else 0
                self.op.set_calib(
                    layer_idx,
                    hk,
                    int(mu_k[layer_idx, hk].data_ptr()),
                    q_cov_ptr,
                )
            self._layer_calibrated[layer_idx] = True

    def calibrate_layer(
        self,
        layer_idx: int,
        k_tokens: torch.Tensor,
        q_tokens: Optional[torch.Tensor] = None,
        calib_skip_tokens: int = 4,
    ) -> None:
        """Calibrate a single layer online from `[n_k, kv_head_num, 128]` post-RoPE K and optional `[n_q, q_head_num, 128]` Q."""
        k_cpu = k_tokens.detach().to(device="cpu").contiguous()
        kt_dt = _torch_dtype_to_lut_kv(k_cpu.dtype)
        q_ptr = 0
        n_q = 0
        if q_tokens is not None and q_tokens.numel() > 0:
            q_cpu = q_tokens.detach().to(device="cpu", dtype=k_cpu.dtype).contiguous()
            q_ptr = int(q_cpu.data_ptr())
            n_q = int(q_cpu.shape[0])
        self.op.calibrate_layer(
            layer_idx,
            int(k_cpu.data_ptr()),
            int(k_cpu.shape[0]),
            kt_dt,
            q_ptr,
            n_q,
            int(calib_skip_tokens),
        )
        self._layer_calibrated[layer_idx] = True

    # ------------------------------------------------------------------
    # HuggingFace `Cache` protocol
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.layer_num

    @property
    def is_initialized(self) -> bool:
        return any(l > 0 for l in self._layer_kv_lens)

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_sliding(self) -> List[bool]:
        return [False] * self.layer_num

    @property
    def max_batch_size(self) -> int:
        return 1

    @property
    def max_cache_len(self) -> int:
        return self.max_pages * self.page_size

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx < 0 or layer_idx >= self.layer_num:
            return 0
        return self._layer_kv_lens[layer_idx]

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return self.max_pages * self.page_size

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> Tuple[int, int]:
        query_length = int(cache_position.shape[0])
        past_seen = self.get_seq_length(layer_idx)
        return past_seen + query_length, 0

    def reset(self) -> None:
        self.page_manager.reset()
        self.op.reset_all()
        self._layer_kv_lens = [0] * self.layer_num
        self._pending_step.clear()
        self.timing.reset()

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = max(0, self.get_seq_length(0) + max_length)
        for layer_idx in range(self.layer_num):
            if self._layer_kv_lens[layer_idx] > max_length:
                self.op.crop_layer(layer_idx, max_length)
                self._layer_kv_lens[layer_idx] = max_length
        self.page_manager.trim_to(max_length)
        self._pending_step.clear()

    def active_kv_bytes(self) -> int:
        return sum(int(self.op.active_kv_bytes(l)) for l in self._layer_kv_lens)

    def allocated_kv_bytes(self) -> int:
        return int(self.op.allocated_bytes())

    def effective_bpw(self) -> float:
        kv_len = self.get_seq_length(0)
        return float(self.op.kv_bpw(kv_len)) if kv_len > 0 else 0.0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Register the incoming `[B=1, H_kv, q_len, 128]` K/V chunk without allocating
        uncompressed history tensors. Actual packing and attention run inside
        `kt_lut_kv_attention_forward` (fused into one NUMA dispatch for Decode).
        """
        if key_states.shape[0] != 1:
            raise ValueError(f"KTLutKVCache currently supports batch_size == 1, got {key_states.shape[0]}")
        if key_states.shape[1] != self.kv_head_num or key_states.shape[3] != self.head_dim:
            raise ValueError(
                f"K shape {tuple(key_states.shape)} incompatible with kv_head_num={self.kv_head_num}, head_dim=128"
            )

        q_len = int(key_states.shape[2])
        kv_len_before = self._layer_kv_lens[layer_idx]
        kv_len_after = kv_len_before + q_len
        self.page_manager.ensure_pages_for(kv_len_after)
        self._pending_step[layer_idx] = (kv_len_before, q_len)
        self._layer_kv_lens[layer_idx] = kv_len_after
        _ACTIVE_CACHE.cache = self
        return key_states, value_states

    # ------------------------------------------------------------------
    # Staging buffer helpers (pinned CPU memory for fast GPU <-> CPU DMA)
    # ------------------------------------------------------------------
    def _get_decode_buffers(self, dtype: torch.dtype, pin: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        qkv = self._decode_qkv_stage.get(dtype)
        out = self._decode_out_stage.get(dtype)
        if qkv is None or out is None:
            use_pin = pin and self._pin_available
            qkv = torch.empty((self.q_head_num + 2 * self.kv_head_num, self.head_dim), dtype=dtype, pin_memory=use_pin)
            out = torch.empty((self.q_head_num, self.head_dim), dtype=dtype, pin_memory=use_pin)
            self._decode_qkv_stage[dtype] = qkv
            self._decode_out_stage[dtype] = out
        return qkv, out

    def _get_decode_gpu_buffers(
        self, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        qkv = self._decode_qkv_gpu.get(key)
        out = self._decode_out_gpu.get(key)
        if qkv is None or out is None:
            qkv = torch.empty((self.q_head_num + 2 * self.kv_head_num, self.head_dim), dtype=dtype, device=device)
            out = torch.empty((self.q_head_num, self.head_dim), dtype=dtype, device=device)
            self._decode_qkv_gpu[key] = qkv
            self._decode_out_gpu[key] = out
        return qkv, out

    def _get_prefill_kv_buffers(self, q_len: int, dtype: torch.dtype, pin: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        kb = self._prefill_k_stage.get(dtype)
        vb = self._prefill_v_stage.get(dtype)
        if kb is None or kb.shape[0] < q_len:
            cap = max(q_len, 256)
            use_pin = pin and self._pin_available
            kb = torch.empty((cap, self.kv_head_num, self.head_dim), dtype=dtype, pin_memory=use_pin)
            vb = torch.empty((cap, self.kv_head_num, self.head_dim), dtype=dtype, pin_memory=use_pin)
            self._prefill_k_stage[dtype] = kb
            self._prefill_v_stage[dtype] = vb
        return kb[:q_len], vb[:q_len]

    def _get_prefill_qo_buffers(
        self, q_len: int, dtype: torch.dtype, pin: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qb = self._prefill_q_stage.get(dtype)
        ob = self._prefill_out_stage.get(dtype)
        if qb is None or qb.shape[0] < q_len:
            cap = max(q_len, 256)
            use_pin = pin and self._pin_available
            qb = torch.empty((cap, self.q_head_num, self.head_dim), dtype=dtype, pin_memory=use_pin)
            ob = torch.empty((cap, self.q_head_num, self.head_dim), dtype=dtype, pin_memory=use_pin)
            self._prefill_q_stage[dtype] = qb
            self._prefill_out_stage[dtype] = ob
        if self._prefill_lse_stage is None or self._prefill_lse_stage.shape[0] < q_len:
            cap = max(q_len, 256)
            use_pin = pin and self._pin_available
            self._prefill_lse_stage = torch.empty((cap, self.q_head_num), dtype=torch.float32, pin_memory=use_pin)
        return qb[:q_len], ob[:q_len], self._prefill_lse_stage[:q_len]

    # ------------------------------------------------------------------
    # Execution paths invoked by `kt_lut_kv_attention_forward`
    # ------------------------------------------------------------------
    def _run_append_kv(self, layer_idx: int, k_cpu: torch.Tensor, v_cpu: torch.Tensor, kv_len_before: int) -> None:
        q_len = int(k_cpu.shape[0])
        kt_dt = _torch_dtype_to_lut_kv(k_cpu.dtype)
        pt_ptr = self.page_manager.page_table_ptr
        if self.use_async:
            self.cpuinfer.submit(
                self.op.append_kv_task(
                    layer_idx, int(k_cpu.data_ptr()), int(v_cpu.data_ptr()), q_len, pt_ptr, kv_len_before, kt_dt
                )
            )
            self.cpuinfer.sync()
        else:
            self.op.append_kv(
                layer_idx, int(k_cpu.data_ptr()), int(v_cpu.data_ptr()), q_len, pt_ptr, kv_len_before, kt_dt
            )

    def _run_forward(
        self,
        layer_idx: int,
        q_cpu: torch.Tensor,
        out_cpu: torch.Tensor,
        lse_cpu: Optional[torch.Tensor],
        kv_len: int,
        scale: float,
    ) -> None:
        q_len = int(q_cpu.shape[0])
        kt_dt = _torch_dtype_to_lut_kv(q_cpu.dtype)
        pt_ptr = self.page_manager.page_table_ptr
        lse_ptr = int(lse_cpu.data_ptr()) if lse_cpu is not None else 0
        if self.use_async:
            self.cpuinfer.submit(
                self.op.forward_task(
                    layer_idx,
                    int(q_cpu.data_ptr()),
                    int(out_cpu.data_ptr()),
                    lse_ptr,
                    q_len,
                    pt_ptr,
                    kv_len,
                    scale,
                    self.blasst_a,
                    kt_dt,
                )
            )
            self.cpuinfer.sync()
        else:
            self.op.forward(
                layer_idx,
                int(q_cpu.data_ptr()),
                int(out_cpu.data_ptr()),
                lse_ptr,
                q_len,
                pt_ptr,
                kv_len,
                scale,
                self.blasst_a,
                kt_dt,
            )

    def _run_append_and_forward_decode(
        self,
        layer_idx: int,
        q_ptr: int,
        k_ptr: int,
        v_ptr: int,
        out_ptr: int,
        kv_len_before: int,
        scale: float,
        dtype: torch.dtype,
    ) -> None:
        kt_dt = _torch_dtype_to_lut_kv(dtype)
        pt_ptr = self.page_manager.page_table_ptr
        if self.use_async:
            self.cpuinfer.submit(
                self.op.append_and_forward_task(
                    layer_idx,
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    0,
                    1,
                    pt_ptr,
                    kv_len_before,
                    scale,
                    self.blasst_a,
                    kt_dt,
                )
            )
            self.cpuinfer.sync()
        else:
            self.op.append_and_forward(
                layer_idx,
                q_ptr,
                k_ptr,
                v_ptr,
                out_ptr,
                0,
                1,
                pt_ptr,
                kv_len_before,
                scale,
                self.blasst_a,
                kt_dt,
            )

    def attention_forward(
        self,
        layer_idx: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        scale: float,
    ) -> torch.Tensor:
        """
        Execute LUT-KV attention for `layer_idx`.
        Inputs: `query [1, H_q, q_len, 128]`, `key/value [1, H_kv, q_len, 128]`.
        Returns: `attn_output [1, q_len, H_q, 128]` on `query.device` & `query.dtype`.
        """
        pending = self._pending_step.pop(layer_idx, None)
        if pending is None:
            raise RuntimeError(
                f"KTLutKVCache.attention_forward called for layer {layer_idx} without a preceding update()"
            )
        kv_len_before, q_len = pending
        device = query.device
        dtype = query.dtype
        is_cuda = device.type == "cuda"

        # --------------------------------------------------------------
        # Fast Path 1: Decode (`q_len == 1`) -> single fused NUMA dispatch
        # --------------------------------------------------------------
        if q_len == 1:
            t0 = time.perf_counter() if self.record_timing else 0.0
            q_1 = query[0, :, 0, :]  # [H_q, 128]
            k_1 = key[0, :, 0, :]    # [H_kv, 128]
            v_1 = value[0, :, 0, :]  # [H_kv, 128]

            if is_cuda:
                qkv_stage, out_stage = self._get_decode_buffers(dtype, pin=True)
                qkv_gpu, out_gpu = self._get_decode_gpu_buffers(device, dtype)
                # Fuse Q, K, V into ONE reusable contiguous 12 KB GPU->CPU pinned DMA!
                torch.cat((q_1, k_1, v_1), dim=0, out=qkv_gpu)
                qkv_stage.copy_(qkv_gpu, non_blocking=False)
                t1 = time.perf_counter() if self.record_timing else 0.0

                elem_bytes = qkv_stage.element_size()
                base_ptr = int(qkv_stage.data_ptr())
                q_ptr = base_ptr
                k_ptr = base_ptr + self.q_head_num * self.head_dim * elem_bytes
                v_ptr = k_ptr + self.kv_head_num * self.head_dim * elem_bytes
                self._run_append_and_forward_decode(
                    layer_idx, q_ptr, k_ptr, v_ptr, int(out_stage.data_ptr()), kv_len_before, scale, dtype
                )
                t2 = time.perf_counter() if self.record_timing else 0.0

                # Async H2D into reusable GPU buffer: eliminates 32 extra CPU stalls & allocations per token!
                out_gpu.copy_(out_stage, non_blocking=True)
                if self.record_timing:
                    t3 = time.perf_counter()
                    self.timing.decode_calls += 1
                    self.timing.decode_xfer_s += (t1 - t0) + (t3 - t2)
                    self.timing.decode_kernel_s += t2 - t1
                return out_gpu.view(1, 1, self.q_head_num, self.head_dim)
            else:
                q_c = q_1.contiguous()
                k_c = k_1.contiguous()
                v_c = v_1.contiguous()
                out_cpu = torch.empty((1, 1, self.q_head_num, self.head_dim), dtype=dtype, device="cpu")
                t1 = time.perf_counter() if self.record_timing else 0.0
                self._run_append_and_forward_decode(
                    layer_idx,
                    int(q_c.data_ptr()),
                    int(k_c.data_ptr()),
                    int(v_c.data_ptr()),
                    int(out_cpu.data_ptr()),
                    kv_len_before,
                    scale,
                    dtype,
                )
                if self.record_timing:
                    t2 = time.perf_counter()
                    self.timing.decode_calls += 1
                    self.timing.decode_xfer_s += t1 - t0
                    self.timing.decode_kernel_s += t2 - t1
                return out_cpu

        # --------------------------------------------------------------
        # Path 2: Cold Prefill (`kv_len_before == 0`, `q_len > 1`)
        # Exact causal SDPA on compute device + multi-core AVX-512 KV pack
        # --------------------------------------------------------------
        if kv_len_before == 0:
            t0 = time.perf_counter() if self.record_timing else 0.0
            n_rep = self.q_head_num // self.kv_head_num
            k_rep = _repeat_kv(key, n_rep)
            v_rep = _repeat_kv(value, n_rep)
            local_mask = None
            if attention_mask is not None and attention_mask.ndim == 4:
                local_mask = attention_mask[:, :, -q_len:, :q_len]
            if not is_cuda and dtype in (torch.float16, torch.bfloat16) and local_mask is None:
                # Avoid emulated half-precision CPU SDPA fallback (~15-20x slower on ARM64/non-AMX CPUs).
                attn_out = F.scaled_dot_product_attention(
                    query.float(),
                    k_rep.float(),
                    v_rep.float(),
                    dropout_p=0.0,
                    scale=scale,
                    is_causal=True,
                ).to(dtype=dtype)
            else:
                attn_out = F.scaled_dot_product_attention(
                    query,
                    k_rep,
                    v_rep,
                    attn_mask=local_mask,
                    dropout_p=0.0,
                    scale=scale,
                    is_causal=(local_mask is None),
                )
            attn_out = attn_out.transpose(1, 2).contiguous()  # [1, q_len, H_q, 128]
            t1 = time.perf_counter() if self.record_timing else 0.0

            k_t = key[0].transpose(0, 1).contiguous()    # [q_len, H_kv, 128]
            v_t = value[0].transpose(0, 1).contiguous()  # [q_len, H_kv, 128]
            if is_cuda:
                k_cpu, v_cpu = self._get_prefill_kv_buffers(q_len, dtype, pin=True)
                k_cpu.copy_(k_t, non_blocking=False)
                v_cpu.copy_(v_t, non_blocking=False)
            else:
                k_cpu, v_cpu = k_t, v_t

            if self.auto_calibrate_on_prefill and not self._layer_calibrated[layer_idx] and q_len >= 16:
                q_cal_cpu = query[0].transpose(0, 1).detach().to(device="cpu", dtype=k_cpu.dtype).contiguous()
                self.calibrate_layer(layer_idx, k_cpu, q_cal_cpu)

            self._run_append_kv(layer_idx, k_cpu, v_cpu, kv_len_before=0)
            if self.record_timing:
                t2 = time.perf_counter()
                self.timing.prefill_calls += 1
                self.timing.prefill_tokens += q_len
                self.timing.prefill_sdpa_s += t1 - t0
                self.timing.prefill_pack_s += t2 - t1
            return attn_out

        # --------------------------------------------------------------
        # Path 3: Chunked Prefill / Multi-Turn (`kv_len_before > 0`, `q_len > 1`)
        #   a) History [0..kv_len_before) via multi-core C++ TP_LUT_KV::forward (+ uncentered LSE)
        #   b) Local chunk [kv_len_before..kv_len_before+q_len) via exact causal self-attention (+ LSE)
        #   c) Exact Online-Softmax LSE fusion
        #   d) Pack new chunk into NUMA-local LUT-KV cache via append_kv
        # --------------------------------------------------------------
        t0 = time.perf_counter() if self.record_timing else 0.0
        q_t = query[0].transpose(0, 1).contiguous()  # [q_len, H_q, 128]
        q_cpu, out_hist_cpu, lse_hist_cpu = self._get_prefill_qo_buffers(q_len, dtype, pin=is_cuda)
        if is_cuda:
            q_cpu.copy_(q_t, non_blocking=False)
        else:
            q_cpu = q_t

        self._run_forward(layer_idx, q_cpu, out_hist_cpu, lse_hist_cpu, kv_len=kv_len_before, scale=scale)
        t1 = time.perf_counter() if self.record_timing else 0.0

        # Exact causal local chunk attention (FP32 logits + LSE for exact FlashDecoding merge)
        n_rep = self.q_head_num // self.kv_head_num
        k_rep = _repeat_kv(key, n_rep)    # [1, H_q, q_len, 128]
        v_rep = _repeat_kv(value, n_rep)  # [1, H_q, q_len, 128]
        used_cpu_flash = False
        if not is_cuda and hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention_for_cpu"):
            try:
                out_f32, lse_f32 = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
                    query.float(),
                    k_rep.float(),
                    v_rep.float(),
                    0.0,
                    True,
                    attn_mask=None,
                    scale=scale,
                )
                lse_local = lse_f32[0].transpose(0, 1)  # [q_len, H_q] float32
                out_local = out_f32[0].transpose(0, 1)  # [q_len, H_q, 128] float32
                used_cpu_flash = True
            except Exception:
                used_cpu_flash = False

        if not used_cpu_flash:
            scores_local = torch.matmul(query.float(), k_rep.float().transpose(-1, -2)) * scale  # [1, H_q, q_len, q_len]
            causal_tri = torch.triu(
                torch.ones((q_len, q_len), device=device, dtype=torch.bool),
                diagonal=1,
            )
            scores_local = scores_local.masked_fill(causal_tri, float("-inf"))
            lse_local = torch.logsumexp(scores_local, dim=-1)[0].transpose(0, 1)  # [q_len, H_q] float32
            probs_local = torch.softmax(scores_local, dim=-1)
            out_local = torch.matmul(probs_local, v_rep.float())[0].transpose(0, 1)  # [q_len, H_q, 128] float32

        # Online-Softmax LSE merge on compute device
        out_hist_dev = out_hist_cpu.to(device=device, non_blocking=False) if is_cuda else out_hist_cpu
        lse_hist_dev = lse_hist_cpu.to(device=device, non_blocking=False) if is_cuda else lse_hist_cpu
        m = torch.maximum(lse_hist_dev, lse_local)
        w_hist = torch.exp(lse_hist_dev - m).unsqueeze(-1)
        w_local = torch.exp(lse_local - m).unsqueeze(-1)
        out_merged = ((w_hist * out_hist_dev.float() + w_local * out_local) / (w_hist + w_local)).to(dtype=dtype)
        t2 = time.perf_counter() if self.record_timing else 0.0

        # Pack the new chunk into the compressed KV cache
        k_t = key[0].transpose(0, 1).contiguous()
        v_t = value[0].transpose(0, 1).contiguous()
        if is_cuda:
            k_cpu, v_cpu = self._get_prefill_kv_buffers(q_len, dtype, pin=True)
            k_cpu.copy_(k_t, non_blocking=False)
            v_cpu.copy_(v_t, non_blocking=False)
        else:
            k_cpu, v_cpu = k_t, v_t
        self._run_append_kv(layer_idx, k_cpu, v_cpu, kv_len_before=kv_len_before)

        if self.record_timing:
            t3 = time.perf_counter()
            self.timing.prefill_calls += 1
            self.timing.prefill_tokens += q_len
            self.timing.prefill_hist_attn_s += t1 - t0
            self.timing.prefill_sdpa_s += t2 - t1
            self.timing.prefill_pack_s += t3 - t2

        return out_merged.unsqueeze(0).contiguous()


def kt_lut_kv_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    """HuggingFace `ALL_ATTENTION_FUNCTIONS["kt_lut_kv"]` entrypoint."""
    cache: Optional[KTLutKVCache] = getattr(_ACTIVE_CACHE, "cache", None)
    _ACTIVE_CACHE.cache = None
    if cache is None:
        cfg = getattr(module, "config", None)
        cache = getattr(cfg, "_kt_lut_kv_cache", None) if cfg is not None else None

    if cache is None or not isinstance(cache, KTLutKVCache) or module.layer_idx not in cache._pending_step:
        if sdpa_attention_forward is None:
            raise RuntimeError("No active KTLutKVCache and transformers sdpa_attention_forward is unavailable")
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs
        )

    scale = float(scaling) if scaling is not None else (1.0 / math.sqrt(float(query.shape[-1])))
    out = cache.attention_forward(module.layer_idx, query, key, value, attention_mask, scale)
    return out, None


def register_kt_lut_kv_attention() -> str:
    """Register `"kt_lut_kv"` into HuggingFace `ALL_ATTENTION_FUNCTIONS` and `ALL_MASK_ATTENTION_FUNCTIONS`."""
    if not _HAS_TRANSFORMERS:
        raise RuntimeError("transformers is required to register kt_lut_kv attention")
    ALL_ATTENTION_FUNCTIONS["kt_lut_kv"] = kt_lut_kv_attention_forward
    if ALL_MASK_ATTENTION_FUNCTIONS is not None and "sdpa" in ALL_MASK_ATTENTION_FUNCTIONS:
        ALL_MASK_ATTENTION_FUNCTIONS["kt_lut_kv"] = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]
    return "kt_lut_kv"


def enable_kt_lut_kv_attention(model: torch.nn.Module, cache: Optional[KTLutKVCache] = None) -> str:
    """Switch a HuggingFace Llama/Qwen causal LM model to use KT-Kernel LUT-KV Attention."""
    name = register_kt_lut_kv_attention()
    if hasattr(model, "config"):
        model.config._attn_implementation = name
        if cache is not None:
            model.config._kt_lut_kv_cache = cache
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "config"):
        inner.config._attn_implementation = name
        if cache is not None:
            inner.config._kt_lut_kv_cache = cache
    return name


__all__ = [
    "KTLutKVPageManager",
    "KTLutKVCache",
    "KTLutKVTimingStats",
    "get_or_create_cpuinfer",
    "kt_lut_kv_attention_forward",
    "register_kt_lut_kv_attention",
    "enable_kt_lut_kv_attention",
]
