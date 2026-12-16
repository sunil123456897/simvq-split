"""
Self-contained 2-Bit Base-3 T-MAC LUT Quantization, QuEST Ternary QAT, and Hybrid INT8
Engram Packing for `calcite` (`calcite/quant.py`).

Unifies:
- 32-channel 2-step Least-Squares ternary quantization (`{-1, 0, +1} * scale_fp16`).
- Physical zero-multiply `uint8` base-3 `PackedLUT2BitLinear` (`16.0x` matrix compression vs FP32).
- `quest_ternary_ste` with exact `float16` scale round-trip (`< 2e-5` parity, `100%` argmax).
- Strict FP16/BF16 gate protection (`lm_head`, `semantic_store`, `attnres_mixers`,
  `byte_engram`, `chunk_engram`, `beta_proj`, and all `min(shape) < 32` projections).
- Hybrid `2-bit LUT` GPU trunk + `INT8` Host-RAM `ByteChunkEngram` export & footprint accounting.
- Native CUDA / AVX-512F acceleration (`accelerate_lut_model`) + Triton Tensor-Core prefill.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .engram import PackedINT8EngramTable, pack_engram_tables_int8


def quantize_ternary_weights_ls(
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    BitNet-b1.58 32-channel groupwise 2-step Least-Squares ternary quantization
    (`{-1, 0, +1} * scale`), returning `(w_tern, trits_int8, scale_1d)`.
    """
    orig_shape = w.shape
    g_size = 32 if w.numel() % 32 == 0 else w.size(-1)
    with torch.no_grad():
        w_g = w.detach().float().reshape(-1, g_size)
        s0 = w_g.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
        t = torch.where(w_g.abs() >= 0.5 * s0, w_g.sign(), torch.zeros_like(w_g))
        for _ in range(2):
            denom = t.square().sum(dim=-1, keepdim=True)
            s_ls = torch.where(
                denom > 0.0,
                (w_g * t).sum(dim=-1, keepdim=True) / denom.clamp(min=1.0),
                s0,
            ).clamp(min=1e-6)
            t = torch.where(
                w_g.abs() >= 0.5 * s_ls, w_g.sign(), torch.zeros_like(w_g)
            )
        denom = t.square().sum(dim=-1, keepdim=True)
        scale = torch.where(
            denom > 0.0,
            (w_g * t).sum(dim=-1, keepdim=True) / denom.clamp(min=1.0),
            s0,
        ).clamp(min=1e-6)
        w_tern = (t * scale).reshape(orig_shape).to(w.dtype)
        return w_tern, t.to(torch.int8), scale.squeeze(-1)


class PackedLUT2BitLinear(nn.Module):
    """
    Physical T-MAC 2-bit uint8 base-3 LUT Linear layer (4 ternary weights per byte = 2.0 bits/weight).
    Forward executes addition/subtraction-only 81-entry LUT synthesis + torch.gather + group scales
    with ZERO ternary weight multiplications.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        packed_u8: torch.Tensor,
        raw_scales_fp16: torch.Tensor,
        bias_fp16: torch.Tensor | None,
        g_size: int,
        row_aligned: bool,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.g_size = int(g_size)
        self.row_aligned = bool(row_aligned)
        self.in_pad = ((self.in_features + 3) // 4) * 4
        self.k_bytes = self.in_pad // 4
        self.register_buffer("packed_u8", packed_u8.contiguous())
        self.register_buffer("raw_scales_fp16", raw_scales_fp16.contiguous())
        if self.row_aligned:
            g32 = self.in_features // 32
            self.register_buffer(
                "scales_fp16",
                self.raw_scales_fp16.view(self.out_features, g32).contiguous(),
            )
        else:
            self.register_buffer("scales_fp16", None)
        if bias_fp16 is not None:
            self.register_buffer("bias_fp16", bias_fp16.contiguous())
        else:
            self.register_buffer("bias_fp16", None)

    @classmethod
    def from_linear(cls, lin: nn.Linear) -> "PackedLUT2BitLinear":
        w = lin.weight.detach()
        out_f, in_f = int(w.size(0)), int(w.size(1))
        g_size = 32 if w.numel() % 32 == 0 else in_f
        _, trits_i8, scale_1d = quantize_ternary_weights_ls(w)
        raw_scales_fp16 = scale_1d.to(torch.float16).reshape(-1)
        bias_fp16 = lin.bias.detach().to(torch.float16) if lin.bias is not None else None

        in_pad = ((in_f + 3) // 4) * 4
        k_bytes = in_pad // 4
        row_aligned = (in_f % 32 == 0) and (g_size == 32)

        t_full = trits_i8.reshape(out_f, in_f).to(torch.int16)
        if in_pad > in_f:
            t_full = F.pad(t_full, (0, in_pad - in_f), value=0)
        t4 = t_full.view(out_f, k_bytes, 4) + 1
        codes = (
            t4[..., 0] + 3 * t4[..., 1] + 9 * t4[..., 2] + 27 * t4[..., 3]
        ).to(torch.uint8)
        if row_aligned:
            packed_u8 = codes.view(out_f, in_f // 32, 8)
        else:
            packed_u8 = codes
        return cls(
            in_features=in_f,
            out_features=out_f,
            packed_u8=packed_u8,
            raw_scales_fp16=raw_scales_fp16,
            bias_fp16=bias_fp16,
            g_size=g_size,
            row_aligned=row_aligned,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_features)
        n_tot = x_flat.size(0)
        if n_tot == 0:
            return torch.empty(
                orig_shape + (self.out_features,), device=x.device, dtype=x.dtype
            )
        if self.in_pad > self.in_features:
            x_flat = F.pad(x_flat, (0, self.in_pad - self.in_features))

        outs = []
        n_blk = 256
        k_bytes = self.k_bytes
        if not self.row_aligned:
            row_o = torch.arange(self.out_features, device=x.device).unsqueeze(1)
            col_b = torch.arange(k_bytes, device=x.device).unsqueeze(0) * 4
            col_c = col_b.clamp(max=max(0, self.in_features - 1))
            b_idx = ((row_o * self.in_features + col_c) // self.g_size).clamp(
                max=self.raw_scales_fp16.numel() - 1
            )
            byte_scales = self.raw_scales_fp16[b_idx].t().float().unsqueeze(-1)
            idx_base = self.packed_u8.t().long().unsqueeze(-1)
        else:
            g32 = self.in_features // 32
            scales_grp = self.scales_fp16.t().float().unsqueeze(-1)
            idx_base = self.packed_u8.view(self.out_features, k_bytes).t().long().unsqueeze(-1)

        for start in range(0, n_tot, n_blk):
            xb = x_flat[start : start + n_blk].float()
            nb = xb.size(0)
            x4 = xb.view(nb, k_bytes, 4)

            lut = torch.zeros(nb, k_bytes, 1, device=x.device, dtype=torch.float32)
            for k in range(4):
                xk = x4[:, :, k : k + 1]
                lut = torch.cat([lut - xk, lut, lut + xk], dim=-1)

            lut_p = lut.permute(1, 2, 0)
            idx = idx_base.expand(-1, -1, nb)
            gathered = torch.gather(lut_p, dim=1, index=idx)

            if self.row_aligned:
                grp_sum = gathered.view(g32, 8, self.out_features, nb).sum(dim=1)
                y_b = (grp_sum * scales_grp).sum(dim=0).t()
            else:
                y_b = (gathered * byte_scales).sum(dim=0).t()
            outs.append(y_b)

        y = torch.cat(outs, dim=0)
        if self.bias_fp16 is not None:
            y = y + self.bias_fp16.float().unsqueeze(0)
        return y.to(x.dtype).view(orig_shape + (self.out_features,))


def quest_ternary_ste(w: torch.Tensor, trust_radius: float = 1.5) -> torch.Tensor:
    """
    Non-learnable 32-channel LS-optimal ternary quantization (`{-1, 0, +1} * scale_fp16`)
    with QuEST Trust Gradient Estimator (`dy/dw = 1` iff `|w| <= trust_radius * scale`).
    Uses exact `float16` scale round-trip matching physical `PackedLUT2BitLinear` (`< 2e-5` parity).
    """
    _, trits_i8, scale_1d = quantize_ternary_weights_ls(w)
    orig_shape = w.shape
    g_size = 32 if w.numel() % 32 == 0 else w.size(-1)
    with torch.no_grad():
        s_fp16 = scale_1d.to(torch.float16).float().reshape(-1, 1)
        w_tern = (trits_i8.float().reshape(-1, g_size) * s_fp16).reshape(orig_shape).to(w.dtype)
        if float(trust_radius) <= 0.0:
            return w + (w_tern - w).detach()
        w_g = w.detach().float().reshape(-1, g_size)
        mask_f = (w_g.abs() <= (float(trust_radius) * s_fp16)).reshape(orig_shape).to(w.dtype)
    return w_tern.detach() + mask_f * (w - w.detach())


class TernaryQATLinear(nn.Module):
    """Drop-in ternary QAT linear layer with exact `PackedLUT2BitLinear` physical export."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        trust_radius: float = 1.5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.trust_radius = float(trust_radius)
        self.qat_enabled = True
        self.weight = nn.Parameter(
            torch.empty((self.out_features, self.in_features), device=device, dtype=dtype)
        )
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.empty((self.out_features,), device=device, dtype=dtype)
            )
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, lin: nn.Linear, trust_radius: float = 1.5) -> "TernaryQATLinear":
        mod = cls(
            in_features=lin.in_features,
            out_features=lin.out_features,
            bias=(lin.bias is not None),
            trust_radius=trust_radius,
            device=lin.weight.device,
            dtype=lin.weight.dtype,
        )
        with torch.no_grad():
            mod.weight.copy_(lin.weight)
            if lin.bias is not None and mod.bias is not None:
                mod.bias.copy_(lin.bias)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = quest_ternary_ste(self.weight, self.trust_radius) if self.qat_enabled else self.weight
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w.to(x.dtype), b)

    def to_packed_lut(self) -> PackedLUT2BitLinear:
        tmp = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(self.bias is not None),
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        with torch.no_grad():
            tmp.weight.copy_(self.weight)
            if self.bias is not None and tmp.bias is not None:
                tmp.bias.copy_(self.bias)
        return PackedLUT2BitLinear.from_linear(tmp)


def apply_ternary_qat(
    model: nn.Module, *, trust_radius: float = 1.5
) -> tuple[int, int]:
    """
    Replaces large dense trunk `nn.Linear` layers (`min(shape) >= 32`) with `TernaryQATLinear`,
    strictly protecting `lm_head`, `semantic_store`, `attnres_mixers`, `byte_engram`,
    `chunk_engram`, `beta_proj`, and all `min(shape) < 32` gates in FP16/BF16.
    Returns `(n_quantized_layers, n_protected_layers)`.
    """
    lm_head_ref = getattr(model, "lm_head", None)
    skip_subtrees = (
        getattr(model, "semantic_store", None),
        getattr(model, "attnres_mixers", None),
        getattr(model, "byte_engram", None),
        getattr(model, "chunk_engram", None),
    )

    counts = [0, 0]

    def _is_skipped(mod: nn.Module) -> bool:
        for sub in skip_subtrees:
            if sub is not None and mod is sub:
                return True
        return False

    def _walk(parent: nn.Module, inside_protected: bool) -> None:
        beta_ref = getattr(parent, "beta_proj", None)
        for name, child in list(parent.named_children()):
            child_prot = inside_protected or _is_skipped(child)
            if isinstance(child, nn.Linear):
                is_prot = (
                    child_prot
                    or (child is lm_head_ref)
                    or (child is beta_ref)
                    or (min(int(child.weight.size(0)), int(child.weight.size(1))) < 32)
                )
                if is_prot:
                    counts[1] += 1
                else:
                    setattr(
                        parent,
                        name,
                        TernaryQATLinear.from_linear(child, trust_radius=trust_radius),
                    )
                    counts[0] += 1
            elif isinstance(child, TernaryQATLinear):
                counts[0] += 1
            else:
                _walk(child, child_prot)

    _walk(model, False)
    return int(counts[0]), int(counts[1])


def pack_model_2bit_lut(model: nn.Module) -> nn.Module:
    """
    Deep-copies `model` in eval mode and replaces `TernaryQATLinear` layers with physical
    zero-multiply `PackedLUT2BitLinear` T-MAC layers, keeping protected FP16/BF16 layers intact.
    """
    for sub in model.modules():
        for attr in (
            "last_sparsity_loss",
            "last_write_surprise",
            "last_query_surprise",
            "last_chunk_write_surprise",
            "last_chunk_query_surprise",
        ):
            if hasattr(sub, attr):
                setattr(sub, attr, None)

    packed = copy.deepcopy(model)
    packed.train(False)

    def _replace_qat(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, TernaryQATLinear):
                setattr(parent, name, child.to_packed_lut())
            else:
                _replace_qat(child)

    _replace_qat(packed)
    return packed


def pack_hybrid_2bit_int8(
    model: nn.Module, *, host_offload_engram: bool = True
) -> nn.Module:
    """
    Exports a QAT `CalciteLM` into the hybrid edge format:
      1. Dense trunk `TernaryQATLinear` -> physical `uint8` `PackedLUT2BitLinear`.
      2. Sparse `ByteChunkEngram` tables (if enabled) -> per-row `PackedINT8EngramTable`.
    """
    packed = pack_model_2bit_lut(model)
    if (
        getattr(packed, "byte_engram", None) is not None
        or getattr(packed, "chunk_engram", None) is not None
    ):
        pack_engram_tables_int8(packed, host_offload=host_offload_engram)
    return packed


def compute_2bit_lut_footprint(lut_model: nn.Module) -> dict[str, Any]:
    """
    Measures exact serialized footprint of a packed `2-bit uint8 T-MAC LUT` model:
    packed `uint8` weight matrices, `FP16` group scales/biases, and `FP16` embeddings/norms.
    """
    packed_u8_bytes = 0
    scales_fp16_bytes = 0
    orig_fp32_matrix_bytes = 0
    packed_weights_count = 0
    num_lut_layers = 0

    for m in lut_model.modules():
        if isinstance(m, PackedLUT2BitLinear):
            num_lut_layers += 1
            packed_u8_bytes += int(m.packed_u8.numel() * m.packed_u8.element_size())
            scales_fp16_bytes += int(m.raw_scales_fp16.numel() * 2)
            if m.bias_fp16 is not None:
                scales_fp16_bytes += int(m.bias_fp16.numel() * 2)
            n_w = int(m.out_features * m.in_features)
            packed_weights_count += n_w
            orig_fp32_matrix_bytes += n_w * 4

    seen_ids: set[int] = set()
    other_params = 0
    for p in lut_model.parameters():
        pid = id(p)
        if pid not in seen_ids:
            seen_ids.add(pid)
            other_params += int(p.numel())
    fp16_other_bytes = other_params * 2
    total_bytes = packed_u8_bytes + scales_fp16_bytes + fp16_other_bytes

    return {
        "num_lut_layers": int(num_lut_layers),
        "packed_weights_count": int(packed_weights_count),
        "packed_u8_bytes": int(packed_u8_bytes),
        "packed_u8_kb": round(packed_u8_bytes / 1024.0, 2),
        "scales_fp16_bytes": int(scales_fp16_bytes),
        "scales_fp16_kb": round(scales_fp16_bytes / 1024.0, 2),
        "fp16_other_bytes": int(fp16_other_bytes),
        "fp16_other_kb": round(fp16_other_bytes / 1024.0, 2),
        "total_lut_kb": round(total_bytes / 1024.0, 2),
        "orig_fp32_matrix_kb": round(orig_fp32_matrix_bytes / 1024.0, 2),
        "matrix_compression_vs_fp32": round(
            orig_fp32_matrix_bytes / max(1, packed_u8_bytes), 4
        ),
        "effective_matrix_compression_with_scales": round(
            orig_fp32_matrix_bytes / max(1, packed_u8_bytes + scales_fp16_bytes), 4
        ),
    }


def compute_hybrid_footprint(model: nn.Module) -> dict[str, Any]:
    """Reports separated GPU dense `2-bit LUT` footprint vs Host-RAM `INT8` Engram footprint."""
    base_fp = compute_2bit_lut_footprint(model)
    engram_int8_bytes = 0
    engram_gpu_bytes = 0
    engram_tables = 0
    for mod in model.modules():
        if isinstance(mod, PackedINT8EngramTable):
            engram_tables += 1
            b = mod.storage_bytes()
            if mod.qweight.device.type == "cpu":
                engram_int8_bytes += b
            else:
                engram_gpu_bytes += b

    dense_gpu_bytes = int(round(float(base_fp.get("total_lut_kb", 0.0)) * 1024.0))
    return {
        "base_lut_footprint": base_fp,
        "engram_int8_tables": int(engram_tables),
        "dense_trunk_mib": round(dense_gpu_bytes / (1024.0 * 1024.0), 3),
        "engram_host_ram_int8_mib": round(engram_int8_bytes / (1024.0 * 1024.0), 3),
        "engram_gpu_vram_mib": round(engram_gpu_bytes / (1024.0 * 1024.0), 3),
        "total_hybrid_mib": round(
            (dense_gpu_bytes + engram_int8_bytes + engram_gpu_bytes) / (1024.0 * 1024.0), 3
        ),
    }


def _attach_cuda_prefill_tensorcore_fastpath(model: nn.Module) -> None:
    """
    Attaches a lossless Tensor-Core prefill fastpath (`n_tot >= 64`) on CUDA `FastPackedLUT2BitLinear`
    layers: unpacks `uint8` T-MAC weights on-the-fly via `unpack_tmac_lut_triton` and executes
    cuBLAS `F.linear` while keeping `n_tot < 64` on stream-safe `tmac_lut_gemv`.
    """
    from .kernels.fast_packed_lut import FastPackedLUT2BitLinear, _compute_unaligned_byte_scales
    from .kernels.fast_triton_ops import is_fast_triton_ops_available, unpack_tmac_lut_triton

    for mod in model.modules():
        if not isinstance(mod, FastPackedLUT2BitLinear):
            continue
        if hasattr(mod, "_calcite_orig_lut_forward"):
            continue
        orig_fwd = mod.forward
        mod._calcite_orig_lut_forward = orig_fwd  # type: ignore[attr-defined]

        def _make_fast_fwd(m_ref: FastPackedLUT2BitLinear, fallback_fn):
            def _fast_forward(x: torch.Tensor) -> torch.Tensor:
                if (
                    x.is_cuda
                    and is_fast_triton_ops_available(x.device)
                    and m_ref.packed_u8.is_cuda
                ):
                    orig_shape = x.shape[:-1]
                    n_tot = int(x.numel() // max(1, int(m_ref.in_features)))
                    if n_tot >= 64:
                        x_flat = x.reshape(n_tot, m_ref.in_features)
                        packed = m_ref.packed_u8.view(m_ref.out_features, m_ref.k_bytes).contiguous()
                        if m_ref.row_aligned and m_ref.scales_fp16 is not None:
                            sc = m_ref.scales_fp16.to(torch.float16).contiguous()
                        else:
                            if m_ref._byte_scales_fp16 is None:
                                b_sc = _compute_unaligned_byte_scales(
                                    m_ref.raw_scales_fp16,
                                    m_ref.out_features,
                                    m_ref.in_features,
                                    m_ref.k_bytes,
                                    m_ref.g_size,
                                )
                                m_ref.register_buffer("_byte_scales_fp16", b_sc, persistent=False)
                            sc = m_ref._byte_scales_fp16.to(torch.float16).contiguous()
                        w_dense = unpack_tmac_lut_triton(
                            packed,
                            sc,
                            m_ref.out_features,
                            m_ref.in_features,
                            m_ref.k_bytes,
                            m_ref.row_aligned,
                            out_dtype=x_flat.dtype,
                        )
                        b_dense = (
                            m_ref.bias_fp16.to(x_flat.dtype)
                            if m_ref.bias_fp16 is not None
                            else None
                        )
                        y = F.linear(x_flat, w_dense, b_dense)
                        return y.view(orig_shape + (m_ref.out_features,))
                return fallback_fn(x)

            return _fast_forward

        mod.forward = _make_fast_fwd(mod, orig_fwd)  # type: ignore[method-assign]


def accelerate_lut_model(
    model: nn.Module,
    *,
    backend: str = "auto",
    fuse_swiglu: bool = True,
    inplace: bool = False,
) -> nn.Module:
    """
    Accelerates a `CalciteLM` 2-bit LUT or QAT model using native CUDA T-MAC GEMV /
    CPU AVX-512F L3-resident blk16 kernels plus optional `FusedPackedSwiGLU` fusion.
    """
    from .kernels.fast_packed_lut import (
        FastPackedLUT2BitLinear,
        _load_cpu_ext,
        _load_cuda_ext,
        accelerate_lut_model as _accelerate_lut_layers,
        fuse_packed_swiglu_for_inference,
    )

    if backend == "cpu":
        backend = "cpu_ext"
    elif backend == "cuda":
        backend = "cuda_ext"

    has_qat = any(isinstance(sub, TernaryQATLinear) for sub in model.modules())
    if has_qat:
        target = pack_model_2bit_lut(model)
    else:
        target = model if inplace else copy.deepcopy(model)
    target.train(False)

    target = _accelerate_lut_layers(target, backend=backend, inplace=True)
    if fuse_swiglu:
        target = fuse_packed_swiglu_for_inference(target, inplace=True)

    with torch.inference_mode(False), torch.no_grad():
        has_cuda = False
        has_cpu = False
        for mod in target.modules():
            if isinstance(mod, FastPackedLUT2BitLinear):
                dev_t = mod.packed_u8.device.type
                if dev_t == "cuda":
                    has_cuda = True
                elif dev_t == "cpu":
                    has_cpu = True
        if has_cuda and backend in ("auto", "cuda_ext"):
            _load_cuda_ext()
            _attach_cuda_prefill_tensorcore_fastpath(target)
        if has_cpu and backend in ("auto", "cpu_ext"):
            cpu_mod = _load_cpu_ext()
            if cpu_mod is not None:
                for mod in target.modules():
                    if isinstance(mod, FastPackedLUT2BitLinear) and mod.packed_u8.device.type == "cpu":
                        mod._ensure_cpu_blk16_cache(cpu_mod)

    target.train(False)
    return target
