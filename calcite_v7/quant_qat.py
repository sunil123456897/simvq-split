"""
Calcite v7 `1.58 / 2-Bit LUT` Quantization-Aware Training (`calcite_v7/quant_qat.py`, Probe 5).

Implements Blueprint Axis 5 / Section 5.5 invariants:
- Non-learnable 32-channel 2-step Least-Squares ternary quantization (`{-1, 0, +1} * scale`
  via `simvq_split.quant_lut.quantize_ternary_weights_ls` — zero learnable scales, preventing
  *Ternary Mamba* zero-ratio collapse).
- QuEST Trust Gradient Estimator (`arXiv:2502.05003`): forward uses exact `w_tern`, backward
  gates straight-through gradients to the trust interval `|w| <= trust_radius * scale`.
- Strict FP16/BF16 gate protection: `lm_head`/`tok_emb`, `semantic_store.*`, `attnres_*`,
  `mor_routers.*`, `beta_proj`, and every linear projection with `min(shape) < 32`
  (`alpha_down/up`, `g_down/up`, `a_down/up`, `router_q/k`) remain strictly unquantized.
- Physical zero-multiply `uint8` T-MAC packing via `pack_v7_model_2bit_lut()` reusing
  `simvq_split.quant_lut.PackedLUT2BitLinear` with exact `< 1e-4` logits parity.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from simvq_split.quant_lut import PackedLUT2BitLinear, quantize_ternary_weights_ls


def quest_ternary_ste(w: torch.Tensor, trust_radius: float = 1.5) -> torch.Tensor:
    """
    Non-learnable 32-channel LS-optimal ternary quantization (`{-1, 0, +1} * scale_fp16`)
    with QuEST Trust Gradient Estimator (`dy/dw = 1` iff `|w| <= trust_radius * scale`).
    Uses exact `float16` scale round-trip matching physical `PackedLUT2BitLinear` (`< 1e-5` parity).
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


def apply_v7_ternary_qat(
    model: nn.Module, *, trust_radius: float = 1.5
) -> tuple[int, int]:
    """
    Replaces large body `nn.Linear` layers (`min(shape) >= 32`) in `model` with
    `TernaryQATLinear`, while strictly protecting `lm_head`, `semantic_store`,
    `attnres_mixers`, `mor_routers`, `beta_proj`, and all `min(shape) < 32` gates in FP16/BF16.
    Returns `(n_quantized_layers, n_protected_layers)`.
    """
    lm_head_ref = getattr(model, "lm_head", None)
    skip_subtrees = (
        getattr(model, "semantic_store", None),
        getattr(model, "attnres_mixers", None),
        getattr(model, "mor_routers", None),
        getattr(model, "attnres_pre_pass", None),
        getattr(model, "attnres_pre_coda", None),
        getattr(model, "attnres_final", None),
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


def pack_v7_model_2bit_lut(model: nn.Module) -> nn.Module:
    """
    Deep-copies `model` in eval mode and replaces ONLY `TernaryQATLinear` body layers
    with physical zero-multiply `PackedLUT2BitLinear` T-MAC layers, keeping all protected
    FP16/BF16 gates, norms, embeddings, and `semantic_store` intact.
    """
    for sub in model.modules():
        for attr in (
            "last_commit_loss",
            "last_gate_loss",
            "last_ratio_loss",
            "last_sparsity_loss",
            "last_epistemic_uncertainty",
            "last_write_surprise",
            "last_query_surprise",
            "last_chunk_write_surprise",
            "_last_mor_loss",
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


def accelerate_v7_lut_model(
    model: nn.Module,
    *,
    backend: str = "auto",
    fuse_swiglu: bool = True,
    inplace: bool = False,
) -> nn.Module:
    """
    Accelerates a `CalciteV7LM` 2-bit LUT or QAT model using `kernels.fast_packed_lut`
    (`cuda_ext` stream-safe T-MAC GEMV / `cpu_ext` AVX-512F L3-resident blk16) plus
    optional lossless `FusedPackedSwiGLU` fusion, pre-warming backend caches outside
    `torch.inference_mode()`.
    """
    from kernels.fast_packed_lut import (
        FastPackedLUT2BitLinear,
        _load_cpu_ext,
        _load_cuda_ext,
        accelerate_lut_model,
        fuse_packed_swiglu_for_inference,
    )

    if backend == "cpu":
        backend = "cpu_ext"
    elif backend == "cuda":
        backend = "cuda_ext"

    has_qat = any(isinstance(sub, TernaryQATLinear) for sub in model.modules())
    if has_qat:
        target = pack_v7_model_2bit_lut(model)
    else:
        target = model if inplace else copy.deepcopy(model)
    target.train(False)

    target = accelerate_lut_model(target, backend=backend, inplace=True)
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


def _attach_cuda_prefill_tensorcore_fastpath(model: nn.Module) -> None:
    """
    Attaches a lossless Tensor-Core prefill fastpath (`n_tot >= 64`) on CUDA `FastPackedLUT2BitLinear`
    layers without mutating `kernels/` or `state_dict()`: unpacks `uint8` T-MAC weights on-the-fly
    via `unpack_tmac_lut_triton` and executes cuBLAS `F.linear` (keeping `n_tot < 64` on `tmac_lut_gemv`).
    """
    from kernels.fast_packed_lut import FastPackedLUT2BitLinear, _compute_unaligned_byte_scales
    from .fast_triton_ops import is_fast_triton_ops_available, unpack_tmac_lut_triton

    for mod in model.modules():
        if not isinstance(mod, FastPackedLUT2BitLinear):
            continue
        if hasattr(mod, "_v7_orig_lut_forward"):
            continue
        orig_fwd = mod.forward
        mod._v7_orig_lut_forward = orig_fwd  # type: ignore[attr-defined]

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
                        # Unpack exact `{-1, 0, +1} * scale_fp16` into `x_flat.dtype` (0.0 weight error)
                        # and execute cuBLAS GEMM (`< 1e-5` parity in FP32, full Tensor Cores in BF16/FP16).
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
