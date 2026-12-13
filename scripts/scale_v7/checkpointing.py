"""
State-Dict-Preserving Activation Checkpointing & Selective Compile (`scripts/scale_v7/checkpointing.py`).

Design invariants:
- `0`-byte diff inside `calcite_v7/`.
- NEVER wraps child `nn.Module` instances inside a container module, so `model.state_dict()`,
  `named_parameters()`, `unwrap_compiled_state_dict()`, `grow_v7_gstack_half_to_full()`, and
  `pack_v7_model_2bit_lut()` see 100% identical parameter keys.
- `mode="mlp"` checkpoints every `SwiGLU` in `model.mem_mlps` via `checkpoint(..., use_reentrant=False)`.
- `mode="full"` additionally checkpoints every `GatedDeltaProductLayer._commit_core` (pure tensor
  function returning `(out, u_q, u_w, b_mean, b_gt1)`), preserving `dp.last_query_surprise` and
  `dp.last_write_surprise` for `DensePtrV6Store`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt_utils

from calcite_v7 import CalciteV7LM, TernaryQATLinear

VALID_CKPT_MODES: tuple[str, ...] = ("none", "mlp", "full")


def _make_mlp_ckpt_forward(mlp: nn.Module, orig_fwd: Any) -> Any:
    def _ckpt_forward(x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or not mlp.training:
            return orig_fwd(x)
        return ckpt_utils.checkpoint(orig_fwd, x, use_reentrant=False)

    return _ckpt_forward


def _make_dp_ckpt_commit_core(dp: nn.Module, orig_core: Any) -> Any:
    def _ckpt_commit_core(
        x: torch.Tensor, h_lex: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not torch.is_grad_enabled() or not dp.training:
            return orig_core(x, h_lex)
        if h_lex is None:
            return ckpt_utils.checkpoint(
                lambda x_in: orig_core(x_in, None), x, use_reentrant=False
            )
        return ckpt_utils.checkpoint(orig_core, x, h_lex, use_reentrant=False)

    return _ckpt_commit_core


def disable_v7_activation_checkpointing(model: CalciteV7LM) -> None:
    """Restores original `forward` / `_commit_core` methods patched by checkpointing."""
    for mlp in getattr(model, "mem_mlps", ()):
        if hasattr(mlp, "_v7_orig_forward"):
            mlp.forward = mlp._v7_orig_forward  # type: ignore[method-assign]
            delattr(mlp, "_v7_orig_forward")
    for dp in getattr(model, "dp_layers", ()):
        if hasattr(dp, "_v7_orig_commit_core"):
            dp._commit_core = dp._v7_orig_commit_core  # type: ignore[method-assign]
            delattr(dp, "_v7_orig_commit_core")


def enable_v7_activation_checkpointing(
    model: CalciteV7LM,
    mode: str = "mlp",
) -> dict[str, int]:
    """
    Enables activation checkpointing on `CalciteV7LM` without altering `state_dict()` keys.
    """
    m = str(mode).lower()
    if m not in VALID_CKPT_MODES:
        raise ValueError(f"Unknown ckpt_mode `{mode}`: expected one of {VALID_CKPT_MODES}")

    disable_v7_activation_checkpointing(model)
    n_mlps = 0
    n_dps = 0

    if m in ("mlp", "full"):
        for mlp in getattr(model, "mem_mlps", ()):
            orig_fwd = mlp.forward
            mlp._v7_orig_forward = orig_fwd  # type: ignore[attr-defined]
            mlp.forward = _make_mlp_ckpt_forward(mlp, orig_fwd)  # type: ignore[method-assign]
            n_mlps += 1

    if m == "full":
        for dp in getattr(model, "dp_layers", ()):
            if hasattr(dp, "_commit_core"):
                orig_core = dp._commit_core
                dp._v7_orig_commit_core = orig_core  # type: ignore[attr-defined]
                dp._commit_core = _make_dp_ckpt_commit_core(dp, orig_core)  # type: ignore[method-assign]
                n_dps += 1

    return {"checkpointed_mlps": n_mlps, "checkpointed_dp_layers": n_dps}


def _module_has_qat(mod: nn.Module) -> bool:
    return any(isinstance(sub, TernaryQATLinear) for sub in mod.modules())


def compile_v7_for_scale(
    model: CalciteV7LM,
    *,
    ckpt_mode: str = "none",
    is_qat: bool = False,
    compile_qat: bool = True,
) -> dict[str, Any]:
    """
    Applies selective `torch.compile(..., dynamic=True, fullgraph=True)` safely alongside
    activation checkpointing and `TernaryQATLinear`.

    Because `quantize_ternary_weights_ls` and `quest_ternary_ste` are pure tensor ops,
    `compile_qat=True` fuses QAT linear layers cleanly unless disabled (`compile_qat=False`).
    """
    cm = str(ckpt_mode).lower()
    if cm not in VALID_CKPT_MODES:
        raise ValueError(f"Unknown ckpt_mode `{ckpt_mode}`: expected one of {VALID_CKPT_MODES}")

    allow_qat_compile = (not is_qat) or bool(compile_qat)
    info: dict[str, Any] = {
        "compiled_attnres": 0,
        "compiled_dp": 0,
        "compiled_mlps": 0,
        "compiled_chunker": 0,
        "compiled_store_head": 0,
        "ckpt_mode": cm,
        "is_qat": bool(is_qat),
        "compile_qat": bool(compile_qat),
    }
    if not hasattr(torch, "compile"):
        return info

    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.cache_size_limit = max(
            64, int(torch._dynamo.config.cache_size_limit)
        )

    # Whole-trunk single fullgraph compile for `p4b_pure_dp` when `ckpt_mode="none"`.
    # Eliminates ~32 per-microbatch CompiledFunction boundaries & fuses all O(L) BlockAttnRes sums
    # (-1.3 GB VRAM and -100+ ms/step vs per-layer compile).
    whole_trunk_compiled = False
    if (
        cm == "none"
        and getattr(model, "trunk_mode", "") == "p4b_pure_dp"
        and hasattr(model, "_forward_p4b_trunk")
        and (
            allow_qat_compile
            or (
                not any(_module_has_qat(dp) for dp in model.dp_layers)
                and not any(_module_has_qat(mlp) for mlp in model.mem_mlps)
            )
        )
    ):
        model._forward_p4b_trunk = torch.compile(  # type: ignore[method-assign]
            model._forward_p4b_trunk, dynamic=True, fullgraph=True
        )
        info["compiled_whole_trunk"] = 1
        info["compiled_attnres"] = len(getattr(model, "attnres_mixers", ()))
        info["compiled_dp"] = len(model.dp_layers)
        info["compiled_mlps"] = len(model.mem_mlps)
        whole_trunk_compiled = True

    if not whole_trunk_compiled:
        for attr in ("attnres_mixers", "attnres_pre_pass"):
            mixers = getattr(model, attr, None)
            if mixers is not None:
                for mixer in mixers:
                    if hasattr(mixer, "_mix_stacked"):
                        mixer._mix_stacked = torch.compile(  # type: ignore[method-assign]
                            mixer._mix_stacked, dynamic=True, fullgraph=True
                        )
                        info["compiled_attnres"] += 1
                    if hasattr(mixer, "_mix_with_logits"):
                        mixer._mix_with_logits = torch.compile(  # type: ignore[method-assign]
                            mixer._mix_with_logits, dynamic=True, fullgraph=True
                        )
        for attr in ("attnres_pre_coda", "attnres_final"):
            m_single = getattr(model, attr, None)
            if m_single is not None and hasattr(m_single, "_mix_stacked"):
                m_single._mix_stacked = torch.compile(  # type: ignore[method-assign]
                    m_single._mix_stacked, dynamic=True, fullgraph=True
                )
                info["compiled_attnres"] += 1

        # Compile DP commit core when not checkpointed
        if cm != "full":
            for dp in model.dp_layers:
                if hasattr(dp, "_commit_core") and (allow_qat_compile or not _module_has_qat(dp)):
                    dp._commit_core = torch.compile(  # type: ignore[method-assign]
                        dp._commit_core, dynamic=True, fullgraph=True
                    )
                    info["compiled_dp"] += 1

        # Compile mem_mlps for both `none` and `mlp` (safe under `use_reentrant=False` checkpointing)
        if cm in ("none", "mlp"):
            for i in range(len(model.mem_mlps)):
                if allow_qat_compile or not _module_has_qat(model.mem_mlps[i]):
                    model.mem_mlps[i] = torch.compile(  # type: ignore[assignment]
                        model.mem_mlps[i], dynamic=True, fullgraph=True
                    )
                    info["compiled_mlps"] += 1

    # Compile byte_chunker: fuse entire byte-level encoder/decoder paths on SpaceByte
    ch = model.byte_chunker
    if (
        hasattr(ch, "_encode_byte_core")
        and hasattr(ch, "_decode_pre_core")
        and hasattr(ch, "decode_post_mlp")
        and (allow_qat_compile or not _module_has_qat(ch))
    ):
        ch._encode_byte_core = torch.compile(  # type: ignore[method-assign]
            ch._encode_byte_core, dynamic=True, fullgraph=True
        )
        ch._decode_pre_core = torch.compile(  # type: ignore[method-assign]
            ch._decode_pre_core, dynamic=True, fullgraph=True
        )
        ch.decode_post_mlp = torch.compile(  # type: ignore[method-assign]
            ch.decode_post_mlp, dynamic=True, fullgraph=True
        )
        info["compiled_chunker"] += 3
    else:
        for attr in ("enc_mlp", "dec_mlp"):
            mod = getattr(ch, attr, None)
            if mod is not None and (allow_qat_compile or not _module_has_qat(mod)):
                setattr(ch, attr, torch.compile(mod, dynamic=True, fullgraph=True))
                info["compiled_chunker"] += 1
        for attr in ("enc_blocks", "dec_blocks"):
            blks = getattr(ch, attr, None)
            if blks is not None:
                for i in range(len(blks)):
                    if allow_qat_compile or not _module_has_qat(blks[i]):
                        blks[i] = torch.compile(  # type: ignore[assignment]
                            blks[i], dynamic=True, fullgraph=True
                        )
                        info["compiled_chunker"] += 1

    if hasattr(model, "_lm_head_from_byte"):
        model._lm_head_from_byte = torch.compile(  # type: ignore[method-assign]
            model._lm_head_from_byte, dynamic=True, fullgraph=True
        )
        info["compiled_chunker"] += 1

    # DensePtr store head is always FP16/BF16-protected (0 QAT layers)
    if model.semantic_store is not None:
        st = model.semantic_store
        if hasattr(st, "_build_batch_core"):
            st._build_batch_core = torch.compile(  # type: ignore[method-assign]
                st._build_batch_core, dynamic=True, fullgraph=True
            )
            info["compiled_store_head"] += 1
        if hasattr(st, "_read_batch_block"):
            st._read_batch_block = torch.compile(  # type: ignore[method-assign]
                st._read_batch_block, dynamic=True, fullgraph=True
            )
            info["compiled_store_head"] += 1
        if hasattr(st, "compute_miss_logits"):
            st.compute_miss_logits = torch.compile(  # type: ignore[method-assign]
                st.compute_miss_logits, dynamic=True, fullgraph=True
            )
            info["compiled_store_head"] += 1
        if hasattr(st, "fuse_logits"):
            st.fuse_logits = torch.compile(  # type: ignore[method-assign]
                st.fuse_logits, dynamic=True, fullgraph=True
            )
            info["compiled_store_head"] += 1

    return info
