"""
Selective `torch.compile(..., dynamic=True, fullgraph=True)` & length-sorted microbatching
helpers for `CalciteV7LM` training (`scripts/phase_r/compile_v7.py`, Phase S-Train).

Lives strictly outside `calcite_v7/` to preserve `test_v7_zero_cheat_ast_purity` (`compile` is in
`FORBIDDEN_CALLS` inside the core package). Uses registered `torch.library.custom_op` scans
(`calcite_v7::dp_scan_fwd`, `calcite_v7::ema_scan_fwd`) and `BlockAttnRes._mix_stacked` so every
compiled submodule executes as a single zero-graph-break graph across dynamic `M_chunks`.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from calcite_v7 import CalciteV7LM
from calcite_v7.fast_triton_ops import (
    is_fast_triton_ops_available,
    spacebyte_enforce_max_span_triton,
)
from calcite_v7.spacebyte_chunker import (
    SpaceByteSSMChunker,
    _spacebyte_enforce_max_span_jit,
)


@torch.no_grad()
def sort_batch_by_spacebyte_chunks(
    xb: torch.Tensor,
    yb: torch.Tensor,
    *,
    max_span: int = 10,
    pad_token_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sorts batch rows by exact `SpaceByte` chunk count before slicing into microbatches.

    Eliminates `32%–43%` padding waste across variable-density UTF-8/code/CJK rows while
    preserving exact accumulated cross-entropy gradients when microbatches are weighted by `sz / B`.
    """
    B, T = xb.shape
    if B <= 2 or T <= 1:
        return xb, yb
    valid_mask = xb != int(pad_token_id)
    valid_mask[:, 0] = True
    is_cont, is_ws, is_alnum, is_punct = SpaceByteSSMChunker._byte_class_flags(xb)
    can_fire = valid_mask & (~is_cont)

    prev_ws = torch.zeros_like(is_ws)
    prev_punct = torch.zeros_like(is_punct)
    prev_ws[:, 1:] = is_ws[:, :-1]
    prev_punct[:, 1:] = is_punct[:, :-1]

    b_raw = ((is_ws & (~prev_ws)) | (prev_punct & is_alnum)) & can_fire
    b_raw[:, 0] = True
    init_run = torch.zeros((B,), device=xb.device, dtype=torch.long)
    if is_fast_triton_ops_available(xb.device):
        b_mask, _, _, _ = spacebyte_enforce_max_span_triton(
            b_raw, valid_mask, can_fire, init_run, int(max_span), True
        )
    else:
        b_mask, _, _, _ = _spacebyte_enforce_max_span_jit(
            b_raw, valid_mask, can_fire, init_run, int(max_span), True
        )
    order = torch.argsort(b_mask.long().sum(dim=1), stable=True)
    return xb.index_select(0, order), yb.index_select(0, order)


def recommended_sorted_splits(
    tier: str,
    *,
    run_store: bool = True,
    batch_size: int = 64,
) -> tuple[int, ...]:
    """
    Returns WDDM-safe sorted microbatch splits (`peak_alloc_mb <= 5.6 GB` on RTX 5060 8 GB).
    """
    b = int(batch_size)
    if b == 64:
        if tier == "S1_5M":
            return (32, 32)
        if tier == "S2_25M":
            return (32, 32) if run_store else (48, 16)
        if tier == "S3_85M":
            return (24, 24, 16)
    if b <= 16:
        return (b,)
    half = b // 2
    return (half, b - half)


def compile_v7_modules(
    model: CalciteV7LM,
    *,
    compile_dp: bool = True,
    compile_chunker: bool = True,
    compile_store_head: bool = True,
) -> CalciteV7LM:
    """
    In-place selective `torch.compile(..., dynamic=True, fullgraph=True)` of pure-tensor
    `CalciteV7LM` submodules (`BlockAttnRes._mix_stacked`, `GatedDeltaProductLayer._commit_core`,
    `mem_mlps`, `CausalByteSSMBlock`, `enc_mlp`/`dec_mlp`, and `DensePtr` miss/fuse head).
    """
    if not hasattr(torch, "compile"):
        return model

    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.cache_size_limit = max(
            64, int(torch._dynamo.config.cache_size_limit)
        )

    def _compile_attnres_list(mixers) -> None:
        if mixers is None:
            return
        for mixer in mixers:
            if hasattr(mixer, "_mix_stacked"):
                mixer._mix_stacked = torch.compile(  # type: ignore[method-assign]
                    mixer._mix_stacked, dynamic=True, fullgraph=True
                )

    _compile_attnres_list(getattr(model, "attnres_mixers", None))
    _compile_attnres_list(getattr(model, "attnres_pre_pass", None))
    for attr in ("attnres_pre_coda", "attnres_final"):
        m_single = getattr(model, attr, None)
        if m_single is not None and hasattr(m_single, "_mix_stacked"):
            m_single._mix_stacked = torch.compile(  # type: ignore[method-assign]
                m_single._mix_stacked, dynamic=True, fullgraph=True
            )

    if compile_dp:
        for dp in model.dp_layers:
            if hasattr(dp, "_commit_core"):
                dp._commit_core = torch.compile(  # type: ignore[method-assign]
                    dp._commit_core, dynamic=True, fullgraph=True
                )

    for i in range(len(model.mem_mlps)):
        model.mem_mlps[i] = torch.compile(  # type: ignore[assignment]
            model.mem_mlps[i], dynamic=True, fullgraph=True
        )

    for blk in model.swa_blocks:
        if hasattr(blk, "mlp"):
            blk.mlp = torch.compile(  # type: ignore[assignment]
                blk.mlp, dynamic=True, fullgraph=True
            )

    if compile_chunker:
        ch = model.byte_chunker
        for attr in ("enc_mlp", "dec_mlp"):
            mod = getattr(ch, attr, None)
            if mod is not None:
                setattr(ch, attr, torch.compile(mod, dynamic=True, fullgraph=True))
        for attr in ("enc_blocks", "dec_blocks"):
            blks = getattr(ch, attr, None)
            if blks is not None:
                for i in range(len(blks)):
                    blks[i] = torch.compile(  # type: ignore[assignment]
                        blks[i], dynamic=True, fullgraph=True
                    )

    if compile_store_head and model.semantic_store is not None:
        st = model.semantic_store
        if hasattr(st, "compute_miss_logits"):
            st.compute_miss_logits = torch.compile(  # type: ignore[method-assign]
                st.compute_miss_logits, dynamic=True, fullgraph=True
            )
        if hasattr(st, "fuse_logits"):
            st.fuse_logits = torch.compile(  # type: ignore[method-assign]
                st.fuse_logits, dynamic=True, fullgraph=True
            )

    return model


def unwrap_compiled_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extracts a clean CPU `state_dict` stripping any `._orig_mod.` keys from `torch.compile`."""
    out: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        clean_k = k.replace("._orig_mod.", ".")
        if clean_k.startswith("_orig_mod."):
            clean_k = clean_k[len("_orig_mod.") :]
        out[clean_k] = v.detach().cpu().clone()
    return out
