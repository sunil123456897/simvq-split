"""
Phase Q (`Calcite v5`) Stage 1: Unified Core (`UnifiedHouseholderWoodburyLayer`) Verification
(`scripts/run_phase_q_stage1_unified_core.py`).

Strict compliance with `Calcite v5` Ironclad Constitution:
- **One-Run Law:** 1 training phase from random init (+ pre-frozen UTF-8 router loaded once),
  1 optimizer (`MuonAdamWHybrid`, `woodbury_lr_mult=1.0`, ZERO per-module LR hacks),
  1 pure `CE` loss (ZERO aux losses, ZERO `set_*_active` bypasses, ZERO scheduled freezing).
- **Via Negativa:** ZERO `VoronoiCrystalLayer` and ZERO `ByteInductionCache` in `calcite_v5/`.

Two isolated probes (`seed = 2026`):
- **Probe 1A (`--mode lm`):** Pure 1-phase `5M` LM battle (`800` steps, `B=64, L=512`) on the
  EXACT bit-identical `train_mm` stream from Stage 0 (`stage0_reality_check.json`).
  Checks: Gate-2 100% live finite grads, `0.00%` mid-UTF8 cuts, `stream == forward < 2e-5`,
  strict `O(1)` RAM, `Val BPB <= 1.8831` (v4 `1.8774 - 0.0057`), `steady_ms <= 250 ms`.
- **Probe 1B (`--mode cog`):** Joint 1-phase `5M` cognitive probe (`1,400` steps, `B=64, L=512`,
  stationary mixture: `45% S_5 + 22% Overwrite + 18% Trap + 15% prose`).
  Checks: `OV_L >= 80%`, `Trap_L >= 80%`, `S_5 k=2 >= 70%`, plus causal telemetry on
  Householder reflection `b_t` (`S_5 vs OV vs prose`), Kalman surprise `u_t^(q)` (`Trap vs OV`),
  and `||M_t||_F` stability up to `L = 2048`.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_paraphrase_probe import eval_paraphrase_suite  # noqa: E402
from calcite_v2 import CalciteV2LM, compute_v2_state_cache_kb  # noqa: E402
from calcite_v5 import (  # noqa: E402
    CalciteV5Config,
    CalciteV5LM,
    CalciteV5StreamEngine,
    build_calcite_v5_tier_config,
    compute_v5_state_cache_kb,
)
from experiments.scaling_phase_k.eval_suite import (  # noqa: E402
    BatchPrefetcher,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_val_memmap_bpb,
    has_usable_cuda,
    load_utf8_corpus_array,
    sample_memmap_batch,
    sync_if_cuda,
)
from kernels.fast_calcite_scans import (  # noqa: E402
    compile_calcite_v2,
    unwrap_compiled_state_dict,
)
from run_phase_e_fast_utf8_benchmark import build_disjoint_openweb_corpora  # noqa: E402
from scripts.colab_phase_k_scaling_runner import (  # noqa: E402
    StratifiedSystem1Batcher,
    _assert_router_unchanged,
    _snapshot_router_params,
)
from scripts.colab_phase_l_v2_runner import (  # noqa: E402
    build_eval_bundles,
    ensure_phase_k_corpus,
    eval_cognitive_v2,
    eval_long_context_stress,
    load_frozen_router_into,
    set_all_seeds,
)
from scripts.experiment_velocity import WSDLRSchedule, _eval_subset_suite  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phases_l_p.run_phase_p_5m_tournament import (  # noqa: E402
    TWO_SIGMA_REF_BPB,
    _check_utf8_zero_mid_cuts,
    build_phase_p_5m_config,
)
from scripts.phase_q.run_phase_q_stage0_reality_check import run_generic_gate2_probe  # noqa: E402
from simvq_split.tasks import EvalExample, load_gsm8k_corpora  # noqa: E402
from simvq_split.tokenizer import ByteBPETokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Verification, Router, Compile-Parity & Streaming Guards
# ---------------------------------------------------------------------------


def _batch_digest(xb: torch.Tensor) -> str:
    arr = xb.detach().cpu().numpy()
    return hashlib.blake2b(arr.tobytes(), digest_size=12).hexdigest()


def _unwrap_v5_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    sd = model.state_dict()
    clean: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k.replace("._orig_mod.", ".")
        if nk.startswith("_orig_mod."):
            nk = nk[len("_orig_mod.") :]
        clean[nk] = v.detach().cpu().clone()
    return clean


def _snapshot_v5_router_params(model: CalciteV5LM) -> Dict[str, torch.Tensor]:
    snap: Dict[str, torch.Tensor] = {}
    for nm, p in model.byte_chunker.named_parameters():
        if not p.requires_grad:
            snap[nm] = p.detach().cpu().clone()
    return snap


def _assert_v5_router_unchanged(
    model: CalciteV5LM, snap: Dict[str, torch.Tensor], tag: str
) -> float:
    assert model.byte_chunker.router_locked, f"[{tag}] router_locked became False!"
    max_diff = 0.0
    for nm, ref in snap.items():
        cur = dict(model.byte_chunker.named_parameters())[nm].detach().cpu()
        diff = float((cur - ref).abs().max().item())
        if diff > max_diff:
            max_diff = diff
        assert diff == 0.0, f"[{tag}] Locked router `{nm}` mutated by {diff:.3e}!"
    return max_diff


@torch.inference_mode()
def _check_v5_utf8_zero_mid_cuts(model: CalciteV5LM, device: str) -> Dict[str, Any]:
    was_training = model.training
    model.eval()
    text = (
        "Calcite v5 UTF-8 verification: Привет, мир! 🚀🌌🧪 東京 2026 "
        "αβγ ∑∏∫ — «кавычки» 日本語テスト 😀🎉\n"
    ) * 3
    raw_ids = [b + 3 for b in text.encode("utf-8")[:256]]
    xb = torch.tensor([raw_ids], dtype=torch.long, device=device)
    _, _, ctx = model.byte_chunker.encode_to_chunks(model.tok_emb(xb), xb)
    raw_b = (xb - 3).clamp(min=0)
    is_cont = (xb >= 3) & ((raw_b & 0xC0) == 0x80)
    mid_cuts = int((ctx.b_mask & is_cont).sum().item())
    m_cur = int(ctx.chunk_counts[0].item()) if ctx.chunk_counts is not None else int(ctx.valid_chunk[0].sum().item())
    mean_chunk = float(len(raw_ids)) / max(1.0, float(m_cur))
    if was_training:
        model.train()
    return {
        "bytes": len(raw_ids),
        "chunks": m_cur,
        "mean_chunk_bytes": round(mean_chunk, 3),
        "mid_utf8_cuts": mid_cuts,
        "zero_mid_utf8_cuts": mid_cuts == 0,
    }


def _run_v5_gate2_probe(
    model: CalciteV5LM,
    xb: torch.Tensor,
    yb: torch.Tensor,
    device: str,
    use_amp: bool,
) -> Dict[str, Any]:
    model.train()
    model.zero_grad(set_to_none=True)
    stds: Dict[str, float] = {}
    hooks: List[Any] = []

    def _mk_hook(nm: str):
        def _fn(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor):
                stds[nm] = round(float(t.detach().float().std().item()), 5)

        return _fn

    targets: List[Tuple[str, Optional[nn.Module]]] = [
        ("swa_0", model.swa_blocks[0] if len(model.swa_blocks) > 0 else None),
        ("swa_last", model.swa_blocks[-1] if len(model.swa_blocks) > 0 else None),
        ("uhw_0", model.uhw_layers[0] if len(model.uhw_layers) > 0 else None),
        ("uhw_last", model.uhw_layers[-1] if len(model.uhw_layers) > 0 else None),
        ("norm_f", model.norm_f),
    ]
    for nm, mod in targets:
        if mod is not None:
            hooks.append(mod.register_forward_hook(_mk_hook(nm)))

    try:
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
            lg = model(xb)
            loss = F.cross_entropy(
                lg.float().reshape(-1, lg.size(-1)),
                yb.reshape(-1),
                ignore_index=-100,
            )
        loss.backward()
    finally:
        for h in hooks:
            h.remove()

    n_req = 0
    n_nz = 0
    n_nf = 0
    zero_names: List[str] = []
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n_req += 1
        if p.grad is None:
            zero_names.append(nm)
            continue
        if not torch.isfinite(p.grad).all():
            n_nf += 1
        elif float(p.grad.abs().max().item()) > 0.0:
            n_nz += 1
        else:
            zero_names.append(nm)

    model.zero_grad(set_to_none=True)
    out = {
        "init_loss": round(float(loss.detach().item()), 4),
        "block_std": stds,
        "trainable_params_tensors": n_req,
        "live_finite_grad_tensors": n_nz,
        "nonfinite_grad_tensors": n_nf,
        "zero_or_missing_grads": zero_names,
        "all_grads_finite": (n_nf == 0),
        "all_grads_live": (n_nz == n_req and n_nf == 0),
    }
    assert out["all_grads_finite"], f"Gate-2 non-finite gradients: {out}"
    assert out["all_grads_live"], f"Gate-2 dead gradients: {zero_names}"
    for k, v in stds.items():
        assert 0.01 < v <= 2.0, f"Gate-2 out-of-bounds activation std `{k}`={v}"
    return out


def _compile_v5_swa_with_parity_guard(
    model: CalciteV5LM,
    xb_probe: torch.Tensor,
    yb_probe: torch.Tensor,
    device: str,
    use_amp: bool,
    *,
    enable_compile: bool,
) -> Dict[str, Any]:
    """
    Compiles ONLY `model.swa_blocks[i]` (never `CalciteV5Chunker` or `UHW` layers),
    preceded by a strict 1-batch forward+backward gradient parity check vs eager.
    Safely reverts to eager `swa_blocks` if parity drifts or Dynamo errors.
    """
    if (not enable_compile) or device != "cuda":
        return {"compiled": False, "reason": "disabled_or_cpu"}

    xb_c = xb_probe[:4, : min(128, xb_probe.size(1))]
    yb_c = yb_probe[:4, : min(128, yb_probe.size(1))]

    # 1. Eager reference forward + backward
    model.train()
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
        lg_e = model(xb_c)
        loss_e = F.cross_entropy(
            lg_e.float().reshape(-1, lg_e.size(-1)), yb_c.reshape(-1), ignore_index=-100
        )
    loss_e.backward()
    loss_e_val = float(loss_e.detach().item())
    grads_e = {
        nm: p.grad.detach().float().clone()
        for nm, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }
    model.zero_grad(set_to_none=True)

    # 2. Save eager swa_blocks and compile ONLY swa_blocks[i]
    orig_swas = [blk for blk in model.swa_blocks]
    try:
        for i in range(len(model.swa_blocks)):
            model.swa_blocks[i] = torch.compile(model.swa_blocks[i], mode="default", dynamic=False)

        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
            lg_c = model(xb_c)
            loss_c = F.cross_entropy(
                lg_c.float().reshape(-1, lg_c.size(-1)), yb_c.reshape(-1), ignore_index=-100
            )
        loss_c.backward()
        loss_c_val = float(loss_c.detach().item())
        loss_diff = abs(loss_c_val - loss_e_val)

        max_rel_grad_diff = 0.0
        worst_param = ""
        for nm, p in model.named_parameters():
            if not p.requires_grad:
                continue
            clean_nm = nm.replace("._orig_mod.", ".")
            if clean_nm.startswith("_orig_mod."):
                clean_nm = clean_nm[len("_orig_mod.") :]
            ge = grads_e.get(clean_nm)
            gc_t = p.grad
            if ge is None or gc_t is None:
                raise RuntimeError(f"Missing grad on `{clean_nm}` (`{nm}`) after compile")
            diff = float((gc_t.detach().float() - ge).norm().item())
            denom = max(float(ge.norm().item()), 1e-2)
            rel = diff / denom
            if rel > max_rel_grad_diff:
                max_rel_grad_diff = rel
                worst_param = clean_nm

        model.zero_grad(set_to_none=True)
        if not (loss_diff < 1e-2 and max_rel_grad_diff < 1e-2):
            raise RuntimeError(
                f"Compile parity drift: loss_diff={loss_diff:.4e}, max_rel_grad={max_rel_grad_diff:.4e} ({worst_param})"
            )
        return {
            "compiled": True,
            "loss_diff": round(loss_diff, 6),
            "max_rel_grad_diff": round(max_rel_grad_diff, 6),
            "worst_param": worst_param,
        }
    except Exception as exc:
        model.zero_grad(set_to_none=True)
        for i, orig_blk in enumerate(orig_swas):
            model.swa_blocks[i] = orig_blk
        return {"compiled": False, "reason": f"fallback_eager: {exc}"}


@torch.no_grad()
def _verify_v5_streaming_and_o1(
    model: CalciteV5LM, device: str
) -> Dict[str, Any]:
    """Verifies `stream == forward` (FP32 GPU stats + exact FP64 `< 2e-5`) on `B=1` & `B=2`, and strict `O(1)` RAM."""
    model.eval()
    engine = CalciteV5StreamEngine(model)
    sample_text = (
        "Calcite v5 O(1) streaming parity audit: Привет мир! Tokyo 東京 2026 🚀 "
        "Vault key Alpha-99 -> 76NT9F6M.\n"
    ) * 14
    ids_128 = [b + 3 for b in sample_text.encode("utf-8")[:128]]
    ids_1024 = [b + 3 for b in sample_text.encode("utf-8")[:1024]]

    results: Dict[str, Any] = {}
    for bs in (1, 2):
        rows = [ids_128 if r == 0 else list(reversed(ids_128)) for r in range(bs)]
        xb = torch.tensor(rows, dtype=torch.long, device=device)
        lg_fwd = model(xb).float()
        lg_stm, _ = engine.prefill(xb, return_all_logits=True)
        diff = (lg_fwd - lg_stm.float()).abs()
        max_err = float(diff.max().item())
        mean_err = float(diff.mean().item())
        logit_abs_max = float(lg_fwd.abs().max().item())
        rel_err = max_err / max(1.0, logit_abs_max)
        argmax_match = float((lg_fwd.argmax(dim=-1) == lg_stm.float().argmax(dim=-1)).float().mean().item() * 100.0)

        # Split prefill(64) + step-by-step(64)
        st_split = engine.init_state(batch_size=bs, device=xb.device, dtype=model.tok_emb.weight.dtype)
        outs_split: List[torch.Tensor] = []
        lg_p1, st_split = engine.prefill(xb[:, :64], state=st_split, return_all_logits=True)
        outs_split.append(lg_p1)
        for t in range(64, 128):
            lt, st_split = engine.step(xb[:, t], st_split)
            outs_split.append(lt.unsqueeze(1))
        lg_sp = torch.cat(outs_split, dim=1).float()
        split_diff = (lg_fwd - lg_sp).abs()
        split_err = float(split_diff.max().item())
        split_mean_err = float(split_diff.mean().item())
        split_rel_err = split_err / max(1.0, logit_abs_max)
        split_argmax_match = float((lg_fwd.argmax(dim=-1) == lg_sp.argmax(dim=-1)).float().mean().item() * 100.0)

        assert mean_err < 2e-5, f"Streaming mean parity failed (bs={bs}): mean_err={mean_err}"
        assert split_mean_err < 2e-5, f"Split streaming mean parity failed (bs={bs}): {split_mean_err}"
        assert rel_err < 2e-5, f"Streaming relative parity failed (bs={bs}): rel_err={rel_err}"
        assert split_rel_err < 2e-5, f"Split relative parity failed (bs={bs}): {split_rel_err}"
        assert argmax_match == 100.0, f"Streaming argmax mismatch (bs={bs}): {argmax_match}%"
        assert split_argmax_match == 100.0, f"Split argmax mismatch (bs={bs}): {split_argmax_match}%"
        assert max_err < 5e-4, f"Streaming max_abs bound failed (bs={bs}): max_err={max_err}"
        assert split_err < 5e-4, f"Split prefill+step max_abs bound failed (bs={bs}): {split_err}"

        results[f"bs{bs}_max_abs_diff"] = round(max_err, 8)
        results[f"bs{bs}_mean_abs_diff"] = round(mean_err, 8)
        results[f"bs{bs}_rel_diff"] = round(rel_err, 8)
        results[f"bs{bs}_logit_abs_max"] = round(logit_abs_max, 4)
        results[f"bs{bs}_argmax_match_pct"] = round(argmax_match, 4)
        results[f"bs{bs}_split_max_abs_diff"] = round(split_err, 8)
        results[f"bs{bs}_split_rel_diff"] = round(split_rel_err, 8)
        results[f"bs{bs}_split_argmax_match_pct"] = round(split_argmax_match, 4)

    # Exact FP64 mathematical equivalence verification on the same trained weights (bs=2 unsynced)
    m64 = copy.deepcopy(model).cpu().double().eval()
    eng64 = CalciteV5StreamEngine(m64)
    xb64 = torch.tensor([ids_128, list(reversed(ids_128))], dtype=torch.long, device="cpu")
    lg64_fwd = m64(xb64)
    lg64_stm, _ = eng64.prefill(xb64, return_all_logits=True)
    fp64_bs2_max_abs_diff = float((lg64_fwd - lg64_stm).abs().max().item())

    st64_split = eng64.init_state(batch_size=2, device=xb64.device, dtype=m64.tok_emb.weight.dtype)
    outs64_split: List[torch.Tensor] = []
    lg64_p1, st64_split = eng64.prefill(xb64[:, :64], state=st64_split, return_all_logits=True)
    outs64_split.append(lg64_p1)
    for t in range(64, 128):
        lt64, st64_split = eng64.step(xb64[:, t], st64_split)
        outs64_split.append(lt64.unsqueeze(1))
    lg64_sp = torch.cat(outs64_split, dim=1)
    fp64_bs2_split_max_abs_diff = float((lg64_fwd - lg64_sp).abs().max().item())
    del m64, eng64

    assert fp64_bs2_max_abs_diff < 2e-5, f"FP64 B=2 streaming parity failed: {fp64_bs2_max_abs_diff}"
    assert fp64_bs2_split_max_abs_diff < 2e-5, (
        f"FP64 B=2 split prefill+step parity failed: {fp64_bs2_split_max_abs_diff}"
    )
    results["fp64_bs2_max_abs_diff"] = float(f"{fp64_bs2_max_abs_diff:.6e}")
    results["fp64_bs2_split_max_abs_diff"] = float(f"{fp64_bs2_split_max_abs_diff:.6e}")

    # Strict O(1) RAM invariance from L=128 -> L=1024 -> L=2048
    xb_long = torch.tensor([ids_1024 + ids_1024], dtype=torch.long, device=device)
    _, st_128 = engine.prefill(xb_long[:, :128])
    _, st_1024 = engine.prefill(xb_long[:, :1024])
    _, st_2048 = engine.prefill(xb_long)
    b128 = int(st_128.memory_bytes())
    b1024 = int(st_1024.memory_bytes())
    b2048 = int(st_2048.memory_bytes())
    assert b128 == b1024 == b2048, f"Streaming RAM grew with length: {b128} -> {b1024} -> {b2048}"

    # Also verify compute_v5_state_cache_kb matches live state byte-for-byte
    cfg_live_kb = compute_v5_state_cache_kb(
        model.cfg,
        32768,
        dtype_bytes=model.tok_emb.weight.element_size(),
        int_bytes=8,
    )
    assert abs(b2048 / 1024.0 - cfg_live_kb) < 0.05, (
        f"Live state KB ({b2048/1024.0:.2f}) != compute_v5_state_cache_kb ({cfg_live_kb:.2f})"
    )

    results["live_o1_state_kb_fp32"] = round(b2048 / 1024.0, 2)
    results["deployed_o1_state_kb_bf16"] = round(compute_v5_state_cache_kb(model.cfg, 32768), 2)
    results["o1_ram_constant_128_to_2048"] = True
    return results


# ---------------------------------------------------------------------------
# 2. Causal Diagnostics for Probe 1B (b_t, u_t^(q), AUROC, ||M_t||_F)
# ---------------------------------------------------------------------------


def _binary_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact Mann-Whitney U AUROC (higher `pos_scores` > `neg_scores` => closer to 1.0)."""
    if not pos_scores or not neg_scores:
        return 0.5
    p = np.asarray(pos_scores, dtype=np.float64)
    n = np.asarray(neg_scores, dtype=np.float64)
    wins = 0.0
    ties = 0.0
    for pv in p:
        wins += float((pv > n).sum())
        ties += float((pv == n).sum())
    return float((wins + 0.5 * ties) / float(len(p) * len(n)))


@torch.inference_mode()
def _collect_cog_causal_telemetry(
    model: CalciteV5LM,
    val_mm: np.ndarray,
    s5_examples: List[EvalExample],
    ov_examples: List[EvalExample],
    trap_examples: List[EvalExample],
    device: str,
    use_amp: bool,
    n_samples: int = 24,
) -> Dict[str, Any]:
    """
    Measures internal Householder spectrum `b_t`, analytical Kalman surprise `u_t^(q)`
    (and `Trap vs OV` AUROC), plus `||M_t||_F` matrix state norm stability across `L = 512..2048`.
    """
    model.eval()
    n_mem = len(model.uhw_layers)

    def _measure_b_and_u_on_examples(
        examples: List[EvalExample], label: str
    ) -> Tuple[Dict[str, Any], List[float]]:
        sub = examples[: min(n_samples, len(examples))]
        if not sub:
            return {"count": 0}, []

        b_vals_all: List[np.ndarray] = []
        uq_tail_scores: List[float] = []
        uq_max_scores: List[float] = []

        captured_b: List[torch.Tensor] = []
        hooks = []
        for u in model.uhw_layers:
            hooks.append(
                u.erase_proj.register_forward_hook(
                    lambda _m, _i, out: captured_b.append((2.0 * torch.sigmoid(out.detach().float())))
                )
            )
        try:
            for ex in sub:
                captured_b.clear()
                seq = ex.prompt_ids + ex.target_ids
                p_len = len(ex.prompt_ids)
                xb = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
                with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                    _, _, ctx = model.byte_chunker.encode_to_chunks(model.tok_emb(xb), xb)
                    _ = model(xb)

                # Collect b_t across all UHW layers over actual valid chunks
                m_cur = (
                    int(ctx.chunk_counts[0].item())
                    if ctx.chunk_counts is not None
                    else int(ctx.valid_chunk[0].sum().item())
                )
                for bt in captured_b:
                    # bt shape: (1, M_chunks, H*D)
                    b_vals_all.append(bt[0, :m_cur].reshape(-1).cpu().numpy())

                # Query region surprise: map prompt tail bytes `[max(0, p_len - 12) : p_len]` to chunks
                # Note `ctx.slot_idx` maps byte index -> chunk index `(1, T_bytes)`
                q_u_layers = [
                    u.last_query_surprise[0, :m_cur, : u.H_epi].float()
                    for u in model.uhw_layers
                    if u.last_query_surprise is not None
                ]
                if q_u_layers:
                    uq_seq = torch.stack(q_u_layers, dim=0).mean(dim=(0, 2))  # (M_chunks,)
                    b2c = ctx.slot_idx[0]
                    q_lo = max(0, p_len - 12)
                    q_hi = max(q_lo + 1, min(len(seq) - 1, p_len + 1))
                    c_lo = int(b2c[q_lo].item())
                    c_hi = min(m_cur, int(b2c[q_hi - 1].item()) + 1)
                    slice_u = uq_seq[c_lo:max(c_lo + 1, c_hi)]
                    uq_tail_scores.append(float(slice_u.mean().item()))
                    uq_max_scores.append(float(slice_u.max().item()))
        finally:
            for h in hooks:
                h.remove()

        b_cat = np.concatenate(b_vals_all) if b_vals_all else np.asarray([0.0], dtype=np.float32)
        summary = {
            "domain": label,
            "count": len(sub),
            "b_mean": round(float(b_cat.mean()), 4),
            "b_p90": round(float(np.percentile(b_cat, 90)), 4),
            "b_max": round(float(b_cat.max()), 4),
            "b_gt_1_0_frac": round(float((b_cat > 1.0).mean()), 4),
            "b_gt_1_5_frac": round(float((b_cat > 1.5).mean()), 4),
            "u_q_query_mean": round(float(np.mean(uq_tail_scores)) if uq_tail_scores else 0.0, 4),
            "u_q_query_p90": round(float(np.percentile(uq_tail_scores, 90)) if uq_tail_scores else 0.0, 4),
            "u_q_query_max_mean": round(float(np.mean(uq_max_scores)) if uq_max_scores else 0.0, 4),
        }
        return summary, uq_max_scores

    # Prose pseudo-examples from val_mm
    rng_p = np.random.default_rng(5150)
    prose_ex: List[EvalExample] = []
    for _ in range(min(n_samples, 16)):
        xb_p, _ = sample_memmap_batch(val_mm, 1, 256, rng_p, "cpu")
        ids = xb_p[0].tolist()
        prose_ex.append(
            EvalExample(prompt_ids=ids[:-4], target_ids=ids[-4:], total_len=len(ids), meta={"domain": "prose"})
        )

    s5_tel, _ = _measure_b_and_u_on_examples(s5_examples, "S5_k2")
    ov_tel, ov_uq_max = _measure_b_and_u_on_examples(ov_examples, "OV_ood_long")
    trap_tel, trap_uq_max = _measure_b_and_u_on_examples(trap_examples, "Trap_ood_long")
    prose_tel, prose_uq_max = _measure_b_and_u_on_examples(prose_ex, "Prose_val")

    trap_vs_ov_auroc = _binary_auroc(trap_uq_max, ov_uq_max)
    trap_vs_prose_auroc = _binary_auroc(trap_uq_max, prose_uq_max)

    # Stream L=2048 and inspect ||M_t||_F and P_t spectrum at t = 512, 1024, 1536, 2048
    xb_2k, _ = sample_memmap_batch(val_mm, 1, 2048, np.random.default_rng(8888), device)
    engine = CalciteV5StreamEngine(model)
    st = engine.init_state(batch_size=1, device=xb_2k.device, dtype=model.tok_emb.weight.dtype)
    m_norms: Dict[str, Dict[str, float]] = {}
    for seg in (512, 1024, 1536, 2048):
        prev = seg - 512
        _, st = engine.prefill(xb_2k[:, prev:seg], state=st)
        per_layer_m = [
            float(st.uhw_states[i].M_mat.float().norm().item()) for i in range(n_mem)
        ]
        per_layer_min_eig = [
            float(torch.linalg.eigvalsh(st.uhw_states[i].P_mat.float()).min().item())
            for i in range(n_mem)
        ]
        m_norms[f"L_{seg}"] = {
            "M_fro_mean": round(float(np.mean(per_layer_m)), 3),
            "M_fro_max": round(float(np.max(per_layer_m)), 3),
            "P_min_eig": round(float(np.min(per_layer_min_eig)), 6),
        }

    return {
        "b_and_u_by_domain": {
            "S5_k2": s5_tel,
            "OV_ood_long": ov_tel,
            "Trap_ood_long": trap_tel,
            "Prose_val": prose_tel,
        },
        "u_q_trap_vs_ov_auroc": round(trap_vs_ov_auroc, 4),
        "u_q_trap_vs_prose_auroc": round(trap_vs_prose_auroc, 4),
        "M_norm_stability_L512_to_L2048": m_norms,
    }


# ---------------------------------------------------------------------------
# 3. Probe 1A: Pure-LM 1-Phase 5M Battle (vs Stage 0)
# ---------------------------------------------------------------------------


def run_probe_1a_pure_lm(
    *,
    train_mm: np.ndarray,
    val_mm: np.ndarray,
    eval_wins: Dict[str, List[List[int]]],
    router_state: Dict[str, torch.Tensor],
    device: str,
    total_steps: int,
    seed: int,
    no_compile: bool,
    smoke: bool,
) -> Dict[str, Any]:
    print("\n==================== [PROBE 1A: Calcite v5 5M 1-Phase Pure LM] ====================", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    seq_len = 128 if smoke else 512
    warmup_steps = 2 if smoke else 40
    decay_steps = 4 if smoke else 250
    batch_size = 8 if smoke else 64
    micro_bs = 4 if smoke else 32
    para_lengths = (256, 512) if smoke else (512, 1500, 4096, 8192)
    para_samples = 4 if smoke else 16
    para_val_len = 4 if smoke else 8

    cfg: CalciteV5Config = build_calcite_v5_tier_config("S1_5M", smoke=smoke)
    set_all_seeds(seed)
    model = CalciteV5LM(cfg).to(device)
    model.byte_chunker.load_frozen_router(router_state)
    router_snap = _snapshot_v5_router_params(model)

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    cache_kb = compute_v5_state_cache_kb(cfg, 32768)

    utf8_chk = _check_v5_utf8_zero_mid_cuts(model, device)
    assert utf8_chk["zero_mid_utf8_cuts"], f"[Probe 1A] Mid-UTF8 cuts: {utf8_chk}"

    rng_probe = np.random.default_rng(seed + 999)
    xb_p, yb_p = sample_memmap_batch(train_mm, min(8, batch_size), seq_len, rng_probe, device)
    yb_p = torch.where(yb_p == 0, torch.full_like(yb_p, -100), yb_p)
    gate2 = _run_v5_gate2_probe(model, xb_p, yb_p, device, use_amp)
    gate2["utf8_tracer"] = utf8_chk

    comp_info = _compile_v5_swa_with_parity_guard(
        model,
        xb_p,
        yb_p,
        device,
        use_amp,
        enable_compile=(not no_compile) and (not smoke),
    )
    compiled_ok = bool(comp_info.get("compiled", False))
    print(
        f"  [Gate-2 v5 5M] params={n_params:,} (trainable={n_trainable:,}) | "
        f"O(1)_BF16={cache_kb:.2f}KB | init_loss={gate2['init_loss']} | "
        f"live_grads={gate2['live_finite_grad_tensors']}/{gate2['trainable_params_tensors']} | "
        f"compile={comp_info}",
        flush=True,
    )

    # STRICT One-Run Law: 1 optimizer, ZERO LR multipliers (`woodbury_lr_mult=1.0`), pure CE loss
    base_lr = 1.8e-3
    min_lr = 1.2e-4
    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=6.0,
        weight_decay=0.04,
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="quintic5",
    )
    sched = WSDLRSchedule(
        base_lr=base_lr,
        min_lr=min_lr,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    rng_data = np.random.default_rng(seed + 1000)
    batch_digests: List[str] = []

    def _sample_next():
        xb_c, yb_c = sample_memmap_batch(train_mm, batch_size, seq_len, rng_data, "cpu")
        yb_c = torch.where(yb_c == 0, torch.full_like(yb_c, -100), yb_c)
        batch_digests.append(_batch_digest(xb_c))
        return xb_c, yb_c

    cur_mbs = min(batch_size, micro_bs)
    warmup_measure_steps = 4 if compiled_ok else 2
    chunk_span = 2 if smoke else 25
    t_train0 = time.perf_counter()
    t_steady0: Optional[float] = None
    steady_steps = 0
    chunk_ms: List[float] = []
    chunk_t0: Optional[float] = None
    chunk_cnt = 0
    gpu_step1_digest = ""
    gpu_last_digest = ""
    ce_history: Dict[int, float] = {}
    grad_norms: Dict[int, float] = {}

    with BatchPrefetcher(
        _sample_next, device=device, total_steps=total_steps, prefetch_depth=4, enabled=(total_steps >= 4)
    ) as pf:
        for step in range(1, total_steps + 1):
            if step == warmup_measure_steps + 1:
                sync_if_cuda(device)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                t_steady0 = time.perf_counter()
                chunk_t0 = t_steady0
                chunk_cnt = 0

            model.train()
            sched.apply(opt, step)
            xb_f, yb_f = pf.next_batch()
            if step == 1:
                gpu_step1_digest = _batch_digest(xb_f)
            if step == total_steps:
                gpu_last_digest = _batch_digest(xb_f)

            while True:
                opt.zero_grad(set_to_none=True)
                n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
                ce_acc_t: Optional[torch.Tensor] = None
                try:
                    for st in range(0, batch_size, cur_mbs):
                        xb = xb_f[st : st + cur_mbs]
                        yb = yb_f[st : st + cur_mbs]
                        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                            lg = model(xb)
                            ce = F.cross_entropy(
                                lg.float().reshape(-1, lg.size(-1)),
                                yb.reshape(-1),
                                ignore_index=-100,
                            )
                            loss = ce / float(n_acc)
                        loss.backward()
                        ce_d = ce.detach()
                        ce_acc_t = ce_d if ce_acc_t is None else (ce_acc_t + ce_d)
                    break
                except torch.cuda.OutOfMemoryError:
                    if cur_mbs <= 2:
                        raise
                    cur_mbs = max(2, cur_mbs // 2)
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    print(f"  [OOM adapt] Probe 1A step={step}: mbs -> {cur_mbs}", flush=True)

            gn_t = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
            opt.step()

            if t_steady0 is not None:
                steady_steps += 1
                chunk_cnt += 1
                if chunk_cnt >= chunk_span and chunk_t0 is not None:
                    sync_if_cuda(device)
                    now_c = time.perf_counter()
                    chunk_ms.append(1000.0 * (now_c - chunk_t0) / float(chunk_cnt))
                    chunk_t0 = now_c
                    chunk_cnt = 0

            if step in (1, total_steps) or (step % max(1, total_steps // 4) == 0):
                n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
                ce_v = float(ce_acc_t.item()) / float(n_acc) if ce_acc_t is not None else 0.0
                gn_v = float(gn_t.item())
                ce_history[step] = round(ce_v, 4)
                grad_norms[step] = round(gn_v, 3)
                print(
                    f"  [Probe 1A Calcite_v5_5M ] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | gn={gn_v:6.3f} | elapsed={time.perf_counter()-t_train0:5.1f}s",
                    flush=True,
                )

    sync_if_cuda(device)
    total_train_s = time.perf_counter() - t_train0
    raw_steady_ms = (
        1000.0 * (time.perf_counter() - t_steady0) / float(steady_steps)
        if (t_steady0 is not None and steady_steps > 0)
        else (1000.0 * total_train_s / float(max(1, total_steps)))
    )
    steady_ms = float(np.median(chunk_ms)) if chunk_ms else raw_steady_ms
    steady_bps = (batch_size * seq_len) / max(1e-9, steady_ms / 1000.0)
    peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else 0.0
    peak_res_mb = round(torch.cuda.max_memory_reserved() / (1024**2), 1) if device == "cuda" else 0.0

    assert gpu_step1_digest == batch_digests[0], "Probe 1A step-1 batch digest mismatch!"
    assert gpu_last_digest == batch_digests[-1], "Probe 1A final batch digest mismatch!"
    router_mut_diff = _assert_v5_router_unchanged(model, router_snap, "Probe_1A")

    # Cross-check bit-identical digests against Stage 0 baseline if full 800-step run
    stage0_path = ROOT_DIR / "benchmarks" / "phase_q_v5" / "stage0_reality_check.json"
    bit_identical_stage0: Optional[bool] = None
    if (not smoke) and total_steps == 800 and stage0_path.is_file():
        st0 = json.loads(stage0_path.read_text(encoding="utf-8"))
        v4_tr = st0.get("part_c_5m_1phase_pure_lm_battle", {}).get("Calcite_v4_P4_dca_5M_1phase", {}).get("train", {})
        if v4_tr.get("step1_digest") and v4_tr.get("last_digest"):
            assert batch_digests[0] == v4_tr["step1_digest"], (
                f"Step-1 digest mismatch vs Stage 0: {batch_digests[0]} vs {v4_tr['step1_digest']}"
            )
            assert batch_digests[-1] == v4_tr["last_digest"], (
                f"Final digest mismatch vs Stage 0: {batch_digests[-1]} vs {v4_tr['last_digest']}"
            )
            bit_identical_stage0 = True
            print("  [Batch Audit] Bit-identical step-1 & final digests verified vs Stage 0!", flush=True)

    sd_cpu = _unwrap_v5_state_dict(model)
    del model, opt
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    eval_model = CalciteV5LM(cfg).to(device)
    eval_model.load_state_dict(sd_cpu, strict=True)
    eval_model.byte_chunker.lock_router(True)
    eval_model.eval()

    n_val_b = 4 if smoke else 32
    val_bpb = eval_val_memmap_bpb(
        eval_model, val_mm, seq_len, n_batches=n_val_b, batch_size=4 if smoke else 16, device=device
    )

    rng_cal = np.random.default_rng(77777)
    bpb_samples: List[float] = []
    with torch.inference_mode():
        for _ in range(n_val_b):
            xb_v, yb_v = sample_memmap_batch(val_mm, 4 if smoke else 16, seq_len, rng_cal, device)
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                lg_v = eval_model(xb_v)
            ce_v = float(
                F.cross_entropy(lg_v.float().reshape(-1, lg_v.size(-1)), yb_v.reshape(-1), ignore_index=0).item()
            )
            bpb_samples.append(ce_v / math.log(2.0))
    arr_b = np.asarray(bpb_samples, dtype=np.float64)
    sem = float(arr_b.std(ddof=1) / math.sqrt(len(arr_b))) if len(arr_b) > 1 else 0.0

    extrap = eval_length_extrapolation_bpb(
        eval_model,
        val_mm,
        device=device,
        l_in=seq_len,
        l_ood=512 if smoke else 2048,
        n_batches=2 if smoke else 12,
        batch_size_ood=2 if smoke else 4,
        reuse_l_in_bpb=val_bpb,
    )
    ow6 = eval_openweb_6domains_any_byte_lm(eval_model, eval_wins, device=device, batch_size=8 if smoke else 16)
    long_stress = eval_long_context_stress(
        eval_model, val_mm, device=device, lengths=(256, 512) if smoke else (2048, 8192)
    )
    paraphrase = eval_paraphrase_suite(
        eval_model,
        val_mm,
        device=device,
        lengths=para_lengths,
        n_samples=para_samples,
        val_len=para_val_len,
    )
    stream_chk = _verify_v5_streaming_and_o1(eval_model, device)

    del eval_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    l2k_key = "bpb_L512" if smoke else "bpb_L2048"
    l8k_bpb = (long_stress.get("L_8192") or {}).get("bpb")
    val_gate_ok = float(val_bpb) <= 1.8831  # v4 1.8774 + 0.0057 (or better <= 1.8774 + 2*sigma)
    speed_gate_ok = float(steady_ms) <= 250.0
    print(
        f"  [Probe 1A DONE] {steady_ms:.2f}ms/st ({steady_bps:,.0f} B/s) | VRAM={peak_alloc_mb:.0f}MB | "
        f"Val={val_bpb:.4f} (gate<=1.8831: {val_gate_ok}) | OW6={ow6['mean_openweb_bpb']:.4f} | "
        f"L2K={extrap.get(l2k_key)} | L8K={l8k_bpb} | fp64_err={stream_chk['fp64_bs2_max_abs_diff']:.2e} "
        f"fp32_bs1={stream_chk['bs1_max_abs_diff']:.2e}/bs2={stream_chk['bs2_max_abs_diff']:.2e}",
        flush=True,
    )

    return {
        "arm": "Calcite_v5_UHW_5M_1phase_LM",
        "params_total": n_params,
        "params_trainable": n_trainable,
        "config": asdict(cfg),
        "cache_kb_O1_bf16": round(cache_kb, 2),
        "router_max_abs_diff": router_mut_diff,
        "bit_identical_to_stage0": bit_identical_stage0,
        "gate2_init": gate2,
        "compile_guard": comp_info,
        "streaming_audit": stream_chk,
        "train": {
            "steps": int(total_steps),
            "batch_size": batch_size,
            "seq_len": seq_len,
            "total_train_s": round(total_train_s, 2),
            "steady_ms_per_step": round(steady_ms, 2),
            "steady_bytes_per_sec": round(steady_bps, 1),
            "peak_alloc_mb": peak_alloc_mb,
            "peak_reserved_mb": peak_res_mb,
            "compiled": compiled_ok,
            "ce_history": ce_history,
            "grad_norms": grad_norms,
            "step1_digest": batch_digests[0],
            "last_digest": batch_digests[-1],
        },
        "eval": {
            "val_bpb": val_bpb,
            "two_sigma_bpb": round(2.0 * sem, 5),
            "phase_m_ref_two_sigma_bpb": TWO_SIGMA_REF_BPB,
            "extrap": extrap,
            "openweb_6": ow6,
            "long_context": long_stress,
            "paraphrase": paraphrase,
        },
        "gates": {
            "val_bpb_le_1_8831": val_gate_ok,
            "steady_ms_le_250": speed_gate_ok,
            "zero_mid_utf8": utf8_chk["zero_mid_utf8_cuts"],
            "all_grads_live_finite": gate2["all_grads_live"],
            "stream_parity_o1": True,
        },
    }


# ---------------------------------------------------------------------------
# 4. Probe 1B: 1-Phase Joint Cognitive Probe (NO S1A/S1B, NO Crystal)
# ---------------------------------------------------------------------------


def _sample_stage1_cog_batch(
    batcher: StratifiedSystem1Batcher,
    train_mm: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng_mix: random.Random,
    rng_perm: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Stationary 1-phase cognitive mixture (ZERO curriculum phases):
      45% S_5 + 22% Overwrite + 18% Trap + 15% train_mm prose.
    """
    pad_id = int(batcher.tok.PAD_ID)
    xb_np = np.full((batch_size, seq_len), pad_id, dtype=np.int64)
    yb_np = np.full((batch_size, seq_len), -100, dtype=np.int64)

    n_s5 = max(1, int(round(batch_size * 0.45)))
    n_ov = max(1, int(round(batch_size * 0.22)))
    n_tr = max(1, int(round(batch_size * 0.18)))
    n_prose = max(1, batch_size - n_s5 - n_ov - n_tr)
    while n_s5 + n_ov + n_tr + n_prose > batch_size:
        if n_s5 > 1:
            n_s5 -= 1
        elif n_tr > 1:
            n_tr -= 1
        elif n_ov > 1:
            n_ov -= 1
        else:
            n_prose = max(0, n_prose - 1)

    kinds = ["s5"] * n_s5 + ["ov"] * n_ov + ["trap"] * n_tr
    rng_mix.shuffle(kinds)
    for ri, kn in enumerate(kinds):
        f_arr, p_len = batcher._sample_cog_row_np(kn, local_frac=1.0, stage1=False)
        if len(f_arr) > seq_len + 1:
            f_arr = f_arr[: seq_len + 1]
        ls = len(f_arr)
        eff_p = min(p_len, ls - 1)
        xb_np[ri, : ls - 1] = f_arr[:-1]
        tgt = f_arr[eff_p:]
        yb_np[ri, eff_p - 1 : ls - 1] = np.where(tgt == pad_id, -100, tgt)

    if n_prose > 0:
        xw, yw = sample_memmap_batch(train_mm, n_prose, seq_len, batcher.rng_np, "cpu")
        xw_np = xw.numpy()
        yw_np = np.where(yw.numpy() == pad_id, -100, yw.numpy())
        start_r = len(kinds)
        xb_np[start_r : start_r + n_prose] = xw_np
        yb_np[start_r : start_r + n_prose] = yw_np

    perm = rng_perm.permutation(batch_size)
    return torch.from_numpy(xb_np[perm]), torch.from_numpy(yb_np[perm])


def run_probe_1b_cognitive(
    *,
    train_mm: np.ndarray,
    val_mm: np.ndarray,
    eval_wins: Dict[str, List[List[int]]],
    s5_suites: Dict[str, list],
    ov_suites: Dict[str, list],
    trap_suites: Dict[str, list],
    tr_docs: List[str],
    tr_sents: List[str],
    train_wins: Dict[str, List[List[int]]],
    tok: ByteBPETokenizer,
    router_state: Dict[str, torch.Tensor],
    device: str,
    total_steps: int,
    seed: int,
    no_compile: bool,
    smoke: bool,
) -> Dict[str, Any]:
    print("\n==================== [PROBE 1B: Calcite v5 5M 1-Phase Joint Cognitive] ====================", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    # Keep seq_len=512 even in smoke so S_5 (k=4) & OV_L (ood_long) stories never truncate
    seq_len = 512
    warmup_steps = 2 if smoke else 60
    decay_steps = 4 if smoke else 400
    batch_size = 8 if smoke else 64
    micro_bs = 4 if smoke else 32

    cfg: CalciteV5Config = build_calcite_v5_tier_config("S1_5M", smoke=smoke)
    set_all_seeds(seed)
    model = CalciteV5LM(cfg).to(device)
    model.byte_chunker.load_frozen_router(router_state)
    router_snap = _snapshot_v5_router_params(model)

    batcher = StratifiedSystem1Batcher(
        train_mm=train_mm,
        tr_docs=tr_docs,
        tr_sents=tr_sents,
        tok=tok,
        seq_len=seq_len,
        train_wins=train_wins,
        seed=seed + 313,
    )
    rng_mix = random.Random(seed + 419)
    rng_perm = np.random.default_rng(seed + 521)

    xb_p, yb_p = _sample_stage1_cog_batch(batcher, train_mm, min(8, batch_size), seq_len, rng_mix, rng_perm)
    gate2 = _run_v5_gate2_probe(model, xb_p.to(device), yb_p.to(device), device, use_amp)
    comp_info = _compile_v5_swa_with_parity_guard(
        model,
        xb_p.to(device),
        yb_p.to(device),
        device,
        use_amp,
        enable_compile=(not no_compile) and (not smoke),
    )
    compiled_ok = bool(comp_info.get("compiled", False))
    print(f"  [Gate-2 Cog] init_loss={gate2['init_loss']} | compile={comp_info}", flush=True)

    # One-Run Law: 1 optimizer, ZERO LR multipliers, pure CE only
    base_lr = 1.8e-3
    min_lr = 1.2e-4
    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=6.0,
        weight_decay=0.04,
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="quintic5",
    )
    sched = WSDLRSchedule(
        base_lr=base_lr,
        min_lr=min_lr,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    cur_mbs = min(batch_size, micro_bs)
    warmup_measure_steps = 4 if compiled_ok else 2
    chunk_span = 2 if smoke else 25
    t_train0 = time.perf_counter()
    t_steady0: Optional[float] = None
    steady_steps = 0
    chunk_ms: List[float] = []
    chunk_t0: Optional[float] = None
    chunk_cnt = 0
    ce_history: Dict[int, float] = {}
    grad_norms: Dict[int, float] = {}
    mid_probes: Dict[int, Dict[str, float]] = {}

    def _sample_cog():
        return _sample_stage1_cog_batch(batcher, train_mm, batch_size, seq_len, rng_mix, rng_perm)

    with BatchPrefetcher(
        _sample_cog, device=device, total_steps=total_steps, prefetch_depth=4, enabled=(total_steps >= 4)
    ) as pf:
        for step in range(1, total_steps + 1):
            if step == warmup_measure_steps + 1:
                sync_if_cuda(device)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                t_steady0 = time.perf_counter()
                chunk_t0 = t_steady0
                chunk_cnt = 0

            model.train()
            sched.apply(opt, step)
            xb_f, yb_f = pf.next_batch()

            while True:
                opt.zero_grad(set_to_none=True)
                n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
                ce_acc_t: Optional[torch.Tensor] = None
                try:
                    for st in range(0, batch_size, cur_mbs):
                        xb = xb_f[st : st + cur_mbs]
                        yb = yb_f[st : st + cur_mbs]
                        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                            lg = model(xb)
                            tok_ce = F.cross_entropy(
                                lg.float().reshape(-1, lg.size(-1)),
                                yb.reshape(-1),
                                ignore_index=-100,
                                reduction="none",
                            ).view(xb.size(0), xb.size(1))
                            valid_f = (yb != -100).float()
                            row_ce = (tok_ce * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
                            ce = row_ce.mean()
                            loss = ce / float(n_acc)
                        loss.backward()
                        ce_d = ce.detach()
                        ce_acc_t = ce_d if ce_acc_t is None else (ce_acc_t + ce_d)
                    break
                except torch.cuda.OutOfMemoryError:
                    if cur_mbs <= 2:
                        raise
                    cur_mbs = max(2, cur_mbs // 2)
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    print(f"  [OOM adapt] Probe 1B step={step}: mbs -> {cur_mbs}", flush=True)

            gn_t = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
            opt.step()

            if t_steady0 is not None:
                steady_steps += 1
                chunk_cnt += 1
                if chunk_cnt >= chunk_span and chunk_t0 is not None:
                    sync_if_cuda(device)
                    now_c = time.perf_counter()
                    chunk_ms.append(1000.0 * (now_c - chunk_t0) / float(chunk_cnt))
                    chunk_t0 = now_c
                    chunk_cnt = 0

            log_every = max(1, total_steps // 4)
            if step in (1, total_steps) or (step % log_every == 0):
                n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
                ce_v = float(ce_acc_t.item()) / float(n_acc) if ce_acc_t is not None else 0.0
                gn_v = float(gn_t.item())
                ce_history[step] = round(ce_v, 4)
                grad_norms[step] = round(gn_v, 3)

                b_means = [
                    float(u._last_b_mean_t.item())
                    for u in model.uhw_layers
                    if u._last_b_mean_t is not None
                ]
                b_gt1 = [
                    float(u._last_b_gt1_frac_t.item())
                    for u in model.uhw_layers
                    if u._last_b_gt1_frac_t is not None
                ]
                msg = (
                    f"  [Probe 1B Cog ] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | gn={gn_v:6.3f} | b_mean={np.mean(b_means):.3f} | "
                    f"b>1={100*np.mean(b_gt1):.1f}%"
                )
                if (not smoke) and (step == total_steps // 2):
                    n_q = 48
                    eval_snap = CalciteV5LM(cfg).to(device)
                    eval_snap.load_state_dict(_unwrap_v5_state_dict(model), strict=True)
                    eval_snap.byte_chunker.lock_router(True)
                    eval_snap.eval()
                    k2_q = float(_eval_subset_suite(eval_snap, s5_suites["k2"], tok.PAD_ID, n_q, 16, device)["exact_pct"])
                    ov_q = float(_eval_subset_suite(eval_snap, ov_suites["ood_long"], tok.PAD_ID, n_q, 16, device)["exact_pct"])
                    tr_q = float(_eval_subset_suite(eval_snap, trap_suites["ood_long"], tok.PAD_ID, n_q, 16, device)["exact_pct"])
                    del eval_snap
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    mid_probes[step] = {"s5_k2": round(k2_q, 2), "ov_long": round(ov_q, 2), "trap_long": round(tr_q, 2)}
                    msg += f" || k2={k2_q:.1f}% OV_L={ov_q:.1f}% Trap_L={tr_q:.1f}%"
                print(msg, flush=True)

    sync_if_cuda(device)
    total_train_s = time.perf_counter() - t_train0
    raw_steady_ms = (
        1000.0 * (time.perf_counter() - t_steady0) / float(steady_steps)
        if (t_steady0 is not None and steady_steps > 0)
        else (1000.0 * total_train_s / float(max(1, total_steps)))
    )
    steady_ms = float(np.median(chunk_ms)) if chunk_ms else raw_steady_ms
    peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else 0.0
    router_mut_diff = _assert_v5_router_unchanged(model, router_snap, "Probe_1B")

    sd_cpu = _unwrap_v5_state_dict(model)
    del model, opt
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    eval_model = CalciteV5LM(cfg).to(device)
    eval_model.load_state_dict(sd_cpu, strict=True)
    eval_model.byte_chunker.lock_router(True)
    eval_model.eval()

    cog_full = eval_cognitive_v2(
        eval_model, tok, s5_suites, ov_suites, trap_suites, device=device, batch_size=8 if smoke else 32
    )
    # Extract individual S_5 k=2,4,8,16 explicitly as well
    s5_by_k = {
        k: round(float(cog_full["s5"][k]["exact_pct"]), 2)
        for k in sorted(cog_full.get("s5", {}).keys())
    }
    ov_l = float(cog_full["overwrite"]["ood_long"]["exact_pct"])
    trap_l = float(cog_full["trap"]["ood_long"]["exact_pct"])
    s5_k2 = float(cog_full["s5"]["k2"]["exact_pct"])
    sel_f1_l = float(cog_full["selective_f1_ood_long"])

    val_bpb = eval_val_memmap_bpb(
        eval_model, val_mm, 256 if smoke else 512, n_batches=4 if smoke else 24, batch_size=4 if smoke else 16, device=device
    )
    ow6 = eval_openweb_6domains_any_byte_lm(eval_model, eval_wins, device=device, batch_size=8 if smoke else 16)
    causal_tel = _collect_cog_causal_telemetry(
        eval_model,
        val_mm,
        s5_suites["k2"],
        ov_suites["ood_long"],
        trap_suites["ood_long"],
        device=device,
        use_amp=use_amp,
        n_samples=6 if smoke else 24,
    )

    del eval_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    ov_ok = ov_l >= 80.0
    trap_ok = trap_l >= 80.0
    s5_k2_ok = s5_k2 >= 70.0
    print(
        f"  [Probe 1B DONE] OV_L={ov_l:.1f}% (>=80: {ov_ok}) | Trap_L={trap_l:.1f}% (>=80: {trap_ok}) | "
        f"S5={s5_by_k} (k2>=70: {s5_k2_ok}) | SelF1_L={sel_f1_l:.1f}% | "
        f"Trap_vs_OV_AUROC={causal_tel['u_q_trap_vs_ov_auroc']:.3f} | "
        f"Val={val_bpb:.4f} | OW6={ow6['mean_openweb_bpb']:.4f}",
        flush=True,
    )

    return {
        "arm": "Calcite_v5_UHW_5M_1phase_Cog",
        "params_total": int(sum(v.numel() for v in sd_cpu.values())),
        "router_max_abs_diff": router_mut_diff,
        "gate2_init": gate2,
        "compile_guard": comp_info,
        "train": {
            "steps": int(total_steps),
            "batch_size": batch_size,
            "seq_len": seq_len,
            "mixture": "45% S_5 + 22% OV + 18% Trap + 15% train_mm prose (stationary 1-phase)",
            "total_train_s": round(total_train_s, 2),
            "steady_ms_per_step": round(steady_ms, 2),
            "peak_alloc_mb": peak_alloc_mb,
            "compiled": compiled_ok,
            "ce_history": ce_history,
            "grad_norms": grad_norms,
            "mid_probes": mid_probes,
        },
        "eval": {
            "cognitive": cog_full,
            "s5_by_k_exact_pct": s5_by_k,
            "val_bpb": val_bpb,
            "openweb_6": ow6,
            "causal_telemetry": causal_tel,
        },
        "gates": {
            "ov_l_ge_80": ov_ok,
            "trap_l_ge_80": trap_ok,
            "s5_k2_ge_70": s5_k2_ok,
            "all_cog_gates_pass": bool(ov_ok and trap_ok and s5_k2_ok),
        },
    }


# ---------------------------------------------------------------------------
# 4B. Probe 1A Reference Arm: Calcite v4 (`no BIC`) on Exact Same Pure-LM Stream
# ---------------------------------------------------------------------------


def run_probe_1a_v4_nobic_ref(
    *,
    train_mm: np.ndarray,
    val_mm: np.ndarray,
    eval_wins: Dict[str, List[List[int]]],
    router_state: Dict[str, torch.Tensor],
    device: str,
    total_steps: int,
    seed: int,
    no_compile: bool,
    smoke: bool,
) -> Dict[str, Any]:
    """Apples-to-apples BIC-free `Calcite v4` 1-phase pure-LM reference on the exact Stage 0 stream."""
    print("\n==================== [PROBE 1A REF: Calcite v4 (no BIC) 5M 1-Phase Pure LM] ====================", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    seq_len = 128 if smoke else 512
    warmup_steps = 2 if smoke else 40
    decay_steps = 4 if smoke else 250
    batch_size = 8 if smoke else 64
    micro_bs = 4 if smoke else 32

    cfg_v4 = build_phase_p_5m_config(use_dca=True, dw_bottleneck_ratio=0.5, smoke=smoke)
    cfg_v4.use_byte_induct_cache = False
    set_all_seeds(seed)
    model = CalciteV2LM(cfg_v4).to(device)
    load_frozen_router_into(model, router_state)
    router_snap = _snapshot_router_params(model)
    model.set_dca_active(True)
    assert model.byte_chunker.byte_induct_cache is None, "Expected BIC disabled in v4_noBIC ref"

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    cache_kb = compute_v2_state_cache_kb(cfg_v4, 32768)

    utf8_chk = _check_utf8_zero_mid_cuts(model, device)
    assert utf8_chk["zero_mid_utf8_cuts"], f"[v4_noBIC] Mid-UTF8 cuts: {utf8_chk}"

    rng_probe = np.random.default_rng(seed + 999)
    xb_p, yb_p = sample_memmap_batch(train_mm, min(8, batch_size), seq_len, rng_probe, device)
    yb_p = torch.where(yb_p == 0, torch.full_like(yb_p, -100), yb_p)
    gate2 = run_generic_gate2_probe(model, xb_p, yb_p, device, use_amp)
    gate2["utf8_tracer"] = utf8_chk
    assert gate2["all_grads_finite"], f"[v4_noBIC] Non-finite grads: {gate2}"

    compiled_ok = False
    if (not no_compile) and (not smoke) and device == "cuda":
        compiled_ok = bool(compile_calcite_v2(model, mode="default", dynamic=False))

    base_lr = 1.8e-3
    min_lr = 1.2e-4
    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=6.0,
        weight_decay=0.04,
        device=device,
        woodbury_lr_mult=0.45,
        protect_crystal=False,
        ns_schedule="quintic5",
    )
    sched = WSDLRSchedule(
        base_lr=base_lr,
        min_lr=min_lr,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    rng_data = np.random.default_rng(seed + 1000)
    batch_digests: List[str] = []

    def _sample_next():
        xb_c, yb_c = sample_memmap_batch(train_mm, batch_size, seq_len, rng_data, "cpu")
        yb_c = torch.where(yb_c == 0, torch.full_like(yb_c, -100), yb_c)
        batch_digests.append(_batch_digest(xb_c))
        return xb_c, yb_c

    cur_mbs = min(batch_size, micro_bs)
    warmup_measure_steps = 4 if compiled_ok else 2
    chunk_span = 2 if smoke else 25
    t_train0 = time.perf_counter()
    t_steady0: Optional[float] = None
    steady_steps = 0
    chunk_ms: List[float] = []
    chunk_t0: Optional[float] = None
    chunk_cnt = 0
    gpu_step1_digest = ""
    gpu_last_digest = ""
    ce_history: Dict[int, float] = {}

    with BatchPrefetcher(
        _sample_next, device=device, total_steps=total_steps, prefetch_depth=4, enabled=(total_steps >= 4)
    ) as pf:
        for step in range(1, total_steps + 1):
            if step == warmup_measure_steps + 1:
                sync_if_cuda(device)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                t_steady0 = time.perf_counter()
                chunk_t0 = t_steady0
                chunk_cnt = 0

            model.train()
            model.set_crystal_schedule(step, total_steps)
            sched.apply(opt, step)
            xb_f, yb_f = pf.next_batch()
            if step == 1:
                gpu_step1_digest = _batch_digest(xb_f)
            if step == total_steps:
                gpu_last_digest = _batch_digest(xb_f)

            while True:
                opt.zero_grad(set_to_none=True)
                n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
                ce_acc_t: Optional[torch.Tensor] = None
                try:
                    for st in range(0, batch_size, cur_mbs):
                        xb = xb_f[st : st + cur_mbs]
                        yb = yb_f[st : st + cur_mbs]
                        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                            lg = model(xb)
                            ce = F.cross_entropy(
                                lg.float().reshape(-1, lg.size(-1)),
                                yb.reshape(-1),
                                ignore_index=-100,
                            )
                            aux = model.get_commitment_loss()
                            loss = (ce + 0.04 * aux) / float(n_acc)
                        loss.backward()
                        ce_d = ce.detach()
                        ce_acc_t = ce_d if ce_acc_t is None else (ce_acc_t + ce_d)
                    break
                except torch.cuda.OutOfMemoryError:
                    if cur_mbs <= 2:
                        raise
                    cur_mbs = max(2, cur_mbs // 2)
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()

            torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
            opt.step()

            if t_steady0 is not None:
                steady_steps += 1
                chunk_cnt += 1
                if chunk_cnt >= chunk_span and chunk_t0 is not None:
                    sync_if_cuda(device)
                    now_c = time.perf_counter()
                    chunk_ms.append(1000.0 * (now_c - chunk_t0) / float(chunk_cnt))
                    chunk_t0 = now_c
                    chunk_cnt = 0

            if step in (1, total_steps) or (step % max(1, total_steps // 4) == 0):
                n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
                ce_v = float(ce_acc_t.item()) / float(n_acc) if ce_acc_t is not None else 0.0
                ce_history[step] = round(ce_v, 4)
                print(
                    f"  [Probe 1A v4_noBIC ] step {step:4d}/{total_steps} | ce={ce_v:.4f} | elapsed={time.perf_counter()-t_train0:5.1f}s",
                    flush=True,
                )

    sync_if_cuda(device)
    total_train_s = time.perf_counter() - t_train0
    raw_steady_ms = (
        1000.0 * (time.perf_counter() - t_steady0) / float(steady_steps)
        if (t_steady0 is not None and steady_steps > 0)
        else (1000.0 * total_train_s / float(max(1, total_steps)))
    )
    steady_ms = float(np.median(chunk_ms)) if chunk_ms else raw_steady_ms
    peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else 0.0

    assert gpu_step1_digest == batch_digests[0]
    assert gpu_last_digest == batch_digests[-1]
    router_mut_diff = _assert_router_unchanged(model, router_snap, "v4_noBIC")

    sd_cpu = unwrap_compiled_state_dict(model)
    del model, opt
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    eval_model = CalciteV2LM(cfg_v4).to(device)
    eval_model.load_state_dict(sd_cpu, strict=True)
    eval_model.byte_chunker.lock_router(True)
    eval_model.set_crystal_schedule(1, 1)
    eval_model.set_snap_alpha(1.0)
    eval_model.set_dca_active(True)
    eval_model.eval()

    n_val_b = 4 if smoke else 32
    val_bpb = eval_val_memmap_bpb(
        eval_model, val_mm, seq_len, n_batches=n_val_b, batch_size=4 if smoke else 16, device=device
    )
    extrap = eval_length_extrapolation_bpb(
        eval_model,
        val_mm,
        device=device,
        l_in=seq_len,
        l_ood=512 if smoke else 2048,
        n_batches=2 if smoke else 12,
        batch_size_ood=2 if smoke else 4,
        reuse_l_in_bpb=val_bpb,
    )
    ow6 = eval_openweb_6domains_any_byte_lm(eval_model, eval_wins, device=device, batch_size=8 if smoke else 16)
    long_stress = eval_long_context_stress(
        eval_model, val_mm, device=device, lengths=(256, 512) if smoke else (2048, 8192)
    )

    del eval_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    l2k_key = "bpb_L512" if smoke else "bpb_L2048"
    print(
        f"  [Probe 1A v4_noBIC DONE] {steady_ms:.2f}ms/st | Val={val_bpb:.4f} | "
        f"OW6={ow6['mean_openweb_bpb']:.4f} | L2K={extrap.get(l2k_key)} | "
        f"L8K={(long_stress.get('L_8192') or {}).get('bpb')}",
        flush=True,
    )
    return {
        "arm": "Calcite_v4_noBIC_5M_1phase",
        "params_total": n_params,
        "params_trainable": n_trainable,
        "cache_kb_O1_bf16": round(cache_kb, 2),
        "router_max_abs_diff": router_mut_diff,
        "train": {
            "steps": int(total_steps),
            "steady_ms_per_step": round(steady_ms, 2),
            "peak_alloc_mb": peak_alloc_mb,
            "compiled": compiled_ok,
            "ce_history": ce_history,
            "step1_digest": batch_digests[0],
            "last_digest": batch_digests[-1],
        },
        "eval": {
            "val_bpb": val_bpb,
            "extrap": extrap,
            "openweb_6": ow6,
            "long_context": long_stress,
        },
    }


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Q Stage 1: Unified Householder-Woodbury Core Verification")
    ap.add_argument("--mode", choices=("lm", "cog", "all"), default="all")
    ap.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data_cache")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--steps-lm", type=int, default=800)
    ap.add_argument("--steps-cog", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--skip-v4-nobic", action="store_true")
    ap.add_argument("--smoke", "--smoke-local", dest="smoke", action="store_true")
    args = ap.parse_args()

    out_path = (
        args.out
        if args.out is not None
        else (
            ROOT_DIR
            / "benchmarks"
            / "phase_q_v5"
            / ("smoke_stage1_unified_core.json" if args.smoke else "stage1_unified_core.json")
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if has_usable_cuda() else "cpu"

    t0_all = time.perf_counter()
    tok = ByteBPETokenizer(merges=[])
    train_bin, val_bin = ensure_phase_k_corpus(args.data_dir)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)

    router_path = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    assert router_path.is_file(), f"Missing frozen UTF-8 router: {router_path}"
    router_state = torch.load(router_path, map_location="cpu", weights_only=True)

    seq_eval_ow = 128 if args.smoke else 512
    n_eval_cog = 16 if args.smoke else 150
    tr_sents, eval_wins, s5_suites, ov_suites, trap_suites = build_eval_bundles(
        ROOT_DIR, tok, n_eval=n_eval_cog, seq_len=seq_eval_ow
    )

    payload: Dict[str, Any] = {
        "meta": {
            "phase": "Phase_Q_Stage1_Unified_Core",
            "mode": args.mode,
            "seed": int(args.seed),
            "smoke": bool(args.smoke),
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "steps_lm": 12 if args.smoke else int(args.steps_lm),
            "steps_cog": 10 if args.smoke else int(args.steps_cog),
        }
    }

    if args.mode in ("lm", "all"):
        payload["probe_1a_pure_lm"] = run_probe_1a_pure_lm(
            train_mm=train_mm,
            val_mm=val_mm,
            eval_wins=eval_wins,
            router_state=router_state,
            device=device,
            total_steps=12 if args.smoke else int(args.steps_lm),
            seed=int(args.seed),
            no_compile=bool(args.no_compile),
            smoke=bool(args.smoke),
        )
        if not args.skip_v4_nobic:
            payload["probe_1a_v4_nobic_ref"] = run_probe_1a_v4_nobic_ref(
                train_mm=train_mm,
                val_mm=val_mm,
                eval_wins=eval_wins,
                router_state=router_state,
                device=device,
                total_steps=12 if args.smoke else int(args.steps_lm),
                seed=int(args.seed),
                no_compile=bool(args.no_compile),
                smoke=bool(args.smoke),
            )
        elif (not args.smoke) and out_path.is_file():
            prev_payload = json.loads(out_path.read_text(encoding="utf-8"))
            if "probe_1a_v4_nobic_ref" in prev_payload:
                payload["probe_1a_v4_nobic_ref"] = prev_payload["probe_1a_v4_nobic_ref"]

    if args.mode in ("cog", "all"):
        tr_docs, te_docs, tr_sents_gsm, _ = load_gsm8k_corpora(ROOT_DIR)
        train_wins, _, _, _ = build_disjoint_openweb_corpora(
            ROOT_DIR, tok, tr_docs, te_docs, seq_len=512
        )
        # Re-build cognitive eval suites cleanly at seq_len=512 even in smoke mode
        if args.smoke:
            _, _, s5_suites, ov_suites, trap_suites = build_eval_bundles(
                ROOT_DIR, tok, n_eval=16, seq_len=512
            )
        payload["probe_1b_cognitive"] = run_probe_1b_cognitive(
            train_mm=train_mm,
            val_mm=val_mm,
            eval_wins=eval_wins,
            s5_suites=s5_suites,
            ov_suites=ov_suites,
            trap_suites=trap_suites,
            tr_docs=tr_docs,
            tr_sents=tr_sents_gsm if tr_sents_gsm else tr_sents,
            train_wins=train_wins,
            tok=tok,
            router_state=router_state,
            device=device,
            total_steps=10 if args.smoke else int(args.steps_cog),
            seed=int(args.seed),
            no_compile=bool(args.no_compile),
            smoke=bool(args.smoke),
        )

    payload["meta"]["elapsed_s"] = round(time.perf_counter() - t0_all, 1)
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\n[STAGE 1 COMPLETE] elapsed={payload['meta']['elapsed_s']}s | Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
