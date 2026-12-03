"""
Phase T0 (`Calcite v7`) — Pretrain Velocity Iso-Wallclock Tournament
(`scripts/phase_r/run_phase_t0_pretrain_velocity.py`).

Tests 4 orthogonal algorithmic pretraining accelerators on top of `Phase S-Train`
at fixed pure-GPU wall-clock budget (`--budget-sec 180`) on `S2_25M` (`24.08M`,
`R4_PureDP_PtrV6`, `0`-byte diff in `calcite_v7/` and all 6 frozen directories):
  - `B0`: `B0_Baseline_STrain` (`run_store=True` 100%, `B=64, L=512`, `polar4`, WSD decay last 25%)
  - `A1`: `A1_DeferredStore` (`run_store=False` for 0..75%, `run_store=True` on 75..100% decay)
  - `A2`: `A2_BatchRamp` (on `A1`: `B=16 -> 32 -> 64` with fixed `micro_bs=16`, zero recompile)
  - `A3`: `A3_GStack_3to6` (on `A1`: 3-layer `d=448` trunk for 0..45%, exact G-Stack `3 -> 6` DP)
  - `A4`: `A4_Rho1_ExcessLoss` (on `A1`: frozen `S1_5M` reference scorer, top-60% excess-loss bytes
          for 0..75%, unbiased full-byte CE + `run_store=True` on 75..100%; scorer cost inside budget)
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    DATA_CACHE_DIR,
    ByteBPETokenizer,
    build_eval_bundles,
    ensure_phase_k_corpus,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_val_memmap_bpb,
    load_utf8_corpus_array,
    sample_memmap_batch,
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_v7 import (  # noqa: E402
    CalciteV7Config,
    CalciteV7LM,
    build_calcite_v7_r4_config,
)
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_r.compile_v7 import (  # noqa: E402
    compile_v7_modules,
    recommended_sorted_splits,
    sort_batch_by_spacebyte_chunks,
    unwrap_compiled_state_dict,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import (  # noqa: E402
    PHASE_R_OUT_DIR,
    V7_SPARSITY_WEIGHT,
)

MAX_VRAM_MB = 5600.0
DEFAULT_OUT_JSON = PHASE_R_OUT_DIR / "phase_t0_pretrain_velocity_25m.json"
S1_5M_REF_CKPT = PHASE_R_OUT_DIR / "phase_r4_s1_5m_r4_puredp_ptrv6_lm.pt"

ARM_ORDER: tuple[tuple[str, str], ...] = (
    ("B0", "B0_Baseline_STrain"),
    ("A1", "A1_DeferredStore"),
    ("A2", "A2_BatchRamp"),
    ("A3", "A3_GStack_3to6"),
    ("A4", "A4_Rho1_ExcessLoss"),
    ("C1", "C1_GStack_StoreFrom45"),
    ("C2", "C2_GStack_StoreFrom45_LR2x"),
    ("C3", "C3_GStack_StoreAlways"),
)


def _cuda_cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _check_vram_mb(arm_key: str) -> float:
    if not torch.cuda.is_available():
        return 0.0
    mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    assert mb <= MAX_VRAM_MB, f"[{arm_key}] VRAM peak {mb:.1f} MB > WDDM cap {MAX_VRAM_MB:.1f} MB"
    return round(mb, 2)


def _wsd_lr_scale(
    frac: float,
    *,
    warmup_frac: float = 0.05,
    decay_start_frac: float = 0.75,
    min_scale: float = 0.10,
) -> float:
    f = max(0.0, min(1.0, float(frac)))
    if warmup_frac > 0.0 and f < warmup_frac:
        return max(0.05, f / warmup_frac)
    if f <= decay_start_frac:
        return 1.0
    prog = min(1.0, max(0.0, (f - decay_start_frac) / max(1e-6, 1.0 - decay_start_frac)))
    return min_scale + 0.5 * (1.0 - min_scale) * (1.0 + math.cos(math.pi * prog))


def _apply_lr_scale(opt: MuonAdamWHybrid, base_lr: float, scale: float) -> float:
    eff = float(base_lr) * float(scale)
    for pg in opt.param_groups:
        pg["lr"] = eff * float(pg.get("lr_mult", 1.0))
    return eff


def _cfg_from_dict(d: dict[str, Any]) -> CalciteV7Config:
    valid = set(CalciteV7Config.__dataclass_fields__.keys())
    kw: dict[str, Any] = {}
    for k, v in d.items():
        if k not in valid:
            continue
        kw[k] = tuple(v) if isinstance(v, list) else v
    return CalciteV7Config(**kw)


def _load_frozen_s1_5m_scorer(device: str, *, smoke: bool) -> CalciteV7LM:
    if smoke:
        cfg = build_calcite_v7_r4_config("r4_puredp_ptrv6", "S1_5M", store_max_entries=None, n_h=4, smoke=True)
        m = CalciteV7LM(cfg).to(device=device, dtype=torch.bfloat16)
    else:
        assert S1_5M_REF_CKPT.is_file(), f"Missing frozen S1_5M scorer checkpoint: {S1_5M_REF_CKPT}"
        obj = torch.load(S1_5M_REF_CKPT, map_location="cpu", weights_only=False)
        cfg = _cfg_from_dict(obj["cfg"])
        cfg.store_max_entries = None
        m = CalciteV7LM(cfg)
        m.load_state_dict(obj["state_dict"], strict=True)
        m = m.to(device=device, dtype=torch.bfloat16)
    m.train(False)
    for p in m.parameters():
        p.requires_grad_(False)
    compile_v7_modules(m, compile_dp=True, compile_chunker=True, compile_store_head=False)
    return m


def _build_full_and_half_configs(*, smoke: bool) -> tuple[CalciteV7Config, CalciteV7Config]:
    cfg_full = build_calcite_v7_r4_config(
        "r4_puredp_ptrv6", "S2_25M", store_max_entries=None, n_h=4, smoke=smoke
    )
    if smoke:
        # Ensure smoke full model has 6 DP layers (same 3 -> 6 G-Stack topology as real S2_25M)
        cfg_full.mem_after_swa = (0, 1, 2, 3, 4, 5)
    cfg_half = build_calcite_v7_r4_config(
        "r4_puredp_ptrv6", "S2_25M", store_max_entries=None, n_h=4, smoke=smoke
    )
    cfg_half.mem_after_swa = (0, 1, 2)
    return cfg_full, cfg_half


@torch.no_grad()
def grow_v7_gstack_3_to_6(
    model_half: CalciteV7LM,
    model_full: CalciteV7LM,
    *,
    copy_store: bool = False,
) -> None:
    """
    Deterministic function-preserving G-Stack growth from 3-layer to 6-layer `p4b_pure_dp`
    (`Calcite v7-Minimal`) at identical `d_model=448, d_ff=1920, H=7, D=32`.
    When `copy_store=True`, also preserves all `semantic_store.*` parameters & JL buffers
    and splits the 3 `n_surp`-indexed weights (`3 -> 6`) as `[w/2, w/2]`.
    """
    sd_h = unwrap_compiled_state_dict(model_half)
    sd_f = {k: v.detach().cpu().clone() for k, v in model_full.state_dict().items()}

    n_h_dp = len(model_half.dp_layers)
    n_f_dp = len(model_full.dp_layers)
    assert n_h_dp == 3 and n_f_dp == 6, f"Expected 3->6 G-Stack, got {n_h_dp}->{n_f_dp}"

    # 1. Exact 1:1 copy for embeddings, chunker, final norm, and lm_head
    for k, v in sd_h.items():
        if k.startswith(("tok_emb.", "byte_chunker.", "norm_f.", "lm_head.")):
            assert k in sd_f and sd_f[k].shape == v.shape, f"Shape mismatch on `{k}`"
            sd_f[k] = v.clone()

    # 2. Stack DP layers, DP norms, mem_mlps, and mem_mlp_norms: [0,1,2] -> [0,1,2, 0,1,2]
    # Dampen residual outputs (`out_proj`, `w_down`) on upper stacked layers [3..5] by 0.5
    # to avoid activation variance jump while keeping 100% live gradients.
    prefixes = ("dp_layers.", "dp_norms.", "mem_mlps.", "mem_mlp_norms.")
    for k, v in sd_h.items():
        for pref in prefixes:
            if k.startswith(pref):
                rest = k[len(pref) :]
                idx_str, suffix = rest.split(".", 1)
                src_i = int(idx_str)
                dst_lo = f"{pref}{src_i}.{suffix}"
                dst_hi = f"{pref}{src_i + 3}.{suffix}"
                sd_f[dst_lo] = v.clone()
                v_hi = v.clone()
                if suffix in ("out_proj.weight", "w_down.weight"):
                    v_hi.mul_(0.5)
                sd_f[dst_hi] = v_hi
                break

    # 3. Map BlockAttnRes mixers: half has 6 (0..5), full has 12 (0..11)
    # 0..4 -> 0..4, final 5 -> 11, and intermediate 5..10 initialized from 0..5
    for k, v in sd_h.items():
        if k.startswith("attnres_mixers."):
            rest = k[len("attnres_mixers.") :]
            idx_str, suffix = rest.split(".", 1)
            src_i = int(idx_str)
            if src_i <= 4:
                sd_f[f"attnres_mixers.{src_i}.{suffix}"] = v.clone()
            if src_i == 5:
                sd_f[f"attnres_mixers.11.{suffix}"] = v.clone()
            sd_f[f"attnres_mixers.{src_i + 5}.{suffix}"] = v.clone()

    # 4. Optional function-preserving DensePtrV6Store copy (`n_surp: 3 -> 6`)
    if copy_store:
        d_m = int(model_half.cfg.d_model)
        copied_store: set[str] = set()
        for k, v in sd_h.items():
            if not k.startswith("semantic_store."):
                continue
            if k in ("semantic_store.surp_bias_proj.weight", "semantic_store.null_u_proj.weight"):
                sd_f[k] = torch.cat([v * 0.5, v * 0.5], dim=1)
            elif k == "semantic_store.copy_gate_fc1.weight":
                sd_f[k] = torch.cat(
                    [
                        v[:, :d_m],
                        v[:, d_m : d_m + n_h_dp] * 0.5,
                        v[:, d_m : d_m + n_h_dp] * 0.5,
                        v[:, d_m + n_h_dp :],
                    ],
                    dim=1,
                )
            else:
                assert k in sd_f and sd_f[k].shape == v.shape, f"Store shape mismatch on `{k}`"
                sd_f[k] = v.clone()
            copied_store.add(k)
        full_store_keys = {k for k in sd_f if k.startswith("semantic_store.")}
        assert copied_store == full_store_keys, (
            f"Uncopied semantic_store keys: {sorted(full_store_keys - copied_store)}"
        )

    model_full.load_state_dict(sd_f, strict=True)


def _make_clean_eval_copy(
    model: CalciteV7LM, cfg: CalciteV7Config, device: str
) -> CalciteV7LM:
    sd_cpu = unwrap_compiled_state_dict(model)
    m_eval = CalciteV7LM(cfg).to(device)
    m_eval.load_state_dict(sd_cpu, strict=True)
    m_eval.eval()
    return m_eval


def _amp_ctx(use_cuda: bool):
    if use_cuda and torch.cuda.is_available():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def _probe_store_alive(model_eval: CalciteV7LM, val_mm: np.ndarray, seq_len: int, device: str) -> dict[str, Any]:
    rng = np.random.default_rng(777)
    xb, _ = sample_memmap_batch(val_mm, 4, seq_len, rng, device)
    model_eval.eval()
    with _amp_ctx(device == "cuda"):
        lg, diag = model_eval(xb, return_store_diag=True, run_store=True)
    finite_ok = bool(torch.isfinite(lg).all().item())
    g_mean = float(diag.g_copy.float().mean().item()) if diag is not None else 0.0
    c_mean = float(diag.c_hit.float().mean().item()) if diag is not None else 0.0
    return {
        "finite_logits": finite_ok,
        "g_copy_mean": round(g_mean, 5),
        "c_hit_mean": round(c_mean, 5),
        "store_alive": bool(finite_ok and g_mean > 0.0 and math.isfinite(c_mean)),
    }


def _compute_step_loss(
    model: CalciteV7LM,
    xb: torch.Tensor,
    yb: torch.Tensor,
    *,
    run_store: bool,
    vocab_size: int,
    rho1_scorer: CalciteV7LM | None = None,
    rho1_keep_frac: float = 0.60,
) -> tuple[torch.Tensor, float]:
    """Computes CE (optionally Rho-1 top-60% excess-loss masked) + sparsity loss on one microbatch.

    Note: `sample_memmap_batch` already returns 1-byte-shifted `(xb = t[:, :-1], yb = t[:, 1:])`,
    so `lg[:, pos]` predicts `yb[:, pos]` directly (matching `eval_val_memmap_bpb`).
    """
    use_cuda = xb.device.type == "cuda"
    with _amp_ctx(use_cuda):
        lg = model(xb, run_store=run_store)
    logits_f = lg.float()
    targets = yb
    valid = targets != 0

    if rho1_scorer is not None:
        with torch.no_grad(), _amp_ctx(use_cuda):
            lg_ref = rho1_scorer(xb, run_store=False)
        ce_cur = F.cross_entropy(
            logits_f.reshape(-1, vocab_size), targets.reshape(-1), reduction="none"
        )
        with torch.no_grad():
            ce_ref = F.cross_entropy(
                lg_ref.float().reshape(-1, vocab_size),
                targets.reshape(-1),
                reduction="none",
            )
            valid_f = valid.reshape(-1)
            excess = ce_cur.detach() - ce_ref
            # Mask invalid tokens to -inf before quantile selection
            excess_v = torch.where(valid_f, excess, torch.full_like(excess, -1e9))
            n_valid = int(valid_f.sum().item())
            k_keep = max(1, int(round(n_valid * float(rho1_keep_frac))))
            if k_keep < n_valid:
                thresh = torch.topk(excess_v, k=k_keep, largest=True, sorted=False).values.min()
                keep_mask = valid_f & (excess >= thresh)
            else:
                keep_mask = valid_f
            keep_f = keep_mask.float()
        ce_loss = (ce_cur * keep_f).sum() / keep_f.sum().clamp(min=1.0)
        raw_ce_val = float((ce_cur.detach() * valid_f.float()).sum().item() / max(1, n_valid))
    else:
        tgt_masked = torch.where(valid, targets, torch.full_like(targets, -100))
        ce_loss = F.cross_entropy(logits_f.reshape(-1, vocab_size), tgt_masked.reshape(-1))
        raw_ce_val = float(ce_loss.detach().item())

    sp = model.get_sparsity_loss() if run_store else None
    total = ce_loss + (V7_SPARSITY_WEIGHT * sp if sp is not None else 0.0)
    return total, raw_ce_val


@torch.inference_mode()
def _eval_val_bpb_probe(
    model: CalciteV7LM,
    val_mm: np.ndarray,
    seq_len: int,
    n_batches: int,
    batch_size: int,
    device: str,
    *,
    run_store: bool,
) -> float:
    """Mode-matched mirror of `eval_val_memmap_bpb` (`ignore_index=0`, `seed=42`)."""
    model.eval()
    rng = np.random.default_rng(42)
    nlls: list[torch.Tensor] = []
    use_amp = device == "cuda"
    for _ in range(n_batches):
        xb, yb = sample_memmap_batch(val_mm, batch_size, seq_len, rng, device)
        with _amp_ctx(use_amp):
            lg = model(xb, run_store=run_store)
        ce = F.cross_entropy(lg.float().transpose(1, 2), yb, ignore_index=0)
        nlls.append(ce.detach())
    mean_nll = float(torch.stack(nlls).mean().item())
    return round(mean_nll / math.log(2.0), 4)


def _warmup_compile_steps(
    model: CalciteV7LM,
    opt: MuonAdamWHybrid,
    train_mm: np.ndarray,
    active_cfg: CalciteV7Config,
    seq_len: int,
    splits: tuple[int, ...],
    bs: int,
    *,
    run_store: bool,
    vocab_size: int,
    rng_warm: np.random.Generator,
    device: str,
    n_steps: int,
    rho1_scorer: CalciteV7LM | None = None,
) -> None:
    """Runs `n_steps` untimed forward+backward passes (no `opt.step()`) to settle dynamic Inductor graphs."""
    model.train()
    for _ in range(max(1, int(n_steps))):
        xb_w, yb_w = sample_memmap_batch(train_mm, bs, seq_len, rng_warm, device)
        xb_w, yb_w = sort_batch_by_spacebyte_chunks(
            xb_w, yb_w, max_span=active_cfg.max_chunk_bytes
        )
        opt.zero_grad(set_to_none=True)
        pos = 0
        for sz in splits:
            loss_w, _ = _compute_step_loss(
                model,
                xb_w[pos : pos + sz],
                yb_w[pos : pos + sz],
                run_store=run_store,
                vocab_size=vocab_size,
                rho1_scorer=rho1_scorer,
            )
            (loss_w * (float(sz) / float(bs))).backward()
            pos += sz
        opt.zero_grad(set_to_none=True)
    sync_if_cuda(device)


def _splits_for_arm(
    arm_code: str, frac: float, run_store: bool, *, smoke: bool
) -> tuple[int, tuple[int, ...], float]:
    """Returns `(batch_size, micro_splits, batch_lr_mult)`."""
    if smoke:
        if arm_code == "A2":
            if frac < 0.20:
                return 8, (8,), 0.5
            if frac < 0.45:
                return 16, (8, 8), 0.70710678
            return 32, (8, 8, 8, 8), 1.0
        return 16, (8, 8), 1.0

    if arm_code == "A2":
        # Fixed micro_bs=16 across all 3 ramp phases -> ZERO Inductor recompilations
        if frac < 0.20:
            return 16, (16,), 0.5
        if frac < 0.45:
            return 32, (16, 16), 0.70710678
        return 64, (16, 16, 16, 16), 1.0

    splits = recommended_sorted_splits("S2_25M", batch_size=64, run_store=run_store)
    return 64, splits, 1.0


def _make_opt(
    model: CalciteV7LM,
    base_lr: float,
    device: str,
    *,
    store_lr_mult: float = 1.0,
) -> MuonAdamWHybrid:
    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=5.0,
        weight_decay=0.04,
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="polar4",
    )
    if float(store_lr_mult) != 1.0 and opt.adamw is not None:
        store_ids = {
            id(p)
            for n, p in model.named_parameters()
            if n.startswith("semantic_store.") and p.requires_grad
        }
        if opt.muon_group is not None:
            muon_store = [p for p in opt.muon_group["params"] if id(p) in store_ids]
            assert not muon_store, "semantic_store params must be 100% AdamW (0 in Muon)"
        s_mult = float(store_lr_mult)
        new_groups: list[dict[str, Any]] = []
        for g in opt.adamw.param_groups:
            non_store = [p for p in g["params"] if id(p) not in store_ids]
            in_store = [p for p in g["params"] if id(p) in store_ids]
            if non_store:
                g_keep = {k: v for k, v in g.items() if k != "params"}
                g_keep["params"] = non_store
                new_groups.append(g_keep)
            if in_store:
                g_st = {k: v for k, v in g.items() if k != "params"}
                g_st["params"] = in_store
                g_st["lr_mult"] = s_mult
                g_st["lr"] = float(base_lr) * s_mult
                new_groups.append(g_st)
        use_fused = device == "cuda" and torch.cuda.is_available()
        opt.adamw = torch.optim.AdamW(new_groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
        opt._sync_param_groups()
    return opt


def run_one_arm(
    arm_code: str,
    arm_name: str,
    *,
    budget_sec: float,
    train_mm: np.ndarray,
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    device: str,
    seed: int,
    smoke: bool,
) -> dict[str, Any]:
    print(f"\n==================== [{arm_name} | budget={budget_sec:.1f}s] ====================", flush=True)
    _cuda_cleanup()
    set_all_seeds(seed)

    base_lr = 1.2e-3
    seq_len = 128 if smoke else 512
    cfg_full, cfg_half = _build_full_and_half_configs(smoke=smoke)

    is_gstack = arm_code in ("A3", "C1", "C2", "C3")
    is_rho1 = arm_code == "A4"
    if arm_code in ("B0", "C3"):
        store_start_frac = 0.0
    elif arm_code in ("C1", "C2"):
        store_start_frac = 0.45
    else:
        store_start_frac = 0.75

    active_cfg = cfg_half if is_gstack else cfg_full
    model = CalciteV7LM(active_cfg).to(device)
    n_params_start = int(sum(p.numel() for p in model.parameters()))
    n_params_full = int(
        sum(p.numel() for p in CalciteV7LM(cfg_full).parameters()) if is_gstack else n_params_start
    )

    compile_store_head = (not is_gstack) or (arm_code == "C3")
    compile_v7_modules(
        model,
        compile_dp=True,
        compile_chunker=True,
        compile_store_head=compile_store_head,
    )
    opt = _make_opt(model, base_lr, device)

    rho1_scorer: CalciteV7LM | None = None
    if is_rho1:
        rho1_scorer = _load_frozen_s1_5m_scorer(device, smoke=smoke)

    # Warmup / compile passes (excluded from pure_train_s, recorded in compile_sec)
    warmup_n = 1 if smoke else 3
    t_comp0 = time.perf_counter()
    rng_warm = np.random.default_rng(seed + 9999)
    init_run_store = store_start_frac <= 0.0
    w_bs, w_splits, _ = _splits_for_arm(arm_code, 0.0, init_run_store, smoke=smoke)
    _warmup_compile_steps(
        model,
        opt,
        train_mm,
        active_cfg,
        seq_len,
        w_splits,
        w_bs,
        run_store=init_run_store,
        vocab_size=active_cfg.vocab_size,
        rng_warm=rng_warm,
        device=device,
        n_steps=warmup_n,
        rho1_scorer=rho1_scorer if is_rho1 else None,
    )
    compile_sec = time.perf_counter() - t_comp0

    # Warmup never calls opt.step(); re-seed data RNG identically across all arms.
    rng_data = np.random.default_rng(seed + 1000)

    elapsed_train_s = 0.0
    step = 0
    bytes_seen = 0
    last_ce = 0.0
    gstack_done = not is_gstack
    gstack_meta: dict[str, Any] = {}
    store_warmed = init_run_store
    rewarm_left = 0
    rewarm_total = 15 if not smoke else 3

    probe_fracs = [0.25, 0.50, 0.75, 0.875]
    next_probe_idx = 0
    val_curve: list[dict[str, Any]] = []
    probe_n_batches = 2 if smoke else 8
    probe_bs = 8 if smoke else 16

    while elapsed_train_s < budget_sec:
        frac = elapsed_train_s / max(budget_sec, 1e-6)

        # G-Stack transition at frac >= 0.45
        if (not gstack_done) and frac >= 0.45:
            tc0 = time.perf_counter()
            copy_store = arm_code == "C3"
            check_rs = copy_store
            model.eval()
            rng_gs = np.random.default_rng(seed + 5555)
            xb_gs, yb_gs = sample_memmap_batch(val_mm, 4, seq_len, rng_gs, device)
            with torch.no_grad(), _amp_ctx(device == "cuda"):
                lg_pre = model(xb_gs, run_store=check_rs)
                pre_loss = float(
                    F.cross_entropy(
                        lg_pre.float().reshape(-1, cfg_half.vocab_size),
                        yb_gs.reshape(-1),
                        ignore_index=0,
                    ).item()
                )
            model_full = CalciteV7LM(cfg_full).to(device)
            grow_v7_gstack_3_to_6(model, model_full, copy_store=copy_store)
            with torch.no_grad(), _amp_ctx(device == "cuda"):
                lg_post = model_full(xb_gs, run_store=check_rs)
                post_loss = float(
                    F.cross_entropy(
                        lg_post.float().reshape(-1, cfg_full.vocab_size),
                        yb_gs.reshape(-1),
                        ignore_index=0,
                    ).item()
                )
            # Live grad check on 1 stacked microbatch (untimed)
            model_full.train()
            model_full.zero_grad(set_to_none=True)
            loss_chk, _ = _compute_step_loss(
                model_full, xb_gs, yb_gs, run_store=check_rs, vocab_size=cfg_full.vocab_size
            )
            loss_chk.backward()
            dead_stack = [
                nm
                for nm, p in model_full.named_parameters()
                if p.requires_grad
                and (check_rs or (not nm.startswith("semantic_store.")))
                and (
                    p.grad is None
                    or (not torch.isfinite(p.grad).all())
                    or float(p.grad.abs().max().item()) == 0.0
                )
            ]
            model_full.zero_grad(set_to_none=True)

            del model, opt
            _cuda_cleanup()
            model = model_full
            active_cfg = cfg_full
            compile_v7_modules(
                model, compile_dp=True, compile_chunker=True, compile_store_head=True
            )
            post_store_lr_mult = 2.0 if arm_code == "C2" else 1.0
            opt = _make_opt(model, base_lr, device, store_lr_mult=post_store_lr_mult)

            # Warmup compile the new 6-layer graph in its active post-stack store mode
            post_rs = frac >= store_start_frac
            w_bs2, w_sp2, _ = _splits_for_arm(arm_code, frac, post_rs, smoke=smoke)
            _warmup_compile_steps(
                model,
                opt,
                train_mm,
                active_cfg,
                seq_len,
                w_sp2,
                w_bs2,
                run_store=post_rs,
                vocab_size=active_cfg.vocab_size,
                rng_warm=rng_warm,
                device=device,
                n_steps=warmup_n,
            )
            store_warmed = store_warmed or post_rs
            compile_sec += time.perf_counter() - tc0

            gstack_done = True
            rewarm_left = rewarm_total
            gstack_meta = {
                "stack_at_step": step,
                "stack_at_sec": round(elapsed_train_s, 2),
                "copy_store": copy_store,
                "pre_stack_loss": round(pre_loss, 4),
                "post_stack_loss": round(post_loss, 4),
                "loss_jump": round(post_loss - pre_loss, 4),
                "live_grads_ok": len(dead_stack) == 0,
                "dead_grads_count": len(dead_stack),
            }
            print(
                f"  [G-Stack 3->6 @ step={step}, t={elapsed_train_s:.1f}s | copy_store={copy_store}] "
                f"loss {pre_loss:.4f} -> {post_loss:.4f} (jump={post_loss - pre_loss:+.4f}), "
                f"live_grads_ok={gstack_meta['live_grads_ok']}",
                flush=True,
            )
            assert math.isfinite(post_loss), "Non-finite post-stack loss!"
            assert gstack_meta["live_grads_ok"], f"Dead grads after G-Stack: {dead_stack[:5]}"

        run_store_now = frac >= store_start_frac

        # If transitioning run_store False -> True for the first time, release allocator cache
        # and run untimed warmup passes so Inductor compile doesn't pollute pure_train_s
        if run_store_now and (not store_warmed):
            tc_s = time.perf_counter()
            if rho1_scorer is not None:
                del rho1_scorer
                rho1_scorer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            w_bs_s, w_sp_s, _ = _splits_for_arm(arm_code, frac, True, smoke=smoke)
            _warmup_compile_steps(
                model,
                opt,
                train_mm,
                active_cfg,
                seq_len,
                w_sp_s,
                w_bs_s,
                run_store=True,
                vocab_size=active_cfg.vocab_size,
                rng_warm=rng_warm,
                device=device,
                n_steps=warmup_n,
            )
            compile_sec += time.perf_counter() - tc_s
            store_warmed = True

        bs_now, splits_now, batch_lr_mult = _splits_for_arm(
            arm_code, frac, run_store_now, smoke=smoke
        )
        lr_scale = _wsd_lr_scale(frac) * batch_lr_mult
        if rewarm_left > 0:
            rw_prog = float(rewarm_total - rewarm_left + 1) / float(rewarm_total)
            lr_scale *= 0.2 + 0.8 * rw_prog
            rewarm_left -= 1
        _apply_lr_scale(opt, base_lr, lr_scale)

        use_rho1_now = is_rho1 and (not run_store_now) and (rho1_scorer is not None)

        # Timed GPU step (data sampling + sort + forward/backward + optional Rho-1 scorer + opt.step)
        sync_if_cuda(device)
        t0 = time.perf_counter()
        xb_all, yb_all = sample_memmap_batch(train_mm, bs_now, seq_len, rng_data, device)
        xb_s, yb_s = sort_batch_by_spacebyte_chunks(
            xb_all, yb_all, max_span=active_cfg.max_chunk_bytes
        )

        model.train()
        opt.zero_grad(set_to_none=True)
        pos = 0
        ce_accum = 0.0
        for sz in splits_now:
            xb = xb_s[pos : pos + sz]
            yb = yb_s[pos : pos + sz]
            pos += sz
            w_mb = float(sz) / float(bs_now)
            loss_mb, ce_val = _compute_step_loss(
                model,
                xb,
                yb,
                run_store=run_store_now,
                vocab_size=active_cfg.vocab_size,
                rho1_scorer=rho1_scorer if use_rho1_now else None,
            )
            (loss_mb * w_mb).backward()
            ce_accum += ce_val * w_mb
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sync_if_cuda(device)
        dt_step = time.perf_counter() - t0

        assert math.isfinite(ce_accum), f"[{arm_name}] Non-finite CE at step {step}"
        elapsed_train_s += dt_step
        step += 1
        bytes_seen += bs_now * seq_len
        last_ce = ce_accum

        # Periodic untimed Val BPB trajectory probe (mode-matched to active run_store_now)
        frac_after = elapsed_train_s / max(budget_sec, 1e-6)
        while next_probe_idx < len(probe_fracs) and frac_after >= probe_fracs[next_probe_idx]:
            p_bpb = _eval_val_bpb_probe(
                model,
                val_mm,
                seq_len,
                probe_n_batches,
                probe_bs,
                device,
                run_store=run_store_now,
            )
            val_curve.append(
                {
                    "target_frac": probe_fracs[next_probe_idx],
                    "elapsed_sec": round(elapsed_train_s, 2),
                    "step": step,
                    "bytes_seen": bytes_seen,
                    "val_bpb_probe": p_bpb,
                    "run_store": run_store_now,
                    "n_dp_layers": len(model.dp_layers),
                }
            )
            print(
                f"  [{arm_code} @ {elapsed_train_s:5.1f}s | step={step:4d} | B={bs_now:2d} | "
                f"store={int(run_store_now)}] val_probe={p_bpb:.4f} BPB, ce={last_ce:.4f}",
                flush=True,
            )
            model.train()
            next_probe_idx += 1

    peak_mb = _check_vram_mb(arm_name)

    if rho1_scorer is not None:
        del rho1_scorer
        rho1_scorer = None

    # Clean unwrapped final evaluation (strictly constant 384 seqs Val, 32 seqs L2048, full OW6)
    m_eval = _make_clean_eval_copy(model, cfg_full, device)
    del model, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    val_n_batches = 4 if smoke else 24
    val_bs = 8 if smoke else 16
    l2048_batches = 2 if smoke else 8
    l2048_bs = 2 if smoke else 4

    final_val_bpb = eval_val_memmap_bpb(m_eval, val_mm, seq_len, val_n_batches, val_bs, device)
    val_curve.append(
        {
            "target_frac": 1.0,
            "elapsed_sec": round(elapsed_train_s, 2),
            "step": step,
            "bytes_seen": bytes_seen,
            "val_bpb_probe": final_val_bpb,
            "run_store": True,
            "n_dp_layers": len(m_eval.dp_layers),
        }
    )
    ow6_res = eval_openweb_6domains_any_byte_lm(
        m_eval, eval_wins, device, batch_size=(8 if smoke else 16)
    )
    extrap_res = eval_length_extrapolation_bpb(
        m_eval,
        val_mm,
        device,
        l_in=seq_len,
        l_ood=(256 if smoke else 2048),
        n_batches=l2048_batches,
        batch_size_ood=l2048_bs,
        reuse_l_in_bpb=final_val_bpb,
    )
    store_diag = _probe_store_alive(m_eval, val_mm, seq_len, device)
    del m_eval
    _cuda_cleanup()

    ms_per_step = (elapsed_train_s * 1000.0) / max(1, step)
    mb_per_hr = (bytes_seen / 1e6) / max(elapsed_train_s / 3600.0, 1e-9)

    print(
        f"  DONE [{arm_name}]: Val={final_val_bpb:.4f}, OW6={ow6_res['mean_openweb_bpb']:.4f}, "
        f"L_ood={extrap_res[f'bpb_L{256 if smoke else 2048}']:.4f}, steps={step}, "
        f"bytes={bytes_seen / 1e6:.2f}M, ms/step={ms_per_step:.1f}, peak={peak_mb:.1f} MB, "
        f"store_alive={store_diag['store_alive']}",
        flush=True,
    )

    return {
        "arm_code": arm_code,
        "arm_name": arm_name,
        "n_params_start": n_params_start,
        "n_params_full": n_params_full,
        "pure_train_sec": round(elapsed_train_s, 2),
        "compile_sec": round(compile_sec, 2),
        "wall_incl_compile_sec": round(elapsed_train_s + compile_sec, 2),
        "steps_done": step,
        "bytes_seen": bytes_seen,
        "bytes_seen_mb": round(bytes_seen / 1e6, 3),
        "ms_per_step": round(ms_per_step, 2),
        "throughput_mb_per_hr": round(mb_per_hr, 2),
        "peak_alloc_mb": peak_mb,
        "final_ce": round(last_ce, 4),
        "val_bpb": final_val_bpb,
        "ow6_bpb": float(ow6_res["mean_openweb_bpb"]),
        "ow6_regimes": {k: float(v["byte_bpb"]) for k, v in ow6_res["regimes"].items()},
        "ow6_max_mid_utf8_pct": float(ow6_res["max_mid_utf8_split_pct"]),
        "extrap": extrap_res,
        "store_diag": store_diag,
        "gstack_meta": gstack_meta if is_gstack else None,
        "val_curve": val_curve,
    }


def _estimate_iso_quality_speedup(
    base_curve: list[dict[str, Any]],
    cand_curve: list[dict[str, Any]],
    target_bpb: float,
    budget_sec: float,
) -> float | None:
    """Linearly interpolates the elapsed time when `cand_curve` first crossed `target_bpb` with store active."""
    if not cand_curve:
        return None
    pts = [
        (float(p["elapsed_sec"]), float(p["val_bpb_probe"]), bool(p.get("run_store", True)))
        for p in cand_curve
    ]
    for i in range(len(pts)):
        t_i, v_i, rs_i = pts[i]
        if rs_i and v_i <= target_bpb:
            if i == 0:
                return round(budget_sec / max(t_i, 1.0), 3)
            t_p, v_p, rs_p = pts[i - 1]
            if v_p <= target_bpb:
                t_cross = t_p if rs_p else t_i
            elif v_p > v_i:
                alpha = max(0.0, min(1.0, (v_p - target_bpb) / (v_p - v_i)))
                t_cross = t_p + alpha * (t_i - t_p)
            else:
                t_cross = t_i
            return round(budget_sec / max(t_cross, 1.0), 3)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase T0 Pretrain Velocity Iso-Wallclock Tournament")
    parser.add_argument("--smoke", action="store_true", help="Fast 10s/arm smoke verification")
    parser.add_argument("--budget-sec", type=float, default=180.0, help="Pure GPU train seconds per arm")
    parser.add_argument("--arms", type=str, default="B0,A1,A2,A3,A4", help="Comma-separated arm codes")
    parser.add_argument("--seed", type=int, default=2026, help="Base seed")
    parser.add_argument("--resume", action="store_true", help="Skip arms already present in --out JSON")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU is required for Phase T0 tournament"
    device = "cuda"
    budget_sec = 10.0 if args.smoke else float(args.budget_sec)

    out_path = args.out
    if out_path is None:
        out_path = (PHASE_R_OUT_DIR / "smoke_phase_t0.json") if args.smoke else DEFAULT_OUT_JSON

    req_codes = [c.strip().upper() for c in args.arms.split(",") if c.strip()]
    code_to_name = dict(ARM_ORDER)
    selected = [(c, code_to_name[c]) for c in req_codes if c in code_to_name]
    assert selected, f"No valid arms in {args.arms!r}; expected subset of {list(code_to_name.keys())}"

    tok = ByteBPETokenizer(merges=[])
    train_bin, val_bin = ensure_phase_k_corpus(DATA_CACHE_DIR)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)
    seq_eval_ow = 128 if args.smoke else 512
    n_eval_ow = 16 if args.smoke else 150
    _, eval_wins, _, _, _ = build_eval_bundles(
        ROOT_DIR, tok, n_eval=n_eval_ow, seq_len=seq_eval_ow
    )

    if args.resume and out_path.is_file():
        payload: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
        arms_out: dict[str, Any] = dict(payload.get("arms") or {})
    else:
        payload = {}
        arms_out = {}

    t_all0 = time.perf_counter()

    def _flush() -> None:
        base = arms_out.get("B0_Baseline_STrain")
        comparison: dict[str, Any] = {}
        if base is not None:
            b_val = float(base["val_bpb"])
            b_ow6 = float(base["ow6_bpb"])
            l_key = f"bpb_L{256 if args.smoke else 2048}"
            b_lood = float(base["extrap"][l_key])
            for k, a in arms_out.items():
                sp_est = _estimate_iso_quality_speedup(
                    base["val_curve"], a["val_curve"], b_val, float(base["pure_train_sec"])
                )
                comparison[k] = {
                    "val_bpb": a["val_bpb"],
                    "delta_val_bpb": round(float(a["val_bpb"]) - b_val, 4),
                    "ow6_bpb": a["ow6_bpb"],
                    "delta_ow6_bpb": round(float(a["ow6_bpb"]) - b_ow6, 4),
                    "l_ood_bpb": a["extrap"][l_key],
                    "delta_l_ood_bpb": round(float(a["extrap"][l_key]) - b_lood, 4),
                    "steps_done": a["steps_done"],
                    "bytes_seen_mb": a["bytes_seen_mb"],
                    "iso_quality_speedup_est": sp_est,
                    "store_alive": a["store_diag"]["store_alive"],
                    "peak_alloc_mb": a["peak_alloc_mb"],
                }

        payload.update(
            {
                "phase": "Phase_T0_Pretrain_Velocity_S2_25M",
                "smoke": bool(args.smoke),
                "budget_sec_per_arm": budget_sec,
                "seed": int(args.seed),
                "gpu_name": str(torch.cuda.get_device_name(0)),
                "torch_version": str(torch.__version__),
                "vram_cap_mb": MAX_VRAM_MB,
                "total_elapsed_sec": round(time.perf_counter() - t_all0, 2),
                "arms": arms_out,
                "comparison_vs_B0": comparison,
            }
        )
        save_json_atomic(out_path, payload)

    for code, name in selected:
        if args.resume and name in arms_out:
            print(f"[Resume] Skipping completed arm `{name}`.", flush=True)
            continue
        arms_out[name] = run_one_arm(
            code,
            name,
            budget_sec=budget_sec,
            train_mm=train_mm,
            val_mm=val_mm,
            eval_wins=eval_wins,
            device=device,
            seed=int(args.seed),
            smoke=bool(args.smoke),
        )
        _flush()

    print(f"\nSaved Phase T0 results to: {out_path}", flush=True)
    if "comparison_vs_B0" in payload and payload["comparison_vs_B0"]:
        print("\n=== Summary vs B0_Baseline_STrain ===", flush=True)
        for k, v in payload["comparison_vs_B0"].items():
            print(
                f"  {k:24s} | Val={v['val_bpb']:.4f} ({v['delta_val_bpb']:+.4f}) | "
                f"OW6={v['ow6_bpb']:.4f} ({v['delta_ow6_bpb']:+.4f}) | "
                f"L_ood={v['l_ood_bpb']:.4f} | steps={v['steps_done']:4d} | "
                f"bytes={v['bytes_seen_mb']:5.2f}M | sp_est={v['iso_quality_speedup_est']} | "
                f"store_ok={v['store_alive']} | peak={v['peak_alloc_mb']:.0f}MB",
                flush=True,
            )


if __name__ == "__main__":
    main()
