"""
Phase R-2A (`Calcite v7`): `Skaling L-shape` (`arXiv:2608.07222v1`) + `WSD` Plateau Branching
across `S1_5M -> S2_25M -> S3_85M` (`Calcite v7-Minimal CrispSB_PureDP_R512` vs `RoPE_Muon`).

Canonical scaling evaluation protocol (superseding naive additive Chinchilla full grids):
1. Coupled non-additive scaling law:
   `L(N, D) = (A * (N / N0)^(-alpha) + B * (D / D0)^(-beta))^k + E`
   compared against additive Chinchilla (`k = 1.0`) with multi-start SciPy `least_squares`
   and leave-one-corner-out out-of-sample extrapolation verification (holding out `5M D5`
   and `85M D2`).
2. Aligned `L-shape + WSD` schedule (`B=64, L=512 = 32,768 B/step`, `MuonAdamWHybrid`,
   monotone `LR/WD` scale transfer, bit-identical SHA-256 batches across architectures):
   - Shared `N-band` (`S1_5M`, `S2_25M`, `S3_85M`):
     * `D1` (`250` steps = `8.19M B`): `170` plateau + `80` cosine decay
     * `D2` (`500` steps = `16.38M B`): `380` plateau + `120` cosine decay
   - Extended `D-band` (`S1_5M` up to `~20.3 B/param`):
     * `D3` (`1,200` steps = `39.32M B`): `950` plateau + `250` cosine decay
     * `D4` (`2,200` steps = `72.09M B`): `1,850` plateau + `350` cosine decay
     * `D5` (`3,600` steps = `117.96M B`): `3,100` plateau + `500` cosine decay
3. `8 GB` VRAM-safe CPU plateau snapshotting (`_snapshot_state_to_cpu` / `_restore_state_from_cpu`)
   with explicit `MuonAdamWHybrid` LR restoration after `load_state_dict`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import least_squares
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    BatchPrefetcher,
    ByteBPETokenizer,
    build_eval_bundles,
    ensure_phase_k_corpus,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_val_memmap_bpb,
    eval_zero_shot_icl,
    has_usable_cuda,
    load_utf8_corpus_array,
    sample_memmap_batch,
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_v7 import (  # noqa: E402
    CalciteV7Config,
    CalciteV7LM,
    build_calcite_v7_probe4d_config,
    compute_v7_state_cache_kb,
)
from experiments.scaling_phase_k.byte_baselines import (  # noqa: E402
    build_matched_baselines_for_tier,
    compute_rope_cache_kb,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_q.run_phase_q_stage1_unified_core import (  # noqa: E402
    _batch_digest,
    _check_v5_utf8_zero_mid_cuts,
)
from scripts.phase_q.run_phase_q_stage3_tournament import (  # noqa: E402
    _eval_long_context_safe,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import (  # noqa: E402
    PHASE_R_OUT_DIR,
    V7_SPARSITY_WEIGHT,
)
from simvq_split.baselines import BaselineConfig, RoPETransformerLM  # noqa: E402


ARCH_CALCITE = "Calcite_v7_CrispSB_PureDP"
ARCH_ROPE = "RoPE_Muon"
ALL_TIERS: tuple[str, ...] = ("S1_5M", "S2_25M", "S3_85M")
ALL_ARCHS: tuple[str, ...] = (ARCH_CALCITE, ARCH_ROPE)

TIER_HYPERPARAMS: dict[str, dict[str, Any]] = {
    "S1_5M": {
        "micro_bs": 32,
        "base_lr": 1.8e-3,
        "min_lr": 1.0e-4,
        "weight_decay": 0.04,
        "warmup_steps": 40,
        "eval_bs": 16,
        "ow6_bs": 16,
        "l2k_bs": 4,
    },
    "S2_25M": {
        "micro_bs": 16,
        "base_lr": 1.2e-3,
        "min_lr": 8.0e-5,
        "weight_decay": 0.04,
        "warmup_steps": 40,
        "eval_bs": 8,
        "ow6_bs": 8,
        "l2k_bs": 4,
    },
    "S3_85M": {
        "micro_bs": 8,
        "base_lr": 8.0e-4,
        "min_lr": 6.0e-5,
        "weight_decay": 0.05,
        "warmup_steps": 40,
        "eval_bs": 4,
        "ow6_bs": 4,
        "l2k_bs": 2,
    },
}

# (point_name, plateau_end_step, decay_steps)
FULL_BRANCHES: dict[str, list[tuple[str, int, int]]] = {
    "S1_5M": [
        ("D1", 170, 80),
        ("D2", 380, 120),
        ("D3", 950, 250),
        ("D4", 1850, 350),
        ("D5", 3100, 500),
    ],
    "S2_25M": [
        ("D1", 170, 80),
        ("D2", 380, 120),
    ],
    "S3_85M": [
        ("D1", 170, 80),
        ("D2", 380, 120),
    ],
}

SMOKE_BRANCHES: dict[str, list[tuple[str, int, int]]] = {
    "S1_5M": [
        ("D1", 4, 2),
        ("D2", 8, 3),
        ("D3", 12, 4),
        ("D4", 16, 4),
        ("D5", 20, 5),
    ],
    "S2_25M": [
        ("D1", 4, 2),
        ("D2", 8, 3),
    ],
    "S3_85M": [
        ("D1", 4, 2),
        ("D2", 8, 3),
    ],
}


def _to_cpu_clone(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_clone(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_clone(v) for v in obj)
    return copy.deepcopy(obj)


def _snapshot_state_to_cpu(model: nn.Module, opt: Any) -> dict[str, Any]:
    """Snapshots model & optimizer state strictly to CPU to keep GPU peak <= 1 model."""
    return {
        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "opt": _to_cpu_clone(opt.state_dict()),
        "group_lr_mults": [float(pg.get("lr_mult", 1.0)) for pg in opt.param_groups],
    }


def _restore_state_from_cpu(
    model: nn.Module,
    opt: Any,
    snap: dict[str, Any],
    *,
    base_lr: float,
) -> None:
    """Restores model & optimizer from CPU snapshot and re-syncs Muon/AdamW group LRs."""
    model.load_state_dict(snap["model"], strict=True)
    opt.load_state_dict(copy.deepcopy(snap["opt"]))
    for pg, mult in zip(opt.param_groups, snap["group_lr_mults"]):
        pg["lr_mult"] = float(mult)
        pg["lr"] = float(base_lr) * float(mult)


def _set_opt_lr_scale(opt: Any, base_lr: float, scale: float) -> float:
    eff = float(base_lr) * float(scale)
    for pg in opt.param_groups:
        pg["lr"] = eff * float(pg.get("lr_mult", 1.0))
    return eff


def _build_pair_models(
    tier: str, arch: str, *, device: str, smoke: bool
) -> tuple[nn.Module, dict[str, Any]]:
    cal_cfg: CalciteV7Config = build_calcite_v7_probe4d_config(
        "crisp_sb_pure_dp_r512", tier, store_max_entries=None, n_h=4, smoke=smoke
    )
    if arch == ARCH_CALCITE:
        model: nn.Module = CalciteV7LM(cal_cfg).to(device)
        n_params = int(sum(p.numel() for p in model.parameters()))
        cfg_ring = copy.deepcopy(cal_cfg)
        cfg_ring.store_max_entries = 16 if smoke else 512
        cache_32k_kb = round(compute_v7_state_cache_kb(cfg_ring, 32768, dtype_bytes=2), 2)
        if smoke:
            rcfg = BaselineConfig(
                vocab_size=259, d_model=128, n_heads=2, n_layers=4, d_ff=384, window_size=36
            )
        else:
            matched = build_matched_baselines_for_tier(tier, n_params)
            rcfg = BaselineConfig(**matched["RoPETransformerLM"]["config"])
        rope_32k_kb = round(compute_rope_cache_kb(rcfg, 32768), 1)
        meta = {
            "params_total": n_params,
            "cache_32k_kb": cache_32k_kb,
            "rope_32k_kb": rope_32k_kb,
            "compression_vs_rope_x": round(rope_32k_kb / max(1e-6, cache_32k_kb), 1),
            "store_eval_cap": int(cfg_ring.store_max_entries),
        }
        return model, meta

    if arch == ARCH_ROPE:
        with torch.device("meta"):
            cal_meta = CalciteV7LM(cal_cfg)
            target_params = int(sum(p.numel() for p in cal_meta.parameters()))
        if smoke:
            # Make small matched smoke RoPE
            tier_l = {"S1_5M": 4, "S2_25M": 5, "S3_85M": 6}[tier]
            rcfg = BaselineConfig(
                vocab_size=259,
                d_model=128,
                n_heads=2,
                n_layers=tier_l,
                d_ff=384,
                window_size=36,
            )
        else:
            matched = build_matched_baselines_for_tier(tier, target_params)
            rcfg = BaselineConfig(**matched["RoPETransformerLM"]["config"])
        model = RoPETransformerLM(rcfg).to(device)
        n_params = int(sum(p.numel() for p in model.parameters()))
        rope_32k_kb = round(compute_rope_cache_kb(rcfg, 32768), 1)
        meta = {
            "params_total": n_params,
            "target_calcite_params": target_params,
            "parity_pct": round(100.0 * (n_params - target_params) / max(1, target_params), 3),
            "cache_32k_kb": rope_32k_kb,
            "rope_32k_kb": rope_32k_kb,
            "compression_vs_rope_x": 1.0,
        }
        return model, meta

    raise ValueError(f"Unknown arch: {arch}")


def _train_step(
    model: nn.Module,
    opt: Any,
    trainable_params: list[torch.nn.Parameter],
    xb_f: torch.Tensor,
    yb_f: torch.Tensor,
    *,
    is_calcite: bool,
    cur_mbs: int,
    device: str,
    use_amp: bool,
) -> tuple[float, float, int]:
    """Runs one gradient-accumulated step with OOM micro-batch halving fallback."""
    batch_size = int(xb_f.size(0))
    while True:
        try:
            opt.zero_grad(set_to_none=True)
            n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
            ce_acc_t: torch.Tensor | None = None
            for st in range(0, batch_size, cur_mbs):
                xb = xb_f[st : st + cur_mbs]
                yb = yb_f[st : st + cur_mbs]
                with torch.amp.autocast(
                    device_type=device, dtype=torch.bfloat16, enabled=use_amp
                ):
                    lg = model(xb)
                    ce = F.cross_entropy(
                        lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100
                    )
                    if is_calcite:
                        loss = (ce + V7_SPARSITY_WEIGHT * model.get_sparsity_loss()) / float(n_acc)
                    else:
                        loss = ce / float(n_acc)
                loss.backward()
                ce_d = ce.detach()
                ce_acc_t = ce_d if ce_acc_t is None else (ce_acc_t + ce_d)
            gn_t = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            if not bool(torch.isfinite(gn_t).all().item()):
                raise RuntimeError("Non-finite gradient norm encountered during Skaling step")
            opt.step()
            ce_v = float(ce_acc_t.item()) / float(n_acc) if ce_acc_t is not None else 0.0
            return ce_v, float(gn_t.item()), cur_mbs
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if cur_mbs <= 2:
                raise
            cur_mbs = max(2, cur_mbs // 2)
            print(f"  [OOM fallback] Halving micro_bs -> {cur_mbs}", flush=True)


@torch.no_grad()
def _eval_branch_point(
    model: nn.Module,
    *,
    tier: str,
    arch: str,
    point_name: str,
    is_terminal: bool,
    store_eval_cap: int | None,
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    device: str,
    seq_len: int,
    smoke: bool,
) -> dict[str, Any]:
    hp = TIER_HYPERPARAMS[tier]
    is_calcite = arch == ARCH_CALCITE
    prev_cap: int | None = None
    if is_calcite and getattr(model, "semantic_store", None) is not None:
        prev_cap = model.semantic_store.max_entries
        model.semantic_store.max_entries = store_eval_cap

    model.eval()
    if device == "cuda":
        torch.cuda.empty_cache()

    try:
        val_bs = 4 if smoke else int(hp["eval_bs"])
        n_val_b = 2 if smoke else (384 // val_bs)
        val_bpb = float(
            eval_val_memmap_bpb(
                model, val_mm, seq_len, n_batches=n_val_b, batch_size=val_bs, device=device
            )
        )
        if device == "cuda":
            torch.cuda.empty_cache()

        ow6 = eval_openweb_6domains_any_byte_lm(
            model, eval_wins, device=device, batch_size=4 if smoke else int(hp["ow6_bs"])
        )
        if is_calcite:
            assert float(ow6["max_mid_utf8_split_pct"]) == 0.0, (
                f"[{tier} {arch} {point_name}] Mid-UTF8 cut violation: {ow6['max_mid_utf8_split_pct']}"
            )
        if device == "cuda":
            torch.cuda.empty_cache()

        l_ood = 256 if smoke else 2048
        l2k_bs = 2 if smoke else int(hp["l2k_bs"])
        n_extrap_b = 2 if smoke else (32 // l2k_bs)
        extrap = eval_length_extrapolation_bpb(
            model,
            val_mm,
            device=device,
            l_in=seq_len,
            l_ood=l_ood,
            n_batches=n_extrap_b,
            batch_size_ood=l2k_bs,
            reuse_l_in_bpb=val_bpb,
        )
        extrap["bpb_ood"] = float(extrap[f"bpb_L{l_ood}"])
        if device == "cuda":
            torch.cuda.empty_cache()

        per_dom = {
            dom: round(float(info["byte_bpb"]), 4)
            for dom, info in ow6.get("regimes", {}).items()
        }
        res: dict[str, Any] = {
            "val_bpb": round(val_bpb, 4),
            "mean_openweb_bpb": round(float(ow6["mean_openweb_bpb"]), 4),
            "max_mid_utf8_split_pct": round(float(ow6["max_mid_utf8_split_pct"]), 4),
            "per_domain_bpb": per_dom,
            "extrap_l2048": extrap,
        }

        if is_terminal:
            icl = eval_zero_shot_icl(
                model, device=device, n_samples=4 if smoke else 24, k_shots=4
            )
            res["zero_shot_icl"] = icl
            if device == "cuda":
                torch.cuda.empty_cache()

            if smoke:
                lc_lens: tuple[int, ...] = (256, 512)
            elif is_calcite or tier == "S1_5M":
                lc_lens = (2048, 8192, 32768)
            else:
                # Avoid RoPE 32K O(L^2) OOM on 25M/85M on 8 GB GPU
                lc_lens = (2048, 8192)
            res["long_context"] = _eval_long_context_safe(
                model, val_mm, device=device, lengths=lc_lens
            )
            if device == "cuda":
                torch.cuda.empty_cache()
        return res
    finally:
        if is_calcite and getattr(model, "semantic_store", None) is not None:
            model.semantic_store.max_entries = prev_cap


def run_single_arm(
    tier: str,
    arch: str,
    *,
    train_mm: np.ndarray,
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    device: str,
    batch_size: int,
    seq_len: int,
    seed: int,
    smoke: bool,
) -> dict[str, Any]:
    hp = TIER_HYPERPARAMS[tier]
    branches = SMOKE_BRANCHES[tier] if smoke else FULL_BRANCHES[tier]
    is_calcite = arch == ARCH_CALCITE
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    base_lr = float(hp["base_lr"])
    min_lr = float(hp["min_lr"])
    wd = float(hp["weight_decay"])
    warmup = 2 if smoke else int(hp["warmup_steps"])
    cur_mbs = min(batch_size, 4 if smoke else int(hp["micro_bs"]))
    bytes_per_step = int(batch_size * seq_len)

    print(
        f"\n==================== [SKALING L-SHAPE+WSD: {tier} | {arch}] ====================",
        flush=True,
    )
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    set_all_seeds(seed)
    model, model_meta = _build_pair_models(tier, arch, device=device, smoke=smoke)
    if is_calcite:
        utf8_chk = _check_v5_utf8_zero_mid_cuts(model, device)
        assert utf8_chk["zero_mid_utf8_cuts"]

    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=5.0,
        weight_decay=wd,
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="quintic5",
    )
    trainable_params = opt.trainable_params

    rng_plateau = np.random.default_rng(seed + 1000)
    plateau_step = 0
    plateau_digests: list[str] = []
    restore_max_abs_diff = 0.0
    step_times_ms: list[float] = []
    point_results: list[dict[str, Any]] = []
    t_arm0 = time.perf_counter()

    def _sample_one(rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor, str]:
        xb_c, yb_c = sample_memmap_batch(train_mm, batch_size, seq_len, rng, "cpu")
        yb_c = torch.where(yb_c == 0, torch.full_like(yb_c, -100), yb_c)
        dig = _batch_digest(xb_c)
        return xb_c, yb_c, dig

    for b_idx, (pt_name, plat_target, decay_steps) in enumerate(branches):
        is_last_branch = b_idx == (len(branches) - 1)
        steps_to_run = plat_target - plateau_step
        assert steps_to_run > 0

        # 1. Advance continuous Warmup + Stable plateau
        def _sample_plat():
            xb_c, yb_c, dig = _sample_one(rng_plateau)
            plateau_digests.append(dig)
            return xb_c, yb_c

        with BatchPrefetcher(
            _sample_plat,
            device=device,
            total_steps=steps_to_run,
            prefetch_depth=3,
            enabled=(steps_to_run >= 4),
        ) as pf:
            for _ in range(steps_to_run):
                plateau_step += 1
                model.train()
                if warmup > 0 and plateau_step <= warmup:
                    sc = float(plateau_step) / float(warmup)
                else:
                    sc = 1.0
                _set_opt_lr_scale(opt, base_lr, sc)
                xb_f, yb_f = pf.next_batch()
                t_s0 = time.perf_counter()
                ce_v, gn_v, cur_mbs = _train_step(
                    model,
                    opt,
                    trainable_params,
                    xb_f,
                    yb_f,
                    is_calcite=is_calcite,
                    cur_mbs=cur_mbs,
                    device=device,
                    use_amp=use_amp,
                )
                sync_if_cuda(device)
                step_times_ms.append((time.perf_counter() - t_s0) * 1000.0)
                if plateau_step in (1, plat_target) or (plateau_step % max(1, plat_target // 4) == 0):
                    print(
                        f"  [{tier} {arch[:14]:14s}] plateau {plateau_step:4d}/{plat_target:4d} "
                        f"| ce={ce_v:.4f} | gn={gn_v:5.2f} | mbs={cur_mbs} "
                        f"| elapsed={time.perf_counter() - t_arm0:5.1f}s",
                        flush=True,
                    )

        # 2. Snapshot plateau to CPU if more branches remain
        snap: dict[str, Any] | None = None
        if not is_last_branch:
            snap = _snapshot_state_to_cpu(model, opt)

        # 3. Run genuine WSD cosine decay branch on deterministic branch stream
        rng_branch = np.random.default_rng(seed + 5000 + b_idx * 1000)
        branch_digests: list[str] = []
        wsd_branch = WSDLRSchedule(
            base_lr=base_lr,
            min_lr=min_lr,
            total_steps=decay_steps,
            warmup_steps=0,
            decay_steps=decay_steps,
            decay_mode="cosine",
        )

        def _sample_branch():
            xb_c, yb_c, dig = _sample_one(rng_branch)
            branch_digests.append(dig)
            return xb_c, yb_c

        ce_last = 0.0
        gn_last = 0.0
        with BatchPrefetcher(
            _sample_branch,
            device=device,
            total_steps=decay_steps,
            prefetch_depth=3,
            enabled=(decay_steps >= 4),
        ) as pf_b:
            for d_st in range(1, decay_steps + 1):
                model.train()
                wsd_branch.apply(opt, d_st)
                xb_f, yb_f = pf_b.next_batch()
                ce_last, gn_last, cur_mbs = _train_step(
                    model,
                    opt,
                    trainable_params,
                    xb_f,
                    yb_f,
                    is_calcite=is_calcite,
                    cur_mbs=cur_mbs,
                    device=device,
                    use_amp=use_amp,
                )

        sync_if_cuda(device)
        total_steps_pt = int(plat_target + decay_steps)
        bytes_seen_pt = int(total_steps_pt * bytes_per_step)
        eval_res = _eval_branch_point(
            model,
            tier=tier,
            arch=arch,
            point_name=pt_name,
            is_terminal=is_last_branch,
            store_eval_cap=model_meta.get("store_eval_cap"),
            val_mm=val_mm,
            eval_wins=eval_wins,
            device=device,
            seq_len=seq_len,
            smoke=smoke,
        )
        print(
            f"  --> [{tier} {arch[:14]:14s}] {pt_name} (steps={total_steps_pt}, D={bytes_seen_pt/1e6:.2f}M B): "
            f"Val={eval_res['val_bpb']:.4f} | OW6={eval_res['mean_openweb_bpb']:.4f} | "
            f"L2K={eval_res['extrap_l2048']['bpb_ood']:.4f} | elapsed={time.perf_counter() - t_arm0:5.1f}s",
            flush=True,
        )

        point_results.append(
            {
                "point": pt_name,
                "tier": tier,
                "arch": arch,
                "N": int(model_meta["params_total"]),
                "plateau_steps": int(plat_target),
                "decay_steps": int(decay_steps),
                "total_steps": total_steps_pt,
                "bytes_seen": bytes_seen_pt,
                "bytes_per_param": round(bytes_seen_pt / max(1, int(model_meta["params_total"])), 3),
                "train_last_ce": round(ce_last, 4),
                "train_last_gn": round(gn_last, 3),
                "plateau_step1_digest": plateau_digests[0] if plateau_digests else "",
                "plateau_end_digest": plateau_digests[-1] if plateau_digests else "",
                "branch_step1_digest": branch_digests[0] if branch_digests else "",
                "branch_last_digest": branch_digests[-1] if branch_digests else "",
                "eval": eval_res,
            }
        )

        # 4. Restore plateau state from CPU before continuing to next branch
        if snap is not None:
            _restore_state_from_cpu(model, opt, snap, base_lr=base_lr)
            if smoke:
                with torch.no_grad():
                    cur_sd = model.state_dict()
                    for k, v_ref in snap["model"].items():
                        if v_ref.is_floating_point():
                            err = float((cur_sd[k].detach().cpu() - v_ref).abs().max().item())
                            restore_max_abs_diff = max(restore_max_abs_diff, err)
            del snap
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

    peak_alloc_mb = (
        round(float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)), 1)
        if device == "cuda"
        else 0.0
    )
    steady_ms = (
        round(float(np.median(step_times_ms[min(4, len(step_times_ms) - 1) :])), 2)
        if step_times_ms
        else 0.0
    )
    total_wall_s = round(time.perf_counter() - t_arm0, 2)

    del opt, model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return {
        "tier": tier,
        "arch": arch,
        "meta": model_meta,
        "hyperparams": {
            "base_lr": base_lr,
            "min_lr": min_lr,
            "weight_decay": wd,
            "warmup_steps": warmup,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "micro_bs_final": cur_mbs,
        },
        "perf": {
            "total_wall_s": total_wall_s,
            "steady_ms_per_step": steady_ms,
            "peak_alloc_mb": peak_alloc_mb,
            "restore_max_abs_diff": restore_max_abs_diff,
        },
        "points": point_results,
    }


def _fit_one_law(
    N_arr: np.ndarray,
    D_arr: np.ndarray,
    L_arr: np.ndarray,
    *,
    N0: float,
    D0: float,
    coupled: bool,
) -> dict[str, Any]:
    n_s = N_arr / N0
    d_s = D_arr / D0
    e_ub = max(0.08, float(L_arr.min()) - 0.02)
    e_0 = max(0.06, min(e_ub - 0.01, float(L_arr.min()) - 0.4))

    def _eval_pred(theta: np.ndarray, n_val: np.ndarray, d_val: np.ndarray) -> np.ndarray:
        if coupled:
            la, lb, a, b, k, e = theta
        else:
            la, lb, a, b, e = theta
            k = 1.0
        inner = np.exp(la) * np.power(n_val, -a) + np.exp(lb) * np.power(d_val, -b)
        return np.power(np.maximum(1e-12, inner), k) + e

    def _res(theta: np.ndarray) -> np.ndarray:
        return _eval_pred(theta, n_s, d_s) - L_arr

    best_sol = None
    best_cost = float("inf")
    if coupled:
        k_starts = (0.35, 0.75, 1.0, 1.5, 2.5)
        lb_b = [-8.0, -8.0, 0.02, 0.02, 0.15, 0.05]
        ub_b = [8.0, 8.0, 2.5, 2.5, 5.0, e_ub]
        for k0 in k_starts:
            x0 = [0.0, 0.0, 0.30, 0.30, k0, e_0]
            sol = least_squares(_res, x0, bounds=(lb_b, ub_b), max_nfev=6000)
            if float(sol.cost) < best_cost:
                best_cost = float(sol.cost)
                best_sol = sol
    else:
        lb_b = [-8.0, -8.0, 0.02, 0.02, 0.05]
        ub_b = [8.0, 8.0, 2.5, 2.5, e_ub]
        for ab0 in ((0.20, 0.25), (0.35, 0.35), (0.60, 0.45)):
            x0 = [0.0, 0.0, ab0[0], ab0[1], e_0]
            sol = least_squares(_res, x0, bounds=(lb_b, ub_b), max_nfev=6000)
            if float(sol.cost) < best_cost:
                best_cost = float(sol.cost)
                best_sol = sol

    assert best_sol is not None
    theta = best_sol.x
    preds = L_arr + best_sol.fun
    mape = float(np.mean(np.abs(best_sol.fun) / np.maximum(1e-6, L_arr)) * 100.0)
    rmse = float(np.sqrt(np.mean(best_sol.fun**2)))
    ss_tot = float(np.sum((L_arr - float(np.mean(L_arr))) ** 2))
    r2 = 1.0 - float(np.sum(best_sol.fun**2)) / max(1e-12, ss_tot)

    if coupled:
        la, lb_v, a, b, k, e = [float(x) for x in theta]
    else:
        la, lb_v, a, b, e = [float(x) for x in theta]
        k = 1.0

    def _proj(N_q: float, D_q: float) -> float:
        return float(
            (math.exp(la) * ((N_q / N0) ** (-a)) + math.exp(lb_v) * ((D_q / D0) ** (-b))) ** k + e
        )

    return {
        "A_scaled": round(float(math.exp(la)), 5),
        "B_scaled": round(float(math.exp(lb_v)), 5),
        "alpha": round(a, 4),
        "beta": round(b, 4),
        "k_coupling": round(k, 4),
        "E_irred": round(e, 4),
        "mape_pct": round(mape, 4),
        "rmse_bpb": round(rmse, 5),
        "r2": round(r2, 5),
        "proj_25m_250MB_bpb": round(_proj(24.06e6, 250e6), 4),
        "proj_85m_500MB_bpb": round(_proj(85.44e6, 500e6), 4),
        "proj_300m_2GB_bpb": round(_proj(300e6, 2000e6), 4),
        "preds": [round(float(x), 4) for x in preds],
        "_theta": [float(x) for x in theta],
    }


def fit_skaling_vs_chinchilla_multistart(points: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Fits coupled Skaling law `L(N, D) = (A/N^a + B/D^b)^k + E` vs additive Chinchilla (`k=1`)
    with multi-start SciPy optimization AND leave-one-corner-out out-of-sample checks
    (holding out `S1_5M D5` and `S3_85M D2`).
    """
    N_arr = np.array([float(p["N"]) for p in points], dtype=np.float64)
    D_arr = np.array([float(p["D"]) for p in points], dtype=np.float64)
    L_arr = np.array([float(p["val_bpb"]) for p in points], dtype=np.float64)
    N0 = float(np.median(N_arr))
    D0 = float(np.median(D_arr))

    chinch = _fit_one_law(N_arr, D_arr, L_arr, N0=N0, D0=D0, coupled=False)
    skal = _fit_one_law(N_arr, D_arr, L_arr, N0=N0, D0=D0, coupled=True)

    # Leave-one-corner-out out-of-sample checks
    oos_checks: dict[str, Any] = {}
    for hold_tag in ("S1_5M:D5", "S3_85M:D2"):
        hold_idx = [i for i, p in enumerate(points) if f"{p['tier']}:{p['point']}" == hold_tag]
        if len(hold_idx) != 1 or len(points) < 7:
            continue
        hi = hold_idx[0]
        mask = np.ones(len(points), dtype=bool)
        mask[hi] = False
        N_tr, D_tr, L_tr = N_arr[mask], D_arr[mask], L_arr[mask]
        N_te, D_te, L_te = float(N_arr[hi]), float(D_arr[hi]), float(L_arr[hi])
        N0_t, D0_t = float(np.median(N_tr)), float(np.median(D_tr))
        f_ch = _fit_one_law(N_tr, D_tr, L_tr, N0=N0_t, D0=D0_t, coupled=False)
        f_sk = _fit_one_law(N_tr, D_tr, L_tr, N0=N0_t, D0=D0_t, coupled=True)

        def _pred_one(fit_d: dict[str, Any], coupled: bool) -> float:
            th = fit_d["_theta"]
            if coupled:
                la, lb_v, a, b, k, e = th
            else:
                la, lb_v, a, b, e = th
                k = 1.0
            return float(
                (math.exp(la) * ((N_te / N0_t) ** (-a)) + math.exp(lb_v) * ((D_te / D0_t) ** (-b)))
                ** k
                + e
            )

        p_ch = _pred_one(f_ch, False)
        p_sk = _pred_one(f_sk, True)
        err_ch = abs(p_ch - L_te)
        err_sk = abs(p_sk - L_te)
        oos_checks[hold_tag] = {
            "actual_val_bpb": round(L_te, 4),
            "chinchilla_pred": round(p_ch, 4),
            "chinchilla_abs_err": round(err_ch, 4),
            "skaling_pred": round(p_sk, 4),
            "skaling_abs_err": round(err_sk, 4),
            "skaling_better": bool(err_sk <= err_ch + 1e-6),
        }

    chinch_clean = {k: v for k, v in chinch.items() if k != "_theta"}
    skal_clean = {k: v for k, v in skal.items() if k != "_theta"}
    return {
        "n_points": len(points),
        "N0_median": N0,
        "D0_median": D0,
        "chinchilla_k1": chinch_clean,
        "skaling_coupled": skal_clean,
        "mape_gain_x": round(
            float(chinch_clean["mape_pct"]) / max(1e-6, float(skal_clean["mape_pct"])), 2
        ),
        "out_of_sample_corners": oos_checks,
    }


def _build_analysis_summary(arms: dict[str, Any]) -> dict[str, Any]:
    """Assembles bit-identity assertions, N-monotonicity gates, D-trajectories, and Skaling fits."""
    fits: dict[str, Any] = {}
    pts_by_arch: dict[str, list[dict[str, Any]]] = {ARCH_CALCITE: [], ARCH_ROPE: []}

    for arch in ALL_ARCHS:
        for tier in ALL_TIERS:
            ak = f"{tier}__{arch}"
            if ak not in arms:
                continue
            for pt in arms[ak]["points"]:
                pts_by_arch[arch].append(
                    {
                        "tier": tier,
                        "point": pt["point"],
                        "N": float(pt["N"]),
                        "D": float(pt["bytes_seen"]),
                        "val_bpb": float(pt["eval"]["val_bpb"]),
                        "mean_openweb_bpb": float(pt["eval"]["mean_openweb_bpb"]),
                        "l2048_bpb": float(pt["eval"]["extrap_l2048"]["bpb_ood"]),
                        "per_domain_bpb": pt["eval"]["per_domain_bpb"],
                    }
                )
        if len(pts_by_arch[arch]) >= 6:
            fits[arch] = fit_skaling_vs_chinchilla_multistart(pts_by_arch[arch])

    # Bit-identical batch verification across paired arms
    digest_checks: dict[str, bool] = {}
    all_bit_identical = True
    for tier in ALL_TIERS:
        kc = f"{tier}__{ARCH_CALCITE}"
        kr = f"{tier}__{ARCH_ROPE}"
        if kc in arms and kr in arms:
            ok_t = True
            for pc, pr in zip(arms[kc]["points"], arms[kr]["points"]):
                same = (
                    pc["plateau_step1_digest"] == pr["plateau_step1_digest"]
                    and pc["plateau_end_digest"] == pr["plateau_end_digest"]
                    and pc["branch_step1_digest"] == pr["branch_step1_digest"]
                    and pc["branch_last_digest"] == pr["branch_last_digest"]
                )
                ok_t = ok_t and same
            digest_checks[tier] = ok_t
            all_bit_identical = all_bit_identical and ok_t

    # Strict N-monotonicity at D1 and D2
    n_mono: dict[str, Any] = {}
    for arch in ALL_ARCHS:
        n_mono[arch] = {}
        for pt_tag in ("D1", "D2"):
            vals: dict[str, float] = {}
            for tier in ALL_TIERS:
                ak = f"{tier}__{arch}"
                if ak in arms:
                    for pt in arms[ak]["points"]:
                        if pt["point"] == pt_tag:
                            vals[tier] = float(pt["eval"]["val_bpb"])
            if len(vals) == 3:
                n_mono[arch][pt_tag] = {
                    "S1_5M": vals["S1_5M"],
                    "S2_25M": vals["S2_25M"],
                    "S3_85M": vals["S3_85M"],
                    "strict_monotone_5m_25m_85m": bool(
                        vals["S3_85M"] < vals["S2_25M"] < vals["S1_5M"]
                    ),
                }

    # D-scaling gap trajectory on S1_5M (Calcite - RoPE; negative means Calcite wins)
    d_traj: list[dict[str, Any]] = []
    kc5 = f"S1_5M__{ARCH_CALCITE}"
    kr5 = f"S1_5M__{ARCH_ROPE}"
    if kc5 in arms and kr5 in arms:
        for pc, pr in zip(arms[kc5]["points"], arms[kr5]["points"]):
            ec, er = pc["eval"], pr["eval"]
            dom_deltas = {
                dom: round(
                    float(ec["per_domain_bpb"].get(dom, 0.0))
                    - float(er["per_domain_bpb"].get(dom, 0.0)),
                    4,
                )
                for dom in ec["per_domain_bpb"]
            }
            d_traj.append(
                {
                    "point": pc["point"],
                    "total_steps": pc["total_steps"],
                    "bytes_seen_M": round(pc["bytes_seen"] / 1e6, 2),
                    "bytes_per_param": pc["bytes_per_param"],
                    "calcite_val": ec["val_bpb"],
                    "rope_val": er["val_bpb"],
                    "delta_val_cal_minus_rope": round(ec["val_bpb"] - er["val_bpb"], 4),
                    "calcite_ow6": ec["mean_openweb_bpb"],
                    "rope_ow6": er["mean_openweb_bpb"],
                    "delta_ow6": round(ec["mean_openweb_bpb"] - er["mean_openweb_bpb"], 4),
                    "calcite_l2048": ec["extrap_l2048"]["bpb_ood"],
                    "rope_l2048": er["extrap_l2048"]["bpb_ood"],
                    "delta_l2048": round(
                        ec["extrap_l2048"]["bpb_ood"] - er["extrap_l2048"]["bpb_ood"], 4
                    ),
                    "delta_per_domain": dom_deltas,
                }
            )

    return {
        "bit_identical_by_tier": digest_checks,
        "all_bit_identical": all_bit_identical,
        "n_monotonicity": n_mono,
        "s1_5m_d_trajectory_cal_minus_rope": d_traj,
        "skaling_fits": fits,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Phase R-2A: Calcite v7 Skaling L-shape + WSD Plateau Branching (5M->25M->85M)"
    )
    ap.add_argument("--smoke", action="store_true", help="Fast end-to-end smoke tracer")
    ap.add_argument("--resume", action="store_true", help="Resume from existing JSON")
    ap.add_argument("--only", type=str, default="", help="Comma filter on tier or tier__arch")
    ap.add_argument(
        "--lr-override",
        type=str,
        default="",
        help="Optional comma overrides `TIER=lr` (e.g. `S2_25M=1.5e-3,S3_85M=1.2e-3`)",
    )
    ap.add_argument("--out", type=Path, default=None, help="Optional custom output JSON path")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    lr_overrides: dict[str, float] = {}
    for item in args.lr_override.split(","):
        item = item.strip()
        if not item:
            continue
        k_t, v_lr = item.split("=", 1)
        k_t = k_t.strip()
        if k_t not in TIER_HYPERPARAMS:
            raise ValueError(f"Unknown tier in --lr-override: {k_t!r}")
        TIER_HYPERPARAMS[k_t]["base_lr"] = float(v_lr.strip())
        lr_overrides[k_t] = float(v_lr.strip())

    device = (
        ("cuda" if has_usable_cuda() else "cpu")
        if args.device == "auto"
        else str(args.device)
    )
    batch_size = 8 if args.smoke else 64
    seq_len = 128 if args.smoke else 512

    out_path = (
        args.out
        if args.out is not None
        else PHASE_R_OUT_DIR
        / (
            "smoke_phase_r2_skaling_lshape_wsd.json"
            if args.smoke
            else "phase_r2_skaling_lshape_wsd.json"
        )
    )
    only_tokens = {tok.strip() for tok in args.only.split(",") if tok.strip()}

    train_bin, val_bin = ensure_phase_k_corpus(ROOT_DIR / "data_cache")
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)
    tok = ByteBPETokenizer(merges=[])
    _, eval_wins, _, _, _ = build_eval_bundles(
        ROOT_DIR, tok, n_eval=4 if args.smoke else 24, seq_len=seq_len
    )

    payload: dict[str, Any] = {}
    if args.resume and out_path.is_file():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[resume] Loaded {len(payload.get('arms', {}))} completed arms from {out_path}", flush=True)

    arms: dict[str, Any] = payload.get("arms", {})
    t_all0 = time.perf_counter()

    meta: dict[str, Any] = {
        "phase": "Phase_R2A_Skaling_LShape_WSD",
        "protocol": "Skaling coupled law (arXiv:2608.07222v1) + WSD CPU-snapshot plateau branching",
        "tiers": list(ALL_TIERS),
        "archs": list(ALL_ARCHS),
        "seed": int(args.seed),
        "smoke": bool(args.smoke),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "batch_size": batch_size,
        "seq_len": seq_len,
        "val_eval_total_seqs": 8 if args.smoke else 384,
        "extrap_eval_total_seqs": 4 if args.smoke else 32,
        "lr_overrides": lr_overrides,
        "branches": SMOKE_BRANCHES if args.smoke else FULL_BRANCHES,
    }

    for tier in ALL_TIERS:
        for arch in ALL_ARCHS:
            ak = f"{tier}__{arch}"
            if only_tokens and (tier not in only_tokens and ak not in only_tokens and arch not in only_tokens):
                continue
            if args.resume and ak in arms:
                print(f"[resume] Skipping completed arm {ak}", flush=True)
                continue
            arm_res = run_single_arm(
                tier,
                arch,
                train_mm=train_mm,
                val_mm=val_mm,
                eval_wins=eval_wins,
                device=device,
                batch_size=batch_size,
                seq_len=seq_len,
                seed=int(args.seed),
                smoke=bool(args.smoke),
            )
            arms[ak] = arm_res
            summary = _build_analysis_summary(arms)
            meta["total_wall_s"] = round(time.perf_counter() - t_all0, 2)
            payload = {"meta": meta, "arms": arms, "analysis": summary}
            save_json_atomic(out_path, payload)

    summary = _build_analysis_summary(arms)
    meta["total_wall_s"] = round(time.perf_counter() - t_all0, 2)
    payload = {"meta": meta, "arms": arms, "analysis": summary}
    save_json_atomic(out_path, payload)

    assert summary["all_bit_identical"], (
        f"Bit-identity check failed across tiers: {summary['bit_identical_by_tier']}"
    )
    if args.smoke:
        for ak, a in arms.items():
            assert a["perf"]["restore_max_abs_diff"] == 0.0, (
                f"Plateau restore diff != 0.0 for {ak}: {a['perf']['restore_max_abs_diff']}"
            )

    print(f"\n=== [PHASE R-2A DONE] Saved {out_path} ({meta['total_wall_s']}s) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
