"""
Phase Z3 (`Calcite-Hybrid v1`) — Precise `UEBR+` Algebraic DAG Generator + `O(1)` Prefix-Cloned
`Factorized EBM` Trajectory Critic (`scripts/phase_z3/run_phase_z3_hybrid.py`).

Single-Axis Ablation Ladder (all evaluated on the EXACT SAME `UEBR+` Top-32 candidate pools,
`0` access to `e_cram` during neural training, `n_seeds = 2`, 10,000-iter `paired_perm_test`):
  - `H0_UEBR_Plus`             : Phase U+ champion (`U4_BayesSoftUnion_Lam1`)
  - `B0_Char3gram_StepOverlap` : 0-param character 3-gram overlap control
  - `B0_SlotCoverage_Heuristic`: 0-param slot-coverage + clean-int shortcut control (Stress trap!)
  - `B0_UEBR_Linear12_OOF`     : Phase U+ 12-feature linear reranker fit strictly on `cal (736)`
  - `H1_BagOfSteps_ByteOnly`   : Order-blind mean-pool over steps (NO `PureDP`, NO `E_causal`)
  - `H2_SingleEBM_ByteOnly`    : Causal `PureDP` + `SingleScalarEnergyHead` + `StopHead`
  - `H3_FactorizedEBM_ByteOnly`: Causal `PureDP` + `FactorizedEnergyHead` + `StopHead` (raw bytes)
  - `H4_FactorizedEBM_V7Ground`: `H3` + compositional `Calcite v7 2-bit LUT` slot/question grounding

Calibration & Stop-Crane Protocol:
  - Early stopping & checkpoint selection STRICTLY on `cal (736)`.
  - 1-parameter hybrid fusion `z(e_cram) + alpha * z(E_critic)` + `DualCert` calibrated strictly
    via 5-fold OOF on `cal (736)` (out-of-sample for BOTH `UEBR+` and the neural critic).
  - `Stop-Crane Gate` evaluated strictly on held-out `GSM8K BlindDev (737)` & `BlindDev-Stress (737)`.
  - Frozen transfer evaluation (`GSM8K Test 1,319`, `MultiArith-600`, `ASDiv-A 2,078`, `SVAMP-1000`,
    `Calc-MAWPS 520 / 507`) runs strictly AFTER `Stop-Crane` with zero tuning on transfer splits.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_z2.data_v2 import paired_perm_test  # noqa: E402
from scripts.phase_z2.run_z2_stage1_multidomain import atomic_save_json  # noqa: E402
from scripts.phase_z3.candidate_pools import (  # noqa: E402
    DEFAULT_UEBR_BUNDLE,
    MAX_DAG_STEPS,
    MAX_Q_SENTS,
    MAX_SLOTS,
    blend_uebr_and_critic,
    build_or_load_candidate_pool,
    compute_b0_control_scores,
    eval_scores_on_pool,
    fit_oof_fusion_alpha_and_cert,
    load_uebr_plus_bundle,
    pack_single_problem_tensors,
    zscore_cand_scores,
)
from scripts.phase_z3.hybrid_critic_core import (  # noqa: E402
    CalciteHybridCritic,
    CalciteHybridCriticConfig,
)


OUT_DIR = ROOT_DIR / "benchmarks" / "phase_z3_hybrid"


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _prepack_eval_pool(
    records: Sequence[dict[str, Any]],
    *,
    max_q_bytes: int = 160,
    max_step_bytes: int = 96,
) -> list[dict[str, torch.Tensor]]:
    """Pre-tensorize all evaluation problems ONCE on CPU so multi-seed eval is instantaneous."""
    packed: list[dict[str, torch.Tensor]] = []
    for rec in records:
        steps_list = [c["steps"] for c in rec["top_cands"]]
        packed.append(
            pack_single_problem_tensors(
                rec,
                steps_list,
                max_q_sents=MAX_Q_SENTS,
                max_q_bytes=max_q_bytes,
                max_steps=MAX_DAG_STEPS,
                max_step_bytes=max_step_bytes,
                max_slots=MAX_SLOTS,
                v7_d_model=int(rec["h_q"].shape[0]),
            )
        )
    return packed


def _prepack_train_items(
    train_records: Sequence[dict[str, Any]],
    *,
    max_q_bytes: int = 160,
    max_step_bytes: int = 96,
) -> list[dict[str, Any]]:
    """
    Pre-tensorize all `train_fit` problems with a genuine positive DAG (`train_pos_dag`, preferring
    `UEBR+`'s own `SameLeaves+Val` match to remove format shift) and length-balanced wrong negatives:
      - `same_len_negs`: wrong candidates with EXACT SAME step count `len(neg) == len(pos)` (>= 65%
        of batch negatives, mathematically killing the DAG-depth shortcut!).
      - `other_negs`: hardest top-K + random different-length wrong candidates (`|val - gt| > 1e-2`).
    """
    items: list[dict[str, Any]] = []
    for orig_idx, rec in enumerate(train_records):
        pos_dag = rec.get("train_pos_dag") or rec.get("gt_dag", ())
        if not pos_dag:
            continue
        gt = float(rec["gt"])
        pos_len = len(pos_dag)
        seen: set[tuple[tuple[int, int, int], ...]] = {tuple(pos_dag)}

        sl_clean: list[tuple[tuple[int, int, int], ...]] = []
        for c in rec.get("same_len_neg_cands", []):
            if abs(float(c["val"]) - gt) <= 1e-2:
                continue
            t_st = tuple(c["steps"])
            if t_st not in seen:
                seen.add(t_st)
                sl_clean.append(t_st)

        # Split different-length wrongs into strictly shorter vs strictly longer so E[len(neg)] == len(pos)!
        sh_clean: list[tuple[tuple[int, int, int], ...]] = []
        lg_clean: list[tuple[tuple[int, int, int], ...]] = []
        for c in list(rec["top_cands"]) + list(rec.get("rand_neg_cands", [])):
            if abs(float(c["val"]) - gt) <= 1e-2:
                continue
            t_st = tuple(c["steps"])
            if t_st in seen:
                continue
            seen.add(t_st)
            if len(t_st) == pos_len:
                sl_clean.append(t_st)
            elif len(t_st) < pos_len:
                sh_clean.append(t_st)
            else:
                lg_clean.append(t_st)

        if len(sl_clean) + len(sh_clean) + len(lg_clean) < 2:
            continue

        all_steps = [tuple(pos_dag)] + sl_clean + sh_clean + lg_clean
        pt = pack_single_problem_tensors(
            rec,
            all_steps,
            max_q_sents=MAX_Q_SENTS,
            max_q_bytes=max_q_bytes,
            max_steps=MAX_DAG_STEPS,
            max_step_bytes=max_step_bytes,
            max_slots=MAX_SLOTS,
            v7_d_model=int(rec["h_q"].shape[0]),
        )
        items.append(
            {
                "orig_idx": orig_idx,
                "n_same_len": len(sl_clean),
                "n_shorter": len(sh_clean),
                "n_longer": len(lg_clean),
                "tensors": pt,
            }
        )
    return items


def _collate_train_batch(
    train_items: Sequence[dict[str, Any]],
    batch_indices: Sequence[int],
    k_cands: int,
    rng: random.Random,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Assemble `(B, K_cands)` batch with index 0 = positive DAG + length-balanced negatives."""
    B = len(batch_indices)
    t0 = train_items[batch_indices[0]]["tensors"]
    M_q, L_q = t0["q_bytes"].shape
    S, L_s = t0["step_bytes"].shape[1], t0["step_bytes"].shape[2]
    N_sl, D_sl2 = t0["v7_slot_vecs"].shape
    D_q = t0["v7_hq"].shape[0]
    N_nf = t0["step_num_feats"].shape[-1]

    q_bytes = torch.zeros((B, M_q, L_q), dtype=torch.long)
    q_mask = torch.zeros((B, M_q), dtype=torch.bool)
    step_bytes = torch.zeros((B, k_cands, S, L_s), dtype=torch.long)
    step_mask = torch.zeros((B, k_cands, S), dtype=torch.bool)
    cand_mask = torch.zeros((B, k_cands), dtype=torch.bool)
    step_ops = torch.zeros((B, k_cands, S), dtype=torch.long)
    step_a = torch.zeros((B, k_cands, S), dtype=torch.long)
    step_b = torch.zeros((B, k_cands, S), dtype=torch.long)
    step_num_feats = torch.zeros((B, k_cands, S, N_nf), dtype=torch.float32)
    v7_hq = torch.zeros((B, D_q), dtype=torch.float32)
    v7_slot_vecs = torch.zeros((B, N_sl, D_sl2), dtype=torch.float32)

    n_neg_need = k_cands - 1
    for b_i, idx in enumerate(batch_indices):
        item = train_items[idx]
        pt = item["tensors"]
        q_bytes[b_i] = pt["q_bytes"]
        q_mask[b_i] = pt["q_mask"]
        v7_hq[b_i] = pt["v7_hq"]
        v7_slot_vecs[b_i] = pt["v7_slot_vecs"]

        n_sl = int(item["n_same_len"])
        n_sh = int(item["n_shorter"])
        n_lg = int(item["n_longer"])
        sl_ids = list(range(1, 1 + n_sl))
        sh_ids = list(range(1 + n_sl, 1 + n_sl + n_sh))
        lg_ids = list(range(1 + n_sl + n_sh, 1 + n_sl + n_sh + n_lg))

        # 75% same-length + symmetric pairs of (shorter, longer) so E[len(neg)] == len(pos)!
        want_sl = min(len(sl_ids), max(1, int(round(0.75 * n_neg_need))))
        rem_diff = n_neg_need - want_sl
        n_pair = min(rem_diff // 2, len(sh_ids), len(lg_ids))
        want_sh = n_pair
        want_lg = n_pair
        rem = n_neg_need - (want_sl + want_sh + want_lg)
        if rem > 0 and len(sl_ids) > want_sl:
            add_sl = min(rem, len(sl_ids) - want_sl)
            want_sl += add_sl
            rem -= add_sl
        if rem > 0 and len(lg_ids) > want_lg:
            add_lg = min(rem, len(lg_ids) - want_lg)
            want_lg += add_lg
            rem -= add_lg
        if rem > 0 and len(sh_ids) > want_sh:
            want_sh += min(rem, len(sh_ids) - want_sh)

        picked_negs = (
            (rng.sample(sl_ids, want_sl) if want_sl > 0 else [])
            + (rng.sample(sh_ids, want_sh) if want_sh > 0 else [])
            + (rng.sample(lg_ids, want_lg) if want_lg > 0 else [])
        )
        sel = [0] + picked_negs
        n_sel = len(sel)
        sel_t = torch.tensor(sel, dtype=torch.long)
        cand_mask[b_i, :n_sel] = True
        step_bytes[b_i, :n_sel] = pt["step_bytes"].index_select(0, sel_t)
        step_mask[b_i, :n_sel] = pt["step_mask"].index_select(0, sel_t)
        step_ops[b_i, :n_sel] = pt["step_ops"].index_select(0, sel_t)
        step_a[b_i, :n_sel] = pt["step_a"].index_select(0, sel_t)
        step_b[b_i, :n_sel] = pt["step_b"].index_select(0, sel_t)
        step_num_feats[b_i, :n_sel] = pt["step_num_feats"].index_select(0, sel_t)

    return {
        "q_bytes": q_bytes.to(device, non_blocking=True),
        "q_mask": q_mask.to(device, non_blocking=True),
        "step_bytes": step_bytes.to(device, non_blocking=True),
        "step_mask": step_mask.to(device, non_blocking=True),
        "cand_mask": cand_mask.to(device, non_blocking=True),
        "step_ops": step_ops.to(device, non_blocking=True),
        "step_a": step_a.to(device, non_blocking=True),
        "step_b": step_b.to(device, non_blocking=True),
        "step_num_feats": step_num_feats.to(device, non_blocking=True),
        "v7_hq": v7_hq.to(device, non_blocking=True),
        "v7_slot_vecs": v7_slot_vecs.to(device, non_blocking=True),
    }


@torch.no_grad()
def score_packed_pool_o1(
    model: CalciteHybridCritic,
    packed_pool: Sequence[dict[str, torch.Tensor]],
    device: torch.device,
    *,
    batch_size: int = 16,
    audit_o1_n: int = 16,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """
    Fast vectorized batched evaluation (`score_candidates_batch`, proven `< 1e-10` FP64 identical
    to `score_problem_candidates_o1` in `test_z3_2`), plus a dedicated `O(1)` prefix-cloned
    state/latency audit on up to `audit_o1_n` items.
    """
    model.eval()
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    n = len(packed_pool)
    scores: list[np.ndarray] = [np.zeros((0,), dtype=np.float64) for _ in range(n)]
    non_empty = [i for i, pt in enumerate(packed_pool) if int(pt["step_bytes"].size(0)) > 0]

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for b0 in range(0, len(non_empty), batch_size):
        b_idxs = non_empty[b0 : b0 + batch_size]
        B = len(b_idxs)
        pt0 = packed_pool[b_idxs[0]]
        S, L_s = pt0["step_bytes"].shape[1], pt0["step_bytes"].shape[2]
        N_nf = pt0["step_num_feats"].shape[-1]
        max_k = max(int(packed_pool[i]["step_bytes"].size(0)) for i in b_idxs)

        qb = torch.stack([packed_pool[i]["q_bytes"] for i in b_idxs], dim=0).to(device, non_blocking=True)
        qm = torch.stack([packed_pool[i]["q_mask"] for i in b_idxs], dim=0).to(device, non_blocking=True)
        sb = torch.zeros((B, max_k, S, L_s), dtype=torch.long)
        sm = torch.zeros((B, max_k, S), dtype=torch.bool)
        ks: list[int] = []
        for r_i, i in enumerate(b_idxs):
            k_i = int(packed_pool[i]["step_bytes"].size(0))
            ks.append(k_i)
            sb[r_i, :k_i] = packed_pool[i]["step_bytes"]
            sm[r_i, :k_i] = packed_pool[i]["step_mask"]
        sb = sb.to(device, non_blocking=True)
        sm = sm.to(device, non_blocking=True)

        if model.cfg.use_v7_grounding:
            s_ops = torch.zeros((B, max_k, S), dtype=torch.long)
            s_a = torch.zeros((B, max_k, S), dtype=torch.long)
            s_b = torch.zeros((B, max_k, S), dtype=torch.long)
            s_nf = torch.zeros((B, max_k, S, N_nf), dtype=torch.float32)
            for r_i, i in enumerate(b_idxs):
                k_i = ks[r_i]
                s_ops[r_i, :k_i] = packed_pool[i]["step_ops"]
                s_a[r_i, :k_i] = packed_pool[i]["step_a"]
                s_b[r_i, :k_i] = packed_pool[i]["step_b"]
                s_nf[r_i, :k_i] = packed_pool[i]["step_num_feats"]
            s_ops = s_ops.to(device, non_blocking=True)
            s_a = s_a.to(device, non_blocking=True)
            s_b = s_b.to(device, non_blocking=True)
            s_nf = s_nf.to(device, non_blocking=True)
            hq = torch.stack([packed_pool[i]["v7_hq"] for i in b_idxs], dim=0).to(device, non_blocking=True)
            slv = torch.stack([packed_pool[i]["v7_slot_vecs"] for i in b_idxs], dim=0).to(device, non_blocking=True)
        else:
            s_ops = s_a = s_b = s_nf = hq = slv = None

        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model.score_candidates_batch(
                qb, qm, sb, sm,
                step_ops=s_ops, step_a=s_a, step_b=s_b,
                step_num_feats=s_nf, v7_hq=hq, v7_slot_vecs=slv,
            )
        e_np = out["e_total"].float().cpu().numpy().astype(np.float64)
        for r_i, i in enumerate(b_idxs):
            scores[i] = e_np[r_i, : ks[r_i]].copy()

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    # Dedicated true single-problem O(1) prefix-clone timing & runtime state audit
    state_kb = model.state_kb_per_branch(dtype_bytes=2)
    o1_audit_idxs = non_empty[: max(0, min(int(audit_o1_n), len(non_empty)))]
    o1_dt = 0.0
    if o1_audit_idxs:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t_o1 = time.perf_counter()
        for a_idx in o1_audit_idxs:
            pt = packed_pool[a_idx]
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                r_o1 = model.score_problem_candidates_o1(
                    pt["q_bytes"].to(device), pt["q_mask"].to(device),
                    pt["step_bytes"].to(device), pt["step_mask"].to(device),
                    step_ops_k=pt["step_ops"].to(device) if model.cfg.use_v7_grounding else None,
                    step_a_k=pt["step_a"].to(device) if model.cfg.use_v7_grounding else None,
                    step_b_k=pt["step_b"].to(device) if model.cfg.use_v7_grounding else None,
                    step_num_feats_k=pt["step_num_feats"].to(device) if model.cfg.use_v7_grounding else None,
                    v7_hq_1=pt["v7_hq"].to(device) if model.cfg.use_v7_grounding else None,
                    v7_slot_vecs_1=pt["v7_slot_vecs"].to(device) if model.cfg.use_v7_grounding else None,
                )
            state_kb = float(r_o1["state_kb_per_branch"])
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        o1_dt = time.perf_counter() - t_o1

    meta = {
        "n_probs": n,
        "total_sec": round(dt, 3),
        "batched_ms_per_prob": round(1000.0 * dt / max(1, n), 3),
        "ms_per_prob": round(1000.0 * dt / max(1, n), 3),
        "o1_single_ms_per_prob": round(1000.0 * o1_dt / max(1, len(o1_audit_idxs)), 3) if o1_audit_idxs else 0.0,
        "o1_audit_n": len(o1_audit_idxs),
        "state_kb_per_branch": round(state_kb, 2),
    }
    return scores, meta


def train_critic_arm(
    arm_name: str,
    cfg: CalciteHybridCriticConfig,
    train_items: Sequence[dict[str, Any]],
    cal_records: Sequence[dict[str, Any]],
    cal_packed: Sequence[dict[str, torch.Tensor]],
    cal_uebr_scores: Sequence[np.ndarray],
    batch_schedule: Sequence[list[int]],
    device: torch.device,
    *,
    seed: int,
    k_cands: int = 24,
    base_lr: float = 5e-4,
    weight_decay: float = 0.03,
    eval_every: int = 175,
) -> tuple[CalciteHybridCritic, dict[str, Any]]:
    _set_seeds(seed)
    model = CalciteHybridCritic(cfg).to(device)
    model.set_fast_kernels(False)  # T <= 13: eager PyTorch is fastest & zero compile overhead

    opt = MuonAdamWHybrid(
        model,
        base_lr=float(base_lr),
        muon_lr_mult=3.0,
        weight_decay=float(weight_decay),
        device=device.type,
        ns_schedule="polar4",
    )
    steps = len(batch_schedule)
    sched = WSDLRSchedule(
        base_lr=float(base_lr),
        min_lr=float(base_lr) * 0.08,
        total_steps=steps,
        warmup_steps=max(4, int(round(0.08 * steps))),
        decay_steps=max(4, int(round(0.30 * steps))),
        decay_mode="cosine",
    )

    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    rng_neg = random.Random(seed + 777)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_cal_score = -1.0
    best_step = steps
    best_state: dict[str, torch.Tensor] | None = None
    cal_curve: dict[str, Any] = {}
    nan_count = 0
    step1_digest = ""
    last_digest = ""
    final_metrics: dict[str, float] = {}
    t0 = time.perf_counter()

    for st_i, b_idxs in enumerate(batch_schedule, start=1):
        model.train()
        sched.apply(opt, st_i)
        dig = hashlib.blake2b(
            np.asarray(b_idxs, dtype=np.int32).tobytes(), digest_size=8
        ).hexdigest()
        if st_i == 1:
            step1_digest = dig
        last_digest = dig

        batch = _collate_train_batch(train_items, b_idxs, k_cands=k_cands, rng=rng_neg, device=device)
        opt.zero_grad()
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, metrics = model.compute_training_loss(
                batch["q_bytes"],
                batch["q_mask"],
                batch["step_bytes"],
                batch["step_mask"],
                batch["cand_mask"],
                step_ops=batch["step_ops"],
                step_a=batch["step_a"],
                step_b=batch["step_b"],
                step_num_feats=batch["step_num_feats"],
                v7_hq=batch["v7_hq"],
                v7_slot_vecs=batch["v7_slot_vecs"],
            )
        if not torch.isfinite(loss):
            nan_count += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        final_metrics = metrics

        if (st_i % eval_every == 0) or (st_i == steps):
            cal_sc, _ = score_packed_pool_o1(model, cal_packed, device)
            cal_pure_ev, _, _ = eval_scores_on_pool(cal_records, cal_sc)
            cal_fus = fit_oof_fusion_alpha_and_cert(cal_records, cal_uebr_scores, cal_sc)
            # Select best checkpoint strictly on `cal (736)`: combine pure + OOF fusion pass@1
            sel_metric = 0.5 * float(cal_pure_ev["pass1_pct"]) + 0.5 * float(cal_fus["cal_oof_pass1_pct"])
            cal_curve[f"step_{st_i}"] = {
                "loss_list": round(metrics["loss_list"], 4),
                "train_top1": round(metrics["train_top1"], 4),
                "cal_pure_pass1_pct": cal_pure_ev["pass1_pct"],
                "cal_oof_hybrid_pass1_pct": cal_fus["cal_oof_pass1_pct"],
                "cal_best_alpha": cal_fus["best_alpha"],
            }
            print(
                f"  [{arm_name:26s} s={seed}] st {st_i:3d}/{steps} | loss={metrics['loss_list']:.3f} "
                f"| trTop1={100*metrics['train_top1']:4.1f}% | calPure={cal_pure_ev['pass1_pct']:5.2f}% "
                f"| calHybridOOF={cal_fus['cal_oof_pass1_pct']:5.2f}% (a={cal_fus['best_alpha']})",
                flush=True,
            )
            if sel_metric > best_cal_score:
                best_cal_score = sel_metric
                best_step = st_i
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    model.eval()
    dt = time.perf_counter() - t0
    peak_mb = round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0.0

    meta = {
        "arm": arm_name,
        "seed": int(seed),
        "n_params": int(model.count_params()),
        "state_kb_bf16": model.state_kb_per_branch(dtype_bytes=2),
        "steps": int(steps),
        "selected_step_on_cal": int(best_step),
        "train_sec": round(dt, 2),
        "ms_per_step": round(1000.0 * dt / max(1, steps), 2),
        "peak_vram_mb": peak_mb,
        "nan_count": int(nan_count),
        "step1_digest": step1_digest,
        "last_digest": last_digest,
        "final_train_metrics": {k: round(float(v), 4) for k, v in final_metrics.items()},
        "cal_curve": cal_curve,
    }
    return model, meta


def main() -> None:
    p = argparse.ArgumentParser(description="Phase Z3 (`Calcite-Hybrid v1`) Multi-Seed Tournament & Transfer Runner.")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--stage", choices=("pools", "train", "all"), default="all")
    p.add_argument("--top-k", type=int, default=32)
    p.add_argument("--steps", type=int, default=700)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--k-train", type=int, default=24)
    p.add_argument("--seeds", type=str, default="2026,2027")
    p.add_argument("--force-rebuild-pools", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu")
    smoke = bool(args.smoke)
    seeds = [2026] if smoke else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    steps = 16 if smoke else int(args.steps)
    bs = 8 if smoke else int(args.batch_size)
    k_tr = 12 if smoke else int(args.k_train)
    eval_every = 8 if smoke else max(100, steps // 4)
    top_k = 16 if smoke else int(args.top_k)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / ("smoke_phase_z3_hybrid.json" if smoke else "phase_z3_hybrid_critic.json")
    winner_ckpt = OUT_DIR / ("smoke_winner_critic.pt" if smoke else "winner_hybrid_critic.pt")

    print(
        f"=== [Phase Z3 | Calcite-Hybrid v1] smoke={smoke} | stage={args.stage} | "
        f"device={device} | top_k={top_k} | steps={steps} | seeds={seeds} ===",
        flush=True,
    )

    ext, solver, bundle_meta = load_uebr_plus_bundle(DEFAULT_UEBR_BUNDLE, device=device.type)

    # Step 1: Build or load core `UEBR+` Top-K candidate pools (train_fit, cal, blind_dev, blind_dev_stress)
    print("\n--- Step 1: Building / Loading Core UEBR+ Candidate Pools ---", flush=True)
    lim_tr = 128 if smoke else None
    lim_ev = 48 if smoke else None
    pool_tr = build_or_load_candidate_pool(
        "train_fit", ext, solver, top_k=top_k, max_items=lim_tr, force_rebuild=args.force_rebuild_pools
    )
    pool_cal = build_or_load_candidate_pool(
        "cal", ext, solver, top_k=top_k, max_items=lim_ev, force_rebuild=args.force_rebuild_pools
    )
    pool_dev = build_or_load_candidate_pool(
        "blind_dev", ext, solver, top_k=top_k, max_items=lim_ev, force_rebuild=args.force_rebuild_pools
    )
    pool_str = build_or_load_candidate_pool(
        "blind_dev_stress", ext, solver, top_k=top_k, max_items=lim_ev, force_rebuild=args.force_rebuild_pools
    )
    print(
        f"  Pools ready: tr={pool_tr['n_items']} (compiled={pool_tr['n_compiled_gt_dag']}, TopK={pool_tr['topk_val_oracle_pct']}%) | "
        f"cal={pool_cal['n_items']} | dev={pool_dev['n_items']} (UEBR+={pool_dev['uebr_plus_pass1_pct']}%, TopK={pool_dev['topk_val_oracle_pct']}%) | "
        f"stress={pool_str['n_items']} (UEBR+={pool_str['uebr_plus_pass1_pct']}%, TopK={pool_str['topk_val_oracle_pct']}%)",
        flush=True,
    )
    if args.stage == "pools":
        print("[Phase Z3] Core pools built & cached. Exiting (--stage pools).", flush=True)
        return

    # Release UEBR solver GPU memory during critic training
    del solver
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Step 2: Evaluate H0 & B0 Anti-Cheat Controls on `BlindDev` and `BlindDev-Stress`
    print("\n--- Step 2: Evaluating H0_UEBR_Plus & Anti-Cheat B0 Controls ---", flush=True)
    cal_b0 = compute_b0_control_scores(pool_cal["records"])
    dev_b0 = compute_b0_control_scores(pool_dev["records"], cal_records=pool_cal["records"])
    str_b0 = compute_b0_control_scores(pool_str["records"], cal_records=pool_cal["records"])

    # Calibrate H0_UEBR_Plus DualCert strictly on `cal` using exact same margin protocol
    h0_cal_cert = fit_oof_fusion_alpha_and_cert(
        pool_cal["records"], cal_b0["H0_UEBR_Plus"], cal_b0["H0_UEBR_Plus"], alpha_grid=(0.0,)
    )
    controls_out: dict[str, Any] = {}
    h0_dev_p1: list[float] = []
    h0_str_p1: list[float] = []
    for cname in dev_b0:
        d_sc = [zscore_cand_scores(x) for x in dev_b0[cname]] if cname == "H0_UEBR_Plus" else dev_b0[cname]
        s_sc = [zscore_cand_scores(x) for x in str_b0[cname]] if cname == "H0_UEBR_Plus" else str_b0[cname]
        d_ev, d_p1, _ = eval_scores_on_pool(
            pool_dev["records"],
            d_sc,
            theta_epi=h0_cal_cert["theta_epi"] if cname == "H0_UEBR_Plus" else None,
            tau_margin=h0_cal_cert["tau_margin"] if cname == "H0_UEBR_Plus" else None,
        )
        s_ev, s_p1, _ = eval_scores_on_pool(
            pool_str["records"],
            s_sc,
            theta_epi=h0_cal_cert["theta_epi"] if cname == "H0_UEBR_Plus" else None,
            tau_margin=h0_cal_cert["tau_margin"] if cname == "H0_UEBR_Plus" else None,
        )
        controls_out[cname] = {"blind_dev": d_ev, "blind_dev_stress": s_ev}
        if cname == "H0_UEBR_Plus":
            h0_dev_p1, h0_str_p1 = d_p1, s_p1
        print(
            f"  [CTRL {cname:26s}] BD={d_ev['pass1_pct']:5.2f}% (SL={d_ev['same_leaves_val_pct']}, le3={d_ev['le3_slots']['pass1_pct']:.1f}%) | "
            f"Stress={s_ev['pass1_pct']:5.2f}% (SL={s_ev['same_leaves_val_pct']})",
            flush=True,
        )

    # Pre-tensorize train & eval splits ONCE on CPU
    print("\n--- Step 3: Pre-Tensorizing Train & Eval Pools ---", flush=True)
    t_pk = time.perf_counter()
    train_items = _prepack_train_items(pool_tr["records"])
    cal_packed = _prepack_eval_pool(pool_cal["records"])
    dev_packed = _prepack_eval_pool(pool_dev["records"])
    str_packed = _prepack_eval_pool(pool_str["records"])
    print(
        f"  Pre-packed {len(train_items)} exact-DAG train items + cal/dev/stress in {time.perf_counter()-t_pk:.1f}s",
        flush=True,
    )

    v7_dim = int(pool_tr["records"][0]["h_q"].shape[0])
    arm_specs: list[tuple[str, CalciteHybridCriticConfig]] = [
        ("H1_BagOfSteps_ByteOnly", CalciteHybridCriticConfig(mode="bag_of_steps", use_v7_grounding=False, v7_d_model=v7_dim)),
        ("H2_SingleEBM_ByteOnly", CalciteHybridCriticConfig(mode="single_ebm", use_v7_grounding=False, v7_d_model=v7_dim)),
        ("H3_FactorizedEBM_ByteOnly", CalciteHybridCriticConfig(mode="factorized_ebm", use_v7_grounding=False, v7_d_model=v7_dim)),
        ("H4_FactorizedEBM_V7Ground", CalciteHybridCriticConfig(mode="factorized_ebm", use_v7_grounding=True, v7_d_model=v7_dim)),
    ]

    results: dict[str, Any] = {
        "phase": "Phase Z3 (`Calcite-Hybrid v1`: Calcite v7 + UEBR+ + O(1) Factorized EBM Critic)",
        "smoke": smoke,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "protocol": {
            "top_k": top_k,
            "steps": steps,
            "batch_size": bs,
            "k_train": k_tr,
            "seeds": seeds,
            "bptt_steps": 0,
            "n_compiled_train_items": len(train_items),
            "uebr_bundle_meta": bundle_meta,
        },
        "pool_summary": {
            "train_fit": {k: pool_tr[k] for k in ("n_items", "n_compiled_gt_dag", "uebr_plus_pass1_pct", "topk_val_oracle_pct")},
            "cal": {k: pool_cal[k] for k in ("n_items", "n_compiled_gt_dag", "uebr_plus_pass1_pct", "topk_val_oracle_pct")},
            "blind_dev": {k: pool_dev[k] for k in ("n_items", "n_compiled_gt_dag", "uebr_plus_pass1_pct", "topk_val_oracle_pct")},
            "blind_dev_stress": {k: pool_str[k] for k in ("n_items", "n_compiled_gt_dag", "uebr_plus_pass1_pct", "topk_val_oracle_pct")},
        },
        "controls": controls_out,
        "arms": {},
        "cross_arm_perm_tests": {},
        "stop_crane": {},
        "frozen_transfer_splits": {},
    }

    best_winner_score = -1.0
    winner_info: dict[str, Any] = {}
    winner_model_cpu: dict[str, torch.Tensor] | None = None
    winner_cfg: CalciteHybridCriticConfig | None = None
    seed0_dev_pure_p1: dict[str, list[float]] = {}
    seed0_dev_hyb_p1: dict[str, list[float]] = {}
    seed0_str_hyb_p1: dict[str, list[float]] = {}

    for arm_name, cfg in arm_specs:
        arm_seed_runs: list[dict[str, Any]] = []
        for seed in seeds:
            # Build bit-identical batch schedule for this seed across all arms
            rng_sch = random.Random(seed + 1000)
            n_tr = len(train_items)
            schedule = [
                [rng_sch.randrange(n_tr) for _ in range(bs)]
                for _ in range(steps)
            ]
            print(f"\n--- Training {arm_name} (seed={seed}) ---", flush=True)
            model, tr_meta = train_critic_arm(
                arm_name,
                copy.deepcopy(cfg),
                train_items,
                pool_cal["records"],
                cal_packed,
                cal_b0["H0_UEBR_Plus"],
                schedule,
                device,
                seed=seed,
                k_cands=k_tr,
                eval_every=eval_every,
            )

            # Evaluate Pure Neural Critic & Cal-OOF Hybrid Fusion via true O(1) prefix cloning
            cal_sc, _ = score_packed_pool_o1(model, cal_packed, device)
            cal_cal = fit_oof_fusion_alpha_and_cert(pool_cal["records"], cal_b0["H0_UEBR_Plus"], cal_sc)
            alpha = float(cal_cal["best_alpha"])
            theta_e = float(cal_cal["theta_epi"])
            tau_m = float(cal_cal["tau_margin"])

            dev_sc, dev_lat = score_packed_pool_o1(model, dev_packed, device)
            str_sc, str_lat = score_packed_pool_o1(model, str_packed, device)

            dev_pure_ev, dev_pure_p1, _ = eval_scores_on_pool(pool_dev["records"], dev_sc)
            str_pure_ev, str_pure_p1, _ = eval_scores_on_pool(pool_str["records"], str_sc)

            dev_hyb_sc = blend_uebr_and_critic(dev_b0["H0_UEBR_Plus"], dev_sc, alpha)
            str_hyb_sc = blend_uebr_and_critic(str_b0["H0_UEBR_Plus"], str_sc, alpha)
            dev_hyb_ev, dev_hyb_p1, _ = eval_scores_on_pool(
                pool_dev["records"], dev_hyb_sc, theta_epi=theta_e, tau_margin=tau_m
            )
            str_hyb_ev, str_hyb_p1, _ = eval_scores_on_pool(
                pool_str["records"], str_hyb_sc, theta_epi=theta_e, tau_margin=tau_m
            )

            perm_tests = {
                "pure_vs_H0_blind_dev": paired_perm_test(h0_dev_p1, dev_pure_p1, seed=seed + 1),
                "pure_vs_H0_stress": paired_perm_test(h0_str_p1, str_pure_p1, seed=seed + 2),
                "hybrid_vs_H0_blind_dev": paired_perm_test(h0_dev_p1, dev_hyb_p1, seed=seed + 3),
                "hybrid_vs_H0_stress": paired_perm_test(h0_str_p1, str_hyb_p1, seed=seed + 4),
            }

            if seed == seeds[0]:
                seed0_dev_pure_p1[arm_name] = dev_pure_p1
                seed0_dev_hyb_p1[arm_name] = dev_hyb_p1
                seed0_str_hyb_p1[arm_name] = str_hyb_p1

            run_rec = {
                "seed": seed,
                "train": tr_meta,
                "cal_oof_fusion": cal_cal,
                "o1_latency": {"blind_dev": dev_lat, "blind_dev_stress": str_lat},
                "pure_neural": {"blind_dev": dev_pure_ev, "blind_dev_stress": str_pure_ev},
                "hybrid_fusion": {"blind_dev": dev_hyb_ev, "blind_dev_stress": str_hyb_ev},
                "perm_tests_vs_H0": perm_tests,
            }
            arm_seed_runs.append(run_rec)
            print(
                f"  [RES {arm_name:26s} s={seed}] Pure BD={dev_pure_ev['pass1_pct']:5.2f}% Str={str_pure_ev['pass1_pct']:5.2f}% | "
                f"Hybrid(a={alpha}) BD={dev_hyb_ev['pass1_pct']:5.2f}% (SL={dev_hyb_ev['same_leaves_val_pct']}, p={perm_tests['hybrid_vs_H0_blind_dev']['p_value']:.4f}) "
                f"Str={str_hyb_ev['pass1_pct']:5.2f}% (p={perm_tests['hybrid_vs_H0_stress']['p_value']:.4f}) | "
                f"O(1)={dev_lat['ms_per_prob']:.2f} ms/prob ({dev_lat['state_kb_per_branch']} KB)",
                flush=True,
            )

            # Track best single model strictly by `cal_oof_pass1_pct` (ZERO peeking at BlindDev/Stress!)
            cal_rank_key = float(cal_cal["cal_oof_pass1_pct"])
            if cal_rank_key > best_winner_score:
                best_winner_score = cal_rank_key
                winner_info = {
                    "arm_name": arm_name,
                    "seed": seed,
                    "alpha": alpha,
                    "theta_epi": theta_e,
                    "tau_margin": tau_m,
                    "cal_oof_pass1_pct": cal_cal["cal_oof_pass1_pct"],
                    "blind_dev_hybrid_pass1_pct": dev_hyb_ev["pass1_pct"],
                    "blind_dev_stress_hybrid_pass1_pct": str_hyb_ev["pass1_pct"],
                    "blind_dev_pure_pass1_pct": dev_pure_ev["pass1_pct"],
                    "blind_dev_stress_pure_pass1_pct": str_pure_ev["pass1_pct"],
                    "perm_bd_vs_h0": perm_tests["hybrid_vs_H0_blind_dev"],
                    "perm_str_vs_h0": perm_tests["hybrid_vs_H0_stress"],
                }
                winner_cfg = copy.deepcopy(cfg)
                winner_model_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Multi-seed summary (`mean +/- 2*sigma`)
        def _mean_2sig(vals: Sequence[float]) -> dict[str, float]:
            arr = np.asarray(vals, dtype=np.float64)
            sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            return {"mean": round(float(arr.mean()), 2), "two_sigma": round(2.0 * sd, 2)}

        results["arms"][arm_name] = {
            "runs": arm_seed_runs,
            "summary": {
                "pure_bd_pass1": _mean_2sig([r["pure_neural"]["blind_dev"]["pass1_pct"] for r in arm_seed_runs]),
                "pure_str_pass1": _mean_2sig([r["pure_neural"]["blind_dev_stress"]["pass1_pct"] for r in arm_seed_runs]),
                "hybrid_bd_pass1": _mean_2sig([r["hybrid_fusion"]["blind_dev"]["pass1_pct"] for r in arm_seed_runs]),
                "hybrid_str_pass1": _mean_2sig([r["hybrid_fusion"]["blind_dev_stress"]["pass1_pct"] for r in arm_seed_runs]),
                "hybrid_bd_same_leaves": _mean_2sig([float(r["hybrid_fusion"]["blind_dev"]["same_leaves_val_pct"] or 0.0) for r in arm_seed_runs]),
                "hybrid_bd_cert_prec": _mean_2sig([float(r["hybrid_fusion"]["blind_dev"].get("cert_prec_pct", 0.0)) for r in arm_seed_runs]),
            },
        }
        atomic_save_json(out_json, results)

    # Single-axis cross-arm paired permutation tests (seed[0])
    for a_n, b_n in (
        ("H1_BagOfSteps_ByteOnly", "H3_FactorizedEBM_ByteOnly"),
        ("H2_SingleEBM_ByteOnly", "H3_FactorizedEBM_ByteOnly"),
        ("H3_FactorizedEBM_ByteOnly", "H4_FactorizedEBM_V7Ground"),
    ):
        if a_n in seed0_dev_pure_p1 and b_n in seed0_dev_pure_p1:
            results["cross_arm_perm_tests"][f"{b_n}_vs_{a_n}"] = {
                "pure_blind_dev": paired_perm_test(seed0_dev_pure_p1[a_n], seed0_dev_pure_p1[b_n], seed=3001),
                "hybrid_blind_dev": paired_perm_test(seed0_dev_hyb_p1[a_n], seed0_dev_hyb_p1[b_n], seed=3002),
                "hybrid_stress": paired_perm_test(seed0_str_hyb_p1[a_n], seed0_str_hyb_p1[b_n], seed=3003),
            }

    # Stop-Crane Gate strictly on BlindDev & BlindDev-Stress
    h0_bd = float(controls_out["H0_UEBR_Plus"]["blind_dev"]["pass1_pct"])
    h0_st = float(controls_out["H0_UEBR_Plus"]["blind_dev_stress"]["pass1_pct"])
    w_bd = float(winner_info.get("blind_dev_hybrid_pass1_pct", 0.0))
    w_st = float(winner_info.get("blind_dev_stress_hybrid_pass1_pct", 0.0))
    p_bd = float(winner_info.get("perm_bd_vs_h0", {}).get("p_value", 1.0))
    p_st = float(winner_info.get("perm_str_vs_h0", {}).get("p_value", 1.0))
    stop_crane_passed = bool(
        (w_bd > h0_bd and p_bd < 0.05) and (w_st >= h0_st - 0.5)
    )
    results["stop_crane"] = {
        "winner": winner_info,
        "h0_blind_dev_pass1_pct": h0_bd,
        "h0_stress_pass1_pct": h0_st,
        "passed": stop_crane_passed,
        "criterion": "Cal-selected winner beats H0_UEBR_Plus on BlindDev (perm p < 0.05) with non-degrading Stress (>= H0 - 0.5 pp)",
    }
    print(
        f"\n=== [Stop-Crane Gate] winner={winner_info.get('arm_name')} (s={winner_info.get('seed')}, a={winner_info.get('alpha')}) | "
        f"BD: {h0_bd:.2f}% -> {w_bd:.2f}% (p={p_bd:.4f}) | Stress: {h0_st:.2f}% -> {w_st:.2f}% (p={p_st:.4f}) "
        f"-> {'PASSED' if stop_crane_passed else 'FAILED'} ===",
        flush=True,
    )

    if winner_model_cpu is not None and winner_cfg is not None:
        torch.save(
            {
                "cfg": winner_cfg.__dict__,
                "state_dict": winner_model_cpu,
                "winner_info": winner_info,
            },
            winner_ckpt,
        )
        results["winner_ckpt"] = str(winner_ckpt)

    atomic_save_json(out_json, results)

    # Step 4: Frozen Transfer Evaluation (STRICTLY ONLY if Stop-Crane PASSED and NOT --smoke!)
    if args.stage == "all" and stop_crane_passed and (not smoke) and winner_model_cpu is not None and winner_cfg is not None:
        print("\n--- Step 4: Frozen Zero-Tuning Transfer Evaluation (Post-Phase-U/U+ Splits) ---", flush=True)
        w_model = CalciteHybridCritic(winner_cfg).to(device).eval()
        w_model.load_state_dict(winner_model_cpu)
        ext2, solver2, _ = load_uebr_plus_bundle(DEFAULT_UEBR_BUNDLE, device=device.type)

        transfer_splits = (
            ("gsm8k_test", 48 if smoke else None),
            ("multiarith", 48 if smoke else None),
            ("svamp", 48 if smoke else None),
            ("asdiv", 48 if smoke else None),
            ("calc_mawps_unique", 48 if smoke else None),
        )
        alpha = float(winner_info["alpha"])
        theta_e = float(winner_info["theta_epi"])
        tau_m = float(winner_info["tau_margin"])

        for sp_name, lim_sp in transfer_splits:
            sp_pool = build_or_load_candidate_pool(
                sp_name, ext2, solver2, top_k=top_k, max_items=lim_sp, force_rebuild=args.force_rebuild_pools
            )
            sp_b0 = compute_b0_control_scores(sp_pool["records"])
            sp_packed = _prepack_eval_pool(sp_pool["records"])
            sp_sc, sp_lat = score_packed_pool_o1(w_model, sp_packed, device)

            h0_ev, h0_p1, _ = eval_scores_on_pool(
                sp_pool["records"],
                [zscore_cand_scores(x) for x in sp_b0["H0_UEBR_Plus"]],
                theta_epi=h0_cal_cert["theta_epi"],
                tau_margin=h0_cal_cert["tau_margin"],
            )
            pure_ev, pure_p1, _ = eval_scores_on_pool(sp_pool["records"], sp_sc)
            hyb_sc = blend_uebr_and_critic(sp_b0["H0_UEBR_Plus"], sp_sc, alpha)
            hyb_ev, hyb_p1, _ = eval_scores_on_pool(
                sp_pool["records"], hyb_sc, theta_epi=theta_e, tau_margin=tau_m
            )
            perm_pure = paired_perm_test(h0_p1, pure_p1, seed=4001)
            perm_hyb = paired_perm_test(h0_p1, hyb_p1, seed=4002)
            results["frozen_transfer_splits"][sp_name] = {
                "note": "Previously opened in Phase U/U+; evaluated strictly frozen with 0 tuning on transfer splits.",
                "n_items": sp_pool["n_items"],
                "topk_val_oracle_pct": sp_pool["topk_val_oracle_pct"],
                "o1_latency": sp_lat,
                "H0_UEBR_Plus": h0_ev,
                "Winner_PureNeural": pure_ev,
                "Winner_HybridFusion": hyb_ev,
                "perm_pure_vs_H0": perm_pure,
                "perm_hybrid_vs_H0": perm_hyb,
            }
            print(
                f"  [TRANSFER {sp_name:18s} n={sp_pool['n_items']:4d}] H0={h0_ev['pass1_pct']:5.2f}% | "
                f"Pure={pure_ev['pass1_pct']:5.2f}% (p={perm_pure['p_value']:.4f}) | "
                f"Hybrid={hyb_ev['pass1_pct']:5.2f}% (le3: {h0_ev['le3_slots']['pass1_pct']:.1f}->{hyb_ev['le3_slots']['pass1_pct']:.1f}%, "
                f"p={perm_hyb['p_value']:.4f}) | O(1)={sp_lat['ms_per_prob']:.2f} ms/prob",
                flush=True,
            )
            atomic_save_json(out_json, results)

        del solver2, w_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n[Phase Z3] COMPLETE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
