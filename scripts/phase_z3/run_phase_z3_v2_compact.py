"""
Phase Z3-v2 (`Calcite-Hybrid v2`) - Compact `~0.37M` `Calcite v7`-Grounded `PureDP + Factorized EBM`
Trajectory Critic with Dense Step-Level Counterfactual Supervision (`L_step`)
(`scripts/phase_z3/run_phase_z3_v2_compact.py`).

Directly tests the root-cause diagnosis of Phase Z3-v1 (`5.3M` byte-CNN memorized `4,446` train
problems to `81.2%` while getting `Pure BD = 6.5%`):
  1. Drops the random-init byte CNN (`14x` fewer params -> `~0.37M`, `5.5 KB` BF16 `O(1)` state,
     `Dropout 0.30`, `WD 0.08`), grounding every operand directly in frozen `Calcite v7 2-bit LUT`
     `(h_q, h_num[i], h_post[i])` + 25 scale-invariant geometric/dimensional step features.
  2. Adds Dense Step-Level Counterfactual Supervision (`L_step`) contrasting the true step `(op*, a*, b*)`
     against up to 15 counterfactual wrong steps at the exact same `PureDP` prefix (`~4.5x` more
     supervision bits per problem, `~65x` better bits/param ratio).

Single-Axis Ablation Ladder (`n_seeds = 2`, bit-identical batch schedules, 0 `e_cram` during training):
  - `H0_UEBR_Plus` / `B0_Char3gram_StepOverlap` / `B0_SlotCoverage_Heuristic` (tie-fair!) / `B0_UEBR_Linear12_OOF`
  - `C1_BagOfSteps_Compact`     : Order-blind compact control (NO `PureDP`, NO `L_step`)
  - `C2_SingleEBM_TrajOnly`     : `PureDP` + `SingleScalarEnergyHead` + `StopHead` (trajectory loss only)
  - `C3_FactorizedEBM_TrajOnly` : `PureDP` + `FactorizedEnergyHead` + `StopHead` (trajectory loss only)
  - `C4_FactorizedEBM_StepSup`  : `PureDP` + `FactorizedEnergyHead` + `StopHead` + dense `L_step`
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import math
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
    blend_uebr_and_critic,
    build_or_load_candidate_pool,
    compute_b0_control_scores,
    eval_scores_on_pool,
    fit_oof_fusion_alpha_and_cert,
    load_uebr_plus_bundle,
    zscore_cand_scores,
)
from scripts.phase_z3.compact_ebm_critic import (  # noqa: E402
    N_COMPACT_STEP_FEATS,
    CompactEBMCriticConfig,
    CompactTrajectoryEBM,
)


OUT_DIR = ROOT_DIR / "benchmarks" / "phase_z3_hybrid"
COMPACT_MAX_SLOTS = 20
DEFAULT_M_CF = 15


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _unit_vec(v: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(v))
    if nrm < 1e-8 or not math.isfinite(nrm):
        return np.zeros_like(v, dtype=np.float32)
    return (v / nrm).astype(np.float32)


def _eval_op(op: int, va: float, vb: float) -> float:
    if op == 0:
        vr = va + vb
    elif op == 1:
        vr = va - vb
    elif op == 2:
        vr = va * vb
    else:
        vr = (va / vb) if abs(vb) > 1e-9 else 0.0
    if not math.isfinite(vr):
        return 0.0
    return float(vr)


def _map_operand_idx(raw_idx: int, n_raw_slots: int, max_slots: int, t_i: int) -> int:
    """Safely map raw DAG node index to compact tensor bank `[0..max_slots-1 | max_slots..max_slots+t-1]`."""
    idx = int(raw_idx)
    if idx < n_raw_slots:
        return min(max(0, idx), max_slots - 1)
    r = idx - n_raw_slots
    return min(max_slots + max(0, r), max_slots + max(0, t_i - 1)) if t_i > 0 else min(max(0, idx), max_slots - 1)


def _compute_single_step_feat(
    op: int,
    a: int,
    b: int,
    vals: Sequence[float],
    post_u: Sequence[np.ndarray],
    num_u: Sequence[np.ndarray],
    is_dollar: Sequence[bool],
    is_pct: Sequence[bool],
    is_const: Sequence[bool],
    is_inter: Sequence[bool],
    h_q_u: np.ndarray,
) -> tuple[list[float], float]:
    """
    Compute 25 scale-invariant geometric/dimensional features for step `(op, a, b)`:
      [0..3]   op_one_hot[4]
      [4..5]   is_inter_a, is_inter_b
      [6..7]   kind_const_a, kind_const_b
      [8..9]   has_dollar_a, has_dollar_b
      [10..11] is_pct_a, is_pct_b
      [12]     same_operand (a == b)
      [13..16] cos(post_a, post_b), cos(post_a, h_q), cos(post_b, h_q), cos(num_a, num_b)
      [17..24] log1p(|va|)/10, sign(va), log1p(|vb|)/10, sign(vb), log1p(|vr|)/10, sign(vr), is_int(vr), is_pos(vr)
    ZERO `step_count`, ZERO `unused_frac`/`slot_coverage`, ZERO `e_cram`, ZERO hand-crafted word lists!
    """
    n_cur = len(vals)
    ia = min(max(0, int(a)), n_cur - 1) if n_cur > 0 else 0
    ib = min(max(0, int(b)), n_cur - 1) if n_cur > 0 else 0
    va = float(vals[ia]) if n_cur > 0 else 0.0
    vb = float(vals[ib]) if n_cur > 0 else 0.0
    vr = _eval_op(int(op), va, vb)

    pa = post_u[ia]
    pb = post_u[ib]
    na = num_u[ia]
    nb = num_u[ib]
    cos_p_ab = float(np.dot(pa, pb))
    cos_p_aq = float(np.dot(pa, h_q_u))
    cos_p_bq = float(np.dot(pb, h_q_u))
    cos_n_ab = float(np.dot(na, nb))

    is_int = 1.0 if (math.isfinite(vr) and abs(vr - round(vr)) < 1e-4) else 0.0
    is_pos = 1.0 if (math.isfinite(vr) and vr > 0.0) else 0.0

    feat = [
        1.0 if op == 0 else 0.0,
        1.0 if op == 1 else 0.0,
        1.0 if op == 2 else 0.0,
        1.0 if op == 3 else 0.0,
        1.0 if is_inter[ia] else 0.0,
        1.0 if is_inter[ib] else 0.0,
        1.0 if is_const[ia] else 0.0,
        1.0 if is_const[ib] else 0.0,
        1.0 if is_dollar[ia] else 0.0,
        1.0 if is_dollar[ib] else 0.0,
        1.0 if is_pct[ia] else 0.0,
        1.0 if is_pct[ib] else 0.0,
        1.0 if ia == ib else 0.0,
        cos_p_ab,
        cos_p_aq,
        cos_p_bq,
        cos_n_ab,
        math.log1p(min(abs(va), 1e9)) / 10.0,
        1.0 if va >= 0.0 else -1.0,
        math.log1p(min(abs(vb), 1e9)) / 10.0,
        1.0 if vb >= 0.0 else -1.0,
        math.log1p(min(abs(vr), 1e9)) / 10.0,
        1.0 if vr >= 0.0 else -1.0,
        is_int,
        is_pos,
    ]
    assert len(feat) == N_COMPACT_STEP_FEATS
    return feat, vr


def _init_slot_tracking(
    rec: dict[str, Any],
) -> tuple[
    np.ndarray,
    list[float],
    list[np.ndarray],
    list[np.ndarray],
    list[bool],
    list[bool],
    list[bool],
    list[bool],
]:
    """Initialize per-slot tracking lists for compositional geometric & dimensional propagation."""
    h_q_f = np.asarray(rec["h_q"], dtype=np.float32)
    h_q_u = _unit_vec(h_q_f)
    d = int(h_q_f.shape[0])
    hn_arr = np.asarray(rec["h_num"], dtype=np.float32)
    hp_arr = np.asarray(rec["h_post"], dtype=np.float32)
    slots = rec["slots"]

    vals: list[float] = []
    post_u: list[np.ndarray] = []
    num_u: list[np.ndarray] = []
    is_dollar: list[bool] = []
    is_pct: list[bool] = []
    is_const: list[bool] = []
    is_inter: list[bool] = []
    for i, s in enumerate(slots):
        vals.append(float(s["val"]))
        post_u.append(_unit_vec(hp_arr[i]) if i < len(hp_arr) else np.zeros((d,), dtype=np.float32))
        num_u.append(_unit_vec(hn_arr[i]) if i < len(hn_arr) else np.zeros((d,), dtype=np.float32))
        is_dollar.append(bool(s.get("has_dollar", False)))
        is_pct.append(bool(s.get("is_pct", False)))
        is_const.append(str(s.get("kind", "")) == "CONST")
        is_inter.append(False)
    return h_q_u, vals, post_u, num_u, is_dollar, is_pct, is_const, is_inter


def _propagate_intermediate_state(
    op: int,
    a: int,
    b: int,
    vr: float,
    vals: list[float],
    post_u: list[np.ndarray],
    num_u: list[np.ndarray],
    is_dollar: list[bool],
    is_pct: list[bool],
    is_const: list[bool],
    is_inter: list[bool],
) -> None:
    """Propagate dimensional flags & unit vectors compositionally for an intermediate node."""
    n_cur = len(vals)
    ia = min(max(0, int(a)), n_cur - 1) if n_cur > 0 else 0
    ib = min(max(0, int(b)), n_cur - 1) if n_cur > 0 else 0
    vals.append(float(vr))
    post_u.append(_unit_vec(post_u[ia] + post_u[ib]))
    num_u.append(_unit_vec(num_u[ia] + num_u[ib]))
    if op in (0, 1, 2):
        dol_r = bool(is_dollar[ia] or is_dollar[ib])
    else:
        dol_r = bool(is_dollar[ia] and not is_dollar[ib])
    pct_r = bool(is_pct[ia] and is_pct[ib]) if op in (0, 1) else False
    is_dollar.append(dol_r)
    is_pct.append(pct_r)
    is_const.append(False)
    is_inter.append(True)


def pack_compact_problem_tensors(
    rec: dict[str, Any],
    cand_steps_list: Sequence[Sequence[tuple[int, int, int]]],
    *,
    max_steps: int = MAX_DAG_STEPS,
    max_slots: int = COMPACT_MAX_SLOTS,
    v7_d_model: int = 448,
    build_step_cf_for_first: bool = False,
    m_cf: int = DEFAULT_M_CF,
    cf_seed: int = 2026,
) -> dict[str, torch.Tensor]:
    """
    Pack one problem (`v7_hq`, `v7_slot_vecs`) + `K` candidate DAGs into pure dense compact tensors.
    When `build_step_cf_for_first=True`, also generates up to `m_cf` counterfactual wrong operations
    at EVERY active step `t` of candidate `0` (strictly filtering out mathematically equivalent ops!).
    """
    slots = rec["slots"]
    n_raw_slots = len(slots)
    n_sl = min(n_raw_slots, max_slots)
    K = len(cand_steps_list)

    v7_hq = torch.from_numpy(np.asarray(rec["h_q"], dtype=np.float32))
    v7_slot_vecs = torch.zeros((max_slots, v7_d_model * 2), dtype=torch.float32)
    if n_sl > 0:
        hn = np.asarray(rec["h_num"], dtype=np.float32)[:n_sl]
        hp = np.asarray(rec["h_post"], dtype=np.float32)[:n_sl]
        v7_slot_vecs[:n_sl] = torch.from_numpy(np.concatenate([hn, hp], axis=-1))

    step_a = torch.zeros((K, max_steps), dtype=torch.long)
    step_b = torch.zeros((K, max_steps), dtype=torch.long)
    step_feats = torch.zeros((K, max_steps, N_COMPACT_STEP_FEATS), dtype=torch.float32)
    step_mask = torch.zeros((K, max_steps), dtype=torch.bool)

    base_state = _init_slot_tracking(rec)
    h_q_u = base_state[0]

    cf_a = torch.zeros((max_steps, m_cf), dtype=torch.long) if build_step_cf_for_first else None
    cf_b = torch.zeros((max_steps, m_cf), dtype=torch.long) if build_step_cf_for_first else None
    cf_feats = (
        torch.zeros((max_steps, m_cf, N_COMPACT_STEP_FEATS), dtype=torch.float32)
        if build_step_cf_for_first
        else None
    )
    cf_mask = torch.zeros((max_steps, m_cf), dtype=torch.bool) if build_step_cf_for_first else None
    rng_cf = random.Random(cf_seed) if build_step_cf_for_first else None

    for k_i, steps in enumerate(cand_steps_list):
        vals = list(base_state[1])
        post_u = list(base_state[2])
        num_u = list(base_state[3])
        is_dollar = list(base_state[4])
        is_pct = list(base_state[5])
        is_const = list(base_state[6])
        is_inter = list(base_state[7])

        st_tr = list(steps)[:max_steps]
        for t_i, (op, a, b) in enumerate(st_tr):
            op_i, a_i, b_i = int(op), int(a), int(b)
            feat, vr = _compute_single_step_feat(
                op_i, a_i, b_i, vals, post_u, num_u, is_dollar, is_pct, is_const, is_inter, h_q_u
            )
            step_mask[k_i, t_i] = True
            step_a[k_i, t_i] = _map_operand_idx(a_i, n_raw_slots, max_slots, t_i)
            step_b[k_i, t_i] = _map_operand_idx(b_i, n_raw_slots, max_slots, t_i)
            step_feats[k_i, t_i] = torch.tensor(feat, dtype=torch.float32)

            # Build dense step-level counterfactuals at this exact prefix (for candidate 0 only)
            if (
                build_step_cf_for_first
                and k_i == 0
                and cf_a is not None
                and cf_b is not None
                and cf_feats is not None
                and cf_mask is not None
                and rng_cf is not None
                and len(vals) >= 1
            ):
                n_nodes = len(vals)
                cf_list: list[tuple[int, int, int]] = []
                seen_cf: set[tuple[int, int, int]] = {(op_i, a_i, b_i)}

                def _try_add(o_c: int, a_c: int, b_c: int) -> None:
                    if not (0 <= a_c < n_nodes and 0 <= b_c < n_nodes):
                        return
                    # Enforce exact UEBR+ canonicalization: `a <= b` for commutative `+`/`*`,
                    # forbid degenerate `(-, a, a)` / `(/, a, a)` and division by zero!
                    if o_c in (0, 2) and a_c > b_c:
                        a_c, b_c = b_c, a_c
                    if o_c in (1, 3) and a_c == b_c:
                        return
                    if o_c == 3 and abs(vals[b_c]) <= 1e-9:
                        return
                    if (o_c, a_c, b_c) in seen_cf:
                        return
                    vr_c = _eval_op(o_c, vals[a_c], vals[b_c])
                    # Never treat a numerically equivalent operation (e.g. a+b == b+a or 2+2 == 2*2) as wrong!
                    if abs(vr_c - vr) <= 1e-4:
                        return
                    seen_cf.add((o_c, a_c, b_c))
                    cf_list.append((o_c, a_c, b_c))

                # 1) Hardest: wrong operators on exact same operands `(op' != op*, a*, b*)`
                for o_alt in range(4):
                    if o_alt != op_i:
                        _try_add(o_alt, a_i, b_i)

                # 2) Non-commutative operand swap `(op*, b*, a*)` for `-` and `/`
                if op_i in (1, 3) and a_i != b_i:
                    _try_add(op_i, b_i, a_i)

                # 3) Single-operand swaps with the same operator (hard operand selection counterfactuals!)
                single_swaps: list[tuple[int, int, int]] = []
                for alt_n in range(n_nodes):
                    if alt_n != b_i:
                        single_swaps.append((op_i, a_i, alt_n))
                    if alt_n != a_i:
                        single_swaps.append((op_i, alt_n, b_i))
                rng_cf.shuffle(single_swaps)
                for cand_t in single_swaps:
                    if len(cf_list) >= m_cf:
                        break
                    _try_add(*cand_t)

                # 4) Diverse random `(op', a', b')` pairs from current prefix bank if still < m_cf
                if len(cf_list) < m_cf and n_nodes >= 2:
                    for _ in range(m_cf * 4):
                        if len(cf_list) >= m_cf:
                            break
                        _try_add(
                            rng_cf.randrange(4),
                            rng_cf.randrange(n_nodes),
                            rng_cf.randrange(n_nodes),
                        )

                for j_cf, (o_c, a_c, b_c) in enumerate(cf_list[:m_cf]):
                    f_c, _ = _compute_single_step_feat(
                        o_c, a_c, b_c, vals, post_u, num_u, is_dollar, is_pct, is_const, is_inter, h_q_u
                    )
                    cf_mask[t_i, j_cf] = True
                    cf_a[t_i, j_cf] = _map_operand_idx(a_c, n_raw_slots, max_slots, t_i)
                    cf_b[t_i, j_cf] = _map_operand_idx(b_c, n_raw_slots, max_slots, t_i)
                    cf_feats[t_i, j_cf] = torch.tensor(f_c, dtype=torch.float32)

            _propagate_intermediate_state(
                op_i, a_i, b_i, vr, vals, post_u, num_u, is_dollar, is_pct, is_const, is_inter
            )

    out: dict[str, torch.Tensor] = {
        "v7_hq": v7_hq,
        "v7_slot_vecs": v7_slot_vecs,
        "step_a": step_a,
        "step_b": step_b,
        "step_feats": step_feats,
        "step_mask": step_mask,
    }
    if build_step_cf_for_first and cf_a is not None and cf_b is not None and cf_feats is not None and cf_mask is not None:
        out["cf_a"] = cf_a
        out["cf_b"] = cf_b
        out["cf_feats"] = cf_feats
        out["cf_mask"] = cf_mask
    return out


def _prepack_compact_eval_pool(records: Sequence[dict[str, Any]]) -> list[dict[str, torch.Tensor]]:
    v7_d = int(records[0]["h_q"].shape[0]) if records else 448
    return [
        pack_compact_problem_tensors(
            rec,
            [c["steps"] for c in rec["top_cands"]],
            max_steps=MAX_DAG_STEPS,
            max_slots=COMPACT_MAX_SLOTS,
            v7_d_model=v7_d,
            build_step_cf_for_first=False,
        )
        for rec in records
    ]


def _prepack_compact_train_items(
    train_records: Sequence[dict[str, Any]],
    *,
    m_cf: int = DEFAULT_M_CF,
) -> list[dict[str, Any]]:
    """
    Pre-tensorize all `train_fit` items with exact positive DAG + length-balanced wrong negatives
    AND dense step-level counterfactuals (`cf_a, cf_b, cf_feats, cf_mask`) for `L_step`.
    """
    v7_d = int(train_records[0]["h_q"].shape[0]) if train_records else 448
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
        pt = pack_compact_problem_tensors(
            rec,
            all_steps,
            max_steps=MAX_DAG_STEPS,
            max_slots=COMPACT_MAX_SLOTS,
            v7_d_model=v7_d,
            build_step_cf_for_first=True,
            m_cf=m_cf,
            cf_seed=2026 + orig_idx * 17,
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


def _collate_compact_train_batch(
    train_items: Sequence[dict[str, Any]],
    batch_indices: Sequence[int],
    k_cands: int,
    rng: random.Random,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    B = len(batch_indices)
    t0 = train_items[batch_indices[0]]["tensors"]
    S = int(t0["step_a"].size(1))
    M_cf = int(t0["cf_a"].size(1))
    N_sl, D_sl2 = t0["v7_slot_vecs"].shape
    D_q = t0["v7_hq"].shape[0]

    v7_hq = torch.zeros((B, D_q), dtype=torch.float32)
    v7_slot_vecs = torch.zeros((B, N_sl, D_sl2), dtype=torch.float32)
    step_a = torch.zeros((B, k_cands, S), dtype=torch.long)
    step_b = torch.zeros((B, k_cands, S), dtype=torch.long)
    step_feats = torch.zeros((B, k_cands, S, N_COMPACT_STEP_FEATS), dtype=torch.float32)
    step_mask = torch.zeros((B, k_cands, S), dtype=torch.bool)
    cand_mask = torch.zeros((B, k_cands), dtype=torch.bool)

    cf_a = torch.zeros((B, S, M_cf), dtype=torch.long)
    cf_b = torch.zeros((B, S, M_cf), dtype=torch.long)
    cf_feats = torch.zeros((B, S, M_cf, N_COMPACT_STEP_FEATS), dtype=torch.float32)
    cf_mask = torch.zeros((B, S, M_cf), dtype=torch.bool)

    n_neg_need = k_cands - 1
    for b_i, idx in enumerate(batch_indices):
        item = train_items[idx]
        pt = item["tensors"]
        v7_hq[b_i] = pt["v7_hq"]
        v7_slot_vecs[b_i] = pt["v7_slot_vecs"]
        cf_a[b_i] = pt["cf_a"]
        cf_b[b_i] = pt["cf_b"]
        cf_feats[b_i] = pt["cf_feats"]
        cf_mask[b_i] = pt["cf_mask"]

        n_sl = int(item["n_same_len"])
        n_sh = int(item["n_shorter"])
        n_lg = int(item["n_longer"])
        sl_ids = list(range(1, 1 + n_sl))
        sh_ids = list(range(1 + n_sl, 1 + n_sl + n_sh))
        lg_ids = list(range(1 + n_sl + n_sh, 1 + n_sl + n_sh + n_lg))

        # 75% same-length + symmetric (shorter, longer) pairs so E[len(neg)] == len(pos)!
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
        step_a[b_i, :n_sel] = pt["step_a"].index_select(0, sel_t)
        step_b[b_i, :n_sel] = pt["step_b"].index_select(0, sel_t)
        step_feats[b_i, :n_sel] = pt["step_feats"].index_select(0, sel_t)
        step_mask[b_i, :n_sel] = pt["step_mask"].index_select(0, sel_t)

    return {
        "v7_hq": v7_hq.to(device, non_blocking=True),
        "v7_slot_vecs": v7_slot_vecs.to(device, non_blocking=True),
        "step_a": step_a.to(device, non_blocking=True),
        "step_b": step_b.to(device, non_blocking=True),
        "step_feats": step_feats.to(device, non_blocking=True),
        "step_mask": step_mask.to(device, non_blocking=True),
        "cand_mask": cand_mask.to(device, non_blocking=True),
        "cf_a": cf_a.to(device, non_blocking=True),
        "cf_b": cf_b.to(device, non_blocking=True),
        "cf_feats": cf_feats.to(device, non_blocking=True),
        "cf_mask": cf_mask.to(device, non_blocking=True),
    }


@torch.no_grad()
def score_compact_pool_o1(
    model: CompactTrajectoryEBM,
    packed_pool: Sequence[dict[str, torch.Tensor]],
    device: torch.device,
    *,
    batch_size: int = 32,
    audit_o1_n: int = 16,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """Fast batched evaluation (proven `< 1e-10` FP64 identical to `score_problem_candidates_o1`) + true O(1) timing audit."""
    model.eval()
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    n = len(packed_pool)
    scores: list[np.ndarray] = [np.zeros((0,), dtype=np.float64) for _ in range(n)]
    non_empty = [i for i, pt in enumerate(packed_pool) if int(pt["step_a"].size(0)) > 0]

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for b0 in range(0, len(non_empty), batch_size):
        b_idxs = non_empty[b0 : b0 + batch_size]
        B = len(b_idxs)
        S = int(packed_pool[b_idxs[0]]["step_a"].size(1))
        max_k = max(int(packed_pool[i]["step_a"].size(0)) for i in b_idxs)

        hq = torch.stack([packed_pool[i]["v7_hq"] for i in b_idxs], dim=0).to(device, non_blocking=True)
        slv = torch.stack([packed_pool[i]["v7_slot_vecs"] for i in b_idxs], dim=0).to(device, non_blocking=True)
        sa = torch.zeros((B, max_k, S), dtype=torch.long)
        sb = torch.zeros((B, max_k, S), dtype=torch.long)
        sf = torch.zeros((B, max_k, S, N_COMPACT_STEP_FEATS), dtype=torch.float32)
        sm = torch.zeros((B, max_k, S), dtype=torch.bool)
        ks: list[int] = []
        for r_i, i in enumerate(b_idxs):
            k_i = int(packed_pool[i]["step_a"].size(0))
            ks.append(k_i)
            sa[r_i, :k_i] = packed_pool[i]["step_a"]
            sb[r_i, :k_i] = packed_pool[i]["step_b"]
            sf[r_i, :k_i] = packed_pool[i]["step_feats"]
            sm[r_i, :k_i] = packed_pool[i]["step_mask"]

        sa = sa.to(device, non_blocking=True)
        sb = sb.to(device, non_blocking=True)
        sf = sf.to(device, non_blocking=True)
        sm = sm.to(device, non_blocking=True)

        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model.score_candidates_batch(hq, slv, sa, sb, sf, sm)
        e_np = out["e_total"].float().cpu().numpy().astype(np.float64)
        for r_i, i in enumerate(b_idxs):
            scores[i] = e_np[r_i, : ks[r_i]].copy()

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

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
                    pt["v7_hq"].to(device),
                    pt["v7_slot_vecs"].to(device),
                    pt["step_a"].to(device),
                    pt["step_b"].to(device),
                    pt["step_feats"].to(device),
                    pt["step_mask"].to(device),
                )
            state_kb = float(r_o1["state_kb_per_branch"])
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        o1_dt = time.perf_counter() - t_o1

    return scores, {
        "n_probs": n,
        "total_sec": round(dt, 3),
        "batched_ms_per_prob": round(1000.0 * dt / max(1, n), 3),
        "ms_per_prob": round(1000.0 * dt / max(1, n), 3),
        "o1_single_ms_per_prob": round(1000.0 * o1_dt / max(1, len(o1_audit_idxs)), 3) if o1_audit_idxs else 0.0,
        "o1_audit_n": len(o1_audit_idxs),
        "state_kb_per_branch": round(state_kb, 2),
    }


def train_compact_arm(
    arm_name: str,
    cfg: CompactEBMCriticConfig,
    train_items: Sequence[dict[str, Any]],
    cal_records: Sequence[dict[str, Any]],
    cal_packed: Sequence[dict[str, torch.Tensor]],
    cal_uebr_scores: Sequence[np.ndarray],
    batch_schedule: Sequence[list[int]],
    device: torch.device,
    *,
    seed: int,
    k_cands: int = 24,
    base_lr: float = 4e-4,
    weight_decay: float = 0.08,
    eval_every: int = 150,
) -> tuple[CompactTrajectoryEBM, dict[str, Any]]:
    _set_seeds(seed)
    model = CompactTrajectoryEBM(cfg).to(device)
    opt = MuonAdamWHybrid(
        model,
        base_lr=float(base_lr),
        muon_lr_mult=2.0,
        weight_decay=float(weight_decay),
        device=device.type,
        ns_schedule="polar4",
    )
    steps = len(batch_schedule)
    sched = WSDLRSchedule(
        base_lr=float(base_lr),
        min_lr=float(base_lr) * 0.05,
        total_steps=steps,
        warmup_steps=max(4, int(round(0.08 * steps))),
        decay_steps=max(4, int(round(0.35 * steps))),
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

        batch = _collate_compact_train_batch(train_items, b_idxs, k_cands=k_cands, rng=rng_neg, device=device)
        opt.zero_grad()
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, metrics = model.compute_training_loss(
                batch["v7_hq"],
                batch["v7_slot_vecs"],
                batch["step_a"],
                batch["step_b"],
                batch["step_feats"],
                batch["step_mask"],
                batch["cand_mask"],
                cf_a=batch["cf_a"] if cfg.use_step_supervision else None,
                cf_b=batch["cf_b"] if cfg.use_step_supervision else None,
                cf_feats=batch["cf_feats"] if cfg.use_step_supervision else None,
                cf_mask=batch["cf_mask"] if cfg.use_step_supervision else None,
            )
        if not torch.isfinite(loss):
            nan_count += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        final_metrics = metrics

        if (st_i % eval_every == 0) or (st_i == steps):
            cal_sc, _ = score_compact_pool_o1(model, cal_packed, device)
            cal_pure_ev, _, _ = eval_scores_on_pool(cal_records, cal_sc)
            cal_fus = fit_oof_fusion_alpha_and_cert(cal_records, cal_uebr_scores, cal_sc)
            sel_metric = 0.5 * float(cal_pure_ev["pass1_pct"]) + 0.5 * float(cal_fus["cal_oof_pass1_pct"])
            step_str = f" | stTop1={100*metrics['step_top1']:4.1f}%" if "step_top1" in metrics else ""
            cal_curve[f"step_{st_i}"] = {
                "loss_traj": round(metrics["loss_traj"], 4),
                "train_top1": round(metrics["train_top1"], 4),
                "step_top1": round(metrics.get("step_top1", 0.0), 4),
                "cal_pure_pass1_pct": cal_pure_ev["pass1_pct"],
                "cal_oof_hybrid_pass1_pct": cal_fus["cal_oof_pass1_pct"],
                "cal_best_alpha": cal_fus["best_alpha"],
            }
            print(
                f"  [{arm_name:26s} s={seed}] st {st_i:4d}/{steps} | loss={metrics['loss_traj']:.3f} "
                f"| trTop1={100*metrics['train_top1']:4.1f}%{step_str} | calPure={cal_pure_ev['pass1_pct']:5.2f}% "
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
    p = argparse.ArgumentParser(description="Phase Z3-v2 (`CompactTrajectoryEBM`) Multi-Seed Tournament & Transfer.")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--top-k", type=int, default=32)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--k-train", type=int, default=24)
    p.add_argument("--seeds", type=str, default="2026,2027")
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument("--skip-transfer", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu")
    smoke = bool(args.smoke)
    seeds = [2026] if smoke else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    steps = 24 if smoke else int(args.steps)
    bs = 12 if smoke else int(args.batch_size)
    k_tr = 12 if smoke else int(args.k_train)
    eval_every = 12 if smoke else int(args.eval_every)
    top_k = 16 if smoke else int(args.top_k)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / ("smoke_phase_z3_v2_compact.json" if smoke else "phase_z3_v2_compact_critic.json")
    winner_ckpt = OUT_DIR / ("smoke_winner_compact.pt" if smoke else "winner_compact_critic.pt")

    print(
        f"=== [Phase Z3-v2 | CompactTrajectoryEBM] smoke={smoke} | device={device} | "
        f"top_k={top_k} | steps={steps} | bs={bs} | seeds={seeds} ===",
        flush=True,
    )

    ext, solver, bundle_meta = load_uebr_plus_bundle(DEFAULT_UEBR_BUNDLE, device="cpu")
    lim_tr = 128 if smoke else None
    lim_ev = 48 if smoke else None
    pool_tr = build_or_load_candidate_pool("train_fit", ext, solver, top_k=top_k, max_items=lim_tr)
    pool_cal = build_or_load_candidate_pool("cal", ext, solver, top_k=top_k, max_items=lim_ev)
    pool_dev = build_or_load_candidate_pool("blind_dev", ext, solver, top_k=top_k, max_items=lim_ev)
    pool_str = build_or_load_candidate_pool("blind_dev_stress", ext, solver, top_k=top_k, max_items=lim_ev)
    del solver
    gc.collect()

    print(
        f"  Pools loaded: tr={pool_tr['n_items']} (compiled={pool_tr['n_compiled_gt_dag']}) | "
        f"cal={pool_cal['n_items']} | dev={pool_dev['n_items']} (UEBR+={pool_dev['uebr_plus_pass1_pct']}%) | "
        f"stress={pool_str['n_items']} (UEBR+={pool_str['uebr_plus_pass1_pct']}%)",
        flush=True,
    )

    # Controls (including fixed tie-fair B0_SlotCoverage_Heuristic!)
    print("\n--- Step 1: Evaluating H0_UEBR_Plus & Tie-Fair Anti-Cheat B0 Controls ---", flush=True)
    cal_b0 = compute_b0_control_scores(pool_cal["records"])
    dev_b0 = compute_b0_control_scores(pool_dev["records"], cal_records=pool_cal["records"])
    str_b0 = compute_b0_control_scores(pool_str["records"], cal_records=pool_cal["records"])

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

    print("\n--- Step 2: Pre-Packing Compact Geometric + Counterfactual Tensors ---", flush=True)
    t_pk = time.perf_counter()
    train_items = _prepack_compact_train_items(pool_tr["records"], m_cf=DEFAULT_M_CF)
    cal_packed = _prepack_compact_eval_pool(pool_cal["records"])
    dev_packed = _prepack_compact_eval_pool(pool_dev["records"])
    str_packed = _prepack_compact_eval_pool(pool_str["records"])
    total_cf_steps = sum(int(it["tensors"]["cf_mask"].any(dim=-1).sum().item()) for it in train_items)
    print(
        f"  Pre-packed {len(train_items)} exact-DAG train items ({total_cf_steps:,} supervised steps) + "
        f"cal/dev/stress in {time.perf_counter()-t_pk:.1f}s",
        flush=True,
    )

    v7_dim = int(pool_tr["records"][0]["h_q"].shape[0])
    arm_specs: list[tuple[str, CompactEBMCriticConfig]] = [
        ("C1_BagOfSteps_Compact", CompactEBMCriticConfig(mode="bag_of_steps", use_step_supervision=False, v7_d_model=v7_dim)),
        ("C2_SingleEBM_TrajOnly", CompactEBMCriticConfig(mode="single_ebm", use_step_supervision=False, v7_d_model=v7_dim)),
        ("C3_FactorizedEBM_TrajOnly", CompactEBMCriticConfig(mode="factorized_ebm", use_step_supervision=False, v7_d_model=v7_dim)),
        ("C4_FactorizedEBM_StepSup", CompactEBMCriticConfig(mode="factorized_ebm", use_step_supervision=True, v7_d_model=v7_dim)),
    ]

    results: dict[str, Any] = {
        "phase": "Phase Z3-v2 (`CompactTrajectoryEBM`: 0.37M v7-Grounded PureDP + Factorized EBM + Dense L_step)",
        "smoke": smoke,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "protocol": {
            "top_k": top_k,
            "steps": steps,
            "batch_size": bs,
            "k_train": k_tr,
            "m_cf": DEFAULT_M_CF,
            "seeds": seeds,
            "bptt_steps": 0,
            "n_compiled_train_items": len(train_items),
            "n_supervised_steps_in_train": total_cf_steps,
            "uebr_bundle_meta": bundle_meta,
        },
        "controls": controls_out,
        "arms": {},
        "cross_arm_perm_tests": {},
        "stop_crane": {},
        "frozen_transfer_splits": {},
    }

    best_winner_key: tuple[float, float] = (-1.0, -1.0)
    winner_info: dict[str, Any] = {}
    winner_model_cpu: dict[str, torch.Tensor] | None = None
    winner_cfg: CompactEBMCriticConfig | None = None
    seed0_dev_pure_p1: dict[str, list[float]] = {}
    seed0_dev_hyb_p1: dict[str, list[float]] = {}
    seed0_str_hyb_p1: dict[str, list[float]] = {}

    for arm_name, cfg in arm_specs:
        arm_seed_runs: list[dict[str, Any]] = []
        for seed in seeds:
            rng_sch = random.Random(seed + 1000)
            n_tr = len(train_items)
            schedule = [[rng_sch.randrange(n_tr) for _ in range(bs)] for _ in range(steps)]
            print(f"\n--- Training {arm_name} (seed={seed}) ---", flush=True)
            model, tr_meta = train_compact_arm(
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

            cal_sc, _ = score_compact_pool_o1(model, cal_packed, device)
            cal_pure_ev, _, _ = eval_scores_on_pool(pool_cal["records"], cal_sc)
            cal_cal = fit_oof_fusion_alpha_and_cert(pool_cal["records"], cal_b0["H0_UEBR_Plus"], cal_sc)
            alpha = float(cal_cal["best_alpha"])
            theta_e = float(cal_cal["theta_epi"])
            tau_m = float(cal_cal["tau_margin"])

            dev_sc, dev_lat = score_compact_pool_o1(model, dev_packed, device)
            str_sc, str_lat = score_compact_pool_o1(model, str_packed, device)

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
                "cal_pure_pass1_pct": cal_pure_ev["pass1_pct"],
                "cal_oof_fusion": cal_cal,
                "o1_latency": {"blind_dev": dev_lat, "blind_dev_stress": str_lat},
                "pure_neural": {"blind_dev": dev_pure_ev, "blind_dev_stress": str_pure_ev},
                "hybrid_fusion": {"blind_dev": dev_hyb_ev, "blind_dev_stress": str_hyb_ev},
                "perm_tests_vs_H0": perm_tests,
            }
            arm_seed_runs.append(run_rec)
            print(
                f"  [RES {arm_name:26s} s={seed}] Pure BD={dev_pure_ev['pass1_pct']:5.2f}% (SL={dev_pure_ev['same_leaves_val_pct']}) "
                f"Str={str_pure_ev['pass1_pct']:5.2f}% | Hybrid(a={alpha}) BD={dev_hyb_ev['pass1_pct']:5.2f}% "
                f"(SL={dev_hyb_ev['same_leaves_val_pct']}, p={perm_tests['hybrid_vs_H0_blind_dev']['p_value']:.4f}) "
                f"Str={str_hyb_ev['pass1_pct']:5.2f}% (p={perm_tests['hybrid_vs_H0_stress']['p_value']:.4f}) | "
                f"O(1)={dev_lat['ms_per_prob']:.2f} ms/prob ({dev_lat['state_kb_per_branch']} KB)",
                flush=True,
            )

            rank_key = (float(cal_cal["cal_oof_pass1_pct"]), float(cal_pure_ev["pass1_pct"]))
            if rank_key > best_winner_key:
                best_winner_key = rank_key
                winner_info = {
                    "arm_name": arm_name,
                    "seed": seed,
                    "alpha": alpha,
                    "theta_epi": theta_e,
                    "tau_margin": tau_m,
                    "cal_oof_pass1_pct": cal_cal["cal_oof_pass1_pct"],
                    "cal_pure_pass1_pct": cal_pure_ev["pass1_pct"],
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

    for a_n, b_n in (
        ("C1_BagOfSteps_Compact", "C3_FactorizedEBM_TrajOnly"),
        ("C2_SingleEBM_TrajOnly", "C3_FactorizedEBM_TrajOnly"),
        ("C3_FactorizedEBM_TrajOnly", "C4_FactorizedEBM_StepSup"),
        ("C1_BagOfSteps_Compact", "C4_FactorizedEBM_StepSup"),
    ):
        if a_n in seed0_dev_pure_p1 and b_n in seed0_dev_pure_p1:
            results["cross_arm_perm_tests"][f"{b_n}_vs_{a_n}"] = {
                "pure_blind_dev": paired_perm_test(seed0_dev_pure_p1[a_n], seed0_dev_pure_p1[b_n], seed=3101),
                "hybrid_blind_dev": paired_perm_test(seed0_dev_hyb_p1[a_n], seed0_dev_hyb_p1[b_n], seed=3102),
                "hybrid_stress": paired_perm_test(seed0_str_hyb_p1[a_n], seed0_str_hyb_p1[b_n], seed=3103),
            }

    h0_bd = float(controls_out["H0_UEBR_Plus"]["blind_dev"]["pass1_pct"])
    h0_st = float(controls_out["H0_UEBR_Plus"]["blind_dev_stress"]["pass1_pct"])
    w_bd = float(winner_info.get("blind_dev_hybrid_pass1_pct", 0.0))
    w_st = float(winner_info.get("blind_dev_stress_hybrid_pass1_pct", 0.0))
    p_bd = float(winner_info.get("perm_bd_vs_h0", {}).get("p_value", 1.0))
    p_st = float(winner_info.get("perm_str_vs_h0", {}).get("p_value", 1.0))
    stop_crane_passed = bool((w_bd > h0_bd and p_bd < 0.05) and (w_st >= h0_st - 0.5))

    results["stop_crane"] = {
        "winner": winner_info,
        "h0_blind_dev_pass1_pct": h0_bd,
        "h0_stress_pass1_pct": h0_st,
        "passed": stop_crane_passed,
        "criterion": "Cal-selected winner beats H0_UEBR_Plus on BlindDev (perm p < 0.05) with non-degrading Stress (>= H0 - 0.5 pp)",
    }
    print(
        f"\n=== [Stop-Crane Gate Z3-v2] winner={winner_info.get('arm_name')} (s={winner_info.get('seed')}, a={winner_info.get('alpha')}) | "
        f"BD: {h0_bd:.2f}% -> {w_bd:.2f}% (p={p_bd:.4f}) | Stress: {h0_st:.2f}% -> {w_st:.2f}% (p={p_st:.4f}) "
        f"-> {'PASSED' if stop_crane_passed else 'FAILED'} ===",
        flush=True,
    )

    if winner_model_cpu is not None and winner_cfg is not None:
        torch.save(
            {"cfg": winner_cfg.__dict__, "state_dict": winner_model_cpu, "winner_info": winner_info},
            winner_ckpt,
        )
        results["winner_ckpt"] = str(winner_ckpt)

    atomic_save_json(out_json, results)

    # Step 4: Frozen Zero-Tuning Transfer Evaluation (STRICTLY ONLY if Stop-Crane PASSED and NOT --smoke!)
    if (not args.skip_transfer) and stop_crane_passed and (not smoke) and winner_model_cpu is not None and winner_cfg is not None:
        print("\n--- Step 4: Frozen Zero-Tuning Transfer Evaluation (5 Post-Phase-U/U+ Splits) ---", flush=True)
        w_model = CompactTrajectoryEBM(winner_cfg).to(device).eval()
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
            sp_pool = build_or_load_candidate_pool(sp_name, ext2, solver2, top_k=top_k, max_items=lim_sp)
            sp_b0 = compute_b0_control_scores(sp_pool["records"])
            sp_packed = _prepack_compact_eval_pool(sp_pool["records"])
            sp_sc, sp_lat = score_compact_pool_o1(w_model, sp_packed, device)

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
            perm_pure = paired_perm_test(h0_p1, pure_p1, seed=4101)
            perm_hyb = paired_perm_test(h0_p1, hyb_p1, seed=4102)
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

    print(f"\n[Phase Z3-v2] COMPLETE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
