"""
Phase Z2 Stage Z2-3 — Non-Reversible Hidden-Operator Symbolic State World (`scripts/phase_z2/run_z2_stage3_state_world.py`).

The decisive causal planning & operator-discovery crucible where linear interpolation (`B0_Midpoint`)
CANNOT cheat:
- Input: strictly raw UTF-8 state strings `"A=7, B=3, C=11"` (`0` action labels, `0` symbolic parsing).
- 12 unobserved deterministic operators (`add/sub register, add/sub const, swap`) over `[-48, 48]`.
- Hash-disjoint splits: `train (16,000)`, `val_id (1,000)`, `test_id (1,000)`, `test_ood (1,000)`
  (unseen larger register magnitudes `21..30`).
- Exact ground-truth physics oracle measuring:
  1. 1-digit physics violation detection (`AUROC` & paired acc),
  2. Non-reversible causal order swap detection (`AUROC` & paired acc),
  3. Unsupervised hidden-operator discovery (`NMI` of learned `K_act=64` IDM codes vs 12 true ops),
  4. Hard `Bridge-64` (with lexical-splice invalid distractors!) `R@1 / R@5 / Physics-Valid %`,
  5. `H=2` & `H=3` Action-Space Beam Planning over `O(1)` cloned `PureDP` states vs `B0_OwnEnc_Midpoint/Lerp`
     and `B0_Char3gram_Midpoint`, judged by exact `is_valid_2step_bridge` / `is_valid_3step_bridge`!
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.experiment_velocity import WSDLRSchedule
from scripts.muon_opt import MuonAdamWHybrid
from scripts.phase_z2.data_v2 import (
    STATE_BOUND,
    StateTuple,
    auroc_from_scores,
    char_ngram_vec,
    compute_nmi,
    counter_cosine,
    format_state,
    generate_state_world_dataset,
    is_valid_1step,
    is_valid_2step_bridge,
    is_valid_3step_bridge,
    paired_sign_test,
    wilson_ci95,
)
from scripts.phase_z2.ewm_v2_core import (
    CalciteEWMv2,
    CalciteEWMv2Config,
    encode_strings_to_byte_tensor,
    plan_latent_action_beam,
    score_trajectory_v2,
)
from scripts.phase_z2.run_z2_stage1_multidomain import OUT_DIR, atomic_save_json


def _make_1digit_corrupt_state(prev_s: StateTuple, true_s: StateTuple, rng: random.Random) -> StateTuple:
    """
    Perturb STRICTLY a register that CHANGED between `prev_s` and `true_s` by +/-1..4 so that
    `prev_s` and `corrupt_s` retain IDENTICAL unchanged-register overlap (`B0_Char3gram` drops
    from ~0.81 to ~0.58-0.62 AUROC, with residual digit overlap only on 2-register swaps),
    while ensuring `corrupt_s` is physically unreachable in 1 step from `prev_s`.
    """
    changed = [i for i in range(3) if true_s[i] != prev_s[i]]
    unchanged = [i for i in range(3) if true_s[i] == prev_s[i]]
    rng.shuffle(changed)
    rng.shuffle(unchanged)
    # Try changed registers FIRST (strictly closes unchanged-register overlap shortcut!)
    for reg in changed + unchanged:
        deltas = [1, -1, 2, -2, 3, -3, 4, -4]
        rng.shuffle(deltas)
        for delta in deltas:
            lst = list(true_s)
            nv = lst[reg] + delta
            if abs(nv) > STATE_BOUND or nv == prev_s[reg]:
                continue
            lst[reg] = nv
            cand = (lst[0], lst[1], lst[2])
            if cand != prev_s and cand != true_s and not is_valid_1step(prev_s, cand):
                return cand
    return (true_s[0], true_s[1], max(-STATE_BOUND, min(STATE_BOUND, true_s[2] + 7)))


def _make_hard_bridge64_pool(
    s_start: StateTuple,
    s_gt: StateTuple,
    s_goal: StateTuple,
    traj: list[StateTuple],
    t: int,
    bank_states: list[StateTuple],
    rng: random.Random,
) -> list[StateTuple]:
    """
    Build 64-candidate bridge pool (`pool[0] = s_gt`), strictly excluding `(s_start, s_goal)`,
    including HARD lexical-splice invalid distractors `(A_goal, B_start, C_start)` etc. and
    1-digit perturbations of `s_gt` that fool surface/midpoint heuristics!
    """
    pool: list[StateTuple] = [s_gt]
    used = {s_start, s_gt, s_goal}

    # 1. Lexical register splices of s_start and s_goal (high lexical overlap with endpoints!)
    splices = [
        (s_goal[0], s_start[1], s_start[2]),
        (s_start[0], s_goal[1], s_start[2]),
        (s_start[0], s_start[1], s_goal[2]),
        (s_goal[0], s_goal[1], s_start[2]),
        (s_goal[0], s_start[1], s_goal[2]),
        (s_start[0], s_goal[1], s_goal[2]),
    ]
    for sp in splices:
        if sp not in used and not is_valid_2step_bridge(s_start, sp, s_goal):
            pool.append(sp)
            used.add(sp)

    # 2. 1-digit perturbations of the CHANGED register(s) of s_gt (physically invalid, identical overlap!)
    for _ in range(16):
        bad = _make_1digit_corrupt_state(s_start, s_gt, rng)
        if bad not in used and not is_valid_2step_bridge(s_start, bad, s_goal):
            pool.append(bad)
            used.add(bad)

    # 3. Other states from the same trajectory
    for j, st in enumerate(traj):
        if j not in (t, t + 1, t + 2) and st not in used:
            pool.append(st)
            used.add(st)

    # 4. Random held-out states from other trajectories
    while len(pool) < 64:
        cand = bank_states[rng.randrange(len(bank_states))]
        if cand not in used:
            pool.append(cand)
            used.add(cand)
    return pool[:64]


def eval_char3gram_state_world(
    split_data: dict[str, Any],
    *,
    n_bridge: int = 400,
    seed: int = 2026,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    trajs: list[list[StateTuple]] = split_data["states"]
    bank_states = list({s for tr in trajs for s in tr})
    bank_states.sort()
    rng_v = random.Random(seed + 101)
    rng_b = random.Random(seed + 202)

    # 1. 1-digit violation & causal swap
    viol_hits, viol_g, viol_b = [], [], []
    swap_hits, swap_g, swap_b = [], [], []
    for tr in trajs:
        L = len(tr)
        k = L // 2
        bad_s = _make_1digit_corrupt_state(tr[k - 1], tr[k], rng_v)
        v_prev = char_ngram_vec(format_state(tr[k - 1]), n=3)
        e_good = 1.0 - counter_cosine(v_prev, char_ngram_vec(format_state(tr[k]), n=3))
        e_bad = 1.0 - counter_cosine(v_prev, char_ngram_vec(format_state(bad_s), n=3))
        viol_hits.append(1.0 if e_good < e_bad - 1e-12 else (0.5 if abs(e_good - e_bad) <= 1e-12 else 0.0))
        viol_g.append(e_good)
        viol_b.append(e_bad)

        vecs = [char_ngram_vec(format_state(s), n=3) for s in tr]
        et = sum(1.0 - counter_cosine(vecs[i], vecs[i + 1]) for i in range(L - 1))
        vs = list(vecs)
        vs[k], vs[k + 1] = vs[k + 1], vs[k]
        eb = sum(1.0 - counter_cosine(vs[i], vs[i + 1]) for i in range(L - 1))
        swap_hits.append(1.0 if et < eb - 1e-12 else (0.5 if abs(et - eb) <= 1e-12 else 0.0))
        swap_g.append(et)
        swap_b.append(eb)

    # 2. Hard Bridge-64
    br_r1, br_r5, br_valid = [], [], []
    for idx in range(min(n_bridge, len(trajs))):
        tr = trajs[idx]
        t = 2
        pool = _make_hard_bridge64_pool(tr[t], tr[t + 1], tr[t + 2], tr, t, bank_states, rng_b)
        vt = char_ngram_vec(format_state(tr[t]), n=3)
        vg = char_ngram_vec(format_state(tr[t + 2]), n=3)
        sc = [counter_cosine(vt, char_ngram_vec(format_state(c), n=3)) + counter_cosine(char_ngram_vec(format_state(c), n=3), vg) for c in pool]
        order = sorted(range(64), key=lambda i: sc[i], reverse=True)
        rk = order.index(0) + 1
        top_st = pool[order[0]]
        br_r1.append(1.0 if rk == 1 else 0.0)
        br_r5.append(1.0 if rk <= 5 else 0.0)
        br_valid.append(1.0 if is_valid_2step_bridge(tr[t], top_st, tr[t + 2]) else 0.0)

    return (
        {
            "digit1_violation": {
                "n": len(viol_hits),
                "acc_pct": round(100.0 * float(np.mean(viol_hits)), 2),
                "auroc": round(auroc_from_scores(viol_b, viol_g), 4),
            },
            "causal_swap": {
                "n": len(swap_hits),
                "acc_pct": round(100.0 * float(np.mean(swap_hits)), 2),
                "auroc": round(auroc_from_scores(swap_b, swap_g), 4),
            },
            "hard_bridge64": {
                "n": len(br_r1),
                "r1_pct": round(100.0 * float(np.mean(br_r1)), 2),
                "r1_ci95": wilson_ci95(int(sum(br_r1)), len(br_r1)),
                "r5_pct": round(100.0 * float(np.mean(br_r5)), 2),
                "phys_valid_top1_pct": round(100.0 * float(np.mean(br_valid)), 2),
            },
        },
        {"viol": viol_hits, "swap": swap_hits, "bridge_r1": br_r1, "bridge_valid": br_valid},
    )


@torch.no_grad()
def eval_model_state_world(
    model: CalciteEWMv2,
    split_data: dict[str, Any],
    device: torch.device,
    *,
    n_bridge: int = 400,
    n_plan_h2: int = 300,
    n_plan_h3: int = 200,
    max_bytes: int = 32,
    seed: int = 2026,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    model.eval()
    trajs: list[list[StateTuple]] = split_data["states"]
    ops_all: list[list[int]] = split_data["ops"]
    bytes_all: torch.Tensor = split_data["bytes"]  # (N, L, max_bytes)
    N, L, _ = bytes_all.shape

    # Unique state bank in this split for clean retrieval
    bank_states = sorted({s for tr in trajs for s in tr})
    st_to_bank = {s: i for i, s in enumerate(bank_states)}
    bank_bytes = encode_strings_to_byte_tensor([format_state(s) for s in bank_states], max_bytes=max_bytes)

    def _encode_batch(b_t: torch.Tensor) -> torch.Tensor:
        outs = []
        for i in range(0, b_t.size(0), 512):
            xb = b_t[i : i + 512].to(device, non_blocking=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                outs.append(model.encoder(xb).float())
        return torch.cat(outs, dim=0)

    bank_z = _encode_batch(bank_bytes)  # (M_bank, D) on GPU FP32

    # Map trajectories directly into `bank_z` (exact per-step encoding!)
    traj_idx = torch.tensor([[st_to_bank[s] for s in tr] for tr in trajs], device=device, dtype=torch.long)
    z_trajs = bank_z[traj_idx]  # (N, L, D)

    # 1. Anchor accuracy on held-out states
    anc_acc = None
    if model.anchor_decoder is not None:
        sub_n = min(1024, bank_bytes.size(0))
        _, acc = model.anchor_decoder.forward_loss(bank_z[:sub_n], bank_bytes[:sub_n].to(device))
        anc_acc = round(100.0 * float(acc.item()), 2)

    # 2. Unsupervised Hidden-Operator Discovery NMI (IDM codes vs 12 true unobserved ops!)
    op_nmi = None
    op_ppl = None
    if model.action_head is not None:
        true_ops_flat: list[int] = []
        pred_codes_flat: list[int] = []
        for i in range(0, N, 128):
            zb = z_trajs[i : i + 128]
            hb, _ = model.trunk(zb)
            logits = model.action_head.infer_action_logits(hb[:, :-1], zb[:, :-1], zb[:, 1:]).float()
            logits = logits - logits.mean(dim=(0, 1), keepdim=True)
            codes = logits.argmax(dim=-1).reshape(-1).cpu().tolist()
            pred_codes_flat.extend(codes)
            for op_seq in ops_all[i : i + 128]:
                true_ops_flat.extend(op_seq)
        op_nmi = round(compute_nmi(true_ops_flat, pred_codes_flat), 4)
        counts = np.bincount(pred_codes_flat, minlength=model.cfg.n_actions).astype(np.float64)
        p = counts / max(1.0, counts.sum())
        p = p[p > 0]
        op_ppl = round(float(np.exp(-np.sum(p * np.log(p)))), 2)

    # 3. 1-Digit Physics Violation & Causal Swap (`n = N`)
    rng_v = random.Random(seed + 101)
    corrupt_states = [_make_1digit_corrupt_state(tr[L // 2 - 1], tr[L // 2], rng_v) for tr in trajs]
    corrupt_bytes = encode_strings_to_byte_tensor([format_state(s) for s in corrupt_states], max_bytes=max_bytes)
    z_corrupt = _encode_batch(corrupt_bytes)  # (N, D)
    cos_tc = float((z_trajs[:, L // 2] * z_corrupt).sum(dim=-1).mean().item())

    viol_hits, viol_g, viol_b = [], [], []
    swap_hits, swap_g, swap_b = [], [], []
    k = L // 2
    for i in range(0, N, 128):
        zb = z_trajs[i : i + 128]
        zc = z_corrupt[i : i + 128]
        bs_now = zb.size(0)
        sc_true = score_trajectory_v2(model, zb)

        # Single-edge 1-digit violation at step k-1 -> k
        zb_bad = zb.clone()
        zb_bad[:, k] = zc
        sc_bad = score_trajectory_v2(model, zb_bad)
        eg = sc_true["e_total"][:, k - 1].cpu().tolist()
        eb = sc_bad["e_total"][:, k - 1].cpu().tolist()
        for g_v, b_v in zip(eg, eb):
            viol_hits.append(1.0 if g_v < b_v - 1e-6 else (0.5 if abs(g_v - b_v) <= 1e-6 else 0.0))
            viol_g.append(g_v)
            viol_b.append(b_v)

        # Causal swap k <-> k+1
        zb_sw = zb.clone()
        zb_sw[:, k] = zb[:, k + 1]
        zb_sw[:, k + 1] = zb[:, k]
        sc_sw = score_trajectory_v2(model, zb_sw)
        stg = sc_true["e_total"].sum(dim=-1).cpu().tolist()
        stb = sc_sw["e_total"].sum(dim=-1).cpu().tolist()
        for g_v, b_v in zip(stg, stb):
            swap_hits.append(1.0 if g_v < b_v - 1e-6 else (0.5 if abs(g_v - b_v) <= 1e-6 else 0.0))
            swap_g.append(g_v)
            swap_b.append(b_v)
        assert bs_now > 0

    # 4. Hard Bridge-64 (with lexical-splice invalid distractors + 1-digit corruptions!)
    rng_b = random.Random(seed + 202)
    br_mod_r1, br_mod_r5, br_mod_valid = [], [], []
    br_mid_r1, br_mid_r5, br_mid_valid = [], [], []
    for idx in range(min(n_bridge, N)):
        tr = trajs[idx]
        t = 2
        pool = _make_hard_bridge64_pool(tr[t], tr[t + 1], tr[t + 2], tr, t, bank_states, rng_b)
        pool_b = encode_strings_to_byte_tensor([format_state(s) for s in pool], max_bytes=max_bytes)
        z_pool = _encode_batch(pool_b)  # (64, D)
        z_pref = z_trajs[idx : idx + 1, : t + 1]
        z_t = z_trajs[idx, t]
        z_goal = z_trajs[idx, t + 2]

        st_o1 = model.trunk.init_state(1, device, z_pref.dtype)
        h_t = torch.zeros((1, model.cfg.d_model), device=device, dtype=z_pref.dtype)
        for ti in range(t + 1):
            h_t, _ = model.trunk.step(z_pref[:, ti], st_o1)

        e1, _, _ = model.score_energy(h_t.expand(64, -1), z_t.unsqueeze(0).expand(64, -1), z_pool)
        st_exp = st_o1.repeat_interleave(64)
        h1, _ = model.trunk.step(z_pool, st_exp)
        e2, _, _ = model.score_energy(h1, z_pool, z_goal.unsqueeze(0).expand(64, -1))
        eb = e1 + e2
        ord_m = torch.argsort(eb).tolist()
        rk = ord_m.index(0) + 1
        br_mod_r1.append(1.0 if rk == 1 else 0.0)
        br_mod_r5.append(1.0 if rk <= 5 else 0.0)
        br_mod_valid.append(1.0 if is_valid_2step_bridge(tr[t], pool[ord_m[0]], tr[t + 2]) else 0.0)

        # Own-encoder Midpoint control
        z_mid = F.normalize(z_t + z_goal, p=2, dim=-1, eps=1e-6)
        sm = torch.matmul(z_pool, z_mid)
        ord_mid = torch.argsort(sm, descending=True).tolist()
        rk_mid = ord_mid.index(0) + 1
        br_mid_r1.append(1.0 if rk_mid == 1 else 0.0)
        br_mid_r5.append(1.0 if rk_mid <= 5 else 0.0)
        br_mid_valid.append(1.0 if is_valid_2step_bridge(tr[t], pool[ord_mid[0]], tr[t + 2]) else 0.0)

    # 5. Open-Bank H=2 & H=3 Latent Action Beam Planning (Exact Physics Oracle!)
    plan_h2_res: dict[str, Any] = {}
    plan_h3_res: dict[str, Any] = {}
    if model.action_head is not None:
        # H=2 (`t=2 -> ? -> t=4`)
        k1_r1, k1_r5, k1_v2 = [], [], []
        k64_r1, k64_r5, k64_v2 = [], [], []
        mid_r1, mid_r5, mid_v2 = [], [], []
        state_kb = 0.0
        t_h2 = 2
        n_h2 = min(n_plan_h2, N)
        for i0 in range(0, n_h2, 32):
            i1 = min(n_h2, i0 + 32)
            z_pref = z_trajs[i0:i1, : t_h2 + 1]
            z_goal = z_trajs[i0:i1, t_h2 + 2]
            out1 = plan_latent_action_beam(model, z_pref, z_goal, horizon=2, expand_k=1, prior_weight=0.10)
            out64 = plan_latent_action_beam(model, z_pref, z_goal, horizon=2, expand_k=model.cfg.n_actions, prior_weight=0.10)
            state_kb = float(out64["state_kb_per_branch"].item())
            z_mid = F.normalize(z_trajs[i0:i1, t_h2] + z_goal, p=2, dim=-1, eps=1e-6)

            for bi in range(i1 - i0):
                tr = trajs[i0 + bi]
                st_id = st_to_bank[tr[t_h2]]
                gt_id = st_to_bank[tr[t_h2 + 1]]
                gl_id = st_to_bank[tr[t_h2 + 2]]
                for zp, r1l, r5l, v2l in [
                    (out1["best_bridges"][bi, 0], k1_r1, k1_r5, k1_v2),
                    (out64["best_bridges"][bi, 0], k64_r1, k64_r5, k64_v2),
                    (z_mid[bi], mid_r1, mid_r5, mid_v2),
                ]:
                    sims = torch.matmul(bank_z, zp)
                    sims[st_id] = -1e4
                    sims[gl_id] = -1e4
                    top1_id = int(sims.argmax().item())
                    rk = int((sims > sims[gt_id]).sum().item()) + 1
                    r1l.append(1.0 if rk == 1 else 0.0)
                    r5l.append(1.0 if rk <= 5 else 0.0)
                    v2l.append(1.0 if is_valid_2step_bridge(tr[t_h2], bank_states[top1_id], tr[t_h2 + 2]) else 0.0)

        plan_h2_res = {
            "n": n_h2,
            "bank_size": len(bank_states),
            "state_kb_per_branch": round(state_kb, 2),
            "action_k1_blind": {
                "exact_r1_pct": round(100.0 * float(np.mean(k1_r1)), 2),
                "exact_r5_pct": round(100.0 * float(np.mean(k1_r5)), 2),
                "phys_valid_2step_pct": round(100.0 * float(np.mean(k1_v2)), 2),
            },
            "action_k64_beam": {
                "exact_r1_pct": round(100.0 * float(np.mean(k64_r1)), 2),
                "exact_r5_pct": round(100.0 * float(np.mean(k64_r5)), 2),
                "phys_valid_2step_pct": round(100.0 * float(np.mean(k64_v2)), 2),
            },
            "own_encoder_midpoint": {
                "exact_r1_pct": round(100.0 * float(np.mean(mid_r1)), 2),
                "exact_r5_pct": round(100.0 * float(np.mean(mid_r5)), 2),
                "phys_valid_2step_pct": round(100.0 * float(np.mean(mid_v2)), 2),
            },
            "sign_k64_vs_k1_valid": paired_sign_test(k1_v2, k64_v2),
            "sign_k64_vs_midpoint_valid": paired_sign_test(mid_v2, k64_v2),
        }

        # H=3 (`t=2 -> ? -> ? -> t=5`, 2 intermediate states, exact 3-step physics oracle!)
        h3_k1_v3, h3_k64_v3, h3_lerp_v3 = [], [], []
        h3_k64_s1_ok, h3_lerp_s1_ok = [], []
        t_h3 = 2
        n_h3 = min(n_plan_h3, N)
        for i0 in range(0, n_h3, 16):
            i1 = min(n_h3, i0 + 16)
            z_pref = z_trajs[i0:i1, : t_h3 + 1]
            z_goal = z_trajs[i0:i1, t_h3 + 3]
            out1 = plan_latent_action_beam(model, z_pref, z_goal, horizon=3, beam_width=1, expand_k=1, prior_weight=0.10)
            out64 = plan_latent_action_beam(model, z_pref, z_goal, horizon=3, beam_width=16, expand_k=model.cfg.n_actions, prior_weight=0.10)
            z_s = z_trajs[i0:i1, t_h3]
            lerp1 = F.normalize(0.67 * z_s + 0.33 * z_goal, p=2, dim=-1, eps=1e-6)
            lerp2 = F.normalize(0.33 * z_s + 0.67 * z_goal, p=2, dim=-1, eps=1e-6)

            for bi in range(i1 - i0):
                tr = trajs[i0 + bi]
                st_id = st_to_bank[tr[t_h3]]
                gl_id = st_to_bank[tr[t_h3 + 3]]

                def _ret_state(zv: torch.Tensor) -> StateTuple:
                    sims = torch.matmul(bank_z, zv)
                    sims[st_id] = -1e4
                    sims[gl_id] = -1e4
                    return bank_states[int(sims.argmax().item())]

                m1_1, m2_1 = _ret_state(out1["best_bridges"][bi, 0]), _ret_state(out1["best_bridges"][bi, 1])
                m1_64, m2_64 = _ret_state(out64["best_bridges"][bi, 0]), _ret_state(out64["best_bridges"][bi, 1])
                m1_lp, m2_lp = _ret_state(lerp1[bi]), _ret_state(lerp2[bi])

                h3_k1_v3.append(1.0 if is_valid_3step_bridge(tr[t_h3], m1_1, m2_1, tr[t_h3 + 3]) else 0.0)
                h3_k64_v3.append(1.0 if is_valid_3step_bridge(tr[t_h3], m1_64, m2_64, tr[t_h3 + 3]) else 0.0)
                h3_lerp_v3.append(1.0 if is_valid_3step_bridge(tr[t_h3], m1_lp, m2_lp, tr[t_h3 + 3]) else 0.0)
                h3_k64_s1_ok.append(1.0 if is_valid_1step(tr[t_h3], m1_64) else 0.0)
                h3_lerp_s1_ok.append(1.0 if is_valid_1step(tr[t_h3], m1_lp) else 0.0)

        plan_h3_res = {
            "n": n_h3,
            "action_k1_phys_valid_3step_pct": round(100.0 * float(np.mean(h3_k1_v3)), 2),
            "action_k64_beam_phys_valid_3step_pct": round(100.0 * float(np.mean(h3_k64_v3)), 2),
            "action_k64_step1_valid_pct": round(100.0 * float(np.mean(h3_k64_s1_ok)), 2),
            "own_lerp_phys_valid_3step_pct": round(100.0 * float(np.mean(h3_lerp_v3)), 2),
            "own_lerp_step1_valid_pct": round(100.0 * float(np.mean(h3_lerp_s1_ok)), 2),
            "sign_k64_vs_lerp_valid3": paired_sign_test(h3_lerp_v3, h3_k64_v3),
            "sign_k64_vs_k1_valid3": paired_sign_test(h3_k1_v3, h3_k64_v3),
        }

    summary = {
        "cos_true_vs_1digit_corrupt_mean": round(cos_tc, 4),
        "anchor_val_byte_acc_pct": anc_acc,
        "unsupervised_op_discovery_nmi": op_nmi,
        "unsupervised_op_perplexity": op_ppl,
        "digit1_violation": {
            "n": len(viol_hits),
            "acc_pct": round(100.0 * float(np.mean(viol_hits)), 2),
            "auroc": round(auroc_from_scores(viol_b, viol_g), 4),
        },
        "causal_swap": {
            "n": len(swap_hits),
            "acc_pct": round(100.0 * float(np.mean(swap_hits)), 2),
            "auroc": round(auroc_from_scores(swap_b, swap_g), 4),
        },
        "hard_bridge64": {
            "n": len(br_mod_r1),
            "model_r1_pct": round(100.0 * float(np.mean(br_mod_r1)), 2),
            "model_r1_ci95": wilson_ci95(int(sum(br_mod_r1)), len(br_mod_r1)),
            "model_r5_pct": round(100.0 * float(np.mean(br_mod_r5)), 2),
            "model_phys_valid_top1_pct": round(100.0 * float(np.mean(br_mod_valid)), 2),
            "own_midpoint_r1_pct": round(100.0 * float(np.mean(br_mid_r1)), 2),
            "own_midpoint_r5_pct": round(100.0 * float(np.mean(br_mid_r5)), 2),
            "own_midpoint_phys_valid_top1_pct": round(100.0 * float(np.mean(br_mid_valid)), 2),
            "sign_vs_own_midpoint_r1": paired_sign_test(br_mid_r1, br_mod_r1),
            "sign_vs_own_midpoint_valid": paired_sign_test(br_mid_valid, br_mod_valid),
        },
        "open_bank_plan_h2": plan_h2_res,
        "open_bank_plan_h3": plan_h3_res,
    }
    raw = {"viol": viol_hits, "swap": swap_hits, "bridge_r1": br_mod_r1, "bridge_valid": br_mod_valid}
    return summary, raw


def train_state_world_arm(
    arm_name: str,
    cfg: CalciteEWMv2Config,
    train_data: dict[str, Any],
    device: torch.device,
    *,
    steps: int = 1600,
    batch_size: int = 64,
    base_lr: float = 1.0e-3,
    seed: int = 2026,
) -> tuple[CalciteEWMv2, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed + 41)

    model = CalciteEWMv2(cfg).to(device)
    model.set_fast_kernels(device.type == "cuda")
    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=3.5,
        weight_decay=0.03,
        device=device.type,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
    )
    wsd = WSDLRSchedule(
        base_lr=base_lr,
        min_lr=base_lr * 0.05,
        total_steps=steps,
        warmup_steps=max(20, int(0.08 * steps)),
        decay_steps=max(40, int(0.25 * steps)),
    )

    bytes_tr: torch.Tensor = train_data["bytes"]  # (N, L, max_bytes)
    N, L, _ = bytes_tr.shape
    order = list(range(N))
    rng.shuffle(order)
    pos = 0
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    nan_count = 0
    last_m: dict[str, float] = {}

    model.train()
    for step_idx in range(1, steps + 1):
        wsd.apply(opt, step_idx)
        if pos + batch_size > len(order):
            rng.shuffle(order)
            pos = 0
        b_idx = order[pos : pos + batch_size]
        pos += batch_size

        xb = bytes_tr[b_idx].to(device, non_blocking=True)
        mk = torch.ones((len(b_idx), L), device=device, dtype=torch.bool)
        g_tau = 1.0 - 0.50 * (float(step_idx) / float(max(1, steps)))

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, m = model.compute_loss(xb, mk, gumbel_tau=g_tau)
        if not torch.isfinite(loss):
            nan_count += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_m = m

        if step_idx == 1 or step_idx % max(10, steps // 5) == 0 or step_idx == steps:
            print(
                f"  [{arm_name:26s}] step {step_idx:4d}/{steps} | loss={m['total']:.3f} | "
                f"anc={m.get('anchor_acc', 0.0)*100:.1f}% | caus={m.get('causal_top1', m.get('ebm_top1', 0.0))*100:.1f}% | "
                f"ppl={m.get('act_ppl', 0.0):.1f}/{cfg.n_actions} | sens={m.get('act_sens', 0.0):.3f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
    return model, {
        "steps": int(steps),
        "train_sec": round(wall, 2),
        "ms_per_step": round(1000.0 * wall / max(1, steps), 2),
        "peak_vram_mb": round(peak_vram, 1),
        "nan_count": int(nan_count),
        "final_metrics": {k: round(float(v), 4) for k, v in last_m.items()},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    device = torch.device(args.device)
    steps = 40 if args.smoke else int(args.steps)
    bs = 32 if args.smoke else int(args.batch_size)
    n_tr = 512 if args.smoke else 16000
    n_eval = 100 if args.smoke else 1000
    n_br = 60 if args.smoke else 400
    n_h2 = 50 if args.smoke else 300
    n_h3 = 40 if args.smoke else 200

    print(f"=== Phase Z2 Stage Z2-3: Hidden-Operator Causal State World (device={device}, steps={steps}) ===", flush=True)
    sw = generate_state_world_dataset(
        n_train=n_tr,
        n_val=n_eval,
        n_test_id=n_eval,
        n_test_ood=n_eval,
        seq_len=8,
        max_bytes=32,
        seed=2026,
    )

    c3_id, c3_id_raw = eval_char3gram_state_world(sw["test_id"], n_bridge=n_br)
    c3_ood, c3_ood_raw = eval_char3gram_state_world(sw["test_ood"], n_bridge=n_br)
    print(
        f"  [B0_Char3gram | ID ] Viol AUROC={c3_id['digit1_violation']['auroc']:.3f} | "
        f"Swap={c3_id['causal_swap']['acc_pct']:.1f}% | Bridge64 R@1={c3_id['hard_bridge64']['r1_pct']:.1f}% (valid={c3_id['hard_bridge64']['phys_valid_top1_pct']:.1f}%)",
        flush=True,
    )

    base_kw = dict(max_step_bytes=32, d_latent=256, d_model=256, n_layers=4, mem_heads=4, mem_dim=32, d_ff=512, energy_hidden=256, action_hidden=256, n_actions=32, d_action=24)
    arms_spec = [
        ("SW_M0_DetMSE_Anchor", CalciteEWMv2Config(mode="det_mse", use_step_anchor=True, use_action_head=False, **base_kw)),
        ("SW_M1_PureJoint_NoAnchor", CalciteEWMv2Config(mode="factorized_ebm", use_step_anchor=False, use_action_head=True, **base_kw)),
        ("SW_M2_SingleEBM_Action", CalciteEWMv2Config(mode="single_ebm", use_step_anchor=True, use_action_head=True, **base_kw)),
        ("SW_M3_CalciteEWM_v2_Full", CalciteEWMv2Config(mode="factorized_ebm", use_step_anchor=True, use_action_head=True, **base_kw)),
    ]

    out_json = OUT_DIR / ("smoke_z2_stage3.json" if args.smoke else "phase_z2_stage3_state_world.json")
    results: dict[str, Any] = {
        "phase": "Phase Z2 Stage Z2-3 (Hidden-Operator Non-Reversible State World & Action-Space Planning)",
        "smoke": bool(args.smoke),
        "device": str(device),
        "world_meta": sw["meta"],
        "controls": {"B0_Char3gram_ID": c3_id, "B0_Char3gram_OOD": c3_ood},
        "arms": {},
        "paired_sign_tests": {},
    }
    raw_id_store: dict[str, dict[str, list[float]]] = {}
    raw_ood_store: dict[str, dict[str, list[float]]] = {}

    for arm_name, cfg in arms_spec:
        print(f"\n--- Training {arm_name} ---", flush=True)
        model, tr_meta = train_state_world_arm(arm_name, cfg, sw["train"], device, steps=steps, batch_size=bs)
        id_res, id_raw = eval_model_state_world(model, sw["test_id"], device, n_bridge=n_br, n_plan_h2=n_h2, n_plan_h3=n_h3, max_bytes=32)
        ood_res, ood_raw = eval_model_state_world(model, sw["test_ood"], device, n_bridge=n_br, n_plan_h2=n_h2, n_plan_h3=n_h3, max_bytes=32)

        raw_id_store[arm_name] = id_raw
        raw_ood_store[arm_name] = ood_raw
        results["arms"][arm_name] = {"train": tr_meta, "test_id": id_res, "test_ood": ood_res}
        results["paired_sign_tests"][f"{arm_name}_vs_B0_Char3gram_ID"] = {
            k: paired_sign_test(c3_id_raw[k], id_raw[k]) for k in c3_id_raw
        }
        results["paired_sign_tests"][f"{arm_name}_vs_B0_Char3gram_OOD"] = {
            k: paired_sign_test(c3_ood_raw[k], ood_raw[k]) for k in c3_ood_raw
        }

        h2 = id_res.get("open_bank_plan_h2", {})
        h3 = id_res.get("open_bank_plan_h3", {})
        h2_str = (
            f" | H2 Valid: K64={h2['action_k64_beam']['phys_valid_2step_pct']:.1f}% vs K1={h2['action_k1_blind']['phys_valid_2step_pct']:.1f}% vs Mid={h2['own_encoder_midpoint']['phys_valid_2step_pct']:.1f}%"
            if h2
            else ""
        )
        h3_str = (
            f" | H3 Valid: K64={h3['action_k64_beam_phys_valid_3step_pct']:.1f}% vs Lerp={h3['own_lerp_phys_valid_3step_pct']:.1f}%"
            if h3
            else ""
        )
        print(
            f"  [ID  {arm_name:25s}] Viol AUROC={id_res['digit1_violation']['auroc']:.3f} | Swap={id_res['causal_swap']['acc_pct']:.1f}% | "
            f"OpNMI={id_res['unsupervised_op_discovery_nmi']} | Bridge64 R@1={id_res['hard_bridge64']['model_r1_pct']:.1f}% "
            f"(valid={id_res['hard_bridge64']['model_phys_valid_top1_pct']:.1f}% vs mid={id_res['hard_bridge64']['own_midpoint_phys_valid_top1_pct']:.1f}%){h2_str}{h3_str}",
            flush=True,
        )
        print(
            f"  [OOD {arm_name:25s}] Viol AUROC={ood_res['digit1_violation']['auroc']:.3f} | Swap={ood_res['causal_swap']['acc_pct']:.1f}% | "
            f"OpNMI={ood_res['unsupervised_op_discovery_nmi']} | Bridge64 R@1={ood_res['hard_bridge64']['model_r1_pct']:.1f}% "
            f"(valid={ood_res['hard_bridge64']['model_phys_valid_top1_pct']:.1f}% vs mid={ood_res['hard_bridge64']['own_midpoint_phys_valid_top1_pct']:.1f}%)",
            flush=True,
        )

        atomic_save_json(out_json, results)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for a_n, b_n in [
        ("SW_M0_DetMSE_Anchor", "SW_M3_CalciteEWM_v2_Full"),
        ("SW_M1_PureJoint_NoAnchor", "SW_M3_CalciteEWM_v2_Full"),
        ("SW_M2_SingleEBM_Action", "SW_M3_CalciteEWM_v2_Full"),
    ]:
        results["paired_sign_tests"][f"{b_n}_vs_{a_n}_ID"] = {
            k: paired_sign_test(raw_id_store[a_n][k], raw_id_store[b_n][k]) for k in raw_id_store[a_n]
        }
        results["paired_sign_tests"][f"{b_n}_vs_{a_n}_OOD"] = {
            k: paired_sign_test(raw_ood_store[a_n][k], raw_ood_store[b_n][k]) for k in raw_ood_store[a_n]
        }

    atomic_save_json(out_json, results)
    print(f"\n[Stage Z2-3] COMPLETE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
