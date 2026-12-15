"""
Phase Z2 Stage Z2-2 — Clean GSM8K Reasoning, Arithmetic Breakthrough & Action Planning
(`scripts/phase_z2/run_z2_stage2_gsm8k.py`).

Tests directly whether unfreezing the fast byte-step encoder (`FastByteStepEncoder + StepByteAnchor`)
+ `FactorizedEnergyHead (E_compat + E_causal)` + `LatentActionWorldHead`:
1. Breaks the `EmbeddingGemma-2` arithmetic wall (`cos = 0.9821`, `NumCorrupt AUROC = 0.517`),
2. Breaks the `CrossSub` vs `Swap` Pareto trade-off inside ONE unified model,
3. Beats ALL 0-param controls (`B0_Char3gram_Prev/PrefixMean`, `B0_OwnEnc_Prev/PrefixMean`, and
   Phase Z's `B0_EmbGemma_Prev/PrefixMean`) on strictly real steps (NO `final_sent`, `tie = 0.5`,
   exact symmetric `paired_sign_test`),
4. Separates cross-step repeated-number detection (`n=943`) from isolated-number detection (`n=376`).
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
from scripts.phase_z.prepare_latent_corpus import corrupt_gsm8k_step_numeric
from scripts.phase_z2.data_v2 import (
    auroc_from_scores,
    build_or_load_gsm8k_byte_corpus,
    paired_sign_test,
    score_char3gram_trajectory,
)
from scripts.phase_z2.ewm_v2_core import (
    CalciteEWMv2,
    CalciteEWMv2Config,
    encode_strings_to_byte_tensor,
    plan_latent_action_beam,
    score_trajectory_v2,
)
from scripts.phase_z2.run_z2_stage1_multidomain import OUT_DIR, atomic_save_json


def _tie_win(e_good: float, e_bad: float, eps: float = 1e-9) -> float:
    if e_good < e_bad - eps:
        return 1.0
    if abs(e_good - e_bad) <= eps:
        return 0.5
    return 0.0


def _sample_gsm8k_batch(
    split_pack: dict[str, Any],
    item_indices: list[int],
    *,
    max_steps: int = 14,
    include_num_corrupt: bool = False,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    bytes_all: torch.Tensor = split_pack["bytes"]
    items = split_pack["items"]
    L_b = int(bytes_all.size(1))
    B = len(item_indices)

    out = torch.zeros((B, max_steps, L_b), dtype=torch.int16)
    mask = torch.zeros((B, max_steps), dtype=torch.bool)
    cb = torch.zeros((B, max_steps, 2, L_b), dtype=torch.int16) if include_num_corrupt else None
    cm = torch.zeros((B, max_steps, 2), dtype=torch.bool) if include_num_corrupt else None

    for bi, idx in enumerate(item_indices):
        it = items[idx]
        q_st, q_len = int(it["q_start"]), int(it["q_len"])
        s_st, s_len = int(it["s_start"]), int(it["s_len"])
        seq_rows = torch.cat([bytes_all[q_st : q_st + q_len], bytes_all[s_st : s_st + s_len]], dim=0)
        L = min(max_steps, int(seq_rows.size(0)))
        out[bi, :L] = seq_rows[:L]
        mask[bi, :L] = True

        if include_num_corrupt and cb is not None and cm is not None:
            # Generate up to 2 fresh numeric corruptions per valid reasoning step (train_fit ONLY!)
            for si, st_txt in enumerate(it["steps"]):
                pos = q_len + si
                if pos >= L:
                    break
                c_txts: list[str] = []
                for _k in range(2):
                    ct, ok = corrupt_gsm8k_step_numeric(st_txt, rng)
                    if ok:
                        c_txts.append(ct)
                if c_txts:
                    enc_c = encode_strings_to_byte_tensor(c_txts, max_bytes=L_b)
                    for ki in range(len(c_txts)):
                        cb[bi, pos, ki] = enc_c[ki]
                        cm[bi, pos, ki] = True

    return out, mask, cb, cm


def _build_gsm8k_eval_pairs(split_pack: dict[str, Any], seed: int = 2026) -> list[dict[str, Any]]:
    """Precompute deterministic cross-problem hard substitution indices once (identical across all arms)."""
    items = split_pack["items"]
    n = len(items)
    rng = random.Random(seed + 888)
    out: list[dict[str, Any]] = []
    for i, it in enumerate(items):
        s_len = int(it["s_len"])
        swap_k = max(0, min(s_len - 2, (s_len - 1) // 2)) if s_len >= 2 else -1
        sub_k = max(0, min(s_len - 1, s_len // 2))
        other_i = (i + rng.randint(1, max(1, n - 1))) % n
        other_it = items[other_i]
        other_s = rng.randrange(int(other_it["s_len"]))
        miss_k = s_len // 2 if s_len >= 3 else -1
        out.append(
            {
                "idx": i,
                "swap_k": swap_k,
                "sub_k": sub_k,
                "other_i": other_i,
                "other_s": other_s,
                "miss_k": miss_k,
            }
        )
    return out


def eval_char3gram_gsm8k(
    split_pack: dict[str, Any],
    eval_spec: list[dict[str, Any]],
    mode: str = "prev",
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    items = split_pack["items"]

    sw_sum, sw_max, sw_g_m, sw_b_m, sw_g_x, sw_b_x = [], [], [], [], [], []
    cr_sum, cr_max, cr_loc, cr_g_m, cr_b_m, cr_g_x, cr_b_x = [], [], [], [], [], [], []
    nm_sum, nm_max, nm_loc, nm_g_m, nm_b_m, nm_g_x, nm_b_x = [], [], [], [], [], [], []
    nm_rep_max, nm_iso_max = [], []
    nm_rep_gx, nm_rep_bx, nm_iso_gx, nm_iso_bx = [], [], [], []
    ms_mean, ms_max = [], []

    for sp in eval_spec:
        it = items[sp["idx"]]
        q_sents = it["q_sents"]
        steps = it["steps"]
        q_len = len(q_sents)
        true_seq = q_sents + steps
        e_true = score_char3gram_trajectory(true_seq, mode=mode)
        # Step-only energies (edges entering reasoning steps `q_len .. q_len+s_len-1`)
        st_true = e_true[q_len - 1 :]
        sum_t = float(sum(st_true))
        mean_t = sum_t / max(1, len(st_true))
        max_t = float(max(st_true))

        # 1. Internal Step Swap
        if sp["swap_k"] >= 0:
            k = sp["swap_k"]
            bad_steps = list(steps)
            bad_steps[k], bad_steps[k + 1] = bad_steps[k + 1], bad_steps[k]
            st_bad = score_char3gram_trajectory(q_sents + bad_steps, mode=mode)[q_len - 1 :]
            sum_b, max_b = float(sum(st_bad)), float(max(st_bad))
            sw_sum.append(_tie_win(sum_t, sum_b))
            sw_max.append(_tie_win(max_t, max_b))
            sw_g_m.append(mean_t)
            sw_b_m.append(sum_b / max(1, len(st_bad)))
            sw_g_x.append(max_t)
            sw_b_x.append(max_b)

        # 2. Cross-Problem Hard Sub
        sk = sp["sub_k"]
        other_txt = items[sp["other_i"]]["steps"][sp["other_s"]]
        bad_sub = list(steps)
        bad_sub[sk] = other_txt
        st_sub = score_char3gram_trajectory(q_sents + bad_sub, mode=mode)[q_len - 1 :]
        sum_s, max_s = float(sum(st_sub)), float(max(st_sub))
        cr_sum.append(_tie_win(sum_t, sum_s))
        cr_max.append(_tie_win(max_t, max_s))
        cr_loc.append(1.0 if int(np.argmax(st_sub)) == sk else 0.0)
        cr_g_m.append(mean_t)
        cr_b_m.append(sum_s / max(1, len(st_sub)))
        cr_g_x.append(max_t)
        cr_b_x.append(max_s)

        # 3. Numeric Corruption
        ck = int(it["corrupt_step_pos"])
        bad_num = list(steps)
        bad_num[ck] = it["corrupt_text"]
        st_num = score_char3gram_trajectory(q_sents + bad_num, mode=mode)[q_len - 1 :]
        sum_n, max_n = float(sum(st_num)), float(max(st_num))
        w_nmax = _tie_win(max_t, max_n)
        nm_sum.append(_tie_win(sum_t, sum_n))
        nm_max.append(w_nmax)
        nm_loc.append(1.0 if int(np.argmax(st_num)) == ck else 0.0)
        nm_g_m.append(mean_t)
        nm_b_m.append(sum_n / max(1, len(st_num)))
        nm_g_x.append(max_t)
        nm_b_x.append(max_n)
        if it["corrupt_num_repeats_later"]:
            nm_rep_max.append(w_nmax)
            nm_rep_gx.append(max_t)
            nm_rep_bx.append(max_n)
        else:
            nm_iso_max.append(w_nmax)
            nm_iso_gx.append(max_t)
            nm_iso_bx.append(max_n)

        # 4. Missing Step
        if sp["miss_k"] >= 0:
            mk = sp["miss_k"]
            bad_m = steps[:mk] + steps[mk + 1 :]
            st_m = score_char3gram_trajectory(q_sents + bad_m, mode=mode)[q_len - 1 :]
            ms_mean.append(_tie_win(mean_t, float(np.mean(st_m))))
            ms_max.append(_tie_win(max_t, float(max(st_m))))

    summary = {
        "internal_step_swap": {
            "n": len(sw_sum),
            "pair_sum_pct": round(100.0 * float(np.mean(sw_sum)), 2),
            "pair_max_pct": round(100.0 * float(np.mean(sw_max)), 2),
            "auroc_mean": round(auroc_from_scores(sw_b_m, sw_g_m), 4),
            "auroc_max": round(auroc_from_scores(sw_b_x, sw_g_x), 4),
        },
        "cross_problem_hard_sub": {
            "n": len(cr_sum),
            "pair_sum_pct": round(100.0 * float(np.mean(cr_sum)), 2),
            "pair_max_pct": round(100.0 * float(np.mean(cr_max)), 2),
            "auroc_mean": round(auroc_from_scores(cr_b_m, cr_g_m), 4),
            "auroc_max": round(auroc_from_scores(cr_b_x, cr_g_x), 4),
            "loc_acc_pct": round(100.0 * float(np.mean(cr_loc)), 2),
        },
        "numeric_corruption": {
            "n": len(nm_sum),
            "pair_sum_pct": round(100.0 * float(np.mean(nm_sum)), 2),
            "pair_max_pct": round(100.0 * float(np.mean(nm_max)), 2),
            "auroc_mean": round(auroc_from_scores(nm_b_m, nm_g_m), 4),
            "auroc_max": round(auroc_from_scores(nm_b_x, nm_g_x), 4),
            "loc_acc_pct": round(100.0 * float(np.mean(nm_loc)), 2),
            "repeated_num_n": len(nm_rep_max),
            "repeated_num_max_pct": round(100.0 * float(np.mean(nm_rep_max)), 2),
            "repeated_num_auroc_max": round(auroc_from_scores(nm_rep_bx, nm_rep_gx), 4),
            "isolated_num_n": len(nm_iso_max),
            "isolated_num_max_pct": round(100.0 * float(np.mean(nm_iso_max)), 2),
            "isolated_num_auroc_max": round(auroc_from_scores(nm_iso_bx, nm_iso_gx), 4),
        },
        "missing_logical_step": {
            "n": len(ms_mean),
            "pair_mean_pct": round(100.0 * float(np.mean(ms_mean)), 2),
            "pair_max_pct": round(100.0 * float(np.mean(ms_max)), 2),
        },
    }
    raw = {
        "swap_sum": sw_sum,
        "swap_max": sw_max,
        "cross_sum": cr_sum,
        "cross_max": cr_max,
        "cross_loc": cr_loc,
        "num_sum": nm_sum,
        "num_max": nm_max,
        "miss_mean": ms_mean,
        "miss_max": ms_max,
    }
    return summary, raw


@torch.no_grad()
def eval_model_gsm8k(
    model: CalciteEWMv2,
    split_pack: dict[str, Any],
    eval_spec: list[dict[str, Any]],
    device: torch.device,
    *,
    score_channel: str = "e_total",
    eval_own_enc_controls: bool = False,
    n_plan: int = 250,
    seed: int = 2026,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """
    Encode all strings in `split_pack` once through `model.encoder` (strictly per-step independent),
    measure `cos_true_vs_corrupt_mean`, then score all Clean GSM8K tasks + optional Action Bridge Planning.
    """
    model.eval()
    all_b: torch.Tensor = split_pack["bytes"]
    N = int(all_b.size(0))
    z_chunks: list[torch.Tensor] = []
    use_amp = device.type == "cuda"
    for i in range(0, N, 512):
        xb = all_b[i : i + 512].to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            z_chunks.append(model.encoder(xb).float())
    z_all = torch.cat(z_chunks, dim=0)  # (N, D) on device FP32

    items = split_pack["items"]
    cos_tc: list[float] = []
    for it in items:
        if it["corrupt_ok"]:
            zt = z_all[it["s_start"] + it["corrupt_step_pos"]]
            zc = z_all[it["corrupt_idx"]]
            cos_tc.append(float((zt * zc).sum().item()))

    def _step_energies(z_seq: torch.Tensor, q_len: int, mode_override: str | None = None) -> list[float]:
        ch = mode_override or score_channel
        if ch == "own_enc_prev":
            e = 1.0 - (z_seq[:-1] * z_seq[1:]).sum(dim=-1)
            return e[q_len - 1 :].tolist()
        if ch == "own_enc_prefix_mean":
            out_e = []
            for t in range(q_len, z_seq.size(0)):
                pm = F.normalize(z_seq[:t].mean(dim=0), p=2, dim=-1, eps=1e-6)
                out_e.append(float(1.0 - (pm * z_seq[t]).sum().item()))
            return out_e
        sc = score_trajectory_v2(model, z_seq.unsqueeze(0))
        e = sc[ch][0]
        return e[q_len - 1 :].tolist()

    def _run_channel(ch_name: str) -> tuple[dict[str, Any], dict[str, list[float]]]:
        sw_sum, sw_max, sw_g_m, sw_b_m, sw_g_x, sw_b_x = [], [], [], [], [], []
        cr_sum, cr_max, cr_loc, cr_g_m, cr_b_m, cr_g_x, cr_b_x = [], [], [], [], [], [], []
        nm_sum, nm_max, nm_loc, nm_g_m, nm_b_m, nm_g_x, nm_b_x = [], [], [], [], [], [], []
        nm_rep_max, nm_iso_max = [], []
        nm_rep_gx, nm_rep_bx, nm_iso_gx, nm_iso_bx = [], [], [], []
        ms_mean, ms_max = [], []

        for sp in eval_spec:
            it = items[sp["idx"]]
            q_st, q_len = int(it["q_start"]), int(it["q_len"])
            s_st, s_len = int(it["s_start"]), int(it["s_len"])
            zq = z_all[q_st : q_st + q_len]
            zs = z_all[s_st : s_st + s_len]
            z_true = torch.cat([zq, zs], dim=0)

            st_true = _step_energies(z_true, q_len, ch_name)
            sum_t = float(sum(st_true))
            mean_t = sum_t / max(1, len(st_true))
            max_t = float(max(st_true))

            if sp["swap_k"] >= 0:
                k = sp["swap_k"]
                z_sw = z_true.clone()
                z_sw[q_len + k] = zs[k + 1]
                z_sw[q_len + k + 1] = zs[k]
                st_b = _step_energies(z_sw, q_len, ch_name)
                sum_b, max_b = float(sum(st_b)), float(max(st_b))
                sw_sum.append(_tie_win(sum_t, sum_b))
                sw_max.append(_tie_win(max_t, max_b))
                sw_g_m.append(mean_t)
                sw_b_m.append(sum_b / max(1, len(st_b)))
                sw_g_x.append(max_t)
                sw_b_x.append(max_b)

            sk = sp["sub_k"]
            oth = items[sp["other_i"]]
            z_sub = z_true.clone()
            z_sub[q_len + sk] = z_all[int(oth["s_start"]) + sp["other_s"]]
            st_s = _step_energies(z_sub, q_len, ch_name)
            sum_s, max_s = float(sum(st_s)), float(max(st_s))
            cr_sum.append(_tie_win(sum_t, sum_s))
            cr_max.append(_tie_win(max_t, max_s))
            cr_loc.append(1.0 if int(np.argmax(st_s)) == sk else 0.0)
            cr_g_m.append(mean_t)
            cr_b_m.append(sum_s / max(1, len(st_s)))
            cr_g_x.append(max_t)
            cr_b_x.append(max_s)

            ck = int(it["corrupt_step_pos"])
            z_num = z_true.clone()
            z_num[q_len + ck] = z_all[int(it["corrupt_idx"])]
            st_n = _step_energies(z_num, q_len, ch_name)
            sum_n, max_n = float(sum(st_n)), float(max(st_n))
            w_nmax = _tie_win(max_t, max_n)
            nm_sum.append(_tie_win(sum_t, sum_n))
            nm_max.append(w_nmax)
            nm_loc.append(1.0 if int(np.argmax(st_n)) == ck else 0.0)
            nm_g_m.append(mean_t)
            nm_b_m.append(sum_n / max(1, len(st_n)))
            nm_g_x.append(max_t)
            nm_b_x.append(max_n)
            if it["corrupt_num_repeats_later"]:
                nm_rep_max.append(w_nmax)
                nm_rep_gx.append(max_t)
                nm_rep_bx.append(max_n)
            else:
                nm_iso_max.append(w_nmax)
                nm_iso_gx.append(max_t)
                nm_iso_bx.append(max_n)

            if sp["miss_k"] >= 0:
                mk = sp["miss_k"]
                z_m = torch.cat([zq, zs[:mk], zs[mk + 1 :]], dim=0)
                st_m = _step_energies(z_m, q_len, ch_name)
                ms_mean.append(_tie_win(mean_t, float(np.mean(st_m))))
                ms_max.append(_tie_win(max_t, float(max(st_m))))

        summ = {
            "cos_true_vs_corrupt_mean": round(float(np.mean(cos_tc)) if cos_tc else 0.0, 4),
            "internal_step_swap": {
                "n": len(sw_sum),
                "pair_sum_pct": round(100.0 * float(np.mean(sw_sum)), 2),
                "pair_max_pct": round(100.0 * float(np.mean(sw_max)), 2),
                "auroc_mean": round(auroc_from_scores(sw_b_m, sw_g_m), 4),
                "auroc_max": round(auroc_from_scores(sw_b_x, sw_g_x), 4),
            },
            "cross_problem_hard_sub": {
                "n": len(cr_sum),
                "pair_sum_pct": round(100.0 * float(np.mean(cr_sum)), 2),
                "pair_max_pct": round(100.0 * float(np.mean(cr_max)), 2),
                "auroc_mean": round(auroc_from_scores(cr_b_m, cr_g_m), 4),
                "auroc_max": round(auroc_from_scores(cr_b_x, cr_g_x), 4),
                "loc_acc_pct": round(100.0 * float(np.mean(cr_loc)), 2),
            },
            "numeric_corruption": {
                "n": len(nm_sum),
                "pair_sum_pct": round(100.0 * float(np.mean(nm_sum)), 2),
                "pair_max_pct": round(100.0 * float(np.mean(nm_max)), 2),
                "auroc_mean": round(auroc_from_scores(nm_b_m, nm_g_m), 4),
                "auroc_max": round(auroc_from_scores(nm_b_x, nm_g_x), 4),
                "loc_acc_pct": round(100.0 * float(np.mean(nm_loc)), 2),
                "repeated_num_n": len(nm_rep_max),
                "repeated_num_max_pct": round(100.0 * float(np.mean(nm_rep_max)), 2),
                "repeated_num_auroc_max": round(auroc_from_scores(nm_rep_bx, nm_rep_gx), 4),
                "isolated_num_n": len(nm_iso_max),
                "isolated_num_max_pct": round(100.0 * float(np.mean(nm_iso_max)), 2),
                "isolated_num_auroc_max": round(auroc_from_scores(nm_iso_bx, nm_iso_gx), 4),
            },
            "missing_logical_step": {
                "n": len(ms_mean),
                "pair_mean_pct": round(100.0 * float(np.mean(ms_mean)), 2),
                "pair_max_pct": round(100.0 * float(np.mean(ms_max)), 2),
            },
        }
        raw = {
            "swap_sum": sw_sum,
            "swap_max": sw_max,
            "cross_sum": cr_sum,
            "cross_max": cr_max,
            "cross_loc": cr_loc,
            "num_sum": nm_sum,
            "num_max": nm_max,
            "miss_mean": ms_mean,
            "miss_max": ms_max,
        }
        return summ, raw

    main_summ, main_raw = _run_channel(score_channel)

    # For Factorized EBM also log orthogonal channels (`e_compat`, `e_causal`)
    if model.cfg.mode == "factorized_ebm":
        com_s, _ = _run_channel("e_compat")
        cau_s, _ = _run_channel("e_causal")
        main_summ["factor_channels"] = {
            "e_compat_cross_max_pct": com_s["cross_problem_hard_sub"]["pair_max_pct"],
            "e_compat_cross_auroc_max": com_s["cross_problem_hard_sub"]["auroc_max"],
            "e_compat_cross_loc_pct": com_s["cross_problem_hard_sub"]["loc_acc_pct"],
            "e_causal_swap_max_pct": cau_s["internal_step_swap"]["pair_max_pct"],
            "e_causal_swap_auroc_max": cau_s["internal_step_swap"]["auroc_max"],
            "e_causal_num_auroc_max": cau_s["numeric_corruption"]["auroc_max"],
            "e_causal_num_max_pct": cau_s["numeric_corruption"]["pair_max_pct"],
        }

    if eval_own_enc_controls:
        p_s, _ = _run_channel("own_enc_prev")
        pm_s, _ = _run_channel("own_enc_prefix_mean")
        main_summ["own_encoder_controls"] = {
            "prev": p_s,
            "prefix_mean": pm_s,
        }

    # GSM8K Action-Space Bridge Planning H=2 (real held-out step retrieval)
    if model.action_head is not None and n_plan > 0:
        rng_p = random.Random(seed + 555)
        step_bank_ids = [it["s_start"] + j for it in items for j in range(it["s_len"])]
        bank_z = z_all.index_select(0, torch.tensor(step_bank_ids, device=device, dtype=torch.long))
        id_to_bank = {sid: bi for bi, sid in enumerate(step_bank_ids)}

        elig = [i for i, it in enumerate(items) if it["s_len"] >= 3]
        rng_p.shuffle(elig)
        k1_r5, k1_r20, k64_r5, k64_r20, mid_r5, mid_r20 = [], [], [], [], [], []
        for idx in elig[:n_plan]:
            it = items[idx]
            q_st, q_len = int(it["q_start"]), int(it["q_len"])
            s_st = int(it["s_start"])
            z_pref = torch.cat([z_all[q_st : q_st + q_len], z_all[s_st : s_st + 1]], dim=0).unsqueeze(0)
            gt_sid = s_st + 1
            goal_sid = s_st + 2
            z_goal = z_all[goal_sid].unsqueeze(0)
            z_t = z_all[s_st]

            out1 = plan_latent_action_beam(model, z_pref, z_goal, horizon=2, expand_k=1, prior_weight=0.25)
            out64 = plan_latent_action_beam(model, z_pref, z_goal, horizon=2, expand_k=model.cfg.n_actions, prior_weight=0.25)
            z_mid = F.normalize(z_t + z_all[goal_sid], p=2, dim=-1, eps=1e-6)

            for z_pred, r5_l, r20_l in [
                (out1["best_bridges"][0, 0], k1_r5, k1_r20),
                (out64["best_bridges"][0, 0], k64_r5, k64_r20),
                (z_mid, mid_r5, mid_r20),
            ]:
                sims = torch.matmul(bank_z, z_pred)
                sims[id_to_bank[s_st]] = -1e4
                sims[id_to_bank[goal_sid]] = -1e4
                gt_bi = id_to_bank[gt_sid]
                rk = int((sims > sims[gt_bi]).sum().item()) + 1
                r5_l.append(1.0 if rk <= 5 else 0.0)
                r20_l.append(1.0 if rk <= 20 else 0.0)

        main_summ["action_plan_h2_gsm8k"] = {
            "n": len(k64_r5),
            "k1_r5_pct": round(100.0 * float(np.mean(k1_r5)), 2),
            "k1_r20_pct": round(100.0 * float(np.mean(k1_r20)), 2),
            "k64_r5_pct": round(100.0 * float(np.mean(k64_r5)), 2),
            "k64_r20_pct": round(100.0 * float(np.mean(k64_r20)), 2),
            "own_midpoint_r5_pct": round(100.0 * float(np.mean(mid_r5)), 2),
            "own_midpoint_r20_pct": round(100.0 * float(np.mean(mid_r20)), 2),
            "sign_k64_vs_k1_r20": paired_sign_test(k1_r20, k64_r20),
            "sign_k64_vs_midpoint_r20": paired_sign_test(mid_r20, k64_r20),
        }

    return main_summ, main_raw


def adapt_gsm8k_arm(
    arm_name: str,
    cfg: CalciteEWMv2Config,
    init_ckpt: Path | None,
    train_pack: dict[str, Any],
    device: torch.device,
    *,
    steps: int = 600,
    batch_size: int = 48,
    base_lr: float = 6e-4,
    include_num_corrupt: bool = False,
    seed: int = 2026,
) -> tuple[CalciteEWMv2, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed + 31)

    model = CalciteEWMv2(cfg).to(device)
    if init_ckpt is not None and init_ckpt.is_file():
        ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=True)
    model.set_fast_kernels(device.type == "cuda")

    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=3.0,
        weight_decay=0.04,
        device=device.type,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
    )
    wsd = WSDLRSchedule(
        base_lr=base_lr,
        min_lr=base_lr * 0.05,
        total_steps=steps,
        warmup_steps=max(15, int(0.08 * steps)),
        decay_steps=max(30, int(0.25 * steps)),
    )

    n_items = int(train_pack["n_items"])
    order = list(range(n_items))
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
        b_ids = order[pos : pos + batch_size]
        pos += batch_size

        xb_c, mk_c, cb_c, cm_c = _sample_gsm8k_batch(
            train_pack,
            b_ids,
            max_steps=14,
            include_num_corrupt=include_num_corrupt,
            rng=rng,
        )
        xb = xb_c.to(device, non_blocking=True)
        mk = mk_c.to(device, non_blocking=True)
        cb = cb_c.to(device, non_blocking=True) if cb_c is not None else None
        cm = cm_c.to(device, non_blocking=True) if cm_c is not None else None
        g_tau = 1.0 - 0.45 * (float(step_idx) / float(max(1, steps)))

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, m = model.compute_loss(xb, mk, corrupt_byte_ids=cb, corrupt_mask=cm, gumbel_tau=g_tau)
        if not torch.isfinite(loss):
            nan_count += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_m = m

        if step_idx == 1 or step_idx % max(10, steps // 4) == 0 or step_idx == steps:
            print(
                f"  [{arm_name:28s}] step {step_idx:4d}/{steps} | loss={m['total']:.3f} | "
                f"anc={m.get('anchor_acc', 0.0)*100:.1f}% | caus={m.get('causal_top1', m.get('ebm_top1', 0.0))*100:.1f}%",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
    meta = {
        "init_ckpt": init_ckpt.name if (init_ckpt is not None and init_ckpt.is_file()) else "random_scratch",
        "include_num_corrupt": bool(include_num_corrupt),
        "steps": int(steps),
        "train_sec": round(wall, 2),
        "peak_vram_mb": round(peak_vram, 1),
        "nan_count": int(nan_count),
        "final_metrics": {k: round(float(v), 4) for k, v in last_m.items()},
    }
    return model, meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    device = torch.device(args.device)
    steps = 30 if args.smoke else int(args.steps)
    bs = 16 if args.smoke else int(args.batch_size)
    n_plan = 40 if args.smoke else 250

    print(f"=== Phase Z2 Stage Z2-2: Clean GSM8K Reasoning & Arithmetic Suite (device={device}, steps={steps}) ===", flush=True)
    gm = build_or_load_gsm8k_byte_corpus()
    tr_pack = gm["train_fit"]
    dev_pack = gm["blind_dev"]
    te_pack = gm["test_vault"]

    dev_spec = _build_gsm8k_eval_pairs(dev_pack, seed=2026)
    te_spec = _build_gsm8k_eval_pairs(te_pack, seed=2026)
    if args.smoke:
        dev_spec = dev_spec[:80]
        te_spec = te_spec[:100]

    # 0-param surface/digit Char3gram controls
    c3_prev_te, c3_prev_raw = eval_char3gram_gsm8k(te_pack, te_spec, mode="prev")
    c3_pm_te, c3_pm_raw = eval_char3gram_gsm8k(te_pack, te_spec, mode="prefix_mean")
    print(
        f"  [B0_Char3gram_Prev      ] Swap={c3_prev_te['internal_step_swap']['pair_sum_pct']:.1f}/{c3_prev_te['internal_step_swap']['pair_max_pct']:.1f}% (auc={c3_prev_te['internal_step_swap']['auroc_max']:.3f}) | "
        f"Cross={c3_prev_te['cross_problem_hard_sub']['pair_max_pct']:.1f}% (auc={c3_prev_te['cross_problem_hard_sub']['auroc_max']:.3f}, loc={c3_prev_te['cross_problem_hard_sub']['loc_acc_pct']:.1f}%) | "
        f"Num={c3_prev_te['numeric_corruption']['pair_sum_pct']:.1f}/{c3_prev_te['numeric_corruption']['pair_max_pct']:.1f}% (auc={c3_prev_te['numeric_corruption']['auroc_max']:.3f}) | "
        f"Miss={c3_prev_te['missing_logical_step']['pair_mean_pct']:.1f}/{c3_prev_te['missing_logical_step']['pair_max_pct']:.1f}%",
        flush=True,
    )
    print(
        f"  [B0_Char3gram_PrefixMean] Swap={c3_pm_te['internal_step_swap']['pair_sum_pct']:.1f}/{c3_pm_te['internal_step_swap']['pair_max_pct']:.1f}% (auc={c3_pm_te['internal_step_swap']['auroc_max']:.3f}) | "
        f"Cross={c3_pm_te['cross_problem_hard_sub']['pair_max_pct']:.1f}% (auc={c3_pm_te['cross_problem_hard_sub']['auroc_max']:.3f}, loc={c3_pm_te['cross_problem_hard_sub']['loc_acc_pct']:.1f}%) | "
        f"Num={c3_pm_te['numeric_corruption']['pair_sum_pct']:.1f}/{c3_pm_te['numeric_corruption']['pair_max_pct']:.1f}% (auc={c3_pm_te['numeric_corruption']['auroc_max']:.3f}) | "
        f"Miss={c3_pm_te['missing_logical_step']['pair_mean_pct']:.1f}/{c3_pm_te['missing_logical_step']['pair_max_pct']:.1f}%",
        flush=True,
    )

    arms_spec = [
        (
            "Z2_A1_NoAnchor_SelfSup",
            CalciteEWMv2Config(mode="factorized_ebm", use_step_anchor=False, use_action_head=True),
            OUT_DIR / "stage1_V2_A1_PureJoint_NoAnchor.pt",
            False,
        ),
        (
            "Z2_A2_SingleEBM_SelfSup",
            CalciteEWMv2Config(mode="single_ebm", use_step_anchor=True, use_action_head=True),
            OUT_DIR / "stage1_V2_A2_Joint_SingleEBM.pt",
            False,
        ),
        (
            "Z2_A3_FactEBM_SelfSup",
            CalciteEWMv2Config(mode="factorized_ebm", use_step_anchor=True, use_action_head=True),
            OUT_DIR / "stage1_V2_A3_CalciteEWM_v2_Full.pt",
            False,
        ),
        (
            "Z2_A4_FactEBM_NumNeg",
            CalciteEWMv2Config(mode="factorized_ebm", use_step_anchor=True, use_action_head=True),
            OUT_DIR / "stage1_V2_A3_CalciteEWM_v2_Full.pt",
            True,
        ),
        (
            "Z2_A5_Scratch_FactEBM_NumNeg",
            CalciteEWMv2Config(mode="factorized_ebm", use_step_anchor=True, use_action_head=True),
            None,
            True,
        ),
    ]

    out_json = OUT_DIR / ("smoke_z2_stage2.json" if args.smoke else "phase_z2_stage2_gsm8k.json")
    results: dict[str, Any] = {
        "phase": "Phase Z2 Stage Z2-2 (Clean GSM8K Steps-Only Reasoning & Arithmetic Verification)",
        "smoke": bool(args.smoke),
        "device": str(device),
        "controls_test_vault": {
            "B0_Char3gram_Prev": c3_prev_te,
            "B0_Char3gram_PrefixMean": c3_pm_te,
        },
        "arms": {},
        "paired_sign_tests": {},
    }
    raw_store: dict[str, dict[str, list[float]]] = {}

    for arm_name, cfg, ckpt_path, use_num in arms_spec:
        print(f"\n--- Adapting {arm_name} ---", flush=True)
        model, meta = adapt_gsm8k_arm(
            arm_name,
            cfg,
            ckpt_path,
            tr_pack,
            device,
            steps=steps,
            batch_size=bs,
            include_num_corrupt=use_num,
        )
        dev_res, _ = eval_model_gsm8k(model, dev_pack, dev_spec, device, eval_own_enc_controls=False, n_plan=0)
        te_res, te_raw = eval_model_gsm8k(
            model,
            te_pack,
            te_spec,
            device,
            eval_own_enc_controls=(arm_name in ("Z2_A3_FactEBM_SelfSup", "Z2_A4_FactEBM_NumNeg")),
            n_plan=n_plan,
        )
        raw_store[arm_name] = te_raw
        results["arms"][arm_name] = {
            "meta": meta,
            "blind_dev": dev_res,
            "test_vault": te_res,
        }

        for ctrl_name, ctrl_raw in [("B0_Char3gram_Prev", c3_prev_raw), ("B0_Char3gram_PrefixMean", c3_pm_raw)]:
            results["paired_sign_tests"][f"{arm_name}_vs_{ctrl_name}"] = {
                k: paired_sign_test(ctrl_raw[k], te_raw[k]) for k in ctrl_raw
            }

        sw = te_res["internal_step_swap"]
        cr = te_res["cross_problem_hard_sub"]
        nm = te_res["numeric_corruption"]
        ms = te_res["missing_logical_step"]
        print(
            f"  [TEST {arm_name:28s}] cos_tc={te_res['cos_true_vs_corrupt_mean']:.4f} | "
            f"Swap={sw['pair_sum_pct']:.1f}/{sw['pair_max_pct']:.1f}% (auc={sw['auroc_max']:.3f}) | "
            f"Cross={cr['pair_sum_pct']:.1f}/{cr['pair_max_pct']:.1f}% (auc={cr['auroc_max']:.3f}, loc={cr['loc_acc_pct']:.1f}%) | "
            f"Num={nm['pair_sum_pct']:.1f}/{nm['pair_max_pct']:.1f}% (auc={nm['auroc_max']:.3f}, rep={nm['repeated_num_auroc_max']:.3f}, iso={nm['isolated_num_auroc_max']:.3f}, loc={nm['loc_acc_pct']:.1f}%) | "
            f"Miss={ms['pair_mean_pct']:.1f}/{ms['pair_max_pct']:.1f}%",
            flush=True,
        )

        atomic_save_json(out_json, results)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Cross-arm single-axis comparisons on test_vault
    for a_n, b_n in [
        ("Z2_A1_NoAnchor_SelfSup", "Z2_A3_FactEBM_SelfSup"),
        ("Z2_A2_SingleEBM_SelfSup", "Z2_A3_FactEBM_SelfSup"),
        ("Z2_A3_FactEBM_SelfSup", "Z2_A4_FactEBM_NumNeg"),
        ("Z2_A5_Scratch_FactEBM_NumNeg", "Z2_A4_FactEBM_NumNeg"),
    ]:
        results["paired_sign_tests"][f"{b_n}_vs_{a_n}"] = {
            k: paired_sign_test(raw_store[a_n][k], raw_store[b_n][k]) for k in raw_store[a_n]
        }

    atomic_save_json(out_json, results)
    print(f"\n[Stage Z2-2] COMPLETE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
