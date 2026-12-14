"""
Phase Z — Adversarial Falsifier Battery (`scripts/phase_z/run_phase_z_falsifiers.py`).

Directly executes all 4 killer falsification controls identified during adversarial epistemic audit:
  1. `Clean Bridge-64` (`ValMD`, `n=400`): excludes known endpoints `(z_t, z_goal)` BEFORE pooling,
     mines cross-doc distractors neutrally (50% nearest-to-gt + 50% random cross-doc, ZERO `mid_q`
     adversarial bias against `B0`), includes fair `Z1_DetMSE_BiDir` (`cos(z_hat, c) + cos(c, z_goal)`),
     and runs exact paired McNemar vs `B0_Midpoint_Cosine` on the clean pool.
  2. `Clean HardNext-6` (`ValMD`, `n=1000`): 100% REAL sentences only — removes BOTH `z_rep` and
     synthetic spherical centroid `z_mid` (`[z_{t+1}, z_{t-1}, z_{t-2}, z_{t+2}, hard_cross1, hard_cross2]`),
     exposing true non-synthetic causal next-step discrimination across all arms.
  3. `Clean GSM8K (No Synthetic final_sent + Tie=0.5 + Matched Init)` (`test_vault n=1,319`):
     evaluates reasoning steps ONLY (`steps[0..ns-1]`, stripping synthetic `"Therefore, the final
     answer is X."` spike that crippled `B0 max_energy`), resolves exact ties as `0.5`, computes
     true single-trajectory `AUROC` (`sum/mean` & `max`), logs exact `cos(true, corrupt)`, and runs
     a clean 2x2 matched-init adaptation (`Z3_Naive` vs `Z4_Pure` vs `Z4_NumNeg`, all starting from
     `stage1_Z3` AND `stage1b_Z5`) with exact McNemar for `Z3_vs_B0`, `Z4_vs_B0`, `NumNeg_vs_Pure`.
  4. `Continuous H=2/H=3 Trivial Controls`: measures `B0_CopyPrev` (`z_t`) and `B0_Midpoint`
     (`norm(z_t + z_goal)`) on exact same `ValMD` `n=250` tasks alongside `Z1` and `Z5(eps=0.40)`.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import faiss
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import save_json_atomic  # noqa: E402
from experiments.cram_gsm8k.gsm8k_cram_solver import wilson_95_ci  # noqa: E402
from scripts.phase_z.ewm_core import CalciteEWM, CalciteEWMConfig  # noqa: E402
from scripts.phase_z.run_phase_z_ewm_tournament import mcnemar_exact_p  # noqa: E402
from scripts.phase_z.run_phase_z_gsm8k_reasoning import _adapt_on_gsm8k  # noqa: E402


def _sync(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _cuda_cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _amp_ctx(device: str):
    if device == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _load_ckpt(path: Path, device: str) -> CalciteEWM:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = CalciteEWMConfig(**blob["cfg"])
    cfg.use_fast_kernels = (device == "cuda")
    m = CalciteEWM(cfg).to(device)
    m.load_state_dict(blob["state_dict"], strict=True)
    return m.eval()


def _win_tie_half(a: float, b: float, eps: float = 1e-9) -> float:
    if a < b - eps:
        return 1.0
    if abs(a - b) <= eps:
        return 0.5
    return 0.0


def paired_sign_test(w_a: list[float], w_b: list[float], eps: float = 1e-9) -> dict[str, Any]:
    """Exact two-sided paired sign test over `{0.0, 0.5, 1.0}` outcomes (reduces to McNemar on `{0, 1}`)."""
    assert len(w_a) == len(w_b)
    b_wins = sum(1 for a, b in zip(w_a, w_b) if (b - a) > eps)
    a_wins = sum(1 for a, b in zip(w_a, w_b) if (a - b) > eps)
    n_disc = b_wins + a_wins
    p = float(binomtest(b_wins, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "b_wins": int(b_wins),
        "a_wins": int(a_wins),
        "n_discordant": int(n_disc),
        "mean_diff_pct": round(100.0 * float(np.mean(w_b) - np.mean(w_a)), 2),
        "p_value": round(p, 6),
    }


@torch.no_grad()
def run_falsifier_1_clean_bridge64(
    models: dict[str, CalciteEWM | None],
    val_pack: dict[str, Any],
    *,
    device: str,
    n_tasks: int = 400,
    pool_size: int = 64,
    seed: int = 2026,
) -> dict[str, Any]:
    """Falsifier #1: Clean Bridge-64 with endpoints excluded beforehand & neutral cross-doc pool."""
    embs_all = val_pack["embeddings"].float().numpy()
    offs = val_pack["offsets"].numpy()
    n_docs = int(val_pack["n_docs"])
    D = int(embs_all.shape[1])

    embs_norm = np.ascontiguousarray(embs_all.astype(np.float32))
    faiss.normalize_L2(embs_norm)
    index = faiss.IndexFlatIP(D)
    index.add(embs_norm)

    rng = np.random.default_rng(seed + 888)
    eligible = [i for i in range(n_docs) if int(offs[i + 1] - offs[i]) >= 10]
    chosen = rng.choice(eligible, size=min(n_tasks, len(eligible)), replace=False)
    cuts = [int(rng.integers(3, int(offs[d + 1] - offs[d]) - 3)) for d in chosen]

    # Build clean 64-candidate pool: NO `z_t` and NO `z_goal`, neutral cross-doc distractors
    # (50% nearest to `z_gt` + 50% random cross-doc, zero adversarial mining against `B0_Midpoint`)
    tasks_data: list[tuple[int, int, np.ndarray]] = []
    n_total_sents = int(embs_norm.shape[0])
    for d_id, t_cut in zip(chosen, cuts):
        s0, s1 = int(offs[d_id]), int(offs[d_id + 1])
        gt_gid = s0 + t_cut + 1
        end_gids = {s0 + t_cut, s0 + t_cut + 2}
        same_other = [g for g in range(s0, s1) if g != gt_gid and g not in end_gids]
        need_cross = max(0, pool_size - 1 - len(same_other))
        n_hard = need_cross // 2
        n_rand = need_cross - n_hard

        # Hard cross-doc nearest to `z_gt` (neutral across all scoring functions)
        q_gt = embs_norm[gt_gid : gt_gid + 1]
        sims, ids = index.search(q_gt, n_hard + 40)
        hard_cross: list[int] = []
        used_gids = set([gt_gid] + same_other) | end_gids
        for sim_v, gid in zip(sims[0], ids[0]):
            gi = int(gid)
            if s0 <= gi < s1 or gi in used_gids or sim_v > 0.96:
                continue
            hard_cross.append(gi)
            used_gids.add(gi)
            if len(hard_cross) >= n_hard:
                break

        # Random cross-doc sentences
        rand_cross: list[int] = []
        while len(rand_cross) < n_rand:
            gi = int(rng.integers(0, n_total_sents))
            if s0 <= gi < s1 or gi in used_gids:
                continue
            rand_cross.append(gi)
            used_gids.add(gi)

        cand_gids = ([gt_gid] + same_other + hard_cross + rand_cross)[:pool_size]
        tasks_data.append((int(d_id), int(t_cut), embs_norm[cand_gids]))

    out: dict[str, Any] = {"n_tasks": len(tasks_data), "pool_size": pool_size, "models": {}, "paired_mcnemar_vs_B0": {}}
    raw_r1: dict[str, list[int]] = {}
    raw_r5: dict[str, list[int]] = {}

    for name, m in models.items():
        if m is not None:
            m.eval()
        r1_l, r5_l, mrr_l = [], [], []
        t0 = time.perf_counter()
        for d_id, t_cut, pool_np in tasks_data:
            s0, s1 = int(offs[d_id]), int(offs[d_id + 1])
            doc_t = torch.from_numpy(embs_norm[s0:s1]).to(device)
            z_ctx = doc_t[: t_cut + 1].unsqueeze(0)
            z_t = doc_t[t_cut]
            z_goal = doc_t[t_cut + 2]
            cands_t = torch.from_numpy(pool_np).to(device)
            P = int(cands_t.size(0))

            if name == "B0_Midpoint_Cosine":
                scores = (cands_t @ z_t) + (cands_t @ z_goal)
            elif name == "Z1_DetMSE_BiDir":
                assert m is not None and m.det_head is not None
                with _amp_ctx(device):
                    h_seq, _ = m.trunk(z_ctx)
                    z_hat = m.det_head(h_seq[:, -1], z_ctx[:, -1]).squeeze(0).float()
                scores = (cands_t @ z_hat) + (cands_t @ z_goal)
            elif name == "Z1_DetMSE_Blind":
                assert m is not None
                with _amp_ctx(device):
                    scores = m.score_next_candidates(z_ctx, cands_t, flow_probes=4)
            else:
                assert m is not None and m.energy_head is not None
                with _amp_ctx(device):
                    h0, st0 = m.trunk.prefill(z_ctx)
                    st_p = st0.repeat_interleave(P)
                    h_p = h0.repeat_interleave(P, dim=0)
                    e1 = m.energy_head(h_p, st_p.last_z, cands_t)
                    h1, _ = m.trunk.step(cands_t, st_p)
                    e2 = m.energy_head(h1, cands_t, z_goal.unsqueeze(0).expand(P, D))
                    scores = -(e1 + e2)

            rk = int((scores > scores[0]).sum().item()) + 1
            r1_l.append(int(rk == 1))
            r5_l.append(int(rk <= 5))
            mrr_l.append(1.0 / float(rk))

        _sync(device)
        dt = time.perf_counter() - t0
        raw_r1[name] = r1_l
        raw_r5[name] = r5_l
        n = len(r1_l)
        out["models"][name] = {
            "r1_pct": round(100.0 * sum(r1_l) / n, 2),
            "r1_ci95": [round(x, 2) for x in wilson_95_ci(sum(r1_l), n)],
            "r5_pct": round(100.0 * sum(r5_l) / n, 2),
            "mrr": round(float(np.mean(mrr_l)), 4),
            "ms_per_query": round(1000.0 * dt / n, 2),
        }
        print(
            f"  [F1 CleanBridge64 | {name:22s}] R@1={out['models'][name]['r1_pct']:5.2f}% "
            f"R@5={out['models'][name]['r5_pct']:5.2f}% MRR={out['models'][name]['mrr']:.4f}",
            flush=True,
        )

    for name in raw_r1:
        if name != "B0_Midpoint_Cosine":
            out["paired_mcnemar_vs_B0"][name] = {
                "r1": mcnemar_exact_p(raw_r1["B0_Midpoint_Cosine"], raw_r1[name]),
                "r5": mcnemar_exact_p(raw_r5["B0_Midpoint_Cosine"], raw_r5[name]),
            }
    if "Z5_Balanced_NoCD" in raw_r1 and "Z1_DetMSE_BiDir" in raw_r1:
        out["paired_mcnemar_Z5_vs_Z1_BiDir"] = {
            "r1": mcnemar_exact_p(raw_r1["Z1_DetMSE_BiDir"], raw_r1["Z5_Balanced_NoCD"]),
            "r5": mcnemar_exact_p(raw_r5["Z1_DetMSE_BiDir"], raw_r5["Z5_Balanced_NoCD"]),
        }
    return out


@torch.no_grad()
def run_falsifier_2_clean_hardnext6(
    models: dict[str, CalciteEWM | None],
    val_pack: dict[str, Any],
    *,
    device: str,
    n_probes: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Falsifier #2: 100% REAL sentences only (no `z_rep`, no synthetic `z_mid` centroid!):
    6-way next-step choice `[z_{t+1}, z_{t-1}, z_{t-2}, z_{t+2}, hard_cross1, hard_cross2]` (chance 16.67%).
    """
    rng = np.random.default_rng(seed + 17)
    n_docs = int(val_pack["n_docs"])
    embs_all = val_pack["embeddings"].float()
    offs = val_pack["offsets"].numpy()
    n_sents = int(embs_all.size(0))

    pool_idx = rng.choice(n_sents, size=min(1024, n_sents), replace=False)
    pool_z_dev = embs_all[pool_idx].to(device)
    pool_doc = np.searchsorted(offs[1:], pool_idx, side="right")

    eligible_docs = [i for i in range(n_docs) if int(offs[i + 1] - offs[i]) >= 8]
    chosen_docs = rng.choice(eligible_docs, size=min(n_probes, len(eligible_docs)), replace=False)

    # Pre-sample exact `(d_id, t)` once so every model sees identical probes
    probes = [(int(d_id), int(rng.integers(3, int(offs[d_id + 1] - offs[d_id]) - 3))) for d_id in chosen_docs]

    out: dict[str, Any] = {"n_probes": len(probes), "chance_pct": round(100.0 / 6.0, 2), "models": {}, "paired_mcnemar_vs_B0": {}}
    raw_hits: dict[str, list[int]] = {}

    for name, m in models.items():
        if m is not None:
            m.eval()
        hits: list[int] = []
        mrrs: list[float] = []
        for d_id, t in probes:
            s0, s1 = int(offs[d_id]), int(offs[d_id + 1])
            doc_z = embs_all[s0:s1].to(device)
            z_ctx = doc_z[: t + 1].unsqueeze(0)
            z_pos = doc_z[t + 1]

            sims_c = pool_z_dev @ z_pos
            same_m = torch.tensor(pool_doc == d_id, device=device, dtype=torch.bool)
            sims_c = sims_c.masked_fill(same_m | (sims_c > 0.96), -2.0)
            top2 = torch.topk(sims_c, k=2).indices
            cands6 = torch.stack(
                [z_pos, doc_z[t - 1], doc_z[t - 2], doc_z[t + 2], pool_z_dev[top2[0]], pool_z_dev[top2[1]]],
                dim=0,
            )
            if m is None:
                sc = cands6 @ doc_z[t]
            else:
                with _amp_ctx(device):
                    sc = m.score_next_candidates(z_ctx, cands6, flow_probes=4)
            rk = int((sc > sc[0]).sum().item()) + 1
            hits.append(int(rk == 1))
            mrrs.append(1.0 / float(rk))

        raw_hits[name] = hits
        n = len(hits)
        out["models"][name] = {
            "top1_pct": round(100.0 * sum(hits) / n, 2),
            "ci95": [round(x, 2) for x in wilson_95_ci(sum(hits), n)],
            "mrr": round(float(np.mean(mrrs)), 4),
        }
        print(
            f"  [F2 CleanHardNext6 | {name:22s}] Top1={out['models'][name]['top1_pct']:5.2f}% "
            f"MRR={out['models'][name]['mrr']:.4f}",
            flush=True,
        )

    for name in raw_hits:
        if name != "B0_RawEncoder_Cosine":
            out["paired_mcnemar_vs_B0"][name] = mcnemar_exact_p(raw_hits["B0_RawEncoder_Cosine"], raw_hits[name])
    return out


@torch.no_grad()
def _eval_gsm8k_clean_steps_only(
    model: CalciteEWM | None,
    split: dict[str, Any],
    *,
    b0_mode: str = "prev",
    device: str,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Falsifier #3 evaluator:
      - Strips synthetic trailing `final_sent` (`seq = seq[:-1]`), scoring ONLY genuine reasoning steps!
      - Resolves exact ties cleanly as `0.5` (`_win_tie_half`), preventing strict-`<` tie penalty.
      - Computes true single-trajectory AUROC for BOTH `mean/sum` energy and `max` energy.
      - Computes exact `cos(true_step, corrupt_step)` and logs it directly in JSON.
    """
    if model is not None:
        model.eval()

    embs_cpu = split["embeddings"].float().numpy()
    offs = split["offsets"].numpy()
    q_lens = split["q_lens"].numpy()
    n_steps_arr = split["n_steps"].numpy()
    c_pos = split["corrupt_pos"].numpy()
    c_embs_cpu = split["corrupt_embs"].float().numpy()
    c_valid = split["corrupt_valid"].numpy()
    n_probs = int(split["n_problems"])
    D = int(embs_cpu.shape[1])

    # Exact `cos(true, corrupt)` audit
    cos_cor_list: list[float] = []
    step_vecs: list[np.ndarray] = []
    step_pid: list[int] = []
    for pid in range(n_probs):
        s0 = int(offs[pid])
        ql = int(q_lens[pid])
        ns = int(n_steps_arr[pid])
        for k in range(ns):
            step_vecs.append(embs_cpu[s0 + ql + k])
            step_pid.append(pid)
        if bool(c_valid[pid]):
            cp = int(c_pos[pid])
            if ql <= cp < ql + ns:
                cos_cor_list.append(float(np.dot(embs_cpu[s0 + cp], c_embs_cpu[pid])))

    step_mat = np.ascontiguousarray(np.stack(step_vecs, axis=0).astype(np.float32))
    faiss.normalize_L2(step_mat)
    step_pid_arr = np.asarray(step_pid, dtype=np.int64)
    idx_steps = faiss.IndexFlatIP(D)
    idx_steps.add(step_mat)

    rng = np.random.default_rng(seed + 505)

    def _score_steps(z_seq_t: torch.Tensor, start_s: int) -> dict[str, Any]:
        if model is None:
            T = int(z_seq_t.size(1))
            s0 = max(1, min(int(start_s), T - 1))
            z = z_seq_t[0].float()
            se = []
            for t in range(s0, T):
                if b0_mode == "prefix_mean":
                    pref = z[:t].mean(dim=0)
                    pref = pref / pref.norm(p=2).clamp_min(1e-8)
                    se.append(float(1.0 - (pref @ z[t]).item()))
                else:
                    se.append(float(1.0 - (z[t - 1] @ z[t]).item()))
            return {
                "sum_energy": float(sum(se)),
                "mean_energy": float(np.mean(se)),
                "max_energy": float(max(se)),
                "argmax_pos": int(s0 + int(np.argmax(se))),
            }
        with _amp_ctx(device):
            return model.score_trajectory_energy(z_seq_t, start_step=start_s, flow_probes=4)

    def _pack(w_sum, w_max, ts_mean, cs_mean, ts_max, cs_max, loc=None):
        n = len(w_sum)
        rec: dict[str, Any] = {
            "n": n,
            "pair_sum_pct": round(100.0 * float(np.mean(w_sum)), 2),
            "pair_max_pct": round(100.0 * float(np.mean(w_max)), 2),
            "auroc_mean": round(float(roc_auc_score([1] * n + [0] * n, ts_mean + cs_mean)), 4),
            "auroc_max": round(float(roc_auc_score([1] * n + [0] * n, ts_max + cs_max)), 4),
            "_raw_sum_w": list(w_sum),
            "_raw_max_w": list(w_max),
        }
        if loc is not None and len(loc) > 0:
            rec["loc_acc_pct"] = round(100.0 * float(np.mean(loc)), 2)
        return rec

    sw_s, sw_m, sw_tsm, sw_csm, sw_tsx, sw_csx = [], [], [], [], [], []
    cr_s, cr_m, cr_tsm, cr_csm, cr_tsx, cr_csx, cr_loc = [], [], [], [], [], [], []
    nm_s, nm_m, nm_tsm, nm_csm, nm_tsx, nm_csx, nm_loc = [], [], [], [], [], [], []
    ms_s, ms_m, ms_tsm, ms_csm, ms_tsx, ms_csx = [], [], [], [], [], []

    for pid in range(n_probs):
        s0 = int(offs[pid])
        ql = int(q_lens[pid])
        ns = int(n_steps_arr[pid])
        # STRIP synthetic `final_sent` -> genuine `[q_sents..., step_1..step_ns]` ONLY!
        seq_np = embs_cpu[s0 : s0 + ql + ns]
        if seq_np.shape[0] < ql + 1:
            continue
        seq_t = torch.from_numpy(seq_np).unsqueeze(0).to(device)
        sc_t = _score_steps(seq_t, start_s=ql)

        if ns >= 2:
            k_sw = int(rng.integers(0, ns - 1))
            sw_t = seq_t.clone()
            p1, p2 = ql + k_sw, ql + k_sw + 1
            sw_t[0, p1], sw_t[0, p2] = seq_t[0, p2], seq_t[0, p1]
            sc_sw = _score_steps(sw_t, start_s=ql)
            sw_s.append(_win_tie_half(sc_t["sum_energy"], sc_sw["sum_energy"]))
            sw_m.append(_win_tie_half(sc_t["max_energy"], sc_sw["max_energy"]))
            sw_tsm.append(-sc_t["mean_energy"]); sw_csm.append(-sc_sw["mean_energy"])
            sw_tsx.append(-sc_t["max_energy"]); sw_csx.append(-sc_sw["max_energy"])

        k_cr = int(rng.integers(0, ns))
        pos_cr = ql + k_cr
        q_vec = seq_np[pos_cr : pos_cr + 1].astype(np.float32).copy()
        faiss.normalize_L2(q_vec)
        sims, ids = idx_steps.search(q_vec, 16)
        rep_vec = None
        for sim_v, sid in zip(sims[0], ids[0]):
            if step_pid_arr[sid] != pid and sim_v < 0.96:
                rep_vec = step_mat[sid]
                break
        if rep_vec is not None:
            cr_t = seq_t.clone()
            cr_t[0, pos_cr] = torch.from_numpy(rep_vec).to(device)
            sc_cr = _score_steps(cr_t, start_s=ql)
            cr_s.append(_win_tie_half(sc_t["sum_energy"], sc_cr["sum_energy"]))
            cr_m.append(_win_tie_half(sc_t["max_energy"], sc_cr["max_energy"]))
            cr_tsm.append(-sc_t["mean_energy"]); cr_csm.append(-sc_cr["mean_energy"])
            cr_tsx.append(-sc_t["max_energy"]); cr_csx.append(-sc_cr["max_energy"])
            if ns >= 2:
                cr_loc.append(int(sc_cr["argmax_pos"] == pos_cr))

        if bool(c_valid[pid]):
            cp = int(c_pos[pid])
            if ql <= cp < ql + ns:
                nm_t = seq_t.clone()
                nm_t[0, cp] = torch.from_numpy(c_embs_cpu[pid]).to(device)
                sc_nm = _score_steps(nm_t, start_s=ql)
                nm_s.append(_win_tie_half(sc_t["sum_energy"], sc_nm["sum_energy"]))
                nm_m.append(_win_tie_half(sc_t["max_energy"], sc_nm["max_energy"]))
                nm_tsm.append(-sc_t["mean_energy"]); nm_csm.append(-sc_nm["mean_energy"])
                nm_tsx.append(-sc_t["max_energy"]); nm_csx.append(-sc_nm["max_energy"])
                if ns >= 2:
                    nm_loc.append(int(sc_nm["argmax_pos"] == cp))

        if ns >= 3:
            k_del = int(rng.integers(0, ns - 1))
            pos_del = ql + k_del
            keep_idx = [j for j in range(ql + ns) if j != pos_del]
            ms_t = seq_t[:, keep_idx, :]
            sc_ms = _score_steps(ms_t, start_s=ql)
            ms_s.append(_win_tie_half(sc_t["mean_energy"], sc_ms["mean_energy"]))
            ms_m.append(_win_tie_half(sc_t["max_energy"], sc_ms["max_energy"]))
            ms_tsm.append(-sc_t["mean_energy"]); ms_csm.append(-sc_ms["mean_energy"])
            ms_tsx.append(-sc_t["max_energy"]); ms_csx.append(-sc_ms["max_energy"])

    return {
        "cos_true_vs_corrupt_mean": round(float(np.mean(cos_cor_list)), 4),
        "internal_step_swap": _pack(sw_s, sw_m, sw_tsm, sw_csm, sw_tsx, sw_csx),
        "cross_problem_hard_sub": _pack(cr_s, cr_m, cr_tsm, cr_csm, cr_tsx, cr_csx, cr_loc),
        "numeric_corruption": _pack(nm_s, nm_m, nm_tsm, nm_csm, nm_tsx, nm_csx, nm_loc),
        "missing_logical_step": _pack(ms_s, ms_m, ms_tsm, ms_csm, ms_tsx, ms_csx),
    }


def run_falsifier_4_continuous_trivial_controls(
    val_pack: dict[str, Any],
    *,
    n_tasks: int = 250,
    seed: int = 2026,
) -> dict[str, Any]:
    """Falsifier #4: Trivial zero-param `B0_CopyPrev` & `B0_Midpoint` controls on exact `H=2` planning tasks."""
    embs_all = val_pack["embeddings"].float().numpy()
    offs = val_pack["offsets"].numpy()
    n_docs = int(val_pack["n_docs"])
    D = int(embs_all.shape[1])

    embs_norm = np.ascontiguousarray(embs_all.astype(np.float32))
    faiss.normalize_L2(embs_norm)
    index = faiss.IndexFlatIP(D)
    index.add(embs_norm)

    rng = np.random.default_rng(seed + 77)
    eligible = [i for i in range(n_docs) if int(offs[i + 1] - offs[i]) >= 10]
    chosen = rng.choice(eligible, size=min(n_tasks, len(eligible)), replace=False)
    cuts = [int(rng.integers(3, int(offs[d + 1] - offs[d]) - 3)) for d in chosen]

    res: dict[str, Any] = {"n_tasks": len(chosen)}
    for mode in ("B0_CopyPrev", "B0_Midpoint"):
        cos_l, r1_doc, mrr_doc, r5_f, r20_f = [], [], [], [], []
        for d_id, t_cut in zip(chosen, cuts):
            s0, s1 = int(offs[d_id]), int(offs[d_id + 1])
            doc_np = embs_norm[s0:s1]
            z_t = doc_np[t_cut]
            z_goal = doc_np[t_cut + 2]
            gt = doc_np[t_cut + 1]
            gt_gid = s0 + t_cut + 1
            if mode == "B0_CopyPrev":
                p = z_t
            else:
                p = z_t + z_goal
                p = p / max(1e-8, float(np.linalg.norm(p)))
            cos_l.append(float(np.dot(p, gt)))
            sims_d = doc_np @ p
            rk = int((sims_d > sims_d[t_cut + 1]).sum()) + 1
            r1_doc.append(int(rk == 1))
            mrr_doc.append(1.0 / float(rk))
            _, top20 = index.search(p.reshape(1, -1).astype(np.float32), 20)
            row = top20[0].tolist()
            r5_f.append(int(gt_gid in row[:5]))
            r20_f.append(int(gt_gid in row[:20]))
        res[mode] = {
            "gt_cos_mean": round(float(np.mean(cos_l)), 4),
            "samedoc_r1_pct": round(100.0 * sum(r1_doc) / len(r1_doc), 2),
            "samedoc_mrr": round(float(np.mean(mrr_doc)), 4),
            "faiss_r5_pct": round(100.0 * sum(r5_f) / len(r5_f), 2),
            "faiss_r20_pct": round(100.0 * sum(r20_f) / len(r20_f), 2),
        }
        print(
            f"  [F4 TrivialControl | {mode:14s}] cos={res[mode]['gt_cos_mean']:.4f} "
            f"sameR1={res[mode]['samedoc_r1_pct']:.1f}% R5={res[mode]['faiss_r5_pct']:.1f}% R20={res[mode]['faiss_r20_pct']:.1f}%",
            flush=True,
        )
    return res


def _strip(d: Any) -> Any:
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if not str(k).startswith("_raw_")}
    if isinstance(d, list):
        return [_strip(x) for x in d]
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description="Run all 4 Phase Z Epistemic Falsifiers.")
    ap.add_argument("--data-dir", type=str, default=str(ROOT_DIR / "data_cache" / "phase_z_latents"))
    ap.add_argument("--ckpt-dir", type=str, default=str(ROOT_DIR / "benchmarks" / "phase_z_ewm"))
    ap.add_argument("--out-json", type=str, default=str(ROOT_DIR / "benchmarks" / "phase_z_ewm" / "phase_z_falsifiers.json"))
    ap.add_argument("--only-f3", action="store_true", help="Re-run F3 Clean GSM8K only and merge into existing JSON.")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_p = Path(args.out_json)
    val_pack = torch.load(data_dir / "val_docs.pt", map_location="cpu", weights_only=False)
    gsm = torch.load(data_dir / "gsm8k_latents.pt", map_location="cpu", weights_only=False)

    if args.only_f3 and out_p.is_file():
        prev = json.loads(out_p.read_text(encoding="utf-8"))
        f1 = prev["falsifier_1_clean_bridge64"]
        f2 = prev["falsifier_2_clean_hardnext6"]
        f4 = prev["falsifier_4_continuous_trivial_controls"]
    else:
        print("=== FALSIFIER 1: Clean Bridge-64 (no endpoints, neutral cross-doc, fair Z1_BiDir) ===", flush=True)
        m_z1 = _load_ckpt(ckpt_dir / "stage1_Z1_System1_DetMSE.pt", args.device)
        m_z3 = _load_ckpt(ckpt_dir / "stage1_Z3_NaiveEBM_EasyNeg.pt", args.device)
        m_z4a = _load_ckpt(ckpt_dir / "stage1_Z4a_HardEBM_NoCD.pt", args.device)
        m_z5 = _load_ckpt(ckpt_dir / "stage1b_Z5_Balanced_NoCD.pt", args.device)
        f1 = run_falsifier_1_clean_bridge64(
            {
                "B0_Midpoint_Cosine": None,
                "Z1_DetMSE_Blind": m_z1,
                "Z1_DetMSE_BiDir": m_z1,
                "Z3_NaiveEBM_EasyNeg": m_z3,
                "Z4a_HardEBM_NoCD": m_z4a,
                "Z5_Balanced_NoCD": m_z5,
            },
            val_pack,
            device=args.device,
        )

        print("\n=== FALSIFIER 2: Clean HardNext-6 (100% REAL sentences, no z_rep, no synthetic z_mid) ===", flush=True)
        m_z2 = _load_ckpt(ckpt_dir / "stage1_Z2_System1_FlowJEPA.pt", args.device)
        m_z4 = _load_ckpt(ckpt_dir / "stage1_Z4_CalciteEWM_HardCD.pt", args.device)
        m_z4b = _load_ckpt(ckpt_dir / "stage1_Z4b_HardEBM_DetTrunk.pt", args.device)
        f2 = run_falsifier_2_clean_hardnext6(
            {
                "B0_RawEncoder_Cosine": None,
                "Z1_System1_DetMSE": m_z1,
                "Z2_System1_FlowJEPA": m_z2,
                "Z3_NaiveEBM_EasyNeg": m_z3,
                "Z4_CalciteEWM_HardCD": m_z4,
                "Z4a_HardEBM_NoCD": m_z4a,
                "Z4b_HardEBM_DetTrunk": m_z4b,
                "Z5_Balanced_NoCD": m_z5,
            },
            val_pack,
            device=args.device,
        )
        del m_z1, m_z2, m_z3, m_z4, m_z4a, m_z4b, m_z5
        _cuda_cleanup()

        print("\n=== FALSIFIER 4: Trivial Zero-Param Continuous Controls (B0_CopyPrev & B0_Midpoint) ===", flush=True)
        f4 = run_falsifier_4_continuous_trivial_controls(val_pack)

    print("\n=== FALSIFIER 3: Clean GSM8K (No Synthetic final_sent + Tie=0.5 + PrefixMean Control + Exact Sign Test) ===", flush=True)
    train_fit = gsm["train_fit"]
    test_vault = gsm["test_vault"]
    f3_arms: dict[str, Any] = {}
    f3_raw: dict[str, dict[str, list[float]]] = {}

    def _run_f3(name: str, model: CalciteEWM | None, meta: dict[str, Any], b0_mode: str = "prev") -> None:
        r = _eval_gsm8k_clean_steps_only(model, test_vault, b0_mode=b0_mode, device=args.device, seed=2027)
        f3_raw[name] = {
            "swap_sum": r["internal_step_swap"]["_raw_sum_w"],
            "swap_max": r["internal_step_swap"]["_raw_max_w"],
            "cross_sum": r["cross_problem_hard_sub"]["_raw_sum_w"],
            "cross_max": r["cross_problem_hard_sub"]["_raw_max_w"],
            "num_sum": r["numeric_corruption"]["_raw_sum_w"],
            "num_max": r["numeric_corruption"]["_raw_max_w"],
            "miss_mean": r["missing_logical_step"]["_raw_sum_w"],
            "miss_max": r["missing_logical_step"]["_raw_max_w"],
        }
        print(
            f"  [F3 CleanGSM8K | {name:24s}] Swap={r['internal_step_swap']['pair_sum_pct']:.1f}/{r['internal_step_swap']['pair_max_pct']:.1f}% (auc={r['internal_step_swap']['auroc_max']:.3f}) | "
            f"Cross={r['cross_problem_hard_sub']['pair_sum_pct']:.1f}/{r['cross_problem_hard_sub']['pair_max_pct']:.1f}% (auc={r['cross_problem_hard_sub']['auroc_max']:.3f}, loc={r['cross_problem_hard_sub']['loc_acc_pct']:.1f}%) | "
            f"Num={r['numeric_corruption']['pair_sum_pct']:.1f}/{r['numeric_corruption']['pair_max_pct']:.1f}% (auc={r['numeric_corruption']['auroc_max']:.3f}, loc={r['numeric_corruption']['loc_acc_pct']:.1f}%) | "
            f"Miss={r['missing_logical_step']['pair_sum_pct']:.1f}/{r['missing_logical_step']['pair_max_pct']:.1f}%",
            flush=True,
        )
        f3_arms[name] = {"meta": meta, "test_vault_clean_steps_only": _strip(r)}

    _run_f3("B0_RawEncoder_Cosine", None, {"init": "frozen", "b0_mode": "prev"}, b0_mode="prev")
    _run_f3("B0_PrefixMean_Cosine", None, {"init": "frozen", "b0_mode": "prefix_mean"}, b0_mode="prefix_mean")

    # Matched init from `stage1_Z3_NaiveEBM_EasyNeg.pt` (compare Naive vs Hard on IDENTICAL init!)
    z3_ckpt = ckpt_dir / "stage1_Z3_NaiveEBM_EasyNeg.pt"
    m_a, meta_a = _adapt_on_gsm8k(z3_ckpt, train_fit, mode_override="naive_ebm", use_num_corrupt_neg=False, steps=400, device=args.device)
    _run_f3("InitZ3_AdaptNaive", m_a, {**meta_a, "init_ckpt": z3_ckpt.name, "mode": "naive_ebm"})
    del m_a; _cuda_cleanup()

    m_b, meta_b = _adapt_on_gsm8k(z3_ckpt, train_fit, mode_override="hard_ebm_no_cd", use_num_corrupt_neg=False, steps=400, device=args.device)
    _run_f3("InitZ3_AdaptHardNoCD", m_b, {**meta_b, "init_ckpt": z3_ckpt.name, "mode": "hard_ebm_no_cd"})
    del m_b; _cuda_cleanup()

    # Matched init from `stage1b_Z5_Balanced_NoCD.pt` (compare Naive vs HardPure vs HardNumNeg on IDENTICAL init!)
    z5_ckpt = ckpt_dir / "stage1b_Z5_Balanced_NoCD.pt"
    m_c, meta_c = _adapt_on_gsm8k(z5_ckpt, train_fit, mode_override="naive_ebm", use_num_corrupt_neg=False, steps=400, device=args.device)
    _run_f3("InitZ5_AdaptNaive", m_c, {**meta_c, "init_ckpt": z5_ckpt.name, "mode": "naive_ebm"})
    del m_c; _cuda_cleanup()

    m_d, meta_d = _adapt_on_gsm8k(z5_ckpt, train_fit, mode_override="hard_ebm_no_cd", use_num_corrupt_neg=False, steps=400, device=args.device)
    _run_f3("InitZ5_AdaptHardPure", m_d, {**meta_d, "init_ckpt": z5_ckpt.name, "mode": "hard_ebm_no_cd"})
    del m_d; _cuda_cleanup()

    m_e, meta_e = _adapt_on_gsm8k(z5_ckpt, train_fit, mode_override="hard_ebm_no_cd", use_num_corrupt_neg=True, steps=400, device=args.device)
    _run_f3("InitZ5_AdaptHardNumNeg", m_e, {**meta_e, "init_ckpt": z5_ckpt.name, "mode": "hard_ebm_no_cd"})
    del m_e; _cuda_cleanup()

    f3_sig: dict[str, Any] = {}
    for target in ("InitZ3_AdaptNaive", "InitZ3_AdaptHardNoCD", "InitZ5_AdaptNaive", "InitZ5_AdaptHardPure", "InitZ5_AdaptHardNumNeg"):
        f3_sig[f"{target}_vs_B0"] = {
            k: paired_sign_test(f3_raw["B0_RawEncoder_Cosine"][k], f3_raw[target][k]) for k in f3_raw[target]
        }
        f3_sig[f"{target}_vs_B0_PrefixMean"] = {
            k: paired_sign_test(f3_raw["B0_PrefixMean_Cosine"][k], f3_raw[target][k]) for k in f3_raw[target]
        }
    f3_sig["InitZ5_AdaptHardNumNeg_vs_InitZ5_AdaptHardPure"] = {
        k: paired_sign_test(f3_raw["InitZ5_AdaptHardPure"][k], f3_raw["InitZ5_AdaptHardNumNeg"][k])
        for k in f3_raw["InitZ5_AdaptHardPure"]
    }
    f3_sig["InitZ5_AdaptNaive_vs_InitZ5_AdaptHardPure"] = {
        k: paired_sign_test(f3_raw["InitZ5_AdaptHardPure"][k], f3_raw["InitZ5_AdaptNaive"][k])
        for k in f3_raw["InitZ5_AdaptHardPure"]
    }

    # Audit val_docs domain composition honestly
    val_texts = json.loads((data_dir / "val_texts.json").read_text(encoding="utf-8"))
    n_cyrillic_docs = sum(1 for d in val_texts if any("\u0400" <= ch <= "\u04ff" for ch in d[0]))

    report = {
        "phase": "Phase Z Adversarial Epistemic Falsifier Battery",
        "val_docs_audit": {
            "n_val_docs": len(val_texts),
            "n_cyrillic_docs_in_val": int(n_cyrillic_docs),
            "note": "val_multidomain.u16.bin is domain-concatenated sequentially; prefix take of 2000 docs yields EN-only (en_edu + en_cosmo) with 0 ru_web docs.",
        },
        "falsifier_1_clean_bridge64": f1,
        "falsifier_2_clean_hardnext6": f2,
        "falsifier_3_clean_gsm8k_steps_only": {"arms": f3_arms, "paired_sign_tests": f3_sig},
        "falsifier_4_continuous_trivial_controls": f4,
    }
    save_json_atomic(out_p, report)
    print(f"\n[Phase Z Falsifiers] COMPLETE -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
