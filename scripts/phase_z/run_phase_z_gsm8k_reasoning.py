"""
Phase Z — Stage Z-2: Multi-Step Mathematical Reasoning Verification, Localization,
Certification (`certP`) & Goal-Directed Latent Planning on `GSM8K`
(`scripts/phase_z/run_phase_z_gsm8k_reasoning.py`).

Strict 3-way split discipline (zero leakage into `test_vault`):
  - `train_fit` (6,736 problems): adaptation training only.
  - `blind_dev` (737 problems): diagnostic & hyperparameter check.
  - `test_vault` (1,319 problems): single-shot final evaluation with Wilson 95% CI & McNemar p.

Compares 5 arms on 4 hard reasoning corruption families + Goal-Directed Reasoning Bridge Planning:
  - `B0_RawEncoder_Cosine`: frozen `EmbeddingGemma-2` symmetric cosine baseline.
  - `Z4_Stage1_ZeroShot`: Stage Z-1 `Calcite-EWM` checkpoint (0 GSM8K steps seen!).
  - `Z3_Stage2_NaiveEBM`: Stage Z-1 `Z3` adapted on `GSM8K train_fit` with easy negatives.
  - `Z4_Stage2_GSM8K_Pure`: Stage Z-1 `Z4` adapted on `GSM8K train_fit` (self-supervised Hard+CD only).
  - `Z4_Stage2_GSM8K_NumNeg`: Stage Z-1 `Z4` adapted on `GSM8K train_fit` + explicit `train_fit`
    numeric-corruption hard negatives (decisive probe of whether frozen `EmbeddingGemma-2`
    preserves arithmetic consistency signal at `cos ~ 0.984`).
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
from pathlib import Path
import sys
import time
from typing import Any

import faiss
import numpy as np
from sklearn.metrics import roc_auc_score
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import save_json_atomic  # noqa: E402
from experiments.cram_gsm8k.gsm8k_cram_solver import wilson_95_ci  # noqa: E402
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_z.ewm_core import CalciteEWM, CalciteEWMConfig  # noqa: E402
from scripts.phase_z.run_phase_z_ewm_tournament import (  # noqa: E402
    mcnemar_exact_p,
    paired_bootstrap_ci,
)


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


def _load_ewm_ckpt(path: Path, device: str) -> tuple[CalciteEWM, CalciteEWMConfig]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = CalciteEWMConfig(**blob["cfg"])
    cfg.use_fast_kernels = (device == "cuda")
    model = CalciteEWM(cfg).to(device)
    model.load_state_dict(blob["state_dict"], strict=True)
    return model, cfg


def _adapt_on_gsm8k(
    init_ckpt: Path,
    train_split: dict[str, Any],
    *,
    mode_override: str | None = None,
    use_num_corrupt_neg: bool = False,
    steps: int = 800,
    batch_size: int = 64,
    base_lr: float = 3e-4,
    muon_lr_mult: float = 3.0,
    seed: int = 2026,
    device: str = "cuda",
) -> tuple[CalciteEWM, dict[str, Any]]:
    _cuda_cleanup()
    torch.manual_seed(seed)
    np.random.seed(seed)

    model, cfg = _load_ewm_ckpt(init_ckpt, device)
    if mode_override is not None:
        cfg.mode = mode_override
        model.cfg.mode = mode_override

    embs = train_split["embeddings"]  # (N_s, D) fp16 CPU
    offs = train_split["offsets"].numpy()
    c_pos = train_split["corrupt_pos"].numpy()
    c_embs = train_split["corrupt_embs"]  # (N_p, D) fp16 CPU
    c_valid = train_split["corrupt_valid"].numpy()
    n_probs = int(train_split["n_problems"])
    D = int(embs.size(1))

    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=muon_lr_mult,
        weight_decay=0.01,
        ns_schedule="polar4",
        device=device,
    )
    wsd = WSDLRSchedule(
        base_lr=base_lr,
        min_lr=base_lr * 0.05,
        total_steps=steps,
        warmup_steps=max(1, int(round(steps * 0.08))),
        decay_steps=max(1, int(round(steps * 0.25))),
        decay_mode="cosine",
    )

    rng = np.random.default_rng(seed + 303)
    perm = rng.permutation(n_probs)
    pos = 0

    model.train()
    _sync(device)
    t0 = time.perf_counter()
    last_m: dict[str, float] = {}
    nan_count = 0

    for step in range(1, steps + 1):
        wsd.apply(opt, step)
        if pos + batch_size > n_probs:
            perm = rng.permutation(n_probs)
            pos = 0
        ids = perm[pos : pos + batch_size]
        pos += batch_size

        lens = [int(offs[i + 1] - offs[i]) for i in ids]
        max_len = max(lens)
        z_batch = torch.zeros((batch_size, max_len, D), dtype=torch.float32)
        ex_negs = torch.zeros((batch_size, max_len - 1, 1, D), dtype=torch.float32) if use_num_corrupt_neg else None
        ex_mask = torch.zeros((batch_size, max_len - 1, 1), dtype=torch.bool) if use_num_corrupt_neg else None

        for bi, pid in enumerate(ids):
            s, e = int(offs[pid]), int(offs[pid + 1])
            z_batch[bi, : e - s] = embs[s:e].float()
            if use_num_corrupt_neg and ex_negs is not None and ex_mask is not None and bool(c_valid[pid]):
                cp = int(c_pos[pid])
                # Transition `(cp - 1) -> cp` predicts `z[cp]`; corrupt embedding is a hard neg at index `cp - 1`
                if 1 <= cp < (e - s):
                    ex_negs[bi, cp - 1, 0] = c_embs[pid].float()
                    ex_mask[bi, cp - 1, 0] = True

        z_b = z_batch.to(device, non_blocking=True)
        lens_t = torch.tensor(lens, dtype=torch.long, device=device)
        ex_n_d = ex_negs.to(device, non_blocking=True) if ex_negs is not None else None
        ex_m_d = ex_mask.to(device, non_blocking=True) if ex_mask is not None else None

        opt.zero_grad(set_to_none=True)
        with _amp_ctx(device):
            loss, metrics = model.compute_training_loss(
                z_b, lens_t, extra_hard_negs=ex_n_d, extra_hard_mask=ex_m_d
            )
        if not bool(torch.isfinite(loss)):
            nan_count += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_m = metrics

    _sync(device)
    dt = time.perf_counter() - t0
    return model.eval(), {
        "steps": int(steps),
        "train_sec": round(dt, 2),
        "ms_per_step": round(1000.0 * dt / max(1, steps), 2),
        "use_num_corrupt_neg": bool(use_num_corrupt_neg),
        "nan_count": int(nan_count),
        "final_metrics": {k: round(v, 4) for k, v in last_m.items()},
    }


def _score_seq_b0_cosine(z_seq: torch.Tensor, start_step: int) -> dict[str, Any]:
    """Raw Encoder symmetric cosine baseline: negative adjacent cosine as pseudo-energy."""
    T = int(z_seq.size(1))
    s0 = max(1, min(int(start_step), T - 1))
    z = z_seq[0].float()
    step_e = [float(1.0 - (z[t - 1] @ z[t]).item()) for t in range(s0, T)]
    rel_arg = int(np.argmax(step_e))
    return {
        "step_energies": step_e,
        "sum_energy": float(sum(step_e)),
        "mean_energy": float(np.mean(step_e)),
        "max_energy": float(max(step_e)),
        "argmax_pos": int(s0 + rel_arg),
        "cert_score_max": float(-max(step_e)),
        "cert_score_mean": float(-float(np.mean(step_e))),
    }


def _summarize_corruption_eval(
    pair_hits_sum: list[int],
    pair_hits_max: list[int],
    true_scores_max: list[float],
    cor_scores_max: list[float],
    loc_hits: list[int] | None = None,
) -> dict[str, Any]:
    n = len(pair_hits_sum)
    acc_sum = 100.0 * sum(pair_hits_sum) / max(1, n)
    acc_max = 100.0 * sum(pair_hits_max) / max(1, n)
    # AUROC detecting clean (1) vs corrupted (0) trajectories from single-trajectory cert_score_max
    y_bin = [1] * n + [0] * n
    s_bin = true_scores_max + cor_scores_max
    auroc = float(roc_auc_score(y_bin, s_bin)) if n >= 2 else 0.5

    # Selective accuracy @ 50% coverage (keep top-50% highest-confidence margin pairs)
    margins = [abs(t - c) for t, c in zip(true_scores_max, cor_scores_max)]
    order = np.argsort(margins)[::-1]
    k50 = max(1, n // 2)
    sel50_max = 100.0 * float(np.mean([pair_hits_max[i] for i in order[:k50]]))

    rec: dict[str, Any] = {
        "n": int(n),
        "pairwise_acc_sum_pct": round(acc_sum, 2),
        "pairwise_acc_max_pct": round(acc_max, 2),
        "ci95_sum": [round(x, 2) for x in wilson_95_ci(sum(pair_hits_sum), n)],
        "ci95_max": [round(x, 2) for x in wilson_95_ci(sum(pair_hits_max), n)],
        "cert_auroc_max": round(auroc, 4),
        "selective_acc_cov50_pct": round(sel50_max, 2),
    }
    if loc_hits is not None and len(loc_hits) > 0:
        rec["step_loc_acc_pct"] = round(100.0 * sum(loc_hits) / len(loc_hits), 2)
        rec["step_loc_ci95"] = [round(x, 2) for x in wilson_95_ci(sum(loc_hits), len(loc_hits))]
    rec["_raw_hits_sum"] = pair_hits_sum
    rec["_raw_hits_max"] = pair_hits_max
    return rec


@torch.no_grad()
def eval_gsm8k_suite(
    model: CalciteEWM | None,
    split: dict[str, Any],
    *,
    device: str,
    seed: int = 2026,
    run_planning: bool = False,
    n_plan_tasks: int = 200,
) -> dict[str, Any]:
    """
    Evaluate 4 hard trajectory-verification tasks + optional Goal-Directed Reasoning Bridge Planning
    on a `GSM8K` split (`blind_dev` or untouched `test_vault`).
    """
    if model is not None:
        model.eval()

    embs_cpu = split["embeddings"].float().numpy()  # (N_s, D)
    offs = split["offsets"].numpy()
    q_lens = split["q_lens"].numpy()
    n_steps_arr = split["n_steps"].numpy()
    c_pos = split["corrupt_pos"].numpy()
    c_embs_cpu = split["corrupt_embs"].float().numpy()
    c_valid = split["corrupt_valid"].numpy()
    n_probs = int(split["n_problems"])
    D = int(embs_cpu.shape[1])

    # Build FAISS index over ALL reasoning steps in this split to mine hardest cross-problem distractors
    step_vecs: list[np.ndarray] = []
    step_pid: list[int] = []
    for pid in range(n_probs):
        s0 = int(offs[pid])
        ql = int(q_lens[pid])
        ns = int(n_steps_arr[pid])
        for k in range(ns):
            step_vecs.append(embs_cpu[s0 + ql + k])
            step_pid.append(pid)
    step_mat = np.ascontiguousarray(np.stack(step_vecs, axis=0).astype(np.float32))
    faiss.normalize_L2(step_mat)
    step_pid_arr = np.asarray(step_pid, dtype=np.int64)
    idx_steps = faiss.IndexFlatIP(D)
    idx_steps.add(step_mat)

    rng = np.random.default_rng(seed + 505)

    def _score(z_seq_t: torch.Tensor, start_s: int) -> dict[str, Any]:
        if model is None:
            return _score_seq_b0_cosine(z_seq_t, start_s)
        with _amp_ctx(device):
            return model.score_trajectory_energy(z_seq_t, start_step=start_s, flow_probes=4)

    # Trackers for 4 corruption types
    swap_sum, swap_max, swap_ts, swap_cs = [], [], [], []
    cross_sum, cross_max, cross_ts, cross_cs, cross_loc = [], [], [], [], []
    num_sum, num_max, num_ts, num_cs, num_loc = [], [], [], [], []
    miss_mean, miss_max, miss_ts, miss_cs = [], [], [], []

    for pid in range(n_probs):
        s0, s1 = int(offs[pid]), int(offs[pid + 1])
        ql = int(q_lens[pid])
        ns = int(n_steps_arr[pid])
        seq_np = embs_cpu[s0:s1]
        seq_t = torch.from_numpy(seq_np).unsqueeze(0).to(device)
        sc_true = _score(seq_t, start_s=ql)

        # 1. Internal Step Swap (`n_steps >= 2`): swap two adjacent reasoning steps
        if ns >= 2:
            k_sw = int(rng.integers(0, ns - 1))
            sw_t = seq_t.clone()
            p1, p2 = ql + k_sw, ql + k_sw + 1
            sw_t[0, p1] = seq_t[0, p2]
            sw_t[0, p2] = seq_t[0, p1]
            sc_sw = _score(sw_t, start_s=ql)
            swap_sum.append(int(sc_true["sum_energy"] < sc_sw["sum_energy"]))
            swap_max.append(int(sc_true["max_energy"] < sc_sw["max_energy"]))
            swap_ts.append(sc_true["cert_score_max"])
            swap_cs.append(sc_sw["cert_score_max"])

        # 2. Cross-Problem Hard Step Substitution (closest step by FAISS from a DIFFERENT problem!)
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
            sc_cr = _score(cr_t, start_s=ql)
            cross_sum.append(int(sc_true["sum_energy"] < sc_cr["sum_energy"]))
            cross_max.append(int(sc_true["max_energy"] < sc_cr["max_energy"]))
            cross_ts.append(sc_true["cert_score_max"])
            cross_cs.append(sc_cr["cert_score_max"])
            if ns >= 2:
                cross_loc.append(int(sc_cr["argmax_pos"] == pos_cr))

        # 3. Hard Numeric / Arithmetic Corruption (`cos ~ 0.984`)
        if bool(c_valid[pid]):
            cp = int(c_pos[pid])
            if ql <= cp < (s1 - s0):
                nm_t = seq_t.clone()
                nm_t[0, cp] = torch.from_numpy(c_embs_cpu[pid]).to(device)
                sc_nm = _score(nm_t, start_s=ql)
                num_sum.append(int(sc_true["sum_energy"] < sc_nm["sum_energy"]))
                num_max.append(int(sc_true["max_energy"] < sc_nm["max_energy"]))
                num_ts.append(sc_true["cert_score_max"])
                num_cs.append(sc_nm["cert_score_max"])
                if ns >= 2:
                    num_loc.append(int(sc_nm["argmax_pos"] == cp))

        # 4. Missing Logical Step (`n_steps >= 3`): delete one intermediate step
        if ns >= 3:
            k_del = int(rng.integers(0, ns - 1))
            pos_del = ql + k_del
            keep_idx = [j for j in range(s1 - s0) if j != pos_del]
            ms_t = seq_t[:, keep_idx, :]
            sc_ms = _score(ms_t, start_s=ql)
            # Compare mean_energy (length-normalized!) and max_energy
            miss_mean.append(int(sc_true["mean_energy"] < sc_ms["mean_energy"]))
            miss_max.append(int(sc_true["max_energy"] < sc_ms["max_energy"]))
            miss_ts.append(sc_true["cert_score_max"])
            miss_cs.append(sc_ms["cert_score_max"])

    res: dict[str, Any] = {
        "n_problems": n_probs,
        "internal_step_swap": _summarize_corruption_eval(swap_sum, swap_max, swap_ts, swap_cs),
        "cross_problem_hard_sub": _summarize_corruption_eval(cross_sum, cross_max, cross_ts, cross_cs, cross_loc),
        "numeric_corruption": _summarize_corruption_eval(num_sum, num_max, num_ts, num_cs, num_loc),
        "missing_logical_step": _summarize_corruption_eval(miss_mean, miss_max, miss_ts, miss_cs),
    }

    # 5. Optional Goal-Directed Reasoning Bridge Planning (given Q..s_{k-1} and goal s_{k+1}, plan hidden s_k!)
    if run_planning and model is not None and model.energy_head is not None:
        elig = [p for p in range(n_probs) if int(n_steps_arr[p]) >= 3]
        chosen = rng.choice(elig, size=min(n_plan_tasks, len(elig)), replace=False)
        plan_out: dict[str, Any] = {"n_tasks": int(len(chosen)), "budgets": {}}
        cos_by_k: dict[int, np.ndarray] = {}
        texts_split = split.get("texts")
        qual_math: list[dict[str, Any]] = []
        k1_cache: dict[int, np.ndarray] = {}

        # Global step text array for retrieval decoding
        step_texts: list[str] = []
        if texts_split is not None:
            for pid in range(n_probs):
                ql = int(q_lens[pid])
                ns = int(n_steps_arr[pid])
                for k in range(ns):
                    step_texts.append(texts_split[pid][ql + k])

        for K in (1, 4, 16, 32):
            cos_l, r1_doc, mrr_doc, r5_bank = [], [], [], []
            t_p = time.perf_counter()
            for idx_i, pid in enumerate(chosen):
                s0, s1 = int(offs[pid]), int(offs[pid + 1])
                ql = int(q_lens[pid])
                ns = int(n_steps_arr[pid])
                doc_np = embs_cpu[s0:s1].astype(np.float32).copy()
                faiss.normalize_L2(doc_np)
                doc_t = torch.from_numpy(doc_np).to(device)
                # Plan middle reasoning step `ql + k_mid` given `[:ql + k_mid]` and goal `ql + k_mid + 1`
                k_mid = max(1, ns // 2)
                t_cut = ql + k_mid - 1
                z_ctx = doc_t[: t_cut + 1].unsqueeze(0)
                z_goal = doc_t[t_cut + 2 : t_cut + 3]
                gt_vec = doc_np[t_cut + 1]

                pl = model.plan_latent_bridge_beam(z_ctx, z_goal, horizon=2, n_branches=K, seed=seed + idx_i * 19)
                p_vec = pl["z_plan"][0].float().cpu().numpy()
                p_vec = p_vec / max(1e-8, float(np.linalg.norm(p_vec)))
                c_gt = float(np.dot(p_vec, gt_vec))
                cos_l.append(c_gt)

                # Same-problem step R@1/MRR among all reasoning steps of this problem
                prob_steps = doc_np[ql : ql + ns]
                sims_p = prob_steps @ p_vec
                rk = int((sims_p > sims_p[k_mid]).sum()) + 1
                r1_doc.append(int(rk == 1))
                mrr_doc.append(1.0 / float(rk))

                _, top5 = idx_steps.search(p_vec.reshape(1, -1), 5)
                # Check if any top-5 belongs to the true problem & matches gt_vec closely
                hit5 = any(int(step_pid_arr[s]) == int(pid) and float(np.dot(step_mat[s], gt_vec)) > 0.995 for s in top5[0])
                r5_bank.append(int(hit5))

                if K == 1:
                    k1_cache[idx_i] = p_vec.copy()
                if K == 32 and idx_i < 5 and texts_split is not None and step_texts:
                    _, nn1 = idx_steps.search(k1_cache[idx_i].reshape(1, -1), 1)
                    _, nn2 = idx_steps.search(p_vec.reshape(1, -1), 1)
                    qual_math.append(
                        {
                            "problem_id": int(pid),
                            "context_tail": " ".join(texts_split[pid][: t_cut + 1])[-280:],
                            "goal_step": texts_split[pid][t_cut + 2],
                            "gt_hidden_step": texts_split[pid][t_cut + 1],
                            "sys1_k1_nearest": step_texts[int(nn1[0, 0])],
                            "sys1_k1_cos": round(float(np.dot(k1_cache[idx_i], gt_vec)), 4),
                            "sys2_k32_nearest": step_texts[int(nn2[0, 0])],
                            "sys2_k32_cos": round(c_gt, 4),
                        }
                    )
            _sync(device)
            dt_p = time.perf_counter() - t_p
            arr_c = np.array(cos_l, dtype=np.float64)
            cos_by_k[K] = arr_c
            plan_out["budgets"][f"K{K}"] = {
                "gt_cos_mean": round(float(arr_c.mean()), 4),
                "same_prob_r1_pct": round(100.0 * sum(r1_doc) / max(1, len(r1_doc)), 2),
                "same_prob_mrr": round(float(np.mean(mrr_doc)), 4),
                "global_step_bank_r5_pct": round(100.0 * sum(r5_bank) / max(1, len(r5_bank)), 2),
                "ms_per_plan": round(1000.0 * dt_p / max(1, len(chosen)), 2),
            }
        plan_out["paired_ci_K32_vs_K1"] = paired_bootstrap_ci(cos_by_k[1], cos_by_k[32])
        if qual_math:
            plan_out["qualitative_examples"] = qual_math
        res["goal_planning_h2"] = plan_out

    return res


def _strip_raw(d: Any) -> Any:
    if isinstance(d, dict):
        return {k: _strip_raw(v) for k, v in d.items() if not str(k).startswith("_raw_")}
    if isinstance(d, list):
        return [_strip_raw(x) for x in d]
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Z Stage Z-2 GSM8K Latent Reasoning & Certification.")
    ap.add_argument("--data-dir", type=str, default=str(ROOT_DIR / "data_cache" / "phase_z_latents"))
    ap.add_argument("--ckpt-dir", type=str, default=str(ROOT_DIR / "benchmarks" / "phase_z_ewm"))
    ap.add_argument("--base-ckpt", type=str, default="", help="Override base Stage-1 checkpoint for Z4/Z5 arms.")
    ap.add_argument("--base-mode", type=str, default="hard_ebm_no_cd", help="Mode for adapted pure/num arms.")
    ap.add_argument("--out-json", type=str, default=str(ROOT_DIR / "benchmarks" / "phase_z_ewm" / "phase_z_stage2_gsm8k.json"))
    ap.add_argument("--adapt-steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gsm = torch.load(data_dir / "gsm8k_latents.pt", map_location="cpu", weights_only=False)
    train_fit = gsm["train_fit"]
    blind_dev = gsm["blind_dev"]
    test_vault = gsm["test_vault"]

    z4_ckpt = Path(args.base_ckpt) if args.base_ckpt else (ckpt_dir / "stage1_Z4_CalciteEWM_HardCD.pt")
    z3_ckpt = ckpt_dir / "stage1_Z3_NaiveEBM_EasyNeg.pt"
    assert z4_ckpt.is_file() and z3_ckpt.is_file(), f"Run Stage Z-1 first to produce {z4_ckpt} and {z3_ckpt}"

    report: dict[str, Any] = {
        "phase": "Phase Z Stage Z-2 (GSM8K Latent Reasoning, Verification, Localization & Certification)",
        "device": args.device,
        "splits": {
            "train_fit": int(train_fit["n_problems"]),
            "blind_dev": int(blind_dev["n_problems"]),
            "test_vault": int(test_vault["n_problems"]),
        },
        "arms": {},
        "paired_significance_test_vault": {},
    }

    raw_test: dict[str, dict[str, list[int]]] = {}

    def _record_arm(name: str, model: CalciteEWM | None, adapt_meta: dict[str, Any], do_plan: bool) -> None:
        print(f"\n[Stage Z-2 | {name}] Evaluating blind_dev ({blind_dev['n_problems']}) & test_vault ({test_vault['n_problems']})...", flush=True)
        dev_res = eval_gsm8k_suite(model, blind_dev, device=args.device, seed=args.seed, run_planning=False)
        tst_res = eval_gsm8k_suite(
            model, test_vault, device=args.device, seed=args.seed + 1, run_planning=do_plan, n_plan_tasks=250
        )
        raw_test[name] = {
            "swap_sum": tst_res["internal_step_swap"]["_raw_hits_sum"],
            "cross_max": tst_res["cross_problem_hard_sub"]["_raw_hits_max"],
            "num_max": tst_res["numeric_corruption"]["_raw_hits_max"],
            "miss_mean": tst_res["missing_logical_step"]["_raw_hits_sum"],
        }
        print(
            f"  [{name}] TEST_VAULT: Swap={tst_res['internal_step_swap']['pairwise_acc_sum_pct']:.2f}% | "
            f"CrossSub(max)={tst_res['cross_problem_hard_sub']['pairwise_acc_max_pct']:.2f}% "
            f"(loc={tst_res['cross_problem_hard_sub'].get('step_loc_acc_pct', 0):.1f}%) | "
            f"NumCorrupt(max)={tst_res['numeric_corruption']['pairwise_acc_max_pct']:.2f}% "
            f"(AUROC={tst_res['numeric_corruption']['cert_auroc_max']:.3f}) | "
            f"Missing={tst_res['missing_logical_step']['pairwise_acc_sum_pct']:.2f}%",
            flush=True,
        )
        report["arms"][name] = {
            "adapt": adapt_meta,
            "blind_dev": _strip_raw(dev_res),
            "test_vault": _strip_raw(tst_res),
        }
        save_json_atomic(out_path, report)

    # 1. B0 Raw Encoder Cosine
    _record_arm("B0_RawEncoder_Cosine", None, {"mode": "frozen_cosine"}, do_plan=False)

    # 2. Z4 Stage-1 Zero-Shot (0 GSM8K steps!)
    m_z4_zs, _ = _load_ewm_ckpt(z4_ckpt, args.device)
    _record_arm("Z4_Stage1_ZeroShot", m_z4_zs, {"mode": "zero_shot_from_stage1"}, do_plan=True)
    del m_z4_zs
    _cuda_cleanup()

    # 3. Z3 Stage-2 Adapted (Naive easy negatives control)
    m_z3_ad, meta_z3 = _adapt_on_gsm8k(
        z3_ckpt, train_fit, mode_override="naive_ebm", use_num_corrupt_neg=False,
        steps=args.adapt_steps, batch_size=args.batch_size, seed=args.seed, device=args.device,
    )
    _record_arm("Z3_Stage2_NaiveEBM", m_z3_ad, meta_z3, do_plan=False)
    del m_z3_ad
    _cuda_cleanup()

    # 4. Z4 Stage-2 Adapted Pure (Hard self-supervised on GSM8K train_fit, NO numeric-corrupt supervision)
    m_z4_pure, meta_z4_pure = _adapt_on_gsm8k(
        z4_ckpt, train_fit, mode_override=args.base_mode, use_num_corrupt_neg=False,
        steps=args.adapt_steps, batch_size=args.batch_size, seed=args.seed, device=args.device,
    )
    _record_arm("Z4_Stage2_GSM8K_Pure", m_z4_pure, meta_z4_pure, do_plan=True)
    del m_z4_pure
    _cuda_cleanup()

    # 5. Z4 Stage-2 Adapted + Numeric Corruption Hard Negatives (probe of frozen-encoder arithmetic ceiling!)
    m_z4_num, meta_z4_num = _adapt_on_gsm8k(
        z4_ckpt, train_fit, mode_override=args.base_mode, use_num_corrupt_neg=True,
        steps=args.adapt_steps, batch_size=args.batch_size, seed=args.seed, device=args.device,
    )
    _record_arm("Z4_Stage2_GSM8K_NumNeg", m_z4_num, meta_z4_num, do_plan=True)
    del m_z4_num
    _cuda_cleanup()

    # Paired McNemar significance on untouched test_vault
    sig: dict[str, Any] = {}
    for target in ("Z4_Stage1_ZeroShot", "Z3_Stage2_NaiveEBM", "Z4_Stage2_GSM8K_Pure", "Z4_Stage2_GSM8K_NumNeg"):
        for ref in ("B0_RawEncoder_Cosine", "Z3_Stage2_NaiveEBM", "Z4_Stage1_ZeroShot", "Z4_Stage2_GSM8K_Pure"):
            if target == ref:
                continue
            sig[f"{target}_vs_{ref}"] = {
                k: mcnemar_exact_p(raw_test[ref][k], raw_test[target][k])
                for k in ("swap_sum", "cross_max", "num_max", "miss_mean")
            }
    report["paired_significance_test_vault"] = sig
    save_json_atomic(out_path, report)
    print(f"\n[Phase Z-2] COMPLETE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
