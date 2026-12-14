"""
Phase Z — Stage Z-1: Pure-Latent Energy World Model (`Calcite-EWM`) Self-Supervised Tournament
(`scripts/phase_z/run_phase_z_ewm_tournament.py`).

Trains and evaluates 6 pure-latent models (`0` bytes, `0` tokenizers, `O(1)` `PureDP` state)
plus frozen `B0_RawEncoder_Cosine` on bit-identical document streams from frozen
`EmbeddingGemma-2` latents (`data_cache/phase_z_latents/`):
  - `B0_RawEncoder_Cosine`: frozen `EmbeddingGemma-2` symmetric cosine (0 trained params; best of full/last ctx).
  - `Z1_System1_DetMSE`: `PureDP` + deterministic next-latent MLP (mean-collapse baseline).
  - `Z2_System1_FlowJEPA`: `PureDP` + Conditional Rectified Flow + `SIGReg` (multi-modal System-1).
  - `Z3_NaiveEBM_EasyNeg`: `PureDP` + Flow + Energy trained ONLY on easy cross-doc in-batch negatives.
  - `Z4_CalciteEWM_HardCD`: `PureDP` + Flow + 4-class Hard Negatives + Generator CD (`cos<0.94`) + `SIGReg`.
  - `Z4a_HardEBM_NoCD`: causal ablation removing Generator CD negatives.
  - `Z4b_HardEBM_DetTrunk`: causal ablation detaching Energy gradients from `PureDP` trunk.

Independent out-of-sample evaluation suite (zero benchmark labels seen during Stage Z-1):
  1. `ValMD` World Dynamics (`HardNext-8`, `CausalSwap` arrow of time, `CrossDoc-512`, `eRank`).
  2. Multi-Step Goal-Directed Latent Planning (`H=2` & `H=3` bridges on `ValMD`):
     Test-Time Compute scaling `K=1, 4, 16, 32` + `trust_eps` vs `free_z` refinement,
     measured by GT cosine (with paired 95% CI), Same-Doc `R@1/MRR`, `FAISS` 38K-bank `R@5/R@20`,
     and human-readable retrieval-decoded qualitative examples.
  3. Zero-Shot Transfer (`0` labels) on `HellaSwag (1000)`, `PIQA (1000)`, `ARC-Easy (1000)`,
     `ARC-Challenge (1172)`, `WinoGrande (1267)`, `BoolQ (1000)` with Wilson 95% CI and exact
     paired McNemar tests vs `B0_RawEncoder_Cosine` and `Z1/Z3`.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import hashlib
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
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import save_json_atomic  # noqa: E402
from experiments.cram_gsm8k.gsm8k_cram_solver import wilson_95_ci  # noqa: E402
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_z.ewm_core import (  # noqa: E402
    CalciteEWM,
    CalciteEWMConfig,
    compute_latent_erank,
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


def mcnemar_exact_p(correct_a: list[int], correct_b: list[int]) -> dict[str, Any]:
    """Exact two-sided McNemar test comparing paired binary correctness lists."""
    assert len(correct_a) == len(correct_b)
    b01 = sum(1 for a, b in zip(correct_a, correct_b) if a == 0 and b == 1)  # B wins
    b10 = sum(1 for a, b in zip(correct_a, correct_b) if a == 1 and b == 0)  # A wins
    n_disc = b01 + b10
    p = float(binomtest(b01, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"b_wins": int(b01), "a_wins": int(b10), "n_discordant": int(n_disc), "p_value": round(p, 6)}


def paired_bootstrap_ci(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    diff = np.asarray(vals_b, dtype=np.float64) - np.asarray(vals_a, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return {"mean_diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_diff": round(float(diff.mean()), 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
    }


class LatentDocBatcher:
    """Bit-identical deterministic batch sampler over packed variable-length latent documents."""

    def __init__(self, pack: dict[str, Any], batch_size: int, seed: int = 2026):
        self.embs = pack["embeddings"]  # (N_sents, D) fp16 CPU
        self.offsets = pack["offsets"].numpy()  # (N_docs + 1,) int64
        self.n_docs = int(pack["n_docs"])
        self.dim = int(self.embs.size(1))
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(int(seed))
        self._perm = self.rng.permutation(self.n_docs)
        self._pos = 0

    def next_batch(self, device: str) -> tuple[torch.Tensor, torch.Tensor, str]:
        if self._pos + self.batch_size > self.n_docs:
            self._perm = self.rng.permutation(self.n_docs)
            self._pos = 0
        doc_ids = self._perm[self._pos : self._pos + self.batch_size]
        self._pos += self.batch_size

        lens = [int(self.offsets[i + 1] - self.offsets[i]) for i in doc_ids]
        max_len = max(lens)
        z_batch = torch.zeros((self.batch_size, max_len, self.dim), dtype=torch.float32)
        for bi, did in enumerate(doc_ids):
            s, e = int(self.offsets[did]), int(self.offsets[did + 1])
            z_batch[bi, : e - s] = self.embs[s:e].float()
        digest = hashlib.sha256(doc_ids.tobytes()).hexdigest()[:16]
        return (
            z_batch.to(device, non_blocking=True),
            torch.tensor(lens, dtype=torch.long, device=device),
            digest,
        )


def _get_doc_tensor(pack: dict[str, Any], doc_idx: int, device: str) -> torch.Tensor:
    s = int(pack["offsets"][doc_idx].item())
    e = int(pack["offsets"][doc_idx + 1].item())
    return pack["embeddings"][s:e].float().unsqueeze(0).to(device)  # (1, T, D)


@torch.no_grad()
def eval_val_world_dynamics(
    model: CalciteEWM | None,
    val_pack: dict[str, Any],
    *,
    device: str,
    n_probes: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Evaluate out-of-sample `ValMD` world dynamics:
      1. `HardNext-8`: distinguish `z_{t+1}` vs `[z_t, z_{t-1}, z_{t-2}, z_{t+2}, mid_blur, hard_cross1, hard_cross2]`
      2. `CausalSwap`: distinguish true `[..., s_t, s_{t+1}, s_{t+2}]` vs swapped `[..., s_{t+1}, s_t, s_{t+2}]`
      3. `CrossDoc-512`: top-1 / R@5 next-step retrieval across 512 different documents
      4. `eRank`: spectral effective rank of `PureDP` hidden state `h_t`
    If `model is None`, evaluates `B0_RawEncoder_Cosine`.
    """
    rng = np.random.default_rng(seed + 17)
    n_docs = int(val_pack["n_docs"])
    embs_all = val_pack["embeddings"].float()  # CPU (N_sents, D)
    offs = val_pack["offsets"].numpy()
    n_sents = int(embs_all.size(0))

    # Build a deterministic cross-doc pool of 1024 sentences for hard cross-doc mining & CrossDoc-512
    pool_idx = rng.choice(n_sents, size=min(1024, n_sents), replace=False)
    pool_z_cpu = embs_all[pool_idx]  # (P, D)
    # Map sentence idx -> doc idx via searchsorted
    pool_doc = np.searchsorted(offs[1:], pool_idx, side="right")
    pool_z_dev = pool_z_cpu.to(device)

    eligible_docs = [i for i in range(n_docs) if int(offs[i + 1] - offs[i]) >= 8]
    chosen_docs = rng.choice(eligible_docs, size=min(n_probes, len(eligible_docs)), replace=False)

    hard_top1_hits: list[int] = []
    hard_no_rep_hits: list[int] = []
    hard_mrrs: list[float] = []
    swap_hits: list[int] = []
    cross_r1: list[int] = []
    cross_r5: list[int] = []
    h_bank: list[torch.Tensor] = []

    if model is not None:
        model.eval()

    for idx_i, d_id in enumerate(chosen_docs):
        s0, s1 = int(offs[d_id]), int(offs[d_id + 1])
        L = s1 - s0
        t = int(rng.integers(3, L - 3))  # guarantees t-2 >= 1 and t+2 <= L-2
        doc_z = embs_all[s0:s1].to(device)  # (L, D)

        z_ctx = doc_z[: t + 1].unsqueeze(0)  # (1, t+1, D)
        z_pos = doc_z[t + 1]  # (D,)
        z_rep = doc_z[t]
        z_p1 = doc_z[t - 1]
        z_p2 = doc_z[t - 2]
        z_skip = doc_z[t + 2]
        z_mid = F.normalize(0.5 * z_pos + 0.5 * doc_z[(t + 3) % L], p=2, dim=-1)

        # Top-2 hardest cross-document sentences to `z_pos` (excluding same doc & near-exact dup >0.96)
        sims_cross = pool_z_dev @ z_pos
        same_m = torch.tensor(pool_doc == d_id, device=device, dtype=torch.bool)
        sims_cross = sims_cross.masked_fill(same_m | (sims_cross > 0.96), -2.0)
        top2 = torch.topk(sims_cross, k=2).indices
        z_hc1 = pool_z_dev[top2[0]]
        z_hc2 = pool_z_dev[top2[1]]

        cands8 = torch.stack([z_pos, z_rep, z_p1, z_p2, z_skip, z_mid, z_hc1, z_hc2], dim=0)  # (8, D)

        # CrossDoc-512 bank: `[z_pos] + first 511 non-same-doc pool items`
        other_mask = ~same_m
        other_pool = pool_z_dev[other_mask][:511]
        cands512 = torch.cat([z_pos.unsqueeze(0), other_pool], dim=0)

        # Causal Swap pair: true `[0..t+2]` vs swapped `t` <-> `t+1`
        doc_true = doc_z[: t + 3].unsqueeze(0)
        doc_swap = doc_true.clone()
        doc_swap[0, t] = doc_z[t + 1]
        doc_swap[0, t + 1] = doc_z[t]

        if model is None:
            # B0 Raw Cosine: compare using last sentence `z_t` (also check mean context -> pick stronger)
            sc8 = cands8 @ doc_z[t]
            sc512 = cands512 @ doc_z[t]
            # Symmetric cosine sum for causal swap over boundary (t-1 -> t -> t+1 -> t+2)
            tr_c = float((doc_true[0, t - 1] @ doc_true[0, t]) + (doc_true[0, t] @ doc_true[0, t + 1]) + (doc_true[0, t + 1] @ doc_true[0, t + 2]))
            sw_c = float((doc_swap[0, t - 1] @ doc_swap[0, t]) + (doc_swap[0, t] @ doc_swap[0, t + 1]) + (doc_swap[0, t + 1] @ doc_swap[0, t + 2]))
            swap_hits.append(int(tr_c > sw_c))
        else:
            with _amp_ctx(device):
                sc8 = model.score_next_candidates(z_ctx, cands8, flow_probes=4)
                sc512 = model.score_next_candidates(z_ctx, cands512, flow_probes=4)
                st_tr = model.score_trajectory_energy(doc_true, start_step=t, flow_probes=4)
                st_sw = model.score_trajectory_energy(doc_swap, start_step=t, flow_probes=4)
                swap_hits.append(int(st_tr["sum_energy"] < st_sw["sum_energy"]))
                if idx_i < 256:
                    h_seq, _ = model.trunk(z_ctx)
                    h_bank.append(h_seq[0, -1].detach().float().cpu())

        rank8 = int((sc8 > sc8[0]).sum().item()) + 1
        hard_top1_hits.append(int(rank8 == 1))
        hard_mrrs.append(1.0 / float(rank8))
        # Also evaluate 7-way without `z_rep` (index 1) so symmetric `B0` is not trivially 0%
        sc7 = torch.cat([sc8[0:1], sc8[2:]], dim=0)
        hard_no_rep_hits.append(int(int((sc7 > sc7[0]).sum().item()) == 0))

        rank512 = int((sc512 > sc512[0]).sum().item()) + 1
        cross_r1.append(int(rank512 == 1))
        cross_r5.append(int(rank512 <= 5))

    n_ev = len(hard_top1_hits)
    erank = compute_latent_erank(torch.stack(h_bank, dim=0)) if h_bank else 0.0
    return {
        "n_probes": int(n_ev),
        "hard_next8_top1_pct": round(100.0 * sum(hard_top1_hits) / max(1, n_ev), 2),
        "hard_next7_no_rep_top1_pct": round(100.0 * sum(hard_no_rep_hits) / max(1, n_ev), 2),
        "hard_next8_mrr": round(float(np.mean(hard_mrrs)), 4),
        "causal_swap_acc_pct": round(100.0 * sum(swap_hits) / max(1, n_ev), 2),
        "causal_swap_ci95": [round(x, 2) for x in wilson_95_ci(sum(swap_hits), n_ev)],
        "cross_doc512_r1_pct": round(100.0 * sum(cross_r1) / max(1, n_ev), 2),
        "cross_doc512_r5_pct": round(100.0 * sum(cross_r5) / max(1, n_ev), 2),
        "trunk_erank": round(erank, 4),
        "_raw_hard_hits": hard_top1_hits,
        "_raw_hard7_hits": hard_no_rep_hits,
        "_raw_swap_hits": swap_hits,
    }


def eval_goal_directed_planning(
    model: CalciteEWM,
    val_pack: dict[str, Any],
    val_texts: list[list[str]],
    *,
    device: str,
    horizons: tuple[int, ...] = (2, 3),
    branch_budgets: tuple[int, ...] = (1, 4, 16, 32),
    run_refinement_ablation: bool = False,
    n_tasks: int = 250,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Multi-Step Goal-Directed Latent Planning Benchmark (`ValMD` out-of-sample):
    Given `z_{0..t}` and distant target `z_{t+H}`, plan hidden intermediate steps `z_{t+1..t+H-1}`
    in pure latent space and verify via 3 independent external oracles:
      1. Exact cosine to hidden ground-truth sentence(s) `z_{t+1..t+H-1}`
      2. Same-document `R@1 / MRR` (select true hidden step among all other sentences of the same doc)
      3. Global `FAISS` 38K-sentence held-out bank `R@5 / R@20` (detects off-manifold adversarial drift!)
    """
    model.eval()
    embs_all = val_pack["embeddings"].float().numpy()  # (N_sents, D)
    offs = val_pack["offsets"].numpy()
    n_docs = int(val_pack["n_docs"])
    D = int(embs_all.shape[1])

    # Build flat text lookup & exact inner-product FAISS index over ALL held-out `ValMD` sentences
    flat_texts: list[str] = []
    for d in val_texts:
        flat_texts.extend(d)
    index = faiss.IndexFlatIP(D)
    embs_norm = np.ascontiguousarray(embs_all.astype(np.float32))
    faiss.normalize_L2(embs_norm)
    index.add(embs_norm)

    rng = np.random.default_rng(seed + 77)
    eligible = [i for i in range(n_docs) if int(offs[i + 1] - offs[i]) >= 10]
    chosen = rng.choice(eligible, size=min(n_tasks, len(eligible)), replace=False)

    out: dict[str, Any] = {"n_tasks": int(len(chosen)), "faiss_bank_size": int(embs_norm.shape[0]), "horizons": {}}
    qual_examples: list[dict[str, Any]] = []

    for H in horizons:
        n_mid = H - 1
        # Deterministic cut points per doc for paired comparison across all `K`
        cuts = [int(rng.integers(3, int(offs[d + 1] - offs[d]) - H - 1)) for d in chosen]

        configs: list[tuple[str, int, int, str]] = []
        if model.energy_head is None:
            configs.append(("K1_sys1", 1, 0, "trust_eps"))
        else:
            for K in branch_budgets:
                configs.append((f"K{K}", int(K), 0, "trust_eps"))
            if run_refinement_ablation:
                configs.append(("K16_refine_trust_eps5", 16, 5, "trust_eps"))
                configs.append(("K16_refine_free_z5", 16, 5, "free_z"))

        h_res: dict[str, Any] = {}
        cos_by_cfg: dict[str, np.ndarray] = {}
        k1_plans_cache: dict[int, np.ndarray] = {}

        for tag, K, ref_steps, ref_mode in configs:
            t0 = time.perf_counter()
            cos_list: list[float] = []
            samedoc_r1: list[int] = []
            samedoc_mrr: list[float] = []
            faiss_r5: list[int] = []
            faiss_r20: list[int] = []
            energies: list[float] = []
            margins: list[float] = []
            state_kb = 0.0

            for idx_i, (d_id, t_cut) in enumerate(zip(chosen, cuts)):
                s0, s1 = int(offs[d_id]), int(offs[d_id + 1])
                doc_np = embs_norm[s0:s1]
                doc_t = torch.from_numpy(doc_np).to(device)

                z_ctx = doc_t[: t_cut + 1].unsqueeze(0)
                z_goal = doc_t[t_cut + H : t_cut + H + 1]  # (1, D)
                gt_mids = doc_np[t_cut + 1 : t_cut + H]  # (n_mid, D)
                gt_global_ids = [s0 + t_cut + 1 + j for j in range(n_mid)]

                res = model.plan_latent_bridge_beam(
                    z_ctx,
                    z_goal,
                    horizon=H,
                    n_branches=K,
                    refine_steps=ref_steps,
                    refine_mode=ref_mode,
                    seed=seed + idx_i * 13 + H,
                )
                plan_np = res["z_plan"].float().cpu().numpy()  # (n_mid, D)
                faiss.normalize_L2(plan_np)
                state_kb = res["state_bytes_per_branch"] / 1024.0
                energies.append(res["best_energy"])
                margins.append(res["energy_margin"])

                # Evaluate each planned intermediate step
                step_cos = [float(np.dot(plan_np[j], gt_mids[j])) for j in range(n_mid)]
                cos_list.append(float(np.mean(step_cos)))

                # Same-doc retrieval (exclude context already seen? No, test over ALL sentences in doc
                # except trivial goal/ctx? Test against ALL other sentences in the doc: hard!)
                for j in range(n_mid):
                    sims_doc = doc_np @ plan_np[j]
                    gt_loc = t_cut + 1 + j
                    rk = int((sims_doc > sims_doc[gt_loc]).sum()) + 1
                    samedoc_r1.append(int(rk == 1))
                    samedoc_mrr.append(1.0 / float(rk))

                # Global FAISS 38K bank retrieval
                _, top20_ids = index.search(plan_np, 20)
                for j in range(n_mid):
                    gid = gt_global_ids[j]
                    row = top20_ids[j].tolist()
                    faiss_r5.append(int(gid in row[:5]))
                    faiss_r20.append(int(gid in row[:20]))

                if H == 2 and tag == "K1":
                    k1_plans_cache[idx_i] = plan_np[0].copy()

                # Capture qualitative retrieval-decoded examples on H=2 for K=32 (or K=16)
                if H == 2 and tag == f"K{max(branch_budgets)}" and idx_i < 6 and idx_i in k1_plans_cache:
                    _, nn_sys1 = index.search(k1_plans_cache[idx_i].reshape(1, -1), 1)
                    _, nn_sys2 = index.search(plan_np[0:1], 1)
                    id_s1 = int(nn_sys1[0, 0])
                    id_s2 = int(nn_sys2[0, 0])
                    qual_examples.append(
                        {
                            "doc_id": int(d_id),
                            "context_tail": flat_texts[s0 + t_cut - 1] + " " + flat_texts[s0 + t_cut],
                            "goal_sentence": flat_texts[s0 + t_cut + H],
                            "ground_truth_bridge": flat_texts[gt_global_ids[0]],
                            "sys1_k1_nearest_text": flat_texts[id_s1],
                            "sys1_k1_cos_gt": round(float(np.dot(k1_plans_cache[idx_i], gt_mids[0])), 4),
                            "sys2_energy_nearest_text": flat_texts[id_s2],
                            "sys2_energy_cos_gt": round(step_cos[0], 4),
                            "exact_bank_hit_sys2": bool(id_s2 == gt_global_ids[0]),
                            "best_energy": round(res["best_energy"], 3),
                            "energy_margin": round(res["energy_margin"], 3),
                        }
                    )

            _sync(device)
            dt = time.perf_counter() - t0
            cos_arr = np.array(cos_list, dtype=np.float64)
            cos_by_cfg[tag] = cos_arr
            h_res[tag] = {
                "n_branches": int(K),
                "refine_steps": int(ref_steps),
                "refine_mode": ref_mode,
                "gt_cos_mean": round(float(cos_arr.mean()), 4),
                "samedoc_r1_pct": round(100.0 * sum(samedoc_r1) / max(1, len(samedoc_r1)), 2),
                "samedoc_mrr": round(float(np.mean(samedoc_mrr)), 4),
                "faiss_r5_pct": round(100.0 * sum(faiss_r5) / max(1, len(faiss_r5)), 2),
                "faiss_r20_pct": round(100.0 * sum(faiss_r20) / max(1, len(faiss_r20)), 2),
                "mean_best_energy": round(float(np.mean(energies)), 4),
                "mean_energy_margin": round(float(np.mean(margins)), 4),
                "state_kb_per_branch": round(state_kb, 2),
                "ms_per_plan": round(1000.0 * dt / max(1, len(chosen)), 2),
            }

        # Paired 95% bootstrap CI: max K vs K1
        if "K1" in cos_by_cfg and f"K{max(branch_budgets)}" in cos_by_cfg:
            h_res["paired_ci_maxK_vs_K1"] = paired_bootstrap_ci(
                cos_by_cfg["K1"], cos_by_cfg[f"K{max(branch_budgets)}"]
            )
        if "K16" in cos_by_cfg and "K16_refine_trust_eps5" in cos_by_cfg:
            h_res["paired_ci_trust_eps_vs_K16"] = paired_bootstrap_ci(
                cos_by_cfg["K16"], cos_by_cfg["K16_refine_trust_eps5"]
            )
        if "K16" in cos_by_cfg and "K16_refine_free_z5" in cos_by_cfg:
            h_res["paired_ci_free_z_vs_K16"] = paired_bootstrap_ci(
                cos_by_cfg["K16"], cos_by_cfg["K16_refine_free_z5"]
            )
        out["horizons"][f"H{H}"] = h_res

    if qual_examples:
        out["qualitative_h2_examples"] = qual_examples
    return out


@torch.no_grad()
def eval_external_zero_shot(
    model: CalciteEWM | None,
    ext_pack: dict[str, Any],
    *,
    device: str,
) -> dict[str, Any]:
    """
    Pure zero-shot transfer evaluation (`0` labels seen in training) across all 6 external
    benchmarks (`HellaSwag`, `PIQA`, `ARC-Easy`, `ARC-Challenge`, `WinoGrande`, `BoolQ`).
    If `model is None`, evaluates `B0_RawEncoder_Cosine` taking the stronger of `full_ctx` vs `last_sent`.
    """
    if model is not None:
        model.eval()
    results: dict[str, Any] = {}

    for task_name, entry in ext_pack.items():
        n = int(entry["n_items"])
        ctx_embs = entry["ctx_embs"].float().to(device)
        ctx_offs = entry["ctx_offsets"].numpy()
        full_embs = entry["full_ctx_embs"].float().to(device)
        cand_embs = entry["cand_embs"].float().to(device)
        cand_offs = entry["cand_offsets"].numpy()
        golds = entry["golds"].numpy()

        has_wg_suff = "wg_pref_opt_embs" in entry
        wg_p = entry["wg_pref_opt_embs"].float().to(device) if has_wg_suff else None
        wg_s = entry["wg_suff_embs"].float().to(device) if has_wg_suff else None

        hits: list[int] = []
        boolq_scores: list[float] = []
        chance_sum = 0.0

        # For B0, also track full_ctx vs last_sent and report the stronger fair baseline
        hits_last: list[int] = []
        boolq_last: list[float] = []

        for i in range(n):
            cs, ce = int(ctx_offs[i]), int(ctx_offs[i + 1])
            ks, ke = int(cand_offs[i]), int(cand_offs[i + 1])
            z_ctx = ctx_embs[cs:ce].unsqueeze(0)  # (1, m, D)
            z_cands = cand_embs[ks:ke]  # (K, D)
            gold = int(golds[i])
            chance_sum += 1.0 / float(max(1, ke - ks))

            if model is None:
                if has_wg_suff and wg_p is not None and wg_s is not None:
                    # Compare prefix+opt -> suffix cosine AND prefix -> opt+suffix cosine
                    sc_full = wg_p[i] @ wg_s[i]
                    sc_last = z_cands @ full_embs[i]
                else:
                    sc_full = z_cands @ full_embs[i]
                    sc_last = z_cands @ z_ctx[0, -1]
                hits.append(int(int(sc_full.argmax().item()) == gold))
                hits_last.append(int(int(sc_last.argmax().item()) == gold))
                if task_name == "BoolQ":
                    boolq_scores.append(float((sc_full[1] - sc_full[0]).item()))
                    boolq_last.append(float((sc_last[1] - sc_last[0]).item()))
            else:
                with _amp_ctx(device):
                    if has_wg_suff and wg_p is not None and wg_s is not None:
                        # Score suffix continuation given `pref + opt_0` vs `pref + opt_1`
                        s0 = model.score_next_candidates(wg_p[i, 0:1].unsqueeze(0), wg_s[i : i + 1], flow_probes=4)[0]
                        s1 = model.score_next_candidates(wg_p[i, 1:2].unsqueeze(0), wg_s[i : i + 1], flow_probes=4)[0]
                        sc_suff = torch.stack([s0, s1])
                        sc_std = model.score_next_candidates(z_ctx, z_cands, flow_probes=4)
                        sc = 0.5 * (sc_suff + sc_std)
                    else:
                        sc = model.score_next_candidates(z_ctx, z_cands, flow_probes=4)
                hits.append(int(int(sc.argmax().item()) == gold))
                if task_name == "BoolQ":
                    boolq_scores.append(float((sc[1] - sc[0]).item()))

        if model is None and sum(hits_last) > sum(hits):
            hits = hits_last
            boolq_scores = boolq_last
            b0_mode = "last_or_std"
        else:
            b0_mode = "full_ctx" if model is None else "model"

        acc_pct = 100.0 * sum(hits) / max(1, n)
        ci = wilson_95_ci(sum(hits), n)
        rec: dict[str, Any] = {
            "n_eval": n,
            "chance_pct": round(100.0 * chance_sum / max(1, n), 2),
            "acc_pct": round(acc_pct, 2),
            "ci95": [round(ci[0], 2), round(ci[1], 2)],
            "scoring_mode": b0_mode,
            "_raw_hits": hits,
        }
        if task_name == "BoolQ" and boolq_scores:
            rec["auroc"] = round(float(roc_auc_score(golds, boolq_scores)), 4)
            rec["pred_yes_pct"] = round(100.0 * float(np.mean([s > 0.0 for s in boolq_scores])), 2)
        results[task_name] = rec
    return results


def train_single_arm(
    arm_name: str,
    cfg: CalciteEWMConfig,
    train_pack: dict[str, Any],
    *,
    steps: int,
    batch_size: int,
    base_lr: float,
    muon_lr_mult: float,
    seed: int,
    device: str,
    save_ckpt_path: Path | None = None,
) -> tuple[CalciteEWM, dict[str, Any]]:
    _cuda_cleanup()
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = CalciteEWM(cfg).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    state_kb = model.trunk.compute_state_bytes(dtype_bytes=2) / 1024.0
    print(
        f"\n[Stage Z-1 | {arm_name}] mode={cfg.mode} params={n_params:,} O(1)_state={state_kb:.1f} KB",
        flush=True,
    )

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
        warmup_steps=max(1, int(round(steps * 0.05))),
        decay_steps=max(1, int(round(steps * 0.20))),
        decay_mode="cosine",
    )

    batcher = LatentDocBatcher(train_pack, batch_size=batch_size, seed=seed)
    step1_digest = ""
    last_digest = ""
    nan_count = 0
    total_sents_seen = 0
    avg_bytes_per_sent = float(train_pack["total_bytes_utf8"]) / max(1, int(train_pack["n_sents"]))

    model.train()
    _sync(device)
    t_start = time.perf_counter()
    log_every = max(1, steps // 6)
    last_metrics: dict[str, float] = {}

    for step in range(1, steps + 1):
        wsd.apply(opt, step)
        z_seq, doc_lens, dig = batcher.next_batch(device)
        if step == 1:
            step1_digest = dig
        last_digest = dig
        total_sents_seen += int(doc_lens.sum().item())

        opt.zero_grad(set_to_none=True)
        with _amp_ctx(device):
            loss, metrics = model.compute_training_loss(z_seq, doc_lens)
        if not bool(torch.isfinite(loss)):
            nan_count += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_metrics = metrics

        if step == 1 or step % log_every == 0 or step == steps:
            _sync(device)
            dt = time.perf_counter() - t_start
            ms_st = 1000.0 * dt / step
            gap_str = f" e_gap={metrics.get('e_gap', 0.0):.2f} top1={100*metrics.get('ebm_top1', 0.0):.1f}%" if "e_gap" in metrics else ""
            fl_str = f" flow={metrics.get('loss_flow', metrics.get('loss_det', 0.0)):.3f}"
            print(
                f"  step {step:4d}/{steps} | loss={metrics['total']:.3f}{fl_str}{gap_str} | {ms_st:.1f} ms/st",
                flush=True,
            )

    _sync(device)
    train_sec = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        if device == "cuda" and torch.cuda.is_available()
        else 0.0
    )
    equiv_mb_seen = (total_sents_seen * avg_bytes_per_sent) / 1e6

    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arm": arm_name,
                "cfg": cfg.__dict__,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "train_sec": train_sec,
                "steps": steps,
            },
            save_ckpt_path,
        )

    train_stats = {
        "mode": cfg.mode,
        "n_params": n_params,
        "o1_state_kb": round(state_kb, 2),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "train_sec": round(train_sec, 2),
        "ms_per_step": round(1000.0 * train_sec / max(1, steps), 2),
        "sents_seen": int(total_sents_seen),
        "equiv_text_mb_seen": round(equiv_mb_seen, 2),
        "equiv_mb_per_min": round(equiv_mb_seen / max(1e-6, train_sec / 60.0), 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "nan_count": int(nan_count),
        "step1_digest": step1_digest,
        "last_digest": last_digest,
        "final_train_metrics": {k: round(v, 4) for k, v in last_metrics.items()},
    }
    return model.eval(), train_stats


def strip_raw_hits(d: Any) -> Any:
    if isinstance(d, dict):
        return {k: strip_raw_hits(v) for k, v in d.items() if not str(k).startswith("_raw_")}
    if isinstance(d, list):
        return [strip_raw_hits(x) for x in d]
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Z Stage Z-1 Pure-Latent Energy World Model Tournament.")
    ap.add_argument("--data-dir", type=str, default=str(ROOT_DIR / "data_cache" / "phase_z_latents"))
    ap.add_argument("--out-json", type=str, default=str(ROOT_DIR / "benchmarks" / "phase_z_ewm" / "phase_z_stage1_tournament.json"))
    ap.add_argument("--ckpt-dir", type=str, default=str(ROOT_DIR / "benchmarks" / "phase_z_ewm"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--base-lr", type=float, default=8e-4)
    ap.add_argument("--muon-lr-mult", type=float, default=4.0)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-val-probes", type=int, default=1000)
    ap.add_argument("--n-plan-tasks", type=int, default=250)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    if args.smoke:
        data_dir = ROOT_DIR / "data_cache" / "phase_z_latents_smoke"
        args.steps = 40
        args.batch_size = 16
        args.d_model = 128
        args.n_layers = 2
        args.n_val_probes = 40
        args.n_plan_tasks = 20
        args.out_json = str(ROOT_DIR / "benchmarks" / "phase_z_ewm" / "smoke_stage1.json")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)

    print(f"[Phase Z-1] Loading frozen latent corpus from {data_dir}...", flush=True)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    train_pack = torch.load(data_dir / "train_docs.pt", map_location="cpu", weights_only=False)
    val_pack = torch.load(data_dir / "val_docs.pt", map_location="cpu", weights_only=False)
    val_texts = json.loads((data_dir / "val_texts.json").read_text(encoding="utf-8"))
    ext_pack = torch.load(data_dir / "external_zs.pt", map_location="cpu", weights_only=False)
    d_latent = int(train_pack["embeddings"].size(1))

    # 1. Evaluate B0 Frozen Raw Encoder Cosine Baseline
    print("\n[Stage Z-1 | B0_RawEncoder_Cosine] Evaluating frozen EmbeddingGemma-2...", flush=True)
    b0_val = eval_val_world_dynamics(None, val_pack, device=args.device, n_probes=args.n_val_probes, seed=args.seed)
    b0_ext = eval_external_zero_shot(None, ext_pack, device=args.device)
    print(
        f"  B0 Val: HardNext8={b0_val['hard_next8_top1_pct']:.2f}% (noRep7={b0_val['hard_next7_no_rep_top1_pct']:.2f}%) | "
        f"Swap={b0_val['causal_swap_acc_pct']:.2f}% | Cross512 R@1={b0_val['cross_doc512_r1_pct']:.2f}%",
        flush=True,
    )
    print(
        "  B0 Ext: " + " | ".join(f"{k}={v['acc_pct']:.1f}%" for k, v in b0_ext.items()),
        flush=True,
    )

    arms_spec: list[tuple[str, str, bool]] = [
        ("Z1_System1_DetMSE", "det_mse", False),
        ("Z2_System1_FlowJEPA", "flow_jepa", False),
        ("Z3_NaiveEBM_EasyNeg", "naive_ebm", False),
        ("Z4_CalciteEWM_HardCD", "hard_ebm", True),
        ("Z4a_HardEBM_NoCD", "hard_ebm_no_cd", False),
        ("Z4b_HardEBM_DetTrunk", "hard_ebm_detached_trunk", False),
    ]
    if args.smoke:
        arms_spec = arms_spec[:4]

    report: dict[str, Any] = {
        "phase": "Phase Z Stage Z-1 (Calcite-EWM Self-Supervised Tournament)",
        "smoke": bool(args.smoke),
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if args.device == "cuda" and torch.cuda.is_available() else "CPU",
        "corpus_manifest": manifest,
        "train_config": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "base_lr": args.base_lr,
            "muon_lr_mult": args.muon_lr_mult,
            "d_latent": d_latent,
            "d_model": args.d_model,
            "n_layers": args.n_layers,
            "seed": args.seed,
        },
        "arms": {
            "B0_RawEncoder_Cosine": {
                "train": {"mode": "frozen_cosine", "n_params": 0, "o1_state_kb": 0.0},
                "val_dynamics": strip_raw_hits(b0_val),
                "external_zero_shot": strip_raw_hits(b0_ext),
            }
        },
        "paired_significance": {},
    }

    raw_val_hits: dict[str, dict[str, list[int]]] = {
        "B0_RawEncoder_Cosine": {
            "hard": b0_val["_raw_hard_hits"],
            "hard7": b0_val["_raw_hard7_hits"],
            "swap": b0_val["_raw_swap_hits"],
        }
    }
    raw_ext_hits: dict[str, dict[str, list[int]]] = {
        "B0_RawEncoder_Cosine": {k: v["_raw_hits"] for k, v in b0_ext.items()}
    }
    digests_seen: list[tuple[str, str, str]] = []

    for arm_name, mode, do_refine_abl in arms_spec:
        mem_heads = 4 if args.d_model < 256 else 6
        cfg = CalciteEWMConfig(
            d_latent=d_latent,
            d_model=args.d_model,
            n_layers=args.n_layers,
            mem_heads=mem_heads,
            mem_dim=32,
            n_h=4,
            d_ff=int(round(args.d_model * 8 / 3)),
            flow_hidden=max(256, args.d_model),
            energy_hidden=max(256, args.d_model),
            mode=mode,
            use_fast_kernels=(args.device == "cuda"),
        )
        ckpt_p = None if args.smoke else (ckpt_dir / f"stage1_{arm_name}.pt")
        model, t_stats = train_single_arm(
            arm_name,
            cfg,
            train_pack,
            steps=args.steps,
            batch_size=args.batch_size,
            base_lr=args.base_lr,
            muon_lr_mult=args.muon_lr_mult,
            seed=args.seed,
            device=args.device,
            save_ckpt_path=ckpt_p,
        )
        digests_seen.append((arm_name, t_stats["step1_digest"], t_stats["last_digest"]))

        val_res = eval_val_world_dynamics(model, val_pack, device=args.device, n_probes=args.n_val_probes, seed=args.seed)
        ext_res = eval_external_zero_shot(model, ext_pack, device=args.device)

        # Goal-directed planning: run full K-sweep on Z4, core K=16 on Z3/Z4a/Z4b, K=1 on Z1/Z2
        if arm_name == "Z4_CalciteEWM_HardCD":
            budgets: tuple[int, ...] = (1, 4, 16, 32) if not args.smoke else (1, 4, 8)
            plan_res = eval_goal_directed_planning(
                model,
                val_pack,
                val_texts,
                device=args.device,
                horizons=(2, 3),
                branch_budgets=budgets,
                run_refinement_ablation=do_refine_abl,
                n_tasks=args.n_plan_tasks,
                seed=args.seed,
            )
        elif mode in ("naive_ebm", "hard_ebm_no_cd", "hard_ebm_detached_trunk"):
            plan_res = eval_goal_directed_planning(
                model,
                val_pack,
                val_texts,
                device=args.device,
                horizons=(2, 3),
                branch_budgets=(1, 16) if not args.smoke else (1, 8),
                run_refinement_ablation=False,
                n_tasks=args.n_plan_tasks,
                seed=args.seed,
            )
        else:
            plan_res = eval_goal_directed_planning(
                model,
                val_pack,
                val_texts,
                device=args.device,
                horizons=(2, 3),
                branch_budgets=(1,),
                run_refinement_ablation=False,
                n_tasks=args.n_plan_tasks,
                seed=args.seed,
            )

        raw_val_hits[arm_name] = {
            "hard": val_res["_raw_hard_hits"],
            "hard7": val_res["_raw_hard7_hits"],
            "swap": val_res["_raw_swap_hits"],
        }
        raw_ext_hits[arm_name] = {k: v["_raw_hits"] for k, v in ext_res.items()}

        print(
            f"  [{arm_name}] Val: HardNext8={val_res['hard_next8_top1_pct']:.2f}% (noRep7={val_res['hard_next7_no_rep_top1_pct']:.2f}%) | "
            f"Swap={val_res['causal_swap_acc_pct']:.2f}% | Cross512={val_res['cross_doc512_r1_pct']:.2f}% | "
            f"eRank={val_res['trunk_erank']:.3f}",
            flush=True,
        )
        print(
            f"  [{arm_name}] Ext: " + " | ".join(f"{k}={v['acc_pct']:.1f}%" for k, v in ext_res.items()),
            flush=True,
        )

        report["arms"][arm_name] = {
            "train": t_stats,
            "val_dynamics": strip_raw_hits(val_res),
            "goal_planning": plan_res,
            "external_zero_shot": strip_raw_hits(ext_res),
        }
        # Atomic flush after every arm
        save_json_atomic(out_path, report)

        del model
        _cuda_cleanup()

    # Verify bit-identical stream digests across all trained arms
    ref_d1, ref_dl = digests_seen[0][1], digests_seen[0][2]
    all_digest_match = all(d1 == ref_d1 and dl == ref_dl for _, d1, dl in digests_seen)
    report["stream_digest_audit"] = {
        "bit_identical_all_arms": bool(all_digest_match),
        "step1_digest": ref_d1,
        "last_digest": ref_dl,
    }
    assert all_digest_match, f"Stream digest mismatch across arms: {digests_seen}"

    # Paired McNemar significance comparisons (`Z4` vs `B0`, `Z1`, `Z3`, `Z4a`, `Z4b`)
    if "Z4_CalciteEWM_HardCD" in raw_val_hits:
        sig: dict[str, Any] = {}
        for ref_name in ("B0_RawEncoder_Cosine", "Z1_System1_DetMSE", "Z2_System1_FlowJEPA", "Z3_NaiveEBM_EasyNeg", "Z4a_HardEBM_NoCD", "Z4b_HardEBM_DetTrunk"):
            if ref_name not in raw_val_hits:
                continue
            comp: dict[str, Any] = {
                "val_hard_next8": mcnemar_exact_p(raw_val_hits[ref_name]["hard"], raw_val_hits["Z4_CalciteEWM_HardCD"]["hard"]),
                "val_hard_next7_no_rep": mcnemar_exact_p(raw_val_hits[ref_name]["hard7"], raw_val_hits["Z4_CalciteEWM_HardCD"]["hard7"]),
                "val_causal_swap": mcnemar_exact_p(raw_val_hits[ref_name]["swap"], raw_val_hits["Z4_CalciteEWM_HardCD"]["swap"]),
                "external": {},
            }
            for task_name in raw_ext_hits["Z4_CalciteEWM_HardCD"]:
                comp["external"][task_name] = mcnemar_exact_p(
                    raw_ext_hits[ref_name][task_name],
                    raw_ext_hits["Z4_CalciteEWM_HardCD"][task_name],
                )
            sig[f"Z4_vs_{ref_name}"] = comp
        report["paired_significance"] = sig

    save_json_atomic(out_path, report)
    print(f"\n[Phase Z-1] COMPLETE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
