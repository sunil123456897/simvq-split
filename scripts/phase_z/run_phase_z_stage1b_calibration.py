"""
Phase Z — Stage Z-1b: Anti-Overfit Early-Stop Curve (`300 / 600 / 1200` steps),
Calibrated Flow Planning Temperature, and `O(1)` PureDP Real-Bridge Energy Planning
(`scripts/phase_z/run_phase_z_stage1b_calibration.py`).

Tests the two decisive diagnostic hypotheses surfaced by Stage Z-1:
1. Overfitting & Negative-Balance Hypothesis: Stage Z-1 trained for 16 epochs (`3,000` steps,
   `train top1 = 99.4%`), hurting `Cross512` (`34.3%` in `Z4` vs `68.8%` in `Z3`) and external
   zero-shot transfer. Here we evaluate `Z5_CalciteEWM_Balanced_NoCD` (`n_negatives=28` with
   strong global cross-doc anchor + hard same-doc temporal negatives, `weight_decay=0.05`, NO
   2-step CD shortcut) at `300`, `600`, and `1,200` steps (`1.6`, `3.2`, `6.4` epochs).
2. Calibrated Continuous Flow Search (`eps_scale = 0.40` vs `1.00`, `K=1..32`) AND
   `O(1)` PureDP Bridge Planning over 64-candidate real-sentence pools (true hidden bridge +
   all same-doc distractors + top-FAISS cross-doc hard distractors): compares `B0_Midpoint_Cos`,
   `Z1_DetMSE`, `Z3_NaiveEBM`, `Z4a_HardNoCD`, and `Z5_Balanced` with exact McNemar p-values.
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
    LatentDocBatcher,
    eval_external_zero_shot,
    eval_val_world_dynamics,
    mcnemar_exact_p,
    paired_bootstrap_ci,
    strip_raw_hits,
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


@torch.no_grad()
def eval_calibrated_continuous_planning(
    model: CalciteEWM,
    val_pack: dict[str, Any],
    *,
    device: str,
    eps_scales: tuple[float, ...] = (0.40, 0.70, 1.00),
    branch_budgets: tuple[int, ...] = (1, 4, 16, 32),
    n_tasks: int = 250,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Compare continuous `H=2` Flow+Energy planning across noise temperatures `eps_scale`
    to verify whether calibrated exploration combines high GT cosine (>0.80) with positive
    `K=1 -> K=32` Test-Time Compute scaling.
    """
    model.eval()
    assert model.flow_head is not None and model.energy_head is not None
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

    inv_s = 1.0 / float(np.sqrt(float(D)))
    out: dict[str, Any] = {"n_tasks": int(len(chosen)), "temperatures": {}}

    for sc in eps_scales:
        t_res: dict[str, Any] = {}
        cos_by_k: dict[int, np.ndarray] = {}
        for K in branch_budgets:
            cos_l, r1_doc, mrr_doc, r5_f, r20_f, es = [], [], [], [], [], []
            t0 = time.perf_counter()
            for idx_i, (d_id, t_cut) in enumerate(zip(chosen, cuts)):
                s0, s1 = int(offs[d_id]), int(offs[d_id + 1])
                doc_np = embs_norm[s0:s1]
                doc_t = torch.from_numpy(doc_np).to(device)
                z_ctx = doc_t[: t_cut + 1].unsqueeze(0)
                z_goal = doc_t[t_cut + 2 : t_cut + 3]
                gt_vec = doc_np[t_cut + 1]
                gt_gid = s0 + t_cut + 1

                h0, st0 = model.trunk.prefill(z_ctx)
                st_b = st0.repeat_interleave(K)
                h_b = h0.repeat_interleave(K, dim=0)
                gen = torch.Generator(device=device)
                gen.manual_seed(seed + idx_i * 13 + int(round(sc * 100)))
                eps_k = torch.randn((K, D), device=device, dtype=torch.float32, generator=gen) * (inv_s * float(sc))
                z_c = model.flow_head.sample(h_b, st_b.last_z, eps=eps_k, n_steps=model.cfg.flow_steps)
                e1 = model.energy_head(h_b, st_b.last_z, z_c)
                h1, _ = model.trunk.step(z_c, st_b)
                e2 = model.energy_head(h1, z_c, z_goal.expand(K, D))
                e_tot = e1 + e2
                best_k = int(e_tot.argmin().item())
                p_vec = z_c[best_k].float().cpu().numpy()
                p_vec = p_vec / max(1e-8, float(np.linalg.norm(p_vec)))

                cos_l.append(float(np.dot(p_vec, gt_vec)))
                es.append(float(e_tot[best_k].item()))
                sims_d = doc_np @ p_vec
                rk = int((sims_d > sims_d[t_cut + 1]).sum()) + 1
                r1_doc.append(int(rk == 1))
                mrr_doc.append(1.0 / float(rk))
                _, top20 = index.search(p_vec.reshape(1, -1), 20)
                row = top20[0].tolist()
                r5_f.append(int(gt_gid in row[:5]))
                r20_f.append(int(gt_gid in row[:20]))
            _sync(device)
            dt = time.perf_counter() - t0
            arr = np.array(cos_l, dtype=np.float64)
            cos_by_k[K] = arr
            t_res[f"K{K}"] = {
                "gt_cos_mean": round(float(arr.mean()), 4),
                "samedoc_r1_pct": round(100.0 * sum(r1_doc) / max(1, len(r1_doc)), 2),
                "samedoc_mrr": round(float(np.mean(mrr_doc)), 4),
                "faiss_r5_pct": round(100.0 * sum(r5_f) / max(1, len(r5_f)), 2),
                "faiss_r20_pct": round(100.0 * sum(r20_f) / max(1, len(r20_f)), 2),
                "mean_energy": round(float(np.mean(es)), 3),
                "ms_per_plan": round(1000.0 * dt / max(1, len(chosen)), 2),
            }
        t_res["paired_ci_K32_vs_K1"] = paired_bootstrap_ci(cos_by_k[1], cos_by_k[32])
        out["temperatures"][f"eps_{sc:.2f}"] = t_res
    return out


@torch.no_grad()
def eval_real_pool_bridge_planning(
    models: dict[str, CalciteEWM | None],
    val_pack: dict[str, Any],
    val_texts: list[list[str]],
    *,
    device: str,
    n_tasks: int = 400,
    pool_size: int = 64,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    64-Way Real-Sentence Bridge Planning (`H=2`, `z_{0..t} + z_{t+2} -> find hidden z_{t+1}`):
    Each 64-candidate pool contains:
      - Candidate 0: TRUE hidden bridge `z_{t+1}`
      - ALL other sentences of the SAME document (including `z_t`, `z_{t-1}`, `z_{t+2}`, etc.!)
      - Remaining slots up to 64: hardest cross-document sentences from the 43K `ValMD` FAISS bank!
    Each EBM clones `O(1)` `PureDP` state across all 64 candidates in one GPU batch, advances
    `PureDP.step(c, st)`, and scores total directed trajectory energy `E(h_t, z_t, c) + E(h_{t+1}(c), c, z_goal)`.
    """
    embs_all = val_pack["embeddings"].float().numpy()
    offs = val_pack["offsets"].numpy()
    n_docs = int(val_pack["n_docs"])
    D = int(embs_all.shape[1])

    embs_norm = np.ascontiguousarray(embs_all.astype(np.float32))
    faiss.normalize_L2(embs_norm)
    index = faiss.IndexFlatIP(D)
    index.add(embs_norm)

    flat_texts: list[str] = []
    for d in val_texts:
        flat_texts.extend(d)

    rng = np.random.default_rng(seed + 888)
    eligible = [i for i in range(n_docs) if int(offs[i + 1] - offs[i]) >= 10]
    chosen = rng.choice(eligible, size=min(n_tasks, len(eligible)), replace=False)
    cuts = [int(rng.integers(3, int(offs[d + 1] - offs[d]) - 3)) for d in chosen]

    # Pre-construct deterministic 64-candidate pools so EVERY model sees the exact same pools
    tasks_data: list[tuple[int, int, np.ndarray, list[int]]] = []
    for d_id, t_cut in zip(chosen, cuts):
        s0, s1 = int(offs[d_id]), int(offs[d_id + 1])
        gt_gid = s0 + t_cut + 1
        same_other_gids = [g for g in range(s0, s1) if g != gt_gid]
        # Mine hardest cross-doc sentences close to midpoint `(z_t + z_goal) / 2`
        mid_q = embs_norm[s0 + t_cut] + embs_norm[s0 + t_cut + 2]
        mid_q = (mid_q / max(1e-8, float(np.linalg.norm(mid_q)))).reshape(1, -1).astype(np.float32)
        sims, ids = index.search(mid_q, pool_size + 40)
        cross_gids: list[int] = []
        for sim_v, gid in zip(sims[0], ids[0]):
            gi = int(gid)
            if s0 <= gi < s1 or sim_v > 0.96:
                continue
            cross_gids.append(gi)
            if len(same_other_gids) + len(cross_gids) + 1 >= pool_size:
                break
        cand_gids = [gt_gid] + same_other_gids + cross_gids
        cand_gids = cand_gids[:pool_size]
        tasks_data.append((int(d_id), int(t_cut), embs_norm[cand_gids], cand_gids))

    res: dict[str, Any] = {"n_tasks": len(tasks_data), "pool_size": pool_size, "chance_pct": round(100.0 / pool_size, 2), "models": {}, "qualitative_examples": []}
    raw_hits: dict[str, list[int]] = {}
    pred_gid_by_model: dict[str, list[int]] = {}

    for name, m in models.items():
        if m is not None:
            m.eval()
        r1_hits, r5_hits, mrrs = [], [], []
        # Also evaluate `no_copy_pool`: exclude exact `z_t` and `z_goal` so B0_Midpoint isn't trivially tricked by copying endpoints
        r1_nocopy = []
        pred_gids: list[int] = []
        t0 = time.perf_counter()

        for d_id, t_cut, pool_np, cand_gids in tasks_data:
            s0, s1 = int(offs[d_id]), int(offs[d_id + 1])
            doc_t = torch.from_numpy(embs_norm[s0:s1]).to(device)
            z_ctx = doc_t[: t_cut + 1].unsqueeze(0)
            z_t = doc_t[t_cut]
            z_goal = doc_t[t_cut + 2]
            cands_t = torch.from_numpy(pool_np).to(device)  # (P, D)
            P = int(cands_t.size(0))

            if m is None:
                # B0_Midpoint_Cos: symmetric sum `cos(z_t, c) + cos(c, z_goal)`
                scores = (cands_t @ z_t) + (cands_t @ z_goal)
            elif m.energy_head is None:
                # System-1 forward only (`Z1_DetMSE` / `Z2_Flow`, blind to goal)
                with _amp_ctx(device):
                    scores = m.score_next_candidates(z_ctx, cands_t, flow_probes=4)
            else:
                # O(1) PureDP parallel 64-branch trajectory energy scoring!
                with _amp_ctx(device):
                    h0, st0 = m.trunk.prefill(z_ctx)
                    st_p = st0.repeat_interleave(P)
                    h_p = h0.repeat_interleave(P, dim=0)
                    e1 = m.energy_head(h_p, st_p.last_z, cands_t)
                    h1, _ = m.trunk.step(cands_t, st_p)
                    e2 = m.energy_head(h1, cands_t, z_goal.unsqueeze(0).expand(P, D))
                    scores = -(e1 + e2)

            rk = int((scores > scores[0]).sum().item()) + 1
            r1_hits.append(int(rk == 1))
            r5_hits.append(int(rk <= 5))
            mrrs.append(1.0 / float(rk))
            pred_gids.append(cand_gids[int(scores.argmax().item())])

            # Fair `no_copy` check: mask out `z_t` (`s0 + t_cut`) and `z_goal` (`s0 + t_cut + 2`)
            end_mask = torch.tensor(
                [g in (s0 + t_cut, s0 + t_cut + 2) for g in cand_gids],
                device=device,
                dtype=torch.bool,
            )
            sc_nc = scores.masked_fill(end_mask, -1e9)
            r1_nocopy.append(int(int((sc_nc > sc_nc[0]).sum().item()) == 0))

        _sync(device)
        dt = time.perf_counter() - t0
        raw_hits[name] = r1_hits
        pred_gid_by_model[name] = pred_gids
        n = len(r1_hits)
        res["models"][name] = {
            "r1_pct": round(100.0 * sum(r1_hits) / n, 2),
            "r1_ci95": [round(x, 2) for x in wilson_95_ci(sum(r1_hits), n)],
            "r1_no_endpoint_copy_pct": round(100.0 * sum(r1_nocopy) / n, 2),
            "r5_pct": round(100.0 * sum(r5_hits) / n, 2),
            "mrr": round(float(np.mean(mrrs)), 4),
            "ms_per_query_64way": round(1000.0 * dt / n, 2),
        }
        print(
            f"  [Bridge-64 | {name:24s}] R@1={res['models'][name]['r1_pct']:5.2f}% "
            f"(noCopy={res['models'][name]['r1_no_endpoint_copy_pct']:5.2f}%) | "
            f"R@5={res['models'][name]['r5_pct']:5.2f}% | MRR={res['models'][name]['mrr']:.4f} "
            f"({res['models'][name]['ms_per_query_64way']:.1f} ms/q)",
            flush=True,
        )

    # Paired McNemar significance vs B0, Z1, Z3
    best_name = "Z5_Balanced_NoCD" if "Z5_Balanced_NoCD" in raw_hits else next(iter(raw_hits))
    res["paired_mcnemar"] = {
        f"{best_name}_vs_{ref}": mcnemar_exact_p(raw_hits[ref], raw_hits[best_name])
        for ref in raw_hits
        if ref != best_name
    }

    # Save 5 readable examples where `Z5` succeeds and `B0`/`Z1` fail (plus first 2 general examples)
    picked = 0
    for idx_i, (d_id, t_cut, _, cand_gids) in enumerate(tasks_data):
        if picked >= 5:
            break
        gt_gid = cand_gids[0]
        if best_name in pred_gid_by_model and pred_gid_by_model[best_name][idx_i] == gt_gid:
            s0 = int(offs[d_id])
            ex = {
                "doc_id": d_id,
                "context_last": flat_texts[s0 + t_cut],
                "goal_sentence": flat_texts[s0 + t_cut + 2],
                "true_bridge": flat_texts[gt_gid],
                "predictions": {
                    m_name: {
                        "text": flat_texts[pred_gid_by_model[m_name][idx_i]],
                        "correct": bool(pred_gid_by_model[m_name][idx_i] == gt_gid),
                    }
                    for m_name in pred_gid_by_model
                },
            }
            res["qualitative_examples"].append(ex)
            picked += 1

    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Z Stage Z-1b Anti-Overfit Curve & Bridge Planning.")
    ap.add_argument("--data-dir", type=str, default=str(ROOT_DIR / "data_cache" / "phase_z_latents"))
    ap.add_argument("--ckpt-dir", type=str, default=str(ROOT_DIR / "benchmarks" / "phase_z_ewm"))
    ap.add_argument("--out-json", type=str, default=str(ROOT_DIR / "benchmarks" / "phase_z_ewm" / "phase_z_stage1b_calibration.json"))
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.ckpt_dir)
    out_path = Path(args.out_json)

    train_pack = torch.load(data_dir / "train_docs.pt", map_location="cpu", weights_only=False)
    val_pack = torch.load(data_dir / "val_docs.pt", map_location="cpu", weights_only=False)
    val_texts = json.loads((data_dir / "val_texts.json").read_text(encoding="utf-8"))
    ext_pack = torch.load(data_dir / "external_zs.pt", map_location="cpu", weights_only=False)
    d_latent = int(train_pack["embeddings"].size(1))

    # Train `Z5_Balanced_NoCD` (n_negatives=28 -> 6 hard cross + 4 temporal + 2 mid + 16 random cross, wd=0.05)
    # and evaluate checkpoints at steps 300 (~1.6 ep), 600 (~3.2 ep), 1200 (~6.4 ep)
    _cuda_cleanup()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg_z5 = CalciteEWMConfig(
        d_latent=d_latent,
        d_model=384,
        n_layers=6,
        mem_heads=6,
        mem_dim=32,
        n_h=4,
        d_ff=1024,
        flow_hidden=512,
        energy_hidden=512,
        mode="hard_ebm_no_cd",
        n_negatives=28,
        use_fast_kernels=(args.device == "cuda"),
    )
    model_z5 = CalciteEWM(cfg_z5).to(args.device)
    z5_n_params = int(sum(p.numel() for p in model_z5.parameters()))
    opt = MuonAdamWHybrid(
        model_z5,
        base_lr=8e-4,
        muon_lr_mult=4.0,
        weight_decay=0.05,
        ns_schedule="polar4",
        device=args.device,
    )
    total_steps = 1200
    wsd = WSDLRSchedule(base_lr=8e-4, min_lr=4e-5, total_steps=total_steps, warmup_steps=60, decay_steps=240, decay_mode="cosine")
    batcher = LatentDocBatcher(train_pack, batch_size=64, seed=args.seed)

    checkpoints_steps = (300, 600, 1200)
    curve: dict[str, Any] = {}
    best_state: dict[str, torch.Tensor] | None = None
    best_score = -1.0
    best_step = 600
    nan_count = 0

    print(f"[Stage Z-1b] Training Z5_Balanced_NoCD (params={z5_n_params:,}) with early-stop curve at 300 / 600 / 1200 steps...", flush=True)
    t_start = time.perf_counter()
    for step in range(1, total_steps + 1):
        model_z5.train()
        wsd.apply(opt, step)
        z_seq, doc_lens, _ = batcher.next_batch(args.device)
        opt.zero_grad(set_to_none=True)
        with _amp_ctx(args.device):
            loss, m_tr = model_z5.compute_training_loss(z_seq, doc_lens)
        if not bool(torch.isfinite(loss)):
            nan_count += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_z5.parameters(), 1.0)
        opt.step()

        if step in checkpoints_steps:
            _sync(args.device)
            dt_s = time.perf_counter() - t_start
            vd = eval_val_world_dynamics(model_z5, val_pack, device=args.device, n_probes=1000, seed=args.seed)
            ex = eval_external_zero_shot(model_z5, ext_pack, device=args.device)
            comb = vd["hard_next8_top1_pct"] + vd["cross_doc512_r1_pct"] + vd["causal_swap_acc_pct"]
            print(
                f"  [Z5 step={step:4d} ({step*64/12000:.1f} ep, {dt_s:.0f}s)] "
                f"train_top1={100*m_tr.get('ebm_top1',0):.1f}% | "
                f"Val: Hard8={vd['hard_next8_top1_pct']:.1f}% Swap={vd['causal_swap_acc_pct']:.1f}% Cross512={vd['cross_doc512_r1_pct']:.1f}% eRank={vd['trunk_erank']:.3f} | "
                + " ".join(f"{k}={v['acc_pct']:.1f}%" for k, v in ex.items()),
                flush=True,
            )
            curve[f"step_{step}"] = {
                "epochs": round(step * 64.0 / float(train_pack["n_docs"]), 2),
                "train_sec": round(dt_s, 1),
                "train_metrics": {k: round(v, 4) for k, v in m_tr.items()},
                "val_dynamics": strip_raw_hits(vd),
                "external_zero_shot": strip_raw_hits(ex),
            }
            if comb > best_score:
                best_score = comb
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model_z5.state_dict().items()}

    assert best_state is not None
    model_z5.load_state_dict(best_state, strict=True)
    z5_ckpt_p = ckpt_dir / "stage1b_Z5_Balanced_NoCD.pt"
    torch.save({"arm": "Z5_Balanced_NoCD", "best_step": best_step, "cfg": cfg_z5.__dict__, "state_dict": best_state}, z5_ckpt_p)
    print(f"[Stage Z-1b] Best Z5 checkpoint selected at step={best_step} -> {z5_ckpt_p}", flush=True)

    # 2. Calibrated Continuous Flow Planning Temperature Sweep on best Z5
    print("\n[Stage Z-1b] Running Calibrated Flow Temperature Sweep (eps_scale = 0.40, 0.70, 1.00)...", flush=True)
    temp_sweep = eval_calibrated_continuous_planning(model_z5, val_pack, device=args.device, n_tasks=250, seed=args.seed)
    for tk, tv in temp_sweep["temperatures"].items():
        print(
            f"  {tk}: K1 cos={tv['K1']['gt_cos_mean']:.4f} R20={tv['K1']['faiss_r20_pct']:.1f}% -> "
            f"K32 cos={tv['K32']['gt_cos_mean']:.4f} R20={tv['K32']['faiss_r20_pct']:.1f}% sameR1={tv['K32']['samedoc_r1_pct']:.1f}% "
            f"CI={tv['paired_ci_K32_vs_K1']}",
            flush=True,
        )

    # 3. 64-Way Real-Sentence Bridge Planning (`O(1)` PureDP branching) across B0, Z1, Z3, Z4a, Z5!
    print("\n[Stage Z-1b] Running 64-Way Real-Sentence Bridge Planning (O(1) PureDP branching)...", flush=True)

    def _load(fn: str) -> CalciteEWM:
        b = torch.load(ckpt_dir / fn, map_location="cpu", weights_only=False)
        c = CalciteEWMConfig(**b["cfg"])
        c.use_fast_kernels = (args.device == "cuda")
        m = CalciteEWM(c).to(args.device)
        m.load_state_dict(b["state_dict"], strict=True)
        return m.eval()

    pool_models: dict[str, CalciteEWM | None] = {
        "B0_Midpoint_Cosine": None,
        "Z1_System1_DetMSE": _load("stage1_Z1_System1_DetMSE.pt"),
        "Z3_NaiveEBM_EasyNeg": _load("stage1_Z3_NaiveEBM_EasyNeg.pt"),
        "Z4a_HardEBM_NoCD": _load("stage1_Z4a_HardEBM_NoCD.pt"),
        "Z5_Balanced_NoCD": model_z5.eval(),
    }
    bridge_res = eval_real_pool_bridge_planning(pool_models, val_pack, val_texts, device=args.device, n_tasks=400, pool_size=64, seed=args.seed)

    out_doc = {
        "phase": "Phase Z Stage Z-1b (Anti-Overfit Curve, Calibrated Flow Planning & 64-Way Bridge Planning)",
        "z5_n_params": z5_n_params,
        "z5_nan_count": nan_count,
        "best_z5_step": best_step,
        "early_stop_curve": curve,
        "calibrated_continuous_planning_h2": temp_sweep,
        "real_pool_bridge_planning_64way": bridge_res,
    }
    save_json_atomic(out_path, out_doc)
    print(f"\n[Stage Z-1b] COMPLETE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
