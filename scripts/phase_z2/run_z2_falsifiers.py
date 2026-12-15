"""
Phase Z2 Adversarial Falsifier Battery (`scripts/phase_z2/run_z2_falsifiers.py`).

Directly tests every critical/high epistemic & engineering challenge raised in audit:
1. `Z2-F1` (Stratified `Cross512` Re-Audit of Stage Z2-1):
   - Replaces the `en_edu`-only distractor pool (`0..511`) with a 4-domain stratified pool
     (`rng.sample(range(n_docs), 512)`) and tie-fair ranking across all 4 Stage Z2-1 checkpoints
     (`V2_A0..A3`), plus per-domain breakdown and `10,000`-iter `paired_perm_test`.
2. `Z2-F2` (Exact Apples-to-Apples Phase Z F3 `Clean GSM8K` Protocol + Low-LR Early-Stop `Z2_A4`):
   - Uses `gsm8k_latents.pt["test_vault"]` FAISS nearest-neighbor hard cross-problem substitution
     (`sim < 0.96`), exact Phase Z F3 random `k_sw / k_cr / k_del` (`rng(2026+505)`), and explicit
     `corrupt_ok` filter so Phase Z2 is 100% comparable to Phase Z F3 (`EmbeddingGemma-2`).
   - Evaluates `B0_Char3gram_Prev/PrefixMean`, `Z2_A4_Warm_LowLR_ES` (`lr=1.5e-4`, early-stopped on
     `blind_dev` across `{100, 200, 300}` steps on current `h_t`-free `ewm_v2_core.py`), and
     `Z2_A5_Scratch_Current` (`600` steps on current `h_t`-free `ewm_v2_core.py`) WITH
     `own_encoder_controls` (`prev` & `prefix_mean`) + `10,000`-iter `paired_perm_test`.
3. `Z2-F3` (Strict Zero-Overlap State World + `Within-Mask OpNMI` + Fixed `H=3` `K=1` Blind Control):
   - Audits overlap in original Stage Z2-3 (`train` vs `test_ood`).
   - Trains `SW_Strict_M0_DetMSE`, `SW_Strict_M1_NoAnchor`, and `SW_Strict_M3_Full` strictly on
     `|s_t| <= 20` for ALL `t = 0..7` (`0.0%` numbers `> 20`, `0` state/edge overlap with
     `test_ood_strict` where `21 <= max(|s_t|) <= 48` on ALL `t = 0..7`).
   - Evaluates `Within-Mask OpNMI` inside `{A+=B, A-=B, A+=3}`, `{B+=C, B-=C, B+=5}`,
     `{C+=A, C-=A, C-=4}` using train-only logit centering (zero test-batch transduction) vs the
     0-arithmetic byte-diff mask baseline (`0.5582` at 32 codes / `0.8013` at 6 masks), plus
     tie-fair `Hard Bridge-64`, fixed `H=3` blind `K=1`, and `10,000`-iter `paired_perm_test`.
"""

from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import faiss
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
    StateTuple,
    auroc_from_scores,
    build_or_load_gsm8k_byte_corpus,
    build_or_load_multidomain_byte_corpus,
    compute_nmi,
    format_state,
    generate_state_world_dataset,
    generate_strict_disjoint_state_world,
    is_valid_2step_bridge,
    is_valid_3step_bridge,
    paired_perm_test,
    score_char3gram_trajectory,
    wilson_ci95,
)
from scripts.phase_z2.ewm_v2_core import (
    CalciteEWMv2,
    CalciteEWMv2Config,
    encode_strings_to_byte_tensor,
    plan_latent_action_beam,
    score_trajectory_v2,
)
from scripts.phase_z2.run_z2_stage1_multidomain import OUT_DIR, atomic_save_json, encode_val_corpus
from scripts.phase_z2.run_z2_stage2_gsm8k import _sample_gsm8k_batch, _tie_win
from scripts.phase_z2.run_z2_stage3_state_world import (
    _make_1digit_corrupt_state,
    _make_hard_bridge64_pool,
    eval_char3gram_state_world,
    train_state_world_arm,
)


def _tie_fair_rank_min(scores: torch.Tensor, target_idx: int = 0) -> float:
    """Tie-fair 1-based rank where lower score is better (ties split 0.5)."""
    s0 = scores[target_idx]
    less = float((scores < s0 - 1e-9).sum().item())
    eq = float((scores - s0).abs().le(1e-9).sum().item()) - 1.0
    return 1.0 + less + 0.5 * max(0.0, eq)


def _tie_fair_rank_max(scores: torch.Tensor, target_idx: int = 0) -> float:
    """Tie-fair 1-based rank where higher score is better (ties split 0.5)."""
    return _tie_fair_rank_min(-scores, target_idx=target_idx)


def _load_compatible_state_dict(model: CalciteEWMv2, state_dict: dict[str, torch.Tensor]) -> list[str]:
    """Load all shape-matching parameters (skips pre-fix `idm_net` input layer if shape differs)."""
    cur = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in state_dict.items():
        if k in cur and cur[k].shape == v.shape:
            filtered[k] = v
        else:
            skipped.append(k)
    model.load_state_dict(filtered, strict=False)
    return skipped


# ---------------------------------------------------------------------------
# Z2-F1: Stratified 4-Domain Cross512 Re-Audit of Stage Z2-1
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_z2_f1_stratified_cross512(device: torch.device, seed: int = 2026) -> dict[str, Any]:
    print("\n=== Z2-F1: Stratified 4-Domain Cross512 Re-Audit (Stage Z2-1 Checkpoints) ===", flush=True)
    bundle = build_or_load_multidomain_byte_corpus()
    val_pack = bundle["val"]
    offsets: torch.Tensor = val_pack["offsets"]
    n_docs = int(val_pack["n_docs"])
    doc_slices = [(int(offsets[i].item()), int(offsets[i + 1].item())) for i in range(n_docs)]

    # Domain ranges in `collect_val_docs` (900 en_edu, 500 en_cosmo, 400 math_edu, 200 ru_web)
    def _doc_dom(di: int) -> str:
        if di < 900:
            return "en_edu"
        if di < 1400:
            return "en_cosmo"
        if di < 1800:
            return "math_edu"
        return "ru_web"

    # Build deterministic stratified probes & stratified 512-doc pool spanning ALL 4 domains
    rng = random.Random(seed + 151)
    pool_doc_ids = rng.sample(range(n_docs), min(n_docs, 512))
    pool_dom_counts = {}
    for dj in pool_doc_ids:
        dm = _doc_dom(dj)
        pool_dom_counts[dm] = pool_dom_counts.get(dm, 0) + 1

    probes: list[tuple[int, int, list[int], str]] = []
    for _ in range(500):
        di = rng.randrange(n_docs)
        st, en = doc_slices[di]
        L = en - st
        if L < 5:
            continue
        t = rng.randint(1, L - 2)
        cands = [st + t + 1]
        for dj in pool_doc_ids:
            if dj == di:
                continue
            sj, ej = doc_slices[dj]
            cands.append(sj + rng.randrange(ej - sj))
            if len(cands) >= 512:
                break
        probes.append((di, t, cands, _doc_dom(di)))

    arm_names = [
        "V2_A0_DetMSE_Anchor",
        "V2_A1_PureJoint_NoAnchor",
        "V2_A2_Joint_SingleEBM",
        "V2_A3_CalciteEWM_v2_Full",
    ]
    out: dict[str, Any] = {
        "n_probes": len(probes),
        "stratified_pool_domain_counts": pool_dom_counts,
        "arms": {},
        "paired_perm_tests": {},
    }
    raw_tot_r1: dict[str, list[float]] = {}
    raw_com_r1: dict[str, list[float]] = {}

    for arm in arm_names:
        ck = torch.load(OUT_DIR / f"stage1_{arm}.pt", map_location="cpu", weights_only=False)
        cfg = CalciteEWMv2Config(**ck["cfg"])
        model = CalciteEWMv2(cfg).to(device)
        skipped = _load_compatible_state_dict(model, ck["state_dict"])
        model.set_fast_kernels(device.type == "cuda")
        model.eval()

        z_all = encode_val_corpus(model, val_pack, device).to(device)
        tot_r1, tot_r5, com_r1, com_r5, enc_r1 = [], [], [], [], []
        by_dom: dict[str, list[float]] = {"en_edu": [], "en_cosmo": [], "math_edu": [], "ru_web": []}

        for di, t, cand_ids, dom in probes:
            st, _ = doc_slices[di]
            z_pref = z_all[st : st + t + 1].unsqueeze(0)
            h_pref, _ = model.trunk(z_pref)
            h_t = h_pref[0, -1]
            z_t = z_all[st + t]
            z_c = z_all.index_select(0, torch.tensor(cand_ids, device=device, dtype=torch.long))
            K_c = int(z_c.size(0))
            e_tot, e_com, _ = model.score_energy(
                h_t.unsqueeze(0).expand(K_c, -1),
                z_t.unsqueeze(0).expand(K_c, -1),
                z_c,
            )
            rt = _tie_fair_rank_min(e_tot, 0)
            rc = _tie_fair_rank_min(e_com, 0)
            re = _tie_fair_rank_max(torch.matmul(z_c, z_t), 0)
            tot_r1.append(1.0 if rt <= 1.0 else 0.0)
            tot_r5.append(1.0 if rt <= 5.0 else 0.0)
            com_r1.append(1.0 if rc <= 1.0 else 0.0)
            com_r5.append(1.0 if rc <= 5.0 else 0.0)
            enc_r1.append(1.0 if re <= 1.0 else 0.0)
            by_dom[dom].append(1.0 if rc <= 1.0 else 0.0)

        raw_tot_r1[arm] = tot_r1
        raw_com_r1[arm] = com_r1
        out["arms"][arm] = {
            "skipped_idm_keys_at_eval": len(skipped),
            "e_total_r1_pct": round(100.0 * float(np.mean(tot_r1)), 2),
            "e_total_r5_pct": round(100.0 * float(np.mean(tot_r5)), 2),
            "e_compat_r1_pct": round(100.0 * float(np.mean(com_r1)), 2),
            "e_compat_r5_pct": round(100.0 * float(np.mean(com_r5)), 2),
            "own_encoder_r1_pct": round(100.0 * float(np.mean(enc_r1)), 2),
            "e_compat_r1_by_domain": {d: round(100.0 * float(np.mean(v)), 2) for d, v in by_dom.items() if v},
        }
        print(
            f"  [Z2-F1 {arm:24s}] E_tot R@1/R@5={out['arms'][arm]['e_total_r1_pct']:.1f}/{out['arms'][arm]['e_total_r5_pct']:.1f}% | "
            f"E_com R@1/R@5={out['arms'][arm]['e_compat_r1_pct']:.1f}/{out['arms'][arm]['e_compat_r5_pct']:.1f}% | "
            f"doms={out['arms'][arm]['e_compat_r1_by_domain']}",
            flush=True,
        )
        del model, z_all
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for b_arm in ("V2_A1_PureJoint_NoAnchor", "V2_A3_CalciteEWM_v2_Full"):
        out["paired_perm_tests"][f"{b_arm}_vs_V2_A2_SingleEBM_e_total_r1"] = paired_perm_test(
            raw_tot_r1["V2_A2_Joint_SingleEBM"], raw_tot_r1[b_arm]
        )
        out["paired_perm_tests"][f"{b_arm}_vs_V2_A2_SingleEBM_e_compat_r1"] = paired_perm_test(
            raw_com_r1["V2_A2_Joint_SingleEBM"], raw_com_r1[b_arm]
        )
        out["paired_perm_tests"][f"{b_arm}_vs_V2_A0_DetMSE_e_compat_r1"] = paired_perm_test(
            raw_com_r1["V2_A0_DetMSE_Anchor"], raw_com_r1[b_arm]
        )
    return out


# ---------------------------------------------------------------------------
# Z2-F2: Exact Phase Z F3 Clean GSM8K Protocol (FAISS Hard-Sub + Perm Test)
# ---------------------------------------------------------------------------


def _replay_phase_z_corruptions(gm_bytes: dict[str, Any], seed: int = 2026) -> dict[str, list[tuple[int, str, bool]]]:
    """Replay the EXACT `prepare_latent_corpus.py:690` `rng(seed+99)` loop across all 3 splits."""
    rng = random.Random(seed + 99)
    out: dict[str, list[tuple[int, str, bool]]] = {}
    for split_name in ("train_fit", "blind_dev", "test_vault"):
        res: list[tuple[int, str, bool]] = []
        for it in gm_bytes[split_name]["items"]:
            steps = it["steps"]
            n_st = len(steps)
            c_idx = rng.randrange(n_st)
            c_txt, ok = corrupt_gsm8k_step_numeric(steps[c_idx], rng)
            if not ok:
                for alt in range(n_st):
                    c_txt, ok = corrupt_gsm8k_step_numeric(steps[alt], rng)
                    if ok:
                        c_idx = alt
                        break
            res.append((c_idx, c_txt, bool(ok)))
        out[split_name] = res
    return out


def _build_exact_phase_z_f3_spec(
    split_pack: dict[str, Any],
    latents_split: dict[str, Any],
    replayed_corrupts: list[tuple[int, str, bool]],
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """
    Reproduce the EXACT BIT-IDENTICAL Phase Z F3 `Clean GSM8K` evaluation items:
    - Same `rng = np.random.default_rng(seed + 505)` random `k_sw`, `k_cr`, `k_del`,
    - Same `EmbeddingGemma-2` FAISS nearest-neighbor hard cross-problem substitution (`sim < 0.96`),
    - Exact bit-identical Phase Z F3 `corrupt_pos` / `corrupt_text` / `corrupt_valid` (asserted!).
    """
    items = split_pack["items"]
    n_probs = len(items)
    embs_cpu = latents_split["embeddings"].float().numpy()
    offs = latents_split["offsets"].numpy()
    q_lens = latents_split["q_lens"].numpy()
    n_steps_arr = latents_split["n_steps"].numpy()
    lat_c_pos = latents_split["corrupt_pos"].numpy()
    lat_c_val = latents_split["corrupt_valid"].numpy()
    assert len(q_lens) == n_probs, f"Split size mismatch: {len(q_lens)} vs {n_probs}"

    step_vecs: list[np.ndarray] = []
    step_meta: list[tuple[int, int]] = []  # (pid, step_idx)
    for pid in range(n_probs):
        ql = int(q_lens[pid])
        ns = int(n_steps_arr[pid])
        assert ql == int(items[pid]["q_len"]) and ns == int(items[pid]["s_len"]), f"Row mismatch at pid={pid}"
        rc_idx, _, rc_ok = replayed_corrupts[pid]
        assert int(lat_c_pos[pid]) == ql + rc_idx and bool(lat_c_val[pid]) == rc_ok, f"Corrupt replay mismatch at pid={pid}"
        s0 = int(offs[pid])
        for j in range(ns):
            step_vecs.append(embs_cpu[s0 + ql + j])
            step_meta.append((pid, j))

    step_mat = np.ascontiguousarray(np.stack(step_vecs, axis=0).astype(np.float32))
    faiss.normalize_L2(step_mat)
    idx_steps = faiss.IndexFlatIP(step_mat.shape[1])
    idx_steps.add(step_mat)

    rng = np.random.default_rng(seed + 505)
    specs: list[dict[str, Any]] = []
    for pid in range(n_probs):
        ql = int(q_lens[pid])
        ns = int(n_steps_arr[pid])
        s0 = int(offs[pid])
        k_sw = int(rng.integers(0, ns - 1)) if ns >= 2 else -1
        k_cr = int(rng.integers(0, ns))
        q_vec = np.ascontiguousarray(embs_cpu[s0 + ql + k_cr : s0 + ql + k_cr + 1].astype(np.float32).copy())
        faiss.normalize_L2(q_vec)
        sims, ids = idx_steps.search(q_vec, 16)
        other_pid, other_s = -1, -1
        for sim_v, sid in zip(sims[0], ids[0]):
            op, os_i = step_meta[int(sid)]
            if op != pid and float(sim_v) < 0.96:
                other_pid, other_s = op, os_i
                break
        k_del = int(rng.integers(0, ns - 1)) if ns >= 3 else -1
        rc_idx, rc_txt, rc_ok = replayed_corrupts[pid]
        specs.append(
            {
                "pid": pid,
                "k_sw": k_sw,
                "k_cr": k_cr,
                "other_pid": other_pid,
                "other_s": other_s,
                "k_del": k_del,
                "c_step_pos": rc_idx,
                "c_text": rc_txt,
                "c_ok": rc_ok,
            }
        )
    return specs


def _eval_char3gram_f3_exact(
    split_pack: dict[str, Any],
    specs: list[dict[str, Any]],
    mode: str = "prev",
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    items = split_pack["items"]
    sw_s, sw_m, sw_gm, sw_bm, sw_gx, sw_bx = [], [], [], [], [], []
    cr_s, cr_m, cr_loc, cr_gm, cr_bm, cr_gx, cr_bx = [], [], [], [], [], [], []
    nm_s, nm_m, nm_loc, nm_gm, nm_bm, nm_gx, nm_bx = [], [], [], [], [], [], []
    ms_s, ms_m = [], []

    for sp in specs:
        it = items[sp["pid"]]
        q_sents, steps = it["q_sents"], it["steps"]
        ql, ns = len(q_sents), len(steps)
        st_t = score_char3gram_trajectory(q_sents + steps, mode=mode)[ql - 1 :]
        sum_t, mean_t, max_t = float(sum(st_t)), float(np.mean(st_t)), float(max(st_t))

        if sp["k_sw"] >= 0:
            k = sp["k_sw"]
            bs = list(steps)
            bs[k], bs[k + 1] = bs[k + 1], bs[k]
            st_b = score_char3gram_trajectory(q_sents + bs, mode=mode)[ql - 1 :]
            sw_s.append(_tie_win(sum_t, float(sum(st_b))))
            sw_m.append(_tie_win(max_t, float(max(st_b))))
            sw_gm.append(mean_t)
            sw_bm.append(float(np.mean(st_b)))
            sw_gx.append(max_t)
            sw_bx.append(float(max(st_b)))

        if sp["other_pid"] >= 0:
            k = sp["k_cr"]
            bs = list(steps)
            bs[k] = items[sp["other_pid"]]["steps"][sp["other_s"]]
            st_b = score_char3gram_trajectory(q_sents + bs, mode=mode)[ql - 1 :]
            cr_s.append(_tie_win(sum_t, float(sum(st_b))))
            cr_m.append(_tie_win(max_t, float(max(st_b))))
            if ns >= 2:
                cr_loc.append(1.0 if int(np.argmax(st_b)) == k else 0.0)
            cr_gm.append(mean_t)
            cr_bm.append(float(np.mean(st_b)))
            cr_gx.append(max_t)
            cr_bx.append(float(max(st_b)))

        if sp["c_ok"]:
            ck = int(sp["c_step_pos"])
            bs = list(steps)
            bs[ck] = sp["c_text"]
            st_b = score_char3gram_trajectory(q_sents + bs, mode=mode)[ql - 1 :]
            nm_s.append(_tie_win(sum_t, float(sum(st_b))))
            nm_m.append(_tie_win(max_t, float(max(st_b))))
            if ns >= 2:
                nm_loc.append(1.0 if int(np.argmax(st_b)) == ck else 0.0)
            nm_gm.append(mean_t)
            nm_bm.append(float(np.mean(st_b)))
            nm_gx.append(max_t)
            nm_bx.append(float(max(st_b)))

        if sp["k_del"] >= 0:
            kd = sp["k_del"]
            bs = steps[:kd] + steps[kd + 1 :]
            st_b = score_char3gram_trajectory(q_sents + bs, mode=mode)[ql - 1 :]
            ms_s.append(_tie_win(mean_t, float(np.mean(st_b))))
            ms_m.append(_tie_win(max_t, float(max(st_b))))

    return (
        {
            "internal_step_swap": {
                "n": len(sw_s),
                "pair_sum_pct": round(100.0 * float(np.mean(sw_s)), 2),
                "pair_max_pct": round(100.0 * float(np.mean(sw_m)), 2),
                "auroc_mean": round(auroc_from_scores(sw_bm, sw_gm), 4),
                "auroc_max": round(auroc_from_scores(sw_bx, sw_gx), 4),
            },
            "cross_problem_faiss_hard_sub": {
                "n": len(cr_s),
                "pair_sum_pct": round(100.0 * float(np.mean(cr_s)), 2),
                "pair_max_pct": round(100.0 * float(np.mean(cr_m)), 2),
                "auroc_mean": round(auroc_from_scores(cr_bm, cr_gm), 4),
                "auroc_max": round(auroc_from_scores(cr_bx, cr_gx), 4),
                "loc_acc_pct": round(100.0 * float(np.mean(cr_loc)), 2),
            },
            "numeric_corruption": {
                "n": len(nm_s),
                "pair_sum_pct": round(100.0 * float(np.mean(nm_s)), 2),
                "pair_max_pct": round(100.0 * float(np.mean(nm_m)), 2),
                "auroc_mean": round(auroc_from_scores(nm_bm, nm_gm), 4),
                "auroc_max": round(auroc_from_scores(nm_bx, nm_gx), 4),
                "loc_acc_pct": round(100.0 * float(np.mean(nm_loc)), 2),
            },
            "missing_logical_step": {
                "n": len(ms_s),
                "pair_mean_pct": round(100.0 * float(np.mean(ms_s)), 2),
                "pair_max_pct": round(100.0 * float(np.mean(ms_m)), 2),
            },
        },
        {
            "swap_sum": sw_s,
            "swap_max": sw_m,
            "cross_sum": cr_s,
            "cross_max": cr_m,
            "cross_loc": cr_loc,
            "num_sum": nm_s,
            "num_max": nm_m,
            "miss_mean": ms_s,
            "miss_max": ms_m,
        },
    )


@torch.no_grad()
def _eval_model_f3_exact(
    model: CalciteEWMv2,
    split_pack: dict[str, Any],
    specs: list[dict[str, Any]],
    device: torch.device,
    *,
    include_own_controls: bool = False,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    model.eval()
    all_b: torch.Tensor = split_pack["bytes"]
    z_chunks = []
    use_amp = device.type == "cuda"
    for i in range(0, int(all_b.size(0)), 512):
        xb = all_b[i : i + 512].to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            z_chunks.append(model.encoder(xb).float())
    z_all = torch.cat(z_chunks, dim=0)
    # Encode the exact Phase Z F3 replayed corruption texts cleanly
    c_bytes = encode_strings_to_byte_tensor([sp["c_text"] for sp in specs], max_bytes=int(all_b.size(1)))
    zc_chunks = []
    for i in range(0, int(c_bytes.size(0)), 512):
        xb = c_bytes[i : i + 512].to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            zc_chunks.append(model.encoder(xb).float())
    z_cor_all = torch.cat(zc_chunks, dim=0)

    items = split_pack["items"]
    cos_tc = [
        float((z_all[items[sp["pid"]]["s_start"] + sp["c_step_pos"]] * z_cor_all[idx]).sum().item())
        for idx, sp in enumerate(specs)
        if sp["c_ok"]
    ]

    def _run_ch(ch: str) -> tuple[dict[str, Any], dict[str, list[float]]]:
        sw_s, sw_m, sw_gm, sw_bm, sw_gx, sw_bx = [], [], [], [], [], []
        cr_s, cr_m, cr_loc, cr_gm, cr_bm, cr_gx, cr_bx = [], [], [], [], [], [], []
        nm_s, nm_m, nm_loc, nm_gm, nm_bm, nm_gx, nm_bx = [], [], [], [], [], [], []
        ms_s, ms_m = [], []

        def _se(z_seq: torch.Tensor, ql: int) -> list[float]:
            if ch == "own_prev":
                return (1.0 - (z_seq[:-1] * z_seq[1:]).sum(dim=-1))[ql - 1 :].tolist()
            if ch == "own_prefix_mean":
                out_e = []
                for t in range(ql, z_seq.size(0)):
                    pm = F.normalize(z_seq[:t].mean(dim=0), p=2, dim=-1, eps=1e-6)
                    out_e.append(float(1.0 - (pm * z_seq[t]).sum().item()))
                return out_e
            return score_trajectory_v2(model, z_seq.unsqueeze(0))[ch][0, ql - 1 :].tolist()

        for idx_sp, sp in enumerate(specs):
            it = items[sp["pid"]]
            qs, ql = int(it["q_start"]), int(it["q_len"])
            ss, ns = int(it["s_start"]), int(it["s_len"])
            zq = z_all[qs : qs + ql]
            zs = z_all[ss : ss + ns]
            z_true = torch.cat([zq, zs], dim=0)
            st_t = _se(z_true, ql)
            sum_t, mean_t, max_t = float(sum(st_t)), float(np.mean(st_t)), float(max(st_t))

            if sp["k_sw"] >= 0:
                k = sp["k_sw"]
                zb = z_true.clone()
                zb[ql + k], zb[ql + k + 1] = zs[k + 1], zs[k]
                st_b = _se(zb, ql)
                sw_s.append(_tie_win(sum_t, float(sum(st_b))))
                sw_m.append(_tie_win(max_t, float(max(st_b))))
                sw_gm.append(mean_t)
                sw_bm.append(float(np.mean(st_b)))
                sw_gx.append(max_t)
                sw_bx.append(float(max(st_b)))

            if sp["other_pid"] >= 0:
                k = sp["k_cr"]
                oth = items[sp["other_pid"]]
                zb = z_true.clone()
                zb[ql + k] = z_all[int(oth["s_start"]) + sp["other_s"]]
                st_b = _se(zb, ql)
                cr_s.append(_tie_win(sum_t, float(sum(st_b))))
                cr_m.append(_tie_win(max_t, float(max(st_b))))
                if ns >= 2:
                    cr_loc.append(1.0 if int(np.argmax(st_b)) == k else 0.0)
                cr_gm.append(mean_t)
                cr_bm.append(float(np.mean(st_b)))
                cr_gx.append(max_t)
                cr_bx.append(float(max(st_b)))

            if sp["c_ok"]:
                ck = int(sp["c_step_pos"])
                zb = z_true.clone()
                zb[ql + ck] = z_cor_all[idx_sp]
                st_b = _se(zb, ql)
                nm_s.append(_tie_win(sum_t, float(sum(st_b))))
                nm_m.append(_tie_win(max_t, float(max(st_b))))
                if ns >= 2:
                    nm_loc.append(1.0 if int(np.argmax(st_b)) == ck else 0.0)
                nm_gm.append(mean_t)
                nm_bm.append(float(np.mean(st_b)))
                nm_gx.append(max_t)
                nm_bx.append(float(max(st_b)))

            if sp["k_del"] >= 0:
                kd = sp["k_del"]
                zb = torch.cat([zq, zs[:kd], zs[kd + 1 :]], dim=0)
                st_b = _se(zb, ql)
                ms_s.append(_tie_win(mean_t, float(np.mean(st_b))))
                ms_m.append(_tie_win(max_t, float(max(st_b))))

        return (
            {
                "cos_true_vs_corrupt_mean": round(float(np.mean(cos_tc)), 4),
                "internal_step_swap": {
                    "n": len(sw_s),
                    "pair_sum_pct": round(100.0 * float(np.mean(sw_s)), 2),
                    "pair_max_pct": round(100.0 * float(np.mean(sw_m)), 2),
                    "auroc_mean": round(auroc_from_scores(sw_bm, sw_gm), 4),
                    "auroc_max": round(auroc_from_scores(sw_bx, sw_gx), 4),
                },
                "cross_problem_faiss_hard_sub": {
                    "n": len(cr_s),
                    "pair_sum_pct": round(100.0 * float(np.mean(cr_s)), 2),
                    "pair_max_pct": round(100.0 * float(np.mean(cr_m)), 2),
                    "auroc_mean": round(auroc_from_scores(cr_bm, cr_gm), 4),
                    "auroc_max": round(auroc_from_scores(cr_bx, cr_gx), 4),
                    "loc_acc_pct": round(100.0 * float(np.mean(cr_loc)), 2),
                },
                "numeric_corruption": {
                    "n": len(nm_s),
                    "pair_sum_pct": round(100.0 * float(np.mean(nm_s)), 2),
                    "pair_max_pct": round(100.0 * float(np.mean(nm_m)), 2),
                    "auroc_mean": round(auroc_from_scores(nm_bm, nm_gm), 4),
                    "auroc_max": round(auroc_from_scores(nm_bx, nm_gx), 4),
                    "loc_acc_pct": round(100.0 * float(np.mean(nm_loc)), 2),
                },
                "missing_logical_step": {
                    "n": len(ms_s),
                    "pair_mean_pct": round(100.0 * float(np.mean(ms_s)), 2),
                    "pair_max_pct": round(100.0 * float(np.mean(ms_m)), 2),
                },
            },
            {
                "swap_sum": sw_s,
                "swap_max": sw_m,
                "cross_sum": cr_s,
                "cross_max": cr_m,
                "cross_loc": cr_loc,
                "num_sum": nm_s,
                "num_max": nm_m,
                "miss_mean": ms_s,
                "miss_max": ms_m,
            },
        )

    tot_s, tot_r = _run_ch("e_total")
    com_s, com_r = _run_ch("e_compat")
    cau_s, cau_r = _run_ch("e_causal")
    tot_s["e_compat_cross"] = com_s["cross_problem_faiss_hard_sub"]
    tot_s["e_causal_swap"] = cau_s["internal_step_swap"]
    tot_s["e_causal_num"] = cau_s["numeric_corruption"]
    tot_r["e_compat_cross_max"] = com_r["cross_max"]
    tot_r["e_compat_cross_loc"] = com_r["cross_loc"]
    tot_r["e_causal_swap_max"] = cau_r["swap_max"]
    if include_own_controls:
        p_s, _ = _run_ch("own_prev")
        pm_s, _ = _run_ch("own_prefix_mean")
        tot_s["own_encoder_controls"] = {"prev": p_s, "prefix_mean": pm_s}
    return tot_s, tot_r


def run_z2_f2_exact_gsm8k_f3(device: torch.device, seed: int = 2026) -> dict[str, Any]:
    print("\n=== Z2-F2: Exact Phase Z F3 Clean GSM8K Protocol (FAISS Hard-Sub + Low-LR Early-Stop + Perm Test) ===", flush=True)
    gm_bytes = build_or_load_gsm8k_byte_corpus()
    gm_lat = torch.load(ROOT_DIR / "data_cache" / "phase_z_latents" / "gsm8k_latents.pt", map_location="cpu", weights_only=False)

    replayed = _replay_phase_z_corruptions(gm_bytes, seed=seed)
    dev_spec = _build_exact_phase_z_f3_spec(gm_bytes["blind_dev"], gm_lat["blind_dev"], replayed["blind_dev"], seed=seed)
    te_spec = _build_exact_phase_z_f3_spec(gm_bytes["test_vault"], gm_lat["test_vault"], replayed["test_vault"], seed=seed)

    c3_prev_te, c3_prev_raw = _eval_char3gram_f3_exact(gm_bytes["test_vault"], te_spec, mode="prev")
    c3_pm_te, c3_pm_raw = _eval_char3gram_f3_exact(gm_bytes["test_vault"], te_spec, mode="prefix_mean")
    print(
        f"  [Z2-F2 B0_Char3gram_Prev      ] Swap={c3_prev_te['internal_step_swap']['pair_sum_pct']}/{c3_prev_te['internal_step_swap']['pair_max_pct']}% (auc={c3_prev_te['internal_step_swap']['auroc_max']:.3f}) | "
        f"FAISS-Cross={c3_prev_te['cross_problem_faiss_hard_sub']['pair_sum_pct']}/{c3_prev_te['cross_problem_faiss_hard_sub']['pair_max_pct']}% (auc={c3_prev_te['cross_problem_faiss_hard_sub']['auroc_max']:.3f}, loc={c3_prev_te['cross_problem_faiss_hard_sub']['loc_acc_pct']}%) | "
        f"Num={c3_prev_te['numeric_corruption']['pair_sum_pct']}/{c3_prev_te['numeric_corruption']['pair_max_pct']}% (auc={c3_prev_te['numeric_corruption']['auroc_max']:.3f})",
        flush=True,
    )
    print(
        f"  [Z2-F2 B0_Char3gram_PrefixMean] Swap={c3_pm_te['internal_step_swap']['pair_sum_pct']}/{c3_pm_te['internal_step_swap']['pair_max_pct']}% (auc={c3_pm_te['internal_step_swap']['auroc_max']:.3f}) | "
        f"FAISS-Cross={c3_pm_te['cross_problem_faiss_hard_sub']['pair_sum_pct']}/{c3_pm_te['cross_problem_faiss_hard_sub']['pair_max_pct']}% (auc={c3_pm_te['cross_problem_faiss_hard_sub']['auroc_max']:.3f}, loc={c3_pm_te['cross_problem_faiss_hard_sub']['loc_acc_pct']}%) | "
        f"Num={c3_pm_te['numeric_corruption']['pair_sum_pct']}/{c3_pm_te['numeric_corruption']['pair_max_pct']}% (auc={c3_pm_te['numeric_corruption']['auroc_max']:.3f})",
        flush=True,
    )

    def _train_eval_gsm(
        name: str,
        init_ckpt: Path | None,
        base_lr: float,
        eval_steps: list[int],
        include_num: bool,
    ) -> tuple[dict[str, Any], dict[str, list[float]]]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = random.Random(seed + 31)
        cfg = CalciteEWMv2Config(mode="factorized_ebm", use_step_anchor=True, use_action_head=True)
        model = CalciteEWMv2(cfg).to(device)
        if init_ckpt is not None:
            ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
            _load_compatible_state_dict(model, ck["state_dict"])
        model.set_fast_kernels(device.type == "cuda")

        max_steps = max(eval_steps)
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
            total_steps=max_steps,
            warmup_steps=max(15, int(0.08 * max_steps)),
            decay_steps=max(30, int(0.25 * max_steps)),
        )
        tr_pack = gm_bytes["train_fit"]
        order = list(range(int(tr_pack["n_items"])))
        rng.shuffle(order)
        pos = 0
        best_dev_score = -1.0
        best_step = max_steps
        best_sd: dict[str, torch.Tensor] | None = None
        dev_curve: dict[str, Any] = {}
        t0 = time.perf_counter()

        for st_i in range(1, max_steps + 1):
            model.train()
            wsd.apply(opt, st_i)
            if pos + 48 > len(order):
                rng.shuffle(order)
                pos = 0
            b_ids = order[pos : pos + 48]
            pos += 48
            xb, mk, cb, cm = _sample_gsm8k_batch(tr_pack, b_ids, max_steps=14, include_num_corrupt=include_num, rng=rng)
            xb = xb.to(device, non_blocking=True)
            mk = mk.to(device, non_blocking=True)
            cb = cb.to(device, non_blocking=True) if cb is not None else None
            cm = cm.to(device, non_blocking=True) if cm is not None else None
            g_tau = 1.0 - 0.45 * (float(st_i) / float(max_steps))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, _ = model.compute_loss(xb, mk, corrupt_byte_ids=cb, corrupt_mask=cm, gumbel_tau=g_tau)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if st_i in eval_steps:
                dev_s, _ = _eval_model_f3_exact(model, gm_bytes["blind_dev"], dev_spec, device, include_own_controls=False)
                # Composite blind_dev selection metric (Swap AUROC + FAISS-Cross AUROC)
                score = dev_s["internal_step_swap"]["auroc_max"] + dev_s["cross_problem_faiss_hard_sub"]["auroc_max"]
                dev_curve[f"step_{st_i}"] = {
                    "swap_sum": dev_s["internal_step_swap"]["pair_sum_pct"],
                    "swap_auroc_max": dev_s["internal_step_swap"]["auroc_max"],
                    "cross_max": dev_s["cross_problem_faiss_hard_sub"]["pair_max_pct"],
                    "cross_auroc_max": dev_s["cross_problem_faiss_hard_sub"]["auroc_max"],
                    "num_auroc_max": dev_s["numeric_corruption"]["auroc_max"],
                }
                if score > best_dev_score:
                    best_dev_score = score
                    best_step = st_i
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        wall = time.perf_counter() - t0
        assert best_sd is not None
        model.load_state_dict(best_sd)
        te_s, te_r = _eval_model_f3_exact(model, gm_bytes["test_vault"], te_spec, device, include_own_controls=True)
        rec = {
            "meta": {
                "init_ckpt": init_ckpt.name if init_ckpt is not None else "random_scratch",
                "base_lr": base_lr,
                "selected_step_on_blind_dev": best_step,
                "train_sec": round(wall, 2),
                "blind_dev_curve": dev_curve,
            },
            "test_vault": te_s,
        }
        print(
            f"  [Z2-F2 {name:24s} @st={best_step:3d}] cos={te_s['cos_true_vs_corrupt_mean']:.4f} | "
            f"Swap={te_s['internal_step_swap']['pair_sum_pct']}/{te_s['internal_step_swap']['pair_max_pct']}% (auc={te_s['internal_step_swap']['auroc_max']:.3f}, E_cau={te_s['e_causal_swap']['auroc_max']:.3f}) | "
            f"FAISS-Cross={te_s['cross_problem_faiss_hard_sub']['pair_sum_pct']}/{te_s['cross_problem_faiss_hard_sub']['pair_max_pct']}% (auc={te_s['cross_problem_faiss_hard_sub']['auroc_max']:.3f}, E_com={te_s['e_compat_cross']['auroc_max']:.3f}, loc={te_s['e_compat_cross']['loc_acc_pct']}%) | "
            f"Num={te_s['numeric_corruption']['pair_sum_pct']}/{te_s['numeric_corruption']['pair_max_pct']}% (auc={te_s['numeric_corruption']['auroc_max']:.3f})",
            flush=True,
        )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return rec, te_r

    warm_rec, warm_raw = _train_eval_gsm(
        "Z2_A4_Warm_LowLR_ES",
        OUT_DIR / "stage1_V2_A3_CalciteEWM_v2_Full.pt",
        base_lr=1.5e-4,
        eval_steps=[100, 200, 300],
        include_num=True,
    )
    scr_rec, scr_raw = _train_eval_gsm(
        "Z2_A5_Scratch_Current",
        None,
        base_lr=6.0e-4,
        eval_steps=[600],
        include_num=True,
    )

    perm: dict[str, Any] = {}
    for arm_n, arm_r in [("Z2_A4_Warm_LowLR_ES", warm_raw), ("Z2_A5_Scratch_Current", scr_raw)]:
        for c_n, c_r in [("B0_Char3gram_Prev", c3_prev_raw), ("B0_Char3gram_PrefixMean", c3_pm_raw)]:
            perm[f"{arm_n}_vs_{c_n}"] = {k: paired_perm_test(c_r[k], arm_r[k]) for k in c_r}
    perm["Z2_A5_Scratch_vs_Z2_A4_Warm_LowLR_ES"] = {k: paired_perm_test(warm_raw[k], scr_raw[k]) for k in c3_prev_raw}

    return {
        "protocol": "Exact Phase Z F3 Clean GSM8K (FAISS sim<0.96 hard-sub, rng(2026+505), no final_sent, corrupt_ok filter, 10k paired_perm_test)",
        "controls_test_vault": {"B0_Char3gram_Prev": c3_prev_te, "B0_Char3gram_PrefixMean": c3_pm_te},
        "arms": {"Z2_A4_Warm_LowLR_ES": warm_rec, "Z2_A5_Scratch_Current": scr_rec},
        "paired_perm_tests": perm,
    }


# ---------------------------------------------------------------------------
# Z2-F3: Strict Zero-Overlap State World + Within-Mask OpNMI + Fixed H=3 K=1
# ---------------------------------------------------------------------------


def _changed_reg_mask_id(s_a: StateTuple, s_b: StateTuple) -> int:
    """0-arithmetic surface byte-diff mask: which of {A, B, C} changed?"""
    return (1 if s_a[0] != s_b[0] else 0) + (2 if s_a[1] != s_b[1] else 0) + (4 if s_a[2] != s_b[2] else 0)


@torch.no_grad()
def _eval_strict_state_world(
    model: CalciteEWMv2,
    train_data: dict[str, Any],
    split_data: dict[str, Any],
    device: torch.device,
    *,
    n_bridge: int = 400,
    n_h2: int = 300,
    n_h3: int = 200,
    max_bytes: int = 32,
    seed: int = 2026,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    model.eval()
    trajs: list[list[StateTuple]] = split_data["states"]
    ops_all: list[list[int]] = split_data["ops"]
    N = len(trajs)
    L = len(trajs[0])

    bank_states = sorted({s for tr in trajs for s in tr})
    st_to_bank = {s: i for i, s in enumerate(bank_states)}
    bank_bytes = encode_strings_to_byte_tensor([format_state(s) for s in bank_states], max_bytes=max_bytes)

    def _enc(bt: torch.Tensor) -> torch.Tensor:
        outs = []
        for i in range(0, bt.size(0), 512):
            xb = bt[i : i + 512].to(device, non_blocking=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                outs.append(model.encoder(xb).float())
        return torch.cat(outs, dim=0)

    bank_z = _enc(bank_bytes)
    traj_idx = torch.tensor([[st_to_bank[s] for s in tr] for tr in trajs], device=device, dtype=torch.long)
    z_trajs = bank_z[traj_idx]

    anc_acc = None
    if model.anchor_decoder is not None:
        sn = min(1024, bank_bytes.size(0))
        _, acc = model.anchor_decoder.forward_loss(bank_z[:sn], bank_bytes[:sn].to(device))
        anc_acc = round(100.0 * float(acc.item()), 2)

    # 1. Within-Mask OpNMI using TRAIN-ONLY logit mean centering (ZERO test-batch transduction!)
    op_audit: dict[str, Any] = {}
    if model.action_head is not None:
        # Compute logit mean strictly on 512 train trajectories
        tr_b = train_data["bytes"][:512]
        tr_z = _enc(tr_b.reshape(-1, max_bytes)).view(512, L, -1)
        tr_h, _ = model.trunk(tr_z)
        tr_logits = model.action_head.infer_action_logits(tr_h[:, :-1], tr_z[:, :-1], tr_z[:, 1:]).float()
        train_mean = tr_logits.mean(dim=(0, 1), keepdim=True)  # (1, 1, K_act)

        true_ops: list[int] = []
        pred_codes: list[int] = []
        mask_ids: list[int] = []
        for i in range(0, N, 128):
            zb = z_trajs[i : i + 128]
            hb, _ = model.trunk(zb)
            lg = model.action_head.infer_action_logits(hb[:, :-1], zb[:, :-1], zb[:, 1:]).float() - train_mean
            pred_codes.extend(lg.argmax(dim=-1).reshape(-1).cpu().tolist())
            for tr, op_s in zip(trajs[i : i + 128], ops_all[i : i + 128]):
                true_ops.extend(op_s)
                for j in range(L - 1):
                    mask_ids.append(_changed_reg_mask_id(tr[j], tr[j + 1]))

        # Compute within-mask NMI inside each of the 3 arithmetic groups ({A}: ops 0,3,6; {B}: 1,4,7; {C}: 2,5,8)
        within_nmis: dict[str, float] = {}
        for g_name, g_ops in [("reg_A_ops", {0, 3, 6}), ("reg_B_ops", {1, 4, 7}), ("reg_C_ops", {2, 5, 8})]:
            yt = [y for y in true_ops if y in g_ops]
            pc = [c for y, c in zip(true_ops, pred_codes) if y in g_ops]
            within_nmis[g_name] = round(compute_nmi(yt, pc), 4)

        op_audit = {
            "total_op_nmi": round(compute_nmi(true_ops, pred_codes), 4),
            "trivial_6mask_nmi_upper": round(compute_nmi(true_ops, mask_ids), 4),
            "trivial_6mask_split32_ref": round(2.0 * (0.75 * math.log(4.0) + 0.25 * math.log(12.0)) / (math.log(12.0) + math.log(32.0)), 4),
            "within_mask_nmi": within_nmis,
            "within_mask_nmi_mean": round(float(np.mean(list(within_nmis.values()))), 4),
        }

    # 2. 1-digit changed-register violation & causal swap
    rng_v = random.Random(seed + 101)
    k = L // 2
    corrupt_s = [_make_1digit_corrupt_state(tr[k - 1], tr[k], rng_v) for tr in trajs]
    z_cor = _enc(encode_strings_to_byte_tensor([format_state(s) for s in corrupt_s], max_bytes=max_bytes))

    viol_hits, viol_g, viol_b = [], [], []
    swap_hits = []
    for i in range(0, N, 128):
        zb = z_trajs[i : i + 128]
        zc = z_cor[i : i + 128]
        sc_t = score_trajectory_v2(model, zb)
        zb_bad = zb.clone()
        zb_bad[:, k] = zc
        sc_b = score_trajectory_v2(model, zb_bad)
        for gv, bv in zip(sc_t["e_total"][:, k - 1].cpu().tolist(), sc_b["e_total"][:, k - 1].cpu().tolist()):
            viol_hits.append(_tie_win(gv, bv, eps=1e-6))
            viol_g.append(gv)
            viol_b.append(bv)
        zb_sw = zb.clone()
        zb_sw[:, k], zb_sw[:, k + 1] = zb[:, k + 1], zb[:, k]
        sc_sw = score_trajectory_v2(model, zb_sw)
        for gv, bv in zip(sc_t["e_total"].sum(dim=-1).cpu().tolist(), sc_sw["e_total"].sum(dim=-1).cpu().tolist()):
            swap_hits.append(_tie_win(gv, bv, eps=1e-6))

    # 3. Tie-fair Hard Bridge-64
    rng_b = random.Random(seed + 202)
    br_r1, br_val, mid_r1, mid_val = [], [], [], []
    for idx in range(min(n_bridge, N)):
        tr = trajs[idx]
        t = 2
        pool = _make_hard_bridge64_pool(tr[t], tr[t + 1], tr[t + 2], tr, t, bank_states, rng_b)
        z_pool = _enc(encode_strings_to_byte_tensor([format_state(s) for s in pool], max_bytes=max_bytes))
        z_pref = z_trajs[idx : idx + 1, : t + 1]
        z_t, z_goal = z_trajs[idx, t], z_trajs[idx, t + 2]

        st_o1 = model.trunk.init_state(1, device, z_pref.dtype)
        h_t = torch.zeros((1, model.cfg.d_model), device=device, dtype=z_pref.dtype)
        for ti in range(t + 1):
            h_t, _ = model.trunk.step(z_pref[:, ti], st_o1)
        e1, _, _ = model.score_energy(h_t.expand(64, -1), z_t.unsqueeze(0).expand(64, -1), z_pool)
        h1, _ = model.trunk.step(z_pool, st_o1.repeat_interleave(64))
        e2, _, _ = model.score_energy(h1, z_pool, z_goal.unsqueeze(0).expand(64, -1))
        eb = e1 + e2
        rk_m = _tie_fair_rank_min(eb, 0)
        br_r1.append(1.0 if rk_m <= 1.0 else 0.0)
        br_val.append(1.0 if is_valid_2step_bridge(tr[t], pool[int(eb.argmin().item())], tr[t + 2]) else 0.0)

        z_mid = F.normalize(z_t + z_goal, p=2, dim=-1, eps=1e-6)
        sm = torch.matmul(z_pool, z_mid)
        rk_mid = _tie_fair_rank_max(sm, 0)
        mid_r1.append(1.0 if rk_mid <= 1.0 else 0.0)
        mid_val.append(1.0 if is_valid_2step_bridge(tr[t], pool[int(sm.argmax().item())], tr[t + 2]) else 0.0)

    # 4. Fixed H=2 & H=3 Open-Bank Planning (`expand_k=1` now strictly blind!)
    plan_res: dict[str, Any] = {}
    if model.action_head is not None:
        h2_k1, h2_k32, h2_mid = [], [], []
        for i0 in range(0, min(n_h2, N), 32):
            i1 = min(min(n_h2, N), i0 + 32)
            zp, zg = z_trajs[i0:i1, :3], z_trajs[i0:i1, 4]
            o1 = plan_latent_action_beam(model, zp, zg, horizon=2, expand_k=1, prior_weight=0.10)
            o32 = plan_latent_action_beam(model, zp, zg, horizon=2, expand_k=model.cfg.n_actions, prior_weight=0.10)
            zm = F.normalize(z_trajs[i0:i1, 2] + zg, p=2, dim=-1, eps=1e-6)
            for bi in range(i1 - i0):
                tr = trajs[i0 + bi]
                for v, dst in [(o1["best_bridges"][bi, 0], h2_k1), (o32["best_bridges"][bi, 0], h2_k32), (zm[bi], h2_mid)]:
                    sims = torch.matmul(bank_z, v)
                    sims[st_to_bank[tr[2]]] = -1e4
                    sims[st_to_bank[tr[4]]] = -1e4
                    dst.append(1.0 if is_valid_2step_bridge(tr[2], bank_states[int(sims.argmax().item())], tr[4]) else 0.0)

        h3_k1, h3_k32, h3_lerp = [], [], []
        for i0 in range(0, min(n_h3, N), 16):
            i1 = min(min(n_h3, N), i0 + 16)
            zp, zg = z_trajs[i0:i1, :3], z_trajs[i0:i1, 5]
            o1 = plan_latent_action_beam(model, zp, zg, horizon=3, beam_width=1, expand_k=1, prior_weight=0.10)
            o32 = plan_latent_action_beam(model, zp, zg, horizon=3, beam_width=16, expand_k=model.cfg.n_actions, prior_weight=0.10)
            zs = z_trajs[i0:i1, 2]
            lp1 = F.normalize(0.67 * zs + 0.33 * zg, p=2, dim=-1, eps=1e-6)
            lp2 = F.normalize(0.33 * zs + 0.67 * zg, p=2, dim=-1, eps=1e-6)
            for bi in range(i1 - i0):
                tr = trajs[i0 + bi]
                sid, gid = st_to_bank[tr[2]], st_to_bank[tr[5]]
                def _ret(zv: torch.Tensor) -> StateTuple:
                    sims = torch.matmul(bank_z, zv)
                    sims[sid] = -1e4
                    sims[gid] = -1e4
                    return bank_states[int(sims.argmax().item())]
                h3_k1.append(1.0 if is_valid_3step_bridge(tr[2], _ret(o1["best_bridges"][bi, 0]), _ret(o1["best_bridges"][bi, 1]), tr[5]) else 0.0)
                h3_k32.append(1.0 if is_valid_3step_bridge(tr[2], _ret(o32["best_bridges"][bi, 0]), _ret(o32["best_bridges"][bi, 1]), tr[5]) else 0.0)
                h3_lerp.append(1.0 if is_valid_3step_bridge(tr[2], _ret(lp1[bi]), _ret(lp2[bi]), tr[5]) else 0.0)

        plan_res = {
            "h2_valid_pct": {
                "k1_blind": round(100.0 * float(np.mean(h2_k1)), 2),
                "k32_beam": round(100.0 * float(np.mean(h2_k32)), 2),
                "own_midpoint": round(100.0 * float(np.mean(h2_mid)), 2),
                "perm_k32_vs_k1": paired_perm_test(h2_k1, h2_k32),
                "perm_k32_vs_midpoint": paired_perm_test(h2_mid, h2_k32),
            },
            "h3_valid_pct": {
                "k1_true_blind": round(100.0 * float(np.mean(h3_k1)), 2),
                "k32_beam": round(100.0 * float(np.mean(h3_k32)), 2),
                "own_lerp": round(100.0 * float(np.mean(h3_lerp)), 2),
                "perm_k32_vs_k1": paired_perm_test(h3_k1, h3_k32),
                "perm_k32_vs_lerp": paired_perm_test(h3_lerp, h3_k32),
            },
        }

    return (
        {
            "anchor_val_byte_acc_pct": anc_acc,
            "op_discovery_audit": op_audit,
            "digit1_violation": {
                "n": len(viol_hits),
                "acc_pct": round(100.0 * float(np.mean(viol_hits)), 2),
                "auroc": round(auroc_from_scores(viol_b, viol_g), 4),
            },
            "causal_swap_acc_pct": round(100.0 * float(np.mean(swap_hits)), 2),
            "hard_bridge64": {
                "n": len(br_r1),
                "model_r1_pct": round(100.0 * float(np.mean(br_r1)), 2),
                "model_r1_ci95": wilson_ci95(int(sum(br_r1)), len(br_r1)),
                "model_valid_pct": round(100.0 * float(np.mean(br_val)), 2),
                "own_midpoint_r1_pct": round(100.0 * float(np.mean(mid_r1)), 2),
                "own_midpoint_valid_pct": round(100.0 * float(np.mean(mid_val)), 2),
                "perm_vs_own_midpoint_valid": paired_perm_test(mid_val, br_val),
            },
            "open_bank_planning": plan_res,
        },
        {"viol": viol_hits, "bridge_valid": br_val},
    )


def run_z2_f3_strict_state_world(device: torch.device, steps: int = 1600, seed: int = 2026) -> dict[str, Any]:
    print(f"\n=== Z2-F3: Strict Zero-Overlap State World (|s_t|<=20 ALL steps vs 21..48 ALL steps, steps={steps}) ===", flush=True)

    # 1. Audit overlap in ORIGINAL Stage Z2-3 split for full transparency
    orig_sw = generate_state_world_dataset(n_train=16000, n_val=1000, n_test_id=1000, n_test_ood=1000, seed=seed)
    orig_tr_s = {s for tr in orig_sw["train"]["states"] for s in tr}
    orig_tr_e = {(tr[i], tr[i + 1]) for tr in orig_sw["train"]["states"] for i in range(len(tr) - 1)}
    orig_ood_s = {s for tr in orig_sw["test_ood"]["states"] for s in tr}
    orig_ood_e = [(tr[i], tr[i + 1]) for tr in orig_sw["test_ood"]["states"] for i in range(len(tr) - 1)]
    orig_tr_gt20_pct = round(100.0 * sum(1 for s in orig_tr_s if max(abs(x) for x in s) > 20) / max(1, len(orig_tr_s)), 2)
    orig_audit = {
        "orig_train_unique_states_gt20_pct": orig_tr_gt20_pct,
        "orig_ood_state_overlap_pct": round(100.0 * len(orig_tr_s & orig_ood_s) / max(1, len(orig_ood_s)), 2),
        "orig_ood_edge_overlap_pct": round(100.0 * sum(1 for e in orig_ood_e if e in orig_tr_e) / max(1, len(orig_ood_e)), 2),
    }
    print(f"  [Original Stage Z2-3 Leak Audit] {orig_audit}", flush=True)
    del orig_sw

    # 2. Build STRICT zero-overlap dataset
    sw = generate_strict_disjoint_state_world(
        n_train=16000,
        n_val=1000,
        n_test_id=1000,
        n_test_ood=1000,
        train_bound=20,
        ood_bound=48,
        seed=seed,
    )
    print(f"  [Strict Dataset Meta] {sw['meta']}", flush=True)
    assert sw["meta"]["ood_state_overlap_count"] == 0 and sw["meta"]["ood_edge_overlap_count"] == 0

    c3_id, c3_id_raw = eval_char3gram_state_world(sw["test_id"], n_bridge=400)
    c3_ood, c3_ood_raw = eval_char3gram_state_world(sw["test_ood"], n_bridge=400)

    base_kw = dict(max_step_bytes=32, d_latent=256, d_model=256, n_layers=4, mem_heads=4, mem_dim=32, d_ff=512, energy_hidden=256, action_hidden=256, n_actions=32, d_action=24)
    arms_spec = [
        ("SW_Strict_M0_DetMSE", CalciteEWMv2Config(mode="det_mse", use_step_anchor=True, use_action_head=False, **base_kw)),
        ("SW_Strict_M1_NoAnchor", CalciteEWMv2Config(mode="factorized_ebm", use_step_anchor=False, use_action_head=True, **base_kw)),
        ("SW_Strict_M3_Full", CalciteEWMv2Config(mode="factorized_ebm", use_step_anchor=True, use_action_head=True, **base_kw)),
    ]

    out: dict[str, Any] = {
        "original_stage3_leak_audit": orig_audit,
        "strict_dataset_meta": sw["meta"],
        "controls": {"B0_Char3gram_ID": c3_id, "B0_Char3gram_OOD": c3_ood},
        "arms": {},
        "paired_perm_tests": {},
    }
    raw_id: dict[str, dict[str, list[float]]] = {}
    raw_ood: dict[str, dict[str, list[float]]] = {}

    for arm_name, cfg in arms_spec:
        print(f"\n--- Training {arm_name} (Strict |s_t|<=20) ---", flush=True)
        model, tr_meta = train_state_world_arm(arm_name, cfg, sw["train"], device, steps=steps, batch_size=64)
        id_res, id_r = _eval_strict_state_world(model, sw["train"], sw["test_id"], device)
        ood_res, ood_r = _eval_strict_state_world(model, sw["train"], sw["test_ood"], device)
        raw_id[arm_name], raw_ood[arm_name] = id_r, ood_r
        out["arms"][arm_name] = {"train": tr_meta, "test_id_strict": id_res, "test_ood_strict": ood_res}
        out["paired_perm_tests"][f"{arm_name}_vs_B0_Char3gram_ID"] = {
            "viol": paired_perm_test(c3_id_raw["viol"], id_r["viol"]),
            "bridge_valid": paired_perm_test(c3_id_raw["bridge_valid"], id_r["bridge_valid"]),
        }
        out["paired_perm_tests"][f"{arm_name}_vs_B0_Char3gram_OOD"] = {
            "viol": paired_perm_test(c3_ood_raw["viol"], ood_r["viol"]),
            "bridge_valid": paired_perm_test(c3_ood_raw["bridge_valid"], ood_r["bridge_valid"]),
        }

        oa = id_res["op_discovery_audit"]
        oa_str = f" | OpNMI={oa['total_op_nmi']} (withinMask={oa['within_mask_nmi_mean']})" if oa else ""
        print(
            f"  [STRICT ID  {arm_name:22s}] Viol AUROC={id_res['digit1_violation']['auroc']:.3f} | "
            f"Bridge64 valid={id_res['hard_bridge64']['model_valid_pct']:.1f}% (mid={id_res['hard_bridge64']['own_midpoint_valid_pct']:.1f}%){oa_str}",
            flush=True,
        )
        print(
            f"  [STRICT OOD {arm_name:22s}] Viol AUROC={ood_res['digit1_violation']['auroc']:.3f} (anc={ood_res['anchor_val_byte_acc_pct']}%) | "
            f"Bridge64 valid={ood_res['hard_bridge64']['model_valid_pct']:.1f}% (mid={ood_res['hard_bridge64']['own_midpoint_valid_pct']:.1f}%)",
            flush=True,
        )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for split_lbl, r_map in [("ID", raw_id), ("OOD", raw_ood)]:
        out["paired_perm_tests"][f"SW_Strict_M3_vs_M0_DetMSE_{split_lbl}"] = {
            k: paired_perm_test(r_map["SW_Strict_M0_DetMSE"][k], r_map["SW_Strict_M3_Full"][k]) for k in ("viol", "bridge_valid")
        }
        out["paired_perm_tests"][f"SW_Strict_M3_vs_M1_NoAnchor_{split_lbl}"] = {
            k: paired_perm_test(r_map["SW_Strict_M1_NoAnchor"][k], r_map["SW_Strict_M3_Full"][k]) for k in ("viol", "bridge_valid")
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--sw-steps", type=int, default=1600)
    args = p.parse_args()

    device = torch.device(args.device)
    out_json = OUT_DIR / "phase_z2_falsifiers.json"
    payload: dict[str, Any] = {"phase": "Phase Z2 Adversarial Falsifier Battery (Z2-F1, Z2-F2, Z2-F3)", "device": str(device)}

    payload["z2_f1_stratified_cross512"] = run_z2_f1_stratified_cross512(device)
    atomic_save_json(out_json, payload)

    payload["z2_f2_exact_gsm8k_f3"] = run_z2_f2_exact_gsm8k_f3(device)
    atomic_save_json(out_json, payload)

    payload["z2_f3_strict_state_world"] = run_z2_f3_strict_state_world(device, steps=int(args.sw_steps))
    atomic_save_json(out_json, payload)
    print(f"\n[Phase Z2 Falsifiers] COMPLETE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
