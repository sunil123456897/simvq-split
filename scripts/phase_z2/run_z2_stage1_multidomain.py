"""
Phase Z2 Stage Z2-1 — Multi-Domain Raw-Byte End-to-End Tournament (`scripts/phase_z2/run_z2_stage1_multidomain.py`).

Tests 4 clean single-axis arms end-to-end FROM RAW UTF-8 BYTES (ZERO frozen 300M encoder,
bit-identical batch stream verified by `step1_digest`/`last_digest`, WDDM VRAM <= 5,600 MB):
  - `V2_A0_DetMSE_Anchor`      : FastByteStepEncoder + StepAnchor + PureDP + DetMSE
  - `V2_A1_PureJoint_NoAnchor` : FastByteStepEncoder (NO Anchor) + PureDP + Factorized EBM + Actions + SIGReg
  - `V2_A2_Joint_SingleEBM`    : FastByteStepEncoder + StepAnchor + PureDP + SingleScalar EBM + Actions + SIGReg
  - `V2_A3_CalciteEWM_v2_Full` : FastByteStepEncoder + StepAnchor + PureDP + Factorized EBM + Actions + SIGReg

Evaluates every arm on STRATIFIED 4-domain held-out `ValMD` (`en_edu, en_cosmo, math_edu, ru_web`)
with representation-invariant real-sentence retrieval & accuracy metrics + 0-param controls
(`B0_Char3gram` and each arm's own `B0_OwnEncoder_Cosine` / `B0_OwnEncoder_Midpoint`).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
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
    build_or_load_multidomain_byte_corpus,
    char_ngram_vec,
    counter_cosine,
    paired_sign_test,
    wilson_ci95,
)
from scripts.phase_z2.ewm_v2_core import (
    CalciteEWMv2,
    CalciteEWMv2Config,
    compute_effective_rank,
    plan_latent_action_beam,
    score_trajectory_v2,
)


OUT_DIR = ROOT_DIR / "benchmarks" / "phase_z2_ewm_v2"


def atomic_save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def sample_doc_batch(
    pack: dict[str, Any],
    doc_indices: list[int],
    *,
    max_steps: int = 16,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Assemble `(B, max_steps, L_b)` int16 byte tensor + `(B, max_steps)` mask + exact UTF-8 bytes."""
    bytes_all: torch.Tensor = pack["bytes"]
    offsets: torch.Tensor = pack["offsets"]
    L_b = int(bytes_all.size(1))
    B = len(doc_indices)
    out = torch.zeros((B, max_steps, L_b), dtype=torch.int16)
    mask = torch.zeros((B, max_steps), dtype=torch.bool)
    n_valid_bytes = 0
    for i, d_idx in enumerate(doc_indices):
        st = int(offsets[d_idx].item())
        en = int(offsets[d_idx + 1].item())
        L = en - st
        if L > max_steps:
            off = rng.randint(0, L - max_steps)
            st = st + off
            L = max_steps
        seg = bytes_all[st : st + L]
        out[i, :L] = seg
        mask[i, :L] = True
        n_valid_bytes += int((seg > 0).sum().item())
    return out, mask, n_valid_bytes


def make_deterministic_stream(
    n_docs: int,
    steps: int,
    batch_size: int,
    seed: int = 2026,
) -> list[list[int]]:
    rng = random.Random(seed)
    order = list(range(n_docs))
    rng.shuffle(order)
    pos = 0
    batches: list[list[int]] = []
    for _ in range(steps):
        if pos + batch_size > len(order):
            rng.shuffle(order)
            pos = 0
        batches.append(order[pos : pos + batch_size])
        pos += batch_size
    return batches


def batch_digest(x: torch.Tensor) -> str:
    return hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()[:16]


@torch.no_grad()
def encode_val_corpus(
    model: CalciteEWMv2,
    val_pack: dict[str, Any],
    device: torch.device,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Encode all held-out validation sentences `(N_val_sents, d_latent)` in FP32 on CPU."""
    model.eval()
    all_b: torch.Tensor = val_pack["bytes"]
    N = int(all_b.size(0))
    outs: list[torch.Tensor] = []
    use_amp = device.type == "cuda"
    for i in range(0, N, chunk_size):
        xb = all_b[i : i + chunk_size].to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            z = model.encoder(xb)
        outs.append(z.float().cpu())
    return torch.cat(outs, dim=0)  # (N, d_latent)


@torch.no_grad()
def evaluate_char3gram_val_controls(
    val_texts: list[list[str]],
    *,
    n_hardnext: int = 1000,
    n_swap: int = 1000,
    n_bridge: int = 400,
    seed: int = 2026,
) -> dict[str, Any]:
    """0-param surface/digit character 3-gram controls on exact same held-out val probes."""
    n_docs = len(val_texts)
    # Precompute char 3-gram vectors for all val docs once
    doc_vecs = [[char_ngram_vec(s, n=3) for s in d] for d in val_texts]

    # 1. Clean HardNext-6 (100% real sentences, identical indices to model eval)
    rng_h = random.Random(seed + 101)
    hn_hits: list[float] = []
    hn_mrr: list[float] = []
    for _ in range(n_hardnext):
        di = rng_h.randrange(n_docs)
        L = len(doc_vecs[di])
        if L < 6:
            continue
        t = rng_h.randint(2, L - 3)
        cands = [doc_vecs[di][t + 1], doc_vecs[di][t - 1], doc_vecs[di][t - 2], doc_vecs[di][t + 2]]
        # 2 random cross-doc sentences
        for _k in range(2):
            dj = (di + rng_h.randint(1, n_docs - 1)) % n_docs
            cands.append(doc_vecs[dj][rng_h.randrange(len(doc_vecs[dj]))])
        sims = [counter_cosine(doc_vecs[di][t], c) for c in cands]
        order = sorted(range(len(sims)), key=lambda idx: sims[idx], reverse=True)
        rank = order.index(0) + 1
        hn_hits.append(1.0 if rank == 1 else 0.0)
        hn_mrr.append(1.0 / float(rank))

    # 2. CausalSwap (adjacent step swap in same doc)
    rng_s = random.Random(seed + 202)
    sw_hits: list[float] = []
    for _ in range(n_swap):
        di = rng_s.randrange(n_docs)
        L = len(doc_vecs[di])
        if L < 6:
            continue
        k = rng_s.randint(1, L - 3)
        dv = doc_vecs[di]
        e_true = sum(1.0 - counter_cosine(dv[i], dv[i + 1]) for i in range(L - 1))
        dv_sw = list(dv)
        dv_sw[k], dv_sw[k + 1] = dv_sw[k + 1], dv_sw[k]
        e_bad = sum(1.0 - counter_cosine(dv_sw[i], dv_sw[i + 1]) for i in range(L - 1))
        sw_hits.append(1.0 if e_true < e_bad - 1e-12 else (0.5 if abs(e_true - e_bad) <= 1e-12 else 0.0))

    # 3. Clean Bridge-64 (endpoints excluded, 64 real sentences)
    rng_b = random.Random(seed + 303)
    br_r1: list[float] = []
    br_r5: list[float] = []
    br_mrr: list[float] = []
    for _ in range(n_bridge):
        di = rng_b.randrange(n_docs)
        L = len(doc_vecs[di])
        if L < 6:
            continue
        t = rng_b.randint(1, L - 3)
        v_t = doc_vecs[di][t]
        v_gt = doc_vecs[di][t + 1]
        v_goal = doc_vecs[di][t + 2]
        pool = [v_gt]
        for j in range(L):
            if j not in (t, t + 1, t + 2):
                pool.append(doc_vecs[di][j])
        while len(pool) < 64:
            dj = (di + rng_b.randint(1, n_docs - 1)) % n_docs
            pool.append(doc_vecs[dj][rng_b.randrange(len(doc_vecs[dj]))])
        pool = pool[:64]
        scores = [counter_cosine(v_t, c) + counter_cosine(c, v_goal) for c in pool]
        order = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
        rank = order.index(0) + 1
        br_r1.append(1.0 if rank == 1 else 0.0)
        br_r5.append(1.0 if rank <= 5 else 0.0)
        br_mrr.append(1.0 / float(rank))

    return {
        "clean_hardnext6": {
            "n": len(hn_hits),
            "top1_pct": round(100.0 * float(np.mean(hn_hits)), 2),
            "ci95": wilson_ci95(int(sum(hn_hits)), len(hn_hits)),
            "mrr": round(float(np.mean(hn_mrr)), 4),
        },
        "causal_swap": {
            "n": len(sw_hits),
            "acc_pct": round(100.0 * float(np.mean(sw_hits)), 2),
        },
        "clean_bridge64": {
            "n": len(br_r1),
            "r1_pct": round(100.0 * float(np.mean(br_r1)), 2),
            "ci95": wilson_ci95(int(sum(br_r1)), len(br_r1)),
            "r5_pct": round(100.0 * float(np.mean(br_r5)), 2),
            "mrr": round(float(np.mean(br_mrr)), 4),
        },
        "_per_item": {"hardnext6": hn_hits, "swap": sw_hits, "bridge_r1": br_r1, "bridge_r5": br_r5},
    }


@torch.no_grad()
def evaluate_v2_val_suite(
    model: CalciteEWMv2,
    val_pack: dict[str, Any],
    device: torch.device,
    *,
    n_hardnext: int = 1000,
    n_cross: int = 500,
    n_swap: int = 1000,
    n_bridge: int = 400,
    n_plan: int = 250,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Comprehensive held-out evaluation on STRATIFIED `ValMD` (100% real sentences):
    - `Clean HardNext-6` (model `E_total`, `E_causal`, `E_compat`, PLUS `B0_OwnEncoder_Cosine`),
    - `Cross512` (global topic/world compatibility `E_total` & `E_compat` PLUS `B0_OwnEncoder`),
    - `CausalSwap`,
    - `Clean Bridge-64` (model vs `B0_OwnEncoder_Midpoint`),
    - `Action-Space Bridge Planning H=2` (`expand_k=64` vs `expand_k=1` vs `B0_OwnEncoder_Midpoint`
      measured via real-sentence `Bank R@5 / R@20` & `SameDoc R@1 / MRR`),
    - Spectral `z_erank`, `h_erank`, and `anchor_acc`.
    """
    model.eval()
    z_all = encode_val_corpus(model, val_pack, device)  # (N_sents, D) CPU FP32
    offsets: torch.Tensor = val_pack["offsets"]
    n_docs = int(val_pack["n_docs"])
    z_all_gpu = z_all.to(device)

    doc_slices = [(int(offsets[i].item()), int(offsets[i + 1].item())) for i in range(n_docs)]

    # Measure anchor byte accuracy on 512 held-out sentences if anchor exists
    anchor_val_acc = None
    if model.anchor_decoder is not None:
        sub_n = min(512, int(val_pack["bytes"].size(0)))
        sub_b = val_pack["bytes"][:sub_n].to(device)
        sub_z = z_all_gpu[:sub_n]
        _, acc = model.anchor_decoder.forward_loss(sub_z, sub_b)
        anchor_val_acc = round(100.0 * float(acc.item()), 2)

    # Precompute `h_seq` for first 1,000 docs (batched) or on demand
    # 1. Clean HardNext-6 (exact same probe indices as char3gram)
    rng_h = random.Random(seed + 101)
    hn_probes: list[tuple[int, int, list[int]]] = []
    for _ in range(n_hardnext):
        di = rng_h.randrange(n_docs)
        st, en = doc_slices[di]
        L = en - st
        if L < 6:
            continue
        t = rng_h.randint(2, L - 3)
        cand_ids = [st + t + 1, st + t - 1, st + t - 2, st + t + 2]
        # 2 random cross-doc candidates (no self doc)
        for _k in range(2):
            dj = (di + rng_h.randint(1, n_docs - 1)) % n_docs
            sj, ej = doc_slices[dj]
            cand_ids.append(sj + rng_h.randrange(ej - sj))
        hn_probes.append((di, t, cand_ids))

    hn_tot_hits: list[float] = []
    hn_tot_mrr: list[float] = []
    hn_cau_hits: list[float] = []
    hn_enc_hits: list[float] = []
    h_samples_for_rank: list[torch.Tensor] = []

    for di, t, cand_ids in hn_probes:
        st, _ = doc_slices[di]
        z_pref = z_all_gpu[st : st + t + 1].unsqueeze(0)  # (1, t+1, D)
        h_pref, _ = model.trunk(z_pref)
        h_t = h_pref[0, -1]  # (D,)
        if len(h_samples_for_rank) < 512:
            h_samples_for_rank.append(h_t.detach().cpu())
        z_t = z_all_gpu[st + t]
        c_idx = torch.tensor(cand_ids, device=device, dtype=torch.long)
        z_c = z_all_gpu.index_select(0, c_idx)  # (6, D)
        e_tot, _, e_cau = model.score_energy(
            h_t.unsqueeze(0).expand(6, -1),
            z_t.unsqueeze(0).expand(6, -1),
            z_c,
        )
        ord_tot = torch.argsort(e_tot).tolist()
        r_tot = ord_tot.index(0) + 1
        hn_tot_hits.append(1.0 if r_tot == 1 else 0.0)
        hn_tot_mrr.append(1.0 / float(r_tot))

        ord_cau = torch.argsort(e_cau).tolist()
        hn_cau_hits.append(1.0 if ord_cau.index(0) == 0 else 0.0)

        sim_enc = torch.matmul(z_c, z_t)
        ord_enc = torch.argsort(sim_enc, descending=True).tolist()
        hn_enc_hits.append(1.0 if ord_enc.index(0) == 0 else 0.0)

    # 2. Cross512 (global cross-doc next-sentence retrieval out of 512 real candidates)
    rng_c = random.Random(seed + 151)
    c_tot_r1, c_tot_r5 = [], []
    c_com_r1, c_com_r5 = [], []
    c_enc_r1, c_enc_r5 = [], []
    # Stratified pool of 512 distinct docs spanning ALL 4 domains (NOT prefix-only en_edu!)
    pool_doc_ids = rng_c.sample(range(n_docs), min(n_docs, 512))
    for _ in range(n_cross):
        di = rng_c.randrange(n_docs)
        st, en = doc_slices[di]
        L = en - st
        if L < 5:
            continue
        t = rng_c.randint(1, L - 2)
        z_pref = z_all_gpu[st : st + t + 1].unsqueeze(0)
        h_pref, _ = model.trunk(z_pref)
        h_t = h_pref[0, -1]
        z_t = z_all_gpu[st + t]

        cand_ids = [st + t + 1]
        for dj in pool_doc_ids:
            if dj == di:
                continue
            sj, ej = doc_slices[dj]
            cand_ids.append(sj + rng_c.randrange(ej - sj))
            if len(cand_ids) >= 512:
                break
        c_idx = torch.tensor(cand_ids, device=device, dtype=torch.long)
        z_c = z_all_gpu.index_select(0, c_idx)  # (512, D)
        K_c = int(z_c.size(0))
        e_tot, e_com, _ = model.score_energy(
            h_t.unsqueeze(0).expand(K_c, -1),
            z_t.unsqueeze(0).expand(K_c, -1),
            z_c,
        )
        r_tot = int((e_tot < e_tot[0]).sum().item()) + 1
        c_tot_r1.append(1.0 if r_tot == 1 else 0.0)
        c_tot_r5.append(1.0 if r_tot <= 5 else 0.0)

        r_com = int((e_com < e_com[0]).sum().item()) + 1
        c_com_r1.append(1.0 if r_com == 1 else 0.0)
        c_com_r5.append(1.0 if r_com <= 5 else 0.0)

        sim_e = torch.matmul(z_c, z_t)
        r_enc = int((sim_e > sim_e[0]).sum().item()) + 1
        c_enc_r1.append(1.0 if r_enc == 1 else 0.0)
        c_enc_r5.append(1.0 if r_enc <= 5 else 0.0)

    # 3. CausalSwap (`n=1,000`)
    rng_s = random.Random(seed + 202)
    sw_tot_hits: list[float] = []
    sw_cau_hits: list[float] = []
    sw_enc_hits: list[float] = []
    for _ in range(n_swap):
        di = rng_s.randrange(n_docs)
        st, en = doc_slices[di]
        L = en - st
        if L < 6:
            continue
        k = rng_s.randint(1, L - 3)
        z_true = z_all_gpu[st:en]
        z_bad = z_true.clone()
        z_bad[k] = z_true[k + 1]
        z_bad[k + 1] = z_true[k]
        pair = torch.stack([z_true, z_bad], dim=0)  # (2, L, D)
        sc = score_trajectory_v2(model, pair)
        et = sc["e_total"].sum(dim=-1)
        ecau = sc["e_causal"].sum(dim=-1)
        sw_tot_hits.append(1.0 if et[0] < et[1] - 1e-6 else (0.5 if abs(et[0] - et[1]) <= 1e-6 else 0.0))
        sw_cau_hits.append(1.0 if ecau[0] < ecau[1] - 1e-6 else (0.5 if abs(ecau[0] - ecau[1]) <= 1e-6 else 0.0))

        enc_t = (1.0 - (z_true[:-1] * z_true[1:]).sum(dim=-1)).sum().item()
        enc_b = (1.0 - (z_bad[:-1] * z_bad[1:]).sum(dim=-1)).sum().item()
        sw_enc_hits.append(1.0 if enc_t < enc_b - 1e-6 else (0.5 if abs(enc_t - enc_b) <= 1e-6 else 0.0))

    # 4. Clean Bridge-64 (endpoints excluded, neutral cross pool)
    rng_b = random.Random(seed + 303)
    br_mod_r1, br_mod_r5, br_mod_mrr = [], [], []
    br_mid_r1, br_mid_r5, br_mid_mrr = [], [], []
    for _ in range(n_bridge):
        di = rng_b.randrange(n_docs)
        st, en = doc_slices[di]
        L = en - st
        if L < 6:
            continue
        t = rng_b.randint(1, L - 3)
        gt_id = st + t + 1
        goal_id = st + t + 2
        pool_ids = [gt_id]
        for j in range(L):
            if j not in (t, t + 1, t + 2):
                pool_ids.append(st + j)
        while len(pool_ids) < 64:
            dj = (di + rng_b.randint(1, n_docs - 1)) % n_docs
            sj, ej = doc_slices[dj]
            pool_ids.append(sj + rng_b.randrange(ej - sj))
        pool_ids = pool_ids[:64]

        z_pref = z_all_gpu[st : st + t + 1].unsqueeze(0)
        z_goal = z_all_gpu[goal_id]
        z_pool = z_all_gpu.index_select(0, torch.tensor(pool_ids, device=device, dtype=torch.long))  # (64, D)
        K_p = int(z_pool.size(0))

        # Roll prefix state once, then score all 64 bridge candidates in O(1) cloned state
        st_o1 = model.trunk.init_state(1, device, z_pref.dtype)
        h_t = torch.zeros((1, model.cfg.d_model), device=device, dtype=z_pref.dtype)
        for ti in range(t + 1):
            h_t, _ = model.trunk.step(z_pref[:, ti], st_o1)
        z_t = z_all_gpu[st + t]
        e1, _, _ = model.score_energy(h_t.expand(K_p, -1), z_t.unsqueeze(0).expand(K_p, -1), z_pool)
        st_exp = st_o1.repeat_interleave(K_p)
        h1, _ = model.trunk.step(z_pool, st_exp)
        e2, _, _ = model.score_energy(h1, z_pool, z_goal.unsqueeze(0).expand(K_p, -1))
        e_bridge = e1 + e2
        r_mod = int((e_bridge < e_bridge[0]).sum().item()) + 1
        br_mod_r1.append(1.0 if r_mod == 1 else 0.0)
        br_mod_r5.append(1.0 if r_mod <= 5 else 0.0)
        br_mod_mrr.append(1.0 / float(r_mod))

        # Own-encoder midpoint control: cos(norm(z_t + z_goal), c)
        z_mid = F.normalize(z_t + z_goal, p=2, dim=-1, eps=1e-6)
        sim_m = torch.matmul(z_pool, z_mid)
        r_mid = int((sim_m > sim_m[0]).sum().item()) + 1
        br_mid_r1.append(1.0 if r_mid == 1 else 0.0)
        br_mid_r5.append(1.0 if r_mid <= 5 else 0.0)
        br_mid_mrr.append(1.0 / float(r_mid))

    # 5. Action-Space Bridge Planning H=2 (real-sentence retrieval against full held-out bank!)
    plan_res: dict[str, Any] = {}
    if model.action_head is not None:
        rng_p = random.Random(seed + 404)
        k1_r5, k1_r20, k1_same = [], [], []
        k64_r5, k64_r20, k64_same = [], [], []
        mid_r5, mid_r20, mid_same = [], [], []
        state_kb_val = 0.0
        for _ in range(n_plan):
            di = rng_p.randrange(n_docs)
            st, en = doc_slices[di]
            L = en - st
            if L < 6:
                continue
            t = rng_p.randint(1, L - 3)
            gt_id = st + t + 1
            goal_id = st + t + 2
            z_pref = z_all_gpu[st : st + t + 1].unsqueeze(0)
            z_goal = z_all_gpu[goal_id].unsqueeze(0)
            z_t = z_all_gpu[st + t]

            out1 = plan_latent_action_beam(model, z_pref, z_goal, horizon=2, expand_k=1, prior_weight=0.25)
            out64 = plan_latent_action_beam(model, z_pref, z_goal, horizon=2, expand_k=model.cfg.n_actions, prior_weight=0.25)
            state_kb_val = float(out64["state_kb_per_branch"].item())
            z_mid = F.normalize(z_t + z_all_gpu[goal_id], p=2, dim=-1, eps=1e-6)

            for z_pred, r5_l, r20_l, sm_l in [
                (out1["best_bridges"][0, 0], k1_r5, k1_r20, k1_same),
                (out64["best_bridges"][0, 0], k64_r5, k64_r20, k64_same),
                (z_mid, mid_r5, mid_r20, mid_same),
            ]:
                # Exclude trivial endpoints (st+t, goal_id) from bank retrieval
                sims = torch.matmul(z_all_gpu, z_pred)
                sims[st + t] = -1e4
                sims[goal_id] = -1e4
                rank_bank = int((sims > sims[gt_id]).sum().item()) + 1
                r5_l.append(1.0 if rank_bank <= 5 else 0.0)
                r20_l.append(1.0 if rank_bank <= 20 else 0.0)

                doc_sims = sims[st:en]
                r_same = int((doc_sims > doc_sims[t + 1]).sum().item()) + 1
                sm_l.append(1.0 if r_same == 1 else 0.0)

        plan_res = {
            "n": len(k64_r5),
            "state_kb_per_branch": round(state_kb_val, 2),
            "action_k1_blind": {
                "bank_r5_pct": round(100.0 * float(np.mean(k1_r5)), 2),
                "bank_r20_pct": round(100.0 * float(np.mean(k1_r20)), 2),
                "samedoc_r1_pct": round(100.0 * float(np.mean(k1_same)), 2),
            },
            "action_k64_beam": {
                "bank_r5_pct": round(100.0 * float(np.mean(k64_r5)), 2),
                "bank_r20_pct": round(100.0 * float(np.mean(k64_r20)), 2),
                "samedoc_r1_pct": round(100.0 * float(np.mean(k64_same)), 2),
            },
            "own_encoder_midpoint": {
                "bank_r5_pct": round(100.0 * float(np.mean(mid_r5)), 2),
                "bank_r20_pct": round(100.0 * float(np.mean(mid_r20)), 2),
                "samedoc_r1_pct": round(100.0 * float(np.mean(mid_same)), 2),
            },
            "sign_k64_vs_k1_r20": paired_sign_test(k1_r20, k64_r20),
            "sign_k64_vs_midpoint_r20": paired_sign_test(mid_r20, k64_r20),
        }

    z_er = compute_effective_rank(z_all[:512])
    h_er = compute_effective_rank(torch.stack(h_samples_for_rank, dim=0)) if h_samples_for_rank else 0.0

    return {
        "clean_hardnext6": {
            "n": len(hn_tot_hits),
            "e_total_top1_pct": round(100.0 * float(np.mean(hn_tot_hits)), 2),
            "e_total_ci95": wilson_ci95(int(sum(hn_tot_hits)), len(hn_tot_hits)),
            "e_total_mrr": round(float(np.mean(hn_tot_mrr)), 4),
            "e_causal_top1_pct": round(100.0 * float(np.mean(hn_cau_hits)), 2),
            "own_encoder_b0_top1_pct": round(100.0 * float(np.mean(hn_enc_hits)), 2),
            "sign_vs_own_encoder": paired_sign_test(hn_enc_hits, hn_tot_hits),
        },
        "cross512": {
            "n": len(c_tot_r1),
            "e_total_r1_pct": round(100.0 * float(np.mean(c_tot_r1)), 2),
            "e_total_r5_pct": round(100.0 * float(np.mean(c_tot_r5)), 2),
            "e_compat_r1_pct": round(100.0 * float(np.mean(c_com_r1)), 2),
            "e_compat_r5_pct": round(100.0 * float(np.mean(c_com_r5)), 2),
            "own_encoder_b0_r1_pct": round(100.0 * float(np.mean(c_enc_r1)), 2),
            "own_encoder_b0_r5_pct": round(100.0 * float(np.mean(c_enc_r5)), 2),
        },
        "causal_swap": {
            "n": len(sw_tot_hits),
            "e_total_pct": round(100.0 * float(np.mean(sw_tot_hits)), 2),
            "e_causal_pct": round(100.0 * float(np.mean(sw_cau_hits)), 2),
            "own_encoder_b0_pct": round(100.0 * float(np.mean(sw_enc_hits)), 2),
            "sign_vs_own_encoder": paired_sign_test(sw_enc_hits, sw_tot_hits),
        },
        "clean_bridge64": {
            "n": len(br_mod_r1),
            "model_r1_pct": round(100.0 * float(np.mean(br_mod_r1)), 2),
            "model_r1_ci95": wilson_ci95(int(sum(br_mod_r1)), len(br_mod_r1)),
            "model_r5_pct": round(100.0 * float(np.mean(br_mod_r5)), 2),
            "model_mrr": round(float(np.mean(br_mod_mrr)), 4),
            "own_midpoint_r1_pct": round(100.0 * float(np.mean(br_mid_r1)), 2),
            "own_midpoint_r5_pct": round(100.0 * float(np.mean(br_mid_r5)), 2),
            "own_midpoint_mrr": round(float(np.mean(br_mid_mrr)), 4),
            "sign_vs_own_midpoint_r1": paired_sign_test(br_mid_r1, br_mod_r1),
            "sign_vs_own_midpoint_r5": paired_sign_test(br_mid_r5, br_mod_r5),
        },
        "action_plan_h2": plan_res,
        "diagnostics": {
            "z_erank": round(z_er, 4),
            "h_erank": round(h_er, 4),
            "anchor_val_byte_acc_pct": anchor_val_acc,
            "o1_state_kb_bf16": round(model.trunk.compute_state_bytes(dtype_bytes=2) / 1024.0, 2),
        },
        "_per_item": {
            "hardnext6": hn_tot_hits,
            "swap": sw_tot_hits,
            "bridge_r1": br_mod_r1,
            "bridge_r5": br_mod_r5,
        },
    }


def train_arm(
    arm_name: str,
    cfg: CalciteEWMv2Config,
    train_pack: dict[str, Any],
    batch_schedule: list[list[int]],
    device: torch.device,
    *,
    base_lr: float = 8e-4,
    seed: int = 2026,
    max_steps_per_doc: int = 16,
    log_every: int = 250,
) -> tuple[CalciteEWMv2, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng_crop = random.Random(seed + 17)

    model = CalciteEWMv2(cfg).to(device)
    model.set_fast_kernels(device.type == "cuda")
    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=3.5,
        weight_decay=0.04,
        device=device.type,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
    )
    total_steps = len(batch_schedule)
    wsd = WSDLRSchedule(
        base_lr=base_lr,
        min_lr=base_lr * 0.05,
        total_steps=total_steps,
        warmup_steps=max(20, int(0.08 * total_steps)),
        decay_steps=max(40, int(0.20 * total_steps)),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    use_amp = device.type == "cuda"
    t0 = time.perf_counter()
    bytes_seen = 0
    nan_count = 0
    step1_dig = ""
    last_dig = ""
    last_metrics: dict[str, float] = {}
    ep1_mb_per_min: float | None = None
    ep1_target_bytes = int(train_pack["total_utf8_bytes"])

    model.train()
    for step_idx, doc_ids in enumerate(batch_schedule, start=1):
        wsd.apply(opt, step_idx)

        xb_cpu, mask_cpu, n_b = sample_doc_batch(train_pack, doc_ids, max_steps=max_steps_per_doc, rng=rng_crop)
        if step_idx == 1:
            step1_dig = batch_digest(xb_cpu)
        if step_idx == total_steps:
            last_dig = batch_digest(xb_cpu)

        xb = xb_cpu.to(device, non_blocking=True)
        mk = mask_cpu.to(device, non_blocking=True)
        # Smooth Gumbel temperature annealing 1.0 -> 0.55
        prog = float(step_idx) / float(max(1, total_steps))
        g_tau = 1.0 - 0.45 * prog

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, m = model.compute_loss(xb, mk, gumbel_tau=g_tau)
        if not torch.isfinite(loss):
            nan_count += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        bytes_seen += n_b
        last_metrics = m
        if ep1_mb_per_min is None and bytes_seen >= ep1_target_bytes:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_ep1 = time.perf_counter() - t0
            ep1_mb_per_min = (bytes_seen / 1e6) / max(1e-6, dt_ep1 / 60.0)

        if step_idx == 1 or step_idx % log_every == 0 or step_idx == total_steps:
            dt = time.perf_counter() - t0
            mb_m = (bytes_seen / 1e6) / max(1e-6, dt / 60.0)
            extra = ""
            if "compat_top1" in m:
                extra += f" | comp={m['compat_top1']*100:.1f}% caus={m['causal_top1']*100:.1f}%"
            elif "ebm_top1" in m:
                extra += f" | ebm={m['ebm_top1']*100:.1f}%"
            if "act_ppl" in m:
                extra += f" | ppl={m['act_ppl']:.1f}/{cfg.n_actions} sens={m['act_sens']:.3f}"
            if "anchor_acc" in m:
                extra += f" | anc={m['anchor_acc']*100:.1f}%"
            print(
                f"  [{arm_name:24s}] step {step_idx:4d}/{total_steps} | loss={m['total']:.3f} | {mb_m:.1f} MB/min{extra}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
    mb_per_min = (bytes_seen / 1e6) / max(1e-6, wall / 60.0)

    train_meta = {
        "mode": cfg.mode,
        "use_step_anchor": bool(cfg.use_step_anchor),
        "use_action_head": bool(cfg.use_action_head),
        "n_params_total": int(model.count_params(include_train_only=True)),
        "n_params_infer": int(model.count_params(include_train_only=False)),
        "steps": total_steps,
        "train_sec": round(wall, 2),
        "ms_per_step": round(1000.0 * wall / max(1, total_steps), 2),
        "raw_utf8_mb_seen": round(bytes_seen / 1e6, 2),
        "end_to_end_mb_per_min": round(mb_per_min, 2),
        "ep1_end_to_end_mb_per_min": round(ep1_mb_per_min if ep1_mb_per_min is not None else mb_per_min, 2),
        "peak_vram_mb": round(peak_vram, 1),
        "nan_count": int(nan_count),
        "step1_digest": step1_dig,
        "last_digest": last_dig,
        "final_train_metrics": {k: round(float(v), 4) for k, v in last_metrics.items()},
    }
    return model, train_meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    device = torch.device(args.device)
    steps = 40 if args.smoke else int(args.steps)
    bs = 16 if args.smoke else int(args.batch_size)
    n_hn = 120 if args.smoke else 1000
    n_cr = 80 if args.smoke else 500
    n_sw = 120 if args.smoke else 1000
    n_br = 80 if args.smoke else 400
    n_pl = 50 if args.smoke else 250

    print(f"=== Phase Z2 Stage Z2-1: Raw-Byte Multidomain Tournament (device={device}, steps={steps}, bs={bs}) ===", flush=True)
    bundle = build_or_load_multidomain_byte_corpus()
    train_pack = bundle["train"]
    val_pack = bundle["val"]
    val_texts = bundle["val_texts"]
    print(
        f"  Corpus ready: train={train_pack['n_docs']} docs ({train_pack['total_utf8_bytes']/1e6:.2f} MB) | "
        f"val={val_pack['n_docs']} docs (cyrillic={bundle['meta']['val_cyrillic_docs']}, overlap={bundle['meta']['val_train_overlap_dropped']})",
        flush=True,
    )

    # 0-param Char3gram controls on identical held-out val probes
    char_ctrl = evaluate_char3gram_val_controls(val_texts, n_hardnext=n_hn, n_swap=n_sw, n_bridge=n_br)
    char_per = char_ctrl.pop("_per_item")
    print(
        f"  [B0_Char3gram] HardNext6={char_ctrl['clean_hardnext6']['top1_pct']:.2f}% | "
        f"Swap={char_ctrl['causal_swap']['acc_pct']:.2f}% | Bridge64 R@1={char_ctrl['clean_bridge64']['r1_pct']:.2f}%",
        flush=True,
    )

    batch_schedule = make_deterministic_stream(train_pack["n_docs"], steps=steps, batch_size=bs, seed=2026)

    arms_spec: list[tuple[str, CalciteEWMv2Config]] = [
        ("V2_A0_DetMSE_Anchor", CalciteEWMv2Config(mode="det_mse", use_step_anchor=True, use_action_head=False)),
        ("V2_A1_PureJoint_NoAnchor", CalciteEWMv2Config(mode="factorized_ebm", use_step_anchor=False, use_action_head=True)),
        ("V2_A2_Joint_SingleEBM", CalciteEWMv2Config(mode="single_ebm", use_step_anchor=True, use_action_head=True)),
        ("V2_A3_CalciteEWM_v2_Full", CalciteEWMv2Config(mode="factorized_ebm", use_step_anchor=True, use_action_head=True)),
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / ("smoke_z2_stage1.json" if args.smoke else "phase_z2_stage1_multidomain.json")
    results: dict[str, Any] = {
        "phase": "Phase Z2 Stage Z2-1 (Unfrozen Joint Byte-Step Calcite-EWM v2 Multidomain Tournament)",
        "smoke": bool(args.smoke),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "corpus_meta": {
            "train_docs": train_pack["n_docs"],
            "train_sents": train_pack["n_sents"],
            "train_utf8_mb": round(train_pack["total_utf8_bytes"] / 1e6, 2),
            "val_docs": val_pack["n_docs"],
            "val_sents": val_pack["n_sents"],
            **bundle["meta"],
        },
        "controls": {"B0_Char3gram": char_ctrl},
        "arms": {},
        "paired_sign_tests": {},
    }

    per_item_store: dict[str, dict[str, list[float]]] = {}
    digests_s1: set[str] = set()
    digests_last: set[str] = set()

    for arm_name, cfg in arms_spec:
        print(f"\n--- Training {arm_name} ---", flush=True)
        model, tr_meta = train_arm(
            arm_name,
            cfg,
            train_pack,
            batch_schedule,
            device,
            log_every=max(10, steps // 6),
        )
        digests_s1.add(tr_meta["step1_digest"])
        digests_last.add(tr_meta["last_digest"])

        val_res = evaluate_v2_val_suite(
            model,
            val_pack,
            device,
            n_hardnext=n_hn,
            n_cross=n_cr,
            n_swap=n_sw,
            n_bridge=n_br,
            n_plan=n_pl,
        )
        arm_per = val_res.pop("_per_item")
        per_item_store[arm_name] = arm_per

        results["arms"][arm_name] = {"train": tr_meta, "val": val_res}
        results["paired_sign_tests"][f"{arm_name}_vs_B0_Char3gram"] = {
            "hardnext6": paired_sign_test(char_per["hardnext6"], arm_per["hardnext6"]),
            "swap": paired_sign_test(char_per["swap"], arm_per["swap"]),
            "bridge64_r1": paired_sign_test(char_per["bridge_r1"], arm_per["bridge_r1"]),
            "bridge64_r5": paired_sign_test(char_per["bridge_r5"], arm_per["bridge_r5"]),
        }

        if not args.smoke:
            ckpt_path = OUT_DIR / f"stage1_{arm_name}.pt"
            torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict(), "train_meta": tr_meta}, ckpt_path)

        hn = val_res["clean_hardnext6"]
        cr = val_res["cross512"]
        sw = val_res["causal_swap"]
        br = val_res["clean_bridge64"]
        print(
            f"  [EVAL {arm_name:24s}] HardNext6={hn['e_total_top1_pct']:.2f}% (cau={hn['e_causal_top1_pct']:.2f}%, ownB0={hn['own_encoder_b0_top1_pct']:.2f}%) | "
            f"Cross512 R@1={cr['e_total_r1_pct']:.2f}% (com={cr['e_compat_r1_pct']:.2f}%) | "
            f"Swap={sw['e_total_pct']:.2f}% | Bridge64 R@1={br['model_r1_pct']:.2f}% (mid={br['own_midpoint_r1_pct']:.2f}%) | "
            f"Speed={tr_meta['end_to_end_mb_per_min']:.1f} MB/min | VRAM={tr_meta['peak_vram_mb']:.0f} MB",
            flush=True,
        )

        # Save incrementally after every arm + clean WDDM VRAM
        atomic_save_json(out_json, results)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Cross-arm causal single-axis paired sign tests
    for a_name, b_name in [
        ("V2_A0_DetMSE_Anchor", "V2_A3_CalciteEWM_v2_Full"),
        ("V2_A1_PureJoint_NoAnchor", "V2_A3_CalciteEWM_v2_Full"),
        ("V2_A2_Joint_SingleEBM", "V2_A3_CalciteEWM_v2_Full"),
    ]:
        results["paired_sign_tests"][f"{b_name}_vs_{a_name}"] = {
            "hardnext6": paired_sign_test(per_item_store[a_name]["hardnext6"], per_item_store[b_name]["hardnext6"]),
            "swap": paired_sign_test(per_item_store[a_name]["swap"], per_item_store[b_name]["swap"]),
            "bridge64_r1": paired_sign_test(per_item_store[a_name]["bridge_r1"], per_item_store[b_name]["bridge_r1"]),
            "bridge64_r5": paired_sign_test(per_item_store[a_name]["bridge_r5"], per_item_store[b_name]["bridge_r5"]),
        }

    results["stream_digest_audit"] = {
        "bit_identical_all_arms": len(digests_s1) == 1 and len(digests_last) == 1,
        "step1_digest": next(iter(digests_s1)),
        "last_digest": next(iter(digests_last)),
    }
    atomic_save_json(out_json, results)
    print(f"\n[Stage Z2-1] COMPLETE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
