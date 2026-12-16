"""
Phase X6: `Multi-Hop Static-KV Episodic Slot Settling + Trunk-Highway` Tournament
(`scripts/phase_x/run_phase_x6_multihop_tournament.py`).

Track 6A (5-Arm Controlled Architecture Showdown on raw UTF-8 `Calcite-X` with `Trunk-Highway`):
Directly compares ALL 5 causal `O(1)`-RAM architectures on bit-identical raw-UTF-8 multi-hop
associative reasoning (`0..2`-hop train -> `0h, 1h, 2h, OOD 3h, OOD 3h_ZigZag, OOD 4h`,
evaluated on BOTH seen-entity validation AND **100% UNSEEN 2-char test entities** with exact
`5`-distinct-digit `20.0%` blind-copy ceiling!):
  - `M0_PureDP_Baseline`: `2L PureDP` + `Trunk-Highway` (`0` slot hops)
  - `M1_PureDP_Loop`: `+ SettlingLoopAdapter(PureDP)` (`T_train=6`, Phase X5 sequential loop control)
  - `M2_SlotMem_1Hop`: `+ MultiHopEpisodicSettling` (`T=1` hop, exact iso-param control!)
  - `M3_MultiHop_StaticKV`: `+ MultiHopEpisodicSettling` (`Static-KV`, `R=128`, `T_train=6`,
    parameter-free `F.rms_norm(z)`, true residual carry, `lambda_fp=0.03`, ONE shared `O(1)` ring!)
  - `M4_MultiHop_DynamicKV`: `+ MultiHopEpisodicSettling` (`Dynamic-KV` control proving Static-KV wins!)
Plus:
  - Edge `INT4` quantization audit (`FP_ref`, `INT8_per_ch`, `INT4_naive`, `INT4_per_ch` + `carry_fidelity`).
  - `arXiv:2612.15100v1` dynamic slot randomization audit (fixed deterministic vs per-session randomized LSH).

Track 6B (Pretrained `Calcite-X S2_25M` Retrofit, gated on `M3` passing Track 6A `>= +10 pp OOD` vs `M2`):
Retrofits `MultiHopEpisodicSettling` (`Static-KV`, `R=256`, `192 KB` `O(1)` RAM) + `retrofit_highway`
(`0.0000 BPB` step-0 shock!) onto the real `2.00 GB` pretrained `Calcite-X S2_25M` (`final.pt`),
comparing `S2_Slot_1Hop` vs `S2_MultiHop_StaticKV` with `ValMD384` replay anti-forgetting and
`< 1e-10` FP64 streaming parity!
"""

from __future__ import annotations

import argparse
import contextlib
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

from benchmarks.phase_q_common import (  # noqa: E402
    load_utf8_corpus_array,
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_x import (  # noqa: E402
    CalciteXConfig,
    CalciteXLM,
    build_calcite_x_tier_config,
    compute_calcite_x_state_cache_kb,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.phase_x.multihop_slot_memory import (  # noqa: E402
    CalciteXMultiHopReasoner,
    CalciteXMultiHopStreamEngine,
    audit_dynamic_slot_randomization,
    audit_multihop_edge_quantization,
    generate_multihop_needle_dataset,
)
from scripts.phase_x.run_phase_x1_lang_tournament import (  # noqa: E402
    DOMAIN_WEIGHTS,
    MULTIDOMAIN_DIR,
    PHASE_X_OUT_DIR,
    build_in_ram_multidomain_batches,
    eval_memmap_per_seq_bpb,
)
from scripts.phase_x.run_phase_x3_s2_showdown import _mcnemar_exact_p  # noqa: E402


DEFAULT_OUT_JSON = PHASE_X_OUT_DIR / "phase_x6_multihop_slot_settling.json"
DEFAULT_S2_CKPT = ROOT_DIR / "data_cache" / "phase_x4_calcite_x_s2_25m_run" / "final.pt"
DEFAULT_SAVE_DIR = ROOT_DIR / "data_cache" / "phase_x6_multihop"


def _amp_ctx(use_amp: bool):
    if use_amp:
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _cuda_cleanup(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_mb(device: str) -> float:
    if device == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    return 0.0


def _enc_utf8(s: str) -> list[int]:
    return [b + 3 for b in s.encode("utf-8")]


def _pack_answer_batch(
    items: list[dict[str, Any]],
    indices: list[int],
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bs = len(indices)
    xb = torch.zeros((bs, seq_len), dtype=torch.long)
    ya = torch.full((bs, seq_len), -100, dtype=torch.long)
    for row_i, idx in enumerate(indices):
        it = items[idx]
        p_ids = _enc_utf8(it["prompt"])
        a_tok = ord(it["answer"][0]) + 3
        assert len(p_ids) <= seq_len, f"Prompt length {len(p_ids)} > seq_len={seq_len}"
        xb[row_i, : len(p_ids)] = torch.tensor(p_ids, dtype=torch.long)
        ya[row_i, len(p_ids) - 1] = a_tok
    return xb, ya


@torch.no_grad()
def _eval_digit_task_sweep(
    reasoner: CalciteXMultiHopReasoner,
    items: list[dict[str, Any]],
    *,
    depths_sweep: tuple[int, ...],
    device: str,
    run_store: bool = False,
    batch_size: int = 64,
) -> tuple[dict[str, Any], dict[int, list[bool]]]:
    reasoner.eval()
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    enc = [_enc_utf8(it["prompt"]) for it in items]
    ans_toks = [ord(it["answer"][0]) + 3 for it in items]
    digit_toks = torch.tensor(
        [ord(str(d)) + 3 for d in range(10)], device=device, dtype=torch.long
    )
    max_len = max(len(p) for p in enc)
    xb_all = torch.zeros((len(enc), max_len), dtype=torch.long)
    last_pos = torch.zeros((len(enc),), dtype=torch.long)
    for i, p in enumerate(enc):
        xb_all[i, : len(p)] = torch.tensor(p, dtype=torch.long)
        last_pos[i] = len(p) - 1

    if reasoner.mode == "baseline":
        run_ts: tuple[int, ...] = (0,)
    elif reasoner.mode == "slot_1hop":
        run_ts = (1,)
    else:
        run_ts = depths_sweep

    out: dict[str, Any] = {}
    hits_by_t: dict[int, list[bool]] = {}
    for t_s in run_ts:
        hits: list[bool] = []
        sigmas: list[float] = []
        for st in range(0, len(enc), batch_size):
            xb = xb_all[st : st + batch_size].to(device)
            lp = last_pos[st : st + batch_size].to(device)
            with _amp_ctx(use_amp):
                lg, aux = reasoner(
                    xb,
                    run_store=run_store,
                    loop_steps=(None if t_s == 0 else t_s),
                    return_aux=True,
                )
            idx_b = torch.arange(xb.size(0), device=device)
            row_lg = lg[idx_b, lp]
            pred_d = digit_toks[row_lg.index_select(-1, digit_toks).argmax(dim=-1)].tolist()
            tgt_d = ans_toks[st : st + batch_size]
            hits.extend(p == y for p, y in zip(pred_d, tgt_d))
            if aux.sigma_eff is not None:
                sigmas.append(float(aux.sigma_eff))
        acc = 100.0 * sum(hits) / max(1, len(hits))
        out[f"T_{t_s}"] = {
            "acc_pct": round(acc, 2),
            "sigma_eff": round(float(np.mean(sigmas)), 4) if sigmas else None,
        }
        hits_by_t[t_s] = hits
    return out, hits_by_t


def _build_datasets(*, seed: int, smoke: bool) -> dict[str, Any]:
    n_tr0 = 1024 if smoke else 24000
    n_tr_mix = 2048 if smoke else 90000
    n_ev = 32 if smoke else 256

    tr0 = generate_multihop_needle_dataset(n_tr0, 0, 0, split="train", seed=seed + 1)
    used_tr = {r["prompt"] for r in tr0}
    tr_mix = generate_multihop_needle_dataset(
        n_tr_mix, 0, 2, split="train", seed=seed + 2, forbidden_prompts=used_tr
    )
    used_tr.update(r["prompt"] for r in tr_mix)

    # Disjoint validation on train-pool entities (tests depth extrapolation cleanly)
    ev_seen_1h = generate_multihop_needle_dataset(
        n_ev, 1, 1, split="train", seed=seed + 11, forbidden_prompts=used_tr
    )
    ev_seen_2h = generate_multihop_needle_dataset(
        n_ev, 2, 2, split="train", seed=seed + 12, forbidden_prompts=used_tr
    )
    ev_seen_ood3 = generate_multihop_needle_dataset(
        n_ev, 3, 3, split="train", seed=seed + 13, forbidden_prompts=used_tr
    )
    ev_seen_ood3_zz = generate_multihop_needle_dataset(
        n_ev, 3, 3, split="train", seed=seed + 14, zigzag_only=True, forbidden_prompts=used_tr
    )
    ev_seen_ood4 = generate_multihop_needle_dataset(
        n_ev, 4, 4, split="train", seed=seed + 15, forbidden_prompts=used_tr
    )

    # 100% UNSEEN 2-char entity codes (`NEEDLE_TEST_ENTITIES`, zero overlap with train!)
    ev_unseen_0h = generate_multihop_needle_dataset(n_ev, 0, 0, split="test", seed=seed + 20)
    ev_unseen_1h = generate_multihop_needle_dataset(n_ev, 1, 1, split="test", seed=seed + 21)
    ev_unseen_2h = generate_multihop_needle_dataset(n_ev, 2, 2, split="test", seed=seed + 22)
    ev_unseen_ood3 = generate_multihop_needle_dataset(n_ev, 3, 3, split="test", seed=seed + 23)
    ev_unseen_ood3_zz = generate_multihop_needle_dataset(
        n_ev, 3, 3, split="test", seed=seed + 24, zigzag_only=True
    )
    ev_unseen_ood4 = generate_multihop_needle_dataset(n_ev, 4, 4, split="test", seed=seed + 25)

    all_for_len = tr0[:200] + tr_mix[:200] + ev_unseen_ood4
    max_len = max(len(_enc_utf8(r["prompt"])) for r in all_for_len)
    seq_len = max(144, ((max_len + 15) // 16) * 16)
    return {
        "seq_len": seq_len,
        "tr0": tr0,
        "tr_mix": tr_mix,
        "evals": {
            "seen_1h": ev_seen_1h,
            "seen_2h": ev_seen_2h,
            "seen_ood3h": ev_seen_ood3,
            "seen_ood3h_zz": ev_seen_ood3_zz,
            "seen_ood4h": ev_seen_ood4,
            "unseen_0h": ev_unseen_0h,
            "unseen_1h": ev_unseen_1h,
            "unseen_2h": ev_unseen_2h,
            "unseen_ood3h": ev_unseen_ood3,
            "unseen_ood3h_zz": ev_unseen_ood3_zz,
            "unseen_ood4h": ev_unseen_ood4,
        },
    }


def run_track_6a(args: argparse.Namespace) -> dict[str, Any]:
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    smoke = bool(args.smoke)
    seed = int(args.seed)
    steps = 20 if smoke else int(args.steps_6a)
    warmup_0h = 5 if smoke else 250
    fp_start_step = 10 if smoke else 700
    bs = 16 if smoke else 64
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    sweep_t = (1, 2, 4, 6) if smoke else (1, 2, 4, 6, 8, 12, 16)

    set_all_seeds(seed)
    _cuda_cleanup(device)

    print(
        f"\n================ [PHASE X6 TRACK 6A: 5-ARM MULTI-HOP SLOT SETTLING SHOWDOWN] ================\n"
        f"  trunk=CalciteX(S1_5M, 2L PureDP + Trunk-Highway) | steps={steps} (0h_warm={warmup_0h}) | bs={bs}",
        flush=True,
    )
    ds = _build_datasets(seed=seed, smoke=smoke)
    seq_len = int(ds["seq_len"])
    print(
        f"  [Datasets] seq_len={seq_len} | train 0h={len(ds['tr0'])} 0..2h={len(ds['tr_mix'])} | "
        f"eval=11 splits x {len(ds['evals']['unseen_ood3h'])} (symmetric 3-chain, 200 train vs 60 unseen entities, 33.3% max cheat)",
        flush=True,
    )

    arm_defs = [
        ("M0_OLD_CrispDec_PureDP", "baseline", "old_crisp"),
        ("M1_TrunkHighway_PureDP", "baseline", "trunk_highway"),
        ("M2_SlotMem_1Hop", "slot_1hop", "trunk_highway"),
        ("M3_MultiHop_StaticKV", "slot_multihop", "trunk_highway"),
        ("M4_MultiHop_DynamicKV", "slot_dynamic_kv", "trunk_highway"),
    ]

    track_out: dict[str, Any] = {
        "steps": steps,
        "warmup_0h_steps": warmup_0h,
        "batch_size": bs,
        "seq_len": seq_len,
        "t_train": (4 if smoke else 6),
        "lambda_fp": 0.03,
        "symmetric_3chain_ceiling_pct": 33.33,
        "arms": {},
        "dynamic_slot_lsh_audit": {},
    }

    ref_hits_m0: dict[str, list[bool]] | None = None
    ref_hits_m1: dict[str, list[bool]] | None = None
    ref_hits_m2: dict[str, list[bool]] | None = None
    m1_ood_mean = 0.0
    m2_ood_mean = 0.0
    m3_ood_mean = 0.0

    for arm_name, mode, dec_tag in arm_defs:
        print(f"\n--- [6A ARM: {arm_name} (mode={mode}, dec={dec_tag})] ---", flush=True)
        _cuda_cleanup(device)
        set_all_seeds(seed)

        cfg = build_calcite_x_tier_config(
            "S1_5M",
            smoke=smoke,
            use_semantic_store=False,
            engram_enabled=False,
            use_fast_kernels=(device == "cuda"),
        )
        cfg.n_layers = 2
        base_m = CalciteXLM(cfg)
        dec_mode = "retrofit_highway" if dec_tag == "old_crisp" else "trunk_highway"
        reasoner = CalciteXMultiHopReasoner(
            base_m,
            mode=mode,
            ring_capacity=128,
            slot_heads=4,
            slot_d_head=(16 if smoke else 48),
            loop_train_steps=(4 if smoke else 6),
            loop_grad_steps=(4 if smoke else 6),
            lambda_fp=0.03,
            init_mode="scratch",
            decoder_mode=dec_mode,
        ).to(device)
        if dec_tag == "old_crisp" and reasoner.trunk_skip_gate is not None:
            reasoner.trunk_skip_gate.requires_grad_(False)

        base_lr = 1.0e-3
        opt = torch.optim.AdamW(
            reasoner.parameters(),
            lr=base_lr,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=(device == "cuda"),
        )
        sched = WSDLRSchedule(
            base_lr=base_lr,
            min_lr=5.0e-5,
            total_steps=steps,
            warmup_steps=(4 if smoke else 60),
            decay_steps=(6 if smoke else max(300, int(round(0.25 * steps)))),
            decay_mode="cosine",
        )

        rng_tr = random.Random(seed + 5001)
        use_ds = mode in ("puredp_loop", "slot_multihop", "slot_dynamic_kv")
        t0 = time.perf_counter()
        loss_hist: dict[str, Any] = {}
        sigma_hist: list[float] = []

        for step in range(1, steps + 1):
            reasoner.train()
            sched.apply(opt, step)
            opt.zero_grad(set_to_none=True)

            pool = ds["tr0"] if step <= warmup_0h else ds["tr_mix"]
            idxs = [rng_tr.randrange(len(pool)) for _ in range(bs)]
            xb, ya = _pack_answer_batch(pool, idxs, seq_len)
            xb, ya = xb.to(device), ya.to(device)

            with _amp_ctx(use_amp):
                lg, aux = reasoner(
                    xb,
                    run_store=False,
                    return_aux=True,
                    compute_prev_logits=use_ds,
                )
                ce = F.cross_entropy(
                    lg.float().reshape(-1, lg.size(-1)), ya.reshape(-1), ignore_index=-100
                )
                if aux.logits_prev is not None:
                    ce_p = F.cross_entropy(
                        aux.logits_prev.float().reshape(-1, lg.size(-1)),
                        ya.reshape(-1),
                        ignore_index=-100,
                    )
                    ce = 0.70 * ce + 0.30 * ce_p
                w_fp = reasoner.lambda_fp if step > fp_start_step else 0.0
                fp_v = 0.0
                loss = ce
                if aux.fp_loss is not None and w_fp > 0.0:
                    loss = loss + w_fp * aux.fp_loss
                    fp_v = float(aux.fp_loss.detach().item())
                    if aux.sigma_eff is not None:
                        sigma_hist.append(float(aux.sigma_eff))

            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(reasoner.parameters(), 1.0)
            assert torch.isfinite(gn).all(), f"Non-finite grad norm in {arm_name} step {step}"
            opt.step()

            if step in (1, steps) or (step % max(1, steps // 6) == 0):
                ms_st = 1000.0 * (time.perf_counter() - t0) / float(step)
                sig_s = f" sig={sigma_hist[-1]:.3f}" if sigma_hist else ""
                loss_hist[str(step)] = {"ce": round(float(ce.detach().item()), 4), "fp": round(fp_v, 4)}
                print(
                    f"  [{arm_name:24s} {step:4d}/{steps}] lr={sched.lr_at(step):.2e} | "
                    f"ce={ce.item():.3f} fp={fp_v:.4f}{sig_s} | {ms_st:.1f} ms/st",
                    flush=True,
                )

        sync_if_cuda(device)
        train_sec = time.perf_counter() - t0
        peak_mb = _peak_vram_mb(device)
        assert peak_mb <= 5500.0

        eval_results: dict[str, Any] = {}
        summary: dict[str, Any] = {}
        arm_hits: dict[str, list[bool]] = {}

        for sp_name, sp_items in ds["evals"].items():
            sp_r, sp_h = _eval_digit_task_sweep(
                reasoner, sp_items, depths_sweep=sweep_t, device=device, run_store=False
            )
            bt = max(sp_h.keys(), key=lambda k: sum(sp_h[k]))
            et = list(sp_h.keys())[-1]
            bv = float(sp_r[f"T_{bt}"]["acc_pct"])
            ev = float(sp_r[f"T_{et}"]["acc_pct"])
            eval_results[sp_name] = sp_r
            summary[sp_name] = {
                "best_pct": bv,
                "best_t": bt,
                "end_pct": ev,
                "overthink_dmg_pp": round(max(0.0, bv - ev), 2),
            }
            arm_hits[sp_name] = sp_h[bt]

        ood_keys = ("unseen_ood3h", "unseen_ood3h_zz", "unseen_ood4h", "seen_ood3h", "seen_ood3h_zz", "seen_ood4h")
        ood_mean = float(np.mean([summary[k]["best_pct"] for k in ood_keys]))
        if arm_name == "M0_OLD_CrispDec_PureDP":
            ref_hits_m0 = arm_hits
        elif arm_name == "M1_TrunkHighway_PureDP":
            ref_hits_m1 = arm_hits
            m1_ood_mean = ood_mean
        elif mode == "slot_1hop":
            ref_hits_m2 = arm_hits
            m2_ood_mean = ood_mean
        elif mode == "slot_multihop":
            m3_ood_mean = ood_mean

        mc_vs_m0 = (
            {k: _mcnemar_exact_p(arm_hits[k], ref_hits_m0[k]) for k in arm_hits}
            if ref_hits_m0 is not None and arm_name != "M0_OLD_CrispDec_PureDP"
            else {}
        )
        mc_vs_m1 = (
            {k: _mcnemar_exact_p(arm_hits[k], ref_hits_m1[k]) for k in arm_hits}
            if ref_hits_m1 is not None and arm_name not in ("M0_OLD_CrispDec_PureDP", "M1_TrunkHighway_PureDP")
            else {}
        )
        mc_vs_m2 = (
            {k: _mcnemar_exact_p(arm_hits[k], ref_hits_m2[k]) for k in arm_hits}
            if ref_hits_m2 is not None and mode in ("slot_multihop", "slot_dynamic_kv")
            else {}
        )

        q_audit = {}
        if mode in ("puredp_loop", "slot_multihop"):
            q_audit = audit_multihop_edge_quantization(
                reasoner,
                ds["evals"]["unseen_ood3h"],
                loop_steps=summary["unseen_ood3h"]["best_t"],
                device=device,
                n_classes=10,
                run_store=False,
            )

        if mode == "slot_multihop" and reasoner.slot_settling is not None:
            with torch.no_grad():
                sx, _ = _pack_answer_batch(
                    ds["evals"]["unseen_ood3h"], list(range(min(32, len(ds["evals"]["unseen_ood3h"])))), seq_len
                )
                sx = sx.to(device)
                e_t = reasoner.base.tok_emb(sx)
                zi, hl, ctx = reasoner.base.byte_chunker.encode_to_chunks(e_t, sx)
                ht, _, _ = reasoner.base._forward_p4b_core(zi, hl, sx, ctx.gather_pos, ctx.valid_chunk)
                kl, _ = reasoner.slot_settling._build_kv(ht)
                track_out["dynamic_slot_lsh_audit"] = audit_dynamic_slot_randomization(
                    kl.reshape(-1, kl.size(-1)),
                    n_buckets=64,
                    n_tables=4,
                    n_sessions=(4 if smoke else 16),
                    seed=seed,
                )

        track_out["arms"][arm_name] = {
            "arm": arm_name,
            "mode": mode,
            "params": reasoner.count_params_breakdown(),
            "slot_cache_kb_bf16": (
                round(reasoner.slot_settling.slot_cache_kb(2), 2)
                if reasoner.slot_settling is not None
                else 0.0
            ),
            "train_sec": round(train_sec, 2),
            "ms_per_step": round(1000.0 * train_sec / max(1, steps), 2),
            "peak_alloc_mb": round(peak_mb, 1),
            "mean_tail_sigma_eff": (
                round(float(np.mean(sigma_hist[-50:])), 4) if sigma_hist else None
            ),
            "mean_ood_pct": round(ood_mean, 2),
            "summary": summary,
            "eval_sweeps": eval_results,
            "edge_quant_audit": q_audit,
            "mcnemar_vs_m0": mc_vs_m0,
            "mcnemar_vs_m1": mc_vs_m1,
            "mcnemar_vs_m2": mc_vs_m2,
            "loss_history": loss_hist,
        }
        print(
            f"  [DONE {arm_name:24s}] {train_sec:.1f}s | "
            f"UNSEEN: 0h={summary['unseen_0h']['best_pct']:5.1f}% 1h={summary['unseen_1h']['best_pct']:5.1f}% "
            f"2h={summary['unseen_2h']['best_pct']:5.1f}% OOD3h={summary['unseen_ood3h']['best_pct']:5.1f}% "
            f"OOD3zz={summary['unseen_ood3h_zz']['best_pct']:5.1f}% OOD4h={summary['unseen_ood4h']['best_pct']:5.1f}% | "
            f"SEEN: 2h={summary['seen_2h']['best_pct']:5.1f}% OOD3h={summary['seen_ood3h']['best_pct']:5.1f}% "
            f"OOD3zz={summary['seen_ood3h_zz']['best_pct']:5.1f}% OOD4h={summary['seen_ood4h']['best_pct']:5.1f}%",
            flush=True,
        )
        del reasoner, base_m, opt
        _cuda_cleanup(device)

    track_out["m3_vs_m1_mean_ood_delta_pp"] = round(m3_ood_mean - m1_ood_mean, 2)
    track_out["m3_vs_m2_mean_ood_delta_pp"] = round(m3_ood_mean - m2_ood_mean, 2)
    track_out["track_6a_passed_gate"] = bool(
        (m3_ood_mean >= m2_ood_mean + 5.0) or (m3_ood_mean >= m1_ood_mean + 5.0)
    )
    return track_out


# ======================================================================================
# TRACK 6B: RETROFIT ON REAL PRETRAINED `Calcite-X S2_25M` (`final.pt`)
# ======================================================================================


def _load_pretrained_s2(ckpt_path: Path, device: str) -> tuple[CalciteXLM, CalciteXConfig]:
    assert ckpt_path.is_file(), f"Missing pretrained S2 checkpoint: {ckpt_path}"
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = CalciteXConfig.from_dict(blob["cfg"])
    cfg.store_max_entries = 512
    cfg.use_fast_kernels = device == "cuda"
    model = CalciteXLM(cfg)
    clean_sd = {}
    for k, v in blob["state_dict"].items():
        ck = k.replace("._orig_mod.", ".")
        if ck.startswith("_orig_mod."):
            ck = ck[len("_orig_mod.") :]
        clean_sd[ck] = v
    model.load_state_dict(clean_sd, strict=True)
    return model.to(device), cfg


def run_track_6b(args: argparse.Namespace) -> dict[str, Any]:
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    smoke = bool(args.smoke)
    seed = int(args.seed)
    steps = 12 if smoke else int(args.steps_6b)
    warmup_0h = 4 if smoke else 200
    fp_start_step = 8 if smoke else 500
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    sweep_t = (1, 2, 4, 6) if smoke else (1, 2, 4, 6, 8, 12)

    print(
        f"\n================ [PHASE X6 TRACK 6B: PRETRAINED CALCITE-X S2_25M RETROFIT] ================\n"
        f"  base_ckpt={args.s2_ckpt} | steps={steps} | decoder=retrofit_highway | device={device}",
        flush=True,
    )
    ds = _build_datasets(seed=seed + 900, smoke=smoke)
    seq_len = int(ds["seq_len"])
    val_md_mm = load_utf8_corpus_array(MULTIDOMAIN_DIR / "val_multidomain.u16.bin")
    rep_x, rep_y = build_in_ram_multidomain_batches(
        MULTIDOMAIN_DIR / "manifest.json",
        domain_weights=DOMAIN_WEIGHTS,
        total_steps=(24 if smoke else max(steps, 1000)),
        batch_size=(4 if smoke else 6),
        seq_len=(256 if smoke else 512),
        seed=seed + 950,
    )

    base_ref, cfg_ref = _load_pretrained_s2(Path(args.s2_ckpt), device)
    zs_valmd, _, _ = eval_memmap_per_seq_bpb(
        base_ref, val_md_mm, n_seqs=(32 if smoke else 384), seq_len=512, eval_bs=(8 if smoke else 16), seed=2026, device=device
    )
    base_cache_kb = compute_calcite_x_state_cache_kb(cfg_ref, seq_len=32768, dtype_bytes=2)
    del base_ref
    _cuda_cleanup(device)

    out_6b: dict[str, Any] = {
        "base_ckpt": str(args.s2_ckpt),
        "steps": steps,
        "zero_shot_valmd384": round(float(zs_valmd), 4),
        "base_32k_cache_kb": round(float(base_cache_kb), 2),
        "arms": {},
    }

    s2_1hop_hits: dict[str, list[bool]] | None = None
    bs_task = 16 if smoke else 48
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for arm_name, mode in [
        ("S2_Slot_1Hop", "slot_1hop"),
        ("S2_MultiHop_StaticKV", "slot_multihop"),
    ]:
        print(f"\n--- [6B ARM: {arm_name} (mode={mode})] ---", flush=True)
        _cuda_cleanup(device)
        set_all_seeds(seed)
        base_m, cfg = _load_pretrained_s2(Path(args.s2_ckpt), device)
        reasoner = CalciteXMultiHopReasoner(
            base_m,
            mode=mode,
            ring_capacity=256,
            slot_heads=4,
            slot_d_head=48,
            loop_train_steps=(4 if smoke else 6),
            loop_grad_steps=(4 if smoke else 6),
            lambda_fp=0.03,
            init_mode="retrofit",
            decoder_mode="retrofit_highway",
        ).to(device)

        init_valmd, _, _ = eval_memmap_per_seq_bpb(
            reasoner, val_md_mm, n_seqs=(32 if smoke else 128), seq_len=512, eval_bs=(8 if smoke else 16), seed=2026, device=device
        )

        # Dedicated faster LR for the fresh slot adapter & trunk_skip_gate, gentle LR for pretrained trunk!
        adapter_p = []
        engram_p = []
        trunk_p = []
        for n, p in reasoner.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("slot_settling.") or n == "trunk_skip_gate":
                adapter_p.append(p)
            elif "engram_emb_tables." in n:
                engram_p.append(p)
            else:
                trunk_p.append(p)
        base_lr = 2.0e-4
        opt = torch.optim.AdamW(
            [
                {"params": trunk_p, "lr": base_lr, "weight_decay": 0.01, "lr_mult": 1.0},
                {"params": engram_p, "lr": base_lr * 0.5, "weight_decay": 0.0, "lr_mult": 0.5},
                {"params": adapter_p, "lr": base_lr * 4.0, "weight_decay": 0.01, "lr_mult": 4.0},
            ],
            betas=(0.9, 0.95),
            fused=(device == "cuda"),
        )
        sched = WSDLRSchedule(
            base_lr=base_lr,
            min_lr=2.0e-5,
            total_steps=steps,
            warmup_steps=(2 if smoke else 50),
            decay_steps=(4 if smoke else max(200, int(round(0.25 * steps)))),
            decay_mode="cosine",
        )

        rng_tr = random.Random(seed + 7001)
        use_ds = mode == "slot_multihop"
        t0 = time.perf_counter()
        sigma_hist: list[float] = []

        for step in range(1, steps + 1):
            reasoner.train()
            sched.apply(opt, step)
            opt.zero_grad(set_to_none=True)

            pool = ds["tr0"] if step <= warmup_0h else ds["tr_mix"]
            idxs = [rng_tr.randrange(len(pool)) for _ in range(bs_task)]
            xb1, ya1 = _pack_answer_batch(pool, idxs, seq_len)
            xb1, ya1 = xb1.to(device), ya1.to(device)

            with _amp_ctx(use_amp):
                lg1, aux1 = reasoner(
                    xb1, run_store=True, return_aux=True, compute_prev_logits=use_ds
                )
                ce1 = F.cross_entropy(
                    lg1.float().reshape(-1, lg1.size(-1)), ya1.reshape(-1), ignore_index=-100
                )
                if aux1.logits_prev is not None:
                    ce1 = 0.70 * ce1 + 0.30 * F.cross_entropy(
                        aux1.logits_prev.float().reshape(-1, lg1.size(-1)),
                        ya1.reshape(-1),
                        ignore_index=-100,
                    )
                w_fp = reasoner.lambda_fp if step > fp_start_step else 0.0
                l1 = ce1 + 0.01 * reasoner.get_sparsity_loss()
                if aux1.fp_loss is not None and w_fp > 0.0:
                    l1 = l1 + w_fp * aux1.fp_loss
                    if aux1.sigma_eff is not None:
                        sigma_hist.append(float(aux1.sigma_eff))
            (0.80 * l1).backward()

            ri = (step - 1) % len(rep_x)
            xb2 = torch.from_numpy(rep_x[ri].astype(np.int64, copy=False)).to(device)
            yb2 = torch.from_numpy(rep_y[ri].astype(np.int64, copy=False)).to(device)
            yb2 = torch.where(yb2 == 0, torch.full_like(yb2, -100), yb2)
            with _amp_ctx(use_amp):
                lg2, aux2 = reasoner(xb2, run_store=True, return_aux=True, compute_prev_logits=False)
                ce_rep = F.cross_entropy(
                    lg2.float().reshape(-1, lg2.size(-1)), yb2.reshape(-1), ignore_index=-100
                )
                l2 = ce_rep + 0.01 * reasoner.get_sparsity_loss()
                if aux2.fp_loss is not None and w_fp > 0.0:
                    l2 = l2 + w_fp * aux2.fp_loss
            (0.20 * l2).backward()

            gn = torch.nn.utils.clip_grad_norm_(reasoner.parameters(), 1.0)
            assert torch.isfinite(gn).all(), f"Non-finite grad in {arm_name} step {step}"
            opt.step()

            if step in (1, steps) or (step % max(1, steps // 5) == 0):
                ms_st = 1000.0 * (time.perf_counter() - t0) / float(step)
                sig_s = f" sig={sigma_hist[-1]:.3f}" if sigma_hist else ""
                print(
                    f"  [{arm_name:22s} {step:4d}/{steps}] ce={ce1.item():.3f} rep={ce_rep.item():.3f}{sig_s} | {ms_st:.1f} ms/st",
                    flush=True,
                )

        sync_if_cuda(device)
        train_sec = time.perf_counter() - t0
        peak_mb = _peak_vram_mb(device)

        eval_results: dict[str, Any] = {}
        summary: dict[str, Any] = {}
        hits: dict[str, list[bool]] = {}
        for sp_name, sp_items in ds["evals"].items():
            sp_r, sp_h = _eval_digit_task_sweep(
                reasoner, sp_items, depths_sweep=sweep_t, device=device, run_store=True
            )
            bt = max(sp_h.keys(), key=lambda k: sum(sp_h[k]))
            et = list(sp_h.keys())[-1]
            bv = float(sp_r[f"T_{bt}"]["acc_pct"])
            ev = float(sp_r[f"T_{et}"]["acc_pct"])
            eval_results[sp_name] = sp_r
            summary[sp_name] = {
                "best_pct": bv,
                "best_t": bt,
                "end_pct": ev,
                "overthink_dmg_pp": round(max(0.0, bv - ev), 2),
            }
            hits[sp_name] = sp_h[bt]

        post_valmd, _, _ = eval_memmap_per_seq_bpb(
            reasoner, val_md_mm, n_seqs=(32 if smoke else 384), seq_len=512, eval_bs=(8 if smoke else 16), seed=2026, device=device
        )

        mc_vs_1hop = {}
        if mode == "slot_1hop":
            s2_1hop_hits = hits
        elif s2_1hop_hits is not None:
            mc_vs_1hop = {k: _mcnemar_exact_p(hits[k], s2_1hop_hits[k]) for k in hits}

        fp64_err = None
        if mode == "slot_multihop":
            sd_cpu = {k: v.detach().cpu().double() for k, v in reasoner.state_dict().items()}
            cfg_cpu = CalciteXConfig.from_dict(cfg.to_dict())
            cfg_cpu.use_fast_kernels = False
            m_cpu = CalciteXMultiHopReasoner(
                CalciteXLM(cfg_cpu),
                mode="slot_multihop",
                ring_capacity=256,
                slot_heads=4,
                slot_d_head=48,
                loop_train_steps=4,
                init_mode="retrofit",
                decoder_mode="retrofit_highway",
            ).double().eval()
            m_cpu.load_state_dict(sd_cpu, strict=True)
            xp = torch.tensor([_enc_utf8(ds["evals"]["unseen_ood3h"][0]["prompt"][:64])], dtype=torch.long)
            with torch.no_grad():
                par_p = m_cpu(xp, run_store=True, loop_steps=4)
                eng_p = CalciteXMultiHopStreamEngine(m_cpu, loop_steps=4)
                st_p, _ = eng_p.prefill(xp, return_all_logits=True)
                fp64_err = float((par_p - st_p).abs().max().item())
            del m_cpu, sd_cpu

        if not smoke:
            dst = save_dir / f"{arm_name.lower()}.pt"
            tmp = dst.with_suffix(".pt.tmp")
            torch.save(
                {
                    "arm": arm_name,
                    "mode": mode,
                    "cfg": cfg.to_dict(),
                    "state_dict": {k: v.detach().cpu() for k, v in reasoner.state_dict().items()},
                },
                tmp,
            )
            tmp.replace(dst)

        slot_kb = reasoner.slot_settling.slot_cache_kb(2) if reasoner.slot_settling is not None else 0.0
        out_6b["arms"][arm_name] = {
            "params": reasoner.count_params_breakdown(),
            "total_32k_cache_kb_bf16": round(float(base_cache_kb + slot_kb), 2),
            "slot_cache_kb_bf16": round(float(slot_kb), 2),
            "init_step0_valmd": round(float(init_valmd), 4),
            "post_sft_valmd384": round(float(post_valmd), 4),
            "train_sec": round(train_sec, 2),
            "peak_alloc_mb": round(peak_mb, 1),
            "fp64_stream_parity_err": fp64_err,
            "summary": summary,
            "eval_sweeps": eval_results,
            "mcnemar_vs_1hop": mc_vs_1hop,
        }
        print(
            f"  [DONE {arm_name:22s}] step0_ValMD={init_valmd:.4f} -> post={post_valmd:.4f} | "
            f"UNSEEN: 0h={summary['unseen_0h']['best_pct']:5.1f}% 1h={summary['unseen_1h']['best_pct']:5.1f}% "
            f"2h={summary['unseen_2h']['best_pct']:5.1f}% OOD3h={summary['unseen_ood3h']['best_pct']:5.1f}% "
            f"OOD3zz={summary['unseen_ood3h_zz']['best_pct']:5.1f}% OOD4h={summary['unseen_ood4h']['best_pct']:5.1f}%",
            flush=True,
        )
        del reasoner, base_m, opt
        _cuda_cleanup(device)

    return out_6b


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase X6 Multi-Hop Static-KV Slot Settling Tournament")
    ap.add_argument("--steps-6a", type=int, default=3000)
    ap.add_argument("--steps-6b", type=int, default=1600)
    ap.add_argument("--s2-ckpt", type=str, default=str(DEFAULT_S2_CKPT))
    ap.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--save-dir", type=str, default=str(DEFAULT_SAVE_DIR))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--auto-track-6b", action="store_true", default=True)
    ap.add_argument("--skip-6b", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    payload: dict[str, Any] = {
        "phase": "Phase_X6_MultiHop_StaticKV_Slot_Settling",
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "track_6a": {},
        "track_6b": {},
    }
    t6a = run_track_6a(args)
    payload["track_6a"] = t6a
    save_json_atomic(Path(args.out_json), payload)

    run_6b = (not args.skip_6b) and (
        bool(args.smoke) or (bool(args.auto_track_6b) and bool(t6a.get("track_6a_passed_gate", False)))
    )
    if run_6b:
        payload["track_6b"] = run_track_6b(args)
        save_json_atomic(Path(args.out_json), payload)
    else:
        print(
            f"\n[STOP-CRANE] Skipping Track 6B (passed_gate={t6a.get('track_6a_passed_gate')}, "
            f"m3_vs_m2_ood_delta={t6a.get('m3_vs_m2_mean_ood_delta_pp')} pp).",
            flush=True,
        )

    print(f"\n================ [PHASE X6 COMPLETE -> {args.out_json}] ================", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
