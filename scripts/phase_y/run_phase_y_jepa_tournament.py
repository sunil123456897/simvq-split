"""
Phase Y (`Calcite-JEPA`) — Paired Latent JEPA / STP + SIGReg Tournament on `Calcite v7-Minimal`
(`scripts/phase_y/run_phase_y_jepa_tournament.py`).

Tests Yann LeCun & Randall Balestriero's 2025–2026 latent-space predictive objectives directly
on `Calcite v7-Minimal`'s continuous chunk-level trunk (`z_bar`) with ZERO edits to `calcite_v7/`
and ZERO inference overhead (`0` extra params, `0 B` RAM, 100% compatible with `S-Infer v2` & `2-bit LUT`):
  - `Y0_V7_CE_Control`: Exact `Calcite v7 R4_PureDP_PtrV6` (`CE + sparsity` only, paired control).
  - `Y1_ChunkJEPA_SIGReg`: Multi-horizon `Chunk-JEPA` (`k in {1,2,4}` chunks) + `LeJEPA` Epps-Pulley `SIGReg`.
  - `Y2_STP_Geodesic_SIGReg`: `Semantic Tube Prediction` geodesic smoothness (`d in {1,2,4}`) + `SIGReg`.
  - `Y3_ChunkJEPA_EMA`: Classical stop-grad EMA-target `Chunk-JEPA` control (`tau=0.996`).

Evaluates BOTH surface LM (`Val`, `OW6`, `L2K/L8K/L32K`) AND semantic/representation quality
(`4-shot ICL`, external zero-shot `ARC-Easy`, `PIQA`, `HellaSwag`, `LAMBADA acc + word_ppl`,
plus held-out `z_bar` `eRank`, `SIGReg`, `OW6 5-fold Linear Probe`, and `Horizon-k4 Ridge Cos`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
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
    BatchPrefetcher,
    ByteBPETokenizer,
    build_eval_bundles,
    ensure_phase_k_corpus,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_val_memmap_bpb,
    eval_zero_shot_icl,
    has_usable_cuda,
    load_utf8_corpus_array,
    sample_memmap_batch,
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_v7 import (  # noqa: E402
    CalciteV7Config,
    CalciteV7LM,
    build_calcite_v7_r4_config,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_q.run_phase_q_stage1_unified_core import (  # noqa: E402
    _batch_digest,
    _check_v5_utf8_zero_mid_cuts,
)
from scripts.phase_q.run_phase_q_stage3_tournament import (  # noqa: E402
    TIER_SPECS,
    _expected_digests,
    _get_rope_32k_kb,
)
from scripts.phase_r.compile_v7 import (  # noqa: E402
    compile_v7_modules,
    recommended_sorted_splits,
    sort_batch_by_spacebyte_chunks,
    unwrap_compiled_state_dict,
)
from scripts.phase_r.eval_phase_t_external import (  # noqa: E402
    _load_external_tasks,
    eval_lambada,
    eval_mc_task,
)
from scripts.phase_r.run_phase_r3_denseptr_v5 import (  # noqa: E402
    EXPECTED_3A_LAST,
    EXPECTED_3A_STEP1,
    _eval_long_context_safe,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import (  # noqa: E402
    V7_SPARSITY_WEIGHT,
    save_v7_checkpoint,
)
from scripts.phase_y.jepa_v7 import (  # noqa: E402
    CalciteV7JEPAHead,
    capture_v7_chunk_latents,
    eval_v7_representation_probes,
)

PHASE_Y_OUT_DIR = ROOT_DIR / "benchmarks" / "phase_y_jepa"

# (arm_tag, arm_key, jepa_mode, lambda_aux, sigreg_weight)
ARM_SPECS: tuple[tuple[str, str, str, float, float], ...] = (
    ("y0_ce_control", "Y0_V7_CE_Control", "none", 0.0, 0.0),
    ("y1_chunk_jepa_sigreg", "Y1_ChunkJEPA_SIGReg", "chunk_jepa_sigreg", 0.10, 0.05),
    ("y2_stp_geodesic_sigreg", "Y2_STP_Geodesic_SIGReg", "stp_geodesic_sigreg", 0.05, 0.05),
    ("y3_chunk_jepa_ema", "Y3_ChunkJEPA_EMA", "chunk_jepa_ema", 0.10, 0.0),
    ("y4_jepa_ema_stp_dsig", "Y4_JEPA_EMA_STP_DirectSIG", "jepa_ema_stp_direct_sigreg", 0.10, 0.05),
)


def _halve_splits(splits: tuple[int, ...]) -> tuple[int, ...]:
    out: list[int] = []
    for sz in splits:
        if sz <= 2:
            out.append(sz)
        else:
            a = sz // 2
            out.append(a)
            out.append(sz - a)
    return tuple(out)


def _make_v7_eval_copy(
    sd_cpu: dict[str, torch.Tensor],
    tier_name: str,
    *,
    store_max_entries: int | None,
    device: str,
    smoke: bool,
) -> tuple[CalciteV7LM, CalciteV7Config]:
    cfg_c = build_calcite_v7_r4_config(
        "r4_puredp_ptrv6",
        tier_name=tier_name,
        store_max_entries=store_max_entries,
        n_h=4,
        smoke=smoke,
    )
    cm = CalciteV7LM(cfg_c).to(device)
    cm.load_state_dict(sd_cpu, strict=True)
    cm.eval()
    return cm, cfg_c


def _train_jepa_arm(
    arm_tag: str,
    arm_key: str,
    jepa_mode: str,
    lambda_aux: float,
    sigreg_weight: float,
    tier_name: str,
    *,
    train_mm: np.ndarray,
    device: str,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    batch_size: int,
    seq_len: int,
    seed: int,
    smoke: bool,
    no_compile: bool,
) -> tuple[CalciteV7LM, CalciteV7Config, dict[str, Any], list[str]]:
    spec = TIER_SPECS[tier_name]
    print(
        f"\n==================== [PHASE Y {tier_name}: {arm_key} ({jepa_mode}, lam={lambda_aux})] ====================",
        flush=True,
    )
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    set_all_seeds(seed)
    cfg = build_calcite_v7_r4_config(
        "r4_puredp_ptrv6",
        tier_name=tier_name,
        store_max_entries=None,
        n_h=4,
        smoke=smoke,
    )
    model = CalciteV7LM(cfg).to(device)
    d_jepa = 64 if smoke else (128 if tier_name == "S1_5M" else 192)
    jepa_head = CalciteV7JEPAHead(
        cfg.d_model,
        mode=jepa_mode,
        d_jepa=d_jepa,
        horizons=(1, 2, 4),
        lambda_aux=lambda_aux,
        sigreg_weight=sigreg_weight,
        num_slices=64 if smoke else 256,
        ema_decay=0.996,
    ).to(device)

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_jepa_params = int(sum(p.numel() for p in jepa_head.parameters() if p.requires_grad))

    utf8_chk = _check_v5_utf8_zero_mid_cuts(model, device)
    assert utf8_chk["zero_mid_utf8_cuts"], f"[{arm_key}] Mid-UTF8 cuts: {utf8_chk}"

    # Gate-2 probe (100% live finite Step-0 grads across model + jepa_head)
    probe_bs = min(4 if tier_name == "S2_25M" else 8, batch_size)
    rng_probe = np.random.default_rng(seed + 999)
    xb_p, yb_p = sample_memmap_batch(train_mm, probe_bs, seq_len, rng_probe, device)
    yb_p = torch.where(yb_p == 0, torch.full_like(yb_p, -100), yb_p)

    model.train()
    jepa_head.train()
    model.zero_grad(set_to_none=True)
    jepa_head.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
        with capture_v7_chunk_latents(model) as cap:
            lg_p = model(xb_p)
        ce_p = F.cross_entropy(
            lg_p.float().reshape(-1, lg_p.size(-1)), yb_p.reshape(-1), ignore_index=-100
        )
        zb_p, vc_p = cap["z_bar"], cap["valid_chunk"]
        assert zb_p is not None and vc_p is not None
        aux_p, aux_m0 = jepa_head(zb_p, vc_p)
        loss_p = ce_p + V7_SPARSITY_WEIGHT * model.get_sparsity_loss() + aux_p
    loss_p.backward()

    dead = []
    tot_t = 0
    for nm, p in list(model.named_parameters()) + list(jepa_head.named_parameters()):
        if not p.requires_grad:
            continue
        tot_t += 1
        if p.grad is None or (not torch.isfinite(p.grad).all()) or float(p.grad.abs().max().item()) == 0.0:
            dead.append(nm)
    model.zero_grad(set_to_none=True)
    jepa_head.zero_grad(set_to_none=True)
    print(
        f"  [Gate-2 {arm_key}] v7_params={n_params:,} (+{n_jepa_params:,} train-only JEPA) | "
        f"init_ce={ce_p.item():.4f} | aux0={aux_m0} | live_grads={tot_t - len(dead)}/{tot_t}",
        flush=True,
    )
    assert not dead, f"Gate-2 failed on {arm_key}: dead={dead[:10]}"

    # Reset model & jepa_head cleanly after Gate-2 probe with identical seed
    set_all_seeds(seed)
    model = CalciteV7LM(cfg).to(device)
    jepa_head = CalciteV7JEPAHead(
        cfg.d_model,
        mode=jepa_mode,
        d_jepa=d_jepa,
        horizons=(1, 2, 4),
        lambda_aux=lambda_aux,
        sigreg_weight=sigreg_weight,
        num_slices=64 if smoke else 256,
        ema_decay=0.996,
    ).to(device)

    opt = MuonAdamWHybrid(
        model,
        base_lr=spec.base_lr,
        muon_lr_mult=spec.muon_lr_mult,
        weight_decay=spec.weight_decay,
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="quintic5",
    )
    jepa_trainable = [p for p in jepa_head.parameters() if p.requires_grad]
    opt_jepa = (
        torch.optim.AdamW(
            jepa_trainable,
            lr=spec.base_lr,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=(device == "cuda" and torch.cuda.is_available()),
        )
        if jepa_trainable
        else None
    )
    sched = WSDLRSchedule(
        base_lr=spec.base_lr,
        min_lr=spec.min_lr,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    use_compile = (device == "cuda") and (not smoke) and (not no_compile)
    if use_compile:
        compile_v7_modules(model, compile_dp=True, compile_chunker=True, compile_store_head=True)

    splits = recommended_sorted_splits(tier_name, run_store=True, batch_size=batch_size)
    if sum(splits) != batch_size:
        splits = (batch_size,)

    batch_digests: list[str] = []
    rng_data = np.random.default_rng(seed + 1000)

    def _sample_next():
        xb_c, yb_c = sample_memmap_batch(train_mm, batch_size, seq_len, rng_data, "cpu")
        yb_c = torch.where(yb_c == 0, torch.full_like(yb_c, -100), yb_c)
        batch_digests.append(_batch_digest(xb_c))
        return xb_c, yb_c

    warmup_measure_steps = 4 if use_compile else 2
    chunk_span = 2 if smoke else 25
    t_train0 = time.perf_counter()
    t_steady0: float | None = None
    steady_steps = 0
    chunk_ms: list[float] = []
    chunk_t0: float | None = None
    chunk_cnt = 0
    gpu_step1_digest = ""
    gpu_last_digest = ""
    ce_history: dict[int, float] = {}
    aux_history: dict[int, dict[str, float]] = {}
    grad_norms: dict[int, float] = {}

    with BatchPrefetcher(
        _sample_next,
        device=device,
        total_steps=total_steps,
        prefetch_depth=4,
        enabled=(total_steps >= 4),
    ) as pf:
        for step in range(1, total_steps + 1):
            if step == warmup_measure_steps + 1:
                sync_if_cuda(device)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                t_steady0 = time.perf_counter()
                chunk_t0 = t_steady0
                chunk_cnt = 0

            model.train()
            jepa_head.train()
            sched.apply(opt, step)
            if opt_jepa is not None:
                lr_now = sched.lr_at(step)
                for pg in opt_jepa.param_groups:
                    pg["lr"] = lr_now

            xb_f, yb_f = pf.next_batch()
            if step == 1:
                gpu_step1_digest = _batch_digest(xb_f)
            if step == total_steps:
                gpu_last_digest = _batch_digest(xb_f)

            xb_s, yb_s = sort_batch_by_spacebyte_chunks(
                xb_f, yb_f, max_span=int(cfg.max_utf8_bytes), pad_token_id=int(cfg.pad_token_id)
            )
            total_valid_toks = float((yb_s != -100).sum().clamp(min=1).item())
            last_aux_m: dict[str, float] = {}

            while True:
                opt.zero_grad(set_to_none=True)
                if opt_jepa is not None:
                    opt_jepa.zero_grad(set_to_none=True)
                ce_acc_t: torch.Tensor | None = None
                try:
                    pos = 0
                    for sz in splits:
                        xb = xb_s[pos : pos + sz]
                        yb = yb_s[pos : pos + sz]
                        pos += sz
                        mb_toks = float((yb != -100).sum().clamp(min=1).item())
                        w_mb = mb_toks / total_valid_toks
                        with torch.amp.autocast(
                            device_type=device, dtype=torch.bfloat16, enabled=use_amp
                        ):
                            if jepa_mode != "none":
                                with capture_v7_chunk_latents(model) as cap:
                                    lg = model(xb)
                            else:
                                lg = model(xb)
                                cap = {"z_bar": None, "valid_chunk": None}
                            ce = F.cross_entropy(
                                lg.float().reshape(-1, lg.size(-1)),
                                yb.reshape(-1),
                                ignore_index=-100,
                            )
                            sp_loss = V7_SPARSITY_WEIGHT * model.get_sparsity_loss()
                            if jepa_mode != "none":
                                zb, vc = cap["z_bar"], cap["valid_chunk"]
                                assert zb is not None and vc is not None
                                aux_l, last_aux_m = jepa_head(zb, vc)
                            else:
                                aux_l = ce.new_zeros((), dtype=torch.float32)
                            loss = (ce + sp_loss + aux_l) * w_mb
                        loss.backward()
                        ce_w = ce.detach() * w_mb
                        ce_acc_t = ce_w if ce_acc_t is None else (ce_acc_t + ce_w)
                    break
                except torch.cuda.OutOfMemoryError:
                    if max(splits) <= 2:
                        raise
                    splits = _halve_splits(splits)
                    opt.zero_grad(set_to_none=True)
                    if opt_jepa is not None:
                        opt_jepa.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()

            gn_t = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
            assert torch.isfinite(gn_t).all(), f"[{arm_key}] Non-finite grad norm at step {step}"
            opt.step()
            if opt_jepa is not None:
                torch.nn.utils.clip_grad_norm_(jepa_trainable, 1.0)
                opt_jepa.step()
                jepa_head.update_ema()

            if t_steady0 is not None:
                steady_steps += 1
                chunk_cnt += 1
                if chunk_cnt >= chunk_span and chunk_t0 is not None:
                    sync_if_cuda(device)
                    now_c = time.perf_counter()
                    chunk_ms.append(1000.0 * (now_c - chunk_t0) / float(chunk_cnt))
                    chunk_t0 = now_c
                    chunk_cnt = 0

            if step in (1, total_steps) or (step % max(1, total_steps // 4) == 0):
                ce_v = float(ce_acc_t.item()) if ce_acc_t is not None else 0.0
                gn_v = float(gn_t.item())
                ce_history[step] = round(ce_v, 4)
                grad_norms[step] = round(gn_v, 3)
                aux_history[step] = {k: round(v, 4) for k, v in last_aux_m.items()}
                aux_s = " ".join(f"{k}={v:.3f}" for k, v in last_aux_m.items())
                print(
                    f"  [{arm_key:23s}] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | gn={gn_v:6.3f} | {aux_s} | elapsed={time.perf_counter()-t_train0:5.1f}s",
                    flush=True,
                )

    sync_if_cuda(device)
    total_train_s = time.perf_counter() - t_train0
    raw_steady_ms = (
        1000.0 * (time.perf_counter() - t_steady0) / float(steady_steps)
        if (t_steady0 is not None and steady_steps > 0)
        else (1000.0 * total_train_s / float(max(1, total_steps)))
    )
    steady_ms = float(np.median(chunk_ms)) if chunk_ms else raw_steady_ms
    peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else 0.0
    )

    assert gpu_step1_digest == batch_digests[0], f"{arm_key} step-1 batch digest mismatch!"
    assert gpu_last_digest == batch_digests[-1], f"{arm_key} final batch digest mismatch!"

    train_info = {
        "arm": arm_key,
        "arm_tag": arm_tag,
        "jepa_mode": jepa_mode,
        "lambda_aux": float(lambda_aux),
        "sigreg_weight": float(sigreg_weight),
        "tier": tier_name,
        "v7_params_total": n_params,
        "jepa_train_only_params": n_jepa_params,
        "steps": int(total_steps),
        "batch_size": batch_size,
        "splits_final": list(splits),
        "seq_len": seq_len,
        "total_train_s": round(total_train_s, 2),
        "steady_ms_per_step": round(steady_ms, 2),
        "peak_alloc_mb": peak_alloc_mb,
        "ce_history": ce_history,
        "aux_history": aux_history,
        "grad_norms": grad_norms,
        "step1_digest": batch_digests[0],
        "last_digest": batch_digests[-1],
    }
    return model, cfg, train_info, batch_digests


def _eval_jepa_arm(
    arm_key: str,
    tier_name: str,
    model: CalciteV7LM,
    train_meta: dict[str, Any],
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    ext_tasks: dict[str, Any] | None,
    device: str,
    seq_len: int,
    smoke: bool,
) -> dict[str, Any]:
    spec = TIER_SPECS[tier_name]
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    model.eval()

    # Constant 384-seq Val slice (`24x16` on S1_5M, `48x8` on S2_25M) + 2*sigma
    if smoke:
        n_val_b, bs_val = 4, 4
    elif tier_name == "S1_5M":
        n_val_b, bs_val = 32, 16
    else:
        n_val_b, bs_val = 48, 8
    val_bpb = eval_val_memmap_bpb(
        model, val_mm, seq_len, n_batches=n_val_b, batch_size=bs_val, device=device
    )
    rng_cal = np.random.default_rng(77777)
    bpb_samples: list[float] = []
    with torch.inference_mode():
        for _ in range(n_val_b):
            xb_v, yb_v = sample_memmap_batch(val_mm, bs_val, seq_len, rng_cal, device)
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                lg_v = model(xb_v)
            ce_v = float(
                F.cross_entropy(
                    lg_v.float().reshape(-1, lg_v.size(-1)), yb_v.reshape(-1), ignore_index=0
                ).item()
            )
            bpb_samples.append(ce_v / math.log(2.0))
    arr_b = np.asarray(bpb_samples, dtype=np.float64)
    sem = float(arr_b.std(ddof=1) / math.sqrt(len(arr_b))) if len(arr_b) > 1 else 0.0

    extrap = eval_length_extrapolation_bpb(
        model,
        val_mm,
        device=device,
        l_in=seq_len,
        l_ood=512 if smoke else 2048,
        n_batches=2 if smoke else (8 if tier_name == "S1_5M" else 12),
        batch_size_ood=2 if smoke else (6 if tier_name == "S1_5M" else 4),
        reuse_l_in_bpb=val_bpb,
    )
    ow6 = eval_openweb_6domains_any_byte_lm(
        model, eval_wins, device=device, batch_size=8 if smoke else spec.ow6_eval_bs
    )
    assert float(ow6["max_mid_utf8_split_pct"]) == 0.0

    long_ctx = _eval_long_context_safe(
        model, val_mm, device=device, lengths=(256, 512) if smoke else (2048, 8192, 32768)
    )
    icl_res = eval_zero_shot_icl(model, device=device, n_samples=4 if smoke else 24, k_shots=4)

    # Representation geometry & anti-collapse oracle on frozen `z_bar`
    rep_probes = eval_v7_representation_probes(
        model, val_mm, eval_wins, device=device, seq_len=seq_len, smoke=smoke
    )

    # External zero-shot semantic benchmarks (`ARC-Easy`, `PIQA`, `HellaSwag`, `LAMBADA`)
    ext_out: dict[str, Any] = {}
    if ext_tasks:
        mc_bs = 12 if tier_name == "S2_25M" else 24
        for tname in ("ARC-Easy", "PIQA", "HellaSwag"):
            if tname in ext_tasks:
                repo, sp, n_tot, items = ext_tasks[tname]
                ext_out[tname] = eval_mc_task(
                    model,
                    items,
                    task_name=tname,
                    hf_repo=repo,
                    split=sp,
                    n_total=n_tot,
                    device=device,
                    batch_size=mc_bs,
                    run_store=True,
                )
        if "LAMBADA" in ext_tasks:
            repo, sp, n_tot, pairs = ext_tasks["LAMBADA"]
            ext_out["LAMBADA"] = eval_lambada(
                model,
                pairs,
                hf_repo=repo,
                split=sp,
                n_total=n_tot,
                device=device,
                batch_size=mc_bs,
            )

    if device == "cuda":
        torch.cuda.empty_cache()

    l8k = (long_ctx.get("L_8192") or {}).get("bpb")
    l32k = (long_ctx.get("L_32768") or {}).get("bpb")
    lb = ext_out.get("LAMBADA") or {}
    ae = ext_out.get("ARC-Easy") or {}
    pq = ext_out.get("PIQA") or {}
    print(
        f"  [EVAL {arm_key:23s}] Val={val_bpb:.4f} (±{2*sem:.4f}) OW6={ow6['mean_openweb_bpb']:.4f} "
        f"L8K={l8k} L32K={l32k} | ICL={icl_res['mean_target_bpb']}BPB ({icl_res['mean_byte_acc_pct']}%) | "
        f"eRank={rep_probes['erank_ratio']:.3f} OW6_Probe={rep_probes['ow6_linear_probe_acc_pct']:.1f}% "
        f"H4_cos={rep_probes['horizon_k4_ridge_cos']:.3f} | "
        f"ARC-E={ae.get('acc_norm_pct')} PIQA={pq.get('acc_norm_pct')} "
        f"LAMB_ppl={lb.get('word_ppl')} ({lb.get('exact_match_pct')}%)",
        flush=True,
    )
    return {
        "arm": arm_key,
        "train": train_meta,
        "eval": {
            "val_bpb": val_bpb,
            "val_eval_shape": f"{n_val_b}x{bs_val}",
            "two_sigma_bpb": round(2.0 * sem, 5),
            "val_bpb_samples": [round(float(x), 5) for x in bpb_samples],
            "extrap": extrap,
            "openweb_6": ow6,
            "long_context": long_ctx,
            "zero_shot_icl": icl_res,
            "representation_probes": rep_probes,
            "external_zeroshot": ext_out,
        },
    }


def _print_scoreboard(payload: dict[str, Any]) -> None:
    arms = payload.get("arms") or {}
    if not arms:
        return
    print("\n=== PHASE Y CALCITE-JEPA SCOREBOARD ===", flush=True)
    print(
        f"{'Arm':24s} | {'Val':>6s} | {'OW6':>6s} | {'L32K':>6s} | {'ICL':>6s} | "
        f"{'eRank':>5s} | {'Probe':>5s} | {'H4cos':>5s} | {'ARC-E':>5s} | {'PIQA':>5s} | {'LAMB_ppl':>9s} | {'ms/st':>6s}",
        flush=True,
    )
    for ak, av in arms.items():
        ev = av["eval"]
        rp = ev.get("representation_probes") or {}
        ex = ev.get("external_zeroshot") or {}
        l32 = (ev.get("long_context") or {}).get("L_32768", {}).get("bpb", float("nan"))
        ae = (ex.get("ARC-Easy") or {}).get("acc_norm_pct", float("nan"))
        pq = (ex.get("PIQA") or {}).get("acc_norm_pct", float("nan"))
        lp = (ex.get("LAMBADA") or {}).get("word_ppl", float("nan"))
        print(
            f"{ak:24s} | {ev['val_bpb']:6.4f} | {ev['openweb_6']['mean_openweb_bpb']:6.4f} | "
            f"{l32:6.4f} | {ev['zero_shot_icl']['mean_target_bpb']:6.4f} | "
            f"{rp.get('erank_ratio', 0.0):5.3f} | {rp.get('ow6_linear_probe_acc_pct', 0.0):5.1f} | "
            f"{rp.get('horizon_k4_ridge_cos', 0.0):5.3f} | {ae:5.1f} | {pq:5.1f} | "
            f"{lp:9.1f} | {av['train']['steady_ms_per_step']:6.1f}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Y: Calcite-JEPA (Chunk-JEPA + SIGReg & STP)")
    ap.add_argument("--tier", type=str, default="S1_5M", choices=("S1_5M", "S2_25M"))
    ap.add_argument("--arms", type=str, default="all", help="Comma-separated arm tags/keys or `all`")
    ap.add_argument("--steps-lm", type=int, default=800)
    ap.add_argument("--warmup-steps", type=int, default=40)
    ap.add_argument("--decay-steps", type=int, default=250)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--ext-max-n", type=int, default=300, help="Max items per external zero-shot task (0 = skip)")
    ap.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data_cache")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    device = "cuda" if has_usable_cuda() else "cpu"
    tier_name = str(args.tier)
    tier_l = tier_name.lower()
    spec = TIER_SPECS[tier_name]
    PHASE_Y_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.out:
        out_path = Path(args.out)
    else:
        prefix = "smoke_" if args.smoke else ""
        out_path = PHASE_Y_OUT_DIR / f"{prefix}phase_y_{tier_l}_jepa_tournament.json"

    if args.arms == "all":
        selected_arms = list(ARM_SPECS)
    else:
        wanted = {s.strip().lower() for s in args.arms.split(",") if s.strip()}
        selected_arms = [a for a in ARM_SPECS if a[0] in wanted or a[1].lower() in wanted]
        if not selected_arms:
            raise ValueError(f"No matching arms for --arms={args.arms!r}")

    tok = ByteBPETokenizer(merges=[])
    train_bin, val_bin = ensure_phase_k_corpus(args.data_dir)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)
    rope_32k_kb = float(_get_rope_32k_kb(spec, args.smoke))

    seq_eval_ow = 128 if args.smoke else 512
    _tr_s, eval_wins, _, _, _ = build_eval_bundles(ROOT_DIR, tok, n_eval=16 if args.smoke else 64, seq_len=seq_eval_ow)

    ext_tasks: dict[str, Any] | None = None
    if int(args.ext_max_n) > 0:
        ext_n = 12 if args.smoke else int(args.ext_max_n)
        try:
            print(f"[Phase Y] Loading external zero-shot benchmarks (max_n={ext_n})...", flush=True)
            ext_tasks = _load_external_tasks(max_per_task=ext_n, seed=int(args.seed))
        except Exception as exc:
            print(f"[Phase Y] Warning: external tasks unavailable ({exc}); continuing with internal + probes.", flush=True)
            ext_tasks = None

    steps_lm = 8 if args.smoke else int(args.steps_lm)
    seq_len = 128 if args.smoke else 512
    warmup = 2 if args.smoke else int(args.warmup_steps)
    decay = 3 if args.smoke else int(args.decay_steps)
    batch_size = 8 if args.smoke else 64

    exp_d1, exp_d_last = _expected_digests(
        track="lm",
        train_mm=train_mm,
        total_steps=steps_lm,
        batch_size=batch_size,
        seq_len=seq_len,
        seed=int(args.seed),
        tok=tok,
        tr_docs=[],
        tr_sents=[],
        train_wins={},
    )
    if (not args.smoke) and steps_lm == 800 and int(args.seed) == 2026:
        assert exp_d1 == EXPECTED_3A_STEP1, f"3A step1 {exp_d1} != {EXPECTED_3A_STEP1}"
        assert exp_d_last == EXPECTED_3A_LAST, f"3A last {exp_d_last} != {EXPECTED_3A_LAST}"

    payload: dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if (args.resume and out_path.exists())
        else {
            "phase": "Phase Y — Calcite-JEPA (Chunk-JEPA + SIGReg & STP)",
            "tier": tier_name,
            "device": device,
            "smoke": bool(args.smoke),
            "seed": int(args.seed),
            "steps_lm": steps_lm,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "rope_32k_kv_kb": rope_32k_kb,
            "expected_step1_digest": exp_d1,
            "expected_last_digest": exp_d_last,
            "arms": {},
        }
    )
    arms_out: dict[str, Any] = dict(payload.get("arms") or {})

    for arm_tag, arm_key, jepa_mode, lam_aux, sig_w in selected_arms:
        if args.resume and arm_key in arms_out:
            tr_s = arms_out[arm_key].get("train") or {}
            assert tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last
            print(f"\n[Resume Phase Y] Skipping finished `{arm_key}`.", flush=True)
            continue

        model, _cfg_tr, train_meta, digests = _train_jepa_arm(
            arm_tag,
            arm_key,
            jepa_mode,
            lam_aux,
            sig_w,
            tier_name,
            train_mm=train_mm,
            device=device,
            total_steps=steps_lm,
            warmup_steps=warmup,
            decay_steps=decay,
            batch_size=batch_size,
            seq_len=seq_len,
            seed=int(args.seed),
            smoke=bool(args.smoke),
            no_compile=bool(args.no_compile),
        )
        assert digests[0] == exp_d1 and digests[-1] == exp_d_last
        sd_cpu = unwrap_compiled_state_dict(model)
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        ring_m, _ring_cfg = _make_v7_eval_copy(
            sd_cpu,
            tier_name,
            store_max_entries=512,
            device=device,
            smoke=bool(args.smoke),
        )
        if not args.smoke:
            ckpt_p = PHASE_Y_OUT_DIR / f"phase_y_{tier_l}_{arm_tag}.pt"
            save_v7_checkpoint(
                ckpt_p,
                ring_m,
                meta={
                    "tier": tier_name,
                    "arm_tag": arm_tag,
                    "jepa_mode": jepa_mode,
                    "seed": int(args.seed),
                    "train_meta": train_meta,
                },
            )

        arms_out[arm_key] = _eval_jepa_arm(
            arm_key,
            tier_name,
            ring_m,
            train_meta,
            val_mm,
            eval_wins,
            ext_tasks,
            device,
            seq_len,
            bool(args.smoke),
        )
        del ring_m, sd_cpu
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        payload["arms"] = arms_out
        save_json_atomic(out_path, payload)

    _print_scoreboard(payload)
    print(f"\n[Phase Y] Saved tournament report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
