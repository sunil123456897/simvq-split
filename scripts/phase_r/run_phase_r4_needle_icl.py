"""
Phase R-4 (`Calcite v7`) — Closing `ParaphrasedNeedle` / `OV` / `L8192` & `4-Shot ICL` Gaps
(`scripts/phase_r/run_phase_r4_needle_icl.py`).

Paired 2-arm ablation on bit-identical Track 3A (800 steps) & Track 3B (1200 steps) batches,
accelerated by Phase S-Train (`compile_v7_modules` + `sort_batch_by_spacebyte_chunks` +
WDDM-safe `recommended_sorted_splits` keeping `peak_alloc_mb <= 5600 MB`):
1. `R4_PureDP_PtrV6` (`r4_puredp_ptrv6`): ZERO-attention `CrispSB_PureDP_R512` + `DensePtrV6Store`
   (`+0 B` RAM vs R-3: `212.7 KB` @ 5M, `311.5 KB` @ 25M). Isolates OOD `b_slot` / non-negative
   `cos_sem` / EVT `sqrt(log1p(n_vis))` null-sink fixes.
2. `R4_DP_SWA48_PtrV6` (`r4_dp_swa48_ptrv6`): `CrispSpaceByte` + `2:1` `4x DP + 2x GQA-SWA(W=48, kv=2)`
   + `BlockAttnRes` + `DensePtrV6Store` (`260.7 KB` @ 5M, `328.7 KB` @ 25M, exact iso-param).
   Isolates 2-layer `W=48` GQA induction heads for Zero-Shot 4-shot ICL without regressing `OW6`.
"""

from __future__ import annotations

import argparse
import gc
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

from benchmarks.phase_q_common import (  # noqa: E402
    BatchPrefetcher,
    ByteBPETokenizer,
    StratifiedSystem1Batcher,
    build_disjoint_openweb_corpora,
    build_eval_bundles,
    ensure_phase_k_corpus,
    has_usable_cuda,
    load_gsm8k_corpora,
    load_utf8_corpus_array,
    sample_memmap_batch,
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_v7 import (  # noqa: E402
    CalciteV7Config,
    CalciteV7LM,
    DensePtrV6Store,
    SpaceByteSSMChunker,
    build_calcite_v7_r4_config,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_q.run_phase_q_stage1_unified_core import (  # noqa: E402
    _batch_digest,
    _check_v5_utf8_zero_mid_cuts,
)
from scripts.phase_q.run_phase_q_stage2_semantic_store import (  # noqa: E402
    _sample_stage2_para_batch,
    verify_disjoint_paraphrase_data,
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
from scripts.phase_r.run_phase_r3_denseptr_v5 import (  # noqa: E402
    EXPECTED_3A_LAST,
    EXPECTED_3A_STEP1,
    EXPECTED_3B_LAST,
    EXPECTED_3B_STEP1,
    _eval_r3_track_3a,
    _eval_r3_track_3b,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import (  # noqa: E402
    PHASE_R_OUT_DIR,
    V7_SPARSITY_WEIGHT,
    _run_v7_gate2_probe,
    save_v7_checkpoint,
)


ARM_SPECS: tuple[tuple[str, str, int], ...] = (
    ("r4_puredp_ptrv6", "R4_PureDP_PtrV6", 512),
    ("r4_dp_swa48_ptrv6", "R4_DP_SWA48_PtrV6", 512),
)


def _make_r4_copy(
    sd_cpu: dict[str, torch.Tensor],
    arm_tag: str,
    tier_name: str,
    *,
    store_max_entries: int | None,
    device: str,
    smoke: bool,
) -> tuple[CalciteV7LM, CalciteV7Config]:
    cfg_c = build_calcite_v7_r4_config(
        arm_tag,
        tier_name=tier_name,
        store_max_entries=store_max_entries,
        n_h=4,
        smoke=smoke,
    )
    cm = CalciteV7LM(cfg_c).to(device)
    cm.load_state_dict(sd_cpu, strict=True)
    cm.eval()
    return cm, cfg_c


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


def _train_r4_arm(
    arm_tag: str,
    arm_key: str,
    tier_name: str,
    *,
    track: str,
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
    tok: ByteBPETokenizer,
    tr_docs: list[str],
    tr_sents: list[str],
    train_wins: dict[str, list[list[int]]],
) -> tuple[CalciteV7LM, CalciteV7Config, dict[str, Any], list[str]]:
    spec = TIER_SPECS[tier_name]
    print(f"\n==================== [{track.upper()} {tier_name}: {arm_key}] ====================", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    set_all_seeds(seed)
    cfg = build_calcite_v7_r4_config(
        arm_tag, tier_name=tier_name, store_max_entries=None, n_h=4, smoke=smoke
    )
    model = CalciteV7LM(cfg).to(device)
    assert isinstance(model.byte_chunker, SpaceByteSSMChunker) and model.byte_chunker.crisp_win8
    assert isinstance(model.semantic_store, DensePtrV6Store)

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    utf8_chk = _check_v5_utf8_zero_mid_cuts(model, device)
    assert utf8_chk["zero_mid_utf8_cuts"], f"[{arm_key}] Mid-UTF8 cuts: {utf8_chk}"

    probe_bs = min(4 if tier_name == "S2_25M" else 8, batch_size)
    if track == "lm":
        rng_probe = np.random.default_rng(seed + 999)
        xb_p, yb_p = sample_memmap_batch(train_mm, probe_bs, seq_len, rng_probe, device)
        yb_p = torch.where(yb_p == 0, torch.full_like(yb_p, -100), yb_p)
    else:
        b_probe = StratifiedSystem1Batcher(
            train_mm=train_mm,
            tr_docs=tr_docs,
            tr_sents=tr_sents,
            tok=tok,
            seq_len=seq_len,
            train_wins=train_wins,
            seed=seed + 991,
        )
        xb_c, yb_c = _sample_stage2_para_batch(
            b_probe,
            train_mm,
            max(6, min(8, batch_size)),
            seq_len,
            random.Random(seed + 992),
            np.random.default_rng(seed + 993),
        )
        xb_p, yb_p = xb_c[:probe_bs].to(device), yb_c[:probe_bs].to(device)

    gate2 = _run_v7_gate2_probe(model, xb_p, yb_p, device, use_amp)
    gate2["utf8_tracer"] = utf8_chk
    print(
        f"  [Gate-2 {arm_key}] params={n_params:,} (trainable={n_trainable:,}) | "
        f"trunk={cfg.trunk_mode} store=DensePtrV6(d_lex={cfg.store_lex_dim_per_head}, lag={cfg.store_min_byte_lag}) | "
        f"init_ce={gate2['init_ce']} | live_grads={gate2['live_finite_grad_tensors']}/{gate2['trainable_params_tensors']} | "
        f"init_bpc={utf8_chk['mean_chunk_bytes']}",
        flush=True,
    )
    assert gate2["all_grads_live"] and gate2["all_grads_finite"], f"Gate-2 failed on {arm_key}: {gate2}"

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
    if track == "lm":
        rng_data = np.random.default_rng(seed + 1000)

        def _sample_next():
            xb_c, yb_c = sample_memmap_batch(train_mm, batch_size, seq_len, rng_data, "cpu")
            yb_c = torch.where(yb_c == 0, torch.full_like(yb_c, -100), yb_c)
            batch_digests.append(_batch_digest(xb_c))
            return xb_c, yb_c
    else:
        batcher = StratifiedSystem1Batcher(
            train_mm=train_mm,
            tr_docs=tr_docs,
            tr_sents=tr_sents,
            tok=tok,
            seq_len=seq_len,
            train_wins=train_wins,
            seed=seed + 613,
        )
        rng_mix = random.Random(seed + 719)
        rng_perm = np.random.default_rng(seed + 821)

        def _sample_next():
            xb_c, yb_c = _sample_stage2_para_batch(
                batcher, train_mm, batch_size, seq_len, rng_mix, rng_perm
            )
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
    grad_norms: dict[int, float] = {}
    bpc_history: dict[int, float] = {}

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
            sched.apply(opt, step)
            xb_f, yb_f = pf.next_batch()
            if step == 1:
                gpu_step1_digest = _batch_digest(xb_f)
            if step == total_steps:
                gpu_last_digest = _batch_digest(xb_f)

            # Length-sort rows by exact SpaceByte chunk count AFTER verifying raw batch digest
            xb_s, yb_s = sort_batch_by_spacebyte_chunks(
                xb_f, yb_f, max_span=int(cfg.max_utf8_bytes), pad_token_id=int(cfg.pad_token_id)
            )
            total_valid_toks = (
                float((yb_s != -100).sum().clamp(min=1).item()) if track == "lm" else 0.0
            )

            while True:
                opt.zero_grad(set_to_none=True)
                ce_acc_t: torch.Tensor | None = None
                try:
                    pos = 0
                    for sz in splits:
                        xb = xb_s[pos : pos + sz]
                        yb = yb_s[pos : pos + sz]
                        pos += sz
                        with torch.amp.autocast(
                            device_type=device, dtype=torch.bfloat16, enabled=use_amp
                        ):
                            lg = model(xb)
                            if track == "lm":
                                ce = F.cross_entropy(
                                    lg.float().reshape(-1, lg.size(-1)),
                                    yb.reshape(-1),
                                    ignore_index=-100,
                                )
                                mb_toks = float((yb != -100).sum().clamp(min=1).item())
                                w_mb = mb_toks / total_valid_toks
                            else:
                                tok_ce = F.cross_entropy(
                                    lg.float().reshape(-1, lg.size(-1)),
                                    yb.reshape(-1),
                                    ignore_index=-100,
                                    reduction="none",
                                ).view(xb.size(0), xb.size(1))
                                valid_f = (yb != -100).float()
                                row_ce = (tok_ce * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(
                                    min=1.0
                                )
                                ce = row_ce.mean()
                                w_mb = float(sz) / float(batch_size)
                            loss = (ce + V7_SPARSITY_WEIGHT * model.get_sparsity_loss()) * w_mb
                        loss.backward()
                        ce_w = ce.detach() * w_mb
                        ce_acc_t = ce_w if ce_acc_t is None else (ce_acc_t + ce_w)
                    break
                except torch.cuda.OutOfMemoryError:
                    if max(splits) <= 2:
                        raise
                    splits = _halve_splits(splits)
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()

            gn_t = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
            assert torch.isfinite(gn_t).all(), f"[{arm_key}] Non-finite grad norm at step {step}"
            opt.step()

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
                bpc_v = float(model.byte_chunker.last_chunk_ratio)
                ce_history[step] = round(ce_v, 4)
                grad_norms[step] = round(gn_v, 3)
                bpc_history[step] = round(bpc_v, 3)
                print(
                    f"  [{arm_key:20s}] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | gn={gn_v:6.3f} | bpc={bpc_v:.2f} | "
                    f"splits={splits} | elapsed={time.perf_counter()-t_train0:5.1f}s",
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
    steady_bps = (batch_size * seq_len) / max(1e-9, steady_ms / 1000.0)
    peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else 0.0
    peak_res_mb = round(torch.cuda.max_memory_reserved() / (1024**2), 1) if device == "cuda" else 0.0

    assert gpu_step1_digest == batch_digests[0], f"{arm_key} step-1 batch digest mismatch!"
    assert gpu_last_digest == batch_digests[-1], f"{arm_key} final batch digest mismatch!"
    if device == "cuda" and not smoke:
        print(
            f"  [VRAM {arm_key}] peak_alloc_mb={peak_alloc_mb:.1f} MB | "
            f"peak_reserved_mb={peak_res_mb:.1f} MB | steady={steady_ms:.1f} ms/step",
            flush=True,
        )
        assert peak_alloc_mb <= 5600.0, (
            f"[{arm_key}] WDDM ceiling breached: peak_alloc_mb={peak_alloc_mb:.1f} > 5600.0 MB"
        )

    del opt
    model.eval()
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    train_info = {
        "arm": arm_key,
        "r4_tag": arm_tag,
        "tier": tier_name,
        "trunk_mode": cfg.trunk_mode,
        "chunker_mode": cfg.chunker_mode,
        "spacebyte_crisp_win8": True,
        "store_version": cfg.store_version,
        "store_lex_dim_per_head": int(cfg.store_lex_dim_per_head),
        "store_min_byte_lag": int(cfg.store_min_byte_lag),
        "n_swa_blocks": int(cfg.n_swa_blocks),
        "swa_n_kv_heads": cfg.swa_n_kv_heads,
        "window_size": int(cfg.window_size),
        "use_byte_engram": False,
        "uses_frozen_router": False,
        "compiled": bool(use_compile),
        "sorted_splits": list(splits),
        "params_total": n_params,
        "params_trainable": n_trainable,
        "gate2_init": gate2,
        "steps": int(total_steps),
        "batch_size": batch_size,
        "seq_len": seq_len,
        "total_train_s": round(total_train_s, 2),
        "steady_ms_per_step": round(steady_ms, 2),
        "steady_bytes_per_sec": round(steady_bps, 1),
        "peak_alloc_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "ce_history": ce_history,
        "grad_norms": grad_norms,
        "bpc_history": bpc_history,
        "step1_digest": batch_digests[0],
        "last_digest": batch_digests[-1],
    }
    return model, cfg, train_info, batch_digests


def _compute_r4_gates(payload: dict[str, Any], tier_name: str) -> dict[str, Any]:
    arms_3a = (payload.get("track_3a_pure_lm") or {}).get("arms") or {}
    arms_3b = (payload.get("track_3b_paired_cog_paraphrase") or {}).get("arms") or {}
    g: dict[str, Any] = {}
    all_par = True
    all_u8 = True
    for sec in (arms_3a, arms_3b):
        for av in sec.values():
            p = av.get("streaming_parity") or {}
            if not (p.get("all_parity_lt_2e5") and p.get("o1_ram_constant_128_to_1024")):
                all_par = False
            ow = (av.get("eval") or {}).get("openweb_6") or {}
            if float(ow.get("max_mid_utf8_split_pct", 1.0)) != 0.0:
                all_u8 = False
    g["all_arms_stream_parity_ok"] = bool(all_par and bool(arms_3a or arms_3b))
    g["all_arms_zero_mid_utf8_cuts"] = bool(all_u8 and bool(arms_3a or arms_3b))

    per_arm: dict[str, Any] = {}
    for _tag, arm_key, _cap in ARM_SPECS:
        a3a = arms_3a.get(arm_key)
        a3b = arms_3b.get(arm_key)
        if not (a3a or a3b):
            continue
        info: dict[str, Any] = {}
        if a3a:
            ev = a3a["eval"]
            info["val_bpb"] = ev["val_bpb"]
            info["val_bpb_512seq"] = ev.get("val_bpb_512seq")
            info["ow6_bpb"] = ev["openweb_6"]["mean_openweb_bpb"]
            info["l32k_bpb"] = ((ev.get("long_context") or {}).get("L_32768") or {}).get("bpb")
            info["icl_bpb"] = ev["zero_shot_icl"]["mean_target_bpb"]
            info["icl_acc_pct"] = ev["zero_shot_icl"]["mean_byte_acc_pct"]
            info["cache_32k_kb_bf16"] = a3a["cache_32k"]["cache_32k_kb_bf16"]
            info["steady_ms_3a"] = a3a["train"]["steady_ms_per_step"]
            info["peak_alloc_mb_3a"] = a3a["train"]["peak_alloc_mb"]
        if a3b:
            evb = a3b["eval"]
            sm = evb["paraphrase"]["summary_by_length"]
            l1500 = sm.get("L_1500") or sm.get("L_512") or {}
            l4096 = sm.get("L_4096") or {}
            l8192 = sm.get("L_8192") or {}
            info["s5_k2_pct"] = evb["s5_k2_pct"]
            info["s5_k4_pct"] = evb["s5_k4_pct"]
            info["s5_k8_pct"] = evb["s5_k8_pct"]
            info["s5_k16_pct"] = evb["s5_k16_pct"]
            info["needle_1500_exact_pct"] = l1500.get("needle_exact_pct")
            info["needle_1500_byte_pct"] = l1500.get("needle_byte_pct")
            info["ov_1500_new_pct"] = l1500.get("ov_new_exact_pct")
            info["ov_1500_stale_pct"] = l1500.get("ov_stale_exact_pct")
            info["trap_1500_refusal_pct"] = l1500.get("trap_refusal_pct")
            info["needle_4096_exact_pct"] = l4096.get("needle_exact_pct")
            info["needle_8192_exact_pct"] = l8192.get("needle_exact_pct")
            info["trap_8192_refusal_pct"] = l8192.get("trap_refusal_pct")
            info["steady_ms_3b"] = a3b["train"]["steady_ms_per_step"]
            info["peak_alloc_mb_3b"] = a3b["train"]["peak_alloc_mb"]
        per_arm[arm_key] = info

    if tier_name == "S1_5M":
        a1 = per_arm.get("R4_PureDP_PtrV6")
        if a1 and "val_bpb" in a1 and "needle_1500_exact_pct" in a1:
            a1["promotion_gate_pass"] = bool(
                float(a1["val_bpb"]) <= 1.900
                and float(a1["ow6_bpb"]) <= 2.33
                and float(a1["s5_k8_pct"]) >= 88.0
                and float(a1["needle_1500_exact_pct"] or 0.0) >= 62.5
                and float(a1["trap_1500_refusal_pct"] or 0.0) >= 75.0
                and float(a1["trap_8192_refusal_pct"] or 0.0) >= 75.0
            )
        a2 = per_arm.get("R4_DP_SWA48_PtrV6")
        if a2 and "val_bpb" in a2 and "needle_1500_exact_pct" in a2:
            icl_beats_a1 = (
                float(a2["icl_bpb"] or 9.0) < float(a1["icl_bpb"] or 9.0)
                if (a1 and "icl_bpb" in a1)
                else True
            )
            a2["promotion_gate_pass"] = bool(
                float(a2["val_bpb"]) <= 1.902
                and float(a2["ow6_bpb"]) <= 2.30
                and float(a2["s5_k8_pct"]) >= 90.0
                and float(a2["needle_1500_exact_pct"] or 0.0) >= 62.5
                and float(a2["trap_1500_refusal_pct"] or 0.0) >= 75.0
                and float(a2["trap_8192_refusal_pct"] or 0.0) >= 75.0
                and icl_beats_a1
            )

    g["per_arm"] = per_arm
    return g


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase R-4: DensePtrV6 & GQA-SWA48 paired benchmark")
    parser.add_argument("--tier", choices=("S1_5M", "S2_25M"), default="S1_5M")
    parser.add_argument(
        "--arms",
        type=str,
        default="R4_PureDP_PtrV6,R4_DP_SWA48_PtrV6",
        help="Comma-separated arm keys or tags to run",
    )
    parser.add_argument("--track", choices=("all", "lm", "cog"), default="all")
    parser.add_argument("--steps-lm", type=int, default=800)
    parser.add_argument("--steps-cog", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data_cache")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    tier_name = str(args.tier)
    tier_l = tier_name.lower()
    spec = TIER_SPECS[tier_name]
    device = "cuda" if has_usable_cuda() else "cpu"

    wanted = {s.strip() for s in str(args.arms).split(",") if s.strip()}
    selected_arms = [
        (tag, key, cap) for (tag, key, cap) in ARM_SPECS if (key in wanted or tag in wanted)
    ]
    if not selected_arms:
        raise ValueError(f"No matching arms in --arms={args.arms!r}; valid={[a[1] for a in ARM_SPECS]}")

    PHASE_R_OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.out:
        out_path = Path(args.out)
    else:
        fname = (
            f"smoke_phase_r4_{tier_l}_needle_icl.json"
            if args.smoke
            else f"phase_r4_{tier_l}_needle_icl.json"
        )
        out_path = PHASE_R_OUT_DIR / fname

    tok = ByteBPETokenizer(merges=[])
    train_bin, val_bin = ensure_phase_k_corpus(args.data_dir)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)
    n_eval_cog = 16 if args.smoke else 150
    seq_eval_ow = 128 if args.smoke else 512
    _tr_s, eval_wins, s5_suites, ov_suites, trap_suites = build_eval_bundles(
        ROOT_DIR, tok, n_eval=n_eval_cog, seq_len=seq_eval_ow
    )

    if args.resume and out_path.exists():
        payload: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {}

    recorded_arm_set: set[str] = {a[1] for a in selected_arms}
    if args.resume:
        recorded_arm_set.update(str(k) for k in ((payload.get("meta") or {}).get("arms") or []))
        recorded_arm_set.update(
            str(k) for k in (((payload.get("track_3a_pure_lm") or {}).get("arms") or {}).keys())
        )
        recorded_arm_set.update(
            str(k)
            for k in (
                ((payload.get("track_3b_paired_cog_paraphrase") or {}).get("arms") or {}).keys()
            )
        )
    known_order = [k for _, k, _ in ARM_SPECS if k in recorded_arm_set]
    extra_arms = sorted(recorded_arm_set - set(known_order))
    meta_arms = known_order + extra_arms

    payload["meta"] = {
        "phase": f"Phase_R4_Calcite_v7_Needle_ICL_{tier_name}",
        "tier": tier_name,
        "arms": meta_arms,
        "uses_frozen_router": False,
        "seed": int(args.seed),
        "smoke": bool(args.smoke),
        "no_compile": bool(args.no_compile),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "steps_lm": 10 if args.smoke else int(args.steps_lm),
        "steps_cog": 10 if args.smoke else int(args.steps_cog),
        "base_lr": spec.base_lr,
        "min_lr": spec.min_lr,
        "muon_lr_mult": spec.muon_lr_mult,
        "last_track_run": args.track,
    }
    save_json_atomic(out_path, payload)

    rope_32k_kb = _get_rope_32k_kb(spec, args.smoke)

    # ---------------- Track 3A (Pure LM) ----------------
    if args.track in ("lm", "all"):
        steps_lm = 10 if args.smoke else int(args.steps_lm)
        seq_len = 128 if args.smoke else 512
        warmup = 2 if args.smoke else 40
        decay = 4 if args.smoke else 250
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
            assert exp_d1 == EXPECTED_3A_STEP1, f"Track 3A step1 digest {exp_d1} != {EXPECTED_3A_STEP1}"
            assert exp_d_last == EXPECTED_3A_LAST, f"Track 3A last digest {exp_d_last} != {EXPECTED_3A_LAST}"

        tr_sec = payload.get("track_3a_pure_lm") if args.resume else None
        arms_out: dict[str, Any] = dict((tr_sec or {}).get("arms") or {})

        def _flush_3a() -> None:
            payload["track_3a_pure_lm"] = {
                "steps": steps_lm,
                "batch_size": batch_size,
                "seq_len": seq_len,
                "rope_32k_kv_kb": rope_32k_kb,
                "expected_step1_digest": exp_d1,
                "expected_last_digest": exp_d_last,
                "bit_identical_to_phase_q_r": (
                    (exp_d1 == EXPECTED_3A_STEP1 and exp_d_last == EXPECTED_3A_LAST)
                    if ((not args.smoke) and steps_lm == 800 and int(args.seed) == 2026)
                    else None
                ),
                "arms": arms_out,
            }
            payload["phase_r4_gates"] = _compute_r4_gates(payload, tier_name)
            save_json_atomic(out_path, payload)

        for arm_tag, arm_key, eval_cap in selected_arms:
            ckpt_p = PHASE_R_OUT_DIR / f"phase_r4_{tier_l}_{arm_tag}_lm.pt"
            if args.resume and arm_key in arms_out:
                tr_s = arms_out[arm_key].get("train") or {}
                assert tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last
                print(f"\n[Resume Track 3A] Skipping finished `{arm_key}`.", flush=True)
                continue

            model, _cfg_tr, train_meta, digests = _train_r4_arm(
                arm_tag,
                arm_key,
                tier_name,
                track="lm",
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
                tok=tok,
                tr_docs=[],
                tr_sents=[],
                train_wins={},
            )
            assert digests[0] == exp_d1 and digests[-1] == exp_d_last
            sd_cpu = unwrap_compiled_state_dict(model)
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            ring_m, ring_cfg = _make_r4_copy(
                sd_cpu,
                arm_tag,
                tier_name,
                store_max_entries=eval_cap,
                device=device,
                smoke=bool(args.smoke),
            )
            if not args.smoke:
                save_v7_checkpoint(
                    ckpt_p,
                    ring_m,
                    meta={
                        "tier": tier_name,
                        "r4_tag": arm_tag,
                        "eval_cap": eval_cap,
                        "track": "lm",
                        "seed": int(args.seed),
                        "train_meta": train_meta,
                    },
                )

            arms_out[arm_key] = _eval_r3_track_3a(
                arm_tag,
                arm_key,
                tier_name,
                ring_m,
                ring_cfg,
                train_meta,
                val_mm,
                eval_wins,
                device,
                seq_len,
                bool(args.smoke),
                rope_32k_kb,
            )
            del ring_m, sd_cpu
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            _flush_3a()

    # ---------------- Track 3B (Cog + OOD Paraphrase) ----------------
    if args.track in ("cog", "all"):
        if args.smoke or seq_eval_ow != 512:
            _tr_s, eval_wins_512, s5_suites, ov_suites, trap_suites = build_eval_bundles(
                ROOT_DIR, tok, n_eval=n_eval_cog, seq_len=512
            )
        else:
            eval_wins_512 = eval_wins

        disjoint_info = verify_disjoint_paraphrase_data()
        tr_docs, te_docs, tr_sents_gsm, _ = load_gsm8k_corpora(ROOT_DIR)
        train_wins, _, _, _ = build_disjoint_openweb_corpora(
            ROOT_DIR, tok, tr_docs, te_docs, seq_len=512
        )
        tr_sents = tr_sents_gsm if tr_sents_gsm else []

        steps_cog = 10 if args.smoke else int(args.steps_cog)
        seq_len = 512
        warmup = 2 if args.smoke else 60
        decay = 4 if args.smoke else 400
        batch_size = 8 if args.smoke else 64

        exp_d1, exp_d_last = _expected_digests(
            track="cog",
            train_mm=train_mm,
            total_steps=steps_cog,
            batch_size=batch_size,
            seq_len=seq_len,
            seed=int(args.seed),
            tok=tok,
            tr_docs=tr_docs,
            tr_sents=tr_sents,
            train_wins=train_wins,
        )
        if (not args.smoke) and steps_cog == 1200 and int(args.seed) == 2026:
            assert exp_d1 == EXPECTED_3B_STEP1, f"Track 3B step1 digest {exp_d1} != {EXPECTED_3B_STEP1}"
            assert exp_d_last == EXPECTED_3B_LAST, f"Track 3B last digest {exp_d_last} != {EXPECTED_3B_LAST}"

        tr_sec = payload.get("track_3b_paired_cog_paraphrase") if args.resume else None
        arms_out_3b: dict[str, Any] = dict((tr_sec or {}).get("arms") or {})

        def _flush_3b() -> None:
            payload["track_3b_paired_cog_paraphrase"] = {
                "steps": steps_cog,
                "batch_size": batch_size,
                "seq_len": seq_len,
                "mixture": "20% train_mm prose + 35% S_5 + 45% OOD-disjoint paraphrase (1-phase)",
                "disjoint_audit": disjoint_info,
                "expected_step1_digest": exp_d1,
                "expected_last_digest": exp_d_last,
                "bit_identical_to_phase_q_r": (
                    (exp_d1 == EXPECTED_3B_STEP1 and exp_d_last == EXPECTED_3B_LAST)
                    if ((not args.smoke) and steps_cog == 1200 and int(args.seed) == 2026)
                    else None
                ),
                "arms": arms_out_3b,
            }
            payload["phase_r4_gates"] = _compute_r4_gates(payload, tier_name)
            save_json_atomic(out_path, payload)

        for arm_tag, arm_key, eval_cap in selected_arms:
            ckpt_p = PHASE_R_OUT_DIR / f"phase_r4_{tier_l}_{arm_tag}_cog.pt"
            if args.resume and arm_key in arms_out_3b:
                tr_s = arms_out_3b[arm_key].get("train") or {}
                assert tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last
                print(f"\n[Resume Track 3B] Skipping finished `{arm_key}`.", flush=True)
                continue

            model, _cfg_tr, train_meta, digests = _train_r4_arm(
                arm_tag,
                arm_key,
                tier_name,
                track="cog",
                train_mm=train_mm,
                device=device,
                total_steps=steps_cog,
                warmup_steps=warmup,
                decay_steps=decay,
                batch_size=batch_size,
                seq_len=seq_len,
                seed=int(args.seed),
                smoke=bool(args.smoke),
                no_compile=bool(args.no_compile),
                tok=tok,
                tr_docs=tr_docs,
                tr_sents=tr_sents,
                train_wins=train_wins,
            )
            assert digests[0] == exp_d1 and digests[-1] == exp_d_last
            sd_cpu = unwrap_compiled_state_dict(model)
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            ring_m, ring_cfg = _make_r4_copy(
                sd_cpu,
                arm_tag,
                tier_name,
                store_max_entries=eval_cap,
                device=device,
                smoke=bool(args.smoke),
            )
            if not args.smoke:
                save_v7_checkpoint(
                    ckpt_p,
                    ring_m,
                    meta={
                        "tier": tier_name,
                        "r4_tag": arm_tag,
                        "eval_cap": eval_cap,
                        "track": "cog",
                        "seed": int(args.seed),
                        "train_meta": train_meta,
                    },
                )

            arms_out_3b[arm_key] = _eval_r3_track_3b(
                arm_tag,
                arm_key,
                tier_name,
                ring_m,
                ring_cfg,
                train_meta,
                val_mm,
                eval_wins_512,
                s5_suites,
                ov_suites,
                trap_suites,
                tok,
                device,
                bool(args.smoke),
                rope_32k_kb,
            )
            del ring_m, sd_cpu
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            _flush_3b()

    print(f"\n[Phase R-4 {tier_name}] Saved summary -> {out_path}", flush=True)
    print(json.dumps(payload.get("phase_r4_gates") or {}, indent=2), flush=True)


if __name__ == "__main__":
    main()
