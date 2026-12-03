"""
Phase R (`Calcite v7`) — Probe 4D: `CrispSpaceByte` (`c_win8` zero-blur encoder/decoder
+ zero-router `SpaceByte` `max_span=8` + compact `Ring512 (d_lex=24)`) on `S1_5M`.

Controlled 2-arm ablation fixing the exact Probe 4C `S_5` root cause (`calcite_v5/chunker.py:633-636, 815`):
1. `Calcite_v7_P4D_CrispSB_SWA_DP_R512`: `CrispSpaceByte (0 enc SSM + 1 dec SSM, c_win8)`
   + `4 SWA + 2 DP + BlockAttnRes` + `Ring512 (d_lex=24)` (`~5.86M`, `186.81 KB`, `1,052x` vs RoPE).
2. `Calcite_v7_P4D_CrispSB_PureDP_R512`: `CrispSpaceByte (0 enc SSM + 1 dec SSM, c_win8)`
   + `4x DP + BlockAttnRes` + `Ring512 (d_lex=24)` (`~5.81M`, `183.81 KB`, `1,070x` vs RoPE,
   ZERO attention, ZERO RoPE, ZERO frozen/learned router, ZERO ByteEngram).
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
    SpaceByteSSMChunker,
    build_calcite_v7_probe4d_config,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_q.run_phase_q_stage1_unified_core import (  # noqa: E402
    _batch_digest,
    _check_v5_utf8_zero_mid_cuts,
    _unwrap_v5_state_dict,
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
from scripts.phase_r.run_phase_r_probe1_delta_product import (  # noqa: E402
    BASELINE_S1_JSON,
    PHASE_R_OUT_DIR,
    V7_SPARSITY_WEIGHT,
    _run_v7_gate2_probe,
    save_v7_checkpoint,
)
from scripts.phase_r.run_phase_r_probe4c_spacebyte import (  # noqa: E402
    PROBE3_REF_JSON,
    _eval_p4c_track_3a,
    _eval_p4c_track_3b,
)


ARM_SPECS: tuple[tuple[str, str, int], ...] = (
    ("crisp_sb_swa_dp_r512", "Calcite_v7_P4D_CrispSB_SWA_DP_R512", 512),
    ("crisp_sb_pure_dp_r512", "Calcite_v7_P4D_CrispSB_PureDP_R512", 512),
)


def _make_p4d_copy(
    sd_cpu: dict[str, torch.Tensor],
    arm_tag: str,
    *,
    store_max_entries: int | None,
    device: str,
    smoke: bool,
) -> tuple[CalciteV7LM, CalciteV7Config]:
    cfg_c = build_calcite_v7_probe4d_config(
        arm_tag,
        tier_name="S1_5M",
        store_max_entries=store_max_entries,
        n_h=4,
        smoke=smoke,
    )
    cm = CalciteV7LM(cfg_c).to(device)
    cm.load_state_dict(sd_cpu, strict=True)
    cm.eval()
    return cm, cfg_c


def _train_p4d_arm(
    arm_tag: str,
    arm_key: str,
    *,
    track: str,
    train_mm: np.ndarray,
    device: str,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    batch_size: int,
    micro_bs: int,
    seq_len: int,
    seed: int,
    smoke: bool,
    tok: ByteBPETokenizer,
    tr_docs: list[str],
    tr_sents: list[str],
    train_wins: dict[str, list[list[int]]],
) -> tuple[CalciteV7LM, CalciteV7Config, dict[str, Any], list[str]]:
    spec = TIER_SPECS["S1_5M"]
    print(f"\n==================== [{track.upper()} S1_5M: {arm_key}] ====================", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    set_all_seeds(seed)
    cfg = build_calcite_v7_probe4d_config(
        arm_tag, tier_name="S1_5M", store_max_entries=None, n_h=4, smoke=smoke
    )
    model = CalciteV7LM(cfg).to(device)
    assert isinstance(model.byte_chunker, SpaceByteSSMChunker) and model.byte_chunker.crisp_win8

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    utf8_chk = _check_v5_utf8_zero_mid_cuts(model, device)
    assert utf8_chk["zero_mid_utf8_cuts"], f"[{arm_key}] Mid-UTF8 cuts: {utf8_chk}"

    if track == "lm":
        rng_probe = np.random.default_rng(seed + 999)
        xb_p, yb_p = sample_memmap_batch(train_mm, min(8, batch_size), seq_len, rng_probe, device)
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
            min(8, batch_size),
            seq_len,
            random.Random(seed + 992),
            np.random.default_rng(seed + 993),
        )
        xb_p, yb_p = xb_c.to(device), yb_c.to(device)

    gate2 = _run_v7_gate2_probe(model, xb_p, yb_p, device, use_amp)
    gate2["utf8_tracer"] = utf8_chk
    print(
        f"  [Gate-2 {arm_key}] params={n_params:,} (trainable={n_trainable:,}) | "
        f"trunk={cfg.trunk_mode} chunker=crisp_spacebyte | "
        f"init_ce={gate2['init_ce']} | live_grads={gate2['live_finite_grad_tensors']}/{gate2['trainable_params_tensors']} | "
        f"init_bpc={utf8_chk['mean_chunk_bytes']}",
        flush=True,
    )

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

    cur_mbs = min(batch_size, micro_bs)
    warmup_measure_steps = 2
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

            while True:
                opt.zero_grad(set_to_none=True)
                n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
                ce_acc_t: torch.Tensor | None = None
                try:
                    for st in range(0, batch_size, cur_mbs):
                        xb = xb_f[st : st + cur_mbs]
                        yb = yb_f[st : st + cur_mbs]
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
                            loss = (ce + V7_SPARSITY_WEIGHT * model.get_sparsity_loss()) / float(
                                n_acc
                            )
                        loss.backward()
                        ce_d = ce.detach()
                        ce_acc_t = ce_d if ce_acc_t is None else (ce_acc_t + ce_d)
                    break
                except torch.cuda.OutOfMemoryError:
                    if cur_mbs <= 2:
                        raise
                    cur_mbs = max(2, cur_mbs // 2)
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
                n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
                ce_v = float(ce_acc_t.item()) / float(n_acc) if ce_acc_t is not None else 0.0
                gn_v = float(gn_t.item())
                bpc_v = float(model.byte_chunker.last_chunk_ratio)
                ce_history[step] = round(ce_v, 4)
                grad_norms[step] = round(gn_v, 3)
                bpc_history[step] = round(bpc_v, 3)
                print(
                    f"  [{arm_key:34s}] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | gn={gn_v:6.3f} | bpc={bpc_v:.2f} | "
                    f"elapsed={time.perf_counter()-t_train0:5.1f}s",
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

    del opt
    model.eval()
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    train_info = {
        "arm": arm_key,
        "probe4d_tag": arm_tag,
        "trunk_mode": cfg.trunk_mode,
        "chunker_mode": cfg.chunker_mode,
        "spacebyte_crisp_win8": True,
        "store_lex_dim_per_head": int(cfg.store_lex_dim_per_head),
        "use_byte_engram": False,
        "uses_frozen_router": False,
        "params_total": n_params,
        "params_trainable": n_trainable,
        "compiled": False,
        "gate2_init": gate2,
        "steps": int(total_steps),
        "batch_size": batch_size,
        "micro_bs_final": int(cur_mbs),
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


def _compute_probe4d_gates(
    payload: dict[str, Any], p3_ref: dict[str, Any] | None
) -> dict[str, Any]:
    arms_3a = (payload.get("track_3a_pure_lm") or {}).get("arms") or {}
    arms_3b = (payload.get("track_3b_paired_cog_paraphrase") or {}).get("arms") or {}
    g: dict[str, Any] = {}

    all_par_ok = True
    all_zero_utf8 = True
    max_fp64_split = 0.0
    for sec in (arms_3a, arms_3b):
        for a_val in sec.values():
            p = a_val.get("streaming_parity") or {}
            if not (p.get("all_parity_lt_2e5") and p.get("o1_ram_constant_128_to_1024")):
                all_par_ok = False
            fp64_s = p.get("cpu_fp64_b1_split_max_abs_diff")
            if fp64_s is not None:
                max_fp64_split = max(max_fp64_split, float(fp64_s))
            ow = (a_val.get("eval") or {}).get("openweb_6") or {}
            if float(ow.get("max_mid_utf8_split_pct", 1.0)) != 0.0:
                all_zero_utf8 = False

    g["all_arms_stream_parity_ok"] = bool(all_par_ok and bool(arms_3a or arms_3b))
    g["all_arms_zero_mid_utf8_cuts"] = bool(all_zero_utf8 and bool(arms_3a or arms_3b))
    g["max_full_model_cpu_fp64_split_err"] = max_fp64_split

    if p3_ref is not None:
        for arm_tag, arm_key, _cap in ARM_SPECS:
            a3a = arms_3a.get(arm_key)
            if a3a is not None:
                g[f"val_3a_{arm_tag}_vs_p3_ctrl"] = round(
                    float(a3a["eval"]["val_bpb"]) - float(p3_ref["track_3a_val_bpb"]), 4
                )
            a3b = arms_3b.get(arm_key)
            if a3b is not None:
                g[f"s5_k16_{arm_tag}_vs_p3_ctrl"] = round(
                    float(a3b["eval"]["s5_k16_pct"]) - float(p3_ref["track_3b_s5"]["k16"]), 2
                )
    return g


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Phase R Probe 4D: Calcite v7 CrispSpaceByte (c_win8 + 0 enc SSM) + Ring512 (S1_5M)"
    )
    ap.add_argument("--track", choices=("lm", "cog", "all"), default="all")
    ap.add_argument("--steps-lm", type=int, default=800)
    ap.add_argument("--steps-cog", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data_cache")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", "--smoke-local", dest="smoke", action="store_true")
    args = ap.parse_args(argv)

    PHASE_R_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = (
        args.out
        if args.out is not None
        else (
            PHASE_R_OUT_DIR
            / (
                "smoke_probe4d_s1_5m_crisp_spacebyte.json"
                if args.smoke
                else "probe4d_s1_5m_crisp_spacebyte.json"
            )
        )
    )
    device = "cuda" if has_usable_cuda() else "cpu"
    spec = TIER_SPECS["S1_5M"]
    t0_all = time.perf_counter()

    assert BASELINE_S1_JSON.is_file(), f"Missing baseline JSON: {BASELINE_S1_JSON}"
    base_json = json.loads(BASELINE_S1_JSON.read_text(encoding="utf-8"))
    base_3a_arm = base_json["track_3a_pure_lm"]["arms"]["Calcite_v5_Ring1024_5M_1phase"]
    base_3b_arm = base_json["track_3b_paired_cog_paraphrase"]["arms"][
        "Calcite_v5_Ring1024_5M_1phase"
    ]
    base_ref = {
        "source_json": str(BASELINE_S1_JSON.relative_to(ROOT_DIR)),
        "arm": "Calcite_v5_Ring1024_5M_1phase",
        "params_total": base_3a_arm["train"]["params_total"],
        "ring1024_32k_kb_bf16": base_3a_arm["cache_32k"]["cache_32k_kb_bf16"],
        "track_3a_step1_digest": base_3a_arm["train"]["step1_digest"],
        "track_3a_last_digest": base_3a_arm["train"]["last_digest"],
        "track_3a_val_bpb": base_3a_arm["eval"]["val_bpb"],
        "track_3b_step1_digest": base_3b_arm["train"]["step1_digest"],
        "track_3b_last_digest": base_3b_arm["train"]["last_digest"],
    }

    p3_ref: dict[str, Any] | None = None
    if PROBE3_REF_JSON.is_file():
        p3_j = json.loads(PROBE3_REF_JSON.read_text(encoding="utf-8"))
        p3_3a = (p3_j.get("track_3a_pure_lm") or {}).get("arms", {}).get(
            "Calcite_v7_P3_IsoParam_T1"
        )
        p3_3b = (p3_j.get("track_3b_paired_cog_paraphrase") or {}).get("arms", {}).get(
            "Calcite_v7_P3_IsoParam_T1"
        )
        if p3_3a is not None and p3_3b is not None:
            p3_ref = {
                "source_json": str(PROBE3_REF_JSON.relative_to(ROOT_DIR)),
                "arm": "Calcite_v7_P3_IsoParam_T1",
                "params_total": p3_3a["train"]["params_total"],
                "ring1024_32k_kb_bf16": p3_3a["cache_32k"]["cache_32k_kb_bf16"],
                "track_3a_val_bpb": p3_3a["eval"]["val_bpb"],
                "track_3a_ow6_bpb": p3_3a["eval"]["openweb_6"]["mean_openweb_bpb"],
                "track_3b_s5": {
                    k: p3_3b["eval"]["cognitive"]["s5"][k]["exact_pct"]
                    for k in ("k2", "k4", "k8", "k16")
                },
                "track_3b_needle_1500_exact_pct": p3_3b["eval"]["paraphrase"][
                    "summary_by_length"
                ]["L_1500"]["needle_exact_pct"],
            }

    tok = ByteBPETokenizer(merges=[])
    train_bin, val_bin = ensure_phase_k_corpus(args.data_dir)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)

    seq_eval_ow = 128 if args.smoke else 512
    n_eval_cog = 16 if args.smoke else 150
    _tr_s, eval_wins, s5_suites, ov_suites, trap_suites = build_eval_bundles(
        ROOT_DIR, tok, n_eval=n_eval_cog, seq_len=seq_eval_ow
    )

    if out_path.is_file() and (args.resume or args.track != "all"):
        payload: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {}

    payload["meta"] = {
        "phase": "Phase_R_Probe4D_Calcite_v7_CrispSpaceByte_Ring512",
        "tier": "S1_5M",
        "arms": [a[1] for a in ARM_SPECS],
        "uses_frozen_router": False,
        "seed": int(args.seed),
        "smoke": bool(args.smoke),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "steps_lm": 10 if args.smoke else int(args.steps_lm),
        "steps_cog": 10 if args.smoke else int(args.steps_cog),
        "base_lr": spec.base_lr,
        "min_lr": spec.min_lr,
        "muon_lr_mult": spec.muon_lr_mult,
        "use_compile": False,
        "last_track_run": args.track,
    }
    payload["baseline_v6_denseptr_v3"] = base_ref
    if p3_ref is not None:
        payload["baseline_v7_p3_isoparam_t1"] = p3_ref
    save_json_atomic(out_path, payload)

    rope_32k_kb = _get_rope_32k_kb(spec, args.smoke)

    # ---------------- Track 3A (Pure LM) ----------------
    if args.track in ("lm", "all"):
        steps_lm = 10 if args.smoke else int(args.steps_lm)
        seq_len = 128 if args.smoke else 512
        warmup = 2 if args.smoke else 40
        decay = 4 if args.smoke else 250
        batch_size = 8 if args.smoke else 64
        micro_bs = 4 if args.smoke else spec.micro_bs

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
            assert exp_d1 == base_ref["track_3a_step1_digest"]
            assert exp_d_last == base_ref["track_3a_last_digest"]

        tr_sec = payload.get("track_3a_pure_lm") if args.resume else None
        arms_out: dict[str, Any] = dict((tr_sec or {}).get("arms") or {})

        def _flush_3a() -> None:
            payload["track_3a_pure_lm"] = {
                "steps": steps_lm,
                "batch_size": batch_size,
                "micro_bs": micro_bs,
                "seq_len": seq_len,
                "rope_32k_kv_kb": rope_32k_kb,
                "expected_step1_digest": exp_d1,
                "expected_last_digest": exp_d_last,
                "bit_identical_to_v6_baseline": (
                    (
                        exp_d1 == base_ref["track_3a_step1_digest"]
                        and exp_d_last == base_ref["track_3a_last_digest"]
                    )
                    if ((not args.smoke) and steps_lm == 800 and int(args.seed) == 2026)
                    else None
                ),
                "arms": arms_out,
            }
            payload["probe4d_gates"] = _compute_probe4d_gates(payload, p3_ref)
            save_json_atomic(out_path, payload)

        for arm_tag, arm_key, eval_cap in ARM_SPECS:
            ckpt_p = PHASE_R_OUT_DIR / f"probe4d_s1_5m_{arm_tag}_lm.pt"
            if args.resume and arm_key in arms_out:
                tr_s = arms_out[arm_key].get("train") or {}
                assert tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last
                print(f"\n[Resume Track 3A] Skipping finished `{arm_key}`.", flush=True)
                continue

            model, _cfg_tr, train_meta, digests = _train_p4d_arm(
                arm_tag,
                arm_key,
                track="lm",
                train_mm=train_mm,
                device=device,
                total_steps=steps_lm,
                warmup_steps=warmup,
                decay_steps=decay,
                batch_size=batch_size,
                micro_bs=micro_bs,
                seq_len=seq_len,
                seed=int(args.seed),
                smoke=bool(args.smoke),
                tok=tok,
                tr_docs=[],
                tr_sents=[],
                train_wins={},
            )
            assert digests[0] == exp_d1 and digests[-1] == exp_d_last
            sd_cpu = _unwrap_v5_state_dict(model)
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            ring_m, ring_cfg = _make_p4d_copy(
                sd_cpu, arm_tag, store_max_entries=eval_cap, device=device, smoke=bool(args.smoke)
            )
            if not args.smoke:
                save_v7_checkpoint(
                    ckpt_p,
                    ring_m,
                    meta={
                        "tier": "S1_5M",
                        "probe4d_tag": arm_tag,
                        "eval_cap": eval_cap,
                        "track": "lm",
                        "seed": int(args.seed),
                        "train_meta": train_meta,
                    },
                )

            arms_out[arm_key] = _eval_p4c_track_3a(
                arm_tag,
                arm_key,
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
        micro_bs = 4 if args.smoke else spec.micro_bs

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
            assert exp_d1 == base_ref["track_3b_step1_digest"]
            assert exp_d_last == base_ref["track_3b_last_digest"]

        tr_sec = payload.get("track_3b_paired_cog_paraphrase") if args.resume else None
        arms_out_3b: dict[str, Any] = dict((tr_sec or {}).get("arms") or {})

        def _flush_3b() -> None:
            payload["track_3b_paired_cog_paraphrase"] = {
                "steps": steps_cog,
                "batch_size": batch_size,
                "micro_bs": micro_bs,
                "seq_len": seq_len,
                "mixture": "20% train_mm prose + 35% S_5 + 45% OOD-disjoint paraphrase (1-phase)",
                "disjoint_audit": disjoint_info,
                "expected_step1_digest": exp_d1,
                "expected_last_digest": exp_d_last,
                "bit_identical_to_v6_baseline": (
                    (
                        exp_d1 == base_ref["track_3b_step1_digest"]
                        and exp_d_last == base_ref["track_3b_last_digest"]
                    )
                    if ((not args.smoke) and steps_cog == 1200 and int(args.seed) == 2026)
                    else None
                ),
                "arms": arms_out_3b,
            }
            payload["probe4d_gates"] = _compute_probe4d_gates(payload, p3_ref)
            save_json_atomic(out_path, payload)

        for arm_tag, arm_key, eval_cap in ARM_SPECS:
            ckpt_p = PHASE_R_OUT_DIR / f"probe4d_s1_5m_{arm_tag}_cog.pt"
            if args.resume and arm_key in arms_out_3b:
                tr_s = arms_out_3b[arm_key].get("train") or {}
                assert tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last
                print(f"\n[Resume Track 3B] Skipping finished `{arm_key}`.", flush=True)
                continue

            model, _cfg_tr, train_meta, digests = _train_p4d_arm(
                arm_tag,
                arm_key,
                track="cog",
                train_mm=train_mm,
                device=device,
                total_steps=steps_cog,
                warmup_steps=warmup,
                decay_steps=decay,
                batch_size=batch_size,
                micro_bs=micro_bs,
                seq_len=seq_len,
                seed=int(args.seed),
                smoke=bool(args.smoke),
                tok=tok,
                tr_docs=tr_docs,
                tr_sents=tr_sents,
                train_wins=train_wins,
            )
            assert digests[0] == exp_d1 and digests[-1] == exp_d_last
            sd_cpu = _unwrap_v5_state_dict(model)
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            ring_m, ring_cfg = _make_p4d_copy(
                sd_cpu, arm_tag, store_max_entries=eval_cap, device=device, smoke=bool(args.smoke)
            )
            if not args.smoke:
                save_v7_checkpoint(
                    ckpt_p,
                    ring_m,
                    meta={
                        "tier": "S1_5M",
                        "probe4d_tag": arm_tag,
                        "eval_cap": eval_cap,
                        "track": "cog",
                        "seed": int(args.seed),
                        "train_meta": train_meta,
                    },
                )

            arms_out_3b[arm_key] = _eval_p4c_track_3b(
                arm_tag,
                arm_key,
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

    payload["meta"]["total_wall_s"] = round(time.perf_counter() - t0_all, 1)
    payload["probe4d_gates"] = _compute_probe4d_gates(payload, p3_ref)
    save_json_atomic(out_path, payload)
    print(f"\n[Probe 4D] Saved summary -> {out_path} ({payload['meta']['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
