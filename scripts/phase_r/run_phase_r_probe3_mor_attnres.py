"""
Phase R (`Calcite v7`) — Probe 3: Native Recurrent Depth (`Middle-Cycle MoR` `T in {1..3}`
+ `Pass-1 Commit / Read-Only Passes 2..T` + Kimi `BlockAttnRes` + `LoopCD-Hidden`) on `S1_5M`.

Strict controlled 3-arm ablation on the verified `v7-P1 n_h=4` (`Ring1024`, `347.14 KB`) base:
1. `Calcite_v7_P3_IsoParam_T1`: `T=1`, `4 SWA + 2 DP(n_h=4)` + `BlockAttnRes` (~5.86M params, 347.14 KB).
2. `Calcite_v7_P3_MoR_T3`: `T in {1..3}` dynamic Middle-Cycle MoR + `Pass-1 Commit / Read-Only`
   + `BlockAttnRes` + test-time `LoopCD-Hidden` (~5.86M params, EXACT +0 B RAM delta = 347.14 KB).
3. `Calcite_v7_P3_IsoFLOP_T1`: `T=1`, deeper unique trunk `7 SWA + 4 DP(n_h=4)` + `BlockAttnRes`
   (~9.46M params, ~16.16M FLOPs/chunk matching `MoR_T3` full-unroll train FLOPs).

Hard invariants:
- `0`-byte diff on frozen `simvq_split/`, `calcite_v2/`, `experiments/`, `kernels/`, `calcite_v5/`, `scripts/phase_q/`.
- `One-Run Law`: 1 phase from random init + frozen UTF-8 router, 1 `MuonAdamWHybrid`, `loopcd_omega=0.0`
  during training (`LoopCD-Hidden` strictly zero-retraining test-time extrapolation).
- Bit-identical SHA-256 `Track 3A` (800 steps) and `Track 3B` (1200 steps) batches vs `v6-DensePtr v3`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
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
    FROZEN_ROUTER_PATH,
    BatchPrefetcher,
    ByteBPETokenizer,
    StratifiedSystem1Batcher,
    build_disjoint_openweb_corpora,
    build_eval_bundles,
    ensure_phase_k_corpus,
    eval_cognitive_v2,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_paraphrase_suite,
    eval_val_memmap_bpb,
    eval_zero_shot_icl,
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
    CalciteV7StreamEngine,
    build_calcite_v7_probe3_config,
    compute_v7_state_cache_kb,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_q.run_phase_q_stage1_unified_core import (  # noqa: E402
    _assert_v5_router_unchanged,
    _batch_digest,
    _check_v5_utf8_zero_mid_cuts,
    _snapshot_v5_router_params,
    _unwrap_v5_state_dict,
)
from scripts.phase_q.run_phase_q_stage2_semantic_store import (  # noqa: E402
    _sample_stage2_para_batch,
    verify_disjoint_paraphrase_data,
)
from scripts.phase_q.run_phase_q_stage3_tournament import (  # noqa: E402
    TIER_SPECS,
    _eval_long_context_safe,
    _expected_digests,
    _get_rope_32k_kb,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import (  # noqa: E402
    BASELINE_S1_JSON,
    PHASE_R_OUT_DIR,
    V7_SPARSITY_WEIGHT,
    _collect_dp_telemetry,
    _compute_v7_32k_cache_info,
    _measure_v7_decode_one_device,
    _run_v7_gate2_probe,
    save_v7_checkpoint,
)
from scripts.phases_l_p.run_phase_p_5m_tournament import TWO_SIGMA_REF_BPB  # noqa: E402


PROBE1_REF_JSON: Path = PHASE_R_OUT_DIR / "probe1_s1_5m_delta_product.json"
ARM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("isoparam_t1", "Calcite_v7_P3_IsoParam_T1", "isoparam"),
    ("mor_t3", "Calcite_v7_P3_MoR_T3", "mor"),
    ("isoflop_t1", "Calcite_v7_P3_IsoFLOP_T1", "isoflop"),
)
LOOPCD_OMEGAS: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30)


def _make_p3_copy(
    sd_cpu: dict[str, torch.Tensor],
    arm: str,
    *,
    store_max_entries: int | None,
    device: str,
    smoke: bool,
) -> tuple[CalciteV7LM, CalciteV7Config]:
    cfg_c = build_calcite_v7_probe3_config(
        arm,
        "S1_5M",
        store_max_entries=store_max_entries,
        n_h=4,
        loopcd_omega=0.0,
        smoke=smoke,
    )
    cm = CalciteV7LM(cfg_c).to(device)
    cm.load_state_dict(sd_cpu, strict=True)
    cm.byte_chunker.lock_router(True)
    cm.eval()
    return cm, cfg_c


@torch.no_grad()
def _benchmark_p3_decode(
    model: CalciteV7LM, kind: str, device: str, *, smoke: bool
) -> dict[str, Any]:
    prefill_len = 64 if smoke else 256
    gen_len = 16 if smoke else 128
    base_txt = (
        "Calcite v7 Probe 3 MoR+BlockAttnRes decode speed audit 2026: "
        "Assigned vault token for sector Orion -> 76NT9F6M. Привет 東京! "
    ) * 8
    ids = [b + 3 for b in base_txt.encode("utf-8")[:prefill_len]]
    prompt_cpu = torch.tensor([ids], dtype=torch.long)

    out: dict[str, Any] = {}
    if device == "cuda":
        out["gpu"] = _measure_v7_decode_one_device(model, kind, "cuda", prompt_cpu, gen_len)
    cpu_copy = copy.deepcopy(model).cpu().float().eval()
    cpu_copy.set_fast_kernels(False)
    cpu_copy.byte_chunker.lock_router(True)
    out["cpu"] = _measure_v7_decode_one_device(cpu_copy, kind, "cpu", prompt_cpu, gen_len)
    del cpu_copy
    return out


@torch.no_grad()
def _audit_p3_stream_parity(
    model: CalciteV7LM,
    arm: str,
    val_mm: np.ndarray,
    device: str,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """Verifies GPU `B=1,2`, CPU `FP32 B=2`, CPU `FP64 B=1`, `LoopCD`, and `O(1)` RAM."""
    model.eval()
    model.set_loopcd_omega(0.0)
    eng = CalciteV7StreamEngine(model)
    sample_text = (
        "Calcite v7 Probe 3 MoR+BlockAttnRes parity audit: Привет мир! Tokyo 東京 2026 🚀 "
        "Assigned vault token for sector Orion -> 76NT9F6M. "
        "Provide the passkey for Orion: 76NT9F6M\n"
    ) * 6
    seq_check = 128 if smoke else 192
    ids = [b + 3 for b in sample_text.encode("utf-8")[:seq_check]]

    out: dict[str, Any] = {}
    all_ok = True

    def _run_gpu_check(tag: str, bs: int) -> None:
        nonlocal all_ok
        rows = [ids if r == 0 else list(reversed(ids)) for r in range(bs)]
        xb = torch.tensor(rows, dtype=torch.long, device=device)
        lg_fwd = model(xb).float()
        lg_stm, _ = eng.prefill(xb, return_all_logits=True)
        diff = (lg_fwd - lg_stm.float()).abs()
        max_err = float(diff.max().item())
        mean_err = float(diff.mean().item())
        logit_abs_max = float(lg_fwd.abs().max().item())
        rel_err = max_err / max(1.0, logit_abs_max)
        arg_match = float(
            (lg_fwd.argmax(-1) == lg_stm.float().argmax(-1)).float().mean().item() * 100.0
        )

        split_t = seq_check // 2
        st_sp = eng.init_state(batch_size=bs, device=xb.device, dtype=model.tok_emb.weight.dtype)
        outs_sp: list[torch.Tensor] = []
        lg_p1, st_sp = eng.prefill(xb[:, :split_t], state=st_sp, return_all_logits=True)
        outs_sp.append(lg_p1)
        for t in range(split_t, seq_check):
            lt, st_sp = eng.step(xb[:, t], st_sp)
            outs_sp.append(lt.unsqueeze(1))
        lg_sp = torch.cat(outs_sp, dim=1).float()
        sp_diff = (lg_fwd - lg_sp).abs()
        sp_max = float(sp_diff.max().item())
        sp_mean = float(sp_diff.mean().item())
        sp_rel = sp_max / max(1.0, logit_abs_max)
        sp_arg = float((lg_fwd.argmax(-1) == lg_sp.argmax(-1)).float().mean().item() * 100.0)

        assert mean_err < 2e-5 and sp_mean < 2e-5, (
            f"[{arm} {tag} {device} B={bs}] mean >= 2e-5: full={mean_err:.3e}, split={sp_mean:.3e}"
        )
        assert rel_err < 2e-5 and sp_rel < 2e-5, (
            f"[{arm} {tag} {device} B={bs}] rel >= 2e-5: full={rel_err:.3e}, split={sp_rel:.3e}"
        )
        assert max_err < 5e-5 and sp_max < 5e-5, (
            f"[{arm} {tag} {device} B={bs}] max >= 5e-5: full={max_err:.3e}, split={sp_max:.3e}"
        )
        assert arg_match == 100.0 and sp_arg == 100.0, f"[{arm} {tag} B={bs}] argmax mismatch"

        all_ok = (
            all_ok
            and (mean_err < 2e-5)
            and (sp_mean < 2e-5)
            and (rel_err < 2e-5)
            and (sp_rel < 2e-5)
            and (max_err < 5e-5)
            and (sp_max < 5e-5)
            and (arg_match == 100.0)
            and (sp_arg == 100.0)
        )
        out[f"{tag}_max_abs_diff"] = round(max_err, 8)
        out[f"{tag}_mean_abs_diff"] = round(mean_err, 9)
        out[f"{tag}_rel_diff"] = round(rel_err, 8)
        out[f"{tag}_argmax_match_pct"] = round(arg_match, 4)
        out[f"{tag}_split_max_abs_diff"] = round(sp_max, 8)
        out[f"{tag}_split_mean_abs_diff"] = round(sp_mean, 9)
        out[f"{tag}_split_rel_diff"] = round(sp_rel, 8)

    _run_gpu_check("bs1", 1)
    _run_gpu_check("bs2", 2)

    if arm == "mor_t3":
        try:
            model.set_loopcd_omega(0.20)
            _run_gpu_check("loopcd_w020_bs2", 2)
        finally:
            model.set_loopcd_omega(0.0)

    # 1. CPU FP32 B=2 full + split parity
    cpu_m = copy.deepcopy(model).cpu().float().eval()
    cpu_m.set_fast_kernels(False)
    cpu_m.byte_chunker.lock_router(True)
    cpu_eng = CalciteV7StreamEngine(cpu_m)
    seq_cpu = 96 if smoke else 128
    ids_c = ids[:seq_cpu]
    xb_c = torch.tensor([ids_c, list(reversed(ids_c))], dtype=torch.long)
    lg_c_fwd = cpu_m(xb_c).float()
    lg_c_full, _ = cpu_eng.prefill(xb_c, return_all_logits=True)
    st_c = cpu_eng.init_state(batch_size=2, device=torch.device("cpu"), dtype=torch.float32)
    sp_c = [cpu_eng.prefill(xb_c[:, : seq_cpu // 2], state=st_c, return_all_logits=True)[0]]
    for t in range(seq_cpu // 2, seq_cpu):
        lt, st_c = cpu_eng.step(xb_c[:, t], st_c)
        sp_c.append(lt.unsqueeze(1))
    lg_c_sp = torch.cat(sp_c, dim=1).float()
    c_lmax = float(lg_c_fwd.abs().max().item())
    c_full_diff = (lg_c_fwd - lg_c_full.float()).abs()
    c_sp_diff = (lg_c_fwd - lg_c_sp).abs()
    c_full_max = float(c_full_diff.max().item())
    c_full_mean = float(c_full_diff.mean().item())
    c_full_rel = c_full_max / max(1.0, c_lmax)
    c_sp_max = float(c_sp_diff.max().item())
    c_sp_mean = float(c_sp_diff.mean().item())
    c_sp_rel = c_sp_max / max(1.0, c_lmax)
    c_arg = float((lg_c_fwd.argmax(-1) == lg_c_sp.argmax(-1)).float().mean().item() * 100.0)

    assert c_full_mean < 2e-5 and c_sp_mean < 2e-5
    assert c_full_rel < 2e-5 and c_sp_rel < 2e-5
    assert c_full_max < 5e-5 and c_sp_max < 5e-5
    assert c_arg == 100.0

    # 2. Full-model CPU FP64 B=1 full (< 1e-11) & split (< 5e-6; frozen v5 chunker float32 RoPE)
    cpu_m64 = cpu_m.double().eval()
    eng64 = CalciteV7StreamEngine(cpu_m64)
    xb_64 = xb_c[:1]
    lg_64_fwd = cpu_m64(xb_64)
    lg_64_full, _ = eng64.prefill(xb_64, return_all_logits=True)
    st64 = eng64.init_state(1, torch.device("cpu"), torch.float64)
    sp64 = [eng64.prefill(xb_64[:, : seq_cpu // 2], state=st64, return_all_logits=True)[0]]
    for t in range(seq_cpu // 2, seq_cpu):
        lt, st64 = eng64.step(xb_64[:, t], st64)
        sp64.append(lt.unsqueeze(1))
    lg_64_sp = torch.cat(sp64, dim=1)
    fp64_full_err = float((lg_64_fwd - lg_64_full).abs().max().item())
    fp64_sp_err = float((lg_64_fwd - lg_64_sp).abs().max().item())
    assert fp64_full_err < 1e-11, f"[{arm} CPU FP64 B=1] full err >= 1e-11: {fp64_full_err:.3e}"
    assert fp64_sp_err < 5e-6, f"[{arm} CPU FP64 B=1] split err >= 5e-6: {fp64_sp_err:.3e}"

    # 2b. Isolated trained Probe-3 DP layers CPU FP64 split parity (< 1e-11)
    g_dp = torch.Generator(device="cpu").manual_seed(777)
    x_dp = torch.randn(1, 24, model.cfg.d_model, generator=g_dp, dtype=torch.float64)
    h_dp = torch.randn(1, 24, model.cfg.d_model, generator=g_dp, dtype=torch.float64)
    dp_fp64_max = 0.0
    for dp_l in cpu_m64.dp_layers:
        y_f = dp_l(x_dp, h_dp)
        st_dp = dp_l.init_stream_state(1, torch.device("cpu"), torch.float64)
        y_p = dp_l.prefill_with_state(x_dp[:, :12], h_dp[:, :12], st_dp)
        y_s = [dp_l.step(x_dp[:, t], h_dp[:, t], st_dp).unsqueeze(1) for t in range(12, 24)]
        y_sp = torch.cat([y_p] + y_s, dim=1)
        dp_fp64_max = max(dp_fp64_max, float((y_f - y_sp).abs().max().item()))
    assert dp_fp64_max < 1e-11, f"[{arm} dp_layers CPU FP64] split err >= 1e-11: {dp_fp64_max:.3e}"

    # 3. Live BF16 state byte count (for exact +0 B RAM delta proof)
    st_bf16 = cpu_eng.init_state(1, torch.device("cpu"), torch.bfloat16)
    live_bf16_bytes = int(st_bf16.memory_bytes())
    del cpu_m, cpu_m64

    # 4. O(1) RAM invariance L=128 -> L=1024
    xb_1k, _ = sample_memmap_batch(val_mm, 1, 1024, np.random.default_rng(7001), device)
    _, st_128 = eng.prefill(xb_1k[:, :128])
    _, st_1024 = eng.prefill(xb_1k)
    b128 = int(st_128.memory_bytes())
    b1024 = int(st_1024.memory_bytes())
    assert b128 == b1024, f"[{arm}] Ring1024 RAM grew L=128 -> L=1024: {b128} -> {b1024}"

    all_ok = (
        all_ok
        and (c_full_mean < 2e-5)
        and (c_sp_mean < 2e-5)
        and (c_full_rel < 2e-5)
        and (c_sp_rel < 2e-5)
        and (c_full_max < 5e-5)
        and (c_sp_max < 5e-5)
        and (c_arg == 100.0)
        and (fp64_full_err < 1e-11)
        and (fp64_sp_err < 5e-6)
        and (dp_fp64_max < 1e-11)
        and (b128 == b1024)
    )
    out["cpu_fp32_b2_max_abs_diff"] = round(c_full_max, 8)
    out["cpu_fp32_b2_split_max_abs_diff"] = round(c_sp_max, 8)
    out["cpu_fp32_b2_split_mean_abs_diff"] = round(c_sp_mean, 9)
    out["cpu_fp32_b2_split_rel_diff"] = round(c_sp_rel, 8)
    out["cpu_fp32_b2_argmax_match_pct"] = round(c_arg, 4)
    out["cpu_fp64_b1_full_max_abs_diff"] = fp64_full_err
    out["cpu_fp64_b1_split_max_abs_diff"] = fp64_sp_err
    out["dp_layers_cpu_fp64_split_max_abs_diff"] = dp_fp64_max
    out["o1_ram_constant_128_to_1024"] = True
    out["live_ring_bytes_bf16"] = live_bf16_bytes
    out["live_ring_kb_bf16"] = round(live_bf16_bytes / 1024.0, 2)
    out["live_ring_kb_fp32"] = round(b1024 / 1024.0, 2)
    out["deployed_ring_kb_bf16"] = round(
        compute_v7_state_cache_kb(model.cfg, 32768, dtype_bytes=2), 2
    )
    out["all_parity_lt_2e5"] = bool(all_ok)
    return out


@torch.no_grad()
def _collect_mor_depth_telemetry(
    model: CalciteV7LM,
    *,
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    s5_suites: dict[str, list] | None,
    tok: ByteBPETokenizer | None,
    device: str,
    seq_len: int,
    smoke: bool,
    icl_hook_records: list[tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    """Measures MoR adaptive depth (`avg_passes`, `p2_active`, `p3_active`) across domains."""
    model.eval()
    model.set_loopcd_omega(0.0)
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()

    def _agg(recs: list[tuple[float, float, float]]) -> dict[str, float]:
        if not recs:
            return {"avg_passes": 1.0, "p2_active_frac": 0.0, "p3_active_frac": 0.0}
        a_t = float(np.mean([r[0] for r in recs]))
        p2 = float(np.mean([r[1] for r in recs]))
        p3 = float(np.mean([r[2] for r in recs]))
        return {
            "avg_passes": round(a_t, 4),
            "p2_active_frac": round(p2, 4),
            "p3_active_frac": round(p3, 4),
        }

    out: dict[str, Any] = {}

    # 1. Val
    rng_v = np.random.default_rng(7301)
    n_b = 2 if smoke else 8
    recs_v: list[tuple[float, float, float]] = []
    for _ in range(n_b):
        xb, _ = sample_memmap_batch(val_mm, 4 if smoke else 8, seq_len, rng_v, device)
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
            _ = model(xb)
        recs_v.append(
            (
                float(model._last_mor_avg_passes),
                float(model._last_mor_p2_active_frac),
                float(model._last_mor_p3_active_frac),
            )
        )
    out["val"] = _agg(recs_v)

    # 2. OW6 domains
    ow_doms: dict[str, Any] = {}
    ow_all: list[tuple[float, float, float]] = []
    for dom, wins in eval_wins.items():
        if not wins:
            continue
        take = wins[: (4 if smoke else 16)]
        xb = torch.tensor([w[:-1] for w in take], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
            _ = model(xb)
        rec = (
            float(model._last_mor_avg_passes),
            float(model._last_mor_p2_active_frac),
            float(model._last_mor_p3_active_frac),
        )
        ow_doms[dom] = _agg([rec])
        ow_all.append(rec)
    out["ow6_mean"] = _agg(ow_all)
    out["ow6_by_domain"] = ow_doms

    # 3. ICL (captured from exact eval_zero_shot_icl forwards when provided)
    if icl_hook_records:
        out["icl_4shot"] = _agg(icl_hook_records)

    # 4. S_5 k=4, 8, 16 (when cognitive suites provided)
    if s5_suites is not None and tok is not None:
        s5_out: dict[str, Any] = {}
        for k_name in ("k4", "k8", "k16"):
            items = s5_suites.get(k_name) or []
            if not items:
                continue
            take = items[: (4 if smoke else 16)]
            seqs: list[list[int]] = []
            for it in take:
                if isinstance(it, dict):
                    txt = str(it.get("prompt", "")) + str(it.get("target", ""))
                    ids_i = tok.encode(txt)
                elif isinstance(it, (tuple, list)) and len(it) >= 2:
                    p0 = it[0]
                    ids_i = list(p0) if isinstance(p0, (list, tuple)) else tok.encode(str(p0))
                else:
                    ids_i = tok.encode(str(it))
                if ids_i:
                    seqs.append(ids_i[:512])
            if not seqs:
                continue
            max_l = max(len(s) for s in seqs)
            pad_rows = [s + [0] * (max_l - len(s)) for s in seqs]
            xb = torch.tensor(pad_rows, dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                _ = model(xb)
            s5_out[k_name] = _agg(
                [
                    (
                        float(model._last_mor_avg_passes),
                        float(model._last_mor_p2_active_frac),
                        float(model._last_mor_p3_active_frac),
                    )
                ]
            )
        out["s5"] = s5_out

    return out


def _eval_icl_with_mor_capture(
    model: CalciteV7LM, device: str, *, n_samples: int, k_shots: int = 4
) -> tuple[dict[str, Any], list[tuple[float, float, float]]]:
    recs: list[tuple[float, float, float]] = []

    def _hook(_mod: torch.nn.Module, _inp: Any, _out: Any) -> None:
        recs.append(
            (
                float(model._last_mor_avg_passes),
                float(model._last_mor_p2_active_frac),
                float(model._last_mor_p3_active_frac),
            )
        )

    h = model.register_forward_hook(_hook)
    try:
        res = eval_zero_shot_icl(model, device=device, n_samples=n_samples, k_shots=k_shots)
    finally:
        h.remove()
    return res, recs


def _train_p3_arm(
    arm: str,
    arm_key: str,
    *,
    track: str,
    train_mm: np.ndarray,
    router_state: dict[str, torch.Tensor],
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
    cfg = build_calcite_v7_probe3_config(
        arm,
        "S1_5M",
        store_max_entries=None,
        n_h=4,
        loopcd_omega=0.0,
        smoke=smoke,
    )
    model = CalciteV7LM(cfg).to(device)
    model.byte_chunker.load_frozen_router(router_state)
    router_snap = _snapshot_v5_router_params(model)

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
        f"init_ce={gate2['init_ce']} | live_grads={gate2['live_finite_grad_tensors']}/{gate2['trainable_params_tensors']}",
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
    mor_history: dict[int, dict[str, float]] = {}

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
                    print(f"  [OOM adapt] {arm_key} step={step}: mbs -> {cur_mbs}", flush=True)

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
                ce_history[step] = round(ce_v, 4)
                grad_norms[step] = round(gn_v, 3)
                mor_str = ""
                if cfg.mor_max_passes > 1:
                    mor_history[step] = {
                        "avg_passes": round(float(model._last_mor_avg_passes), 4),
                        "p2_active": round(float(model._last_mor_p2_active_frac), 4),
                        "p3_active": round(float(model._last_mor_p3_active_frac), 4),
                    }
                    mor_str = (
                        f" | avgT={model._last_mor_avg_passes:.3f} "
                        f"(p2={model._last_mor_p2_active_frac:.2f}, p3={model._last_mor_p3_active_frac:.2f})"
                    )
                print(
                    f"  [{arm_key:26s}] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | gn={gn_v:6.3f}{mor_str} | elapsed={time.perf_counter()-t_train0:5.1f}s",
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
    router_mut_diff = _assert_v5_router_unchanged(model, router_snap, arm_key)

    del opt
    model.byte_chunker.lock_router(True)
    model.eval()
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    train_info = {
        "arm": arm_key,
        "probe3_arm": arm,
        "mor_max_passes": int(cfg.mor_max_passes),
        "n_swa_blocks": int(cfg.n_swa_blocks),
        "n_dp_layers": len(cfg.mem_after_swa),
        "params_total": n_params,
        "params_trainable": n_trainable,
        "compiled": False,
        "router_max_abs_diff": router_mut_diff,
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
        "mor_train_history": mor_history,
        "step1_digest": batch_digests[0],
        "last_digest": batch_digests[-1],
    }
    return model, cfg, train_info, batch_digests


def _eval_p3_track_3a(
    arm: str,
    arm_key: str,
    model: CalciteV7LM,
    cfg: CalciteV7Config,
    train_meta: dict[str, Any],
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    device: str,
    seq_len: int,
    smoke: bool,
    rope_32k_kb: float,
    sd_cpu: dict[str, torch.Tensor],
) -> dict[str, Any]:
    spec = TIER_SPECS["S1_5M"]
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    model.eval()
    model.set_loopcd_omega(0.0)

    n_val_b = 4 if smoke else 32
    bs_val = 4 if smoke else spec.val_eval_bs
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
        n_batches=2 if smoke else 12,
        batch_size_ood=2 if smoke else 4,
        reuse_l_in_bpb=val_bpb,
    )
    ow6 = eval_openweb_6domains_any_byte_lm(
        model, eval_wins, device=device, batch_size=8 if smoke else spec.ow6_eval_bs
    )
    long_ctx = _eval_long_context_safe(
        model, val_mm, device=device, lengths=(256, 512) if smoke else (2048, 8192, 32768)
    )
    icl_n = 4 if smoke else 24
    if arm == "mor_t3":
        icl_res, icl_mor_recs = _eval_icl_with_mor_capture(model, device, n_samples=icl_n, k_shots=4)
    else:
        icl_res = eval_zero_shot_icl(model, device=device, n_samples=icl_n, k_shots=4)
        icl_mor_recs = []

    para_zero = eval_paraphrase_suite(
        model,
        val_mm,
        device=device,
        lengths=(512,) if smoke else (512, 1500),
        n_samples=4 if smoke else 16,
        val_len=4 if smoke else 8,
    )
    cache_info = _compute_v7_32k_cache_info(
        model, cfg, "v7_ring", val_mm, device, smoke, rope_32k_kb
    )
    decode_bench = _benchmark_p3_decode(model, "v7_ring", device=device, smoke=smoke)
    parity_info = _audit_p3_stream_parity(model, arm, val_mm, device, smoke=smoke)
    dp_tel = _collect_dp_telemetry(model, val_mm, device, smoke=smoke)

    mor_tel: dict[str, Any] | None = None
    loopcd_sweep_3a: dict[str, Any] | None = None
    unbounded_icl: dict[str, Any] | None = None
    if arm == "mor_t3":
        mor_tel = _collect_mor_depth_telemetry(
            model,
            val_mm=val_mm,
            eval_wins=eval_wins,
            s5_suites=None,
            tok=None,
            device=device,
            seq_len=seq_len,
            smoke=smoke,
            icl_hook_records=icl_mor_recs,
        )
        # Isolated test-time LoopCD-Hidden sweep on FIXED weights (omega in [0.0, 0.10, 0.20, 0.30])
        sweep: dict[str, Any] = {}
        try:
            for om in LOOPCD_OMEGAS:
                k_om = f"omega_{om:.2f}"
                if om == 0.0:
                    sweep[k_om] = {
                        "omega": om,
                        "val_bpb": val_bpb,
                        "ow6_mean_bpb": ow6["mean_openweb_bpb"],
                        "ow6_emoji_bpb": (ow6.get("domains") or {}).get("Emoji_4Byte"),
                        "icl_bpb": icl_res["mean_target_bpb"],
                        "icl_acc_pct": icl_res["mean_byte_acc_pct"],
                    }
                    continue
                model.set_loopcd_omega(om)
                v_om = eval_val_memmap_bpb(
                    model, val_mm, seq_len, n_batches=n_val_b, batch_size=bs_val, device=device
                )
                ow_om = eval_openweb_6domains_any_byte_lm(
                    model, eval_wins, device=device, batch_size=8 if smoke else spec.ow6_eval_bs
                )
                icl_om = eval_zero_shot_icl(model, device=device, n_samples=icl_n, k_shots=4)
                sweep[k_om] = {
                    "omega": om,
                    "val_bpb": v_om,
                    "ow6_mean_bpb": ow_om["mean_openweb_bpb"],
                    "ow6_emoji_bpb": (ow_om.get("domains") or {}).get("Emoji_4Byte"),
                    "icl_bpb": icl_om["mean_target_bpb"],
                    "icl_acc_pct": icl_om["mean_byte_acc_pct"],
                }
        finally:
            model.set_loopcd_omega(0.0)
        loopcd_sweep_3a = sweep

        # Unbounded store completeness check on MoR_T3
        unb_m, _ = _make_p3_copy(sd_cpu, arm, store_max_entries=None, device=device, smoke=smoke)
        unbounded_icl = eval_zero_shot_icl(unb_m, device=device, n_samples=icl_n, k_shots=4)
        del unb_m
        if device == "cuda":
            torch.cuda.empty_cache()

    l2k_key = "bpb_L512" if smoke else "bpb_L2048"
    l8k_v = long_ctx.get("L_8192") or {}
    l32k_v = long_ctx.get("L_32768") or {}
    print(
        f"  [3A S1_5M EVAL {arm_key:26s}] Val={val_bpb:.4f} OW6={ow6['mean_openweb_bpb']:.4f} "
        f"L2K={extrap.get(l2k_key)} L8K={l8k_v.get('bpb')} L32K={l32k_v.get('bpb')} | "
        f"ICL={icl_res['mean_target_bpb']}BPB ({icl_res['mean_byte_acc_pct']}%) | "
        f"32K_KB={cache_info['cache_32k_kb_bf16']} | "
        f"dec_gpu={((decode_bench.get('gpu') or {}).get('decode_bps'))}B/s",
        flush=True,
    )
    res_out: dict[str, Any] = {
        "arm": arm_key,
        "train": train_meta,
        "cache_32k": cache_info,
        "live_decode_throughput": decode_bench,
        "streaming_parity": parity_info,
        "delta_product_telemetry": dp_tel,
        "eval": {
            "val_bpb": val_bpb,
            "two_sigma_bpb": round(2.0 * sem, 5),
            "phase_m_ref_two_sigma_bpb": TWO_SIGMA_REF_BPB,
            "extrap": extrap,
            "openweb_6": ow6,
            "long_context": long_ctx,
            "zero_shot_icl": icl_res,
            "zero_shot_paraphrase": para_zero,
        },
    }
    if mor_tel is not None:
        res_out["mor_depth_telemetry"] = mor_tel
    if loopcd_sweep_3a is not None:
        res_out["loopcd_hidden_sweep_3a"] = loopcd_sweep_3a
    if unbounded_icl is not None:
        res_out["unbounded_store_icl"] = unbounded_icl
    return res_out


def _eval_p3_track_3b(
    arm: str,
    arm_key: str,
    model: CalciteV7LM,
    cfg: CalciteV7Config,
    train_meta: dict[str, Any],
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    s5_suites: dict[str, list],
    ov_suites: dict[str, list],
    trap_suites: dict[str, list],
    tok: ByteBPETokenizer,
    device: str,
    smoke: bool,
    rope_32k_kb: float,
    sd_cpu: dict[str, torch.Tensor],
) -> dict[str, Any]:
    spec = TIER_SPECS["S1_5M"]
    model.eval()
    model.set_loopcd_omega(0.0)
    para_lengths = (256, 512) if smoke else (512, 1500, 4096, 8192)
    para_n = 4 if smoke else 16
    para_vlen = 4 if smoke else 8

    para = eval_paraphrase_suite(
        model, val_mm, device=device, lengths=para_lengths, n_samples=para_n, val_len=para_vlen
    )
    cog = eval_cognitive_v2(
        model, tok, s5_suites, ov_suites, trap_suites, device=device, batch_size=8 if smoke else 24
    )
    val_bpb = eval_val_memmap_bpb(
        model,
        val_mm,
        256 if smoke else 512,
        n_batches=4 if smoke else 24,
        batch_size=4 if smoke else spec.val_eval_bs,
        device=device,
    )
    ow6 = eval_openweb_6domains_any_byte_lm(
        model, eval_wins, device=device, batch_size=8 if smoke else spec.ow6_eval_bs
    )
    cache_info = _compute_v7_32k_cache_info(
        model, cfg, "v7_ring", val_mm, device, smoke, rope_32k_kb
    )
    parity_info = _audit_p3_stream_parity(model, arm, val_mm, device, smoke=smoke)
    dp_tel = _collect_dp_telemetry(model, val_mm, device, smoke=smoke)

    mor_tel: dict[str, Any] | None = None
    loopcd_sweep_3b: dict[str, Any] | None = None
    unbounded_para: dict[str, Any] | None = None
    if arm == "mor_t3":
        mor_tel = _collect_mor_depth_telemetry(
            model,
            val_mm=val_mm,
            eval_wins=eval_wins,
            s5_suites=s5_suites,
            tok=tok,
            device=device,
            seq_len=256 if smoke else 512,
            smoke=smoke,
        )
        # Isolated LoopCD-Hidden sweep on FIXED Cog weights (omega in [0.0, 0.10, 0.20, 0.30])
        l_target = 512 if smoke else 1500
        l_key = f"L_{l_target}"
        sweep_b: dict[str, Any] = {}
        try:
            for om in LOOPCD_OMEGAS:
                k_om = f"omega_{om:.2f}"
                if om == 0.0:
                    sm0 = para["summary_by_length"].get(l_key) or {}
                    sweep_b[k_om] = {
                        "omega": om,
                        "s5_k4_pct": round(float(cog["s5"]["k4"]["exact_pct"]), 2),
                        "s5_k8_pct": round(float(cog["s5"]["k8"]["exact_pct"]), 2),
                        "s5_k16_pct": round(float(cog["s5"]["k16"]["exact_pct"]), 2),
                        "needle_exact_pct": sm0.get("needle_exact_pct"),
                        "ov_new_exact_pct": sm0.get("ov_new_exact_pct"),
                        "ov_stale_exact_pct": sm0.get("ov_stale_exact_pct"),
                        "trap_refusal_pct": sm0.get("trap_refusal_pct"),
                        "val_bpb": val_bpb,
                    }
                    continue
                model.set_loopcd_omega(om)
                p_om = eval_paraphrase_suite(
                    model,
                    val_mm,
                    device=device,
                    lengths=(l_target,),
                    n_samples=para_n,
                    val_len=para_vlen,
                )
                c_om = eval_cognitive_v2(
                    model,
                    tok,
                    s5_suites,
                    ov_suites,
                    trap_suites,
                    device=device,
                    batch_size=8 if smoke else 24,
                )
                v_om = eval_val_memmap_bpb(
                    model,
                    val_mm,
                    256 if smoke else 512,
                    n_batches=4 if smoke else 24,
                    batch_size=4 if smoke else spec.val_eval_bs,
                    device=device,
                )
                sm_om = p_om["summary_by_length"].get(l_key) or {}
                sweep_b[k_om] = {
                    "omega": om,
                    "s5_k4_pct": round(float(c_om["s5"]["k4"]["exact_pct"]), 2),
                    "s5_k8_pct": round(float(c_om["s5"]["k8"]["exact_pct"]), 2),
                    "s5_k16_pct": round(float(c_om["s5"]["k16"]["exact_pct"]), 2),
                    "needle_exact_pct": sm_om.get("needle_exact_pct"),
                    "ov_new_exact_pct": sm_om.get("ov_new_exact_pct"),
                    "ov_stale_exact_pct": sm_om.get("ov_stale_exact_pct"),
                    "trap_refusal_pct": sm_om.get("trap_refusal_pct"),
                    "val_bpb": v_om,
                }
        finally:
            model.set_loopcd_omega(0.0)
        loopcd_sweep_3b = sweep_b

        unb_m, _ = _make_p3_copy(sd_cpu, arm, store_max_entries=None, device=device, smoke=smoke)
        unbounded_para = eval_paraphrase_suite(
            unb_m, val_mm, device=device, lengths=para_lengths, n_samples=para_n, val_len=para_vlen
        )
        del unb_m
        if device == "cuda":
            torch.cuda.empty_cache()

    sm = para["summary_by_length"]
    l1500 = sm.get("L_1500") or sm.get("L_512") or {}
    l8192 = sm.get("L_8192") or {}
    s5 = cog["s5"]
    s5_k2 = float(s5["k2"]["exact_pct"])
    s5_k4 = float(s5["k4"]["exact_pct"])
    s5_k8 = float(s5["k8"]["exact_pct"])
    s5_k16 = float(s5["k16"]["exact_pct"])
    ov_l = float(cog["overwrite"]["ood_long"]["exact_pct"])
    trap_l = float(cog["trap"]["ood_long"]["exact_pct"])
    sel_f1_l = float(cog["selective_f1_ood_long"])
    print(
        f"  [3B S1_5M EVAL {arm_key:26s}] S5={s5_k2:.1f}/{s5_k4:.1f}/{s5_k8:.1f}/{s5_k16:.1f}% | "
        f"Ndl@1500={l1500.get('needle_exact_pct')}% (b={l1500.get('needle_byte_pct')}%) "
        f"OV={l1500.get('ov_new_exact_pct')}%/{l1500.get('ov_stale_exact_pct')}% "
        f"Trap={l1500.get('trap_refusal_pct')}% | Ndl@8192={l8192.get('needle_exact_pct')}% | "
        f"Val={val_bpb:.4f}",
        flush=True,
    )
    res_out: dict[str, Any] = {
        "arm": arm_key,
        "train": train_meta,
        "cache_32k": cache_info,
        "streaming_parity": parity_info,
        "delta_product_telemetry": dp_tel,
        "eval": {
            "paraphrase": para,
            "cognitive": cog,
            "s5_k2_pct": round(s5_k2, 2),
            "s5_k4_pct": round(s5_k4, 2),
            "s5_k8_pct": round(s5_k8, 2),
            "s5_k16_pct": round(s5_k16, 2),
            "ov_l_pct": round(ov_l, 2),
            "trap_l_pct": round(trap_l, 2),
            "selective_f1_ood_long": round(sel_f1_l, 2),
            "val_bpb": val_bpb,
            "openweb_6": ow6,
        },
    }
    if mor_tel is not None:
        res_out["mor_depth_telemetry"] = mor_tel
    if loopcd_sweep_3b is not None:
        res_out["loopcd_hidden_sweep_3b"] = loopcd_sweep_3b
    if unbounded_para is not None:
        res_out["unbounded_store_paraphrase"] = unbounded_para
    return res_out


def _compute_probe3_gates(payload: dict[str, Any]) -> dict[str, Any]:
    arms_3a = (payload.get("track_3a_pure_lm") or {}).get("arms") or {}
    arms_3b = (payload.get("track_3b_paired_cog_paraphrase") or {}).get("arms") or {}

    iso_3a = arms_3a.get("Calcite_v7_P3_IsoParam_T1")
    mor_3a = arms_3a.get("Calcite_v7_P3_MoR_T3")
    flp_3a = arms_3a.get("Calcite_v7_P3_IsoFLOP_T1")
    iso_3b = arms_3b.get("Calcite_v7_P3_IsoParam_T1")
    mor_3b = arms_3b.get("Calcite_v7_P3_MoR_T3")
    flp_3b = arms_3b.get("Calcite_v7_P3_IsoFLOP_T1")

    g: dict[str, Any] = {}
    if iso_3a is not None and mor_3a is not None:
        b_iso = (iso_3a.get("streaming_parity") or {}).get("live_ring_bytes_bf16")
        b_mor = (mor_3a.get("streaming_parity") or {}).get("live_ring_bytes_bf16")
        delta_b = (int(b_mor) - int(b_iso)) if (b_iso is not None and b_mor is not None) else None
        g["mor_ram_delta_bytes"] = delta_b
        g["mor_zero_byte_ram_delta"] = bool(delta_b == 0)
        g["val_3a_mor_vs_isoparam_delta"] = round(
            float(mor_3a["eval"]["val_bpb"]) - float(iso_3a["eval"]["val_bpb"]), 4
        )
        if flp_3a is not None:
            g["val_3a_mor_vs_isoflop_delta"] = round(
                float(mor_3a["eval"]["val_bpb"]) - float(flp_3a["eval"]["val_bpb"]), 4
            )
    if iso_3b is not None and mor_3b is not None:
        g["s5_k8_mor_vs_isoparam_delta"] = round(
            float(mor_3b["eval"]["s5_k8_pct"]) - float(iso_3b["eval"]["s5_k8_pct"]), 2
        )
        g["s5_k16_mor_vs_isoparam_delta"] = round(
            float(mor_3b["eval"]["s5_k16_pct"]) - float(iso_3b["eval"]["s5_k16_pct"]), 2
        )
        if flp_3b is not None:
            g["s5_k8_mor_vs_isoflop_delta"] = round(
                float(mor_3b["eval"]["s5_k8_pct"]) - float(flp_3b["eval"]["s5_k8_pct"]), 2
            )
            g["s5_k16_mor_vs_isoflop_delta"] = round(
                float(mor_3b["eval"]["s5_k16_pct"]) - float(flp_3b["eval"]["s5_k16_pct"]), 2
            )

    all_par_ok = True
    for sec in (arms_3a, arms_3b):
        for a_val in sec.values():
            p = a_val.get("streaming_parity") or {}
            if not (p.get("all_parity_lt_2e5") and p.get("o1_ram_constant_128_to_1024")):
                all_par_ok = False
    g["all_arms_stream_parity_ok"] = bool(all_par_ok and bool(arms_3a or arms_3b))
    if mor_3a is not None and mor_3a.get("mor_depth_telemetry"):
        g["mor_3a_val_avg_passes"] = mor_3a["mor_depth_telemetry"]["val"]["avg_passes"]
    if mor_3b is not None and mor_3b.get("mor_depth_telemetry"):
        g["mor_3b_val_avg_passes"] = mor_3b["mor_depth_telemetry"]["val"]["avg_passes"]
    return g


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Phase R Probe 3: Calcite v7 Middle-Cycle MoR + BlockAttnRes + LoopCD-Hidden (S1_5M)"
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
                "smoke_probe3_s1_5m_mor_attnres.json"
                if args.smoke
                else "probe3_s1_5m_mor_attnres.json"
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
        "track_3a_ow6_bpb": base_3a_arm["eval"]["openweb_6"]["mean_openweb_bpb"],
        "track_3a_icl_bpb": base_3a_arm["eval"]["zero_shot_icl"]["mean_target_bpb"],
        "track_3b_step1_digest": base_3b_arm["train"]["step1_digest"],
        "track_3b_last_digest": base_3b_arm["train"]["last_digest"],
        "track_3b_val_bpb": base_3b_arm["eval"]["val_bpb"],
        "track_3b_s5": {
            k: base_3b_arm["eval"]["cognitive"]["s5"][k]["exact_pct"]
            for k in ("k2", "k4", "k8", "k16")
        },
        "track_3b_needle_1500_exact_pct": base_3b_arm["eval"]["paraphrase"]["summary_by_length"][
            "L_1500"
        ]["needle_exact_pct"],
    }

    p1_ref: dict[str, Any] | None = None
    if PROBE1_REF_JSON.is_file():
        p1_j = json.loads(PROBE1_REF_JSON.read_text(encoding="utf-8"))
        p1_3a = (p1_j.get("track_3a_pure_lm") or {}).get("arms", {}).get(
            "Calcite_v7_P1_nh4_Ring1024_5M_1phase"
        )
        p1_3b = (p1_j.get("track_3b_paired_cog_paraphrase") or {}).get("arms", {}).get(
            "Calcite_v7_P1_nh4_Ring1024_5M_1phase"
        )
        if p1_3a is not None and p1_3b is not None:
            p1_ref = {
                "source_json": str(PROBE1_REF_JSON.relative_to(ROOT_DIR)),
                "arm": "Calcite_v7_P1_nh4_Ring1024_5M_1phase",
                "params_total": p1_3a["train"]["params_total"],
                "ring1024_32k_kb_bf16": p1_3a["cache_32k"]["cache_32k_kb_bf16"],
                "track_3a_val_bpb": p1_3a["eval"]["val_bpb"],
                "track_3a_ow6_bpb": p1_3a["eval"]["openweb_6"]["mean_openweb_bpb"],
                "track_3a_icl_bpb": p1_3a["eval"]["zero_shot_icl"]["mean_target_bpb"],
                "track_3a_icl_acc_pct": p1_3a["eval"]["zero_shot_icl"]["mean_byte_acc_pct"],
                "track_3b_s5": {
                    k: p1_3b["eval"]["cognitive"]["s5"][k]["exact_pct"]
                    for k in ("k2", "k4", "k8", "k16")
                },
                "track_3b_needle_1500_exact_pct": p1_3b["eval"]["paraphrase"][
                    "summary_by_length"
                ]["L_1500"]["needle_exact_pct"],
                "track_3b_ov_1500_new_pct": p1_3b["eval"]["paraphrase"]["summary_by_length"][
                    "L_1500"
                ]["ov_new_exact_pct"],
                "track_3b_ov_1500_stale_pct": p1_3b["eval"]["paraphrase"]["summary_by_length"][
                    "L_1500"
                ]["ov_stale_exact_pct"],
                "track_3b_trap_1500_pct": p1_3b["eval"]["paraphrase"]["summary_by_length"][
                    "L_1500"
                ]["trap_refusal_pct"],
            }

    tok = ByteBPETokenizer(merges=[])
    train_bin, val_bin = ensure_phase_k_corpus(args.data_dir)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)
    assert FROZEN_ROUTER_PATH.is_file(), f"Missing frozen UTF-8 router: {FROZEN_ROUTER_PATH}"
    router_state = torch.load(FROZEN_ROUTER_PATH, map_location="cpu", weights_only=True)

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
        "phase": "Phase_R_Probe3_Calcite_v7_MoR_BlockAttnRes_LoopCD",
        "tier": "S1_5M",
        "arms": [a[1] for a in ARM_SPECS],
        "loopcd_omegas": list(LOOPCD_OMEGAS),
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
    if p1_ref is not None:
        payload["baseline_v7_p1_nh4"] = p1_ref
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
            assert exp_d1 == base_ref["track_3a_step1_digest"], (
                f"Track 3A step1 digest drift: {exp_d1} != {base_ref['track_3a_step1_digest']}"
            )
            assert exp_d_last == base_ref["track_3a_last_digest"], (
                f"Track 3A last digest drift: {exp_d_last} != {base_ref['track_3a_last_digest']}"
            )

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
            payload["probe3_gates"] = _compute_probe3_gates(payload)
            save_json_atomic(out_path, payload)

        for arm, arm_key, ckpt_tag in ARM_SPECS:
            ckpt_p = PHASE_R_OUT_DIR / f"probe3_s1_5m_{ckpt_tag}_lm.pt"
            if args.resume and arm_key in arms_out:
                tr_s = arms_out[arm_key].get("train") or {}
                assert tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last
                print(f"\n[Resume Track 3A] Skipping finished `{arm_key}`.", flush=True)
                continue

            if args.resume and (not args.smoke) and ckpt_p.is_file():
                blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                tr_s = (blob.get("meta") or {}).get("train_meta") or {}
                if tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last:
                    print(f"\n[Resume Track 3A] Loaded verified ckpt `{ckpt_p.name}` for eval.", flush=True)
                    sd_cpu = blob["state_dict"]
                    train_meta = tr_s
                    ring_m, ring_cfg = _make_p3_copy(
                        sd_cpu, arm, store_max_entries=1024, device=device, smoke=False
                    )
                    arms_out[arm_key] = _eval_p3_track_3a(
                        arm,
                        arm_key,
                        ring_m,
                        ring_cfg,
                        train_meta,
                        val_mm,
                        eval_wins,
                        device,
                        seq_len,
                        False,
                        rope_32k_kb,
                        sd_cpu,
                    )
                    del ring_m, sd_cpu, blob
                    gc.collect()
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    _flush_3a()
                    continue

            model, _cfg_tr, train_meta, digests = _train_p3_arm(
                arm,
                arm_key,
                track="lm",
                train_mm=train_mm,
                router_state=router_state,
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

            ring_m, ring_cfg = _make_p3_copy(
                sd_cpu, arm, store_max_entries=1024, device=device, smoke=bool(args.smoke)
            )
            if not args.smoke:
                save_v7_checkpoint(
                    ckpt_p,
                    ring_m,
                    meta={
                        "tier": "S1_5M",
                        "probe3_arm": arm,
                        "track": "lm",
                        "seed": int(args.seed),
                        "train_meta": train_meta,
                    },
                )

            arms_out[arm_key] = _eval_p3_track_3a(
                arm,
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
                sd_cpu,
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
            assert exp_d1 == base_ref["track_3b_step1_digest"], (
                f"Track 3B step1 digest drift: {exp_d1} != {base_ref['track_3b_step1_digest']}"
            )
            assert exp_d_last == base_ref["track_3b_last_digest"], (
                f"Track 3B last digest drift: {exp_d_last} != {base_ref['track_3b_last_digest']}"
            )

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
            payload["probe3_gates"] = _compute_probe3_gates(payload)
            save_json_atomic(out_path, payload)

        for arm, arm_key, ckpt_tag in ARM_SPECS:
            ckpt_p = PHASE_R_OUT_DIR / f"probe3_s1_5m_{ckpt_tag}_cog.pt"
            if args.resume and arm_key in arms_out_3b:
                tr_s = arms_out_3b[arm_key].get("train") or {}
                assert tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last
                print(f"\n[Resume Track 3B] Skipping finished `{arm_key}`.", flush=True)
                continue

            model, _cfg_tr, train_meta, digests = _train_p3_arm(
                arm,
                arm_key,
                track="cog",
                train_mm=train_mm,
                router_state=router_state,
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

            ring_m, ring_cfg = _make_p3_copy(
                sd_cpu, arm, store_max_entries=1024, device=device, smoke=bool(args.smoke)
            )
            if not args.smoke:
                save_v7_checkpoint(
                    ckpt_p,
                    ring_m,
                    meta={
                        "tier": "S1_5M",
                        "probe3_arm": arm,
                        "track": "cog",
                        "seed": int(args.seed),
                        "train_meta": train_meta,
                    },
                )

            arms_out_3b[arm_key] = _eval_p3_track_3b(
                arm,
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
                sd_cpu,
            )
            del ring_m, sd_cpu
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            _flush_3b()

    payload["meta"]["elapsed_s"] = round(time.perf_counter() - t0_all, 1)
    gates = _compute_probe3_gates(payload)
    payload["probe3_gates"] = gates
    if gates.get("mor_ram_delta_bytes") is not None:
        assert int(gates["mor_ram_delta_bytes"]) == 0, (
            f"MoR added streaming RAM bytes: {gates['mor_ram_delta_bytes']}"
        )
    save_json_atomic(out_path, payload)
    print(
        f"\n[PHASE R PROBE 3 COMPLETE] elapsed={payload['meta']['elapsed_s']}s | Saved -> {out_path}",
        flush=True,
    )
    print(json.dumps(gates, indent=2), flush=True)


if __name__ == "__main__":
    main()
