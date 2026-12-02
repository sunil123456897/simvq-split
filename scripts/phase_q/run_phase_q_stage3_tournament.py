"""
Phase Q (`Calcite v5 / Calcite v6-DensePtr v3`) Stage 3:
Unified Paired 1-Phase Tournament Runner (`S1_5M` & `S2_25M`, `scripts/run_phase_q_stage3_tournament.py`).

Strict compliance with `Calcite v5` One-Run Law:
- **Zero-Cheat Isolation:** `calcite_v5/`, `calcite_v2/`, `simvq_split/`, `experiments/`, `kernels/`
  remain untouched (`0`-byte diff on all frozen paths).
- **One-Run Law:** ALL 4 trained arms per tier train from random init in ONE stationary
  phase (`use_compile=False`), ONE optimizer (`MuonAdamWHybrid`, `woodbury_lr_mult=1.0`,
  `protect_crystal=False`), ZERO layer-freeze schedules, ZERO module bypasses.
  - Trained arms (`RoPE`, `HybridDeltaSWA`, `Calcite_v4`, `Calcite_v5_Unbounded`)
  - Zero-retraining edge arm (`Calcite_v5_Ring1024`) loaded into `store_max_entries=1024`.
- **Dynamic Tier Calibration & Resume Safety:** Reference `32K` KV cache for `RoPE` is computed
  from the active tier via `compute_rope_cache_kb(cfg_r, 32768)`. Both tracks enforce 100%
  bit-identical per-step SHA-256 batch digests, atomic JSON flushes per arm, and `--resume`.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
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
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    FROZEN_ROUTER_PATH,
    PHASE_Q_OUT_DIR,
    BatchPrefetcher,
    ByteBPETokenizer,
    CalciteV5Config,
    CalciteV5LM,
    CalciteV5StreamEngine,
    StratifiedSystem1Batcher,
    build_calcite_v5_tier_config,
    build_disjoint_openweb_corpora,
    build_eval_bundles,
    compute_v5_state_cache_kb,
    ensure_phase_k_corpus,
    eval_cognitive_v2,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_paraphrase_suite,
    eval_val_memmap_bpb,
    eval_zero_shot_icl,
    has_usable_cuda,
    load_frozen_router_into,
    load_gsm8k_corpora,
    load_utf8_corpus_array,
    sample_memmap_batch,
    save_json_atomic,
    save_v5_checkpoint,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_v2 import (  # noqa: E402
    CalciteStreamEngine,
    CalciteV2LM,
    compute_v2_state_cache_kb,
)
from experiments.scaling_phase_k.byte_baselines import (  # noqa: E402
    HybridDeltaSWAConfig,
    ScaledHybridDeltaSWALM,
    build_matched_baselines_for_tier,
    compute_hybrid_delta_cache_kb,
    compute_rope_cache_kb,
)
from scripts.colab_phase_k_scaling_runner import (  # noqa: E402
    _assert_router_unchanged,
    _snapshot_router_params,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.inspect_phase_q import _print_track3_summary  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phases_l_p.run_phase_p2_v4_25m_closure import build_calcite_v4_25m_config  # noqa: E402
from scripts.phases_l_p.run_phase_p_5m_tournament import (  # noqa: E402
    TWO_SIGMA_REF_BPB,
    _check_utf8_zero_mid_cuts,
    build_phase_p_5m_config,
)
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
from simvq_split.baselines import BaselineConfig, RoPETransformerLM  # noqa: E402


V4_COMMIT_WEIGHT: float = 0.04
V5_SPARSITY_WEIGHT: float = 1.0


@dataclass(frozen=True)
class Stage3TierSpec:
    tier: str
    phase_label: str
    base_lr: float
    min_lr: float
    muon_lr_mult: float
    weight_decay: float
    micro_bs: int
    val_eval_bs: int
    ow6_eval_bs: int
    arms: tuple[str, str, str, str]
    ring_arm: str
    default_out: str
    default_smoke_out: str
    ckpt_prefix: str
    match_ref: str


TIER_SPECS: dict[str, Stage3TierSpec] = {
    "S1_5M": Stage3TierSpec(
        tier="S1_5M",
        phase_label="Phase_Q_Stage3_5M_Tournament",
        base_lr=1.8e-3,
        min_lr=1.2e-4,
        muon_lr_mult=6.0,
        weight_decay=0.04,
        micro_bs=32,
        val_eval_bs=16,
        ow6_eval_bs=16,
        arms=(
            "RoPE_5M_Muon",
            "HybridDeltaSWA_5M_Muon",
            "Calcite_v4_P4_dca_5M_1phase",
            "Calcite_v5_Unbounded_5M_1phase",
        ),
        ring_arm="Calcite_v5_Ring1024_5M_1phase",
        default_out="stage3_tournament.json",
        default_smoke_out="smoke_stage3_tournament.json",
        ckpt_prefix="stage3_5m_v5",
        match_ref="v4",
    ),
    "S2_25M": Stage3TierSpec(
        tier="S2_25M",
        phase_label="Phase_Q_Stage3_25M_Tournament",
        base_lr=1.2e-3,
        min_lr=8.0e-5,
        muon_lr_mult=5.0,
        weight_decay=0.04,
        micro_bs=16,
        val_eval_bs=8,
        ow6_eval_bs=12,
        arms=(
            "RoPE_25M_Muon",
            "HybridDeltaSWA_25M_Muon",
            "Calcite_v4_25M_1phase",
            "Calcite_v5_Unbounded_25M_1phase",
        ),
        ring_arm="Calcite_v5_Ring1024_25M_1phase",
        default_out="stage3_25m_v6_denseptr_v3_tournament.json",
        default_smoke_out="smoke_stage3_25m_v6_denseptr_v3.json",
        ckpt_prefix="stage3_25m_v5",
        match_ref="v5",
    ),
}


# ---------------------------------------------------------------------------
# Tiered Arm Builders, Stream Parity & Gate-2 Probes
# ---------------------------------------------------------------------------


def _build_v4_config(spec: Stage3TierSpec, smoke: bool):
    if spec.tier == "S1_5M":
        return build_phase_p_5m_config(use_dca=True, dw_bottleneck_ratio=0.5, smoke=smoke)
    return build_calcite_v4_25m_config(smoke=smoke, slots=128 if smoke else 2048)


def _reference_param_target(spec: Stage3TierSpec, smoke: bool) -> int:
    if spec.match_ref == "v4":
        return int(sum(p.numel() for p in CalciteV2LM(_build_v4_config(spec, smoke)).parameters()))
    cfg_v5 = build_calcite_v5_tier_config(
        spec.tier, smoke=smoke, use_semantic_store=True, store_max_entries=None
    )
    return int(sum(p.numel() for p in CalciteV5LM(cfg_v5).parameters()))


def _get_rope_32k_kb(spec: Stage3TierSpec, smoke: bool) -> float:
    target = _reference_param_target(spec, smoke)
    matched = build_matched_baselines_for_tier(spec.tier, target)
    cfg_r = BaselineConfig(**matched["RoPETransformerLM"]["config"])
    if smoke:
        cfg_r.d_model, cfg_r.n_heads, cfg_r.n_layers, cfg_r.d_ff = 128, 2, 4, 256
    return float(compute_rope_cache_kb(cfg_r, 32768))


def _build_arm_model(
    arm_key: str,
    spec: Stage3TierSpec,
    *,
    router_state: dict[str, torch.Tensor],
    device: str,
    smoke: bool,
    seed: int,
) -> tuple[nn.Module, Any, str, dict[str, Any]]:
    target_params = _reference_param_target(spec, smoke)
    matched = build_matched_baselines_for_tier(spec.tier, target_params)
    rope_arm, hybrid_arm, v4_arm, v5_arm = spec.arms

    set_all_seeds(seed)
    if arm_key == rope_arm:
        cfg = BaselineConfig(**matched["RoPETransformerLM"]["config"])
        if smoke:
            cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_ff = 128, 2, 4, 256
        model = RoPETransformerLM(cfg).to(device)
        return model, cfg, "rope", {}

    if arm_key == hybrid_arm:
        cfg = HybridDeltaSWAConfig(**matched["ScaledHybridDeltaSWALM"]["config"])
        if smoke:
            cfg.d_model, cfg.n_heads, cfg.n_swa_pre, cfg.n_delta, cfg.n_swa_post, cfg.d_ff = (
                128, 2, 1, 2, 1, 256
            )
        model = ScaledHybridDeltaSWALM(cfg).to(device)
        return model, cfg, "hybrid", {}

    if arm_key == v4_arm:
        cfg = _build_v4_config(spec, smoke)
        model = CalciteV2LM(cfg).to(device)
        load_frozen_router_into(model, router_state)
        model.set_dca_active(True)
        model.set_bic_active(True)
        snap = _snapshot_router_params(model)
        return model, cfg, "v4", snap

    if arm_key == v5_arm:
        cfg = build_calcite_v5_tier_config(
            spec.tier, smoke=smoke, use_semantic_store=True, store_max_entries=None
        )
        model = CalciteV5LM(cfg).to(device)
        model.byte_chunker.load_frozen_router(router_state)
        snap = _snapshot_v5_router_params(model)
        return model, cfg, "v5", snap

    raise ValueError(f"Unknown trained arm key for {spec.tier}: {arm_key}")


def _make_v5_ring1024_copy(
    v5_sd_cpu: dict[str, torch.Tensor], tier: str, device: str, smoke: bool
) -> tuple[CalciteV5LM, CalciteV5Config]:
    cfg_r = build_calcite_v5_tier_config(
        tier, smoke=smoke, use_semantic_store=True, store_max_entries=1024
    )
    rm = CalciteV5LM(cfg_r).to(device)
    rm.load_state_dict(v5_sd_cpu, strict=True)
    rm.byte_chunker.lock_router(True)
    rm.eval()
    return rm, cfg_r


def _run_unified_gate2_probe(
    model: nn.Module,
    kind: str,
    xb: torch.Tensor,
    yb: torch.Tensor,
    device: str,
    use_amp: bool,
) -> dict[str, Any]:
    model.train()
    model.zero_grad(set_to_none=True)
    if kind == "v4":
        assert isinstance(model, CalciteV2LM)
        model.set_crystal_schedule(1, 1)

    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
        lg = model(xb)
        ce = F.cross_entropy(
            lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100
        )
        if kind == "v4":
            assert isinstance(model, CalciteV2LM)
            loss = ce + V4_COMMIT_WEIGHT * model.get_commitment_loss()
        elif kind == "v5":
            assert isinstance(model, CalciteV5LM)
            loss = ce + V5_SPARSITY_WEIGHT * model.get_sparsity_loss()
        else:
            loss = ce
    loss.backward()

    n_req = 0
    n_nz = 0
    n_nf = 0
    zero_names: list[str] = []
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n_req += 1
        if p.grad is None:
            zero_names.append(nm)
        elif not torch.isfinite(p.grad).all():
            n_nf += 1
        elif float(p.grad.abs().max().item()) > 0.0:
            n_nz += 1
        else:
            zero_names.append(nm)

    model.zero_grad(set_to_none=True)
    assert n_nf == 0, f"Gate-2 non-finite grads ({kind}): {n_nf}"
    if kind == "v4":
        bad_dead = [nm for nm in zero_names if not (nm.startswith("dca_mixers.") and nm.endswith(".norm.weight"))]
        assert not bad_dead, f"Gate-2 dead grads (v4): {bad_dead}"
    else:
        assert n_nz == n_req, f"Gate-2 dead grads ({kind}): {zero_names}"
    return {
        "init_ce": round(float(ce.detach().item()), 4),
        "trainable_params_tensors": n_req,
        "live_finite_grad_tensors": n_nz,
        "zero_grad_tensors": zero_names,
        "all_grads_finite": True,
        "all_grads_live": (n_nz == n_req),
    }


@torch.no_grad()
def _audit_v5_stream_parity(
    model: CalciteV5LM,
    kind: str,
    val_mm: np.ndarray,
    device: str,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """Verifies `stream == forward` parity (`B=1,2`) and Ring-1024 `O(1)` byte invariance."""
    model.eval()
    eng = CalciteV5StreamEngine(model)
    sample_text = (
        "Calcite v5 Semantic Store parity audit: Привет мир! Tokyo 東京 2026 🚀 "
        "Assigned vault token for sector Orion -> 76NT9F6M. "
        "Provide the passkey for Orion: 76NT9F6M\n"
    ) * 6
    seq_check = 128 if smoke else 192
    ids = [b + 3 for b in sample_text.encode("utf-8")[:seq_check]]

    out: dict[str, Any] = {}
    for bs in (1, 2):
        rows = [ids if r == 0 else list(reversed(ids)) for r in range(bs)]
        xb = torch.tensor(rows, dtype=torch.long, device=device)
        lg_fwd = model(xb).float()
        lg_stm, _ = eng.prefill(xb, return_all_logits=True)
        diff = (lg_fwd - lg_stm.float()).abs()
        max_err = float(diff.max().item())
        mean_err = float(diff.mean().item())
        logit_abs_max = float(lg_fwd.abs().max().item())
        rel_err = max_err / max(1.0, logit_abs_max)
        arg_match = float((lg_fwd.argmax(-1) == lg_stm.float().argmax(-1)).float().mean().item() * 100.0)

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

        assert mean_err < 2e-5 and sp_mean < 2e-5, f"[{kind} B={bs}] mean err: {mean_err} / {sp_mean}"
        assert rel_err < 2e-5 and sp_rel < 2e-5, f"[{kind} B={bs}] rel err: {rel_err} / {sp_rel}"
        assert arg_match == 100.0 and sp_arg == 100.0, f"[{kind} B={bs}] argmax mismatch"
        assert max_err < 5e-5 and sp_max < 5e-5, f"[{kind} B={bs}] max err: {max_err} / {sp_max}"

        out[f"bs{bs}_max_abs_diff"] = round(max_err, 8)
        out[f"bs{bs}_mean_abs_diff"] = round(mean_err, 9)
        out[f"bs{bs}_rel_diff"] = round(rel_err, 8)
        out[f"bs{bs}_argmax_match_pct"] = round(arg_match, 4)
        out[f"bs{bs}_split_max_abs_diff"] = round(sp_max, 8)

    if kind == "v5_ring":
        xb_1k, _ = sample_memmap_batch(val_mm, 1, 1024, np.random.default_rng(7001), device)
        _, st_128 = eng.prefill(xb_1k[:, :128])
        _, st_1024 = eng.prefill(xb_1k)
        b128 = int(st_128.memory_bytes())
        b1024 = int(st_1024.memory_bytes())
        assert b128 == b1024, f"Ring1024 RAM grew from L=128 to L=1024: {b128} -> {b1024}"
        out["o1_ram_constant_128_to_1024"] = True
        out["live_ring_kb_fp32"] = round(b1024 / 1024.0, 2)
        out["deployed_ring_kb_bf16"] = round(compute_v5_state_cache_kb(model.cfg, 32768, dtype_bytes=2), 2)
    return out


@torch.inference_mode()
def _eval_long_context_safe(
    model: nn.Module,
    val_mm: np.ndarray,
    device: str,
    lengths: tuple[int, ...] = (2048, 8192, 32768),
) -> dict[str, Any]:
    """
    Preserves exact `rng(4242)` draw order from `eval_long_context_stress` across ALL lengths
    while isolating `OutOfMemoryError` per sequence length (e.g. `RoPE` at `L=32768`).
    """
    model.eval()
    rng = np.random.default_rng(4242)
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device == "cuda" and amp_dtype == torch.bfloat16
    out: dict[str, Any] = {}

    for L in lengths:
        if L + 8 >= len(val_mm):
            continue
        n_seq = 4 if L <= 8192 else 2
        pairs = [sample_memmap_batch(val_mm, 1, L, rng, "cpu") for _ in range(n_seq)]
        x_all_cpu = torch.cat([p[0] for p in pairs], dim=0)
        y_all_cpu = torch.cat([p[1] for p in pairs], dim=0)
        bs_l = min(4, n_seq) if L <= 2048 else (min(2, n_seq) if L <= 8192 else 1)
        span = min(512, L // 2)

        while True:
            try:
                bpb_all, bpb_head, bpb_tail = [], [], []
                for s0 in range(0, n_seq, bs_l):
                    xb = x_all_cpu[s0 : s0 + bs_l].to(device=device, non_blocking=(device == "cuda"))
                    yb = y_all_cpu[s0 : s0 + bs_l].to(device=device, non_blocking=(device == "cuda"))
                    with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                        logits = model(xb)
                    per_tok = (
                        F.cross_entropy(logits.float().transpose(1, 2), yb, reduction="none") / math.log(2.0)
                    )
                    bpb_all.extend(per_tok.mean(dim=1).cpu().tolist())
                    bpb_head.extend(per_tok[:, :span].mean(dim=1).cpu().tolist())
                    bpb_tail.extend(per_tok[:, -span:].mean(dim=1).cpu().tolist())
                out[f"L_{L}"] = {
                    "bpb": round(float(np.mean(bpb_all)), 4),
                    "head_bpb": round(float(np.mean(bpb_head)), 4),
                    "tail_bpb": round(float(np.mean(bpb_tail)), 4),
                    "tail_minus_head": round(float(np.mean(bpb_tail) - np.mean(bpb_head)), 4),
                }
                break
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                if device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if bs_l > 1:
                    bs_l = max(1, bs_l // 2)
                else:
                    out[f"L_{L}"] = {"oom": True}
                    break
    return out


@torch.no_grad()
def _measure_decode_one_device(
    model: nn.Module,
    kind: str,
    dev_str: str,
    prompt_cpu: torch.Tensor,
    gen_len: int,
) -> dict[str, Any]:
    """Times prefill + step-by-step greedy generation on `dev_str` (`cuda` or `cpu`)."""
    model.eval()
    prompt = prompt_cpu.to(dev_str)
    prefill_len = int(prompt.size(1))
    is_cuda = dev_str == "cuda"

    def _run_once() -> tuple[float, float]:
        if kind in ("v4", "v5", "v5_ring"):
            eng = CalciteStreamEngine(model) if kind == "v4" else CalciteV5StreamEngine(model)
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            lg0, st = eng.prefill(prompt, return_all_logits=False)
            if is_cuda:
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            nxt = lg0.argmax(dim=-1)
            for _ in range(gen_len):
                lg, st = eng.step(nxt, st)
                nxt = lg.argmax(dim=-1)
            if is_cuda:
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            return 1000.0 * (t1 - t0), 1000.0 * (t2 - t1)

        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        cur = prompt
        lg0 = model(cur)[:, -1, :]
        if is_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        nxt = lg0.argmax(dim=-1, keepdim=True)
        for _ in range(gen_len):
            cur = torch.cat((cur, nxt), dim=1)
            lg = model(cur)[:, -1, :]
            nxt = lg.argmax(dim=-1, keepdim=True)
        if is_cuda:
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        return 1000.0 * (t1 - t0), 1000.0 * (t2 - t1)

    _ = _run_once()
    pre_ms, dec_ms = _run_once()
    tot_ms = pre_ms + dec_ms
    mode_map = {
        "rope": "full_forward_no_kv_cache",
        "hybrid": "full_forward_no_kv_cache",
        "v4": "o1_streaming_engine",
        "v5": "sparse_store_engine",
        "v5_ring": "o1_ring_store_engine",
    }
    return {
        "decode_mode": mode_map[kind],
        "prefill_bytes": prefill_len,
        "decode_bytes": int(gen_len),
        "prefill_ms": round(pre_ms, 2),
        "decode_ms": round(dec_ms, 2),
        "prefill_bps": round(prefill_len / max(1e-6, pre_ms / 1000.0), 1),
        "decode_bps": round(gen_len / max(1e-6, dec_ms / 1000.0), 1),
        "e2e_bps": round((prefill_len + gen_len) / max(1e-6, tot_ms / 1000.0), 1),
    }


@torch.no_grad()
def _benchmark_live_decode(
    model: nn.Module,
    kind: str,
    device: str,
    *,
    smoke: bool,
) -> dict[str, Any]:
    prefill_len = 64 if smoke else 256
    gen_len = 16 if smoke else 64
    base_txt = (
        "Calcite streaming decode speed audit 2026: "
        "Assigned vault token for sector Orion -> 76NT9F6M. Привет 東京! "
    ) * 8
    ids = [b + 3 for b in base_txt.encode("utf-8")[:prefill_len]]
    prompt_cpu = torch.tensor([ids], dtype=torch.long)

    out: dict[str, Any] = {}
    if device == "cuda":
        out["gpu"] = _measure_decode_one_device(model, kind, "cuda", prompt_cpu, gen_len)

    cpu_copy = copy.deepcopy(model).cpu().float().eval()
    if hasattr(cpu_copy, "set_fast_kernels"):
        cpu_copy.set_fast_kernels(False)
    if hasattr(cpu_copy, "byte_chunker"):
        cpu_copy.byte_chunker.lock_router(True)
    out["cpu"] = _measure_decode_one_device(cpu_copy, kind, "cpu", prompt_cpu, gen_len)
    del cpu_copy
    return out


def _compute_arm_32k_cache_kb(
    eval_model: nn.Module,
    cfg: Any,
    kind: str,
    val_mm: np.ndarray,
    device: str,
    smoke: bool,
    rope_32k_kb: float,
) -> dict[str, Any]:
    if kind == "rope":
        kb = float(compute_rope_cache_kb(cfg, 32768))
        return {"cache_32k_kb_bf16": round(kb, 2), "compression_vs_rope_x": 1.0, "is_o1": False}
    if kind == "hybrid":
        kb = float(compute_hybrid_delta_cache_kb(cfg, 32768))
        return {
            "cache_32k_kb_bf16": round(kb, 2),
            "compression_vs_rope_x": round(rope_32k_kb / max(1e-3, kb), 1),
            "is_o1": True,
        }
    if kind == "v4":
        kb = float(compute_v2_state_cache_kb(cfg, 32768))
        return {
            "cache_32k_kb_bf16": round(kb, 2),
            "compression_vs_rope_x": round(rope_32k_kb / max(1e-3, kb), 1),
            "is_o1": True,
        }
    if kind == "v5_ring":
        kb = float(compute_v5_state_cache_kb(cfg, 32768, dtype_bytes=2))
        return {
            "cache_32k_kb_bf16": round(kb, 2),
            "compression_vs_rope_x": round(rope_32k_kb / max(1e-3, kb), 1),
            "is_o1": True,
        }

    L_meas = 2048 if smoke else 32768
    xb_long, _ = sample_memmap_batch(
        val_mm, 1, min(L_meas, len(val_mm) - 8), np.random.default_rng(7002), device
    )
    with torch.inference_mode():
        _ = eval_model(xb_long)
        assert isinstance(eval_model, CalciteV5LM) and eval_model.semantic_store is not None
        wh = float(eval_model.semantic_store._last_write_rate_hard)
        ws = float(eval_model.semantic_store._last_write_rate_soft)
        _, _, ctx_l = eval_model.byte_chunker.encode_to_chunks(eval_model.tok_emb(xb_long), xb_long)
        mc = int(ctx_l.valid_chunk[0].sum().item())
        nw = int(round(wh * mc))
        est_32k = int(round(nw * (32768.0 / float(xb_long.size(1)))))
    kb = float(
        compute_v5_state_cache_kb(cfg, 32768, dtype_bytes=2, store_entries_override=max(1, est_32k))
    )
    return {
        "cache_32k_kb_bf16": round(kb, 2),
        "write_rate_hard_pct": round(100.0 * wh, 3),
        "write_rate_soft_pct": round(100.0 * ws, 3),
        "est_entries_32k": est_32k,
        "compression_vs_rope_x": round(rope_32k_kb / max(1e-3, kb), 1),
        "is_o1": False,
    }


def _expected_digests(
    *,
    track: str,
    train_mm: np.ndarray,
    total_steps: int,
    batch_size: int,
    seq_len: int,
    seed: int,
    tok: ByteBPETokenizer,
    tr_docs: list[str],
    tr_sents: list[str],
    train_wins: dict[str, list[list[int]]],
) -> tuple[str, str]:
    """Computes exact expected `(step1_digest, last_digest)` without training."""
    if track == "lm":
        rng_data = np.random.default_rng(seed + 1000)
        d1, d_last = "", ""
        for step in range(1, total_steps + 1):
            xb_c, _ = sample_memmap_batch(train_mm, batch_size, seq_len, rng_data, "cpu")
            dig = _batch_digest(xb_c)
            if step == 1:
                d1 = dig
            if step == total_steps:
                d_last = dig
        return d1, d_last

    batcher = StratifiedSystem1Batcher(
        train_mm=train_mm, tr_docs=tr_docs, tr_sents=tr_sents, tok=tok,
        seq_len=seq_len, train_wins=train_wins, seed=seed + 613,
    )
    rng_mix = random.Random(seed + 719)
    rng_perm = np.random.default_rng(seed + 821)
    d1, d_last = "", ""
    for step in range(1, total_steps + 1):
        xb_c, _ = _sample_stage2_para_batch(batcher, train_mm, batch_size, seq_len, rng_mix, rng_perm)
        dig = _batch_digest(xb_c)
        if step == 1:
            d1 = dig
        if step == total_steps:
            d_last = dig
    return d1, d_last


# ---------------------------------------------------------------------------
# Generic 1-Phase Trainer for Track 3A (`lm`) and Track 3B (`cog`)
# ---------------------------------------------------------------------------


def _train_one_arm(
    arm_key: str,
    spec: Stage3TierSpec,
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
) -> tuple[nn.Module, Any, str, dict[str, Any], list[str]]:
    print(f"\n==================== [{track.upper()} {spec.tier}: {arm_key}] ====================", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    model, cfg, kind, router_snap = _build_arm_model(
        arm_key, spec, router_state=router_state, device=device, smoke=smoke, seed=seed
    )
    n_params = int(sum(p.numel() for p in model.parameters()))
    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    if kind == "v4":
        assert isinstance(model, CalciteV2LM)
        utf8_chk = _check_utf8_zero_mid_cuts(model, device)
        assert utf8_chk["zero_mid_utf8_cuts"], f"[{arm_key}] Mid-UTF8 cuts: {utf8_chk}"
    elif kind == "v5":
        assert isinstance(model, CalciteV5LM)
        utf8_chk = _check_v5_utf8_zero_mid_cuts(model, device)
        assert utf8_chk["zero_mid_utf8_cuts"], f"[{arm_key}] Mid-UTF8 cuts: {utf8_chk}"
    else:
        utf8_chk = {"mid_utf8_cuts": 0, "zero_mid_utf8_cuts": True}

    if track == "lm":
        rng_probe = np.random.default_rng(seed + 999)
        xb_p, yb_p = sample_memmap_batch(train_mm, min(8, batch_size), seq_len, rng_probe, device)
        yb_p = torch.where(yb_p == 0, torch.full_like(yb_p, -100), yb_p)
    else:
        b_probe = StratifiedSystem1Batcher(
            train_mm=train_mm, tr_docs=tr_docs, tr_sents=tr_sents, tok=tok,
            seq_len=seq_len, train_wins=train_wins, seed=seed + 991,
        )
        xb_c, yb_c = _sample_stage2_para_batch(
            b_probe, train_mm, min(8, batch_size), seq_len, random.Random(seed + 992), np.random.default_rng(seed + 993)
        )
        xb_p, yb_p = xb_c.to(device), yb_c.to(device)
    gate2 = _run_unified_gate2_probe(model, kind, xb_p, yb_p, device, use_amp)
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
            train_mm=train_mm, tr_docs=tr_docs, tr_sents=tr_sents, tok=tok,
            seq_len=seq_len, train_wins=train_wins, seed=seed + 613,
        )
        rng_mix = random.Random(seed + 719)
        rng_perm = np.random.default_rng(seed + 821)

        def _sample_next():
            xb_c, yb_c = _sample_stage2_para_batch(batcher, train_mm, batch_size, seq_len, rng_mix, rng_perm)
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

    with BatchPrefetcher(
        _sample_next, device=device, total_steps=total_steps, prefetch_depth=4, enabled=(total_steps >= 4)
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
            if kind == "v4":
                assert isinstance(model, CalciteV2LM)
                model.set_crystal_schedule(step, total_steps)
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
                        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                            lg = model(xb)
                            if track == "lm":
                                ce = F.cross_entropy(
                                    lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100
                                )
                            else:
                                tok_ce = F.cross_entropy(
                                    lg.float().reshape(-1, lg.size(-1)),
                                    yb.reshape(-1),
                                    ignore_index=-100,
                                    reduction="none",
                                ).view(xb.size(0), xb.size(1))
                                valid_f = (yb != -100).float()
                                row_ce = (tok_ce * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
                                ce = row_ce.mean()
                            if kind == "v4":
                                assert isinstance(model, CalciteV2LM)
                                loss = (ce + V4_COMMIT_WEIGHT * model.get_commitment_loss()) / float(n_acc)
                            elif kind == "v5":
                                assert isinstance(model, CalciteV5LM)
                                loss = (ce + V5_SPARSITY_WEIGHT * model.get_sparsity_loss()) / float(n_acc)
                            else:
                                loss = ce / float(n_acc)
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
            assert torch.isfinite(gn_t).all(), f"[{arm_key}] Non-finite grad norm at step {step}: {gn_t}"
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
                print(
                    f"  [{arm_key:30s}] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | gn={gn_v:6.3f} | elapsed={time.perf_counter()-t_train0:5.1f}s",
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
    router_mut_diff = 0.0
    if kind == "v4":
        router_mut_diff = _assert_router_unchanged(model, router_snap, arm_key)
    elif kind == "v5":
        router_mut_diff = _assert_v5_router_unchanged(model, router_snap, arm_key)

    del opt
    if kind == "v4":
        assert isinstance(model, CalciteV2LM)
        model.set_crystal_schedule(1, 1)
        model.set_snap_alpha(1.0)
        model.set_dca_active(True)
        model.set_bic_active(True)
    elif kind == "v5":
        assert isinstance(model, CalciteV5LM)
        model.byte_chunker.lock_router(True)
    model.eval()
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    train_info = {
        "arm": arm_key,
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
        "step1_digest": batch_digests[0],
        "last_digest": batch_digests[-1],
    }
    return model, cfg, kind, train_info, batch_digests


# ---------------------------------------------------------------------------
# Track 3A (`lm`) and Track 3B (`cog`) Evaluators & Runners
# ---------------------------------------------------------------------------


def _eval_track_3a_model(
    arm_name: str,
    model: nn.Module,
    cfg: Any,
    kind: str,
    train_meta: dict[str, Any],
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    device: str,
    seq_len: int,
    smoke: bool,
    spec: Stage3TierSpec,
    rope_32k_kb: float,
) -> dict[str, Any]:
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    model.eval()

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
                F.cross_entropy(lg_v.float().reshape(-1, lg_v.size(-1)), yb_v.reshape(-1), ignore_index=0).item()
            )
            bpb_samples.append(ce_v / math.log(2.0))
    arr_b = np.asarray(bpb_samples, dtype=np.float64)
    sem = float(arr_b.std(ddof=1) / math.sqrt(len(arr_b))) if len(arr_b) > 1 else 0.0

    extrap = eval_length_extrapolation_bpb(
        model, val_mm, device=device, l_in=seq_len, l_ood=512 if smoke else 2048,
        n_batches=2 if smoke else 12, batch_size_ood=2 if smoke else 4, reuse_l_in_bpb=val_bpb,
    )
    ow6 = eval_openweb_6domains_any_byte_lm(
        model, eval_wins, device=device, batch_size=8 if smoke else spec.ow6_eval_bs
    )
    long_ctx = _eval_long_context_safe(
        model, val_mm, device=device, lengths=(256, 512) if smoke else (2048, 8192, 32768)
    )
    icl_res = eval_zero_shot_icl(model, device=device, n_samples=4 if smoke else 24, k_shots=4)
    para_zero = eval_paraphrase_suite(
        model, val_mm, device=device, lengths=(512,) if smoke else (512, 1500),
        n_samples=4 if smoke else 16, val_len=4 if smoke else 8,
    )
    cache_info = _compute_arm_32k_cache_kb(model, cfg, kind, val_mm, device, smoke, rope_32k_kb)
    decode_bench = _benchmark_live_decode(model, kind, device=device, smoke=smoke)
    parity_info: dict[str, Any] | None = None
    if kind in ("v5", "v5_ring"):
        assert isinstance(model, CalciteV5LM)
        parity_info = _audit_v5_stream_parity(model, kind, val_mm, device, smoke=smoke)

    l2k_key = "bpb_L512" if smoke else "bpb_L2048"
    l8k_v = long_ctx.get("L_8192") or {}
    l32k_v = long_ctx.get("L_32768") or {}
    l8k_str = "OOM" if l8k_v.get("oom") else str(l8k_v.get("bpb"))
    l32k_str = "OOM" if l32k_v.get("oom") else str(l32k_v.get("bpb"))
    gpu_dec = (decode_bench.get("gpu") or {}).get("decode_bps")
    cpu_dec = (decode_bench.get("cpu") or {}).get("decode_bps")
    print(
        f"  [3A {spec.tier} EVAL {arm_name:30s}] Val={val_bpb:.4f} OW6={ow6['mean_openweb_bpb']:.4f} "
        f"L2K={extrap.get(l2k_key)} L8K={l8k_str} L32K={l32k_str} | "
        f"ICL={icl_res['mean_target_bpb']}BPB ({icl_res['mean_byte_acc_pct']}%) | "
        f"32K_KB={cache_info['cache_32k_kb_bf16']} ({cache_info['compression_vs_rope_x']}x) | "
        f"GPU_dec={gpu_dec}B/s CPU_dec={cpu_dec}B/s",
        flush=True,
    )
    res: dict[str, Any] = {
        "arm": arm_name,
        "train": train_meta,
        "cache_32k": cache_info,
        "live_decode_throughput": decode_bench,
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
    if parity_info is not None:
        res["streaming_parity"] = parity_info
    return res


def _eval_track_3b_model(
    arm_name: str,
    model: nn.Module,
    cfg: Any,
    kind: str,
    train_meta: dict[str, Any],
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    s5_suites: dict[str, list],
    ov_suites: dict[str, list],
    trap_suites: dict[str, list],
    tok: ByteBPETokenizer,
    device: str,
    smoke: bool,
    spec: Stage3TierSpec,
    rope_32k_kb: float,
) -> dict[str, Any]:
    model.eval()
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
        model, val_mm, 256 if smoke else 512,
        n_batches=4 if smoke else 24, batch_size=4 if smoke else spec.val_eval_bs, device=device,
    )
    ow6 = eval_openweb_6domains_any_byte_lm(
        model, eval_wins, device=device, batch_size=8 if smoke else spec.ow6_eval_bs
    )
    cache_info = _compute_arm_32k_cache_kb(model, cfg, kind, val_mm, device, smoke, rope_32k_kb)

    sm = para["summary_by_length"]
    l1500 = sm.get("L_1500") or sm.get("L_512") or {}
    l8192 = sm.get("L_8192") or {}
    s5_k2 = float(cog["s5"]["k2"]["exact_pct"])
    ov_l = float(cog["overwrite"]["ood_long"]["exact_pct"])
    trap_l = float(cog["trap"]["ood_long"]["exact_pct"])
    sel_f1_l = float(cog["selective_f1_ood_long"])
    print(
        f"  [3B {spec.tier} EVAL {arm_name:30s}] Ndl@1500={l1500.get('needle_exact_pct')}% "
        f"(byte={l1500.get('needle_byte_pct')}%) OV={l1500.get('ov_new_exact_pct')}%/{l1500.get('ov_stale_exact_pct')}% "
        f"Trap={l1500.get('trap_refusal_pct')}% (AUROC={l1500.get('trap_auroc_ent')}) | "
        f"Ndl@8192={l8192.get('needle_exact_pct')}% (byte={l8192.get('needle_byte_pct')}%) | "
        f"S5_k2={s5_k2:.1f}% OV_L={ov_l:.1f}% Trap_L={trap_l:.1f}% Val={val_bpb:.4f}",
        flush=True,
    )
    res: dict[str, Any] = {
        "arm": arm_name,
        "train": train_meta,
        "cache_32k": cache_info,
        "eval": {
            "paraphrase": para,
            "cognitive": cog,
            "s5_k2_pct": round(s5_k2, 2),
            "ov_l_pct": round(ov_l, 2),
            "trap_l_pct": round(trap_l, 2),
            "selective_f1_ood_long": round(sel_f1_l, 2),
            "val_bpb": val_bpb,
            "openweb_6": ow6,
        },
    }
    if kind in ("v5", "v5_ring"):
        assert isinstance(model, CalciteV5LM)
        res["streaming_parity"] = _audit_v5_stream_parity(model, kind, val_mm, device, smoke=smoke)
    return res


def run_track_3a(
    spec: Stage3TierSpec,
    *,
    payload: dict[str, Any],
    out_path: Path,
    train_mm: np.ndarray,
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    router_state: dict[str, torch.Tensor],
    tok: ByteBPETokenizer,
    device: str,
    total_steps: int,
    seed: int,
    smoke: bool,
    resume: bool,
    ckpt_dir: Path,
) -> dict[str, Any]:
    seq_len = 128 if smoke else 512
    warmup = 2 if smoke else 40
    decay = 4 if smoke else 250
    batch_size = 8 if smoke else 64
    micro_bs = 4 if smoke else spec.micro_bs
    rope_32k_kb = _get_rope_32k_kb(spec, smoke)
    exp_d1, exp_d_last = _expected_digests(
        track="lm", train_mm=train_mm, total_steps=total_steps, batch_size=batch_size,
        seq_len=seq_len, seed=seed, tok=tok, tr_docs=[], tr_sents=[], train_wins={},
    )

    tr_sec = payload.get("track_3a_pure_lm") if resume else None
    arms_out: dict[str, Any] = dict((tr_sec or {}).get("arms") or {})
    ckpt_v5_lm = ckpt_dir / f"{spec.ckpt_prefix}_lm.pt"
    v5_unbounded_key = spec.arms[3]

    def _flush() -> None:
        bit_id_stage0: bool | None = None
        if spec.tier == "S1_5M" and (not smoke) and total_steps == 800:
            stage0_p = PHASE_Q_OUT_DIR / "stage0_reality_check.json"
            if stage0_p.is_file():
                st0 = json.loads(stage0_p.read_text(encoding="utf-8"))
                v4_tr = st0.get("part_c_5m_1phase_pure_lm_battle", {}).get("Calcite_v4_P4_dca_5M_1phase", {}).get("train", {})
                if v4_tr.get("step1_digest") and v4_tr.get("last_digest"):
                    bit_id_stage0 = (exp_d1 == v4_tr["step1_digest"] and exp_d_last == v4_tr["last_digest"])
        payload["track_3a_pure_lm"] = {
            "steps": int(total_steps),
            "batch_size": batch_size,
            "micro_bs": micro_bs,
            "seq_len": seq_len,
            "rope_32k_kv_kb": rope_32k_kb,
            "expected_step1_digest": exp_d1,
            "expected_last_digest": exp_d_last,
            "bit_identical_across_all_4_arms": all(a in arms_out for a in spec.arms),
            "bit_identical_to_stage0": bit_id_stage0,
            "arms": arms_out,
        }
        save_json_atomic(out_path, payload)

    for arm_key in spec.arms:
        if resume and arm_key in arms_out and "eval" in arms_out[arm_key]:
            tr_saved = arms_out[arm_key].get("train") or {}
            assert tr_saved.get("step1_digest") == exp_d1 and tr_saved.get("last_digest") == exp_d_last, (
                f"[Resume Track 3A] Digest mismatch on saved arm `{arm_key}`!"
            )
            print(f"\n[Resume Track 3A] Skipping finished arm `{arm_key}` (digest verified).", flush=True)
            if arm_key == v5_unbounded_key and spec.ring_arm not in arms_out and ckpt_v5_lm.is_file():
                blob = torch.load(ckpt_v5_lm, map_location="cpu", weights_only=False)
                ring_m, ring_cfg = _make_v5_ring1024_copy(blob["state_dict"], spec.tier, device, smoke)
                ring_meta = copy.deepcopy(tr_saved)
                ring_meta["arm"] = spec.ring_arm
                ring_meta["derived_from_zero_retraining"] = arm_key
                arms_out[spec.ring_arm] = _eval_track_3a_model(
                    spec.ring_arm, ring_m, ring_cfg, "v5_ring", ring_meta,
                    val_mm, eval_wins, device, seq_len, smoke, spec, rope_32k_kb,
                )
                del ring_m
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
                _flush()
            continue

        model, cfg, kind, train_meta, digests = _train_one_arm(
            arm_key, spec, track="lm", train_mm=train_mm, router_state=router_state, device=device,
            total_steps=total_steps, warmup_steps=warmup, decay_steps=decay,
            batch_size=batch_size, micro_bs=micro_bs, seq_len=seq_len, seed=seed, smoke=smoke,
            tok=tok, tr_docs=[], tr_sents=[], train_wins={},
        )
        assert digests[0] == exp_d1 and digests[-1] == exp_d_last, f"[Track 3A] Digest drift in `{arm_key}`!"

        v5_sd_cpu = _unwrap_v5_state_dict(model) if kind == "v5" else None
        if v5_sd_cpu is not None and (not smoke):
            assert isinstance(model, CalciteV5LM)
            save_v5_checkpoint(ckpt_v5_lm, model, meta={"tier": spec.tier, "track": "lm", "seed": seed})

        arms_out[arm_key] = _eval_track_3a_model(
            arm_key, model, cfg, kind, train_meta, val_mm, eval_wins, device, seq_len, smoke, spec, rope_32k_kb
        )
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        _flush()

        if v5_sd_cpu is not None:
            ring_m, ring_cfg = _make_v5_ring1024_copy(v5_sd_cpu, spec.tier, device, smoke)
            ring_meta = copy.deepcopy(train_meta)
            ring_meta["arm"] = spec.ring_arm
            ring_meta["derived_from_zero_retraining"] = arm_key
            arms_out[spec.ring_arm] = _eval_track_3a_model(
                spec.ring_arm, ring_m, ring_cfg, "v5_ring", ring_meta,
                val_mm, eval_wins, device, seq_len, smoke, spec, rope_32k_kb,
            )
            del ring_m
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            _flush()

    for nm in spec.arms:
        tr_m = arms_out[nm]["train"]
        assert tr_m["step1_digest"] == exp_d1 and tr_m["last_digest"] == exp_d_last
    _flush()
    print(f"\n[Track 3A {spec.tier} Digest Audit] 100% bit-identical across ALL 4 trained arms ({total_steps} steps)!", flush=True)
    return payload["track_3a_pure_lm"]


def run_track_3b(
    spec: Stage3TierSpec,
    *,
    payload: dict[str, Any],
    out_path: Path,
    train_mm: np.ndarray,
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    s5_suites: dict[str, list],
    ov_suites: dict[str, list],
    trap_suites: dict[str, list],
    router_state: dict[str, torch.Tensor],
    tok: ByteBPETokenizer,
    device: str,
    total_steps: int,
    seed: int,
    smoke: bool,
    resume: bool,
    ckpt_dir: Path,
) -> dict[str, Any]:
    disjoint_info = verify_disjoint_paraphrase_data()
    tr_docs, te_docs, tr_sents_gsm, _ = load_gsm8k_corpora(ROOT_DIR)
    train_wins, _, _, _ = build_disjoint_openweb_corpora(ROOT_DIR, tok, tr_docs, te_docs, seq_len=512)
    tr_sents = tr_sents_gsm if tr_sents_gsm else []

    seq_len = 512
    warmup = 2 if smoke else 60
    decay = 4 if smoke else 400
    batch_size = 8 if smoke else 64
    micro_bs = 4 if smoke else spec.micro_bs
    rope_32k_kb = _get_rope_32k_kb(spec, smoke)
    exp_d1, exp_d_last = _expected_digests(
        track="cog", train_mm=train_mm, total_steps=total_steps, batch_size=batch_size,
        seq_len=seq_len, seed=seed, tok=tok, tr_docs=tr_docs, tr_sents=tr_sents, train_wins=train_wins,
    )

    tr_sec = payload.get("track_3b_paired_cog_paraphrase") if resume else None
    arms_out: dict[str, Any] = dict((tr_sec or {}).get("arms") or {})
    ckpt_v5_cog = ckpt_dir / f"{spec.ckpt_prefix}_cog.pt"
    v5_unbounded_key = spec.arms[3]

    def _flush() -> None:
        payload["track_3b_paired_cog_paraphrase"] = {
            "steps": int(total_steps),
            "batch_size": batch_size,
            "micro_bs": micro_bs,
            "seq_len": seq_len,
            "mixture": "20% train_mm prose + 35% S_5 + 45% OOD-disjoint paraphrase (1-phase)",
            "disjoint_audit": disjoint_info,
            "expected_step1_digest": exp_d1,
            "expected_last_digest": exp_d_last,
            "bit_identical_across_all_4_arms": all(a in arms_out for a in spec.arms),
            "arms": arms_out,
        }
        save_json_atomic(out_path, payload)

    for arm_key in spec.arms:
        if resume and arm_key in arms_out and "eval" in arms_out[arm_key]:
            tr_saved = arms_out[arm_key].get("train") or {}
            assert tr_saved.get("step1_digest") == exp_d1 and tr_saved.get("last_digest") == exp_d_last, (
                f"[Resume Track 3B] Digest mismatch on saved arm `{arm_key}`!"
            )
            print(f"\n[Resume Track 3B] Skipping finished arm `{arm_key}` (digest verified).", flush=True)
            if arm_key == v5_unbounded_key and spec.ring_arm not in arms_out and ckpt_v5_cog.is_file():
                blob = torch.load(ckpt_v5_cog, map_location="cpu", weights_only=False)
                ring_m, ring_cfg = _make_v5_ring1024_copy(blob["state_dict"], spec.tier, device, smoke)
                ring_meta = copy.deepcopy(tr_saved)
                ring_meta["arm"] = spec.ring_arm
                ring_meta["derived_from_zero_retraining"] = arm_key
                arms_out[spec.ring_arm] = _eval_track_3b_model(
                    spec.ring_arm, ring_m, ring_cfg, "v5_ring", ring_meta,
                    val_mm, eval_wins, s5_suites, ov_suites, trap_suites, tok, device, smoke, spec, rope_32k_kb,
                )
                del ring_m
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
                _flush()
            continue

        model, cfg, kind, train_meta, digests = _train_one_arm(
            arm_key, spec, track="cog", train_mm=train_mm, router_state=router_state, device=device,
            total_steps=total_steps, warmup_steps=warmup, decay_steps=decay,
            batch_size=batch_size, micro_bs=micro_bs, seq_len=seq_len, seed=seed, smoke=smoke,
            tok=tok, tr_docs=tr_docs, tr_sents=tr_sents, train_wins=train_wins,
        )
        assert digests[0] == exp_d1 and digests[-1] == exp_d_last, f"[Track 3B] Digest drift in `{arm_key}`!"

        v5_sd_cpu = _unwrap_v5_state_dict(model) if kind == "v5" else None
        if v5_sd_cpu is not None and (not smoke):
            assert isinstance(model, CalciteV5LM)
            save_v5_checkpoint(ckpt_v5_cog, model, meta={"tier": spec.tier, "track": "cog", "seed": seed})

        arms_out[arm_key] = _eval_track_3b_model(
            arm_key, model, cfg, kind, train_meta,
            val_mm, eval_wins, s5_suites, ov_suites, trap_suites, tok, device, smoke, spec, rope_32k_kb,
        )
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        _flush()

        if v5_sd_cpu is not None:
            ring_m, ring_cfg = _make_v5_ring1024_copy(v5_sd_cpu, spec.tier, device, smoke)
            ring_meta = copy.deepcopy(train_meta)
            ring_meta["arm"] = spec.ring_arm
            ring_meta["derived_from_zero_retraining"] = arm_key
            arms_out[spec.ring_arm] = _eval_track_3b_model(
                spec.ring_arm, ring_m, ring_cfg, "v5_ring", ring_meta,
                val_mm, eval_wins, s5_suites, ov_suites, trap_suites, tok, device, smoke, spec, rope_32k_kb,
            )
            del ring_m
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            _flush()

    for nm in spec.arms:
        tr_m = arms_out[nm]["train"]
        assert tr_m["step1_digest"] == exp_d1 and tr_m["last_digest"] == exp_d_last
    _flush()
    print(f"\n[Track 3B {spec.tier} Digest Audit] 100% bit-identical across ALL 4 trained arms ({total_steps} steps)!", flush=True)
    return payload["track_3b_paired_cog_paraphrase"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Phase Q Stage 3: Unified Paired 1-Phase Tournament (S1_5M / S2_25M)")
    ap.add_argument("--tier", choices=tuple(TIER_SPECS.keys()), default="S1_5M")
    ap.add_argument("--track", choices=("lm", "cog", "all"), default="all")
    ap.add_argument("--steps-lm", type=int, default=800)
    ap.add_argument("--steps-cog", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data_cache")
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--summary", action="store_true", help="Print compact summary tables after completion")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--smoke", "--smoke-local", dest="smoke", action="store_true")
    args = ap.parse_args(argv)

    spec = TIER_SPECS[args.tier]
    PHASE_Q_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else PHASE_Q_OUT_DIR
    out_path = (
        args.out
        if args.out is not None
        else (PHASE_Q_OUT_DIR / (spec.default_smoke_out if args.smoke else spec.default_out))
    )
    device = "cuda" if has_usable_cuda() else "cpu"

    t0_all = time.perf_counter()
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

    meta = payload.get("meta", {})
    meta.update(
        {
            "phase": spec.phase_label,
            "tier": spec.tier,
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
    )
    payload["meta"] = meta
    save_json_atomic(out_path, payload)

    if args.track in ("lm", "all"):
        run_track_3a(
            spec,
            payload=payload,
            out_path=out_path,
            train_mm=train_mm,
            val_mm=val_mm,
            eval_wins=eval_wins,
            router_state=router_state,
            tok=tok,
            device=device,
            total_steps=10 if args.smoke else int(args.steps_lm),
            seed=int(args.seed),
            smoke=bool(args.smoke),
            resume=bool(args.resume),
            ckpt_dir=ckpt_dir,
        )

    if args.track in ("cog", "all"):
        if args.smoke or seq_eval_ow != 512:
            _tr_s, eval_wins_512, s5_suites, ov_suites, trap_suites = build_eval_bundles(
                ROOT_DIR, tok, n_eval=n_eval_cog, seq_len=512
            )
        else:
            eval_wins_512 = eval_wins
        run_track_3b(
            spec,
            payload=payload,
            out_path=out_path,
            train_mm=train_mm,
            val_mm=val_mm,
            eval_wins=eval_wins_512,
            s5_suites=s5_suites,
            ov_suites=ov_suites,
            trap_suites=trap_suites,
            router_state=router_state,
            tok=tok,
            device=device,
            total_steps=10 if args.smoke else int(args.steps_cog),
            seed=int(args.seed),
            smoke=bool(args.smoke),
            resume=bool(args.resume),
            ckpt_dir=ckpt_dir,
        )

    payload["meta"]["elapsed_s"] = round(time.perf_counter() - t0_all, 1)
    save_json_atomic(out_path, payload)
    print(
        f"\n[STAGE 3 {spec.tier} COMPLETE ({args.track})] elapsed={payload['meta']['elapsed_s']}s | Saved -> {out_path}",
        flush=True,
    )
    if args.summary:
        _print_track3_summary(payload)


if __name__ == "__main__":
    main()
