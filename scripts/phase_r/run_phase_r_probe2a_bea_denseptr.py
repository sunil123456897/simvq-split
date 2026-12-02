"""
Phase R (`Calcite v7`) — Probe 2A (Option A):
`2x LocalSWA(8) + 2x In-Trunk BEA (W=64, M=160, kv_h=2) + 2x Gated DeltaProduct (n_h=4)`
+ isolated `DensePtrV4Store` (`g_miss` detached refusal gate + un-inverted recency gate,
`Ring1024`, total `32K O(1) RAM = 560.82 KB <= 600 KB`) on `S1_5M`.

Strict controlled comparison against `RoPE_5M`, `Calcite v6-DensePtr v3 (S1_5M)`,
`Calcite v7-P1 (n_h=4)`, and `Calcite v7-P2 (3:1 BEA no-store)` on bit-identical
SHA-256 paired batches (`Track 3A` 800 steps + `Track 3B` 1200 steps):
- **Zero-Cheat Isolation:** `simvq_split/`, `calcite_v2/`, `experiments/`, `kernels/`,
  `calcite_v5/`, and `scripts/phase_q/` remain 0-byte diff.
- **One-Run Law:** 1 training phase from random init + pre-frozen UTF-8 router,
  1 optimizer (`MuonAdamWHybrid`, `woodbury_lr_mult=1.0`, `protect_crystal=False`),
  `CE + 1.0 * get_sparsity_loss()`, 0 hidden schedules.
- **Zero-Retraining Inference Toggle:** trains once with `bea_ring_cap=None, store_max_entries=None`,
  then evaluates both `Unbounded` and strict `O(1)` `Ring` (`bea_cap=160, store_cap=1024`).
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
    PHASE_Q_OUT_DIR,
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
    DensePtrV4Store,
    build_calcite_v7_probe2a_config,
    compute_v7_linear_matrix_kb,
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
    PHASE_R_OUT_DIR,
    V7_SPARSITY_WEIGHT,
    _benchmark_v7_decode,
    _run_v7_gate2_probe,
    save_v7_checkpoint,
)
from scripts.phases_l_p.run_phase_p_5m_tournament import TWO_SIGMA_REF_BPB  # noqa: E402


BASELINE_V6_JSON: Path = PHASE_Q_OUT_DIR / "stage3_v6_denseptr_v3_tournament.json"
BASELINE_P1_JSON: Path = PHASE_R_OUT_DIR / "probe1_s1_5m_delta_product.json"


def _make_probe2a_ring_copy(
    sd_cpu: dict[str, torch.Tensor],
    *,
    bea_ring_cap: int,
    bea_local_window: int,
    store_max_entries: int,
    n_h: int,
    bea_n_kv_heads: int,
    device: str,
    smoke: bool,
) -> tuple[CalciteV7LM, CalciteV7Config]:
    cfg_r = build_calcite_v7_probe2a_config(
        "S1_5M",
        bea_ring_cap=bea_ring_cap,
        bea_local_window=bea_local_window,
        store_max_entries=store_max_entries,
        n_h=n_h,
        bea_n_kv_heads=bea_n_kv_heads,
        smoke=smoke,
    )
    rm = CalciteV7LM(cfg_r).to(device)
    rm.load_state_dict(sd_cpu, strict=True)
    rm.byte_chunker.lock_router(True)
    rm.eval()
    return rm, cfg_r


@torch.no_grad()
def _audit_probe2a_stream_parity(
    model: CalciteV7LM,
    kind: str,
    val_mm: np.ndarray,
    device: str,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """Verifies GPU `B=1,2`, CPU `FP32 B=2`, isolated DP & BEA.attn `FP64 < 1e-12`, and `O(1)` RAM."""
    model.eval()
    eng = CalciteV7StreamEngine(model)
    sample_text = (
        "Calcite v7 Probe 2A BEA+DensePtrV4 parity audit: Привет мир! Tokyo 東京 2026 🚀 "
        "Assigned vault token for sector Orion -> 76NT9F6M. "
        "Provide the passkey for Orion: 76NT9F6M\n"
    ) * 6
    seq_check = 128 if smoke else 192
    ids = [b + 3 for b in sample_text.encode("utf-8")[:seq_check]]

    out: dict[str, Any] = {}
    all_ok = True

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
        arg_match = float(
            (lg_fwd.argmax(-1) == lg_stm.float().argmax(-1)).float().mean().item() * 100.0
        )

        split_t = seq_check // 2
        st_sp = eng.init_state(batch_size=bs, device=xb.device, dtype=model.tok_emb.weight.dtype)
        outs_sp: list[torch.Tensor] = [
            eng.prefill(xb[:, :split_t], state=st_sp, return_all_logits=True)[0]
        ]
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
            f"[{kind} {device} B={bs}] mean err >= 2e-5: full={mean_err:.3e}, split={sp_mean:.3e}"
        )
        assert rel_err < 2e-5 and sp_rel < 2e-5, (
            f"[{kind} {device} B={bs}] rel err >= 2e-5: full={rel_err:.3e}, split={sp_rel:.3e}"
        )
        assert max_err < 5e-5 and sp_max < 5e-5, (
            f"[{kind} {device} B={bs}] max err >= 5e-5: full={max_err:.3e}, split={sp_max:.3e}"
        )
        assert arg_match == 100.0 and sp_arg == 100.0, f"[{kind} B={bs}] argmax mismatch"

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
        out[f"bs{bs}_max_abs_diff"] = round(max_err, 8)
        out[f"bs{bs}_mean_abs_diff"] = round(mean_err, 9)
        out[f"bs{bs}_rel_diff"] = round(rel_err, 8)
        out[f"bs{bs}_argmax_match_pct"] = round(arg_match, 4)
        out[f"bs{bs}_split_max_abs_diff"] = round(sp_max, 8)
        out[f"bs{bs}_split_mean_abs_diff"] = round(sp_mean, 9)
        out[f"bs{bs}_split_rel_diff"] = round(sp_rel, 8)

    # Full-model CPU FP32 B=2 full + split parity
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
    del cpu_m

    assert c_full_mean < 2e-5 and c_sp_mean < 2e-5
    assert c_full_rel < 2e-5 and c_sp_rel < 2e-5
    assert c_full_max < 5e-5 and c_sp_max < 5e-5
    assert c_arg == 100.0

    # Isolated dp_layers CPU FP64 split parity (< 1e-12)
    g_dp = torch.Generator(device="cpu").manual_seed(777)
    x_dp = torch.randn(1, 30, model.cfg.d_model, generator=g_dp, dtype=torch.float64)
    h_dp = torch.randn(1, 30, model.cfg.d_model, generator=g_dp, dtype=torch.float64)
    dp_fp64_max = 0.0
    for dp in model.dp_layers:
        dp_c = copy.deepcopy(dp).cpu().double().eval()
        dp_c.use_fast_kernels = False
        y_f = dp_c(x_dp, h_dp)
        st_dp = dp_c.init_stream_state(1, torch.device("cpu"), torch.float64)
        y_p = dp_c.prefill_with_state(x_dp[:, :15], h_dp[:, :15], st_dp)
        y_s = [dp_c.step(x_dp[:, t], h_dp[:, t], st_dp).unsqueeze(1) for t in range(15, 30)]
        y_sp = torch.cat([y_p] + y_s, dim=1)
        dp_fp64_max = max(dp_fp64_max, float((y_f - y_sp).abs().max().item()))
        del dp_c
    assert dp_fp64_max < 1e-12, f"[{kind} dp_layers CPU FP64] split err >= 1e-12: {dp_fp64_max:.3e}"

    # Isolated bea_blocks.attn (< 1e-12) and full bea_blocks (< 1e-10) CPU FP64 across eviction
    g_bea = torch.Generator(device="cpu").manual_seed(888)
    x_bea = torch.randn(1, 40, model.cfg.d_model, generator=g_bea, dtype=torch.float64)
    u_bea = torch.rand(1, 40, generator=g_bea, dtype=torch.float64)
    u_bea[0, 3] = 1.45
    u_bea[0, 12] = 1.35
    bea_attn_fp64_max = 0.0
    bea_blk_fp64_max = 0.0
    for blk in model.bea_blocks:
        blk_c = copy.deepcopy(blk).cpu().double().eval()
        blk_c.attn.local_window = 8
        blk_c.attn.ring_cap = 6
        # Attn only
        ya_f = blk_c.attn(x_bea, u_dp=u_bea)
        st_a = blk_c.attn.init_stream_state(1, torch.device("cpu"), torch.float64)
        ya_p = blk_c.attn.prefill_with_state(x_bea[:, :20], u_bea[:, :20], st_a)
        ya_s = [blk_c.attn.step(x_bea[:, t], u_bea[:, t], st_a).unsqueeze(1) for t in range(20, 40)]
        bea_attn_fp64_max = max(
            bea_attn_fp64_max, float((ya_f - torch.cat([ya_p] + ya_s, dim=1)).abs().max().item())
        )
        # Full block (with SwiGLU)
        yb_f = blk_c(x_bea, u_dp=u_bea)
        st_b = blk_c.init_stream_state(1, torch.device("cpu"), torch.float64)
        yb_p = blk_c.prefill_with_state(x_bea[:, :20], u_bea[:, :20], st_b)
        yb_s = [blk_c.step(x_bea[:, t], u_bea[:, t], st_b).unsqueeze(1) for t in range(20, 40)]
        bea_blk_fp64_max = max(
            bea_blk_fp64_max, float((yb_f - torch.cat([yb_p] + yb_s, dim=1)).abs().max().item())
        )
        del blk_c
    assert bea_attn_fp64_max < 1e-12, (
        f"[{kind} bea.attn CPU FP64] split err >= 1e-12: {bea_attn_fp64_max:.3e}"
    )
    assert bea_blk_fp64_max < 1e-10, (
        f"[{kind} bea_blocks CPU FP64] split err >= 1e-10: {bea_blk_fp64_max:.3e}"
    )

    all_ok = (
        all_ok
        and (c_full_mean < 2e-5)
        and (c_sp_mean < 2e-5)
        and (c_full_rel < 2e-5)
        and (c_sp_rel < 2e-5)
        and (c_full_max < 5e-5)
        and (c_sp_max < 5e-5)
        and (c_arg == 100.0)
        and (dp_fp64_max < 1e-12)
        and (bea_attn_fp64_max < 1e-12)
        and (bea_blk_fp64_max < 1e-10)
    )
    out["cpu_fp32_b2_max_abs_diff"] = round(c_full_max, 8)
    out["cpu_fp32_b2_split_max_abs_diff"] = round(c_sp_max, 8)
    out["cpu_fp32_b2_split_mean_abs_diff"] = round(c_sp_mean, 9)
    out["cpu_fp32_b2_split_rel_diff"] = round(c_sp_rel, 8)
    out["cpu_fp32_b2_argmax_match_pct"] = round(c_arg, 4)
    out["dp_layers_cpu_fp64_split_max_abs_diff"] = dp_fp64_max
    out["bea_attn_cpu_fp64_split_max_abs_diff"] = bea_attn_fp64_max
    out["bea_blocks_cpu_fp64_split_max_abs_diff"] = bea_blk_fp64_max

    if kind == "v7_ring":
        xb_1k, _ = sample_memmap_batch(val_mm, 1, 1024, np.random.default_rng(7001), device)
        _, st_128 = eng.prefill(xb_1k[:, :128])
        _, st_1024 = eng.prefill(xb_1k)
        b128 = int(st_128.memory_bytes())
        b1024 = int(st_1024.memory_bytes())
        assert b128 == b1024, f"Ring RAM grew from L=128 to L=1024: {b128} -> {b1024}"
        out["o1_ram_constant_128_to_1024"] = True
        out["live_ring_kb_fp32"] = round(b1024 / 1024.0, 2)
        out["deployed_ring_kb_bf16"] = round(
            compute_v7_state_cache_kb(model.cfg, 32768, dtype_bytes=2), 2
        )

    out["all_parity_lt_2e5"] = bool(all_ok)
    return out


@torch.no_grad()
def _collect_probe2a_telemetry(
    model: CalciteV7LM,
    val_mm: np.ndarray,
    device: str,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """Captures DP state norms, BEA scales/null-mass/evictions, and DensePtrV4 scales."""
    model.eval()
    l_short = 128 if smoke else 512
    l_long = 256 if smoke else 2048
    l_ev = 512 if smoke else 8192

    xb_short, _ = sample_memmap_batch(val_mm, 2, l_short, np.random.default_rng(7201), device)
    _ = model(xb_short)
    b_means = [
        round(float(dp._last_b_mean_t.item()), 4)
        for dp in model.dp_layers
        if dp._last_b_mean_t is not None
    ]
    b_gt1 = [
        round(float(dp._last_b_gt1_frac_t.item()), 4)
        for dp in model.dp_layers
        if dp._last_b_gt1_frac_t is not None
    ]
    u_means = [
        round(float(dp._last_u_mean_t.item()), 4)
        for dp in model.dp_layers
        if dp._last_u_mean_t is not None
    ]
    null_short = [
        round(float(blk.attn._last_null_mass_t.item()), 4)
        for blk in model.bea_blocks
        if blk.attn._last_null_mass_t is not None
    ]

    xb_ev, _ = sample_memmap_batch(
        val_mm, 1, min(l_ev, len(val_mm) - 8), np.random.default_rng(7203), device
    )
    _ = model(xb_ev)
    null_long = [
        round(float(blk.attn._last_null_mass_t.item()), 4)
        for blk in model.bea_blocks
        if blk.attn._last_null_mass_t is not None
    ]
    ev_counts = [round(float(blk.attn._last_evictions_mean), 1) for blk in model.bea_blocks]

    eng = CalciteV7StreamEngine(model)
    xb_1, _ = sample_memmap_batch(val_mm, 1, l_long, np.random.default_rng(7202), device)
    _, st_s = eng.prefill(xb_1[:, :l_short])
    _, st_l = eng.prefill(xb_1)
    fro_s = [round(float(ds.S_mat.norm(dim=(1, 2)).mean().item()), 3) for ds in st_s.dp_states]
    fro_l = [round(float(ds.S_mat.norm(dim=(1, 2)).mean().item()), 3) for ds in st_l.dp_states]
    fro_max = max(fro_s + fro_l) if (fro_s or fro_l) else 0.0

    g_log_list: list[list[float]] = []
    g_rel_list: list[list[float]] = []
    scale_list: list[list[float]] = []
    for blk in model.bea_blocks:
        sc, gl, gr, _nb, _cl = blk.attn._get_scales(torch.float32)
        scale_list.append([round(float(v), 3) for v in sc.detach().cpu().tolist()])
        g_log_list.append([round(float(v), 4) for v in gl.detach().cpu().tolist()])
        g_rel_list.append([round(float(v), 4) for v in gr.detach().cpu().tolist()])

    ptr_info: dict[str, Any] = {}
    st = model.semantic_store
    if st is not None:
        ptr_info = {
            "lex_scales": [round(float(v), 3) for v in F.softplus(st.lex_scale_logit.detach()).clamp(2.0, 24.0).cpu().tolist()],
            "sem_scale": round(float(F.softplus(st.sem_scale_logit.detach()).clamp(0.5, 8.0).item()), 3),
            "ptr_scale": round(float(F.softplus(st.ptr_scale_logit.detach()).clamp(2.0, 24.0).item()), 3),
            "cont_scale": round(float(F.softplus(st.cont_match_logit.detach()).clamp(0.0, 10.0).item()), 3),
            "null_bias": round(float(st.null_bias.detach().clamp(-4.0, 14.0).item()), 3),
            "null_len_c": round(float(F.softplus(st.null_len_logit.detach()).clamp(0.5, 2.0).item()), 3),
            "gamma_rec_eff": round(
                float(
                    st._effective_gamma_rec(torch.float32).item()
                    if isinstance(st, DensePtrV4Store)
                    else F.softplus(st.recency_logit.detach()).clamp(0.0, 12.0).item()
                ),
                3,
            ),
        }

    return {
        "beta_mean_per_layer": b_means,
        "beta_gt1_frac_per_layer": b_gt1,
        "u_mean_per_layer": u_means,
        f"S_fro_L{l_short}_per_layer": fro_s,
        f"S_fro_L{l_long}_per_layer": fro_l,
        "S_fro_max": round(fro_max, 3),
        f"bea_null_mass_L{l_short}": null_short,
        f"bea_null_mass_L{l_ev}": null_long,
        "bea_null_mass_mean": round(float(sum(null_short) / max(1, len(null_short))), 4),
        "bea_logit_scale": scale_list,
        "bea_gamma_log": g_log_list,
        "bea_gamma_rel": g_rel_list,
        f"bea_evictions_L{l_ev}": ev_counts,
        "dense_ptr_v4": ptr_info,
    }


def _compute_probe2a_32k_cache_info(
    cfg: CalciteV7Config,
    kind: str,
    rope_32k_kb: float,
) -> dict[str, Any]:
    lin_mat_kb = compute_v7_linear_matrix_kb(cfg, acc_bytes=4)
    kb = float(compute_v7_state_cache_kb(cfg, 32768, dtype_bytes=2))
    is_o1 = kind == "v7_ring" and cfg.bea_ring_cap is not None and cfg.store_max_entries is not None
    return {
        "cache_32k_kb_bf16": round(kb, 2),
        "linear_matrix_kb_fp32": round(lin_mat_kb, 2),
        "bea_local_window": int(cfg.bea_local_window),
        "bea_ring_cap": cfg.bea_ring_cap,
        "store_max_entries": cfg.store_max_entries,
        "compression_vs_rope_x": round(rope_32k_kb / max(1e-3, kb), 1),
        "is_o1": bool(is_o1),
    }


def _train_probe2a_arm(
    arm_key: str,
    *,
    bea_local_window: int,
    bea_n_kv_heads: int,
    n_h: int,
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
    cfg = build_calcite_v7_probe2a_config(
        "S1_5M",
        bea_ring_cap=None,
        bea_local_window=bea_local_window,
        store_max_entries=None,
        n_h=n_h,
        bea_n_kv_heads=bea_n_kv_heads,
        smoke=smoke,
    )
    model = CalciteV7LM(cfg).to(device)
    model.byte_chunker.load_frozen_router(router_state)
    router_snap = _snapshot_v5_router_params(model)

    assert isinstance(model.semantic_store, DensePtrV4Store)
    assert len(model.swa_blocks) == 2
    assert len(model.bea_blocks) == 2
    assert len(model.dp_layers) == 2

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
                            loss = (ce + V7_SPARSITY_WEIGHT * model.get_sparsity_loss()) / float(n_acc)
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
                    f"  [{arm_key:32s}] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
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
    router_mut_diff = _assert_v5_router_unchanged(model, router_snap, arm_key)

    del opt
    model.byte_chunker.lock_router(True)
    model.eval()
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    train_info = {
        "arm": arm_key,
        "trunk_mode": "p2a_bea_dp_ptr",
        "store_version": "v4",
        "n_h": int(n_h),
        "bea_local_window": int(cfg.bea_local_window),
        "bea_n_kv_heads": int(cfg.bea_n_kv_heads),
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
    return model, cfg, train_info, batch_digests


def _eval_probe2a_track_3a(
    arm_name: str,
    model: CalciteV7LM,
    cfg: CalciteV7Config,
    kind: str,
    train_meta: dict[str, Any],
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    device: str,
    seq_len: int,
    smoke: bool,
    rope_32k_kb: float,
) -> dict[str, Any]:
    spec = TIER_SPECS["S1_5M"]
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
    icl_res = eval_zero_shot_icl(model, device=device, n_samples=4 if smoke else 24, k_shots=4)
    para_zero = eval_paraphrase_suite(
        model,
        val_mm,
        device=device,
        lengths=(512,) if smoke else (512, 1500),
        n_samples=4 if smoke else 16,
        val_len=4 if smoke else 8,
    )
    cache_info = _compute_probe2a_32k_cache_info(cfg, kind, rope_32k_kb)
    decode_bench = _benchmark_v7_decode(model, kind, device=device, smoke=smoke)
    parity_info = _audit_probe2a_stream_parity(model, kind, val_mm, device, smoke=smoke)
    telemetry = _collect_probe2a_telemetry(model, val_mm, device, smoke=smoke)

    l2k_key = "bpb_L512" if smoke else "bpb_L2048"
    l8k_v = long_ctx.get("L_8192") or {}
    l32k_v = long_ctx.get("L_32768") or {}
    print(
        f"  [3A S1_5M EVAL {arm_name:32s}] Val={val_bpb:.4f} OW6={ow6['mean_openweb_bpb']:.4f} "
        f"L2K={extrap.get(l2k_key)} L8K={l8k_v.get('bpb')} L32K={l32k_v.get('bpb')} | "
        f"ICL={icl_res['mean_target_bpb']}BPB ({icl_res['mean_byte_acc_pct']}%) | "
        f"32K_KB={cache_info['cache_32k_kb_bf16']} | "
        f"null_mass={telemetry['bea_null_mass_mean']} S_fro_max={telemetry['S_fro_max']}",
        flush=True,
    )
    return {
        "arm": arm_name,
        "train": train_meta,
        "cache_32k": cache_info,
        "live_decode_throughput": decode_bench,
        "streaming_parity": parity_info,
        "telemetry": telemetry,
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


def _eval_probe2a_track_3b(
    arm_name: str,
    model: CalciteV7LM,
    cfg: CalciteV7Config,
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
    rope_32k_kb: float,
) -> dict[str, Any]:
    spec = TIER_SPECS["S1_5M"]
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
    cache_info = _compute_probe2a_32k_cache_info(cfg, kind, rope_32k_kb)
    parity_info = _audit_probe2a_stream_parity(model, kind, val_mm, device, smoke=smoke)
    telemetry = _collect_probe2a_telemetry(model, val_mm, device, smoke=smoke)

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
        f"  [3B S1_5M EVAL {arm_name:32s}] S5={s5_k2:.1f}/{s5_k4:.1f}/{s5_k8:.1f}/{s5_k16:.1f}% | "
        f"Ndl@1500={l1500.get('needle_exact_pct')}% (b={l1500.get('needle_byte_pct')}%) "
        f"OV={l1500.get('ov_new_exact_pct')}%/{l1500.get('ov_stale_exact_pct')}% "
        f"Trap={l1500.get('trap_refusal_pct')}% | Ndl@8192={l8192.get('needle_exact_pct')}% | "
        f"Val={val_bpb:.4f} gamma_rec={telemetry['dense_ptr_v4'].get('gamma_rec_eff')} S_fro_max={telemetry['S_fro_max']}",
        flush=True,
    )
    return {
        "arm": arm_name,
        "train": train_meta,
        "cache_32k": cache_info,
        "streaming_parity": parity_info,
        "telemetry": telemetry,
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


def _compute_probe2a_gates(payload: dict[str, Any], base_v6: dict[str, Any]) -> dict[str, Any]:
    ring_key = "Calcite_v7_P2A_Ring_5M_1phase"
    unb_key = "Calcite_v7_P2A_Unbounded_5M_1phase"
    arms_3a = (payload.get("track_3a_pure_lm") or {}).get("arms") or {}
    arms_3b = (payload.get("track_3b_paired_cog_paraphrase") or {}).get("arms") or {}

    r3a = arms_3a.get(ring_key)
    u3a = arms_3a.get(unb_key)
    r3b = arms_3b.get(ring_key)
    u3b = arms_3b.get(unb_key)

    g: dict[str, Any] = {"ring_arm": ring_key, "unbounded_arm": unb_key}
    if r3a is not None:
        ram_kb = r3a["cache_32k"].get("cache_32k_kb_bf16")
        g["ram_32k_kb_bf16"] = ram_kb
        g["ram_32k_le_600kb"] = bool(ram_kb is not None and float(ram_kb) <= 600.0)
        val_3a = float(r3a["eval"]["val_bpb"])
        base_val = float(base_v6["track_3a_val_bpb"])
        g["val_3a_bpb"] = round(val_3a, 4)
        g["val_3a_delta_vs_v6"] = round(val_3a - base_val, 4)
        g["val_3a_no_degradation"] = bool(val_3a <= base_val + TWO_SIGMA_REF_BPB)
        icl_r = r3a["eval"]["zero_shot_icl"]
        g["icl_4shot_bpb"] = icl_r.get("mean_target_bpb")
        g["icl_4shot_acc_pct"] = icl_r.get("mean_byte_acc_pct")
        g["icl_4shot_improved_vs_v6"] = bool(
            icl_r.get("mean_target_bpb") is not None
            and float(icl_r["mean_target_bpb"]) < float(base_v6["track_3a_icl_bpb"])
            and icl_r.get("mean_byte_acc_pct") is not None
            and float(icl_r["mean_byte_acc_pct"]) > float(base_v6["track_3a_icl_acc_pct"])
        )
        p_r3a = r3a.get("streaming_parity") or {}
        p_u3a = (u3a or {}).get("streaming_parity") or {}
        g["stream_parity_3a_ok"] = bool(
            p_r3a.get("all_parity_lt_2e5")
            and p_r3a.get("o1_ram_constant_128_to_1024", False)
            and p_u3a.get("all_parity_lt_2e5", True)
        )

    if r3b is not None:
        ev = r3b["eval"]
        sm = ev["paraphrase"]["summary_by_length"]
        l1500 = sm.get("L_1500") or sm.get("L_512") or {}
        ndl = l1500.get("needle_exact_pct")
        trp = l1500.get("trap_refusal_pct")
        ov_new = l1500.get("ov_new_exact_pct")
        ov_stale = l1500.get("ov_stale_exact_pct")
        s5_k8 = float(ev["s5_k8_pct"])
        s5_k16 = float(ev["s5_k16_pct"])
        g["needle_1500_exact_pct"] = ndl
        g["trap_1500_refusal_pct"] = trp
        g["ov_1500_new_pct"] = ov_new
        g["ov_1500_stale_pct"] = ov_stale
        g["s5_k8_pct"] = s5_k8
        g["s5_k16_pct"] = s5_k16
        g["needle_1500_ge_75"] = bool(ndl is not None and float(ndl) >= 75.0)
        g["trap_1500_ge_85"] = bool(trp is not None and float(trp) >= 85.0)
        g["ov_stale_1500_le_5"] = bool(ov_stale is not None and float(ov_stale) <= 5.0)
        g["s5_k8_retained_ge_75"] = bool(s5_k8 >= 75.0)
        p_r3b = r3b.get("streaming_parity") or {}
        p_u3b = (u3b or {}).get("streaming_parity") or {}
        g["stream_parity_3b_ok"] = bool(
            p_r3b.get("all_parity_lt_2e5")
            and p_r3b.get("o1_ram_constant_128_to_1024", False)
            and p_u3b.get("all_parity_lt_2e5", True)
        )
        if u3b is not None:
            u_sm = u3b["eval"]["paraphrase"]["summary_by_length"]
            u_l1500 = u_sm.get("L_1500") or u_sm.get("L_512") or {}
            g["unbounded_needle_1500_exact_pct"] = u_l1500.get("needle_exact_pct")
            g["unbounded_trap_1500_refusal_pct"] = u_l1500.get("trap_refusal_pct")
            g["unbounded_ov_1500_stale_pct"] = u_l1500.get("ov_stale_exact_pct")

    if r3a is not None and r3b is not None:
        g["stream_parity_ok"] = bool(g["stream_parity_3a_ok"] and g["stream_parity_3b_ok"])
        g["stop_crane_triggered"] = bool(
            (not g["ram_32k_le_600kb"])
            or (not g["val_3a_no_degradation"])
            or (not g["icl_4shot_improved_vs_v6"])
            or (not g["needle_1500_ge_75"])
            or (not g["trap_1500_ge_85"])
            or (not g["ov_stale_1500_le_5"])
            or (not g["s5_k8_retained_ge_75"])
        )
        g["probe2a_pass"] = bool(g["stream_parity_ok"] and (not g["stop_crane_triggered"]))
    return g


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Phase R Probe 2A (Option A): 2x SWA + 2x BEA + 2x DP(n_h=4) + DensePtrV4 (S1_5M)"
    )
    ap.add_argument("--bea-ring-cap", type=int, default=160)
    ap.add_argument("--bea-local-window", type=int, default=64)
    ap.add_argument("--bea-kv-heads", type=int, default=2)
    ap.add_argument("--store-max-entries", type=int, default=1024)
    ap.add_argument("--nh", type=int, default=4)
    ap.add_argument("--track", choices=("lm", "cog", "all"), default="all")
    ap.add_argument("--steps-lm", type=int, default=800)
    ap.add_argument("--steps-cog", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data_cache")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", "--smoke-local", dest="smoke", action="store_true")
    args = ap.parse_args(argv)

    bea_cap_eff = min(12, int(args.bea_ring_cap)) if args.smoke else int(args.bea_ring_cap)
    bea_win_eff = min(10, int(args.bea_local_window)) if args.smoke else int(args.bea_local_window)
    store_cap_eff = min(16, int(args.store_max_entries)) if args.smoke else int(args.store_max_entries)

    PHASE_R_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = (
        args.out
        if args.out is not None
        else (
            PHASE_R_OUT_DIR
            / (
                "smoke_probe2a_s1_5m_bea_denseptr.json"
                if args.smoke
                else "probe2a_s1_5m_bea_denseptr.json"
            )
        )
    )
    device = "cuda" if has_usable_cuda() else "cpu"
    spec = TIER_SPECS["S1_5M"]
    t0_all = time.perf_counter()

    assert BASELINE_V6_JSON.is_file(), f"Missing v6 baseline JSON: {BASELINE_V6_JSON}"
    v6_json = json.loads(BASELINE_V6_JSON.read_text(encoding="utf-8"))
    v6_3a = v6_json["track_3a_pure_lm"]["arms"]["Calcite_v5_Ring1024_5M_1phase"]
    v6_3b = v6_json["track_3b_paired_cog_paraphrase"]["arms"]["Calcite_v5_Ring1024_5M_1phase"]
    base_v6 = {
        "source_json": str(BASELINE_V6_JSON.relative_to(ROOT_DIR)),
        "arm": "Calcite_v5_Ring1024_5M_1phase",
        "params_total": v6_3a["train"]["params_total"],
        "ring1024_32k_kb_bf16": v6_3a["cache_32k"]["cache_32k_kb_bf16"],
        "track_3a_step1_digest": v6_3a["train"]["step1_digest"],
        "track_3a_last_digest": v6_3a["train"]["last_digest"],
        "track_3a_val_bpb": v6_3a["eval"]["val_bpb"],
        "track_3a_ow6_bpb": v6_3a["eval"]["openweb_6"]["mean_openweb_bpb"],
        "track_3a_icl_bpb": v6_3a["eval"]["zero_shot_icl"]["mean_target_bpb"],
        "track_3a_icl_acc_pct": v6_3a["eval"]["zero_shot_icl"]["mean_byte_acc_pct"],
        "track_3b_step1_digest": v6_3b["train"]["step1_digest"],
        "track_3b_last_digest": v6_3b["train"]["last_digest"],
        "track_3b_s5": {
            k: v6_3b["eval"]["cognitive"]["s5"][k]["exact_pct"] for k in ("k2", "k4", "k8", "k16")
        },
        "track_3b_needle_1500_exact_pct": v6_3b["eval"]["paraphrase"]["summary_by_length"]["L_1500"]["needle_exact_pct"],
        "track_3b_ov_1500_new_pct": v6_3b["eval"]["paraphrase"]["summary_by_length"]["L_1500"]["ov_new_exact_pct"],
        "track_3b_ov_1500_stale_pct": v6_3b["eval"]["paraphrase"]["summary_by_length"]["L_1500"]["ov_stale_exact_pct"],
        "track_3b_trap_1500_pct": v6_3b["eval"]["paraphrase"]["summary_by_length"]["L_1500"]["trap_refusal_pct"],
    }

    base_p1: dict[str, Any] = {}
    if BASELINE_P1_JSON.is_file():
        p1_json = json.loads(BASELINE_P1_JSON.read_text(encoding="utf-8"))
        p1_3a = p1_json["track_3a_pure_lm"]["arms"]["Calcite_v7_P1_nh4_Ring1024_5M_1phase"]
        p1_3b = p1_json["track_3b_paired_cog_paraphrase"]["arms"]["Calcite_v7_P1_nh4_Ring1024_5M_1phase"]
        base_p1 = {
            "source_json": str(BASELINE_P1_JSON.relative_to(ROOT_DIR)),
            "arm": "Calcite_v7_P1_nh4_Ring1024_5M_1phase",
            "params_total": p1_3a["train"]["params_total"],
            "ring1024_32k_kb_bf16": p1_3a["cache_32k"]["cache_32k_kb_bf16"],
            "track_3a_step1_digest": p1_3a["train"]["step1_digest"],
            "track_3a_last_digest": p1_3a["train"]["last_digest"],
            "track_3a_val_bpb": p1_3a["eval"]["val_bpb"],
            "track_3a_ow6_bpb": p1_3a["eval"]["openweb_6"]["mean_openweb_bpb"],
            "track_3a_icl_bpb": p1_3a["eval"]["zero_shot_icl"]["mean_target_bpb"],
            "track_3a_icl_acc_pct": p1_3a["eval"]["zero_shot_icl"]["mean_byte_acc_pct"],
            "track_3b_step1_digest": p1_3b["train"]["step1_digest"],
            "track_3b_last_digest": p1_3b["train"]["last_digest"],
            "track_3b_s5": {
                k: p1_3b["eval"]["cognitive"]["s5"][k]["exact_pct"] for k in ("k2", "k4", "k8", "k16")
            },
            "track_3b_needle_1500_exact_pct": p1_3b["eval"]["paraphrase"]["summary_by_length"]["L_1500"]["needle_exact_pct"],
            "track_3b_ov_1500_new_pct": p1_3b["eval"]["paraphrase"]["summary_by_length"]["L_1500"]["ov_new_exact_pct"],
            "track_3b_ov_1500_stale_pct": p1_3b["eval"]["paraphrase"]["summary_by_length"]["L_1500"]["ov_stale_exact_pct"],
            "track_3b_trap_1500_pct": p1_3b["eval"]["paraphrase"]["summary_by_length"]["L_1500"]["trap_refusal_pct"],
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
        "phase": "Phase_R_Probe2A_Calcite_v7_BEA_DensePtrV4",
        "tier": "S1_5M",
        "n_h": int(args.nh),
        "bea_local_window": bea_win_eff,
        "bea_ring_cap": bea_cap_eff,
        "bea_n_kv_heads": 1 if args.smoke else int(args.bea_kv_heads),
        "store_max_entries": store_cap_eff,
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
    payload["baseline_v6_denseptr_v3"] = base_v6
    if base_p1:
        payload["baseline_v7_probe1_nh4"] = base_p1
    save_json_atomic(out_path, payload)

    rope_32k_kb = _get_rope_32k_kb(spec, args.smoke)
    unb_key = "Calcite_v7_P2A_Unbounded_5M_1phase"
    ring_key = "Calcite_v7_P2A_Ring_5M_1phase"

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
            assert exp_d1 == base_v6["track_3a_step1_digest"]
            assert exp_d_last == base_v6["track_3a_last_digest"]
            if base_p1:
                assert exp_d1 == base_p1["track_3a_step1_digest"]
                assert exp_d_last == base_p1["track_3a_last_digest"]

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
                "bit_identical_to_v6_and_p1": (
                    (exp_d1 == base_v6["track_3a_step1_digest"] and exp_d_last == base_v6["track_3a_last_digest"])
                    if ((not args.smoke) and steps_lm == 800 and int(args.seed) == 2026)
                    else None
                ),
                "arms": arms_out,
            }
            payload["probe2a_gates"] = _compute_probe2a_gates(payload, base_v6)
            save_json_atomic(out_path, payload)

        ckpt_lm = PHASE_R_OUT_DIR / "probe2a_s1_5m_lm.pt"
        if not (args.resume and unb_key in arms_out and ring_key in arms_out):
            model, cfg, train_meta, digests = _train_probe2a_arm(
                unb_key,
                bea_local_window=bea_win_eff,
                bea_n_kv_heads=int(args.bea_kv_heads),
                n_h=int(args.nh),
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
            if not args.smoke:
                save_v7_checkpoint(
                    ckpt_lm,
                    model,
                    meta={"tier": "S1_5M", "probe": "2A", "track": "lm", "seed": int(args.seed), "train_meta": train_meta},
                )

            arms_out[unb_key] = _eval_probe2a_track_3a(
                unb_key, model, cfg, "v7", train_meta, val_mm, eval_wins, device, seq_len, args.smoke, rope_32k_kb
            )
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            _flush_3a()

            ring_m, ring_cfg = _make_probe2a_ring_copy(
                sd_cpu,
                bea_ring_cap=bea_cap_eff,
                bea_local_window=bea_win_eff,
                store_max_entries=store_cap_eff,
                n_h=int(args.nh),
                bea_n_kv_heads=int(args.bea_kv_heads),
                device=device,
                smoke=bool(args.smoke),
            )
            ring_meta = copy.deepcopy(train_meta)
            ring_meta["arm"] = ring_key
            ring_meta["derived_from_zero_retraining"] = unb_key
            arms_out[ring_key] = _eval_probe2a_track_3a(
                ring_key, ring_m, ring_cfg, "v7_ring", ring_meta, val_mm, eval_wins, device, seq_len, args.smoke, rope_32k_kb
            )
            del ring_m
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            _flush_3a()
        else:
            print(f"\n[Resume Track 3A] Skipping finished `{unb_key}` + `{ring_key}`.", flush=True)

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
            assert exp_d1 == base_v6["track_3b_step1_digest"]
            assert exp_d_last == base_v6["track_3b_last_digest"]
            if base_p1:
                assert exp_d1 == base_p1["track_3b_step1_digest"]
                assert exp_d_last == base_p1["track_3b_last_digest"]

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
                "bit_identical_to_v6_and_p1": (
                    (exp_d1 == base_v6["track_3b_step1_digest"] and exp_d_last == base_v6["track_3b_last_digest"])
                    if ((not args.smoke) and steps_cog == 1200 and int(args.seed) == 2026)
                    else None
                ),
                "arms": arms_out_3b,
            }
            payload["probe2a_gates"] = _compute_probe2a_gates(payload, base_v6)
            save_json_atomic(out_path, payload)

        ckpt_cog = PHASE_R_OUT_DIR / "probe2a_s1_5m_cog.pt"
        if not (args.resume and unb_key in arms_out_3b and ring_key in arms_out_3b):
            model, cfg, train_meta, digests = _train_probe2a_arm(
                unb_key,
                bea_local_window=bea_win_eff,
                bea_n_kv_heads=int(args.bea_kv_heads),
                n_h=int(args.nh),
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
            if not args.smoke:
                save_v7_checkpoint(
                    ckpt_cog,
                    model,
                    meta={"tier": "S1_5M", "probe": "2A", "track": "cog", "seed": int(args.seed), "train_meta": train_meta},
                )

            arms_out_3b[unb_key] = _eval_probe2a_track_3b(
                unb_key,
                model,
                cfg,
                "v7",
                train_meta,
                val_mm,
                eval_wins_512,
                s5_suites,
                ov_suites,
                trap_suites,
                tok,
                device,
                args.smoke,
                rope_32k_kb,
            )
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            _flush_3b()

            ring_m, ring_cfg = _make_probe2a_ring_copy(
                sd_cpu,
                bea_ring_cap=bea_cap_eff,
                bea_local_window=bea_win_eff,
                store_max_entries=store_cap_eff,
                n_h=int(args.nh),
                bea_n_kv_heads=int(args.bea_kv_heads),
                device=device,
                smoke=bool(args.smoke),
            )
            ring_meta = copy.deepcopy(train_meta)
            ring_meta["arm"] = ring_key
            ring_meta["derived_from_zero_retraining"] = unb_key
            arms_out_3b[ring_key] = _eval_probe2a_track_3b(
                ring_key,
                ring_m,
                ring_cfg,
                "v7_ring",
                ring_meta,
                val_mm,
                eval_wins_512,
                s5_suites,
                ov_suites,
                trap_suites,
                tok,
                device,
                args.smoke,
                rope_32k_kb,
            )
            del ring_m
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            _flush_3b()
        else:
            print(f"\n[Resume Track 3B] Skipping finished `{unb_key}` + `{ring_key}`.", flush=True)

    payload["meta"]["elapsed_s"] = round(time.perf_counter() - t0_all, 1)
    payload["probe2a_gates"] = _compute_probe2a_gates(payload, base_v6)
    save_json_atomic(out_path, payload)
    print(
        f"\n[PHASE R PROBE 2A COMPLETE] elapsed={payload['meta']['elapsed_s']}s | Saved -> {out_path}",
        flush=True,
    )
    print(json.dumps(payload["probe2a_gates"], indent=2), flush=True)


if __name__ == "__main__":
    main()
