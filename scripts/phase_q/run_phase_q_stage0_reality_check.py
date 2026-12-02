"""
Phase Q (`Calcite v5`) Stage 0: Reality Crash-Test & Control 1-Phase Pure-LM `5M` Battle
(`scripts/run_phase_q_stage0_reality_check.py`).

Three strictly isolated diagnostic stages before designing `calcite_v5/`:
- **Part A (Paraphrase Crash-Test on Saved 25M Checkpoints):**
  Runs `benchmarks/phase_q_paraphrase_probe.py` (`ParaphrasedNeedle`, `ParaphrasedOverwrite`,
  `ParaphrasedTrap` across `L = 512, 1500, 4096, 8192`) on frozen baselines:
  `checkpoints/calcite_v4_s2_25m_utf8_lut.pt`, `checkpoints/calcite_v31_s2_25m_utf8_lut.pt`,
  and `checkpoints/phase_p_fp/stage2_fp.pt` (read-only).
- **Part B (Causal Root-Cause Diagnosis of `OrigRefCode 1500B` `v4 FP 6.25%` vs `v4 LUT 37.5%`):**
  Tests exact `seed=7777` `OrigRefCode_1500B` (`16` samples, `val_len=8`) across `v4 FP (BF16)`,
  `v4 FP (FP32)`, and `v4 LUT`, both `BIC=ON` and `BIC=OFF`, replaying internal `ByteInductionCache`
  write gates, slot retention / collision counts, Q/K cosine alignment, confidence gates, and
  per-byte position `[0..7]` accuracy.
- **Part C (Control 1-Phase Pure-LM `5M` Battle, `seed=2026`, `800` steps, ZERO S_5/OV/MQAR/OW6 injections):**
  Trains 3 parameter-matched (`< 1%`) byte-level models from random init in ONE phase with
  bit-identical pure `train_mm` batches, `MuonAdamWHybrid`, and `WSDLRSchedule`:
  1. `Calcite_v4_P4_dca_5M_1phase` (locked UTF-8 router loaded once, DCA=ON, BIC=ON from step 1)
  2. `RoPE_5M_Muon`
  3. `HybridDeltaSWA_5M_Muon`
  Evaluates `Val BPB (L=512)` + `2*sigma`, `L=2048` extrap, `OW6`, `L=8192` stress, and `ParaphraseSuite`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_paraphrase_probe import (  # noqa: E402
    ALPHABET,
    eval_paraphrase_suite,
    verify_zero_prefix_overlap,
)
from calcite_v2 import (  # noqa: E402
    CalciteV2Config,
    CalciteV2LM,
    compute_v2_state_cache_kb,
)
from calcite_v2.byte_induct_cache import _hash_2scale_seq  # noqa: E402
from experiments.scaling_phase_k.byte_baselines import (  # noqa: E402
    HybridDeltaSWAConfig,
    ScaledHybridDeltaSWALM,
    build_matched_baselines_for_tier,
    compute_hybrid_delta_cache_kb,
    compute_rope_cache_kb,
)
from experiments.scaling_phase_k.eval_suite import (  # noqa: E402
    BatchPrefetcher,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_val_memmap_bpb,
    has_usable_cuda,
    is_lut_model,
    load_utf8_corpus_array,
    sample_memmap_batch,
    sync_if_cuda,
)
from kernels.fast_calcite_scans import (  # noqa: E402
    compile_calcite_v2,
    unwrap_compiled_state_dict,
)
from scripts.colab_phase_k_scaling_runner import (  # noqa: E402
    _assert_router_unchanged,
    _snapshot_router_params,
)
from scripts.colab_phase_l_v2_runner import (  # noqa: E402
    build_eval_bundles,
    ensure_phase_k_corpus,
    eval_long_context_stress,
    load_frozen_router_into,
    set_all_seeds,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phases_l_p.run_phase_l_closure_25m import load_calcite_v2_lut_checkpoint  # noqa: E402
from scripts.phases_l_p.run_phase_n_mqar_probe_5m import _enc, eval_ood_verbatim_ladder  # noqa: E402
from scripts.phases_l_p.run_phase_o_tier2_ablations_5m import run_gate2_init_probe  # noqa: E402
from scripts.phases_l_p.run_phase_p_5m_tournament import (  # noqa: E402
    TWO_SIGMA_REF_BPB,
    _check_utf8_zero_mid_cuts,
    build_phase_p_5m_config,
)
from simvq_split.baselines import BaselineConfig, RoPETransformerLM  # noqa: E402
from simvq_split.tokenizer import ByteBPETokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Read-Only Loaders & Baseline Gate-2 Probe
# ---------------------------------------------------------------------------


def load_calcite_v4_fp_checkpoint(path: Path, device: str) -> Tuple[CalciteV2LM, CalciteV2Config]:
    """Loads `checkpoints/phase_p_fp/stage2_fp.pt` read-only with `strict=True`."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg_raw = blob.get("config") or blob.get("simvq_split_config")
    assert isinstance(cfg_raw, dict), f"Unexpected config schema in {path}: {list(blob.keys())}"
    cfg = CalciteV2Config(**cfg_raw)
    sd = blob.get("state_dict") or blob.get("model_state_dict")
    assert isinstance(sd, dict), f"Unexpected state_dict schema in {path}: {list(blob.keys())}"
    # Clean any accidental _orig_mod prefixes if ever saved
    clean_sd = {k.replace("._orig_mod.", "."): v for k, v in sd.items()}

    model = CalciteV2LM(cfg).to(device)
    model.load_state_dict(clean_sd, strict=True)
    model.byte_chunker.byte_chunk_mode = str(cfg.byte_chunk_mode)
    model.byte_chunker.target_chunk_bytes = float(cfg.target_chunk_bytes)
    model.byte_chunker.use_static_m_cap = bool(cfg.use_static_m_cap)
    model.byte_chunker.lock_router(True)
    model.set_crystal_schedule(1, 1)
    model.set_snap_alpha(1.0)
    model.set_dca_active(True)
    model.set_bic_active(True)
    model.eval()
    return model, cfg


def run_generic_gate2_probe(
    model: nn.Module,
    xb: torch.Tensor,
    yb: torch.Tensor,
    device: str,
    use_amp: bool,
) -> Dict[str, Any]:
    """Gate-2 init-std & 100% live finite gradient probe for any LM (`RoPE`, `HybridDelta`, `Calcite`)."""
    if isinstance(model, CalciteV2LM):
        return run_gate2_init_probe(model, xb, yb, device, use_amp)

    model.train()
    model.zero_grad(set_to_none=True)
    stds: Dict[str, float] = {}
    hooks: List[Any] = []

    def _mk_hook(nm: str):
        def _fn(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor):
                stds[nm] = round(float(t.detach().float().std().item()), 5)

        return _fn

    for nm, mod in [
        ("norm_f", getattr(model, "norm_f", None)),
        ("lm_head", getattr(model, "lm_head", None)),
    ]:
        if mod is not None:
            hooks.append(mod.register_forward_hook(_mk_hook(nm)))

    try:
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
            lg = model(xb)
            loss = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100)
        loss.backward()
    finally:
        for h in hooks:
            h.remove()

    n_req = 0
    n_nz = 0
    n_nf = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        n_req += 1
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            n_nf += 1
        elif float(p.grad.abs().max().item()) > 0.0:
            n_nz += 1
    model.zero_grad(set_to_none=True)
    return {
        "init_loss": round(float(loss.detach().item()), 4),
        "block_std": stds,
        "trainable_params_tensors": n_req,
        "live_finite_grad_tensors": n_nz,
        "nonfinite_grad_tensors": n_nf,
        "all_grads_finite": n_nf == 0,
    }


# ---------------------------------------------------------------------------
# 2. Part B: Causal Diagnosis of `OrigRefCode 1500B` (`v4 FP 6.25%` vs `v4 LUT 37.5%`)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def diagnose_orig_ref_code_1500b(
    model: CalciteV2LM,
    val_mm: np.ndarray,
    device: str,
    *,
    tag: str,
    use_amp: bool,
    n_samples: int = 16,
    haystack_bytes: int = 1500,
    val_len: int = 8,
    seed: int = 7777,
) -> Dict[str, Any]:
    """
    Replays `OrigRefCode_1500B` and inspects `ByteInductionCache` internal write gates,
    hash-slot collisions/retention, Q/K cosine similarity, read confidence, and per-position `[0..7]`
    accuracy, testing BOTH `BIC=ON` and `BIC=OFF` (always restoring `True` afterwards).
    """
    rng_py = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    h_orig = min(int(haystack_bytes), len(val_mm) - 64)
    max_start = max(1, len(val_mm) - h_orig - 64)

    samples: List[Dict[str, Any]] = []
    s_pre_ids = _enc("\nImportant reference code: ")
    qh_ids = _enc("\nRepeat the important reference code: ")
    for _ in range(n_samples):
        code = "".join(rng_py.choice(ALPHABET) for _ in range(val_len))
        pos = int(rng_np.integers(0, max_start))
        raw = val_mm[pos : pos + h_orig].astype(np.int64).tolist()
        s_w = _enc(f"\nImportant reference code: {code}.\n")
        s_wo = _enc("\nImportant reference note: standard.\n")
        t_ids = _enc(code)
        seq_w = raw[:128] + s_w + raw[128:] + qh_ids + t_ids
        seq_wo = raw[:128] + s_wo + raw[128:] + qh_ids + t_ids
        # In `x_seq = seq_w[:-1]`:
        #   - `t_write_tok[j]` is index in `x_seq` where `x_seq[t] == t_ids[j]`
        #     (recall BIC writes `u_t = val_emb(x[t])` with key from `t-1` into slot `sw[t] = sq[t-1]`).
        #   - `t_query_pred[j]` is index in `x_seq` whose logit predicts `y_seq[t] == t_ids[j]`.
        w_start = 128 + len(s_pre_ids)
        q_start = len(seq_w) - 1 - len(t_ids)
        samples.append(
            {
                "code": code,
                "seq_w": seq_w,
                "seq_wo": seq_wo,
                "t_ids": t_ids,
                "w_start": w_start,
                "q_start": q_start,
            }
        )

    def _run_condition(bic_on: bool) -> Dict[str, Any]:
        prev_bic = bool(getattr(model, "_bic_active", True))
        model.set_bic_active(bic_on)
        model.eval()
        captured: List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = []
        bic = model.byte_chunker.byte_induct_cache
        hk = None
        if bic_on and bic is not None:
            def _cap(_m, args, kwargs, _out):
                tok_t, h_ctx_t = args[0], args[1]
                t_p6 = kwargs.get("t_pad6") if kwargs else None
                captured.append((tok_t.detach(), h_ctx_t.detach(), t_p6.detach() if t_p6 is not None else None))

            hk = bic.register_forward_hook(_cap, with_kwargs=True)

        pos_hits = [0] * val_len
        exact_hits = 0
        bacc_l: List[float] = []
        bpb_w_l: List[float] = []
        bpb_wo_l: List[float] = []

        # Internal BIC diagnostic accumulators
        beta_write_s0: List[float] = []
        beta_write_s1: List[float] = []
        beta_all_s0: List[float] = []
        beta_all_s1: List[float] = []
        coll_s0: List[int] = []
        coll_s1: List[int] = []
        surv_s0: List[float] = []
        surv_s1: List[float] = []
        sim_s0_pos0: List[float] = []
        sim_s0_rest: List[float] = []
        sim_s1_pos0: List[float] = []
        sim_s1_rest: List[float] = []
        conf_s0_pos0: List[float] = []
        conf_s1_pos0: List[float] = []
        f_r_s0_pos0: List[float] = []
        f_r_s1_pos0: List[float] = []
        gate_pos0: List[float] = []
        ratio_bic_to_h_pos0: List[float] = []
        prefix_match_ok = 0

        try:
            for smp in samples:
                lens = [len(smp["seq_w"]) - 1, len(smp["seq_wo"]) - 1]
                max_l = max(lens)
                x_np = np.zeros((2, max_l), dtype=np.int64)
                y_np = np.zeros((2, max_l), dtype=np.int64)
                x_np[0, : lens[0]] = smp["seq_w"][:-1]
                y_np[0, : lens[0]] = smp["seq_w"][1:]
                x_np[1, : lens[1]] = smp["seq_wo"][:-1]
                y_np[1, : lens[1]] = smp["seq_wo"][1:]
                xb = torch.from_numpy(x_np).to(device)
                yb = torch.from_numpy(y_np).to(device)
                captured.clear()

                with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                    lg = model(xb)
                lg_f = lg.float()
                q0, q1 = smp["q_start"], smp["q_start"] + val_len
                lg_w = lg_f[0, q0:q1]
                yt_w = yb[0, q0:q1]
                lg_wo = lg_f[1, lens[1] - val_len : lens[1]]
                yt_wo = yb[1, lens[1] - val_len : lens[1]]

                bpb_w = float(F.cross_entropy(lg_w, yt_w).item() / math.log(2.0))
                bpb_wo = float(F.cross_entropy(lg_wo, yt_wo).item() / math.log(2.0))
                eq = (lg_w.argmax(dim=-1) == yt_w).detach().cpu().tolist()
                for j, ok in enumerate(eq):
                    pos_hits[j] += int(ok)
                exact_hits += int(all(eq))
                bacc_l.append(float(sum(eq)) / float(val_len))
                bpb_w_l.append(bpb_w)
                bpb_wo_l.append(bpb_wo)

                if bic_on and bic is not None and captured:
                    tok_cap, h_ctx_cap, t_p6_cap = captured[-1]
                    # Inspect row 0 (`with needle`) only
                    t_row = tok_cap[0:1, : lens[0]]
                    h_row = h_ctx_cap[0:1, : lens[0]]
                    p6_row = t_p6_cap[0:1, : lens[0] + 6] if t_p6_cap is not None else None
                    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                        sq4, sq7 = _hash_2scale_seq(t_row, bic.n_slots, t_pad6=p6_row)
                        sq = torch.stack((sq4, sq7), dim=2)  # (1, L, 2)
                        sw = F.pad(sq[:, :-1], (0, 0, 1, 0), value=0)
                        v_flat = bic.val_emb(t_row.clamp(0, bic.vocab_size - 1)).float()
                        q_sig = bic._safe_unit(bic.q_proj(h_row).view(1, lens[0], 2, bic.d_sig))
                        k_sig_tail = bic._safe_unit(bic.k_proj(h_row[:, :-1]).view(1, lens[0] - 1, 2, bic.d_sig))
                        k_sig = F.pad(k_sig_tail, (0, 0, 0, 0, 1, 0), value=0.0)
                        beta_st_t, _ = bic._compute_beta(h_row[:, :-1], v_flat[:, 1:])
                        beta_eff = F.pad(beta_st_t, (0, 0, 1, 0), value=0.0)
                        ones = torch.ones((1, lens[0], 2, 1), device=h_row.device, dtype=torch.float32)
                        u_all = torch.cat((k_sig, v_flat.view(1, lens[0], 2, bic.d_v), ones), dim=-1)
                        with torch.amp.autocast(device_type=device, dtype=torch.float32, enabled=False):
                            u_read = bic._scan_blocks_pytorch(sq, sw, beta_eff, u_all)
                        k_r = bic._safe_unit(u_read[..., : bic.d_sig])
                        f_r = u_read[..., -1].clamp(0.0, 1.0)
                        sim_read = (q_sig * k_r).sum(dim=-1)  # (1, L, 2)
                        r_sc = bic.read_scale.float().clamp(1.0, 24.0).view(1, 1, 2)
                        r_th = bic.read_thresh.float().clamp(-0.5, 0.95).view(1, 1, 2)
                        conf = torch.sigmoid(r_sc * (sim_read - r_th)) * f_r
                        gate_out = (2.0 * torch.sigmoid(bic.out_gate(h_row))).squeeze(-1)  # (1, L)
                        bic_out = gate_out.unsqueeze(-1).to(h_row.dtype) * bic.out_proj(
                            bic.out_norm(bic._decode_read_u(u_read, q_sig).to(h_row.dtype))
                        )

                    w0 = smp["w_start"]
                    beta_all_s0.append(float((beta_eff[0, :, 0] > 0.0).float().mean().item()))
                    beta_all_s1.append(float((beta_eff[0, :, 1] > 0.0).float().mean().item()))
                    all_sw0 = sw[0, :, 0].detach().cpu().numpy()
                    all_sw1 = sw[0, :, 1].detach().cpu().numpy()
                    all_be0 = beta_eff[0, :, 0].detach().cpu().numpy()
                    all_be1 = beta_eff[0, :, 1].detach().cpu().numpy()

                    # Verify hash alignment at j=0
                    if int(sw[0, w0, 0].item()) == int(sq[0, q0, 0].item()) and int(sw[0, w0, 1].item()) == int(sq[0, q0, 1].item()):
                        prefix_match_ok += 1

                    for j in range(val_len):
                        tw = w0 + j
                        tq = q0 + j
                        beta_write_s0.append(float(beta_eff[0, tw, 0].item()))
                        beta_write_s1.append(float(beta_eff[0, tw, 1].item()))
                        # Collisions strictly in `(tw, tq]` on write slots matching target read slot
                        tgt0 = int(sq[0, tq, 0].item())
                        tgt1 = int(sq[0, tq, 1].item())
                        mid_sw0 = all_sw0[tw + 1 : tq + 1]
                        mid_be0 = all_be0[tw + 1 : tq + 1]
                        m0 = (mid_sw0 == tgt0) & (mid_be0 > 0.0)
                        coll_s0.append(int(m0.sum()))
                        surv_s0.append(float(np.prod(1.0 - mid_be0[m0])) if m0.any() else 1.0)

                        mid_sw1 = all_sw1[tw + 1 : tq + 1]
                        mid_be1 = all_be1[tw + 1 : tq + 1]
                        m1 = (mid_sw1 == tgt1) & (mid_be1 > 0.0)
                        coll_s1.append(int(m1.sum()))
                        surv_s1.append(float(np.prod(1.0 - mid_be1[m1])) if m1.any() else 1.0)

                        # Direct cosine between write k_sig[tw] and query q_sig[tq]
                        cos0 = float((k_sig[0, tw, 0] * q_sig[0, tq, 0]).sum().item())
                        cos1 = float((k_sig[0, tw, 1] * q_sig[0, tq, 1]).sum().item())
                        if j == 0:
                            sim_s0_pos0.append(cos0)
                            sim_s1_pos0.append(cos1)
                            conf_s0_pos0.append(float(conf[0, tq, 0].item()))
                            conf_s1_pos0.append(float(conf[0, tq, 1].item()))
                            f_r_s0_pos0.append(float(f_r[0, tq, 0].item()))
                            f_r_s1_pos0.append(float(f_r[0, tq, 1].item()))
                            gate_pos0.append(float(gate_out[0, tq].item()))
                            hn = max(1e-6, float(h_row[0, tq].float().norm().item()))
                            bn = float(bic_out[0, tq].float().norm().item())
                            ratio_bic_to_h_pos0.append(bn / hn)
                        else:
                            sim_s0_rest.append(cos0)
                            sim_s1_rest.append(cos1)
        finally:
            if hk is not None:
                hk.remove()
            model.set_bic_active(prev_bic)

        out: Dict[str, Any] = {
            "bic_active": bic_on,
            "use_amp_bf16": bool(use_amp),
            "exact_match_pct": round(100.0 * exact_hits / max(1, n_samples), 2),
            "byte_acc_pct": round(100.0 * float(np.mean(bacc_l)), 2),
            "needle_bpb_with": round(float(np.mean(bpb_w_l)), 4),
            "needle_bpb_without": round(float(np.mean(bpb_wo_l)), 4),
            "recall_gain_bpb": round(float(np.mean(bpb_wo_l) - np.mean(bpb_w_l)), 4),
            "per_position_acc_pct": [round(100.0 * h / max(1, n_samples), 1) for h in pos_hits],
        }
        if bic_on and bic is not None and beta_write_s0:
            out["bic_internals"] = {
                "read_scale": [round(float(x), 3) for x in bic.read_scale.detach().cpu().tolist()],
                "read_thresh": [round(float(x), 3) for x in bic.read_thresh.detach().cpu().tolist()],
                "slot_hash_match_at_pos0_cnt": f"{prefix_match_ok}/{n_samples}",
                "global_write_rate_s0": round(float(np.mean(beta_all_s0)), 4),
                "global_write_rate_s1": round(float(np.mean(beta_all_s1)), 4),
                "needle_write_beta_mean_s0": round(float(np.mean(beta_write_s0)), 4),
                "needle_write_beta_mean_s1": round(float(np.mean(beta_write_s1)), 4),
                "needle_write_beta_pos0_s0": round(float(np.mean(beta_write_s0[0::val_len])), 4),
                "needle_write_beta_pos0_s1": round(float(np.mean(beta_write_s1[0::val_len])), 4),
                "haystack_slot_collisions_mean_s0": round(float(np.mean(coll_s0)), 3),
                "haystack_slot_collisions_mean_s1": round(float(np.mean(coll_s1)), 3),
                "haystack_retention_s0": round(float(np.mean(surv_s0)), 4),
                "haystack_retention_s1": round(float(np.mean(surv_s1)), 4),
                "qk_cos_write_to_query_pos0_s0": round(float(np.mean(sim_s0_pos0)), 4),
                "qk_cos_write_to_query_rest_s0": round(float(np.mean(sim_s0_rest)), 4) if sim_s0_rest else None,
                "qk_cos_write_to_query_pos0_s1": round(float(np.mean(sim_s1_pos0)), 4),
                "qk_cos_write_to_query_rest_s1": round(float(np.mean(sim_s1_rest)), 4) if sim_s1_rest else None,
                "read_f_r_pos0_s0": round(float(np.mean(f_r_s0_pos0)), 4),
                "read_f_r_pos0_s1": round(float(np.mean(f_r_s1_pos0)), 4),
                "read_conf_pos0_s0": round(float(np.mean(conf_s0_pos0)), 4),
                "read_conf_pos0_s1": round(float(np.mean(conf_s1_pos0)), 4),
                "out_gate_pos0": round(float(np.mean(gate_pos0)), 4),
                "bic_to_h_norm_ratio_pos0": round(float(np.mean(ratio_bic_to_h_pos0)), 4),
            }
        return out

    res: Dict[str, Any] = {"tag": tag, "bic_on": _run_condition(True), "bic_off": _run_condition(False)}
    if hasattr(model, "set_bic_active"):
        model.set_bic_active(True)
    return res


# ---------------------------------------------------------------------------
# 3. Part C: 1-Phase Pure-LM `5M` Control Battle (`Calcite v4` vs `RoPE` vs `HybridDelta`)
# ---------------------------------------------------------------------------


def _batch_digest(xb: torch.Tensor) -> str:
    arr = xb.detach().cpu().numpy()
    return hashlib.blake2b(arr.tobytes(), digest_size=12).hexdigest()


def train_1phase_pure_lm_arm(
    arm_name: str,
    model: nn.Module,
    *,
    is_calcite: bool,
    cache_kb_l512: float,
    cache_kb_l2048: float,
    cache_kb_l32k: float,
    train_mm: np.ndarray,
    val_mm: np.ndarray,
    eval_wins: Dict[str, List[List[int]]],
    device: str,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    batch_size: int,
    micro_bs: int,
    seq_len: int,
    seed: int,
    paraphrase_lengths: Tuple[int, ...],
    paraphrase_samples: int,
    use_compile: bool,
    smoke: bool,
) -> Tuple[Dict[str, Any], List[str]]:
    print(f"\n==================== [1-PHASE PURE LM: {arm_name}] ====================", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    n_params = int(sum(p.numel() for p in model.parameters()))
    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    router_snap = _snapshot_router_params(model) if is_calcite else {}
    if is_calcite:
        assert isinstance(model, CalciteV2LM)
        model.set_dca_active(True)
        model.set_bic_active(True)
        utf8_chk = _check_utf8_zero_mid_cuts(model, device)
        assert utf8_chk["zero_mid_utf8_cuts"], f"[{arm_name}] Mid-UTF8 cuts: {utf8_chk}"
    else:
        utf8_chk = {"mid_utf8_cuts": 0, "zero_mid_utf8_cuts": True}

    # Gate-2 probe using deterministic pure-LM sample
    rng_probe = np.random.default_rng(seed + 999)
    xb_p, yb_p = sample_memmap_batch(train_mm, min(8, batch_size), seq_len, rng_probe, device)
    yb_p = torch.where(yb_p == 0, torch.full_like(yb_p, -100), yb_p)
    gate2 = run_generic_gate2_probe(model, xb_p, yb_p, device, use_amp)
    gate2["utf8_tracer"] = utf8_chk
    assert gate2["all_grads_finite"], f"Gate-2 non-finite gradients in {arm_name}: {gate2}"
    print(
        f"  [Gate-2 {arm_name}] params={n_params:,} (trainable={n_trainable:,}) | "
        f"cache(512/2K/32K)={cache_kb_l512:.1f}/{cache_kb_l2048:.1f}/{cache_kb_l32k:.1f}KB | "
        f"init_loss={gate2['init_loss']} | live_grads={gate2['live_finite_grad_tensors']}/"
        f"{gate2['trainable_params_tensors']}",
        flush=True,
    )

    compiled_ok = False
    if use_compile and device == "cuda" and is_calcite:
        compiled_ok = bool(compile_calcite_v2(model, mode="default", dynamic=False))

    base_lr = 1.8e-3
    min_lr = 1.2e-4
    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=6.0,
        weight_decay=0.04,
        device=device,
        woodbury_lr_mult=0.45,
        protect_crystal=False,
        ns_schedule="quintic5",
    )
    sched = WSDLRSchedule(
        base_lr=base_lr,
        min_lr=min_lr,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    # Identical pure-LM batch generator across ALL 3 arms
    rng_data = np.random.default_rng(seed + 1000)
    batch_digests: List[str] = []

    def _sample_next():
        xb_c, yb_c = sample_memmap_batch(train_mm, batch_size, seq_len, rng_data, "cpu")
        yb_c = torch.where(yb_c == 0, torch.full_like(yb_c, -100), yb_c)
        batch_digests.append(_batch_digest(xb_c))
        return xb_c, yb_c

    cur_mbs = min(batch_size, micro_bs)
    warmup_measure_steps = 4 if compiled_ok else 2
    chunk_span = 2 if smoke else 25
    t_train0 = time.perf_counter()
    t_steady0: Optional[float] = None
    steady_steps = 0
    chunk_ms: List[float] = []
    chunk_t0: Optional[float] = None
    chunk_cnt = 0
    gpu_step1_digest = ""
    gpu_last_digest = ""
    grad_norms: Dict[int, float] = {}
    ce_history: Dict[int, float] = {}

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
            if is_calcite:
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
                ce_acc_t: Optional[torch.Tensor] = None
                try:
                    for st in range(0, batch_size, cur_mbs):
                        xb = xb_f[st : st + cur_mbs]
                        yb = yb_f[st : st + cur_mbs]
                        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                            lg = model(xb)
                            ce = F.cross_entropy(
                                lg.float().reshape(-1, lg.size(-1)),
                                yb.reshape(-1),
                                ignore_index=-100,
                            )
                            aux = model.get_commitment_loss() if is_calcite else 0.0
                            loss = (ce + (0.04 * aux if is_calcite else 0.0)) / float(n_acc)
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
                    print(f"  [OOM adapt] {arm_name} step={step}: mbs -> {cur_mbs}", flush=True)

            gn_t = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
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
                grad_norms[step] = round(gn_v, 3)
                ce_history[step] = round(ce_v, 4)
                print(
                    f"  [{arm_name:28s}] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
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

    # Verify step-1 and last-step GPU tensors match prefetcher digests
    assert gpu_step1_digest == batch_digests[0], f"{arm_name} step-1 batch digest mismatch!"
    assert gpu_last_digest == batch_digests[-1], f"{arm_name} final batch digest mismatch!"

    router_mut_diff = 0.0
    if is_calcite:
        router_mut_diff = _assert_router_unchanged(model, router_snap, arm_name)
        sd_cpu = unwrap_compiled_state_dict(model)
        cfg_arm = model.cfg
        del model, opt
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        eval_model: nn.Module = CalciteV2LM(cfg_arm).to(device)
        eval_model.load_state_dict(sd_cpu, strict=True)
        eval_model.byte_chunker.lock_router(True)
        eval_model.set_crystal_schedule(1, 1)
        eval_model.set_snap_alpha(1.0)
        eval_model.set_dca_active(True)
        eval_model.set_bic_active(True)
    else:
        del opt
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        eval_model = model
    eval_model.eval()

    # Evaluations: Val + 2*sigma, L=2048 extrap, OW6, L=8192 stress, ParaphraseSuite
    n_val_b = 4 if smoke else 32
    val_bpb = eval_val_memmap_bpb(eval_model, val_mm, seq_len, n_batches=n_val_b, batch_size=16 if not smoke else 4, device=device)

    rng_cal = np.random.default_rng(77777)
    bpb_samples: List[float] = []
    with torch.inference_mode():
        for _ in range(n_val_b):
            xb_v, yb_v = sample_memmap_batch(val_mm, 16 if not smoke else 4, seq_len, rng_cal, device)
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                lg_v = eval_model(xb_v)
            ce_v = float(F.cross_entropy(lg_v.float().reshape(-1, lg_v.size(-1)), yb_v.reshape(-1), ignore_index=0).item())
            bpb_samples.append(ce_v / math.log(2.0))
    arr_b = np.asarray(bpb_samples, dtype=np.float64)
    sem = float(arr_b.std(ddof=1) / math.sqrt(len(arr_b))) if len(arr_b) > 1 else 0.0

    extrap = eval_length_extrapolation_bpb(
        eval_model,
        val_mm,
        device=device,
        l_in=seq_len,
        l_ood=512 if smoke else 2048,
        n_batches=2 if smoke else 12,
        batch_size_ood=2 if smoke else 4,
        reuse_l_in_bpb=val_bpb,
    )
    ow6 = eval_openweb_6domains_any_byte_lm(eval_model, eval_wins, device=device, batch_size=8 if smoke else 16)
    long_stress = eval_long_context_stress(
        eval_model, val_mm, device=device, lengths=(256, 512) if smoke else (2048, 8192)
    )
    paraphrase = eval_paraphrase_suite(
        eval_model, val_mm, device=device, lengths=paraphrase_lengths, n_samples=paraphrase_samples, val_len=4 if smoke else 8
    )

    l2k_key = "bpb_L512" if smoke else "bpb_L2048"
    print(
        f"  [{arm_name:28s} DONE] {steady_ms:.2f}ms/st ({steady_bps:,.0f} B/s) | VRAM={peak_alloc_mb:.0f}MB | "
        f"Val={val_bpb:.4f} | OW6={ow6['mean_openweb_bpb']:.4f} | L2K={extrap.get(l2k_key)} | "
        f"L8K={(long_stress.get('L_8192') or {}).get('bpb')} | "
        f"Para1500_ex={(paraphrase['paraphrased_needle'].get('L_1500') or paraphrase['paraphrased_needle'].get('L_512') or {}).get('exact_match_pct')}%",
        flush=True,
    )

    del eval_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    res = {
        "arm": arm_name,
        "params_total": n_params,
        "params_trainable": n_trainable,
        "cache_kb_L512": round(cache_kb_l512, 2),
        "cache_kb_L2048": round(cache_kb_l2048, 2),
        "cache_kb_L32768": round(cache_kb_l32k, 2),
        "router_max_abs_diff": router_mut_diff,
        "gate2_init": gate2,
        "train": {
            "steps": int(total_steps),
            "total_train_s": round(total_train_s, 2),
            "steady_ms_per_step": round(steady_ms, 2),
            "steady_bytes_per_sec": round(steady_bps, 1),
            "peak_alloc_mb": peak_alloc_mb,
            "peak_reserved_mb": peak_res_mb,
            "compiled": compiled_ok,
            "ce_history": ce_history,
            "grad_norms": grad_norms,
            "step1_digest": batch_digests[0],
            "last_digest": batch_digests[-1],
        },
        "eval": {
            "val_bpb": val_bpb,
            "two_sigma_bpb": round(2.0 * sem, 5),
            "phase_m_ref_two_sigma_bpb": TWO_SIGMA_REF_BPB,
            "extrap": extrap,
            "openweb_6": ow6,
            "long_context": long_stress,
            "paraphrase": paraphrase,
        },
    }
    return res, batch_digests


# ---------------------------------------------------------------------------
# 4. Main Orchestrator (`Stage 0`)
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Q Stage 0: Paraphrase Crash-Test + OrigRef Diagnosis + 1-Phase 5M Control Battle")
    ap.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data_cache")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--steps-5m", type=int, default=800)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--smoke", "--smoke-local", dest="smoke", action="store_true")
    args = ap.parse_args()

    out_path = (
        args.out
        if args.out is not None
        else (
            ROOT_DIR
            / "benchmarks"
            / "phase_q_v5"
            / ("smoke_stage0_reality_check.json" if args.smoke else "stage0_reality_check.json")
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if has_usable_cuda() else "cpu"

    t0_all = time.perf_counter()
    overlap_info = verify_zero_prefix_overlap()
    print(f"[Stage 0 Prefix Audit] {overlap_info}", flush=True)

    train_bin, val_bin = ensure_phase_k_corpus(args.data_dir)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)

    para_lengths = (256, 512) if args.smoke else (512, 1500, 4096, 8192)
    para_samples = 4 if args.smoke else 16
    para_val_len = 4 if args.smoke else 8

    # ==================================================================
    # PART A & PART B: Saved 25M Checkpoints (Read-Only!)
    # ==================================================================
    ckpt_v4_lut = ROOT_DIR / "checkpoints" / "calcite_v4_s2_25m_utf8_lut.pt"
    ckpt_v31_lut = ROOT_DIR / "checkpoints" / "calcite_v31_s2_25m_utf8_lut.pt"
    ckpt_v4_fp = ROOT_DIR / "checkpoints" / "phase_p_fp" / "stage2_fp.pt"
    assert ckpt_v4_lut.is_file() and ckpt_v31_lut.is_file() and ckpt_v4_fp.is_file(), (
        "Missing one of the required 25M checkpoints!"
    )

    part_a_paraphrase: Dict[str, Any] = {}
    part_b_orig_ref_diag: Dict[str, Any] = {}

    # 1. Calcite v4 25M LUT
    print("\n=== [PART A/B-1: Calcite v4 (25M LUT)] ===", flush=True)
    m_v4_lut, cfg_v4_lut, _, _ = load_calcite_v2_lut_checkpoint(ckpt_v4_lut, device=device, backend="auto")
    part_a_paraphrase["calcite_v4_25m_lut"] = eval_paraphrase_suite(
        m_v4_lut, val_mm, device=device, lengths=para_lengths, n_samples=para_samples, val_len=para_val_len
    )
    print("  [Part A v4 LUT summary]", json.dumps(part_a_paraphrase["calcite_v4_25m_lut"]["summary_by_length"]), flush=True)
    part_b_orig_ref_diag["calcite_v4_25m_lut_fp32"] = diagnose_orig_ref_code_1500b(
        m_v4_lut,
        val_mm,
        device=device,
        tag="v4_25m_lut_fp32",
        use_amp=False,
        n_samples=4 if args.smoke else 16,
        haystack_bytes=512 if args.smoke else 1500,
    )
    del m_v4_lut
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # 2. Calcite v3.1 25M LUT
    print("\n=== [PART A-2: Calcite v3.1 (25M LUT)] ===", flush=True)
    m_v31_lut, cfg_v31_lut, _, _ = load_calcite_v2_lut_checkpoint(ckpt_v31_lut, device=device, backend="auto")
    part_a_paraphrase["calcite_v31_25m_lut"] = eval_paraphrase_suite(
        m_v31_lut, val_mm, device=device, lengths=para_lengths, n_samples=para_samples, val_len=para_val_len
    )
    print("  [Part A v3.1 LUT summary]", json.dumps(part_a_paraphrase["calcite_v31_25m_lut"]["summary_by_length"]), flush=True)
    del m_v31_lut
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # 3. Calcite v4 25M FP (`stage2_fp.pt`)
    print("\n=== [PART A/B-3: Calcite v4 (25M FP stage2_fp.pt)] ===", flush=True)
    m_v4_fp, cfg_v4_fp = load_calcite_v4_fp_checkpoint(ckpt_v4_fp, device=device)
    part_a_paraphrase["calcite_v4_25m_fp"] = eval_paraphrase_suite(
        m_v4_fp, val_mm, device=device, lengths=para_lengths, n_samples=para_samples, val_len=para_val_len
    )
    print("  [Part A v4 FP summary]", json.dumps(part_a_paraphrase["calcite_v4_25m_fp"]["summary_by_length"]), flush=True)
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    part_b_orig_ref_diag["calcite_v4_25m_fp_bf16"] = diagnose_orig_ref_code_1500b(
        m_v4_fp,
        val_mm,
        device=device,
        tag="v4_25m_fp_bf16",
        use_amp=use_bf16,
        n_samples=4 if args.smoke else 16,
        haystack_bytes=512 if args.smoke else 1500,
    )
    part_b_orig_ref_diag["calcite_v4_25m_fp_fp32"] = diagnose_orig_ref_code_1500b(
        m_v4_fp,
        val_mm,
        device=device,
        tag="v4_25m_fp_fp32",
        use_amp=False,
        n_samples=4 if args.smoke else 16,
        haystack_bytes=512 if args.smoke else 1500,
    )
    # Cross-check exact `eval_ood_verbatim_ladder` OrigRefCode call (only full run)
    if not args.smoke:
        part_b_orig_ref_diag["v4_fp_ladder_orig_ref"] = eval_ood_verbatim_ladder(
            m_v4_fp, val_mm, device=device, haystacks=(1500,), n_samples=16, val_len=8, seed=9901
        )["OrigRefCode_1500B"]
    del m_v4_fp
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    print("\n--- [PART B ORIGREFCODE 1500B CAUSAL SUMMARY] ---", flush=True)
    for k, v in part_b_orig_ref_diag.items():
        if isinstance(v, dict) and "bic_on" in v:
            on, off = v["bic_on"], v["bic_off"]
            print(
                f"  {k:24s} | BIC=ON: ex={on['exact_match_pct']:5.1f}% b={on['byte_acc_pct']:5.1f}% "
                f"pos={on['per_position_acc_pct']} | BIC=OFF: ex={off['exact_match_pct']:5.1f}% b={off['byte_acc_pct']:5.1f}%",
                flush=True,
            )
            if "bic_internals" in on:
                print("    BIC internals:", json.dumps(on["bic_internals"]), flush=True)

    # ==================================================================
    # PART C: 1-Phase Pure-LM `5M` Battle (`seed=2026`, NO S5/OV/MQAR/OW6)
    # ==================================================================
    tok = ByteBPETokenizer(merges=[])
    seq_len_5m = 128 if args.smoke else 512
    steps_5m = 12 if args.smoke else int(args.steps_5m)
    warm_5m = 2 if args.smoke else 40
    decay_5m = 4 if args.smoke else 250
    bs_5m = 8 if args.smoke else 64
    mbs_5m = 4 if args.smoke else 32
    _, eval_wins, _, _, _ = build_eval_bundles(ROOT_DIR, tok, n_eval=16 if args.smoke else 150, seq_len=seq_len_5m)

    router_path = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    router_state = torch.load(router_path, map_location="cpu", weights_only=True)

    cfg_v4_5m = build_phase_p_5m_config(use_dca=True, dw_bottleneck_ratio=0.5, smoke=args.smoke)
    set_all_seeds(args.seed)
    m_v4_5m = CalciteV2LM(cfg_v4_5m).to(device)
    load_frozen_router_into(m_v4_5m, router_state)
    v4_params = int(sum(p.numel() for p in m_v4_5m.parameters()))

    matched_specs = build_matched_baselines_for_tier("S1_5M", v4_params)
    rope_cfg = BaselineConfig(**matched_specs["RoPETransformerLM"]["config"])
    hyb_cfg = HybridDeltaSWAConfig(**matched_specs["ScaledHybridDeltaSWALM"]["config"])
    if args.smoke:
        rope_cfg.d_model, rope_cfg.n_heads, rope_cfg.n_layers, rope_cfg.d_ff = 128, 2, 4, 256
        hyb_cfg.d_model, hyb_cfg.n_heads, hyb_cfg.n_swa_pre, hyb_cfg.n_delta, hyb_cfg.n_swa_post, hyb_cfg.d_ff = (
            128, 2, 1, 2, 1, 256
        )

    part_c_5m: Dict[str, Any] = {}
    all_digests: Dict[str, List[str]] = {}

    # Arm 1: Calcite v4 (P4_dca) 5M 1-phase
    res_v4, dig_v4 = train_1phase_pure_lm_arm(
        "Calcite_v4_P4_dca_5M_1phase",
        m_v4_5m,
        is_calcite=True,
        cache_kb_l512=compute_v2_state_cache_kb(cfg_v4_5m, 512),
        cache_kb_l2048=compute_v2_state_cache_kb(cfg_v4_5m, 2048),
        cache_kb_l32k=compute_v2_state_cache_kb(cfg_v4_5m, 32768),
        train_mm=train_mm,
        val_mm=val_mm,
        eval_wins=eval_wins,
        device=device,
        total_steps=steps_5m,
        warmup_steps=warm_5m,
        decay_steps=decay_5m,
        batch_size=bs_5m,
        micro_bs=mbs_5m,
        seq_len=seq_len_5m,
        seed=args.seed,
        paraphrase_lengths=para_lengths,
        paraphrase_samples=para_samples,
        use_compile=(not args.no_compile) and (not args.smoke),
        smoke=args.smoke,
    )
    part_c_5m["Calcite_v4_P4_dca_5M_1phase"] = res_v4
    all_digests["Calcite_v4_P4_dca_5M_1phase"] = dig_v4

    # Arm 2: RoPE 5M + Muon
    set_all_seeds(args.seed)
    m_rope = RoPETransformerLM(rope_cfg).to(device)
    res_rope, dig_rope = train_1phase_pure_lm_arm(
        "RoPE_5M_Muon",
        m_rope,
        is_calcite=False,
        cache_kb_l512=compute_rope_cache_kb(rope_cfg, 512),
        cache_kb_l2048=compute_rope_cache_kb(rope_cfg, 2048),
        cache_kb_l32k=compute_rope_cache_kb(rope_cfg, 32768),
        train_mm=train_mm,
        val_mm=val_mm,
        eval_wins=eval_wins,
        device=device,
        total_steps=steps_5m,
        warmup_steps=warm_5m,
        decay_steps=decay_5m,
        batch_size=bs_5m,
        micro_bs=mbs_5m,
        seq_len=seq_len_5m,
        seed=args.seed,
        paraphrase_lengths=para_lengths,
        paraphrase_samples=para_samples,
        use_compile=False,
        smoke=args.smoke,
    )
    part_c_5m["RoPE_5M_Muon"] = res_rope
    all_digests["RoPE_5M_Muon"] = dig_rope

    # Arm 3: HybridDeltaSWA 5M + Muon
    set_all_seeds(args.seed)
    m_hyb = ScaledHybridDeltaSWALM(hyb_cfg).to(device)
    res_hyb, dig_hyb = train_1phase_pure_lm_arm(
        "HybridDeltaSWA_5M_Muon",
        m_hyb,
        is_calcite=False,
        cache_kb_l512=compute_hybrid_delta_cache_kb(hyb_cfg, 512),
        cache_kb_l2048=compute_hybrid_delta_cache_kb(hyb_cfg, 2048),
        cache_kb_l32k=compute_hybrid_delta_cache_kb(hyb_cfg, 32768),
        train_mm=train_mm,
        val_mm=val_mm,
        eval_wins=eval_wins,
        device=device,
        total_steps=steps_5m,
        warmup_steps=warm_5m,
        decay_steps=decay_5m,
        batch_size=bs_5m,
        micro_bs=mbs_5m,
        seq_len=seq_len_5m,
        seed=args.seed,
        paraphrase_lengths=para_lengths,
        paraphrase_samples=para_samples,
        use_compile=False,
        smoke=args.smoke,
    )
    part_c_5m["HybridDeltaSWA_5M_Muon"] = res_hyb
    all_digests["HybridDeltaSWA_5M_Muon"] = dig_hyb

    # Strict bit-identical batch-stream verification across ALL 3 arms
    ref_dig = all_digests["Calcite_v4_P4_dca_5M_1phase"]
    for nm, dg in all_digests.items():
        assert len(dg) == steps_5m, f"{nm} batch count mismatch: {len(dg)} vs {steps_5m}"
        assert dg == ref_dig, f"Bit-identical batch stream violated in `{nm}`!"
    print(f"\n[Batch Stream Audit] 100% bit-identical across all 3 arms ({steps_5m} steps).", flush=True)

    payload = {
        "meta": {
            "phase": "Phase_Q_Stage0_Reality_Check",
            "seed": int(args.seed),
            "smoke": bool(args.smoke),
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "elapsed_s": round(time.perf_counter() - t0_all, 1),
            "prefix_overlap_check": overlap_info,
            "bit_identical_batch_stream_verified": True,
            "steps_5m": steps_5m,
        },
        "part_a_25m_paraphrase_crash_test": part_a_paraphrase,
        "part_b_orig_ref_1500b_diagnosis": part_b_orig_ref_diag,
        "part_c_5m_1phase_pure_lm_battle": part_c_5m,
    }
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\n[STAGE 0 COMPLETE] elapsed={payload['meta']['elapsed_s']}s | Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
