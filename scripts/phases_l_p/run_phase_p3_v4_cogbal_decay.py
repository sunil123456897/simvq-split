"""
Phase P-3: Cognitively-Balanced WSD Decay Branch + Frozen-DCA Copy-Distilled QAT
from `checkpoints/phase_p_fp/calcite_v4_s2_25m_wsd_plateau.pt`
(`scripts/run_phase_p3_v4_cogbal_decay.py`).

Goal:
  Branch directly from the canonical `25M` `Calcite v4` WSD plateau checkpoint
  (`step=1300/1800`, `209.4 MB`) using a short cognitively-balanced cosine decay
  (`600` steps, `42%` pure cognitive replay + `58%` 6-domain OpenWeb/MQAR with
  re-sharpening LR on `Crystal 0.22x` / `Woodbury 0.18x`) followed by `1,000`-step
  Copy-Distilled `4-Tap QAT` (`34%` cog maintenance, strictly frozen `dca_mixers`,
  `bic_q LR = 2.5e-4 * w_scale`, `~12.5%` masked-prefix MQAR copy gradient share).

Recovers `S_5` and `Overwrite/Trap OOD Long` back toward `Calcite v3.1` levels while
preserving `Calcite v4`'s breakthrough `Val`, `OW6`, `L=2048/32768`, and `O(1)` streaming.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calcite_v2 import (  # noqa: E402
    CalciteV2Config,
    CalciteV2LM,
    compute_v2_state_cache_kb,
)
from experiments.scaling_phase_k.eval_suite import (  # noqa: E402
    BatchPrefetcher,
    has_usable_cuda,
    load_utf8_corpus_array,
    sync_if_cuda,
)
from kernels.fast_calcite_scans import (  # noqa: E402
    clear_fast_qat_cache,
    compile_calcite_v2,
    unwrap_compiled_state_dict,
)
from kernels.fast_packed_lut import (  # noqa: E402
    FastPackedLUT2BitLinear,
    get_lut_backend_info,
    pack_fast_model_2bit_lut,
    save_packed_lut_checkpoint,
)
from run_phase_e_fast_utf8_benchmark import build_disjoint_openweb_corpora  # noqa: E402
from scripts.colab_phase_k_scaling_runner import (  # noqa: E402
    StratifiedSystem1Batcher,
    _assert_router_unchanged,
    _attach_4tap_hooks,
    _cosine_lr,
    _make_adamw,
    _run_4tap_qat_step,
    _snapshot_router_params,
)
from scripts.colab_phase_l_v2_runner import (  # noqa: E402
    build_eval_bundles,
    compile_v2_swa_blocks,
    ensure_phase_k_corpus,
    eval_long_context_stress,
    evaluate_full_model,
    inject_l2048_from_extrap,
    load_frozen_router_into,
    set_all_seeds,
)
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phases_l_p.run_phase_l_closure_25m import (  # noqa: E402
    _recommended_lut_cog_bs,
    load_calcite_v2_lut_checkpoint,
)
from scripts.phases_l_p.run_phase_n_mqar_probe_5m import eval_ood_verbatim_ladder  # noqa: E402
from scripts.phases_l_p.run_phase_n_v31_lm_check_5m import (  # noqa: E402
    eval_live_stream_needle,
    eval_overwrite_needle_ood,
)
from scripts.phases_l_p.run_phase_p2_v4_25m_closure import (  # noqa: E402
    _add_custom_adamw_groups,
    _assert_dca_unchanged,
    _set_stage_module_modes,
    _snapshot_dca_params,
    _split_v4_qat_5groups_frozen_dca,
    benchmark_reloaded_lut_streaming,
    build_calcite_v4_25m_config,
    sample_v4_s2_or_qat_batch,
)
from scripts.phases_l_p.run_phase_p_5m_tournament import _check_utf8_zero_mid_cuts  # noqa: E402
from simvq_split.eval_utils import evaluate_suite_batched  # noqa: E402
from simvq_split.memory import (  # noqa: E402
    compute_2bit_lut_footprint,
    quantize_ternary_weights_ls,
)
from simvq_split.tasks import load_gsm8k_corpora  # noqa: E402
from simvq_split.tokenizer import ByteBPETokenizer  # noqa: E402


@torch.no_grad()
def _eval_live_cog_probe(
    model: CalciteV2LM,
    cfg: CalciteV2Config,
    s5_suites: dict,
    ov_suites: dict,
    trap_suites: dict,
    pad_id: int,
    device: str,
    n_limit: int = 64,
) -> Dict[str, float]:
    sd_cpu = unwrap_compiled_state_dict(model)
    m_ev = CalciteV2LM(cfg).to(device)
    m_ev.load_state_dict(sd_cpu, strict=True)
    _set_stage_module_modes(m_ev, dca_active=True, dca_grad=False, bic_active=True, bic_grad=False)
    m_ev.set_crystal_schedule(1, 1)
    m_ev.set_snap_alpha(1.0)
    m_ev.eval()
    k2, _, _, _ = evaluate_suite_batched(
        m_ev, s5_suites["k2"][: min(n_limit, len(s5_suites["k2"]))], pad_id=pad_id, batch_size=16, device=device
    )
    k4, _, _, _ = evaluate_suite_batched(
        m_ev, s5_suites["k4"][: min(n_limit, len(s5_suites["k4"]))], pad_id=pad_id, batch_size=16, device=device
    )
    ov_l, _, _, _ = evaluate_suite_batched(
        m_ev, ov_suites["ood_long"][: min(n_limit, len(ov_suites["ood_long"]))], pad_id=pad_id, batch_size=16, device=device
    )
    tr_l, _, _, _ = evaluate_suite_batched(
        m_ev, trap_suites["ood_long"][: min(n_limit, len(trap_suites["ood_long"]))], pad_id=pad_id, batch_size=16, device=device
    )
    del m_ev
    if device == "cuda":
        torch.cuda.empty_cache()
    return {
        "s5_k2": round(float(k2), 2),
        "s5_k4": round(float(k4), 2),
        "ov_long": round(float(ov_l), 2),
        "trap_long": round(float(tr_l), 2),
    }


def run_v4_cogbal_decay(
    *,
    plateau_ckpt: Path,
    data_dir: Path,
    fp_dir: Path,
    lut_out: Path,
    out_json: Path,
    decay_steps: int = 600,
    decay_warmup: int = 25,
    decay_cog_prob: float = 0.42,
    qat_steps: int = 1000,
    qat_cog_prob: float = 0.34,
    batch_size: int = 64,
    micro_bs_init: int = 32,
    qat_micro_bs: int = 16,
    seq_len: int = 512,
    seed: int = 2026,
    use_compile: bool = True,
    smoke: bool = False,
) -> Dict[str, Any]:
    device = "cuda" if has_usable_cuda() else "cpu"
    if device == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb < 12.0:
            torch.cuda.set_per_process_memory_fraction(0.90, 0)
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()

    fp_dir.mkdir(parents=True, exist_ok=True)
    lut_out.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    tok = ByteBPETokenizer(merges=[])
    tr_docs, te_docs, tr_sents, _ = load_gsm8k_corpora(ROOT_DIR)
    eff_seq_len = 128 if smoke else int(seq_len)
    train_wins, eval_wins, _, _ = build_disjoint_openweb_corpora(
        ROOT_DIR, tok, tr_docs, te_docs, seq_len=eff_seq_len
    )
    n_ev = 6 if smoke else 150
    _, _, s5_suites, ov_suites, trap_suites = build_eval_bundles(
        ROOT_DIR, tok, n_eval=n_ev, seq_len=eff_seq_len
    )

    if smoke:
        cfg = build_calcite_v4_25m_config(smoke=True, slots=128)
        rng_f = np.random.default_rng(seed)
        train_mm = val_mm = rng_f.integers(32 + 3, 126 + 3, size=100_000, dtype=np.uint16)
        decay_steps, decay_warmup, qat_steps = 4, 1, 4
        batch_size, micro_bs_init, qat_micro_bs = 8, 4, 4
        router_path = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
        router_state = torch.load(router_path, map_location="cpu", weights_only=True)
        plateau_sd = None
        plateau_meta: Dict[str, Any] = {"step": 0, "stage": "SMOKE"}
    else:
        assert plateau_ckpt.is_file(), f"Missing WSD plateau checkpoint: {plateau_ckpt}"
        blob_p = torch.load(plateau_ckpt, map_location="cpu", weights_only=False)
        cfg_dict = blob_p["config"]
        cfg = CalciteV2Config(**cfg_dict)
        plateau_sd = blob_p["model_state_dict"]
        plateau_meta = {
            "step": int(blob_p.get("step", 0)),
            "stage": str(blob_p.get("stage", "S2_V4_25M")),
            "source_bytes": int(plateau_ckpt.stat().st_size),
        }
        train_bin, val_bin = ensure_phase_k_corpus(data_dir)
        train_mm = load_utf8_corpus_array(train_bin)
        val_mm = load_utf8_corpus_array(val_bin)
        router_state = None

    batcher = StratifiedSystem1Batcher(
        train_mm=train_mm,
        tr_docs=tr_docs,
        tr_sents=tr_sents,
        tok=tok,
        seq_len=eff_seq_len,
        train_wins=train_wins,
        seed=seed + 313,
    )

    t_all = time.perf_counter()
    set_all_seeds(seed + 313)

    # ==================================================================
    # STAGE 1: Cognitively-Balanced WSD Decay from Canonical Plateau
    # ==================================================================
    model = CalciteV2LM(cfg).to(device)
    if smoke:
        assert router_state is not None
        load_frozen_router_into(model, router_state)
    else:
        assert plateau_sd is not None
        model.load_state_dict(plateau_sd, strict=True)
    _set_stage_module_modes(model, dca_active=True, dca_grad=True, bic_active=True, bic_grad=True)
    model.set_crystal_schedule(1, 1)
    model.set_snap_alpha(1.0)

    n_params = int(sum(p.numel() for p in model.parameters()))
    cache_kb = round(compute_v2_state_cache_kb(cfg, 32768), 2)
    fp_router_snap = _snapshot_router_params(model)

    print(
        f"\n=== [PHASE P-3 COGNITIVE-BALANCED WSD DECAY: Calcite v4 {'SMOKE' if smoke else 'S2_25M'}] ===\n"
        f"  source={plateau_ckpt.name if not smoke else 'smoke'} (step={plateau_meta['step']}) | "
        f"params={n_params:,} | O(1)_cache={cache_kb:.2f} KB | "
        f"decay={decay_steps} (cog={decay_cog_prob:.2f}) | qat={qat_steps} (cog={qat_cog_prob:.2f}) | "
        f"device={device} | compile={use_compile}",
        flush=True,
    )

    # Baseline cognitive check right at the plateau before decay
    plateau_probe = _eval_live_cog_probe(
        model, cfg, s5_suites, ov_suites, trap_suites, tok.PAD_ID, device, n_limit=6 if smoke else 64
    )
    print(f"  [Plateau step={plateau_meta['step']} BEFORE decay] {plateau_probe}", flush=True)

    bic_mod = model.byte_chunker.byte_induct_cache
    assert bic_mod is not None
    s1_hinge_box: List[Optional[torch.Tensor]] = [None]
    s1_hinge_verified = False

    def _bic_s1_hinge_hook(_m: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        if bic_mod.training:
            beta_soft_1 = torch.sigmoid(out.float())[..., 1]
            s1_hinge_box[0] = 0.80 * F.relu(beta_soft_1.mean() - 0.018)

    hk_s1 = bic_mod.write_proj.register_forward_hook(_bic_s1_hinge_hook)
    if use_compile and device == "cuda":
        compile_calcite_v2(model, mode="default", dynamic=False)

    # Fresh cosine decay optimizer with re-sharpening LR on Crystal (0.22x) & Woodbury (0.18x)
    base_lr_d = 7.5e-4
    min_lr_d = 5.0e-5
    opt_d = MuonAdamWHybrid(
        model,
        base_lr=base_lr_d,
        muon_lr_mult=3.5,
        weight_decay=0.02,
        device=device,
        woodbury_lr_mult=0.18,
        protect_crystal=True,
        crystal_lr_mult=0.22,
        ns_schedule="quintic5",
    )
    _add_custom_adamw_groups(opt_d, model, base_lr_d, dca_lr_mult=0.25, bic_lr_mult=1.2)

    rng_mix_d = random.Random(seed + 5151)
    mqar_rng_py = random.Random(seed + 7171)
    mqar_rng_np = np.random.default_rng(seed + 7171)
    # 58% web batches * (10/64 = 15.6% MQAR) = 9.1% MQAR, 48.9% 6-dom OpenWeb, 42.0% Cog replay
    n_copy_d = max(1, int(round(batch_size * 0.156))) if batch_size >= 8 else 1
    cur_mbs = min(batch_size, int(micro_bs_init))
    diag_steps = (200, 400, decay_steps) if (not smoke and decay_steps >= 200) else ()
    decay_trajectory: List[Dict[str, Any]] = [{"step": 0, **plateau_probe}]

    def _sample_decay():
        return sample_v4_s2_or_qat_batch(
            batcher,
            train_mm,
            batch_size,
            eff_seq_len,
            cog_prob=decay_cog_prob,
            n_copy_web=n_copy_d,
            rng_mix=rng_mix_d,
            mqar_rng_py=mqar_rng_py,
            mqar_rng_np=mqar_rng_np,
            mask_mqar_prefix_for_qat=False,
        )

    t_d0 = time.perf_counter()
    try:
        with BatchPrefetcher(
            _sample_decay, device=device, total_steps=decay_steps, prefetch_depth=4, enabled=(decay_steps >= 4)
        ) as pf_d:
            for sd in range(1, decay_steps + 1):
                model.train()
                model.set_crystal_schedule(1, 1)
                model.set_snap_alpha(1.0)
                lr_s = _cosine_lr(sd, decay_steps, decay_warmup, base_lr_d, min_lr_d)
                sc = lr_s / base_lr_d
                for pg in opt_d.param_groups:
                    pg["lr"] = base_lr_d * float(pg.get("lr_mult", 1.0)) * sc

                xb_full, yb_full, mb_full = pf_d.next_batch()
                is_log = (sd in (1, decay_steps)) or (sd % 100 == 0)

                while True:
                    opt_d.zero_grad(set_to_none=True)
                    n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
                    ce_acc_t: Optional[torch.Tensor] = None
                    c_acc_t: Optional[torch.Tensor] = None
                    n_c_m_t: Optional[torch.Tensor] = None
                    try:
                        for st in range(0, batch_size, cur_mbs):
                            xb = xb_full[st : st + cur_mbs]
                            yb = yb_full[st : st + cur_mbs]
                            s1_hinge_box[0] = None
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                                lg = model(xb)
                                lg_f = lg.float()
                                if mb_full is not None:
                                    mb = mb_full[st : st + cur_mbs]
                                    tok_ce = F.cross_entropy(
                                        lg_f.reshape(-1, lg_f.size(-1)),
                                        yb.reshape(-1),
                                        ignore_index=tok.PAD_ID,
                                        reduction="none",
                                    ).view_as(yb)
                                    valid = yb != tok.PAD_ID
                                    v_f = valid.float()
                                    m_copy_f = (mb & valid).float()
                                    m_pref_f = ((~mb) & valid).float()
                                    n_c_tok = m_copy_f.sum()
                                    n_p_tok = m_pref_f.sum()
                                    ce_v_all = (tok_ce * v_f).sum() / v_f.sum().clamp(min=1.0)
                                    ce_p = torch.where(
                                        n_p_tok > 0.0,
                                        (tok_ce * m_pref_f).sum() / n_p_tok.clamp(min=1.0),
                                        ce_v_all,
                                    )
                                    has_c = n_c_tok > 0.0
                                    ce_c = torch.where(
                                        has_c,
                                        (tok_ce * m_copy_f).sum() / n_c_tok.clamp(min=1.0),
                                        torch.zeros_like(ce_p),
                                    )
                                    ce = torch.where(has_c, 0.85 * ce_p + 0.15 * ce_c, ce_p)
                                    if is_log:
                                        with torch.no_grad():
                                            eq_c = (
                                                (lg_f.argmax(dim=-1) == yb).float() * m_copy_f
                                            ).sum() / n_c_tok.clamp(min=1.0)
                                            eq_c = torch.where(has_c, eq_c, torch.zeros_like(eq_c))
                                            has_c_f = has_c.float()
                                            c_acc_t = eq_c if c_acc_t is None else (c_acc_t + eq_c)
                                            n_c_m_t = has_c_f if n_c_m_t is None else (n_c_m_t + has_c_f)
                                else:
                                    ce = F.cross_entropy(
                                        lg_f.reshape(-1, lg_f.size(-1)),
                                        yb.reshape(-1),
                                        ignore_index=tok.PAD_ID,
                                    )
                                aux = model.get_commitment_loss()
                                if s1_hinge_box[0] is not None:
                                    s1_hinge_verified = True
                                    if bic_mod.last_aux_loss is not None:
                                        aux = aux - bic_mod.last_aux_loss
                                    aux = aux + s1_hinge_box[0]
                                loss = (ce + 0.04 * aux) / float(n_acc)
                            loss.backward()
                            if is_log:
                                ce_d = ce.detach()
                                ce_acc_t = ce_d if ce_acc_t is None else (ce_acc_t + ce_d)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if cur_mbs <= 2:
                            raise
                        cur_mbs = max(2, cur_mbs // 2)
                        opt_d.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()

                torch.nn.utils.clip_grad_norm_(opt_d.trainable_params, 1.0)
                opt_d.step()

                if is_log:
                    ce_sum_v = float(ce_acc_t.item()) if ce_acc_t is not None else 0.0
                    n_c_m = int(round(float(n_c_m_t.item()))) if n_c_m_t is not None else 0
                    c_acc_sum = float(c_acc_t.item()) if c_acc_t is not None else 0.0
                    b_info = f" | bwr={bic_mod.last_write_rate:.2f}(s1={bic_mod.last_write_rate_s1:.3f})"
                    c_info = f" | cAcc={100.0*c_acc_sum/n_c_m:5.1f}%" if n_c_m > 0 else ""
                    print(
                        f"  [CogBal-Decay] step {sd:4d}/{decay_steps} | lr={lr_s:.2e} | mbs={cur_mbs} | "
                        f"ce={ce_sum_v/n_acc:.4f}{c_info}{b_info} | {(time.perf_counter()-t_d0)/60:.1f}m",
                        flush=True,
                    )
                if sd in diag_steps:
                    pr = _eval_live_cog_probe(
                        model, cfg, s5_suites, ov_suites, trap_suites, tok.PAD_ID, device, n_limit=64
                    )
                    decay_trajectory.append({"step": sd, **pr})
                    print(f"  [Live Cog step={sd}] {pr}", flush=True)
    finally:
        hk_s1.remove()

    sync_if_cuda(device)
    decay_seconds = round(time.perf_counter() - t_d0, 2)
    _assert_router_unchanged(model, fp_router_snap, "V4_COGBAL_DECAY")
    sd_fp = unwrap_compiled_state_dict(model)
    del model, opt_d
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    fp_out_ckpt = fp_dir / ("smoke_stage2_cogbal_fp.pt" if smoke else "stage2_cogbal_fp.pt")
    torch.save(
        {
            "config": asdict(cfg),
            "state_dict": sd_fp,
            "decay_seconds": decay_seconds,
            "decay_trajectory": decay_trajectory,
            "s1_hinge_018_verified": s1_hinge_verified,
        },
        fp_out_ckpt,
    )
    print(f"  [Saved] CogBal FP checkpoint -> {fp_out_ckpt} ({decay_seconds:.1f}s)", flush=True)

    # ==================================================================
    # STAGE 2: Full FP Closure Eval (including legacy matched 32K grid!)
    # ==================================================================
    model_fp = CalciteV2LM(cfg).to(device)
    model_fp.load_state_dict(sd_fp, strict=True)
    _set_stage_module_modes(model_fp, dca_active=True, dca_grad=False, bic_active=True, bic_grad=False)
    model_fp.set_crystal_schedule(1, 1)
    model_fp.set_snap_alpha(1.0)
    model_fp.eval()

    ndl_hs = (256,) if smoke else (512, 1500, 4096, 8192, 32768)
    print("\n--- [EVAL: CogBal FP Calcite v4 (25M)] ---", flush=True)
    eval_fp = evaluate_full_model(
        model_fp,
        val_mm,
        eval_wins,
        tok,
        s5_suites,
        ov_suites,
        trap_suites,
        device=device,
        quick=smoke,
        eval_bs=8,
    )
    # Use legacy (2048, 8192, 32768) grid directly for apples-to-apples Phase N comparability
    long_fp = eval_long_context_stress(
        model_fp, val_mm, device=device, lengths=(256, 512) if smoke else (2048, 8192, 32768)
    )
    needle_fp = eval_ood_verbatim_ladder(
        model_fp,
        val_mm,
        device=device,
        haystacks=ndl_hs,
        n_samples=4 if smoke else 16,
        val_len=4 if smoke else 8,
        seed=9901,
    )
    ov_needle_fp = eval_overwrite_needle_ood(
        model_fp, val_mm, device=device, haystack_bytes=256 if smoke else 1500, n_samples=4 if smoke else 16
    )
    print(
        f"  [FP DONE] Val={eval_fp['val_bpb']:.4f} | OW6={eval_fp['openweb_6']['mean_openweb_bpb']:.4f} | "
        f"L2048={eval_fp['extrap_4x']['bpb_L2048']:.4f} | L32K(leg)={long_fp.get('L_32768', {}).get('bpb')} | "
        f"S5={eval_fp['cognitive']['s5_sum']:.1f}% (k2={eval_fp['cognitive']['s5']['k2']['exact_pct']:.1f}%) | "
        f"OV_L={eval_fp['cognitive']['overwrite']['ood_long']['exact_pct']:.1f}% | "
        f"Trap_L={eval_fp['cognitive']['trap']['ood_long']['exact_pct']:.1f}% | "
        f"SelF1_L={eval_fp['cognitive']['selective_f1_ood_long']:.1f}% | "
        f"N1500={needle_fp.get('L_1500', {}).get('exact_match_pct')} | "
        f"N8K={needle_fp.get('L_8192', {}).get('exact_match_pct')} | "
        f"N32K={needle_fp.get('L_32768', {}).get('exact_match_pct')} | "
        f"Orig1500={needle_fp['OrigRefCode_1500B']['exact_match_pct']:.1f}% | OvN={ov_needle_fp['new_exact_pct']:.1f}%",
        flush=True,
    )

    # ==================================================================
    # STAGE 3: Copy-Distilled 4-Tap QAT (`cog_prob=0.34`, FROZEN DCA!)
    # ==================================================================
    print(f"\n--- [STAGE 3: Copy-Distilled 4-Tap QAT ({qat_steps} steps, cog={qat_cog_prob:.2f}, DCA=FROZEN)] ---", flush=True)
    for p in model_fp.parameters():
        p.requires_grad_(False)
    model_fp.byte_chunker.use_static_m_cap = True
    model_fp.eval()

    qat_model = CalciteV2LM(cfg).to(device)
    qat_model.load_state_dict(sd_fp, strict=True)
    qat_model.byte_chunker.use_static_m_cap = True
    _set_stage_module_modes(qat_model, dca_active=True, dca_grad=False, bic_active=True, bic_grad=True)
    qat_model.set_crystal_schedule(1, 1)
    qat_model.set_snap_alpha(1.0)
    qat_model.set_qat_mix(0.30)
    qat_model.set_ternary_qat(True)
    dca_snap_qat = _snapshot_dca_params(qat_model)

    qat_compile_mode = "none"
    if use_compile and device == "cuda":
        try:
            if compile_calcite_v2(qat_model, mode="default", dynamic=False):
                qat_compile_mode = "compile_calcite_v2"
        except Exception as exc:
            print(f"  [QAT Compile Notice] fallback -> compile_v2_swa_blocks ({exc})", flush=True)
            compile_v2_swa_blocks(qat_model)
            qat_compile_mode = "compile_v2_swa_blocks"

    gain_q, cryst_q, chunk_q, core_q, bic_q = _split_v4_qat_5groups_frozen_dca(qat_model)
    all_qp = gain_q + cryst_q + chunk_q + core_q + bic_q
    w_scale = (384.0 / float(cfg.d_model)) ** 0.5
    q_lrs = (1.2e-3 * w_scale, 8.0e-5, 1.1e-3 * w_scale, 4.5e-4 * w_scale, 2.5e-4 * w_scale)
    q_mins = (1.0e-4 * w_scale, 1.5e-5, 8.0e-5 * w_scale, 4.5e-5 * w_scale, 3.0e-5 * w_scale)
    opt_q = _make_adamw(
        [
            {"params": gain_q, "lr": q_lrs[0]},
            {"params": cryst_q, "lr": q_lrs[1]},
            {"params": chunk_q, "lr": q_lrs[2]},
            {"params": core_q, "lr": q_lrs[3]},
            {"params": bic_q, "lr": q_lrs[4]},
        ],
        device,
        weight_decay=0.0,
    )
    opt_q.register_step_post_hook(lambda *_a, **_kw: clear_fast_qat_cache())

    warm_q = min(50, max(1, qat_steps // 12))
    ramp_q = min(300, max(1, qat_steps // 3))
    kl_temp = 1.5
    taps_fp: List[torch.Tensor] = []
    taps_q: List[torch.Tensor] = []
    hk_fp = _attach_4tap_hooks(model_fp, taps_fp, detach=True)
    hk_q = _attach_4tap_hooks(qat_model, taps_q, detach=False)

    cur_mbs_q = min(batch_size, int(qat_micro_bs))
    # Keep ~12.5% copy distillation share on web batches (Law 8c)
    n_copy_q = max(1, int(round(batch_size * 0.14))) if batch_size >= 8 else 1
    rng_mix_q = random.Random(seed + 8989)
    mqar_q_py = random.Random(seed + 9191)
    mqar_q_np = np.random.default_rng(seed + 9191)
    t_q0 = time.perf_counter()

    def _sample_qat():
        xb_c, yb_c, _ = sample_v4_s2_or_qat_batch(
            batcher,
            train_mm,
            batch_size,
            eff_seq_len,
            cog_prob=qat_cog_prob,
            n_copy_web=n_copy_q,
            rng_mix=rng_mix_q,
            mqar_rng_py=mqar_q_py,
            mqar_rng_np=mqar_q_np,
            mask_mqar_prefix_for_qat=True,
        )
        return xb_c, yb_c

    try:
        with BatchPrefetcher(
            _sample_qat, device=device, total_steps=qat_steps, prefetch_depth=4, enabled=(qat_steps >= 4)
        ) as pf_q:
            for qs in range(1, qat_steps + 1):
                qat_model.train()
                mix = min(1.0, 0.30 + 0.70 * (qs / float(ramp_q)))
                qat_model.set_qat_mix(mix)
                clear_fast_qat_cache()
                for gi, (blr, mlr) in enumerate(zip(q_lrs, q_mins)):
                    opt_q.param_groups[gi]["lr"] = _cosine_lr(qs, qat_steps, warm_q, blr, mlr)
                xb_full, yb_full = pf_q.next_batch()
                cur_mbs_q, q_ce_sum_t = _run_4tap_qat_step(
                    model_fp,
                    qat_model,
                    taps_fp,
                    taps_q,
                    xb_full,
                    yb_full,
                    cur_mbs_q,
                    opt_q,
                    tok.PAD_ID,
                    kl_temp,
                    use_amp,
                    device,
                    f"V4-CogBal-QAT qs={qs}",
                )
                torch.nn.utils.clip_grad_norm_(all_qp, 1.0)
                opt_q.step()
                clear_fast_qat_cache()
                if qs in (1, max(1, qat_steps // 2), qat_steps) or (qs % 200 == 0):
                    n_acc_q = max(1, (batch_size + cur_mbs_q - 1) // cur_mbs_q)
                    qce = float(q_ce_sum_t.item()) / float(n_acc_q) if q_ce_sum_t is not None else 0.0
                    print(
                        f"  [4Tap-QAT] step {qs:4d}/{qat_steps} | mix={mix:.2f} | mbs={cur_mbs_q} | "
                        f"ce={qce:.4f} | {(time.perf_counter()-t_q0)/60:.1f}m",
                        flush=True,
                    )
    finally:
        for h in hk_fp + hk_q:
            h.remove()
        clear_fast_qat_cache()

    sync_if_cuda(device)
    qat_seconds = round(time.perf_counter() - t_q0, 2)
    router_mut_diff = _assert_router_unchanged(qat_model, fp_router_snap, "V4_COGBAL_QAT")
    dca_mut_diff = _assert_dca_unchanged(qat_model, dca_snap_qat, "V4_COGBAL_QAT_FROZEN_DCA")
    print(
        f"  [QAT DONE] elapsed={qat_seconds:.1f}s | mode={qat_compile_mode} | "
        f"router_diff={router_mut_diff:.1e} | dca_diff={dca_mut_diff:.1e}",
        flush=True,
    )

    qat_model.set_ternary_qat(False)
    qat_model.set_qat_mix(1.0)
    qat_sd_clean = unwrap_compiled_state_dict(qat_model)
    del model_fp, qat_model, opt_q
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # ==================================================================
    # STAGE 4: Pack 2-bit LUT + Disk Roundtrip + Full Eval + Streaming
    # ==================================================================
    clean_qat = CalciteV2LM(cfg).cpu()
    clean_qat.load_state_dict(qat_sd_clean, strict=True)
    clean_qat.byte_chunker.byte_chunk_mode = "utf8"
    clean_qat.byte_chunker.target_chunk_bytes = float(cfg.target_chunk_bytes)
    clean_qat.byte_chunker.use_static_m_cap = True
    clean_qat.byte_chunker.lock_router(True)
    clean_qat.set_dca_active(True)
    clean_qat.set_bic_active(True)
    clean_qat.set_crystal_schedule(1, 1)
    clean_qat.set_snap_alpha(1.0)
    with torch.no_grad():
        for nm, mod in clean_qat.named_modules():
            if isinstance(mod, nn.Linear) and nm != "lm_head":
                if clean_qat.byte_chunker.is_locked_router_module(mod):
                    continue
                wt, _, _ = quantize_ternary_weights_ls(mod.weight.data)
                mod.weight.data.copy_(wt)
    clean_qat.eval()

    lut_cpu = pack_fast_model_2bit_lut(clean_qat, backend="auto").eval()
    lut_foot = compute_2bit_lut_footprint(lut_cpu)
    n_lut_layers = sum(1 for m in lut_cpu.modules() if isinstance(m, FastPackedLUT2BitLinear))
    save_packed_lut_checkpoint(
        lut_out,
        lut_cpu,
        cfg,
        tok,
        metadata={
            "phase": "Phase_P3_Calcite_v4_CogBal_S2_25M",
            "params": n_params,
            "router_max_abs_diff": router_mut_diff,
            "dca_qat_max_abs_diff": dca_mut_diff,
            "decay_steps": decay_steps,
            "decay_cog_prob": decay_cog_prob,
            "qat_cog_prob": qat_cog_prob,
            "s1_hinge_018_verified": s1_hinge_verified,
        },
    )
    ckpt_bytes = int(lut_out.stat().st_size)
    del clean_qat, lut_cpu
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    binfo = get_lut_backend_info()
    lut_bk = "cuda_ext" if (device == "cuda" and binfo.get("cuda_ext_available")) else "auto"
    lut_cog_bs = _recommended_lut_cog_bs(device, binfo)
    lut_gpu_rt, cfg_rt, _, _ = load_calcite_v2_lut_checkpoint(lut_out, device=device, backend=lut_bk)
    assert cfg_rt.use_dca is True and cfg_rt.dw_bottleneck_ratio == 0.5
    dca_fp_preserved = bool(
        lut_gpu_rt.dca_mixers is not None
        and all(
            (not isinstance(m, FastPackedLUT2BitLinear))
            and m.w_dyn.is_floating_point()
            and m.b_stat.is_floating_point()
            for m in lut_gpu_rt.dca_mixers
        )
    )
    assert dca_fp_preserved, "DCA FP preservation failed!"
    utf8_lut_chk = _check_utf8_zero_mid_cuts(lut_gpu_rt, device)
    assert utf8_lut_chk["zero_mid_utf8_cuts"], f"Mid-UTF8 cut violation: {utf8_lut_chk}"

    print(f"\n--- [EVAL: CogBal 2-bit LUT Disk Roundtrip (`strict=True`, cog_bs={lut_cog_bs})] ---", flush=True)
    eval_lut = evaluate_full_model(
        lut_gpu_rt,
        val_mm,
        eval_wins,
        tok,
        s5_suites,
        ov_suites,
        trap_suites,
        device=device,
        quick=smoke,
        eval_bs=8,
        cog_bs=lut_cog_bs,
    )
    if device == "cuda":
        torch.cuda.empty_cache()
    # Both matched legacy (2048, 8192, 32768) AND new (8192, 32768) grids for transparent comparability
    long_lut_legacy = eval_long_context_stress(
        lut_gpu_rt, val_mm, device=device, lengths=(256, 512) if smoke else (2048, 8192, 32768)
    )
    long_lut_new = (
        long_lut_legacy
        if smoke
        else inject_l2048_from_extrap(
            eval_long_context_stress(lut_gpu_rt, val_mm, device=device, lengths=(8192, 32768)),
            eval_lut.get("extrap_4x"),
        )
    )
    if device == "cuda":
        torch.cuda.empty_cache()
    needle_lut = eval_ood_verbatim_ladder(
        lut_gpu_rt,
        val_mm,
        device=device,
        haystacks=ndl_hs,
        n_samples=4 if smoke else 16,
        val_len=4 if smoke else 8,
        seed=9901,
    )
    ov_needle_lut = eval_overwrite_needle_ood(
        lut_gpu_rt, val_mm, device=device, haystack_bytes=256 if smoke else 1500, n_samples=4 if smoke else 16
    )
    stream_needle_lut = eval_live_stream_needle(
        lut_gpu_rt, val_mm, device=device, haystack_bytes=256 if smoke else 1500, n_samples=2 if smoke else 4
    )
    del lut_gpu_rt
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    stream_rt = benchmark_reloaded_lut_streaming(lut_out, val_mm, device=device, smoke=smoke)

    val_gap = round(float(eval_lut["val_bpb"]) - float(eval_fp["val_bpb"]), 4)
    ow6_gap = round(
        float(eval_lut["openweb_6"]["mean_openweb_bpb"]) - float(eval_fp["openweb_6"]["mean_openweb_bpb"]), 4
    )
    l2048_gap = round(
        float(eval_lut["extrap_4x"]["bpb_L2048"]) - float(eval_fp["extrap_4x"]["bpb_L2048"]), 4
    )

    print(
        f"  [2bit-LUT DONE] Val={eval_lut['val_bpb']:.4f} (gap {val_gap:+.4f}) | "
        f"OW6={eval_lut['openweb_6']['mean_openweb_bpb']:.4f} (gap {ow6_gap:+.4f}) | "
        f"L2048={eval_lut['extrap_4x']['bpb_L2048']:.4f} | "
        f"L32K(leg)={long_lut_legacy.get('L_32768', {}).get('bpb')} | "
        f"S5={eval_lut['cognitive']['s5_sum']:.1f}% (k2={eval_lut['cognitive']['s5']['k2']['exact_pct']:.1f}%) | "
        f"OV_L={eval_lut['cognitive']['overwrite']['ood_long']['exact_pct']:.1f}% | "
        f"Trap_L={eval_lut['cognitive']['trap']['ood_long']['exact_pct']:.1f}% | "
        f"SelF1_L={eval_lut['cognitive']['selective_f1_ood_long']:.1f}% | "
        f"N1500={needle_lut.get('L_1500', {}).get('exact_match_pct')} | "
        f"N8K={needle_lut.get('L_8192', {}).get('exact_match_pct')} | "
        f"N32K={needle_lut.get('L_32768', {}).get('exact_match_pct')} | "
        f"Orig1500={needle_lut['OrigRefCode_1500B']['exact_match_pct']:.1f}% | "
        f"OvN={ov_needle_lut['new_exact_pct']:.1f}% | StreamNdl={stream_needle_lut['stream_greedy_exact_pct']:.1f}%",
        flush=True,
    )

    payload: Dict[str, Any] = {
        "meta": {
            "phase": "Phase_P3_Calcite_v4_CogBal_Decay_25M",
            "status": "COMPLETE",
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "params": n_params,
            "cache_kb_o1_l32k": cache_kb,
            "plateau_meta": plateau_meta,
            "decay_steps": decay_steps,
            "decay_cog_prob": decay_cog_prob,
            "qat_steps": qat_steps,
            "qat_cog_prob": qat_cog_prob,
            "decay_seconds": decay_seconds,
            "qat_seconds": qat_seconds,
            "elapsed_s": round(time.perf_counter() - t_all, 1),
            "decay_trajectory": decay_trajectory,
            "s1_hinge_018_verified": s1_hinge_verified,
            "qat_compile_mode": qat_compile_mode,
            "router_max_abs_diff": router_mut_diff,
            "dca_qat_max_abs_diff": dca_mut_diff,
            "dca_fp_preserved": dca_fp_preserved,
            "n_packed_lut_layers": n_lut_layers,
            "lut_checkpoint": str(lut_out.relative_to(ROOT_DIR)) if lut_out.is_relative_to(ROOT_DIR) else str(lut_out),
            "lut_checkpoint_bytes": ckpt_bytes,
            "smoke": smoke,
        },
        "eval_fp": eval_fp,
        "long_fp_legacy": long_fp,
        "needle_fp": needle_fp,
        "overwrite_needle_fp": ov_needle_fp,
        "eval_lut": eval_lut,
        "long_lut_legacy": long_lut_legacy,
        "long_lut_new": long_lut_new,
        "needle_lut": needle_lut,
        "overwrite_needle_lut": ov_needle_lut,
        "lut_gaps": {
            "val_bpb_gap": val_gap,
            "ow6_mean_bpb_gap": ow6_gap,
            "l2048_bpb_gap": l2048_gap,
        },
        "lut_footprint": lut_foot,
        "stream_rt_fused": stream_rt,
        "stream_needle_lut": stream_needle_lut,
    }
    out_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    if smoke:
        fp_out_ckpt.unlink(missing_ok=True)
        lut_out.unlink(missing_ok=True)

    print(f"\n[PHASE P-3 COGBAL DECAY COMPLETE] elapsed={payload['meta']['elapsed_s']}s -> {out_json}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase P-3: Cognitively-Balanced WSD Decay from Calcite v4 25M Plateau")
    ap.add_argument(
        "--plateau",
        type=Path,
        default=ROOT_DIR / "checkpoints" / "phase_p_fp" / "calcite_v4_s2_25m_wsd_plateau.pt",
    )
    ap.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data_cache")
    ap.add_argument("--fp-dir", type=Path, default=ROOT_DIR / "checkpoints" / "phase_p_fp")
    ap.add_argument(
        "--lut-out",
        type=Path,
        default=ROOT_DIR / "checkpoints" / "phase_p_fp" / "calcite_v4_s2_25m_cogbal_utf8_lut.pt",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--decay-steps", type=int, default=600)
    ap.add_argument("--decay-warmup", type=int, default=25)
    ap.add_argument("--decay-cog-prob", type=float, default=0.42)
    ap.add_argument("--qat-steps", type=int, default=1000)
    ap.add_argument("--qat-cog-prob", type=float, default=0.34)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-bs", type=int, default=32)
    ap.add_argument("--qat-micro-bs", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--smoke", "--smoke-local", dest="smoke", action="store_true")
    args = ap.parse_args()

    out_json = (
        args.out_json
        if args.out_json is not None
        else (
            ROOT_DIR
            / "benchmarks"
            / ("smoke_phase_p3_cogbal.json" if args.smoke else "phase_p_v4_25m_cogbal_results.json")
        )
    )
    run_v4_cogbal_decay(
        plateau_ckpt=args.plateau,
        data_dir=args.data_dir,
        fp_dir=args.fp_dir,
        lut_out=args.lut_out,
        out_json=out_json,
        decay_steps=args.decay_steps,
        decay_warmup=args.decay_warmup,
        decay_cog_prob=args.decay_cog_prob,
        qat_steps=args.qat_steps,
        qat_cog_prob=args.qat_cog_prob,
        batch_size=args.batch_size,
        micro_bs_init=args.micro_bs,
        qat_micro_bs=args.qat_micro_bs,
        seq_len=args.seq_len,
        seed=args.seed,
        use_compile=(not args.no_compile) and (not args.smoke),
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
