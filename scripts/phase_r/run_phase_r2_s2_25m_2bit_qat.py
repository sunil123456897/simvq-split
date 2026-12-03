"""
Phase R-2B (`Calcite v7`): `S2_25M` `2-Bit LUT` QAT Closure
(`QuEST` 1-Phase `Muon` vs `Stage-2 KD` on `Calcite_v7_CrispSB_PureDP_25M_R512`).

Evaluates width-collapse of the `2-bit LUT` quantization gap from `S1_5M` (`+0.1549 BPB`
in Probe 5) to `S2_25M` (`24.06M` params, `282.57 KB` 32K RAM, BF16 reference `Val=1.9139`,
`OW6=2.2892`, `L32K=1.5527`, `ICL=24.09%`):
1. `Calcite_v7_25M_QAT_1Phase_Muon`: 1-phase from random init (`800` steps, `B=64, mbs=16, L=512`,
   `WSD warm=40 / decay=200`, `base_lr=1.2e-3 -> 8e-5`, `muon_lr_mult=5.0`, `wd=0.04`),
   bit-identical to Phase Q/R `Track 3A` (`step1=147a592ff038a51a6966ef20`,
   `last=bbf7691c5d18ea15b44e01b0`).
2. `Calcite_v7_25M_QAT_Stage2_KD`: `250`-step Stage-2 `QAT + KL Distillation (T=1.5, alpha=0.5)`
   from verified BF16 checkpoint `benchmarks/phase_r_v7/s2_25m_crisp_sb_pure_dp_25m_lm.pt`
   (`AdamW`, `lr=3e-4 -> 3e-5`, `WSD warm=20 / decay=80`).

Every arm is physically packed into zero-multiply `uint8` T-MAC `PackedLUT2BitLinear`
(`pack_v7_model_2bit_lut`), verified for `< 1e-4` logits parity (`argmax=100%`), exact
footprint, and `strict=True` disk checkpoint round-trip.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import gc
import json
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
    apply_v7_ternary_qat,
    build_calcite_v7_probe4d_config,
    pack_v7_model_2bit_lut,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_q.run_phase_q_stage1_unified_core import (  # noqa: E402
    _batch_digest,
    _check_v5_utf8_zero_mid_cuts,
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
    _compute_v7_32k_cache_info,
    _run_v7_gate2_probe,
)
from scripts.phase_r.run_phase_r_probe5_2bit_qat import _build_adamw_for_v7  # noqa: E402
from simvq_split.quant_lut import compute_2bit_lut_footprint  # noqa: E402


BF16_S2_TEACHER_CKPT: Path = PHASE_R_OUT_DIR / "s2_25m_crisp_sb_pure_dp_25m_lm.pt"
S2_SHOWDOWN_JSON: Path = PHASE_R_OUT_DIR / "s2_25m_calcite_v7_showdown.json"
P5_5M_REF_JSON: Path = PHASE_R_OUT_DIR / "probe5_s1_5m_2bit_qat.json"
BASELINE_S2_JSON: Path = (
    ROOT_DIR / "benchmarks" / "phase_q_v5" / "stage3_25m_v6_denseptr_v3_tournament.json"
)


def _train_25m_1phase_muon_qat(
    arm_key: str,
    *,
    train_mm: np.ndarray,
    device: str,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    batch_size: int,
    micro_bs: int,
    seq_len: int,
    seed: int,
    trust_radius: float,
    smoke: bool,
) -> tuple[CalciteV7LM, CalciteV7Config, dict[str, Any]]:
    print(f"\n==================== [R-2B S2_25M: {arm_key} (1phase_muon)] ====================", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    set_all_seeds(seed)
    cfg = build_calcite_v7_probe4d_config(
        "crisp_sb_pure_dp_r512", "S2_25M", store_max_entries=None, n_h=4, smoke=smoke
    )
    model = CalciteV7LM(cfg).to(device)
    n_q, n_p = apply_v7_ternary_qat(model, trust_radius=trust_radius)
    n_params = int(sum(p.numel() for p in model.parameters()))

    utf8_chk = _check_v5_utf8_zero_mid_cuts(model, device)
    assert utf8_chk["zero_mid_utf8_cuts"]

    rng_probe = np.random.default_rng(seed + 999)
    xb_p, yb_p = sample_memmap_batch(train_mm, min(8, batch_size), seq_len, rng_probe, device)
    yb_p = torch.where(yb_p == 0, torch.full_like(yb_p, -100), yb_p)
    gate2 = _run_v7_gate2_probe(model, xb_p, yb_p, device, use_amp)
    print(
        f"  [Gate-2 {arm_key}] params={n_params:,} | qat_layers={n_q} protected_fp16={n_p} | "
        f"init_ce={gate2['init_ce']} | live_grads={gate2['live_finite_grad_tensors']}/{gate2['trainable_params_tensors']}",
        flush=True,
    )

    base_lr = 1.2e-3
    min_lr = 8.0e-5
    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=5.0,
        weight_decay=0.04,
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="quintic5",
    )
    trainable_params = opt.trainable_params
    sched = WSDLRSchedule(
        base_lr=base_lr,
        min_lr=min_lr,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    batch_digests: list[str] = []
    rng_data = np.random.default_rng(seed + 1000)

    def _sample_next():
        xb_c, yb_c = sample_memmap_batch(train_mm, batch_size, seq_len, rng_data, "cpu")
        yb_c = torch.where(yb_c == 0, torch.full_like(yb_c, -100), yb_c)
        batch_digests.append(_batch_digest(xb_c))
        return xb_c, yb_c

    cur_mbs = min(batch_size, micro_bs)
    t0 = time.perf_counter()
    ce_history: dict[int, float] = {}
    grad_norms: dict[int, float] = {}
    diverged_at_step: int | None = None

    with BatchPrefetcher(
        _sample_next,
        device=device,
        total_steps=total_steps,
        prefetch_depth=4,
        enabled=(total_steps >= 4),
    ) as pf:
        for step in range(1, total_steps + 1):
            model.train()
            sched.apply(opt, step)
            xb_f, yb_f = pf.next_batch()

            opt.zero_grad(set_to_none=True)
            n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
            ce_acc_t: torch.Tensor | None = None
            for st in range(0, batch_size, cur_mbs):
                xb = xb_f[st : st + cur_mbs]
                yb = yb_f[st : st + cur_mbs]
                with torch.amp.autocast(
                    device_type=device, dtype=torch.bfloat16, enabled=use_amp
                ):
                    lg = model(xb)
                    ce = F.cross_entropy(
                        lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100
                    )
                    loss = (ce + V7_SPARSITY_WEIGHT * model.get_sparsity_loss()) / float(n_acc)
                loss.backward()
                ce_d = ce.detach()
                ce_acc_t = ce_d if ce_acc_t is None else (ce_acc_t + ce_d)

            gn_t = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            if not bool(torch.isfinite(gn_t).all().item()):
                diverged_at_step = int(step)
                print(f"  [DIVERGED] {arm_key} hit non-finite grad at step {step}!", flush=True)
                break
            opt.step()

            if step in (1, total_steps) or (step % max(1, total_steps // 4) == 0):
                ce_v = float(ce_acc_t.item()) / float(n_acc) if ce_acc_t is not None else 0.0
                gn_v = float(gn_t.item())
                ce_history[step] = round(ce_v, 4)
                grad_norms[step] = round(gn_v, 3)
                print(
                    f"  [{arm_key:32s}] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | gn={gn_v:6.3f} | elapsed={time.perf_counter()-t0:5.1f}s",
                    flush=True,
                )

    sync_if_cuda(device)
    total_train_s = time.perf_counter() - t0
    peak_mb = (
        round(float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)), 1)
        if device == "cuda"
        else 0.0
    )
    del opt
    model.eval()
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    train_info = {
        "arm": arm_key,
        "opt_mode": "muon",
        "regime": "1phase_from_scratch",
        "trust_radius": float(trust_radius),
        "base_lr": base_lr,
        "min_lr": min_lr,
        "muon_lr_mult": 5.0,
        "weight_decay": 0.04,
        "qat_layers": int(n_q),
        "protected_fp16_layers": int(n_p),
        "params_total": n_params,
        "gate2_init": gate2,
        "steps": int(total_steps),
        "total_train_s": round(total_train_s, 2),
        "peak_alloc_mb": peak_mb,
        "diverged_at_step": diverged_at_step,
        "ce_history": ce_history,
        "grad_norms": grad_norms,
        "step1_digest": batch_digests[0] if batch_digests else "",
        "last_digest": batch_digests[-1] if batch_digests else "",
    }
    return model, cfg, train_info


def _train_25m_stage2_kd_qat(
    arm_key: str,
    teacher_sd: dict[str, torch.Tensor],
    *,
    train_mm: np.ndarray,
    device: str,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    batch_size: int,
    micro_bs: int,
    seq_len: int,
    seed: int,
    trust_radius: float,
    kd_temp: float,
    kd_alpha: float,
    smoke: bool,
) -> tuple[CalciteV7LM, CalciteV7Config, dict[str, Any]]:
    print(f"\n==================== [R-2B S2_25M: {arm_key} (stage2_kd_adamw)] ====================", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    set_all_seeds(seed + 505)
    cfg = build_calcite_v7_probe4d_config(
        "crisp_sb_pure_dp_r512", "S2_25M", store_max_entries=None, n_h=4, smoke=smoke
    )
    teacher = CalciteV7LM(cfg).to(device)
    teacher.load_state_dict(teacher_sd, strict=True)
    if use_amp:
        teacher = teacher.to(dtype=torch.bfloat16)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = CalciteV7LM(cfg).to(device)
    student.load_state_dict(teacher_sd, strict=True)
    n_q, n_p = apply_v7_ternary_qat(student, trust_radius=trust_radius)
    n_params = int(sum(p.numel() for p in student.parameters()))

    lr_peak = 3.0e-4
    lr_min = 3.0e-5
    opt = _build_adamw_for_v7(student, lr_peak, 0.01, device)
    trainable_params = [p for p in student.parameters() if p.requires_grad]
    sched = WSDLRSchedule(
        base_lr=lr_peak,
        min_lr=lr_min,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    rng_data = np.random.default_rng(seed + 5500)

    def _sample_next():
        xb_c, yb_c = sample_memmap_batch(train_mm, batch_size, seq_len, rng_data, "cpu")
        yb_c = torch.where(yb_c == 0, torch.full_like(yb_c, -100), yb_c)
        return xb_c, yb_c

    cur_mbs = min(batch_size, micro_bs)
    t0 = time.perf_counter()
    ce_history: dict[int, float] = {}
    kd_history: dict[int, float] = {}
    grad_norms: dict[int, float] = {}

    with BatchPrefetcher(
        _sample_next,
        device=device,
        total_steps=total_steps,
        prefetch_depth=4,
        enabled=(total_steps >= 4),
    ) as pf:
        for step in range(1, total_steps + 1):
            student.train()
            sched.apply(opt, step)
            xb_f, yb_f = pf.next_batch()

            opt.zero_grad(set_to_none=True)
            n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
            ce_acc = 0.0
            kd_acc = 0.0
            for st in range(0, batch_size, cur_mbs):
                xb = xb_f[st : st + cur_mbs]
                yb = yb_f[st : st + cur_mbs]
                with torch.no_grad():
                    with torch.amp.autocast(
                        device_type=device, dtype=torch.bfloat16, enabled=use_amp
                    ):
                        lg_t = teacher(xb).float()
                with torch.amp.autocast(
                    device_type=device, dtype=torch.bfloat16, enabled=use_amp
                ):
                    lg_s = student(xb).float()
                    ce = F.cross_entropy(
                        lg_s.reshape(-1, lg_s.size(-1)), yb.reshape(-1), ignore_index=-100
                    )
                    valid_m = (yb != -100).reshape(-1)
                    ls_flat = lg_s.reshape(-1, lg_s.size(-1))[valid_m]
                    lt_flat = lg_t.reshape(-1, lg_t.size(-1))[valid_m]
                    log_ps = F.log_softmax(ls_flat / kd_temp, dim=-1)
                    pt = F.softmax(lt_flat / kd_temp, dim=-1)
                    kd = F.kl_div(log_ps, pt, reduction="batchmean") * (kd_temp * kd_temp)
                    loss = (
                        (1.0 - kd_alpha) * ce
                        + kd_alpha * kd
                        + V7_SPARSITY_WEIGHT * student.get_sparsity_loss()
                    ) / float(n_acc)
                loss.backward()
                ce_acc += float(ce.detach().item())
                kd_acc += float(kd.detach().item())

            gn_t = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            assert torch.isfinite(gn_t).all(), f"[{arm_key}] Non-finite grad at step {step}"
            opt.step()

            if step in (1, total_steps) or (step % max(1, total_steps // 4) == 0):
                ce_v = ce_acc / float(n_acc)
                kd_v = kd_acc / float(n_acc)
                gn_v = float(gn_t.item())
                ce_history[step] = round(ce_v, 4)
                kd_history[step] = round(kd_v, 4)
                grad_norms[step] = round(gn_v, 3)
                print(
                    f"  [{arm_key:32s}] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | kd={kd_v:.4f} | gn={gn_v:6.3f} | elapsed={time.perf_counter()-t0:5.1f}s",
                    flush=True,
                )

    sync_if_cuda(device)
    total_train_s = time.perf_counter() - t0
    peak_mb = (
        round(float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)), 1)
        if device == "cuda"
        else 0.0
    )
    del opt, teacher
    student.eval()
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    train_info = {
        "arm": arm_key,
        "opt_mode": "adamw_kd",
        "regime": "stage2_qat_kd_from_bf16",
        "trust_radius": float(trust_radius),
        "lr_peak": lr_peak,
        "lr_min": lr_min,
        "kd_temp": float(kd_temp),
        "kd_alpha": float(kd_alpha),
        "qat_layers": int(n_q),
        "protected_fp16_layers": int(n_p),
        "params_total": n_params,
        "steps": int(total_steps),
        "total_train_s": round(total_train_s, 2),
        "peak_alloc_mb": peak_mb,
        "diverged_at_step": None,
        "ce_history": ce_history,
        "kd_history": kd_history,
        "grad_norms": grad_norms,
    }
    return student, cfg, train_info


@torch.no_grad()
def _pack_audit_and_eval_25m(
    arm_key: str,
    model: CalciteV7LM,
    cfg: CalciteV7Config,
    train_meta: dict[str, Any],
    *,
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    device: str,
    seq_len: int,
    smoke: bool,
    rope_32k_kb: float,
    ckpt_dst: Path,
) -> dict[str, Any]:
    if train_meta.get("diverged_at_step") is not None:
        return {"arm": arm_key, "train": train_meta, "diverged": True}

    # Switch to Ring512 deployment cap for full eval & packing
    cfg_eval = copy.deepcopy(cfg)
    cfg_eval.store_max_entries = 16 if smoke else 512
    assert model.semantic_store is not None
    model.semantic_store.max_entries = cfg_eval.store_max_entries
    model.eval()

    # 1. Physical uint8 PackedLUT2BitLinear parity + disk round-trip audit
    cpu_qat = CalciteV7LM(cfg_eval).cpu().float().eval()
    cpu_qat.set_fast_kernels(False)
    apply_v7_ternary_qat(cpu_qat, trust_radius=float(train_meta["trust_radius"]))
    cpu_qat.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()}, strict=True)
    cpu_qat.eval()
    packed_cpu = pack_v7_model_2bit_lut(cpu_qat)
    footprint = compute_2bit_lut_footprint(packed_cpu)

    sample = "Calcite v7 R-2B 25M 2-bit LUT parity: Привет мир! 東京 2026 [Sector Orion: 76NT9F6M]. " * 3
    xb_c = torch.tensor([[b + 3 for b in sample.encode("utf-8")[:128]]], dtype=torch.long)
    lg_q = cpu_qat(xb_c).float()
    lg_p = packed_cpu(xb_c).float()
    lut_max_err = float((lg_q - lg_p).abs().max().item())
    lut_arg = float((lg_q.argmax(-1) == lg_p.argmax(-1)).float().mean().item() * 100.0)
    assert lut_max_err < 1e-4, f"[{arm_key}] PackedLUT vs QAT mismatch: {lut_max_err:.3e}"
    assert lut_arg == 100.0, f"[{arm_key}] PackedLUT argmax={lut_arg:.2f}%"

    # Save physical packed checkpoint & verify strict=True reload
    ckpt_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = ckpt_dst.with_suffix(".pt.tmp")
    torch.save(
        {
            "cfg": asdict(cfg_eval),
            "packed_2bit_lut": True,
            "state_dict": {k: v.detach().cpu() for k, v in packed_cpu.state_dict().items()},
            "meta": {"arm": arm_key, "footprint": footprint},
        },
        tmp_p,
    )
    tmp_p.replace(ckpt_dst)
    ckpt_bytes = int(ckpt_dst.stat().st_size)

    # Strict disk round-trip reload check
    reloaded_blob = torch.load(ckpt_dst, map_location="cpu", weights_only=False)
    re_base = CalciteV7LM(cfg_eval).cpu().float().eval()
    re_base.set_fast_kernels(False)
    apply_v7_ternary_qat(re_base, trust_radius=float(train_meta["trust_radius"]))
    re_packed = pack_v7_model_2bit_lut(re_base)
    re_packed.load_state_dict(reloaded_blob["state_dict"], strict=True)
    re_packed.eval()
    lg_re = re_packed(xb_c).float()
    roundtrip_err = float((lg_p - lg_re).abs().max().item())
    assert roundtrip_err == 0.0, f"[{arm_key}] Disk round-trip diff={roundtrip_err:.3e}"
    del cpu_qat, re_base, re_packed, reloaded_blob
    gc.collect()

    # 2. Full evaluation on physical packed 2-bit LUT model (on device)
    packed_dev = packed_cpu.to(device).eval()
    if device == "cuda":
        torch.cuda.empty_cache()

    n_val_b = 4 if smoke else 32
    val_bs = 4 if smoke else int(TIER_SPECS["S2_25M"].val_eval_bs)
    val_bpb = float(
        eval_val_memmap_bpb(
            packed_dev, val_mm, seq_len, n_batches=n_val_b, batch_size=val_bs, device=device
        )
    )
    val_bpb_32x16 = (
        val_bpb
        if smoke
        else float(
            eval_val_memmap_bpb(
                packed_dev, val_mm, seq_len, n_batches=32, batch_size=16, device=device
            )
        )
    )
    extrap = eval_length_extrapolation_bpb(
        packed_dev,
        val_mm,
        device=device,
        l_in=seq_len,
        l_ood=512 if smoke else 2048,
        n_batches=2 if smoke else 12,
        batch_size_ood=2 if smoke else 4,
        reuse_l_in_bpb=val_bpb,
    )
    ow6 = eval_openweb_6domains_any_byte_lm(
        packed_dev, eval_wins, device=device, batch_size=4 if smoke else 8
    )
    assert float(ow6["max_mid_utf8_split_pct"]) == 0.0
    long_ctx = _eval_long_context_safe(
        packed_dev, val_mm, device=device, lengths=(256, 512) if smoke else (2048, 8192, 32768)
    )
    icl_res = eval_zero_shot_icl(packed_dev, device=device, n_samples=4 if smoke else 24, k_shots=4)
    cache_info = _compute_v7_32k_cache_info(
        packed_dev, cfg_eval, "v7_ring", val_mm, device, smoke, rope_32k_kb
    )

    # Also verify QAT Val BPB matches packed Val BPB on the EXACT SAME (n_val_b x val_bs) split
    qat_val_paired = float(
        eval_val_memmap_bpb(
            model, val_mm, seq_len, n_batches=n_val_b, batch_size=val_bs, device=device
        )
    )

    del packed_cpu, packed_dev
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    l8k_v = long_ctx.get("L_8192") or {}
    l32k_v = long_ctx.get("L_32768") or {}
    total_mb = round(float(footprint["total_lut_kb"]) / 1024.0, 2)
    print(
        f"  [R-2B EVAL {arm_key:30s}] LUT_Val(32x8)={val_bpb:.4f} (QAT={qat_val_paired:.4f}, 32x16={val_bpb_32x16:.4f}) "
        f"OW6={ow6['mean_openweb_bpb']:.4f} L8K={l8k_v.get('bpb')} L32K={l32k_v.get('bpb')} | "
        f"ICL={icl_res['mean_target_bpb']}({icl_res['mean_byte_acc_pct']}%) | "
        f"Total={total_mb:.2f} MB (ckpt={ckpt_bytes/(1024*1024):.2f} MB, {footprint['matrix_compression_vs_fp32']}x) | "
        f"lut_err={lut_max_err:.2e} rt_err={roundtrip_err:.1e}",
        flush=True,
    )
    return {
        "arm": arm_key,
        "diverged": False,
        "train": train_meta,
        "cache_32k": cache_info,
        "packed_lut_audit": {
            "packed_vs_qat_max_abs_diff": round(lut_max_err, 8),
            "packed_vs_qat_argmax_pct": round(lut_arg, 4),
            "disk_roundtrip_max_abs_diff": round(roundtrip_err, 8),
            "ckpt_file": str(ckpt_dst.relative_to(ROOT_DIR)),
            "ckpt_bytes": ckpt_bytes,
            "qat_val_bpb_paired": round(qat_val_paired, 4),
            "footprint": footprint,
        },
        "eval": {
            "val_bpb": round(val_bpb, 4),
            "val_bpb_32x16": round(val_bpb_32x16, 4),
            "val_eval_split": f"{n_val_b}x{val_bs}",
            "extrap": extrap,
            "openweb_6": ow6,
            "long_context": long_ctx,
            "zero_shot_icl": icl_res,
        },
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Phase R-2B: S2_25M Calcite v7 2-bit LUT QAT Closure (1-Phase Muon vs Stage-2 KD)"
    )
    ap.add_argument("--steps-lm", type=int, default=800)
    ap.add_argument("--steps-kd", type=int, default=250)
    ap.add_argument("--trust-radius", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--eval-only-refresh",
        action="store_true",
        help="Re-evaluate saved 2-bit LUT & BF16 checkpoints on exact paired 32x8 and 32x16 splits",
    )
    ap.add_argument("--smoke", "--smoke-local", dest="smoke", action="store_true")
    args = ap.parse_args(argv)

    PHASE_R_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PHASE_R_OUT_DIR / (
        "smoke_phase_r2_s2_25m_2bit_qat.json" if args.smoke else "phase_r2_s2_25m_2bit_qat.json"
    )
    device = "cuda" if has_usable_cuda() else "cpu"
    spec = TIER_SPECS["S2_25M"]
    t0_all = time.perf_counter()

    # Load verified BF16 25M reference & 5M Probe 5 gap reference
    bf16_25m_ref: dict[str, Any] = {}
    if S2_SHOWDOWN_JSON.is_file():
        s2_d = json.loads(S2_SHOWDOWN_JSON.read_text(encoding="utf-8"))
        b_arm = (s2_d.get("track_3a_pure_lm") or {}).get("arms", {}).get(
            "Calcite_v7_CrispSB_PureDP_25M_R512"
        )
        if b_arm is not None:
            bf16_25m_ref = {
                "val_bpb": float(b_arm["eval"]["val_bpb"]),
                "mean_openweb_bpb": float(b_arm["eval"]["openweb_6"]["mean_openweb_bpb"]),
                "l32k_bpb": float(b_arm["eval"]["long_context"]["L_32768"]["bpb"]),
                "icl_byte_acc_pct": float(b_arm["eval"]["zero_shot_icl"]["mean_byte_acc_pct"]),
            }

    p5_5m_gap_ref: dict[str, Any] = {}
    if P5_5M_REF_JSON.is_file():
        p5_d = json.loads(P5_5M_REF_JSON.read_text(encoding="utf-8"))
        bf5 = p5_d.get("meta", {}).get("bf16_baseline_val_bpb")
        m5 = (p5_d.get("arms") or {}).get("Calcite_v7_P5_QAT_1Phase_Muon", {}).get("eval", {}).get("val_bpb")
        kd5 = (p5_d.get("arms") or {}).get("Calcite_v7_P5_QAT_Stage2_KD_AdamW", {}).get("eval", {}).get("val_bpb")
        if bf5 is not None and m5 is not None:
            p5_5m_gap_ref["s1_5m_bf16_val"] = float(bf5)
            p5_5m_gap_ref["s1_5m_1phase_muon_val"] = float(m5)
            p5_5m_gap_ref["s1_5m_1phase_muon_gap"] = round(float(m5) - float(bf5), 4)
        if bf5 is not None and kd5 is not None:
            p5_5m_gap_ref["s1_5m_stage2_kd_val"] = float(kd5)
            p5_5m_gap_ref["s1_5m_stage2_kd_gap"] = round(float(kd5) - float(bf5), 4)

    tok = ByteBPETokenizer(merges=[])
    train_bin, val_bin = ensure_phase_k_corpus(ROOT_DIR / "data_cache")
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)

    seq_len = 128 if args.smoke else 512
    steps_lm = 8 if args.smoke else int(args.steps_lm)
    steps_kd = 6 if args.smoke else int(args.steps_kd)
    warmup_lm = 2 if args.smoke else 40
    decay_lm = 3 if args.smoke else 200
    warmup_kd = 2 if args.smoke else 20
    decay_kd = 2 if args.smoke else 80
    batch_size = 8 if args.smoke else 64
    micro_bs = 4 if args.smoke else 16

    _, eval_wins, _, _, _ = build_eval_bundles(
        ROOT_DIR, tok, n_eval=16 if args.smoke else 150, seq_len=seq_len
    )
    rope_32k_kb = _get_rope_32k_kb(spec, args.smoke)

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
    if (not args.smoke) and steps_lm == 800 and int(args.seed) == 2026 and BASELINE_S2_JSON.is_file():
        b25 = json.loads(BASELINE_S2_JSON.read_text(encoding="utf-8"))
        b25_arm = b25["track_3a_pure_lm"]["arms"]["Calcite_v5_Ring1024_25M_1phase"]
        assert exp_d1 == b25_arm["train"]["step1_digest"]
        assert exp_d_last == b25_arm["train"]["last_digest"]

    arms_out: dict[str, Any] = {}
    if args.resume and out_path.is_file():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        arms_out = prev.get("arms", {})
        print(f"[resume] Loaded {len(arms_out)} completed arms from {out_path}", flush=True)

    meta: dict[str, Any] = {
        "phase": "Phase_R2B_S2_25M_Calcite_v7_2Bit_LUT_QAT_Closure",
        "tier": "S2_25M",
        "base_architecture": "Calcite_v7_CrispSB_PureDP_25M_R512",
        "bf16_25m_reference": bf16_25m_ref,
        "s1_5m_probe5_reference": p5_5m_gap_ref,
        "trust_radius": float(args.trust_radius),
        "steps_lm": steps_lm,
        "steps_kd": steps_kd,
        "seed": int(args.seed),
        "smoke": bool(args.smoke),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "expected_step1_digest": exp_d1,
        "expected_last_digest": exp_d_last,
    }

    def _compute_width_collapse(arms_d: dict[str, Any]) -> dict[str, Any]:
        out_wc: dict[str, Any] = {}
        bf_v = bf16_25m_ref.get("val_bpb")
        bf_v16 = bf16_25m_ref.get("val_bpb_32x16")
        if bf_v is None:
            return out_wc
        for key, ref_gap_key in (
            ("Calcite_v7_25M_QAT_1Phase_Muon", "s1_5m_1phase_muon_gap"),
            ("Calcite_v7_25M_QAT_Stage2_KD", "s1_5m_stage2_kd_gap"),
        ):
            if key in arms_d and not arms_d[key].get("diverged", True):
                v25 = float(arms_d[key]["eval"]["val_bpb"])
                g25 = round(v25 - float(bf_v), 4)
                entry: dict[str, Any] = {
                    "s2_25m_lut_val_bpb_32x8": v25,
                    "s2_25m_bf16_val_bpb_32x8": float(bf_v),
                    "s2_25m_gap_bpb_32x8": g25,
                }
                v25_16 = arms_d[key]["eval"].get("val_bpb_32x16")
                if v25_16 is not None and bf_v16 is not None:
                    g25_16 = round(float(v25_16) - float(bf_v16), 4)
                    entry["s2_25m_lut_val_bpb_32x16"] = float(v25_16)
                    entry["s2_25m_bf16_val_bpb_32x16"] = float(bf_v16)
                    entry["s2_25m_gap_bpb_32x16"] = g25_16
                if ref_gap_key in p5_5m_gap_ref:
                    g5 = float(p5_5m_gap_ref[ref_gap_key])
                    entry["s1_5m_gap_bpb"] = g5
                    entry["gap_shrink_ratio_5m_to_25m"] = round(g5 / max(1e-6, g25), 2) if g25 > 0 else None
                    entry["gap_delta_bpb"] = round(g25 - g5, 4)
                out_wc[key] = entry
        return out_wc

    if args.eval_only_refresh:
        assert out_path.is_file(), f"Cannot refresh missing JSON: {out_path}"
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        arms_out = prev["arms"]
        # Paired BF16 teacher eval on exact 32x8 and 32x16 splits
        assert BF16_S2_TEACHER_CKPT.is_file()
        blob_bf = torch.load(BF16_S2_TEACHER_CKPT, map_location="cpu", weights_only=False)
        m_bf = CalciteV7LM(CalciteV7Config(**blob_bf["cfg"])).to(device).eval()
        m_bf.load_state_dict(blob_bf["state_dict"], strict=True)
        bf_32x8 = float(eval_val_memmap_bpb(m_bf, val_mm, 512, n_batches=32, batch_size=8, device=device))
        bf_32x16 = float(eval_val_memmap_bpb(m_bf, val_mm, 512, n_batches=32, batch_size=16, device=device))
        bf16_25m_ref["val_bpb"] = round(bf_32x8, 4)
        bf16_25m_ref["val_bpb_32x16"] = round(bf_32x16, 4)
        del m_bf
        if device == "cuda":
            torch.cuda.empty_cache()

        for arm_k in ("Calcite_v7_25M_QAT_1Phase_Muon", "Calcite_v7_25M_QAT_Stage2_KD"):
            ck_p = ROOT_DIR / arms_out[arm_k]["packed_lut_audit"]["ckpt_file"]
            assert ck_p.is_file(), f"Missing packed ckpt: {ck_p}"
            blob_p = torch.load(ck_p, map_location="cpu", weights_only=False)
            cfg_p = CalciteV7Config(**blob_p["cfg"])
            m0 = CalciteV7LM(cfg_p).cpu().float().eval()
            m0.set_fast_kernels(False)
            apply_v7_ternary_qat(m0, trust_radius=float(arms_out[arm_k]["train"]["trust_radius"]))
            mp = pack_v7_model_2bit_lut(m0)
            mp.load_state_dict(blob_p["state_dict"], strict=True)
            mp = mp.to(device).eval()
            v8 = float(eval_val_memmap_bpb(mp, val_mm, 512, n_batches=32, batch_size=8, device=device))
            v16 = float(eval_val_memmap_bpb(mp, val_mm, 512, n_batches=32, batch_size=16, device=device))
            ex = eval_length_extrapolation_bpb(
                mp, val_mm, device=device, l_in=512, l_ood=2048, n_batches=12, batch_size_ood=4, reuse_l_in_bpb=v8
            )
            arms_out[arm_k]["eval"]["val_bpb"] = round(v8, 4)
            arms_out[arm_k]["eval"]["val_bpb_32x16"] = round(v16, 4)
            arms_out[arm_k]["eval"]["val_eval_split"] = "32x8"
            arms_out[arm_k]["eval"]["extrap"] = ex
            del m0, mp
            if device == "cuda":
                torch.cuda.empty_cache()

        prev["meta"]["bf16_25m_reference"] = bf16_25m_ref
        prev["meta"]["val_eval_split_paired"] = "32x8 (256 seqs, exact Showdown parity) + 32x16 (512 seqs)"
        wc = _compute_width_collapse(arms_out)
        prev["width_collapse"] = wc
        save_json_atomic(out_path, prev)
        print(f"=== [R-2B EVAL-ONLY REFRESH DONE] {out_path} ===", flush=True)
        print(json.dumps(wc, indent=2), flush=True)
        return

    # Arm 1: 1-Phase Muon QAT from random init
    arm1 = "Calcite_v7_25M_QAT_1Phase_Muon"
    if arm1 not in arms_out:
        m1, cfg1, tr1 = _train_25m_1phase_muon_qat(
            arm1,
            train_mm=train_mm,
            device=device,
            total_steps=steps_lm,
            warmup_steps=warmup_lm,
            decay_steps=decay_lm,
            batch_size=batch_size,
            micro_bs=micro_bs,
            seq_len=seq_len,
            seed=int(args.seed),
            trust_radius=float(args.trust_radius),
            smoke=bool(args.smoke),
        )
        assert tr1["step1_digest"] == exp_d1 and tr1["last_digest"] == exp_d_last, (
            f"[{arm1}] Digest mismatch vs Track 3A!"
        )
        ckpt1 = PHASE_R_OUT_DIR / (
            "smoke_r2b_25m_1phase_muon_lut.pt"
            if args.smoke
            else "phase_r2b_s2_25m_1phase_muon_2bit_lut.pt"
        )
        arms_out[arm1] = _pack_audit_and_eval_25m(
            arm1,
            m1,
            cfg1,
            tr1,
            val_mm=val_mm,
            eval_wins=eval_wins,
            device=device,
            seq_len=seq_len,
            smoke=bool(args.smoke),
            rope_32k_kb=rope_32k_kb,
            ckpt_dst=ckpt1,
        )
        del m1
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        meta["total_wall_s"] = round(time.perf_counter() - t0_all, 2)
        save_json_atomic(
            out_path,
            {"meta": meta, "arms": arms_out, "width_collapse": _compute_width_collapse(arms_out)},
        )

    # Arm 2: Stage-2 KD QAT from BF16 checkpoint
    arm2 = "Calcite_v7_25M_QAT_Stage2_KD"
    if arm2 not in arms_out:
        if args.smoke:
            cfg_t = build_calcite_v7_probe4d_config(
                "crisp_sb_pure_dp_r512", "S2_25M", store_max_entries=None, n_h=4, smoke=True
            )
            set_all_seeds(int(args.seed))
            teacher_sd = {k: v.detach().cpu() for k, v in CalciteV7LM(cfg_t).state_dict().items()}
        else:
            assert BF16_S2_TEACHER_CKPT.is_file(), f"Missing BF16 teacher: {BF16_S2_TEACHER_CKPT}"
            blob_t = torch.load(BF16_S2_TEACHER_CKPT, map_location="cpu", weights_only=False)
            teacher_sd = blob_t["state_dict"] if "state_dict" in blob_t else blob_t

        m2, cfg2, tr2 = _train_25m_stage2_kd_qat(
            arm2,
            teacher_sd,
            train_mm=train_mm,
            device=device,
            total_steps=steps_kd,
            warmup_steps=warmup_kd,
            decay_steps=decay_kd,
            batch_size=batch_size,
            micro_bs=micro_bs,
            seq_len=seq_len,
            seed=int(args.seed),
            trust_radius=float(args.trust_radius),
            kd_temp=1.5,
            kd_alpha=0.5,
            smoke=bool(args.smoke),
        )
        ckpt2 = PHASE_R_OUT_DIR / (
            "smoke_r2b_25m_stage2_kd_lut.pt"
            if args.smoke
            else "phase_r2b_s2_25m_stage2_kd_2bit_lut.pt"
        )
        arms_out[arm2] = _pack_audit_and_eval_25m(
            arm2,
            m2,
            cfg2,
            tr2,
            val_mm=val_mm,
            eval_wins=eval_wins,
            device=device,
            seq_len=seq_len,
            smoke=bool(args.smoke),
            rope_32k_kb=rope_32k_kb,
            ckpt_dst=ckpt2,
        )
        del m2, teacher_sd
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    wc = _compute_width_collapse(arms_out)
    meta["total_wall_s"] = round(time.perf_counter() - t0_all, 2)
    payload = {"meta": meta, "arms": arms_out, "width_collapse": wc}
    save_json_atomic(out_path, payload)
    print(f"\n=== [PHASE R-2B DONE] Saved {out_path} ({meta['total_wall_s']}s) ===", flush=True)
    print(json.dumps(wc, indent=2), flush=True)


if __name__ == "__main__":
    main()
