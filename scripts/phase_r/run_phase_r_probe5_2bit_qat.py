"""
Phase R (`Calcite v7`) — Probe 5: `1.58 / 2-Bit LUT` QAT Smoke Test
(`QuEST` Non-Learnable 32-ch LS-Ternary STE + FP16 Protected Gates:
`Muon` 1-Phase vs `AdamW` 1-Phase vs `Stage-2 QAT+KD` on `S1_5M`).

Evaluated on our cleanest `Via Negativa` `S1_5M` model (`Calcite_v7_P4D_CrispSB_PureDP_R512`:
`5.81M` params, `183.81 KB` 32K RAM, ZERO attention, ZERO RoPE, ZERO frozen/learned router,
BF16 baseline `Val=1.8962`, `L32K=1.6196`):
1. `Calcite_v7_P5_QAT_1Phase_Muon`: 1-phase from random init (800 steps, `MuonAdamWHybrid`).
2. `Calcite_v7_P5_QAT_1Phase_AdamW`: 1-phase from random init (800 steps, pure `AdamW`).
3. `Calcite_v7_P5_QAT_Stage2_KD_AdamW`: 200-step Stage-2 `QAT + KL Distillation (T=1.5)` from
   the verified BF16 checkpoint (`probe4d_s1_5m_crisp_sb_pure_dp_r512_lm.pt`).

Every arm is physically packed into zero-multiply `uint8` T-MAC `PackedLUT2BitLinear`
(`pack_v7_model_2bit_lut`) with verified `< 1e-4` logits parity and exact serialized footprint.
"""

from __future__ import annotations

import argparse
import copy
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
    _unwrap_v5_state_dict,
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
    _compute_v7_32k_cache_info,
    _run_v7_gate2_probe,
    save_v7_checkpoint,
)
from simvq_split.quant_lut import compute_2bit_lut_footprint  # noqa: E402


BF16_TEACHER_CKPT: Path = PHASE_R_OUT_DIR / "probe4d_s1_5m_crisp_sb_pure_dp_r512_lm.pt"
PROBE4D_REF_JSON: Path = PHASE_R_OUT_DIR / "probe4d_s1_5m_crisp_spacebyte.json"


def _build_adamw_for_v7(
    model: CalciteV7LM, lr: float, weight_decay: float, device: str
) -> torch.optim.AdamW:
    decay_p: list[torch.nn.Parameter] = []
    no_decay_p: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "bias" in name or "emb" in name or "lm_head" in name:
            no_decay_p.append(p)
        else:
            decay_p.append(p)
    groups = [
        {"params": decay_p, "lr": lr, "weight_decay": weight_decay, "lr_mult": 1.0},
        {"params": no_decay_p, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0},
    ]
    return torch.optim.AdamW(
        groups, betas=(0.9, 0.95), eps=1e-8, fused=(device == "cuda" and torch.cuda.is_available())
    )


def _train_1phase_qat(
    arm_key: str,
    opt_mode: str,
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
) -> tuple[CalciteV7LM, CalciteV7Config, dict[str, Any], list[str]]:
    spec = TIER_SPECS["S1_5M"]
    print(f"\n==================== [PROBE 5 S1_5M: {arm_key} ({opt_mode})] ====================", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    set_all_seeds(seed)
    cfg = build_calcite_v7_probe4d_config(
        "crisp_sb_pure_dp_r512", "S1_5M", store_max_entries=None, n_h=4, smoke=smoke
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

    if opt_mode == "muon":
        opt: Any = MuonAdamWHybrid(
            model,
            base_lr=spec.base_lr,
            muon_lr_mult=spec.muon_lr_mult,
            weight_decay=spec.weight_decay,
            device=device,
            woodbury_lr_mult=1.0,
            protect_crystal=False,
            ns_schedule="quintic5",
        )
        trainable_params = opt.trainable_params
    else:
        opt = _build_adamw_for_v7(model, spec.base_lr, spec.weight_decay, device)
        trainable_params = [p for p in model.parameters() if p.requires_grad]

    sched = WSDLRSchedule(
        base_lr=spec.base_lr,
        min_lr=spec.min_lr,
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
    t_train0 = time.perf_counter()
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
                print(f"  [DIVERGED] {arm_key} hit non-finite grad norm at step {step}!", flush=True)
                break
            opt.step()

            if step in (1, total_steps) or (step % max(1, total_steps // 4) == 0):
                ce_v = float(ce_acc_t.item()) / float(n_acc) if ce_acc_t is not None else 0.0
                gn_v = float(gn_t.item())
                ce_history[step] = round(ce_v, 4)
                grad_norms[step] = round(gn_v, 3)
                print(
                    f"  [{arm_key:34s}] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | gn={gn_v:6.3f} | elapsed={time.perf_counter()-t_train0:5.1f}s",
                    flush=True,
                )

    sync_if_cuda(device)
    total_train_s = time.perf_counter() - t_train0
    del opt
    model.eval()
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    train_info = {
        "arm": arm_key,
        "opt_mode": opt_mode,
        "regime": "1phase_from_scratch",
        "trust_radius": float(trust_radius),
        "qat_layers": int(n_q),
        "protected_fp16_layers": int(n_p),
        "params_total": n_params,
        "gate2_init": gate2,
        "steps": int(total_steps),
        "total_train_s": round(total_train_s, 2),
        "diverged_at_step": diverged_at_step,
        "ce_history": ce_history,
        "grad_norms": grad_norms,
        "step1_digest": batch_digests[0] if batch_digests else "",
        "last_digest": batch_digests[-1] if batch_digests else "",
    }
    return model, cfg, train_info, batch_digests


def _train_stage2_kd_qat(
    arm_key: str,
    teacher_sd: dict[str, torch.Tensor],
    *,
    train_mm: np.ndarray,
    device: str,
    total_steps: int,
    warmup_steps: int,
    batch_size: int,
    micro_bs: int,
    seq_len: int,
    seed: int,
    trust_radius: float,
    kd_temp: float,
    kd_alpha: float,
    smoke: bool,
) -> tuple[CalciteV7LM, CalciteV7Config, dict[str, Any]]:
    print(f"\n==================== [PROBE 5 S1_5M: {arm_key} (stage2_kd_adamw)] ====================", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    set_all_seeds(seed + 505)
    cfg = build_calcite_v7_probe4d_config(
        "crisp_sb_pure_dp_r512", "S1_5M", store_max_entries=None, n_h=4, smoke=smoke
    )
    teacher = CalciteV7LM(cfg).to(device)
    teacher.load_state_dict(teacher_sd, strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = CalciteV7LM(cfg).to(device)
    student.load_state_dict(teacher_sd, strict=True)
    n_q, n_p = apply_v7_ternary_qat(student, trust_radius=trust_radius)
    n_params = int(sum(p.numel() for p in student.parameters()))

    lr_peak = 6.0e-4
    lr_min = 6.0e-5
    opt = _build_adamw_for_v7(student, lr_peak, 0.01, device)
    trainable_params = [p for p in student.parameters() if p.requires_grad]
    sched = WSDLRSchedule(
        base_lr=lr_peak,
        min_lr=lr_min,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=max(1, total_steps - warmup_steps),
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
                    f"  [{arm_key:34s}] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | kd={kd_v:.4f} | gn={gn_v:6.3f} | elapsed={time.perf_counter()-t0:5.1f}s",
                    flush=True,
                )

    sync_if_cuda(device)
    total_train_s = time.perf_counter() - t0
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
        "kd_temp": float(kd_temp),
        "kd_alpha": float(kd_alpha),
        "qat_layers": int(n_q),
        "protected_fp16_layers": int(n_p),
        "params_total": n_params,
        "steps": int(total_steps),
        "total_train_s": round(total_train_s, 2),
        "diverged_at_step": None,
        "ce_history": ce_history,
        "kd_history": kd_history,
        "grad_norms": grad_norms,
    }
    return student, cfg, train_info


@torch.no_grad()
def _eval_p5_arm(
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
) -> dict[str, Any]:
    spec = TIER_SPECS["S1_5M"]
    model.eval()
    if train_meta.get("diverged_at_step") is not None:
        return {"arm": arm_key, "train": train_meta, "diverged": True}

    n_val_b = 4 if smoke else 32
    bs_val = 4 if smoke else spec.val_eval_bs
    val_bpb = eval_val_memmap_bpb(
        model, val_mm, seq_len, n_batches=n_val_b, batch_size=bs_val, device=device
    )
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
    assert float(ow6["max_mid_utf8_split_pct"]) == 0.0
    long_ctx = _eval_long_context_safe(
        model, val_mm, device=device, lengths=(256, 512) if smoke else (2048, 8192, 32768)
    )
    icl_res = eval_zero_shot_icl(model, device=device, n_samples=4 if smoke else 24, k_shots=4)
    cache_info = _compute_v7_32k_cache_info(
        model, cfg, "v7_ring", val_mm, device, smoke, rope_32k_kb
    )

    # Physical uint8 PackedLUT2BitLinear parity & footprint audit on CPU FP32 + Val BPB on device
    cpu_qat = copy.deepcopy(model).cpu().float().eval()
    cpu_qat.set_fast_kernels(False)
    packed_cpu = pack_v7_model_2bit_lut(cpu_qat)
    footprint = compute_2bit_lut_footprint(packed_cpu)

    sample = "Calcite v7 Probe 5 2-bit LUT parity: Привет мир! 東京 2026 [Sector Orion: 76NT9F6M]. " * 3
    xb_c = torch.tensor([[b + 3 for b in sample.encode("utf-8")[:128]]], dtype=torch.long)
    lg_q = cpu_qat(xb_c).float()
    lg_p = packed_cpu(xb_c).float()
    lut_max_err = float((lg_q - lg_p).abs().max().item())
    lut_arg = float((lg_q.argmax(-1) == lg_p.argmax(-1)).float().mean().item() * 100.0)
    assert lut_max_err < 1e-4, f"[{arm_key}] PackedLUT vs QAT mismatch: {lut_max_err:.3e}"
    assert lut_arg == 100.0, f"[{arm_key}] PackedLUT argmax={lut_arg:.2f}%"

    packed_dev = packed_cpu.to(device).eval()
    packed_val_bpb = eval_val_memmap_bpb(
        packed_dev, val_mm, seq_len, n_batches=4 if smoke else 8, batch_size=4 if smoke else 16, device=device
    )
    del cpu_qat, packed_cpu, packed_dev
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    l8k_v = long_ctx.get("L_8192") or {}
    l32k_v = long_ctx.get("L_32768") or {}
    print(
        f"  [P5 EVAL {arm_key:34s}] Val={val_bpb:.4f} (LUT_Val={packed_val_bpb:.4f}) "
        f"OW6={ow6['mean_openweb_bpb']:.4f} L8K={l8k_v.get('bpb')} L32K={l32k_v.get('bpb')} | "
        f"ICL={icl_res['mean_target_bpb']}({icl_res['mean_byte_acc_pct']}%) | "
        f"LUT_KB={footprint['total_lut_kb']} (u8={footprint['packed_u8_kb']}, {footprint['matrix_compression_vs_fp32']}x) | "
        f"lut_err={lut_max_err:.2e}",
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
            "packed_val_bpb_8b": round(float(packed_val_bpb), 4),
            "footprint": footprint,
        },
        "eval": {
            "val_bpb": val_bpb,
            "extrap": extrap,
            "openweb_6": ow6,
            "long_context": long_ctx,
            "zero_shot_icl": icl_res,
        },
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Phase R Probe 5: 2-bit LUT QAT Smoke (QuEST + FP16 gates: Muon vs AdamW vs Stage-2 KD)"
    )
    ap.add_argument("--steps-lm", type=int, default=800)
    ap.add_argument("--steps-kd", type=int, default=200)
    ap.add_argument("--trust-radius", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data_cache")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--smoke", "--smoke-local", dest="smoke", action="store_true")
    args = ap.parse_args(argv)

    PHASE_R_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = (
        args.out
        if args.out is not None
        else (
            PHASE_R_OUT_DIR
            / ("smoke_probe5_s1_5m_2bit_qat.json" if args.smoke else "probe5_s1_5m_2bit_qat.json")
        )
    )
    device = "cuda" if has_usable_cuda() else "cpu"
    spec = TIER_SPECS["S1_5M"]
    t0_all = time.perf_counter()

    assert BASELINE_S1_JSON.is_file(), f"Missing baseline JSON: {BASELINE_S1_JSON}"
    base_json = json.loads(BASELINE_S1_JSON.read_text(encoding="utf-8"))
    base_3a_arm = base_json["track_3a_pure_lm"]["arms"]["Calcite_v5_Ring1024_5M_1phase"]

    bf16_val_ref = None
    if PROBE4D_REF_JSON.is_file():
        p4d = json.loads(PROBE4D_REF_JSON.read_text(encoding="utf-8"))
        b_arm = (p4d.get("track_3a_pure_lm") or {}).get("arms", {}).get(
            "Calcite_v7_P4D_CrispSB_PureDP_R512"
        )
        if b_arm is not None:
            bf16_val_ref = float(b_arm["eval"]["val_bpb"])

    tok = ByteBPETokenizer(merges=[])
    train_bin, val_bin = ensure_phase_k_corpus(args.data_dir)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)

    seq_len = 128 if args.smoke else 512
    steps_lm = 10 if args.smoke else int(args.steps_lm)
    steps_kd = 6 if args.smoke else int(args.steps_kd)
    warmup_lm = 2 if args.smoke else 40
    decay_lm = 4 if args.smoke else 250
    batch_size = 8 if args.smoke else 64
    micro_bs = 4 if args.smoke else spec.micro_bs

    _tr_s, eval_wins, _, _, _ = build_eval_bundles(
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
    if (not args.smoke) and steps_lm == 800 and int(args.seed) == 2026:
        assert exp_d1 == base_3a_arm["train"]["step1_digest"]
        assert exp_d_last == base_3a_arm["train"]["last_digest"]

    arms_out: dict[str, Any] = {}
    payload: dict[str, Any] = {
        "meta": {
            "phase": "Phase_R_Probe5_Calcite_v7_2Bit_LUT_QAT_QuEST_Muon_vs_AdamW_vs_Stage2KD",
            "tier": "S1_5M",
            "base_architecture": "Calcite_v7_P4D_CrispSB_PureDP_R512",
            "bf16_baseline_val_bpb": bf16_val_ref,
            "trust_radius": float(args.trust_radius),
            "steps_lm": steps_lm,
            "steps_kd": steps_kd,
            "seed": int(args.seed),
            "smoke": bool(args.smoke),
            "device": device,
            "expected_step1_digest": exp_d1,
            "expected_last_digest": exp_d_last,
        },
        "arms": arms_out,
    }
    save_json_atomic(out_path, payload)

    # Arm 1 & Arm 2: 1-phase QAT from scratch (`Muon` vs `AdamW`)
    for opt_mode, arm_key in (
        ("muon", "Calcite_v7_P5_QAT_1Phase_Muon"),
        ("adamw", "Calcite_v7_P5_QAT_1Phase_AdamW"),
    ):
        m_tr, _cfg_tr, tr_meta, digests = _train_1phase_qat(
            arm_key,
            opt_mode,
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
        if tr_meta.get("diverged_at_step") is None:
            assert digests[0] == exp_d1 and digests[-1] == exp_d_last
        sd_cpu = _unwrap_v5_state_dict(m_tr)
        del m_tr
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        eval_cfg = build_calcite_v7_probe4d_config(
            "crisp_sb_pure_dp_r512", "S1_5M", store_max_entries=512, n_h=4, smoke=bool(args.smoke)
        )
        eval_m = CalciteV7LM(eval_cfg).to(device)
        apply_v7_ternary_qat(eval_m, trust_radius=float(args.trust_radius))
        eval_m.load_state_dict(sd_cpu, strict=True)
        eval_m.eval()

        if (not args.smoke) and tr_meta.get("diverged_at_step") is None:
            save_v7_checkpoint(
                PHASE_R_OUT_DIR / f"probe5_s1_5m_{opt_mode}_qat.pt",
                eval_m,
                meta={"arm": arm_key, "train_meta": tr_meta},
            )

        arms_out[arm_key] = _eval_p5_arm(
            arm_key,
            eval_m,
            eval_cfg,
            tr_meta,
            val_mm,
            eval_wins,
            device,
            seq_len,
            bool(args.smoke),
            rope_32k_kb,
        )
        del eval_m, sd_cpu
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        save_json_atomic(out_path, payload)

    # Arm 3: Short Stage-2 QAT + KL Distillation from verified BF16 checkpoint
    if args.smoke:
        set_all_seeds(int(args.seed))
        cfg_t = build_calcite_v7_probe4d_config(
            "crisp_sb_pure_dp_r512", "S1_5M", store_max_entries=None, n_h=4, smoke=True
        )
        m_t = CalciteV7LM(cfg_t).to(device)
        teacher_sd = _unwrap_v5_state_dict(m_t)
        del m_t
    else:
        assert BF16_TEACHER_CKPT.is_file(), f"Missing BF16 teacher ckpt: {BF16_TEACHER_CKPT}"
        blob = torch.load(BF16_TEACHER_CKPT, map_location="cpu", weights_only=False)
        teacher_sd = blob["state_dict"]
        del blob

    kd_key = "Calcite_v7_P5_QAT_Stage2_KD_AdamW"
    m_kd, _cfg_kd, kd_meta = _train_stage2_kd_qat(
        kd_key,
        teacher_sd,
        train_mm=train_mm,
        device=device,
        total_steps=steps_kd,
        warmup_steps=2 if args.smoke else 20,
        batch_size=batch_size,
        micro_bs=micro_bs,
        seq_len=seq_len,
        seed=int(args.seed),
        trust_radius=float(args.trust_radius),
        kd_temp=1.5,
        kd_alpha=0.5,
        smoke=bool(args.smoke),
    )
    sd_kd = _unwrap_v5_state_dict(m_kd)
    del m_kd, teacher_sd
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    eval_cfg = build_calcite_v7_probe4d_config(
        "crisp_sb_pure_dp_r512", "S1_5M", store_max_entries=512, n_h=4, smoke=bool(args.smoke)
    )
    eval_kd = CalciteV7LM(eval_cfg).to(device)
    apply_v7_ternary_qat(eval_kd, trust_radius=float(args.trust_radius))
    eval_kd.load_state_dict(sd_kd, strict=True)
    eval_kd.eval()
    if not args.smoke:
        save_v7_checkpoint(
            PHASE_R_OUT_DIR / "probe5_s1_5m_stage2_kd_qat.pt",
            eval_kd,
            meta={"arm": kd_key, "train_meta": kd_meta},
        )

    arms_out[kd_key] = _eval_p5_arm(
        kd_key,
        eval_kd,
        eval_cfg,
        kd_meta,
        val_mm,
        eval_wins,
        device,
        seq_len,
        bool(args.smoke),
        rope_32k_kb,
    )
    del eval_kd, sd_kd
    gc.collect()

    gates: dict[str, Any] = {}
    if bf16_val_ref is not None:
        for ak, av in arms_out.items():
            if not av.get("diverged"):
                gates[f"{ak}_delta_val_vs_bf16"] = round(
                    float(av["eval"]["val_bpb"]) - bf16_val_ref, 4
                )
    gates["all_packed_lut_parity_lt_1e4"] = all(
        (not av.get("diverged"))
        and float(av["packed_lut_audit"]["packed_vs_qat_max_abs_diff"]) < 1e-4
        and float(av["packed_lut_audit"]["packed_vs_qat_argmax_pct"]) == 100.0
        for av in arms_out.values()
        if not av.get("diverged")
    )
    payload["probe5_gates"] = gates
    payload["meta"]["total_wall_s"] = round(time.perf_counter() - t0_all, 1)
    save_json_atomic(out_path, payload)
    print(f"\n[Probe 5] Saved summary -> {out_path} ({payload['meta']['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
