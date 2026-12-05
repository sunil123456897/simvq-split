"""
Phase V Stage 4 — Decisive `2-Bit LUT` Experiment on Converged `S2_25M` (`53.3 B/param`)
(`scripts/scale_v7/run_phase_v_qat_decider.py`).

Two sequential experiments on `RTX 5060 8 GB` (`0`-byte diff in all 8 frozen paths):
- `--mode arm0` (Step 4A): 5,000-step clean `Arm0_Baseline_AdamW` KD control from `ep2 BF16`
  (`kd_alpha=0.50`, `beta_hid=0.0`, full decay `lr_peak=5e-4 -> lr_min=1e-5`, splits `(32,16,16)`).
- `--mode qat_1phase` (Step 4B): Full 2.0-epoch (`39,176` steps, `1,283.72 MB`, bit-identical
  `EpochWindowSampler` batches to Phase T1 BF16) 1-phase `QuEST 2-bit QAT` from scratch +
  `G-Stack 3->6` at `25%` (`step 9,794`) + `DensePtrV6Store` + early Stop-Crane at `3L`
  (`loss jump <= +0.08`) and `1.0` epoch (`step 19,588`, `Val384 <= 1.74` vs BF16 `1.5786`).
- `--benchmark-speed`: 20-step GPU speed & VRAM probe for `3L` and `6L` `S2_25M` 1-phase QAT.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    DATA_CACHE_DIR,
    ByteBPETokenizer,
    build_eval_bundles,
    ensure_phase_k_corpus,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_val_memmap_bpb,
    eval_zero_shot_icl,
    load_utf8_corpus_array,
    sample_memmap_batch,
    save_json_atomic,
    set_all_seeds,
)
from calcite_v7 import (  # noqa: E402
    CalciteV7Config,
    CalciteV7LM,
    apply_v7_ternary_qat,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.phase_q.run_phase_q_stage1_unified_core import _batch_digest  # noqa: E402
from scripts.phase_r.compile_v7 import (  # noqa: E402
    sort_batch_by_spacebyte_chunks,
    unwrap_compiled_state_dict,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import (  # noqa: E402
    PHASE_R_OUT_DIR,
    V7_SPARSITY_WEIGHT,
)
from scripts.phase_r.run_phase_r_probe5_2bit_qat import _build_adamw_for_v7  # noqa: E402
from scripts.phase_r.run_phase_t0_pretrain_velocity import (  # noqa: E402
    _amp_ctx,
    _check_vram_mb,
    _cuda_cleanup,
    _eval_val_bpb_probe,
    _probe_store_alive,
)
from scripts.phase_r.run_phase_t_posttrain_25m import _load_bf16_ckpt  # noqa: E402
from scripts.phase_r.run_phase_t_pretrain_25m import (  # noqa: E402
    EpochWindowSampler,
    apply_phase_t_lrs,
    compute_phase_t_lrs,
    make_phase_t_opt,
)
from scripts.phase_r.run_phase_t3a_plus_lut_closure import (  # noqa: E402
    DEFAULT_TEACHER_CKPT,
    _full_closure_eval_and_sinfer,
    _pack_and_verify_student,
)
from scripts.scale_v7.checkpointing import (  # noqa: E402
    compile_v7_for_scale,
    enable_v7_activation_checkpointing,
)
from scripts.scale_v7.scale_configs import (  # noqa: E402
    build_scale_v7_config,
    grow_v7_gstack_half_to_full,
)

ARM0_OUT_JSON = PHASE_R_OUT_DIR / "phase_v_arm0_5000st_control.json"
ARM0_OUT_CKPT = PHASE_R_OUT_DIR / "phase_v_arm0_5000st_2bit_lut.pt"
QAT1P_OUT_JSON = PHASE_R_OUT_DIR / "phase_v_qat1phase_25m.json"
QAT1P_OUT_CKPT = PHASE_R_OUT_DIR / "phase_v_s2_25m_1phase_2bit_lut.pt"
QAT1P_RESUME_CKPT = PHASE_R_OUT_DIR / "phase_v_qat1phase_resume.pt"
QAT1P_SPEED_JSON = PHASE_R_OUT_DIR / "phase_v_qat1phase_speed_probe.json"

BF16_REF_VAL384 = 1.4013
BF16_REF_EP1_VAL384 = 1.5786
BF16_REF_3L_VAL384 = 1.6845
T3A_REF_VAL384 = 1.5358


def _save_atomic_pt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _classify_qat_decision(val384: float, early_stopped: bool) -> str:
    if early_stopped or val384 > 1.51:
        return "bf16_plus_post_quant"
    if val384 <= 1.47:
        return "native_2bit_win"
    return "hybrid_edge_2bit_flagship_bf16"


def _make_unwrapped_cpu_qat(
    model: CalciteV7LM, cfg: CalciteV7Config, trust_radius: float
) -> CalciteV7LM:
    """Returns a clean unwrapped CPU `CalciteV7LM` with `TernaryQATLinear` safe for `_pack_and_verify_student`."""
    sd_clean = unwrap_compiled_state_dict(model)
    m_clean = CalciteV7LM(copy.deepcopy(cfg)).cpu().float().eval()
    m_clean.set_fast_kernels(False)
    apply_v7_ternary_qat(m_clean, trust_radius=float(trust_radius))
    m_clean.load_state_dict({k: v.float() for k, v in sd_clean.items()}, strict=True)
    return m_clean


def run_arm0_control(
    *,
    teacher_ckpt: Path,
    total_steps: int,
    lr_peak: float,
    lr_min: float,
    trust_radius: float,
    use_compile: bool,
    vram_cap_mb: float,
    seed: int,
    device: str,
    smoke: bool,
    out_json: Path,
    out_ckpt: Path,
) -> dict[str, Any]:
    """Step 4A: 5,000-step pure `Arm0_Baseline_AdamW` KD control (`beta_hid=0.0, lr_min=1e-5`)."""
    set_all_seeds(seed)
    _cuda_cleanup()
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats()

    train_bin, val_bin = ensure_phase_k_corpus(DATA_CACHE_DIR)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)
    tok = ByteBPETokenizer(merges=[])
    _, eval_wins, _, _, _ = build_eval_bundles(
        ROOT_DIR, tok, n_eval=(16 if smoke else 150), seq_len=(128 if smoke else 512)
    )

    if smoke:
        cfg = build_scale_v7_config("S2_25M", half_depth=False, use_semantic_store=True, smoke=True)
        teacher = CalciteV7LM(cfg).to(device).eval()
    else:
        teacher, cfg = _load_bf16_ckpt(teacher_ckpt, device, store_max_entries=None)
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = copy.deepcopy(teacher).to(device)
    for p in student.parameters():
        p.requires_grad_(True)
    n_q, n_p = apply_v7_ternary_qat(student, trust_radius=float(trust_radius))
    if use_compile and device == "cuda":
        compile_v7_for_scale(teacher, ckpt_mode="none", is_qat=False)
        compile_v7_for_scale(student, ckpt_mode="none", is_qat=True, compile_qat=True)

    eff_steps = 6 if smoke else int(total_steps)
    batch_size = 16 if smoke else 64
    seq_len = 128 if smoke else 512
    splits = (8, 8) if smoke else (32, 16, 16)
    warmup_steps = 2 if smoke else max(20, min(100, eff_steps // 20))
    decay_steps = 2 if smoke else max(80, int(round(0.30 * eff_steps)))
    kd_alpha = 0.50
    kd_temp = 1.50

    opt = _build_adamw_for_v7(student, lr=float(lr_peak), weight_decay=0.01, device=device)
    trainable_params = [p for p in student.parameters() if p.requires_grad]
    sched = WSDLRSchedule(
        base_lr=float(lr_peak),
        min_lr=float(lr_min),
        total_steps=eff_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    rng_data = np.random.default_rng(seed + 7700)
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    milestones = () if smoke else (1000, 2000, 3500, eff_steps)
    milestone_val: dict[int, float] = {}
    ce_hist: dict[int, float] = {}
    kd_hist: dict[int, float] = {}
    step1_digest = ""
    last_digest = ""

    print(
        f"\n=== [Phase V 4A | Arm0_Baseline_AdamW] steps={eff_steps} lr={lr_peak:.1e}->{lr_min:.1e} "
        f"kd_alpha={kd_alpha} beta_hid=0.0 | qat={n_q} fp16={n_p} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    for step in range(1, eff_steps + 1):
        student.train()
        sched.apply(opt, step)
        xb_raw, yb_raw = sample_memmap_batch(train_mm, batch_size, seq_len, rng_data, device)
        if step == 1:
            step1_digest = _batch_digest(xb_raw)
        if step == eff_steps:
            last_digest = _batch_digest(xb_raw)
        xb_f, yb_f = sort_batch_by_spacebyte_chunks(xb_raw, yb_raw)
        yb_f = torch.where(yb_f == 0, torch.full_like(yb_f, -100), yb_f)

        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        kd_acc = 0.0
        off = 0
        for sz in splits:
            xb = xb_f[off : off + sz]
            yb = yb_f[off : off + sz]
            off += sz
            wt = float(sz) / float(batch_size)
            with torch.no_grad(), _amp_ctx(use_amp):
                lg_t = teacher(xb).float()
            with _amp_ctx(use_amp):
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
                ) * wt
            loss.backward()
            ce_acc += float(ce.detach().item()) * wt
            kd_acc += float(kd.detach().item()) * wt

        gn = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        assert torch.isfinite(gn).all(), f"Non-finite grad norm at Arm0 step {step}"
        opt.step()

        if device == "cuda" and step in (1, 5, 50, eff_steps) and vram_cap_mb > 0.0:
            peak_now = _check_vram_mb(f"Arm0_st{step}")
            assert peak_now <= vram_cap_mb, f"WDDM VRAM exceeded: {peak_now:.1f} > {vram_cap_mb:.1f}"

        if step in (1, 100, 500, 1000, 2000, 3500, eff_steps) or step in milestones:
            ce_hist[step] = round(ce_acc, 4)
            kd_hist[step] = round(kd_acc, 4)
            print(
                f"  [Arm0 step {step}/{eff_steps}] ce={ce_acc:.4f} kd={kd_acc:.4f} "
                f"lr={sched.lr_at(step):.2e} elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

        if step in milestones:
            student.eval()
            v_cur = float(eval_val_memmap_bpb(student, val_mm, seq_len, 24, 16, device))
            milestone_val[step] = round(v_cur, 4)
            save_json_atomic(
                out_json,
                {
                    "phase": "V_4A_arm0_control",
                    "in_progress": True,
                    "step": step,
                    "milestone_val_qat": milestone_val,
                    "ce_history": ce_hist,
                    "kd_history": kd_hist,
                },
            )

    train_sec = time.perf_counter() - t0
    peak_mb = (
        round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1)
        if device == "cuda"
        else 0.0
    )

    student_clean = _make_unwrapped_cpu_qat(student, cfg, trust_radius)
    packed_cpu, pack_info = _pack_and_verify_student(
        student_clean,
        cfg,
        trust_radius=trust_radius,
        smoke=smoke,
        save_path=out_ckpt,
        meta={
            "phase": "V_4A_arm0_control",
            "steps": eff_steps,
            "lr_peak": lr_peak,
            "lr_min": lr_min,
            "seed": seed,
        },
    )
    del student, student_clean, teacher, opt
    _cuda_cleanup()

    packed_dev = copy.deepcopy(packed_cpu).to(device).eval()
    val384 = float(
        eval_val_memmap_bpb(
            packed_dev, val_mm, seq_len, n_batches=(4 if smoke else 24), batch_size=(8 if smoke else 16), device=device
        )
    )
    ow6 = eval_openweb_6domains_any_byte_lm(packed_dev, eval_wins, device, batch_size=(8 if smoke else 16))
    assert float(ow6["max_mid_utf8_split_pct"]) == 0.0
    extrap = eval_length_extrapolation_bpb(
        packed_dev,
        val_mm,
        device=device,
        l_in=seq_len,
        l_ood=(256 if smoke else 2048),
        n_batches=(2 if smoke else 8),
        batch_size_ood=(2 if smoke else 4),
        reuse_l_in_bpb=val384,
    )
    store_diag = _probe_store_alive(packed_dev, val_mm, seq_len, device)
    del packed_dev
    _cuda_cleanup()

    closure_eval = _full_closure_eval_and_sinfer(packed_cpu, val_mm, device=device, smoke=smoke)
    summary: dict[str, Any] = {
        "phase": "V_4A_arm0_control",
        "smoke": smoke,
        "steps": eff_steps,
        "lr_peak": lr_peak,
        "lr_min": lr_min,
        "kd_alpha": kd_alpha,
        "beta_hid": 0.0,
        "train_sec": round(train_sec, 2),
        "ms_per_step": round((train_sec * 1000.0) / float(max(1, eff_steps)), 2),
        "peak_alloc_mb": peak_mb,
        "step1_digest": step1_digest,
        "last_digest": last_digest,
        "val_bpb_384": round(val384, 4),
        "delta_vs_t3a_bpb": round(val384 - T3A_REF_VAL384, 4),
        "delta_vs_bf16_bpb": round(val384 - BF16_REF_VAL384, 4),
        "ow6_bpb": round(float(ow6["mean_openweb_bpb"]), 4),
        "ow6_regimes": {
            k: round(float(v["byte_bpb"]), 4)
            for k, v in (ow6.get("regimes") or {}).items()
        },
        "ow6_mid_utf8_pct": float(ow6["max_mid_utf8_split_pct"]),
        "extrap": extrap,
        "store_diag": store_diag,
        "lut_max_err": pack_info["lut_max_err"],
        "lut_argmax_pct": pack_info["lut_argmax_pct"],
        "disk_roundtrip_err": pack_info["disk_roundtrip_err"],
        "ckpt_bytes": pack_info["ckpt_bytes"],
        "footprint": pack_info["footprint"],
        "milestone_val_qat": milestone_val,
        "ce_history": ce_hist,
        "kd_history": kd_hist,
        "closure_eval": closure_eval,
        "out_ckpt": str(out_ckpt),
    }
    save_json_atomic(out_json, summary)
    print(
        f"[DONE 4A Arm0] Val384={summary['val_bpb_384']:.4f} (vs T3-A {T3A_REF_VAL384:.4f}) | "
        f"OW6={summary['ow6_bpb']:.4f} | ms/st={summary['ms_per_step']:.1f} | "
        f"VRAM={peak_mb:.1f} MB | err={pack_info['lut_max_err']:.2e}",
        flush=True,
    )
    return summary


def benchmark_qat_1phase_speed(
    *,
    steps: int = 20,
    trust_radius: float = 1.5,
    ckpt_mode: str = "none",
    use_compile: bool = True,
    device: str = "cuda",
    out_json: Path = QAT1P_SPEED_JSON,
) -> dict[str, Any]:
    """Runs a 20-step GPU speed & VRAM probe for `3L` and `6L` `S2_25M` 1-phase QAT."""
    train_bin, _ = ensure_phase_k_corpus(DATA_CACHE_DIR)
    train_mm = load_utf8_corpus_array(train_bin)
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    out: dict[str, Any] = {"steps": int(steps), "ckpt_mode": ckpt_mode, "use_compile": bool(use_compile)}

    for label, half_depth, splits in (
        ("3L_store_off", True, (32, 32)),
        ("6L_store_on", False, (32, 16, 16)),
    ):
        _cuda_cleanup()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        set_all_seeds(2026)
        cfg = build_scale_v7_config(
            "S2_25M",
            half_depth=half_depth,
            use_semantic_store=(not half_depth),
            store_max_entries=None,
            smoke=False,
        )
        m = CalciteV7LM(cfg).to(device)
        n_q, n_p = apply_v7_ternary_qat(m, trust_radius=float(trust_radius))
        comp_info = compile_v7_for_scale(m, ckpt_mode=ckpt_mode, is_qat=True, compile_qat=True) if (use_compile and device == "cuda") else {}
        ckpt_info = enable_v7_activation_checkpointing(m, mode=ckpt_mode)
        opt = make_phase_t_opt(
            m, base_lr=1.2e-3, device=device, with_store_group=(not half_depth), weight_decay=0.04
        )
        rng = np.random.default_rng(2026)
        warm = 3
        t_start = 0.0
        for st in range(1, warm + int(steps) + 1):
            if st == warm + 1:
                if device == "cuda":
                    torch.cuda.synchronize()
                t_start = time.perf_counter()
            xb_raw, yb_raw = sample_memmap_batch(train_mm, 64, 512, rng, device)
            xb_f, yb_f = sort_batch_by_spacebyte_chunks(xb_raw, yb_raw)
            yb_f = torch.where(yb_f == 0, torch.full_like(yb_f, -100), yb_f)
            opt.zero_grad(set_to_none=True)
            off = 0
            for sz in splits:
                xb = xb_f[off : off + sz]
                yb = yb_f[off : off + sz]
                off += sz
                wt = float(sz) / 64.0
                with _amp_ctx(use_amp):
                    lg = m(xb, run_store=(not half_depth))
                    ce = F.cross_entropy(
                        lg.reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100
                    )
                    loss = (ce + V7_SPARSITY_WEIGHT * m.get_sparsity_loss()) * wt
                loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
            assert torch.isfinite(gn).all(), f"Non-finite grad in QAT speed probe {label} step {st}"
            opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        steady_s = time.perf_counter() - t_start
        ms_st = (steady_s * 1000.0) / float(max(1, steps))
        peak_mb = (
            round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1)
            if device == "cuda"
            else 0.0
        )
        out[label] = {
            "splits": list(splits),
            "qat_layers": n_q,
            "fp16_layers": n_p,
            "compile_info": comp_info,
            "ckpt_info": ckpt_info,
            "ms_per_step": round(ms_st, 2),
            "throughput_mb_per_hr": round((64 * 512 * 3600.0) / (ms_st / 1000.0) / 1e6, 2),
            "peak_alloc_mb": peak_mb,
        }
        del m, opt
        _cuda_cleanup()

    est_2ep_min = (
        9794 * out["3L_store_off"]["ms_per_step"] + 29382 * out["6L_store_on"]["ms_per_step"]
    ) / 60000.0
    out["est_2epoch_train_min"] = round(est_2ep_min, 1)
    save_json_atomic(out_json, out)
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
    return out


def run_qat_1phase_decider(
    *,
    epochs: float,
    max_steps: int | None,
    trust_radius: float,
    ckpt_mode: str,
    use_compile: bool,
    vram_cap_mb: float,
    resume: bool,
    seed: int,
    device: str,
    smoke: bool,
    out_json: Path,
    out_ckpt: Path,
    resume_ckpt: Path,
) -> dict[str, Any]:
    """
    Step 4B: Full 2.0-epoch 1-phase `QuEST 2-bit QAT` from scratch + `G-Stack 3->6` +
    `DensePtrV6Store` on bit-identical `EpochWindowSampler` batches vs Phase T1 BF16.
    """
    set_all_seeds(seed)
    _cuda_cleanup()
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats()

    train_bin, val_bin = ensure_phase_k_corpus(DATA_CACHE_DIR)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)
    tok = ByteBPETokenizer(merges=[])
    _, eval_wins, _, _, _ = build_eval_bundles(
        ROOT_DIR, tok, n_eval=(16 if smoke else 150), seq_len=(128 if smoke else 512)
    )

    seq_len = 128 if smoke else 512
    batch_size = 16 if smoke else 64
    sampler = EpochWindowSampler(train_mm, seq_len=seq_len, batch_size=batch_size, seed=seed)
    ep1_steps = sampler.steps_per_epoch

    if smoke:
        total_steps = int(max_steps) if max_steps is not None else 10
        stack_step = max(2, total_steps // 3)
        warmup_steps = 2
        rewarm_steps = 2
        decay_start_step = max(stack_step + 2, int(round(0.75 * total_steps)))
        ep1_steps_sched = max(stack_step + 3, int(round(0.65 * total_steps)))
        ep1_check_step = ep1_steps_sched
    else:
        total_steps = (
            int(max_steps)
            if max_steps is not None
            else int(round(float(epochs) * float(ep1_steps)))
        )
        stack_step = int(round(0.25 * float(total_steps)))
        warmup_steps = 100
        rewarm_steps = 300
        decay_start_step = int(round(0.85 * float(total_steps)))
        ep1_steps_sched = ep1_steps
        ep1_check_step = ep1_steps

    cfg_half = build_scale_v7_config(
        "S2_25M", half_depth=True, use_semantic_store=False, store_max_entries=None, smoke=smoke
    )
    cfg_full = build_scale_v7_config(
        "S2_25M", half_depth=False, use_semantic_store=True, store_max_entries=None, smoke=smoke
    )

    base_lr = 1.2e-3
    min_lr = 8.0e-5
    weight_decay = 0.04
    store_lr_mult_peak = 2.0

    step = 0
    bytes_seen = 0
    elapsed_train_s = 0.0
    stage = "3L" if stack_step > 0 else "6L"
    gstack_meta: dict[str, Any] = {}
    milestones: list[dict[str, Any]] = []
    early_stopped = False
    stop_reason = ""
    step1_digest = ""

    def _init_stage_model(
        st_name: str, initial_sd: dict[str, torch.Tensor] | None = None
    ) -> tuple[CalciteV7LM, Any, CalciteV7Config]:
        cfg_s = cfg_half if st_name == "3L" else cfg_full
        m = CalciteV7LM(cfg_s).to(device)
        apply_v7_ternary_qat(m, trust_radius=float(trust_radius))
        if initial_sd is not None:
            m.load_state_dict(initial_sd, strict=True)
        if use_compile and device == "cuda":
            compile_v7_for_scale(m, ckpt_mode=ckpt_mode, is_qat=True, compile_qat=True)
        enable_v7_activation_checkpointing(m, mode=ckpt_mode)
        opt_s = make_phase_t_opt(
            m,
            base_lr=base_lr,
            device=device,
            with_store_group=(st_name == "6L"),
            weight_decay=weight_decay,
        )
        return m, opt_s, cfg_s

    if resume and resume_ckpt.is_file():
        blob = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        step = int(blob["step"])
        bytes_seen = int(blob["bytes_seen"])
        elapsed_train_s = float(blob.get("elapsed_train_s", 0.0))
        stage = str(blob["stage"])
        gstack_meta = dict(blob.get("gstack_meta") or {})
        milestones = list(blob.get("milestones") or [])
        step1_digest = str(blob.get("step1_digest", ""))
        model, opt, active_cfg = _init_stage_model(stage, initial_sd=blob["state_dict"])
        opt.load_state_dict(blob["opt_state_dict"])
    else:
        model, opt, active_cfg = _init_stage_model(stage)

    def _save_res() -> None:
        _save_atomic_pt(
            resume_ckpt,
            {
                "stage": stage,
                "step": int(step),
                "bytes_seen": int(bytes_seen),
                "elapsed_train_s": float(elapsed_train_s),
                "step1_digest": step1_digest,
                "gstack_meta": gstack_meta,
                "milestones": milestones,
                "state_dict": unwrap_compiled_state_dict(model),
                "opt_state_dict": opt.state_dict(),
            },
        )

    @torch.no_grad()
    def _eval_clean_qat(cur_stage: str, cur_step: int, last_ce: float) -> dict[str, Any]:
        sd_cpu = unwrap_compiled_state_dict(model)
        cfg_e = copy.deepcopy(active_cfg)
        cfg_e.store_max_entries = 16 if smoke else 512
        m_e = CalciteV7LM(cfg_e).to(device)
        apply_v7_ternary_qat(m_e, trust_radius=float(trust_radius))
        m_e.load_state_dict(sd_cpu, strict=True)
        m_e.eval()
        n_b = 4 if smoke else 24
        e_bs = 8 if smoke else 16
        if cur_stage == "3L":
            v_bpb = _eval_val_bpb_probe(m_e, val_mm, seq_len, n_b, e_bs, device, run_store=False)
            rec = {
                "step": int(cur_step),
                "stage": cur_stage,
                "bytes_seen_mb": round(bytes_seen / 1e6, 3),
                "train_ce": round(float(last_ce), 4),
                "val_bpb": round(float(v_bpb), 4),
                "ow6_bpb": None,
                "l2048_bpb": None,
                "store_diag": None,
            }
        else:
            v_bpb = float(eval_val_memmap_bpb(m_e, val_mm, seq_len, n_b, e_bs, device))
            ow6 = eval_openweb_6domains_any_byte_lm(m_e, eval_wins, device, batch_size=e_bs)
            assert float(ow6["max_mid_utf8_split_pct"]) == 0.0
            extrap = eval_length_extrapolation_bpb(
                m_e,
                val_mm,
                device=device,
                l_in=seq_len,
                l_ood=(256 if smoke else 2048),
                n_batches=(2 if smoke else 8),
                batch_size_ood=(2 if smoke else 4),
                reuse_l_in_bpb=v_bpb,
            )
            icl = eval_zero_shot_icl(m_e, device=device, n_samples=(4 if smoke else 24), k_shots=4)
            s_diag = _probe_store_alive(m_e, val_mm, seq_len, device)
            l_k = "bpb_L256" if smoke else "bpb_L2048"
            rec = {
                "step": int(cur_step),
                "stage": cur_stage,
                "bytes_seen_mb": round(bytes_seen / 1e6, 3),
                "train_ce": round(float(last_ce), 4),
                "val_bpb": round(v_bpb, 4),
                "ow6_bpb": round(float(ow6["mean_openweb_bpb"]), 4),
                "l2048_bpb": round(float(extrap[l_k]), 4),
                "icl_byte_acc_pct": icl.get("mean_byte_acc_pct"),
                "icl_exact_match_pct": icl.get("mean_exact_match_pct"),
                "store_diag": s_diag,
            }
        del m_e, sd_cpu
        _cuda_cleanup()
        return rec

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    milestone_steps = (
        {stack_step, ep1_check_step, total_steps}
        if smoke
        else {stack_step, stack_step + (ep1_steps - stack_step) // 2, ep1_check_step, int(round(1.5 * ep1_steps)), decay_start_step, total_steps}
    )
    last_ce = 0.0
    print(
        f"\n=== [Phase V 4B | 1-Phase QuEST 2-bit QAT] total_steps={total_steps} "
        f"stack_step={stack_step} ep1={ep1_check_step} decay_start={decay_start_step} ===",
        flush=True,
    )

    while step < total_steps:
        if stack_step > 0 and stage == "3L" and step == stack_step:
            # Measure pre-stack CE on next batch for jump verification
            xb_p, yb_p = sampler.batch_at(step + 1, device)
            yb_pm = torch.where(yb_p == 0, torch.full_like(yb_p, -100), yb_p)
            model.eval()
            with torch.no_grad(), _amp_ctx(use_amp):
                lg_pre = model(xb_p[:8], run_store=False)
                pre_ce = float(
                    F.cross_entropy(
                        lg_pre.reshape(-1, lg_pre.size(-1)), yb_pm[:8].reshape(-1), ignore_index=-100
                    ).item()
                )
            raw_half = model
            stage = "6L"
            active_cfg = cfg_full
            new_m = CalciteV7LM(cfg_full).to(device)
            apply_v7_ternary_qat(new_m, trust_radius=float(trust_radius))
            g_info = grow_v7_gstack_half_to_full(raw_half, new_m, copy_store=False)

            new_m.eval()
            with torch.no_grad(), _amp_ctx(use_amp):
                lg_post = new_m(xb_p[:8], run_store=False)
                post_ce = float(
                    F.cross_entropy(
                        lg_post.reshape(-1, lg_post.size(-1)), yb_pm[:8].reshape(-1), ignore_index=-100
                    ).item()
                )
            jump = post_ce - pre_ce
            gstack_meta = {
                **g_info,
                "pre_ce": round(pre_ce, 4),
                "post_ce": round(post_ce, 4),
                "loss_jump": round(jump, 4),
            }
            print(
                f"  [G-Stack 3L->6L QAT @ step {step}] pre={pre_ce:.4f} post={post_ce:.4f} jump={jump:+.4f}",
                flush=True,
            )
            del raw_half, opt
            _cuda_cleanup()
            if use_compile and device == "cuda":
                compile_v7_for_scale(new_m, ckpt_mode=ckpt_mode, is_qat=True, compile_qat=True)
            enable_v7_activation_checkpointing(new_m, mode=ckpt_mode)
            model = new_m
            opt = make_phase_t_opt(
                model,
                base_lr=base_lr,
                device=device,
                with_store_group=True,
                weight_decay=weight_decay,
            )
            if (not smoke) and jump > 0.08:
                early_stopped = True
                stop_reason = f"gstack_loss_jump_exceeded: {jump:+.4f} > +0.08"
                break

        next_step = step + 1
        t_st = time.perf_counter()
        eff_lr, store_mult, _ = compute_phase_t_lrs(
            next_step,
            total_steps=total_steps,
            stack_step=stack_step,
            ep1_steps=ep1_steps_sched,
            warmup_steps=warmup_steps,
            decay_start_step=decay_start_step,
            rewarm_steps=rewarm_steps,
            base_lr=base_lr,
            min_lr=min_lr,
            store_lr_mult_peak=store_lr_mult_peak,
        )
        apply_phase_t_lrs(opt, eff_lr, store_mult)

        model.train()
        xb_raw, yb_raw = sampler.batch_at(next_step, device)
        if next_step == 1:
            step1_digest = _batch_digest(xb_raw)
        xb_f, yb_f = sort_batch_by_spacebyte_chunks(xb_raw, yb_raw)
        yb_f = torch.where(yb_f == 0, torch.full_like(yb_f, -100), yb_f)

        splits = (8, 8) if smoke else ((32, 32) if stage == "3L" else (32, 16, 16))
        run_store = stage == "6L"
        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        off = 0
        for sz in splits:
            xb = xb_f[off : off + sz]
            yb = yb_f[off : off + sz]
            off += sz
            wt = float(sz) / float(batch_size)
            with _amp_ctx(use_amp):
                lg = model(xb, run_store=run_store)
                ce = F.cross_entropy(
                    lg.reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100
                )
                loss = (ce + V7_SPARSITY_WEIGHT * model.get_sparsity_loss()) * wt
            loss.backward()
            ce_acc += float(ce.detach().item()) * wt

        gn = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
        assert torch.isfinite(gn).all(), f"Non-finite grad norm at 1-phase QAT step {next_step}"
        opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed_train_s += time.perf_counter() - t_st
        step = next_step
        bytes_seen += int(batch_size * seq_len)
        last_ce = ce_acc

        if device == "cuda" and (step in (1, 5, stack_step + 1) or step % 500 == 0) and vram_cap_mb > 0.0:
            peak_now = _check_vram_mb(f"QAT1P_st{step}")
            assert peak_now <= vram_cap_mb, f"WDDM VRAM exceeded: {peak_now:.1f} > {vram_cap_mb:.1f}"

        if step in (1, 500) or (step % 2000 == 0) or step in milestone_steps:
            print(
                f"  [QAT1P {stage} step {step}/{total_steps}] ce={ce_acc:.4f} "
                f"lr={eff_lr:.2e} st_mult={store_mult:.2f} elapsed={elapsed_train_s/60.0:.1f}m",
                flush=True,
            )

        if step in milestone_steps:
            ms = _eval_clean_qat(stage, step, last_ce)
            milestones.append(ms)
            _save_res()
            save_json_atomic(
                out_json,
                {
                    "phase": "V_4B_qat_1phase",
                    "in_progress": True,
                    "step": step,
                    "stage": stage,
                    "gstack_meta": gstack_meta,
                    "milestones": milestones,
                },
            )
            print(f"    [Milestone step={step}] {json.dumps(ms, ensure_ascii=False)}", flush=True)

            # Built-in Early Stop-Crane at 1.0 epoch (`step == ep1_check_step`)
            if (not smoke) and step == ep1_check_step and stage == "6L":
                val_ep1 = float(ms["val_bpb"])
                g_copy_mean = float((ms.get("store_diag") or {}).get("g_copy_mean", 1.0))
                if val_ep1 > 1.74:
                    early_stopped = True
                    stop_reason = f"ep1_val384_stop_crane: {val_ep1:.4f} > 1.74 (BF16 ref {BF16_REF_EP1_VAL384:.4f})"
                    break
                if g_copy_mean < 0.005:
                    early_stopped = True
                    stop_reason = f"ep1_store_starvation_stop_crane: g_copy_mean={g_copy_mean:.5f} < 0.005"
                    break
        elif (not smoke) and (step % 2000 == 0):
            _save_res()

    peak_mb = (
        round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1)
        if device == "cuda"
        else 0.0
    )

    packed_eval_summary: dict[str, Any] = {}
    decision = "bf16_plus_post_quant"
    if stage == "6L":
        model_clean = _make_unwrapped_cpu_qat(model, cfg_full, trust_radius)
        packed_cpu, pack_info = _pack_and_verify_student(
            model_clean,
            cfg_full,
            trust_radius=trust_radius,
            smoke=smoke,
            save_path=out_ckpt,
            meta={
                "phase": "V_4B_qat_1phase",
                "steps_done": step,
                "early_stopped": early_stopped,
                "stop_reason": stop_reason,
                "seed": seed,
            },
        )
        del model, model_clean, opt
        _cuda_cleanup()

        packed_dev = copy.deepcopy(packed_cpu).to(device).eval()
        val384 = float(
            eval_val_memmap_bpb(
                packed_dev,
                val_mm,
                seq_len,
                n_batches=(4 if smoke else 24),
                batch_size=(8 if smoke else 16),
                device=device,
            )
        )
        ow6 = eval_openweb_6domains_any_byte_lm(
            packed_dev, eval_wins, device, batch_size=(8 if smoke else 16)
        )
        assert float(ow6["max_mid_utf8_split_pct"]) == 0.0
        extrap = eval_length_extrapolation_bpb(
            packed_dev,
            val_mm,
            device=device,
            l_in=seq_len,
            l_ood=(256 if smoke else 2048),
            n_batches=(2 if smoke else 8),
            batch_size_ood=(2 if smoke else 4),
            reuse_l_in_bpb=val384,
        )
        icl = eval_zero_shot_icl(packed_dev, device=device, n_samples=(4 if smoke else 24), k_shots=4)
        s_diag = _probe_store_alive(packed_dev, val_mm, seq_len, device)
        del packed_dev
        _cuda_cleanup()

        closure_eval = _full_closure_eval_and_sinfer(packed_cpu, val_mm, device=device, smoke=smoke)
        decision = _classify_qat_decision(val384, early_stopped)
        packed_eval_summary = {
            "val_bpb_384": round(val384, 4),
            "delta_vs_bf16_bpb": round(val384 - BF16_REF_VAL384, 4),
            "delta_vs_t3a_bpb": round(val384 - T3A_REF_VAL384, 4),
            "ow6_bpb": round(float(ow6["mean_openweb_bpb"]), 4),
            "ow6_regimes": {
                k: round(float(v["byte_bpb"]), 4)
                for k, v in (ow6.get("regimes") or {}).items()
            },
            "ow6_mid_utf8_pct": float(ow6["max_mid_utf8_split_pct"]),
            "extrap": extrap,
            "icl": icl,
            "store_diag": s_diag,
            "lut_max_err": pack_info["lut_max_err"],
            "lut_argmax_pct": pack_info["lut_argmax_pct"],
            "disk_roundtrip_err": pack_info["disk_roundtrip_err"],
            "ckpt_bytes": pack_info["ckpt_bytes"],
            "footprint": pack_info["footprint"],
            "closure_eval": closure_eval,
            "out_ckpt": str(out_ckpt),
        }
    else:
        del model, opt
        _cuda_cleanup()

    summary: dict[str, Any] = {
        "phase": "V_4B_qat_1phase",
        "smoke": smoke,
        "completed": not early_stopped,
        "early_stopped": early_stopped,
        "stop_reason": stop_reason,
        "decision": decision,
        "steps_done": int(step),
        "total_steps": int(total_steps),
        "bytes_seen": int(bytes_seen),
        "bytes_seen_mb": round(bytes_seen / 1e6, 3),
        "pure_train_sec": round(elapsed_train_s, 2),
        "ms_per_step": round((elapsed_train_s * 1000.0) / float(max(1, step)), 2),
        "peak_alloc_mb": peak_mb,
        "step1_digest": step1_digest,
        "gstack_meta": gstack_meta,
        "milestones": milestones,
        **packed_eval_summary,
    }
    save_json_atomic(out_json, summary)
    print(
        f"[DONE 4B QAT1P] decision={decision} early_stopped={early_stopped} "
        f"Val384={summary.get('val_bpb_384')} VRAM={peak_mb:.1f} MB",
        flush=True,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase V Stage 4 Decisive 2-bit LUT Experiments.")
    ap.add_argument("--mode", default="both", choices=("arm0", "qat_1phase", "both"))
    ap.add_argument("--benchmark-speed", action="store_true")
    ap.add_argument("--teacher-ckpt", default=str(DEFAULT_TEACHER_CKPT))
    ap.add_argument("--arm0-steps", type=int, default=5000)
    ap.add_argument("--arm0-lr-peak", type=float, default=5.0e-4)
    ap.add_argument("--arm0-lr-min", type=float, default=1.0e-5)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--trust-radius", type=float, default=1.5)
    ap.add_argument("--ckpt-mode", default="none", choices=("none", "mlp", "full"))
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--vram-cap-mb", type=float, default=5600.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    if args.benchmark_speed:
        benchmark_qat_1phase_speed(
            steps=20,
            trust_radius=args.trust_radius,
            ckpt_mode=args.ckpt_mode,
            use_compile=not args.no_compile,
            device=device,
        )
        return 0

    if args.mode in ("arm0", "both"):
        run_arm0_control(
            teacher_ckpt=Path(args.teacher_ckpt),
            total_steps=args.arm0_steps,
            lr_peak=args.arm0_lr_peak,
            lr_min=args.arm0_lr_min,
            trust_radius=args.trust_radius,
            use_compile=not args.no_compile,
            vram_cap_mb=args.vram_cap_mb,
            seed=args.seed,
            device=device,
            smoke=args.smoke,
            out_json=(PHASE_R_OUT_DIR / "smoke_phase_v_arm0.json") if args.smoke else ARM0_OUT_JSON,
            out_ckpt=(PHASE_R_OUT_DIR / "smoke_phase_v_arm0.pt") if args.smoke else ARM0_OUT_CKPT,
        )

    if args.mode in ("qat_1phase", "both"):
        run_qat_1phase_decider(
            epochs=args.epochs,
            max_steps=args.max_steps,
            trust_radius=args.trust_radius,
            ckpt_mode=args.ckpt_mode,
            use_compile=not args.no_compile,
            vram_cap_mb=args.vram_cap_mb,
            resume=args.resume,
            seed=args.seed,
            device=device,
            smoke=args.smoke,
            out_json=(PHASE_R_OUT_DIR / "smoke_phase_v_qat1p.json") if args.smoke else QAT1P_OUT_JSON,
            out_ckpt=(PHASE_R_OUT_DIR / "smoke_phase_v_qat1p.pt") if args.smoke else QAT1P_OUT_CKPT,
            resume_ckpt=(PHASE_R_OUT_DIR / "smoke_phase_v_qat1p_res.pt") if args.smoke else QAT1P_RESUME_CKPT,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
