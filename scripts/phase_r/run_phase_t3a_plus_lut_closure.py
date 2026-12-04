"""
Phase T3-A+ (`Calcite v7-Minimal`) — Closing the `+0.1345 BPB` `2-bit LUT` Quantization Gap
on Converged `S2_25M` (`53.3 B/param`) Weights (`scripts/phase_r/run_phase_t3a_plus_lut_closure.py`).

Zero-Cheat & Frozen-Dir Invariants:
  - `0`-byte diff in `calcite_v7/`, `scripts/muon_opt.py`, and all 6 frozen directories.
  - Pre-hook `norm_f` hidden-state alignment (`teacher.lm_head` vs `student.lm_head`) without
    modifying `CalciteV7LM.forward()`.
  - Length-sorted microbatching (`sort_batch_by_spacebyte_chunks`, WDDM-safe splits `(32, 16, 16)`,
    `peak_alloc_mb <= 5600 MB`) with exact `sz / B` gradient weighting.
  - Two-stage empirical discipline:
      1) `--mode screen`: 400-step paired A/B screening on bit-identical batches
         (`Arm0_Baseline_AdamW` vs `Arm1_AdamW_StrongKD_Hid` vs `Arm2_Muon_StrongKD_Hid`).
      2) `--mode closure`: 5,000-step WSD closure on the A/B winner (`163.8 MB` = `12.8%` pretrain),
         physical `uint8` `PackedLUT2BitLinear` export (`parity < 1e-4`, `argmax = 100%`,
         `roundtrip == 0.0`), full internal + external (`ARC-Easy`, `PIQA`, `LAMBADA`) + live
         `Phase S-Infer` (`GPU CUDA Graph` + `CPU AVX-512F`) evaluation, and strict promotion gate.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import shutil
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
    DATA_CACHE_DIR,
    ByteBPETokenizer,
    build_eval_bundles,
    ensure_phase_k_corpus,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_val_memmap_bpb,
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
    accelerate_v7_lut_model,
    apply_v7_ternary_qat,
    compute_v7_state_cache_kb,
    pack_v7_model_2bit_lut,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_q.run_phase_q_stage1_unified_core import _batch_digest  # noqa: E402
from scripts.phase_q.run_phase_q_stage3_tournament import _eval_long_context_safe  # noqa: E402
from scripts.phase_r.bench_phase_s_infer_speedup import (  # noqa: E402
    _make_byte_seq,
    _set_all_fast_kernels,
    _time_step_decode,
)
from scripts.phase_r.compile_v7 import sort_batch_by_spacebyte_chunks  # noqa: E402
from scripts.phase_r.eval_phase_t_external import (  # noqa: E402
    _load_external_tasks,
    eval_lambada,
    eval_mc_task,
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
    _probe_store_alive,
)
from scripts.phase_r.run_phase_t_posttrain_25m import _load_bf16_ckpt  # noqa: E402
from simvq_split.quant_lut import compute_2bit_lut_footprint  # noqa: E402

DEFAULT_TEACHER_CKPT = PHASE_R_OUT_DIR / "phase_t_s2_25m_ep2_bf16.pt"
DEFAULT_SCREEN_JSON = PHASE_R_OUT_DIR / "phase_t3a_plus_screening_400st.json"
DEFAULT_CLOSURE_JSON = PHASE_R_OUT_DIR / "phase_t3a_plus_5000st_closure.json"
DEFAULT_CANDIDATE_CKPT = PHASE_R_OUT_DIR / "phase_t3a_plus_s2_25m_2bit_lut.pt"
FLAGSHIP_LUT_CKPT = ROOT_DIR / "checkpoints" / "calcite_v7_s2_25m_ep2_2bit_lut.pt"

ARM_SPECS: dict[str, dict[str, Any]] = {
    "Arm0_Baseline_AdamW": {
        "opt": "adamw",
        "lr": 5.0e-4,
        "wd": 0.01,
        "kd_alpha": 0.50,
        "kd_temp": 1.5,
        "beta_hid": 0.0,
    },
    "Arm1_AdamW_StrongKD_Hid": {
        "opt": "adamw",
        "lr": 5.0e-4,
        "wd": 0.01,
        "kd_alpha": 0.80,
        "kd_temp": 1.5,
        "beta_hid": 0.50,
    },
    "Arm2_Muon_StrongKD_Hid": {
        "opt": "muon",
        "lr": 5.0e-4,
        "muon_lr_mult": 3.0,
        "wd": 0.01,
        "kd_alpha": 0.80,
        "kd_temp": 1.5,
        "beta_hid": 0.50,
    },
}


def _pack_and_verify_student(
    student: CalciteV7LM,
    cfg: CalciteV7Config,
    *,
    trust_radius: float,
    smoke: bool,
    save_path: Path,
    meta: dict[str, Any],
) -> tuple[CalciteV7LM, dict[str, Any]]:
    cfg_eval = copy.deepcopy(cfg)
    cfg_eval.store_max_entries = 16 if smoke else 512
    cpu_qat = CalciteV7LM(cfg_eval).cpu().float().eval()
    cpu_qat.set_fast_kernels(False)
    apply_v7_ternary_qat(cpu_qat, trust_radius=float(trust_radius))
    cpu_qat.load_state_dict(
        {k: v.detach().cpu().float() for k, v in student.state_dict().items()}, strict=True
    )
    packed_cpu = pack_v7_model_2bit_lut(cpu_qat).eval()
    footprint = compute_2bit_lut_footprint(packed_cpu)

    sample = "Calcite v7 T3-A+ 2-bit LUT parity: Привет мир! 東京 2026 [Vault Orion: 76NT9F6M]. " * 3
    xb_c = torch.tensor([[b + 3 for b in sample.encode("utf-8")[:128]]], dtype=torch.long)
    with torch.no_grad():
        lg_q = cpu_qat(xb_c).float()
        lg_p = packed_cpu(xb_c).float()
    lut_max_err = float((lg_q - lg_p).abs().max().item())
    lut_argmax = float((lg_q.argmax(-1) == lg_p.argmax(-1)).float().mean().item() * 100.0)
    assert lut_max_err < 1e-4, f"PackedLUT vs QAT mismatch: {lut_max_err:.3e}"
    assert lut_argmax == 100.0, f"PackedLUT argmax={lut_argmax:.2f}%"

    cfg_eval.use_fast_kernels = True
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = save_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "cfg": asdict(cfg_eval),
            "packed_2bit_lut": True,
            "state_dict": {k: v.detach().cpu() for k, v in packed_cpu.state_dict().items()},
            "meta": {
                **meta,
                "footprint": footprint,
                "lut_max_err": lut_max_err,
            },
        },
        tmp_p,
    )
    tmp_p.replace(save_path)

    re_blob = torch.load(save_path, map_location="cpu", weights_only=False)
    re_base = CalciteV7LM(cfg_eval).cpu().float().eval()
    re_base.set_fast_kernels(False)
    apply_v7_ternary_qat(re_base, trust_radius=float(trust_radius))
    re_packed = pack_v7_model_2bit_lut(re_base).eval()
    re_packed.load_state_dict(re_blob["state_dict"], strict=True)
    with torch.no_grad():
        lg_re = re_packed(xb_c).float()
    roundtrip_err = float((lg_p - lg_re).abs().max().item())
    assert roundtrip_err == 0.0, f"Disk roundtrip diff={roundtrip_err:.3e}"
    return packed_cpu, {
        "footprint": footprint,
        "lut_max_err": lut_max_err,
        "lut_argmax_pct": lut_argmax,
        "disk_roundtrip_err": roundtrip_err,
        "ckpt_bytes": int(save_path.stat().st_size),
        "cfg_eval": cfg_eval,
    }


def _run_kd_arm(
    arm_name: str,
    spec: dict[str, Any],
    *,
    teacher: CalciteV7LM,
    cfg: CalciteV7Config,
    train_mm: np.ndarray,
    val_mm: np.ndarray,
    eval_wins: Any,
    device: str,
    total_steps: int,
    seed: int,
    trust_radius: float,
    smoke: bool,
    save_ckpt: Path,
    eval_milestones: tuple[int, ...] = (),
    progress_json: Path | None = None,
) -> tuple[CalciteV7LM, dict[str, Any]]:
    set_all_seeds(int(seed))
    _cuda_cleanup()

    student = copy.deepcopy(teacher).to(device)
    for p in student.parameters():
        p.requires_grad_(True)
    n_q, n_p = apply_v7_ternary_qat(student, trust_radius=float(trust_radius))

    batch_size = 16 if smoke else 64
    seq_len = 512
    splits = (8, 8) if smoke else (32, 16, 16)
    warmup_steps = 2 if smoke else max(20, min(100, total_steps // 20))
    decay_steps = 2 if smoke else max(80, int(round(0.30 * total_steps)))
    lr_peak = float(spec["lr"])
    lr_min = lr_peak * 0.08
    kd_alpha = float(spec["kd_alpha"])
    kd_temp = float(spec["kd_temp"])
    beta_hid = float(spec["beta_hid"])

    if spec["opt"] == "muon":
        opt: Any = MuonAdamWHybrid(
            student,
            base_lr=lr_peak,
            muon_lr_mult=float(spec.get("muon_lr_mult", 3.0)),
            weight_decay=float(spec["wd"]),
            device=device,
            woodbury_lr_mult=1.0,
            protect_crystal=False,
            ns_schedule="polar4",
        )
        trainable_params = opt.trainable_params
    else:
        opt = _build_adamw_for_v7(student, lr=lr_peak, weight_decay=float(spec["wd"]), device=device)
        trainable_params = [p for p in student.parameters() if p.requires_grad]

    sched = WSDLRSchedule(
        base_lr=lr_peak,
        min_lr=lr_min,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    h_buf: dict[str, torch.Tensor] = {}

    def _hook_t(_mod, inp) -> None:
        h_buf["t"] = inp[0].detach()

    def _hook_s(_mod, inp) -> None:
        h_buf["s"] = inp[0]

    h_t_handle = teacher.lm_head.register_forward_pre_hook(_hook_t) if beta_hid > 0.0 else None
    h_s_handle = student.lm_head.register_forward_pre_hook(_hook_s) if beta_hid > 0.0 else None

    rng_data = np.random.default_rng(int(seed) + 7700)
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    print(
        f"\n=== [T3-A+ | {arm_name}] opt={spec['opt']} lr={lr_peak:.1e} kd_alpha={kd_alpha} "
        f"T={kd_temp} beta_hid={beta_hid} | steps={total_steps} | qat={n_q} fp16={n_p} ===",
        flush=True,
    )

    t0 = time.perf_counter()
    step1_digest = ""
    last_digest = ""
    ce_hist: dict[int, float] = {}
    kd_hist: dict[int, float] = {}
    hid_hist: dict[int, float] = {}
    milestone_val: dict[int, float] = {}

    try:
        for step in range(1, total_steps + 1):
            student.train()
            sched.apply(opt, step)
            xb_raw, yb_raw = sample_memmap_batch(train_mm, batch_size, seq_len, rng_data, device)
            if step == 1:
                step1_digest = _batch_digest(xb_raw)
            if step == total_steps:
                last_digest = _batch_digest(xb_raw)

            xb_f, yb_f = sort_batch_by_spacebyte_chunks(xb_raw, yb_raw)
            yb_f = torch.where(yb_f == 0, torch.full_like(yb_f, -100), yb_f)

            opt.zero_grad(set_to_none=True)
            ce_acc = 0.0
            kd_acc = 0.0
            hid_acc = 0.0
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
                    if beta_hid > 0.0:
                        hs_v = h_buf["s"].reshape(-1, h_buf["s"].size(-1))[valid_m].float()
                        ht_v = h_buf["t"].reshape(-1, h_buf["t"].size(-1))[valid_m].float()
                        hid = (1.0 - F.cosine_similarity(hs_v, ht_v, dim=-1)).mean() + 0.25 * F.mse_loss(
                            hs_v, ht_v
                        )
                    else:
                        hid = torch.zeros((), device=device, dtype=torch.float32)
                    loss = (
                        (1.0 - kd_alpha) * ce
                        + kd_alpha * kd
                        + beta_hid * hid
                        + V7_SPARSITY_WEIGHT * student.get_sparsity_loss()
                    ) * wt
                loss.backward()
                ce_acc += float(ce.detach().item()) * wt
                kd_acc += float(kd.detach().item()) * wt
                hid_acc += float(hid.detach().item()) * wt

            gn = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            assert torch.isfinite(gn).all(), f"Non-finite grad norm at {arm_name} step {step}"
            if step == 1 and smoke:
                dead_names = [
                    n
                    for n, p in student.named_parameters()
                    if p.requires_grad
                    and (p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max().item()) == 0.0)
                ]
                # Every quantized matrix & trunk layer must have live grads; only converged
                # clamped scalar store logits (`*_logit`) may sit on their clamp boundary.
                bad_dead = [n for n in dead_names if not n.endswith("_logit")]
                assert not bad_dead, f"Dead non-clamped grads in {arm_name}: {bad_dead}"
                if dead_names:
                    print(f"    [Smoke Grad Info] Clamped store scalars at boundary: {dead_names}", flush=True)
            opt.step()

            if step in (1, total_steps) or (step % max(1, total_steps // 5) == 0):
                ce_hist[step] = round(ce_acc, 4)
                kd_hist[step] = round(kd_acc, 4)
                hid_hist[step] = round(hid_acc, 4)
                print(
                    f"  [{arm_name} {step:4d}/{total_steps}] lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_acc:.4f} kd={kd_acc:.4f} hid={hid_acc:.4f} | "
                    f"ms/st={(time.perf_counter() - t0) * 1000.0 / step:.1f}",
                    flush=True,
                )

            if step in eval_milestones and step < total_steps:
                student.eval()
                v_m = float(
                    eval_val_memmap_bpb(
                        student, val_mm, seq_len, n_batches=(4 if smoke else 24), batch_size=(8 if smoke else 16), device=device
                    )
                )
                milestone_val[step] = round(v_m, 4)
                print(f"    [Milestone step {step}] QAT Val384 = {v_m:.4f} BPB", flush=True)
                if progress_json is not None:
                    save_json_atomic(
                        progress_json,
                        {
                            "status": "running",
                            "arm": arm_name,
                            "step": step,
                            "total_steps": total_steps,
                            "milestone_val_qat": milestone_val,
                            "elapsed_sec": round(time.perf_counter() - t0, 2),
                        },
                    )
    finally:
        if h_t_handle is not None:
            h_t_handle.remove()
        if h_s_handle is not None:
            h_s_handle.remove()

    sync_if_cuda(device)
    train_sec = time.perf_counter() - t0
    peak_mb = _check_vram_mb(f"T3APlus_{arm_name}")
    del opt
    student.eval()

    packed_cpu, pack_info = _pack_and_verify_student(
        student,
        cfg,
        trust_radius=trust_radius,
        smoke=smoke,
        save_path=save_ckpt,
        meta={
            "phase": "Phase_T3A_Plus_S2_25M_2Bit_LUT_Closure",
            "arm": arm_name,
            "spec": spec,
            "steps": total_steps,
            "step1_digest": step1_digest,
            "last_digest": last_digest,
        },
    )
    del student
    _cuda_cleanup()

    packed_dev = copy.deepcopy(packed_cpu).to(device).eval()
    _set_all_fast_kernels(packed_dev, device == "cuda")
    val_bpb = float(
        eval_val_memmap_bpb(
            packed_dev, val_mm, seq_len, n_batches=(4 if smoke else 24), batch_size=(8 if smoke else 16), device=device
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
        reuse_l_in_bpb=val_bpb,
    )
    store_diag = _probe_store_alive(packed_dev, val_mm, seq_len, device)
    del packed_dev
    _cuda_cleanup()

    summary: dict[str, Any] = {
        "arm": arm_name,
        "spec": spec,
        "steps": total_steps,
        "train_sec": round(train_sec, 2),
        "ms_per_step": round((train_sec * 1000.0) / float(max(1, total_steps)), 2),
        "peak_alloc_mb": peak_mb,
        "step1_digest": step1_digest,
        "last_digest": last_digest,
        "val_bpb_384": round(val_bpb, 4),
        "ow6_bpb": round(float(ow6["mean_openweb_bpb"]), 4),
        "ow6_mid_utf8_pct": float(ow6["max_mid_utf8_split_pct"]),
        "extrap": extrap,
        "store_diag": store_diag,
        "lut_max_err": pack_info["lut_max_err"],
        "lut_argmax_pct": pack_info["lut_argmax_pct"],
        "disk_roundtrip_err": pack_info["disk_roundtrip_err"],
        "ckpt_bytes": pack_info["ckpt_bytes"],
        "footprint": pack_info["footprint"],
        "ce_history": ce_hist,
        "kd_history": kd_hist,
        "hid_history": hid_hist,
        "milestone_val_qat": milestone_val,
    }
    l_ood_k = f"bpb_L{256 if smoke else 2048}"
    print(
        f"  [DONE {arm_name}] Val384={summary['val_bpb_384']:.4f} | OW6={summary['ow6_bpb']:.4f} | "
        f"{l_ood_k}={extrap[l_ood_k]:.4f} | ms/st={summary['ms_per_step']:.1f} | "
        f"VRAM={peak_mb:.1f} MB | err={pack_info['lut_max_err']:.2e}",
        flush=True,
    )
    return packed_cpu, summary


def _full_closure_eval_and_sinfer(
    packed_cpu: CalciteV7LM,
    val_mm: np.ndarray,
    *,
    device: str,
    smoke: bool,
) -> dict[str, Any]:
    """Runs Val512, L8K/L32K, external zero-shot (ARC-E, PIQA, LAMBADA), and Phase S-Infer speed."""
    _cuda_cleanup()
    m_dev = copy.deepcopy(packed_cpu).to(device).eval()
    _set_all_fast_kernels(m_dev, device == "cuda")

    # 2*sigma calibration via 4 disjoint Val384 batches / bootstrap over 24 batches
    val_512 = float(
        eval_val_memmap_bpb(
            m_dev, val_mm, 512, n_batches=(4 if smoke else 32), batch_size=(8 if smoke else 16), device=device
        )
    )
    lc = _eval_long_context_safe(
        m_dev,
        val_mm,
        device=device,
        lengths=(1024,) if smoke else (2048, 8192, 32768),
    )

    ext_res: dict[str, Any] = {}
    if not smoke:
        tasks = _load_external_tasks(None, seed=2026)
        for t_key, out_k in (("ARC-Easy", "arc_easy"), ("PIQA", "piqa")):
            hf_repo, split, n_tot, items = tasks[t_key]
            ext_res[out_k] = eval_mc_task(
                m_dev,
                items,
                task_name=t_key,
                hf_repo=hf_repo,
                split=split,
                n_total=n_tot,
                device=device,
                batch_size=24,
                run_store=True,
            )
        hf_repo, split, n_tot, lb_pairs = tasks["LAMBADA"]
        ext_res["lambada_openai"] = eval_lambada(
            m_dev, lb_pairs, hf_repo=hf_repo, split=split, n_total=n_tot, device=device, batch_size=24
        )

    # Live Phase S-Infer (GPU CUDA Graph + CPU AVX-512F t1)
    s_infer: dict[str, Any] = {
        "state_32k_kb": round(float(compute_v7_state_cache_kb(packed_cpu.cfg, 32768)), 2),
    }
    if device == "cuda":
        acc_gpu = accelerate_v7_lut_model(m_dev, backend="auto", fuse_swiglu=True, inplace=False)
        acc_gpu.set_fast_kernels(True)
        eng_gpu = CalciteV7StreamEngine(acc_gpu, use_cuda_graph=True)
        s_infer["gpu_cuda_graph_ring512"] = _time_step_decode(
            eng_gpu,
            _make_byte_seq(64 if smoke else 2400, torch.device("cuda")),
            _make_byte_seq(16 if smoke else 256, torch.device("cuda")),
            repeats=(1 if smoke else 3),
            warmup_bytes=(8 if smoke else 32),
            device_type="cuda",
        )
        eng_gpu.enable_cuda_graph(False)
        del acc_gpu, eng_gpu

    del m_dev
    _cuda_cleanup()

    orig_th = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        acc_cpu = accelerate_v7_lut_model(packed_cpu, backend="auto", fuse_swiglu=True, inplace=False)
        acc_cpu.set_fast_kernels(True)
        eng_cpu = CalciteV7StreamEngine(acc_cpu, use_cuda_graph=False)
        s_infer["cpu_avx512_t1_ring512"] = _time_step_decode(
            eng_cpu,
            _make_byte_seq(64 if smoke else 2400, torch.device("cpu")),
            _make_byte_seq(16 if smoke else 128, torch.device("cpu")),
            repeats=(1 if smoke else 2),
            warmup_bytes=(4 if smoke else 12),
            device_type="cpu",
        )
        del acc_cpu, eng_cpu
    finally:
        torch.set_num_threads(orig_th)

    return {
        "val_bpb_512": round(val_512, 4),
        "long_context": lc,
        "external": ext_res,
        "s_infer_live": s_infer,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase T3-A+ 2-bit LUT Closure over converged S2_25M.")
    p.add_argument("--mode", choices=("smoke", "screen", "closure", "all"), default="all")
    p.add_argument("--teacher-ckpt", type=Path, default=DEFAULT_TEACHER_CKPT)
    p.add_argument("--screen-steps", type=int, default=400)
    p.add_argument("--closure-steps", type=int, default=5000)
    p.add_argument("--winner-arm", type=str, default=None)
    p.add_argument("--trust-radius", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--screen-json", type=Path, default=DEFAULT_SCREEN_JSON)
    p.add_argument("--closure-json", type=Path, default=DEFAULT_CLOSURE_JSON)
    p.add_argument("--out-ckpt", type=Path, default=DEFAULT_CANDIDATE_CKPT)
    args = p.parse_args(argv)

    smoke = args.mode == "smoke"
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"

    train_bin, val_bin = ensure_phase_k_corpus(DATA_CACHE_DIR)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)
    tok = ByteBPETokenizer(merges=[])
    _, eval_wins, _, _, _ = build_eval_bundles(ROOT_DIR, tok, n_eval=(16 if smoke else 150), seq_len=512)

    teacher, cfg = _load_bf16_ckpt(Path(args.teacher_ckpt), device, store_max_entries=None)
    teacher.eval()
    for prm in teacher.parameters():
        prm.requires_grad_(False)

    winner_arm = args.winner_arm
    if args.mode in ("smoke", "screen", "all"):
        st_n = 6 if smoke else int(args.screen_steps)
        screen_rows: dict[str, Any] = {}
        digests: list[tuple[str, str]] = []
        last_packed_cpu: CalciteV7LM | None = None
        for arm_name, spec in ARM_SPECS.items():
            tmp_ckpt = PHASE_R_OUT_DIR / f"tmp_t3aplus_{arm_name}.pt"
            packed_arm, summ = _run_kd_arm(
                arm_name,
                spec,
                teacher=teacher,
                cfg=cfg,
                train_mm=train_mm,
                val_mm=val_mm,
                eval_wins=eval_wins,
                device=device,
                total_steps=st_n,
                seed=int(args.seed),
                trust_radius=float(args.trust_radius),
                smoke=smoke,
                save_ckpt=tmp_ckpt,
            )
            if smoke:
                last_packed_cpu = packed_arm
            else:
                del packed_arm
            if tmp_ckpt.is_file():
                tmp_ckpt.unlink()
            screen_rows[arm_name] = summ
            digests.append((summ["step1_digest"], summ["last_digest"]))

        assert len(set(digests)) == 1, f"Batch digest mismatch across screening arms: {digests}"
        winner_arm = min(
            screen_rows.keys(),
            key=lambda k: (float(screen_rows[k]["val_bpb_384"]), float(screen_rows[k]["ow6_bpb"])),
        )
        screen_out = {
            "phase": "Phase_T3A_Plus_Screening",
            "smoke": smoke,
            "steps": st_n,
            "all_bit_identical": True,
            "winner_arm": winner_arm,
            "arms": screen_rows,
        }
        if not smoke:
            save_json_atomic(Path(args.screen_json), screen_out)
        else:
            assert last_packed_cpu is not None
            smoke_full = _full_closure_eval_and_sinfer(last_packed_cpu, val_mm, device=device, smoke=True)
            print(
                f"  [Smoke FullEval+SInfer OK] Val512={smoke_full['val_bpb_512']} | "
                f"LC={smoke_full['long_context']} | "
                f"GPU_Bps={(smoke_full['s_infer_live'].get('gpu_cuda_graph_ring512') or {}).get('bytes_per_sec')} | "
                f"CPU_Bps={(smoke_full['s_infer_live'].get('cpu_avx512_t1_ring512') or {}).get('bytes_per_sec')}",
                flush=True,
            )
            del last_packed_cpu
        print(f"\n=== [T3-A+ Screening Winner] {winner_arm} (Val384={screen_rows[winner_arm]['val_bpb_384']}) ===", flush=True)
        if args.mode in ("smoke", "screen"):
            return 0

    if winner_arm is None:
        if Path(args.screen_json).is_file():
            winner_arm = json.loads(Path(args.screen_json).read_text(encoding="utf-8"))["winner_arm"]
        else:
            winner_arm = "Arm1_AdamW_StrongKD_Hid"
    assert winner_arm in ARM_SPECS, f"Unknown winner_arm={winner_arm}"

    cl_steps = int(args.closure_steps)
    milestones = tuple(m for m in (1000, 2500, 4000) if m < cl_steps)
    packed_cpu, summ = _run_kd_arm(
        winner_arm,
        ARM_SPECS[winner_arm],
        teacher=teacher,
        cfg=cfg,
        train_mm=train_mm,
        val_mm=val_mm,
        eval_wins=eval_wins,
        device=device,
        total_steps=cl_steps,
        seed=int(args.seed),
        trust_radius=float(args.trust_radius),
        smoke=False,
        save_ckpt=Path(args.out_ckpt),
        eval_milestones=milestones,
        progress_json=Path(args.closure_json),
    )

    del teacher
    _cuda_cleanup()
    full_eval = _full_closure_eval_and_sinfer(packed_cpu, val_mm, device=device, smoke=False)

    l32k_v = float(full_eval["long_context"].get("L_32768", {}).get("bpb", 99.0))
    arc_e = float(full_eval["external"]["arc_easy"]["acc_norm_pct"])
    piqa_v = float(full_eval["external"]["piqa"]["acc_norm_pct"])
    lmb_v = float(full_eval["external"]["lambada_openai"]["exact_match_pct"])

    promoted = bool(
        (float(summ["val_bpb_384"]) <= 1.485)
        and (float(summ["ow6_bpb"]) <= 1.9047)
        and (l32k_v <= 1.3080)
        and (arc_e >= 30.0)
        and (piqa_v >= 52.0)
        and (lmb_v >= 3.2)
        and (float(summ["lut_max_err"]) < 1e-4)
        and (float(summ["lut_argmax_pct"]) == 100.0)
        and (float(summ["ow6_mid_utf8_pct"]) == 0.0)
    )
    if promoted:
        tmp_prom = FLAGSHIP_LUT_CKPT.with_suffix(".pt.tmp")
        shutil.copy2(Path(args.out_ckpt), tmp_prom)
        tmp_prom.replace(FLAGSHIP_LUT_CKPT)
        print(f"  [PROMOTED] Updated flagship checkpoint {FLAGSHIP_LUT_CKPT}", flush=True)
    else:
        print(
            f"  [NOT PROMOTED] Kept candidate at {args.out_ckpt} "
            f"(Val384={summ['val_bpb_384']} vs gate<=1.485, OW6={summ['ow6_bpb']}, L32K={l32k_v})",
            flush=True,
        )

    closure_out = {
        "phase": "Phase_T3A_Plus_5000st_2Bit_LUT_Closure",
        "winner_arm": winner_arm,
        "promoted_to_flagship": promoted,
        "candidate_ckpt": str(args.out_ckpt),
        "flagship_ckpt": str(FLAGSHIP_LUT_CKPT),
        "baseline_t3a_2000st_ref": {
            "val_bpb_384": 1.5358,
            "ow6_bpb": 1.9047,
            "l32k_bpb": 1.3080,
            "arc_easy_pct": 30.47,
            "piqa_pct": 52.39,
            "lambada_exact_pct": 3.40,
        },
        "teacher_bf16_ref": {
            "val_bpb_384": 1.4013,
            "ow6_bpb": 1.6776,
            "l32k_bpb": 1.1816,
            "arc_easy_pct": 32.49,
            "piqa_pct": 53.65,
            "lambada_exact_pct": 3.60,
        },
        "summary": summ,
        **full_eval,
    }
    save_json_atomic(Path(args.closure_json), closure_out)
    print(f"\nSaved Phase T3-A+ closure -> {args.closure_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
