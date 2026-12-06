"""
Generalized Tier-Aware `Arm0_Baseline_AdamW` `2-Bit LUT` KD Exporter for `Calcite v7-Minimal`
(`scripts/scale_v7/quantize_scale_v7_arm0.py`).

Implements the verified Phase V Decision Gate (`bf16_plus_post_quant`) recipe:
- Pure `Arm0_Baseline_AdamW` KD (`kd_alpha=0.50`, `kd_temp=1.5`, `beta_hid=0.0`, `wd=0.01`,
  cosine WSD decay `lr_peak -> lr_min=1e-5`, `trust_radius=1.5`).
- Streams batches directly from any `ShardedByteStream` (single `.u16.bin` or multi-domain
  `manifest.json`) with exact resumable cursor state (`--resume-ckpt`, `--resume`).
- Memory-safe for `S3_85M` on `RTX 5060 8 GB` WDDM: frozen `BF16` teacher, selective
  `compile_v7_for_scale(..., compile_qat=True)`, activation checkpointing (`mlp`/`full`),
  configurable `--micro-splits`, `--probe-steps` VRAM/speed micro-probe, and strict
  `_pack_and_verify_student` parity (`< 1e-4`, `argmax = 100%`, `disk_roundtrip == 0.0`).
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    DATA_CACHE_DIR,
    ByteBPETokenizer,
    build_eval_bundles,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_val_memmap_bpb,
    load_utf8_corpus_array,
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
from scripts.phase_r.run_phase_r_probe1_delta_product import V7_SPARSITY_WEIGHT  # noqa: E402
from scripts.phase_r.run_phase_r_probe5_2bit_qat import _build_adamw_for_v7  # noqa: E402
from scripts.phase_r.run_phase_t0_pretrain_velocity import (  # noqa: E402
    _amp_ctx,
    _cfg_from_dict,
    _check_vram_mb,
    _cuda_cleanup,
    _probe_store_alive,
)
from scripts.phase_r.run_phase_t3a_plus_lut_closure import (  # noqa: E402
    _pack_and_verify_student,
)
from scripts.scale_v7.checkpointing import (  # noqa: E402
    VALID_CKPT_MODES,
    compile_v7_for_scale,
    enable_v7_activation_checkpointing,
)
from scripts.scale_v7.run_phase_v_qat_decider import (  # noqa: E402
    _make_unwrapped_cpu_qat,
    _save_atomic_pt,
)
from scripts.scale_v7.scale_configs import build_scale_v7_config  # noqa: E402
from scripts.scale_v7.sharded_stream import ShardedByteStream  # noqa: E402


def _parse_splits(splits_str: str, batch_size: int) -> tuple[int, ...]:
    if splits_str:
        parts = tuple(int(x.strip()) for x in splits_str.split(",") if x.strip())
        if sum(parts) != batch_size or any(p <= 0 for p in parts):
            raise ValueError(f"--micro-splits {parts} must sum to batch_size={batch_size}")
        return parts
    if batch_size <= 8:
        return (batch_size,)
    if batch_size % 8 == 0:
        return (8,) * (batch_size // 8)
    half = batch_size // 2
    return (half, batch_size - half)


def _load_bf16_teacher(ckpt_path: Path, device: str) -> tuple[CalciteV7LM, CalciteV7Config]:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = _cfg_from_dict(blob["cfg"])
    if device == "cpu":
        cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg).cpu().float().eval()
    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in blob["state_dict"].items():
        ck = k.replace("._orig_mod.", ".")
        if ck.startswith("_orig_mod."):
            ck = ck[len("_orig_mod.") :]
        clean_sd[ck] = v
    model.load_state_dict(clean_sd, strict=True)
    return model, cfg


def run_arm0_quantization(args: argparse.Namespace) -> dict[str, Any]:
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    smoke = bool(args.smoke)
    probe_steps = int(args.probe_steps)
    seed = int(args.seed)
    set_all_seeds(seed)
    _cuda_cleanup()

    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    seq_len = 64 if smoke else int(args.seq_len)
    batch_size = 8 if smoke else int(args.batch_size)
    splits = (4, 4) if smoke else _parse_splits(args.micro_splits, batch_size)
    eval_bs = 4 if smoke else int(args.eval_bs)
    if not smoke and (eval_bs <= 0 or (384 % eval_bs) != 0):
        raise ValueError(f"--eval-bs must divide 384, got {eval_bs}")
    eval_nb = 4 if smoke else (384 // eval_bs)

    if smoke and (args.teacher_ckpt is None or not Path(args.teacher_ckpt).is_file()):
        cfg = build_scale_v7_config("S2_25M", half_depth=False, use_semantic_store=True, smoke=True)
        if device == "cpu":
            cfg.use_fast_kernels = False
        teacher_cpu = CalciteV7LM(cfg).cpu().float().eval()
    else:
        assert args.teacher_ckpt is not None
        teacher_cpu, cfg = _load_bf16_teacher(Path(args.teacher_ckpt), device)

    student = copy.deepcopy(teacher_cpu).to(device)
    for p in student.parameters():
        p.requires_grad_(True)
    n_q, n_p = apply_v7_ternary_qat(student, trust_radius=float(args.trust_radius))

    # Keep frozen teacher in BF16 on CUDA to save ~171 MB VRAM on S3_85M
    teacher = teacher_cpu.to(device=device, dtype=(torch.bfloat16 if use_amp else torch.float32)).eval()
    del teacher_cpu
    for p in teacher.parameters():
        p.requires_grad_(False)

    stream = ShardedByteStream(
        args.source,
        seq_len=seq_len,
        global_batch_size=batch_size,
        rank=0,
        world_size=1,
        seed=seed + 7700,
    )

    eff_steps = (
        6
        if smoke
        else (probe_steps + 3 if probe_steps > 0 else int(args.steps))
    )
    warmup_steps = 2 if smoke else max(20, min(100, eff_steps // 20))
    decay_steps = 2 if smoke else max(80, int(round(0.30 * eff_steps)))
    kd_alpha = float(args.kd_alpha)
    kd_temp = float(args.kd_temp)
    lr_peak = float(args.lr_peak)
    lr_min = float(args.lr_min)

    start_step = 0
    resume_p = Path(args.resume_ckpt) if args.resume_ckpt else None
    resume_blob: dict[str, Any] | None = None
    if args.resume and resume_p is not None and resume_p.is_file() and probe_steps <= 0:
        resume_blob = torch.load(resume_p, map_location="cpu", weights_only=False)
        student.load_state_dict(resume_blob["state_dict"], strict=True)
        stream.load_state_dict(resume_blob["stream_state"])
        start_step = int(resume_blob["step"])
        print(f"  [Arm0 KD Resume] loaded step {start_step} from {resume_p}", flush=True)

    compile_info: dict[str, Any] = {}
    if args.use_compile and device == "cuda":
        compile_v7_for_scale(teacher, ckpt_mode="none", is_qat=False)
        compile_info = compile_v7_for_scale(
            student, ckpt_mode=args.ckpt_mode, is_qat=True, compile_qat=True
        )
    ckpt_info = enable_v7_activation_checkpointing(student, mode=args.ckpt_mode)

    opt = _build_adamw_for_v7(student, lr=lr_peak, weight_decay=float(args.weight_decay), device=device)
    if resume_blob is not None:
        opt.load_state_dict(resume_blob["opt_state_dict"])
        del resume_blob
    trainable_params = [p for p in student.parameters() if p.requires_grad]

    sched = WSDLRSchedule(
        base_lr=lr_peak,
        min_lr=lr_min,
        total_steps=eff_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    val_mm = load_utf8_corpus_array(Path(args.val_bin)) if Path(args.val_bin).is_file() else None
    val_md_mm = (
        load_utf8_corpus_array(Path(args.val_md_bin))
        if (args.val_md_bin and Path(args.val_md_bin).is_file())
        else None
    )

    milestones = () if (smoke or probe_steps > 0) else tuple(
        sorted({m for m in (500, 1000, 2000, eff_steps) if m <= eff_steps})
    )
    milestone_val: dict[int, float] = {}
    milestone_val_md: dict[int, float] = {}
    ce_hist: dict[int, float] = {}
    kd_hist: dict[int, float] = {}
    step1_digest = ""
    last_digest = ""

    print(
        f"\n=== [Phase W Arm0 2-bit LUT KD] d={cfg.d_model} | steps={start_step}->{eff_steps} "
        f"| lr={lr_peak:.1e}->{lr_min:.1e} | ckpt={args.ckpt_mode} splits={splits} "
        f"| qat={n_q} fp16={n_p} | probe={probe_steps} ===",
        flush=True,
    )

    t0 = time.perf_counter()
    t_steady = t0
    try:
        for step in range(start_step + 1, eff_steps + 1):
            if probe_steps > 0 and step == 4:
                if device == "cuda":
                    torch.cuda.synchronize()
                t_steady = time.perf_counter()

            student.train()
            sched.apply(opt, step)
            xb_raw, yb_raw = stream.next_batch(device=device)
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
            assert torch.isfinite(gn).all(), f"Non-finite grad norm at Arm0 KD step {step}"
            opt.step()

            if device == "cuda" and float(args.vram_cap_mb) > 0.0 and (
                step in (1, 5, 20, eff_steps) or step % 100 == 0
            ):
                peak_now = _check_vram_mb(f"Arm0_st{step}")
                if peak_now > float(args.vram_cap_mb):
                    if resume_p is not None and probe_steps <= 0:
                        _save_atomic_pt(
                            resume_p,
                            {
                                "step": step,
                                "state_dict": unwrap_compiled_state_dict(student),
                                "opt_state_dict": opt.state_dict(),
                                "stream_state": stream.state_dict(),
                            },
                        )
                    raise RuntimeError(
                        f"Arm0 KD WDDM VRAM guard triggered at step {step}: "
                        f"{peak_now:.1f} > {args.vram_cap_mb:.1f} MB"
                    )

            if (
                step == 1
                or step == eff_steps
                or (int(args.log_every) > 0 and step % int(args.log_every) == 0)
                or step in milestones
            ):
                ce_hist[step] = round(ce_acc, 4)
                kd_hist[step] = round(kd_acc, 4)
                cur_peak = (
                    float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
                    if device == "cuda"
                    else 0.0
                )
                print(
                    f"  [Arm0 step {step:5d}/{eff_steps}] ce={ce_acc:.4f} kd={kd_acc:.4f} "
                    f"lr={sched.lr_at(step):.2e} VRAM={cur_peak:.1f}MB "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

            if resume_p is not None and probe_steps <= 0 and int(args.save_every) > 0 and (
                step % int(args.save_every) == 0
            ):
                _save_atomic_pt(
                    resume_p,
                    {
                        "step": step,
                        "state_dict": unwrap_compiled_state_dict(student),
                        "opt_state_dict": opt.state_dict(),
                        "stream_state": stream.state_dict(),
                    },
                )

            if step in milestones:
                student.eval()
                if val_mm is not None:
                    milestone_val[step] = round(
                        float(eval_val_memmap_bpb(student, val_mm, seq_len, eval_nb, eval_bs, device)),
                        4,
                    )
                if val_md_mm is not None:
                    milestone_val_md[step] = round(
                        float(eval_val_memmap_bpb(student, val_md_mm, seq_len, eval_nb, eval_bs, device)),
                        4,
                    )
                print(
                    f"    [milestone step {step}] val384={milestone_val.get(step)} "
                    f"val_md384={milestone_val_md.get(step)}",
                    flush=True,
                )
                if args.out_json:
                    save_json_atomic(
                        Path(args.out_json),
                        {
                            "phase": "Phase_W_Arm0_2Bit_LUT_KD",
                            "in_progress": True,
                            "step": step,
                            "milestone_val_qat": milestone_val,
                            "milestone_val_md_qat": milestone_val_md,
                            "ce_history": ce_hist,
                            "kd_history": kd_hist,
                        },
                    )

        if device == "cuda":
            torch.cuda.synchronize()
        train_sec = time.perf_counter() - t0
        peak_mb = (
            round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1)
            if device == "cuda"
            else 0.0
        )

        if probe_steps > 0:
            steady_s = time.perf_counter() - t_steady
            ms_st = (steady_s * 1000.0) / float(max(1, probe_steps))
            probe_out = {
                "mode": "probe",
                "d_model": int(cfg.d_model),
                "ckpt_mode": str(args.ckpt_mode),
                "splits": list(splits),
                "probe_steps": probe_steps,
                "ms_per_step": round(ms_st, 2),
                "est_3000st_min": round((3000.0 * ms_st / 1000.0) / 60.0, 2),
                "peak_alloc_mb": peak_mb,
                "last_ce": round(ce_acc, 4),
                "last_kd": round(kd_acc, 4),
                "compile_info": compile_info,
                "ckpt_info": ckpt_info,
                "all_finite": True,
            }
            if args.out_json:
                save_json_atomic(Path(args.out_json), probe_out)
            print(
                f"[Arm0 Probe DONE] ckpt={args.ckpt_mode} splits={splits} | "
                f"{ms_st:.1f} ms/st (est 3K={probe_out['est_3000st_min']}m) | VRAM={peak_mb:.1f} MB",
                flush=True,
            )
            return probe_out

        # Unwrap, pack to physical uint8 2-bit LUT, and verify strict parity + disk roundtrip
        student_clean = _make_unwrapped_cpu_qat(student, cfg, float(args.trust_radius))
        out_ckpt = Path(args.out_ckpt)
        packed_cpu, pack_info = _pack_and_verify_student(
            student_clean,
            cfg,
            trust_radius=float(args.trust_radius),
            smoke=smoke,
            save_path=out_ckpt,
            meta={
                "phase": "Phase_W_Arm0_2Bit_LUT_KD",
                "teacher_ckpt": str(args.teacher_ckpt),
                "steps": eff_steps,
                "lr_peak": lr_peak,
                "lr_min": lr_min,
                "kd_alpha": kd_alpha,
                "kd_temp": kd_temp,
                "seed": seed,
            },
        )
        del student, student_clean, teacher, opt
        _cuda_cleanup()

        # Quick packed evaluation on Val384, ValMD384, OW6, extrap L2048, store_diag
        packed_dev = copy.deepcopy(packed_cpu).to(device).eval()
        val384 = (
            float(eval_val_memmap_bpb(packed_dev, val_mm, seq_len, eval_nb, eval_bs, device))
            if val_mm is not None
            else None
        )
        val_md384 = (
            float(eval_val_memmap_bpb(packed_dev, val_md_mm, seq_len, eval_nb, eval_bs, device))
            if val_md_mm is not None
            else None
        )

        ow6_res: dict[str, Any] | None = None
        extrap_res: dict[str, Any] | None = None
        store_diag: dict[str, Any] | None = None
        if not smoke and val_mm is not None:
            tok = ByteBPETokenizer(merges=[])
            _, eval_wins, _, _, _ = build_eval_bundles(ROOT_DIR, tok, n_eval=150, seq_len=seq_len)
            ow6_res = eval_openweb_6domains_any_byte_lm(
                packed_dev, eval_wins, device, batch_size=eval_bs
            )
            assert float(ow6_res["max_mid_utf8_split_pct"]) == 0.0
            extrap_res = eval_length_extrapolation_bpb(
                packed_dev,
                val_mm,
                device=device,
                l_in=seq_len,
                l_ood=2048,
                n_batches=8,
                batch_size_ood=4,
                reuse_l_in_bpb=val384,
            )
            store_diag = _probe_store_alive(packed_dev, val_mm, seq_len, device)

        del packed_dev, packed_cpu
        _cuda_cleanup()

        summary: dict[str, Any] = {
            "phase": "Phase_W_Arm0_2Bit_LUT_KD",
            "smoke": smoke,
            "d_model": int(cfg.d_model),
            "steps": eff_steps,
            "bytes_seen": int(eff_steps * batch_size * seq_len),
            "lr_peak": lr_peak,
            "lr_min": lr_min,
            "kd_alpha": kd_alpha,
            "kd_temp": kd_temp,
            "beta_hid": 0.0,
            "ckpt_mode": str(args.ckpt_mode),
            "splits": list(splits),
            "train_sec": round(train_sec, 2),
            "ms_per_step": round((train_sec * 1000.0) / float(max(1, eff_steps - start_step)), 2),
            "peak_alloc_mb": peak_mb,
            "step1_digest": step1_digest,
            "last_digest": last_digest,
            "val_bpb_384": round(val384, 4) if val384 is not None else None,
            "val_md_bpb_384": round(val_md384, 4) if val_md384 is not None else None,
            "ow6_bpb": round(float(ow6_res["mean_openweb_bpb"]), 4) if ow6_res else None,
            "ow6_regimes": (
                {k: round(float(v["byte_bpb"]), 4) for k, v in (ow6_res.get("regimes") or {}).items()}
                if ow6_res
                else None
            ),
            "ow6_mid_utf8_pct": float(ow6_res["max_mid_utf8_split_pct"]) if ow6_res else 0.0,
            "extrap": extrap_res,
            "store_diag": store_diag,
            "lut_max_err": pack_info["lut_max_err"],
            "lut_argmax_pct": pack_info["lut_argmax_pct"],
            "disk_roundtrip_err": pack_info["disk_roundtrip_err"],
            "ckpt_bytes": pack_info["ckpt_bytes"],
            "ckpt_mib": round(pack_info["ckpt_bytes"] / (1024.0 * 1024.0), 2),
            "footprint": pack_info["footprint"],
            "milestone_val_qat": milestone_val,
            "milestone_val_md_qat": milestone_val_md,
            "ce_history": ce_hist,
            "kd_history": kd_hist,
            "out_ckpt": str(out_ckpt),
        }
        if args.out_json:
            save_json_atomic(Path(args.out_json), summary)
        print(
            f"[Phase W Arm0 KD DONE] Val384={summary['val_bpb_384']} | ValMD={summary['val_md_bpb_384']} "
            f"| ckpt={summary['ckpt_mib']} MiB | err={pack_info['lut_max_err']:.2e} "
            f"| argmax={pack_info['lut_argmax_pct']:.1f}% | VRAM={peak_mb:.1f} MB",
            flush=True,
        )
        return summary
    finally:
        stream.close()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Tier-aware Phase W Arm0 2-bit LUT KD exporter.")
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--source", default=str(DATA_CACHE_DIR / "train_utf8.u16.bin"))
    ap.add_argument("--val-bin", default=str(DATA_CACHE_DIR / "val_utf8.u16.bin"))
    ap.add_argument("--val-md-bin", default="")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--probe-steps", type=int, default=0, help=">0 runs VRAM/speed micro-probe only.")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-splits", default="")
    ap.add_argument("--eval-bs", type=int, default=8)
    ap.add_argument("--ckpt-mode", default="mlp", choices=VALID_CKPT_MODES)
    ap.add_argument("--lr-peak", type=float, default=4.0e-4)
    ap.add_argument("--lr-min", type=float, default=1.0e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--kd-alpha", type=float, default=0.50)
    ap.add_argument("--kd-temp", type=float, default=1.50)
    ap.add_argument("--trust-radius", type=float, default=1.5)
    ap.add_argument("--vram-cap-mb", type=float, default=5500.0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--compile", dest="use_compile", action="store_true")
    ap.add_argument("--no-compile", dest="use_compile", action="store_false")
    ap.set_defaults(use_compile=True)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-ckpt", type=Path, default=DATA_CACHE_DIR / "phase_w_s3_85m_run" / "phase_w_s3_85m_2bit_lut.pt")
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_arm0_quantization(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
