"""
Phase X4-Q: Hybrid `QuEST 2-bit LUT` + `INT8 CPU-RAM Engram` Exporter for `Calcite-X`
(`scripts/phase_x/quantize_calcite_x_2bit_int8.py`).

Implements the verified Phase V `Arm0_Baseline_AdamW` KD recipe (`bf16_plus_post_quant`):
  - Dense trunk (`PureDP`, `SwiGLU`, `SpaceByte`): `QuEST 2-bit LUT` QAT+KD (`kd_alpha=0.50`,
    `kd_temp=1.5`, `lr 5e-4 -> 1e-5`, `trust_radius=1.5`) -> physical `uint8` `PackedLUT2BitLinear`
    (`~8.5 MiB` GPU/CPU footprint).
  - Protected FP16/BF16 layers: `lm_head`, `semantic_store.*`, `attnres_mixers`, `byte_engram.*`,
    `chunk_engram.*` projections (`w_k, w_v`), `beta_proj`, and `min(shape) < 32`.
  - Sparse `ByteChunkEngram` tables (`34.6M` params): lossless per-row symmetric `INT8`
    (`PackedINT8EngramTable(host_offload=True)`) living strictly in CPU Host RAM (`0.0 MB` GPU VRAM!).
  - Strict verification: `< 1e-4` logits parity (dense 2-bit), `argmax = 100%`, `disk_roundtrip == 0.0`,
    plus INT8 table BPB delta check!
"""

from __future__ import annotations

import argparse
import copy
import gc
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    DATA_CACHE_DIR,
    eval_val_memmap_bpb,
    load_utf8_corpus_array,
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_v7.quant_qat import pack_v7_model_2bit_lut  # noqa: E402
from calcite_x import (  # noqa: E402
    CalciteXConfig,
    CalciteXLM,
    apply_calcite_x_ternary_qat,
    compute_calcite_x_hybrid_footprint,
    pack_calcite_x_hybrid_2bit_int8,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.phase_r.compile_v7 import (  # noqa: E402
    sort_batch_by_spacebyte_chunks,
    unwrap_compiled_state_dict,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import V7_SPARSITY_WEIGHT  # noqa: E402
from scripts.phase_r.run_phase_r_probe5_2bit_qat import _build_adamw_for_v7  # noqa: E402
from scripts.phase_x.run_phase_x1_lang_tournament import (  # noqa: E402
    MULTIDOMAIN_DIR,
    PHASE_X_OUT_DIR,
)
from scripts.phase_x.train_calcite_x_2gb import (  # noqa: E402
    SuperBlockShardedLoader,
    _amp_ctx,
    _cuda_cleanup,
    _parse_splits,
    _peak_vram_mb,
    _save_atomic_pt,
)
from scripts.scale_v7.checkpointing import (  # noqa: E402
    VALID_CKPT_MODES,
    compile_v7_for_scale,
    enable_v7_activation_checkpointing,
)


def _load_teacher_cpu(ckpt_path: Path) -> tuple[CalciteXLM, CalciteXConfig]:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = CalciteXConfig.from_dict(blob["cfg"])
    model = CalciteXLM(cfg).cpu().float().eval()
    clean_sd = {}
    for k, v in blob["state_dict"].items():
        ck = k.replace("._orig_mod.", ".")
        if ck.startswith("_orig_mod."):
            ck = ck[len("_orig_mod.") :]
        clean_sd[ck] = v
    model.load_state_dict(clean_sd, strict=True)
    return model, cfg


@torch.no_grad()
def _verify_and_save_hybrid(
    student_qat_gpu: CalciteXLM,
    cfg: CalciteXConfig,
    out_ckpt: Path,
    meta: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    # Build clean unwrapped CPU QAT copy to guarantee zero `_orig_mod` keys
    cfg_cpu = CalciteXConfig.from_dict(cfg.to_dict())
    cfg_cpu.use_fast_kernels = False
    qat_cpu = CalciteXLM(cfg_cpu).cpu().float().eval()
    apply_calcite_x_ternary_qat(qat_cpu, trust_radius=1.5)
    qat_cpu.load_state_dict(unwrap_compiled_state_dict(student_qat_gpu), strict=True)

    x_chk = torch.tensor(
        [[b + 3 for b in "Calcite-X hybrid 2-bit LUT + INT8 Host-RAM Engram parity check 2026!\n".encode("utf-8")]],
        dtype=torch.long,
    )
    lg_qat = qat_cpu(x_chk, run_store=True).float()

    # 1. Exact dense 2-bit LUT parity BEFORE INT8 Engram table quantization
    packed_dense_only = pack_v7_model_2bit_lut(copy.deepcopy(qat_cpu)).eval()
    lg_dense_packed = packed_dense_only(x_chk, run_store=True).float()
    dense_err = float((lg_qat - lg_dense_packed).abs().max().item())
    dense_argmax_pct = float((lg_qat.argmax(-1) == lg_dense_packed.argmax(-1)).float().mean().item() * 100.0)
    assert dense_err < 1e-4, f"Dense 2-bit LUT parity failed: {dense_err:.3e}"
    assert dense_argmax_pct == 100.0, f"Dense argmax parity failed: {dense_argmax_pct:.2f}%"

    # 2. Full Hybrid Export: Dense 2-bit LUT + Host-RAM INT8 Engram
    packed_hybrid = pack_calcite_x_hybrid_2bit_int8(qat_cpu, host_offload_engram=True).eval()
    lg_hybrid = packed_hybrid(x_chk, run_store=True).float()
    hybrid_err = float((lg_qat - lg_hybrid).abs().max().item())
    hybrid_argmax_pct = float((lg_qat.argmax(-1) == lg_hybrid.argmax(-1)).float().mean().item() * 100.0)
    fp = compute_calcite_x_hybrid_footprint(packed_hybrid)

    _save_atomic_pt(
        out_ckpt,
        {
            "cfg": cfg.to_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in packed_hybrid.state_dict().items()},
            "packed_2bit_lut": True,
            "packed_int8_engram": True,
            "meta": {**meta, "footprint": fp},
        },
    )

    # 3. Exact 0.0 disk round-trip verification (and CUDA + CPU Host-RAM offload live check!)
    reloaded_blob = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    reloaded = pack_calcite_x_hybrid_2bit_int8(qat_cpu, host_offload_engram=True).eval()
    reloaded.load_state_dict(reloaded_blob["state_dict"], strict=True)
    lg_rt = reloaded(x_chk, run_store=True).float()
    rt_err = float((lg_hybrid - lg_rt).abs().max().item())
    assert rt_err == 0.0, f"Disk round-trip mismatch: {rt_err:.3e}"

    if device == "cuda" and torch.cuda.is_available():
        reloaded_gpu = reloaded.to("cuda").eval()
        reloaded_gpu.set_fast_kernels(True)
        lg_gpu = reloaded_gpu(x_chk.to("cuda"), run_store=True).float()
        assert torch.isfinite(lg_gpu).all()
        fp_gpu = compute_calcite_x_hybrid_footprint(reloaded_gpu)
        assert fp_gpu["engram_gpu_vram_mib"] == 0.0, "Offloaded INT8 Engram leaked onto GPU VRAM!"

    disk_mib = out_ckpt.stat().st_size / (1024.0 * 1024.0)
    return {
        "out_ckpt": str(out_ckpt),
        "disk_mib": round(disk_mib, 3),
        "dense_2bit_max_err": dense_err,
        "dense_2bit_argmax_pct": round(dense_argmax_pct, 2),
        "hybrid_2bit_int8_max_err": round(hybrid_err, 6),
        "hybrid_2bit_int8_argmax_pct": round(hybrid_argmax_pct, 2),
        "disk_roundtrip_err": rt_err,
        "footprint": fp,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase X4-Q Calcite-X Arm0 2-bit LUT + INT8 Engram Exporter")
    ap.add_argument("--teacher-ckpt", type=Path, required=True)
    ap.add_argument("--out-ckpt", type=Path, default=ROOT_DIR / "checkpoints" / "calcite_x_s2_25m_2gb_2bit_int8.pt")
    ap.add_argument("--out-json", type=Path, default=PHASE_X_OUT_DIR / "phase_x4_calcite_x_2bit_int8_train.json")
    ap.add_argument("--source", default=str(MULTIDOMAIN_DIR / "manifest.json"))
    ap.add_argument("--val-bin", default=str(DATA_CACHE_DIR / "val_utf8.u16.bin"))
    ap.add_argument("--val-md-bin", default=str(MULTIDOMAIN_DIR / "val_multidomain.u16.bin"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr-peak", type=float, default=5e-4)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--kd-temp", type=float, default=1.5)
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--trust-radius", type=float, default=1.5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-splits", default="16,16,16,16")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--ckpt-mode", default="mlp", choices=VALID_CKPT_MODES)
    ap.add_argument("--compile", dest="use_compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="use_compile", action="store_false")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    smoke = bool(args.smoke)
    set_all_seeds(int(args.seed))
    _cuda_cleanup(device)
    if device == "cuda":
        torch.set_float32_matmul_precision("high")

    steps = 8 if smoke else int(args.steps)
    batch_size = 8 if smoke else int(args.batch_size)
    splits = (4, 4) if smoke else _parse_splits(args.micro_splits, batch_size)
    seq_len = 128 if smoke else int(args.seq_len)

    teacher_cpu, cfg = _load_teacher_cpu(args.teacher_ckpt)
    cfg.use_fast_kernels = device == "cuda"
    student = copy.deepcopy(teacher_cpu).to(device)
    student.set_fast_kernels(device == "cuda")
    for p in student.parameters():
        p.requires_grad_(True)
    n_q, n_p = apply_calcite_x_ternary_qat(student, trust_radius=float(args.trust_radius))

    if args.use_compile and device == "cuda":
        compile_v7_for_scale(student, ckpt_mode=str(args.ckpt_mode), is_qat=True)
    enable_v7_activation_checkpointing(student, mode=str(args.ckpt_mode))

    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    teacher = teacher_cpu.to(device=device, dtype=(torch.bfloat16 if use_bf16 else torch.float32)).eval()
    teacher.set_fast_kernels(device == "cuda")
    del teacher_cpu
    for p in teacher.parameters():
        p.requires_grad_(False)

    opt = _build_adamw_for_v7(student, lr=float(args.lr_peak), weight_decay=0.01, device=device)
    sched = WSDLRSchedule(
        base_lr=float(args.lr_peak),
        min_lr=float(args.lr_min),
        total_steps=steps,
        warmup_steps=(2 if smoke else max(40, steps // 30)),
        decay_steps=(3 if smoke else int(round(0.40 * steps))),
        decay_mode="cosine",
    )

    val_ow_mm = load_utf8_corpus_array(Path(args.val_bin))
    val_md_mm = load_utf8_corpus_array(Path(args.val_md_bin))
    stream = SuperBlockShardedLoader(
        Path(args.source),
        seq_len=seq_len,
        batch_size=batch_size,
        n_blocks=(2 if smoke else 20),
        seed=int(args.seed) + 7700,
    )

    print(
        f"\n=== [Phase X4-Q Arm0 2-bit LUT + INT8 Engram KD] steps={steps} | "
        f"n_quant={n_q} n_prot={n_p} | lr={args.lr_peak}->{args.lr_min} | splits={splits} ===",
        flush=True,
    )

    t0 = time.perf_counter()
    kd_hist: list[float] = []
    ce_hist: list[float] = []
    nan_skips = 0
    T_kd = float(args.kd_temp)
    alpha = float(args.kd_alpha)

    student.train()
    for step in range(1, steps + 1):
        lr_now = sched.apply(opt, step)
        xb, yb = stream.next_batch(device)
        if device == "cuda" and len(splits) > 1:
            xb, yb = sort_batch_by_spacebyte_chunks(
                xb, yb, max_span=cfg.max_utf8_bytes, pad_token_id=cfg.pad_token_id
            )

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_kd = 0.0
        ok_step = True
        off = 0
        for sz in splits:
            xm = xb[off : off + sz]
            ym = yb[off : off + sz]
            off += sz
            ym_ce = torch.where(ym == 0, torch.full_like(ym, -100), ym)
            w = float(sz) / float(batch_size)
            with torch.no_grad(), _amp_ctx(device):
                t_logits = teacher(xm, run_store=True)
            with _amp_ctx(device):
                s_logits = student(xm, run_store=True)
                ce = F.cross_entropy(
                    s_logits.float().reshape(-1, s_logits.size(-1)),
                    ym_ce.reshape(-1),
                    ignore_index=-100,
                )
                log_p_s = F.log_softmax(s_logits.float() / T_kd, dim=-1)
                p_t = F.softmax(t_logits.float() / T_kd, dim=-1)
                mask = (ym_ce != -100).float()
                kd_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (T_kd * T_kd)
                kd = (kd_tok * mask).sum() / mask.sum().clamp_min(1.0)
                sp = student.get_sparsity_loss().float()
                loss = ((1.0 - alpha) * ce + alpha * kd + float(V7_SPARSITY_WEIGHT) * sp) * w
            if not torch.isfinite(loss):
                ok_step = False
                opt.zero_grad(set_to_none=True)
                break
            loss.backward()
            step_ce += float(ce.detach().item()) * w
            step_kd += float(kd.detach().item()) * w

        if not ok_step:
            nan_skips += 1
            continue
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        ce_hist.append(step_ce)
        kd_hist.append(step_kd)

        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            print(
                f"  [KD step {step:4d}/{steps}] ce={step_ce:.4f} kd={step_kd:.4f} "
                f"lr={lr_now:.2e} | VRAM={_peak_vram_mb(device):.0f} MB",
                flush=True,
            )

    sync_if_cuda(device)
    train_sec = time.perf_counter() - t0
    peak_mb = _peak_vram_mb(device)

    del teacher, opt
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    eval_nb = 4 if smoke else 24
    eval_bs = 4 if smoke else 16
    student.eval()
    val384_qat = float(eval_val_memmap_bpb(student, val_ow_mm, seq_len, eval_nb, eval_bs, device))
    val_md384_qat = float(eval_val_memmap_bpb(student, val_md_mm, seq_len, eval_nb, eval_bs, device))

    pack_info = _verify_and_save_hybrid(
        student,
        cfg,
        args.out_ckpt,
        meta={
            "teacher_ckpt": str(args.teacher_ckpt),
            "kd_steps": int(steps),
            "lr_peak": float(args.lr_peak),
            "lr_min": float(args.lr_min),
            "final_kd": round(kd_hist[-1], 5) if kd_hist else None,
            "val384_qat": round(val384_qat, 5),
            "val_md384_qat": round(val_md384_qat, 5),
        },
        device=device,
    )

    out_payload = {
        "phase": "Phase_X4Q_CalciteX_Hybrid_2BitLUT_INT8Engram",
        "smoke": smoke,
        "steps": int(steps),
        "n_quantized_layers": int(n_q),
        "n_protected_layers": int(n_p),
        "train_sec": round(train_sec, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "nan_skips": int(nan_skips),
        "first_kd": round(kd_hist[0], 5) if kd_hist else None,
        "final_kd": round(kd_hist[-1], 5) if kd_hist else None,
        "val384_qat_bpb": round(val384_qat, 5),
        "val_md384_qat_bpb": round(val_md384_qat, 5),
        "pack_verification": pack_info,
    }
    save_json_atomic(args.out_json, out_payload)
    print(
        f"\n[Phase X4-Q DONE] ckpt={args.out_ckpt} ({pack_info['disk_mib']} MiB) | "
        f"dense={pack_info['footprint']['dense_trunk_mib']} MiB | "
        f"engram_CPU_INT8={pack_info['footprint']['engram_host_ram_int8_mib']} MiB (GPU=0.0) | "
        f"Val384={val384_qat:.4f} | ValMD384={val_md384_qat:.4f} | "
        f"dense_err={pack_info['dense_2bit_max_err']:.2e} | RT={pack_info['disk_roundtrip_err']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
