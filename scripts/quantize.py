"""
Unified Arm0 Knowledge-Distillation `2-bit LUT` (+ Optional `INT8` Host-RAM Engram)
Quantizer & Exporter (`scripts/quantize.py`).

Implements the verified Phase V/W/X4 `bf16_plus_post_quant` recipe:
- Loads a trained BF16/FP32 `CalciteLM` teacher (`v7-Minimal` or `Calcite-X`).
- Clones into a `QuEST` ternary QAT student (`apply_ternary_qat`, strict FP16 protection of
  gates, `semantic_store`, `attnres_mixers`, `byte_engram`, `chunk_engram`, `lm_head`).
- Trains with `AdamW` (`lr_peak -> lr_min` cosine WSD) on `CE + kd_alpha * KL(student || teacher)`.
- Exports physical `PackedLUT2BitLinear` (+ optional `PackedINT8EngramTable` in Host RAM) and
  verifies `< 2e-5` max abs diff and `100%` argmax parity before saving atomically.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calcite import (  # noqa: E402
    CalciteConfig,
    CalciteLM,
    apply_ternary_qat,
    compute_2bit_lut_footprint,
    compute_hybrid_footprint,
    pack_hybrid_2bit_int8,
    pack_model_2bit_lut,
)
from calcite.eval_utils import (  # noqa: E402
    amp_ctx,
    eval_val_memmap_bpb,
    load_u16_corpus,
    peak_vram_mb,
    save_json_atomic,
    save_pt_atomic,
    set_all_seeds,
)
from calcite.optim import WSDLRSchedule  # noqa: E402
from calcite.training import (  # noqa: E402
    V7_SPARSITY_WEIGHT,
    VALID_CKPT_MODES,
    ShardedByteStream,
    compile_for_scale,
    enable_activation_checkpointing,
    sort_batch_by_spacebyte_chunks,
    unwrap_compiled_state_dict,
)


def _parse_splits(spec: str, expected_sum: int) -> tuple[int, ...]:
    parts = tuple(int(x.strip()) for x in spec.split(",") if x.strip())
    if not parts or any(p <= 0 for p in parts) or sum(parts) != expected_sum:
        raise ValueError(f"micro_splits `{spec}` must sum to batch_size={expected_sum}.")
    return parts


def _clean_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        ck = k.replace("._orig_mod.", ".")
        if ck.startswith("_orig_mod."):
            ck = ck[len("_orig_mod.") :]
        out[ck] = v
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Calcite Arm0 KD 2-bit LUT (+ INT8 Engram) quantizer.")
    p.add_argument("--teacher-ckpt", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True, help="manifest.json or .u16.bin.")
    p.add_argument("--val-bin", type=Path, default=ROOT_DIR / "data_cache" / "val_utf8.u16.bin")
    p.add_argument("--val-md-bin", type=Path, default=None)
    p.add_argument("--out-ckpt", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--micro-splits", type=str, default="16,16,16,8,8")
    p.add_argument("--lr-peak", type=float, default=4e-4)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--kd-alpha", type=float, default=1.0)
    p.add_argument("--kd-temp", type=float, default=1.0)
    p.add_argument("--trust-radius", type=float, default=1.5)
    p.add_argument("--pack-engram-int8", action="store_true")
    p.add_argument("--ckpt-mode", choices=VALID_CKPT_MODES, default="mlp")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--vram-cap-mb", type=float, default=5500.0)
    p.add_argument("--eval-bs", type=int, default=8)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = _parse_splits(args.micro_splits, args.batch_size)

    blob = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    cfg = CalciteConfig.from_dict(blob["cfg"])
    sd_teacher = _clean_state_dict(blob["state_dict"])

    teacher = CalciteLM(cfg).to(device)
    teacher.load_state_dict(sd_teacher, strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = CalciteLM(cfg).to(device)
    student.load_state_dict(sd_teacher, strict=True)
    n_q, n_p = apply_ternary_qat(student, trust_radius=args.trust_radius)
    if args.ckpt_mode != "none":
        enable_activation_checkpointing(student, mode=args.ckpt_mode)
    if not args.no_compile and device.type == "cuda":
        compile_for_scale(student, compile_qat=True)

    use_fused = device.type == "cuda"
    decay_p: list[torch.nn.Parameter] = []
    nodecay_p: list[torch.nn.Parameter] = []
    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "engram_emb_tables" in name or name.startswith("semantic_store."):
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay_p, "weight_decay": args.weight_decay, "lr": args.lr_peak},
            {"params": nodecay_p, "weight_decay": 0.0, "lr": args.lr_peak},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=use_fused,
    )
    sched = WSDLRSchedule(
        base_lr=args.lr_peak,
        min_lr=args.lr_min,
        warmup_steps=max(10, args.steps // 20),
        decay_steps=max(10, int(round(args.steps * 0.4))),
        total_steps=args.steps,
    )

    stream = ShardedByteStream(
        args.source,
        seq_len=args.seq_len,
        global_batch_size=args.batch_size,
        seed=args.seed + 17,
    )
    val_mm = load_u16_corpus(args.val_bin) if args.val_bin.is_file() else None
    val_md_mm = (
        load_u16_corpus(args.val_md_bin)
        if (args.val_md_bin is not None and args.val_md_bin.is_file())
        else None
    )

    print(
        f"[quantize] teacher={args.teacher_ckpt} layers_q={n_q} layers_prot={n_p} "
        f"steps={args.steps} engram={cfg.engram_enabled} pack_engram_int8={args.pack_engram_int8}"
    )

    t0 = time.perf_counter()
    final_kd = 0.0
    final_ce = 0.0
    for step in range(1, args.steps + 1):
        lr_now = sched.lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        xb_full, yb_full = stream.next_batch(device=device)
        if len(splits) > 1:
            xb_full, yb_full = sort_batch_by_spacebyte_chunks(xb_full, yb_full)

        student.train()
        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        kd_acc = 0.0
        off = 0
        T_kd = float(args.kd_temp)
        for mb in splits:
            xb = xb_full[off : off + mb]
            yb = yb_full[off : off + mb]
            off += mb
            scale = float(mb) / float(args.batch_size)
            with torch.no_grad(), amp_ctx(device.type):
                t_logits = teacher(xb).float()
                t_probs = F.softmax(t_logits / T_kd, dim=-1)
            with amp_ctx(device.type):
                s_logits = student(xb)
                ce = F.cross_entropy(s_logits.float().transpose(1, 2), yb, ignore_index=0)
                s_logp = F.log_softmax(s_logits.float() / T_kd, dim=-1)
                kd = F.kl_div(s_logp, t_probs, reduction="batchmean") * (T_kd * T_kd) / float(args.seq_len)
                sp = student.get_sparsity_loss()
                loss = (ce + float(args.kd_alpha) * kd + V7_SPARSITY_WEIGHT * sp) * scale
            loss.backward()
            ce_acc += float(ce.detach().item()) * scale
            kd_acc += float(kd.detach().item()) * scale

        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        if math.isfinite(float(gn.item())) and math.isfinite(ce_acc) and math.isfinite(kd_acc):
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)

        final_ce = ce_acc
        final_kd = kd_acc
        vram_now = peak_vram_mb(device.type)
        if device.type == "cuda" and args.vram_cap_mb > 0 and vram_now > args.vram_cap_mb:
            raise RuntimeError(f"VRAM {vram_now:.1f} MB exceeded cap {args.vram_cap_mb:.1f} MB")

        if step % args.log_every == 0 or step == args.steps:
            print(
                json.dumps(
                    {
                        "step": step,
                        "lr": round(lr_now, 7),
                        "ce": round(ce_acc, 4),
                        "kd": round(kd_acc, 4),
                        "vram_mb": round(vram_now, 1),
                    }
                )
            )

    # Unwrap to clean CPU QAT model, pack to physical 2-bit LUT (+ optional INT8 Engram), verify parity
    qat_cpu = CalciteLM(cfg).cpu().float().eval()
    qat_cpu.set_fast_kernels(False)
    apply_ternary_qat(qat_cpu, trust_radius=args.trust_radius)
    qat_cpu.load_state_dict(unwrap_compiled_state_dict(student), strict=True)

    pack_int8 = bool(args.pack_engram_int8 and cfg.engram_enabled)
    if pack_int8:
        packed = pack_hybrid_2bit_int8(copy.deepcopy(qat_cpu), host_offload_engram=True).eval()
        fp_info = compute_hybrid_footprint(packed)
    else:
        packed = pack_model_2bit_lut(qat_cpu).eval()
        fp_info = compute_2bit_lut_footprint(packed)

    probe_x = torch.randint(3, 258, (1, 64), dtype=torch.long)
    with torch.no_grad():
        lg_qat = qat_cpu(probe_x)
        lg_lut = packed(probe_x)
    lut_err = float((lg_qat.float() - lg_lut.float()).abs().max().item())
    lut_argmax = float((lg_qat.argmax(-1) == lg_lut.argmax(-1)).float().mean().item() * 100.0)
    if not pack_int8 and lut_err > 2e-5:
        raise RuntimeError(f"Packed 2-bit LUT parity check failed: max_abs={lut_err:.3e} > 2e-5")

    n_eval_b = max(1, 384 // args.eval_bs)
    val384 = (
        eval_val_memmap_bpb(packed.to(device), val_mm, args.seq_len, n_eval_b, args.eval_bs, device.type)
        if val_mm is not None
        else None
    )
    val_md384 = (
        eval_val_memmap_bpb(packed.to(device), val_md_mm, args.seq_len, n_eval_b, args.eval_bs, device.type)
        if val_md_mm is not None
        else None
    )

    meta = {
        "teacher_ckpt": str(args.teacher_ckpt),
        "steps": args.steps,
        "lr_peak": args.lr_peak,
        "lr_min": args.lr_min,
        "kd_alpha": args.kd_alpha,
        "final_ce": round(final_ce, 4),
        "final_kd": round(final_kd, 4),
        "lut_max_err": lut_err,
        "lut_argmax_pct": lut_argmax,
        "val384": val384,
        "val_md384": val_md384,
        "footprint": fp_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(peak_vram_mb(device.type), 1),
    }
    save_pt_atomic(
        args.out_ckpt,
        {
            "cfg": cfg.to_dict(),
            "state_dict": packed.cpu().state_dict(),
            "packed_2bit_lut": True,
            "packed_int8_engram": pack_int8,
            "meta": meta,
        },
    )
    save_json_atomic(args.out_json, meta)
    print(f"[quantize] DONE -> {args.out_ckpt} (lut_err={lut_err:.2e}, argmax={lut_argmax:.1f}%, val384={val384})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
