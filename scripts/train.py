"""
Unified Calcite Scale Training Runner (`scripts/train.py`).

Supports single-GPU and multi-GPU `torchrun` DDP with:
- Whole-matrix ZeRO-1 `DistributedMuonWrapper` + `MuonAdamWHybrid` (`polar4`).
- `O(1)`-RAM Feistel `ShardedByteStream` over `.u16.bin` or `manifest.json`.
- Both `Calcite v7-Minimal` (default) and `Calcite-X` (`--engram`, optional Host-RAM offload at export).
- Generalized even-depth `G-Stack` (`L/2 -> L` at `--stack-frac`) + `WSD` cosine decay.
- Selective activation checkpointing (`mlp`/`full`), length-sorted microbatching, WDDM VRAM cap,
  and portable `--resume` across world sizes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calcite import (  # noqa: E402
    SCALE_TIER_SPECS,
    VALID_SCALE_TIERS,
    CalciteConfig,
    CalciteLM,
    apply_ternary_qat,
    build_tier_config,
    grow_gstack_half_to_full,
)
from calcite.eval_utils import (  # noqa: E402
    amp_ctx,
    cuda_cleanup,
    eval_val_memmap_bpb,
    load_u16_corpus,
    peak_vram_mb,
    sample_memmap_batch,
    save_json_atomic,
    save_pt_atomic,
    set_all_seeds,
)
from calcite.optim import apply_lrs, compute_wsd_lrs, make_optimizer  # noqa: E402
from calcite.training import (  # noqa: E402
    V7_SPARSITY_WEIGHT,
    VALID_CKPT_MODES,
    DistContext,
    DistributedMuonWrapper,
    ShardedByteStream,
    cleanup_distributed,
    compile_for_scale,
    enable_activation_checkpointing,
    init_distributed,
    sort_batch_by_spacebyte_chunks,
    sync_any_nonfinite,
    unwrap_compiled_state_dict,
    unwrap_model,
    wrap_ddp,
)


def _parse_splits(spec: str, expected_sum: int) -> tuple[int, ...]:
    parts = tuple(int(x.strip()) for x in spec.split(",") if x.strip())
    if not parts or any(p <= 0 for p in parts) or sum(parts) != expected_sum:
        raise ValueError(
            f"micro_splits `{spec}` must be positive ints summing to local batch {expected_sum}."
        )
    return parts


def _build_model_and_opt(
    cfg: CalciteConfig,
    *,
    device: torch.device,
    base_lr: float,
    weight_decay: float,
    muon_lr_mult: float,
    engram_lr_mult: float | None,
    quant_mode: str,
    trust_radius: float,
    ckpt_mode: str,
    use_compile: bool,
    ctx: DistContext,
) -> tuple[torch.nn.Module, DistributedMuonWrapper]:
    model = CalciteLM(cfg).to(device)
    if quant_mode == "qat_1phase":
        apply_ternary_qat(model, trust_radius=trust_radius)
    if ckpt_mode != "none":
        enable_activation_checkpointing(model, mode=ckpt_mode)
    if use_compile and device.type == "cuda":
        compile_for_scale(model, compile_qat=(quant_mode == "qat_1phase"))
    wrapped = wrap_ddp(model, ctx)
    raw = unwrap_model(wrapped)
    base_opt = make_optimizer(
        raw,
        base_lr=base_lr,
        device=device.type,
        with_store_group=cfg.use_semantic_store,
        weight_decay=weight_decay,
        muon_lr_mult=muon_lr_mult,
        engram_lr_mult=(engram_lr_mult if cfg.engram_enabled else None),
    )
    opt = DistributedMuonWrapper(base_opt, ctx)
    return wrapped, opt


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified Calcite scale pretraining (v7-Minimal & Calcite-X).")
    p.add_argument("--tier", choices=VALID_SCALE_TIERS, default="S2_25M")
    p.add_argument("--source", type=Path, required=True, help="Path to manifest.json or .u16.bin.")
    p.add_argument("--val-bin", type=Path, default=ROOT_DIR / "data_cache" / "val_utf8.u16.bin")
    p.add_argument("--val-md-bin", type=Path, default=None)
    p.add_argument("--save-dir", type=Path, required=True)
    p.add_argument("--engram", action="store_true", help="Enable Calcite-X ByteChunkEngram tables.")
    p.add_argument("--engram-lr-mult", type=float, default=5.0)
    p.add_argument("--engram-table-scale", type=float, default=2.0)
    p.add_argument("--store-cap", type=int, default=512)
    p.add_argument("--no-store", action="store_true")
    p.add_argument("--quant-mode", choices=("none", "qat_1phase"), default="none")
    p.add_argument("--trust-radius", type=float, default=1.5)
    p.add_argument("--global-bs", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--micro-splits", type=str, default=None)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--gstack", action="store_true")
    p.add_argument("--stack-frac", type=float, default=0.25)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--rewarm-steps", type=int, default=300)
    p.add_argument("--decay-frac", type=float, default=0.15)
    p.add_argument("--base-lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--store-lr-mult", type=float, default=2.0)
    p.add_argument("--ckpt-mode", choices=VALID_CKPT_MODES, default="mlp")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--vram-cap-mb", type=float, default=5500.0)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-bs", type=int, default=8)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force-cpu", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    ctx = init_distributed(force_cpu=args.force_cpu)
    try:
        set_all_seeds(args.seed + ctx.rank)
        spec = SCALE_TIER_SPECS[args.tier]
        base_lr = float(args.base_lr if args.base_lr is not None else spec["base_lr"])
        min_lr = float(args.min_lr if args.min_lr is not None else spec["min_lr"])
        wd = float(args.weight_decay if args.weight_decay is not None else spec["weight_decay"])
        muon_mult = float(spec["muon_lr_mult"])

        if args.global_bs % ctx.world_size != 0:
            raise ValueError(
                f"global_bs={args.global_bs} must be divisible by world_size={ctx.world_size}."
            )
        local_bs = args.global_bs // ctx.world_size
        if args.micro_splits:
            splits = _parse_splits(args.micro_splits, local_bs)
        elif ctx.world_size == 1 and sum(spec["default_splits"]) == local_bs:
            splits = tuple(int(x) for x in spec["default_splits"])
        else:
            splits = (local_bs,)

        stream = ShardedByteStream(
            args.source,
            seq_len=args.seq_len,
            global_batch_size=args.global_bs,
            rank=ctx.rank,
            world_size=ctx.world_size,
            seed=args.seed,
        )
        ep1_steps = max(1, int(stream.total_tokens // (args.global_bs * args.seq_len)))
        total_steps = (
            int(args.max_steps)
            if args.max_steps > 0
            else max(1, int(round(ep1_steps * float(args.epochs))))
        )
        stack_step = (
            max(1, int(round(total_steps * float(args.stack_frac)))) if args.gstack else 0
        )
        decay_start = max(
            stack_step + args.rewarm_steps,
            int(round(total_steps * (1.0 - float(args.decay_frac)))),
        )

        val_mm = load_u16_corpus(args.val_bin) if args.val_bin.is_file() else None
        val_md_mm = (
            load_u16_corpus(args.val_md_bin)
            if (args.val_md_bin is not None and args.val_md_bin.is_file())
            else None
        )

        # Initial config & optional resume
        stage = "half" if (args.gstack and stack_step > 0) else "full"
        start_step = 0
        nan_skips = 0
        gstack_meta: dict[str, Any] = {}
        resume_blob = None
        if args.resume is not None and args.resume.is_file():
            resume_blob = torch.load(args.resume, map_location="cpu", weights_only=False)
            stage = str(resume_blob.get("stage", "full"))
            start_step = int(resume_blob.get("step", 0))
            nan_skips = int(resume_blob.get("nan_skips", 0))
            gstack_meta = dict(resume_blob.get("gstack_meta") or {})
            cfg = CalciteConfig.from_dict(resume_blob["cfg"])
            if "stream_state" in resume_blob:
                stream.load_state_dict(resume_blob["stream_state"])
        else:
            cfg = build_tier_config(
                args.tier,
                half_depth=(stage == "half"),
                use_semantic_store=(False if stage == "half" else (not args.no_store)),
                store_max_entries=args.store_cap,
                engram_enabled=args.engram,
                engram_table_scale=args.engram_table_scale,
                smoke=args.smoke,
            )

        args.save_dir.mkdir(parents=True, exist_ok=True)
        model, opt = _build_model_and_opt(
            cfg,
            device=ctx.device,
            base_lr=base_lr,
            weight_decay=wd,
            muon_lr_mult=muon_mult,
            engram_lr_mult=(args.engram_lr_mult if args.engram else None),
            quant_mode=args.quant_mode,
            trust_radius=args.trust_radius,
            ckpt_mode=args.ckpt_mode,
            use_compile=(not args.no_compile),
            ctx=ctx,
        )
        if resume_blob is not None:
            unwrap_model(model).load_state_dict(resume_blob["state_dict"], strict=True)
            if "opt_state_dict" in resume_blob:
                opt.load_state_dict(resume_blob["opt_state_dict"])

        raw_m = unwrap_model(model)
        if ctx.is_master:
            print(
                f"[train] tier={args.tier} stage={stage} engram={cfg.engram_enabled} "
                f"params={raw_m.count_params_breakdown()} total_steps={total_steps} "
                f"stack_step={stack_step} splits={splits} world={ctx.world_size}"
            )

        history: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        t_win = t0
        win_steps = 0

        for step in range(start_step + 1, total_steps + 1):
            # G-Stack transition half -> full
            if args.gstack and stage == "half" and step == stack_step + 1:
                pre_ce = None
                if ctx.is_master and val_mm is not None:
                    rng_p = __import__("numpy").random.default_rng(101)
                    xb_p, yb_p = sample_memmap_batch(val_mm, min(8, local_bs), args.seq_len, rng_p, ctx.device.type)
                    with torch.no_grad(), amp_ctx(ctx.device.type):
                        pre_ce = float(F.cross_entropy(unwrap_model(model)(xb_p).float().transpose(1, 2), yb_p, ignore_index=0).item())
                sd_half = unwrap_compiled_state_dict(unwrap_model(model))
                cfg_full = build_tier_config(
                    args.tier,
                    half_depth=False,
                    use_semantic_store=(not args.no_store),
                    store_max_entries=args.store_cap,
                    engram_enabled=args.engram,
                    engram_table_scale=args.engram_table_scale,
                    smoke=args.smoke,
                )
                sd_full = grow_gstack_half_to_full(sd_half, cfg_full, upper_out_scale=0.5)
                del model, opt
                cuda_cleanup()
                cfg = cfg_full
                stage = "full"
                model, opt = _build_model_and_opt(
                    cfg,
                    device=ctx.device,
                    base_lr=base_lr,
                    weight_decay=wd,
                    muon_lr_mult=muon_mult,
                    engram_lr_mult=(args.engram_lr_mult if args.engram else None),
                    quant_mode=args.quant_mode,
                    trust_radius=args.trust_radius,
                    ckpt_mode=args.ckpt_mode,
                    use_compile=(not args.no_compile),
                    ctx=ctx,
                )
                unwrap_model(model).load_state_dict(sd_full, strict=True)
                if ctx.is_master and val_mm is not None and pre_ce is not None:
                    rng_p = __import__("numpy").random.default_rng(101)
                    xb_p, yb_p = sample_memmap_batch(val_mm, min(8, local_bs), args.seq_len, rng_p, ctx.device.type)
                    with torch.no_grad(), amp_ctx(ctx.device.type):
                        post_ce = float(F.cross_entropy(unwrap_model(model)(xb_p).float().transpose(1, 2), yb_p, ignore_index=0).item())
                    gstack_meta = {
                        "stack_step": stack_step,
                        "pre_val_ce": round(pre_ce, 4),
                        "post_val_ce": round(post_ce, 4),
                        "jump_ce": round(post_ce - pre_ce, 4),
                    }
                    print(f"[gstack] {cfg.n_layers // 2}L->{cfg.n_layers}L @ step {step}: jump_ce={gstack_meta['jump_ce']:+.4f}")

            eff_lr, store_mult, _ = compute_wsd_lrs(
                step,
                total_steps=total_steps,
                stack_step=stack_step,
                ep1_steps=ep1_steps,
                warmup_steps=args.warmup_steps,
                decay_start_step=decay_start,
                rewarm_steps=args.rewarm_steps,
                base_lr=base_lr,
                min_lr=min_lr,
                store_lr_mult_peak=args.store_lr_mult,
            )
            apply_lrs(opt.opt, eff_lr, store_mult)

            xb_full, yb_full = stream.next_batch(device=ctx.device)
            if len(splits) > 1:
                xb_full, yb_full = sort_batch_by_spacebyte_chunks(xb_full, yb_full)

            model.train()
            opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            offset = 0
            raw_m = unwrap_model(model)
            for s_i, mb in enumerate(splits):
                xb = xb_full[offset : offset + mb]
                yb = yb_full[offset : offset + mb]
                offset += mb
                scale = float(mb) / float(local_bs)
                sync_ctx = (
                    model.no_sync()
                    if (ctx.world_size > 1 and s_i + 1 < len(splits) and hasattr(model, "no_sync"))
                    else amp_ctx("cpu", enabled=False)
                )
                with sync_ctx:
                    with amp_ctx(ctx.device.type):
                        logits = model(xb)
                        ce = F.cross_entropy(logits.float().transpose(1, 2), yb, ignore_index=0)
                        sp = raw_m.get_sparsity_loss()
                        loss = (ce + V7_SPARSITY_WEIGHT * sp) * scale
                    loss.backward()
                loss_acc += float(ce.detach().item()) * scale

            gn = torch.nn.utils.clip_grad_norm_(raw_m.parameters(), 1.0)
            bad_grad = not math.isfinite(float(gn.item())) or not math.isfinite(loss_acc)
            if sync_any_nonfinite(bad_grad, ctx):
                nan_skips += 1
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()

            win_steps += 1
            vram_now = peak_vram_mb(ctx.device.type)
            if ctx.device.type == "cuda" and args.vram_cap_mb > 0 and vram_now > args.vram_cap_mb:
                raise RuntimeError(
                    f"Peak VRAM {vram_now:.1f} MB exceeded WDDM cap {args.vram_cap_mb:.1f} MB at step {step}!"
                )

            need_log = (step % args.log_every == 0) or (step == total_steps)
            need_eval = (args.eval_every > 0 and step % args.eval_every == 0) or (step == total_steps)
            if ctx.is_master and (need_log or need_eval):
                ms_st = ((time.perf_counter() - t_win) / max(1, win_steps)) * 1000.0
                t_win = time.perf_counter()
                win_steps = 0
                rec: dict[str, Any] = {
                    "step": step,
                    "stage": stage,
                    "bytes_seen": step * args.global_bs * args.seq_len,
                    "eff_lr": round(eff_lr, 7),
                    "store_mult": round(store_mult, 3),
                    "ce": round(loss_acc, 4),
                    "ms_per_step": round(ms_st, 2),
                    "peak_vram_mb": round(vram_now, 1),
                    "nan_skips": nan_skips,
                }
                if need_eval:
                    n_eval_b = max(1, 384 // args.eval_bs)
                    if val_mm is not None:
                        rec["val384"] = eval_val_memmap_bpb(
                            raw_m, val_mm, args.seq_len, n_eval_b, args.eval_bs, ctx.device.type
                        )
                    if val_md_mm is not None:
                        rec["val_md384"] = eval_val_memmap_bpb(
                            raw_m, val_md_mm, args.seq_len, n_eval_b, args.eval_bs, ctx.device.type
                        )
                history.append(rec)
                print(json.dumps(rec))

            if ctx.is_master and ((args.save_every > 0 and step % args.save_every == 0) or step == total_steps):
                ckpt_name = "final.pt" if step == total_steps else "latest.pt"
                payload = {
                    "cfg": cfg.to_dict(),
                    "state_dict": unwrap_compiled_state_dict(raw_m),
                    "opt_state_dict": opt.state_dict(),
                    "stream_state": stream.state_dict(),
                    "step": step,
                    "stage": stage,
                    "bytes_seen": step * args.global_bs * args.seq_len,
                    "nan_skips": nan_skips,
                    "gstack_meta": gstack_meta,
                    "quant_mode": args.quant_mode,
                    "trust_radius": args.trust_radius,
                    "packed_2bit_lut": False,
                    "packed_int8_engram": False,
                }
                save_pt_atomic(args.save_dir / ckpt_name, payload)

        if ctx.is_master:
            summary = {
                "tier": args.tier,
                "engram_enabled": cfg.engram_enabled,
                "total_steps": total_steps,
                "total_bytes": total_steps * args.global_bs * args.seq_len,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "nan_skips": nan_skips,
                "peak_vram_mb": round(peak_vram_mb(ctx.device.type), 1),
                "gstack_meta": gstack_meta,
                "history": history,
            }
            save_json_atomic(args.save_dir / "train_summary.json", summary)
            gc.collect()
        return 0
    finally:
        cleanup_distributed(ctx)


if __name__ == "__main__":
    raise SystemExit(main())
