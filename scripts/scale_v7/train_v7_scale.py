"""
Unified Single-GPU & `torchrun` DDP Scale-Ready Trainer for `Calcite v7-Minimal`
(`scripts/scale_v7/train_v7_scale.py`).

Combines:
- `ShardedByteStream` (O(1) RAM Feistel permutation, multi-shard & domain-mix, rank-disjoint).
- State-dict-preserving activation checkpointing (`--ckpt-mode none|mlp|full`).
- Selective `torch.compile` (`compile_v7_for_scale`).
- Generalized even-depth `G-Stack` (`--gstack`: `3->6`, `4->8`, `8->16`, `12->24`) with
  `use_semantic_store=False` during half-depth warmup (`0` unused DDP parameters!).
- Whole-matrix ZeRO-1 `DistributedMuonWrapper` (`--ddp-zero1-muon`, `0`-byte diff in `muon_opt.py`).
- Native `QuEST 2-bit QAT` toggle (`--quant-mode none|quest2bit`).
- WDDM VRAM guard (`--vram-cap-mb`), synchronized `NaN/Inf` backoff/rollback, and atomic
  rank-0 checkpoint rotation (`resume.pt`, `plateau.pt`, `final.pt`, `metrics.jsonl`).
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    DATA_CACHE_DIR,
    eval_val_memmap_bpb,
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
from scripts.phase_r.compile_v7 import (  # noqa: E402
    sort_batch_by_spacebyte_chunks,
    unwrap_compiled_state_dict,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import V7_SPARSITY_WEIGHT  # noqa: E402
from scripts.phase_r.run_phase_t_pretrain_25m import (  # noqa: E402
    apply_phase_t_lrs,
    compute_phase_t_lrs,
    make_phase_t_opt,
)
from scripts.scale_v7.checkpointing import (  # noqa: E402
    VALID_CKPT_MODES,
    compile_v7_for_scale,
    enable_v7_activation_checkpointing,
)
from scripts.scale_v7.distributed import (  # noqa: E402
    DistContext,
    DistributedMuonWrapper,
    cleanup_distributed,
    init_distributed,
    sync_any_nonfinite,
    unwrap_model,
    wrap_ddp,
)
from scripts.scale_v7.scale_configs import (  # noqa: E402
    SCALE_TIER_SPECS,
    VALID_SCALE_TIERS,
    build_scale_v7_config,
    grow_v7_gstack_half_to_full,
)
from scripts.scale_v7.sharded_stream import ShardedByteStream  # noqa: E402


def _save_atomic_pt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _resolve_local_splits(
    local_bs: int,
    tier: str,
    explicit_splits: str | None,
) -> tuple[int, ...]:
    if explicit_splits:
        parts = tuple(int(x.strip()) for x in explicit_splits.split(",") if x.strip())
        if sum(parts) != local_bs or any(p <= 0 for p in parts):
            raise ValueError(
                f"--micro-splits {parts} must sum to local_batch_size={local_bs} with positive parts."
            )
        return parts
    default_s = tuple(int(x) for x in SCALE_TIER_SPECS[tier]["default_splits"])
    if sum(default_s) == local_bs:
        return default_s
    if local_bs <= 16:
        return (local_bs,)
    if local_bs % 16 == 0:
        n_chunks = local_bs // 16
        return (16,) * n_chunks
    half = local_bs // 2
    return (half, local_bs - half)


def _amp_ctx(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _load_state_dict_unwrapped(
    raw_model: nn.Module, clean_sd: dict[str, torch.Tensor]
) -> None:
    """Loads clean unwrapped keys into a raw or selectively `torch.compile`-wrapped module."""
    cur_keys = list(raw_model.state_dict().keys())
    mapped: dict[str, torch.Tensor] = {}
    for k in cur_keys:
        clean_k = k.replace("._orig_mod.", ".")
        if clean_k.startswith("_orig_mod."):
            clean_k = clean_k[len("_orig_mod.") :]
        if clean_k not in clean_sd:
            raise KeyError(f"Missing key `{clean_k}` (for `{k}`) in unwrapped checkpoint state_dict.")
        mapped[k] = clean_sd[clean_k]
    raw_model.load_state_dict(mapped, strict=True)


def _build_stage_model_and_opt(
    cfg: CalciteV7Config,
    ctx: DistContext,
    *,
    base_lr: float,
    weight_decay: float,
    quant_mode: str,
    trust_radius: float,
    ckpt_mode: str,
    use_compile: bool,
    use_zero1_muon: bool,
    with_store_group: bool,
    initial_state_dict: dict[str, torch.Tensor] | None = None,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    raw = CalciteV7LM(cfg).to(ctx.device)
    is_qat = quant_mode == "quest2bit"
    qat_counts = (0, 0)
    if is_qat:
        qat_counts = apply_v7_ternary_qat(raw, trust_radius=float(trust_radius))
    if initial_state_dict is not None:
        raw.load_state_dict(initial_state_dict, strict=True)

    compile_info: dict[str, Any] = {}
    if use_compile and ctx.device.type == "cuda":
        compile_info = compile_v7_for_scale(raw, ckpt_mode=ckpt_mode, is_qat=is_qat)
    ckpt_info = enable_v7_activation_checkpointing(raw, mode=ckpt_mode)

    ddp_model = wrap_ddp(raw, ctx)
    base_opt = make_phase_t_opt(
        unwrap_model(ddp_model),  # type: ignore[arg-type]
        base_lr=float(base_lr),
        device=ctx.device.type,
        with_store_group=with_store_group,
        weight_decay=float(weight_decay),
    )
    opt: Any = (
        DistributedMuonWrapper(base_opt, ctx)
        if (use_zero1_muon and ctx.is_distributed)
        else base_opt
    )
    return ddp_model, opt, {"qat_counts": qat_counts, "ckpt_info": ckpt_info, "compile_info": compile_info}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Scale-Ready Single-GPU / torchrun DDP Trainer for Calcite v7.")
    ap.add_argument("--tier", default="S2_25M", choices=VALID_SCALE_TIERS)
    ap.add_argument("--source", default=str(DATA_CACHE_DIR / "train_utf8.u16.bin"))
    ap.add_argument("--val-bin", default=str(DATA_CACHE_DIR / "val_utf8.u16.bin"))
    ap.add_argument("--val-md-bin", default="", help="Optional held-out multi-domain .u16.bin.")
    ap.add_argument("--domain-weights", default="", help="Optional JSON dict for domain_mix mode.")
    ap.add_argument("--save-dir", default=str(ROOT_DIR / "benchmarks" / "phase_r_v7" / "scale_run"))
    ap.add_argument("--quant-mode", default="none", choices=("none", "quest2bit"))
    ap.add_argument("--trust-radius", type=float, default=1.5)
    ap.add_argument("--ckpt-mode", default="mlp", choices=VALID_CKPT_MODES)
    ap.add_argument("--gstack", action="store_true")
    ap.add_argument("--stack-frac", type=float, default=0.25)
    ap.add_argument("--rewarm-steps", type=int, default=300)
    ap.add_argument("--store-lr-mult", type=float, default=2.0)
    ap.add_argument("--store-max-entries", type=int, default=0, help="0 uses tier default.")
    ap.add_argument("--ddp-zero1-muon", action="store_true")
    ap.add_argument("--compile", dest="use_compile", action="store_true")
    ap.add_argument("--no-compile", dest="use_compile", action="store_false")
    ap.set_defaults(use_compile=True)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--global-batch-size", type=int, default=64)
    ap.add_argument("--micro-splits", default="", help="Comma-separated local batch splits.")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--stop-after-steps", type=int, default=None)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--decay-frac", type=float, default=0.15)
    ap.add_argument("--base-lr", type=float, default=None)
    ap.add_argument("--min-lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--vram-cap-mb", type=float, default=5600.0)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--eval-bs", type=int, default=16, help="Must divide 384 (n_batches * eval_bs == 384).")
    ap.add_argument("--log-every", type=int, default=250, help="Heartbeat print cadence (0 disables).")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    return ap


def run_scale_training(args: argparse.Namespace) -> dict[str, Any]:
    ctx = init_distributed(force_cpu=bool(args.cpu))
    try:
        return _run_scale_training_impl(args, ctx)
    finally:
        cleanup_distributed(ctx)


def _run_scale_training_impl(args: argparse.Namespace, ctx: DistContext) -> dict[str, Any]:
    smoke = bool(args.smoke)
    seed = int(args.seed)
    set_all_seeds(seed)
    if ctx.device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(ctx.device)

    spec = SCALE_TIER_SPECS[args.tier]
    base_lr = float(spec["base_lr"] if args.base_lr is None else args.base_lr)
    min_lr = float(spec["min_lr"] if args.min_lr is None else args.min_lr)
    weight_decay = float(spec["weight_decay"] if args.weight_decay is None else args.weight_decay)

    seq_len = 64 if smoke else int(args.seq_len)
    global_bs = (max(4, 4 * ctx.world_size)) if smoke else int(args.global_batch_size)
    eval_bs = 4 if smoke else int(args.eval_bs)
    if not smoke and (eval_bs <= 0 or (384 % eval_bs) != 0):
        raise ValueError(f"--eval-bs must be a positive divisor of 384, got {eval_bs}")
    eval_n_batches = 4 if smoke else (384 // eval_bs)

    domain_weights: dict[str, float] | None = None
    if getattr(args, "domain_weights", ""):
        domain_weights = {str(k): float(v) for k, v in json.loads(args.domain_weights).items()}

    stream = ShardedByteStream(
        args.source,
        seq_len=seq_len,
        global_batch_size=global_bs,
        rank=ctx.rank,
        world_size=ctx.world_size,
        seed=seed,
        domain_weights=domain_weights,
    )
    local_splits = _resolve_local_splits(
        stream.local_batch_size,
        args.tier,
        args.micro_splits if args.micro_splits else None,
    )

    if smoke:
        total_steps = int(args.max_steps) if args.max_steps is not None else 8
        stack_step = max(2, total_steps // 2) if args.gstack else 0
        warmup_steps = 2
        rewarm_steps = 2
        decay_start_step = max(stack_step + 1, int(round(0.75 * total_steps)))
        ep1_steps = max(stack_step + 2, total_steps)
    else:
        ep1_steps = stream.steps_per_epoch
        total_steps = (
            int(args.max_steps)
            if args.max_steps is not None
            else max(1, int(round(float(args.epochs) * float(ep1_steps))))
        )
        stack_step = int(round(float(args.stack_frac) * float(total_steps))) if args.gstack else 0
        warmup_steps = int(args.warmup_steps)
        rewarm_steps = int(args.rewarm_steps)
        decay_start_step = int(round((1.0 - float(args.decay_frac)) * float(total_steps)))

    store_cap_arg = int(args.store_max_entries) if int(args.store_max_entries) > 0 else None
    cfg_half = build_scale_v7_config(
        args.tier,
        half_depth=True,
        use_semantic_store=False,
        store_max_entries=store_cap_arg,
        smoke=smoke,
    )
    cfg_full = build_scale_v7_config(
        args.tier,
        half_depth=False,
        use_semantic_store=True,
        store_max_entries=store_cap_arg,
        smoke=smoke,
    )

    save_dir = Path(args.save_dir)
    resume_ckpt = save_dir / "resume.pt"
    plateau_ckpt = save_dir / "plateau.pt"
    final_ckpt = save_dir / "final.pt"
    metrics_jsonl = save_dir / "metrics.jsonl"
    summary_json = save_dir / "scale_summary.json"

    step = 0
    bytes_seen = 0
    stage = "half" if stack_step > 0 else "full"
    lr_backoff = 1.0
    nan_skips = 0
    consec_nans = 0
    gstack_meta: dict[str, Any] = {}

    if args.resume and resume_ckpt.is_file():
        blob = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        step = int(blob["step"])
        bytes_seen = int(blob["bytes_seen"])
        stage = str(blob["stage"])
        lr_backoff = float(blob.get("lr_backoff", 1.0))
        nan_skips = int(blob.get("nan_skips", 0))
        gstack_meta = dict(blob.get("gstack_meta") or {})
        stream.load_state_dict(blob["stream_state"])
        active_cfg = cfg_half if stage == "half" else cfg_full
        ddp_model, opt, build_meta = _build_stage_model_and_opt(
            active_cfg,
            ctx,
            base_lr=base_lr,
            weight_decay=weight_decay,
            quant_mode=args.quant_mode,
            trust_radius=args.trust_radius,
            ckpt_mode=args.ckpt_mode,
            use_compile=bool(args.use_compile),
            use_zero1_muon=bool(args.ddp_zero1_muon),
            with_store_group=(stage == "full"),
            initial_state_dict=blob["state_dict"],
        )
        opt.load_state_dict(blob["opt_state_dict"])
    else:
        active_cfg = cfg_half if stage == "half" else cfg_full
        ddp_model, opt, build_meta = _build_stage_model_and_opt(
            active_cfg,
            ctx,
            base_lr=base_lr,
            weight_decay=weight_decay,
            quant_mode=args.quant_mode,
            trust_radius=args.trust_radius,
            ckpt_mode=args.ckpt_mode,
            use_compile=bool(args.use_compile),
            use_zero1_muon=bool(args.ddp_zero1_muon),
            with_store_group=(stage == "full"),
        )

    def _save_checkpoint(path: Path) -> None:
        opt_sd = opt.state_dict()
        if ctx.is_master:
            _save_atomic_pt(
                path,
                {
                    "cfg": asdict(active_cfg),
                    "state_dict": unwrap_compiled_state_dict(unwrap_model(ddp_model)),
                    "opt_state_dict": opt_sd,
                    "stream_state": stream.state_dict(),
                    "step": int(step),
                    "stage": str(stage),
                    "bytes_seen": int(bytes_seen),
                    "lr_backoff": float(lr_backoff),
                    "nan_skips": int(nan_skips),
                    "gstack_meta": gstack_meta,
                    "quant_mode": str(args.quant_mode),
                    "trust_radius": float(args.trust_radius),
                },
            )
        if ctx.is_distributed:
            dist.barrier()

    val_mm: np.ndarray | None = None
    if (int(args.eval_every) > 0 or bool(args.gstack)) and Path(args.val_bin).is_file() and ctx.is_master:
        val_mm = load_utf8_corpus_array(Path(args.val_bin))
    val_md_mm: np.ndarray | None = None
    if int(args.eval_every) > 0 and getattr(args, "val_md_bin", "") and Path(args.val_md_bin).is_file() and ctx.is_master:
        val_md_mm = load_utf8_corpus_array(Path(args.val_md_bin))

    @torch.inference_mode()
    def _probe_gstack_val_ce(mod: CalciteV7LM, run_store_flag: bool) -> float | None:
        if val_mm is None or len(val_mm) < seq_len + 2:
            return None
        was_train = mod.training
        mod.eval()
        rng_p = np.random.default_rng(12345)
        n_p = 4 if smoke else 8
        xb_p, yb_p = sample_memmap_batch(val_mm, n_p, seq_len, rng_p, ctx.device.type)
        yb_p = torch.where(yb_p == 0, torch.full_like(yb_p, -100), yb_p)
        with _amp_ctx(ctx.device):
            lg_p = mod(xb_p, run_store=run_store_flag)
            ce_p = F.cross_entropy(
                lg_p.float().reshape(-1, lg_p.size(-1)), yb_p.reshape(-1), ignore_index=-100
            )
        if was_train:
            mod.train()
        return float(ce_p.item())

    t0 = time.perf_counter()
    t_log = t0
    steps_since_log = 0
    last_ce = 0.0
    steps_run = 0
    log_every = int(getattr(args, "log_every", 250))
    stop_after = int(args.stop_after_steps) if args.stop_after_steps is not None else None

    try:
        while step < total_steps and (stop_after is None or steps_run < stop_after):
            # G-Stack transition: cleanly tear down half-depth DDP and grow into full-depth model
            if stack_step > 0 and stage == "half" and step == stack_step:
                raw_half = unwrap_model(ddp_model)
                assert isinstance(raw_half, CalciteV7LM)
                pre_val_ce = _probe_gstack_val_ce(raw_half, False) if ctx.is_master else None
                stage = "full"
                active_cfg = cfg_full
                set_all_seeds(seed + 7000 + step)
                new_raw = CalciteV7LM(cfg_full).to(ctx.device)
                is_qat = args.quant_mode == "quest2bit"
                if is_qat:
                    apply_v7_ternary_qat(new_raw, trust_radius=float(args.trust_radius))
                gstack_meta = grow_v7_gstack_half_to_full(raw_half, new_raw, copy_store=False)
                post_val_ce = _probe_gstack_val_ce(new_raw, True) if ctx.is_master else None
                gstack_abort_local = False
                jump_ce_val: float | None = None
                if pre_val_ce is not None and post_val_ce is not None:
                    jump_ce_val = float(post_val_ce - pre_val_ce)
                    gstack_meta["pre_val_ce"] = round(pre_val_ce, 4)
                    gstack_meta["post_val_ce"] = round(post_val_ce, 4)
                    gstack_meta["jump_ce"] = round(jump_ce_val, 4)
                    if ctx.is_master:
                        print(
                            f"  [G-Stack {gstack_meta['l_half']}L->{gstack_meta['l_full']}L @ step {step}] "
                            f"pre_ce={pre_val_ce:.4f} post_ce={post_val_ce:.4f} jump={jump_ce_val:+.4f}",
                            flush=True,
                        )
                    if (not smoke) and jump_ce_val > 0.20:
                        gstack_abort_local = True
                if sync_any_nonfinite(gstack_abort_local, ctx):
                    raise RuntimeError(
                        f"G-Stack Stop-Crane triggered across all ranks at step {step} "
                        f"(rank {ctx.rank} jump_ce={jump_ce_val}, pre={pre_val_ce}, post={post_val_ce})"
                    )

                del ddp_model, opt, raw_half
                gc.collect()
                if ctx.device.type == "cuda":
                    torch.cuda.empty_cache()

                if args.use_compile and ctx.device.type == "cuda":
                    compile_v7_for_scale(new_raw, ckpt_mode=args.ckpt_mode, is_qat=is_qat)
                enable_v7_activation_checkpointing(new_raw, mode=args.ckpt_mode)
                ddp_model = wrap_ddp(new_raw, ctx)
                base_opt = make_phase_t_opt(
                    unwrap_model(ddp_model),  # type: ignore[arg-type]
                    base_lr=base_lr,
                    device=ctx.device.type,
                    with_store_group=True,
                    weight_decay=weight_decay,
                )
                opt = (
                    DistributedMuonWrapper(base_opt, ctx)
                    if (args.ddp_zero1_muon and ctx.is_distributed)
                    else base_opt
                )
                if ctx.is_distributed:
                    dist.barrier()
                _save_checkpoint(resume_ckpt)
                t_log = time.perf_counter()
                steps_since_log = 0

            next_step = step + 1
            eff_lr, store_mult, _ = compute_phase_t_lrs(
                next_step,
                total_steps=total_steps,
                stack_step=stack_step,
                ep1_steps=ep1_steps,
                warmup_steps=warmup_steps,
                decay_start_step=decay_start_step,
                rewarm_steps=rewarm_steps,
                base_lr=base_lr * lr_backoff,
                min_lr=min_lr * lr_backoff,
                store_lr_mult_peak=float(args.store_lr_mult),
            )
            apply_phase_t_lrs(opt, eff_lr, store_mult)

            ddp_model.train()
            xb_raw, yb_raw = stream.next_batch(device=ctx.device)
            xb_f, yb_f = sort_batch_by_spacebyte_chunks(xb_raw, yb_raw)
            yb_f = torch.where(yb_f == 0, torch.full_like(yb_f, -100), yb_f)

            opt.zero_grad(set_to_none=True)
            run_store = stage == "full"
            ce_acc_t = torch.zeros((), device=ctx.device, dtype=torch.float32)
            off = 0
            is_ddp = isinstance(ddp_model, nn.parallel.DistributedDataParallel)
            raw_ref = unwrap_model(ddp_model)
            assert isinstance(raw_ref, CalciteV7LM)

            for mb_i, sz in enumerate(local_splits):
                xb = xb_f[off : off + sz]
                yb = yb_f[off : off + sz]
                off += sz
                wt = float(sz) / float(stream.local_batch_size)
                sync_ctx = (
                    ddp_model.no_sync()
                    if (is_ddp and mb_i < len(local_splits) - 1)
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    with _amp_ctx(ctx.device):
                        lg = ddp_model(xb, run_store=run_store)
                        ce = F.cross_entropy(
                            lg.reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100
                        )
                        loss = (ce + V7_SPARSITY_WEIGHT * raw_ref.get_sparsity_loss()) * wt
                    loss.backward()
                ce_acc_t = ce_acc_t + ce.detach().float() * wt

            gn = float(torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0).item())
            ce_acc = float(ce_acc_t.item())
            bad_local = (not np.isfinite(ce_acc)) or (not np.isfinite(gn))
            bad_any = sync_any_nonfinite(bad_local, ctx)
            if bad_any:
                nan_skips += 1
                consec_nans += 1
                opt.zero_grad(set_to_none=True)
                lr_backoff *= 0.7
                if ctx.is_master:
                    _append_jsonl(
                        metrics_jsonl,
                        {
                            "event": "nan_skip",
                            "step": next_step,
                            "nan_skips": nan_skips,
                            "lr_backoff": round(lr_backoff, 6),
                        },
                    )
                if consec_nans >= 3 and resume_ckpt.is_file():
                    blob_r = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
                    if str(blob_r.get("stage", "")) == stage:
                        _load_state_dict_unwrapped(unwrap_model(ddp_model), blob_r["state_dict"])
                        opt.load_state_dict(blob_r["opt_state_dict"])
                    consec_nans = 0
                step = next_step
                continue

            consec_nans = 0
            opt.step()
            step = next_step
            steps_run += 1
            steps_since_log += 1
            bytes_seen += int(global_bs * seq_len)
            last_ce = ce_acc

            if float(args.vram_cap_mb) > 0.0:
                peak_mb_local = (
                    float(torch.cuda.max_memory_allocated(ctx.device)) / (1024.0 * 1024.0)
                    if ctx.device.type == "cuda"
                    else 0.0
                )
                vram_exceeded_any = sync_any_nonfinite(
                    peak_mb_local > float(args.vram_cap_mb), ctx
                )
                if vram_exceeded_any:
                    _save_checkpoint(resume_ckpt)
                    raise RuntimeError(
                        f"WDDM VRAM guard triggered at step {step} (rank {ctx.rank} local={peak_mb_local:.1f} MB, cap={args.vram_cap_mb:.1f} MB)"
                    )

            if step == decay_start_step and decay_start_step < total_steps:
                _save_checkpoint(plateau_ckpt)

            if int(args.save_every) > 0 and (step % int(args.save_every) == 0):
                _save_checkpoint(resume_ckpt)

            need_log = ctx.is_master and (
                step == 1
                or step == total_steps
                or (stack_step > 0 and step == stack_step)
                or (decay_start_step < total_steps and step == decay_start_step)
                or (log_every > 0 and step % log_every == 0)
            )
            need_eval = ctx.is_master and (
                step == 1
                or step == total_steps
                or (int(args.eval_every) > 0 and step % int(args.eval_every) == 0)
            )
            if need_log or need_eval:
                now = time.perf_counter()
                dt_win = max(1e-6, now - t_log)
                ms_st = (dt_win * 1000.0) / float(max(1, steps_since_log))
                mb_per_hr = ((global_bs * seq_len * steps_since_log) / 1e6) / (dt_win / 3600.0)
                eta_min = ((total_steps - step) * (ms_st / 1000.0)) / 60.0
                cur_peak_mb = (
                    float(torch.cuda.max_memory_allocated(ctx.device)) / (1024.0 * 1024.0)
                    if ctx.device.type == "cuda"
                    else 0.0
                )
                rec: dict[str, Any] = {
                    "step": step,
                    "stage": stage,
                    "ce": round(ce_acc, 4),
                    "grad_norm": round(gn, 4),
                    "eff_lr": round(eff_lr, 8),
                    "store_mult": round(store_mult, 4),
                    "bytes_seen": bytes_seen,
                    "ms_per_step": round(ms_st, 2),
                    "peak_alloc_mb": round(cur_peak_mb, 1),
                }
                val_str = ""
                if int(args.eval_every) > 0 and (step % int(args.eval_every) == 0 or step == total_steps):
                    raw_ref.eval()
                    if val_mm is not None:
                        vb = float(
                            eval_val_memmap_bpb(
                                raw_ref, val_mm, seq_len, eval_n_batches, eval_bs, ctx.device.type
                            )
                        )
                        rec["val_bpb"] = round(vb, 4)
                        val_str += f" | val384={vb:.4f}"
                    if val_md_mm is not None:
                        vmd = float(
                            eval_val_memmap_bpb(
                                raw_ref, val_md_mm, seq_len, eval_n_batches, eval_bs, ctx.device.type
                            )
                        )
                        rec["val_md_bpb"] = round(vmd, 4)
                        val_str += f" | val_md384={vmd:.4f}"
                    raw_ref.train()
                if need_eval:
                    _append_jsonl(metrics_jsonl, rec)
                if need_log or val_str:
                    print(
                        f"  [step {step:6d}/{total_steps} | {stage:4s}] ce={ce_acc:.4f} gn={gn:.3f} "
                        f"lr={eff_lr:.2e} st_m={store_mult:.2f} | {ms_st:.1f}ms/st ({mb_per_hr:.1f} MB/h) "
                        f"VRAM={cur_peak_mb:.1f}MB | ETA={eta_min:.1f}m{val_str}",
                        flush=True,
                    )
                    t_log = time.perf_counter()
                    steps_since_log = 0

        _save_checkpoint(resume_ckpt)
        _save_checkpoint(final_ckpt)

        elapsed_s = time.perf_counter() - t0
        peak_mb = (
            round(float(torch.cuda.max_memory_allocated(ctx.device)) / (1024.0 * 1024.0), 1)
            if ctx.device.type == "cuda"
            else 0.0
        )
        summary = {
            "tier": str(args.tier),
            "rank": int(ctx.rank),
            "world_size": ctx.world_size,
            "backend": ctx.backend,
            "quant_mode": str(args.quant_mode),
            "ckpt_mode": str(args.ckpt_mode),
            "gstack": bool(args.gstack),
            "zero1_muon": bool(args.ddp_zero1_muon),
            "steps_done": int(step),
            "steps_run_this_session": int(steps_run),
            "bytes_seen": int(bytes_seen),
            "last_ce": round(float(last_ce), 4),
            "nan_skips": int(nan_skips),
            "lr_backoff": round(float(lr_backoff), 6),
            "peak_alloc_mb": peak_mb,
            "elapsed_sec": round(elapsed_s, 3),
            "gstack_meta": gstack_meta,
            "build_meta": build_meta,
            "final_ckpt": str(final_ckpt),
        }
        if ctx.is_master:
            save_json_atomic(summary_json, summary)
        return summary
    finally:
        stream.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_scale_training(args)
    if int(summary.get("rank", 0)) == 0:
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
