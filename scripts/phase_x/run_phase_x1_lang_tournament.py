"""
Phase X1: Single-Axis Multi-Domain Language & Knowledge Breakthrough Tournament
(`scripts/phase_x/run_phase_x1_lang_tournament.py`).

Tests 6 genuinely orthogonal post-transformer mechanisms strictly one axis at a time against
`X0_Baseline` (`Calcite v7-Minimal S1_5M`) on bit-identical fresh multi-domain UTF-8 batches
(`en_edu`, `en_cosmo`, `code_py`, `math_edu`, `ru_web`, `zh_web`) with paired per-sequence
95% confidence intervals on held-out `ValMD384`, 6 per-domain val splits, `Val384`, and `L2048`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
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
    DATA_CACHE_DIR,
    load_utf8_corpus_array,
    sample_memmap_batch,
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_x.calcite_x_modules import (  # noqa: E402
    CalciteXConfig,
    CalciteXLM,
    MagmaMuonWrapper,
)
from scripts.scale_v7.scale_configs import SCALE_TIER_SPECS, build_scale_v7_config  # noqa: E402
from scripts.scale_v7.sharded_stream import _resolve_manifest_entries  # noqa: E402


PHASE_X_OUT_DIR = ROOT_DIR / "benchmarks" / "phase_x"
MULTIDOMAIN_DIR = DATA_CACHE_DIR / "multidomain_s3_v1"
DOMAIN_WEIGHTS: dict[str, float] = {
    "en_edu": 0.38,
    "en_cosmo": 0.17,
    "code_py": 0.17,
    "math_edu": 0.11,
    "ru_web": 0.13,
    "zh_web": 0.04,
}


def _batch_digest(xb: torch.Tensor) -> str:
    arr = xb.detach().cpu().numpy().astype(np.uint16, copy=False)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _amp_ctx(device: str):
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return torch.amp.autocast("cpu", enabled=False)


def _cuda_cleanup(device: str) -> None:
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


@torch.no_grad()
def eval_memmap_per_seq_bpb(
    model: CalciteXLM,
    val_mm: np.ndarray,
    *,
    n_seqs: int,
    seq_len: int,
    eval_bs: int,
    seed: int,
    device: str,
) -> tuple[float, np.ndarray, float]:
    """
    Evaluates exact per-sequence BPB on `n_seqs` deterministic held-out windows.
    Returns `(mean_bpb, per_seq_bpb_array, eval_ms_per_seq)`.
    """
    model.eval()
    rng = np.random.default_rng(int(seed))
    seq_bpbs: list[float] = []
    n_done = 0
    sync_if_cuda(device)
    t0 = time.perf_counter()
    while n_done < n_seqs:
        cur_bs = min(eval_bs, n_seqs - n_done)
        xb, yb = sample_memmap_batch(val_mm, cur_bs, seq_len, rng, device)
        yb = torch.where(yb == 0, torch.full_like(yb, -100), yb)
        with _amp_ctx(device):
            logits = model(xb)
        B, T, V = logits.shape
        per_tok = F.cross_entropy(
            logits.float().reshape(B * T, V),
            yb.reshape(B * T),
            ignore_index=-100,
            reduction="none",
        ).view(B, T)
        valid = (yb != -100).float()
        per_seq_ce = (per_tok * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        per_seq_bpb = (per_seq_ce / math.log(2.0)).detach().cpu().numpy()
        seq_bpbs.extend(float(v) for v in per_seq_bpb)
        n_done += cur_bs
    sync_if_cuda(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    arr = np.asarray(seq_bpbs, dtype=np.float64)
    return float(arr.mean()), arr, elapsed_ms / max(1, n_seqs)


def paired_ci_95(cand: np.ndarray, base: np.ndarray) -> dict[str, float]:
    diff = cand - base
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / math.sqrt(max(1, len(diff)))) if len(diff) > 1 else 0.0
    return {
        "delta_bpb": round(mean, 5),
        "se": round(se, 5),
        "ci95_lo": round(mean - 1.96 * se, 5),
        "ci95_hi": round(mean + 1.96 * se, 5),
        "significant_win": bool(mean + 1.96 * se < 0.0),
    }


def build_arm_specs(smoke: bool) -> list[tuple[str, dict[str, Any], bool]]:
    """Returns `(arm_name, CalciteXConfig kwargs, use_magma_opt)` for the 7 single-axis arms."""
    tbl_scale = 0.05 if smoke else 1.0
    d_head = 8 if smoke else 16
    return [
        ("X0_Baseline", {}, False),
        (
            "X1_ByteChunkEngram",
            {"engram_mode": "byte_chunk", "engram_d_head": d_head, "engram_table_scale": tbl_scale},
            False,
        ),
        (
            "X2_MobiusSharedBank",
            {"mobius_experts": 8, "mobius_top_k": 2, "mobius_aux_weight": 0.01},
            False,
        ),
        (
            "X3_TemporalResidual",
            {
                "use_temporal_residual": True,
                "tr_train_passes": 4,
                "tr_grad_passes": 2,
                "tr_eval_passes": 6,
            },
            False,
        ),
        (
            "X4_NextLat",
            {"use_nextlat": True, "nextlat_horizon": 2, "nextlat_lambda_h": 0.5, "nextlat_lambda_kl": 0.2},
            False,
        ),
        ("X5_TaperedMLP", {"taper_mlp": True}, False),
        ("X6_MagmaOpt", {}, True),
    ]


def build_in_ram_multidomain_batches(
    manifest_path: Path,
    *,
    domain_weights: dict[str, float],
    total_steps: int,
    batch_size: int,
    seq_len: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Loads strictly disjoint fresh multi-domain windows `(total_steps * batch_size, seq_len + 1)`
    sequentially into RAM ONCE (~80 MB for 1200 steps), eliminating 933 ms/step random disk seeks
    across 63 shard files while guaranteeing bit-identical zero-repeat batches across all arms.
    """
    entries = _resolve_manifest_entries(manifest_path)
    by_dom: dict[str, list[Path]] = {}
    for e in entries:
        by_dom.setdefault(str(e["domain"]), []).append(Path(e["path"]))

    total_seqs = int(total_steps) * int(batch_size)
    win_stride = int(seq_len) + 1
    rng = np.random.default_rng(int(seed))

    # Allocate exact per-domain sequence counts proportional to `domain_weights`
    doms = sorted(domain_weights.keys())
    w_arr = np.array([domain_weights[d] for d in doms], dtype=np.float64)
    w_arr /= w_arr.sum()
    counts = np.floor(w_arr * total_seqs).astype(np.int64)
    rem = int(total_seqs - int(counts.sum()))
    for i in range(rem):
        counts[i % len(doms)] += 1

    chunks: list[np.ndarray] = []
    for dom, need_n in zip(doms, counts):
        need_i = int(need_n)
        if need_i <= 0:
            continue
        paths = by_dom[dom]
        got = 0
        dom_bufs: list[np.ndarray] = []
        for sp in paths:
            if got >= need_i:
                break
            mm = np.memmap(sp, dtype=np.uint16, mode="r")
            n_avail = len(mm) // win_stride
            take = min(need_i - got, n_avail)
            if take > 0:
                arr = np.array(mm[: take * win_stride], dtype=np.uint16, copy=True).reshape(take, win_stride)
                dom_bufs.append(arr)
                got += take
            if hasattr(mm, "_mmap") and mm._mmap is not None:
                mm._mmap.close()
        assert got == need_i, f"Domain `{dom}` had only {got} < {need_i} disjoint windows"
        chunks.append(np.concatenate(dom_bufs, axis=0))

    all_wins = np.concatenate(chunks, axis=0)
    perm = rng.permutation(len(all_wins))
    all_wins = all_wins[perm]
    x_all = all_wins[:, :-1].reshape(total_steps, batch_size, seq_len)
    y_all = all_wins[:, 1:].reshape(total_steps, batch_size, seq_len)
    return x_all, y_all


def train_and_eval_arm(
    arm_name: str,
    xcfg_kwargs: dict[str, Any],
    use_magma: bool,
    *,
    tier: str,
    total_steps: int,
    batch_size: int,
    micro_bs: int,
    seq_len: int,
    seed: int,
    device: str,
    smoke: bool,
    x_batches: np.ndarray,
    y_batches: np.ndarray,
    val_md_mm: np.ndarray,
    val_ow_mm: np.ndarray,
    val_dom_mms: dict[str, np.ndarray],
) -> tuple[dict[str, Any], np.ndarray]:
    print(f"\n==================== [Phase X1: {arm_name}] ====================", flush=True)
    _cuda_cleanup(device)
    set_all_seeds(seed)

    base_cfg = build_scale_v7_config(tier, half_depth=False, use_semantic_store=False, smoke=smoke)
    if smoke:
        base_cfg.d_model = 128
        base_cfg.n_heads = 2
        base_cfg.d_ff = 256
        base_cfg.mem_d_ff = 256
        base_cfg.mem_heads = 2
        base_cfg.mem_dim = 16
        base_cfg.hnet_d_ssm = 128
        base_cfg.byte_d_ff = 128
        base_cfg.byte_char_dim = 16
        base_cfg.spacebyte_d_char = 16
        base_cfg.mem_after_swa = (0, 1, 2, 3)

    xcfg = CalciteXConfig(base=base_cfg, **xcfg_kwargs)
    model = CalciteXLM(xcfg).to(device)
    p_info = model.count_params_breakdown()

    spec = SCALE_TIER_SPECS[tier]
    base_opt = MuonAdamWHybrid(
        model,
        base_lr=float(spec["base_lr"]),
        muon_lr_mult=float(spec["muon_lr_mult"]),
        weight_decay=float(spec["weight_decay"]),
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="polar4",
    )
    opt: Any = (
        MagmaMuonWrapper(base_opt, tau=2.0, keep_prob=0.5, ema_beta=0.9, seed=seed + 77)
        if use_magma
        else base_opt
    )
    warmup = max(2, int(round(0.07 * total_steps)))
    decay = max(4, int(round(0.20 * total_steps)))
    sched = WSDLRSchedule(
        base_lr=float(spec["base_lr"]),
        min_lr=float(spec["min_lr"]),
        total_steps=total_steps,
        warmup_steps=warmup,
        decay_steps=decay,
        decay_mode="cosine",
    )

    # Use smaller microbatch for multi-pass TemporalResidual to stay well below WDDM 5.6 GB cap
    eff_mbs = min(micro_bs, 32) if xcfg.use_temporal_residual else micro_bs
    n_micro = max(1, batch_size // eff_mbs)
    assert batch_size % eff_mbs == 0, f"batch_size={batch_size} must divide eff_mbs={eff_mbs}"

    # Bit-exact batch digests from shared in-RAM multi-domain buffer
    xb0 = torch.from_numpy(x_batches[0].astype(np.int64, copy=False))
    step1_digest = _batch_digest(xb0)
    last_digest = _batch_digest(torch.from_numpy(x_batches[total_steps - 1].astype(np.int64, copy=False)))

    model.train()
    opt.zero_grad(set_to_none=True)
    loss_hist: list[float] = []
    aux_hist: list[float] = []
    nan_count = 0

    sync_if_cuda(device)
    t_train_start = time.perf_counter()

    for step in range(1, total_steps + 1):
        lr_now = sched.apply(opt, step)
        xb_cpu = torch.from_numpy(x_batches[step - 1].astype(np.int64, copy=False))
        yb_cpu = torch.from_numpy(y_batches[step - 1].astype(np.int64, copy=False))

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        step_aux = 0.0
        for mi in range(n_micro):
            s0 = mi * eff_mbs
            s1 = s0 + eff_mbs
            xb = xb_cpu[s0:s1].to(device, non_blocking=True)
            yb = yb_cpu[s0:s1].to(device, non_blocking=True)
            yb = torch.where(yb == 0, torch.full_like(yb, -100), yb)
            with _amp_ctx(device):
                logits, aux = model(xb, return_aux=True)
                ce = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    yb.reshape(-1),
                    ignore_index=-100,
                )
                loss = (ce + aux) / float(n_micro)
            if not torch.isfinite(loss):
                nan_count += 1
            loss.backward()
            step_ce += float(ce.detach().item()) / float(n_micro)
            step_aux += float(aux.detach().item()) / float(n_micro)

        torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
        opt.step()

        loss_hist.append(step_ce)
        aux_hist.append(step_aux)
        if step == 1 or step % max(1, total_steps // 6) == 0 or step == total_steps:
            bpb_tr = step_ce / math.log(2.0)
            elapsed = time.perf_counter() - t_train_start
            ms_st = (elapsed * 1000.0) / step
            print(
                f"  [{arm_name}] step {step:4d}/{total_steps} | tr_bpb={bpb_tr:.4f} "
                f"aux={step_aux:.4f} | lr={lr_now:.2e} | {ms_st:.1f} ms/st",
                flush=True,
            )

    sync_if_cuda(device)
    total_train_sec = time.perf_counter() - t_train_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if device == "cuda"
        else 0.0
    )

    # Held-out evaluations
    n_val_md = 16 if smoke else 384
    n_val_ow = 16 if smoke else 384
    n_val_dom = 8 if smoke else 64
    n_l2048 = 4 if smoke else 32
    eval_bs = min(16, n_val_md)

    val_md_bpb, val_md_arr, eval_ms_seq = eval_memmap_per_seq_bpb(
        model, val_md_mm, n_seqs=n_val_md, seq_len=seq_len, eval_bs=eval_bs, seed=9001, device=device
    )
    val_ow_bpb, _, _ = eval_memmap_per_seq_bpb(
        model, val_ow_mm, n_seqs=n_val_ow, seq_len=seq_len, eval_bs=eval_bs, seed=9002, device=device
    )
    l2048_bpb, _, _ = eval_memmap_per_seq_bpb(
        model, val_md_mm, n_seqs=n_l2048, seq_len=2048 if not smoke else 256, eval_bs=4, seed=9003, device=device
    )

    per_dom: dict[str, float] = {}
    for di, (dom, dmm) in enumerate(sorted(val_dom_mms.items())):
        dbpb, _, _ = eval_memmap_per_seq_bpb(
            model, dmm, n_seqs=n_val_dom, seq_len=seq_len, eval_bs=min(16, n_val_dom), seed=9100 + di, device=device
        )
        per_dom[dom] = round(dbpb, 4)

    extra_diag: dict[str, Any] = {}
    if model.use_temporal_residual:
        extra_diag["tr_r_a_mean"] = round(float(model.tr_r_a.detach().mean().item()), 4)
        extra_diag["tr_r_b_abs_mean"] = round(float(model.tr_r_b.detach().abs().mean().item()), 4)
        extra_diag["tr_r_b_max_abs"] = round(float(model.tr_r_b.detach().abs().max().item()), 4)
        # Causal zero-carry ablation: check if model actually uses carried stream B!
        val_md_p1, _, _ = eval_memmap_per_seq_bpb(
            model, val_md_mm, n_seqs=min(64, n_val_md), seq_len=seq_len, eval_bs=eval_bs, seed=9001, device=device
        )
        # Force 1-pass (no carry) by temporarily setting tr_eval_passes=1
        old_ep = model.xcfg.tr_eval_passes
        model.xcfg.tr_eval_passes = 1
        val_md_nocarry, _, _ = eval_memmap_per_seq_bpb(
            model, val_md_mm, n_seqs=min(64, n_val_md), seq_len=seq_len, eval_bs=eval_bs, seed=9001, device=device
        )
        model.xcfg.tr_eval_passes = old_ep
        extra_diag["tr_val64_carry_bpb"] = round(val_md_p1, 4)
        extra_diag["tr_val64_nocarry_bpb"] = round(val_md_nocarry, 4)
        extra_diag["tr_carry_delta_bpb"] = round(val_md_p1 - val_md_nocarry, 5)

    res = {
        "arm": arm_name,
        "params": p_info,
        "mlp_widths": list(model.mlp_widths),
        "total_steps": total_steps,
        "unique_bytes_seen": int(total_steps * batch_size * seq_len),
        "total_train_sec": round(total_train_sec, 2),
        "ms_per_step": round((total_train_sec * 1000.0) / max(1, total_steps), 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "nan_count": int(nan_count),
        "step1_digest": step1_digest,
        "last_digest": last_digest,
        "final_train_bpb": round(float(np.mean(loss_hist[-min(20, len(loss_hist)) :])) / math.log(2.0), 4),
        "val_md384_bpb": round(val_md_bpb, 5),
        "val_ow384_bpb": round(val_ow_bpb, 5),
        "val_l2048_bpb": round(l2048_bpb, 5),
        "eval_ms_per_seq": round(eval_ms_seq, 3),
        "per_domain_bpb": per_dom,
        "extra_diag": extra_diag,
    }
    print(
        f"  [DONE {arm_name}] ValMD={val_md_bpb:.4f} | ValOW={val_ow_bpb:.4f} | L2048={l2048_bpb:.4f} | "
        f"{res['ms_per_step']:.1f} ms/st | VRAM={peak_vram_mb:.0f} MB | active={p_info['active_infer_params']:,} "
        f"sparse={p_info['sparse_engram_params']:,}",
        flush=True,
    )
    del model, opt, base_opt
    _cuda_cleanup(device)
    return res, val_md_arr


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase X1 Multi-Domain Single-Axis Breakthrough Tournament")
    ap.add_argument("--tier", default="S1_5M")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-bs", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--arms", nargs="*", default=None, help="Optional subset of arm names to run")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(PHASE_X_OUT_DIR / "phase_x1_lang_tournament.json"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    steps = 12 if args.smoke else int(args.steps)
    bs = 8 if args.smoke else int(args.batch_size)
    mbs = 4 if args.smoke else int(args.micro_bs)
    seq_len = 128 if args.smoke else int(args.seq_len)

    val_md_mm = load_utf8_corpus_array(MULTIDOMAIN_DIR / "val_multidomain.u16.bin")
    val_ow_mm = load_utf8_corpus_array(DATA_CACHE_DIR / "val_utf8.u16.bin")
    val_dom_mms = {
        dom: load_utf8_corpus_array(MULTIDOMAIN_DIR / "val" / f"val_{dom}.u16.bin")
        for dom in sorted(DOMAIN_WEIGHTS.keys())
        if (MULTIDOMAIN_DIR / "val" / f"val_{dom}.u16.bin").is_file()
    }

    arm_specs = build_arm_specs(args.smoke)
    if args.arms:
        want = set(args.arms)
        arm_specs = [a for a in arm_specs if a[0] in want]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "meta": {
            "tier": args.tier,
            "steps": steps,
            "batch_size": bs,
            "micro_bs": mbs,
            "seq_len": seq_len,
            "seed": args.seed,
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "smoke": bool(args.smoke),
        },
        "arms": {},
    }

    t_load0 = time.perf_counter()
    x_batches, y_batches = build_in_ram_multidomain_batches(
        MULTIDOMAIN_DIR / "manifest.json",
        domain_weights=DOMAIN_WEIGHTS,
        total_steps=steps,
        batch_size=bs,
        seq_len=seq_len,
        seed=args.seed + 1000,
    )
    print(
        f"Loaded {steps * bs:,} disjoint multi-domain windows ({x_batches.nbytes / 1e6:.1f} MB) "
        f"into RAM in {time.perf_counter() - t_load0:.2f}s",
        flush=True,
    )

    base_arr: np.ndarray | None = None
    ref_digests: tuple[str, str] | None = None

    for arm_name, xkwargs, use_magma in arm_specs:
        res, seq_arr = train_and_eval_arm(
            arm_name,
            xkwargs,
            use_magma,
            tier=args.tier,
            total_steps=steps,
            batch_size=bs,
            micro_bs=mbs,
            seq_len=seq_len,
            seed=args.seed,
            device=device,
            smoke=args.smoke,
            x_batches=x_batches,
            y_batches=y_batches,
            val_md_mm=val_md_mm,
            val_ow_mm=val_ow_mm,
            val_dom_mms=val_dom_mms,
        )
        if ref_digests is None:
            ref_digests = (res["step1_digest"], res["last_digest"])
        else:
            assert (res["step1_digest"], res["last_digest"]) == ref_digests, (
                f"[{arm_name}] Batch digest mismatch! {(res['step1_digest'], res['last_digest'])} != {ref_digests}"
            )
        if arm_name == "X0_Baseline":
            base_arr = seq_arr
        elif base_arr is not None:
            res["paired_vs_x0"] = paired_ci_95(seq_arr, base_arr)
            p_ci = res["paired_vs_x0"]
            print(
                f"  [Paired vs X0] {arm_name}: delta={p_ci['delta_bpb']:+.5f} BPB "
                f"95%CI=[{p_ci['ci95_lo']:+.5f}, {p_ci['ci95_hi']:+.5f}] sig_win={p_ci['significant_win']}",
                flush=True,
            )

        summary["arms"][arm_name] = res
        save_json_atomic(out_path, summary)

    print(f"\nSaved Phase X1 tournament summary -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
