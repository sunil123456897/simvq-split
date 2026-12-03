"""
Phase S-Train Benchmark & Convergence Parity Proof (`scripts/phase_r/bench_phase_s_train_speedup.py`).

Measures exact before/after training throughput on `RTX 5060 8 GB` (`B=64, L=512 = 32,768 B/step`)
across `S2_25M` (`R3_PtrV5_Lag24`) and `S3_85M` (`CrispSB_PureDP_R512`), comparing:
1. Legacy Phase R-2/R-3 mode (JIT `max_span` + Hillis-Steele EMA + DP Triton, unsorted)
2. Fast Triton Eager (`max_span_triton` + register `ema_scan_triton` + `fast_rms_norm` + `Bc=4`)
3. Fast Triton + Length-Sorted Microbatching + Fullgraph `custom_op` `compile_v7_modules`
   (`run_store=True` AND WSD-deferred `run_store=False`, plus optional `polar4`)
4. Paired 100-step `S1_5M` convergence equivalence proof on bit-identical pre-sort SHA-256 batches.
"""

from __future__ import annotations

import gc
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
    ensure_phase_k_corpus,
    eval_val_memmap_bpb,
    has_usable_cuda,
    load_utf8_corpus_array,
    sample_memmap_batch,
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_v7 import (  # noqa: E402
    CalciteV7LM,
    build_calcite_v7_probe4d_config,
    build_calcite_v7_r3_config,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_q.run_phase_q_stage1_unified_core import (  # noqa: E402
    _batch_digest,
    _check_v5_utf8_zero_mid_cuts,
)
from scripts.phase_r.compile_v7 import (  # noqa: E402
    compile_v7_modules,
    recommended_sorted_splits,
    sort_batch_by_spacebyte_chunks,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import (  # noqa: E402
    PHASE_R_OUT_DIR,
    V7_SPARSITY_WEIGHT,
)


TRAIN_CORPUS_BYTES = 641_881_325
STEP_BYTES = 64 * 512


def _set_chunker_fast(model: CalciteV7LM, enabled: bool) -> None:
    """Toggles ONLY chunker/EMA Triton kernels while leaving DeltaProduct Triton enabled."""
    flag = bool(enabled)
    model.byte_chunker.use_fast_kernels = flag
    for attr in ("enc_blocks", "dec_blocks"):
        blks = getattr(model.byte_chunker, attr, None)
        if blks is not None:
            for blk in blks:
                if hasattr(blk, "use_fast_kernels"):
                    blk.use_fast_kernels = flag


def _bench_one_config(
    name: str,
    tier: str,
    train_mm: np.ndarray,
    *,
    chunker_fast: bool,
    use_compile: bool,
    use_sort: bool,
    run_store: bool,
    splits: tuple[int, ...],
    ns_schedule: str = "quintic5",
    warmup_steps: int = 4,
    meas_steps: int = 12,
    device: str = "cuda",
) -> dict[str, Any]:
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    set_all_seeds(2026)
    if tier == "S2_25M":
        cfg = build_calcite_v7_r3_config(
            "crisp_sb_puredp_ptrv5_lag24", "S2_25M", store_max_entries=None, n_h=4
        )
        base_lr, wd, mult = 1.2e-3, 0.04, 5.0
    elif tier == "S3_85M":
        cfg = build_calcite_v7_probe4d_config(
            "crisp_sb_pure_dp_r512", "S3_85M", store_max_entries=None, n_h=4
        )
        base_lr, wd, mult = 8.0e-4, 0.05, 5.0
    else:
        raise ValueError(f"Unsupported tier: {tier}")

    model = CalciteV7LM(cfg).to(device)
    _set_chunker_fast(model, chunker_fast)
    n_params = int(sum(p.numel() for p in model.parameters()))

    if use_compile:
        compile_v7_modules(
            model,
            compile_dp=True,
            compile_chunker=True,
            compile_store_head=run_store,
        )

    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=mult,
        weight_decay=wd,
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule=ns_schedule,
    )

    B, L = 64, 512
    assert sum(splits) == B, f"splits {splits} must sum to B={B}"
    cur_splits = tuple(int(s) for s in splits)
    rng = np.random.default_rng(2026 + 1000)
    batches = []
    for _ in range(warmup_steps + meas_steps):
        xb_c, yb_c = sample_memmap_batch(train_mm, B, L, rng, "cpu")
        yb_c = torch.where(yb_c == 0, torch.full_like(yb_c, -100), yb_c)
        batches.append((xb_c.to(device), yb_c.to(device)))

    def _run_step(xb_f: torch.Tensor, yb_f: torch.Tensor) -> None:
        nonlocal cur_splits
        if use_sort:
            xb_f, yb_f = sort_batch_by_spacebyte_chunks(
                xb_f, yb_f, max_span=cfg.max_chunk_bytes
            )
        while True:
            opt.zero_grad(set_to_none=True)
            try:
                pos = 0
                for sz in cur_splits:
                    xb = xb_f[pos : pos + sz]
                    yb = yb_f[pos : pos + sz]
                    pos += sz
                    weight = float(sz) / float(B)
                    with torch.amp.autocast(
                        device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")
                    ):
                        lg = model(xb, run_store=run_store)
                        ce = F.cross_entropy(
                            lg.float().reshape(-1, lg.size(-1)),
                            yb.reshape(-1),
                            ignore_index=-100,
                        )
                        sp = model.get_sparsity_loss() if run_store else 0.0
                        loss = (ce + V7_SPARSITY_WEIGHT * sp) * weight
                    loss.backward()
                break
            except torch.cuda.OutOfMemoryError:
                max_sz = max(cur_splits)
                if max_sz <= 2:
                    raise
                new_mbs = max(2, max_sz // 2)
                cur_splits = tuple([new_mbs] * (B // new_mbs))
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
        gn = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
        assert torch.isfinite(gn).all(), f"[{name}] Non-finite grad norm"
        opt.step()

    model.train()
    sync_if_cuda(device)
    t_warm0 = time.perf_counter()
    for i in range(warmup_steps):
        _run_step(*batches[i])
    sync_if_cuda(device)
    warmup_s = time.perf_counter() - t_warm0

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    step_ms: list[float] = []
    for i in range(warmup_steps, warmup_steps + meas_steps):
        sync_if_cuda(device)
        t0 = time.perf_counter()
        _run_step(*batches[i])
        sync_if_cuda(device)
        step_ms.append((time.perf_counter() - t0) * 1000.0)

    med_ms = float(np.median(step_ms))
    mean_ms = float(np.mean(step_ms))
    bps = STEP_BYTES / (med_ms / 1000.0)
    mb_per_h = bps * 3600.0 / 1e6
    peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else 0.0
    )

    def _hours(d_bytes: float) -> float:
        return round((d_bytes / bps) / 3600.0, 2)

    res = {
        "name": name,
        "tier": tier,
        "params_total": n_params,
        "chunker_fast_triton": bool(chunker_fast),
        "compiled": bool(use_compile),
        "sorted_microbatches": bool(use_sort),
        "run_store": bool(run_store),
        "ns_schedule": str(ns_schedule),
        "splits_req": list(splits),
        "splits_final": list(cur_splits),
        "warmup_s": round(warmup_s, 2),
        "median_ms_per_step": round(med_ms, 2),
        "mean_ms_per_step": round(mean_ms, 2),
        "bytes_per_sec": round(bps, 1),
        "mb_per_hour": round(mb_per_h, 1),
        "peak_alloc_mb": peak_alloc_mb,
        "est_hours_20Bp": _hours(20.0 * n_params),
        "est_hours_1epoch_642MB": _hours(float(TRAIN_CORPUS_BYTES)),
        "est_hours_80Bp": _hours(80.0 * n_params),
    }
    print(
        f"  [{tier} {name:42s}] splits={str(list(cur_splits)):14s} | {med_ms:6.1f} ms/step | "
        f"{mb_per_h:6.1f} MB/h | VRAM={peak_alloc_mb:6.1f} MB | "
        f"20B/p={res['est_hours_20Bp']:.2f}h | 1ep={res['est_hours_1epoch_642MB']:.2f}h | "
        f"80B/p={res['est_hours_80Bp']:.2f}h | warm={warmup_s:.1f}s",
        flush=True,
    )
    return res


def _run_100step_convergence_parity(
    train_mm: np.ndarray, val_mm: np.ndarray, device: str = "cuda"
) -> dict[str, Any]:
    print("\n=== PAIRED 100-STEP S1_5M CONVERGENCE EQUIVALENCE PROOF ===", flush=True)
    B, L, total_steps = 64, 512, 100
    splits = (32, 32)
    modes = (
        ("legacy_jit_ema", False, False, False),
        ("fast_triton_eager", True, False, False),
        ("fast_triton_sorted_compiled", True, True, True),
    )
    out: dict[str, Any] = {}
    for label, ch_fast, use_comp, use_sort in modes:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        set_all_seeds(2026)
        cfg = build_calcite_v7_r3_config(
            "crisp_sb_puredp_ptrv5_lag24", "S1_5M", store_max_entries=None, n_h=4
        )
        model = CalciteV7LM(cfg).to(device)
        _set_chunker_fast(model, ch_fast)
        utf8_chk = _check_v5_utf8_zero_mid_cuts(model, device)
        assert utf8_chk["zero_mid_utf8_cuts"]
        if use_comp:
            compile_v7_modules(
                model, compile_dp=True, compile_chunker=True, compile_store_head=True
            )

        opt = MuonAdamWHybrid(
            model,
            base_lr=1.8e-3,
            muon_lr_mult=6.0,
            weight_decay=0.04,
            device=device,
            woodbury_lr_mult=1.0,
            protect_crystal=False,
            ns_schedule="quintic5",
        )
        sched = WSDLRSchedule(
            base_lr=1.8e-3,
            min_lr=1.2e-4,
            total_steps=total_steps,
            warmup_steps=15,
            decay_steps=30,
            decay_mode="cosine",
        )
        rng = np.random.default_rng(2026 + 1000)
        d1 = d_last = ""
        t_steady0 = None
        steady_n = 0
        final_ce = 0.0
        for step in range(1, total_steps + 1):
            if step == 6:
                sync_if_cuda(device)
                t_steady0 = time.perf_counter()
            model.train()
            sched.apply(opt, step)
            xb_c, yb_c = sample_memmap_batch(train_mm, B, L, rng, "cpu")
            yb_c = torch.where(yb_c == 0, torch.full_like(yb_c, -100), yb_c)
            if step == 1:
                d1 = _batch_digest(xb_c)
            if step == total_steps:
                d_last = _batch_digest(xb_c)
            xb_f, yb_f = xb_c.to(device), yb_c.to(device)
            if use_sort:
                xb_f, yb_f = sort_batch_by_spacebyte_chunks(
                    xb_f, yb_f, max_span=cfg.max_chunk_bytes
                )
            opt.zero_grad(set_to_none=True)
            ce_sum = 0.0
            pos = 0
            for sz in splits:
                w = float(sz) / float(B)
                with torch.amp.autocast(
                    device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")
                ):
                    lg = model(xb_f[pos : pos + sz])
                    ce = F.cross_entropy(
                        lg.float().reshape(-1, lg.size(-1)),
                        yb_f[pos : pos + sz].reshape(-1),
                        ignore_index=-100,
                    )
                    loss = (ce + V7_SPARSITY_WEIGHT * model.get_sparsity_loss()) * w
                loss.backward()
                ce_sum += float(ce.detach().item()) * w
                pos += sz
            gn = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
            assert torch.isfinite(gn).all()
            opt.step()
            if t_steady0 is not None:
                steady_n += 1
            if step == total_steps:
                final_ce = ce_sum
        sync_if_cuda(device)
        steady_ms = 1000.0 * (time.perf_counter() - t_steady0) / max(1, steady_n)
        model.eval()
        val_bpb = eval_val_memmap_bpb(model, val_mm, L, n_batches=32, batch_size=16, device=device)
        peak_mb = (
            round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else 0.0
        )
        out[label] = {
            "val_bpb": round(float(val_bpb), 4),
            "final_train_ce": round(final_ce, 4),
            "steady_ms_per_step": round(steady_ms, 2),
            "peak_alloc_mb": peak_mb,
            "step1_digest": d1,
            "last_digest": d_last,
            "zero_mid_utf8_cuts": True,
            "sorted_microbatches": bool(use_sort),
            "compiled": bool(use_comp),
        }
        print(
            f"  [S1_5M 100-step {label:28s}] Val={val_bpb:.4f} | ce={final_ce:.4f} | "
            f"{steady_ms:.1f} ms/step | VRAM={peak_mb:.1f} MB | d1={d1[:12]}",
            flush=True,
        )
        del model, opt
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    base_v = out["legacy_jit_ema"]["val_bpb"]
    base_ms = out["legacy_jit_ema"]["steady_ms_per_step"]
    for k in ("fast_triton_eager", "fast_triton_sorted_compiled"):
        dv = abs(out[k]["val_bpb"] - base_v)
        out[k]["delta_val_vs_legacy"] = round(out[k]["val_bpb"] - base_v, 4)
        out[k]["speedup_vs_legacy_x"] = round(base_ms / max(1e-6, out[k]["steady_ms_per_step"]), 2)
        assert out[k]["step1_digest"] == out["legacy_jit_ema"]["step1_digest"]
        assert out[k]["last_digest"] == out["legacy_jit_ema"]["last_digest"]
        assert dv < 0.015, f"Convergence drift too high for {k}: |{out[k]['val_bpb']} - {base_v}| = {dv:.4f}"
    return out


def main() -> None:
    device = "cuda" if has_usable_cuda() else "cpu"
    assert device == "cuda", "Phase S-Train benchmark requires CUDA"
    train_bin, val_bin = ensure_phase_k_corpus(ROOT_DIR / "data_cache")
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)

    print("=== PHASE S-TRAIN THROUGHPUT BENCHMARK (RTX 5060 8 GB, B=64, L=512) ===", flush=True)
    s2_results: dict[str, Any] = {}
    s2_specs = (
        ("base_eager_mbs16", False, False, False, True, (16, 16, 16, 16), "quintic5"),
        ("fast_triton_eager_mbs16", True, False, False, True, (16, 16, 16, 16), "quintic5"),
        (
            "fast_triton_sorted_compiled_store",
            True,
            True,
            True,
            True,
            recommended_sorted_splits("S2_25M", run_store=True),
            "quintic5",
        ),
        (
            "fast_triton_sorted_compiled_wsd_trunk",
            True,
            True,
            True,
            False,
            recommended_sorted_splits("S2_25M", run_store=False),
            "quintic5",
        ),
        (
            "fast_triton_sorted_compiled_wsd_trunk_polar4",
            True,
            True,
            True,
            False,
            recommended_sorted_splits("S2_25M", run_store=False),
            "polar4",
        ),
    )
    for name, ch_f, comp, srt, rs, spl, ns in s2_specs:
        s2_results[name] = _bench_one_config(
            name,
            "S2_25M",
            train_mm,
            chunker_fast=ch_f,
            use_compile=comp,
            use_sort=srt,
            run_store=rs,
            splits=spl,
            ns_schedule=ns,
            device=device,
        )
        gc.collect()
        torch.cuda.empty_cache()
    s2_base_ms = s2_results["base_eager_mbs16"]["median_ms_per_step"]
    for v in s2_results.values():
        v["speedup_vs_base_x"] = round(s2_base_ms / max(1e-6, v["median_ms_per_step"]), 2)

    print("\n--- S3_85M (85.44M) ---", flush=True)
    s3_results: dict[str, Any] = {}
    s3_specs = (
        ("base_eager_mbs8", False, False, False, True, (8,) * 8, "quintic5"),
        ("fast_triton_eager_mbs8", True, False, False, True, (8,) * 8, "quintic5"),
        (
            "fast_triton_sorted_compiled_store",
            True,
            True,
            True,
            True,
            recommended_sorted_splits("S3_85M", run_store=True),
            "quintic5",
        ),
        (
            "fast_triton_sorted_compiled_wsd_trunk",
            True,
            True,
            True,
            False,
            recommended_sorted_splits("S3_85M", run_store=False),
            "quintic5",
        ),
    )
    for name, ch_f, comp, srt, rs, spl, ns in s3_specs:
        s3_results[name] = _bench_one_config(
            name,
            "S3_85M",
            train_mm,
            chunker_fast=ch_f,
            use_compile=comp,
            use_sort=srt,
            run_store=rs,
            splits=spl,
            ns_schedule=ns,
            device=device,
        )
        gc.collect()
        torch.cuda.empty_cache()
    s3_base_ms = s3_results["base_eager_mbs8"]["median_ms_per_step"]
    for v in s3_results.values():
        v["speedup_vs_base_x"] = round(s3_base_ms / max(1e-6, v["median_ms_per_step"]), 2)

    conv = _run_100step_convergence_parity(train_mm, val_mm, device=device)

    payload = {
        "meta": {
            "phase": "Phase_S_Train_Calcite_v7_Speedup",
            "gpu_name": torch.cuda.get_device_name(0),
            "pytorch_version": torch.__version__,
            "batch_size": 64,
            "seq_len": 512,
            "bytes_per_step": STEP_BYTES,
            "local_train_corpus_bytes": TRAIN_CORPUS_BYTES,
            "wddm_safe_vram_ceiling_mb": 5600.0,
        },
        "s2_25m": s2_results,
        "s3_85m": s3_results,
        "s1_5m_100step_convergence_parity": conv,
    }
    out_path = PHASE_R_OUT_DIR / "phase_s_train_speedup_benchmark.json"
    save_json_atomic(out_path, payload)
    print(f"\n[Phase S-Train] Saved verified benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
