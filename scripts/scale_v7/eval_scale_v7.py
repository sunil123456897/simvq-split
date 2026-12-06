"""
Tier-Aware Comprehensive Internal, Multi-Domain & External Evaluator for `Calcite v7-Minimal`
(`scripts/scale_v7/eval_scale_v7.py`).

Supports `S1_5M`, `S2_25M`, and `S3_85M` (`BF16` or physically packed `2-bit LUT`) with:
- Dynamic tier-matched `32K` RoPE KV-cache reference (`1,179,648.0 KB` on `S3_85M`,
  `573,440.0 KB` on `S2_25M`, `0` hardcoded `S2_25M` references).
- Canonical `Val384` (`n_batches * eval_bs == 384`), `Val512`, `2*sigma` SEM, `extrap L2048`,
  `L2048/L8192/L32768`, `OW6` (`0.00%` mid-UTF8), `4-shot ICL`, `Paraphrase`, `FP64` parity.
- Held-out multi-domain validation (`val_multidomain.u16.bin` + per-domain `val_<dom>.u16.bin`).
- All 7 HF external benchmarks WITH mandatory `BoolQ` calibration (`AUROC`, `balanced_acc`,
  `pred_yes_pct`), causal `DensePtrV6Store` ablation (`ARC-Easy`, `HellaSwag`, `L32K`),
  `GSM8K System-1` greedy baseline, and live `Phase S-Infer` (`GPU CUDA Graph` + `CPU AVX-512F`).
"""

from __future__ import annotations

import argparse
import copy
import gc
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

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
    eval_paraphrase_suite,
    eval_val_memmap_bpb,
    eval_zero_shot_icl,
    load_utf8_corpus_array,
    sample_memmap_batch,
    save_json_atomic,
    sync_if_cuda,
)
from calcite_v7 import (  # noqa: E402
    CalciteV7LM,
    CalciteV7StreamEngine,
    accelerate_v7_lut_model,
)
from experiments.cram_gsm8k.gsm8k_cram_solver import wilson_95_ci  # noqa: E402
from experiments.scaling_phase_k.byte_baselines import (  # noqa: E402
    build_matched_baselines_for_tier,
    compute_rope_cache_kb,
)
from scripts.phase_q.run_phase_q_stage3_tournament import _eval_long_context_safe  # noqa: E402
from scripts.phase_r.bench_phase_s_infer_speedup import (  # noqa: E402
    _make_byte_seq,
    _set_all_fast_kernels,
    _time_step_decode,
)
from scripts.phase_r.eval_phase_t_external import (  # noqa: E402
    _enc_bytes,
    _load_external_tasks,
    eval_gsm8k_system1_greedy,
    eval_lambada,
    eval_mc_task,
    load_v7_eval_model,
    score_continuation_logprobs,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import (  # noqa: E402
    _compute_v7_32k_cache_info,
)
from scripts.phase_r.run_phase_r_s2_25m_showdown import (  # noqa: E402
    _audit_s2_stream_parity,
)
from scripts.phase_r.run_phase_t0_pretrain_velocity import (  # noqa: E402
    _amp_ctx,
    _cuda_cleanup,
    _probe_store_alive,
)
from simvq_split.baselines import BaselineConfig  # noqa: E402


def compute_dynamic_rope_32k_kb(tier: str, n_params: int, *, smoke: bool = False) -> float:
    """Computes matched `RoPETransformerLM` `32K` KV-cache size in KB for the active tier."""
    if smoke:
        rcfg = BaselineConfig(
            vocab_size=259, d_model=128, n_heads=2, n_layers=4, d_ff=384, window_size=36
        )
    else:
        matched = build_matched_baselines_for_tier(tier, int(n_params))
        rcfg = BaselineConfig(**matched["RoPETransformerLM"]["config"])
    return round(float(compute_rope_cache_kb(rcfg, 32768)), 1)


def compute_binary_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact tie-aware Mann-Whitney U AUROC (no external sklearn dependency)."""
    pos = [float(s) for s, y in zip(scores, labels) if int(y) == 1]
    neg = [float(s) for s, y in zip(scores, labels) if int(y) == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def eval_boolq_calibrated(
    model: CalciteV7LM,
    items: list[tuple[str, list[Any], int]],
    *,
    hf_repo: str,
    split: str,
    n_total: int,
    device: str,
    batch_size: int = 12,
    run_store: bool = True,
) -> dict[str, Any]:
    """
    Evaluates `BoolQ` in a single pass AND reports mandatory calibration metrics:
    `pred_yes_pct`, `pos_rate_pct`, `balanced_acc_pct`, and exact Mann-Whitney `auroc`
    on `mean_lp(" yes") - mean_lp(" no")`.
    """
    t0 = time.perf_counter()
    flat_pairs: list[tuple[list[int], list[int]]] = []
    for ctx_str, choices, _gold in items:
        assert len(choices) == 2
        flat_pairs.append((_enc_bytes(ctx_str), _enc_bytes(str(choices[0]))))  # " no"
        flat_pairs.append((_enc_bytes(ctx_str), _enc_bytes(str(choices[1]))))  # " yes"

    scored = score_continuation_logprobs(
        model, flat_pairs, device=device, batch_size=batch_size, run_store=run_store
    )

    n_eval = len(items)
    raw_ok = 0
    norm_ok = 0
    pred_yes_cnt = 0
    pos_cnt = 0
    neg_cnt = 0
    tp = 0
    tn = 0
    margins: list[float] = []
    labels: list[int] = []

    for i, (_ctx, _choices, gold) in enumerate(items):
        s_no = scored[2 * i]
        s_yes = scored[2 * i + 1]
        raw_pred = 1 if s_yes[0] > s_no[0] else 0
        norm_pred = 1 if s_yes[1] > s_no[1] else 0
        raw_ok += int(raw_pred == int(gold))
        norm_ok += int(norm_pred == int(gold))
        pred_yes_cnt += norm_pred
        margins.append(float(s_yes[1] - s_no[1]))
        labels.append(int(gold))
        if int(gold) == 1:
            pos_cnt += 1
            tp += int(norm_pred == 1)
        else:
            neg_cnt += 1
            tn += int(norm_pred == 0)

    raw_pct = 100.0 * raw_ok / max(1, n_eval)
    norm_pct = 100.0 * norm_ok / max(1, n_eval)
    ci_raw = wilson_95_ci(raw_ok, n_eval)
    ci_norm = wilson_95_ci(norm_ok, n_eval)
    pred_yes_pct = 100.0 * pred_yes_cnt / max(1, n_eval)
    pos_rate_pct = 100.0 * pos_cnt / max(1, n_eval)
    tpr = tp / float(max(1, pos_cnt))
    tnr = tn / float(max(1, neg_cnt))
    bal_acc_pct = 50.0 * (tpr + tnr)
    auroc = compute_binary_auroc(margins, labels)
    dt = time.perf_counter() - t0

    print(
        f"  [{'BoolQ':15s} | store={int(run_store)} | n={n_eval}/{n_total}] "
        f"acc_norm={norm_pct:5.2f}% [{ci_norm[0]:.1f},{ci_norm[1]:.1f}] | "
        f"bal_acc={bal_acc_pct:5.2f}% | AUROC={auroc:.4f} | pred_yes={pred_yes_pct:5.1f}% "
        f"(pos={pos_rate_pct:5.1f}%) ({dt:.1f}s)",
        flush=True,
    )
    return {
        "task": "BoolQ",
        "hf_repo": hf_repo,
        "split": split,
        "run_store": bool(run_store),
        "n_eval": int(n_eval),
        "n_total": int(n_total),
        "chance_pct": 50.0,
        "pos_rate_pct": round(pos_rate_pct, 2),
        "pred_yes_pct": round(pred_yes_pct, 2),
        "acc_norm_pct": round(norm_pct, 2),
        "acc_norm_ci95": [round(ci_norm[0], 2), round(ci_norm[1], 2)],
        "acc_raw_pct": round(raw_pct, 2),
        "acc_raw_ci95": [round(ci_raw[0], 2), round(ci_raw[1], 2)],
        "balanced_acc_pct": round(bal_acc_pct, 2),
        "auroc": round(auroc, 4),
        "elapsed_sec": round(dt, 2),
    }


@torch.inference_mode()
def eval_l32k_store_ablation(
    model: CalciteV7LM,
    val_mm: np.ndarray,
    *,
    device: str,
    smoke: bool,
) -> dict[str, Any]:
    """Causal `store=True` vs `store=False` ablation on `L32768` (`L512` in smoke)."""
    seq_len = 512 if smoke else 32768
    n_seqs = 2
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    model.eval()
    res: dict[str, float] = {}
    for label, run_st in (("store_on_bpb", True), ("store_off_bpb", False)):
        rng = np.random.default_rng(4242)
        nlls: list[float] = []
        for _ in range(n_seqs):
            xb, yb = sample_memmap_batch(val_mm, 1, seq_len, rng, device)
            with _amp_ctx(use_amp):
                lg = model(xb, run_store=run_st)
            ce = float(
                F.cross_entropy(
                    lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=0
                ).item()
            )
            nlls.append(ce / math.log(2.0))
        res[label] = round(float(np.mean(nlls)), 4)
    res["seq_len"] = float(seq_len)
    res["delta_on_minus_off_bpb"] = round(res["store_on_bpb"] - res["store_off_bpb"], 4)
    print(
        f"  [L{seq_len} Store Ablation] on={res['store_on_bpb']:.4f} vs off={res['store_off_bpb']:.4f} "
        f"(delta={res['delta_on_minus_off_bpb']:+.4f} BPB)",
        flush=True,
    )
    return res


def eval_multidomain_val_dir(
    model: CalciteV7LM,
    val_md_dir: Path,
    *,
    device: str,
    seq_len: int,
    eval_bs: int,
    smoke: bool,
) -> dict[str, Any]:
    out: dict[str, Any] = {"val_md_dir": str(val_md_dir), "domains": {}}
    overall_p = val_md_dir / "val_multidomain.u16.bin"
    bs_use = 4 if smoke else eval_bs
    if not smoke and (bs_use <= 0 or (192 % bs_use) != 0):
        raise ValueError(
            f"eval_bs must be a positive divisor of 192 (ensuring both 192 and 384 divide evenly), got {bs_use}"
        )
    nb_all = 4 if smoke else (384 // bs_use)
    nb_dom = 4 if smoke else (192 // bs_use)

    if overall_p.is_file():
        mm_all = load_utf8_corpus_array(overall_p)
        if len(mm_all) >= seq_len + 2:
            out["overall_val_md_bpb"] = round(
                float(eval_val_memmap_bpb(model, mm_all, seq_len, nb_all, bs_use, device)), 4
            )
    val_sub = val_md_dir / "val"
    if val_sub.is_dir():
        for vp in sorted(val_sub.glob("val_*.u16.bin")):
            dom = vp.name[len("val_") : -len(".u16.bin")]
            mm_d = load_utf8_corpus_array(vp)
            if len(mm_d) >= seq_len + 2:
                bpb = float(eval_val_memmap_bpb(model, mm_d, seq_len, nb_dom, bs_use, device))
                out["domains"][dom] = round(bpb, 4)
    if out["domains"]:
        out["mean_domain_bpb"] = round(float(np.mean(list(out["domains"].values()))), 4)
    print(
        f"  [MultiDomain Val] overall={out.get('overall_val_md_bpb')} | domains={out['domains']}",
        flush=True,
    )
    return out


def eval_live_sinfer(
    model_cpu_base: CalciteV7LM,
    *,
    is_lut: bool,
    device: str,
    smoke: bool,
) -> dict[str, Any]:
    """Benchmarks live `Phase S-Infer` (`GPU CUDA Graphs` + `CPU AVX-512F t1` + `L32K` prefill)."""
    s_infer: dict[str, Any] = {}
    prompt_len = 64 if smoke else 2400

    if device == "cuda" and torch.cuda.is_available():
        _cuda_cleanup()
        m_gpu = copy.deepcopy(model_cpu_base).to("cuda").eval()
        if is_lut:
            m_gpu = accelerate_v7_lut_model(m_gpu, backend="auto", fuse_swiglu=True, inplace=True)
        _set_all_fast_kernels(m_gpu, True)
        if not is_lut and torch.cuda.is_bf16_supported():
            m_gpu = m_gpu.to(dtype=torch.bfloat16)
        eng_gpu = CalciteV7StreamEngine(m_gpu, use_cuda_graph=True)
        s_infer["gpu_cuda_graph_ring512"] = _time_step_decode(
            eng_gpu,
            _make_byte_seq(prompt_len, torch.device("cuda")),
            _make_byte_seq(16 if smoke else 256, torch.device("cuda")),
            repeats=(1 if smoke else 2),
            warmup_bytes=(4 if smoke else 16),
            device_type="cuda",
        )
        if not smoke:
            # Measure L32K prefill latency on GPU (BF16 autocast for BF16 models; OOM fallback to 16K)
            use_amp_pf = (not is_lut) and torch.cuda.is_bf16_supported()
            for pf_len in (32768, 16384):
                seq_pf = _make_byte_seq(pf_len, torch.device("cuda"))
                try:
                    with torch.inference_mode(), _amp_ctx(use_amp_pf):
                        _ = eng_gpu.prefill(seq_pf[:, :1024])
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        _, st32 = eng_gpu.prefill(seq_pf)
                        torch.cuda.synchronize()
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                    s_infer[f"gpu_prefill_l{pf_len // 1024}k_ms"] = round(dt_ms, 2)
                    s_infer[f"gpu_prefill_l{pf_len // 1024}k_state_ram_kb"] = round(
                        float(st32.memory_bytes()) / 1024.0, 2
                    )
                    del seq_pf, st32
                    break
                except torch.cuda.OutOfMemoryError:
                    del seq_pf
                    _cuda_cleanup()
                    s_infer[f"gpu_prefill_l{pf_len // 1024}k_oom"] = True
        del eng_gpu, m_gpu
        _cuda_cleanup()

    orig_th = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        m_cpu = copy.deepcopy(model_cpu_base).cpu().eval()
        if is_lut:
            m_cpu = accelerate_v7_lut_model(m_cpu, backend="auto", fuse_swiglu=True, inplace=False)
            m_cpu.set_fast_kernels(True)
        else:
            m_cpu.set_fast_kernels(False)
        eng_cpu = CalciteV7StreamEngine(m_cpu, use_cuda_graph=False)
        n_cpu_b = 16 if smoke else (128 if is_lut else 64)
        s_infer["cpu_avx512_t1_ring512"] = _time_step_decode(
            eng_cpu,
            _make_byte_seq(prompt_len, torch.device("cpu")),
            _make_byte_seq(n_cpu_b, torch.device("cpu")),
            repeats=(1 if (smoke or not is_lut) else 2),
            warmup_bytes=(4 if smoke else 8),
            device_type="cpu",
        )
        del eng_cpu, m_cpu
    finally:
        torch.set_num_threads(orig_th)

    print(
        f"  [S-Infer] GPU={(s_infer.get('gpu_cuda_graph_ring512') or {}).get('bytes_per_sec')} B/s | "
        f"CPU_t1={(s_infer.get('cpu_avx512_t1_ring512') or {}).get('bytes_per_sec')} B/s | "
        f"prefill_32K={s_infer.get('gpu_prefill_l32k_ms')} ms",
        flush=True,
    )
    return s_infer


def run_scale_eval(args: argparse.Namespace) -> dict[str, Any]:
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    smoke = bool(args.smoke)
    tier = str(args.tier)
    val_bs = 4 if smoke else int(args.val_bs)
    if not smoke and (val_bs <= 0 or (192 % val_bs) != 0):
        raise ValueError(
            f"--val-bs must be a positive divisor of 192 (ensuring both 192 and 384 divide evenly), got {val_bs}"
        )
    n_val_b = 4 if smoke else (384 // val_bs)

    t0 = time.perf_counter()
    _cuda_cleanup()

    # Load clean CPU copy first for S-Infer & FP64 parity, then move working copy to device
    model_cpu, cfg_cpu, info = load_v7_eval_model(
        Path(args.ckpt),
        device="cpu",
        store_max_entries=(16 if smoke else 512),
        accelerate_lut=False,
    )
    is_lut = bool(info["packed_2bit_lut"])
    model, cfg, info_dev = load_v7_eval_model(
        Path(args.ckpt),
        device=device,
        store_max_entries=(16 if smoke else 512),
        accelerate_lut=(bool(args.accelerate_lut) and is_lut),
    )
    info = info_dev

    print(
        f"\n=== [Phase W Eval | {tier}] ckpt={Path(args.ckpt).name} | lut={is_lut} "
        f"| d={info['d_model']} | params={info['n_params']:,} | device={device} ===",
        flush=True,
    )

    internal_res: dict[str, Any] | None = None
    md_val_res: dict[str, Any] | None = None
    l32k_ablation: dict[str, Any] | None = None

    if not args.skip_internal:
        _, val_bin = ensure_phase_k_corpus(DATA_CACHE_DIR)
        val_mm = load_utf8_corpus_array(val_bin)
        tok = ByteBPETokenizer(merges=[])
        seq_len = 128 if smoke else 512
        _, eval_wins, _, _, _ = build_eval_bundles(
            ROOT_DIR, tok, n_eval=(16 if smoke else 150), seq_len=seq_len
        )

        val_bpb_384 = float(eval_val_memmap_bpb(model, val_mm, seq_len, n_val_b, val_bs, device))
        val_bpb_512 = (
            val_bpb_384
            if smoke
            else float(eval_val_memmap_bpb(model, val_mm, seq_len, 64, 8, device))
        )

        # 2*sigma SEM on Val384
        rng_cal = np.random.default_rng(77777)
        use_amp = device == "cuda" and torch.cuda.is_bf16_supported() and (not is_lut)
        bpb_samples: list[float] = []
        with torch.inference_mode():
            for _ in range(n_val_b):
                xb_v, yb_v = sample_memmap_batch(val_mm, val_bs, seq_len, rng_cal, device)
                with _amp_ctx(use_amp):
                    lg_v = model(xb_v)
                ce_v = float(
                    F.cross_entropy(
                        lg_v.float().reshape(-1, lg_v.size(-1)), yb_v.reshape(-1), ignore_index=0
                    ).item()
                )
                bpb_samples.append(ce_v / math.log(2.0))
        arr_b = np.asarray(bpb_samples, dtype=np.float64)
        sem = float(arr_b.std(ddof=1) / math.sqrt(len(arr_b))) if len(arr_b) > 1 else 0.0

        ow6 = eval_openweb_6domains_any_byte_lm(
            model, eval_wins, device, batch_size=(4 if smoke else val_bs)
        )
        assert float(ow6["max_mid_utf8_split_pct"]) == 0.0
        ow6_regimes = {
            k: round(float(v["byte_bpb"]), 4) for k, v in (ow6.get("regimes") or {}).items()
        }

        extrap = eval_length_extrapolation_bpb(
            model,
            val_mm,
            device=device,
            l_in=seq_len,
            l_ood=(256 if smoke else 2048),
            n_batches=(2 if smoke else 8),
            batch_size_ood=(2 if smoke else 4),
            reuse_l_in_bpb=val_bpb_384,
        )
        long_ctx = _eval_long_context_safe(
            model, val_mm, device=device, lengths=(256, 512) if smoke else (2048, 8192, 32768)
        )
        l32k_ablation = eval_l32k_store_ablation(model, val_mm, device=device, smoke=smoke)
        icl = eval_zero_shot_icl(model, device=device, n_samples=(4 if smoke else 24), k_shots=4)
        para = eval_paraphrase_suite(
            model,
            val_mm,
            device=device,
            lengths=(256, 512) if smoke else (512, 1500, 4096, 8192),
            n_samples=(4 if smoke else 16),
            val_len=(4 if smoke else 8),
        )
        store_diag = _probe_store_alive(model, val_mm, seq_len, device)

        total_n_params = int(info["n_params"]) + int(
            (info.get("footprint") or {}).get("packed_weights_count", 0)
        )
        rope_32k_kb = compute_dynamic_rope_32k_kb(tier, total_n_params, smoke=smoke)
        cache_info = _compute_v7_32k_cache_info(
            model, cfg, "v7_ring", val_mm, device, smoke, rope_32k_kb
        )
        parity_info = (
            None
            if is_lut
            else _audit_s2_stream_parity(model, "r4_puredp_ptrv6", val_mm, device, smoke=smoke)
        )

        if args.val_md_dir and Path(args.val_md_dir).is_dir():
            md_val_res = eval_multidomain_val_dir(
                model,
                Path(args.val_md_dir),
                device=device,
                seq_len=seq_len,
                eval_bs=val_bs,
                smoke=smoke,
            )

        print(
            f"  [INTERNAL {tier}] Val384={val_bpb_384:.4f} (Val512={val_bpb_512:.4f}, 2s={2*sem:.4f}) | "
            f"OW6={ow6['mean_openweb_bpb']:.4f} | L2K={extrap.get('bpb_L256' if smoke else 'bpb_L2048')} | "
            f"L8K={(long_ctx.get('L_8192') or {}).get('bpb')} | "
            f"L32K={(long_ctx.get('L_32768') or {}).get('bpb')} | "
            f"ICL={icl['mean_byte_acc_pct']}% | 32K_KB={cache_info['cache_32k_kb_bf16']} "
            f"({cache_info['compression_vs_rope_x']}x vs RoPE {rope_32k_kb} KB)",
            flush=True,
        )
        internal_res = {
            "val_bpb_384": round(val_bpb_384, 4),
            "val_bpb_512": round(val_bpb_512, 4),
            "two_sigma_bpb": round(2.0 * sem, 5),
            "openweb_6": ow6,
            "ow6_regimes": ow6_regimes,
            "extrap": extrap,
            "long_context": long_ctx,
            "l32k_store_ablation": l32k_ablation,
            "zero_shot_icl": icl,
            "zero_shot_paraphrase": para,
            "store_diag": store_diag,
            "cache_32k": cache_info,
            "streaming_parity": parity_info,
            "multidomain_val": md_val_res,
        }
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    external_res: dict[str, Any] = {}
    store_ablation: dict[str, Any] = {}
    gsm8k_res: dict[str, Any] | None = None

    if not args.skip_external:
        max_n = 8 if smoke else args.max_per_task
        tasks = _load_external_tasks(max_n, seed=int(args.seed))
        bs = 4 if smoke else int(args.eval_bs)

        for name in ("ARC-Easy", "ARC-Challenge", "HellaSwag", "PIQA", "WinoGrande"):
            hf_repo, split, n_tot, items = tasks[name]
            external_res[name] = eval_mc_task(
                model,
                items,
                task_name=name,
                hf_repo=hf_repo,
                split=split,
                n_total=n_tot,
                device=device,
                batch_size=bs,
                run_store=True,
            )

        # Mandatory calibrated BoolQ with AUROC + balanced_acc + pred_yes_pct
        hf_repo, split, n_tot, bq_items = tasks["BoolQ"]
        external_res["BoolQ"] = eval_boolq_calibrated(
            model,
            bq_items,
            hf_repo=hf_repo,
            split=split,
            n_total=n_tot,
            device=device,
            batch_size=bs,
            run_store=True,
        )

        hf_repo, split, n_tot, lb_pairs = tasks["LAMBADA"]
        external_res["LAMBADA"] = eval_lambada(
            model, lb_pairs, hf_repo=hf_repo, split=split, n_total=n_tot, device=device, batch_size=bs
        )

        if not args.skip_store_ablation:
            n_abl = 8 if smoke else 200
            for abl_name in ("ARC-Easy", "HellaSwag"):
                hf_repo, split, n_tot, items = tasks[abl_name]
                sub = items[:n_abl]
                r_on = eval_mc_task(
                    model, sub, task_name=f"{abl_name}_st1", hf_repo=hf_repo,
                    split=split, n_total=n_tot, device=device, batch_size=bs, run_store=True,
                )
                r_off = eval_mc_task(
                    model, sub, task_name=f"{abl_name}_st0", hf_repo=hf_repo,
                    split=split, n_total=n_tot, device=device, batch_size=bs, run_store=False,
                )
                store_ablation[abl_name] = {
                    "n_eval": len(sub),
                    "store_on_acc_norm_pct": r_on["acc_norm_pct"],
                    "store_off_acc_norm_pct": r_off["acc_norm_pct"],
                    "delta_store_pp": round(r_on["acc_norm_pct"] - r_off["acc_norm_pct"], 2),
                }

        if not args.skip_gsm8k:
            gsm8k_res = eval_gsm8k_system1_greedy(
                model,
                device=device,
                n_samples=(4 if smoke else int(args.gsm8k_samples)),
                max_new_bytes=(24 if smoke else 128),
            )

    sync_if_cuda(device)
    peak_mb = (
        round(float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)), 2)
        if device == "cuda" and torch.cuda.is_available()
        else 0.0
    )

    del model
    _cuda_cleanup()

    sinfer_res: dict[str, Any] | None = None
    if not args.skip_sinfer:
        sinfer_res = eval_live_sinfer(model_cpu, is_lut=is_lut, device=device, smoke=smoke)
    del model_cpu, cfg_cpu
    _cuda_cleanup()

    payload: dict[str, Any] = {
        "phase": "Phase_W_Scale_V7_Eval",
        "tier": tier,
        "smoke": smoke,
        "device": device,
        "model_info": info,
        "peak_alloc_mb": peak_mb,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "internal": internal_res,
        "external": external_res,
        "store_ablation_external": store_ablation,
        "gsm8k_system1_zero_shot": gsm8k_res,
        "s_infer_live": sinfer_res,
    }
    save_json_atomic(args.out, payload)
    print(
        f"[Phase W Eval DONE | {tier}] saved -> {args.out} | peak={peak_mb:.1f} MB | "
        f"{payload['elapsed_sec']}s",
        flush=True,
    )
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Tier-aware Phase W evaluator for Calcite v7-Minimal.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tier", default="S3_85M", choices=("S1_5M", "S2_25M", "S3_85M"))
    ap.add_argument("--val-md-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-per-task", type=int, default=None)
    ap.add_argument("--gsm8k-samples", type=int, default=200)
    ap.add_argument("--val-bs", type=int, default=8, help="Must divide 192 (and therefore 384, e.g. 8 or 16).")
    ap.add_argument("--eval-bs", type=int, default=12, help="Batch size for external MC tasks.")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--skip-internal", action="store_true")
    ap.add_argument("--skip-external", action="store_true")
    ap.add_argument("--skip-store-ablation", action="store_true")
    ap.add_argument("--skip-gsm8k", action="store_true")
    ap.add_argument("--skip-sinfer", action="store_true")
    ap.add_argument("--accelerate-lut", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_scale_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
