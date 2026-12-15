"""
Phase X4 Comprehensive Evaluator for `Calcite-X` (`scripts/phase_x/eval_calcite_x.py`).

Evaluates any `CalciteXLM` checkpoint (`BF16` or hybrid `2-bit LUT + INT8 Host-RAM Engram`)
using exact Phase T / Phase W canonical metrics so results compare 1-to-1 with:
  - `Calcite v7 S2_25M` (Phase T, 1.28 GB)
  - `Calcite v7 S3_85M` (Phase W, 2.00 GB)

Suite:
  1. Internal + Multi-Domain + 32K Long-Context:
     `Val384` (24x16 + 2*sigma), `Val512` (64x8), `ValMD384` + all 6 per-domain val splits,
     `OW6` (0.00% mid-UTF8), `extrap L2048` (32 seqs), `long_context L2048/L8192/L32768`,
     `4-shot ICL`, `Paraphrase Needle/OV/Trap`, `StoreForwardDiagnostics`, `32K` cache audit,
     and `FP64` streaming parity (`CalciteXStreamEngine`).
  2. External Zero-Shot Benchmarks:
     `ARC-Easy (2,376)`, `ARC-Challenge (1,172)`, `PIQA (1,838)`, `HellaSwag (1,000)`,
     `WinoGrande (1,267)`, `BoolQ (1,000 + AUROC & pred_yes_pct)`, `LAMBADA-OpenAI (500)`.
  3. Full `n=1000` Causal `DensePtrV6Store` ablation on `HellaSwag` (`store=on` vs `off`,
     exact paired McNemar `p`-value) + optional paired McNemar vs reference `Calcite v7` ckpt.
  4. Hybrid Footprint & Live Streaming Speed (`CalciteXStreamEngine` on GPU & CPU).
"""

from __future__ import annotations

import argparse
import gc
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
from calcite_v7 import accelerate_v7_lut_model  # noqa: E402
from calcite_x import (  # noqa: E402
    CalciteXConfig,
    CalciteXLM,
    CalciteXStreamEngine,
    apply_calcite_x_ternary_qat,
    compute_calcite_x_hybrid_footprint,
    compute_calcite_x_state_cache_kb,
    pack_calcite_x_hybrid_2bit_int8,
)
from experiments.cram_gsm8k.gsm8k_cram_solver import wilson_95_ci  # noqa: E402
from scripts.phase_q.run_phase_q_stage3_tournament import (  # noqa: E402
    TIER_SPECS,
    _eval_long_context_safe,
    _get_rope_32k_kb,
)
from scripts.phase_r.eval_phase_t_external import (  # noqa: E402
    _enc_bytes,
    _load_external_tasks,
    load_v7_eval_model,
    score_continuation_logprobs,
)
from scripts.phase_r.run_phase_t0_pretrain_velocity import (  # noqa: E402
    _amp_ctx,
    _probe_store_alive,
)
from scripts.phase_x.run_phase_x1_lang_tournament import (  # noqa: E402
    DOMAIN_WEIGHTS,
    MULTIDOMAIN_DIR,
    eval_memmap_per_seq_bpb,
)
from scripts.phase_x.run_phase_x3_s2_showdown import _mcnemar_exact_p  # noqa: E402


def _cuda_cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def load_calcite_x_eval_model(
    ckpt_path: Path,
    *,
    device: str,
    store_max_entries: int = 512,
    accelerate_lut: bool = False,
    host_offload_engram: bool = True,
) -> tuple[CalciteXLM, CalciteXConfig, dict[str, Any]]:
    src = Path(ckpt_path)
    assert src.is_file(), f"Missing checkpoint: {src}"
    blob = torch.load(src, map_location="cpu", weights_only=False)
    cfg = CalciteXConfig.from_dict(blob["cfg"])
    cfg.store_max_entries = int(store_max_entries)
    if device == "cpu":
        cfg.use_fast_kernels = False

    is_lut = bool(blob.get("packed_2bit_lut", False))
    is_int8_engram = bool(blob.get("packed_int8_engram", False))

    base = CalciteXLM(cfg).cpu().float().eval()
    if is_lut:
        base.set_fast_kernels(False)
        apply_calcite_x_ternary_qat(base)
        model = pack_calcite_x_hybrid_2bit_int8(
            base, host_offload_engram=bool(host_offload_engram)
        ).eval()
        model.load_state_dict(blob["state_dict"], strict=True)
        model = model.to(device).eval()
        if accelerate_lut:
            model = accelerate_v7_lut_model(model, backend="auto", fuse_swiglu=True, inplace=True)
        model.set_fast_kernels(device == "cuda")
        fp_info = compute_calcite_x_hybrid_footprint(model)
    else:
        model = base
        clean_sd = {}
        for k, v in blob["state_dict"].items():
            ck = k.replace("._orig_mod.", ".")
            if ck.startswith("_orig_mod."):
                ck = ck[len("_orig_mod.") :]
            clean_sd[ck] = v
        model.load_state_dict(clean_sd, strict=True)
        model = model.to(device).eval()
        fp_info = None

    p_info = model.count_params_breakdown()
    info = {
        "ckpt_path": str(src),
        "packed_2bit_lut": is_lut,
        "packed_int8_engram": is_int8_engram,
        "d_model": int(cfg.d_model),
        "n_layers": int(cfg.n_layers),
        "params": p_info,
        "footprint": fp_info,
        "ckpt_meta": blob.get("meta") or {},
    }
    return model, cfg, info


def _compute_auroc(scores: list[float], labels: list[int]) -> float:
    """Exact rank-based Mann-Whitney AUROC without external deps."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return float(wins / (len(pos) * len(neg)))


def _eval_mc_detailed(
    model: Any,
    items: list[tuple[str, list[Any], int]],
    *,
    task_name: str,
    hf_repo: str,
    split: str,
    n_total: int,
    device: str,
    batch_size: int = 16,
    run_store: bool = True,
) -> tuple[dict[str, Any], list[bool]]:
    t0 = time.perf_counter()
    flat_pairs: list[tuple[list[int], list[int]]] = []
    offsets: list[tuple[int, int, int]] = []
    for ctx_str, choices, gold_idx in items:
        st = len(flat_pairs)
        for ch in choices:
            if isinstance(ch, tuple):
                c_j, t_j = ch
                flat_pairs.append((_enc_bytes(str(c_j)), _enc_bytes(str(t_j))))
            else:
                flat_pairs.append((_enc_bytes(ctx_str), _enc_bytes(str(ch))))
        offsets.append((st, len(flat_pairs), int(gold_idx)))

    scored = score_continuation_logprobs(
        model, flat_pairs, device=device, batch_size=batch_size, run_store=run_store
    )
    raw_hits: list[bool] = []
    norm_hits: list[bool] = []
    chance_sum = 0.0
    yes_preds = 0
    boolq_margins: list[float] = []
    boolq_labels: list[int] = []

    for st, en, gold in offsets:
        cands = scored[st:en]
        r_pred = max(range(len(cands)), key=lambda j: cands[j][0])
        n_pred = max(range(len(cands)), key=lambda j: cands[j][1])
        raw_hits.append(r_pred == gold)
        norm_hits.append(n_pred == gold)
        chance_sum += 1.0 / float(max(1, len(cands)))
        if task_name == "BoolQ" and len(cands) == 2:
            yes_preds += int(n_pred == 1)
            boolq_margins.append(float(cands[1][1] - cands[0][1]))
            boolq_labels.append(int(gold))

    n_eval = len(items)
    n_norm = sum(norm_hits)
    n_raw = sum(raw_hits)
    norm_pct = 100.0 * n_norm / max(1, n_eval)
    raw_pct = 100.0 * n_raw / max(1, n_eval)
    ci_norm = wilson_95_ci(n_norm, n_eval)
    dt = time.perf_counter() - t0

    extra_s = ""
    extra_d: dict[str, Any] = {}
    if task_name == "BoolQ" and boolq_margins:
        auroc = _compute_auroc(boolq_margins, boolq_labels)
        yes_pct = 100.0 * yes_preds / max(1, n_eval)
        extra_d["auroc"] = round(auroc, 4)
        extra_d["pred_yes_pct"] = round(yes_pct, 2)
        extra_s = f" | AUROC={auroc:.4f} | yes={yes_pct:.1f}%"

    print(
        f"  [{task_name:15s} | st={int(run_store)} | n={n_eval}/{n_total}] "
        f"acc_norm={norm_pct:5.2f}% [{ci_norm[0]:.1f},{ci_norm[1]:.1f}] | "
        f"acc_raw={raw_pct:5.2f}%{extra_s} ({dt:.1f}s)",
        flush=True,
    )
    out = {
        "task": task_name,
        "hf_repo": hf_repo,
        "split": split,
        "run_store": bool(run_store),
        "n_eval": int(n_eval),
        "n_total": int(n_total),
        "chance_pct": round(100.0 * chance_sum / max(1, n_eval), 2),
        "acc_norm_pct": round(norm_pct, 2),
        "acc_norm_ci95": [round(ci_norm[0], 2), round(ci_norm[1], 2)],
        "acc_raw_pct": round(raw_pct, 2),
        "elapsed_sec": round(dt, 2),
        **extra_d,
    }
    return out, norm_hits


def _eval_lambada_detailed(
    model: Any,
    pairs: list[tuple[list[int], list[int]]],
    *,
    hf_repo: str,
    split: str,
    n_total: int,
    device: str,
    batch_size: int = 16,
) -> tuple[dict[str, Any], list[bool]]:
    t0 = time.perf_counter()
    scored = score_continuation_logprobs(
        model, pairs, device=device, batch_size=batch_size, run_store=True
    )
    hits = [bool(ex) for _, _, ex in scored]
    n_eval = len(hits)
    tot_nll = -sum(slp for slp, _, _ in scored)
    tot_bytes = sum(len(tgt) for _, tgt in pairs)
    bpb = (tot_nll / max(1, tot_bytes)) / math.log(2.0)
    word_ppl = math.exp(min(50.0, tot_nll / max(1, n_eval)))
    acc_pct = 100.0 * sum(hits) / max(1, n_eval)
    ci = wilson_95_ci(sum(hits), n_eval)
    dt = time.perf_counter() - t0
    print(
        f"  [{'LAMBADA-OpenAI':15s} | n={n_eval}/{n_total}] "
        f"exact={acc_pct:5.2f}% [{ci[0]:.1f},{ci[1]:.1f}] | "
        f"target_bpb={bpb:.4f} | word_ppl={word_ppl:.2f} ({dt:.1f}s)",
        flush=True,
    )
    return (
        {
            "task": "LAMBADA-OpenAI",
            "hf_repo": hf_repo,
            "split": split,
            "n_eval": int(n_eval),
            "n_total": int(n_total),
            "exact_match_pct": round(acc_pct, 2),
            "exact_match_ci95": [round(ci[0], 2), round(ci[1], 2)],
            "target_bpb": round(bpb, 4),
            "word_ppl": round(word_ppl, 2),
            "elapsed_sec": round(dt, 2),
        },
        hits,
    )


@torch.no_grad()
def _audit_fp64_stream_parity(cfg: CalciteXConfig, state_dict: dict[str, torch.Tensor]) -> dict[str, Any]:
    m_cpu = CalciteXLM(cfg).cpu().double().eval()
    m_cpu.set_fast_kernels(False)
    clean_sd = {k.replace("._orig_mod.", "."): v.double() for k, v in state_dict.items()}
    m_cpu.load_state_dict(clean_sd, strict=True)
    x = torch.tensor([[b + 3 for b in "Calcite-X FP64 parity: Привет мир! 2+2=4 repeat 2+2=4\n".encode("utf-8")]])
    par = m_cpu(x, run_store=True)
    eng = CalciteXStreamEngine(m_cpu)
    st, state = eng.prefill(x, return_all_logits=True)
    diff = float((par - st).abs().max().item())
    return {
        "fp64_max_abs_diff": diff,
        "stream_bytes_per_seq": int(state.memory_bytes()),
        "passed_lt_1e10": bool(diff < 1e-10),
    }


@torch.no_grad()
def _bench_stream_speed(model: CalciteXLM, device: str, n_steps: int = 128) -> dict[str, Any]:
    eng = CalciteXStreamEngine(model)
    prompt = torch.tensor([[b + 3 for b in ("The capital of France is Paris. " * 6).encode("utf-8")]], device=device)
    _, state = eng.prefill(prompt, return_all_logits=False)
    tok = torch.tensor([ord("a") + 3], device=device, dtype=torch.long)
    # Warmup
    for _ in range(16):
        _, state = eng.step(tok, state)
    sync_if_cuda(device)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        _, state = eng.step(tok, state)
    sync_if_cuda(device)
    dt = time.perf_counter() - t0
    return {
        "device": device,
        "n_steps": int(n_steps),
        "bytes_per_sec": round(n_steps / max(1e-6, dt), 2),
        "ms_per_byte": round((dt * 1000.0) / max(1, n_steps), 3),
        "runtime_state_kb": round(state.memory_bytes() / 1024.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase X4 Calcite-X Comprehensive Evaluator")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ref-v7-ckpt", type=Path, default=None, help="Optional Phase T/W Calcite v7 ckpt for paired McNemar.")
    ap.add_argument("--eval-bs", type=int, default=16)
    ap.add_argument("--max-per-task", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--accelerate-lut", action="store_true")
    ap.add_argument("--skip-internal", action="store_true")
    ap.add_argument("--skip-external", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    smoke = bool(args.smoke)
    t0 = time.perf_counter()
    _cuda_cleanup()

    model, cfg, info = load_calcite_x_eval_model(
        args.ckpt,
        device=device,
        store_max_entries=(16 if smoke else 512),
        accelerate_lut=bool(args.accelerate_lut),
    )
    print(
        f"\n=== [Calcite-X Eval] ckpt={args.ckpt.name} | lut={info['packed_2bit_lut']} | "
        f"active={info['params']['active_dense_params']:,} | sparse={info['params']['sparse_engram_params']:,} | "
        f"device={device} ===",
        flush=True,
    )

    internal_res: dict[str, Any] | None = None
    if not args.skip_internal:
        _, val_bin = ensure_phase_k_corpus(DATA_CACHE_DIR)
        val_mm = load_utf8_corpus_array(val_bin)
        val_md_mm = load_utf8_corpus_array(MULTIDOMAIN_DIR / "val_multidomain.u16.bin")
        dom_val_mms = {
            d: load_utf8_corpus_array(MULTIDOMAIN_DIR / "val" / f"val_{d}.u16.bin")
            for d in sorted(DOMAIN_WEIGHTS.keys())
            if (MULTIDOMAIN_DIR / "val" / f"val_{d}.u16.bin").is_file()
        }
        tok = ByteBPETokenizer(merges=[])
        seq_len = 128 if smoke else 512
        _, eval_wins, _, _, _ = build_eval_bundles(
            ROOT_DIR, tok, n_eval=(16 if smoke else 150), seq_len=seq_len
        )

        n_val_b = 4 if smoke else 24
        val_bs = 4 if smoke else 16
        val_bpb_384 = float(eval_val_memmap_bpb(model, val_mm, seq_len, n_val_b, val_bs, device))
        val_bpb_512 = (
            val_bpb_384
            if smoke
            else float(eval_val_memmap_bpb(model, val_mm, seq_len, 64, 8, device))
        )
        val_md_384 = float(eval_val_memmap_bpb(model, val_md_mm, seq_len, n_val_b, val_bs, device))

        per_domain_bpb: dict[str, float] = {}
        for d_name, d_mm in dom_val_mms.items():
            db, _, _ = eval_memmap_per_seq_bpb(
                model, d_mm, n_seqs=(8 if smoke else 64), seq_len=seq_len, eval_bs=val_bs, seed=args.seed + 2000, device=device
            )
            per_domain_bpb[d_name] = round(db, 4)

        # 2*sigma SEM on Val384
        rng_cal = np.random.default_rng(77777)
        use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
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

        ow6 = eval_openweb_6domains_any_byte_lm(model, eval_wins, device, batch_size=(4 if smoke else 16))
        assert float(ow6["max_mid_utf8_split_pct"]) == 0.0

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

        rope_32k_kb = _get_rope_32k_kb(TIER_SPECS["S2_25M"], smoke=smoke)
        cache_32k_kb = compute_calcite_x_state_cache_kb(cfg, seq_len=32768, dtype_bytes=2)
        parity_info = (
            None
            if info["packed_2bit_lut"]
            else _audit_fp64_stream_parity(
                cfg, torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
            )
        )
        stream_bench = _bench_stream_speed(model, device=device, n_steps=(16 if smoke else 128))

        print(
            f"  [INTERNAL] Val384={val_bpb_384:.4f} (Val512={val_bpb_512:.4f}, 2s={2*sem:.4f}) | "
            f"ValMD384={val_md_384:.4f} | OW6={ow6['mean_openweb_bpb']:.4f} | "
            f"L2K={extrap.get('bpb_L256' if smoke else 'bpb_L2048')} | "
            f"L8K={(long_ctx.get('L_8192') or {}).get('bpb')} | L32K={(long_ctx.get('L_32768') or {}).get('bpb')} | "
            f"ICL={icl['mean_byte_acc_pct']}% | 32K_KB={cache_32k_kb:.2f} ({rope_32k_kb/cache_32k_kb:.1f}x) | "
            f"stream={stream_bench['bytes_per_sec']} B/s",
            flush=True,
        )
        internal_res = {
            "val_bpb_384": round(val_bpb_384, 4),
            "val_bpb_512": round(val_bpb_512, 4),
            "two_sigma_bpb": round(2.0 * sem, 5),
            "val_md_bpb_384": round(val_md_384, 4),
            "per_domain_val_md_bpb": per_domain_bpb,
            "openweb_6": ow6,
            "extrap": extrap,
            "long_context": long_ctx,
            "zero_shot_icl": icl,
            "zero_shot_paraphrase": para,
            "store_diag": store_diag,
            "cache_32k_kb_bf16": round(cache_32k_kb, 2),
            "rope_32k_kb": round(rope_32k_kb, 2),
            "compression_vs_rope_x": round(rope_32k_kb / max(1e-6, cache_32k_kb), 1),
            "fp64_streaming_parity": parity_info,
            "stream_speed": stream_bench,
        }

    external_res: dict[str, Any] = {}
    cand_vecs: dict[str, list[bool]] = {}
    store_ablation_hs: dict[str, Any] = {}
    paired_vs_ref: dict[str, Any] = {}

    if not args.skip_external:
        max_n = 8 if smoke else args.max_per_task
        tasks = _load_external_tasks(max_n, seed=int(args.seed))
        bs = 4 if smoke else int(args.eval_bs)

        for name in ("ARC-Easy", "ARC-Challenge", "HellaSwag", "PIQA", "BoolQ", "WinoGrande"):
            hf_repo, split, n_tot, items = tasks[name]
            r_dict, hits = _eval_mc_detailed(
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
            external_res[name] = r_dict
            cand_vecs[name] = hits

        hf_repo, split, n_tot, lb_pairs = tasks["LAMBADA"]
        lb_dict, lb_hits = _eval_lambada_detailed(
            model, lb_pairs, hf_repo=hf_repo, split=split, n_total=n_tot, device=device, batch_size=bs
        )
        external_res["LAMBADA"] = lb_dict
        cand_vecs["LAMBADA"] = lb_hits

        # Full n=1000 causal DensePtrV6Store ablation on HellaSwag (matches Phase W protocol)
        hf_repo, split, n_tot, hs_items = tasks["HellaSwag"]
        hs_off_dict, hs_off_hits = _eval_mc_detailed(
            model,
            hs_items,
            task_name="HellaSwag_st0",
            hf_repo=hf_repo,
            split=split,
            n_total=n_tot,
            device=device,
            batch_size=bs,
            run_store=False,
        )
        mc_st = _mcnemar_exact_p(cand_vecs["HellaSwag"], hs_off_hits)
        store_ablation_hs = {
            "n_eval": len(hs_items),
            "store_on_acc_norm_pct": external_res["HellaSwag"]["acc_norm_pct"],
            "store_off_acc_norm_pct": hs_off_dict["acc_norm_pct"],
            "delta_store_pp": round(
                external_res["HellaSwag"]["acc_norm_pct"] - hs_off_dict["acc_norm_pct"], 2
            ),
            "mcnemar": mc_st,
        }

        # Optional exact paired McNemar against a reference Calcite v7 checkpoint (`S2_25M` or `S3_85M`)
        if args.ref_v7_ckpt is not None and Path(args.ref_v7_ckpt).is_file():
            del model
            _cuda_cleanup()
            print(f"\n  [Paired Audit] Loading reference Calcite v7 ckpt: {args.ref_v7_ckpt}", flush=True)
            ref_model, _, _ = load_v7_eval_model(
                args.ref_v7_ckpt, device=device, store_max_entries=(16 if smoke else 512)
            )
            for name in ("ARC-Easy", "ARC-Challenge", "HellaSwag", "PIQA", "WinoGrande"):
                hf_repo, split, n_tot, items = tasks[name]
                ref_d, ref_hits = _eval_mc_detailed(
                    ref_model, items, task_name=f"REF_{name}", hf_repo=hf_repo, split=split, n_total=n_tot, device=device, batch_size=bs, run_store=True
                )
                paired_vs_ref[name] = {
                    "calcite_x_pct": external_res[name]["acc_norm_pct"],
                    "ref_v7_pct": ref_d["acc_norm_pct"],
                    "delta_pp": round(external_res[name]["acc_norm_pct"] - ref_d["acc_norm_pct"], 2),
                    "mcnemar": _mcnemar_exact_p(cand_vecs[name], ref_hits),
                }
            hf_repo, split, n_tot, lb_pairs = tasks["LAMBADA"]
            ref_lb, ref_lb_hits = _eval_lambada_detailed(
                ref_model, lb_pairs, hf_repo=hf_repo, split=split, n_total=n_tot, device=device, batch_size=bs
            )
            paired_vs_ref["LAMBADA"] = {
                "calcite_x_pct": external_res["LAMBADA"]["exact_match_pct"],
                "ref_v7_pct": ref_lb["exact_match_pct"],
                "calcite_x_word_ppl": external_res["LAMBADA"]["word_ppl"],
                "ref_v7_word_ppl": ref_lb["word_ppl"],
                "mcnemar": _mcnemar_exact_p(cand_vecs["LAMBADA"], ref_lb_hits),
            }
            del ref_model
            _cuda_cleanup()

    payload = {
        "phase": "Phase_X4_CalciteX_Comprehensive_Eval",
        "smoke": smoke,
        "device": device,
        "model_info": info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "internal": internal_res,
        "external": external_res,
        "hellaswag_store_ablation_full": store_ablation_hs,
        "paired_mcnemar_vs_ref_v7": paired_vs_ref,
    }
    save_json_atomic(args.out, payload)
    print(f"\n[Calcite-X Eval DONE] saved -> {args.out} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
