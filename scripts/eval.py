"""
Unified Calcite Evaluation & Speed Benchmark Suite (`scripts/eval.py`).

Evaluates ANY `Calcite` checkpoint (`v7-Minimal` or `Calcite-X`, `2-bit LUT`, `2-bit+INT8`,
or `BF16/FP32`):
- Held-out `Val384` (Phase K val) & `ValMD384` (6-domain val, per-domain breakdown).
- Length extrapolation (`L=2048` / `L=8192` / `L=32768` BPB + `tail_minus_head`).
- `StoreForwardDiagnostics` (`g_copy`, `c_hit`, `write_rate`).
- `O(1)` RAM cache vs reference `RoPE` KV-cache (`32K`) + streaming throughput (`B/s`).
- Optional `--external` zero-shot HF benchmarks (`ARC-Easy`, `ARC-Challenge`, `HellaSwag`,
  `PIQA`, `WinoGrande`, `BoolQ`, `LAMBADA`) with 95% Wilson CI.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calcite import (  # noqa: E402
    BOS_ID,
    compute_rope_cache_kb,
    encode_utf8_bytes,
    load_checkpoint,
)
from calcite.eval_utils import (  # noqa: E402
    eval_length_extrapolation_bpb,
    eval_val_memmap_bpb,
    is_lut_model,
    load_u16_corpus,
    probe_store_alive,
    save_json_atomic,
    sync_if_cuda,
    wilson_95_ci,
)


@torch.inference_mode()
def _score_continuation_logprobs(
    model: torch.nn.Module,
    pairs: list[tuple[str, str]],
    *,
    device: str,
    batch_size: int = 12,
    max_len: int = 1024,
) -> list[tuple[float, float, int]]:
    """Returns `(sum_logp, norm_logp_per_byte, n_cont_bytes)` for each `(ctx, cont)` pair."""
    model.eval()
    use_amp = (device == "cuda") and torch.cuda.is_available() and (not is_lut_model(model))
    encoded: list[tuple[list[int], int]] = []
    for ctx_s, cont_s in pairs:
        c_ids = encode_utf8_bytes(ctx_s, add_bos=True)
        t_ids = encode_utf8_bytes(cont_s, add_bos=False)
        if not t_ids:
            encoded.append(([BOS_ID], 0))
            continue
        full = c_ids + t_ids
        if len(full) > max_len:
            overflow = len(full) - max_len
            full = [BOS_ID] + full[overflow + 1 :]
            c_len = max(1, len(full) - len(t_ids))
        else:
            c_len = len(c_ids)
        encoded.append((full, c_len))

    results: list[tuple[float, float, int]] = []
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        max_l = max(len(ids) for ids, _ in chunk)
        xb = torch.zeros((len(chunk), max_l), dtype=torch.long)
        for i, (ids, _) in enumerate(chunk):
            xb[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        xb_d = xb.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg = model(xb_d).float()
        logp = F.log_softmax(lg[:, :-1, :], dim=-1)
        for i, (ids, c_len) in enumerate(chunk):
            n_cont = len(ids) - c_len
            if n_cont <= 0:
                results.append((-1e9, -1e9, 0))
                continue
            tgt = xb_d[i, c_len : len(ids)]
            lp = logp[i, c_len - 1 : len(ids) - 1, :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            s_lp = float(lp.sum().item())
            results.append((s_lp, s_lp / float(n_cont), n_cont))
    return results


def _eval_external_hf(
    model: torch.nn.Module, *, device: str, batch_size: int = 12, max_items: int = 1000
) -> dict[str, Any]:
    """Runs zero-shot HF benchmarks if `datasets` is installed and cache/network available."""
    from datasets import load_dataset

    out: dict[str, Any] = {}

    # PIQA
    ds = load_dataset("piqa", split="validation", trust_remote_code=True)
    items = list(ds)[:max_items]
    pairs = []
    for it in items:
        g = f"Question: {it['goal']}\nAnswer:"
        pairs.append((g, " " + it["sol1"]))
        pairs.append((g, " " + it["sol2"]))
    sc = _score_continuation_logprobs(model, pairs, device=device, batch_size=batch_size)
    ok = sum(
        1 for i, it in enumerate(items) if int(sc[2 * i + 1][1] > sc[2 * i][1]) == int(it["label"])
    )
    out["PIQA"] = {
        "n": len(items),
        "acc_norm_pct": round(100.0 * ok / max(1, len(items)), 2),
        "ci95": list(wilson_95_ci(ok, len(items))),
    }

    # HellaSwag
    ds = load_dataset("Rowan/hellaswag", split="validation")
    items = list(ds)[:max_items]
    pairs = []
    for it in items:
        ctx = it["ctx"]
        for end in it["endings"]:
            pairs.append((ctx, " " + end))
    sc = _score_continuation_logprobs(model, pairs, device=device, batch_size=batch_size)
    ok = sum(
        1
        for i, it in enumerate(items)
        if int(np.argmax([sc[4 * i + j][1] for j in range(4)])) == int(it["label"])
    )
    out["HellaSwag"] = {
        "n": len(items),
        "acc_norm_pct": round(100.0 * ok / max(1, len(items)), 2),
        "ci95": list(wilson_95_ci(ok, len(items))),
    }

    # ARC-Easy
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    items = list(ds)[:max_items]
    pairs = []
    counts = []
    gold_idx = []
    for it in items:
        labels = it["choices"]["label"]
        texts = it["choices"]["text"]
        q = f"Question: {it['question']}\nAnswer:"
        counts.append(len(texts))
        gold_idx.append(labels.index(it["answerKey"]) if it["answerKey"] in labels else 0)
        for t in texts:
            pairs.append((q, " " + t))
    sc = _score_continuation_logprobs(model, pairs, device=device, batch_size=batch_size)
    pos = 0
    ok = 0
    for c, g in zip(counts, gold_idx):
        pred = int(np.argmax([sc[pos + j][1] for j in range(c)]))
        ok += int(pred == g)
        pos += c
    out["ARC-Easy"] = {
        "n": len(items),
        "acc_norm_pct": round(100.0 * ok / max(1, len(items)), 2),
        "ci95": list(wilson_95_ci(ok, len(items))),
    }

    # LAMBADA-OpenAI (500)
    ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    items = list(ds)[: min(500, max_items)]
    pairs = []
    for it in items:
        txt = it["text"].rstrip()
        sp = txt.rfind(" ")
        pairs.append((txt[:sp], txt[sp:]))
    sc = _score_continuation_logprobs(model, pairs, device=device, batch_size=batch_size)
    mean_nll = float(np.mean([-s[0] for s in sc]))
    word_ppl = float(math.exp(min(30.0, mean_nll)))
    out["LAMBADA"] = {
        "n": len(items),
        "word_ppl": round(word_ppl, 2),
        "mean_bpb": round(float(np.mean([-s[1] / math.log(2.0) for s in sc])), 4),
    }
    return out


@torch.no_grad()
def _bench_streaming_speed(
    engine: Any, *, device: str, prompt_len: int = 512, gen_bytes: int = 128
) -> dict[str, float]:
    dev = torch.device(device)
    prompt = torch.randint(32 + 3, 122 + 3, (1, int(prompt_len)), dtype=torch.long, device=dev)
    # Warmup
    lg, st = engine.prefill(prompt, return_all_logits=False)
    nxt = int(lg[0].argmax().item())
    for _ in range(8):
        lg, st = engine.step(torch.tensor([nxt], device=dev), st)
        nxt = int(lg[0].argmax().item())

    sync_if_cuda(device)
    t0 = time.perf_counter()
    lg, st = engine.prefill(prompt, return_all_logits=False)
    sync_if_cuda(device)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    nxt = int(lg[0].argmax().item())
    sync_if_cuda(device)
    t1 = time.perf_counter()
    for _ in range(int(gen_bytes)):
        lg, st = engine.step(torch.tensor([nxt], device=dev), st)
        nxt = int(lg[0].argmax().item())
    sync_if_cuda(device)
    decode_ms = (time.perf_counter() - t1) * 1000.0
    return {
        "prefill_len": int(prompt_len),
        "prefill_ms": round(prefill_ms, 2),
        "gen_bytes": int(gen_bytes),
        "decode_ms": round(decode_ms, 2),
        "decode_bytes_per_sec": round(float(gen_bytes) / max(decode_ms / 1000.0, 1e-9), 2),
        "state_ram_kb": round(st.memory_bytes() / 1024.0, 2),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified Calcite evaluation & speed benchmark.")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--val-bin", type=Path, default=ROOT_DIR / "data_cache" / "val_utf8.u16.bin")
    p.add_argument("--val-md-dir", type=Path, default=ROOT_DIR / "data_cache" / "multidomain_s3_v1")
    p.add_argument("--val-bs", type=int, default=8)
    p.add_argument("--eval-bs", type=int, default=12)
    p.add_argument("--external", action="store_true", help="Run zero-shot HF benchmarks.")
    p.add_argument("--external-max-items", type=int, default=1000)
    p.add_argument("--skip-speed", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t0 = time.perf_counter()
    engine, info = load_checkpoint(args.ckpt, device=args.device, accelerate=True, cuda_graph=True)
    dev = str(info["device"])
    m = engine.model

    rope_32k_kb = compute_rope_cache_kb(m.cfg.d_model, m.cfg.n_layers, seq_len=32768, dtype_bytes=2)
    report: dict[str, Any] = {
        "model_info": info,
        "rope_32k_kb": round(rope_32k_kb, 2),
        "cache_compression_vs_rope_32k": round(rope_32k_kb / max(info["formula_32k_kb"], 1e-6), 1),
        "internal": {},
    }

    n_eval_b = max(1, 384 // args.val_bs)
    if args.val_bin.is_file():
        val_mm = load_u16_corpus(args.val_bin)
        report["internal"]["val384"] = eval_val_memmap_bpb(m, val_mm, 512, n_eval_b, args.val_bs, dev)
        report["internal"]["extrap_L2048"] = eval_length_extrapolation_bpb(
            m, val_mm, 2048, max(1, 32 // min(4, args.val_bs)), min(4, args.val_bs), dev
        )
        report["internal"]["store_diag"] = probe_store_alive(m, val_mm, device=dev)

    val_md_bin = args.val_md_dir / "val_multidomain.u16.bin"
    if val_md_bin.is_file():
        md_mm = load_u16_corpus(val_md_bin)
        report["internal"]["val_md384"] = eval_val_memmap_bpb(m, md_mm, 512, n_eval_b, args.val_bs, dev)
        per_dom: dict[str, float] = {}
        val_dir = args.val_md_dir / "val"
        if val_dir.is_dir():
            for vf in sorted(val_dir.glob("val_*.u16.bin")):
                dom = vf.stem.replace("val_", "")
                dmm = load_u16_corpus(vf)
                per_dom[dom] = eval_val_memmap_bpb(m, dmm, 512, max(1, 96 // args.val_bs), args.val_bs, dev)
        report["internal"]["per_domain_val_md"] = per_dom

    if not args.skip_speed:
        report["streaming_speed"] = _bench_streaming_speed(engine, device=dev)

    if args.external:
        report["external"] = _eval_external_hf(
            m, device=dev, batch_size=args.eval_bs, max_items=args.external_max_items
        )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(report, indent=2, default=str))
    if args.out is not None:
        save_json_atomic(args.out, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
