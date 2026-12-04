"""
Phase T2 (`Calcite v7-Minimal`) — Comprehensive Internal, Long-Context (`32K`) &
External Standard Zero-Shot Benchmark Evaluator (`scripts/phase_r/eval_phase_t_external.py`).

Evaluates any `CalciteV7LM` checkpoint (`BF16/FP32` or physically packed `2-bit LUT`,
auto-detected via `packed_2bit_lut`) using pure UTF-8 byte-level log-likelihood (`b + 3`,
ZERO tokenizer, ZERO prompt hacking):
  1. Internal & Long-Context (`Track 3A` canonical): `Val` (`24x16 = 384` + `64x8 = 512` + `2*sigma`),
     `OW6` (6 domains, `0.00%` mid-UTF8), `L2048/L8192/L32768`, `4-shot ICL`, `Paraphrase
     Needle/OV/Trap` (`512..8192`), `32K` cache audit (`311.5 KB` vs `RoPE 573,440 KB`), `FP64` parity.
  2. External Standard Benchmarks (parquet-native HF Hub, `acc_raw` + byte-length-normalized
     `acc_norm` + 95% Wilson CI + chance baseline):
       - `ARC-Easy` (`allenai/ai2_arc`, `test`, `2,376`)
       - `ARC-Challenge` (`allenai/ai2_arc`, `test`, `1,172`)
       - `HellaSwag` (`Rowan/hellaswag`, `validation`, seeded `1,000` slice)
       - `PIQA` (`baber/piqa`, `validation`, `1,838` or seeded `1,000` slice)
       - `BoolQ` (`google/boolq`, `validation`, seeded `1,000` slice)
       - `WinoGrande` (`allenai/winogrande`, `winogrande_xl`, `validation`, `1,267`)
       - `LAMBADA-OpenAI` (`EleutherAI/lambada_openai`, `en`, `test`, seeded `500` slice:
         final-word byte exact match + target BPB/PPL)
       - `store=True` vs `store=False` causal ablation on `ARC-Easy` & `HellaSwag` (`200` items)
       - `GSM8K` System-1 Zero-Shot Greedy Baseline (`benchmarks/gsm8k/test.jsonl`, first `200`)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import re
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
from calcite_v7 import (  # noqa: E402
    CalciteV7Config,
    CalciteV7LM,
    CalciteV7StreamEngine,
    accelerate_v7_lut_model,
    apply_v7_ternary_qat,
    pack_v7_model_2bit_lut,
)
from experiments.cram_gsm8k.gsm8k_cram_solver import wilson_95_ci  # noqa: E402
from experiments.cram_gsm8k.slot_extractor import extract_gt_number  # noqa: E402
from scripts.phase_q.run_phase_q_stage3_tournament import (  # noqa: E402
    TIER_SPECS,
    _eval_long_context_safe,
    _get_rope_32k_kb,
)
from scripts.phase_r.bench_phase_s_infer_speedup import (  # noqa: E402
    _set_all_fast_kernels,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import (  # noqa: E402
    PHASE_R_OUT_DIR,
    _compute_v7_32k_cache_info,
)
from scripts.phase_r.run_phase_r_s2_25m_showdown import (  # noqa: E402
    _audit_s2_stream_parity,
)
from scripts.phase_r.run_phase_t0_pretrain_velocity import (  # noqa: E402
    _amp_ctx,
    _cfg_from_dict,
    _cuda_cleanup,
    _probe_store_alive,
)
from simvq_split.quant_lut import compute_2bit_lut_footprint  # noqa: E402

GSM8K_TEST_PATH = ROOT_DIR / "benchmarks" / "gsm8k" / "test.jsonl"
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def _enc_bytes(text: str) -> list[int]:
    return [b + 3 for b in text.encode("utf-8")]


def load_v7_eval_model(
    ckpt_path: Path,
    *,
    device: str,
    store_max_entries: int = 512,
    accelerate_lut: bool = False,
) -> tuple[CalciteV7LM, CalciteV7Config, dict[str, Any]]:
    src = Path(ckpt_path)
    assert src.is_file(), f"Missing checkpoint: {src}"
    blob = torch.load(src, map_location="cpu", weights_only=False)
    cfg = _cfg_from_dict(blob["cfg"])
    cfg.store_max_entries = int(store_max_entries)
    if device == "cpu":
        cfg.use_fast_kernels = False

    is_lut = bool(blob.get("packed_2bit_lut", False))
    base = CalciteV7LM(cfg).cpu().float().eval()
    if is_lut:
        base.set_fast_kernels(False)
        apply_v7_ternary_qat(base)
        model = pack_v7_model_2bit_lut(base).eval()
        model.load_state_dict(blob["state_dict"], strict=True)
        fp_info = compute_2bit_lut_footprint(model)
        model = model.to(device).eval()
        if accelerate_lut:
            model = accelerate_v7_lut_model(model, backend="auto", fuse_swiglu=True, inplace=True)
        _set_all_fast_kernels(model, device == "cuda")
    else:
        model = base
        model.load_state_dict(blob["state_dict"], strict=True)
        model = model.to(device).eval()
        fp_info = None

    info = {
        "ckpt_path": str(src),
        "packed_2bit_lut": is_lut,
        "d_model": int(cfg.d_model),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "footprint": fp_info,
        "ckpt_meta": blob.get("meta") or {},
    }
    return model, cfg, info


@torch.inference_mode()
def score_continuation_logprobs(
    model: CalciteV7LM,
    pairs: list[tuple[list[int], list[int]]],
    *,
    device: str,
    batch_size: int = 24,
    max_seq_len: int = 1024,
    run_store: bool = True,
) -> list[tuple[float, float, bool]]:
    """
    Computes exact `(sum_logp, mean_logp_per_byte, greedy_exact_match)` for each
    `(context_ids, target_ids)` pair using right-padded length-sorted batches.
    """
    n = len(pairs)
    if n == 0:
        return []

    # Prepare truncated sequences ensuring target fits and >= 1 context byte precedes it
    prepped: list[tuple[list[int], int, int]] = []
    for ctx, tgt in pairs:
        t_ids = tgt[: max(1, max_seq_len - 16)]
        c_max = max(1, max_seq_len - len(t_ids))
        c_ids = ctx[-c_max:] if ctx else [1]  # fallback BOS=1 if empty context
        full = c_ids + t_ids
        prepped.append((full, len(c_ids), len(t_ids)))

    order = sorted(range(n), key=lambda i: len(prepped[i][0]))
    out: list[tuple[float, float, bool]] = [(0.0, 0.0, False)] * n
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    model.eval()

    for b0 in range(0, n, batch_size):
        b_idxs = order[b0 : b0 + batch_size]
        max_l = max(len(prepped[i][0]) for i in b_idxs)
        # Input predicts next byte: x = seq[:-1], y = seq[1:]
        inp_len = max(1, max_l - 1)
        xb = torch.zeros((len(b_idxs), inp_len), dtype=torch.long, device=device)
        yb = torch.zeros((len(b_idxs), inp_len), dtype=torch.long, device=device)
        for r_i, orig_i in enumerate(b_idxs):
            seq, _, _ = prepped[orig_i]
            L = len(seq)
            if L >= 2:
                t_seq = torch.tensor(seq, dtype=torch.long, device=device)
                xb[r_i, : L - 1] = t_seq[:-1]
                yb[r_i, : L - 1] = t_seq[1:]

        with _amp_ctx(use_amp):
            logits = model(xb, run_store=run_store)
        logp = F.log_softmax(logits.float(), dim=-1)
        preds = logits.argmax(dim=-1)

        for r_i, orig_i in enumerate(b_idxs):
            seq, c_len, t_len = prepped[orig_i]
            # Target bytes sit at seq[c_len : c_len + t_len], which are predicted at
            # input positions [c_len - 1 : c_len - 1 + t_len]
            p_start = c_len - 1
            p_end = p_start + t_len
            tgt_slice = yb[r_i, p_start:p_end]
            lp_slice = logp[r_i, p_start:p_end].gather(1, tgt_slice.unsqueeze(-1)).squeeze(-1)
            sum_lp = float(lp_slice.sum().item())
            mean_lp = sum_lp / float(max(1, t_len))
            exact = bool((preds[r_i, p_start:p_end] == tgt_slice).all().item())
            out[orig_i] = (sum_lp, mean_lp, exact)

    return out


def eval_mc_task(
    model: CalciteV7LM,
    items: list[tuple[str, list[Any], int]],
    *,
    task_name: str,
    hf_repo: str,
    split: str,
    n_total: int,
    device: str,
    batch_size: int = 24,
    run_store: bool = True,
) -> dict[str, Any]:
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

    n_eval = len(items)
    raw_ok = 0
    norm_ok = 0
    chance_sum = 0.0
    for st, en, gold in offsets:
        cand_scores = scored[st:en]
        raw_pred = max(range(len(cand_scores)), key=lambda j: cand_scores[j][0])
        norm_pred = max(range(len(cand_scores)), key=lambda j: cand_scores[j][1])
        raw_ok += int(raw_pred == gold)
        norm_ok += int(norm_pred == gold)
        chance_sum += 1.0 / float(max(1, len(cand_scores)))

    raw_pct = 100.0 * raw_ok / max(1, n_eval)
    norm_pct = 100.0 * norm_ok / max(1, n_eval)
    ci_raw = wilson_95_ci(raw_ok, n_eval)
    ci_norm = wilson_95_ci(norm_ok, n_eval)
    chance_pct = 100.0 * chance_sum / max(1, n_eval)
    dt = time.perf_counter() - t0
    print(
        f"  [{task_name:15s} | store={int(run_store)} | n={n_eval}/{n_total}] "
        f"acc_norm={norm_pct:5.2f}% [{ci_norm[0]:.1f},{ci_norm[1]:.1f}] | "
        f"acc_raw={raw_pct:5.2f}% | chance={chance_pct:4.1f}% ({dt:.1f}s)",
        flush=True,
    )
    return {
        "task": task_name,
        "hf_repo": hf_repo,
        "split": split,
        "run_store": bool(run_store),
        "n_eval": int(n_eval),
        "n_total": int(n_total),
        "chance_pct": round(chance_pct, 2),
        "acc_norm_pct": round(norm_pct, 2),
        "acc_norm_ci95": [round(ci_norm[0], 2), round(ci_norm[1], 2)],
        "acc_raw_pct": round(raw_pct, 2),
        "acc_raw_ci95": [round(ci_raw[0], 2), round(ci_raw[1], 2)],
        "elapsed_sec": round(dt, 2),
    }


def _subsample_indices(n_total: int, max_n: int, seed: int) -> list[int]:
    if max_n <= 0 or n_total <= max_n:
        return list(range(n_total))
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(n_total, size=max_n, replace=False))


def _load_external_tasks(max_per_task: int | None, seed: int) -> dict[str, Any]:
    from datasets import load_dataset

    tasks: dict[str, Any] = {}

    # 1. ARC-Easy (test, 2376)
    ds_ae = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    lim_ae = max_per_task if max_per_task is not None else len(ds_ae)
    idxs = _subsample_indices(len(ds_ae), lim_ae, seed + 1)
    ae_items: list[tuple[str, list[str], int]] = []
    for i in idxs:
        r = ds_ae[i]
        labels = list(r["choices"]["label"])
        texts = list(r["choices"]["text"])
        if r["answerKey"] not in labels:
            continue
        gold = labels.index(r["answerKey"])
        ae_items.append((f"Question: {r['question']}\nAnswer:", [f" {t}" for t in texts], gold))
    tasks["ARC-Easy"] = ("allenai/ai2_arc:ARC-Easy", "test", len(ds_ae), ae_items)

    # 2. ARC-Challenge (test, 1172)
    ds_ac = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    lim_ac = max_per_task if max_per_task is not None else len(ds_ac)
    idxs = _subsample_indices(len(ds_ac), lim_ac, seed + 2)
    ac_items: list[tuple[str, list[str], int]] = []
    for i in idxs:
        r = ds_ac[i]
        labels = list(r["choices"]["label"])
        texts = list(r["choices"]["text"])
        if r["answerKey"] not in labels:
            continue
        gold = labels.index(r["answerKey"])
        ac_items.append((f"Question: {r['question']}\nAnswer:", [f" {t}" for t in texts], gold))
    tasks["ARC-Challenge"] = ("allenai/ai2_arc:ARC-Challenge", "test", len(ds_ac), ac_items)

    # 3. HellaSwag (validation, 10042 -> seeded 1000 slice by default)
    ds_hs = load_dataset("Rowan/hellaswag", split="validation")
    lim_hs = max_per_task if max_per_task is not None else 1000
    idxs = _subsample_indices(len(ds_hs), lim_hs, seed + 3)
    hs_items: list[tuple[str, list[str], int]] = []
    for i in idxs:
        r = ds_hs[i]
        ctx = f"{r['activity_label']}: {r['ctx']}"
        hs_items.append((ctx, [f" {e}" for e in r["endings"]], int(r["label"])))
    tasks["HellaSwag"] = ("Rowan/hellaswag", "validation", len(ds_hs), hs_items)

    # 4. PIQA (validation, 1838)
    ds_pq = load_dataset("baber/piqa", split="validation")
    lim_pq = max_per_task if max_per_task is not None else len(ds_pq)
    idxs = _subsample_indices(len(ds_pq), lim_pq, seed + 4)
    pq_items: list[tuple[str, list[str], int]] = []
    for i in idxs:
        r = ds_pq[i]
        pq_items.append((f"Question: {r['goal']}\nAnswer:", [f" {r['sol1']}", f" {r['sol2']}"], int(r["label"])))
    tasks["PIQA"] = ("baber/piqa", "validation", len(ds_pq), pq_items)

    # 5. BoolQ (validation, 3270 -> seeded 1000 slice by default)
    ds_bq = load_dataset("google/boolq", split="validation")
    lim_bq = max_per_task if max_per_task is not None else 1000
    idxs = _subsample_indices(len(ds_bq), lim_bq, seed + 5)
    bq_items: list[tuple[str, list[str], int]] = []
    for i in idxs:
        r = ds_bq[i]
        passage = str(r["passage"])[:650]
        ctx = f"{passage}\nQuestion: {r['question']}?\nAnswer:"
        bq_items.append((ctx, [" no", " yes"], 1 if bool(r["answer"]) else 0))
    tasks["BoolQ"] = ("google/boolq", "validation", len(ds_bq), bq_items)

    # 6. WinoGrande (winogrande_xl validation, 1267) — canonical suffix scoring P(suff | pref + opt_i)
    ds_wg = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    lim_wg = max_per_task if max_per_task is not None else len(ds_wg)
    idxs = _subsample_indices(len(ds_wg), lim_wg, seed + 6)
    wg_items: list[tuple[str, list[Any], int]] = []
    for i in idxs:
        r = ds_wg[i]
        sent = str(r["sentence"])
        if "_" not in sent:
            continue
        pref, suff = sent.split("_", 1)
        if not suff.strip():
            continue
        wg_items.append(
            (
                "",
                [
                    (f"{pref}{r['option1']}", suff),
                    (f"{pref}{r['option2']}", suff),
                ],
                0 if str(r["answer"]) == "1" else 1,
            )
        )
    tasks["WinoGrande"] = ("allenai/winogrande:winogrande_xl", "validation", len(ds_wg), wg_items)

    # 7. LAMBADA-OpenAI (test, 5153 -> seeded 500 slice by default)
    ds_lb = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    lim_lb = max_per_task if max_per_task is not None else 500
    idxs = _subsample_indices(len(ds_lb), lim_lb, seed + 7)
    lb_pairs: list[tuple[list[int], list[int]]] = []
    for i in idxs:
        txt = str(ds_lb[i]["text"]).strip()
        sp = txt.rfind(" ")
        if sp <= 0:
            continue
        lb_pairs.append((_enc_bytes(txt[:sp]), _enc_bytes(txt[sp:])))
    tasks["LAMBADA"] = ("EleutherAI/lambada_openai:en", "test", len(ds_lb), lb_pairs)

    return tasks


def eval_lambada(
    model: CalciteV7LM,
    pairs: list[tuple[list[int], list[int]]],
    *,
    hf_repo: str,
    split: str,
    n_total: int,
    device: str,
    batch_size: int = 24,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    scored = score_continuation_logprobs(model, pairs, device=device, batch_size=batch_size)
    n_eval = len(scored)
    exact_hits = sum(int(ex) for _, _, ex in scored)
    tot_nll = -sum(slp for slp, _, _ in scored)
    tot_bytes = sum(len(tgt) for _, tgt in pairs)
    bpb = (tot_nll / max(1, tot_bytes)) / math.log(2.0)
    word_ppl = math.exp(min(50.0, tot_nll / max(1, n_eval)))
    acc_pct = 100.0 * exact_hits / max(1, n_eval)
    ci = wilson_95_ci(exact_hits, n_eval)
    dt = time.perf_counter() - t0
    print(
        f"  [{'LAMBADA-OpenAI':15s} | n={n_eval}/{n_total}] "
        f"exact={acc_pct:5.2f}% [{ci[0]:.1f},{ci[1]:.1f}] | "
        f"target_bpb={bpb:.4f} | word_ppl={word_ppl:.2f} ({dt:.1f}s)",
        flush=True,
    )
    return {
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
    }


def _extract_pred_number(gen_text: str) -> float | None:
    if "####" in gen_text:
        after = gen_text.split("####", 1)[1]
        m = _NUM_RE.search(after)
        if m:
            try:
                return float(m.group(0).replace(",", ""))
            except ValueError:
                pass
    nums = _NUM_RE.findall(gen_text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


@torch.inference_mode()
def eval_gsm8k_system1_greedy(
    model: CalciteV7LM,
    *,
    device: str,
    n_samples: int = 200,
    max_new_bytes: int = 128,
) -> dict[str, Any]:
    assert GSM8K_TEST_PATH.is_file(), f"Missing {GSM8K_TEST_PATH}"
    with open(GSM8K_TEST_PATH, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()][: int(n_samples)]

    t0 = time.perf_counter()
    use_cg = device == "cuda" and torch.cuda.is_available()
    engine = CalciteV7StreamEngine(model, use_cuda_graph=use_cg)
    hits = 0
    parsed = 0
    for r in rows:
        prompt_str = f"Question: {r['question']}\nAnswer:"
        p_ids = torch.tensor([_enc_bytes(prompt_str)], dtype=torch.long, device=device)
        gen_ids, _ = engine.generate(p_ids, max_new_bytes=int(max_new_bytes), temperature=0.0)
        new_ids = gen_ids[0, p_ids.size(1) :].tolist()
        raw_b = bytes([int(x) - 3 for x in new_ids if 3 <= int(x) <= 258])
        gen_txt = raw_b.decode("utf-8", errors="ignore")
        # Stop at next Question if generated
        if "\nQuestion:" in gen_txt:
            gen_txt = gen_txt.split("\nQuestion:", 1)[0]
        pred = _extract_pred_number(gen_txt)
        gt = extract_gt_number(str(r["answer"]))
        if pred is not None:
            parsed += 1
            if abs(pred - gt) <= 1e-2:
                hits += 1

    acc_pct = 100.0 * hits / max(1, len(rows))
    ci = wilson_95_ci(hits, len(rows))
    dt = time.perf_counter() - t0
    print(
        f"  [{'GSM8K-Sys1':15s} | n={len(rows)}] "
        f"pass1={acc_pct:5.2f}% [{ci[0]:.1f},{ci[1]:.1f}] | parsed={parsed}/{len(rows)} ({dt:.1f}s)",
        flush=True,
    )
    return {
        "task": "GSM8K_System1_ZeroShot_Greedy",
        "split": "test_prefix",
        "n_eval": int(len(rows)),
        "max_new_bytes": int(max_new_bytes),
        "parsed_count": int(parsed),
        "pass1": int(hits),
        "pass1_pct": round(acc_pct, 2),
        "pass1_ci95": [round(ci[0], 2), round(ci[1], 2)],
        "elapsed_sec": round(dt, 2),
    }


def eval_internal_suite(
    model: CalciteV7LM,
    cfg: CalciteV7Config,
    *,
    device: str,
    smoke: bool,
) -> dict[str, Any]:
    _, val_bin = ensure_phase_k_corpus(DATA_CACHE_DIR)
    val_mm = load_utf8_corpus_array(val_bin)
    tok = ByteBPETokenizer(merges=[])
    seq_len = 128 if smoke else 512
    _, eval_wins, _, _, _ = build_eval_bundles(
        ROOT_DIR, tok, n_eval=(16 if smoke else 150), seq_len=seq_len
    )

    n_val_b = 4 if smoke else 24
    val_bs = 8 if smoke else 16
    val_bpb_384 = float(eval_val_memmap_bpb(model, val_mm, seq_len, n_val_b, val_bs, device))
    val_bpb_512 = (
        val_bpb_384
        if smoke
        else float(eval_val_memmap_bpb(model, val_mm, seq_len, 64, 8, device))
    )

    # 2*sigma SEM on Val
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

    ow6 = eval_openweb_6domains_any_byte_lm(model, eval_wins, device, batch_size=(8 if smoke else 16))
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
    cache_info = _compute_v7_32k_cache_info(
        model, cfg, "v7_ring", val_mm, device, smoke, rope_32k_kb
    )
    parity_info = (
        None
        if any(hasattr(m, "packed_u8") for m in model.modules())
        else _audit_s2_stream_parity(model, "r4_puredp_ptrv6", val_mm, device, smoke=smoke)
    )

    print(
        f"  [INTERNAL] Val384={val_bpb_384:.4f} (Val512={val_bpb_512:.4f}, 2s={2*sem:.4f}) | "
        f"OW6={ow6['mean_openweb_bpb']:.4f} | L2K={extrap.get('bpb_L256' if smoke else 'bpb_L2048')} | "
        f"L8K={(long_ctx.get('L_8192') or {}).get('bpb')} | "
        f"L32K={(long_ctx.get('L_32768') or {}).get('bpb')} | "
        f"ICL={icl['mean_byte_acc_pct']}% (greedy={icl['mean_greedy_exact_pct']}%) | "
        f"32K_KB={cache_info['cache_32k_kb_bf16']} ({cache_info['compression_vs_rope_x']}x)",
        flush=True,
    )
    return {
        "val_bpb_384": round(val_bpb_384, 4),
        "val_bpb_512": round(val_bpb_512, 4),
        "two_sigma_bpb": round(2.0 * sem, 5),
        "openweb_6": ow6,
        "extrap": extrap,
        "long_context": long_ctx,
        "zero_shot_icl": icl,
        "zero_shot_paraphrase": para,
        "store_diag": store_diag,
        "cache_32k": cache_info,
        "streaming_parity": parity_info,
    }


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    smoke = bool(args.smoke)
    t0 = time.perf_counter()
    _cuda_cleanup()

    model, cfg, info = load_v7_eval_model(
        Path(args.ckpt),
        device=device,
        store_max_entries=(16 if smoke else 512),
        accelerate_lut=bool(args.accelerate_lut),
    )
    print(
        f"\n=== [Phase T2 Eval] ckpt={Path(args.ckpt).name} | lut={info['packed_2bit_lut']} "
        f"| d={info['d_model']} | params={info['n_params']:,} | device={device} ===",
        flush=True,
    )

    internal_res: dict[str, Any] | None = None
    if not args.skip_internal:
        internal_res = eval_internal_suite(model, cfg, device=device, smoke=smoke)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    external_res: dict[str, Any] = {}
    store_ablation: dict[str, Any] = {}
    gsm8k_res: dict[str, Any] | None = None

    if not args.skip_external:
        max_n = (8 if smoke else args.max_per_task)
        tasks = _load_external_tasks(max_n, seed=int(args.seed))
        bs = 8 if smoke else int(args.eval_bs)

        for name in ("ARC-Easy", "ARC-Challenge", "HellaSwag", "PIQA", "BoolQ", "WinoGrande"):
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

        hf_repo, split, n_tot, lb_pairs = tasks["LAMBADA"]
        external_res["LAMBADA"] = eval_lambada(
            model, lb_pairs, hf_repo=hf_repo, split=split, n_total=n_tot, device=device, batch_size=bs
        )

        # Causal DensePtrV6Store ablation (`store=True` vs `store=False`) on ARC-Easy & HellaSwag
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

    payload: dict[str, Any] = {
        "phase": "Phase_T2_External_And_Internal_Eval",
        "smoke": smoke,
        "device": device,
        "model_info": info,
        "peak_alloc_mb": peak_mb,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "internal": internal_res,
        "external": external_res,
        "store_ablation_external": store_ablation,
        "gsm8k_system1_zero_shot": gsm8k_res,
    }
    save_json_atomic(args.out, payload)
    print(f"[Phase T2 DONE] saved -> {args.out} | peak={peak_mb:.1f} MB | {payload['elapsed_sec']}s", flush=True)

    del model
    _cuda_cleanup()
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase T2 Calcite v7 Internal & External Evaluator")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-per-task", type=int, default=None)
    ap.add_argument("--gsm8k-samples", type=int, default=200)
    ap.add_argument("--eval-bs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--skip-internal", action="store_true")
    ap.add_argument("--skip-external", action="store_true")
    ap.add_argument("--skip-store-ablation", action="store_true")
    ap.add_argument("--skip-gsm8k", action="store_true")
    ap.add_argument("--accelerate-lut", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_eval(args)


if __name__ == "__main__":
    main()
