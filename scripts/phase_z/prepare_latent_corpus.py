"""
Phase Z (`Calcite-EWM`) — Offline Frozen Sentence-Latent Corpus Builder
(`scripts/phase_z/prepare_latent_corpus.py`).

Encodes clean multi-sentence documents, held-out `ValMD`, external zero-shot benchmarks,
and `GSM8K` step-by-step reasoning chains ONCE through frozen local `google/embeddinggemma-2`
(`dim=768`, `BF16`, unit-normalized, stored as `FP16`) so the downstream latent world model
operates strictly on dense latent trajectories with ZERO byte/token processing.

Zero-leak guarantees:
1. Train documents come exclusively from `data_cache/multidomain_s3_v1/shards/` (already
   decontaminated against `ValMD` and 655K external benchmark shingles in Phase W).
2. Held-out validation documents come exclusively from `val_multidomain.u16.bin`, with explicit
   SHA-256 prefix deduplication verifying 0 overlap against train.
3. Every sentence is encoded strictly independently (`enc(sent_t)` never sees `sent_{t+1}`),
   using one uniform neutral prompt mode across all splits and benchmarks.
4. External zero-shot indices match `scripts/phase_r/eval_phase_t_external.py` (`seed=2026`).
5. `GSM8K` uses a strict 3-way split: `train_fit` (first 6,736), `blind_dev` (last 737 of train),
   and untouched `test_vault` (1,319).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

MULTIDOMAIN_DIR = ROOT_DIR / "data_cache" / "multidomain_s3_v1"
OUT_DIR_DEFAULT = ROOT_DIR / "data_cache" / "phase_z_latents"
GSM8K_TRAIN_PATH = ROOT_DIR / "benchmarks" / "gsm8k" / "train.jsonl"
GSM8K_TEST_PATH = ROOT_DIR / "benchmarks" / "gsm8k" / "test.jsonl"

_CALC_TAG_RE = re.compile(r"<<[^<>]*>>")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZА-ЯЁ0-9\"'(])")
_WS_RE = re.compile(r"\s+")
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
_CODE_HINT_RE = re.compile(r"(?:\bdef\s+\w+\(|\bimport\s+\w+|```|\{\s*\n|\breturn\s+\w+;)")
_URL_RE = re.compile(r"(?:https?://|www\.|\.(?:jpg|jpeg|png|gif|webp|svg|mp4)\b)", re.IGNORECASE)


def find_local_embeddinggemma2() -> Path:
    hub = Path(os.path.expanduser("~/.cache/huggingface/hub/models--google--embeddinggemma-2/snapshots"))
    if not hub.is_dir():
        raise FileNotFoundError(f"Local EmbeddingGemma-2 cache not found at {hub}")
    snaps = sorted([p for p in hub.iterdir() if p.is_dir()])
    if not snaps:
        raise FileNotFoundError(f"No snapshot folders inside {hub}")
    return snaps[-1]


def clean_sentence(s: str) -> str:
    s = _WS_RE.sub(" ", s).strip()
    return s


def split_into_sentences(
    text: str,
    *,
    min_chars: int = 24,
    max_chars: int = 320,
    max_sents: int = 24,
) -> list[str]:
    """Deterministic prose/reasoning sentence splitter (EN/RU, rejects raw code dumps)."""
    if not text or _CODE_HINT_RE.search(text[:800]):
        return []
    out: list[str] = []
    for para in text.split("\n"):
        p = clean_sentence(para)
        if len(p) < min_chars:
            continue
        parts = _SENT_SPLIT_RE.split(p)
        for seg in parts:
            s = clean_sentence(seg)
            if len(s) < min_chars:
                continue
            if len(s) > max_chars:
                # Split overly long clause softly on semicolon/comma near midpoint, else truncate cleanly
                cut = s.rfind("; ", min_chars, max_chars)
                if cut < min_chars:
                    cut = s.rfind(", ", max_chars // 2, max_chars)
                if cut >= min_chars:
                    s = s[: cut + 1].strip()
                else:
                    s = s[:max_chars].rsplit(" ", 1)[0].strip()
                if len(s) < min_chars:
                    continue
            # Reject URLs and noisy symbol-heavy lines (tables, hex dumps)
            if _URL_RE.search(s):
                continue
            alpha = sum(ch.isalpha() for ch in s)
            if alpha < max(10, int(0.45 * len(s))):
                continue
            out.append(s)
            if len(out) >= max_sents:
                return out
    return out


def split_short_context(text: str, *, max_sents: int = 12) -> list[str]:
    """Sentence splitter for benchmark contexts that preserves every short premise."""
    t = clean_sentence(text)
    if not t:
        return []
    parts = [clean_sentence(x) for x in _SENT_SPLIT_RE.split(t) if clean_sentence(x)]
    if not parts:
        return [t[:360]]
    # Merge tiny orphan fragments (<12 chars) into neighbor
    merged: list[str] = []
    for p in parts:
        if merged and len(p) < 12:
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p[:360])
    if len(merged) > max_sents:
        merged = merged[-max_sents:]
    return merged


def iter_u16_docs(bin_path: Path, max_bytes_scan: int | None = None):
    """Yield decoded UTF-8 documents separated by `eos_token_id = 2` from a `.u16.bin` shard."""
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    total = len(arr) if max_bytes_scan is None else min(len(arr), int(max_bytes_scan))
    block = 2_000_000
    carry = np.empty(0, dtype=np.uint16)
    pos = 0
    while pos < total:
        end = min(total, pos + block)
        chunk = np.array(arr[pos:end], dtype=np.uint16)
        pos = end
        if carry.size > 0:
            chunk = np.concatenate([carry, chunk])
        eos_idx = np.flatnonzero(chunk == 2)
        start = 0
        for e in eos_idx:
            seg = chunk[start:e]
            start = int(e) + 1
            if seg.size >= 200:
                valid = seg[seg >= 3]
                if valid.size >= 200:
                    raw = (valid - 3).astype(np.uint8).tobytes()
                    yield raw.decode("utf-8", errors="ignore")
        carry = chunk[start:]
        if carry.size > 200_000:
            carry = np.empty(0, dtype=np.uint16)


def doc_fingerprint(sents: list[str]) -> str:
    joined = " || ".join(sents[:3]).lower()[:160]
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:20]


def collect_multidomain_docs(
    manifest_path: Path,
    *,
    domain_quotas: dict[str, int],
    min_sents: int = 8,
    max_sents: int = 24,
    seed: int = 2026,
) -> tuple[list[list[str]], list[str], set[str]]:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_dom: dict[str, list[Path]] = {}
    base_dir = manifest_path.parent
    for s in man["shards"]:
        by_dom.setdefault(str(s["domain"]), []).append(base_dir / s["path"])

    rng = random.Random(seed)
    docs: list[list[str]] = []
    dom_labels: list[str] = []
    seen_fp: set[str] = set()

    for dom, quota in domain_quotas.items():
        if quota <= 0:
            continue
        shards = list(by_dom.get(dom, []))
        rng.shuffle(shards)
        got = 0
        for sp in shards:
            if got >= quota:
                break
            for raw_doc in iter_u16_docs(sp):
                sents = split_into_sentences(raw_doc, max_sents=max_sents)
                if len(sents) < min_sents:
                    continue
                fp = doc_fingerprint(sents)
                if fp in seen_fp:
                    continue
                seen_fp.add(fp)
                docs.append(sents)
                dom_labels.append(dom)
                got += 1
                if got >= quota:
                    break
        print(f"  [train-collect] domain={dom:10s} collected={got}/{quota}", flush=True)
    return docs, dom_labels, seen_fp


def collect_val_docs(
    val_bin_path: Path,
    *,
    quota: int,
    train_fps: set[str],
    domain_weights: dict[str, float] | None = None,
    min_sents: int = 8,
    max_sents: int = 24,
) -> tuple[list[list[str]], int]:
    """
    Collect held-out validation documents. When per-domain `val/val_<domain>.u16.bin` files
    exist alongside `val_bin_path`, samples proportionally across all training domains
    (avoiding prefix-only domain skew in concatenated `val_multidomain.u16.bin`).
    """
    docs: list[list[str]] = []
    seen_val: set[str] = set()
    overlap_dropped = 0
    val_dir = val_bin_path.parent / "val"
    weights = domain_weights or {"en_edu": 0.45, "en_cosmo": 0.25, "math_edu": 0.20, "ru_web": 0.10}
    per_dom_files = [(d, val_dir / f"val_{d}.u16.bin") for d in weights if (val_dir / f"val_{d}.u16.bin").is_file()]

    if per_dom_files:
        total_w = sum(weights[d] for d, _ in per_dom_files)
        for idx, (dom, fp_bin) in enumerate(per_dom_files):
            q_dom = quota - len(docs) if idx == len(per_dom_files) - 1 else int(round(quota * weights[dom] / total_w))
            got = 0
            for raw_doc in iter_u16_docs(fp_bin):
                sents = split_into_sentences(raw_doc, max_sents=max_sents)
                if len(sents) < min_sents:
                    continue
                fp = doc_fingerprint(sents)
                if fp in train_fps:
                    overlap_dropped += 1
                    continue
                if fp in seen_val:
                    continue
                seen_val.add(fp)
                docs.append(sents)
                got += 1
                if got >= q_dom:
                    break
            print(f"  [val-collect]   domain={dom:10s} collected={got}/{q_dom}", flush=True)
    else:
        for raw_doc in iter_u16_docs(val_bin_path):
            sents = split_into_sentences(raw_doc, max_sents=max_sents)
            if len(sents) < min_sents:
                continue
            fp = doc_fingerprint(sents)
            if fp in train_fps:
                overlap_dropped += 1
                continue
            if fp in seen_val:
                continue
            seen_val.add(fp)
            docs.append(sents)
            if len(docs) >= quota:
                break
    print(
        f"  [val-collect]   total={len(docs)}/{quota} (train_overlap_dropped={overlap_dropped})",
        flush=True,
    )
    return docs, overlap_dropped


def _subsample_indices(n_total: int, max_n: int, seed: int) -> list[int]:
    if max_n <= 0 or n_total <= max_n:
        return list(range(n_total))
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(n_total, size=max_n, replace=False))


def corrupt_gsm8k_step_numeric(step_text: str, rng: random.Random) -> tuple[str, bool]:
    """
    Create a hard arithmetic corruption of a single GSM8K reasoning step while keeping grammar
    and topic 100% identical (resulting cosine similarity ~0.95-0.98).
    Targets the LAST number in the step (typically the computed intermediate result).
    """
    matches = list(_NUM_RE.finditer(step_text))
    if not matches:
        return step_text, False
    m = matches[-1]
    orig = m.group(1)
    try:
        val = float(orig)
    except ValueError:
        return step_text, False

    is_int = "." not in orig
    if val == 0:
        new_val = float(rng.choice([2, 3, 5, 7]))
    elif abs(val) <= 5:
        delta = rng.choice([-2, -1, 1, 2, 3])
        new_val = val + delta
        if new_val <= 0 or new_val == val:
            new_val = val + 3
    else:
        mode = rng.choice(["mul2", "div2", "add", "sub"])
        if mode == "mul2":
            new_val = val * 2.0
        elif mode == "div2":
            new_val = max(1.0, round(val / 2.0) if is_int else round(val / 2.0, 2))
        elif mode == "add":
            new_val = val + max(2.0, round(abs(val) * rng.choice([0.25, 0.4, 0.5])))
        else:
            new_val = max(1.0, val - max(2.0, round(abs(val) * rng.choice([0.25, 0.4, 0.5]))))
        if abs(new_val - val) < 1e-6:
            new_val = val + 5.0

    rep = str(int(round(new_val))) if is_int else f"{new_val:.2f}".rstrip("0").rstrip(".")
    if rep == orig:
        rep = str(int(round(val)) + 7)
    corrupted = step_text[: m.start(1)] + rep + step_text[m.end(1) :]
    return corrupted, True


def parse_gsm8k_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            q_sents = split_short_context(r["question"], max_sents=6)
            raw_lines = [x.strip() for x in r["answer"].split("\n") if x.strip()]
            final_ans = ""
            steps: list[str] = []
            for ln in raw_lines:
                if ln.startswith("####"):
                    final_ans = ln.replace("####", "").strip()
                else:
                    clean_ln = clean_sentence(_CALC_TAG_RE.sub("", ln))
                    if len(clean_ln) >= 6:
                        steps.append(clean_ln[:320])
            if not steps or not q_sents:
                continue
            final_sent = f"Therefore, the final answer is {final_ans}." if final_ans else steps[-1]
            rows.append(
                {
                    "q_sents": q_sents,
                    "steps": steps,
                    "final_ans": final_ans,
                    "final_sent": final_sent,
                }
            )
    return rows


def load_external_zero_shot_items(max_per_task: int | None, seed: int) -> dict[str, list[dict[str, Any]]]:
    """Load exact `eval_phase_t_external.py` slices in offline HF datasets mode."""
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from datasets import load_dataset

    out: dict[str, list[dict[str, Any]]] = {}

    # 1. HellaSwag (validation, seeded 1000 slice)
    ds_hs = load_dataset("Rowan/hellaswag", split="validation")
    lim_hs = min(max_per_task, 1000) if max_per_task is not None else 1000
    hs_items = []
    for i in _subsample_indices(len(ds_hs), lim_hs, seed + 3):
        r = ds_hs[i]
        full_ctx = clean_sentence(f"{r['activity_label']}: {r['ctx']}")
        ctx_sents = split_short_context(full_ctx, max_sents=8)
        cands = [clean_sentence(e) for e in r["endings"]]
        hs_items.append({"ctx_sents": ctx_sents, "full_ctx": full_ctx, "cands": cands, "gold": int(r["label"])})
    out["HellaSwag"] = hs_items

    # 2. PIQA (validation, seeded 1000 or full 1838)
    ds_pq = load_dataset("baber/piqa", split="validation")
    lim_pq = max_per_task if max_per_task is not None else 1000
    pq_items = []
    for i in _subsample_indices(len(ds_pq), lim_pq, seed + 4):
        r = ds_pq[i]
        full_ctx = clean_sentence(r["goal"])
        ctx_sents = split_short_context(full_ctx, max_sents=6)
        cands = [clean_sentence(r["sol1"]), clean_sentence(r["sol2"])]
        pq_items.append({"ctx_sents": ctx_sents, "full_ctx": full_ctx, "cands": cands, "gold": int(r["label"])})
    out["PIQA"] = pq_items

    # 3. ARC-Easy (test, seeded 1000 slice)
    ds_ae = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    lim_ae = max_per_task if max_per_task is not None else 1000
    ae_items = []
    for i in _subsample_indices(len(ds_ae), lim_ae, seed + 1):
        r = ds_ae[i]
        labels = list(r["choices"]["label"])
        texts = [clean_sentence(t) for t in r["choices"]["text"]]
        if r["answerKey"] not in labels:
            continue
        full_ctx = clean_sentence(r["question"])
        ae_items.append(
            {
                "ctx_sents": split_short_context(full_ctx, max_sents=8),
                "full_ctx": full_ctx,
                "cands": texts,
                "gold": labels.index(r["answerKey"]),
            }
        )
    out["ARC-Easy"] = ae_items

    # 4. ARC-Challenge (test, all 1172)
    ds_ac = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    lim_ac = max_per_task if max_per_task is not None else len(ds_ac)
    ac_items = []
    for i in _subsample_indices(len(ds_ac), lim_ac, seed + 2):
        r = ds_ac[i]
        labels = list(r["choices"]["label"])
        texts = [clean_sentence(t) for t in r["choices"]["text"]]
        if r["answerKey"] not in labels:
            continue
        full_ctx = clean_sentence(r["question"])
        ac_items.append(
            {
                "ctx_sents": split_short_context(full_ctx, max_sents=8),
                "full_ctx": full_ctx,
                "cands": texts,
                "gold": labels.index(r["answerKey"]),
            }
        )
    out["ARC-Challenge"] = ac_items

    # 5. BoolQ (validation, seeded 1000 slice)
    ds_bq = load_dataset("google/boolq", split="validation")
    lim_bq = min(max_per_task, 1000) if max_per_task is not None else 1000
    bq_items = []
    for i in _subsample_indices(len(ds_bq), lim_bq, seed + 5):
        r = ds_bq[i]
        passage = clean_sentence(str(r["passage"])[:1400])
        q = clean_sentence(str(r["question"]))
        p_sents = split_short_context(passage, max_sents=10)
        cands = [f"{q}? No.", f"{q}? Yes."]
        bq_items.append(
            {
                "ctx_sents": p_sents + [f"{q}?"],
                "full_ctx": f"{passage} {q}?",
                "cands": cands,
                "gold": 1 if bool(r["answer"]) else 0,
            }
        )
    out["BoolQ"] = bq_items

    # 6. WinoGrande (winogrande_xl validation, all 1267)
    ds_wg = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    lim_wg = max_per_task if max_per_task is not None else len(ds_wg)
    wg_items = []
    for i in _subsample_indices(len(ds_wg), lim_wg, seed + 6):
        r = ds_wg[i]
        sent = str(r["sentence"])
        if "_" not in sent:
            continue
        pref, suff = sent.split("_", 1)
        pref_c = clean_sentence(pref)
        suff_c = clean_sentence(suff)
        if not suff_c:
            continue
        # Context = prefix (or full sentence stem), candidates = completed option clauses
        c1 = clean_sentence(f"{r['option1']} {suff_c}")
        c2 = clean_sentence(f"{r['option2']} {suff_c}")
        ctx_text = pref_c if len(pref_c) >= 6 else clean_sentence(sent.replace("_", "..."))
        wg_items.append(
            {
                "ctx_sents": split_short_context(ctx_text, max_sents=4),
                "full_ctx": ctx_text,
                "cands": [c1, c2],
                "gold": 0 if str(r["answer"]) == "1" else 1,
                # Also store suffix-scoring variant: ctx = pref + opt_i, cand = suff
                "pref_opt": [clean_sentence(f"{pref_c} {r['option1']}"), clean_sentence(f"{pref_c} {r['option2']}")],
                "suff": suff_c,
            }
        )
    out["WinoGrande"] = wg_items

    return out


class FastFrozenEncoder:
    def __init__(self, device: str = "cuda", batch_size: int = 192):
        from sentence_transformers import SentenceTransformer

        self.snap = find_local_embeddinggemma2()
        self.device = device
        self.batch_size = int(batch_size)
        t0 = time.perf_counter()
        self.model = SentenceTransformer(
            str(self.snap),
            device=device,
            model_kwargs={"torch_dtype": torch.bfloat16 if device == "cuda" else torch.float32},
        )
        self.model.eval()
        self.tokenizer = self.model[0].tokenizer
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        self.load_sec = time.perf_counter() - t0
        self.total_encoded = 0
        self.total_sec = 0.0
        print(
            f"[encoder] Loaded EmbeddingGemma-2 ({self.snap.name}) dim={self.dim} in {self.load_sec:.2f}s",
            flush=True,
        )

    @torch.inference_mode()
    def encode_fp16(self, texts: list[str], label: str = "", chunk_size: int = 24000) -> torch.Tensor:
        """
        Text-only WDDM-safe encoding (`batch_size <= 64`, bypassing multimodal URL image fetcher)
        sorted by length within each chunk, returning `(N, D)` L2-normed FP16 CPU tensor.
        """
        n = len(texts)
        if n == 0:
            return torch.empty((0, self.dim), dtype=torch.float16)
        out = torch.empty((n, self.dim), dtype=torch.float16)
        t_all = time.perf_counter()
        n_chunks = (n + chunk_size - 1) // chunk_size

        for ci, start in enumerate(range(0, n, chunk_size), start=1):
            end = min(n, start + chunk_size)
            sub_texts = texts[start:end]
            m = len(sub_texts)
            order = sorted(range(m), key=lambda i: len(sub_texts[i]))
            sorted_sub = [sub_texts[i] for i in order]
            t0 = time.perf_counter()
            sub_out = torch.empty((m, self.dim), dtype=torch.float16)
            for bs_i in range(0, m, self.batch_size):
                bs_e = min(m, bs_i + self.batch_size)
                toks = self.tokenizer(
                    sorted_sub[bs_i:bs_e],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                toks = {k: v.to(self.device, non_blocking=True) for k, v in toks.items()}
                emb = self.model.forward(toks)["sentence_embedding"].float()
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1, eps=1e-6)
                sub_out[bs_i:bs_e] = emb.to(torch.float16).cpu()
            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
                vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                torch.cuda.empty_cache()
            else:
                vram_mb = 0.0
            dt = time.perf_counter() - t0
            inv = torch.empty(m, dtype=torch.long)
            inv[torch.tensor(order, dtype=torch.long)] = torch.arange(m, dtype=torch.long)
            out[start:end] = sub_out[inv]
            if n_chunks > 1:
                print(
                    f"    [encode:{label:12s}] chunk {ci:2d}/{n_chunks} ({end:7d}/{n}) | "
                    f"{m / max(1e-6, dt):6.1f} sents/s | peak_vram={vram_mb:.0f} MB",
                    flush=True,
                )

        dt_tot = time.perf_counter() - t_all
        self.total_encoded += n
        self.total_sec += dt_tot
        if label:
            print(
                f"  [encode:{label:14s}] n={n:7d} in {dt_tot:6.2f}s ({n / max(1e-6, dt_tot):7.1f} sents/s)",
                flush=True,
            )
        return out


def pack_docs_to_tensors(
    docs: list[list[str]],
    encoder: FastFrozenEncoder,
    *,
    label: str,
    dom_labels: list[str] | None = None,
) -> dict[str, Any]:
    flat: list[str] = []
    offsets = [0]
    total_chars = 0
    for d in docs:
        for s in d:
            flat.append(s)
            total_chars += len(s)
        offsets.append(len(flat))
    embs = encoder.encode_fp16(flat, label=label)
    res: dict[str, Any] = {
        "embeddings": embs,
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "n_docs": len(docs),
        "n_sents": len(flat),
        "total_bytes_utf8": int(sum(len(s.encode("utf-8")) for s in flat)),
        "total_chars": int(total_chars),
    }
    if dom_labels is not None:
        res["domains"] = dom_labels
    return res


def encode_external_tasks(
    tasks: dict[str, list[dict[str, Any]]],
    encoder: FastFrozenEncoder,
) -> dict[str, Any]:
    encoded: dict[str, Any] = {}
    for task_name, items in tasks.items():
        flat_ctx: list[str] = []
        ctx_offs = [0]
        full_ctxs: list[str] = []
        flat_cands: list[str] = []
        cand_offs = [0]
        golds: list[int] = []
        has_wg_suff = "pref_opt" in items[0] if items else False
        wg_pref_flat: list[str] = []
        wg_suff_flat: list[str] = []

        for it in items:
            flat_ctx.extend(it["ctx_sents"])
            ctx_offs.append(len(flat_ctx))
            full_ctxs.append(it["full_ctx"])
            flat_cands.extend(it["cands"])
            cand_offs.append(len(flat_cands))
            golds.append(int(it["gold"]))
            if has_wg_suff:
                wg_pref_flat.extend(it["pref_opt"])
                wg_suff_flat.append(it["suff"])

        # Deduplicate strings inside this task to save encode calls, then gather
        uniq_map: dict[str, int] = {}
        uniq_list: list[str] = []

        def _idx(lst: list[str]) -> list[int]:
            ids = []
            for s in lst:
                k = uniq_map.get(s)
                if k is None:
                    k = len(uniq_list)
                    uniq_map[s] = k
                    uniq_list.append(s)
                ids.append(k)
            return ids

        ctx_ids = _idx(flat_ctx)
        full_ids = _idx(full_ctxs)
        cand_ids = _idx(flat_cands)
        wg_p_ids = _idx(wg_pref_flat) if has_wg_suff else []
        wg_s_ids = _idx(wg_suff_flat) if has_wg_suff else []

        uniq_embs = encoder.encode_fp16(uniq_list, label=f"ext:{task_name}")
        entry: dict[str, Any] = {
            "ctx_embs": uniq_embs[torch.tensor(ctx_ids, dtype=torch.int64)],
            "ctx_offsets": torch.tensor(ctx_offs, dtype=torch.int64),
            "full_ctx_embs": uniq_embs[torch.tensor(full_ids, dtype=torch.int64)],
            "cand_embs": uniq_embs[torch.tensor(cand_ids, dtype=torch.int64)],
            "cand_offsets": torch.tensor(cand_offs, dtype=torch.int64),
            "golds": torch.tensor(golds, dtype=torch.int64),
            "n_items": len(items),
        }
        if has_wg_suff:
            entry["wg_pref_opt_embs"] = uniq_embs[torch.tensor(wg_p_ids, dtype=torch.int64)].view(
                len(items), 2, -1
            )
            entry["wg_suff_embs"] = uniq_embs[torch.tensor(wg_s_ids, dtype=torch.int64)]
        encoded[task_name] = entry
    return encoded


def encode_gsm8k_splits(
    encoder: FastFrozenEncoder,
    *,
    smoke: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    train_all = parse_gsm8k_rows(GSM8K_TRAIN_PATH)
    test_all = parse_gsm8k_rows(GSM8K_TEST_PATH)

    if smoke:
        splits = {
            "train_fit": train_all[:160],
            "blind_dev": train_all[-40:],
            "test_vault": test_all[:60],
        }
    else:
        # Strict 3-way split matching Phase U (`blind_dev` = last 737 of train, `test_vault` = untouched 1,319)
        splits = {
            "train_fit": train_all[:-737],
            "blind_dev": train_all[-737:],
            "test_vault": test_all,
        }

    rng = random.Random(seed + 99)
    out: dict[str, Any] = {}
    for split_name, rows in splits.items():
        flat_sents: list[str] = []
        offsets = [0]
        q_lens: list[int] = []
        n_steps_list: list[int] = []
        corrupt_step_idx: list[int] = []
        corrupt_texts: list[str] = []
        corrupt_valid: list[bool] = []
        raw_step_texts: list[list[str]] = []

        for r in rows:
            seq = list(r["q_sents"]) + list(r["steps"]) + [r["final_sent"]]
            q_len = len(r["q_sents"])
            n_st = len(r["steps"])
            flat_sents.extend(seq)
            offsets.append(len(flat_sents))
            q_lens.append(q_len)
            n_steps_list.append(n_st)
            if split_name != "train_fit":
                raw_step_texts.append(seq)
            # Generate deterministic numeric corruption on one reasoning step
            c_idx = rng.randrange(n_st)
            c_txt, ok = corrupt_gsm8k_step_numeric(r["steps"][c_idx], rng)
            if not ok:
                for alt in range(n_st):
                    c_txt, ok = corrupt_gsm8k_step_numeric(r["steps"][alt], rng)
                    if ok:
                        c_idx = alt
                        break
            corrupt_step_idx.append(q_len + c_idx)
            corrupt_texts.append(c_txt)
            corrupt_valid.append(ok)

        embs = encoder.encode_fp16(flat_sents, label=f"gsm:{split_name}")
        c_embs = encoder.encode_fp16(corrupt_texts, label=f"gsm_cor:{split_name}")
        entry: dict[str, Any] = {
            "embeddings": embs,
            "offsets": torch.tensor(offsets, dtype=torch.int64),
            "q_lens": torch.tensor(q_lens, dtype=torch.int64),
            "n_steps": torch.tensor(n_steps_list, dtype=torch.int64),
            "corrupt_pos": torch.tensor(corrupt_step_idx, dtype=torch.int64),
            "corrupt_embs": c_embs,
            "corrupt_valid": torch.tensor(corrupt_valid, dtype=torch.bool),
            "n_problems": len(rows),
        }
        if split_name != "train_fit":
            entry["texts"] = raw_step_texts
            entry["corrupt_texts"] = corrupt_texts
        out[split_name] = entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare frozen EmbeddingGemma-2 latent corpus for Phase Z.")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--smoke", action="store_true", help="Fast tiny build for smoke verification.")
    ap.add_argument("--n-train-docs", type=int, default=24000)
    ap.add_argument("--n-val-docs", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.smoke:
        out_dir = out_dir.parent / (out_dir.name + "_smoke")
    out_dir.mkdir(parents=True, exist_ok=True)

    n_train = 300 if args.smoke else int(args.n_train_docs)
    n_val = 60 if args.smoke else int(args.n_val_docs)
    ext_max = 40 if args.smoke else None

    quotas = {
        "en_edu": int(round(n_train * 0.45)),
        "en_cosmo": int(round(n_train * 0.25)),
        "math_edu": int(round(n_train * 0.20)),
        "ru_web": n_train - int(round(n_train * 0.45)) - int(round(n_train * 0.25)) - int(round(n_train * 0.20)),
    }

    t_all = time.perf_counter()
    print(f"[Phase Z] Collecting documents (train={n_train}, val={n_val}, smoke={args.smoke})...", flush=True)
    train_docs, train_doms, train_fps = collect_multidomain_docs(
        MULTIDOMAIN_DIR / "manifest.json",
        domain_quotas=quotas,
        seed=args.seed,
    )
    val_docs, overlap_dropped = collect_val_docs(
        MULTIDOMAIN_DIR / "val_multidomain.u16.bin",
        quota=n_val,
        train_fps=train_fps,
    )
    ext_tasks = load_external_zero_shot_items(max_per_task=ext_max, seed=args.seed)

    encoder = FastFrozenEncoder(device=args.device, batch_size=args.batch_size)

    train_pack = pack_docs_to_tensors(train_docs, encoder, label="train_docs", dom_labels=train_doms)
    torch.save(train_pack, out_dir / "train_docs.pt")

    val_pack = pack_docs_to_tensors(val_docs, encoder, label="val_docs")
    torch.save(val_pack, out_dir / "val_docs.pt")
    (out_dir / "val_texts.json").write_text(json.dumps(val_docs, ensure_ascii=False), encoding="utf-8")

    ext_pack = encode_external_tasks(ext_tasks, encoder)
    torch.save(ext_pack, out_dir / "external_zs.pt")

    gsm_pack = encode_gsm8k_splits(encoder, smoke=args.smoke, seed=args.seed)
    torch.save(gsm_pack, out_dir / "gsm8k_latents.pt")

    total_sec = time.perf_counter() - t_all
    manifest = {
        "encoder": "google/embeddinggemma-2",
        "snapshot": encoder.snap.name,
        "dim": encoder.dim,
        "dtype": "float16",
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "train_docs": train_pack["n_docs"],
        "train_sents": train_pack["n_sents"],
        "train_bytes_utf8": train_pack["total_bytes_utf8"],
        "train_domain_quotas": quotas,
        "val_docs": val_pack["n_docs"],
        "val_sents": val_pack["n_sents"],
        "val_bytes_utf8": val_pack["total_bytes_utf8"],
        "val_train_overlap_dropped": int(overlap_dropped),
        "external_tasks": {k: int(v["n_items"]) for k, v in ext_pack.items()},
        "gsm8k_splits": {k: int(v["n_problems"]) for k, v in gsm_pack.items()},
        "total_sentences_encoded": int(encoder.total_encoded),
        "encode_sec": round(encoder.total_sec, 2),
        "encode_sents_per_sec": round(encoder.total_encoded / max(1e-6, encoder.total_sec), 1),
        "total_wall_sec": round(total_sec, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase Z] Done in {total_sec:.1f}s -> {out_dir}", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)

    del encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
