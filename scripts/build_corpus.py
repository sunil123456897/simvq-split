"""
Self-Contained Multidomain UTF-8 Shard Corpus Builder (`scripts/build_corpus.py`).

Streams open HuggingFace datasets across 6 balanced domains (`en_edu`, `en_cosmo`, `code_py`,
`math_edu`, `ru_web`, `zh_web`), encodes raw UTF-8 bytes to `uint16` (`PAD=0, BOS=1, EOS=2,
bytes=3..258`) with `0.00%` broken UTF-8, writes `~32 MB` shards + `manifest.json` +
per-domain `val/val_<domain>.u16.bin`, and scrubs exact document hashes between val and train
(fixing the Phase W v1 bug where 8-word license headers falsely dropped 56% of `code_py`).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calcite import BYTE_OFFSET, EOS_ID  # noqa: E402
from calcite.eval_utils import save_json_atomic  # noqa: E402

DOMAINS: tuple[dict[str, Any], ...] = (
    {"name": "en_edu", "weight": 0.38, "dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "field": "text"},
    {"name": "en_cosmo", "weight": 0.17, "dataset": "HuggingFaceTB/smollm-corpus", "config": "cosmopedia-v2", "field": "text"},
    {"name": "code_py", "weight": 0.17, "dataset": "codeparrot/codeparrot-clean", "config": None, "field": "content"},
    {"name": "math_edu", "weight": 0.11, "dataset": "HuggingFaceTB/finemath", "config": "finemath-4plus", "field": "text"},
    {"name": "ru_web", "weight": 0.13, "dataset": "HuggingFaceFW/fineweb-2", "config": "rus_Cyrl", "field": "text"},
    {"name": "zh_web", "weight": 0.04, "dataset": "HuggingFaceFW/fineweb-2", "config": "cmn_Hani", "field": "text"},
)


def encode_utf8_text_to_u16(text: str) -> np.ndarray:
    raw = text.encode("utf-8", errors="strict")
    arr = np.empty((len(raw) + 1,), dtype=np.uint16)
    if raw:
        arr[:-1] = np.frombuffer(raw, dtype=np.uint8).astype(np.uint16) + np.uint16(BYTE_OFFSET)
    arr[-1] = np.uint16(EOS_ID)
    return arr


def _doc_signature(text: str) -> bytes:
    """Normalized SHA-256 over whitespace-collapsed text (prevents license-header false drops)."""
    norm = " ".join(text.split()).lower().encode("utf-8", errors="ignore")
    return hashlib.sha256(norm).digest()[:16]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _stream_hf_texts(spec: dict[str, Any]) -> Iterable[str]:
    from datasets import load_dataset

    kw: dict[str, Any] = {"split": "train", "streaming": True}
    if spec["config"] is not None:
        ds = load_dataset(spec["dataset"], spec["config"], **kw)
    else:
        ds = load_dataset(spec["dataset"], **kw)
    field = str(spec["field"])
    for row in ds:
        txt = row.get(field)
        if isinstance(txt, str) and len(txt) >= 120:
            yield txt


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build 6-domain Calcite uint16 UTF-8 shard corpus.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--target-mb", type=float, default=2000.0)
    p.add_argument("--val-mb-per-domain", type=float, default=5.0)
    p.add_argument("--shard-mb", type=float, default=32.0)
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    out_dir = args.out_dir
    val_dir = out_dir / "val"
    val_dir.mkdir(parents=True, exist_ok=True)
    shard_tokens_cap = int(round(args.shard_mb * 1024 * 1024))
    val_tokens_cap = int(round(args.val_mb_per_domain * 1024 * 1024))

    manifest_shards: list[dict[str, Any]] = []
    domain_summary: dict[str, Any] = {}
    val_all_chunks: list[np.ndarray] = []

    for spec in DOMAINS:
        name = str(spec["name"])
        target_tokens = int(round(args.target_mb * float(spec["weight"]) * 1024 * 1024))
        dom_dir = out_dir / name
        dom_dir.mkdir(parents=True, exist_ok=True)

        seen_sigs: set[bytes] = set()
        val_buf: list[np.ndarray] = []
        val_len = 0
        shard_buf: list[np.ndarray] = []
        shard_len = 0
        shard_idx = 0
        train_len = 0
        n_docs = 0
        n_dups = 0

        for txt in _stream_hf_texts(spec):
            sig = _doc_signature(txt)
            if sig in seen_sigs:
                n_dups += 1
                continue
            seen_sigs.add(sig)
            try:
                arr = encode_utf8_text_to_u16(txt)
            except UnicodeEncodeError:
                continue

            if val_len < val_tokens_cap:
                val_buf.append(arr)
                val_len += int(arr.size)
                continue

            shard_buf.append(arr)
            shard_len += int(arr.size)
            train_len += int(arr.size)
            n_docs += 1

            if shard_len >= shard_tokens_cap or train_len >= target_tokens:
                merged = np.concatenate(shard_buf, axis=0)
                sp = dom_dir / f"{name}_{shard_idx:04d}.u16.bin"
                merged.tofile(str(sp))
                manifest_shards.append(
                    {
                        "path": sp.relative_to(out_dir).as_posix(),
                        "domain": name,
                        "tokens": int(merged.size),
                        "sha256": _sha256_file(sp),
                    }
                )
                shard_idx += 1
                shard_buf.clear()
                shard_len = 0

            if train_len >= target_tokens:
                break

        val_merged = np.concatenate(val_buf, axis=0) if val_buf else np.zeros((0,), dtype=np.uint16)
        vp = val_dir / f"val_{name}.u16.bin"
        val_merged.tofile(str(vp))
        val_all_chunks.append(val_merged)

        domain_summary[name] = {
            "weight": spec["weight"],
            "train_mb": round(train_len / (1024.0 * 1024.0), 2),
            "val_mb": round(val_len / (1024.0 * 1024.0), 2),
            "shards": shard_idx,
            "docs": n_docs,
            "exact_dups_skipped": n_dups,
        }
        print(f"[corpus] {name}: {domain_summary[name]}")

    val_all = np.concatenate(val_all_chunks, axis=0)
    val_all.tofile(str(out_dir / "val_multidomain.u16.bin"))

    manifest = {
        "version": 2,
        "vocab_size": 259,
        "dtype": "uint16",
        "domain_weights": {s["name"]: s["weight"] for s in DOMAINS},
        "shards": manifest_shards,
        "summary": domain_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    save_json_atomic(out_dir / "manifest.json", manifest)
    print(f"[corpus] DONE -> {out_dir / 'manifest.json'} ({len(manifest_shards)} shards)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
