"""
Phase W Multi-Domain Contamination-Scrubbed UTF-8 Corpus Builder
(`scripts/scale_v7/build_multidomain_corpus.py`).

Streams 6 verified ungated HuggingFace domains into `uint16` shards (`ByteBPETokenizer`
wire layout `PAD=0, BOS=1, EOS=2, bytes=3..258`), scrubs against a comprehensive held-out
contamination blocklist (Phase K/T `val_utf8.u16.bin`, `OpenWeb-6`, all 7 HF external
benchmarks, `GSM8K test`, Paraphrase/ICL templates), isolates a strictly disjoint multi-domain
validation split (`val_multidomain.u16.bin` + per-domain `val_<dom>.u16.bin`), merges all
domain manifests via `prepare_shards.merge_domain_manifests`, and validates `0.00%` broken
UTF-8 across every produced shard.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Sequence
import zlib

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    DATA_CACHE_DIR,
    ByteBPETokenizer,
    build_eval_bundles,
    load_utf8_corpus_array,
    save_json_atomic,
)
from benchmarks.phase_q_icl_probe import _build_icl_task_examples  # noqa: E402
from benchmarks.phase_q_paraphrase_probe import (  # noqa: E402
    EVAL_ENTITIES,
    QUERY_TEMPLATES,
    STMT_TEMPLATES,
)
from scripts.phase_r.eval_phase_t_external import (  # noqa: E402
    GSM8K_TEST_PATH,
    _load_external_tasks,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import PHASE_R_OUT_DIR  # noqa: E402
from scripts.scale_v7.prepare_shards import (  # noqa: E402
    BYTE_OFFSET,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
    encode_utf8_text_to_u16,
    merge_domain_manifests,
    sha256_file,
    write_text_shards,
)


@dataclass(frozen=True)
class HFSourceSpec:
    repo: str
    config: str | None
    split: str
    text_field: str


@dataclass(frozen=True)
class DomainSpec:
    name: str
    weight: float
    primary: HFSourceSpec
    fallback: HFSourceSpec | None = None
    is_code: bool = False


DEFAULT_DOMAIN_SPECS: tuple[DomainSpec, ...] = (
    DomainSpec(
        name="en_edu",
        weight=0.38,
        primary=HFSourceSpec("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
        fallback=None,
    ),
    DomainSpec(
        name="en_cosmo",
        weight=0.17,
        primary=HFSourceSpec("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "text"),
        fallback=HFSourceSpec("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
    ),
    DomainSpec(
        name="code_py",
        weight=0.17,
        primary=HFSourceSpec("codeparrot/codeparrot-clean", None, "train", "content"),
        fallback=HFSourceSpec("Nan-Do/code-search-net-python", None, "train", "code"),
        is_code=True,
    ),
    DomainSpec(
        name="math_edu",
        weight=0.11,
        primary=HFSourceSpec("HuggingFaceTB/finemath", "finemath-4plus", "train", "text"),
        fallback=HFSourceSpec("open-web-math/open-web-math", None, "train", "text"),
    ),
    DomainSpec(
        name="ru_web",
        weight=0.13,
        primary=HFSourceSpec("HuggingFaceFW/fineweb-2", "rus_Cyrl", "train", "text"),
        fallback=HFSourceSpec("wikimedia/wikipedia", "20231101.ru", "train", "text"),
    ),
    DomainSpec(
        name="zh_web",
        weight=0.04,
        primary=HFSourceSpec("HuggingFaceFW/fineweb-2", "cmn_Hani", "train", "text"),
        fallback=HFSourceSpec("wikimedia/wikipedia", "20231101.zh", "train", "text"),
    ),
)

DEFAULT_OUT_DIR: Path = DATA_CACHE_DIR / "multidomain_s3_v1"
DEFAULT_META_JSON: Path = PHASE_R_OUT_DIR / "phase_w_corpus_meta.json"


def normalize_for_fingerprint(text: str) -> str:
    return " ".join(text.lower().split())


def extract_fingerprints(
    text: str,
    *,
    ngram_words: int = 8,
    cjk_win: int = 24,
    min_chars: int = 40,
    max_fps: int = 4096,
) -> list[str]:
    """
    Extracts shift-invariant fingerprints for exact contamination scrubbing:
    - Whitespace-delimited text (EN, RU, Python, Math): stride-1 `ngram_words`-word shingles
      (100% invariant to arbitrary prefix/suffix insertion).
    - Low-space scripts (e.g. CJK): content-defined 24-char shingles (`crc32 & 0x7 == 0`)
      plus endpoints so substring contamination is shift-invariant there too.
    """
    norm = normalize_for_fingerprint(text)
    if len(norm) < min_chars:
        return []
    words = norm.split(" ")
    if len(words) >= ngram_words:
        n_sh = len(words) - ngram_words + 1
        if n_sh <= max_fps:
            return [" ".join(words[i : i + ngram_words]) for i in range(n_sh)]
        step = max(1, n_sh // max_fps)
        return [" ".join(words[i : i + ngram_words]) for i in range(0, n_sh, step)][:max_fps]

    # Low-space / CJK fallback: content-defined shift-invariant character shingles
    if len(norm) <= cjk_win:
        return [norm]
    fps: list[str] = [norm[:cjk_win], norm[-cjk_win:]]
    for i in range(1, len(norm) - cjk_win):
        ch = norm[i : i + cjk_win]
        if (zlib.crc32(ch.encode("utf-8")) & 0x7) == 0:
            fps.append(ch)
            if len(fps) >= max_fps:
                break
    return fps


def is_contaminated(text: str, blocklist: set[str]) -> bool:
    if not blocklist:
        return False
    norm = normalize_for_fingerprint(text)
    if len(norm) < 40:
        return False
    words = norm.split(" ")
    if len(words) >= 8:
        for i in range(len(words) - 7):
            if " ".join(words[i : i + 8]) in blocklist:
                return True
        return False
    for fp in extract_fingerprints(text):
        if fp in blocklist:
            return True
    return False


def _add_text_to_blocklist(text: str, blocklist: set[str], *, max_fps: int = 4096) -> int:
    fps = extract_fingerprints(text, max_fps=max_fps)
    before = len(blocklist)
    blocklist.update(fps)
    return len(blocklist) - before


def _decode_u16_ids_to_text(ids: Sequence[int] | np.ndarray) -> str:
    arr = np.asarray(ids, dtype=np.int64)
    mask = (arr >= BYTE_OFFSET) & (arr < VOCAB_SIZE)
    raw = (arr[mask] - BYTE_OFFSET).astype(np.uint8).tobytes()
    return raw.decode("utf-8", errors="ignore")


def build_heldout_blocklist(
    *,
    val_bin: Path | None = None,
    include_ow6: bool = True,
    include_hf_external: bool = True,
    include_gsm8k: bool = True,
    include_probes: bool = True,
    seed: int = 2026,
) -> tuple[set[str], dict[str, int]]:
    """
    Constructs the comprehensive shift-invariant shingle blocklist covering all held-out
    internal, OpenWeb-6, external HF, GSM8K, and cognitive probe evaluation benchmarks.
    """
    blocklist: set[str] = set()
    counts: dict[str, int] = {}

    # 1. Canonical Phase K/T validation memmap (`data_cache/val_utf8.u16.bin`)
    val_path = val_bin if val_bin is not None else (DATA_CACHE_DIR / "val_utf8.u16.bin")
    added_val = 0
    if val_path.is_file():
        val_mm = load_utf8_corpus_array(val_path)
        n_val = int(len(val_mm))
        # Sample 128-byte windows every 512 bytes across the entire 23.47 MB validation file
        for pos in range(0, max(0, n_val - 128), 512):
            txt = _decode_u16_ids_to_text(val_mm[pos : pos + 128])
            added_val += _add_text_to_blocklist(txt, blocklist, max_fps=4)
    counts["val_utf8_bin"] = added_val

    # 2. OpenWeb-6 evaluation bundles
    added_ow6 = 0
    if include_ow6:
        try:
            tok = ByteBPETokenizer(merges=[])
            _, eval_wins, _, _, _ = build_eval_bundles(ROOT_DIR, tok, n_eval=150, seq_len=512)
            for _dom, seqs in eval_wins.items():
                for seq in seqs:
                    added_ow6 += _add_text_to_blocklist(_decode_u16_ids_to_text(seq), blocklist)
        except Exception as exc:
            print(f"  [blocklist] WARN: OW6 skipped ({type(exc).__name__}: {exc})", flush=True)
    counts["openweb_6"] = added_ow6

    # 3. All 7 HF external zero-shot benchmarks (ARC-E/C, HellaSwag, PIQA, BoolQ, WinoGrande, LAMBADA)
    added_ext = 0
    if include_hf_external:
        tasks = _load_external_tasks(max_per_task=None, seed=int(seed))
        for tname, (_repo, _split, _ntot, items) in tasks.items():
            if tname == "LAMBADA":
                for ctx_ids, tgt_ids in items:
                    added_ext += _add_text_to_blocklist(
                        _decode_u16_ids_to_text(list(ctx_ids) + list(tgt_ids)), blocklist
                    )
            else:
                for ctx_str, choices, _gold in items:
                    if ctx_str:
                        added_ext += _add_text_to_blocklist(str(ctx_str), blocklist)
                    for ch in choices:
                        if isinstance(ch, tuple):
                            added_ext += _add_text_to_blocklist(f"{ch[0]}{ch[1]}", blocklist)
                        else:
                            added_ext += _add_text_to_blocklist(f"{ctx_str}{ch}", blocklist)
    counts["hf_external_7"] = added_ext

    # 4. GSM8K test split (`benchmarks/gsm8k/test.jsonl`)
    added_gsm = 0
    if include_gsm8k and GSM8K_TEST_PATH.is_file():
        with GSM8K_TEST_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line_s = line.strip()
                if not line_s:
                    continue
                row = json.loads(line_s)
                added_gsm += _add_text_to_blocklist(str(row.get("question", "")), blocklist)
    counts["gsm8k_test"] = added_gsm

    # 5. Paraphrase & ICL probe templates
    added_probes = 0
    if include_probes:
        for ent in EVAL_ENTITIES:
            for tpl in STMT_TEMPLATES:
                added_probes += _add_text_to_blocklist(tpl.format(e=ent, v="76NT9F6M"), blocklist)
            for tpl in QUERY_TEMPLATES:
                added_probes += _add_text_to_blocklist(tpl.format(e=ent), blocklist)
        for r_i, rule in enumerate(("T1_BracketSwap", "T2_JsonToPipe", "T3_WrapRule")):
            seqs, _, _ = _build_icl_task_examples(rule, n_samples=24, k_shots=4, seed=9501 + 37 * r_i)
            for seq in seqs:
                added_probes += _add_text_to_blocklist(_decode_u16_ids_to_text(seq), blocklist)
    counts["paraphrase_and_icl"] = added_probes

    counts["total_unique_hashes"] = len(blocklist)
    return blocklist, counts


def passes_domain_filter(
    text: str,
    *,
    is_code: bool = False,
    min_doc_bytes: int = 128,
    max_doc_bytes: int = 65_536,
) -> bool:
    if not text:
        return False
    try:
        raw = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        return False
    n_b = len(raw)
    if n_b < min_doc_bytes or n_b > max_doc_bytes:
        return False
    if "\x00" in text:
        return False
    if is_code:
        lines = text.splitlines()
        if not lines:
            return False
        if max(len(ln) for ln in lines) > 400:
            return False
        n_alpha = sum(1 for ch in text if ch.isalpha())
        if n_alpha / float(max(1, len(text))) < 0.25:
            return False
    return True


def _iter_hf_source_with_retry(
    src: HFSourceSpec,
    *,
    max_retries: int = 5,
    skip_docs: int = 0,
) -> Iterable[str]:
    from datasets import load_dataset

    seen = 0
    attempt = 0
    while attempt < max_retries:
        try:
            ds = load_dataset(src.repo, src.config, split=src.split, streaming=True)
            idx = 0
            for row in ds:
                if idx < max(seen, skip_docs):
                    idx += 1
                    continue
                idx += 1
                seen = idx
                val = row.get(src.text_field)
                if isinstance(val, str) and val:
                    yield val
            return
        except Exception as exc:
            attempt += 1
            wait_s = min(60.0, float(2 ** attempt))
            print(
                f"  [HF retry {attempt}/{max_retries}] {src.repo} ({src.config}) failed at doc {seen}: "
                f"{type(exc).__name__}: {str(exc)[:140]} | sleeping {wait_s:.0f}s",
                flush=True,
            )
            if attempt >= max_retries:
                raise
            time.sleep(wait_s)


def build_domain_from_iterable(
    domain_name: str,
    doc_iter: Iterable[str],
    *,
    out_dir: Path,
    target_train_tokens: int,
    target_val_tokens: int,
    blocklist: set[str],
    shard_tokens: int = 32_000_000,
    is_code: bool = False,
    min_doc_bytes: int = 128,
    max_doc_bytes: int = 65_536,
    source_label: str = "custom",
) -> dict[str, Any]:
    """
    Streams clean, deduplicated, contamination-scrubbed documents from `doc_iter` into:
      1) `out_dir/val/val_<domain>.u16.bin` (collected FIRST, then fingerprinted into `blocklist`)
      2) `out_dir/shards/<domain>/shard_*.u16.bin` + `manifest.json` (STRICTLY disjoint from val)
    """
    t0 = time.perf_counter()
    val_dir = out_dir / "val"
    val_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = out_dir / "shards" / domain_name
    shard_dir.mkdir(parents=True, exist_ok=True)

    val_path = val_dir / f"val_{domain_name}.u16.bin"
    seen_doc_hashes: set[bytes] = set()

    val_parts: list[np.ndarray] = []
    val_toks = 0
    val_docs = 0
    train_toks = 0
    train_docs = 0
    scrubbed_docs = 0
    filtered_docs = 0
    dup_docs = 0

    def _clean_stream_for_train() -> Iterable[str]:
        nonlocal val_toks, val_docs, train_toks, train_docs, scrubbed_docs, filtered_docs, dup_docs
        val_flushed = target_val_tokens <= 0
        last_log_t = time.perf_counter()

        for raw_doc in doc_iter:
            if not passes_domain_filter(
                raw_doc, is_code=is_code, min_doc_bytes=min_doc_bytes, max_doc_bytes=max_doc_bytes
            ):
                filtered_docs += 1
                continue

            doc_h = hashlib.blake2b(raw_doc.encode("utf-8"), digest_size=16).digest()
            if doc_h in seen_doc_hashes:
                dup_docs += 1
                continue

            if is_contaminated(raw_doc, blocklist):
                scrubbed_docs += 1
                continue

            seen_doc_hashes.add(doc_h)

            if not val_flushed:
                enc_v = encode_utf8_text_to_u16(raw_doc, add_bos=False, add_eos=True, validate_utf8=True)
                val_parts.append(enc_v)
                val_toks += int(enc_v.size)
                val_docs += 1
                # Seal every val document's fingerprints into the blocklist before ANY train doc
                _add_text_to_blocklist(raw_doc, blocklist)
                if val_toks >= target_val_tokens:
                    cat_v = np.concatenate(val_parts) if len(val_parts) > 1 else val_parts[0]
                    tmp_v = val_path.with_suffix(".bin.tmp")
                    cat_v.astype("<u2", copy=False).tofile(tmp_v)
                    tmp_v.replace(val_path)
                    val_parts.clear()
                    val_flushed = True
                    print(
                        f"  [{domain_name}] val sealed: {val_toks:,} toks ({val_docs} docs) -> {val_path.name}",
                        flush=True,
                    )
                continue

            # Train phase
            doc_bytes = len(raw_doc.encode("utf-8")) + 1  # +1 for EOS
            train_toks += doc_bytes
            train_docs += 1
            yield raw_doc

            now = time.perf_counter()
            if now - last_log_t >= 20.0:
                pct = 100.0 * min(1.0, float(train_toks) / float(max(1, target_train_tokens)))
                rate_mbs = (train_toks / 1e6) / max(1e-3, now - t0)
                print(
                    f"  [{domain_name}] {train_toks / 1e6:6.1f}/{target_train_tokens / 1e6:.1f} MB "
                    f"({pct:5.1f}%) | docs={train_docs:,} scrubbed={scrubbed_docs} "
                    f"dup={dup_docs} | {rate_mbs:.2f} MB/s",
                    flush=True,
                )
                last_log_t = now

            if train_toks >= target_train_tokens:
                break

        if not val_flushed and val_parts:
            cat_v = np.concatenate(val_parts) if len(val_parts) > 1 else val_parts[0]
            tmp_v = val_path.with_suffix(".bin.tmp")
            cat_v.astype("<u2", copy=False).tofile(tmp_v)
            tmp_v.replace(val_path)
            val_parts.clear()

    manifest_path = write_text_shards(
        _clean_stream_for_train(),
        shard_dir,
        shard_tokens=shard_tokens,
        domain=domain_name,
        add_bos=False,
        add_eos=True,
        validate_utf8=True,
        prefix=f"{domain_name}_shard",
    )
    m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_train_toks = int(m_data["total_tokens"])
    dt = time.perf_counter() - t0
    meta = {
        "domain": domain_name,
        "source": source_label,
        "manifest_path": str(manifest_path),
        "val_path": str(val_path) if val_path.is_file() else "",
        "n_shards": len(m_data["shards"]),
        "train_tokens": actual_train_toks,
        "train_mb": round(actual_train_toks / 1e6, 3),
        "train_docs": int(train_docs),
        "val_tokens": int(val_toks),
        "val_mb": round(val_toks / 1e6, 3),
        "val_docs": int(val_docs),
        "scrubbed_docs": int(scrubbed_docs),
        "filtered_docs": int(filtered_docs),
        "duplicate_docs": int(dup_docs),
        "elapsed_sec": round(dt, 2),
        "val_sha256": sha256_file(val_path) if val_path.is_file() else "",
    }
    save_json_atomic(shard_dir / ".done.json", meta)
    print(
        f"  [{domain_name} DONE] train={meta['train_mb']:.2f} MB ({meta['n_shards']} shards, "
        f"{train_docs:,} docs) | val={meta['val_mb']:.2f} MB | scrubbed={scrubbed_docs} | {dt:.1f}s",
        flush=True,
    )
    return meta


def validate_u16_utf8_file(path: Path) -> dict[str, Any]:
    """
    Validates a `.u16.bin` file for exact `ByteBPETokenizer` invariants:
    - `0` PAD tokens (`id == 0`), `min_id >= 2`, `max_id <= 258`
    - `0.00%` broken UTF-8 bytes when split on `EOS_ID = 2` (checked in streaming chunks so RAM stays bounded).
    """
    mm = np.memmap(path, dtype=np.uint16, mode="r")
    n = int(mm.size)
    if n == 0:
        raise ValueError(f"Empty u16 file: {path}")

    min_id = 65535
    max_id = 0
    pad_count = 0
    eos_count = 0
    broken_segments = 0
    checked_segments = 0

    # Check boundary UTF-8 integrity and decode every EOS-delimited segment strictly
    # Stream in 8M-token slices keeping any partial trailing document across slice boundary
    carry = bytearray()
    chunk_sz = 8_000_000
    try:
        for start in range(0, n, chunk_sz):
            sl = np.asarray(mm[start : min(n, start + chunk_sz)], dtype=np.uint16)
            lo = int(sl.min())
            hi = int(sl.max())
            if lo < min_id:
                min_id = lo
            if hi > max_id:
                max_id = hi
            pad_count += int(np.count_nonzero(sl == PAD_ID))
            if lo < EOS_ID or hi >= VOCAB_SIZE:
                raise ValueError(
                    f"Out-of-range token IDs in {path.name}: min={lo}, max={hi} (expected [2, {VOCAB_SIZE - 1}])"
                )
            eos_locs = np.flatnonzero(sl == EOS_ID)
            eos_count += int(eos_locs.size)
            prev = 0
            for e_idx in eos_locs.tolist():
                seg_ids = sl[prev:e_idx]
                if carry:
                    if seg_ids.size > 0:
                        carry.extend((seg_ids - np.uint16(BYTE_OFFSET)).astype(np.uint8).tobytes())
                    raw_bytes = bytes(carry)
                    carry.clear()
                else:
                    raw_bytes = (seg_ids - np.uint16(BYTE_OFFSET)).astype(np.uint8).tobytes()
                if raw_bytes:
                    checked_segments += 1
                    try:
                        raw_bytes.decode("utf-8", errors="strict")
                    except UnicodeDecodeError:
                        broken_segments += 1
                prev = e_idx + 1
            if prev < sl.size:
                tail = sl[prev:]
                carry.extend((tail - np.uint16(BYTE_OFFSET)).astype(np.uint8).tobytes())
        if carry:
            checked_segments += 1
            try:
                bytes(carry).decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                broken_segments += 1
            carry.clear()
    finally:
        if hasattr(mm, "_mmap") and mm._mmap is not None:
            mm._mmap.close()

    broken_pct = 100.0 * broken_segments / max(1, checked_segments)
    if pad_count != 0 or broken_segments != 0:
        raise ValueError(
            f"UTF-8 validation failed on {path.name}: pad_count={pad_count}, "
            f"broken_segments={broken_segments}/{checked_segments} ({broken_pct:.4f}%)"
        )
    return {
        "path": path.name,
        "n_tokens": n,
        "min_id": min_id,
        "max_id": max_id,
        "pad_count": pad_count,
        "eos_count": eos_count,
        "checked_segments": checked_segments,
        "broken_segments": broken_segments,
        "broken_utf8_pct": round(broken_pct, 6),
    }


def validate_multidomain_corpus(manifest_path: Path, val_path: Path) -> dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    shard_checks: list[dict[str, Any]] = []
    tot_tokens = 0
    for s in data["shards"]:
        sp = Path(s["path"])
        if not sp.is_absolute():
            sp = (manifest_path.parent / sp).resolve()
        chk = validate_u16_utf8_file(sp)
        if chk["n_tokens"] != int(s["n_tokens"]):
            raise ValueError(
                f"Shard token count mismatch for {sp.name}: disk={chk['n_tokens']} vs manifest={s['n_tokens']}"
            )
        tot_tokens += chk["n_tokens"]
        shard_checks.append(chk)
    if tot_tokens != int(data["total_tokens"]):
        raise ValueError(
            f"Manifest total_tokens mismatch: sum={tot_tokens} vs manifest={data['total_tokens']}"
        )
    val_chk = validate_u16_utf8_file(val_path) if val_path.is_file() else None
    return {
        "n_shards_validated": len(shard_checks),
        "total_train_tokens_verified": tot_tokens,
        "max_broken_utf8_pct": max((c["broken_utf8_pct"] for c in shard_checks), default=0.0),
        "total_pad_tokens": sum(c["pad_count"] for c in shard_checks),
        "val_check": val_chk,
        "all_valid": True,
    }


def _concatenate_u16_files(paths: Sequence[Path], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".bin.tmp")
    total_toks = 0
    with tmp.open("wb") as fout:
        for p in paths:
            if not p.is_file():
                continue
            raw = p.read_bytes()
            if (len(raw) % 2) != 0:
                raise ValueError(f"Odd byte length in u16 file: {p}")
            fout.write(raw)
            total_toks += len(raw) // 2
    tmp.replace(out_path)
    return total_toks


def _combined_hf_stream(spec: DomainSpec) -> Iterable[str]:
    yielded = 0
    try:
        for doc in _iter_hf_source_with_retry(spec.primary):
            yielded += 1
            yield doc
    except Exception as exc:
        if spec.fallback is None:
            raise
        print(
            f"  [{spec.name}] primary {spec.primary.repo} failed after {yielded} docs "
            f"({type(exc).__name__}: {str(exc)[:120]}); switching to fallback {spec.fallback.repo}",
            flush=True,
        )
    if spec.fallback is not None:
        for doc in _iter_hf_source_with_retry(spec.fallback):
            yield doc


def build_multidomain_corpus(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    meta_json: Path = DEFAULT_META_JSON,
    target_mb: float = 2000.0,
    val_mb_per_domain: float = 5.0,
    shard_tokens: int = 32_000_000,
    domains: Sequence[DomainSpec] = DEFAULT_DOMAIN_SPECS,
    include_hf_external_blocklist: bool = True,
    seed: int = 2026,
    smoke: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eff_target_mb = 0.5 if smoke else float(target_mb)
    eff_val_mb = 0.05 if smoke else float(val_mb_per_domain)
    eff_shard_toks = 250_000 if smoke else int(shard_tokens)
    active_domains = list(domains[:2] if smoke else domains)

    print(
        f"\n=== [Phase W Corpus Build] out={out_dir} | target={eff_target_mb:.1f} MB | "
        f"val={eff_val_mb:.2f} MB/domain | domains={[d.name for d in active_domains]} ===",
        flush=True,
    )
    blocklist, bl_counts = build_heldout_blocklist(
        include_ow6=not smoke,
        include_hf_external=(include_hf_external_blocklist and not smoke),
        include_gsm8k=True,
        include_probes=True,
        seed=seed,
    )
    print(f"  [blocklist] {bl_counts}", flush=True)

    weight_sum = sum(d.weight for d in active_domains)
    domain_metas: dict[str, dict[str, Any]] = {}
    domain_manifests: list[Path] = []
    val_files: list[Path] = []

    for spec in active_domains:
        dom_target_toks = int(round((eff_target_mb * (spec.weight / weight_sum)) * 1_000_000))
        dom_val_toks = int(round(eff_val_mb * 1_000_000))
        done_path = out_dir / "shards" / spec.name / ".done.json"
        m_path = out_dir / "shards" / spec.name / "manifest.json"
        v_path = out_dir / "val" / f"val_{spec.name}.u16.bin"

        if done_path.is_file() and m_path.is_file() and v_path.is_file():
            prev = json.loads(done_path.read_text(encoding="utf-8"))
            if int(prev.get("train_tokens", 0)) >= int(0.95 * dom_target_toks):
                print(
                    f"  [{spec.name}] resuming from completed domain cache "
                    f"({prev['train_mb']:.2f} MB train, {prev['val_mb']:.2f} MB val)",
                    flush=True,
                )
                # Still load val fingerprints into blocklist to protect subsequent domains
                v_mm = load_utf8_corpus_array(v_path)
                for pos in range(0, max(0, len(v_mm) - 128), 512):
                    _add_text_to_blocklist(_decode_u16_ids_to_text(v_mm[pos : pos + 128]), blocklist)
                domain_metas[spec.name] = prev
                domain_manifests.append(m_path)
                val_files.append(v_path)
                continue

        src_label = f"{spec.primary.repo}:{spec.primary.config or 'default'}"
        print(
            f"\n--- Building domain `{spec.name}` ({src_label}) | "
            f"target={dom_target_toks / 1e6:.1f} MB + {dom_val_toks / 1e6:.2f} MB val ---",
            flush=True,
        )
        meta = build_domain_from_iterable(
            spec.name,
            _combined_hf_stream(spec),
            out_dir=out_dir,
            target_train_tokens=dom_target_toks,
            target_val_tokens=dom_val_toks,
            blocklist=blocklist,
            shard_tokens=eff_shard_toks,
            is_code=spec.is_code,
            source_label=src_label,
        )
        domain_metas[spec.name] = meta
        domain_manifests.append(Path(meta["manifest_path"]))
        if meta["val_path"]:
            val_files.append(Path(meta["val_path"]))

    merged_manifest = merge_domain_manifests(domain_manifests, out_dir / "manifest.json")
    val_merged_path = out_dir / "val_multidomain.u16.bin"
    val_total_toks = _concatenate_u16_files(val_files, val_merged_path)
    val_check_summary = validate_multidomain_corpus(merged_manifest, val_merged_path)

    total_train_toks = sum(int(m["train_tokens"]) for m in domain_metas.values())
    total_scrubbed = sum(int(m["scrubbed_docs"]) for m in domain_metas.values())
    elapsed = time.perf_counter() - t0

    summary = {
        "phase": "Phase_W_MultiDomain_Corpus",
        "pure_system1": True,
        "smoke": bool(smoke),
        "out_dir": str(out_dir),
        "manifest_path": str(merged_manifest),
        "val_multidomain_path": str(val_merged_path),
        "target_mb": round(eff_target_mb, 3),
        "total_train_tokens": int(total_train_toks),
        "total_train_mb": round(total_train_toks / 1e6, 3),
        "total_val_tokens": int(val_total_toks),
        "total_val_mb": round(val_total_toks / 1e6, 3),
        "heldout_blocklist_hashes": int(bl_counts["total_unique_hashes"]),
        "blocklist_breakdown": bl_counts,
        "total_scrubbed_docs": int(total_scrubbed),
        "domains": domain_metas,
        "validation": val_check_summary,
        "elapsed_sec": round(elapsed, 2),
    }
    save_json_atomic(out_dir / "corpus_meta.json", summary)
    if not smoke:
        save_json_atomic(meta_json, summary)
    print(
        f"\n[Phase W Corpus DONE] train={summary['total_train_mb']:.2f} MB "
        f"({summary['validation']['n_shards_validated']} shards, 0.00% broken UTF-8) | "
        f"val={summary['total_val_mb']:.2f} MB | scrubbed={total_scrubbed} | {elapsed:.1f}s",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Build Phase W multi-domain UTF-8 uint16 corpus.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--meta-json", type=Path, default=DEFAULT_META_JSON)
    ap.add_argument("--target-mb", type=float, default=2000.0)
    ap.add_argument("--val-mb-per-domain", type=float, default=5.0)
    ap.add_argument("--shard-tokens", type=int, default=32_000_000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    build_multidomain_corpus(
        out_dir=args.out_dir,
        meta_json=args.meta_json,
        target_mb=args.target_mb,
        val_mb_per_domain=args.val_mb_per_domain,
        shard_tokens=args.shard_tokens,
        seed=args.seed,
        smoke=bool(args.smoke),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
