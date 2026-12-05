"""
UTF-8 `uint16` Binary Shard Preparer & Manifest Builder (`scripts/scale_v7/prepare_shards.py`).

Uses the exact `ByteBPETokenizer` byte-ID layout (`PAD=0, BOS=1, EOS=2, bytes=3..258`)
so all shards are 100% wire-compatible with `data_cache/train_utf8.u16.bin` and `CalciteV7LM`.
Supports zero-copy wrapping of existing `.u16.bin` files, chunked writing from text/JSONL
streams with strict UTF-8 validation (`0.00%` broken bytes), and multi-domain manifest merging.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from simvq_split.tokenizer import ByteBPETokenizer  # noqa: E402

MANIFEST_VERSION = 1
PAD_ID = int(ByteBPETokenizer.PAD_ID)
BOS_ID = int(ByteBPETokenizer.BOS_ID)
EOS_ID = int(ByteBPETokenizer.EOS_ID)
BYTE_OFFSET = int(ByteBPETokenizer.BYTE_OFFSET)
VOCAB_SIZE = BYTE_OFFSET + 256


def encode_utf8_text_to_u16(
    text: str,
    *,
    add_bos: bool = False,
    add_eos: bool = True,
    validate_utf8: bool = True,
) -> np.ndarray:
    """
    Encodes a Python string to exact `ByteBPETokenizer` raw-byte `uint16` IDs (`3..258` + BOS/EOS).
    """
    raw_bytes = text.encode("utf-8", errors="strict" if validate_utf8 else "replace")
    if validate_utf8:
        raw_bytes.decode("utf-8", errors="strict")
    n_raw = len(raw_bytes)
    extra = (1 if add_bos else 0) + (1 if add_eos else 0)
    out = np.empty((n_raw + extra,), dtype=np.uint16)
    pos = 0
    if add_bos:
        out[pos] = np.uint16(BOS_ID)
        pos += 1
    if n_raw > 0:
        arr_u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
        out[pos : pos + n_raw] = arr_u8.astype(np.uint16) + np.uint16(BYTE_OFFSET)
        pos += n_raw
    if add_eos:
        out[pos] = np.uint16(EOS_ID)
    return out


def sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _save_manifest_atomic(path: Path, manifest: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


def _finalize_manifest(shards: list[dict[str, Any]], *, eos_token_id: int = EOS_ID) -> dict[str, Any]:
    domains = sorted({str(s["domain"]) for s in shards})
    total_tokens = int(sum(int(s["n_tokens"]) for s in shards))
    return {
        "version": MANIFEST_VERSION,
        "dtype": "uint16",
        "vocab_size": VOCAB_SIZE,
        "pad_token_id": PAD_ID,
        "bos_token_id": BOS_ID,
        "eos_token_id": int(eos_token_id),
        "byte_offset": BYTE_OFFSET,
        "total_tokens": total_tokens,
        "domains": domains,
        "shards": shards,
    }


def write_text_shards(
    texts: Iterable[str],
    out_dir: Path | str,
    *,
    shard_tokens: int = 32_000_000,
    domain: str = "default",
    add_bos: bool = False,
    add_eos: bool = True,
    validate_utf8: bool = True,
    prefix: str = "shard",
) -> Path:
    """
    Streams UTF-8 documents into bounded `.u16.bin` shards + atomic `manifest.json`.
    Documents are never split across UTF-8 codepoint boundaries (`0.00%` broken bytes).
    """
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    max_toks = max(16, int(shard_tokens))

    shards: list[dict[str, Any]] = []
    buf_parts: list[np.ndarray] = []
    buf_len = 0
    shard_idx = 0

    def _flush() -> None:
        nonlocal buf_parts, buf_len, shard_idx
        if buf_len <= 0:
            return
        cat = np.concatenate(buf_parts) if len(buf_parts) > 1 else buf_parts[0]
        fname = f"{prefix}_{shard_idx:06d}.u16.bin"
        fpath = dst_dir / fname
        tmp = fpath.with_suffix(".bin.tmp")
        cat.astype("<u2", copy=False).tofile(tmp)
        tmp.replace(fpath)
        shards.append(
            {
                "shard_id": shard_idx,
                "path": fname,
                "domain": str(domain),
                "n_tokens": int(cat.size),
                "sha256": sha256_file(fpath),
            }
        )
        shard_idx += 1
        buf_parts = []
        buf_len = 0

    for doc in texts:
        if not doc:
            continue
        enc = encode_utf8_text_to_u16(
            doc, add_bos=add_bos, add_eos=add_eos, validate_utf8=validate_utf8
        )
        if buf_len > 0 and buf_len + int(enc.size) > max_toks:
            _flush()
        if int(enc.size) > max_toks:
            offset = 0
            n_enc = int(enc.size)
            while offset < n_enc:
                end = min(n_enc, offset + max_toks)
                if end < n_enc:
                    back = 0
                    while back < 4 and end > offset + 1:
                        v = int(enc[end])
                        if BYTE_OFFSET + 0x80 <= v <= BYTE_OFFSET + 0xBF:
                            end -= 1
                            back += 1
                        else:
                            break
                buf_parts.append(enc[offset:end])
                buf_len += end - offset
                _flush()
                offset = end
        else:
            buf_parts.append(enc)
            buf_len += int(enc.size)

    _flush()
    if not shards:
        raise ValueError("No non-empty documents provided to write_text_shards().")

    manifest = _finalize_manifest(shards)
    return _save_manifest_atomic(dst_dir / "manifest.json", manifest)


def build_manifest_from_u16(
    u16_path: Path | str,
    out_manifest_path: Path | str,
    *,
    domain: str = "default",
    compute_sha256: bool = True,
) -> Path:
    """
    Zero-copy manifest wrapping an existing `.u16.bin` file (e.g. `data_cache/train_utf8.u16.bin`).
    """
    src = Path(u16_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"u16 corpus file not found: {src}")
    n_bytes = int(src.stat().st_size)
    if n_bytes < 2 or (n_bytes % 2) != 0:
        raise ValueError(f"Expected non-empty even-byte uint16 file, got {n_bytes} bytes: {src}")
    n_tokens = n_bytes // 2
    out_p = Path(out_manifest_path).resolve()
    try:
        rel_path = str(src.relative_to(out_p.parent).as_posix())
    except ValueError:
        rel_path = str(src.as_posix())
    entry = {
        "shard_id": 0,
        "path": rel_path,
        "domain": str(domain),
        "n_tokens": int(n_tokens),
        "sha256": sha256_file(src) if compute_sha256 else "",
    }
    manifest = _finalize_manifest([entry])
    return _save_manifest_atomic(out_p, manifest)


def merge_domain_manifests(
    manifest_paths: Sequence[Path | str],
    out_manifest_path: Path | str,
) -> Path:
    """
    Combines multiple domain `manifest.json` files into one unified manifest with resolved paths.
    """
    out_p = Path(out_manifest_path).resolve()
    merged_shards: list[dict[str, Any]] = []
    next_id = 0
    for mp in manifest_paths:
        m_path = Path(mp).resolve()
        data = json.loads(m_path.read_text(encoding="utf-8"))
        for s in data["shards"]:
            sp = Path(s["path"])
            if not sp.is_absolute():
                sp = (m_path.parent / sp).resolve()
            try:
                stored_path = str(sp.relative_to(out_p.parent).as_posix())
            except ValueError:
                stored_path = str(sp.as_posix())
            merged_shards.append(
                {
                    "shard_id": next_id,
                    "path": stored_path,
                    "domain": str(s.get("domain", "default")),
                    "n_tokens": int(s["n_tokens"]),
                    "sha256": str(s.get("sha256", "")),
                }
            )
            next_id += 1
    if not merged_shards:
        raise ValueError("merge_domain_manifests received 0 shards.")
    manifest = _finalize_manifest(merged_shards)
    return _save_manifest_atomic(out_p, manifest)


def _iter_input_texts(path: Path, text_field: str) -> Iterable[str]:
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line_s = line.strip()
                if not line_s:
                    continue
                obj = json.loads(line_s)
                val = obj.get(text_field, "")
                if isinstance(val, str) and val:
                    yield val
    else:
        yield path.read_text(encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare UTF-8 uint16 shards & manifest for Calcite v7.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_wrap = sub.add_parser("wrap-u16", help="Zero-copy manifest around an existing .u16.bin file.")
    p_wrap.add_argument("--input", required=True, help="Path to existing .u16.bin file.")
    p_wrap.add_argument("--out", required=True, help="Output manifest.json path.")
    p_wrap.add_argument("--domain", default="default")
    p_wrap.add_argument("--no-sha256", action="store_true")

    p_txt = sub.add_parser("from-text", help="Convert .txt or .jsonl files into .u16.bin shards.")
    p_txt.add_argument("--inputs", nargs="+", required=True, help="Input .txt/.jsonl file paths.")
    p_txt.add_argument("--out-dir", required=True, help="Destination shard directory.")
    p_txt.add_argument("--domain", default="default")
    p_txt.add_argument("--shard-tokens", type=int, default=32_000_000)
    p_txt.add_argument("--text-field", default="text")

    p_mrg = sub.add_parser("merge", help="Merge multiple domain manifest.json files.")
    p_mrg.add_argument("--manifests", nargs="+", required=True)
    p_mrg.add_argument("--out", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "wrap-u16":
        out = build_manifest_from_u16(
            args.input, args.out, domain=args.domain, compute_sha256=not args.no_sha256
        )
    elif args.cmd == "from-text":
        def _gen() -> Iterable[str]:
            for ip in args.inputs:
                yield from _iter_input_texts(Path(ip), args.text_field)

        out = write_text_shards(
            _gen(),
            args.out_dir,
            shard_tokens=args.shard_tokens,
            domain=args.domain,
        )
    else:
        out = merge_domain_manifests(args.manifests, args.out)
    print(f"Wrote manifest: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
