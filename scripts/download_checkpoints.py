"""
Download & SHA-256 Verifier for Calcite Pretrained Weights (`scripts/download_checkpoints.py`).

Downloads flagship 2-bit LUT / Calcite-X INT8 checkpoints and the optional Good-View
semantic head from GitHub Releases (keeping the Git repository lightweight and free of
Git LFS bandwidth caps).

Usage:
  python -X utf8 -u scripts/download_checkpoints.py --list
  python -X utf8 -u scripts/download_checkpoints.py --verify-only
  python -X utf8 -u scripts/download_checkpoints.py                 # 3 flagship checkpoints
  python -X utf8 -u scripts/download_checkpoints.py --all           # + semantic head
  python -X utf8 -u scripts/download_checkpoints.py --only v7-85m
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "sunil123456897/simvq-split"
DEFAULT_TAG = "v7.0-weights"

RELEASE_ASSETS: dict[str, dict[str, Any]] = {
    "v7-85m": {
        "filename": "calcite_v7_s3_85m_md_2bit_lut.pt",
        "dest": "checkpoints/calcite_v7_s3_85m_md_2bit_lut.pt",
        "bytes": 33_729_440,
        "sha256": "3fe06bef2ae7cd254c927b808f931e0d3c0340781088a58c5e1b17b4f3d3977e",
        "flagship": True,
        "description": "Calcite v7-Minimal S3_85M (85.47M, 32.17 MiB 2-bit LUT, ValMD384 1.4201)",
    },
    "v7-25m": {
        "filename": "calcite_v7_s2_25m_ep2_2bit_lut.pt",
        "dest": "checkpoints/calcite_v7_s2_25m_ep2_2bit_lut.pt",
        "bytes": 12_081_745,
        "sha256": "ac92d39a6815e44c5de4c10a5ca9157daab5a6836d8c8d6071c8ac94070fee5a",
        "flagship": True,
        "description": "Calcite v7-Minimal S2_25M (24.08M, 11.52 MiB 2-bit LUT, Val384 1.5358)",
    },
    "calcite-x-25m": {
        "filename": "calcite_x_s2_25m_2gb_2bit_int8.pt",
        "dest": "checkpoints/calcite_x_s2_25m_2gb_2bit_int8.pt",
        "bytes": 50_844_163,
        "sha256": "f7509f1d485fceee1ac5e89afd899432cd29aba32217ec269abb27293b0ac4d9",
        "flagship": True,
        "description": "Calcite-X S2_25M (24.4M 2-bit GPU + 34.6M INT8 Host-RAM Engram, 48.49 MiB)",
    },
    "semantic-head": {
        "filename": "calcite85m_semantic_head.pt",
        "dest": "research/jepa_cartridge_lab/results/calcite85m_semantic_head.pt",
        "bytes": 11_053_016,
        "sha256": "e3c7f24e8c5ab774b7ffe5e94db477bf6a00130017015ba374ef51f97f46c82b",
        "flagship": False,
        "description": "Calcite 85M Good-View Semantic Head (2.76M, 10.54 MiB, RU->EN R@5 74.5%)",
    },
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def asset_url(repo: str, tag: str, filename: str) -> str:
    return f"https://github.com/{repo}/releases/download/{tag}/{filename}"


def verify_asset(root: Path, key: str) -> tuple[bool, str]:
    spec = RELEASE_ASSETS[key]
    p = root / spec["dest"]
    if not p.is_file():
        return False, "MISSING"
    sz = p.stat().st_size
    if sz != int(spec["bytes"]):
        return False, f"SIZE_MISMATCH ({sz} != {spec['bytes']})"
    digest = sha256_file(p)
    if digest != spec["sha256"]:
        return False, f"SHA256_MISMATCH ({digest[:12]} != {spec['sha256'][:12]})"
    return True, "OK"


def download_asset(root: Path, key: str, *, repo: str, tag: str, force: bool = False) -> Path:
    spec = RELEASE_ASSETS[key]
    dest = root / spec["dest"]
    if not force:
        ok, status = verify_asset(root, key)
        if ok:
            print(f"  [SKIP] {key:14s} already verified ({dest.relative_to(root).as_posix()})")
            return dest

    url = asset_url(repo, tag, spec["filename"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [GET ] {key:14s} <- {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "calcite-downloader/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            read_b = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                read_b += len(chunk)
        got_sha = sha256_file(tmp)
        if got_sha != spec["sha256"]:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {key}: expected {spec['sha256']}, got {got_sha}."
            )
        tmp.replace(dest)
        print(
            f"  [OK  ] {key:14s} ({read_b / (1024 * 1024):.2f} MiB, sha256={got_sha[:12]}...)"
        )
        return dest
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"HTTP {e.code} downloading {url}. Ensure GitHub Release `{tag}` exists and contains `{spec['filename']}`."
        ) from e


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Download and verify Calcite weights from GitHub Releases.")
    p.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repo `owner/name`.")
    p.add_argument("--tag", default=DEFAULT_TAG, help="GitHub Release tag.")
    p.add_argument("--only", nargs="+", choices=sorted(RELEASE_ASSETS.keys()), default=None)
    p.add_argument("--all", action="store_true", help="Include optional semantic head.")
    p.add_argument("--force", action="store_true", help="Re-download even if locally verified.")
    p.add_argument("--list", action="store_true", help="List available release assets and local status.")
    p.add_argument("--verify-only", action="store_true", help="Verify SHA-256 of present local files.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.only:
        targets = list(args.only)
    elif args.all or args.list or args.verify_only:
        targets = list(RELEASE_ASSETS.keys())
    else:
        targets = [k for k, v in RELEASE_ASSETS.items() if v["flagship"]]

    if args.list:
        for k in targets:
            spec = RELEASE_ASSETS[k]
            ok, st = verify_asset(ROOT_DIR, k)
            tag_s = "OK" if ok else st
            print(
                f"{k:14s} | {spec['bytes'] / (1024 * 1024):6.2f} MiB | [{tag_s:7s}] | "
                f"{spec['dest']} | {spec['description']}"
            )
        return 0

    if args.verify_only:
        failed = 0
        present = 0
        for k in targets:
            spec = RELEASE_ASSETS[k]
            p = ROOT_DIR / spec["dest"]
            if not p.is_file():
                print(f"  [MISS] {k:14s} ({spec['dest']})")
                continue
            present += 1
            ok, st = verify_asset(ROOT_DIR, k)
            if ok:
                print(f"  [PASS] {k:14s} sha256={spec['sha256'][:12]}...")
            else:
                print(f"  [FAIL] {k:14s} {st}")
                failed += 1
        print(f"[verify] checked={present} failed={failed}")
        return 1 if failed else 0

    for k in targets:
        download_asset(ROOT_DIR, k, repo=args.repo, tag=args.tag, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
