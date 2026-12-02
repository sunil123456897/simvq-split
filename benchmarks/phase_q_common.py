"""
Stable Phase Q (`Calcite v5`) Evaluation, Corpus & Checkpoint Facade (`benchmarks/phase_q_common.py`).

Centralizes shared corpus loaders, cognitive/LM evaluators, atomic JSON writes, and validated
`CalciteV5LM` checkpoint serialization so Phase Q runners and diagnostic tools share one
contract instead of importing helpers across historical `colab_phase_*_runner.py` scripts.
"""

from __future__ import annotations

from dataclasses import asdict, fields
import json
from pathlib import Path
import sys
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_icl_probe import eval_zero_shot_icl  # noqa: E402
from benchmarks.phase_q_paraphrase_probe import (  # noqa: E402
    EVAL_ENTITIES,
    QUERY_TEMPLATES,
    STMT_TEMPLATES,
    eval_paraphrase_suite,
    verify_zero_prefix_overlap,
)
from calcite_v5 import (  # noqa: E402
    CalciteV5Config,
    CalciteV5LM,
    CalciteV5StreamEngine,
    StoreForwardDiagnostics,
    build_calcite_v5_tier_config,
    compute_v5_state_cache_kb,
)
from experiments.scaling_phase_k.eval_suite import (  # noqa: E402
    BatchPrefetcher,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_val_memmap_bpb,
    has_usable_cuda,
    load_utf8_corpus_array,
    sample_memmap_batch,
    sync_if_cuda,
)
from run_phase_e_fast_utf8_benchmark import build_disjoint_openweb_corpora  # noqa: E402
from scripts.colab_phase_k_scaling_runner import StratifiedSystem1Batcher  # noqa: E402
from scripts.colab_phase_l_v2_runner import (  # noqa: E402
    build_eval_bundles,
    ensure_phase_k_corpus,
    eval_cognitive_v2,
    load_frozen_router_into,
    set_all_seeds,
)
from simvq_split.tasks import load_gsm8k_corpora  # noqa: E402
from simvq_split.tokenizer import ByteBPETokenizer  # noqa: E402


PHASE_Q_OUT_DIR: Path = ROOT_DIR / "benchmarks" / "phase_q_v5"
DATA_CACHE_DIR: Path = ROOT_DIR / "data_cache"
FROZEN_ROUTER_PATH: Path = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"

__all__ = [
    "BatchPrefetcher",
    "ByteBPETokenizer",
    "CalciteV5Config",
    "CalciteV5LM",
    "CalciteV5StreamEngine",
    "DATA_CACHE_DIR",
    "EVAL_ENTITIES",
    "FROZEN_ROUTER_PATH",
    "PHASE_Q_OUT_DIR",
    "QUERY_TEMPLATES",
    "ROOT_DIR",
    "STMT_TEMPLATES",
    "StoreForwardDiagnostics",
    "StratifiedSystem1Batcher",
    "build_calcite_v5_tier_config",
    "build_disjoint_openweb_corpora",
    "build_eval_bundles",
    "compute_v5_state_cache_kb",
    "ensure_phase_k_corpus",
    "eval_cognitive_v2",
    "eval_length_extrapolation_bpb",
    "eval_openweb_6domains_any_byte_lm",
    "eval_paraphrase_suite",
    "eval_val_memmap_bpb",
    "eval_zero_shot_icl",
    "has_usable_cuda",
    "load_frozen_router_into",
    "load_gsm8k_corpora",
    "load_utf8_corpus_array",
    "load_v5_checkpoint",
    "sample_memmap_batch",
    "save_json_atomic",
    "save_v5_checkpoint",
    "set_all_seeds",
    "sync_if_cuda",
    "verify_zero_prefix_overlap",
]


def save_json_atomic(path: Path | str, payload: dict[str, Any]) -> None:
    """Writes formatted JSON via temp file + atomic `replace`."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(dst)


def save_v5_checkpoint(
    path: Path | str,
    model: CalciteV5LM,
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Saves canonical `CalciteV5LM` checkpoint with schema `{'cfg', 'state_dict', 'meta'}`."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    blob: dict[str, Any] = {
        "cfg": asdict(model.cfg),
        "state_dict": cpu_sd,
        "meta": dict(meta) if meta is not None else {},
    }
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(blob, tmp)
    tmp.replace(dst)
    return dst


def load_v5_checkpoint(
    path: Path | str,
    *,
    device: str = "cpu",
    store_max_entries: int | None = None,
    strict: bool = True,
) -> tuple[CalciteV5LM, CalciteV5Config, dict[str, Any]]:
    """Loads a `CalciteV5LM` checkpoint (`{'cfg', 'state_dict', ...}`) with schema validation."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Calcite v5 checkpoint not found: {src}")

    blob = torch.load(src, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or "cfg" not in blob or "state_dict" not in blob:
        keys = sorted(blob.keys()) if isinstance(blob, dict) else [type(blob).__name__]
        raise KeyError(
            f"Incompatible Calcite v5 checkpoint schema in `{src.name}`: expected keys "
            f"('cfg', 'state_dict'), got {keys}"
        )

    raw_cfg = blob["cfg"]
    if isinstance(raw_cfg, CalciteV5Config):
        cfg_dict = asdict(raw_cfg)
    elif isinstance(raw_cfg, dict):
        valid_fields = {f.name for f in fields(CalciteV5Config)}
        cfg_dict = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    else:
        raise TypeError(f"Unsupported `cfg` type in `{src.name}`: {type(raw_cfg).__name__}")

    if "mem_after_swa" in cfg_dict and isinstance(cfg_dict["mem_after_swa"], list):
        cfg_dict["mem_after_swa"] = tuple(int(x) for x in cfg_dict["mem_after_swa"])
    if store_max_entries is not None:
        cfg_dict["store_max_entries"] = int(store_max_entries)
    if str(device).startswith("cpu"):
        cfg_dict["use_fast_kernels"] = False

    cfg = CalciteV5Config(**cfg_dict)
    model = CalciteV5LM(cfg).to(device)
    model.load_state_dict(blob["state_dict"], strict=strict)
    model.byte_chunker.lock_router(True)
    model.eval()
    meta = dict(blob.get("meta") or {})
    return model, cfg, meta
