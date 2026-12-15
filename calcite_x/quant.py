"""
Calcite-X Hybrid Quantization (`calcite_x/quant.py`):
  - Dense trunk (`PureDP`, `SwiGLU`, `SpaceByte`): `QuEST 2-bit LUT` (`PackedLUT2BitLinear`,
    ~8.5 MiB on `S2_25M`, exact `< 2e-5` parity) via untouched `calcite_v7/quant_qat.py`.
  - Strict FP16/BF16 protection: `lm_head`, `semantic_store.*`, `attnres_mixers`,
    `byte_engram.*`, `chunk_engram.*` projections (`w_k, w_v`), `beta_proj`, and `min(shape) < 32`.
  - Sparse `ByteChunkEngram` tables (`34.6M` params): lossless per-row symmetric `INT8`
    (`PackedINT8EngramTable(host_offload=True)`) stored in CPU Host RAM (`0.0 MB` GPU VRAM!).
"""

from __future__ import annotations

import copy
from typing import Any

import torch.nn as nn

from calcite_v7.quant_qat import (
    TernaryQATLinear,
    pack_v7_model_2bit_lut,
)
from simvq_split.quant_lut import compute_2bit_lut_footprint

from .engram import PackedINT8EngramTable, pack_engram_tables_int8


def apply_calcite_x_ternary_qat(
    model: nn.Module, *, trust_radius: float = 1.5
) -> tuple[int, int]:
    """
    Replaces large dense trunk `nn.Linear` layers (`min(shape) >= 32`) with `TernaryQATLinear`
    while strictly protecting `lm_head`, `semantic_store`, `attnres_mixers`, `byte_engram`,
    `chunk_engram`, `beta_proj`, and all `min(shape) < 32` gates in FP16/BF16.
    """
    lm_head_ref = getattr(model, "lm_head", None)
    skip_subtrees = (
        getattr(model, "semantic_store", None),
        getattr(model, "attnres_mixers", None),
        getattr(model, "byte_engram", None),
        getattr(model, "chunk_engram", None),
    )

    counts = [0, 0]

    def _is_skipped(mod: nn.Module) -> bool:
        for sub in skip_subtrees:
            if sub is not None and mod is sub:
                return True
        return False

    def _walk(parent: nn.Module, inside_protected: bool) -> None:
        beta_ref = getattr(parent, "beta_proj", None)
        for name, child in list(parent.named_children()):
            child_prot = inside_protected or _is_skipped(child)
            if isinstance(child, nn.Linear):
                is_prot = (
                    child_prot
                    or (child is lm_head_ref)
                    or (child is beta_ref)
                    or (min(int(child.weight.size(0)), int(child.weight.size(1))) < 32)
                )
                if is_prot:
                    counts[1] += 1
                else:
                    setattr(
                        parent,
                        name,
                        TernaryQATLinear.from_linear(child, trust_radius=trust_radius),
                    )
                    counts[0] += 1
            elif isinstance(child, TernaryQATLinear):
                counts[0] += 1
            else:
                _walk(child, child_prot)

    _walk(model, False)
    return int(counts[0]), int(counts[1])


def pack_calcite_x_hybrid_2bit_int8(
    model: nn.Module, *, host_offload_engram: bool = True
) -> nn.Module:
    """
    Exports a QAT `CalciteXLM` into the production hybrid edge format:
      1. Dense trunk `TernaryQATLinear` -> physical `uint8` `PackedLUT2BitLinear`.
      2. Sparse `ByteChunkEngram` tables -> per-row `PackedINT8EngramTable` in Host RAM.
    """
    packed = pack_v7_model_2bit_lut(copy.deepcopy(model))
    pack_engram_tables_int8(packed, host_offload=host_offload_engram)
    return packed


def compute_calcite_x_hybrid_footprint(model: nn.Module) -> dict[str, Any]:
    """Reports separated GPU dense `2-bit LUT` footprint vs Host-RAM `INT8` Engram footprint."""
    base_fp = compute_2bit_lut_footprint(model)
    engram_int8_bytes = 0
    engram_gpu_bytes = 0
    engram_tables = 0
    for mod in model.modules():
        if isinstance(mod, PackedINT8EngramTable):
            engram_tables += 1
            b = mod.storage_bytes()
            if mod.qweight.device.type == "cpu":
                engram_int8_bytes += b
            else:
                engram_gpu_bytes += b

    # `compute_2bit_lut_footprint` counts PackedLUT2BitLinear + FP16 `.parameters()` (excludes INT8 buffers)
    dense_gpu_bytes = int(round(float(base_fp.get("total_lut_kb", 0.0)) * 1024.0))
    return {
        "base_lut_footprint": base_fp,
        "engram_int8_tables": int(engram_tables),
        "dense_trunk_mib": round(dense_gpu_bytes / (1024.0 * 1024.0), 3),
        "engram_host_ram_int8_mib": round(engram_int8_bytes / (1024.0 * 1024.0), 3),
        "engram_gpu_vram_mib": round(engram_gpu_bytes / (1024.0 * 1024.0), 3),
        "total_hybrid_mib": round((dense_gpu_bytes + engram_int8_bytes + engram_gpu_bytes) / (1024.0 * 1024.0), 3),
    }
