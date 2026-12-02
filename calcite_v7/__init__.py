"""
Calcite v7 Post-Transformer Byte Language Model (`calcite_v7`, Phase R — Probe 1).

Axis-1 core replacing `UHW` (precision matrix, Joseph form, Kalman) with
`GatedDeltaProductLayer` (`n_h in {2, 4}` Householder reflections + KDA channel-wise
decay + free residual surprise) at -50% linear matrix state RAM.
"""

from calcite_v5.model import StoreForwardDiagnostics

from .delta_product import DeltaProductStreamState, GatedDeltaProductLayer
from .dp_triton import dp_matrix_scan_triton, is_dp_triton_available
from .model import (
    CalciteV7Config,
    CalciteV7LM,
    build_calcite_v7_tier_config,
    compute_v7_linear_matrix_kb,
    compute_v7_state_cache_kb,
)
from .stream_engine import CalciteV7StreamEngine, CalciteV7StreamState

__all__ = [
    "CalciteV7Config",
    "CalciteV7LM",
    "CalciteV7StreamEngine",
    "CalciteV7StreamState",
    "DeltaProductStreamState",
    "GatedDeltaProductLayer",
    "StoreForwardDiagnostics",
    "build_calcite_v7_tier_config",
    "compute_v7_linear_matrix_kb",
    "compute_v7_state_cache_kb",
    "dp_matrix_scan_triton",
    "is_dp_triton_available",
]
