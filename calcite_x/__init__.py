"""
Calcite-X Core Package (`calcite_x/`):
CrispSpaceByte + PureDP(n_h=4) + BlockAttnRes + ByteChunkEngram + DensePtrV6Store.
"""

from .engram import (
    ByteEngramModule,
    ByteEngramStreamState,
    ChunkEngramModule,
    ChunkEngramStreamState,
    ConditionalEngramBlock,
    EngramBlockStreamState,
    PackedINT8EngramTable,
    pack_engram_tables_int8,
)
from .model import (
    CalciteXConfig,
    CalciteXLM,
    build_calcite_x_tier_config,
    compute_calcite_x_state_cache_kb,
    grow_calcite_x_gstack_half_to_full,
)
from .quant import (
    apply_calcite_x_ternary_qat,
    compute_calcite_x_hybrid_footprint,
    pack_calcite_x_hybrid_2bit_int8,
)
from .streaming import CalciteXStreamEngine, CalciteXStreamState

__all__ = [
    "ByteEngramModule",
    "ByteEngramStreamState",
    "CalciteXConfig",
    "CalciteXLM",
    "CalciteXStreamEngine",
    "CalciteXStreamState",
    "ChunkEngramModule",
    "ChunkEngramStreamState",
    "ConditionalEngramBlock",
    "EngramBlockStreamState",
    "PackedINT8EngramTable",
    "apply_calcite_x_ternary_qat",
    "build_calcite_x_tier_config",
    "compute_calcite_x_hybrid_footprint",
    "compute_calcite_x_state_cache_kb",
    "grow_calcite_x_gstack_half_to_full",
    "pack_calcite_x_hybrid_2bit_int8",
    "pack_engram_tables_int8",
]
