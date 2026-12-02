"""
Calcite v5 Unified Post-Transformer Byte Language Model (`calcite_v5`).

Pure-tensor neural architecture unifying sequence memory into one primitive
(`UnifiedHouseholderWoodburyLayer` with Householder reflections `b in (0, 2)`,
channel-wise DeltaNet-2 erase/write/decay gates, Joseph-form stop-grad SPD
precision `P_t`, and analytical query/write surprise), paired with a
crystal-free / hash-cache-free UTF-8 chunker and uniform
`LocalSWABlock + DeepCrossAttentionMix` trunk trained in 1 end-to-end phase.
"""

from .chunker import CalciteV5Chunker, ChunkContext, ChunkerV5StreamState, resolve_dw_dim
from .model import (
    CalciteV5Config,
    CalciteV5LM,
    DeepCrossAttentionMix,
    LocalSWABlock,
    StoreForwardDiagnostics,
    build_calcite_v5_tier_config,
    compute_v5_state_cache_kb,
)
from .norm import V5RMSNorm, build_swa_block_masks, sliding_window_sdpa
from .semantic_store import (
    SemanticStoreBatchCtx,
    SemanticStoreStreamState,
    SurpriseGatedSemanticStore,
)
from .stream_engine import CalciteV5StreamEngine, CalciteV5StreamState
from .unified_memory import UHWStreamState, UnifiedHouseholderWoodburyLayer

__all__ = [
    "CalciteV5Chunker",
    "CalciteV5Config",
    "CalciteV5LM",
    "CalciteV5StreamEngine",
    "CalciteV5StreamState",
    "ChunkContext",
    "ChunkerV5StreamState",
    "DeepCrossAttentionMix",
    "LocalSWABlock",
    "SemanticStoreBatchCtx",
    "SemanticStoreStreamState",
    "StoreForwardDiagnostics",
    "SurpriseGatedSemanticStore",
    "UHWStreamState",
    "UnifiedHouseholderWoodburyLayer",
    "V5RMSNorm",
    "build_calcite_v5_tier_config",
    "build_swa_block_masks",
    "compute_v5_state_cache_kb",
    "resolve_dw_dim",
    "sliding_window_sdpa",
]
