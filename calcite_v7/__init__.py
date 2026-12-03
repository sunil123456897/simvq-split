"""
Calcite v7 Post-Transformer Byte Language Model (`calcite_v7`, Phase R — Probes 1, 2 & 3).

- Axis 1 (Probe 1): `GatedDeltaProductLayer` (`n_h in {2, 4}` Householder reflections +
  KDA channel-wise decay + free residual surprise) at -50% linear matrix state RAM.
- Axis 2 (Probe 2): `3:1` hybrid trunk (`3` Gated DeltaProduct : `1` In-Trunk
  `BoundedEpisodicAttention` over `[Null Sink U Local W U Evicted KV Ring]`).
- Axis 4 & 5 (Probe 3): `Middle-Cycle MoR` (`T in {1..3}`, `Pass-1 Commit / Read-Only
  Passes 2..T`, `+0 B` RAM) + Kimi `BlockAttnRes` + `LoopCD-Hidden`.
"""

from calcite_v5.model import StoreForwardDiagnostics

from .delta_product import DeltaProductStreamState, GatedDeltaProductLayer
from .dense_ptr import DensePtrV4Store, DensePtrV5Store, DensePtrV6Store
from .dp_triton import (
    dp_matrix_scan_triton,
    dp_prefill_scan_triton,
    dp_step_triton,
    is_dp_triton_available,
)
from .fast_cpu_ops import get_fast_cpu_ops_info, is_fast_cpu_ops_available
from .fast_triton_ops import (
    denseptr_fuse_logits_triton,
    denseptr_ptr_scatter_triton,
    denseptr_push_byte_triton,
    denseptr_score_topk_triton,
    ema_scan_triton,
    is_fast_triton_ops_available,
    spacebyte_enforce_max_span_triton,
)
from .episodic_attn import (
    BoundedEpisodicAttention,
    BoundedEpisodicAttentionBlock,
    EpisodicKVStreamState,
)
from .hnet_chunker import (
    CausalByteSSMBlock,
    HNetByteChunker,
    HNetStreamState,
    associative_ema_scan,
)
from .model import (
    CalciteV7Config,
    CalciteV7LM,
    build_calcite_v7_probe2_config,
    build_calcite_v7_probe2a_config,
    build_calcite_v7_probe3_config,
    build_calcite_v7_probe4_config,
    build_calcite_v7_probe4b_config,
    build_calcite_v7_probe4c_config,
    build_calcite_v7_probe4d_config,
    build_calcite_v7_r3_config,
    build_calcite_v7_r4_config,
    build_calcite_v7_tier_config,
    compute_v7_linear_matrix_kb,
    compute_v7_state_cache_kb,
)
from .quant_qat import (
    TernaryQATLinear,
    accelerate_v7_lut_model,
    apply_v7_ternary_qat,
    pack_v7_model_2bit_lut,
    quest_ternary_ste,
)
from .recurrent import BlockAttnRes, MoRDepthRouter, SharedKVLocalSWABlock, rms_match
from .spacebyte_chunker import SpaceByteSSMChunker, SpaceByteStreamState
from .stream_engine import CalciteV7StreamEngine, CalciteV7StreamState

__all__ = [
    "BlockAttnRes",
    "BoundedEpisodicAttention",
    "BoundedEpisodicAttentionBlock",
    "CalciteV7Config",
    "CalciteV7LM",
    "CalciteV7StreamEngine",
    "CalciteV7StreamState",
    "CausalByteSSMBlock",
    "DeltaProductStreamState",
    "DensePtrV4Store",
    "DensePtrV5Store",
    "DensePtrV6Store",
    "EpisodicKVStreamState",
    "GatedDeltaProductLayer",
    "HNetByteChunker",
    "HNetStreamState",
    "MoRDepthRouter",
    "SharedKVLocalSWABlock",
    "SpaceByteSSMChunker",
    "SpaceByteStreamState",
    "StoreForwardDiagnostics",
    "TernaryQATLinear",
    "accelerate_v7_lut_model",
    "apply_v7_ternary_qat",
    "associative_ema_scan",
    "build_calcite_v7_probe2_config",
    "build_calcite_v7_probe2a_config",
    "build_calcite_v7_probe3_config",
    "build_calcite_v7_probe4_config",
    "build_calcite_v7_probe4b_config",
    "build_calcite_v7_probe4c_config",
    "build_calcite_v7_probe4d_config",
    "build_calcite_v7_r3_config",
    "build_calcite_v7_r4_config",
    "build_calcite_v7_tier_config",
    "compute_v7_linear_matrix_kb",
    "compute_v7_state_cache_kb",
    "denseptr_fuse_logits_triton",
    "denseptr_ptr_scatter_triton",
    "denseptr_push_byte_triton",
    "denseptr_score_topk_triton",
    "dp_matrix_scan_triton",
    "dp_prefill_scan_triton",
    "dp_step_triton",
    "ema_scan_triton",
    "get_fast_cpu_ops_info",
    "is_dp_triton_available",
    "is_fast_cpu_ops_available",
    "is_fast_triton_ops_available",
    "pack_v7_model_2bit_lut",
    "quest_ternary_ste",
    "rms_match",
    "spacebyte_enforce_max_span_triton",
]
