"""
Scale-Ready Training Pack for `Calcite v7-Minimal` (`scripts/scale_v7/`, Phase V).

Lives strictly outside `calcite_v7/`, `scripts/muon_opt.py`, and all frozen directories
(`0`-byte diff invariant).
"""

from .checkpointing import (
    VALID_CKPT_MODES,
    compile_v7_for_scale,
    disable_v7_activation_checkpointing,
    enable_v7_activation_checkpointing,
)
from .distributed import (
    DistContext,
    DistributedMuonWrapper,
    cleanup_distributed,
    init_distributed,
    select_dist_backend,
    sync_any_nonfinite,
    unwrap_model,
    wrap_ddp,
)
from .prepare_shards import (
    BYTE_OFFSET,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
    build_manifest_from_u16,
    encode_utf8_text_to_u16,
    merge_domain_manifests,
    write_text_shards,
)
from .scale_configs import (
    SCALE_TIER_SPECS,
    VALID_SCALE_TIERS,
    build_scale_v7_config,
    grow_v7_gstack_half_to_full,
    run_coord_check,
)
from .sharded_stream import (
    AsyncShardedPrefetcher,
    ShardedByteStream,
    feistel_permute_batch,
)

__all__ = [
    "AsyncShardedPrefetcher",
    "BOS_ID",
    "BYTE_OFFSET",
    "DistContext",
    "DistributedMuonWrapper",
    "EOS_ID",
    "PAD_ID",
    "SCALE_TIER_SPECS",
    "ShardedByteStream",
    "VALID_CKPT_MODES",
    "VALID_SCALE_TIERS",
    "VOCAB_SIZE",
    "build_manifest_from_u16",
    "build_scale_v7_config",
    "cleanup_distributed",
    "compile_v7_for_scale",
    "disable_v7_activation_checkpointing",
    "enable_v7_activation_checkpointing",
    "encode_utf8_text_to_u16",
    "feistel_permute_batch",
    "grow_v7_gstack_half_to_full",
    "init_distributed",
    "merge_domain_manifests",
    "run_coord_check",
    "select_dist_backend",
    "sync_any_nonfinite",
    "unwrap_model",
    "wrap_ddp",
    "write_text_shards",
]
