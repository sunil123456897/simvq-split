"""
Calcite v7 Language Model (`calcite_v7/model.py`, Probes 1, 2 & 3).

- Probe 1 (`trunk_mode="p1_swa_dp"`): replaces `UnifiedHouseholderWoodburyLayer` with
  `GatedDeltaProductLayer` (`n_h in {2, 4}` Householder reflections + KDA channel-wise
  decay, -50% linear matrix state RAM).
- Probe 2 (`trunk_mode="p2_3to1_episodic"`): native `3:1` trunk (`3` Gated DeltaProduct
  layers : `1` In-Trunk `BoundedEpisodicAttention` over `[Null Sink U Local W U Evicted KV Ring]`)
  with detached `SemanticStore`, JL keys, `fuse_logits`, `compute_miss_logits`, and `LocalSWA(8)`
  completely disabled.
- Probe 3 (`trunk_mode="p3_mor_attnres"`): native recurrent depth (`Middle-Cycle MoR`
  `T in {1..3}` with `Pass-1 Commit / Read-Only Passes 2..T`, `+0 B` streaming RAM) +
  Kimi `BlockAttnRes` depth aggregation + test-time `LoopCD-Hidden`, alongside `isoParam`
  and `isoFLOP` `T=1` controls.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.chunker import CalciteV5Chunker, resolve_dw_dim
from calcite_v5.model import DeepCrossAttentionMix, LocalSWABlock, StoreForwardDiagnostics
from calcite_v5.norm import V5RMSNorm
from calcite_v5.semantic_store import SurpriseGatedSemanticStore
from simvq_split.baselines import SwiGLU

from .delta_product import GatedDeltaProductLayer
from .dense_ptr import DensePtrV4Store, DensePtrV5Store, DensePtrV6Store
from .episodic_attn import BoundedEpisodicAttentionBlock
from .hnet_chunker import HNetByteChunker
from .recurrent import BlockAttnRes, MoRDepthRouter, SharedKVLocalSWABlock, fast_rms_norm, rms_match
from .spacebyte_chunker import SpaceByteSSMChunker


@dataclass
class CalciteV7Config:
    vocab_size: int = 259
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 640
    mem_d_ff: int = 416
    trunk_mode: str = "p1_swa_dp"
    n_stages_3to1: int = 1
    bea_n_kv_heads: int = 4
    bea_local_window: int = 64
    bea_ring_cap: int | None = 384
    n_swa_blocks: int = 4
    mem_after_swa: tuple[int, ...] = (1, 2)
    window_size: int = 8
    mem_heads: int = 5
    mem_dim: int = 32
    n_h: int = 2
    alpha_rank: int = 24
    out_gate_rank: int = 24
    dp_block_size: int = 8
    byte_char_dim: int = 32
    byte_d_ff: int = 256
    byte_router_char_dim: int = 16
    byte_router_hidden: int = 96
    target_chunk_bytes: float = 4.6
    max_chunk_bytes: int = 10
    byte_chunk_mode: str = "utf8"
    max_utf8_bytes: int = 16
    use_static_m_cap: bool = True
    pad_token_id: int = 0
    byte_swa_window: int = 24
    byte_swa_dim: int = 64
    use_byte_engram: bool = True
    engram_slots: int = 4096
    engram_dim: int = 32
    dw_bottleneck_ratio: float = 0.5
    use_dca: bool = True
    use_semantic_store: bool = True
    store_version: str = "v3"
    store_lex_dim_per_head: int = 36
    store_sem_dim: int = 20
    store_ptr_dim: int = 24
    store_payload_len: int = 20
    store_write_win: int = 64
    store_query_win: int = 40
    store_top_k: int = 4
    store_min_byte_lag: int = 24
    store_max_entries: int | None = None
    store_latent_dim: int = 64
    store_n_heads: int | None = None
    store_head_dim: int = 32
    mor_max_passes: int = 1
    mor_target_passes: float = 2.0
    mor_tau: float = 0.35
    mor_budget_weight: float = 0.02
    loopcd_omega: float = 0.0
    chunker_mode: str = "v5"
    hnet_d_ssm: int = 224
    hnet_ratio_weight: float = 0.03
    hnet_v2: bool = False
    spacebyte_n_ssm_layers: int = 1
    spacebyte_d_char: int = 32
    spacebyte_crisp_win8: bool = False
    swa_n_kv_heads: int | None = None
    swa_after_dp: tuple[int, ...] = ()
    use_fast_kernels: bool = True


class CalciteV7LM(nn.Module):
    def __init__(self, cfg: CalciteV7Config):
        super().__init__()
        self.cfg = cfg
        self.use_fast_kernels = bool(cfg.use_fast_kernels)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        self.chunker_mode = str(cfg.chunker_mode)
        if self.chunker_mode == "hnet":
            self.byte_chunker: CalciteV5Chunker | HNetByteChunker | SpaceByteSSMChunker = (
                HNetByteChunker(
                    vocab_size=cfg.vocab_size,
                    d_model=cfg.d_model,
                    d_ssm=cfg.hnet_d_ssm,
                    byte_d_ff=cfg.byte_d_ff,
                    target_chunk_bytes=cfg.target_chunk_bytes,
                    max_utf8_bytes=cfg.max_utf8_bytes,
                    pad_token_id=cfg.pad_token_id,
                    use_byte_engram=cfg.use_byte_engram,
                    engram_slots=cfg.engram_slots,
                    engram_dim=cfg.engram_dim,
                    ratio_loss_weight=cfg.hnet_ratio_weight,
                    hnet_v2=cfg.hnet_v2,
                    use_fast_kernels=cfg.use_fast_kernels,
                )
            )
        elif self.chunker_mode == "spacebyte":
            self.byte_chunker = SpaceByteSSMChunker(
                vocab_size=cfg.vocab_size,
                d_model=cfg.d_model,
                d_ssm=cfg.hnet_d_ssm,
                byte_d_ff=cfg.byte_d_ff,
                n_ssm_layers=cfg.spacebyte_n_ssm_layers,
                d_char=cfg.spacebyte_d_char,
                max_utf8_bytes=cfg.max_utf8_bytes,
                pad_token_id=cfg.pad_token_id,
                crisp_win8=cfg.spacebyte_crisp_win8,
                use_fast_kernels=cfg.use_fast_kernels,
            )
        elif self.chunker_mode == "v5":
            self.byte_chunker = CalciteV5Chunker(
                vocab_size=cfg.vocab_size,
                d_model=cfg.d_model,
                d_byte=cfg.byte_char_dim,
                d_rchar=cfg.byte_router_char_dim,
                r_hidden=cfg.byte_router_hidden,
                byte_d_ff=cfg.byte_d_ff,
                target_chunk_bytes=cfg.target_chunk_bytes,
                max_chunk_bytes=cfg.max_chunk_bytes,
                pad_token_id=cfg.pad_token_id,
                byte_chunk_mode=cfg.byte_chunk_mode,
                max_utf8_bytes=cfg.max_utf8_bytes,
                use_static_m_cap=cfg.use_static_m_cap,
                byte_swa_window=cfg.byte_swa_window,
                byte_swa_dim=cfg.byte_swa_dim,
                use_byte_engram=cfg.use_byte_engram,
                engram_slots=cfg.engram_slots,
                engram_dim=cfg.engram_dim,
                dw_bottleneck_ratio=cfg.dw_bottleneck_ratio,
                use_fast_kernels=cfg.use_fast_kernels,
            )
        else:
            raise ValueError(
                f"Unknown chunker_mode `{self.chunker_mode}`: expected ('v5', 'hnet', 'spacebyte')"
            )

        self.trunk_mode = str(cfg.trunk_mode)
        if self.trunk_mode == "p2_3to1_episodic":
            if cfg.use_semantic_store:
                raise ValueError(
                    "trunk_mode='p2_3to1_episodic' requires use_semantic_store=False "
                    "(detached SemanticStore is completely disabled in Probe 2)"
                )
            n_stages = max(1, int(cfg.n_stages_3to1))
            n_mem = 3 * n_stages
            modes = [
                ("fast_mid" if (i % 3) == 0 else ("multiband" if (i % 3) == 1 else "mid_slow"))
                for i in range(n_mem)
            ]
            self.swa_blocks = nn.ModuleList([])
            self.dp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.dp_layers = nn.ModuleList(
                [
                    GatedDeltaProductLayer(
                        d_model=cfg.d_model,
                        mem_heads=cfg.mem_heads,
                        mem_dim=cfg.mem_dim,
                        n_h=cfg.n_h,
                        alpha_rank=cfg.alpha_rank,
                        out_gate_rank=cfg.out_gate_rank,
                        timescale_mode=modes[i],
                        block_size=cfg.dp_block_size,
                        use_fast_kernels=cfg.use_fast_kernels,
                    )
                    for i in range(n_mem)
                ]
            )
            self.mem_mlp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.mem_mlps = nn.ModuleList(
                [SwiGLU(cfg.d_model, int(cfg.d_ff)) for _ in range(n_mem)]
            )
            self.bea_blocks = nn.ModuleList(
                [
                    BoundedEpisodicAttentionBlock(
                        d_model=cfg.d_model,
                        n_heads=cfg.n_heads,
                        d_ff=int(cfg.d_ff),
                        n_kv_heads=int(cfg.bea_n_kv_heads),
                        local_window=int(cfg.bea_local_window),
                        ring_cap=cfg.bea_ring_cap,
                    )
                    for _ in range(n_stages)
                ]
            )
            self._mem_at_swa = ()
            n_dca_stages = n_mem + n_stages
        elif self.trunk_mode == "p2a_bea_dp_ptr":
            n_swa = 2
            n_bea = 2
            n_mem = 2
            modes = ["fast_mid", "mid_slow"]
            self.swa_blocks = nn.ModuleList(
                [
                    LocalSWABlock(
                        cfg.d_model,
                        cfg.n_heads,
                        int(cfg.d_ff),
                        window_size=cfg.window_size,
                        use_fast_kernels=cfg.use_fast_kernels,
                    )
                    for _ in range(n_swa)
                ]
            )
            self.bea_blocks = nn.ModuleList(
                [
                    BoundedEpisodicAttentionBlock(
                        d_model=cfg.d_model,
                        n_heads=cfg.n_heads,
                        d_ff=int(cfg.d_ff),
                        n_kv_heads=int(cfg.bea_n_kv_heads),
                        local_window=int(cfg.bea_local_window),
                        ring_cap=cfg.bea_ring_cap,
                    )
                    for _ in range(n_bea)
                ]
            )
            self.dp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.dp_layers = nn.ModuleList(
                [
                    GatedDeltaProductLayer(
                        d_model=cfg.d_model,
                        mem_heads=cfg.mem_heads,
                        mem_dim=cfg.mem_dim,
                        n_h=cfg.n_h,
                        alpha_rank=cfg.alpha_rank,
                        out_gate_rank=cfg.out_gate_rank,
                        timescale_mode=modes[i],
                        block_size=cfg.dp_block_size,
                        use_fast_kernels=cfg.use_fast_kernels,
                    )
                    for i in range(n_mem)
                ]
            )
            self.mem_mlp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.mem_mlps = nn.ModuleList(
                [SwiGLU(cfg.d_model, int(cfg.mem_d_ff)) for _ in range(n_mem)]
            )
            self._mem_at_swa = ()
            n_dca_stages = n_swa + n_bea + 2 * n_mem
        elif self.trunk_mode == "p1_swa_dp":
            self.swa_blocks = nn.ModuleList(
                [
                    LocalSWABlock(
                        cfg.d_model,
                        cfg.n_heads,
                        int(cfg.d_ff),
                        window_size=cfg.window_size,
                        use_fast_kernels=cfg.use_fast_kernels,
                    )
                    for _ in range(cfg.n_swa_blocks)
                ]
            )

            n_mem = len(cfg.mem_after_swa)
            modes = [
                "fast_mid" if i == 0 else ("mid_slow" if i == n_mem - 1 else "multiband")
                for i in range(n_mem)
            ]
            self.dp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.dp_layers = nn.ModuleList(
                [
                    GatedDeltaProductLayer(
                        d_model=cfg.d_model,
                        mem_heads=cfg.mem_heads,
                        mem_dim=cfg.mem_dim,
                        n_h=cfg.n_h,
                        alpha_rank=cfg.alpha_rank,
                        out_gate_rank=cfg.out_gate_rank,
                        timescale_mode=modes[i],
                        block_size=cfg.dp_block_size,
                        use_fast_kernels=cfg.use_fast_kernels,
                    )
                    for i in range(n_mem)
                ]
            )
            self.mem_mlp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.mem_mlps = nn.ModuleList(
                [SwiGLU(cfg.d_model, int(cfg.mem_d_ff)) for _ in range(n_mem)]
            )
            self.bea_blocks = nn.ModuleList([])

            placement: list[int] = [-1] * cfg.n_swa_blocks
            for mem_i, swa_i in enumerate(cfg.mem_after_swa):
                if swa_i < 0 or swa_i >= cfg.n_swa_blocks:
                    raise ValueError(
                        f"mem_after_swa index {swa_i} out of range [0, {cfg.n_swa_blocks})"
                    )
                if placement[swa_i] != -1:
                    raise ValueError(f"Duplicate mem_after_swa index {swa_i}")
                placement[swa_i] = mem_i
            self._mem_at_swa = tuple(placement)
            n_dca_stages = cfg.n_swa_blocks + 2 * n_mem
        elif self.trunk_mode == "p3_mor_attnres":
            if int(cfg.mor_max_passes) < 1:
                raise ValueError(f"mor_max_passes must be >= 1, got {cfg.mor_max_passes}")
            self.swa_blocks = nn.ModuleList(
                [
                    SharedKVLocalSWABlock(
                        cfg.d_model,
                        cfg.n_heads,
                        int(cfg.d_ff),
                        window_size=cfg.window_size,
                    )
                    for _ in range(cfg.n_swa_blocks)
                ]
            )
            n_mem = len(cfg.mem_after_swa)
            modes = [
                "fast_mid" if i == 0 else ("mid_slow" if i == n_mem - 1 else "multiband")
                for i in range(n_mem)
            ]
            self.dp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.dp_layers = nn.ModuleList(
                [
                    GatedDeltaProductLayer(
                        d_model=cfg.d_model,
                        mem_heads=cfg.mem_heads,
                        mem_dim=cfg.mem_dim,
                        n_h=cfg.n_h,
                        alpha_rank=cfg.alpha_rank,
                        out_gate_rank=cfg.out_gate_rank,
                        timescale_mode=modes[i],
                        block_size=cfg.dp_block_size,
                        use_fast_kernels=cfg.use_fast_kernels,
                    )
                    for i in range(n_mem)
                ]
            )
            self.mem_mlp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.mem_mlps = nn.ModuleList(
                [SwiGLU(cfg.d_model, int(cfg.mem_d_ff)) for _ in range(n_mem)]
            )
            self.bea_blocks = nn.ModuleList([])
            n_dca_stages = 0

            if int(cfg.mor_max_passes) == 1:
                placement_p3: list[int] = [-1] * cfg.n_swa_blocks
                for mem_i, swa_i in enumerate(cfg.mem_after_swa):
                    if swa_i < 0 or swa_i >= cfg.n_swa_blocks:
                        raise ValueError(
                            f"mem_after_swa index {swa_i} out of range [0, {cfg.n_swa_blocks})"
                        )
                    if placement_p3[swa_i] != -1:
                        raise ValueError(f"Duplicate mem_after_swa index {swa_i}")
                    placement_p3[swa_i] = mem_i
                self._mem_at_swa = tuple(placement_p3)
                n_ar_stages = cfg.n_swa_blocks + 2 * n_mem
                self.attnres_mixers = nn.ModuleList(
                    [BlockAttnRes(cfg.d_model) for _ in range(n_ar_stages)]
                )
                self.pass_emb: nn.Parameter | None = None
                self.mor_routers = nn.ModuleList([])
                self.attnres_pre_pass = nn.ModuleList([])
                self.attnres_pre_coda: BlockAttnRes | None = None
                self.attnres_final: BlockAttnRes | None = None
            else:
                if cfg.n_swa_blocks != 4 or tuple(cfg.mem_after_swa) != (1, 2):
                    raise ValueError(
                        "Middle-Cycle MoR (`mor_max_passes > 1`) requires "
                        "n_swa_blocks=4 and mem_after_swa=(1, 2)"
                    )
                t_max = int(cfg.mor_max_passes)
                self._mem_at_swa = ()
                self.attnres_mixers = nn.ModuleList([])
                self.pass_emb = nn.Parameter(
                    torch.randn(t_max, cfg.d_model, dtype=torch.float32) * 0.02
                )
                self.mor_routers = nn.ModuleList(
                    [MoRDepthRouter(cfg.d_model, tau=cfg.mor_tau) for _ in range(t_max - 1)]
                )
                self.attnres_pre_pass = nn.ModuleList(
                    [BlockAttnRes(cfg.d_model) for _ in range(t_max)]
                )
                self.attnres_pre_coda = BlockAttnRes(cfg.d_model)
                self.attnres_final = BlockAttnRes(cfg.d_model)
        elif self.trunk_mode == "p4b_pure_dp":
            n_mem = max(1, len(cfg.mem_after_swa))
            modes = [
                "fast_mid" if i == 0 else ("mid_slow" if i == n_mem - 1 else "multiband")
                for i in range(n_mem)
            ]
            self.swa_blocks = nn.ModuleList([])
            self.bea_blocks = nn.ModuleList([])
            self.dp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.dp_layers = nn.ModuleList(
                [
                    GatedDeltaProductLayer(
                        d_model=cfg.d_model,
                        mem_heads=cfg.mem_heads,
                        mem_dim=cfg.mem_dim,
                        n_h=cfg.n_h,
                        alpha_rank=cfg.alpha_rank,
                        out_gate_rank=cfg.out_gate_rank,
                        timescale_mode=modes[i],
                        block_size=cfg.dp_block_size,
                        use_fast_kernels=cfg.use_fast_kernels,
                    )
                    for i in range(n_mem)
                ]
            )
            self.mem_mlp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.mem_mlps = nn.ModuleList(
                [SwiGLU(cfg.d_model, int(cfg.d_ff)) for _ in range(n_mem)]
            )
            self._mem_at_swa = ()
            n_dca_stages = 0
            self.attnres_mixers = nn.ModuleList(
                [BlockAttnRes(cfg.d_model) for _ in range(2 * n_mem)]
            )
            self.pass_emb = None
            self.mor_routers = nn.ModuleList([])
            self.attnres_pre_pass = nn.ModuleList([])
            self.attnres_pre_coda = None
            self.attnres_final = None
        elif self.trunk_mode == "p4c_3dp_1swa":
            n_mem = max(2, len(cfg.mem_after_swa))
            modes = [
                "fast_mid" if i == 0 else ("mid_slow" if i == n_mem - 1 else "multiband")
                for i in range(n_mem)
            ]
            self.swa_blocks = nn.ModuleList(
                [
                    SharedKVLocalSWABlock(
                        cfg.d_model,
                        cfg.n_heads,
                        int(cfg.d_ff),
                        window_size=cfg.window_size,
                    )
                ]
            )
            self.bea_blocks = nn.ModuleList([])
            self.dp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.dp_layers = nn.ModuleList(
                [
                    GatedDeltaProductLayer(
                        d_model=cfg.d_model,
                        mem_heads=cfg.mem_heads,
                        mem_dim=cfg.mem_dim,
                        n_h=cfg.n_h,
                        alpha_rank=cfg.alpha_rank,
                        out_gate_rank=cfg.out_gate_rank,
                        timescale_mode=modes[i],
                        block_size=cfg.dp_block_size,
                        use_fast_kernels=cfg.use_fast_kernels,
                    )
                    for i in range(n_mem)
                ]
            )
            self.mem_mlp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.mem_mlps = nn.ModuleList(
                [SwiGLU(cfg.d_model, int(cfg.mem_d_ff)) for _ in range(n_mem)]
            )
            self._mem_at_swa = ()
            self._p4c_swa_after_dp = n_mem // 2
            self._swa_at_dp: tuple[int, ...] = ()
            n_dca_stages = 0
            self.attnres_mixers = nn.ModuleList(
                [BlockAttnRes(cfg.d_model) for _ in range(2 * n_mem + 1)]
            )
            self.pass_emb = None
            self.mor_routers = nn.ModuleList([])
            self.attnres_pre_pass = nn.ModuleList([])
            self.attnres_pre_coda = None
            self.attnres_final = None
        elif self.trunk_mode == "p4d_dp_swa_gqa":
            n_mem = max(2, len(cfg.mem_after_swa))
            swa_after = tuple(int(i) for i in cfg.swa_after_dp)
            if len(swa_after) < 1 or len(swa_after) != int(cfg.n_swa_blocks):
                raise ValueError(
                    f"p4d_dp_swa_gqa requires len(swa_after_dp) == n_swa_blocks >= 1, "
                    f"got swa_after_dp={swa_after}, n_swa_blocks={cfg.n_swa_blocks}"
                )
            swa_at_dp: list[int] = [-1] * n_mem
            prev_i = -1
            for swa_i, dp_i in enumerate(swa_after):
                if dp_i < 0 or dp_i >= n_mem or dp_i <= prev_i:
                    raise ValueError(
                        f"swa_after_dp={swa_after} must be strictly increasing within [0, {n_mem})"
                    )
                swa_at_dp[dp_i] = swa_i
                prev_i = dp_i
            modes = [
                "fast_mid" if i == 0 else ("mid_slow" if i == n_mem - 1 else "multiband")
                for i in range(n_mem)
            ]
            self.swa_blocks = nn.ModuleList(
                [
                    SharedKVLocalSWABlock(
                        cfg.d_model,
                        cfg.n_heads,
                        int(cfg.d_ff),
                        window_size=cfg.window_size,
                        n_kv_heads=cfg.swa_n_kv_heads,
                    )
                    for _ in range(len(swa_after))
                ]
            )
            self.bea_blocks = nn.ModuleList([])
            self.dp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.dp_layers = nn.ModuleList(
                [
                    GatedDeltaProductLayer(
                        d_model=cfg.d_model,
                        mem_heads=cfg.mem_heads,
                        mem_dim=cfg.mem_dim,
                        n_h=cfg.n_h,
                        alpha_rank=cfg.alpha_rank,
                        out_gate_rank=cfg.out_gate_rank,
                        timescale_mode=modes[i],
                        block_size=cfg.dp_block_size,
                        use_fast_kernels=cfg.use_fast_kernels,
                    )
                    for i in range(n_mem)
                ]
            )
            self.mem_mlp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
            self.mem_mlps = nn.ModuleList(
                [SwiGLU(cfg.d_model, int(cfg.mem_d_ff)) for _ in range(n_mem)]
            )
            self._mem_at_swa = ()
            self._swa_at_dp = tuple(swa_at_dp)
            n_dca_stages = 0
            self.attnres_mixers = nn.ModuleList(
                [BlockAttnRes(cfg.d_model) for _ in range(2 * n_mem + len(swa_after))]
            )
            self.pass_emb = None
            self.mor_routers = nn.ModuleList([])
            self.attnres_pre_pass = nn.ModuleList([])
            self.attnres_pre_coda = None
            self.attnres_final = None
        else:
            raise ValueError(
                f"Unknown trunk_mode `{self.trunk_mode}`: expected "
                "('p1_swa_dp', 'p2_3to1_episodic', 'p2a_bea_dp_ptr', "
                "'p3_mor_attnres', 'p4b_pure_dp', 'p4c_3dp_1swa', 'p4d_dp_swa_gqa')"
            )

        if self.trunk_mode not in ("p3_mor_attnres", "p4b_pure_dp", "p4c_3dp_1swa", "p4d_dp_swa_gqa"):
            self.attnres_mixers = nn.ModuleList([])
            self.pass_emb = None
            self.mor_routers = nn.ModuleList([])
            self.attnres_pre_pass = nn.ModuleList([])
            self.attnres_pre_coda = None
            self.attnres_final = None

        if cfg.use_dca and self.trunk_mode not in (
            "p3_mor_attnres",
            "p4b_pure_dp",
            "p4c_3dp_1swa",
            "p4d_dp_swa_gqa",
        ):
            self.dca_mixers = nn.ModuleList(
                [
                    DeepCrossAttentionMix(cfg.d_model, max_depth=depth)
                    for depth in range(2, n_dca_stages + 2)
                ]
            )
        else:
            self.dca_mixers = None

        if cfg.use_semantic_store:
            sv = str(cfg.store_version)
            if sv == "v6":
                store_cls: type[SurpriseGatedSemanticStore] = DensePtrV6Store
            elif sv == "v5":
                store_cls = DensePtrV5Store
            elif sv == "v4":
                store_cls = DensePtrV4Store
            else:
                store_cls = SurpriseGatedSemanticStore
            self.semantic_store: SurpriseGatedSemanticStore | None = store_cls(
                d_model=cfg.d_model,
                vocab_size=cfg.vocab_size,
                n_surp_layers=max(1, n_mem),
                lex_dim_per_head=cfg.store_lex_dim_per_head,
                sem_dim=cfg.store_sem_dim,
                ptr_dim=cfg.store_ptr_dim,
                payload_len=cfg.store_payload_len,
                write_win=cfg.store_write_win,
                query_win=cfg.store_query_win,
                top_k=cfg.store_top_k,
                min_byte_lag=cfg.store_min_byte_lag,
                max_entries=cfg.store_max_entries,
            )
        else:
            self.semantic_store = None

        self.norm_f = V5RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.last_chunk_query_surprise: torch.Tensor | None = None
        self.last_chunk_write_surprise: torch.Tensor | None = None
        self._last_mor_loss: torch.Tensor | None = None
        self._last_mor_avg_passes: float = 1.0
        self._last_mor_p2_active_frac: float = 0.0
        self._last_mor_p3_active_frac: float = 0.0

    def get_sparsity_loss(self) -> torch.Tensor:
        total = self.tok_emb.weight.new_zeros((), dtype=torch.float32)
        if self.semantic_store is not None and self.semantic_store.last_sparsity_loss is not None:
            total = total + self.semantic_store.last_sparsity_loss
        if self._last_mor_loss is not None:
            total = total + self._last_mor_loss
        if self.byte_chunker.last_ratio_loss is not None:
            total = total + self.byte_chunker.last_ratio_loss
        return total

    def set_loopcd_omega(self, omega: float) -> None:
        """Zero-retraining test-time toggle for `LoopCD-Hidden` hidden extrapolation."""
        self.cfg.loopcd_omega = float(omega)

    def set_fast_kernels(self, enabled: bool) -> None:
        flag = bool(enabled)
        self.use_fast_kernels = flag
        self.byte_chunker.use_fast_kernels = flag
        for attr in ("enc_blocks", "dec_blocks"):
            blks = getattr(self.byte_chunker, attr, None)
            if blks is not None:
                for blk in blks:
                    if hasattr(blk, "use_fast_kernels"):
                        blk.use_fast_kernels = flag
        for blk in self.swa_blocks:
            if hasattr(blk.attn, "use_fast_kernels"):
                blk.attn.use_fast_kernels = flag
        for dp in self.dp_layers:
            dp.use_fast_kernels = flag

    def set_bea_ring_cap(self, ring_cap: int | None) -> None:
        """Zero-retraining inference toggle: `cap = M` (strict O(1) RAM) or `None` (unbounded)."""
        cap = int(ring_cap) if ring_cap is not None else None
        self.cfg.bea_ring_cap = cap
        for blk in self.bea_blocks:
            blk.attn.ring_cap = cap

    def _lm_head_from_byte(self, h_byte: torch.Tensor) -> torch.Tensor:
        return self.lm_head(fast_rms_norm(h_byte, self.norm_f))

    def _forward_p4b_trunk(
        self,
        h: torch.Tensor,
        h_lex_chunk: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-tensor `p4b_pure_dp` trunk (`O(L)` `BlockAttnRes` + `DeltaProduct` + `SwiGLU`)."""
        hist_ar: list[torch.Tensor] = [h]
        ar_idx = 0
        n_ar = len(self.attnres_mixers)
        dt = h.dtype
        acc_dt = torch.float64 if dt == torch.float64 else torch.float32
        use_fast_ar = dt != torch.float64 and hasattr(F, "rms_norm") and n_ar > 0
        if use_fast_ar:
            ar_eps = float(self.attnres_mixers[0].key_norm.eps)
            ar_d = int(h.size(-1))
            q_eff_t = torch.stack(
                [
                    m.key_norm.weight.to(dt) * m.query.to(dt)
                    for m in self.attnres_mixers
                ],
                dim=1,
            )
            hist_lg: list[torch.Tensor] = [
                torch.matmul(F.rms_norm(h, (ar_d,), None, ar_eps), q_eff_t)
            ]
        else:
            ar_eps = 1e-6
            ar_d = int(h.size(-1))
            q_eff_t = None
            hist_lg = []

        def _push_ar(h_new: torch.Tensor) -> None:
            hist_ar.append(h_new)
            if use_fast_ar and q_eff_t is not None:
                hist_lg.append(
                    torch.matmul(F.rms_norm(h_new, (ar_d,), None, ar_eps), q_eff_t)
                )

        def _mix_ar(h_cur: torch.Tensor) -> torch.Tensor:
            nonlocal ar_idx
            k = len(hist_ar)
            if k >= 2:
                if use_fast_ar:
                    logits_m = torch.stack([lg[..., ar_idx] for lg in hist_lg], dim=-1)
                    weights = F.softmax(logits_m.to(acc_dt), dim=-1).to(dt)
                    acc_h = weights[..., 0:1] * hist_ar[0]
                    for j in range(1, k):
                        acc_h = acc_h + weights[..., j : j + 1] * hist_ar[j]
                    h_cur = acc_h
                else:
                    h_cur = self.attnres_mixers[ar_idx](hist_ar)
                ar_idx += 1
            return h_cur

        u_surps: list[torch.Tensor] = []
        b_means: list[torch.Tensor] = []
        b_gt1s: list[torch.Tensor] = []
        u_means: list[torch.Tensor] = []
        for mem_i in range(len(self.dp_layers)):
            h = _mix_ar(h)
            dp_out, u_surp, b_mean, b_gt1, u_mean = self.dp_layers[mem_i]._commit_core(
                fast_rms_norm(h, self.dp_norms[mem_i]), h_lex_chunk
            )
            h = h + dp_out
            u_surps.append(u_surp)
            b_means.append(b_mean)
            b_gt1s.append(b_gt1)
            u_means.append(u_mean)
            _push_ar(h)
            h = _mix_ar(h)
            h = h + self.mem_mlps[mem_i](fast_rms_norm(h, self.mem_mlp_norms[mem_i]))
            _push_ar(h)
        h = _mix_ar(h)

        return (
            h,
            torch.stack(u_surps, dim=0),
            torch.stack(b_means, dim=0),
            torch.stack(b_gt1s, dim=0),
            torch.stack(u_means, dim=0),
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        return_store_diag: bool = False,
        run_store: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, StoreForwardDiagnostics]:
        e_tok = self.tok_emb(token_ids)
        z_in, h_lex_chunk, ctx = self.byte_chunker.encode_to_chunks(e_tok, token_ids)

        self._last_mor_loss = None
        self._last_mor_avg_passes = 1.0
        self._last_mor_p2_active_frac = 0.0
        self._last_mor_p3_active_frac = 0.0

        h = z_in
        use_dca = self.dca_mixers is not None
        hist: list[torch.Tensor] = [h] if use_dca else []
        dca_idx = 0

        def _mix(h_cur: torch.Tensor) -> torch.Tensor:
            nonlocal dca_idx
            if use_dca and self.dca_mixers is not None and len(hist) >= 2:
                h_cur = self.dca_mixers[dca_idx](h_cur, hist)
                dca_idx += 1
            return h_cur

        if self.trunk_mode == "p2_3to1_episodic":
            n_stages = len(self.bea_blocks)
            for st in range(n_stages):
                stage_u: list[torch.Tensor] = []
                for j in range(3):
                    dp_i = st * 3 + j
                    h = _mix(h)
                    dp_layer = self.dp_layers[dp_i]
                    h = h + dp_layer(self.dp_norms[dp_i](h), h_lex=h_lex_chunk)
                    if dp_layer.last_write_surprise is not None:
                        stage_u.append(dp_layer.last_write_surprise.mean(dim=-1))
                    h = h + self.mem_mlps[dp_i](self.mem_mlp_norms[dp_i](h))
                    if use_dca:
                        hist.append(h)

                u_stage = torch.stack(stage_u, dim=0).mean(dim=0) if stage_u else None
                h = _mix(h)
                h = self.bea_blocks[st](h, u_dp=u_stage, valid_chunk=ctx.valid_chunk)
                if use_dca:
                    hist.append(h)
        elif self.trunk_mode == "p2a_bea_dp_ptr":
            stage_u_p: list[torch.Tensor] = []
            # Block 0: LocalSWA_0
            h = _mix(h)
            h = self.swa_blocks[0](h)
            if use_dca:
                hist.append(h)
            # Block 1: LocalSWA_1 (matches Probe 1 clean local input into DP_0)
            h = _mix(h)
            h = self.swa_blocks[1](h)
            if use_dca:
                hist.append(h)
            # Block 2: DP_0 + MLP_0
            h = _mix(h)
            dp0 = self.dp_layers[0]
            h = h + dp0(self.dp_norms[0](h), h_lex=h_lex_chunk)
            u_w0 = (
                dp0.last_write_surprise.mean(dim=-1)
                if dp0.last_write_surprise is not None
                else None
            )
            if u_w0 is not None:
                stage_u_p.append(u_w0)
            if use_dca:
                hist.append(h)
            h = _mix(h)
            h = h + self.mem_mlps[0](self.mem_mlp_norms[0](h))
            if use_dca:
                hist.append(h)
            # Block 3: BEA_0 (induction layer 1; free DP_0 write surprise + KVzap prior)
            h = _mix(h)
            h = self.bea_blocks[0](h, u_dp=u_w0, valid_chunk=ctx.valid_chunk)
            if use_dca:
                hist.append(h)
            # Block 4: DP_1 + MLP_1
            h = _mix(h)
            dp1 = self.dp_layers[1]
            h = h + dp1(self.dp_norms[1](h), h_lex=h_lex_chunk)
            if dp1.last_write_surprise is not None:
                stage_u_p.append(dp1.last_write_surprise.mean(dim=-1))
            if use_dca:
                hist.append(h)
            h = _mix(h)
            h = h + self.mem_mlps[1](self.mem_mlp_norms[1](h))
            if use_dca:
                hist.append(h)
            # Block 5: BEA_1 (induction layer 2; free DP_0+DP_1 residual surprise + KVzap prior)
            u_stage_p = torch.stack(stage_u_p, dim=0).mean(dim=0) if stage_u_p else None
            h = _mix(h)
            h = self.bea_blocks[1](h, u_dp=u_stage_p, valid_chunk=ctx.valid_chunk)
            if use_dca:
                hist.append(h)
        elif self.trunk_mode == "p3_mor_attnres":
            if int(self.cfg.mor_max_passes) == 1:
                hist_ar: list[torch.Tensor] = [h]
                ar_idx = 0

                def _mix_ar(h_cur: torch.Tensor) -> torch.Tensor:
                    nonlocal ar_idx
                    if len(hist_ar) >= 2:
                        h_cur = self.attnres_mixers[ar_idx](hist_ar)
                        ar_idx += 1
                    return h_cur

                for swa_i, blk in enumerate(self.swa_blocks):
                    h = _mix_ar(h)
                    h = blk(h)
                    hist_ar.append(h)

                    mem_i = self._mem_at_swa[swa_i]
                    if mem_i >= 0:
                        h = _mix_ar(h)
                        h = h + self.dp_layers[mem_i](
                            self.dp_norms[mem_i](h), h_lex=h_lex_chunk
                        )
                        hist_ar.append(h)
                        h = _mix_ar(h)
                        h = h + self.mem_mlps[mem_i](self.mem_mlp_norms[mem_i](h))
                        hist_ar.append(h)
                h = _mix_ar(h)
            else:
                assert (
                    self.pass_emb is not None
                    and self.attnres_pre_coda is not None
                    and self.attnres_final is not None
                )
                B_c, M_c, _ = h.shape
                acc_dt = torch.float64 if h.dtype == torch.float64 else torch.float32

                # Prelude (1x SWA)
                h_pre = self.swa_blocks[0](h)
                block_hist: list[torch.Tensor] = [h, h_pre]

                # Pass 1 (Commit): writes SWA_1, DP_0, SWA_2, DP_1 states once
                h_cur = self.attnres_pre_pass[0](block_hist) + self.pass_emb[0].to(h.dtype)
                h_cur, k1, v1 = self.swa_blocks[1].forward_commit(h_cur)
                dp0_o, s0 = self.dp_layers[0].forward_commit(
                    self.dp_norms[0](h_cur), h_lex=h_lex_chunk, need_s_hist=True
                )
                assert s0 is not None
                h_cur = h_cur + dp0_o
                h_cur = h_cur + self.mem_mlps[0](self.mem_mlp_norms[0](h_cur))

                h_cur, k2, v2 = self.swa_blocks[2].forward_commit(h_cur)
                dp1_o, s1 = self.dp_layers[1].forward_commit(
                    self.dp_norms[1](h_cur), h_lex=h_lex_chunk, need_s_hist=True
                )
                assert s1 is not None
                h_cur = h_cur + dp1_o
                h_cur = h_cur + self.mem_mlps[1](self.mem_mlp_norms[1](h_cur))

                m_1 = h_cur
                m_prev = m_1
                block_hist.append(m_1)

                # Passes 2..T (Read-Only, MoR-gated)
                cum_p = torch.ones((B_c, M_c, 1), device=h.device, dtype=acc_dt)
                cum_g = torch.ones((B_c, M_c, 1), device=h.device, dtype=acc_dt)
                exp_passes = torch.ones((B_c, M_c, 1), device=h.device, dtype=acc_dt)
                valid_f = ctx.valid_chunk.to(acc_dt).unsqueeze(-1)
                valid_denom = valid_f.sum().clamp_min(1.0)
                active_fracs: list[float] = []

                for p in range(1, int(self.cfg.mor_max_passes)):
                    p_cont, g_raw = self.mor_routers[p - 1](m_prev)
                    cum_p = cum_p * p_cont
                    cum_g = cum_g * g_raw
                    exp_passes = exp_passes + cum_p

                    h_in = self.attnres_pre_pass[p](block_hist) + self.pass_emb[p].to(h.dtype)
                    hp = self.swa_blocks[1].forward_readonly(h_in, k1, v1)
                    hp = hp + self.dp_layers[0].forward_readonly(self.dp_norms[0](hp), s0)
                    hp = hp + self.mem_mlps[0](self.mem_mlp_norms[0](hp))
                    hp = self.swa_blocks[2].forward_readonly(hp, k2, v2)
                    hp = hp + self.dp_layers[1].forward_readonly(self.dp_norms[1](hp), s1)
                    hp = hp + self.mem_mlps[1](self.mem_mlp_norms[1](hp))

                    m_cur = m_prev + cum_g.to(m_prev.dtype) * (hp - m_prev)
                    block_hist.append(m_cur)
                    m_prev = m_cur
                    with torch.no_grad():
                        act = ((cum_g.squeeze(-1) > 0.0) & ctx.valid_chunk).to(acc_dt).sum()
                        active_fracs.append(float((act / valid_denom).item()))

                exp_passes_mean = (exp_passes * valid_f).sum() / valid_denom
                self._last_mor_loss = (
                    float(self.cfg.mor_budget_weight)
                    * (exp_passes_mean - float(self.cfg.mor_target_passes)).pow(2)
                ).to(torch.float32)
                self._last_mor_avg_passes = float(exp_passes_mean.detach().item())
                self._last_mor_p2_active_frac = active_fracs[0] if len(active_fracs) >= 1 else 0.0
                self._last_mor_p3_active_frac = active_fracs[1] if len(active_fracs) >= 2 else 0.0

                if float(self.cfg.loopcd_omega) != 0.0:
                    m_cd = rms_match(
                        m_prev + float(self.cfg.loopcd_omega) * (m_prev - m_1), m_prev
                    )
                    block_hist[-1] = m_cd

                # Coda (1x SWA) + final BlockAttnRes readout
                h_coda = self.swa_blocks[3](self.attnres_pre_coda(block_hist))
                block_hist.append(h_coda)
                h = self.attnres_final(block_hist)
        elif self.trunk_mode == "p4b_pure_dp":
            h, u_surps_all, b_means_all, b_gt1s_all, u_means_all = self._forward_p4b_trunk(
                h, h_lex_chunk
            )
            for mem_i, dp in enumerate(self.dp_layers):
                u_i = u_surps_all[mem_i]
                dp.last_query_surprise = u_i
                dp.last_write_surprise = u_i
                dp._last_b_mean_t = b_means_all[mem_i]
                dp._last_b_gt1_frac_t = b_gt1s_all[mem_i]
                dp._last_u_mean_t = u_means_all[mem_i]
        elif self.trunk_mode == "p4c_3dp_1swa":
            hist_ar_p4c: list[torch.Tensor] = [h]
            ar_idx_p4c = 0

            def _mix_ar_p4c(h_cur: torch.Tensor) -> torch.Tensor:
                nonlocal ar_idx_p4c
                if len(hist_ar_p4c) >= 2:
                    h_cur = self.attnres_mixers[ar_idx_p4c](hist_ar_p4c)
                    ar_idx_p4c += 1
                return h_cur

            for mem_i in range(len(self.dp_layers)):
                h = _mix_ar_p4c(h)
                h = h + self.dp_layers[mem_i](self.dp_norms[mem_i](h), h_lex=h_lex_chunk)
                hist_ar_p4c.append(h)
                h = _mix_ar_p4c(h)
                h = h + self.mem_mlps[mem_i](self.mem_mlp_norms[mem_i](h))
                hist_ar_p4c.append(h)
                if mem_i == self._p4c_swa_after_dp:
                    h = _mix_ar_p4c(h)
                    h = self.swa_blocks[0](h)
                    hist_ar_p4c.append(h)
            h = _mix_ar_p4c(h)
        elif self.trunk_mode == "p4d_dp_swa_gqa":
            hist_ar_p4d: list[torch.Tensor] = [h]
            ar_idx_p4d = 0

            def _mix_ar_p4d(h_cur: torch.Tensor) -> torch.Tensor:
                nonlocal ar_idx_p4d
                if len(hist_ar_p4d) >= 2:
                    h_cur = self.attnres_mixers[ar_idx_p4d](hist_ar_p4d)
                    ar_idx_p4d += 1
                return h_cur

            for mem_i in range(len(self.dp_layers)):
                h = _mix_ar_p4d(h)
                h = h + self.dp_layers[mem_i](
                    fast_rms_norm(h, self.dp_norms[mem_i]), h_lex=h_lex_chunk
                )
                hist_ar_p4d.append(h)
                h = _mix_ar_p4d(h)
                h = h + self.mem_mlps[mem_i](fast_rms_norm(h, self.mem_mlp_norms[mem_i]))
                hist_ar_p4d.append(h)
                swa_i = self._swa_at_dp[mem_i]
                if swa_i >= 0:
                    h = _mix_ar_p4d(h)
                    h = self.swa_blocks[swa_i](h)
                    hist_ar_p4d.append(h)
            h = _mix_ar_p4d(h)
        else:
            for swa_i, blk in enumerate(self.swa_blocks):
                h = _mix(h)
                h = blk(h)
                if use_dca:
                    hist.append(h)

                mem_i = self._mem_at_swa[swa_i]
                if mem_i >= 0:
                    h = _mix(h)
                    h = h + self.dp_layers[mem_i](self.dp_norms[mem_i](h), h_lex=h_lex_chunk)
                    if use_dca:
                        hist.append(h)
                    h = _mix(h)
                    h = h + self.mem_mlps[mem_i](self.mem_mlp_norms[mem_i](h))
                    if use_dca:
                        hist.append(h)

        h = _mix(h)

        q_surps = [
            dp.last_query_surprise.mean(dim=-1)
            for dp in self.dp_layers
            if dp.last_query_surprise is not None
        ]
        w_surps = [
            dp.last_write_surprise.mean(dim=-1)
            for dp in self.dp_layers
            if dp.last_write_surprise is not None
        ]
        self.last_chunk_query_surprise = torch.stack(q_surps, dim=0).mean(dim=0) if q_surps else None
        self.last_chunk_write_surprise = torch.stack(w_surps, dim=0).mean(dim=0) if w_surps else None

        if run_store and self.semantic_store is not None and q_surps and w_surps:
            u_w_stack = torch.stack(w_surps, dim=-1)
            u_q_stack = torch.stack(q_surps, dim=-1)
            store_ctx = self.semantic_store.build_batch_store(h, u_w_stack, u_q_stack, ctx)
            dec_pre = self.byte_chunker.decode_pre_mlp(h, ctx)
            mem_res, copy_probs, c_hit, g_copy = self.semantic_store.read_batch(
                dec_pre, store_ctx, ctx, u_q_stack, self.tok_emb.weight
            )
            h_byte = self.byte_chunker.decode_post_mlp(dec_pre + mem_res)
            lm_logits = self._lm_head_from_byte(h_byte)
            miss_logits = self.semantic_store.compute_miss_logits(dec_pre, c_hit, g_copy)
            fused_logits = self.semantic_store.fuse_logits(
                lm_logits, copy_probs, c_hit, g_copy, miss_logits=miss_logits
            )
            if return_store_diag:
                diag = StoreForwardDiagnostics(
                    g_copy=g_copy.detach(),
                    c_hit=c_hit.detach(),
                    miss_logits=miss_logits.detach(),
                    lm_logits=lm_logits.detach(),
                    write_rate_hard=float(self.semantic_store._last_write_rate_hard),
                    write_rate_soft=float(self.semantic_store._last_write_rate_soft),
                    valid_chunks_mean=float(ctx.valid_chunk.float().sum(dim=1).mean().item()),
                )
                return fused_logits, diag
            return fused_logits

        h_byte = self.byte_chunker.decode_from_chunks(h, ctx, mem_residual=None)
        lm_logits = self._lm_head_from_byte(h_byte)
        if return_store_diag:
            z_gate = lm_logits.new_zeros((lm_logits.size(0), lm_logits.size(1), 1))
            z_miss = lm_logits.new_zeros(lm_logits.shape)
            diag = StoreForwardDiagnostics(
                g_copy=z_gate,
                c_hit=z_gate,
                miss_logits=z_miss,
                lm_logits=lm_logits.detach(),
                write_rate_hard=0.0,
                write_rate_soft=0.0,
                valid_chunks_mean=float(ctx.valid_chunk.float().sum(dim=1).mean().item()),
            )
            return lm_logits, diag
        return lm_logits


def compute_v7_linear_matrix_kb(
    cfg: CalciteV7Config, *, acc_bytes: int = 4
) -> float:
    """Exact streaming RAM (KB) of the `DeltaProduct` matrix states `S_t` across all layers."""
    if cfg.trunk_mode == "p2_3to1_episodic":
        n_mem = 3 * max(1, int(cfg.n_stages_3to1))
    elif cfg.trunk_mode == "p2a_bea_dp_ptr":
        n_mem = 2
    else:
        n_mem = len(cfg.mem_after_swa)
    return (n_mem * cfg.mem_heads * cfg.mem_dim * cfg.mem_dim * int(acc_bytes)) / 1024.0


def compute_v7_state_cache_kb(
    cfg: CalciteV7Config,
    seq_len: int = 32768,
    *,
    dtype_bytes: int = 2,
    int_bytes: int = 8,
    store_entries_override: int | None = None,
) -> float:
    """Exact streaming state footprint in KB for `CalciteV7LM` (trunk + optional BEA / store)."""
    acc_bytes = 8 if int(dtype_bytes) == 8 else 4
    if cfg.trunk_mode in ("p2_3to1_episodic", "p2a_bea_dp_ptr"):
        if cfg.trunk_mode == "p2_3to1_episodic":
            n_bea = max(1, int(cfg.n_stages_3to1))
            n_mem = 3 * n_bea
            local_kv = 0
        else:
            n_bea = 2
            n_mem = 2
            local_kv = 2 * 2 * cfg.window_size * cfg.d_model * dtype_bytes
        head_dim = cfg.d_model // cfg.n_heads
        kv_dim = int(cfg.bea_n_kv_heads) * head_dim
        if cfg.bea_ring_cap is not None:
            n_slots = int(cfg.bea_local_window) + int(cfg.bea_ring_cap)
        else:
            est_chunks = max(
                1, int((float(seq_len) + cfg.target_chunk_bytes - 1.0) // cfg.target_chunk_bytes)
            )
            n_slots = max(int(cfg.bea_local_window), est_chunks)
        per_slot = 2 * kv_dim * int(dtype_bytes) + 5 + 2 * acc_bytes
        bea_b = n_bea * n_slots * per_slot
    else:
        n_mem = len(cfg.mem_after_swa)
        swa_kv_dim = (
            int(cfg.swa_n_kv_heads) * (cfg.d_model // cfg.n_heads)
            if cfg.swa_n_kv_heads is not None
            else cfg.d_model
        )
        local_kv = cfg.n_swa_blocks * 2 * cfg.window_size * swa_kv_dim * dtype_bytes
        bea_b = 0

    dp_b = n_mem * (
        cfg.mem_heads * cfg.mem_dim * cfg.mem_dim * acc_bytes
        + 3 * cfg.d_model * dtype_bytes
        + cfg.d_model * acc_bytes
    )

    if str(cfg.chunker_mode) == "hnet":
        chunker_b = (
            4 * int(cfg.hnet_d_ssm) * acc_bytes
            + 4 * 3 * int(cfg.hnet_d_ssm) * dtype_bytes
            + 24 * acc_bytes
            + cfg.d_model * acc_bytes
            + int_bytes
            + ((3 * int_bytes) if cfg.use_byte_engram else 0)
        )
    elif str(cfg.chunker_mode) == "spacebyte":
        n_ssm = max(1, int(cfg.spacebyte_n_ssm_layers))
        n_tot = n_ssm if cfg.spacebyte_crisp_win8 else (2 * n_ssm)
        d_char = min(cfg.d_model, max(8, int(cfg.spacebyte_d_char)))
        chunker_b = (
            n_tot * int(cfg.hnet_d_ssm) * acc_bytes
            + n_tot * 3 * int(cfg.hnet_d_ssm) * dtype_bytes
            + 8 * d_char * dtype_bytes
            + cfg.d_model * dtype_bytes
            + 2
            + int_bytes
        )
    else:
        d_byte = min(cfg.byte_char_dim, cfg.d_model)
        d_dw = resolve_dw_dim(cfg.d_model, cfg.dw_bottleneck_ratio)
        chunker_b = (
            7 * d_byte * dtype_bytes
            + 3 * cfg.byte_router_char_dim * dtype_bytes
            + 32 * 4
            + 4
            + 2 * cfg.d_model * dtype_bytes
            + 27 * d_dw * dtype_bytes
            + 2 * cfg.byte_swa_window * cfg.byte_swa_dim * dtype_bytes
            + ((3 * int_bytes) if cfg.use_byte_engram else 0)
            + 4 * int_bytes
        )

    store_b = 0
    if cfg.use_semantic_store:
        if cfg.store_max_entries is not None:
            n_ent = int(cfg.store_max_entries)
        elif store_entries_override is not None:
            n_ent = int(store_entries_override)
        else:
            n_ent = max(
                1, int((float(seq_len) + cfg.target_chunk_bytes - 1.0) // cfg.target_chunk_bytes)
            )
        n_surp = max(1, n_mem)
        d_lex = 2 * max(8, int(cfg.store_lex_dim_per_head))
        d_sem = max(8, min(30, int(cfg.store_sem_dim)))
        p_len = max(4, int(cfg.store_payload_len))
        w_w = max(4, int(cfg.store_write_win))
        w_q = max(4, int(cfg.store_query_win))
        per_entry = (d_lex + d_sem) * dtype_bytes + p_len * 2 + (2 * acc_bytes + 9)
        fixed_bytes = (w_w + w_q) * d_lex * dtype_bytes + p_len * 2 + n_surp * acc_bytes
        store_b = n_ent * per_entry + fixed_bytes

    return (local_kv + bea_b + dp_b + chunker_b + store_b) / 1024.0


def build_calcite_v7_tier_config(
    tier_name: str = "S1_5M",
    *,
    n_h: int = 2,
    smoke: bool = False,
    use_semantic_store: bool = True,
    store_max_entries: int | None = None,
) -> CalciteV7Config:
    """Builds parameter-matched `CalciteV7Config` for `S1_5M` or `S2_25M` (Probe 1)."""
    nh = int(n_h)
    if nh not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported n_h={nh}: expected one of (1, 2, 3, 4)")

    if tier_name == "S1_5M":
        d_model, n_heads, mem_dff, n_swa, mem_after, m_heads, m_dim, b_dim, b_dff = (
            256,
            4,
            416,
            4,
            (1, 2),
            5,
            32,
            32,
            256,
        )
        if nh >= 4:
            d_ff = 560 if use_semantic_store else 592
        else:
            d_ff = 640 if use_semantic_store else 672
        alpha_rank, out_gate_rank = 24, 24
        store_latent = 64
    elif tier_name == "S2_25M":
        d_model, n_heads, mem_dff, n_swa, mem_after, m_heads, m_dim, b_dim, b_dff = (
            448,
            7,
            896,
            6,
            (1, 3, 4),
            8,
            32,
            48,
            448,
        )
        d_ff = 1152 if nh <= 2 else 1024
        alpha_rank, out_gate_rank = 24, 24
        store_latent = 96
    else:
        raise ValueError(f"Unknown tier `{tier_name}`: expected ('S1_5M', 'S2_25M')")

    if smoke:
        d_model, n_heads, d_ff, mem_dff, b_dim, b_dff = 128, 2, 256, 224, 16, 128
        m_heads, m_dim = 4, 16
        alpha_rank, out_gate_rank = 16, 16

    return CalciteV7Config(
        vocab_size=259,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        mem_d_ff=mem_dff,
        n_swa_blocks=n_swa,
        mem_after_swa=mem_after,
        window_size=8,
        mem_heads=m_heads,
        mem_dim=m_dim,
        n_h=nh,
        alpha_rank=alpha_rank,
        out_gate_rank=out_gate_rank,
        dp_block_size=8,
        byte_char_dim=b_dim,
        byte_d_ff=b_dff,
        byte_router_char_dim=16,
        byte_router_hidden=96,
        target_chunk_bytes=4.6,
        max_chunk_bytes=10,
        byte_chunk_mode="utf8",
        max_utf8_bytes=16,
        use_static_m_cap=True,
        pad_token_id=0,
        byte_swa_window=24,
        byte_swa_dim=64,
        use_byte_engram=True,
        engram_slots=4096,
        engram_dim=32,
        dw_bottleneck_ratio=0.5,
        use_dca=True,
        use_semantic_store=bool(use_semantic_store),
        store_latent_dim=store_latent,
        store_max_entries=store_max_entries,
        use_fast_kernels=True,
    )


def build_calcite_v7_probe2_config(
    tier_name: str = "S1_5M",
    *,
    ring_cap: int | None = 384,
    local_window: int = 64,
    n_h: int = 4,
    n_kv_heads: int | None = None,
    smoke: bool = False,
) -> CalciteV7Config:
    """Builds parameter-matched `3:1 DeltaProduct + BoundedEpisodicAttention` config (Probe 2)."""
    nh = int(n_h)
    if nh not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported n_h={nh}: expected one of (1, 2, 3, 4)")

    if tier_name == "S1_5M":
        d_model, n_heads, d_ff, n_stages, m_heads, m_dim, b_dim, b_dff = (
            256,
            4,
            896,
            1,
            5,
            32,
            32,
            256,
        )
        alpha_rank, out_gate_rank = 24, 24
        default_kv_heads = 4
        default_ring_cap = ring_cap
        default_local_win = int(local_window)
    elif tier_name == "S2_25M":
        d_model, n_heads, d_ff, n_stages, m_heads, m_dim, b_dim, b_dff = (
            448,
            7,
            1152,
            2,
            8,
            32,
            48,
            448,
        )
        alpha_rank, out_gate_rank = 24, 24
        default_kv_heads = 7
        default_ring_cap = 256 if ring_cap == 384 else ring_cap
        default_local_win = int(local_window)
    else:
        raise ValueError(f"Unknown tier `{tier_name}`: expected ('S1_5M', 'S2_25M')")

    kv_heads = int(default_kv_heads if n_kv_heads is None else n_kv_heads)
    if smoke:
        d_model, n_heads, kv_heads, d_ff, b_dim, b_dff = 128, 2, 2, 256, 16, 128
        m_heads, m_dim = 4, 16
        alpha_rank, out_gate_rank = 16, 16
        default_local_win = min(int(local_window), 12)
        default_ring_cap = (
            min(int(default_ring_cap), 16) if default_ring_cap is not None else None
        )

    return CalciteV7Config(
        vocab_size=259,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        mem_d_ff=d_ff,
        trunk_mode="p2_3to1_episodic",
        n_stages_3to1=n_stages,
        bea_n_kv_heads=kv_heads,
        bea_local_window=default_local_win,
        bea_ring_cap=default_ring_cap,
        n_swa_blocks=0,
        mem_after_swa=(),
        window_size=8,
        mem_heads=m_heads,
        mem_dim=m_dim,
        n_h=nh,
        alpha_rank=alpha_rank,
        out_gate_rank=out_gate_rank,
        dp_block_size=8,
        byte_char_dim=b_dim,
        byte_d_ff=b_dff,
        byte_router_char_dim=16,
        byte_router_hidden=96,
        target_chunk_bytes=4.6,
        max_chunk_bytes=10,
        byte_chunk_mode="utf8",
        max_utf8_bytes=16,
        use_static_m_cap=True,
        pad_token_id=0,
        byte_swa_window=24,
        byte_swa_dim=64,
        use_byte_engram=True,
        engram_slots=4096,
        engram_dim=32,
        dw_bottleneck_ratio=0.5,
        use_dca=True,
        use_semantic_store=False,
        store_max_entries=None,
        use_fast_kernels=True,
    )


def build_calcite_v7_probe2a_config(
    tier_name: str = "S1_5M",
    *,
    bea_ring_cap: int | None = 160,
    bea_local_window: int = 64,
    store_max_entries: int | None = 1024,
    n_h: int = 4,
    bea_n_kv_heads: int = 2,
    smoke: bool = False,
) -> CalciteV7Config:
    """Builds Option-A hybrid `2x SWA + 2x BEA + 2x DP(n_h=4) + DensePtrV4` config (Probe 2A)."""
    nh = int(n_h)
    if nh not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported n_h={nh}: expected one of (1, 2, 3, 4)")

    if tier_name == "S1_5M":
        d_model, n_heads, d_ff, mem_dff, m_heads, m_dim, b_dim, b_dff = (
            256,
            4,
            592,
            416,
            5,
            32,
            32,
            256,
        )
        alpha_rank, out_gate_rank = 24, 24
        kv_heads = int(bea_n_kv_heads)
    elif tier_name == "S2_25M":
        d_model, n_heads, d_ff, mem_dff, m_heads, m_dim, b_dim, b_dff = (
            448,
            7,
            1152,
            896,
            8,
            32,
            48,
            448,
        )
        alpha_rank, out_gate_rank = 24, 24
        kv_heads = 1 if int(bea_n_kv_heads) not in (1, 7) else int(bea_n_kv_heads)
    else:
        raise ValueError(f"Unknown tier `{tier_name}`: expected ('S1_5M', 'S2_25M')")

    eff_bea_win = int(bea_local_window)
    eff_bea_cap = int(bea_ring_cap) if bea_ring_cap is not None else None
    eff_store_cap = int(store_max_entries) if store_max_entries is not None else None

    if smoke:
        d_model, n_heads, kv_heads, d_ff, mem_dff, b_dim, b_dff = 128, 2, 1, 256, 224, 16, 128
        m_heads, m_dim = 4, 16
        alpha_rank, out_gate_rank = 16, 16
        eff_bea_win = min(eff_bea_win, 10)
        eff_bea_cap = min(eff_bea_cap, 12) if eff_bea_cap is not None else None
        eff_store_cap = min(eff_store_cap, 16) if eff_store_cap is not None else None

    return CalciteV7Config(
        vocab_size=259,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        mem_d_ff=mem_dff,
        trunk_mode="p2a_bea_dp_ptr",
        n_stages_3to1=1,
        bea_n_kv_heads=kv_heads,
        bea_local_window=eff_bea_win,
        bea_ring_cap=eff_bea_cap,
        n_swa_blocks=2,
        mem_after_swa=(0, 1),
        window_size=8,
        mem_heads=m_heads,
        mem_dim=m_dim,
        n_h=nh,
        alpha_rank=alpha_rank,
        out_gate_rank=out_gate_rank,
        dp_block_size=8,
        byte_char_dim=b_dim,
        byte_d_ff=b_dff,
        byte_router_char_dim=16,
        byte_router_hidden=96,
        target_chunk_bytes=4.6,
        max_chunk_bytes=10,
        byte_chunk_mode="utf8",
        max_utf8_bytes=16,
        use_static_m_cap=True,
        pad_token_id=0,
        byte_swa_window=24,
        byte_swa_dim=64,
        use_byte_engram=True,
        engram_slots=4096,
        engram_dim=32,
        dw_bottleneck_ratio=0.5,
        use_dca=True,
        use_semantic_store=True,
        store_version="v4",
        store_max_entries=eff_store_cap,
        use_fast_kernels=True,
    )


def build_calcite_v7_probe3_config(
    arm: str = "mor_t3",
    tier_name: str = "S1_5M",
    *,
    store_max_entries: int | None = 1024,
    n_h: int = 4,
    mor_target_passes: float = 2.0,
    mor_tau: float = 0.35,
    mor_budget_weight: float = 0.02,
    loopcd_omega: float = 0.0,
    smoke: bool = False,
) -> CalciteV7Config:
    """
    Builds Probe 3 (`Middle-Cycle MoR + BlockAttnRes + LoopCD-Hidden`) configs on `v7-P1 n_h=4`:
    - `isoparam_t1`: `T=1`, `4 SWA + 2 DP(n_h=4)` + `BlockAttnRes` (param-matched to `5.83M`, `347.14 KB`).
    - `mor_t3`: `T in {1..3}`, `4 SWA + 2 DP(n_h=4)` + `Pass-1 Commit / Read-Only Passes 2..T`
      + `BlockAttnRes` + `LoopCD-Hidden` (exact `+0 B` RAM vs `isoparam_t1`).
    - `isoflop_t1`: `T=1`, deeper unique trunk `7 SWA + 4 DP(n_h=4)` + `BlockAttnRes`
      matching `mor_t3` worst-case full-unroll training FLOPs (`~16.2M` FLOPs/chunk).
    """
    arm_l = str(arm).lower()
    if arm_l not in ("isoparam_t1", "mor_t3", "isoflop_t1"):
        raise ValueError(
            f"Unknown Probe 3 arm `{arm}`: expected ('isoparam_t1', 'mor_t3', 'isoflop_t1')"
        )
    nh = int(n_h)
    if nh not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported n_h={nh}: expected one of (1, 2, 3, 4)")

    if tier_name == "S1_5M":
        d_model, n_heads, mem_dff, m_heads, m_dim, b_dim, b_dff = (
            256,
            4,
            416,
            5,
            32,
            32,
            256,
        )
        alpha_rank, out_gate_rank = 24, 24
        store_latent = 64
        if arm_l == "isoflop_t1":
            d_ff = 560
            n_swa = 7
            mem_after: tuple[int, ...] = (1, 2, 4, 5)
            mor_max = 1
        elif arm_l == "mor_t3":
            d_ff = 560
            n_swa = 4
            mem_after = (1, 2)
            mor_max = 3
        else:
            d_ff = 560
            n_swa = 4
            mem_after = (1, 2)
            mor_max = 1
    elif tier_name == "S2_25M":
        d_model, n_heads, mem_dff, m_heads, m_dim, b_dim, b_dff = (
            448,
            7,
            896,
            8,
            32,
            48,
            448,
        )
        alpha_rank, out_gate_rank = 24, 24
        store_latent = 96
        if arm_l == "isoflop_t1":
            d_ff = 1024
            n_swa = 7
            mem_after = (1, 2, 4, 5)
            mor_max = 1
        elif arm_l == "mor_t3":
            d_ff = 1024
            n_swa = 4
            mem_after = (1, 2)
            mor_max = 3
        else:
            d_ff = 1024
            n_swa = 4
            mem_after = (1, 2)
            mor_max = 1
    else:
        raise ValueError(f"Unknown tier `{tier_name}`: expected ('S1_5M', 'S2_25M')")

    eff_store_cap = int(store_max_entries) if store_max_entries is not None else None
    if smoke:
        d_model, n_heads, d_ff, mem_dff, b_dim, b_dff = 128, 2, 256, 224, 16, 128
        m_heads, m_dim = 4, 16
        alpha_rank, out_gate_rank = 16, 16
        eff_store_cap = min(eff_store_cap, 16) if eff_store_cap is not None else None

    return CalciteV7Config(
        vocab_size=259,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        mem_d_ff=mem_dff,
        trunk_mode="p3_mor_attnres",
        n_swa_blocks=n_swa,
        mem_after_swa=mem_after,
        window_size=8,
        mem_heads=m_heads,
        mem_dim=m_dim,
        n_h=nh,
        alpha_rank=alpha_rank,
        out_gate_rank=out_gate_rank,
        dp_block_size=8,
        byte_char_dim=b_dim,
        byte_d_ff=b_dff,
        byte_router_char_dim=16,
        byte_router_hidden=96,
        target_chunk_bytes=4.6,
        max_chunk_bytes=10,
        byte_chunk_mode="utf8",
        max_utf8_bytes=16,
        use_static_m_cap=True,
        pad_token_id=0,
        byte_swa_window=24,
        byte_swa_dim=64,
        use_byte_engram=True,
        engram_slots=4096,
        engram_dim=32,
        dw_bottleneck_ratio=0.5,
        use_dca=False,
        use_semantic_store=True,
        store_version="v3",
        store_latent_dim=store_latent,
        store_max_entries=eff_store_cap,
        mor_max_passes=mor_max,
        mor_target_passes=float(mor_target_passes),
        mor_tau=float(mor_tau),
        mor_budget_weight=float(mor_budget_weight),
        loopcd_omega=float(loopcd_omega),
        use_fast_kernels=True,
    )


def build_calcite_v7_probe4_config(
    use_byte_engram: bool = True,
    tier_name: str = "S1_5M",
    *,
    store_max_entries: int | None = 1024,
    n_h: int = 4,
    hnet_ratio_weight: float = 0.03,
    smoke: bool = False,
) -> CalciteV7Config:
    """
    Builds Probe 4 (`H-Net Dynamic Chunking` + 1-line UTF-8 mask, iso-parameter A/B
    `ByteEngram` vs `NoEngram`) on our Probe 3 champion trunk (`BlockAttnRes` + `DP n_h=4`
    + `SharedKVLocalSWABlock` + `DensePtr v3 Ring1024`, zero `frozen_utf8_router.pt`).
    """
    nh = int(n_h)
    if nh not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported n_h={nh}: expected one of (1, 2, 3, 4)")

    if tier_name == "S1_5M":
        d_model, n_heads, d_ff, mem_dff, n_swa, mem_after, m_heads, m_dim = (
            256,
            4,
            560,
            416,
            4,
            (1, 2),
            5,
            32,
        )
        alpha_rank, out_gate_rank, store_latent = 24, 24, 64
        if use_byte_engram:
            hnet_d_ssm, b_dff = 224, 256
        else:
            hnet_d_ssm, b_dff = 256, 352
    elif tier_name == "S2_25M":
        d_model, n_heads, d_ff, mem_dff, n_swa, mem_after, m_heads, m_dim = (
            448,
            7,
            1024,
            896,
            6,
            (1, 3, 4),
            8,
            32,
        )
        alpha_rank, out_gate_rank, store_latent = 24, 24, 96
        if use_byte_engram:
            hnet_d_ssm, b_dff = 384, 448
        else:
            hnet_d_ssm, b_dff = 416, 512
    else:
        raise ValueError(f"Unknown tier `{tier_name}`: expected ('S1_5M', 'S2_25M')")

    eff_store_cap = int(store_max_entries) if store_max_entries is not None else None
    if smoke:
        d_model, n_heads, d_ff, mem_dff, b_dff, hnet_d_ssm = 128, 2, 256, 224, 128, 96
        m_heads, m_dim = 4, 16
        alpha_rank, out_gate_rank = 16, 16
        eff_store_cap = min(eff_store_cap, 16) if eff_store_cap is not None else None

    return CalciteV7Config(
        vocab_size=259,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        mem_d_ff=mem_dff,
        trunk_mode="p3_mor_attnres",
        n_swa_blocks=n_swa,
        mem_after_swa=mem_after,
        window_size=8,
        mem_heads=m_heads,
        mem_dim=m_dim,
        n_h=nh,
        alpha_rank=alpha_rank,
        out_gate_rank=out_gate_rank,
        dp_block_size=8,
        byte_d_ff=b_dff,
        target_chunk_bytes=4.6,
        max_utf8_bytes=16,
        pad_token_id=0,
        use_byte_engram=bool(use_byte_engram),
        engram_slots=4096,
        engram_dim=32,
        use_dca=False,
        use_semantic_store=True,
        store_version="v3",
        store_latent_dim=store_latent,
        store_max_entries=eff_store_cap,
        mor_max_passes=1,
        chunker_mode="hnet",
        hnet_d_ssm=hnet_d_ssm,
        hnet_ratio_weight=float(hnet_ratio_weight),
        use_fast_kernels=True,
    )


def build_calcite_v7_probe4b_config(
    arm: str = "pure_dp_hnet_v2",
    tier_name: str = "S1_5M",
    *,
    store_max_entries: int | None = 1024,
    n_h: int = 4,
    smoke: bool = False,
) -> CalciteV7Config:
    """
    Builds Probe 4B (`Via Negativa`: Pure Zero-SWA `4x DeltaProduct` + Forensic `HNetV2`) configs:
    - `pure_dp_v5`: `4x DP(H=4, n_h=4) + SwiGLU + BlockAttnRes` (ZERO chunk SWA / trunk RoPE) + `CalciteV5Chunker`.
    - `hnet_v2_swa_dp`: `4 SWA + 2 DP(H=5, n_h=4) + BlockAttnRes` + `HNetV2 (NoEngram, max_span=10, offset_emb, forced p=1)`.
    - `pure_dp_hnet_v2`: `4x DP(H=4, n_h=4) + BlockAttnRes` + `HNetV2 (NoEngram)` — ZERO attention, ZERO RoPE,
      ZERO frozen router, ZERO ByteEngram anywhere in the model (`~340.8 KB` 32K RAM).
    """
    arm_l = str(arm).lower()
    if arm_l not in ("pure_dp_v5", "hnet_v2_swa_dp", "pure_dp_hnet_v2"):
        raise ValueError(
            f"Unknown Probe 4B arm `{arm}`: expected ('pure_dp_v5', 'hnet_v2_swa_dp', 'pure_dp_hnet_v2')"
        )
    nh = int(n_h)
    if nh not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported n_h={nh}: expected one of (1, 2, 3, 4)")

    is_pure_dp = arm_l in ("pure_dp_v5", "pure_dp_hnet_v2")
    is_hnet_v2 = arm_l in ("hnet_v2_swa_dp", "pure_dp_hnet_v2")

    if tier_name == "S1_5M":
        d_model, n_heads, alpha_rank, out_gate_rank, store_latent = 256, 4, 24, 24, 64
        if is_pure_dp:
            trunk_mode = "p4b_pure_dp"
            n_swa = 0
            mem_after: tuple[int, ...] = (0, 1, 2, 3)
            m_heads, m_dim = 4, 32
            d_ff, mem_dff = 928, 928
        else:
            trunk_mode = "p3_mor_attnres"
            n_swa = 4
            mem_after = (1, 2)
            m_heads, m_dim = 5, 32
            d_ff, mem_dff = 560, 416
        if is_hnet_v2:
            chunker_mode, use_engram, hnet_d_ssm, b_dff, b_dim, max_u8 = "hnet", False, 256, 352, 32, 10
        else:
            chunker_mode, use_engram, hnet_d_ssm, b_dff, b_dim, max_u8 = "v5", True, 224, 256, 32, 16
    elif tier_name == "S2_25M":
        d_model, n_heads, alpha_rank, out_gate_rank, store_latent = 448, 7, 24, 24, 96
        if is_pure_dp:
            trunk_mode = "p4b_pure_dp"
            n_swa = 0
            mem_after = (0, 1, 2, 3, 4, 5)
            m_heads, m_dim = 6, 32
            d_ff, mem_dff = 1840, 1840
        else:
            trunk_mode = "p3_mor_attnres"
            n_swa = 6
            mem_after = (1, 3, 4)
            m_heads, m_dim = 8, 32
            d_ff, mem_dff = 1024, 896
        if is_hnet_v2:
            chunker_mode, use_engram, hnet_d_ssm, b_dff, b_dim, max_u8 = "hnet", False, 416, 512, 48, 10
        else:
            chunker_mode, use_engram, hnet_d_ssm, b_dff, b_dim, max_u8 = "v5", True, 384, 448, 48, 16
    else:
        raise ValueError(f"Unknown tier `{tier_name}`: expected ('S1_5M', 'S2_25M')")

    eff_store_cap = int(store_max_entries) if store_max_entries is not None else None
    if smoke:
        d_model, n_heads, d_ff, mem_dff, b_dim, b_dff, hnet_d_ssm = 128, 2, 256, 224, 16, 128, 96
        m_heads, m_dim = 4, 16
        alpha_rank, out_gate_rank = 16, 16
        eff_store_cap = min(eff_store_cap, 16) if eff_store_cap is not None else None

    return CalciteV7Config(
        vocab_size=259,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        mem_d_ff=mem_dff,
        trunk_mode=trunk_mode,
        n_swa_blocks=n_swa,
        mem_after_swa=mem_after,
        window_size=8,
        mem_heads=m_heads,
        mem_dim=m_dim,
        n_h=nh,
        alpha_rank=alpha_rank,
        out_gate_rank=out_gate_rank,
        dp_block_size=8,
        byte_char_dim=b_dim,
        byte_d_ff=b_dff,
        byte_router_char_dim=16,
        byte_router_hidden=96,
        target_chunk_bytes=4.6,
        max_chunk_bytes=10,
        byte_chunk_mode="utf8",
        max_utf8_bytes=max_u8,
        use_static_m_cap=True,
        pad_token_id=0,
        byte_swa_window=24,
        byte_swa_dim=64,
        use_byte_engram=use_engram,
        engram_slots=4096,
        engram_dim=32,
        dw_bottleneck_ratio=0.5,
        use_dca=False,
        use_semantic_store=True,
        store_version="v3",
        store_latent_dim=store_latent,
        store_max_entries=eff_store_cap,
        mor_max_passes=1,
        chunker_mode=chunker_mode,
        hnet_d_ssm=hnet_d_ssm,
        hnet_ratio_weight=0.05 if is_hnet_v2 else 0.03,
        hnet_v2=is_hnet_v2,
        use_fast_kernels=True,
    )


def build_calcite_v7_probe4c_config(
    arm: str = "spacebyte_pure_dp_r512",
    tier_name: str = "S1_5M",
    *,
    store_max_entries: int | None = None,
    n_h: int = 4,
    smoke: bool = False,
) -> CalciteV7Config:
    """
    Builds Probe 4C (`Via Negativa` Synthesis: Zero-Router `SpaceByteSSMChunker (1+1 + c_win8)`
    + Compact `Ring512`) configs:
    - `spacebyte_swa_dp`: `SpaceByteSSM (1+1)` + `4 SWA + 2 DP + BlockAttnRes` + `Ring1024 (d_lex=36)`
      (pure 1-variable chunker A/B vs `P3 IsoParam` and `P4B HNetV2`).
    - `spacebyte_pure_dp_r512`: `SpaceByteSSM (1+1)` + `4x DP + BlockAttnRes` + `Ring512 (d_lex=24)`
      (ZERO attention, ZERO RoPE, ZERO router, `~183 KB` 32K RAM, `>1,070x` vs RoPE).
    - `spacebyte_3dp1swa_r512`: `SpaceByteSSM (1+1)` + `3x DP + 1x SWA(8) + BlockAttnRes`
      + `Ring512 (d_lex=24)` (ZERO router, `~172 KB` 32K RAM, `>1,140x` vs RoPE).
    """
    arm_l = str(arm).lower()
    if arm_l not in ("spacebyte_swa_dp", "spacebyte_pure_dp_r512", "spacebyte_3dp1swa_r512"):
        raise ValueError(
            f"Unknown Probe 4C arm `{arm}`: expected "
            "('spacebyte_swa_dp', 'spacebyte_pure_dp_r512', 'spacebyte_3dp1swa_r512')"
        )
    nh = int(n_h)
    if nh not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported n_h={nh}: expected one of (1, 2, 3, 4)")

    is_r512 = arm_l in ("spacebyte_pure_dp_r512", "spacebyte_3dp1swa_r512")
    store_lex_d = 24 if is_r512 else 36

    if tier_name == "S1_5M":
        d_model, n_heads, alpha_rank, out_gate_rank, store_latent = 256, 4, 24, 24, 64
        hnet_d_ssm, b_dff, sb_d_char = 256, 384, 32
        if arm_l == "spacebyte_swa_dp":
            trunk_mode = "p3_mor_attnres"
            n_swa = 4
            mem_after: tuple[int, ...] = (1, 2)
            m_heads, m_dim = 5, 32
            d_ff, mem_dff = 640, 448
        elif arm_l == "spacebyte_pure_dp_r512":
            trunk_mode = "p4b_pure_dp"
            n_swa = 0
            mem_after = (0, 1, 2, 3)
            m_heads, m_dim = 4, 32
            d_ff, mem_dff = 1024, 1024
        else:
            trunk_mode = "p4c_3dp_1swa"
            n_swa = 1
            mem_after = (0, 1, 2)
            m_heads, m_dim = 4, 32
            d_ff, mem_dff = 1056, 1056
    elif tier_name == "S2_25M":
        d_model, n_heads, alpha_rank, out_gate_rank, store_latent = 448, 7, 24, 24, 96
        hnet_d_ssm, b_dff, sb_d_char = 448, 576, 48
        if arm_l == "spacebyte_swa_dp":
            trunk_mode = "p3_mor_attnres"
            n_swa = 6
            mem_after = (1, 3, 4)
            m_heads, m_dim = 8, 32
            d_ff, mem_dff = 1120, 960
        elif arm_l == "spacebyte_pure_dp_r512":
            trunk_mode = "p4b_pure_dp"
            n_swa = 0
            mem_after = (0, 1, 2, 3, 4, 5)
            m_heads, m_dim = 6, 32
            d_ff, mem_dff = 1984, 1984
        else:
            trunk_mode = "p4c_3dp_1swa"
            n_swa = 1
            mem_after = (0, 1, 2, 3, 4)
            m_heads, m_dim = 6, 32
            d_ff, mem_dff = 2016, 2016
    else:
        raise ValueError(f"Unknown tier `{tier_name}`: expected ('S1_5M', 'S2_25M')")

    eff_store_cap = int(store_max_entries) if store_max_entries is not None else None
    if smoke:
        d_model, n_heads, d_ff, mem_dff, b_dff, hnet_d_ssm, sb_d_char = 128, 2, 256, 224, 128, 96, 16
        m_heads, m_dim = 4, 16
        alpha_rank, out_gate_rank = 16, 16
        eff_store_cap = min(eff_store_cap, 16) if eff_store_cap is not None else None

    return CalciteV7Config(
        vocab_size=259,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        mem_d_ff=mem_dff,
        trunk_mode=trunk_mode,
        n_swa_blocks=n_swa,
        mem_after_swa=mem_after,
        window_size=8,
        mem_heads=m_heads,
        mem_dim=m_dim,
        n_h=nh,
        alpha_rank=alpha_rank,
        out_gate_rank=out_gate_rank,
        dp_block_size=8,
        byte_char_dim=sb_d_char,
        byte_d_ff=b_dff,
        byte_router_char_dim=16,
        byte_router_hidden=96,
        target_chunk_bytes=5.4,
        max_chunk_bytes=10,
        byte_chunk_mode="utf8",
        max_utf8_bytes=10,
        use_static_m_cap=True,
        pad_token_id=0,
        byte_swa_window=24,
        byte_swa_dim=64,
        use_byte_engram=False,
        engram_slots=4096,
        engram_dim=32,
        dw_bottleneck_ratio=0.5,
        use_dca=False,
        use_semantic_store=True,
        store_version="v3",
        store_lex_dim_per_head=store_lex_d,
        store_latent_dim=store_latent,
        store_max_entries=eff_store_cap,
        mor_max_passes=1,
        chunker_mode="spacebyte",
        hnet_d_ssm=hnet_d_ssm,
        hnet_ratio_weight=0.0,
        hnet_v2=False,
        spacebyte_n_ssm_layers=1,
        spacebyte_d_char=sb_d_char,
        use_fast_kernels=True,
    )


def build_calcite_v7_probe4d_config(
    arm: str = "crisp_sb_pure_dp_r512",
    tier_name: str = "S1_5M",
    *,
    store_max_entries: int | None = None,
    n_h: int = 4,
    smoke: bool = False,
) -> CalciteV7Config:
    """
    Builds Probe 4D (`CrispSpaceByte` — zero-blur `c_win8` encoder/decoder + zero-router
    `SpaceByte` + compact `Ring512 (d_lex=24)`) configs:
    - `crisp_sb_swa_dp_r512`: `CrispSpaceByte (0 enc SSM + 1 dec SSM, c_win8, max_span=8)`
      + `4 SWA + 2 DP + BlockAttnRes` + `Ring512 (d_lex=24)` (`~173 KB` 32K RAM).
    - `crisp_sb_pure_dp_r512`: `CrispSpaceByte (0 enc SSM + 1 dec SSM, c_win8, max_span=8)`
      + `4x DP + BlockAttnRes` + `Ring512 (d_lex=24)` (`~183 KB` 32K RAM, ZERO attention/RoPE/router).
    """
    arm_l = str(arm).lower()
    if arm_l not in ("crisp_sb_swa_dp_r512", "crisp_sb_pure_dp_r512"):
        raise ValueError(
            f"Unknown Probe 4D arm `{arm}`: expected ('crisp_sb_swa_dp_r512', 'crisp_sb_pure_dp_r512')"
        )
    nh = int(n_h)
    if nh not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported n_h={nh}: expected one of (1, 2, 3, 4)")

    if tier_name == "S1_5M":
        d_model, n_heads, alpha_rank, out_gate_rank, store_latent = 256, 4, 24, 24, 64
        hnet_d_ssm, b_dff, sb_d_char = 256, 384, 32
        if arm_l == "crisp_sb_swa_dp_r512":
            trunk_mode = "p3_mor_attnres"
            n_swa = 4
            mem_after: tuple[int, ...] = (1, 2)
            m_heads, m_dim = 5, 32
            d_ff, mem_dff = 656, 464
        else:
            trunk_mode = "p4b_pure_dp"
            n_swa = 0
            mem_after = (0, 1, 2, 3)
            m_heads, m_dim = 4, 32
            d_ff, mem_dff = 1040, 1040
    elif tier_name == "S2_25M":
        d_model, n_heads, alpha_rank, out_gate_rank, store_latent = 448, 7, 24, 24, 96
        hnet_d_ssm, b_dff, sb_d_char = 448, 576, 48
        if arm_l == "crisp_sb_swa_dp_r512":
            trunk_mode = "p3_mor_attnres"
            n_swa = 6
            mem_after = (1, 3, 4)
            m_heads, m_dim = 8, 32
            d_ff, mem_dff = 1152, 992
        else:
            trunk_mode = "p4b_pure_dp"
            n_swa = 0
            mem_after = (0, 1, 2, 3, 4, 5)
            m_heads, m_dim = 6, 32
            d_ff, mem_dff = 1920, 1920
    elif tier_name == "S3_85M":
        d_model, n_heads, alpha_rank, out_gate_rank, store_latent = 768, 12, 24, 24, 128
        hnet_d_ssm, b_dff, sb_d_char = 768, 960, 64
        if arm_l == "crisp_sb_swa_dp_r512":
            trunk_mode = "p3_mor_attnres"
            n_swa = 8
            mem_after = (1, 3, 5, 6)
            m_heads, m_dim = 10, 32
            d_ff, mem_dff = 2048, 1536
        else:
            trunk_mode = "p4b_pure_dp"
            n_swa = 0
            mem_after = (0, 1, 2, 3, 4, 5, 6, 7)
            m_heads, m_dim = 10, 32
            d_ff, mem_dff = 3072, 3072
    else:
        raise ValueError(f"Unknown tier `{tier_name}`: expected ('S1_5M', 'S2_25M', 'S3_85M')")

    eff_store_cap = int(store_max_entries) if store_max_entries is not None else None
    if smoke:
        d_model, n_heads, d_ff, mem_dff, b_dff, hnet_d_ssm, sb_d_char = 128, 2, 256, 224, 128, 96, 16
        m_heads, m_dim = 4, 16
        alpha_rank, out_gate_rank = 16, 16
        eff_store_cap = min(eff_store_cap, 16) if eff_store_cap is not None else None

    return CalciteV7Config(
        vocab_size=259,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        mem_d_ff=mem_dff,
        trunk_mode=trunk_mode,
        n_swa_blocks=n_swa,
        mem_after_swa=mem_after,
        window_size=8,
        mem_heads=m_heads,
        mem_dim=m_dim,
        n_h=nh,
        alpha_rank=alpha_rank,
        out_gate_rank=out_gate_rank,
        dp_block_size=8,
        byte_char_dim=sb_d_char,
        byte_d_ff=b_dff,
        byte_router_char_dim=16,
        byte_router_hidden=96,
        target_chunk_bytes=5.1,
        max_chunk_bytes=8,
        byte_chunk_mode="utf8",
        max_utf8_bytes=8,
        use_static_m_cap=True,
        pad_token_id=0,
        byte_swa_window=24,
        byte_swa_dim=64,
        use_byte_engram=False,
        engram_slots=4096,
        engram_dim=32,
        dw_bottleneck_ratio=0.5,
        use_dca=False,
        use_semantic_store=True,
        store_version="v3",
        store_lex_dim_per_head=24,
        store_latent_dim=store_latent,
        store_max_entries=eff_store_cap,
        mor_max_passes=1,
        chunker_mode="spacebyte",
        hnet_d_ssm=hnet_d_ssm,
        hnet_ratio_weight=0.0,
        hnet_v2=False,
        spacebyte_n_ssm_layers=1,
        spacebyte_d_char=sb_d_char,
        spacebyte_crisp_win8=True,
        use_fast_kernels=True,
    )


def build_calcite_v7_r3_config(
    arm: str = "crisp_sb_puredp_ptrv5_lag24",
    tier_name: str = "S1_5M",
    *,
    store_max_entries: int | None = 512,
    n_h: int = 4,
    smoke: bool = False,
) -> CalciteV7Config:
    """
    Builds Phase R-3 (`DensePtrV5Store` on `CrispSB_PureDP_R512`, `d_lex=36`) configs:
    - `crisp_sb_puredp_ptrv5_lag24`: evidence-aware `copy_gate` + gated `mem_res` read-back
      + `DensePtrV4` detached `g_miss` / un-inverted recency + `d_lex=36`, `min_byte_lag=24`.
    - `crisp_sb_puredp_ptrv5_lag8`: identical with `min_byte_lag=8` to expose short-lag
      ICL 4-shot query arguments (`lag 5..20` bytes) to the store.
    """
    arm_l = str(arm).lower()
    if arm_l == "crisp_sb_puredp_ptrv5_lag24":
        min_lag = 24
    elif arm_l == "crisp_sb_puredp_ptrv5_lag8":
        min_lag = 8
    else:
        raise ValueError(
            f"Unknown Phase R-3 arm `{arm}`: expected "
            "('crisp_sb_puredp_ptrv5_lag24', 'crisp_sb_puredp_ptrv5_lag8')"
        )
    cfg = build_calcite_v7_probe4d_config(
        "crisp_sb_pure_dp_r512",
        tier_name,
        store_max_entries=store_max_entries,
        n_h=n_h,
        smoke=smoke,
    )
    cfg.store_version = "v5"
    cfg.store_lex_dim_per_head = 36
    cfg.store_min_byte_lag = min_lag
    return cfg


def build_calcite_v7_r4_config(
    arm: str = "r4_puredp_ptrv6",
    tier_name: str = "S1_5M",
    *,
    store_max_entries: int | None = 512,
    n_h: int = 4,
    smoke: bool = False,
) -> CalciteV7Config:
    """
    Builds Phase R-4 (`DensePtrV6Store` + optional `2:1` GQA `LocalSWA(W=48)`) configs:
    - `r4_puredp_ptrv6`: ZERO-attention `CrispSB_PureDP_R512` upgraded to `DensePtrV6Store`
      (`+0 B` RAM vs Phase R-3: `212.7 KB` @ 5M, `311.5 KB` @ 25M).
    - `r4_dp_swa48_ptrv6`: `CrispSpaceByte` + `2:1` `4x DP + 2x GQA-SWA(W=48, kv=2)` +
      `BlockAttnRes` + `DensePtrV6Store` (`260.7 KB` @ 5M, `328.7 KB` @ 25M, iso-param,
      `row_aligned=True` 2-bit LUT compatible).
    """
    arm_l = str(arm).lower()
    if arm_l not in ("r4_puredp_ptrv6", "r4_dp_swa48_ptrv6"):
        raise ValueError(
            f"Unknown Phase R-4 arm `{arm}`: expected ('r4_puredp_ptrv6', 'r4_dp_swa48_ptrv6')"
        )
    cfg = build_calcite_v7_probe4d_config(
        "crisp_sb_pure_dp_r512",
        tier_name,
        store_max_entries=store_max_entries,
        n_h=n_h,
        smoke=smoke,
    )
    cfg.store_version = "v6"
    cfg.store_lex_dim_per_head = 36
    cfg.store_min_byte_lag = 24
    if arm_l == "r4_puredp_ptrv6":
        return cfg

    cfg.trunk_mode = "p4d_dp_swa_gqa"
    cfg.n_swa_blocks = 2
    cfg.swa_n_kv_heads = 2
    cfg.window_size = 16 if smoke else 48
    if smoke:
        cfg.d_model = 128
        cfg.n_heads = 4
        cfg.mem_after_swa = (0, 1, 2, 3)
        cfg.swa_after_dp = (1, 3)
        cfg.mem_heads = 4
        cfg.mem_dim = 16
        cfg.d_ff = 192
        cfg.mem_d_ff = 192
    elif tier_name == "S1_5M":
        cfg.d_model = 256
        cfg.n_heads = 4
        cfg.mem_after_swa = (0, 1, 2, 3)
        cfg.swa_after_dp = (1, 3)
        cfg.mem_heads = 4
        cfg.mem_dim = 32
        cfg.d_ff = 608
        cfg.mem_d_ff = 608
    elif tier_name == "S2_25M":
        cfg.d_model = 448
        cfg.n_heads = 8
        cfg.mem_after_swa = (0, 1, 2, 3)
        cfg.swa_after_dp = (1, 3)
        cfg.mem_heads = 8
        cfg.mem_dim = 32
        cfg.d_ff = 1856
        cfg.mem_d_ff = 1856
    elif tier_name == "S3_85M":
        cfg.d_model = 768
        cfg.n_heads = 12
        cfg.mem_after_swa = (0, 1, 2, 3, 4, 5)
        cfg.swa_after_dp = (2, 5)
        cfg.mem_heads = 10
        cfg.mem_dim = 32
        cfg.d_ff = 2944
        cfg.mem_d_ff = 2944
    else:
        raise ValueError(f"Unknown tier `{tier_name}`: expected ('S1_5M', 'S2_25M', 'S3_85M')")
    return cfg
