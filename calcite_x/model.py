"""
Calcite-X Core Model (`calcite_x/model.py`).

Production post-transformer architecture uniting the verified Phase R-W `Calcite v7-Minimal`
trunk with the Phase X `ByteChunkEngram` breakthrough:
  1. `CrispSpaceByte` (`SpaceByteSSMChunker`, `0` encoder SSM + `1` decoder SSM, `0.00%` mid-UTF8).
  2. `PureDP(n_h=4) + KDA + BlockAttnRes` chunk trunk (`0` attention, `0` RoPE, `O(1)` RAM).
  3. `ByteChunkEngram` (`calcite_x/engram.py`): deterministic `O(1)` static lexical/world
     memory offloadable to Host RAM as lossless per-row INT8 (`0.0 MB` GPU VRAM at inference).
  4. `DensePtrV6Store` (`Ring512`, untouched `calcite_v7/dense_ptr.py`): dynamic episodic
     in-context memory with decoupled logit-space miss calibration.

Zero-diff compatible with `scripts/scale_v7/checkpointing.py` (`enable_v7_activation_checkpointing`,
`compile_v7_for_scale`) and `scripts/phase_r/compile_v7.py` (`compile_v7_modules`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.model import StoreForwardDiagnostics
from calcite_v5.norm import V5RMSNorm
from calcite_v7.delta_product import GatedDeltaProductLayer
from calcite_v7.dense_ptr import DensePtrV6Store
from calcite_v7.model import CalciteV7Config, compute_v7_state_cache_kb
from calcite_v7.recurrent import BlockAttnRes, fast_rms_norm
from calcite_v7.spacebyte_chunker import SpaceByteSSMChunker
from simvq_split.baselines import SwiGLU

from .engram import ByteEngramModule, ChunkEngramModule


@dataclass
class CalciteXConfig:
    """Self-contained serializable configuration for `CalciteXLM`."""

    vocab_size: int = 259
    d_model: int = 448
    n_heads: int = 7
    d_ff: int = 1920
    n_layers: int = 6
    mem_heads: int = 6
    mem_dim: int = 32
    n_h: int = 4
    alpha_rank: int = 24
    out_gate_rank: int = 24
    dp_block_size: int = 8
    hnet_d_ssm: int = 448
    byte_d_ff: int = 576
    spacebyte_n_ssm_layers: int = 1
    spacebyte_d_char: int = 48
    max_utf8_bytes: int = 10
    pad_token_id: int = 0
    spacebyte_crisp_win8: bool = True

    # Phase X Breakthrough: Native Byte + Chunk Conditional Engram
    engram_enabled: bool = True
    engram_d_head: int = 24
    engram_table_scale: float = 2.0

    # Dynamic Episodic Memory: DensePtrV6Store Ring512 (exact Calcite v7 R4 defaults)
    use_semantic_store: bool = True
    store_lex_dim_per_head: int = 36
    store_sem_dim: int = 20
    store_ptr_dim: int = 24
    store_payload_len: int = 20
    store_write_win: int = 64
    store_query_win: int = 40
    store_top_k: int = 4
    store_min_byte_lag: int = 24
    store_max_entries: int | None = 512

    use_fast_kernels: bool = True

    def to_v7_compat_config(self) -> CalciteV7Config:
        """Converts to a `CalciteV7Config` for state-RAM & cache accounting helpers."""
        return CalciteV7Config(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            mem_d_ff=self.d_ff,
            trunk_mode="p4b_pure_dp",
            n_swa_blocks=0,
            mem_after_swa=tuple(range(self.n_layers)),
            mem_heads=self.mem_heads,
            mem_dim=self.mem_dim,
            n_h=self.n_h,
            alpha_rank=self.alpha_rank,
            out_gate_rank=self.out_gate_rank,
            dp_block_size=self.dp_block_size,
            hnet_d_ssm=self.hnet_d_ssm,
            byte_d_ff=self.byte_d_ff,
            chunker_mode="spacebyte",
            spacebyte_n_ssm_layers=self.spacebyte_n_ssm_layers,
            spacebyte_d_char=self.spacebyte_d_char,
            spacebyte_crisp_win8=self.spacebyte_crisp_win8,
            max_utf8_bytes=self.max_utf8_bytes,
            pad_token_id=self.pad_token_id,
            use_semantic_store=self.use_semantic_store,
            store_version="v6",
            store_lex_dim_per_head=self.store_lex_dim_per_head,
            store_sem_dim=self.store_sem_dim,
            store_ptr_dim=self.store_ptr_dim,
            store_payload_len=self.store_payload_len,
            store_write_win=self.store_write_win,
            store_query_win=self.store_query_win,
            store_top_k=self.store_top_k,
            store_min_byte_lag=self.store_min_byte_lag,
            store_max_entries=self.store_max_entries,
            use_fast_kernels=self.use_fast_kernels,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CalciteXConfig":
        valid = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in d.items() if k in valid})


def build_calcite_x_tier_config(
    tier: str = "S2_25M",
    *,
    half_depth: bool = False,
    use_semantic_store: bool = True,
    engram_enabled: bool = True,
    engram_d_head: int = 24,
    engram_table_scale: float = 2.0,
    store_max_entries: int | None = 512,
    use_fast_kernels: bool = True,
    smoke: bool = False,
) -> CalciteXConfig:
    if smoke:
        return CalciteXConfig(
            d_model=128,
            n_heads=2,
            d_ff=256,
            n_layers=(2 if half_depth else 4),
            mem_heads=2,
            mem_dim=16,
            n_h=2,
            alpha_rank=16,
            out_gate_rank=16,
            hnet_d_ssm=128,
            byte_d_ff=128,
            spacebyte_d_char=16,
            engram_enabled=engram_enabled,
            engram_d_head=8,
            engram_table_scale=0.05,
            use_semantic_store=use_semantic_store,
            store_lex_dim_per_head=16,
            store_sem_dim=12,
            store_ptr_dim=16,
            store_payload_len=12,
            store_write_win=16,
            store_query_win=12,
            store_top_k=4,
            store_min_byte_lag=8,
            store_max_entries=(16 if store_max_entries is not None else None),
            use_fast_kernels=use_fast_kernels,
        )

    t = str(tier).upper()
    if t == "S1_5M":
        return CalciteXConfig(
            d_model=256,
            n_heads=4,
            d_ff=1040,
            n_layers=(2 if half_depth else 4),
            mem_heads=4,
            mem_dim=32,
            n_h=4,
            alpha_rank=24,
            out_gate_rank=24,
            hnet_d_ssm=256,
            byte_d_ff=384,
            spacebyte_d_char=32,
            engram_enabled=engram_enabled,
            engram_d_head=min(16, int(engram_d_head)),
            engram_table_scale=float(engram_table_scale),
            use_semantic_store=use_semantic_store,
            store_max_entries=store_max_entries,
            use_fast_kernels=use_fast_kernels,
        )
    if t == "S2_25M":
        return CalciteXConfig(
            d_model=448,
            n_heads=7,
            d_ff=1920,
            n_layers=(3 if half_depth else 6),
            mem_heads=6,
            mem_dim=32,
            n_h=4,
            alpha_rank=24,
            out_gate_rank=24,
            hnet_d_ssm=448,
            byte_d_ff=576,
            spacebyte_d_char=48,
            engram_enabled=engram_enabled,
            engram_d_head=int(engram_d_head),
            engram_table_scale=float(engram_table_scale),
            use_semantic_store=use_semantic_store,
            store_max_entries=store_max_entries,
            use_fast_kernels=use_fast_kernels,
        )
    if t == "S3_85M":
        return CalciteXConfig(
            d_model=768,
            n_heads=12,
            d_ff=3072,
            n_layers=(4 if half_depth else 8),
            mem_heads=10,
            mem_dim=32,
            n_h=4,
            alpha_rank=24,
            out_gate_rank=24,
            hnet_d_ssm=768,
            byte_d_ff=960,
            spacebyte_d_char=64,
            engram_enabled=engram_enabled,
            engram_d_head=int(engram_d_head),
            engram_table_scale=float(engram_table_scale),
            use_semantic_store=use_semantic_store,
            store_max_entries=store_max_entries,
            use_fast_kernels=use_fast_kernels,
        )
    raise ValueError(f"Unsupported Calcite-X tier `{tier}`: expected S1_5M, S2_25M, or S3_85M")


class CalciteXLM(nn.Module):
    """
    `Calcite-X` Language Model (`CrispSpaceByte + PureDP(n_h=4) + BlockAttnRes +
    ByteChunkEngram + DensePtrV6Store`).

    Attribute layout (`swa_blocks`, `dp_layers`, `mem_mlps`, `attnres_mixers`, `byte_chunker`,
    `semantic_store`) is 100% compatible with `compile_v7_for_scale` & `enable_v7_activation_checkpointing`.
    """

    def __init__(self, cfg: CalciteXConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.trunk_mode = "p4b_pure_dp"
        self.n_layers = int(cfg.n_layers)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_token_id)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[cfg.pad_token_id].zero_()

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

        # Empty ModuleLists preserve API parity with `compile_v7_for_scale` / `checkpointing.py`
        self.swa_blocks = nn.ModuleList([])
        self.bea_blocks = nn.ModuleList([])

        modes = [
            "fast_mid" if i == 0 else ("mid_slow" if i == self.n_layers - 1 else "multiband")
            for i in range(self.n_layers)
        ]
        self.dp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(self.n_layers)])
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
                for i in range(self.n_layers)
            ]
        )
        self.mem_mlp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(self.n_layers)])
        self.mem_mlps = nn.ModuleList(
            [SwiGLU(cfg.d_model, int(cfg.d_ff)) for _ in range(self.n_layers)]
        )
        self.attnres_mixers = nn.ModuleList(
            [BlockAttnRes(cfg.d_model) for _ in range(2 * self.n_layers)]
        )

        # Phase X Breakthrough: Native Byte + Chunk Conditional Engram
        self.byte_engram: ByteEngramModule | None = None
        self.chunk_engram: ChunkEngramModule | None = None
        if cfg.engram_enabled:
            self.byte_engram = ByteEngramModule(
                cfg.d_model,
                d_head=cfg.engram_d_head,
                table_scale=cfg.engram_table_scale,
            )
            self.chunk_engram = ChunkEngramModule(
                cfg.d_model,
                d_head=cfg.engram_d_head,
                max_span=cfg.max_utf8_bytes,
                table_scale=cfg.engram_table_scale,
            )

        # Dynamic Episodic Memory: DensePtrV6Store Ring512 (exact Calcite v7 R4 signature)
        self.semantic_store: DensePtrV6Store | None = (
            DensePtrV6Store(
                d_model=cfg.d_model,
                vocab_size=cfg.vocab_size,
                n_surp_layers=max(1, self.n_layers),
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
            if cfg.use_semantic_store
            else None
        )

        self.norm_f = V5RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.last_chunk_query_surprise: torch.Tensor | None = None
        self.last_chunk_write_surprise: torch.Tensor | None = None

    def set_fast_kernels(self, enabled: bool) -> None:
        flag = bool(enabled)
        self.cfg.use_fast_kernels = flag
        self.byte_chunker.use_fast_kernels = flag
        for dp in self.dp_layers:
            dp.use_fast_kernels = flag
        if self.semantic_store is not None:
            self.semantic_store.use_fast_kernels = flag

    def count_params_breakdown(self) -> dict[str, int]:
        total_trainable = int(sum(p.numel() for p in self.parameters()))
        sparse = 0
        if self.byte_engram is not None:
            sparse += self.byte_engram.block.sparse_param_count
        if self.chunk_engram is not None:
            sparse += self.chunk_engram.block.sparse_param_count
        # When tables are packed as INT8 buffers, they are no longer in `.parameters()`
        engram_in_params = 0
        for mod in (self.byte_engram, self.chunk_engram):
            if mod is not None:
                for t in mod.block.engram_emb_tables:
                    if isinstance(t, nn.Embedding):
                        engram_in_params += int(t.weight.numel())
        active_dense = total_trainable - engram_in_params
        return {
            "total_params": active_dense + sparse,
            "active_dense_params": active_dense,
            "sparse_engram_params": sparse,
        }

    def get_sparsity_loss(self) -> torch.Tensor:
        if (
            self.semantic_store is not None
            and getattr(self.semantic_store, "last_sparsity_loss", None) is not None
        ):
            return self.semantic_store.last_sparsity_loss
        return self.tok_emb.weight.new_zeros((), dtype=torch.float32)

    def _lm_head_from_byte(self, h_byte: torch.Tensor) -> torch.Tensor:
        return self.lm_head(fast_rms_norm(h_byte, self.norm_f))

    def _forward_p4b_core(
        self,
        z_in: torch.Tensor,
        h_lex_chunk: torch.Tensor,
        token_ids: torch.Tensor,
        gather_pos: torch.Tensor,
        valid_chunk: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """
        PureDP + BlockAttnRes chunk trunk with ChunkEngram injected cleanly after layer 0
        (once `DP_0` has built a contextual chunk query).
        """
        h = z_in
        hist_ar: list[torch.Tensor] = [h]
        ar_idx = 0

        def _mix_ar(h_cur: torch.Tensor) -> torch.Tensor:
            nonlocal ar_idx
            if len(hist_ar) >= 2:
                h_cur = self.attnres_mixers[ar_idx](hist_ar)
                ar_idx += 1
            return h_cur

        q_surps: list[torch.Tensor] = []
        w_surps: list[torch.Tensor] = []
        for mem_i in range(self.n_layers):
            if mem_i == 1 and self.chunk_engram is not None:
                h = h + self.chunk_engram(h, token_ids, gather_pos, valid_chunk)
                hist_ar[-1] = h

            h = _mix_ar(h)
            dp_out, u_surp, *_ = self.dp_layers[mem_i]._commit_core(
                fast_rms_norm(h, self.dp_norms[mem_i]), h_lex_chunk
            )
            h = h + dp_out
            u_m = u_surp.mean(dim=-1)
            q_surps.append(u_m)
            w_surps.append(u_m)
            hist_ar.append(h)

            h = _mix_ar(h)
            h = h + self.mem_mlps[mem_i](fast_rms_norm(h, self.mem_mlp_norms[mem_i]))
            hist_ar.append(h)

        h = _mix_ar(h)
        return h, q_surps, w_surps

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        return_store_diag: bool = False,
        run_store: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, StoreForwardDiagnostics]:
        e_tok = self.tok_emb(token_ids)
        z_in, h_lex_chunk, ctx = self.byte_chunker.encode_to_chunks(e_tok, token_ids)

        h, q_surps, w_surps = self._forward_p4b_core(
            z_in, h_lex_chunk, token_ids, ctx.gather_pos, ctx.valid_chunk
        )

        self.last_chunk_query_surprise = (
            torch.stack(q_surps, dim=0).mean(dim=0) if q_surps else None
        )
        self.last_chunk_write_surprise = (
            torch.stack(w_surps, dim=0).mean(dim=0) if w_surps else None
        )

        dec_pre_raw = self.byte_chunker.decode_pre_mlp(h, ctx)
        engram_byte_res = (
            self.byte_engram(dec_pre_raw, token_ids)
            if self.byte_engram is not None
            else None
        )

        if run_store and self.semantic_store is not None and q_surps and w_surps:
            u_w_stack = torch.stack(w_surps, dim=-1)
            u_q_stack = torch.stack(q_surps, dim=-1)
            store_ctx = self.semantic_store.build_batch_store(h, u_w_stack, u_q_stack, ctx)
            mem_res, copy_probs, c_hit, g_copy = self.semantic_store.read_batch(
                dec_pre_raw, store_ctx, ctx, u_q_stack, self.tok_emb.weight
            )
            dec_fused = dec_pre_raw + mem_res
            if engram_byte_res is not None:
                dec_fused = dec_fused + engram_byte_res
            h_byte = self.byte_chunker.decode_post_mlp(dec_fused)
            lm_logits = self._lm_head_from_byte(h_byte)
            miss_logits = self.semantic_store.compute_miss_logits(dec_pre_raw, c_hit, g_copy)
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

        dec_fused = (
            dec_pre_raw + engram_byte_res if engram_byte_res is not None else dec_pre_raw
        )
        h_byte = self.byte_chunker.decode_post_mlp(dec_fused)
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


def grow_calcite_x_gstack_half_to_full(
    sd_half: dict[str, torch.Tensor],
    cfg_full: CalciteXConfig,
    *,
    upper_out_scale: float = 0.5,
) -> dict[str, torch.Tensor]:
    """
    Generalized G-Stack depth doubling (`L/2 -> L`, e.g. `3 -> 6` or `4 -> 8`) for `CalciteXLM`:
    - Preserves `tok_emb`, `byte_chunker`, `byte_engram`, `chunk_engram`, `norm_f`, `lm_head` 1-to-1.
    - Duplicates trunk layers `0 .. H-1` into both `0 .. H-1` and `H .. 2H-1`, scaling upper
      residual output projections (`out_proj.weight`, `w_down.weight`) by `upper_out_scale` (`0.5`).
    - Leaves newly activated `semantic_store.*` at clean default initialization.
    """
    full_layers = int(cfg_full.n_layers)
    if full_layers < 2 or (full_layers % 2) != 0:
        raise ValueError(f"G-Stack requires even n_layers >= 2, got {full_layers}")
    half_layers = full_layers // 2

    clean_half: dict[str, torch.Tensor] = {}
    for k, v in sd_half.items():
        ck = k.replace("._orig_mod.", ".")
        if ck.startswith("_orig_mod."):
            ck = ck[len("_orig_mod.") :]
        clean_half[ck] = v.detach().cpu().clone()

    ref = CalciteXLM(cfg_full).cpu()
    full_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}

    # 1. Direct copy for shared modules (tok_emb, byte_chunker, byte_engram, chunk_engram, norm_f, lm_head)
    shared_prefixes = (
        "tok_emb.",
        "byte_chunker.",
        "byte_engram.",
        "chunk_engram.",
        "norm_f.",
        "lm_head.",
    )
    for k, v in clean_half.items():
        if k.startswith(shared_prefixes) and k in full_sd and full_sd[k].shape == v.shape:
            full_sd[k] = v.clone()

    # 2. Duplicate trunk layers 0..H-1 into lower (0..H-1) and upper (H..2H-1)
    layer_prefixes = ("dp_norms.", "dp_layers.", "mem_mlp_norms.", "mem_mlps.")
    for k, v in clean_half.items():
        for pref in layer_prefixes:
            if k.startswith(pref):
                rest = k[len(pref) :]
                idx_s, suffix = rest.split(".", 1)
                src_i = int(idx_s)
                if 0 <= src_i < half_layers:
                    low_k = f"{pref}{src_i}.{suffix}"
                    hi_k = f"{pref}{src_i + half_layers}.{suffix}"
                    if low_k in full_sd:
                        full_sd[low_k] = v.clone()
                    if hi_k in full_sd:
                        t_hi = v.clone()
                        if suffix.endswith("out_proj.weight") or suffix.endswith("w_down.weight"):
                            t_hi = t_hi * float(upper_out_scale)
                        full_sd[hi_k] = t_hi
                break

    # 3. Duplicate BlockAttnRes mixers (2*H -> 4*H)
    for m_i in range(2 * half_layers):
        for leaf in ("query", "key_norm.weight"):
            src_k = f"attnres_mixers.{m_i}.{leaf}"
            if src_k in clean_half:
                low_k = f"attnres_mixers.{m_i}.{leaf}"
                hi_k = f"attnres_mixers.{m_i + 2 * half_layers}.{leaf}"
                if low_k in full_sd:
                    full_sd[low_k] = clean_half[src_k].clone()
                if hi_k in full_sd:
                    full_sd[hi_k] = clean_half[src_k].clone()

    return full_sd


def compute_calcite_x_state_cache_kb(
    cfg: CalciteXConfig,
    seq_len: int = 32768,
    *,
    dtype_bytes: int = 2,
    int_bytes: int = 8,
    store_entries_override: int | None = None,
) -> float:
    """Exact O(1) GPU streaming state footprint in KB for `CalciteXLM`."""
    base_kb = compute_v7_state_cache_kb(
        cfg.to_v7_compat_config(),
        seq_len=seq_len,
        dtype_bytes=dtype_bytes,
        int_bytes=int_bytes,
        store_entries_override=store_entries_override,
    )
    if not cfg.engram_enabled:
        return float(base_kb)
    # ByteEngram: conv_buf (3 * D * dtype_bytes) + byte_ring (4 * int_bytes)
    # ChunkEngram: conv_buf (3 * D * dtype_bytes) + byte_ring (max_span * int_bytes) + 3 * int_bytes
    engram_bytes = (
        2 * (3 * int(cfg.d_model) * int(dtype_bytes))
        + (4 + max(6, int(cfg.max_utf8_bytes)) + 3) * int(int_bytes)
    )
    return float(base_kb + engram_bytes / 1024.0)
