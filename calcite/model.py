"""
Unified `Calcite` Language Model (`calcite/model.py`).

Unites `Calcite v7-Minimal` (`engram_enabled=False`) and `Calcite-X` (`engram_enabled=True`)
into a single clean post-transformer architecture with ZERO attention layers, ZERO RoPE,
and ZERO BPE tokenizer:
  1. `CrispSpaceByte` (`SpaceByteSSMChunker`, 4-line UTF-8 mask, 0 encoder SSM + 1 decoder SSM).
  2. `PureDP(n_h=4) + KDA + BlockAttnRes` chunk trunk (`O(1)` streaming state).
  3. Optional `ByteChunkEngram` (`calcite/engram.py`, offloadable to Host RAM as INT8).
  4. `DensePtrV6Store` (`Ring512`, detached episodic copy + logit-space miss calibration).

100% strict `state_dict` compatible with all flagship `v7-Minimal` and `Calcite-X` checkpoints.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .chunker import SpaceByteSSMChunker
from .delta_product import GatedDeltaProductLayer
from .dense_ptr import DensePtrV6Store
from .engram import ByteEngramModule, ChunkEngramModule
from .primitives import (
    BlockAttnRes,
    RMSNorm,
    StoreForwardDiagnostics,
    SwiGLU,
    UTF8_VOCAB_SIZE,
    fast_rms_norm,
)

SCALE_TIER_SPECS: dict[str, dict[str, Any]] = {
    "S1_5M": {
        "d_model": 256,
        "n_heads": 4,
        "n_layers": 4,
        "d_ff": 1040,
        "mem_heads": 4,
        "mem_dim": 32,
        "byte_d_ff": 384,
        "spacebyte_d_char": 32,
        "store_max_entries": 512,
        "engram_d_head": 16,
        "base_lr": 1.8e-3,
        "min_lr": 1.0e-4,
        "weight_decay": 0.04,
        "muon_lr_mult": 5.0,
        "default_splits": (32, 32),
    },
    "S2_25M": {
        "d_model": 448,
        "n_heads": 7,
        "n_layers": 6,
        "d_ff": 1920,
        "mem_heads": 6,
        "mem_dim": 32,
        "byte_d_ff": 576,
        "spacebyte_d_char": 48,
        "store_max_entries": 512,
        "engram_d_head": 24,
        "base_lr": 1.2e-3,
        "min_lr": 8.0e-5,
        "weight_decay": 0.04,
        "muon_lr_mult": 5.0,
        "default_splits": (32, 16, 16),
    },
    "S3_85M": {
        "d_model": 768,
        "n_heads": 12,
        "n_layers": 8,
        "d_ff": 3072,
        "mem_heads": 10,
        "mem_dim": 32,
        "byte_d_ff": 960,
        "spacebyte_d_char": 64,
        "store_max_entries": 512,
        "engram_d_head": 24,
        "base_lr": 8.0e-4,
        "min_lr": 6.0e-5,
        "weight_decay": 0.05,
        "muon_lr_mult": 5.0,
        "default_splits": (16, 16, 16, 8, 8),
    },
    "S4_300M": {
        "d_model": 1024,
        "n_heads": 16,
        "n_layers": 16,
        "d_ff": 4096,
        "mem_heads": 16,
        "mem_dim": 32,
        "byte_d_ff": 1280,
        "spacebyte_d_char": 64,
        "store_max_entries": 512,
        "engram_d_head": 32,
        "base_lr": 5.5e-4,
        "min_lr": 4.0e-5,
        "weight_decay": 0.06,
        "muon_lr_mult": 5.0,
        "default_splits": (16, 16, 16, 16),
    },
    "S5_1B": {
        "d_model": 1536,
        "n_heads": 24,
        "n_layers": 24,
        "d_ff": 6144,
        "mem_heads": 24,
        "mem_dim": 32,
        "byte_d_ff": 1920,
        "spacebyte_d_char": 64,
        "store_max_entries": 1024,
        "engram_d_head": 32,
        "base_lr": 3.5e-4,
        "min_lr": 3.0e-5,
        "weight_decay": 0.08,
        "muon_lr_mult": 5.0,
        "default_splits": (8, 8, 8, 8, 8, 8, 8, 8),
    },
}

VALID_SCALE_TIERS: tuple[str, ...] = tuple(SCALE_TIER_SPECS.keys())


@dataclass
class CalciteConfig:
    """Self-contained serializable configuration for `CalciteLM` (v7-Minimal and Calcite-X)."""

    vocab_size: int = UTF8_VOCAB_SIZE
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

    # CrispSpaceByte chunker
    hnet_d_ssm: int = 448
    byte_d_ff: int = 576
    spacebyte_n_ssm_layers: int = 1
    spacebyte_d_char: int = 48
    max_utf8_bytes: int = 10
    pad_token_id: int = 0
    spacebyte_crisp_win8: bool = True

    # Optional Calcite-X static lexical/world memory (INT8 Host-RAM offloadable)
    engram_enabled: bool = False
    engram_d_head: int = 24
    engram_table_scale: float = 2.0

    # Dynamic episodic memory (`DensePtrV6Store Ring512`)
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CalciteConfig":
        """Loads `CalciteConfig`, legacy `CalciteV7Config`, or `CalciteXConfig` dicts cleanly."""
        if "trunk_mode" in d and str(d["trunk_mode"]) != "p4b_pure_dp":
            raise ValueError(
                f"Legacy trunk_mode `{d['trunk_mode']}` is archived; `CalciteLM` supports `p4b_pure_dp`."
            )
        if "chunker_mode" in d and str(d["chunker_mode"]) != "spacebyte":
            raise ValueError(
                f"Legacy chunker_mode `{d['chunker_mode']}` is archived; `CalciteLM` supports `spacebyte`."
            )
        valid = set(cls.__dataclass_fields__.keys())
        kw: dict[str, Any] = {}
        for k, v in d.items():
            if k in valid:
                kw[k] = tuple(v) if isinstance(v, list) else v
        if "n_layers" not in kw and "mem_after_swa" in d:
            kw["n_layers"] = max(1, len(d["mem_after_swa"]))
        if "engram_enabled" not in kw:
            kw["engram_enabled"] = False
        return cls(**kw)


def build_tier_config(
    tier: str = "S2_25M",
    *,
    half_depth: bool = False,
    use_semantic_store: bool | None = None,
    store_max_entries: int | None = None,
    engram_enabled: bool = False,
    engram_d_head: int | None = None,
    engram_table_scale: float = 2.0,
    use_fast_kernels: bool = True,
    smoke: bool = False,
) -> CalciteConfig:
    """Builds a verified tier config (`S1_5M .. S5_1B` or `smoke=True`), with or without Engram."""
    if smoke:
        eff_store = (not half_depth) if use_semantic_store is None else bool(use_semantic_store)
        return CalciteConfig(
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
            engram_enabled=bool(engram_enabled),
            engram_d_head=8,
            engram_table_scale=0.05,
            use_semantic_store=eff_store,
            store_lex_dim_per_head=16,
            store_sem_dim=12,
            store_ptr_dim=16,
            store_payload_len=12,
            store_write_win=16,
            store_query_win=12,
            store_top_k=4,
            store_min_byte_lag=8,
            store_max_entries=(16 if store_max_entries is None else store_max_entries),
            use_fast_kernels=bool(use_fast_kernels),
        )

    t = str(tier).upper()
    if t not in SCALE_TIER_SPECS:
        raise ValueError(f"Unsupported tier `{tier}`: expected one of {VALID_SCALE_TIERS}")
    spec = SCALE_TIER_SPECS[t]
    n_layers = int(spec["n_layers"])
    if half_depth:
        if n_layers < 2 or (n_layers % 2) != 0:
            raise ValueError(f"Tier `{t}` has odd n_layers={n_layers}; cannot halve for G-Stack.")
        n_layers = n_layers // 2
    eff_store = (not half_depth) if use_semantic_store is None else bool(use_semantic_store)
    eff_entries = (
        int(spec["store_max_entries"])
        if store_max_entries is None
        else int(store_max_entries)
    )
    eff_ed = int(spec["engram_d_head"]) if engram_d_head is None else int(engram_d_head)
    return CalciteConfig(
        d_model=int(spec["d_model"]),
        n_heads=int(spec["n_heads"]),
        d_ff=int(spec["d_ff"]),
        n_layers=n_layers,
        mem_heads=int(spec["mem_heads"]),
        mem_dim=int(spec["mem_dim"]),
        n_h=4,
        alpha_rank=24,
        out_gate_rank=24,
        hnet_d_ssm=int(spec["d_model"]),
        byte_d_ff=int(spec["byte_d_ff"]),
        spacebyte_d_char=int(spec["spacebyte_d_char"]),
        engram_enabled=bool(engram_enabled),
        engram_d_head=eff_ed,
        engram_table_scale=float(engram_table_scale),
        use_semantic_store=eff_store,
        store_max_entries=eff_entries,
        use_fast_kernels=bool(use_fast_kernels),
    )


class CalciteLM(nn.Module):
    """
    Unified `Calcite` Language Model (`CrispSpaceByte + PureDP(n_h=4) + BlockAttnRes +
    optional ByteChunkEngram + DensePtrV6Store`).
    """

    def __init__(self, cfg: CalciteConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.trunk_mode = "p4b_pure_dp"
        self.use_fast_kernels = bool(cfg.use_fast_kernels)
        self.n_layers = int(cfg.n_layers)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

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

        # Kept empty so scale activation-checkpointing & compile helpers see a uniform layout.
        self.swa_blocks = nn.ModuleList([])

        modes = [
            "fast_mid" if i == 0 else ("mid_slow" if i == self.n_layers - 1 else "multiband")
            for i in range(self.n_layers)
        ]
        self.dp_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(self.n_layers)])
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
        self.mem_mlp_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(self.n_layers)])
        self.mem_mlps = nn.ModuleList(
            [SwiGLU(cfg.d_model, int(cfg.d_ff)) for _ in range(self.n_layers)]
        )
        self.attnres_mixers = nn.ModuleList(
            [BlockAttnRes(cfg.d_model) for _ in range(2 * self.n_layers)]
        )

        # Optional Calcite-X static Byte + Chunk Conditional Engram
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

        # Dynamic episodic memory (`DensePtrV6Store Ring512`)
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

        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.last_chunk_query_surprise: torch.Tensor | None = None
        self.last_chunk_write_surprise: torch.Tensor | None = None

    def set_fast_kernels(self, enabled: bool) -> None:
        flag = bool(enabled)
        self.use_fast_kernels = flag
        self.cfg.use_fast_kernels = flag
        self.byte_chunker.use_fast_kernels = flag
        for blk in self.byte_chunker.enc_blocks:
            blk.use_fast_kernels = flag
        for blk in self.byte_chunker.dec_blocks:
            blk.use_fast_kernels = flag
        for dp in self.dp_layers:
            dp.use_fast_kernels = flag
        if self.semantic_store is not None:
            self.semantic_store.use_fast_kernels = flag

    def count_params_breakdown(self) -> dict[str, int]:
        seen: set[int] = set()
        total_trainable = 0
        for p in self.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total_trainable += int(p.numel())
        sparse = 0
        if self.byte_engram is not None:
            sparse += self.byte_engram.block.sparse_param_count
        if self.chunk_engram is not None:
            sparse += self.chunk_engram.block.sparse_param_count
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
        gather_pos: torch.Tensor | None,
        valid_chunk: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """
        PureDP + BlockAttnRes chunk trunk with S-Train v2 precomputed `q_eff_t` depth logits
        and optional ChunkEngram injection after layer 0.
        """
        h = z_in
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
                [m.key_norm.weight.to(dt) * m.query.to(dt) for m in self.attnres_mixers],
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
                hist_lg.append(torch.matmul(F.rms_norm(h_new, (ar_d,), None, ar_eps), q_eff_t))

        def _replace_last_ar(h_new: torch.Tensor) -> None:
            hist_ar[-1] = h_new
            if use_fast_ar and q_eff_t is not None:
                hist_lg[-1] = torch.matmul(F.rms_norm(h_new, (ar_d,), None, ar_eps), q_eff_t)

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

        q_surps: list[torch.Tensor] = []
        w_surps: list[torch.Tensor] = []
        for mem_i in range(self.n_layers):
            if mem_i == 1 and self.chunk_engram is not None and gather_pos is not None:
                h = h + self.chunk_engram(h, token_ids, gather_pos, valid_chunk)
                _replace_last_ar(h)

            h = _mix_ar(h)
            dp_out, u_surp, *_ = self.dp_layers[mem_i]._commit_core(
                fast_rms_norm(h, self.dp_norms[mem_i]), h_lex_chunk
            )
            h = h + dp_out
            u_m = u_surp.mean(dim=-1)
            q_surps.append(u_m)
            w_surps.append(u_m)
            _push_ar(h)

            h = _mix_ar(h)
            h = h + self.mem_mlps[mem_i](fast_rms_norm(h, self.mem_mlp_norms[mem_i]))
            _push_ar(h)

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


def grow_gstack_half_to_full(
    sd_half: dict[str, torch.Tensor],
    cfg_full: CalciteConfig,
    *,
    upper_out_scale: float = 0.5,
) -> dict[str, torch.Tensor]:
    """
    Generalized G-Stack depth doubling (`L/2 -> L`, e.g. `3 -> 6` or `4 -> 8`) for `CalciteLM`:
    - Preserves `tok_emb`, `byte_chunker`, `byte_engram`, `chunk_engram`, `norm_f`, `lm_head` 1-to-1.
    - Duplicates trunk layers `0..H-1` into both `0..H-1` and `H..2H-1`, scaling upper residual
      output projections (`out_proj.weight`, `w_down.weight`) by `upper_out_scale` (`0.5`).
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

    ref = CalciteLM(cfg_full).cpu()
    full_sd = {k: v.detach().clone() for k, v in ref.state_dict().items()}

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


def compute_state_cache_kb(
    cfg: CalciteConfig,
    seq_len: int = 32768,
    *,
    dtype_bytes: int = 2,
    int_bytes: int = 8,
    store_entries_override: int | None = None,
) -> float:
    """Exact `O(1)` streaming state footprint in KB for `CalciteLM`."""
    acc_bytes = 8 if int(dtype_bytes) == 8 else 4
    n_mem = max(1, int(cfg.n_layers))

    dp_b = n_mem * (
        cfg.mem_heads * cfg.mem_dim * cfg.mem_dim * acc_bytes
        + 3 * cfg.d_model * dtype_bytes
        + cfg.d_model * acc_bytes
    )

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

    store_b = 0
    if cfg.use_semantic_store:
        if cfg.store_max_entries is not None:
            n_ent = int(cfg.store_max_entries)
        elif store_entries_override is not None:
            n_ent = int(store_entries_override)
        else:
            n_ent = max(1, int((float(seq_len) + 3.6) // 4.6))
        d_lex = 2 * max(8, int(cfg.store_lex_dim_per_head))
        d_sem = max(8, min(30, int(cfg.store_sem_dim)))
        p_len = max(4, int(cfg.store_payload_len))
        w_w = max(4, int(cfg.store_write_win))
        w_q = max(4, int(cfg.store_query_win))
        per_entry = (d_lex + d_sem) * dtype_bytes + p_len * 2 + (2 * acc_bytes + 9)
        fixed_bytes = (w_w + w_q) * d_lex * dtype_bytes + p_len * 2 + n_mem * acc_bytes
        store_b = n_ent * per_entry + fixed_bytes

    engram_b = 0
    if cfg.engram_enabled:
        engram_b = (
            2 * (3 * int(cfg.d_model) * int(dtype_bytes))
            + (4 + max(6, int(cfg.max_utf8_bytes)) + 3) * int(int_bytes)
        )

    return float(dp_b + chunker_b + store_b + engram_b) / 1024.0


def compute_rope_cache_kb(
    d_model: int,
    n_layers: int,
    seq_len: int = 32768,
    *,
    dtype_bytes: int = 2,
) -> float:
    """Reference Transformer KV-cache size in KB (`2 * n_layers * seq_len * d_model * dtype_bytes`)."""
    return float(2 * int(n_layers) * int(seq_len) * int(d_model) * int(dtype_bytes)) / 1024.0


def load_checkpoint(
    ckpt_path: Path | str,
    *,
    device: str = "auto",
    dtype: str = "auto",
    store_max_entries: int | None = None,
    accelerate: bool = True,
    cuda_graph: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """
    Loads ANY `Calcite` checkpoint (`v7-Minimal 2-bit LUT`, `Calcite-X 2-bit+INT8`, or `BF16/FP32`)
    into a ready `CalciteStreamEngine` with automatic CUDA-Graph / AVX-512F acceleration.
    """
    from .kernels.fast_stream import is_minimal_fast_stream_eligible
    from .quant import (
        accelerate_lut_model,
        apply_ternary_qat,
        compute_2bit_lut_footprint,
        compute_hybrid_footprint,
        pack_hybrid_2bit_int8,
        pack_model_2bit_lut,
    )
    from .streaming import CalciteStreamEngine

    src = Path(ckpt_path)
    if not src.is_file():
        raise FileNotFoundError(f"Missing Calcite checkpoint: {src}")

    if device == "auto":
        eff_dev = "cuda" if torch.cuda.is_available() else "cpu"
    elif device in ("cuda", "cpu"):
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via `device='cuda'`, but CUDA is unavailable.")
        eff_dev = device
    else:
        raise ValueError(f"Unsupported device `{device}`: expected 'auto', 'cuda', or 'cpu'.")

    if dtype not in ("auto", "fp32", "bf16"):
        raise ValueError(f"Unsupported dtype `{dtype}`: expected 'auto', 'fp32', or 'bf16'.")

    blob = torch.load(src, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or "cfg" not in blob or "state_dict" not in blob:
        raise ValueError(f"Checkpoint `{src}` is missing required `cfg` / `state_dict` keys.")

    cfg = CalciteConfig.from_dict(blob["cfg"])
    if store_max_entries is not None:
        if int(store_max_entries) < 1:
            raise ValueError(f"`store_max_entries` must be >= 1, got {store_max_entries}.")
        cfg.store_max_entries = int(store_max_entries)
    elif cfg.use_semantic_store and cfg.store_max_entries is None:
        cfg.store_max_entries = 512

    sd_raw = blob["state_dict"]
    sd: dict[str, torch.Tensor] = {}
    for k, v in sd_raw.items():
        ck = k.replace("._orig_mod.", ".")
        if ck.startswith("_orig_mod."):
            ck = ck[len("_orig_mod.") :]
        sd[ck] = v

    is_lut = bool(blob.get("packed_2bit_lut", False))
    is_int8_engram = bool(blob.get("packed_int8_engram", False))

    base = CalciteLM(cfg).cpu().float().eval()
    params_breakdown = base.count_params_breakdown()

    if is_lut:
        base.set_fast_kernels(False)
        apply_ternary_qat(base)
        if is_int8_engram:
            model = pack_hybrid_2bit_int8(base, host_offload_engram=True).eval()
        else:
            model = pack_model_2bit_lut(base).eval()
        model.load_state_dict(sd, strict=True)
        fp_info = (
            compute_hybrid_footprint(model)
            if is_int8_engram
            else compute_2bit_lut_footprint(model)
        )
        model = model.to(eff_dev).eval()
        if accelerate:
            model = accelerate_lut_model(model, backend="auto", fuse_swiglu=True, inplace=True)
        model.set_fast_kernels(bool(accelerate))
        eff_dtype = torch.float32
    else:
        model = base
        model.load_state_dict(sd, strict=True)
        if eff_dev == "cpu":
            eff_dtype = torch.float32
        elif dtype == "bf16" or (dtype == "auto" and torch.cuda.is_bf16_supported()):
            eff_dtype = torch.bfloat16
        else:
            eff_dtype = torch.float32
        model = model.to(device=eff_dev, dtype=eff_dtype).eval()
        model.set_fast_kernels(bool(accelerate))
        fp_info = None

    use_cg = eff_dev == "cuda" and bool(cuda_graph) and bool(accelerate) and (not cfg.engram_enabled)
    engine = CalciteStreamEngine(model, use_cuda_graph=use_cg)

    dev_obj = torch.device(eff_dev)
    probe_state = engine.init_state(batch_size=1, device=dev_obj, dtype=model.tok_emb.weight.dtype)
    fast_eligible = is_minimal_fast_stream_eligible(model, probe_state, device_type=eff_dev)
    dtype_bytes = 2 if model.tok_emb.weight.dtype == torch.bfloat16 else 4

    info: dict[str, Any] = {
        "ckpt_path": str(src),
        "ckpt_bytes": int(src.stat().st_size),
        "device": eff_dev,
        "dtype": str(eff_dtype).replace("torch.", ""),
        "packed_2bit_lut": is_lut,
        "packed_int8_engram": is_int8_engram,
        "engram_enabled": bool(cfg.engram_enabled),
        "accelerated": bool(accelerate),
        "cuda_graph": use_cg,
        "fast_stream_eligible": bool(fast_eligible),
        "d_model": int(cfg.d_model),
        "n_layers": int(cfg.n_layers),
        "params": params_breakdown,
        "n_params": int(params_breakdown["total_params"]),
        "store_max_entries": int(cfg.store_max_entries) if cfg.store_max_entries is not None else None,
        "state_ram_kb": round(probe_state.memory_bytes() / 1024.0, 2),
        "formula_32k_kb": round(
            float(compute_state_cache_kb(cfg, 32768, dtype_bytes=dtype_bytes)), 2
        ),
        "footprint": fp_info,
        "ckpt_meta": blob.get("meta") or {},
    }
    return engine, info
