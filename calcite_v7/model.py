"""
Calcite v7 Language Model (`calcite_v7/model.py`, Probe 1: Gated DeltaProduct + KDA).

Single-axis Probe 1 trunk replacing `UnifiedHouseholderWoodburyLayer` with
`GatedDeltaProductLayer` (`n_h in {2, 4}` Householder reflections + KDA channel-wise
decay, -50% linear matrix state RAM) while importing non-ablated modules read-only
from `calcite_v5` (`0`-byte diff on `calcite_v5/`).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from calcite_v5.chunker import CalciteV5Chunker, resolve_dw_dim
from calcite_v5.model import DeepCrossAttentionMix, LocalSWABlock, StoreForwardDiagnostics
from calcite_v5.norm import V5RMSNorm
from calcite_v5.semantic_store import SurpriseGatedSemanticStore
from simvq_split.baselines import SwiGLU

from .delta_product import GatedDeltaProductLayer


@dataclass
class CalciteV7Config:
    vocab_size: int = 259
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 640
    mem_d_ff: int = 416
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
    use_fast_kernels: bool = True


class CalciteV7LM(nn.Module):
    def __init__(self, cfg: CalciteV7Config):
        super().__init__()
        self.cfg = cfg
        self.use_fast_kernels = bool(cfg.use_fast_kernels)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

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

        placement: list[int] = [-1] * cfg.n_swa_blocks
        for mem_i, swa_i in enumerate(cfg.mem_after_swa):
            if swa_i < 0 or swa_i >= cfg.n_swa_blocks:
                raise ValueError(f"mem_after_swa index {swa_i} out of range [0, {cfg.n_swa_blocks})")
            if placement[swa_i] != -1:
                raise ValueError(f"Duplicate mem_after_swa index {swa_i}")
            placement[swa_i] = mem_i
        self._mem_at_swa: tuple[int, ...] = tuple(placement)

        if cfg.use_dca:
            n_dca_stages = cfg.n_swa_blocks + 2 * n_mem
            self.dca_mixers = nn.ModuleList(
                [
                    DeepCrossAttentionMix(cfg.d_model, max_depth=depth)
                    for depth in range(2, n_dca_stages + 2)
                ]
            )
        else:
            self.dca_mixers = None

        if cfg.use_semantic_store:
            self.semantic_store: SurpriseGatedSemanticStore | None = SurpriseGatedSemanticStore(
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

    def get_sparsity_loss(self) -> torch.Tensor:
        if self.semantic_store is not None and self.semantic_store.last_sparsity_loss is not None:
            return self.semantic_store.last_sparsity_loss
        return self.tok_emb.weight.new_zeros((), dtype=torch.float32)

    def set_fast_kernels(self, enabled: bool) -> None:
        flag = bool(enabled)
        self.use_fast_kernels = flag
        self.byte_chunker.use_fast_kernels = flag
        for blk in self.swa_blocks:
            blk.attn.use_fast_kernels = flag
        for dp in self.dp_layers:
            dp.use_fast_kernels = flag

    def forward(
        self, token_ids: torch.Tensor, *, return_store_diag: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, StoreForwardDiagnostics]:
        e_tok = self.tok_emb(token_ids)
        z_in, h_lex_chunk, ctx = self.byte_chunker.encode_to_chunks(e_tok, token_ids)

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

        if self.semantic_store is not None and q_surps and w_surps:
            u_w_stack = torch.stack(w_surps, dim=-1)
            u_q_stack = torch.stack(q_surps, dim=-1)
            store_ctx = self.semantic_store.build_batch_store(h, u_w_stack, u_q_stack, ctx)
            dec_pre = self.byte_chunker.decode_pre_mlp(h, ctx)
            mem_res, copy_probs, c_hit, g_copy = self.semantic_store.read_batch(
                dec_pre, store_ctx, ctx, u_q_stack, self.tok_emb.weight
            )
            h_byte = self.byte_chunker.decode_post_mlp(dec_pre + mem_res)
            lm_logits = self.lm_head(self.norm_f(h_byte))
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
        lm_logits = self.lm_head(self.norm_f(h_byte))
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
    """Exact streaming state footprint in KB for `CalciteV7LM` (trunk + optional semantic store)."""
    acc_bytes = 8 if int(dtype_bytes) == 8 else 4
    local_kv = cfg.n_swa_blocks * 2 * cfg.window_size * cfg.d_model * dtype_bytes
    n_mem = len(cfg.mem_after_swa)
    dp_b = n_mem * (
        cfg.mem_heads * cfg.mem_dim * cfg.mem_dim * acc_bytes
        + 3 * cfg.d_model * dtype_bytes
        + cfg.d_model * acc_bytes
    )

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

    return (local_kv + dp_b + chunker_b + store_b) / 1024.0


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
