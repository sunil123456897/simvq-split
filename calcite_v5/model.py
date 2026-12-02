"""
Calcite v5 Unified Language Model (`calcite_v5/model.py`).

Clean uniform hybrid trunk with ZERO discrete crystal stages, ZERO hash induction caches,
ZERO schedule bypasses (`set_*_active`), and strict 1-phase pure-CE trainability:
  tok_emb -> CalciteV5Chunker.encode -> [LocalSWABlocks + UnifiedHouseholderWoodbury + MemMLP] (+ DCA)
          -> CalciteV5Chunker.decode -> norm_f -> tied lm_head
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import kernels.fast_calcite_swa_chunker as _swa_chunker_mod
from kernels.fast_calcite_swa_chunker import (
    fast_swa_rope_attn_cuda,
    get_cached_rope_cos_sin,
)
from simvq_split.baselines import SwiGLU, apply_rope

from .chunker import CalciteV5Chunker, resolve_dw_dim
from .norm import V5RMSNorm, build_swa_block_masks, sliding_window_sdpa
from .semantic_store import SurpriseGatedSemanticStore
from .unified_memory import UnifiedHouseholderWoodburyLayer


def _swa_cuda_ext_ready() -> bool:
    loader = getattr(_swa_chunker_mod, "_load_swa_chunker_cuda_ext", None)
    return callable(loader) and (loader() is not None)


class LocalSWAAttention(nn.Module):
    """Sliding-Window RoPE Attention with native CUDA kernel + zero-loop SDPA + circular `step()`."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int = 8,
        use_fast_kernels: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.window_size = int(window_size)
        self.use_fast_kernels = bool(use_fast_kernels)

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        m0, mi, bq = build_swa_block_masks(self.window_size)
        self.register_buffer("_swa_mask0", m0, persistent=False)
        self.register_buffer("_swa_mask_inner", mi, persistent=False)
        self._swa_block_q = bq

    def _rope_for_pos(
        self, pos: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_tab, sin_tab = get_cached_rope_cos_sin(
            pos + 1, device, dtype, head_dim=self.head_dim, base=10000.0
        )
        return cos_tab[pos : pos + 1].view(1, 1, -1), sin_tab[pos : pos + 1].view(1, 1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)
        qkv_5d = qkv.view(B, T, 3, self.n_heads, self.head_dim)
        cos_tab, sin_tab = get_cached_rope_cos_sin(
            T, qkv_5d.device, qkv_5d.dtype, head_dim=self.head_dim, base=10000.0
        )
        if (
            self.use_fast_kernels
            and qkv_5d.is_cuda
            and self.head_dim in (32, 64)
            and 1 <= self.window_size <= 32
            and _swa_cuda_ext_ready()
        ):
            y = fast_swa_rope_attn_cuda(qkv_5d, cos_tab, sin_tab, self.window_size)
            return self.out_proj(y.view(B, T, C))

        q = qkv_5d[:, :, 0].transpose(1, 2)
        k = qkv_5d[:, :, 1].transpose(1, 2)
        v = qkv_5d[:, :, 2].transpose(1, 2)
        cos = cos_tab.view(1, 1, T, -1)
        sin = sin_tab.view(1, 1, T, -1)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        y = sliding_window_sdpa(
            q,
            k,
            v,
            self.window_size,
            self._swa_mask0,
            self._swa_mask_inner,
            self._swa_block_q,
        )
        return self.out_proj(y.transpose(1, 2).contiguous().view(B, T, C))

    @torch.no_grad()
    def prefill_with_state(
        self,
        x: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M, C = x.shape
        if B != 1:
            raise ValueError(f"LocalSWAAttention.prefill_with_state requires B == 1, got B={B}")
        W = self.window_size
        H = self.n_heads
        Dh = self.head_dim
        dev = x.device
        qkv_5d = self.qkv(x).view(1, M, 3, H, Dh)
        cos_tab, sin_tab = get_cached_rope_cos_sin(M, dev, qkv_5d.dtype, head_dim=Dh, base=10000.0)
        t_start = max(0, M - W)

        if (
            self.use_fast_kernels
            and qkv_5d.is_cuda
            and Dh in (32, 64)
            and 1 <= W <= 32
            and _swa_cuda_ext_ready()
        ):
            y = fast_swa_rope_attn_cuda(qkv_5d, cos_tab, sin_tab, W).view(1, M, C)
            n_keep = M - t_start
            k_tail = apply_rope(
                qkv_5d[:, t_start:, 1],
                cos_tab[t_start:M].view(1, n_keep, 1, -1),
                sin_tab[t_start:M].view(1, n_keep, 1, -1),
            )
            v_tail = qkv_5d[:, t_start:, 2]
        else:
            q = qkv_5d[:, :, 0].transpose(1, 2)
            k = qkv_5d[:, :, 1].transpose(1, 2)
            v = qkv_5d[:, :, 2].transpose(1, 2)
            cos = cos_tab.view(1, 1, M, -1)
            sin = sin_tab.view(1, 1, M, -1)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            y = sliding_window_sdpa(
                q,
                k,
                v,
                W,
                self._swa_mask0,
                self._swa_mask_inner,
                self._swa_block_q,
            ).transpose(1, 2).contiguous().view(1, M, C)
            k_tail = k[:, :, t_start:].transpose(1, 2)
            v_tail = v[:, :, t_start:].transpose(1, 2)

        slots = torch.arange(t_start, M, device=dev, dtype=torch.long) % W
        k_ring.zero_()
        v_ring.zero_()
        k_ring[:, slots] = k_tail
        v_ring[:, slots] = v_tail
        return self.out_proj(y), k_ring, v_ring

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C = x_t.shape
        W = self.window_size
        qkv = self.qkv(x_t).view(B, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        cos, sin = self._rope_for_pos(pos, x_t.device, qkv.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        slot = pos % W
        k_ring[:, slot] = k
        v_ring[:, slot] = v
        k_use = k_ring[:, : pos + 1] if pos < W else k_ring
        v_use = v_ring[:, : pos + 1] if pos < W else v_ring

        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(q.float().unsqueeze(2), k_use.float().permute(0, 2, 3, 1)) * scale
        probs = F.softmax(scores, dim=-1).to(qkv.dtype)
        y = torch.matmul(probs, v_use.permute(0, 2, 1, 3)).reshape(B, C)
        return self.out_proj(y), k_ring, v_ring


class LocalSWABlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        window_size: int = 8,
        use_fast_kernels: bool = True,
    ):
        super().__init__()
        self.norm1 = V5RMSNorm(d_model)
        self.attn = LocalSWAAttention(
            d_model, n_heads, window_size=window_size, use_fast_kernels=use_fast_kernels
        )
        self.norm2 = V5RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, k_ring, v_ring = self.attn.step(self.norm1(x_t), k_ring, v_ring, pos)
        x_t = x_t + attn_out
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t, k_ring, v_ring

    @torch.no_grad()
    def prefill_with_state(
        self,
        x: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, k_ring, v_ring = self.attn.prefill_with_state(self.norm1(x), k_ring, v_ring)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, k_ring, v_ring


class DeepCrossAttentionMix(nn.Module):
    """Input-dependent DeepCrossAttention depth routing (+0 persistent streaming RAM)."""

    def __init__(self, d_model: int, max_depth: int):
        super().__init__()
        self.d_model = int(d_model)
        self.max_depth = int(max(1, max_depth))
        self.norm = V5RMSNorm(self.d_model)
        self.w_dyn = nn.Parameter(torch.randn(self.max_depth, self.d_model, dtype=torch.float32) * 1e-3)
        b_init = torch.full((self.max_depth,), -2.0, dtype=torch.float32)
        b_init[-1] = 4.0
        self.b_stat = nn.Parameter(b_init)

    def forward(self, h_cur: torch.Tensor, hist: list[torch.Tensor]) -> torch.Tensor:
        L = len(hist)
        if L <= 1:
            return h_cur
        if L > self.max_depth:
            raise ValueError(f"DeepCrossAttentionMix received len(hist)={L} > max_depth={self.max_depth}")
        v = torch.stack(hist, dim=-2)
        with torch.amp.autocast(h_cur.device.type, enabled=False):
            logits = F.linear(self.norm(h_cur).float(), self.w_dyn[:L].float(), self.b_stat[:L].float())
            alpha = F.softmax(logits, dim=-1).to(v.dtype)
        return (v * alpha.unsqueeze(-1)).sum(dim=-2)


@dataclass
class StoreForwardDiagnostics:
    """Detached per-forward SemanticStore telemetry for inspection & debugging."""

    g_copy: torch.Tensor
    c_hit: torch.Tensor
    miss_logits: torch.Tensor
    lm_logits: torch.Tensor
    write_rate_hard: float
    write_rate_soft: float
    valid_chunks_mean: float


@dataclass
class CalciteV5Config:
    vocab_size: int = 259
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 672
    mem_d_ff: int = 416
    n_swa_blocks: int = 4
    mem_after_swa: tuple[int, ...] = (1, 2)
    window_size: int = 8
    mem_heads: int = 5
    mem_dim: int = 32
    ridge_lambda: float = 0.04
    use_kalman_precond: bool = True
    uhw_block_size: int = 16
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


class CalciteV5LM(nn.Module):
    def __init__(self, cfg: CalciteV5Config):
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
        modes = ["fast_mid" if i == 0 else ("mid_slow" if i == n_mem - 1 else "multiband") for i in range(n_mem)]
        self.uhw_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
        self.uhw_layers = nn.ModuleList(
            [
                UnifiedHouseholderWoodburyLayer(
                    d_model=cfg.d_model,
                    mem_heads=cfg.mem_heads,
                    mem_dim=cfg.mem_dim,
                    ridge_lambda=cfg.ridge_lambda,
                    timescale_mode=modes[i],
                    use_kalman_precond=cfg.use_kalman_precond,
                    block_size=cfg.uhw_block_size,
                    use_fast_kernels=cfg.use_fast_kernels,
                )
                for i in range(n_mem)
            ]
        )
        self.mem_mlp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(n_mem)])
        self.mem_mlps = nn.ModuleList([SwiGLU(cfg.d_model, int(cfg.mem_d_ff)) for _ in range(n_mem)])

        # Precompute static placement tuple indexed by SWA block index (`0..n_swa_blocks-1`)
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
                [DeepCrossAttentionMix(cfg.d_model, max_depth=depth) for depth in range(2, n_dca_stages + 2)]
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
        for u in self.uhw_layers:
            u.use_fast_kernels = flag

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
                h = h + self.uhw_layers[mem_i](self.uhw_norms[mem_i](h), h_lex=h_lex_chunk)
                if use_dca:
                    hist.append(h)
                h = _mix(h)
                h = h + self.mem_mlps[mem_i](self.mem_mlp_norms[mem_i](h))
                if use_dca:
                    hist.append(h)

        h = _mix(h)

        q_surps = [u.last_query_surprise.mean(dim=-1) for u in self.uhw_layers if u.last_query_surprise is not None]
        w_surps = [u.last_write_surprise.mean(dim=-1) for u in self.uhw_layers if u.last_write_surprise is not None]
        self.last_chunk_query_surprise = torch.stack(q_surps, dim=0).mean(dim=0) if q_surps else None
        self.last_chunk_write_surprise = torch.stack(w_surps, dim=0).mean(dim=0) if w_surps else None

        if self.semantic_store is not None and q_surps and w_surps:
            u_w_stack = torch.stack(w_surps, dim=-1)  # (B, M, n_mem)
            u_q_stack = torch.stack(q_surps, dim=-1)  # (B, M, n_mem)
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


def compute_v5_state_cache_kb(
    cfg: CalciteV5Config,
    seq_len: int = 32768,
    *,
    dtype_bytes: int = 2,
    int_bytes: int = 8,
    write_rate: float = 0.05,
    store_entries_override: int | None = None,
) -> float:
    """Exact streaming state footprint in KB for `CalciteV5LM` (trunk + optional semantic store)."""
    local_kv = cfg.n_swa_blocks * 2 * cfg.window_size * cfg.d_model * dtype_bytes
    n_mem = len(cfg.mem_after_swa)
    uhw_b = n_mem * (
        cfg.mem_heads * 2 * cfg.mem_dim * cfg.mem_dim * 4
        + 3 * cfg.d_model * dtype_bytes
        + cfg.d_model * 4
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
            n_ent = max(1, int((float(seq_len) + cfg.target_chunk_bytes - 1.0) // cfg.target_chunk_bytes))
        n_surp = max(1, n_mem)
        d_lex = 2 * max(8, int(cfg.store_lex_dim_per_head))
        d_sem = max(8, min(30, int(cfg.store_sem_dim)))
        p_len = max(4, int(cfg.store_payload_len))
        w_w = max(4, int(cfg.store_write_win))
        w_q = max(4, int(cfg.store_query_win))
        per_entry = (d_lex + d_sem) * dtype_bytes + p_len * 2 + 17
        fixed_bytes = (w_w + w_q) * d_lex * dtype_bytes + p_len * 2 + n_surp * 4
        store_b = n_ent * per_entry + fixed_bytes

    return (local_kv + uhw_b + chunker_b + store_b) / 1024.0


def build_calcite_v5_tier_config(
    tier_name: str = "S1_5M",
    *,
    smoke: bool = False,
    use_semantic_store: bool = True,
    store_max_entries: int | None = None,
) -> CalciteV5Config:
    """Builds parameter-matched `CalciteV5Config` for `S1_5M`, `S2_25M`, or `S3_85M`."""
    specs = {
        # (d_model, n_heads, d_ff, mem_d_ff, n_swa, mem_after, mem_heads, mem_dim, b_dim, b_dff)
        "S1_5M": (256, 4, 640 if use_semantic_store else 672, 416, 4, (1, 2), 5, 32, 32, 256),
        "S2_25M": (448, 7, 1152, 896, 6, (1, 3, 4), 8, 32, 48, 448),
        "S3_85M": (768, 12, 2048, 1536, 8, (2, 4, 6), 10, 48, 64, 768),
    }
    if tier_name not in specs:
        raise ValueError(f"Unknown tier `{tier_name}`: expected {tuple(specs.keys())}")
    d_model, n_heads, d_ff, mem_dff, n_swa, mem_after, m_heads, m_dim, b_dim, b_dff = specs[tier_name]
    if smoke:
        d_model, n_heads, d_ff, mem_dff, b_dim, b_dff = 128, 2, 256, 224, 16, 128
        m_heads, m_dim = 4, 16
    return CalciteV5Config(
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
        ridge_lambda=0.04,
        use_kalman_precond=True,
        uhw_block_size=16,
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
        store_latent_dim=64 if tier_name == "S1_5M" else (96 if tier_name == "S2_25M" else 128),
        store_max_entries=store_max_entries,
        use_fast_kernels=True,
    )
