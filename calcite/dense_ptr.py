"""
Calcite v6-DensePtr: 100% Chunk-Retention Surprise-Evicted Semantic Pointer Bank
(`calcite_v5/semantic_store.py`).

Combines the proven halves discovered across v5.6..v5.9 & v6-MLA:
- Zero binary STE write gate and zero dropped facts: retains 100% of valid chunks in
  unbounded mode and uses deterministic Surprise-Gated `O(1)` Eviction when `max_entries`
  is bounded, preserving `< 5e-6` FP64 batch vs split `prefill + step` parity.
- Strict trunk isolation (`h.detach()`, `dec_pre.detach()`, `h_byte.detach()`, zero
  `mem_res` injection) and 100% AdamW parameter shapes (`min(shape) < 32`) so `Muon`
  cannot explode store norms or degrade `UHW` `S_5` grokking / `OW6` Emoji BPB.
- Learnable byte-salience JL 3-gram/4-gram lexical keys (`W_w=64, W_q=40`) + semantic chunk
  keys (`d_sem=20`) + continuous bounded slot prior `b_slot` + statistical-mechanics null
  sink (`s_null`) + decoupled match-gated relative recency for `Overwrite`.
- Compact `P=20` int16 raw token payload bank with causal local Conv1d payload-pointer keys
  computed on the fly in streaming (`0` persistent `ptr_k` RAM) + 1/2/3-byte continuation
  lock-on + exact log-space `fuse_logits`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import ChunkContext, V5RMSNorm, fast_rms_norm


@torch.jit.script
def _compute_surprise_eviction_lifetime_jit(
    u_score: torch.Tensor,
    valid: torch.Tensor,
    max_entries: int,
) -> torch.Tensor:
    """
    Computes exact causal eviction chunk index `evict_at[b, m]` for fixed-capacity `max_entries`.
    A valid chunk written at `m` remains visible for `cur_c` iff `evict_at[b, m] > cur_c`.
    """
    B, M = u_score.shape
    evict_at = torch.full((B, M), M + 1, device=u_score.device, dtype=torch.long)
    cap = max(1, int(max_entries))
    for b in range(B):
        slot_u = torch.zeros((cap,), device=u_score.device, dtype=u_score.dtype)
        slot_m = torch.zeros((cap,), device=u_score.device, dtype=torch.long)
        n_fill = 0
        for m in range(M):
            if not bool(valid[b, m].item()):
                evict_at[b, m] = m
                continue
            um = u_score[b, m]
            if n_fill < cap:
                slot_u[n_fill] = um
                slot_m[n_fill] = m
                n_fill += 1
            else:
                min_u = slot_u.min()
                is_min = slot_u <= (min_u + 1e-12)
                tie_m = torch.where(is_min, slot_m, torch.full_like(slot_m, M + 2))
                vic = int(torch.argmin(tie_m).item())
                old_m = int(slot_m[vic].item())
                evict_at[b, old_m] = m
                slot_u[vic] = um
                slot_m[vic] = m
    return evict_at


@torch.jit.script
def _compute_final_eviction_slots_b1_jit(
    u_score_1d: torch.Tensor,
    valid_1d: torch.Tensor,
    max_entries: int,
) -> tuple[torch.Tensor, int]:
    """Computes final physical slot chunk indices `[0..n_fill-1]` matching `write_chunk_step`."""
    M = u_score_1d.size(0)
    cap = max(1, int(max_entries))
    slot_u = torch.zeros((cap,), device=u_score_1d.device, dtype=u_score_1d.dtype)
    slot_m = torch.full((cap,), -1, device=u_score_1d.device, dtype=torch.long)
    n_fill = 0
    for m in range(M):
        if not bool(valid_1d[m].item()):
            continue
        um = u_score_1d[m]
        if n_fill < cap:
            slot_u[n_fill] = um
            slot_m[n_fill] = m
            n_fill += 1
        else:
            min_u = slot_u.min()
            is_min = slot_u <= (min_u + 1e-12)
            tie_m = torch.where(is_min, slot_m, torch.full_like(slot_m, M + 2))
            vic = int(torch.argmin(tie_m).item())
            slot_u[vic] = um
            slot_m[vic] = m
    return slot_m, n_fill


@dataclass
class SemanticStoreBatchCtx:
    k_lex: torch.Tensor            # (B, M, d_lex) model dtype
    k_sem: torch.Tensor            # (B, M, sem_dim) model dtype
    payload_tok: torch.Tensor      # (B, M, P) int16
    ptr_k_all: torch.Tensor        # (B, M, P, ptr_dim) acc_dt
    b_slot: torch.Tensor           # (B, M) acc_dt
    evict_score: torch.Tensor      # (B, M) acc_dt
    write_byte_pos: torch.Tensor   # (B, M) int64
    write_chunk_pos: torch.Tensor  # (B, M) int64
    valid_chunk: torch.Tensor      # (B, M) bool
    evict_at: torch.Tensor | None  # (B, M) int64 when max_entries is set & M > max_entries
    q_lex_all: torch.Tensor        # (B, T, d_lex) acc_dt
    tail_z_w: torch.Tensor         # (B, W_w, d_lex) model dtype
    tail_z_q: torch.Tensor         # (B, W_q, d_lex) model dtype
    tail_tok: torch.Tensor         # (B, P) int16


@dataclass
class SemanticStoreStreamState:
    k_lex: torch.Tensor            # (B, cap, d_lex) model dtype
    k_sem: torch.Tensor            # (B, cap, sem_dim) model dtype
    payload_tok: torch.Tensor      # (B, cap, P) int16
    b_slot: torch.Tensor           # (B, cap) acc_dt
    evict_score: torch.Tensor      # (B, cap) acc_dt
    write_chunk_pos: torch.Tensor  # (B, cap) int32
    write_byte_pos: torch.Tensor   # (B, cap) int32
    valid_slot: torch.Tensor       # (B, cap) bool
    ring_z_w: torch.Tensor         # (B, W_w, d_lex) model dtype
    ring_z_q: torch.Tensor         # (B, W_q, d_lex) model dtype
    ring_tok: torch.Tensor         # (B, P) int16
    last_u_q: torch.Tensor         # (B, n_surp) acc_dt
    z_w_ptr: int = 0
    z_q_ptr: int = 0
    tok_ptr: int = 0
    n_fill: int = 0
    total_writes: int = 0
    byte_pos: int = 0
    chunk_seen: int = 0

    def memory_bytes(self) -> int:
        b = max(1, int(self.ring_tok.size(0)))
        total = 0
        for t in (
            self.k_lex,
            self.k_sem,
            self.payload_tok,
            self.b_slot,
            self.evict_score,
            self.write_chunk_pos,
            self.write_byte_pos,
            self.valid_slot,
            self.ring_z_w,
            self.ring_z_q,
            self.ring_tok,
            self.last_u_q,
        ):
            total += int(t.numel() * t.element_size())
        return total // b


class SurpriseGatedSemanticStore(nn.Module):
    """Dense Chunk Pointer Bank with Surprise-Gated O(1) Eviction & Trunk Isolation."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int = 259,
        n_surp_layers: int = 2,
        lex_dim_per_head: int = 36,
        sem_dim: int = 20,
        ptr_dim: int = 24,
        payload_len: int = 20,
        write_win: int = 64,
        query_win: int = 40,
        top_k: int = 4,
        min_byte_lag: int = 24,
        max_entries: int | None = None,
        hash_buckets: int = 8192,
        **_legacy_kwargs: object,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.n_surp = int(max(1, n_surp_layers))
        self.lex_dim_per_head = int(max(8, lex_dim_per_head))
        self.lex_dim = 2 * self.lex_dim_per_head
        self.sem_dim = int(max(8, min(30, sem_dim)))
        self.ptr_dim = int(max(8, min(30, ptr_dim)))
        self.payload_len = int(max(4, payload_len))
        self.write_win = int(max(4, write_win))
        self.query_win = int(max(4, query_win))
        self.top_k = int(max(1, top_k))
        self.min_byte_lag = int(max(1, min_byte_lag))
        self.max_entries = int(max_entries) if max_entries is not None else None
        self.hash_buckets = int(max(64, hash_buckets))

        # Frozen JL Rademacher tables for exact OOD byte 3-gram & 4-gram sketches
        g = torch.Generator(device="cpu").manual_seed(1337)
        scale_jl = 1.0 / math.sqrt(float(self.lex_dim_per_head))
        r3 = (torch.randint(0, 2, (self.hash_buckets, self.lex_dim_per_head), generator=g, dtype=torch.int8) * 2 - 1).to(
            torch.float32
        ) * scale_jl
        r4 = (torch.randint(0, 2, (self.hash_buckets, self.lex_dim_per_head), generator=g, dtype=torch.int8) * 2 - 1).to(
            torch.float32
        ) * scale_jl
        self.register_buffer("ng_table_3", r3, persistent=True)
        self.register_buffer("ng_table_4", r4, persistent=True)

        # Salience scorers (`min(shape) < 32` -> 100% AdamW)
        self.sal_w_norm = V5RMSNorm(self.d_model)
        self.sal_w_fc1 = nn.Linear(self.d_model, 24)
        self.sal_w_fc2 = nn.Linear(24, 2)
        self.sal_q_norm = V5RMSNorm(self.d_model)
        self.sal_q_fc1 = nn.Linear(self.d_model, 24)
        self.sal_q_fc2 = nn.Linear(24, 2)

        # Semantic chunk key / byte query projections
        self.sem_k_norm = V5RMSNorm(self.d_model)
        self.sem_k_proj = nn.Linear(self.d_model, self.sem_dim, bias=False)
        self.sem_q_norm = V5RMSNorm(self.d_model)
        self.sem_q_proj = nn.Linear(self.d_model, self.sem_dim, bias=False)

        # Continuous bounded slot salience prior `b_slot`
        self.slot_bias_norm = V5RMSNorm(self.d_model)
        self.slot_bias_fc1 = nn.Linear(self.d_model, 24)
        self.slot_bias_fc2 = nn.Linear(24, 1)
        self.surp_bias_proj = nn.Linear(self.n_surp, 1, bias=False)
        self.payload_val_bias = nn.Linear(self.ptr_dim, 1, bias=False)

        # Compact payload byte-pointer encoder (streaming computes it on-the-fly for top-K slots)
        self.ptr_tok_emb = nn.Embedding(self.vocab_size, self.ptr_dim)
        self.ptr_conv1 = nn.Conv1d(self.ptr_dim, self.ptr_dim, kernel_size=5, padding=2)
        self.ptr_conv2 = nn.Conv1d(self.ptr_dim, self.ptr_dim, kernel_size=3, padding=1)
        self.ptr_k_norm = V5RMSNorm(self.ptr_dim)
        self.ptr_q_norm = V5RMSNorm(self.d_model)
        self.ptr_q_proj = nn.Linear(self.d_model, self.ptr_dim, bias=False)

        # Statistical-mechanics null sink & copy mixture gate
        self.null_q_proj = nn.Linear(self.d_model, 1, bias=False)
        self.null_u_proj = nn.Linear(self.n_surp, 1, bias=False)
        self.copy_gate_fc1 = nn.Linear(self.d_model + self.n_surp, 24)
        self.copy_gate_fc2 = nn.Linear(24, 1)

        # Learned scales & retrieval temperatures (`float32`, all 1D/0D -> AdamW)
        self.lex_scale_logit = nn.Parameter(torch.full((2,), 10.0, dtype=torch.float32))
        self.sem_scale_logit = nn.Parameter(torch.tensor(3.0, dtype=torch.float32))
        self.ptr_scale_logit = nn.Parameter(torch.tensor(10.0, dtype=torch.float32))
        self.cont_match_logit = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
        self.null_bias = nn.Parameter(torch.tensor(4.5, dtype=torch.float32))
        self.null_len_logit = nn.Parameter(torch.tensor(0.5413, dtype=torch.float32))
        self.recency_logit = nn.Parameter(torch.tensor(3.98, dtype=torch.float32))

        # Detached logit-space miss calibration head (`min(shape) = 24 < 32` -> 100% AdamW, +0 B RAM)
        self.miss_norm = V5RMSNorm(self.d_model)
        self.miss_fc1 = nn.Linear(self.d_model, 24)
        self.miss_fc2 = nn.Linear(24, self.vocab_size)

        self.last_sparsity_loss: torch.Tensor | None = None
        self._last_write_rate_hard: float = 1.0
        self._last_write_rate_soft: float = 1.0
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in (
            self.sal_w_fc1,
            self.sal_w_fc2,
            self.sal_q_fc1,
            self.sal_q_fc2,
            self.sem_k_proj,
            self.sem_q_proj,
            self.slot_bias_fc1,
            self.slot_bias_fc2,
            self.surp_bias_proj,
            self.payload_val_bias,
            self.ptr_q_proj,
            self.null_u_proj,
            self.copy_gate_fc1,
            self.miss_fc1,
        ):
            nn.init.normal_(mod.weight, std=0.02)
            if getattr(mod, "bias", None) is not None:
                nn.init.zeros_(mod.bias)
        nn.init.normal_(self.ptr_tok_emb.weight, std=0.02)
        nn.init.normal_(self.ptr_conv1.weight, std=0.02)
        nn.init.zeros_(self.ptr_conv1.bias)
        nn.init.normal_(self.ptr_conv2.weight, std=0.02)
        nn.init.zeros_(self.ptr_conv2.bias)
        nn.init.normal_(self.null_q_proj.weight, std=0.01)
        nn.init.normal_(self.copy_gate_fc2.weight, std=0.01)
        nn.init.constant_(self.copy_gate_fc2.bias, -1.5)
        nn.init.normal_(self.miss_fc2.weight, std=1e-3)
        nn.init.zeros_(self.miss_fc2.bias)

    @staticmethod
    def _acc_dtype(t: torch.Tensor) -> torch.dtype:
        return torch.float64 if t.dtype == torch.float64 else torch.float32

    @classmethod
    def _safe_unit(cls, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(cls._acc_dtype(x))
        return xf / xf.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    def _hash_bucket_idx(self, raw: torch.Tensor) -> torch.Tensor:
        hb = self.hash_buckets
        if (hb & (hb - 1)) == 0:
            return raw & (hb - 1)
        return torch.remainder(raw, hb)

    def _ngram_vecs_from_4tok(
        self,
        t0: torch.Tensor,
        t1: torch.Tensor,
        t2: torch.Tensor,
        t3: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v3 = (t0 >= 3) & (t1 >= 3) & (t2 >= 3)
        v4 = v3 & (t3 >= 3)
        h3 = self._hash_bucket_idx(t0 * 1009 + t1 * 263 + t2 * 67 + 17)
        h4 = self._hash_bucket_idx(t0 * 131071 + t1 * 4099 + t2 * 257 + t3 * 31 + 53)
        u3 = F.embedding(h3, self.ng_table_3) * v3.unsqueeze(-1).to(self.ng_table_3.dtype)
        u4 = F.embedding(h4, self.ng_table_4) * v4.unsqueeze(-1).to(self.ng_table_4.dtype)
        return u3.to(out_dtype), u4.to(out_dtype)

    def _ngram_vecs_batch(
        self, token_ids: torch.Tensor, out_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T = token_ids.size(1)
        t_pad = F.pad(token_ids.long(), (3, 0), value=0)
        return self._ngram_vecs_from_4tok(
            t_pad[:, 3 : 3 + T],
            t_pad[:, 2 : 2 + T],
            t_pad[:, 1 : 1 + T],
            t_pad[:, 0:T],
            out_dtype,
        )

    def _encode_payload_keys(
        self, payload_tok: torch.Tensor, *, acc_dt: torch.dtype
    ) -> torch.Tensor:
        lead_shape = payload_tok.shape[:-1]
        P = payload_tok.size(-1)
        flat_n = max(1, payload_tok.numel() // max(1, P))
        if payload_tok.numel() == 0:
            return torch.empty(*lead_shape, P, self.ptr_dim, device=payload_tok.device, dtype=acc_dt)
        emb = self.ptr_tok_emb(payload_tok.long().clamp(0, self.vocab_size - 1))
        x = emb.reshape(flat_n, P, self.ptr_dim).transpose(1, 2)
        x = F.silu(self.ptr_conv1(x))
        x = x + F.silu(self.ptr_conv2(x))
        k_n = self.ptr_k_norm(x.transpose(1, 2))
        k_u = (k_n.to(acc_dt) / k_n.to(acc_dt).norm(dim=-1, keepdim=True).clamp(min=1e-6))
        return k_u.view(*lead_shape, P, self.ptr_dim)

    def compute_state_bytes(self, seq_len: int = 32768, dtype_bytes: int = 2) -> int:
        if self.max_entries is not None:
            n_ent = int(self.max_entries)
        else:
            n_ent = max(1, int((float(seq_len) + 4.599) // 4.6))
        per_entry = (self.lex_dim + self.sem_dim) * int(dtype_bytes) + self.payload_len * 2 + 17
        fixed_bytes = (
            (self.write_win + self.query_win) * self.lex_dim * int(dtype_bytes)
            + self.payload_len * 2
            + self.n_surp * 4
        )
        return int(n_ent * per_entry + fixed_bytes)

    def build_batch_store(
        self,
        h: torch.Tensor,
        u_w: torch.Tensor,
        u_q: torch.Tensor,
        ctx: ChunkContext,
    ) -> SemanticStoreBatchCtx:
        del u_q
        B, M, _ = h.shape
        T = ctx.token_ids.size(1)
        dev = h.device
        dt = h.dtype
        acc_dt = self._acc_dtype(h)
        d_h = self.lex_dim_per_head
        P = self.payload_len
        W_w = self.write_win
        W_q = self.query_win

        h_b_det = ctx.h_byte.detach()
        w_sal_w = torch.sigmoid(self.sal_w_fc2(F.silu(self.sal_w_fc1(self.sal_w_norm(h_b_det)))))
        w_sal_q = torch.sigmoid(self.sal_q_fc2(F.silu(self.sal_q_fc1(self.sal_q_norm(h_b_det)))))
        u3, u4 = self._ngram_vecs_batch(ctx.token_ids, dt)

        z_w = torch.cat((w_sal_w[..., 0:1].to(dt) * u3, w_sal_w[..., 1:2].to(dt) * u4), dim=-1)
        z_q = torch.cat((w_sal_q[..., 0:1].to(dt) * u3, w_sal_q[..., 1:2].to(dt) * u4), dim=-1)

        pool_w = F.avg_pool1d(
            F.pad(z_w.to(acc_dt).transpose(1, 2), (W_w - 1, 0), value=0.0),
            kernel_size=W_w,
            stride=1,
        ).transpose(1, 2)
        pool_q = F.avg_pool1d(
            F.pad(z_q.to(acc_dt).transpose(1, 2), (W_q - 1, 0), value=0.0),
            kernel_size=W_q,
            stride=1,
        ).transpose(1, 2)

        q_lex_all = torch.cat(
            (self._safe_unit(pool_q[..., :d_h]), self._safe_unit(pool_q[..., d_h:])),
            dim=-1,
        )

        gather_pos = ctx.gather_pos
        if gather_pos is None:
            gather_pos = (
                torch.arange(M, device=dev, dtype=torch.long)
                .unsqueeze(0)
                .expand(B, M)
                .clamp(max=max(0, T - 1))
            )
        row_off = (torch.arange(B, device=dev, dtype=torch.long) * T).unsqueeze(1)
        flat_g = (gather_pos + row_off).reshape(-1)
        k_lex_raw = pool_w.contiguous().view(B * T, self.lex_dim).index_select(0, flat_g).view(B, M, self.lex_dim)
        k_lex = torch.cat(
            (self._safe_unit(k_lex_raw[..., :d_h]), self._safe_unit(k_lex_raw[..., d_h:])),
            dim=-1,
        ).to(dt)

        h_det = h.detach()
        k_sem = self._safe_unit(self.sem_k_proj(self.sem_k_norm(h_det))).to(dt)

        tok_pad = F.pad(ctx.token_ids.to(torch.int16), (P - 1, 0), value=0)
        rel_offs = torch.arange(P, device=dev, dtype=torch.long).view(1, 1, P)
        b_idx = torch.arange(B, device=dev, dtype=torch.long).view(B, 1, 1)
        payload_tok = tok_pad[b_idx, gather_pos.unsqueeze(-1) + rel_offs]
        ptr_k_all = self._encode_payload_keys(payload_tok, acc_dt=acc_dt)

        u_w_det = u_w.detach().to(acc_dt)
        sb_h = self.slot_bias_fc2(F.silu(self.slot_bias_fc1(self.slot_bias_norm(h_det))))
        sb_u = self.surp_bias_proj((u_w_det - 0.5).to(dt))
        sb_p = self.payload_val_bias(ptr_k_all.max(dim=-2).values.to(dt))
        b_slot = 3.5 * torch.tanh((sb_h + sb_u + sb_p).squeeze(-1).to(acc_dt))
        evict_score = u_w_det.mean(dim=-1) + 0.5 * torch.sigmoid(b_slot.detach())

        valid_b = ctx.valid_mask.to(acc_dt)
        valid_c = ctx.valid_chunk.to(acc_dt)
        denom_b = valid_b.sum().clamp(min=1.0)
        denom_c = valid_c.sum().clamp(min=1.0)
        m_sw = (w_sal_w.to(acc_dt).mean(dim=-1) * valid_b).sum() / denom_b
        m_sq = (w_sal_q.to(acc_dt).mean(dim=-1) * valid_b).sum() / denom_b
        self.last_sparsity_loss = (
            5e-3 * ((m_sw - 0.25).pow(2) + (m_sq - 0.25).pow(2))
            + 1e-4 * (b_slot.pow(2) * valid_c).sum() / denom_c
            + 1e-4
            * (
                self.miss_fc1.weight.to(acc_dt).pow(2).mean()
                + self.miss_fc2.weight.to(acc_dt).pow(2).mean()
            )
        )

        with torch.no_grad():
            m_valid_mean = float(valid_c.sum(dim=1).mean().item())
            rate = (
                1.0
                if self.max_entries is None
                else min(1.0, float(self.max_entries) / max(1.0, m_valid_mean))
            )
            self._last_write_rate_hard = rate
            self._last_write_rate_soft = rate

        write_chunk_pos = torch.arange(M, device=dev, dtype=torch.long).unsqueeze(0).expand(B, M)
        evict_at = (
            _compute_surprise_eviction_lifetime_jit(evict_score, ctx.valid_chunk, self.max_entries)
            if (self.max_entries is not None and M > self.max_entries)
            else None
        )

        tail_z_w = z_w[:, -W_w:] if T >= W_w else F.pad(z_w, (0, 0, W_w - T, 0), value=0.0)
        tail_z_q = z_q[:, -W_q:] if T >= W_q else F.pad(z_q, (0, 0, W_q - T, 0), value=0.0)
        tok16 = ctx.token_ids.to(torch.int16)
        tail_tok = tok16[:, -P:] if T >= P else F.pad(tok16, (P - T, 0), value=0)

        return SemanticStoreBatchCtx(
            k_lex=k_lex,
            k_sem=k_sem,
            payload_tok=payload_tok,
            ptr_k_all=ptr_k_all,
            b_slot=b_slot,
            evict_score=evict_score,
            write_byte_pos=gather_pos.long(),
            write_chunk_pos=write_chunk_pos,
            valid_chunk=ctx.valid_chunk,
            evict_at=evict_at,
            q_lex_all=q_lex_all,
            tail_z_w=tail_z_w,
            tail_z_q=tail_z_q,
            tail_tok=tail_tok,
        )

    def read_batch(
        self,
        dec_pre: torch.Tensor,
        store_ctx: SemanticStoreBatchCtx,
        ctx: ChunkContext,
        u_q_stack: torch.Tensor,
        tok_emb_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del tok_emb_weight
        B, T, _ = dec_pre.shape
        M = store_ctx.k_lex.size(1)
        dev = dec_pre.device
        acc_dt = self._acc_dtype(dec_pre)
        d_h = self.lex_dim_per_head
        P = self.payload_len
        K_cur = min(self.top_k, max(1, M))

        k_lex_acc = store_ctx.k_lex.to(acc_dt)
        k_lex3_t = k_lex_acc[..., :d_h].transpose(1, 2).contiguous()
        k_lex4_t = k_lex_acc[..., d_h:].transpose(1, 2).contiguous()
        k_sem_t = store_ctx.k_sem.to(acc_dt).transpose(1, 2).contiguous()

        lex_scales = F.softplus(self.lex_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        s_lex3 = lex_scales[0]
        s_lex4 = lex_scales[1]
        s_sem = F.softplus(self.sem_scale_logit.to(acc_dt)).clamp(0.5, 8.0)
        ptr_scale = F.softplus(self.ptr_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        cont_scale = F.softplus(self.cont_match_logit.to(acc_dt)).clamp(0.0, 10.0)
        null_base = self.null_bias.to(acc_dt).clamp(-4.0, 14.0)
        null_len_c = F.softplus(self.null_len_logit.to(acc_dt)).clamp(0.5, 2.0)
        gamma_rec = F.softplus(self.recency_logit.to(acc_dt)).clamp(0.0, 12.0)

        dec_det = dec_pre.detach()
        u_q_det = u_q_stack.detach().to(acc_dt)
        b_slot_w = store_ctx.b_slot.unsqueeze(1)  # (B, 1, M)
        rec_slot_gate = torch.sigmoid(2.0 * b_slot_w)
        tok_pad3 = F.pad(ctx.token_ids.long(), (2, 0), value=0)
        row_off = (torch.arange(B, device=dev, dtype=torch.long) * M).view(B, 1, 1)

        T_blk = 256 if self.training else 512
        cp_parts: list[torch.Tensor] = []
        ch_parts: list[torch.Tensor] = []
        gc_parts: list[torch.Tensor] = []

        for t0 in range(0, T, T_blk):
            t1 = min(T, t0 + T_blk)
            t_len = t1 - t0
            dec_blk = dec_det[:, t0:t1]
            ql_blk = store_ctx.q_lex_all[:, t0:t1]

            cos3 = torch.bmm(ql_blk[..., :d_h], k_lex3_t)
            cos4 = torch.bmm(ql_blk[..., d_h:], k_lex4_t)
            q_sem = self._safe_unit(self.sem_q_proj(self.sem_q_norm(dec_blk)))
            cos_sem = torch.bmm(q_sem, k_sem_t)

            sim = s_lex3 * cos3 + s_lex4 * cos4 + s_sem * cos_sem + b_slot_w

            cur_b = torch.arange(t0, t1, device=dev, dtype=torch.long).view(1, t_len, 1)
            slot_blk = ctx.slot_idx[:, t0:t1].long()
            cur_c = slot_blk.unsqueeze(-1)
            vis = store_ctx.valid_chunk.unsqueeze(1) & (
                store_ctx.write_byte_pos.unsqueeze(1) <= (cur_b - self.min_byte_lag)
            )
            if store_ctx.evict_at is not None:
                vis = vis & (store_ctx.evict_at.unsqueeze(1) > cur_c)
            n_vis = vis.sum(dim=-1, keepdim=True).to(acc_dt)
            has_vis = n_vis > 0.5

            u_q_byte = torch.gather(
                u_q_det, 1, slot_blk.unsqueeze(-1).expand(B, t_len, self.n_surp)
            )
            q_null_n = self.ptr_q_norm(dec_blk)
            q_sink_mod = 4.0 * torch.tanh(
                (self.null_q_proj(q_null_n) + self.null_u_proj((u_q_byte - 0.5).to(dec_blk.dtype))).to(acc_dt)
            )
            s_null = null_base + q_sink_mod + null_len_c * torch.log1p(n_vis)

            sim_m = sim.masked_fill(~vis, -1e4)
            s_max = torch.where(has_vis, sim_m.max(dim=-1, keepdim=True).values, s_null)
            m_hit = torch.maximum(s_null, s_max).detach()
            exp_null = torch.exp((s_null - m_hit).clamp(-60.0, 20.0))
            exp_sim = torch.exp((sim_m - m_hit).clamp(-60.0, 20.0)) * vis.to(acc_dt)
            sum_sim = exp_sim.sum(dim=-1, keepdim=True)
            c_hit_b = (sum_sim / (exp_null + sum_sim).clamp(min=1e-6)).clamp(0.0, 1.0)

            cos_lex_avg = 0.5 * (cos3 + cos4)
            match_gate = torch.sigmoid(14.0 * (cos_lex_avg - 0.22)) * rec_slot_gate
            rel_pos = (
                store_ctx.write_chunk_pos.unsqueeze(1).to(acc_dt)
                / cur_c.clamp(min=1).to(acc_dt)
            ).clamp(0.0, 1.0)
            scores_rank = sim + gamma_rec * match_gate * rel_pos

            sr_m = scores_rank.masked_fill(~vis, -1e4)
            top_vals, top_idx = torch.topk(sr_m, k=K_cur, dim=-1)
            top_vis = torch.gather(vis, -1, top_idx)
            tv_m = top_vals.masked_fill(~top_vis, -1e4)
            tv_shift = tv_m - torch.where(
                top_vis.any(dim=-1, keepdim=True), tv_m.max(dim=-1, keepdim=True).values, torch.zeros_like(s_null)
            ).detach()
            exp_top = torch.exp(tv_shift.clamp(-60.0, 20.0)) * top_vis.to(acc_dt)
            p_slot = exp_top / exp_top.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            top_flat = (top_idx + row_off).reshape(-1)
            top_tok = store_ctx.payload_tok.reshape(B * M, P).index_select(0, top_flat).view(B, t_len, K_cur, P)
            top_pk = (
                store_ctx.ptr_k_all.reshape(B * M, P, self.ptr_dim)
                .index_select(0, top_flat)
                .view(B, t_len, K_cur, P, self.ptr_dim)
            )

            q_ptr = self._safe_unit(self.ptr_q_proj(q_null_n))
            ptr_logits = (q_ptr.unsqueeze(2).unsqueeze(3) * top_pk).sum(dim=-1) * ptr_scale

            top_tok_l = top_tok.long().clamp(0, self.vocab_size - 1)
            top_pad3 = F.pad(top_tok_l, (3, 0), value=0)
            prev1 = tok_pad3[:, t0 + 2 : t1 + 2].view(B, t_len, 1, 1)
            prev2 = tok_pad3[:, t0 + 1 : t1 + 1].view(B, t_len, 1, 1)
            prev3 = tok_pad3[:, t0:t1].view(B, t_len, 1, 1)
            eq1 = (top_pad3[..., 2 : 2 + P] == prev1) & (prev1 >= 3)
            eq2 = eq1 & (top_pad3[..., 1 : 1 + P] == prev2) & (prev2 >= 3)
            eq3 = eq2 & (top_pad3[..., 0:P] == prev3) & (prev3 >= 3)
            ptr_logits = ptr_logits + cont_scale * (
                eq1.to(acc_dt) + 1.5 * eq2.to(acc_dt) + 2.0 * eq3.to(acc_dt)
            )

            tok_valid = top_tok_l > 0
            ptr_m = ptr_logits.masked_fill(~tok_valid, -1e4)
            ptr_max = torch.where(
                tok_valid.any(dim=-1, keepdim=True), ptr_m.max(dim=-1, keepdim=True).values, ptr_m.new_zeros(())
            ).detach()
            exp_ptr = torch.exp((ptr_m - ptr_max).clamp(-60.0, 20.0)) * tok_valid.to(acc_dt)
            p_ptr = exp_ptr / exp_ptr.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            w_kp = (p_slot.unsqueeze(-1) * p_ptr).reshape(B, t_len, K_cur * P)
            copy_probs_b = torch.zeros(B, t_len, self.vocab_size, device=dev, dtype=acc_dt)
            copy_probs_b.scatter_add_(2, top_tok_l.reshape(B, t_len, K_cur * P), w_kp)

            gate_in = torch.cat((dec_blk, (u_q_byte - 0.5).to(dec_blk.dtype)), dim=-1)
            g_copy_b = (
                torch.sigmoid(self.copy_gate_fc2(F.silu(self.copy_gate_fc1(gate_in))).to(acc_dt))
                * has_vis.to(acc_dt)
            )

            cp_parts.append(copy_probs_b)
            ch_parts.append(c_hit_b)
            gc_parts.append(g_copy_b)

        mem_res = torch.zeros_like(dec_pre)
        copy_probs = cp_parts[0] if len(cp_parts) == 1 else torch.cat(cp_parts, dim=1)
        c_hit = ch_parts[0] if len(ch_parts) == 1 else torch.cat(ch_parts, dim=1)
        g_copy = gc_parts[0] if len(gc_parts) == 1 else torch.cat(gc_parts, dim=1)
        return mem_res, copy_probs, c_hit, g_copy

    def compute_miss_logits(
        self,
        dec_pre: torch.Tensor,
        c_hit: torch.Tensor,
        g_copy: torch.Tensor,
    ) -> torch.Tensor:
        """Detached logit-space refusal/miss calibration: zero grad into trunk or retrieval gates."""
        acc_dt = self._acc_dtype(dec_pre)
        miss_w = (g_copy.detach().to(acc_dt) * (1.0 - c_hit.detach().to(acc_dt)).pow(2)).clamp(0.0, 1.0)
        h_m = F.silu(self.miss_fc1(self.miss_norm(dec_pre.detach())))
        delta = 8.0 * torch.tanh(self.miss_fc2(h_m).to(acc_dt) / 8.0)
        return miss_w * delta

    @staticmethod
    def fuse_logits(
        lm_logits: torch.Tensor,
        copy_probs: torch.Tensor | None,
        c_hit: torch.Tensor,
        g_copy: torch.Tensor | None,
        miss_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        acc_dt = torch.float64 if lm_logits.dtype == torch.float64 else torch.float32
        lm_f = lm_logits.to(acc_dt)
        if miss_logits is not None:
            lm_f = lm_f + miss_logits.to(acc_dt)
        if copy_probs is None or g_copy is None:
            return lm_f
        log_p_lm = F.log_softmax(lm_f, dim=-1)
        lam = (c_hit.to(acc_dt) * g_copy.to(acc_dt)).clamp(0.0, 0.995)
        base_log = log_p_lm + torch.log1p(-lam)
        cp = copy_probs.to(acc_dt).clamp(0.0, 1.0)
        has_cp = (cp > 0.0) & (lam > 0.0)
        fused_hit = torch.logaddexp(base_log, torch.log((lam * cp).clamp(min=1e-30)))
        return torch.where(has_cp, fused_hit, base_log)

    @torch.no_grad()
    def init_stream_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> SemanticStoreStreamState:
        cap = self.max_entries if self.max_entries is not None else 0
        acc_dt = torch.float64 if dtype == torch.float64 else torch.float32
        return SemanticStoreStreamState(
            k_lex=torch.zeros(batch_size, cap, self.lex_dim, device=device, dtype=dtype),
            k_sem=torch.zeros(batch_size, cap, self.sem_dim, device=device, dtype=dtype),
            payload_tok=torch.zeros(batch_size, cap, self.payload_len, device=device, dtype=torch.int16),
            b_slot=torch.zeros(batch_size, cap, device=device, dtype=acc_dt),
            evict_score=torch.zeros(batch_size, cap, device=device, dtype=acc_dt),
            write_chunk_pos=torch.zeros(batch_size, cap, device=device, dtype=torch.int32),
            write_byte_pos=torch.zeros(batch_size, cap, device=device, dtype=torch.int32),
            valid_slot=torch.zeros(batch_size, cap, device=device, dtype=torch.bool),
            ring_z_w=torch.zeros(batch_size, self.write_win, self.lex_dim, device=device, dtype=dtype),
            ring_z_q=torch.zeros(batch_size, self.query_win, self.lex_dim, device=device, dtype=dtype),
            ring_tok=torch.zeros(batch_size, self.payload_len, device=device, dtype=torch.int16),
            last_u_q=torch.zeros(batch_size, self.n_surp, device=device, dtype=acc_dt),
            z_w_ptr=0,
            z_q_ptr=0,
            tok_ptr=0,
            n_fill=0,
            total_writes=0,
            byte_pos=0,
            chunk_seen=0,
        )

    @torch.no_grad()
    def prefill_populate_state(
        self,
        store_ctx: SemanticStoreBatchCtx,
        u_q_stack: torch.Tensor,
        token_ids: torch.Tensor,
        slot_idx: torch.Tensor,
        state: SemanticStoreStreamState,
    ) -> None:
        B, T = token_ids.shape
        if B != 1:
            raise ValueError(f"prefill_populate_state requires B == 1, got B={B}")
        acc_dt = state.b_slot.dtype
        n_valid_c = int(store_ctx.valid_chunk[0].sum().item())
        state.total_writes = n_valid_c
        state.byte_pos = T
        state.chunk_seen = n_valid_c
        last_c = int(slot_idx[0, -1].item())
        state.last_u_q.copy_(u_q_stack[:, last_c].to(acc_dt))

        state.ring_z_w.copy_(store_ctx.tail_z_w.to(state.ring_z_w.dtype))
        state.ring_z_q.copy_(store_ctx.tail_z_q.to(state.ring_z_q.dtype))
        state.ring_tok.copy_(store_ctx.tail_tok)
        state.z_w_ptr = 0
        state.z_q_ptr = 0
        state.tok_ptr = 0

        if n_valid_c == 0:
            state.n_fill = 0
            state.valid_slot.zero_()
            return

        if self.max_entries is not None:
            cap = max(1, self.max_entries)
            slot_m, n_fill = _compute_final_eviction_slots_b1_jit(
                store_ctx.evict_score[0], store_ctx.valid_chunk[0], cap
            )
            state.valid_slot.zero_()
            if n_fill > 0:
                keep = slot_m[:n_fill]
                state.k_lex[:, :n_fill].copy_(store_ctx.k_lex[:, keep].to(state.k_lex.dtype))
                state.k_sem[:, :n_fill].copy_(store_ctx.k_sem[:, keep].to(state.k_sem.dtype))
                state.payload_tok[:, :n_fill].copy_(store_ctx.payload_tok[:, keep])
                state.b_slot[:, :n_fill].copy_(store_ctx.b_slot[:, keep].to(acc_dt))
                state.evict_score[:, :n_fill].copy_(store_ctx.evict_score[:, keep].to(acc_dt))
                state.write_chunk_pos[:, :n_fill].copy_(
                    store_ctx.write_chunk_pos[:, keep].to(torch.int32)
                )
                state.write_byte_pos[:, :n_fill].copy_(
                    store_ctx.write_byte_pos[:, keep].to(torch.int32)
                )
                state.valid_slot[:, :n_fill] = True
            state.n_fill = n_fill
        else:
            keep = torch.nonzero(store_ctx.valid_chunk[0], as_tuple=False).squeeze(-1)
            n_keep = int(keep.numel())
            state.k_lex = store_ctx.k_lex[:, keep].to(state.ring_z_w.dtype).detach().clone()
            state.k_sem = store_ctx.k_sem[:, keep].to(state.ring_z_w.dtype).detach().clone()
            state.payload_tok = store_ctx.payload_tok[:, keep].detach().clone()
            state.b_slot = store_ctx.b_slot[:, keep].to(acc_dt).detach().clone()
            state.evict_score = store_ctx.evict_score[:, keep].to(acc_dt).detach().clone()
            state.write_chunk_pos = store_ctx.write_chunk_pos[:, keep].to(torch.int32).detach().clone()
            state.write_byte_pos = store_ctx.write_byte_pos[:, keep].to(torch.int32).detach().clone()
            state.valid_slot = torch.ones((1, n_keep), device=token_ids.device, dtype=torch.bool)
            state.n_fill = n_keep

    @torch.no_grad()
    def push_byte_step(
        self, token_t: torch.Tensor, h_byte_t: torch.Tensor, state: SemanticStoreStreamState
    ) -> None:
        P = self.payload_len
        p = state.tok_ptr
        t0 = token_t.long()
        t1 = state.ring_tok[:, (p - 1) % P].long()
        t2 = state.ring_tok[:, (p - 2) % P].long()
        t3 = state.ring_tok[:, (p - 3) % P].long()
        dt = state.ring_z_w.dtype
        u3_t, u4_t = self._ngram_vecs_from_4tok(t0, t1, t2, t3, dt)

        hb = h_byte_t.detach().to(dt)
        w_sw = torch.sigmoid(self.sal_w_fc2(F.silu(self.sal_w_fc1(self.sal_w_norm(hb)))))
        w_sq = torch.sigmoid(self.sal_q_fc2(F.silu(self.sal_q_fc1(self.sal_q_norm(hb)))))

        z_w_t = torch.cat((w_sw[:, 0:1].to(dt) * u3_t, w_sw[:, 1:2].to(dt) * u4_t), dim=-1)
        z_q_t = torch.cat((w_sq[:, 0:1].to(dt) * u3_t, w_sq[:, 1:2].to(dt) * u4_t), dim=-1)

        state.ring_z_w[:, state.z_w_ptr] = z_w_t
        state.z_w_ptr = (state.z_w_ptr + 1) % self.write_win
        state.ring_z_q[:, state.z_q_ptr] = z_q_t
        state.z_q_ptr = (state.z_q_ptr + 1) % self.query_win
        state.ring_tok[:, p] = token_t.to(torch.int16)
        state.tok_ptr = (p + 1) % P

    def _ordered_ring_tok(self, state: SemanticStoreStreamState) -> torch.Tensor:
        p = state.tok_ptr
        if p == 0:
            return state.ring_tok
        return torch.cat((state.ring_tok[:, p:], state.ring_tok[:, :p]), dim=1)

    @torch.no_grad()
    def write_chunk_step(
        self,
        h_t: torch.Tensor,
        u_w_t: torch.Tensor,
        u_q_t: torch.Tensor,
        chunk_idx: int,
        byte_idx: int,
        state: SemanticStoreStreamState,
    ) -> bool:
        dt = state.ring_z_w.dtype
        acc_dt = self._acc_dtype(h_t)
        d_h = self.lex_dim_per_head
        state.last_u_q.copy_(u_q_t.to(acc_dt))

        pw = state.z_w_ptr
        rz_w = state.ring_z_w if pw == 0 else torch.cat((state.ring_z_w[:, pw:], state.ring_z_w[:, :pw]), dim=1)
        pool_w_t = rz_w.to(acc_dt).mean(dim=1)
        k_lex_t = torch.cat(
            (self._safe_unit(pool_w_t[:, :d_h]), self._safe_unit(pool_w_t[:, d_h:])),
            dim=-1,
        ).to(dt)

        h_det = h_t.detach().to(dt)
        k_sem_t = self._safe_unit(self.sem_k_proj(self.sem_k_norm(h_det))).to(dt)
        pay_t = self._ordered_ring_tok(state)
        ptr_k_t = self._encode_payload_keys(pay_t, acc_dt=acc_dt)

        u_w_a = u_w_t.to(acc_dt)
        sb_h = self.slot_bias_fc2(F.silu(self.slot_bias_fc1(self.slot_bias_norm(h_det))))
        sb_u = self.surp_bias_proj((u_w_a - 0.5).to(dt))
        sb_p = self.payload_val_bias(ptr_k_t.max(dim=1).values.to(dt))
        b_slot_t = 3.5 * torch.tanh((sb_h + sb_u + sb_p).squeeze(-1).to(acc_dt))
        ev_t = u_w_a.mean(dim=-1) + 0.5 * torch.sigmoid(b_slot_t)

        if self.max_entries is None:
            if state.n_fill == 0:
                state.k_lex = k_lex_t.unsqueeze(1)
                state.k_sem = k_sem_t.unsqueeze(1)
                state.payload_tok = pay_t.unsqueeze(1).clone()
                state.b_slot = b_slot_t.unsqueeze(1)
                state.evict_score = ev_t.unsqueeze(1)
                state.write_chunk_pos = torch.tensor([[chunk_idx]], device=h_t.device, dtype=torch.int32)
                state.write_byte_pos = torch.tensor([[byte_idx]], device=h_t.device, dtype=torch.int32)
                state.valid_slot = torch.ones((1, 1), device=h_t.device, dtype=torch.bool)
            else:
                state.k_lex = torch.cat((state.k_lex, k_lex_t.unsqueeze(1)), dim=1)
                state.k_sem = torch.cat((state.k_sem, k_sem_t.unsqueeze(1)), dim=1)
                state.payload_tok = torch.cat((state.payload_tok, pay_t.unsqueeze(1)), dim=1)
                state.b_slot = torch.cat((state.b_slot, b_slot_t.unsqueeze(1)), dim=1)
                state.evict_score = torch.cat((state.evict_score, ev_t.unsqueeze(1)), dim=1)
                state.write_chunk_pos = torch.cat(
                    (state.write_chunk_pos, torch.tensor([[chunk_idx]], device=h_t.device, dtype=torch.int32)),
                    dim=1,
                )
                state.write_byte_pos = torch.cat(
                    (state.write_byte_pos, torch.tensor([[byte_idx]], device=h_t.device, dtype=torch.int32)),
                    dim=1,
                )
                state.valid_slot = torch.cat(
                    (state.valid_slot, torch.ones((1, 1), device=h_t.device, dtype=torch.bool)),
                    dim=1,
                )
            state.n_fill += 1
        else:
            cap = max(1, self.max_entries)
            if state.n_fill < cap:
                idx = state.n_fill
                state.n_fill += 1
            else:
                min_u = state.evict_score[0].min()
                is_min = state.evict_score[0] <= (min_u + 1e-12)
                tie_m = torch.where(
                    is_min,
                    state.write_chunk_pos[0].long(),
                    torch.full((cap,), chunk_idx + 2, device=h_t.device, dtype=torch.long),
                )
                idx = int(torch.argmin(tie_m).item())
            state.k_lex[:, idx] = k_lex_t
            state.k_sem[:, idx] = k_sem_t
            state.payload_tok[:, idx] = pay_t
            state.b_slot[:, idx] = b_slot_t
            state.evict_score[:, idx] = ev_t
            state.write_chunk_pos[:, idx] = int(chunk_idx)
            state.write_byte_pos[:, idx] = int(byte_idx)
            state.valid_slot[:, idx] = True

        state.total_writes += 1
        state.chunk_seen += 1
        return True

    @torch.no_grad()
    def read_byte_step(
        self,
        dec_pre_t: torch.Tensor,
        cur_chunk_idx: int,
        cur_byte_idx: int,
        state: SemanticStoreStreamState,
        tok_emb_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del tok_emb_weight
        B = dec_pre_t.size(0)
        dev = dec_pre_t.device
        acc_dt = self._acc_dtype(dec_pre_t)
        d_h = self.lex_dim_per_head
        P = self.payload_len

        if state.n_fill == 0 or state.k_lex.size(1) == 0:
            return (
                torch.zeros_like(dec_pre_t),
                torch.zeros(B, self.vocab_size, device=dev, dtype=acc_dt),
                torch.zeros(B, 1, device=dev, dtype=acc_dt),
                torch.zeros(B, 1, device=dev, dtype=acc_dt),
            )

        N_cur = state.n_fill
        K_cur = min(self.top_k, N_cur)
        k_lex_s = state.k_lex[:, :N_cur].to(acc_dt)
        k_sem_s = state.k_sem[:, :N_cur].to(acc_dt)
        pay_s = state.payload_tok[:, :N_cur]
        b_slot_s = state.b_slot[:, :N_cur]
        w_cpos = state.write_chunk_pos[:, :N_cur]
        w_bpos = state.write_byte_pos[:, :N_cur]
        v_slot = state.valid_slot[:, :N_cur]

        pq = state.z_q_ptr
        rz_q = state.ring_z_q if pq == 0 else torch.cat((state.ring_z_q[:, pq:], state.ring_z_q[:, :pq]), dim=1)
        pool_q_t = rz_q.to(acc_dt).mean(dim=1)
        ql3 = self._safe_unit(pool_q_t[:, :d_h])
        ql4 = self._safe_unit(pool_q_t[:, d_h:])

        dec_det = dec_pre_t.detach()
        q_sem = self._safe_unit(self.sem_q_proj(self.sem_q_norm(dec_det)))
        cos3 = (ql3.unsqueeze(1) * k_lex_s[..., :d_h]).sum(dim=-1)
        cos4 = (ql4.unsqueeze(1) * k_lex_s[..., d_h:]).sum(dim=-1)
        cos_sem = (q_sem.unsqueeze(1) * k_sem_s).sum(dim=-1)

        lex_scales = F.softplus(self.lex_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        s_sem = F.softplus(self.sem_scale_logit.to(acc_dt)).clamp(0.5, 8.0)
        ptr_scale = F.softplus(self.ptr_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        cont_scale = F.softplus(self.cont_match_logit.to(acc_dt)).clamp(0.0, 10.0)
        null_base = self.null_bias.to(acc_dt).clamp(-4.0, 14.0)
        null_len_c = F.softplus(self.null_len_logit.to(acc_dt)).clamp(0.5, 2.0)
        gamma_rec = F.softplus(self.recency_logit.to(acc_dt)).clamp(0.0, 12.0)

        sim = lex_scales[0] * cos3 + lex_scales[1] * cos4 + s_sem * cos_sem + b_slot_s
        vis = v_slot & (w_bpos.long() <= (int(cur_byte_idx) - self.min_byte_lag))
        n_vis = vis.sum(dim=-1, keepdim=True).to(acc_dt)
        has_vis = n_vis > 0.5

        q_null_n = self.ptr_q_norm(dec_det)
        q_sink_mod = 4.0 * torch.tanh(
            (self.null_q_proj(q_null_n) + self.null_u_proj((state.last_u_q - 0.5).to(dec_det.dtype))).to(acc_dt)
        )
        s_null = null_base + q_sink_mod + null_len_c * torch.log1p(n_vis)

        sim_m = sim.masked_fill(~vis, -1e4)
        s_max = torch.where(has_vis, sim_m.max(dim=-1, keepdim=True).values, s_null)
        m_hit = torch.maximum(s_null, s_max)
        exp_null = torch.exp((s_null - m_hit).clamp(-60.0, 20.0))
        exp_sim = torch.exp((sim_m - m_hit).clamp(-60.0, 20.0)) * vis.to(acc_dt)
        sum_sim = exp_sim.sum(dim=-1, keepdim=True)
        c_hit_t = (sum_sim / (exp_null + sum_sim).clamp(min=1e-6)).clamp(0.0, 1.0)

        cos_lex_avg = 0.5 * (cos3 + cos4)
        match_gate = torch.sigmoid(14.0 * (cos_lex_avg - 0.22)) * torch.sigmoid(2.0 * b_slot_s)
        c_denom = float(max(1, int(cur_chunk_idx)))
        rel_pos = (w_cpos.long().to(acc_dt) / c_denom).clamp(0.0, 1.0)
        scores_rank = sim + gamma_rec * match_gate * rel_pos

        sr_m = scores_rank.masked_fill(~vis, -1e4)
        top_vals, top_idx = torch.topk(sr_m, k=K_cur, dim=-1)
        top_vis = torch.gather(vis, -1, top_idx)
        tv_m = top_vals.masked_fill(~top_vis, -1e4)
        tv_max = torch.where(
            top_vis.any(dim=-1, keepdim=True), tv_m.max(dim=-1, keepdim=True).values, torch.zeros_like(s_null)
        )
        exp_top = torch.exp((tv_m - tv_max).clamp(-60.0, 20.0)) * top_vis.to(acc_dt)
        p_slot = exp_top / exp_top.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        row_off = (torch.arange(B, device=dev, dtype=torch.long) * N_cur).view(B, 1)
        top_flat = (top_idx + row_off).reshape(-1)
        top_tok = pay_s.reshape(B * N_cur, P).index_select(0, top_flat).view(B, K_cur, P)
        top_pk = self._encode_payload_keys(top_tok, acc_dt=acc_dt)

        q_ptr = self._safe_unit(self.ptr_q_proj(q_null_n))
        ptr_logits = (q_ptr.unsqueeze(1).unsqueeze(2) * top_pk).sum(dim=-1) * ptr_scale

        ord_tok = self._ordered_ring_tok(state).long()
        prev1 = ord_tok[:, -1].view(B, 1, 1)
        prev2 = ord_tok[:, -2].view(B, 1, 1)
        prev3 = ord_tok[:, -3].view(B, 1, 1)
        top_tok_l = top_tok.long().clamp(0, self.vocab_size - 1)
        top_pad3 = F.pad(top_tok_l, (3, 0), value=0)
        eq1 = (top_pad3[..., 2 : 2 + P] == prev1) & (prev1 >= 3)
        eq2 = eq1 & (top_pad3[..., 1 : 1 + P] == prev2) & (prev2 >= 3)
        eq3 = eq2 & (top_pad3[..., 0:P] == prev3) & (prev3 >= 3)
        ptr_logits = ptr_logits + cont_scale * (
            eq1.to(acc_dt) + 1.5 * eq2.to(acc_dt) + 2.0 * eq3.to(acc_dt)
        )

        tok_valid = top_tok_l > 0
        ptr_m = ptr_logits.masked_fill(~tok_valid, -1e4)
        ptr_max = torch.where(
            tok_valid.any(dim=-1, keepdim=True), ptr_m.max(dim=-1, keepdim=True).values, ptr_m.new_zeros(())
        )
        exp_ptr = torch.exp((ptr_m - ptr_max).clamp(-60.0, 20.0)) * tok_valid.to(acc_dt)
        p_ptr = exp_ptr / exp_ptr.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        w_kp = (p_slot.unsqueeze(-1) * p_ptr).reshape(B, K_cur * P)
        copy_probs_t = torch.zeros(B, self.vocab_size, device=dev, dtype=acc_dt)
        copy_probs_t.scatter_add_(1, top_tok_l.reshape(B, K_cur * P), w_kp)

        gate_in = torch.cat((dec_det, (state.last_u_q - 0.5).to(dec_det.dtype)), dim=-1)
        g_copy_t = (
            torch.sigmoid(self.copy_gate_fc2(F.silu(self.copy_gate_fc1(gate_in))).to(acc_dt))
            * has_vis.to(acc_dt)
        )
        return torch.zeros_like(dec_pre_t), copy_probs_t, c_hit_t, g_copy_t


# --- DensePtr V4 / V5 / V6 Extensions ---

class DensePtrV4Store(SurpriseGatedSemanticStore):
    """DensePtr v4: detached `g_miss` refusal gate + un-inverted match-gated recency."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int = 259,
        n_surp_layers: int = 2,
        lex_dim_per_head: int = 36,
        sem_dim: int = 20,
        ptr_dim: int = 24,
        payload_len: int = 20,
        write_win: int = 64,
        query_win: int = 40,
        top_k: int = 4,
        min_byte_lag: int = 24,
        max_entries: int | None = None,
        hash_buckets: int = 8192,
    ):
        super().__init__(
            d_model=d_model,
            vocab_size=vocab_size,
            n_surp_layers=n_surp_layers,
            lex_dim_per_head=lex_dim_per_head,
            sem_dim=sem_dim,
            ptr_dim=ptr_dim,
            payload_len=payload_len,
            write_win=write_win,
            query_win=query_win,
            top_k=top_k,
            min_byte_lag=min_byte_lag,
            max_entries=max_entries,
            hash_buckets=hash_buckets,
        )
        # Detached refusal gate (`min(shape) = 24 < 32` -> 100% AdamW, +0 B streaming RAM)
        self.miss_gate_fc1 = nn.Linear(self.d_model, 24)
        self.miss_gate_fc2 = nn.Linear(24, 1)
        with torch.no_grad():
            nn.init.normal_(self.miss_gate_fc1.weight, std=0.02)
            nn.init.zeros_(self.miss_gate_fc1.bias)
            nn.init.normal_(self.miss_gate_fc2.weight, std=0.01)
            nn.init.constant_(self.miss_gate_fc2.bias, -1.5)
            self.recency_logit.fill_(0.54132485)

    def _effective_gamma_rec(self, acc_dt: torch.dtype) -> torch.Tensor:
        return 4.0 * F.softplus(self.recency_logit.to(acc_dt)).clamp(0.0, 7.0)

    def compute_miss_logits(
        self,
        dec_pre: torch.Tensor,
        c_hit: torch.Tensor,
        g_copy: torch.Tensor,
    ) -> torch.Tensor:
        """Detached refusal calibration via probabilistic OR `1 - (1 - g_copy)(1 - g_miss)`."""
        acc_dt = self._acc_dtype(dec_pre)
        dec_n = self.miss_norm(dec_pre.detach())
        g_copy_det = g_copy.detach().to(acc_dt)
        vis_mask = (g_copy_det > 0.0).to(acc_dt)
        g_miss = (
            torch.sigmoid(self.miss_gate_fc2(F.silu(self.miss_gate_fc1(dec_n))).to(acc_dt))
            * vis_mask
        )
        miss_gate = 1.0 - (1.0 - g_copy_det) * (1.0 - g_miss)
        miss_w = (miss_gate * (1.0 - c_hit.detach().to(acc_dt)).pow(2)).clamp(0.0, 1.0)
        h_m = F.silu(self.miss_fc1(dec_n))
        delta = 10.0 * torch.tanh(self.miss_fc2(h_m).to(acc_dt) / 10.0)
        return miss_w * delta

    def build_batch_store(
        self,
        h: torch.Tensor,
        u_w: torch.Tensor,
        u_q: torch.Tensor,
        ctx: ChunkContext,
    ) -> SemanticStoreBatchCtx:
        del u_q
        B, M, _ = h.shape
        T = ctx.token_ids.size(1)
        dev = h.device
        dt = h.dtype
        acc_dt = self._acc_dtype(h)
        d_h = self.lex_dim_per_head
        P = self.payload_len
        W_w = self.write_win
        W_q = self.query_win

        h_b_det = ctx.h_byte.detach()
        w_sal_w = torch.sigmoid(self.sal_w_fc2(F.silu(self.sal_w_fc1(self.sal_w_norm(h_b_det)))))
        w_sal_q = torch.sigmoid(self.sal_q_fc2(F.silu(self.sal_q_fc1(self.sal_q_norm(h_b_det)))))
        u3, u4 = self._ngram_vecs_batch(ctx.token_ids, dt)

        z_w = torch.cat((w_sal_w[..., 0:1].to(dt) * u3, w_sal_w[..., 1:2].to(dt) * u4), dim=-1)
        z_q = torch.cat((w_sal_q[..., 0:1].to(dt) * u3, w_sal_q[..., 1:2].to(dt) * u4), dim=-1)

        pool_w = F.avg_pool1d(
            F.pad(z_w.to(acc_dt).transpose(1, 2), (W_w - 1, 0), value=0.0),
            kernel_size=W_w,
            stride=1,
        ).transpose(1, 2)
        pool_q = F.avg_pool1d(
            F.pad(z_q.to(acc_dt).transpose(1, 2), (W_q - 1, 0), value=0.0),
            kernel_size=W_q,
            stride=1,
        ).transpose(1, 2)

        q_lex_all = torch.cat(
            (self._safe_unit(pool_q[..., :d_h]), self._safe_unit(pool_q[..., d_h:])),
            dim=-1,
        )

        gather_pos = ctx.gather_pos
        if gather_pos is None:
            gather_pos = (
                torch.arange(M, device=dev, dtype=torch.long)
                .unsqueeze(0)
                .expand(B, M)
                .clamp(max=max(0, T - 1))
            )
        row_off = (torch.arange(B, device=dev, dtype=torch.long) * T).unsqueeze(1)
        flat_g = (gather_pos + row_off).reshape(-1)
        k_lex_raw = (
            pool_w.contiguous().view(B * T, self.lex_dim).index_select(0, flat_g).view(B, M, self.lex_dim)
        )
        k_lex = torch.cat(
            (self._safe_unit(k_lex_raw[..., :d_h]), self._safe_unit(k_lex_raw[..., d_h:])),
            dim=-1,
        ).to(dt)

        h_det = h.detach()
        k_sem = self._safe_unit(self.sem_k_proj(fast_rms_norm(h_det, self.sem_k_norm))).to(dt)

        tok_pad = F.pad(ctx.token_ids.to(torch.int16), (P - 1, 0), value=0)
        rel_offs = torch.arange(P, device=dev, dtype=torch.long).view(1, 1, P)
        b_idx = torch.arange(B, device=dev, dtype=torch.long).view(B, 1, 1)
        payload_tok = tok_pad[b_idx, gather_pos.unsqueeze(-1) + rel_offs]
        ptr_k_all = self._encode_payload_keys(payload_tok, acc_dt=acc_dt)

        u_w_det = u_w.detach().to(acc_dt)
        sb_h = self.slot_bias_fc2(F.silu(self.slot_bias_fc1(fast_rms_norm(h_det, self.slot_bias_norm))))
        sb_u = self.surp_bias_proj((u_w_det - 0.5).to(dt))
        sb_p = self.payload_val_bias(ptr_k_all.max(dim=-2).values.to(dt))
        b_slot = 3.0 * torch.tanh((sb_h + sb_u + sb_p).squeeze(-1).to(acc_dt))
        evict_score = u_w_det.mean(dim=-1) + 0.5 * torch.sigmoid(b_slot.detach())

        valid_b = ctx.valid_mask.to(acc_dt)
        valid_c = ctx.valid_chunk.to(acc_dt)
        denom_b = valid_b.sum().clamp(min=1.0)
        denom_c = valid_c.sum().clamp(min=1.0)
        m_sw = (w_sal_w.to(acc_dt).mean(dim=-1) * valid_b).sum() / denom_b
        m_sq = (w_sal_q.to(acc_dt).mean(dim=-1) * valid_b).sum() / denom_b
        self.last_sparsity_loss = (
            5e-3 * ((m_sw - 0.25).pow(2) + (m_sq - 0.25).pow(2))
            + 1e-4 * (b_slot.pow(2) * valid_c).sum() / denom_c
            + 1e-4
            * (
                self.miss_fc1.weight.to(acc_dt).pow(2).mean()
                + self.miss_fc2.weight.to(acc_dt).pow(2).mean()
                + self.miss_gate_fc1.weight.to(acc_dt).pow(2).mean()
                + self.miss_gate_fc2.weight.to(acc_dt).pow(2).mean()
            )
        )

        with torch.no_grad():
            if self.max_entries is None:
                rate = 1.0
            else:
                m_valid_mean = float(valid_c.sum(dim=1).mean().item())
                rate = min(1.0, float(self.max_entries) / max(1.0, m_valid_mean))
            self._last_write_rate_hard = rate
            self._last_write_rate_soft = rate

        write_chunk_pos = torch.arange(M, device=dev, dtype=torch.long).unsqueeze(0).expand(B, M)
        if self.max_entries is not None and M > self.max_entries:
            evict_at_cpu = _compute_surprise_eviction_lifetime_jit(
                evict_score.detach().cpu(), ctx.valid_chunk.detach().cpu(), self.max_entries
            )
            evict_at: torch.Tensor | None = evict_at_cpu.to(dev)
        else:
            evict_at = None

        tail_z_w = z_w[:, -W_w:] if T >= W_w else F.pad(z_w, (0, 0, W_w - T, 0), value=0.0)
        tail_z_q = z_q[:, -W_q:] if T >= W_q else F.pad(z_q, (0, 0, W_q - T, 0), value=0.0)
        tok16 = ctx.token_ids.to(torch.int16)
        tail_tok = tok16[:, -P:] if T >= P else F.pad(tok16, (P - T, 0), value=0)

        return SemanticStoreBatchCtx(
            k_lex=k_lex,
            k_sem=k_sem,
            payload_tok=payload_tok,
            ptr_k_all=ptr_k_all,
            b_slot=b_slot,
            evict_score=evict_score,
            write_byte_pos=gather_pos.long(),
            write_chunk_pos=write_chunk_pos,
            valid_chunk=ctx.valid_chunk,
            evict_at=evict_at,
            q_lex_all=q_lex_all,
            tail_z_w=tail_z_w,
            tail_z_q=tail_z_q,
            tail_tok=tail_tok,
        )

    def read_batch(
        self,
        dec_pre: torch.Tensor,
        store_ctx: SemanticStoreBatchCtx,
        ctx: ChunkContext,
        u_q_stack: torch.Tensor,
        tok_emb_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del tok_emb_weight
        B, T, _ = dec_pre.shape
        M = store_ctx.k_lex.size(1)
        dev = dec_pre.device
        acc_dt = self._acc_dtype(dec_pre)
        d_h = self.lex_dim_per_head
        P = self.payload_len
        K_cur = min(self.top_k, max(1, M))

        k_lex_acc = store_ctx.k_lex.to(acc_dt)
        k_lex3_t = k_lex_acc[..., :d_h].transpose(1, 2).contiguous()
        k_lex4_t = k_lex_acc[..., d_h:].transpose(1, 2).contiguous()
        k_sem_t = store_ctx.k_sem.to(acc_dt).transpose(1, 2).contiguous()

        lex_scales = F.softplus(self.lex_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        s_lex3 = lex_scales[0]
        s_lex4 = lex_scales[1]
        s_sem = F.softplus(self.sem_scale_logit.to(acc_dt)).clamp(0.5, 8.0)
        ptr_scale = F.softplus(self.ptr_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        cont_scale = F.softplus(self.cont_match_logit.to(acc_dt)).clamp(0.0, 10.0)
        null_base = self.null_bias.to(acc_dt).clamp(-4.0, 14.0)
        null_len_c = F.softplus(self.null_len_logit.to(acc_dt)).clamp(0.5, 2.0)
        gamma_rec = self._effective_gamma_rec(acc_dt)

        dec_det = dec_pre.detach()
        u_q_det = u_q_stack.detach().to(acc_dt)
        b_slot_w = store_ctx.b_slot.unsqueeze(1)
        rec_slot_gate = torch.sigmoid(1.5 * (b_slot_w + 1.2))
        tok_pad3 = F.pad(ctx.token_ids.long(), (2, 0), value=0)
        row_off = (torch.arange(B, device=dev, dtype=torch.long) * M).view(B, 1, 1)

        T_blk = 256 if self.training else 512
        cp_parts: list[torch.Tensor] = []
        ch_parts: list[torch.Tensor] = []
        gc_parts: list[torch.Tensor] = []

        for t0 in range(0, T, T_blk):
            t1 = min(T, t0 + T_blk)
            t_len = t1 - t0
            dec_blk = dec_det[:, t0:t1]
            ql_blk = store_ctx.q_lex_all[:, t0:t1]

            cos3 = torch.bmm(ql_blk[..., :d_h], k_lex3_t)
            cos4 = torch.bmm(ql_blk[..., d_h:], k_lex4_t)
            q_sem = self._safe_unit(self.sem_q_proj(fast_rms_norm(dec_blk, self.sem_q_norm)))
            cos_sem = torch.bmm(q_sem, k_sem_t)

            sim = s_lex3 * cos3 + s_lex4 * cos4 + s_sem * cos_sem + b_slot_w

            cur_b = torch.arange(t0, t1, device=dev, dtype=torch.long).view(1, t_len, 1)
            slot_blk = ctx.slot_idx[:, t0:t1].long()
            cur_c = slot_blk.unsqueeze(-1)
            vis = store_ctx.valid_chunk.unsqueeze(1) & (
                store_ctx.write_byte_pos.unsqueeze(1) <= (cur_b - self.min_byte_lag)
            )
            if store_ctx.evict_at is not None:
                vis = vis & (store_ctx.evict_at.unsqueeze(1) > cur_c)
            n_vis = vis.sum(dim=-1, keepdim=True).to(acc_dt)
            has_vis = n_vis > 0.5

            u_q_byte = torch.gather(
                u_q_det, 1, slot_blk.unsqueeze(-1).expand(B, t_len, self.n_surp)
            )
            q_null_n = fast_rms_norm(dec_blk, self.ptr_q_norm)
            q_sink_mod = 4.0 * torch.tanh(
                (self.null_q_proj(q_null_n) + self.null_u_proj((u_q_byte - 0.5).to(dec_blk.dtype))).to(acc_dt)
            )
            s_null = null_base + q_sink_mod + null_len_c * torch.log1p(n_vis)

            sim_m = sim.masked_fill(~vis, -1e4)
            s_max = torch.where(has_vis, sim_m.max(dim=-1, keepdim=True).values, s_null)
            m_hit = torch.maximum(s_null, s_max).detach()
            exp_null = torch.exp((s_null - m_hit).clamp(-60.0, 20.0))
            exp_sim = torch.exp((sim_m - m_hit).clamp(-60.0, 20.0)) * vis.to(acc_dt)
            sum_sim = exp_sim.sum(dim=-1, keepdim=True)
            c_hit_b = (sum_sim / (exp_null + sum_sim).clamp(min=1e-6)).clamp(0.0, 1.0)

            cos_lex_avg = 0.5 * (cos3 + cos4)
            match_gate = torch.sigmoid(16.0 * (cos_lex_avg - 0.24)) * rec_slot_gate
            rel_pos = (
                store_ctx.write_chunk_pos.unsqueeze(1).to(acc_dt)
                / cur_c.clamp(min=1).to(acc_dt)
            ).clamp(0.0, 1.0)
            scores_rank = sim + gamma_rec * match_gate * rel_pos

            sr_m = scores_rank.masked_fill(~vis, -1e4)
            top_vals, top_idx = torch.topk(sr_m, k=K_cur, dim=-1)
            top_vis = torch.gather(vis, -1, top_idx)
            tv_m = top_vals.masked_fill(~top_vis, -1e4)
            tv_shift = tv_m - torch.where(
                top_vis.any(dim=-1, keepdim=True),
                tv_m.max(dim=-1, keepdim=True).values,
                torch.zeros_like(s_null),
            ).detach()
            exp_top = torch.exp(tv_shift.clamp(-60.0, 20.0)) * top_vis.to(acc_dt)
            p_slot = exp_top / exp_top.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            top_flat = (top_idx + row_off).reshape(-1)
            top_tok = (
                store_ctx.payload_tok.reshape(B * M, P).index_select(0, top_flat).view(B, t_len, K_cur, P)
            )
            top_pk = (
                store_ctx.ptr_k_all.reshape(B * M, P, self.ptr_dim)
                .index_select(0, top_flat)
                .view(B, t_len, K_cur, P, self.ptr_dim)
            )

            q_ptr = self._safe_unit(self.ptr_q_proj(q_null_n))
            ptr_logits = (q_ptr.unsqueeze(2).unsqueeze(3) * top_pk).sum(dim=-1) * ptr_scale

            top_tok_l = top_tok.long().clamp(0, self.vocab_size - 1)
            top_pad3 = F.pad(top_tok_l, (3, 0), value=0)
            prev1 = tok_pad3[:, t0 + 2 : t1 + 2].view(B, t_len, 1, 1)
            prev2 = tok_pad3[:, t0 + 1 : t1 + 1].view(B, t_len, 1, 1)
            prev3 = tok_pad3[:, t0:t1].view(B, t_len, 1, 1)
            eq1 = (top_pad3[..., 2 : 2 + P] == prev1) & (prev1 >= 3)
            eq2 = eq1 & (top_pad3[..., 1 : 1 + P] == prev2) & (prev2 >= 3)
            eq3 = eq2 & (top_pad3[..., 0:P] == prev3) & (prev3 >= 3)
            ptr_logits = ptr_logits + cont_scale * (
                eq1.to(acc_dt) + 1.5 * eq2.to(acc_dt) + 2.0 * eq3.to(acc_dt)
            )

            tok_valid = top_tok_l > 0
            ptr_m = ptr_logits.masked_fill(~tok_valid, -1e4)
            ptr_max = torch.where(
                tok_valid.any(dim=-1, keepdim=True),
                ptr_m.max(dim=-1, keepdim=True).values,
                ptr_m.new_zeros(()),
            ).detach()
            exp_ptr = torch.exp((ptr_m - ptr_max).clamp(-60.0, 20.0)) * tok_valid.to(acc_dt)
            p_ptr = exp_ptr / exp_ptr.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            w_kp = (p_slot.unsqueeze(-1) * p_ptr).reshape(B, t_len, K_cur * P)
            copy_probs_b = torch.zeros(B, t_len, self.vocab_size, device=dev, dtype=acc_dt)
            copy_probs_b.scatter_add_(2, top_tok_l.reshape(B, t_len, K_cur * P), w_kp)

            gate_in = torch.cat((dec_blk, (u_q_byte - 0.5).to(dec_blk.dtype)), dim=-1)
            g_copy_b = (
                torch.sigmoid(self.copy_gate_fc2(F.silu(self.copy_gate_fc1(gate_in))).to(acc_dt))
                * has_vis.to(acc_dt)
            )

            cp_parts.append(copy_probs_b)
            ch_parts.append(c_hit_b)
            gc_parts.append(g_copy_b)

        mem_res = torch.zeros_like(dec_pre)
        copy_probs = cp_parts[0] if len(cp_parts) == 1 else torch.cat(cp_parts, dim=1)
        c_hit = ch_parts[0] if len(ch_parts) == 1 else torch.cat(ch_parts, dim=1)
        g_copy = gc_parts[0] if len(gc_parts) == 1 else torch.cat(gc_parts, dim=1)
        return mem_res, copy_probs, c_hit, g_copy

    @torch.no_grad()
    def prefill_populate_state(
        self,
        store_ctx: SemanticStoreBatchCtx,
        u_q_stack: torch.Tensor,
        token_ids: torch.Tensor,
        slot_idx: torch.Tensor,
        state: SemanticStoreStreamState,
    ) -> None:
        B, T = token_ids.shape
        if B != 1:
            raise ValueError(f"prefill_populate_state requires B == 1, got B={B}")
        acc_dt = state.b_slot.dtype
        n_valid_c = int(store_ctx.valid_chunk[0].sum().item())
        state.total_writes = n_valid_c
        state.byte_pos = T
        state.chunk_seen = n_valid_c
        last_c = int(slot_idx[0, -1].item())
        state.last_u_q.copy_(u_q_stack[:, last_c].to(acc_dt))

        state.ring_z_w.copy_(store_ctx.tail_z_w.to(state.ring_z_w.dtype))
        state.ring_z_q.copy_(store_ctx.tail_z_q.to(state.ring_z_q.dtype))
        state.ring_tok.copy_(store_ctx.tail_tok)
        state.z_w_ptr = 0
        state.z_q_ptr = 0
        state.tok_ptr = 0

        if n_valid_c == 0:
            state.n_fill = 0
            state.valid_slot.zero_()
            return

        if self.max_entries is not None:
            cap = max(1, self.max_entries)
            slot_m_cpu, n_fill = _compute_final_eviction_slots_b1_jit(
                store_ctx.evict_score[0].detach().cpu(),
                store_ctx.valid_chunk[0].detach().cpu(),
                cap,
            )
            slot_m = slot_m_cpu.to(token_ids.device)
            state.valid_slot.zero_()
            if n_fill > 0:
                keep = slot_m[:n_fill]
                state.k_lex[:, :n_fill].copy_(store_ctx.k_lex[:, keep].to(state.k_lex.dtype))
                state.k_sem[:, :n_fill].copy_(store_ctx.k_sem[:, keep].to(state.k_sem.dtype))
                state.payload_tok[:, :n_fill].copy_(store_ctx.payload_tok[:, keep])
                state.b_slot[:, :n_fill].copy_(store_ctx.b_slot[:, keep].to(acc_dt))
                state.evict_score[:, :n_fill].copy_(store_ctx.evict_score[:, keep].to(acc_dt))
                state.write_chunk_pos[:, :n_fill].copy_(
                    store_ctx.write_chunk_pos[:, keep].to(torch.int32)
                )
                state.write_byte_pos[:, :n_fill].copy_(
                    store_ctx.write_byte_pos[:, keep].to(torch.int32)
                )
                state.valid_slot[:, :n_fill] = True
            state.n_fill = n_fill
        else:
            keep = torch.nonzero(store_ctx.valid_chunk[0], as_tuple=False).squeeze(-1)
            n_keep = int(keep.numel())
            state.k_lex = store_ctx.k_lex[:, keep].to(state.ring_z_w.dtype).detach().clone()
            state.k_sem = store_ctx.k_sem[:, keep].to(state.ring_z_w.dtype).detach().clone()
            state.payload_tok = store_ctx.payload_tok[:, keep].detach().clone()
            state.b_slot = store_ctx.b_slot[:, keep].to(acc_dt).detach().clone()
            state.evict_score = store_ctx.evict_score[:, keep].to(acc_dt).detach().clone()
            state.write_chunk_pos = store_ctx.write_chunk_pos[:, keep].to(torch.int32).detach().clone()
            state.write_byte_pos = store_ctx.write_byte_pos[:, keep].to(torch.int32).detach().clone()
            state.valid_slot = torch.ones((1, n_keep), device=token_ids.device, dtype=torch.bool)
            state.n_fill = n_keep

    @torch.no_grad()
    def write_chunk_step(
        self,
        h_t: torch.Tensor,
        u_w_t: torch.Tensor,
        u_q_t: torch.Tensor,
        chunk_idx: int,
        byte_idx: int,
        state: SemanticStoreStreamState,
    ) -> bool:
        dt = state.ring_z_w.dtype
        acc_dt = self._acc_dtype(h_t)
        d_h = self.lex_dim_per_head
        state.last_u_q.copy_(u_q_t.to(acc_dt))

        pw = state.z_w_ptr
        rz_w = (
            state.ring_z_w
            if (pw == 0 or acc_dt != torch.float64)
            else torch.cat((state.ring_z_w[:, pw:], state.ring_z_w[:, :pw]), dim=1)
        )
        pool_w_t = rz_w.to(acc_dt).mean(dim=1)
        k_lex_t = torch.cat(
            (self._safe_unit(pool_w_t[:, :d_h]), self._safe_unit(pool_w_t[:, d_h:])),
            dim=-1,
        ).to(dt)

        h_det = h_t.detach().to(dt)
        k_sem_t = self._safe_unit(self.sem_k_proj(self.sem_k_norm(h_det))).to(dt)
        pay_t = self._ordered_ring_tok(state)
        ptr_k_t = self._encode_payload_keys(pay_t, acc_dt=acc_dt)

        u_w_a = u_w_t.to(acc_dt)
        sb_h = self.slot_bias_fc2(F.silu(self.slot_bias_fc1(self.slot_bias_norm(h_det))))
        sb_u = self.surp_bias_proj((u_w_a - 0.5).to(dt))
        sb_p = self.payload_val_bias(ptr_k_t.max(dim=1).values.to(dt))
        b_slot_t = 3.0 * torch.tanh((sb_h + sb_u + sb_p).squeeze(-1).to(acc_dt))
        ev_t = u_w_a.mean(dim=-1) + 0.5 * torch.sigmoid(b_slot_t)

        if self.max_entries is None:
            if state.n_fill == 0:
                state.k_lex = k_lex_t.unsqueeze(1)
                state.k_sem = k_sem_t.unsqueeze(1)
                state.payload_tok = pay_t.unsqueeze(1).clone()
                state.b_slot = b_slot_t.unsqueeze(1)
                state.evict_score = ev_t.unsqueeze(1)
                state.write_chunk_pos = torch.tensor([[chunk_idx]], device=h_t.device, dtype=torch.int32)
                state.write_byte_pos = torch.tensor([[byte_idx]], device=h_t.device, dtype=torch.int32)
                state.valid_slot = torch.ones((1, 1), device=h_t.device, dtype=torch.bool)
            else:
                state.k_lex = torch.cat((state.k_lex, k_lex_t.unsqueeze(1)), dim=1)
                state.k_sem = torch.cat((state.k_sem, k_sem_t.unsqueeze(1)), dim=1)
                state.payload_tok = torch.cat((state.payload_tok, pay_t.unsqueeze(1)), dim=1)
                state.b_slot = torch.cat((state.b_slot, b_slot_t.unsqueeze(1)), dim=1)
                state.evict_score = torch.cat((state.evict_score, ev_t.unsqueeze(1)), dim=1)
                state.write_chunk_pos = torch.cat(
                    (state.write_chunk_pos, torch.tensor([[chunk_idx]], device=h_t.device, dtype=torch.int32)),
                    dim=1,
                )
                state.write_byte_pos = torch.cat(
                    (state.write_byte_pos, torch.tensor([[byte_idx]], device=h_t.device, dtype=torch.int32)),
                    dim=1,
                )
                state.valid_slot = torch.cat(
                    (state.valid_slot, torch.ones((1, 1), device=h_t.device, dtype=torch.bool)),
                    dim=1,
                )
            state.n_fill += 1
        else:
            cap = max(1, self.max_entries)
            if state.n_fill < cap:
                idx = state.n_fill
                state.n_fill += 1
            else:
                min_u = state.evict_score[0].min()
                is_min = state.evict_score[0] <= (min_u + 1e-12)
                tie_m = torch.where(
                    is_min,
                    state.write_chunk_pos[0].long(),
                    torch.full((cap,), chunk_idx + 2, device=h_t.device, dtype=torch.long),
                )
                idx = int(torch.argmin(tie_m).item())
            state.k_lex[:, idx] = k_lex_t
            state.k_sem[:, idx] = k_sem_t
            state.payload_tok[:, idx] = pay_t
            state.b_slot[:, idx] = b_slot_t
            state.evict_score[:, idx] = ev_t
            state.write_chunk_pos[:, idx] = int(chunk_idx)
            state.write_byte_pos[:, idx] = int(byte_idx)
            state.valid_slot[:, idx] = True

        state.total_writes += 1
        state.chunk_seen += 1
        return True

    @torch.no_grad()
    def read_byte_step(
        self,
        dec_pre_t: torch.Tensor,
        cur_chunk_idx: int,
        cur_byte_idx: int,
        state: SemanticStoreStreamState,
        tok_emb_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del tok_emb_weight
        B = dec_pre_t.size(0)
        dev = dec_pre_t.device
        acc_dt = self._acc_dtype(dec_pre_t)
        d_h = self.lex_dim_per_head
        P = self.payload_len

        if state.n_fill == 0 or state.k_lex.size(1) == 0:
            return (
                torch.zeros_like(dec_pre_t),
                torch.zeros(B, self.vocab_size, device=dev, dtype=acc_dt),
                torch.zeros(B, 1, device=dev, dtype=acc_dt),
                torch.zeros(B, 1, device=dev, dtype=acc_dt),
            )

        N_cur = state.n_fill
        K_cur = min(self.top_k, N_cur)
        k_lex_s = state.k_lex[:, :N_cur].to(acc_dt)
        k_sem_s = state.k_sem[:, :N_cur].to(acc_dt)
        pay_s = state.payload_tok[:, :N_cur]
        b_slot_s = state.b_slot[:, :N_cur]
        w_cpos = state.write_chunk_pos[:, :N_cur]
        w_bpos = state.write_byte_pos[:, :N_cur]
        v_slot = state.valid_slot[:, :N_cur]

        pq = state.z_q_ptr
        rz_q = (
            state.ring_z_q
            if (pq == 0 or acc_dt != torch.float64)
            else torch.cat((state.ring_z_q[:, pq:], state.ring_z_q[:, :pq]), dim=1)
        )
        pool_q_t = rz_q.to(acc_dt).mean(dim=1)
        ql3 = self._safe_unit(pool_q_t[:, :d_h])
        ql4 = self._safe_unit(pool_q_t[:, d_h:])

        dec_det = dec_pre_t.detach()
        q_sem = self._safe_unit(self.sem_q_proj(self.sem_q_norm(dec_det)))
        cos3 = (ql3.unsqueeze(1) * k_lex_s[..., :d_h]).sum(dim=-1)
        cos4 = (ql4.unsqueeze(1) * k_lex_s[..., d_h:]).sum(dim=-1)
        cos_sem = (q_sem.unsqueeze(1) * k_sem_s).sum(dim=-1)

        lex_scales = F.softplus(self.lex_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        s_sem = F.softplus(self.sem_scale_logit.to(acc_dt)).clamp(0.5, 8.0)
        ptr_scale = F.softplus(self.ptr_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        cont_scale = F.softplus(self.cont_match_logit.to(acc_dt)).clamp(0.0, 10.0)
        null_base = self.null_bias.to(acc_dt).clamp(-4.0, 14.0)
        null_len_c = F.softplus(self.null_len_logit.to(acc_dt)).clamp(0.5, 2.0)
        gamma_rec = self._effective_gamma_rec(acc_dt)

        sim = lex_scales[0] * cos3 + lex_scales[1] * cos4 + s_sem * cos_sem + b_slot_s
        vis = v_slot & (w_bpos.long() <= (int(cur_byte_idx) - self.min_byte_lag))
        n_vis = vis.sum(dim=-1, keepdim=True).to(acc_dt)
        has_vis = n_vis > 0.5

        q_null_n = self.ptr_q_norm(dec_det)
        q_sink_mod = 4.0 * torch.tanh(
            (self.null_q_proj(q_null_n) + self.null_u_proj((state.last_u_q - 0.5).to(dec_det.dtype))).to(acc_dt)
        )
        s_null = null_base + q_sink_mod + null_len_c * torch.log1p(n_vis)

        sim_m = sim.masked_fill(~vis, -1e4)
        s_max = torch.where(has_vis, sim_m.max(dim=-1, keepdim=True).values, s_null)
        m_hit = torch.maximum(s_null, s_max)
        exp_null = torch.exp((s_null - m_hit).clamp(-60.0, 20.0))
        exp_sim = torch.exp((sim_m - m_hit).clamp(-60.0, 20.0)) * vis.to(acc_dt)
        sum_sim = exp_sim.sum(dim=-1, keepdim=True)
        c_hit_t = (sum_sim / (exp_null + sum_sim).clamp(min=1e-6)).clamp(0.0, 1.0)

        cos_lex_avg = 0.5 * (cos3 + cos4)
        match_gate = torch.sigmoid(16.0 * (cos_lex_avg - 0.24)) * torch.sigmoid(1.5 * (b_slot_s + 1.2))
        c_denom = float(max(1, int(cur_chunk_idx)))
        rel_pos = (w_cpos.long().to(acc_dt) / c_denom).clamp(0.0, 1.0)
        scores_rank = sim + gamma_rec * match_gate * rel_pos

        sr_m = scores_rank.masked_fill(~vis, -1e4)
        top_vals, top_idx = torch.topk(sr_m, k=K_cur, dim=-1)
        top_vis = torch.gather(vis, -1, top_idx)
        tv_m = top_vals.masked_fill(~top_vis, -1e4)
        tv_max = torch.where(
            top_vis.any(dim=-1, keepdim=True), tv_m.max(dim=-1, keepdim=True).values, torch.zeros_like(s_null)
        )
        exp_top = torch.exp((tv_m - tv_max).clamp(-60.0, 20.0)) * top_vis.to(acc_dt)
        p_slot = exp_top / exp_top.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        row_off = (torch.arange(B, device=dev, dtype=torch.long) * N_cur).view(B, 1)
        top_flat = (top_idx + row_off).reshape(-1)
        top_tok = pay_s.reshape(B * N_cur, P).index_select(0, top_flat).view(B, K_cur, P)
        top_pk = self._encode_payload_keys(top_tok, acc_dt=acc_dt)

        q_ptr = self._safe_unit(self.ptr_q_proj(q_null_n))
        ptr_logits = (q_ptr.unsqueeze(1).unsqueeze(2) * top_pk).sum(dim=-1) * ptr_scale

        ord_tok = self._ordered_ring_tok(state).long()
        prev1 = ord_tok[:, -1].view(B, 1, 1)
        prev2 = ord_tok[:, -2].view(B, 1, 1)
        prev3 = ord_tok[:, -3].view(B, 1, 1)
        top_tok_l = top_tok.long().clamp(0, self.vocab_size - 1)
        top_pad3 = F.pad(top_tok_l, (3, 0), value=0)
        eq1 = (top_pad3[..., 2 : 2 + P] == prev1) & (prev1 >= 3)
        eq2 = eq1 & (top_pad3[..., 1 : 1 + P] == prev2) & (prev2 >= 3)
        eq3 = eq2 & (top_pad3[..., 0:P] == prev3) & (prev3 >= 3)
        ptr_logits = ptr_logits + cont_scale * (
            eq1.to(acc_dt) + 1.5 * eq2.to(acc_dt) + 2.0 * eq3.to(acc_dt)
        )

        tok_valid = top_tok_l > 0
        ptr_m = ptr_logits.masked_fill(~tok_valid, -1e4)
        ptr_max = torch.where(
            tok_valid.any(dim=-1, keepdim=True), ptr_m.max(dim=-1, keepdim=True).values, ptr_m.new_zeros(())
        )
        exp_ptr = torch.exp((ptr_m - ptr_max).clamp(-60.0, 20.0)) * tok_valid.to(acc_dt)
        p_ptr = exp_ptr / exp_ptr.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        w_kp = (p_slot.unsqueeze(-1) * p_ptr).reshape(B, K_cur * P)
        copy_probs_t = torch.zeros(B, self.vocab_size, device=dev, dtype=acc_dt)
        copy_probs_t.scatter_add_(1, top_tok_l.reshape(B, K_cur * P), w_kp)

        gate_in = torch.cat((dec_det, (state.last_u_q - 0.5).to(dec_det.dtype)), dim=-1)
        g_copy_t = (
            torch.sigmoid(self.copy_gate_fc2(F.silu(self.copy_gate_fc1(gate_in))).to(acc_dt))
            * has_vis.to(acc_dt)
        )
        return torch.zeros_like(dec_pre_t), copy_probs_t, c_hit_t, g_copy_t


class DensePtrV5Store(DensePtrV4Store):
    """
    DensePtr v5 (Phase R-3): extends `DensePtrV4Store` (preserving all-`N` contrastive
    `c_hit` and `rec_slot_gate`-stabilized recency) with two `+0 B` streaming-RAM fixes:

    1. **Evidence-Aware `copy_gate`:** feeds 4 detached retrieval-evidence scalars
       `(c_hit, (s_max - s_null)/8, copy_probs.max, cos_lex_max)` (all `0.0` when
       `~has_vis`) into `copy_gate_fc1` (`min(shape)=24 < 32`, 100% AdamW).
    2. **Gated Hidden Read-Back (`mem_res != 0`):** maps `copy_probs.detach() @ tok_emb.detach()`
       through a low-rank `d_model -> 24 -> d_model` residual bottleneck scaled by
       `c_hit.detach() * has_vis` before `decode_post_mlp`, preserving strict trunk
       and `tok_emb` `.detach()` isolation and `< 1e-12` FP64 streaming parity.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int = 259,
        n_surp_layers: int = 2,
        lex_dim_per_head: int = 36,
        sem_dim: int = 20,
        ptr_dim: int = 24,
        payload_len: int = 20,
        write_win: int = 64,
        query_win: int = 40,
        top_k: int = 4,
        min_byte_lag: int = 24,
        max_entries: int | None = None,
        hash_buckets: int = 8192,
    ):
        super().__init__(
            d_model=d_model,
            vocab_size=vocab_size,
            n_surp_layers=n_surp_layers,
            lex_dim_per_head=lex_dim_per_head,
            sem_dim=sem_dim,
            ptr_dim=ptr_dim,
            payload_len=payload_len,
            write_win=write_win,
            query_win=query_win,
            top_k=top_k,
            min_byte_lag=min_byte_lag,
            max_entries=max_entries,
            hash_buckets=hash_buckets,
        )
        # 1. Evidence-aware copy gate (+4 detached retrieval evidence scalars, min(shape)=24 < 32)
        self.copy_gate_fc1 = nn.Linear(self.d_model + self.n_surp + 4, 24)
        self.copy_gate_fc2 = nn.Linear(24, 1)
        # 2. Gated hidden read-back into decode_post_mlp (min(shape)=24 < 32 -> 100% AdamW)
        self.mem_read_norm = V5RMSNorm(self.d_model)
        self.mem_read_fc1 = nn.Linear(self.d_model, 24)
        self.mem_read_fc2 = nn.Linear(24, self.d_model)
        with torch.no_grad():
            nn.init.normal_(self.copy_gate_fc1.weight, std=0.02)
            nn.init.zeros_(self.copy_gate_fc1.bias)
            nn.init.normal_(self.copy_gate_fc2.weight, std=0.01)
            nn.init.constant_(self.copy_gate_fc2.bias, -1.0)
            nn.init.normal_(self.mem_read_fc1.weight, std=0.02)
            nn.init.zeros_(self.mem_read_fc1.bias)
            nn.init.normal_(self.mem_read_fc2.weight, std=1e-3)
            nn.init.zeros_(self.mem_read_fc2.bias)

    def build_batch_store(
        self,
        h: torch.Tensor,
        u_w: torch.Tensor,
        u_q: torch.Tensor,
        ctx: ChunkContext,
    ) -> SemanticStoreBatchCtx:
        store_ctx = super().build_batch_store(h, u_w, u_q, ctx)
        acc_dt = self._acc_dtype(h)
        mem_reg = 1e-4 * (
            self.mem_read_fc1.weight.to(acc_dt).pow(2).mean()
            + self.mem_read_fc2.weight.to(acc_dt).pow(2).mean()
        )
        if self.last_sparsity_loss is not None:
            self.last_sparsity_loss = self.last_sparsity_loss + mem_reg
        else:
            self.last_sparsity_loss = mem_reg
        return store_ctx

    def read_batch(
        self,
        dec_pre: torch.Tensor,
        store_ctx: SemanticStoreBatchCtx,
        ctx: ChunkContext,
        u_q_stack: torch.Tensor,
        tok_emb_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = dec_pre.shape
        M = store_ctx.k_lex.size(1)
        dev = dec_pre.device
        acc_dt = self._acc_dtype(dec_pre)
        d_h = self.lex_dim_per_head
        P = self.payload_len
        K_cur = min(self.top_k, max(1, M))

        k_lex_acc = store_ctx.k_lex.to(acc_dt)
        k_lex3_t = k_lex_acc[..., :d_h].transpose(1, 2).contiguous()
        k_lex4_t = k_lex_acc[..., d_h:].transpose(1, 2).contiguous()
        k_sem_t = store_ctx.k_sem.to(acc_dt).transpose(1, 2).contiguous()
        tok_emb_det = tok_emb_weight.detach().to(acc_dt)

        lex_scales = F.softplus(self.lex_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        s_lex3 = lex_scales[0]
        s_lex4 = lex_scales[1]
        s_sem = F.softplus(self.sem_scale_logit.to(acc_dt)).clamp(0.5, 8.0)
        ptr_scale = F.softplus(self.ptr_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        cont_scale = F.softplus(self.cont_match_logit.to(acc_dt)).clamp(0.0, 10.0)
        null_base = self.null_bias.to(acc_dt).clamp(-4.0, 14.0)
        null_len_c = F.softplus(self.null_len_logit.to(acc_dt)).clamp(0.5, 2.0)
        gamma_rec = self._effective_gamma_rec(acc_dt)

        dec_det = dec_pre.detach()
        u_q_det = u_q_stack.detach().to(acc_dt)
        b_slot_w = store_ctx.b_slot.unsqueeze(1)
        rec_slot_gate = torch.sigmoid(1.5 * (b_slot_w + 1.2))
        tok_pad3 = F.pad(ctx.token_ids.long(), (2, 0), value=0)
        row_off = (torch.arange(B, device=dev, dtype=torch.long) * M).view(B, 1, 1)

        T_blk = 512 if (M <= 160 or not self.training) else 256
        mr_parts: list[torch.Tensor] = []
        cp_parts: list[torch.Tensor] = []
        ch_parts: list[torch.Tensor] = []
        gc_parts: list[torch.Tensor] = []

        for t0 in range(0, T, T_blk):
            t1 = min(T, t0 + T_blk)
            t_len = t1 - t0
            dec_blk = dec_det[:, t0:t1]
            ql_blk = store_ctx.q_lex_all[:, t0:t1]

            cos3 = torch.bmm(ql_blk[..., :d_h], k_lex3_t)
            cos4 = torch.bmm(ql_blk[..., d_h:], k_lex4_t)
            q_sem = self._safe_unit(self.sem_q_proj(fast_rms_norm(dec_blk, self.sem_q_norm)))
            cos_sem = torch.bmm(q_sem, k_sem_t)

            sim = s_lex3 * cos3 + s_lex4 * cos4 + s_sem * cos_sem + b_slot_w

            cur_b = torch.arange(t0, t1, device=dev, dtype=torch.long).view(1, t_len, 1)
            slot_blk = ctx.slot_idx[:, t0:t1].long()
            cur_c = slot_blk.unsqueeze(-1)
            vis = store_ctx.valid_chunk.unsqueeze(1) & (
                store_ctx.write_byte_pos.unsqueeze(1) <= (cur_b - self.min_byte_lag)
            )
            if store_ctx.evict_at is not None:
                vis = vis & (store_ctx.evict_at.unsqueeze(1) > cur_c)
            n_vis = vis.sum(dim=-1, keepdim=True).to(acc_dt)
            has_vis = n_vis > 0.5

            u_q_byte = torch.gather(
                u_q_det, 1, slot_blk.unsqueeze(-1).expand(B, t_len, self.n_surp)
            )
            q_null_n = fast_rms_norm(dec_blk, self.ptr_q_norm)
            q_sink_mod = 4.0 * torch.tanh(
                (self.null_q_proj(q_null_n) + self.null_u_proj((u_q_byte - 0.5).to(dec_blk.dtype))).to(acc_dt)
            )
            s_null = null_base + q_sink_mod + null_len_c * torch.log1p(n_vis)

            sim_m = sim.masked_fill(~vis, -1e4)
            s_max = torch.where(has_vis, sim_m.max(dim=-1, keepdim=True).values, s_null)
            m_hit = torch.maximum(s_null, s_max).detach()
            exp_null = torch.exp((s_null - m_hit).clamp(-60.0, 20.0))
            exp_sim = torch.exp((sim_m - m_hit).clamp(-60.0, 20.0)) * vis.to(acc_dt)
            sum_sim = exp_sim.sum(dim=-1, keepdim=True)
            c_hit_b = (sum_sim / (exp_null + sum_sim).clamp(min=1e-6)).clamp(0.0, 1.0)

            cos_lex_avg = 0.5 * (cos3 + cos4)
            match_gate = torch.sigmoid(16.0 * (cos_lex_avg - 0.24)) * rec_slot_gate
            rel_pos = (
                store_ctx.write_chunk_pos.unsqueeze(1).to(acc_dt)
                / cur_c.clamp(min=1).to(acc_dt)
            ).clamp(0.0, 1.0)
            scores_rank = sim + gamma_rec * match_gate * rel_pos

            sr_m = scores_rank.masked_fill(~vis, -1e4)
            top_vals, top_idx = torch.topk(sr_m, k=K_cur, dim=-1)
            top_vis = torch.gather(vis, -1, top_idx)
            tv_m = top_vals.masked_fill(~top_vis, -1e4)
            tv_shift = tv_m - torch.where(
                top_vis.any(dim=-1, keepdim=True),
                tv_m.max(dim=-1, keepdim=True).values,
                torch.zeros_like(s_null),
            ).detach()
            exp_top = torch.exp(tv_shift.clamp(-60.0, 20.0)) * top_vis.to(acc_dt)
            p_slot = exp_top / exp_top.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            top_flat = (top_idx + row_off).reshape(-1)
            top_tok = (
                store_ctx.payload_tok.reshape(B * M, P).index_select(0, top_flat).view(B, t_len, K_cur, P)
            )
            top_pk = (
                store_ctx.ptr_k_all.reshape(B * M, P, self.ptr_dim)
                .index_select(0, top_flat)
                .view(B, t_len, K_cur, P, self.ptr_dim)
            )

            q_ptr = self._safe_unit(self.ptr_q_proj(q_null_n))
            ptr_logits = (q_ptr.unsqueeze(2).unsqueeze(3) * top_pk).sum(dim=-1) * ptr_scale

            top_tok_l = top_tok.long().clamp(0, self.vocab_size - 1)
            top_pad3 = F.pad(top_tok_l, (3, 0), value=0)
            prev1 = tok_pad3[:, t0 + 2 : t1 + 2].view(B, t_len, 1, 1)
            prev2 = tok_pad3[:, t0 + 1 : t1 + 1].view(B, t_len, 1, 1)
            prev3 = tok_pad3[:, t0:t1].view(B, t_len, 1, 1)
            eq1 = (top_pad3[..., 2 : 2 + P] == prev1) & (prev1 >= 3)
            eq2 = eq1 & (top_pad3[..., 1 : 1 + P] == prev2) & (prev2 >= 3)
            eq3 = eq2 & (top_pad3[..., 0:P] == prev3) & (prev3 >= 3)
            ptr_logits = ptr_logits + cont_scale * (
                eq1.to(acc_dt) + 1.5 * eq2.to(acc_dt) + 2.0 * eq3.to(acc_dt)
            )

            tok_valid = top_tok_l > 0
            ptr_m = ptr_logits.masked_fill(~tok_valid, -1e4)
            ptr_max = torch.where(
                tok_valid.any(dim=-1, keepdim=True),
                ptr_m.max(dim=-1, keepdim=True).values,
                ptr_m.new_zeros(()),
            ).detach()
            exp_ptr = torch.exp((ptr_m - ptr_max).clamp(-60.0, 20.0)) * tok_valid.to(acc_dt)
            p_ptr = exp_ptr / exp_ptr.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            w_kp = (p_slot.unsqueeze(-1) * p_ptr).reshape(B, t_len, K_cur * P)
            copy_probs_b = torch.zeros(B, t_len, self.vocab_size, device=dev, dtype=acc_dt)
            copy_probs_b.scatter_add_(2, top_tok_l.reshape(B, t_len, K_cur * P), w_kp)

            # Detached retrieval-evidence scalars (strictly 0.0 when ~has_vis)
            zeros_ev = torch.zeros_like(c_hit_b)
            ev_ch = torch.where(has_vis, c_hit_b.detach(), zeros_ev)
            ev_margin = torch.where(
                has_vis, ((s_max - s_null).detach() / 8.0).clamp(-2.0, 2.0), zeros_ev
            )
            ev_ptr_top1 = torch.where(
                has_vis, copy_probs_b.detach().max(dim=-1, keepdim=True).values, zeros_ev
            )
            lex_max_raw = cos_lex_avg.masked_fill(~vis, -1e4).max(dim=-1, keepdim=True).values
            ev_lex_max = torch.where(has_vis, lex_max_raw.detach().clamp(-1.0, 1.0), zeros_ev)
            ev_feat = torch.cat((ev_ch, ev_margin, ev_ptr_top1, ev_lex_max), dim=-1).to(dec_blk.dtype)

            gate_in = torch.cat((dec_blk, (u_q_byte - 0.5).to(dec_blk.dtype), ev_feat), dim=-1)
            g_copy_b = (
                torch.sigmoid(self.copy_gate_fc2(F.silu(self.copy_gate_fc1(gate_in))).to(acc_dt))
                * has_vis.to(acc_dt)
            )

            # Gated hidden read-back into decode_post_mlp (detached copy_probs & tok_emb)
            mem_emb = torch.matmul(copy_probs_b.detach(), tok_emb_det).to(dec_blk.dtype)
            mem_gate = c_hit_b.detach().to(dec_blk.dtype) * has_vis.to(dec_blk.dtype)
            mem_res_b = mem_gate * self.mem_read_fc2(
                F.silu(self.mem_read_fc1(fast_rms_norm(mem_emb, self.mem_read_norm)))
            )

            mr_parts.append(mem_res_b)
            cp_parts.append(copy_probs_b)
            ch_parts.append(c_hit_b)
            gc_parts.append(g_copy_b)

        mem_res = mr_parts[0] if len(mr_parts) == 1 else torch.cat(mr_parts, dim=1)
        copy_probs = cp_parts[0] if len(cp_parts) == 1 else torch.cat(cp_parts, dim=1)
        c_hit = ch_parts[0] if len(ch_parts) == 1 else torch.cat(ch_parts, dim=1)
        g_copy = gc_parts[0] if len(gc_parts) == 1 else torch.cat(gc_parts, dim=1)
        return mem_res, copy_probs, c_hit, g_copy

    @torch.no_grad()
    def read_byte_step(
        self,
        dec_pre_t: torch.Tensor,
        cur_chunk_idx: int,
        cur_byte_idx: int,
        state: SemanticStoreStreamState,
        tok_emb_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = dec_pre_t.size(0)
        dev = dec_pre_t.device
        acc_dt = self._acc_dtype(dec_pre_t)
        d_h = self.lex_dim_per_head
        P = self.payload_len

        if state.n_fill == 0 or state.k_lex.size(1) == 0:
            return (
                torch.zeros_like(dec_pre_t),
                torch.zeros(B, self.vocab_size, device=dev, dtype=acc_dt),
                torch.zeros(B, 1, device=dev, dtype=acc_dt),
                torch.zeros(B, 1, device=dev, dtype=acc_dt),
            )

        N_cur = state.n_fill
        K_cur = min(self.top_k, N_cur)
        k_lex_s = state.k_lex[:, :N_cur].to(acc_dt)
        k_sem_s = state.k_sem[:, :N_cur].to(acc_dt)
        pay_s = state.payload_tok[:, :N_cur]
        b_slot_s = state.b_slot[:, :N_cur]
        w_cpos = state.write_chunk_pos[:, :N_cur]
        w_bpos = state.write_byte_pos[:, :N_cur]
        v_slot = state.valid_slot[:, :N_cur]

        pq = state.z_q_ptr
        rz_q = (
            state.ring_z_q
            if (pq == 0 or acc_dt != torch.float64)
            else torch.cat((state.ring_z_q[:, pq:], state.ring_z_q[:, :pq]), dim=1)
        )
        pool_q_t = rz_q.to(acc_dt).mean(dim=1)
        ql3 = self._safe_unit(pool_q_t[:, :d_h])
        ql4 = self._safe_unit(pool_q_t[:, d_h:])

        dec_det = dec_pre_t.detach()
        q_sem = self._safe_unit(self.sem_q_proj(self.sem_q_norm(dec_det)))
        cos3 = (ql3.unsqueeze(1) * k_lex_s[..., :d_h]).sum(dim=-1)
        cos4 = (ql4.unsqueeze(1) * k_lex_s[..., d_h:]).sum(dim=-1)
        cos_sem = (q_sem.unsqueeze(1) * k_sem_s).sum(dim=-1)

        lex_scales = F.softplus(self.lex_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        s_sem = F.softplus(self.sem_scale_logit.to(acc_dt)).clamp(0.5, 8.0)
        ptr_scale = F.softplus(self.ptr_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        cont_scale = F.softplus(self.cont_match_logit.to(acc_dt)).clamp(0.0, 10.0)
        null_base = self.null_bias.to(acc_dt).clamp(-4.0, 14.0)
        null_len_c = F.softplus(self.null_len_logit.to(acc_dt)).clamp(0.5, 2.0)
        gamma_rec = self._effective_gamma_rec(acc_dt)

        sim = lex_scales[0] * cos3 + lex_scales[1] * cos4 + s_sem * cos_sem + b_slot_s
        vis = v_slot & (w_bpos.long() <= (int(cur_byte_idx) - self.min_byte_lag))
        n_vis = vis.sum(dim=-1, keepdim=True).to(acc_dt)
        has_vis = n_vis > 0.5

        q_null_n = self.ptr_q_norm(dec_det)
        q_sink_mod = 4.0 * torch.tanh(
            (self.null_q_proj(q_null_n) + self.null_u_proj((state.last_u_q - 0.5).to(dec_det.dtype))).to(acc_dt)
        )
        s_null = null_base + q_sink_mod + null_len_c * torch.log1p(n_vis)

        sim_m = sim.masked_fill(~vis, -1e4)
        s_max = torch.where(has_vis, sim_m.max(dim=-1, keepdim=True).values, s_null)
        m_hit = torch.maximum(s_null, s_max)
        exp_null = torch.exp((s_null - m_hit).clamp(-60.0, 20.0))
        exp_sim = torch.exp((sim_m - m_hit).clamp(-60.0, 20.0)) * vis.to(acc_dt)
        sum_sim = exp_sim.sum(dim=-1, keepdim=True)
        c_hit_t = (sum_sim / (exp_null + sum_sim).clamp(min=1e-6)).clamp(0.0, 1.0)

        cos_lex_avg = 0.5 * (cos3 + cos4)
        match_gate = torch.sigmoid(16.0 * (cos_lex_avg - 0.24)) * torch.sigmoid(1.5 * (b_slot_s + 1.2))
        c_denom = float(max(1, int(cur_chunk_idx)))
        rel_pos = (w_cpos.long().to(acc_dt) / c_denom).clamp(0.0, 1.0)
        scores_rank = sim + gamma_rec * match_gate * rel_pos

        sr_m = scores_rank.masked_fill(~vis, -1e4)
        top_vals, top_idx = torch.topk(sr_m, k=K_cur, dim=-1)
        top_vis = torch.gather(vis, -1, top_idx)
        tv_m = top_vals.masked_fill(~top_vis, -1e4)
        tv_max = torch.where(
            top_vis.any(dim=-1, keepdim=True), tv_m.max(dim=-1, keepdim=True).values, torch.zeros_like(s_null)
        )
        exp_top = torch.exp((tv_m - tv_max).clamp(-60.0, 20.0)) * top_vis.to(acc_dt)
        p_slot = exp_top / exp_top.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        row_off = (torch.arange(B, device=dev, dtype=torch.long) * N_cur).view(B, 1)
        top_flat = (top_idx + row_off).reshape(-1)
        top_tok = pay_s.reshape(B * N_cur, P).index_select(0, top_flat).view(B, K_cur, P)
        top_pk = self._encode_payload_keys(top_tok, acc_dt=acc_dt)

        q_ptr = self._safe_unit(self.ptr_q_proj(q_null_n))
        ptr_logits = (q_ptr.unsqueeze(1).unsqueeze(2) * top_pk).sum(dim=-1) * ptr_scale

        ord_tok = self._ordered_ring_tok(state).long()
        prev1 = ord_tok[:, -1].view(B, 1, 1)
        prev2 = ord_tok[:, -2].view(B, 1, 1)
        prev3 = ord_tok[:, -3].view(B, 1, 1)
        top_tok_l = top_tok.long().clamp(0, self.vocab_size - 1)
        top_pad3 = F.pad(top_tok_l, (3, 0), value=0)
        eq1 = (top_pad3[..., 2 : 2 + P] == prev1) & (prev1 >= 3)
        eq2 = eq1 & (top_pad3[..., 1 : 1 + P] == prev2) & (prev2 >= 3)
        eq3 = eq2 & (top_pad3[..., 0:P] == prev3) & (prev3 >= 3)
        ptr_logits = ptr_logits + cont_scale * (
            eq1.to(acc_dt) + 1.5 * eq2.to(acc_dt) + 2.0 * eq3.to(acc_dt)
        )

        tok_valid = top_tok_l > 0
        ptr_m = ptr_logits.masked_fill(~tok_valid, -1e4)
        ptr_max = torch.where(
            tok_valid.any(dim=-1, keepdim=True), ptr_m.max(dim=-1, keepdim=True).values, ptr_m.new_zeros(())
        )
        exp_ptr = torch.exp((ptr_m - ptr_max).clamp(-60.0, 20.0)) * tok_valid.to(acc_dt)
        p_ptr = exp_ptr / exp_ptr.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        w_kp = (p_slot.unsqueeze(-1) * p_ptr).reshape(B, K_cur * P)
        copy_probs_t = torch.zeros(B, self.vocab_size, device=dev, dtype=acc_dt)
        copy_probs_t.scatter_add_(1, top_tok_l.reshape(B, K_cur * P), w_kp)

        zeros_ev = torch.zeros_like(c_hit_t)
        ev_ch = torch.where(has_vis, c_hit_t, zeros_ev)
        ev_margin = torch.where(has_vis, ((s_max - s_null) / 8.0).clamp(-2.0, 2.0), zeros_ev)
        ev_ptr_top1 = torch.where(has_vis, copy_probs_t.max(dim=-1, keepdim=True).values, zeros_ev)
        lex_max_raw = cos_lex_avg.masked_fill(~vis, -1e4).max(dim=-1, keepdim=True).values
        ev_lex_max = torch.where(has_vis, lex_max_raw.clamp(-1.0, 1.0), zeros_ev)
        ev_feat = torch.cat((ev_ch, ev_margin, ev_ptr_top1, ev_lex_max), dim=-1).to(dec_det.dtype)

        gate_in = torch.cat((dec_det, (state.last_u_q - 0.5).to(dec_det.dtype), ev_feat), dim=-1)
        g_copy_t = (
            torch.sigmoid(self.copy_gate_fc2(F.silu(self.copy_gate_fc1(gate_in))).to(acc_dt))
            * has_vis.to(acc_dt)
        )

        mem_emb = torch.matmul(copy_probs_t, tok_emb_weight.detach().to(acc_dt)).to(dec_det.dtype)
        mem_gate = c_hit_t.to(dec_det.dtype) * has_vis.to(dec_det.dtype)
        mem_res_t = mem_gate * self.mem_read_fc2(
            F.silu(self.mem_read_fc1(self.mem_read_norm(mem_emb)))
        )
        return mem_res_t, copy_probs_t, c_hit_t, g_copy_t


class DensePtrV6Store(DensePtrV5Store):
    """
    DensePtr v6 (Phase R-4): extends `DensePtrV5Store` with `+0 B` extra streaming RAM,
    fixing the forensically verified OOD-overfit, length-extrapolation, and continuation defects:

    1. **OOD-Invariant `b_slot` (`[-1.2, +1.2]`):** deletes the template-memorizing
       `slot_bias_*` MLP over `h_det`, pools payload keys by `mean(dim=-2)` instead of
       delimiter-sensitive `max(dim=-2)`, raises `b_slot` L2 reg to `3e-3`, and keeps
       `rec_slot_gate = sigmoid(1.5 * (b_slot + 1.0))` in `[0.426, 0.964]`.
    2. **Non-Negative Semantic Similarity:** replaces `s_sem * cos_sem` (`s_sem >= 0.5`)
       with `s_sem * (softplus(6.0 * (cos_sem - 0.20)) / 6.0)` (`s_sem in [0.0, 6.0]`, init `0.974`),
       preventing negative-cone bias collapse while preserving 100% live Step-0 gradients.
    3. **EVT Length-Invariant Null Sink:** scales `s_null` by `null_len_c * sqrt(log1p(n_vis))`
       (`null_bias` init `7.2`, `null_len_c in [0.20, 0.90]`, init `0.598`), bounds `q_sink_mod`
       to `2.5 * tanh(...)` with `1e-3` L2 reg on `null_q_proj`, and keeps exact all-`N` `sum_sim`.
    4. **Whitespace-Masked Continuation & Additive Evidence Gate:** excludes single whitespace
       (`0x20, 0x09..0x0D`) from `eq1` (preserving `eq2/eq3` via `eq1_any`) and adds a dedicated
       5-scalar evidence logit branch `copy_ev_fc1/fc2 (5 -> 16 -> 1)` over detached
       `(ev_ch, ev_margin, ev_ptr_top1, ev_lex_max, ev_cont)` into `g_copy`.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int = 259,
        n_surp_layers: int = 2,
        lex_dim_per_head: int = 36,
        sem_dim: int = 20,
        ptr_dim: int = 24,
        payload_len: int = 20,
        write_win: int = 64,
        query_win: int = 40,
        top_k: int = 4,
        min_byte_lag: int = 24,
        max_entries: int | None = None,
        hash_buckets: int = 8192,
    ):
        super().__init__(
            d_model=d_model,
            vocab_size=vocab_size,
            n_surp_layers=n_surp_layers,
            lex_dim_per_head=lex_dim_per_head,
            sem_dim=sem_dim,
            ptr_dim=ptr_dim,
            payload_len=payload_len,
            write_win=write_win,
            query_win=query_win,
            top_k=top_k,
            min_byte_lag=min_byte_lag,
            max_entries=max_entries,
            hash_buckets=hash_buckets,
        )
        # Remove template-memorizing trunk MLP (`sb_h`) so Gate-2 sees 0 dead parameters
        del self.slot_bias_norm
        del self.slot_bias_fc1
        del self.slot_bias_fc2
        # Dedicated additive evidence logit branch (`min(shape)=5 < 32` -> 100% AdamW, +0 B RAM)
        self.copy_ev_fc1 = nn.Linear(5, 16)
        self.copy_ev_fc2 = nn.Linear(16, 1)
        with torch.no_grad():
            nn.init.normal_(self.copy_ev_fc1.weight, std=0.02)
            nn.init.zeros_(self.copy_ev_fc1.bias)
            nn.init.normal_(self.copy_ev_fc2.weight, std=0.02)
            nn.init.zeros_(self.copy_ev_fc2.bias)
            self.null_bias.fill_(7.2)        # s_null_init ~8.46 at L=512 (zero S_5 shortcut)
            self.null_len_logit.fill_(-0.2)  # softplus(-0.2) = 0.598 strictly in [0.20, 0.90]
            self.sem_scale_logit.fill_(0.5)  # softplus(0.5) = 0.974 strictly in [0.0, 6.0]
        self._last_write_rate_hard_val: float = 1.0
        self._last_write_rate_soft_val: float = 1.0
        self._last_m_valid_mean_t: torch.Tensor | None = None

    @property
    def _last_write_rate_hard(self) -> float:
        if self._last_m_valid_mean_t is not None:
            if self.max_entries is None:
                rate = 1.0
            else:
                m_val = float(self._last_m_valid_mean_t.item())
                rate = min(1.0, float(self.max_entries) / max(1.0, m_val))
            self._last_write_rate_hard_val = rate
            self._last_write_rate_soft_val = rate
            self._last_m_valid_mean_t = None
        return float(self._last_write_rate_hard_val)

    @_last_write_rate_hard.setter
    def _last_write_rate_hard(self, value: float) -> None:
        self._last_write_rate_hard_val = float(value)
        self._last_m_valid_mean_t = None

    @property
    def _last_write_rate_soft(self) -> float:
        if self._last_m_valid_mean_t is not None:
            _ = self._last_write_rate_hard
        return float(self._last_write_rate_soft_val)

    @_last_write_rate_soft.setter
    def _last_write_rate_soft(self, value: float) -> None:
        self._last_write_rate_soft_val = float(value)
        self._last_m_valid_mean_t = None

    def _compute_v6_b_slot(
        self,
        u_w_det: torch.Tensor,
        ptr_k: torch.Tensor,
        dt: torch.dtype,
        acc_dt: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sb_u = self.surp_bias_proj((u_w_det - 0.5).to(dt))
        sb_p = self.payload_val_bias(ptr_k.mean(dim=-2).to(dt))
        b_slot = 1.2 * torch.tanh((sb_u + sb_p).squeeze(-1).to(acc_dt))
        evict_score = u_w_det.mean(dim=-1) + 0.5 * torch.sigmoid(b_slot.detach())
        return b_slot, evict_score

    def _score_v6_sim_and_hit(
        self,
        cos3: torch.Tensor,
        cos4: torch.Tensor,
        cos_sem: torch.Tensor,
        b_slot_w: torch.Tensor,
        vis: torch.Tensor,
        q_null_n: torch.Tensor,
        u_q_in: torch.Tensor,
        dec_dtype: torch.dtype,
        rel_pos: torch.Tensor,
        acc_dt: torch.dtype,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        lex_scales = F.softplus(self.lex_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        s_sem = F.softplus(self.sem_scale_logit.to(acc_dt)).clamp(0.0, 6.0)
        null_base = self.null_bias.to(acc_dt).clamp(-4.0, 14.0)
        null_len_c = F.softplus(self.null_len_logit.to(acc_dt)).clamp(0.20, 0.90)
        gamma_rec = self._effective_gamma_rec(acc_dt)

        cos_sem_pos = F.softplus(6.0 * (cos_sem - 0.20)) / 6.0
        sim = lex_scales[0] * cos3 + lex_scales[1] * cos4 + s_sem * cos_sem_pos + b_slot_w

        n_vis = vis.sum(dim=-1, keepdim=True).to(acc_dt)
        has_vis = n_vis > 0.5
        q_sink_mod = 2.5 * torch.tanh(
            (self.null_q_proj(q_null_n) + self.null_u_proj((u_q_in - 0.5).to(dec_dtype))).to(acc_dt)
        )
        s_null = null_base + q_sink_mod + null_len_c * torch.sqrt(torch.log1p(n_vis))

        sim_m = sim.masked_fill(~vis, -1e4)
        s_max = torch.where(has_vis, sim_m.max(dim=-1, keepdim=True).values, s_null)
        m_hit = torch.maximum(s_null, s_max).detach()
        exp_null = torch.exp((s_null - m_hit).clamp(-60.0, 20.0))
        exp_sim = torch.exp((sim_m - m_hit).clamp(-60.0, 20.0)) * vis.to(acc_dt)
        sum_sim = exp_sim.sum(dim=-1, keepdim=True)
        c_hit = (sum_sim / (exp_null + sum_sim).clamp(min=1e-6)).clamp(0.0, 1.0)

        cos_lex_avg = 0.5 * (cos3 + cos4)
        rec_slot_gate = torch.sigmoid(1.5 * (b_slot_w + 1.0))
        match_gate = torch.sigmoid(16.0 * (cos_lex_avg - 0.24)) * rec_slot_gate
        scores_rank = sim + gamma_rec * match_gate * rel_pos
        return s_null, s_max, c_hit, cos_lex_avg, scores_rank, has_vis

    def _build_batch_core(
        self,
        h: torch.Tensor,
        u_w: torch.Tensor,
        h_byte: torch.Tensor,
        token_ids: torch.Tensor,
        gather_pos: torch.Tensor,
        valid_mask: torch.Tensor,
        valid_chunk: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        B, M, _ = h.shape
        T = token_ids.size(1)
        dev = h.device
        dt = h.dtype
        acc_dt = self._acc_dtype(h)
        d_h = self.lex_dim_per_head
        P = self.payload_len
        W_w = self.write_win
        W_q = self.query_win

        h_b_det = h_byte.detach()
        w_sal_w = torch.sigmoid(self.sal_w_fc2(F.silu(self.sal_w_fc1(self.sal_w_norm(h_b_det)))))
        w_sal_q = torch.sigmoid(self.sal_q_fc2(F.silu(self.sal_q_fc1(self.sal_q_norm(h_b_det)))))
        u3, u4 = self._ngram_vecs_batch(token_ids, dt)

        z_w = torch.cat((w_sal_w[..., 0:1].to(dt) * u3, w_sal_w[..., 1:2].to(dt) * u4), dim=-1)
        z_q = torch.cat((w_sal_q[..., 0:1].to(dt) * u3, w_sal_q[..., 1:2].to(dt) * u4), dim=-1)

        pool_w = F.avg_pool1d(
            F.pad(z_w.to(acc_dt).transpose(1, 2), (W_w - 1, 0), value=0.0),
            kernel_size=W_w,
            stride=1,
        ).transpose(1, 2)
        pool_q = F.avg_pool1d(
            F.pad(z_q.to(acc_dt).transpose(1, 2), (W_q - 1, 0), value=0.0),
            kernel_size=W_q,
            stride=1,
        ).transpose(1, 2)

        q_lex_all = torch.cat(
            (self._safe_unit(pool_q[..., :d_h]), self._safe_unit(pool_q[..., d_h:])),
            dim=-1,
        )

        row_off = (torch.arange(B, device=dev, dtype=torch.long) * T).unsqueeze(1)
        flat_g = (gather_pos + row_off).reshape(-1)
        k_lex_raw = (
            pool_w.contiguous().view(B * T, self.lex_dim).index_select(0, flat_g).view(B, M, self.lex_dim)
        )
        k_lex = torch.cat(
            (self._safe_unit(k_lex_raw[..., :d_h]), self._safe_unit(k_lex_raw[..., d_h:])),
            dim=-1,
        ).to(dt)

        h_det = h.detach()
        k_sem = self._safe_unit(self.sem_k_proj(fast_rms_norm(h_det, self.sem_k_norm))).to(dt)

        tok_pad = F.pad(token_ids.to(torch.int16), (P - 1, 0), value=0)
        rel_offs = torch.arange(P, device=dev, dtype=torch.long).view(1, 1, P)
        b_idx = torch.arange(B, device=dev, dtype=torch.long).view(B, 1, 1)
        payload_tok = tok_pad[b_idx, gather_pos.unsqueeze(-1) + rel_offs]
        ptr_k_all = self._encode_payload_keys(payload_tok, acc_dt=acc_dt)

        u_w_det = u_w.detach().to(acc_dt)
        b_slot, evict_score = self._compute_v6_b_slot(u_w_det, ptr_k_all, dt, acc_dt)

        valid_b = valid_mask.to(acc_dt)
        valid_c = valid_chunk.to(acc_dt)
        denom_b = valid_b.sum().clamp(min=1.0)
        denom_c = valid_c.sum().clamp(min=1.0)
        m_sw = (w_sal_w.to(acc_dt).mean(dim=-1) * valid_b).sum() / denom_b
        m_sq = (w_sal_q.to(acc_dt).mean(dim=-1) * valid_b).sum() / denom_b
        sparsity_loss = (
            5e-3 * ((m_sw - 0.25).pow(2) + (m_sq - 0.25).pow(2))
            + 3e-3 * (b_slot.pow(2) * valid_c).sum() / denom_c
            + 1e-3 * self.null_q_proj.weight.to(acc_dt).pow(2).mean()
            + 1e-4
            * (
                self.miss_fc1.weight.to(acc_dt).pow(2).mean()
                + self.miss_fc2.weight.to(acc_dt).pow(2).mean()
                + self.miss_gate_fc1.weight.to(acc_dt).pow(2).mean()
                + self.miss_gate_fc2.weight.to(acc_dt).pow(2).mean()
                + self.mem_read_fc1.weight.to(acc_dt).pow(2).mean()
                + self.mem_read_fc2.weight.to(acc_dt).pow(2).mean()
                + self.copy_ev_fc1.weight.to(acc_dt).pow(2).mean()
                + self.copy_ev_fc2.weight.to(acc_dt).pow(2).mean()
            )
        )
        m_valid_mean_t = valid_c.detach().sum(dim=1).mean()

        tail_z_w = z_w[:, -W_w:] if T >= W_w else F.pad(z_w, (0, 0, W_w - T, 0), value=0.0)
        tail_z_q = z_q[:, -W_q:] if T >= W_q else F.pad(z_q, (0, 0, W_q - T, 0), value=0.0)
        tok16 = token_ids.to(torch.int16)
        tail_tok = tok16[:, -P:] if T >= P else F.pad(tok16, (P - T, 0), value=0)
        return (
            k_lex,
            k_sem,
            payload_tok,
            ptr_k_all,
            b_slot,
            evict_score,
            q_lex_all,
            tail_z_w,
            tail_z_q,
            tail_tok,
            sparsity_loss,
            m_valid_mean_t,
        )

    def build_batch_store(
        self,
        h: torch.Tensor,
        u_w: torch.Tensor,
        u_q: torch.Tensor,
        ctx: ChunkContext,
    ) -> SemanticStoreBatchCtx:
        del u_q
        B, M, _ = h.shape
        T = ctx.token_ids.size(1)
        dev = h.device

        gather_pos = ctx.gather_pos
        if gather_pos is None:
            gather_pos = (
                torch.arange(M, device=dev, dtype=torch.long)
                .unsqueeze(0)
                .expand(B, M)
                .clamp(max=max(0, T - 1))
            )

        (
            k_lex,
            k_sem,
            payload_tok,
            ptr_k_all,
            b_slot,
            evict_score,
            q_lex_all,
            tail_z_w,
            tail_z_q,
            tail_tok,
            sparsity_loss,
            m_valid_mean_t,
        ) = self._build_batch_core(
            h, u_w, ctx.h_byte, ctx.token_ids, gather_pos, ctx.valid_mask, ctx.valid_chunk
        )
        self.last_sparsity_loss = sparsity_loss
        self._last_m_valid_mean_t = m_valid_mean_t

        write_chunk_pos = torch.arange(M, device=dev, dtype=torch.long).unsqueeze(0).expand(B, M)
        if self.max_entries is not None and M > self.max_entries:
            evict_at_cpu = _compute_surprise_eviction_lifetime_jit(
                evict_score.detach().cpu(), ctx.valid_chunk.detach().cpu(), self.max_entries
            )
            evict_at: torch.Tensor | None = evict_at_cpu.to(dev)
        else:
            evict_at = None

        return SemanticStoreBatchCtx(
            k_lex=k_lex,
            k_sem=k_sem,
            payload_tok=payload_tok,
            ptr_k_all=ptr_k_all,
            b_slot=b_slot,
            evict_score=evict_score,
            write_byte_pos=gather_pos.long(),
            write_chunk_pos=write_chunk_pos,
            valid_chunk=ctx.valid_chunk,
            evict_at=evict_at,
            q_lex_all=q_lex_all,
            tail_z_w=tail_z_w,
            tail_z_q=tail_z_q,
            tail_tok=tail_tok,
        )

    @torch.no_grad()
    def write_chunk_step(
        self,
        h_t: torch.Tensor,
        u_w_t: torch.Tensor,
        u_q_t: torch.Tensor,
        chunk_idx: int,
        byte_idx: int,
        state: SemanticStoreStreamState,
    ) -> bool:
        dt = state.ring_z_w.dtype
        acc_dt = self._acc_dtype(h_t)
        d_h = self.lex_dim_per_head
        state.last_u_q.copy_(u_q_t.to(acc_dt))

        pw = state.z_w_ptr
        rz_w = (
            state.ring_z_w
            if (pw == 0 or acc_dt != torch.float64)
            else torch.cat((state.ring_z_w[:, pw:], state.ring_z_w[:, :pw]), dim=1)
        )
        pool_w_t = rz_w.to(acc_dt).mean(dim=1)
        k_lex_t = torch.cat(
            (self._safe_unit(pool_w_t[:, :d_h]), self._safe_unit(pool_w_t[:, d_h:])),
            dim=-1,
        ).to(dt)

        h_det = h_t.detach().to(dt)
        k_sem_t = self._safe_unit(self.sem_k_proj(self.sem_k_norm(h_det))).to(dt)
        pay_t = self._ordered_ring_tok(state)
        ptr_k_t = self._encode_payload_keys(pay_t, acc_dt=acc_dt)

        u_w_a = u_w_t.to(acc_dt)
        b_slot_t, ev_t = self._compute_v6_b_slot(u_w_a, ptr_k_t, dt, acc_dt)

        if self.max_entries is None:
            if state.n_fill == 0:
                state.k_lex = k_lex_t.unsqueeze(1)
                state.k_sem = k_sem_t.unsqueeze(1)
                state.payload_tok = pay_t.unsqueeze(1).clone()
                state.b_slot = b_slot_t.unsqueeze(1)
                state.evict_score = ev_t.unsqueeze(1)
                state.write_chunk_pos = torch.tensor([[chunk_idx]], device=h_t.device, dtype=torch.int32)
                state.write_byte_pos = torch.tensor([[byte_idx]], device=h_t.device, dtype=torch.int32)
                state.valid_slot = torch.ones((1, 1), device=h_t.device, dtype=torch.bool)
            else:
                state.k_lex = torch.cat((state.k_lex, k_lex_t.unsqueeze(1)), dim=1)
                state.k_sem = torch.cat((state.k_sem, k_sem_t.unsqueeze(1)), dim=1)
                state.payload_tok = torch.cat((state.payload_tok, pay_t.unsqueeze(1)), dim=1)
                state.b_slot = torch.cat((state.b_slot, b_slot_t.unsqueeze(1)), dim=1)
                state.evict_score = torch.cat((state.evict_score, ev_t.unsqueeze(1)), dim=1)
                state.write_chunk_pos = torch.cat(
                    (state.write_chunk_pos, torch.tensor([[chunk_idx]], device=h_t.device, dtype=torch.int32)),
                    dim=1,
                )
                state.write_byte_pos = torch.cat(
                    (state.write_byte_pos, torch.tensor([[byte_idx]], device=h_t.device, dtype=torch.int32)),
                    dim=1,
                )
                state.valid_slot = torch.cat(
                    (state.valid_slot, torch.ones((1, 1), device=h_t.device, dtype=torch.bool)),
                    dim=1,
                )
            state.n_fill += 1
        else:
            cap = max(1, self.max_entries)
            if state.n_fill < cap:
                idx = state.n_fill
                state.n_fill += 1
            else:
                min_u = state.evict_score[0].min()
                is_min = state.evict_score[0] <= (min_u + 1e-12)
                tie_m = torch.where(
                    is_min,
                    state.write_chunk_pos[0].long(),
                    torch.full((cap,), chunk_idx + 2, device=h_t.device, dtype=torch.long),
                )
                idx = int(torch.argmin(tie_m).item())
            state.k_lex[:, idx] = k_lex_t
            state.k_sem[:, idx] = k_sem_t
            state.payload_tok[:, idx] = pay_t
            state.b_slot[:, idx] = b_slot_t
            state.evict_score[:, idx] = ev_t
            state.write_chunk_pos[:, idx] = int(chunk_idx)
            state.write_byte_pos[:, idx] = int(byte_idx)
            state.valid_slot[:, idx] = True

        state.total_writes += 1
        state.chunk_seen += 1
        return True

    def _read_batch_block(
        self,
        dec_blk: torch.Tensor,
        ql_blk: torch.Tensor,
        k_lex3_t: torch.Tensor,
        k_lex4_t: torch.Tensor,
        k_sem_t: torch.Tensor,
        b_slot_w: torch.Tensor,
        valid_chunk: torch.Tensor,
        write_byte_pos: torch.Tensor,
        write_chunk_pos: torch.Tensor,
        payload_tok: torch.Tensor,
        ptr_k_all: torch.Tensor,
        slot_blk: torch.Tensor,
        cur_b: torch.Tensor,
        u_q_det: torch.Tensor,
        prev1: torch.Tensor,
        prev2: torch.Tensor,
        prev3: torch.Tensor,
        tok_emb_det: torch.Tensor,
        row_off: torch.Tensor,
        evict_at: torch.Tensor | None,
        k_cur: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, t_len, _ = dec_blk.shape
        M = payload_tok.size(1)
        dev = dec_blk.device
        acc_dt = self._acc_dtype(dec_blk)
        d_h = self.lex_dim_per_head
        P = self.payload_len

        ptr_scale = F.softplus(self.ptr_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        cont_scale = F.softplus(self.cont_match_logit.to(acc_dt)).clamp(0.0, 10.0)

        cos3 = torch.bmm(ql_blk[..., :d_h], k_lex3_t)
        cos4 = torch.bmm(ql_blk[..., d_h:], k_lex4_t)
        q_sem = self._safe_unit(self.sem_q_proj(fast_rms_norm(dec_blk, self.sem_q_norm)))
        cos_sem = torch.bmm(q_sem, k_sem_t)

        cur_c = slot_blk.unsqueeze(-1)
        vis = valid_chunk.unsqueeze(1) & (
            write_byte_pos.unsqueeze(1) <= (cur_b - self.min_byte_lag)
        )
        if evict_at is not None:
            vis = vis & (evict_at.unsqueeze(1) > cur_c)

        u_q_byte = torch.gather(
            u_q_det, 1, slot_blk.unsqueeze(-1).expand(B, t_len, self.n_surp)
        )
        q_null_n = fast_rms_norm(dec_blk, self.ptr_q_norm)
        rel_pos = (
            write_chunk_pos.unsqueeze(1).to(acc_dt) / cur_c.clamp(min=1).to(acc_dt)
        ).clamp(0.0, 1.0)
        s_null, s_max, c_hit_b, cos_lex_avg, scores_rank, has_vis = self._score_v6_sim_and_hit(
            cos3,
            cos4,
            cos_sem,
            b_slot_w,
            vis,
            q_null_n,
            u_q_byte,
            dec_blk.dtype,
            rel_pos,
            acc_dt,
        )

        sr_m = scores_rank.masked_fill(~vis, -1e4)
        top_vals, top_idx = torch.topk(sr_m, k=k_cur, dim=-1)
        top_vis = torch.gather(vis, -1, top_idx)
        tv_m = top_vals.masked_fill(~top_vis, -1e4)
        tv_shift = tv_m - torch.where(
            top_vis.any(dim=-1, keepdim=True),
            tv_m.max(dim=-1, keepdim=True).values,
            torch.zeros_like(s_null),
        ).detach()
        exp_top = torch.exp(tv_shift.clamp(-60.0, 20.0)) * top_vis.to(acc_dt)
        p_slot = exp_top / exp_top.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        top_flat = (top_idx + row_off).reshape(-1)
        top_tok = (
            payload_tok.reshape(B * M, P).index_select(0, top_flat).view(B, t_len, k_cur, P)
        )
        top_pk = (
            ptr_k_all.reshape(B * M, P, self.ptr_dim)
            .index_select(0, top_flat)
            .view(B, t_len, k_cur, P, self.ptr_dim)
        )

        q_ptr = self._safe_unit(self.ptr_q_proj(q_null_n))
        ptr_logits = (q_ptr.unsqueeze(2).unsqueeze(3) * top_pk).sum(dim=-1) * ptr_scale

        top_tok_l = top_tok.long().clamp(0, self.vocab_size - 1)
        top_pad3 = F.pad(top_tok_l, (3, 0), value=0)
        prev1_raw = prev1 - 3
        prev1_is_ws = (prev1 >= 3) & (
            (prev1_raw == 0x20) | ((prev1_raw >= 0x09) & (prev1_raw <= 0x0D))
        )
        eq1_any = (top_pad3[..., 2 : 2 + P] == prev1) & (prev1 >= 3)
        eq1 = eq1_any & (~prev1_is_ws)
        eq2 = eq1_any & (top_pad3[..., 1 : 1 + P] == prev2) & (prev2 >= 3)
        eq3 = eq2 & (top_pad3[..., 0:P] == prev3) & (prev3 >= 3)
        ptr_logits = ptr_logits + cont_scale * (
            eq1.to(acc_dt) + 1.5 * eq2.to(acc_dt) + 2.0 * eq3.to(acc_dt)
        )

        tok_valid = top_tok_l > 0
        ptr_m = ptr_logits.masked_fill(~tok_valid, -1e4)
        ptr_max = torch.where(
            tok_valid.any(dim=-1, keepdim=True),
            ptr_m.max(dim=-1, keepdim=True).values,
            ptr_m.new_zeros(()),
        ).detach()
        exp_ptr = torch.exp((ptr_m - ptr_max).clamp(-60.0, 20.0)) * tok_valid.to(acc_dt)
        p_ptr = exp_ptr / exp_ptr.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        w_kp = (p_slot.unsqueeze(-1) * p_ptr).reshape(B, t_len, k_cur * P)
        copy_probs_b = torch.zeros(B, t_len, self.vocab_size, device=dev, dtype=acc_dt).scatter_add(
            2, top_tok_l.reshape(B, t_len, k_cur * P), w_kp
        )

        zeros_ev = torch.zeros_like(c_hit_b)
        ev_ch = torch.where(has_vis, c_hit_b.detach(), zeros_ev)
        ev_margin = torch.where(
            has_vis, ((s_max - s_null).detach() / 8.0).clamp(-2.0, 2.0), zeros_ev
        )
        ev_ptr_top1 = torch.where(
            has_vis, copy_probs_b.detach().max(dim=-1, keepdim=True).values, zeros_ev
        )
        lex_max_raw = cos_lex_avg.masked_fill(~vis, -1e4).max(dim=-1, keepdim=True).values
        ev_lex_max = torch.where(has_vis, lex_max_raw.detach().clamp(-1.0, 1.0), zeros_ev)
        cont_mass = (
            (p_slot.unsqueeze(-1) * p_ptr * (eq1 | eq2).to(acc_dt))
            .sum(dim=(-2, -1))
            .unsqueeze(-1)
        )
        ev_cont = torch.where(has_vis, cont_mass.detach(), zeros_ev)
        ev_feat = torch.cat((ev_ch, ev_margin, ev_ptr_top1, ev_lex_max), dim=-1).to(dec_blk.dtype)
        ev_feat_5 = torch.cat(
            (ev_ch, ev_margin, ev_ptr_top1, ev_lex_max, ev_cont), dim=-1
        ).to(dec_blk.dtype)

        gate_in = torch.cat((dec_blk, (u_q_byte - 0.5).to(dec_blk.dtype), ev_feat), dim=-1)
        g_copy_logit = (
            self.copy_gate_fc2(F.silu(self.copy_gate_fc1(gate_in))).to(acc_dt)
            + self.copy_ev_fc2(F.silu(self.copy_ev_fc1(ev_feat_5))).to(acc_dt)
        )
        g_copy_b = torch.sigmoid(g_copy_logit) * has_vis.to(acc_dt)

        mem_emb = torch.matmul(copy_probs_b.detach(), tok_emb_det).to(dec_blk.dtype)
        mem_gate = c_hit_b.detach().to(dec_blk.dtype) * has_vis.to(dec_blk.dtype)
        mem_res_b = mem_gate * self.mem_read_fc2(
            F.silu(self.mem_read_fc1(fast_rms_norm(mem_emb, self.mem_read_norm)))
        )
        return mem_res_b, copy_probs_b, c_hit_b, g_copy_b

    def read_batch(
        self,
        dec_pre: torch.Tensor,
        store_ctx: SemanticStoreBatchCtx,
        ctx: ChunkContext,
        u_q_stack: torch.Tensor,
        tok_emb_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = dec_pre.shape
        M = store_ctx.k_lex.size(1)
        dev = dec_pre.device
        acc_dt = self._acc_dtype(dec_pre)
        d_h = self.lex_dim_per_head
        K_cur = min(self.top_k, max(1, M))

        k_lex_acc = store_ctx.k_lex.to(acc_dt)
        k_lex3_t = k_lex_acc[..., :d_h].transpose(1, 2).contiguous()
        k_lex4_t = k_lex_acc[..., d_h:].transpose(1, 2).contiguous()
        k_sem_t = store_ctx.k_sem.to(acc_dt).transpose(1, 2).contiguous()
        tok_emb_det = tok_emb_weight.detach().to(acc_dt)

        dec_det = dec_pre.detach()
        u_q_det = u_q_stack.detach().to(acc_dt)
        b_slot_w = store_ctx.b_slot.unsqueeze(1)
        tok_pad3 = F.pad(ctx.token_ids.long(), (2, 0), value=0)
        row_off = (torch.arange(B, device=dev, dtype=torch.long) * M).view(B, 1, 1)

        T_blk = 512 if (M <= 160 or not self.training) else 256
        mr_parts: list[torch.Tensor] = []
        cp_parts: list[torch.Tensor] = []
        ch_parts: list[torch.Tensor] = []
        gc_parts: list[torch.Tensor] = []

        for t0 in range(0, T, T_blk):
            t1 = min(T, t0 + T_blk)
            t_len = t1 - t0
            cur_b = torch.arange(t0, t1, device=dev, dtype=torch.long).view(1, t_len, 1)
            slot_blk = ctx.slot_idx[:, t0:t1].long()
            prev1 = tok_pad3[:, t0 + 2 : t1 + 2].view(B, t_len, 1, 1)
            prev2 = tok_pad3[:, t0 + 1 : t1 + 1].view(B, t_len, 1, 1)
            prev3 = tok_pad3[:, t0:t1].view(B, t_len, 1, 1)
            mem_res_b, copy_probs_b, c_hit_b, g_copy_b = self._read_batch_block(
                dec_det[:, t0:t1],
                store_ctx.q_lex_all[:, t0:t1],
                k_lex3_t,
                k_lex4_t,
                k_sem_t,
                b_slot_w,
                store_ctx.valid_chunk,
                store_ctx.write_byte_pos,
                store_ctx.write_chunk_pos,
                store_ctx.payload_tok,
                store_ctx.ptr_k_all,
                slot_blk,
                cur_b,
                u_q_det,
                prev1,
                prev2,
                prev3,
                tok_emb_det,
                row_off,
                store_ctx.evict_at,
                K_cur,
            )
            mr_parts.append(mem_res_b)
            cp_parts.append(copy_probs_b)
            ch_parts.append(c_hit_b)
            gc_parts.append(g_copy_b)

        mem_res = mr_parts[0] if len(mr_parts) == 1 else torch.cat(mr_parts, dim=1)
        copy_probs = cp_parts[0] if len(cp_parts) == 1 else torch.cat(cp_parts, dim=1)
        c_hit = ch_parts[0] if len(ch_parts) == 1 else torch.cat(ch_parts, dim=1)
        g_copy = gc_parts[0] if len(gc_parts) == 1 else torch.cat(gc_parts, dim=1)
        return mem_res, copy_probs, c_hit, g_copy

    @torch.no_grad()
    def read_byte_step(
        self,
        dec_pre_t: torch.Tensor,
        cur_chunk_idx: int,
        cur_byte_idx: int,
        state: SemanticStoreStreamState,
        tok_emb_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = dec_pre_t.size(0)
        dev = dec_pre_t.device
        acc_dt = self._acc_dtype(dec_pre_t)
        d_h = self.lex_dim_per_head
        P = self.payload_len

        if state.n_fill == 0 or state.k_lex.size(1) == 0:
            return (
                torch.zeros_like(dec_pre_t),
                torch.zeros(B, self.vocab_size, device=dev, dtype=acc_dt),
                torch.zeros(B, 1, device=dev, dtype=acc_dt),
                torch.zeros(B, 1, device=dev, dtype=acc_dt),
            )

        N_cur = state.n_fill
        K_cur = min(self.top_k, N_cur)
        k_lex_s = state.k_lex[:, :N_cur].to(acc_dt)
        k_sem_s = state.k_sem[:, :N_cur].to(acc_dt)
        pay_s = state.payload_tok[:, :N_cur]
        b_slot_s = state.b_slot[:, :N_cur]
        w_cpos = state.write_chunk_pos[:, :N_cur]
        w_bpos = state.write_byte_pos[:, :N_cur]
        v_slot = state.valid_slot[:, :N_cur]

        pq = state.z_q_ptr
        rz_q = (
            state.ring_z_q
            if (pq == 0 or acc_dt != torch.float64)
            else torch.cat((state.ring_z_q[:, pq:], state.ring_z_q[:, :pq]), dim=1)
        )
        pool_q_t = rz_q.to(acc_dt).mean(dim=1)
        ql3 = self._safe_unit(pool_q_t[:, :d_h])
        ql4 = self._safe_unit(pool_q_t[:, d_h:])

        dec_det = dec_pre_t.detach()
        q_sem = self._safe_unit(self.sem_q_proj(self.sem_q_norm(dec_det)))
        cos3 = (ql3.unsqueeze(1) * k_lex_s[..., :d_h]).sum(dim=-1)
        cos4 = (ql4.unsqueeze(1) * k_lex_s[..., d_h:]).sum(dim=-1)
        cos_sem = (q_sem.unsqueeze(1) * k_sem_s).sum(dim=-1)

        ptr_scale = F.softplus(self.ptr_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        cont_scale = F.softplus(self.cont_match_logit.to(acc_dt)).clamp(0.0, 10.0)

        vis = v_slot & (w_bpos.long() <= (int(cur_byte_idx) - self.min_byte_lag))
        q_null_n = self.ptr_q_norm(dec_det)
        c_denom = float(max(1, int(cur_chunk_idx)))
        rel_pos = (w_cpos.long().to(acc_dt) / c_denom).clamp(0.0, 1.0)
        s_null, s_max, c_hit_t, cos_lex_avg, scores_rank, has_vis = self._score_v6_sim_and_hit(
            cos3,
            cos4,
            cos_sem,
            b_slot_s,
            vis,
            q_null_n,
            state.last_u_q,
            dec_det.dtype,
            rel_pos,
            acc_dt,
        )

        sr_m = scores_rank.masked_fill(~vis, -1e4)
        top_vals, top_idx = torch.topk(sr_m, k=K_cur, dim=-1)
        top_vis = torch.gather(vis, -1, top_idx)
        tv_m = top_vals.masked_fill(~top_vis, -1e4)
        tv_max = torch.where(
            top_vis.any(dim=-1, keepdim=True), tv_m.max(dim=-1, keepdim=True).values, torch.zeros_like(s_null)
        )
        exp_top = torch.exp((tv_m - tv_max).clamp(-60.0, 20.0)) * top_vis.to(acc_dt)
        p_slot = exp_top / exp_top.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        row_off = (torch.arange(B, device=dev, dtype=torch.long) * N_cur).view(B, 1)
        top_flat = (top_idx + row_off).reshape(-1)
        top_tok = pay_s.reshape(B * N_cur, P).index_select(0, top_flat).view(B, K_cur, P)
        top_pk = self._encode_payload_keys(top_tok, acc_dt=acc_dt)

        q_ptr = self._safe_unit(self.ptr_q_proj(q_null_n))
        ptr_logits = (q_ptr.unsqueeze(1).unsqueeze(2) * top_pk).sum(dim=-1) * ptr_scale

        ord_tok = self._ordered_ring_tok(state).long()
        prev1 = ord_tok[:, -1].view(B, 1, 1)
        prev2 = ord_tok[:, -2].view(B, 1, 1)
        prev3 = ord_tok[:, -3].view(B, 1, 1)
        top_tok_l = top_tok.long().clamp(0, self.vocab_size - 1)
        top_pad3 = F.pad(top_tok_l, (3, 0), value=0)
        prev1_raw = prev1 - 3
        prev1_is_ws = (prev1 >= 3) & (
            (prev1_raw == 0x20) | ((prev1_raw >= 0x09) & (prev1_raw <= 0x0D))
        )
        eq1_any = (top_pad3[..., 2 : 2 + P] == prev1) & (prev1 >= 3)
        eq1 = eq1_any & (~prev1_is_ws)
        eq2 = eq1_any & (top_pad3[..., 1 : 1 + P] == prev2) & (prev2 >= 3)
        eq3 = eq2 & (top_pad3[..., 0:P] == prev3) & (prev3 >= 3)
        ptr_logits = ptr_logits + cont_scale * (
            eq1.to(acc_dt) + 1.5 * eq2.to(acc_dt) + 2.0 * eq3.to(acc_dt)
        )

        tok_valid = top_tok_l > 0
        ptr_m = ptr_logits.masked_fill(~tok_valid, -1e4)
        ptr_max = torch.where(
            tok_valid.any(dim=-1, keepdim=True), ptr_m.max(dim=-1, keepdim=True).values, ptr_m.new_zeros(())
        )
        exp_ptr = torch.exp((ptr_m - ptr_max).clamp(-60.0, 20.0)) * tok_valid.to(acc_dt)
        p_ptr = exp_ptr / exp_ptr.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        w_kp = (p_slot.unsqueeze(-1) * p_ptr).reshape(B, K_cur * P)
        copy_probs_t = torch.zeros(B, self.vocab_size, device=dev, dtype=acc_dt)
        copy_probs_t.scatter_add_(1, top_tok_l.reshape(B, K_cur * P), w_kp)

        zeros_ev = torch.zeros_like(c_hit_t)
        ev_ch = torch.where(has_vis, c_hit_t, zeros_ev)
        ev_margin = torch.where(has_vis, ((s_max - s_null) / 8.0).clamp(-2.0, 2.0), zeros_ev)
        ev_ptr_top1 = torch.where(has_vis, copy_probs_t.max(dim=-1, keepdim=True).values, zeros_ev)
        lex_max_raw = cos_lex_avg.masked_fill(~vis, -1e4).max(dim=-1, keepdim=True).values
        ev_lex_max = torch.where(has_vis, lex_max_raw.clamp(-1.0, 1.0), zeros_ev)
        cont_mass = (
            (p_slot.unsqueeze(-1) * p_ptr * (eq1 | eq2).to(acc_dt))
            .sum(dim=(-2, -1))
            .unsqueeze(-1)
        )
        ev_cont = torch.where(has_vis, cont_mass, zeros_ev)
        ev_feat = torch.cat((ev_ch, ev_margin, ev_ptr_top1, ev_lex_max), dim=-1).to(dec_det.dtype)
        ev_feat_5 = torch.cat(
            (ev_ch, ev_margin, ev_ptr_top1, ev_lex_max, ev_cont), dim=-1
        ).to(dec_det.dtype)

        gate_in = torch.cat((dec_det, (state.last_u_q - 0.5).to(dec_det.dtype), ev_feat), dim=-1)
        g_copy_logit = (
            self.copy_gate_fc2(F.silu(self.copy_gate_fc1(gate_in))).to(acc_dt)
            + self.copy_ev_fc2(F.silu(self.copy_ev_fc1(ev_feat_5))).to(acc_dt)
        )
        g_copy_t = torch.sigmoid(g_copy_logit) * has_vis.to(acc_dt)

        mem_emb = torch.matmul(copy_probs_t, tok_emb_weight.detach().to(acc_dt)).to(dec_det.dtype)
        mem_gate = c_hit_t.to(dec_det.dtype) * has_vis.to(dec_det.dtype)
        mem_res_t = mem_gate * self.mem_read_fc2(
            F.silu(self.mem_read_fc1(self.mem_read_norm(mem_emb)))
        )
        return mem_res_t, copy_probs_t, c_hit_t, g_copy_t
