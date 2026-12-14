"""
Calcite v8 Chunk-Cadence Unified Slot Memory (`calcite_v8/slot_memory.py`).

Replaces the 1,925-line, 12-MLP, 2-Conv1d per-byte `DensePtrV6Store` with ONE deep,
chunk-cadence primitive (~280 lines, 0 Conv1ds, 0 salience MLPs, 0 miss MLPs):
1. **Byte Push (`O(1)` lookup, 0 matmuls):** learned per-byte salience `Embedding(V, 2)`
   weights deterministic 3/4-gram hash sketches into rolling `ring_z_w / ring_z_q` + `ring_tok`.
2. **Mid-Trunk Query & Write (`M` chunks, `~5x` less frequent than per-byte):**
   At layer `L/2`, queries fixed `Ring512` via `[lexical 3/4-gram | semantic key]`,
   computes contrastive null sink `c_hit`, and **injects top-K latent slot values directly
   into the trunk residual stream** (enabling multi-hop reasoning over distant context).
   Then writes chunk `m`'s key, latent value, and `P=20` raw byte payload using exact
   surprise-gated eviction driven by lower-trunk `DeltaProduct` surprise `u_mid`.
3. **Zero-Conv Byte Copy (`K=4` already-fetched payloads only):**
   At byte decoding, never scans `Ring512`. Scores only the `K=4` cached `20`-byte payloads
   via `ptr_tok_emb + ptr_pos_emb` + exact 1/2/3-byte suffix continuation lock-on + 1 tiny
   scalar `copy_gate_proj`, then mixes in exact log-probability space.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm
from calcite_v5.semantic_store import _compute_surprise_eviction_lifetime_jit
from calcite_v7.recurrent import _acc_dtype_for, fast_rms_norm


@dataclass
class SlotMemoryChunkCache:
    """Chunk-level retrieval cache carried from mid-trunk `L/2` to byte-level copy head."""

    top_payload: torch.Tensor  # (B, M, K, P) int16
    p_slot: torch.Tensor       # (B, M, K) acc_dt
    c_hit: torch.Tensor        # (B, M, 1) acc_dt
    has_vis: torch.Tensor      # (B, M, 1) acc_dt
    lex_max: torch.Tensor      # (B, M, 1) acc_dt


@dataclass
class SlotMemoryStreamState:
    k_lex: torch.Tensor            # (B, cap, 2*d_lex_h) model dtype
    k_sem: torch.Tensor            # (B, cap, d_sem) model dtype
    v_slot: torch.Tensor           # (B, cap, d_val) model dtype
    payload_tok: torch.Tensor      # (B, cap, P) int16
    b_slot: torch.Tensor           # (B, cap) acc_dt
    evict_score: torch.Tensor      # (B, cap) acc_dt
    write_chunk_pos: torch.Tensor  # (B, cap) int32
    write_byte_pos: torch.Tensor   # (B, cap) int32
    valid_slot: torch.Tensor       # (B, cap) bool
    ring_z_w: torch.Tensor         # (B, W_w, 2*d_lex_h) model dtype (chronological)
    ring_z_q: torch.Tensor         # (B, W_q, 2*d_lex_h) model dtype (chronological)
    ring_tok: torch.Tensor         # (B, P) int16 (chronological)
    # Current chunk's cached top-K retrieval for `nofire` byte copy steps (0 Ring scans!)
    cur_top_payload: torch.Tensor  # (B, K, P) int16
    cur_p_slot: torch.Tensor       # (B, K) acc_dt
    cur_c_hit: torch.Tensor        # (B, 1) acc_dt
    cur_has_vis: torch.Tensor      # (B, 1) acc_dt
    cur_lex_max: torch.Tensor      # (B, 1) acc_dt
    n_fill: int = 0
    chunk_seen: int = 0
    byte_pos: int = 0

    def memory_bytes(self) -> int:
        b = max(1, int(self.ring_tok.size(0)))
        total = 0
        for t in (
            self.k_lex,
            self.k_sem,
            self.v_slot,
            self.payload_tok,
            self.b_slot,
            self.evict_score,
            self.write_chunk_pos,
            self.write_byte_pos,
            self.valid_slot,
            self.ring_z_w,
            self.ring_z_q,
            self.ring_tok,
            self.cur_top_payload,
            self.cur_p_slot,
            self.cur_c_hit,
            self.cur_has_vis,
            self.cur_lex_max,
        ):
            total += int(t.numel() * t.element_size())
        return total // b

    def clone(self) -> "SlotMemoryStreamState":
        return SlotMemoryStreamState(
            k_lex=self.k_lex.clone(),
            k_sem=self.k_sem.clone(),
            v_slot=self.v_slot.clone(),
            payload_tok=self.payload_tok.clone(),
            b_slot=self.b_slot.clone(),
            evict_score=self.evict_score.clone(),
            write_chunk_pos=self.write_chunk_pos.clone(),
            write_byte_pos=self.write_byte_pos.clone(),
            valid_slot=self.valid_slot.clone(),
            ring_z_w=self.ring_z_w.clone(),
            ring_z_q=self.ring_z_q.clone(),
            ring_tok=self.ring_tok.clone(),
            cur_top_payload=self.cur_top_payload.clone(),
            cur_p_slot=self.cur_p_slot.clone(),
            cur_c_hit=self.cur_c_hit.clone(),
            cur_has_vis=self.cur_has_vis.clone(),
            cur_lex_max=self.cur_lex_max.clone(),
            n_fill=int(self.n_fill),
            chunk_seen=int(self.chunk_seen),
            byte_pos=int(self.byte_pos),
        )


class ChunkSlotMemory(nn.Module):
    """Unified chunk-cadence mid-trunk slot memory + zero-conv verbatim byte pointer."""

    def __init__(
        self,
        d_model: int,
        d_byte: int,
        vocab_size: int = 259,
        n_surp: int = 3,
        d_lex_h: int = 24,
        d_sem: int = 20,
        d_val: int = 32,
        d_ptr: int = 16,
        payload_len: int = 20,
        write_win: int = 64,
        query_win: int = 40,
        top_k: int = 4,
        min_byte_lag: int = 24,
        max_entries: int | None = 512,
        hash_buckets: int = 4096,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_byte = int(d_byte)
        self.vocab_size = int(vocab_size)
        self.n_surp = int(max(1, n_surp))
        self.d_lex_h = int(d_lex_h)
        self.lex_dim = 2 * self.d_lex_h
        self.d_sem = int(d_sem)
        self.d_val = int(d_val)
        self.d_ptr = int(d_ptr)
        self.payload_len = int(payload_len)
        self.write_win = int(write_win)
        self.query_win = int(query_win)
        self.top_k = int(top_k)
        self.min_byte_lag = int(min_byte_lag)
        self.max_entries = int(max_entries) if max_entries is not None else None
        self.hash_buckets = int(hash_buckets)

        # Deterministic unit n-gram hash tables (0 learned params, pure OOD lexical keys)
        g = torch.Generator().manual_seed(1337808)
        t3 = F.normalize(torch.randn(self.hash_buckets, self.d_lex_h, generator=g), dim=-1)
        t4 = F.normalize(torch.randn(self.hash_buckets, self.d_lex_h, generator=g), dim=-1)
        self.register_buffer("ng_table_3", t3, persistent=True)
        self.register_buffer("ng_table_4", t4, persistent=True)

        # 1. Zero-matmul per-byte salience lookup (replaces 4 MLPs: sal_w/q fc1/2)
        self.byte_sal_w = nn.Embedding(self.vocab_size, 2)
        self.byte_sal_q = nn.Embedding(self.vocab_size, 2)
        nn.init.zeros_(self.byte_sal_w.weight)
        nn.init.zeros_(self.byte_sal_q.weight)

        # 2. Mid-trunk semantic key/query + latent value read/write (single linear projections)
        self.mid_norm = V5RMSNorm(self.d_model)
        self.sem_k_proj = nn.Linear(self.d_model, self.d_sem, bias=False)
        self.sem_q_proj = nn.Linear(self.d_model, self.d_sem, bias=False)
        self.val_in_proj = nn.Linear(self.d_model, self.d_val, bias=False)
        self.val_out_proj = nn.Linear(self.d_val, self.d_model, bias=False)
        self.miss_vec = nn.Parameter(torch.empty(self.d_model, dtype=torch.float32))
        self.surp_bias_proj = nn.Linear(self.n_surp, 1, bias=True)

        # 3. Causal Conv1d verbatim byte pointer head (runs ONLY on K=4 cached payloads at chunk cadence, 0 B RAM!)
        self.ptr_tok_emb = nn.Embedding(self.vocab_size, self.d_ptr)
        self.ptr_pos_emb = nn.Embedding(self.payload_len, self.d_ptr)
        self.ptr_conv1 = nn.Conv1d(self.d_ptr, self.d_ptr, kernel_size=5, padding=0, bias=True)
        self.ptr_conv2 = nn.Conv1d(self.d_ptr, self.d_ptr, kernel_size=3, padding=0, bias=True)
        self.ptr_q_norm = V5RMSNorm(self.d_byte)
        self.ptr_q_proj = nn.Linear(self.d_byte, self.d_ptr, bias=False)
        # OOD-proof nonlinear evidence-primary + bounded-context copy gate (`min(shape) <= 16 < 32` -> 100% AdamW)
        self.copy_ev_fc1 = nn.Linear(4, 16, bias=True)
        self.copy_ev_fc2 = nn.Linear(16, 1, bias=True)
        self.copy_ctx_norm = V5RMSNorm(self.d_byte)
        self.copy_ctx_proj = nn.Linear(self.d_byte, 1, bias=False)

        # 4. Scalar calibration parameters
        self.lex_scale_logit = nn.Parameter(torch.tensor([9.0, 10.0], dtype=torch.float32))
        self.sem_scale_logit = nn.Parameter(torch.tensor(3.0, dtype=torch.float32))
        self.ptr_scale_logit = nn.Parameter(torch.tensor(10.0, dtype=torch.float32))
        self.cont_match_logit = nn.Parameter(torch.tensor(3.0, dtype=torch.float32))
        self.null_bias = nn.Parameter(torch.tensor(4.5, dtype=torch.float32))
        self.null_len_logit = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.recency_logit = nn.Parameter(torch.tensor(3.5, dtype=torch.float32))
        self.mem_gate_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        with torch.no_grad():
            nn.init.normal_(self.val_out_proj.weight, std=0.02)
            nn.init.normal_(self.miss_vec, std=0.02)
            nn.init.normal_(self.surp_bias_proj.weight, std=0.02)
            nn.init.zeros_(self.surp_bias_proj.bias)
            nn.init.normal_(self.ptr_tok_emb.weight, std=0.05)
            nn.init.normal_(self.ptr_pos_emb.weight, std=0.05)
            nn.init.normal_(self.ptr_conv1.weight, std=0.04)
            nn.init.zeros_(self.ptr_conv1.bias)
            nn.init.normal_(self.ptr_conv2.weight, std=0.04)
            nn.init.zeros_(self.ptr_conv2.bias)
            nn.init.normal_(self.copy_ev_fc1.weight, std=0.25)
            nn.init.zeros_(self.copy_ev_fc1.bias)
            nn.init.normal_(self.copy_ev_fc2.weight, std=0.1)
            nn.init.constant_(self.copy_ev_fc2.bias, -0.8)
            nn.init.normal_(self.copy_ctx_proj.weight, std=0.02)

    def _compute_payload_ptr_keys(self, pay_ids: torch.Tensor) -> torch.Tensor:
        """
        Causal 2-layer Conv1d payload pointer keys (`receptive field = 7 bytes` inside payload)
        so `q_ptr` can lock onto the FIRST byte after a separator (`is `, `-> `, `: `) even on
        paraphrased queries where `eq1 = eq2 = eq3 = 0`. Runs ONLY on `K=4` cached payloads (`0 B` RAM).
        `pay_ids`: `(*leading, P)` -> returns `(*leading, P, d_ptr)` unit vectors.
        """
        orig_shape = pay_ids.shape
        P = orig_shape[-1]
        pay_l = pay_ids.long().clamp(0, self.vocab_size - 1)
        emb = self.ptr_tok_emb(pay_l) + self.ptr_pos_emb.weight.view(*([1] * (pay_l.ndim - 1)), P, self.d_ptr)
        n_rows = int(emb.numel() // (P * self.d_ptr))
        x = emb.reshape(n_rows, P, self.d_ptr).transpose(1, 2).contiguous()  # (N, d_ptr, P)
        # Causal left-only conv (k=5 -> pad left 4; k=3 -> pad left 2)
        h1 = F.silu(self.ptr_conv1(F.pad(x, (4, 0))))
        h2 = self.ptr_conv2(F.pad(h1, (2, 0)))
        out = (x + h2).transpose(1, 2).reshape(*orig_shape, self.d_ptr)
        return self._safe_unit(out)

    @staticmethod
    def _safe_unit(x: torch.Tensor) -> torch.Tensor:
        acc_dt = _acc_dtype_for(x.dtype)
        xf = x.to(acc_dt)
        nrm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True).clamp(min=1e-6)
        return (xf / nrm).to(x.dtype)

    def _ngram_vecs_batch(
        self,
        token_ids: torch.Tensor,
        dtype: torch.dtype,
        init_ring_tok: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = token_ids.shape
        dev = token_ids.device
        if init_ring_tok is None:
            pad3 = torch.zeros((B, 3), device=dev, dtype=torch.long)
        else:
            pad3 = init_ring_tok[:, -3:].to(device=dev, dtype=torch.long)
        ext = torch.cat((pad3, token_ids.long()), dim=1)  # (B, T + 3)
        t0 = ext[:, 3:]
        t1 = ext[:, 2:-1]
        t2 = ext[:, 1:-2]
        t3 = ext[:, :-3]

        v3 = (t0 >= 3) & (t1 >= 3) & (t2 >= 3)
        v4 = v3 & (t3 >= 3)
        h3 = (t0 * 1009 + t1 * 263 + t2 * 67 + 17) % self.hash_buckets
        h4 = (t0 * 131071 + t1 * 4099 + t2 * 257 + t3 * 31 + 53) % self.hash_buckets

        u3 = self.ng_table_3[h3].to(dtype) * v3.unsqueeze(-1).to(dtype)
        u4 = self.ng_table_4[h4].to(dtype) * v4.unsqueeze(-1).to(dtype)
        # Return (t0, t1, t2) = most recent 3 observed bytes AFTER observing token_ids[:, t]
        # so eq1 matches pay[p-1] == tok[t] to predict pay[p] == tok[t+1].
        return u3, u4, t0, t1, t2, ext

    def _compute_byte_z_batch(
        self,
        token_ids: torch.Tensor,
        dtype: torch.dtype,
        init_ring_tok: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u3, u4, prev1, prev2, prev3, ext_tok = self._ngram_vecs_batch(
            token_ids, dtype, init_ring_tok=init_ring_tok
        )
        tok_clamped = token_ids.long().clamp(0, self.vocab_size - 1)
        sw = torch.sigmoid(self.byte_sal_w(tok_clamped)).to(dtype)
        sq = torch.sigmoid(self.byte_sal_q(tok_clamped)).to(dtype)
        z_w = torch.cat((sw[..., 0:1] * u3, sw[..., 1:2] * u4), dim=-1)
        z_q = torch.cat((sq[..., 0:1] * u3, sq[..., 1:2] * u4), dim=-1)
        return z_w, z_q, prev1, prev2, prev3, ext_tok

    @staticmethod
    def _rolling_mean_exact(
        z_seq: torch.Tensor,
        win: int,
        init_ring: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact sliding-window mean matching chronological ring `.mean(dim=1)` to FP64 < 1e-14."""
        B, T, D = z_seq.shape
        acc_dt = _acc_dtype_for(z_seq.dtype)
        if init_ring is None:
            pad = torch.zeros((B, win - 1, D), device=z_seq.device, dtype=z_seq.dtype)
        else:
            pad = init_ring[:, 1:, :].to(z_seq.dtype)
        ext = torch.cat((pad, z_seq), dim=1)  # (B, T + win - 1, D)
        if acc_dt == torch.float64:
            # Exact window unfold sum avoids cumulative cancellation in FP64 parity checks
            pooled = ext.to(acc_dt).unfold(1, win, 1).mean(dim=-1)
        else:
            cs = torch.cat(
                (
                    torch.zeros((B, 1, D), device=z_seq.device, dtype=acc_dt),
                    ext.to(acc_dt).cumsum(dim=1),
                ),
                dim=1,
            )
            pooled = (cs[:, win:, :] - cs[:, :-win, :]) / float(win)
        final_ring = ext[:, -win:, :].contiguous()
        return pooled, final_ring

    def query_and_write_mid_trunk(
        self,
        h_mid: torch.Tensor,
        u_mid: torch.Tensor,
        token_ids: torch.Tensor,
        gather_pos: torch.Tensor,
        valid_chunk: torch.Tensor,
        *,
        state: SlotMemoryStreamState | None = None,
        byte_offset_base: int = 0,
        chunk_offset_base: int = 0,
    ) -> tuple[
        torch.Tensor,
        SlotMemoryChunkCache,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        """
        Mid-trunk (`L/2`) chunk-cadence query + residual injection + causal Ring write.
        Returns `(delta_h (B, M, D), cache, prev1, prev2, prev3, write_pack)`.
        """
        B, M, _ = h_mid.shape
        dev = h_mid.device
        dt = h_mid.dtype
        acc_dt = _acc_dtype_for(dt)
        d_h = self.d_lex_h
        P = self.payload_len

        init_rt = state.ring_tok if state is not None else None
        init_zw = state.ring_z_w if state is not None else None
        init_zq = state.ring_z_q if state is not None else None

        z_w_all, z_q_all, prev1, prev2, prev3, _ = self._compute_byte_z_batch(
            token_ids, dt, init_ring_tok=init_rt
        )
        pool_w_all, final_zw = self._rolling_mean_exact(z_w_all, self.write_win, init_ring=init_zw)
        pool_q_all, final_zq = self._rolling_mean_exact(z_q_all, self.query_win, init_ring=init_zq)

        g_lex = gather_pos.unsqueeze(-1).expand(B, M, self.lex_dim)
        pw_c = torch.gather(pool_w_all, 1, g_lex)
        pq_c = torch.gather(pool_q_all, 1, g_lex)
        k_lex_new = torch.cat((self._safe_unit(pw_c[..., :d_h]), self._safe_unit(pw_c[..., d_h:])), dim=-1).to(dt)
        q_lex_c = torch.cat((self._safe_unit(pq_c[..., :d_h]), self._safe_unit(pq_c[..., d_h:])), dim=-1).to(acc_dt)

        # Build chunk-aligned 20-byte payloads `ring_tok` at `gather_pos`
        tok16 = token_ids.to(torch.int16)
        if init_rt is None:
            pad_p = torch.zeros((B, P - 1), device=dev, dtype=torch.int16)
        else:
            pad_p = init_rt[:, 1:].to(device=dev, dtype=torch.int16)
        tok_ext = torch.cat((pad_p, tok16), dim=1)  # (B, T + P - 1)
        final_rt = tok_ext[:, -P:].contiguous()
        off_p = torch.arange(P, device=dev, dtype=torch.long).view(1, 1, P)
        pay_idx = gather_pos.unsqueeze(-1) + off_p  # (B, M, P)
        payload_new = torch.gather(tok_ext.unsqueeze(1).expand(B, M, tok_ext.size(1)), 2, pay_idx)

        # Mid-trunk projections (live gradients!)
        hn = fast_rms_norm(h_mid, self.mid_norm)
        k_sem_new = self._safe_unit(self.sem_k_proj(hn)).to(dt)
        q_sem_c = self._safe_unit(self.sem_q_proj(hn)).to(acc_dt)
        v_slot_new = self.val_in_proj(hn).to(dt)

        u_a = u_mid.detach().to(acc_dt)
        b_slot_new = 1.2 * torch.tanh(
            self.surp_bias_proj((u_a - 0.5).to(dt)).squeeze(-1).to(acc_dt)
        )
        evict_new = u_a.mean(dim=-1) + 0.5 * torch.sigmoid(b_slot_new.detach())

        w_chunk_new = (
            torch.arange(M, device=dev, dtype=torch.long).unsqueeze(0).expand(B, M)
            + int(chunk_offset_base)
        )
        w_byte_new = gather_pos.long() + int(byte_offset_base)

        # Concatenate optional existing streaming ring prefix for split prefill parity
        if state is not None and state.n_fill > 0:
            n_pre = int(state.n_fill)
            k_lex_all = torch.cat((state.k_lex[:, :n_pre].to(dt), k_lex_new), dim=1)
            k_sem_all = torch.cat((state.k_sem[:, :n_pre].to(dt), k_sem_new), dim=1)
            v_slot_all = torch.cat((state.v_slot[:, :n_pre].to(dt), v_slot_new), dim=1)
            pay_all = torch.cat((state.payload_tok[:, :n_pre], payload_new), dim=1)
            b_slot_all = torch.cat((state.b_slot[:, :n_pre].to(acc_dt), b_slot_new), dim=1)
            evict_all = torch.cat((state.evict_score[:, :n_pre].to(acc_dt), evict_new), dim=1)
            w_chunk_all = torch.cat((state.write_chunk_pos[:, :n_pre].long(), w_chunk_new), dim=1)
            w_byte_all = torch.cat((state.write_byte_pos[:, :n_pre].long(), w_byte_new), dim=1)
            valid_all = torch.cat((state.valid_slot[:, :n_pre], valid_chunk), dim=1)
        else:
            n_pre = 0
            k_lex_all = k_lex_new
            k_sem_all = k_sem_new
            v_slot_all = v_slot_new
            pay_all = payload_new
            b_slot_all = b_slot_new
            evict_all = evict_new
            w_chunk_all = w_chunk_new
            w_byte_all = w_byte_new
            valid_all = valid_chunk

        S_tot = k_lex_all.size(1)

        # Strict causal visibility at chunk cadence (`M` queries x `S_tot` keys)
        cur_c = w_chunk_new.unsqueeze(-1)  # (B, M, 1)
        cur_b = w_byte_new.unsqueeze(-1)   # (B, M, 1)
        vis = (
            valid_all.unsqueeze(1)
            & (w_chunk_all.unsqueeze(1) < cur_c)
            & (w_byte_all.unsqueeze(1) <= (cur_b - self.min_byte_lag))
        )
        if self.max_entries is not None and S_tot > self.max_entries:
            evict_at = _compute_surprise_eviction_lifetime_jit(
                evict_all.detach().cpu(), valid_all.detach().cpu(), self.max_entries
            ).to(dev)
            # `evict_at` is in local sequence index `0..S_tot-1`; query `m` reads BEFORE write at `n_pre + m`,
            # so victim evicted when writing `m` (`evict_at == q_loc`) is still visible to `q_loc`.
            q_loc = torch.arange(n_pre, n_pre + M, device=dev, dtype=torch.long).view(1, M, 1)
            vis = vis & (evict_at.unsqueeze(1) >= q_loc)

        # Scoring (lexical 3/4-gram + positive semantic cosine + surprise prior)
        cos3 = torch.bmm(q_lex_c[..., :d_h], k_lex_all[..., :d_h].to(acc_dt).transpose(1, 2))
        cos4 = torch.bmm(q_lex_c[..., d_h:], k_lex_all[..., d_h:].to(acc_dt).transpose(1, 2))
        cos_sem = torch.bmm(q_sem_c, k_sem_all.to(acc_dt).transpose(1, 2))

        lex_scales = F.softplus(self.lex_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        s_sem = F.softplus(self.sem_scale_logit.to(acc_dt)).clamp(0.0, 6.0)
        null_base = self.null_bias.to(acc_dt).clamp(-4.0, 14.0)
        null_len_c = F.softplus(self.null_len_logit.to(acc_dt)).clamp(0.20, 0.90)
        gamma_rec = 4.0 * F.softplus(self.recency_logit.to(acc_dt)).clamp(0.0, 7.0)

        cos_sem_pos = F.softplus(6.0 * (cos_sem - 0.20)) / 6.0
        b_w = b_slot_all.unsqueeze(1)
        sim = lex_scales[0] * cos3 + lex_scales[1] * cos4 + s_sem * cos_sem_pos + b_w

        n_vis = vis.sum(dim=-1, keepdim=True).to(acc_dt)
        has_vis = (n_vis > 0.5).to(acc_dt)
        s_null = null_base + null_len_c * torch.sqrt(torch.log1p(n_vis))

        sim_m = sim.masked_fill(~vis, -1e4)
        s_max = torch.where(n_vis > 0.5, sim_m.max(dim=-1, keepdim=True).values, s_null)
        m_hit = torch.maximum(s_null, s_max).detach()
        exp_null = torch.exp((s_null - m_hit).clamp(-60.0, 20.0))
        exp_sim = torch.exp((sim_m - m_hit).clamp(-60.0, 20.0)) * vis.to(acc_dt)
        sum_sim = exp_sim.sum(dim=-1, keepdim=True)
        c_hit = (sum_sim / (exp_null + sum_sim).clamp(min=1e-6)).clamp(0.0, 1.0) * has_vis

        cos_lex_avg = 0.5 * (cos3 + cos4)
        lex_max = torch.where(
            n_vis > 0.5,
            cos_lex_avg.masked_fill(~vis, -1.0).max(dim=-1, keepdim=True).values,
            torch.zeros_like(s_null),
        ).clamp(-1.0, 1.0)

        rel_pos = (
            w_chunk_all.unsqueeze(1).to(acc_dt) / cur_c.clamp(min=1).to(acc_dt)
        ).clamp(0.0, 1.0)
        mg = torch.sigmoid(16.0 * (cos_lex_avg - 0.24)) * torch.sigmoid(1.5 * (b_w + 1.0))
        sr = (sim + gamma_rec * mg * rel_pos).masked_fill(~vis, -1e4)

        k_cur = min(self.top_k, S_tot)
        top_vals, top_idx = torch.topk(sr, k=k_cur, dim=-1)  # (B, M, k_cur)
        top_vis = torch.gather(vis, -1, top_idx)
        tv_m = top_vals.masked_fill(~top_vis, -1e4)
        tv_max = torch.where(
            top_vis.any(dim=-1, keepdim=True),
            tv_m.max(dim=-1, keepdim=True).values,
            torch.zeros_like(s_null),
        )
        p_raw = torch.exp((tv_m - tv_max).clamp(-60.0, 20.0)) * top_vis.to(acc_dt)
        p_slot = p_raw / p_raw.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # (B, M, k_cur)

        # Gather top-K latent values -> INJECT DIRECTLY INTO MID-TRUNK RESIDUAL STREAM
        v_flat = v_slot_all.unsqueeze(1).expand(B, M, S_tot, self.d_val)
        v_top = torch.gather(
            v_flat, 2, top_idx.unsqueeze(-1).expand(B, M, k_cur, self.d_val)
        )
        v_ret = (p_slot.to(dt).unsqueeze(-1) * v_top).sum(dim=2)  # (B, M, d_val)
        mem_scale = (c_hit * torch.sigmoid(self.mem_gate_logit.to(acc_dt))).to(dt)
        miss_scale = ((1.0 - c_hit).pow(2) * has_vis).to(dt)
        delta_h = (
            mem_scale * self.val_out_proj(v_ret)
            + miss_scale * self.miss_vec.to(dt).view(1, 1, self.d_model)
        ) * valid_chunk.unsqueeze(-1).to(dt)

        # Gather top-K payloads for zero-conv byte copy (pad K if S_tot < top_k)
        pay_flat = pay_all.unsqueeze(1).expand(B, M, S_tot, P)
        top_pay = torch.gather(pay_flat, 2, top_idx.unsqueeze(-1).expand(B, M, k_cur, P))
        if k_cur < self.top_k:
            pad_k = self.top_k - k_cur
            top_pay = F.pad(top_pay, (0, 0, 0, pad_k), value=0)
            p_slot = F.pad(p_slot, (0, pad_k), value=0.0)

        cache = SlotMemoryChunkCache(
            top_payload=top_pay,
            p_slot=p_slot,
            c_hit=c_hit,
            has_vis=has_vis,
            lex_max=lex_max,
        )
        write_pack = {
            "k_lex": k_lex_new,
            "k_sem": k_sem_new,
            "v_slot": v_slot_new,
            "payload_tok": payload_new,
            "b_slot": b_slot_new,
            "evict_score": evict_new,
            "write_chunk_pos": w_chunk_new,
            "write_byte_pos": w_byte_new,
            "final_zw": final_zw,
            "final_zq": final_zq,
            "final_rt": final_rt,
        }
        return delta_h, cache, prev1, prev2, prev3, write_pack

    def _copy_and_fuse_core(
        self,
        lm_logits: torch.Tensor,
        dec_pre: torch.Tensor,
        top_pay: torch.Tensor,
        ptr_k: torch.Tensor,
        p_slot: torch.Tensor,
        c_hit: torch.Tensor,
        has_vis: torch.Tensor,
        lex_max: torch.Tensor,
        prev1: torch.Tensor,
        prev2: torch.Tensor,
        prev3: torch.Tensor,
    ) -> torch.Tensor:
        B, T, V = lm_logits.shape
        K = self.top_k
        P = self.payload_len
        dt = dec_pre.dtype
        acc_dt = _acc_dtype_for(dt)

        pay_l = top_pay.long().clamp(0, self.vocab_size - 1)
        dec_d = dec_pre.detach()
        q_ptr = self._safe_unit(self.ptr_q_proj(fast_rms_norm(dec_d, self.ptr_q_norm))).to(acc_dt)

        ptr_scale = F.softplus(self.ptr_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        cont_scale = F.softplus(self.cont_match_logit.to(acc_dt)).clamp(0.0, 10.0)

        ptr_lg = torch.einsum("btd,btkpd->btkp", q_ptr, ptr_k.to(acc_dt)) * ptr_scale

        # Exact 1/2/3-byte suffix continuation lock-on (whitespace eq1 masked as in DensePtrV6)
        pay_m1 = F.pad(pay_l[..., :-1], (1, 0), value=0)
        pay_m2 = F.pad(pay_l[..., :-2], (2, 0), value=0)
        pay_m3 = F.pad(pay_l[..., :-3], (3, 0), value=0)
        p1 = prev1.view(B, T, 1, 1)
        p2 = prev2.view(B, T, 1, 1)
        p3 = prev3.view(B, T, 1, 1)
        p1_raw = p1 - 3
        p1_ws = (p1 >= 3) & ((p1_raw == 0x20) | ((p1_raw >= 0x09) & (p1_raw <= 0x0D)))
        eq1_any = (pay_m1 == p1) & (p1 >= 3)
        eq1 = eq1_any & (~p1_ws)
        eq2 = eq1_any & (pay_m2 == p2) & (p2 >= 3)
        eq3 = eq2 & (pay_m3 == p3) & (p3 >= 3)
        ptr_lg = ptr_lg + cont_scale * (
            eq1.to(acc_dt) + 1.5 * eq2.to(acc_dt) + 2.0 * eq3.to(acc_dt)
        )

        valid_tok = pay_l > 0
        pl_m = ptr_lg.masked_fill(~valid_tok, -1e4)
        pl_max = torch.where(
            valid_tok.any(dim=-1, keepdim=True),
            pl_m.max(dim=-1, keepdim=True).values,
            torch.zeros((B, T, K, 1), device=lm_logits.device, dtype=acc_dt),
        )
        p_pos = torch.exp((pl_m - pl_max).clamp(-60.0, 20.0)) * valid_tok.to(acc_dt)
        p_pos = p_pos / p_pos.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        w_kp = p_slot.unsqueeze(-1) * p_pos  # (B, T, K, P)

        # Scatter copy distribution over vocab `V`
        copy_probs = torch.zeros((B, T, V), device=lm_logits.device, dtype=acc_dt)
        copy_probs = copy_probs.scatter_add(2, pay_l.reshape(B, T, K * P), w_kp.reshape(B, T, K * P))
        ptr_top1 = copy_probs.max(dim=-1, keepdim=True).values
        cont_mass = (w_kp * (eq1 | eq2).to(acc_dt)).sum(dim=(-1, -2)).unsqueeze(-1)

        ev4 = torch.cat(
            (c_hit.to(dt), ptr_top1.to(dt), cont_mass.to(dt), lex_max.to(dt)), dim=-1
        )
        ev_logit = self.copy_ev_fc2(F.silu(self.copy_ev_fc1(ev4))).to(acc_dt)
        ctx_logit = 1.5 * torch.tanh(
            self.copy_ctx_proj(fast_rms_norm(dec_d, self.copy_ctx_norm)).to(acc_dt)
        )
        g_copy = torch.sigmoid(ev_logit + ctx_logit) * has_vis
        return self._fuse_logits(lm_logits, copy_probs, c_hit, g_copy)

    def read_copy_and_fuse_batch(
        self,
        lm_logits: torch.Tensor,
        dec_pre: torch.Tensor,
        slot_idx: torch.Tensor,
        cache: SlotMemoryChunkCache,
        prev1: torch.Tensor,
        prev2: torch.Tensor,
        prev3: torch.Tensor,
        *,
        has_chunk: torch.Tensor | None = None,
        state: SlotMemoryStreamState | None = None,
    ) -> torch.Tensor:
        """
        Causal-Conv1d byte pointer over ONLY the `K=4` chunk-cached payloads -> exact log-space fuse.
        Computes pointer keys strictly at CHUNK cadence `(B, M, K, P, d_ptr)` (~5x fewer ops!).
        """
        B, T, _ = lm_logits.shape
        K = self.top_k
        P = self.payload_len
        dt = dec_pre.dtype
        acc_dt = _acc_dtype_for(dt)

        # Chunk-cadence causal Conv1d pointer keys (`M` instead of `T` -> ~5x cheaper!)
        pk_chunk = self._compute_payload_ptr_keys(cache.top_payload).to(dt)

        # Broadcast chunk-level top-K cache to byte positions `T`
        idx_k = slot_idx.unsqueeze(-1).expand(B, T, K)
        idx_kp = slot_idx.view(B, T, 1, 1).expand(B, T, K, P)
        idx_kpd = slot_idx.view(B, T, 1, 1, 1).expand(B, T, K, P, self.d_ptr)
        idx_1 = slot_idx.unsqueeze(-1)

        top_pay = torch.gather(cache.top_payload, 1, idx_kp)  # (B, T, K, P)
        ptr_k = torch.gather(pk_chunk, 1, idx_kpd)            # (B, T, K, P, d_ptr)
        p_slot = torch.gather(cache.p_slot, 1, idx_k)         # (B, T, K)
        c_hit = torch.gather(cache.c_hit, 1, idx_1)           # (B, T, 1)
        has_vis = torch.gather(cache.has_vis, 1, idx_1)       # (B, T, 1)
        lex_max = torch.gather(cache.lex_max, 1, idx_1)       # (B, T, 1)

        if state is not None and has_chunk is not None:
            hc_1 = has_chunk.unsqueeze(-1)
            hc_k = has_chunk.unsqueeze(-1)
            hc_kp = has_chunk.view(B, T, 1, 1)
            hc_kpd = has_chunk.view(B, T, 1, 1, 1)
            pk_st = self._compute_payload_ptr_keys(state.cur_top_payload).to(dt)
            top_pay = torch.where(hc_kp, top_pay, state.cur_top_payload.unsqueeze(1).expand(B, T, K, P))
            ptr_k = torch.where(hc_kpd, ptr_k, pk_st.unsqueeze(1).expand(B, T, K, P, self.d_ptr))
            p_slot = torch.where(hc_k, p_slot, state.cur_p_slot.to(acc_dt).unsqueeze(1).expand(B, T, K))
            c_hit = torch.where(hc_1, c_hit, state.cur_c_hit.to(acc_dt).unsqueeze(1).expand(B, T, 1))
            has_vis = torch.where(hc_1, has_vis, state.cur_has_vis.to(acc_dt).unsqueeze(1).expand(B, T, 1))
            lex_max = torch.where(hc_1, lex_max, state.cur_lex_max.to(acc_dt).unsqueeze(1).expand(B, T, 1))

        return self._copy_and_fuse_core(
            lm_logits, dec_pre, top_pay, ptr_k, p_slot, c_hit, has_vis, lex_max, prev1, prev2, prev3
        )

    @staticmethod
    def _fuse_logits(
        lm_logits: torch.Tensor,
        copy_probs: torch.Tensor,
        c_hit: torch.Tensor,
        g_copy: torch.Tensor,
    ) -> torch.Tensor:
        acc_dt = _acc_dtype_for(lm_logits.dtype)
        lm_logp = F.log_softmax(lm_logits.to(acc_dt), dim=-1)
        lam = (c_hit.to(acc_dt) * g_copy.to(acc_dt)).clamp(0.0, 0.995)
        log_1m = torch.log1p(-lam)
        base_term = lm_logp + log_1m
        cp = copy_probs.to(acc_dt).clamp(0.0, 1.0)
        has_cp = (cp > 0.0) & (lam > 0.0)
        log_cp = torch.log((lam * cp).clamp(min=1e-30))
        fused = torch.where(has_cp, torch.logaddexp(base_term, log_cp), base_term)
        return fused.to(lm_logits.dtype) if lm_logits.dtype == torch.float64 else fused.float()

    def init_stream_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> SlotMemoryStreamState:
        acc_dt = _acc_dtype_for(dtype)
        cap = max(1, int(self.max_entries)) if self.max_entries is not None else 1
        return SlotMemoryStreamState(
            k_lex=torch.zeros((batch_size, cap, self.lex_dim), device=device, dtype=dtype),
            k_sem=torch.zeros((batch_size, cap, self.d_sem), device=device, dtype=dtype),
            v_slot=torch.zeros((batch_size, cap, self.d_val), device=device, dtype=dtype),
            payload_tok=torch.zeros((batch_size, cap, self.payload_len), device=device, dtype=torch.int16),
            b_slot=torch.zeros((batch_size, cap), device=device, dtype=acc_dt),
            evict_score=torch.zeros((batch_size, cap), device=device, dtype=acc_dt),
            write_chunk_pos=torch.zeros((batch_size, cap), device=device, dtype=torch.int32),
            write_byte_pos=torch.zeros((batch_size, cap), device=device, dtype=torch.int32),
            valid_slot=torch.zeros((batch_size, cap), device=device, dtype=torch.bool),
            ring_z_w=torch.zeros((batch_size, self.write_win, self.lex_dim), device=device, dtype=dtype),
            ring_z_q=torch.zeros((batch_size, self.query_win, self.lex_dim), device=device, dtype=dtype),
            ring_tok=torch.zeros((batch_size, self.payload_len), device=device, dtype=torch.int16),
            cur_top_payload=torch.zeros((batch_size, self.top_k, self.payload_len), device=device, dtype=torch.int16),
            cur_p_slot=torch.zeros((batch_size, self.top_k), device=device, dtype=acc_dt),
            cur_c_hit=torch.zeros((batch_size, 1), device=device, dtype=acc_dt),
            cur_has_vis=torch.zeros((batch_size, 1), device=device, dtype=acc_dt),
            cur_lex_max=torch.zeros((batch_size, 1), device=device, dtype=acc_dt),
            n_fill=0,
            chunk_seen=0,
            byte_pos=0,
        )

    @torch.no_grad()
    def push_byte_step(
        self, token_t: torch.Tensor, state: SlotMemoryStreamState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`O(1)` byte push with zero matmuls; returns `(prev1, prev2, prev3)` before pushing `t0`."""
        dt = state.ring_z_w.dtype
        t0 = token_t.view(-1).long()
        t1 = state.ring_tok[:, -1].long()
        t2 = state.ring_tok[:, -2].long()
        t3 = state.ring_tok[:, -3].long()

        # Shift chronological ring_tok
        state.ring_tok[:, :-1].copy_(state.ring_tok[:, 1:].clone())
        state.ring_tok[:, -1].copy_(t0.to(torch.int16))

        v3 = (t0 >= 3) & (t1 >= 3) & (t2 >= 3)
        v4 = v3 & (t3 >= 3)
        h3 = (t0 * 1009 + t1 * 263 + t2 * 67 + 17) % self.hash_buckets
        h4 = (t0 * 131071 + t1 * 4099 + t2 * 257 + t3 * 31 + 53) % self.hash_buckets
        u3 = self.ng_table_3[h3].to(dt) * v3.unsqueeze(-1).to(dt)
        u4 = self.ng_table_4[h4].to(dt) * v4.unsqueeze(-1).to(dt)

        tc = t0.clamp(0, self.vocab_size - 1)
        sw = torch.sigmoid(self.byte_sal_w(tc)).to(dt)
        sq = torch.sigmoid(self.byte_sal_q(tc)).to(dt)
        zw = torch.cat((sw[:, 0:1] * u3, sw[:, 1:2] * u4), dim=-1)
        zq = torch.cat((sq[:, 0:1] * u3, sq[:, 1:2] * u4), dim=-1)

        state.ring_z_w[:, :-1, :].copy_(state.ring_z_w[:, 1:, :].clone())
        state.ring_z_w[:, -1, :].copy_(zw)
        state.ring_z_q[:, :-1, :].copy_(state.ring_z_q[:, 1:, :].clone())
        state.ring_z_q[:, -1, :].copy_(zq)
        # Return (t0, t1, t2) = most recent 3 observed bytes AFTER pushing t0
        return t0, t1, t2

    @torch.no_grad()
    def write_slot_to_state(
        self,
        k_lex_t: torch.Tensor,
        k_sem_t: torch.Tensor,
        v_slot_t: torch.Tensor,
        pay_t: torch.Tensor,
        b_slot_t: torch.Tensor,
        ev_t: torch.Tensor,
        chunk_idx: int,
        byte_idx: int,
        state: SlotMemoryStreamState,
    ) -> None:
        if self.max_entries is None:
            if state.n_fill == 0:
                state.k_lex = k_lex_t.unsqueeze(1).clone()
                state.k_sem = k_sem_t.unsqueeze(1).clone()
                state.v_slot = v_slot_t.unsqueeze(1).clone()
                state.payload_tok = pay_t.unsqueeze(1).clone()
                state.b_slot = b_slot_t.unsqueeze(1).clone()
                state.evict_score = ev_t.unsqueeze(1).clone()
                state.write_chunk_pos = torch.tensor([[chunk_idx]], device=k_lex_t.device, dtype=torch.int32)
                state.write_byte_pos = torch.tensor([[byte_idx]], device=k_lex_t.device, dtype=torch.int32)
                state.valid_slot = torch.ones((1, 1), device=k_lex_t.device, dtype=torch.bool)
            else:
                state.k_lex = torch.cat((state.k_lex, k_lex_t.unsqueeze(1)), dim=1)
                state.k_sem = torch.cat((state.k_sem, k_sem_t.unsqueeze(1)), dim=1)
                state.v_slot = torch.cat((state.v_slot, v_slot_t.unsqueeze(1)), dim=1)
                state.payload_tok = torch.cat((state.payload_tok, pay_t.unsqueeze(1)), dim=1)
                state.b_slot = torch.cat((state.b_slot, b_slot_t.unsqueeze(1)), dim=1)
                state.evict_score = torch.cat((state.evict_score, ev_t.unsqueeze(1)), dim=1)
                state.write_chunk_pos = torch.cat(
                    (state.write_chunk_pos, torch.tensor([[chunk_idx]], device=k_lex_t.device, dtype=torch.int32)),
                    dim=1,
                )
                state.write_byte_pos = torch.cat(
                    (state.write_byte_pos, torch.tensor([[byte_idx]], device=k_lex_t.device, dtype=torch.int32)),
                    dim=1,
                )
                state.valid_slot = torch.cat(
                    (state.valid_slot, torch.ones((1, 1), device=k_lex_t.device, dtype=torch.bool)),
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
                    torch.full((cap,), chunk_idx + 2, device=k_lex_t.device, dtype=torch.long),
                )
                idx = int(torch.argmin(tie_m).item())
            state.k_lex[:, idx] = k_lex_t
            state.k_sem[:, idx] = k_sem_t
            state.v_slot[:, idx] = v_slot_t
            state.payload_tok[:, idx] = pay_t
            state.b_slot[:, idx] = b_slot_t
            state.evict_score[:, idx] = ev_t
            state.write_chunk_pos[:, idx] = int(chunk_idx)
            state.write_byte_pos[:, idx] = int(byte_idx)
            state.valid_slot[:, idx] = True
        state.chunk_seen += 1

    @torch.no_grad()
    def query_and_write_chunk_step(
        self,
        h_mid_t: torch.Tensor,
        u_mid_t: torch.Tensor,
        chunk_idx: int,
        byte_idx: int,
        state: SlotMemoryStreamState,
    ) -> torch.Tensor:
        """
        Exact `O(1)` streaming mid-trunk chunk step (`B=1`).
        Queries existing ring, updates `cur_top_payload/cur_p_slot/cur_c_hit`, returns `delta_h`,
        then writes chunk `chunk_idx` into the ring.
        """
        dt = h_mid_t.dtype
        acc_dt = _acc_dtype_for(dt)
        d_h = self.d_lex_h
        hn = fast_rms_norm(h_mid_t, self.mid_norm)

        # Prepare new slot tensors BEFORE mutating state
        pw = state.ring_z_w.to(acc_dt).mean(dim=1)
        pq = state.ring_z_q.to(acc_dt).mean(dim=1)
        k_lex_t = torch.cat((self._safe_unit(pw[:, :d_h]), self._safe_unit(pw[:, d_h:])), dim=-1).to(dt)
        q_lex_t = torch.cat((self._safe_unit(pq[:, :d_h]), self._safe_unit(pq[:, d_h:])), dim=-1).to(acc_dt)
        k_sem_t = self._safe_unit(self.sem_k_proj(hn)).to(dt)
        q_sem_t = self._safe_unit(self.sem_q_proj(hn)).to(acc_dt)
        v_slot_t = self.val_in_proj(hn).to(dt)
        pay_t = state.ring_tok.clone()

        u_a = u_mid_t.to(acc_dt)
        b_slot_t = 1.2 * torch.tanh(self.surp_bias_proj((u_a - 0.5).to(dt)).squeeze(-1).to(acc_dt))
        ev_t = u_a.mean(dim=-1) + 0.5 * torch.sigmoid(b_slot_t)

        # Query existing ring (strictly causal: slots already written before this chunk)
        n_cur = int(state.n_fill)
        if n_cur > 0:
            kl_a = state.k_lex[:, :n_cur].to(acc_dt)
            ks_a = state.k_sem[:, :n_cur].to(acc_dt)
            bs_a = state.b_slot[:, :n_cur].to(acc_dt)
            wc_a = state.write_chunk_pos[:, :n_cur].long()
            wb_a = state.write_byte_pos[:, :n_cur].long()
            vs_a = state.valid_slot[:, :n_cur]

            vis = vs_a & (wc_a < int(chunk_idx)) & (wb_a <= (int(byte_idx) - self.min_byte_lag))
            cos3 = torch.matmul(q_lex_t[:, :d_h].unsqueeze(1), kl_a[..., :d_h].transpose(1, 2)).squeeze(1)
            cos4 = torch.matmul(q_lex_t[:, d_h:].unsqueeze(1), kl_a[..., d_h:].transpose(1, 2)).squeeze(1)
            cos_sem = torch.matmul(q_sem_t.unsqueeze(1), ks_a.transpose(1, 2)).squeeze(1)

            lex_scales = F.softplus(self.lex_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
            s_sem = F.softplus(self.sem_scale_logit.to(acc_dt)).clamp(0.0, 6.0)
            null_base = self.null_bias.to(acc_dt).clamp(-4.0, 14.0)
            null_len_c = F.softplus(self.null_len_logit.to(acc_dt)).clamp(0.20, 0.90)
            gamma_rec = 4.0 * F.softplus(self.recency_logit.to(acc_dt)).clamp(0.0, 7.0)

            cos_sem_pos = F.softplus(6.0 * (cos_sem - 0.20)) / 6.0
            sim = lex_scales[0] * cos3 + lex_scales[1] * cos4 + s_sem * cos_sem_pos + bs_a

            n_vis = vis.sum(dim=-1, keepdim=True).to(acc_dt)
            has_vis = (n_vis > 0.5).to(acc_dt)
            s_null = null_base + null_len_c * torch.sqrt(torch.log1p(n_vis))

            sim_m = sim.masked_fill(~vis, -1e4)
            s_max = torch.where(n_vis > 0.5, sim_m.max(dim=-1, keepdim=True).values, s_null)
            m_hit = torch.maximum(s_null, s_max)
            exp_null = torch.exp((s_null - m_hit).clamp(-60.0, 20.0))
            exp_sim = torch.exp((sim_m - m_hit).clamp(-60.0, 20.0)) * vis.to(acc_dt)
            sum_sim = exp_sim.sum(dim=-1, keepdim=True)
            c_hit = (sum_sim / (exp_null + sum_sim).clamp(min=1e-6)).clamp(0.0, 1.0) * has_vis

            cos_lex_avg = 0.5 * (cos3 + cos4)
            lex_max = torch.where(
                n_vis > 0.5,
                cos_lex_avg.masked_fill(~vis, -1.0).max(dim=-1, keepdim=True).values,
                torch.zeros_like(s_null),
            ).clamp(-1.0, 1.0)

            rel_pos = (wc_a.to(acc_dt) / float(max(1, int(chunk_idx)))).clamp(0.0, 1.0)
            mg = torch.sigmoid(16.0 * (cos_lex_avg - 0.24)) * torch.sigmoid(1.5 * (bs_a + 1.0))
            sr = (sim + gamma_rec * mg * rel_pos).masked_fill(~vis, -1e4)

            k_cur = min(self.top_k, n_cur)
            top_vals, top_idx = torch.topk(sr, k=k_cur, dim=-1)
            top_vis = torch.gather(vis, -1, top_idx)
            tv_m = top_vals.masked_fill(~top_vis, -1e4)
            tv_max = torch.where(
                top_vis.any(dim=-1, keepdim=True),
                tv_m.max(dim=-1, keepdim=True).values,
                torch.zeros_like(s_null),
            )
            p_raw = torch.exp((tv_m - tv_max).clamp(-60.0, 20.0)) * top_vis.to(acc_dt)
            p_slot = p_raw / p_raw.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            v_top = torch.gather(
                state.v_slot[:, :n_cur].to(dt),
                1,
                top_idx.unsqueeze(-1).expand(1, k_cur, self.d_val),
            )
            v_ret = (p_slot.to(dt).unsqueeze(-1) * v_top).sum(dim=1)
            mem_scale = (c_hit * torch.sigmoid(self.mem_gate_logit.to(acc_dt))).to(dt)
            miss_scale = ((1.0 - c_hit).pow(2) * has_vis).to(dt)
            delta_h = mem_scale * self.val_out_proj(v_ret) + miss_scale * self.miss_vec.to(dt).view(1, self.d_model)

            top_pay = torch.gather(
                state.payload_tok[:, :n_cur],
                1,
                top_idx.unsqueeze(-1).expand(1, k_cur, self.payload_len),
            )
            if k_cur < self.top_k:
                pad_k = self.top_k - k_cur
                top_pay = F.pad(top_pay, (0, 0, 0, pad_k), value=0)
                p_slot = F.pad(p_slot, (0, pad_k), value=0.0)
            state.cur_top_payload.copy_(top_pay)
            state.cur_p_slot.copy_(p_slot)
            state.cur_c_hit.copy_(c_hit)
            state.cur_has_vis.copy_(has_vis)
            state.cur_lex_max.copy_(lex_max)
        else:
            delta_h = torch.zeros_like(h_mid_t)
            state.cur_top_payload.zero_()
            state.cur_p_slot.zero_()
            state.cur_c_hit.zero_()
            state.cur_has_vis.zero_()
            state.cur_lex_max.zero_()

        self.write_slot_to_state(
            k_lex_t, k_sem_t, v_slot_t, pay_t, b_slot_t, ev_t, chunk_idx, byte_idx, state
        )
        return delta_h

    @torch.no_grad()
    def read_copy_and_fuse_step(
        self,
        lm_logits: torch.Tensor,
        dec_pre: torch.Tensor,
        prev1: torch.Tensor,
        prev2: torch.Tensor,
        prev3: torch.Tensor,
        state: SlotMemoryStreamState,
    ) -> torch.Tensor:
        """Zero-conv byte copy over ONLY the `K=4` cached payloads (zero Ring512 scan)."""
        B = lm_logits.size(0)
        V = lm_logits.size(-1)
        K = self.top_k
        P = self.payload_len
        dt = dec_pre.dtype
        acc_dt = _acc_dtype_for(dt)

        pay_l = state.cur_top_payload.long().clamp(0, self.vocab_size - 1)  # (B, K, P)
        ptr_k = self._compute_payload_ptr_keys(pay_l).to(acc_dt)
        q_ptr = self._safe_unit(self.ptr_q_proj(fast_rms_norm(dec_pre, self.ptr_q_norm))).to(acc_dt)

        ptr_scale = F.softplus(self.ptr_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        cont_scale = F.softplus(self.cont_match_logit.to(acc_dt)).clamp(0.0, 10.0)
        ptr_lg = torch.einsum("bd,bkpd->bkp", q_ptr, ptr_k) * ptr_scale

        pay_m1 = F.pad(pay_l[..., :-1], (1, 0), value=0)
        pay_m2 = F.pad(pay_l[..., :-2], (2, 0), value=0)
        pay_m3 = F.pad(pay_l[..., :-3], (3, 0), value=0)
        p1 = prev1.view(B, 1, 1)
        p2 = prev2.view(B, 1, 1)
        p3 = prev3.view(B, 1, 1)
        p1_raw = p1 - 3
        p1_ws = (p1 >= 3) & ((p1_raw == 0x20) | ((p1_raw >= 0x09) & (p1_raw <= 0x0D)))
        eq1_any = (pay_m1 == p1) & (p1 >= 3)
        eq1 = eq1_any & (~p1_ws)
        eq2 = eq1_any & (pay_m2 == p2) & (p2 >= 3)
        eq3 = eq2 & (pay_m3 == p3) & (p3 >= 3)
        ptr_lg = ptr_lg + cont_scale * (
            eq1.to(acc_dt) + 1.5 * eq2.to(acc_dt) + 2.0 * eq3.to(acc_dt)
        )

        valid_tok = pay_l > 0
        pl_m = ptr_lg.masked_fill(~valid_tok, -1e4)
        pl_max = torch.where(
            valid_tok.any(dim=-1, keepdim=True),
            pl_m.max(dim=-1, keepdim=True).values,
            torch.zeros((B, K, 1), device=lm_logits.device, dtype=acc_dt),
        )
        p_pos = torch.exp((pl_m - pl_max).clamp(-60.0, 20.0)) * valid_tok.to(acc_dt)
        p_pos = p_pos / p_pos.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        w_kp = state.cur_p_slot.to(acc_dt).unsqueeze(-1) * p_pos

        copy_probs = torch.zeros((B, V), device=lm_logits.device, dtype=acc_dt)
        copy_probs = copy_probs.scatter_add(1, pay_l.reshape(B, K * P), w_kp.reshape(B, K * P))
        ptr_top1 = copy_probs.max(dim=-1, keepdim=True).values
        cont_mass = (w_kp * (eq1 | eq2).to(acc_dt)).sum(dim=(-1, -2)).unsqueeze(-1)

        ev4 = torch.cat(
            (
                state.cur_c_hit.to(dt),
                ptr_top1.to(dt),
                cont_mass.to(dt),
                state.cur_lex_max.to(dt),
            ),
            dim=-1,
        )
        ev_logit = self.copy_ev_fc2(F.silu(self.copy_ev_fc1(ev4))).to(acc_dt)
        ctx_logit = 1.5 * torch.tanh(
            self.copy_ctx_proj(fast_rms_norm(dec_pre, self.copy_ctx_norm)).to(acc_dt)
        )
        g_copy = torch.sigmoid(ev_logit + ctx_logit) * state.cur_has_vis.to(acc_dt)
        return self._fuse_logits(lm_logits, copy_probs, state.cur_c_hit, g_copy)
