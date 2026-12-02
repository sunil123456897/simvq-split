"""
Calcite v7 In-Trunk Bounded Episodic Attention (`calcite_v7/episodic_attn.py`, Probe 2).

Native `SDPA` layer for the `3:1` hybrid trunk (`3` Gated DeltaProduct layers : `1` BEA layer)
attending over:
    `[Learnable Null Sink  U  Local Window W=64  U  Evicted Episodic KV Ring (cap = M | None)]`

Key properties:
- Inference toggle `cap = M | None` with zero weight changes (`cap = M`: strict `O(1)` edge RAM;
  `cap = None`: unbounded server long-context memory).
- NoPE (no OOD RoPE phase collapse) + per-head QK-Norm + bounded length-invariant monotone biases
  (`-gamma_log * log1p(t - s)` for local/ICL order + `+gamma_rel * (s / max(1, t))` for Overwrite).
- KVzap live salience prior `b_slot` fused with free `DeltaProduct` residual surprise `u_dp` for
  high-surprise-retention eviction (`imp[s] = u_dp[s] + 0.5 * sigmoid(b_slot[s])`).
- Exact `< 1e-12` FP64 equivalence between batch `forward()`, vectorized `prefill_with_state()`,
  and 1-chunk `step()` across the eviction boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm
from simvq_split.baselines import SwiGLU


def _acc_dtype_for(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _inv_softplus(y: float) -> float:
    yf = max(1e-4, float(y))
    if yf > 20.0:
        return yf
    return math.log(math.expm1(yf))


@torch.jit.script
def _compute_kv_ring_lifetime_jit(
    imp_score: torch.Tensor,  # (B, M) acc_dt
    valid: torch.Tensor,      # (B, M) bool
    local_win: int,
    ring_cap: int,
) -> tuple[torch.Tensor, int]:
    """
    Computes exact causal eviction step `evict_at[b, s]` for `[Local W U Evicted Ring cap]`.
    Chunk `s` is visible at query `t >= s` iff `valid[b, s] and (evict_at[b, s] > t)`.
    """
    B, M = imp_score.shape
    W = max(1, int(local_win))
    cap = max(1, int(ring_cap))
    evict_at = torch.full((B, M), M + 1, device=imp_score.device, dtype=torch.long)
    total_evictions = 0

    for b in range(B):
        for s in range(M):
            if not bool(valid[b, s].item()):
                evict_at[b, s] = s

        n_exit = M - W
        if n_exit <= 0:
            continue

        slot_u = torch.zeros((cap,), device=imp_score.device, dtype=imp_score.dtype)
        slot_s = torch.zeros((cap,), device=imp_score.device, dtype=torch.long)
        n_fill = 0
        for s in range(n_exit):
            if not bool(valid[b, s].item()):
                continue
            t_exit = s + W
            us = imp_score[b, s]
            if n_fill < cap:
                slot_u[n_fill] = us
                slot_s[n_fill] = s
                n_fill += 1
            else:
                total_evictions += 1
                min_u = slot_u.min()
                if float((us - min_u).item()) < -1e-12:
                    evict_at[b, s] = t_exit
                else:
                    is_min = slot_u <= (min_u + 1e-12)
                    tie_s = torch.where(is_min, slot_s, torch.full_like(slot_s, M + 2))
                    vic = int(torch.argmin(tie_s).item())
                    old_s = int(slot_s[vic].item())
                    evict_at[b, old_s] = t_exit
                    slot_u[vic] = us
                    slot_s[vic] = s

    return evict_at, total_evictions


@torch.jit.script
def _compute_kv_ring_final_state_b1_jit(
    imp_1d: torch.Tensor,  # (M,) acc_dt
    valid_1d: torch.Tensor,  # (M,) bool
    local_win: int,
    ring_cap: int,
) -> tuple[torch.Tensor, int, int]:
    """Computes final physical ring slot indices `[0..n_fill-1]` matching `step()` bit-for-bit."""
    M = imp_1d.size(0)
    W = max(1, int(local_win))
    cap = max(1, int(ring_cap))
    slot_u = torch.zeros((cap,), device=imp_1d.device, dtype=imp_1d.dtype)
    slot_s = torch.full((cap,), -1, device=imp_1d.device, dtype=torch.long)
    n_fill = 0
    evictions = 0

    n_exit = M - W
    if n_exit <= 0:
        return slot_s, n_fill, evictions

    for s in range(n_exit):
        if not bool(valid_1d[s].item()):
            continue
        us = imp_1d[s]
        if n_fill < cap:
            slot_u[n_fill] = us
            slot_s[n_fill] = s
            n_fill += 1
        else:
            evictions += 1
            min_u = slot_u.min()
            if float((us - min_u).item()) < -1e-12:
                continue
            is_min = slot_u <= (min_u + 1e-12)
            tie_s = torch.where(is_min, slot_s, torch.full_like(slot_s, M + 2))
            vic = int(torch.argmin(tie_s).item())
            slot_u[vic] = us
            slot_s[vic] = s

    return slot_s, n_fill, evictions


@dataclass
class EpisodicKVStreamState:
    local_k: torch.Tensor      # (B, W, n_kv_heads, head_dim) model dtype
    local_v: torch.Tensor      # (B, W, n_kv_heads, head_dim) model dtype
    local_pos: torch.Tensor    # (B, W) int32
    local_imp: torch.Tensor    # (B, W) acc_dt
    local_bslot: torch.Tensor  # (B, W) acc_dt
    local_valid: torch.Tensor  # (B, W) bool
    ring_k: torch.Tensor       # (B, cap, n_kv_heads, head_dim) model dtype
    ring_v: torch.Tensor       # (B, cap, n_kv_heads, head_dim) model dtype
    ring_pos: torch.Tensor     # (B, cap) int32
    ring_imp: torch.Tensor     # (B, cap) acc_dt
    ring_bslot: torch.Tensor   # (B, cap) acc_dt
    ring_valid: torch.Tensor   # (B, cap) bool
    local_ptr: int = 0
    local_fill: int = 0
    ring_fill: int = 0
    step_count: int = 0
    evictions: int = 0

    def memory_bytes(self) -> int:
        b = max(1, int(self.local_k.size(0)))
        total = 0
        for t in (
            self.local_k,
            self.local_v,
            self.local_pos,
            self.local_imp,
            self.local_bslot,
            self.local_valid,
            self.ring_k,
            self.ring_v,
            self.ring_pos,
            self.ring_imp,
            self.ring_bslot,
            self.ring_valid,
        ):
            total += int(t.numel() * t.element_size())
        return total // b


class BoundedEpisodicAttention(nn.Module):
    """In-trunk SDPA over `[Null Sink U Local W U Evicted KV Ring (cap = M | None)]`."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        n_kv_heads: int = 4,
        local_window: int = 64,
        ring_cap: int | None = 384,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads={n_heads} not divisible by n_kv_heads={n_kv_heads}")
        self.head_dim = self.d_model // self.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.local_window = int(max(1, local_window))
        self.ring_cap: int | None = int(ring_cap) if ring_cap is not None else None

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.kv_dim, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        with torch.no_grad():
            self.out_proj.weight.mul_(0.70)

        self.q_norm = V5RMSNorm(self.head_dim)
        self.k_norm = V5RMSNorm(self.head_dim)

        # All control scalars & tiny projections stay `ndim < 2` or `min(shape) < 32` -> 100% AdamW
        init_scale = math.sqrt(float(self.head_dim))
        self.logit_scale_logit = nn.Parameter(
            torch.full((self.n_heads,), _inv_softplus(init_scale), dtype=torch.float32)
        )
        g_log_targets = torch.linspace(1.0, 0.02, steps=self.n_heads, dtype=torch.float32)
        g_log_init = torch.tensor(
            [_inv_softplus(float(v)) for v in g_log_targets], dtype=torch.float32
        )
        self.gamma_log_logit = nn.Parameter(g_log_init)
        self.gamma_rel_logit = nn.Parameter(
            torch.full((self.n_heads,), _inv_softplus(0.5), dtype=torch.float32)
        )

        # KVzap live salience prior (100% live grad via softmax + drives ring eviction)
        self.slot_prior_proj = nn.Linear(self.d_model, 1, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.slot_prior_proj.weight, std=0.02)
            self.slot_prior_proj.bias.zero_()

        # Learnable Null Sink (value vector + input-dependent & length-compensated threshold)
        self.null_v = nn.Parameter(
            torch.randn(1, self.n_kv_heads, 1, self.head_dim, dtype=torch.float32) * 0.02
        )
        self.null_bias = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32))
        self.null_len_logit = nn.Parameter(
            torch.full((self.n_heads,), _inv_softplus(0.5), dtype=torch.float32)
        )
        self.null_q_proj = nn.Linear(self.d_model, self.n_heads, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.null_q_proj.weight, std=0.01)

        self._last_null_mass_t: torch.Tensor | None = None
        self._last_evictions_mean: float = 0.0

    @staticmethod
    def _safe_unit(v: torch.Tensor) -> torch.Tensor:
        vf = v.to(_acc_dtype_for(v.dtype))
        return vf * torch.rsqrt(vf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

    def _expand_kv(self, t: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return t
        return t.repeat_interleave(self.n_rep, dim=1)

    def _get_scales(
        self, acc_dt: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        scale = F.softplus(self.logit_scale_logit.to(acc_dt)).clamp(1.0, 24.0)
        g_log = F.softplus(self.gamma_log_logit.to(acc_dt)).clamp(0.0, 4.0)
        g_rel = F.softplus(self.gamma_rel_logit.to(acc_dt)).clamp(0.0, 8.0)
        n_bias = self.null_bias.to(acc_dt).clamp(-8.0, 14.0)
        c_len = F.softplus(self.null_len_logit.to(acc_dt)).clamp(0.0, 2.0)
        return scale, g_log, g_rel, n_bias, c_len

    def compute_state_bytes(self, seq_len: int = 32768, dtype_bytes: int = 2) -> int:
        acc_b = 8 if int(dtype_bytes) == 8 else 4
        if self.ring_cap is not None:
            n_slots = self.local_window + self.ring_cap
        else:
            est_chunks = max(1, int((float(seq_len) + 4.599) // 4.6))
            n_slots = max(self.local_window, est_chunks)
        per_slot = 2 * self.kv_dim * int(dtype_bytes) + 5 + 2 * acc_b
        return int(n_slots * per_slot)

    def _project_qkv_and_priors(
        self, x: torch.Tensor, u_dp: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M, _ = x.shape
        dt = x.dtype
        acc_dt = _acc_dtype_for(dt)

        q_raw = self.q_proj(x).view(B, M, self.n_heads, self.head_dim)
        k_raw = self.k_proj(x).view(B, M, self.n_kv_heads, self.head_dim)
        v_raw = self.v_proj(x).view(B, M, self.n_kv_heads, self.head_dim)

        q_u = self._safe_unit(self.q_norm(q_raw))  # (B, M, H, Dh) acc_dt
        # Store quantized `k` in model dtype `dt` so forward() & streaming ring match identically
        k_store = self._safe_unit(self.k_norm(k_raw)).to(dt)  # (B, M, H_kv, Dh) dt
        v_store = v_raw.to(dt)  # (B, M, H_kv, Dh) dt

        b_slot = 2.0 * torch.tanh(self.slot_prior_proj(x).squeeze(-1).to(acc_dt))  # (B, M)
        if u_dp is not None:
            imp = u_dp.detach().to(acc_dt) + 0.5 * torch.sigmoid(b_slot.detach())
        else:
            imp = 0.5 * torch.sigmoid(b_slot.detach())
        q_null_mod = 4.0 * torch.tanh(self.null_q_proj(x).to(acc_dt) / 4.0)  # (B, M, H)
        return q_u, k_store, v_store, b_slot, imp, q_null_mod

    def forward(
        self,
        x: torch.Tensor,
        u_dp: torch.Tensor | None = None,
        valid_chunk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, M, _ = x.shape
        dev = x.device
        dt = x.dtype
        acc_dt = _acc_dtype_for(dt)

        q_u, k_store, v_store, b_slot, imp, q_null_mod = self._project_qkv_and_priors(x, u_dp)
        if valid_chunk is None:
            valid = torch.ones((B, M), device=dev, dtype=torch.bool)
        else:
            valid = valid_chunk.to(device=dev, dtype=torch.bool)

        evict_at: torch.Tensor | None = None
        if self.ring_cap is not None and M > (self.local_window + self.ring_cap):
            evict_at_cpu, tot_ev = _compute_kv_ring_lifetime_jit(
                imp.detach().cpu(), valid.detach().cpu(), self.local_window, self.ring_cap
            )
            evict_at = evict_at_cpu.to(dev)
            self._last_evictions_mean = float(tot_ev) / float(max(1, B))
        else:
            self._last_evictions_mean = 0.0

        scale, g_log, g_rel, n_bias, c_len = self._get_scales(acc_dt)
        k_all = self._expand_kv(k_store.transpose(1, 2)).to(acc_dt)  # (B, H, M, Dh)
        v_all = self._expand_kv(v_store.transpose(1, 2)).to(acc_dt)  # (B, H, M, Dh)
        null_v_exp = self._expand_kv(self.null_v.to(acc_dt))         # (1, H, 1, Dh)
        q_all = q_u.transpose(1, 2)                                  # (B, H, M, Dh)
        s_idx = torch.arange(M, device=dev, dtype=torch.long).view(1, 1, M)
        s_idx_f = s_idx.to(acc_dt)

        q_blk_sz = 256 if self.training else 512
        out_parts: list[torch.Tensor] = []
        null_masses: list[torch.Tensor] = []

        for q0 in range(0, M, q_blk_sz):
            q1 = min(M, q0 + q_blk_sz)
            q_len = q1 - q0
            t_idx = torch.arange(q0, q1, device=dev, dtype=torch.long).view(1, q_len, 1)
            t_idx_f = t_idx.to(acc_dt)
            t_denom = t_idx_f.clamp(min=1.0)

            qb = q_all[:, :, q0:q1, :]  # (B, H, q_len, Dh)
            dots = torch.matmul(qb, k_all.transpose(-1, -2))  # (B, H, q_len, M)

            dist = (t_idx_f - s_idx_f).clamp(min=0.0).unsqueeze(1)  # (1, 1, q_len, M)
            rel_pos = (s_idx_f / t_denom).clamp(0.0, 1.0).unsqueeze(1)
            scores = (
                dots * scale.view(1, self.n_heads, 1, 1)
                - g_log.view(1, self.n_heads, 1, 1) * torch.log1p(dist)
                + g_rel.view(1, self.n_heads, 1, 1) * rel_pos
                + b_slot.view(B, 1, 1, M)
            )

            vis = (s_idx <= t_idx) & valid.unsqueeze(1)
            if evict_at is not None:
                vis = vis & (evict_at.unsqueeze(1) > t_idx)
            n_vis = vis.sum(dim=-1, keepdim=True).to(acc_dt)  # (B, q_len, 1)

            s_null = (
                n_bias.view(1, self.n_heads, 1, 1)
                + q_null_mod[:, q0:q1, :].transpose(1, 2).unsqueeze(-1)
                + c_len.view(1, self.n_heads, 1, 1) * torch.log1p(n_vis).unsqueeze(1)
            )  # (B, H, q_len, 1)

            scores_m = scores.masked_fill(~vis.unsqueeze(1), -1e4)
            scores_cat = torch.cat((s_null, scores_m), dim=-1)  # (B, H, q_len, 1 + M)
            probs = F.softmax(scores_cat, dim=-1)

            p_null = probs[..., :1]  # (B, H, q_len, 1)
            p_keys = probs[..., 1:]  # (B, H, q_len, M)
            y_blk = p_null * null_v_exp + torch.matmul(p_keys, v_all)  # (B, H, q_len, Dh)
            out_parts.append(y_blk.transpose(1, 2).contiguous().view(B, q_len, self.d_model))
            null_masses.append(p_null.detach().mean())

        with torch.no_grad():
            self._last_null_mass_t = (
                torch.stack(null_masses).mean() if null_masses else x.new_zeros((), dtype=torch.float32)
            )

        y_all = out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=1)
        return self.out_proj(y_all.to(dt))

    # ------------------------------------------------------------------
    # Exact Streaming API (`cap = M | None`)
    # ------------------------------------------------------------------

    def init_stream_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> EpisodicKVStreamState:
        acc_dt = _acc_dtype_for(dtype)
        W = self.local_window
        cap = self.ring_cap if self.ring_cap is not None else 0
        return EpisodicKVStreamState(
            local_k=torch.zeros(batch_size, W, self.n_kv_heads, self.head_dim, device=device, dtype=dtype),
            local_v=torch.zeros(batch_size, W, self.n_kv_heads, self.head_dim, device=device, dtype=dtype),
            local_pos=torch.zeros(batch_size, W, device=device, dtype=torch.int32),
            local_imp=torch.zeros(batch_size, W, device=device, dtype=acc_dt),
            local_bslot=torch.zeros(batch_size, W, device=device, dtype=acc_dt),
            local_valid=torch.zeros(batch_size, W, device=device, dtype=torch.bool),
            ring_k=torch.zeros(batch_size, cap, self.n_kv_heads, self.head_dim, device=device, dtype=dtype),
            ring_v=torch.zeros(batch_size, cap, self.n_kv_heads, self.head_dim, device=device, dtype=dtype),
            ring_pos=torch.zeros(batch_size, cap, device=device, dtype=torch.int32),
            ring_imp=torch.zeros(batch_size, cap, device=device, dtype=acc_dt),
            ring_bslot=torch.zeros(batch_size, cap, device=device, dtype=acc_dt),
            ring_valid=torch.zeros(batch_size, cap, device=device, dtype=torch.bool),
            local_ptr=0,
            local_fill=0,
            ring_fill=0,
            step_count=0,
            evictions=0,
        )

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        u_dp_t: torch.Tensor | None,
        state: EpisodicKVStreamState,
    ) -> torch.Tensor:
        """Executes ONE chunk step `(B, d_model)` matching batch `forward()` to `< 1e-12` (FP64)."""
        B = x_t.size(0)
        dev = x_t.device
        dt = x_t.dtype
        acc_dt = _acc_dtype_for(dt)
        W = self.local_window
        t = state.step_count

        q_raw = self.q_proj(x_t).view(B, self.n_heads, self.head_dim)
        k_raw = self.k_proj(x_t).view(B, self.n_kv_heads, self.head_dim)
        v_raw = self.v_proj(x_t).view(B, self.n_kv_heads, self.head_dim)

        q_u = self._safe_unit(self.q_norm(q_raw))            # (B, H, Dh) acc_dt
        k_t = self._safe_unit(self.k_norm(k_raw)).to(dt)     # (B, H_kv, Dh) dt
        v_t = v_raw.to(dt)                                   # (B, H_kv, Dh) dt
        b_slot_t = 2.0 * torch.tanh(self.slot_prior_proj(x_t).squeeze(-1).to(acc_dt))  # (B,)
        if u_dp_t is not None:
            imp_t = u_dp_t.detach().to(acc_dt) + 0.5 * torch.sigmoid(b_slot_t)
        else:
            imp_t = 0.5 * torch.sigmoid(b_slot_t)
        q_null_mod_t = 4.0 * torch.tanh(self.null_q_proj(x_t).to(acc_dt) / 4.0)  # (B, H)

        # 1. Promote chunk exiting the local window (s_out = t - W) into Episodic KV Ring
        ptr = state.local_ptr
        if t >= W:
            k_out = state.local_k[:, ptr].clone()
            v_out = state.local_v[:, ptr].clone()
            pos_out = state.local_pos[:, ptr].clone()
            imp_out = state.local_imp[:, ptr].clone()
            bs_out = state.local_bslot[:, ptr].clone()
            val_out = state.local_valid[:, ptr].clone()

            if self.ring_cap is None:
                if state.ring_fill == 0:
                    state.ring_k = k_out.unsqueeze(1)
                    state.ring_v = v_out.unsqueeze(1)
                    state.ring_pos = pos_out.unsqueeze(1)
                    state.ring_imp = imp_out.unsqueeze(1)
                    state.ring_bslot = bs_out.unsqueeze(1)
                    state.ring_valid = val_out.unsqueeze(1)
                else:
                    state.ring_k = torch.cat((state.ring_k, k_out.unsqueeze(1)), dim=1)
                    state.ring_v = torch.cat((state.ring_v, v_out.unsqueeze(1)), dim=1)
                    state.ring_pos = torch.cat((state.ring_pos, pos_out.unsqueeze(1)), dim=1)
                    state.ring_imp = torch.cat((state.ring_imp, imp_out.unsqueeze(1)), dim=1)
                    state.ring_bslot = torch.cat((state.ring_bslot, bs_out.unsqueeze(1)), dim=1)
                    state.ring_valid = torch.cat((state.ring_valid, val_out.unsqueeze(1)), dim=1)
                state.ring_fill += 1
            else:
                cap = max(1, self.ring_cap)
                if state.ring_fill < cap:
                    idx = state.ring_fill
                    state.ring_k[:, idx] = k_out
                    state.ring_v[:, idx] = v_out
                    state.ring_pos[:, idx] = pos_out
                    state.ring_imp[:, idx] = imp_out
                    state.ring_bslot[:, idx] = bs_out
                    state.ring_valid[:, idx] = val_out
                    state.ring_fill += 1
                else:
                    state.evictions += 1
                    for b in range(B):
                        if not bool(val_out[b].item()):
                            continue
                        min_u = state.ring_imp[b].min()
                        if float((imp_out[b] - min_u).item()) < -1e-12:
                            continue
                        is_min = state.ring_imp[b] <= (min_u + 1e-12)
                        tie_s = torch.where(
                            is_min,
                            state.ring_pos[b].long(),
                            torch.full((cap,), t + 2, device=dev, dtype=torch.long),
                        )
                        vic = int(torch.argmin(tie_s).item())
                        state.ring_k[b, vic] = k_out[b]
                        state.ring_v[b, vic] = v_out[b]
                        state.ring_pos[b, vic] = pos_out[b]
                        state.ring_imp[b, vic] = imp_out[b]
                        state.ring_bslot[b, vic] = bs_out[b]
                        state.ring_valid[b, vic] = val_out[b]

        # 2. Write current chunk `t` into Local Window ring
        state.local_k[:, ptr] = k_t
        state.local_v[:, ptr] = v_t
        state.local_pos[:, ptr] = int(t)
        state.local_imp[:, ptr] = imp_t
        state.local_bslot[:, ptr] = b_slot_t
        state.local_valid[:, ptr] = True
        state.local_ptr = (ptr + 1) % W
        if state.local_fill < W:
            state.local_fill += 1

        # 3. Attend over [Null Sink U Local U Ring]
        lf = state.local_fill
        rf = state.ring_fill
        if rf > 0:
            k_cat = torch.cat((state.local_k[:, :lf], state.ring_k[:, :rf]), dim=1)
            v_cat = torch.cat((state.local_v[:, :lf], state.ring_v[:, :rf]), dim=1)
            pos_cat = torch.cat((state.local_pos[:, :lf], state.ring_pos[:, :rf]), dim=1)
            bs_cat = torch.cat((state.local_bslot[:, :lf], state.ring_bslot[:, :rf]), dim=1)
            val_cat = torch.cat((state.local_valid[:, :lf], state.ring_valid[:, :rf]), dim=1)
        else:
            k_cat = state.local_k[:, :lf]
            v_cat = state.local_v[:, :lf]
            pos_cat = state.local_pos[:, :lf]
            bs_cat = state.local_bslot[:, :lf]
            val_cat = state.local_valid[:, :lf]

        scale, g_log, g_rel, n_bias, c_len = self._get_scales(acc_dt)
        k_exp = self._expand_kv(k_cat.transpose(1, 2)).to(acc_dt)  # (B, H, N, Dh)
        v_exp = self._expand_kv(v_cat.transpose(1, 2)).to(acc_dt)  # (B, H, N, Dh)
        null_v_exp = self._expand_kv(self.null_v.to(acc_dt)).squeeze(2)  # (1, H, Dh)

        dots = (q_u.unsqueeze(2) * k_exp).sum(dim=-1)  # (B, H, N)
        pos_f = pos_cat.to(acc_dt)
        dist = (float(t) - pos_f).clamp(min=0.0).unsqueeze(1)
        rel_pos = (pos_f / float(max(1, t))).clamp(0.0, 1.0).unsqueeze(1)
        scores = (
            dots * scale.view(1, self.n_heads, 1)
            - g_log.view(1, self.n_heads, 1) * torch.log1p(dist)
            + g_rel.view(1, self.n_heads, 1) * rel_pos
            + bs_cat.unsqueeze(1)
        )
        n_vis = val_cat.to(acc_dt).sum(dim=-1, keepdim=True)  # (B, 1)
        s_null = (
            n_bias.view(1, self.n_heads, 1)
            + q_null_mod_t.unsqueeze(-1)
            + c_len.view(1, self.n_heads, 1) * torch.log1p(n_vis).unsqueeze(1)
        )  # (B, H, 1)

        scores_m = scores.masked_fill(~val_cat.unsqueeze(1), -1e4)
        probs = F.softmax(torch.cat((s_null, scores_m), dim=-1), dim=-1)
        p_null = probs[..., :1]  # (B, H, 1)
        p_keys = probs[..., 1:]  # (B, H, N)
        y_t = p_null * null_v_exp + (p_keys.unsqueeze(-1) * v_exp).sum(dim=2)
        y_flat = y_t.reshape(B, self.d_model).to(dt)

        state.step_count += 1
        self._last_null_mass_t = p_null.detach().mean()
        return self.out_proj(y_flat)

    @torch.no_grad()
    def prefill_with_state(
        self,
        x: torch.Tensor,
        u_dp: torch.Tensor | None,
        state: EpisodicKVStreamState,
    ) -> torch.Tensor:
        """Vectorized causal prefill (`B == 1`) populating `EpisodicKVStreamState`."""
        B, M, _ = x.shape
        if B != 1:
            raise ValueError(f"prefill_with_state requires B == 1, got B={B}")
        if state.step_count != 0:
            raise ValueError("prefill_with_state requires fresh state (step_count == 0)")

        dev = x.device
        dt = x.dtype
        acc_dt = _acc_dtype_for(dt)
        W = self.local_window

        q_u, k_store, v_store, b_slot, imp, q_null_mod = self._project_qkv_and_priors(x, u_dp)
        valid = torch.ones((1, M), device=dev, dtype=torch.bool)

        # Populate Local Window tail
        t_start = max(0, M - W)
        slots = torch.arange(t_start, M, device=dev, dtype=torch.long) % W
        state.local_valid.zero_()
        state.local_k[:, slots] = k_store[:, t_start:]
        state.local_v[:, slots] = v_store[:, t_start:]
        state.local_pos[:, slots] = torch.arange(t_start, M, device=dev, dtype=torch.int32).unsqueeze(0)
        state.local_imp[:, slots] = imp[:, t_start:]
        state.local_bslot[:, slots] = b_slot[:, t_start:]
        state.local_valid[:, slots] = True
        state.local_ptr = M % W
        state.local_fill = min(W, M)

        # Populate Evicted Episodic KV Ring from chunks [0 .. M - W - 1]
        if M > W:
            if self.ring_cap is None:
                n_r = M - W
                state.ring_k = k_store[:, :n_r].detach().clone()
                state.ring_v = v_store[:, :n_r].detach().clone()
                state.ring_pos = torch.arange(0, n_r, device=dev, dtype=torch.int32).unsqueeze(0)
                state.ring_imp = imp[:, :n_r].detach().clone()
                state.ring_bslot = b_slot[:, :n_r].detach().clone()
                state.ring_valid = torch.ones((1, n_r), device=dev, dtype=torch.bool)
                state.ring_fill = n_r
                state.evictions = 0
            else:
                slot_s_cpu, n_fill, evs = _compute_kv_ring_final_state_b1_jit(
                    imp[0].detach().cpu(), valid[0].detach().cpu(), W, self.ring_cap
                )
                slot_s = slot_s_cpu.to(dev)
                state.ring_valid.zero_()
                if n_fill > 0:
                    keep = slot_s[:n_fill]
                    state.ring_k[:, :n_fill].copy_(k_store[:, keep])
                    state.ring_v[:, :n_fill].copy_(v_store[:, keep])
                    state.ring_pos[:, :n_fill].copy_(keep.to(torch.int32).unsqueeze(0))
                    state.ring_imp[:, :n_fill].copy_(imp[:, keep])
                    state.ring_bslot[:, :n_fill].copy_(b_slot[:, keep])
                    state.ring_valid[:, :n_fill] = True
                state.ring_fill = n_fill
                state.evictions = int(evs)
        state.step_count = M

        # Compute exact prefill outputs using the same block SDPA as `forward()`
        evict_at: torch.Tensor | None = None
        if self.ring_cap is not None and M > (W + self.ring_cap):
            evict_at_cpu, tot_ev = _compute_kv_ring_lifetime_jit(
                imp.detach().cpu(), valid.detach().cpu(), W, self.ring_cap
            )
            evict_at = evict_at_cpu.to(dev)
            self._last_evictions_mean = float(tot_ev)
        else:
            self._last_evictions_mean = 0.0

        scale, g_log, g_rel, n_bias, c_len = self._get_scales(acc_dt)
        k_all = self._expand_kv(k_store.transpose(1, 2)).to(acc_dt)
        v_all = self._expand_kv(v_store.transpose(1, 2)).to(acc_dt)
        null_v_exp = self._expand_kv(self.null_v.to(acc_dt))
        q_all = q_u.transpose(1, 2)
        s_idx = torch.arange(M, device=dev, dtype=torch.long).view(1, 1, M)
        s_idx_f = s_idx.to(acc_dt)

        out_parts: list[torch.Tensor] = []
        null_masses: list[torch.Tensor] = []
        for q0 in range(0, M, 512):
            q1 = min(M, q0 + 512)
            q_len = q1 - q0
            t_idx = torch.arange(q0, q1, device=dev, dtype=torch.long).view(1, q_len, 1)
            t_idx_f = t_idx.to(acc_dt)
            t_denom = t_idx_f.clamp(min=1.0)

            qb = q_all[:, :, q0:q1, :]
            dots = torch.matmul(qb, k_all.transpose(-1, -2))
            dist = (t_idx_f - s_idx_f).clamp(min=0.0).unsqueeze(1)
            rel_pos = (s_idx_f / t_denom).clamp(0.0, 1.0).unsqueeze(1)
            scores = (
                dots * scale.view(1, self.n_heads, 1, 1)
                - g_log.view(1, self.n_heads, 1, 1) * torch.log1p(dist)
                + g_rel.view(1, self.n_heads, 1, 1) * rel_pos
                + b_slot.view(1, 1, 1, M)
            )
            vis = s_idx <= t_idx
            if evict_at is not None:
                vis = vis & (evict_at.unsqueeze(1) > t_idx)
            n_vis = vis.sum(dim=-1, keepdim=True).to(acc_dt)
            s_null = (
                n_bias.view(1, self.n_heads, 1, 1)
                + q_null_mod[:, q0:q1, :].transpose(1, 2).unsqueeze(-1)
                + c_len.view(1, self.n_heads, 1, 1) * torch.log1p(n_vis).unsqueeze(1)
            )
            scores_m = scores.masked_fill(~vis.unsqueeze(1), -1e4)
            probs = F.softmax(torch.cat((s_null, scores_m), dim=-1), dim=-1)
            p_null = probs[..., :1]
            p_keys = probs[..., 1:]
            y_blk = p_null * null_v_exp + torch.matmul(p_keys, v_all)
            out_parts.append(y_blk.transpose(1, 2).contiguous().view(1, q_len, self.d_model))
            null_masses.append(p_null.detach().mean())

        self._last_null_mass_t = (
            torch.stack(null_masses).mean() if null_masses else x.new_zeros((), dtype=torch.float32)
        )
        y_all = out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=1)
        return self.out_proj(y_all.to(dt))


class BoundedEpisodicAttentionBlock(nn.Module):
    """Pre-RMSNorm `BoundedEpisodicAttention + SwiGLU` trunk block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        n_kv_heads: int | None = None,
        local_window: int = 64,
        ring_cap: int | None = 384,
    ):
        super().__init__()
        kv_h = int(n_heads if n_kv_heads is None else n_kv_heads)
        self.norm1 = V5RMSNorm(d_model)
        self.attn = BoundedEpisodicAttention(
            d_model=d_model,
            n_heads=n_heads,
            n_kv_heads=kv_h,
            local_window=local_window,
            ring_cap=ring_cap,
        )
        self.norm2 = V5RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, int(d_ff))

    def forward(
        self,
        x: torch.Tensor,
        u_dp: torch.Tensor | None = None,
        valid_chunk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), u_dp=u_dp, valid_chunk=valid_chunk)
        x = x + self.mlp(self.norm2(x))
        return x

    def init_stream_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> EpisodicKVStreamState:
        return self.attn.init_stream_state(batch_size, device, dtype)

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        u_dp_t: torch.Tensor | None,
        state: EpisodicKVStreamState,
    ) -> torch.Tensor:
        x_t = x_t + self.attn.step(self.norm1(x_t), u_dp_t, state)
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t

    @torch.no_grad()
    def prefill_with_state(
        self,
        x: torch.Tensor,
        u_dp: torch.Tensor | None,
        state: EpisodicKVStreamState,
    ) -> torch.Tensor:
        x = x + self.attn.prefill_with_state(self.norm1(x), u_dp, state)
        x = x + self.mlp(self.norm2(x))
        return x
