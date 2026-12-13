"""
Calcite v7 Recurrent Depth Primitives (`calcite_v7/recurrent.py`, Probe 3).

Pure-tensor building blocks for Axis 4 & 5:
- `rms_match`: norm-preserving hidden extrapolation helper for `LoopCD-Hidden` (`arXiv:2610.02185`).
- `BlockAttnRes` (Kimi `arXiv:2603.15031`): single learnable pseudo-query `q in R^d` doing
  convex `softmax` depth attention over block summaries (`+0 B` persistent streaming RAM,
  100% AdamW).
- `SharedKVLocalSWABlock`: Pre-RMSNorm `W=8` RoPE sliding-window attention + `SwiGLU` supporting
  `Pass-1 Commit / Read-Only Passes 2..T` (`Step-1 KV Sharing`, `+0 B` RAM, `< 1e-12` FP64 parity).
- `MoRDepthRouter`: continuous sparse chunk-level depth gate (`relu(sigmoid(s) - tau) / (1 - tau)`)
  guaranteeing zero discontinuity at `tau` (`< 2e-5` parity) and exact `0.0` compute skipping in `step()`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm, build_swa_block_masks, sliding_window_sdpa
from kernels.fast_calcite_swa_chunker import get_cached_rope_cos_sin
from simvq_split.baselines import SwiGLU, apply_rope


def _acc_dtype_for(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def fast_rms_norm(x: torch.Tensor, norm: V5RMSNorm) -> torch.Tensor:
    """Fused `F.rms_norm` for non-FP64 tensors with exact `V5RMSNorm` fallback on FP64."""
    dt = x.dtype
    if dt != torch.float64 and hasattr(F, "rms_norm"):
        return F.rms_norm(x, (norm.weight.numel(),), norm.weight.to(dt), norm.eps)
    return norm(x)


def rms_match(x: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Matches the per-token RMS norm of `x` to `ref` (zero-FLOP `LoopCD-Hidden`)."""
    acc = _acc_dtype_for(x.dtype)
    xf = x.to(acc)
    rf = ref.to(acc)
    rms_x = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    rms_r = torch.sqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * (rms_r / rms_x)).to(x.dtype)


class BlockAttnRes(nn.Module):
    """Kimi `Block AttnRes`: convex depth attention with one learnable pseudo-query `q in R^d`."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = int(d_model)
        self.key_norm = V5RMSNorm(self.d_model)
        self.query = nn.Parameter(torch.empty(self.d_model, dtype=torch.float32))
        with torch.no_grad():
            # Tiny non-zero init keeps convex weights near-uniform (~1/K) AND ensures
            # `key_norm.weight` has 100% live non-zero gradients on Step 0 (Gate-2).
            nn.init.normal_(self.query, std=0.02)

    def _mix_with_logits(self, logits: torch.Tensor, v_stack: torch.Tensor) -> torch.Tensor:
        dt = v_stack.dtype
        acc = _acc_dtype_for(dt)
        weights = F.softmax(logits.to(acc), dim=-1).to(dt).unsqueeze(-2)
        return torch.matmul(weights, v_stack).squeeze(-2)

    def _mix_stacked(self, v_stack: torch.Tensor) -> torch.Tensor:
        dt = v_stack.dtype
        acc = _acc_dtype_for(dt)
        if dt != torch.float64 and hasattr(F, "rms_norm"):
            k_stack = fast_rms_norm(v_stack, self.key_norm)
            logits = torch.matmul(k_stack, self.query.to(dt)).to(acc)  # (..., K)
            weights = F.softmax(logits, dim=-1).to(dt).unsqueeze(-2)   # (..., 1, K)
            return torch.matmul(weights, v_stack).squeeze(-2)          # (..., D)
        k_stack = self.key_norm(v_stack).to(acc)                     # (..., K, D)
        q = self.query.to(acc)                                       # (D,)
        logits = (k_stack * q).sum(dim=-1)                           # (..., K)
        weights = F.softmax(logits, dim=-1).unsqueeze(-1)            # (..., K, 1)
        out = (weights * v_stack.to(acc)).sum(dim=-2)                # (..., D)
        return out.to(dt)

    def forward(self, states: list[torch.Tensor]) -> torch.Tensor:
        if len(states) == 1:
            return states[0]
        return self._mix_stacked(torch.stack(states, dim=-2))


class MoRDepthRouter(nn.Module):
    """Continuous sparse chunk-level MoR depth gate (`exact 0.0` skipping for `p <= tau`)."""

    def __init__(self, d_model: int, tau: float = 0.35, init_bias: float = 0.4):
        super().__init__()
        self.d_model = int(d_model)
        self.tau = float(tau)
        self.inv_span = 1.0 / max(1e-4, 1.0 - self.tau)
        self.norm = V5RMSNorm(self.d_model)
        self.proj = nn.Linear(self.d_model, 1, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.proj.weight, std=0.02)
            nn.init.constant_(self.proj.bias, float(init_bias))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        acc = _acc_dtype_for(x.dtype)
        p_cont = torch.sigmoid(self.proj(self.norm(x)).to(acc))
        g_sparse = F.relu(p_cont - self.tau) * self.inv_span
        return p_cont, g_sparse


class SharedKVLocalSWAAttention(nn.Module):
    """
    Causal `W=8` RoPE sliding-window attention supporting `Pass-1 Commit / Read-Only Passes 2..T`
    (`Step-1 KV Sharing`, `+0 B` streaming RAM, exact `< 1e-12` FP64 batch/stream parity).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int = 8,
        n_kv_heads: int | None = None,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.head_dim = self.d_model // self.n_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be even for RoPE")
        self.n_kv_heads = self.n_heads if n_kv_heads is None else int(n_kv_heads)
        if self.n_kv_heads < 1 or self.n_kv_heads > self.n_heads or (self.n_heads % self.n_kv_heads) != 0:
            raise ValueError(
                f"n_kv_heads={self.n_kv_heads} must divide n_heads={self.n_heads} cleanly"
            )
        self.n_kv_groups = self.n_heads // self.n_kv_heads
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.window_size = int(max(1, window_size))

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.kv_dim, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        with torch.no_grad():
            self.out_proj.weight.mul_(0.70)

        m0, mi, bq = build_swa_block_masks(self.window_size, 256)
        self._swa_block_q = bq
        self.register_buffer("_swa_mask0", m0, persistent=False)
        self.register_buffer("_swa_mask_inner", mi, persistent=False)

    def _rope_for_pos(
        self, pos: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        acc = _acc_dtype_for(dtype)
        half = self.head_dim // 2
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, half, device=device, dtype=acc) / float(half))
        )
        ang = float(pos) * inv_freq
        return torch.cos(ang).to(dtype).view(1, 1, half), torch.sin(ang).to(dtype).view(1, 1, half)

    def _rope_seq(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if dtype != torch.float64:
            cos_tab, sin_tab = get_cached_rope_cos_sin(
                seq_len, device, dtype, head_dim=self.head_dim, base=10000.0
            )
            return cos_tab.view(1, 1, seq_len, -1), sin_tab.view(1, 1, seq_len, -1)
        half = self.head_dim // 2
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float64) / float(half))
        )
        pos = torch.arange(seq_len, device=device, dtype=torch.float64).unsqueeze(1)
        ang = pos * inv_freq.unsqueeze(0)
        return (
            torch.cos(ang).view(1, 1, seq_len, half),
            torch.sin(ang).view(1, 1, seq_len, half),
        )

    def _attend_seq(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        """Exact causal window-`W` attention over `(B, H, M, Dh)` / `(B, H_kv, M, Dh)` tensors."""
        B, H, M, Dh = q.shape
        dt = q.dtype
        W = self.window_size
        if self.n_kv_groups > 1:
            k = k.repeat_interleave(self.n_kv_groups, dim=1)
            v = v.repeat_interleave(self.n_kv_groups, dim=1)
        if dt != torch.float64:
            y = sliding_window_sdpa(
                q, k, v, W, self._swa_mask0, self._swa_mask_inner, self._swa_block_q
            )
            return y.transpose(1, 2).contiguous().view(B, M, self.d_model)

        # Exact FP64 causal sliding-window attention (matches `step` to < 1e-13)
        scale = 1.0 / math.sqrt(float(Dh))
        s_idx = torch.arange(M, device=q.device, dtype=torch.long).view(1, M)
        t_idx = torch.arange(M, device=q.device, dtype=torch.long).view(M, 1)
        vis = (s_idx <= t_idx) & (s_idx > t_idx - W)
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        scores = scores.masked_fill(~vis.view(1, 1, M, M), -1e9)
        probs = F.softmax(scores, dim=-1)
        y = torch.matmul(probs, v)
        return y.transpose(1, 2).contiguous().view(B, M, self.d_model)

    def forward_commit(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pass-1 commit forward: returns `(out, k_rope_store, v_store)`."""
        B, M, _ = x.shape
        H, H_kv, Dh = self.n_heads, self.n_kv_heads, self.head_dim
        dt = x.dtype
        cos, sin = self._rope_seq(M, x.device, dt)

        q = apply_rope(self.q_proj(x).view(B, M, H, Dh).transpose(1, 2), cos, sin)
        k_rope = apply_rope(self.k_proj(x).view(B, M, H_kv, Dh).transpose(1, 2), cos, sin).to(dt)
        v_store = self.v_proj(x).view(B, M, H_kv, Dh).transpose(1, 2).to(dt)

        y = self._attend_seq(q, k_rope, v_store)
        return self.out_proj(y), k_rope, v_store

    def forward_readonly(
        self,
        x: torch.Tensor,
        k_rope_store: torch.Tensor,
        v_store: torch.Tensor,
    ) -> torch.Tensor:
        """Read-only Pass `2..T` forward: fresh `q_proj` attending over Pass-1 `(K, V)`."""
        B, M, _ = x.shape
        H, Dh = self.n_heads, self.head_dim
        dt = x.dtype
        cos, sin = self._rope_seq(M, x.device, dt)

        q = apply_rope(self.q_proj(x).view(B, M, H, Dh).transpose(1, 2), cos, sin)
        y = self._attend_seq(q, k_rope_store, v_store)
        return self.out_proj(y)

    @torch.no_grad()
    def prefill_commit_with_state(
        self,
        x: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M, _ = x.shape
        if B != 1:
            raise ValueError(f"prefill_commit_with_state requires B == 1, got B={B}")
        out, k_rope, v_store = self.forward_commit(x)
        W = self.window_size
        t_start = max(0, M - W)
        slots = torch.arange(t_start, M, device=x.device, dtype=torch.long) % W
        k_ring.zero_()
        v_ring.zero_()
        k_ring[:, slots] = k_rope[:, :, t_start:].transpose(1, 2)
        v_ring[:, slots] = v_store[:, :, t_start:].transpose(1, 2)
        return out, k_rope, v_store, k_ring, v_ring

    def _attend_step(
        self,
        q: torch.Tensor,       # (B, H, Dh)
        k_ring: torch.Tensor,  # (B, W, H_kv, Dh)
        v_ring: torch.Tensor,  # (B, W, H_kv, Dh)
        pos: int,
    ) -> torch.Tensor:
        B = q.size(0)
        dt = q.dtype
        acc = _acc_dtype_for(dt)
        W = self.window_size
        k_use = k_ring[:, : pos + 1] if pos < W else k_ring
        v_use = v_ring[:, : pos + 1] if pos < W else v_ring
        if self.n_kv_groups > 1:
            k_use = k_use.repeat_interleave(self.n_kv_groups, dim=2)
            v_use = v_use.repeat_interleave(self.n_kv_groups, dim=2)
        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = (
            torch.matmul(q.to(acc).unsqueeze(2), k_use.to(acc).permute(0, 2, 3, 1)) * scale
        )
        probs = F.softmax(scores, dim=-1)
        y = torch.matmul(probs, v_use.to(acc).permute(0, 2, 1, 3)).to(dt).reshape(B, self.d_model)
        return self.out_proj(y)

    @torch.no_grad()
    def step_commit(
        self,
        x_t: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x_t.size(0)
        dt = x_t.dtype
        H, H_kv, Dh = self.n_heads, self.n_kv_heads, self.head_dim
        cos, sin = self._rope_for_pos(pos, x_t.device, dt)
        q = apply_rope(self.q_proj(x_t).view(B, H, Dh), cos, sin)
        k = apply_rope(self.k_proj(x_t).view(B, H_kv, Dh), cos, sin).to(dt)
        v = self.v_proj(x_t).view(B, H_kv, Dh).to(dt)

        slot = pos % self.window_size
        k_ring[:, slot] = k
        v_ring[:, slot] = v
        return self._attend_step(q, k_ring, v_ring, pos), k_ring, v_ring

    @torch.no_grad()
    def step_readonly(
        self,
        x_t: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        pos: int,
    ) -> torch.Tensor:
        B = x_t.size(0)
        dt = x_t.dtype
        H, Dh = self.n_heads, self.head_dim
        cos, sin = self._rope_for_pos(pos, x_t.device, dt)
        q = apply_rope(self.q_proj(x_t).view(B, H, Dh), cos, sin)
        return self._attend_step(q, k_ring, v_ring, pos)


class SharedKVLocalSWABlock(nn.Module):
    """Pre-RMSNorm `SharedKVLocalSWAAttention + SwiGLU` block for Probe 3 & Phase R-4 GQA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        window_size: int = 8,
        n_kv_heads: int | None = None,
    ):
        super().__init__()
        self.norm1 = V5RMSNorm(d_model)
        self.attn = SharedKVLocalSWAAttention(
            d_model, n_heads, window_size=window_size, n_kv_heads=n_kv_heads
        )
        self.norm2 = V5RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, int(d_ff))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _, _ = self.forward_commit(x)
        return y

    def forward_commit(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, k_rope, v_store = self.attn.forward_commit(fast_rms_norm(x, self.norm1))
        x = x + attn_out
        x = x + self.mlp(fast_rms_norm(x, self.norm2))
        return x, k_rope, v_store

    def forward_readonly(
        self,
        x: torch.Tensor,
        k_rope_store: torch.Tensor,
        v_store: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn.forward_readonly(fast_rms_norm(x, self.norm1), k_rope_store, v_store)
        x = x + self.mlp(fast_rms_norm(x, self.norm2))
        return x

    @torch.no_grad()
    def prefill_with_state(
        self,
        x: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y, _, _, k_ring, v_ring = self.prefill_commit_with_state(x, k_ring, v_ring)
        return y, k_ring, v_ring

    @torch.no_grad()
    def prefill_commit_with_state(
        self,
        x: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, k_rope, v_store, k_ring, v_ring = self.attn.prefill_commit_with_state(
            self.norm1(x), k_ring, v_ring
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, k_rope, v_store, k_ring, v_ring

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.step_commit(x_t, k_ring, v_ring, pos)

    @torch.no_grad()
    def step_commit(
        self,
        x_t: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, k_ring, v_ring = self.attn.step_commit(self.norm1(x_t), k_ring, v_ring, pos)
        x_t = x_t + attn_out
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t, k_ring, v_ring

    @torch.no_grad()
    def step_readonly(
        self,
        x_t: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        pos: int,
    ) -> torch.Tensor:
        x_t = x_t + self.attn.step_readonly(self.norm1(x_t), k_ring, v_ring, pos)
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t
