"""
Calcite v7 Gated DeltaProduct + KDA Linear State Layer (`calcite_v7/delta_product.py`).

Axis-1 linear memory primitive replacing `UHW` (deleting precision matrix, Joseph form,
and Kalman preconditioning for -50% linear matrix state RAM):
- Single fp32/fp64 matrix state `S_t in R^{D x D}` per head.
- KDA low-rank channel-wise decay gate `alpha_t in (0, 1)^D` (`min(shape) < 32` -> AdamW).
- `n_h in {1..4}` sequential generalized Householder-Delta updates (`beta in (0, 2)`).
- Free detached residual surprise `u_t = min(mean_j(||v_eff_j - S^{(j)} k_j||_2 / sqrt(D)), 1.5)`.
- Canonical inclusive-causal read-after-update `y_t = S_t @ q_t` + low-rank KDA output gate.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm

from .dp_triton import (
    dp_matrix_scan_triton,
    dp_matrix_scan_triton_with_hist,
    dp_prefill_scan_triton,
    dp_step_triton,
    is_dp_triton_available,
)
from .fast_cpu_ops import (
    dp_prefill_scan_cpu,
    dp_step_cpu,
    is_fast_cpu_ops_available,
)
from .recurrent import fast_rms_norm


def _acc_dtype_for(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


@dataclass
class DeltaProductStreamState:
    S_mat: torch.Tensor          # (B*H, D, D) acc_dt
    ring_z: torch.Tensor         # (B, 3, d_model) model dtype
    running_z_sum: torch.Tensor  # (B, d_model) acc_dt
    z_ptr: int = 0
    step_count: int = 0

    def memory_bytes(self) -> int:
        b = max(1, int(self.ring_z.size(0)))
        total = 0
        for t in (self.S_mat, self.ring_z, self.running_z_sum):
            total += int(t.numel() * t.element_size())
        return total // b


@torch.jit.script
def _dp_block_scan_jit(
    S0: torch.Tensor,     # (BH, D, D) acc_dt
    q_blk: torch.Tensor,  # (L, BH, D) acc_dt
    k_blk: torch.Tensor,  # (L, BH, N_H, D) acc_dt
    v_blk: torch.Tensor,  # (L, BH, N_H, D) acc_dt
    b_blk: torch.Tensor,  # (L, BH, N_H) acc_dt in (0, 2)
    a_blk: torch.Tensor,  # (L, BH, D) acc_dt in (0, 1)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact reference Gated DeltaProduct + KDA block scan:
      S^{(0)} = S_{m-1} * diag(alpha_m)
      For j = 0 .. n_h - 1:
        v_eff_j = v_j / sqrt(1 + mean(v_j^2))
        r_j = v_eff_j - S^{(j)} k_j
        S^{(j+1)} = S^{(j)} + beta_j * r_j k_j^T
      u_m = clamp(mean_j(||r_j||_2 / sqrt(D)), max=1.5)  (detached)
      y_m = S^{(n_h)} q_m
    """
    blen = q_blk.size(0)
    bh = q_blk.size(1)
    d = q_blk.size(2)
    n_h = k_blk.size(2)
    inv_d = 1.0 / float(d)
    inv_nh = 1.0 / float(n_h)
    S_mat = S0

    outs: list[torch.Tensor] = []
    us: list[torch.Tensor] = []

    for m in range(blen):
        S_mat = S_mat * a_blk[m].unsqueeze(1)
        u_acc = torch.zeros(bh, device=S0.device, dtype=S0.dtype)
        for j in range(n_h):
            kj = k_blk[m, :, j, :]
            vj = v_blk[m, :, j, :]
            bj = b_blk[m, :, j]
            sv = torch.rsqrt(1.0 + vj.pow(2).sum(dim=-1, keepdim=True) * inv_d)
            v_eff = vj * sv
            p = torch.bmm(S_mat, kj.unsqueeze(-1)).squeeze(-1)
            r = v_eff - p
            u_acc = u_acc + torch.sqrt(r.detach().pow(2).sum(dim=-1) * inv_d + 1e-8)
            S_mat = S_mat + torch.bmm((bj.unsqueeze(-1) * r).unsqueeze(-1), kj.unsqueeze(1))
        y = torch.bmm(S_mat, q_blk[m].unsqueeze(-1)).squeeze(-1)
        outs.append(y)
        us.append((u_acc * inv_nh).clamp(max=1.5))

    return torch.stack(outs, dim=0), torch.stack(us, dim=0), S_mat


class _CheckpointedDPMatrixScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_m: torch.Tensor,
        k_m: torch.Tensor,
        v_m: torch.Tensor,
        b_m: torch.Tensor,
        a_m: torch.Tensor,
        Bc: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        acc_dt = _acc_dtype_for(q_m.dtype)
        with torch.amp.autocast(q_m.device.type, enabled=False):
            q_f = q_m.to(acc_dt)
            k_f = k_m.to(acc_dt)
            v_f = v_m.to(acc_dt)
            b_f = b_m.to(acc_dt)
            a_f = a_m.to(acc_dt)
            M_len, BH, D = q_f.shape
            n_blocks = max(1, (M_len + Bc - 1) // Bc)
            S_starts = torch.empty(n_blocks, BH, D, D, device=q_f.device, dtype=acc_dt)
            S_cur = torch.zeros(BH, D, D, device=q_f.device, dtype=acc_dt)
            out_all = torch.empty(M_len, BH, D, device=q_f.device, dtype=acc_dt)
            u_all = torch.empty(M_len, BH, device=q_f.device, dtype=acc_dt)
            for bi in range(n_blocks):
                s = bi * Bc
                e = min(M_len, s + Bc)
                S_starts[bi].copy_(S_cur)
                o_b, u_b, S_cur = _dp_block_scan_jit(
                    S_cur, q_f[s:e], k_f[s:e], v_f[s:e], b_f[s:e], a_f[s:e]
                )
                out_all[s:e].copy_(o_b)
                u_all[s:e].copy_(u_b)
        ctx.save_for_backward(q_f, k_f, v_f, b_f, a_f, S_starts)
        ctx.Bc = Bc
        ctx.mark_non_differentiable(u_all)
        return out_all, u_all

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_u: torch.Tensor | None):
        del grad_u
        q_f, k_f, v_f, b_f, a_f, S_starts = ctx.saved_tensors
        Bc = int(ctx.Bc)
        acc_dt = q_f.dtype
        M_len, BH, D = q_f.shape
        n_blocks = S_starts.size(0)

        dq = torch.zeros_like(q_f)
        dk = torch.zeros_like(k_f)
        dv = torch.zeros_like(v_f)
        db = torch.zeros_like(b_f)
        da = torch.zeros_like(a_f)
        g_S = torch.zeros(BH, D, D, device=q_f.device, dtype=acc_dt)

        with torch.amp.autocast(q_f.device.type, enabled=False):
            go_f = grad_out.to(acc_dt)
            for bi in range(n_blocks - 1, -1, -1):
                s = bi * Bc
                e = min(M_len, s + Bc)
                S0 = S_starts[bi].detach().requires_grad_(True)
                qb = q_f[s:e].detach().requires_grad_(True)
                kb = k_f[s:e].detach().requires_grad_(True)
                vb = v_f[s:e].detach().requires_grad_(True)
                bb = b_f[s:e].detach().requires_grad_(True)
                ab = a_f[s:e].detach().requires_grad_(True)
                go_b = go_f[s:e]
                with torch.enable_grad():
                    o_b, _, S_end = _dp_block_scan_jit(S0, qb, kb, vb, bb, ab)
                    g_S, g_qb, g_kb, g_vb, g_bb, g_ab = torch.autograd.grad(
                        (o_b, S_end), (S0, qb, kb, vb, bb, ab), (go_b, g_S)
                    )
                dq[s:e].copy_(g_qb)
                dk[s:e].copy_(g_kb)
                dv[s:e].copy_(g_vb)
                db[s:e].copy_(g_bb)
                da[s:e].copy_(g_ab)

        return dq, dk, dv, db, da, None


@torch.jit.script
def _dp_block_scan_with_hist_jit(
    S0: torch.Tensor,     # (BH, D, D) acc_dt
    q_blk: torch.Tensor,  # (L, BH, D) acc_dt
    k_blk: torch.Tensor,  # (L, BH, N_H, D) acc_dt
    v_blk: torch.Tensor,  # (L, BH, N_H, D) acc_dt
    b_blk: torch.Tensor,  # (L, BH, N_H) acc_dt
    a_blk: torch.Tensor,  # (L, BH, D) acc_dt
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference Gated DeltaProduct block scan also emitting per-chunk `S_t` history."""
    blen = q_blk.size(0)
    bh = q_blk.size(1)
    d = q_blk.size(2)
    n_h = k_blk.size(2)
    inv_d = 1.0 / float(d)
    inv_nh = 1.0 / float(n_h)
    S_mat = S0

    outs: list[torch.Tensor] = []
    us: list[torch.Tensor] = []
    s_hist: list[torch.Tensor] = []

    for m in range(blen):
        S_mat = S_mat * a_blk[m].unsqueeze(1)
        u_acc = torch.zeros(bh, device=S0.device, dtype=S0.dtype)
        for j in range(n_h):
            kj = k_blk[m, :, j, :]
            vj = v_blk[m, :, j, :]
            bj = b_blk[m, :, j]
            sv = torch.rsqrt(1.0 + vj.pow(2).sum(dim=-1, keepdim=True) * inv_d)
            v_eff = vj * sv
            p = torch.bmm(S_mat, kj.unsqueeze(-1)).squeeze(-1)
            r = v_eff - p
            u_acc = u_acc + torch.sqrt(r.detach().pow(2).sum(dim=-1) * inv_d + 1e-8)
            S_mat = S_mat + torch.bmm((bj.unsqueeze(-1) * r).unsqueeze(-1), kj.unsqueeze(1))
        s_hist.append(S_mat)
        y = torch.bmm(S_mat, q_blk[m].unsqueeze(-1)).squeeze(-1)
        outs.append(y)
        us.append((u_acc * inv_nh).clamp(max=1.5))

    return (
        torch.stack(outs, dim=0),
        torch.stack(us, dim=0),
        torch.stack(s_hist, dim=0),
        S_mat,
    )


class _CheckpointedDPMatrixScanWithHistFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_m: torch.Tensor,
        k_m: torch.Tensor,
        v_m: torch.Tensor,
        b_m: torch.Tensor,
        a_m: torch.Tensor,
        Bc: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        acc_dt = _acc_dtype_for(q_m.dtype)
        with torch.amp.autocast(q_m.device.type, enabled=False):
            q_f = q_m.to(acc_dt)
            k_f = k_m.to(acc_dt)
            v_f = v_m.to(acc_dt)
            b_f = b_m.to(acc_dt)
            a_f = a_m.to(acc_dt)
            M_len, BH, D = q_f.shape
            n_blocks = max(1, (M_len + Bc - 1) // Bc)
            S_starts = torch.empty(n_blocks, BH, D, D, device=q_f.device, dtype=acc_dt)
            S_hist = torch.empty(M_len, BH, D, D, device=q_f.device, dtype=acc_dt)
            S_cur = torch.zeros(BH, D, D, device=q_f.device, dtype=acc_dt)
            out_all = torch.empty(M_len, BH, D, device=q_f.device, dtype=acc_dt)
            u_all = torch.empty(M_len, BH, device=q_f.device, dtype=acc_dt)
            for bi in range(n_blocks):
                s = bi * Bc
                e = min(M_len, s + Bc)
                S_starts[bi].copy_(S_cur)
                o_b, u_b, h_b, S_cur = _dp_block_scan_with_hist_jit(
                    S_cur, q_f[s:e], k_f[s:e], v_f[s:e], b_f[s:e], a_f[s:e]
                )
                out_all[s:e].copy_(o_b)
                u_all[s:e].copy_(u_b)
                S_hist[s:e].copy_(h_b)
        ctx.save_for_backward(q_f, k_f, v_f, b_f, a_f, S_starts)
        ctx.Bc = Bc
        ctx.mark_non_differentiable(u_all, S_hist)
        return out_all, u_all, S_hist

    @staticmethod
    def backward(
        ctx,
        grad_out: torch.Tensor,
        grad_u: torch.Tensor | None,
        grad_s_hist: torch.Tensor | None,
    ):
        del grad_s_hist
        return _CheckpointedDPMatrixScanFn.backward(ctx, grad_out, grad_u)


class GatedDeltaProductLayer(nn.Module):
    """Gated DeltaProduct (`n_h` Householder reflections/chunk) + KDA channel-wise decay."""

    def __init__(
        self,
        d_model: int,
        mem_heads: int = 5,
        mem_dim: int = 32,
        n_h: int = 2,
        alpha_rank: int = 24,
        out_gate_rank: int = 24,
        timescale_mode: str = "multiband",
        block_size: int = 8,
        use_fast_kernels: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.H = int(max(2, mem_heads))
        self.D = int(mem_dim)
        self.n_h = int(max(1, n_h))
        self.total_dim = self.H * self.D
        self.alpha_rank = int(max(4, min(30, alpha_rank)))
        self.out_gate_rank = int(max(4, min(30, out_gate_rank)))
        self.timescale_mode = str(timescale_mode)
        self.block_size = int(max(4, block_size))
        self.use_fast_kernels = bool(use_fast_kernels)

        self.lex_logit = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
        self.lex_norm = V5RMSNorm(self.d_model)

        self.conv_q = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=4, groups=self.d_model, bias=True
        )
        self.conv_k = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=4, groups=self.d_model, bias=True
        )
        with torch.no_grad():
            self.conv_q.weight.zero_()
            self.conv_q.weight[:, :, 3].fill_(1.0)
            self.conv_q.bias.zero_()
            self.conv_k.weight.zero_()
            self.conv_k.weight[:, :, 3].fill_(1.0)
            self.conv_k.bias.zero_()

        self.qk_norm = V5RMSNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.total_dim, bias=False)
        # Independent random init across n_h sub-steps so reflections do not cancel (H^2 = I)
        self.k_proj = nn.Linear(self.d_model, self.n_h * self.total_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.n_h * self.total_dim, bias=False)

        # Low-rank KDA channel-wise decay (`min(shape) < 32` -> AdamW, FP16-ready)
        self.alpha_down = nn.Linear(self.d_model, self.alpha_rank, bias=False)
        self.alpha_up = nn.Linear(self.alpha_rank, self.total_dim, bias=True)

        # Scalar Householder step size per (head, sub-step) in (0, 2)
        self.beta_proj = nn.Linear(self.d_model, self.H * self.n_h, bias=True)

        # Low-rank KDA output gate (`min(shape) < 32` -> AdamW)
        self.g_down = nn.Linear(self.d_model, self.out_gate_rank, bias=False)
        self.g_up = nn.Linear(self.out_gate_rank, self.total_dim, bias=True)

        if self.timescale_mode == "fast_mid":
            a_init = torch.linspace(1.5, 6.5, steps=self.H)
        elif self.timescale_mode == "mid_slow":
            a_init = torch.linspace(2.5, 8.0, steps=self.H)
        else:
            a_init = torch.linspace(2.0, 7.5, steps=self.H)

        with torch.no_grad():
            nn.init.normal_(self.alpha_down.weight, std=0.02)
            nn.init.normal_(self.alpha_up.weight, std=0.02)
            self.alpha_up.bias.copy_(
                a_init.unsqueeze(-1).expand(self.H, self.D).reshape(self.total_dim)
            )
            nn.init.normal_(self.beta_proj.weight, std=0.02)
            self.beta_proj.bias.zero_()
            nn.init.normal_(self.g_down.weight, std=0.02)
            nn.init.normal_(self.g_up.weight, std=0.02)
            self.g_up.bias.zero_()

        self.out_norm = V5RMSNorm(self.total_dim)
        self.out_proj = nn.Linear(self.total_dim, self.d_model, bias=False)
        with torch.no_grad():
            self.out_proj.weight.mul_(0.70)

        self.last_query_surprise: torch.Tensor | None = None
        self.last_write_surprise: torch.Tensor | None = None
        self._last_b_mean_t: torch.Tensor | None = None
        self._last_b_gt1_frac_t: torch.Tensor | None = None
        self._last_u_mean_t: torch.Tensor | None = None

    @staticmethod
    def _safe_unit(v: torch.Tensor) -> torch.Tensor:
        vf = v.to(_acc_dtype_for(v.dtype))
        return vf * torch.rsqrt(vf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

    @staticmethod
    def _dw_conv4_batch(zc: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        M = zc.size(1)
        zp = F.pad(zc, (0, 0, 3, 0))
        w = conv.weight.squeeze(1)
        if w.dtype != zc.dtype:
            w = w.to(zc.dtype)
        out = (
            zp[:, 0:M] * w[:, 0]
            + zp[:, 1 : M + 1] * w[:, 1]
            + zp[:, 2 : M + 2] * w[:, 2]
            + zp[:, 3 : M + 3] * w[:, 3]
        )
        if conv.bias is not None:
            b = conv.bias if conv.bias.dtype == zc.dtype else conv.bias.to(zc.dtype)
            out = out + b
        return out

    def compute_state_bytes(self, dtype_bytes: int = 2) -> int:
        acc_b = 8 if int(dtype_bytes) == 8 else 4
        mat_b = self.H * self.D * self.D * acc_b
        ring_b = 3 * self.d_model * int(dtype_bytes) + self.d_model * acc_b
        return int(mat_b + ring_b)

    def forward(
        self, x: torch.Tensor, h_lex: torch.Tensor | None = None
    ) -> torch.Tensor:
        out, _ = self.forward_commit(x, h_lex=h_lex, need_s_hist=False)
        return out

    def _commit_core(
        self,
        x: torch.Tensor,
        h_lex: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-tensor zero-side-effect commit core (`fullgraph=True` compilable with custom_op)."""
        B, M, _ = x.shape
        dt = x.dtype
        acc_dt = _acc_dtype_for(dt)
        BH = B * self.H

        x_u = self._safe_unit(x)
        if h_lex is not None:
            w_lex = torch.sigmoid(self.lex_logit.to(acc_dt))
            hl_n = fast_rms_norm(h_lex.to(dt), self.lex_norm)
            z_u = self._safe_unit(w_lex * self._safe_unit(hl_n) + (1.0 - w_lex) * x_u)
        else:
            z_u = x_u

        steps = torch.arange(1, M + 1, device=x.device, dtype=acc_dt).view(1, M, 1)
        zc = (z_u - torch.cumsum(z_u, dim=1) / (steps + 2.0)).to(dt)

        qc = self._dw_conv4_batch(zc, self.conv_q)
        kc = self._dw_conv4_batch(zc, self.conv_k)
        q_seq = self._safe_unit(
            self.q_proj(fast_rms_norm(qc, self.qk_norm)).view(B, M, self.H, self.D)
        )
        k_seq = self._safe_unit(
            self.k_proj(fast_rms_norm(kc, self.qk_norm)).view(B, M, self.H, self.n_h, self.D)
        )

        v_seq = self.v_proj(x).to(acc_dt).view(B, M, self.H, self.n_h, self.D)
        a_seq = torch.sigmoid(self.alpha_up(F.silu(self.alpha_down(x)))).to(acc_dt).view(
            B, M, self.H, self.D
        )
        b_seq = (2.0 * torch.sigmoid(self.beta_proj(x))).to(acc_dt).view(B, M, self.H, self.n_h)
        g_out = torch.sigmoid(self.g_up(F.silu(self.g_down(x)))).to(dt)

        q_m = q_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D).contiguous()
        k_m = k_seq.permute(1, 0, 2, 3, 4).reshape(M, BH, self.n_h, self.D).contiguous()
        v_m = v_seq.permute(1, 0, 2, 3, 4).reshape(M, BH, self.n_h, self.D).contiguous()
        b_m = b_seq.permute(1, 0, 2, 3).reshape(M, BH, self.n_h).contiguous()
        a_m = a_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D).contiguous()

        use_triton = (
            self.use_fast_kernels
            and x.is_cuda
            and dt != torch.float64
            and is_dp_triton_available(x.device, self.D, self.n_h)
        )
        if use_triton:
            out_m, u_m = dp_matrix_scan_triton(
                q_m, k_m, v_m, b_m, a_m, Bc=self.block_size
            )
        else:
            with torch.amp.autocast(x.device.type, enabled=False):
                out_m, u_m = _CheckpointedDPMatrixScanFn.apply(
                    q_m, k_m, v_m, b_m, a_m, self.block_size
                )

        u_surp = u_m.detach().view(M, B, self.H).permute(1, 0, 2)  # (B, M, H)
        b_det = b_seq.detach()
        b_mean = b_det.mean()
        b_gt1_frac = (b_det > 1.0).float().mean()
        u_mean = u_surp.mean()

        read_seq = (
            out_m.view(M, B, self.H, self.D)
            .permute(1, 0, 2, 3)
            .reshape(B, M, self.total_dim)
            .to(dt)
        )
        normed_read = fast_rms_norm(read_seq, self.out_norm) * g_out
        return self.out_proj(normed_read), u_surp, b_mean, b_gt1_frac, u_mean

    def forward_commit(
        self,
        x: torch.Tensor,
        h_lex: torch.Tensor | None = None,
        *,
        need_s_hist: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Pass-1 commit forward; when `need_s_hist=True` also returns detached `(B, M, H, D, D)` `S_hist`."""
        if not need_s_hist:
            out, u_surp, b_mean, b_gt1_frac, u_mean = self._commit_core(x, h_lex)
            self.last_query_surprise = u_surp
            self.last_write_surprise = u_surp
            self._last_b_mean_t = b_mean
            self._last_b_gt1_frac_t = b_gt1_frac
            self._last_u_mean_t = u_mean
            return out, None

        B, M, _ = x.shape
        dt = x.dtype
        acc_dt = _acc_dtype_for(dt)
        BH = B * self.H

        x_u = self._safe_unit(x)
        if h_lex is not None:
            w_lex = torch.sigmoid(self.lex_logit.to(acc_dt))
            z_u = self._safe_unit(
                w_lex * self._safe_unit(fast_rms_norm(h_lex.to(dt), self.lex_norm))
                + (1.0 - w_lex) * x_u
            )
        else:
            z_u = x_u

        steps = torch.arange(1, M + 1, device=x.device, dtype=acc_dt).view(1, M, 1)
        zc = (z_u - torch.cumsum(z_u, dim=1) / (steps + 2.0)).to(dt)

        qc = self._dw_conv4_batch(zc, self.conv_q)
        kc = self._dw_conv4_batch(zc, self.conv_k)
        q_seq = self._safe_unit(
            self.q_proj(fast_rms_norm(qc, self.qk_norm)).view(B, M, self.H, self.D)
        )
        k_seq = self._safe_unit(
            self.k_proj(fast_rms_norm(kc, self.qk_norm)).view(B, M, self.H, self.n_h, self.D)
        )

        v_seq = self.v_proj(x).to(acc_dt).view(B, M, self.H, self.n_h, self.D)
        a_seq = torch.sigmoid(self.alpha_up(F.silu(self.alpha_down(x)))).to(acc_dt).view(
            B, M, self.H, self.D
        )
        b_seq = (2.0 * torch.sigmoid(self.beta_proj(x))).to(acc_dt).view(B, M, self.H, self.n_h)
        g_out = torch.sigmoid(self.g_up(F.silu(self.g_down(x)))).to(dt)

        q_m = q_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D).contiguous()
        k_m = k_seq.permute(1, 0, 2, 3, 4).reshape(M, BH, self.n_h, self.D).contiguous()
        v_m = v_seq.permute(1, 0, 2, 3, 4).reshape(M, BH, self.n_h, self.D).contiguous()
        b_m = b_seq.permute(1, 0, 2, 3).reshape(M, BH, self.n_h).contiguous()
        a_m = a_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D).contiguous()

        use_triton = (
            self.use_fast_kernels
            and x.is_cuda
            and dt != torch.float64
            and is_dp_triton_available(x.device, self.D, self.n_h)
        )
        with torch.amp.autocast(x.device.type, enabled=False):
            if use_triton:
                out_m, u_m, s_hist_m = dp_matrix_scan_triton_with_hist(
                    q_m, k_m, v_m, b_m, a_m, Bc=self.block_size
                )
            else:
                out_m, u_m, s_hist_m = _CheckpointedDPMatrixScanWithHistFn.apply(
                    q_m, k_m, v_m, b_m, a_m, self.block_size
                )
            s_hist_out = (
                s_hist_m.detach()
                .view(M, B, self.H, self.D, self.D)
                .permute(1, 0, 2, 3, 4)
                .contiguous()
            )

        u_surp = u_m.detach().view(M, B, self.H).permute(1, 0, 2)  # (B, M, H)
        self.last_query_surprise = u_surp
        self.last_write_surprise = u_surp
        with torch.no_grad():
            b_det = b_seq.detach()
            self._last_b_mean_t = b_det.mean()
            self._last_b_gt1_frac_t = (b_det > 1.0).float().mean()
            self._last_u_mean_t = u_surp.mean()

        read_seq = (
            out_m.view(M, B, self.H, self.D).permute(1, 0, 2, 3).reshape(B, M, self.total_dim)
        )
        normed_read = fast_rms_norm(read_seq.to(dt), self.out_norm) * g_out
        return self.out_proj(normed_read), s_hist_out

    def forward_readonly(self, x: torch.Tensor, s_hist: torch.Tensor) -> torch.Tensor:
        """Read-only Pass `2..T` query against committed Pass-1 `s_hist` `(B, M, H, D, D)`."""
        B, M, _ = x.shape
        dt = x.dtype
        acc_dt = _acc_dtype_for(dt)
        q_ro = self._safe_unit(self.q_proj(self.qk_norm(x)).view(B, M, self.H, self.D))
        g_out = torch.sigmoid(self.g_up(F.silu(self.g_down(x)))).to(dt)
        with torch.amp.autocast(x.device.type, enabled=False):
            read_seq = torch.einsum(
                "bmhij,bmhj->bmhi", s_hist.to(acc_dt), q_ro.to(acc_dt)
            ).reshape(B, M, self.total_dim)
        normed_read = self.out_norm(read_seq.to(dt)) * g_out
        return self.out_proj(normed_read)

    # ------------------------------------------------------------------
    # Strict O(1) Streaming API
    # ------------------------------------------------------------------

    def init_stream_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> DeltaProductStreamState:
        BH = batch_size * self.H
        acc_dt = _acc_dtype_for(dtype)
        return DeltaProductStreamState(
            S_mat=torch.zeros(BH, self.D, self.D, device=device, dtype=acc_dt),
            ring_z=torch.zeros(batch_size, 3, self.d_model, device=device, dtype=dtype),
            running_z_sum=torch.zeros(batch_size, self.d_model, device=device, dtype=acc_dt),
            z_ptr=0,
            step_count=0,
        )

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        h_lex_t: torch.Tensor | None,
        state: DeltaProductStreamState,
    ) -> torch.Tensor:
        """Executes ONE chunk step `(B, d_model)` matching batch `forward` to `< 1e-5`."""
        B = x_t.size(0)
        dt = x_t.dtype
        acc_dt = _acc_dtype_for(dt)
        BH = B * self.H

        x_u_t = self._safe_unit(x_t)
        if h_lex_t is not None:
            w_lex = torch.sigmoid(self.lex_logit.to(acc_dt))
            z_u_t = self._safe_unit(
                w_lex * self._safe_unit(fast_rms_norm(h_lex_t, self.lex_norm))
                + (1.0 - w_lex) * x_u_t
            )
        else:
            z_u_t = x_u_t

        state.step_count += 1
        state.running_z_sum.add_(z_u_t)
        zc_t = (z_u_t - state.running_z_sum / float(state.step_count + 2)).to(dt)

        ptr = state.z_ptr
        z_m3 = state.ring_z[:, ptr]
        z_m2 = state.ring_z[:, (ptr + 1) % 3]
        z_m1 = state.ring_z[:, (ptr + 2) % 3]

        wq = self.conv_q.weight.squeeze(1)
        if wq.dtype != dt:
            wq = wq.to(dt)
        qc_t = z_m3 * wq[:, 0] + z_m2 * wq[:, 1] + z_m1 * wq[:, 2] + zc_t * wq[:, 3]
        if self.conv_q.bias is not None:
            bq = self.conv_q.bias if self.conv_q.bias.dtype == dt else self.conv_q.bias.to(dt)
            qc_t = qc_t + bq

        wk = self.conv_k.weight.squeeze(1)
        if wk.dtype != dt:
            wk = wk.to(dt)
        kc_t = z_m3 * wk[:, 0] + z_m2 * wk[:, 1] + z_m1 * wk[:, 2] + zc_t * wk[:, 3]
        if self.conv_k.bias is not None:
            bk = self.conv_k.bias if self.conv_k.bias.dtype == dt else self.conv_k.bias.to(dt)
            kc_t = kc_t + bk

        state.ring_z[:, ptr] = zc_t
        state.z_ptr = (ptr + 1) % 3

        qt = self._safe_unit(
            self.q_proj(fast_rms_norm(qc_t, self.qk_norm)).view(B, self.H, self.D)
        ).reshape(BH, self.D)
        kt = self._safe_unit(
            self.k_proj(fast_rms_norm(kc_t, self.qk_norm)).view(B, self.H, self.n_h, self.D)
        ).reshape(BH, self.n_h, self.D)
        vt = self.v_proj(x_t).to(acc_dt).reshape(BH, self.n_h, self.D)
        at = torch.sigmoid(self.alpha_up(F.silu(self.alpha_down(x_t)))).to(acc_dt).reshape(
            BH, self.D
        )
        bt = (2.0 * torch.sigmoid(self.beta_proj(x_t))).to(acc_dt).reshape(BH, self.n_h)
        g_out_t = torch.sigmoid(self.g_up(F.silu(self.g_down(x_t)))).to(dt)

        use_triton_step = (
            self.use_fast_kernels
            and x_t.is_cuda
            and acc_dt == torch.float32
            and is_dp_triton_available(x_t.device, self.D, self.n_h)
        )
        use_cpu_step = (
            self.use_fast_kernels
            and (not x_t.is_cuda)
            and acc_dt == torch.float32
            and self.D <= 64
            and is_fast_cpu_ops_available()
        )
        with torch.amp.autocast(x_t.device.type, enabled=False):
            if use_triton_step:
                out_bh, u_bh = dp_step_triton(state.S_mat, qt, kt, vt, bt, at)
                read_t = out_bh.reshape(B, self.total_dim)
                u_t = u_bh.reshape(B, 1, self.H)
            elif use_cpu_step:
                out_bh, u_bh = dp_step_cpu(state.S_mat, qt, kt, vt, bt, at)
                read_t = out_bh.reshape(B, self.total_dim)
                u_t = u_bh.reshape(B, 1, self.H)
            else:
                inv_d = 1.0 / float(self.D)
                inv_nh = 1.0 / float(self.n_h)
                S_mat = state.S_mat * at.unsqueeze(1)
                u_acc = torch.zeros(BH, device=x_t.device, dtype=acc_dt)
                for j in range(self.n_h):
                    kj = kt[:, j, :]
                    vj = vt[:, j, :]
                    bj = bt[:, j]
                    sv = torch.rsqrt(1.0 + vj.pow(2).sum(dim=-1, keepdim=True) * inv_d)
                    v_eff = vj * sv
                    p = torch.bmm(S_mat, kj.unsqueeze(-1)).squeeze(-1)
                    r = v_eff - p
                    u_acc = u_acc + torch.sqrt(r.pow(2).sum(dim=-1) * inv_d + 1e-8)
                    S_mat = S_mat + torch.bmm((bj.unsqueeze(-1) * r).unsqueeze(-1), kj.unsqueeze(1))
                read_t = torch.bmm(S_mat, qt.unsqueeze(-1)).squeeze(-1).reshape(B, self.total_dim)
                state.S_mat.copy_(S_mat)
                u_t = (u_acc * inv_nh).clamp(max=1.5).reshape(B, 1, self.H)

        self.last_query_surprise = u_t
        self.last_write_surprise = u_t
        normed_read = fast_rms_norm(read_t.to(dt), self.out_norm) * g_out_t
        return self.out_proj(normed_read)

    @torch.no_grad()
    def read_only_step(
        self,
        x_t: torch.Tensor,
        state: DeltaProductStreamState,
    ) -> torch.Tensor:
        """Read-only Pass `2..T` chunk query against `state.S_mat` (ZERO state mutation, +0 B RAM)."""
        B = x_t.size(0)
        dt = x_t.dtype
        acc_dt = _acc_dtype_for(dt)
        BH = B * self.H
        qt = self._safe_unit(self.q_proj(self.qk_norm(x_t)).view(B, self.H, self.D)).reshape(
            BH, self.D
        )
        g_out_t = torch.sigmoid(self.g_up(F.silu(self.g_down(x_t)))).to(dt)
        with torch.amp.autocast(x_t.device.type, enabled=False):
            read_t = (
                torch.bmm(state.S_mat.to(acc_dt), qt.to(acc_dt).unsqueeze(-1))
                .squeeze(-1)
                .reshape(B, self.total_dim)
            )
        normed_read = self.out_norm(read_t.to(dt)) * g_out_t
        return self.out_proj(normed_read)

    @torch.no_grad()
    def prefill_with_state(
        self,
        x: torch.Tensor,
        h_lex: torch.Tensor | None,
        state: DeltaProductStreamState,
    ) -> torch.Tensor:
        out, _ = self.prefill_commit_with_state(x, h_lex, state, need_s_hist=False)
        return out

    @torch.no_grad()
    def prefill_commit_with_state(
        self,
        x: torch.Tensor,
        h_lex: torch.Tensor | None,
        state: DeltaProductStreamState,
        *,
        need_s_hist: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Vectorized causal prefill populating `DeltaProductStreamState` matching `step()`."""
        B, M, _ = x.shape
        if B != 1:
            raise ValueError(f"prefill_with_state requires B == 1, got B={B}")
        dt = x.dtype
        acc_dt = _acc_dtype_for(dt)
        BH = self.H

        x_u = self._safe_unit(x)
        if h_lex is not None:
            w_lex = torch.sigmoid(self.lex_logit.to(acc_dt))
            z_u = self._safe_unit(
                w_lex * self._safe_unit(fast_rms_norm(h_lex, self.lex_norm))
                + (1.0 - w_lex) * x_u
            )
        else:
            z_u = x_u

        steps = torch.arange(
            state.step_count + 1, state.step_count + M + 1, device=x.device, dtype=acc_dt
        ).view(1, M, 1)
        run_sum = state.running_z_sum.unsqueeze(1) + torch.cumsum(z_u, dim=1)
        zc = (z_u - run_sum / (steps + 2.0)).to(dt)

        state.running_z_sum.copy_(run_sum[:, -1])
        state.step_count += M
        n_tail = min(3, M)
        state.ring_z.zero_()
        state.ring_z[:, -n_tail:].copy_(zc[:, -n_tail:])
        state.z_ptr = 0

        qc = self._dw_conv4_batch(zc, self.conv_q)
        kc = self._dw_conv4_batch(zc, self.conv_k)
        q_seq = self._safe_unit(
            self.q_proj(fast_rms_norm(qc, self.qk_norm)).view(1, M, self.H, self.D)
        )
        k_seq = self._safe_unit(
            self.k_proj(fast_rms_norm(kc, self.qk_norm)).view(1, M, self.H, self.n_h, self.D)
        )
        v_seq = self.v_proj(x).to(acc_dt).view(1, M, self.H, self.n_h, self.D)
        a_seq = torch.sigmoid(self.alpha_up(F.silu(self.alpha_down(x)))).to(acc_dt).view(
            1, M, self.H, self.D
        )
        b_seq = (2.0 * torch.sigmoid(self.beta_proj(x))).to(acc_dt).view(1, M, self.H, self.n_h)
        g_out = torch.sigmoid(self.g_up(F.silu(self.g_down(x)))).to(dt)

        q_m = q_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D).contiguous()
        k_m = k_seq.permute(1, 0, 2, 3, 4).reshape(M, BH, self.n_h, self.D).contiguous()
        v_m = v_seq.permute(1, 0, 2, 3, 4).reshape(M, BH, self.n_h, self.D).contiguous()
        b_m = b_seq.permute(1, 0, 2, 3).reshape(M, BH, self.n_h).contiguous()
        a_m = a_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D).contiguous()

        use_triton_pf = (
            self.use_fast_kernels
            and x.is_cuda
            and acc_dt == torch.float32
            and is_dp_triton_available(x.device, self.D, self.n_h)
        )
        use_cpu_pf = (
            self.use_fast_kernels
            and (not x.is_cuda)
            and acc_dt == torch.float32
            and self.D <= 64
            and is_fast_cpu_ops_available()
        )
        s_hist_out: torch.Tensor | None = None
        with torch.amp.autocast(x.device.type, enabled=False):
            if use_triton_pf:
                out_m, u_m, s_hist_m = dp_prefill_scan_triton(
                    state.S_mat, q_m, k_m, v_m, b_m, a_m, need_s_hist=need_s_hist
                )
            elif use_cpu_pf:
                out_m, u_m, s_hist_m = dp_prefill_scan_cpu(
                    state.S_mat, q_m, k_m, v_m, b_m, a_m, need_s_hist=need_s_hist
                )
            else:
                S_cur = state.S_mat
                out_m = torch.empty(M, BH, self.D, device=x.device, dtype=acc_dt)
                u_m = torch.empty(M, BH, device=x.device, dtype=acc_dt)
                s_hist_m = (
                    torch.empty(M, BH, self.D, self.D, device=x.device, dtype=acc_dt)
                    if need_s_hist
                    else None
                )
                Bc = self.block_size
                for s in range(0, M, Bc):
                    e = min(M, s + Bc)
                    if need_s_hist and s_hist_m is not None:
                        o_b, u_b, h_b, S_cur = _dp_block_scan_with_hist_jit(
                            S_cur, q_m[s:e], k_m[s:e], v_m[s:e], b_m[s:e], a_m[s:e]
                        )
                        s_hist_m[s:e].copy_(h_b)
                    else:
                        o_b, u_b, S_cur = _dp_block_scan_jit(
                            S_cur, q_m[s:e], k_m[s:e], v_m[s:e], b_m[s:e], a_m[s:e]
                        )
                    out_m[s:e].copy_(o_b)
                    u_m[s:e].copy_(u_b)
                state.S_mat.copy_(S_cur)
            if s_hist_m is not None:
                s_hist_out = (
                    s_hist_m.view(M, 1, self.H, self.D, self.D).permute(1, 0, 2, 3, 4).contiguous()
                )

        u_surp = u_m.view(M, 1, self.H).permute(1, 0, 2)
        self.last_query_surprise = u_surp
        self.last_write_surprise = u_surp

        read_seq = (
            out_m.view(M, 1, self.H, self.D).permute(1, 0, 2, 3).reshape(1, M, self.total_dim)
        )
        normed_read = fast_rms_norm(read_seq.to(dt), self.out_norm) * g_out
        return self.out_proj(normed_read), s_hist_out
