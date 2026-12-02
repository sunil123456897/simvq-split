"""
Calcite v5 Unified Householder-Woodbury Orthogonal-Associative Memory (`calcite_v5/unified_memory.py`).

Iteration-2 clean unified primitive (`Via Negativa` winner from Stage 1):
- Chunk resolution `C = 1`.
- Causal mean-centered 4-tap depthwise Q/K convolutions -> signed spherical Q/K keys.
- Residual-coupled contractive DeltaNet-2 transition with extended Householder reflection
  spectrum `b_t in (0, 2)` and quadratic novelty-gated Joseph-form SPD precision matrix `P_t`,
  providing bounded Kalman preconditioning (`0.5*k + 0.5*k_rls`), live STE write-key grad,
  and analytical surprise `u_t = lambda * q_t^T P_t q_t`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm import V5RMSNorm
from .uhw_triton import is_uhw_triton_available, uhw_matrix_scan_triton, uhw_p_dual_triton


@dataclass
class UHWStreamState:
    M_mat: torch.Tensor          # (B*H, D, D) fp32
    P_mat: torch.Tensor          # (B*H, D, D) fp32
    ring_z: torch.Tensor         # (B, 3, d_model) dtype
    running_z_sum: torch.Tensor  # (B, d_model) fp32
    z_ptr: int = 0
    step_count: int = 0

    def memory_bytes(self) -> int:
        b = max(1, int(self.ring_z.size(0)))
        total = 0
        for t in (self.M_mat, self.P_mat, self.ring_z, self.running_z_sum):
            total += int(t.numel() * t.element_size())
        return total // b


@torch.jit.script
def _uhw_p_and_dual_nograd_jit(
    q_m: torch.Tensor,   # (M, BH, D, 1) fp32
    k_m: torch.Tensor,   # (M, BH, D, 1) fp32
    w_m: torch.Tensor,   # (M, BH, D, 1) fp32
    a_m: torch.Tensor,   # (M, BH, 1, D) fp32
    inv_lam: float,
    use_kalman: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Strictly stop-gradient Joseph-form SPD precision scan `P_t`.
    Returns `(u_q, u_k, k_dual)` with shapes `(M, BH)`, `(M, BH)`, `(M, BH, D, 1)`.
    """
    M_len, BH, D, _ = q_m.shape
    lam_reg = 1.0 / inv_lam
    eye_D = torch.eye(D, device=k_m.device, dtype=torch.float32).unsqueeze(0).expand(BH, D, D)
    P0 = eye_D * inv_lam
    P = P0.clone()

    u_q = torch.empty(M_len, BH, device=k_m.device, dtype=torch.float32)
    u_k = torch.empty(M_len, BH, device=k_m.device, dtype=torch.float32)
    k_dual = torch.empty(M_len, BH, D, 1, device=k_m.device, dtype=torch.float32)

    q_u = q_m.unbind(0)
    k_u = k_m.unbind(0)
    w_u = w_m.unbind(0)
    a_u = a_m.unbind(0)

    for m in range(M_len):
        qm = q_u[m]
        km = k_u[m]
        pq = torch.bmm(P, qm)
        u_q[m] = (lam_reg * (qm * pq).sum(dim=1).squeeze(-1)).clamp(0.0, 1.5)

        pk_w = torch.bmm(P, km)
        quad_w = (km * pk_w).sum(dim=1, keepdim=True)
        u_k[m] = (lam_reg * quad_w.squeeze(-1).squeeze(-1)).clamp(0.0, 1.5)

        if use_kalman:
            norm_pk = torch.sqrt(pk_w.pow(2).sum(dim=1, keepdim=True) + 1e-8)
            denom_w = torch.maximum(quad_w, 0.65 * norm_pk) + 1e-5
            k_rls = pk_w / denom_w
            k_dual[m] = 0.5 * km + 0.5 * k_rls
        else:
            k_dual[m] = km

        w_bar = w_u[m].mean(dim=1, keepdim=True)  # (BH, 1, 1)
        s_g = torch.sigmoid(14.0 * (w_bar - 0.35))
        nu = 0.90 * s_g * s_g

        quad = quad_w.clamp(min=1e-5)
        s_den = 1.0 + nu * quad
        g_vec = (nu / s_den) * pk_w
        r_vec = (torch.sqrt(nu.clamp(min=0.0)) / s_den) * pk_w
        A = eye_D - torch.bmm(g_vec, km.transpose(1, 2))
        P_mid = torch.bmm(torch.bmm(A, P), A.transpose(1, 2)) + torch.bmm(
            r_vec, r_vec.transpose(1, 2)
        )

        a_bar = a_u[m].mean(dim=-1, keepdim=True)  # (BH, 1, 1)
        rho = ((1.0 - a_bar) * 0.05).clamp(0.0, 0.02)
        P = (1.0 - rho) * P_mid + rho * P0
        P = 0.5 * (P + P.transpose(1, 2))

    return u_q, u_k, k_dual


@torch.jit.script
def _uhw_p_and_dual_with_final_P_nograd_jit(
    q_m: torch.Tensor,   # (M, BH, D, 1) fp32
    k_m: torch.Tensor,   # (M, BH, D, 1) fp32
    w_m: torch.Tensor,   # (M, BH, D, 1) fp32
    a_m: torch.Tensor,   # (M, BH, 1, D) fp32
    inv_lam: float,
    use_kalman: bool,
    P0_in: torch.Tensor, # (BH, D, D) fp32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stop-gradient Joseph-form SPD precision scan returning `(u_q, u_k, k_dual, P_end)`."""
    M_len, BH, D, _ = q_m.shape
    lam_reg = 1.0 / inv_lam
    eye_D = torch.eye(D, device=k_m.device, dtype=torch.float32).unsqueeze(0).expand(BH, D, D)
    P0 = eye_D * inv_lam
    P = P0_in.clone()

    u_q = torch.empty(M_len, BH, device=k_m.device, dtype=torch.float32)
    u_k = torch.empty(M_len, BH, device=k_m.device, dtype=torch.float32)
    k_dual = torch.empty(M_len, BH, D, 1, device=k_m.device, dtype=torch.float32)

    q_u = q_m.unbind(0)
    k_u = k_m.unbind(0)
    w_u = w_m.unbind(0)
    a_u = a_m.unbind(0)

    for m in range(M_len):
        qm = q_u[m]
        km = k_u[m]
        pq = torch.bmm(P, qm)
        u_q[m] = (lam_reg * (qm * pq).sum(dim=1).squeeze(-1)).clamp(0.0, 1.5)

        pk_w = torch.bmm(P, km)
        quad_w = (km * pk_w).sum(dim=1, keepdim=True)
        u_k[m] = (lam_reg * quad_w.squeeze(-1).squeeze(-1)).clamp(0.0, 1.5)

        if use_kalman:
            norm_pk = torch.sqrt(pk_w.pow(2).sum(dim=1, keepdim=True) + 1e-8)
            denom_w = torch.maximum(quad_w, 0.65 * norm_pk) + 1e-5
            k_rls = pk_w / denom_w
            k_dual[m] = 0.5 * km + 0.5 * k_rls
        else:
            k_dual[m] = km

        w_bar = w_u[m].mean(dim=1, keepdim=True)
        s_g = torch.sigmoid(14.0 * (w_bar - 0.35))
        nu = 0.90 * s_g * s_g

        quad = quad_w.clamp(min=1e-5)
        s_den = 1.0 + nu * quad
        g_vec = (nu / s_den) * pk_w
        r_vec = (torch.sqrt(nu.clamp(min=0.0)) / s_den) * pk_w
        A = eye_D - torch.bmm(g_vec, km.transpose(1, 2))
        P_mid = torch.bmm(torch.bmm(A, P), A.transpose(1, 2)) + torch.bmm(
            r_vec, r_vec.transpose(1, 2)
        )

        a_bar = a_u[m].mean(dim=-1, keepdim=True)
        rho = ((1.0 - a_bar) * 0.05).clamp(0.0, 0.02)
        P = (1.0 - rho) * P_mid + rho * P0
        P = 0.5 * (P + P.transpose(1, 2))

    return u_q, u_k, k_dual, P


@torch.jit.script
def _uhw_m_block_scan_jit(
    M0: torch.Tensor,      # (BH, D, D) fp32
    q_blk: torch.Tensor,   # (L, BH, D, 1) fp32
    k_blk: torch.Tensor,   # (L, BH, D, 1) fp32
    kd_blk: torch.Tensor,  # (L, BH, D, 1) fp32
    v_blk: torch.Tensor,   # (L, BH, D, 1) fp32
    b_blk: torch.Tensor,   # (L, BH, D, 1) fp32 in (0, 2)
    w_blk: torch.Tensor,   # (L, BH, D, 1) fp32 in (0, 1)
    a_blk: torch.Tensor,   # (L, BH, 1, D) fp32 in (0, 1)
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Strictly causal bounded residual-coupled Householder-DeltaNet-2 scan inside block `L`:
      y_t = M_{t-1} q_t
      M_dec = M_{t-1} * alpha_t
      p_t = M_dec k_t
      r_t = relu(1 - b_t)
      Delta_t = w_t * (v_eff - r_t * p_t) / sqrt(1 + mean(delta^2))
      M_t = M_dec - (b_t * p_t) k_t^T + Delta_t (k_t + stop_grad(kd_t - k_t))^T
    """
    blen = q_blk.size(0)
    inv_d = 1.0 / float(q_blk.size(2))
    M_mat = M0
    q_u = q_blk.unbind(0)
    k_u = k_blk.unbind(0)
    kd_u = kd_blk.unbind(0)
    v_u = v_blk.unbind(0)
    b_u = b_blk.unbind(0)
    w_u = w_blk.unbind(0)
    a_u = a_blk.unbind(0)
    outs: list[torch.Tensor] = []

    for m in range(blen):
        outs.append(torch.bmm(M_mat, q_u[m]).squeeze(-1))  # (BH, D)
        kt = k_u[m]
        kdt = kd_u[m]
        vt = v_u[m]
        bm = b_u[m]
        wm = w_u[m]
        v_eff = vt * torch.rsqrt(1.0 + vt.pow(2).sum(dim=1, keepdim=True) * inv_d)
        M_dec = M_mat * a_u[m]
        pred = torch.bmm(M_dec, kt)
        r_keep = torch.relu(1.0 - bm)
        delta = wm * (v_eff - r_keep * pred)
        delta_eff = delta * torch.rsqrt(1.0 + delta.pow(2).sum(dim=1, keepdim=True) * inv_d)
        kdt_eff = kt + (kdt - kt).detach()
        M_mat = (
            M_dec
            - torch.bmm(bm * pred, kt.transpose(1, 2))
            + torch.bmm(delta_eff, kdt_eff.transpose(1, 2))
        )

    return torch.stack(outs, dim=0), M_mat


class _CheckpointedUHWMatrixScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_m: torch.Tensor,
        k_m: torch.Tensor,
        kd_m: torch.Tensor,
        v_m: torch.Tensor,
        b_m: torch.Tensor,
        w_m: torch.Tensor,
        a_m: torch.Tensor,
        Bc: int,
    ) -> torch.Tensor:
        with torch.amp.autocast(q_m.device.type, enabled=False):
            q_m = q_m.float()
            k_m = k_m.float()
            kd_m = kd_m.float()
            v_m = v_m.float()
            b_m = b_m.float()
            w_m = w_m.float()
            a_m = a_m.float()
            M_len, BH, D, _ = q_m.shape
            n_blocks = max(1, (M_len + Bc - 1) // Bc)
            M_starts = torch.empty(n_blocks, BH, D, D, device=q_m.device, dtype=torch.float32)
            M_cur = torch.zeros(BH, D, D, device=q_m.device, dtype=torch.float32)
            out_all = torch.empty(M_len, BH, D, device=q_m.device, dtype=torch.float32)
            for bi in range(n_blocks):
                s = bi * Bc
                e = min(M_len, s + Bc)
                M_starts[bi].copy_(M_cur)
                o_b, M_cur = _uhw_m_block_scan_jit(
                    M_cur, q_m[s:e], k_m[s:e], kd_m[s:e], v_m[s:e], b_m[s:e], w_m[s:e], a_m[s:e]
                )
                out_all[s:e].copy_(o_b)
        ctx.save_for_backward(q_m, k_m, kd_m, v_m, b_m, w_m, a_m, M_starts)
        ctx.Bc = Bc
        return out_all

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_m, k_m, kd_m, v_m, b_m, w_m, a_m, M_starts = ctx.saved_tensors
        Bc = ctx.Bc
        M_len, BH, D, _ = q_m.shape
        n_blocks = M_starts.size(0)

        dq = torch.zeros_like(q_m)
        dk = torch.zeros_like(k_m)
        dv = torch.zeros_like(v_m)
        db = torch.zeros_like(b_m)
        dw = torch.zeros_like(w_m)
        da = torch.zeros_like(a_m)
        g_M = torch.zeros(BH, D, D, device=q_m.device, dtype=torch.float32)

        with torch.amp.autocast(q_m.device.type, enabled=False):
            grad_out = grad_out.float()
            for bi in range(n_blocks - 1, -1, -1):
                s = bi * Bc
                e = min(M_len, s + Bc)
                M0 = M_starts[bi].detach().requires_grad_(True)
                qb = q_m[s:e].detach().requires_grad_(True)
                kb = k_m[s:e].detach().requires_grad_(True)
                kdb = kd_m[s:e].detach()
                vb = v_m[s:e].detach().requires_grad_(True)
                bb = b_m[s:e].detach().requires_grad_(True)
                wb = w_m[s:e].detach().requires_grad_(True)
                ab = a_m[s:e].detach().requires_grad_(True)
                go_b = grad_out[s:e]
                with torch.enable_grad():
                    o_b, M_end = _uhw_m_block_scan_jit(M0, qb, kb, kdb, vb, bb, wb, ab)
                    g_M, g_qb, g_kb, g_vb, g_bb, g_wb, g_ab = torch.autograd.grad(
                        (o_b, M_end), (M0, qb, kb, vb, bb, wb, ab), (go_b, g_M)
                    )
                dq[s:e].copy_(g_qb)
                dk[s:e].copy_(g_kb)
                dv[s:e].copy_(g_vb)
                db[s:e].copy_(g_bb)
                dw[s:e].copy_(g_wb)
                da[s:e].copy_(g_ab)

        return dq, dk, None, dv, db, dw, da, None


class UnifiedHouseholderWoodburyLayer(nn.Module):
    """Unified orthogonal-associative chunk memory (`b in (0, 2)`, Kalman SPD `P_t`, signed conv Q/K)."""

    def __init__(
        self,
        d_model: int,
        mem_heads: int = 5,
        mem_dim: int = 32,
        ridge_lambda: float = 0.04,
        timescale_mode: str = "multiband",
        use_kalman_precond: bool = True,
        block_size: int = 16,
        use_fast_kernels: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.H = int(max(2, mem_heads))
        self.H_epi = max(1, self.H - 1)
        self.H_prose = self.H - self.H_epi
        self.D = int(mem_dim)
        self.total_dim = self.H * self.D
        self.inv_lam = 1.0 / float(ridge_lambda)
        self.timescale_mode = str(timescale_mode)
        self.use_kalman_precond = bool(use_kalman_precond)
        self.block_size = int(max(8, block_size))
        self.use_fast_kernels = bool(use_fast_kernels)

        self.lex_logit = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
        self.lex_norm = V5RMSNorm(self.d_model)

        self.conv_q = nn.Conv1d(self.d_model, self.d_model, kernel_size=4, groups=self.d_model, bias=True)
        self.conv_k = nn.Conv1d(self.d_model, self.d_model, kernel_size=4, groups=self.d_model, bias=True)
        with torch.no_grad():
            self.conv_q.weight.zero_()
            self.conv_q.weight[:, :, 3].fill_(1.0)
            self.conv_q.bias.zero_()
            self.conv_k.weight.zero_()
            self.conv_k.weight[:, :, 3].fill_(1.0)
            self.conv_k.bias.zero_()

        self.qk_norm = V5RMSNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.total_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.total_dim, bias=False)
        with torch.no_grad():
            self.k_proj.weight.copy_(self.q_proj.weight)

        self.v_proj = nn.Linear(self.d_model, self.total_dim, bias=False)
        self.alpha_proj = nn.Linear(self.d_model, self.total_dim, bias=True)
        self.erase_proj = nn.Linear(self.d_model, self.total_dim, bias=True)
        self.write_proj = nn.Linear(self.d_model, self.total_dim, bias=True)

        if self.timescale_mode == "fast_mid":
            a_init = torch.linspace(1.5, 6.5, steps=self.H)
        elif self.timescale_mode == "mid_slow":
            a_init = torch.linspace(2.5, 8.0, steps=self.H)
        else:
            a_init = torch.linspace(2.0, 7.5, steps=self.H)

        with torch.no_grad():
            self.alpha_proj.bias.copy_(
                a_init.unsqueeze(-1).expand(self.H, self.D).reshape(self.total_dim)
            )
            self.erase_proj.bias.fill_(-0.35)
            self.write_proj.bias.fill_(-0.20)

        self.conf_thresh = nn.Parameter(torch.full((self.H_epi,), 0.50, dtype=torch.float32))
        self.conf_slope = nn.Parameter(torch.full((self.H_epi,), 10.0, dtype=torch.float32))
        self.uncert_scale = nn.Parameter(torch.full((3 * self.H,), 0.25, dtype=torch.float32))

        self.out_norm = V5RMSNorm(self.total_dim)
        self.out_proj = nn.Linear(self.total_dim + 3 * self.H, self.d_model, bias=False)
        with torch.no_grad():
            self.out_proj.weight.mul_(0.70)

        self.last_query_surprise: torch.Tensor | None = None
        self.last_write_surprise: torch.Tensor | None = None
        self._last_b_mean_t: torch.Tensor | None = None
        self._last_b_gt1_frac_t: torch.Tensor | None = None
        self._last_u_q_mean_t: torch.Tensor | None = None

    @staticmethod
    def _safe_unit(v: torch.Tensor) -> torch.Tensor:
        vf = v.float()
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

    def compute_state_bytes(self) -> int:
        mat_b = self.H * 2 * self.D * self.D * 4
        ring_b = 3 * self.d_model * 2 + self.d_model * 4
        return int(mat_b + ring_b)

    def forward(
        self, x: torch.Tensor, h_lex: torch.Tensor | None = None
    ) -> torch.Tensor:
        B, M, _ = x.shape
        dt = x.dtype
        BH = B * self.H

        x_u = self._safe_unit(x)
        if h_lex is not None:
            w_lex = torch.sigmoid(self.lex_logit.float())
            z_u = self._safe_unit(w_lex * self._safe_unit(self.lex_norm(h_lex)) + (1.0 - w_lex) * x_u)
        else:
            z_u = x_u

        steps = torch.arange(1, M + 1, device=x.device, dtype=torch.float32).view(1, M, 1)
        zc = (z_u - torch.cumsum(z_u, dim=1) / (steps + 2.0)).to(dt)

        qc = self._dw_conv4_batch(zc, self.conv_q)
        kc = self._dw_conv4_batch(zc, self.conv_k)
        q_seq = self._safe_unit(self.q_proj(self.qk_norm(qc)).view(B, M, self.H, self.D))
        k_seq = self._safe_unit(self.k_proj(self.qk_norm(kc)).view(B, M, self.H, self.D))

        v_seq = self.v_proj(x).float().view(B, M, self.H, self.D)
        a_seq = torch.sigmoid(self.alpha_proj(x)).float().view(B, M, self.H, self.D)
        b_seq = (2.0 * torch.sigmoid(self.erase_proj(x))).float().view(B, M, self.H, self.D)
        w_seq = torch.sigmoid(self.write_proj(x)).float().view(B, M, self.H, self.D)

        q_m = q_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D, 1).contiguous()
        k_m = k_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D, 1).contiguous()
        v_m = v_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D, 1).contiguous()
        b_m = b_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D, 1).contiguous()
        w_m = w_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D, 1).contiguous()
        a_m = a_seq.permute(1, 0, 2, 3).reshape(M, BH, 1, self.D).contiguous()

        with torch.amp.autocast(x.device.type, enabled=False):
            if self.use_fast_kernels and x.is_cuda and is_uhw_triton_available(x.device, self.D):
                with torch.no_grad():
                    u_q_m, u_k_m, kd_m = uhw_p_dual_triton(
                        q_m.detach(),
                        k_m.detach(),
                        w_m.detach(),
                        a_m.detach(),
                        self.inv_lam,
                        self.use_kalman_precond,
                    )
                out_m = uhw_matrix_scan_triton(
                    q_m, k_m, kd_m.contiguous(), v_m, b_m, w_m, a_m, Bc=16
                )
            else:
                with torch.no_grad():
                    u_q_m, u_k_m, kd_m = _uhw_p_and_dual_nograd_jit(
                        q_m.detach(),
                        k_m.detach(),
                        w_m.detach(),
                        a_m.detach(),
                        self.inv_lam,
                        self.use_kalman_precond,
                    )
                out_m = _CheckpointedUHWMatrixScanFn.apply(
                    q_m, k_m, kd_m.contiguous(), v_m, b_m, w_m, a_m, self.block_size
                )

        u_q = u_q_m.view(M, B, self.H).permute(1, 0, 2)  # (B, M, H)
        u_k = u_k_m.view(M, B, self.H).permute(1, 0, 2)
        self.last_query_surprise = u_q
        self.last_write_surprise = u_k
        with torch.no_grad():
            b_det = b_seq.detach()
            self._last_b_mean_t = b_det.mean()
            self._last_b_gt1_frac_t = (b_det > 1.0).float().mean()
            self._last_u_q_mean_t = u_q.mean()

        read_seq = out_m.view(M, B, self.H, self.D).permute(1, 0, 2, 3).reshape(B, M, self.total_dim)
        u_q_epi = u_q[:, :, : self.H_epi]
        c_epi = 0.25 + 0.75 * torch.sigmoid(
            self.conf_slope.float().view(1, 1, self.H_epi)
            * (self.conf_thresh.float().view(1, 1, self.H_epi) - u_q_epi)
        )
        if self.H_prose > 0:
            prose_ones = torch.ones((B, M, self.H_prose), device=x.device, dtype=torch.float32)
            all_gates = torch.cat((c_epi, prose_ones), dim=-1).unsqueeze(-1).to(dt)
        else:
            all_gates = c_epi.unsqueeze(-1).to(dt)

        normed_read = (
            self.out_norm(read_seq.to(dt)).view(B, M, self.H, self.D) * all_gates
        ).reshape(B, M, self.total_dim)

        u_feats = (
            torch.cat(
                (
                    u_q - 0.5,
                    torch.tanh(5.0 * (u_q - 0.5)),
                    F.relu(u_q - 0.45),
                ),
                dim=-1,
            )
            * self.uncert_scale.float().view(1, 1, 3 * self.H)
        ).to(dt)
        return self.out_proj(torch.cat((normed_read, u_feats), dim=-1))

    # ------------------------------------------------------------------
    # Strict O(1) Streaming API
    # ------------------------------------------------------------------

    def init_stream_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> UHWStreamState:
        BH = batch_size * self.H
        P0 = (
            torch.eye(self.D, device=device, dtype=torch.float32)
            .unsqueeze(0)
            .repeat(BH, 1, 1)
            * self.inv_lam
        )
        return UHWStreamState(
            M_mat=torch.zeros(BH, self.D, self.D, device=device, dtype=torch.float32),
            P_mat=P0,
            ring_z=torch.zeros(batch_size, 3, self.d_model, device=device, dtype=dtype),
            running_z_sum=torch.zeros(batch_size, self.d_model, device=device, dtype=torch.float32),
            z_ptr=0,
            step_count=0,
        )

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        h_lex_t: torch.Tensor | None,
        state: UHWStreamState,
    ) -> torch.Tensor:
        """Executes ONE chunk step `(B, d_model)` matching batch `forward` to `< 1e-5`."""
        B = x_t.size(0)
        dt = x_t.dtype
        BH = B * self.H
        lam_reg = 1.0 / self.inv_lam

        x_u_t = self._safe_unit(x_t)
        if h_lex_t is not None:
            w_lex = torch.sigmoid(self.lex_logit.float())
            z_u_t = self._safe_unit(w_lex * self._safe_unit(self.lex_norm(h_lex_t)) + (1.0 - w_lex) * x_u_t)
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

        qt = self._safe_unit(self.q_proj(self.qk_norm(qc_t)).view(B, self.H, self.D)).reshape(BH, self.D, 1)
        kt = self._safe_unit(self.k_proj(self.qk_norm(kc_t)).view(B, self.H, self.D)).reshape(BH, self.D, 1)

        vt = self.v_proj(x_t).float().reshape(BH, self.D, 1)
        at = torch.sigmoid(self.alpha_proj(x_t)).float().reshape(BH, 1, self.D)
        bt = (2.0 * torch.sigmoid(self.erase_proj(x_t))).float().reshape(BH, self.D, 1)
        wt = torch.sigmoid(self.write_proj(x_t)).float().reshape(BH, self.D, 1)

        with torch.amp.autocast(x_t.device.type, enabled=False):
            eye_D = torch.eye(self.D, device=x_t.device, dtype=torch.float32).unsqueeze(0).expand(BH, self.D, self.D)
            P0 = eye_D * self.inv_lam

            # Strictly causal read BEFORE updating M_mat / P_mat
            read_t = torch.bmm(state.M_mat, qt).squeeze(-1).reshape(B, self.total_dim)
            pq = torch.bmm(state.P_mat, qt)
            u_q_t = (lam_reg * (qt * pq).sum(dim=1).squeeze(-1)).clamp(0.0, 1.5).reshape(B, self.H)

            pk_w = torch.bmm(state.P_mat, kt)
            quad_w = (kt * pk_w).sum(dim=1, keepdim=True)
            u_k_t = (lam_reg * quad_w.squeeze(-1).squeeze(-1)).clamp(0.0, 1.5).reshape(B, self.H)
            self.last_query_surprise = u_q_t.unsqueeze(1)
            self.last_write_surprise = u_k_t.unsqueeze(1)

            if self.use_kalman_precond:
                norm_pk = torch.sqrt(pk_w.pow(2).sum(dim=1, keepdim=True) + 1e-8)
                k_rls = pk_w / (torch.maximum(quad_w, 0.65 * norm_pk) + 1e-5)
                kdt = 0.5 * kt + 0.5 * k_rls
            else:
                kdt = kt

            inv_d = 1.0 / float(self.D)
            v_eff = vt * torch.rsqrt(1.0 + vt.pow(2).sum(dim=1, keepdim=True) * inv_d)
            M_dec = state.M_mat * at
            pred = torch.bmm(M_dec, kt)
            r_keep = F.relu(1.0 - bt)
            delta = wt * (v_eff - r_keep * pred)
            delta_eff = delta * torch.rsqrt(1.0 + delta.pow(2).sum(dim=1, keepdim=True) * inv_d)
            state.M_mat.copy_(
                M_dec
                - torch.bmm(bt * pred, kt.transpose(1, 2))
                + torch.bmm(delta_eff, kdt.transpose(1, 2))
            )

            w_bar = wt.mean(dim=1, keepdim=True)
            s_g = torch.sigmoid(14.0 * (w_bar - 0.35))
            nu = 0.90 * s_g * s_g
            quad = quad_w.clamp(min=1e-5)
            s_den = 1.0 + nu * quad
            g_vec = (nu / s_den) * pk_w
            r_vec = (torch.sqrt(nu.clamp(min=0.0)) / s_den) * pk_w
            A = eye_D - torch.bmm(g_vec, kt.transpose(1, 2))
            P_mid = torch.bmm(torch.bmm(A, state.P_mat), A.transpose(1, 2)) + torch.bmm(
                r_vec, r_vec.transpose(1, 2)
            )
            a_bar = at.mean(dim=-1, keepdim=True)
            rho = ((1.0 - a_bar) * 0.05).clamp(0.0, 0.02)
            P_new = (1.0 - rho) * P_mid + rho * P0
            state.P_mat.copy_(0.5 * (P_new + P_new.transpose(1, 2)))

        u_q_epi = u_q_t[:, : self.H_epi]
        c_epi = 0.25 + 0.75 * torch.sigmoid(
            self.conf_slope.float().view(1, self.H_epi)
            * (self.conf_thresh.float().view(1, self.H_epi) - u_q_epi)
        )
        if self.H_prose > 0:
            prose_ones = torch.ones((B, self.H_prose), device=x_t.device, dtype=torch.float32)
            all_gates = torch.cat((c_epi, prose_ones), dim=-1).unsqueeze(-1).to(dt)
        else:
            all_gates = c_epi.unsqueeze(-1).to(dt)

        normed_read = (
            self.out_norm(read_t.to(dt)).view(B, self.H, self.D) * all_gates
        ).reshape(B, self.total_dim)
        u_feats = (
            torch.cat(
                (
                    u_q_t - 0.5,
                    torch.tanh(5.0 * (u_q_t - 0.5)),
                    F.relu(u_q_t - 0.45),
                ),
                dim=-1,
            )
            * self.uncert_scale.float().view(1, 3 * self.H)
        ).to(dt)
        return self.out_proj(torch.cat((normed_read, u_feats), dim=-1))

    @torch.no_grad()
    def prefill_with_state(
        self,
        x: torch.Tensor,
        h_lex: torch.Tensor | None,
        state: UHWStreamState,
    ) -> torch.Tensor:
        """Vectorized causal prefill populating `UHWStreamState` matching step-by-step `step()`."""
        B, M, _ = x.shape
        if B != 1:
            raise ValueError(f"prefill_with_state requires B == 1, got B={B}")
        dt = x.dtype
        BH = self.H

        x_u = self._safe_unit(x)
        if h_lex is not None:
            w_lex = torch.sigmoid(self.lex_logit.float())
            z_u = self._safe_unit(w_lex * self._safe_unit(self.lex_norm(h_lex)) + (1.0 - w_lex) * x_u)
        else:
            z_u = x_u

        steps = torch.arange(
            state.step_count + 1, state.step_count + M + 1, device=x.device, dtype=torch.float32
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
        q_seq = self._safe_unit(self.q_proj(self.qk_norm(qc)).view(1, M, self.H, self.D))
        k_seq = self._safe_unit(self.k_proj(self.qk_norm(kc)).view(1, M, self.H, self.D))

        v_seq = self.v_proj(x).float().view(1, M, self.H, self.D)
        a_seq = torch.sigmoid(self.alpha_proj(x)).float().view(1, M, self.H, self.D)
        b_seq = (2.0 * torch.sigmoid(self.erase_proj(x))).float().view(1, M, self.H, self.D)
        w_seq = torch.sigmoid(self.write_proj(x)).float().view(1, M, self.H, self.D)

        q_m = q_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D, 1).contiguous()
        k_m = k_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D, 1).contiguous()
        v_m = v_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D, 1).contiguous()
        b_m = b_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D, 1).contiguous()
        w_m = w_seq.permute(1, 0, 2, 3).reshape(M, BH, self.D, 1).contiguous()
        a_m = a_seq.permute(1, 0, 2, 3).reshape(M, BH, 1, self.D).contiguous()

        with torch.amp.autocast(x.device.type, enabled=False):
            u_q_m, u_k_m, kd_m, P_end = _uhw_p_and_dual_with_final_P_nograd_jit(
                q_m, k_m, w_m, a_m, self.inv_lam, self.use_kalman_precond, state.P_mat
            )
            M_cur = state.M_mat
            out_m = torch.empty(M, BH, self.D, device=x.device, dtype=torch.float32)
            Bc = self.block_size
            for s in range(0, M, Bc):
                e = min(M, s + Bc)
                o_b, M_cur = _uhw_m_block_scan_jit(
                    M_cur, q_m[s:e], k_m[s:e], kd_m[s:e], v_m[s:e], b_m[s:e], w_m[s:e], a_m[s:e]
                )
                out_m[s:e].copy_(o_b)
            state.M_mat.copy_(M_cur)
            state.P_mat.copy_(P_end)

        u_q = u_q_m.view(M, 1, self.H).permute(1, 0, 2)
        u_k = u_k_m.view(M, 1, self.H).permute(1, 0, 2)
        self.last_query_surprise = u_q
        self.last_write_surprise = u_k

        read_seq = out_m.view(M, 1, self.H, self.D).permute(1, 0, 2, 3).reshape(1, M, self.total_dim)
        u_q_epi = u_q[:, :, : self.H_epi]
        c_epi = 0.25 + 0.75 * torch.sigmoid(
            self.conf_slope.float().view(1, 1, self.H_epi)
            * (self.conf_thresh.float().view(1, 1, self.H_epi) - u_q_epi)
        )
        if self.H_prose > 0:
            prose_ones = torch.ones((1, M, self.H_prose), device=x.device, dtype=torch.float32)
            all_gates = torch.cat((c_epi, prose_ones), dim=-1).unsqueeze(-1).to(dt)
        else:
            all_gates = c_epi.unsqueeze(-1).to(dt)

        normed_read = (
            self.out_norm(read_seq.to(dt)).view(1, M, self.H, self.D) * all_gates
        ).reshape(1, M, self.total_dim)
        u_feats = (
            torch.cat(
                (
                    u_q - 0.5,
                    torch.tanh(5.0 * (u_q - 0.5)),
                    F.relu(u_q - 0.45),
                ),
                dim=-1,
            )
            * self.uncert_scale.float().view(1, 1, 3 * self.H)
        ).to(dt)
        return self.out_proj(torch.cat((normed_read, u_feats), dim=-1))
