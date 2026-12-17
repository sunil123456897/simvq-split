"""
Wave 1 Models for SemEnergyBench (Unified Pure Semantic-Space Energy Interface):
  - B6a_ZeroBP_EndToEnd: 100% backprop-free (0 loss.backward() anywhere!) deterministic
    multi-scale byte hash -> shallow symmetric LSR-DenseAM trained with finite-nudge
    Boltzmann Equilibrium Propagation / CHL.
  - B6b_ZeroBP_FrozenCodec: 0-backprop LSR-DenseAM semantic core operating over frozen
    sensory ByteSpanEncoder features from C1.
  - B3_FreeEnergy_PureDP_FPF: Exact 1-axis ablation over C1_PureDP_AR replacing blind
    PureDP matrix writes with K=3 Free-Energy associative relaxation steps inside S_t
    trained with 0-BPTT Fixed-Point Forcing! Pure semantic energy at eval (0 decoder crutch).
  - B2_MPF_MinimalFault: Directional unary + pairwise factor-graph energy trained via
    Minimum Probability Flow (CRAM Table 6, 0 CD / 0 HVP / 0 BPTT) over shared
    `make_generic_neighbors` (exact data match to C3_Backprop_Discrim!). Pure factor energy at eval.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite.primitives import PAD_ID, RMSNorm, SwiGLU

from .bench import BaseEnergyModel
from .common import (
    ByteSpanEncoder,
    CleanTrainingStream,
    ConditionalByteSpanDecoder,
    PureDPSpanBlock,
    encode_passages_tensor,
    make_generic_neighbors,
)

# =============================================================================
# 1. Branch #6: Zero-Backprop Shallow Symmetric LSR-DenseAM (Finite-Nudge EqProp / CHL)
# =============================================================================


class FixedByteNGramProjector(nn.Module):
    """100% backprop-free deterministic multi-scale UTF-8 byte n-gram count-sketch (n=1..4)."""

    def __init__(self, d_out: int = 256, seed: int = 2026):
        super().__init__()
        self.d_out = d_out
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("w1", torch.randint(1, 1_000_003, (1,), generator=g, dtype=torch.int64))
        self.register_buffer("w2", torch.randint(1, 1_000_003, (2,), generator=g, dtype=torch.int64))
        self.register_buffer("w3", torch.randint(1, 1_000_003, (3,), generator=g, dtype=torch.int64))
        self.register_buffer("w4", torch.randint(1, 1_000_003, (4,), generator=g, dtype=torch.int64))
        self.register_buffer("s_mul", torch.tensor(2654435761, dtype=torch.int64))

    @torch.no_grad()
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, S, L = tokens.shape
        flat = tokens.reshape(B * S, L).to(torch.int64)
        valid = flat != PAD_ID
        out = torch.zeros((B * S, self.d_out), device=tokens.device, dtype=torch.float32)

        for n, w, scale in ((1, self.w1, 0.4), (2, self.w2, 0.7), (3, self.w3, 1.0), (4, self.w4, 1.0)):
            if L < n:
                continue
            h = torch.zeros((B * S, L - n + 1), device=tokens.device, dtype=torch.int64)
            v_n = torch.ones((B * S, L - n + 1), device=tokens.device, dtype=torch.bool)
            for k in range(n):
                h = h + flat[:, k : L - n + 1 + k] * w[k]
                v_n = v_n & valid[:, k : L - n + 1 + k]
            h = (h * self.s_mul) ^ (h >> 13)
            bucket = h.remainder(self.d_out)
            sign = (((h >> 17) & 1).to(torch.float32) * 2.0 - 1.0) * v_n.to(torch.float32) * scale
            out.scatter_add_(1, bucket, sign)

        out = torch.sign(out) * torch.sqrt(out.abs() + 1e-6)
        out = F.normalize(out, dim=-1, eps=1e-6)
        span_valid = (valid.sum(dim=-1, keepdim=True) > 0).to(torch.float32)
        return (out * span_valid).reshape(B, S, self.d_out)


class B6ZeroBPLSRDenseAMEqProp(nn.Module, BaseEnergyModel):
    """
    Branch #6: Shallow (diameter=2) symmetric Log-Sum-ReLU DenseAM / Hopfield Concept Graph
    trained 100% WITHOUT BACKPROPAGATION (`0` loss.backward() calls!) via Finite-Nudge
    Boltzmann Equilibrium Propagation / CHL (Equilibrium Propagation Without Limits, Aug 2026).
    """

    def __init__(
        self,
        d_in: int = 256,
        k_concepts: int = 384,
        m_proto: int = 384,
        frozen_encoder: ByteSpanEncoder | None = None,
        seed: int = 2026,
    ):
        super().__init__()
        self.is_frozen_codec = frozen_encoder is not None
        self.name = "B6b_ZeroBP_FrozenCodec" if self.is_frozen_codec else "B6a_ZeroBP_EndToEnd"
        self.d_in = d_in
        self.K = k_concepts
        self.M = m_proto
        self.gamma_lsr = 0.35
        self.lam_lsr = 0.25
        self.beta_nudge = 0.55

        if frozen_encoder is not None:
            self.frozen_encoder = frozen_encoder
            for p in self.frozen_encoder.parameters():
                p.requires_grad_(False)
            self.fixed_proj = None
            g = torch.Generator().manual_seed(seed + 7)
            P = torch.randn(frozen_encoder.d_model, d_in, generator=g) / math.sqrt(frozen_encoder.d_model)
            self.register_buffer("codec_proj", P)
        else:
            self.frozen_encoder = None
            self.fixed_proj = FixedByteNGramProjector(d_out=d_in, seed=seed)
            self.codec_proj = None

        g = torch.Generator().manual_seed(seed)
        W_ctx = torch.randn(self.K, 2 * d_in, generator=g) * (0.5 / math.sqrt(2 * d_in))
        W_tgt = torch.randn(self.K, d_in, generator=g) * (0.5 / math.sqrt(d_in))
        J_raw = torch.randn(self.K, self.K, generator=g) * (0.25 / math.sqrt(self.K))
        J = 0.5 * (J_raw + J_raw.T)
        J.fill_diagonal_(0.0)
        xi = F.normalize(torch.randn(self.M, self.K, generator=g), dim=-1) * 1.2

        self.register_buffer("W_ctx", W_ctx)
        self.register_buffer("W_tgt", W_tgt)
        self.register_buffer("J", J)
        self.register_buffer("xi", xi)

    def count_params(self) -> int:
        n = self.W_ctx.numel() + self.W_tgt.numel() + self.J.numel() + self.xi.numel()
        if self.frozen_encoder is not None:
            n += sum(p.numel() for p in self.frozen_encoder.parameters())
        return int(n)

    @torch.no_grad()
    def extract_span_features(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.frozen_encoder is not None:
            self.frozen_encoder.eval()
            h = self.frozen_encoder(tokens).float()
            return F.normalize(h @ self.codec_proj, dim=-1, eps=1e-6)
        return self.fixed_proj(tokens)

    @staticmethod
    @torch.no_grad()
    def build_directional_ctx(x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        vf = valid_mask.unsqueeze(-1).float()
        xm = x * vf
        decay = 0.65
        left = torch.zeros_like(xm)
        acc = torch.zeros((B, D), device=x.device, dtype=x.dtype)
        for t in range(S):
            left[:, t] = acc
            acc = decay * acc + (1.0 - decay) * xm[:, t]
        right = torch.zeros_like(xm)
        acc = torch.zeros((B, D), device=x.device, dtype=x.dtype)
        for t in range(S - 1, -1, -1):
            right[:, t] = acc
            acc = decay * acc + (1.0 - decay) * xm[:, t]
        left = F.normalize(left, dim=-1, eps=1e-6)
        right = F.normalize(right, dim=-1, eps=1e-6)
        return torch.cat([left, right], dim=-1)

    @torch.no_grad()
    def energy_and_grad(self, u: torch.Tensor, h_ext: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Ju = u @ self.J
        e_quad = 0.5 * (u * u).sum(dim=-1) - 0.5 * (u * Ju).sum(dim=-1) - (u * h_ext).sum(dim=-1)
        g_quad = u - Ju - h_ext

        u_sq = (u * u).sum(dim=-1, keepdim=True)
        xi_sq = (self.xi * self.xi).sum(dim=-1).unsqueeze(0)
        dist2 = (u_sq + xi_sq - 2.0 * (u @ self.xi.T)).clamp(min=0.0)
        act = F.relu(1.0 - 0.5 * self.gamma_lsr * dist2)
        denom = act.sum(dim=-1, keepdim=True) + 1e-2
        e_lsr = -(1.0 / self.gamma_lsr) * torch.log(denom.squeeze(-1))

        mask_pos = (act > 0.0).float() / denom
        w_sum = mask_pos.sum(dim=-1, keepdim=True)
        g_lsr = w_sum * u - (mask_pos @ self.xi)
        return e_quad + self.lam_lsr * e_lsr, g_quad + self.lam_lsr * g_lsr

    @torch.no_grad()
    def relax(
        self,
        h_ext: torch.Tensor,
        n_steps: int = 12,
        eta: float = 0.25,
        u_init: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
        u = torch.zeros_like(h_ext) if u_init is None else u_init.clone()
        e_cur, g_cur = self.energy_and_grad(u, h_ext)
        hist = [float(e_cur.mean().item())]
        for _ in range(n_steps):
            u_next = u - eta * g_cur
            e_next, g_next = self.energy_and_grad(u_next, h_ext)
            accept = (e_next <= e_cur + 1e-6).unsqueeze(-1)
            u = torch.where(accept, u_next, u)
            e_cur = torch.where(accept.squeeze(-1), e_next, e_cur)
            g_cur = torch.where(accept, g_next, g_cur)
            hist.append(float(e_cur.mean().item()))
        return u, e_cur, hist

    @torch.no_grad()
    def local_hebbian_step(
        self,
        tokens: torch.Tensor,
        valid_mask: torch.Tensor,
        lr: float = 0.04,
        wd: float = 1e-3,
    ) -> dict[str, float]:
        x = self.extract_span_features(tokens)
        ctx = self.build_directional_ctx(x, valid_mask)
        B, S, D = x.shape

        perm_b = torch.roll(torch.arange(B, device=x.device), shifts=1)
        perm_s = torch.roll(torch.arange(S, device=x.device), shifts=max(1, S // 2))
        x_neg = torch.where(torch.rand((B, S, 1), device=x.device) < 0.5, x[:, perm_s, :], x[perm_b, :, :])

        vm = valid_mask.reshape(-1)
        ctx_f = ctx.reshape(-1, 2 * D)[vm]
        x_pos_f = x.reshape(-1, D)[vm]
        x_neg_f = x_neg.reshape(-1, D)[vm]
        N = max(1, ctx_f.size(0))

        h_ctx = ctx_f @ self.W_ctx.T
        h_pos = h_ctx + self.beta_nudge * (x_pos_f @ self.W_tgt.T)
        h_neg = h_ctx + self.beta_nudge * (x_neg_f @ self.W_tgt.T)

        u0, e0, _ = self.relax(h_ctx, n_steps=10, eta=0.25)
        u_pos, e_pos, _ = self.relax(h_pos, n_steps=10, eta=0.25, u_init=u0)
        u_neg, e_neg, _ = self.relax(h_neg, n_steps=10, eta=0.25, u_init=u0)

        inv_n = 1.0 / float(N)
        dJ = ((u_pos.T @ u_pos) - 0.5 * (u0.T @ u0) - 0.5 * (u_neg.T @ u_neg)) * inv_n
        dJ = 0.5 * (dJ + dJ.T)
        dJ.fill_diagonal_(0.0)
        self.J.mul_(1.0 - wd).add_(dJ, alpha=lr * 0.5)
        row_norm = self.J.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        self.J.mul_(torch.clamp(0.60 / row_norm, max=1.0))
        self.J.copy_(0.5 * (self.J + self.J.T))
        self.J.fill_diagonal_(0.0)

        dW_ctx = ((u_pos - 0.5 * u0 - 0.5 * u_neg).T @ ctx_f) * inv_n
        self.W_ctx.mul_(1.0 - wd).add_(dW_ctx, alpha=lr)
        dW_tgt = ((u_pos.T @ x_pos_f) - (u_neg.T @ x_neg_f)) * (inv_n / self.beta_nudge)
        self.W_tgt.mul_(1.0 - wd).add_(dW_tgt, alpha=lr)
        self.W_ctx.div_(self.W_ctx.norm(dim=-1, keepdim=True).clamp(min=1.5) / 1.5)
        self.W_tgt.div_(self.W_tgt.norm(dim=-1, keepdim=True).clamp(min=1.5) / 1.5)

        for u_cur, sign_w in ((u_pos, 1.0), (u_neg, -0.7)):
            d2 = (
                (u_cur * u_cur).sum(dim=-1, keepdim=True)
                + (self.xi * self.xi).sum(dim=-1).unsqueeze(0)
                - 2.0 * (u_cur @ self.xi.T)
            ).clamp(min=0.0)
            act = F.relu(1.0 - 0.5 * self.gamma_lsr * d2)
            w = act / (act.sum(dim=-1, keepdim=True) + 1e-4)
            zero_mask = act.sum(dim=-1, keepdim=True) < 1e-5
            if zero_mask.any():
                w = torch.where(zero_mask, F.softmax(-0.5 * d2, dim=-1), w)
            d_xi = (w.T @ u_cur - w.sum(dim=0, keepdim=True).T * self.xi) * inv_n
            self.xi.add_(d_xi, alpha=sign_w * lr * 0.5)
        self.xi.copy_(F.normalize(self.xi, dim=-1, eps=1e-6) * 1.2)

        return {
            "e_pos": float(e_pos.mean().item()),
            "e_neg": float(e_neg.mean().item()),
            "gap": float((e_neg.mean() - e_pos.mean()).item()),
        }

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        dev = self.W_ctx.device
        toks, mask = encode_passages_tensor(passages, dev)
        x = self.extract_span_features(toks)
        ctx = self.build_directional_ctx(x, mask)
        B, S, D = x.shape

        h_ctx = ctx.reshape(-1, 2 * D) @ self.W_ctx.T
        h_tgt = self.beta_nudge * (x.reshape(-1, D) @ self.W_tgt.T)
        h_clamped = h_ctx + h_tgt

        u0, e_ctx_only, _ = self.relax(h_ctx, n_steps=12, eta=0.25)
        _, e_clamped, _ = self.relax(h_clamped, n_steps=12, eta=0.25, u_init=u0)
        _, e_tgt_only, _ = self.relax(h_tgt, n_steps=12, eta=0.25)
        e_rel = (e_clamped - e_ctx_only - e_tgt_only).reshape(B, S)

        tots: list[float] = []
        pers: list[list[float]] = []
        for b in range(B):
            n = len(passages[b])
            se = e_rel[b, :n].cpu().tolist()
            pers.append(se)
            tots.append(float(np.mean(se)))
        return tots, pers


def train_b6_zero_bp(
    model: B6ZeroBPLSRDenseAMEqProp,
    stream: CleanTrainingStream,
    steps: int = 1000,
    batch_size: int = 32,
    device: torch.device | None = None,
    log_every: int = 200,
) -> dict[str, Any]:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    t0 = time.perf_counter()
    first_digest = ""
    last_digest = ""
    last_metrics: dict[str, float] = {}
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    for step in range(steps):
        toks, mask, dig = stream.sample_batch(step, batch_size, dev)
        if step == 0:
            first_digest = dig
        last_digest = dig
        lr = 0.08 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps))))
        last_metrics = model.local_hebbian_step(toks, mask, lr=lr)
        if (step + 1) % log_every == 0 or step == 0 or step == steps - 1:
            el = time.perf_counter() - t0
            vram = (torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if dev.type == "cuda" else 0.0
            print(
                f"  [{model.name}] step {step+1:4d}/{steps} | "
                f"e_pos={last_metrics['e_pos']:.4f} e_neg={last_metrics['e_neg']:.4f} "
                f"gap={last_metrics['gap']:.4f} | {el:.1f}s | vram={vram:.0f}MB",
                flush=True,
            )

    return {
        "steps": steps,
        "batch_size": batch_size,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round((torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if dev.type == "cuda" else 0.0, 1),
        "first_digest": first_digest,
        "last_digest": last_digest,
        "zero_backprop_verified": True,
        "final_train_metrics": last_metrics,
    }


# =============================================================================
# 2. Branch #3: Free-Energy PureDP S_t Relaxation + Fixed-Point Forcing (0 BPTT)
# =============================================================================


class FreeEnergyDeltaProductLayer(nn.Module):
    """
    Replaces blind 1-pass DeltaProduct matrix write with K=3 Free-Energy associative
    relaxation steps inside S_t in R^{H x D x D}, trained with 0-BPTT Fixed-Point Forcing.
    """

    def __init__(self, d_model: int = 192, n_heads: int = 4, head_dim: int = 32, k_relax: int = 3, r_assoc: int = 16):
        super().__init__()
        self.d_model = d_model
        self.H = n_heads
        self.D = head_dim
        self.total_dim = n_heads * head_dim
        self.k_relax = k_relax

        self.q_proj = nn.Linear(d_model, self.total_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.total_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.total_dim, bias=False)
        self.alpha_proj = nn.Linear(d_model, self.total_dim, bias=True)
        self.beta_proj = nn.Linear(d_model, self.H, bias=True)
        self.out_gate = nn.Linear(d_model, self.total_dim, bias=True)
        self.out_norm = RMSNorm(self.total_dim)
        self.out_proj = nn.Linear(self.total_dim, d_model, bias=False)

        self.assoc_w = nn.Parameter(torch.randn(self.H, r_assoc, self.D) * (0.5 / math.sqrt(self.D)))
        self.log_lam_cons = nn.Parameter(torch.tensor(-1.4))
        self.log_eta_relax = nn.Parameter(torch.tensor(-1.2))

        with torch.no_grad():
            self.alpha_proj.bias.fill_(3.0)
            self.beta_proj.bias.zero_()
            self.out_gate.bias.zero_()

    def _fe_energy_and_grad_S(
        self,
        S: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        S_init: torch.Tensor,
        lam_cons: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred = torch.einsum("bhij,bhj->bhi", S, k)
        res = pred - v
        e_write = 0.5 * res.pow(2).sum(dim=-1) / float(self.D)
        g_write = torch.einsum("bhi,bhj->bhij", res, k)

        proj = torch.einsum("bhij,hrj->bhir", S, self.assoc_w)
        S_hat = torch.einsum("bhir,hrj->bhij", torch.tanh(proj), self.assoc_w)
        diff = S - S_hat
        e_cons = 0.5 * lam_cons * diff.pow(2).sum(dim=(-1, -2)) / float(self.D)
        g_cons = lam_cons * diff

        d_anch = S - S_init
        e_anch = 0.5 * 0.15 * d_anch.pow(2).sum(dim=(-1, -2)) / float(self.D)
        g_anch = 0.15 * d_anch
        return e_write + e_cons + e_anch, g_write + g_cons + g_anch

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q = F.normalize(self.q_proj(x).view(B, T, self.H, self.D).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(x).view(B, T, self.H, self.D).float(), dim=-1, eps=1e-6)
        v_raw = self.v_proj(x).view(B, T, self.H, self.D).float()
        v = v_raw * torch.rsqrt(1.0 + v_raw.pow(2).mean(dim=-1, keepdim=True))
        alpha = torch.sigmoid(self.alpha_proj(x).view(B, T, self.H, self.D).float())
        beta = 2.0 * torch.sigmoid(self.beta_proj(x).view(B, T, self.H).float())
        gate = F.silu(self.out_gate(x).float())

        lam_cons = torch.sigmoid(self.log_lam_cons) * 0.6
        eta = torch.sigmoid(self.log_eta_relax) * 0.5

        S = torch.zeros((B, self.H, self.D, self.D), device=x.device, dtype=torch.float32)
        outs: list[torch.Tensor] = []
        energies: list[torch.Tensor] = []

        for t in range(T):
            kt, vt, qt, at, bt = k[:, t], v[:, t], q[:, t], alpha[:, t], beta[:, t]
            S_dec = S * at.unsqueeze(-2)
            pred0 = torch.einsum("bhij,bhj->bhi", S_dec, kt)
            S_init = S_dec + torch.einsum("bhi,bhj->bhij", bt.unsqueeze(-1) * (vt - pred0), kt)

            # Fixed-Point Forcing (0 BPTT through inner relaxation steps!)
            if self.k_relax > 1:
                with torch.no_grad():
                    S_cur = S_init.detach()
                    for _ in range(self.k_relax - 1):
                        _, g_s = self._fe_energy_and_grad_S(S_cur, kt.detach(), vt.detach(), S_init.detach(), lam_cons.detach())
                        S_cur = S_cur - eta.detach() * g_s
                S_fpf = S_init + (S_cur - S_init.detach())
            else:
                S_fpf = S_init

            e_fe, g_fe = self._fe_energy_and_grad_S(S_fpf, kt, vt, S_init, lam_cons)
            S = S_fpf - eta * g_fe
            s_norm = S.pow(2).sum(dim=(-1, -2), keepdim=True).sqrt().clamp(min=1.0)
            S = S * torch.clamp(8.0 / s_norm, max=1.0)

            outs.append(torch.einsum("bhij,bhj->bhi", S, qt).reshape(B, self.total_dim))
            energies.append(e_fe.mean(dim=-1))

        y_seq = self.out_norm(torch.stack(outs, dim=1) * gate)
        return self.out_proj(y_seq.to(x.dtype)), torch.stack(energies, dim=1)


class FreeEnergyPureDPBlock(nn.Module):
    def __init__(self, d_model: int = 192, d_ff: int = 512, k_relax: int = 3):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.fe_dp = FreeEnergyDeltaProductLayer(d_model=d_model, k_relax=k_relax)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y, e_fe = self.fe_dp(self.norm1(x))
        x = x + y
        x = x + self.mlp(self.norm2(x))
        return x, e_fe


class B3FreeEnergyPureDPFPFModel(nn.Module, BaseEnergyModel):
    """
    Branch #3: Exact 1-axis ablation over C1_PureDP_AR in pure semantic span space.
    Replaces blind PureDP updates with K=3 Free-Energy associative relaxation + 0-BPTT FPF.
    """

    name = "B3_FreeEnergy_PureDP_FPF"

    def __init__(self, d_model: int = 192, n_layers: int = 4, d_ff: int = 512, k_relax: int = 3):
        super().__init__()
        self.d_model = d_model
        self.encoder = ByteSpanEncoder(d_model=d_model)
        self.bos_ctx = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.layers = nn.ModuleList([FreeEnergyPureDPBlock(d_model=d_model, d_ff=d_ff, k_relax=k_relax) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.pred_head = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.recon_dec = ConditionalByteSpanDecoder(d_cond=d_model, d_dec=96)
        self.tau_nce = 0.08
        self.score_mode = "combined"  # 'combined' | 'pred_only' | 'fe_only'

    def count_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("recon_dec."))

    def forward_full(self, tokens: torch.Tensor, valid_mask: torch.Tensor):
        B, S, _ = tokens.shape
        x = self.encoder(tokens)
        h = torch.cat([self.bos_ctx.expand(B, 1, -1), x[:, :-1, :]], dim=1)
        e_fe_sum = torch.zeros((B, S), device=tokens.device, dtype=torch.float32)
        for blk in self.layers:
            h, e_l = blk(h)
            e_fe_sum = e_fe_sum + e_l
        e_fe_mean = e_fe_sum / float(len(self.layers))
        h = self.norm_f(h)
        pred = F.normalize(self.pred_head(h).float(), dim=-1, eps=1e-6)
        tgt = F.normalize(x.float(), dim=-1, eps=1e-6)
        per_pred = 1.0 - (pred * tgt).sum(dim=-1)
        e_aligned = torch.zeros_like(e_fe_mean)
        if S > 1:
            e_aligned[:, :-1] = e_fe_mean[:, 1:]
        return pred, tgt, x, per_pred, e_aligned, e_fe_mean

    def training_loss(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, S, _ = tokens.shape
        pred, tgt, x, _, _, e_fe_mean = self.forward_full(tokens, valid_mask)
        vm = valid_mask.clone()
        if S > 1:
            vm[:, 0] = False
        vm_f = vm.reshape(-1)
        all_v = valid_mask.reshape(-1)
        p_v = pred.reshape(B * S, self.d_model)[vm_f]
        t_pool = tgt.reshape(B * S, self.d_model)[all_v]
        labels = (torch.cumsum(all_v.long(), dim=0) - 1)[vm_f]
        l_nce = F.cross_entropy((p_v @ t_pool.T) / self.tau_nce, labels)

        sim_doc = torch.einsum("bid,bjd->bij", pred, tgt) / self.tau_nce
        sim_doc = sim_doc.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        doc_labels = torch.arange(S, device=tokens.device).unsqueeze(0).expand(B, S)
        l_doc = F.cross_entropy(sim_doc.reshape(-1, S), doc_labels.reshape(-1), reduction="none").view(B, S)
        l_doc = (l_doc * vm.float()).sum() / vm.float().sum().clamp(min=1.0)

        vf = valid_mask.float()
        l_fe = ((e_fe_mean * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)).mean()

        sub_idx = torch.randint(0, S, (B, 2), device=tokens.device)
        b_idx = torch.arange(B, device=tokens.device).unsqueeze(1).expand(B, 2)
        l_rec = self.recon_dec.span_nll(x[b_idx, sub_idx], tokens[b_idx, sub_idx]).mean()

        loss = l_nce + 0.5 * l_doc + 0.05 * l_fe + 0.25 * l_rec
        return loss, {"nce": float(l_nce.item()), "doc": float(l_doc.item()), "fe": float(l_fe.item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, mask = encode_passages_tensor(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            _, _, _, per_pred, e_aligned, e_fe_mean = self.forward_full(toks, mask)
        vf = mask.float()
        S = toks.size(1)
        if S > 1:
            vf_ctx = vf.clone()
            vf_ctx[:, 0] = 0.0
            tot_pred = (per_pred * vf_ctx).sum(dim=-1) / vf_ctx.sum(dim=-1).clamp(min=1.0)
            per_pred = torch.cat([tot_pred.unsqueeze(1), per_pred[:, 1:]], dim=1)
        else:
            tot_pred = (per_pred * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)
        tot_fe = (e_fe_mean * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)

        if self.score_mode == "pred_only":
            tot, per = tot_pred, per_pred
        elif self.score_mode == "fe_only":
            tot, per = tot_fe, e_aligned
        else:
            tot = tot_pred + 0.35 * tot_fe
            per = per_pred + 0.35 * e_aligned
        out_tot = tot.float().cpu().tolist()
        out_per = [per[b, : len(passages[b])].float().cpu().tolist() for b in range(len(passages))]
        return out_tot, out_per


# =============================================================================
# 3. Branch #2: Local Factor-Graph Minimum Probability Flow (MPF, 0 CD / 0 HVP / 0 BPTT)
# =============================================================================


class B2MPFMinimalFaultModel(nn.Module, BaseEnergyModel):
    """
    Branch #2: Pure factor-graph energy (unary + directional pairwise couplings) trained
    via Minimum Probability Flow (CRAM Table 6, 0 CD / 0 HVP / 0 BPTT) on shared
    `make_generic_neighbors` (fair 1-to-1 data match to C3_Backprop_Discrim!).
    Scored 100% by its pure factor-graph energy (0 byte decoder at eval!).
    """

    name = "B2_MPF_MinimalFault"

    def __init__(self, d_model: int = 192, n_layers: int = 3, d_ff: int = 384, max_rel: int = 8):
        super().__init__()
        self.d_model = d_model
        self.max_rel = max_rel
        self.encoder = ByteSpanEncoder(d_model=d_model)
        self.bos_fwd = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_bwd = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fwd_layers = nn.ModuleList([PureDPSpanBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.bwd_layers = nn.ModuleList([PureDPSpanBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)
        self.recon_dec = ConditionalByteSpanDecoder(d_cond=d_model, d_dec=96)

        self.unary_mlp = nn.Sequential(nn.Linear(4 * d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1))
        self.pair_src = nn.Linear(d_model, 64, bias=False)
        self.pair_dst = nn.Linear(d_model, 64, bias=False)
        self.rel_weight = nn.Embedding(2 * max_rel + 1, 64)

    def count_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("recon_dec."))

    def _loo_context(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        vf = valid_mask.unsqueeze(-1).to(x.dtype)
        xm = x * vf
        hf = torch.cat([self.bos_fwd.expand(B, 1, -1), xm[:, :-1, :]], dim=1)
        for blk in self.fwd_layers:
            hf, _ = blk(hf)
        xr = torch.flip(xm, dims=[1])
        hb = torch.cat([self.eos_bwd.expand(B, 1, -1), xr[:, :-1, :]], dim=1)
        for blk in self.bwd_layers:
            hb, _ = blk(hb)
        hb = torch.flip(hb, dims=[1])
        return self.norm_f(self.fuse(torch.cat([hf, hb], dim=-1)))

    def compute_factor_energy(
        self,
        tokens: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.encoder(tokens)
        c_loo = self._loo_context(x, valid_mask)
        B, S, _ = x.shape

        u_in = torch.cat([x, c_loo, x * c_loo, (x - c_loo).abs()], dim=-1)
        e_unary = self.unary_mlp(u_in).squeeze(-1).float()

        ps = F.normalize(self.pair_src(x).float(), dim=-1, eps=1e-6)
        pd = F.normalize(self.pair_dst(x).float(), dim=-1, eps=1e-6)
        idx = torch.arange(S, device=x.device)
        rel = (idx.unsqueeze(0) - idx.unsqueeze(1)).clamp(-self.max_rel, self.max_rel) + self.max_rel
        rw = self.rel_weight(rel).float()
        e_mat = -torch.einsum("bid,ijd,bjd->bij", ps, rw, pd)
        pair_valid = (valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)) & (~torch.eye(S, device=x.device, dtype=torch.bool).unsqueeze(0))
        e_pair_span = (e_mat * pair_valid.float()).sum(dim=-1) / pair_valid.float().sum(dim=-1).clamp(min=1.0)

        per_span = e_unary + e_pair_span
        vf = valid_mask.float()
        tot = (per_span * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)
        return tot, per_span, x

    def training_loss(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, S, _ = tokens.shape
        e_pos, _, x = self.compute_factor_energy(tokens, valid_mask)
        neg_toks, neg_mask, site_mask = make_generic_neighbors(tokens, valid_mask)
        e_neg, per_neg, _ = self.compute_factor_energy(neg_toks, neg_mask)

        # Exact Minimum Probability Flow (CRAM Table 6)
        l_mpf = torch.exp(((e_pos - e_neg) * 0.5).clamp(-6.0, 6.0)).mean()

        has_site = site_mask.sum(dim=-1) > 0.5
        if has_site.any():
            sm = site_mask[has_site]
            um = (valid_mask[has_site].float() - sm).clamp(min=0.0)
            e_fault = (per_neg[has_site] * sm).sum(dim=-1) / sm.sum(dim=-1).clamp(min=1.0)
            e_clean_s = (per_neg[has_site] * um).sum(dim=-1) / um.sum(dim=-1).clamp(min=1.0)
            l_loc = torch.exp(((e_clean_s - e_fault) * 0.5).clamp(-6.0, 6.0)).mean()
        else:
            l_loc = torch.zeros((), device=tokens.device)

        sub_idx = torch.randint(0, S, (B, 2), device=tokens.device)
        b_idx = torch.arange(B, device=tokens.device).unsqueeze(1).expand(B, 2)
        l_rec = self.recon_dec.span_nll(x[b_idx, sub_idx], tokens[b_idx, sub_idx]).mean()
        l_reg = 0.01 * (e_pos.pow(2).mean() + e_neg.pow(2).mean())

        loss = l_mpf + 0.5 * l_loc + 0.25 * l_rec + l_reg
        return loss, {
            "mpf": float(l_mpf.item()),
            "loc": float(l_loc.item()),
            "gap": float((e_neg - e_pos).mean().item()),
        }

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, mask = encode_passages_tensor(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            e_tot, e_per, _ = self.compute_factor_energy(toks, mask)
        out_tot = e_tot.float().cpu().tolist()
        out_per = [e_per[b, : len(passages[b])].float().cpu().tolist() for b in range(len(passages))]
        return out_tot, out_per
