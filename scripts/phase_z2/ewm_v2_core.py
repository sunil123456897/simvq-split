"""
Phase Z2 (`Calcite-EWM v2`) — Unfrozen Joint Byte-Step World Model (`scripts/phase_z2/ewm_v2_core.py`).

Directly addresses the 4 root causes diagnosed in Phase Z (`Calcite-EWM v1`) while keeping a
`0`-byte diff in `calcite_v7/`, `scripts/phase_z/`, and all 6 frozen legacy directories:

1. `FastByteStepEncoder` (~0.6M params, replacing 300M frozen `EmbeddingGemma-2`):
   - Raw UTF-8 byte IDs `(B, T, L_b)` (`0 = PAD`, `1..256 = raw byte + 1`; ZERO `re`/`ast` parsing).
   - 3 residual dilated Gated-Conv1D blocks (`k=5`, dilations `1, 2, 4`) with strict pad masking.
   - Multi-Query Attentive Pooling (`8` learned queries -> `8 x 48 = 384 = d_latent`) so exact
     digits, operators, and entities are NOT washed out by 1/L mean pooling.

2. `StepByteAnchorDecoder` (training-only, optional ablation `use_step_anchor`, `0 ms` at test time):
   - Reconstructs step `t`'s bytes STRICTLY from its own single latent `z_t` (8-slot positional
     cross-read + 1-layer causal depthwise conv `k=7`). Zero cross-step leakage.
   - Enforces information sufficiency so the encoder preserves exact numbers and bindings.

3. `LatentWorldTrunk` (reused verbatim from `scripts/phase_z/ewm_core.py`):
   - 6-layer causal `PureDP(n_h=4) + BlockAttnRes + SwiGLU` (`O(1)` `WorldStreamState`,
     `~168 KB` BF16 / `~183 KB` FP32 runtime per branch, `FP64` batch==step parity `< 1e-10`).

4. `FactorizedEnergyHead` (vs `SingleScalarEnergyHead` ablation):
   - Separates global compatibility `E_compat(h_t, z_cand)` (cross-doc negatives) from directional
     causal transition energy `E_causal(h_t, z_prev, z_cand)` (strictly same-doc temporal & hard
     perturbed negatives) so the two laws do NOT cannibalize each other inside one InfoNCE loss.

5. `LatentActionWorldHead` (`IDM -> K_act=64 discrete actions -> Policy pi(a|h_t) -> Forward F(h_t,z_t,e_a)`):
   - Replaces blind 768D Flow shooting and off-manifold `free_z` gradient hacking with exact
     on-manifold discrete action beam search (`plan_latent_action_beam`) over `O(1)` cloned states.
   - Includes action-usage entropy regularization + action-sensitivity margin to prevent codebook
     and posterior collapse; `IDM` is strictly training-only and NEVER invoked at test/planning time.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm
from calcite_v7.recurrent import fast_rms_norm
from scripts.phase_y.jepa_v7 import SIGRegLoss
from scripts.phase_z.ewm_core import CalciteEWMConfig, LatentWorldTrunk
from simvq_split.baselines import SwiGLU


VALID_V2_MODES: tuple[str, ...] = (
    "det_mse",
    "single_ebm",
    "factorized_ebm",
)


@dataclass
class CalciteEWMv2Config:
    d_latent: int = 384
    d_model: int = 384
    n_layers: int = 6
    mem_heads: int = 6
    mem_dim: int = 32
    n_h: int = 4
    d_ff: int = 1024
    alpha_rank: int = 24
    out_gate_rank: int = 24
    dp_block_size: int = 8

    # FastByteStepEncoder
    max_step_bytes: int = 192
    enc_dim: int = 192
    enc_layers: int = 3
    enc_kernel: int = 5
    n_pool_queries: int = 8

    # Training-only StepByteAnchorDecoder
    use_step_anchor: bool = True
    dec_dim: int = 192
    dec_kernel: int = 7
    lambda_anchor: float = 1.00

    # Energy head (`det_mse` | `single_ebm` | `factorized_ebm`)
    mode: str = "factorized_ebm"
    energy_hidden: int = 384
    energy_cap: float = 16.0
    n_cross_neg: int = 24
    energy_tau: float = 1.0
    energy_margin: float = 1.0
    energy_l2_reg: float = 1e-3
    lambda_compat: float = 1.0
    lambda_causal: float = 1.0
    lambda_sigreg: float = 0.25

    # Latent Action World Head (IDM + K_act + Policy + Forward)
    use_action_head: bool = True
    n_actions: int = 64
    d_action: int = 32
    action_hidden: int = 384
    action_gumbel_tau: float = 0.85
    lambda_fwd: float = 1.0
    lambda_policy: float = 0.25
    lambda_act_ent: float = 0.20
    lambda_act_sens: float = 0.50
    action_sens_margin: float = 0.12

    use_fast_kernels: bool = True

    def __post_init__(self) -> None:
        if self.mode not in VALID_V2_MODES:
            raise ValueError(f"Unknown CalciteEWMv2Config.mode={self.mode!r}; expected {VALID_V2_MODES}")
        if self.d_latent % self.n_pool_queries != 0:
            raise ValueError(f"d_latent={self.d_latent} must be divisible by n_pool_queries={self.n_pool_queries}")

    def to_trunk_cfg(self) -> CalciteEWMConfig:
        return CalciteEWMConfig(
            d_latent=self.d_latent,
            d_model=self.d_model,
            n_layers=self.n_layers,
            mem_heads=self.mem_heads,
            mem_dim=self.mem_dim,
            n_h=self.n_h,
            d_ff=self.d_ff,
            alpha_rank=self.alpha_rank,
            out_gate_rank=self.out_gate_rank,
            dp_block_size=self.dp_block_size,
            use_fast_kernels=self.use_fast_kernels,
        )


def encode_strings_to_byte_tensor(
    texts: list[str],
    *,
    max_bytes: int = 192,
) -> torch.Tensor:
    """
    Deterministically encode a list of UTF-8 strings into `(N, max_bytes)` `torch.uint8`.
    `0 = PAD`, `1..256` -> stored in `int16` (`uint8` holds only 0..255, so we return `int16`
    or `long` cleanly without overflow: `0 = PAD`, `1..256 = raw_byte + 1`).
    """
    n = len(texts)
    out = torch.zeros((n, max_bytes), dtype=torch.int16)
    for i, s in enumerate(texts):
        b = s.encode("utf-8", errors="ignore")[:max_bytes]
        if b:
            t = torch.frombuffer(bytearray(b), dtype=torch.uint8).to(torch.int16) + 1
            out[i, : len(b)] = t
    return out


class _GatedDilatedConvBlock(nn.Module):
    """Residual depthwise-separable dilated gated conv block with strict pad masking."""

    def __init__(self, dim: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        self.norm = V5RMSNorm(dim)
        pad = int(dilation) * (int(kernel_size) // 2)
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.pw_in = nn.Linear(dim, dim * 2, bias=False)
        self.pw_out = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.pw_out.weight.mul_(0.5)

    def forward(self, x: torch.Tensor, mask_f: torch.Tensor) -> torch.Tensor:
        """`x`: `(N, L, D)`, `mask_f`: `(N, L, 1)` float."""
        h = fast_rms_norm(x, self.norm) * mask_f
        h = self.dw(h.transpose(1, 2)).transpose(1, 2) * mask_f
        u, v = self.pw_in(h).chunk(2, dim=-1)
        h = self.pw_out(u * F.silu(v)) * mask_f
        return (x + h) * mask_f


class FastByteStepEncoder(nn.Module):
    """
    Ultra-fast, position- and digit-preserving raw-UTF8 step encoder (`~0.6M` params).
    Uses multi-scale dilated gated convolutions + `n_pool_queries=8` learned attentive slots
    so small exact tokens (digits, operators, variable names) are never washed out by mean pooling.
    """

    def __init__(self, cfg: CalciteEWMv2Config):
        super().__init__()
        self.cfg = cfg
        self.enc_dim = int(cfg.enc_dim)
        self.d_latent = int(cfg.d_latent)
        self.n_queries = int(cfg.n_pool_queries)
        self.d_slot = self.d_latent // self.n_queries

        self.byte_emb = nn.Embedding(257, self.enc_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(int(cfg.max_step_bytes) + 4, self.enc_dim)
        with torch.no_grad():
            nn.init.normal_(self.byte_emb.weight, std=0.05)
            self.byte_emb.weight[0].zero_()
            nn.init.normal_(self.pos_emb.weight, std=0.02)

        dilations = [1, 2, 4, 8][: max(1, int(cfg.enc_layers))]
        self.blocks = nn.ModuleList(
            [_GatedDilatedConvBlock(self.enc_dim, kernel_size=cfg.enc_kernel, dilation=d) for d in dilations]
        )
        self.out_norm = V5RMSNorm(self.enc_dim)

        # Multi-query attentive pooling into `n_queries` slots of size `d_slot`
        self.pool_queries = nn.Parameter(torch.randn(self.n_queries, self.enc_dim) * (1.0 / math.sqrt(self.enc_dim)))
        self.pool_v = nn.Linear(self.enc_dim, self.d_latent, bias=False)
        self.mean_proj = nn.Linear(self.enc_dim, self.d_latent, bias=False)
        self.max_proj = nn.Linear(self.enc_dim, self.d_latent, bias=False)
        self.z_norm = V5RMSNorm(self.d_latent)
        with torch.no_grad():
            self.mean_proj.weight.mul_(0.35)
            self.max_proj.weight.mul_(0.35)

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        """
        `byte_ids`: `(*, L_b)` integer tensor (`0 = PAD`, `1..256 = raw byte + 1`).
        Returns unit-normalized latent `z (*, d_latent)`.
        """
        orig_shape = byte_ids.shape[:-1]
        L = int(byte_ids.shape[-1])
        if byte_ids.numel() == 0 or L == 0:
            return torch.zeros((*orig_shape, self.d_latent), device=byte_ids.device, dtype=self.byte_emb.weight.dtype)
        flat = byte_ids.reshape(-1, L).long()
        N = int(flat.size(0))

        valid = flat > 0  # (N, L)
        mask_f = valid.to(dtype=self.byte_emb.weight.dtype).unsqueeze(-1)  # (N, L, 1)
        pos_idx = torch.arange(L, device=flat.device, dtype=torch.long).clamp_max(self.pos_emb.num_embeddings - 1)
        x = (self.byte_emb(flat) + self.pos_emb(pos_idx).unsqueeze(0)) * mask_f

        for blk in self.blocks:
            x = blk(x, mask_f)
        h = fast_rms_norm(x, self.out_norm) * mask_f  # (N, L, D)

        # Multi-query attentive pooling (safe when an entire row is all-pad)
        has_any = valid.any(dim=-1, keepdim=True)  # (N, 1)
        safe_valid = valid.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~has_any.squeeze(-1))

        scale = 1.0 / math.sqrt(float(self.enc_dim))
        logits = torch.einsum("nld,qd->nql", h.float(), self.pool_queries.float()) * scale
        logits = logits.masked_fill(~safe_valid.unsqueeze(1), -1e4)
        attn = F.softmax(logits, dim=-1).to(dtype=h.dtype)  # (N, Q, L)

        v = self.pool_v(h).view(N, L, self.n_queries, self.d_slot)
        pooled_q = torch.einsum("nql,nlqd->nqd", attn, v).reshape(N, self.d_latent)

        denom = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype=h.dtype)
        h_mean = h.sum(dim=1) / denom
        h_max = h.masked_fill(~safe_valid.unsqueeze(-1), -1e4).amax(dim=1)
        h_max = h_max * has_any.to(dtype=h.dtype)

        z_raw = pooled_q + self.mean_proj(h_mean) + self.max_proj(h_max)
        z = F.normalize(fast_rms_norm(z_raw, self.z_norm).float(), p=2, dim=-1, eps=1e-6).to(dtype=h.dtype)
        z = z * has_any.to(dtype=z.dtype)
        return z.view(*orig_shape, self.d_latent)


class StepByteAnchorDecoder(nn.Module):
    """
    Training-only per-step byte reconstruction anchor (`z_t -> x_t`).
    Strictly single-step (NEVER sees `h_t` or neighboring steps; `0 ms` at test/planning time).
    Reads from the `n_pool_queries=8` latent slots via O(8*L) positional cross-attention plus a
    1-layer strictly causal byte conv (`k=7`) so `z_t` must retain exact digits, words, and order.
    """

    def __init__(self, cfg: CalciteEWMv2Config):
        super().__init__()
        self.cfg = cfg
        self.dec_dim = int(cfg.dec_dim)
        self.d_latent = int(cfg.d_latent)
        self.n_slots = int(cfg.n_pool_queries)
        self.d_slot = self.d_latent // self.n_slots
        self.kernel = int(cfg.dec_kernel)
        self.bos_id = 257

        self.in_emb = nn.Embedding(258, self.dec_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(int(cfg.max_step_bytes) + 4, self.dec_dim)
        # Positional read over the 8 slots of `z_t`
        self.pos_to_q = nn.Linear(self.dec_dim, self.d_slot, bias=False)
        self.slot_k = nn.Linear(self.d_slot, self.d_slot, bias=False)
        self.slot_v = nn.Linear(self.d_slot, self.dec_dim, bias=False)

        # Strictly causal left-padded depthwise conv + SwiGLU
        self.norm1 = V5RMSNorm(self.dec_dim)
        self.causal_dw = nn.Conv1d(self.dec_dim, self.dec_dim, kernel_size=self.kernel, groups=self.dec_dim)
        self.causal_pw = nn.Linear(self.dec_dim, self.dec_dim, bias=False)
        self.film = nn.Linear(self.d_latent, self.dec_dim * 2)
        self.norm2 = V5RMSNorm(self.dec_dim)
        self.ffn = SwiGLU(self.dec_dim, self.dec_dim * 2)
        self.out_norm = V5RMSNorm(self.dec_dim)
        self.lm_head = nn.Linear(self.dec_dim, 257, bias=False)

    def forward_loss(self, z_flat: torch.Tensor, byte_ids_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        `z_flat`: `(N, d_latent)`, `byte_ids_flat`: `(N, L_b)` (`0 = PAD`, `1..256`).
        Returns `(ce_loss, byte_acc)` over valid non-pad bytes.
        """
        N, L = byte_ids_flat.shape
        if N == 0 or L == 0:
            zero = z_flat.new_zeros((), dtype=torch.float32)
            return zero, zero

        tgt = byte_ids_flat.long()
        valid = tgt > 0
        if not valid.any():
            zero = z_flat.new_zeros((), dtype=torch.float32)
            return zero, zero

        # Shifted teacher-forced input: [BOS, b_0, ..., b_{L-2}]
        bos = torch.full((N, 1), self.bos_id, device=tgt.device, dtype=torch.long)
        x_in = torch.cat([bos, tgt[:, :-1]], dim=1)
        pos_idx = torch.arange(L, device=tgt.device, dtype=torch.long).clamp_max(self.pos_emb.num_embeddings - 1)
        pos_h = self.pos_emb(pos_idx)  # (L, D)

        # Positional cross-read from the 8 slots of `z_t`
        slots = z_flat.view(N, self.n_slots, self.d_slot)  # (N, 8, d_slot)
        q_pos = self.pos_to_q(pos_h)  # (L, d_slot)
        k_slot = self.slot_k(slots)  # (N, 8, d_slot)
        v_slot = self.slot_v(slots)  # (N, 8, D)
        att = F.softmax(
            torch.einsum("ld,nsd->nls", q_pos.float(), k_slot.float()) / math.sqrt(float(self.d_slot)),
            dim=-1,
        ).to(dtype=slots.dtype)
        z_pos = torch.einsum("nls,nsd->nld", att, v_slot)  # (N, L, D)

        h = self.in_emb(x_in) + pos_h.unsqueeze(0) + z_pos

        # Strictly causal depthwise conv (left pad = kernel - 1)
        h_n = fast_rms_norm(h, self.norm1)
        h_pad = F.pad(h_n.transpose(1, 2), (self.kernel - 1, 0))
        c_out = self.causal_pw(self.causal_dw(h_pad).transpose(1, 2))
        gamma, beta = self.film(z_flat).chunk(2, dim=-1)
        h = h + c_out * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)
        h = h + self.ffn(fast_rms_norm(h, self.norm2))
        logits = self.lm_head(fast_rms_norm(h, self.out_norm))  # (N, L, 257)

        loss = F.cross_entropy(logits.float().reshape(-1, 257), tgt.reshape(-1), ignore_index=0)
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            acc = (pred[valid] == tgt[valid]).float().mean()
        return loss, acc


class FactorizedEnergyHead(nn.Module):
    """
    Factorized Asymmetric Energy Critic (`E_total = E_compat + E_causal`):
    - `E_compat(h_t, z_cand)`: global world/topic compatibility (trained vs cross-doc negatives).
    - `E_causal(h_t, z_prev, z_cand)`: directional temporal/state-transition law (trained vs
      strictly same-doc temporal & hard perturbed negatives so static topic cancels out).
    """

    def __init__(self, cfg: CalciteEWMv2Config):
        super().__init__()
        self.cfg = cfg
        d_m = int(cfg.d_model)
        d_z = int(cfg.d_latent)
        hid = int(cfg.energy_hidden)
        self.cap = float(cfg.energy_cap)

        # Branch 1: Global compatibility E_compat(h_t, z_cand)
        self.compat_h = nn.Linear(d_m, d_z, bias=False)
        self.compat_net = nn.Sequential(
            nn.Linear(d_z * 4, hid),
            nn.SiLU(),
            nn.Linear(hid, hid // 2),
            nn.SiLU(),
            nn.Linear(hid // 2, 1),
        )

        # Branch 2: Asymmetric directional causal transition E_causal(h_t, z_prev, z_cand)
        self.causal_h = nn.Linear(d_m, d_z, bias=False)
        self.causal_net = nn.Sequential(
            nn.Linear(d_z * 6, hid),
            nn.SiLU(),
            nn.Linear(hid, hid // 2),
            nn.SiLU(),
            nn.Linear(hid // 2, 1),
        )
        # Learnable signed scales around 1.0 (kept positive via softplus) + CLIP-like dir temperature
        self.log_scale_compat = nn.Parameter(torch.zeros(()))
        self.log_scale_causal = nn.Parameter(torch.zeros(()))
        self.log_temp_compat = nn.Parameter(torch.tensor(math.log(8.0)))
        self.inv_sqrt_norm_scale = math.sqrt(float(d_z))

    def score_compat(self, h_ctx: torch.Tensor, z_cand: torch.Tensor) -> torch.Tensor:
        """`h_ctx`: `(*, d_model)`, `z_cand`: `(*, d_latent)` -> energy `(*,)` (lower = better)."""
        hc = F.normalize(self.compat_h(h_ctx).float(), p=2, dim=-1, eps=1e-6)
        zc = F.normalize(z_cand.float(), p=2, dim=-1, eps=1e-6)
        # Scale unit vectors to O(1) per-coordinate std so elementwise products are O(1), not 1/D
        hcs = hc * self.inv_sqrt_norm_scale
        zcs = zc * self.inv_sqrt_norm_scale
        feats = torch.cat([hcs, zcs, hcs * zcs, (hcs - zcs).abs()], dim=-1).to(dtype=self.compat_net[0].weight.dtype)
        raw = self.compat_net(feats).squeeze(-1).float()
        temp = self.log_temp_compat.float().exp().clamp(1.0, 20.0)
        e_dir = -temp * (hc * zc).sum(dim=-1)
        scale = F.softplus(self.log_scale_compat.float()) + 0.25
        return self.cap * torch.tanh((e_dir + scale * raw) / self.cap)

    def score_causal(self, h_ctx: torch.Tensor, z_prev: torch.Tensor, z_cand: torch.Tensor) -> torch.Tensor:
        """`h_ctx`: `(*, d_model)`, `z_prev, z_cand`: `(*, d_latent)` -> asymmetric energy `(*,)`."""
        ht = F.normalize(self.causal_h(h_ctx).float(), p=2, dim=-1, eps=1e-6)
        zp = F.normalize(z_prev.float(), p=2, dim=-1, eps=1e-6)
        zc = F.normalize(z_cand.float(), p=2, dim=-1, eps=1e-6)
        hts = ht * self.inv_sqrt_norm_scale
        zps = zp * self.inv_sqrt_norm_scale
        zcs = zc * self.inv_sqrt_norm_scale
        dzs = zcs - zps
        feats = torch.cat([hts, zps, zcs, dzs, hts * dzs, zps * zcs], dim=-1).to(dtype=self.causal_net[0].weight.dtype)
        raw = self.causal_net(feats).squeeze(-1).float()
        scale = F.softplus(self.log_scale_causal.float()) + 0.25
        return self.cap * torch.tanh((scale * raw) / self.cap)

    def forward(
        self,
        h_ctx: torch.Tensor,
        z_prev: torch.Tensor,
        z_cand: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(E_total, E_compat, E_causal)`."""
        ec = self.score_compat(h_ctx, z_cand)
        et = self.score_causal(h_ctx, z_prev, z_cand)
        return ec + et, ec, et


class SingleScalarEnergyHead(nn.Module):
    """Single-scalar Phase-Z-style energy baseline for strict single-axis ablation vs Factorized."""

    def __init__(self, cfg: CalciteEWMv2Config):
        super().__init__()
        d_m = int(cfg.d_model)
        d_z = int(cfg.d_latent)
        hid = int(cfg.energy_hidden)
        self.cap = float(cfg.energy_cap)
        self.h_proj = nn.Linear(d_m, d_z, bias=False)
        self.net = nn.Sequential(
            nn.Linear(d_z * 6, hid),
            nn.SiLU(),
            nn.Linear(hid, hid // 2),
            nn.SiLU(),
            nn.Linear(hid // 2, 1),
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(8.0)))
        self.inv_sqrt_norm_scale = math.sqrt(float(d_z))

    def forward(
        self,
        h_ctx: torch.Tensor,
        z_prev: torch.Tensor,
        z_cand: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ht = F.normalize(self.h_proj(h_ctx).float(), p=2, dim=-1, eps=1e-6)
        zp = F.normalize(z_prev.float(), p=2, dim=-1, eps=1e-6)
        zc = F.normalize(z_cand.float(), p=2, dim=-1, eps=1e-6)
        hts = ht * self.inv_sqrt_norm_scale
        zps = zp * self.inv_sqrt_norm_scale
        zcs = zc * self.inv_sqrt_norm_scale
        dzs = zcs - zps
        feats = torch.cat([hts, zps, zcs, dzs, hts * dzs, zps * zcs], dim=-1).to(dtype=self.net[0].weight.dtype)
        raw = self.net(feats).squeeze(-1).float()
        temp = self.log_temp.float().exp().clamp(1.0, 20.0)
        e_dir = -temp * (ht * zc).sum(dim=-1)
        e_tot = self.cap * torch.tanh((e_dir + raw) / self.cap)
        zero = torch.zeros_like(e_tot)
        return e_tot, e_tot, zero


class LatentActionWorldHead(nn.Module):
    """
    Discrete Latent Action World Model (`K_act = 64` learned transition operators):
    - `IDM(h_t, z_t, z_{t+1}) -> logits_a` (STRICTLY training-only; NEVER called at test time).
    - `Policy(h_t) -> log pi(a | h_t)` (test-time prior over plausible latent thought moves).
    - `Forward(h_t, z_t, e_a) -> z_hat_{t+1}` (deterministic residual manifold-staying transition).
    """

    def __init__(self, cfg: CalciteEWMv2Config):
        super().__init__()
        self.cfg = cfg
        d_m = int(cfg.d_model)
        d_z = int(cfg.d_latent)
        k_act = int(cfg.n_actions)
        d_act = int(cfg.d_action)
        hid = int(cfg.action_hidden)

        self.n_actions = k_act
        self.d_action = d_act
        self.z_scale = math.sqrt(float(d_z))
        self.a_scale = math.sqrt(float(d_act))

        # Training-only Inverse Dynamics Model: PURE transition `(z_t, z_{t+1})`, ZERO `h_t` shortcut!
        self.idm_net = nn.Sequential(
            nn.Linear(d_z * 4, hid),
            nn.SiLU(),
            nn.Linear(hid, hid // 2),
            V5RMSNorm(hid // 2),
            nn.SiLU(),
            nn.Linear(hid // 2, k_act, bias=False),
        )
        # Learnable codebook of discrete action embeddings
        self.action_emb = nn.Parameter(torch.randn(k_act, d_act) * (1.0 / math.sqrt(float(d_act))))

        # Test-time Policy Prior pi(a | h_t)
        self.policy_net = nn.Sequential(
            nn.Linear(d_m, hid // 2),
            nn.SiLU(),
            nn.Linear(hid // 2, k_act),
        )

        # Forward Dynamics F(h_t, z_t, e_a) -> unit-norm z_hat_{t+1}
        # FiLM-gated operator conditioning with O(1) matched scales for `h_t`, `z_t`, and `e_a`
        self.fwd_in = nn.Linear(d_m + d_z, hid)
        self.fwd_act_film = nn.Linear(d_act, hid * 2)
        self.fwd_mid = nn.Linear(hid, hid)
        self.fwd_out = nn.Linear(hid, d_z)
        with torch.no_grad():
            self.fwd_out.weight.mul_(0.50)
            self.fwd_out.bias.zero_()

    def _norm_action_table(self, dtype: torch.dtype) -> torch.Tensor:
        return (F.normalize(self.action_emb.float(), p=2, dim=-1, eps=1e-6) * self.a_scale).to(dtype=dtype)

    def infer_action_logits(
        self,
        h_t: torch.Tensor,
        z_t: torch.Tensor,
        z_next: torch.Tensor,
    ) -> torch.Tensor:
        """Training-only IDM over O(1)-scaled pure transition `(z_t -> z_{t+1})`; ignores `h_t` to prevent state hashing."""
        del h_t
        zps = F.normalize(z_t.detach().float(), p=2, dim=-1, eps=1e-6) * self.z_scale
        zns = F.normalize(z_next.detach().float(), p=2, dim=-1, eps=1e-6) * self.z_scale
        feats = torch.cat([zps, zns, zns - zps, zps * zns], dim=-1).to(dtype=self.idm_net[0].weight.dtype)
        return self.idm_net(feats)

    def policy_logits(self, h_t: torch.Tensor) -> torch.Tensor:
        """Test-time prior `pi(a | h_t)`: returns `(..., K_act)` logits."""
        return self.policy_net(h_t)

    def forward_step(
        self,
        h_t: torch.Tensor,
        z_t: torch.Tensor,
        e_a: torch.Tensor,
    ) -> torch.Tensor:
        """Predict next latent `z_hat_{t+1}` conditioned on `(h_t, z_t, e_a)` via FiLM operator gating."""
        hs = F.normalize(h_t.float(), p=2, dim=-1, eps=1e-6) * math.sqrt(float(h_t.size(-1)))
        zps = F.normalize(z_t.float(), p=2, dim=-1, eps=1e-6) * self.z_scale
        in_cat = torch.cat([hs, zps], dim=-1).to(dtype=self.fwd_in.weight.dtype)
        h = F.silu(self.fwd_in(in_cat))
        gamma, beta = self.fwd_act_film(e_a.to(dtype=self.fwd_act_film.weight.dtype)).chunk(2, dim=-1)
        h = h * (1.0 + torch.tanh(gamma)) + beta
        delta = self.fwd_out(F.silu(self.fwd_mid(h)))
        return F.normalize((z_t.float() + delta.float()), p=2, dim=-1, eps=1e-6).to(dtype=z_t.dtype)

    def forward_all_actions(
        self,
        h_t: torch.Tensor,
        z_t: torch.Tensor,
        action_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Evaluate forward dynamics in parallel over a subset (or all `K_act`) discrete actions.
        `h_t`: `(B, d_model)`, `z_t`: `(B, d_latent)`, `action_indices`: `(B, K_sel)` or None.
        Returns `z_hat`: `(B, K_sel, d_latent)`.
        """
        B = int(h_t.size(0))
        tbl = self._norm_action_table(z_t.dtype)
        if action_indices is None:
            K = self.n_actions
            e_a = tbl.unsqueeze(0).expand(B, K, self.d_action)
        else:
            K = int(action_indices.size(1))
            e_a = F.embedding(action_indices.long(), tbl)  # (B, K, d_act)
        h_exp = h_t.unsqueeze(1).expand(B, K, h_t.size(-1))
        z_exp = z_t.unsqueeze(1).expand(B, K, z_t.size(-1))
        return self.forward_step(h_exp, z_exp, e_a)

    def compute_training_losses(
        self,
        h_ctx: torch.Tensor,
        z_prev: torch.Tensor,
        z_next: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        gumbel_tau: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Compute joint IDM + Forward Dynamics + Policy Prior + Usage Entropy + Action Sensitivity losses.
        All tensors `(B, Tm1, ...)` with boolean `valid_mask (B, Tm1)`.
        """
        if not valid_mask.any():
            zero = h_ctx.new_zeros((), dtype=torch.float32)
            return zero, {"loss_fwd": 0.0, "loss_pol": 0.0, "act_ppl": 0.0, "act_sens": 0.0}

        h_v = h_ctx[valid_mask]
        zp_v = z_prev[valid_mask]
        zn_v = z_next[valid_mask]
        N = int(h_v.size(0))

        tau = float(self.cfg.action_gumbel_tau if gumbel_tau is None else gumbel_tau)
        logits_raw = self.infer_action_logits(h_v, zp_v, zn_v).float()  # (N, K_act)
        # Batch-center IDM logits (DINO centering) so no single code can win via constant bias
        if N >= 4:
            logits_a = logits_raw - logits_raw.mean(dim=0, keepdim=True)
        else:
            logits_a = logits_raw

        # Deterministic Straight-Through Softmax-Argmax (ZERO Gumbel noise corrupting Forward!)
        p_soft = F.softmax(logits_a / max(0.25, tau), dim=-1)
        true_idx = logits_a.detach().argmax(dim=-1)
        a_hard = F.one_hot(true_idx, num_classes=self.n_actions).float()
        a_st = (a_hard + (p_soft - p_soft.detach())).to(dtype=zp_v.dtype)

        tbl = self._norm_action_table(zp_v.dtype)
        e_a = torch.matmul(a_st, tbl)  # (N, d_act)
        # Forward prediction with O(1) matched scales (target `zn_v` detached against collapse)
        hs = F.normalize(h_v.float(), p=2, dim=-1, eps=1e-6) * math.sqrt(float(h_v.size(-1)))
        zps = F.normalize(zp_v.detach().float(), p=2, dim=-1, eps=1e-6) * self.z_scale
        h_f = F.silu(self.fwd_in(torch.cat([hs, zps], dim=-1).to(dtype=self.fwd_in.weight.dtype)))
        g_a, b_a = self.fwd_act_film(e_a.to(dtype=self.fwd_act_film.weight.dtype)).chunk(2, dim=-1)
        delta_pos = self.fwd_out(F.silu(self.fwd_mid(h_f * (1.0 + torch.tanh(g_a)) + b_a)))
        z_hat = F.normalize((zp_v.detach().float() + delta_pos.float()), p=2, dim=-1, eps=1e-6)
        cos_pos = (z_hat * zn_v.detach().float()).sum(dim=-1)

        # Direct delta-direction alignment (cancels unchanged topic/registers -> sharp action control)
        delta_true = (zn_v.detach().float() - zp_v.detach().float())
        d_norm = delta_true.norm(dim=-1)
        has_move = d_norm > 1e-3
        if has_move.any():
            cos_delta = (
                F.normalize(delta_pos.float()[has_move], p=2, dim=-1, eps=1e-6)
                * F.normalize(delta_true[has_move], p=2, dim=-1, eps=1e-6)
            ).sum(dim=-1)
            loss_delta = (1.0 - cos_delta).mean()
        else:
            loss_delta = z_hat.new_zeros(())
        loss_fwd = (1.0 - cos_pos).mean() + 1.0 * loss_delta

        # Action-sensitivity contrastive margin: random different action must yield lower cos
        rand_idx = torch.randint(0, self.n_actions, (N,), device=h_v.device)
        same = rand_idx == true_idx
        rand_idx = torch.where(same, (rand_idx + 1) % self.n_actions, rand_idx)
        e_rand = F.embedding(rand_idx, tbl).detach()
        z_hat_rand = self.forward_step(h_v.detach(), zp_v.detach(), e_rand)
        cos_rand = (z_hat_rand.float() * zn_v.detach().float()).sum(dim=-1)
        gap_sens = cos_pos - cos_rand
        loss_sens = F.relu(float(self.cfg.action_sens_margin) - gap_sens).mean()

        # Policy prior pi(a | h_t.detach()) predicting IDM action code
        pol_logits = self.policy_logits(h_v.detach())
        loss_pol = F.cross_entropy(pol_logits.float(), true_idx)

        # Mutual-information codebook balance: maximize H(p_marg) AND minimize E[H(p_n)]
        p_marg = p_soft.mean(dim=0)
        ent_marg = -(p_marg * torch.log(p_marg.clamp_min(1e-8))).sum()
        ent_cond = -(p_soft * torch.log(p_soft.clamp_min(1e-8))).sum(dim=-1).mean()
        max_ent = math.log(float(self.n_actions))
        loss_ent = (max_ent - ent_marg).clamp_min(0.0) + 0.35 * ent_cond

        total = (
            float(self.cfg.lambda_fwd) * loss_fwd
            + float(self.cfg.lambda_policy) * loss_pol
            + float(self.cfg.lambda_act_ent) * loss_ent
            + float(self.cfg.lambda_act_sens) * loss_sens
        )
        with torch.no_grad():
            counts = torch.bincount(true_idx, minlength=self.n_actions).float()
            p_hard = counts / counts.sum().clamp_min(1.0)
            ppl_hard = float(torch.exp(-(p_hard * torch.log(p_hard.clamp_min(1e-8))).sum()).item())
            pol_acc = float((pol_logits.argmax(dim=-1) == true_idx).float().mean().item())
        return total, {
            "loss_fwd": float(loss_fwd.detach().item()),
            "loss_pol": float(loss_pol.detach().item()),
            "loss_act_ent": float(loss_ent.detach().item()),
            "act_cos": float(cos_pos.detach().mean().item()),
            "act_sens": float(gap_sens.detach().mean().item()),
            "act_ppl": ppl_hard,
            "pol_acc": pol_acc,
        }


class DetPredictorHeadV2(nn.Module):
    """Deterministic residual next-latent predictor for `det_mse` baseline."""

    def __init__(self, cfg: CalciteEWMv2Config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model + cfg.d_latent, cfg.action_hidden),
            nn.SiLU(),
            nn.Linear(cfg.action_hidden, cfg.d_latent),
        )
        with torch.no_grad():
            self.net[-1].weight.mul_(0.30)
            self.net[-1].bias.zero_()

    def forward(self, h_t: torch.Tensor, z_prev: torch.Tensor) -> torch.Tensor:
        return F.normalize((z_prev + self.net(torch.cat([h_t, z_prev], dim=-1))).float(), p=2, dim=-1, eps=1e-6).to(
            dtype=z_prev.dtype
        )


def _infonce_energy_loss(
    e_pos: torch.Tensor,
    e_neg: torch.Tensor,
    neg_valid_mask: torch.Tensor | None,
    *,
    tau: float = 1.0,
    margin: float = 1.0,
    l2_reg: float = 1e-3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    `e_pos`: `(N,)`, `e_neg`: `(N, K)`, `neg_valid_mask`: `(N, K)` bool or None.
    Lower energy = more compatible.
    """
    logits_pos = (-e_pos / tau).unsqueeze(-1)  # (N, 1)
    logits_neg = -e_neg / tau  # (N, K)
    if neg_valid_mask is not None:
        logits_neg = logits_neg.masked_fill(~neg_valid_mask, -1e4)
    logits = torch.cat([logits_pos, logits_neg], dim=-1)  # (N, 1+K)
    targets = torch.zeros(e_pos.size(0), device=e_pos.device, dtype=torch.long)
    loss_nce = F.cross_entropy(logits.float(), targets)

    if neg_valid_mask is not None:
        e_neg_masked = e_neg.masked_fill(~neg_valid_mask, 1e4)
        hardest_neg = e_neg_masked.amin(dim=-1)
        # Only count rows with >= 1 valid negative
        row_ok = neg_valid_mask.any(dim=-1)
        if row_ok.any():
            loss_margin = F.relu(margin + e_pos[row_ok] - hardest_neg[row_ok]).mean()
            e_neg_mean = e_neg[neg_valid_mask].mean()
        else:
            loss_margin = e_pos.new_zeros(())
            e_neg_mean = e_pos.new_zeros(())
    else:
        hardest_neg = e_neg.amin(dim=-1)
        loss_margin = F.relu(margin + e_pos - hardest_neg).mean()
        e_neg_mean = e_neg.mean()

    loss_reg = l2_reg * (e_pos.pow(2).mean() + (e_neg[neg_valid_mask].pow(2).mean() if neg_valid_mask is not None and neg_valid_mask.any() else e_neg.pow(2).mean()))
    total = loss_nce + 0.25 * loss_margin + loss_reg
    with torch.no_grad():
        top1 = float((logits.argmax(dim=-1) == 0).float().mean().item())
        gap = float((e_neg_mean - e_pos.mean()).item())
    return total, {"nce": float(loss_nce.detach().item()), "top1": top1, "gap": gap}


class CalciteEWMv2(nn.Module):
    """
    Complete Phase Z2 Unfrozen Latent World Model:
    `raw UTF-8 step bytes -> FastByteStepEncoder -> PureDP LatentWorldTrunk ->
     FactorizedEnergyHead (E_compat + E_causal) + LatentActionWorldHead + training-only StepByteAnchorDecoder`.
    """

    def __init__(self, cfg: CalciteEWMv2Config):
        super().__init__()
        self.cfg = cfg
        self.encoder = FastByteStepEncoder(cfg)
        self.trunk = LatentWorldTrunk(cfg.to_trunk_cfg())
        # Pure-latent trunk runs with `h_lex=None`: freeze unused lexical bypass params
        for blk in self.trunk.blocks:
            for lname in ("lex_logit", "lex_norm"):
                mod = getattr(blk.dp, lname, None)
                if isinstance(mod, nn.Parameter):
                    mod.requires_grad_(False)
                elif isinstance(mod, nn.Module):
                    for p in mod.parameters():
                        p.requires_grad_(False)
        self.anchor_decoder = StepByteAnchorDecoder(cfg) if cfg.use_step_anchor else None
        self.sigreg = SIGRegLoss(num_slices=192, num_knots=17, t_max=3.0)

        if cfg.mode == "det_mse":
            self.det_head = DetPredictorHeadV2(cfg)
            self.energy_head = None
        elif cfg.mode == "single_ebm":
            self.det_head = None
            self.energy_head = SingleScalarEnergyHead(cfg)
        else:
            self.det_head = None
            self.energy_head = FactorizedEnergyHead(cfg)

        self.action_head = LatentActionWorldHead(cfg) if (cfg.use_action_head and cfg.mode != "det_mse") else None

    def set_fast_kernels(self, enabled: bool) -> None:
        self.trunk.set_fast_kernels(enabled)

    def count_params(self, include_train_only: bool = True) -> int:
        if include_train_only:
            return sum(p.numel() for p in self.parameters())
        train_only_ids: set[int] = set()
        if self.anchor_decoder is not None:
            train_only_ids.update(id(p) for p in self.anchor_decoder.parameters())
        if self.action_head is not None:
            train_only_ids.update(id(p) for p in self.action_head.idm_net.parameters())
        return sum(p.numel() for p in self.parameters() if id(p) not in train_only_ids)

    def encode_steps(self, byte_ids: torch.Tensor, step_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Encode `(B, T, L_b)` raw UTF-8 step byte IDs into unit-normalized `(B, T, d_latent)`.
        When `step_mask` is provided, skips padded steps for speed.
        """
        if step_mask is None:
            return self.encoder(byte_ids)
        B, T, _ = byte_ids.shape
        out = torch.zeros((B, T, self.cfg.d_latent), device=byte_ids.device, dtype=self.encoder.byte_emb.weight.dtype)
        if not step_mask.any():
            return out
        valid_bytes = byte_ids[step_mask]  # (N_v, L)
        z_valid = self.encoder(valid_bytes)
        out[step_mask] = z_valid.to(dtype=out.dtype)
        return out

    def score_energy(
        self,
        h_ctx: torch.Tensor,
        z_prev: torch.Tensor,
        z_cand: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return `(E_total, E_compat, E_causal)`. For `det_mse`, returns `1 - cos(det(h, z_prev), z_cand)`.
        """
        if self.energy_head is not None:
            return self.energy_head(h_ctx, z_prev, z_cand)
        assert self.det_head is not None
        z_hat = self.det_head(h_ctx, z_prev)
        e = 1.0 - (z_hat.float() * F.normalize(z_cand.float(), p=2, dim=-1, eps=1e-6)).sum(dim=-1)
        return e, e, torch.zeros_like(e)

    def _build_cross_doc_negatives(
        self,
        z_seq: torch.Tensor,
        step_mask: torch.Tensor,
        h_flat: torch.Tensor,
        doc_ids_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Build `(N, K_cross)` cross-document negatives (50% hardest by cosine to `z_pool`, 50% random
        from different documents inside the batch). Never includes any step from the same doc.
        """
        B, T, D = z_seq.shape
        dev = z_seq.device
        K = int(self.cfg.n_cross_neg)
        N = int(h_flat.size(0))

        # Flatten all valid steps in batch as LIVE candidate pool (symmetric InfoNCE repulsion!)
        pool_mask = step_mask.reshape(-1)
        pool_z = z_seq.reshape(B * T, D)[pool_mask]  # (M, D) LIVE — zero asymmetric collapse!
        pool_doc = torch.arange(B, device=dev).unsqueeze(1).expand(B, T).reshape(-1)[pool_mask]  # (M,)
        M = int(pool_z.size(0))
        if M <= 1:
            return torch.zeros((N, K, D), device=dev, dtype=z_seq.dtype), torch.zeros((N, K), device=dev, dtype=torch.bool)

        # Sample up to 256 pool entries for O(N*256) hard cross-doc mining
        if M > 256:
            sub = torch.randperm(M, device=dev)[:256]
            pool_z = pool_z.index_select(0, sub)
            pool_doc = pool_doc.index_select(0, sub)
            M = 256

        same_doc = doc_ids_flat.unsqueeze(1) == pool_doc.unsqueeze(0)  # (N, M)
        # Use detached cosine similarity ONLY to select hard negative indices; gathered `z_neg` stays live
        with torch.no_grad():
            if self.energy_head is not None and isinstance(self.energy_head, FactorizedEnergyHead):
                q = F.normalize(self.energy_head.compat_h(h_flat).float(), p=2, dim=-1, eps=1e-6)
            elif self.energy_head is not None and isinstance(self.energy_head, SingleScalarEnergyHead):
                q = F.normalize(self.energy_head.h_proj(h_flat).float(), p=2, dim=-1, eps=1e-6)
            else:
                q = F.normalize(h_flat.float(), p=2, dim=-1, eps=1e-6)
            sim = torch.matmul(q, pool_z.detach().float().transpose(0, 1))
            sim_hard = sim.masked_fill(same_doc, -1e4)
            k_hard = min(K // 2, max(1, M - 1))
            hard_idx = torch.topk(sim_hard, k=k_hard, dim=-1).indices  # (N, k_hard)

            k_rand = K - k_hard
            rand_scores = torch.rand((N, M), device=dev).masked_fill(same_doc, -1e4)
            rand_idx = torch.topk(rand_scores, k=min(k_rand, M), dim=-1).indices
            all_idx = torch.cat([hard_idx, rand_idx], dim=-1)  # (N, <=K)
            all_valid = ~same_doc.gather(1, all_idx)

        z_neg = pool_z.index_select(0, all_idx.reshape(-1)).view(N, all_idx.size(1), D)
        return z_neg, all_valid

    def _build_same_doc_causal_negatives(
        self,
        z_seq: torch.Tensor,
        step_mask: torch.Tensor,
        b_idx: torch.Tensor,
        t_idx: torch.Tensor,
        extra_hard_neg: torch.Tensor | None = None,
        extra_hard_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Build STRICTLY same-document causal negatives for each transition `(b, t -> t+1)`:
        - `z_t` (repeat),
        - `z_{t-1}`, `z_{t-2}` (backward arrow of time),
        - `z_{t+2}`, `z_{t+3}` (skipped step),
        - `norm(z_t + z_{t+1})` (midpoint blur),
        - `z_rand_same_doc` (other step in same doc != t+1),
        - plus optional `extra_hard_neg (B, T, K_ext, D)` (e.g. perturbed-step negatives).
        """
        _, T, _ = z_seq.shape
        dev = z_seq.device
        N = int(b_idx.size(0))
        offsets = [0, -1, -2, 2, 3]
        neg_list: list[torch.Tensor] = []
        mask_list: list[torch.Tensor] = []

        for off in offsets:
            pos = t_idx + off
            ok = (pos >= 0) & (pos < T)
            pos_clamped = pos.clamp(0, T - 1)
            ok = ok & step_mask[b_idx, pos_clamped] & (pos_clamped != (t_idx + 1))
            neg_list.append(z_seq[b_idx, pos_clamped])
            mask_list.append(ok)

        # Midpoint blur between z_t and z_{t+1}
        z_t = z_seq[b_idx, t_idx]
        z_tp1 = z_seq[b_idx, t_idx + 1]
        z_mid = F.normalize((z_t.float() + z_tp1.float()), p=2, dim=-1, eps=1e-6).to(dtype=z_seq.dtype)
        neg_list.append(z_mid)
        mask_list.append(torch.ones(N, device=dev, dtype=torch.bool))

        # Random distinct same-doc step
        rand_t = torch.randint(0, T, (N,), device=dev)
        ok_r = step_mask[b_idx, rand_t] & (rand_t != (t_idx + 1)) & (rand_t != t_idx)
        neg_list.append(z_seq[b_idx, rand_t])
        mask_list.append(ok_r)

        z_neg = torch.stack(neg_list, dim=1)  # (N, 7, D)
        v_mask = torch.stack(mask_list, dim=1)  # (N, 7)

        if extra_hard_neg is not None and extra_hard_mask is not None:
            # extra_hard_neg corresponds to corruptions of target step `t+1`
            ext_z = extra_hard_neg[b_idx, t_idx + 1]  # (N, K_ext, D)
            ext_m = extra_hard_mask[b_idx, t_idx + 1]  # (N, K_ext)
            z_neg = torch.cat([z_neg, ext_z], dim=1)
            v_mask = torch.cat([v_mask, ext_m], dim=1)

        return z_neg, v_mask

    def compute_loss(
        self,
        byte_ids: torch.Tensor,
        step_mask: torch.Tensor,
        *,
        corrupt_byte_ids: torch.Tensor | None = None,
        corrupt_mask: torch.Tensor | None = None,
        gumbel_tau: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        End-to-end training loss from raw UTF-8 step bytes `(B, T, L_b)`.
        - `step_mask`: `(B, T)` bool marking valid steps per document.
        - Optional `corrupt_byte_ids`: `(B, T, K_ext, L_b)` + `corrupt_mask (B, T, K_ext)` for
          supervised hard-perturbation ablations (default `None` = 100% self-supervised).
        """
        B, T, _ = byte_ids.shape
        z_seq = self.encode_steps(byte_ids, step_mask=step_mask)  # (B, T, D)
        h_seq, u_surp = self.trunk(z_seq)  # (B, T, d_model), (B, T)

        pair_mask = step_mask[:, :-1] & step_mask[:, 1:]  # (B, T-1)
        b_idx, t_idx = torch.nonzero(pair_mask, as_tuple=True)
        N = int(b_idx.size(0))
        if N == 0:
            zero = z_seq.new_zeros((), dtype=torch.float32)
            return zero, {"total": 0.0}

        h_ctx = h_seq[b_idx, t_idx]  # (N, d_model)
        z_prev = z_seq[b_idx, t_idx]  # (N, D)
        z_pos = z_seq[b_idx, t_idx + 1]  # (N, D)

        metrics: dict[str, float] = {
            "dp_surprise": float(u_surp[step_mask].detach().mean().item()),
        }
        total = z_seq.new_zeros((), dtype=torch.float32)

        # 1. Optional training-only single-step byte anchor (z_t -> x_t, ZERO cross-step leakage)
        if self.anchor_decoder is not None and float(self.cfg.lambda_anchor) > 0.0:
            valid_z = z_seq[step_mask]
            valid_b = byte_ids[step_mask]
            # Subsample up to 384 steps per batch to keep anchor fast & low VRAM
            if valid_z.size(0) > 384:
                sub = torch.randperm(valid_z.size(0), device=valid_z.device)[:384]
                valid_z = valid_z.index_select(0, sub)
                valid_b = valid_b.index_select(0, sub)
            loss_anc, anc_acc = self.anchor_decoder.forward_loss(valid_z, valid_b)
            total = total + float(self.cfg.lambda_anchor) * loss_anc
            metrics["loss_anchor"] = float(loss_anc.detach().item())
            metrics["anchor_acc"] = float(anc_acc.detach().item())

        # 2. Direct SIGReg anti-collapse on encoder latents `z` AND trunk states `h`
        if float(self.cfg.lambda_sigreg) > 0.0:
            z_valid_all = z_seq[step_mask]
            h_valid_all = h_seq[step_mask]
            # Normalize scale to unit variance per coordinate for isotropic N(0, I) SIGReg target
            z_std = z_valid_all.float() * math.sqrt(float(self.cfg.d_latent))
            loss_sig = 0.5 * (self.sigreg(z_std) + self.sigreg(h_valid_all.float()))
            total = total + float(self.cfg.lambda_sigreg) * loss_sig
            metrics["loss_sigreg"] = float(loss_sig.detach().item())

        # Optional extra hard corrupted step encodings
        extra_z: torch.Tensor | None = None
        extra_m: torch.Tensor | None = None
        if corrupt_byte_ids is not None and corrupt_mask is not None and corrupt_mask.any():
            K_ext = int(corrupt_byte_ids.size(2))
            flat_cb = corrupt_byte_ids[corrupt_mask]  # (M_c, L_b)
            enc_cb = self.encoder(flat_cb)
            extra_z = torch.zeros((B, T, K_ext, self.cfg.d_latent), device=z_seq.device, dtype=z_seq.dtype)
            extra_z[corrupt_mask] = enc_cb.to(dtype=z_seq.dtype)
            extra_m = corrupt_mask

        # 3. Core World Objective (`det_mse` vs `single_ebm` vs `factorized_ebm`)
        if self.cfg.mode == "det_mse":
            assert self.det_head is not None
            z_hat = self.det_head(h_ctx, z_prev)
            cos_p = (z_hat.float() * z_pos.detach().float()).sum(dim=-1)
            loss_det = (1.0 - cos_p).mean()
            total = total + loss_det
            metrics["loss_det"] = float(loss_det.detach().item())
            metrics["pred_cos"] = float(cos_p.detach().mean().item())
        elif self.cfg.mode == "single_ebm":
            assert isinstance(self.energy_head, SingleScalarEnergyHead)
            z_cross, m_cross = self._build_cross_doc_negatives(z_seq, step_mask, h_ctx, b_idx)
            z_caus, m_caus = self._build_same_doc_causal_negatives(z_seq, step_mask, b_idx, t_idx, extra_z, extra_m)
            z_all_neg = torch.cat([z_cross, z_caus], dim=1)  # (N, K_all, D)
            m_all_neg = torch.cat([m_cross, m_caus], dim=1)
            K_all = int(z_all_neg.size(1))
            e_pos, _, _ = self.energy_head(h_ctx, z_prev, z_pos)
            e_neg, _, _ = self.energy_head(
                h_ctx.unsqueeze(1).expand(N, K_all, h_ctx.size(-1)),
                z_prev.unsqueeze(1).expand(N, K_all, z_prev.size(-1)),
                z_all_neg,
            )
            loss_e, em = _infonce_energy_loss(
                e_pos,
                e_neg,
                m_all_neg,
                tau=self.cfg.energy_tau,
                margin=self.cfg.energy_margin,
                l2_reg=self.cfg.energy_l2_reg,
            )
            total = total + loss_e
            metrics["loss_ebm"] = float(loss_e.detach().item())
            metrics["ebm_top1"] = em["top1"]
            metrics["ebm_gap"] = em["gap"]
        else:
            # Factorized EBM: orthogonal `E_compat` (cross-doc) + `E_causal` (strictly same-doc)
            assert isinstance(self.energy_head, FactorizedEnergyHead)
            z_cross, m_cross = self._build_cross_doc_negatives(z_seq, step_mask, h_ctx, b_idx)
            K_c = int(z_cross.size(1))
            ec_pos = self.energy_head.score_compat(h_ctx, z_pos)
            ec_neg = self.energy_head.score_compat(h_ctx.unsqueeze(1).expand(N, K_c, h_ctx.size(-1)), z_cross)
            loss_compat, cm = _infonce_energy_loss(
                ec_pos,
                ec_neg,
                m_cross,
                tau=self.cfg.energy_tau,
                margin=self.cfg.energy_margin,
                l2_reg=self.cfg.energy_l2_reg,
            )

            z_caus, m_caus = self._build_same_doc_causal_negatives(z_seq, step_mask, b_idx, t_idx, extra_z, extra_m)
            K_t = int(z_caus.size(1))
            et_pos = self.energy_head.score_causal(h_ctx, z_prev, z_pos)
            et_neg = self.energy_head.score_causal(
                h_ctx.unsqueeze(1).expand(N, K_t, h_ctx.size(-1)),
                z_prev.unsqueeze(1).expand(N, K_t, z_prev.size(-1)),
                z_caus,
            )
            loss_causal, tm = _infonce_energy_loss(
                et_pos,
                et_neg,
                m_caus,
                tau=self.cfg.energy_tau,
                margin=self.cfg.energy_margin,
                l2_reg=self.cfg.energy_l2_reg,
            )

            total = total + float(self.cfg.lambda_compat) * loss_compat + float(self.cfg.lambda_causal) * loss_causal
            metrics["loss_compat"] = float(loss_compat.detach().item())
            metrics["compat_top1"] = cm["top1"]
            metrics["compat_gap"] = cm["gap"]
            metrics["loss_causal"] = float(loss_causal.detach().item())
            metrics["causal_top1"] = tm["top1"]
            metrics["causal_gap"] = tm["gap"]

        # 4. Latent Action World Head (`IDM -> K_act -> Forward + Policy`)
        if self.action_head is not None:
            loss_act, am = self.action_head.compute_training_losses(
                h_seq[:, :-1],
                z_seq[:, :-1],
                z_seq[:, 1:],
                pair_mask,
                gumbel_tau=gumbel_tau,
            )
            total = total + loss_act
            metrics.update(am)

        metrics["total"] = float(total.detach().item())
        return total, metrics


@torch.no_grad()
def plan_latent_action_beam(
    model: CalciteEWMv2,
    z_prefix: torch.Tensor,
    z_goal: torch.Tensor,
    *,
    horizon: int = 2,
    beam_width: int = 16,
    expand_k: int = 64,
    prior_weight: float = 0.25,
) -> dict[str, torch.Tensor]:
    """
    Exact `O(1)`-RAM Test-Time Goal-Directed Planning in Discrete Latent Action Space (`K_act=64`).
    NEVER invokes `IDM`.
    - `z_prefix`: `(B, T_ctx, d_latent)` observed prefix latents.
    - `z_goal`: `(B, d_latent)` target latent at `t + horizon` (`horizon >= 2`, predicts `H-1` bridges).
    Returns:
      - `best_bridges`: `(B, H-1, d_latent)` planned intermediate latent states,
      - `best_actions`: `(B, H-1)` chosen discrete action indices,
      - `best_energy`: `(B,)` minimum trajectory + terminal goal energy,
      - `state_kb_per_branch`: scalar float tensor (exact `WorldStreamState` KB).
    """
    assert model.action_head is not None, "plan_latent_action_beam requires use_action_head=True"
    B, T_ctx, D = z_prefix.shape
    H = int(horizon)
    assert H >= 2, f"horizon must be >= 2 (got {H})"
    dev = z_prefix.device
    dt = z_prefix.dtype

    # 1. Roll prefix into O(1) WorldStreamState
    state = model.trunk.init_state(B, dev, dt)
    h_cur = torch.zeros((B, model.cfg.d_model), device=dev, dtype=dt)
    for t in range(T_ctx):
        h_cur, _ = model.trunk.step(z_prefix[:, t], state)
    z_cur = z_prefix[:, -1]
    state_kb = float(state.memory_bytes_per_branch()) / 1024.0

    K_act = model.action_head.n_actions
    k_step1 = min(int(expand_k), K_act)
    bw = min(int(beam_width), k_step1)

    # Expand step 1 from `B` contexts -> `(B, k_step1)`
    pol1 = F.log_softmax(model.action_head.policy_logits(h_cur).float(), dim=-1)  # (B, K_act)
    if k_step1 == K_act:
        act1 = torch.arange(K_act, device=dev).unsqueeze(0).expand(B, K_act)
        logp1 = pol1
    else:
        logp1, act1 = torch.topk(pol1, k=k_step1, dim=-1)

    z1_all = model.action_head.forward_all_actions(h_cur, z_cur, act1)  # (B, k_step1, D)
    e1_all, _, _ = model.score_energy(
        h_cur.unsqueeze(1).expand(B, k_step1, h_cur.size(-1)),
        z_cur.unsqueeze(1).expand(B, k_step1, D),
        z1_all,
    )  # (B, k_step1)
    score1 = e1_all - float(prior_weight) * logp1

    # Advance O(1) state across all surviving branches
    if H == 2:
        # Exact evaluation of ALL `k_step1` actions (up to all 64 actions!) directly against `z_goal`!
        st_exp = state.repeat_interleave(k_step1)
        h1_flat, _ = model.trunk.step(z1_all.reshape(B * k_step1, D), st_exp)
        z_goal_flat = z_goal.unsqueeze(1).expand(B, k_step1, D).reshape(B * k_step1, D)
        e_goal_flat, _, _ = model.score_energy(h1_flat, z1_all.reshape(B * k_step1, D), z_goal_flat)
        total_score = score1 + e_goal_flat.view(B, k_step1)
        best_pos = total_score.argmin(dim=-1)  # (B,)
        b_ar = torch.arange(B, device=dev)
        best_bridges = z1_all[b_ar, best_pos].unsqueeze(1)  # (B, 1, D)
        best_actions = act1[b_ar, best_pos].unsqueeze(1)  # (B, 1)
        best_energy = total_score[b_ar, best_pos]
        return {
            "best_bridges": best_bridges,
            "best_actions": best_actions,
            "best_energy": best_energy,
            "state_kb_per_branch": torch.tensor(state_kb, device=dev),
        }

    # Multi-step beam search (`H >= 3`): keep top `bw` branches at intermediate steps
    top_sc, top_idx = torch.topk(score1, k=bw, dim=-1, largest=False)  # lowest energy
    b_ar = torch.arange(B, device=dev).unsqueeze(1)
    cur_z = z1_all[b_ar, top_idx]  # (B, bw, D)
    cur_acts = act1[b_ar, top_idx].unsqueeze(-1)  # (B, bw, 1)
    cur_score = top_sc  # (B, bw)
    cur_bridges = cur_z.unsqueeze(2)  # (B, bw, 1, D)

    # Advance cloned O(1) states for top `bw` branches
    cur_state = state.repeat_interleave(bw)
    cur_h, _ = model.trunk.step(cur_z.reshape(B * bw, D), cur_state)
    cur_h = cur_h.view(B, bw, model.cfg.d_model)

    k_inner = min(int(expand_k), max(8, int(expand_k) // 2), K_act)
    for step_idx in range(2, H):
        flat_h = cur_h.reshape(B * bw, model.cfg.d_model)
        flat_z = cur_z.reshape(B * bw, D)
        pol = F.log_softmax(model.action_head.policy_logits(flat_h).float(), dim=-1)
        if k_inner == K_act:
            act_k = torch.arange(K_act, device=dev).unsqueeze(0).expand(B * bw, K_act)
            logp_k = pol
        else:
            logp_k, act_k = torch.topk(pol, k=k_inner, dim=-1)

        z_next_k = model.action_head.forward_all_actions(flat_h, flat_z, act_k)  # (B*bw, k_inner, D)
        e_step, _, _ = model.score_energy(
            flat_h.unsqueeze(1).expand(B * bw, k_inner, model.cfg.d_model),
            flat_z.unsqueeze(1).expand(B * bw, k_inner, D),
            z_next_k,
        )
        step_score = (cur_score.reshape(B * bw, 1) + e_step - float(prior_weight) * logp_k).view(B, bw * k_inner)

        if step_idx == H - 1:
            # Terminal step: score top-`min(bw*4, bw*k_inner)` candidates against `z_goal`
            k_fin = min(bw * 4, bw * k_inner)
            fin_sc, fin_idx = torch.topk(step_score, k=k_fin, dim=-1, largest=False)
            parent_b = fin_idx // k_inner  # (B, k_fin)
            flat_parent = (torch.arange(B, device=dev).unsqueeze(1) * bw + parent_b).reshape(-1)
            fin_state = cur_state.gather_branches(flat_parent)

            z_cand_all = z_next_k.view(B, bw * k_inner, D)
            z_fin = z_cand_all[b_ar, fin_idx]  # (B, k_fin, D)
            h_fin, _ = model.trunk.step(z_fin.reshape(B * k_fin, D), fin_state)
            z_goal_flat = z_goal.unsqueeze(1).expand(B, k_fin, D).reshape(B * k_fin, D)
            e_goal, _, _ = model.score_energy(h_fin, z_fin.reshape(B * k_fin, D), z_goal_flat)
            tot_fin = fin_sc + e_goal.view(B, k_fin)

            best_k = tot_fin.argmin(dim=-1)  # (B,)
            b1 = torch.arange(B, device=dev)
            win_flat_idx = fin_idx[b1, best_k]
            win_parent = win_flat_idx // k_inner
            win_act = act_k.view(B, bw * k_inner)[b1, win_flat_idx]
            win_z = z_fin[b1, best_k]
            best_bridges = torch.cat([cur_bridges[b1, win_parent], win_z.unsqueeze(1)], dim=1)
            best_actions = torch.cat([cur_acts[b1, win_parent], win_act.unsqueeze(1)], dim=1)
            return {
                "best_bridges": best_bridges,
                "best_actions": best_actions,
                "best_energy": tot_fin[b1, best_k],
                "state_kb_per_branch": torch.tensor(state_kb, device=dev),
            }

        # Prune back to `bw` branches for next step
        top_sc, top_idx = torch.topk(step_score, k=bw, dim=-1, largest=False)
        parent_b = top_idx // k_inner
        flat_parent = (torch.arange(B, device=dev).unsqueeze(1) * bw + parent_b).reshape(-1)
        cur_state = cur_state.gather_branches(flat_parent)
        z_cand_all = z_next_k.view(B, bw * k_inner, D)
        cur_z = z_cand_all[b_ar, top_idx]
        win_act = act_k.view(B, bw * k_inner)[b_ar, top_idx]
        cur_bridges = torch.cat([cur_bridges[b_ar, parent_b], cur_z.unsqueeze(2)], dim=2)
        cur_acts = torch.cat([cur_acts[b_ar, parent_b], win_act.unsqueeze(-1)], dim=-1)
        cur_score = top_sc
        cur_h, _ = model.trunk.step(cur_z.reshape(B * bw, D), cur_state)
        cur_h = cur_h.view(B, bw, model.cfg.d_model)

    raise RuntimeError("Unreachable")


@torch.no_grad()
def score_trajectory_v2(
    model: CalciteEWMv2,
    z_seq: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """
    Score a batch of encoded trajectories `z_seq (B, T, d_latent)` -> step energies `(B, T-1)`
    for `E_total`, `E_compat`, and `E_causal`.
    """
    h_seq, _ = model.trunk(z_seq)
    e_tot, e_com, e_cau = model.score_energy(h_seq[:, :-1], z_seq[:, :-1], z_seq[:, 1:])
    return {"e_total": e_tot, "e_compat": e_com, "e_causal": e_cau}


def compute_effective_rank(x: torch.Tensor, max_rows: int = 512) -> float:
    """Normalized spectral entropy effective rank in `[0, 1]`."""
    with torch.no_grad():
        xf = x.detach().float()
        if xf.ndim > 2:
            xf = xf.reshape(-1, xf.size(-1))
        if xf.size(0) > max_rows:
            xf = xf[:max_rows]
        xf = xf - xf.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(xf)
        p = s.pow(2)
        p = p / p.sum().clamp_min(1e-12)
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum()
        return float(torch.exp(ent).item() / float(min(xf.shape)))
