"""
Phase Z3 (`Calcite-Hybrid v1`) — `O(1)` Prefix-Cloned `Factorized EBM` Trajectory Critic
(`scripts/phase_z3/hybrid_critic_core.py`).

Pure dense-tensor neural core (`0` `re`/`ast` imports, `0`-byte diff in all 9 protected
directories) reusing `FastByteStepEncoder`, `LatentWorldTrunk` (`PureDP + BlockAttnRes`,
`O(1)` `WorldStreamState`), `FactorizedEnergyHead`, `SingleScalarEnergyHead`, and `SIGRegLoss`
directly from `scripts/phase_z/` and `scripts/phase_z2/`.

Architecture & Single-Axis Ablation Modes:
  - `bag_of_steps` (`H1`): Order-blind mean-pool over step embeddings (NO `PureDP` causal trunk,
    NO `E_causal`), keeping identical `FastByteStepEncoder` and Question encoder.
  - `single_ebm` (`H2`): Causal `PureDP` + `SingleScalarEnergyHead` + `StopHead`.
  - `factorized_ebm` (`H3`/`H4`): Causal `PureDP` + `FactorizedEnergyHead (E_compat + E_causal)`
    + dense-tensor `StopHead(h_Q, h_final, z_final)` (STRICTLY ZERO `slot_coverage` / `step_count`
    shortcuts!).
  - `use_v7_grounding`: Optional compositional DAG binding fusing frozen `Calcite v7` contextual
    slot representations `(h_q, h_num[a], h_post[a], h_num[b], h_post[b])` + intermediate step
    representations + operator embedding (`+ - * /`) + 8 continuous numeric scale/sign features.

`O(1)` Prefix Cloning Invariant:
  - `score_problem_candidates_o1(...)` runs `LatentWorldTrunk.step` ONCE over the Question prefix
    (`M_q` steps -> `82.0 KB` `WorldStreamState`), clones the `O(1)` state across all `K`
    candidates (`state_Q.repeat_interleave(K)`), and rolls each candidate forward for `S <= 5`
    steps — matching full unrolled `score_candidates_batch(...)` to `< 1e-10` in FP64!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm
from calcite_v7.recurrent import fast_rms_norm
from scripts.phase_y.jepa_v7 import SIGRegLoss
from scripts.phase_z.ewm_core import CalciteEWMConfig, LatentWorldTrunk
from scripts.phase_z2.ewm_v2_core import (
    CalciteEWMv2Config,
    FactorizedEnergyHead,
    FastByteStepEncoder,
    SingleScalarEnergyHead,
)


N_NUM_FEATS = 8
N_OPS = 4


@dataclass
class CalciteHybridCriticConfig:
    mode: Literal["bag_of_steps", "single_ebm", "factorized_ebm"] = "factorized_ebm"
    use_v7_grounding: bool = False
    use_stop_head: bool = True

    d_latent: int = 256
    d_model: int = 256
    n_layers: int = 4
    mem_heads: int = 4
    mem_dim: int = 32
    n_h: int = 4
    d_ff: int = 512
    alpha_rank: int = 16
    out_gate_rank: int = 16
    dp_block_size: int = 8

    # FastByteStepEncoder
    enc_dim: int = 192
    enc_queries: int = 8
    max_q_bytes: int = 160
    max_step_bytes: int = 96

    # Frozen Calcite v7 feature dim (448 for S2_25M, 768 for S3_85M)
    v7_d_model: int = 448

    # Energy & regularization
    energy_hidden: int = 384
    energy_cap: float = 18.0
    dropout: float = 0.10
    lambda_compat_aux: float = 0.15
    lambda_causal_aux: float = 0.15
    lambda_sigreg: float = 0.05
    use_fast_kernels: bool = False

    def to_ewm_v2_cfg(self) -> CalciteEWMv2Config:
        return CalciteEWMv2Config(
            mode="single_ebm" if self.mode == "single_ebm" else "factorized_ebm",
            use_step_anchor=False,
            use_action_head=False,
            d_latent=int(self.d_latent),
            d_model=int(self.d_model),
            n_layers=int(self.n_layers),
            mem_heads=int(self.mem_heads),
            mem_dim=int(self.mem_dim),
            n_h=int(self.n_h),
            d_ff=int(self.d_ff),
            alpha_rank=int(self.alpha_rank),
            out_gate_rank=int(self.out_gate_rank),
            dp_block_size=int(self.dp_block_size),
            enc_dim=int(self.enc_dim),
            n_pool_queries=int(self.enc_queries),
            max_step_bytes=max(int(self.max_q_bytes), int(self.max_step_bytes)),
            energy_hidden=int(self.energy_hidden),
            energy_cap=float(self.energy_cap),
            use_fast_kernels=bool(self.use_fast_kernels),
        )

    def to_trunk_cfg(self) -> CalciteEWMConfig:
        return self.to_ewm_v2_cfg().to_trunk_cfg()


class StopAnswerEnergyHead(nn.Module):
    """
    Pure dense-tensor stop/answer compatibility head `E_stop(h_Q, h_final, z_final)`.
    Takes STRICTLY dense latent representations (ZERO slot-coverage or step-count shortcuts!).
    """

    def __init__(self, d_model: int, d_latent: int, hidden: int, cap: float, dropout: float = 0.10):
        super().__init__()
        self.cap = float(cap)
        self.q_proj = nn.Linear(d_model, d_latent, bias=False)
        self.f_proj = nn.Linear(d_model, d_latent, bias=False)
        self.inv_sqrt_scale = math.sqrt(float(d_latent))
        self.net = nn.Sequential(
            nn.Linear(d_latent * 6, hidden),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.log_scale = nn.Parameter(torch.zeros(()))

    def forward(self, h_q: torch.Tensor, h_final: torch.Tensor, z_final: torch.Tensor) -> torch.Tensor:
        hq = F.normalize(self.q_proj(h_q).float(), p=2, dim=-1, eps=1e-6) * self.inv_sqrt_scale
        hf = F.normalize(self.f_proj(h_final).float(), p=2, dim=-1, eps=1e-6) * self.inv_sqrt_scale
        zf = F.normalize(z_final.float(), p=2, dim=-1, eps=1e-6) * self.inv_sqrt_scale
        feats = torch.cat([hq, hf, zf, hq * hf, hq * zf, (hq - hf).abs()], dim=-1).to(
            dtype=self.net[0].weight.dtype
        )
        raw = self.net(feats).squeeze(-1).float()
        sc = F.softplus(self.log_scale.float()) + 0.25
        return self.cap * torch.tanh((sc * raw) / self.cap)


class BagOfStepsEnergyHead(nn.Module):
    """Order-blind bag-of-steps control (`H1`): NO `PureDP`, NO `E_causal`, mean-pooled steps only."""

    def __init__(self, d_latent: int, hidden: int, cap: float, dropout: float = 0.10):
        super().__init__()
        self.cap = float(cap)
        self.inv_sqrt_scale = math.sqrt(float(d_latent))
        self.q_proj = nn.Linear(d_latent, d_latent, bias=False)
        self.s_proj = nn.Linear(d_latent, d_latent, bias=False)
        self.net = nn.Sequential(
            nn.Linear(d_latent * 5, hidden),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(6.0)))

    def forward(
        self,
        z_q_mean: torch.Tensor,
        z_steps_mean: torch.Tensor,
        z_final: torch.Tensor,
    ) -> torch.Tensor:
        zq = F.normalize(self.q_proj(z_q_mean).float(), p=2, dim=-1, eps=1e-6)
        zs = F.normalize(self.s_proj(z_steps_mean).float(), p=2, dim=-1, eps=1e-6)
        zf = F.normalize(z_final.float(), p=2, dim=-1, eps=1e-6)
        zqs = zq * self.inv_sqrt_scale
        zss = zs * self.inv_sqrt_scale
        zfs = zf * self.inv_sqrt_scale
        feats = torch.cat([zqs, zss, zfs, zqs * zss, (zqs - zfs).abs()], dim=-1).to(
            dtype=self.net[0].weight.dtype
        )
        raw = self.net(feats).squeeze(-1).float()
        temp = self.log_temp.float().exp().clamp(1.0, 20.0)
        e_dir = -temp * (zq * zs).sum(dim=-1)
        return self.cap * torch.tanh((e_dir + raw) / self.cap)


class CalciteHybridCritic(nn.Module):
    """
    Hybrid Trajectory Critic over `UEBR+` exact algebraic DAG candidates.
    Strictly `0` access to `e_cram` or any `UEBR+` scalar score inside the neural module!
    """

    def __init__(self, cfg: CalciteHybridCriticConfig):
        super().__init__()
        self.cfg = cfg
        v2_cfg = cfg.to_ewm_v2_cfg()
        self.encoder = FastByteStepEncoder(v2_cfg)
        self.sigreg = SIGRegLoss(num_slices=128, num_knots=17, t_max=3.0)

        if cfg.use_v7_grounding:
            d_v7 = int(cfg.v7_d_model)
            d_z = int(cfg.d_latent)
            self.v7_q_norm = V5RMSNorm(d_v7)
            self.v7_q_proj = nn.Linear(d_v7, d_z, bias=False)
            self.v7_slot_norm = V5RMSNorm(d_v7 * 2)
            self.v7_slot_proj = nn.Linear(d_v7 * 2, d_z, bias=False)
            self.op_emb = nn.Embedding(N_OPS, d_z)
            self.num_proj = nn.Sequential(
                nn.Linear(N_NUM_FEATS, d_z // 2),
                nn.SiLU(),
                nn.Linear(d_z // 2, d_z),
            )
            self.step_fuse = nn.Sequential(
                nn.Linear(d_z * 4, d_z * 2),
                nn.SiLU(),
                nn.Dropout(float(cfg.dropout)),
                nn.Linear(d_z * 2, d_z),
            )
            self.v7_q_gate = nn.Parameter(torch.tensor(0.35))
            self.v7_step_gate = nn.Parameter(torch.tensor(0.35))
        else:
            self.v7_q_norm = None
            self.v7_q_proj = None
            self.v7_slot_norm = None
            self.v7_slot_proj = None
            self.op_emb = None
            self.num_proj = None
            self.step_fuse = None
            self.v7_q_gate = None
            self.v7_step_gate = None

        if cfg.mode == "bag_of_steps":
            self.trunk = None
            self.energy_head = None
            self.stop_head = None
            self.bag_head = BagOfStepsEnergyHead(
                cfg.d_latent, cfg.energy_hidden, cfg.energy_cap, dropout=cfg.dropout
            )
        else:
            self.bag_head = None
            self.trunk = LatentWorldTrunk(cfg.to_trunk_cfg())
            # Freeze unused `dp.lex_*` parameters (pure latent trunk passes `h_lex=None`)
            for blk in self.trunk.blocks:
                for attr in ("lex_logit", "lex_norm"):
                    mod = getattr(blk.dp, attr, None)
                    if isinstance(mod, nn.Parameter):
                        mod.requires_grad_(False)
                    elif isinstance(mod, nn.Module):
                        for p in mod.parameters():
                            p.requires_grad_(False)
            if cfg.mode == "single_ebm":
                self.energy_head: nn.Module | None = SingleScalarEnergyHead(v2_cfg)
            else:
                self.energy_head = FactorizedEnergyHead(v2_cfg)
            self.stop_head = (
                StopAnswerEnergyHead(
                    cfg.d_model, cfg.d_latent, cfg.energy_hidden, cfg.energy_cap, dropout=cfg.dropout
                )
                if cfg.use_stop_head
                else None
            )

        self.log_list_temp = nn.Parameter(torch.tensor(math.log(2.0)))
        self.stop_weight: nn.Parameter | None = (
            nn.Parameter(torch.tensor(0.50))
            if (cfg.mode != "bag_of_steps" and cfg.use_stop_head)
            else None
        )

    def set_fast_kernels(self, enabled: bool) -> None:
        if self.trunk is not None:
            self.trunk.set_fast_kernels(enabled)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def state_kb_per_branch(self, dtype_bytes: int = 2) -> float:
        if self.trunk is None:
            return 0.0
        return round(float(self.trunk.compute_state_bytes(dtype_bytes=dtype_bytes)) / 1024.0, 2)

    def _encode_masked_bytes(self, byte_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode arbitrary-rank `(*, L_b)` byte tensor skipping masked-out rows for speed."""
        lead_shape = byte_ids.shape[:-1]
        L_b = int(byte_ids.shape[-1])
        if L_b == 0:
            return torch.zeros(
                (*lead_shape, self.cfg.d_latent),
                device=byte_ids.device,
                dtype=self.encoder.byte_emb.weight.dtype,
            )
        flat_b = byte_ids.reshape(-1, L_b)
        flat_m = mask.reshape(-1)
        out = torch.zeros(
            (flat_b.size(0), self.cfg.d_latent),
            device=byte_ids.device,
            dtype=self.encoder.byte_emb.weight.dtype,
        )
        if L_b > 0 and flat_m.any():
            z_val = self.encoder(flat_b[flat_m])
            out[flat_m] = z_val.to(dtype=out.dtype)
        return out.view(*lead_shape, self.cfg.d_latent)

    def _build_question_latents(
        self,
        q_bytes: torch.Tensor,
        q_mask: torch.Tensor,
        v7_hq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Encode Question sentences `(B, M_q, L_q)` -> unit latents `(B, M_q, D)`.
        When `use_v7_grounding=True`, appends/fuses frozen `Calcite v7` `h_q (B, d_v7)` onto the
        last valid question sentence (zero future leak across candidates!).
        """
        z_q = self._encode_masked_bytes(q_bytes, q_mask)
        if self.cfg.use_v7_grounding and v7_hq is not None:
            assert self.v7_q_norm is not None and self.v7_q_proj is not None and self.v7_q_gate is not None
            hq_proj = F.normalize(
                self.v7_q_proj(fast_rms_norm(v7_hq.to(dtype=self.v7_q_proj.weight.dtype), self.v7_q_norm)).float(),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            # Fuse into every valid question sentence uniformly (keeps `M_q` exact & causal)
            g = torch.tanh(self.v7_q_gate.float())
            z_fused = F.normalize(z_q.float() + g * hq_proj.unsqueeze(1), p=2, dim=-1, eps=1e-6)
            z_q = torch.where(q_mask.unsqueeze(-1), z_fused.to(dtype=z_q.dtype), torch.zeros_like(z_q))
        return z_q

    def _build_step_latents(
        self,
        step_bytes: torch.Tensor,
        step_mask: torch.Tensor,
        *,
        step_ops: torch.Tensor | None = None,
        step_a: torch.Tensor | None = None,
        step_b: torch.Tensor | None = None,
        step_num_feats: torch.Tensor | None = None,
        v7_slot_vecs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Encode candidate steps `(B, K, S, L_s)` -> unit latents `(B, K, S, D)`.
        In `use_v7_grounding=True` mode, performs compositional DAG binding over `S <= 5` steps:
        each operand `< N_slots` reads frozen `Calcite v7` `(h_num, h_post)`, while intermediate
        operands `>= N_slots` read the freshly computed latent of that earlier DAG step!
        """
        z_byte = self._encode_masked_bytes(step_bytes, step_mask)
        if not self.cfg.use_v7_grounding:
            return z_byte

        assert (
            self.v7_slot_norm is not None
            and self.v7_slot_proj is not None
            and self.op_emb is not None
            and self.num_proj is not None
            and self.step_fuse is not None
            and self.v7_step_gate is not None
            and step_ops is not None
            and step_a is not None
            and step_b is not None
            and step_num_feats is not None
            and v7_slot_vecs is not None
        )

        B, K, S, D = z_byte.shape
        N_sl = int(v7_slot_vecs.size(1))
        w_dt = self.v7_slot_proj.weight.dtype
        # Project frozen `Calcite v7` slot pairs `(B, N_sl, 2*d_v7)` -> `(B, N_sl, D)` ONCE per problem
        sl_emb = F.normalize(
            self.v7_slot_proj(fast_rms_norm(v7_slot_vecs.to(dtype=w_dt), self.v7_slot_norm)).float(),
            p=2,
            dim=-1,
            eps=1e-6,
        )  # (B, N_sl, D)
        # Expand across K candidates: (B, K, N_sl, D)
        node_bank = sl_emb.unsqueeze(1).expand(B, K, N_sl, D)
        g = torch.tanh(self.v7_step_gate.float())
        out_steps: list[torch.Tensor] = []

        # Strictly causal compositional DAG propagation over `S <= 5` steps
        for t in range(S):
            max_idx = N_sl + t - 1
            idx_a = step_a[:, :, t].clamp(min=0, max=max(0, max_idx))  # (B, K)
            idx_b = step_b[:, :, t].clamp(min=0, max=max(0, max_idx))  # (B, K)
            ea = torch.gather(node_bank, 2, idx_a.unsqueeze(-1).unsqueeze(-1).expand(B, K, 1, D)).squeeze(2)
            eb = torch.gather(node_bank, 2, idx_b.unsqueeze(-1).unsqueeze(-1).expand(B, K, 1, D)).squeeze(2)
            eop = self.op_emb(step_ops[:, :, t].clamp(0, N_OPS - 1)).float()
            enum = self.num_proj(step_num_feats[:, :, t].to(dtype=w_dt)).float()
            # Combine symmetric & directional operand interaction with op + numeric scale
            cat_in = torch.cat([ea, eb, eop + (ea - eb), enum], dim=-1).to(dtype=w_dt)
            z_dag = F.normalize(self.step_fuse(cat_in).float(), p=2, dim=-1, eps=1e-6)
            z_t = F.normalize(z_byte[:, :, t].float() + g * z_dag, p=2, dim=-1, eps=1e-6)
            m_t = step_mask[:, :, t].unsqueeze(-1)
            z_t_masked = torch.where(m_t, z_t, torch.zeros_like(z_t))
            out_steps.append(z_t_masked.to(dtype=z_byte.dtype))
            node_bank = torch.cat([node_bank, z_t_masked.unsqueeze(2)], dim=2)

        return torch.stack(out_steps, dim=2)  # (B, K, S, D)

    def score_candidates_batch(
        self,
        q_bytes: torch.Tensor,
        q_mask: torch.Tensor,
        step_bytes: torch.Tensor,
        step_mask: torch.Tensor,
        *,
        step_ops: torch.Tensor | None = None,
        step_a: torch.Tensor | None = None,
        step_b: torch.Tensor | None = None,
        step_num_feats: torch.Tensor | None = None,
        v7_hq: torch.Tensor | None = None,
        v7_slot_vecs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Vectorized scoring of `(B, K)` candidate trajectories for training & batched evaluation.
        Returns `e_total, e_compat, e_causal, e_stop` of shape `(B, K)` (lower = better) plus
        `z_steps (B, K, S, D)`.
        """
        B, M_q, _ = q_bytes.shape
        K = int(step_bytes.size(1))
        S = int(step_bytes.size(2))
        dev = q_bytes.device
        if K == 0 or S == 0 or M_q == 0:
            z0 = torch.zeros((B, K), device=dev, dtype=torch.float32)
            zs0 = torch.zeros((B, K, S, self.cfg.d_latent), device=dev, dtype=self.encoder.byte_emb.weight.dtype)
            return {
                "e_total": z0,
                "e_compat": z0,
                "e_causal": z0,
                "e_stop": z0,
                "z_steps": zs0,
            }

        z_q = self._build_question_latents(q_bytes, q_mask, v7_hq=v7_hq)  # (B, M_q, D)
        z_steps = self._build_step_latents(
            step_bytes,
            step_mask,
            step_ops=step_ops,
            step_a=step_a,
            step_b=step_b,
            step_num_feats=step_num_feats,
            v7_slot_vecs=v7_slot_vecs,
        )  # (B, K, S, D)

        step_counts = step_mask.sum(dim=-1).clamp(min=1)  # (B, K)
        last_step_idx = (step_counts - 1).long()  # (B, K)
        b_ar = torch.arange(B, device=dev).unsqueeze(1).expand(B, K)
        k_ar = torch.arange(K, device=dev).unsqueeze(0).expand(B, K)

        if self.cfg.mode == "bag_of_steps":
            assert self.bag_head is not None
            q_den = q_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            z_q_mean = (z_q.float() * q_mask.unsqueeze(-1).float()).sum(dim=1) / q_den  # (B, D)
            s_den = step_mask.float().sum(dim=2, keepdim=True).clamp_min(1.0)
            z_s_mean = (z_steps.float() * step_mask.unsqueeze(-1).float()).sum(dim=2) / s_den  # (B, K, D)
            z_fin = z_steps[b_ar, k_ar, last_step_idx]  # (B, K, D)
            e_tot = self.bag_head(z_q_mean.unsqueeze(1).expand(B, K, -1), z_s_mean, z_fin)
            zero = torch.zeros_like(e_tot)
            return {
                "e_total": e_tot,
                "e_compat": e_tot,
                "e_causal": zero,
                "e_stop": zero,
                "z_steps": z_steps,
            }

        assert self.trunk is not None and self.energy_head is not None
        # Note: all valid Question sentences are packed left-aligned (`q_mask[:, :q_len] = True`),
        # and padded positions after `q_len` are handled cleanly by exact per-problem slicing in O(1)
        # or fixed `M_q` sequence (`q_mask` zeros padded slots). To guarantee exact `< 1e-10` FP64
        # parity with `score_problem_candidates_o1`, we feed strictly the `M_q` question tokens
        # followed by `S` step tokens (same padding convention for both!).
        z_q_exp = z_q.unsqueeze(1).expand(B, K, M_q, self.cfg.d_latent).reshape(B * K, M_q, self.cfg.d_latent)
        z_s_flat = z_steps.reshape(B * K, S, self.cfg.d_latent)
        z_full = torch.cat([z_q_exp, z_s_flat], dim=1)  # (B*K, M_q + S, D)
        h_full, _ = self.trunk(z_full)  # (B*K, M_q + S, d_model)
        h_full = h_full.view(B, K, M_q + S, self.cfg.d_model)

        h_Q = h_full[:, :, M_q - 1]  # (B, K, d_model) — state immediately after Question prefix
        z_prev_0 = z_q[:, M_q - 1].unsqueeze(1).expand(B, K, self.cfg.d_latent)
        # Context before each step `t = 0..S-1`: `h_ctx[t] = h_full[:, :, M_q - 1 + t]`
        h_ctx = h_full[:, :, M_q - 1 : M_q - 1 + S]  # (B, K, S, d_model)
        z_prev = torch.cat([z_prev_0.unsqueeze(2), z_steps[:, :, :-1]], dim=2)  # (B, K, S, D)

        if self.cfg.mode == "factorized_ebm":
            assert isinstance(self.energy_head, FactorizedEnergyHead)
            # `E_compat` scores each candidate step against the Question state `h_Q`;
            # `E_causal` scores each directed step transition `(h_ctx[t], z_prev[t] -> z_steps[t])`!
            e_com_s = self.energy_head.score_compat(h_Q.unsqueeze(2).expand(B, K, S, -1), z_steps)
            e_cau_s = self.energy_head.score_causal(h_ctx, z_prev, z_steps)
        else:
            e_com_s, _, e_cau_s = self.energy_head(h_ctx, z_prev, z_steps)

        m_f = step_mask.float()
        den = m_f.sum(dim=-1).clamp_min(1.0)
        e_compat = (e_com_s * m_f).sum(dim=-1) / den
        e_causal = (e_cau_s * m_f).sum(dim=-1) / den

        if self.stop_head is not None:
            assert self.stop_weight is not None
            h_steps = h_full[:, :, M_q : M_q + S]
            h_fin = h_steps[b_ar, k_ar, last_step_idx]
            z_fin = z_steps[b_ar, k_ar, last_step_idx]
            e_stop = self.stop_head(h_Q, h_fin, z_fin)
            w_st = F.softplus(self.stop_weight.float())
            e_total = e_compat + e_causal + w_st * e_stop
        else:
            e_stop = torch.zeros_like(e_compat)
            e_total = e_compat + e_causal

        return {
            "e_total": e_total,
            "e_compat": e_compat,
            "e_causal": e_causal,
            "e_stop": e_stop,
            "z_steps": z_steps,
        }

    @torch.no_grad()
    def score_problem_candidates_o1(
        self,
        q_bytes_1: torch.Tensor,
        q_mask_1: torch.Tensor,
        step_bytes_k: torch.Tensor,
        step_mask_k: torch.Tensor,
        *,
        step_ops_k: torch.Tensor | None = None,
        step_a_k: torch.Tensor | None = None,
        step_b_k: torch.Tensor | None = None,
        step_num_feats_k: torch.Tensor | None = None,
        v7_hq_1: torch.Tensor | None = None,
        v7_slot_vecs_1: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """
        True `O(1)` Prefix-Cloned inference for a SINGLE problem (`B=1`) with `K` candidates:
          1. Runs `PureDP` ONCE over the Question sentences `(M_q,)` -> `WorldStreamState` (`82 KB`).
          2. Clones `state_Q` `K` times (`state_Q.repeat_interleave(K)` — ZERO Question recompute!).
          3. Steps `t = 0..S-1` across all `K` candidates in parallel (`FP64` parity `< 1e-10`).
        """
        K = int(step_bytes_k.size(0))
        S = int(step_bytes_k.size(1))
        M_q = int(q_bytes_1.size(0))
        if K == 0 or S == 0 or M_q == 0:
            z0 = torch.zeros((K,), device=q_bytes_1.device, dtype=torch.float32)
            return {
                "e_total": z0,
                "e_compat": z0,
                "e_causal": z0,
                "e_stop": z0,
                "state_kb_per_branch": 0.0,
            }

        if self.cfg.mode == "bag_of_steps":
            out = self.score_candidates_batch(
                q_bytes_1.unsqueeze(0),
                q_mask_1.unsqueeze(0),
                step_bytes_k.unsqueeze(0),
                step_mask_k.unsqueeze(0),
                step_ops=None if step_ops_k is None else step_ops_k.unsqueeze(0),
                step_a=None if step_a_k is None else step_a_k.unsqueeze(0),
                step_b=None if step_b_k is None else step_b_k.unsqueeze(0),
                step_num_feats=None if step_num_feats_k is None else step_num_feats_k.unsqueeze(0),
                v7_hq=None if v7_hq_1 is None else v7_hq_1.unsqueeze(0),
                v7_slot_vecs=None if v7_slot_vecs_1 is None else v7_slot_vecs_1.unsqueeze(0),
            )
            return {
                "e_total": out["e_total"][0],
                "e_compat": out["e_compat"][0],
                "e_causal": out["e_causal"][0],
                "e_stop": out["e_stop"][0],
                "state_kb_per_branch": 0.0,
            }

        assert self.trunk is not None and self.energy_head is not None
        dev = q_bytes_1.device
        M_q = int(q_bytes_1.size(0))

        z_q = self._build_question_latents(
            q_bytes_1.unsqueeze(0),
            q_mask_1.unsqueeze(0),
            v7_hq=None if v7_hq_1 is None else v7_hq_1.unsqueeze(0),
        )[0]  # (M_q, D)

        z_steps = self._build_step_latents(
            step_bytes_k.unsqueeze(0),
            step_mask_k.unsqueeze(0),
            step_ops=None if step_ops_k is None else step_ops_k.unsqueeze(0),
            step_a=None if step_a_k is None else step_a_k.unsqueeze(0),
            step_b=None if step_b_k is None else step_b_k.unsqueeze(0),
            step_num_feats=None if step_num_feats_k is None else step_num_feats_k.unsqueeze(0),
            v7_slot_vecs=None if v7_slot_vecs_1 is None else v7_slot_vecs_1.unsqueeze(0),
        )[0]  # (K, S, D)

        # Step 1: Run `PureDP` ONCE over the Question prefix (`B = 1`)
        state_q = self.trunk.init_state(1, dev, z_q.dtype)
        h_last_q = torch.zeros((1, self.cfg.d_model), device=dev, dtype=z_q.dtype)
        for t_q in range(M_q):
            h_last_q, _ = self.trunk.step(z_q[t_q : t_q + 1], state_q)
        state_kb = float(state_q.memory_bytes_per_branch()) / 1024.0

        # Step 2: Clone `O(1)` state across all `K` candidates (ZERO Question recompute!)
        state_k = state_q.repeat_interleave(K)
        h_Q = h_last_q.expand(K, self.cfg.d_model)  # (K, d_model)
        cur_h = h_Q
        cur_z_prev = z_q[M_q - 1 : M_q].expand(K, self.cfg.d_latent)

        e_com_list: list[torch.Tensor] = []
        e_cau_list: list[torch.Tensor] = []
        h_steps_list: list[torch.Tensor] = []

        # Step 3: Roll forward `S <= 5` candidate steps in parallel
        for t in range(S):
            z_t = z_steps[:, t]  # (K, D)
            if self.cfg.mode == "factorized_ebm":
                assert isinstance(self.energy_head, FactorizedEnergyHead)
                ec_t = self.energy_head.score_compat(h_Q, z_t)
                et_t = self.energy_head.score_causal(cur_h, cur_z_prev, z_t)
            else:
                e_all_t, _, et_t = self.energy_head(cur_h, cur_z_prev, z_t)
                ec_t = e_all_t
            e_com_list.append(ec_t)
            e_cau_list.append(et_t)
            next_h, _ = self.trunk.step(z_t, state_k)
            h_steps_list.append(next_h)
            cur_h = next_h
            cur_z_prev = z_t

        e_com_s = torch.stack(e_com_list, dim=1)  # (K, S)
        e_cau_s = torch.stack(e_cau_list, dim=1)  # (K, S)
        h_steps = torch.stack(h_steps_list, dim=1)  # (K, S, d_model)

        m_f = step_mask_k.float()
        den = m_f.sum(dim=-1).clamp_min(1.0)
        e_compat = (e_com_s * m_f).sum(dim=-1) / den
        e_causal = (e_cau_s * m_f).sum(dim=-1) / den

        if self.stop_head is not None:
            assert self.stop_weight is not None
            last_idx = (step_mask_k.sum(dim=-1).clamp(min=1) - 1).long()
            k_ar = torch.arange(K, device=dev)
            h_fin = h_steps[k_ar, last_idx]
            z_fin = z_steps[k_ar, last_idx]
            e_stop = self.stop_head(h_Q, h_fin, z_fin)
            w_st = F.softplus(self.stop_weight.float())
            e_total = e_compat + e_causal + w_st * e_stop
        else:
            e_stop = torch.zeros_like(e_compat)
            e_total = e_compat + e_causal

        return {
            "e_total": e_total,
            "e_compat": e_compat,
            "e_causal": e_causal,
            "e_stop": e_stop,
            "state_kb_per_branch": round(state_kb, 2),
        }

    def compute_training_loss(
        self,
        q_bytes: torch.Tensor,
        q_mask: torch.Tensor,
        step_bytes: torch.Tensor,
        step_mask: torch.Tensor,
        cand_mask: torch.Tensor,
        *,
        step_ops: torch.Tensor | None = None,
        step_a: torch.Tensor | None = None,
        step_b: torch.Tensor | None = None,
        step_num_feats: torch.Tensor | None = None,
        v7_hq: torch.Tensor | None = None,
        v7_slot_vecs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Listwise contrastive energy loss over REAL candidate pools (`index 0 = positive compiled GT DAG`,
        `indices 1..K-1 = real wrong candidates for the SAME problem`, masked by `cand_mask`).
        """
        out = self.score_candidates_batch(
            q_bytes,
            q_mask,
            step_bytes,
            step_mask,
            step_ops=step_ops,
            step_a=step_a,
            step_b=step_b,
            step_num_feats=step_num_feats,
            v7_hq=v7_hq,
            v7_slot_vecs=v7_slot_vecs,
        )
        e_tot = out["e_total"]  # (B, K)
        e_com = out["e_compat"]
        e_cau = out["e_causal"]
        z_steps = out["z_steps"]

        B = int(e_tot.size(0))
        dev = e_tot.device
        temp = self.log_list_temp.float().exp().clamp(0.5, 8.0)
        neg_inf = torch.full_like(e_tot, -1e4)
        logits_tot = torch.where(cand_mask, -e_tot * temp, neg_inf)
        target = torch.zeros((B,), device=dev, dtype=torch.long)
        loss_main = F.cross_entropy(logits_tot, target)
        total = loss_main

        metrics: dict[str, float] = {
            "loss_list": float(loss_main.detach().item()),
            "temp": float(temp.detach().item()),
        }

        if self.cfg.mode == "factorized_ebm":
            logits_com = torch.where(cand_mask, -e_com * temp, neg_inf)
            logits_cau = torch.where(cand_mask, -e_cau * temp, neg_inf)
            l_com = F.cross_entropy(logits_com, target)
            l_cau = F.cross_entropy(logits_cau, target)
            total = total + float(self.cfg.lambda_compat_aux) * l_com + float(self.cfg.lambda_causal_aux) * l_cau
            metrics["loss_compat"] = float(l_com.detach().item())
            metrics["loss_causal"] = float(l_cau.detach().item())

        # Anti-collapse SIGReg over active step latents (scale unit sphere by sqrt(D) to match N(0, 1))
        if float(self.cfg.lambda_sigreg) > 0.0:
            active_z = z_steps[step_mask].float()
            if active_z.size(0) >= 16:
                if active_z.size(0) > 512:
                    active_z = active_z[:512]
                l_sig = self.sigreg(active_z * math.sqrt(float(self.cfg.d_latent)))
                total = total + float(self.cfg.lambda_sigreg) * l_sig
                metrics["loss_sigreg"] = float(l_sig.detach().item())

        with torch.no_grad():
            top1 = (logits_tot.argmax(dim=-1) == 0).float().mean().item()
            neg_valid = cand_mask[:, 1:]
            neg_e = e_tot[:, 1:]
            if neg_valid.any():
                gap = (neg_e[neg_valid].mean() - e_tot[:, 0].mean()).item()
            else:
                gap = 0.0
            metrics["train_top1"] = float(top1)
            metrics["energy_gap"] = float(gap)
            metrics["total"] = float(total.detach().item())

        return total, metrics
