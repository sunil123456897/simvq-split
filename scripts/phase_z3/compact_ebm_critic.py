"""
Phase Z3-v2 (`Calcite-Hybrid v2`) - Compact `~0.37M` Step-Supervised `PureDP + Factorized EBM`
Trajectory Critic (`scripts/phase_z3/compact_ebm_critic.py`).

Born directly from the Stop-Crane root-cause diagnosis of Phase Z3-v1 (`5.3M` random-init byte CNN
memorized `4,446` training problems to `trTop1 = 81.2%` while getting `Pure BD = 6.5%` due to
`~260` params per supervision bit):
  1. `Via Negativa` (`14x` parameter reduction -> `~0.37M` params, `Dropout(0.30)`, `5.5 KB` BF16
     `O(1)` `WorldStreamState`): removes the random-init byte CNN and grounds every operand directly
     in frozen pretrained `Calcite v7 2-bit LUT` representations `(h_q, h_num[i], h_post[i])` plus
     25 dense scale-invariant geometric/dimensional features (cosines, op one-hot, `$`/`%`/const
     flags, continuous numeric scale/sign/integer features - ZERO `re`/`ast`, ZERO hand-crafted
     word lists, ZERO `slot_coverage` or `step_count` shortcuts!).
  2. Compositional `PureDP` intermediate node propagation: when step `t` references an intermediate
     result `r < t`, it gathers the freshly computed causal latent of step `r`!
  3. Dense Step-Level Causal Supervision (`L_step`): at EVERY step `t` of the ground-truth DAG,
     contrasts the true operation `(op*, a*, b*)` against counterfactual wrong operations
     (`op' != op*`, swapped non-commutative operands, wrong operand pairs) at the exact same prefix,
     boosting supervision density `~4.5x` (`~65x` better bits-per-parameter ratio).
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
from scripts.phase_z.ewm_core import CalciteEWMConfig, LatentWorldTrunk
from scripts.phase_z2.ewm_v2_core import (
    CalciteEWMv2Config,
    FactorizedEnergyHead,
    SingleScalarEnergyHead,
)
from scripts.phase_z3.hybrid_critic_core import StopAnswerEnergyHead


N_COMPACT_STEP_FEATS = 25


@dataclass
class CompactEBMCriticConfig:
    mode: Literal["bag_of_steps", "single_ebm", "factorized_ebm"] = "factorized_ebm"
    use_step_supervision: bool = True
    use_stop_head: bool = True

    v7_d_model: int = 448
    d_latent: int = 64
    d_model: int = 64
    n_layers: int = 2
    mem_heads: int = 2
    mem_dim: int = 16
    n_h: int = 4
    d_ff: int = 128
    alpha_rank: int = 8
    out_gate_rank: int = 8
    dp_block_size: int = 8

    energy_hidden: int = 96
    energy_cap: float = 16.0
    dropout: float = 0.30
    lambda_step_sup: float = 1.0
    lambda_compat_aux: float = 0.20
    lambda_causal_aux: float = 0.20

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
            enc_dim=64,
            n_pool_queries=4,
            energy_hidden=int(self.energy_hidden),
            energy_cap=float(self.energy_cap),
            use_fast_kernels=False,
        )

    def to_trunk_cfg(self) -> CalciteEWMConfig:
        return self.to_ewm_v2_cfg().to_trunk_cfg()


class CompactBagHead(nn.Module):
    """Order-blind compact control (`C1`): NO `PureDP`, NO `E_causal`."""

    def __init__(self, d_latent: int, hidden: int, cap: float, dropout: float = 0.30):
        super().__init__()
        self.cap = float(cap)
        self.scale = math.sqrt(float(d_latent))
        self.net = nn.Sequential(
            nn.Linear(d_latent * 5, hidden),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, z_q: torch.Tensor, z_mean: torch.Tensor, z_fin: torch.Tensor) -> torch.Tensor:
        q = F.normalize(z_q.float(), p=2, dim=-1, eps=1e-6) * self.scale
        m = F.normalize(z_mean.float(), p=2, dim=-1, eps=1e-6) * self.scale
        f = F.normalize(z_fin.float(), p=2, dim=-1, eps=1e-6) * self.scale
        feats = torch.cat([q, m, f, q * m, (q - f).abs()], dim=-1).to(dtype=self.net[0].weight.dtype)
        raw = self.net(feats).squeeze(-1).float()
        return self.cap * torch.tanh(raw / self.cap)


class CompactTrajectoryEBM(nn.Module):
    """
    Compact (`~0.37M` trainable params, `5.5 KB` BF16 `O(1)` state) `Calcite v7`-grounded
    `PureDP + Factorized EBM` trajectory critic with dense step-level supervision (`L_step`).
    Pure dense tensors (`0` `re`/`ast` imports, `0` access to `e_cram`).
    """

    def __init__(self, cfg: CompactEBMCriticConfig):
        super().__init__()
        self.cfg = cfg
        d_v7 = int(cfg.v7_d_model)
        d_z = int(cfg.d_latent)
        drop = float(cfg.dropout)

        # Compact bottleneck projections from frozen `Calcite v7` representations
        self.q_norm = V5RMSNorm(d_v7)
        self.q_proj = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(d_v7, d_z, bias=False),
        )
        self.slot_norm = V5RMSNorm(d_v7 * 2)
        self.slot_proj = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(d_v7 * 2, d_z, bias=False),
        )
        self.feat_proj = nn.Sequential(
            nn.Linear(N_COMPACT_STEP_FEATS, d_z),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_z, d_z),
        )
        # Compositional DAG step encoder: `(e_a, e_b, e_a - e_b, e_a * e_b, feat_emb) -> z_step`
        self.step_enc = nn.Sequential(
            nn.Linear(d_z * 5, d_z * 2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_z * 2, d_z),
        )
        self.step_out_norm = V5RMSNorm(d_z)
        self.inv_sqrt_z = math.sqrt(float(d_z))

        v2_cfg = cfg.to_ewm_v2_cfg()
        if cfg.mode == "bag_of_steps":
            self.trunk = None
            self.energy_head = None
            self.stop_head = None
            self.bag_head = CompactBagHead(d_z, cfg.energy_hidden, cfg.energy_cap, dropout=drop)
        else:
            self.bag_head = None
            self.trunk = LatentWorldTrunk(cfg.to_trunk_cfg())
            self.trunk.set_fast_kernels(False)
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
                    cfg.d_model, d_z, cfg.energy_hidden, cfg.energy_cap, dropout=drop
                )
                if cfg.use_stop_head
                else None
            )

        self.log_temp = nn.Parameter(torch.tensor(math.log(2.0)))
        self.stop_weight: nn.Parameter | None = (
            nn.Parameter(torch.tensor(0.35))
            if (cfg.mode != "bag_of_steps" and cfg.use_stop_head)
            else None
        )

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def state_kb_per_branch(self, dtype_bytes: int = 2) -> float:
        if self.trunk is None:
            return 0.0
        return round(float(self.trunk.compute_state_bytes(dtype_bytes=dtype_bytes)) / 1024.0, 2)

    def _project_problem_context(
        self,
        v7_hq: torch.Tensor,
        v7_slot_vecs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project frozen `Calcite v7` `(h_q, [h_num, h_post])` -> unit `(z_q (B, D), sl_emb (B, N_sl, D))`."""
        w_dt = self.q_proj[1].weight.dtype
        z_q = F.normalize(
            self.q_proj(fast_rms_norm(v7_hq.to(dtype=w_dt), self.q_norm)).float(),
            p=2,
            dim=-1,
            eps=1e-6,
        ).to(dtype=w_dt)
        sl_emb = F.normalize(
            self.slot_proj(fast_rms_norm(v7_slot_vecs.to(dtype=w_dt), self.slot_norm)).float(),
            p=2,
            dim=-1,
            eps=1e-6,
        ).to(dtype=w_dt)
        return z_q, sl_emb

    def _encode_single_step_from_bank(
        self,
        node_bank: torch.Tensor,
        idx_a: torch.Tensor,
        idx_b: torch.Tensor,
        step_feats: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode step `(...,)` given `node_bank (..., N_nodes, D)` and operand indices `(...,)`.
        """
        D = int(node_bank.size(-1))
        w_dt = self.step_enc[0].weight.dtype
        ea = torch.gather(node_bank, -2, idx_a.unsqueeze(-1).unsqueeze(-1).expand(*idx_a.shape, 1, D)).squeeze(-2)
        eb = torch.gather(node_bank, -2, idx_b.unsqueeze(-1).unsqueeze(-1).expand(*idx_b.shape, 1, D)).squeeze(-2)
        ef = self.feat_proj(step_feats.to(dtype=w_dt))
        eas = ea.float() * self.inv_sqrt_z
        ebs = eb.float() * self.inv_sqrt_z
        cat_in = torch.cat([eas, ebs, eas - ebs, eas * ebs, ef.float()], dim=-1).to(dtype=w_dt)
        z_raw = fast_rms_norm(self.step_enc(cat_in), self.step_out_norm)
        return F.normalize(z_raw.float(), p=2, dim=-1, eps=1e-6).to(dtype=w_dt)

    def _build_dag_step_latents(
        self,
        sl_emb: torch.Tensor,
        step_a: torch.Tensor,
        step_b: torch.Tensor,
        step_feats: torch.Tensor,
        step_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compositional DAG propagation over `S` steps (`B, K, S, D`).
        Returns `(z_steps (B, K, S, D), final_node_bank (B, K, N_sl + S, D))`.
        """
        B, N_sl, D = sl_emb.shape
        K, S = int(step_a.size(1)), int(step_a.size(2))
        node_bank = sl_emb.unsqueeze(1).expand(B, K, N_sl, D)
        out_steps: list[torch.Tensor] = []

        for t in range(S):
            max_i = max(0, N_sl + t - 1)
            ia = step_a[:, :, t].clamp(min=0, max=max_i)
            ib = step_b[:, :, t].clamp(min=0, max=max_i)
            z_t = self._encode_single_step_from_bank(node_bank, ia, ib, step_feats[:, :, t])
            z_t = torch.where(step_mask[:, :, t].unsqueeze(-1), z_t, torch.zeros_like(z_t))
            out_steps.append(z_t)
            node_bank = torch.cat([node_bank, z_t.unsqueeze(2)], dim=2)

        return torch.stack(out_steps, dim=2), node_bank

    def score_candidates_batch(
        self,
        v7_hq: torch.Tensor,
        v7_slot_vecs: torch.Tensor,
        step_a: torch.Tensor,
        step_b: torch.Tensor,
        step_feats: torch.Tensor,
        step_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Vectorized scoring of `(B, K)` candidate DAGs (exact `< 1e-10` FP64 parity with O(1) mode)."""
        B, K, S = step_a.shape
        dev = v7_hq.device
        z_q, sl_emb = self._project_problem_context(v7_hq, v7_slot_vecs)
        if K == 0 or S == 0:
            z0 = torch.zeros((B, K), device=dev, dtype=torch.float32)
            zs0 = torch.zeros((B, K, S, self.cfg.d_latent), device=dev, dtype=z_q.dtype)
            nb0 = sl_emb.unsqueeze(1).expand(B, K, sl_emb.size(1), self.cfg.d_latent)
            return {
                "e_total": z0,
                "e_compat": z0,
                "e_causal": z0,
                "e_stop": z0,
                "z_q": z_q,
                "z_steps": zs0,
                "node_bank": nb0,
            }
        z_steps, node_bank = self._build_dag_step_latents(sl_emb, step_a, step_b, step_feats, step_mask)

        step_counts = step_mask.sum(dim=-1).clamp(min=1)
        last_idx = (step_counts - 1).long()
        b_ar = torch.arange(B, device=dev).unsqueeze(1).expand(B, K)
        k_ar = torch.arange(K, device=dev).unsqueeze(0).expand(B, K)

        if self.cfg.mode == "bag_of_steps":
            assert self.bag_head is not None
            m_f = step_mask.float()
            z_mean = (z_steps.float() * m_f.unsqueeze(-1)).sum(dim=2) / m_f.sum(dim=2, keepdim=True).clamp_min(1.0)
            z_fin = z_steps[b_ar, k_ar, last_idx]
            e_tot = self.bag_head(z_q.unsqueeze(1).expand(B, K, -1), z_mean, z_fin)
            zero = torch.zeros_like(e_tot)
            return {
                "e_total": e_tot,
                "e_compat": e_tot,
                "e_causal": zero,
                "e_stop": zero,
                "z_q": z_q,
                "z_steps": z_steps,
                "node_bank": node_bank,
            }

        assert self.trunk is not None and self.energy_head is not None
        # Prefix = single Question latent `z_q (B*K, 1, D)` followed by `S` DAG steps
        z_q_exp = z_q.unsqueeze(1).expand(B, K, self.cfg.d_latent).reshape(B * K, 1, self.cfg.d_latent)
        z_full = torch.cat([z_q_exp, z_steps.reshape(B * K, S, self.cfg.d_latent)], dim=1)  # (B*K, 1 + S, D)
        h_full, _ = self.trunk(z_full)
        h_full = h_full.view(B, K, 1 + S, self.cfg.d_model)

        h_Q = h_full[:, :, 0]  # (B, K, d_model)
        h_ctx = h_full[:, :, :S]  # (B, K, S, d_model)
        z_prev = torch.cat([z_q.unsqueeze(1).unsqueeze(2).expand(B, K, 1, -1), z_steps[:, :, :-1]], dim=2)

        if self.cfg.mode == "factorized_ebm":
            assert isinstance(self.energy_head, FactorizedEnergyHead)
            e_com_s = self.energy_head.score_compat(h_Q.unsqueeze(2).expand(B, K, S, -1), z_steps)
            e_cau_s = self.energy_head.score_causal(h_ctx, z_prev, z_steps)
        else:
            e_all_s, _, e_cau_s = self.energy_head(h_ctx, z_prev, z_steps)
            e_com_s = e_all_s

        m_f = step_mask.float()
        den = m_f.sum(dim=-1).clamp_min(1.0)
        e_compat = (e_com_s * m_f).sum(dim=-1) / den
        e_causal = (e_cau_s * m_f).sum(dim=-1) / den

        if self.stop_head is not None:
            assert self.stop_weight is not None
            h_steps = h_full[:, :, 1 : 1 + S]
            h_fin = h_steps[b_ar, k_ar, last_idx]
            z_fin = z_steps[b_ar, k_ar, last_idx]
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
            "h_full": h_full,
            "z_q": z_q,
            "z_steps": z_steps,
            "node_bank": node_bank,
        }

    @torch.no_grad()
    def score_problem_candidates_o1(
        self,
        v7_hq_1: torch.Tensor,
        v7_slot_vecs_1: torch.Tensor,
        step_a_k: torch.Tensor,
        step_b_k: torch.Tensor,
        step_feats_k: torch.Tensor,
        step_mask_k: torch.Tensor,
    ) -> dict[str, Any]:
        """True `O(1)` prefix-cloned single-problem inference (`FP64` parity `< 1e-10`)."""
        K = int(step_a_k.size(0))
        S = int(step_a_k.size(1))
        if K == 0 or S == 0:
            z0 = torch.zeros((K,), device=v7_hq_1.device, dtype=torch.float32)
            return {"e_total": z0, "e_compat": z0, "e_causal": z0, "e_stop": z0, "state_kb_per_branch": 0.0}

        if self.cfg.mode == "bag_of_steps":
            out = self.score_candidates_batch(
                v7_hq_1.unsqueeze(0),
                v7_slot_vecs_1.unsqueeze(0),
                step_a_k.unsqueeze(0),
                step_b_k.unsqueeze(0),
                step_feats_k.unsqueeze(0),
                step_mask_k.unsqueeze(0),
            )
            return {
                "e_total": out["e_total"][0],
                "e_compat": out["e_compat"][0],
                "e_causal": out["e_causal"][0],
                "e_stop": out["e_stop"][0],
                "state_kb_per_branch": 0.0,
            }

        assert self.trunk is not None and self.energy_head is not None
        dev = v7_hq_1.device
        z_q, sl_emb = self._project_problem_context(v7_hq_1.unsqueeze(0), v7_slot_vecs_1.unsqueeze(0))
        z_steps, _ = self._build_dag_step_latents(
            sl_emb,
            step_a_k.unsqueeze(0),
            step_b_k.unsqueeze(0),
            step_feats_k.unsqueeze(0),
            step_mask_k.unsqueeze(0),
        )
        z_steps = z_steps[0]  # (K, S, D)

        # Step 1: Run `PureDP` ONCE over the Question prefix (`B = 1`)
        state_q = self.trunk.init_state(1, dev, z_q.dtype)
        h_q_1, _ = self.trunk.step(z_q, state_q)
        state_kb = float(state_q.memory_bytes_per_branch()) / 1024.0

        # Step 2: Clone `O(1)` state across all `K` candidates
        state_k = state_q.repeat_interleave(K)
        h_Q = h_q_1.expand(K, self.cfg.d_model)
        cur_h = h_Q
        cur_z_prev = z_q.expand(K, self.cfg.d_latent)

        e_com_list: list[torch.Tensor] = []
        e_cau_list: list[torch.Tensor] = []
        h_steps_list: list[torch.Tensor] = []
        for t in range(S):
            z_t = z_steps[:, t]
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

        e_com_s = torch.stack(e_com_list, dim=1)
        e_cau_s = torch.stack(e_cau_list, dim=1)
        h_steps = torch.stack(h_steps_list, dim=1)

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
        v7_hq: torch.Tensor,
        v7_slot_vecs: torch.Tensor,
        step_a: torch.Tensor,
        step_b: torch.Tensor,
        step_feats: torch.Tensor,
        step_mask: torch.Tensor,
        cand_mask: torch.Tensor,
        *,
        cf_a: torch.Tensor | None = None,
        cf_b: torch.Tensor | None = None,
        cf_feats: torch.Tensor | None = None,
        cf_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Joint Trajectory Listwise InfoNCE + Dense Step-Level Counterfactual Supervision (`L_step`).
        - Trajectory level: index `0` = positive DAG, indices `1..K-1` = length-balanced wrong DAGs.
        - Step level (`cf_*` shape `(B, S, M_cf)`): at every active step `t` of positive DAG `0`,
          contrasts the true step `(step_a[:, 0, t], step_b[:, 0, t], step_feats[:, 0, t])` against
          `M_cf` counterfactual wrong operations (`op' != op*`, swapped `-`/`/`, wrong operands) at
          the EXACT SAME `PureDP` prefix `(h_ctx[:, 0, t], z_prev[:, 0, t])`!
        """
        out = self.score_candidates_batch(
            v7_hq, v7_slot_vecs, step_a, step_b, step_feats, step_mask
        )
        e_tot = out["e_total"]
        e_com = out["e_compat"]
        e_cau = out["e_causal"]

        B = int(e_tot.size(0))
        dev = e_tot.device
        temp = self.log_temp.float().exp().clamp(0.5, 8.0)
        neg_inf = torch.full_like(e_tot, -1e4)
        logits_tot = torch.where(cand_mask, -e_tot * temp, neg_inf)
        target = torch.zeros((B,), device=dev, dtype=torch.long)
        l_traj = F.cross_entropy(logits_tot, target)
        total = l_traj
        metrics: dict[str, float] = {"loss_traj": float(l_traj.detach().item())}

        if self.cfg.mode == "factorized_ebm":
            l_com = F.cross_entropy(torch.where(cand_mask, -e_com * temp, neg_inf), target)
            l_cau = F.cross_entropy(torch.where(cand_mask, -e_cau * temp, neg_inf), target)
            total = total + float(self.cfg.lambda_compat_aux) * l_com + float(self.cfg.lambda_causal_aux) * l_cau
            metrics["loss_compat"] = float(l_com.detach().item())
            metrics["loss_causal"] = float(l_cau.detach().item())

        # Dense step-level counterfactual supervision (`C4`)
        if (
            self.cfg.use_step_supervision
            and self.cfg.mode != "bag_of_steps"
            and cf_a is not None
            and cf_b is not None
            and cf_feats is not None
            and cf_mask is not None
        ):
            assert self.energy_head is not None
            h_full = out["h_full"]  # (B, K, 1 + S, d_model)
            z_q = out["z_q"]  # (B, D)
            z_steps_pos = out["z_steps"][:, 0]  # (B, S, D)
            bank_pos = out["node_bank"][:, 0]  # (B, N_sl + S, D)
            pos_mask = step_mask[:, 0]  # (B, S)

            S = int(z_steps_pos.size(1))
            M_cf = int(cf_a.size(2))
            N_sl = int(v7_slot_vecs.size(1))
            h_Q_pos = h_full[:, 0, 0]  # (B, d_model)
            h_ctx_pos = h_full[:, 0, :S]  # (B, S, d_model)
            z_prev_pos = torch.cat([z_q.unsqueeze(1), z_steps_pos[:, :-1]], dim=1)  # (B, S, D)

            step_loss_sum = torch.zeros((), device=dev, dtype=torch.float32)
            step_acc_num = 0.0
            step_acc_den = 0.0

            for t in range(S):
                active_b = pos_mask[:, t] & cf_mask[:, t].any(dim=-1)
                if not active_b.any():
                    continue
                bank_t = bank_pos[active_b, : N_sl + t]  # (Ba, N_sl + t, D)
                Ba = int(bank_t.size(0))
                max_i = max(0, N_sl + t - 1)
                ia = cf_a[active_b, t].clamp(min=0, max=max_i)  # (Ba, M_cf)
                ib = cf_b[active_b, t].clamp(min=0, max=max_i)
                z_cf = self._encode_single_step_from_bank(
                    bank_t.unsqueeze(1).expand(Ba, M_cf, N_sl + t, -1),
                    ia,
                    ib,
                    cf_feats[active_b, t],
                )  # (Ba, M_cf, D)
                z_all = torch.cat([z_steps_pos[active_b, t : t + 1], z_cf], dim=1)  # (Ba, 1 + M_cf, D)
                m_all = torch.cat(
                    [torch.ones((Ba, 1), device=dev, dtype=torch.bool), cf_mask[active_b, t]], dim=1
                )

                hq_t = h_Q_pos[active_b].unsqueeze(1).expand(Ba, 1 + M_cf, -1)
                hc_t = h_ctx_pos[active_b, t].unsqueeze(1).expand(Ba, 1 + M_cf, -1)
                zp_t = z_prev_pos[active_b, t].unsqueeze(1).expand(Ba, 1 + M_cf, -1)

                if self.cfg.mode == "factorized_ebm":
                    assert isinstance(self.energy_head, FactorizedEnergyHead)
                    e_s = self.energy_head.score_compat(hq_t, z_all) + self.energy_head.score_causal(hc_t, zp_t, z_all)
                else:
                    e_s, _, _ = self.energy_head(hc_t, zp_t, z_all)

                lg_s = torch.where(m_all, -e_s * temp, torch.full_like(e_s, -1e4))
                tgt_s = torch.zeros((Ba,), device=dev, dtype=torch.long)
                # Weight uniformly per active `(b, t)` step (avoid upweighting rare deep steps `Ba=1` by 32x!)
                step_loss_sum = step_loss_sum + F.cross_entropy(lg_s, tgt_s, reduction="sum")
                step_acc_den += float(Ba)
                with torch.no_grad():
                    step_acc_num += float((lg_s.argmax(dim=-1) == 0).float().sum().item())

            if step_acc_den > 0.0:
                l_step = step_loss_sum / step_acc_den
                total = total + float(self.cfg.lambda_step_sup) * l_step
                metrics["loss_step"] = float(l_step.detach().item())
                metrics["step_top1"] = step_acc_num / step_acc_den

        with torch.no_grad():
            metrics["train_top1"] = float((logits_tot.argmax(dim=-1) == 0).float().mean().item())
            metrics["total"] = float(total.detach().item())

        return total, metrics
