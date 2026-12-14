"""
Phase Z (`Calcite-EWM`) — Pure-Latent Energy World Model (`scripts/phase_z/ewm_core.py`).

Zero-byte, zero-tokenizer latent world model built directly on `Calcite v7`'s `O(1)`
`GatedDeltaProductLayer` + `BlockAttnRes` + `SwiGLU` primitives (`0`-byte diff in `calcite_v7/`):

1. `LatentWorldTrunk`: causal `PureDP` (`n_h=4`, KDA channel-wise decay) + `BlockAttnRes`
   operating purely on dense unit-normalized sentence/step latents `z_t in R^{d_latent}`.
   - Exact `FP64` batch == step parity (`< 1e-10`).
   - Cloneable `O(1)` state (`WorldStreamState`, ~175 KB per branch) for instant parallel
     branching (`K = 1..32` latent thought rollouts on GPU without KV-cache explosion).
   - Emits free detached per-step residual surprise `u_t` from `PureDP` matrix updates.

2. `LatentFlowHead` (System-1 multi-modal hypothesis generator):
   - Conditional Rectified Flow (`v_theta(z_tau, tau, h_t)`) with AdaLN/FiLM conditioning.
   - Solves the "blurry mean" collapse of deterministic MSE predictors in continuous space.
   - Guarantees generated rollouts stay on the live sentence-latent manifold.

3. `LatentEnergyHead` (System-2 asymmetric energy critic in the spirit of `UEBR` + LeCun JEPA):
   - Evaluates asymmetric transition energy `E_phi(h_ctx, z_prev, z_cand) in (-cap, +cap)`.
   - Explicitly non-symmetric in `(z_prev, z_cand)` so temporal arrow violations and causal
     swaps receive distinct energies even when cosine similarity is identical.
   - Trained with either:
     * `naive_ebm`: easy cross-document in-batch negatives (falsifiable thematic filter), or
     * `hard_ebm`: 4-class hard negatives (top-K in-batch semantic hard, same-doc temporal
       violations [repeat/past/skip], midpoint manifold-blur, and generator Contrastive
       Divergence samples with `cos < 0.94` anti-collapse guard) + `SIGReg(RMSNorm(h_ctx))`.

4. Test-Time Compute (`O(1)` Latent Planning & Certification):
   - `plan_latent_bridge_beam`: goal-directed `H`-step latent planning (`z_{1..t} -> z_{t+H}`)
     by cloning `O(1)` `WorldStreamState` across `K` parallel branches, rolling out Flow
     hypotheses, scoring additive trajectory + terminal goal energy, and optional
     Trust-Region Flow-noise (`eps`) latent refinement vs unconstrained free-`z` refinement.
   - `score_trajectory_energy`: step-wise energy profile, error localization (`argmax_t E_t`),
     and certification score (`-max_t E_t`, `-mean_t E_t`) for selective accuracy / AUROC.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm
from calcite_v7.delta_product import DeltaProductStreamState, GatedDeltaProductLayer
from calcite_v7.recurrent import BlockAttnRes, fast_rms_norm
from scripts.phase_y.jepa_v7 import SIGRegLoss
from simvq_split.baselines import SwiGLU


VALID_EWM_MODES: tuple[str, ...] = (
    "det_mse",
    "flow_jepa",
    "naive_ebm",
    "hard_ebm",
    "hard_ebm_no_cd",
    "hard_ebm_detached_trunk",
)


@dataclass
class CalciteEWMConfig:
    d_latent: int = 768
    d_model: int = 384
    n_layers: int = 6
    mem_heads: int = 6
    mem_dim: int = 32
    n_h: int = 4
    d_ff: int = 1024
    alpha_rank: int = 24
    out_gate_rank: int = 24
    dp_block_size: int = 8
    flow_hidden: int = 512
    flow_steps: int = 6
    energy_hidden: int = 512
    energy_cap: float = 16.0
    mode: str = "hard_ebm"
    n_negatives: int = 24
    energy_margin: float = 1.0
    energy_tau: float = 1.0
    energy_l2_reg: float = 1e-3
    lambda_energy: float = 1.0
    lambda_flow: float = 1.0
    lambda_sigreg: float = 0.05
    cd_cos_guard: float = 0.94
    cd_flow_steps: int = 2
    use_fast_kernels: bool = True

    def __post_init__(self) -> None:
        if self.mode not in VALID_EWM_MODES:
            raise ValueError(f"Unknown CalciteEWMConfig.mode={self.mode!r}; expected {VALID_EWM_MODES}")


@dataclass
class WorldStreamState:
    """O(1)-RAM recurrent world state across all `PureDP` layers (`~175 KB` at 6L/384d)."""

    dp_states: list[DeltaProductStreamState]
    last_z: torch.Tensor  # (B, d_latent)
    last_h: torch.Tensor  # (B, d_model)
    step_count: int = 0

    def clone(self) -> "WorldStreamState":
        return WorldStreamState(
            dp_states=[
                DeltaProductStreamState(
                    S_mat=s.S_mat.clone(),
                    ring_z=s.ring_z.clone(),
                    running_z_sum=s.running_z_sum.clone(),
                    z_ptr=int(s.z_ptr),
                    step_count=int(s.step_count),
                )
                for s in self.dp_states
            ],
            last_z=self.last_z.clone(),
            last_h=self.last_h.clone(),
            step_count=int(self.step_count),
        )

    def repeat_interleave(self, k: int) -> "WorldStreamState":
        """Replicate each batch item `k` times for parallel `K`-branch latent search."""
        k_i = int(k)
        out_dp: list[DeltaProductStreamState] = []
        B = int(self.last_z.size(0))
        for s in self.dp_states:
            H = int(s.S_mat.size(0)) // B
            D = int(s.S_mat.size(1))
            S_b = s.S_mat.view(B, H, D, D).repeat_interleave(k_i, dim=0).reshape(B * k_i * H, D, D).contiguous()
            out_dp.append(
                DeltaProductStreamState(
                    S_mat=S_b,
                    ring_z=s.ring_z.repeat_interleave(k_i, dim=0).contiguous(),
                    running_z_sum=s.running_z_sum.repeat_interleave(k_i, dim=0).contiguous(),
                    z_ptr=int(s.z_ptr),
                    step_count=int(s.step_count),
                )
            )
        return WorldStreamState(
            dp_states=out_dp,
            last_z=self.last_z.repeat_interleave(k_i, dim=0).contiguous(),
            last_h=self.last_h.repeat_interleave(k_i, dim=0).contiguous(),
            step_count=int(self.step_count),
        )

    def gather_branches(self, flat_indices: torch.Tensor) -> "WorldStreamState":
        """Gather surviving branches by flat batch index `(N_keep,)` (used in beam search)."""
        idx = flat_indices.long()
        B = int(self.last_z.size(0))
        out_dp: list[DeltaProductStreamState] = []
        for s in self.dp_states:
            H = int(s.S_mat.size(0)) // B
            D = int(s.S_mat.size(1))
            S_b = s.S_mat.view(B, H, D, D).index_select(0, idx).reshape(idx.numel() * H, D, D).contiguous()
            out_dp.append(
                DeltaProductStreamState(
                    S_mat=S_b,
                    ring_z=s.ring_z.index_select(0, idx).contiguous(),
                    running_z_sum=s.running_z_sum.index_select(0, idx).contiguous(),
                    z_ptr=int(s.z_ptr),
                    step_count=int(s.step_count),
                )
            )
        return WorldStreamState(
            dp_states=out_dp,
            last_z=self.last_z.index_select(0, idx).contiguous(),
            last_h=self.last_h.index_select(0, idx).contiguous(),
            step_count=int(self.step_count),
        )

    def memory_bytes_per_branch(self) -> int:
        b = max(1, int(self.last_z.size(0)))
        dp_b = sum(s.memory_bytes() for s in self.dp_states)
        aux_b = (self.last_z.numel() * self.last_z.element_size() + self.last_h.numel() * self.last_h.element_size()) // b
        return int(dp_b + aux_b)


class LatentDPBlock(nn.Module):
    """Single pure-latent `GatedDeltaProductLayer` + `SwiGLU` + `BlockAttnRes` block."""

    def __init__(self, cfg: CalciteEWMConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.attn_res = BlockAttnRes(cfg.d_model) if self.layer_idx > 0 else None
        self.dp_norm = V5RMSNorm(cfg.d_model)
        t_mode = "fast_mid" if layer_idx < cfg.n_layers // 2 else "mid_slow"
        self.dp = GatedDeltaProductLayer(
            d_model=cfg.d_model,
            mem_heads=cfg.mem_heads,
            mem_dim=cfg.mem_dim,
            n_h=cfg.n_h,
            alpha_rank=cfg.alpha_rank,
            out_gate_rank=cfg.out_gate_rank,
            timescale_mode=t_mode,
            block_size=cfg.dp_block_size,
            use_fast_kernels=cfg.use_fast_kernels,
        )
        self.ffn_norm = V5RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)
        with torch.no_grad():
            self.ffn.w_down.weight.mul_(0.70)

    def forward(self, h: torch.Tensor, depth_states: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        h_mix = self.attn_res(depth_states) if self.attn_res is not None else h
        h = h + self.dp(fast_rms_norm(h_mix, self.dp_norm), h_lex=None)
        u_surp = self.dp.last_query_surprise
        assert u_surp is not None
        h = h + self.ffn(fast_rms_norm(h, self.ffn_norm))
        return h, u_surp.mean(dim=-1)  # (B, T)

    def step(
        self,
        h_t: torch.Tensor,
        depth_states_t: list[torch.Tensor],
        dp_state: DeltaProductStreamState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_mix = self.attn_res(depth_states_t) if self.attn_res is not None else h_t
        dp_out = self.dp.step(fast_rms_norm(h_mix, self.dp_norm), None, dp_state)
        u_surp = self.dp.last_query_surprise
        assert u_surp is not None
        h_t = h_t + dp_out
        h_t = h_t + self.ffn(fast_rms_norm(h_t, self.ffn_norm))
        return h_t, u_surp.squeeze(1).mean(dim=-1)  # (B,)


class LatentWorldTrunk(nn.Module):
    """Pure-latent causal `PureDP` + `BlockAttnRes` world trunk (`0` bytes, `O(1)` RAM)."""

    def __init__(self, cfg: CalciteEWMConfig):
        super().__init__()
        self.cfg = cfg
        self.in_norm = V5RMSNorm(cfg.d_latent)
        self.in_proj = nn.Linear(cfg.d_latent, cfg.d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.in_proj.weight, std=1.0 / math.sqrt(float(cfg.d_latent)))
        self.blocks = nn.ModuleList([LatentDPBlock(cfg, i) for i in range(cfg.n_layers)])
        self.out_norm = V5RMSNorm(cfg.d_model)

    def set_fast_kernels(self, enabled: bool) -> None:
        for blk in self.blocks:
            blk.dp.use_fast_kernels = bool(enabled)

    def compute_state_bytes(self, dtype_bytes: int = 2) -> int:
        dp_b = sum(blk.dp.compute_state_bytes(dtype_bytes=dtype_bytes) for blk in self.blocks)
        aux_b = (self.cfg.d_latent + self.cfg.d_model) * int(dtype_bytes)
        return int(dp_b + aux_b)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> WorldStreamState:
        acc_dt = torch.float64 if dtype == torch.float64 else torch.float32
        dp_states: list[DeltaProductStreamState] = []
        for blk in self.blocks:
            dp = blk.dp
            dp_states.append(
                DeltaProductStreamState(
                    S_mat=torch.zeros(batch_size * dp.H, dp.D, dp.D, device=device, dtype=acc_dt),
                    ring_z=torch.zeros(batch_size, 3, dp.d_model, device=device, dtype=dtype),
                    running_z_sum=torch.zeros(batch_size, dp.d_model, device=device, dtype=acc_dt),
                    z_ptr=0,
                    step_count=0,
                )
            )
        return WorldStreamState(
            dp_states=dp_states,
            last_z=torch.zeros(batch_size, self.cfg.d_latent, device=device, dtype=dtype),
            last_h=torch.zeros(batch_size, self.cfg.d_model, device=device, dtype=dtype),
            step_count=0,
        )

    def forward(self, z_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        `z_seq`: `(B, T, d_latent)` -> `(h_seq (B, T, d_model), surprise (B, T))`.
        Strictly causal: `h_seq[:, t]` depends ONLY on `z_seq[:, :t+1]`.
        """
        h = self.in_proj(fast_rms_norm(z_seq, self.in_norm))
        depth_states: list[torch.Tensor] = [h]
        u_acc = None
        for blk in self.blocks:
            h, u_l = blk(h, depth_states)
            depth_states.append(h)
            u_acc = u_l if u_acc is None else (u_acc + u_l)
        h_out = fast_rms_norm(h, self.out_norm)
        u_mean = u_acc / float(len(self.blocks))
        return h_out, u_mean

    def step(
        self,
        z_t: torch.Tensor,
        state: WorldStreamState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact `O(1)` incremental step (mutates `state` in place; parity `< 1e-10` in FP64)."""
        h_t = self.in_proj(fast_rms_norm(z_t, self.in_norm))
        depth_states: list[torch.Tensor] = [h_t]
        u_acc = None
        for blk, dp_st in zip(self.blocks, state.dp_states):
            h_t, u_l = blk.step(h_t, depth_states, dp_st)
            depth_states.append(h_t)
            u_acc = u_l if u_acc is None else (u_acc + u_l)
        h_out = fast_rms_norm(h_t, self.out_norm)
        state.last_z.copy_(z_t.detach())
        state.last_h.copy_(h_out.detach())
        state.step_count += 1
        u_mean = u_acc / float(len(self.blocks))
        return h_out, u_mean

    def step_differentiable(
        self,
        z_t: torch.Tensor,
        state: WorldStreamState,
    ) -> tuple[torch.Tensor, WorldStreamState]:
        """
        Differentiable single-step transition returning `(h_out, next_state)` WITHOUT mutating
        `state` in place. Used exclusively for Trust-Region test-time latent gradient refinement.
        """
        B = z_t.size(0)
        dt = z_t.dtype
        acc_dt = torch.float64 if dt == torch.float64 else torch.float32
        h_t = self.in_proj(fast_rms_norm(z_t, self.in_norm))
        depth_states: list[torch.Tensor] = [h_t]
        next_dp_states: list[DeltaProductStreamState] = []

        for blk, dp_st in zip(self.blocks, state.dp_states):
            dp = blk.dp
            h_mix = blk.attn_res(depth_states) if blk.attn_res is not None else h_t
            x_t = fast_rms_norm(h_mix, blk.dp_norm)
            BH = B * dp.H
            x_u = dp._safe_unit(x_t)
            step_n = dp_st.step_count + 1
            run_sum = dp_st.running_z_sum + x_u
            zc_t = (x_u - run_sum / float(step_n + 2)).to(dt)

            ptr = dp_st.z_ptr
            z_m3 = dp_st.ring_z[:, ptr]
            z_m2 = dp_st.ring_z[:, (ptr + 1) % 3]
            z_m1 = dp_st.ring_z[:, (ptr + 2) % 3]

            wq = dp.conv_q.weight.squeeze(1).to(dt)
            qc_t = z_m3 * wq[:, 0] + z_m2 * wq[:, 1] + z_m1 * wq[:, 2] + zc_t * wq[:, 3]
            if dp.conv_q.bias is not None:
                qc_t = qc_t + dp.conv_q.bias.to(dt)

            wk = dp.conv_k.weight.squeeze(1).to(dt)
            kc_t = z_m3 * wk[:, 0] + z_m2 * wk[:, 1] + z_m1 * wk[:, 2] + zc_t * wk[:, 3]
            if dp.conv_k.bias is not None:
                kc_t = kc_t + dp.conv_k.bias.to(dt)

            ring_list = [dp_st.ring_z[:, i] for i in range(3)]
            ring_list[ptr] = zc_t
            new_ring = torch.stack(ring_list, dim=1)

            qt = dp._safe_unit(dp.q_proj(fast_rms_norm(qc_t, dp.qk_norm)).view(B, dp.H, dp.D)).reshape(BH, dp.D)
            kt = dp._safe_unit(dp.k_proj(fast_rms_norm(kc_t, dp.qk_norm)).view(B, dp.H, dp.n_h, dp.D)).reshape(
                BH, dp.n_h, dp.D
            )
            vt = dp.v_proj(x_t).to(acc_dt).reshape(BH, dp.n_h, dp.D)
            at = torch.sigmoid(dp.alpha_up(F.silu(dp.alpha_down(x_t)))).to(acc_dt).reshape(BH, dp.D)
            bt = (2.0 * torch.sigmoid(dp.beta_proj(x_t))).to(acc_dt).reshape(BH, dp.n_h)
            g_out_t = torch.sigmoid(dp.g_up(F.silu(dp.g_down(x_t)))).to(dt)

            inv_d = 1.0 / float(dp.D)
            with torch.amp.autocast(z_t.device.type, enabled=False):
                S_mat = dp_st.S_mat.to(acc_dt) * at.unsqueeze(1)
                for j in range(dp.n_h):
                    kj = kt[:, j, :].to(acc_dt)
                    vj = vt[:, j, :].to(acc_dt)
                    bj = bt[:, j].to(acc_dt)
                    sv = torch.rsqrt(1.0 + vj.pow(2).sum(dim=-1, keepdim=True) * inv_d)
                    v_eff = vj * sv
                    p = torch.bmm(S_mat, kj.unsqueeze(-1)).squeeze(-1)
                    r = v_eff - p
                    S_mat = S_mat + torch.bmm((bj.unsqueeze(-1) * r).unsqueeze(-1), kj.unsqueeze(1))
                read_t = torch.bmm(S_mat, qt.to(acc_dt).unsqueeze(-1)).squeeze(-1).reshape(B, dp.total_dim)
            normed_read = fast_rms_norm(read_t.to(dt), dp.out_norm) * g_out_t
            dp_out = dp.out_proj(normed_read)

            h_t = h_t + dp_out
            h_t = h_t + blk.ffn(fast_rms_norm(h_t, blk.ffn_norm))
            depth_states.append(h_t)
            next_dp_states.append(
                DeltaProductStreamState(
                    S_mat=S_mat,
                    ring_z=new_ring,
                    running_z_sum=run_sum,
                    z_ptr=(ptr + 1) % 3,
                    step_count=step_n,
                )
            )
        h_out = fast_rms_norm(h_t, self.out_norm)
        next_st = WorldStreamState(
            dp_states=next_dp_states,
            last_z=z_t,
            last_h=h_out,
            step_count=state.step_count + 1,
        )
        return h_out, next_st

    @torch.no_grad()
    def prefill(self, z_ctx: torch.Tensor) -> tuple[torch.Tensor, WorldStreamState]:
        """Prefill `(B, T, d_latent)` into a fresh `WorldStreamState` (supports arbitrary `B`)."""
        B, T, _ = z_ctx.shape
        st = self.init_state(B, z_ctx.device, z_ctx.dtype)
        h_last = st.last_h
        for t in range(T):
            h_last, _ = self.step(z_ctx[:, t], st)
        return h_last, st


class DeterministicPredictorHead(nn.Module):
    """Baseline `Z1` deterministic residual next-latent predictor (`z_prev + MLP(h_t) -> unit sphere`)."""

    def __init__(self, d_model: int, d_latent: int, hidden: int = 512):
        super().__init__()
        self.norm = V5RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, d_latent, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.fc1.weight, std=1.0 / math.sqrt(float(d_model)))
            nn.init.zeros_(self.fc1.bias)
            nn.init.normal_(self.fc2.weight, std=0.10 / math.sqrt(float(hidden)))
            nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor, z_prev: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.fc1(fast_rms_norm(h, self.norm)))
        out = z_prev.float() + self.fc2(x).float()
        return F.normalize(out, p=2, dim=-1, eps=1e-6).to(h.dtype)


class _FiLMResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = V5RMSNorm(dim)
        self.film = nn.Linear(dim, dim * 2, bias=True)
        self.fc1 = nn.Linear(dim, dim * 2, bias=True)
        self.fc2 = nn.Linear(dim * 2, dim, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.film.weight, std=0.02)
            nn.init.zeros_(self.film.bias)
            nn.init.normal_(self.fc1.weight, std=1.0 / math.sqrt(float(dim)))
            nn.init.zeros_(self.fc1.bias)
            nn.init.normal_(self.fc2.weight, std=0.5 / math.sqrt(float(dim * 2)))
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = fast_rms_norm(x, self.norm) * (1.0 + 0.5 * torch.tanh(scale)) + 0.5 * torch.tanh(shift)
        return x + self.fc2(F.silu(self.fc1(h)))


class LatentFlowHead(nn.Module):
    """
    Conditional Residual-Anchor Rectified Flow generator on the unit-normed latent manifold:
      `z_tau = (1 - tau) * eps + tau * z_target`, `v* = z_target - eps`
      `v_theta(z_tau, tau, h_t, z_prev) = (z_prev - z_tau) + net(z_tau, z_prev, tau, h_t)`
    Preserves full-768D local context anchor (`z_prev`) WITHOUT collapsing multi-modal diversity
    to a blurry conditional mean (different `eps_k` genuinely branch into distinct continuation modes).
    """

    def __init__(self, d_model: int, d_latent: int, hidden: int = 512, n_time_freqs: int = 32):
        super().__init__()
        self.d_model = int(d_model)
        self.d_latent = int(d_latent)
        self.hidden = int(hidden)
        self.n_time_freqs = int(n_time_freqs)

        freqs = torch.exp(torch.linspace(0.0, math.log(100.0), n_time_freqs, dtype=torch.float32))
        self.register_buffer("time_freqs", freqs, persistent=False)

        self.z_in = nn.Linear(2 * d_latent, hidden, bias=True)
        self.cond_in = nn.Linear(d_model + 2 * n_time_freqs, hidden, bias=True)
        self.block1 = _FiLMResBlock(hidden)
        self.block2 = _FiLMResBlock(hidden)
        self.out_norm = V5RMSNorm(hidden)
        self.out_v = nn.Linear(hidden, d_latent, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.z_in.weight, std=1.0 / math.sqrt(float(2 * d_latent)))
            nn.init.zeros_(self.z_in.bias)
            nn.init.normal_(self.cond_in.weight, std=1.0 / math.sqrt(float(d_model + 2 * n_time_freqs)))
            nn.init.zeros_(self.cond_in.bias)
            nn.init.normal_(self.out_v.weight, std=0.05 / math.sqrt(float(hidden)))
            nn.init.zeros_(self.out_v.bias)

    def _time_embed(self, tau: torch.Tensor) -> torch.Tensor:
        ang = tau.float() * self.time_freqs.view(*([1] * (tau.ndim - 1)), -1) * (2.0 * math.pi)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def velocity(
        self,
        z_tau: torch.Tensor,
        tau: torch.Tensor,
        h_ctx: torch.Tensor,
        z_prev: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self._time_embed(tau).to(h_ctx.dtype)
        cond = F.silu(self.cond_in(torch.cat([h_ctx, t_emb], dim=-1)))
        z_cat = torch.cat([z_tau.to(h_ctx.dtype), z_prev.to(h_ctx.dtype)], dim=-1)
        x = self.z_in(z_cat) + cond
        x = self.block1(x, cond)
        x = self.block2(x, cond)
        delta_v = self.out_v(fast_rms_norm(x, self.out_norm)).float()
        return (z_prev.float() - z_tau.float()) + delta_v

    def flow_loss(
        self,
        h_ctx: torch.Tensor,
        z_prev: torch.Tensor,
        z_target: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact Rectified Flow Matching velocity MSE loss (singularity-free, O(1) scale)."""
        shape = z_target.shape
        tau = torch.sigmoid(torch.randn((*shape[:-1], 1), device=z_target.device, dtype=torch.float32))
        tau = tau.clamp(0.02, 0.98)
        eps = torch.randn(shape, device=z_target.device, dtype=torch.float32) * (
            1.0 / math.sqrt(float(self.d_latent))
        )
        zt = z_target.float()
        z_tau = (1.0 - tau) * eps + tau * zt
        v_target = zt - eps
        v_pred = self.velocity(z_tau, tau, h_ctx, z_prev)
        per_pos = (v_pred - v_target).pow(2).sum(dim=-1)
        if valid_mask is not None:
            m = valid_mask.float()
            return (per_pos * m).sum() / m.sum().clamp_min(1.0)
        return per_pos.mean()

    def sample(
        self,
        h_ctx: torch.Tensor,
        z_prev: torch.Tensor,
        *,
        eps: torch.Tensor | None = None,
        n_steps: int = 6,
    ) -> torch.Tensor:
        """Integrate `dz/dt = v_theta(z, t, h_ctx, z_prev)` from `t=0` to `t=1` (differentiable w.r.t. `eps`)."""
        if eps is None:
            z = torch.randn((*h_ctx.shape[:-1], self.d_latent), device=h_ctx.device, dtype=torch.float32) * (
                1.0 / math.sqrt(float(self.d_latent))
            )
        else:
            z = eps.float()
        S = max(1, int(n_steps))
        dt = 1.0 / float(S)
        for i in range(S):
            t_val = (float(i) + 0.5) * dt
            tau = torch.full((*h_ctx.shape[:-1], 1), t_val, device=h_ctx.device, dtype=torch.float32)
            v = self.velocity(z, tau, h_ctx, z_prev)
            z = z + dt * v
        return F.normalize(z, p=2, dim=-1, eps=1e-6).to(h_ctx.dtype)

    @torch.no_grad()
    def candidate_velocity_score(
        self,
        h_ctx: torch.Tensor,
        z_prev: torch.Tensor,
        z_cands: torch.Tensor,
        *,
        n_probes: int = 4,
        seed: int = 1234,
    ) -> torch.Tensor:
        """
        Flow-matching likelihood proxy for candidate scoring (`Z2_Flow` without energy):
        higher score = lower conditional velocity MSE across shared deterministic `(tau, eps)` probes.
        `h_ctx`: `(N, d_model)`, `z_prev`: `(N, d_latent)`, `z_cands`: `(N, K, d_latent)` -> `(N, K)`.
        """
        N, K, D = z_cands.shape
        gen = torch.Generator(device=z_cands.device)
        gen.manual_seed(int(seed))
        taus = torch.linspace(0.2, 0.8, steps=max(1, n_probes), device=z_cands.device, dtype=torch.float32)
        h_exp = h_ctx.unsqueeze(1).expand(N, K, -1)
        zp_exp = z_prev.unsqueeze(1).expand(N, K, -1)
        zc_f = z_cands.float()
        err_acc = torch.zeros(N, K, device=z_cands.device, dtype=torch.float32)
        inv_s = 1.0 / math.sqrt(float(D))
        for t_val in taus:
            eps = torch.randn((N, 1, D), device=z_cands.device, dtype=torch.float32, generator=gen) * inv_s
            tau_t = torch.full((N, K, 1), float(t_val.item()), device=z_cands.device, dtype=torch.float32)
            z_tau = (1.0 - float(t_val.item())) * eps + float(t_val.item()) * zc_f
            v_target = zc_f - eps
            v_pred = self.velocity(z_tau, tau_t, h_exp, zp_exp)
            err_acc = err_acc + (v_pred - v_target).pow(2).sum(dim=-1)
        return -(err_acc / float(len(taus)))


class LatentEnergyHead(nn.Module):
    """
    Asymmetric transition energy critic `E_phi(h_ctx, z_prev, z_cand) in (-cap, +cap)`.
    Combines:
      1. Full-768D directional bilinear corridor `E_dir = -s_dir * cos(Norm(z_prev + h_to_z(h_ctx)), z_cand)`
         (preserves sharp global 768D geometry without 768->d_model bottleneck), plus
      2. Deep asymmetric residual MLP `E_asym(h_ctx, z_prev, z_cand)` carving sharp barriers against
         repetitions, backward temporal jumps, skips, blurry means, and Flow CD hallucinations.
    """

    def __init__(self, d_model: int, d_latent: int, hidden: int = 512, cap: float = 16.0):
        super().__init__()
        self.d_model = int(d_model)
        self.d_latent = int(d_latent)
        self.cap = float(cap)

        self.ctx_norm = V5RMSNorm(d_model)
        self.h_to_z = nn.Linear(d_model, d_latent, bias=False)
        self.dir_scale = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

        self.cand_proj = nn.Linear(d_latent, d_model, bias=False)
        self.prev_norm = V5RMSNorm(d_model)
        self.cand_norm = V5RMSNorm(d_model)

        in_dim = 6 * d_model + 2
        self.fc1 = nn.Linear(in_dim, hidden, bias=True)
        self.mid_norm = V5RMSNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden, bias=True)
        self.out_norm = V5RMSNorm(hidden)
        self.out_e = nn.Linear(hidden, 1, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.h_to_z.weight, std=0.05 / math.sqrt(float(d_model)))
            nn.init.normal_(self.cand_proj.weight, std=1.0 / math.sqrt(float(d_latent)))
            nn.init.normal_(self.fc1.weight, std=1.0 / math.sqrt(float(in_dim)))
            nn.init.zeros_(self.fc1.bias)
            nn.init.normal_(self.fc2.weight, std=0.5 / math.sqrt(float(hidden)))
            nn.init.zeros_(self.fc2.bias)
            # Non-zero init ensures 100% live Step-0 gradients across every energy weight
            nn.init.normal_(self.out_e.weight, std=0.02)
            nn.init.zeros_(self.out_e.bias)

    def forward(
        self,
        h_ctx: torch.Tensor,
        z_prev: torch.Tensor,
        z_cand: torch.Tensor,
    ) -> torch.Tensor:
        """
        Supports broadcastable leading dims:
          - `(N, d_model)`, `(N, d_latent)`, `(N, d_latent)` -> `(N,)`
          - `(N, 1, d_model)`, `(N, 1, d_latent)`, `(N, K, d_latent)` -> `(N, K)`
        """
        target_shape = torch.broadcast_shapes(h_ctx.shape[:-1], z_prev.shape[:-1], z_cand.shape[:-1])
        h_n = fast_rms_norm(h_ctx, self.ctx_norm).expand(*target_shape, self.d_model)
        zp_e = z_prev.expand(*target_shape, self.d_latent).to(h_ctx.dtype)
        zc_e = z_cand.expand(*target_shape, self.d_latent).to(h_ctx.dtype)

        # Full-768D directional corridor energy (non-symmetric because `h_to_z(h_n)` shifts forward)
        z_dir = F.normalize(zp_e.float() + self.h_to_z(h_n).float(), p=2, dim=-1, eps=1e-6)
        dir_cos = (z_dir * zc_e.float()).sum(dim=-1)
        e_dir = -F.softplus(self.dir_scale) * dir_cos

        y_prev = fast_rms_norm(self.cand_proj(zp_e), self.prev_norm)
        y_cand = fast_rms_norm(self.cand_proj(zc_e), self.cand_norm)
        raw_cos = (zp_e.float() * zc_e.float()).sum(dim=-1, keepdim=True)
        cos_quad = (raw_cos - 0.72).pow(2)

        feat = torch.cat(
            [
                h_n,
                y_cand,
                y_cand - h_n,
                h_n * y_cand,
                y_cand - y_prev,
                y_prev * y_cand,
                raw_cos.to(h_ctx.dtype),
                cos_quad.to(h_ctx.dtype),
            ],
            dim=-1,
        )
        u = F.silu(self.fc1(feat))
        u = u + F.silu(self.fc2(fast_rms_norm(u, self.mid_norm)))
        e_asym = self.out_e(fast_rms_norm(u, self.out_norm)).squeeze(-1).float()
        raw_e = e_dir + e_asym
        return self.cap * torch.tanh(raw_e / self.cap)


class CalciteEWM(nn.Module):
    """Unified Pure-Latent Energy World Model supporting all Phase Z tournament modes."""

    def __init__(self, cfg: CalciteEWMConfig):
        super().__init__()
        self.cfg = cfg
        self.trunk = LatentWorldTrunk(cfg)

        self.det_head: DeterministicPredictorHead | None = None
        self.flow_head: LatentFlowHead | None = None
        self.energy_head: LatentEnergyHead | None = None
        self.sigreg: SIGRegLoss | None = None

        if cfg.mode == "det_mse":
            self.det_head = DeterministicPredictorHead(cfg.d_model, cfg.d_latent, hidden=cfg.flow_hidden)
        else:
            self.flow_head = LatentFlowHead(cfg.d_model, cfg.d_latent, hidden=cfg.flow_hidden)

        if cfg.mode in ("naive_ebm", "hard_ebm", "hard_ebm_no_cd", "hard_ebm_detached_trunk"):
            self.energy_head = LatentEnergyHead(
                cfg.d_model, cfg.d_latent, hidden=cfg.energy_hidden, cap=cfg.energy_cap
            )

        if cfg.mode in ("flow_jepa", "hard_ebm", "hard_ebm_no_cd", "hard_ebm_detached_trunk"):
            self.sigreg = SIGRegLoss(num_slices=256)

        self.last_metrics: dict[str, float] = {}

    def set_fast_kernels(self, enabled: bool) -> None:
        self.trunk.set_fast_kernels(enabled)

    def _build_negatives(
        self,
        z_seq: torch.Tensor,
        h_ctx: torch.Tensor,
        valid_pairs: torch.Tensor,
        doc_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Construct `(N_valid, K_neg, d_latent)` negative candidates + `(N_valid, K_neg)` bool mask.
        All operations are purely self-supervised on the training batch `z_seq (B, T, D)`.
        """
        B, T, _ = z_seq.shape
        device = z_seq.device
        Tm1 = T - 1
        K_total = int(self.cfg.n_negatives)

        # Flat valid indices `(b_idx, t_idx)` for all valid transitions `t -> t+1`
        b_grid = torch.arange(B, device=device).unsqueeze(1).expand(B, Tm1)
        t_grid = torch.arange(Tm1, device=device).unsqueeze(0).expand(B, Tm1)
        b_idx = b_grid[valid_pairs]  # (N,)
        t_idx = t_grid[valid_pairs]  # (N,)
        N = int(b_idx.numel())

        # Pool of all valid sentences in the batch for cross-doc negative mining
        sent_valid = torch.arange(T, device=device).unsqueeze(0) < doc_lens.unsqueeze(1)
        pool_b = torch.arange(B, device=device).unsqueeze(1).expand(B, T)[sent_valid]  # (P,)
        pool_z = z_seq[sent_valid]  # (P, D)
        P = int(pool_z.size(0))

        z_pos = z_seq[b_idx, t_idx + 1]  # (N, D)
        h_flat = h_ctx[b_idx, t_idx]  # (N, d_model)

        if self.cfg.mode == "naive_ebm":
            # Easy cross-document in-batch negatives ONLY (random from other docs)
            r_idx = torch.randint(0, P, (N, K_total), device=device)
            neg_z = pool_z[r_idx]
            neg_mask = pool_b[r_idx] != b_idx.unsqueeze(1)
            return neg_z, neg_mask

        # Hard EBM 4-class negative construction (total K = 16 by default)
        neg_parts: list[torch.Tensor] = []
        mask_parts: list[torch.Tensor] = []

        # Class 1: Top-K Hard In-Batch Semantic Negatives (closest sentences from OTHER docs)
        k_hard_in = min(6, max(1, K_total // 4))
        with torch.no_grad():
            # Subsample pool if very large to keep matmul O(1) fast
            if P > 512:
                sub = torch.randperm(P, device=device)[:512]
                sub_z = pool_z[sub]
                sub_b = pool_b[sub]
            else:
                sub_z = pool_z
                sub_b = pool_b
            sim = torch.matmul(z_pos.float(), sub_z.float().T)  # (N, P_sub)
            same_doc = sub_b.unsqueeze(0) == b_idx.unsqueeze(1)
            sim.masked_fill_(same_doc, -2.0)
            # Exclude near-duplicates (>0.96) from being treated as false negatives
            sim.masked_fill_(sim > 0.96, -2.0)
            top_vals, top_idx = torch.topk(sim, k=min(k_hard_in, sub_z.size(0)), dim=-1)
            neg_parts.append(sub_z[top_idx])
            mask_parts.append(top_vals > -1.5)

        # Class 2: 4 Same-Document Temporal Violations (same topic, broken causal arrow!)
        #   a) Repeat current step `t`
        #   b) Backward jump `t - 1` (or `t` masked if t==0)
        #   c) Distant past `t - 2` (or random past)
        #   d) Premature skip `t + 2` (or `t + 3` if available)
        len_i = doc_lens[b_idx]  # (N,)
        z_rep = z_seq[b_idx, t_idx]
        m_rep = torch.ones(N, device=device, dtype=torch.bool)

        t_back1 = (t_idx - 1).clamp_min(0)
        z_back1 = z_seq[b_idx, t_back1]
        m_back1 = t_idx >= 1

        t_back2 = (t_idx - 2).clamp_min(0)
        z_back2 = z_seq[b_idx, t_back2]
        m_back2 = t_idx >= 2

        t_skip = torch.minimum(t_idx + 2, len_i - 1)
        z_skip = z_seq[b_idx, t_skip]
        m_skip = (t_idx + 2) < len_i

        neg_parts.append(torch.stack([z_rep, z_back1, z_back2, z_skip], dim=1))
        mask_parts.append(torch.stack([m_rep, m_back1, m_back2, m_skip], dim=1))

        # Class 3: 2 Manifold-Blur / Midpoint Negatives (directly penalizes blurry-mean collapse!)
        t_other_doc = (t_idx + 3) % len_i.clamp_min(1)
        same_other = z_seq[b_idx, t_other_doc]
        mid_same = F.normalize((0.5 * z_pos.float() + 0.5 * same_other.float()), p=2, dim=-1).to(z_seq.dtype)
        m_mid_same = (t_other_doc != (t_idx + 1)) & (len_i >= 4)

        hard_first = neg_parts[0][:, 0]
        mid_cross = F.normalize((0.5 * z_pos.float() + 0.5 * hard_first.float()), p=2, dim=-1).to(z_seq.dtype)
        m_mid_cross = mask_parts[0][:, 0]

        neg_parts.append(torch.stack([mid_same, mid_cross], dim=1))
        mask_parts.append(torch.stack([m_mid_same, m_mid_cross], dim=1))

        # Class 4: Generator Contrastive Divergence (CD) Negatives (own Flow samples with cos guard!)
        use_cd = self.cfg.mode != "hard_ebm_no_cd" and self.flow_head is not None
        k_cd = 4 if use_cd else 0
        if use_cd:
            assert self.flow_head is not None
            with torch.no_grad():
                h_cd = h_flat.detach().unsqueeze(1).expand(N, k_cd, -1)
                zp_cd = z_seq[b_idx, t_idx].detach().unsqueeze(1).expand(N, k_cd, -1)
                z_cd = self.flow_head.sample(h_cd, zp_cd, n_steps=self.cfg.cd_flow_steps)  # (N, k_cd, D)
                cd_sim = (z_cd.float() * z_pos.float().unsqueeze(1)).sum(dim=-1)
                m_cd = cd_sim < float(self.cfg.cd_cos_guard)
            neg_parts.append(z_cd.to(z_seq.dtype))
            mask_parts.append(m_cd)

        # Class 5: Remaining slots filled with Random Easy Cross-Doc Negatives (anchor global terrain)
        used = sum(int(p.size(1)) for p in neg_parts)
        k_rand = max(4, K_total - used)
        r_idx = torch.randint(0, P, (N, k_rand), device=device)
        neg_parts.append(pool_z[r_idx])
        mask_parts.append(pool_b[r_idx] != b_idx.unsqueeze(1))

        neg_z = torch.cat(neg_parts, dim=1)
        neg_mask = torch.cat(mask_parts, dim=1)
        return neg_z, neg_mask

    def compute_training_loss(
        self,
        z_seq: torch.Tensor,
        doc_lens: torch.Tensor,
        *,
        extra_hard_negs: torch.Tensor | None = None,
        extra_hard_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Single-phase end-to-end training loss on padded batch `z_seq (B, T, d_latent)`.
        Optional `extra_hard_negs (B, T-1, K_ex, d_latent)` injects task-specific corruptions
        in Stage Z-2 (`GSM8K` reasoning adaptation) while Stage Z-1 keeps it strictly `None`.
        """
        _, T, _ = z_seq.shape
        device = z_seq.device
        Tm1 = T - 1
        valid_pairs = torch.arange(Tm1, device=device).unsqueeze(0) < (doc_lens.unsqueeze(1) - 1)
        if not bool(valid_pairs.any()):
            zero = z_seq.new_zeros((), dtype=torch.float32, requires_grad=True)
            return zero, {"total": 0.0}

        h_seq, u_surp = self.trunk(z_seq)  # (B, T, d_model), (B, T)
        h_ctx = h_seq[:, :-1]  # (B, T-1, d_model)
        z_prev = z_seq[:, :-1]
        z_pos = z_seq[:, 1:]

        loss_total = z_seq.new_zeros((), dtype=torch.float32)
        metrics: dict[str, float] = {"dp_surprise": float(u_surp[:, 1:][valid_pairs].mean().item())}

        # 1. System-1 Predictive / Generative Objective
        if self.cfg.mode == "det_mse":
            assert self.det_head is not None
            z_hat = self.det_head(h_ctx, z_prev)
            cos_sim = (z_hat.float() * z_pos.float()).sum(dim=-1)
            l_pred = (1.0 - cos_sim)[valid_pairs].mean()
            loss_total = loss_total + l_pred
            metrics["loss_det"] = float(l_pred.item())
            metrics["pred_cos"] = float(cos_sim[valid_pairs].mean().item())
        else:
            assert self.flow_head is not None
            l_flow = self.flow_head.flow_loss(h_ctx, z_prev, z_pos, valid_mask=valid_pairs)
            loss_total = loss_total + float(self.cfg.lambda_flow) * l_flow
            metrics["loss_flow"] = float(l_flow.item())

        # 2. Direct SIGReg Anti-Collapse on `RMSNorm(h_ctx)` (no projector loophole!)
        if self.sigreg is not None and float(self.cfg.lambda_sigreg) > 0.0:
            h_valid = h_ctx[valid_pairs]
            h_normed = h_valid.float() * torch.rsqrt(h_valid.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            l_sig = self.sigreg(h_normed)
            loss_total = loss_total + float(self.cfg.lambda_sigreg) * l_sig
            metrics["loss_sigreg"] = float(l_sig.item())

        # 3. System-2 Energy Objective (Naive vs Hard+CD)
        if self.energy_head is not None:
            h_e = h_ctx.detach() if self.cfg.mode == "hard_ebm_detached_trunk" else h_ctx
            h_flat = h_e[valid_pairs]  # (N, d_model)
            zp_flat = z_prev[valid_pairs]  # (N, D)
            zt_flat = z_pos[valid_pairs]  # (N, D)

            neg_z, neg_mask = self._build_negatives(z_seq, h_ctx, valid_pairs, doc_lens)
            if extra_hard_negs is not None and extra_hard_mask is not None:
                ex_z = extra_hard_negs[valid_pairs]  # (N, K_ex, D)
                ex_m = extra_hard_mask[valid_pairs]  # (N, K_ex)
                neg_z = torch.cat([neg_z, ex_z], dim=1)
                neg_mask = torch.cat([neg_mask, ex_m], dim=1)

            e_pos = self.energy_head(h_flat, zp_flat, zt_flat)  # (N,)
            e_neg = self.energy_head(h_flat.unsqueeze(1), zp_flat.unsqueeze(1), neg_z)  # (N, K)

            tau = float(self.cfg.energy_tau)
            neg_logits = (-e_neg / tau).masked_fill(~neg_mask, -1e9)
            pos_logits = (-e_pos / tau).unsqueeze(1)
            logits = torch.cat([pos_logits, neg_logits], dim=1)
            l_nce = F.cross_entropy(logits, torch.zeros(logits.size(0), device=device, dtype=torch.long))

            # Explicit margin gap between positive and every valid negative
            margin = float(self.cfg.energy_margin)
            m_f = neg_mask.float()
            l_margin = (F.relu(margin + e_pos.unsqueeze(1) - e_neg) * m_f).sum() / m_f.sum().clamp_min(1.0)

            # Energy scale anchoring around 0
            e_neg_sq = (e_neg.pow(2) * m_f).sum() / m_f.sum().clamp_min(1.0)
            l_reg = float(self.cfg.energy_l2_reg) * (e_pos.pow(2).mean() + e_neg_sq)

            l_ebm = l_nce + 0.5 * l_margin + l_reg
            loss_total = loss_total + float(self.cfg.lambda_energy) * l_ebm

            metrics["loss_ebm"] = float(l_ebm.item())
            metrics["loss_nce"] = float(l_nce.item())
            metrics["e_pos"] = float(e_pos.mean().item())
            metrics["e_neg"] = float(((e_neg * m_f).sum() / m_f.sum().clamp_min(1.0)).item())
            metrics["e_gap"] = metrics["e_neg"] - metrics["e_pos"]
            metrics["ebm_top1"] = float((logits.argmax(dim=-1) == 0).float().mean().item())

        metrics["total"] = float(loss_total.item())
        self.last_metrics = metrics
        return loss_total, metrics

    @torch.no_grad()
    def score_next_candidates(
        self,
        z_ctx: torch.Tensor,
        z_cands: torch.Tensor,
        *,
        flow_probes: int = 4,
    ) -> torch.Tensor:
        """
        Score `(K, d_latent)` candidates given context `(1, T, d_latent)` -> `(K,)` higher-is-better.
        """
        h_seq, _ = self.trunk(z_ctx)
        h_last = h_seq[:, -1]  # (1, d_model)
        z_last = z_ctx[:, -1]  # (1, d_latent)
        if self.energy_head is not None:
            e = self.energy_head(h_last.unsqueeze(1), z_last.unsqueeze(1), z_cands.unsqueeze(0))
            return (-e).squeeze(0)
        if self.det_head is not None:
            z_hat = self.det_head(h_last, z_last)  # (1, D)
            return (z_cands.float() @ z_hat.float().squeeze(0))
        assert self.flow_head is not None
        return self.flow_head.candidate_velocity_score(
            h_last, z_last, z_cands.unsqueeze(0), n_probes=flow_probes
        ).squeeze(0)

    @torch.no_grad()
    def score_trajectory_energy(
        self,
        z_seq: torch.Tensor,
        start_step: int = 1,
        *,
        flow_probes: int = 4,
    ) -> dict[str, Any]:
        """
        Evaluate a complete latent sequence `z_seq (1, T, d_latent)` step-by-step for `t >= start_step`.
        Returns per-step energy `step_energies (T - start_step,)` (lower = better), plus
        total, mean, max-spike, localized error step (`argmax`), and certification score.
        """
        T = int(z_seq.size(1))
        s0 = max(1, min(int(start_step), T - 1))
        h_seq, u_surp = self.trunk(z_seq)
        h_prev = h_seq[0, s0 - 1 : T - 1]  # (S, d_model)
        z_prev = z_seq[0, s0 - 1 : T - 1]  # (S, d_latent)
        z_curr = z_seq[0, s0:T]  # (S, d_latent)

        if self.energy_head is not None:
            step_e = self.energy_head(h_prev, z_prev, z_curr).float()
        elif self.det_head is not None:
            z_hat = self.det_head(h_prev, z_prev)
            step_e = 1.0 - (z_hat.float() * z_curr.float()).sum(dim=-1)
        else:
            assert self.flow_head is not None
            step_e = -self.flow_head.candidate_velocity_score(
                h_prev, z_prev, z_curr.unsqueeze(1), n_probes=flow_probes
            ).squeeze(1)

        step_e_list = [float(x) for x in step_e.cpu().tolist()]
        rel_arg = int(step_e.argmax().item())
        return {
            "step_energies": step_e_list,
            "sum_energy": float(step_e.sum().item()),
            "mean_energy": float(step_e.mean().item()),
            "max_energy": float(step_e.max().item()),
            "argmax_pos": int(s0 + rel_arg),
            "cert_score_max": float(-step_e.max().item()),
            "cert_score_mean": float(-step_e.mean().item()),
            "mean_surprise": float(u_surp[0, s0:T].mean().item()),
        }

    def plan_latent_bridge_beam(
        self,
        z_ctx: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        horizon: int = 2,
        n_branches: int = 16,
        flow_steps: int | None = None,
        refine_steps: int = 0,
        refine_mode: str = "trust_eps",
        refine_lr: float = 0.15,
        trust_radius: float = 0.6,
        seed: int = 2026,
    ) -> dict[str, Any]:
        """
        Goal-Directed Multi-Step Latent Planning (`System-2 Test-Time Compute`, `0` bytes):
        Given prefix `z_ctx (1, T_ctx, D)` and distant target `z_goal (1, D)` at `T_ctx + horizon - 1`,
        plans the `H - 1` intermediate latent thoughts `z_plan (H - 1, D)` via:
          - `n_branches == 1` (or no `energy_head`): blind System-1 forward rollout.
          - `n_branches > 1` with `energy_head`: clones `O(1)` `WorldStreamState` across `K`
            parallel GPU branches, generates diverse Flow hypotheses, advances `PureDP` state,
            and selects the trajectory minimizing `sum_{tau=1}^{H-1} E(h, z_prev, z_tau) + E(h_{H-1}, z_{H-1}, z_goal)`.
          - Optional `refine_steps > 0`: test-time gradient descent on either Flow input noise
            `eps` (`refine_mode="trust_eps"`, manifold-safe) or unconstrained latent `z`
            (`refine_mode="free_z"`, adversarial-drift ablation control!).
        """
        assert z_ctx.ndim == 3 and z_ctx.size(0) == 1
        assert z_goal.ndim == 2 and z_goal.size(0) == 1
        H = int(max(2, horizon))
        n_mid = H - 1
        K = int(max(1, n_branches))
        f_steps = int(self.cfg.flow_steps if flow_steps is None else flow_steps)
        device = z_ctx.device
        dtype = z_ctx.dtype
        D = self.cfg.d_latent
        inv_s = 1.0 / math.sqrt(float(D))

        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

        with torch.no_grad():
            h0, st0 = self.trunk.prefill(z_ctx)
            state_bytes = st0.memory_bytes_per_branch()

            # Blind deterministic System-1 (`Z1`)
            if self.det_head is not None:
                st_cur = st0.clone()
                h_cur = h0
                mids: list[torch.Tensor] = []
                for _ in range(n_mid):
                    z_next = self.det_head(h_cur, st_cur.last_z)
                    mids.append(z_next[0])
                    h_cur, _ = self.trunk.step(z_next, st_cur)
                return {
                    "z_plan": torch.stack(mids, dim=0),
                    "best_energy": 0.0,
                    "median_energy": 0.0,
                    "energy_margin": 0.0,
                    "state_bytes_per_branch": state_bytes,
                }

            assert self.flow_head is not None
            # System-1 single rollout (`K == 1` or no energy critic)
            if K == 1 or self.energy_head is None:
                st_cur = st0.clone()
                h_cur = h0
                mids = []
                total_e = 0.0
                for _ in range(n_mid):
                    eps = torch.randn((1, D), device=device, dtype=torch.float32, generator=gen) * inv_s
                    z_next = self.flow_head.sample(h_cur, st_cur.last_z, eps=eps, n_steps=f_steps)
                    if self.energy_head is not None:
                        total_e += float(self.energy_head(h_cur, st_cur.last_z, z_next).item())
                    mids.append(z_next[0])
                    h_cur, _ = self.trunk.step(z_next, st_cur)
                if self.energy_head is not None:
                    total_e += float(self.energy_head(h_cur, st_cur.last_z, z_goal).item())
                return {
                    "z_plan": torch.stack(mids, dim=0),
                    "best_energy": total_e,
                    "median_energy": total_e,
                    "energy_margin": 0.0,
                    "state_bytes_per_branch": state_bytes,
                }

            # System-2 Parallel `K`-Branch Energy Beam Search (O(1) cloned `PureDP` state!)
            st_beam = st0.repeat_interleave(K)
            h_beam = h0.repeat_interleave(K, dim=0)
            cum_e = torch.zeros(K, device=device, dtype=torch.float32)
            traj_z: list[torch.Tensor] = []  # each (K, D)
            traj_eps: list[torch.Tensor] = []  # each (K, D)

            branch_mult = 2 if (n_mid > 1 and K >= 4) else 1
            for step_i in range(n_mid):
                if branch_mult > 1 and step_i > 0:
                    M = K * branch_mult
                    st_exp = st_beam.repeat_interleave(branch_mult)
                    h_exp = h_beam.repeat_interleave(branch_mult, dim=0)
                    cum_exp = cum_e.repeat_interleave(branch_mult, dim=0)
                    eps_m = torch.randn((M, D), device=device, dtype=torch.float32, generator=gen) * inv_s
                    z_cand = self.flow_head.sample(h_exp, st_exp.last_z, eps=eps_m, n_steps=f_steps)
                    step_e = self.energy_head(h_exp, st_exp.last_z, z_cand)
                    tot_m = cum_exp + step_e
                    if step_i == n_mid - 1:
                        # Advance all M branches and include terminal goal energy before pruning!
                        h_after, _ = self.trunk.step(z_cand, st_exp)
                        goal_e = self.energy_head(h_after, z_cand, z_goal.expand(M, D))
                        tot_m = tot_m + goal_e
                        keep = torch.topk(-tot_m, k=K).indices
                        st_beam = st_exp.gather_branches(keep)
                        h_beam = h_after.index_select(0, keep)
                        cum_e = tot_m.index_select(0, keep)
                        parent_idx = keep // branch_mult
                        traj_z = [tz.index_select(0, parent_idx) for tz in traj_z]
                        traj_eps = [te.index_select(0, parent_idx) for te in traj_eps]
                        traj_z.append(z_cand.index_select(0, keep))
                        traj_eps.append(eps_m.index_select(0, keep))
                    else:
                        keep = torch.topk(-tot_m, k=K).indices
                        st_beam = st_exp.gather_branches(keep)
                        z_keep = z_cand.index_select(0, keep)
                        h_beam, _ = self.trunk.step(z_keep, st_beam)
                        cum_e = tot_m.index_select(0, keep)
                        parent_idx = keep // branch_mult
                        traj_z = [tz.index_select(0, parent_idx) for tz in traj_z]
                        traj_eps = [te.index_select(0, parent_idx) for te in traj_eps]
                        traj_z.append(z_keep)
                        traj_eps.append(eps_m.index_select(0, keep))
                else:
                    eps_k = torch.randn((K, D), device=device, dtype=torch.float32, generator=gen) * inv_s
                    z_cand = self.flow_head.sample(h_beam, st_beam.last_z, eps=eps_k, n_steps=f_steps)
                    step_e = self.energy_head(h_beam, st_beam.last_z, z_cand)
                    cum_e = cum_e + step_e
                    h_beam, _ = self.trunk.step(z_cand, st_beam)
                    traj_z.append(z_cand)
                    traj_eps.append(eps_k)
                    if step_i == n_mid - 1:
                        goal_e = self.energy_head(h_beam, z_cand, z_goal.expand(K, D))
                        cum_e = cum_e + goal_e

            best_idx = int(cum_e.argmin().item())
            best_e = float(cum_e[best_idx].item())
            med_e = float(cum_e.median().item())
            best_plan = torch.stack([tz[best_idx] for tz in traj_z], dim=0)  # (n_mid, D)
            best_eps = [te[best_idx : best_idx + 1].clone() for te in traj_eps]

        # Optional Test-Time Latent Refinement (freeze model weights; optimize only latent plan!)
        if refine_steps > 0 and self.energy_head is not None:
            saved_req = [p.requires_grad for p in self.parameters()]
            for p in self.parameters():
                p.requires_grad_(False)
            try:
                if refine_mode == "trust_eps":
                    eps0 = [e.detach().clone() for e in best_eps]
                    opt_vars = [e.detach().clone().requires_grad_(True) for e in best_eps]
                elif refine_mode == "free_z":
                    opt_vars = [best_plan[i : i + 1].float().detach().clone().requires_grad_(True) for i in range(n_mid)]
                    eps0 = None
                else:
                    raise ValueError(f"Unknown refine_mode={refine_mode!r}")

                opt_lat = torch.optim.Adam(opt_vars, lr=float(refine_lr))
                best_ref_e = best_e
                best_ref_plan = best_plan.clone()

                def _eval_plan_energy(need_grad: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
                    ctx_m = torch.enable_grad() if need_grad else torch.no_grad()
                    with ctx_m:
                        st_r = st0.clone()
                        h_r = h0.detach()
                        e_acc = h_r.new_zeros((), dtype=torch.float32)
                        cur_mids: list[torch.Tensor] = []
                        for i in range(n_mid):
                            if refine_mode == "trust_eps":
                                z_i = self.flow_head.sample(h_r, st_r.last_z, eps=opt_vars[i], n_steps=f_steps)
                            else:
                                z_i = F.normalize(opt_vars[i], p=2, dim=-1, eps=1e-6).to(dtype)
                            e_step = self.energy_head(h_r, st_r.last_z, z_i).squeeze(0)
                            e_acc = e_acc + e_step
                            h_r, st_r = self.trunk.step_differentiable(z_i, st_r)
                            cur_mids.append(z_i[0])
                        e_goal = self.energy_head(h_r, st_r.last_z, z_goal).squeeze(0)
                        return e_acc + e_goal, cur_mids

                for _ in range(int(refine_steps)):
                    opt_lat.zero_grad()
                    e_tot, _ = _eval_plan_energy(need_grad=True)
                    e_tot.backward()
                    opt_lat.step()

                    if refine_mode == "trust_eps" and eps0 is not None:
                        with torch.no_grad():
                            for v, v0 in zip(opt_vars, eps0):
                                delta = v - v0
                                nrm = delta.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-8)
                                max_r = float(trust_radius)
                                scale = torch.clamp(max_r / nrm, max=1.0)
                                v.copy_(v0 + delta * scale)

                    e_post, cur_mids = _eval_plan_energy(need_grad=False)
                    val_e = float(e_post.item())
                    if val_e < best_ref_e:
                        best_ref_e = val_e
                        best_ref_plan = torch.stack([m.detach() for m in cur_mids], dim=0)

                best_e = best_ref_e
                best_plan = best_ref_plan
            finally:
                for p, req in zip(self.parameters(), saved_req):
                    p.requires_grad_(req)

        return {
            "z_plan": best_plan.detach(),
            "best_energy": best_e,
            "median_energy": med_e,
            "energy_margin": float(med_e - best_e),
            "state_bytes_per_branch": state_bytes,
        }


def compute_latent_erank(h_vecs: torch.Tensor) -> float:
    """Normalized spectral effective rank `exp(H(s)) / D in (0, 1]` (anti-collapse check)."""
    x = h_vecs.detach().float()
    if x.ndim != 2 or x.size(0) < 8:
        return 0.0
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    p = s.pow(2)
    p = p / p.sum().clamp_min(1e-12)
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum()
    return float(torch.exp(ent).item() / float(x.size(1)))
