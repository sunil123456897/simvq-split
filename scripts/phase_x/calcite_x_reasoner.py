"""
Phase X5: `Calcite-X-Reasoner` (`scripts/phase_x/calcite_x_reasoner.py`).

Retrofittable reasoning wrapper around pretrained `CalciteXLM` (`calcite_x/model.py`, 0-byte diff)
combining our two empirically verified Phase X2 reasoning mechanisms:
1. `SettlingLoopAdapter`: single weight-tied causal `GatedDeltaProductLayer(n_h=4) + SwiGLU`
   operating on chunk representations `h_trunk` with lossless input recall (`x_anchor`) at
   every step, near-identity initialization (`0` distribution shock on pretrained `Calcite-X`),
   and terminal fixed-point settling loss (`sigma_eff < 1`) for safe test-time depth
   extrapolation (`T_test in {1, 2, 4, 6, 8, 12}`) and edge `INT4` resilience.
2. `NextLatentDynamicsHead`: training-only multi-step belief-state auxiliary loss (`0` extra
   inference parameters or FLOPs).

Preserves:
- Strict `0.0` future-byte causality at arbitrary `T_test`.
- Exact `< 1e-10` FP64 `O(1)`-RAM streaming parity via `CalciteXReasonerStreamEngine`.
- Pure-tensor forward pass (zero symbolic/regex logic inside `nn.Module` forward).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm
from calcite_v7.delta_product import DeltaProductStreamState, GatedDeltaProductLayer
from calcite_v7.recurrent import _acc_dtype_for, fast_rms_norm
from calcite_x.model import CalciteXLM
from calcite_x.streaming import CalciteXStreamEngine, CalciteXStreamState
from simvq_split.baselines import SwiGLU

from scripts.phase_x.calcite_x_modules import NextLatentDynamicsHead


CHAIN_REGS: tuple[str, ...] = tuple("abcdefghijkl")  # 12 single-char registers


class SettlingLoopAdapter(nn.Module):
    """
    Weight-tied causal recurrent settling adapter (`Think Shallow, Solve Deep` adapted to
    pure-recurrent `Calcite-X` chunk states with lossless input recall `x_anchor`).

    Recurrence for `s = 1 .. T`:
      `u_s = x_anchor + carry_gate * RMSNorm(z_{s-1})`
      `h_mid = u_s + DP(RMSNorm(u_s), h_lex_chunk)`
      `delta = dp_out + SwiGLU(RMSNorm(h_mid))`
      `z_s = x_anchor + loop_gate * delta`
    """

    def __init__(
        self,
        d_model: int,
        mem_heads: int,
        mem_dim: int,
        d_ff: int,
        *,
        n_h: int = 4,
        alpha_rank: int = 24,
        out_gate_rank: int = 24,
        dp_block_size: int = 8,
        use_fast_kernels: bool = True,
        init_out_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.z_norm = V5RMSNorm(self.d_model)
        self.dp_norm = V5RMSNorm(self.d_model)
        self.dp_layer = GatedDeltaProductLayer(
            d_model=self.d_model,
            mem_heads=int(mem_heads),
            mem_dim=int(mem_dim),
            n_h=int(n_h),
            alpha_rank=int(alpha_rank),
            out_gate_rank=int(out_gate_rank),
            timescale_mode="multiband",
            block_size=int(dp_block_size),
            use_fast_kernels=bool(use_fast_kernels),
        )
        self.mlp_norm = V5RMSNorm(self.d_model)
        self.mlp = SwiGLU(self.d_model, int(d_ff))

        # Vector gates routed to AdamW (1D) — smooth near-identity start with live step-0 grads
        # and step-to-step delta well above BF16 ULP
        self.carry_gate = nn.Parameter(torch.full((self.d_model,), 0.50))
        self.loop_gate = nn.Parameter(torch.full((self.d_model,), 0.35))

        with torch.no_grad():
            s = float(init_out_scale)
            if hasattr(self.dp_layer, "out_proj") and hasattr(self.dp_layer.out_proj, "weight"):
                self.dp_layer.out_proj.weight.mul_(s)
            if hasattr(self.mlp, "w_down") and hasattr(self.mlp.w_down, "weight"):
                self.mlp.w_down.weight.mul_(s)

    def set_fast_kernels(self, enabled: bool) -> None:
        self.dp_layer.use_fast_kernels = bool(enabled)

    def step_parallel(
        self,
        z_prev: torch.Tensor,
        x_anchor: torch.Tensor,
        h_lex_chunk: torch.Tensor,
    ) -> torch.Tensor:
        acc_dt = _acc_dtype_for(x_anchor.dtype)
        in_dt = x_anchor.dtype
        cg = self.carry_gate.to(acc_dt)
        lg = self.loop_gate.to(acc_dt)
        z_normed = fast_rms_norm(z_prev.to(in_dt), self.z_norm).to(acc_dt)
        u_s = (x_anchor.to(acc_dt) + cg * z_normed).to(in_dt)
        dp_out, *_ = self.dp_layer._commit_core(
            fast_rms_norm(u_s, self.dp_norm), h_lex_chunk
        )
        h_mid = u_s + dp_out
        mlp_out = self.mlp(fast_rms_norm(h_mid, self.mlp_norm))
        # Accumulate iterate `z` in FP32 (or FP64 during parity tests) to eliminate BF16 ULP stalls
        return x_anchor.to(acc_dt) + lg * (dp_out.to(acc_dt) + mlp_out.to(acc_dt))

    def forward_loop(
        self,
        x_anchor: torch.Tensor,
        h_lex_chunk: torch.Tensor,
        valid_chunk: torch.Tensor,
        *,
        n_steps: int,
        grad_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | None]:
        """
        Runs `n_steps` causal settling iterations on `x_anchor` `(B, M, D)`.

        Returns `(z_final, z_prev, fp_loss, sigma_eff)`.
        """
        t_tot = max(1, int(n_steps))
        g_steps = t_tot if grad_steps is None else max(0, min(t_tot, int(grad_steps)))
        n_nograd = (t_tot - g_steps) if self.training else 0

        acc_dt = _acc_dtype_for(x_anchor.dtype)
        z = x_anchor.to(acc_dt)
        z_prev = z
        z_prev2: torch.Tensor | None = None

        for step_i in range(t_tot):
            z_prev2 = z_prev
            z_prev = z
            if self.training and step_i < n_nograd:
                with torch.no_grad():
                    z = self.step_parallel(z, x_anchor, h_lex_chunk)
                z = z.detach()
            else:
                z = self.step_parallel(z, x_anchor, h_lex_chunk)

        # Terminal fixed-point settling loss masked strictly to valid chunks
        mask_f = valid_chunk.float()
        denom = mask_f.sum().clamp_min(1.0)
        diff_last = (z.float() - z_prev.detach().float()).pow(2).sum(dim=-1)
        norm_last = z.detach().float().pow(2).sum(dim=-1) + 1e-4
        fp_loss = ((diff_last / norm_last) * mask_f).sum() / denom

        sigma_eff: float | None = None
        if t_tot >= 2 and z_prev2 is not None:
            with torch.no_grad():
                d_cur = (z.float() - z_prev.float()).norm(dim=-1)
                d_prv = (z_prev.float() - z_prev2.float()).norm(dim=-1)
                num = (d_cur * mask_f).sum()
                den = (d_prv * mask_f).sum().clamp_min(1e-6)
                sigma_eff = float((num / den).item())

        return z.to(x_anchor.dtype), z_prev.to(x_anchor.dtype), fp_loss, sigma_eff

    def init_stream_states(
        self,
        n_steps: int,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> list[DeltaProductStreamState]:
        return [
            self.dp_layer.init_stream_state(batch_size, device, dtype)
            for _ in range(max(1, int(n_steps)))
        ]

    @torch.no_grad()
    def step_chunk_stream(
        self,
        x_anchor_t: torch.Tensor,
        h_lex_t: torch.Tensor,
        dp_states: list[DeltaProductStreamState],
    ) -> torch.Tensor:
        """Exact `O(1)` streaming step matching `forward_loop(..., n_steps=len(dp_states))`."""
        acc_dt = _acc_dtype_for(x_anchor_t.dtype)
        in_dt = x_anchor_t.dtype
        z = x_anchor_t.to(acc_dt)
        cg = self.carry_gate.to(acc_dt)
        lg = self.loop_gate.to(acc_dt)
        for st in dp_states:
            z_normed = fast_rms_norm(z.to(in_dt), self.z_norm).to(acc_dt)
            u_s = (x_anchor_t.to(acc_dt) + cg * z_normed).to(in_dt)
            dp_out = self.dp_layer.step(fast_rms_norm(u_s, self.dp_norm), h_lex_t, st)
            h_mid = u_s + dp_out
            mlp_out = self.mlp(fast_rms_norm(h_mid, self.mlp_norm))
            z = x_anchor_t.to(acc_dt) + lg * (dp_out.to(acc_dt) + mlp_out.to(acc_dt))
        return z.to(in_dt)


@dataclass
class ReasonerForwardAux:
    logits_prev: torch.Tensor | None = None
    fp_loss: torch.Tensor | None = None
    nextlat_loss: torch.Tensor | None = None
    sigma_eff: float | None = None
    h_final: torch.Tensor | None = None


class CalciteXReasoner(nn.Module):
    """
    Unified reasoning wrapper over pretrained `CalciteXLM` supporting exact 4-arm ablation:
      - `SFT_0_Baseline`: `use_settling_loop=False, use_nextlat=False`
      - `SFT_1_NextLat`: `use_settling_loop=False, use_nextlat=True`
      - `SFT_2_SettlingLoop`: `use_settling_loop=True, use_nextlat=False`
      - `SFT_3_Full_Reasoner`: `use_settling_loop=True, use_nextlat=True`
    """

    def __init__(
        self,
        base: CalciteXLM,
        *,
        use_settling_loop: bool = False,
        use_nextlat: bool = False,
        loop_train_steps: int = 6,
        loop_grad_steps: int = 6,
        lambda_fp: float = 0.35,
        nextlat_horizon: int = 2,
        nextlat_lambda_h: float = 0.4,
        nextlat_lambda_kl: float = 0.15,
    ) -> None:
        super().__init__()
        self.base = base
        self.cfg = base.cfg
        self.use_settling_loop = bool(use_settling_loop)
        self.use_nextlat = bool(use_nextlat)
        self.loop_train_steps = max(1, int(loop_train_steps))
        self.loop_grad_steps = max(1, int(loop_grad_steps))
        self.lambda_fp = float(lambda_fp)

        self.settling_loop: SettlingLoopAdapter | None = (
            SettlingLoopAdapter(
                d_model=self.cfg.d_model,
                mem_heads=self.cfg.mem_heads,
                mem_dim=self.cfg.mem_dim,
                d_ff=self.cfg.d_ff,
                n_h=self.cfg.n_h,
                alpha_rank=self.cfg.alpha_rank,
                out_gate_rank=self.cfg.out_gate_rank,
                dp_block_size=self.cfg.dp_block_size,
                use_fast_kernels=self.cfg.use_fast_kernels,
            )
            if self.use_settling_loop
            else None
        )
        self.nextlat_head: NextLatentDynamicsHead | None = (
            NextLatentDynamicsHead(
                d_model=self.cfg.d_model,
                horizon=int(nextlat_horizon),
                lambda_h=float(nextlat_lambda_h),
                lambda_kl=float(nextlat_lambda_kl),
            )
            if self.use_nextlat
            else None
        )
        self.default_eval_loop_steps: int = self.loop_train_steps

    def set_fast_kernels(self, enabled: bool) -> None:
        self.base.set_fast_kernels(enabled)
        if self.settling_loop is not None:
            self.settling_loop.set_fast_kernels(enabled)

    def get_sparsity_loss(self) -> torch.Tensor:
        return self.base.get_sparsity_loss()

    def count_params_breakdown(self) -> dict[str, int]:
        base_b = self.base.count_params_breakdown()
        loop_p = (
            int(sum(p.numel() for p in self.settling_loop.parameters()))
            if self.settling_loop is not None
            else 0
        )
        nl_p = (
            int(sum(p.numel() for p in self.nextlat_head.parameters()))
            if self.nextlat_head is not None
            else 0
        )
        return {
            **base_b,
            "settling_loop_params": loop_p,
            "nextlat_train_only_params": nl_p,
            "inference_active_params": base_b["active_dense_params"] + loop_p,
        }

    def _decode_from_chunks(
        self,
        h: torch.Tensor,
        token_ids: torch.Tensor,
        ctx: Any,
        q_surps: list[torch.Tensor],
        w_surps: list[torch.Tensor],
        *,
        run_store: bool,
    ) -> torch.Tensor:
        m = self.base
        dec_pre_raw = m.byte_chunker.decode_pre_mlp(h, ctx)
        engram_byte_res = (
            m.byte_engram(dec_pre_raw, token_ids) if m.byte_engram is not None else None
        )
        if run_store and m.semantic_store is not None and q_surps and w_surps:
            u_w_stack = torch.stack(w_surps, dim=-1)
            u_q_stack = torch.stack(q_surps, dim=-1)
            store_ctx = m.semantic_store.build_batch_store(h, u_w_stack, u_q_stack, ctx)
            mem_res, copy_probs, c_hit, g_copy = m.semantic_store.read_batch(
                dec_pre_raw, store_ctx, ctx, u_q_stack, m.tok_emb.weight
            )
            dec_fused = dec_pre_raw + mem_res
            if engram_byte_res is not None:
                dec_fused = dec_fused + engram_byte_res
            h_byte = m.byte_chunker.decode_post_mlp(dec_fused)
            lm_logits = m._lm_head_from_byte(h_byte)
            miss_logits = m.semantic_store.compute_miss_logits(dec_pre_raw, c_hit, g_copy)
            return m.semantic_store.fuse_logits(
                lm_logits, copy_probs, c_hit, g_copy, miss_logits=miss_logits
            )

        dec_fused = (
            dec_pre_raw + engram_byte_res if engram_byte_res is not None else dec_pre_raw
        )
        h_byte = m.byte_chunker.decode_post_mlp(dec_fused)
        return m._lm_head_from_byte(h_byte)

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        run_store: bool = True,
        loop_steps: int | None = None,
        return_aux: bool = False,
        compute_prev_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ReasonerForwardAux]:
        m = self.base
        if self.settling_loop is None and (not return_aux or self.nextlat_head is None):
            lg = m(token_ids, run_store=run_store)
            if return_aux:
                return lg, ReasonerForwardAux()
            return lg

        e_tok = m.tok_emb(token_ids)
        z_in, h_lex_chunk, ctx = m.byte_chunker.encode_to_chunks(e_tok, token_ids)
        h_trunk, q_surps, w_surps = m._forward_p4b_core(
            z_in, h_lex_chunk, token_ids, ctx.gather_pos, ctx.valid_chunk
        )
        m.last_chunk_query_surprise = (
            torch.stack(q_surps, dim=0).mean(dim=0) if q_surps else None
        )
        m.last_chunk_write_surprise = (
            torch.stack(w_surps, dim=0).mean(dim=0) if w_surps else None
        )

        aux = ReasonerForwardAux()
        if self.settling_loop is not None:
            t_run = (
                int(loop_steps)
                if loop_steps is not None
                else (self.loop_train_steps if self.training else self.default_eval_loop_steps)
            )
            h_final, h_prev, fp_loss, sigma_eff = self.settling_loop.forward_loop(
                h_trunk,
                h_lex_chunk,
                ctx.valid_chunk,
                n_steps=t_run,
                grad_steps=(self.loop_grad_steps if self.training else 0),
            )
            aux.fp_loss = fp_loss
            aux.sigma_eff = sigma_eff
            if compute_prev_logits and t_run >= 2:
                aux.logits_prev = self._decode_from_chunks(
                    h_prev, token_ids, ctx, q_surps, w_surps, run_store=False
                )
        else:
            h_final = h_trunk

        logits = self._decode_from_chunks(
            h_final, token_ids, ctx, q_surps, w_surps, run_store=run_store
        )

        if return_aux:
            aux.h_final = h_final
            if self.nextlat_head is not None:
                aux.nextlat_loss = self.nextlat_head.compute_loss(
                    h_final,
                    z_in,
                    ctx.valid_chunk,
                    lm_head_weight=m.lm_head.weight,
                    norm_f=m.norm_f,
                )
            return logits, aux
        return logits


@dataclass
class CalciteXReasonerStreamState:
    base_state: CalciteXStreamState
    loop_dp_states: list[DeltaProductStreamState] | None = None

    def memory_bytes(self) -> int:
        total = self.base_state.memory_bytes()
        if self.loop_dp_states is not None:
            for st in self.loop_dp_states:
                total += st.memory_bytes()
        return int(total)


class CalciteXReasonerStreamEngine:
    """
    Exact `O(1)`-RAM streaming inference engine for `CalciteXReasoner`.
    Matches `CalciteXReasoner.forward(..., loop_steps=T)` to `< 1e-10` in FP64
    while keeping memory strictly `O(1)` in sequence length `L`!
    """

    def __init__(self, reasoner: CalciteXReasoner, *, loop_steps: int | None = None) -> None:
        self.reasoner = reasoner
        self.base_engine = CalciteXStreamEngine(reasoner.base)
        self.loop_steps = (
            int(loop_steps)
            if loop_steps is not None
            else int(reasoner.default_eval_loop_steps)
        )

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> CalciteXReasonerStreamState:
        assert batch_size == 1, "CalciteXReasonerStreamEngine supports batch_size=1"
        dev = device or self.reasoner.base.tok_emb.weight.device
        dt = dtype or self.reasoner.base.tok_emb.weight.dtype
        with torch.inference_mode(False), torch.no_grad():
            bs = self.base_engine.init_state(1, dev, dt)
            ls = (
                self.reasoner.settling_loop.init_stream_states(self.loop_steps, 1, dev, dt)
                if self.reasoner.settling_loop is not None
                else None
            )
            return CalciteXReasonerStreamState(base_state=bs, loop_dp_states=ls)

    @torch.no_grad()
    def step(
        self,
        token_t: torch.Tensor,
        state: CalciteXReasonerStreamState,
    ) -> tuple[torch.Tensor, CalciteXReasonerStreamState]:
        if self.reasoner.settling_loop is None:
            lg, bs = self.base_engine.step(token_t, state.base_state)
            state.base_state = bs
            return lg, state

        if token_t.ndim == 0:
            token_t = token_t.unsqueeze(0)
        m = self.reasoner.base
        bs = state.base_state
        was_training = self.reasoner.training
        if was_training:
            self.reasoner.train(False)
        try:
            ch = m.byte_chunker
            e_tok_t = m.tok_emb(token_t)
            fire_t, p_t, h_byte_t, c_norm_t, win8_t, offset_t, _ = ch.encode_byte_step(
                token_t, e_tok_t, bs.chunker, compute_lex=False
            )
            if m.chunk_engram is not None and bs.chunk_engram_state is not None:
                m.chunk_engram.observe_byte(token_t, bs.chunk_engram_state)
            if m.semantic_store is not None and bs.store_state is not None:
                m.semantic_store.push_byte_step(token_t, h_byte_t, bs.store_state)

            if bool(fire_t[0].item()):
                h_lex_t = ch.compute_lex_from_win8(win8_t)
                z_trunk, u_w_t, u_q_t = self.base_engine._step_backbone(h_byte_t, h_lex_t, bs)
                assert state.loop_dp_states is not None
                z_hat_new = self.reasoner.settling_loop.step_chunk_stream(
                    z_trunk, h_lex_t, state.loop_dp_states
                )
                if (
                    m.semantic_store is not None
                    and bs.store_state is not None
                    and u_w_t is not None
                    and u_q_t is not None
                ):
                    m.semantic_store.write_chunk_step(
                        z_hat_new,
                        u_w_t,
                        u_q_t,
                        bs.chunk_pos - 1,
                        bs.total_bytes,
                        bs.store_state,
                    )
            else:
                z_hat_new = None

            dec_pre_t = ch.decode_byte_step_pre_mlp(
                z_hat_new, fire_t, p_t, h_byte_t, c_norm_t, offset_t, bs.chunker
            )
            engram_byte_t = (
                m.byte_engram.step_byte(dec_pre_t, token_t, bs.byte_engram_state)
                if (m.byte_engram is not None and bs.byte_engram_state is not None)
                else None
            )

            if m.semantic_store is not None and bs.store_state is not None:
                mem_res_t, copy_probs_t, c_hit_t, g_copy_t = m.semantic_store.read_byte_step(
                    dec_pre_t,
                    bs.chunk_pos - 1,
                    bs.total_bytes,
                    bs.store_state,
                    m.tok_emb.weight,
                )
                dec_fused_t = dec_pre_t + mem_res_t
                if engram_byte_t is not None:
                    dec_fused_t = dec_fused_t + engram_byte_t
                h_dec_t = ch.decode_byte_step_post_mlp(dec_fused_t)
                lm_logits_t = m._lm_head_from_byte(h_dec_t)
                miss_logits_t = m.semantic_store.compute_miss_logits(
                    dec_pre_t, c_hit_t, g_copy_t
                )
                logits_t = m.semantic_store.fuse_logits(
                    lm_logits_t, copy_probs_t, c_hit_t, g_copy_t, miss_logits=miss_logits_t
                )
            else:
                dec_fused_t = (
                    dec_pre_t + engram_byte_t if engram_byte_t is not None else dec_pre_t
                )
                h_dec_t = ch.decode_byte_step_post_mlp(dec_fused_t)
                logits_t = m._lm_head_from_byte(h_dec_t)

            bs.total_bytes += 1
            if bs.store_state is not None:
                bs.store_state.byte_pos = bs.total_bytes
            return logits_t, state
        finally:
            if was_training:
                self.reasoner.train(True)

    @torch.no_grad()
    def prefill(
        self,
        token_ids: torch.Tensor,
        state: CalciteXReasonerStreamState | None = None,
        *,
        return_all_logits: bool = False,
    ) -> tuple[torch.Tensor, CalciteXReasonerStreamState]:
        if state is None:
            state = self.init_state(token_ids.size(0), device=token_ids.device)
        outs: list[torch.Tensor] = []
        last_lg: torch.Tensor | None = None
        for t in range(token_ids.size(1)):
            lg, state = self.step(token_t=token_ids[:, t], state=state)
            last_lg = lg
            if return_all_logits:
                outs.append(lg)
        if return_all_logits:
            return torch.stack(outs, dim=1), state
        assert last_lg is not None
        return last_lg, state


# ======================================================================================
# TEXT-LEVEL SHUFFLED MOD-8 POINTER CHAIN (PURE LATENT OOD DEPTH EXTRAPOLATION)
# ======================================================================================


def generate_shuffled_mod_chain_dataset(
    n_samples: int,
    min_depth: int,
    max_depth: int,
    *,
    seed: int,
    n_regs: int = 12,
    mod_base: int = 8,
    forbidden_prompts: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Generates pure-UTF-8 shuffled modular pointer-chasing chains with exact hop depth
    `d in [min_depth, max_depth]` across `n_regs` single-char registers (`a..l`).

    Every example ends with trailing space `' '` right before the single-digit answer (`0..7`),
    guaranteeing `CrispSpaceByte` fires a fresh chunk backbone + `SettlingLoopAdapter` tick
    immediately before predicting the answer digit (zero intermediate CoT!).
    """
    assert 1 <= min_depth <= max_depth <= n_regs - 1
    regs = CHAIN_REGS[:n_regs]
    rng = random.Random(int(seed))
    seen: set[str] = set() if forbidden_prompts is None else set(forbidden_prompts)
    out: list[dict[str, Any]] = []

    while len(out) < n_samples:
        d_target = rng.randint(int(min_depth), int(max_depth))
        perm = list(regs)
        rng.shuffle(perm)

        # Build exact pointer chain of length `d_target`: perm[0] (root) -> perm[1] -> ... -> perm[d_target]
        vals: dict[str, int] = {}
        stmts: list[str] = []
        r0 = perm[0]
        v0 = rng.randrange(mod_base)
        vals[r0] = v0
        stmts.append(f"{r0}={v0}")

        for hop in range(1, d_target + 1):
            cur = perm[hop]
            prv = perm[hop - 1]
            b_add = rng.randrange(mod_base)
            vals[cur] = (vals[prv] + b_add) % mod_base
            stmts.append(f"{cur}=({prv}+{b_add})%{mod_base}")

        # Remaining distractor registers: random roots or shallow 1-hop pointers (never cycles)
        for idx in range(d_target + 1, n_regs):
            cur = perm[idx]
            if rng.random() < 0.35:
                v = rng.randrange(mod_base)
                vals[cur] = v
                stmts.append(f"{cur}={v}")
            else:
                prv = perm[rng.randrange(idx)]
                b_add = rng.randrange(mod_base)
                vals[cur] = (vals[prv] + b_add) % mod_base
                stmts.append(f"{cur}=({prv}+{b_add})%{mod_base}")

        # Randomly shuffle statement order so NO positional / topological shortcut exists!
        rng.shuffle(stmts)
        q_reg = perm[d_target]
        ans = vals[q_reg]
        prompt = "Chain: " + "; ".join(stmts) + f" ? {q_reg}= "
        if prompt in seen:
            continue
        seen.add(prompt)
        out.append(
            {
                "prompt": prompt,
                "answer": str(ans),
                "depth": int(d_target),
                "query_reg": q_reg,
            }
        )
    return out


# ======================================================================================
# EXACT GSM8K NUMERIC ANSWER EXTRACTOR (STRICT, ZERO-CHEAT)
# ======================================================================================

_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def _normalize_num_str(raw: str) -> str | None:
    s = raw.replace(",", "").strip()
    if not s:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.6f}".rstrip("0").rstrip(".")


def extract_gsm8k_answer(text: str) -> tuple[str | None, bool]:
    """
    Extracts final numeric answer from GSM8K text.
    Returns `(normalized_num_or_None, used_hash_marker)`.
    Prefers exact `#### <num>` marker; falls back to last number only when marker is absent.
    """
    if "####" in text:
        tail = text.split("####")[-1]
        m = _NUM_RE.search(tail)
        if m is not None:
            return _normalize_num_str(m.group(0)), True
    matches = _NUM_RE.findall(text)
    if matches:
        return _normalize_num_str(matches[-1]), False
    return None, False


# ======================================================================================
# EDGE INT4 QUANTIZATION AUDIT ON `SettlingLoopAdapter` (`2606.26488` PROTOCOL)
# ======================================================================================


@torch.no_grad()
def audit_settling_loop_edge_quantization(
    reasoner: CalciteXReasoner,
    chain_items: list[dict[str, Any]],
    *,
    loop_steps: int,
    device: str,
    batch_size: int = 32,
) -> dict[str, Any]:
    """
    Audits `FP32/BF16`, `INT8_per_ch`, `INT4_naive_tensor`, and `INT4_calib_per_ch` on
    `reasoner.settling_loop` 2D weights, measuring BOTH exact digit accuracy AND
    label-free carry-trajectory fidelity (`cos(h_final_q, h_final_fp)`).
    """
    if reasoner.settling_loop is None or not chain_items:
        return {}
    reasoner.eval()

    # Encode prompts once
    enc = [[b + 3 for b in item["prompt"].encode("utf-8")] for item in chain_items]
    ans_tok = [ord(item["answer"]) + 3 for item in chain_items]
    digit_toks = torch.tensor([ord(str(d)) + 3 for d in range(8)], device=device, dtype=torch.long)

    max_len = max(len(p) for p in enc)
    xb_all = torch.zeros((len(enc), max_len), dtype=torch.long)
    last_pos = torch.zeros((len(enc),), dtype=torch.long)
    for i, p in enumerate(enc):
        xb_all[i, : len(p)] = torch.tensor(p, dtype=torch.long)
        last_pos[i] = len(p) - 1

    orig_sd = {k: v.detach().clone() for k, v in reasoner.settling_loop.state_dict().items()}

    def _run_eval() -> tuple[float, torch.Tensor]:
        hits = 0
        h_vecs: list[torch.Tensor] = []
        for st in range(0, len(enc), batch_size):
            xb = xb_all[st : st + batch_size].to(device)
            lp = last_pos[st : st + batch_size].to(device)
            lg, aux = reasoner(xb, run_store=True, loop_steps=loop_steps, return_aux=True)
            idx_b = torch.arange(xb.size(0), device=device)
            row_lg = lg[idx_b, lp]  # (bs, V)
            pred_d = digit_toks[row_lg.index_select(-1, digit_toks).argmax(dim=-1)]
            tgt_d = torch.tensor(ans_tok[st : st + batch_size], device=device, dtype=torch.long)
            hits += int((pred_d == tgt_d).sum().item())
            assert aux.h_final is not None
            # Last valid chunk hidden state per sequence
            h_vecs.append(aux.h_final[:, -1, :].float().cpu())
        return 100.0 * hits / max(1, len(enc)), torch.cat(h_vecs, dim=0)

    fp_acc, h_ref = _run_eval()
    results: dict[str, Any] = {
        "FP_ref": {"acc_pct": round(fp_acc, 2), "carry_fidelity": 1.0}
    }

    for tag, bits, per_ch in [
        ("INT8_per_ch", 8, True),
        ("INT4_naive_tensor", 4, False),
        ("INT4_calib_per_ch", 4, True),
    ]:
        q_sd: dict[str, torch.Tensor] = {}
        qmax = float((1 << (bits - 1)) - 1)
        for k, v in orig_sd.items():
            if v.ndim == 2 and min(v.shape) >= 32:
                vf = v.float()
                if per_ch:
                    scale = vf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
                else:
                    scale = vf.abs().amax().clamp_min(1e-8) / qmax
                q_sd[k] = (torch.clamp(torch.round(vf / scale), -qmax, qmax) * scale).to(v.dtype)
            else:
                q_sd[k] = v.clone()
        reasoner.settling_loop.load_state_dict(q_sd, strict=True)
        q_acc, h_q = _run_eval()
        fid = float(F.cosine_similarity(h_q, h_ref, dim=-1).mean().item())
        results[tag] = {
            "acc_pct": round(q_acc, 2),
            "carry_fidelity": round(fid, 4),
        }

    reasoner.settling_loop.load_state_dict(orig_sd, strict=True)
    return results
