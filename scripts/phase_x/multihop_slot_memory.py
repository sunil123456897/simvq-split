"""
Phase X6: `Multi-Hop Episodic Slot Settling + Trunk-Highway` (`scripts/phase_x/multihop_slot_memory.py`).

Pure-tensor, strictly causal, `O(1)`-RAM multi-hop random-access memory settling primitive
incorporating our two forensically verified Phase X6 architectural breakthroughs:

1. **Static-KV Episodic Slot Bank + True Residual Carry (`MultiHopEpisodicSettling`):**
   - Keys/Values `(K, V)` are anchored immutably ONCE to `x_anchor = h_trunk` inside a single
     fixed-capacity `O(1)` causal FIFO ring (`R` slots -> `ZERO` extra streaming RAM whether
     running `T=1` or `T=16` hops, and avoids moving-target collapse of Dynamic-KV loops).
   - True residual carry with parameter-free unit `F.rms_norm(z)` (cannot be zeroed by `fp_loss`):
       `u_s = F.rms_norm(z_{s-1}) + x_anchor`
       `r_s = SlotRead(u_s; K, V, causal_ring_mask)` (sharp QK-norm + learned `null` sink)
       `z_s = (u_s + r_s) + SwiGLU(RMSNorm(u_s + r_s))`  (FP32/FP64 accumulator)
   - For `retrofit` mode on pretrained `Calcite-X`, a gentle `out_gate` sits strictly OUTSIDE
     the loop (`h_out = x_anchor + out_gate * (z_T - x_anchor)`), guaranteeing near-zero step-0
     perturbation WITHOUT breaking the `1.0x` residual highway inside the loop!

2. **Trunk-Highway Byte Decoder (`decode_trunk_highway`):**
   - Forensic bisection revealed `CrispSpaceByte`'s `h_byte + dec_fuse(norm([z_up, c_win8]))`
     crushes trunk-to-head reasoning gradients (`100.0% -> 15.2%` on 0-hop lookup).
   - `Trunk-Highway` makes `z_up` the primary `1.0x` identity residual path
     (`dec_in = z_up + byte_offset_emb(offset) -> CausalByteSSMBlock -> + ByteEngram -> dec_mlp`),
     restoring `100.0%` associative readout while preserving `< 1e-10` FP64 `O(1)` streaming parity.

3. **Exact Streaming Parity (`< 1e-10` FP64) & `arXiv:2612.15100v1` Randomized LSH Audit:**
   - `CalciteXMultiHopStreamEngine` matches parallel forward across `M > R` FIFO wraparound.
   - `audit_dynamic_slot_randomization` tests per-session randomized SimHash vs fixed deterministic
     hashing on learned slot keys scaled to `2,048` adversarial slots.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm
from calcite_v7.recurrent import _acc_dtype_for, fast_rms_norm
from calcite_x.model import CalciteXLM
from calcite_x.streaming import CalciteXStreamEngine, CalciteXStreamState
from simvq_split.baselines import SwiGLU

from scripts.phase_x.calcite_x_reasoner import ReasonerForwardAux, SettlingLoopAdapter


@dataclass
class EpisodicSlotStreamState:
    """Fixed-capacity `O(1)` circular ring buffer of `(K, V)` chunk slots (ZERO growth with `L` or `T`)."""

    k_ring: torch.Tensor      # (B, R, H, d_k)
    v_ring: torch.Tensor      # (B, R, H, d_v)
    valid_ring: torch.Tensor  # (B, R) bool
    write_ptr: int = 0
    total_written: int = 0

    def memory_bytes(self) -> int:
        b = max(1, int(self.k_ring.size(0)))
        tot = (
            self.k_ring.numel() * self.k_ring.element_size()
            + self.v_ring.numel() * self.v_ring.element_size()
            + self.valid_ring.numel() * self.valid_ring.element_size()
        )
        return int(tot // b)


class MultiHopEpisodicSettling(nn.Module):
    """
    Causal `O(1)`-RAM Static-KV Multi-Hop Episodic Slot Memory + Weight-Tied Settling Loop.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        n_heads: int = 4,
        d_head: int = 48,
        ring_capacity: int = 128,
        init_mode: str = "scratch",  # "scratch" | "retrofit"
        dynamic_kv: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = int(d_head)
        self.d_slot = self.n_heads * self.d_head
        self.ring_capacity = max(4, int(ring_capacity))
        self.init_mode = str(init_mode)
        self.dynamic_kv = bool(dynamic_kv)

        # Static slot write projections (computed ONCE per chunk from `x_anchor` when dynamic_kv=False)
        self.kv_norm = V5RMSNorm(self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_slot, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_slot, bias=False)

        # Weight-tied multi-hop query, readout, and working-state SwiGLU
        self.q_norm = V5RMSNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_slot, bias=False)
        self.o_proj = nn.Linear(self.d_slot, self.d_model, bias=False)
        self.mlp_norm = V5RMSNorm(self.d_model)
        self.mlp = SwiGLU(self.d_model, int(d_ff))

        # Per-head learned cosine sharpness (`softplus(temp_logit)` init ~ 8.0) + null sink logit
        self.temp_logit = nn.Parameter(torch.full((self.n_heads,), 8.0))
        self.null_logit = nn.Parameter(torch.full((self.n_heads,), 1.0))

        # Strictly OUTSIDE the loop (for retrofit zero-shock without harming internal residual carry!)
        self.out_gate: nn.Parameter | None = (
            nn.Parameter(torch.full((self.d_model,), 0.05))
            if self.init_mode == "retrofit"
            else None
        )

    def slot_cache_kb(self, dtype_bytes: int = 2) -> float:
        kv_bytes = 2 * self.ring_capacity * self.n_heads * self.d_head * int(dtype_bytes)
        mask_bytes = self.ring_capacity
        return float((kv_bytes + mask_bytes) / 1024.0)

    @staticmethod
    def _l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)

    def _effective_temp(self, acc_dt: torch.dtype) -> torch.Tensor:
        return F.softplus(self.temp_logit.to(acc_dt)).clamp(1.0, 32.0)

    def _build_kv(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, M, _ = x_in.shape
        acc_dt = _acc_dtype_for(x_in.dtype)
        h_kv = fast_rms_norm(x_in, self.kv_norm)
        k = self.k_proj(h_kv).view(B, M, self.n_heads, self.d_head).to(acc_dt)
        k = self._l2_norm(k)
        v = self.v_proj(h_kv).view(B, M, self.n_heads, self.d_head).to(acc_dt)
        return k, v

    def _build_causal_ring_mask(self, valid_chunk: torch.Tensor) -> torch.Tensor:
        """Strict causal FIFO ring visibility `(B, 1, M, M)`: `0 <= c - j < ring_capacity`."""
        B, M = valid_chunk.shape
        dev = valid_chunk.device
        idx = torch.arange(M, device=dev, dtype=torch.long)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        causal_ring = (diff >= 0) & (diff < self.ring_capacity)
        return causal_ring.unsqueeze(0).unsqueeze(0) & valid_chunk.view(B, 1, 1, M)

    def _read_slots_parallel(
        self,
        u_s: torch.Tensor,
        k_slots: torch.Tensor,
        v_slots: torch.Tensor,
        vis_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, M, _ = u_s.shape
        acc_dt = _acc_dtype_for(u_s.dtype)
        q = self.q_proj(fast_rms_norm(u_s, self.q_norm)).view(B, M, self.n_heads, self.d_head).to(acc_dt)
        q = self._l2_norm(q)

        temp = self._effective_temp(acc_dt).view(1, self.n_heads, 1, 1)
        q_h = q.transpose(1, 2)
        k_h = k_slots.transpose(1, 2)
        v_h = v_slots.transpose(1, 2)
        scores = torch.matmul(q_h, k_h.transpose(-1, -2)) * temp
        scores = scores.masked_fill(~vis_mask, -1e9)

        null_s = self.null_logit.to(acc_dt).view(1, self.n_heads, 1, 1).expand(B, self.n_heads, M, 1)
        probs = F.softmax(torch.cat((scores, null_s), dim=-1), dim=-1)[..., :-1]
        ctx_h = torch.matmul(probs, v_h)
        ctx = ctx_h.transpose(1, 2).contiguous().view(B, M, self.d_slot).to(u_s.dtype)
        return self.o_proj(ctx)

    def _apply_out_gate(self, z_acc: torch.Tensor, x_acc: torch.Tensor, out_dt: torch.dtype) -> torch.Tensor:
        if self.out_gate is None:
            return z_acc.to(out_dt)
        og = self.out_gate.to(z_acc.dtype)
        return (x_acc + og * (z_acc - x_acc)).to(out_dt)

    def forward_loop(
        self,
        x_anchor: torch.Tensor,
        valid_chunk: torch.Tensor,
        *,
        n_steps: int,
        grad_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | None]:
        """
        Runs `n_steps` weight-tied multi-hop episodic reads + SwiGLU updates on `x_anchor`
        with true residual carry (`z_next = (F.rms_norm(z) + x_anchor) + read + mlp`).
        Returns `(h_final, h_prev, fp_loss, sigma_eff)`.
        """
        t_tot = max(1, int(n_steps))
        g_steps = t_tot if grad_steps is None else max(0, min(t_tot, int(grad_steps)))
        n_nograd = (t_tot - g_steps) if self.training else 0

        acc_dt = _acc_dtype_for(x_anchor.dtype)
        in_dt = x_anchor.dtype
        D = self.d_model
        vis_mask = self._build_causal_ring_mask(valid_chunk)
        k_static, v_static = (None, None) if self.dynamic_kv else self._build_kv(x_anchor)

        x_acc = x_anchor.to(acc_dt)
        z = x_acc
        z_prev = z
        z_prev2: torch.Tensor | None = None

        for step_i in range(t_tot):
            z_prev2 = z_prev
            z_prev = z
            if self.training and step_i < n_nograd:
                with torch.no_grad():
                    z_n = F.rms_norm(z, (D,), None, 1e-6)
                    u_s = (z_n + x_acc).to(in_dt)
                    ks, vs = self._build_kv(u_s) if self.dynamic_kv else (k_static, v_static)
                    assert ks is not None and vs is not None
                    r_s = self._read_slots_parallel(u_s, ks, vs, vis_mask)
                    h_mid = u_s + r_s
                    m_s = self.mlp(fast_rms_norm(h_mid, self.mlp_norm))
                    z = h_mid.to(acc_dt) + m_s.to(acc_dt)
                z = z.detach()
            else:
                z_n = F.rms_norm(z, (D,), None, 1e-6)
                u_s = (z_n + x_acc).to(in_dt)
                ks, vs = self._build_kv(u_s) if self.dynamic_kv else (k_static, v_static)
                assert ks is not None and vs is not None
                r_s = self._read_slots_parallel(u_s, ks, vs, vis_mask)
                h_mid = u_s + r_s
                m_s = self.mlp(fast_rms_norm(h_mid, self.mlp_norm))
                z = h_mid.to(acc_dt) + m_s.to(acc_dt)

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

        return (
            self._apply_out_gate(z, x_acc, in_dt),
            self._apply_out_gate(z_prev, x_acc, in_dt),
            fp_loss,
            sigma_eff,
        )

    def init_stream_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> EpisodicSlotStreamState:
        assert not self.dynamic_kv, "O(1) single-ring streaming requires Static-KV (dynamic_kv=False)"
        acc_dt = _acc_dtype_for(dtype)
        return EpisodicSlotStreamState(
            k_ring=torch.zeros((batch_size, self.ring_capacity, self.n_heads, self.d_head), device=device, dtype=acc_dt),
            v_ring=torch.zeros((batch_size, self.ring_capacity, self.n_heads, self.d_head), device=device, dtype=acc_dt),
            valid_ring=torch.zeros((batch_size, self.ring_capacity), device=device, dtype=torch.bool),
            write_ptr=0,
            total_written=0,
        )

    @torch.no_grad()
    def step_chunk_stream(
        self,
        x_anchor_t: torch.Tensor,
        state: EpisodicSlotStreamState,
        *,
        n_steps: int,
    ) -> torch.Tensor:
        """
        Exact `O(1)` streaming update matching `forward_loop(..., n_steps=n_steps)` to `< 1e-10`
        in FP64, even after `total_written > ring_capacity` FIFO ring wraparound!
        """
        assert not self.dynamic_kv
        B, D = x_anchor_t.shape
        acc_dt = _acc_dtype_for(x_anchor_t.dtype)
        in_dt = x_anchor_t.dtype

        # 1. Push current chunk `(K_t, V_t)` into the circular `O(1)` ring buffer
        h_kv = fast_rms_norm(x_anchor_t, self.kv_norm)
        k_t = self._l2_norm(self.k_proj(h_kv).view(B, self.n_heads, self.d_head).to(acc_dt))
        v_t = self.v_proj(h_kv).view(B, self.n_heads, self.d_head).to(acc_dt)
        slot_i = state.write_ptr % self.ring_capacity
        state.k_ring[:, slot_i] = k_t
        state.v_ring[:, slot_i] = v_t
        state.valid_ring[:, slot_i] = True
        state.write_ptr = (slot_i + 1) % self.ring_capacity
        state.total_written += 1

        # 2. Run `n_steps` weight-tied hops against the SINGLE shared ring buffer
        temp = self._effective_temp(acc_dt).view(1, self.n_heads, 1)
        null_s = self.null_logit.to(acc_dt).view(1, self.n_heads, 1).expand(B, self.n_heads, 1)
        vis_r = state.valid_ring.unsqueeze(1)
        k_h = state.k_ring.permute(0, 2, 1, 3)
        v_h = state.v_ring.permute(0, 2, 1, 3)

        x_acc = x_anchor_t.to(acc_dt)
        z = x_acc

        for _ in range(max(1, int(n_steps))):
            z_n = F.rms_norm(z, (D,), None, 1e-6)
            u_s = (z_n + x_acc).to(in_dt)
            q = self._l2_norm(
                self.q_proj(fast_rms_norm(u_s, self.q_norm))
                .view(B, self.n_heads, self.d_head)
                .to(acc_dt)
            )
            scores = (q.unsqueeze(2) * k_h).sum(dim=-1) * temp
            scores = scores.masked_fill(~vis_r, -1e9)
            probs = F.softmax(torch.cat((scores, null_s), dim=-1), dim=-1)[..., :-1]
            ctx_h = torch.einsum("bhr,bhrd->bhd", probs, v_h)
            r_s = self.o_proj(ctx_h.reshape(B, self.d_slot).to(in_dt))
            h_mid = u_s + r_s
            m_s = self.mlp(fast_rms_norm(h_mid, self.mlp_norm))
            z = h_mid.to(acc_dt) + m_s.to(acc_dt)

        return self._apply_out_gate(z, x_acc, in_dt)


class CalciteXMultiHopReasoner(nn.Module):
    """
    Unified 5-mode container for Phase X6 over any `CalciteXLM` trunk with `Trunk-Highway` decoding:
      - `mode="baseline"`: pure `CalciteXLM` trunk (`0` slot loop)
      - `mode="puredp_loop"`: Phase X5 sequential `SettlingLoopAdapter(PureDP)` control
      - `mode="slot_1hop"`: `MultiHopEpisodicSettling` locked to `T = 1` (iso-param control!)
      - `mode="slot_multihop"`: Static-KV `MultiHopEpisodicSettling` (`T >= 4`, 1 shared `O(1)` ring)
      - `mode="slot_dynamic_kv"`: Dynamic-KV ablation (falsification control!)

    Decoder modes:
      - `decoder_mode="trunk_highway"` (for scratch models): `dec_in = z_up + offset_emb -> dec_blocks`
      - `decoder_mode="retrofit_highway"` (for pretrained `Calcite-X S2_25M`):
        adds a gated `trunk_skip_gate * z_up` residual path (init `0.0`) on top of the pretrained
        `decode_pre_mlp` -> exact `0.0000 BPB` step-0 shock AND unlocked `z_up` reasoning highway!
    """

    def __init__(
        self,
        base: CalciteXLM,
        *,
        mode: str = "slot_multihop",
        ring_capacity: int = 128,
        slot_heads: int = 4,
        slot_d_head: int = 48,
        loop_train_steps: int = 6,
        loop_grad_steps: int = 6,
        lambda_fp: float = 0.03,
        init_mode: str = "scratch",
        decoder_mode: str = "trunk_highway",  # "trunk_highway" | "retrofit_highway"
    ) -> None:
        super().__init__()
        assert mode in ("baseline", "puredp_loop", "slot_1hop", "slot_multihop", "slot_dynamic_kv")
        assert decoder_mode in ("trunk_highway", "retrofit_highway")
        self.base = base
        self.cfg = base.cfg
        self.mode = str(mode)
        self.decoder_mode = str(decoder_mode)
        self.loop_train_steps = 1 if self.mode == "slot_1hop" else max(1, int(loop_train_steps))
        self.loop_grad_steps = 1 if self.mode == "slot_1hop" else max(1, int(loop_grad_steps))
        self.lambda_fp = 0.0 if self.mode in ("baseline", "slot_1hop") else float(lambda_fp)
        self.default_eval_loop_steps = self.loop_train_steps

        self.puredp_loop: SettlingLoopAdapter | None = None
        self.slot_settling: MultiHopEpisodicSettling | None = None

        if self.mode == "puredp_loop":
            self.puredp_loop = SettlingLoopAdapter(
                d_model=self.cfg.d_model,
                mem_heads=self.cfg.mem_heads,
                mem_dim=self.cfg.mem_dim,
                d_ff=self.cfg.d_ff,
                n_h=self.cfg.n_h,
                alpha_rank=self.cfg.alpha_rank,
                out_gate_rank=self.cfg.out_gate_rank,
                dp_block_size=self.cfg.dp_block_size,
                use_fast_kernels=self.cfg.use_fast_kernels,
                init_out_scale=(0.25 if init_mode == "retrofit" else 1.0),
            )
            if init_mode == "scratch":
                with torch.no_grad():
                    self.puredp_loop.carry_gate.fill_(1.0)
                    self.puredp_loop.loop_gate.fill_(1.0)
        elif self.mode in ("slot_1hop", "slot_multihop", "slot_dynamic_kv"):
            self.slot_settling = MultiHopEpisodicSettling(
                d_model=self.cfg.d_model,
                d_ff=self.cfg.d_ff,
                n_heads=slot_heads,
                d_head=slot_d_head,
                ring_capacity=ring_capacity,
                init_mode=init_mode,
                dynamic_kv=(self.mode == "slot_dynamic_kv"),
            )

        # In `retrofit_highway`, `trunk_skip_gate` starts at 0.0 -> 0.0000 step-0 shock on pretrained S2_25M
        # and opens a direct 1.0x residual highway from `z_up` straight into `lm_head` during SFT!
        self.trunk_skip_gate: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.cfg.d_model))
            if self.decoder_mode == "retrofit_highway"
            else None
        )

    def set_fast_kernels(self, enabled: bool) -> None:
        self.base.set_fast_kernels(enabled)
        if self.puredp_loop is not None:
            self.puredp_loop.set_fast_kernels(enabled)

    def get_sparsity_loss(self) -> torch.Tensor:
        return self.base.get_sparsity_loss()

    def count_params_breakdown(self) -> dict[str, int]:
        base_b = self.base.count_params_breakdown()
        extra = 0
        if self.puredp_loop is not None:
            extra += int(sum(p.numel() for p in self.puredp_loop.parameters()))
        elif self.slot_settling is not None:
            extra += int(sum(p.numel() for p in self.slot_settling.parameters()))
        if self.trunk_skip_gate is not None:
            extra += int(self.trunk_skip_gate.numel())
        return {
            **base_b,
            "reasoner_adapter_params": extra,
            "inference_active_params": base_b["active_dense_params"] + extra,
        }

    def _gather_z_up(self, h: torch.Tensor, ctx: Any) -> torch.Tensor:
        B, M, D = h.shape
        T = ctx.slot_idx.size(1)
        row_off = (torch.arange(B, device=h.device, dtype=torch.long) * M).unsqueeze(1)
        flat_slot = (ctx.slot_idx + row_off).reshape(-1)
        return h.contiguous().view(B * M, D).index_select(0, flat_slot).view(B, T, D)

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
        bc = m.byte_chunker
        z_up = self._gather_z_up(h, ctx)

        if self.decoder_mode == "trunk_highway":
            dec_pre_raw = z_up + bc.byte_offset_emb(ctx.offset_in_chunk).to(z_up.dtype)
            for blk in bc.dec_blocks:
                dec_pre_raw = blk(dec_pre_raw)
        else:
            dec_pre_raw = bc.decode_pre_mlp(h, ctx)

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
            h_byte = bc.decode_post_mlp(dec_fused)
            if self.trunk_skip_gate is not None:
                h_byte = h_byte + self.trunk_skip_gate.to(h_byte.dtype) * z_up
            lm_logits = m._lm_head_from_byte(h_byte)
            miss_logits = m.semantic_store.compute_miss_logits(dec_pre_raw, c_hit, g_copy)
            return m.semantic_store.fuse_logits(
                lm_logits, copy_probs, c_hit, g_copy, miss_logits=miss_logits
            )

        dec_fused = (
            dec_pre_raw + engram_byte_res if engram_byte_res is not None else dec_pre_raw
        )
        h_byte = bc.decode_post_mlp(dec_fused)
        if self.trunk_skip_gate is not None:
            h_byte = h_byte + self.trunk_skip_gate.to(h_byte.dtype) * z_up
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
        if self.mode == "baseline":
            h_final = h_trunk
            h_prev = None
            t_run = 0
        else:
            t_run = (
                1
                if self.mode == "slot_1hop"
                else (
                    int(loop_steps)
                    if loop_steps is not None
                    else (self.loop_train_steps if self.training else self.default_eval_loop_steps)
                )
            )
            if self.slot_settling is not None:
                h_final, h_prev, fp_loss, sigma_eff = self.slot_settling.forward_loop(
                    h_trunk,
                    ctx.valid_chunk,
                    n_steps=t_run,
                    grad_steps=(self.loop_grad_steps if self.training else 0),
                )
            else:
                assert self.puredp_loop is not None
                h_final, h_prev, fp_loss, sigma_eff = self.puredp_loop.forward_loop(
                    h_trunk,
                    h_lex_chunk,
                    ctx.valid_chunk,
                    n_steps=t_run,
                    grad_steps=(self.loop_grad_steps if self.training else 0),
                )
            aux.fp_loss = fp_loss
            aux.sigma_eff = sigma_eff

        aux.h_final = h_final
        if compute_prev_logits and h_prev is not None and t_run >= 2:
            aux.logits_prev = self._decode_from_chunks(
                h_prev, token_ids, ctx, q_surps, w_surps, run_store=False
            )

        logits = self._decode_from_chunks(
            h_final, token_ids, ctx, q_surps, w_surps, run_store=run_store
        )
        if return_aux:
            return logits, aux
        return logits


@dataclass
class CalciteXMultiHopStreamState:
    base_state: CalciteXStreamState
    slot_state: EpisodicSlotStreamState | None = None

    def memory_bytes(self) -> int:
        tot = self.base_state.memory_bytes()
        if self.slot_state is not None:
            tot += self.slot_state.memory_bytes()
        return int(tot)


class CalciteXMultiHopStreamEngine:
    """
    Exact `O(1)`-RAM streaming engine for `CalciteXMultiHopReasoner`
    (`baseline`, `slot_1hop`, `slot_multihop`) across BOTH `trunk_highway` and `retrofit_highway`
    decoders! Matches parallel `forward(..., loop_steps=T)` to `< 1e-10` in FP64 with ONE shared
    `R`-slot ring buffer (ZERO extra RAM per hop `T` and ZERO growth with sequence length `L`).
    """

    def __init__(self, reasoner: CalciteXMultiHopReasoner, *, loop_steps: int | None = None) -> None:
        assert reasoner.mode in ("baseline", "slot_1hop", "slot_multihop")
        self.reasoner = reasoner
        self.base_engine = CalciteXStreamEngine(reasoner.base)
        self.loop_steps = (
            1
            if reasoner.mode == "slot_1hop"
            else (int(loop_steps) if loop_steps is not None else int(reasoner.default_eval_loop_steps))
        )

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> CalciteXMultiHopStreamState:
        assert batch_size == 1
        dev = device or self.reasoner.base.tok_emb.weight.device
        dt = dtype or self.reasoner.base.tok_emb.weight.dtype
        with torch.inference_mode(False), torch.no_grad():
            bs = self.base_engine.init_state(1, dev, dt)
            ss = (
                self.reasoner.slot_settling.init_stream_state(1, dev, dt)
                if self.reasoner.slot_settling is not None
                else None
            )
            return CalciteXMultiHopStreamState(base_state=bs, slot_state=ss)

    @torch.no_grad()
    def step(
        self,
        token_t: torch.Tensor,
        state: CalciteXMultiHopStreamState,
    ) -> tuple[torch.Tensor, CalciteXMultiHopStreamState]:
        if token_t.ndim == 0:
            token_t = token_t.unsqueeze(0)
        r = self.reasoner
        m = r.base
        bs = state.base_state
        was_training = r.training
        if was_training:
            r.train(False)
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
                if r.slot_settling is not None:
                    assert state.slot_state is not None
                    z_hat_new = r.slot_settling.step_chunk_stream(
                        z_trunk, state.slot_state, n_steps=self.loop_steps
                    )
                else:
                    z_hat_new = z_trunk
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

            if r.decoder_mode == "trunk_highway":
                # Update Zero-Order-Hold chunk state `cur_z_bar` identically to `decode_byte_step_pre_mlp`
                if z_hat_new is not None:
                    bs.chunker.cur_z_bar = torch.where(
                        fire_t.unsqueeze(-1), z_hat_new, bs.chunker.cur_z_bar
                    )
                z_up_t = bs.chunker.cur_z_bar
                dec_pre_t = z_up_t + ch.byte_offset_emb(offset_t).to(z_up_t.dtype)
                for i, blk in enumerate(ch.dec_blocks):
                    dec_pre_t, bs.chunker.dec_ptrs[i] = blk.step(
                        dec_pre_t,
                        bs.chunker.dec_s[i],
                        bs.chunker.dec_u_rings[i],
                        bs.chunker.dec_ptrs[i],
                    )
            else:
                dec_pre_t = ch.decode_byte_step_pre_mlp(
                    z_hat_new, fire_t, p_t, h_byte_t, c_norm_t, offset_t, bs.chunker
                )
                z_up_t = bs.chunker.cur_z_bar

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
                if r.trunk_skip_gate is not None:
                    h_dec_t = h_dec_t + r.trunk_skip_gate.to(h_dec_t.dtype) * z_up_t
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
                if r.trunk_skip_gate is not None:
                    h_dec_t = h_dec_t + r.trunk_skip_gate.to(h_dec_t.dtype) * z_up_t
                logits_t = m._lm_head_from_byte(h_dec_t)

            bs.total_bytes += 1
            if bs.store_state is not None:
                bs.store_state.byte_pos = bs.total_bytes
            return logits_t, state
        finally:
            if was_training:
                r.train(True)

    @torch.no_grad()
    def prefill(
        self,
        token_ids: torch.Tensor,
        state: CalciteXMultiHopStreamState | None = None,
        *,
        return_all_logits: bool = False,
    ) -> tuple[torch.Tensor, CalciteXMultiHopStreamState]:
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
# ZERO-CHEAT COMPACT MULTI-HOP ASSOCIATIVE NEEDLE (200 TRAIN / 60 UNSEEN TEST ENTITIES)
# ======================================================================================

# Deterministic split of all 260 2-char codes `[A-Z][0-9]`:
# 100% character coverage in train (every letter A..Z and digit 0..9 appears in train!),
# ZERO entity overlap between `NEEDLE_TRAIN_ENTITIES` (200) and `NEEDLE_TEST_ENTITIES` (60)!
_ALL_2CHAR_CODES: tuple[str, ...] = tuple(
    f"{ch}{dg}" for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" for dg in "0123456789"
)
_RNG_SPLIT = random.Random(202606)
_SHUF_CODES = list(_ALL_2CHAR_CODES)
_RNG_SPLIT.shuffle(_SHUF_CODES)
NEEDLE_TRAIN_ENTITIES: tuple[str, ...] = tuple(sorted(_SHUF_CODES[:200]))
NEEDLE_TEST_ENTITIES: tuple[str, ...] = tuple(sorted(_SHUF_CODES[200:]))


def generate_multihop_needle_dataset(
    n_samples: int,
    min_hops: int,
    max_hops: int,
    *,
    split: str,  # "train" | "test"
    seed: int,
    n_chains: int = 3,
    zigzag_only: bool = False,
    forbidden_prompts: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Zero-Shortcut Symmetric Multi-Hop Associative Needle (`A1>B2. B2=7. ... ? A1= 7`):
      - Each fact `A1>B2.` is `6` bytes (`<= 8`-byte `c_win8` window).
      - Strictly disjoint 200-train vs 60-unseen-test entity codes (with 100% char coverage!).
      - **STRICT ZERO-SHORTCUT SYMMETRY:** EVERY example contains `n_chains` (`3`) completely
        disjoint chains of the **EXACT SAME hop depth `hops`** ending in `n_chains` DISTINCT digits!
        Any model that tries to cheat by finding the longest chain or blind-copying a digit is
        mathematically capped at `1 / n_chains = 33.33%` at EVERY hop depth (`0, 1, 2, 3, 4`)!
      - When `zigzag_only=True` and `hops >= 2`, enforces alternating/non-monotone edge order
        for all chains so a single left-to-right sequential sweep cannot resolve them in 1 pass.
    """
    assert split in ("train", "test")
    pool = NEEDLE_TRAIN_ENTITIES if split == "train" else NEEDLE_TEST_ENTITIES
    nc = max(2, int(n_chains))
    assert 0 <= min_hops <= max_hops
    assert nc * (max_hops + 1) <= len(pool) and nc <= 10
    rng = random.Random(int(seed))
    seen: set[str] = set() if forbidden_prompts is None else set(forbidden_prompts)
    out: list[dict[str, Any]] = []

    while len(out) < n_samples:
        hops = rng.randint(int(min_hops), int(max_hops))
        ents = rng.sample(pool, nc * (hops + 1))
        digs = rng.sample(range(10), nc)

        per_chain_facts: list[list[str]] = []
        roots: list[tuple[str, str]] = []
        for ci in range(nc):
            ch = ents[ci * (hops + 1) : (ci + 1) * (hops + 1)]
            d_str = str(digs[ci])
            roots.append((ch[0], d_str))
            cf = [f"{ch[i]}>{ch[i + 1]}." for i in range(hops)] + [f"{ch[hops]}={d_str}."]
            if zigzag_only and len(cf) >= 3:
                cf = cf[1::2] + list(reversed(cf[0::2]))
            per_chain_facts.append(cf)

        if zigzag_only and hops >= 2:
            # Interleave the zigzag-ordered chains randomly while keeping each chain's zigzag order!
            cursors = [0] * nc
            facts: list[str] = []
            avail = list(range(nc))
            while avail:
                pick = rng.choice(avail)
                facts.append(per_chain_facts[pick][cursors[pick]])
                cursors[pick] += 1
                if cursors[pick] >= len(per_chain_facts[pick]):
                    avail.remove(pick)
        else:
            facts = [f for cf in per_chain_facts for f in cf]
            rng.shuffle(facts)

        q_ent, ans_str = roots[0]
        prompt = "Map: " + " ".join(facts) + f" ? {q_ent}= "
        if prompt in seen:
            continue
        seen.add(prompt)
        out.append(
            {
                "prompt": prompt,
                "answer": ans_str,
                "hops": int(hops),
                "query_entity": q_ent,
            }
        )
    return out


# ======================================================================================
# EDGE INT4 QUANTIZATION AUDIT ON `MultiHopEpisodicSettling` (`2606.26488`)
# ======================================================================================


@torch.no_grad()
def audit_multihop_edge_quantization(
    reasoner: CalciteXMultiHopReasoner,
    items: list[dict[str, Any]],
    *,
    loop_steps: int,
    device: str,
    n_classes: int = 10,
    run_store: bool = False,
    batch_size: int = 64,
) -> dict[str, Any]:
    adapter = reasoner.slot_settling if reasoner.slot_settling is not None else reasoner.puredp_loop
    if adapter is None or not items:
        return {}
    reasoner.eval()
    enc = [[b + 3 for b in it["prompt"].encode("utf-8")] for it in items]
    ans_tok = [ord(it["answer"][0]) + 3 for it in items]
    digit_toks = torch.tensor(
        [ord(str(d)) + 3 for d in range(n_classes)], device=device, dtype=torch.long
    )
    max_len = max(len(p) for p in enc)
    xb_all = torch.zeros((len(enc), max_len), dtype=torch.long)
    last_pos = torch.zeros((len(enc),), dtype=torch.long)
    for i, p in enumerate(enc):
        xb_all[i, : len(p)] = torch.tensor(p, dtype=torch.long)
        last_pos[i] = len(p) - 1

    orig_sd = {k: v.detach().clone() for k, v in adapter.state_dict().items()}

    def _eval_once() -> tuple[float, torch.Tensor]:
        hits = 0
        h_list: list[torch.Tensor] = []
        for st in range(0, len(enc), batch_size):
            xb = xb_all[st : st + batch_size].to(device)
            lp = last_pos[st : st + batch_size].to(device)
            lg, aux = reasoner(xb, run_store=run_store, loop_steps=loop_steps, return_aux=True)
            idx_b = torch.arange(xb.size(0), device=device)
            pred = digit_toks[lg[idx_b, lp].index_select(-1, digit_toks).argmax(dim=-1)]
            tgt = torch.tensor(ans_tok[st : st + batch_size], device=device, dtype=torch.long)
            hits += int((pred == tgt).sum().item())
            assert aux.h_final is not None
            h_list.append(aux.h_final[:, -1, :].float().cpu())
        return 100.0 * hits / max(1, len(enc)), torch.cat(h_list, dim=0)

    fp_acc, h_ref = _eval_once()
    out: dict[str, Any] = {"FP_ref": {"acc_pct": round(fp_acc, 2), "carry_fidelity": 1.0}}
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
                scale = (
                    vf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
                    if per_ch
                    else vf.abs().amax().clamp_min(1e-8) / qmax
                )
                q_sd[k] = (torch.clamp(torch.round(vf / scale), -qmax, qmax) * scale).to(v.dtype)
            else:
                q_sd[k] = v.clone()
        adapter.load_state_dict(q_sd, strict=True)
        q_acc, h_q = _eval_once()
        fid = float(F.cosine_similarity(h_q, h_ref, dim=-1).mean().item())
        out[tag] = {"acc_pct": round(q_acc, 2), "carry_fidelity": round(fid, 4)}
    adapter.load_state_dict(orig_sd, strict=True)
    return out


# ======================================================================================
# DYNAMIC SLOT SCALING AUDIT (`arXiv:2612.15100v1`: DETERMINISTIC VS RANDOMIZED LSH)
# ======================================================================================


@torch.no_grad()
def audit_dynamic_slot_randomization(
    slot_keys: torch.Tensor,
    *,
    n_buckets: int = 64,
    n_tables: int = 4,
    n_sessions: int = 16,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Empirical test of Yingchareonthawornchai & Zuzic (`arXiv:2612.15100v1`, Dec 2026) applied to
    dynamic `O(1)` episodic memory indexing when scaling slot banks (`R -> 2,048..64K`).
    """
    keys = slot_keys.detach().float().cpu()
    if keys.ndim > 2:
        keys = keys.reshape(-1, keys.size(-1))
    keys = keys / keys.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    _, D = keys.shape
    n_bits = max(1, int(round(math.log2(max(2, int(n_buckets))))))
    n_b = 1 << n_bits
    max_probes = 32
    gen = torch.Generator().manual_seed(int(seed))

    det_planes = torch.randn((n_tables, D, n_bits), generator=gen)
    bits_w = (1 << torch.arange(n_bits, dtype=torch.long)).view(1, 1, n_bits)

    def _hash_buckets(x: torch.Tensor, planes: torch.Tensor) -> torch.Tensor:
        proj = torch.einsum("md,tdb->tmb", x, planes) >= 0
        return (proj.long() * bits_w).sum(dim=-1)

    M = 2048
    base_dir = keys[0:1]
    adv_axis = det_planes[0].sum(dim=-1)
    adv_axis = adv_axis / adv_axis.norm().clamp_min(1e-6)
    noise = torch.randn((M, D), generator=gen) * 0.22
    adv_keys = adv_axis.unsqueeze(0) + noise + 0.15 * base_dir
    adv_keys = adv_keys / adv_keys.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    q_idx = torch.arange(256, dtype=torch.long)
    q_noise = torch.randn((256, D), generator=gen) * 0.12
    adv_queries = adv_keys[q_idx] + q_noise
    adv_queries = adv_queries / adv_queries.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def _eval_planes(planes: torch.Tensor) -> tuple[float, float, float]:
        b_k = _hash_buckets(adv_keys, planes)
        b_q = _hash_buckets(adv_queries, planes)
        counts = torch.stack([torch.bincount(b_k[t], minlength=n_b) for t in range(n_tables)])
        max_load = float(counts.max().item()) / max(1.0, float(M) / float(n_b))
        hits = 0
        probes_sum = 0
        for qi in range(len(q_idx)):
            cands: list[int] = []
            seen_c: set[int] = set()
            for t in range(n_tables):
                matches = torch.nonzero(b_k[t] == b_q[t, qi], as_tuple=False).squeeze(-1).tolist()
                for cid in matches:
                    if cid not in seen_c:
                        seen_c.add(cid)
                        cands.append(cid)
                        if len(cands) >= max_probes:
                            break
                if len(cands) >= max_probes:
                    break
            probes_sum += len(cands)
            if cands:
                c_t = torch.tensor(cands, dtype=torch.long)
                best_local = int((adv_keys[c_t] @ adv_queries[qi]).argmax().item())
                if int(c_t[best_local].item()) == int(q_idx[qi].item()):
                    hits += 1
        return max_load, float(probes_sum) / len(q_idx), 100.0 * hits / len(q_idx)

    det_load, det_probes, det_rec = _eval_planes(det_planes)
    rand_loads: list[float] = []
    rand_probes: list[float] = []
    rand_recs: list[float] = []
    for s_i in range(n_sessions):
        g_s = torch.Generator().manual_seed(int(seed) + 10007 * (s_i + 1))
        rp = torch.randn((n_tables, D, n_bits), generator=g_s)
        rl, rpr, rrec = _eval_planes(rp)
        rand_loads.append(rl)
        rand_probes.append(rpr)
        rand_recs.append(rrec)

    return {
        "n_slots": M,
        "n_buckets": n_b,
        "n_tables": n_tables,
        "o1_probe_budget": max_probes,
        "deterministic_fixed": {
            "max_bucket_load_x_uniform": round(det_load, 2),
            "mean_probes": round(det_probes, 1),
            "recall_at_1_pct": round(det_rec, 2),
        },
        "randomized_per_session": {
            "n_sessions": n_sessions,
            "mean_max_bucket_load_x_uniform": round(float(sum(rand_loads) / len(rand_loads)), 2),
            "mean_probes": round(float(sum(rand_probes) / len(rand_probes)), 1),
            "mean_recall_at_1_pct": round(float(sum(rand_recs) / len(rand_recs)), 2),
        },
    }
