"""
Calcite v7 H-Net Dynamic Byte Chunking (`calcite_v7/hnet_chunker.py`, Probe 4).

Replaces `CalciteV5Chunker`'s pre-frozen UTF-8 router, 8-byte hard concatenation, 4 dilated
depthwise convs, micro Byte-SWA(24), and `byte_offset_emb` with a single-phase end-to-end
H-Net (`arXiv:2507.07955`) front/back-end:
- Symmetric 2+2 `CausalByteSSMBlock` encoder/decoder (low-rank AdamW exponential decay gate
  + ShortConv4 + O(log L) associative doubling scan, `< 1e-12` FP64 streaming parity).
- Cosine-dissimilarity boundary router (`d_r=24`, 100% AdamW) + 1-line UTF-8 continuation mask
  (`0x80..0xBF`, `0.00%` mid-UTF8 cuts) + causal max-span safety guard.
- Exact H-Net EMA Smoothing dechunking + Straight-Through Estimator (STE) + Ratio Loss (Eq. 10).
- Optional `O(1)` 2/3-byte `ByteEngram` (`use_byte_engram=True/False`) for iso-parameter A/B.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.chunker import (
    ChunkContext,
    _depthwise_conv4_shift_add,
    _dw_conv4_step_circular,
)
from calcite_v5.norm import V5RMSNorm
from kernels.fast_calcite_swa_chunker import _compact_b_mask_zero_argsort_pytorch
from simvq_split.baselines import SwiGLU

from .fast_triton_ops import (
    ema_scan_triton,
    is_fast_triton_ops_available,
)
from .recurrent import _acc_dtype_for, fast_rms_norm


def associative_ema_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Exact causal linear recurrence `s_t = a_t * s_{t-1} + b_t` (`s_{-1} = 0`) over `dim=1`
    via `O(log L)` Hillis-Steele doubling scan in `acc_dt` (zero underflow, `< 1e-13` FP64).
    """
    L = a.size(1)
    if L <= 1:
        return b
    with torch.amp.autocast(a.device.type, enabled=False):
        a_cur = a
        b_cur = b
        step = 1
        while step < L:
            a_prev = a_cur[:, :-step]
            b_prev = b_cur[:, :-step]
            a_next = a_cur[:, step:]
            b_next = b_cur[:, step:]
            a_cur = torch.cat((a_cur[:, :step], a_next * a_prev), dim=1)
            b_cur = torch.cat((b_cur[:, :step], a_next * b_prev + b_next), dim=1)
            step <<= 1
        return b_cur


@torch.jit.script
def _hnet_enforce_max_span_jit(
    b_raw: torch.Tensor,
    valid_mask: torch.Tensor,
    can_fire: torch.Tensor,
    max_span: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Enforces causal max-span safety strictly on `can_fire` bytes (`0.00%` mid-UTF8 cuts) and
    returns `(b_mask, forced_mask, offset_in_chunk, final_run_len)` for exact parity.
    """
    B, T = b_raw.shape
    b_out = torch.zeros_like(b_raw)
    forced_out = torch.zeros_like(b_raw)
    off_out = torch.zeros((B, T), device=b_raw.device, dtype=torch.long)
    run_len = torch.zeros((B,), device=b_raw.device, dtype=torch.long)
    span_lim = max(1, int(max_span))
    for t in range(T):
        if t == 0:
            fire = torch.ones((B,), device=b_raw.device, dtype=torch.bool)
            b_out[:, 0] = fire
            off_out[:, 0] = 0
            run_len = torch.ones((B,), device=b_raw.device, dtype=torch.long)
        else:
            vt = valid_mask[:, t]
            cf = can_fire[:, t]
            is_forced = cf & (~b_raw[:, t]) & (run_len >= span_lim)
            fire = cf & (b_raw[:, t] | (run_len >= span_lim))
            b_out[:, t] = fire
            forced_out[:, t] = is_forced
            off_out[:, t] = torch.where(fire, torch.zeros_like(run_len), run_len).clamp(0, span_lim)
            run_len = torch.where(
                vt,
                torch.where(fire, torch.ones_like(run_len), run_len + 1),
                run_len,
            )
    return b_out, forced_out, off_out, run_len


class CausalByteSSMBlock(nn.Module):
    """
    Lightweight causal byte-level gated SSM block (`Pre-RMSNorm -> ug_proj + low-rank AdamW
    decay gate -> ShortConv4 -> associative EMA scan -> RMSNorm * SiLU(g) -> out_proj`).
    """

    def __init__(
        self,
        d_model: int,
        d_ssm: int,
        a_rank: int = 16,
        tau_range: tuple[float, float] = (2.0, 32.0),
        use_fast_kernels: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_ssm = int(d_ssm)
        self.a_rank = int(a_rank)
        self.use_fast_kernels = bool(use_fast_kernels)

        self.norm = V5RMSNorm(self.d_model)
        self.ug_proj = nn.Linear(self.d_model, 2 * self.d_ssm, bias=False)

        # Low-rank decay gate (`min(shape) = a_rank < 32` -> 100% AdamW, never in Muon)
        self.a_down = nn.Linear(self.d_model, self.a_rank, bias=False)
        self.a_up = nn.Linear(self.a_rank, self.d_ssm, bias=True)
        with torch.no_grad():
            t_lo, t_hi = float(tau_range[0]), float(tau_range[1])
            taus = torch.logspace(math.log10(t_lo), math.log10(t_hi), self.d_ssm)
            a0 = torch.exp(-1.0 / taus).clamp(1e-4, 1.0 - 1e-4)
            self.a_up.bias.copy_(torch.log(a0 / (1.0 - a0)))

        # Short causal 4-tap depthwise conv on `u` (causal-identity init `[0, 0, 0, 1]`)
        self.conv4 = nn.Conv1d(
            self.d_ssm, self.d_ssm, kernel_size=4, groups=self.d_ssm, bias=True
        )
        with torch.no_grad():
            self.conv4.weight.zero_()
            self.conv4.weight[:, 0, 3].fill_(1.0)
            if self.conv4.bias is not None:
                self.conv4.bias.zero_()

        self.ssm_norm = V5RMSNorm(self.d_ssm)
        self.out_proj = nn.Linear(self.d_ssm, self.d_model, bias=False)
        with torch.no_grad():
            self.out_proj.weight.mul_(0.35)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        acc = _acc_dtype_for(dt)
        x_n = fast_rms_norm(x, self.norm)
        u, g = self.ug_proj(x_n).chunk(2, dim=-1)
        u_c = F.silu(_depthwise_conv4_shift_add(u, self.conv4, dilation=1))
        a_t = torch.sigmoid(self.a_up(F.silu(self.a_down(x_n)))).to(acc)
        b_in = (1.0 - a_t) * u_c.to(acc)
        if self.use_fast_kernels and acc == torch.float32 and is_fast_triton_ops_available(x.device):
            s = ema_scan_triton(a_t, b_in)
        else:
            s = associative_ema_scan(a_t, b_in)
        y = self.out_proj(fast_rms_norm(s.to(dt), self.ssm_norm) * F.silu(g))
        return x + y

    @torch.no_grad()
    def prefill_with_state(
        self,
        x: torch.Tensor,
        s_state: torch.Tensor,
        ring_u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = x.dtype
        acc = _acc_dtype_for(dt)
        x_n = self.norm(x)
        u, g = self.ug_proj(x_n).chunk(2, dim=-1)

        n_tail = min(3, u.size(1))
        ring_u.zero_()
        ring_u[:, -n_tail:].copy_(u[:, -n_tail:])

        u_c = F.silu(_depthwise_conv4_shift_add(u, self.conv4, dilation=1))
        a_t = torch.sigmoid(self.a_up(F.silu(self.a_down(x_n)))).to(acc)
        b_in = (1.0 - a_t) * u_c.to(acc)
        if self.use_fast_kernels and acc == torch.float32 and is_fast_triton_ops_available(x.device):
            s = ema_scan_triton(a_t, b_in)
        else:
            s = associative_ema_scan(a_t, b_in)
        s_state.copy_(s[:, -1])

        y = self.out_proj(self.ssm_norm(s.to(dt)) * F.silu(g))
        return x + y, s_state, ring_u

    @torch.no_grad()
    def step(
        self,
        x_t: torch.Tensor,
        s_state: torch.Tensor,
        ring_u: torch.Tensor,
        ptr: int,
    ) -> tuple[torch.Tensor, int]:
        dt = x_t.dtype
        acc = _acc_dtype_for(dt)
        x_n = self.norm(x_t)
        u_t, g_t = self.ug_proj(x_n).chunk(2, dim=-1)
        u_conv_t, next_ptr = _dw_conv4_step_circular(u_t, ring_u, ptr, self.conv4, 1)
        u_c_t = F.silu(u_conv_t).to(acc)
        a_t = torch.sigmoid(self.a_up(F.silu(self.a_down(x_n)))).to(acc)
        with torch.amp.autocast(x_t.device.type, enabled=False):
            s_state.mul_(a_t).add_((1.0 - a_t) * u_c_t)
        y_t = self.out_proj(self.ssm_norm(s_state.to(dt)) * F.silu(g_t))
        return x_t + y_t, next_ptr


@dataclass
class HNetStreamState:
    enc_s: list[torch.Tensor]          # 2 x (B, d_ssm) acc_dt
    enc_u_rings: list[torch.Tensor]    # 2 x (B, 3, d_ssm) dt
    enc_ptrs: list[int]
    dec_s: list[torch.Tensor]          # 2 x (B, d_ssm) acc_dt
    dec_u_rings: list[torch.Tensor]    # 2 x (B, 3, d_ssm) dt
    dec_ptrs: list[int]
    prev_k_r: torch.Tensor             # (B, 24) acc_dt
    cur_z_bar: torch.Tensor            # (B, d_model) acc_dt
    ring_tok3: torch.Tensor            # (B, 3) int64 if engram else (B, 0)
    run_len: torch.Tensor              # (B,) int64
    tok3_ptr: int = 0
    step_idx: int = 0

    def memory_bytes(self) -> int:
        b = max(1, int(self.cur_z_bar.size(0)))
        total = 0
        for t in self.enc_s:
            total += int(t.numel() * t.element_size())
        for t in self.enc_u_rings:
            total += int(t.numel() * t.element_size())
        for t in self.dec_s:
            total += int(t.numel() * t.element_size())
        for t in self.dec_u_rings:
            total += int(t.numel() * t.element_size())
        for t in (self.prev_k_r, self.cur_z_bar, self.ring_tok3, self.run_len):
            total += int(t.numel() * t.element_size())
        return total // b


class HNetByteChunker(nn.Module):
    """
    Single-phase `H-Net Dynamic Chunking` byte encoder/decoder (`arXiv:2507.07955`) with
    1-line UTF-8 continuation mask (`0x80..0xBF`), exact EMA dechunker, STE, Ratio Loss,
    optional `ByteEngram`, and `< 1e-12` FP64 streaming parity.
    """

    def __init__(
        self,
        vocab_size: int = 259,
        d_model: int = 256,
        d_ssm: int = 224,
        byte_d_ff: int = 256,
        target_chunk_bytes: float = 4.6,
        max_utf8_bytes: int = 16,
        pad_token_id: int = 0,
        use_byte_engram: bool = True,
        engram_slots: int = 4096,
        engram_dim: int = 32,
        ratio_loss_weight: float = 0.03,
        hnet_v2: bool = False,
        use_fast_kernels: bool = True,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.d_ssm = int(d_ssm)
        self.router_dim = 24
        self.target_chunk_bytes = float(target_chunk_bytes)
        self.max_utf8_bytes = int(max(4, max_utf8_bytes))
        self.pad_token_id = int(pad_token_id)
        self.use_byte_engram = bool(use_byte_engram)
        self.engram_slots = int(engram_slots)
        self.engram_dim = int(engram_dim)
        self.ratio_loss_weight = float(ratio_loss_weight)
        self.hnet_v2 = bool(hnet_v2)
        self.use_fast_kernels = bool(use_fast_kernels)

        # Symmetric 2-layer causal SSM byte encoder + SwiGLU
        enc_tau = (1.5, 16.0) if self.hnet_v2 else (2.0, 32.0)
        self.enc_blocks = nn.ModuleList(
            [CausalByteSSMBlock(self.d_model, self.d_ssm, tau_range=enc_tau) for _ in range(2)]
        )
        self.enc_mlp_norm = V5RMSNorm(self.d_model)
        self.enc_mlp = SwiGLU(self.d_model, int(byte_d_ff))

        # Cosine-dissimilarity boundary router (`router_*` + `d_r=24 < 32` -> 100% AdamW)
        self.router_norm = V5RMSNorm(self.d_model)
        self.router_q = nn.Linear(self.d_model, self.router_dim, bias=False)
        self.router_k = nn.Linear(self.d_model, self.router_dim, bias=False)
        with torch.no_grad():
            std_q = float(self.router_q.weight.std().clamp_min(1e-4).item())
            noise_k = torch.randn_like(self.router_k.weight) * std_q
            self.router_k.weight.copy_(0.65 * self.router_q.weight + 0.76 * noise_k)

        # Exact EMA dechunker + symmetric 2-layer causal SSM byte decoder + optional ByteEngram
        self.dechunk_norm = V5RMSNorm(self.d_model)
        if self.hnet_v2:
            self.byte_offset_emb: nn.Embedding | None = nn.Embedding(
                self.max_utf8_bytes + 1, self.d_model
            )
            nn.init.normal_(self.byte_offset_emb.weight, std=0.02)
        else:
            self.byte_offset_emb = None
        self.dechunk_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        with torch.no_grad():
            self.dechunk_proj.weight.mul_(0.5)

        self.dec_blocks = nn.ModuleList(
            [CausalByteSSMBlock(self.d_model, self.d_ssm) for _ in range(2)]
        )

        if self.use_byte_engram:
            self.engram_emb2 = nn.Embedding(self.engram_slots, self.engram_dim)
            self.engram_emb3 = nn.Embedding(self.engram_slots, self.engram_dim)
            nn.init.normal_(self.engram_emb2.weight, std=0.02)
            nn.init.normal_(self.engram_emb3.weight, std=0.02)
            self.engram_norm = V5RMSNorm(self.engram_dim)
            self.engram_proj = nn.Linear(self.engram_dim, self.d_model, bias=False)
            with torch.no_grad():
                self.engram_proj.weight.mul_(0.25)
            self.engram_gate = nn.Linear(self.d_model, 1, bias=True)
            nn.init.constant_(self.engram_gate.bias, -1.0)
        else:
            self.engram_emb2 = None
            self.engram_emb3 = None
            self.engram_norm = None
            self.engram_proj = None
            self.engram_gate = None

        self.dec_norm = V5RMSNorm(self.d_model)
        self.dec_mlp = SwiGLU(self.d_model, int(byte_d_ff))

        self.last_ratio_loss: torch.Tensor | None = None
        self._last_chunk_ratio_val: float = 1.0
        self._last_fire_rate: float = 0.0

    @property
    def last_chunk_ratio(self) -> float:
        return float(self._last_chunk_ratio_val)

    @staticmethod
    def _safe_unit(x: torch.Tensor, acc: torch.dtype) -> torch.Tensor:
        xf = x.to(acc)
        return xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

    @staticmethod
    def _utf8_cont_mask(token_ids: torch.Tensor) -> torch.Tensor:
        """1-line UTF-8 continuation byte mask (`0x80..0xBF`, `0.00%` mid-UTF8 cuts)."""
        return (token_ids >= 3) & ((((token_ids - 3).clamp(min=0)) & 0xC0) == 0x80)

    def _apply_byte_engram(
        self,
        dec_in: torch.Tensor,
        t0: torch.Tensor,
        t1: torch.Tensor,
        t2: torch.Tensor,
    ) -> torch.Tensor:
        if (
            not self.use_byte_engram
            or self.engram_emb2 is None
            or self.engram_emb3 is None
            or self.engram_norm is None
            or self.engram_proj is None
            or self.engram_gate is None
        ):
            return dec_in
        base2 = t1 * 263 + t0 * 1009
        raw3 = t2 * 691 + base2 + 17
        slots = self.engram_slots
        if slots > 0 and (slots & (slots - 1)) == 0:
            mask = slots - 1
            h2 = base2 & mask
            h3 = raw3 & mask
        else:
            h2 = torch.remainder(base2, slots)
            h3 = torch.remainder(raw3, slots)
        e_eng = (self.engram_emb2(h2) + self.engram_emb3(h3)).to(dec_in.dtype)
        eg = torch.sigmoid(self.engram_gate(dec_in))
        return dec_in + eg * self.engram_proj(self.engram_norm(e_eng))

    def _apply_byte_engram_seq(self, dec_in: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        if not self.use_byte_engram:
            return dec_in
        T = token_ids.size(1)
        t_pad2 = F.pad(token_ids.long(), (2, 0), value=0)
        return self._apply_byte_engram(
            dec_in, t_pad2[:, 2 : 2 + T], t_pad2[:, 1 : 1 + T], t_pad2[:, 0:T]
        )

    def compute_state_bytes(self, dtype_bytes: int = 2, int_bytes: int = 8) -> int:
        acc_b = 8 if int(dtype_bytes) == 8 else 4
        return int(
            4 * self.d_ssm * acc_b
            + 4 * 3 * self.d_ssm * int(dtype_bytes)
            + self.router_dim * acc_b
            + self.d_model * acc_b
            + int(int_bytes)
            + (3 * int(int_bytes) if self.use_byte_engram else 0)
        )

    def _compute_router_probs(
        self, h_byte: torch.Tensor, acc: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h_byte.shape
        h_rn = self.router_norm(h_byte)
        with torch.amp.autocast(h_byte.device.type, enabled=False):
            h_rn_a = h_rn.to(acc)
            q_r = self._safe_unit(F.linear(h_rn_a, self.router_q.weight.to(acc)), acc)
            k_r = self._safe_unit(F.linear(h_rn_a, self.router_k.weight.to(acc)), acc)
            ones_0 = torch.ones((B, 1), device=h_byte.device, dtype=acc)
            if T > 1:
                p_tail = (0.5 * (1.0 - (q_r[:, 1:] * k_r[:, :-1]).sum(dim=-1))).clamp(0.0, 1.0)
                p_prob = torch.cat((ones_0, p_tail), dim=1)
            else:
                p_prob = ones_0
        return p_prob, k_r

    def encode_to_chunks(
        self,
        e_tok: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, ChunkContext]:
        B, T, D = e_tok.shape
        dt = e_tok.dtype
        acc = _acc_dtype_for(dt)

        h_byte = e_tok
        for blk in self.enc_blocks:
            h_byte = blk(h_byte)
        h_byte = h_byte + self.enc_mlp(self.enc_mlp_norm(h_byte))

        p_prob, _ = self._compute_router_probs(h_byte, acc)

        valid_mask = token_ids != self.pad_token_id
        valid_mask[:, 0] = True
        is_cont = self._utf8_cont_mask(token_ids)
        can_fire = valid_mask & (~is_cont)

        b_raw = (p_prob >= 0.5) & can_fire
        b_raw[:, 0] = True
        b_mask, forced_mask, offset_in_chunk, _ = _hnet_enforce_max_span_jit(
            b_raw, valid_mask, can_fire, self.max_utf8_bytes
        )

        chunk_counts_raw = b_mask.long().sum(dim=1)
        M_max = min(T, max(1, int(chunk_counts_raw.max().item())))
        chunk_counts, slot_idx, gather_pos = _compact_b_mask_zero_argsort_pytorch(b_mask, M_max)

        valid_chunk = (
            torch.arange(M_max, device=e_tok.device, dtype=torch.long).unsqueeze(0)
            < chunk_counts.unsqueeze(1)
        )
        chunk_mask_f = valid_chunk.unsqueeze(-1).to(dt)
        row_off = (torch.arange(B, device=e_tok.device, dtype=torch.long) * T).unsqueeze(1)
        flat_pos = (gather_pos + row_off).reshape(-1)
        z_in = (
            h_byte.contiguous().view(B * T, D).index_select(0, flat_pos).view(B, M_max, D)
            * chunk_mask_f
        )
        if self.hnet_v2:
            e_tok_chunk = (
                e_tok.contiguous().view(B * T, D).index_select(0, flat_pos).view(B, M_max, D)
                * chunk_mask_f
            )
            h_lex_chunk = 0.5 * z_in + 0.5 * e_tok_chunk
            p_ema = torch.where(forced_mask, torch.ones_like(p_prob), p_prob)
        else:
            h_lex_chunk = z_in
            p_ema = p_prob
        p_chunk = torch.gather(p_ema, 1, gather_pos) * valid_chunk.to(acc)

        # H-Net Ratio Loss (arXiv:2507.07955 Eq. 10) strictly during training
        if self.training and T > 1:
            v_tail = valid_mask[:, 1:].to(acc)
            denom = v_tail.sum()
            has_valid = denom > 0.0
            safe_denom = denom.clamp_min(1.0)
            f_rate = (b_mask[:, 1:] & valid_mask[:, 1:]).to(acc).sum().detach() / safe_denom
            g_rate = (p_prob[:, 1:] * can_fire[:, 1:].to(acc)).sum() / safe_denom
            n_t = float(self.target_chunk_bytes)
            raw_r = (n_t / max(1e-4, n_t - 1.0)) * (
                (n_t - 1.0) * f_rate * g_rate + (1.0 - f_rate) * (1.0 - g_rate)
            )
            self.last_ratio_loss = (
                self.ratio_loss_weight * torch.where(has_valid, raw_r, 0.0 * p_prob.sum())
            ).to(torch.float32)
        else:
            self.last_ratio_loss = None

        with torch.no_grad():
            n_val_b = float(valid_mask.float().sum().item())
            n_chk = float(b_mask.float().sum().item())
            self._last_chunk_ratio_val = n_val_b / max(1.0, n_chk)
            if T > 1:
                v_t = valid_mask[:, 1:].float().sum().clamp_min(1.0)
                self._last_fire_rate = float(
                    ((b_mask[:, 1:] & valid_mask[:, 1:]).float().sum() / v_t).item()
                )
            else:
                self._last_fire_rate = 1.0

        ctx = ChunkContext(
            b_mask=b_mask,
            valid_mask=valid_mask,
            p_prob=p_prob,
            p_chunk=p_chunk,
            h_byte=h_byte,
            c_win8=h_byte,
            slot_idx=slot_idx,
            offset_in_chunk=offset_in_chunk if self.hnet_v2 else slot_idx,
            valid_chunk=valid_chunk,
            token_ids=token_ids,
            chunk_counts=chunk_counts,
            gather_pos=gather_pos,
        )
        return z_in, h_lex_chunk, ctx

    def decode_pre_mlp(self, z_hat: torch.Tensor, ctx: ChunkContext) -> torch.Tensor:
        B, T, D = ctx.h_byte.shape
        M_max = z_hat.size(1)
        dt = z_hat.dtype
        acc = _acc_dtype_for(dt)

        # True causal H-Net EMA Smoothing: z_bar[m] = p_m * z_hat[m] + (1 - p_m) * z_bar[m-1]
        with torch.amp.autocast(z_hat.device.type, enabled=False):
            p_c = ctx.p_chunk.to(acc).unsqueeze(-1)
            z_bar = associative_ema_scan(1.0 - p_c, p_c * z_hat.to(acc))

        row_off = (torch.arange(B, device=z_hat.device, dtype=torch.long) * M_max).unsqueeze(1)
        flat_slot = (ctx.slot_idx + row_off).reshape(-1)
        z_up = z_bar.contiguous().view(B * M_max, D).index_select(0, flat_slot).view(B, T, D).to(dt)

        z_normed = self.dechunk_norm(z_up)
        if torch.is_grad_enabled():
            c_conf = torch.where(ctx.b_mask, ctx.p_prob, 1.0 - ctx.p_prob)
            ste_c = (c_conf + (1.0 - c_conf).detach()).to(dt).unsqueeze(-1)
            z_normed = z_normed * ste_c
        if self.byte_offset_emb is not None:
            z_normed = z_normed + self.byte_offset_emb(ctx.offset_in_chunk).to(dt)

        dec_in = ctx.h_byte + self.dechunk_proj(z_normed)
        for blk in self.dec_blocks:
            dec_in = blk(dec_in)
        return self._apply_byte_engram_seq(dec_in, ctx.token_ids)

    def decode_post_mlp(self, dec_in: torch.Tensor) -> torch.Tensor:
        return dec_in + self.dec_mlp(self.dec_norm(dec_in))

    def decode_from_chunks(
        self,
        z_hat: torch.Tensor,
        ctx: ChunkContext,
        mem_residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dec_in = self.decode_pre_mlp(z_hat, ctx)
        if mem_residual is not None:
            dec_in = dec_in + mem_residual.to(dec_in.dtype)
        return self.decode_post_mlp(dec_in)

    # ------------------------------------------------------------------
    # Strict O(1) Streaming API (exact `< 1e-12` FP64 parity)
    # ------------------------------------------------------------------

    def init_stream_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> HNetStreamState:
        acc = _acc_dtype_for(dtype)
        return HNetStreamState(
            enc_s=[torch.zeros(batch_size, self.d_ssm, device=device, dtype=acc) for _ in range(2)],
            enc_u_rings=[
                torch.zeros(batch_size, 3, self.d_ssm, device=device, dtype=dtype) for _ in range(2)
            ],
            enc_ptrs=[0, 0],
            dec_s=[torch.zeros(batch_size, self.d_ssm, device=device, dtype=acc) for _ in range(2)],
            dec_u_rings=[
                torch.zeros(batch_size, 3, self.d_ssm, device=device, dtype=dtype) for _ in range(2)
            ],
            dec_ptrs=[0, 0],
            prev_k_r=torch.zeros(batch_size, self.router_dim, device=device, dtype=acc),
            cur_z_bar=torch.zeros(batch_size, self.d_model, device=device, dtype=acc),
            ring_tok3=(
                torch.zeros(batch_size, 3, device=device, dtype=torch.long)
                if self.use_byte_engram
                else torch.zeros(batch_size, 0, device=device, dtype=torch.long)
            ),
            run_len=torch.zeros(batch_size, device=device, dtype=torch.long),
            tok3_ptr=0,
            step_idx=0,
        )

    @torch.no_grad()
    def compute_lex_from_win8(self, x: torch.Tensor) -> torch.Tensor:
        return x

    @torch.no_grad()
    def prefill_encode_with_state(
        self,
        e_tok: torch.Tensor,
        token_ids: torch.Tensor,
        state: HNetStreamState,
    ) -> tuple[torch.Tensor, torch.Tensor, ChunkContext]:
        B, T, D = e_tok.shape
        if B != 1:
            raise ValueError(f"prefill_encode_with_state requires B == 1, got B={B}")
        dt = e_tok.dtype
        acc = _acc_dtype_for(dt)

        h_byte = e_tok
        for i, blk in enumerate(self.enc_blocks):
            h_byte, state.enc_s[i], state.enc_u_rings[i] = blk.prefill_with_state(
                h_byte, state.enc_s[i], state.enc_u_rings[i]
            )
            state.enc_ptrs[i] = 0
        h_byte = h_byte + self.enc_mlp(self.enc_mlp_norm(h_byte))

        p_prob, k_r = self._compute_router_probs(h_byte, acc)
        state.prev_k_r.copy_(k_r[:, -1])

        valid_mask = token_ids != self.pad_token_id
        valid_mask[:, 0] = True
        is_cont = self._utf8_cont_mask(token_ids)
        can_fire = valid_mask & (~is_cont)

        b_raw = (p_prob >= 0.5) & can_fire
        b_raw[:, 0] = True
        b_mask, forced_mask, offset_in_chunk, final_run_len = _hnet_enforce_max_span_jit(
            b_raw, valid_mask, can_fire, self.max_utf8_bytes
        )
        state.run_len.copy_(final_run_len)
        state.step_idx = T

        if self.use_byte_engram and state.ring_tok3.size(1) >= 3:
            n_t3 = min(3, T)
            state.ring_tok3.zero_()
            state.ring_tok3[:, -n_t3:].copy_(token_ids[:, -n_t3:])
            state.tok3_ptr = 0

        # Strictly tight M_valid == chunk_counts[0] (required by CalciteV7StreamEngine.chunk_pos)
        chunk_counts_raw = b_mask.long().sum(dim=1)
        M_valid = min(T, max(1, int(chunk_counts_raw.max().item())))
        chunk_counts, slot_idx, gather_pos = _compact_b_mask_zero_argsort_pytorch(b_mask, M_valid)
        valid_chunk = (
            torch.arange(M_valid, device=e_tok.device, dtype=torch.long).unsqueeze(0)
            < chunk_counts.unsqueeze(1)
        )
        chunk_mask_f = valid_chunk.unsqueeze(-1).to(dt)
        flat_pos = gather_pos.reshape(-1)
        z_in = (
            h_byte.contiguous().view(T, D).index_select(0, flat_pos).view(1, M_valid, D)
            * chunk_mask_f
        )
        if self.hnet_v2:
            e_tok_chunk = (
                e_tok.contiguous().view(T, D).index_select(0, flat_pos).view(1, M_valid, D)
                * chunk_mask_f
            )
            h_lex_chunk = 0.5 * z_in + 0.5 * e_tok_chunk
            p_ema = torch.where(forced_mask, torch.ones_like(p_prob), p_prob)
        else:
            h_lex_chunk = z_in
            p_ema = p_prob
        p_chunk = torch.gather(p_ema, 1, gather_pos) * valid_chunk.to(acc)

        ctx = ChunkContext(
            b_mask=b_mask,
            valid_mask=valid_mask,
            p_prob=p_prob,
            p_chunk=p_chunk,
            h_byte=h_byte,
            c_win8=h_byte,
            slot_idx=slot_idx,
            offset_in_chunk=offset_in_chunk if self.hnet_v2 else slot_idx,
            valid_chunk=valid_chunk,
            token_ids=token_ids,
            chunk_counts=chunk_counts,
            gather_pos=gather_pos,
        )
        return z_in, h_lex_chunk, ctx

    @torch.no_grad()
    def prefill_decode_pre_mlp_with_state(
        self,
        z_hat: torch.Tensor,
        ctx: ChunkContext,
        state: HNetStreamState,
    ) -> torch.Tensor:
        B, T, D = ctx.h_byte.shape
        if B != 1:
            raise ValueError(f"prefill_decode_pre_mlp_with_state requires B == 1, got B={B}")
        M_max = z_hat.size(1)
        dt = z_hat.dtype
        acc = _acc_dtype_for(dt)

        with torch.amp.autocast(z_hat.device.type, enabled=False):
            p_c = ctx.p_chunk.to(acc).unsqueeze(-1)
            z_bar = associative_ema_scan(1.0 - p_c, p_c * z_hat.to(acc))

        last_c = int(ctx.slot_idx[0, -1].item())
        state.cur_z_bar.copy_(z_bar[:, last_c])

        flat_slot = ctx.slot_idx.reshape(-1)
        z_up = z_bar.contiguous().view(M_max, D).index_select(0, flat_slot).view(1, T, D).to(dt)
        z_normed = self.dechunk_norm(z_up)
        if self.byte_offset_emb is not None:
            z_normed = z_normed + self.byte_offset_emb(ctx.offset_in_chunk).to(dt)
        dec_in = ctx.h_byte + self.dechunk_proj(z_normed)

        for i, blk in enumerate(self.dec_blocks):
            dec_in, state.dec_s[i], state.dec_u_rings[i] = blk.prefill_with_state(
                dec_in, state.dec_s[i], state.dec_u_rings[i]
            )
            state.dec_ptrs[i] = 0
        return self._apply_byte_engram_seq(dec_in, ctx.token_ids)

    @torch.no_grad()
    def encode_byte_step(
        self,
        token_t: torch.Tensor,
        e_tok_t: torch.Tensor,
        state: HNetStreamState,
        compute_lex: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        del compute_lex
        dt = e_tok_t.dtype
        acc = _acc_dtype_for(dt)

        if self.use_byte_engram and state.ring_tok3.size(1) >= 3:
            tp = state.tok3_ptr
            state.ring_tok3[:, tp] = token_t
            state.tok3_ptr = (tp + 1) % 3

        h_byte_t = e_tok_t
        for i, blk in enumerate(self.enc_blocks):
            h_byte_t, state.enc_ptrs[i] = blk.step(
                h_byte_t, state.enc_s[i], state.enc_u_rings[i], state.enc_ptrs[i]
            )
        h_byte_t = h_byte_t + self.enc_mlp(self.enc_mlp_norm(h_byte_t))

        h_rn = self.router_norm(h_byte_t)
        with torch.amp.autocast(e_tok_t.device.type, enabled=False):
            h_rn_a = h_rn.to(acc)
            q_rt = self._safe_unit(F.linear(h_rn_a, self.router_q.weight.to(acc)), acc)
            k_rt = self._safe_unit(F.linear(h_rn_a, self.router_k.weight.to(acc)), acc)
            if state.step_idx == 0:
                p_t = torch.ones((token_t.size(0),), device=token_t.device, dtype=acc)
            else:
                p_t = (0.5 * (1.0 - (q_rt * state.prev_k_r).sum(dim=-1))).clamp(0.0, 1.0)
        state.prev_k_r.copy_(k_rt)

        vt = token_t != self.pad_token_id
        if state.step_idx == 0:
            vt = torch.ones_like(vt)
            fire_t = vt
            offset_t = torch.zeros_like(state.run_len)
            state.run_len = torch.ones_like(state.run_len)
            p_ema_t = p_t
        else:
            is_cont_t = self._utf8_cont_mask(token_t)
            can_fire_t = vt & (~is_cont_t)
            is_forced_t = can_fire_t & (~(p_t >= 0.5)) & (state.run_len >= self.max_utf8_bytes)
            fire_t = can_fire_t & ((p_t >= 0.5) | (state.run_len >= self.max_utf8_bytes))
            offset_t = torch.where(fire_t, torch.zeros_like(state.run_len), state.run_len).clamp(
                0, self.max_utf8_bytes
            )
            state.run_len = torch.where(
                vt,
                torch.where(fire_t, torch.ones_like(state.run_len), state.run_len + 1),
                state.run_len,
            )
            p_ema_t = torch.where(is_forced_t, torch.ones_like(p_t), p_t) if self.hnet_v2 else p_t
        state.step_idx += 1
        h_lex_t = (0.5 * h_byte_t + 0.5 * e_tok_t) if self.hnet_v2 else h_byte_t
        return fire_t, p_ema_t, h_byte_t, h_byte_t, h_lex_t, offset_t, vt

    @torch.no_grad()
    def decode_byte_step_pre_mlp(
        self,
        z_hat_new: torch.Tensor | None,
        fire_t: torch.Tensor,
        p_t: torch.Tensor,
        h_byte_t: torch.Tensor,
        c_norm_t: torch.Tensor,
        offset_t: torch.Tensor,
        state: HNetStreamState,
    ) -> torch.Tensor:
        del c_norm_t
        dt = h_byte_t.dtype
        acc = _acc_dtype_for(dt)

        if z_hat_new is not None:
            with torch.amp.autocast(h_byte_t.device.type, enabled=False):
                pc = p_t.to(acc).unsqueeze(-1)
                z_bar_new = pc * z_hat_new.to(acc) + (1.0 - pc) * state.cur_z_bar
                state.cur_z_bar = torch.where(fire_t.unsqueeze(-1), z_bar_new, state.cur_z_bar)

        z_normed = self.dechunk_norm(state.cur_z_bar.to(dt))
        if self.byte_offset_emb is not None:
            z_normed = z_normed + self.byte_offset_emb(offset_t).to(dt)
        dec_in = h_byte_t + self.dechunk_proj(z_normed)
        for i, blk in enumerate(self.dec_blocks):
            dec_in, state.dec_ptrs[i] = blk.step(
                dec_in, state.dec_s[i], state.dec_u_rings[i], state.dec_ptrs[i]
            )

        if self.use_byte_engram and state.ring_tok3.size(1) >= 3:
            tp = state.tok3_ptr
            t0 = state.ring_tok3[:, (tp - 1) % 3]
            t1 = state.ring_tok3[:, (tp - 2) % 3]
            t2 = state.ring_tok3[:, tp]
            dec_in = self._apply_byte_engram(dec_in, t0, t1, t2)
        return dec_in

    @torch.no_grad()
    def decode_byte_step_post_mlp(self, dec_in: torch.Tensor) -> torch.Tensor:
        return dec_in + self.dec_mlp(self.dec_norm(dec_in))

    @torch.no_grad()
    def decode_byte_step(
        self,
        z_hat_new: torch.Tensor | None,
        fire_t: torch.Tensor,
        p_t: torch.Tensor,
        h_byte_t: torch.Tensor,
        c_norm_t: torch.Tensor,
        offset_t: torch.Tensor,
        state: HNetStreamState,
        mem_residual_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dec_in = self.decode_byte_step_pre_mlp(
            z_hat_new, fire_t, p_t, h_byte_t, c_norm_t, offset_t, state
        )
        if mem_residual_t is not None:
            dec_in = dec_in + mem_residual_t.to(dec_in.dtype)
        return self.decode_byte_step_post_mlp(dec_in)
