"""
Calcite v7 Zero-Router `SpaceByte` Dynamic Byte-SSM Chunker (`calcite_v7/spacebyte_chunker.py`, Probe 4C).

Pure `Via Negativa` synthesis combining the proven halves of Probes 4 & 4B:
- ZERO `frozen_utf8_router.pt`, ZERO learned boundary router (`router_q/k`), ZERO `STE`,
  ZERO auxiliary `ratio_loss`, ZERO `Byte-SWA`, ZERO `RoPE`, ZERO `4x dw_convs`, ZERO `ByteEngram`.
- 4-line pure-tensor `SpaceByte` UTF-8 boundary rule (`(is_ws & ~prev_ws) | (prev_punct & is_alnum)`)
  + 1-line UTF-8 continuation mask (`0x80..0xBF`, `0.00%` mid-UTF8 cuts) + causal `max_span=10` guard.
- Compact symmetric `n_ssm_layers` (`1+1`) `CausalByteSSMBlock` encoder/decoder + lossless 8-byte
  `c_win8` lexical snapshot (`0.5 KB` RAM) feeding sharp orthogonal keys `h_lex_chunk` to `DeltaProduct`.
- Exact Zero-Order-Hold dechunking (`p = 1.0` on every boundary -> zero EMA blur) + `byte_offset_emb`.
- Strict `O(1)` streaming RAM (`~6.6 KB` at `S1_5M`) and `< 1e-12` full-model CPU FP64 split parity.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import math

from .kernels.fast_triton_ops import (
    ema_scan_triton,
    is_fast_triton_ops_available,
    spacebyte_enforce_max_span_triton,
)
from .primitives import (
    ChunkContext,
    SwiGLU,
    V5RMSNorm,
    _acc_dtype_for,
    _compact_b_mask_zero_argsort_pytorch,
    _depthwise_conv4_shift_add,
    _dw_conv4_step_circular,
    fast_rms_norm,
)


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




@torch.jit.script
def _spacebyte_enforce_max_span_jit(
    b_raw: torch.Tensor,
    valid_mask: torch.Tensor,
    can_fire: torch.Tensor,
    init_run_len: torch.Tensor,
    max_span: int,
    force_first: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Enforces causal max-span safety strictly on `can_fire` bytes (`0.00%` mid-UTF8 cuts)
    starting from `init_run_len`, matching `encode_byte_step` bit-for-bit across split prefills.
    """
    B, T = b_raw.shape
    b_out = torch.zeros_like(b_raw)
    forced_out = torch.zeros_like(b_raw)
    off_out = torch.zeros((B, T), device=b_raw.device, dtype=torch.long)
    run_len = init_run_len.clone()
    span_lim = max(1, int(max_span))
    for t in range(T):
        if t == 0 and force_first:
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


@dataclass
class SpaceByteStreamState:
    enc_s: list[torch.Tensor]        # n_ssm * (B, d_ssm) acc_dt
    enc_u_rings: list[torch.Tensor]  # n_ssm * (B, 3, d_ssm) model dtype
    enc_ptrs: list[int]
    dec_s: list[torch.Tensor]        # n_ssm * (B, d_ssm) acc_dt
    dec_u_rings: list[torch.Tensor]  # n_ssm * (B, 3, d_ssm) model dtype
    dec_ptrs: list[int]
    c_win8_ring: torch.Tensor        # (B, 8, d_char) model dtype
    cur_z_bar: torch.Tensor          # (B, D) model dtype (zero-order hold)
    prev_ws: torch.Tensor            # (B,) bool
    prev_punct: torch.Tensor         # (B,) bool
    run_len: torch.Tensor            # (B,) int64
    step_idx: int = 0

    def memory_bytes(self) -> int:
        b = max(1, int(self.cur_z_bar.size(0)))
        total = 0
        for s in self.enc_s:
            total += int(s.numel() * s.element_size())
        for r in self.enc_u_rings:
            total += int(r.numel() * r.element_size())
        for s in self.dec_s:
            total += int(s.numel() * s.element_size())
        for r in self.dec_u_rings:
            total += int(r.numel() * r.element_size())
        for t in (self.c_win8_ring, self.cur_z_bar, self.prev_ws, self.prev_punct, self.run_len):
            total += int(t.numel() * t.element_size())
        return total // b


class SpaceByteSSMChunker(nn.Module):
    """
    Zero-router `SpaceByte` dynamic byte-to-chunk encoder/decoder (`1+1` CausalByteSSM +
    lossless 8-byte `c_win8` lexical snapshot + zero-order-hold dechunking + `byte_offset_emb`).
    """

    def __init__(
        self,
        vocab_size: int = 259,
        d_model: int = 256,
        d_ssm: int = 256,
        byte_d_ff: int = 352,
        n_ssm_layers: int = 1,
        d_char: int = 32,
        max_utf8_bytes: int = 10,
        pad_token_id: int = 0,
        crisp_win8: bool = False,
        use_fast_kernels: bool = True,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.d_ssm = int(d_ssm)
        self.n_ssm_layers = int(max(1, n_ssm_layers))
        self.d_char = int(min(self.d_model, max(8, d_char)))
        self.max_utf8_bytes = int(max(4, max_utf8_bytes))
        self.pad_token_id = int(pad_token_id)
        self.crisp_win8 = bool(crisp_win8)
        self.use_fast_kernels = bool(use_fast_kernels)

        if self.crisp_win8:
            self.enc_blocks = nn.ModuleList([])
            self.enc_norm_in: V5RMSNorm | None = V5RMSNorm(8 * self.d_char)
            self.enc_up: nn.Linear | None = nn.Linear(8 * self.d_char, self.d_model, bias=False)
        else:
            self.enc_blocks = nn.ModuleList(
                [
                    CausalByteSSMBlock(
                        self.d_model,
                        self.d_ssm,
                        tau_range=(1.5, 16.0),
                        use_fast_kernels=self.use_fast_kernels,
                    )
                    for _ in range(self.n_ssm_layers)
                ]
            )
            self.enc_norm_in = None
            self.enc_up = None
        self.enc_mlp_norm = V5RMSNorm(self.d_model)
        self.enc_mlp = SwiGLU(self.d_model, int(byte_d_ff))

        # Lossless 8-byte lexical snapshot (`0.5 KB` RAM) for sharp DeltaProduct keys `h_lex_chunk`
        self.lex_norm = V5RMSNorm(8 * self.d_char)
        self.lex_up = nn.Linear(8 * self.d_char, self.d_model, bias=False)

        # Zero-order-hold dechunker + within-chunk byte offset embedding + symmetric SSM decoder
        self.dechunk_norm = V5RMSNorm(self.d_model)
        self.byte_offset_emb = nn.Embedding(self.max_utf8_bytes + 1, self.d_model)
        nn.init.normal_(self.byte_offset_emb.weight, std=0.02)
        if self.crisp_win8:
            self.dechunk_proj: nn.Linear | None = None
            self.dec_fuse_norm: V5RMSNorm | None = V5RMSNorm(self.d_model + 8 * self.d_char)
            self.dec_fuse: nn.Linear | None = nn.Linear(
                self.d_model + 8 * self.d_char, self.d_model, bias=False
            )
            with torch.no_grad():
                self.dec_fuse.weight.mul_(0.5)
        else:
            self.dechunk_proj = nn.Linear(self.d_model, self.d_model, bias=False)
            with torch.no_grad():
                self.dechunk_proj.weight.mul_(0.5)
            self.dec_fuse_norm = None
            self.dec_fuse = None

        self.dec_blocks = nn.ModuleList(
            [
                CausalByteSSMBlock(
                    self.d_model,
                    self.d_ssm,
                    tau_range=(2.0, 32.0),
                    use_fast_kernels=self.use_fast_kernels,
                )
                for _ in range(self.n_ssm_layers)
            ]
        )
        self.dec_norm = V5RMSNorm(self.d_model)
        self.dec_mlp = SwiGLU(self.d_model, int(byte_d_ff))

        self.last_ratio_loss: torch.Tensor | None = None
        self._last_chunk_ratio_val: float = 1.0
        self._last_fire_rate_val: float = 0.0
        self._last_n_val_b_t: torch.Tensor | None = None
        self._last_n_chk_t: torch.Tensor | None = None
        self._last_fire_num_t: torch.Tensor | None = None
        self._last_fire_den_t: torch.Tensor | None = None

    @property
    def last_chunk_ratio(self) -> float:
        if self._last_n_val_b_t is not None and self._last_n_chk_t is not None:
            n_val = float(self._last_n_val_b_t.item())
            n_chk = float(self._last_n_chk_t.item())
            self._last_chunk_ratio_val = n_val / max(1.0, n_chk)
            self._last_n_val_b_t = None
            self._last_n_chk_t = None
        return float(self._last_chunk_ratio_val)

    @property
    def _last_fire_rate(self) -> float:
        if self._last_fire_num_t is not None and self._last_fire_den_t is not None:
            self._last_fire_rate_val = float(
                (self._last_fire_num_t / self._last_fire_den_t).item()
            )
            self._last_fire_num_t = None
            self._last_fire_den_t = None
        return float(self._last_fire_rate_val)

    @_last_fire_rate.setter
    def _last_fire_rate(self, value: float) -> None:
        self._last_fire_rate_val = float(value)
        self._last_fire_num_t = None
        self._last_fire_den_t = None

    @staticmethod
    def _byte_class_flags(
        token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure-tensor UTF-8 & ASCII class flags (zero string ops, `0.00%` mid-UTF8 cuts)."""
        raw = (token_ids - 3).clamp(min=0)
        is_byte = token_ids >= 3
        is_cont = is_byte & ((raw & 0xC0) == 0x80)
        is_ws = is_byte & ((raw == 0x20) | ((raw >= 0x09) & (raw <= 0x0D)))
        is_alnum = is_byte & (
            ((raw >= 0x30) & (raw <= 0x39))
            | ((raw >= 0x41) & (raw <= 0x5A))
            | ((raw >= 0x61) & (raw <= 0x7A))
            | (raw == 0x5F)
        )
        is_punct = is_byte & (raw < 0x80) & (~is_ws) & (~is_alnum)
        return is_cont, is_ws, is_alnum, is_punct

    def compute_state_bytes(self, dtype_bytes: int = 2, int_bytes: int = 8) -> int:
        acc_b = 8 if int(dtype_bytes) == 8 else 4
        n_enc = 0 if self.crisp_win8 else self.n_ssm_layers
        n_tot = n_enc + self.n_ssm_layers
        return int(
            n_tot * self.d_ssm * acc_b
            + n_tot * 3 * self.d_ssm * int(dtype_bytes)
            + 8 * self.d_char * int(dtype_bytes)
            + self.d_model * int(dtype_bytes)
            + 2
            + int(int_bytes)
        )

    def compute_lex_from_win8(self, c_win8_flat: torch.Tensor) -> torch.Tensor:
        return self.lex_up(fast_rms_norm(c_win8_flat, self.lex_norm))

    def _encode_byte_core(
        self, e_tok: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = e_tok.shape
        c_char = e_tok[..., : self.d_char]
        c_ext = F.pad(c_char, (0, 0, 7, 0))
        c_win8 = (
            c_ext.unfold(1, 8, 1)
            .transpose(2, 3)
            .contiguous()
            .view(B, T, 8 * self.d_char)
        )
        if self.crisp_win8:
            assert self.enc_norm_in is not None and self.enc_up is not None
            c_norm = fast_rms_norm(c_win8, self.enc_norm_in)
            h_enc0 = e_tok + self.enc_up(c_norm)
            h_byte = h_enc0 + self.enc_mlp(fast_rms_norm(h_enc0, self.enc_mlp_norm))
        else:
            c_norm = c_win8
            h_byte = e_tok
            for blk in self.enc_blocks:
                h_byte = blk(h_byte)
            h_byte = h_byte + self.enc_mlp(fast_rms_norm(h_byte, self.enc_mlp_norm))
        return h_byte, c_win8, c_norm

    def encode_to_chunks(
        self,
        e_tok: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, ChunkContext]:
        B, T, D = e_tok.shape
        dt = e_tok.dtype
        acc = _acc_dtype_for(dt)

        # Lossless 8-byte causal lexical snapshot `[t-7..t]` + byte encoder
        h_byte, c_win8, c_norm = self._encode_byte_core(e_tok)

        valid_mask = token_ids != self.pad_token_id
        valid_mask[:, 0] = True
        is_cont, is_ws, is_alnum, is_punct = self._byte_class_flags(token_ids)
        can_fire = valid_mask & (~is_cont)

        prev_ws = torch.zeros_like(is_ws)
        prev_punct = torch.zeros_like(is_punct)
        if T > 1:
            prev_ws[:, 1:] = is_ws[:, :-1]
            prev_punct[:, 1:] = is_punct[:, :-1]

        b_raw = ((is_ws & (~prev_ws)) | (prev_punct & is_alnum)) & can_fire
        b_raw[:, 0] = True
        init_run = torch.zeros((B,), device=e_tok.device, dtype=torch.long)
        if self.use_fast_kernels and is_fast_triton_ops_available(e_tok.device):
            b_mask, forced_mask, offset_in_chunk, _ = spacebyte_enforce_max_span_triton(
                b_raw, valid_mask, can_fire, init_run, self.max_utf8_bytes, True
            )
        else:
            b_mask, forced_mask, offset_in_chunk, _ = _spacebyte_enforce_max_span_jit(
                b_raw, valid_mask, can_fire, init_run, self.max_utf8_bytes, True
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

        c_win8_chunk = (
            c_win8.view(B * T, 8 * self.d_char)
            .index_select(0, flat_pos)
            .view(B, M_max, 8 * self.d_char)
        )
        h_lex_chunk = self.compute_lex_from_win8(c_win8_chunk) * chunk_mask_f

        p_prob = b_mask.to(acc)
        p_chunk = valid_chunk.to(acc)
        self.last_ratio_loss = None

        with torch.no_grad():
            self._last_n_val_b_t = valid_mask.float().sum().detach()
            self._last_n_chk_t = b_mask.float().sum().detach()
            if T > 1:
                self._last_fire_num_t = (b_mask[:, 1:] & valid_mask[:, 1:]).float().sum().detach()
                self._last_fire_den_t = valid_mask[:, 1:].float().sum().clamp_min(1.0).detach()
            else:
                self._last_fire_rate_val = 1.0
                self._last_fire_num_t = None
                self._last_fire_den_t = None

        ctx = ChunkContext(
            b_mask=b_mask,
            valid_mask=valid_mask,
            p_prob=p_prob,
            p_chunk=p_chunk,
            h_byte=h_byte,
            c_win8=c_norm,
            slot_idx=slot_idx,
            offset_in_chunk=offset_in_chunk,
            valid_chunk=valid_chunk,
            token_ids=token_ids,
            chunk_counts=chunk_counts,
            gather_pos=gather_pos,
        )
        ctx.forced_mask = forced_mask  # type: ignore[attr-defined]
        return z_in, h_lex_chunk, ctx

    def _decode_pre_core(
        self,
        z_hat: torch.Tensor,
        h_byte: torch.Tensor,
        c_win8: torch.Tensor,
        slot_idx: torch.Tensor,
        offset_in_chunk: torch.Tensor,
    ) -> torch.Tensor:
        B, T, D = h_byte.shape
        M_max = z_hat.size(1)
        dt = z_hat.dtype

        row_off = (torch.arange(B, device=z_hat.device, dtype=torch.long) * M_max).unsqueeze(1)
        flat_slot = (slot_idx + row_off).reshape(-1)
        z_up = z_hat.contiguous().view(B * M_max, D).index_select(0, flat_slot).view(B, T, D)

        z_normed = fast_rms_norm(z_up, self.dechunk_norm) + self.byte_offset_emb(offset_in_chunk).to(dt)
        if self.crisp_win8:
            assert self.dec_fuse_norm is not None and self.dec_fuse is not None
            dec_cat = torch.cat((z_normed, c_win8.to(dt)), dim=-1)
            dec_in = h_byte + self.dec_fuse(fast_rms_norm(dec_cat, self.dec_fuse_norm))
        else:
            assert self.dechunk_proj is not None
            dec_in = h_byte + self.dechunk_proj(z_normed)
        for blk in self.dec_blocks:
            dec_in = blk(dec_in)
        return dec_in

    def decode_pre_mlp(self, z_hat: torch.Tensor, ctx: ChunkContext) -> torch.Tensor:
        return self._decode_pre_core(
            z_hat, ctx.h_byte, ctx.c_win8, ctx.slot_idx, ctx.offset_in_chunk
        )

    def decode_post_mlp(self, dec_in: torch.Tensor) -> torch.Tensor:
        return dec_in + self.dec_mlp(fast_rms_norm(dec_in, self.dec_norm))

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
    # Strict O(1) Streaming API (exact `< 1e-12` CPU FP64 split parity)
    # ------------------------------------------------------------------

    def init_stream_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> SpaceByteStreamState:
        acc = _acc_dtype_for(dtype)
        n_enc = 0 if self.crisp_win8 else self.n_ssm_layers
        n_dec = self.n_ssm_layers
        return SpaceByteStreamState(
            enc_s=[
                torch.zeros(batch_size, self.d_ssm, device=device, dtype=acc) for _ in range(n_enc)
            ],
            enc_u_rings=[
                torch.zeros(batch_size, 3, self.d_ssm, device=device, dtype=dtype)
                for _ in range(n_enc)
            ],
            enc_ptrs=[0 for _ in range(n_enc)],
            dec_s=[
                torch.zeros(batch_size, self.d_ssm, device=device, dtype=acc) for _ in range(n_dec)
            ],
            dec_u_rings=[
                torch.zeros(batch_size, 3, self.d_ssm, device=device, dtype=dtype)
                for _ in range(n_dec)
            ],
            dec_ptrs=[0 for _ in range(n_dec)],
            c_win8_ring=torch.zeros(batch_size, 8, self.d_char, device=device, dtype=dtype),
            cur_z_bar=torch.zeros(batch_size, self.d_model, device=device, dtype=dtype),
            prev_ws=torch.zeros(batch_size, device=device, dtype=torch.bool),
            prev_punct=torch.zeros(batch_size, device=device, dtype=torch.bool),
            run_len=torch.zeros(batch_size, device=device, dtype=torch.long),
            step_idx=0,
        )

    @torch.no_grad()
    def prefill_encode_with_state(
        self,
        e_tok: torch.Tensor,
        token_ids: torch.Tensor,
        state: SpaceByteStreamState,
    ) -> tuple[torch.Tensor, torch.Tensor, ChunkContext]:
        B, T, D = e_tok.shape
        if B != 1:
            raise ValueError(f"prefill_encode_with_state requires B == 1, got B={B}")
        dt = e_tok.dtype
        acc = _acc_dtype_for(dt)

        # Causal 8-byte lexical window prepended with prior 7 bytes from state.c_win8_ring
        c_char = e_tok[..., : self.d_char]
        c_ext = torch.cat((state.c_win8_ring[:, 1:], c_char), dim=1)
        state.c_win8_ring.copy_(c_ext[:, -8:])
        c_win8 = (
            c_ext.unfold(1, 8, 1)
            .transpose(2, 3)
            .contiguous()
            .view(1, T, 8 * self.d_char)
        )

        if self.crisp_win8:
            assert self.enc_norm_in is not None and self.enc_up is not None
            c_norm = fast_rms_norm(c_win8, self.enc_norm_in)
            h_enc0 = e_tok + self.enc_up(c_norm)
            h_byte = h_enc0 + self.enc_mlp(fast_rms_norm(h_enc0, self.enc_mlp_norm))
        else:
            c_norm = c_win8
            h_byte = e_tok
            for i, blk in enumerate(self.enc_blocks):
                h_byte, state.enc_s[i], state.enc_u_rings[i] = blk.prefill_with_state(
                    h_byte, state.enc_s[i], state.enc_u_rings[i]
                )
                state.enc_ptrs[i] = 0
            h_byte = h_byte + self.enc_mlp(fast_rms_norm(h_byte, self.enc_mlp_norm))

        is_start = state.step_idx == 0
        valid_mask = token_ids != self.pad_token_id
        if is_start:
            valid_mask[:, 0] = True
        is_cont, is_ws, is_alnum, is_punct = self._byte_class_flags(token_ids)
        can_fire = valid_mask & (~is_cont)

        prev_ws = torch.zeros_like(is_ws)
        prev_punct = torch.zeros_like(is_punct)
        prev_ws[:, 0] = state.prev_ws
        prev_punct[:, 0] = state.prev_punct
        if T > 1:
            prev_ws[:, 1:] = is_ws[:, :-1]
            prev_punct[:, 1:] = is_punct[:, :-1]

        b_raw = ((is_ws & (~prev_ws)) | (prev_punct & is_alnum)) & can_fire
        if is_start:
            b_raw[:, 0] = True
        if self.use_fast_kernels and is_fast_triton_ops_available(e_tok.device):
            b_mask, forced_mask, offset_in_chunk, final_run_len = spacebyte_enforce_max_span_triton(
                b_raw, valid_mask, can_fire, state.run_len, self.max_utf8_bytes, is_start
            )
        else:
            b_mask, forced_mask, offset_in_chunk, final_run_len = _spacebyte_enforce_max_span_jit(
                b_raw, valid_mask, can_fire, state.run_len, self.max_utf8_bytes, is_start
            )
        state.prev_ws.copy_(is_ws[:, -1])
        state.prev_punct.copy_(is_punct[:, -1])
        state.run_len.copy_(final_run_len)
        state.step_idx += T

        # Tight M_valid == chunk_counts[0] (required by CalciteV7StreamEngine.chunk_pos)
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

        c_win8_chunk = (
            c_win8.view(T, 8 * self.d_char)
            .index_select(0, flat_pos)
            .view(1, M_valid, 8 * self.d_char)
        )
        h_lex_chunk = self.compute_lex_from_win8(c_win8_chunk) * chunk_mask_f

        ctx = ChunkContext(
            b_mask=b_mask,
            valid_mask=valid_mask,
            p_prob=b_mask.to(acc),
            p_chunk=valid_chunk.to(acc),
            h_byte=h_byte,
            c_win8=c_norm,
            slot_idx=slot_idx,
            offset_in_chunk=offset_in_chunk,
            valid_chunk=valid_chunk,
            token_ids=token_ids,
            chunk_counts=chunk_counts,
            gather_pos=gather_pos,
        )
        ctx.forced_mask = forced_mask  # type: ignore[attr-defined]
        return z_in, h_lex_chunk, ctx

    @torch.no_grad()
    def prefill_decode_pre_mlp_with_state(
        self,
        z_hat: torch.Tensor,
        ctx: ChunkContext,
        state: SpaceByteStreamState,
    ) -> torch.Tensor:
        B, T, D = ctx.h_byte.shape
        if B != 1:
            raise ValueError(f"prefill_decode_pre_mlp_with_state requires B == 1, got B={B}")
        M_max = z_hat.size(1)
        dt = z_hat.dtype

        last_c = int(ctx.slot_idx[0, -1].item())
        state.cur_z_bar.copy_(z_hat[:, last_c].to(dt))

        flat_slot = ctx.slot_idx.reshape(-1)
        z_up = z_hat.contiguous().view(M_max, D).index_select(0, flat_slot).view(1, T, D).to(dt)
        z_normed = fast_rms_norm(z_up, self.dechunk_norm) + self.byte_offset_emb(ctx.offset_in_chunk).to(dt)
        if self.crisp_win8:
            assert self.dec_fuse_norm is not None and self.dec_fuse is not None
            dec_cat = torch.cat((z_normed, ctx.c_win8.to(dt)), dim=-1)
            dec_in = ctx.h_byte + self.dec_fuse(fast_rms_norm(dec_cat, self.dec_fuse_norm))
        else:
            assert self.dechunk_proj is not None
            dec_in = ctx.h_byte + self.dechunk_proj(z_normed)

        for i, blk in enumerate(self.dec_blocks):
            dec_in, state.dec_s[i], state.dec_u_rings[i] = blk.prefill_with_state(
                dec_in, state.dec_s[i], state.dec_u_rings[i]
            )
            state.dec_ptrs[i] = 0
        return dec_in

    @torch.no_grad()
    def encode_byte_step(
        self,
        token_t: torch.Tensor,
        e_tok_t: torch.Tensor,
        state: SpaceByteStreamState,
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
        B = token_t.size(0)
        dt = e_tok_t.dtype
        acc = _acc_dtype_for(dt)

        c_char_t = e_tok_t[:, : self.d_char]
        new_ring = torch.cat((state.c_win8_ring[:, 1:], c_char_t.unsqueeze(1)), dim=1)
        state.c_win8_ring.copy_(new_ring)
        win8_t = state.c_win8_ring.reshape(B, 8 * self.d_char)

        if self.crisp_win8:
            assert self.enc_norm_in is not None and self.enc_up is not None
            c_norm_t = fast_rms_norm(win8_t, self.enc_norm_in)
            h_enc0_t = e_tok_t + self.enc_up(c_norm_t)
            h_byte_t = h_enc0_t + self.enc_mlp(fast_rms_norm(h_enc0_t, self.enc_mlp_norm))
        else:
            h_byte_t = e_tok_t
            for i, blk in enumerate(self.enc_blocks):
                h_byte_t, state.enc_ptrs[i] = blk.step(
                    h_byte_t, state.enc_s[i], state.enc_u_rings[i], state.enc_ptrs[i]
                )
            h_byte_t = h_byte_t + self.enc_mlp(fast_rms_norm(h_byte_t, self.enc_mlp_norm))
            c_norm_t = h_byte_t

        is_cont_t, is_ws_t, is_alnum_t, is_punct_t = self._byte_class_flags(token_t)
        vt = token_t != self.pad_token_id
        if state.step_idx == 0:
            vt = torch.ones_like(vt)
            fire_t = vt
            offset_t = torch.zeros_like(state.run_len)
            state.run_len = torch.ones_like(state.run_len)
        else:
            can_fire_t = vt & (~is_cont_t)
            b_raw_t = ((is_ws_t & (~state.prev_ws)) | (state.prev_punct & is_alnum_t)) & can_fire_t
            fire_t = can_fire_t & (b_raw_t | (state.run_len >= self.max_utf8_bytes))
            offset_t = torch.where(fire_t, torch.zeros_like(state.run_len), state.run_len).clamp(
                0, self.max_utf8_bytes
            )
            state.run_len = torch.where(
                vt,
                torch.where(fire_t, torch.ones_like(state.run_len), state.run_len + 1),
                state.run_len,
            )
        state.prev_ws.copy_(is_ws_t)
        state.prev_punct.copy_(is_punct_t)
        state.step_idx += 1

        p_t = torch.ones((B,), device=token_t.device, dtype=acc)
        lex_out = self.compute_lex_from_win8(win8_t) if compute_lex else win8_t
        return fire_t, p_t, h_byte_t, c_norm_t, lex_out, offset_t, vt

    @torch.no_grad()
    def decode_byte_step_pre_mlp(
        self,
        z_hat_new: torch.Tensor | None,
        fire_t: torch.Tensor,
        p_t: torch.Tensor,
        h_byte_t: torch.Tensor,
        c_norm_t: torch.Tensor,
        offset_t: torch.Tensor,
        state: SpaceByteStreamState,
    ) -> torch.Tensor:
        del p_t
        dt = h_byte_t.dtype
        if z_hat_new is not None:
            state.cur_z_bar = torch.where(fire_t.unsqueeze(-1), z_hat_new.to(dt), state.cur_z_bar)

        z_normed = fast_rms_norm(state.cur_z_bar, self.dechunk_norm) + self.byte_offset_emb(offset_t).to(dt)
        if self.crisp_win8:
            assert self.dec_fuse_norm is not None and self.dec_fuse is not None
            dec_cat = torch.cat((z_normed, c_norm_t.to(dt)), dim=-1)
            dec_in = h_byte_t + self.dec_fuse(fast_rms_norm(dec_cat, self.dec_fuse_norm))
        else:
            assert self.dechunk_proj is not None
            dec_in = h_byte_t + self.dechunk_proj(z_normed)
        for i, blk in enumerate(self.dec_blocks):
            dec_in, state.dec_ptrs[i] = blk.step(
                dec_in, state.dec_s[i], state.dec_u_rings[i], state.dec_ptrs[i]
            )
        return dec_in

    @torch.no_grad()
    def decode_byte_step_post_mlp(self, dec_in: torch.Tensor) -> torch.Tensor:
        return dec_in + self.dec_mlp(fast_rms_norm(dec_in, self.dec_norm))

    @torch.no_grad()
    def decode_byte_step(
        self,
        z_hat_new: torch.Tensor | None,
        fire_t: torch.Tensor,
        p_t: torch.Tensor,
        h_byte_t: torch.Tensor,
        c_norm_t: torch.Tensor,
        offset_t: torch.Tensor,
        state: SpaceByteStreamState,
        mem_residual_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dec_in = self.decode_byte_step_pre_mlp(
            z_hat_new, fire_t, p_t, h_byte_t, c_norm_t, offset_t, state
        )
        if mem_residual_t is not None:
            dec_in = dec_in + mem_residual_t.to(dec_in.dtype)
        return self.decode_byte_step_post_mlp(dec_in)
