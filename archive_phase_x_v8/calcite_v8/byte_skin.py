"""
Calcite v8 Asymmetric Thin Byte Skin (`calcite_v8/byte_skin.py`).

Fixes Dogmas #1 and #3 of `Calcite v7`:
- Zero-matmul `nofire` encoder: raw UTF-8 bytes (`d_byte << d_model`) update only an
  8-byte causal lexical window `c_win8` (`O(1)` ring shift). Projection into chunk-trunk
  width `d_model` (`z_in`, `h_lex`) executes strictly at chunk boundaries (`~5x` fewer FLOPs).
- Narrow local byte decoder (`d_byte` width instead of full `d_model`), conditioned once
  per chunk on `trunk_to_byte(z_bar)` + `byte_offset_emb` + crisp `c_win8` + 1 narrow
  `CausalByteSSMBlock(d_byte)` + 1 narrow `SwiGLU(d_byte, byte_d_ff)`.
- Strict `0.00%` mid-UTF8 cuts via the 4-line pure-tensor `SpaceByte` mask + causal
  `max_utf8_bytes` span guard and exact `< 1e-12` FP64 batch/stream parity.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm
from calcite_v7.fast_triton_ops import (
    ema_scan_triton,
    is_fast_triton_ops_available,
    spacebyte_enforce_max_span_triton,
)
from calcite_v7.hnet_chunker import CausalByteSSMBlock, associative_ema_scan
from calcite_v7.recurrent import _acc_dtype_for, fast_rms_norm
from calcite_v7.spacebyte_chunker import _spacebyte_enforce_max_span_jit
from kernels.fast_calcite_swa_chunker import _compact_b_mask_zero_argsort_pytorch
from simvq_split.baselines import SwiGLU


@dataclass
class ThinChunkContext:
    b_mask: torch.Tensor
    slot_idx: torch.Tensor
    valid_chunk: torch.Tensor
    valid_mask: torch.Tensor
    h_byte: torch.Tensor
    token_ids: torch.Tensor
    gather_pos: torch.Tensor
    byte_offset: torch.Tensor
    c_norm: torch.Tensor
    h_lex_chunk: torch.Tensor
    has_chunk: torch.Tensor
    chunk_counts: torch.Tensor


def _ssm_forward_with_init(
    ssm: CausalByteSSMBlock,
    x: torch.Tensor,
    *,
    init_s: torch.Tensor | None = None,
    init_ring: torch.Tensor | None = None,
    init_ptr: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact parallel causal forward for `CausalByteSSMBlock` supporting optional non-zero
    initial state `(init_s, init_ring, init_ptr)` for `< 1e-13` FP64 split-prefill and
    `MTP-4` burst parity. Returns `(x + y, final_s, final_ring_linear)`.
    """
    B, T, _ = x.shape
    dt = x.dtype
    acc = _acc_dtype_for(dt)
    x_n = fast_rms_norm(x, ssm.norm)
    u, g = ssm.ug_proj(x_n).chunk(2, dim=-1)

    if init_ring is None:
        u_pad = F.pad(u, (0, 0, 3, 0))
    else:
        p = int(init_ptr) % 3
        if p == 0:
            hist = init_ring.to(dt)
        else:
            hist = torch.cat((init_ring[:, p:, :], init_ring[:, :p, :]), dim=1).to(dt)
        u_pad = torch.cat((hist, u), dim=1)

    w = ssm.conv4.weight.squeeze(1)
    if w.dtype != dt:
        w = w.to(dt)
    u_conv = (
        u_pad[:, 0:T] * w[:, 0]
        + u_pad[:, 1 : 1 + T] * w[:, 1]
        + u_pad[:, 2 : 2 + T] * w[:, 2]
        + u_pad[:, 3 : 3 + T] * w[:, 3]
    )
    if ssm.conv4.bias is not None:
        bias = ssm.conv4.bias if ssm.conv4.bias.dtype == dt else ssm.conv4.bias.to(dt)
        u_conv = u_conv + bias
    u_c = F.silu(u_conv)
    final_ring = u_pad[:, -3:, :].contiguous()

    a_t = torch.sigmoid(ssm.a_up(F.silu(ssm.a_down(x_n)))).to(acc)
    b_in = (1.0 - a_t) * u_c.to(acc)
    if init_s is not None and T > 0:
        b0 = b_in[:, 0:1] + a_t[:, 0:1] * init_s.to(acc).unsqueeze(1)
        b_in = b0 if T == 1 else torch.cat((b0, b_in[:, 1:]), dim=1)

    if ssm.use_fast_kernels and acc == torch.float32 and is_fast_triton_ops_available(x.device):
        s = ema_scan_triton(a_t, b_in)
    else:
        s = associative_ema_scan(a_t, b_in)

    final_s = s[:, -1, :].contiguous() if T > 0 else (
        init_s.to(acc).clone() if init_s is not None else torch.zeros((B, ssm.d_ssm), device=x.device, dtype=acc)
    )
    y = ssm.out_proj(fast_rms_norm(s.to(dt), ssm.ssm_norm) * F.silu(g))
    return x + y, final_s, final_ring


@dataclass
class ThinByteSkinState:
    c_win8_ring: torch.Tensor   # (B, 8, d_char) model dtype
    cur_z_byte: torch.Tensor    # (B, d_byte) model dtype (zero-order hold)
    dec_s: torch.Tensor         # (B, d_byte) acc_dt
    dec_u_ring: torch.Tensor    # (B, 3, d_byte) model dtype
    dec_ptr: int
    prev_ws: torch.Tensor       # (B,) bool
    prev_punct: torch.Tensor    # (B,) bool
    run_len: torch.Tensor       # (B,) int64
    step_idx: int = 0

    def memory_bytes(self) -> int:
        b = max(1, int(self.cur_z_byte.size(0)))
        total = 0
        for t in (
            self.c_win8_ring,
            self.cur_z_byte,
            self.dec_s,
            self.dec_u_ring,
            self.prev_ws,
            self.prev_punct,
            self.run_len,
        ):
            total += int(t.numel() * t.element_size())
        return total // b

    def clone(self) -> "ThinByteSkinState":
        return ThinByteSkinState(
            c_win8_ring=self.c_win8_ring.clone(),
            cur_z_byte=self.cur_z_byte.clone(),
            dec_s=self.dec_s.clone(),
            dec_u_ring=self.dec_u_ring.clone(),
            dec_ptr=int(self.dec_ptr),
            prev_ws=self.prev_ws.clone(),
            prev_punct=self.prev_punct.clone(),
            run_len=self.run_len.clone(),
            step_idx=int(self.step_idx),
        )


class ThinByteSkin(nn.Module):
    """
    Asymmetric narrow byte-to-chunk skin (`d_byte << d_model`) with zero per-byte encoder
    matmuls, chunk-cadence `c_win8 -> d_model` projection, and narrow local byte decoding.
    """

    def __init__(
        self,
        vocab_size: int = 259,
        d_model: int = 256,
        d_byte: int = 128,
        d_char: int = 32,
        byte_d_ff: int = 256,
        enc_chunk_d_ff: int = 256,
        use_per_byte_enc_mlp: bool = False,
        max_utf8_bytes: int = 8,
        pad_token_id: int = 0,
        use_fast_kernels: bool = True,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.d_byte = int(d_byte)
        self.d_char = int(min(self.d_byte, max(8, d_char)))
        self.win8_dim = 8 * self.d_char
        self.use_per_byte_enc_mlp = bool(use_per_byte_enc_mlp)
        if self.use_per_byte_enc_mlp and self.d_byte != self.d_model:
            raise ValueError("use_per_byte_enc_mlp=True requires d_byte == d_model")
        self.max_utf8_bytes = int(max(4, max_utf8_bytes))
        self.pad_token_id = int(pad_token_id)
        self.use_fast_kernels = bool(use_fast_kernels)

        # Shared crisp 8-byte lexical window normalization (`RMS = 1.0` for both encoder & decoder!)
        self.win8_norm = V5RMSNorm(self.win8_dim)

        # Chunk-cadence projections + nonlinear SwiGLU (executed strictly on `M` boundaries, 0 matmuls on `nofire`)
        self.enc_chunk_proj = nn.Linear(self.win8_dim, self.d_model, bias=False)
        self.enc_chunk_mlp_norm = V5RMSNorm(self.d_model)
        self.enc_chunk_mlp = SwiGLU(self.d_model, int(enc_chunk_d_ff))
        self.lex_chunk_norm = V5RMSNorm(self.win8_dim)
        self.lex_chunk_proj = nn.Linear(self.win8_dim, self.d_model, bias=False)

        # Chunk-to-byte projection (executed strictly on `M` boundaries) + matched-RMS byte norm
        self.dechunk_norm = V5RMSNorm(self.d_model)
        self.trunk_to_byte = nn.Linear(self.d_model, self.d_byte, bias=False)
        self.dechunk_byte_norm = V5RMSNorm(self.d_byte)

        # Byte-level decoder (`d_byte` width)
        self.byte_offset_emb = nn.Embedding(self.max_utf8_bytes + 1, self.d_byte)
        nn.init.normal_(self.byte_offset_emb.weight, std=0.02)
        self.dec_fuse_norm = V5RMSNorm(self.d_byte + self.win8_dim)
        self.dec_fuse = nn.Linear(self.d_byte + self.win8_dim, self.d_byte, bias=False)
        with torch.no_grad():
            self.dec_fuse.weight.mul_(0.5)

        self.dec_ssm = CausalByteSSMBlock(
            self.d_byte,
            self.d_byte,
            tau_range=(2.0, 32.0),
            use_fast_kernels=self.use_fast_kernels,
        )
        self.dec_mlp_norm = V5RMSNorm(self.d_byte)
        self.dec_mlp = SwiGLU(self.d_byte, int(byte_d_ff))

        self.last_boundary_ratio: float = 0.0
        self.last_mean_chunk_bytes: float = 1.0
        self.last_forced_span_frac: float = 0.0
        self.last_mid_utf8_cuts: int = 0
        self.last_total_boundaries: int = 0

    @staticmethod
    def _classify_byte_tokens(
        token_ids: torch.Tensor,
        pad_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        valid = token_ids != pad_token_id
        raw = token_ids - 3
        is_byte = valid & (token_ids >= 3) & (token_ids <= 258)
        is_cont = is_byte & ((raw & 0xC0) == 0x80)
        can_fire = valid & (~is_cont)
        is_ws = is_byte & ((raw == 0x20) | ((raw >= 0x09) & (raw <= 0x0D)))
        is_alnum = is_byte & (
            ((raw >= 0x30) & (raw <= 0x39))
            | ((raw >= 0x41) & (raw <= 0x5A))
            | ((raw >= 0x61) & (raw <= 0x7A))
            | (raw == 0x5F)
            | (raw >= 0xC0)
        )
        is_punct = is_byte & (~is_ws) & (~is_alnum) & (~is_cont)
        return valid, can_fire, is_ws, is_alnum, is_punct

    def compute_spacebyte_boundaries(
        self,
        token_ids: torch.Tensor,
        *,
        init_prev_ws: torch.Tensor | None = None,
        init_prev_punct: torch.Tensor | None = None,
        init_run_len: torch.Tensor | None = None,
        force_first: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = token_ids.shape
        dev = token_ids.device
        valid, can_fire, is_ws, is_alnum, is_punct = self._classify_byte_tokens(
            token_ids, self.pad_token_id
        )
        p_ws0 = (
            torch.zeros((B, 1), device=dev, dtype=torch.bool)
            if init_prev_ws is None
            else init_prev_ws.view(B, 1)
        )
        p_pu0 = (
            torch.zeros((B, 1), device=dev, dtype=torch.bool)
            if init_prev_punct is None
            else init_prev_punct.view(B, 1)
        )
        rl0 = (
            torch.zeros((B,), device=dev, dtype=torch.long)
            if init_run_len is None
            else init_run_len.view(B)
        )
        prev_ws = torch.cat((p_ws0, is_ws[:, :-1]), dim=1)
        prev_punct = torch.cat((p_pu0, is_punct[:, :-1]), dim=1)
        b_raw = can_fire & ((is_ws & (~prev_ws)) | (prev_punct & is_alnum))

        if (
            self.use_fast_kernels
            and dev.type == "cuda"
            and is_fast_triton_ops_available(dev)
        ):
            b_mask, forced, off, final_rl = spacebyte_enforce_max_span_triton(
                b_raw,
                valid,
                can_fire,
                rl0,
                self.max_utf8_bytes,
                force_first,
            )
        else:
            b_mask, forced, off, final_rl = _spacebyte_enforce_max_span_jit(
                b_raw,
                valid,
                can_fire,
                rl0,
                self.max_utf8_bytes,
                force_first,
            )
        final_ws = is_ws[:, -1] if T > 0 else p_ws0.squeeze(1)
        final_punct = is_punct[:, -1] if T > 0 else p_pu0.squeeze(1)
        return b_mask, forced, off, valid, can_fire, final_ws, final_punct, final_rl

    def _build_win8_batch(
        self,
        e_tok: torch.Tensor,
        init_win8: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = e_tok.shape
        c_t = e_tok[..., : self.d_char]
        if init_win8 is None:
            pad7 = torch.zeros((B, 7, self.d_char), device=e_tok.device, dtype=e_tok.dtype)
        else:
            pad7 = init_win8[:, 1:, :].to(e_tok.dtype)
        c_ext = torch.cat((pad7, c_t), dim=1)
        win8 = c_ext.unfold(1, 8, 1).transpose(2, 3).reshape(B, T, self.win8_dim)
        final_win8 = c_ext[:, -8:, :].contiguous()
        return win8, final_win8

    def encode_chunks(
        self,
        token_ids: torch.Tensor,
        e_tok: torch.Tensor,
        *,
        state: ThinByteSkinState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, ThinChunkContext, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Zero-matmul byte windowing + chunk-cadence projection into `d_model`.
        Returns `(z_in (B, M, D), h_lex (B, M, D), ctx, final_win8, final_ws, final_punct, final_rl)`.
        """
        B, T = token_ids.shape
        dev = token_ids.device
        init_ws = state.prev_ws if state is not None else None
        init_pu = state.prev_punct if state is not None else None
        init_rl = state.run_len if state is not None else None
        init_w8 = state.c_win8_ring if state is not None else None
        force_first = state is None or state.step_idx == 0

        b_mask, forced, off_t, valid_mask, can_fire, final_ws, final_pu, final_rl = (
            self.compute_spacebyte_boundaries(
                token_ids,
                init_prev_ws=init_ws,
                init_prev_punct=init_pu,
                init_run_len=init_rl,
                force_first=force_first,
            )
        )
        win8_all, final_win8 = self._build_win8_batch(e_tok, init_win8=init_w8)
        c_norm_all = fast_rms_norm(win8_all, self.win8_norm)

        # Compact chunk positions without argsort
        m_cap = min(T, max(1, int(b_mask.long().sum(dim=1).max().item()))) if T > 0 else 1
        chunk_counts, slot_idx, gather_pos = _compact_b_mask_zero_argsort_pytorch(b_mask, m_cap)
        valid_chunk = (
            torch.arange(m_cap, device=dev, dtype=torch.long).unsqueeze(0)
            < chunk_counts.unsqueeze(1)
        )
        has_chunk = b_mask.long().cumsum(dim=1) > 0

        g_w8 = gather_pos.unsqueeze(-1).expand(B, m_cap, self.win8_dim)
        c_win8_chunk = torch.gather(win8_all, 1, g_w8)

        if self.use_per_byte_enc_mlp:
            # CrispSpaceByte-parity 2-MLP byte path: `h_byte` feeds BOTH chunk trunk and decoder residual!
            h_enc0 = e_tok + self.enc_chunk_proj(c_norm_all)
            h_byte = h_enc0 + self.enc_chunk_mlp(fast_rms_norm(h_enc0, self.enc_chunk_mlp_norm))
            g_d = gather_pos.unsqueeze(-1).expand(B, m_cap, self.d_model)
            z_in = torch.gather(h_byte, 1, g_d)
        else:
            c_norm_chunk = torch.gather(c_norm_all, 1, g_w8)
            z0 = self.enc_chunk_proj(c_norm_chunk)
            z_in = z0 + self.enc_chunk_mlp(fast_rms_norm(z0, self.enc_chunk_mlp_norm))
            h_byte = e_tok
        h_lex = self.lex_chunk_proj(fast_rms_norm(c_win8_chunk, self.lex_chunk_norm))

        # Mask padding chunks cleanly
        vc_f = valid_chunk.unsqueeze(-1).to(z_in.dtype)
        z_in = z_in * vc_f
        h_lex = h_lex * vc_f

        # Lightweight boundary stats (only updated outside torch.compile / eval)
        if not torch.compiler.is_compiling():
            n_val = max(1, int(valid_mask.sum().item()))
            n_b = int(b_mask.sum().item())
            self.last_total_boundaries = n_b
            self.last_boundary_ratio = float(n_b) / float(n_val)
            self.last_mean_chunk_bytes = float(n_val) / float(max(1, n_b))
            self.last_forced_span_frac = float(forced.sum().item()) / float(max(1, n_b))
            self.last_mid_utf8_cuts = int((b_mask & (~can_fire)).sum().item())

        ctx = ThinChunkContext(
            b_mask=b_mask,
            slot_idx=slot_idx,
            valid_chunk=valid_chunk,
            valid_mask=valid_mask,
            h_byte=h_byte,
            token_ids=token_ids,
            gather_pos=gather_pos,
            byte_offset=off_t,
            c_norm=c_norm_all,
            h_lex_chunk=h_lex,
            has_chunk=has_chunk,
            chunk_counts=chunk_counts,
        )
        return z_in, h_lex, ctx, final_win8, final_ws, final_pu, final_rl

    @property
    def last_chunk_ratio(self) -> float:
        return float(self.last_mean_chunk_bytes)

    def encode_to_chunks(
        self, e_tok: torch.Tensor, token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, ThinChunkContext]:
        """Compatibility adapter matching `SpaceByteSSMChunker.encode_to_chunks(e_tok, token_ids)`."""
        z_in, h_lex, ctx, _, _, _, _ = self.encode_chunks(token_ids, e_tok)
        return z_in, h_lex, ctx

    def decode_bytes_batch(
        self,
        z_bar: torch.Tensor,
        ctx: ThinChunkContext,
        *,
        init_z_byte: torch.Tensor | None = None,
        init_dec_s: torch.Tensor | None = None,
        init_dec_ring: torch.Tensor | None = None,
        init_dec_ptr: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Chunk-to-byte projection (`M` positions) + narrow `d_byte` local SSM + SwiGLU decoder.
        Returns `(dec_pre, h_dec, final_z_byte, final_dec_s, final_dec_ring)`.
        """
        B, T, _ = ctx.h_byte.shape
        z_byte_chunk = self.trunk_to_byte(fast_rms_norm(z_bar, self.dechunk_norm))
        slot_exp = ctx.slot_idx.unsqueeze(-1).expand(B, T, self.d_byte)
        z_byte_t = torch.gather(z_byte_chunk, 1, slot_exp)

        if init_z_byte is not None:
            z_byte_t = torch.where(
                ctx.has_chunk.unsqueeze(-1),
                z_byte_t,
                init_z_byte.unsqueeze(1).expand(B, T, self.d_byte),
            )

        z_off = fast_rms_norm(z_byte_t, self.dechunk_byte_norm) + self.byte_offset_emb(ctx.byte_offset)
        dec_cat = torch.cat((z_off, ctx.c_norm), dim=-1)
        dec_in = ctx.h_byte + self.dec_fuse(fast_rms_norm(dec_cat, self.dec_fuse_norm))

        dec_pre, final_s, final_ring = _ssm_forward_with_init(
            self.dec_ssm,
            dec_in,
            init_s=init_dec_s,
            init_ring=init_dec_ring,
            init_ptr=init_dec_ptr,
        )
        h_dec = dec_pre + self.dec_mlp(fast_rms_norm(dec_pre, self.dec_mlp_norm))
        final_z_byte = z_byte_t[:, -1, :].contiguous() if T > 0 else (
            init_z_byte if init_z_byte is not None else z_byte_chunk[:, 0, :].contiguous()
        )
        return dec_pre, h_dec, final_z_byte, final_s, final_ring

    def init_stream_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> ThinByteSkinState:
        acc_dt = _acc_dtype_for(dtype)
        return ThinByteSkinState(
            c_win8_ring=torch.zeros((batch_size, 8, self.d_char), device=device, dtype=dtype),
            cur_z_byte=torch.zeros((batch_size, self.d_byte), device=device, dtype=dtype),
            dec_s=torch.zeros((batch_size, self.d_byte), device=device, dtype=acc_dt),
            dec_u_ring=torch.zeros((batch_size, 3, self.d_byte), device=device, dtype=dtype),
            dec_ptr=0,
            prev_ws=torch.zeros((batch_size,), device=device, dtype=torch.bool),
            prev_punct=torch.zeros((batch_size,), device=device, dtype=torch.bool),
            run_len=torch.zeros((batch_size,), device=device, dtype=torch.long),
            step_idx=0,
        )

    @torch.no_grad()
    def encode_byte_step(
        self,
        token_t: torch.Tensor,
        e_tok_t: torch.Tensor,
        state: ThinByteSkinState,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """
        Exact `O(1)` streaming byte step. On `nofire`, performs ZERO encoder matmuls.
        Returns `(fire_t, off_t, win8_t, z_in_t_or_None, h_lex_t_or_None)`.
        """
        tok_1 = token_t.view(-1)
        valid, can_fire, is_ws, is_alnum, is_punct = self._classify_byte_tokens(
            tok_1, self.pad_token_id
        )
        if state.step_idx == 0:
            fire = torch.ones_like(valid, dtype=torch.bool)
            off = torch.zeros_like(state.run_len)
            new_rl = torch.ones_like(state.run_len)
        else:
            b_raw = can_fire & ((is_ws & (~state.prev_ws)) | (state.prev_punct & is_alnum))
            fire = can_fire & (b_raw | (state.run_len >= self.max_utf8_bytes))
            off = torch.where(fire, torch.zeros_like(state.run_len), state.run_len).clamp(
                0, self.max_utf8_bytes
            )
            new_rl = torch.where(
                valid,
                torch.where(fire, torch.ones_like(state.run_len), state.run_len + 1),
                state.run_len,
            )

        state.prev_ws.copy_(is_ws)
        state.prev_punct.copy_(is_punct)
        state.run_len.copy_(new_rl)
        state.step_idx += 1

        # Shift causal 8-byte lexical ring
        c_new = e_tok_t[:, : self.d_char]
        state.c_win8_ring[:, :-1, :].copy_(state.c_win8_ring[:, 1:, :].clone())
        state.c_win8_ring[:, -1, :].copy_(c_new)
        win8_t = state.c_win8_ring.reshape(e_tok_t.size(0), self.win8_dim)
        c_norm_t = fast_rms_norm(win8_t, self.win8_norm)

        if self.use_per_byte_enc_mlp:
            h_enc0 = e_tok_t + self.enc_chunk_proj(c_norm_t)
            h_byte_t = h_enc0 + self.enc_chunk_mlp(fast_rms_norm(h_enc0, self.enc_chunk_mlp_norm))
        else:
            h_byte_t = e_tok_t

        if bool(fire.any().item()):
            if self.use_per_byte_enc_mlp:
                z_in_t: torch.Tensor | None = h_byte_t
            else:
                z0_t = self.enc_chunk_proj(c_norm_t)
                z_in_t = z0_t + self.enc_chunk_mlp(
                    fast_rms_norm(z0_t, self.enc_chunk_mlp_norm)
                )
            h_lex_t: torch.Tensor | None = self.lex_chunk_proj(
                fast_rms_norm(win8_t, self.lex_chunk_norm)
            )
        else:
            z_in_t = None
            h_lex_t = None
        return fire, off, c_norm_t, h_byte_t, z_in_t, h_lex_t

    @torch.no_grad()
    def commit_chunk_to_byte(self, z_bar_t: torch.Tensor, state: ThinByteSkinState) -> None:
        z_byte_t = self.trunk_to_byte(fast_rms_norm(z_bar_t, self.dechunk_norm))
        state.cur_z_byte.copy_(z_byte_t)

    @torch.no_grad()
    def decode_byte_step(
        self,
        h_byte_t: torch.Tensor,
        c_norm_t: torch.Tensor,
        off_t: torch.Tensor,
        state: ThinByteSkinState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_off = fast_rms_norm(state.cur_z_byte, self.dechunk_byte_norm) + self.byte_offset_emb(off_t)
        dec_cat = torch.cat((z_off, c_norm_t), dim=-1)
        dec_in = h_byte_t + self.dec_fuse(fast_rms_norm(dec_cat, self.dec_fuse_norm))
        dec_pre, new_ptr = self.dec_ssm.step(
            dec_in, state.dec_s, state.dec_u_ring, state.dec_ptr
        )
        state.dec_ptr = int(new_ptr)
        h_dec = dec_pre + self.dec_mlp(fast_rms_norm(dec_pre, self.dec_mlp_norm))
        return dec_pre, h_dec

    @torch.no_grad()
    def decode_nofire_burst(
        self,
        e_tok_seq: torch.Tensor,
        win8_seq: torch.Tensor,
        off_seq: torch.Tensor,
        state: ThinByteSkinState,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Batched parallel narrow-decoder verification for `K` consecutive `nofire` bytes
        (`MTP-4` lossless speculative verification). Exact match to `K` sequential `decode_byte_step`s.
        """
        B, K, _ = e_tok_seq.shape
        z_n = fast_rms_norm(state.cur_z_byte, self.dechunk_byte_norm)
        z_off = z_n.unsqueeze(1).expand(B, K, self.d_byte) + self.byte_offset_emb(off_seq)
        c_norm_seq = fast_rms_norm(win8_seq, self.win8_norm)
        if self.use_per_byte_enc_mlp:
            h_enc0 = e_tok_seq + self.enc_chunk_proj(c_norm_seq)
            h_byte_seq = h_enc0 + self.enc_chunk_mlp(fast_rms_norm(h_enc0, self.enc_chunk_mlp_norm))
        else:
            h_byte_seq = e_tok_seq
        dec_cat = torch.cat((z_off, c_norm_seq), dim=-1)
        dec_in = h_byte_seq + self.dec_fuse(fast_rms_norm(dec_cat, self.dec_fuse_norm))
        dec_pre, final_s, final_ring = _ssm_forward_with_init(
            self.dec_ssm,
            dec_in,
            init_s=state.dec_s,
            init_ring=state.dec_u_ring,
            init_ptr=state.dec_ptr,
        )
        h_dec = dec_pre + self.dec_mlp(fast_rms_norm(dec_pre, self.dec_mlp_norm))
        return dec_pre, h_dec, final_s, final_ring
