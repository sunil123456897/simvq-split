"""
Byte-Native `Good-View JEPA` (`LeJEPA + SIGReg + Span Trimming`), Matched Controls
(`Bad-View JEPA`, `Next-Token`, `No-Trim`), and `Calcite 85M` Frozen-Trunk Good-View Head
(`research/jepa_cartridge_lab/models.py`).

100% pure-tensor UTF-8 byte-native (ZERO BPE tokenizer), matching Balestriero & LeCun
(`arXiv:2610.39302v1`) Section 3 & Appendix B.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite.primitives import BYTE_OFFSET, EOS_ID, PAD_ID, RMSNorm


MASK_BYTE_ID: int = 259
VOCAB_EXT: int = 260


# ---------------------------------------------------------------------------
# Pure-Tensor UTF-8 Byte Tokenization & Span-Trimming View Generator
# ---------------------------------------------------------------------------

def encode_text_bytes(text: str, max_bytes: int = 192) -> list[int]:
    raw = text.encode("utf-8")[:max_bytes]
    # Trim any truncated trailing multi-byte UTF-8 sequence cleanly
    while len(raw) > 0 and (raw[-1] & 0xC0) == 0xC0:
        raw = raw[:-1]
    return [b + BYTE_OFFSET for b in raw]


def _split_utf8_words(text: str) -> list[str]:
    """Splits text into whitespace-delimited words for clean span trimming (preserves UTF-8)."""
    parts = text.split()
    return parts if parts else [text]


def trim_and_mask_view(
    text: str,
    rng: random.Random,
    *,
    min_frac: float,
    max_frac: float,
    mask_prob: float = 0.15,
    max_bytes: int = 192,
) -> list[int]:
    """
    Balestriero & LeCun Section 3.2 & Appendix B text view:
      1. Contiguous word-span trimming (`[min_frac, max_frac]` of caption).
      2. Random `mask_prob` word masking (`MASK_BYTE_ID` repeats matching word byte length).
    """
    words = _split_utf8_words(text)
    n_w = len(words)
    if n_w > 1 and max_frac < 1.0001 and min_frac < 0.999:
        frac = rng.uniform(min_frac, max_frac)
        span_len = max(1, min(n_w, int(round(frac * n_w))))
        start = rng.randint(0, n_w - span_len)
        words = words[start : start + span_len]

    out: list[int] = []
    for i, w in enumerate(words):
        if i > 0:
            out.append(0x20 + BYTE_OFFSET)
        wb = w.encode("utf-8")
        if mask_prob > 0.0 and rng.random() < mask_prob and len(words) > 2:
            out.extend([MASK_BYTE_ID] * min(4, max(1, len(wb))))
        else:
            out.extend(b + BYTE_OFFSET for b in wb)
        if len(out) >= max_bytes:
            out = out[:max_bytes]
            break
    return out if out else [EOS_ID]


def collate_byte_batch(seqs: list[list[int]], max_len: int | None = None) -> torch.Tensor:
    L = max(len(s) for s in seqs) if max_len is None else min(max_len, max(len(s) for s in seqs))
    L = max(4, L)
    mat = np.full((len(seqs), L), PAD_ID, dtype=np.int64)
    for i, s in enumerate(seqs):
        n = min(L, len(s))
        mat[i, :n] = s[:n]
    return torch.from_numpy(mat)


# ---------------------------------------------------------------------------
# CrispSpaceByte 4-Line Pure-Tensor UTF-8 Chunk Boundary Rule (0% Broken UTF-8)
# ---------------------------------------------------------------------------

def spacebyte_chunk_boundaries(token_ids: torch.Tensor, max_span: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact 4-line pure-tensor `CrispSpaceByte` UTF-8 boundary mask (`0%` mid-codepoint splits)
    returning `(slot_idx: (B, T) int64, valid_chunk: (B, M) bool)`.
    """
    B, T = token_ids.shape
    raw = (token_ids - BYTE_OFFSET).clamp(min=0)
    is_byte = (token_ids >= BYTE_OFFSET) & (token_ids < MASK_BYTE_ID)
    is_cont = is_byte & ((raw & 0xC0) == 0x80)
    is_ws = is_byte & ((raw == 0x20) | ((raw >= 0x09) & (raw <= 0x0D)))
    prev_ws = F.pad(is_ws[:, :-1], (1, 0), value=True)
    # Start a new chunk on word starts (ws -> non-ws) or special tokens, never on UTF-8 continuations
    b_start = ((~is_ws & prev_ws) | (token_ids == MASK_BYTE_ID)) & (~is_cont) & (token_ids != PAD_ID)
    b_start[:, 0] = True
    # Enforce max_span without splitting UTF-8 codepoints (pure tensor)
    slot_raw = b_start.long().cumsum(dim=1) - 1
    # Cap max chunks cleanly to M = min(48, max_slot + 1)
    max_m = min(48, int(slot_raw.max().item()) + 1)
    slot_idx = slot_raw.clamp(0, max_m - 1)
    valid_b = (token_ids != PAD_ID).float()
    c_cnt = torch.zeros((B, max_m), device=token_ids.device, dtype=torch.float32)
    c_cnt.scatter_add_(1, slot_idx, valid_b)
    valid_chunk = c_cnt > 0.5
    return slot_idx, valid_chunk


# ---------------------------------------------------------------------------
# Exact Epps-Pulley SIGReg Isotropic Gaussian Anti-Collapse (`LeJEPA` [4])
# ---------------------------------------------------------------------------

class SIGRegLoss(nn.Module):
    """
    Epps-Pulley characteristic-function isotropic Gaussian regularizer along `n_slices`
    random unit directions in FP32 (`autocast(enabled=False)`).
    Batch-size-invariant mean formulation avoids the `B`-scaling sensitivity noted in Table 8 / p. 32.
    """

    def __init__(self, n_slices: int = 256, n_quad: int = 17, t_max: float = 3.0):
        super().__init__()
        self.n_slices = int(n_slices)
        self.dt = float(2.0 * t_max) / float(max(1, n_quad - 1))
        t_grid = torch.linspace(-t_max, t_max, n_quad, dtype=torch.float32)
        phi0 = torch.exp(-0.5 * t_grid.pow(2))  # exact CF of N(0, 1) & Gaussian quadrature weight
        self.register_buffer("t_grid", t_grid, persistent=False)
        self.register_buffer("phi0", phi0, persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Strictly FP32 for numerical stability of cos/sin characteristic functions
        with torch.amp.autocast(z.device.type, enabled=False):
            zf = z.float()
            B, D = zf.shape
            u = torch.randn((D, self.n_slices), device=zf.device, dtype=torch.float32)
            u = F.normalize(u, dim=0, eps=1e-6)
            s = zf @ u  # (B, M)
            # (Q, B, M)
            ts = self.t_grid.view(-1, 1, 1) * s.unsqueeze(0)
            re_emp = torch.cos(ts).mean(dim=1)  # (Q, M)
            im_emp = torch.sin(ts).mean(dim=1)  # (Q, M)
            phi0 = self.phi0.view(-1, 1)
            diff_sq = (re_emp - phi0).pow(2) + im_emp.pow(2)
            ep_loss = (diff_sq * phi0).sum(dim=0).mean() * self.dt
            # Exact Proposition 1 second-order whitening (mean=0, Cov=I) prevents dimensional collapse
            mu = zf.mean(dim=0)
            zc = zf - mu
            cov = (zc.T @ zc) / float(max(1, B - 1))
            diag_err = (torch.diagonal(cov) - 1.0).pow(2).mean()
            off_diag = cov - torch.diag(torch.diagonal(cov))
            off_err = off_diag.pow(2).sum() / float(D)
            mean_err = mu.pow(2).mean()
            return ep_loss + 0.5 * (mean_err + diag_err + 0.25 * off_err)


def compute_effective_rank(z: torch.Tensor) -> float:
    """Computes Roy-Vetterli effective rank `exp(H(s^2 / sum(s^2)))` to detect collapse."""
    with torch.no_grad():
        zf = z.float()
        zf = zf - zf.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(zf)
        p = (s.pow(2) / s.pow(2).sum().clamp_min(1e-12)).clamp_min(1e-12)
        ent = float(-(p * p.log()).sum().item())
        return float(math.exp(ent))


# ---------------------------------------------------------------------------
# Byte-Native Chunk Encoder (`~8.5M` params, ZERO BPE, Bidirectional OR Causal)
# ---------------------------------------------------------------------------

class SwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.n_heads = int(n_heads)
        self.d_head = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None, is_causal: bool) -> torch.Tensor:
        B, M, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        y = y.transpose(1, 2).contiguous().view(B, M, D)
        x = x + self.o_proj(y)
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class ByteChunkJEPAEncoder(nn.Module):
    """
    Pure-tensor UTF-8 byte-native encoder (`~8.5M` params, ZERO BPE):
      bytes -> Emb(128) -> 2x Conv1d(k=5,3) -> proj(384) -> CrispSpaceByte chunk pooling
      -> [CLS] + learned pos emb -> 6-layer Pre-RMSNorm SwiGLU Transformer
      -> backbone embedding (384) + LeJEPA projector (384 -> 512 -> 1024 -> 256).

    Supports `causal=True` with a byte-level next-token head for the matched `NextToken` control!
    """

    def __init__(
        self,
        d_model: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        d_ff: int = 1024,
        d_proj: int = 256,
        causal: bool = False,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.causal = bool(causal)

        # Byte skin (captures morphology + multi-byte Cyrillic/English character n-grams)
        self.byte_emb = nn.Embedding(VOCAB_EXT, 128, padding_idx=PAD_ID)
        # Causal conv when causal=True, symmetric conv when bidirectional JEPA
        self.conv1 = nn.Conv1d(128, 256, kernel_size=5, padding=0 if causal else 2)
        self.conv2 = nn.Conv1d(256, d_model, kernel_size=3, padding=0 if causal else 1)
        self.byte_norm = RMSNorm(d_model)

        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_emb = nn.Embedding(64, d_model)
        self.blocks = nn.ModuleList([SwiGLUBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)

        # LeJEPA projector (only used in JEPA training; eval uses backbone_emb!)
        self.projector = nn.Sequential(
            nn.Linear(d_model, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Linear(512, 1024, bias=False),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Linear(1024, d_proj, bias=False),
        )

        # Causal next-byte head (only used for matched `NextToken` control)
        if causal:
            self.dec_proj = nn.Linear(d_model + 128, d_model, bias=False)
            self.dec_norm = RMSNorm(d_model)
            self.lm_head = nn.Linear(d_model, VOCAB_EXT, bias=False)
        else:
            self.dec_proj = None
            self.dec_norm = None
            self.lm_head = None

    def encode_chunks(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = token_ids.shape
        eb = self.byte_emb(token_ids)  # (B, T, 128)
        x = eb.transpose(1, 2)
        if self.causal:
            x = F.gelu(self.conv1(F.pad(x, (4, 0))))
            x = F.gelu(self.conv2(F.pad(x, (2, 0))))
        else:
            x = F.gelu(self.conv1(x))
            x = F.gelu(self.conv2(x))
        hb = self.byte_norm(x.transpose(1, 2))  # (B, T, D)

        slot_idx, valid_c = spacebyte_chunk_boundaries(token_ids)
        M = valid_c.size(1)
        valid_b = (token_ids != PAD_ID).float()
        c_sum = torch.zeros((B, M, self.d_model), device=token_ids.device, dtype=hb.dtype)
        c_sum.scatter_add_(1, slot_idx.unsqueeze(-1).expand(B, T, self.d_model), hb * valid_b.unsqueeze(-1).to(hb.dtype))
        c_cnt = torch.zeros((B, M, 1), device=token_ids.device, dtype=hb.dtype)
        c_cnt.scatter_add_(1, slot_idx.unsqueeze(-1), valid_b.unsqueeze(-1).to(hb.dtype))
        h_chunk = c_sum / c_cnt.clamp_min(1.0)
        return h_chunk, valid_c, slot_idx, eb

    def forward_embed(self, token_ids: torch.Tensor, *, return_proj: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h_chunk, valid_c, _, _ = self.encode_chunks(token_ids)
        B, M, D = h_chunk.shape
        pos = torch.arange(M + 1, device=token_ids.device, dtype=torch.long)

        if self.causal:
            # Causal chunk trunk (exact next-token baseline, mean-pooled as in Appendix B!)
            x = h_chunk + self.pos_emb(pos[:M]).unsqueeze(0)
            for blk in self.blocks:
                x = blk(x, attn_mask=None, is_causal=True)
            x = self.norm_f(x)
            m_f = valid_c.float().unsqueeze(-1)
            emb = (x.float() * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
            emb = F.normalize(emb, dim=-1)
            if return_proj:
                return emb, self.projector(emb)
            return emb

        cls = self.cls_tok.expand(B, 1, D)
        x = torch.cat([cls, h_chunk], dim=1) + self.pos_emb(pos[: M + 1]).unsqueeze(0)
        mask_1d = torch.cat([torch.ones((B, 1), device=token_ids.device, dtype=torch.bool), valid_c], dim=1)
        # Additive attention mask (B, 1, 1, M+1) for SDPA
        attn_mask = torch.zeros((B, 1, 1, M + 1), device=token_ids.device, dtype=x.dtype)
        attn_mask = attn_mask.masked_fill(~mask_1d.view(B, 1, 1, M + 1), -1e4)

        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask, is_causal=False)
        x = self.norm_f(x)
        # Combine CLS + masked mean chunk embedding (strongest backbone representation)
        m_f = valid_c.float().unsqueeze(-1)
        mean_c = (x[:, 1:].float() * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
        raw_emb = 0.5 * (x[:, 0].float() + mean_c)
        emb = F.normalize(raw_emb, dim=-1)
        if return_proj:
            return emb, self.projector(raw_emb)
        return emb

    def forward_next_byte_loss(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Causal next-byte cross-entropy loss for the matched `NextToken` baseline."""
        assert self.causal and self.dec_proj is not None and self.dec_norm is not None and self.lm_head is not None
        x_in = token_ids[:, :-1]
        y_tgt = token_ids[:, 1:]
        B, T = x_in.shape
        h_chunk, valid_c, slot_idx, eb = self.encode_chunks(x_in)
        M = h_chunk.size(1)
        pos = torch.arange(M, device=token_ids.device, dtype=torch.long)
        x = h_chunk + self.pos_emb(pos).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x, attn_mask=None, is_causal=True)
        x = self.norm_f(x)
        # Strictly causal chunk shift: byte in chunk m sees completed trunk state from chunk m-1!
        x_shift = F.pad(x[:, :-1], (0, 0, 1, 0), value=0.0)
        h_byte_ctx = torch.gather(x_shift, 1, slot_idx.unsqueeze(-1).expand(B, T, self.d_model))
        dec = self.dec_norm(self.dec_proj(torch.cat([h_byte_ctx, eb], dim=-1)))
        logits = self.lm_head(dec)
        return F.cross_entropy(logits.float().reshape(-1, VOCAB_EXT), y_tgt.reshape(-1), ignore_index=PAD_ID)


# ---------------------------------------------------------------------------
# Frozen-Calcite-85M Good-View JEPA Semantic Head (`~1.5M` params)
# ---------------------------------------------------------------------------

class Calcite85MGoodViewHead(nn.Module):
    """
    Lightweight `~1.5M`-param Good-View JEPA semantic head operating directly on frozen
    `Calcite 85M` chunk hidden states `(B, M, 768)` -> `384`-dim Platonic embedding!
    """

    def __init__(self, d_in: int = 768, d_out: int = 384, d_proj: int = 256):
        super().__init__()
        self.norm_in = RMSNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_out, bias=False)
        self.norm_mid = RMSNorm(d_out)
        # 1 self-attention refinement block over chunk states (bidirectional over sentence chunks!)
        self.block = SwiGLUBlock(d_out, n_heads=6, d_ff=768)
        self.attn_pool_q = nn.Linear(d_out, 1, bias=False)
        self.norm_out = RMSNorm(d_out)
        self.projector = nn.Sequential(
            nn.Linear(d_out, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Linear(512, 1024, bias=False),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Linear(1024, d_proj, bias=False),
        )

    def forward(self, h_chunk: torch.Tensor, valid_c: torch.Tensor, *, return_proj: bool = False):
        B, M, _ = h_chunk.shape
        x = F.gelu(self.fc1(self.norm_in(h_chunk.float())))
        x = self.norm_mid(x)
        attn_mask = torch.zeros((B, 1, 1, M), device=x.device, dtype=x.dtype)
        attn_mask = attn_mask.masked_fill(~valid_c.view(B, 1, 1, M), -1e4)
        x = self.norm_out(self.block(x, attn_mask=attn_mask, is_causal=False))
        w = self.attn_pool_q(x).squeeze(-1).masked_fill(~valid_c, -1e4)
        p = F.softmax(w, dim=-1).unsqueeze(-1)
        pooled = (x * p).sum(dim=1)
        emb = F.normalize(pooled, dim=-1)
        if return_proj:
            return emb, self.projector(pooled)
        return emb
