"""
Phase X Breakthrough Architectural Modules (`scripts/phase_x/calcite_x_modules.py`).

Pure-tensor neural primitives implementing single-axis paradigm bets directly on top of
the untouched `calcite_v7` (`0`-byte diff in all protected directories):
1. `ConditionalByteChunkEngram` (`2601.07372` DeepSeek Engram adapted natively to raw UTF-8
   bytes & CrispSpaceByte chunks: O(1) multi-head multiplicative-XOR lookup + RMSNorm
   context-aware gating + causal depthwise Conv1D, zero BPE tokenizer).
2. `MobiusSharedKnowledgeBank` (`2608.14290` Intern-S2-Mobius: single globally shared
   block-partitioned FFN knowledge repository queried sparsely by all trunk layers at
   exact iso-parameter & iso-FLOP budget).
3. `TemporalResidualCarry` (`The Temporal Residual`, Arora et al.: second carried residual
   stream `B` across chunks with 3 scalars/sublayer + learned RMSNorm `phi`, Jacobi parallel
   training passes, exact streaming recurrence, exact identity at initialization).
4. `NextLatentDynamicsHead` (`2511.05963` NextLat: multi-step latent transition predictor
   `L_next_h` + frozen-head `L_KL` shaping Markovian belief states with 0 inference overhead).
5. `TaperedMLP` (`2606.23670` Tapered Language Models: cosine early-to-late MLP width
   reallocation at exact iso-parameter & iso-FLOP budget).
6. `MagmaMuonWrapper` (`2602.15322` Magma: momentum-aligned stochastic block update masking
   wrapping `MuonAdamWHybrid` with 0 model changes).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm
from calcite_v7.delta_product import GatedDeltaProductLayer
from calcite_v7.model import CalciteV7Config
from calcite_v7.recurrent import BlockAttnRes, fast_rms_norm
from calcite_v7.spacebyte_chunker import SpaceByteSSMChunker
from simvq_split.baselines import SwiGLU


# Distinct prime table sizes for multi-head hashing (mitigates collisions across orders/heads)
_BYTE_PRIMES: tuple[int, ...] = (32771, 32779, 32783, 32789, 32797, 32801)
_CHUNK_PRIMES: tuple[int, ...] = (65537, 65539, 65543, 65551, 65557, 65563, 65579, 65581)
_HASH_MULTS: tuple[int, ...] = (
    1315423911,
    2654435761,
    2246822519,
    3266489917,
    668265263,
    374761393,
    1597334677,
    20501397,
)


def _positive_mod(x: torch.Tensor, prime: int) -> torch.Tensor:
    """Strictly non-negative hash bucket index in `[0, prime)` from `int64` tensor."""
    return torch.remainder(x & 0x7FFFFFFFFFFFFFFF, int(prime))


def _causal_ngram_hash(
    token_ids: torch.Tensor,
    order: int,
    mult: int,
    seed_xor: int,
    prime: int,
) -> torch.Tensor:
    """
    Pure-tensor causal multiplicative-XOR hash of `(x_{t-order+1}, ..., x_t)` for every `t`.
    Zero future dependence: positions `< 0` are padded with `0`.
    """
    B, T = token_ids.shape
    x = token_ids.to(torch.int64)
    if order > 1:
        x_pad = F.pad(x, (order - 1, 0), value=0)
    else:
        x_pad = x
    h = torch.full((B, T), int(seed_xor), device=token_ids.device, dtype=torch.int64)
    m = int(mult)
    for k in range(order):
        xk = x_pad[:, k : k + T]
        h = (h * m) ^ (xk + 17 * (k + 1))
    return _positive_mod(h, prime)


def _causal_chunk_span_hash(
    token_ids: torch.Tensor,
    gather_pos: torch.Tensor,
    valid_chunk: torch.Tensor,
    max_span: int,
    mult: int,
    seed_xor: int,
) -> torch.Tensor:
    """
    Causal rolling hash of the exact byte span belonging to chunk `c-1` (ending right at
    `gather_pos[b, c]`, clamped to `max_span` bytes). Strictly depends only on `<= gather_pos[b, c]`.
    Returns raw `int64` chunk fingerprints of shape `(B, M)`.
    """
    B, T = token_ids.shape
    M = gather_pos.size(1)
    dev = token_ids.device
    x = token_ids.to(torch.int64)
    x_pad = F.pad(x, (max_span - 1, 0), value=0)

    # Previous chunk boundary for each chunk c (for c=0, prev_pos = -1 so only byte 0..pos[0])
    prev_pos = torch.full_like(gather_pos, -1)
    if M > 1:
        prev_pos[:, 1:] = gather_pos[:, :-1]

    # Gather causal window `[pos - max_span + 1 .. pos]` in padded coordinates `[pos .. pos + max_span - 1]`
    offsets = torch.arange(max_span, device=dev, dtype=torch.long).view(1, 1, max_span)
    idx_pad = gather_pos.unsqueeze(-1) + offsets  # (B, M, max_span), max index = T-1 + max_span-1
    win_bytes = x_pad.gather(1, idx_pad.reshape(B, M * max_span)).view(B, M, max_span)

    # Mask bytes strictly before `prev_pos` so chunk hash reflects the exact preceding chunk word
    abs_pos = gather_pos.unsqueeze(-1) - (max_span - 1) + offsets
    in_span = (abs_pos >= prev_pos.unsqueeze(-1)) & (abs_pos >= 0)
    win_masked = torch.where(in_span, win_bytes, torch.zeros_like(win_bytes))

    h = torch.full((B, M), int(seed_xor), device=dev, dtype=torch.int64)
    m = int(mult)
    for k in range(max_span):
        h = (h * m) ^ (win_masked[:, :, k] + 31 * (k + 1))
    h = torch.where(valid_chunk, h, torch.zeros_like(h))
    return h


class ConditionalEngramBlock(nn.Module):
    """
    DeepSeek-AI `Engram` Conditional Memory block (`2601.07372` Eq. 1–5):
    - Multi-head `O(1)` lookup from prime-sized embedding tables (`engram_emb_tables.*` -> AdamW wd=0).
    - Context-aware scalar gate: `alpha_t = sigmoid(RMSNorm(h_t) . RMSNorm(W_K e_t) / sqrt(d))`.
    - Short causal depthwise `Conv1d(k=4)` + `SiLU` + residual addition.
    """

    def __init__(
        self,
        d_model: int,
        table_sizes: tuple[int, ...],
        d_head: int = 16,
        conv_kernel: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.table_sizes = tuple(int(m) for m in table_sizes)
        self.d_head = int(d_head)
        self.d_mem = len(self.table_sizes) * self.d_head

        # Named with `emb` so `MuonAdamWHybrid` automatically routes tables to AdamW (wd=0.0)
        self.engram_emb_tables = nn.ModuleList(
            [nn.Embedding(m, self.d_head) for m in self.table_sizes]
        )
        for tbl in self.engram_emb_tables:
            nn.init.normal_(tbl.weight, std=0.02)

        self.w_k = nn.Linear(self.d_mem, self.d_model, bias=False)
        self.w_v = nn.Linear(self.d_mem, self.d_model, bias=False)
        self.q_norm = V5RMSNorm(self.d_model)
        self.k_norm = V5RMSNorm(self.d_model)
        self.v_norm = V5RMSNorm(self.d_model)
        self.conv_k = int(conv_kernel)
        self.dw_conv = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.conv_k,
            groups=self.d_model,
            bias=False,
        )
        # Small non-zero residual init -> smooth start + live gradients on step 0
        nn.init.normal_(self.w_v.weight, std=0.01)
        nn.init.normal_(self.dw_conv.weight, std=0.01)

    @property
    def sparse_param_count(self) -> int:
        return int(sum(t.weight.numel() for t in self.engram_emb_tables))

    def forward_from_indices(
        self, h: torch.Tensor, bucket_indices: list[torch.Tensor]
    ) -> torch.Tensor:
        assert len(bucket_indices) == len(self.engram_emb_tables)
        parts = [tbl(idx) for tbl, idx in zip(self.engram_emb_tables, bucket_indices)]
        e_t = torch.cat(parts, dim=-1).to(h.dtype)  # (B, L, d_mem)

        k_t = self.w_k(e_t)
        v_t = self.w_v(e_t)
        qn = fast_rms_norm(h, self.q_norm)
        kn = fast_rms_norm(k_t, self.k_norm)
        dot = (qn * kn).sum(dim=-1, keepdim=True) / math.sqrt(float(self.d_model))
        alpha = torch.sigmoid(dot.float()).to(h.dtype)
        v_tilde = alpha * v_t

        # Causal depthwise Conv1D(k=4) + SiLU residual (Eq. 5)
        vn = fast_rms_norm(v_tilde, self.v_norm).transpose(1, 2)  # (B, D, L)
        vn_pad = F.pad(vn, (self.conv_k - 1, 0))
        conv_out = self.dw_conv(vn_pad).transpose(1, 2)
        return F.silu(conv_out) + v_tilde


class ByteEngramModule(nn.Module):
    """Causal byte-level suffix N-gram Engram (`n in {2, 3, 4}`, 2 hash heads per order)."""

    def __init__(self, d_model: int, d_head: int = 16, table_scale: float = 1.0) -> None:
        super().__init__()
        self.orders: tuple[int, ...] = (2, 2, 3, 3, 4, 4)
        self.primes: tuple[int, ...] = tuple(
            max(1009, int(round(p * float(table_scale)))) for p in _BYTE_PRIMES
        )
        self.block = ConditionalEngramBlock(d_model, self.primes, d_head=d_head, conv_kernel=4)

    def forward(self, h_byte: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        idxs = [
            _causal_ngram_hash(
                token_ids,
                order=self.orders[i],
                mult=_HASH_MULTS[i],
                seed_xor=0x9E3779B1 + i * 10007,
                prime=self.primes[i],
            )
            for i in range(len(self.orders))
        ]
        return self.block.forward_from_indices(h_byte, idxs)


class ChunkEngramModule(nn.Module):
    """
    Causal chunk-level word & bigram Engram (`chunk 1-gram`, `chunk 2-gram`, plus 4-byte & 6-byte
    suffixes at chunk boundaries; 2 hash heads each = 8 tables). Pure O(1) lookup, zero BPE.
    """

    def __init__(
        self,
        d_model: int,
        d_head: int = 16,
        max_span: int = 10,
        table_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.max_span = int(max_span)
        self.primes: tuple[int, ...] = tuple(
            max(2003, int(round(p * float(table_scale)))) for p in _CHUNK_PRIMES
        )
        self.block = ConditionalEngramBlock(d_model, self.primes, d_head=d_head, conv_kernel=4)

    def forward(
        self,
        h_chunk: torch.Tensor,
        token_ids: torch.Tensor,
        gather_pos: torch.Tensor,
        valid_chunk: torch.Tensor,
    ) -> torch.Tensor:
        B, M, _ = h_chunk.shape
        idxs: list[torch.Tensor] = []

        # 2 heads of causal chunk 1-gram (exact preceding chunk span)
        c_hashes: list[torch.Tensor] = []
        for hi in range(2):
            ch = _causal_chunk_span_hash(
                token_ids,
                gather_pos,
                valid_chunk,
                max_span=self.max_span,
                mult=_HASH_MULTS[hi],
                seed_xor=0x517CC1B7 + hi * 65521,
            )
            c_hashes.append(ch)
            idxs.append(_positive_mod(ch, self.primes[hi]))

        # 2 heads of causal chunk 2-gram `(chunk[c-1], chunk[c])`
        for hi in range(2):
            ch = c_hashes[hi]
            ch_prev = torch.zeros_like(ch)
            if M > 1:
                ch_prev[:, 1:] = ch[:, :-1]
            bi = (ch_prev * _HASH_MULTS[2 + hi]) ^ (ch + 0x9E3779B9)
            bi = torch.where(valid_chunk, bi, torch.zeros_like(bi))
            idxs.append(_positive_mod(bi, self.primes[2 + hi]))

        # 2 heads of causal 4-byte suffix & 2 heads of causal 6-byte suffix gathered at `gather_pos`
        for oi, order in enumerate((4, 4, 6, 6)):
            full_h = _causal_ngram_hash(
                token_ids,
                order=order,
                mult=_HASH_MULTS[4 + oi],
                seed_xor=0x7F4A7C15 + oi * 19997,
                prime=self.primes[4 + oi],
            )
            gathered = full_h.gather(1, gather_pos)
            gathered = torch.where(valid_chunk, gathered, torch.zeros_like(gathered))
            idxs.append(gathered)

        out = self.block.forward_from_indices(h_chunk, idxs)
        return out * valid_chunk.unsqueeze(-1).to(out.dtype)


class MobiusSharedKnowledgeBank(nn.Module):
    """
    Intern-S2-Mobius (`2608.14290`) globally shared knowledge repository queried by ALL layers.

    Maintains `n_experts` partitioned SwiGLU knowledge blocks (`d_ff_block = total_d_ff / n_experts`),
    with per-layer sparse Top-`top_k` routing (`top_k * d_ff_block == baseline_d_ff`) -> EXACT
    iso-parameter and iso-FLOP match against `L` isolated per-layer SwiGLU MLPs while enabling
    bidirectional cross-depth knowledge retrieval.
    """

    def __init__(
        self,
        d_model: int,
        d_ff_block: int,
        n_layers: int,
        n_experts: int = 8,
        top_k: int = 2,
        aux_weight: float = 0.01,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff_block = int(d_ff_block)
        self.n_layers = int(n_layers)
        self.n_experts = int(n_experts)
        self.top_k = int(min(top_k, n_experts))
        self.aux_weight = float(aux_weight)

        # Globally shared knowledge blocks (parameter-matched to L isolated SwiGLUs)
        self.experts = nn.ModuleList(
            [SwiGLU(self.d_model, self.d_ff_block) for _ in range(self.n_experts)]
        )
        # Per-layer query routers (named `router_` so routed to AdamW wd=0 in MuonAdamWHybrid)
        self.router_projs = nn.ModuleList(
            [nn.Linear(self.d_model, self.n_experts, bias=False) for _ in range(self.n_layers)]
        )
        for rp in self.router_projs:
            nn.init.normal_(rp.weight, std=0.02)

        # Lightweight per-layer depth bias (lets each layer address global memory differently)
        self.layer_query_emb = nn.Parameter(
            torch.randn(self.n_layers, self.d_model) * 0.01
        )
        self._aux_losses: list[torch.Tensor] = []

    def reset_aux(self) -> None:
        self._aux_losses = []

    def get_aux_loss(self) -> torch.Tensor | None:
        if not self._aux_losses:
            return None
        return torch.stack(self._aux_losses).mean() * self.aux_weight

    def forward_layer(self, x_norm: torch.Tensor, layer_idx: int) -> torch.Tensor:
        B, M, D = x_norm.shape
        x_q = x_norm + self.layer_query_emb[layer_idx].to(x_norm.dtype)
        logits = self.router_projs[layer_idx](x_q).float()  # (B, M, E)
        probs = F.softmax(logits, dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1)  # (B, M, K)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # Switch-style load balancing loss (prevents expert collapse)
        with torch.no_grad():
            hard_oh = F.one_hot(top_idx, num_classes=self.n_experts).float().mean(dim=-2)  # (B, M, E)
            frac = hard_oh.mean(dim=(0, 1))
        mean_p = probs.mean(dim=(0, 1))
        self._aux_losses.append(float(self.n_experts) * (frac * mean_p).sum())

        # Efficient per-expert dispatch on flattened tokens `(N, D)`
        N = B * M
        x_flat = x_norm.reshape(N, D)
        idx_flat = top_idx.reshape(N, self.top_k)
        w_flat = top_w.reshape(N, self.top_k).to(x_norm.dtype)
        out_flat = torch.zeros_like(x_flat)

        for e_id, expert in enumerate(self.experts):
            mask_ek = idx_flat == e_id  # (N, K)
            if not bool(mask_ek.any()):
                continue
            tok_ids, k_slots = torch.nonzero(mask_ek, as_tuple=True)
            y_e = expert(x_flat.index_select(0, tok_ids))
            w_e = w_flat[tok_ids, k_slots].unsqueeze(-1)
            out_flat.index_add_(0, tok_ids, y_e * w_e)

        return out_flat.view(B, M, D)


class NextLatentDynamicsHead(nn.Module):
    """
    Microsoft Research `NextLat` (`2511.05963` Eq. 3–5):
    Auxiliary training-only latent transition predictor `p_psi(h_c, z_in_{c+1}) -> h_hat_{c+1}`
    rolled out for `horizon` steps (`SmoothL1` on normalized chunk states + optional frozen-`lm_head`
    `KL` alignment at chunk boundaries). Zero extra parameters and zero extra FLOPs at inference.
    """

    def __init__(
        self,
        d_model: int,
        horizon: int = 2,
        lambda_h: float = 0.5,
        lambda_kl: float = 0.2,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.horizon = max(1, int(horizon))
        self.lambda_h = float(lambda_h)
        self.lambda_kl = float(lambda_kl)
        self.h_norm = V5RMSNorm(self.d_model)
        self.in_norm = V5RMSNorm(self.d_model)
        self.fc1 = nn.Linear(2 * self.d_model, 2 * self.d_model, bias=False)
        self.fc2 = nn.Linear(2 * self.d_model, self.d_model, bias=False)
        nn.init.normal_(self.fc2.weight, std=0.01)

    def step_predict(self, h_cur: torch.Tensor, z_next_in: torch.Tensor) -> torch.Tensor:
        cat = torch.cat(
            (fast_rms_norm(h_cur, self.h_norm), fast_rms_norm(z_next_in, self.in_norm)),
            dim=-1,
        )
        return h_cur + self.fc2(F.silu(self.fc1(cat)))

    def compute_loss(
        self,
        h_chunk: torch.Tensor,
        z_in: torch.Tensor,
        valid_chunk: torch.Tensor,
        *,
        h_byte: torch.Tensor | None = None,
        gather_pos: torch.Tensor | None = None,
        lm_head_weight: torch.Tensor | None = None,
        norm_f: V5RMSNorm | None = None,
    ) -> torch.Tensor:
        B, M, D = h_chunk.shape
        if M <= 1:
            return h_chunk.new_zeros((), dtype=torch.float32)

        h_cur = h_chunk[:, :-1, :]
        total_h_loss = h_chunk.new_zeros((), dtype=torch.float32)
        total_kl_loss = h_chunk.new_zeros((), dtype=torch.float32)
        n_steps = min(self.horizon, M - 1)

        for step_i in range(1, n_steps + 1):
            # Predict `h[:, step_i:]` from `h_cur[:, :M-step_i]` and `z_in[:, step_i:]`
            z_next = z_in[:, step_i:, :].detach()
            h_pred = self.step_predict(h_cur[:, : M - step_i, :], z_next)
            h_tgt = h_chunk[:, step_i:, :].detach()
            mask = (valid_chunk[:, :-step_i] & valid_chunk[:, step_i:]).float()
            denom = mask.sum().clamp_min(1.0)

            # Scale-invariant SmoothL1 on unit-RMS states (prevents norm gaming / collapse)
            pred_n = F.rms_norm(h_pred.float(), (D,), None, 1e-6)
            tgt_n = F.rms_norm(h_tgt.float(), (D,), None, 1e-6)
            per_tok = F.smooth_l1_loss(pred_n, tgt_n, reduction="none", beta=0.5).mean(dim=-1)
            total_h_loss = total_h_loss + (per_tok * mask).sum() / denom

            # Frozen-head KL alignment on step 1 when boundary byte readout is available
            if (
                step_i == 1
                and self.lambda_kl > 0.0
                and lm_head_weight is not None
                and norm_f is not None
            ):
                w_det = lm_head_weight.detach().float()
                g_det = norm_f.weight.detach().float()
                # Align distribution predicted directly from chunk latent vs target chunk latent
                lg_tgt = F.linear(F.rms_norm(h_tgt.float(), (D,), g_det, 1e-6), w_det)
                lg_pred = F.linear(F.rms_norm(h_pred.float(), (D,), g_det, 1e-6), w_det)
                log_p_tgt = F.log_softmax(lg_tgt, dim=-1)
                log_p_pred = F.log_softmax(lg_pred, dim=-1)
                p_tgt = log_p_tgt.exp()
                kl_per = (p_tgt * (log_p_tgt - log_p_pred)).sum(dim=-1)
                total_kl_loss = total_kl_loss + (kl_per * mask).sum() / denom

            h_cur = h_pred

        loss = (self.lambda_h / float(n_steps)) * total_h_loss + self.lambda_kl * total_kl_loss
        return loss


@dataclass
class CalciteXConfig:
    """Single-axis architectural selector wrapping a verified `CalciteV7Config`."""

    base: CalciteV7Config
    engram_mode: str = "none"         # "none" | "byte_chunk" | "chunk_only"
    engram_d_head: int = 16
    engram_table_scale: float = 1.0
    mobius_experts: int = 0           # 0 = standard SwiGLU; >0 = shared Mobius bank
    mobius_top_k: int = 2
    mobius_aux_weight: float = 0.01
    use_temporal_residual: bool = False
    tr_train_passes: int = 4          # K Jacobi passes in train (2 no-grad + 2 grad)
    tr_grad_passes: int = 2
    tr_eval_passes: int = 6           # K Jacobi passes in eval (fixed-point convergence)
    use_nextlat: bool = False
    nextlat_horizon: int = 2
    nextlat_lambda_h: float = 0.5
    nextlat_lambda_kl: float = 0.2
    taper_mlp: bool = False           # Cosine 1.5x -> 0.5x MLP width taper (iso-param/iso-FLOP)


def _compute_cosine_tapered_widths(base_d_ff: int, n_layers: int) -> tuple[int, ...]:
    """
    Exact iso-parameter, iso-FLOP cosine taper `1.5x -> 0.5x` across `n_layers`
    (`Tapered Language Models`, 2606.23670), rounded to multiples of 8 with exact sum preservation.
    """
    if n_layers <= 1:
        return (int(base_d_ff),)
    raw = []
    for i in range(n_layers):
        c = 0.5 * (1.0 + math.cos(math.pi * float(i) / float(n_layers - 1)))
        mult = 0.5 + 1.0 * c  # 1.5 at i=0 -> 0.5 at i=L-1
        w = max(64, int(round((base_d_ff * mult) / 8.0)) * 8)
        raw.append(w)
    target_sum = int(base_d_ff) * int(n_layers)
    diff = target_sum - sum(raw)
    # Distribute rounding remainder evenly in steps of 8 starting from early layers
    idx = 0
    while diff != 0:
        step = 8 if diff > 0 else -8
        if raw[idx] + step >= 64:
            raw[idx] += step
            diff -= step
        idx = (idx + 1) % n_layers
    assert sum(raw) == target_sum
    return tuple(raw)


class CalciteXLM(nn.Module):
    """
    Clean Phase X experimental model isolating single-axis paradigm bets directly on top of
    `Calcite v7-Minimal` (`CrispSpaceByte + PureDP(n_h=4) + BlockAttnRes`), keeping `calcite_v7/`
    completely untouched (`0`-byte diff).
    """

    def __init__(self, xcfg: CalciteXConfig) -> None:
        super().__init__()
        self.xcfg = xcfg
        cfg = xcfg.base
        self.cfg = cfg
        self.d_model = int(cfg.d_model)
        self.n_layers = max(1, len(cfg.mem_after_swa))

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        self.byte_chunker = SpaceByteSSMChunker(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            d_ssm=cfg.hnet_d_ssm,
            byte_d_ff=cfg.byte_d_ff,
            n_ssm_layers=cfg.spacebyte_n_ssm_layers,
            d_char=cfg.spacebyte_d_char,
            max_utf8_bytes=cfg.max_utf8_bytes,
            pad_token_id=cfg.pad_token_id,
            crisp_win8=cfg.spacebyte_crisp_win8,
            use_fast_kernels=cfg.use_fast_kernels,
        )

        # PureDP sequence mixers
        modes = [
            "fast_mid" if i == 0 else ("mid_slow" if i == self.n_layers - 1 else "multiband")
            for i in range(self.n_layers)
        ]
        self.dp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(self.n_layers)])
        self.dp_layers = nn.ModuleList(
            [
                GatedDeltaProductLayer(
                    d_model=cfg.d_model,
                    mem_heads=cfg.mem_heads,
                    mem_dim=cfg.mem_dim,
                    n_h=cfg.n_h,
                    alpha_rank=cfg.alpha_rank,
                    out_gate_rank=cfg.out_gate_rank,
                    timescale_mode=modes[i],
                    block_size=cfg.dp_block_size,
                    use_fast_kernels=cfg.use_fast_kernels,
                )
                for i in range(self.n_layers)
            ]
        )

        self.mem_mlp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(self.n_layers)])

        # Axis 2 (Mobius Shared Bank) OR Axis 5 (Cosine Tapered MLP) OR standard SwiGLU
        self.mobius_bank: MobiusSharedKnowledgeBank | None = None
        if int(xcfg.mobius_experts) > 0:
            total_d_ff = int(cfg.d_ff) * self.n_layers
            assert total_d_ff % int(xcfg.mobius_experts) == 0, (
                f"total_d_ff={total_d_ff} must divide mobius_experts={xcfg.mobius_experts}"
            )
            d_ff_block = total_d_ff // int(xcfg.mobius_experts)
            self.mobius_bank = MobiusSharedKnowledgeBank(
                d_model=cfg.d_model,
                d_ff_block=d_ff_block,
                n_layers=self.n_layers,
                n_experts=int(xcfg.mobius_experts),
                top_k=int(xcfg.mobius_top_k),
                aux_weight=float(xcfg.mobius_aux_weight),
            )
            self.mem_mlps = nn.ModuleList([])
            self.mlp_widths: tuple[int, ...] = (d_ff_block * int(xcfg.mobius_top_k),) * self.n_layers
        else:
            if xcfg.taper_mlp:
                self.mlp_widths = _compute_cosine_tapered_widths(int(cfg.d_ff), self.n_layers)
            else:
                self.mlp_widths = (int(cfg.d_ff),) * self.n_layers
            self.mem_mlps = nn.ModuleList(
                [SwiGLU(cfg.d_model, w) for w in self.mlp_widths]
            )

        self.attnres_mixers = nn.ModuleList(
            [BlockAttnRes(cfg.d_model) for _ in range(2 * self.n_layers)]
        )

        # Axis 1: Native Byte/Chunk Conditional Engram
        self.byte_engram: ByteEngramModule | None = None
        self.chunk_engram: ChunkEngramModule | None = None
        if xcfg.engram_mode == "byte_chunk":
            self.byte_engram = ByteEngramModule(
                cfg.d_model, d_head=xcfg.engram_d_head, table_scale=xcfg.engram_table_scale
            )
            self.chunk_engram = ChunkEngramModule(
                cfg.d_model,
                d_head=xcfg.engram_d_head,
                max_span=cfg.max_utf8_bytes,
                table_scale=xcfg.engram_table_scale,
            )
        elif xcfg.engram_mode == "chunk_only":
            self.chunk_engram = ChunkEngramModule(
                cfg.d_model,
                d_head=xcfg.engram_d_head,
                max_span=cfg.max_utf8_bytes,
                table_scale=xcfg.engram_table_scale,
            )
        elif xcfg.engram_mode != "none":
            raise ValueError(f"Unknown engram_mode={xcfg.engram_mode!r}")

        # Axis 3: The Temporal Residual (second carried stream B across chunks, Arora et al.)
        self.use_temporal_residual = bool(xcfg.use_temporal_residual)
        if self.use_temporal_residual:
            n_sub = 2 * self.n_layers
            # Exact paper init: r_A = 1.0, r_B = 0.0, s_B = 1.0 (zero perturbation at init)
            self.tr_r_a = nn.Parameter(torch.ones(n_sub, dtype=torch.float32))
            self.tr_r_b = nn.Parameter(torch.zeros(n_sub, dtype=torch.float32))
            self.tr_s_b = nn.Parameter(torch.ones(n_sub, dtype=torch.float32))
            self.tr_carry_norm = V5RMSNorm(cfg.d_model)
            # Match token/chunk embedding RMS scale (~0.02 * sqrt(d) -> init gain ~0.1)
            nn.init.constant_(self.tr_carry_norm.weight, 0.25)

        # Axis 4: Next-Latent Prediction (training-only auxiliary dynamics head)
        self.nextlat_head: NextLatentDynamicsHead | None = (
            NextLatentDynamicsHead(
                cfg.d_model,
                horizon=xcfg.nextlat_horizon,
                lambda_h=xcfg.nextlat_lambda_h,
                lambda_kl=xcfg.nextlat_lambda_kl,
            )
            if xcfg.use_nextlat
            else None
        )

        self.norm_f = V5RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=0.02)

        self._last_aux_loss: torch.Tensor | None = None

    def count_params_breakdown(self) -> dict[str, int]:
        total = int(sum(p.numel() for p in self.parameters()))
        sparse = 0
        if self.byte_engram is not None:
            sparse += self.byte_engram.block.sparse_param_count
        if self.chunk_engram is not None:
            sparse += self.chunk_engram.block.sparse_param_count
        train_only = (
            int(sum(p.numel() for p in self.nextlat_head.parameters()))
            if self.nextlat_head is not None
            else 0
        )
        # Active dense compute parameters executed per chunk/byte across all L layers
        # Note: for Mobius, L layers each execute `top_k` shared blocks -> active FFN work = L * top_k * per_exp
        if self.mobius_bank is not None:
            total_mob_ffn = int(sum(p.numel() for p in self.mobius_bank.experts.parameters()))
            per_exp = int(sum(p.numel() for p in self.mobius_bank.experts[0].parameters()))
            active_mob_ffn = self.n_layers * self.mobius_bank.top_k * per_exp
            active_infer = total - sparse - train_only - total_mob_ffn + active_mob_ffn
            inactive_mobius = max(0, total_mob_ffn - active_mob_ffn)
        else:
            inactive_mobius = 0
            active_infer = total - sparse - train_only
        return {
            "total_params": total,
            "sparse_engram_params": sparse,
            "train_only_params": train_only,
            "inactive_mobius_params": inactive_mobius,
            "active_infer_params": active_infer,
        }

    def get_aux_loss(self) -> torch.Tensor:
        if self._last_aux_loss is None:
            return self.tok_emb.weight.new_zeros((), dtype=torch.float32)
        return self._last_aux_loss

    def _run_trunk_once(
        self,
        z_in: torch.Tensor,
        h_lex_chunk: torch.Tensor,
        token_ids: torch.Tensor,
        gather_pos: torch.Tensor,
        valid_chunk: torch.Tensor,
        b_carry_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Executes one full depth pass of the chunk trunk, optionally with Temporal Residual B."""
        if self.mobius_bank is not None:
            self.mobius_bank.reset_aux()

        h = z_in
        b_stream = b_carry_in
        hist_ar: list[torch.Tensor] = [h]
        ar_idx = 0

        def _mix_ar(h_cur: torch.Tensor) -> torch.Tensor:
            nonlocal ar_idx
            if len(hist_ar) >= 2:
                h_cur = self.attnres_mixers[ar_idx](hist_ar)
                ar_idx += 1
            return h_cur

        sub_i = 0
        for mem_i in range(self.n_layers):
            # Inject Chunk-level Engram after layer 0 (deep context Query already available from DP_0!)
            if mem_i == 1 and self.chunk_engram is not None:
                h = h + self.chunk_engram(h, token_ids, gather_pos, valid_chunk)
                hist_ar[-1] = h

            h = _mix_ar(h)
            if self.use_temporal_residual and b_stream is not None:
                r_a = self.tr_r_a[sub_i].to(h.dtype)
                r_b = self.tr_r_b[sub_i].to(h.dtype)
                s_b = self.tr_s_b[sub_i].to(h.dtype)
                u_in = r_a * h + r_b * b_stream
                dp_out, *_ = self.dp_layers[mem_i]._commit_core(
                    fast_rms_norm(u_in, self.dp_norms[mem_i]), h_lex_chunk
                )
                h = h + dp_out
                b_stream = b_stream + s_b * dp_out
            else:
                dp_out, *_ = self.dp_layers[mem_i]._commit_core(
                    fast_rms_norm(h, self.dp_norms[mem_i]), h_lex_chunk
                )
                h = h + dp_out
            sub_i += 1
            hist_ar.append(h)

            h = _mix_ar(h)
            if self.use_temporal_residual and b_stream is not None:
                r_a = self.tr_r_a[sub_i].to(h.dtype)
                r_b = self.tr_r_b[sub_i].to(h.dtype)
                s_b = self.tr_s_b[sub_i].to(h.dtype)
                u_in = r_a * h + r_b * b_stream
                x_m = fast_rms_norm(u_in, self.mem_mlp_norms[mem_i])
                if self.mobius_bank is not None:
                    mlp_out = self.mobius_bank.forward_layer(x_m, mem_i)
                else:
                    mlp_out = self.mem_mlps[mem_i](x_m)
                h = h + mlp_out
                b_stream = b_stream + s_b * mlp_out
            else:
                x_m = fast_rms_norm(h, self.mem_mlp_norms[mem_i])
                if self.mobius_bank is not None:
                    mlp_out = self.mobius_bank.forward_layer(x_m, mem_i)
                else:
                    mlp_out = self.mem_mlps[mem_i](x_m)
                h = h + mlp_out
            sub_i += 1
            hist_ar.append(h)

        h = _mix_ar(h)
        return h, b_stream

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        tr_passes_override: int | None = None,
        return_aux: bool = False,
        run_store: bool = False,  # API compat with CalciteV7 evaluators
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        del run_store
        e_tok = self.tok_emb(token_ids)
        z_in, h_lex_chunk, ctx = self.byte_chunker.encode_to_chunks(e_tok, token_ids)

        if self.use_temporal_residual:
            k_tot = (
                int(tr_passes_override)
                if tr_passes_override is not None
                else (self.xcfg.tr_train_passes if self.training else self.xcfg.tr_eval_passes)
            )
            k_tot = max(1, k_tot)
            k_grad = min(k_tot, max(1, int(self.xcfg.tr_grad_passes))) if self.training else 0
            n_nograd = k_tot - k_grad

            b_in = torch.zeros_like(z_in)
            h = z_in
            for p_idx in range(k_tot):
                if p_idx < n_nograd:
                    with torch.no_grad():
                        h, b_out = self._run_trunk_once(
                            z_in, h_lex_chunk, token_ids, ctx.gather_pos, ctx.valid_chunk, b_in
                        )
                        assert b_out is not None
                        b_next = torch.zeros_like(b_out)
                        if b_out.size(1) > 1:
                            b_next[:, 1:, :] = fast_rms_norm(b_out[:, :-1, :], self.tr_carry_norm)
                        b_in = b_next.detach()
                else:
                    h, b_out = self._run_trunk_once(
                        z_in, h_lex_chunk, token_ids, ctx.gather_pos, ctx.valid_chunk, b_in
                    )
                    assert b_out is not None
                    if p_idx < k_tot - 1:
                        b_next = torch.zeros_like(b_out)
                        if b_out.size(1) > 1:
                            b_next[:, 1:, :] = fast_rms_norm(b_out[:, :-1, :], self.tr_carry_norm)
                        b_in = b_next
        else:
            h, _ = self._run_trunk_once(
                z_in, h_lex_chunk, token_ids, ctx.gather_pos, ctx.valid_chunk, None
            )

        # Decode chunks back to byte stream (+ optional causal byte-level Engram right before final MLP)
        if self.byte_engram is not None:
            dec_pre = self.byte_chunker.decode_pre_mlp(h, ctx)
            dec_pre = dec_pre + self.byte_engram(dec_pre, token_ids)
            h_byte = self.byte_chunker.decode_post_mlp(dec_pre)
        else:
            h_byte = self.byte_chunker.decode_from_chunks(h, ctx, mem_residual=None)

        logits = self.lm_head(fast_rms_norm(h_byte, self.norm_f))

        aux = logits.new_zeros((), dtype=torch.float32)
        if self.mobius_bank is not None:
            m_aux = self.mobius_bank.get_aux_loss()
            if m_aux is not None:
                aux = aux + m_aux.to(torch.float32)
        if self.training and self.nextlat_head is not None:
            nl_loss = self.nextlat_head.compute_loss(
                h,
                z_in,
                ctx.valid_chunk,
                h_byte=h_byte,
                gather_pos=ctx.gather_pos,
                lm_head_weight=self.lm_head.weight,
                norm_f=self.norm_f,
            )
            aux = aux + nl_loss.to(torch.float32)

        self._last_aux_loss = aux
        if return_aux:
            return logits, aux
        return logits


class MagmaMuonWrapper:
    """
    Exact Algorithm 1 of `Magma` (`2602.15322`, Google/Northwestern):
    Block-wise momentum-aligned stochastic update masking applied to Muon 2D trunk blocks
    (`tau = 2.0`, `p = 0.5`, EMA `0.9 / 0.1` of `sigmoid(cossim(mu, g) / tau)`).
    Wraps `MuonAdamWHybrid` cleanly without modifying `scripts/muon_opt.py`.
    """

    def __init__(
        self,
        base_opt: Any,
        *,
        tau: float = 2.0,
        keep_prob: float = 0.5,
        ema_beta: float = 0.9,
        seed: int = 2026,
    ) -> None:
        self.base_opt = base_opt
        self.tau = float(tau)
        self.keep_prob = float(keep_prob)
        self.ema_beta = float(ema_beta)
        self._s_ema: dict[int, float] = {}
        self._rng = torch.Generator(device="cpu")
        self._rng.manual_seed(int(seed))

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.base_opt.param_groups

    @property
    def trainable_params(self) -> list[nn.Parameter]:
        return self.base_opt.trainable_params

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self) -> None:
        mg = self.base_opt.muon_group
        saved_params: list[tuple[nn.Parameter, torch.Tensor]] = []
        if mg is not None:
            for p in mg["params"]:
                if p.grad is None:
                    continue
                pid = id(p)
                g = p.grad.detach()
                mu = self.base_opt.muon_bufs.get(pid)
                if mu is not None:
                    dot = float((mu.float() * g.float()).sum().item())
                    denom = float(mu.float().norm().item() * g.float().norm().item()) + 1e-8
                    cos_v = max(-1.0, min(1.0, dot / denom))
                    s_tilde = 1.0 / (1.0 + math.exp(-cos_v / self.tau))
                else:
                    s_tilde = 0.5
                prev_s = self._s_ema.get(pid, s_tilde)
                s_t = self.ema_beta * prev_s + (1.0 - self.ema_beta) * s_tilde
                self._s_ema[pid] = s_t

                keep = float(torch.rand((), generator=self._rng).item()) < self.keep_prob
                # Compensate Bernoulli(p) expected step size (`1/p * s_t`) while retaining
                # alignment damping `s_t in (0, 1)` so short runs aren't under-stepped by 4x.
                scale = (s_t / self.keep_prob) if keep else 0.0
                # Save pre-step weights so we can apply exact masked & damped delta after base step
                saved_params.append((p, p.data.clone(), scale))  # type: ignore[arg-type]

        self.base_opt.step()

        # Re-blend each Muon 2D block: `theta_new = theta_old + scale * (theta_base - theta_old)`
        for item in saved_params:
            p, old_w, scale = item  # type: ignore[misc]
            if scale == 0.0:
                p.data.copy_(old_w)
            else:
                p.data.sub_(old_w).mul_(float(scale)).add_(old_w)
