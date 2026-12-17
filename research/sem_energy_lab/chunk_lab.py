"""
Regime-2 Chunk-Level Semantic Energy Lab (`research/sem_energy_lab/chunk_lab.py`).

Tests the core discovery from Regime 1 (where whole-sentence pooling compressed minimal
contradictions to cos = 0.967 - 0.983 across ALL 13 models):
  Instead of pooling a whole 96-byte sentence into 1 vector BEFORE cross-context interaction,
  every passage is tokenized purely by UTF-8 space boundaries (`CrispSpaceByte`, 0 regex/BPE)
  into word/entity/number chunks (<= 16 bytes/chunk, M <= 176 chunks/passage), so every
  entity ("Elena"), room ("cellar"), number ("14"), and negation ("not") is its OWN node
  in the energy graph.

Evaluates on the EXACT SAME `SemEnergyBench` (`sem_energy_bench_v1.json`) with fair matched
chunk-level controls, all energy branches at chunk granularity, and 3 targeted combinations:
  Controls:
    - Chunk_C1_AR: Causal PureDP(n_h=4) over word chunks
    - Chunk_C2_BiLM: Packed-prefix Bidirectional LOO PureDP over word chunks (0 self-leak!)
    - Chunk_C3_Discrim: Data-matched backprop BCE discriminator on generic chunk neighbors
  Chunk-Level Energy Branches:
    - Chunk_B1_AnchoredFSQ_Potts: Stop-grad anchored FSQ (0 collapse!) + Potts Masked PL + Simplex ODE
    - Chunk_B2_MPF: Local unary + directional pairwise MPF Factor-Graph Energy (0 CD / 0 HVP / 0 BPTT)
    - Chunk_B3_FreeEnergy_FPF: Free-Energy associative relaxation inside PureDP S_t + 0-BPTT FPF
    - Chunk_B5_HAMUX_FPF: Non-autoregressive Bidirectional HAMUX Lyapunov Canvas + 0-BPTT FPF
    - Chunk_B6_ZeroBP_EqProp: 100% Backprop-free LSR-DenseAM Finite-Nudge EqProp/CHL at chunk level
  Targeted Hybrid Combinations:
    - ComboA_ChunkOPF_MPF_Unif: B4 OPF + B2 Chunk MPF + B8 Contextualized Unification & Calibrated Engram
    - ComboB_ChunkBiLM_OPF_MPF: Generative Chunk BiLM PLL + B4 OPF + B2 Chunk MPF
    - ComboC_ChunkOPF_Folding_CRAM: Chunk Contextualized Spans + B4 OPF + B7 4-Invariant Classical CRAM
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite.delta_product import GatedDeltaProductLayer
from calcite.primitives import BOS_ID, BYTE_OFFSET, EOS_ID, PAD_ID, RMSNorm, SwiGLU, UTF8_VOCAB_SIZE

from .bench import BaseEnergyModel, build_or_load_benchmark, cuda_cleanup, evaluate_model_on_bench
from .common import cosine_wsd_lr, make_lab_optimizer, set_opt_lr_mult

CHUNK_BYTES = 16
MAX_CHUNKS_TRAIN = 112
MAX_CHUNKS_EVAL = 176


# =============================================================================
# 1. Pure UTF-8 CrispSpaceByte Chunk Tokenizer (Zero Regex, Zero BPE!)
# =============================================================================


def passage_to_word_chunks(spans: list[str], max_chunks: int = MAX_CHUNKS_EVAL) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Splits each raw UTF-8 span strictly on UTF-8 ASCII space (0x20), keeping exact
    `span_ids[m] in {0..S-1}` so per-chunk energies aggregate cleanly back to each span s.
    """
    toks = np.zeros((max_chunks, CHUNK_BYTES), dtype=np.int64)
    span_ids = np.full((max_chunks,), -1, dtype=np.int64)
    valid = np.zeros((max_chunks,), dtype=np.bool_)
    m = 0
    for s_idx, text in enumerate(spans):
        raw = text.encode("utf-8", errors="ignore")
        parts = raw.split(b" ")
        for p in parts:
            if not p:
                continue
            if m >= max_chunks:
                break
            p_cut = p[: CHUNK_BYTES - 2]
            row = [BOS_ID] + [b + BYTE_OFFSET for b in p_cut] + [EOS_ID]
            toks[m, : len(row)] = row
            span_ids[m] = s_idx
            valid[m] = True
            m += 1
        if m >= max_chunks:
            break
    return toks, span_ids, valid


def encode_passages_chunks(
    passages: list[list[str]],
    device: torch.device,
    max_chunks: int = MAX_CHUNKS_EVAL,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(passages)
    raw_items = [passage_to_word_chunks(p, max_chunks=max_chunks) for p in passages]
    m_max = max(int(it[2].sum()) for it in raw_items)
    m_max = max(4, min(max_chunks, m_max))
    toks = np.zeros((B, m_max, CHUNK_BYTES), dtype=np.int64)
    sids = np.full((B, m_max), -1, dtype=np.int64)
    vm = np.zeros((B, m_max), dtype=np.bool_)
    for b, (t, s, v) in enumerate(raw_items):
        toks[b] = t[:m_max]
        sids[b] = s[:m_max]
        vm[b] = v[:m_max]
    return (
        torch.from_numpy(toks).to(device),
        torch.from_numpy(sids).to(device),
        torch.from_numpy(vm).to(device),
    )


def aggregate_chunk_to_span_energies(
    chunk_e: torch.Tensor,  # (B, M) float
    span_ids: torch.Tensor, # (B, M) long
    passages: list[list[str]],
) -> tuple[list[float], list[list[float]]]:
    """
    Aggregates per-chunk energy back to per-span energy via 0.4*mean + 0.6*max
    (captures a single wrong room/number/negation word inside a 14-word sentence
    without diluting it 14-to-1) and total passage energy via 0.65*mean + 0.35*max.
    """
    B = len(passages)
    ce_cpu = chunk_e.float().cpu().numpy()
    si_cpu = span_ids.cpu().numpy()
    tots: list[float] = []
    pers: list[list[float]] = []
    for b in range(B):
        S = len(passages[b])
        se: list[float] = []
        for s in range(S):
            vals = ce_cpu[b][si_cpu[b] == s]
            if vals.size == 0:
                se.append(0.0)
            else:
                se.append(float(0.4 * vals.mean() + 0.6 * vals.max()))
        pers.append(se)
        arr = np.asarray(se, dtype=np.float64)
        tots.append(float(0.65 * arr.mean() + 0.35 * arr.max()))
    return tots, pers


class CleanChunkTrainingStream:
    """Pre-encoded clean UTF-8 word-chunk stream (60% real prose, 40% clean BeliefRev)."""

    def __init__(self, bench: dict[str, Any], seed: int = 2026):
        self.seed = seed
        prose = bench["train_prose"]
        belief = [ep["clean_spans"] for ep in bench["belief_train"]]

        def _pack(plist: list[list[str]], m_lim: int):
            N = len(plist)
            t_arr = np.zeros((N, m_lim, CHUNK_BYTES), dtype=np.uint16)
            s_arr = np.full((N, m_lim), -1, dtype=np.int16)
            v_arr = np.zeros((N, m_lim), dtype=np.bool_)
            for i, p in enumerate(plist):
                t, s, v = passage_to_word_chunks(p, max_chunks=m_lim)
                t_arr[i] = t.astype(np.uint16)
                s_arr[i] = s.astype(np.int16)
                v_arr[i] = v
            return t_arr, s_arr, v_arr

        self.p_t, self.p_s, self.p_v = _pack(prose, MAX_CHUNKS_TRAIN)
        self.b_t, self.b_s, self.b_v = _pack(belief, MAX_CHUNKS_TRAIN)

    def sample_batch(self, step: int, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        rng = random.Random(self.seed * 1_000_003 + step * 97 + 13)
        is_prose = (step % 5) in (0, 1, 2)
        if is_prose:
            t_src, s_src, v_src, pfx = self.p_t, self.p_s, self.p_v, "P"
        else:
            t_src, s_src, v_src, pfx = self.b_t, self.b_s, self.b_v, "B"
        idxs = [rng.randrange(len(t_src)) for _ in range(batch_size)]
        v_np = v_src[idxs]
        m_max = max(8, int(v_np.sum(axis=1).max()))
        toks = torch.from_numpy(t_src[idxs, :m_max].astype(np.int64)).to(device, non_blocking=True)
        sids = torch.from_numpy(s_src[idxs, :m_max].astype(np.int64)).to(device, non_blocking=True)
        mask = torch.from_numpy(v_np[:, :m_max]).to(device, non_blocking=True)
        dig = hashlib.sha256(f"{self.seed}:{step}:{pfx}:{idxs[:4]}".encode()).hexdigest()[:12]
        return toks, sids, mask, dig


# =============================================================================
# 2. Shared Fast Chunk Modules & Batch-Invariant Packed Bidirectional LOO Helper
# =============================================================================


def reverse_valid_prefix(x: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Reverses ONLY the contiguous valid prefix [0..L_b-1] of each sample b so that
    padding stays strictly at the END [L_b..M-1], guaranteeing zero padding drift
    and exact batch-length invariance in backward PureDP passes!
    Returns (x_rev, rev_idx) where rev_idx is an involution on [0..L_b-1].
    """
    B, M, D = x.shape
    lengths = valid_mask.long().sum(dim=1, keepdim=True)  # (B, 1)
    pos = torch.arange(M, device=x.device).unsqueeze(0)  # (1, M)
    in_valid = pos < lengths
    rev_idx = torch.where(in_valid, (lengths - 1 - pos).clamp(min=0, max=M - 1), pos)
    x_rev = torch.gather(x, 1, rev_idx.unsqueeze(-1).expand(B, M, D))
    x_rev = x_rev * in_valid.unsqueeze(-1).to(x.dtype)
    return x_rev, rev_idx


def unreverse_valid_prefix(h_rev: torch.Tensor, rev_idx: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    B, M, D = h_rev.shape
    h_out = torch.gather(h_rev, 1, rev_idx.unsqueeze(-1).expand(B, M, D))
    return h_out * valid_mask.unsqueeze(-1).to(h_rev.dtype)


def run_packed_loo_puredp(
    x: torch.Tensor,
    valid_mask: torch.Tensor,
    bos_f: torch.Tensor,
    eos_b: torch.Tensor,
    fwd_layers: nn.ModuleList,
    bwd_layers: nn.ModuleList,
    fuse: nn.Linear,
    norm_f: nn.Module,
) -> torch.Tensor:
    """
    Exact zero-self-leak, batch-padding-invariant bidirectional LOO PureDP context:
      - hf[b, i] depends strictly on x[b, 0..i-1]
      - hb[b, i] depends strictly on x[b, i+1..L_b-1] (0 right-padding before eos_b!)
    """
    B = x.size(0)
    xm = x * valid_mask.unsqueeze(-1).to(x.dtype)
    hf = torch.cat([bos_f.expand(B, 1, -1), xm[:, :-1, :]], dim=1)
    for blk in fwd_layers:
        hf = blk(hf)
    hf = hf * valid_mask.unsqueeze(-1).to(hf.dtype)

    xr, rev_idx = reverse_valid_prefix(xm, valid_mask)
    hb = torch.cat([eos_b.expand(B, 1, -1), xr[:, :-1, :]], dim=1)
    for blk in bwd_layers:
        hb = blk(hb)
    hb = unreverse_valid_prefix(hb, rev_idx, valid_mask)
    return norm_f(fuse(torch.cat([hf, hb], dim=-1))) * valid_mask.unsqueeze(-1).to(x.dtype)


class ChunkByteEncoder(nn.Module):
    """Pure UTF-8 word-chunk encoder: (B, M, 16) -> (B, M, d_model)."""

    def __init__(self, d_model: int = 160, d_byte: int = 64):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(UTF8_VOCAB_SIZE, d_byte, padding_idx=PAD_ID)
        self.conv1 = nn.Conv1d(d_byte, d_byte, kernel_size=3, padding=1, groups=d_byte)
        self.pw1 = nn.Linear(d_byte, 2 * d_byte, bias=False)
        self.conv2 = nn.Conv1d(d_byte, d_byte, kernel_size=3, padding=1, groups=d_byte)
        self.pw2 = nn.Linear(d_byte, 2 * d_byte, bias=False)
        self.norm = RMSNorm(d_byte)
        self.pos_w = nn.Parameter(torch.randn(CHUNK_BYTES, 3) * 0.25)
        self.proj = nn.Linear(3 * d_byte, d_model, bias=False)
        self.out_norm = RMSNorm(d_model)

    def forward(self, chunk_tokens: torch.Tensor) -> torch.Tensor:
        B, M, L = chunk_tokens.shape
        flat = chunk_tokens.reshape(B * M, L)
        valid = (flat != PAD_ID).float()
        h = self.emb(flat) * valid.unsqueeze(-1)
        a, g = self.pw1(self.conv1(h.transpose(1, 2)).transpose(1, 2)).chunk(2, dim=-1)
        h = (h + a * F.silu(g)) * valid.unsqueeze(-1)
        a2, g2 = self.pw2(self.conv2(h.transpose(1, 2)).transpose(1, 2)).chunk(2, dim=-1)
        h = self.norm((h + a2 * F.silu(g2)) * valid.unsqueeze(-1))
        w = F.softmax(self.pos_w.unsqueeze(0).masked_fill(valid.unsqueeze(-1) < 0.5, -1e4), dim=1)
        pooled = torch.einsum("nld,nlq->nqd", h, w).reshape(B * M, -1)
        out = self.out_norm(self.proj(pooled))
        c_val = (valid.sum(dim=-1, keepdim=True) > 0.5).to(out.dtype)
        return (out * c_val).reshape(B, M, self.d_model)


class ChunkByteReconHead(nn.Module):
    """Tiny 1-word byte GRU decoder (16 bytes max)."""

    def __init__(self, d_cond: int = 160, d_dec: int = 96):
        super().__init__()
        self.emb = nn.Embedding(UTF8_VOCAB_SIZE, d_dec, padding_idx=PAD_ID)
        self.c_h0 = nn.Linear(d_cond, d_dec)
        self.gru = nn.GRU(d_dec, d_dec, batch_first=True)
        self.lm_head = nn.Linear(d_dec, UTF8_VOCAB_SIZE, bias=False)

    def nll(self, cond: torch.Tensor, chunk_tokens: torch.Tensor) -> torch.Tensor:
        x_in = chunk_tokens[:, :-1]
        y_tgt = chunk_tokens[:, 1:]
        h0 = torch.tanh(self.c_h0(cond)).unsqueeze(0).contiguous()
        out, _ = self.gru(self.emb(x_in), h0)
        logits = self.lm_head(out)
        loss = F.cross_entropy(logits.reshape(-1, UTF8_VOCAB_SIZE).float(), y_tgt.reshape(-1), ignore_index=PAD_ID, reduction="none")
        loss = loss.view(x_in.size(0), -1)
        vf = (y_tgt != PAD_ID).float()
        return (loss * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)


class PureDPChunkBlock(nn.Module):
    def __init__(self, d_model: int = 160, mem_heads: int = 4, mem_dim: int = 32, n_h: int = 4, d_ff: int = 448):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.dp = GatedDeltaProductLayer(
            d_model=d_model, mem_heads=mem_heads, mem_dim=mem_dim, n_h=n_h, alpha_rank=16, out_gate_rank=16
        )
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dp(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


def make_generic_chunk_neighbors(
    tokens: torch.Tensor,   # (B, M, L)
    span_ids: torch.Tensor, # (B, M)
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Strictly domain-agnostic self-supervised chunk-level corruptions on clean text
    (0 test-template leakage!):
      - 1/3 swap 2 random valid word-chunks inside the same passage
      - 1/3 replace 2 random word-chunks with chunks from another passage in batch
      - 1/3 swap two whole spans' chunks AND re-index `neg_sids` & `fmask` accurately!
    Returns (neg_tokens, neg_span_ids, fault_chunk_mask [B, M] float).
    """
    B, M, _ = tokens.shape
    neg = tokens.clone()
    neg_sids = span_ids.clone()
    fmask = torch.zeros((B, M), device=tokens.device, dtype=torch.float32)
    for b in range(B):
        n_v = int(valid_mask[b].sum().item())
        if n_v < 8:
            continue
        mode = b % 3
        if mode == 0:
            i, j = random.sample(range(n_v), 2)
            tmp = neg[b, i].clone()
            neg[b, i] = neg[b, j]
            neg[b, j] = tmp
            fmask[b, i] = 1.0
            fmask[b, j] = 1.0
        elif mode == 1:
            other = (b + random.randint(1, max(1, B - 1))) % B
            o_nv = max(1, int(valid_mask[other].sum().item()))
            for _ in range(2):
                k = random.randrange(n_v)
                ok = random.randrange(o_nv)
                neg[b, k] = tokens[other, ok]
                fmask[b, k] = 1.0
        else:
            s_max = int(span_ids[b, :n_v].max().item())
            if s_max >= 2:
                s1, s2 = random.sample(range(s_max + 1), 2)
                order = []
                new_sids_list = []
                new_f_list = []
                for s_cur in range(s_max + 1):
                    src = s2 if s_cur == s1 else (s1 if s_cur == s2 else s_cur)
                    idx_src = (span_ids[b] == src).nonzero(as_tuple=False).squeeze(-1)
                    if idx_src.numel() == 0:
                        continue
                    order.append(idx_src)
                    new_sids_list.append(torch.full((idx_src.numel(),), s_cur, device=tokens.device, dtype=span_ids.dtype))
                    is_sw = 1.0 if (s_cur == s1 or s_cur == s2) else 0.0
                    new_f_list.append(torch.full((idx_src.numel(),), is_sw, device=tokens.device, dtype=torch.float32))
                perm = torch.cat(order, dim=0)
                L_p = perm.numel()
                neg[b, :L_p] = tokens[b, perm]
                neg_sids[b, :L_p] = torch.cat(new_sids_list, dim=0)
                fmask[b, :L_p] = torch.cat(new_f_list, dim=0)
            else:
                i, j = random.sample(range(n_v), 2)
                tmp = neg[b, i].clone()
                neg[b, i] = neg[b, j]
                neg[b, j] = tmp
                fmask[b, i] = 1.0
                fmask[b, j] = 1.0
    return neg, neg_sids, fmask


# =============================================================================
# 3. Fair Chunk-Level Backprop Controls: Chunk_C1_AR, Chunk_C2_BiLM, Chunk_C3_Discrim
# =============================================================================


class ChunkC1ARModel(nn.Module, BaseEnergyModel):
    """Causal PureDP(n_h=4) LM over CrispSpaceByte word-chunks."""

    name = "Chunk_C1_AR"

    def __init__(self, d_model: int = 160, n_layers: int = 4, d_ff: int = 448):
        super().__init__()
        self.d_model = d_model
        self.score_mode = "default"  # "default" | "nll_only" | "cos_only"
        self.enc = ChunkByteEncoder(d_model=d_model)
        self.bos = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.layers = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.dec = ChunkByteReconHead(d_cond=d_model, d_dec=96)
        self.pred_v = nn.Linear(d_model, d_model)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_chunk_nll(self, toks: torch.Tensor, valid_mask: torch.Tensor):
        B, M, L = toks.shape
        x = self.enc(toks) * valid_mask.unsqueeze(-1).to(torch.float32)
        x = x.to(self.bos.dtype)
        h = torch.cat([self.bos.expand(B, 1, -1), x[:, :-1, :]], dim=1)
        for blk in self.layers:
            h = blk(h)
        h = self.norm_f(h)
        nll = self.dec.nll(h.reshape(B * M, self.d_model), toks.reshape(B * M, L)).view(B, M)
        pv = F.normalize(self.pred_v(h).float(), dim=-1, eps=1e-6)
        tv = F.normalize(x.float(), dim=-1, eps=1e-6)
        cos_e = 1.0 - (pv * tv).sum(dim=-1)
        return nll, cos_e, (pv, tv)

    def training_loss(self, toks: torch.Tensor, sids: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, M, _ = toks.shape
        nll, _, (pv, tv) = self.forward_chunk_nll(toks, valid_mask)
        vf = valid_mask.float()
        l_nll = ((nll * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)).mean()
        sim = torch.einsum("bid,bjd->bij", pv, tv) / 0.10
        sim = sim.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        lab = torch.arange(M, device=toks.device).unsqueeze(0).expand(B, M)
        l_nce = F.cross_entropy(sim.reshape(-1, M), lab.reshape(-1), reduction="none").view(B, M)
        vm = valid_mask.clone()
        vm[:, 0] = False
        l_nce = (l_nce * vm.float()).sum() / vm.float().sum().clamp(min=1.0)
        loss = l_nll + 0.3 * l_nce
        return loss, {"nll": float(l_nll.item()), "nce": float(l_nce.item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, sids, mask = encode_passages_chunks(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            nll, cos_e, _ = self.forward_chunk_nll(toks, mask)
        if self.score_mode == "nll_only":
            ce = nll.clone()
        elif self.score_mode == "cos_only":
            ce = cos_e.clone()
        else:
            ce = nll + 0.5 * cos_e
        if ce.size(1) > 1:
            ce[:, 0] = (ce[:, 1:] * mask[:, 1:].float()).sum(dim=-1) / mask[:, 1:].float().sum(dim=-1).clamp(min=1.0)
        return aggregate_chunk_to_span_energies(ce, sids, passages)


class ChunkC2BiLMModel(nn.Module, BaseEnergyModel):
    """Packed Bidirectional Leave-One-Out PureDP over word-chunks (exact zero self-leak PLL!)."""

    name = "Chunk_C2_BiLM"

    def __init__(self, d_model: int = 160, n_layers: int = 3, d_ff: int = 320):
        super().__init__()
        self.d_model = d_model
        self.score_mode = "default"  # "default" | "nll_only" | "cos_only"
        self.enc = ChunkByteEncoder(d_model=d_model)
        self.bos_f = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_b = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.bwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)
        self.dec = ChunkByteReconHead(d_cond=d_model, d_dec=96)
        self.pred_v = nn.Linear(d_model, d_model)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_loo(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return run_packed_loo_puredp(x, valid_mask, self.bos_f, self.eos_b, self.fwd, self.bwd, self.fuse, self.norm_f)

    def forward_chunk_pll(self, toks: torch.Tensor, valid_mask: torch.Tensor):
        B, M, L = toks.shape
        x = self.enc(toks)
        c_loo = self.encode_loo(x, valid_mask)
        nll = self.dec.nll(c_loo.reshape(B * M, self.d_model), toks.reshape(B * M, L)).view(B, M)
        pv = F.normalize(self.pred_v(c_loo).float(), dim=-1, eps=1e-6)
        tv = F.normalize(x.float(), dim=-1, eps=1e-6)
        cos_e = 1.0 - (pv * tv).sum(dim=-1)
        return nll, cos_e, (pv, tv)

    def training_loss(self, toks: torch.Tensor, sids: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, M, _ = toks.shape
        nll, _, (pv, tv) = self.forward_chunk_pll(toks, valid_mask)
        vf = valid_mask.float()
        l_nll = ((nll * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)).mean()
        sim = torch.einsum("bid,bjd->bij", pv, tv) / 0.10
        sim = sim.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        lab = torch.arange(M, device=toks.device).unsqueeze(0).expand(B, M)
        l_nce = (F.cross_entropy(sim.reshape(-1, M), lab.reshape(-1), reduction="none").view(B, M) * vf).sum() / vf.sum().clamp(min=1.0)
        loss = l_nll + 0.3 * l_nce
        return loss, {"pll": float(l_nll.item()), "nce": float(l_nce.item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, sids, mask = encode_passages_chunks(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            nll, cos_e, _ = self.forward_chunk_pll(toks, mask)
        if self.score_mode == "nll_only":
            ce = nll
        elif self.score_mode == "cos_only":
            ce = cos_e
        else:
            ce = nll + 0.5 * cos_e
        return aggregate_chunk_to_span_energies(ce, sids, passages)


class ChunkC3DiscrimModel(nn.Module, BaseEnergyModel):
    """Fair data-matched backprop BCE discriminator over word chunks."""

    name = "Chunk_C3_Discrim"

    def __init__(self, d_model: int = 160, n_layers: int = 3, d_ff: int = 320):
        super().__init__()
        self.d_model = d_model
        self.enc = ChunkByteEncoder(d_model=d_model)
        self.bos_f = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_b = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.bwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)
        self.cls = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1))
        self.dec = ChunkByteReconHead(d_cond=d_model, d_dec=96)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_logits(self, toks: torch.Tensor, valid_mask: torch.Tensor):
        x = self.enc(toks)
        c_loo = run_packed_loo_puredp(x, valid_mask, self.bos_f, self.eos_b, self.fwd, self.bwd, self.fuse, self.norm_f)
        per_c = self.cls(torch.cat([x, c_loo], dim=-1)).squeeze(-1).float()
        return per_c, c_loo

    def training_loss(self, toks: torch.Tensor, sids: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, M, L = toks.shape
        per_pos, c_loo = self.forward_logits(toks, valid_mask)
        neg_toks, _, fmask = make_generic_chunk_neighbors(toks, sids, valid_mask)
        per_neg, _ = self.forward_logits(neg_toks, valid_mask)

        vf = valid_mask.float()
        l_pos = (F.binary_cross_entropy_with_logits(per_pos, torch.zeros_like(per_pos), reduction="none") * vf).sum() / vf.sum().clamp(min=1.0)
        w_neg = (1.0 + 12.0 * fmask) * vf
        l_neg = (F.binary_cross_entropy_with_logits(per_neg, fmask, reduction="none") * w_neg).sum() / w_neg.sum().clamp(min=1.0)
        p_pos = per_pos.masked_fill(~valid_mask, -1e4).max(dim=-1).values
        p_neg = per_neg.masked_fill(~valid_mask, -1e4).max(dim=-1).values
        l_pass = 0.5 * (
            F.binary_cross_entropy_with_logits(p_pos, torch.zeros_like(p_pos))
            + F.binary_cross_entropy_with_logits(p_neg, torch.ones_like(p_neg))
        )
        l_pll = (self.dec.nll(c_loo.reshape(B * M, self.d_model), toks.reshape(B * M, L)).view(B, M) * vf).sum() / vf.sum().clamp(min=1.0)
        loss = l_pass + 0.6 * (l_pos + l_neg) + 0.25 * l_pll
        return loss, {"bce": float(l_pass.item()), "site": float((l_pos + l_neg).item()), "pll": float(l_pll.item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, sids, mask = encode_passages_chunks(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            per_c, _ = self.forward_logits(toks, mask)
        return aggregate_chunk_to_span_energies(per_c, sids, passages)


# =============================================================================
# 4. Chunk-Level Energy Branches: B1 (Anchored FSQ-Potts), B2 (MPF), B3 (FE-DP), B5 (HAMUX), B6 (Zero-BP)
# =============================================================================


class ChunkB1AnchoredFSQPottsModel(nn.Module, BaseEnergyModel):
    """
    Branch #1 rescued at chunk granularity with STOP-GRAD ANCHORED FSQ (fixes Regime-1
    discrete codebook collapse!):
      - `enc + to_fsq + code_emb + dec` are trained ONLY by chunk byte reconstruction +
        marginal entropy balance, guaranteeing non-collapsed discrete semantic codes!
      - Potts local pairwise + packed LOO PureDP fields train strictly via Besag Masked PL
        on DETACHED discrete codes (0 BPTT, 0 HVP, 0 collapse!).
      - Evaluated 100% by pure Potts Masked PL + 4-step Simplex ODE energy (0 byte decoder!).
    """

    name = "Chunk_B1_AnchoredFSQ_Potts"

    def __init__(self, d_model: int = 160, k_factors: int = 8, c_states: int = 8, pair_win: int = 6):
        super().__init__()
        self.d_model = d_model
        self.K = k_factors
        self.C = c_states
        self.pair_win = pair_win

        self.enc = ChunkByteEncoder(d_model=d_model)
        self.to_fsq = nn.Linear(d_model, k_factors)
        self.code_emb = nn.Embedding(k_factors * c_states, d_model)
        self.code_norm = RMSNorm(d_model)
        self.dec = ChunkByteReconHead(d_cond=d_model, d_dec=96)

        # Potts local pairwise + bidirectional LOO PureDP field generator
        r_p = 24
        self.potts_src = nn.Parameter(torch.randn(k_factors, c_states, r_p) * 0.15)
        self.potts_dst = nn.Parameter(torch.randn(k_factors, c_states, r_p) * 0.15)
        self.potts_rel = nn.Parameter(torch.randn(2 * pair_win, r_p) * 0.20)
        self.potts_bias = nn.Parameter(torch.zeros(k_factors, c_states))

        self.bos_f = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_b = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=320) for _ in range(2)])
        self.bwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=320) for _ in range(2)])
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)
        self.ctx_to_field = nn.Linear(d_model, k_factors * c_states)

    def count_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("dec."))

    def quantize_fsq(self, x: torch.Tensor):
        raw = torch.tanh(self.to_fsq(x).float())
        scaled = 0.5 * (raw + 1.0) * float(self.C - 1)
        codes = torch.round(scaled).clamp(0, self.C - 1).long()
        bins = torch.arange(self.C, device=x.device, dtype=torch.float32).view(1, 1, 1, self.C)
        soft_p = F.softmax(-4.0 * (scaled.unsqueeze(-1) - bins).pow(2), dim=-1)
        hard_p = F.one_hot(codes, num_classes=self.C).float()
        p_ste = hard_p + (soft_p - soft_p.detach())
        emb_tbl = self.code_emb.weight.view(self.K, self.C, self.d_model).float()
        z_disc = self.code_norm(torch.einsum("bmkc,kcd->bmd", p_ste, emb_tbl).to(x.dtype))
        return codes, p_ste, z_disc

    def potts_fields(self, p_codes: torch.Tensor, z_disc: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, M, K, C = p_codes.shape
        src = torch.einsum("bmkc,kcr->bmr", p_codes, self.potts_src) * valid_mask.unsqueeze(-1).float()
        agg = torch.zeros_like(src)
        for d in range(1, min(self.pair_win, M - 1) + 1):
            mv_f = (valid_mask[:, :-d] & valid_mask[:, d:]).unsqueeze(-1).float()
            # message from i-d -> i (index d-1) and i+d -> i (index pair_win + d - 1)
            agg[:, d:] = agg[:, d:] + src[:, :-d] * self.potts_rel[d - 1].float() * mv_f
            agg[:, :-d] = agg[:, :-d] + src[:, d:] * self.potts_rel[self.pair_win + d - 1].float() * mv_f
        agg = agg / float(max(1, 2 * self.pair_win))
        h_pair = torch.einsum("bmr,kcr->bmkc", agg, self.potts_dst)
        c_loo = run_packed_loo_puredp(z_disc, valid_mask, self.bos_f, self.eos_b, self.fwd, self.bwd, self.fuse, self.norm_f)
        h_ctx = self.ctx_to_field(c_loo).float().view(B, M, K, C)
        return h_pair + h_ctx + self.potts_bias.view(1, 1, K, C)

    def training_loss(self, toks: torch.Tensor, sids: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, M, L = toks.shape
        x = self.enc(toks)
        codes, p_ste, z_disc = self.quantize_fsq(x)
        vf = valid_mask.float()

        # 1. Stop-grad anchored FSQ codebook: ONLY chunk byte recon + marginal entropy update FSQ!
        l_rec = (self.dec.nll(z_disc.reshape(B * M, self.d_model), toks.reshape(B * M, L)).view(B, M) * vf).sum() / vf.sum().clamp(min=1.0)
        vm = valid_mask.reshape(-1)
        marg = p_ste.reshape(-1, self.K, self.C)[vm].mean(dim=0).clamp(min=1e-6)
        ent = -(marg * marg.log()).sum(dim=-1).mean()
        l_ent = math.log(float(self.C)) - ent

        # 2. Exact Besag Masked PL on DETACHED discrete codes (0 codebook collapse possible!)
        h_fields = self.potts_fields(p_ste.detach(), z_disc.detach(), valid_mask)
        pl = F.cross_entropy(h_fields.reshape(-1, self.C), codes.detach().reshape(-1), reduction="none").view(B, M, self.K).mean(dim=-1)
        l_pl = ((pl * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)).mean()

        loss = l_pl + 1.0 * l_rec + 0.35 * l_ent
        return loss, {"pl": float(l_pl.item()), "rec": float(l_rec.item()), "ent": float(ent.item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, sids, mask = encode_passages_chunks(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            x = self.enc(toks)
            codes, p_ste, z_disc = self.quantize_fsq(x)
            h_fields = self.potts_fields(p_ste, z_disc, mask)
            B, M, K, C = h_fields.shape
            v_ode = h_fields.clone()
            emb_tbl = self.code_emb.weight.view(K, C, self.d_model).float()
            for _ in range(4):
                p_ode = F.softmax(v_ode, dim=-1)
                z_ode = self.code_norm(torch.einsum("bmkc,kcd->bmd", p_ode, emb_tbl).to(x.dtype))
                h_ode = self.potts_fields(p_ode, z_ode, mask)
                v_ode = 0.6 * v_ode + 0.4 * h_ode
            pl0 = F.cross_entropy(h_fields.reshape(-1, C), codes.reshape(-1), reduction="none").view(B, M, K).mean(dim=-1)
            pl_ode = F.cross_entropy(v_ode.reshape(-1, C), codes.reshape(-1), reduction="none").view(B, M, K).mean(dim=-1)
            ce = 0.5 * (pl0 + pl_ode)
        return aggregate_chunk_to_span_energies(ce, sids, passages)


class ChunkB2MPFModel(nn.Module, BaseEnergyModel):
    """
    Branch #2 at CrispSpaceByte chunk granularity:
      Local unary + local-window directional pairwise factor-graph energy trained strictly
      via Minimum Probability Flow (0 CD, 0 HVP, 0 BPTT). Pure factor-graph energy at eval.
    """

    name = "Chunk_B2_MPF"

    def __init__(self, d_model: int = 160, n_layers: int = 3, d_ff: int = 320, pair_win: int = 6):
        super().__init__()
        self.d_model = d_model
        self.pair_win = pair_win
        self.enc = ChunkByteEncoder(d_model=d_model)
        self.bos_f = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_b = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.bwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)
        self.dec = ChunkByteReconHead(d_cond=d_model, d_dec=96)

        self.unary_mlp = nn.Sequential(nn.Linear(4 * d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1))
        self.pair_u = nn.Linear(d_model, 48, bias=False)
        self.pair_v = nn.Linear(d_model, 48, bias=False)
        self.rel_w = nn.Parameter(torch.randn(pair_win, 48) * 0.25)

    def count_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("dec."))

    def factor_energy(self, toks: torch.Tensor, valid_mask: torch.Tensor):
        B, M, _ = toks.shape
        x = self.enc(toks)
        c_loo = run_packed_loo_puredp(x, valid_mask, self.bos_f, self.eos_b, self.fwd, self.bwd, self.fuse, self.norm_f)

        e_u = self.unary_mlp(torch.cat([x, c_loo, x * c_loo, (x - c_loo).abs()], dim=-1)).squeeze(-1).float()
        pu = F.normalize(self.pair_u(x).float(), dim=-1, eps=1e-6)
        pv = F.normalize(self.pair_v(x).float(), dim=-1, eps=1e-6)
        e_p = torch.zeros((B, M), device=toks.device, dtype=torch.float32)
        for d in range(1, min(self.pair_win, M - 1) + 1):
            mv = (valid_mask[:, :-d] & valid_mask[:, d:]).float()
            dot = -torch.einsum("bmd,d,bmd->bm", pu[:, :-d], self.rel_w[d - 1].float(), pv[:, d:]) * mv
            e_p[:, :-d] = e_p[:, :-d] + 0.5 * dot
            e_p[:, d:] = e_p[:, d:] + 0.5 * dot
        per_c = e_u + e_p / float(self.pair_win)
        return per_c, c_loo

    def training_loss(self, toks: torch.Tensor, sids: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, M, L = toks.shape
        per_pos, c_loo = self.factor_energy(toks, valid_mask)
        neg_toks, _, fmask = make_generic_chunk_neighbors(toks, sids, valid_mask)
        per_neg, _ = self.factor_energy(neg_toks, valid_mask)

        vf = valid_mask.float()
        e_pos = 0.5 * ((per_pos * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)) + 0.5 * torch.logsumexp(per_pos.masked_fill(~valid_mask, -1e4), dim=-1)
        e_neg = 0.5 * ((per_neg * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)) + 0.5 * torch.logsumexp(per_neg.masked_fill(~valid_mask, -1e4), dim=-1)
        l_mpf = torch.exp(((e_pos - e_neg) * 0.5).clamp(-6.0, 6.0)).mean()

        has_f = fmask.sum(dim=-1) > 0.5
        if has_f.any():
            fm = fmask[has_f]
            um = (vf[has_f] - fm).clamp(min=0.0)
            ef = (per_neg[has_f] * fm).sum(dim=-1) / fm.sum(dim=-1).clamp(min=1.0)
            ec = (per_neg[has_f] * um).sum(dim=-1) / um.sum(dim=-1).clamp(min=1.0)
            l_loc = torch.exp(((ec - ef) * 0.5).clamp(-6.0, 6.0)).mean()
        else:
            l_loc = torch.zeros((), device=toks.device)

        l_pll = (self.dec.nll(c_loo.reshape(B * M, self.d_model), toks.reshape(B * M, L)).view(B, M) * vf).sum() / vf.sum().clamp(min=1.0)
        l_reg = 0.005 * (per_pos.pow(2).mean() + per_neg.pow(2).mean())
        loss = l_mpf + 0.7 * l_loc + 0.25 * l_pll + l_reg
        return loss, {"mpf": float(l_mpf.item()), "loc": float(l_loc.item()), "gap": float((e_neg - e_pos).mean().item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, sids, mask = encode_passages_chunks(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            per_c, _ = self.factor_energy(toks, mask)
        return aggregate_chunk_to_span_energies(per_c, sids, passages)


class ChunkB3FreeEnergyFPFModel(nn.Module, BaseEnergyModel):
    """
    Branch #3 at chunk granularity: exact 1-axis ablation over Chunk_C1_AR!
    Replaces last 1 PureDP layer with Free-Energy S_t associative relaxation (K=2) + 0-BPTT FPF.
    """

    name = "Chunk_B3_FreeEnergy_FPF"

    def __init__(self, d_model: int = 160, d_ff: int = 448, k_relax: int = 2):
        super().__init__()
        from .wave1_models import FreeEnergyPureDPBlock

        self.d_model = d_model
        self.score_mode = "default"  # "default" | "nll_only" | "cos_only" | "fe_only"
        self.enc = ChunkByteEncoder(d_model=d_model)
        self.bos = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.base_layers = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=d_ff) for _ in range(3)])
        self.fe_layer = FreeEnergyPureDPBlock(d_model=d_model, d_ff=d_ff, k_relax=k_relax)
        self.norm_f = RMSNorm(d_model)
        self.dec = ChunkByteReconHead(d_cond=d_model, d_dec=96)
        self.pred_v = nn.Linear(d_model, d_model)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_full(self, toks: torch.Tensor, valid_mask: torch.Tensor):
        B, M, L = toks.shape
        x = (self.enc(toks) * valid_mask.unsqueeze(-1).to(torch.float32)).to(self.bos.dtype)
        h = torch.cat([self.bos.expand(B, 1, -1), x[:, :-1, :]], dim=1)
        for blk in self.base_layers:
            h = blk(h)
        h, e_fe = self.fe_layer(h)
        h = self.norm_f(h)
        nll = self.dec.nll(h.reshape(B * M, self.d_model), toks.reshape(B * M, L)).view(B, M)
        pv = F.normalize(self.pred_v(h).float(), dim=-1, eps=1e-6)
        tv = F.normalize(x.float(), dim=-1, eps=1e-6)
        cos_e = 1.0 - (pv * tv).sum(dim=-1)
        return nll, cos_e, e_fe, (pv, tv)

    def training_loss(self, toks: torch.Tensor, sids: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, M, _ = toks.shape
        nll, _, e_fe, (pv, tv) = self.forward_full(toks, valid_mask)
        vf = valid_mask.float()
        l_nll = ((nll * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)).mean()
        l_fe = ((e_fe * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)).mean()
        sim = torch.einsum("bid,bjd->bij", pv, tv) / 0.10
        sim = sim.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        lab = torch.arange(M, device=toks.device).unsqueeze(0).expand(B, M)
        vm = valid_mask.clone()
        vm[:, 0] = False
        l_nce = (F.cross_entropy(sim.reshape(-1, M), lab.reshape(-1), reduction="none").view(B, M) * vm.float()).sum() / vm.float().sum().clamp(min=1.0)
        loss = l_nll + 0.3 * l_nce + 0.05 * l_fe
        return loss, {"nll": float(l_nll.item()), "nce": float(l_nce.item()), "fe": float(l_fe.item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, sids, mask = encode_passages_chunks(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            nll, cos_e, e_fe, _ = self.forward_full(toks, mask)
        if self.score_mode == "nll_only":
            ce = nll.clone()
        elif self.score_mode == "cos_only":
            ce = cos_e.clone()
        elif self.score_mode == "fe_only":
            ce = e_fe.clone()
        else:
            ce = nll + 0.5 * cos_e
        if ce.size(1) > 1:
            ce[:, 0] = (ce[:, 1:] * mask[:, 1:].float()).sum(dim=-1) / mask[:, 1:].float().sum(dim=-1).clamp(min=1.0)
        return aggregate_chunk_to_span_energies(ce, sids, passages)


class ChunkB5HAMUXCanvasFPFModel(nn.Module, BaseEnergyModel):
    """
    Branch #5 at word-chunk granularity:
      Non-autoregressive bidirectional HAMUX Lyapunov Energy Canvas with symmetric
      distance-biased attention + Hopfield memory (strict dE/dt <= 0, exact analytical
      gradient!) trained by Masked Chunk Reconstruction + 0-BPTT Fixed-Point Forcing!
    """

    name = "Chunk_B5_HAMUX_FPF"

    def __init__(self, d_model: int = 128, n_heads: int = 4, m_hopfield: int = 128, k_relax: int = 5, max_dist: int = 32):
        super().__init__()
        self.d_model = d_model
        self.H = n_heads
        self.D_h = d_model // n_heads
        self.k_relax = k_relax
        self.max_dist = max_dist
        self.beta_att = 1.5
        self.beta_mem = 1.5
        self.score_mode = "default"  # "default" (relax_pred) | "canvas_only" | "nll_only"

        self.enc = ChunkByteEncoder(d_model=d_model, d_byte=48)
        self.mask_vec = nn.Parameter(torch.randn(1, 1, d_model) * 0.05)
        self.W_q = nn.Parameter(torch.randn(d_model, d_model) * (0.6 / math.sqrt(d_model)))
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, max_dist + 1))
        self.xi_mem = nn.Parameter(torch.randn(m_hopfield, d_model) * (0.5 / math.sqrt(d_model)))
        self.lam_att = nn.Parameter(torch.tensor(0.8))
        self.lam_mem = nn.Parameter(torch.tensor(0.3))
        self.dec = ChunkByteReconHead(d_cond=d_model, d_dec=96)
        self.pred_proj = nn.Linear(d_model, d_model)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def energy_and_grad(
        self,
        u: torch.Tensor,
        x_anchor: torch.Tensor,
        anchor_w: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact analytical energy E(u) and gradient dE/du with symmetric distance bias."""
        B, M, D = u.shape
        dt = torch.float64 if u.dtype == torch.float64 else torch.float32
        uf = u.to(dt)
        xf = x_anchor.to(dt)
        vm = valid_mask.to(dt)
        aw = anchor_w.to(dt) * vm
        phi = torch.tanh(uf)
        dphi = 1.0 - phi * phi

        e_quad = 0.5 * (uf * uf * vm.unsqueeze(-1)).sum(dim=(-1, -2)) / float(D)
        g_quad = (uf * vm.unsqueeze(-1)) / float(D)
        e_anch = 0.5 * (aw.unsqueeze(-1) * (uf - xf).pow(2)).sum(dim=(-1, -2)) / float(D)
        g_anch = (aw.unsqueeze(-1) * (uf - xf)) / float(D)

        lam_a = F.softplus(self.lam_att.to(dt))
        lam_m = F.softplus(self.lam_mem.to(dt))
        W_q = self.W_q.to(dt)
        q = (phi @ W_q).view(B, M, self.H, self.D_h).transpose(1, 2)  # (B, H, M, Dh)
        scale = 1.0 / math.sqrt(float(self.D_h))
        sim = torch.matmul(q, q.transpose(-1, -2)) * scale  # (B, H, M, M)

        # Symmetric distance bias b_{h, |i-j|} (independent of u -> exact gradient unchanged!)
        idx = torch.arange(M, device=u.device)
        dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs().clamp(max=self.max_dist)
        sim = sim + self.rel_bias.to(dt)[:, dist].unsqueeze(0)

        eye = torch.eye(M, device=u.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        pair_v = valid_mask.unsqueeze(1).unsqueeze(2) & valid_mask.unsqueeze(1).unsqueeze(3) & (~eye)
        has_nb = pair_v.any(dim=-1)
        logits_a = (self.beta_att * sim).masked_fill(~pair_v, -1e9)
        lse_a = torch.logsumexp(logits_a, dim=-1)
        lse_a = torch.where(has_nb, lse_a, torch.zeros_like(lse_a))
        e_att = -(lam_a / (self.beta_att * float(self.H * D))) * lse_a.sum(dim=(-1, -2))

        A = torch.softmax(logits_a, dim=-1).masked_fill(~has_nb.unsqueeze(-1), 0.0)
        A_sym = A + A.transpose(-1, -2)
        gq = -(lam_a * scale / float(self.H * D)) * torch.matmul(A_sym, q)
        gq_flat = gq.transpose(1, 2).reshape(B, M, D)
        g_att = (gq_flat @ W_q.T) * dphi * vm.unsqueeze(-1)

        xi = self.xi_mem.to(dt)
        s_m = (phi @ xi.T) / math.sqrt(float(D))
        lse_m = torch.logsumexp(self.beta_mem * s_m, dim=-1)
        e_mem = -(lam_m / (self.beta_mem * float(D))) * (lse_m * vm).sum(dim=-1)
        p_m = torch.softmax(self.beta_mem * s_m, dim=-1)
        g_mem = -(lam_m / (float(D) * math.sqrt(float(D)))) * ((p_m @ xi) * dphi * vm.unsqueeze(-1))

        return e_quad + e_anch + e_att + e_mem, g_quad + g_anch + g_att + g_mem

    def relax_fpf(self, u0: torch.Tensor, x_anchor: torch.Tensor, anchor_w: torch.Tensor, valid_mask: torch.Tensor, eta: float = 0.45):
        with torch.no_grad():
            u = u0.detach().float()
            e_c, g_c = self.energy_and_grad(u, x_anchor.detach(), anchor_w, valid_mask)
            for _ in range(max(0, self.k_relax - 1)):
                un = u - eta * g_c
                en, gn = self.energy_and_grad(un, x_anchor.detach(), anchor_w, valid_mask)
                acc = (en <= e_c + 1e-5).view(-1, 1, 1)
                u = torch.where(acc, un, u)
                e_c = torch.where(acc.view(-1), en, e_c)
                g_c = torch.where(acc, gn, g_c)
        u_fpf = u0.float() + (u - u0.detach().float())
        e_f, g_f = self.energy_and_grad(u_fpf, x_anchor, anchor_w, valid_mask)
        u_star = u_fpf - eta * g_f
        return u_star, e_f

    def training_loss(self, toks: torch.Tensor, sids: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, M, L = toks.shape
        x = self.enc(toks).float()
        # Mask 25% of valid chunks (non-autoregressive bidirectional denoising!)
        m_sel = (torch.rand((B, M), device=toks.device) < 0.25) & valid_mask
        # Ensure at least 1 masked chunk per sample
        none_m = ~m_sel.any(dim=1)
        if none_m.any():
            m_sel[none_m, 0] = True
        anchor_w = torch.where(m_sel, torch.zeros_like(valid_mask, dtype=torch.float32), torch.full_like(valid_mask, 2.0, dtype=torch.float32))
        u0 = torch.where(m_sel.unsqueeze(-1), self.mask_vec.float().expand(B, M, -1), x)
        u_star, e_f = self.relax_fpf(u0, x, anchor_w, valid_mask)

        # Decode masked chunks + cosine prediction
        nll = self.dec.nll(u_star.to(self.mask_vec.dtype).reshape(B * M, self.d_model), toks.reshape(B * M, L)).view(B, M)
        mf = m_sel.float()
        l_nll = (nll * mf).sum() / mf.sum().clamp(min=1.0)

        pv = F.normalize(self.pred_proj(u_star.to(self.mask_vec.dtype)).float(), dim=-1, eps=1e-6)
        tv = F.normalize(x, dim=-1, eps=1e-6)
        sim = torch.einsum("bid,bjd->bij", pv, tv) / 0.10
        sim = sim.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        lab = torch.arange(M, device=toks.device).unsqueeze(0).expand(B, M)
        l_nce = (F.cross_entropy(sim.reshape(-1, M), lab.reshape(-1), reduction="none").view(B, M) * mf).sum() / mf.sum().clamp(min=1.0)
        loss = l_nll + 0.35 * l_nce
        return loss, {"nll": float(l_nll.item()), "nce": float(l_nce.item()), "e_canv": float(e_f.mean().item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        """
        Block-masked bidirectional HAMUX relaxation: masks 1/4 of chunks in 4 strided
        parallel passes (only 4 forward calls regardless of M!) so every chunk is predicted
        from the bidirectional Lyapunov canvas with 0 self-leak!
        """
        self.eval()
        dev = next(self.parameters()).device
        toks, sids, mask = encode_passages_chunks(passages, dev)
        B, M, L = toks.shape
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            x = self.enc(toks).float()
            tv = F.normalize(x, dim=-1, eps=1e-6)
            if self.score_mode == "canvas_only":
                u_s, e_tot = self.relax_fpf(x, x, torch.full((B, M), 2.0, device=dev), mask)
                # Per-chunk mismatch after relaxing full canvas
                ce = (u_s - x).pow(2).mean(dim=-1)
                return aggregate_chunk_to_span_energies(ce, sids, passages)

            ce_nll = torch.zeros((B, M), device=dev, dtype=torch.float32)
            ce_cos = torch.zeros((B, M), device=dev, dtype=torch.float32)
            idx = torch.arange(M, device=dev)
            # 4 strided masking folds -> exact zero self-leak for every chunk in 4 batched calls!
            for r in range(4):
                m_sel = ((idx % 4 == r).unsqueeze(0)) & mask
                if not m_sel.any():
                    continue
                aw = torch.where(m_sel, torch.zeros((B, M), device=dev), torch.full((B, M), 2.0, device=dev))
                u0 = torch.where(m_sel.unsqueeze(-1), self.mask_vec.float().expand(B, M, -1), x)
                u_star, _ = self.relax_fpf(u0, x, aw, mask)
                nll_r = self.dec.nll(u_star.to(self.mask_vec.dtype).reshape(B * M, self.d_model), toks.reshape(B * M, L)).view(B, M)
                pv_r = F.normalize(self.pred_proj(u_star.to(self.mask_vec.dtype)).float(), dim=-1, eps=1e-6)
                cos_r = 1.0 - (pv_r * tv).sum(dim=-1)
                ce_nll = torch.where(m_sel, nll_r, ce_nll)
                ce_cos = torch.where(m_sel, cos_r, ce_cos)
            ce = ce_nll if self.score_mode == "nll_only" else (ce_nll + 0.5 * ce_cos)
        return aggregate_chunk_to_span_energies(ce, sids, passages)


class ChunkB6ZeroBPEqPropModel(nn.Module, BaseEnergyModel):
    """
    Branch #6 at word-chunk granularity (100% ZERO BACKPROPAGATION — 0 loss.backward()!):
    Tests whether removing the sentence-pooling bottleneck rescues backprop-free EqProp/CHL,
    OR whether 0-backprop shallow LSR-DenseAM still fails even when every word is its own node!
    """

    name = "Chunk_B6_ZeroBP_EqProp"

    def __init__(self, d_in: int = 192, k_concepts: int = 256, m_proto: int = 256, seed: int = 2026):
        super().__init__()
        from .wave1_models import FixedByteNGramProjector

        self.d_in = d_in
        self.K = k_concepts
        self.M = m_proto
        self.gamma_lsr = 0.35
        self.lam_lsr = 0.20
        self.beta_nudge = 0.50
        self.proj = FixedByteNGramProjector(d_out=d_in, seed=seed)

        g = torch.Generator().manual_seed(seed)
        self.register_buffer("W_ctx", torch.randn(self.K, 2 * d_in, generator=g) * (0.4 / math.sqrt(2 * d_in)))
        self.register_buffer("W_tgt", torch.randn(self.K, d_in, generator=g) * (0.4 / math.sqrt(d_in)))
        J = torch.randn(self.K, self.K, generator=g) * (0.2 / math.sqrt(self.K))
        J = 0.5 * (J + J.T)
        J.fill_diagonal_(0.0)
        self.register_buffer("J", J)
        self.register_buffer("xi", F.normalize(torch.randn(self.M, self.K, generator=g), dim=-1) * 1.2)

    def count_params(self) -> int:
        return int(self.W_ctx.numel() + self.W_tgt.numel() + self.J.numel() + self.xi.numel())

    @staticmethod
    @torch.no_grad()
    def _dir_ctx(x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, M, D = x.shape
        xm = x * valid_mask.unsqueeze(-1).float()
        w_l = torch.tensor([0.75 ** k for k in range(8, 0, -1)], device=x.device).view(1, 1, 8)
        w_r = torch.tensor([0.75 ** k for k in range(1, 9)], device=x.device).view(1, 1, 8)
        xt = xm.transpose(1, 2)
        xl = F.conv1d(F.pad(xt, (8, 0))[:, :, :-1], w_l.expand(D, 1, 8), groups=D).transpose(1, 2)
        xr = F.conv1d(F.pad(xt, (0, 8))[:, :, 1:], w_r.expand(D, 1, 8), groups=D).transpose(1, 2)
        return torch.cat([F.normalize(xl, dim=-1, eps=1e-6), F.normalize(xr, dim=-1, eps=1e-6)], dim=-1)

    @torch.no_grad()
    def _e_and_g(self, u: torch.Tensor, h_ext: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        Ju = u @ self.J
        e_q = 0.5 * (u * u).sum(dim=-1) - 0.5 * (u * Ju).sum(dim=-1) - (u * h_ext).sum(dim=-1)
        g_q = u - Ju - h_ext
        d2 = ((u * u).sum(dim=-1, keepdim=True) + (self.xi * self.xi).sum(dim=-1).unsqueeze(0) - 2.0 * (u @ self.xi.T)).clamp(min=0.0)
        act = F.relu(1.0 - 0.5 * self.gamma_lsr * d2)
        den = act.sum(dim=-1, keepdim=True) + 1e-2
        e_lsr = -(1.0 / self.gamma_lsr) * torch.log(den.squeeze(-1))
        mp = (act > 0.0).float() / den
        g_lsr = mp.sum(dim=-1, keepdim=True) * u - (mp @ self.xi)
        return e_q + self.lam_lsr * e_lsr, g_q + self.lam_lsr * g_lsr

    @torch.no_grad()
    def relax(self, h_ext: torch.Tensor, n_steps: int = 8, u_init: torch.Tensor | None = None):
        u = torch.zeros_like(h_ext) if u_init is None else u_init.clone()
        e_c, g_c = self._e_and_g(u, h_ext)
        for _ in range(n_steps):
            un = (u - 0.25 * g_c).clamp(-5.0, 5.0)
            en, gn = self._e_and_g(un, h_ext)
            acc = (en <= e_c + 1e-5).unsqueeze(-1)
            u = torch.where(acc, un, u)
            e_c = torch.where(acc.squeeze(-1), en, e_c)
            g_c = torch.where(acc, gn, g_c)
        return u, e_c

    @torch.no_grad()
    def local_step(self, toks: torch.Tensor, valid_mask: torch.Tensor, lr: float = 0.05) -> dict[str, float]:
        x = self.proj(toks)
        ctx = self._dir_ctx(x, valid_mask)
        B, M, D = x.shape
        idx_v = valid_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        if idx_v.numel() > 256:
            perm = torch.randperm(idx_v.numel(), device=toks.device)[:256]
            idx_v = idx_v[perm]
        ctx_f = ctx.reshape(-1, 2 * D)[idx_v]
        xp = x.reshape(-1, D)[idx_v]
        xn = xp[torch.roll(torch.arange(xp.size(0), device=toks.device), shifts=1)]

        h_c = ctx_f @ self.W_ctx.T
        u0, _ = self.relax(h_c, n_steps=8)
        up, ep = self.relax(h_c + self.beta_nudge * (xp @ self.W_tgt.T), n_steps=8, u_init=u0)
        un, en = self.relax(h_c + self.beta_nudge * (xn @ self.W_tgt.T), n_steps=8, u_init=u0)

        inv_n = 1.0 / float(max(1, xp.size(0)))
        dJ = 0.5 * ((up.T @ up) - 0.5 * (u0.T @ u0) - 0.5 * (un.T @ un)) * inv_n
        dJ = 0.5 * (dJ + dJ.T)
        dJ.fill_diagonal_(0.0)
        self.J.mul_(0.999).add_(dJ, alpha=lr * 0.4)
        self.J.mul_(torch.clamp(0.55 / self.J.norm(dim=-1, keepdim=True).clamp(min=1e-6), max=1.0))
        self.J.copy_(0.5 * (self.J + self.J.T))
        self.J.fill_diagonal_(0.0)

        self.W_ctx.mul_(0.999).add_(((up - 0.5 * u0 - 0.5 * un).T @ ctx_f) * inv_n, alpha=lr)
        self.W_tgt.mul_(0.999).add_(((up.T @ xp) - (un.T @ xn)) * (inv_n / self.beta_nudge), alpha=lr)
        self.W_ctx.div_(self.W_ctx.norm(dim=-1, keepdim=True).clamp(min=1.5) / 1.5)
        self.W_tgt.div_(self.W_tgt.norm(dim=-1, keepdim=True).clamp(min=1.5) / 1.5)
        return {"e_pos": float(ep.mean().item()), "gap": float((en.mean() - ep.mean()).item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        dev = self.W_ctx.device
        toks, sids, mask = encode_passages_chunks(passages, dev)
        x = self.proj(toks)
        ctx = self._dir_ctx(x, mask)
        B, M, D = x.shape
        h_c = ctx.reshape(-1, 2 * D) @ self.W_ctx.T
        h_t = self.beta_nudge * (x.reshape(-1, D) @ self.W_tgt.T)
        u0, ec = self.relax(h_c, n_steps=8)
        _, e_ct = self.relax(h_c + h_t, n_steps=8, u_init=u0)
        _, et = self.relax(h_t, n_steps=8)
        e_int = (e_ct - ec - et).reshape(B, M)
        return aggregate_chunk_to_span_energies(e_int, sids, passages)


# =============================================================================
# 5. Targeted Hybrid Combinations (Testing "Могут сработать в другой комбинации")
# =============================================================================


class SpanContextualPooler(nn.Module):
    """
    Pools chunk-level contextualized features [xf, c_loo] into per-span vectors using
    learned saliency-attention + max pooling (preserves negation, entities, and numbers
    that raw mean-pooling washed out!).
    """

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.sal = nn.Linear(d_in, 1)
        self.proj = nn.Linear(2 * d_in, d_out)
        self.norm = RMSNorm(d_out)

    def forward(self, h: torch.Tensor, sids: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, M, D = h.shape
        S_max = max(1, int(sids.max().item()) + 1)
        scores = self.sal(h).squeeze(-1).float()  # (B, M)
        hf = h.float()
        out = torch.zeros((B, S_max, self.proj.out_features), device=h.device, dtype=torch.float32)
        s_val = torch.zeros((B, S_max), device=h.device, dtype=torch.bool)
        for s in range(S_max):
            ms = (sids == s) & valid_mask
            has = ms.any(dim=1)
            s_val[:, s] = has
            if not has.any():
                continue
            w = torch.softmax(scores.masked_fill(~ms, -1e4), dim=1) * ms.float()
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
            attn_p = (hf * w.unsqueeze(-1)).sum(dim=1)
            max_p = hf.masked_fill(~ms.unsqueeze(-1), -1e4).max(dim=1).values
            max_p = torch.where(has.unsqueeze(-1), max_p, torch.zeros_like(max_p))
            out[:, s] = self.norm(self.proj(torch.cat([attn_p, max_p], dim=-1).to(h.dtype))).float() * has.unsqueeze(-1).float()
        return out, s_val


class ComboAOPFMPFUnificationModel(nn.Module, BaseEnergyModel):
    """
    Combo A: B4 OPF Orthogonal Fact Subspace + B2 Chunk MPF Factor Energy +
    B8 Contextualized Span Type-Unification with Calibrated Paid-Axiom Engram (`ax_r > 0`).
    Pure structural energy at eval (0 byte decoder at eval!).
    """

    name = "ComboA_ChunkOPF_MPF_Unif"

    def __init__(self, d_model: int = 160, d_fact: int = 112, d_style: int = 48, pair_win: int = 6):
        super().__init__()
        self.d_model = d_model
        self.d_fact = d_fact
        self.d_style = d_style
        self.pair_win = pair_win
        self.score_mode = "joint"  # "joint" | "mpf_only" | "unif_only"

        self.enc = ChunkByteEncoder(d_model=d_model)
        Q, _ = torch.linalg.qr(torch.randn(d_model, d_model))
        self.P_orth = nn.Parameter(Q)
        self.fact_up = nn.Linear(d_fact, d_model, bias=False)

        self.bos_f = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_b = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=320) for _ in range(3)])
        self.bwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=320) for _ in range(3)])
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)
        self.dec = ChunkByteReconHead(d_cond=d_model, d_dec=96)

        # Chunk MPF factor energy
        self.unary_mlp = nn.Sequential(nn.Linear(4 * d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1))
        self.pair_u = nn.Linear(d_fact, 48, bias=False)
        self.pair_v = nn.Linear(d_fact, 48, bias=False)
        self.rel_w = nn.Parameter(torch.randn(pair_win, 48) * 0.25)

        # Contextualized Span Pooler -> B8 (pre, post, anti) Unification + Calibrated Engram
        self.span_pool = SpanContextualPooler(2 * d_model, d_model)
        self.pre_h = nn.Linear(d_model, 96)
        self.post_h = nn.Linear(d_model, 96)
        self.anti_h = nn.Linear(d_model, 96)
        self.ax_table = nn.Parameter(torch.randn(1024, 96) * 0.15)
        self.raw_c_ax = nn.Parameter(torch.tensor(-0.6))

    def count_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("dec."))

    def forward_energies(self, toks: torch.Tensor, sids: torch.Tensor, valid_mask: torch.Tensor):
        B, M, _ = toks.shape
        x = self.enc(toks)
        proj = torch.matmul(x.float(), self.P_orth.float())
        z_fact = proj[..., : self.d_fact]
        z_style = proj[..., self.d_fact :]
        gram = self.P_orth.float().T @ self.P_orth.float()
        l_orth = (gram - torch.eye(self.d_model, device=toks.device)).pow(2).sum() / float(self.d_model)

        xf = self.fact_up(z_fact.to(x.dtype))
        c_loo = run_packed_loo_puredp(xf, valid_mask, self.bos_f, self.eos_b, self.fwd, self.bwd, self.fuse, self.norm_f)

        e_u = self.unary_mlp(torch.cat([xf, c_loo, xf * c_loo, (xf - c_loo).abs()], dim=-1)).squeeze(-1).float()
        pu = F.normalize(self.pair_u(z_fact), dim=-1, eps=1e-6)
        pv = F.normalize(self.pair_v(z_fact), dim=-1, eps=1e-6)
        e_p = torch.zeros((B, M), device=toks.device, dtype=torch.float32)
        for d in range(1, min(self.pair_win, M - 1) + 1):
            mv = (valid_mask[:, :-d] & valid_mask[:, d:]).float()
            dot = -torch.einsum("bmd,d,bmd->bm", pu[:, :-d], self.rel_w[d - 1].float(), pv[:, d:]) * mv
            e_p[:, :-d] = e_p[:, :-d] + 0.5 * dot
            e_p[:, d:] = e_p[:, d:] + 0.5 * dot
        per_chunk = e_u + e_p / float(self.pair_win)

        # Contextualized span vectors (preserves word order + negation!)
        span_vecs, span_val = self.span_pool(torch.cat([xf, c_loo], dim=-1), sids, valid_mask)
        S_max = span_vecs.size(1)

        # Byte-hashed Engram axiom bank pooled per span
        bkt = (toks[:, :, 1] * 131 + toks[:, :, 2] * 137 + toks[:, :, 3] * 149).remainder(1024)
        c_ax_emb = F.embedding(bkt, self.ax_table).float()
        span_ax = torch.zeros((B, S_max, 96), device=toks.device, dtype=torch.float32)
        for s in range(S_max):
            ms = (sids == s) & valid_mask
            cnt = ms.float().sum(dim=-1, keepdim=True)
            span_ax[:, s] = F.normalize((c_ax_emb * ms.unsqueeze(-1).float()).sum(dim=1) / cnt.clamp(min=1.0), dim=-1, eps=1e-6)

        pre = F.normalize(self.pre_h(span_vecs.to(x.dtype)).float(), dim=-1, eps=1e-6)
        post = F.normalize(self.post_h(span_vecs.to(x.dtype)).float(), dim=-1, eps=1e-6)
        anti = F.normalize(self.anti_h(span_vecs.to(x.dtype)).float(), dim=-1, eps=1e-6)

        cost_m = 1.0 - torch.einsum("bid,bjd->bij", post, pre)
        idx = torch.arange(S_max, device=toks.device)
        past = (idx.unsqueeze(1) < idx.unsqueeze(0)).unsqueeze(0) & span_val.unsqueeze(2) & span_val.unsqueeze(1)
        has_p = past.any(dim=1)
        d_ctx = -0.15 * torch.logsumexp(-cost_m.masked_fill(~past, 1e4) / 0.15, dim=1)
        d_ctx = torch.where(has_p, d_ctx, torch.full_like(d_ctx, 1.5))

        c_ax = 0.08 + 0.37 * torch.sigmoid(self.raw_c_ax.float())
        d_ax = c_ax + (1.0 - (pre * span_ax).sum(dim=-1))
        e_pre = -0.15 * torch.logsumexp(-torch.stack([d_ctx, d_ax], dim=-1) / 0.15, dim=-1)
        e_contra = (F.relu(torch.einsum("bid,bjd->bij", post, anti)) * past.float()).max(dim=1).values
        span_unif = (e_pre + 0.8 * e_contra) * span_val.float()
        ax_rate = ((d_ax < d_ctx).float() * has_p.float()).sum() / has_p.float().sum().clamp(min=1.0)
        return per_chunk, span_unif, c_loo, l_orth, z_fact, z_style, ax_rate

    def training_loss(self, toks: torch.Tensor, sids: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, M, L = toks.shape
        per_pos, u_pos, c_loo, l_orth, zf, zs, ax_r = self.forward_energies(toks, sids, valid_mask)
        neg_toks, neg_sids, fmask = make_generic_chunk_neighbors(toks, sids, valid_mask)
        per_neg, u_neg, _, _, _, _, _ = self.forward_energies(neg_toks, neg_sids, valid_mask)

        vf = valid_mask.float()
        e_pos = 0.5 * ((per_pos * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)) + 0.5 * torch.logsumexp(per_pos.masked_fill(~valid_mask, -1e4), dim=-1) + 0.4 * u_pos.mean(dim=-1)
        e_neg = 0.5 * ((per_neg * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)) + 0.5 * torch.logsumexp(per_neg.masked_fill(~valid_mask, -1e4), dim=-1) + 0.4 * u_neg.mean(dim=-1)
        l_mpf = torch.exp(((e_pos - e_neg) * 0.5).clamp(-6.0, 6.0)).mean()

        has_f = fmask.sum(dim=-1) > 0.5
        if has_f.any():
            fm = fmask[has_f]
            um = (vf[has_f] - fm).clamp(min=0.0)
            ef = (per_neg[has_f] * fm).sum(dim=-1) / fm.sum(dim=-1).clamp(min=1.0)
            ec = (per_neg[has_f] * um).sum(dim=-1) / um.sum(dim=-1).clamp(min=1.0)
            l_loc = torch.exp(((ec - ef) * 0.5).clamp(-6.0, 6.0)).mean()
        else:
            l_loc = torch.zeros((), device=toks.device)

        vm = valid_mask.reshape(-1)
        l_var = F.relu(0.4 - torch.sqrt(zf.reshape(-1, self.d_fact)[vm].var(dim=0) + 1e-4)).mean() + F.relu(0.4 - torch.sqrt(zs.reshape(-1, self.d_style)[vm].var(dim=0) + 1e-4)).mean()
        l_pll = (self.dec.nll(c_loo.reshape(B * M, self.d_model), toks.reshape(B * M, L)).view(B, M) * vf).sum() / vf.sum().clamp(min=1.0)
        l_reg = 0.005 * (per_pos.pow(2).mean() + per_neg.pow(2).mean())

        loss = l_mpf + 0.7 * l_loc + 0.35 * l_pll + 0.4 * l_orth + 0.2 * l_var + l_reg
        return loss, {"mpf": float(l_mpf.item()), "loc": float(l_loc.item()), "ax_r": float(ax_r.item()), "pll": float(l_pll.item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, sids, mask = encode_passages_chunks(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            per_c, span_unif, _, _, _, _, _ = self.forward_energies(toks, sids, mask)
        tots, pers = aggregate_chunk_to_span_energies(per_c, sids, passages)
        su = span_unif.float().cpu().numpy()
        if self.score_mode == "mpf_only":
            return tots, pers
        out_t, out_p = [], []
        for b in range(len(passages)):
            S = len(passages[b])
            if self.score_mode == "unif_only":
                se = [float(su[b, s]) for s in range(S)]
                out_p.append(se)
                out_t.append(float(su[b, :S].mean()))
            else:
                se = [pers[b][s] + 0.35 * float(su[b, s]) for s in range(S)]
                out_p.append(se)
                out_t.append(tots[b] + 0.35 * float(su[b, :S].mean()))
        return out_t, out_p


class ComboBChunkBiLMPlusMPFModel(nn.Module, BaseEnergyModel):
    """
    Combo B: Generative Bidirectional Chunk-PLL (exact byte-level world-state precision!)
    + B4 OPF orthogonal fact subspace + B2 Explicit Local Factor-Graph MPF Energy!
    """

    name = "ComboB_ChunkBiLM_OPF_MPF"

    def __init__(self, d_model: int = 160, d_fact: int = 112, d_style: int = 48, pair_win: int = 6):
        super().__init__()
        self.d_model = d_model
        self.d_fact = d_fact
        self.d_style = d_style
        self.pair_win = pair_win
        self.score_mode = "joint"  # "joint" | "pll_only" | "mpf_only" | "cos_mpf"

        self.enc = ChunkByteEncoder(d_model=d_model)
        Q, _ = torch.linalg.qr(torch.randn(d_model, d_model))
        self.P_orth = nn.Parameter(Q)
        self.fact_up = nn.Linear(d_fact, d_model, bias=False)

        self.bos_f = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_b = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=320) for _ in range(3)])
        self.bwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=320) for _ in range(3)])
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)
        self.dec = ChunkByteReconHead(d_cond=d_model, d_dec=96)
        self.pred_v = nn.Linear(d_model, d_fact)

        self.unary_mlp = nn.Sequential(nn.Linear(4 * d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1))
        self.pair_u = nn.Linear(d_fact, 48, bias=False)
        self.pair_v = nn.Linear(d_fact, 48, bias=False)
        self.rel_w = nn.Parameter(torch.randn(pair_win, 48) * 0.25)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_all(self, toks: torch.Tensor, valid_mask: torch.Tensor):
        B, M, L = toks.shape
        x = self.enc(toks)
        proj = torch.matmul(x.float(), self.P_orth.float())
        z_fact = proj[..., : self.d_fact]
        z_style = proj[..., self.d_fact :]
        gram = self.P_orth.float().T @ self.P_orth.float()
        l_orth = (gram - torch.eye(self.d_model, device=toks.device)).pow(2).sum() / float(self.d_model)

        xf = self.fact_up(z_fact.to(x.dtype))
        c_loo = run_packed_loo_puredp(xf, valid_mask, self.bos_f, self.eos_b, self.fwd, self.bwd, self.fuse, self.norm_f)

        nll = self.dec.nll(c_loo.reshape(B * M, self.d_model), toks.reshape(B * M, L)).view(B, M)
        pv = F.normalize(self.pred_v(c_loo).float(), dim=-1, eps=1e-6)
        tv = F.normalize(z_fact, dim=-1, eps=1e-6)
        cos_e = 1.0 - (pv * tv).sum(dim=-1)

        e_u = self.unary_mlp(torch.cat([xf, c_loo, xf * c_loo, (xf - c_loo).abs()], dim=-1)).squeeze(-1).float()
        pu = F.normalize(self.pair_u(z_fact), dim=-1, eps=1e-6)
        pv_p = F.normalize(self.pair_v(z_fact), dim=-1, eps=1e-6)
        e_p = torch.zeros((B, M), device=toks.device, dtype=torch.float32)
        for d in range(1, min(self.pair_win, M - 1) + 1):
            mv = (valid_mask[:, :-d] & valid_mask[:, d:]).float()
            dot = -torch.einsum("bmd,d,bmd->bm", pu[:, :-d], self.rel_w[d - 1].float(), pv_p[:, d:]) * mv
            e_p[:, :-d] = e_p[:, :-d] + 0.5 * dot
            e_p[:, d:] = e_p[:, d:] + 0.5 * dot
        e_mpf = e_u + e_p / float(self.pair_win)
        return nll, cos_e, e_mpf, l_orth, (pv, tv, z_fact, z_style)

    def training_loss(self, toks: torch.Tensor, sids: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, M, _ = toks.shape
        nll, _, e_pos_c, l_orth, (pv, tv, zf, zs) = self.forward_all(toks, valid_mask)
        neg_toks, _, fmask = make_generic_chunk_neighbors(toks, sids, valid_mask)
        _, _, e_neg_c, _, _ = self.forward_all(neg_toks, valid_mask)

        vf = valid_mask.float()
        l_pll = ((nll * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)).mean()
        sim = torch.einsum("bid,bjd->bij", pv, tv) / 0.10
        sim = sim.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        lab = torch.arange(M, device=toks.device).unsqueeze(0).expand(B, M)
        l_nce = (F.cross_entropy(sim.reshape(-1, M), lab.reshape(-1), reduction="none").view(B, M) * vf).sum() / vf.sum().clamp(min=1.0)

        ep = 0.5 * ((e_pos_c * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)) + 0.5 * torch.logsumexp(e_pos_c.masked_fill(~valid_mask, -1e4), dim=-1)
        en = 0.5 * ((e_neg_c * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)) + 0.5 * torch.logsumexp(e_neg_c.masked_fill(~valid_mask, -1e4), dim=-1)
        l_mpf = torch.exp(((ep - en) * 0.5).clamp(-6.0, 6.0)).mean()

        has_f = fmask.sum(dim=-1) > 0.5
        if has_f.any():
            fm = fmask[has_f]
            um = (vf[has_f] - fm).clamp(min=0.0)
            ef = (e_neg_c[has_f] * fm).sum(dim=-1) / fm.sum(dim=-1).clamp(min=1.0)
            ec = (e_neg_c[has_f] * um).sum(dim=-1) / um.sum(dim=-1).clamp(min=1.0)
            l_loc = torch.exp(((ec - ef) * 0.5).clamp(-6.0, 6.0)).mean()
        else:
            l_loc = torch.zeros((), device=toks.device)

        vm = valid_mask.reshape(-1)
        l_var = F.relu(0.4 - torch.sqrt(zf.reshape(-1, self.d_fact)[vm].var(dim=0) + 1e-4)).mean()
        l_reg = 0.005 * (e_pos_c.pow(2).mean() + e_neg_c.pow(2).mean())

        loss = l_pll + 0.3 * l_nce + 0.6 * l_mpf + 0.4 * l_loc + 0.4 * l_orth + 0.15 * l_var + l_reg
        return loss, {"pll": float(l_pll.item()), "mpf": float(l_mpf.item()), "loc": float(l_loc.item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, sids, mask = encode_passages_chunks(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            nll, cos_e, e_mpf, _, _ = self.forward_all(toks, mask)
        if self.score_mode == "pll_only":
            ce = nll + 0.5 * cos_e
        elif self.score_mode == "mpf_only":
            ce = e_mpf
        elif self.score_mode == "cos_mpf":
            ce = cos_e + 0.45 * e_mpf
        else:
            ce = nll + 0.5 * cos_e + 0.45 * e_mpf
        return aggregate_chunk_to_span_energies(ce, sids, passages)


class ComboCChunkOPFFoldingCRAMModel(nn.Module, BaseEnergyModel):
    """
    Combo C: Tests whether giving Branch #7 (`Meaning Folding + Classical CRAM`)
    word-chunk contextualized span vectors (via B4 OPF + packed chunk PureDP + saliency/max
    pool, breaking Regime 1's cos=0.971 sentence contraction!) rescues its 4 invariants
    (P_ent, exact antisymmetric O_dir, symmetric C_pol, Q_cons) and Classical CRAM folder!
    Pure Classical CRAM global folding energy at eval (0 BPTT through folding, 0 byte decoder!).
    """

    name = "ComboC_ChunkOPF_Folding_CRAM"

    def __init__(self, d_model: int = 160, d_fact: int = 112, d_style: int = 48):
        super().__init__()
        self.d_model = d_model
        self.d_fact = d_fact
        self.d_style = d_style
        self.enc = ChunkByteEncoder(d_model=d_model)
        Q, _ = torch.linalg.qr(torch.randn(d_model, d_model))
        self.P_orth = nn.Parameter(Q)
        self.fact_up = nn.Linear(d_fact, d_model, bias=False)

        self.bos_f = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_b = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=288) for _ in range(2)])
        self.bwd = nn.ModuleList([PureDPChunkBlock(d_model=d_model, d_ff=288) for _ in range(2)])
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)
        self.dec = ChunkByteReconHead(d_cond=d_model, d_dec=96)
        self.span_pool = SpanContextualPooler(2 * d_model, d_model)

        # B7 4 position-free pairwise invariants (exact antisymmetry on O_dir, symmetry on P_ent/C_pol/Q_cons)
        d_inv = 64
        self.ent_u = nn.Linear(d_model, d_inv, bias=False)
        self.ord_a = nn.Linear(d_model, d_inv, bias=False)
        self.ord_b = nn.Linear(d_model, d_inv, bias=False)
        self.pol_u = nn.Linear(d_model, d_inv, bias=False)
        self.pol_w = nn.Parameter(torch.randn(d_inv) * 0.3)
        self.cons_mlp = nn.Sequential(nn.Linear(2 * d_model, 96), nn.SiLU(), nn.Linear(96, 1))

    def count_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("dec."))

    def extract_invariants(self, span_vecs: torch.Tensor, span_val: torch.Tensor):
        B, S, D = span_vecs.shape
        x = span_vecs.float()
        eu = F.normalize(self.ent_u(span_vecs).float(), dim=-1, eps=1e-6)
        P_ent = torch.sigmoid(4.0 * (torch.einsum("bid,bjd->bij", eu, eu) - 0.35))

        oa = F.normalize(self.ord_a(span_vecs).float(), dim=-1, eps=1e-6)
        ob = F.normalize(self.ord_b(span_vecs).float(), dim=-1, eps=1e-6)
        ab = torch.einsum("bid,bjd->bij", oa, ob)
        O_dir = ab - ab.transpose(1, 2)

        pu = F.normalize(self.pol_u(span_vecs).float(), dim=-1, eps=1e-6)
        cp_raw = torch.einsum("bid,d,bjd->bij", pu, self.pol_w.float(), pu)
        C_pol = torch.tanh(1.5 * (cp_raw + cp_raw.transpose(1, 2)))

        xi = x.unsqueeze(2).expand(B, S, S, D)
        xj = x.unsqueeze(1).expand(B, S, S, D)
        sym_in = torch.cat([0.5 * (xi + xj), (xi - xj).abs()], dim=-1)
        Q_cons = torch.sigmoid(self.cons_mlp(sym_in.to(span_vecs.dtype)).squeeze(-1).float())

        eye = torch.eye(S, device=span_vecs.device, dtype=torch.bool).unsqueeze(0)
        pv = span_val.unsqueeze(2) & span_val.unsqueeze(1) & (~eye)
        pvf = pv.float()
        return P_ent * pvf, O_dir * pvf, C_pol * pvf, Q_cons * pvf, pv

    @staticmethod
    def classical_cram_fold(P_ent: torch.Tensor, O_dir: torch.Tensor, C_pol: torch.Tensor, Q_cons: torch.Tensor, span_val: torch.Tensor):
        """Parameter-free Classical CRAM global solver (timeline + Ising frustration + triangle)."""
        B, S, _ = P_ent.shape
        dev = P_ent.device
        idx = torch.arange(S, device=dev)
        lt = (idx.unsqueeze(1) < idx.unsqueeze(0)).unsqueeze(0) & span_val.unsqueeze(2) & span_val.unsqueeze(1)
        ltf = lt.float()
        # 1. Timeline order consistency
        e_ord_ij = F.relu(-O_dir) * P_ent * ltf
        # 2. Ising spin frustration (4-step damped relaxation, 0 learnable params!)
        J = P_ent * C_pol
        s = torch.ones((B, S), device=dev, dtype=torch.float32) * span_val.float()
        for _ in range(4):
            h = torch.einsum("bij,bj->bi", J, s)
            s = torch.tanh(1.5 * h + 0.25 * s) * span_val.float()
        frust_ij = F.relu(P_ent * (-C_pol) * (s.unsqueeze(2) * s.unsqueeze(1)).clamp(min=0.0))
        # 3. Incompatibility & coherence deficit
        inc_ij = P_ent * (1.0 - Q_cons)
        # Per-span energy
        deg = span_val.float().sum(dim=-1, keepdim=True).clamp(min=2.0) - 1.0
        per_s = (e_ord_ij.sum(dim=2) + e_ord_ij.sum(dim=1) + frust_ij.sum(dim=2) + inc_ij.sum(dim=2)) / deg
        # Triangle transitivity violation (i < j < k)
        if S >= 3:
            tri = torch.einsum("bij,bjk,bik->bi", F.relu(O_dir) * ltf, F.relu(O_dir) * ltf, F.relu(-O_dir) * ltf) / (deg * deg)
            per_s = per_s + 0.5 * tri
        return per_s * span_val.float()

    def forward_all(self, toks: torch.Tensor, sids: torch.Tensor, valid_mask: torch.Tensor):
        B, M, _ = toks.shape
        x = self.enc(toks)
        proj = torch.matmul(x.float(), self.P_orth.float())
        z_fact = proj[..., : self.d_fact]
        z_style = proj[..., self.d_fact :]
        gram = self.P_orth.float().T @ self.P_orth.float()
        l_orth = (gram - torch.eye(self.d_model, device=toks.device)).pow(2).sum() / float(self.d_model)

        xf = self.fact_up(z_fact.to(x.dtype))
        c_loo = run_packed_loo_puredp(xf, valid_mask, self.bos_f, self.eos_b, self.fwd, self.bwd, self.fuse, self.norm_f)
        span_vecs, span_val = self.span_pool(torch.cat([xf, c_loo], dim=-1), sids, valid_mask)
        P_ent, O_dir, C_pol, Q_cons, pv = self.extract_invariants(span_vecs.to(x.dtype), span_val)
        per_s = self.classical_cram_fold(P_ent, O_dir, C_pol, Q_cons, span_val)
        return per_s, (P_ent, O_dir, C_pol, Q_cons, pv, span_val), c_loo, l_orth, z_fact

    def training_loss(self, toks: torch.Tensor, sids: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, M, L = toks.shape
        per_pos, (Pp, Op, Cp, Qp, pvp, svp), c_loo, l_orth, zf = self.forward_all(toks, sids, valid_mask)
        neg_toks, neg_sids, fmask = make_generic_chunk_neighbors(toks, sids, valid_mask)
        per_neg, (Pn, On, Cn, Qn, pvn, svn), _, _, _ = self.forward_all(neg_toks, neg_sids, valid_mask)

        vf = valid_mask.float()
        # Local pairwise invariant supervision on clean text (order i<j -> O_dir > 0, clean pair -> C_pol > 0, Q_cons -> 1)
        S = Pp.size(1)
        idx = torch.arange(S, device=toks.device)
        lt = (idx.unsqueeze(1) < idx.unsqueeze(0)).unsqueeze(0) & svp.unsqueeze(2) & svp.unsqueeze(1)
        l_ord = (F.softplus(-2.5 * Op) * lt.float()).sum() / lt.float().sum().clamp(min=1.0)
        l_pol_pos = (F.relu(0.4 - Cp) * pvp.float()).sum() / pvp.float().sum().clamp(min=1.0)
        l_q_pos = (F.relu(0.75 - Qp) * pvp.float()).sum() / pvp.float().sum().clamp(min=1.0)

        # MPF separation on Classical CRAM folded global energy!
        ep = 0.5 * (per_pos.sum(dim=-1) / svp.float().sum(dim=-1).clamp(min=1.0)) + 0.5 * per_pos.masked_fill(~svp, -1e4).max(dim=-1).values
        en = 0.5 * (per_neg.sum(dim=-1) / svn.float().sum(dim=-1).clamp(min=1.0)) + 0.5 * per_neg.masked_fill(~svn, -1e4).max(dim=-1).values
        l_mpf = torch.exp(((ep - en) * 1.2).clamp(-6.0, 6.0)).mean()

        l_pll = (self.dec.nll(c_loo.reshape(B * M, self.d_model), toks.reshape(B * M, L)).view(B, M) * vf).sum() / vf.sum().clamp(min=1.0)
        vm = valid_mask.reshape(-1)
        l_var = F.relu(0.4 - torch.sqrt(zf.reshape(-1, self.d_fact)[vm].var(dim=0) + 1e-4)).mean()
        loss = l_mpf + 0.5 * l_ord + 0.35 * (l_pol_pos + l_q_pos) + 0.35 * l_pll + 0.3 * l_orth + 0.15 * l_var
        return loss, {"mpf": float(l_mpf.item()), "ord": float(l_ord.item()), "gap": float((en - ep).mean().item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, sids, mask = encode_passages_chunks(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            per_s, _, _, _, _ = self.forward_all(toks, sids, mask)
        ps_cpu = per_s.float().cpu().numpy()
        tots, pers = [], []
        for b, p in enumerate(passages):
            S = len(p)
            se = ps_cpu[b, :S].tolist()
            pers.append(se)
            arr = np.asarray(se, dtype=np.float64)
            tots.append(float(0.65 * arr.mean() + 0.35 * arr.max()))
        return tots, pers


# =============================================================================
# 6. Smoke-Tracer (Verifies ALL Invariants Before Spending GPU Time!)
# =============================================================================


def run_chunk_smoke_tracer(bench: dict[str, Any], dev: torch.device) -> None:
    print("\n=== REGIME 2 CHUNK SMOKE-TRACER (Invariants + Speed + Causality + Padding Invariance) ===", flush=True)
    # 1. Verify Packed Backward LOO exact batch-padding invariance & zero self-leak in FP64!
    torch.manual_seed(0)
    c2 = ChunkC2BiLMModel(d_model=32, n_layers=1, d_ff=64).double().eval()
    t1 = torch.randint(4, 120, (1, 12, CHUNK_BYTES))
    t1[:, :, 0] = BOS_ID
    t1[:, :, -1] = EOS_ID
    m1 = torch.ones((1, 12), dtype=torch.bool)
    x1 = c2.enc(t1)
    y1 = c2.encode_loo(x1, m1)

    # Pad same passage to M=28 inside a batch with a longer second passage!
    t2 = torch.zeros((2, 28, CHUNK_BYTES), dtype=torch.long)
    t2[0, :12] = t1[0]
    t2[1, :28] = torch.randint(4, 120, (28, CHUNK_BYTES))
    m2 = torch.zeros((2, 28), dtype=torch.bool)
    m2[0, :12] = True
    m2[1, :28] = True
    y2 = c2.encode_loo(c2.enc(t2), m2)[0, :12]
    pad_err = (y1[0] - y2).abs().max().item()
    assert pad_err < 1e-11, f"Packed LOO batch-padding invariance violated: {pad_err}"

    # Zero self-leak check at position k=5: mutate token 5, check c_loo[:, 5] unchanged!
    t1_mut = t1.clone()
    t1_mut[0, 5, 1:6] = 99
    y1_mut = c2.encode_loo(c2.enc(t1_mut), m1)
    leak_err = (y1[0, 5] - y1_mut[0, 5]).abs().max().item()
    assert leak_err < 1e-11, f"Chunk C2 LOO self-leak violated: {leak_err}"
    print(f"  [OK] Packed LOO invariance pad_err={pad_err:.2e}, zero_self_leak={leak_err:.2e}", flush=True)

    # 2. Verify Chunk B5 HAMUX analytical gradient vs autograd in FP64!
    b5 = ChunkB5HAMUXCanvasFPFModel(d_model=32, n_heads=2, m_hopfield=16).double().eval()
    u = torch.randn(2, 10, 32, dtype=torch.float64, requires_grad=True)
    xa = torch.randn(2, 10, 32, dtype=torch.float64)
    aw = torch.ones(2, 10, dtype=torch.float64)
    vm = torch.ones(2, 10, dtype=torch.bool)
    vm[1, 7:] = False
    e_val, g_ana = b5.energy_and_grad(u, xa, aw, vm)
    g_auto = torch.autograd.grad(e_val.sum(), u)[0]
    g_err = (g_ana - g_auto).abs().max().item()
    assert g_err < 1e-9, f"Chunk B5 HAMUX analytical grad mismatch: {g_err}"
    print(f"  [OK] Chunk B5 HAMUX analytical grad_err={g_err:.2e}", flush=True)

    # 3. Verify Chunk B6 has 0 trainable autograd params!
    b6 = ChunkB6ZeroBPEqPropModel()
    assert sum(1 for p in b6.parameters() if p.requires_grad) == 0, "Chunk B6 must have 0 autograd params!"
    print(f"  [OK] Chunk B6 Zero-BP autograd_params=0, buffers={b6.count_params():,}", flush=True)

    # 4. Verify ComboC exact antisymmetry on O_dir!
    cc = ComboCChunkOPFFoldingCRAMModel(d_model=64, d_fact=44, d_style=20).double().eval()
    sv = torch.randn(2, 6, 64, dtype=torch.float64)
    svm = torch.ones(2, 6, dtype=torch.bool)
    _, O_d, C_p, _, _ = cc.extract_invariants(sv, svm)
    anti_err = (O_d + O_d.transpose(1, 2)).abs().max().item()
    sym_err = (C_p - C_p.transpose(1, 2)).abs().max().item()
    assert anti_err < 1e-12 and sym_err < 1e-12, f"ComboC symmetry err: {anti_err}, {sym_err}"
    print(f"  [OK] ComboC O_dir antisym={anti_err:.2e}, C_pol sym={sym_err:.2e}", flush=True)

    # 5. Live 2-step GPU forward/backward + timing + VRAM check on all 11 arms!
    stream = CleanChunkTrainingStream(bench, seed=2026)
    toks, sids, mask, _ = stream.sample_batch(0, 16, dev)
    sample_pass = bench["train_prose"][:4]
    reg = get_registry(2026)
    for key, ctor in reg.items():
        m = ctor().to(dev)
        t0 = time.perf_counter()
        if isinstance(m, ChunkB6ZeroBPEqPropModel):
            m.local_step(toks, mask, lr=0.05)
        else:
            opt = make_lab_optimizer(m, base_lr=1e-3, device=str(dev))
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    loss, _ = m.training_loss(toks, sids, mask)
                assert torch.isfinite(loss), f"{key} NaN loss!"
                loss.backward()
                opt.step()
        tots, pers = m.score_passages(sample_pass)
        assert all(math.isfinite(v) for v in tots), f"{key} NaN eval score!"
        dt_ms = (time.perf_counter() - t0) * 1000.0 / 2.0
        vram = (torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if dev.type == "cuda" else 0.0
        print(f"  [OK] {key:7s} ({m.name:28s}) | params={m.count_params():9,d} | ~{dt_ms:5.1f}ms/step | vram={vram:.0f}MB", flush=True)
        del m
        cuda_cleanup()


# =============================================================================
# 7. Training Loop & CLI Runner for Regime 2
# =============================================================================


def get_registry(seed: int) -> dict[str, Any]:
    return {
        "C1": ChunkC1ARModel,
        "C2": ChunkC2BiLMModel,
        "C3": ChunkC3DiscrimModel,
        "B1": ChunkB1AnchoredFSQPottsModel,
        "B2": ChunkB2MPFModel,
        "B3": ChunkB3FreeEnergyFPFModel,
        "B5": ChunkB5HAMUXCanvasFPFModel,
        "B6": lambda: ChunkB6ZeroBPEqPropModel(seed=seed),
        "ComboA": ComboAOPFMPFUnificationModel,
        "ComboB": ComboBChunkBiLMPlusMPFModel,
        "ComboC": ComboCChunkOPFFoldingCRAMModel,
    }


def train_chunk_model(
    model: nn.Module,
    stream: CleanChunkTrainingStream,
    steps: int = 1000,
    batch_size: int = 24,
    dev: torch.device | None = None,
    log_every: int = 250,
) -> dict[str, Any]:
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    t0 = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    if isinstance(model, ChunkB6ZeroBPEqPropModel):
        last_m: dict[str, float] = {}
        for step in range(steps):
            toks, _, mask, _ = stream.sample_batch(step, batch_size, dev)
            lr = 0.06 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps))))
            last_m = model.local_step(toks, mask, lr=lr)
            if (step + 1) % log_every == 0 or step == 0 or step == steps - 1:
                print(f"  [{model.name}] step {step+1:4d}/{steps} | e_pos={last_m['e_pos']:.3f} gap={last_m['gap']:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
        return {"steps": steps, "elapsed_s": round(time.perf_counter() - t0, 2), "zero_backprop": True, "final_metrics": last_m}

    model.train()
    opt = make_lab_optimizer(model, base_lr=1.2e-3, muon_lr_mult=3.5, device=str(dev))
    last_m = {}
    for step in range(steps):
        toks, sids, mask, _ = stream.sample_batch(step, batch_size, dev)
        set_opt_lr_mult(opt, cosine_wsd_lr(step, steps, warmup=min(80, steps // 8)), base_lr=1.2e-3)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            loss, last_m = model.training_loss(toks, sids, mask)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step} in {model.name}: {loss}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % log_every == 0 or step == 0 or step == steps - 1:
            vram = (torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if dev.type == "cuda" else 0.0
            m_str = " ".join(f"{k}={v:.4f}" for k, v in last_m.items())
            print(f"  [{model.name}] step {step+1:4d}/{steps} | {m_str} | {time.perf_counter()-t0:.1f}s | vram={vram:.0f}MB", flush=True)
            if vram > 5500.0:
                raise RuntimeError(f"VRAM cap exceeded: {vram:.1f}MB")

    return {
        "steps": steps,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round((torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if dev.type == "cuda" else 0.0, 1),
        "final_metrics": last_m,
    }


def eval_with_diagnostics(model: nn.Module, bench: dict[str, Any], seed: int, train_meta: dict[str, Any]) -> None:
    from .run_wave import print_row, save_arm_result

    res = evaluate_model_on_bench(model, bench, batch_size=48)
    res["train"] = train_meta
    save_arm_result(res, seed)
    print_row(res)

    # Diagnostic scoring-mode ablations (zero extra training, separates NLL vs cosine vs MPF vs Unif!)
    diag_modes: list[tuple[str, str]] = []
    if isinstance(model, (ChunkC1ARModel, ChunkC2BiLMModel)):
        diag_modes = [("nll_only", f"{model.name}_diag_nll"), ("cos_only", f"{model.name}_diag_cos")]
    elif isinstance(model, ChunkB3FreeEnergyFPFModel):
        diag_modes = [("cos_only", f"{model.name}_diag_cos"), ("fe_only", f"{model.name}_diag_fe")]
    elif isinstance(model, ChunkB5HAMUXCanvasFPFModel):
        diag_modes = [("canvas_only", f"{model.name}_diag_canvas")]
    elif isinstance(model, ComboAOPFMPFUnificationModel):
        diag_modes = [("mpf_only", f"{model.name}_diag_mpf"), ("unif_only", f"{model.name}_diag_unif")]
    elif isinstance(model, ComboBChunkBiLMPlusMPFModel):
        diag_modes = [("pll_only", f"{model.name}_diag_pll"), ("mpf_only", f"{model.name}_diag_mpf"), ("cos_mpf", f"{model.name}_diag_cosmpf")]

    orig_name = model.name
    for mode, dname in diag_modes:
        model.score_mode = mode
        model.name = dname
        dres = evaluate_model_on_bench(model, bench, batch_size=48)
        dres["train"] = train_meta
        save_arm_result(dres, seed)
        print_row(dres)
    model.name = orig_name


def main() -> None:
    from .run_wave import seed_all

    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run invariant + timing smoke-tracer on all 11 arms")
    ap.add_argument("--arms", nargs="+", default=["C1", "C2", "C3", "B1", "B2", "B3", "B5", "B6", "ComboA", "ComboB", "ComboC"])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bench = build_or_load_benchmark(False)
    if args.smoke:
        run_chunk_smoke_tracer(bench, dev)
        return

    stream = CleanChunkTrainingStream(bench, seed=args.seed)
    reg = get_registry(args.seed)

    print(f"\n=== REGIME 2: CrispSpaceByte CHUNK-LEVEL ENERGY LAB (seed={args.seed}, steps={args.steps}, bs={args.batch_size}) ===", flush=True)
    for key in args.arms:
        seed_all(args.seed)
        m = reg[key]()
        tr = train_chunk_model(m, stream, steps=args.steps, batch_size=args.batch_size, dev=dev, log_every=250)
        eval_with_diagnostics(m, bench, args.seed, tr)
        del m
        cuda_cleanup()


if __name__ == "__main__":
    main()
