"""
End-to-end Verification of Balestriero & LeCun's `Good-View JEPA` (`LeJEPA + SIGReg + Trimming`)
as a Semantic Second Key for `Calcite 85M`'s Zero-Backprop Hybrid Cartridge
(`research/jepa_cartridge_lab/run_jepa_lab.py`).

Matched Contenders (trained on IDENTICAL `59,000` real human pairs: NLI + Quora + OPUS-100 EN-RU):
  0. `ChunkJL_Lexical`         : pure-tensor intra-chunk 3/4-gram JL cartridge (lexical canary)
  1. `Frozen_Calcite85M_MeanH` : unmodified frozen Calcite 85M mean-pooled chunk state (0 JEPA train)
  2. `NextToken_8M`            : matched 8M byte-chunk causal LM on identical texts (Proposition 4 control)
  3. `BadView_JEPA_8M`         : matched 8M LeJEPA+SIGReg+Trimming from ONE text per item (Proposition 3 control)
  4. `GoodView_NoTrim_8M`      : matched 8M LeJEPA+SIGReg from PAIRS WITHOUT span trimming (Figure 7 ablation)
  5. `GoodView_JEPA_8M`        : matched 8M LeJEPA+SIGReg+Trimming from PAIRS (exact Balestriero & LeCun recipe)
  6. `Calcite85M_GoodView_Head`: lightweight 1.5M Good-View JEPA head atop FROZEN Calcite 85M chunk states!

Evaluations:
  - Eval 1: `STS-B test` (`1,379` real human pairs, Spearman rho, zero fine-tuning)
  - Eval 2: `OPUS-100 RU -> EN` (`1,000` held-out pairs, 0.00% byte overlap, R@1 / R@5 / MRR)
  - Eval 3: `Low-Overlap NLI test` (`500` held-out pairs, Jaccard < 0.20, R@1 / R@5)
  - Eval 4: Live `Calcite 85M` (`BF16` + `32.17 MiB` `2-bit LUT`) Hybrid Cartridge (`ChunkJL + GoodView JEPA`) on:
      * `Riddle_EN_Zero4gram` (36 test facts, 0 shared words & 0 shared 4-char stems, 4-way chance=25%)
      * `Riddle_RU_CrossLingual` (36 Russian queries -> English Cartridge, 0% byte overlap, 4-way chance=25%)
      * `B4_ZeroCue_4w` (108 entity-bound zero-cue facts from Track B)
      * `ValMD384` Forgetting (`384 x 512`, threshold calibrated strictly on val, 0 peeking!)

Usage:
  python -X utf8 -u -m research.jepa_cartridge_lab.run_jepa_lab --smoke
  python -X utf8 -u -m research.jepa_cartridge_lab.run_jepa_lab --full
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import time
from typing import Any, Callable

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite.eval_utils import cuda_cleanup, is_lut_model, peak_vram_mb, save_json_atomic
from calcite.model import load_checkpoint
from calcite.primitives import EOS_ID, PAD_ID

from research.fast_adapt_lab.cartridge_lab import (
    StoreCartridge,
    build_cartridge_state,
    build_mcqa_pack,
    eval_mcqa_with_cartridge,
)
from research.fast_adapt_lab.cartridge_v2_lab import build_b4_zerocue_items
from research.fast_adapt_lab.chunk_cartridge_test import ChunkLocalJLCartridge
from research.fast_adapt_lab.data_builder import save_or_load_benchmark, text_to_u16_ids
from research.fast_adapt_lab.run_pilot import (
    BF16_CKPT,
    LUT_CKPT,
    eval_bpb_live_model,
    load_valmd384_windows,
    paired_perm_test,
)

from .data_prep import LAB_ROOT, build_or_load_jepa_data
from .models import (
    ByteChunkJEPAEncoder,
    Calcite85MGoodViewHead,
    SIGRegLoss,
    collate_byte_batch,
    compute_effective_rank,
    encode_text_bytes,
    trim_and_mask_view,
)


RESULTS_DIR = LAB_ROOT / "results"


# ---------------------------------------------------------------------------
# Frozen Calcite 85M Chunk Feature Extractor (for Arm 1 & Arm 6)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_calcite_chunk_states(
    model: nn.Module,
    texts: list[str],
    *,
    batch_size: int = 64,
    max_bytes: int = 192,
    max_chunks: int = 44,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs frozen `Calcite 85M` backbone ONCE over short sentences, returning CPU FP16
    `(H_chunk: (N, max_chunks, 768), valid_c: (N, max_chunks) bool)`!
    """
    model.eval()
    use_amp = (model.tok_emb.weight.dtype == torch.bfloat16) and (device == "cuda")
    d_model = int(model.cfg.d_model)
    N = len(texts)
    out_h = torch.zeros((N, max_chunks, d_model), dtype=torch.float16)
    out_v = torch.zeros((N, max_chunks), dtype=torch.bool)

    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        seqs = [[EOS_ID] + encode_text_bytes(t, max_bytes=max_bytes) for t in texts[s:e]]
        x = collate_byte_batch(seqs).to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            e_tok = model.tok_emb(x)
            z_in, h_lex, ctx = model.byte_chunker.encode_to_chunks(e_tok, x)
            h, _, _ = model._forward_p4b_core(z_in, h_lex, x, ctx.gather_pos, ctx.valid_chunk)
        m_use = min(max_chunks, int(h.size(1)))
        out_h[s:e, :m_use] = h[:, :m_use].to(device="cpu", dtype=torch.float16)
        out_v[s:e, :m_use] = ctx.valid_chunk[:, :m_use].cpu()
    return out_h, out_v


# ---------------------------------------------------------------------------
# Training Loops (Matched AdamW + Cosine LR + Gradient Clipping 1.0)
# ---------------------------------------------------------------------------

def train_byte_jepa(
    train_pairs: list[tuple[str, str, str]],
    *,
    view_mode: str,  # "good", "bad", "good_notrim"
    steps: int = 2000,
    batch_size: int = 128,
    lr: float = 4e-4,
    lam_sig: float = 4.0,
    seed: int = 2026,
    device: str = "cuda",
) -> tuple[ByteChunkJEPAEncoder, dict[str, Any]]:
    """
    Trains `ByteChunkJEPAEncoder` with exact Balestriero & LeCun recipe:
      - 2 global views (55-100%) + 4 local views (25-55%), 15% chunk masking
      - LeJEPA invariance MSE to global mean + Epps-Pulley SIGReg
      - AdamW + cosine decay + gradient clipping 1.0 (prevents Table 8 collapses!)
    """
    assert view_mode in ("good", "bad", "good_notrim")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = ByteChunkJEPAEncoder(d_model=384, n_layers=6, n_heads=6, d_ff=1024, d_proj=256, causal=False).to(device)
    sigreg = SIGRegLoss(n_slices=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    warmup = max(20, steps // 12)

    def _lr_mult(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    n_pairs = len(train_pairs)
    use_amp = (device == "cuda") and torch.cuda.is_bf16_supported()

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    g_min, g_max = (1.0, 1.0) if view_mode == "good_notrim" else (0.55, 1.0)
    l_min, l_max = (1.0, 1.0) if view_mode == "good_notrim" else (0.25, 0.55)

    last_inv, last_sig, last_erank = 0.0, 0.0, 0.0
    model.train()
    for step in range(steps):
        idxs = [rng.randrange(n_pairs) for _ in range(batch_size)]
        v_lists: list[list[list[int]]] = [[] for _ in range(6)]
        for idx in idxs:
            ta, tb, _ = train_pairs[idx]
            if view_mode == "bad":
                src = ta if rng.random() < 0.5 else tb
                srcs = [src] * 6
            else:
                # 2 global (ta, tb) + 4 local alternating (ta, tb, ta, tb)
                srcs = [ta, tb, ta, tb, ta, tb]
            v_lists[0].append(trim_and_mask_view(srcs[0], rng, min_frac=g_min, max_frac=g_max, mask_prob=0.15))
            v_lists[1].append(trim_and_mask_view(srcs[1], rng, min_frac=g_min, max_frac=g_max, mask_prob=0.15))
            for lv in range(2, 6):
                v_lists[lv].append(trim_and_mask_view(srcs[lv], rng, min_frac=l_min, max_frac=l_max, mask_prob=0.15))

        # Pack all 6*B views into ONE single GPU forward pass for blazing throughput!
        flat_seqs = [s for vl in v_lists for s in vl]
        xb = collate_byte_batch(flat_seqs, max_len=192).to(device=device, dtype=torch.long)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, z_flat = model.forward_embed(xb, return_proj=True)
        z_views = z_flat.float().view(6, batch_size, -1)
        z_bar = 0.5 * (z_views[0] + z_views[1])
        l_inv = (z_views - z_bar.unsqueeze(0)).pow(2).mean()
        l_sig = sum(sigreg(z_views[v]) for v in range(6)) / 6.0
        loss = l_inv + lam_sig * l_sig

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == steps - 1 or (step + 1) % max(1, steps // 4) == 0:
            last_inv = float(l_inv.item())
            last_sig = float(l_sig.item())
            last_erank = compute_effective_rank(z_views[0])
            print(f"    [{view_mode:11s}] step {step+1:4d}/{steps} | inv={last_inv:.4f} | sig={last_sig:.4f} | erank={last_erank:.1f}/256")

    model.eval()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return model, {
        "train_s": float(elapsed),
        "vram_mb": peak_vram_mb(device),
        "n_params": sum(p.numel() for p in model.parameters()),
        "last_inv": last_inv,
        "last_sig": last_sig,
        "last_erank": last_erank,
    }


def train_byte_next_token(
    train_pairs: list[tuple[str, str, str]],
    *,
    steps: int = 2000,
    batch_size: int = 128,
    lr: float = 5e-4,
    seed: int = 2026,
    device: str = "cuda",
) -> tuple[ByteChunkJEPAEncoder, dict[str, Any]]:
    """Trains matched causal `ByteChunkJEPAEncoder(causal=True)` with next-byte CE on identical texts."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = ByteChunkJEPAEncoder(d_model=384, n_layers=6, n_heads=6, d_ff=1024, d_proj=256, causal=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    warmup = max(20, steps // 12)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: float(st + 1) / float(warmup)
        if st < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * float(st - warmup) / float(max(1, steps - warmup)))),
    )
    all_texts = [t for a, b, _ in train_pairs for t in (a, b)]
    n_txt = len(all_texts)
    use_amp = (device == "cuda") and torch.cuda.is_bf16_supported()

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    last_ce = 0.0
    model.train()
    for step in range(steps):
        # Use 2*batch_size sentences per step to match token exposure against multi-view JEPA!
        seqs = [[EOS_ID] + encode_text_bytes(all_texts[rng.randrange(n_txt)], max_bytes=190) + [EOS_ID] for _ in range(batch_size * 2)]
        xb = collate_byte_batch(seqs, max_len=192).to(device=device, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss = model.forward_next_byte_loss(xb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == steps - 1 or (step + 1) % max(1, steps // 4) == 0:
            last_ce = float(loss.item())
            print(f"    [next_token ] step {step+1:4d}/{steps} | ce={last_ce:.4f} (bpb={last_ce/math.log(2):.3f})")

    model.eval()
    if device == "cuda":
        torch.cuda.synchronize()
    return model, {
        "train_s": float(time.perf_counter() - t0),
        "vram_mb": peak_vram_mb(device),
        "n_params": sum(p.numel() for p in model.parameters()),
        "last_ce": last_ce,
    }


def train_calcite85m_goodview_head(
    calcite_model: nn.Module,
    train_pairs: list[tuple[str, str, str]],
    *,
    n_extract_pairs: int = 24000,
    steps: int = 2000,
    batch_size: int = 128,
    lr: float = 5e-4,
    lam_sig: float = 4.0,
    seed: int = 2026,
    device: str = "cuda",
) -> tuple[Calcite85MGoodViewHead, dict[str, Any]]:
    """
    Extracts frozen `Calcite 85M` chunk hidden states `(N, M, 768)` ONCE for `n_extract_pairs` pairs,
    then trains a lightweight `1.5M` `Calcite85MGoodViewHead` with `LeJEPA + SIGReg + chunk-span trimming`!
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    sub_pairs = train_pairs[:n_extract_pairs]
    t_ex = time.perf_counter()
    texts_a = [a for a, _, _ in sub_pairs]
    texts_b = [b for _, b, _ in sub_pairs]
    ha_cpu, va_cpu = extract_calcite_chunk_states(calcite_model, texts_a, batch_size=96, device=device)
    hb_cpu, vb_cpu = extract_calcite_chunk_states(calcite_model, texts_b, batch_size=96, device=device)
    extract_s = time.perf_counter() - t_ex
    print(f"    [85M_GV_Head] Extracted {n_extract_pairs}x2 frozen Calcite 85M pairs in {extract_s:.1f}s")

    head = Calcite85MGoodViewHead(d_in=int(calcite_model.cfg.d_model), d_out=384, d_proj=256).to(device)
    sigreg = SIGRegLoss(n_slices=256).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05)
    warmup = max(20, steps // 12)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: float(st + 1) / float(warmup)
        if st < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * float(st - warmup) / float(max(1, steps - warmup)))),
    )

    def _trim_chunk_mask(valid_b: torch.Tensor, min_f: float, max_f: float, drop_p: float = 0.15) -> torch.Tensor:
        """Pure-tensor contiguous chunk-span trimming + random chunk dropout on GPU!"""
        B, M = valid_b.shape
        lens = valid_b.long().sum(dim=1)  # (B,)
        out = valid_b.clone()
        ar = torch.arange(M, device=valid_b.device).unsqueeze(0).expand(B, M)
        frac = torch.empty((B,), device=valid_b.device).uniform_(min_f, max_f)
        span = (lens.float() * frac).round().long().clamp(min=1)
        max_st = (lens - span).clamp(min=0)
        st = (torch.rand((B,), device=valid_b.device) * (max_st.float() + 0.999)).long()
        in_span = (ar >= st.unsqueeze(1)) & (ar < (st + span).unsqueeze(1))
        out = out & in_span
        if drop_p > 0.0:
            keep = torch.rand((B, M), device=valid_b.device) >= drop_p
            out_d = out & keep
            # Ensure at least 1 chunk remains valid per item
            empty = out_d.sum(dim=1, keepdim=True) == 0
            out = torch.where(empty, out, out_d)
        return out

    t_tr = time.perf_counter()
    last_inv, last_sig, last_erank = 0.0, 0.0, 0.0
    head.train()
    for step in range(steps):
        idx = torch.randint(0, n_extract_pairs, (batch_size,))
        ha = ha_cpu[idx].to(device=device, dtype=torch.float32)
        va = va_cpu[idx].to(device=device)
        hb = hb_cpu[idx].to(device=device, dtype=torch.float32)
        vb = vb_cpu[idx].to(device=device)

        # 2 global + 4 local trimmed views across (ha, hb)
        h_cat = torch.cat([ha, hb, ha, hb, ha, hb], dim=0)
        v_cat = torch.cat([
            _trim_chunk_mask(va, 0.60, 1.00, 0.15),
            _trim_chunk_mask(vb, 0.60, 1.00, 0.15),
            _trim_chunk_mask(va, 0.30, 0.60, 0.15),
            _trim_chunk_mask(vb, 0.30, 0.60, 0.15),
            _trim_chunk_mask(va, 0.30, 0.60, 0.15),
            _trim_chunk_mask(vb, 0.30, 0.60, 0.15),
        ], dim=0)

        opt.zero_grad(set_to_none=True)
        _, z_flat = head(h_cat, v_cat, return_proj=True)
        z_views = z_flat.float().view(6, batch_size, -1)
        z_bar = 0.5 * (z_views[0] + z_views[1])
        l_inv = (z_views - z_bar.unsqueeze(0)).pow(2).mean()
        l_sig = sum(sigreg(z_views[v]) for v in range(6)) / 6.0
        loss = l_inv + lam_sig * l_sig
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == steps - 1 or (step + 1) % max(1, steps // 4) == 0:
            last_inv = float(l_inv.item())
            last_sig = float(l_sig.item())
            last_erank = compute_effective_rank(z_views[0])
            print(f"    [85M_GV_Head] step {step+1:4d}/{steps} | inv={last_inv:.4f} | sig={last_sig:.4f} | erank={last_erank:.1f}/256")

    head.eval()
    if device == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t_tr
    del ha_cpu, hb_cpu, va_cpu, vb_cpu
    return head, {
        "extract_s": float(extract_s),
        "train_s": float(train_s),
        "total_s": float(extract_s + train_s),
        "vram_mb": peak_vram_mb(device),
        "n_params": sum(p.numel() for p in head.parameters()),
        "last_inv": last_inv,
        "last_sig": last_sig,
        "last_erank": last_erank,
    }


# ---------------------------------------------------------------------------
# Unified Embedding & Evaluation Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed_texts_byte_model(model: ByteChunkJEPAEncoder, texts: list[str], *, batch_size: int = 128, device: str = "cuda") -> torch.Tensor:
    model.eval()
    use_amp = (device == "cuda") and torch.cuda.is_bf16_supported()
    outs = []
    for s in range(0, len(texts), batch_size):
        seqs = [[EOS_ID] + encode_text_bytes(t, max_bytes=192) for t in texts[s : s + batch_size]]
        xb = collate_byte_batch(seqs, max_len=192).to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            emb = model.forward_embed(xb, return_proj=False)
        outs.append(emb.float().cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def embed_texts_calcite_frozen(calcite_model: nn.Module, texts: list[str], *, head: Calcite85MGoodViewHead | None = None, batch_size: int = 64, device: str = "cuda") -> torch.Tensor:
    h_cpu, v_cpu = extract_calcite_chunk_states(calcite_model, texts, batch_size=batch_size, device=device)
    if head is None:
        # Raw frozen Calcite 85M masked mean-pooled chunk embedding
        m_f = v_cpu.float().unsqueeze(-1)
        emb = (h_cpu.float() * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
        return F.normalize(emb, dim=-1)
    head.eval()
    outs = []
    for s in range(0, len(texts), 128):
        hb = h_cpu[s : s + 128].to(device=device, dtype=torch.float32)
        vb = v_cpu[s : s + 128].to(device=device)
        outs.append(head(hb, vb, return_proj=False).float().cpu())
    return torch.cat(outs, dim=0)


def eval_intrinsic_semantics(embed_fn: Callable[[list[str]], torch.Tensor], data: dict[str, Any]) -> dict[str, float]:
    """
    Evaluates:
      1. `STS-B test` (`1,379` pairs): Spearman correlation
      2. `OPUS-100 RU -> EN` (`1,000` pairs, 0% byte overlap): R@1, R@5, MRR
      3. `Low-Overlap NLI test` (`500` pairs, Jaccard < 0.20): R@1, R@5
    """
    # 1. STS-B
    stsb = data["stsb_test"]
    e1 = embed_fn([r["s1"] for r in stsb])
    e2 = embed_fn([r["s2"] for r in stsb])
    cos_s = (e1 * e2).sum(dim=-1).numpy()
    gold_s = np.asarray([r["score"] for r in stsb], dtype=np.float64)
    stsb_rho = float(spearmanr(cos_s, gold_s).statistic)

    # 2. OPUS-100 RU -> EN (1000-way retrieval)
    opus = data["opus_test"]
    e_en = embed_fn([r["en"] for r in opus])
    e_ru = embed_fn([r["ru"] for r in opus])
    sim_op = (e_ru @ e_en.T).numpy()
    ranks_op = np.argsort(-sim_op, axis=1)
    targets_op = np.arange(len(opus))
    op_r1 = float(np.mean(ranks_op[:, 0] == targets_op) * 100.0)
    op_r5 = float(np.mean(np.any(ranks_op[:, :5] == targets_op[:, None], axis=1)) * 100.0)
    pos_op = np.argmax(ranks_op == targets_op[:, None], axis=1) + 1
    op_mrr = float(np.mean(1.0 / pos_op) * 100.0)

    # 3. Low-Overlap NLI (500-way retrieval)
    nli = data["nli_low_ov_test"]
    ea = embed_fn([r["a"] for r in nli])
    eb = embed_fn([r["b"] for r in nli])
    sim_nli = (ea @ eb.T).numpy()
    ranks_nli = np.argsort(-sim_nli, axis=1)
    targets_nli = np.arange(len(nli))
    nli_r1 = float(np.mean(ranks_nli[:, 0] == targets_nli) * 100.0)
    nli_r5 = float(np.mean(np.any(ranks_nli[:, :5] == targets_nli[:, None], axis=1)) * 100.0)

    return {
        "stsb_spearman": round(stsb_rho, 4),
        "opus_ru2en_r1": round(op_r1, 2),
        "opus_ru2en_r5": round(op_r5, 2),
        "opus_ru2en_mrr": round(op_mrr, 2),
        "nli_lowov_r1": round(nli_r1, 2),
        "nli_lowov_r5": round(nli_r5, 2),
    }


# ---------------------------------------------------------------------------
# End-to-End Hybrid Cartridge (`ChunkJL` + `Good-View JEPA`) atop Live Calcite 85M
# ---------------------------------------------------------------------------

class SemanticSpanCartridge:
    """
    Pure-tensor semantic cartridge indexing contiguous sentence/span token arrays by
    L2-normalized embeddings from ANY encoder (`GoodView_JEPA`, `BadView_JEPA`, `NextToken`,
    `Calcite85M_GoodView_Head`, etc.) with a zero-peeking cosine gate `cos_tau`!
    """

    def __init__(self, spans: list[str], embed_fn: Callable[[list[str]], torch.Tensor]):
        t0 = time.perf_counter()
        self.spans = spans
        self.span_ids = [text_to_u16_ids(s, add_eos=False).astype(np.int64) for s in spans]
        self.embed_fn = embed_fn
        self.keys = embed_fn(spans).float()  # (N_spans, D) unit-normalized
        self.ingest_s = time.perf_counter() - t0

    def memory_kb(self) -> float:
        tok_b = sum(len(s) * 2 for s in self.span_ids)
        key_b = self.keys.numel() * 2  # fp16 storage
        return float(tok_b + key_b) / 1024.0

    def retrieve(self, queries: list[str], *, top_k: int = 3, cos_tau: float = 0.0) -> tuple[list[np.ndarray], dict[str, float]]:
        t0 = time.perf_counter()
        q_emb = self.embed_fn(queries).float()  # (Q, D)
        sims = (q_emb @ self.keys.T).numpy()    # (Q, N_spans)
        prefixes: list[np.ndarray] = []
        max_sims: list[float] = []
        n_trig = 0
        for i in range(len(queries)):
            row = sims[i]
            top_idx = np.argsort(-row)[:top_k]
            s_max = float(row[top_idx[0]])
            max_sims.append(s_max)
            if s_max <= cos_tau:
                prefixes.append(np.array([], dtype=np.int64))
                continue
            n_trig += 1
            parts = []
            for j in top_idx:
                parts.append(self.span_ids[int(j)])
                parts.append(np.array([EOS_ID], dtype=np.int64))
            prefixes.append(np.concatenate(parts))
        el = time.perf_counter() - t0
        return prefixes, {
            "trigger_rate": float(n_trig) / float(max(1, len(queries))),
            "mean_max_cos": float(np.mean(max_sims)),
            "p10_max_cos": float(np.quantile(max_sims, 0.10)),
            "p95_max_cos": float(np.quantile(max_sims, 0.95)),
            "ms_per_q": float(el * 1000.0) / float(max(1, len(queries))),
        }


@torch.no_grad()
def eval_calcite_with_prefixes(
    model: nn.Module,
    items: list[dict[str, Any]],
    prefixes: list[np.ndarray],
    *,
    device: str = "cuda",
    batch_size: int = 16,
) -> dict[str, Any]:
    n_choices = len(items[0]["choices"])
    seqs, starts, lens, gold = [], [], [], []
    for it, pref in zip(items, prefixes):
        p_ids = text_to_u16_ids(it["prompt"], add_eos=False).astype(np.int64)
        full_p = np.concatenate([[EOS_ID], pref, p_ids]) if len(pref) > 0 else np.concatenate([[EOS_ID], p_ids])
        gold.append(int(it["gold_idx"]))
        for ch in it["choices"]:
            c_ids = text_to_u16_ids(ch, add_eos=False).astype(np.int64)
            seqs.append(np.concatenate([full_p, c_ids]))
            starts.append(int(len(full_p) - 1))
            lens.append(int(len(c_ids)))
    max_l = max(len(s) for s in seqs)
    mat = np.full((len(seqs), max_l), PAD_ID, dtype=np.int64)
    for i, s in enumerate(seqs):
        mat[i, : len(s)] = s
    pack = {
        "seqs": mat,
        "ans_starts": np.asarray(starts, dtype=np.int64),
        "ans_lens": np.asarray(lens, dtype=np.int64),
        "gold_indices": np.asarray(gold, dtype=np.int64),
        "n_items": len(items),
        "n_choices": n_choices,
    }
    return eval_mcqa_with_cartridge(model, pack, None, device=device, batch_size=batch_size)


@torch.no_grad()
def eval_valmd_with_prefixes(
    model: nn.Module,
    windows: np.ndarray,
    prefixes: list[np.ndarray],
    *,
    probe_bytes: int = 96,
    device: str = "cuda",
    batch_size: int = 8,
) -> float:
    n_win, seq_p1 = windows.shape
    L = seq_p1 - 1
    use_amp = (model.tok_emb.weight.dtype == torch.bfloat16) and (device == "cuda")
    inv_ln2 = 1.0 / math.log(2.0)
    win_bpbs = np.zeros(n_win, dtype=np.float64)
    off_idx = [i for i, p in enumerate(prefixes) if len(p) == 0]
    on_idx = [i for i, p in enumerate(prefixes) if len(p) > 0]

    for s in range(0, len(off_idx), batch_size):
        sub = off_idx[s : s + batch_size]
        blk = torch.from_numpy(windows[sub]).to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg = model(blk[:, :-1])
        nll = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), blk[:, 1:].reshape(-1), ignore_index=PAD_ID, reduction="none").view(len(sub), L)
        mask = (blk[:, 1:] != PAD_ID).float()
        bpbs = (((nll * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)) * inv_ln2).cpu().numpy()
        for k, idx in enumerate(sub):
            win_bpbs[idx] = float(bpbs[k])

    for s in range(0, len(on_idx), max(1, batch_size // 2)):
        sub = on_idx[s : s + max(1, batch_size // 2)]
        blk_raw = torch.from_numpy(windows[sub]).to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg_raw = model(blk_raw[:, :probe_bytes])
        nll_pre = F.cross_entropy(lg_raw.float().reshape(-1, lg_raw.size(-1)), blk_raw[:, 1 : probe_bytes + 1].reshape(-1), ignore_index=PAD_ID, reduction="none").view(len(sub), probe_bytes)
        seqs, offsets = [], []
        for idx in sub:
            pref = prefixes[idx]
            seqs.append(np.concatenate([[EOS_ID], pref, windows[idx]]))
            offsets.append(1 + len(pref))
        max_l = max(len(q) for q in seqs)
        mat = np.full((len(sub), max_l), PAD_ID, dtype=np.int64)
        for k, q in enumerate(seqs):
            mat[k, : len(q)] = q
        t_mat = torch.from_numpy(mat).to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg_aug = model(t_mat[:, :-1])
        lp_aug = F.log_softmax(lg_aug.float(), dim=-1)
        for k, idx in enumerate(sub):
            off = offsets[k]
            y_tail = t_mat[k, off + probe_bytes + 1 : off + L + 1]
            lp_tail = lp_aug[k, off + probe_bytes : off + L]
            nll_tail = -lp_tail[torch.arange(len(y_tail), device=device), y_tail]
            win_bpbs[idx] = ((float(nll_pre[k].sum().item()) + float(nll_tail.sum().item())) / float(L)) * inv_ln2
    return float(win_bpbs.mean())


def _decode_window_prefix(win: np.ndarray, n_bytes: int = 96) -> str:
    arr = win[:n_bytes]
    raw = bytes(int(t) - 3 for t in arr if int(t) >= 3)
    return raw.decode("utf-8", errors="ignore")


# ---------------------------------------------------------------------------
# Mandatory Smoke & Invariant Checks
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    print("=== JEPA CARTRIDGE LAB SMOKE & INVARIANT CHECKS ===")
    cuda_cleanup()
    sig = SIGRegLoss(n_slices=256).cuda()
    torch.manual_seed(0)
    z_iso = torch.randn((256, 256), device="cuda")
    z_const = torch.zeros((256, 256), device="cuda")
    z_lowr = torch.randn((256, 5), device="cuda") @ torch.randn((5, 256), device="cuda") / math.sqrt(5.0)
    ep_iso, ep_const, ep_lowr = float(sig(z_iso)), float(sig(z_const)), float(sig(z_lowr))
    assert ep_iso < 0.20 and ep_const > 0.80 and ep_lowr > 0.50, f"SIGReg failed: {ep_iso}, {ep_const}, {ep_lowr}"
    print(f"[INV-1] SIGReg Epps-Pulley: isotropic={ep_iso:.4f}, collapsed_const={ep_const:.4f}, rank5={ep_lowr:.4f} (PASS)")

    data = build_or_load_jepa_data(force_rebuild=False)
    m_gv, st_gv = train_byte_jepa(data["train_pairs"], view_mode="good", steps=12, batch_size=64, device="cuda")
    assert st_gv["last_erank"] > 18.0 and math.isfinite(st_gv["last_inv"]), f"JEPA smoke collapsed: {st_gv}"
    print(f"[INV-2] GoodView_JEPA 12-step smoke: params={st_gv['n_params']/1e6:.2f}M, erank={st_gv['last_erank']:.1f}/256, vram={st_gv['vram_mb']:.1f}MB (PASS)")

    m_nt, st_nt = train_byte_next_token(data["train_pairs"], steps=8, batch_size=64, device="cuda")
    assert math.isfinite(st_nt["last_ce"]), f"NextToken NaN: {st_nt}"
    print(f"[INV-3] NextToken 8-step smoke: params={st_nt['n_params']/1e6:.2f}M, ce={st_nt['last_ce']:.3f}, vram={st_nt['vram_mb']:.1f}MB (PASS)")

    del m_gv, m_nt
    cuda_cleanup()
    eng, _ = load_checkpoint(BF16_CKPT, device="cuda", dtype="bf16", store_max_entries=8192, accelerate=True, cuda_graph=False)
    head, st_h = train_calcite85m_goodview_head(eng.model, data["train_pairs"], n_extract_pairs=256, steps=12, batch_size=64, device="cuda")
    assert st_h["last_erank"] > 18.0 and st_h["vram_mb"] <= 5500.0
    print(f"[INV-4] Calcite85M_GoodView_Head smoke: params={st_h['n_params']/1e6:.2f}M, erank={st_h['last_erank']:.1f}/256, vram={st_h['vram_mb']:.1f}MB (PASS)")
    del eng, head
    cuda_cleanup()
    print("=== ALL 4 JEPA SMOKE & INVARIANT CHECKS PASSED ===")


# ---------------------------------------------------------------------------
# Full Comparative Experiment
# ---------------------------------------------------------------------------

def run_full(steps: int = 2000) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    data = build_or_load_jepa_data(force_rebuild=False)
    fast_bench = save_or_load_benchmark(False)
    valmd_win = load_valmd384_windows(seq_len=512, n_windows=384)
    valmd_probe_strs = [_decode_window_prefix(valmd_win[i], 96) for i in range(len(valmd_win))]
    a1_val_strs = [_decode_window_prefix(fast_bench["a1"]["val_windows"][i], 96) for i in range(48)]

    riddles = data["riddles"]
    fb = fast_bench["b"]
    b4_4w_test, _ = build_b4_zerocue_items(fb, "test")

    # Load frozen BF16 Calcite 85M once for evaluation & frozen-trunk head training
    cuda_cleanup()
    eng, _ = load_checkpoint(BF16_CKPT, device="cuda", dtype="bf16", store_max_entries=8192, accelerate=True, cuda_graph=False)
    c85 = eng.model.eval()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = c85(torch.from_numpy(valmd_win[:4, :-1]).to("cuda", dtype=torch.long))
    torch.cuda.synchronize()
    base_valmd, _ = eval_bpb_live_model(c85, valmd_win, device="cuda", batch_size=8)

    # Base frozen Calcite 85M on all 3 end-to-end MCQA tracks
    empty_en = [np.array([], dtype=np.int64)] * len(riddles["test_en"])
    empty_b4 = [np.array([], dtype=np.int64)] * len(b4_4w_test)
    base_r_en = eval_calcite_with_prefixes(c85, riddles["test_en"], empty_en, device="cuda")
    base_r_ru = eval_calcite_with_prefixes(c85, riddles["test_ru"], empty_en, device="cuda")
    base_b4 = eval_calcite_with_prefixes(c85, b4_4w_test, empty_b4, device="cuda")
    print(f"[BASE Calcite 85M] Riddle_EN={base_r_en['acc']:.1f}% | Riddle_RU={base_r_ru['acc']:.1f}% | B4_ZC4w={base_b4['acc']:.1f}% | ValMD={base_valmd:.4f}")

    # 0. ChunkJL Lexical Cartridge Canary on Riddles (proves lexical keys fail on 0-overlap riddles & RU->EN!)
    rid_ids = np.concatenate([[EOS_ID], text_to_u16_ids(riddles["cartridge_text"], add_eos=True)]).astype(np.int64)
    st_rid, _ = build_cartridge_state(eng, riddles["cartridge_text"], device="cuda")
    cart_rid_jl = StoreCartridge(st_rid.store_state, c85, total_chunks=st_rid.chunk_pos, total_bytes=st_rid.total_bytes)
    jl_rid = ChunkLocalJLCartridge(c85, cart_rid_jl, rid_ids, use_surprise=True, device="cuda")
    en_pids = [np.concatenate([[EOS_ID], text_to_u16_ids(it["prompt"], add_eos=False)]).astype(np.int64) for it in riddles["test_en"]]
    ru_pids = [np.concatenate([[EOS_ID], text_to_u16_ids(it["prompt"], add_eos=False)]).astype(np.int64) for it in riddles["test_ru"]]
    pref_jl_en, st_jl_en = jl_rid.retrieve_prefixes(en_pids, score_tau=3.5, device="cuda")
    pref_jl_ru, st_jl_ru = jl_rid.retrieve_prefixes(ru_pids, score_tau=3.5, device="cuda")
    res_jl_en = eval_calcite_with_prefixes(c85, riddles["test_en"], pref_jl_en, device="cuda")
    res_jl_ru = eval_calcite_with_prefixes(c85, riddles["test_ru"], pref_jl_ru, device="cuda")
    print(f"[ChunkJL_Only Canary] Riddle_EN={res_jl_en['acc']:.1f}% (trig={st_jl_en['trigger_rate']:.2f}) | Riddle_RU={res_jl_ru['acc']:.1f}% (trig={st_jl_ru['trigger_rate']:.2f})")

    # Train all 5 neural encoders and collect intrinsic + end-to-end cartridge metrics!
    trained_arms: list[tuple[str, Callable[[list[str]], torch.Tensor], dict[str, Any]]] = []

    # Arm 1: Frozen Calcite 85M raw mean-H
    trained_arms.append((
        "Frozen_Calcite85M_MeanH",
        lambda txts: embed_texts_calcite_frozen(c85, txts, head=None, device="cuda"),
        {"train_s": 0.0, "n_params": 0},
    ))

    # Arm 2: Matched NextToken 8M
    print("\n--- Training Arm 2: NextToken_12M ---")
    m_nt, st_nt = train_byte_next_token(data["train_pairs"], steps=steps, batch_size=96, device="cuda")
    trained_arms.append(("NextToken_12M", lambda txts, m=m_nt: embed_texts_byte_model(m, txts, device="cuda"), st_nt))

    # Arm 3: Matched BadView JEPA 12M
    print("\n--- Training Arm 3: BadView_JEPA_12M ---")
    m_bv, st_bv = train_byte_jepa(data["train_pairs"], view_mode="bad", steps=steps, batch_size=96, device="cuda")
    trained_arms.append(("BadView_JEPA_12M", lambda txts, m=m_bv: embed_texts_byte_model(m, txts, device="cuda"), st_bv))

    # Arm 4: GoodView JEPA NoTrim 12M (Figure 7 ablation!)
    print("\n--- Training Arm 4: GoodView_NoTrim_12M ---")
    m_ntrim, st_ntrim = train_byte_jepa(data["train_pairs"], view_mode="good_notrim", steps=steps, batch_size=96, device="cuda")
    trained_arms.append(("GoodView_NoTrim_12M", lambda txts, m=m_ntrim: embed_texts_byte_model(m, txts, device="cuda"), st_ntrim))

    # Arm 5: GoodView JEPA 12M (Full Balestriero & LeCun recipe!)
    print("\n--- Training Arm 5: GoodView_JEPA_12M ---")
    m_gv, st_gv = train_byte_jepa(data["train_pairs"], view_mode="good", steps=steps, batch_size=96, device="cuda")
    trained_arms.append(("GoodView_JEPA_12M", lambda txts, m=m_gv: embed_texts_byte_model(m, txts, device="cuda"), st_gv))

    # Arm 6: Calcite 85M Frozen-Trunk + 2.8M Good-View JEPA Head!
    print("\n--- Training Arm 6: Calcite85M_GoodView_Head (2.8M) ---")
    head_85, st_h85 = train_calcite85m_goodview_head(c85, data["train_pairs"], n_extract_pairs=20000, steps=steps, batch_size=128, device="cuda")
    trained_arms.append((
        "Calcite85M_GoodView_Head",
        lambda txts, hd=head_85: embed_texts_calcite_frozen(c85, txts, head=hd, device="cuda"),
        st_h85,
    ))

    print("\n================ INTRINSIC & END-TO-END CARTRIDGE RESULTS (BF16 Calcite 85M) ================")
    val_rid_q = [it["query_text"] for it in riddles["val_en"]] + [it["query_text"] for it in riddles["val_ru"]]
    test_rid_en_q = [it["query_text"] for it in riddles["test_en"]]
    test_rid_ru_q = [it["query_text"] for it in riddles["test_ru"]]

    summary_rows: list[dict[str, Any]] = []
    best_sem_name, best_sem_score, best_sem_fn, best_sem_tau = "", -1.0, None, 0.5

    for name, emb_fn, tr_meta in trained_arms:
        intr = eval_intrinsic_semantics(emb_fn, data)
        # End-to-end Semantic Cartridge on Zero-Overlap Riddles (EN & RU) + ValMD384 Forgetting!
        sem_cart = SemanticSpanCartridge(riddles["fact_sentences"], emb_fn)
        # Calibrate cos_tau strictly on val_riddles vs A1_val (NEVER ValMD384 or test!)
        _, sp = sem_cart.retrieve(val_rid_q, top_k=3, cos_tau=-1.0)
        _, sn = sem_cart.retrieve(a1_val_strs, top_k=3, cos_tau=-1.0)
        tau_c = 0.5 * (sn["p95_max_cos"] + sp["p10_max_cos"]) if sp["p10_max_cos"] > sn["p95_max_cos"] else sn["p95_max_cos"] + 0.02

        # Retrieval Recall@3 diagnostic (did the semantic encoder pull the exact gold fact sentence into Top-3?)
        q_en_emb = emb_fn(test_rid_en_q).float()
        q_ru_emb = emb_fn(test_rid_ru_q).float()
        s_en = (q_en_emb @ sem_cart.keys.T).numpy()
        s_ru = (q_ru_emb @ sem_cart.keys.T).numpy()
        r3_en = float(np.mean([it["idx"] in np.argsort(-s_en[i])[:3] for i, it in enumerate(riddles["test_en"])]) * 100.0)
        r3_ru = float(np.mean([it["idx"] in np.argsort(-s_ru[i])[:3] for i, it in enumerate(riddles["test_ru"])]) * 100.0)

        pref_en, st_en = sem_cart.retrieve(test_rid_en_q, top_k=3, cos_tau=tau_c)
        pref_ru, st_ru = sem_cart.retrieve(test_rid_ru_q, top_k=3, cos_tau=tau_c)
        pref_vm, st_vm = sem_cart.retrieve(valmd_probe_strs, top_k=3, cos_tau=tau_c)

        res_en = eval_calcite_with_prefixes(c85, riddles["test_en"], pref_en, device="cuda")
        res_ru = eval_calcite_with_prefixes(c85, riddles["test_ru"], pref_ru, device="cuda")
        vm_bpb = eval_valmd_with_prefixes(c85, valmd_win, pref_vm, device="cuda")

        p_en = paired_perm_test(res_en["item_hits"], base_r_en["item_hits"])
        p_ru = paired_perm_test(res_ru["item_hits"], base_r_ru["item_hits"])

        row = {
            "arm": name,
            "train_meta": tr_meta,
            "intrinsic": intr,
            "cart_r3_en": round(r3_en, 1),
            "cart_r3_ru": round(r3_ru, 1),
            "tau_cos": round(tau_c, 4),
            "riddle_en_acc": round(res_en["acc"], 1),
            "riddle_en_p": round(p_en, 4),
            "riddle_ru_acc": round(res_ru["acc"], 1),
            "riddle_ru_p": round(p_ru, 4),
            "valmd_bpb": round(vm_bpb, 4),
            "forgetting_bpb": round(vm_bpb - base_valmd, 4),
            "valmd_trig": round(st_vm["trigger_rate"], 3),
            "cart_kb": round(sem_cart.memory_kb(), 1),
            "ms_per_q": round(st_en["ms_per_q"], 2),
        }
        summary_rows.append(row)
        print(
            f"  [{name:24s}] STS-B={intr['stsb_spearman']:.3f} | RU->EN R@1/5={intr['opus_ru2en_r1']:4.1f}/{intr['opus_ru2en_r5']:4.1f}% | "
            f"NLI R@1={intr['nli_lowov_r1']:4.1f}% || RidEN={res_en['acc']:5.1f}% (R@3={r3_en:4.1f}%, p={p_en:.4f}) | "
            f"RidRU={res_ru['acc']:5.1f}% (R@3={r3_ru:4.1f}%, p={p_ru:.4f}) | ValMD={vm_bpb:.4f} ({vm_bpb-base_valmd:+.4f}, trig={st_vm['trigger_rate']:.2f})"
        )

        # Pick best semantic encoder strictly by intrinsic + val (here val_riddles R@3!)
        q_val_emb = emb_fn(val_rid_q).float()
        s_val = (q_val_emb @ sem_cart.keys.T).numpy()
        val_golds = [it["idx"] for it in riddles["val_en"]] + [it["idx"] for it in riddles["val_ru"]]
        val_r3 = float(np.mean([val_golds[i] in np.argsort(-s_val[i])[:3] for i in range(len(val_golds))]))
        if val_r3 > best_sem_score:
            best_sem_score = val_r3
            best_sem_name = name
            best_sem_fn = emb_fn
            best_sem_tau = tau_c

    # -----------------------------------------------------------------------
    # Final Unified Test: HYBRID CARTRIDGE (`ChunkJL` + Best `GoodView JEPA`)
    # on BOTH `BF16 Calcite 85M` AND `32.17 MiB 2-bit LUT`!
    # Tests ALL 3 regimes simultaneously:
    #   1. `B4_ZeroCue_4w` (108 entity-bound facts -> lexical `ChunkJL` fires!)
    #   2. `Riddle_EN_Zero4gram` (36 zero-word-overlap facts -> semantic `JEPA` fires!)
    #   3. `Riddle_RU_CrossLingual` (36 Russian->English facts -> semantic `JEPA` fires!)
    #   4. `ValMD384` Forgetting (neither fires!)
    # -----------------------------------------------------------------------
    print(f"\n================ UNIFIED HYBRID CARTRIDGE (`ChunkJL` + `{best_sem_name}`) ================")
    assert best_sem_fn is not None

    # Build combined multi-fact corpus (FactBook + RiddleBook) to prove ONE unified cartridge handles BOTH!
    fb_ids = np.concatenate([[EOS_ID], text_to_u16_ids(fb["factbook_text"], add_eos=True)]).astype(np.int64)
    hybrid_summary: dict[str, Any] = {"best_semantic_encoder": best_sem_name, "best_val_r3": best_sem_score}

    for ckpt_tag, ckpt_path, dt in (
        ("BF16_Calcite_85M", BF16_CKPT, "bf16"),
        ("LUT_2bit_32MiB_85M", LUT_CKPT, "auto"),
    ):
        if ckpt_tag == "BF16_Calcite_85M":
            eng_cur, m_cur, b_vm = eng, c85, base_valmd
        else:
            del eng, c85
            cuda_cleanup()
            eng_cur, _ = load_checkpoint(ckpt_path, device="cuda", dtype=dt, store_max_entries=8192, accelerate=True, cuda_graph=False)
            m_cur = eng_cur.model.eval()
            b_vm, _ = eval_bpb_live_model(m_cur, valmd_win, device="cuda", batch_size=8)

        # Lexical ChunkJL cartridge on FactBook (`B4_ZeroCue`) + RiddleBook
        st_fb, _ = build_cartridge_state(eng_cur, fb["factbook_text"], device="cuda")
        cart_fb_jl = StoreCartridge(st_fb.store_state, m_cur, total_chunks=st_fb.chunk_pos, total_bytes=st_fb.total_bytes)
        jl_fb = ChunkLocalJLCartridge(m_cur, cart_fb_jl, fb_ids, use_surprise=True, device="cuda")

        st_rb, _ = build_cartridge_state(eng_cur, riddles["cartridge_text"], device="cuda")
        cart_rb_jl = StoreCartridge(st_rb.store_state, m_cur, total_chunks=st_rb.chunk_pos, total_bytes=st_rb.total_bytes)
        jl_rb = ChunkLocalJLCartridge(m_cur, cart_rb_jl, rid_ids, use_surprise=True, device="cuda")

        # Note: if best_sem_name is Calcite85M_GoodView_Head, evaluate it with the CURRENT model's chunk states (works on 2-bit LUT too!)
        if best_sem_name == "Calcite85M_GoodView_Head":
            cur_sem_fn = lambda txts, mc=m_cur, hd=head_85: embed_texts_calcite_frozen(mc, txts, head=hd, device="cuda")
        else:
            cur_sem_fn = best_sem_fn

        sem_rid = SemanticSpanCartridge(riddles["fact_sentences"], cur_sem_fn)
        # Also test hybrid routing: try lexical ChunkJL first (tau=3.5); if empty, fall back to semantic JEPA (tau=best_sem_tau)!
        def _hybrid_route(items_list: list[dict[str, Any]], jl_obj: ChunkLocalJLCartridge, sem_obj: SemanticSpanCartridge | None):
            pids = [np.concatenate([[EOS_ID], text_to_u16_ids(it["prompt"], add_eos=False)]).astype(np.int64) for it in items_list]
            lex_p, _ = jl_obj.retrieve_prefixes(pids, score_tau=3.5, device="cuda")
            if sem_obj is None:
                return lex_p
            q_strs = [it.get("query_text", it["prompt"]) for it in items_list]
            sem_p, _ = sem_obj.retrieve(q_strs, top_k=3, cos_tau=best_sem_tau)
            return [lp if len(lp) > 0 else sp for lp, sp in zip(lex_p, sem_p)]

        # 1. B4_ZeroCue_4w (lexical fires!)
        h_b4_p = _hybrid_route(b4_4w_test, jl_fb, None)
        res_h_b4 = eval_calcite_with_prefixes(m_cur, b4_4w_test, h_b4_p, device="cuda")
        # 2. Riddle_EN_Zero4gram (lexical misses -> semantic JEPA fires!)
        h_en_p = _hybrid_route(riddles["test_en"], jl_rb, sem_rid)
        res_h_en = eval_calcite_with_prefixes(m_cur, riddles["test_en"], h_en_p, device="cuda")
        # 3. Riddle_RU_CrossLingual (lexical 0% -> semantic JEPA fires!)
        h_ru_p = _hybrid_route(riddles["test_ru"], jl_rb, sem_rid)
        res_h_ru = eval_calcite_with_prefixes(m_cur, riddles["test_ru"], h_ru_p, device="cuda")
        # 4. ValMD384 Forgetting under BOTH lexical + semantic gates active!
        vm_pids = [valmd_win[i, :96].astype(np.int64) for i in range(len(valmd_win))]
        vm_lex_p, _ = jl_fb.retrieve_prefixes(vm_pids, score_tau=3.5, device="cuda")
        vm_sem_p, _ = sem_rid.retrieve(valmd_probe_strs, top_k=3, cos_tau=best_sem_tau)
        vm_hyb_p = [lp if len(lp) > 0 else sp for lp, sp in zip(vm_lex_p, vm_sem_p)]
        vm_trig = float(np.mean([len(p) > 0 for p in vm_hyb_p]))
        vm_hyb_bpb = eval_valmd_with_prefixes(m_cur, valmd_win, vm_hyb_p, device="cuda")

        hybrid_summary[ckpt_tag] = {
            "b4_zc4w_acc": round(res_h_b4["acc"], 1),
            "riddle_en_acc": round(res_h_en["acc"], 1),
            "riddle_ru_acc": round(res_h_ru["acc"], 1),
            "valmd_base": round(b_vm, 4),
            "valmd_hybrid": round(vm_hyb_bpb, 4),
            "forgetting_bpb": round(vm_hyb_bpb - b_vm, 4),
            "valmd_trig": round(vm_trig, 3),
        }
        print(
            f"  [HYBRID {ckpt_tag:18s}] B4_ZC4w={res_h_b4['acc']:5.1f}% | Riddle_EN={res_h_en['acc']:5.1f}% | "
            f"Riddle_RU={res_h_ru['acc']:5.1f}% | ValMD={vm_hyb_bpb:.4f} ({vm_hyb_bpb-b_vm:+.4f}, trig={vm_trig:.3f})"
        )

    out_path = RESULTS_DIR / "jepa_cartridge_v1_results.json"
    save_json_atomic(out_path, {
        "base_calcite85m": {
            "riddle_en": base_r_en["acc"],
            "riddle_ru": base_r_ru["acc"],
            "b4_zc4w": base_b4["acc"],
            "valmd384": base_valmd,
        },
        "chunkjl_only_riddles": {
            "riddle_en": res_jl_en["acc"], "trig_en": st_jl_en["trigger_rate"],
            "riddle_ru": res_jl_ru["acc"], "trig_ru": st_jl_ru["trigger_rate"],
        },
        "encoders": summary_rows,
        "hybrid_cartridge": hybrid_summary,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    })
    print(f"\n[DONE] Saved {out_path} (total={time.perf_counter()-t_all:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    if args.full:
        run_full(steps=args.steps)
    if not args.smoke and not args.full:
        ap.print_help()


if __name__ == "__main__":
    main()
