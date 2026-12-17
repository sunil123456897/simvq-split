"""
Pure-Tensor Zero-Backprop Episodic Cartridge (`calcite/cartridge.py`).

Provides `CalciteCartridge` and optional `CalciteSemanticHead` for instant, one-pass
(`0` backprop, `0` BPE, `0` regex, `0` external text database) episodic knowledge
injection into any `CalciteLM` (`BF16`, `FP32`, or `2-bit LUT`):
  - **Chunk-Local Pure-Tensor JL Keys (`ChunkJL`)**: pools intra-chunk 3/4-gram JL
    sketches (`DensePtrV6Store.ng_table_3/4`) strictly inside `CrispSpaceByte` chunk
    boundaries (`0` cross-boundary bleed), weighted by blockwise self-IDF
    (`O(block_rows * N)` VRAM) and native `DeltaProduct` surprise `u_w`.
  - **Lossless UTF-8 Span Reconstruction**: slices exact byte spans directly from stored
    `int16` token IDs with pure byte-level UTF-8 boundary repair (`0` U+FFFD on Cyrillic
    and multi-byte UTF-8) and feeds retrieved spans into `CalciteStreamEngine`.
  - **Optional Semantic Second Key (`CalciteSemanticHead`)**: lightweight Good-View
    semantic encoder operating directly on frozen `Calcite` chunk states for zero-overlap
    and cross-lingual (`RU -> EN`) fallback recall.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .eval_utils import save_pt_atomic
from .primitives import (
    BYTE_OFFSET,
    EOS_ID,
    PAD_ID,
    RMSNorm,
    decode_utf8_bytes,
    encode_utf8_bytes,
)

NEWLINE_ID = BYTE_OFFSET + 10
SPACE_ID = BYTE_OFFSET + 32

DEFAULT_TEXT_EXTENSIONS = (".txt", ".md", ".py", ".json", ".yaml", ".yml", ".toml", ".rst")


# ---------------------------------------------------------------------------
# Pure-Tensor UTF-8 & Window Helpers (ZERO regex / ZERO ast)
# ---------------------------------------------------------------------------

def trim_utf8_span_ids(ids: np.ndarray) -> np.ndarray:
    """
    Pure byte-level UTF-8 boundary repair: strips any leading continuation bytes
    (`0x80..0xBF`) and any trailing incomplete multi-byte UTF-8 sequence so the
    resulting token slice always decodes cleanly (`0` U+FFFD replacement chars).
    """
    if len(ids) == 0:
        return np.array([], dtype=np.int64)
    start = 0
    end = len(ids)
    while start < end:
        t = int(ids[start])
        if t < BYTE_OFFSET:
            break
        b = t - BYTE_OFFSET
        if 0x80 <= b < 0xC0:
            start += 1
        else:
            break
    if start >= end:
        return np.array([], dtype=np.int64)
    tail_check = max(start, end - 4)
    for pos in range(end - 1, tail_check - 1, -1):
        t = int(ids[pos])
        if t < BYTE_OFFSET:
            break
        b = t - BYTE_OFFSET
        if b < 0x80:
            break
        if b >= 0xC0:
            if b < 0xE0:
                need = 2
            elif b < 0xF0:
                need = 3
            else:
                need = 4
            if pos + need > end:
                end = pos
            break
    return ids[start:end].astype(np.int64, copy=False)


def _split_ingest_windows(corpus_ids: np.ndarray, max_win_bytes: int = 4096) -> list[tuple[int, int]]:
    """Splits a token-ID array into whitespace/newline-aligned windows `<= max_win_bytes`."""
    n = int(len(corpus_ids))
    windows: list[tuple[int, int]] = []
    pos = 0
    while pos < n:
        end = min(n, pos + max_win_bytes)
        if end < n:
            lo = max(pos + max_win_bytes // 2, end - 256)
            seg = corpus_ids[lo:end]
            nl = np.nonzero(seg == NEWLINE_ID)[0]
            if len(nl) > 0:
                end = lo + int(nl[-1]) + 1
            else:
                sp = np.nonzero(seg == SPACE_ID)[0]
                if len(sp) > 0:
                    end = lo + int(sp[-1]) + 1
        windows.append((pos, end))
        pos = end
    return windows


def _extract_chunk_features_batch(
    model: nn.Module,
    token_ids: torch.Tensor,
    *,
    need_trunk: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Single-pass pure-tensor chunk feature extractor on a padded batch `(B, T)`.
    Uses `CalciteLM.byte_chunker` + `DensePtrV6Store._ngram_vecs_batch` + optional
    `CalciteLM._forward_p4b_core` for native `DeltaProduct` chunk surprise `u_w`.
    """
    store = getattr(model, "semantic_store", None)
    if store is None:
        raise ValueError("`CalciteCartridge` requires a `CalciteLM` with `semantic_store` enabled.")
    dev = token_ids.device
    B, T = token_ids.shape
    use_amp = (model.tok_emb.weight.dtype == torch.bfloat16) and (dev.type == "cuda")

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        e_tok = model.tok_emb(token_ids)
        z_in, h_lex_chunk, ctx = model.byte_chunker.encode_to_chunks(e_tok, token_ids)
        u_w_mean: torch.Tensor | None = None
        if need_trunk:
            _, _, w_surps = model._forward_p4b_core(
                z_in, h_lex_chunk, token_ids, ctx.gather_pos, ctx.valid_chunk
            )
            u_w_mean = torch.stack(w_surps, dim=-1).float().mean(dim=-1)

        u3, u4 = store._ngram_vecs_batch(token_ids, torch.float32)
        valid_b = (token_ids != PAD_ID).float().unsqueeze(-1)
        M = int(ctx.valid_chunk.size(1))
        d_h = int(store.lex_dim_per_head)
        slot_idx = ctx.slot_idx.long().clamp(0, M - 1)
        idx_exp = slot_idx.unsqueeze(-1).expand(B, T, d_h)

        # Keep strictly intra-chunk 3/4-grams (0 cross-word boundary bleed)
        s_pad3 = F.pad(slot_idx, (3, 0), value=-1)
        in_c3 = ((slot_idx == s_pad3[:, 1 : 1 + T]) & (token_ids != PAD_ID)).float().unsqueeze(-1)
        in_c4 = ((slot_idx == s_pad3[:, 0:T]) & (token_ids != PAD_ID)).float().unsqueeze(-1)
        u3 = u3 * in_c3
        u4 = u4 * in_c4

        s3 = torch.zeros((B, M, d_h), device=dev, dtype=torch.float32)
        s4 = torch.zeros((B, M, d_h), device=dev, dtype=torch.float32)
        s3.scatter_add_(1, idx_exp, u3)
        s4.scatter_add_(1, idx_exp, u4)

        k3 = store._safe_unit(s3).to(torch.float16)
        k4 = store._safe_unit(s4).to(torch.float16)
        c_lens = torch.zeros((B, M), device=dev, dtype=torch.float32)
        c_lens.scatter_add_(1, slot_idx, valid_b.squeeze(-1))
        valid_c = ctx.valid_chunk & (c_lens >= 5.0)

    gpos = (
        ctx.gather_pos
        if ctx.gather_pos is not None
        else torch.arange(M, device=dev).unsqueeze(0).expand(B, M)
    )
    return k3, k4, valid_c, gpos, u_w_mean


def compute_blockwise_self_idf(
    k3: torch.Tensor,
    k4: torch.Tensor,
    *,
    cos_dup_thresh: float = 0.90,
    block_rows: int = 1024,
    normalize_by_log_n: bool = True,
) -> torch.Tensor:
    """
    Exact blockwise pure-tensor self-IDF (`O(block_rows * N)` memory):
      `dup_cnt[i] = sum_j (0.5 * (k3[i].k3[j] + k4[i].k4[j]) > cos_dup_thresh)`
      `idf[i] = log((N + 1) / (dup_cnt[i] + 1))` (optionally divided by `log(N + 1)`).
    Uses `fp16` Tensor Core GEMMs on CUDA and `fp32` on CPU.
    """
    N = int(k3.size(0))
    if N == 0:
        return torch.empty((0,), device=k3.device, dtype=torch.float32)
    dev = k3.device
    mm_dtype = torch.float16 if dev.type == "cuda" else torch.float32
    k3_m = k3.to(mm_dtype)
    k4_m = k4.to(mm_dtype)
    k3_t = k3_m.T.contiguous()
    k4_t = k4_m.T.contiguous()
    dup_cnt = torch.empty((N,), device=dev, dtype=torch.float32)
    for s in range(0, N, block_rows):
        e = min(N, s + block_rows)
        sim_blk = 0.5 * (torch.matmul(k3_m[s:e], k3_t) + torch.matmul(k4_m[s:e], k4_t))
        dup_cnt[s:e] = (sim_blk > cos_dup_thresh).sum(dim=-1, dtype=torch.float32).clamp_(min=1.0)
    log_np1 = math.log(float(N) + 1.0)
    idf = torch.log((float(N) + 1.0) / (dup_cnt + 1.0))
    if normalize_by_log_n and log_np1 > 1e-6:
        idf = idf / log_np1
    return idf


# ---------------------------------------------------------------------------
# Optional Good-View Semantic Second Key (`CalciteSemanticHead`)
# ---------------------------------------------------------------------------

class _SemanticSwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 6, d_ff: int = 768):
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

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        B, M, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, M, D)
        x = x + self.o_proj(y)
        h2 = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))


class CalciteSemanticHead(nn.Module):
    """
    Lightweight Good-View semantic projection head (`~1.4M` inference params) operating
    directly on frozen `CalciteLM` chunk hidden states `(B, M, d_in)` -> `(B, d_out)`.
    Compatible with checkpoints saved by `research/jepa_cartridge_lab/run_head_ablation.py`.
    """

    def __init__(self, d_in: int = 768, d_out: int = 384, n_heads: int = 6, d_ff: int = 768):
        super().__init__()
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.norm_in = RMSNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_out, bias=False)
        self.norm_mid = RMSNorm(d_out)
        self.block = _SemanticSwiGLUBlock(d_out, n_heads=n_heads, d_ff=d_ff)
        self.attn_pool_q = nn.Linear(d_out, 1, bias=False)
        self.norm_out = RMSNorm(d_out)

    def forward(self, h_chunk: torch.Tensor, valid_c: torch.Tensor) -> torch.Tensor:
        B, M, _ = h_chunk.shape
        x = F.gelu(self.fc1(self.norm_in(h_chunk.float())))
        x = self.norm_mid(x)
        attn_mask = torch.zeros((B, 1, 1, M), device=x.device, dtype=x.dtype)
        attn_mask = attn_mask.masked_fill(~valid_c.view(B, 1, 1, M), -1e4)
        x = self.norm_out(self.block(x, attn_mask=attn_mask))
        w = self.attn_pool_q(x).squeeze(-1).masked_fill(~valid_c, -1e4)
        p = F.softmax(w, dim=-1).unsqueeze(-1)
        pooled = (x * p).sum(dim=1)
        return F.normalize(pooled, dim=-1)

    @classmethod
    def load(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> tuple[CalciteSemanticHead, dict[str, Any]]:
        ck = torch.load(Path(path), map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if "state_dict" in ck else ck
        d_in = int(ck.get("d_in", sd["fc1.weight"].shape[1]))
        d_out = int(ck.get("d_out", sd["fc1.weight"].shape[0]))
        d_ff = int(ck.get("d_ff", sd["block.w_gate.weight"].shape[0]))
        n_heads = int(ck.get("n_heads", 6 if d_out % 6 == 0 else 4))
        head = cls(d_in=d_in, d_out=d_out, n_heads=n_heads, d_ff=d_ff)
        # Drop training-only LeJEPA projector weights cleanly during inference
        inf_sd = {k: v for k, v in sd.items() if not k.startswith("projector.")}
        missing, unexpected = head.load_state_dict(inf_sd, strict=False)
        if missing:
            raise RuntimeError(f"Missing keys when loading `CalciteSemanticHead`: {missing}")
        if unexpected:
            raise RuntimeError(f"Unexpected keys when loading `CalciteSemanticHead`: {unexpected}")
        head = head.to(device).eval()
        meta = {
            "arm": str(ck.get("arm", "unknown")),
            "d_in": d_in,
            "d_out": d_out,
            "tau_cos": float(ck.get("tau_cos", 0.50)),
            "path": str(Path(path)),
        }
        return head, meta


# ---------------------------------------------------------------------------
# Unified Pure-Tensor Episodic Cartridge (`CalciteCartridge`)
# ---------------------------------------------------------------------------

class CalciteCartridge:
    """
    Pure-tensor episodic memory cartridge built in a single forward pass (`0` backprop).

    Stores:
      - `k3_t`, `k4_t`: `(d_h, N)` fp16 intra-chunk 3/4-gram JL keys
      - `w_slot`: `(N,)` fp32 importance (`idf_norm * surprise_norm`)
      - `corpus_ids`: `(L,)` int16 raw UTF-8/Calcite token IDs for lossless span recovery
      - `bpos_np`: `(N,)` int32 chunk byte-end positions in `corpus_ids`
      - Optional `sem_keys` `(N_sp, d_sem)` + `sem_starts` / `sem_ends` if built with a
        `CalciteSemanticHead`.
    """

    FORMAT_VERSION = 1

    def __init__(
        self,
        *,
        k3_t: torch.Tensor,
        k4_t: torch.Tensor,
        w_slot: torch.Tensor,
        corpus_ids: np.ndarray,
        bpos_np: np.ndarray,
        sem_keys: torch.Tensor | None = None,
        sem_starts: np.ndarray | None = None,
        sem_ends: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.k3_t = k3_t.contiguous()
        self.k4_t = k4_t.contiguous()
        self.w_slot = w_slot.float().contiguous()
        self.corpus_ids = np.asarray(corpus_ids, dtype=np.int16)
        self.bpos_np = np.asarray(bpos_np, dtype=np.int32)
        self.sem_keys = sem_keys.contiguous() if sem_keys is not None else None
        self.sem_starts = (
            np.asarray(sem_starts, dtype=np.int32)
            if sem_starts is not None
            else np.array([], dtype=np.int32)
        )
        self.sem_ends = (
            np.asarray(sem_ends, dtype=np.int32)
            if sem_ends is not None
            else np.array([], dtype=np.int32)
        )
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.n_bytes = int(len(self.corpus_ids))
        self.n_chunks = int(self.w_slot.numel())

    @property
    def device(self) -> torch.device:
        return self.w_slot.device

    @property
    def has_semantic(self) -> bool:
        return self.sem_keys is not None and int(self.sem_keys.size(0)) > 0

    def to(self, device: str | torch.device) -> CalciteCartridge:
        dev = torch.device(device)
        self.k3_t = self.k3_t.to(dev)
        self.k4_t = self.k4_t.to(dev)
        self.w_slot = self.w_slot.to(dev)
        if self.sem_keys is not None:
            self.sem_keys = self.sem_keys.to(dev)
        return self

    def memory_bytes(self) -> int:
        b = (
            self.k3_t.numel() * self.k3_t.element_size()
            + self.k4_t.numel() * self.k4_t.element_size()
            + self.w_slot.numel() * self.w_slot.element_size()
            + int(self.corpus_ids.nbytes)
            + int(self.bpos_np.nbytes)
        )
        if self.sem_keys is not None:
            b += (
                self.sem_keys.numel() * self.sem_keys.element_size()
                + int(self.sem_starts.nbytes)
                + int(self.sem_ends.nbytes)
            )
        return int(b)

    def memory_mb(self) -> float:
        return float(self.memory_bytes()) / (1024.0 * 1024.0)

    def info(self) -> dict[str, Any]:
        return {
            "format_version": self.FORMAT_VERSION,
            "n_bytes": self.n_bytes,
            "n_chunks": self.n_chunks,
            "n_sem_spans": int(len(self.sem_starts)),
            "has_semantic": self.has_semantic,
            "memory_mb": round(self.memory_mb(), 3),
            "device": str(self.device),
            **self.metadata,
        }

    @classmethod
    def from_token_ids(
        cls,
        model: nn.Module,
        corpus_ids: np.ndarray | Sequence[int],
        *,
        semantic_head: CalciteSemanticHead | None = None,
        use_surprise: bool = True,
        normalize_idf: bool = True,
        window_bytes: int = 4096,
        ingest_batch_size: int = 4,
        sem_max_chunks: int = 32,
        sem_min_chunks: int = 5,
        device: str | torch.device | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CalciteCartridge:
        t0 = time.perf_counter()
        dev = torch.device(device) if device is not None else model.tok_emb.weight.device
        ids_np = np.asarray(corpus_ids, dtype=np.int16)
        if len(ids_np) == 0:
            raise ValueError("Cannot build `CalciteCartridge` from an empty corpus.")

        win_bounds = _split_ingest_windows(ids_np, max_win_bytes=int(window_bytes))
        k3_parts: list[torch.Tensor] = []
        k4_parts: list[torch.Tensor] = []
        val_parts: list[torch.Tensor] = []
        bpos_parts: list[np.ndarray] = []
        uw_parts: list[torch.Tensor] = []
        span_bounds: list[tuple[int, int]] = []

        head_eval = semantic_head.to(dev).eval() if semantic_head is not None else None

        with torch.no_grad():
            for s in range(0, len(win_bounds), max(1, int(ingest_batch_size))):
                sub = win_bounds[s : s + max(1, int(ingest_batch_size))]
                B = len(sub)
                max_l = max(en - st for st, en in sub)
                mat = np.full((B, max_l), PAD_ID, dtype=np.int64)
                for i, (st, en) in enumerate(sub):
                    mat[i, : en - st] = ids_np[st:en]
                x = torch.from_numpy(mat).to(device=dev, dtype=torch.long)

                k3_b, k4_b, val_b, gpos_b, uw_b = _extract_chunk_features_batch(
                    model, x, need_trunk=bool(use_surprise)
                )
                for i, (st, en) in enumerate(sub):
                    w_len = en - st
                    gp_i = gpos_b[i]
                    in_win = gp_i < w_len
                    if not in_win.any():
                        continue
                    n_c = int(in_win.nonzero(as_tuple=False)[-1].item()) + 1
                    k3_parts.append(k3_b[i, :n_c].cpu())
                    k4_parts.append(k4_b[i, :n_c].cpu())
                    val_parts.append(val_b[i, :n_c].cpu())
                    gp_np = gp_i[:n_c].cpu().numpy().astype(np.int32) + int(st)
                    bpos_parts.append(gp_np)
                    if uw_b is not None:
                        uw_parts.append(uw_b[i, :n_c].cpu())

                    if head_eval is not None:
                        win_toks = ids_np[st:en]
                        gp_local = gp_i[:n_c].cpu().numpy()
                        c_start = 0
                        for ci in range(n_c):
                            pos_l = int(gp_local[ci])
                            tok_end = int(win_toks[pos_l]) if pos_l < w_len else PAD_ID
                            c_len = ci - c_start + 1
                            hit_nl = (tok_end == NEWLINE_ID) and (c_len >= sem_min_chunks)
                            hit_max = c_len >= sem_max_chunks
                            is_last = ci == (n_c - 1)
                            if hit_nl or hit_max or (is_last and c_len >= sem_min_chunks):
                                byte_st = int(st) if c_start == 0 else int(gp_np[c_start - 1]) + 1
                                byte_en = int(gp_np[ci]) + 1
                                if byte_en - byte_st >= 16:
                                    span_bounds.append((byte_st, byte_en))
                                c_start = (
                                    (ci + 1 - sem_max_chunks // 2)
                                    if (hit_max and not hit_nl and not is_last)
                                    else (ci + 1)
                                )

        sem_keys: torch.Tensor | None = None
        sem_starts_np: np.ndarray | None = None
        sem_ends_np: np.ndarray | None = None
        if head_eval is not None and span_bounds:
            use_amp = (model.tok_emb.weight.dtype == torch.bfloat16) and (dev.type == "cuda")
            sem_embs: list[torch.Tensor] = []
            sem_bs = 64 if dev.type == "cuda" else 16
            max_span_bytes = 256
            with torch.no_grad():
                for s in range(0, len(span_bounds), sem_bs):
                    sub_sp = span_bounds[s : s + sem_bs]
                    slices = [
                        np.concatenate(
                            [[EOS_ID], ids_np[st : min(en, st + max_span_bytes)].astype(np.int64)]
                        )
                        for st, en in sub_sp
                    ]
                    max_l = max(len(sl) for sl in slices)
                    mat = np.full((len(sub_sp), max_l), PAD_ID, dtype=np.int64)
                    for i, sl in enumerate(slices):
                        mat[i, : len(sl)] = sl
                    x_sp = torch.from_numpy(mat).to(device=dev, dtype=torch.long)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        e_tok = model.tok_emb(x_sp)
                        z_in, h_lex, ctx_sp = model.byte_chunker.encode_to_chunks(e_tok, x_sp)
                        h_core, _, _ = model._forward_p4b_core(
                            z_in, h_lex, x_sp, ctx_sp.gather_pos, ctx_sp.valid_chunk
                        )
                    emb = head_eval(h_core.float(), ctx_sp.valid_chunk)
                    sem_embs.append(emb.to(dtype=torch.float16).cpu())
            sem_keys = torch.cat(sem_embs, dim=0).to(device=dev, dtype=torch.float16)
            sem_starts_np = np.asarray([st for st, _ in span_bounds], dtype=np.int32)
            sem_ends_np = np.asarray([en for _, en in span_bounds], dtype=np.int32)

        k3_all = torch.cat(k3_parts, dim=0).to(device=dev, dtype=torch.float16)
        k4_all = torch.cat(k4_parts, dim=0).to(device=dev, dtype=torch.float16)
        val_all = torch.cat(val_parts, dim=0).to(device=dev, dtype=torch.bool)
        bpos_np = np.concatenate(bpos_parts, axis=0).astype(np.int32)

        idf = compute_blockwise_self_idf(
            k3_all, k4_all, cos_dup_thresh=0.90, block_rows=1024, normalize_by_log_n=normalize_idf
        )
        if use_surprise and uw_parts:
            uw_all = torch.cat(uw_parts, dim=0).to(device=dev, dtype=torch.float32).clamp(min=0.05)
            u_norm = (uw_all / uw_all.mean().clamp(min=1e-4)).clamp(0.2, 3.0)
            w_slot = idf * u_norm
        else:
            w_slot = idf
        w_slot = torch.where(val_all, w_slot, torch.zeros_like(w_slot))

        if dev.type == "cuda":
            torch.cuda.synchronize()
        meta = dict(metadata or {})
        meta.update({
            "ingest_s": round(time.perf_counter() - t0, 3),
            "use_surprise": bool(use_surprise),
            "normalize_idf": bool(normalize_idf),
        })
        return cls(
            k3_t=k3_all.T.contiguous(),
            k4_t=k4_all.T.contiguous(),
            w_slot=w_slot,
            corpus_ids=ids_np,
            bpos_np=bpos_np,
            sem_keys=sem_keys,
            sem_starts=sem_starts_np,
            sem_ends=sem_ends_np,
            metadata=meta,
        )

    @classmethod
    def from_text(
        cls,
        model: nn.Module,
        text: str,
        **kwargs: Any,
    ) -> CalciteCartridge:
        ids = encode_utf8_bytes(text)
        ids.append(EOS_ID)
        return cls.from_token_ids(model, np.asarray(ids, dtype=np.int16), **kwargs)

    @classmethod
    def from_paths(
        cls,
        model: nn.Module,
        paths: Sequence[str | Path],
        *,
        extensions: Sequence[str] = DEFAULT_TEXT_EXTENSIONS,
        max_bytes: int | None = None,
        **kwargs: Any,
    ) -> CalciteCartridge:
        ext_set = {e.lower() for e in extensions}
        files: list[Path] = []
        for raw_p in paths:
            p = Path(raw_p)
            if p.is_file():
                files.append(p)
            elif p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file() and child.suffix.lower() in ext_set:
                        files.append(child)
            else:
                raise FileNotFoundError(f"Cartridge source path not found: {p}")
        if not files:
            raise ValueError(f"No matching text files found in {[str(p) for p in paths]}.")

        parts: list[str] = []
        tot_b = 0
        loaded_files = 0
        for f in files:
            txt = f.read_text(encoding="utf-8", errors="ignore")
            block = f"\n# FILE: {f.name}\n{txt}\n"
            b_len = len(block.encode("utf-8"))
            if max_bytes is not None and tot_b + b_len > max_bytes:
                rem = max_bytes - tot_b
                if rem > 128:
                    parts.append(block.encode("utf-8")[:rem].decode("utf-8", errors="ignore"))
                    loaded_files += 1
                break
            parts.append(block)
            tot_b += b_len
            loaded_files += 1

        meta = dict(kwargs.pop("metadata", None) or {})
        meta["source_files"] = loaded_files
        return cls.from_text(model, "".join(parts), metadata=meta, **kwargs)

    def _slice_span_around(self, byte_pos: int, pre_bytes: int, post_bytes: int) -> np.ndarray:
        st = max(0, int(byte_pos) - int(pre_bytes))
        en = min(self.n_bytes, int(byte_pos) + int(post_bytes))
        return trim_utf8_span_ids(self.corpus_ids[st:en])

    @torch.no_grad()
    def retrieve_lexical(
        self,
        model: nn.Module,
        prompt_ids_list: Sequence[np.ndarray | Sequence[int]],
        *,
        top_k: int = 3,
        nms_bytes: int = 56,
        pre_bytes: int = 44,
        post_bytes: int = 52,
        cos_match_thresh: float = 0.80,
        score_tau: float = 0.75,
    ) -> tuple[list[np.ndarray], dict[str, float]]:
        t0 = time.perf_counter()
        dev = self.device
        N = self.n_chunks
        if N == 0 or not prompt_ids_list:
            return [np.array([], dtype=np.int64) for _ in prompt_ids_list], {
                "trigger_rate": 0.0,
                "max_score": 0.0,
                "recall_ms_per_q": 0.0,
            }

        mm_dtype = torch.float16 if dev.type == "cuda" else torch.float32
        k3_t = self.k3_t if self.k3_t.dtype == mm_dtype else self.k3_t.to(mm_dtype)
        k4_t = self.k4_t if self.k4_t.dtype == mm_dtype else self.k4_t.to(mm_dtype)

        prompts_np = [np.asarray(p, dtype=np.int64) for p in prompt_ids_list]
        max_q_len = max(1, max(len(p) for p in prompts_np))
        est_mq = max(8, max_q_len // 4)
        batch_size = max(1, min(32, int(20_000_000 // max(1, est_mq * N))))

        prefixes: list[np.ndarray] = []
        max_scores: list[float] = []
        n_trig = 0
        soft_floor = max(0.0, float(cos_match_thresh) - 0.10)
        inv_den = 1.0 / max(1e-4, 1.0 - soft_floor)

        for s in range(0, len(prompts_np), batch_size):
            batch_p = prompts_np[s : s + batch_size]
            B = len(batch_p)
            max_l = max(1, max(len(p) for p in batch_p))
            mat = np.full((B, max_l), PAD_ID, dtype=np.int64)
            for i, p in enumerate(batch_p):
                if len(p) > 0:
                    mat[i, : len(p)] = p
            x = torch.from_numpy(mat).to(device=dev, dtype=torch.long)

            q3, q4, q_val, _, _ = _extract_chunk_features_batch(model, x, need_trunk=False)
            q3_m = q3.to(mm_dtype)
            q4_m = q4.to(mm_dtype)
            M_q = int(q3_m.size(1))
            slot_score = torch.zeros((B, N), device=dev, dtype=torch.float32)
            n_blk = max(8192, int(24_000_000 // max(1, B * M_q)))
            q_val_f = q_val.float().unsqueeze(-1)

            for ns in range(0, N, n_blk):
                ne = min(N, ns + n_blk)
                sim = 0.5 * (
                    torch.matmul(q3_m, k3_t[:, ns:ne]) + torch.matmul(q4_m, k4_t[:, ns:ne])
                ).float()
                hit = torch.where(
                    sim >= float(cos_match_thresh),
                    (sim - soft_floor) * inv_den,
                    torch.zeros_like(sim),
                )
                hit = hit * q_val_f * self.w_slot[ns:ne].view(1, 1, ne - ns)
                slot_score[:, ns:ne] = hit.sum(dim=1)

            if N >= 7:
                win_score = (
                    F.avg_pool1d(slot_score.unsqueeze(1), kernel_size=7, stride=1, padding=3).squeeze(1)
                    * 7.0
                )
            else:
                win_score = slot_score
            rank_score = win_score + 0.1 * slot_score
            k_cand = min(64, N)
            top_v, top_i = torch.topk(rank_score, k=k_cand, dim=-1)
            top_v_np = top_v.cpu().numpy()
            top_i_np = top_i.cpu().numpy()

            for i in range(B):
                s_max = float(top_v_np[i, 0])
                max_scores.append(s_max)
                if s_max <= float(score_tau):
                    prefixes.append(np.array([], dtype=np.int64))
                    continue
                n_trig += 1
                chosen: list[int] = []
                for j in range(k_cand):
                    if float(top_v_np[i, j]) <= float(score_tau):
                        break
                    idx_i = int(top_i_np[i, j])
                    bp = int(self.bpos_np[idx_i])
                    if all(abs(bp - int(self.bpos_np[c])) >= nms_bytes for c in chosen):
                        chosen.append(idx_i)
                        if len(chosen) >= top_k:
                            break
                parts: list[np.ndarray] = []
                for slot_i in chosen:
                    sp = self._slice_span_around(int(self.bpos_np[slot_i]), pre_bytes, post_bytes)
                    if len(sp) > 0:
                        parts.append(sp)
                        parts.append(np.array([EOS_ID], dtype=np.int64))
                prefixes.append(np.concatenate(parts) if parts else np.array([], dtype=np.int64))

        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        return prefixes, {
            "trigger_rate": float(n_trig) / float(max(1, len(prompts_np))),
            "max_score": float(max(max_scores)) if max_scores else 0.0,
            "mean_max_score": float(np.mean(max_scores)) if max_scores else 0.0,
            "recall_ms_per_q": float(elapsed * 1000.0) / float(max(1, len(prompts_np))),
        }

    @torch.no_grad()
    def retrieve_semantic(
        self,
        model: nn.Module,
        semantic_head: CalciteSemanticHead,
        prompt_ids_list: Sequence[np.ndarray | Sequence[int]],
        *,
        top_k: int = 3,
        cos_tau: float = 0.50,
        batch_size: int = 32,
    ) -> tuple[list[np.ndarray], dict[str, float]]:
        if not self.has_semantic or self.sem_keys is None or not prompt_ids_list:
            return [np.array([], dtype=np.int64) for _ in prompt_ids_list], {
                "trigger_rate": 0.0,
                "max_cos": 0.0,
                "recall_ms_per_q": 0.0,
            }
        t0 = time.perf_counter()
        dev = self.device
        mm_dtype = torch.float16 if dev.type == "cuda" else torch.float32
        use_amp = (model.tok_emb.weight.dtype == torch.bfloat16) and (dev.type == "cuda")
        head_eval = semantic_head.to(dev).eval()
        prompts_np = [np.asarray(p, dtype=np.int64) for p in prompt_ids_list]

        q_embs: list[torch.Tensor] = []
        for s in range(0, len(prompts_np), batch_size):
            batch_p = prompts_np[s : s + batch_size]
            max_l = max(1, max(len(p) for p in batch_p))
            mat = np.full((len(batch_p), max_l), PAD_ID, dtype=np.int64)
            for i, p in enumerate(batch_p):
                if len(p) > 0:
                    mat[i, : len(p)] = p
            x = torch.from_numpy(mat).to(device=dev, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                e_tok = model.tok_emb(x)
                z_in, h_lex, ctx = model.byte_chunker.encode_to_chunks(e_tok, x)
                h_core, _, _ = model._forward_p4b_core(
                    z_in, h_lex, x, ctx.gather_pos, ctx.valid_chunk
                )
            q_embs.append(head_eval(h_core.float(), ctx.valid_chunk).to(mm_dtype))

        Q = torch.cat(q_embs, dim=0)
        K_sem = self.sem_keys if self.sem_keys.dtype == mm_dtype else self.sem_keys.to(mm_dtype)
        sims = torch.matmul(Q, K_sem.T).float()
        k_c = min(max(top_k * 3, 1), int(K_sem.size(0)))
        top_v, top_i = torch.topk(sims, k=k_c, dim=-1)
        top_v_np = top_v.cpu().numpy()
        top_i_np = top_i.cpu().numpy()

        prefixes: list[np.ndarray] = []
        max_cos: list[float] = []
        n_trig = 0
        for i in range(len(prompts_np)):
            mx = float(top_v_np[i, 0])
            max_cos.append(mx)
            if mx <= float(cos_tau):
                prefixes.append(np.array([], dtype=np.int64))
                continue
            n_trig += 1
            chosen: list[int] = []
            for j in range(k_c):
                if float(top_v_np[i, j]) <= float(cos_tau):
                    break
                si = int(top_i_np[i, j])
                st_b = int(self.sem_starts[si])
                if all(abs(st_b - int(self.sem_starts[c])) >= 48 for c in chosen):
                    chosen.append(si)
                    if len(chosen) >= top_k:
                        break
            parts: list[np.ndarray] = []
            for si in chosen:
                sp = trim_utf8_span_ids(
                    self.corpus_ids[int(self.sem_starts[si]) : int(self.sem_ends[si])]
                )
                if len(sp) > 0:
                    parts.append(sp)
                    parts.append(np.array([EOS_ID], dtype=np.int64))
            prefixes.append(np.concatenate(parts) if parts else np.array([], dtype=np.int64))

        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        return prefixes, {
            "trigger_rate": float(n_trig) / float(max(1, len(prompts_np))),
            "max_cos": float(max(max_cos)) if max_cos else 0.0,
            "recall_ms_per_q": float(elapsed * 1000.0) / float(max(1, len(prompts_np))),
        }

    @torch.no_grad()
    def retrieve_text(
        self,
        model: nn.Module,
        prompt: str,
        *,
        semantic_head: CalciteSemanticHead | None = None,
        top_k: int = 3,
        lex_tau: float = 0.75,
        sem_tau: float = 0.50,
    ) -> tuple[str, dict[str, Any]]:
        """Retrieves matching episodic spans for a single UTF-8 prompt string."""
        q_ids = np.asarray([EOS_ID, *encode_utf8_bytes(prompt)], dtype=np.int64)
        lex_p, lex_s = self.retrieve_lexical(model, [q_ids], top_k=top_k, score_tau=lex_tau)
        if len(lex_p[0]) > 0:
            return decode_utf8_bytes(lex_p[0].tolist()), {
                "triggered": True,
                "mode": "lexical",
                "score": round(float(lex_s["max_score"]), 4),
                "recall_ms": round(float(lex_s["recall_ms_per_q"]), 3),
                "prefix_bytes": int(len(lex_p[0])),
            }
        if semantic_head is not None and self.has_semantic:
            sem_p, sem_s = self.retrieve_semantic(
                model, semantic_head, [q_ids], top_k=top_k, cos_tau=sem_tau
            )
            if len(sem_p[0]) > 0:
                return decode_utf8_bytes(sem_p[0].tolist()), {
                    "triggered": True,
                    "mode": "semantic",
                    "score": round(float(sem_s["max_cos"]), 4),
                    "recall_ms": round(float(lex_s["recall_ms_per_q"] + sem_s["recall_ms_per_q"]), 3),
                    "prefix_bytes": int(len(sem_p[0])),
                }
        return "", {
            "triggered": False,
            "mode": "none",
            "score": round(float(lex_s["max_score"]), 4),
            "recall_ms": round(float(lex_s["recall_ms_per_q"]), 3),
            "prefix_bytes": 0,
        }

    def save(self, path: str | Path) -> Path:
        payload: dict[str, Any] = {
            "format_version": self.FORMAT_VERSION,
            "k3_t": self.k3_t.detach().to(device="cpu", dtype=torch.float16),
            "k4_t": self.k4_t.detach().to(device="cpu", dtype=torch.float16),
            "w_slot": self.w_slot.detach().to(device="cpu", dtype=torch.float32),
            "corpus_ids": torch.from_numpy(self.corpus_ids.copy()),
            "bpos": torch.from_numpy(self.bpos_np.copy()),
            "metadata": dict(self.metadata),
        }
        if self.has_semantic and self.sem_keys is not None:
            payload["sem_keys"] = self.sem_keys.detach().to(device="cpu", dtype=torch.float16)
            payload["sem_starts"] = torch.from_numpy(self.sem_starts.copy())
            payload["sem_ends"] = torch.from_numpy(self.sem_ends.copy())
        out_path = Path(path)
        save_pt_atomic(out_path, payload)
        return out_path

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> CalciteCartridge:
        p = Path(path)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ver = int(ck.get("format_version", 0))
        if ver != cls.FORMAT_VERSION:
            raise ValueError(f"Unsupported cartridge format_version={ver} in {p}.")
        dev = torch.device(device)
        sem_keys = ck.get("sem_keys")
        sem_starts = ck.get("sem_starts")
        sem_ends = ck.get("sem_ends")
        return cls(
            k3_t=ck["k3_t"].to(dev),
            k4_t=ck["k4_t"].to(dev),
            w_slot=ck["w_slot"].to(dev),
            corpus_ids=ck["corpus_ids"].numpy(),
            bpos_np=ck["bpos"].numpy(),
            sem_keys=sem_keys.to(dev) if sem_keys is not None else None,
            sem_starts=sem_starts.numpy() if sem_starts is not None else None,
            sem_ends=sem_ends.numpy() if sem_ends is not None else None,
            metadata=dict(ck.get("metadata") or {}),
        )
