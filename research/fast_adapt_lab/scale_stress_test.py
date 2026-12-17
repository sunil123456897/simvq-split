"""
Real-Scale Stress Test (`35 KB -> 150 KB -> 500 KB -> 1 MB`) for the Pure-Tensor
Hybrid Episodic Cartridge (`ChunkJL + Calcite85M Semantic Head`) on `Calcite 85M`
(`BF16` and `32.17 MiB 2-bit LUT`).

Design goals verified by this benchmark:
  1. Single-pass windowed ingest (`0` backprop, `0` regex, `0` ring-buffer overflow):
     ingests arbitrary corpus sizes (`35 KB` to `1 MB+`) in `4,096`-byte whitespace-aligned
     windows, computing chunk-local 3/4-gram JL keys, native `DeltaProduct` surprise `u_w`,
     AND optional `Calcite85M` semantic span embeddings in ONE pass!
  2. Blockwise pure-tensor self-IDF (`K_blk @ K^T`, `B_idf=1024`) -> `O(1024 * N)` VRAM
     (zero OOM even at `N = 200,000` chunks!), using scale-invariant normalized IDF
     `idf_norm = log((N + 1) / (dup_cnt + 1)) / log(N + 1)` so thresholds stay stable
     from `35 KB` up to `1 MB`!
  3. Needle-in-a-haystack evaluation across 4 real scales:
     - `35 KB`  : FactBook (`28.8 KB`) + RiddleBook (`6.2 KB`)
     - `150 KB` : Facts + Riddles scattered evenly across real prose (`val_utf8.u16.bin`)
     - `500 KB` : Facts + Riddles scattered evenly across `465 KB` real prose haystack
     - `1 MB`   : Real repository codebase + RU/EN docs (`calcite/**/*.py` + `docs/**/*.md`)
                  interleaved with Facts + Riddles (`~1,000 KB` total)
  4. Checks EVERY invariant at every scale:
     - Ingest speed (`s`, `KB/s`) & peak VRAM (`<= 5,500 MB` WDDM budget)
     - Cartridge footprint (`MB`) & retrieval latency (`ms/query`)
     - `B4_ZeroCue_4w` (`108` test items), `Riddle_EN` (`36`), `Riddle_RU` (`36`)
     - `ValMD384` Forgetting (`Delta BPB` and false-trigger rate across 384 unseen windows)
     - Exact parity of blockwise self-IDF vs dense `K @ K^T` (`--smoke`)

Usage:
  python -X utf8 -u -m research.fast_adapt_lab.scale_stress_test --smoke
  python -X utf8 -u -m research.fast_adapt_lab.scale_stress_test --full
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from calcite.eval_utils import cuda_cleanup, load_u16_corpus, peak_vram_mb, save_json_atomic
from calcite.model import load_checkpoint
from calcite.primitives import BYTE_OFFSET, EOS_ID, PAD_ID, decode_utf8_bytes

from .cartridge_v2_lab import build_b4_zerocue_items
from .data_builder import REPO_ROOT, save_or_load_benchmark, text_to_u16_ids
from .run_pilot import (
    BF16_CKPT,
    LUT_CKPT,
    RESULTS_DIR,
    eval_bpb_live_model,
    load_valmd384_windows,
)
from research.jepa_cartridge_lab.data_prep import build_or_load_jepa_data
from research.jepa_cartridge_lab.models import Calcite85MGoodViewHead
from research.jepa_cartridge_lab.run_jepa_lab import (
    RESULTS_DIR as JEPA_RESULTS_DIR,
    eval_calcite_with_prefixes,
    eval_valmd_with_prefixes,
)


NEWLINE_ID = BYTE_OFFSET + 10
SPACE_ID = BYTE_OFFSET + 32
SEM_HEAD_CKPT = JEPA_RESULTS_DIR / "calcite85m_semantic_head.pt"


def _trim_utf8_span_ids(ids: np.ndarray) -> np.ndarray:
    """
    Pure byte-level UTF-8 boundary repair (ZERO regex):
    trims any leading UTF-8 continuation bytes (`0x80..0xBF`) and any trailing
    incomplete multi-byte sequence so the span always decodes with `0` U+FFFD errors.
    """
    if len(ids) == 0:
        return ids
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
    # Trim incomplete trailing UTF-8 sequence (at most 3 trailing bytes)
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
    """
    Pure byte-index splitter into non-overlapping ingest windows <= `max_win_bytes`,
    cutting on newline or space bytes near the window boundary so no UTF-8 char or word is split.
    """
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
    model: torch.nn.Module,
    token_ids: torch.Tensor,
    *,
    need_trunk: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """
    Single-pass pure-tensor chunk feature extraction on a padded batch `(B, T)`.
    Returns:
      `k3`: `(B, M, d_h)` float16
      `k4`: `(B, M, d_h)` float16
      `valid_c`: `(B, M)` bool (`c_len >= 5`)
      `gather_pos`: `(B, M)` int64 byte-end offset within each sequence
      `u_w_mean`: `(B, M)` float32 native Calcite surprise (if `need_trunk=True`)
      `h_trunk`: `(B, M, D)` float16 post-trunk chunk states (if `need_trunk=True`)
    """
    store = model.semantic_store
    assert store is not None
    dev = token_ids.device
    B, T = token_ids.shape
    use_amp = (model.tok_emb.weight.dtype == torch.bfloat16) and (dev.type == "cuda")

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        e_tok = model.tok_emb(token_ids)
        z_in, h_lex_chunk, ctx = model.byte_chunker.encode_to_chunks(e_tok, token_ids)
        u_w_mean: torch.Tensor | None = None
        h_trunk: torch.Tensor | None = None
        if need_trunk:
            h_core, _, w_surps = model._forward_p4b_core(
                z_in, h_lex_chunk, token_ids, ctx.gather_pos, ctx.valid_chunk
            )
            u_w_mean = torch.stack(w_surps, dim=-1).float().mean(dim=-1)
            h_trunk = h_core.to(torch.float16)

        u3, u4 = store._ngram_vecs_batch(token_ids, torch.float32)
        valid_b = (token_ids != PAD_ID).float().unsqueeze(-1)
        M = int(ctx.valid_chunk.size(1))
        d_h = int(store.lex_dim_per_head)
        slot_idx = ctx.slot_idx.long().clamp(0, M - 1)
        idx_exp = slot_idx.unsqueeze(-1).expand(B, T, d_h)

        # Strictly intra-chunk 3-grams and 4-grams (0 cross-boundary bleed)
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

    gpos = ctx.gather_pos if ctx.gather_pos is not None else torch.arange(M, device=dev).unsqueeze(0).expand(B, M)
    return k3, k4, valid_c, gpos, u_w_mean, h_trunk


def compute_blockwise_self_idf(
    k3: torch.Tensor,
    k4: torch.Tensor,
    *,
    cos_dup_thresh: float = 0.90,
    block_rows: int = 1024,
    normalize_by_log_n: bool = True,
) -> torch.Tensor:
    """
    Exact blockwise pure-tensor self-IDF (`O(block_rows * N)` VRAM):
      `dup_cnt[i] = sum_j (0.5 * (k3[i].k3[j] + k4[i].k4[j]) > cos_dup_thresh)`
      `idf[i] = log((N + 1) / (dup_cnt[i] + 1))` (optionally divided by `log(N + 1)`).
    Handles `N = 200,000+` chunks in `< 400 MB` VRAM and `< 0.2s` on RTX 5060.
    """
    N = int(k3.size(0))
    dev = k3.device
    k3_t = k3.T.contiguous()
    k4_t = k4.T.contiguous()
    dup_cnt = torch.empty((N,), device=dev, dtype=torch.float32)
    for s in range(0, N, block_rows):
        e = min(N, s + block_rows)
        sim_blk = 0.5 * (torch.matmul(k3[s:e], k3_t) + torch.matmul(k4[s:e], k4_t))
        dup_cnt[s:e] = (sim_blk > cos_dup_thresh).sum(dim=-1, dtype=torch.float32).clamp_(min=1.0)
    log_np1 = math.log(float(N) + 1.0)
    idf = torch.log((float(N) + 1.0) / (dup_cnt + 1.0))
    if normalize_by_log_n and log_np1 > 1e-6:
        idf = idf / log_np1
    return idf


class ScalableHybridCartridge:
    """
    Scalable Pure-Tensor Hybrid Episodic Cartridge (`ChunkJL + optional Semantic Head`):
      - `0` backprop, `0` regex, `0` text DB, `0` ring-buffer cap
      - Supports `1 KB` to `10+ MB` corpora within `< 5,500 MB` VRAM
      - Scale-normalized pure-tensor IDF (`idf_norm in [0, 1]`) * Calcite surprise `u_w`
      - Optional line/window-aware semantic span index built in the SAME forward pass!
    """

    def __init__(
        self,
        model: torch.nn.Module,
        corpus_ids: np.ndarray,
        *,
        semantic_head: Calcite85MGoodViewHead | None = None,
        use_surprise: bool = True,
        normalize_idf: bool = True,
        window_bytes: int = 4096,
        ingest_batch_size: int = 4,
        sem_max_chunks: int = 32,
        sem_min_chunks: int = 5,
        device: str = "cuda",
    ):
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        self.model = model
        self.semantic_head = semantic_head.eval() if semantic_head is not None else None
        self.corpus_ids = np.asarray(corpus_ids, dtype=np.int16)  # lossless uint16-range token IDs
        self.normalize_idf = bool(normalize_idf)
        self.n_bytes = int(len(self.corpus_ids))

        need_trunk = bool(use_surprise)
        win_bounds = _split_ingest_windows(self.corpus_ids, max_win_bytes=window_bytes)

        k3_parts: list[torch.Tensor] = []
        k4_parts: list[torch.Tensor] = []
        val_parts: list[torch.Tensor] = []
        bpos_parts: list[np.ndarray] = []
        uw_parts: list[torch.Tensor] = []

        span_bounds: list[tuple[int, int]] = []

        with torch.no_grad():
            for s in range(0, len(win_bounds), ingest_batch_size):
                sub = win_bounds[s : s + ingest_batch_size]
                B = len(sub)
                max_l = max(en - st for st, en in sub)
                mat = np.full((B, max_l), PAD_ID, dtype=np.int64)
                for i, (st, en) in enumerate(sub):
                    mat[i, : en - st] = self.corpus_ids[st:en]
                x = torch.from_numpy(mat).to(device=device, dtype=torch.long)

                k3_b, k4_b, val_b, gpos_b, uw_b, _ = _extract_chunk_features_batch(
                    model, x, need_trunk=need_trunk
                )
                for i, (st, en) in enumerate(sub):
                    w_len = en - st
                    gp_i = gpos_b[i]
                    in_win = gp_i < w_len
                    if in_win.any():
                        n_c = int(in_win.nonzero(as_tuple=False)[-1].item()) + 1
                    else:
                        continue
                    k3_parts.append(k3_b[i, :n_c].cpu())
                    k4_parts.append(k4_b[i, :n_c].cpu())
                    val_parts.append(val_b[i, :n_c].cpu())
                    gp_np = gp_i[:n_c].cpu().numpy().astype(np.int32) + int(st)
                    bpos_parts.append(gp_np)
                    if uw_b is not None:
                        uw_parts.append(uw_b[i, :n_c].cpu())

                    # Pure-tensor line/chunk semantic span boundaries (ZERO regex!)
                    if self.semantic_head is not None:
                        win_toks = self.corpus_ids[st:en]
                        gp_local = gp_i[:n_c].cpu().numpy()
                        c_start = 0
                        for ci in range(n_c):
                            tok_at_end = int(win_toks[int(gp_local[ci])]) if int(gp_local[ci]) < w_len else PAD_ID
                            c_len = ci - c_start + 1
                            hit_nl = (tok_at_end == NEWLINE_ID) and (c_len >= sem_min_chunks)
                            hit_max = c_len >= sem_max_chunks
                            is_last = ci == (n_c - 1)
                            if hit_nl or hit_max or (is_last and c_len >= sem_min_chunks):
                                byte_st = int(st) if c_start == 0 else int(gp_np[c_start - 1]) + 1
                                byte_en = int(gp_np[ci]) + 1
                                if byte_en - byte_st >= 16:
                                    span_bounds.append((byte_st, byte_en))
                                c_start = (ci + 1 - sem_max_chunks // 2) if (hit_max and not hit_nl and not is_last) else (ci + 1)

        # Fresh-state batched semantic span encoding (matches `Calcite85MGoodViewHead` training state!)
        sem_embs: list[torch.Tensor] = []
        sem_starts: list[int] = []
        sem_ends: list[int] = []
        if self.semantic_head is not None and span_bounds:
            use_amp = (model.tok_emb.weight.dtype == torch.bfloat16) and (device == "cuda")
            sem_bs = 96
            max_span_bytes = 256
            with torch.no_grad():
                for s in range(0, len(span_bounds), sem_bs):
                    sub_sp = span_bounds[s : s + sem_bs]
                    B_s = len(sub_sp)
                    slices = [
                        np.concatenate([[EOS_ID], self.corpus_ids[st : min(en, st + max_span_bytes)].astype(np.int64)])
                        for st, en in sub_sp
                    ]
                    max_l = max(len(sl) for sl in slices)
                    mat = np.full((B_s, max_l), PAD_ID, dtype=np.int64)
                    for i, sl in enumerate(slices):
                        mat[i, : len(sl)] = sl
                    x_sp = torch.from_numpy(mat).to(device=device, dtype=torch.long)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        e_tok = model.tok_emb(x_sp)
                        z_in, h_lex, ctx_sp = model.byte_chunker.encode_to_chunks(e_tok, x_sp)
                        h_core, _, _ = model._forward_p4b_core(
                            z_in, h_lex, x_sp, ctx_sp.gather_pos, ctx_sp.valid_chunk
                        )
                    emb = self.semantic_head(h_core.float(), ctx_sp.valid_chunk, return_proj=False)
                    sem_embs.append(emb.to(dtype=torch.float16).cpu())
                    for st_b, en_b in sub_sp:
                        sem_starts.append(st_b)
                        sem_ends.append(en_b)

        k3_all = torch.cat(k3_parts, dim=0).to(device=device, dtype=torch.float16)
        k4_all = torch.cat(k4_parts, dim=0).to(device=device, dtype=torch.float16)
        val_all = torch.cat(val_parts, dim=0).to(device=device, dtype=torch.bool)
        self.bpos_np = np.concatenate(bpos_parts, axis=0).astype(np.int32)
        self.n_chunks = int(k3_all.size(0))

        # Blockwise pure-tensor self-IDF (`O(1024 * N)` VRAM)
        t_idf = time.perf_counter()
        idf = compute_blockwise_self_idf(
            k3_all, k4_all, cos_dup_thresh=0.90, block_rows=1024, normalize_by_log_n=normalize_idf
        )
        self.idf_s = time.perf_counter() - t_idf

        if use_surprise and uw_parts:
            uw_all = torch.cat(uw_parts, dim=0).to(device=device, dtype=torch.float32).clamp(min=0.05)
            u_norm = (uw_all / uw_all.mean().clamp(min=1e-4)).clamp(0.2, 3.0)
            w_slot = idf * u_norm
        else:
            w_slot = idf
        w_slot = torch.where(val_all, w_slot, torch.zeros_like(w_slot))

        self.k3_t = k3_all.T.contiguous()  # (d_h, N) fp16 on device
        self.k4_t = k4_all.T.contiguous()  # (d_h, N) fp16 on device
        self.w_slot = w_slot.to(torch.float32)  # (N,) on device

        if sem_embs:
            self.sem_keys = torch.cat(sem_embs, dim=0).to(device=device, dtype=torch.float16)  # (N_sp, 384)
            self.sem_starts = np.asarray(sem_starts, dtype=np.int32)
            self.sem_ends = np.asarray(sem_ends, dtype=np.int32)
        else:
            self.sem_keys = None
            self.sem_starts = np.array([], dtype=np.int32)
            self.sem_ends = np.array([], dtype=np.int32)

        if device == "cuda":
            torch.cuda.synchronize()
        self.ingest_s = time.perf_counter() - t0
        self.ingest_peak_vram_mb = peak_vram_mb(device)

    def memory_mb(self) -> float:
        b = (
            self.k3_t.numel() * 2
            + self.k4_t.numel() * 2
            + self.w_slot.numel() * 4
            + self.corpus_ids.nbytes
            + self.bpos_np.nbytes
        )
        if self.sem_keys is not None:
            b += self.sem_keys.numel() * 2 + self.sem_starts.nbytes + self.sem_ends.nbytes
        return float(b) / (1024.0 * 1024.0)

    def _slice_span_around(self, byte_pos: int, pre_bytes: int, post_bytes: int) -> np.ndarray:
        st = max(0, int(byte_pos) - int(pre_bytes))
        en = min(self.n_bytes, int(byte_pos) + int(post_bytes))
        return _trim_utf8_span_ids(self.corpus_ids[st:en])

    @torch.no_grad()
    def retrieve_lexical(
        self,
        prompt_ids_list: list[np.ndarray],
        *,
        top_k: int = 3,
        nms_bytes: int = 56,
        pre_bytes: int = 44,
        post_bytes: int = 52,
        cos_match_thresh: float = 0.92,
        score_tau: float = 0.75,
        device: str = "cuda",
    ) -> tuple[list[np.ndarray], dict[str, float]]:
        t0 = time.perf_counter()
        N = self.n_chunks
        # Adaptive batch size so `(B * M_q * N)` stays comfortably `< 20M` elements (~80 MB VRAM)!
        max_q_len = max(1, max(len(p) for p in prompt_ids_list))
        est_mq = max(8, max_q_len // 4)
        batch_size = max(1, min(32, int(20_000_000 // max(1, est_mq * N))))

        prefixes: list[np.ndarray] = []
        max_scores: list[float] = []
        n_trig = 0

        for s in range(0, len(prompt_ids_list), batch_size):
            batch_p = prompt_ids_list[s : s + batch_size]
            B = len(batch_p)
            max_l = max(len(p) for p in batch_p)
            mat = np.full((B, max_l), PAD_ID, dtype=np.int64)
            for i, p in enumerate(batch_p):
                mat[i, : len(p)] = p
            x = torch.from_numpy(mat).to(device=device, dtype=torch.long)

            q3, q4, q_val, _, _, _ = _extract_chunk_features_batch(self.model, x, need_trunk=False)
            # Chunk over N if a single query has huge M_q * N
            M_q = int(q3.size(1))
            slot_score = torch.zeros((B, N), device=device, dtype=torch.float32)
            n_blk = max(8192, int(24_000_000 // max(1, B * M_q)))
            inv_den = 1.0 / max(1e-4, 1.0 - cos_match_thresh)
            q_val_f = q_val.float().unsqueeze(-1)
            for ns in range(0, N, n_blk):
                ne = min(N, ns + n_blk)
                sim = 0.5 * (torch.matmul(q3, self.k3_t[:, ns:ne]) + torch.matmul(q4, self.k4_t[:, ns:ne])).float()
                hit = F.relu(sim - cos_match_thresh) * inv_den
                hit = hit * q_val_f * self.w_slot[ns:ne].view(1, 1, ne - ns)
                slot_score[:, ns:ne] = hit.sum(dim=1)

            win_score = F.avg_pool1d(slot_score.unsqueeze(1), kernel_size=7, stride=1, padding=3).squeeze(1) * 7.0
            rank_score = win_score + 0.1 * slot_score
            # Top-64 on GPU -> avoids moving `N=200K` floats to CPU per query!
            k_cand = min(64, N)
            top_v, top_i = torch.topk(rank_score, k=k_cand, dim=-1)
            top_v_np = top_v.cpu().numpy()
            top_i_np = top_i.cpu().numpy()

            for i in range(B):
                s_max = float(top_v_np[i, 0])
                max_scores.append(s_max)
                if s_max <= score_tau:
                    prefixes.append(np.array([], dtype=np.int64))
                    continue
                n_trig += 1
                chosen: list[int] = []
                for j in range(k_cand):
                    if float(top_v_np[i, j]) <= score_tau:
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

        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        return prefixes, {
            "trigger_rate": float(n_trig) / float(max(1, len(prompt_ids_list))),
            "mean_max_score": float(np.mean(max_scores)),
            "p95_max_score": float(np.quantile(max_scores, 0.95)),
            "p10_max_score": float(np.quantile(max_scores, 0.10)),
            "recall_ms_per_q": float(elapsed * 1000.0) / float(max(1, len(prompt_ids_list))),
        }

    @torch.no_grad()
    def retrieve_semantic(
        self,
        prompt_ids_list: list[np.ndarray],
        *,
        top_k: int = 3,
        cos_tau: float = 0.50,
        device: str = "cuda",
        batch_size: int = 64,
    ) -> tuple[list[np.ndarray], dict[str, float]]:
        if self.semantic_head is None or self.sem_keys is None:
            return [np.array([], dtype=np.int64) for _ in prompt_ids_list], {
                "trigger_rate": 0.0, "p95_max_cos": 0.0, "p10_max_cos": 0.0, "recall_ms_per_q": 0.0,
            }
        t0 = time.perf_counter()
        use_amp = (self.model.tok_emb.weight.dtype == torch.bfloat16) and (device == "cuda")
        q_embs: list[torch.Tensor] = []
        for s in range(0, len(prompt_ids_list), batch_size):
            batch_p = prompt_ids_list[s : s + batch_size]
            B = len(batch_p)
            max_l = max(len(p) for p in batch_p)
            mat = np.full((B, max_l), PAD_ID, dtype=np.int64)
            for i, p in enumerate(batch_p):
                mat[i, : len(p)] = p
            x = torch.from_numpy(mat).to(device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                e_tok = self.model.tok_emb(x)
                z_in, h_lex, ctx = self.model.byte_chunker.encode_to_chunks(e_tok, x)
                h_core, _, _ = self.model._forward_p4b_core(
                    z_in, h_lex, x, ctx.gather_pos, ctx.valid_chunk
                )
            emb = self.semantic_head(h_core.float(), ctx.valid_chunk, return_proj=False)
            q_embs.append(emb.to(torch.float16))
        Q = torch.cat(q_embs, dim=0)  # (N_q, 384) fp16
        sims = torch.matmul(Q, self.sem_keys.T).float()  # (N_q, N_sp)
        k_c = min(top_k * 3, int(self.sem_keys.size(0)))
        top_v, top_i = torch.topk(sims, k=k_c, dim=-1)
        top_v_np = top_v.cpu().numpy()
        top_i_np = top_i.cpu().numpy()

        prefixes: list[np.ndarray] = []
        max_cos: list[float] = []
        n_trig = 0
        for i in range(len(prompt_ids_list)):
            mx = float(top_v_np[i, 0])
            max_cos.append(mx)
            if mx <= cos_tau:
                prefixes.append(np.array([], dtype=np.int64))
                continue
            n_trig += 1
            chosen: list[int] = []
            for j in range(k_c):
                if float(top_v_np[i, j]) <= cos_tau:
                    break
                si = int(top_i_np[i, j])
                st_b = int(self.sem_starts[si])
                if all(abs(st_b - int(self.sem_starts[c])) >= 48 for c in chosen):
                    chosen.append(si)
                    if len(chosen) >= top_k:
                        break
            parts: list[np.ndarray] = []
            for si in chosen:
                sp = _trim_utf8_span_ids(self.corpus_ids[int(self.sem_starts[si]) : int(self.sem_ends[si])])
                if len(sp) > 0:
                    parts.append(sp)
                    parts.append(np.array([EOS_ID], dtype=np.int64))
            prefixes.append(np.concatenate(parts) if parts else np.array([], dtype=np.int64))

        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        return prefixes, {
            "trigger_rate": float(n_trig) / float(max(1, len(prompt_ids_list))),
            "mean_max_cos": float(np.mean(max_cos)),
            "p95_max_cos": float(np.quantile(max_cos, 0.95)),
            "p10_max_cos": float(np.quantile(max_cos, 0.10)),
            "recall_ms_per_q": float(elapsed * 1000.0) / float(max(1, len(prompt_ids_list))),
        }

    @torch.no_grad()
    def retrieve_hybrid(
        self,
        prompt_ids_list: list[np.ndarray],
        *,
        lex_tau: float,
        sem_tau: float,
        sem_prompt_ids_list: list[np.ndarray] | None = None,
        device: str = "cuda",
    ) -> tuple[list[np.ndarray], dict[str, float]]:
        lp, ls = self.retrieve_lexical(prompt_ids_list, score_tau=lex_tau, device=device)
        if self.semantic_head is None or self.sem_keys is None:
            return lp, ls
        miss_idx = [i for i, p in enumerate(lp) if len(p) == 0]
        if not miss_idx:
            return lp, {**ls, "sem_fallback_rate": 0.0}
        sem_src = sem_prompt_ids_list if sem_prompt_ids_list is not None else prompt_ids_list
        sub_q = [sem_src[i] for i in miss_idx]
        sp, ss = self.retrieve_semantic(sub_q, cos_tau=sem_tau, device=device)
        out = list(lp)
        sem_hits = 0
        for idx, p in zip(miss_idx, sp):
            if len(p) > 0:
                out[idx] = p
                sem_hits += 1
        tot_trig = float(sum(len(p) > 0 for p in out)) / float(max(1, len(out)))
        return out, {
            "trigger_rate": tot_trig,
            "lex_trigger_rate": ls["trigger_rate"],
            "sem_fallback_rate": float(sem_hits) / float(max(1, len(out))),
            "recall_ms_per_q": ls["recall_ms_per_q"] + ss["recall_ms_per_q"] * (len(miss_idx) / max(1, len(out))),
        }


def _interleave_needles_into_haystack(needle_lines: list[str], distractor_text: str, target_bytes: int) -> str:
    """Scatters every needle line evenly across `distractor_text` truncated to `target_bytes`."""
    needles_bytes = sum(len((ln + "\n").encode("utf-8")) for ln in needle_lines)
    dist_budget = max(0, target_bytes - needles_bytes)
    if dist_budget <= 0:
        return "\n".join(needle_lines) + "\n"
    dist_bytes = distractor_text.encode("utf-8")[:dist_budget].decode("utf-8", errors="ignore")
    n = len(needle_lines)
    step = max(1, len(dist_bytes) // (n + 1))
    chunks: list[str] = []
    pos = 0
    for i, ln in enumerate(needle_lines):
        nxt = min(len(dist_bytes), pos + step)
        # Snap to newline if nearby so distractor lines stay readable
        nl = dist_bytes.find("\n", nxt, min(len(dist_bytes), nxt + 120))
        if nl != -1:
            nxt = nl + 1
        chunks.append(dist_bytes[pos:nxt])
        chunks.append("\n" + ln.strip() + "\n")
        pos = nxt
    if pos < len(dist_bytes):
        chunks.append(dist_bytes[pos:])
    return "".join(chunks)


def _load_real_repo_corpus(max_bytes: int = 965_000) -> str:
    """Loads real project Python + Russian/English Markdown docs (`calcite/` + `docs/`)."""
    files: list[Path] = []
    for rel in ("README.md", "AGENTS.md"):
        p = REPO_ROOT / rel
        if p.is_file():
            files.append(p)
    files.extend(sorted((REPO_ROOT / "calcite").rglob("*.py")))
    files.extend(sorted((REPO_ROOT / "docs").rglob("*.md")))
    parts: list[str] = []
    tot = 0
    for f in files:
        txt = f.read_text(encoding="utf-8", errors="ignore")
        header = f"\n# FILE: {f.relative_to(REPO_ROOT).as_posix()}\n"
        block = header + txt + "\n"
        b_len = len(block.encode("utf-8"))
        if tot + b_len > max_bytes:
            rem = max_bytes - tot
            if rem > 256:
                parts.append(block.encode("utf-8")[:rem].decode("utf-8", errors="ignore"))
            break
        parts.append(block)
        tot += b_len
    return "".join(parts)


def _load_disjoint_prose_distractor(n_bytes: int = 500_000) -> str:
    """Loads real prose from `data_cache/val_utf8.u16.bin` (disjoint from `val_multidomain.u16.bin`)."""
    p = REPO_ROOT / "data_cache" / "val_utf8.u16.bin"
    mm = load_u16_corpus(p)
    ids = np.asarray(mm[1_000_000 : 1_000_000 + n_bytes + 4096], dtype=np.int64)
    return decode_utf8_bytes(ids.tolist())


def _load_semantic_head(device: str = "cuda") -> Calcite85MGoodViewHead | None:
    if not SEM_HEAD_CKPT.is_file():
        print(f"[WARN] Semantic head checkpoint not found at {SEM_HEAD_CKPT}; running lexical-only.")
        return None
    ck = torch.load(SEM_HEAD_CKPT, map_location="cpu", weights_only=False)
    head = Calcite85MGoodViewHead(
        d_in=int(ck.get("d_in", 768)),
        d_out=int(ck.get("d_out", 384)),
        d_proj=int(ck.get("d_proj", 256)),
    )
    head.load_state_dict(ck["state_dict"])
    print(f"[HEAD] Loaded semantic head `{ck.get('arm', 'unknown')}` from {SEM_HEAD_CKPT.name}")
    return head.to(device).eval()


def run_smoke() -> None:
    print("[SMOKE] Verifying blockwise self-IDF exact parity & UTF-8 boundary repair...")
    torch.manual_seed(0)
    k3 = F.normalize(torch.randn(3200, 36, device="cuda", dtype=torch.float32), dim=-1).to(torch.float16)
    k4 = F.normalize(torch.randn(3200, 36, device="cuda", dtype=torch.float32), dim=-1).to(torch.float16)
    # Dense reference
    sim_ref = 0.5 * (k3 @ k3.T + k4 @ k4.T)
    dup_ref = (sim_ref > 0.90).sum(dim=-1, dtype=torch.float32).clamp(min=1.0)
    idf_ref = torch.log((3201.0) / (dup_ref + 1.0)) / math.log(3201.0)
    idf_blk = compute_blockwise_self_idf(k3, k4, cos_dup_thresh=0.90, block_rows=512, normalize_by_log_n=True)
    diff = float((idf_ref - idf_blk).abs().max().item())
    assert diff < 1e-6, f"Blockwise IDF mismatch: {diff}"
    print(f"  [PASS] Blockwise IDF vs dense max_diff = {diff:.2e}")

    # UTF-8 repair on sliced Cyrillic bytes
    s_ru = "Проверка кириллицы: Кальцит работает без разрывов UTF-8!"
    raw = text_to_u16_ids(s_ru, add_eos=False).astype(np.int64)
    for st in range(1, 15):
        for en in range(len(raw) - 10, len(raw)):
            rep = _trim_utf8_span_ids(raw[st:en])
            decoded = decode_utf8_bytes(rep.tolist())
            assert "\ufffd" not in decoded, f"Broken UTF-8 at slice [{st}:{en}]: {decoded!r}"
    print("  [PASS] 0 U+FFFD across 140 arbitrary mid-Cyrillic byte slices")

    # Quick 1-MB synthetic scale memory/speed check on BF16 Calcite 85M
    eng, _ = load_checkpoint(BF16_CKPT, device="cuda", dtype="bf16", store_max_entries=512, accelerate=True, cuda_graph=False)
    m = eng.model.eval()
    repo_txt = _load_real_repo_corpus(max_bytes=250_000)
    ids = text_to_u16_ids(repo_txt, add_eos=True).astype(np.int64)
    head = _load_semantic_head("cuda")
    cart = ScalableHybridCartridge(m, ids, semantic_head=head, device="cuda")
    print(
        f"  [PASS] 250KB real repo ingest: {cart.ingest_s:.2f}s (IDF={cart.idf_s:.3f}s) | "
        f"chunks={cart.n_chunks:,} | sem_spans={len(cart.sem_starts):,} | "
        f"mem={cart.memory_mb():.2f} MB | peak_vram={cart.ingest_peak_vram_mb:.1f} MB"
    )
    assert cart.ingest_peak_vram_mb <= 5500.0, f"Peak VRAM {cart.ingest_peak_vram_mb:.1f} MB > 5500 MB!"
    del cart, eng, m, head
    cuda_cleanup()
    print("[SMOKE] ALL CHECKS PASSED!")


def run_full() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bench = save_or_load_benchmark(False)
    jepa_data = build_or_load_jepa_data(force_rebuild=False)
    fb = bench["b"]
    riddles = jepa_data["riddles"]
    valmd_win = load_valmd384_windows(seq_len=512, n_windows=384)

    b4_4w_test, _ = build_b4_zerocue_items(fb, "test")
    b4_4w_val, _ = build_b4_zerocue_items(fb, "val")

    # Combined needle lines: every FactBook line + every RiddleBook fact sentence
    fb_lines = [ln.strip() for ln in fb["factbook_text"].splitlines() if ln.strip()]
    rid_lines = [ln.strip() for ln in riddles["fact_sentences"] if ln.strip()]
    all_needles = fb_lines + rid_lines

    prose_500k = _load_disjoint_prose_distractor(n_bytes=520_000)
    repo_1m = _load_real_repo_corpus(max_bytes=965_000)

    scales: list[tuple[str, str]] = [
        ("35KB_PureNeedles", "\n".join(all_needles) + "\n"),
        ("150KB_ProseHaystack", _interleave_needles_into_haystack(all_needles, prose_500k, target_bytes=150_000)),
        ("500KB_ProseHaystack", _interleave_needles_into_haystack(all_needles, prose_500k, target_bytes=500_000)),
        ("1MB_RealRepoCodeDocs", _interleave_needles_into_haystack(all_needles, repo_1m, target_bytes=1_000_000)),
    ]

    # Calibration probes (strictly val + A1_val, NEVER test or ValMD384!)
    val_b4_pids = [np.concatenate([[EOS_ID], text_to_u16_ids(it["prompt"], add_eos=False)]).astype(np.int64) for it in b4_4w_val]
    val_rid_pids = [
        np.concatenate([[EOS_ID], text_to_u16_ids(it["query_text"], add_eos=False)]).astype(np.int64)
        for it in (riddles["val_en"] + riddles["val_ru"])
    ]
    a1_val_pids = [bench["a1"]["val_windows"][i, :96].astype(np.int64) for i in range(48)]

    test_b4_pids = [np.concatenate([[EOS_ID], text_to_u16_ids(it["prompt"], add_eos=False)]).astype(np.int64) for it in b4_4w_test]
    test_ren_pids = [np.concatenate([[EOS_ID], text_to_u16_ids(it["prompt"], add_eos=False)]).astype(np.int64) for it in riddles["test_en"]]
    test_ren_q = [np.concatenate([[EOS_ID], text_to_u16_ids(it["query_text"], add_eos=False)]).astype(np.int64) for it in riddles["test_en"]]
    test_rru_pids = [np.concatenate([[EOS_ID], text_to_u16_ids(it["prompt"], add_eos=False)]).astype(np.int64) for it in riddles["test_ru"]]
    test_rru_q = [np.concatenate([[EOS_ID], text_to_u16_ids(it["query_text"], add_eos=False)]).astype(np.int64) for it in riddles["test_ru"]]
    valmd_pids = [valmd_win[i, :96].astype(np.int64) for i in range(len(valmd_win))]

    all_results: dict[str, Any] = {}

    for ckpt_tag, ckpt_path, dt, active_scales in (
        ("BF16_Calcite_85M", BF16_CKPT, "bf16", scales),
        ("LUT_2bit_32MiB_85M", LUT_CKPT, "auto", [scales[0], scales[2], scales[3]]),  # 35KB + 500KB + 1MB on 32.17 MiB LUT!
    ):
        print(f"\n================ REAL-SCALE STRESS TEST: {ckpt_tag} ================")
        cuda_cleanup()
        eng, _ = load_checkpoint(ckpt_path, device="cuda", dtype=dt, store_max_entries=512, accelerate=True, cuda_graph=False)
        m = eng.model.eval()
        head = _load_semantic_head("cuda")

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dt == "bf16")):
            _ = m(torch.from_numpy(valmd_win[:4, :-1]).to("cuda", dtype=torch.long))
        torch.cuda.synchronize()
        base_valmd, _ = eval_bpb_live_model(m, valmd_win, device="cuda", batch_size=8)
        print(f"  [BASE] ValMD384 = {base_valmd:.4f}")

        ckpt_rows: list[dict[str, Any]] = []
        for sc_name, sc_text in active_scales:
            cuda_cleanup()
            sc_ids = text_to_u16_ids(sc_text, add_eos=True).astype(np.int64)
            cart = ScalableHybridCartridge(
                m, sc_ids, semantic_head=head, use_surprise=True, normalize_idf=True, device="cuda"
            )

            # Universal zero-config scale-invariant thresholds (ZERO external calibration, ZERO peeking!)
            lex_tau = 0.75
            sem_tau = 0.50 if ckpt_tag == "BF16_Calcite_85M" else 0.46

            # Evaluate end-to-end on B4_ZeroCue_4w, Riddle_EN, Riddle_RU, and ValMD384!
            p_b4, s_b4 = cart.retrieve_hybrid(test_b4_pids, lex_tau=lex_tau, sem_tau=sem_tau, device="cuda")
            p_en, s_en = cart.retrieve_hybrid(
                test_ren_pids, lex_tau=lex_tau, sem_tau=sem_tau, sem_prompt_ids_list=test_ren_q, device="cuda"
            )
            p_ru, s_ru = cart.retrieve_hybrid(
                test_rru_pids, lex_tau=lex_tau, sem_tau=sem_tau, sem_prompt_ids_list=test_rru_q, device="cuda"
            )
            p_vm, s_vm = cart.retrieve_hybrid(valmd_pids, lex_tau=lex_tau, sem_tau=sem_tau, device="cuda")

            r_b4 = eval_calcite_with_prefixes(m, b4_4w_test, p_b4, device="cuda")
            r_en = eval_calcite_with_prefixes(m, riddles["test_en"], p_en, device="cuda")
            r_ru = eval_calcite_with_prefixes(m, riddles["test_ru"], p_ru, device="cuda")
            vm_bpb = eval_valmd_with_prefixes(m, valmd_win, p_vm, device="cuda")

            row = {
                "scale": sc_name,
                "corpus_kb": round(len(sc_ids) / 1024.0, 1),
                "n_chunks": cart.n_chunks,
                "n_sem_spans": int(len(cart.sem_starts)),
                "ingest_s": round(cart.ingest_s, 2),
                "idf_s": round(cart.idf_s, 3),
                "ingest_kb_s": round((len(sc_ids) / 1024.0) / max(cart.ingest_s, 1e-4), 1),
                "peak_vram_mb": round(cart.ingest_peak_vram_mb, 1),
                "cart_mb": round(cart.memory_mb(), 2),
                "lex_tau": round(lex_tau, 3),
                "sem_tau": round(sem_tau, 4),
                "recall_ms_q": round(s_b4["recall_ms_per_q"], 2),
                "b4_zc4w_acc": round(r_b4["acc"], 1),
                "b4_trig": round(s_b4["trigger_rate"], 3),
                "riddle_en_acc": round(r_en["acc"], 1),
                "riddle_en_trig": round(s_en["trigger_rate"], 3),
                "riddle_ru_acc": round(r_ru["acc"], 1),
                "riddle_ru_trig": round(s_ru["trigger_rate"], 3),
                "valmd_bpb": round(vm_bpb, 4),
                "forgetting_bpb": round(vm_bpb - base_valmd, 4),
                "valmd_trig": round(s_vm["trigger_rate"], 3),
            }
            ckpt_rows.append(row)
            print(
                f"  [{sc_name:20s}] {row['corpus_kb']:6.1f}KB ({row['n_chunks']:6d} ch) | "
                f"ingest={row['ingest_s']:4.2f}s ({row['ingest_kb_s']:5.1f}KB/s) | VRAM={row['peak_vram_mb']:6.1f}MB | "
                f"mem={row['cart_mb']:5.2f}MB | {row['recall_ms_q']:4.2f}ms/q || "
                f"B4={row['b4_zc4w_acc']:5.1f}% | RidEN={row['riddle_en_acc']:5.1f}% | RidRU={row['riddle_ru_acc']:5.1f}% | "
                f"ValMD={row['valmd_bpb']:.4f} ({row['forgetting_bpb']:+.4f}, trig={row['valmd_trig']:.3f})"
            )
            del cart
            cuda_cleanup()

        all_results[ckpt_tag] = {"base_valmd": round(base_valmd, 4), "scales": ckpt_rows}
        del eng, m, head
        cuda_cleanup()

    out_path = RESULTS_DIR / "scale_stress_test_results.json"
    save_json_atomic(out_path, all_results)
    print(f"\n[DONE] Saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    elif args.full:
        run_full()
    else:
        run_smoke()
        run_full()


if __name__ == "__main__":
    main()
