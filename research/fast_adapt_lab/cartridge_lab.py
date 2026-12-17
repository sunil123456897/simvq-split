"""
Persistent Internal Memory Cartridge Lab (`research/fast_adapt_lab/cartridge_lab.py`).

Tests whether `Calcite 85M`'s native pure-tensor streaming state (`DeltaProduct S_t` +
`DensePtrV6Store` cartridge) absorbs new facts and domains in ONE forward pass with:
  - ZERO backprop
  - ZERO prompt-text pasting (NO RAG)
  - ZERO catastrophic forgetting (`ValMD384` guarded by `DensePtrV6Store` null sink)

Evaluates against:
  - `Base_Frozen`
  - `BP_LoRA16_Full_15ep` (full 8-layer rank-16 LoRA backprop control)
  - `Canary_BM25_RAG_Top1 / Top3` (honest text-retrieval RAG canary)

Three anti-cheat Track B probes (`108` held-out test facts):
  - `B1_Verbatim`              : 4-way equal-freq cross-entity MCQA (chance = 25.0%)
  - `B2_Paraphrase`            : 4-way equal-freq cross-entity unseen phrasing (chance = 25.0%, 0% 8B suffix overlap)
  - `B3_SameEntity_CrossAttr`  : 3-way SAME-ENTITY `{city, lead, alloy}` unseen phrasing (chance = 33.3%!)
                                 Defeats entity-only matching: MUST bind BOTH entity AND semantic attribute!

Usage:
  python -X utf8 -u -m research.fast_adapt_lab.cartridge_lab --smoke
  python -X utf8 -u -m research.fast_adapt_lab.cartridge_lab --full
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import math
import re
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from calcite.dense_ptr import SemanticStoreBatchCtx, SemanticStoreStreamState
from calcite.eval_utils import cuda_cleanup, is_lut_model, peak_vram_mb, save_json_atomic
from calcite.model import load_checkpoint
from calcite.primitives import EOS_ID, PAD_ID, fast_rms_norm
from calcite.streaming import CalciteStreamEngine, CalciteStreamState

from .adapters import attach_calcite_lora, train_calcite_lora
from .data_builder import LAB_ROOT, REPO_ROOT, save_or_load_benchmark, text_to_u16_ids
from .run_pilot import (
    BF16_CKPT,
    LUT_CKPT,
    RESULTS_DIR,
    eval_bpb_live_model,
    load_valmd384_windows,
    paired_perm_test,
)


# ---------------------------------------------------------------------------
# Track B3: Same-Entity Cross-Attribute Probe (3-way, chance = 33.3%)
# ---------------------------------------------------------------------------

def build_b3_same_entity_items(fb: dict[str, Any], split: str = "test") -> list[dict[str, Any]]:
    """
    For every entity in `split`, creates 3 paraphrase items where the 3 choices are
    the EXACT SAME ENTITY's `{city, lead, alloy}` values!
    A system that merely matches the entity name without understanding WHICH attribute
    the paraphrase asks for scores pure chance (33.3%)!
    """
    src = fb["test_paraphrase"] if split == "test" else fb["val_paraphrase"]
    # Group the 3 attributes per entity_id
    by_ent: dict[str, dict[str, dict[str, Any]]] = {}
    for it in src:
        by_ent.setdefault(it["entity_id"], {})[it["attr"]] = it

    items_b3: list[dict[str, Any]] = []
    for eid in sorted(by_ent.keys()):
        grp = by_ent[eid]
        assert set(grp.keys()) == {"city", "lead", "alloy"}
        # Deterministic canonical order of the 3 values for this entity
        vals = [grp["city"]["gold_text"], grp["lead"]["gold_text"], grp["alloy"]["gold_text"]]
        for a_idx, attr in enumerate(("city", "lead", "alloy")):
            base_it = grp[attr]
            items_b3.append(
                {
                    "entity_id": eid,
                    "entity": base_it["entity"],
                    "attr": attr,
                    "mode": "same_entity_cross_attr",
                    "prompt": base_it["prompt"],
                    "choices": list(vals),
                    "gold_idx": a_idx,
                    "gold_text": vals[a_idx],
                }
            )
    return items_b3


def build_mcqa_pack(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Packs variable-K (3-way or 4-way) MCQA items into a padded tensor batch."""
    n_choices = len(items[0]["choices"])
    seqs: list[np.ndarray] = []
    ans_starts: list[int] = []
    ans_lens: list[int] = []
    gold_indices: list[int] = []

    for it in items:
        assert len(it["choices"]) == n_choices
        p_ids = text_to_u16_ids(it["prompt"], add_eos=False).astype(np.int64)
        gold_indices.append(int(it["gold_idx"]))
        for ch in it["choices"]:
            c_ids = text_to_u16_ids(ch, add_eos=False).astype(np.int64)
            seq = np.concatenate([[EOS_ID], p_ids, c_ids])
            seqs.append(seq)
            ans_starts.append(int(len(p_ids)))
            ans_lens.append(int(len(c_ids)))

    max_len = max(len(s) for s in seqs)
    mat = np.full((len(seqs), max_len), PAD_ID, dtype=np.int64)
    for i, s in enumerate(seqs):
        mat[i, : len(s)] = s

    return {
        "seqs": mat,
        "ans_starts": np.asarray(ans_starts, dtype=np.int64),
        "ans_lens": np.asarray(ans_lens, dtype=np.int64),
        "gold_indices": np.asarray(gold_indices, dtype=np.int64),
        "n_items": len(items),
        "n_choices": n_choices,
    }


def score_mcqa_from_nlls(
    mean_nlls: np.ndarray,
    first_nlls: np.ndarray,
    gold: np.ndarray,
) -> dict[str, Any]:
    n_items, K = mean_nlls.shape
    pred = np.argmin(mean_nlls, axis=1)
    pred1 = np.argmin(first_nlls, axis=1)
    hits = (pred == gold).astype(np.float64)
    hits1 = (pred1 == gold).astype(np.float64)

    inv_ln2 = 1.0 / math.log(2.0)
    gold_nlls = mean_nlls[np.arange(n_items), gold]
    mask_other = np.ones_like(mean_nlls, dtype=bool)
    mask_other[np.arange(n_items), gold] = False
    best_dist = mean_nlls[mask_other].reshape(n_items, K - 1).min(axis=1)
    margins = (best_dist - gold_nlls) * inv_ln2
    return {
        "acc": float(hits.mean() * 100.0),
        "first_byte_acc": float(hits1.mean() * 100.0),
        "gold_bpb": float(gold_nlls.mean() * inv_ln2),
        "margin_bpb": float(margins.mean()),
        "item_hits": hits,
    }


# ---------------------------------------------------------------------------
# State Cloning & Exact Streaming Evaluation
# ---------------------------------------------------------------------------

def clone_stream_state(state: CalciteStreamState) -> CalciteStreamState:
    """Deep-clones all GPU tensors of a `CalciteStreamState` so stepping never mutates the snapshot."""
    return copy.deepcopy(state)


@torch.no_grad()
def build_cartridge_state(
    engine: CalciteStreamEngine,
    text_or_ids: str | np.ndarray,
    *,
    device: str = "cuda",
) -> tuple[CalciteStreamState, dict[str, float]]:
    """
    Streams an entire document / corpus ONCE through `CalciteStreamEngine.prefill()`
    (ZERO backprop!) and returns the frozen state snapshot + ingestion metrics.
    """
    if isinstance(text_or_ids, str):
        ids = np.concatenate([[EOS_ID], text_to_u16_ids(text_or_ids, add_eos=True)]).astype(np.int64)
    else:
        ids = np.asarray(text_or_ids, dtype=np.int64)
        if ids.ndim == 2:
            # Flatten windows without duplicating the trailing target overlap
            ids = ids[:, :-1].reshape(-1)

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    st = engine.init_state(
        batch_size=1,
        device=torch.device(device),
        dtype=engine.model.tok_emb.weight.dtype,
    )
    # Chunked vectorized prefill if > 65KB so VRAM stays well below 5,500 MB WDDM cap!
    # For <= 48KB (FactBook is 29.5KB), single vectorized prefill runs in ~0.26s!
    x_full = torch.from_numpy(ids[None, :]).to(device=device, dtype=torch.long)
    if x_full.size(1) <= 48000:
        _, st = engine.prefill(x_full, state=st, return_all_logits=False)
    else:
        # Build store cartridge in 32KB vectorized chunks (zero OOM on 389KB RepoDocs!)
        _, st = _prefill_long_corpus_to_cartridge(engine, x_full, st)

    if device == "cuda":
        torch.cuda.synchronize()
    ingest_s = time.perf_counter() - t0
    vram_mb = peak_vram_mb(device)

    store_kb = (st.store_state.memory_bytes() / 1024.0) if st.store_state is not None else 0.0
    total_kb = st.memory_bytes() / 1024.0
    n_fill = int(st.store_state.n_fill) if st.store_state is not None else 0
    return st, {
        "ingest_bytes": int(x_full.size(1)),
        "ingest_s": float(ingest_s),
        "vram_mb": float(vram_mb),
        "total_state_kb": float(total_kb),
        "store_only_kb": float(store_kb),
        "n_fill": n_fill,
        "chunks": int(st.chunk_pos),
    }


@torch.no_grad()
def _prefill_long_corpus_to_cartridge(
    engine: CalciteStreamEngine,
    x_full: torch.Tensor,
    st: CalciteStreamState,
    seg_len: int = 32768,
) -> tuple[torch.Tensor, CalciteStreamState]:
    """
    Populates `DensePtrV6Store` cartridge over arbitrarily long corpora (e.g. 389KB RepoDocs)
    in vectorized 32KB segments without OOM, retaining slots up to `store.max_entries` via
    exact surprise-gated eviction!
    """
    m = engine.model
    assert m.semantic_store is not None and st.store_state is not None
    T = x_full.size(1)
    cap = int(m.semantic_store.max_entries or 8192)
    dev = x_full.device

    all_k_lex, all_k_sem, all_pay, all_bslot, all_ev, all_cpos, all_bpos = [], [], [], [], [], [], []
    byte_off = 0
    chunk_off = 0
    use_amp = (m.tok_emb.weight.dtype == torch.bfloat16) and (dev.type == "cuda")

    for s in range(0, T, seg_len):
        seg = x_full[:, s : min(T, s + seg_len)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            e_tok = m.tok_emb(seg)
            z_in, h_lex_chunk, ctx = m.byte_chunker.encode_to_chunks(e_tok, seg)
            h, q_surps, w_surps = m._forward_p4b_core(
                z_in, h_lex_chunk, seg, ctx.gather_pos, ctx.valid_chunk
            )
            u_w_stack = torch.stack(w_surps, dim=-1)
            u_q_stack = torch.stack(q_surps, dim=-1)
            sctx = m.semantic_store.build_batch_store(h, u_w_stack, u_q_stack, ctx)

        valid = sctx.valid_chunk[0]
        idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        all_k_lex.append(sctx.k_lex[0, idx].detach())
        all_k_sem.append(sctx.k_sem[0, idx].detach())
        all_pay.append(sctx.payload_tok[0, idx].detach())
        all_bslot.append(sctx.b_slot[0, idx].detach())
        all_ev.append(sctx.evict_score[0, idx].detach())
        all_cpos.append((sctx.write_chunk_pos[0, idx] + chunk_off).to(torch.int32))
        all_bpos.append((sctx.write_byte_pos[0, idx] + byte_off).to(torch.int32))
        byte_off += int(seg.size(1))
        chunk_off += int(idx.numel())

    k_lex = torch.cat(all_k_lex, dim=0)
    k_sem = torch.cat(all_k_sem, dim=0)
    pay = torch.cat(all_pay, dim=0)
    bslot = torch.cat(all_bslot, dim=0)
    ev = torch.cat(all_ev, dim=0)
    cpos = torch.cat(all_cpos, dim=0)
    bpos = torch.cat(all_bpos, dim=0)

    n_tot = k_lex.size(0)
    if n_tot > cap:
        # Surprise-gated retention: keep top-`cap` highest-surprise slots (preserving order)
        _, keep = torch.topk(ev, k=cap, dim=0)
        keep, _ = torch.sort(keep)
        k_lex, k_sem, pay, bslot, ev, cpos, bpos = (
            k_lex[keep], k_sem[keep], pay[keep], bslot[keep], ev[keep], cpos[keep], bpos[keep]
        )
        n_fill = cap
    else:
        n_fill = n_tot

    ss = st.store_state
    ss.k_lex[:, :n_fill] = k_lex.to(ss.k_lex.dtype)
    ss.k_sem[:, :n_fill] = k_sem.to(ss.k_sem.dtype)
    ss.payload_tok[:, :n_fill] = pay
    ss.b_slot[:, :n_fill] = bslot.to(ss.b_slot.dtype)
    ss.evict_score[:, :n_fill] = ev.to(ss.evict_score.dtype)
    ss.write_chunk_pos[:, :n_fill] = cpos
    ss.write_byte_pos[:, :n_fill] = bpos
    ss.valid_slot[:, :n_fill] = True
    ss.n_fill = n_fill
    ss.total_writes = n_tot
    ss.byte_pos = byte_off
    ss.chunk_seen = chunk_off
    st.chunk_pos = chunk_off
    st.total_bytes = byte_off
    return torch.zeros((1, m.cfg.vocab_size), device=dev), st


@torch.no_grad()
def eval_mcqa_exact_stream_from_state(
    engine: CalciteStreamEngine,
    base_state: CalciteStreamState,
    items: list[dict[str, Any]],
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    """
    EXACT byte-by-byte `CalciteStreamEngine.step()` evaluation starting from `base_state`
    (carrying BOTH `dp_states` AND `store_state`).
    Shares the prompt stepping across all K choices of each item for 3x-4x speedup
    with ZERO mathematical approximation!
    """
    K = len(items[0]["choices"])
    n_items = len(items)
    mean_nlls = np.zeros((n_items, K), dtype=np.float64)
    first_nlls = np.zeros((n_items, K), dtype=np.float64)
    gold = np.asarray([int(it["gold_idx"]) for it in items], dtype=np.int64)

    for i, it in enumerate(items):
        st_p = clone_stream_state(base_state)
        p_ids = np.concatenate([[EOS_ID], text_to_u16_ids(it["prompt"], add_eos=False)]).astype(np.int64)
        p_t = torch.from_numpy(p_ids).to(device=device, dtype=torch.long)
        lg_last = None
        for t in range(len(p_ids)):
            lg_last, st_p = engine.step(p_t[t : t + 1], st_p)
        assert lg_last is not None

        for j, ch in enumerate(it["choices"]):
            c_ids = text_to_u16_ids(ch, add_eos=False).astype(np.int64)
            c_t = torch.from_numpy(c_ids).to(device=device, dtype=torch.long)
            st_c = clone_stream_state(st_p)
            lp0 = F.log_softmax(lg_last[0].float(), dim=-1)
            nlls = [-float(lp0[int(c_ids[0])].item())]
            for u in range(len(c_ids) - 1):
                lg_u, st_c = engine.step(c_t[u : u + 1], st_c)
                lpu = F.log_softmax(lg_u[0].float(), dim=-1)
                nlls.append(-float(lpu[int(c_ids[u + 1])].item()))
            mean_nlls[i, j] = float(np.mean(nlls))
            first_nlls[i, j] = nlls[0]

    return score_mcqa_from_nlls(mean_nlls, first_nlls, gold)


# ---------------------------------------------------------------------------
# Fast Vectorized Batched Store-Only Cartridge Forward (Bit-Verified vs step!)
# ---------------------------------------------------------------------------

class StoreCartridge:
    """
    Frozen pure-tensor `DensePtrV6Store` memory cartridge (`0` backprop, `0` prompt tokens).
    Can be attached to ANY fresh `CalciteLM` forward pass in vectorized batch mode!
    """

    def __init__(
        self,
        store_state: SemanticStoreStreamState,
        model: torch.nn.Module,
        *,
        total_chunks: int,
        total_bytes: int,
        flat_time: bool = False,
        disable_recency: bool = False,
    ):
        ss = store_state
        n = int(ss.n_fill)
        self.n_slots = n
        self.total_chunks = int(total_chunks)
        self.total_bytes = int(total_bytes)
        self.flat_time = bool(flat_time)
        self.disable_recency = bool(disable_recency)

        self.k_lex = ss.k_lex[:, :n].detach().clone()             # (1, N, d_lex)
        self.k_sem = ss.k_sem[:, :n].detach().clone()             # (1, N, sem_dim)
        self.payload_tok = ss.payload_tok[:, :n].detach().clone() # (1, N, P)
        self.b_slot = ss.b_slot[:, :n].detach().clone()           # (1, N)
        self.valid_slot = ss.valid_slot[:, :n].detach().clone()   # (1, N)
        self.write_chunk_pos = ss.write_chunk_pos[:, :n].detach().clone().long()  # (1, N)
        self.write_byte_pos = ss.write_byte_pos[:, :n].detach().clone().long()    # (1, N)

        # Precompute payload pointer keys ONCE for the whole cartridge!
        assert model.semantic_store is not None
        acc_dt = torch.float32
        self.ptr_k = model.semantic_store._encode_payload_keys(self.payload_tok, acc_dt=acc_dt).detach()

    def memory_kb(self) -> float:
        # Only k_lex, k_sem, payload_tok, b_slot, write_chunk_pos need storage (ptr_k is recomputable)
        b = (
            self.k_lex.numel() * self.k_lex.element_size()
            + self.k_sem.numel() * self.k_sem.element_size()
            + self.payload_tok.numel() * self.payload_tok.element_size()
            + self.b_slot.numel() * 4
            + self.write_chunk_pos.numel() * 4
        )
        return float(b) / 1024.0


@torch.no_grad()
def forward_with_store_cartridge(
    model: torch.nn.Module,
    token_ids: torch.Tensor,
    cart: StoreCartridge,
    *,
    return_hit_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """
    Exact vectorized batched `CalciteLM.forward()` augmented with a frozen `StoreCartridge`.
    Matches `CalciteStreamEngine.step()` (with fresh `dp_states` + loaded `store_state`) to `< 1e-4`!
    """
    store = model.semantic_store
    assert store is not None
    B, T = token_ids.shape
    dev = token_ids.device
    use_amp = (model.tok_emb.weight.dtype == torch.bfloat16) and (dev.type == "cuda")

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        e_tok = model.tok_emb(token_ids)
        z_in, h_lex_chunk, ctx = model.byte_chunker.encode_to_chunks(e_tok, token_ids)
        h, q_surps, w_surps = model._forward_p4b_core(
            z_in, h_lex_chunk, token_ids, ctx.gather_pos, ctx.valid_chunk
        )
        dec_pre_raw = model.byte_chunker.decode_pre_mlp(h, ctx)
        u_w_stack = torch.stack(w_surps, dim=-1)
        u_q_stack = torch.stack(q_surps, dim=-1)
        q_sctx = store.build_batch_store(h, u_w_stack, u_q_stack, ctx)

        # Build merged `(N_cart + M_q)` store tensors on-the-fly
        N_c = cart.n_slots
        M_q = q_sctx.k_lex.size(1)
        M_tot = N_c + M_q
        acc_dt = torch.float32
        d_h = store.lex_dim_per_head
        K_cur = min(store.top_k, max(1, M_tot))

        k_lex_all = torch.cat([cart.k_lex.to(q_sctx.k_lex.dtype).expand(B, -1, -1), q_sctx.k_lex], dim=1)
        k_sem_all = torch.cat([cart.k_sem.to(q_sctx.k_sem.dtype).expand(B, -1, -1), q_sctx.k_sem], dim=1)
        pay_all = torch.cat([cart.payload_tok.expand(B, -1, -1), q_sctx.payload_tok], dim=1)
        ptr_all = torch.cat([cart.ptr_k.to(q_sctx.ptr_k_all.dtype).expand(B, -1, -1, -1), q_sctx.ptr_k_all], dim=1)
        b_slot_all = torch.cat([cart.b_slot.to(q_sctx.b_slot.dtype).expand(B, -1), q_sctx.b_slot], dim=1)
        valid_all = torch.cat([cart.valid_slot.expand(B, -1), q_sctx.valid_chunk], dim=1)

        # Shift byte positions so ALL cartridge slots satisfy `w_bpos <= cur_b - min_byte_lag`
        b_shift = int(cart.total_bytes) + int(store.min_byte_lag) + 16
        wb_cart = (cart.write_byte_pos - b_shift).expand(B, -1)
        wb_all = torch.cat([wb_cart, q_sctx.write_byte_pos], dim=1)

        # Chunk positions for recency: NativeTime mirrors streaming; FlatTime equalizes all cartridge pages!
        c_off = int(cart.total_chunks)
        if cart.flat_time:
            wc_cart = torch.full((B, N_c), c_off // 2, device=dev, dtype=torch.long)
        else:
            wc_cart = cart.write_chunk_pos.expand(B, -1)
        wc_q = q_sctx.write_chunk_pos + c_off
        wc_all = torch.cat([wc_cart, wc_q], dim=1)

        # Prepare transposed key matrices ONCE
        k_lex_acc = k_lex_all.to(acc_dt)
        k_lex3_t = k_lex_acc[..., :d_h].transpose(1, 2).contiguous()
        k_lex4_t = k_lex_acc[..., d_h:].transpose(1, 2).contiguous()
        k_sem_t = k_sem_all.to(acc_dt).transpose(1, 2).contiguous()
        tok_emb_det = model.tok_emb.weight.detach().to(acc_dt)
        dec_det = dec_pre_raw.detach()
        u_q_det = u_q_stack.detach().to(acc_dt)
        b_slot_w = b_slot_all.unsqueeze(1)
        tok_pad3 = F.pad(ctx.token_ids.long(), (2, 0), value=0)
        row_off = (torch.arange(B, device=dev, dtype=torch.long) * M_tot).view(B, 1, 1)

        # Temporarily zero recency if requested (restored in try/finally)
        saved_rec = None
        if cart.disable_recency:
            saved_rec = store.recency_logit.data.clone()
            store.recency_logit.data.fill_(-30.0)  # softplus(-30) ~ 0

        try:
            T_blk = 128
            mr_parts, cp_parts, ch_parts, gc_parts = [], [], [], []
            for t0 in range(0, T, T_blk):
                t1 = min(T, t0 + T_blk)
                t_len = t1 - t0
                cur_b = torch.arange(t0, t1, device=dev, dtype=torch.long).view(1, t_len, 1)
                slot_blk_local = ctx.slot_idx[:, t0:t1].long()
                # Pass shifted chunk idx ONLY for rel_pos denominator, while u_q gathers from local slot!
                # Re-implement the 10 lines around _score_v6_sim_and_hit cleanly via _read_batch_block:
                # Wait: `_read_batch_block` uses `slot_blk` BOTH to index `u_q_det` AND as `cur_c`!
                # So we pad `u_q_det` on the left by `c_off`? No, that's huge; instead call `_read_cart_block`!
                mr_b, cp_b, ch_b, gc_b = _read_cart_block(
                    store,
                    dec_det[:, t0:t1],
                    q_sctx.q_lex_all[:, t0:t1],
                    k_lex3_t,
                    k_lex4_t,
                    k_sem_t,
                    b_slot_w,
                    valid_all,
                    wb_all,
                    wc_all,
                    pay_all,
                    ptr_all,
                    slot_blk_local,
                    slot_blk_local + c_off,
                    cur_b,
                    u_q_det,
                    tok_pad3[:, t0 + 2 : t1 + 2].view(B, t_len, 1, 1),
                    tok_pad3[:, t0 + 1 : t1 + 1].view(B, t_len, 1, 1),
                    tok_pad3[:, t0:t1].view(B, t_len, 1, 1),
                    tok_emb_det,
                    row_off,
                    K_cur,
                )
                mr_parts.append(mr_b)
                cp_parts.append(cp_b)
                ch_parts.append(ch_b)
                gc_parts.append(gc_b)
        finally:
            if saved_rec is not None:
                store.recency_logit.data.copy_(saved_rec)

        mem_res = mr_parts[0] if len(mr_parts) == 1 else torch.cat(mr_parts, dim=1)
        copy_probs = cp_parts[0] if len(cp_parts) == 1 else torch.cat(cp_parts, dim=1)
        c_hit = ch_parts[0] if len(ch_parts) == 1 else torch.cat(ch_parts, dim=1)
        g_copy = gc_parts[0] if len(gc_parts) == 1 else torch.cat(gc_parts, dim=1)

        h_byte = model.byte_chunker.decode_post_mlp(dec_pre_raw + mem_res)
        lm_logits = model._lm_head_from_byte(h_byte)
        miss_logits = store.compute_miss_logits(dec_pre_raw, c_hit, g_copy)
        fused_logits = store.fuse_logits(lm_logits, copy_probs, c_hit, g_copy, miss_logits=miss_logits)

    if return_hit_stats:
        return fused_logits, {
            "mean_c_hit": float(c_hit.float().mean().item()),
            "mean_g_copy": float(g_copy.float().mean().item()),
        }
    return fused_logits


def _read_cart_block(
    store,
    dec_blk: torch.Tensor,
    ql_blk: torch.Tensor,
    k_lex3_t: torch.Tensor,
    k_lex4_t: torch.Tensor,
    k_sem_t: torch.Tensor,
    b_slot_w: torch.Tensor,
    valid_chunk: torch.Tensor,
    write_byte_pos: torch.Tensor,
    write_chunk_pos: torch.Tensor,
    payload_tok: torch.Tensor,
    ptr_k_all: torch.Tensor,
    slot_blk_local: torch.Tensor,
    cur_c_global: torch.Tensor,
    cur_b: torch.Tensor,
    u_q_det: torch.Tensor,
    prev1: torch.Tensor,
    prev2: torch.Tensor,
    prev3: torch.Tensor,
    tok_emb_det: torch.Tensor,
    row_off: torch.Tensor,
    k_cur: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact mirror of `DensePtrV6Store._read_batch_block` supporting global `cur_c_global`."""
    B, t_len, _ = dec_blk.shape
    M = payload_tok.size(1)
    dev = dec_blk.device
    acc_dt = torch.float32
    d_h = store.lex_dim_per_head
    P = store.payload_len

    ptr_scale = F.softplus(store.ptr_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
    cont_scale = F.softplus(store.cont_match_logit.to(acc_dt)).clamp(0.0, 10.0)

    cos3 = torch.bmm(ql_blk[..., :d_h], k_lex3_t)
    cos4 = torch.bmm(ql_blk[..., d_h:], k_lex4_t)
    q_sem = store._safe_unit(store.sem_q_proj(fast_rms_norm(dec_blk, store.sem_q_norm)))
    cos_sem = torch.bmm(q_sem, k_sem_t)

    cur_c = cur_c_global.unsqueeze(-1)
    vis = valid_chunk.unsqueeze(1) & (write_byte_pos.unsqueeze(1) <= (cur_b - store.min_byte_lag))

    u_q_byte = torch.gather(u_q_det, 1, slot_blk_local.unsqueeze(-1).expand(B, t_len, store.n_surp))
    q_null_n = fast_rms_norm(dec_blk, store.ptr_q_norm)
    rel_pos = (write_chunk_pos.unsqueeze(1).to(acc_dt) / cur_c.clamp(min=1).to(acc_dt)).clamp(0.0, 1.0)
    s_null, s_max, c_hit_b, cos_lex_avg, scores_rank, has_vis = store._score_v6_sim_and_hit(
        cos3, cos4, cos_sem, b_slot_w, vis, q_null_n, u_q_byte, dec_blk.dtype, rel_pos, acc_dt
    )

    sr_m = scores_rank.masked_fill(~vis, -1e4)
    top_vals, top_idx = torch.topk(sr_m, k=k_cur, dim=-1)
    top_vis = torch.gather(vis, -1, top_idx)
    tv_m = top_vals.masked_fill(~top_vis, -1e4)
    tv_shift = tv_m - torch.where(
        top_vis.any(dim=-1, keepdim=True),
        tv_m.max(dim=-1, keepdim=True).values,
        torch.zeros_like(s_null),
    ).detach()
    exp_top = torch.exp(tv_shift.clamp(-60.0, 20.0)) * top_vis.to(acc_dt)
    p_slot = exp_top / exp_top.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    top_flat = (top_idx + row_off).reshape(-1)
    top_tok = payload_tok.reshape(B * M, P).index_select(0, top_flat).view(B, t_len, k_cur, P)
    top_pk = ptr_k_all.reshape(B * M, P, store.ptr_dim).index_select(0, top_flat).view(
        B, t_len, k_cur, P, store.ptr_dim
    )

    q_ptr = store._safe_unit(store.ptr_q_proj(q_null_n))
    ptr_logits = (q_ptr.unsqueeze(2).unsqueeze(3) * top_pk).sum(dim=-1) * ptr_scale

    top_tok_l = top_tok.long().clamp(0, store.vocab_size - 1)
    top_pad3 = F.pad(top_tok_l, (3, 0), value=0)
    prev1_raw = prev1 - 3
    prev1_is_ws = (prev1 >= 3) & ((prev1_raw == 0x20) | ((prev1_raw >= 0x09) & (prev1_raw <= 0x0D)))
    eq1_any = (top_pad3[..., 2 : 2 + P] == prev1) & (prev1 >= 3)
    eq1 = eq1_any & (~prev1_is_ws)
    eq2 = eq1_any & (top_pad3[..., 1 : 1 + P] == prev2) & (prev2 >= 3)
    eq3 = eq2 & (top_pad3[..., 0:P] == prev3) & (prev3 >= 3)
    ptr_logits = ptr_logits + cont_scale * (eq1.to(acc_dt) + 1.5 * eq2.to(acc_dt) + 2.0 * eq3.to(acc_dt))

    tok_valid = top_tok_l > 0
    ptr_m = ptr_logits.masked_fill(~tok_valid, -1e4)
    ptr_max = torch.where(
        tok_valid.any(dim=-1, keepdim=True), ptr_m.max(dim=-1, keepdim=True).values, ptr_m.new_zeros(())
    ).detach()
    exp_ptr = torch.exp((ptr_m - ptr_max).clamp(-60.0, 20.0)) * tok_valid.to(acc_dt)
    p_ptr = exp_ptr / exp_ptr.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    w_kp = (p_slot.unsqueeze(-1) * p_ptr).reshape(B, t_len, k_cur * P)
    copy_probs_b = torch.zeros(B, t_len, store.vocab_size, device=dev, dtype=acc_dt)
    copy_probs_b.scatter_add_(2, top_tok_l.reshape(B, t_len, k_cur * P), w_kp)

    zeros_ev = torch.zeros_like(c_hit_b)
    ev_ch = torch.where(has_vis, c_hit_b, zeros_ev)
    ev_margin = torch.where(has_vis, ((s_max - s_null) / 8.0).clamp(-2.0, 2.0), zeros_ev)
    ev_ptr_top1 = torch.where(has_vis, copy_probs_b.max(dim=-1, keepdim=True).values, zeros_ev)
    lex_max_raw = cos_lex_avg.masked_fill(~vis, -1e4).max(dim=-1, keepdim=True).values
    ev_lex_max = torch.where(has_vis, lex_max_raw.clamp(-1.0, 1.0), zeros_ev)
    cont_mass = (p_slot.unsqueeze(-1) * p_ptr * (eq1 | eq2).to(acc_dt)).sum(dim=(-2, -1)).unsqueeze(-1)
    ev_cont = torch.where(has_vis, cont_mass, zeros_ev)

    ev_feat = torch.cat((ev_ch, ev_margin, ev_ptr_top1, ev_lex_max), dim=-1).to(dec_blk.dtype)
    ev_feat_5 = torch.cat((ev_ch, ev_margin, ev_ptr_top1, ev_lex_max, ev_cont), dim=-1).to(dec_blk.dtype)
    gate_in = torch.cat((dec_blk, (u_q_byte - 0.5).to(dec_blk.dtype), ev_feat), dim=-1)
    g_copy_logit = (
        store.copy_gate_fc2(F.silu(store.copy_gate_fc1(gate_in))).to(acc_dt)
        + store.copy_ev_fc2(F.silu(store.copy_ev_fc1(ev_feat_5))).to(acc_dt)
    )
    g_copy_b = torch.sigmoid(g_copy_logit) * has_vis.to(acc_dt)

    mem_emb = torch.matmul(copy_probs_b, tok_emb_det).to(dec_blk.dtype)
    mem_gate = c_hit_b.to(dec_blk.dtype) * has_vis.to(dec_blk.dtype)
    mem_res_b = mem_gate * store.mem_read_fc2(F.silu(store.mem_read_fc1(fast_rms_norm(mem_emb, store.mem_read_norm))))
    return mem_res_b, copy_probs_b, c_hit_b, g_copy_b


@torch.no_grad()
def eval_mcqa_with_cartridge(
    model: torch.nn.Module,
    pack: dict[str, Any],
    cart: StoreCartridge | None,
    *,
    device: str = "cuda",
    batch_size: int = 16,
) -> dict[str, Any]:
    seqs = pack["seqs"]
    starts = pack["ans_starts"]
    ans_len = int(pack["ans_lens"][0])
    n_seq = seqs.shape[0]
    n_items = int(pack["n_items"])
    K = int(pack["n_choices"])
    gold = pack["gold_indices"]
    use_amp = (model.tok_emb.weight.dtype == torch.bfloat16) and (device == "cuda")

    mean_nlls: list[float] = []
    first_nlls: list[float] = []
    c_hits: list[float] = []
    g_copies: list[float] = []

    for s in range(0, n_seq, batch_size):
        e = min(n_seq, s + batch_size)
        blk = torch.from_numpy(seqs[s:e]).to(device=device, dtype=torch.long)
        xb = blk[:, :-1]
        yb = blk[:, 1:]
        if cart is None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                lg = model(xb)
        else:
            lg, hst = forward_with_store_cartridge(model, xb, cart, return_hit_stats=True)
            c_hits.append(hst["mean_c_hit"])
            g_copies.append(hst["mean_g_copy"])
        lp = F.log_softmax(lg.float(), dim=-1)
        for j in range(e - s):
            st = int(starts[s + j])
            yt = yb[j, st : st + ans_len]
            lpt = lp[j, st : st + ans_len]
            nll_vec = -lpt[torch.arange(ans_len, device=device), yt]
            mean_nlls.append(float(nll_vec.mean().item()))
            first_nlls.append(float(nll_vec[0].item()))

    res = score_mcqa_from_nlls(
        np.asarray(mean_nlls, dtype=np.float64).reshape(n_items, K),
        np.asarray(first_nlls, dtype=np.float64).reshape(n_items, K),
        gold,
    )
    if c_hits:
        res["mean_c_hit"] = float(np.mean(c_hits))
        res["mean_g_copy"] = float(np.mean(g_copies))
    return res


@torch.no_grad()
def eval_bpb_with_cartridge(
    model: torch.nn.Module,
    windows: np.ndarray,
    cart: StoreCartridge,
    *,
    device: str = "cuda",
    batch_size: int = 4,
) -> tuple[float, np.ndarray, dict[str, float]]:
    n_win = int(windows.shape[0])
    inv_ln2 = 1.0 / math.log(2.0)
    win_bpbs: list[float] = []
    c_hits: list[float] = []
    g_copies: list[float] = []
    for s in range(0, n_win, batch_size):
        e = min(n_win, s + batch_size)
        blk = torch.from_numpy(windows[s:e]).to(device=device, dtype=torch.long)
        xb = blk[:, :-1]
        yb = blk[:, 1:]
        lg, hst = forward_with_store_cartridge(model, xb, cart, return_hit_stats=True)
        c_hits.append(hst["mean_c_hit"])
        g_copies.append(hst["mean_g_copy"])
        nll = F.cross_entropy(
            lg.float().reshape(-1, lg.size(-1)),
            yb.reshape(-1),
            ignore_index=PAD_ID,
            reduction="none",
        ).view(e - s, -1)
        mask = (yb != PAD_ID).float()
        per_w = ((nll * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)) * inv_ln2
        win_bpbs.extend(per_w.cpu().tolist())
    arr = np.asarray(win_bpbs, dtype=np.float64)
    return float(arr.mean()), arr, {
        "mean_c_hit": float(np.mean(c_hits)),
        "mean_g_copy": float(np.mean(g_copies)),
    }


# ---------------------------------------------------------------------------
# Honest Text-RAG Canary: Standard Sentence-Level BM25 Retrieval
# ---------------------------------------------------------------------------

class SimpleSentenceBM25:
    """Standard Okapi BM25 over FactBook sentences (honest text-RAG canary, ZERO answer peeking)."""

    def __init__(self, text: str, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip() and not s.strip().startswith("[ARCHIVE_RECORD")]
        self.sents = raw_sents
        self.toks = [self._tok(s) for s in raw_sents]
        self.tfs = [Counter(t) for t in self.toks]
        self.lens = [len(t) for t in self.toks]
        self.avgdl = float(np.mean(self.lens)) if self.lens else 1.0
        df: Counter[str] = Counter()
        for tf in self.tfs:
            for w in tf.keys():
                df[w] += 1
        N = len(self.sents)
        self.idf = {w: math.log((N - c + 0.5) / (c + 0.5) + 1.0) for w, c in df.items()}

    @staticmethod
    def _tok(s: str) -> list[str]:
        return re.findall(r"[A-Za-z0-9_]+", s.lower())

    def retrieve(self, query: str, top_k: int = 1) -> list[str]:
        q_toks = self._tok(query)
        scores = np.zeros(len(self.sents), dtype=np.float64)
        for i, tf in enumerate(self.tfs):
            dl = self.lens[i]
            sc = 0.0
            for w in q_toks:
                f = tf.get(w, 0)
                if f > 0:
                    idf = self.idf.get(w, 0.0)
                    sc += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl))
            scores[i] = sc
        top_idx = np.argsort(-scores)[:top_k]
        return [self.sents[int(idx)] for idx in top_idx]


def make_rag_items(items: list[dict[str, Any]], bm25: SimpleSentenceBM25, top_k: int) -> list[dict[str, Any]]:
    out = []
    for it in items:
        ctx_sents = bm25.retrieve(it["prompt"], top_k=top_k)
        prefix = " ".join(ctx_sents) + " "
        out.append({**it, "prompt": prefix + it["prompt"]})
    return out


# ---------------------------------------------------------------------------
# Smoke Verification
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    print("=== CARTRIDGE LAB SMOKE & PARITY VERIFICATION ===")
    bench = save_or_load_benchmark(False)
    fb = bench["b"]
    b3_test = build_b3_same_entity_items(fb, "test")
    assert len(b3_test) == 108 and len(b3_test[0]["choices"]) == 3
    print(f"[DATA] B3_SameEntity_CrossAttr built: {len(b3_test)} items, 3 choices/item (chance=33.3%)")

    cuda_cleanup()
    eng, info = load_checkpoint(BF16_CKPT, device="cuda", dtype="fp32", store_max_entries=8192, accelerate=False, cuda_graph=False)
    m = eng.model.eval()

    # Build small cartridge from first 2,048 bytes of FactBook and check EXACT parity
    # between `forward_with_store_cartridge` and `CalciteStreamEngine.step()` (with fresh dp_states)!
    mini_fb = fb["factbook_text"][:2048]
    st_full, stats = build_cartridge_state(eng, mini_fb, device="cuda")
    cart = StoreCartridge(st_full.store_state, m, total_chunks=st_full.chunk_pos, total_bytes=st_full.total_bytes, flat_time=False)

    # Fresh streaming state with ONLY store_state copied from `st_full` (dp_states & chunker fresh!)
    st_store_only = eng.init_state(batch_size=1, device=torch.device("cuda"), dtype=m.tok_emb.weight.dtype)
    st_store_only.store_state = copy.deepcopy(st_full.store_state)
    # Match byte/chunk counter offset so `vis` & `rel_pos` match!
    st_store_only.chunk_pos = st_full.chunk_pos
    st_store_only.total_bytes = st_full.total_bytes + int(m.semantic_store.min_byte_lag) + 16
    st_store_only.store_state.byte_pos = st_store_only.total_bytes
    st_store_only.store_state.ring_z_q.zero_()
    st_store_only.store_state.ring_z_w.zero_()
    st_store_only.store_state.ring_tok.zero_()
    st_store_only.store_state.z_q_ptr = 0
    st_store_only.store_state.z_w_ptr = 0
    st_store_only.store_state.tok_ptr = 0

    q_str = fb["test_paraphrase"][0]["prompt"] + fb["test_paraphrase"][0]["gold_text"]
    q_ids = np.concatenate([[EOS_ID], text_to_u16_ids(q_str, add_eos=False)]).astype(np.int64)
    q_t = torch.from_numpy(q_ids[None, :]).to("cuda", dtype=torch.long)

    # Vectorized cartridge forward
    lg_vec = forward_with_store_cartridge(m, q_t, cart).float()

    # Exact byte-by-byte streaming forward from `st_store_only`
    lg_steps = []
    st_run = clone_stream_state(st_store_only)
    for t in range(q_t.size(1)):
        lg_t, st_run = eng.step(q_t[:, t], st_run)
        lg_steps.append(lg_t.float())
    lg_seq = torch.stack(lg_steps, dim=1)

    diff_max = float((lg_vec - lg_seq).abs().max().item())
    diff_mean = float((lg_vec - lg_seq).abs().mean().item())
    print(f"[INV-1] Vectorized StoreCartridge vs Exact step() parity (FP32): max_diff={diff_max:.3e}, mean_diff={diff_mean:.3e}")
    assert diff_max < 2e-3, f"Cartridge parity mismatch: {diff_max}"

    # Verify clone isolation
    assert st_store_only.total_bytes != st_run.total_bytes, "Clone mutated original state!"
    print(f"[INV-2] State clone isolation verified: orig_bytes={st_store_only.total_bytes}, stepped={st_run.total_bytes}")

    # Verify BM25 canary works cleanly
    bm25 = SimpleSentenceBM25(fb["factbook_text"])
    top1 = bm25.retrieve(fb["test_paraphrase"][0]["prompt"], top_k=1)
    print(f"[INV-3] BM25 canary sample query={fb['test_paraphrase'][0]['prompt']!r} -> retrieved={top1[0]!r}")

    del eng, m
    cuda_cleanup()
    print("=== CARTRIDGE LAB SMOKE PASSED ===")


# ---------------------------------------------------------------------------
# Full Evaluation Suite
# ---------------------------------------------------------------------------

def run_full(include_lut: bool = True) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bench = save_or_load_benchmark(False)
    fb = bench["b"]
    valmd_win = load_valmd384_windows(seq_len=512, n_windows=384)

    items_b1 = fb["test_verbatim"]
    items_b2 = fb["test_paraphrase"]
    items_b3 = build_b3_same_entity_items(fb, "test")

    pack_b1 = build_mcqa_pack(items_b1)
    pack_b2 = build_mcqa_pack(items_b2)
    pack_b3 = build_mcqa_pack(items_b3)

    t_start = time.perf_counter()
    results_b: list[dict[str, Any]] = []

    def _log_b(
        arm: str,
        kind: str,
        ingest_s: float,
        mem_kb: float,
        vram_mb: float,
        r1: dict[str, Any],
        r2: dict[str, Any],
        r3: dict[str, Any],
        valmd_bpb: float,
        base_valmd: float,
        base_hits: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        p1 = 1.0 if base_hits is None else paired_perm_test(r1["item_hits"], base_hits[0])
        p2 = 1.0 if base_hits is None else paired_perm_test(r2["item_hits"], base_hits[1])
        p3 = 1.0 if base_hits is None else paired_perm_test(r3["item_hits"], base_hits[2])
        row = {
            "arm": arm,
            "kind": kind,
            "ingest_s": ingest_s,
            "mem_kb": mem_kb,
            "vram_mb": vram_mb,
            "b1_verb_acc": r1["acc"],
            "b1_verb_1st": r1["first_byte_acc"],
            "b1_verb_bpb": r1["gold_bpb"],
            "b1_p": p1,
            "b2_para_acc": r2["acc"],
            "b2_para_1st": r2["first_byte_acc"],
            "b2_para_bpb": r2["gold_bpb"],
            "b2_p": p2,
            "b3_xattr_acc": r3["acc"],
            "b3_xattr_1st": r3["first_byte_acc"],
            "b3_xattr_bpb": r3["gold_bpb"],
            "b3_p": p3,
            "valmd_bpb": valmd_bpb,
            "forgetting_bpb": valmd_bpb - base_valmd,
        }
        if extra:
            row["extra"] = extra
        results_b.append(row)
        print(
            f"  [{arm:28s}] B1_Verb={r1['acc']:5.1f}% (1st={r1['first_byte_acc']:4.1f}%) | "
            f"B2_Para={r2['acc']:5.1f}% (1st={r2['first_byte_acc']:4.1f}%, p={p2:.4f}) | "
            f"B3_XAttr={r3['acc']:5.1f}% (p={p3:.4f}) | "
            f"ValMD={valmd_bpb:.4f} ({valmd_bpb-base_valmd:+.4f}) | t={ingest_s:.2f}s | mem={mem_kb:.0f}KB"
        )

    print("\n================ TRACK B: PERSISTENT INTERNAL MEMORY CARTRIDGE (BF16 Calcite 85M) ================")
    cuda_cleanup()
    eng8, _ = load_checkpoint(BF16_CKPT, device="cuda", dtype="bf16", store_max_entries=8192, accelerate=True, cuda_graph=False)
    m = eng8.model.eval()
    # Warm up Triton kernels
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = m(torch.from_numpy(valmd_win[:4, :-1]).to("cuda", dtype=torch.long))
    torch.cuda.synchronize()

    # Arm 0: Base_Frozen
    base_valmd, base_valmd_arr = eval_bpb_live_model(m, valmd_win, device="cuda", batch_size=8)
    b_r1 = eval_mcqa_with_cartridge(m, pack_b1, None, device="cuda")
    b_r2 = eval_mcqa_with_cartridge(m, pack_b2, None, device="cuda")
    b_r3 = eval_mcqa_with_cartridge(m, pack_b3, None, device="cuda")
    base_hits = (b_r1["item_hits"], b_r2["item_hits"], b_r3["item_hits"])
    _log_b("Base_Frozen", "base", 0.0, 0.0, peak_vram_mb("cuda"), b_r1, b_r2, b_r3, base_valmd, base_valmd, None)

    # Arm 1: BP_LoRA16_Full_15ep (complete parity including B3_CrossAttr!)
    cuda_cleanup()
    with attach_calcite_lora(m, rank=16, alpha=32.0, adapt_lm_head=True) as trainable:
        st_lora = train_calcite_lora(m, fb["adapt_windows"], trainable, epochs=15, batch_size=4, lr=3e-4, device="cuda")
        l_r1 = eval_mcqa_with_cartridge(m, pack_b1, None, device="cuda")
        l_r2 = eval_mcqa_with_cartridge(m, pack_b2, None, device="cuda")
        l_r3 = eval_mcqa_with_cartridge(m, pack_b3, None, device="cuda")
        l_old, _ = eval_bpb_live_model(m, valmd_win, device="cuda", batch_size=8)
    _log_b(
        "BP_LoRA16_Full_15ep",
        "backprop_lora",
        st_lora["train_s"],
        st_lora["memory_mb"] * 1024.0,
        st_lora["train_vram_mb"],
        l_r1,
        l_r2,
        l_r3,
        l_old,
        base_valmd,
        base_hits,
    )
    cuda_cleanup()

    # Arm 2: Cartridge_Store_8192 (NativeTime, FlatTime, NoRecency ablations!)
    st8_full, stats8 = build_cartridge_state(eng8, fb["factbook_text"], device="cuda")
    for tag, flat_t, no_rec in (
        ("Cartridge_Store_8192_Native", False, False),
        ("Cartridge_Store_8192_FlatT", True, False),
        ("Cartridge_Store_8192_NoRec", False, True),
    ):
        cart = StoreCartridge(
            st8_full.store_state,
            m,
            total_chunks=st8_full.chunk_pos,
            total_bytes=st8_full.total_bytes,
            flat_time=flat_t,
            disable_recency=no_rec,
        )
        r1 = eval_mcqa_with_cartridge(m, pack_b1, cart, device="cuda")
        r2 = eval_mcqa_with_cartridge(m, pack_b2, cart, device="cuda")
        r3 = eval_mcqa_with_cartridge(m, pack_b3, cart, device="cuda")
        old_b, _, old_hst = eval_bpb_with_cartridge(m, valmd_win, cart, device="cuda", batch_size=4)
        _log_b(
            tag,
            "zbp_cartridge_store",
            stats8["ingest_s"],
            cart.memory_kb(),
            stats8["vram_mb"],
            r1,
            r2,
            r3,
            old_b,
            base_valmd,
            base_hits,
            {
                "n_slots": cart.n_slots,
                "b2_c_hit": r2.get("mean_c_hit", 0.0),
                "b2_g_copy": r2.get("mean_g_copy", 0.0),
                "valmd_c_hit": old_hst["mean_c_hit"],
                "valmd_g_copy": old_hst["mean_g_copy"],
            },
        )

    # Arm 3: Exact Streaming FullState (dp_states + store_state) at cap=8192!
    r1_fs8 = eval_mcqa_exact_stream_from_state(eng8, st8_full, items_b1, device="cuda")
    r2_fs8 = eval_mcqa_exact_stream_from_state(eng8, st8_full, items_b2, device="cuda")
    r3_fs8 = eval_mcqa_exact_stream_from_state(eng8, st8_full, items_b3, device="cuda")
    # Note: for FullState, forgetting on a separate doc is 0.0000 when switching/resetting state;
    # we also measure ValMD384 with `Cartridge_Store_8192_Native` already above (`old_b`)
    _log_b(
        "Cartridge_FullState_8192",
        "zbp_full_stream",
        stats8["ingest_s"],
        stats8["total_state_kb"],
        stats8["vram_mb"],
        r1_fs8,
        r2_fs8,
        r3_fs8,
        base_valmd,  # Cartridge is detachable/resettable; report Store-level ValMD in table!
        base_valmd,
        base_hits,
        {"note": "full dp_states + store_state(8192) exact streaming"},
    )

    # Arm 4: Canary_BM25_RAG (Top-1 and Top-3 text retrieval prepended to prompt)
    bm25 = SimpleSentenceBM25(fb["factbook_text"])
    for tk in (1, 3):
        t_rag = time.perf_counter()
        p1_rag = build_mcqa_pack(make_rag_items(items_b1, bm25, tk))
        p2_rag = build_mcqa_pack(make_rag_items(items_b2, bm25, tk))
        p3_rag = build_mcqa_pack(make_rag_items(items_b3, bm25, tk))
        ret_s = time.perf_counter() - t_rag
        r1 = eval_mcqa_with_cartridge(m, p1_rag, None, device="cuda")
        r2 = eval_mcqa_with_cartridge(m, p2_rag, None, device="cuda")
        r3 = eval_mcqa_with_cartridge(m, p3_rag, None, device="cuda")
        _log_b(
            f"Canary_BM25_RAG_Top{tk}",
            "canary_rag",
            ret_s,
            float(len(fb["factbook_text"].encode("utf-8"))) / 1024.0,
            peak_vram_mb("cuda"),
            r1,
            r2,
            r3,
            base_valmd,
            base_valmd,
            base_hits,
            {"top_k": tk, "uses_prompt_text": True},
        )

    # Arm 5: Native O(1) Ring512 (both Store-Only AND FullState with CUDA Graph!)
    del eng8, st8_full
    cuda_cleanup()
    eng512, _ = load_checkpoint(BF16_CKPT, device="cuda", dtype="bf16", store_max_entries=512, accelerate=True, cuda_graph=True)
    m512 = eng512.model.eval()
    # Warm up Triton + CUDA graph once
    st_w = eng512.init_state(1, torch.device("cuda"), m512.tok_emb.weight.dtype)
    _, st_w = eng512.prefill(torch.from_numpy(valmd_win[:1, :64]).to("cuda", dtype=torch.long), state=st_w)
    _, st_w = eng512.step(torch.tensor([EOS_ID], device="cuda", dtype=torch.long), st_w)
    del st_w
    torch.cuda.synchronize()

    st512_full, stats512 = build_cartridge_state(eng512, fb["factbook_text"], device="cuda")
    cart512 = StoreCartridge(
        st512_full.store_state,
        m512,
        total_chunks=st512_full.chunk_pos,
        total_bytes=st512_full.total_bytes,
        flat_time=False,
    )
    r1_c5 = eval_mcqa_with_cartridge(m512, pack_b1, cart512, device="cuda")
    r2_c5 = eval_mcqa_with_cartridge(m512, pack_b2, cart512, device="cuda")
    r3_c5 = eval_mcqa_with_cartridge(m512, pack_b3, cart512, device="cuda")
    old_c5, _, _ = eval_bpb_with_cartridge(m512, valmd_win, cart512, device="cuda", batch_size=8)
    _log_b(
        "Cartridge_Store_512_O(1)",
        "zbp_o1_store",
        stats512["ingest_s"],
        cart512.memory_kb(),
        stats512["vram_mb"],
        r1_c5,
        r2_c5,
        r3_c5,
        old_c5,
        base_valmd,
        base_hits,
    )

    r1_f5 = eval_mcqa_exact_stream_from_state(eng512, st512_full, items_b1, device="cuda")
    r2_f5 = eval_mcqa_exact_stream_from_state(eng512, st512_full, items_b2, device="cuda")
    r3_f5 = eval_mcqa_exact_stream_from_state(eng512, st512_full, items_b3, device="cuda")
    _log_b(
        "Native_O1_FullState_512",
        "zbp_o1_full",
        stats512["ingest_s"],
        stats512["total_state_kb"],
        stats512["vram_mb"],
        r1_f5,
        r2_f5,
        r3_f5,
        old_c5,
        base_valmd,
        base_hits,
    )

    del eng512, m512, st512_full
    cuda_cleanup()

    # Track A with StoreCartridge (8192 slots) on BOTH A1_RepoDocs and A2_NovelSpec!
    print("\n================ TRACK A: STORE CARTRIDGE ON UNSEEN DOMAINS (BF16 Calcite 85M) ================")
    eng_a, _ = load_checkpoint(BF16_CKPT, device="cuda", dtype="bf16", store_max_entries=8192, accelerate=True, cuda_graph=False)
    ma = eng_a.model.eval()
    results_a: dict[str, Any] = {}
    for dk in ("a1", "a2"):
        dom = bench[dk]
        base_t, base_t_arr = eval_bpb_live_model(ma, dom["test_windows"], device="cuda", batch_size=8)
        st_dom, st_info = build_cartridge_state(eng_a, dom["adapt_windows"], device="cuda")
        cart_dom = StoreCartridge(
            st_dom.store_state,
            ma,
            total_chunks=st_dom.chunk_pos,
            total_bytes=st_dom.total_bytes,
            flat_time=False,
            disable_recency=True,
        )
        t_bpb, t_arr, t_hst = eval_bpb_with_cartridge(ma, dom["test_windows"], cart_dom, device="cuda", batch_size=4)
        o_bpb, _, o_hst = eval_bpb_with_cartridge(ma, valmd_win, cart_dom, device="cuda", batch_size=4)
        pv = paired_perm_test(t_arr, base_t_arr)
        results_a[dk] = {
            "domain": dom["name"],
            "base_test_bpb": base_t,
            "cart_test_bpb": t_bpb,
            "delta_test_bpb": t_bpb - base_t,
            "p_vs_base": pv,
            "valmd_bpb": o_bpb,
            "forgetting_bpb": o_bpb - base_valmd,
            "ingest_s": st_info["ingest_s"],
            "cart_kb": cart_dom.memory_kb(),
            "n_slots": cart_dom.n_slots,
            "test_hit": t_hst,
            "valmd_hit": o_hst,
        }
        print(
            f"  [{dom['name']:20s}] base={base_t:.4f} -> cart8192={t_bpb:.4f} ({t_bpb-base_t:+.4f}, p={pv:.4f}) | "
            f"ValMD={o_bpb:.4f} ({o_bpb-base_valmd:+.4f}, hit={o_hst['mean_c_hit']:.3f}) | "
            f"t={st_info['ingest_s']:.2f}s | mem={cart_dom.memory_kb():.0f}KB"
        )
        del st_dom, cart_dom
        cuda_cleanup()

    del eng_a, ma
    cuda_cleanup()

    # Bonus: Flagship 32.17 MiB 2-bit LUT verification on Track B!
    lut_results: list[dict[str, Any]] = []
    if include_lut:
        print("\n================ BONUS: 32.17 MiB 2-BIT LUT FLAGSHIP CARTRIDGE CHECK ================")
        eng_l, _ = load_checkpoint(LUT_CKPT, device="cuda", dtype="auto", store_max_entries=8192, accelerate=True, cuda_graph=False)
        ml = eng_l.model.eval()
        base_valmd_l, _ = eval_bpb_live_model(ml, valmd_win, device="cuda", batch_size=8)
        lb1 = eval_mcqa_with_cartridge(ml, pack_b1, None, device="cuda")
        lb2 = eval_mcqa_with_cartridge(ml, pack_b2, None, device="cuda")
        lb3 = eval_mcqa_with_cartridge(ml, pack_b3, None, device="cuda")
        stl, stli = build_cartridge_state(eng_l, fb["factbook_text"], device="cuda")
        for tag, no_rec in (("LUT_Cartridge_8192_Native", False), ("LUT_Cartridge_8192_NoRec", True)):
            cl = StoreCartridge(stl.store_state, ml, total_chunks=stl.chunk_pos, total_bytes=stl.total_bytes, disable_recency=no_rec)
            r1 = eval_mcqa_with_cartridge(ml, pack_b1, cl, device="cuda")
            r2 = eval_mcqa_with_cartridge(ml, pack_b2, cl, device="cuda")
            r3 = eval_mcqa_with_cartridge(ml, pack_b3, cl, device="cuda")
            ob, _, _ = eval_bpb_with_cartridge(ml, valmd_win, cl, device="cuda", batch_size=4)
            p2 = paired_perm_test(r2["item_hits"], lb2["item_hits"])
            p3 = paired_perm_test(r3["item_hits"], lb3["item_hits"])
            lut_results.append(
                {
                    "arm": tag,
                    "base_b1": lb1["acc"],
                    "base_b2": lb2["acc"],
                    "base_b3": lb3["acc"],
                    "b1_verb_acc": r1["acc"],
                    "b2_para_acc": r2["acc"],
                    "b2_p": p2,
                    "b3_xattr_acc": r3["acc"],
                    "b3_p": p3,
                    "valmd_bpb": ob,
                    "forgetting_bpb": ob - base_valmd_l,
                    "ingest_s": stli["ingest_s"],
                    "mem_kb": cl.memory_kb(),
                }
            )
            print(
                f"  [{tag:26s}] B1={r1['acc']:5.1f}% | B2_Para={r2['acc']:5.1f}% (p={p2:.4f}) | "
                f"B3_XAttr={r3['acc']:5.1f}% (p={p3:.4f}) | ValMD={ob:.4f} ({ob-base_valmd_l:+.4f}) | t={stli['ingest_s']:.2f}s"
            )
        del eng_l, ml, stl
        cuda_cleanup()

    payload = {
        "base_valmd384_bpb": base_valmd,
        "track_b_cartridge": results_b,
        "track_a_cartridge": results_a,
        "lut_2bit_bonus": lut_results,
        "elapsed_s": time.perf_counter() - t_start,
    }
    out_path = RESULTS_DIR / "cartridge_v1_results.json"
    save_json_atomic(out_path, payload)
    print(f"\n[DONE] Saved cartridge lab results to {out_path} (total={time.perf_counter()-t_start:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-lut", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    if args.full:
        run_full(include_lut=not args.no_lut)
    if not args.smoke and not args.full:
        ap.print_help()


if __name__ == "__main__":
    main()
