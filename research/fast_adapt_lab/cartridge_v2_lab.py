"""
Calibrated `null_sink` + Pre-Trunk Pure-Tensor Cartridge Recall Lab
(`research/fast_adapt_lab/cartridge_v2_lab.py`).

Tests TWO clean architectural upgrades strictly on top of frozen `Calcite 85M`
(`0` edits to `calcite/`, `0` backprop, `0` external text/BM25 database):

1. `PostTrunk_Calibrated_8192`:
   Fixes the statistical-mechanics partition-function mismatch discovered in `dense_ptr.py:2255`:
   adds exact `log(N_vis / N_ref)` (`N_ref = 110`, pretrain `seq_len=512` chunk count, ZERO tuned
   parameters, ZERO peeking at `ValMD384`) to `s_null` so background noise scales `O(N)` with
   `sum_sim`. Tests whether `ValMD384` forgetting collapses from `+0.0766` -> `~0.00` and
   `A1_RepoDocs` stops degrading!

2. `PreTrunk_TensorRecall_8192` (100% Pure-Tensor Episodic Recall):
   Uses ONLY `Calcite`'s own `DensePtrV6Store` tensor keys `(k_lex, k_sem)` + calibrated `s_null`
   trigger + NMS top-K (`K = 3`) slots -> reconstructs contiguous UTF-8 byte spans losslessly
   from `cart.payload_tok` + `cart.write_byte_pos` (ZERO text strings, ZERO regex, ZERO BM25!)
   -> runs those retrieved tensor spans through all 8 `PureDP + SwiGLU` layers before the query!
   Also tests `PreTrunk_Layer0_LexOnly` (ZERO 8-layer probe pass: retrieves directly from
   `tok_emb -> sal_q -> q_lex` at Layer 0!).

3. New Ultra-Hard Anti-Cheat Probe `B4_ZeroCue_HardPara` (4-way AND 3-way Same-Entity):
   Programmatically asserts ZERO content-word overlap with ANY FactBook template except `{entity}`!
   Breaks `BM25_Top1`'s cue-word shortcut (`108/108 -> ~33%` on `B4_XAttr`) and isolates true
   8-layer semantic reasoning over retrieved memories.

Usage:
  python -X utf8 -u -m research.fast_adapt_lab.cartridge_v2_lab --smoke
  python -X utf8 -u -m research.fast_adapt_lab.cartridge_v2_lab --full
"""

from __future__ import annotations

import argparse
import math
import re
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from calcite.eval_utils import cuda_cleanup, is_lut_model, peak_vram_mb, save_json_atomic
from calcite.model import load_checkpoint
from calcite.primitives import EOS_ID, PAD_ID, fast_rms_norm

from .cartridge_lab import (
    SimpleSentenceBM25,
    StoreCartridge,
    build_b3_same_entity_items,
    build_cartridge_state,
    build_mcqa_pack,
    eval_mcqa_with_cartridge,
    make_rag_items,
    score_mcqa_from_nlls,
)
from .data_builder import save_or_load_benchmark, text_to_u16_ids
from .run_pilot import (
    BF16_CKPT,
    LUT_CKPT,
    RESULTS_DIR,
    eval_bpb_live_model,
    load_valmd384_windows,
    paired_perm_test,
)


N_REF_PRETRAIN: float = 110.0  # ~512 bytes / 4.65 bytes-per-chunk in Calcite S3 pretrain

STOP_WORDS = {
    "the", "of", "in", "for", "is", "to", "by", "at", "on", "a", "an", "with", "from",
    "into", "its", "are", "and", "or", "as", "it", "be", "this", "that",
}


# ---------------------------------------------------------------------------
# Ultra-Hard Zero-Cue Paraphrase Probes (B4_ZeroCue_4w & B4_ZeroCue_XAttr)
# ---------------------------------------------------------------------------

def build_b4_zerocue_items(fb: dict[str, Any], split: str = "test") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Constructs `B4_ZeroCue_4w` (4-way cross-entity) and `B4_ZeroCue_XAttr` (3-way same-entity)
    with ZERO content-word overlap with ANY FactBook template (programmatically asserted!).
    """
    zerocue_stems = {
        "city": "Flights bound for {name} arrive daily at ",
        "lead": "Press interviews about {name} are given by boss ",
        "alloy": "Technicians servicing {name} refilled spare tanks with ",
    }

    # Verify ZERO content-word overlap with FactBook vocabulary (excluding entity names & values)!
    # Collect template words by stripping entity/value names from FactBook sentences
    src_all = fb["test_paraphrase"] + fb["val_paraphrase"]
    entity_words = {it["entity"].lower() for it in src_all}
    value_words = {it["gold_text"].lower() for it in src_all}
    fb_words = {
        w for w in re.findall(r"[a-z]+", fb["factbook_text"].lower())
        if w not in entity_words and w not in value_words and w not in STOP_WORDS and not w.startswith("e")
    }
    # Check exact non-stopword overlap for each zerocue stem
    for attr, tmpl in zerocue_stems.items():
        stem_words = {
            w for w in re.findall(r"[a-z]+", tmpl.replace("{name}", "").lower())
            if w not in STOP_WORDS
        }
        overlap = stem_words & fb_words
        assert len(overlap) == 0, f"B4 zero-cue overlap on {attr}: {overlap}"
        # Also verify entity falls within DensePtrV6Store W_q = 40 bytes!
        sample_p = tmpl.format(name="Xxxxxxx")
        tail_from_ent = sample_p[sample_p.index("Xxxxxxx") :]
        assert len(tail_from_ent.encode("utf-8")) <= 40, f"Entity too far from end: {len(tail_from_ent)}"

    src = fb["test_paraphrase"] if split == "test" else fb["val_paraphrase"]
    items_4w: list[dict[str, Any]] = []
    by_ent: dict[str, dict[str, dict[str, Any]]] = {}
    for it in src:
        new_p = zerocue_stems[it["attr"]].format(name=it["entity"])
        assert new_p[-8:] not in fb["factbook_text"], f"8B suffix overlap: {new_p[-8:]!r}"
        it4 = {**it, "mode": "zerocue_4w", "prompt": new_p}
        items_4w.append(it4)
        by_ent.setdefault(it["entity_id"], {})[it["attr"]] = it4

    items_xattr: list[dict[str, Any]] = []
    for eid in sorted(by_ent.keys()):
        grp = by_ent[eid]
        vals = [grp["city"]["gold_text"], grp["lead"]["gold_text"], grp["alloy"]["gold_text"]]
        for a_idx, attr in enumerate(("city", "lead", "alloy")):
            base_it = grp[attr]
            items_xattr.append(
                {
                    "entity_id": eid,
                    "entity": base_it["entity"],
                    "attr": attr,
                    "mode": "zerocue_xattr",
                    "prompt": base_it["prompt"],
                    "choices": list(vals),
                    "gold_idx": a_idx,
                    "gold_text": vals[a_idx],
                }
            )
    return items_4w, items_xattr


# ---------------------------------------------------------------------------
# Pure-Tensor Span Reconstructor (From `cart.payload_tok` + `cart.write_byte_pos` ONLY!)
# ---------------------------------------------------------------------------

def reconstruct_span_from_cartridge(
    cart: StoreCartridge,
    center_slot: int,
    *,
    pre_bytes: int = 56,
    post_bytes: int = 56,
) -> np.ndarray:
    """
    Losslessly reconstructs a contiguous UTF-8 token ID span `[center_b - pre_bytes, center_b + post_bytes]`
    PURELY from the `int16` `cart.payload_tok` and `cart.write_byte_pos` tensors (ZERO text strings!).
    Because `P = 20 >= 2 * max_span(10)`, neighboring chunks overlap by >= 10 bytes -> 0 gaps!
    """
    bpos = cart.write_byte_pos[0].cpu().numpy()   # (N,)
    pay = cart.payload_tok[0].cpu().numpy()       # (N, P)
    P = pay.shape[1]
    c_b = int(bpos[center_slot])
    lo = max(0, c_b - pre_bytes)
    hi = c_b + post_bytes

    # Find all cartridge slots whose 20-byte window `[w - P + 1, w]` intersects `[lo, hi]`
    # Note: cartridge slots are monotonic in `bpos` for contiguous ingest, use exact mask for safety
    sel = np.nonzero((bpos >= lo) & (bpos - (P - 1) <= hi))[0]
    buf = np.zeros(hi - lo + 1, dtype=np.int64)
    filled = np.zeros(hi - lo + 1, dtype=bool)
    for idx in sel:
        wb = int(bpos[idx])
        toks = pay[idx]
        start_b = wb - (P - 1)
        for off in range(P):
            tv = int(toks[off])
            if tv == 0:
                continue
            gb = start_b + off
            if lo <= gb <= hi:
                buf[gb - lo] = tv
                filled[gb - lo] = True

    # Trim leading/trailing unfilled bytes & align to clean UTF-8 codepoint boundary
    nz = np.nonzero(filled)[0]
    if len(nz) == 0:
        return np.array([], dtype=np.int64)
    span = buf[int(nz[0]) : int(nz[-1]) + 1]
    # Skip leading UTF-8 continuation bytes (0x80..0xBF -> id >= 3 and ((id-3)&0xC0)==0x80)
    st = 0
    while st < len(span):
        tv = int(span[st])
        if tv >= 3 and ((tv - 3) & 0xC0) == 0x80:
            st += 1
        else:
            break
    # Drop any incomplete trailing multi-byte UTF-8 sequence
    en = len(span)
    while en > st:
        tv = int(span[en - 1])
        if tv >= 3 and ((tv - 3) & 0xC0) == 0xC0:  # leading byte with missing continuation
            en -= 1
        else:
            break
    span = span[st:en]
    # Remove zeros (if any gap occurred in evicted/sparse cartridge)
    return span[span > 0]


# ---------------------------------------------------------------------------
# Mechanism 1: Post-Trunk Calibrated `s_null` (`+ log(N_vis / N_ref)`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_posttrunk_calibrated(
    model: torch.nn.Module,
    token_ids: torch.Tensor,
    cart: StoreCartridge,
    *,
    n_ref: float = N_REF_PRETRAIN,
    extra_null_shift: float = 0.0,
    sem_boost: float = 1.0,
    return_hit_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """
    Post-trunk `StoreCartridge` forward with exact statistical-mechanics partition-function
    null-sink calibration:
      `s_null_cal = s_null + log(max(1.0, N_vis / n_ref)) + extra_null_shift`
    ZERO extra trunk passes!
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

        b_shift = int(cart.total_bytes) + int(store.min_byte_lag) + 16
        wb_all = torch.cat([(cart.write_byte_pos - b_shift).expand(B, -1), q_sctx.write_byte_pos], dim=1)
        c_off = int(cart.total_chunks)
        wc_all = torch.cat([cart.write_chunk_pos.expand(B, -1), q_sctx.write_chunk_pos + c_off], dim=1)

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

        lex_scales = F.softplus(store.lex_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        s_sem = F.softplus(store.sem_scale_logit.to(acc_dt)).clamp(0.0, 6.0) * float(sem_boost)
        null_base = store.null_bias.to(acc_dt).clamp(-4.0, 14.0)
        null_len_c = F.softplus(store.null_len_logit.to(acc_dt)).clamp(0.20, 0.90)
        gamma_rec = store._effective_gamma_rec(acc_dt)
        ptr_scale = F.softplus(store.ptr_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
        cont_scale = F.softplus(store.cont_match_logit.to(acc_dt)).clamp(0.0, 10.0)

        T_blk = 128
        mr_parts, cp_parts, ch_parts, gc_parts = [], [], [], []
        for t0 in range(0, T, T_blk):
            t1 = min(T, t0 + T_blk)
            t_len = t1 - t0
            dec_blk = dec_det[:, t0:t1]
            ql_blk = q_sctx.q_lex_all[:, t0:t1]
            cur_b = torch.arange(t0, t1, device=dev, dtype=torch.long).view(1, t_len, 1)
            slot_local = ctx.slot_idx[:, t0:t1].long()
            cur_c = (slot_local + c_off).unsqueeze(-1)
            prev1 = tok_pad3[:, t0 + 2 : t1 + 2].view(B, t_len, 1, 1)
            prev2 = tok_pad3[:, t0 + 1 : t1 + 1].view(B, t_len, 1, 1)
            prev3 = tok_pad3[:, t0:t1].view(B, t_len, 1, 1)

            cos3 = torch.bmm(ql_blk[..., :d_h], k_lex3_t)
            cos4 = torch.bmm(ql_blk[..., d_h:], k_lex4_t)
            q_sem = store._safe_unit(store.sem_q_proj(fast_rms_norm(dec_blk, store.sem_q_norm)))
            cos_sem = torch.bmm(q_sem, k_sem_t)

            vis = valid_all.unsqueeze(1) & (wb_all.unsqueeze(1) <= (cur_b - store.min_byte_lag))
            u_q_byte = torch.gather(u_q_det, 1, slot_local.unsqueeze(-1).expand(B, t_len, store.n_surp))
            q_null_n = fast_rms_norm(dec_blk, store.ptr_q_norm)
            rel_pos = (wc_all.unsqueeze(1).to(acc_dt) / cur_c.clamp(min=1).to(acc_dt)).clamp(0.0, 1.0)

            cos_sem_pos = F.softplus(6.0 * (cos_sem - 0.20)) / 6.0
            sim = lex_scales[0] * cos3 + lex_scales[1] * cos4 + s_sem * cos_sem_pos + b_slot_w

            n_vis = vis.sum(dim=-1, keepdim=True).to(acc_dt)
            has_vis = n_vis > 0.5
            q_sink_mod = 2.5 * torch.tanh(
                (store.null_q_proj(q_null_n) + store.null_u_proj((u_q_byte - 0.5).to(dec_blk.dtype))).to(acc_dt)
            )
            # EXACT partition-function scaling: + log(max(1, n_vis / n_ref)) keeps null/bg ratio O(1) at any N!
            log_scale_corr = torch.log((n_vis / float(n_ref)).clamp(min=1.0)) + float(extra_null_shift)
            s_null = null_base + q_sink_mod + null_len_c * torch.sqrt(torch.log1p(n_vis)) + log_scale_corr

            sim_m = sim.masked_fill(~vis, -1e4)
            s_max = torch.where(has_vis, sim_m.max(dim=-1, keepdim=True).values, s_null)
            m_hit = torch.maximum(s_null, s_max).detach()
            exp_null = torch.exp((s_null - m_hit).clamp(-60.0, 20.0))
            exp_sim = torch.exp((sim_m - m_hit).clamp(-60.0, 20.0)) * vis.to(acc_dt)
            sum_sim = exp_sim.sum(dim=-1, keepdim=True)
            c_hit_b = (sum_sim / (exp_null + sum_sim).clamp(min=1e-6)).clamp(0.0, 1.0)

            cos_lex_avg = 0.5 * (cos3 + cos4)
            rec_slot_gate = torch.sigmoid(1.5 * (b_slot_w + 1.0))
            match_gate = torch.sigmoid(16.0 * (cos_lex_avg - 0.24)) * rec_slot_gate
            scores_rank = sim + gamma_rec * match_gate * rel_pos

            sr_m = scores_rank.masked_fill(~vis, -1e4)
            top_vals, top_idx = torch.topk(sr_m, k=K_cur, dim=-1)
            top_vis = torch.gather(vis, -1, top_idx)
            tv_m = top_vals.masked_fill(~top_vis, -1e4)
            tv_shift = tv_m - torch.where(
                top_vis.any(dim=-1, keepdim=True), tv_m.max(dim=-1, keepdim=True).values, torch.zeros_like(s_null)
            ).detach()
            exp_top = torch.exp(tv_shift.clamp(-60.0, 20.0)) * top_vis.to(acc_dt)
            p_slot = exp_top / exp_top.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            top_flat = (top_idx + row_off).reshape(-1)
            top_tok = pay_all.reshape(B * M_tot, store.payload_len).index_select(0, top_flat).view(B, t_len, K_cur, store.payload_len)
            top_pk = ptr_all.reshape(B * M_tot, store.payload_len, store.ptr_dim).index_select(0, top_flat).view(B, t_len, K_cur, store.payload_len, store.ptr_dim)

            q_ptr = store._safe_unit(store.ptr_q_proj(q_null_n))
            ptr_logits = (q_ptr.unsqueeze(2).unsqueeze(3) * top_pk).sum(dim=-1) * ptr_scale
            top_tok_l = top_tok.long().clamp(0, store.vocab_size - 1)
            top_pad3 = F.pad(top_tok_l, (3, 0), value=0)
            prev1_raw = prev1 - 3
            prev1_is_ws = (prev1 >= 3) & ((prev1_raw == 0x20) | ((prev1_raw >= 0x09) & (prev1_raw <= 0x0D)))
            eq1_any = (top_pad3[..., 2 : 2 + store.payload_len] == prev1) & (prev1 >= 3)
            eq1 = eq1_any & (~prev1_is_ws)
            eq2 = eq1_any & (top_pad3[..., 1 : 1 + store.payload_len] == prev2) & (prev2 >= 3)
            eq3 = eq2 & (top_pad3[..., 0 : store.payload_len] == prev3) & (prev3 >= 3)
            ptr_logits = ptr_logits + cont_scale * (eq1.to(acc_dt) + 1.5 * eq2.to(acc_dt) + 2.0 * eq3.to(acc_dt))

            tok_valid = top_tok_l > 0
            ptr_m = ptr_logits.masked_fill(~tok_valid, -1e4)
            ptr_max = torch.where(tok_valid.any(dim=-1, keepdim=True), ptr_m.max(dim=-1, keepdim=True).values, ptr_m.new_zeros(())).detach()
            exp_ptr = torch.exp((ptr_m - ptr_max).clamp(-60.0, 20.0)) * tok_valid.to(acc_dt)
            p_ptr = exp_ptr / exp_ptr.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            w_kp = (p_slot.unsqueeze(-1) * p_ptr).reshape(B, t_len, K_cur * store.payload_len)
            copy_probs_b = torch.zeros(B, t_len, store.vocab_size, device=dev, dtype=acc_dt)
            copy_probs_b.scatter_add_(2, top_tok_l.reshape(B, t_len, K_cur * store.payload_len), w_kp)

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

            mr_parts.append(mem_res_b)
            cp_parts.append(copy_probs_b)
            ch_parts.append(c_hit_b)
            gc_parts.append(g_copy_b)

        mem_res = torch.cat(mr_parts, dim=1)
        copy_probs = torch.cat(cp_parts, dim=1)
        c_hit = torch.cat(ch_parts, dim=1)
        g_copy = torch.cat(gc_parts, dim=1)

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


# ---------------------------------------------------------------------------
# Mechanism 2: Pre-Trunk Pure-Tensor Cartridge Recall (`0` BP, `0` BM25, `0` Text DB!)
# ---------------------------------------------------------------------------

class PreTrunkTensorRecall:
    """
    100% Pure-Tensor Pre-Trunk Episodic Recall from a frozen `StoreCartridge`:
      1. Encodes query prompt using `Calcite`'s own `DensePtrV6Store` query keys:
         - `mode="layer0_lex"`: ONLY `tok_emb -> byte_chunker.encode_to_chunks -> sal_q -> q_lex`
           (ZERO 8-layer probe pass! ~0.2ms on GPU!)
         - `mode="lex_sem"`   : full `(q_lex, q_sem)` probe via `DensePtrV6Store`!
      2. Dot-products against all `N` cartridge slots (`k_lex`, optional `k_sem`) -> checks
         calibrated null-sink margin (`s_max - s_null_cal > margin_tau`)!
         - If BELOW threshold -> skips recall completely (`0.0000` forgetting & `0` extra trunk FLOPs!).
         - If ABOVE threshold -> selects top-`K` (`K = 3`) NMS-deduplicated slots (`|bpos_a - bpos_b| >= nms_bytes`)
           -> reconstructs contiguous UTF-8 byte spans PURELY from `cart.payload_tok` + `cart.write_byte_pos`
           -> feeds `[EOS_ID, span_1, EOS_ID, ..., EOS_ID, query]` through `Calcite 85M`'s 8 reasoning layers!
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cart: StoreCartridge,
        *,
        mode: str = "layer0_lex",
        top_k: int = 3,
        nms_bytes: int = 64,
        pre_bytes: int = 48,
        post_bytes: int = 48,
        n_ref: float = N_REF_PRETRAIN,
        margin_tau: float = 0.0,
    ):
        assert mode in ("layer0_lex", "lex_sem")
        self.model = model
        self.cart = cart
        self.mode = mode
        self.top_k = int(top_k)
        self.nms_bytes = int(nms_bytes)
        self.pre_bytes = int(pre_bytes)
        self.post_bytes = int(post_bytes)
        self.n_ref = float(n_ref)
        self.margin_tau = float(margin_tau)

        store = model.semantic_store
        assert store is not None
        d_h = store.lex_dim_per_head
        k_lex_acc = cart.k_lex[0].float()  # (N, 2*d_h)
        self.k_lex3_t = k_lex_acc[:, :d_h].T.contiguous()  # (d_h, N)
        self.k_lex4_t = k_lex_acc[:, d_h:].T.contiguous()  # (d_h, N)
        self.k_sem_t = cart.k_sem[0].float().T.contiguous()  # (sem_dim, N)
        self.b_slot = cart.b_slot[0].float()               # (N,)
        self.bpos_np = cart.write_byte_pos[0].cpu().numpy()

    @torch.no_grad()
    def _query_scores(self, prompt_ids_list: list[np.ndarray], device: str = "cuda") -> tuple[np.ndarray, np.ndarray]:
        """
        Computes pure-tensor similarity scores `(B, N_slots)` and calibrated thresholds `(B,)`
        at the final byte of each prompt!
        """
        m = self.model
        store = m.semantic_store
        assert store is not None
        B = len(prompt_ids_list)
        lens = [len(p) for p in prompt_ids_list]
        max_l = max(lens)
        mat = np.full((B, max_l), PAD_ID, dtype=np.int64)
        for i, p in enumerate(prompt_ids_list):
            mat[i, : len(p)] = p
        x = torch.from_numpy(mat).to(device=device, dtype=torch.long)
        last_idx = torch.tensor([l - 1 for l in lens], device=device, dtype=torch.long)
        b_arange = torch.arange(B, device=device, dtype=torch.long)
        use_amp = (m.tok_emb.weight.dtype == torch.bfloat16) and (device == "cuda")
        acc_dt = torch.float32
        d_h = store.lex_dim_per_head
        W_q = store.query_win

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            e_tok = m.tok_emb(x)
            z_in, h_lex_chunk, ctx = m.byte_chunker.encode_to_chunks(e_tok, x)
            # Layer-0 lexical query (NO 8-layer backbone needed!)
            h_b_det = ctx.h_byte.detach()
            w_sal_q = torch.sigmoid(store.sal_q_fc2(F.silu(store.sal_q_fc1(store.sal_q_norm(h_b_det)))))
            u3, u4 = store._ngram_vecs_batch(x, h_b_det.dtype)
            z_q = torch.cat((w_sal_q[..., 0:1].to(h_b_det.dtype) * u3, w_sal_q[..., 1:2].to(h_b_det.dtype) * u4), dim=-1)
            pool_q = F.avg_pool1d(
                F.pad(z_q.to(acc_dt).transpose(1, 2), (W_q - 1, 0), value=0.0),
                kernel_size=W_q,
                stride=1,
            ).transpose(1, 2)
            pq_last = pool_q[b_arange, last_idx]  # (B, 2*d_h)
            ql3 = store._safe_unit(pq_last[:, :d_h])
            ql4 = store._safe_unit(pq_last[:, d_h:])

            lex_scales = F.softplus(store.lex_scale_logit.to(acc_dt)).clamp(2.0, 24.0)
            s_sem = F.softplus(store.sem_scale_logit.to(acc_dt)).clamp(0.0, 6.0)
            null_base = store.null_bias.to(acc_dt).clamp(-4.0, 14.0)
            null_len_c = F.softplus(store.null_len_logit.to(acc_dt)).clamp(0.20, 0.90)

            cos3 = ql3 @ self.k_lex3_t.to(device)
            cos4 = ql4 @ self.k_lex4_t.to(device)
            sim = lex_scales[0] * cos3 + lex_scales[1] * cos4 + self.b_slot.to(device).unsqueeze(0)

            n_vis = float(self.cart.n_slots)
            log_corr = math.log(max(1.0, n_vis / self.n_ref))
            s_null = null_base + null_len_c * math.sqrt(math.log1p(n_vis)) + log_corr

            if self.mode == "lex_sem":
                h, q_surps, _ = m._forward_p4b_core(z_in, h_lex_chunk, x, ctx.gather_pos, ctx.valid_chunk)
                dec_pre = m.byte_chunker.decode_pre_mlp(h, ctx)
                dec_last = dec_pre[b_arange, last_idx].detach()
                q_sem = store._safe_unit(store.sem_q_proj(fast_rms_norm(dec_last, store.sem_q_norm)))
                cos_sem = q_sem @ self.k_sem_t.to(device)
                cos_sem_pos = F.softplus(6.0 * (cos_sem - 0.20)) / 6.0
                sim = sim + s_sem * cos_sem_pos

                u_q_stack = torch.stack(q_surps, dim=-1).detach().to(acc_dt)
                slot_last = ctx.slot_idx[b_arange, last_idx].long()
                u_q_last = u_q_stack[b_arange, slot_last]
                q_null_n = fast_rms_norm(dec_last, store.ptr_q_norm)
                q_sink_mod = 2.5 * torch.tanh(
                    (store.null_q_proj(q_null_n) + store.null_u_proj((u_q_last - 0.5).to(dec_last.dtype))).to(acc_dt)
                ).squeeze(-1)
                thresh = s_null + q_sink_mod + self.margin_tau
            else:
                thresh = torch.full((B,), float(s_null.item()) + self.margin_tau, device=device, dtype=acc_dt)

        return sim.cpu().numpy(), thresh.cpu().numpy()

    def retrieve_prefixes(
        self,
        prompt_ids_list: list[np.ndarray],
        *,
        device: str = "cuda",
        batch_size: int = 32,
    ) -> tuple[list[np.ndarray], dict[str, float]]:
        """
        Returns per-prompt reconstructed pure-tensor memory prefix (empty array if gated off!)
        plus trigger statistics (`trigger_rate`, `mean_margin`, `recall_ms_per_query`).
        """
        t0 = time.perf_counter()
        prefixes: list[np.ndarray] = []
        n_trig = 0
        margins: list[float] = []

        for s in range(0, len(prompt_ids_list), batch_size):
            batch_p = prompt_ids_list[s : s + batch_size]
            sims, thresh = self._query_scores(batch_p, device=device)
            for i in range(len(batch_p)):
                row = sims[i]
                th = float(thresh[i])
                top_cand = np.argsort(-row)[:64]
                s_max = float(row[top_cand[0]])
                margins.append(s_max - th)
                if s_max <= th:
                    prefixes.append(np.array([], dtype=np.int64))
                    continue
                n_trig += 1
                chosen: list[int] = []
                for idx in top_cand:
                    idx_i = int(idx)
                    if float(row[idx_i]) <= th - 1.5 and len(chosen) >= 1:
                        break
                    bp = int(self.bpos_np[idx_i])
                    if all(abs(bp - int(self.bpos_np[c])) >= self.nms_bytes for c in chosen):
                        chosen.append(idx_i)
                        if len(chosen) >= self.top_k:
                            break
                # Reconstruct pure-tensor byte spans from `cart.payload_tok`!
                parts: list[np.ndarray] = []
                for slot_i in chosen:
                    sp = reconstruct_span_from_cartridge(
                        self.cart, slot_i, pre_bytes=self.pre_bytes, post_bytes=self.post_bytes
                    )
                    if len(sp) > 0:
                        parts.append(sp)
                        parts.append(np.array([EOS_ID], dtype=np.int64))
                prefixes.append(np.concatenate(parts) if parts else np.array([], dtype=np.int64))

        elapsed = time.perf_counter() - t0
        return prefixes, {
            "trigger_rate": float(n_trig) / float(max(1, len(prompt_ids_list))),
            "mean_margin": float(np.mean(margins)),
            "recall_s": float(elapsed),
            "recall_ms_per_q": float(elapsed * 1000.0) / float(max(1, len(prompt_ids_list))),
        }


@torch.no_grad()
def eval_mcqa_pretrunk(
    model: torch.nn.Module,
    items: list[dict[str, Any]],
    retriever: PreTrunkTensorRecall,
    *,
    device: str = "cuda",
    batch_size: int = 16,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Evaluates MCQA using pure-tensor pre-trunk episodic recall into Calcite's 8 layers."""
    prompt_ids_list = [
        np.concatenate([[EOS_ID], text_to_u16_ids(it["prompt"], add_eos=False)]).astype(np.int64)
        for it in items
    ]
    prefixes, rstats = retriever.retrieve_prefixes(prompt_ids_list, device=device)

    n_choices = len(items[0]["choices"])
    seqs: list[np.ndarray] = []
    ans_starts: list[int] = []
    ans_lens: list[int] = []
    gold_indices: list[int] = []

    for it, p_ids, pref in zip(items, prompt_ids_list, prefixes):
        gold_indices.append(int(it["gold_idx"]))
        full_p = np.concatenate([[EOS_ID], pref, p_ids[1:]]) if len(pref) > 0 else p_ids
        for ch in it["choices"]:
            c_ids = text_to_u16_ids(ch, add_eos=False).astype(np.int64)
            seq = np.concatenate([full_p, c_ids])
            seqs.append(seq)
            ans_starts.append(int(len(full_p) - 1))  # y = seq[1:] shifts by 1
            ans_lens.append(int(len(c_ids)))

    max_len = max(len(s) for s in seqs)
    mat = np.full((len(seqs), max_len), PAD_ID, dtype=np.int64)
    for i, s in enumerate(seqs):
        mat[i, : len(s)] = s

    pack = {
        "seqs": mat,
        "ans_starts": np.asarray(ans_starts, dtype=np.int64),
        "ans_lens": np.asarray(ans_lens, dtype=np.int64),
        "gold_indices": np.asarray(gold_indices, dtype=np.int64),
        "n_items": len(items),
        "n_choices": n_choices,
    }
    res = eval_mcqa_with_cartridge(model, pack, None, device=device, batch_size=batch_size)
    return res, rstats


@torch.no_grad()
def eval_bpb_posttrunk_cal(
    model: torch.nn.Module,
    windows: np.ndarray,
    cart: StoreCartridge,
    *,
    n_ref: float = N_REF_PRETRAIN,
    extra_null_shift: float = 0.0,
    device: str = "cuda",
    batch_size: int = 4,
) -> tuple[float, np.ndarray, dict[str, float]]:
    n_win = int(windows.shape[0])
    inv_ln2 = 1.0 / math.log(2.0)
    win_bpbs: list[float] = []
    c_hits, g_copies = [], []
    for s in range(0, n_win, batch_size):
        e = min(n_win, s + batch_size)
        blk = torch.from_numpy(windows[s:e]).to(device=device, dtype=torch.long)
        xb, yb = blk[:, :-1], blk[:, 1:]
        lg, hst = forward_posttrunk_calibrated(
            model, xb, cart, n_ref=n_ref, extra_null_shift=extra_null_shift, return_hit_stats=True
        )
        c_hits.append(hst["mean_c_hit"])
        g_copies.append(hst["mean_g_copy"])
        nll = F.cross_entropy(
            lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=PAD_ID, reduction="none"
        ).view(e - s, -1)
        mask = (yb != PAD_ID).float()
        win_bpbs.extend((((nll * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)) * inv_ln2).cpu().tolist())
    arr = np.asarray(win_bpbs, dtype=np.float64)
    return float(arr.mean()), arr, {"mean_c_hit": float(np.mean(c_hits)), "mean_g_copy": float(np.mean(g_copies))}


@torch.no_grad()
def eval_bpb_pretrunk_windows(
    model: torch.nn.Module,
    windows: np.ndarray,
    retriever: PreTrunkTensorRecall,
    *,
    probe_prefix_bytes: int = 96,
    device: str = "cuda",
    batch_size: int = 8,
) -> tuple[float, np.ndarray, dict[str, float]]:
    """
    Evaluates causal BPB on `(N_win, L+1)` windows using Pre-Trunk TensorRecall:
    uses ONLY the first `probe_prefix_bytes` of each window to query the cartridge
    (causally predicting the remaining bytes — or gated off when below `s_null_cal`!).
    On windows where gate is OFF, scores the EXACT unmodified base model (`0.0000` diff!).
    """
    # Query using first `probe_prefix_bytes` of each window (strictly causal for bytes >= probe_prefix_bytes!)
    # For fair comparison on full 512B windows, we evaluate ONLY bytes >= probe_prefix_bytes when triggered,
    # OR query once per window on first `probe_prefix_bytes` and score bytes `0..probe-1` unmodified + `probe..L-1` with prefix!
    n_win, seq_p1 = windows.shape
    L = seq_p1 - 1
    use_amp = (model.tok_emb.weight.dtype == torch.bfloat16) and (device == "cuda")
    inv_ln2 = 1.0 / math.log(2.0)

    probes = [windows[i, :probe_prefix_bytes].astype(np.int64) for i in range(n_win)]
    prefixes, rstats = retriever.retrieve_prefixes(probes, device=device)

    win_bpbs = np.zeros(n_win, dtype=np.float64)
    # Batch non-triggered windows directly (0 extra FLOPs!)
    off_idx = [i for i, p in enumerate(prefixes) if len(p) == 0]
    on_idx = [i for i, p in enumerate(prefixes) if len(p) > 0]

    for s in range(0, len(off_idx), batch_size):
        sub = off_idx[s : s + batch_size]
        blk = torch.from_numpy(windows[sub]).to(device=device, dtype=torch.long)
        xb, yb = blk[:, :-1], blk[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg = model(xb)
        nll = F.cross_entropy(
            lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=PAD_ID, reduction="none"
        ).view(len(sub), L)
        mask = (yb != PAD_ID).float()
        bpbs = (((nll * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)) * inv_ln2).cpu().numpy()
        for k, idx in enumerate(sub):
            win_bpbs[idx] = float(bpbs[k])

    # Triggered windows: bytes [0..probe-1] scored unmodified; bytes [probe..L-1] scored with retrieved prefix!
    for s in range(0, len(on_idx), max(1, batch_size // 2)):
        sub = on_idx[s : s + max(1, batch_size // 2)]
        # Unmodified prefix portion [0..probe_prefix_bytes-1]
        blk_raw = torch.from_numpy(windows[sub]).to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg_raw = model(blk_raw[:, :probe_prefix_bytes])
        y_pre = blk_raw[:, 1 : probe_prefix_bytes + 1]
        nll_pre = F.cross_entropy(
            lg_raw.float().reshape(-1, lg_raw.size(-1)), y_pre.reshape(-1), ignore_index=PAD_ID, reduction="none"
        ).view(len(sub), probe_prefix_bytes)

        # Augmented suffix portion [probe_prefix_bytes..L-1]
        seqs = []
        offsets = []
        for idx in sub:
            pref = prefixes[idx]
            full = np.concatenate([[EOS_ID], pref, windows[idx]])
            seqs.append(full)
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
            # Targets for positions `probe_prefix_bytes .. L-1` in original window
            y_tail = t_mat[k, off + probe_prefix_bytes + 1 : off + L + 1]
            lp_tail = lp_aug[k, off + probe_prefix_bytes : off + L]
            nll_tail = -lp_tail[torch.arange(len(y_tail), device=device), y_tail]
            # Combine exact causal NLL over all L tokens!
            tot_nll = float(nll_pre[k].sum().item()) + float(nll_tail.sum().item())
            win_bpbs[idx] = (tot_nll / float(L)) * inv_ln2

    return float(win_bpbs.mean()), win_bpbs, rstats


@torch.no_grad()
def eval_mcqa_posttrunk_cal(
    model: torch.nn.Module,
    pack: dict[str, Any],
    cart: StoreCartridge,
    *,
    n_ref: float = N_REF_PRETRAIN,
    extra_null_shift: float = 0.0,
    sem_boost: float = 1.0,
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
    mean_nlls, first_nlls, c_hits = [], [], []
    for s in range(0, n_seq, batch_size):
        e = min(n_seq, s + batch_size)
        blk = torch.from_numpy(seqs[s:e]).to(device=device, dtype=torch.long)
        xb, yb = blk[:, :-1], blk[:, 1:]
        lg, hst = forward_posttrunk_calibrated(
            model, xb, cart, n_ref=n_ref, extra_null_shift=extra_null_shift, sem_boost=sem_boost, return_hit_stats=True
        )
        c_hits.append(hst["mean_c_hit"])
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
    res["mean_c_hit"] = float(np.mean(c_hits))
    return res


# ---------------------------------------------------------------------------
# Smoke & Invariant Verification
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    print("=== CARTRIDGE V2 SMOKE & INVARIANT CHECKS ===")
    bench = save_or_load_benchmark(False)
    fb = bench["b"]
    b4_4w, b4_xa = build_b4_zerocue_items(fb, "test")
    print(f"[INV-1] B4_ZeroCue built & 0-word-overlap verified: 4w={len(b4_4w)}, xattr={len(b4_xa)}")
    print(f"        Sample B4 prompt: {b4_4w[0]['prompt']!r}")

    # Verify BM25_Top1 loses its cue-word shortcut on B4_ZeroCue!
    bm25 = SimpleSentenceBM25(fb["factbook_text"])
    exact_hits = sum(1 for it in b4_4w if it["gold_text"] in bm25.retrieve(it["prompt"], top_k=1)[0])
    ent_hits = sum(1 for it in b4_4w if it["entity"] in bm25.retrieve(it["prompt"], top_k=1)[0])
    print(f"[INV-2] BM25_Top1 on B4_ZeroCue: same_entity={ent_hits}/108, exact_gold_sentence={exact_hits}/108 (expected ~36/108 = 33%!)")

    # Verify 100% lossless pure-tensor span reconstruction from `cart.payload_tok`!
    cuda_cleanup()
    eng, _ = load_checkpoint(BF16_CKPT, device="cuda", dtype="bf16", store_max_entries=8192, accelerate=True, cuda_graph=False)
    m = eng.model.eval()
    st_fb, stats = build_cartridge_state(eng, fb["factbook_text"], device="cuda")
    cart = StoreCartridge(st_fb.store_state, m, total_chunks=st_fb.chunk_pos, total_bytes=st_fb.total_bytes)

    fb_ids = np.concatenate([[EOS_ID], text_to_u16_ids(fb["factbook_text"], add_eos=True)]).astype(np.int64)
    # Check 10 arbitrary middle slots for exact byte-for-byte match with source stream!
    exact_matches = 0
    for slot in (50, 200, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000):
        sp = reconstruct_span_from_cartridge(cart, slot, pre_bytes=48, post_bytes=48)
        # Verify `sp` occurs verbatim as a contiguous slice of `fb_ids`!
        raw_sp = bytes((int(t) - 3) for t in sp if int(t) >= 3)
        if raw_sp.decode("utf-8", errors="strict") in fb["factbook_text"]:
            exact_matches += 1
    assert exact_matches == 10, f"Span reconstruction had gaps: {exact_matches}/10"
    print(f"[INV-3] Pure-tensor span reconstruction from `cart.payload_tok`: {exact_matches}/10 exact 0-gap UTF-8 matches!")

    # Verify PreTrunkTensorRecall smoke on 5 B4 queries
    ret = PreTrunkTensorRecall(m, cart, mode="layer0_lex", top_k=3)
    res_s, rstat = eval_mcqa_pretrunk(m, b4_4w[:8], ret, device="cuda")
    print(f"[INV-4] PreTrunk(layer0_lex) smoke on 8 B4_ZeroCue items: acc={res_s['acc']:.1f}%, trigger={rstat['trigger_rate']:.2f}, {rstat['recall_ms_per_q']:.2f} ms/q")
    del eng, m
    cuda_cleanup()
    print("=== CARTRIDGE V2 SMOKE PASSED ===")


# ---------------------------------------------------------------------------
# Full Suite
# ---------------------------------------------------------------------------

def run_full(include_lut: bool = True) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bench = save_or_load_benchmark(False)
    fb = bench["b"]
    valmd_win = load_valmd384_windows(seq_len=512, n_windows=384)

    items_b1 = fb["test_verbatim"]
    items_b2 = fb["test_paraphrase"]
    items_b3 = build_b3_same_entity_items(fb, "test")
    items_b4_4w, items_b4_xa = build_b4_zerocue_items(fb, "test")

    pack_b1 = build_mcqa_pack(items_b1)
    pack_b2 = build_mcqa_pack(items_b2)
    pack_b3 = build_mcqa_pack(items_b3)
    pack_b4_4w = build_mcqa_pack(items_b4_4w)
    pack_b4_xa = build_mcqa_pack(items_b4_xa)

    # Calibrate `margin_tau` ONLY on val_paraphrase + A1_val (NEVER touching ValMD384 or test!)
    val_b4_4w, _ = build_b4_zerocue_items(fb, "val")
    a1_val_probes = [bench["a1"]["val_windows"][i, :96].astype(np.int64) for i in range(32)]

    t_start = time.perf_counter()
    cuda_cleanup()
    eng, _ = load_checkpoint(BF16_CKPT, device="cuda", dtype="bf16", store_max_entries=8192, accelerate=True, cuda_graph=False)
    m = eng.model.eval()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = m(torch.from_numpy(valmd_win[:4, :-1]).to("cuda", dtype=torch.long))
    torch.cuda.synchronize()

    base_valmd, _ = eval_bpb_live_model(m, valmd_win, device="cuda", batch_size=8)
    st_fb, stats_fb = build_cartridge_state(eng, fb["factbook_text"], device="cuda")
    cart_fb = StoreCartridge(st_fb.store_state, m, total_chunks=st_fb.chunk_pos, total_bytes=st_fb.total_bytes)

    # Zero-peeking calibration of `margin_tau` using val facts vs unrelated A1_val!
    val_prompts = [np.concatenate([[EOS_ID], text_to_u16_ids(it["prompt"], add_eos=False)]).astype(np.int64) for it in val_b4_4w]
    cal_taus: dict[str, float] = {}
    for mode in ("layer0_lex", "lex_sem"):
        probe_ret = PreTrunkTensorRecall(m, cart_fb, mode=mode, top_k=3, margin_tau=0.0)
        s_pos, th_pos = probe_ret._query_scores(val_prompts, device="cuda")
        s_neg, th_neg = probe_ret._query_scores(a1_val_probes, device="cuda")
        m_pos = s_pos.max(axis=1) - th_pos
        m_neg = s_neg.max(axis=1) - th_neg
        # Midpoint between 95th percentile of unrelated A1_val margins and 10th percentile of FactBook val margins
        neg_p95 = float(np.quantile(m_neg, 0.95))
        pos_p10 = float(np.quantile(m_pos, 0.10))
        tau_opt = 0.5 * (neg_p95 + pos_p10) if pos_p10 > neg_p95 else neg_p95 + 0.5
        cal_taus[mode] = tau_opt
        print(f"[CAL {mode:10s}] val_FactBook margin p10/med={pos_p10:+.2f}/{np.median(m_pos):+.2f} | A1_val(OOD) p95/max={neg_p95:+.2f}/{m_neg.max():+.2f} -> tau={tau_opt:+.2f}")

    print("\n================ TRACK B FULL COMPARISON (incl. ZERO-CUE B4_HardPara) ================")
    rows_b: list[dict[str, Any]] = []

    def _rec(arm: str, kind: str, r1, r2, r3, r4w, r4x, valmd: float, base_h, extra: dict[str, Any] | None = None):
        p2 = 1.0 if base_h is None else paired_perm_test(r2["item_hits"], base_h[1])
        p3 = 1.0 if base_h is None else paired_perm_test(r3["item_hits"], base_h[2])
        p4w = 1.0 if base_h is None else paired_perm_test(r4w["item_hits"], base_h[3])
        p4x = 1.0 if base_h is None else paired_perm_test(r4x["item_hits"], base_h[4])
        row = {
            "arm": arm, "kind": kind,
            "b1_verb": r1["acc"], "b2_para": r2["acc"], "b2_p": p2,
            "b3_xattr": r3["acc"], "b3_p": p3,
            "b4_zc_4w": r4w["acc"], "b4_zc_4w_p": p4w,
            "b4_zc_xattr": r4x["acc"], "b4_zc_xattr_p": p4x,
            "valmd_bpb": valmd, "forgetting_bpb": valmd - base_valmd,
            "extra": extra or {},
        }
        rows_b.append(row)
        print(
            f"  [{arm:28s}] B1={r1['acc']:5.1f}% | B2={r2['acc']:5.1f}% | B3_XA={r3['acc']:5.1f}% | "
            f"B4_ZC4w={r4w['acc']:5.1f}% (p={p4w:.4f}) | B4_ZCXA={r4x['acc']:5.1f}% (p={p4x:.4f}) | "
            f"ValMD={valmd:.4f} ({valmd-base_valmd:+.4f})"
        )

    # 0. Base_Frozen
    b1 = eval_mcqa_with_cartridge(m, pack_b1, None, device="cuda")
    b2 = eval_mcqa_with_cartridge(m, pack_b2, None, device="cuda")
    b3 = eval_mcqa_with_cartridge(m, pack_b3, None, device="cuda")
    b4w = eval_mcqa_with_cartridge(m, pack_b4_4w, None, device="cuda")
    b4x = eval_mcqa_with_cartridge(m, pack_b4_xa, None, device="cuda")
    base_h = (b1["item_hits"], b2["item_hits"], b3["item_hits"], b4w["item_hits"], b4x["item_hits"])
    _rec("Base_Frozen", "base", b1, b2, b3, b4w, b4x, base_valmd, None)

    # 1. PostTrunk Uncalibrated (reference from v1)
    r1 = eval_mcqa_posttrunk_cal(m, pack_b1, cart_fb, n_ref=1e9, device="cuda")  # log(1)=0 -> exact uncalibrated!
    r2 = eval_mcqa_posttrunk_cal(m, pack_b2, cart_fb, n_ref=1e9, device="cuda")
    r3 = eval_mcqa_posttrunk_cal(m, pack_b3, cart_fb, n_ref=1e9, device="cuda")
    r4w = eval_mcqa_posttrunk_cal(m, pack_b4_4w, cart_fb, n_ref=1e9, device="cuda")
    r4x = eval_mcqa_posttrunk_cal(m, pack_b4_xa, cart_fb, n_ref=1e9, device="cuda")
    ov, _, oh = eval_bpb_posttrunk_cal(m, valmd_win, cart_fb, n_ref=1e9, device="cuda")
    _rec("PostTrunk_8192_Uncal", "post_uncal", r1, r2, r3, r4w, r4x, ov, base_h, {"valmd_hit": oh["mean_c_hit"]})

    # 2. PostTrunk Calibrated (`+ log(N_vis / 110)` — 0 tuned params!)
    r1 = eval_mcqa_posttrunk_cal(m, pack_b1, cart_fb, n_ref=N_REF_PRETRAIN, device="cuda")
    r2 = eval_mcqa_posttrunk_cal(m, pack_b2, cart_fb, n_ref=N_REF_PRETRAIN, device="cuda")
    r3 = eval_mcqa_posttrunk_cal(m, pack_b3, cart_fb, n_ref=N_REF_PRETRAIN, device="cuda")
    r4w = eval_mcqa_posttrunk_cal(m, pack_b4_4w, cart_fb, n_ref=N_REF_PRETRAIN, device="cuda")
    r4x = eval_mcqa_posttrunk_cal(m, pack_b4_xa, cart_fb, n_ref=N_REF_PRETRAIN, device="cuda")
    ov, _, oh = eval_bpb_posttrunk_cal(m, valmd_win, cart_fb, n_ref=N_REF_PRETRAIN, device="cuda")
    _rec("PostTrunk_8192_LogNCal", "post_cal", r1, r2, r3, r4w, r4x, ov, base_h, {"valmd_hit": oh["mean_c_hit"]})

    # 3. PreTrunk Pure-Tensor Recall (Layer-0 LexOnly AND Lex+Sem, both pure `log(N)` tau=0 AND val-calibrated tau!)
    for mode, use_cal_tau, tag in (
        ("layer0_lex", False, "PreTrunk_L0Lex_8192_Raw"),
        ("layer0_lex", True,  "PreTrunk_L0Lex_8192_Cal"),
        ("lex_sem",    True,  "PreTrunk_LexSem_8192_Cal"),
    ):
        tau = cal_taus[mode] if use_cal_tau else 0.0
        ret = PreTrunkTensorRecall(m, cart_fb, mode=mode, top_k=3, nms_bytes=64, pre_bytes=48, post_bytes=48, margin_tau=tau)
        r1, s1 = eval_mcqa_pretrunk(m, items_b1, ret, device="cuda")
        r2, s2 = eval_mcqa_pretrunk(m, items_b2, ret, device="cuda")
        r3, s3 = eval_mcqa_pretrunk(m, items_b3, ret, device="cuda")
        r4w, s4w = eval_mcqa_pretrunk(m, items_b4_4w, ret, device="cuda")
        r4x, s4x = eval_mcqa_pretrunk(m, items_b4_xa, ret, device="cuda")
        ov, _, os_ = eval_bpb_pretrunk_windows(m, valmd_win, ret, device="cuda")
        _rec(
            tag, "pretrunk_tensor", r1, r2, r3, r4w, r4x, ov, base_h,
            {
                "mode": mode, "tau": tau,
                "b4_trigger": s4w["trigger_rate"], "b4_ms_q": s4w["recall_ms_per_q"],
                "valmd_trigger": os_["trigger_rate"], "cart_kb": cart_fb.memory_kb(), "ingest_s": stats_fb["ingest_s"],
            },
        )

    # 4. Honest Text-RAG Canaries (`BM25_Top1` and `BM25_Top3`) on ALL 5 probes including B4_ZeroCue!
    bm25 = SimpleSentenceBM25(fb["factbook_text"])
    for tk in (1, 3):
        r1 = eval_mcqa_with_cartridge(m, build_mcqa_pack(make_rag_items(items_b1, bm25, tk)), None, device="cuda")
        r2 = eval_mcqa_with_cartridge(m, build_mcqa_pack(make_rag_items(items_b2, bm25, tk)), None, device="cuda")
        r3 = eval_mcqa_with_cartridge(m, build_mcqa_pack(make_rag_items(items_b3, bm25, tk)), None, device="cuda")
        r4w = eval_mcqa_with_cartridge(m, build_mcqa_pack(make_rag_items(items_b4_4w, bm25, tk)), None, device="cuda")
        r4x = eval_mcqa_with_cartridge(m, build_mcqa_pack(make_rag_items(items_b4_xa, bm25, tk)), None, device="cuda")
        _rec(f"Canary_BM25_RAG_Top{tk}", "canary_rag", r1, r2, r3, r4w, r4x, base_valmd, base_h, {"top_k": tk})

    # 5. Track A: verify `PostTrunk_LogNCal` fixes `A1_RepoDocs` degradation & `ValMD` hit rate!
    print("\n================ TRACK A: LOG(N)-CALIBRATED POST-TRUNK CARTRIDGE ================")
    rows_a: dict[str, Any] = {}
    for dk in ("a1", "a2"):
        dom = bench[dk]
        base_t, base_t_arr = eval_bpb_live_model(m, dom["test_windows"], device="cuda", batch_size=8)
        st_d, st_info = build_cartridge_state(eng, dom["adapt_windows"], device="cuda")
        cart_d = StoreCartridge(st_d.store_state, m, total_chunks=st_d.chunk_pos, total_bytes=st_d.total_bytes)
        t_u, _, hu = eval_bpb_posttrunk_cal(m, dom["test_windows"], cart_d, n_ref=1e9, device="cuda")
        o_u, _, ohu = eval_bpb_posttrunk_cal(m, valmd_win, cart_d, n_ref=1e9, device="cuda")
        t_c, arr_c, hc = eval_bpb_posttrunk_cal(m, dom["test_windows"], cart_d, n_ref=N_REF_PRETRAIN, device="cuda")
        o_c, _, ohc = eval_bpb_posttrunk_cal(m, valmd_win, cart_d, n_ref=N_REF_PRETRAIN, device="cuda")
        pv = paired_perm_test(arr_c, base_t_arr)
        rows_a[dk] = {
            "domain": dom["name"], "base": base_t,
            "uncal_test": t_u, "uncal_valmd_forg": o_u - base_valmd, "uncal_valmd_hit": ohu["mean_c_hit"],
            "cal_test": t_c, "cal_delta": t_c - base_t, "cal_p": pv,
            "cal_valmd_forg": o_c - base_valmd, "cal_valmd_hit": ohc["mean_c_hit"], "cal_test_hit": hc["mean_c_hit"],
        }
        print(
            f"  [{dom['name']:18s}] Base={base_t:.4f} | Uncal={t_u:.4f} (ValMD {o_u-base_valmd:+.4f}, hit={ohu['mean_c_hit']:.3f}) -> "
            f"LogNCal={t_c:.4f} ({t_c-base_t:+.4f}, p={pv:.4f} | ValMD {o_c-base_valmd:+.4f}, hit={ohc['mean_c_hit']:.3f})"
        )
        del st_d, cart_d
        cuda_cleanup()

    del eng, m, st_fb, cart_fb
    cuda_cleanup()

    # 6. Bonus: Flagship 32.17 MiB 2-bit LUT (`PreTrunk_L0Lex_8192_Cal` on ALL 5 Track B probes + ValMD384!)
    lut_rows: list[dict[str, Any]] = []
    if include_lut:
        print("\n================ BONUS: 32.17 MiB 2-BIT LUT FLAGSHIP PRE-TRUNK TENSOR CARTRIDGE ================")
        eng_l, _ = load_checkpoint(LUT_CKPT, device="cuda", dtype="auto", store_max_entries=8192, accelerate=True, cuda_graph=False)
        ml = eng_l.model.eval()
        base_vl, _ = eval_bpb_live_model(ml, valmd_win, device="cuda", batch_size=8)
        stl, stli = build_cartridge_state(eng_l, fb["factbook_text"], device="cuda")
        cl = StoreCartridge(stl.store_state, ml, total_chunks=stl.chunk_pos, total_bytes=stl.total_bytes)

        # Calibrate tau strictly on val facts + A1_val
        p_ret = PreTrunkTensorRecall(ml, cl, mode="layer0_lex", top_k=3, margin_tau=0.0)
        sp, tp = p_ret._query_scores(val_prompts, device="cuda")
        sn, tn = p_ret._query_scores(a1_val_probes, device="cuda")
        neg95 = float(np.quantile(sn.max(axis=1) - tn, 0.95))
        pos10 = float(np.quantile(sp.max(axis=1) - tp, 0.10))
        tau_l = 0.5 * (neg95 + pos10) if pos10 > neg95 else neg95 + 0.5

        lb1 = eval_mcqa_with_cartridge(ml, pack_b1, None, device="cuda")
        lb2 = eval_mcqa_with_cartridge(ml, pack_b2, None, device="cuda")
        lb3 = eval_mcqa_with_cartridge(ml, pack_b3, None, device="cuda")
        lb4w = eval_mcqa_with_cartridge(ml, pack_b4_4w, None, device="cuda")
        lb4x = eval_mcqa_with_cartridge(ml, pack_b4_xa, None, device="cuda")

        ret_l = PreTrunkTensorRecall(ml, cl, mode="layer0_lex", top_k=3, nms_bytes=64, pre_bytes=48, post_bytes=48, margin_tau=tau_l)
        r1, _ = eval_mcqa_pretrunk(ml, items_b1, ret_l, device="cuda")
        r2, _ = eval_mcqa_pretrunk(ml, items_b2, ret_l, device="cuda")
        r3, _ = eval_mcqa_pretrunk(ml, items_b3, ret_l, device="cuda")
        r4w, s4w = eval_mcqa_pretrunk(ml, items_b4_4w, ret_l, device="cuda")
        r4x, _ = eval_mcqa_pretrunk(ml, items_b4_xa, ret_l, device="cuda")
        ov, _, osl = eval_bpb_pretrunk_windows(ml, valmd_win, ret_l, device="cuda")
        lut_rows.append({
            "arm": "LUT_PreTrunk_L0Lex_8192_Cal",
            "ingest_s": stli["ingest_s"], "cart_kb": cl.memory_kb(), "tau": tau_l,
            "base": [lb1["acc"], lb2["acc"], lb3["acc"], lb4w["acc"], lb4x["acc"]],
            "b1_verb": r1["acc"], "b2_para": r2["acc"], "b3_xattr": r3["acc"],
            "b4_zc_4w": r4w["acc"], "b4_zc_4w_p": paired_perm_test(r4w["item_hits"], lb4w["item_hits"]),
            "b4_zc_xattr": r4x["acc"], "b4_zc_xattr_p": paired_perm_test(r4x["item_hits"], lb4x["item_hits"]),
            "valmd_bpb": ov, "forgetting_bpb": ov - base_vl, "valmd_trigger": osl["trigger_rate"],
            "b4_trigger": s4w["trigger_rate"], "b4_ms_q": s4w["recall_ms_per_q"],
        })
        print(
            f"  [LUT_PreTrunk_L0Lex_8192_Cal ] B1={r1['acc']:5.1f}% | B2={r2['acc']:5.1f}% | B3_XA={r3['acc']:5.1f}% | "
            f"B4_ZC4w={r4w['acc']:5.1f}% (p={lut_rows[-1]['b4_zc_4w_p']:.4f}) | B4_ZCXA={r4x['acc']:5.1f}% (p={lut_rows[-1]['b4_zc_xattr_p']:.4f}) | "
            f"ValMD={ov:.4f} ({ov-base_vl:+.4f}, trig={osl['trigger_rate']:.3f}) | ingest={stli['ingest_s']:.2f}s | {s4w['recall_ms_per_q']:.2f}ms/q"
        )
        del eng_l, ml, stl, cl
        cuda_cleanup()

    out_path = RESULTS_DIR / "cartridge_v2_results.json"
    save_json_atomic(out_path, {
        "base_valmd384_bpb": base_valmd,
        "calibrated_taus": cal_taus,
        "track_b": rows_b,
        "track_a": rows_a,
        "lut_2bit_bonus": lut_rows,
        "elapsed_s": time.perf_counter() - t_start,
    })
    print(f"\n[DONE] Saved cartridge_v2_results.json ({time.perf_counter()-t_start:.1f}s)")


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
