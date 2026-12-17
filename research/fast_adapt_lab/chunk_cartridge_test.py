"""
Chunk-Local Pure-Tensor JL Cartridge (`research/fast_adapt_lab/chunk_cartridge_test.py`).

1-axis surgical fix for the 64-byte window blur discovered in `cartridge_v2_lab.py`:
  - Uses ONLY `Calcite`'s own `CrispSpaceByte` chunk boundaries (`ctx.slot_idx`), frozen
    `DensePtrV6Store` JL Rademacher tables (`ng_table_3`, `ng_table_4`), and native
    `DeltaProduct` surprise `u_w` (ZERO regex, ZERO word tokenizer, ZERO BM25, ZERO text DB!).
  - Pools `(u3, u4)` strictly within each single chunk (`~5-10` bytes, NO 64-byte blur!)
    so a 7-byte entity chunk in any paraphrase matches its cartridge chunk with `cos ~ 1.0`.
  - Computes pure-tensor cartridge self-rarity `idf_i = log((N + 1) / (count(cos > 0.90) + 1))`
    via one GPU matmul `K @ K^T` at ingest time, weighted by `Calcite`'s own surprise `u_w`
    so rare new entities dominate while common English/Russian words stay suppressed on `ValMD384`!
  - Reconstructs top-3 NMS-separated spans purely from `cart.payload_tok` + `cart.write_byte_pos`
    and feeds them into `Calcite 85M`'s 8 `PureDP + SwiGLU` layers!

Usage:
  python -X utf8 -u -m research.fast_adapt_lab.chunk_cartridge_test
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from calcite.eval_utils import cuda_cleanup, peak_vram_mb, save_json_atomic
from calcite.model import load_checkpoint
from calcite.primitives import EOS_ID, PAD_ID

from .cartridge_lab import (
    StoreCartridge,
    build_b3_same_entity_items,
    build_cartridge_state,
    build_mcqa_pack,
    eval_mcqa_with_cartridge,
)
from .cartridge_v2_lab import (
    build_b4_zerocue_items,
    reconstruct_span_from_cartridge,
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


@torch.no_grad()
def _chunk_local_jl_keys(
    model: torch.nn.Module,
    token_ids: torch.Tensor,
    *,
    return_u_w: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Pure-tensor chunk-local 3/4-gram JL keys using `CrispSpaceByte` boundaries + `ng_table_3/4`.
    Returns:
      `k_chunk`: `(B, M, 2*d_h)` float32 (each half L2-normalized -> `cos in [-1, 1]`)
      `valid_c`: `(B, M)` bool
      `gather_pos`: `(B, M)` int64 byte end positions
      `u_w_mean`: optional `(B, M)` float32 native Calcite chunk surprise (if `return_u_w=True`)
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
        if return_u_w:
            _, _, w_surps = model._forward_p4b_core(
                z_in, h_lex_chunk, token_ids, ctx.gather_pos, ctx.valid_chunk
            )
            u_w_mean = torch.stack(w_surps, dim=-1).float().mean(dim=-1)  # (B, M)

        u3, u4 = store._ngram_vecs_batch(token_ids, torch.float32)  # (B, T, d_h) each
        # Mask out pad tokens so padding never pollutes chunk sketches
        valid_b = (token_ids != PAD_ID).float().unsqueeze(-1)
        u3 = u3 * valid_b
        u4 = u4 * valid_b

        M = int(ctx.valid_chunk.size(1))
        d_h = int(store.lex_dim_per_head)
        slot_idx = ctx.slot_idx.long().clamp(0, M - 1)  # (B, T)
        idx_exp = slot_idx.unsqueeze(-1).expand(B, T, d_h)

        # Keep ONLY strictly intra-chunk 3-grams and 4-grams (ZERO cross-word boundary bleed ->
        # exact cos=1.0000 for the same entity regardless of what word precedes it!).
        s_pad3 = F.pad(slot_idx, (3, 0), value=-1)
        in_c3 = ((slot_idx == s_pad3[:, 1 : 1 + T]) & (token_ids != PAD_ID)).float().unsqueeze(-1)
        in_c4 = ((slot_idx == s_pad3[:, 0:T]) & (token_ids != PAD_ID)).float().unsqueeze(-1)
        u3 = u3 * in_c3
        u4 = u4 * in_c4

        # Pure-tensor segment sum per chunk via scatter_add_ (0 loops, 0 regex!)
        s3 = torch.zeros((B, M, d_h), device=dev, dtype=torch.float32)
        s4 = torch.zeros((B, M, d_h), device=dev, dtype=torch.float32)
        s3.scatter_add_(1, idx_exp, u3)
        s4.scatter_add_(1, idx_exp, u4)

        k3 = store._safe_unit(s3)
        k4 = store._safe_unit(s4)
        k_chunk = torch.cat([k3, k4], dim=-1)  # (B, M, 2*d_h)
        # Require chunks with at least 5 bytes (>= 2 intra-chunk 4-grams; filters short stopwords purely by tensor count!)
        c_lens = torch.zeros((B, M), device=dev, dtype=torch.float32)
        c_lens.scatter_add_(1, slot_idx, valid_b.squeeze(-1))
        valid_c = ctx.valid_chunk & (c_lens >= 5.0)

    gpos = ctx.gather_pos if ctx.gather_pos is not None else torch.arange(M, device=dev).unsqueeze(0).expand(B, M)
    return k_chunk, valid_c, gpos, u_w_mean


class ChunkLocalJLCartridge:
    """
    Pure-tensor chunk-local episodic cartridge built in 1 forward pass (`0` backprop, `0` text DB):
      - `k_chunk`: `(N, 72)` float16 chunk-local 3/4-gram JL keys (`CrispSpaceByte` chunks)
      - `w_slot` : `(N,)` float32 pure-tensor importance = `idf_tensor * surprise_weight`
      - `payload_tok` + `write_byte_pos`: inherited directly from `StoreCartridge` (`100%` lossless spans!)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cart: StoreCartridge,
        corpus_ids: np.ndarray,
        *,
        use_surprise: bool = True,
        device: str = "cuda",
    ):
        t0 = time.perf_counter()
        self.model = model
        self.cart = cart
        self.use_surprise = bool(use_surprise)

        x = torch.from_numpy(corpus_ids[None, :]).to(device=device, dtype=torch.long)
        k_c, valid_c, gpos, u_w = _chunk_local_jl_keys(model, x, return_u_w=use_surprise)
        k_c = k_c[0]        # (M, 72)
        valid_c = valid_c[0]
        gpos = gpos[0]
        assert k_c.size(0) == cart.n_slots, f"Slot count mismatch: {k_c.size(0)} vs {cart.n_slots}"

        # Pure-tensor self-density (IDF without any string dictionary!) via 1 GPU matmul K @ K^T!
        N = int(k_c.size(0))
        d_h = k_c.size(1) // 2
        k3 = k_c[:, :d_h]
        k4 = k_c[:, d_h:]
        # Exact chunk cosine average: 0.5 * (k3@k3^T + k4@k4^T)
        sim_self = 0.5 * (k3 @ k3.T + k4 @ k4.T)
        # Count how many chunks in the cartridge match this chunk closely (cos > 0.90)
        dup_cnt = (sim_self > 0.90).float().sum(dim=-1).clamp(min=1.0)
        idf = torch.log((float(N) + 1.0) / (dup_cnt + 1.0))  # high for rare chunks, low for frequent boilerplate!

        if use_surprise and u_w is not None:
            u_s = u_w[0].clamp(min=0.05)
            # Normalize surprise to mean 1 and raise salience of genuinely surprising new entities
            u_norm = (u_s / u_s.mean().clamp(min=1e-4)).clamp(0.2, 3.0)
            w_slot = idf * u_norm
        else:
            w_slot = idf

        w_slot = torch.where(valid_c, w_slot, torch.zeros_like(w_slot))

        self.k3_t = k3.to(torch.float16).T.contiguous()  # (d_h, N)
        self.k4_t = k4.to(torch.float16).T.contiguous()  # (d_h, N)
        self.w_slot = w_slot.float()                     # (N,)
        self.valid_c = valid_c                           # (N,)
        self.bpos_np = cart.write_byte_pos[0].cpu().numpy()
        self.build_extra_s = time.perf_counter() - t0

    def memory_kb(self) -> float:
        # k3+k4 fp16 + w_slot fp32 + payload_tok int16 + write_byte_pos int32
        b = (
            self.k3_t.numel() * 2
            + self.k4_t.numel() * 2
            + self.w_slot.numel() * 4
            + self.cart.payload_tok.numel() * 2
            + self.cart.write_byte_pos.numel() * 4
        )
        return float(b) / 1024.0

    @torch.no_grad()
    def retrieve_prefixes(
        self,
        prompt_ids_list: list[np.ndarray],
        *,
        top_k: int = 3,
        nms_bytes: int = 56,
        pre_bytes: int = 44,
        post_bytes: int = 52,
        cos_match_thresh: float = 0.88,
        score_tau: float = 2.0,
        device: str = "cuda",
        batch_size: int = 32,
    ) -> tuple[list[np.ndarray], dict[str, float]]:
        """
        Layer-0 pure-tensor chunk matching:
          For each query prompt, computes chunk-local JL keys `q_c` (`M_q` chunks),
          matches against all `N` cartridge chunks (`sim = 0.5*(q3@K3^T + q4@K4^T)`),
          hard-gates near-exact chunk matches (`sim > cos_match_thresh`) weighted by
          `w_slot = idf * surprise`, and pools scores locally across a short neighborhood
          (`+-3` chunks) to rank the top-`K` NMS-separated memory spans!
        """
        t0 = time.perf_counter()
        prefixes: list[np.ndarray] = []
        max_scores: list[float] = []
        n_trig = 0

        d_h = int(self.k3_t.size(0))
        k3_t = self.k3_t.to(device)
        k4_t = self.k4_t.to(device)
        w_s = self.w_slot.to(device)  # (N,)
        N = int(w_s.size(0))

        for s in range(0, len(prompt_ids_list), batch_size):
            batch_p = prompt_ids_list[s : s + batch_size]
            B = len(batch_p)
            max_l = max(len(p) for p in batch_p)
            mat = np.full((B, max_l), PAD_ID, dtype=np.int64)
            for i, p in enumerate(batch_p):
                mat[i, : len(p)] = p
            x = torch.from_numpy(mat).to(device=device, dtype=torch.long)

            q_c, q_val, _, _ = _chunk_local_jl_keys(self.model, x, return_u_w=False)  # (B, M_q, 72)
            q3 = q_c[..., :d_h].to(torch.float16)
            q4 = q_c[..., d_h:].to(torch.float16)

            # (B, M_q, N) pure-tensor cosine similarity
            sim = 0.5 * (torch.matmul(q3, k3_t) + torch.matmul(q4, k4_t)).float()
            # Keep only crisp near-exact chunk hits (`sim > cos_match_thresh`) from valid query chunks
            hit_w = F.relu(sim - cos_match_thresh) / max(1e-4, 1.0 - cos_match_thresh)
            hit_w = hit_w * q_val.float().unsqueeze(-1) * w_s.view(1, 1, N)  # (B, M_q, N)
            # Sum evidence from all matching query chunks onto each cartridge slot!
            slot_score = hit_w.sum(dim=1)  # (B, N)
            # Smooth locally over +-3 neighboring cartridge chunks (`avg_pool` sum) so sentences
            # with MULTIPLE matching chunks (e.g. entity + cue) naturally outrank 1-word hits!
            win_score = F.avg_pool1d(slot_score.unsqueeze(1), kernel_size=7, stride=1, padding=3).squeeze(1) * 7.0
            # Keep peak alignment on the actual matching chunk itself (+0.1 * slot_score tiebreak)
            rank_score = (win_score + 0.1 * slot_score).cpu().numpy()

            for i in range(B):
                row = rank_score[i]
                top_cand = np.argsort(-row)[:64]
                s_max = float(row[top_cand[0]])
                max_scores.append(s_max)
                if s_max <= score_tau:
                    prefixes.append(np.array([], dtype=np.int64))
                    continue
                n_trig += 1
                chosen: list[int] = []
                for idx in top_cand:
                    idx_i = int(idx)
                    if float(row[idx_i]) <= score_tau:
                        break
                    bp = int(self.bpos_np[idx_i])
                    if all(abs(bp - int(self.bpos_np[c])) >= nms_bytes for c in chosen):
                        chosen.append(idx_i)
                        if len(chosen) >= top_k:
                            break
                parts: list[np.ndarray] = []
                for slot_i in chosen:
                    sp = reconstruct_span_from_cartridge(
                        self.cart, slot_i, pre_bytes=pre_bytes, post_bytes=post_bytes
                    )
                    if len(sp) > 0:
                        parts.append(sp)
                        parts.append(np.array([EOS_ID], dtype=np.int64))
                prefixes.append(np.concatenate(parts) if parts else np.array([], dtype=np.int64))

        elapsed = time.perf_counter() - t0
        return prefixes, {
            "trigger_rate": float(n_trig) / float(max(1, len(prompt_ids_list))),
            "mean_max_score": float(np.mean(max_scores)),
            "p95_max_score": float(np.quantile(max_scores, 0.95)),
            "p10_max_score": float(np.quantile(max_scores, 0.10)),
            "recall_s": float(elapsed),
            "recall_ms_per_q": float(elapsed * 1000.0) / float(max(1, len(prompt_ids_list))),
        }


@torch.no_grad()
def eval_mcqa_chunkjl(
    model: torch.nn.Module,
    items: list[dict[str, Any]],
    retriever: ChunkLocalJLCartridge,
    *,
    score_tau: float,
    device: str = "cuda",
    batch_size: int = 16,
) -> tuple[dict[str, Any], dict[str, float]]:
    prompt_ids_list = [
        np.concatenate([[EOS_ID], text_to_u16_ids(it["prompt"], add_eos=False)]).astype(np.int64)
        for it in items
    ]
    prefixes, rstats = retriever.retrieve_prefixes(prompt_ids_list, score_tau=score_tau, device=device)

    n_choices = len(items[0]["choices"])
    seqs, ans_starts, ans_lens, gold_indices = [], [], [], []
    for it, p_ids, pref in zip(items, prompt_ids_list, prefixes):
        gold_indices.append(int(it["gold_idx"]))
        full_p = np.concatenate([[EOS_ID], pref, p_ids[1:]]) if len(pref) > 0 else p_ids
        for ch in it["choices"]:
            c_ids = text_to_u16_ids(ch, add_eos=False).astype(np.int64)
            seq = np.concatenate([full_p, c_ids])
            seqs.append(seq)
            ans_starts.append(int(len(full_p) - 1))
            ans_lens.append(int(len(c_ids)))

    max_l = max(len(s) for s in seqs)
    mat = np.full((len(seqs), max_l), PAD_ID, dtype=np.int64)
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
def eval_valmd_chunkjl(
    model: torch.nn.Module,
    windows: np.ndarray,
    retriever: ChunkLocalJLCartridge,
    *,
    score_tau: float,
    probe_bytes: int = 96,
    device: str = "cuda",
    batch_size: int = 8,
) -> tuple[float, dict[str, float]]:
    n_win, seq_p1 = windows.shape
    L = seq_p1 - 1
    use_amp = (model.tok_emb.weight.dtype == torch.bfloat16) and (device == "cuda")
    inv_ln2 = 1.0 / math.log(2.0)

    probes = [windows[i, :probe_bytes].astype(np.int64) for i in range(n_win)]
    prefixes, rstats = retriever.retrieve_prefixes(probes, score_tau=score_tau, device=device)

    win_bpbs = np.zeros(n_win, dtype=np.float64)
    off_idx = [i for i, p in enumerate(prefixes) if len(p) == 0]
    on_idx = [i for i, p in enumerate(prefixes) if len(p) > 0]

    for s in range(0, len(off_idx), batch_size):
        sub = off_idx[s : s + batch_size]
        blk = torch.from_numpy(windows[sub]).to(device=device, dtype=torch.long)
        xb, yb = blk[:, :-1], blk[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg = model(xb)
        nll = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=PAD_ID, reduction="none").view(len(sub), L)
        mask = (yb != PAD_ID).float()
        bpbs = (((nll * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)) * inv_ln2).cpu().numpy()
        for k, idx in enumerate(sub):
            win_bpbs[idx] = float(bpbs[k])

    for s in range(0, len(on_idx), max(1, batch_size // 2)):
        sub = on_idx[s : s + max(1, batch_size // 2)]
        blk_raw = torch.from_numpy(windows[sub]).to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg_raw = model(blk_raw[:, :probe_bytes])
        y_pre = blk_raw[:, 1 : probe_bytes + 1]
        nll_pre = F.cross_entropy(lg_raw.float().reshape(-1, lg_raw.size(-1)), y_pre.reshape(-1), ignore_index=PAD_ID, reduction="none").view(len(sub), probe_bytes)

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

    return float(win_bpbs.mean()), rstats


def run_benchmark() -> None:
    bench = save_or_load_benchmark(False)
    fb = bench["b"]
    valmd_win = load_valmd384_windows(seq_len=512, n_windows=384)
    fb_ids = np.concatenate([[EOS_ID], text_to_u16_ids(fb["factbook_text"], add_eos=True)]).astype(np.int64)

    items_b1 = fb["test_verbatim"]
    items_b2 = fb["test_paraphrase"]
    items_b3 = build_b3_same_entity_items(fb, "test")
    items_b4_4w, items_b4_xa = build_b4_zerocue_items(fb, "test")

    val_b4_4w, _ = build_b4_zerocue_items(fb, "val")
    val_prompts = [np.concatenate([[EOS_ID], text_to_u16_ids(it["prompt"], add_eos=False)]).astype(np.int64) for it in val_b4_4w]
    a1_val_probes = [bench["a1"]["val_windows"][i, :96].astype(np.int64) for i in range(48)]

    all_out: dict[str, Any] = {}

    for ckpt_tag, ckpt_path, dt in (
        ("BF16_Calcite_85M", BF16_CKPT, "bf16"),
        ("LUT_2bit_32MiB_85M", LUT_CKPT, "auto"),
    ):
        print(f"\n================ CHUNK-LOCAL PURE-TENSOR CARTRIDGE: {ckpt_tag} ================")
        cuda_cleanup()
        eng, _ = load_checkpoint(ckpt_path, device="cuda", dtype=dt, store_max_entries=8192, accelerate=True, cuda_graph=False)
        m = eng.model.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dt == "bf16")):
            _ = m(torch.from_numpy(valmd_win[:4, :-1]).to("cuda", dtype=torch.long))
        torch.cuda.synchronize()

        base_valmd, _ = eval_bpb_live_model(m, valmd_win, device="cuda", batch_size=8)
        b1 = eval_mcqa_with_cartridge(m, build_mcqa_pack(items_b1), None, device="cuda")
        b2 = eval_mcqa_with_cartridge(m, build_mcqa_pack(items_b2), None, device="cuda")
        b3 = eval_mcqa_with_cartridge(m, build_mcqa_pack(items_b3), None, device="cuda")
        b4w = eval_mcqa_with_cartridge(m, build_mcqa_pack(items_b4_4w), None, device="cuda")
        b4x = eval_mcqa_with_cartridge(m, build_mcqa_pack(items_b4_xa), None, device="cuda")

        st_fb, st_stats = build_cartridge_state(eng, fb["factbook_text"], device="cuda")
        cart_fb = StoreCartridge(st_fb.store_state, m, total_chunks=st_fb.chunk_pos, total_bytes=st_fb.total_bytes)

        rows = []
        for use_surp, tag in ((False, "ChunkJL_IDF_Only"), (True, "ChunkJL_IDF_x_Surprise")):
            ret = ChunkLocalJLCartridge(m, cart_fb, fb_ids, use_surprise=use_surp, device="cuda")
            # Zero-peeking threshold calibration: strictly val_FactBook vs A1_val (NEVER ValMD384 or test!)
            _, sp = ret.retrieve_prefixes(val_prompts, score_tau=0.0, device="cuda")
            _, sn = ret.retrieve_prefixes(a1_val_probes, score_tau=0.0, device="cuda")
            tau = 0.5 * (sn["p95_max_score"] + sp["p10_max_score"]) if sp["p10_max_score"] > sn["p95_max_score"] else sn["p95_max_score"] + 0.5
            print(
                f"  [CAL {tag:22s}] val_FactBook p10/mean={sp['p10_max_score']:.2f}/{sp['mean_max_score']:.2f} | "
                f"A1_val(OOD) p95/mean={sn['p95_max_score']:.2f}/{sn['mean_max_score']:.2f} -> tau={tau:.2f}"
            )

            r1, s1 = eval_mcqa_chunkjl(m, items_b1, ret, score_tau=tau, device="cuda")
            r2, s2 = eval_mcqa_chunkjl(m, items_b2, ret, score_tau=tau, device="cuda")
            r3, s3 = eval_mcqa_chunkjl(m, items_b3, ret, score_tau=tau, device="cuda")
            r4w, s4w = eval_mcqa_chunkjl(m, items_b4_4w, ret, score_tau=tau, device="cuda")
            r4x, s4x = eval_mcqa_chunkjl(m, items_b4_xa, ret, score_tau=tau, device="cuda")
            ov, ov_s = eval_valmd_chunkjl(m, valmd_win, ret, score_tau=tau, device="cuda")

            p2 = paired_perm_test(r2["item_hits"], b2["item_hits"])
            p3 = paired_perm_test(r3["item_hits"], b3["item_hits"])
            p4w = paired_perm_test(r4w["item_hits"], b4w["item_hits"])
            p4x = paired_perm_test(r4x["item_hits"], b4x["item_hits"])
            ingest_tot = st_stats["ingest_s"] + ret.build_extra_s
            row = {
                "arm": tag, "use_surprise": use_surp, "tau": tau,
                "ingest_s": ingest_tot, "cart_kb": ret.memory_kb(), "recall_ms_q": s4w["recall_ms_per_q"],
                "b1_verb": r1["acc"], "b2_para": r2["acc"], "b2_p": p2,
                "b3_xattr": r3["acc"], "b3_p": p3,
                "b4_zc_4w": r4w["acc"], "b4_zc_4w_p": p4w, "b4_trig": s4w["trigger_rate"],
                "b4_zc_xattr": r4x["acc"], "b4_zc_xattr_p": p4x,
                "valmd_bpb": ov, "forgetting_bpb": ov - base_valmd, "valmd_trig": ov_s["trigger_rate"],
            }
            rows.append(row)
            print(
                f"  [{tag:22s}] B1={r1['acc']:5.1f}% | B2={r2['acc']:5.1f}% (p={p2:.4f}) | B3_XA={r3['acc']:5.1f}% (p={p3:.4f}) | "
                f"B4_ZC4w={r4w['acc']:5.1f}% (p={p4w:.4f}, trig={s4w['trigger_rate']:.2f}) | B4_ZCXA={r4x['acc']:5.1f}% (p={p4x:.4f}) | "
                f"ValMD={ov:.4f} ({ov-base_valmd:+.4f}, trig={ov_s['trigger_rate']:.3f}) | ingest={ingest_tot:.2f}s | {s4w['recall_ms_per_q']:.2f}ms/q | mem={ret.memory_kb():.0f}KB"
            )
            del ret
        all_out[ckpt_tag] = {"base_valmd": base_valmd, "rows": rows}
        del eng, m, st_fb, cart_fb
        cuda_cleanup()

    out_path = RESULTS_DIR / "chunk_cartridge_results.json"
    save_json_atomic(out_path, all_out)
    print(f"\n[DONE] Saved {out_path}")


if __name__ == "__main__":
    run_benchmark()
