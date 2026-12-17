"""
Focused 1-Axis Ablation of the `2.8M` Semantic Head atop Frozen `Calcite 85M`
on ALL `59,000` real human pairs (`research/jepa_cartridge_lab/run_head_ablation.py`).

Why this matters:
  In `run_jepa_lab.py`, training a `2.8M` Good-View JEPA head on frozen `Calcite 85M` chunk
  states beat ALL `12M` from-scratch models (`RU->EN R@5 = 52.6%`, `Zero-4gram EN Riddle R@3 = 75.0%`,
  `ValMD +0.0009`) in < 1 minute!

This script scales extraction to ALL `59,000` pairs (`25K NLI + 14K Quora + 20K OPUS EN-RU`)
once (~90s) and runs a clean 4-way 1-axis ablation (same `2.8M` `Calcite85MGoodViewHead`, same data,
same `4,000` steps, `AdamW + cosine + clip=1.0`):
  1. `Head_BadView_SIGReg`        : single-sentence trimmed spans (exact Proposition 3 control)
  2. `Head_GoodView_SIGReg`       : Balestriero & LeCun LeJEPA + whitened SIGReg + trimming
  3. `Head_GoodView_InfoNCE`      : symmetric InfoNCE contrastive loss + trimming
  4. `Head_GoodView_SIGReg_NCE`   : whitened SIGReg + InfoNCE hybrid

Evaluates EVERY head on:
  - `STS-B test` (`1,379` pairs)
  - `OPUS-100 RU -> EN` (`1,000` pairs, 0% byte overlap)
  - `Low-Overlap NLI test` (`500` pairs, Jaccard < 0.20)
  - Live `Calcite 85M` (`BF16` + `32.17 MiB 2-bit LUT`) Hybrid Cartridge (`ChunkJL + Semantic Head`)
    on `B4_ZeroCue_4w`, `Riddle_EN_Zero4gram`, `Riddle_RU_CrossLingual`, and `ValMD384`!

Saves the best semantic head weights to `results/calcite85m_semantic_head.pt`.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite.eval_utils import cuda_cleanup, peak_vram_mb, save_json_atomic, save_pt_atomic
from calcite.model import load_checkpoint
from calcite.primitives import EOS_ID

from research.fast_adapt_lab.cartridge_lab import StoreCartridge, build_cartridge_state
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

from .data_prep import build_or_load_jepa_data
from .models import Calcite85MGoodViewHead, SIGRegLoss, compute_effective_rank
from .run_jepa_lab import (
    RESULTS_DIR,
    SemanticSpanCartridge,
    _decode_window_prefix,
    embed_texts_calcite_frozen,
    eval_calcite_with_prefixes,
    eval_intrinsic_semantics,
    eval_valmd_with_prefixes,
    extract_calcite_chunk_states,
)


def _trim_chunk_mask(valid_b: torch.Tensor, min_f: float, max_f: float, drop_p: float = 0.15) -> torch.Tensor:
    B, M = valid_b.shape
    lens = valid_b.long().sum(dim=1)
    ar = torch.arange(M, device=valid_b.device).unsqueeze(0).expand(B, M)
    frac = torch.empty((B,), device=valid_b.device).uniform_(min_f, max_f)
    span = (lens.float() * frac).round().long().clamp(min=1)
    max_st = (lens - span).clamp(min=0)
    st = (torch.rand((B,), device=valid_b.device) * (max_st.float() + 0.999)).long()
    out = valid_b & (ar >= st.unsqueeze(1)) & (ar < (st + span).unsqueeze(1))
    if drop_p > 0.0:
        out_d = out & (torch.rand((B, M), device=valid_b.device) >= drop_p)
        empty = out_d.sum(dim=1, keepdim=True) == 0
        out = torch.where(empty, out, out_d)
    return out


def _symmetric_infonce(ea: torch.Tensor, eb: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    # ea, eb: (B, D) L2-normalized float32
    logits = (ea @ eb.T) / float(temp)
    labels = torch.arange(ea.size(0), device=ea.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def train_head_variant(
    ha_cpu: torch.Tensor,
    va_cpu: torch.Tensor,
    hb_cpu: torch.Tensor,
    vb_cpu: torch.Tensor,
    *,
    mode: str,  # "bad_sigreg", "good_sigreg", "good_infonce", "good_sigreg_nce"
    d_in: int = 768,
    steps: int = 4000,
    batch_size: int = 192,
    lr: float = 6e-4,
    lam_sig: float = 4.0,
    seed: int = 2026,
    device: str = "cuda",
) -> tuple[Calcite85MGoodViewHead, dict[str, Any]]:
    torch.manual_seed(seed)
    head = Calcite85MGoodViewHead(d_in=d_in, d_out=384, d_proj=256).to(device)
    sigreg = SIGRegLoss(n_slices=256).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05)
    warmup = max(50, steps // 15)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: float(st + 1) / float(warmup)
        if st < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * float(st - warmup) / float(max(1, steps - warmup)))),
    )

    N = int(ha_cpu.size(0))
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    last_loss, last_erank = 0.0, 0.0
    head.train()
    for step in range(steps):
        idx = torch.randint(0, N, (batch_size,))
        ha = ha_cpu[idx].to(device=device, dtype=torch.float32)
        va = va_cpu[idx].to(device=device)
        hb = hb_cpu[idx].to(device=device, dtype=torch.float32)
        vb = vb_cpu[idx].to(device=device)

        if mode == "bad_sigreg":
            # Single-sentence views only (50% from a, 50% from b)
            use_a = (torch.rand((batch_size, 1, 1), device=device) < 0.5)
            h_src = torch.where(use_a, ha, hb)
            v_src = torch.where(use_a.squeeze(-1), va, vb)
            h_cat = torch.cat([h_src] * 6, dim=0)
            v_cat = torch.cat([
                _trim_chunk_mask(v_src, 0.60, 1.00, 0.15),
                _trim_chunk_mask(v_src, 0.60, 1.00, 0.15),
                _trim_chunk_mask(v_src, 0.30, 0.60, 0.15),
                _trim_chunk_mask(v_src, 0.30, 0.60, 0.15),
                _trim_chunk_mask(v_src, 0.30, 0.60, 0.15),
                _trim_chunk_mask(v_src, 0.30, 0.60, 0.15),
            ], dim=0)
        else:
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
        e_flat, z_flat = head(h_cat, v_cat, return_proj=True)
        e_views = e_flat.float().view(6, batch_size, -1)
        z_views = z_flat.float().view(6, batch_size, -1)

        if mode in ("bad_sigreg", "good_sigreg"):
            z_bar = 0.5 * (z_views[0] + z_views[1])
            l_inv = (z_views - z_bar.unsqueeze(0)).pow(2).mean()
            l_sig = sum(sigreg(z_views[v]) for v in range(6)) / 6.0
            loss = l_inv + lam_sig * l_sig
        elif mode == "good_infonce":
            # Symmetric InfoNCE across global views (0, 1) + local-to-global views!
            l_g = _symmetric_infonce(e_views[0], e_views[1], temp=0.07)
            l_l = 0.25 * (
                _symmetric_infonce(e_views[2], e_views[1], temp=0.07)
                + _symmetric_infonce(e_views[3], e_views[0], temp=0.07)
                + _symmetric_infonce(e_views[4], e_views[1], temp=0.07)
                + _symmetric_infonce(e_views[5], e_views[0], temp=0.07)
            )
            loss = l_g + 0.5 * l_l
        elif mode == "good_sigreg_nce":
            z_bar = 0.5 * (z_views[0] + z_views[1])
            l_inv = (z_views - z_bar.unsqueeze(0)).pow(2).mean()
            l_sig = sum(sigreg(z_views[v]) for v in range(6)) / 6.0
            l_nce = _symmetric_infonce(e_views[0], e_views[1], temp=0.07) + 0.25 * (
                _symmetric_infonce(e_views[2], e_views[1], temp=0.07)
                + _symmetric_infonce(e_views[3], e_views[0], temp=0.07)
            )
            loss = 0.5 * (l_inv + lam_sig * l_sig) + 0.5 * l_nce
        else:
            raise ValueError(mode)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == steps - 1 or (step + 1) % max(1, steps // 4) == 0:
            last_loss = float(loss.item())
            last_erank = compute_effective_rank(e_views[0])
            print(f"    [{mode:16s}] step {step+1:4d}/{steps} | loss={last_loss:.4f} | erank_emb={last_erank:.1f}/384")

    head.eval()
    if device == "cuda":
        torch.cuda.synchronize()
    return head, {
        "train_s": round(time.perf_counter() - t0, 2),
        "vram_mb": round(peak_vram_mb(device), 1),
        "n_params": sum(p.numel() for p in head.parameters()),
        "last_loss": round(last_loss, 4),
        "last_erank": round(last_erank, 1),
    }


def main() -> None:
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

    cuda_cleanup()
    eng, _ = load_checkpoint(BF16_CKPT, device="cuda", dtype="bf16", store_max_entries=8192, accelerate=True, cuda_graph=False)
    c85 = eng.model.eval()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = c85(torch.from_numpy(valmd_win[:4, :-1]).to("cuda", dtype=torch.long))
    torch.cuda.synchronize()
    base_valmd, _ = eval_bpb_live_model(c85, valmd_win, device="cuda", batch_size=8)

    empty_en = [np.array([], dtype=np.int64)] * len(riddles["test_en"])
    empty_b4 = [np.array([], dtype=np.int64)] * len(b4_4w_test)
    base_r_en = eval_calcite_with_prefixes(c85, riddles["test_en"], empty_en, device="cuda")
    base_r_ru = eval_calcite_with_prefixes(c85, riddles["test_ru"], empty_en, device="cuda")
    base_b4 = eval_calcite_with_prefixes(c85, b4_4w_test, empty_b4, device="cuda")

    # Extract ALL 59,000 frozen Calcite 85M pairs ONCE!
    pairs = data["train_pairs"]
    t_ex = time.perf_counter()
    print(f"[EXTRACT] Extracting ALL {len(pairs)}x2 frozen Calcite 85M chunk states...")
    ha_cpu, va_cpu = extract_calcite_chunk_states(c85, [a for a, _, _ in pairs], batch_size=96, device="cuda")
    hb_cpu, vb_cpu = extract_calcite_chunk_states(c85, [b for _, b, _ in pairs], batch_size=96, device="cuda")
    extract_s = time.perf_counter() - t_ex
    print(f"[EXTRACT] Done in {extract_s:.1f}s | H shape={tuple(ha_cpu.shape)}")

    # Note: index clean fact descriptions WITHOUT boilerplate wrapper for fair semantic matching,
    # AND ALSO test WITH full raw sentence (`Archive note: ... is assigned passkey ...`) to measure both!
    val_rid_q = [it["query_text"] for it in riddles["val_en"]] + [it["query_text"] for it in riddles["val_ru"]]
    test_rid_en_q = [it["query_text"] for it in riddles["test_en"]]
    test_rid_ru_q = [it["query_text"] for it in riddles["test_ru"]]
    val_golds = [it["idx"] for it in riddles["val_en"]] + [it["idx"] for it in riddles["val_ru"]]

    # Also build validation retrieval benchmark on 1,000 val_pairs (strictly disjoint from test!)
    val_p_a = [a for a, _, _ in data["val_pairs"]]
    val_p_b = [b for _, b, _ in data["val_pairs"]]

    modes = [
        ("Head_BadView_SIGReg", "bad_sigreg"),
        ("Head_GoodView_SIGReg", "good_sigreg"),
        ("Head_GoodView_InfoNCE", "good_infonce"),
        ("Head_GoodView_SIGReg_NCE", "good_sigreg_nce"),
    ]

    rows: list[dict[str, Any]] = []
    trained_heads: dict[str, Calcite85MGoodViewHead] = {}
    best_name, best_val_score, best_tau = "", -1.0, 0.5

    print("\n================ 59K-PAIR FROZEN CALCITE 85M SEMANTIC HEAD ABLATION ================")
    for name, mode in modes:
        print(f"\n--- Training {name} (4000 steps, bs=192) ---")
        hd, meta = train_head_variant(ha_cpu, va_cpu, hb_cpu, vb_cpu, mode=mode, steps=4000, batch_size=192, device="cuda")
        trained_heads[name] = hd
        emb_fn = lambda txts, h_obj=hd: embed_texts_calcite_frozen(c85, txts, head=h_obj, device="cuda")

        intr = eval_intrinsic_semantics(emb_fn, data)
        # Val-only selection score (1,000 val_pairs R@1 + 24 val_riddles R@3)
        ev_a = emb_fn(val_p_a).float()
        ev_b = emb_fn(val_p_b).float()
        val_pair_r1 = float(np.mean(np.argmax((ev_a @ ev_b.T).numpy(), axis=1) == np.arange(len(val_p_a))) * 100.0)

        # Full raw Archive sentence cartridge (exact same strings as `ChunkJL`!)
        sem_cart = SemanticSpanCartridge(riddles["fact_sentences"], emb_fn)
        _, sp = sem_cart.retrieve(val_rid_q, top_k=3, cos_tau=-1.0)
        _, sn = sem_cart.retrieve(a1_val_strs, top_k=3, cos_tau=-1.0)
        tau_c = 0.5 * (sn["p95_max_cos"] + sp["p10_max_cos"]) if sp["p10_max_cos"] > sn["p95_max_cos"] else sn["p95_max_cos"] + 0.02

        s_val = (emb_fn(val_rid_q).float() @ sem_cart.keys.T).numpy()
        val_rid_r3 = float(np.mean([val_golds[i] in np.argsort(-s_val[i])[:3] for i in range(len(val_golds))]) * 100.0)

        s_en = (emb_fn(test_rid_en_q).float() @ sem_cart.keys.T).numpy()
        s_ru = (emb_fn(test_rid_ru_q).float() @ sem_cart.keys.T).numpy()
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
            "mode": mode,
            "train_meta": meta,
            "val_pair_r1": round(val_pair_r1, 2),
            "val_rid_r3": round(val_rid_r3, 1),
            "intrinsic": intr,
            "tau_cos": round(tau_c, 4),
            "cart_r3_en": round(r3_en, 1),
            "cart_r3_ru": round(r3_ru, 1),
            "riddle_en_acc": round(res_en["acc"], 1),
            "riddle_en_p": round(p_en, 4),
            "riddle_en_trig": round(st_en["trigger_rate"], 3),
            "riddle_ru_acc": round(res_ru["acc"], 1),
            "riddle_ru_p": round(p_ru, 4),
            "riddle_ru_trig": round(st_ru["trigger_rate"], 3),
            "valmd_bpb": round(vm_bpb, 4),
            "forgetting_bpb": round(vm_bpb - base_valmd, 4),
            "valmd_trig": round(st_vm["trigger_rate"], 3),
            "ms_per_q": round(st_en["ms_per_q"], 2),
        }
        rows.append(row)
        print(
            f"  [{name:24s}] STS-B={intr['stsb_spearman']:.3f} | RU->EN R@1/5={intr['opus_ru2en_r1']:5.1f}/{intr['opus_ru2en_r5']:5.1f}% | "
            f"NLI R@1={intr['nli_lowov_r1']:4.1f}% || RidEN={res_en['acc']:5.1f}% (R@3={r3_en:5.1f}%, trig={st_en['trigger_rate']:.2f}, p={p_en:.4f}) | "
            f"RidRU={res_ru['acc']:5.1f}% (R@3={r3_ru:5.1f}%, trig={st_ru['trigger_rate']:.2f}, p={p_ru:.4f}) | ValMD={vm_bpb:.4f} ({vm_bpb-base_valmd:+.4f}, trig={st_vm['trigger_rate']:.2f})"
        )

        sel_sc = 0.5 * val_pair_r1 + 0.5 * val_rid_r3
        if sel_sc > best_val_score:
            best_val_score = sel_sc
            best_name = name
            best_tau = tau_c

    del ha_cpu, hb_cpu, va_cpu, vb_cpu
    cuda_cleanup()

    # Save best semantic head checkpoint!
    best_head = trained_heads[best_name]
    ckpt_out = RESULTS_DIR / "calcite85m_semantic_head.pt"
    save_pt_atomic(ckpt_out, {
        "arm": best_name,
        "d_in": int(c85.cfg.d_model),
        "d_out": 384,
        "d_proj": 256,
        "tau_cos": float(best_tau),
        "state_dict": {k: v.cpu() for k, v in best_head.state_dict().items()},
    })
    print(f"\n[SAVED] Best semantic head `{best_name}` (val_score={best_val_score:.2f}, tau={best_tau:.3f}) -> {ckpt_out}")

    # Test UNIFIED HYBRID CARTRIDGE (`ChunkJL` + `best_head`) on BOTH `BF16` AND `32.17 MiB 2-bit LUT`!
    print(f"\n================ UNIFIED HYBRID CARTRIDGE (`ChunkJL` + `{best_name}`) ================")
    fb_ids = np.concatenate([[EOS_ID], text_to_u16_ids(fb["factbook_text"], add_eos=True)]).astype(np.int64)
    rid_ids = np.concatenate([[EOS_ID], text_to_u16_ids(riddles["cartridge_text"], add_eos=True)]).astype(np.int64)
    hybrid_out: dict[str, Any] = {"best_head": best_name, "tau_cos": round(best_tau, 4)}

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

        # Build ChunkJL on FactBook and RiddleBook
        st_fb, _ = build_cartridge_state(eng_cur, fb["factbook_text"], device="cuda")
        jl_fb = ChunkLocalJLCartridge(
            m_cur, StoreCartridge(st_fb.store_state, m_cur, total_chunks=st_fb.chunk_pos, total_bytes=st_fb.total_bytes),
            fb_ids, use_surprise=True, device="cuda",
        )
        st_rb, _ = build_cartridge_state(eng_cur, riddles["cartridge_text"], device="cuda")
        jl_rb = ChunkLocalJLCartridge(
            m_cur, StoreCartridge(st_rb.store_state, m_cur, total_chunks=st_rb.chunk_pos, total_bytes=st_rb.total_bytes),
            rid_ids, use_surprise=True, device="cuda",
        )

        # Build Semantic Cartridge using the SAME `best_head` directly on `m_cur` (proves 2-bit LUT transfer too!)
        cur_emb_fn = lambda txts, mc=m_cur, hd=best_head: embed_texts_calcite_frozen(mc, txts, head=hd, device="cuda")
        sem_rid = SemanticSpanCartridge(riddles["fact_sentences"], cur_emb_fn)
        # Recalibrate tau strictly on val_riddles vs A1_val for `m_cur` (handles BF16 -> 2-bit LUT shift cleanly!)
        _, sp_cur = sem_rid.retrieve(val_rid_q, top_k=3, cos_tau=-1.0)
        _, sn_cur = sem_rid.retrieve(a1_val_strs, top_k=3, cos_tau=-1.0)
        tau_cur = 0.5 * (sn_cur["p95_max_cos"] + sp_cur["p10_max_cos"]) if sp_cur["p10_max_cos"] > sn_cur["p95_max_cos"] else sn_cur["p95_max_cos"] + 0.02

        def _route(items_l, jl_o, sem_o):
            pids = [np.concatenate([[EOS_ID], text_to_u16_ids(it["prompt"], add_eos=False)]).astype(np.int64) for it in items_l]
            lp, _ = jl_o.retrieve_prefixes(pids, score_tau=3.5, device="cuda")
            if sem_o is None:
                return lp
            qs = [it.get("query_text", it["prompt"]) for it in items_l]
            sp, _ = sem_o.retrieve(qs, top_k=3, cos_tau=tau_cur)
            return [a if len(a) > 0 else b for a, b in zip(lp, sp)]

        res_b4 = eval_calcite_with_prefixes(m_cur, b4_4w_test, _route(b4_4w_test, jl_fb, None), device="cuda")
        res_en = eval_calcite_with_prefixes(m_cur, riddles["test_en"], _route(riddles["test_en"], jl_rb, sem_rid), device="cuda")
        res_ru = eval_calcite_with_prefixes(m_cur, riddles["test_ru"], _route(riddles["test_ru"], jl_rb, sem_rid), device="cuda")

        vm_pids = [valmd_win[i, :96].astype(np.int64) for i in range(len(valmd_win))]
        v_lp, _ = jl_fb.retrieve_prefixes(vm_pids, score_tau=3.5, device="cuda")
        v_sp, _ = sem_rid.retrieve(valmd_probe_strs, top_k=3, cos_tau=tau_cur)
        v_hp = [a if len(a) > 0 else b for a, b in zip(v_lp, v_sp)]
        v_trig = float(np.mean([len(p) > 0 for p in v_hp]))
        v_bpb = eval_valmd_with_prefixes(m_cur, valmd_win, v_hp, device="cuda")

        hybrid_out[ckpt_tag] = {
            "tau_cur": round(tau_cur, 4),
            "b4_zc4w_acc": round(res_b4["acc"], 1),
            "riddle_en_acc": round(res_en["acc"], 1),
            "riddle_ru_acc": round(res_ru["acc"], 1),
            "valmd_base": round(b_vm, 4),
            "valmd_hybrid": round(v_bpb, 4),
            "forgetting_bpb": round(v_bpb - b_vm, 4),
            "valmd_trig": round(v_trig, 3),
        }
        print(
            f"  [HYBRID {ckpt_tag:18s}] B4_ZC4w={res_b4['acc']:5.1f}% | Riddle_EN={res_en['acc']:5.1f}% | "
            f"Riddle_RU={res_ru['acc']:5.1f}% | ValMD={v_bpb:.4f} ({v_bpb-b_vm:+.4f}, trig={v_trig:.3f})"
        )

    out_json = RESULTS_DIR / "head_ablation_59k_results.json"
    save_json_atomic(out_json, {
        "extract_59k_s": round(extract_s, 1),
        "base_calcite85m": {
            "riddle_en": base_r_en["acc"], "riddle_ru": base_r_ru["acc"],
            "b4_zc4w": base_b4["acc"], "valmd384": base_valmd,
        },
        "heads": rows,
        "hybrid": hybrid_out,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
    })
    print(f"\n[DONE] Saved {out_json} ({time.perf_counter()-t_all:.1f}s)")


if __name__ == "__main__":
    main()
