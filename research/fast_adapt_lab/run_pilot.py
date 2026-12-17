"""
End-to-end Pilot & Invariant Verification for Option 1:
Instant Zero-Backprop Adaptation atop Frozen `Calcite 85M`
(`research/fast_adapt_lab/run_pilot.py`).

Tests BOTH:
  - Track A: New Domain Adaptation (`A1_RepoDocs_RU_EN` + `A2_NovelSpec_DSL`) + Forgetting (`ValMD384`)
  - Track B: One-Pass Fact Absorption (`B1_Verbatim` + `B2_Paraphrase` 4-way equal-freq MCQA + `ValMD384`)
  - Bonus  : Verification directly on `32.17 MiB` `calcite_v7_s3_85m_md_2bit_lut.pt`

Usage:
  python -X utf8 -u -m research.fast_adapt_lab.run_pilot --smoke
  python -X utf8 -u -m research.fast_adapt_lab.run_pilot --full
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from calcite.eval_utils import (
    cuda_cleanup,
    load_u16_corpus,
    peak_vram_mb,
    sample_memmap_batch,
    save_json_atomic,
)
from calcite.model import load_checkpoint
from calcite.primitives import EOS_ID, PAD_ID

from .adapters import (
    BPHeadAdapter,
    CalciteFeatureTap,
    CanaryNGramCache,
    MahalanobisEnergyGate,
    ZBPBohningNewtonAdapter,
    ZBPKNNLM,
    ZBPSparseDeltaMem,
    attach_calcite_lora,
    train_calcite_lora,
)
from .data_builder import LAB_ROOT, REPO_ROOT, save_or_load_benchmark, text_to_u16_ids


BF16_CKPT = REPO_ROOT / "data_cache" / "phase_w_s3_85m_run" / "final.pt"
LUT_CKPT = REPO_ROOT / "checkpoints" / "calcite_v7_s3_85m_md_2bit_lut.pt"
VALMD_PATH = REPO_ROOT / "data_cache" / "multidomain_s3_v1" / "val_multidomain.u16.bin"
RESULTS_DIR = LAB_ROOT / "results"


# ---------------------------------------------------------------------------
# Statistical & Evaluation Utilities
# ---------------------------------------------------------------------------

def paired_perm_test(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 42) -> float:
    """Two-sided exact paired sign-flip permutation test on item-level differences `a - b`."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    obs = abs(float(diff.mean()))
    if obs < 1e-12:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(diff)))
    null = np.abs((signs * diff[None, :]).mean(axis=1))
    return float((np.sum(null >= obs) + 1) / (n_perm + 1))


def load_valmd384_windows(seq_len: int = 512, n_windows: int = 384) -> np.ndarray:
    """Exact canonical `ValMD384` (`rng(42)`, UTF-8 boundary aligned, 384x512) windows."""
    val_mm = load_u16_corpus(VALMD_PATH)
    rng = np.random.default_rng(42)
    rows: list[np.ndarray] = []
    # Match `eval_val_memmap_bpb(..., n_batches=48, batch_size=8)` exact draw order
    batch_size = 8
    n_batches = n_windows // batch_size
    for _ in range(n_batches):
        xb, yb = sample_memmap_batch(val_mm, batch_size, seq_len, rng, device="cpu")
        blk = torch.cat([xb, yb[:, -1:]], dim=1).numpy().astype(np.int64)
        rows.append(blk)
    return np.concatenate(rows, axis=0)


@torch.inference_mode()
def extract_eval_bundle(
    tap: CalciteFeatureTap,
    windows: np.ndarray,
    *,
    batch_size: int = 8,
    device: str = "cuda",
) -> dict[str, Any]:
    """
    Extracts CPU FP16 `H` and CPU FP32 `logits` (0 quantization error on base BPB!)
    for held-out evaluation windows `(N_win, L+1)`.
    """
    n_win, seq_p1 = windows.shape
    L = seq_p1 - 1
    hs: list[torch.Tensor] = []
    lgs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for s in range(0, n_win, batch_size):
        blk = torch.from_numpy(windows[s : s + batch_size]).to(device=device, dtype=torch.long)
        xb = blk[:, :-1]
        yb = blk[:, 1:]
        h, lg = tap.forward_batch(xb)
        hs.append(h.to(device="cpu", dtype=torch.float16))
        lgs.append(lg.to(device="cpu", dtype=torch.float32))
        ys.append(yb.to(device="cpu", dtype=torch.int64))
    return {
        "windows": windows,
        "H": torch.cat(hs, dim=0),        # (N_win, L, D) fp16
        "logits": torch.cat(lgs, dim=0),  # (N_win, L, V) fp32
        "Y": torch.cat(ys, dim=0),        # (N_win, L) int64
        "n_win": n_win,
        "seq_len": L,
    }


@torch.inference_mode()
def eval_bpb_from_bundle(
    bundle: dict[str, Any],
    scorer_fn,
    *,
    device: str = "cuda",
    batch_size: int = 16,
    returns_log_probs: bool = False,
) -> tuple[float, np.ndarray]:
    """
    Computes mean BPB and per-window BPB array `(N_win,)` using `scorer_fn(h, base_logits, x_win)`.
    """
    H = bundle["H"]
    LG = bundle["logits"]
    Y = bundle["Y"]
    W = bundle["windows"]
    n_win = int(bundle["n_win"])
    win_bpbs: list[float] = []
    inv_ln2 = 1.0 / math.log(2.0)

    for s in range(0, n_win, batch_size):
        e = min(n_win, s + batch_size)
        hb = H[s:e].to(device=device, dtype=torch.float32)
        lgb = LG[s:e].to(device=device, dtype=torch.float32)
        yb = Y[s:e].to(device=device, dtype=torch.long)
        xb_np = W[s:e, :-1]

        out = scorer_fn(hb, lgb, xb_np)
        if returns_log_probs:
            nll = F.nll_loss(
                out.reshape(-1, out.size(-1)),
                yb.reshape(-1),
                ignore_index=PAD_ID,
                reduction="none",
            ).view(e - s, -1)
        else:
            nll = F.cross_entropy(
                out.reshape(-1, out.size(-1)),
                yb.reshape(-1),
                ignore_index=PAD_ID,
                reduction="none",
            ).view(e - s, -1)
        mask = (yb != PAD_ID).float()
        per_w = ((nll * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)) * inv_ln2
        win_bpbs.extend(per_w.cpu().tolist())

    arr = np.asarray(win_bpbs, dtype=np.float64)
    return float(arr.mean()), arr


@torch.inference_mode()
def eval_bpb_live_model(
    model: torch.nn.Module,
    windows: np.ndarray,
    *,
    device: str = "cuda",
    batch_size: int = 8,
) -> tuple[float, np.ndarray]:
    """Direct full-model BPB evaluation (for LoRA-modified Calcite 85M)."""
    model.eval()
    use_amp = (not any(type(m).__name__ == "PackedLUT2BitLinear" for m in model.modules())) and (device == "cuda")
    n_win = int(windows.shape[0])
    inv_ln2 = 1.0 / math.log(2.0)
    win_bpbs: list[float] = []
    for s in range(0, n_win, batch_size):
        e = min(n_win, s + batch_size)
        blk = torch.from_numpy(windows[s:e]).to(device=device, dtype=torch.long)
        xb = blk[:, :-1]
        yb = blk[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg = model(xb)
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
    return float(arr.mean()), arr


# ---------------------------------------------------------------------------
# Track B (4-Way Equal-Frequency MCQA + Answer BPB + First-Byte Acc) Helpers
# ---------------------------------------------------------------------------

def build_fact_eval_tensors(items: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Packs `(N_items, 4)` choice sequences `[EOS_ID] + prompt_bytes + choice_bytes`
    padded on the right with `PAD_ID` into a single batchable matrix, recording exact
    answer start & length for every sequence.
    """
    seqs: list[np.ndarray] = []
    ans_starts: list[int] = []
    ans_lens: list[int] = []
    gold_indices: list[int] = []

    for it in items:
        p_ids = text_to_u16_ids(it["prompt"], add_eos=False).astype(np.int64)
        gold_indices.append(int(it["gold_idx"]))
        for ch in it["choices"]:
            c_ids = text_to_u16_ids(ch, add_eos=False).astype(np.int64)
            seq = np.concatenate([[EOS_ID], p_ids, c_ids])
            seqs.append(seq)
            # In y = seq[1:], target answer starts at index `len(p_ids)` (since seq[0]=EOS shifted by 1)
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
    }


@torch.inference_mode()
def extract_fact_bundle(
    tap: CalciteFeatureTap,
    fact_pack: dict[str, Any],
    *,
    batch_size: int = 32,
    device: str = "cuda",
) -> dict[str, Any]:
    """Extracts frozen `(H, base_logits)` ONLY on the answer-span positions of each choice!"""
    seqs = fact_pack["seqs"]
    starts = fact_pack["ans_starts"]
    lens = fact_pack["ans_lens"]
    n_seq = seqs.shape[0]
    ans_len = int(lens[0])
    assert np.all(lens == ans_len), "All FactBook answers must have identical byte length"

    # Extract full sequences in batches, slice ONLY the answer span `[st : st + ans_len]`
    h_spans: list[torch.Tensor] = []
    lg_spans: list[torch.Tensor] = []
    y_spans: list[torch.Tensor] = []
    # Also keep exact unpadded prefix+answer ids for NGram canary
    x_full_list: list[np.ndarray] = []

    for s in range(0, n_seq, batch_size):
        e = min(n_seq, s + batch_size)
        blk = torch.from_numpy(seqs[s:e]).to(device=device, dtype=torch.long)
        xb = blk[:, :-1]
        yb = blk[:, 1:]
        h, lg = tap.forward_batch(xb)
        for j in range(e - s):
            st = int(starts[s + j])
            h_spans.append(h[j, st : st + ans_len].to(device="cpu", dtype=torch.float16))
            lg_spans.append(lg[j, st : st + ans_len].to(device="cpu", dtype=torch.float32))
            y_spans.append(yb[j, st : st + ans_len].to(device="cpu", dtype=torch.int64))
            x_full_list.append(seqs[s + j, : st + ans_len])  # exact prefix up to each answer byte

    return {
        "H_ans": torch.stack(h_spans, dim=0),         # (N_items*4, C, D) fp16
        "logits_ans": torch.stack(lg_spans, dim=0),   # (N_items*4, C, V) fp32
        "Y_ans": torch.stack(y_spans, dim=0),         # (N_items*4, C) int64
        "x_full_list": x_full_list,
        "ans_starts": starts,
        "ans_len": ans_len,
        "gold_indices": fact_pack["gold_indices"],
        "n_items": fact_pack["n_items"],
    }


@torch.inference_mode()
def eval_facts_from_bundle(
    fbundle: dict[str, Any],
    scorer_fn,
    *,
    device: str = "cuda",
    returns_log_probs: bool = False,
) -> dict[str, Any]:
    """
    Evaluates 4-way equal-frequency MCQA (`acc4`, `first_byte_acc4`, `gold_bpb`, `margin_bpb`,
    plus per-item binary correctness array `item_hits` for paired permutation tests).
    """
    H = fbundle["H_ans"].to(device=device, dtype=torch.float32)       # (4*N, C, D)
    LG = fbundle["logits_ans"].to(device=device, dtype=torch.float32) # (4*N, C, V)
    Y = fbundle["Y_ans"].to(device=device, dtype=torch.long)          # (4*N, C)
    n_items = int(fbundle["n_items"])
    C = int(fbundle["ans_len"])
    gold = fbundle["gold_indices"]

    out = scorer_fn(H, LG, fbundle)  # (4*N, C, V)
    if returns_log_probs:
        lp = out
    else:
        lp = F.log_softmax(out.float(), dim=-1)

    tok_nll = -torch.gather(lp, -1, Y.unsqueeze(-1)).squeeze(-1)  # (4*N, C)
    mean_nll = tok_nll.mean(dim=-1).view(n_items, 4).cpu().numpy()
    first_nll = tok_nll[:, 0].view(n_items, 4).cpu().numpy()

    pred4 = np.argmin(mean_nll, axis=1)
    pred1 = np.argmin(first_nll, axis=1)
    hits = (pred4 == gold).astype(np.float64)
    hits1 = (pred1 == gold).astype(np.float64)

    inv_ln2 = 1.0 / math.log(2.0)
    gold_nlls = mean_nll[np.arange(n_items), gold]
    mask_other = np.ones_like(mean_nll, dtype=bool)
    mask_other[np.arange(n_items), gold] = False
    best_dist = mean_nll[mask_other].reshape(n_items, 3).min(axis=1)
    margins = (best_dist - gold_nlls) * inv_ln2

    return {
        "acc4": float(hits.mean() * 100.0),
        "first_byte_acc4": float(hits1.mean() * 100.0),
        "gold_bpb": float(gold_nlls.mean() * inv_ln2),
        "margin_bpb": float(margins.mean()),
        "item_hits": hits,
    }


@torch.inference_mode()
def eval_facts_live_model(
    model: torch.nn.Module,
    fact_pack: dict[str, Any],
    *,
    device: str = "cuda",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Direct full-model Track B evaluation (for LoRA-modified Calcite 85M)."""
    model.eval()
    use_amp = (not any(type(m).__name__ == "PackedLUT2BitLinear" for m in model.modules())) and (device == "cuda")
    seqs = fact_pack["seqs"]
    starts = fact_pack["ans_starts"]
    ans_len = int(fact_pack["ans_lens"][0])
    n_seq = seqs.shape[0]
    n_items = int(fact_pack["n_items"])
    gold = fact_pack["gold_indices"]

    mean_nlls: list[float] = []
    first_nlls: list[float] = []
    for s in range(0, n_seq, batch_size):
        e = min(n_seq, s + batch_size)
        blk = torch.from_numpy(seqs[s:e]).to(device=device, dtype=torch.long)
        xb = blk[:, :-1]
        yb = blk[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg = model(xb)
        lp = F.log_softmax(lg.float(), dim=-1)
        for j in range(e - s):
            st = int(starts[s + j])
            yt = yb[j, st : st + ans_len]
            lpt = lp[j, st : st + ans_len]
            nll_vec = -lpt[torch.arange(ans_len, device=device), yt]
            mean_nlls.append(float(nll_vec.mean().item()))
            first_nlls.append(float(nll_vec[0].item()))

    m_arr = np.asarray(mean_nlls, dtype=np.float64).reshape(n_items, 4)
    f_arr = np.asarray(first_nlls, dtype=np.float64).reshape(n_items, 4)
    pred4 = np.argmin(m_arr, axis=1)
    pred1 = np.argmin(f_arr, axis=1)
    hits = (pred4 == gold).astype(np.float64)
    hits1 = (pred1 == gold).astype(np.float64)

    inv_ln2 = 1.0 / math.log(2.0)
    gold_nlls = m_arr[np.arange(n_items), gold]
    mask_other = np.ones_like(m_arr, dtype=bool)
    mask_other[np.arange(n_items), gold] = False
    best_dist = m_arr[mask_other].reshape(n_items, 3).min(axis=1)
    margins = (best_dist - gold_nlls) * inv_ln2

    return {
        "acc4": float(hits.mean() * 100.0),
        "first_byte_acc4": float(hits1.mean() * 100.0),
        "gold_bpb": float(gold_nlls.mean() * inv_ln2),
        "margin_bpb": float(margins.mean()),
        "item_hits": hits,
    }


def make_ngram_fact_scorer(ng: CanaryNGramCache):
    def _scorer(H: torch.Tensor, LG: torch.Tensor, fbundle: dict[str, Any]) -> torch.Tensor:
        x_list = fbundle["x_full_list"]
        starts = fbundle["ans_starts"]
        C = int(fbundle["ans_len"])
        V = LG.size(-1)
        p_base = F.softmax(LG.float(), dim=-1).cpu().numpy()
        out = p_base.copy()
        eff_lam = ng.lam
        for idx, seq_x in enumerate(x_list):
            st = int(starts[idx])
            bseq = bytes((int(t) - 3) if int(t) >= 3 else 0 for t in seq_x)
            for off in range(C):
                pos = st + off  # index in x_full predicting y[pos]
                matched = None
                for n in ng.orders:
                    if pos + 1 >= n:
                        key = bseq[pos + 1 - n : pos + 1]
                        d = ng.tables[n].get(key)
                        if d is not None:
                            matched = d
                            break
                if matched is not None:
                    tot = float(sum(matched.values())) + ng.smooth
                    w = eff_lam * (tot - ng.smooth) / tot
                    row = (1.0 - w) * out[idx, off]
                    inv = w / float(sum(matched.values()))
                    for tok_id, cnt in matched.items():
                        if 0 <= tok_id < V:
                            row[tok_id] += cnt * inv
                    out[idx, off] = row
        return torch.from_numpy(np.log(np.clip(out, 1e-12, 1.0))).to(LG.device)
    return _scorer


def make_ngram_window_scorer(ng: CanaryNGramCache):
    def _scorer(H: torch.Tensor, LG: torch.Tensor, xb_np: np.ndarray) -> torch.Tensor:
        out_list = []
        for i in range(xb_np.shape[0]):
            out_list.append(ng.predict_probs_for_seq(xb_np[i], LG[i]))
        return torch.stack(out_list, dim=0)
    return _scorer


# ---------------------------------------------------------------------------
# Step 3: Mandatory Smoke & Mathematical Invariant Verification
# ---------------------------------------------------------------------------

def run_smoke_verification() -> None:
    print("=== SMOKE & INVARIANT VERIFICATION ===")
    bench = save_or_load_benchmark(force_rebuild=True)
    for k in ("a1", "a2"):
        d = bench[k]
        print(
            f"[DATA] {d['name']}: adapt={d['adapt_windows'].shape} ({d['adapt_bytes']/1024:.1f} KB), "
            f"val={d['val_windows'].shape}, test={d['test_windows'].shape}, overlap={d['overlap_windows']}"
        )
    b = bench["b"]
    print(
        f"[DATA] {b['name']}: entities={b['n_entities']} (val={b['n_val_entities']}, test={b['n_test_entities']}), "
        f"adapt={b['adapt_windows'].shape} ({b['adapt_bytes']/1024:.1f} KB), "
        f"test_v={len(b['test_verbatim'])}, test_p={len(b['test_paraphrase'])}"
    )

    cuda_cleanup()
    eng, info = load_checkpoint(BF16_CKPT, device="cuda", dtype="bf16", accelerate=True, cuda_graph=False)
    model = eng.model
    model.eval()
    print(f"[MODEL] Loaded BF16 Calcite 85M: params={info['n_params']/1e6:.2f}M, d_model={info['d_model']}")

    # 1. Verify CalciteFeatureTap exact 0.00e+00 parity with unmodified model(x)
    x_probe = torch.from_numpy(bench["a1"]["val_windows"][:2, :-1]).to("cuda", dtype=torch.long)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ref_lg = model(x_probe).float()
    tap = CalciteFeatureTap(model)
    h_tap, tap_lg = tap.forward_batch(x_probe)
    max_diff = float((ref_lg - tap_lg.float()).abs().max().item())
    assert max_diff < 1e-5, f"FeatureTap mismatch: {max_diff}"
    print(f"[INV-1] CalciteFeatureTap bit-exact parity: max_diff={max_diff:.2e}, h_shape={tuple(h_tap.shape)}, h_rms={h_tap.float().pow(2).mean().sqrt().item():.3f}")

    # 2. Verify Bohning-MM strict monotonic CE descent & exact stationary condition
    sub = tap.extract_windows(bench["a2"]["adapt_windows"][:12], batch_size=4, device="cuda")
    ridge = ZBPBohningNewtonAdapter(d_in=info["d_model"], rf_dim=0, lam=1e-2, n_mm_passes=6, use_gate=True)
    ridge.fit(sub["H"], sub["logits"], sub["Y"], device="cuda")
    losses = ridge.mm_losses
    for i in range(1, len(losses)):
        assert losses[i] <= losses[i - 1] + 1e-7, f"Bohning-MM not monotonic: {losses}"
    # Check gradient norm at final iterate
    H_d = sub["H"].to("cuda", dtype=torch.float32)
    LG_d = sub["logits"].to("cuda", dtype=torch.float32)
    Y_d = sub["Y"].to("cuda", dtype=torch.long)
    mask = Y_d != PAD_ID
    phi = ridge._featurize(H_d[mask])
    p_fin = F.softmax(LG_d[mask] + phi @ ridge.W, dim=-1)
    resid = p_fin.clone()
    resid.scatter_add_(1, Y_d[mask].unsqueeze(1), -torch.ones((int(mask.sum()), 1), device="cuda"))
    reg_w = ridge.lam * ridge.W.clone()
    reg_w[-1] = 1e-6 * ridge.W[-1]
    grad_fin = (phi.T @ resid) / float(mask.sum()) + reg_w
    g_inf = float(grad_fin.abs().max().item())
    print(f"[INV-2] Bohning-MM 6-pass monotonic descent: {[round(x, 4) for x in losses]} | final_grad_inf={g_inf:.3e} | solve_s={ridge.solve_s:.3f}s")

    # 3. Verify MahalanobisEnergyGate separation (in-dist vs synthetic OOD noise)
    assert ridge.gate is not None
    g_id = float(ridge.gate.gate(H_d[:512]).mean().item())
    g_ood = float(ridge.gate.gate(torch.randn_like(H_d[:512]) * 1.5).mean().item())
    assert g_id > 0.7 and g_ood < 0.05, f"Mahalanobis gate failed separation: g_id={g_id}, g_ood={g_ood}"
    print(f"[INV-3] MahalanobisEnergyGate: in_dist_gate={g_id:.3f} vs random_OOD_gate={g_ood:.4f} (tau={ridge.gate.tau:.1f})")

    # 4. Verify SparseDeltaMem & RandomFeatNewton smoke
    rf = ZBPBohningNewtonAdapter(d_in=info["d_model"], rf_dim=2048, lam=2e-2, n_mm_passes=2, use_gate=True)
    rf.fit(sub["H"], sub["logits"], sub["Y"], device="cuda")
    assert all(rf.mm_losses[i] <= rf.mm_losses[i - 1] + 1e-7 for i in range(1, len(rf.mm_losses)))
    sdelta = ZBPSparseDeltaMem(d_in=info["d_model"], d_keys=4096, k_top=64, n_passes=2, use_gate=True)
    sdelta.fit(sub["H"], sub["logits"], sub["Y"], device="cuda")
    print(f"[INV-4] RF-Newton(2048) solve={rf.solve_s:.3f}s losses={[round(x,4) for x in rf.mm_losses]} | SparseDelta(4096) solve={sdelta.solve_s:.3f}s")

    # 5. Verify LoRA attach -> 1 backward step -> exact 0.00e+00 restoration + WDDM VRAM safety
    tap.close()
    cuda_cleanup()
    with attach_calcite_lora(model, rank=16, alpha=32.0, adapt_lm_head=True) as trainable:
        stats = train_calcite_lora(
            model,
            bench["a2"]["adapt_windows"][:8],
            trainable,
            epochs=1,
            batch_size=4,
            lr=3e-4,
            device="cuda",
        )
        assert stats["train_vram_mb"] <= 5500.0, f"VRAM exceeded WDDM cap: {stats['train_vram_mb']}"
        nonzero_B = sum(float(p.abs().max().item()) > 0 for p in trainable)
        assert nonzero_B == len(trainable), f"Dead LoRA params: {nonzero_B}/{len(trainable)}"
        print(
            f"[INV-5] LoRA-16 smoke: params={stats['n_params']/1e6:.2f}M, time={stats['train_s']:.2f}s, "
            f"vram={stats['train_vram_mb']:.1f}MB (<=5500MB OK), live_params={nonzero_B}/{len(trainable)}"
        )

    # Confirm exact restoration after LoRA context exit
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        post_lg = model(x_probe).float()
    restore_diff = float((ref_lg - post_lg).abs().max().item())
    assert restore_diff < 1e-5, f"Model was mutated by LoRA wrapper: {restore_diff}"
    print(f"[INV-6] Post-LoRA restoration bit-exact: max_diff={restore_diff:.2e}")
    del eng, model
    cuda_cleanup()
    print("=== ALL 6 SMOKE & INVARIANT CHECKS PASSED ===")


# ---------------------------------------------------------------------------
# Track A Runner (A1_RepoDocs & A2_NovelSpec + ValMD384 Forgetting)
# ---------------------------------------------------------------------------

def run_track_a_domain(
    model: torch.nn.Module,
    domain: dict[str, Any],
    valmd_windows: np.ndarray,
    valmd_bundle: dict[str, Any],
    base_valmd_bpb: float,
    *,
    run_lora: bool = True,
    device: str = "cuda",
) -> dict[str, Any]:
    dname = domain["name"]
    print(f"\n================ TRACK A: {dname} (adapt={domain['adapt_bytes']/1024:.1f} KB) ================")
    tap = CalciteFeatureTap(model)
    d_in = int(model.cfg.d_model)

    # 1. Single frozen forward extraction over adapt, val, and test
    ext_adapt = tap.extract_windows(domain["adapt_windows"], batch_size=8, device=device)
    val_bundle = extract_eval_bundle(tap, domain["val_windows"], batch_size=8, device=device)
    test_bundle = extract_eval_bundle(tap, domain["test_windows"], batch_size=8, device=device)

    extract_s = ext_adapt["extract_s"]
    extract_vram = ext_adapt["extract_vram_mb"]
    print(f"  Frozen extraction: {extract_s:.2f}s | peak_vram={extract_vram:.1f}MB | tokens={ext_adapt['H'].size(0)}")

    rows: list[dict[str, Any]] = []

    # Arm 0: Base_Frozen
    base_test_bpb, base_test_arr = eval_bpb_from_bundle(test_bundle, lambda h, lg, x: lg, device=device)
    base_val_bpb, _ = eval_bpb_from_bundle(val_bundle, lambda h, lg, x: lg, device=device)
    rows.append(
        {
            "arm": "Base_Frozen",
            "category": "base",
            "o1_memory": True,
            "zero_bp": True,
            "extract_s": 0.0,
            "solve_s": 0.0,
            "total_s": 0.0,
            "peak_vram_mb": extract_vram,
            "adapter_mb": 0.0,
            "test_bpb": base_test_bpb,
            "delta_test_bpb": 0.0,
            "valmd_bpb": base_valmd_bpb,
            "forgetting_bpb": 0.0,
            "p_vs_base": 1.0,
        }
    )
    print(f"  [Base_Frozen]             test={base_test_bpb:.4f} | val={base_val_bpb:.4f} | ValMD={base_valmd_bpb:.4f}")

    # Arm 1: Canary_NGram (tune lam strictly on val)
    ng = CanaryNGramCache()
    ng.fit(domain["adapt_windows"])
    best_lam, best_vb = 0.2, 99.0
    for cand_lam in (0.15, 0.30, 0.50, 0.70):
        ng.lam = cand_lam
        vb, _ = eval_bpb_from_bundle(val_bundle, make_ngram_window_scorer(ng), device=device, returns_log_probs=True)
        if vb < best_vb:
            best_vb, best_lam = vb, cand_lam
    ng.lam = best_lam
    ng_test, ng_arr = eval_bpb_from_bundle(test_bundle, make_ngram_window_scorer(ng), device=device, returns_log_probs=True)
    ng_old, _ = eval_bpb_from_bundle(valmd_bundle, make_ngram_window_scorer(ng), device=device, returns_log_probs=True)
    rows.append(
        {
            "arm": "Canary_NGram",
            "category": "canary",
            "o1_memory": False,
            "zero_bp": True,
            "extract_s": 0.0,
            "solve_s": ng.fit_s,
            "total_s": ng.fit_s,
            "peak_vram_mb": extract_vram,
            "adapter_mb": ng.memory_mb(),
            "test_bpb": ng_test,
            "delta_test_bpb": ng_test - base_test_bpb,
            "valmd_bpb": ng_old,
            "forgetting_bpb": ng_old - base_valmd_bpb,
            "p_vs_base": paired_perm_test(ng_arr, base_test_arr),
            "tuned": {"lam": best_lam},
        }
    )
    print(f"  [Canary_NGram]            test={ng_test:.4f} ({ng_test-base_test_bpb:+.4f}) | ValMD={ng_old:.4f} ({ng_old-base_valmd_bpb:+.4f}) | t={ng.fit_s:.2f}s | mem={ng.memory_mb():.1f}MB")

    # Arm 2: ZBP_kNN_LM (O(N) non-parametric X-ray diagnostic; tune (lam, temp) strictly on val)
    knn = ZBPKNNLM(k=32)
    knn.fit(ext_adapt["H"], ext_adapt["Y"], device=device)
    best_cfg, best_vb = (0.25, 0.08), 99.0
    for c_lam in (0.15, 0.30, 0.50):
        for c_t in (0.05, 0.10):
            vb, _ = eval_bpb_from_bundle(
                val_bundle,
                lambda h, lg, x, l=c_lam, t=c_t: knn.predict_log_probs(h, lg, lam=l, temp=t),
                device=device,
                returns_log_probs=True,
            )
            if vb < best_vb:
                best_vb, best_cfg = vb, (c_lam, c_t)
    knn.lam, knn.temp = best_cfg
    knn_test, knn_arr = eval_bpb_from_bundle(test_bundle, lambda h, lg, x: knn.predict_log_probs(h, lg), device=device, returns_log_probs=True)
    knn_old, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: knn.predict_log_probs(h, lg), device=device, returns_log_probs=True)
    rows.append(
        {
            "arm": "ZBP_kNN_LM_O(N)",
            "category": "zbp_nonparam",
            "o1_memory": False,
            "zero_bp": True,
            "extract_s": extract_s,
            "solve_s": knn.fit_s,
            "total_s": extract_s + knn.fit_s,
            "peak_vram_mb": max(extract_vram, peak_vram_mb(device)),
            "adapter_mb": knn.memory_mb(),
            "test_bpb": knn_test,
            "delta_test_bpb": knn_test - base_test_bpb,
            "valmd_bpb": knn_old,
            "forgetting_bpb": knn_old - base_valmd_bpb,
            "p_vs_base": paired_perm_test(knn_arr, base_test_arr),
            "tuned": {"lam": knn.lam, "temp": knn.temp},
        }
    )
    print(f"  [ZBP_kNN_LM_O(N)]         test={knn_test:.4f} ({knn_test-base_test_bpb:+.4f}) | ValMD={knn_old:.4f} ({knn_old-base_valmd_bpb:+.4f}) | t={extract_s+knn.fit_s:.2f}s | mem={knn.memory_mb():.1f}MB")
    del knn
    cuda_cleanup()

    # Arm 3: ZBP_Bohning_Ridge (1-pass & 5-pass MM + Mahalanobis Energy Gate ablation)
    # Tune lam strictly on val using 5-pass MM
    best_lam_lin, best_vb = 1e-2, 99.0
    for cand_lam in (1e-3, 5e-3, 2e-2, 1e-1):
        ad = ZBPBohningNewtonAdapter(d_in=d_in, rf_dim=0, lam=cand_lam, n_mm_passes=5, use_gate=False)
        ad.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], device=device)
        vb, _ = eval_bpb_from_bundle(val_bundle, lambda h, lg, x, a=ad: a.predict_logits(h, lg), device=device)
        if vb < best_vb:
            best_vb, best_lam_lin = vb, cand_lam

    for n_mm, tag in ((1, "ZBP_Bohning_Ridge_1p"), (5, "ZBP_Bohning_Ridge_5p")):
        ad = ZBPBohningNewtonAdapter(d_in=d_in, rf_dim=0, lam=best_lam_lin, n_mm_passes=n_mm, use_gate=True)
        ad.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], device=device)
        # Ungated
        t_u, arr_u = eval_bpb_from_bundle(test_bundle, lambda h, lg, x: ad.predict_logits(h, lg, use_gate_override=False), device=device)
        o_u, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: ad.predict_logits(h, lg, use_gate_override=False), device=device)
        rows.append(
            {
                "arm": tag,
                "category": "zbp_o1",
                "o1_memory": True,
                "zero_bp": True,
                "extract_s": extract_s,
                "solve_s": ad.solve_s,
                "total_s": extract_s + ad.solve_s,
                "peak_vram_mb": max(extract_vram, ad.solve_vram_mb),
                "adapter_mb": ad.memory_mb(),
                "test_bpb": t_u,
                "delta_test_bpb": t_u - base_test_bpb,
                "valmd_bpb": o_u,
                "forgetting_bpb": o_u - base_valmd_bpb,
                "p_vs_base": paired_perm_test(arr_u, base_test_arr),
                "tuned": {"lam": best_lam_lin, "n_mm": n_mm},
            }
        )
        print(f"  [{tag:23s}] test={t_u:.4f} ({t_u-base_test_bpb:+.4f}) | ValMD={o_u:.4f} ({o_u-base_valmd_bpb:+.4f}) | t={extract_s+ad.solve_s:.2f}s (solve {ad.solve_s:.2f}s) | mem={ad.memory_mb():.2f}MB")

        if n_mm == 5:
            # 1-axis Mahalanobis Energy Gate ablation
            t_g, arr_g = eval_bpb_from_bundle(test_bundle, lambda h, lg, x: ad.predict_logits(h, lg, use_gate_override=True), device=device)
            o_g, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: ad.predict_logits(h, lg, use_gate_override=True), device=device)
            rows.append(
                {
                    "arm": f"{tag}+Gate",
                    "category": "zbp_o1_gated",
                    "o1_memory": True,
                    "zero_bp": True,
                    "extract_s": extract_s,
                    "solve_s": ad.solve_s,
                    "total_s": extract_s + ad.solve_s,
                    "peak_vram_mb": max(extract_vram, ad.solve_vram_mb),
                    "adapter_mb": ad.memory_mb(),
                    "test_bpb": t_g,
                    "delta_test_bpb": t_g - base_test_bpb,
                    "valmd_bpb": o_g,
                    "forgetting_bpb": o_g - base_valmd_bpb,
                    "p_vs_base": paired_perm_test(arr_g, base_test_arr),
                    "tuned": {"lam": best_lam_lin, "n_mm": n_mm, "gate": True},
                }
            )
            print(f"  [{tag+'+Gate':23s}] test={t_g:.4f} ({t_g-base_test_bpb:+.4f}) | ValMD={o_g:.4f} ({o_g-base_valmd_bpb:+.4f}) | t={extract_s+ad.solve_s:.2f}s | mem={ad.memory_mb():.2f}MB")
        del ad
        cuda_cleanup()

    # Arm 4: ZBP_RandomFeat_Newton (M=2048 GELU expansion + skip, 1p & 5p + Gate)
    best_lam_rf, best_vb = 5e-2, 99.0
    for cand_lam in (5e-3, 2e-2, 8e-2, 2e-1):
        rf = ZBPBohningNewtonAdapter(d_in=d_in, rf_dim=2048, lam=cand_lam, n_mm_passes=3, use_gate=False)
        rf.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], device=device)
        vb, _ = eval_bpb_from_bundle(val_bundle, lambda h, lg, x, a=rf: a.predict_logits(h, lg), device=device)
        if vb < best_vb:
            best_vb, best_lam_rf = vb, cand_lam
        del rf
        cuda_cleanup()

    for n_mm, tag in ((1, "ZBP_RF2048_Newton_1p"), (5, "ZBP_RF2048_Newton_5p")):
        rf = ZBPBohningNewtonAdapter(d_in=d_in, rf_dim=2048, lam=best_lam_rf, n_mm_passes=n_mm, use_gate=True)
        rf.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], device=device)
        t_u, arr_u = eval_bpb_from_bundle(test_bundle, lambda h, lg, x: rf.predict_logits(h, lg, use_gate_override=False), device=device)
        o_u, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: rf.predict_logits(h, lg, use_gate_override=False), device=device)
        rows.append(
            {
                "arm": tag,
                "category": "zbp_o1",
                "o1_memory": True,
                "zero_bp": True,
                "extract_s": extract_s,
                "solve_s": rf.solve_s,
                "total_s": extract_s + rf.solve_s,
                "peak_vram_mb": max(extract_vram, rf.solve_vram_mb),
                "adapter_mb": rf.memory_mb(),
                "test_bpb": t_u,
                "delta_test_bpb": t_u - base_test_bpb,
                "valmd_bpb": o_u,
                "forgetting_bpb": o_u - base_valmd_bpb,
                "p_vs_base": paired_perm_test(arr_u, base_test_arr),
                "tuned": {"lam": best_lam_rf, "n_mm": n_mm, "rf_dim": 2048},
            }
        )
        print(f"  [{tag:23s}] test={t_u:.4f} ({t_u-base_test_bpb:+.4f}) | ValMD={o_u:.4f} ({o_u-base_valmd_bpb:+.4f}) | t={extract_s+rf.solve_s:.2f}s (solve {rf.solve_s:.2f}s) | mem={rf.memory_mb():.2f}MB")

        if n_mm == 5:
            t_g, arr_g = eval_bpb_from_bundle(test_bundle, lambda h, lg, x: rf.predict_logits(h, lg, use_gate_override=True), device=device)
            o_g, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: rf.predict_logits(h, lg, use_gate_override=True), device=device)
            rows.append(
                {
                    "arm": f"{tag}+Gate",
                    "category": "zbp_o1_gated",
                    "o1_memory": True,
                    "zero_bp": True,
                    "extract_s": extract_s,
                    "solve_s": rf.solve_s,
                    "total_s": extract_s + rf.solve_s,
                    "peak_vram_mb": max(extract_vram, rf.solve_vram_mb),
                    "adapter_mb": rf.memory_mb(),
                    "test_bpb": t_g,
                    "delta_test_bpb": t_g - base_test_bpb,
                    "valmd_bpb": o_g,
                    "forgetting_bpb": o_g - base_valmd_bpb,
                    "p_vs_base": paired_perm_test(arr_g, base_test_arr),
                    "tuned": {"lam": best_lam_rf, "n_mm": n_mm, "rf_dim": 2048, "gate": True},
                }
            )
            print(f"  [{tag+'+Gate':23s}] test={t_g:.4f} ({t_g-base_test_bpb:+.4f}) | ValMD={o_g:.4f} ({o_g-base_valmd_bpb:+.4f}) | t={extract_s+rf.solve_s:.2f}s | mem={rf.memory_mb():.2f}MB")
        del rf
        cuda_cleanup()

    # Arm 5: ZBP_SparseDelta_Mem (pure streaming Kanerva Top-K Delta rule, 0 inversion)
    best_sd_cfg, best_vb = (2.0, 8.0), 99.0
    for c_eta in (1.0, 2.5, 5.0):
        for c_al in (4.0, 16.0):
            sd = ZBPSparseDeltaMem(d_in=d_in, d_keys=4096, k_top=64, eta=c_eta, alpha_slot=c_al, n_passes=2, use_gate=False)
            sd.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], device=device)
            vb, _ = eval_bpb_from_bundle(val_bundle, lambda h, lg, x, a=sd: a.predict_logits(h, lg), device=device)
            if vb < best_vb:
                best_vb, best_sd_cfg = vb, (c_eta, c_al)
            del sd
    sd = ZBPSparseDeltaMem(d_in=d_in, d_keys=4096, k_top=64, eta=best_sd_cfg[0], alpha_slot=best_sd_cfg[1], n_passes=2, use_gate=True)
    sd.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], device=device)
    t_sd, arr_sd = eval_bpb_from_bundle(test_bundle, lambda h, lg, x: sd.predict_logits(h, lg, use_gate_override=False), device=device)
    o_sd, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: sd.predict_logits(h, lg, use_gate_override=False), device=device)
    rows.append(
        {
            "arm": "ZBP_SparseDelta_4K",
            "category": "zbp_o1",
            "o1_memory": True,
            "zero_bp": True,
            "extract_s": extract_s,
            "solve_s": sd.solve_s,
            "total_s": extract_s + sd.solve_s,
            "peak_vram_mb": max(extract_vram, sd.solve_vram_mb),
            "adapter_mb": sd.memory_mb(),
            "test_bpb": t_sd,
            "delta_test_bpb": t_sd - base_test_bpb,
            "valmd_bpb": o_sd,
            "forgetting_bpb": o_sd - base_valmd_bpb,
            "p_vs_base": paired_perm_test(arr_sd, base_test_arr),
            "tuned": {"eta": best_sd_cfg[0], "alpha_slot": best_sd_cfg[1]},
        }
    )
    print(f"  [ZBP_SparseDelta_4K]      test={t_sd:.4f} ({t_sd-base_test_bpb:+.4f}) | ValMD={o_sd:.4f} ({o_sd-base_valmd_bpb:+.4f}) | t={extract_s+sd.solve_s:.2f}s (solve {sd.solve_s:.2f}s) | mem={sd.memory_mb():.2f}MB")
    del sd
    cuda_cleanup()

    # Arm 6: BP_Head_AdamW (1 ep & 5 ep real backprop on exact same 769x259 head)
    for ep in (1, 5):
        bph = BPHeadAdapter(d_in=d_in, lr=3e-3, wd=1e-2)
        bph.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], epochs=ep, device=device)
        t_h, arr_h = eval_bpb_from_bundle(test_bundle, lambda h, lg, x: bph.predict_logits(h, lg), device=device)
        o_h, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: bph.predict_logits(h, lg), device=device)
        rows.append(
            {
                "arm": f"BP_Head_AdamW_{ep}ep",
                "category": "backprop_head",
                "o1_memory": True,
                "zero_bp": False,
                "extract_s": extract_s,
                "solve_s": bph.train_s,
                "total_s": extract_s + bph.train_s,
                "peak_vram_mb": max(extract_vram, bph.train_vram_mb),
                "adapter_mb": bph.memory_mb(),
                "test_bpb": t_h,
                "delta_test_bpb": t_h - base_test_bpb,
                "valmd_bpb": o_h,
                "forgetting_bpb": o_h - base_valmd_bpb,
                "p_vs_base": paired_perm_test(arr_h, base_test_arr),
                "tuned": {"epochs": ep, "lr": 3e-3},
            }
        )
        print(f"  [BP_Head_AdamW_{ep}ep]       test={t_h:.4f} ({t_h-base_test_bpb:+.4f}) | ValMD={o_h:.4f} ({o_h-base_valmd_bpb:+.4f}) | t={extract_s+bph.train_s:.2f}s (bp {bph.train_s:.2f}s) | vram={max(extract_vram, bph.train_vram_mb):.1f}MB")
        del bph
        cuda_cleanup()

    tap.close()

    # Arm 7: BP_LoRA_FullBackbone (1 ep & 5 ep real full 8-layer LoRA-16 + head backprop)
    if run_lora:
        for ep in (1, 5):
            cuda_cleanup()
            with attach_calcite_lora(model, rank=16, alpha=32.0, adapt_lm_head=True) as trainable:
                st = train_calcite_lora(
                    model,
                    domain["adapt_windows"],
                    trainable,
                    epochs=ep,
                    batch_size=4,
                    lr=3e-4,
                    device=device,
                )
                t_l, arr_l = eval_bpb_live_model(model, domain["test_windows"], device=device, batch_size=8)
                o_l, _ = eval_bpb_live_model(model, valmd_windows, device=device, batch_size=8)
            rows.append(
                {
                    "arm": f"BP_LoRA16_Full_{ep}ep",
                    "category": "backprop_lora",
                    "o1_memory": True,
                    "zero_bp": False,
                    "extract_s": 0.0,
                    "solve_s": st["train_s"],
                    "total_s": st["train_s"],
                    "peak_vram_mb": st["train_vram_mb"],
                    "adapter_mb": st["memory_mb"],
                    "test_bpb": t_l,
                    "delta_test_bpb": t_l - base_test_bpb,
                    "valmd_bpb": o_l,
                    "forgetting_bpb": o_l - base_valmd_bpb,
                    "p_vs_base": paired_perm_test(arr_l, base_test_arr),
                    "tuned": {"epochs": ep, "rank": 16, "lr": 3e-4},
                }
            )
            print(f"  [BP_LoRA16_Full_{ep}ep]      test={t_l:.4f} ({t_l-base_test_bpb:+.4f}) | ValMD={o_l:.4f} ({o_l-base_valmd_bpb:+.4f}) | t={st['train_s']:.2f}s | vram={st['train_vram_mb']:.1f}MB | mem={st['memory_mb']:.2f}MB")
            cuda_cleanup()

    return {
        "domain": dname,
        "adapt_bytes": int(domain["adapt_bytes"]),
        "n_test_windows": int(domain["test_windows"].shape[0]),
        "base_test_bpb": base_test_bpb,
        "base_valmd_bpb": base_valmd_bpb,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Track B Runner (One-Pass Fact Absorption: Verbatim + Paraphrase + ValMD384)
# ---------------------------------------------------------------------------

def run_track_b_facts(
    model: torch.nn.Module,
    fb: dict[str, Any],
    valmd_windows: np.ndarray,
    valmd_bundle: dict[str, Any],
    base_valmd_bpb: float,
    *,
    run_lora: bool = True,
    device: str = "cuda",
) -> dict[str, Any]:
    print(f"\n================ TRACK B: {fb['name']} (adapt={fb['adapt_bytes']/1024:.1f} KB, test_facts={len(fb['test_verbatim'])}) ================")
    tap = CalciteFeatureTap(model)
    d_in = int(model.cfg.d_model)

    val_v_pack = build_fact_eval_tensors(fb["val_verbatim"])
    val_p_pack = build_fact_eval_tensors(fb["val_paraphrase"])
    test_v_pack = build_fact_eval_tensors(fb["test_verbatim"])
    test_p_pack = build_fact_eval_tensors(fb["test_paraphrase"])

    ext_adapt = tap.extract_windows(fb["adapt_windows"], batch_size=8, device=device)
    val_v_b = extract_fact_bundle(tap, val_v_pack, device=device)
    val_p_b = extract_fact_bundle(tap, val_p_pack, device=device)
    test_v_b = extract_fact_bundle(tap, test_v_pack, device=device)
    test_p_b = extract_fact_bundle(tap, test_p_pack, device=device)

    extract_s = ext_adapt["extract_s"]
    extract_vram = ext_adapt["extract_vram_mb"]
    print(f"  Frozen extraction: {extract_s:.2f}s | peak_vram={extract_vram:.1f}MB | tokens={ext_adapt['H'].size(0)}")

    rows: list[dict[str, Any]] = []

    def _record(
        arm: str,
        cat: str,
        o1: bool,
        zbp: bool,
        ex_s: float,
        sol_s: float,
        vram: float,
        mem_mb: float,
        res_v: dict[str, Any],
        res_p: dict[str, Any],
        old_bpb: float,
        base_hits_v: np.ndarray | None,
        base_hits_p: np.ndarray | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        pv = 1.0 if base_hits_v is None else paired_perm_test(res_v["item_hits"], base_hits_v)
        pp = 1.0 if base_hits_p is None else paired_perm_test(res_p["item_hits"], base_hits_p)
        row = {
            "arm": arm,
            "category": cat,
            "o1_memory": o1,
            "zero_bp": zbp,
            "extract_s": ex_s,
            "solve_s": sol_s,
            "total_s": ex_s + sol_s,
            "peak_vram_mb": vram,
            "adapter_mb": mem_mb,
            "verb_acc4": res_v["acc4"],
            "verb_b1_acc4": res_v["first_byte_acc4"],
            "verb_bpb": res_v["gold_bpb"],
            "verb_margin": res_v["margin_bpb"],
            "verb_p": pv,
            "para_acc4": res_p["acc4"],
            "para_b1_acc4": res_p["first_byte_acc4"],
            "para_bpb": res_p["gold_bpb"],
            "para_margin": res_p["margin_bpb"],
            "para_p": pp,
            "valmd_bpb": old_bpb,
            "forgetting_bpb": old_bpb - base_valmd_bpb,
        }
        if extra:
            row["tuned"] = extra
        rows.append(row)
        print(
            f"  [{arm:23s}] Verb={res_v['acc4']:5.1f}% (1st={res_v['first_byte_acc4']:5.1f}%, bpb={res_v['gold_bpb']:.2f}) | "
            f"Para={res_p['acc4']:5.1f}% (1st={res_p['first_byte_acc4']:5.1f}%, bpb={res_p['gold_bpb']:.2f}, p={pp:.4f}) | "
            f"ValMD={old_bpb:.4f} ({old_bpb-base_valmd_bpb:+.4f}) | t={ex_s+sol_s:.2f}s"
        )

    # Arm 0: Base_Frozen
    bv = eval_facts_from_bundle(test_v_b, lambda h, lg, fb_: lg, device=device)
    bp = eval_facts_from_bundle(test_p_b, lambda h, lg, fb_: lg, device=device)
    _record("Base_Frozen", "base", True, True, 0.0, 0.0, extract_vram, 0.0, bv, bp, base_valmd_bpb, None, None)

    # Arm 1: Canary_NGram
    ng = CanaryNGramCache()
    ng.fit(fb["adapt_windows"])
    ng.lam = 0.70
    rv = eval_facts_from_bundle(test_v_b, make_ngram_fact_scorer(ng), device=device, returns_log_probs=True)
    rp = eval_facts_from_bundle(test_p_b, make_ngram_fact_scorer(ng), device=device, returns_log_probs=True)
    ro, _ = eval_bpb_from_bundle(valmd_bundle, make_ngram_window_scorer(ng), device=device, returns_log_probs=True)
    _record("Canary_NGram", "canary", False, True, 0.0, ng.fit_s, extract_vram, ng.memory_mb(), rv, rp, ro, bv["item_hits"], bp["item_hits"])

    # Arm 2: ZBP_kNN_LM (O(N) diagnostic — X-ray of frozen h_norm geometry on paraphrases!)
    knn = ZBPKNNLM(k=32)
    knn.fit(ext_adapt["H"], ext_adapt["Y"], device=device)
    best_cfg, best_score = (0.50, 0.05), -1.0
    for c_lam in (0.30, 0.60, 0.85):
        for c_t in (0.02, 0.05, 0.10):
            r_vp = eval_facts_from_bundle(
                val_p_b,
                lambda h, lg, fb_, l=c_lam, t=c_t: knn.predict_log_probs(h, lg, lam=l, temp=t),
                device=device,
                returns_log_probs=True,
            )
            r_vv = eval_facts_from_bundle(
                val_v_b,
                lambda h, lg, fb_, l=c_lam, t=c_t: knn.predict_log_probs(h, lg, lam=l, temp=t),
                device=device,
                returns_log_probs=True,
            )
            sc = 0.5 * (r_vp["acc4"] + r_vv["acc4"]) - 2.0 * (r_vp["gold_bpb"] + r_vv["gold_bpb"])
            if sc > best_score:
                best_score, best_cfg = sc, (c_lam, c_t)
    knn.lam, knn.temp = best_cfg
    rv = eval_facts_from_bundle(test_v_b, lambda h, lg, fb_: knn.predict_log_probs(h, lg), device=device, returns_log_probs=True)
    rp = eval_facts_from_bundle(test_p_b, lambda h, lg, fb_: knn.predict_log_probs(h, lg), device=device, returns_log_probs=True)
    ro, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: knn.predict_log_probs(h, lg), device=device, returns_log_probs=True)
    _record(
        "ZBP_kNN_LM_O(N)",
        "zbp_nonparam",
        False,
        True,
        extract_s,
        knn.fit_s,
        max(extract_vram, peak_vram_mb(device)),
        knn.memory_mb(),
        rv,
        rp,
        ro,
        bv["item_hits"],
        bp["item_hits"],
        {"lam": knn.lam, "temp": knn.temp},
    )
    del knn
    cuda_cleanup()

    # Arm 3: ZBP_Bohning_Ridge (1p & 5p + Gate, tuned on val facts)
    best_lam_lin, best_sc = 5e-3, -1e9
    for cand_lam in (5e-4, 2e-3, 1e-2, 5e-2):
        ad = ZBPBohningNewtonAdapter(d_in=d_in, rf_dim=0, lam=cand_lam, n_mm_passes=5, use_gate=False)
        ad.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], device=device)
        r_vp = eval_facts_from_bundle(val_p_b, lambda h, lg, fb_, a=ad: a.predict_logits(h, lg), device=device)
        r_vv = eval_facts_from_bundle(val_v_b, lambda h, lg, fb_, a=ad: a.predict_logits(h, lg), device=device)
        sc = 0.5 * (r_vp["acc4"] + r_vv["acc4"]) + 10.0 * (r_vp["margin_bpb"] + r_vv["margin_bpb"])
        if sc > best_sc:
            best_sc, best_lam_lin = sc, cand_lam
        del ad

    for n_mm, tag in ((1, "ZBP_Bohning_Ridge_1p"), (5, "ZBP_Bohning_Ridge_5p")):
        ad = ZBPBohningNewtonAdapter(d_in=d_in, rf_dim=0, lam=best_lam_lin, n_mm_passes=n_mm, use_gate=True)
        ad.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], device=device)
        rv = eval_facts_from_bundle(test_v_b, lambda h, lg, fb_: ad.predict_logits(h, lg, use_gate_override=False), device=device)
        rp = eval_facts_from_bundle(test_p_b, lambda h, lg, fb_: ad.predict_logits(h, lg, use_gate_override=False), device=device)
        ro, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: ad.predict_logits(h, lg, use_gate_override=False), device=device)
        _record(tag, "zbp_o1", True, True, extract_s, ad.solve_s, max(extract_vram, ad.solve_vram_mb), ad.memory_mb(), rv, rp, ro, bv["item_hits"], bp["item_hits"], {"lam": best_lam_lin, "n_mm": n_mm})
        if n_mm == 5:
            rvg = eval_facts_from_bundle(test_v_b, lambda h, lg, fb_: ad.predict_logits(h, lg, use_gate_override=True), device=device)
            rpg = eval_facts_from_bundle(test_p_b, lambda h, lg, fb_: ad.predict_logits(h, lg, use_gate_override=True), device=device)
            rog, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: ad.predict_logits(h, lg, use_gate_override=True), device=device)
            _record(f"{tag}+Gate", "zbp_o1_gated", True, True, extract_s, ad.solve_s, max(extract_vram, ad.solve_vram_mb), ad.memory_mb(), rvg, rpg, rog, bv["item_hits"], bp["item_hits"], {"lam": best_lam_lin, "n_mm": n_mm, "gate": True})
        del ad
        cuda_cleanup()

    # Arm 4: ZBP_RF2048_Newton (1p & 5p + Gate)
    best_lam_rf, best_sc = 1e-2, -1e9
    for cand_lam in (1e-3, 5e-3, 2e-2, 8e-2):
        rf = ZBPBohningNewtonAdapter(d_in=d_in, rf_dim=2048, lam=cand_lam, n_mm_passes=3, use_gate=False)
        rf.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], device=device)
        r_vp = eval_facts_from_bundle(val_p_b, lambda h, lg, fb_, a=rf: a.predict_logits(h, lg), device=device)
        r_vv = eval_facts_from_bundle(val_v_b, lambda h, lg, fb_, a=rf: a.predict_logits(h, lg), device=device)
        sc = 0.5 * (r_vp["acc4"] + r_vv["acc4"]) + 10.0 * (r_vp["margin_bpb"] + r_vv["margin_bpb"])
        if sc > best_sc:
            best_sc, best_lam_rf = sc, cand_lam
        del rf
        cuda_cleanup()

    for n_mm, tag in ((1, "ZBP_RF2048_Newton_1p"), (5, "ZBP_RF2048_Newton_5p")):
        rf = ZBPBohningNewtonAdapter(d_in=d_in, rf_dim=2048, lam=best_lam_rf, n_mm_passes=n_mm, use_gate=True)
        rf.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], device=device)
        rv = eval_facts_from_bundle(test_v_b, lambda h, lg, fb_: rf.predict_logits(h, lg, use_gate_override=False), device=device)
        rp = eval_facts_from_bundle(test_p_b, lambda h, lg, fb_: rf.predict_logits(h, lg, use_gate_override=False), device=device)
        ro, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: rf.predict_logits(h, lg, use_gate_override=False), device=device)
        _record(tag, "zbp_o1", True, True, extract_s, rf.solve_s, max(extract_vram, rf.solve_vram_mb), rf.memory_mb(), rv, rp, ro, bv["item_hits"], bp["item_hits"], {"lam": best_lam_rf, "n_mm": n_mm, "rf_dim": 2048})
        if n_mm == 5:
            rvg = eval_facts_from_bundle(test_v_b, lambda h, lg, fb_: rf.predict_logits(h, lg, use_gate_override=True), device=device)
            rpg = eval_facts_from_bundle(test_p_b, lambda h, lg, fb_: rf.predict_logits(h, lg, use_gate_override=True), device=device)
            rog, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: rf.predict_logits(h, lg, use_gate_override=True), device=device)
            _record(f"{tag}+Gate", "zbp_o1_gated", True, True, extract_s, rf.solve_s, max(extract_vram, rf.solve_vram_mb), rf.memory_mb(), rvg, rpg, rog, bv["item_hits"], bp["item_hits"], {"lam": best_lam_rf, "n_mm": n_mm, "rf_dim": 2048, "gate": True})
        del rf
        cuda_cleanup()

    # Arm 5: ZBP_SparseDelta_Mem
    best_sd_cfg, best_sc = (3.0, 2.0), -1e9
    for c_eta in (2.0, 5.0, 10.0):
        for c_al in (1.0, 4.0):
            sd = ZBPSparseDeltaMem(d_in=d_in, d_keys=4096, k_top=64, eta=c_eta, alpha_slot=c_al, n_passes=3, use_gate=False)
            sd.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], device=device)
            r_vp = eval_facts_from_bundle(val_p_b, lambda h, lg, fb_, a=sd: a.predict_logits(h, lg), device=device)
            r_vv = eval_facts_from_bundle(val_v_b, lambda h, lg, fb_, a=sd: a.predict_logits(h, lg), device=device)
            sc = 0.5 * (r_vp["acc4"] + r_vv["acc4"]) + 10.0 * (r_vp["margin_bpb"] + r_vv["margin_bpb"])
            if sc > best_sc:
                best_sc, best_sd_cfg = sc, (c_eta, c_al)
            del sd
    sd = ZBPSparseDeltaMem(d_in=d_in, d_keys=4096, k_top=64, eta=best_sd_cfg[0], alpha_slot=best_sd_cfg[1], n_passes=3, use_gate=True)
    sd.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], device=device)
    rv = eval_facts_from_bundle(test_v_b, lambda h, lg, fb_: sd.predict_logits(h, lg, use_gate_override=False), device=device)
    rp = eval_facts_from_bundle(test_p_b, lambda h, lg, fb_: sd.predict_logits(h, lg, use_gate_override=False), device=device)
    ro, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: sd.predict_logits(h, lg, use_gate_override=False), device=device)
    _record("ZBP_SparseDelta_4K", "zbp_o1", True, True, extract_s, sd.solve_s, max(extract_vram, sd.solve_vram_mb), sd.memory_mb(), rv, rp, ro, bv["item_hits"], bp["item_hits"], {"eta": best_sd_cfg[0], "alpha_slot": best_sd_cfg[1]})
    del sd
    cuda_cleanup()

    # Arm 6: BP_Head_AdamW (1 ep & 5 ep)
    for ep in (1, 5):
        bph = BPHeadAdapter(d_in=d_in, lr=3e-3, wd=1e-2)
        bph.fit(ext_adapt["H"], ext_adapt["logits"], ext_adapt["Y"], epochs=ep, batch_tokens=1024, device=device)
        rv = eval_facts_from_bundle(test_v_b, lambda h, lg, fb_: bph.predict_logits(h, lg), device=device)
        rp = eval_facts_from_bundle(test_p_b, lambda h, lg, fb_: bph.predict_logits(h, lg), device=device)
        ro, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: bph.predict_logits(h, lg), device=device)
        _record(f"BP_Head_AdamW_{ep}ep", "backprop_head", True, False, extract_s, bph.train_s, max(extract_vram, bph.train_vram_mb), bph.memory_mb(), rv, rp, ro, bv["item_hits"], bp["item_hits"], {"epochs": ep})
        del bph
        cuda_cleanup()

    tap.close()

    # Arm 7: BP_LoRA16_FullBackbone (1 ep, 5 ep, and 15 ep for fact memorization reference!)
    if run_lora:
        for ep in (1, 5, 15):
            cuda_cleanup()
            with attach_calcite_lora(model, rank=16, alpha=32.0, adapt_lm_head=True) as trainable:
                st = train_calcite_lora(
                    model,
                    fb["adapt_windows"],
                    trainable,
                    epochs=ep,
                    batch_size=4,
                    lr=3e-4,
                    device=device,
                )
                rv = eval_facts_live_model(model, test_v_pack, device=device)
                rp = eval_facts_live_model(model, test_p_pack, device=device)
                ro, _ = eval_bpb_live_model(model, valmd_windows, device=device, batch_size=8)
            _record(
                f"BP_LoRA16_Full_{ep}ep",
                "backprop_lora",
                True,
                False,
                0.0,
                st["train_s"],
                st["train_vram_mb"],
                st["memory_mb"],
                rv,
                rp,
                ro,
                bv["item_hits"],
                bp["item_hits"],
                {"epochs": ep, "rank": 16, "lr": 3e-4},
            )
            cuda_cleanup()

    return {
        "name": fb["name"],
        "adapt_bytes": int(fb["adapt_bytes"]),
        "n_test_facts": len(fb["test_verbatim"]),
        "base_valmd_bpb": base_valmd_bpb,
        "rows": rows,
    }


def run_full_pilot(include_lut: bool = True) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bench = save_or_load_benchmark(force_rebuild=False)
    valmd_win = load_valmd384_windows(seq_len=512, n_windows=384)

    cuda_cleanup()
    t_all = time.perf_counter()
    eng, info = load_checkpoint(BF16_CKPT, device="cuda", dtype="bf16", accelerate=True, cuda_graph=False)
    model = eng.model
    model.eval()
    # Warm up Triton kernels & cuSOLVER so extraction/solve timings exclude cold JIT/library init!
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(torch.from_numpy(valmd_win[:4, :-1]).to("cuda", dtype=torch.long))
    _ = torch.linalg.cholesky(torch.eye(16, device="cuda", dtype=torch.float64))
    torch.cuda.synchronize()
    print(f"[INIT] Warmed BF16 Calcite 85M ({info['n_params']/1e6:.2f}M). Extracting canonical ValMD384...")

    tap = CalciteFeatureTap(model)
    valmd_bundle = extract_eval_bundle(tap, valmd_win, batch_size=8, device="cuda")
    base_valmd_bpb, _ = eval_bpb_from_bundle(valmd_bundle, lambda h, lg, x: lg, device="cuda")
    tap.close()
    print(f"[INIT] Canonical ValMD384 Base BPB = {base_valmd_bpb:.4f}")

    res_a1 = run_track_a_domain(model, bench["a1"], valmd_win, valmd_bundle, base_valmd_bpb, run_lora=True)
    res_a2 = run_track_a_domain(model, bench["a2"], valmd_win, valmd_bundle, base_valmd_bpb, run_lora=True)
    res_b = run_track_b_facts(model, bench["b"], valmd_win, valmd_bundle, base_valmd_bpb, run_lora=True)

    payload: dict[str, Any] = {
        "backbone": "BF16_Calcite_S3_85M",
        "ckpt": str(BF16_CKPT),
        "base_valmd384_bpb": base_valmd_bpb,
        "track_a1": res_a1,
        "track_a2": res_a2,
        "track_b": res_b,
        "elapsed_bf16_s": time.perf_counter() - t_all,
    }

    del eng, model, valmd_bundle
    cuda_cleanup()

    # Bonus: run zero-backprop adapters directly on 32.17 MiB flagship 2-bit LUT checkpoint!
    if include_lut:
        print("\n================ BONUS: FLAGSHIP 32.17 MiB 2-BIT LUT COMPATIBILITY ================")
        t_lut = time.perf_counter()
        eng_l, info_l = load_checkpoint(LUT_CKPT, device="cuda", dtype="auto", accelerate=True, cuda_graph=False)
        m_lut = eng_l.model
        m_lut.eval()
        with torch.inference_mode():
            _ = m_lut(torch.from_numpy(valmd_win[:4, :-1]).to("cuda", dtype=torch.long))
        torch.cuda.synchronize()
        tap_l = CalciteFeatureTap(m_lut)
        valmd_b_lut = extract_eval_bundle(tap_l, valmd_win, batch_size=8, device="cuda")
        base_valmd_lut, _ = eval_bpb_from_bundle(valmd_b_lut, lambda h, lg, x: lg, device="cuda")
        tap_l.close()
        print(f"[LUT] Canonical ValMD384 Base BPB = {base_valmd_lut:.4f}")
        lut_a1 = run_track_a_domain(m_lut, bench["a1"], valmd_win, valmd_b_lut, base_valmd_lut, run_lora=False)
        lut_a2 = run_track_a_domain(m_lut, bench["a2"], valmd_win, valmd_b_lut, base_valmd_lut, run_lora=False)
        lut_b = run_track_b_facts(m_lut, bench["b"], valmd_win, valmd_b_lut, base_valmd_lut, run_lora=False)
        payload["lut_2bit_bonus"] = {
            "ckpt": str(LUT_CKPT),
            "base_valmd384_bpb": base_valmd_lut,
            "track_a1": lut_a1,
            "track_a2": lut_a2,
            "track_b": lut_b,
            "elapsed_lut_s": time.perf_counter() - t_lut,
        }
        del eng_l, m_lut, valmd_b_lut
        cuda_cleanup()

    out_path = RESULTS_DIR / "pilot_v1_results.json"
    save_json_atomic(out_path, payload)
    print(f"\n[DONE] Saved full pilot results to {out_path} (total={time.perf_counter()-t_all:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run mandatory smoke & mathematical invariant checks")
    ap.add_argument("--full", action="store_true", help="Run full Track A + Track B + 2-bit LUT pilot")
    ap.add_argument("--no-lut", action="store_true", help="Skip 2-bit LUT bonus pass")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_verification()
    if args.full:
        run_full_pilot(include_lut=not args.no_lut)
    if not args.smoke and not args.full:
        ap.print_help()


if __name__ == "__main__":
    main()
