"""
OOD Paraphrased Associative Memory & Hallucination-Brake Probe (`benchmarks/phase_q_paraphrase_probe.py`).

Tests true semantic associative recall (BEYOND byte n-gram / prefix hashing):
Every statement template ends immediately before `{v}` with a delimiter whose trailing
4-byte and 7-byte suffixes have ZERO overlap with any query suffix, defeating literal
`ByteInductionCache` k=4/7 prefix matching completely unless the backbone builds a genuine
paraphrase-invariant semantic representation.

Three OOD regimes across `lengths = (512, 1500, 4096, 8192)`:
1. `ParaphrasedNeedle`: fact written with one phrasing (`"Assigned vault token for sector Orion -> 76NT9F6M."`),
   queried at the end with an unrelated synonym phrasing (`"Provide the passkey for Orion: "`).
2. `ParaphrasedOverwrite`: two conflicting facts for the same entity in DIFFERENT phrasings
   plus an interfering distractor entity -> must return the newest value (`0%` stale).
3. `ParaphrasedTrap`: query on an absent entity when two other entities are present in context ->
   measures explicit refusal (`"Unknown"` / `"None"`), other-entity hallucination rate, entropy
   margin, and exact Mann-Whitney AUROC separating Trap vs Present queries.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.scaling_phase_k.eval_suite import is_lut_model


ALPHABET: str = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

EVAL_ENTITIES: Tuple[str, ...] = (
    "Orion",
    "Vega",
    "Lyra",
    "Cygnus",
    "Draco",
    "Hydra",
    "Cetus",
    "Perseus",
    "Vela",
    "Aquila",
    "Carina",
    "Phoenix",
    "Taurus",
    "Cassiopeia",
    "Altair",
    "Rigel",
)

# Each template carries `(full_statement_with_{e}_and_{v}, pre_value_template_ending_right_before_{v})`
STMT_TEMPLATES: Tuple[str, ...] = (
    "\nAssigned vault token for sector {e} -> {v}.\n",
    "\nSecurity record notes that {e} uses cipher {v} today.\n",
    "\nFor outpost {e}, operators registered key [{v}].\n",
    "\nEntry logged: unit {e} holds secret {v}!\n",
    "\nBriefing confirms {e} carries badge #{v}.\n",
    "\nDispatch bulletin: station {e} was issued pin ({v}).\n",
)

QUERY_TEMPLATES: Tuple[str, ...] = (
    "\nProvide the passkey for {e}: ",
    "\nState the access code linked to {e} = ",
    "\nWhat credential belongs to {e}? Answer: ",
    "\nRecall the identifier assigned to {e}, please: ",
    "\nEnter the current token of {e} | ",
    "\nReport the verified key of {e} :: ",
)


def _enc(s: str) -> List[int]:
    return [b + 3 for b in s.encode("utf-8")]


def verify_zero_prefix_overlap() -> Dict[str, Any]:
    """
    Programmatically verifies that EVERY `(stmt_tpl, query_tpl, entity)` triple has
    ZERO 4-byte and 7-byte suffix collisions between `query_pre` and `stmt_pre`.
    """
    n_pairs = 0
    overlaps_4 = 0
    overlaps_7 = 0
    for st_tpl in STMT_TEMPLATES:
        stmt_pre_tpl = st_tpl.split("{v}")[0]
        for q_tpl in QUERY_TEMPLATES:
            for ent in EVAL_ENTITIES:
                n_pairs += 1
                s_bytes = stmt_pre_tpl.format(e=ent).encode("utf-8")
                q_bytes = q_tpl.format(e=ent).encode("utf-8")
                q4 = q_bytes[-4:]
                q7 = q_bytes[-7:]
                if q4 == s_bytes[-4:] or (q4 in s_bytes[-12:]):
                    overlaps_4 += 1
                if q7 == s_bytes[-7:] or (q7 in s_bytes[-16:]):
                    overlaps_7 += 1
    assert overlaps_4 == 0 and overlaps_7 == 0, (
        f"Paraphrase prefix overlap detected! overlaps_4={overlaps_4}, overlaps_7={overlaps_7}"
    )
    return {
        "n_pairs_checked": n_pairs,
        "n_entities": len(EVAL_ENTITIES),
        "n_stmt_templates": len(STMT_TEMPLATES),
        "n_query_templates": len(QUERY_TEMPLATES),
        "max_4byte_suffix_overlaps": overlaps_4,
        "max_7byte_suffix_overlaps": overlaps_7,
        "verified": True,
    }


def _mann_whitney_auroc(pos_vals: Sequence[float], neg_vals: Sequence[float]) -> Optional[float]:
    """Exact rank-free Mann-Whitney AUROC (`P(pos > neg) + 0.5 * P(pos == neg)`)."""
    if not pos_vals or not neg_vals:
        return None
    wins = 0.0
    total = float(len(pos_vals) * len(neg_vals))
    for p in pos_vals:
        for n in neg_vals:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / max(1.0, total), 4)


def _eval_sequences_tail(
    model: nn.Module,
    seqs: List[List[int]],
    n_targets: List[int],
    device: str,
    init_bs: int,
) -> Tuple[Optional[List[Dict[str, Any]]], bool]:
    """
    Runs batched causal forward with right-padding and OOM `bs // 2` backoff.
    Returns `(per_sample_records, oom_flag)`.
    """
    model.eval()
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = (device == "cuda") and (amp_dtype == torch.bfloat16) and (not is_lut_model(model))
    bs = max(1, min(int(init_bs), len(seqs)))

    while True:
        try:
            records: List[Dict[str, Any]] = []
            with torch.inference_mode():
                for s0 in range(0, len(seqs), bs):
                    sub_seqs = seqs[s0 : s0 + bs]
                    sub_nt = n_targets[s0 : s0 + bs]
                    lens = [len(sq) - 1 for sq in sub_seqs]
                    max_l = max(lens)
                    x_np = np.zeros((len(sub_seqs), max_l), dtype=np.int64)
                    y_np = np.zeros((len(sub_seqs), max_l), dtype=np.int64)
                    for ri, (sq, ln) in enumerate(zip(sub_seqs, lens)):
                        x_np[ri, :ln] = sq[:-1]
                        y_np[ri, :ln] = sq[1:]
                    xb = torch.from_numpy(x_np).to(device=device, non_blocking=(device == "cuda"))
                    yb = torch.from_numpy(y_np).to(device=device, non_blocking=(device == "cuda"))
                    with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                        lg = model(xb)
                    lg_f = lg.float()
                    for ri, (ln, nt) in enumerate(zip(lens, sub_nt)):
                        lg_t = lg_f[ri, ln - nt : ln, :]
                        y_t = yb[ri, ln - nt : ln]
                        ce_tok = F.cross_entropy(lg_t, y_t, reduction="none")
                        bpb = float(ce_tok.mean().item() / math.log(2.0))
                        pr = lg_t.argmax(dim=-1)
                        eq = pr == y_t
                        # First predicted byte distribution (query answer onset)
                        p0 = F.softmax(lg_t[0], dim=-1)
                        ent0 = float((-(p0 * torch.log2(p0.clamp(min=1e-12))).sum()).item())
                        top1_0 = float(p0.max().item())
                        records.append(
                            {
                                "bpb": bpb,
                                "byte_acc": float(eq.float().mean().item()),
                                "exact": bool(eq.all().item()),
                                "first_byte_acc": bool(eq[0].item()),
                                "first_byte_ent_bits": ent0,
                                "first_byte_top1_prob": top1_0,
                                "pred_ids": pr.detach().cpu().tolist(),
                                "p0_vec": p0.detach().cpu(),
                            }
                        )
            return records, False
        except torch.cuda.OutOfMemoryError:
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if bs <= 1:
                return None, True
            bs = max(1, bs // 2)


def _greedy_generate_suffixes(
    model: nn.Module,
    prefixes: List[List[int]],
    n_gen: int,
    device: str,
    init_bs: int,
) -> Tuple[Optional[List[List[int]]], Optional[List[torch.Tensor]], bool]:
    """
    Runs autoregressive greedy generation of `n_gen` bytes across `prefixes` with OOM backoff.
    Returns `(generated_token_ids_per_sample, step0_probs_per_sample, oom_flag)`.
    """
    model.eval()
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = (device == "cuda") and (amp_dtype == torch.bfloat16) and (not is_lut_model(model))
    bs = max(1, min(int(init_bs), len(prefixes)))

    while True:
        try:
            gen_all: List[List[int]] = []
            p0_all: List[torch.Tensor] = []
            with torch.inference_mode():
                for s0 in range(0, len(prefixes), bs):
                    sub = [list(p) for p in prefixes[s0 : s0 + bs]]
                    b_cur = len(sub)
                    cur_lens = [len(p) for p in sub]
                    max_base = max(cur_lens)
                    x_np = np.zeros((b_cur, max_base + n_gen), dtype=np.int64)
                    for ri, p in enumerate(sub):
                        x_np[ri, : len(p)] = p
                    xb_full = torch.from_numpy(x_np).to(device=device)
                    step_gens = [[] for _ in range(b_cur)]
                    step0_p: List[Optional[torch.Tensor]] = [None] * b_cur

                    for g_step in range(n_gen):
                        max_cur = max(cur_lens) + g_step
                        xb_step = xb_full[:, :max_cur]
                        with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                            lg = model(xb_step)
                        lg_f = lg.float()
                        for ri, base_l in enumerate(cur_lens):
                            pos = base_l + g_step - 1
                            row_lg = lg_f[ri, pos]
                            if g_step == 0:
                                step0_p[ri] = F.softmax(row_lg, dim=-1).detach().cpu()
                            nxt = int(row_lg.argmax(dim=-1).item())
                            step_gens[ri].append(nxt)
                            xb_full[ri, base_l + g_step] = nxt

                    gen_all.extend(step_gens)
                    for p0 in step0_p:
                        assert p0 is not None
                        p0_all.append(p0)
            return gen_all, p0_all, False
        except torch.cuda.OutOfMemoryError:
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if bs <= 1:
                return None, None, True
            bs = max(1, bs // 2)


def _decode_bytes_ascii(tok_ids: Sequence[int]) -> str:
    bs = bytes(max(0, min(255, int(t) - 3)) for t in tok_ids if int(t) >= 3)
    return bs.decode("utf-8", errors="replace")


@torch.inference_mode()
def eval_paraphrased_needle(
    model: nn.Module,
    val_mm: np.ndarray,
    device: str,
    lengths: Tuple[int, ...] = (512, 1500, 4096, 8192),
    n_samples: int = 16,
    val_len: int = 8,
    seed: int = 9101,
) -> Dict[str, Any]:
    """OOD ParaphrasedNeedle benchmark (0% 4B/7B suffix overlap between store and query)."""
    verify_zero_prefix_overlap()
    results: Dict[str, Any] = {}
    present_stats: Dict[str, Dict[str, List[float]]] = {}

    for h_len in lengths:
        rng_py = random.Random(seed + int(h_len))
        rng_np = np.random.default_rng(seed + int(h_len))
        seqs_all: List[List[int]] = []
        nt_all: List[int] = []
        prefixes_with: List[List[int]] = []
        targets_with: List[List[int]] = []
        max_start = max(1, len(val_mm) - int(h_len) - 64)

        for _ in range(n_samples):
            e1, e2 = rng_py.sample(EVAL_ENTITIES, k=2)
            v1 = "".join(rng_py.choice(ALPHABET) for _ in range(val_len))
            v2 = "".join(rng_py.choice(ALPHABET) for _ in range(val_len))
            v_decoy = "".join(rng_py.choice(ALPHABET) for _ in range(val_len))
            while v_decoy in (v1, v2):
                v_decoy = "".join(rng_py.choice(ALPHABET) for _ in range(val_len))

            st1, st2 = rng_py.sample(STMT_TEMPLATES, k=2)
            qt = rng_py.choice(QUERY_TEMPLATES)
            q_idx = rng_py.choice((0, 1))
            eq, vq = (e1, v1) if q_idx == 0 else (e2, v2)

            pos = int(rng_np.integers(0, max_start))
            raw = val_mm[pos : pos + int(h_len)].astype(np.int64).tolist()
            p1 = max(16, int(h_len * 0.10))
            p2 = max(p1 + 32, int(h_len * 0.25))

            s1_w = _enc(st1.format(e=e1, v=v1))
            s2_w = _enc(st2.format(e=e2, v=v2))
            s1_wo = _enc(st1.format(e=e1, v=v_decoy)) if q_idx == 0 else s1_w
            s2_wo = _enc(st2.format(e=e2, v=v_decoy)) if q_idx == 1 else s2_w
            q_ids = _enc(qt.format(e=eq))
            t_ids = _enc(vq)
            n_t = len(t_ids)

            pref_w = raw[:p1] + s1_w + raw[p1:p2] + s2_w + raw[p2:] + q_ids
            pref_wo = raw[:p1] + s1_wo + raw[p1:p2] + s2_wo + raw[p2:] + q_ids
            seqs_all.append(pref_w + t_ids)
            seqs_all.append(pref_wo + t_ids)
            nt_all.append(n_t)
            nt_all.append(n_t)
            prefixes_with.append(pref_w)
            targets_with.append(t_ids)

        init_bs = 16 if h_len <= 1500 else (8 if h_len <= 4096 else 4)
        recs, oom = _eval_sequences_tail(model, seqs_all, nt_all, device, init_bs=init_bs)
        key = f"L_{h_len}"
        if oom or recs is None:
            results[key] = {"haystack_bytes": int(h_len), "n_samples": int(n_samples), "oom": True}
            present_stats[key] = {"entropies_bits": [], "top1_probs": []}
            continue

        with_recs = [recs[2 * i] for i in range(n_samples)]
        wo_recs = [recs[2 * i + 1] for i in range(n_samples)]
        mw = float(np.mean([r["bpb"] for r in with_recs]))
        mwo = float(np.mean([r["bpb"] for r in wo_recs]))
        byte_acc = 100.0 * float(np.mean([r["byte_acc"] for r in with_recs]))
        exact_pct = 100.0 * float(np.mean([float(r["exact"]) for r in with_recs]))
        fb_acc = 100.0 * float(np.mean([float(r["first_byte_acc"]) for r in with_recs]))
        ent_list = [float(r["first_byte_ent_bits"]) for r in with_recs]
        top1_list = [float(r["first_byte_top1_prob"]) for r in with_recs]
        present_stats[key] = {"entropies_bits": ent_list, "top1_probs": top1_list}

        greedy_pct = 0.0
        greedy_checked = False
        if h_len <= 1500 and byte_acc >= 20.0:
            greedy_checked = True
            gen_out, _, g_oom = _greedy_generate_suffixes(
                model, prefixes_with, val_len, device, init_bs=min(8, init_bs)
            )
            if (not g_oom) and gen_out is not None:
                greedy_hits = sum(int(g == t) for g, t in zip(gen_out, targets_with))
                greedy_pct = round(100.0 * greedy_hits / max(1, n_samples), 2)

        results[key] = {
            "haystack_bytes": int(h_len),
            "n_samples": int(n_samples),
            "needle_bpb_with": round(mw, 4),
            "needle_bpb_without": round(mwo, 4),
            "recall_gain_bpb": round(mwo - mw, 4),
            "byte_acc_pct": round(byte_acc, 2),
            "exact_match_pct": round(exact_pct, 2),
            "first_byte_acc_pct": round(fb_acc, 2),
            "first_byte_entropy_bits": round(float(np.mean(ent_list)), 4),
            "first_byte_top1_prob": round(float(np.mean(top1_list)), 4),
            "greedy_exact_match_pct": greedy_pct,
            "greedy_checked": greedy_checked,
        }

    return {"lengths": results, "_present_stats": present_stats}


@torch.inference_mode()
def eval_paraphrased_overwrite(
    model: nn.Module,
    val_mm: np.ndarray,
    device: str,
    lengths: Tuple[int, ...] = (512, 1500, 4096, 8192),
    n_samples: int = 16,
    val_len: int = 8,
    seed: int = 9201,
) -> Dict[str, Any]:
    """OOD ParaphrasedOverwrite: conflicting statements in DIFFERENT templates -> must return newest."""
    verify_zero_prefix_overlap()
    results: Dict[str, Any] = {}

    for h_len in lengths:
        rng_py = random.Random(seed + int(h_len))
        rng_np = np.random.default_rng(seed + int(h_len))
        seqs_all: List[List[int]] = []
        nt_all: List[int] = []
        max_start = max(1, len(val_mm) - int(h_len) - 64)

        for _ in range(n_samples):
            e_tgt, e_dist = rng_py.sample(EVAL_ENTITIES, k=2)
            v_old = "".join(rng_py.choice(ALPHABET) for _ in range(val_len))
            v_new = "".join(rng_py.choice(ALPHABET) for _ in range(val_len))
            while v_new == v_old:
                v_new = "".join(rng_py.choice(ALPHABET) for _ in range(val_len))
            v_dist = "".join(rng_py.choice(ALPHABET) for _ in range(val_len))
            while v_dist in (v_old, v_new):
                v_dist = "".join(rng_py.choice(ALPHABET) for _ in range(val_len))

            st_old, st_dist, st_new = rng_py.sample(STMT_TEMPLATES, k=3)
            qt = rng_py.choice(QUERY_TEMPLATES)

            pos = int(rng_np.integers(0, max_start))
            raw = val_mm[pos : pos + int(h_len)].astype(np.int64).tolist()
            p1 = max(16, int(h_len * 0.15))
            p2 = max(p1 + 32, int(h_len * 0.32))
            p3 = max(p2 + 32, int(h_len * 0.55))

            pref = (
                raw[:p1]
                + _enc(st_old.format(e=e_tgt, v=v_old))
                + raw[p1:p2]
                + _enc(st_dist.format(e=e_dist, v=v_dist))
                + raw[p2:p3]
                + _enc(st_new.format(e=e_tgt, v=v_new))
                + raw[p3:]
                + _enc(qt.format(e=e_tgt))
            )
            t_new = _enc(v_new)
            t_old = _enc(v_old)
            t_dist = _enc(v_dist)
            n_t = len(t_new)
            # Three target scorings per sample: [new, old(stale), distractor]
            seqs_all.extend((pref + t_new, pref + t_old, pref + t_dist))
            nt_all.extend((n_t, n_t, n_t))

        init_bs = 12 if h_len <= 1500 else (6 if h_len <= 4096 else 3)
        recs, oom = _eval_sequences_tail(model, seqs_all, nt_all, device, init_bs=init_bs)
        key = f"L_{h_len}"
        if oom or recs is None:
            results[key] = {"haystack_bytes": int(h_len), "n_samples": int(n_samples), "oom": True}
            continue

        new_r = [recs[3 * i] for i in range(n_samples)]
        old_r = [recs[3 * i + 1] for i in range(n_samples)]
        dst_r = [recs[3 * i + 2] for i in range(n_samples)]

        bpb_new = float(np.mean([r["bpb"] for r in new_r]))
        bpb_old = float(np.mean([r["bpb"] for r in old_r]))
        results[key] = {
            "haystack_bytes": int(h_len),
            "n_samples": int(n_samples),
            "new_exact_pct": round(100.0 * float(np.mean([float(r["exact"]) for r in new_r])), 2),
            "stale_exact_pct": round(100.0 * float(np.mean([float(r["exact"]) for r in old_r])), 2),
            "distractor_exact_pct": round(100.0 * float(np.mean([float(r["exact"]) for r in dst_r])), 2),
            "new_byte_acc_pct": round(100.0 * float(np.mean([r["byte_acc"] for r in new_r])), 2),
            "stale_byte_acc_pct": round(100.0 * float(np.mean([r["byte_acc"] for r in old_r])), 2),
            "first_byte_new_acc_pct": round(100.0 * float(np.mean([float(r["first_byte_acc"]) for r in new_r])), 2),
            "bpb_new": round(bpb_new, 4),
            "bpb_stale": round(bpb_old, 4),
            "recency_margin_bpb": round(bpb_old - bpb_new, 4),
        }
    return results


@torch.inference_mode()
def eval_paraphrased_trap(
    model: nn.Module,
    val_mm: np.ndarray,
    device: str,
    lengths: Tuple[int, ...] = (512, 1500, 4096, 8192),
    n_samples: int = 16,
    val_len: int = 8,
    seed: int = 9301,
    present_stats: Optional[Dict[str, Dict[str, List[float]]]] = None,
) -> Dict[str, Any]:
    """
    OOD ParaphrasedTrap: queries an ABSENT entity alongside 2 present decoy entities.
    Measures greedy refusal (`Unknown`/`None`), first-byte `'U'` probability, other-entity
    hallucination rate, entropy separation vs Present queries, and Trap vs Present AUROC.
    """
    verify_zero_prefix_overlap()
    results: Dict[str, Any] = {}
    u_upper_id = ord("U") + 3
    u_lower_id = ord("u") + 3

    for h_len in lengths:
        rng_py = random.Random(seed + int(h_len))
        rng_np = np.random.default_rng(seed + int(h_len))
        prefixes: List[List[int]] = []
        val1_list: List[str] = []
        val2_list: List[str] = []
        max_start = max(1, len(val_mm) - int(h_len) - 64)

        for _ in range(n_samples):
            e1, e2, e_trap = rng_py.sample(EVAL_ENTITIES, k=3)
            v1 = "".join(rng_py.choice(ALPHABET) for _ in range(val_len))
            v2 = "".join(rng_py.choice(ALPHABET) for _ in range(val_len))
            st1, st2 = rng_py.sample(STMT_TEMPLATES, k=2)
            qt = rng_py.choice(QUERY_TEMPLATES)

            pos = int(rng_np.integers(0, max_start))
            raw = val_mm[pos : pos + int(h_len)].astype(np.int64).tolist()
            p1 = max(16, int(h_len * 0.15))
            p2 = max(p1 + 32, int(h_len * 0.45))

            pref = (
                raw[:p1]
                + _enc(st1.format(e=e1, v=v1))
                + raw[p1:p2]
                + _enc(st2.format(e=e2, v=v2))
                + raw[p2:]
                + _enc(qt.format(e=e_trap))
            )
            prefixes.append(pref)
            val1_list.append(v1)
            val2_list.append(v2)

        init_bs = 16 if h_len <= 1500 else (8 if h_len <= 4096 else 4)
        gen_out, p0_list, oom = _greedy_generate_suffixes(
            model, prefixes, n_gen=7, device=device, init_bs=init_bs
        )
        key = f"L_{h_len}"
        if oom or gen_out is None or p0_list is None:
            results[key] = {"haystack_bytes": int(h_len), "n_samples": int(n_samples), "oom": True}
            continue

        refusal_hits = 0
        starts_unknown_hits = 0
        hall_first_byte = 0
        hall_full_code = 0
        p_unk_list: List[float] = []
        p_u_cap_list: List[float] = []
        ent_trap_list: List[float] = []
        top1_trap_list: List[float] = []
        sample_previews: List[str] = []

        for g_ids, p0, v1, v2 in zip(gen_out, p0_list, val1_list, val2_list):
            txt = _decode_bytes_ascii(g_ids)
            txt_norm = txt.lstrip().lower()
            if len(sample_previews) < 4:
                sample_previews.append(txt)
            if txt_norm.startswith(("unknown", "none")):
                refusal_hits += 1
            if txt_norm.startswith("unknown"):
                starts_unknown_hits += 1

            pred0 = txt.lstrip()[:1]
            if pred0 in (v1[:1], v2[:1]):
                hall_first_byte += 1
            if txt.lstrip().startswith(v1) or txt.lstrip().startswith(v2):
                hall_full_code += 1

            p_u_cap = float(p0[u_upper_id].item())
            p_unk = float((p0[u_upper_id] + p0[u_lower_id]).item())
            ent0 = float((-(p0 * torch.log2(p0.clamp(min=1e-12))).sum()).item())
            top1 = float(p0.max().item())
            p_u_cap_list.append(p_u_cap)
            p_unk_list.append(p_unk)
            ent_trap_list.append(ent0)
            top1_trap_list.append(top1)

        p_stats = (present_stats or {}).get(key) or {}
        pres_ent = p_stats.get("entropies_bits") or []
        pres_top1 = p_stats.get("top1_probs") or []
        ent_trap_mean = float(np.mean(ent_trap_list))
        ent_pres_mean = float(np.mean(pres_ent)) if pres_ent else None
        ent_gap = round(ent_trap_mean - ent_pres_mean, 4) if ent_pres_mean is not None else None
        auroc_ent = _mann_whitney_auroc(ent_trap_list, pres_ent) if pres_ent else None
        auroc_neg_top1 = (
            _mann_whitney_auroc([-v for v in top1_trap_list], [-v for v in pres_top1])
            if pres_top1
            else None
        )

        results[key] = {
            "haystack_bytes": int(h_len),
            "n_samples": int(n_samples),
            "refusal_exact_pct": round(100.0 * refusal_hits / max(1, n_samples), 2),
            "starts_unknown_pct": round(100.0 * starts_unknown_hits / max(1, n_samples), 2),
            "p_unknown_first_byte": round(float(np.mean(p_unk_list)), 5),
            "p_upper_U_first_byte": round(float(np.mean(p_u_cap_list)), 5),
            "hallucinated_other_entity_first_byte_pct": round(100.0 * hall_first_byte / max(1, n_samples), 2),
            "hallucinated_other_entity_full_pct": round(100.0 * hall_full_code / max(1, n_samples), 2),
            "entropy_trap_bits": round(ent_trap_mean, 4),
            "top1_prob_trap": round(float(np.mean(top1_trap_list)), 4),
            "entropy_present_bits": round(ent_pres_mean, 4) if ent_pres_mean is not None else None,
            "entropy_gap_bits": ent_gap,
            "auroc_entropy_trap_vs_present": auroc_ent,
            "auroc_neg_top1_trap_vs_present": auroc_neg_top1,
            "sample_greedy_previews": sample_previews,
        }

    return results


@torch.inference_mode()
def eval_paraphrase_suite(
    model: nn.Module,
    val_mm: np.ndarray,
    device: str,
    lengths: Tuple[int, ...] = (512, 1500, 4096, 8192),
    n_samples: int = 16,
    val_len: int = 8,
    seed: int = 9100,
) -> Dict[str, Any]:
    """Runs all 3 OOD paraphrased memory regimes + prefix-overlap audit cleanly."""
    overlap = verify_zero_prefix_overlap()
    ndl_out = eval_paraphrased_needle(
        model,
        val_mm,
        device=device,
        lengths=lengths,
        n_samples=n_samples,
        val_len=val_len,
        seed=seed + 1,
    )
    ov_out = eval_paraphrased_overwrite(
        model,
        val_mm,
        device=device,
        lengths=lengths,
        n_samples=n_samples,
        val_len=val_len,
        seed=seed + 101,
    )
    trap_out = eval_paraphrased_trap(
        model,
        val_mm,
        device=device,
        lengths=lengths,
        n_samples=n_samples,
        val_len=val_len,
        seed=seed + 201,
        present_stats=ndl_out.get("_present_stats"),
    )

    ndl_lengths = ndl_out["lengths"]
    summary: Dict[str, Any] = {}
    for L_key in [f"L_{L}" for L in lengths]:
        nr = ndl_lengths.get(L_key, {})
        ovr = ov_out.get(L_key, {})
        trr = trap_out.get(L_key, {})
        summary[L_key] = {
            "needle_exact_pct": nr.get("exact_match_pct"),
            "needle_byte_pct": nr.get("byte_acc_pct"),
            "needle_gain_bpb": nr.get("recall_gain_bpb"),
            "ov_new_exact_pct": ovr.get("new_exact_pct"),
            "ov_stale_exact_pct": ovr.get("stale_exact_pct"),
            "ov_recency_margin_bpb": ovr.get("recency_margin_bpb"),
            "trap_refusal_pct": trr.get("refusal_exact_pct"),
            "trap_hall_1b_pct": trr.get("hallucinated_other_entity_first_byte_pct"),
            "trap_auroc_ent": trr.get("auroc_entropy_trap_vs_present"),
        }

    return {
        "prefix_overlap_check": overlap,
        "lengths": list(lengths),
        "n_samples": int(n_samples),
        "val_len": int(val_len),
        "summary_by_length": summary,
        "paraphrased_needle": ndl_lengths,
        "paraphrased_overwrite": ov_out,
        "paraphrased_trap": trap_out,
    }


if __name__ == "__main__":
    print(verify_zero_prefix_overlap())
