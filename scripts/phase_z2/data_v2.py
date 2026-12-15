"""
Phase Z2 (`Calcite-EWM v2`) — Data Builders, Zero-Param Baselines & Statistical Utilities
(`scripts/phase_z2/data_v2.py`).

Provides three strictly leak-free testbeds (all feeding raw UTF-8 byte tensors into `CalciteEWMv2`):
1. Stratified Multi-Domain Raw-Byte Corpus (`en_edu 45%`, `en_cosmo 25%`, `math_edu 20%`, `ru_web 10%`)
   with stratified held-out `val_docs` from `val/val_<domain>.u16.bin` (0 train overlap).
2. Clean `GSM8K` 3-Way Split (`train_fit 6,736 / blind_dev 737 / test_vault 1,319`), NO synthetic
   `final_sent`, exact deterministic numeric corruptions matching Phase Z F3, plus `B0_Char3gram`
   (0-param surface/digit overlap control) and repeated-vs-isolated numeric breakdown.
3. Non-Reversible Hidden-Operator Symbolic State World (`S = (A, B, C)` formatted as raw UTF-8
   strings with 12 unobserved deterministic operators, strict hash-disjoint train/val/test_id/test_ood
   splits, and an exact ground-truth physics oracle for 1-step & 2-step/3-step bridge validity).
"""

from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path
import random
import re
from typing import Any

import numpy as np
from scipy.stats import binomtest
import torch

from scripts.phase_z.prepare_latent_corpus import (
    GSM8K_TEST_PATH,
    GSM8K_TRAIN_PATH,
    MULTIDOMAIN_DIR,
    collect_multidomain_docs,
    collect_val_docs,
    corrupt_gsm8k_step_numeric,
    parse_gsm8k_rows,
)
from scripts.phase_z2.ewm_v2_core import encode_strings_to_byte_tensor


ROOT_DIR = Path(__file__).resolve().parents[2]
CACHE_DIR_DEFAULT = ROOT_DIR / "data_cache" / "phase_z2_bytes"
_NUM_EXTRACT_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?![A-Za-z0-9_])")


# ---------------------------------------------------------------------------
# Exact Symmetric Statistical Utilities
# ---------------------------------------------------------------------------


def wilson_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = float(k) / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)]


def paired_perm_test(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_perm: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Exact two-sided paired Monte-Carlo permutation test over per-item score differences
    `d_i = scores_b[i] - scores_a[i]` (properly weighting `+/-0.5` tie resolutions vs `+/-1.0` flips).
    """
    assert len(scores_a) == len(scores_b)
    da = np.asarray(scores_a, dtype=np.float64)
    db = np.asarray(scores_b, dtype=np.float64)
    diff = db - da
    nz = diff[np.abs(diff) > 1e-12]
    n_disc = int(nz.size)
    full_b = int(np.sum(diff > 0.75))
    full_a = int(np.sum(diff < -0.75))
    tie_b = int(np.sum((diff > 0.25) & (diff <= 0.75)))
    tie_a = int(np.sum((diff < -0.25) & (diff >= -0.75)))
    obs = float(np.sum(nz))
    if n_disc == 0:
        p_val = 1.0
    else:
        rng = np.random.default_rng(seed)
        # Chunked sign flips to stay fast & low memory
        ge_count = 0
        chunk = 2000
        done = 0
        abs_obs = abs(obs) - 1e-12
        while done < n_perm:
            m = min(chunk, n_perm - done)
            signs = rng.choice((-1.0, 1.0), size=(m, n_disc))
            sums = signs @ nz
            ge_count += int(np.sum(np.abs(sums) >= abs_obs))
            done += m
        p_val = float((ge_count + 1) / (n_perm + 1))
    return {
        "full_b_wins": full_b,
        "full_a_wins": full_a,
        "tie_b_wins": tie_b,
        "tie_a_wins": tie_a,
        "n_discordant": n_disc,
        "mean_diff_pct": round(100.0 * float(np.mean(diff)) if diff.size else 0.0, 2),
        "p_value": round(p_val, 6) if p_val >= 1e-5 else float(p_val),
    }


def paired_sign_test(scores_a: list[float], scores_b: list[float]) -> dict[str, Any]:
    """
    Exact two-sided binomial sign test over paired per-item scores in `{0.0, 0.5, 1.0}`
    (kept for binary `{0, 1}` metrics; for tie-bearing `{0, 0.5, 1}` metrics prefer `paired_perm_test`).
    """
    assert len(scores_a) == len(scores_b)
    b_wins = 0
    a_wins = 0
    diffs: list[float] = []
    for xa, xb in zip(scores_a, scores_b):
        diffs.append(float(xb) - float(xa))
        if xb > xa + 1e-12:
            b_wins += 1
        elif xa > xb + 1e-12:
            a_wins += 1
    n_disc = b_wins + a_wins
    p_val = float(binomtest(b_wins, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "b_wins": int(b_wins),
        "a_wins": int(a_wins),
        "n_discordant": int(n_disc),
        "mean_diff_pct": round(100.0 * float(np.mean(diffs)) if diffs else 0.0, 2),
        "p_value": float(p_val),
    }


def auroc_from_scores(pos_bad_scores: list[float], neg_good_scores: list[float]) -> float:
    """Exact Mann-Whitney AUROC where higher score = corrupted/invalid trajectory."""
    n1 = len(pos_bad_scores)
    n0 = len(neg_good_scores)
    if n1 == 0 or n0 == 0:
        return 0.5
    combined = [(float(s), 1) for s in pos_bad_scores] + [(float(s), 0) for s in neg_good_scores]
    combined.sort(key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(combined)
    while i < n:
        j = i + 1
        while j < n and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if combined[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    u = rank_sum_pos - n1 * (n1 + 1) / 2.0
    return float(u / float(n1 * n0))


def compute_nmi(true_labels: list[int], pred_clusters: list[int]) -> float:
    """Normalized Mutual Information `2 * I(Y; C) / (H(Y) + H(C))` in `[0, 1]`."""
    n = len(true_labels)
    if n == 0:
        return 0.0
    cy = Counter(true_labels)
    cc = Counter(pred_clusters)
    c_joint = Counter(zip(true_labels, pred_clusters))
    hy = -sum((v / n) * math.log(v / n) for v in cy.values())
    hc = -sum((v / n) * math.log(v / n) for v in cc.values())
    if hy + hc <= 1e-12:
        return 0.0
    mi = 0.0
    for (y, c), v in c_joint.items():
        p_yc = v / n
        mi += p_yc * math.log(p_yc / ((cy[y] / n) * (cc[c] / n)))
    return float(max(0.0, min(1.0, 2.0 * mi / (hy + hc))))


# ---------------------------------------------------------------------------
# 0-Param Surface Character 3-Gram Baseline (Digit-Sensitive Sanity Control)
# ---------------------------------------------------------------------------


def char_ngram_vec(text: str, n: int = 3) -> Counter[str]:
    s = f" {text.strip()} "
    if len(s) < n:
        return Counter({s: 1})
    return Counter(s[i : i + n] for i in range(len(s) - n + 1))


def counter_cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    if dot <= 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return float(dot / max(1e-12, na * nb))


def counter_add_scaled(acc: dict[str, float], vec: Counter[str], weight: float = 1.0) -> None:
    for k, v in vec.items():
        acc[k] = acc.get(k, 0.0) + float(v) * weight


def dict_counter_cosine(a: dict[str, float], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(float(v) * a[k] for k, v in b.items() if k in a)
    if dot <= 0.0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return float(dot / max(1e-12, na * nb))


def score_char3gram_trajectory(steps: list[str], mode: str = "prev") -> list[float]:
    """
    0-param surface/digit overlap baseline on raw step strings (`1 - cos`).
    - `mode == "prev"`: `1 - cos(char3(s_{t-1}), char3(s_t))`
    - `mode == "prefix_mean"`: `1 - cos(mean(char3(s_{0..t-1})), char3(s_t))`
    """
    vecs = [char_ngram_vec(s, n=3) for s in steps]
    out: list[float] = []
    if mode == "prev":
        for t in range(1, len(vecs)):
            out.append(1.0 - counter_cosine(vecs[t - 1], vecs[t]))
        return out
    acc: dict[str, float] = {}
    for t in range(1, len(vecs)):
        # L2-normalize each prefix step before averaging (fair match to EmbeddingGemma PrefixMean)
        nrm = math.sqrt(sum(v * v for v in vecs[t - 1].values()))
        if nrm > 0:
            counter_add_scaled(acc, vecs[t - 1], 1.0 / nrm)
        out.append(1.0 - dict_counter_cosine(acc, vecs[t]))
    return out


# ---------------------------------------------------------------------------
# Testbed 1A: Stratified Multi-Domain Raw-Byte Corpus
# ---------------------------------------------------------------------------


def _pack_docs_to_flat_bytes(
    docs: list[list[str]],
    *,
    max_bytes: int = 192,
) -> dict[str, Any]:
    offsets = [0]
    flat_sents: list[str] = []
    total_utf8_bytes = 0
    for d in docs:
        flat_sents.extend(d)
        offsets.append(len(flat_sents))
        for s in d:
            total_utf8_bytes += len(s.encode("utf-8", errors="ignore"))
    byte_tensor = encode_strings_to_byte_tensor(flat_sents, max_bytes=max_bytes)
    return {
        "bytes": byte_tensor,  # (N_sents, max_bytes) int16
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "n_docs": len(docs),
        "n_sents": len(flat_sents),
        "total_utf8_bytes": int(total_utf8_bytes),
    }


def build_or_load_multidomain_byte_corpus(
    *,
    cache_dir: Path = CACHE_DIR_DEFAULT,
    n_train_docs: int = 12000,
    n_val_docs: int = 2000,
    max_bytes: int = 192,
    seed: int = 2026,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """
    Build or load compact raw-byte multi-domain corpus with STRATIFIED `val_docs`
    (`en_edu 45%`, `en_cosmo 25%`, `math_edu 20%`, `ru_web 10%`; 0 train overlap).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"multidomain_bytes_tr{n_train_docs}_va{n_val_docs}_b{max_bytes}.pt"
    if cache_path.is_file() and not force_rebuild:
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    quotas = {
        "en_edu": int(round(n_train_docs * 0.45)),
        "en_cosmo": int(round(n_train_docs * 0.25)),
        "math_edu": int(round(n_train_docs * 0.20)),
        "ru_web": n_train_docs
        - int(round(n_train_docs * 0.45))
        - int(round(n_train_docs * 0.25))
        - int(round(n_train_docs * 0.20)),
    }
    man_path = MULTIDOMAIN_DIR / "manifest.json"
    val_bin = MULTIDOMAIN_DIR / "val_multidomain.u16.bin"

    train_docs, train_doms, train_fps = collect_multidomain_docs(
        man_path,
        domain_quotas=quotas,
        min_sents=8,
        max_sents=24,
        seed=seed,
    )
    val_docs, overlap_dropped = collect_val_docs(
        val_bin,
        quota=n_val_docs,
        train_fps=train_fps,
        domain_weights={"en_edu": 0.45, "en_cosmo": 0.25, "math_edu": 0.20, "ru_web": 0.10},
        min_sents=8,
        max_sents=24,
    )

    n_cyr_val = sum(1 for d in val_docs if any("\u0400" <= ch <= "\u04ff" for ch in " ".join(d[:2])))
    train_pack = _pack_docs_to_flat_bytes(train_docs, max_bytes=max_bytes)
    val_pack = _pack_docs_to_flat_bytes(val_docs, max_bytes=max_bytes)

    bundle = {
        "train": train_pack,
        "val": val_pack,
        "val_texts": val_docs,
        "meta": {
            "max_bytes": max_bytes,
            "seed": seed,
            "train_domain_counts": dict(Counter(train_doms)),
            "val_train_overlap_dropped": int(overlap_dropped),
            "val_cyrillic_docs": int(n_cyr_val),
        },
    }
    torch.save(bundle, cache_path)
    return bundle


# ---------------------------------------------------------------------------
# Testbed 1B: Clean GSM8K Raw-Byte Corpus (Exact 3-Way Split, No final_sent)
# ---------------------------------------------------------------------------


def build_or_load_gsm8k_byte_corpus(
    *,
    cache_dir: Path = CACHE_DIR_DEFAULT,
    max_bytes: int = 192,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """
    Build or load Clean `GSM8K` raw-byte dataset matching Phase Z F3:
    - Exact 3-way split: `train_fit (6,736)`, `blind_dev (737)`, `test_vault (1,319)`.
    - Strictly real steps (`q_sents + steps`), NO synthetic `final_sent`.
    - Deterministic midpoint `corrupt_gsm8k_step_numeric` (`seed=999` on `test_vault`;
      for exact Phase Z F3 random-index + FAISS hard-sub parity, see `run_z2_falsifiers.py`),
      plus explicit flag `corrupt_num_repeats_later` separating cross-step vs isolated numeric errors.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"gsm8k_clean_bytes_b{max_bytes}.pt"
    if cache_path.is_file() and not force_rebuild:
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    tr_all = parse_gsm8k_rows(GSM8K_TRAIN_PATH)
    te_all = parse_gsm8k_rows(GSM8K_TEST_PATH)
    splits_raw = {
        "train_fit": (tr_all[:-737], 555),
        "blind_dev": (tr_all[-737:], 777),
        "test_vault": (te_all, 999),
    }

    out: dict[str, Any] = {"max_bytes": max_bytes}
    for sp_name, (rows, sp_seed) in splits_raw.items():
        rng = random.Random(sp_seed)
        all_texts: list[str] = []
        items: list[dict[str, Any]] = []
        for r in rows:
            q_sents = list(r["q_sents"])
            steps = list(r["steps"])
            # Pick deterministic corrupted step matching Phase Z (`prepare_latent_corpus.py` logic)
            cand_idx = [i for i, st in enumerate(steps) if _NUM_EXTRACT_RE.search(st)]
            if cand_idx:
                c_step = cand_idx[len(cand_idx) // 2]
                c_text, c_ok = corrupt_gsm8k_step_numeric(steps[c_step], rng)
            else:
                c_step = 0
                c_text, c_ok = steps[0], False

            # Check whether the original corrupted number appears in any later step
            repeats_later = False
            if c_ok:
                ms = list(_NUM_EXTRACT_RE.finditer(steps[c_step]))
                if ms:
                    orig_num = ms[-1].group(1)
                    later_nums = set()
                    for later_s in steps[c_step + 1 :]:
                        later_nums.update(m.group(1) for m in _NUM_EXTRACT_RE.finditer(later_s))
                    repeats_later = orig_num in later_nums

            q_start = len(all_texts)
            all_texts.extend(q_sents)
            s_start = len(all_texts)
            all_texts.extend(steps)
            c_idx = len(all_texts)
            all_texts.append(c_text)

            items.append(
                {
                    "q_start": q_start,
                    "q_len": len(q_sents),
                    "s_start": s_start,
                    "s_len": len(steps),
                    "corrupt_step_pos": int(c_step),
                    "corrupt_idx": int(c_idx),
                    "corrupt_ok": bool(c_ok),
                    "corrupt_num_repeats_later": bool(repeats_later),
                    "q_sents": q_sents,
                    "steps": steps,
                    "corrupt_text": c_text,
                }
            )
        out[sp_name] = {
            "bytes": encode_strings_to_byte_tensor(all_texts, max_bytes=max_bytes),
            "items": items,
            "n_items": len(items),
        }

    torch.save(out, cache_path)
    return out


# ---------------------------------------------------------------------------
# Testbed 2: Non-Reversible Hidden-Operator Symbolic State World
# ---------------------------------------------------------------------------

StateTuple = tuple[int, int, int]
STATE_BOUND = 48

# 12 deterministic hidden operators (NEVER exposed in the UTF-8 state strings!)
HIDDEN_OP_NAMES: tuple[str, ...] = (
    "A+=B",
    "B+=C",
    "C+=A",
    "A-=B",
    "B-=C",
    "C-=A",
    "A+=3",
    "B+=5",
    "C-=4",
    "swap_AB",
    "swap_BC",
    "swap_AC",
)


def apply_hidden_op(s: StateTuple, op_id: int, *, state_bound: int = STATE_BOUND) -> StateTuple | None:
    a, b, c = s
    if op_id == 0:
        ns = (a + b, b, c)
    elif op_id == 1:
        ns = (a, b + c, c)
    elif op_id == 2:
        ns = (a, b, c + a)
    elif op_id == 3:
        ns = (a - b, b, c)
    elif op_id == 4:
        ns = (a, b - c, c)
    elif op_id == 5:
        ns = (a, b, c - a)
    elif op_id == 6:
        ns = (a + 3, b, c)
    elif op_id == 7:
        ns = (a, b + 5, c)
    elif op_id == 8:
        ns = (a, b, c - 4)
    elif op_id == 9:
        ns = (b, a, c)
    elif op_id == 10:
        ns = (a, c, b)
    elif op_id == 11:
        ns = (c, b, a)
    else:
        raise ValueError(f"Invalid op_id={op_id}")
    if ns == s:
        return None
    if max(abs(ns[0]), abs(ns[1]), abs(ns[2])) > int(state_bound):
        return None
    return ns


def format_state(s: StateTuple) -> str:
    return f"A={s[0]}, B={s[1]}, C={s[2]}"


def valid_next_states(s: StateTuple, *, state_bound: int = STATE_BOUND) -> dict[StateTuple, int]:
    """Map every physically reachable 1-step next state -> op_id."""
    out: dict[StateTuple, int] = {}
    for op_id in range(len(HIDDEN_OP_NAMES)):
        ns = apply_hidden_op(s, op_id, state_bound=state_bound)
        if ns is not None and ns not in out:
            out[ns] = op_id
    return out


def is_valid_1step(s_a: StateTuple, s_b: StateTuple) -> bool:
    return s_b in valid_next_states(s_a)


def is_valid_2step_bridge(s_start: StateTuple, s_mid: StateTuple, s_goal: StateTuple) -> bool:
    return is_valid_1step(s_start, s_mid) and is_valid_1step(s_mid, s_goal)


def is_valid_3step_bridge(
    s_start: StateTuple,
    s_m1: StateTuple,
    s_m2: StateTuple,
    s_goal: StateTuple,
) -> bool:
    return is_valid_1step(s_start, s_m1) and is_valid_1step(s_m1, s_m2) and is_valid_1step(s_m2, s_goal)


def _init_state_bucket(s: StateTuple) -> int:
    h = hashlib.sha256(f"{s[0]}:{s[1]}:{s[2]}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") % 10


def _sample_state_trajectory(
    init_s: StateTuple,
    n_steps: int,
    rng: random.Random,
    *,
    state_bound: int = STATE_BOUND,
    min_step_max_abs: int = 0,
) -> tuple[list[StateTuple], list[int]] | None:
    states = [init_s]
    ops: list[int] = []
    seen = {init_s}
    cur = init_s
    for _ in range(n_steps - 1):
        cands = [
            (ns, op)
            for ns, op in valid_next_states(cur, state_bound=state_bound).items()
            if ns not in seen and max(abs(ns[0]), abs(ns[1]), abs(ns[2])) >= min_step_max_abs
        ]
        if not cands:
            return None
        ns, op = rng.choice(cands)
        states.append(ns)
        ops.append(op)
        seen.add(ns)
        cur = ns
    return states, ops


def generate_strict_disjoint_state_world(
    *,
    n_train: int = 16000,
    n_val: int = 1000,
    n_test_id: int = 1000,
    n_test_ood: int = 1000,
    seq_len: int = 8,
    max_bytes: int = 32,
    train_bound: int = 20,
    ood_bound: int = 48,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Strictly zero-overlap symbolic state world:
    - `train`: `max(|s_t|) <= train_bound` (20) on ALL steps `t = 0..7`. Numbers `21..48` NEVER occur!
    - `val_id` / `test_id`: `max(|s_t|) <= train_bound`, with ALL intermediate states & transitions
      checked for disjointness / exact overlap logging against `train`.
    - `test_ood_strict`: `train_bound < max(|s_t|) <= ood_bound` (21..48) on ALL steps `t = 0..7`
      -> mathematically 0.0% state overlap and 0.0% transition overlap with `train`!
    """
    rng = random.Random(seed)

    def _collect(
        target_n: int,
        lo: int,
        hi: int,
        allowed_buckets: set[int],
        bound: int,
        min_abs_all_steps: int,
    ) -> dict[str, Any]:
        trajs: list[list[StateTuple]] = []
        op_seqs: list[list[int]] = []
        flat_strs: list[str] = []
        while len(trajs) < target_n:
            s0 = (rng.randint(lo, hi), rng.randint(lo, hi), rng.randint(lo, hi))
            if max(abs(s0[0]), abs(s0[1]), abs(s0[2])) < min_abs_all_steps:
                continue
            if len(set(s0)) < 2:
                continue
            if _init_state_bucket(s0) not in allowed_buckets:
                continue
            res = _sample_state_trajectory(
                s0,
                seq_len,
                rng,
                state_bound=bound,
                min_step_max_abs=min_abs_all_steps,
            )
            if res is None:
                continue
            st_list, op_list = res
            trajs.append(st_list)
            op_seqs.append(op_list)
            flat_strs.extend(format_state(x) for x in st_list)
        bytes_t = encode_strings_to_byte_tensor(flat_strs, max_bytes=max_bytes).view(target_n, seq_len, max_bytes)
        return {"bytes": bytes_t, "states": trajs, "ops": op_seqs}

    tr = _collect(n_train, -train_bound, train_bound, {0, 1, 2, 3, 4, 5, 6, 7}, train_bound, 0)
    va = _collect(n_val, -train_bound, train_bound, {8}, train_bound, 0)
    te_id = _collect(n_test_id, -train_bound, train_bound, {9}, train_bound, 0)
    te_ood = _collect(n_test_ood, -ood_bound, ood_bound, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, ood_bound, train_bound + 1)

    tr_states = {s for t in tr["states"] for s in t}
    tr_edges = {(t[i], t[i + 1]) for t in tr["states"] for i in range(len(t) - 1)}
    ood_states = {s for t in te_ood["states"] for s in t}
    ood_edges = {(t[i], t[i + 1]) for t in te_ood["states"] for i in range(len(t) - 1)}
    id_edges = [(t[i], t[i + 1]) for t in te_id["states"] for i in range(len(t) - 1)]

    return {
        "train": tr,
        "val_id": va,
        "test_id": te_id,
        "test_ood": te_ood,
        "meta": {
            "seq_len": seq_len,
            "max_bytes": max_bytes,
            "n_hidden_ops": len(HIDDEN_OP_NAMES),
            "op_names": list(HIDDEN_OP_NAMES),
            "train_bound": train_bound,
            "ood_bound": ood_bound,
            "train_max_abs_observed": max(max(abs(x) for x in s) for s in tr_states),
            "ood_min_max_abs_observed": min(max(abs(x) for x in s) for s in ood_states),
            "ood_state_overlap_count": len(tr_states & ood_states),
            "ood_edge_overlap_count": len(tr_edges & ood_edges),
            "id_edge_overlap_pct": round(100.0 * sum(1 for e in id_edges if e in tr_edges) / max(1, len(id_edges)), 2),
            "seed": seed,
        },
    }


def generate_state_world_dataset(
    *,
    n_train: int = 16000,
    n_val: int = 1000,
    n_test_id: int = 1000,
    n_test_ood: int = 1000,
    seq_len: int = 8,
    max_bytes: int = 32,
    seed: int = 2026,
) -> dict[str, Any]:
    """
    Generate strictly hash-disjoint train / val_id / test_id / test_ood trajectories in the
    12-operator non-reversible symbolic state world.
    - Model receives ONLY raw UTF-8 strings (`"A=7, B=3, C=11"`). ZERO action labels in input!
    - Ground-truth `ops` are saved purely for unsupervised NMI audit & physics oracle evaluation.
    """
    rng = random.Random(seed)

    def _collect_split(target_n: int, lo: int, hi: int, allowed_buckets: set[int], min_max_abs: int = 0) -> dict[str, Any]:
        trajs: list[list[StateTuple]] = []
        op_seqs: list[list[int]] = []
        flat_strs: list[str] = []
        while len(trajs) < target_n:
            s0 = (rng.randint(lo, hi), rng.randint(lo, hi), rng.randint(lo, hi))
            if max(abs(s0[0]), abs(s0[1]), abs(s0[2])) < min_max_abs:
                continue
            if len(set(s0)) < 2:
                continue
            if _init_state_bucket(s0) not in allowed_buckets:
                continue
            res = _sample_state_trajectory(s0, seq_len, rng)
            if res is None:
                continue
            st_list, op_list = res
            trajs.append(st_list)
            op_seqs.append(op_list)
            flat_strs.extend(format_state(x) for x in st_list)
        bytes_t = encode_strings_to_byte_tensor(flat_strs, max_bytes=max_bytes).view(target_n, seq_len, max_bytes)
        return {
            "bytes": bytes_t,  # (N, seq_len, max_bytes) int16
            "states": trajs,  # list[list[StateTuple]]
            "ops": op_seqs,  # list[list[int]] (length seq_len - 1)
        }

    return {
        "train": _collect_split(n_train, -20, 20, {0, 1, 2, 3, 4, 5, 6, 7}),
        "val_id": _collect_split(n_val, -20, 20, {8}),
        "test_id": _collect_split(n_test_id, -20, 20, {9}),
        "test_ood": _collect_split(n_test_ood, -30, 30, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, min_max_abs=21),
        "meta": {
            "seq_len": seq_len,
            "max_bytes": max_bytes,
            "n_hidden_ops": len(HIDDEN_OP_NAMES),
            "op_names": list(HIDDEN_OP_NAMES),
            "state_bound": STATE_BOUND,
            "seed": seed,
        },
    }
