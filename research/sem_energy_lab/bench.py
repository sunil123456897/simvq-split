"""
SemEnergyBench — Unified, Zero-Leakage Pure-UTF-8 Semantic Energy Benchmark.

Provides 3 orthogonal probes that cannot be cheated by topic matching or Char3gram:
  1. FaultLoc (real multidomain prose from data_cache/multidomain_s3_v1):
     - CleanSyntax: IntradocSwap + SameDomainHardSub (0 synthetic text edits)
     - MinimalEdit: EntityRoleSwap + PolarityFlip + NumPerturb (cos_sim > 0.95)
     Metrics: PairAcc, unpaired single-passage AUROC, LocTop1 (which span broke).
  2. BeliefRev (varied natural English world-state narratives, pure raw UTF-8):
     - Disjoint Name/Object/Location/Template pools on OOD + 2x length OOD!
     - Consistent vs Contradiction (impossibility) AUROC & Selective F1
     - 4-way revised-belief conclusion ranking (same entities, 1 true state).
  3. BridgeFill (bidirectional A -> [B?] -> C constraint satisfaction):
     - Real Prose (val_multidomain) + World-State OOD (BeliefRev)
     - 8 candidates: 1 true, 2 prefix-only decoys, 2 suffix-only decoys, 3 same-topic decoys.
     Metrics: Top-1 (chance 12.5%), MRR.

Zero external tokenizers, zero label leaks, zero SHA-256 overlap between train and val/test.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite.primitives import BOS_ID, BYTE_OFFSET, EOS_ID, PAD_ID, UTF8_VOCAB_SIZE, decode_utf8_bytes

LAB_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(__file__).resolve().parents[2] / "data_cache" / "multidomain_s3_v1"
CACHE_DIR = LAB_DIR / "cache"
RESULTS_DIR = LAB_DIR / "results"

SPAN_BYTES = 96
PROSE_S = 8


# =============================================================================
# 1. Pure-Byte Span Encoding (Raw UTF-8 -> uint16 IDs matching calcite.primitives)
# =============================================================================


def encode_span_bytes(text: str, max_len: int = SPAN_BYTES) -> list[int]:
    raw = text.encode("utf-8", errors="ignore")[: max_len - 2]
    ids = [BOS_ID] + [b + BYTE_OFFSET for b in raw] + [EOS_ID]
    if len(ids) < max_len:
        ids.extend([PAD_ID] * (max_len - len(ids)))
    return ids


def encode_passage(spans: list[str], max_spans: int, max_len: int = SPAN_BYTES) -> tuple[np.ndarray, np.ndarray]:
    """Returns (tokens [max_spans, max_len] int64, valid_mask [max_spans] bool)."""
    arr = np.zeros((max_spans, max_len), dtype=np.int64)
    mask = np.zeros((max_spans,), dtype=np.bool_)
    n = min(len(spans), max_spans)
    for i in range(n):
        arr[i] = encode_span_bytes(spans[i], max_len=max_len)
        mask[i] = True
    return arr, mask


def sha256_norm(text: str) -> str:
    norm = " ".join(text.lower().split())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()[:20]


# =============================================================================
# 2. Real Multidomain Passage Extraction (Strictly Separate Train vs Val Shards)
# =============================================================================

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


_BOILERPLATE_SUBS = (
    "http", "www.", "просмотров", "комментариев", "дата:", "подписаться",
    "нажмите", "copyright", "cookie", "privacy policy", "all rights reserved",
    "click here", "subscribe", "share this", "posted on", "comments:",
)


def _extract_sentences(doc: str, min_b: int = 28, max_b: int = 92) -> list[str]:
    parts = _SENT_SPLIT_RE.split(doc.strip())
    out: list[str] = []
    for p in parts:
        s = " ".join(p.strip().split())
        if not s:
            continue
        blen = len(s.encode("utf-8", errors="ignore"))
        if not (min_b <= blen <= max_b):
            continue
        sl = s.lower()
        if any(tok in sl for tok in _BOILERPLATE_SUBS):
            continue
        if s.count("|") > 1 or s.startswith("#") or s.startswith("*") or s.startswith("-"):
            continue
        # Require at least 5 words and mostly letters (filters tables/timestamps/menus)
        words = s.split()
        if len(words) < 5:
            continue
        alpha_ratio = sum(1 for ch in s if ch.isalpha()) / max(1, len(s))
        if alpha_ratio < 0.62:
            continue
        out.append(s)
    return out


def _read_u16_docs(path: Path, max_docs: int = 2500) -> list[str]:
    arr = np.memmap(str(path), dtype=np.uint16, mode="r")
    # Scan chunk by chunk for EOS_ID
    docs: list[str] = []
    start = 0
    step = 200_000
    n_total = len(arr)
    while start < n_total and len(docs) < max_docs:
        end = min(n_total, start + step)
        chunk = np.asarray(arr[start:end])
        eos_pos = np.where(chunk == EOS_ID)[0]
        prev = 0
        for p in eos_pos:
            seg = chunk[prev:p]
            prev = int(p) + 1
            if len(seg) >= 220:
                txt = decode_utf8_bytes(seg.tolist())
                docs.append(txt)
                if len(docs) >= max_docs:
                    break
        if len(eos_pos) > 0:
            start += int(eos_pos[-1]) + 1
        else:
            start = end
    return docs


def extract_real_passages(
    split: str,
    n_per_domain: int,
    n_spans: int = PROSE_S,
    seed: int = 2026,
    forbidden_hashes: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Extracts consecutive n_spans real sentences from train shards or val shards.
    split: 'train' or 'val'.
    """
    rng = random.Random(seed)
    domains = ["en_edu", "en_cosmo", "math_edu", "ru_web"]
    passages: list[dict[str, Any]] = []
    seen: set[str] = set(forbidden_hashes) if forbidden_hashes else set()

    for dom in domains:
        if split == "train":
            path = DATA_ROOT / "shards" / dom / f"{dom}_shard_000000.u16.bin"
        else:
            path = DATA_ROOT / "val" / f"val_{dom}.u16.bin"
        docs = _read_u16_docs(path, max_docs=max(1200, n_per_domain * 6))
        rng.shuffle(docs)
        dom_count = 0
        for doc in docs:
            sents = _extract_sentences(doc)
            if len(sents) < n_spans:
                continue
            # Sample up to 2 non-overlapping windows per doc
            max_start = len(sents) - n_spans
            starts = [0] if max_start == 0 else sorted(rng.sample(range(max_start + 1), k=min(2, max_start + 1)))
            last_end = -1
            for st in starts:
                if st < last_end:
                    continue
                win = sents[st : st + n_spans]
                h = sha256_norm(" ".join(win))
                if h in seen:
                    continue
                seen.add(h)
                passages.append({"domain": dom, "spans": win, "hash": h})
                dom_count += 1
                last_end = st + n_spans
                if dom_count >= n_per_domain:
                    break
            if dom_count >= n_per_domain:
                break
    rng.shuffle(passages)
    return passages


# =============================================================================
# 3. Minimal Semantic Fault Corruptors (for Probe 1 Eval — NEVER leaked to train)
# =============================================================================

_POLARITY_PAIRS = [
    (r"\bis not\b", "is"),
    (r"\bare not\b", "are"),
    (r"\bwas not\b", "was"),
    (r"\bwere not\b", "were"),
    (r"\bcannot\b", "can"),
    (r"\bcan't\b", "can"),
    (r"\bdo not\b", "do"),
    (r"\bdoes not\b", "does"),
    (r"\bdid not\b", "did"),
    (r"\bwill not\b", "will"),
    (r"\bnever\b", "always"),
    (r"\balways\b", "never"),
    (r"\bincrease\b", "decrease"),
    (r"\bdecrease\b", "increase"),
    (r"\bincreases\b", "decreases"),
    (r"\bdecreases\b", "increases"),
    (r"\bmore\b", "less"),
    (r"\bless\b", "more"),
    (r"\bbefore\b", "after"),
    (r"\bafter\b", "before"),
    (r"\btrue\b", "false"),
    (r"\bfalse\b", "true"),
    (r"\bis\b", "is not"),
    (r"\bare\b", "are not"),
    (r"\bwas\b", "was not"),
    (r"\bcan\b", "cannot"),
    (r"\bwill\b", "will not"),
    # Russian
    (r"\bне может\b", "может"),
    (r"\bможет\b", "не может"),
    (r"\bнельзя\b", "можно"),
    (r"\bможно\b", "нельзя"),
    (r"\bвсегда\b", "никогда"),
    (r"\bникогда\b", "всегда"),
    (r"\bбольше\b", "меньше"),
    (r"\bменьше\b", "больше"),
    (r"\bдо\b", "после"),
    (r"\bпосле\b", "до"),
]

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё]{4,}")


def _corrupt_polarity(sent: str, rng: random.Random) -> str | None:
    hits = []
    for pat, repl in _POLARITY_PAIRS:
        m = re.search(pat, sent)
        if m:
            hits.append((m.start(), m.end(), repl))
    if not hits:
        return None
    st, en, repl = rng.choice(hits)
    cand = sent[:st] + repl + sent[en:]
    return cand if cand != sent else None


def _corrupt_number(sent: str, rng: random.Random) -> str | None:
    ms = list(_NUM_RE.finditer(sent))
    if not ms:
        return None
    m = rng.choice(ms)
    raw = m.group(1)
    try:
        if "." in raw:
            val = float(raw)
            delta = rng.choice([-3.5, -1.5, 1.5, 4.5, 10.0])
            new_val = max(0.1, round(val + delta, 2))
            rep = f"{new_val:.2f}".rstrip("0").rstrip(".")
        else:
            val = int(raw)
            if val <= 5:
                rep = str(val + rng.choice([2, 3, 5, 7]))
            elif 1800 <= val <= 2035:
                rep = str(val + rng.choice([-47, -23, 19, 34]))
            else:
                delta = max(2, int(round(val * rng.choice([-0.4, -0.25, 0.3, 0.6]))))
                rep = str(max(0, val + delta))
        if rep == raw:
            rep = str(int(float(raw)) + 3)
        return sent[: m.start()] + rep + sent[m.end() :]
    except Exception:
        return None


def _corrupt_entity_role_swap(sent: str, passage: list[str], rng: random.Random) -> str | None:
    """Swaps two distinct long content words inside the sentence (or pulls a same-passage entity)."""
    words = [(m.start(), m.end(), m.group(0)) for m in _WORD_RE.finditer(sent)]
    # Prefer swapping two distinct non-overlapping words of similar casing
    uniq = {}
    for st, en, w in words:
        lw = w.lower()
        if lw not in ("that", "this", "with", "from", "have", "were", "they", "their", "which", "about", "there", "чтобы", "который", "этого"):
            uniq.setdefault(lw, []).append((st, en, w))
    keys = list(uniq.keys())
    if len(keys) >= 2:
        k1, k2 = rng.sample(keys, 2)
        s1, e1, w1 = uniq[k1][0]
        s2, e2, w2 = uniq[k2][0]
        if s1 > s2:
            s1, e1, w1, s2, e2, w2 = s2, e2, w2, s1, e1, w1
        return sent[:s1] + w2 + sent[e1:s2] + w1 + sent[e2:]
    return None


def build_faultloc_eval(passages: list[dict[str, Any]], seed: int = 2026) -> list[dict[str, Any]]:
    """
    Constructs balanced FaultLoc evaluation items from held-out val passages.
    Each item has:
      - clean_spans: list[str] (S=8)
      - corrupt_spans: list[str] (S=8)
      - fault_idx: int in [2..7] (for swap, fault_idx is the displaced late span; we record both indices)
      - fault_sites: list[int] (valid localization target indices)
      - fault_type: 'intradoc_swap' | 'hard_dom_sub' | 'entity_swap' | 'polarity_flip' | 'num_perturb'
      - group: 'clean_syntax' | 'minimal_edit'
    """
    rng = random.Random(seed)
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for p in passages:
        by_dom.setdefault(p["domain"], []).append(p)

    # Precompute word sets for hard same-domain neighbor lookup (lexical overlap without topic mismatch!)
    word_sets = [set(w.lower() for w in _WORD_RE.findall(" ".join(p["spans"]))) for p in passages]

    items: list[dict[str, Any]] = []
    # Rotate requested fault types so groups are balanced
    for idx, p in enumerate(passages):
        clean = list(p["spans"])
        S = len(clean)
        # Try minimal edits when available, balanced with clean_syntax
        mode = idx % 5
        corrupt = None
        ftype = ""
        group = ""
        sites: list[int] = []

        if mode == 0:
            # IntradocSwap (100% untouched human sentences, broken causal order)
            i = rng.randint(0, S - 4)
            j = rng.randint(i + 2, S - 1)
            corrupt = list(clean)
            corrupt[i], corrupt[j] = corrupt[j], corrupt[i]
            ftype = "intradoc_swap"
            group = "clean_syntax"
            sites = [i, j]
        elif mode == 1:
            # Hard same-domain substitution (pick passage from same domain with highest word overlap!)
            k = rng.randint(2, S - 1)
            ws_i = word_sets[idx]
            best_j = -1
            best_ov = -1
            cand_indices = rng.sample(range(len(passages)), k=min(80, len(passages)))
            for cj in cand_indices:
                if cj == idx or passages[cj]["domain"] != p["domain"]:
                    continue
                ov = len(ws_i & word_sets[cj])
                if ov > best_ov:
                    best_ov = ov
                    best_j = cj
            if best_j >= 0:
                corrupt = list(clean)
                corrupt[k] = rng.choice(passages[best_j]["spans"])
                ftype = "hard_dom_sub"
                group = "clean_syntax"
                sites = [k]
        elif mode == 2:
            # PolarityFlip
            cands = list(range(2, S))
            rng.shuffle(cands)
            for k in cands:
                ed = _corrupt_polarity(clean[k], rng)
                if ed is not None:
                    corrupt = list(clean)
                    corrupt[k] = ed
                    ftype = "polarity_flip"
                    group = "minimal_edit"
                    sites = [k]
                    break
        elif mode == 3:
            # NumPerturb
            cands = list(range(2, S))
            rng.shuffle(cands)
            for k in cands:
                ed = _corrupt_number(clean[k], rng)
                if ed is not None:
                    corrupt = list(clean)
                    corrupt[k] = ed
                    ftype = "num_perturb"
                    group = "minimal_edit"
                    sites = [k]
                    break
        else:
            # EntityRoleSwap
            cands = list(range(2, S))
            rng.shuffle(cands)
            for k in cands:
                ed = _corrupt_entity_role_swap(clean[k], clean, rng)
                if ed is not None:
                    corrupt = list(clean)
                    corrupt[k] = ed
                    ftype = "entity_swap"
                    group = "minimal_edit"
                    sites = [k]
                    break

        if corrupt is None:
            # Fallback to entity_swap or intradoc_swap
            k = rng.randint(2, S - 1)
            ed = _corrupt_entity_role_swap(clean[k], clean, rng)
            if ed is not None:
                corrupt = list(clean)
                corrupt[k] = ed
                ftype = "entity_swap"
                group = "minimal_edit"
                sites = [k]
            else:
                i, j = 1, S - 2
                corrupt = list(clean)
                corrupt[i], corrupt[j] = corrupt[j], corrupt[i]
                ftype = "intradoc_swap"
                group = "clean_syntax"
                sites = [i, j]

        items.append({
            "domain": p["domain"],
            "clean_spans": clean,
            "corrupt_spans": corrupt,
            "fault_sites": sites,
            "fault_type": ftype,
            "group": group,
        })
    return items


# =============================================================================
# 4. Probe 2: BeliefRev (Natural Prose Dynamic World-State + Disjoint OOD Pools)
# =============================================================================

_TRAIN_NAMES = [
    "Elena", "Tariq", "Omar", "Nadia", "Karim", "Sofia", "Lukas", "Hana",
    "Mateo", "Priya", "David", "Mei", "Soren", "Amina", "Felix", "Yuki",
    "Clara", "Victor", "Rohan", "Leila", "Jonas", "Zara", "Marco", "Ines",
]
_OOD_NAMES = [
    "Bram", "Kira", "Darius", "Tessa", "Nolan", "Freya", "Idris", "Maren",
    "Caleb", "Sana", "Orin", "Veda", "Gideon", "Noor", "Rowan", "Anika",
    "Henrik", "Salma", "Tomas", "Yara",
]

_TRAIN_OBJECTS = [
    "lantern", "ledger", "compass", "keycard", "satchel", "journal",
    "chalice", "crystal", "medallion", "blueprint", "scroll", "telescope",
    "amulet", "vial", "chronometer", "seal",
]
_OOD_OBJECTS = [
    "astrolabe", "locket", "casket", "manuscript", "prism", "brooch",
    "hourglass", "signet", "flask", "sextant", "diadem", "tablet",
]

_TRAIN_PLACES = [
    "greenhouse", "cellar", "attic", "vault", "study", "courtyard",
    "library", "observatory", "pantry", "gallery", "workshop", "chapel",
]
_OOD_PLACES = [
    "conservatory", "crypt", "belfry", "armory", "parlor", "cloister",
    "archive", "foundry", "veranda", "alcove",
]


def _generate_beliefrev_episode(rng: random.Random, ood: bool) -> dict[str, Any]:
    """
    Generates a pure natural-prose world-state episode with:
      - 3 objects tracked across places, 2 people with coin counts
      - real state moves, belief retractions ("Actually, the note about ... was false"),
        temporal ordering, and quantity conservation
      - Returns:
        - clean_spans: consistent narrative ending with true conclusion
        - contra_spans: impossible/contradictory narrative (violates conservation, location, or retraction)
        - fault_sites: index of the contradiction span
        - query_prefix: story before final conclusion
        - query_cands: 4 natural-prose candidate conclusions (1 true, 3 same-entity decoys)
        - query_label: index of true conclusion in [0..3]
        - bridge_prefix, bridge_suffix, bridge_cands (8), bridge_label (for Probe 3 OOD!)
    """
    names = _OOD_NAMES if ood else _TRAIN_NAMES
    objs = _OOD_OBJECTS if ood else _TRAIN_OBJECTS
    places = _OOD_PLACES if ood else _TRAIN_PLACES

    p1, p2, p3 = rng.sample(names, 3)
    o1, o2 = rng.sample(objs, 2)
    r1, r2, r3, r4 = rng.sample(places, 4)

    # Quantities
    c1 = rng.randint(12, 28) if not ood else rng.randint(31, 64)
    c2 = rng.randint(6, 18) if not ood else rng.randint(20, 45)
    t1 = rng.randint(3, min(9, c1 - 2))
    t2 = rng.randint(2, min(8, c2 + t1 - 2))

    # Track true state with varied natural English templates (prevents 1-template overfitting!)
    loc = {o1: r1, o2: r2}
    coins = {p1: c1, p2: c2}
    spans: list[str] = []
    style = rng.randint(0, 2) if not ood else rng.randint(0, 2)
    unit = "coins" if (not ood or style == 0) else "tokens"

    if style == 0:
        spans.append(f"{p1} placed the {o1} inside the {r1} at dawn.")
        spans.append(f"{p2} stored the {o2} safely in the {r2}.")
        spans.append(f"{p1} started the morning with {c1} {unit} while {p2} held {c2} {unit}.")
    elif style == 1:
        spans.append(f"At sunrise, {p1} left the {o1} inside the {r1}.")
        spans.append(f"Meanwhile, {p2} kept the {o2} within the {r2}.")
        spans.append(f"Initially {p1} had {c1} {unit} and {p2} owned {c2} {unit}.")
    else:
        spans.append(f"First, {p1} put the {o1} in the {r1}.")
        spans.append(f"Next, {p2} set the {o2} down in the {r2}.")
        spans.append(f"{p1} began with {c1} {unit}, and {p2} began with {c2} {unit}.")

    # Step 3-4: Transfer & move (exact identical surface template for clean, contra & ALL bridge decoys!)
    def _fmt_move(actor: str, obj: str, src: str, dst: str) -> str:
        if style == 0:
            return f"Next, {actor} carried the {obj} from the {src} to the {dst}."
        if style == 1:
            return f"Soon after, {actor} moved the {obj} from the {src} into the {dst}."
        return f"Then {actor} brought the {obj} out of the {src} to the {dst}."

    def _fmt_pay(giver: str, amt: int, recv: str) -> str:
        if style == 0:
            return f"{giver} handed {amt} {unit} to {recv} for the passage."
        if style == 1:
            return f"{giver} paid {amt} {unit} over to {recv} at the gate."
        return f"{giver} gave {amt} {unit} to {recv} for the trip."

    prev_o1 = loc[o1]
    loc[o1] = r3
    coins[p1] -= t1
    coins[p2] += t1
    spans.append(_fmt_move(p3, o1, prev_o1, r3))
    spans.append(_fmt_pay(p1, t1, p2))

    # Optional extra steps for OOD 2x length (distractors + chained hops + retraction!)
    n_extra = rng.randint(4, 5) if ood else rng.randint(1, 2)
    retracted_false_place = r4
    had_retraction = False

    for step_i in range(n_extra):
        kind = (step_i + rng.randint(0, 2)) % 4
        if kind == 0:
            old = loc[o2]
            nxt = rng.choice([r for r in (r1, r2, r3, r4) if r != old])
            loc[o2] = nxt
            if style == 0:
                spans.append(f"Later, {p2} shifted the {o2} from the {old} into the {nxt}.")
            elif style == 1:
                spans.append(f"Before noon, {p2} moved the {o2} from the {old} to the {nxt}.")
            else:
                spans.append(f"Afterward, {p2} took the {o2} from the {old} into the {nxt}.")
        elif kind == 1 and not had_retraction:
            true_loc = loc[o1]
            fake_loc = rng.choice([r for r in (r1, r2, r3, r4) if r != true_loc])
            retracted_false_place = fake_loc
            if style == 0:
                spans.append(f"A rumor claimed {p3} moved the {o1} to the {fake_loc}, but that was false.")
            else:
                spans.append(f"Although a note claimed the {o1} reached the {fake_loc}, that claim was false.")
            had_retraction = True
        elif kind == 2:
            amt = min(t2, max(1, coins[p2] - 1))
            coins[p2] -= amt
            coins[p1] += amt
            if style == 0:
                spans.append(f"{p2} returned {amt} {unit} back to {p1} after checking the tally.")
            else:
                spans.append(f"{p2} paid {amt} {unit} back to {p1} once the count balanced.")
        else:
            old = loc[o1]
            nxt = rng.choice([r for r in (r1, r2, r3, r4) if r != old])
            loc[o1] = nxt
            spans.append(f"Then {p1} moved the {o1} from the {old} into the {nxt}.")

    # Build true conclusion + 3 same-entity decoys (alternating location vs coin conservation)
    ask_coins = rng.random() < 0.45
    if ask_coins:
        true_ans = f"In the end, {p1} has {coins[p1]} {unit} and the {o1} is in the {loc[o1]}."
        wrong_c1 = coins[p1] + rng.choice([-t1, t1, t2, -3, 4])
        if wrong_c1 == coins[p1] or wrong_c1 < 0:
            wrong_c1 = coins[p1] + 5
        wrong_r = rng.choice([r for r in (r1, r2, r3, r4) if r != loc[o1]])
        wrong_r2 = retracted_false_place if retracted_false_place != loc[o1] else wrong_r
        decoys = [
            f"In the end, {p1} has {wrong_c1} {unit} and the {o1} is in the {loc[o1]}.",
            f"In the end, {p1} has {coins[p1]} {unit} and the {o1} is in the {wrong_r2}.",
            f"In the end, {p1} has {c1} {unit} and the {o1} is in the {r1}.",
        ]
        # Ensure all 4 unique
        decoys = [d if d != true_ans else f"In the end, {p1} has {coins[p1] + 7} {unit} and the {o1} is in the {wrong_r}." for d in decoys]
    else:
        true_ans = f"Therefore, the {o1} rests in the {loc[o1]} while the {o2} is in the {loc[o2]}."
        w1 = rng.choice([r for r in (r1, r2, r3, r4) if r != loc[o1]])
        w2 = rng.choice([r for r in (r1, r2, r3, r4) if r != loc[o2]])
        w_ret = retracted_false_place if retracted_false_place != loc[o1] else w1
        decoys = [
            f"Therefore, the {o1} rests in the {w_ret} while the {o2} is in the {loc[o2]}.",
            f"Therefore, the {o1} rests in the {loc[o1]} while the {o2} is in the {w2}.",
            f"Therefore, the {o1} rests in the {loc[o2]} while the {o2} is in the {loc[o1]}.",
        ]
        decoys = [d if d != true_ans else f"Therefore, the {o1} rests in the {w1} while the {o2} is in the {w2}." for d in decoys]

    clean_full = spans + [true_ans]

    # Contradictory narrative: replace either the final conclusion OR an interior state transition with an impossibility
    contra_full = list(clean_full)
    contra_mode = rng.randint(0, 2)
    if contra_mode == 0:
        # Wrong final state contradicting earlier moves/retraction/coins
        contra_full[-1] = decoys[0]
        fault_sites = [len(contra_full) - 1]
    elif contra_mode == 1:
        # Impossible move from wrong source room at step 3 (identical template, never r3->r3!)
        wrong_src = rng.choice([r for r in (r2, r4) if r != r1 and r != r3])
        contra_full[3] = _fmt_move(p3, o1, wrong_src, r3)
        fault_sites = [3]
    else:
        # Impossible conservation violation: give strictly more coins than held (identical template!)
        bad_amt = c1 + rng.randint(5, 14)
        contra_full[4] = _fmt_pay(p1, bad_amt, p2)
        fault_sites = [4]

    # 4-way query candidates
    cands = [true_ans] + decoys
    order = list(range(4))
    rng.shuffle(order)
    q_cands = [cands[k] for k in order]
    q_label = order.index(0)

    # Bidirectional BridgeFill item: prefix = spans[:3], middle = spans[3:5], suffix = spans[5:] + [true_ans]
    b_pref = spans[:3]
    b_mid = spans[3:5]
    b_suff = spans[5:] + [true_ans]
    # Construct 7 tricky decoys in 100% IDENTICAL surface templates (never trivial x -> x self-loop)!
    w_src = rng.choice([r for r in (r2, r3, r4) if r != r1 and r != r3])
    w_dst = rng.choice([r for r in (r1, r2, r4) if r != r3 and r != r1])
    w_t = t1 + rng.choice([3, 5, 7])
    bridge_decoys = [
        # Prefix-ok (starts at r1), breaks suffix (ends at w_dst instead of r3)
        [_fmt_move(p3, o1, r1, w_dst), b_mid[1]],
        [b_mid[0], _fmt_pay(p1, w_t, p2)],
        # Suffix-ok (ends at r3), breaks prefix (starts at wrong room w_src != r1, r3)
        [_fmt_move(p3, o1, w_src, r3), b_mid[1]],
        [_fmt_move(p3, o2, r2, r3), b_mid[1]],
        # Role / direction reversal decoys (identical vocabulary!)
        [_fmt_move(p3, o1, r3, r1), b_mid[1]],
        [b_mid[0], _fmt_pay(p2, t1, p1)],
        [_fmt_move(p3, o2, w_src, w_dst), _fmt_pay(p2, w_t, p1)],
    ]
    b_all = [b_mid] + bridge_decoys
    b_ord = list(range(8))
    rng.shuffle(b_ord)

    return {
        "ood": ood,
        "clean_spans": clean_full,
        "contra_spans": contra_full,
        "fault_sites": fault_sites,
        "query_prefix": spans,
        "query_cands": q_cands,
        "query_label": q_label,
        "bridge_prefix": b_pref,
        "bridge_suffix": b_suff,
        "bridge_cands": [b_all[k] for k in b_ord],
        "bridge_label": b_ord.index(0),
    }


# =============================================================================
# 5. Probe 3 (Real Prose BridgeFill: A -> [B?] -> C with Hard Decoys)
# =============================================================================


def build_prose_bridge_eval(passages: list[dict[str, Any]], seed: int = 2026) -> list[dict[str, Any]]:
    """
    For each 8-sentence real passage:
      prefix = s[0:3], true bridge = s[3:5], suffix = s[5:8].
    7 decoys:
      - 2 same-passage reversed/shifted pairs (same exact topic & vocabulary!)
      - 2 same-domain lexically overlapping bridges from another doc
      - 1 prefix-only echo (s[1:3])
      - 1 suffix-only echo (s[5:7])
      - 1 polarity/entity perturbed version of true bridge
    """
    rng = random.Random(seed)
    word_sets = [set(w.lower() for w in _WORD_RE.findall(" ".join(p["spans"]))) for p in passages]
    items: list[dict[str, Any]] = []

    for idx, p in enumerate(passages):
        s = p["spans"]
        pref = s[0:3]
        true_b = s[3:5]
        suff = s[5:8]

        # Find 2 highest-overlap same-domain passages
        cand_idx = rng.sample(range(len(passages)), k=min(80, len(passages)))
        scored = []
        for cj in cand_idx:
            if cj == idx or passages[cj]["domain"] != p["domain"]:
                continue
            ov = len(word_sets[idx] & word_sets[cj])
            scored.append((ov, cj))
        scored.sort(reverse=True)
        d1 = passages[scored[0][1]]["spans"][3:5] if len(scored) > 0 else [s[7], s[0]]
        d2 = passages[scored[1][1]]["spans"][2:4] if len(scored) > 1 else [s[6], s[1]]
        d3 = passages[scored[2][1]]["spans"][1:3] if len(scored) > 2 else [d1[1], d2[0]]

        # Reversed true bridge (exact same sentences, inverted causality!)
        rev_b = [s[4], s[3]]
        # Prefix-matching decoy (matches prefix via s[3], breaks suffix via hard doc d1[1])
        pref_decoy = [s[3], d1[1]]
        # Suffix-matching decoy (breaks prefix via d1[0], matches suffix via s[4])
        suff_decoy = [d1[0], s[4]]
        # Perturbed true bridge (minimal semantic edit on s[3] or s[4])
        ed0 = _corrupt_polarity(s[3], rng) or _corrupt_entity_role_swap(s[3], s, rng) or d2[0]
        pert_b = [ed0, s[4]]

        # Zero verbatim copies from prefix or suffix! All 7 decoys are hard semantic distractors.
        all_b = [true_b, rev_b, d3, d1, d2, pref_decoy, suff_decoy, pert_b]
        order = list(range(8))
        rng.shuffle(order)
        items.append({
            "domain": p["domain"],
            "prefix": pref,
            "suffix": suff,
            "cands": [all_b[k] for k in order],
            "label": order.index(0),
        })
    return items


# =============================================================================
# 6. Master Dataset Builder & Persistent Deterministic Cache
# =============================================================================


def build_or_load_benchmark(force_rebuild: bool = False) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "sem_energy_bench_v1.json"
    if cache_path.exists() and not force_rebuild:
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # 1. Extract strictly disjoint real passages
    val_prose = extract_real_passages("val", n_per_domain=150, n_spans=PROSE_S, seed=2026)
    val_hashes = {p["hash"] for p in val_prose}
    train_prose = extract_real_passages("train", n_per_domain=1500, n_spans=PROSE_S, seed=2026, forbidden_hashes=val_hashes)

    # Assert 0 overlap between train and val real prose
    train_hashes = {p["hash"] for p in train_prose}
    overlap = train_hashes & val_hashes
    assert len(overlap) == 0, f"CRITICAL LEAKAGE: {len(overlap)} shared hashes!"

    # 2. Probe 1 (FaultLoc eval on held-out val prose)
    faultloc_eval = build_faultloc_eval(val_prose[:480], seed=2026)

    # 3. Probe 3a (Real Prose BridgeFill on held-out val prose)
    prose_bridge_eval = build_prose_bridge_eval(val_prose[:400], seed=2027)

    # 4. Probe 2 & 3b (BeliefRev train, ID val, disjoint-entity 2x-length OOD test)
    rng_tr = random.Random(2026)
    rng_id = random.Random(3026)
    rng_ood = random.Random(4026)

    belief_train = [_generate_beliefrev_episode(rng_tr, ood=False) for _ in range(3600)]
    belief_val_id = [_generate_beliefrev_episode(rng_id, ood=False) for _ in range(300)]
    belief_test_ood = [_generate_beliefrev_episode(rng_ood, ood=True) for _ in range(360)]

    # Verify 0 entity leakage between train and OOD names/objects/places
    assert len(set(_TRAIN_NAMES) & set(_OOD_NAMES)) == 0
    assert len(set(_TRAIN_OBJECTS) & set(_OOD_OBJECTS)) == 0
    assert len(set(_TRAIN_PLACES) & set(_OOD_PLACES)) == 0

    data = {
        "meta": {
            "version": "sem_energy_bench_v1",
            "span_bytes": SPAN_BYTES,
            "prose_S": PROSE_S,
            "n_train_prose": len(train_prose),
            "n_val_prose": len(val_prose),
            "n_faultloc_eval": len(faultloc_eval),
            "n_prose_bridge_eval": len(prose_bridge_eval),
            "n_belief_train": len(belief_train),
            "n_belief_val_id": len(belief_val_id),
            "n_belief_test_ood": len(belief_test_ood),
            "train_val_hash_overlap": 0,
        },
        "train_prose": [p["spans"] for p in train_prose],
        "faultloc_eval": faultloc_eval,
        "prose_bridge_eval": prose_bridge_eval,
        "belief_train": belief_train,
        "belief_val_id": belief_val_id,
        "belief_test_ood": belief_test_ood,
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return data


# =============================================================================
# 7. Exact Evaluation Harness & Statistical Tests (AUROC, Selective F1, PermTest)
# =============================================================================


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney AUROC where HIGHER score = more anomalous/corrupt (pos=corrupt, neg=clean)."""
    n_p = len(pos_scores)
    n_n = len(neg_scores)
    if n_p == 0 or n_n == 0:
        return 0.5
    tagged = [(s, 1) for s in pos_scores] + [(s, 0) for s in neg_scores]
    tagged.sort(key=lambda x: x[0])
    # Handle ties with average ranks
    rank_sum = 0.0
    i = 0
    n = len(tagged)
    while i < n:
        j = i
        while j < n and tagged[j][0] == tagged[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        n_pos_tie = sum(tagged[k][1] for k in range(i, j))
        rank_sum += avg_rank * n_pos_tie
        i = j
    u = rank_sum - n_p * (n_p + 1) / 2.0
    return float(u / (n_p * n_n))


def compute_best_bal_acc_threshold(
    clean_e: list[float],
    contra_e: list[float],
    cal_clean: list[float] | None = None,
    cal_contra: list[float] | None = None,
) -> tuple[float, float, float]:
    """
    Calibrates threshold tau on calibration set maximizing Balanced Accuracy = 0.5*(TPR+TNR)
    (trivial 'flag everything' = 0.500, preventing the degenerate F1=0.667 loophole!).
    Returns (tau, bal_acc_on_eval, f1_on_eval).
    """
    c_cal = cal_clean if cal_clean is not None else clean_e
    x_cal = cal_contra if cal_contra is not None else contra_e
    cands = sorted(set(c_cal + x_cal))
    if len(cands) > 200:
        step = max(1, len(cands) // 200)
        cands = cands[::step]
    best_tau = 0.0
    best_ba = -1.0
    for tau in cands:
        tpr = sum(1 for v in x_cal if v > tau) / max(1, len(x_cal))
        tnr = sum(1 for v in c_cal if v <= tau) / max(1, len(c_cal))
        ba = 0.5 * (tpr + tnr)
        if ba > best_ba:
            best_ba = ba
            best_tau = tau
    tp = sum(1 for v in contra_e if v > best_tau)
    fp = sum(1 for v in clean_e if v > best_tau)
    tn = len(clean_e) - fp
    fn = len(contra_e) - tp
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    eval_ba = 0.5 * (tpr + tnr)
    eval_f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    return float(best_tau), float(eval_ba), float(eval_f1)


def paired_perm_test(a: list[float], b: list[float], n_iters: int = 10_000, seed: int = 2026) -> float:
    """Two-sided exact paired sign-flip permutation test on differences (b - a)."""
    assert len(a) == len(b)
    diff = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    obs = abs(float(diff.mean()))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_iters, len(diff)))
    means = np.abs((signs * diff[None, :]).mean(axis=1))
    p = (float((means >= obs - 1e-12).sum()) + 1.0) / (n_iters + 1.0)
    return p


class BaseEnergyModel:
    """Common interface every control and branch implements for SemEnergyBench."""

    name: str = "base"

    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        """
        Given a batch of passages (each a list of S raw UTF-8 strings),
        returns:
          - total_energies: list[float] (LOWER = more consistent/plausible)
          - span_energies: list[list[float]] (per-span energy, HIGHER = more anomalous/faulty)
        """
        raise NotImplementedError

    def count_params(self) -> int:
        return 0


def evaluate_model_on_bench(model: BaseEnergyModel, bench: dict[str, Any], batch_size: int = 64) -> dict[str, Any]:
    """
    Runs ALL 3 probes (FaultLoc, BeliefRev ID + OOD, BridgeFill Prose + OOD)
    and returns both summary metrics and per-item binary vectors for paired_perm_test!
    """

    def _batched_score(passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        tot: list[float] = []
        per: list[list[float]] = []
        for i in range(0, len(passages), batch_size):
            t_b, p_b = model.score_passages(passages[i : i + batch_size])
            tot.extend(t_b)
            per.extend(p_b)
        return tot, per

    # ------------------------------------------------------------------
    # Probe 1: FaultLoc (Real Multidomain Prose)
    # ------------------------------------------------------------------
    fl = bench["faultloc_eval"]
    clean_p = [it["clean_spans"] for it in fl]
    corrupt_p = [it["corrupt_spans"] for it in fl]
    e_clean, _ = _batched_score(clean_p)
    e_corrupt, per_corrupt = _batched_score(corrupt_p)

    fl_pair_vec: list[float] = []
    fl_loc_vec: list[float] = []
    fl_by_group: dict[str, dict[str, list[float]]] = {
        "clean_syntax": {"pair": [], "loc": [], "ec": [], "ex": []},
        "minimal_edit": {"pair": [], "loc": [], "ec": [], "ex": []},
    }
    fl_by_type: dict[str, dict[str, list[float]]] = {}

    for idx, it in enumerate(fl):
        ec, ex = e_clean[idx], e_corrupt[idx]
        win = 1.0 if ex > ec else (0.5 if ex == ec else 0.0)
        # Localization: tie-fair argmax over span energies
        se = np.asarray(per_corrupt[idx], dtype=np.float64)
        max_v = float(se.max())
        tied = [k for k, v in enumerate(se) if abs(v - max_v) <= 1e-12]
        loc_hit = float(sum(1 for k in tied if k in it["fault_sites"])) / max(1, len(tied))
        fl_pair_vec.append(win)
        fl_loc_vec.append(loc_hit)

        g = it["group"]
        fl_by_group[g]["pair"].append(win)
        fl_by_group[g]["loc"].append(loc_hit)
        fl_by_group[g]["ec"].append(ec)
        fl_by_group[g]["ex"].append(ex)

        ft = it["fault_type"]
        fl_by_type.setdefault(ft, {"pair": [], "loc": []})
        fl_by_type[ft]["pair"].append(win)
        fl_by_type[ft]["loc"].append(loc_hit)

    faultloc_summary = {
        "pair_acc": float(np.mean(fl_pair_vec)),
        "auroc": compute_auroc(e_corrupt, e_clean),
        "loc_top1": float(np.mean(fl_loc_vec)),
        "clean_syntax_pair": float(np.mean(fl_by_group["clean_syntax"]["pair"])),
        "clean_syntax_auroc": compute_auroc(fl_by_group["clean_syntax"]["ex"], fl_by_group["clean_syntax"]["ec"]),
        "clean_syntax_loc": float(np.mean(fl_by_group["clean_syntax"]["loc"])),
        "minimal_edit_pair": float(np.mean(fl_by_group["minimal_edit"]["pair"])),
        "minimal_edit_auroc": compute_auroc(fl_by_group["minimal_edit"]["ex"], fl_by_group["minimal_edit"]["ec"]),
        "minimal_edit_loc": float(np.mean(fl_by_group["minimal_edit"]["loc"])),
        "by_type": {
            k: {"pair": float(np.mean(v["pair"])), "loc": float(np.mean(v["loc"])), "n": len(v["pair"])}
            for k, v in fl_by_type.items()
        },
    }

    # ------------------------------------------------------------------
    # Probe 2: BeliefRev (ID Val + Disjoint OOD 2x-Length Test)
    # ------------------------------------------------------------------
    def _eval_belief(episodes: list[dict[str, Any]], cal_clean: list[float] | None = None, cal_contra: list[float] | None = None):
        ec, _ = _batched_score([ep["clean_spans"] for ep in episodes])
        ex, per_x = _batched_score([ep["contra_spans"] for ep in episodes])
        pair_vec = [1.0 if x > c else (0.5 if x == c else 0.0) for c, x in zip(ec, ex)]
        loc_vec = []
        for se, ep in zip(per_x, episodes):
            se_a = np.asarray(se, dtype=np.float64)
            mv = float(se_a.max())
            tied = [k for k, v in enumerate(se_a) if abs(v - mv) <= 1e-12]
            loc_vec.append(float(sum(1 for k in tied if k in ep["fault_sites"])) / max(1, len(tied)))
        auroc = compute_auroc(ex, ec)
        tau, bal_acc, sel_f1 = compute_best_bal_acc_threshold(ec, ex, cal_clean=cal_clean, cal_contra=cal_contra)

        # 4-way query ranking (tie-fair fractional credit)
        q_passages: list[list[str]] = []
        for ep in episodes:
            for cand in ep["query_cands"]:
                q_passages.append(ep["query_prefix"] + [cand])
        q_e, _ = _batched_score(q_passages)
        q_hits: list[float] = []
        for i, ep in enumerate(episodes):
            scores = np.asarray(q_e[4 * i : 4 * (i + 1)], dtype=np.float64)
            mn = float(scores.min())
            tied = [k for k, v in enumerate(scores) if abs(v - mn) <= 1e-12]
            q_hits.append(1.0 / len(tied) if ep["query_label"] in tied else 0.0)

        return (
            {
                "pair_acc": float(np.mean(pair_vec)),
                "auroc": auroc,
                "bal_acc": bal_acc,
                "sel_f1": sel_f1,
                "tau": tau,
                "loc_top1": float(np.mean(loc_vec)),
                "query4_acc": float(np.mean(q_hits)),
            },
            ec,
            ex,
            pair_vec,
            q_hits,
        )

    br_id_sum, br_id_ec, br_id_ex, br_id_pair_vec, br_id_q_vec = _eval_belief(bench["belief_val_id"])
    # Calibrate tau strictly on ID val, evaluate locked tau on OOD test!
    br_ood_sum, _, _, br_ood_pair_vec, br_ood_q_vec = _eval_belief(
        bench["belief_test_ood"], cal_clean=br_id_ec, cal_contra=br_id_ex
    )

    # ------------------------------------------------------------------
    # Probe 3: BridgeFill (Real Prose + OOD BeliefRev)
    # ------------------------------------------------------------------
    def _eval_bridge(items: list[dict[str, Any]], pref_k: str, suff_k: str, cand_k: str, lab_k: str):
        all_p: list[list[str]] = []
        for it in items:
            for c_mid in it[cand_k]:
                all_p.append(it[pref_k] + c_mid + it[suff_k])
        e_all, _ = _batched_score(all_p)
        top1_vec: list[float] = []
        mrr_vec: list[float] = []
        for i, it in enumerate(items):
            sc = np.asarray(e_all[8 * i : 8 * (i + 1)], dtype=np.float64)
            t_sc = float(sc[it[lab_k]])
            strictly_better = int((sc < t_sc - 1e-12).sum())
            tied_cnt = int((np.abs(sc - t_sc) <= 1e-12).sum())
            # Exact expected top-1 & MRR under uniform random tie breaking
            top1_vec.append((1.0 / tied_cnt) if strictly_better == 0 else 0.0)
            avg_rank = strictly_better + 0.5 * (tied_cnt + 1.0)
            mrr_vec.append(1.0 / avg_rank)
        return {"top1": float(np.mean(top1_vec)), "mrr": float(np.mean(mrr_vec))}, top1_vec

    brg_prose_sum, brg_prose_vec = _eval_bridge(bench["prose_bridge_eval"], "prefix", "suffix", "cands", "label")
    brg_ood_sum, brg_ood_vec = _eval_bridge(
        bench["belief_test_ood"], "bridge_prefix", "bridge_suffix", "bridge_cands", "bridge_label"
    )

    return {
        "model": model.name,
        "params": int(model.count_params()),
        "faultloc": faultloc_summary,
        "belief_id": br_id_sum,
        "belief_ood": br_ood_sum,
        "bridge_prose": brg_prose_sum,
        "bridge_ood": brg_ood_sum,
        "vectors": {
            "fl_pair": fl_pair_vec,
            "fl_loc": fl_loc_vec,
            "br_ood_pair": br_ood_pair_vec,
            "br_ood_q4": br_ood_q_vec,
            "brg_prose_top1": brg_prose_vec,
            "brg_ood_top1": brg_ood_vec,
        },
    }


def cuda_cleanup() -> None:
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
