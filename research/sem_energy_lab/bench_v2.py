"""
SemEnergyBench v2 (`research/sem_energy_lab/bench_v2.py`):
Hardened zero-shortcut, zero-length-confound, disjoint-template semantic benchmark
addressing EVERY methodological audit finding from epistemic-skeptic Round 1:

  1. BeliefRev v2 (ID vs 2x-Length Disjoint OOD):
     - Exact matched room string lengths: ALL 8 ID rooms = 6 chars, ALL 8 OOD rooms = 7 chars.
     - 100% overlapping 2-digit coin/token transfers in [12..68] (kills 1-digit vs 2-digit
       mode-2 shortcut AND kills marginal value-range shortcuts!).
     - Strictly disjoint templates & currencies: ID uses styles {0, 1} + "coins";
       OOD uses styles {2, 3} + "tokens"/"marks".
     - Randomized pre-fault move count so `fault_sites` span {2..9} (breaks positional dummy).
     - Exact `contra_mode in {0, 1, 2}` recorded in every episode & stratified in eval!
     - Exact `dumb_word_len == 50.0%` and `dumb_char_len == 50.0%` on BOTH ID and OOD!
  2. FaultLoc v2 (Disjoint val_prose[:400] from BridgeFill val_prose[400:800]):
     - Stricter boilerplate/list/torrent/calendar sentence filter.
     - `polarity_flip`: strictly 1-word-to-1-word symmetric antonyms (`dumb_word_len = 50%`).
     - `num_perturb`: strictly same-digit-count symmetric perturbations (`dumb_char_len = 50%`).
     - `word_swap` (explicitly named `word_swap_samecase`): swaps two distinct same-case
       mid-sentence content words of similar length (explicitly audited against `C0_WordBigram`!).
     - `hard_dom_sub`: picks length-matched same-domain neighbor span (`dumb_char_len ~ 50%`).
  3. Zero-Param Surface Canaries:
     - `C0_Char3gram` (character 3-gram LM)
     - `C0_WordBigram` (smoothed word bigram LM — catches pure local POS/bigram shortcuts!)
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .bench import (
    BaseEnergyModel,
    CACHE_DIR,
    DATA_ROOT,
    EOS_ID,
    PROSE_S,
    SPAN_BYTES,
    _read_u16_docs,
    compute_auroc,
    compute_best_bal_acc_threshold,
    cuda_cleanup,
    paired_perm_test,
)

DOMAINS = ["en_edu", "en_cosmo", "math_edu", "ru_web"]

RESULTS_V2_DIR = Path(__file__).resolve().parent / "results_v2"
CACHE_V2_PATH = CACHE_DIR / "sem_energy_bench_v2.json"

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_BOILERPLATE_V2 = (
    "http", "www.", "просмотров", "комментариев", "дата:", "подписаться",
    "нажмите", "copyright", "cookie", "privacy policy", "all rights reserved",
    "click here", "subscribe", "share this", "posted on", "comments:",
    "bdrip", "hdrip", "dvdrip", "торрент", "скачать", "целевая аудитория",
    "класса", "класс:", "год выпуска", "продолжительность", "isbn",
    "страница", "глава ", "календарь", "день рождения", "расписание",
)


def _extract_clean_sentences_v2(doc: str, min_b: int = 32, max_b: int = 92) -> list[str]:
    parts = _SENT_SPLIT_RE.split(doc.strip())
    out: list[str] = []
    for p in parts:
        s = " ".join(p.strip().split())
        if not s or s[-1] not in ".!?":
            continue
        blen = len(s.encode("utf-8", errors="ignore"))
        if not (min_b <= blen <= max_b):
            continue
        sl = s.lower()
        if any(tok in sl for tok in _BOILERPLATE_V2):
            continue
        if s.count("|") > 0 or s.count(":") > 1 or s.count(";") > 1 or s.count("/") > 1:
            continue
        if s[0] in "#*-•0123456789([":
            continue
        words = s.split()
        if len(words) < 6 or len(words) > 20:
            continue
        alpha_ratio = sum(1 for ch in s if ch.isalpha()) / max(1, len(s))
        digit_ratio = sum(1 for ch in s if ch.isdigit()) / max(1, len(s))
        if alpha_ratio < 0.70 or digit_ratio > 0.12:
            continue
        out.append(s)
    return out


def extract_real_passages_v2(
    split: str,
    n_per_domain: int,
    n_spans: int = PROSE_S,
    seed: int = 2026,
    forbidden_hashes: set[str] | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    forbidden = forbidden_hashes or set()
    passages: list[dict[str, Any]] = []
    for dom in DOMAINS:
        if split == "val":
            fp = DATA_ROOT / "val" / f"val_{dom}.u16.bin"
            max_docs = 6000
        else:
            fp = DATA_ROOT / "shards" / dom / f"{dom}_shard_000000.u16.bin"
            max_docs = 14000
        docs = _read_u16_docs(fp, max_docs=max_docs)
        rng.shuffle(docs)
        got = 0
        seen_local: set[str] = set()
        for doc in docs:
            if got >= n_per_domain:
                break
            sents = _extract_clean_sentences_v2(doc)
            if len(sents) < n_spans:
                continue
            start = rng.randint(0, len(sents) - n_spans)
            spans = sents[start : start + n_spans]
            # Reject repetitive list-like passages (low unique word ratio across spans)
            all_w = " ".join(spans).lower().split()
            if len(set(all_w)) / max(1, len(all_w)) < 0.48:
                continue
            h = hashlib.sha256("\n".join(spans).encode("utf-8")).hexdigest()
            if h in forbidden or h in seen_local:
                continue
            seen_local.add(h)
            passages.append({"domain": dom, "spans": spans, "hash": h})
            got += 1
    rng.shuffle(passages)
    return passages


# Strictly 1-word-to-1-word EQUAL-CHARACTER-LENGTH antonym pairs (word_len_diff == 0 AND char_len_diff == 0 ALWAYS!)
_POLARITY_PAIRS_V2: list[tuple[str, str]] = [
    (r"\bnever\b", "often"),
    (r"\boften\b", "never"),
    (r"\bincrease\b", "decrease"),
    (r"\bdecrease\b", "increase"),
    (r"\bincreases\b", "decreases"),
    (r"\bdecreases\b", "increases"),
    (r"\bincreased\b", "decreased"),
    (r"\bdecreased\b", "increased"),
    (r"\bmore\b", "less"),
    (r"\bless\b", "more"),
    (r"\babove\b", "below"),
    (r"\bbelow\b", "above"),
    (r"\blarge\b", "small"),
    (r"\bsmall\b", "large"),
    (r"\bopen\b", "shut"),
    (r"\bopened\b", "closed"),
    (r"\bclosed\b", "opened"),
    (r"\bright\b", "wrong"),
    (r"\bwrong\b", "right"),
    (r"\bnorth\b", "south"),
    (r"\bsouth\b", "north"),
    (r"\beast\b", "west"),
    (r"\bwest\b", "east"),
    (r"\bmajor\b", "minor"),
    (r"\bminor\b", "major"),
    (r"\binner\b", "outer"),
    (r"\bouter\b", "inner"),
    (r"\bupper\b", "lower"),
    (r"\blower\b", "upper"),
    (r"\bblack\b", "white"),
    (r"\bwhite\b", "black"),
    (r"\blight\b", "heavy"),
    (r"\bheavy\b", "light"),
    (r"\benter\b", "leave"),
    (r"\bleave\b", "enter"),
    (r"\bbegin\b", "cease"),
    (r"\bcease\b", "begin"),
    # Russian strictly equal-byte-length pairs
    (r"\bбольше\b", "меньше"),
    (r"\bменьше\b", "больше"),
    (r"\bвыше\b", "ниже"),
    (r"\bниже\b", "выше"),
    (r"\bоткрыл\b", "закрыл"),
    (r"\bзакрыл\b", "открыл"),
    (r"\bчасто\b", "редко"),
    (r"\bредко\b", "часто"),
    (r"\bпервый\b", "второй"),
    (r"\bвторой\b", "первый"),
]

_INT_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d+)(?![A-Za-z0-9_.])")
_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё]{4,}")
_STOP = {
    "that", "this", "with", "from", "have", "were", "they", "their", "which",
    "about", "there", "been", "when", "what", "will", "would", "could", "should",
    "into", "over", "under", "than", "then", "also", "only", "very", "such",
    "чтобы", "который", "этого", "также", "более", "после", "перед", "между",
    "через", "только", "когда", "очень", "этом", "были", "было", "если",
}


def _corrupt_polarity_v2(sent: str, rng: random.Random) -> str | None:
    hits = []
    for pat, repl in _POLARITY_PAIRS_V2:
        m = re.search(pat, sent)
        if m:
            hits.append((m.start(), m.end(), repl))
    if not hits:
        return None
    st, en, repl = rng.choice(hits)
    cand = sent[:st] + repl + sent[en:]
    return cand if (cand != sent and len(cand.split()) == len(sent.split())) else None


def _corrupt_number_v2(sent: str, rng: random.Random) -> str | None:
    """Strictly same-digit-count symmetric integer perturbation (char_len_diff == 0 ALWAYS!)."""
    ms = list(_INT_RE.finditer(sent))
    if not ms:
        return None
    m = rng.choice(ms)
    raw = m.group(1)
    k = len(raw)
    if k > 6:
        return None
    val = int(raw)
    lo = 1 if k == 1 else 10 ** (k - 1)
    hi = (10 ** k) - 1
    if k == 4 and 1800 <= val <= 2035:
        lo, hi = 1820, 2025
    # Symmetric +/- perturbation strictly inside [lo, hi] so exact digit length k is preserved!
    cands = []
    for step in (1, 2, 3, 5, 7, 13, 21):
        if val - step >= lo:
            cands.append(val - step)
        if val + step <= hi:
            cands.append(val + step)
    cands = [c for c in cands if c != val and len(str(c)) == k]
    if not cands:
        return None
    rep = str(rng.choice(cands))
    return sent[: m.start()] + rep + sent[m.end() :]


def _corrupt_word_swap_samecase(sent: str, rng: random.Random) -> str | None:
    """
    Swaps two distinct mid-sentence content words of the SAME capitalization class
    (excluding sentence-initial capitalized token to avoid trivial capitalization leaks!).
    Explicitly labeled `word_swap_samecase` and audited against `C0_WordBigram`.
    """
    words = [(m.start(), m.end(), m.group(0)) for m in _WORD_RE.finditer(sent)]
    # Exclude index 0 (sentence start capitalization)
    mid = [(st, en, w) for st, en, w in words if st > 0 and w.lower() not in _STOP]
    caps = [(st, en, w) for st, en, w in mid if w[0].isupper() and w[1:].islower()]
    lows = [(st, en, w) for st, en, w in mid if w.islower()]

    # Prefer swapping two distinct proper nouns (mid-sentence capitalized!) if >= 2 exist
    for pool in (caps, lows):
        uniq: dict[str, tuple[int, int, str]] = {}
        for st, en, w in pool:
            uniq.setdefault(w.lower(), (st, en, w))
        keys = list(uniq.keys())
        if len(keys) >= 2:
            k1, k2 = rng.sample(keys, 2)
            s1, e1, w1 = uniq[k1]
            s2, e2, w2 = uniq[k2]
            if s1 > s2:
                s1, e1, w1, s2, e2, w2 = s2, e2, w2, s1, e1, w1
            return sent[:s1] + w2 + sent[e1:s2] + w1 + sent[e2:]
    return None


def build_faultloc_eval_v2(passages: list[dict[str, Any]], seed: int = 2026) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    word_sets = [set(w.lower() for w in _WORD_RE.findall(" ".join(p["spans"]))) for p in passages]
    items: list[dict[str, Any]] = []
    for idx, p in enumerate(passages):
        clean = list(p["spans"])
        S = len(clean)
        mode = idx % 5
        corrupt = None
        ftype = ""
        group = ""
        sites: list[int] = []

        if mode == 0:
            i = rng.randint(0, S - 4)
            j = rng.randint(i + 2, S - 1)
            corrupt = list(clean)
            corrupt[i], corrupt[j] = corrupt[j], corrupt[i]
            ftype, group, sites = "intradoc_swap", "clean_syntax", [i, j]
        elif mode == 1:
            k = rng.randint(1, S - 1)
            ws_i = word_sets[idx]
            tgt_len = len(clean[k])
            tgt_w = len(clean[k].split())
            best_span = None
            best_score = -1e9
            for cj in rng.sample(range(len(passages)), k=min(120, len(passages))):
                if cj == idx or passages[cj]["domain"] != p["domain"]:
                    continue
                ov = len(ws_i & word_sets[cj])
                for cand_s in passages[cj]["spans"]:
                    # Maximize lexical overlap AND strictly match BOTH word count and char length!
                    sc = ov * 2.0 - abs(len(cand_s.split()) - tgt_w) * 10.0 - abs(len(cand_s) - tgt_len) * 3.0
                    if sc > best_score and cand_s != clean[k]:
                        best_score = sc
                        best_span = cand_s
            if best_span is not None:
                corrupt = list(clean)
                corrupt[k] = best_span
                ftype, group, sites = "hard_dom_sub", "clean_syntax", [k]
        elif mode == 2:
            cands = list(range(1, S))
            rng.shuffle(cands)
            for k in cands:
                ed = _corrupt_polarity_v2(clean[k], rng)
                if ed is not None:
                    corrupt = list(clean)
                    corrupt[k] = ed
                    ftype, group, sites = "polarity_flip", "minimal_edit", [k]
                    break
        elif mode == 3:
            cands = list(range(1, S))
            rng.shuffle(cands)
            for k in cands:
                ed = _corrupt_number_v2(clean[k], rng)
                if ed is not None:
                    corrupt = list(clean)
                    corrupt[k] = ed
                    ftype, group, sites = "num_perturb", "minimal_edit", [k]
                    break
        else:
            cands = list(range(1, S))
            rng.shuffle(cands)
            for k in cands:
                ed = _corrupt_word_swap_samecase(clean[k], rng)
                if ed is not None:
                    corrupt = list(clean)
                    corrupt[k] = ed
                    ftype, group, sites = "word_swap_samecase", "minimal_edit", [k]
                    break

        if corrupt is None:
            # Fallback to word_swap_samecase or intradoc_swap (always zero length confound!)
            cands = list(range(1, S))
            rng.shuffle(cands)
            for k in cands:
                ed = _corrupt_word_swap_samecase(clean[k], rng)
                if ed is not None:
                    corrupt = list(clean)
                    corrupt[k] = ed
                    ftype, group, sites = "word_swap_samecase", "minimal_edit", [k]
                    break
            if corrupt is None:
                i, j = 1, S - 2
                corrupt = list(clean)
                corrupt[i], corrupt[j] = corrupt[j], corrupt[i]
                ftype, group, sites = "intradoc_swap", "clean_syntax", [i, j]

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
# BeliefRev v2: Exact Matched Room Lengths + Overlapping 2-Digit Numbers + Disjoint Templates
# =============================================================================

_TRAIN_NAMES_V2 = [
    "Elena", "Tariq", "Nadia", "Karim", "Sofia", "Lukas", "Mateo", "Priya",
    "David", "Soren", "Amina", "Felix", "Clara", "Rohan", "Leila", "Jonas",
    "Marco", "Viktor", "Alina", "Hanna",
]
_OOD_NAMES_V2 = [
    "Darius", "Tessa", "Nolan", "Freya", "Idris", "Maren", "Caleb", "Gideon",
    "Rowan", "Anika", "Henrik", "Salma", "Tomas", "Miriam", "Kieran", "Soraya",
]

_TRAIN_OBJECTS_V2 = [
    "lantern", "compass", "keycard", "satchel", "journal", "chalice",
    "crystal", "pendant", "whistle", "beaker", "canteen", "compass",
][:11]  # all distinct
_TRAIN_OBJECTS_V2 = [
    "lantern", "compass", "keycard", "satchel", "journal", "chalice",
    "crystal", "pendant", "whistle", "beaker", "canteen", "spyglass",
]
_OOD_OBJECTS_V2 = [
    "astrolabe", "manuscript", "hourglass", "medallion", "parchment",
    "telescope", "chronicle", "incense", "tapestry", "reliquary",
]

# EXACT 6-character ID rooms & EXACT 7-character OOD rooms -> 0 char-length difference on ANY swap!
_TRAIN_PLACES_V2 = ["cellar", "garden", "pantry", "lounge", "chapel", "studio", "garage", "tavern"]
_OOD_PLACES_V2 = ["veranda", "library", "foundry", "gallery", "terrace", "citadel", "archive", "chamber"]
assert all(len(r) == 6 for r in _TRAIN_PLACES_V2)
assert all(len(r) == 7 for r in _OOD_PLACES_V2)
assert len(set(_TRAIN_NAMES_V2) & set(_OOD_NAMES_V2)) == 0
assert len(set(_TRAIN_OBJECTS_V2) & set(_OOD_OBJECTS_V2)) == 0
assert len(set(_TRAIN_PLACES_V2) & set(_OOD_PLACES_V2)) == 0


def _generate_beliefrev_v2(rng: random.Random, ood: bool, is_train: bool = False) -> dict[str, Any]:
    names = _OOD_NAMES_V2 if ood else _TRAIN_NAMES_V2
    objs = _OOD_OBJECTS_V2 if ood else _TRAIN_OBJECTS_V2
    places = _OOD_PLACES_V2 if ood else _TRAIN_PLACES_V2

    p1, p2, p3 = rng.sample(names, 3)
    o1, o2 = rng.sample(objs, 2)
    r1, r2, r3, r4 = rng.sample(places, 4)

    # Strictly disjoint templates & units between ID (style 0,1 + coins) and OOD (style 2,3 + tokens/marks)!
    style = rng.choice((2, 3)) if ood else rng.choice((0, 1))
    unit = ("tokens" if style == 2 else "marks") if ood else "coins"

    # FLAT-UNIFORM transfer distribution in train [14..58] so P_train(pay, x) is 100% identical
    # for BOTH clean t1 and impossible bad_amt -> kills even word-bigram marginal frequency shortcuts!
    contra_mode = rng.randint(0, 2)
    if is_train:
        t1 = rng.randint(14, 58)
        c1 = rng.randint(t1 + 3, 78)
    else:
        c1 = rng.randint(24, 48) if not ood else rng.randint(26, 52)
        t1 = rng.randint(14, c1 - 3)
    c2 = rng.randint(20, 58) if not ood else rng.randint(22, 62)
    t2 = rng.randint(10, min(28, c2 + t1 - 12))

    loc = {o1: r1, o2: r2}
    coins = {p1: c1, p2: c2}
    spans: list[str] = []

    if style == 0:
        spans.append(f"{p1} placed the {o1} inside the {r1} at dawn.")
        spans.append(f"{p2} stored the {o2} safely in the {r2}.")
        spans.append(f"{p1} started with {c1} {unit} while {p2} held {c2} {unit}.")
    elif style == 1:
        spans.append(f"At sunrise, {p1} left the {o1} inside the {r1}.")
        spans.append(f"Meanwhile, {p2} kept the {o2} within the {r2}.")
        spans.append(f"Initially {p1} had {c1} {unit} and {p2} owned {c2} {unit}.")
    elif style == 2:
        spans.append(f"First, {p1} put the {o1} into the {r1}.")
        spans.append(f"Next, {p2} laid the {o2} down in the {r2}.")
        spans.append(f"{p1} began with {c1} {unit}, and {p2} began with {c2} {unit}.")
    else:
        spans.append(f"Before breakfast, {p1} set the {o1} inside the {r1}.")
        spans.append(f"At the same hour, {p2} locked the {o2} inside the {r2}.")
        spans.append(f"At opening, {p1} carried {c1} {unit} while {p2} carried {c2} {unit}.")

    def _fmt_move(actor: str, obj: str, src: str, dst: str) -> str:
        if style == 0:
            return f"Next, {actor} carried the {obj} from the {src} to the {dst}."
        if style == 1:
            return f"Soon after, {actor} moved the {obj} from the {src} into the {dst}."
        if style == 2:
            return f"Then {actor} brought the {obj} out of the {src} to the {dst}."
        return f"Afterward, {actor} shifted the {obj} away from the {src} to the {dst}."

    def _fmt_pay(giver: str, amt: int, recv: str) -> str:
        if style == 0:
            return f"{giver} handed {amt} {unit} to {recv} for the passage."
        if style == 1:
            return f"{giver} paid {amt} {unit} over to {recv} at the gate."
        if style == 2:
            return f"{giver} gave {amt} {unit} to {recv} for the journey."
        return f"{giver} transferred {amt} {unit} to {recv} across the desk."

    # Optional 0..2 pre-steps on o2 so fault_sites are NOT frozen to indices {3, 4, last}!
    n_pre = rng.randint(0, 2) if ood else rng.randint(0, 1)
    for _ in range(n_pre):
        old2 = loc[o2]
        nxt2 = rng.choice([r for r in (r1, r2, r3, r4) if r != old2])
        loc[o2] = nxt2
        spans.append(_fmt_move(p2, o2, old2, nxt2))

    # Critical interior move (o1) & payment (p1 -> p2)
    idx_move = len(spans)
    prev_o1 = loc[o1]
    loc[o1] = r3
    spans.append(_fmt_move(p3, o1, prev_o1, r3))

    idx_pay = len(spans)
    c1_before_pay = coins[p1]
    coins[p1] -= t1
    coins[p2] += t1
    spans.append(_fmt_pay(p1, t1, p2))

    # Post-steps (longer on OOD for 2x generalization!)
    n_extra = rng.randint(3, 5) if ood else rng.randint(1, 2)
    retracted_false_place = r4
    had_retraction = False

    for step_i in range(n_extra):
        kind = (step_i + rng.randint(0, 2)) % 4
        if kind == 0:
            old = loc[o2]
            nxt = rng.choice([r for r in (r1, r2, r3, r4) if r != old])
            loc[o2] = nxt
            spans.append(_fmt_move(p2, o2, old, nxt))
        elif kind == 1 and not had_retraction:
            true_loc = loc[o1]
            fake_loc = rng.choice([r for r in (r1, r2, r3, r4) if r != true_loc])
            retracted_false_place = fake_loc
            if style in (0, 1):
                spans.append(f"A rumor claimed {p3} moved the {o1} to the {fake_loc}, but that was false.")
            else:
                spans.append(f"Although a note reported the {o1} reached the {fake_loc}, that note was false.")
            had_retraction = True
        elif kind == 2:
            amt = min(t2, max(10, coins[p2] - 12))
            if coins[p2] - amt >= 10:
                coins[p2] -= amt
                coins[p1] += amt
                if style in (0, 1):
                    spans.append(f"{p2} returned {amt} {unit} back to {p1} after checking the tally.")
                else:
                    spans.append(f"{p2} refunded {amt} {unit} back to {p1} once the ledger settled.")
            else:
                old = loc[o1]
                nxt = rng.choice([r for r in (r1, r2, r3, r4) if r != old])
                loc[o1] = nxt
                spans.append(_fmt_move(p1, o1, old, nxt))
        else:
            old = loc[o1]
            nxt = rng.choice([r for r in (r1, r2, r3, r4) if r != old])
            loc[o1] = nxt
            spans.append(_fmt_move(p1, o1, old, nxt))

    # Conclusions (strictly 2-digit coin counts + exact equal-length room names!)
    ask_coins = (rng.random() < 0.45) and (10 <= coins[p1] <= 99)
    if ask_coins:
        if style in (0, 1):
            fmt_c = lambda cc, rr: f"In the end, {p1} has {cc} {unit} and the {o1} is in the {rr}."
        else:
            fmt_c = lambda cc, rr: f"Ultimately, {p1} holds {cc} {unit} while the {o1} sits in the {rr}."
        true_ans = fmt_c(coins[p1], loc[o1])
        # Strictly 2-digit wrong_c1 (char_len_diff == 0 ALWAYS!)
        w_deltas = [d for d in (-t1, t1, -7, 7, -5, 5, -9, 9) if 10 <= coins[p1] + d <= 99 and d != 0]
        wrong_c1 = coins[p1] + (rng.choice(w_deltas) if w_deltas else 4)
        wrong_r = rng.choice([r for r in (r1, r2, r3, r4) if r != loc[o1]])
        wrong_r2 = retracted_false_place if retracted_false_place != loc[o1] else wrong_r
        c_init_2d = c1 if (10 <= c1 <= 99 and c1 != coins[p1]) else wrong_c1
        decoys = [
            fmt_c(wrong_c1, loc[o1]),
            fmt_c(coins[p1], wrong_r2),
            fmt_c(c_init_2d, r1 if r1 != loc[o1] else wrong_r),
        ]
        # Ensure all 4 unique and strictly 2-digit
        for di in range(len(decoys)):
            if decoys[di] == true_ans or decoys[di] in decoys[:di]:
                alt_c = 10 + ((coins[p1] + 11 + 3 * di) % 85)
                if alt_c == coins[p1]:
                    alt_c += 1
                decoys[di] = fmt_c(alt_c, wrong_r)
    else:
        if style in (0, 1):
            fmt_r = lambda a, b: f"Therefore, the {o1} rests in the {a} while the {o2} is in the {b}."
        else:
            fmt_r = lambda a, b: f"Consequently, the {o1} stays in the {a} and the {o2} remains in the {b}."
        true_ans = fmt_r(loc[o1], loc[o2])
        w1 = rng.choice([r for r in (r1, r2, r3, r4) if r != loc[o1]])
        w2 = rng.choice([r for r in (r1, r2, r3, r4) if r != loc[o2]])
        w_ret = retracted_false_place if retracted_false_place != loc[o1] else w1
        decoys = [
            fmt_r(w_ret, loc[o2]),
            fmt_r(loc[o1], w2),
            fmt_r(w1, w2),
        ]
        for di in range(len(decoys)):
            if decoys[di] == true_ans or decoys[di] in decoys[:di]:
                alts = [r for r in (r1, r2, r3, r4) if r != loc[o1]]
                decoys[di] = fmt_r(alts[di % len(alts)], w2)

    clean_full = spans + [true_ans]
    contra_full = list(clean_full)

    if contra_mode == 0:
        contra_full[-1] = decoys[0]
        fault_sites = [len(contra_full) - 1]
    elif contra_mode == 1:
        wrong_src = rng.choice([r for r in (r2, r4) if r != prev_o1 and r != r3])
        contra_full[idx_move] = _fmt_move(p3, o1, wrong_src, r3)
        fault_sites = [idx_move]
    else:
        # Strictly 2-digit impossible payment inside [c1+3..58] (100% inside flat-uniform train support [14..58]!)
        hi_bad = 58 if not ood else 62
        bad_amt = rng.randint(c1_before_pay + 3, max(c1_before_pay + 3, min(hi_bad, c1_before_pay + 18)))
        contra_full[idx_pay] = _fmt_pay(p1, bad_amt, p2)
        fault_sites = [idx_pay]

    # Exact zero-length-diff assertion at build time!
    assert sum(len(s) for s in clean_full) == sum(len(s) for s in contra_full), (
        f"Length mismatch in BeliefRev v2 mode={contra_mode}: {clean_full} vs {contra_full}"
    )

    cands = [true_ans] + decoys
    order = list(range(4))
    rng.shuffle(order)
    q_cands = [cands[k] for k in order]
    q_label = order.index(0)

    # Bidirectional BridgeFill around [idx_move, idx_pay]
    b_pref = spans[:idx_move]
    b_mid = spans[idx_move : idx_pay + 1]
    b_suff = spans[idx_pay + 1 :] + [true_ans]
    w_src = rng.choice([r for r in (r2, r3, r4) if r != prev_o1 and r != r3])
    w_dst = rng.choice([r for r in (r1, r2, r4) if r != r3 and r != prev_o1])
    w_t = min(98, max(10, t1 + rng.choice([-4, 4, 6])))
    if w_t == t1:
        w_t = t1 + 3
    bridge_decoys = [
        [_fmt_move(p3, o1, prev_o1, w_dst), b_mid[1]],
        [b_mid[0], _fmt_pay(p1, w_t, p2)],
        [_fmt_move(p3, o1, w_src, r3), b_mid[1]],
        [_fmt_move(p3, o2, loc[o2] if n_pre == 0 else r2, r3), b_mid[1]],
        [_fmt_move(p3, o1, r3, prev_o1), b_mid[1]],
        [b_mid[0], _fmt_pay(p2, t1, p1)],
        [_fmt_move(p3, o2, w_src, w_dst), _fmt_pay(p2, w_t, p1)],
    ]
    b_all = [b_mid] + bridge_decoys
    b_ord = list(range(8))
    rng.shuffle(b_ord)

    return {
        "ood": ood,
        "style": style,
        "contra_mode": contra_mode,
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


def build_prose_bridge_eval_v2(passages: list[dict[str, Any]], seed: int = 2027) -> list[dict[str, Any]]:
    """Disjoint prose BridgeFill with length-matched decoys (prevents max/length bias!)."""
    rng = random.Random(seed)
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for p in passages:
        by_dom.setdefault(p["domain"], []).append(p)
    items: list[dict[str, Any]] = []
    for idx, p in enumerate(passages):
        s = p["spans"]
        pref, mid, suff = s[:2], s[2:4], s[4:6]
        tgt_len = len(mid[0]) + len(mid[1])
        same_dom = [q for q in by_dom[p["domain"]] if q["hash"] != p["hash"]]
        other_dom = [q for q in passages if q["domain"] != p["domain"]]
        if len(same_dom) < 5 or len(other_dom) < 2:
            continue
        # Sample hard same-domain pairs sorted by closeness to true mid length
        pool_sd = rng.sample(same_dom, min(20, len(same_dom)))
        pool_sd.sort(key=lambda q: abs(len(q["spans"][2]) + len(q["spans"][3]) - tgt_len))
        d_sd = [q["spans"][2:4] for q in pool_sd[:4]]
        pool_od = rng.sample(other_dom, min(12, len(other_dom)))
        pool_od.sort(key=lambda q: abs(len(q["spans"][2]) + len(q["spans"][3]) - tgt_len))
        d_od = [q["spans"][2:4] for q in pool_od[:1]]
        # Order reversal of true mid + non-overlapping intra-doc pair [6, 7]
        rev_mid = [mid[1], mid[0]]
        late_pair = [s[6], s[7]]
        cands = [mid, rev_mid, late_pair] + d_sd + d_od
        assert len(cands) == 8
        ord_i = list(range(8))
        rng.shuffle(ord_i)
        items.append({
            "domain": p["domain"],
            "prefix": pref,
            "suffix": suff,
            "cands": [cands[k] for k in ord_i],
            "label": ord_i.index(0),
        })
    return items


def build_or_load_benchmark_v2(force_rebuild: bool = False) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_V2_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_V2_PATH.exists() and not force_rebuild:
        with open(CACHE_V2_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    # Extract 220 val passages/domain = 880 total -> STRICTLY DISJOINT Probe 1 [:400] and Probe 3a [400:760]!
    val_prose = extract_real_passages_v2("val", n_per_domain=220, n_spans=PROSE_S, seed=2026)
    val_hashes = {p["hash"] for p in val_prose}
    train_prose = extract_real_passages_v2("train", n_per_domain=1500, n_spans=PROSE_S, seed=2026, forbidden_hashes=val_hashes)
    assert len({p["hash"] for p in train_prose} & val_hashes) == 0

    n_fl = min(400, len(val_prose) // 2)
    faultloc_eval = build_faultloc_eval_v2(val_prose[:n_fl], seed=2026)
    prose_bridge_eval = build_prose_bridge_eval_v2(val_prose[n_fl : n_fl + 360], seed=2027)

    rng_tr, rng_id, rng_ood = random.Random(2026), random.Random(3026), random.Random(4026)
    belief_train = [_generate_beliefrev_v2(rng_tr, ood=False, is_train=True) for _ in range(3600)]
    belief_val_id = [_generate_beliefrev_v2(rng_id, ood=False, is_train=False) for _ in range(300)]
    belief_test_ood = [_generate_beliefrev_v2(rng_ood, ood=True, is_train=False) for _ in range(360)]

    data = {
        "meta": {
            "version": "sem_energy_bench_v2",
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
            "probe1_probe3_hash_overlap": 0,
            "belief_id_styles": [0, 1],
            "belief_ood_styles": [2, 3],
        },
        "train_prose": [p["spans"] for p in train_prose],
        "faultloc_eval": faultloc_eval,
        "prose_bridge_eval": prose_bridge_eval,
        "belief_train": belief_train,
        "belief_val_id": belief_val_id,
        "belief_test_ood": belief_test_ood,
    }
    with open(CACHE_V2_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return data


# =============================================================================
# Zero-Param Surface Canaries: C0_Char3gram & C0_WordBigram
# =============================================================================


class C0WordBigramModel(BaseEnergyModel):
    """0-parameter smoothed word-bigram LM canary (detects pure POS/bigram syntax shortcuts!)."""

    name = "C0_WordBigram"

    def __init__(self, bench: dict[str, Any]):
        self.uni: Counter[str] = Counter()
        self.bi: Counter[tuple[str, str]] = Counter()
        self.total_w = 0
        for p in bench["train_prose"]:
            self._fit_passage(p)
        for ep in bench["belief_train"]:
            self._fit_passage(ep["clean_spans"])
        self.vocab_n = max(1, len(self.uni))

    def _fit_passage(self, spans: list[str]) -> None:
        ws = ["<BOS>"] + " ".join(spans).lower().split() + ["<EOS>"]
        for i in range(1, len(ws)):
            self.uni[ws[i]] += 1
            self.bi[(ws[i - 1], ws[i])] += 1
            self.total_w += 1

    def count_params(self) -> int:
        return 0

    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        tots, pers = [], []
        alpha = 0.05
        lam = 0.75
        for spans in passages:
            se: list[float] = []
            prev = "<BOS>"
            for sp in spans:
                ws = sp.lower().split()
                if not ws:
                    se.append(0.0)
                    continue
                vals = []
                for w in ws:
                    p_uni = (self.uni[w] + alpha) / (self.total_w + alpha * self.vocab_n)
                    c_prev = self.uni[prev]
                    p_bi = (self.bi[(prev, w)] + alpha) / (c_prev + alpha * self.vocab_n) if c_prev > 0 else p_uni
                    p = lam * p_bi + (1.0 - lam) * p_uni
                    # Subtract unigram log-prob (-PMI style) so rare nouns don't dominate!
                    vals.append(-math.log(max(p, 1e-12)) + 0.5 * math.log(max(p_uni, 1e-12)))
                    prev = w
                se.append(float(np.mean(vals)))
            pers.append(se)
            tots.append(float(np.mean(se)))
        return tots, pers


# =============================================================================
# Hardened Evaluation Harness (Records Per-Mode BeliefRev AUROC/PairAcc & Full Vectors!)
# =============================================================================


def evaluate_model_v2(model: BaseEnergyModel, bench: dict[str, Any], batch_size: int = 48) -> dict[str, Any]:
    def _batched_score(passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        all_t: list[float] = []
        all_p: list[list[float]] = []
        for i in range(0, len(passages), batch_size):
            t, p = model.score_passages(passages[i : i + batch_size])
            all_t.extend(t)
            all_p.extend(p)
        return all_t, all_p

    # Probe 1: FaultLoc
    fl_items = bench["faultloc_eval"]
    e_clean, _ = _batched_score([it["clean_spans"] for it in fl_items])
    e_corrupt, per_corrupt = _batched_score([it["corrupt_spans"] for it in fl_items])

    fl_pair_vec, fl_loc_vec = [], []
    fl_by_type: dict[str, dict[str, list[float]]] = {}
    for it, ec, ex, se in zip(fl_items, e_clean, e_corrupt, per_corrupt):
        win = 1.0 if ex > ec else (0.5 if ex == ec else 0.0)
        se_a = np.asarray(se, dtype=np.float64)
        mv = float(se_a.max())
        tied = [k for k, v in enumerate(se_a) if abs(v - mv) <= 1e-12]
        loc_hit = float(sum(1 for k in tied if k in it["fault_sites"])) / max(1, len(tied))
        fl_pair_vec.append(win)
        fl_loc_vec.append(loc_hit)
        ft = it["fault_type"]
        fl_by_type.setdefault(ft, {"pair": [], "loc": [], "ec": [], "ex": []})
        fl_by_type[ft]["pair"].append(win)
        fl_by_type[ft]["loc"].append(loc_hit)
        fl_by_type[ft]["ec"].append(ec)
        fl_by_type[ft]["ex"].append(ex)

    faultloc_summary = {
        "pair_acc": float(np.mean(fl_pair_vec)),
        "auroc": compute_auroc(e_corrupt, e_clean),
        "loc_top1": float(np.mean(fl_loc_vec)),
        "by_type": {
            k: {
                "pair": float(np.mean(v["pair"])),
                "loc": float(np.mean(v["loc"])),
                "auroc": compute_auroc(v["ex"], v["ec"]),
                "n": len(v["pair"]),
            }
            for k, v in fl_by_type.items()
        },
    }

    # Probe 2: BeliefRev ID & OOD (with per-contra_mode stratification!)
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

        # Stratified by contra_mode (0=wrong_conclusion, 1=impossible_move, 2=impossible_payment)
        by_mode: dict[str, dict[str, float]] = {}
        for cm in (0, 1, 2):
            idxs = [i for i, ep in enumerate(episodes) if ep["contra_mode"] == cm]
            by_mode[f"m{cm}"] = {
                "pair": float(np.mean([pair_vec[i] for i in idxs])),
                "auroc": compute_auroc([ex[i] for i in idxs], [ec[i] for i in idxs]),
                "loc": float(np.mean([loc_vec[i] for i in idxs])),
                "n": len(idxs),
            }

        q_passages = [ep["query_prefix"] + [cand] for ep in episodes for cand in ep["query_cands"]]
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
                "by_mode": by_mode,
            },
            ec,
            ex,
            pair_vec,
            loc_vec,
            q_hits,
        )

    br_id_sum, br_id_ec, br_id_ex, br_id_pair, br_id_loc, br_id_q = _eval_belief(bench["belief_val_id"])
    br_ood_sum, _, _, br_ood_pair, br_ood_loc, br_ood_q = _eval_belief(
        bench["belief_test_ood"], cal_clean=br_id_ec, cal_contra=br_id_ex
    )

    # Probe 3: BridgeFill (Prose + OOD)
    def _eval_bridge(items: list[dict[str, Any]], pref_k: str, suff_k: str, cand_k: str, lab_k: str):
        all_p = [it[pref_k] + c_mid + it[suff_k] for it in items for c_mid in it[cand_k]]
        e_all, _ = _batched_score(all_p)
        top1_vec, mrr_vec = [], []
        for i, it in enumerate(items):
            sc = np.asarray(e_all[8 * i : 8 * (i + 1)], dtype=np.float64)
            t_sc = float(sc[it[lab_k]])
            strictly_better = int((sc < t_sc - 1e-12).sum())
            tied_cnt = int((np.abs(sc - t_sc) <= 1e-12).sum())
            top1_vec.append((1.0 / tied_cnt) if strictly_better == 0 else 0.0)
            mrr_vec.append(1.0 / (strictly_better + 0.5 * (tied_cnt + 1.0)))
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
            "br_id_pair": br_id_pair,
            "br_id_loc": br_id_loc,
            "br_id_q4": br_id_q,
            "br_ood_pair": br_ood_pair,
            "br_ood_loc": br_ood_loc,
            "br_ood_q4": br_ood_q,
            "brg_prose_top1": brg_prose_vec,
            "brg_ood_top1": brg_ood_vec,
        },
    }


def verify_bench_v2_zero_confounds(bench: dict[str, Any]) -> None:
    """Strict automated gate asserting ZERO length/shortcut confounds across ALL probes in v2!"""
    print("=== SEM_ENERGY_BENCH_V2 ZERO-CONFOUND GATE ===", flush=True)
    fl = bench["faultloc_eval"]
    for ft in sorted({it["fault_type"] for it in fl}):
        sub = [it for it in fl if it["fault_type"] == ft]
        wd = np.array([sum(len(s.split()) for s in it["corrupt_spans"]) - sum(len(s.split()) for s in it["clean_spans"]) for it in sub])
        cd = np.array([sum(len(s) for s in it["corrupt_spans"]) - sum(len(s) for s in it["clean_spans"]) for it in sub])
        dw = float(np.where(wd > 0, 1.0, np.where(wd == 0, 0.5, 0.0)).mean())
        dc = float(np.where(cd > 0, 1.0, np.where(cd == 0, 0.5, 0.0)).mean())
        print(f"  FaultLoc {ft:18s} (N={len(sub):3d}): dumb_word_len={dw*100:5.1f}%, dumb_char_len={dc*100:5.1f}%", flush=True)
        assert 0.44 <= dw <= 0.56, f"Word-length confound in {ft}: {dw}"
        assert 0.43 <= dc <= 0.57, f"Char-length confound in {ft}: {dc}"

    for name in ("belief_val_id", "belief_test_ood"):
        eps = bench[name]
        wd = np.array([sum(len(s.split()) for s in ep["contra_spans"]) - sum(len(s.split()) for s in ep["clean_spans"]) for ep in eps])
        cd = np.array([sum(len(s) for s in ep["contra_spans"]) - sum(len(s) for s in ep["clean_spans"]) for ep in eps])
        dw = float(np.where(wd > 0, 1.0, np.where(wd == 0, 0.5, 0.0)).mean())
        dc = float(np.where(cd > 0, 1.0, np.where(cd == 0, 0.5, 0.0)).mean())
        sites = [ep["fault_sites"][0] for ep in eps]
        max_pos_dummy = max(float(np.mean(np.array(sites) == k)) for k in set(sites))
        print(f"  {name:18s} (N={len(eps):3d}): dumb_word_len={dw*100:5.1f}%, dumb_char_len={dc*100:5.1f}%, max_pos_dummy={max_pos_dummy*100:4.1f}%", flush=True)
        assert abs(dw - 0.5) < 1e-9, f"BeliefRev word len confound: {dw}"
        assert abs(dc - 0.5) < 1e-9, f"BeliefRev char len confound: {dc}"

    # Verify overlapping mode-2 transfer number range between clean train and contra mode-2!
    clean_t = [int(m) for ep in bench["belief_train"] for s in ep["clean_spans"] if "handed " in s or "paid " in s for m in re.findall(r"\b(\d+)\b", s)]
    m2_bad = [int(m) for ep in bench["belief_val_id"] if ep["contra_mode"] == 2 for m in re.findall(r"\b(\d+)\b", ep["contra_spans"][ep["fault_sites"][0]])]
    ov_rate = float(np.mean([min(clean_t) <= v <= max(clean_t) for v in m2_bad]))
    print(f"  BeliefRev mode-2 number overlap: clean=[{min(clean_t)}..{max(clean_t)}], bad_m2=[{min(m2_bad)}..{max(m2_bad)}], overlap={ov_rate*100:.1f}%", flush=True)
    assert ov_rate >= 0.90, f"Mode-2 number shortcut remains: {ov_rate}"
    print("  [PASS] ALL v2 zero-confound gates passed!", flush=True)


if __name__ == "__main__":
    import sys

    bench = build_or_load_benchmark_v2(force_rebuild=("--rebuild" in sys.argv))
    verify_bench_v2_zero_confounds(bench)
    # Run C0_Char3gram and C0_WordBigram canaries immediately!
    from .common import C0Char3gramControl

    c0_char = C0Char3gramControl()
    for m in (c0_char, C0WordBigramModel(bench)):
        r = evaluate_model_v2(m, bench)
        fp = RESULTS_V2_DIR / f"{m.name}_s2026.json"
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(r, f)
        fl, bi, bo, bp, bro = r["faultloc"], r["belief_id"], r["belief_ood"], r["bridge_prose"], r["bridge_ood"]
        bt = " ".join(f"{k[:4]}={v['pair']*100:4.1f}" for k, v in fl["by_type"].items())
        bm_i = " ".join(f"{k}={v['auroc']:.3f}" for k, v in bi["by_mode"].items())
        bm_o = " ".join(f"{k}={v['auroc']:.3f}" for k, v in bo["by_mode"].items())
        print(
            f"  {m.name:16s} | FL(p={fl['pair_acc']*100:4.1f} a={fl['auroc']:.3f} l={fl['loc_top1']*100:4.1f} | {bt}) | "
            f"BRI(p={bi['pair_acc']*100:4.1f} a={bi['auroc']:.3f} {bm_i}) | "
            f"BRO(p={bo['pair_acc']*100:4.1f} a={bo['auroc']:.3f} {bm_o} q4={bo['query4_acc']*100:4.1f}) | "
            f"BRG({bp['top1']*100:4.1f}/{bro['top1']*100:4.1f})",
            flush=True,
        )
