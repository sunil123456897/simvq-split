"""
Zero-Shot In-Context Learning Formatting Probe (`benchmarks/phase_q_icl_probe.py`).

Tests pure few-shot pattern induction without fine-tuning across 3 novel unseen formatting
rules (absent from OpenWebText/TinyStories training prose):
1. `T1_BracketSwap`: `[word | num] => num#word\\n`
2. `T2_JsonToPipe`: `{"id": "K4", "tag": "blue"} -> tag=blue;id=K4\\n`
3. `T3_WrapRule`: `Input: north / 14 | Out: <<14::north>>\\n`
"""

from __future__ import annotations

from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.phase_q_paraphrase_probe import (  # noqa: E402
    _eval_sequences_tail,
    _greedy_generate_suffixes,
)


_ICL_NOUNS: Tuple[str, ...] = (
    "fox", "oak", "gem", "jar", "map", "owl", "ray", "sky", "sun", "van",
    "wax", "zen", "arc", "box", "cup", "dew", "elf", "fig", "ice", "key",
    "log", "net", "orb", "pen", "rod", "tea", "urn", "web", "yam", "ash",
    "bay", "cog", "den", "fin", "hut", "ink",
)

_ICL_TAGS: Tuple[str, ...] = (
    "blue", "cyan", "gold", "gray", "jade", "lime", "mint", "navy",
    "onyx", "pink", "plum", "ruby", "rust", "sage", "sand", "teal",
    "zinc", "coal", "clay", "flax", "iron", "jade", "opal", "silk",
)

_ICL_PLACES: Tuple[str, ...] = (
    "north", "south", "east", "west", "apex", "base", "core", "deck",
    "edge", "ford", "gate", "hall", "isle", "keep", "lane", "mill",
    "node", "peak", "quay", "reef", "ring", "silo", "tomb", "vale",
    "ward", "wing", "yard", "zone", "arch", "loft", "pier", "port",
)


def _enc(s: str) -> List[int]:
    return [b + 3 for b in s.encode("utf-8")]


def _build_icl_task_examples(
    rule: str, n_samples: int, k_shots: int, seed: int
) -> Tuple[List[List[int]], List[List[int]], List[List[int]]]:
    rng = random.Random(seed)
    seqs: List[List[int]] = []
    prefixes: List[List[int]] = []
    targets: List[List[int]] = []

    for _ in range(n_samples):
        if rule == "T1_BracketSwap":
            words = rng.sample(_ICL_NOUNS, k=k_shots + 1)
            nums = rng.sample(range(100, 1000), k=k_shots + 1)
            demos = [f"[{w} | {n}] => {n}#{w}\n" for w, n in zip(words[:-1], nums[:-1])]
            q_str = f"[{words[-1]} | {nums[-1]}] => "
            t_str = f"{nums[-1]}#{words[-1]}"
        elif rule == "T2_JsonToPipe":
            tags = rng.sample(list(dict.fromkeys(_ICL_TAGS)), k=k_shots + 1)
            letters = rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", k=k_shots + 1)
            digits = [rng.randint(1, 9) for _ in range(k_shots + 1)]
            ids = [f"{lt}{dg}" for lt, dg in zip(letters, digits)]
            demos = [
                f'{{"id": "{i}", "tag": "{t}"}} -> tag={t};id={i}\n'
                for i, t in zip(ids[:-1], tags[:-1])
            ]
            q_str = f'{{"id": "{ids[-1]}", "tag": "{tags[-1]}"}} -> '
            t_str = f"tag={tags[-1]};id={ids[-1]}"
        elif rule == "T3_WrapRule":
            places = rng.sample(_ICL_PLACES, k=k_shots + 1)
            nums = rng.sample(range(10, 100), k=k_shots + 1)
            demos = [
                f"Input: {p} / {n} | Out: <<{n}::{p}>>\n" for p, n in zip(places[:-1], nums[:-1])
            ]
            q_str = f"Input: {places[-1]} / {nums[-1]} | Out: <<"
            t_str = f"{nums[-1]}::{places[-1]}>>"
        else:
            raise ValueError(f"Unknown ICL rule: {rule}")

        pref = _enc("".join(demos) + q_str)
        tgt = _enc(t_str)
        seqs.append(pref + tgt)
        prefixes.append(pref)
        targets.append(tgt)

    return seqs, prefixes, targets


def eval_zero_shot_icl(
    model: nn.Module,
    device: str,
    *,
    n_samples: int = 24,
    k_shots: int = 4,
    seed: int = 9501,
) -> Dict[str, Any]:
    """Evaluates zero-shot in-context formatting rule induction across 3 unseen rule templates."""
    rules: Tuple[str, ...] = ("T1_BracketSwap", "T2_JsonToPipe", "T3_WrapRule")
    by_rule: Dict[str, Any] = {}

    for r_i, rule in enumerate(rules):
        seqs, prefixes, targets = _build_icl_task_examples(
            rule, n_samples=int(n_samples), k_shots=int(k_shots), seed=int(seed) + 37 * r_i
        )
        nt_list = [len(t) for t in targets]
        recs, oom = _eval_sequences_tail(model, seqs, nt_list, device=device, init_bs=16)
        if oom or recs is None:
            by_rule[rule] = {"n_samples": int(n_samples), "k_shots": int(k_shots), "oom": True}
            continue

        byte_acc = 100.0 * float(np.mean([r["byte_acc"] for r in recs]))
        exact_pct = 100.0 * float(np.mean([float(r["exact"]) for r in recs]))
        fb_acc = 100.0 * float(np.mean([float(r["first_byte_acc"]) for r in recs]))
        mean_bpb = float(np.mean([r["bpb"] for r in recs]))

        max_tlen = max(nt_list)
        gen_out, _, g_oom = _greedy_generate_suffixes(
            model, prefixes, n_gen=max_tlen, device=device, init_bs=16
        )
        greedy_checked = False
        greedy_pct = 0.0
        if (not g_oom) and gen_out is not None:
            greedy_checked = True
            hits = sum(int(g[: len(t)] == t) for g, t in zip(gen_out, targets))
            greedy_pct = round(100.0 * hits / max(1, len(targets)), 2)

        by_rule[rule] = {
            "n_samples": int(n_samples),
            "k_shots": int(k_shots),
            "target_bpb": round(mean_bpb, 4),
            "byte_acc_pct": round(byte_acc, 2),
            "first_byte_acc_pct": round(fb_acc, 2),
            "exact_match_pct": round(exact_pct, 2),
            "greedy_exact_match_pct": greedy_pct,
            "greedy_checked": greedy_checked,
        }

    valid_rows = [v for v in by_rule.values() if not v.get("oom")]
    return {
        "k_shots": int(k_shots),
        "n_samples_per_rule": int(n_samples),
        "mean_target_bpb": round(float(np.mean([v["target_bpb"] for v in valid_rows])), 4) if valid_rows else None,
        "mean_byte_acc_pct": round(float(np.mean([v["byte_acc_pct"] for v in valid_rows])), 2) if valid_rows else None,
        "mean_exact_match_pct": round(float(np.mean([v["exact_match_pct"] for v in valid_rows])), 2) if valid_rows else None,
        "mean_greedy_exact_pct": round(float(np.mean([v["greedy_exact_match_pct"] for v in valid_rows])), 2) if valid_rows else None,
        "by_rule": by_rule,
    }


if __name__ == "__main__":
    for rn in ("T1_BracketSwap", "T2_JsonToPipe", "T3_WrapRule"):
        sqs, pfs, tgs = _build_icl_task_examples(rn, 2, 4, 9501)
        p_txt = bytes([b - 3 for b in pfs[0]]).decode("utf-8")
        t_txt = bytes([b - 3 for b in tgs[0]]).decode("utf-8")
        print(f"=== {rn} ===\n{p_txt}<TARGET:{t_txt}>")
