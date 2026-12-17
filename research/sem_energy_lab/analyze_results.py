"""
Aggregates SemEnergyBench results and runs exact 10,000-iteration paired_perm_test
against C0_Char3gram, C1_PureDP_AR, and C2_PureDP_BiLM across all probes & fault types.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .bench import RESULTS_DIR, paired_perm_test


def load_all(seed: int) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(RESULTS_DIR.glob(f"*_s{seed}.json")):
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        out[d["model"]] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--include-diag", action="store_true")
    args = ap.parse_args()

    res = load_all(args.seed)
    if not res:
        print("No results found for seed", args.seed)
        return

    order = [
        "C0_Char3gram",
        "C1_PureDP_AR",
        "C2_PureDP_BiLM",
        "C3_Backprop_Discrim",
        "B6a_ZeroBP_EndToEnd",
        "B6b_ZeroBP_FrozenCodec",
        "B3_FreeEnergy_PureDP_FPF",
        "B2_MPF_MinimalFault",
        "B1_FSQ_Potts_PL",
        "B4_OPF_FactStyle_FE",
        "B5_HAMUX_Canvas_FPF",
        "B7_MeaningFolding_CRAM",
        "B8_Unification_Engram",
    ]
    extras = [k for k in sorted(res.keys()) if k not in order and (args.include_diag or "_diag_" not in k)]
    keys = [k for k in order if k in res] + extras

    print(f"\n=== SemEnergyBench Scoreboard (seed={args.seed}) ===")
    hdr = (
        f"{'Model':<26s} | {'Par':>5s} | {'Time':>5s} | "
        f"{'FL_P':>5s} {'FL_A':>5s} {'FL_L':>5s} {'MinE':>5s} {'NumP':>5s} | "
        f"{'BR_P':>5s} {'BR_A':>5s} {'BR_BA':>5s} {'BR_L':>5s} {'BR_Q4':>5s} | "
        f"{'BgPr':>5s} {'BgOD':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for k in keys:
        r = res[k]
        fl = r["faultloc"]
        bo = r["belief_ood"]
        bp = r["bridge_prose"]
        bdo = r["bridge_ood"]
        el = r.get("train", {}).get("elapsed_s", 0.0)
        nump = fl.get("by_type", {}).get("num_perturb", {}).get("pair", 0.0)
        print(
            f"{k:<26s} | {r['params']/1e6:4.2f}M | {el:4.0f}s | "
            f"{fl['pair_acc']*100:5.1f} {fl['auroc']:5.3f} {fl['loc_top1']*100:5.1f} "
            f"{fl['minimal_edit_pair']*100:5.1f} {nump*100:5.1f} | "
            f"{bo['pair_acc']*100:5.1f} {bo['auroc']:5.3f} {bo['bal_acc']*100:5.1f} "
            f"{bo['loc_top1']*100:5.1f} {bo['query4_acc']*100:5.1f} | "
            f"{bp['top1']*100:5.1f} {bdo['top1']*100:5.1f}"
        )

    # Paired permutation tests against C0, C1, C2, C3
    for base_name in ("C0_Char3gram", "C1_PureDP_AR", "C2_PureDP_BiLM", "C3_Backprop_Discrim"):
        if base_name not in res:
            continue
        base_v = res[base_name]["vectors"]
        print(f"\n--- Paired Permutation Tests vs {base_name} (10,000 iters; +delta pp / p-val) ---")
        for k in keys:
            if k == base_name:
                continue
            v = res[k]["vectors"]
            parts = []
            for metric in ("fl_pair", "fl_loc", "br_ood_pair", "br_ood_q4", "brg_prose_top1", "brg_ood_top1"):
                a = base_v[metric]
                b = v[metric]
                d_pp = (sum(b) / len(b) - sum(a) / len(a)) * 100.0
                p = paired_perm_test(a, b, n_iters=10_000, seed=args.seed)
                star = "*" if p < 0.05 else " "
                parts.append(f"{metric}={d_pp:+5.1f}({p:.3f}{star})")
            print(f"  {k:<26s}: " + " ".join(parts))

    # Print FaultLoc breakdown by type
    print("\n--- FaultLoc Breakdown by Corruption Type (PairAcc% / LocTop1%) ---")
    ftypes = ["intradoc_swap", "hard_dom_sub", "polarity_flip", "entity_swap", "num_perturb"]
    print(f"{'Model':<26s} | " + " | ".join(f"{ft:<13s}" for ft in ftypes))
    for k in keys:
        bt = res[k]["faultloc"]["by_type"]
        cols = [f"{bt[ft]['pair']*100:5.1f} / {bt[ft]['loc']*100:4.1f}" if ft in bt else "  -   /   - " for ft in ftypes]
        print(f"{k:<26s} | " + " | ".join(f"{c:<13s}" for c in cols))


if __name__ == "__main__":
    main()
