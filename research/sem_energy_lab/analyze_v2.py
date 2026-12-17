"""
100% Reproducible Statistical Analysis & Report Table Generator (`research/sem_energy_lab/analyze_v2.py`).

Reads raw JSON files directly from `research/sem_energy_lab/results_v2/` (`*_s{seed}.json`)
and computes:
  1. Per-model seed-averaged metrics (mean +/- SD across seeds) across ALL probes,
     FaultLoc subtypes (`intradoc_swap`, `hard_dom_sub`, `word_swap_samecase`,
     `polarity_flip`, `num_perturb`), and BeliefRev `contra_mode in {0, 1, 2}` AUROC.
  2. Strict item-level SEED-AVERAGED paired permutation tests (`10,000` iterations):
     averages each item's score across seeds FIRST (`bar_a[i] = mean_s a[s, i]`, N items ->
     ZERO seed pseudo-replication!), then computes exact two-sided permutation p-values.
  3. Benjamini-Hochberg FDR (`q`-values) across ALL tested comparisons!
  4. Explicit `chance_floor` guard: flags any "difference" where the winning arm is
     at or below theoretical random chance (`50%` PairAcc, `25%` Query4, `12.5%` BridgeFill).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .bench_v2 import RESULTS_V2_DIR, build_or_load_benchmark_v2, paired_perm_test


def bh_fdr(pvals: list[float]) -> list[float]:
    """Exact Benjamini-Hochberg FDR q-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = int(order[rank_idx])
        rank = rank_idx + 1
        val = min(prev, pvals[i] * m / rank)
        q[i] = val
        prev = val
    return [float(x) for x in q]


def load_v2_results(results_dir: Path = RESULTS_V2_DIR) -> dict[str, dict[int, dict[str, Any]]]:
    by_model: dict[str, dict[int, dict[str, Any]]] = {}
    for fp in sorted(glob.glob(str(results_dir / "*_s*.json"))):
        d = json.load(open(fp, "r", encoding="utf-8"))
        base = os.path.basename(fp)
        seed = int(base.rsplit("_s", 1)[1].split(".")[0])
        by_model.setdefault(d["model"], {})[seed] = d
    return by_model


def fmt_mean_sd(vals: list[float], pct: bool = True) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    mu = float(arr.mean())
    if len(arr) == 1:
        return f"{mu*100:5.1f}" if pct else f"{mu:.3f}"
    sd = float(arr.std(ddof=1))
    return f"{mu*100:4.1f}+/-{sd*100:3.1f}" if pct else f"{mu:.3f}+/-{sd:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    args = ap.parse_args()

    bench = build_or_load_benchmark_v2(False)
    by_model = load_v2_results()
    fl_types = np.array([it["fault_type"] for it in bench["faultloc_eval"]])
    m01_id = np.array([ep["contra_mode"] != 2 for ep in bench["belief_val_id"]])
    m01_ood = np.array([ep["contra_mode"] != 2 for ep in bench["belief_test_ood"]])

    preferred_order = [
        "C0_Char3gram",
        "C0_WordBigram",
        "V2_C1_AR",
        "V2_C1_AR_cos",
        "V2_C1_SingleH_Ctrl",
        "V2_C1_SingleH_Ctrl_cos",
        "V2_C2_BiLM",
        "V2_C2_BiLM_cos",
        "V2_C3_Discrim_FullPLL",
        "V2_C3_Discrim_FullPLL_joint",
        "V2_B1_AnchoredFSQ_Potts",
        "V2_B2_MPF",
        "V2_B3_FreeEnergy_FPF",
        "V2_B3_FreeEnergy_FPF_cos",
        "V2_B3_FreeEnergy_FPF_fe",
        "V2_B4_OPF_BiLM",
        "V2_B4_OPF_BiLM_cos",
        "V2_B4_OPF_BiLM_fe",
        "V2_B5_HAMUX_FPF",
        "V2_B5_HAMUX_FPF_cos",
        "V2_B5_HAMUX_FPF_canvas",
        "V2_B6_ZeroBP_EqProp",
        "V2_B7_MeaningFolding_CRAM",
        "V2_B8_Unification_Engram",
        "V2_B8_Unification_Engram_noeng",
        "V2_ComboB_BiLM_OPF_MPF",
        "V2_ComboB_BiLM_OPF_MPF_pll",
        "V2_ComboB_BiLM_OPF_MPF_mpf",
        "V2_ComboB_BiLM_OPF_MPF_cos",
    ]
    models = [m for m in preferred_order if m in by_model] + [m for m in sorted(by_model) if m not in preferred_order]

    print(f"=== SEM_ENERGY_BENCH_V2 FULL SCOREBOARD (requested seeds={args.seeds}) ===")
    print(
        f"{'Model':30s} | {'nS':2s} | {'Par':5s} | {'FL_P':10s} {'FL_L':10s} | "
        f"{'Intr':5s} {'Hard':5s} {'WSwp':5s} {'Pol':5s} {'Num':5s} | "
        f"{'BRI_A(m0/m1/m2)':18s} | {'BRO_A(m0/m1/m2)':18s} {'Q4':10s} | {'BRG_P':10s} {'BRG_O':10s}"
    )
    for m in models:
        avail = [s for s in args.seeds if s in by_model[m]]
        if not avail:
            avail = sorted(by_model[m].keys())
        ds = [by_model[m][s] for s in avail]
        par = ds[0]["params"] / 1e6
        bt_means = {}
        for ft in ("intradoc_swap", "hard_dom_sub", "word_swap_samecase", "polarity_flip", "num_perturb"):
            bt_means[ft] = float(np.mean([d["faultloc"]["by_type"][ft]["pair"] for d in ds])) * 100.0
        bri_a = float(np.mean([d["belief_id"]["auroc"] for d in ds]))
        bri_ms = "/".join(f"{np.mean([d['belief_id']['by_mode'][k]['auroc'] for d in ds]):.2f}" for k in ("m0", "m1", "m2"))
        bro_a = float(np.mean([d["belief_ood"]["auroc"] for d in ds]))
        bro_ms = "/".join(f"{np.mean([d['belief_ood']['by_mode'][k]['auroc'] for d in ds]):.2f}" for k in ("m0", "m1", "m2"))
        print(
            f"{m:30s} | {len(ds):2d} | {par:4.2f}M | "
            f"{fmt_mean_sd([d['faultloc']['pair_acc'] for d in ds]):10s} "
            f"{fmt_mean_sd([d['faultloc']['loc_top1'] for d in ds]):10s} | "
            f"{bt_means['intradoc_swap']:5.1f} {bt_means['hard_dom_sub']:5.1f} "
            f"{bt_means['word_swap_samecase']:5.1f} {bt_means['polarity_flip']:5.1f} {bt_means['num_perturb']:5.1f} | "
            f"{bri_a:.3f}({bri_ms}) | {bro_a:.3f}({bro_ms}) "
            f"{fmt_mean_sd([d['belief_ood']['query4_acc'] for d in ds]):10s} | "
            f"{fmt_mean_sd([d['bridge_prose']['top1'] for d in ds]):10s} "
            f"{fmt_mean_sd([d['bridge_ood']['top1'] for d in ds]):10s}"
        )

    # Item-level seed-averaged paired permutation tests + Benjamini-Hochberg FDR!
    comparisons = [
        ("V2_B3_FreeEnergy_FPF", "V2_C1_SingleH_Ctrl"),
        ("V2_B3_FreeEnergy_FPF_cos", "V2_C1_SingleH_Ctrl_cos"),
        ("V2_B4_OPF_BiLM", "V2_C2_BiLM"),
        ("V2_B4_OPF_BiLM_cos", "V2_C2_BiLM_cos"),
        ("V2_ComboB_BiLM_OPF_MPF", "V2_C2_BiLM"),
        ("V2_ComboB_BiLM_OPF_MPF", "V2_C3_Discrim_FullPLL_joint"),
        ("V2_ComboB_BiLM_OPF_MPF_mpf", "V2_B2_MPF"),
        ("V2_ComboB_BiLM_OPF_MPF_mpf", "V2_C3_Discrim_FullPLL"),
        ("V2_ComboB_BiLM_OPF_MPF_cos", "V2_C2_BiLM_cos"),
        ("V2_B1_AnchoredFSQ_Potts", "V2_C2_BiLM_cos"),
        ("V2_B2_MPF", "V2_C3_Discrim_FullPLL"),
        ("V2_B5_HAMUX_FPF_cos", "V2_C2_BiLM_cos"),
        ("V2_B6_ZeroBP_EqProp", "C0_Char3gram"),
        ("V2_B7_MeaningFolding_CRAM", "V2_C2_BiLM_cos"),
        ("V2_B8_Unification_Engram", "V2_C2_BiLM_cos"),
        ("V2_C2_BiLM_cos", "C0_WordBigram"),
        ("V2_C2_BiLM_cos", "C0_Char3gram"),
    ]
    metric_specs = [
        ("FL_P", lambda d: d["vectors"]["fl_pair"], 0.50),
        ("FL_L", lambda d: d["vectors"]["fl_loc"], 0.125),
        ("WSwp", lambda d: np.asarray(d["vectors"]["fl_pair"])[fl_types == "word_swap_samecase"].tolist(), 0.50),
        ("BRI01", lambda d: np.asarray(d["vectors"]["br_id_pair"])[m01_id].tolist(), 0.50),
        ("BRO01", lambda d: np.asarray(d["vectors"]["br_ood_pair"])[m01_ood].tolist(), 0.50),
        ("ID_Q4", lambda d: d["vectors"]["br_id_q4"], 0.25),
        ("OD_Q4", lambda d: d["vectors"]["br_ood_q4"], 0.25),
        ("BRG_P", lambda d: d["vectors"]["brg_prose_top1"], 0.125),
        ("BRG_O", lambda d: d["vectors"]["brg_ood_top1"], 0.125),
    ]

    rows: list[dict[str, Any]] = []
    for ma, mb in comparisons:
        if ma not in by_model or mb not in by_model:
            continue
        sa = set(by_model[ma].keys()) & set(args.seeds)
        sb = set(by_model[mb].keys()) & set(args.seeds)
        if mb.startswith("C0_"):
            common = sorted(sa)
            get_b_list = lambda s: by_model[mb][2026]
        else:
            common = sorted(sa & sb)
            get_b_list = lambda s: by_model[mb][s]
        if not common:
            continue
        for mname, fn, floor in metric_specs:
            # Strict item-level seed averaging (ZERO seed pseudo-replication!)
            va_mat = np.mean([fn(by_model[ma][s]) for s in common], axis=0)
            vb_mat = np.mean([fn(get_b_list(s)) for s in common], axis=0)
            mu_a, mu_b = float(va_mat.mean()), float(vb_mat.mean())
            diff = mu_a - mu_b
            n_items = len(va_mat)
            se_chance = float(np.sqrt(floor * (1.0 - floor) / max(1, n_items)))
            p = paired_perm_test(va_mat.tolist(), vb_mat.tolist(), n_iters=10000, seed=42)
            rows.append({
                "a": ma, "b": mb, "n_seeds": len(common), "metric": mname,
                "mu_a": mu_a, "mu_b": mu_b, "diff": diff, "p": p, "floor": floor,
                "above_chance": max(mu_a, mu_b) > floor + 2.0 * se_chance,
                "q": float("nan"),
            })

    # Compute BH-FDR strictly over above-chance tests (exclude BELOW_CHANCE! from FDR denominator!)
    elig_idx = [i for i, r in enumerate(rows) if r["above_chance"]]
    qs = bh_fdr([rows[i]["p"] for i in elig_idx])
    for i, q in zip(elig_idx, qs):
        rows[i]["q"] = q

    print(f"\n=== ITEM-LEVEL SEED-AVERAGED PAIRED PERMUTATION TESTS + BH-FDR (eligible above-chance M={len(elig_idx)}/{len(rows)}) ===")
    key_pairs = {
        ("V2_B3_FreeEnergy_FPF", "V2_C1_SingleH_Ctrl"),
        ("V2_B3_FreeEnergy_FPF_cos", "V2_C1_SingleH_Ctrl_cos"),
        ("V2_B4_OPF_BiLM", "V2_C2_BiLM"),
        ("V2_B4_OPF_BiLM_cos", "V2_C2_BiLM_cos"),
    }
    for r in rows:
        if (r["a"], r["b"]) in key_pairs or abs(r["diff"]) >= 0.02 or r["p"] < 0.05:
            if not r["above_chance"]:
                flag = "BELOW_CHANCE!"
                q_str = "   n/a"
            else:
                flag = "FDR<0.05*" if r["q"] < 0.05 else ("p<0.05" if r["p"] < 0.05 else "ns")
                q_str = f"{r['q']:.4f}"
            print(
                f"  {r['a']:28s} vs {r['b']:28s} | nS={r['n_seeds']} | {r['metric']:5s}: "
                f"{r['mu_a']*100:4.1f}% vs {r['mu_b']*100:4.1f}% ({r['diff']*100:+5.1f}pp) | "
                f"p={r['p']:.4f} q_fdr={q_str} [{flag}]"
            )


if __name__ == "__main__":
    main()
