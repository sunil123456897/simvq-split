"""
Phase Z3 Offline Reproducible Diagnostics (`scripts/phase_z3/diagnose_phase_z3_offline.py`).

Read-only post-hoc verification over cached `Top-32` pools (`cal 736`, `blind_dev 737`,
`blind_dev_stress 737`) and saved winner checkpoints (`winner_hybrid_critic.pt`,
`winner_compact_critic.pt`). ZERO new training, ZERO transfer-vault access!

Verifies and persists into `benchmarks/phase_z3_hybrid/phase_z3_offline_diagnostics.json`:
  1. `H0_UEBR_Plus` `DualCert` scale-mismatch audit (buggy raw `e_cram` vs fixed z-scored `e_cram`).
  2. Fine `alpha_grid` `(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.5, 0.75, 1.0)` with conservative
     `-a` tie-breaker calibrated on `cal (736)` -> evaluated on `BlindDev (737)` & `Stress (737)`.
  3. True single-problem `score_problem_candidates_o1` GPU latency (`audit_o1_n = 64`) vs
     amortized batched `score_candidates_batch` throughput, plus `BF16` vs `FP32` state RAM.
  4. Uniform-Random Top-32 expected Pass@1, Pearson correlation `r(e_cram, E_critic)`, Top-1 exact
     agreement, and EXACT set intersections (`both`, `critic_only`, `uebr_only`, and exact overlap
     of `hybrid_wins_over_H0` with `critic_only` vs `non_top1_rank_rescue`).
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.phase_z2.data_v2 import paired_perm_test  # noqa: E402
from scripts.phase_z2.run_z2_stage1_multidomain import atomic_save_json  # noqa: E402
from scripts.phase_z3.candidate_pools import (  # noqa: E402
    POOL_CACHE_DIR,
    blend_uebr_and_critic,
    eval_scores_on_pool,
    fit_oof_fusion_alpha_and_cert,
    zscore_cand_scores,
)
from scripts.phase_z3.compact_ebm_critic import (  # noqa: E402
    CompactEBMCriticConfig,
    CompactTrajectoryEBM,
)
from scripts.phase_z3.hybrid_critic_core import (  # noqa: E402
    CalciteHybridCritic,
    CalciteHybridCriticConfig,
)
from scripts.phase_z3.run_phase_z3_hybrid import (  # noqa: E402
    _prepack_eval_pool,
    score_packed_pool_o1,
)
from scripts.phase_z3.run_phase_z3_v2_compact import (  # noqa: E402
    _prepack_compact_eval_pool,
    score_compact_pool_o1,
)


OUT_DIR = ROOT_DIR / "benchmarks" / "phase_z3_hybrid"
FINE_ALPHA_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.5, 0.75, 1.0)


def _uniform_random_expected_pass1_pct(records: Sequence[dict[str, Any]]) -> float:
    vals = []
    for r in records:
        cands = r["top_cands"]
        if not cands:
            vals.append(0.0)
        else:
            gt = float(r["gt"])
            vals.append(float(np.mean([1.0 if abs(float(c["val"]) - gt) <= 1e-2 else 0.0 for c in cands])))
    return round(100.0 * float(np.mean(vals)), 2)


def _overlap_diagnostics(
    records: Sequence[dict[str, Any]],
    uebr_scores: Sequence[np.ndarray],
    critic_scores: Sequence[np.ndarray],
    hybrid_scores: Sequence[np.ndarray],
) -> dict[str, Any]:
    corrs: list[float] = []
    top1_agree = 0
    both_hits = 0
    c_only_idx: set[int] = set()
    u_only_idx: set[int] = set()
    hyb_win_idx: set[int] = set()
    hyb_loss_idx: set[int] = set()

    for i, (r, u, c, h) in enumerate(zip(records, uebr_scores, critic_scores, hybrid_scores)):
        if len(u) < 2:
            continue
        if float(np.std(u)) > 1e-8 and float(np.std(c)) > 1e-8:
            corrs.append(float(np.corrcoef(u, c)[0, 1]))
        iu = int(np.argmin(u))
        ic = int(np.argmin(c))
        ih = int(np.argmin(h))
        if iu == ic:
            top1_agree += 1
        gt = float(r["gt"])
        hu = abs(float(r["top_cands"][iu]["val"]) - gt) <= 1e-2
        hc = abs(float(r["top_cands"][ic]["val"]) - gt) <= 1e-2
        hh = abs(float(r["top_cands"][ih]["val"]) - gt) <= 1e-2
        if hu and hc:
            both_hits += 1
        elif hc and not hu:
            c_only_idx.add(i)
        elif hu and not hc:
            u_only_idx.add(i)
        if hh and not hu:
            hyb_win_idx.add(i)
        elif hu and not hh:
            hyb_loss_idx.add(i)

    n = len(records)
    return {
        "n": n,
        "pearson_r_mean": round(float(np.mean(corrs)), 4) if corrs else 0.0,
        "pearson_r_median": round(float(np.median(corrs)), 4) if corrs else 0.0,
        "top1_exact_agreement_n": int(top1_agree),
        "top1_exact_agreement_pct": round(100.0 * top1_agree / max(1, n), 2),
        "pure_both_hits": int(both_hits),
        "pure_critic_only_hits": len(c_only_idx),
        "pure_uebr_only_hits": len(u_only_idx),
        "hybrid_wins_over_H0": len(hyb_win_idx),
        "hybrid_wins_that_were_critic_top1": len(hyb_win_idx & c_only_idx),
        "hybrid_wins_from_non_top1_rank_synergy": len(hyb_win_idx - c_only_idx),
        "hybrid_losses_vs_H0": len(hyb_loss_idx),
        "hybrid_losses_inside_uebr_only": len(hyb_loss_idx & u_only_idx),
        "hybrid_losses_where_both_hit": len(hyb_loss_idx - u_only_idx),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool_cal = torch.load(POOL_CACHE_DIR / "pool_cal_k32.pt", map_location="cpu", weights_only=False)
    pool_dev = torch.load(POOL_CACHE_DIR / "pool_blind_dev_k32.pt", map_location="cpu", weights_only=False)
    pool_str = torch.load(POOL_CACHE_DIR / "pool_blind_dev_stress_k32.pt", map_location="cpu", weights_only=False)

    cal_u = [np.array([float(c["e_cram"]) for c in r["top_cands"]], dtype=np.float64) for r in pool_cal["records"]]
    dev_u = [np.array([float(c["e_cram"]) for c in r["top_cands"]], dtype=np.float64) for r in pool_dev["records"]]
    str_u = [np.array([float(c["e_cram"]) for c in r["top_cands"]], dtype=np.float64) for r in pool_str["records"]]

    dev_u_z = [zscore_cand_scores(x) for x in dev_u]
    str_u_z = [zscore_cand_scores(x) for x in str_u]

    # 1. H0_UEBR_Plus DualCert scale-mismatch audit
    h0_cert = fit_oof_fusion_alpha_and_cert(pool_cal["records"], cal_u, cal_u, alpha_grid=(0.0,))
    h0_bd_raw, h0_bd_p1, _ = eval_scores_on_pool(
        pool_dev["records"], dev_u, theta_epi=h0_cert["theta_epi"], tau_margin=h0_cert["tau_margin"]
    )
    h0_bd_z, _, _ = eval_scores_on_pool(
        pool_dev["records"], dev_u_z, theta_epi=h0_cert["theta_epi"], tau_margin=h0_cert["tau_margin"]
    )
    h0_st_raw, h0_st_p1, _ = eval_scores_on_pool(
        pool_str["records"], str_u, theta_epi=h0_cert["theta_epi"], tau_margin=h0_cert["tau_margin"]
    )
    h0_st_z, _, _ = eval_scores_on_pool(
        pool_str["records"], str_u_z, theta_epi=h0_cert["theta_epi"], tau_margin=h0_cert["tau_margin"]
    )

    out: dict[str, Any] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "uniform_random_top32_expected_pass1_pct": {
            "cal": _uniform_random_expected_pass1_pct(pool_cal["records"]),
            "blind_dev": _uniform_random_expected_pass1_pct(pool_dev["records"]),
            "blind_dev_stress": _uniform_random_expected_pass1_pct(pool_str["records"]),
        },
        "h0_dualcert_scale_audit": {
            "cal_cert": {
                "theta_epi": h0_cert["theta_epi"],
                "tau_margin": h0_cert["tau_margin"],
                "cal_cert_prec_pct": h0_cert["cal_cert_prec_pct"],
                "cal_cert_cov_pct": h0_cert["cal_cert_cov_pct"],
            },
            "blind_dev_buggy_raw": {
                "cert_prec_pct": h0_bd_raw["cert_prec_pct"],
                "cert_cov_pct": h0_bd_raw["cert_cov_pct"],
                "cert_ok": h0_bd_raw["cert_ok"],
                "cert_tot": h0_bd_raw["cert_tot"],
            },
            "blind_dev_fixed_zscore": {
                "cert_prec_pct": h0_bd_z["cert_prec_pct"],
                "cert_cov_pct": h0_bd_z["cert_cov_pct"],
                "cert_ok": h0_bd_z["cert_ok"],
                "cert_tot": h0_bd_z["cert_tot"],
            },
            "stress_buggy_raw": {
                "cert_prec_pct": h0_st_raw["cert_prec_pct"],
                "cert_cov_pct": h0_st_raw["cert_cov_pct"],
                "cert_ok": h0_st_raw["cert_ok"],
                "cert_tot": h0_st_raw["cert_tot"],
            },
            "stress_fixed_zscore": {
                "cert_prec_pct": h0_st_z["cert_prec_pct"],
                "cert_cov_pct": h0_st_z["cert_cov_pct"],
                "cert_ok": h0_st_z["cert_ok"],
                "cert_tot": h0_st_z["cert_tot"],
            },
        },
        "checkpoints": {},
    }

    # 2. Audit saved Z3-v1 winner (`winner_hybrid_critic.pt`) and Z3-v2 winner (`winner_compact_critic.pt`)
    v1_ckpt = OUT_DIR / "winner_hybrid_critic.pt"
    if v1_ckpt.is_file():
        blob = torch.load(v1_ckpt, map_location="cpu", weights_only=False)
        cfg1 = CalciteHybridCriticConfig(**blob["cfg"])
        m1 = CalciteHybridCritic(cfg1).to(device).eval()
        # `bag_of_steps` checkpoints saved before the stop_weight fix carry an unused `stop_weight` key
        sd1 = dict(blob["state_dict"])
        if m1.stop_weight is None:
            sd1.pop("stop_weight", None)
        m1.load_state_dict(sd1, strict=True)

        cal_pk1 = _prepack_eval_pool(pool_cal["records"])
        dev_pk1 = _prepack_eval_pool(pool_dev["records"])
        str_pk1 = _prepack_eval_pool(pool_str["records"])
        cal_sc1, _ = score_packed_pool_o1(m1, cal_pk1, device, audit_o1_n=64)
        dev_sc1, dev_lat1 = score_packed_pool_o1(m1, dev_pk1, device, audit_o1_n=64)
        str_sc1, _ = score_packed_pool_o1(m1, str_pk1, device, audit_o1_n=16)

        fine1 = fit_oof_fusion_alpha_and_cert(pool_cal["records"], cal_u, cal_sc1, alpha_grid=FINE_ALPHA_GRID)
        a1 = float(fine1["best_alpha"])
        dev_hyb1 = blend_uebr_and_critic(dev_u, dev_sc1, a1)
        str_hyb1 = blend_uebr_and_critic(str_u, str_sc1, a1)
        dev_ev1, dev_p1_1, _ = eval_scores_on_pool(
            pool_dev["records"], dev_hyb1, theta_epi=fine1["theta_epi"], tau_margin=fine1["tau_margin"]
        )
        str_ev1, str_p1_1, _ = eval_scores_on_pool(
            pool_str["records"], str_hyb1, theta_epi=fine1["theta_epi"], tau_margin=fine1["tau_margin"]
        )
        out["checkpoints"]["z3_v1_winner"] = {
            "winner_info": blob.get("winner_info", {}),
            "state_kb_bf16": m1.state_kb_per_branch(dtype_bytes=2),
            "latency_audit": dev_lat1,
            "fine_alpha_cal": fine1,
            "fine_alpha_blind_dev": dev_ev1,
            "fine_alpha_stress": str_ev1,
            "perm_fine_bd_vs_h0": paired_perm_test(h0_bd_p1, dev_p1_1, seed=5101),
            "perm_fine_str_vs_h0": paired_perm_test(h0_st_p1, str_p1_1, seed=5102),
            "overlap_blind_dev_at_fine_alpha": _overlap_diagnostics(pool_dev["records"], dev_u, dev_sc1, dev_hyb1),
        }

    v2_ckpt = OUT_DIR / "winner_compact_critic.pt"
    if v2_ckpt.is_file():
        blob2 = torch.load(v2_ckpt, map_location="cpu", weights_only=False)
        cfg2 = CompactEBMCriticConfig(**blob2["cfg"])
        m2 = CompactTrajectoryEBM(cfg2).to(device).eval()
        m2.load_state_dict(blob2["state_dict"], strict=True)

        cal_pk2 = _prepack_compact_eval_pool(pool_cal["records"])
        dev_pk2 = _prepack_compact_eval_pool(pool_dev["records"])
        str_pk2 = _prepack_compact_eval_pool(pool_str["records"])
        cal_sc2, _ = score_compact_pool_o1(m2, cal_pk2, device, audit_o1_n=64)
        dev_sc2, dev_lat2 = score_compact_pool_o1(m2, dev_pk2, device, audit_o1_n=64)
        str_sc2, _ = score_compact_pool_o1(m2, str_pk2, device, audit_o1_n=16)

        orig_a2 = float(blob2["winner_info"]["alpha"])
        dev_hyb2_orig = blend_uebr_and_critic(dev_u, dev_sc2, orig_a2)
        fine2 = fit_oof_fusion_alpha_and_cert(pool_cal["records"], cal_u, cal_sc2, alpha_grid=FINE_ALPHA_GRID)
        a2 = float(fine2["best_alpha"])
        dev_hyb2_fine = blend_uebr_and_critic(dev_u, dev_sc2, a2)
        str_hyb2_fine = blend_uebr_and_critic(str_u, str_sc2, a2)
        dev_ev2, dev_p1_2, _ = eval_scores_on_pool(
            pool_dev["records"], dev_hyb2_fine, theta_epi=fine2["theta_epi"], tau_margin=fine2["tau_margin"]
        )
        str_ev2, str_p1_2, _ = eval_scores_on_pool(
            pool_str["records"], str_hyb2_fine, theta_epi=fine2["theta_epi"], tau_margin=fine2["tau_margin"]
        )
        pure_ev2, _, _ = eval_scores_on_pool(pool_dev["records"], dev_sc2)

        # Also check fine small-alpha sweep directly on BlindDev strictly as diagnostic sensitivity (NOT selection!)
        diag_alpha_bd = {}
        for a_d in (0.05, 0.10, 0.15, 0.20, 0.25):
            h_d = blend_uebr_and_critic(dev_u, dev_sc2, a_d)
            ev_d, p1_d, _ = eval_scores_on_pool(pool_dev["records"], h_d)
            pt_d = paired_perm_test(h0_bd_p1, p1_d, seed=5200 + int(a_d * 100))
            diag_alpha_bd[str(a_d)] = {"pass1_pct": ev_d["pass1_pct"], "p_value": pt_d["p_value"]}

        out["checkpoints"]["z3_v2_winner"] = {
            "winner_info": blob2.get("winner_info", {}),
            "state_kb_bf16": m2.state_kb_per_branch(dtype_bytes=2),
            "latency_audit": dev_lat2,
            "pure_blind_dev": pure_ev2,
            "overlap_blind_dev_at_orig_alpha": _overlap_diagnostics(pool_dev["records"], dev_u, dev_sc2, dev_hyb2_orig),
            "fine_alpha_cal": fine2,
            "fine_alpha_blind_dev": dev_ev2,
            "fine_alpha_stress": str_ev2,
            "perm_fine_bd_vs_h0": paired_perm_test(h0_bd_p1, dev_p1_2, seed=5201),
            "perm_fine_str_vs_h0": paired_perm_test(h0_st_p1, str_p1_2, seed=5202),
            "overlap_blind_dev_at_fine_alpha": _overlap_diagnostics(pool_dev["records"], dev_u, dev_sc2, dev_hyb2_fine),
            "diagnostic_small_alpha_sensitivity_bd": diag_alpha_bd,
        }

    out_path = OUT_DIR / "phase_z3_offline_diagnostics.json"
    atomic_save_json(out_path, out)
    print(f"Saved offline diagnostics -> {out_path}", flush=True)
    print("Uniform random expected Pass@1:", out["uniform_random_top32_expected_pass1_pct"])
    print("H0 DualCert audit:", out["h0_dualcert_scale_audit"])
    for k, v in out["checkpoints"].items():
        print(f"\n[{k}] state_bf16={v['state_kb_bf16']} KB | lat={v['latency_audit']}")
        print(f"  fine_alpha={v['fine_alpha_cal']['best_alpha']} (calOOF={v['fine_alpha_cal']['cal_oof_pass1_pct']}%)")
        print(f"  fine BD={v['fine_alpha_blind_dev']['pass1_pct']}% (p={v['perm_fine_bd_vs_h0']['p_value']:.4f}, certP={v['fine_alpha_blind_dev']['cert_prec_pct']}%, cov={v['fine_alpha_blind_dev']['cert_cov_pct']}%)")
        print(f"  fine Stress={v['fine_alpha_stress']['pass1_pct']}% (p={v['perm_fine_str_vs_h0']['p_value']:.4f})")
        if "overlap_blind_dev_at_orig_alpha" in v:
            print(f"  overlap@orig: {v['overlap_blind_dev_at_orig_alpha']}")
        if "diagnostic_small_alpha_sensitivity_bd" in v:
            print(f"  diag small-alpha BD: {v['diagnostic_small_alpha_sensitivity_bd']}")


if __name__ == "__main__":
    main()
