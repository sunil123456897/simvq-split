"""
Phase U+ Runner (`scripts/phase_u/run_phase_u_plus.py`):
Cures 1-step (`<= 3`-slot) OOD regression of `UEBR` over frozen `8.09 MiB 2-bit LUT`
`Calcite v7-Minimal` without BPTT (`bptt_steps = 0`) and with `0`-byte diff in `experiments/`.

Protocol (OEB + Epistemic Integrity):
  1. Reuses cached frozen `Calcite v7 2-bit LUT` feature `.npz` files from `benchmarks/phase_u_v7/cache/`.
  2. Clears `_ANCHOR_TRAIN_CACHE` before every `fit_bptt_free` call; caches base `B0` and `A3`
     weights (`seed=2026`) on disk so `U+` ablations run in ~1-2 min instead of 15.6 min each.
  3. Runs single-axis ablations strictly evaluated on `GSM8K BlindDev (737)` & `BlindDev-Stress (737)`
     (including `le3_slots`, `ge4_slots`, and `dag==1` slices):
       - `B0_base` (`CRAM+z`)
       - `A3_base` (`UEBR` Phase U baseline)
       - `U1_SoftUnion_Lam0` (zero-penalty soft union control)
       - `U4_BayesSoftUnion_Lam1` (exact Gibbs-Bayes log-odds penalty `λ=1.0`, 0 new learned weights)
       - `U5_BayesSoftUnion_Lam15` (higher distractor guard `λ=1.5`)
       - `U6_BayesLam1_OOF_Rerank` (12-feat OOF listwise reranker over `λ=1.0`)
  4. Stop-Crane Gate on `BlindDev` & `BlindDev-Stress` BEFORE opening the brand-new single-shot
     (`max_calls=1`) sealed OOD vault `MU-NLPC/Calc-mawps (test, N=520)` + deduplicated
     `Calc-MAWPS-Unique`.
  5. Logs clearly labeled `post_hoc_diagnostic` results on the previously opened Phase U datasets
     (`SVAMP-1000`, `ASDiv-A`, `MultiArith-600`, `GSM8K Test`) and saves the winning bundle to
     `benchmarks/phase_u_v7/uebr_plus_v7_lut.pt`.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence

import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import save_json_atomic  # noqa: E402
from experiments.cram_gsm8k.cram_open_graph import (  # noqa: E402
    MAX_GRAPH_STEPS,
    OpenGraphCRAMSolver,
    _prune_to_connected_dag,
)
from experiments.cram_gsm8k.slot_extractor import (  # noqa: E402
    ExtractedSlot,
    TrainInducedQuantityExtractor,
    extract_gt_number,
)
from experiments.cram_gsm8k.spherical_alu import SphericalBase10RegisterALU  # noqa: E402
from experiments.uebr_system2.tier1_gaq_extractor import (  # noqa: E402
    SingleShotMathVault,
    build_blind_dev_stress_split,
)
from experiments.uebr_system2.uebr_graph_solver import (  # noqa: E402
    _ANCHOR_TRAIN_CACHE,
    UEBROpenGraphSolver,
    verify_matrix_laplacian_gradcheck,
)
from run_phase_j_uebr_benchmark import (  # noqa: E402
    ASDIV_PATH,
    MULTIARITH_PATH,
    SVAMP_PATH,
    _load_gsm8k_train_splits,
    evaluate_math_split,
)
from scripts.phase_u.run_phase_u_v7_system2 import (  # noqa: E402
    DEFAULT_LUT_CKPT,
    GSM8K_TEST_PATH,
    PHASE_U_CACHE_DIR,
    PHASE_U_OUT_DIR,
    extract_calcite_v7_features,
    load_calcite_v7_checkpoint,
)
from scripts.phase_u.uebr_reranker import (  # noqa: E402
    UEBRPlusSolver,
    ensure_calc_mawps_vault_files,
    save_uebr_plus_bundle,
)

DEFAULT_OUT_JSON = PHASE_U_OUT_DIR / "phase_u_plus_results.json"
DEFAULT_BUNDLE_PT = PHASE_U_OUT_DIR / "uebr_plus_v7_lut.pt"
OOD_MATH_DIR = ROOT_DIR / "benchmarks" / "ood_math"


def _load_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    if path.suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    return json.loads(path.read_text(encoding="utf-8"))


def _eval_dag1_slice(
    solver: Any,
    items: Sequence[Dict[str, str]],
    slots_list: Sequence[Sequence[ExtractedSlot]],
    lm_feats: Sequence[Dict[str, object]],
    ext: TrainInducedQuantityExtractor,
) -> Dict[str, Any]:
    """Measures Pass@1 / Oracle specifically on compilable 1-step (`len(dag) == 1`) items."""
    n = p1 = p5 = orc = 0
    for it, sl, lmf in zip(items, slots_list, lm_feats):
        st, _, ok = ext.compile_train_dag(sl, str(it["answer"]))
        stc = _prune_to_connected_dag(st, len(sl), max_steps=MAX_GRAPH_STEPS) if (ok and st) else ()
        if len(stc) != 1:
            continue
        gt = extract_gt_number(str(it["answer"]))
        res = solver.solve_blind(str(it["question"]), slots=sl, lm_feat=lmf)
        n += 1
        if abs(float(res["pred_pass1"]) - gt) <= 1e-2:
            p1 += 1
        if any(abs(float(v) - gt) <= 1e-2 for v in res["pred_pass5"]):
            p5 += 1
        if "cand_vals" in res:
            if any(abs(float(v) - gt) <= 1e-2 for v in res["cand_vals"]):
                orc += 1
        else:
            cands, _ = solver._assemble_and_score_candidates(str(it["question"]), sl, lmf)
            if any(abs(float(c["val"]) - gt) <= 1e-2 for c in cands):
                orc += 1
    denom = float(max(1, n))
    return {
        "n": n,
        "pass1_pct": round(100.0 * p1 / denom, 2),
        "pass5_pct": round(100.0 * p5 / denom, 2),
        "oracle_pct": round(100.0 * orc / denom, 2),
    }


def _fit_or_load_base_solver(
    kind: str,
    cache_pt: Path,
    ext: TrainInducedQuantityExtractor,
    alu: SphericalBase10RegisterALU,
    d_model: int,
    device: str,
    seed: int,
    tr_items: Sequence[Dict[str, str]],
    sl_tr: Sequence[Sequence[ExtractedSlot]],
    f_tr: Sequence[Dict[str, object]],
    *,
    epochs: int,
    batch_size: int,
    reuse_base_ckpt: bool,
) -> tuple[Any, Dict[str, Any]]:
    if kind == "b0":
        solver: Any = OpenGraphCRAMSolver(
            extractor=ext, alu=alu, d_model=d_model, device=device, seed=seed
        )
    else:
        solver = UEBROpenGraphSolver(
            extractor=ext,
            alu=alu,
            d_model=d_model,
            device=device,
            seed=seed,
            use_birkhoff_qap=True,
            use_rlns_and_null=True,
            use_gaq_bridge=True,
            use_spd_laplacian=True,
        )

    if reuse_base_ckpt and cache_pt.is_file():
        blob = torch.load(cache_pt, map_location="cpu", weights_only=False)
        if int(blob.get("d_model", -1)) == d_model and int(blob.get("seed", -1)) == seed:
            solver.load_state_dict(blob["solver_state_dict"])
            solver.ebm.eval()
            print(f"  [Cache Hit] Loaded fitted `{kind}` solver from {cache_pt.name}", flush=True)
            return solver, dict(blob.get("fit_stats") or {"cached": True})

    _ANCHOR_TRAIN_CACHE.clear()
    t0 = time.perf_counter()
    fit_st = solver.fit_bptt_free(tr_items, sl_tr, f_tr, epochs=epochs, batch_size=batch_size, lr=0.006)
    fit_st = dict(fit_st)
    fit_st["fit_wall_sec"] = round(time.perf_counter() - t0, 2)
    cache_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_pt.with_suffix(".pt.tmp")
    torch.save(
        {
            "kind": kind,
            "d_model": d_model,
            "seed": seed,
            "solver_state_dict": solver.state_dict(),
            "fit_stats": fit_st,
        },
        tmp,
    )
    tmp.replace(cache_pt)
    return solver, fit_st


def run_smoke(ckpt_path: Path, device: str) -> Dict[str, Any]:
    print("=== [Phase U+ | Smoke Tracer] 0-BPTT SoftUnionNull + OOF Reranker ===", flush=True)
    t0 = time.perf_counter()
    grad_err = verify_matrix_laplacian_gradcheck(seed=2026)
    assert grad_err < 1e-7, f"Matrix Laplacian gradcheck failed: {grad_err}"

    tr_all, cal_all, dev_all = _load_gsm8k_train_splits()
    tr_s, cal_s, dev_s = tr_all[:64], cal_all[:32], dev_all[:32]
    ext = TrainInducedQuantityExtractor()
    ext.fit(tr_all[:600])
    stress_s = build_blind_dev_stress_split(dev_s, ext, seed=2026)

    sl_tr = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in tr_s]
    sl_cal = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in cal_s]
    sl_dev = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in dev_s]
    sl_str = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in stress_s]

    bundle = load_calcite_v7_checkpoint(ckpt_path, device=device)
    d_model = int(bundle[1].d_model)
    f_tr, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in tr_s], sl_tr, ext, ckpt_path,
        device=device, reuse_cache=False, split_tag="uplus_smoke_tr", loaded_bundle=bundle,
    )
    f_cal, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in cal_s], sl_cal, ext, ckpt_path,
        device=device, reuse_cache=False, split_tag="uplus_smoke_cal", loaded_bundle=bundle,
    )
    f_dev, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in dev_s], sl_dev, ext, ckpt_path,
        device=device, reuse_cache=False, split_tag="uplus_smoke_dev", loaded_bundle=bundle,
    )
    f_str, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in stress_s], sl_str, ext, ckpt_path,
        device=device, reuse_cache=False, split_tag="uplus_smoke_str", loaded_bundle=bundle,
    )
    del bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    alu = SphericalBase10RegisterALU(d_sub=15, num_digits=12, seed=3301)
    _ANCHOR_TRAIN_CACHE.clear()
    base_a3 = UEBROpenGraphSolver(
        extractor=ext, alu=alu, d_model=d_model, device=device, seed=2026,
        use_birkhoff_qap=True, use_rlns_and_null=True, use_gaq_bridge=True, use_spd_laplacian=True,
    )
    base_a3.fit_bptt_free(tr_s, sl_tr, f_tr, epochs=2, batch_size=32, lr=0.006)
    base_a3.calibrate_on_split(cal_s, sl_cal, f_cal)

    plus = UEBRPlusSolver(
        extractor=ext, alu=alu, d_model=d_model, device=device, seed=2026,
        use_soft_union_null=True, use_plus_reranker=True, use_short_unary_tempering=False,
        null_logit_penalty=1.0,
    )
    plus.copy_base_weights_from(base_a3)
    cal_st = plus.calibrate_on_split(cal_s, sl_cal, f_cal)
    r_dev = evaluate_math_split(plus, dev_s, sl_dev, f_dev, "Smoke_UPlus_Dev32")
    r_str = evaluate_math_split(plus, stress_s, sl_str, f_str, "Smoke_UPlus_Str32")
    assert float(r_dev["max_norm_drift"]) < 1e-6 and float(r_str["max_norm_drift"]) < 1e-6
    print(
        f"  [Smoke OK] Dev32={r_dev['pass1_pct']}% | Str32={r_str['pass1_pct']}% | "
        f"w0={cal_st['plus_rerank_weights'][0]} | elapsed={time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return {"smoke_passed": True, "dev32": r_dev, "str32": r_str, "cal": cal_st}


def run_phase_u_plus(args: argparse.Namespace) -> Dict[str, Any]:
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    lut_ckpt = Path(args.lut_ckpt)
    assert lut_ckpt.is_file(), f"Missing LUT checkpoint: {lut_ckpt}"

    if args.smoke:
        return run_smoke(lut_ckpt, device)

    t_all0 = time.perf_counter()
    grad_err = verify_matrix_laplacian_gradcheck(seed=2026)
    assert grad_err < 1e-7, f"Matrix Laplacian gradcheck failed: {grad_err}"

    tr_items, cal_items, dev_items = _load_gsm8k_train_splits()
    ext = TrainInducedQuantityExtractor()
    ext.fit(tr_items)
    stress_items = build_blind_dev_stress_split(dev_items, ext, seed=2026)

    sl_tr = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in tr_items]
    sl_cal = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in cal_items]
    sl_dev = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in dev_items]
    sl_str = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in stress_items]

    PHASE_U_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    reuse = not args.no_reuse_cache

    # Load frozen 2-bit LUT only if a feature cache is missing
    need_load = not all(
        (PHASE_U_CACHE_DIR / fn).is_file()
        for fn in (
            "v7_lut_gsm8k_tr6000.npz",
            "v7_lut_gsm8k_cal736.npz",
            "v7_lut_gsm8k_dev737.npz",
            "v7_lut_gsm8k_stress737.npz",
        )
    )
    lut_bundle = load_calcite_v7_checkpoint(lut_ckpt, device=device) if need_load else None
    d_model = int(lut_bundle[1].d_model) if lut_bundle is not None else 448

    f_tr, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in tr_items], sl_tr, ext, lut_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_lut_gsm8k_tr6000.npz",
        device=device, reuse_cache=reuse, split_tag="v7_lut_tr6000", loaded_bundle=lut_bundle,
    )
    f_cal, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in cal_items], sl_cal, ext, lut_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_lut_gsm8k_cal736.npz",
        device=device, reuse_cache=reuse, split_tag="v7_lut_cal736", loaded_bundle=lut_bundle,
    )
    f_dev, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in dev_items], sl_dev, ext, lut_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_lut_gsm8k_dev737.npz",
        device=device, reuse_cache=reuse, split_tag="v7_lut_dev737", loaded_bundle=lut_bundle,
    )
    f_str, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in stress_items], sl_str, ext, lut_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_lut_gsm8k_stress737.npz",
        device=device, reuse_cache=reuse, split_tag="v7_lut_stress737", loaded_bundle=lut_bundle,
    )
    if lut_bundle is not None:
        del lut_bundle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    alu = SphericalBase10RegisterALU(d_sub=15, num_digits=12, seed=3301)

    print("\n=== [Phase U+ | Step 1] Fit/Load Base B0 & A3 (seed=2026, 0-BPTT) ===", flush=True)
    b0_solver, b0_fit = _fit_or_load_base_solver(
        "b0",
        PHASE_U_CACHE_DIR / "uebr_b0_v7_lut_seed2026.pt",
        ext, alu, d_model, device, 2026, tr_items, sl_tr, f_tr,
        epochs=10, batch_size=96, reuse_base_ckpt=reuse,
    )
    b0_cal = b0_solver.calibrate_on_split(cal_items, sl_cal, f_cal)
    b0_dev = evaluate_math_split(b0_solver, dev_items, sl_dev, f_dev, "UPlus_B0_BlindDev")
    b0_str = evaluate_math_split(b0_solver, stress_items, sl_str, f_str, "UPlus_B0_Stress")
    b0_dag1 = _eval_dag1_slice(b0_solver, dev_items, sl_dev, f_dev, ext)

    a3_solver, a3_fit = _fit_or_load_base_solver(
        "a3",
        PHASE_U_CACHE_DIR / "uebr_a3_v7_lut_seed2026.pt",
        ext, alu, d_model, device, 2026, tr_items, sl_tr, f_tr,
        epochs=10, batch_size=96, reuse_base_ckpt=reuse,
    )
    a3_cal = a3_solver.calibrate_on_split(cal_items, sl_cal, f_cal)
    a3_dev = evaluate_math_split(a3_solver, dev_items, sl_dev, f_dev, "UPlus_A3Base_BlindDev")
    a3_str = evaluate_math_split(a3_solver, stress_items, sl_str, f_str, "UPlus_A3Base_Stress")
    a3_dag1 = _eval_dag1_slice(a3_solver, dev_items, sl_dev, f_dev, ext)

    arms: Dict[str, Dict[str, Any]] = {
        "B0_base": {
            "fit": b0_fit,
            "cal": b0_cal,
            "blind_dev": b0_dev,
            "blind_dev_stress": b0_str,
            "blind_dev_dag1": b0_dag1,
        },
        "A3_base": {
            "fit": a3_fit,
            "cal": a3_cal,
            "blind_dev": a3_dev,
            "blind_dev_stress": a3_str,
            "blind_dev_dag1": a3_dag1,
        },
    }

    print("\n=== [Phase U+ | Step 2] Single-Axis Ablations on BlindDev & Stress ===", flush=True)
    ablation_specs = (
        ("U1_SoftUnion_Lam0", dict(use_soft_union_null=True, use_plus_reranker=False, use_short_unary_tempering=False, null_logit_penalty=0.0)),
        ("U4_BayesSoftUnion_Lam1", dict(use_soft_union_null=True, use_plus_reranker=False, use_short_unary_tempering=False, null_logit_penalty=1.0)),
        ("U5_BayesSoftUnion_Lam15", dict(use_soft_union_null=True, use_plus_reranker=False, use_short_unary_tempering=False, null_logit_penalty=1.5)),
        ("U6_BayesLam1_OOF_Rerank", dict(use_soft_union_null=True, use_plus_reranker=True, use_short_unary_tempering=False, null_logit_penalty=1.0)),
    )
    fitted_plus: Dict[str, UEBRPlusSolver] = {}
    for arm_name, kw in ablation_specs:
        solver_p = UEBRPlusSolver(
            extractor=ext,
            alu=alu,
            d_model=d_model,
            device=device,
            seed=2026,
            **kw,
        )
        solver_p.copy_base_weights_from(a3_solver)
        cal_p = solver_p.calibrate_on_split(cal_items, sl_cal, f_cal)
        dev_p = evaluate_math_split(solver_p, dev_items, sl_dev, f_dev, f"{arm_name}_BlindDev")
        str_p = evaluate_math_split(solver_p, stress_items, sl_str, f_str, f"{arm_name}_Stress")
        dag1_p = _eval_dag1_slice(solver_p, dev_items, sl_dev, f_dev, ext)
        fitted_plus[arm_name] = solver_p
        arms[arm_name] = {
            "flags": kw,
            "cal": cal_p,
            "blind_dev": dev_p,
            "blind_dev_stress": str_p,
            "blind_dev_dag1": dag1_p,
        }
        print(
            f"  [{arm_name:24s}] BD={dev_p['pass1_pct']:5.2f}% (le3={dev_p['le3_slots']['pass1_pct']:5.2f}%, "
            f"dag1={dag1_p['pass1_pct']:5.2f}%, certP={dev_p['cert_prec_pct']:5.2f}%) | "
            f"Stress={str_p['pass1_pct']:5.2f}%",
            flush=True,
        )

    # Select winner strictly by BlindDev + Stress + le3 + DualCert precision (never touching OOD/Test)
    def _rank_key(name: str) -> tuple[float, float, float, float]:
        r = arms[name]
        bd = float(r["blind_dev"]["pass1_pct"])
        st = float(r["blind_dev_stress"]["pass1_pct"])
        le3 = float(r["blind_dev"]["le3_slots"]["pass1_pct"])
        cp = float(r["blind_dev"]["cert_prec_pct"])
        return (bd + 0.5 * st, le3, cp, bd)

    candidates_u = [n for n, _ in ablation_specs]
    eligible_u = [n for n in candidates_u if float(arms[n]["blind_dev_stress"]["pass1_pct"]) >= 12.5]
    winner_name = max(eligible_u if eligible_u else candidates_u, key=_rank_key)
    winner_solver = fitted_plus[winner_name]
    w_bd = float(arms[winner_name]["blind_dev"]["pass1_pct"])
    w_st = float(arms[winner_name]["blind_dev_stress"]["pass1_pct"])
    b0_bd = float(b0_dev["pass1_pct"])
    b0_st = float(b0_str["pass1_pct"])

    stop_crane_passed = bool(
        (w_bd >= 18.0)
        and (w_bd >= b0_bd + 1.64)  # > 2*sigma (0.82 pp) above B0
        and (w_st >= 12.5)
        and (w_st >= 3.5 * b0_st)
    )
    print(
        f"\n  [Stop-Crane Gate] winner={winner_name} | BD={w_bd:.2f}% (B0={b0_bd:.2f}%) | "
        f"Stress={w_st:.2f}% (B0={b0_st:.2f}%) -> {'PASSED' if stop_crane_passed else 'FAILED'}",
        flush=True,
    )

    out: Dict[str, Any] = {
        "phase": "Phase_U_Plus_Calcite_v7_Reranker_And_SoftUnionNull",
        "protocol": {
            "device": device,
            "d_model": d_model,
            "lut_ckpt": str(lut_ckpt),
            "bptt_steps": 0,
            "matrix_laplacian_gradcheck_max_err": grad_err,
            "two_sigma_blind_dev_pp": 0.82,
            "two_sigma_stress_pp": 0.26,
            "calc_mawps_vault_calls_used": 0,
            "calc_mawps_unique_vault_calls_used": 0,
        },
        "ablation_ladder": arms,
        "winner_arm": winner_name,
        "stop_crane_passed": stop_crane_passed,
        "sealed_calc_mawps_single_shot": {},
        "post_hoc_diagnostic_phase_u_splits": {},
    }

    # Save winning UEBR+ bundle for Stage 2 live Dual-System engine
    bundle_path = save_uebr_plus_bundle(
        Path(args.bundle_out),
        ext,
        winner_solver,
        meta={
            "winner_arm": winner_name,
            "lut_ckpt": str(lut_ckpt),
            "blind_dev_pass1_pct": w_bd,
            "blind_dev_stress_pass1_pct": w_st,
            "theta_epi": float(winner_solver.theta_epi),
            "tau_energy": float(winner_solver.tau_energy),
            "bptt_steps": 0,
        },
    )
    out["bundle_path"] = str(bundle_path)
    out["bundle_bytes"] = int(bundle_path.stat().st_size)

    if stop_crane_passed:
        print("\n=== [Phase U+ | Step 3] Opening BRAND-NEW Sealed 1/1 Vault: MU-NLPC/Calc-mawps ===", flush=True)
        # Collect ALL prior questions (GSM8K train/cal/dev/test + MultiArith + ASDiv-A + SVAMP) for strict dedup
        prior_qs: List[str] = [str(it["question"]) for it in (*tr_items, *cal_items, *dev_items)]
        prior_qs.extend(str(it["question"]) for it in _load_json_or_jsonl(GSM8K_TEST_PATH))
        for p_prior in (MULTIARITH_PATH, ASDIV_PATH, SVAMP_PATH):
            prior_qs.extend(
                str(it["question"]) for it in SingleShotMathVault(p_prior, max_calls=1).read_questions_only()
            )

        full_mawps_p, uniq_mawps_p, dedup_stats = ensure_calc_mawps_vault_files(OOD_MATH_DIR, prior_qs)
        out["sealed_calc_mawps_dedup"] = dedup_stats

        mawps_full_vault = SingleShotMathVault(full_mawps_p, max_calls=1)
        mawps_uniq_vault = SingleShotMathVault(uniq_mawps_p, max_calls=1)
        q_full = mawps_full_vault.read_questions_only()
        q_uniq = mawps_uniq_vault.read_questions_only()
        sl_mf = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in q_full]
        sl_mu = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in q_uniq]

        lut_bundle_m = load_calcite_v7_checkpoint(lut_ckpt, device=device)
        f_mf, _ = extract_calcite_v7_features(
            [str(it["question"]) for it in q_full], sl_mf, ext, lut_ckpt,
            cache_path=PHASE_U_CACHE_DIR / "v7_lut_calc_mawps_full.npz",
            device=device, reuse_cache=reuse, split_tag="v7_lut_calc_mawps_full", loaded_bundle=lut_bundle_m,
        )
        f_mu, _ = extract_calcite_v7_features(
            [str(it["question"]) for it in q_uniq], sl_mu, ext, lut_ckpt,
            cache_path=PHASE_U_CACHE_DIR / "v7_lut_calc_mawps_unique.npz",
            device=device, reuse_cache=reuse, split_tag="v7_lut_calc_mawps_unique", loaded_bundle=lut_bundle_m,
        )
        del lut_bundle_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Single-shot 1/1 open on full & deduplicated Calc-MAWPS
        items_mf = mawps_full_vault.open_once()
        items_mu = mawps_uniq_vault.open_once()
        out["protocol"]["calc_mawps_vault_calls_used"] = int(mawps_full_vault.calls_used)
        out["protocol"]["calc_mawps_unique_vault_calls_used"] = int(mawps_uniq_vault.calls_used)

        for v_label, v_items, v_sl, v_f in (
            ("Calc_MAWPS_Test_Full", items_mf, sl_mf, f_mf),
            ("Calc_MAWPS_Test_Unique", items_mu, sl_mu, f_mu),
        ):
            r_b0 = evaluate_math_split(b0_solver, v_items, v_sl, v_f, f"Sealed_{v_label}_B0")
            r_a3 = evaluate_math_split(a3_solver, v_items, v_sl, v_f, f"Sealed_{v_label}_A3")
            r_up = evaluate_math_split(winner_solver, v_items, v_sl, v_f, f"Sealed_{v_label}_{winner_name}")
            out["sealed_calc_mawps_single_shot"][v_label] = {
                "B0_base": r_b0,
                "A3_base": r_a3,
                winner_name: r_up,
            }
            print(
                f"  [SEALED 1/1 {v_label:22s} n={len(v_items)}] "
                f"B0={r_b0['pass1_pct']:5.2f}% | A3={r_a3['pass1_pct']:5.2f}% | "
                f"{winner_name}={r_up['pass1_pct']:5.2f}% "
                f"(le3: {r_b0['le3_slots']['pass1_pct']:.2f} / {r_a3['le3_slots']['pass1_pct']:.2f} / "
                f"{r_up['le3_slots']['pass1_pct']:.2f}%)",
                flush=True,
            )

        # Clearly labeled post-hoc diagnostics on previously opened Phase U splits (cached .npz)
        print("\n=== [Phase U+ | Step 4] Post-Hoc Diagnostic Checks (Previously Opened Phase U Splits) ===", flush=True)
        diag_specs = (
            ("SVAMP_1000_posthoc", SVAMP_PATH, PHASE_U_CACHE_DIR / "v7_lut_svamp1000.npz"),
            ("ASDiv_A_posthoc", ASDIV_PATH, PHASE_U_CACHE_DIR / "v7_lut_asdiv2078.npz"),
            ("MultiArith_600_posthoc", MULTIARITH_PATH, PHASE_U_CACHE_DIR / "v7_lut_multiarith600.npz"),
            ("GSM8K_Test_1319_posthoc", GSM8K_TEST_PATH, PHASE_U_CACHE_DIR / "v7_lut_gsm8k_test1319.npz"),
        )
        for d_name, d_path, c_path in diag_specs:
            d_items = (
                _load_json_or_jsonl(d_path)
                if d_path.suffix == ".jsonl"
                else SingleShotMathVault(d_path, max_calls=1).open_once()
            )
            d_sl = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in d_items]
            d_f, _ = extract_calcite_v7_features(
                [str(it["question"]) for it in d_items], d_sl, ext, lut_ckpt,
                cache_path=c_path, device=device, reuse_cache=True, split_tag=d_name,
            )
            r_b0 = evaluate_math_split(b0_solver, d_items, d_sl, d_f, f"PostHoc_{d_name}_B0")
            r_a3 = evaluate_math_split(a3_solver, d_items, d_sl, d_f, f"PostHoc_{d_name}_A3")
            r_up = evaluate_math_split(winner_solver, d_items, d_sl, d_f, f"PostHoc_{d_name}_{winner_name}")
            out["post_hoc_diagnostic_phase_u_splits"][d_name] = {
                "post_hoc_note": "Already opened 1/1 in Phase U; reported strictly as diagnostic comparison.",
                "B0_base": r_b0,
                "A3_base": r_a3,
                winner_name: r_up,
            }
            print(
                f"  [Post-Hoc {d_name:24s}] B0={r_b0['pass1_pct']:5.2f}% | A3={r_a3['pass1_pct']:5.2f}% | "
                f"{winner_name}={r_up['pass1_pct']:5.2f}% "
                f"(le3: {r_b0['le3_slots']['pass1_pct']:.2f} / {r_a3['le3_slots']['pass1_pct']:.2f} / "
                f"{r_up['le3_slots']['pass1_pct']:.2f}% | certP: {r_a3['cert_prec_pct']:.1f} -> {r_up['cert_prec_pct']:.1f}%)",
                flush=True,
            )

    out["protocol"]["elapsed_sec"] = round(time.perf_counter() - t_all0, 2)
    save_json_atomic(Path(args.out_json), out)
    print(f"\nSaved Phase U+ results -> {args.out_json} (elapsed={out['protocol']['elapsed_sec']}s)", flush=True)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase U+ no-BPTT UEBR Reranker & Soft-Union-Null runner.")
    p.add_argument("--lut-ckpt", type=Path, default=DEFAULT_LUT_CKPT)
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    p.add_argument("--bundle-out", type=Path, default=DEFAULT_BUNDLE_PT)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-reuse-cache", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_phase_u_plus(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
