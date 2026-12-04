"""CPU-safe unit tests for Phase U (`scripts/phase_u/run_phase_u_v7_system2.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from calcite_v7 import (
    CalciteV7LM,
    apply_v7_ternary_qat,
    build_calcite_v7_r4_config,
    pack_v7_model_2bit_lut,
)
from experiments.cram_gsm8k.slot_extractor import TrainInducedQuantityExtractor
from experiments.cram_gsm8k.spherical_alu import SphericalBase10RegisterALU
from experiments.uebr_system2.tier1_gaq_extractor import SingleShotMathVault
from experiments.uebr_system2.uebr_graph_solver import UEBROpenGraphSolver
from run_phase_j_uebr_benchmark import _verify_all_live_grads
from scripts.phase_u.run_phase_u_v7_system2 import (
    extract_calcite_v7_features_from_model,
)


def _make_sample_math_items() -> list[dict[str, str]]:
    return [
        {
            "question": "Alice has 12 apples and buys 5 more apples. How many apples does Alice have?",
            "answer": "12 + 5 = 17\n#### 17",
        },
        {
            "question": "Bob owns 20 books and gives 7 books to Sam. How many books remain?",
            "answer": "20 - 7 = 13\n#### 13",
        },
        {
            "question": "A box holds 6 pencils. If Carla buys 4 boxes, how many pencils does she have?",
            "answer": "6 * 4 = 24\n#### 24",
        },
    ]


def test_calcite_v7_feature_extraction_fp32_and_packed_2bit_lut() -> None:
    cfg = build_calcite_v7_r4_config(
        "r4_puredp_ptrv6", "S2_25M", store_max_entries=16, smoke=True
    )
    cfg.use_fast_kernels = False
    model_fp = CalciteV7LM(cfg).cpu().float().eval()

    items = _make_sample_math_items()
    ext = TrainInducedQuantityExtractor()
    ext.fit(items)
    qs = [it["question"] for it in items]
    slots = [ext.extract_slots(q, include_aux_consts=True)[0] for q in qs]

    feats_fp, st_fp = extract_calcite_v7_features_from_model(
        model_fp, cfg, qs, slots, ext, device="cpu", batch_size=2, split_tag="test_fp"
    )
    assert len(feats_fp) == len(items)
    assert st_fp["d_model"] == cfg.d_model
    for f, sl in zip(feats_fp, slots):
        assert f["h_num"].shape == (len(sl), cfg.d_model)
        assert f["h_post"].shape == (len(sl), cfg.d_model)
        assert f["h_q"].shape == (cfg.d_model,)
        assert np.isfinite(f["h_num"]).all()
        assert np.isfinite(f["h_q"]).all()
        assert np.isfinite(float(f["u_risk"]))

    # Packed 2-bit LUT model extraction parity on shapes & finiteness
    apply_v7_ternary_qat(model_fp)
    model_lut = pack_v7_model_2bit_lut(model_fp).cpu().eval()
    feats_lut, st_lut = extract_calcite_v7_features_from_model(
        model_lut, cfg, qs, slots, ext, device="cpu", batch_size=2, split_tag="test_lut"
    )
    assert len(feats_lut) == len(items)
    assert st_lut["d_model"] == cfg.d_model
    for f, sl in zip(feats_lut, slots):
        assert f["h_num"].shape == (len(sl), cfg.d_model)
        assert np.isfinite(f["h_num"]).all()
        assert np.isfinite(float(f["u_risk"]))


def test_uebr_solver_d_model_448_live_grads_zero_bptt() -> None:
    gsm_path = Path(__file__).resolve().parents[1] / "benchmarks" / "gsm8k" / "train.jsonl"
    assert gsm_path.is_file(), f"Missing {gsm_path}"
    with open(gsm_path, "r", encoding="utf-8") as f:
        items = [json.loads(line) for _, line in zip(range(24), f) if line.strip()]

    ext = TrainInducedQuantityExtractor()
    ext.fit(items)
    slots = [ext.extract_slots(it["question"], include_aux_consts=True)[0] for it in items]

    d_model = 448
    rng = np.random.default_rng(2026)
    feats = []
    for sl in slots:
        k = len(sl)
        feats.append(
            {
                "h_num": rng.standard_normal((k, d_model)).astype(np.float32),
                "h_post": rng.standard_normal((k, d_model)).astype(np.float32),
                "h_q": rng.standard_normal((d_model,)).astype(np.float32),
                "u_slots": np.full((k,), 0.4, dtype=np.float32),
                "varent_slots": np.full((k,), 0.2, dtype=np.float32),
                "u_prob": 0.45,
                "varent_q": 0.25,
                "u_risk": 0.4625,
                "beam_plans": [],
            }
        )

    alu = SphericalBase10RegisterALU(d_sub=15, num_digits=12, seed=3301)
    solver = UEBROpenGraphSolver(
        extractor=ext,
        alu=alu,
        d_model=d_model,
        device="cpu",
        seed=2026,
        use_birkhoff_qap=True,
        use_rlns_and_null=True,
        use_gaq_bridge=True,
        use_spd_laplacian=True,
    )
    fit_st = solver.fit_bptt_free(items, slots, feats, epochs=1, batch_size=12, lr=0.006)
    assert float(fit_st["laplacian_min_eig"]) > 0.0
    assert float(fit_st["epc_max_err"]) < 1e-4
    live_p, tot_p = _verify_all_live_grads(solver, items, slots, feats)
    assert live_p == tot_p and tot_p > 0


def test_single_shot_math_vault_max_calls_enforced(tmp_path: Path) -> None:
    vault_file = tmp_path / "mini_vault.json"
    vault_file.write_text(
        json.dumps([{"ID": "q1", "question": "2 + 2?", "answer_val": 4.0}]),
        encoding="utf-8",
    )
    v = SingleShotMathVault(vault_file, max_calls=1)
    qs = v.read_questions_only()
    assert len(qs) == 1 and "answer_val" not in qs[0] and v.calls_used == 0
    full = v.open_once()
    assert len(full) == 1 and float(full[0]["answer_val"]) == 4.0 and v.calls_used == 1
    with pytest.raises(RuntimeError, match="SingleShotMathVault violation"):
        v.open_once()


def test_phase_u_clears_anchor_cache_between_feature_sources() -> None:
    """Regression test preventing `_ANCHOR_TRAIN_CACHE` hash collision between LUT/BF16/No-LM."""
    from pathlib import Path as _P

    src = (_P(__file__).resolve().parents[1] / "scripts" / "phase_u" / "run_phase_u_v7_system2.py").read_text(
        encoding="utf-8"
    )
    assert "_ANCHOR_TRAIN_CACHE.clear()" in src
    assert src.count("_ANCHOR_TRAIN_CACHE.clear()") >= 2
