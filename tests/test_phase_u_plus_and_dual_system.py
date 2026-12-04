"""CPU-safe unit tests for Phase U+ (`UEBRPlusSolver`) and Live Dual-System Engine."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from calcite_v7 import (
    CalciteV7LM,
    CalciteV7StreamEngine,
    apply_v7_ternary_qat,
    build_calcite_v7_r4_config,
    pack_v7_model_2bit_lut,
)
from experiments.cram_gsm8k.slot_extractor import TrainInducedQuantityExtractor
from experiments.cram_gsm8k.spherical_alu import SphericalBase10RegisterALU
from experiments.uebr_system2.tier1_gaq_extractor import SingleShotMathVault
from experiments.uebr_system2.uebr_graph_solver import _ANCHOR_TRAIN_CACHE
from scripts.calcite_v7_dual_system import (
    CalciteV7DualSystemEngine,
    extract_streaming_sys2_features,
)
from scripts.phase_u.run_phase_u_v7_system2 import extract_calcite_v7_features_from_model
from scripts.phase_u.uebr_reranker import (
    UEBRPlusSolver,
    deduplicate_calc_mawps_items,
    load_uebr_plus_bundle,
    save_uebr_plus_bundle,
)


def _tiny_math_train_items() -> list[dict[str, str]]:
    return [
        {
            "question": "Alice has 12 apples and buys 5 more apples. How many apples does Alice have?",
            "answer": "12 + 5 = <<12+5=17>>17.\n#### 17",
        },
        {
            "question": "Bob had 20 stickers and gave 7 stickers away. How many stickers remain?",
            "answer": "20 - 7 = <<20-7=13>>13.\n#### 13",
        },
        {
            "question": "A box holds 6 pencils. If Carla buys 4 boxes, how many pencils does she have?",
            "answer": "6 * 4 = <<6*4=24>>24.\n#### 24",
        },
        {
            "question": "Dan has 36 candies to share among 4 friends. How many candies per friend?",
            "answer": "36 / 4 = <<36/4=9>>9.\n#### 9",
        },
        {
            "question": "Eva had 15 coins. She found 9 more coins and spent 4 coins. How many coins now?",
            "answer": "15 + 9 = <<15+9=24>>24. 24 - 4 = <<24-4=20>>20.\n#### 20",
        },
        {
            "question": "Frank buys 3 notebooks at 8 dollars each and 1 pen for 2 dollars. Total cost?",
            "answer": "3 * 8 = <<3*8=24>>24. 24 + 2 = <<24+2=26>>26.\n#### 26",
        },
    ]


def _make_smoke_v7_lut() -> tuple[CalciteV7LM, CalciteV7StreamEngine]:
    torch.manual_seed(2026)
    cfg = build_calcite_v7_r4_config(
        "r4_puredp_ptrv6", "S1_5M", store_max_entries=32, smoke=True
    )
    cfg.store_max_entries = 32
    cfg.use_fast_kernels = False
    base = CalciteV7LM(cfg).cpu().float().eval()
    base.set_fast_kernels(False)
    apply_v7_ternary_qat(base)
    model = pack_v7_model_2bit_lut(base).eval()
    engine = CalciteV7StreamEngine(model, use_cuda_graph=False)
    return model, engine


def test_streaming_vs_batch_sys2_feature_parity() -> None:
    model, engine = _make_smoke_v7_lut()
    items = _tiny_math_train_items()
    ext = TrainInducedQuantityExtractor()
    ext.fit(items)
    q_text = items[4]["question"]
    slots, _, _ = ext.extract_slots(q_text, include_aux_consts=True)

    batch_feats, _ = extract_calcite_v7_features_from_model(
        model, model.cfg, [q_text], [slots], ext, device="cpu", batch_size=1
    )
    stream_feat, st_live, _, _ = extract_streaming_sys2_features(engine, q_text, slots, ext)

    bf = batch_feats[0]
    for key in ("h_num", "h_post", "h_q"):
        diff = float(np.max(np.abs(np.asarray(bf[key]) - np.asarray(stream_feat[key]))))
        assert diff < 1e-4, f"Streaming vs batch mismatch on `{key}`: {diff:.3e}"
    for skey in ("u_prob", "varent_q", "u_risk"):
        assert abs(float(bf[skey]) - float(stream_feat[skey])) < 1e-4

    # Verify O(1) RAM invariance on longer input
    long_q = q_text + " Extra neutral context sentence about gardens and clouds." * 6
    slots_l, _, _ = ext.extract_slots(long_q, include_aux_consts=True)
    _, st_long, _, _ = extract_streaming_sys2_features(engine, long_q, slots_l, ext)
    assert st_live.memory_bytes() == st_long.memory_bytes()


def test_soft_union_null_preserves_full_candidates_and_reranker_roundtrip(tmp_path: Path) -> None:
    model, _ = _make_smoke_v7_lut()
    items = _tiny_math_train_items() * 3
    ext = TrainInducedQuantityExtractor()
    ext.fit(items)
    sl_list = [ext.extract_slots(it["question"], include_aux_consts=True)[0] for it in items]
    feats, _ = extract_calcite_v7_features_from_model(
        model, model.cfg, [it["question"] for it in items], sl_list, ext, device="cpu", batch_size=4
    )

    alu = SphericalBase10RegisterALU(d_sub=15, num_digits=12, seed=3301)
    _ANCHOR_TRAIN_CACHE.clear()
    solver = UEBRPlusSolver(
        extractor=ext,
        alu=alu,
        d_model=int(model.cfg.d_model),
        device="cpu",
        seed=2026,
        use_soft_union_null=True,
        use_plus_reranker=True,
        null_logit_penalty=1.25,
    )
    solver.fit_bptt_free(items, sl_list, feats, epochs=2, batch_size=6, lr=0.006)
    cal_st = solver.calibrate_on_split(items[:6], sl_list[:6], feats[:6])
    assert cal_st["plus_rerank_weights"][0] >= 0.40

    # Force strictly 1 grounded slot > 0.78 and >= 2 grounded slots <= 0.78 so the
    # `2 <= len(act_gr) < len(gr_idx)` BayesSoftUnionNull merge + penalty branch runs.
    class _PartialNullPrior(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = torch.full((x.shape[0], 1), -5.0, dtype=x.dtype, device=x.device)
            if x.shape[0] >= 3:
                out[2, 0] = 5.0
            return out

    q3 = items[4]["question"]  # 3 explicit slots: 15, 9, 4
    s3 = sl_list[4]
    f3 = feats[4]
    orig_null_net = solver.ebm.null_prior_net
    solver.ebm.null_prior_net = _PartialNullPrior()
    try:
        cands_union, _ = solver._assemble_and_score_candidates(q3, s3, f3, _allow_null_proj=True)
        cands_full, _ = solver._assemble_and_score_candidates(q3, s3, f3, _allow_null_proj=False)
    finally:
        solver.ebm.null_prior_net = orig_null_net

    full_steps = {c["steps"] for c in cands_full}
    union_steps = {c["steps"] for c in cands_union}
    assert full_steps.issubset(union_steps), "SoftUnionNull dropped full-slot candidates!"
    assert any(float(c.get("from_null_prune", 0.0)) == 1.0 for c in cands_union), (
        "SoftUnionNull merge branch did not produce null-pruned candidates!"
    )
    assert any(float(c.get("null_pen", 0.0)) > 0.0 for c in cands_union), (
        "BayesSoftUnionNull did not apply positive null_logit_penalty to dropped-slot DAGs!"
    )

    # Bundle save/load exact parity including null_logit_penalty
    b_path = save_uebr_plus_bundle(tmp_path / "uebr_plus.pt", ext, solver, meta={"test": True})
    ext2, solver2, meta2 = load_uebr_plus_bundle(b_path, device="cpu")
    assert meta2["test"] is True
    assert abs(solver2.null_logit_penalty - 1.25) < 1e-9
    out1 = solver.solve_blind(q3, slots=s3, lm_feat=f3)
    out2 = solver2.solve_blind(q3, slots=ext2.extract_slots(q3, include_aux_consts=True)[0], lm_feat=f3)
    assert out1["pred_pass1"] == out2["pred_pass1"]
    assert abs(float(out1["e_cert"]) - float(out2["e_cert"])) < 1e-6


def test_dual_system_online_trigger_prose_vs_math_and_dualcert() -> None:
    model, engine = _make_smoke_v7_lut()
    items = _tiny_math_train_items() * 2
    ext = TrainInducedQuantityExtractor()
    ext.fit(items)
    sl_list = [ext.extract_slots(it["question"], include_aux_consts=True)[0] for it in items]
    feats, _ = extract_calcite_v7_features_from_model(
        model, model.cfg, [it["question"] for it in items], sl_list, ext, device="cpu", batch_size=4
    )
    alu = SphericalBase10RegisterALU(d_sub=15, num_digits=12, seed=3301)
    _ANCHOR_TRAIN_CACHE.clear()
    solver = UEBRPlusSolver(
        extractor=ext, alu=alu, d_model=int(model.cfg.d_model), device="cpu", seed=2026
    )
    solver.fit_bptt_free(items, sl_list, feats, epochs=1, batch_size=6, lr=0.006)
    solver.calibrate_on_split(items[:6], sl_list[:6], feats[:6])

    dual = CalciteV7DualSystemEngine(engine, ext, solver, trigger_u_risk=0.0)

    # 1. Plain prose -> skips System-2 completely
    r_prose = dual.respond("The sky above Paris is blue.", mode="auto", max_new_bytes=6)
    assert r_prose["route"] == "system1_prose"
    assert r_prose["system2_triggered"] is False
    assert r_prose["generation"]["n_gen_bytes"] == 6

    # 2. Math prompt with permissive DualCert -> certified System-2 path
    solver.theta_epi = 100.0
    solver.tau_energy = 100.0
    r_cert = dual.respond(items[0]["question"], mode="auto", max_new_bytes=6)
    assert r_cert["route"] == "system2_certified"
    assert r_cert["system2_triggered"] is True
    assert r_cert["dual_certified"] is True
    assert float(r_cert["norm_drift"]) < 1e-6

    # 3. Math prompt with strict DualCert -> explicit abstain + System-1 fallback
    solver.tau_energy = -100.0
    r_rej = dual.respond(items[0]["question"], mode="auto", max_new_bytes=6)
    assert r_rej["route"] == "system2_abstain_fallback"
    assert r_rej["dual_certified"] is False
    assert r_rej["abstain_reason"] == "dual_cert_rejected"
    assert r_rej["generation"]["n_gen_bytes"] == 6


def test_calc_mawps_dedup_and_single_shot_vault(tmp_path: Path) -> None:
    rows = [
        {"id": "1", "question": "Dan found 56 seashells and gave 22 away. How many left?", "result_float": 34.0},
        {"id": "2", "question": "Tom had 10 apples and bought 5 more. Total?", "result_float": 15.0},
    ]
    prior = ["Dan found 56 seashells and gave 22 away. How many left?"]
    full_i, uniq_i, stats = deduplicate_calc_mawps_items(rows, prior)
    assert stats == {"full_count": 2, "unique_count": 1, "overlap_excluded": 1}
    assert len(full_i) == 2 and len(uniq_i) == 1

    vp = tmp_path / "vault.json"
    vp.write_text(json.dumps(uniq_i), encoding="utf-8")
    vault = SingleShotMathVault(vp, max_calls=1)
    assert len(vault.read_questions_only()) == 1
    assert vault.calls_used == 0
    opened = vault.open_once()
    assert len(opened) == 1 and vault.calls_used == 1
    with pytest.raises(RuntimeError):
        vault.open_once()


def test_infer_cli_system2_flag_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.infer_calcite_v7 import main as infer_main

    model, _ = _make_smoke_v7_lut()
    ckpt_p = tmp_path / "smoke_lut.pt"
    torch.save(
        {
            "cfg": asdict(model.cfg),
            "packed_2bit_lut": True,
            "state_dict": model.state_dict(),
            "meta": {"tier": "S1_5M_smoke"},
        },
        ckpt_p,
    )
    items = _tiny_math_train_items()
    ext = TrainInducedQuantityExtractor()
    ext.fit(items)
    alu = SphericalBase10RegisterALU(d_sub=15, num_digits=12, seed=3301)
    solver = UEBRPlusSolver(
        extractor=ext, alu=alu, d_model=int(model.cfg.d_model), device="cpu", seed=2026
    )
    bundle_p = save_uebr_plus_bundle(tmp_path / "sys2.pt", ext, solver)

    rc = infer_main(
        [
            "--ckpt",
            str(ckpt_p),
            "--device",
            "cpu",
            "--ring",
            "32",
            "--system2",
            str(bundle_p),
            "--prompt",
            "Hello world",
            "--max-new-bytes",
            "6",
            "--json",
        ]
    )
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["dual_system"]["route"] == "system1_prose"

    # Fail fast when --system2 is passed without --prompt (no silent fallback to System-1 REPL)
    with pytest.raises(ValueError, match="--system2"):
        infer_main(["--ckpt", str(ckpt_p), "--device", "cpu", "--system2", str(bundle_p)])

    # Fail fast on negative or NaN --sys2-trigger
    with pytest.raises(ValueError, match="--sys2-trigger"):
        infer_main(
            [
                "--ckpt",
                str(ckpt_p),
                "--device",
                "cpu",
                "--system2",
                str(bundle_p),
                "--prompt",
                "Hi",
                "--sys2-trigger",
                "-0.5",
            ]
        )
    with pytest.raises(ValueError, match="--sys2-trigger"):
        infer_main(
            [
                "--ckpt",
                str(ckpt_p),
                "--device",
                "cpu",
                "--system2",
                str(bundle_p),
                "--prompt",
                "Hi",
                "--sys2-trigger",
                "nan",
            ]
        )
