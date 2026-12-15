"""
Zero-Cheat CPU Unit & Parity Gate for Phase Z3 (`Calcite-Hybrid v1`)
(`tests/test_phase_z3_hybrid_critic.py`).

Verifies:
  1. Pure dense-tensor neural core (`0` `re`/`ast` imports in `scripts/phase_z3/hybrid_critic_core.py`).
  2. Exact `< 1e-10` FP64 parity between `score_candidates_batch(...)` and `O(1)` prefix-cloned
     `score_problem_candidates_o1(...)` for BOTH `single_ebm` and `factorized_ebm` (with & without
     `use_v7_grounding=True` compositional DAG operand binding).
  3. Zero cross-candidate leakage: mutating candidate `k != j` changes candidate `j`'s energy by `0.0`.
  4. `100%` live finite gradients across all 4 ablation modes (`H1 BagOfSteps`, `H2 SingleEBM`,
     `H3 Factorized ByteOnly`, `H4 Factorized V7Grounded`).
  5. Edge-case guards: `K = 0` candidates, `L_b = 0` bytes, `O(1)` `state_kb_per_branch` invariance
     as `K` scales `1 -> 16`.
  6. OOF fusion weight & DualCert calibration (`fit_oof_fusion_alpha_and_cert`) strictly on `cal`.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from scripts.phase_z3.candidate_pools import (
    blend_uebr_and_critic,
    compute_b0_control_scores,
    eval_scores_on_pool,
    fit_oof_fusion_alpha_and_cert,
    pack_single_problem_tensors,
    render_dag_step_strings,
    split_question_sentences,
)
from scripts.phase_z3.compact_ebm_critic import (
    N_COMPACT_STEP_FEATS,
    CompactEBMCriticConfig,
    CompactTrajectoryEBM,
)
from scripts.phase_z3.hybrid_critic_core import (
    N_NUM_FEATS,
    CalciteHybridCritic,
    CalciteHybridCriticConfig,
)
from scripts.phase_z3.run_phase_z3_v2_compact import pack_compact_problem_tensors


ROOT_DIR = Path(__file__).resolve().parents[1]


def _make_tiny_cfg(
    mode: str = "factorized_ebm",
    use_v7_grounding: bool = False,
) -> CalciteHybridCriticConfig:
    return CalciteHybridCriticConfig(
        mode=mode,  # type: ignore[arg-type]
        use_v7_grounding=use_v7_grounding,
        use_stop_head=True,
        d_latent=64,
        d_model=64,
        n_layers=2,
        mem_heads=2,
        mem_dim=16,
        n_h=2,
        d_ff=128,
        alpha_rank=8,
        out_gate_rank=8,
        dp_block_size=4,
        enc_dim=48,
        enc_queries=4,
        max_q_bytes=48,
        max_step_bytes=48,
        v7_d_model=32,
        energy_hidden=64,
        dropout=0.0,
        use_fast_kernels=False,
    )


def _make_synth_batch(
    B: int = 2,
    K: int = 5,
    M_q: int = 4,
    S: int = 3,
    L_b: int = 32,
    N_sl: int = 6,
    v7_d: int = 32,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    q_bytes = torch.randint(32, 122, (B, M_q, L_b), generator=g)
    q_mask = torch.ones((B, M_q), dtype=torch.bool)
    q_mask[:, -1] = False
    q_bytes[:, -1] = 0

    step_bytes = torch.randint(32, 122, (B, K, S, L_b), generator=g)
    step_mask = torch.ones((B, K, S), dtype=torch.bool)
    step_mask[:, -1, -1] = False
    step_bytes[:, -1, -1] = 0
    cand_mask = torch.ones((B, K), dtype=torch.bool)

    step_ops = torch.randint(0, 4, (B, K, S), generator=g)
    step_a = torch.zeros((B, K, S), dtype=torch.long)
    step_b = torch.zeros((B, K, S), dtype=torch.long)
    for t in range(S):
        step_a[:, :, t] = torch.randint(0, N_sl + t, (B, K), generator=g)
        step_b[:, :, t] = torch.randint(0, N_sl + t, (B, K), generator=g)
    step_num_feats = torch.randn((B, K, S, N_NUM_FEATS), generator=g)
    v7_hq = torch.randn((B, v7_d), generator=g)
    v7_slot_vecs = torch.randn((B, N_sl, v7_d * 2), generator=g)
    return {
        "q_bytes": q_bytes,
        "q_mask": q_mask,
        "step_bytes": step_bytes,
        "step_mask": step_mask,
        "cand_mask": cand_mask,
        "step_ops": step_ops,
        "step_a": step_a,
        "step_b": step_b,
        "step_num_feats": step_num_feats,
        "v7_hq": v7_hq,
        "v7_slot_vecs": v7_slot_vecs,
    }


def test_z3_1_pure_neural_core_zero_symbolic_imports() -> None:
    src = (ROOT_DIR / "scripts" / "phase_z3" / "hybrid_critic_core.py").read_text(encoding="utf-8")
    for bad in ("import re", "import ast", "from re ", "from ast "):
        assert bad not in src, f"Forbidden symbolic import `{bad}` found in hybrid_critic_core.py"


def test_z3_2_fp64_exact_o1_prefix_clone_parity() -> None:
    """Verify `< 1e-10` FP64 exact parity between unrolled batch scoring and O(1) prefix-cloned inference."""
    for mode, v7_g in (
        ("single_ebm", False),
        ("factorized_ebm", False),
        ("factorized_ebm", True),
    ):
        torch.manual_seed(123)
        cfg = _make_tiny_cfg(mode=mode, use_v7_grounding=v7_g)
        model = CalciteHybridCritic(cfg).double().eval()
        batch = _make_synth_batch(B=1, K=6, M_q=4, S=4, L_b=24, N_sl=5, v7_d=32, seed=99)

        with torch.no_grad():
            b_out = model.score_candidates_batch(
                batch["q_bytes"],
                batch["q_mask"],
                batch["step_bytes"],
                batch["step_mask"],
                step_ops=batch["step_ops"],
                step_a=batch["step_a"],
                step_b=batch["step_b"],
                step_num_feats=batch["step_num_feats"].double(),
                v7_hq=batch["v7_hq"].double(),
                v7_slot_vecs=batch["v7_slot_vecs"].double(),
            )
            o1_out = model.score_problem_candidates_o1(
                batch["q_bytes"][0],
                batch["q_mask"][0],
                batch["step_bytes"][0],
                batch["step_mask"][0],
                step_ops_k=batch["step_ops"][0],
                step_a_k=batch["step_a"][0],
                step_b_k=batch["step_b"][0],
                step_num_feats_k=batch["step_num_feats"][0].double(),
                v7_hq_1=batch["v7_hq"][0].double(),
                v7_slot_vecs_1=batch["v7_slot_vecs"][0].double(),
            )

        for key in ("e_total", "e_compat", "e_causal", "e_stop"):
            err = float((b_out[key][0] - o1_out[key]).abs().max().item())
            assert err < 1e-10, f"FP64 O(1) parity failed for mode={mode}, v7={v7_g}, {key}: err={err}"


def test_z3_3_zero_cross_candidate_leakage_and_o1_ram_invariance() -> None:
    torch.manual_seed(7)
    cfg = _make_tiny_cfg(mode="factorized_ebm", use_v7_grounding=True)
    model = CalciteHybridCritic(cfg).eval()
    b1 = _make_synth_batch(B=1, K=8, M_q=4, S=3, L_b=24, N_sl=5, v7_d=32, seed=11)

    with torch.no_grad():
        r1 = model.score_problem_candidates_o1(
            b1["q_bytes"][0],
            b1["q_mask"][0],
            b1["step_bytes"][0],
            b1["step_mask"][0],
            step_ops_k=b1["step_ops"][0],
            step_a_k=b1["step_a"][0],
            step_b_k=b1["step_b"][0],
            step_num_feats_k=b1["step_num_feats"][0],
            v7_hq_1=b1["v7_hq"][0],
            v7_slot_vecs_1=b1["v7_slot_vecs"][0],
        )
        # Mutate candidate #3..#7 radically; candidates #0..#2 must remain bit-identical!
        sb_mut = b1["step_bytes"][0].clone()
        sb_mut[3:] = 42
        r2 = model.score_problem_candidates_o1(
            b1["q_bytes"][0],
            b1["q_mask"][0],
            sb_mut,
            b1["step_mask"][0],
            step_ops_k=b1["step_ops"][0],
            step_a_k=b1["step_a"][0],
            step_b_k=b1["step_b"][0],
            step_num_feats_k=b1["step_num_feats"][0],
            v7_hq_1=b1["v7_hq"][0],
            v7_slot_vecs_1=b1["v7_slot_vecs"][0],
        )
        diff = float((r1["e_total"][:3] - r2["e_total"][:3]).abs().max().item())
        assert diff == 0.0, f"Cross-candidate leakage detected: diff={diff}"

        # O(1) memory per branch invariant across K=1 vs K=8
        r_k1 = model.score_problem_candidates_o1(
            b1["q_bytes"][0],
            b1["q_mask"][0],
            b1["step_bytes"][0, :1],
            b1["step_mask"][0, :1],
            step_ops_k=b1["step_ops"][0, :1],
            step_a_k=b1["step_a"][0, :1],
            step_b_k=b1["step_b"][0, :1],
            step_num_feats_k=b1["step_num_feats"][0, :1],
            v7_hq_1=b1["v7_hq"][0],
            v7_slot_vecs_1=b1["v7_slot_vecs"][0],
        )
        assert r_k1["state_kb_per_branch"] == r1["state_kb_per_branch"] and r1["state_kb_per_branch"] > 0.0


def test_z3_4_all_four_arms_100pct_live_finite_grads() -> None:
    """Every trainable parameter in H1/H2/H3/H4 must receive live, finite, non-zero gradients."""
    for mode, v7_g in (
        ("bag_of_steps", False),
        ("single_ebm", False),
        ("factorized_ebm", False),
        ("factorized_ebm", True),
    ):
        torch.manual_seed(2026)
        cfg = _make_tiny_cfg(mode=mode, use_v7_grounding=v7_g)
        model = CalciteHybridCritic(cfg).train()
        batch = _make_synth_batch(B=3, K=6, M_q=4, S=3, L_b=24, N_sl=5, v7_d=32, seed=5)
        loss, metrics = model.compute_training_loss(
            batch["q_bytes"],
            batch["q_mask"],
            batch["step_bytes"],
            batch["step_mask"],
            batch["cand_mask"],
            step_ops=batch["step_ops"],
            step_a=batch["step_a"],
            step_b=batch["step_b"],
            step_num_feats=batch["step_num_feats"],
            v7_hq=batch["v7_hq"],
            v7_slot_vecs=batch["v7_slot_vecs"],
        )
        assert torch.isfinite(loss), f"Non-finite loss for mode={mode}, v7={v7_g}"
        loss.backward()
        dead = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max().item()) == 0.0:
                dead.append(name)
        assert not dead, f"Dead/non-finite grads in mode={mode}, v7={v7_g}: {dead}"
        assert "loss_list" in metrics and "energy_gap" in metrics


def test_z3_5_edge_guards_zero_candidates_and_pack_roundtrip() -> None:
    cfg = _make_tiny_cfg(mode="factorized_ebm", use_v7_grounding=True)
    model = CalciteHybridCritic(cfg).eval()
    rec = {
        "question": "Alice has 12 apples. She gives 5 apples away. How many remain?",
        "q_sents": split_question_sentences("Alice has 12 apples. She gives 5 apples away. How many remain?"),
        "gt": 7.0,
        "gt_dag": ((1, 0, 1),),
        "slots": [
            {"val": 12.0, "kind": "EXPLICIT", "left": "alice has", "right": "apples"},
            {"val": 5.0, "kind": "EXPLICIT", "left": "she gives", "right": "apples away"},
        ],
        "ng_slots": 2,
        "u_risk": 0.9,
        "h_q": np.zeros((32,), dtype=np.float16),
        "h_num": np.zeros((2, 32), dtype=np.float16),
        "h_post": np.zeros((2, 32), dtype=np.float16),
    }
    strs, nfs = render_dag_step_strings(((1, 0, 1),), rec["slots"])
    assert len(strs) == 1 and "= 7" in strs[0] and len(nfs[0]) == N_NUM_FEATS

    # K = 0, S = 0, M_q = 0, and L_b = 0 edge guards
    p0 = pack_single_problem_tensors(rec, [], max_q_sents=4, max_q_bytes=48, max_steps=3, max_step_bytes=48, max_slots=6, v7_d_model=32)
    r0 = model.score_problem_candidates_o1(
        p0["q_bytes"], p0["q_mask"], p0["step_bytes"], p0["step_mask"],
        step_ops_k=p0["step_ops"], step_a_k=p0["step_a"], step_b_k=p0["step_b"],
        step_num_feats_k=p0["step_num_feats"], v7_hq_1=p0["v7_hq"], v7_slot_vecs_1=p0["v7_slot_vecs"],
    )
    assert r0["e_total"].numel() == 0

    r_s0 = model.score_problem_candidates_o1(
        p0["q_bytes"], p0["q_mask"], torch.zeros((2, 0, 48), dtype=torch.long), torch.zeros((2, 0), dtype=torch.bool),
    )
    assert r_s0["e_total"].shape == (2,) and torch.isfinite(r_s0["e_total"]).all()
    r_mq0 = model.score_problem_candidates_o1(
        torch.zeros((0, 48), dtype=torch.long), torch.zeros((0,), dtype=torch.bool),
        torch.zeros((2, 2, 48), dtype=torch.long), torch.ones((2, 2), dtype=torch.bool),
    )
    assert r_mq0["e_total"].shape == (2,) and torch.isfinite(r_mq0["e_total"]).all()
    r_lb0 = model.score_problem_candidates_o1(
        torch.zeros((2, 0), dtype=torch.long), torch.ones((2,), dtype=torch.bool),
        torch.zeros((2, 2, 0), dtype=torch.long), torch.ones((2, 2), dtype=torch.bool),
        step_ops_k=torch.zeros((2, 2), dtype=torch.long),
        step_a_k=torch.zeros((2, 2), dtype=torch.long),
        step_b_k=torch.zeros((2, 2), dtype=torch.long),
        step_num_feats_k=torch.zeros((2, 2, N_NUM_FEATS), dtype=torch.float32),
        v7_hq_1=p0["v7_hq"],
        v7_slot_vecs_1=p0["v7_slot_vecs"],
    )
    assert r_lb0["e_total"].shape == (2,) and torch.isfinite(r_lb0["e_total"]).all()

    # Raw slot >= max_slots must NEVER alias intermediate step node `max_slots + r`!
    rec_many = {
        "q_sents": ["q"],
        "slots": [{"val": float(i), "left": "", "right": ""} for i in range(18)],
        "h_q": np.zeros((32,), dtype=np.float16),
        "h_num": np.zeros((18, 32), dtype=np.float16),
        "h_post": np.zeros((18, 32), dtype=np.float16),
    }
    pk_many = pack_single_problem_tensors(rec_many, [((0, 0, 1), (0, 16, 18))], max_slots=16, v7_d_model=32)
    assert int(pk_many["step_a"][0, 1]) == 15 and int(pk_many["step_b"][0, 1]) == 16

    # K = 2 valid candidates
    p2 = pack_single_problem_tensors(
        rec, [((1, 0, 1),), ((0, 0, 1),)],
        max_q_sents=4, max_q_bytes=48, max_steps=3, max_step_bytes=48, max_slots=6, v7_d_model=32,
    )
    r2 = model.score_problem_candidates_o1(
        p2["q_bytes"], p2["q_mask"], p2["step_bytes"], p2["step_mask"],
        step_ops_k=p2["step_ops"], step_a_k=p2["step_a"], step_b_k=p2["step_b"],
        step_num_feats_k=p2["step_num_feats"], v7_hq_1=p2["v7_hq"], v7_slot_vecs_1=p2["v7_slot_vecs"],
    )
    assert r2["e_total"].shape == (2,) and torch.isfinite(r2["e_total"]).all()


def test_z3_6_oof_fusion_and_dualcert_calibration() -> None:
    rng = np.random.default_rng(7)
    recs = []
    u_sc = []
    c_sc = []
    for i in range(40):
        cands = [
            {"steps": ((1, 0, 1),), "val": 7.0, "e_cram": 0.5, "e_unary": 0.5, "d_psi": 0.1, "from_null_prune": 0.0, "unused_frac": 0.0},
            {"steps": ((0, 0, 1),), "val": 17.0, "e_cram": 0.1, "e_unary": 0.1, "d_psi": 0.1, "from_null_prune": 0.0, "unused_frac": 0.0},
        ]
        recs.append({"gt": 7.0, "gt_dag": ((1, 0, 1),), "slots": [{}, {}], "ng_slots": 2, "u_risk": 0.5 + 0.01 * i, "top_cands": cands})
        # UEBR prefers wrong candidate 1; Critic strongly prefers right candidate 0
        u_sc.append(np.array([0.5, 0.1], dtype=np.float64))
        c_sc.append(np.array([-2.0, 2.0], dtype=np.float64) + rng.normal(0, 0.1, size=2))

    cal = fit_oof_fusion_alpha_and_cert(recs, u_sc, c_sc)
    assert cal["best_alpha"] > 0.0 and cal["cal_oof_pass1_pct"] == 100.0
    bl = blend_uebr_and_critic(u_sc, c_sc, cal["best_alpha"])
    ev, p1, sl = eval_scores_on_pool(recs, bl, theta_epi=cal["theta_epi"], tau_margin=cal["tau_margin"])
    assert ev["pass1_pct"] == 100.0 and ev["same_leaves_val_pct"] == 100.0 and sum(p1) == 40.0 and sum(sl) == 40.0


def _make_compact_cfg(mode: str = "factorized_ebm", use_step_sup: bool = True) -> CompactEBMCriticConfig:
    return CompactEBMCriticConfig(
        mode=mode,  # type: ignore[arg-type]
        use_step_supervision=use_step_sup,
        use_stop_head=True,
        v7_d_model=32,
        d_latent=32,
        d_model=32,
        n_layers=2,
        mem_heads=2,
        mem_dim=8,
        n_h=2,
        d_ff=64,
        alpha_rank=4,
        out_gate_rank=4,
        dp_block_size=4,
        energy_hidden=48,
        dropout=0.0,
    )


def _make_compact_synth_batch(
    B: int = 2,
    K: int = 6,
    S: int = 3,
    N_sl: int = 6,
    v7_d: int = 32,
    M_cf: int = 8,
    seed: int = 77,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    v7_hq = torch.randn((B, v7_d), generator=g)
    v7_slot_vecs = torch.randn((B, N_sl, v7_d * 2), generator=g)
    step_a = torch.zeros((B, K, S), dtype=torch.long)
    step_b = torch.zeros((B, K, S), dtype=torch.long)
    for t in range(S):
        step_a[:, :, t] = torch.randint(0, N_sl + t, (B, K), generator=g)
        step_b[:, :, t] = torch.randint(0, N_sl + t, (B, K), generator=g)
    step_feats = torch.randn((B, K, S, N_COMPACT_STEP_FEATS), generator=g)
    step_mask = torch.ones((B, K, S), dtype=torch.bool)
    step_mask[:, -1, -1] = False
    cand_mask = torch.ones((B, K), dtype=torch.bool)

    cf_a = torch.zeros((B, S, M_cf), dtype=torch.long)
    cf_b = torch.zeros((B, S, M_cf), dtype=torch.long)
    for t in range(S):
        cf_a[:, t] = torch.randint(0, N_sl + t, (B, M_cf), generator=g)
        cf_b[:, t] = torch.randint(0, N_sl + t, (B, M_cf), generator=g)
    cf_feats = torch.randn((B, S, M_cf, N_COMPACT_STEP_FEATS), generator=g)
    cf_mask = torch.ones((B, S, M_cf), dtype=torch.bool)
    cf_mask[:, -1, -2:] = False
    return {
        "v7_hq": v7_hq,
        "v7_slot_vecs": v7_slot_vecs,
        "step_a": step_a,
        "step_b": step_b,
        "step_feats": step_feats,
        "step_mask": step_mask,
        "cand_mask": cand_mask,
        "cf_a": cf_a,
        "cf_b": cf_b,
        "cf_feats": cf_feats,
        "cf_mask": cf_mask,
    }


def test_z3_7_compact_ebm_pure_neural_zero_symbolic_imports() -> None:
    src = (ROOT_DIR / "scripts" / "phase_z3" / "compact_ebm_critic.py").read_text(encoding="utf-8")
    for bad in ("import re", "import ast", "from re ", "from ast "):
        assert bad not in src, f"Forbidden symbolic import `{bad}` found in compact_ebm_critic.py"


def test_z3_8_compact_ebm_fp64_o1_parity_and_zero_leakage() -> None:
    for mode in ("single_ebm", "factorized_ebm"):
        torch.manual_seed(321)
        model = CompactTrajectoryEBM(_make_compact_cfg(mode=mode, use_step_sup=True)).double().eval()
        batch = _make_compact_synth_batch(B=1, K=6, S=4, N_sl=6, v7_d=32, seed=55)
        with torch.no_grad():
            b_out = model.score_candidates_batch(
                batch["v7_hq"].double(),
                batch["v7_slot_vecs"].double(),
                batch["step_a"],
                batch["step_b"],
                batch["step_feats"].double(),
                batch["step_mask"],
            )
            o1_out = model.score_problem_candidates_o1(
                batch["v7_hq"][0].double(),
                batch["v7_slot_vecs"][0].double(),
                batch["step_a"][0],
                batch["step_b"][0],
                batch["step_feats"][0].double(),
                batch["step_mask"][0],
            )
            for key in ("e_total", "e_compat", "e_causal", "e_stop"):
                err = float((b_out[key][0] - o1_out[key]).abs().max().item())
                assert err < 1e-10, f"Compact FP64 O(1) parity failed for {mode}/{key}: {err}"

            # Zero cross-candidate leakage
            sf_mut = batch["step_feats"][0].double().clone()
            sf_mut[3:] = 9.0
            o1_mut = model.score_problem_candidates_o1(
                batch["v7_hq"][0].double(),
                batch["v7_slot_vecs"][0].double(),
                batch["step_a"][0],
                batch["step_b"][0],
                sf_mut,
                batch["step_mask"][0],
            )
            assert float((o1_out["e_total"][:3] - o1_mut["e_total"][:3]).abs().max().item()) == 0.0

            # O(1) state RAM invariance K=1 vs K=6 and K=0 guard
            o1_k1 = model.score_problem_candidates_o1(
                batch["v7_hq"][0].double(),
                batch["v7_slot_vecs"][0].double(),
                batch["step_a"][0, :1],
                batch["step_b"][0, :1],
                batch["step_feats"][0, :1].double(),
                batch["step_mask"][0, :1],
            )
            assert o1_k1["state_kb_per_branch"] == o1_out["state_kb_per_branch"] > 0.0
            o1_k0 = model.score_problem_candidates_o1(
                batch["v7_hq"][0].double(),
                batch["v7_slot_vecs"][0].double(),
                batch["step_a"][0, :0],
                batch["step_b"][0, :0],
                batch["step_feats"][0, :0].double(),
                batch["step_mask"][0, :0],
            )
            assert o1_k0["e_total"].numel() == 0
            o1_s0 = model.score_problem_candidates_o1(
                batch["v7_hq"][0].double(),
                batch["v7_slot_vecs"][0].double(),
                batch["step_a"][0, :2, :0],
                batch["step_b"][0, :2, :0],
                batch["step_feats"][0, :2, :0].double(),
                batch["step_mask"][0, :2, :0],
            )
            assert o1_s0["e_total"].shape == (2,) and torch.isfinite(o1_s0["e_total"]).all()


def test_z3_9_compact_ebm_all_four_arms_live_grads_and_step_cf_packer() -> None:
    for mode, ssup in (
        ("bag_of_steps", False),
        ("single_ebm", False),
        ("factorized_ebm", False),
        ("factorized_ebm", True),
    ):
        torch.manual_seed(2026)
        model = CompactTrajectoryEBM(_make_compact_cfg(mode=mode, use_step_sup=ssup)).train()
        batch = _make_compact_synth_batch(B=3, K=6, S=3, N_sl=6, v7_d=32, M_cf=8, seed=19)
        loss, metrics = model.compute_training_loss(
            batch["v7_hq"],
            batch["v7_slot_vecs"],
            batch["step_a"],
            batch["step_b"],
            batch["step_feats"],
            batch["step_mask"],
            batch["cand_mask"],
            cf_a=batch["cf_a"] if ssup else None,
            cf_b=batch["cf_b"] if ssup else None,
            cf_feats=batch["cf_feats"] if ssup else None,
            cf_mask=batch["cf_mask"] if ssup else None,
        )
        assert torch.isfinite(loss), f"Non-finite loss in CompactTrajectoryEBM ({mode}, ssup={ssup})"
        if ssup:
            assert "loss_step" in metrics and "step_top1" in metrics
        loss.backward()
        dead = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max().item()) == 0.0:
                dead.append(name)
        assert not dead, f"Dead/non-finite grads in CompactTrajectoryEBM ({mode}, ssup={ssup}): {dead}"

    # Verify compact packer + counterfactual generator filters equivalent ops AND forbids non-canonical/illegal ops
    rec = {
        "question": "A box has 2 apples and 2 pears plus 5 oranges.",
        "slots": [
            {"val": 2.0, "kind": "EXPLICIT", "has_dollar": False, "is_pct": False},
            {"val": 2.0, "kind": "EXPLICIT", "has_dollar": False, "is_pct": False},
            {"val": 5.0, "kind": "EXPLICIT", "has_dollar": False, "is_pct": False},
        ],
        "h_q": np.ones((32,), dtype=np.float16),
        "h_num": np.ones((3, 32), dtype=np.float16),
        "h_post": np.ones((3, 32), dtype=np.float16),
    }
    pk = pack_compact_problem_tensors(
        rec,
        [((0, 0, 1), (0, 3, 2))],  # (2+2)=4, then (4+5)=9
        max_steps=4,
        max_slots=8,
        v7_d_model=32,
        build_step_cf_for_first=True,
        m_cf=10,
    )
    assert pk["cf_mask"][0].sum().item() >= 3 and pk["cf_mask"][1].sum().item() >= 3
    # For step 0 (2+2=4), counterfactual (2*2=4) has vr=4 -> MUST NOT appear in cf_feats!
    valid_cf0 = pk["cf_feats"][0, pk["cf_mask"][0]]
    vr4_enc = float(np.log1p(4.0) / 10.0)
    is_eq4 = ((valid_cf0[:, 21] - vr4_enc).abs() < 1e-4) & (valid_cf0[:, 22] > 0.0)
    assert not bool(is_eq4.any().item()), "Numerically equivalent counterfactual (2*2 == 2+2) leaked into L_step!"
    # No illegal `(-, a, a)` or `(/, a, a)` counterfactuals (`same_operand` = feat[12] with op in {1, 3})
    is_sub_div = (valid_cf0[:, 1] > 0.5) | (valid_cf0[:, 3] > 0.5)
    assert not bool((is_sub_div & (valid_cf0[:, 12] > 0.5)).any().item()), "Illegal (-, a, a) / (/, a, a) counterfactual!"


def test_z3_10_b0_slot_coverage_tie_fairness() -> None:
    """B0_SlotCoverage_Heuristic must NOT secretly inherit candidate index 0 (UEBR+ order) on exact ties."""
    recs = []
    for _ in range(100):
        # All 4 candidates have IDENTICAL unused_frac=0 and clean_int=1; only cand 0 matches gt!
        cands = [
            {"steps": ((0, 0, 1),), "val": 10.0, "e_cram": 0.1, "unused_frac": 0.0},
            {"steps": ((1, 0, 1),), "val": 2.0, "e_cram": 0.5, "unused_frac": 0.0},
            {"steps": ((2, 0, 1),), "val": 24.0, "e_cram": 0.9, "unused_frac": 0.0},
            {"steps": ((3, 0, 1),), "val": 3.0, "e_cram": 1.2, "unused_frac": 0.0},
        ]
        recs.append(
            {
                "question": "Has 6 and 4 apples.",
                "gt": 10.0,
                "gt_dag": ((0, 0, 1),),
                "slots": [{"val": 6.0}, {"val": 4.0}],
                "ng_slots": 2,
                "u_risk": 0.5,
                "top_cands": cands,
            }
        )
    b0 = compute_b0_control_scores(recs)
    ev, _, _ = eval_scores_on_pool(recs, b0["B0_SlotCoverage_Heuristic"])
    # Random tie-breaking among 4 tied candidates gives ~25% (must be strictly < 50%, NOT 100%!)
    assert 5.0 <= ev["pass1_pct"] <= 45.0, f"B0_SlotCoverage_Heuristic leaked candidate-0 order: {ev['pass1_pct']}%"
