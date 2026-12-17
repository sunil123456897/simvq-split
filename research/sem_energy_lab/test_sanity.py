"""
Anti-cheat, zero-leakage, strict causality, and tie-fairness verification tests
for SemEnergyBench and the base controls (C0, C1, C2).
"""

from __future__ import annotations

import torch

from research.sem_energy_lab.bench import (
    BaseEnergyModel,
    _OOD_NAMES,
    _OOD_OBJECTS,
    _OOD_PLACES,
    _TRAIN_NAMES,
    _TRAIN_OBJECTS,
    _TRAIN_PLACES,
    build_or_load_benchmark,
    evaluate_model_on_bench,
    sha256_norm,
)
from research.sem_energy_lab.common import (
    C0Char3gramControl,
    C1PureDPARModel,
    C2PureDPBiLMModel,
    ConditionalByteSpanDecoder,
)


class _ConstantDummyModel(BaseEnergyModel):
    name = "DummyConst"

    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        return [0.0] * len(passages), [[0.0] * len(p) for p in passages]


def test_01_benchmark_zero_leakage_and_chance_dummy():
    bench = build_or_load_benchmark(force_rebuild=True)
    meta = bench["meta"]
    assert meta["train_val_hash_overlap"] == 0
    assert meta["n_train_prose"] >= 4000
    assert meta["n_faultloc_eval"] == 480
    assert meta["n_prose_bridge_eval"] == 400
    assert meta["n_belief_test_ood"] == 360

    # Double-check zero hash overlap directly
    tr_h = {sha256_norm(" ".join(p)) for p in bench["train_prose"]}
    fl_h = {sha256_norm(" ".join(it["clean_spans"])) for it in bench["faultloc_eval"]}
    assert len(tr_h & fl_h) == 0

    # Double-check disjoint OOD entities
    assert len(set(_TRAIN_NAMES) & set(_OOD_NAMES)) == 0
    assert len(set(_TRAIN_OBJECTS) & set(_OOD_OBJECTS)) == 0
    assert len(set(_TRAIN_PLACES) & set(_OOD_PLACES)) == 0

    # Check BeliefRev OOD template fairness: no "despite" / "only" leakage words in contra_spans!
    for ep in bench["belief_test_ood"]:
        joined = " ".join(ep["contra_spans"])
        assert "despite" not in joined and "owning only" not in joined
        # All 8 bridge candidates must share the EXACT same template verb as candidate 0!
        v0 = ep["bridge_cands"][0][0].split()[0]
        v1 = ep["bridge_cands"][0][1].split()[-2]
        for c_mid in ep["bridge_cands"]:
            assert c_mid[0].split()[0] == v0
            assert c_mid[1].split()[-2] == v1

    # Constant dummy must score EXACT chance on every metric (proves tie fairness!)
    res = evaluate_model_on_bench(_ConstantDummyModel(), bench)
    assert abs(res["faultloc"]["pair_acc"] - 0.5) < 1e-9
    assert abs(res["faultloc"]["auroc"] - 0.5) < 1e-9
    assert abs(res["belief_ood"]["pair_acc"] - 0.5) < 1e-9
    assert abs(res["belief_ood"]["query4_acc"] - 0.25) < 1e-9
    assert abs(res["bridge_prose"]["top1"] - 0.125) < 1e-9
    assert abs(res["bridge_ood"]["top1"] - 0.125) < 1e-9


def test_02_strict_causality_c1_and_zero_self_leak_c2():
    torch.manual_seed(42)
    B, S, L = 2, 6, 32
    toks = torch.randint(3, 120, (B, S, L))
    toks[:, :, 0] = 1
    toks[:, :, -1] = 2
    mask = torch.ones((B, S), dtype=torch.bool)

    # C1 causal check: changing span k must NOT affect per_span energy at any position <= k
    c1 = C1PureDPARModel().double().eval()
    _, per1 = c1.forward_span_energies(toks, mask)
    toks2 = toks.clone()
    toks2[:, 3, 5:15] = 77
    _, per2 = c1.forward_span_energies(toks2, mask)
    assert (per1[:, :3] - per2[:, :3]).abs().max().item() < 1e-12
    # Also check hidden context h_3 itself has zero dependence on span 3!
    x1 = c1.encoder(toks)
    h1 = torch.cat([c1.bos_ctx.expand(B, 1, -1), x1[:, :-1, :]], dim=1)
    for blk in c1.layers:
        h1, _ = blk(h1)
    x2 = c1.encoder(toks2)
    h2 = torch.cat([c1.bos_ctx.expand(B, 1, -1), x2[:, :-1, :]], dim=1)
    for blk in c1.layers:
        h2, _ = blk(h2)
    assert (h1[:, :4] - h2[:, :4]).abs().max().item() < 1e-12

    # C2 zero self-leak check: changing span k must have EXACT 0.0 effect on c_loo[:, k]!
    c2 = C2PureDPBiLMModel().double().eval()
    cx1 = c2.encode_leave_one_out_ctx(c2.encoder(toks), mask)
    cx2 = c2.encode_leave_one_out_ctx(c2.encoder(toks2), mask)
    assert (cx1[:, 3] - cx2[:, 3]).abs().max().item() < 1e-12
    # And MUST affect neighbors (proving backward and forward streams are genuinely alive!)
    assert (cx1[:, 2] - cx2[:, 2]).abs().max().item() > 1e-6
    assert (cx1[:, 4] - cx2[:, 4]).abs().max().item() > 1e-6

    # Byte decoder strict causality check
    dec = ConditionalByteSpanDecoder().double().eval()
    c_in = torch.randn(B, S, 192, dtype=torch.float64)
    # Perturb byte 10; logits for targets 0..9 must match identically
    t_a = toks.clone()
    t_b = toks.clone()
    t_b[:, :, 10] = 99
    # Compute logits via internal steps
    def _dec_logits(t_in):
        x_in = t_in[:, :, :-1].reshape(B * S, L - 1)
        return dec._forward_logits(c_in.reshape(B * S, -1), x_in)

    la = _dec_logits(t_a)
    lb = _dec_logits(t_b)
    assert (la[:, :10] - lb[:, :10]).abs().max().item() < 1e-12
    assert (la[:, 10] - lb[:, 10]).abs().max().item() > 1e-6


def test_03_c0_char3gram_sanity():
    bench = build_or_load_benchmark(force_rebuild=False)
    c0 = C0Char3gramControl()
    res = evaluate_model_on_bench(c0, bench)
    print("\nC0_Char3gram summary:", {k: v for k, v in res.items() if k != "vectors"})
    # Verify C0 cannot cheat BeliefRev OOD query4 or bridge_ood!
    assert res["belief_ood"]["query4_acc"] < 0.45
    assert res["bridge_ood"]["top1"] < 0.35
