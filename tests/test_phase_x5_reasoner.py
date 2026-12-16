"""
Zero-Cheat Unit & Causality Tests for Phase X5 `Calcite-X-Reasoner` (`tests/test_phase_x5_reasoner.py`).

Verifies:
1. Bit-exact baseline identity when `use_settling_loop=False, use_nextlat=False`.
2. Strict FP64 `0.0` future-byte causality at arbitrary `T_test in (1, 4, 8)`.
3. Exact `< 1e-10` FP64 `O(1)` streaming parity (`CalciteXReasonerStreamEngine` vs parallel)
   at `T_test = 1` and `T_test = 4` (with `ByteChunkEngram` + `DensePtrV6Store`), plus `O(1)` RAM.
4. Near-identity step-0 initialization & live non-zero finite gradients across `settling_loop.*`,
   `nextlat_head.*`, and `base.*`.
5. Data disjointness & exact oracle verification (`GSM8K`, `Countdown-4`, `Mod-8 Pointer Chain`).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calcite_x import CalciteXLM, build_calcite_x_tier_config  # noqa: E402
from scripts.phase_x.calcite_x_reasoner import (  # noqa: E402
    CalciteXReasoner,
    CalciteXReasonerStreamEngine,
    extract_gsm8k_answer,
    generate_shuffled_mod_chain_dataset,
)
from scripts.phase_x.run_phase_x2_reasoning_tournament import (  # noqa: E402
    generate_countdown_problems,
    verify_countdown_solution,
)


def _make_smoke_base(*, use_store: bool = True) -> CalciteXLM:
    torch.manual_seed(2026)
    cfg = build_calcite_x_tier_config(
        "S2_25M",
        smoke=True,
        use_semantic_store=use_store,
        engram_enabled=True,
        use_fast_kernels=False,
    )
    return CalciteXLM(cfg)


def test_reasoner_baseline_identity() -> None:
    base = _make_smoke_base(use_store=True).eval()
    reasoner = CalciteXReasoner(base, use_settling_loop=False, use_nextlat=False).eval()
    x = torch.tensor(
        [[b + 3 for b in "Chain: a=3; b=(a+2)%8 ? b= 5\n".encode("utf-8")]],
        dtype=torch.long,
    )
    with torch.no_grad():
        lg_base = base(x)
        lg_r = reasoner(x)
    assert float((lg_base - lg_r).abs().max().item()) == 0.0


def test_settling_loop_strict_fp64_causality() -> None:
    base = _make_smoke_base(use_store=True).double().eval()
    reasoner = CalciteXReasoner(
        base, use_settling_loop=True, use_nextlat=True, loop_train_steps=4
    ).double().eval()

    s1 = "Chain: c=(a+3)%8; a=2; b=(c+4)%8; d=(b+1)%8 ? d= 2\n"
    s2 = "Chain: c=(a+3)%8; a=2; b=(c+4)%8; Z=(Z+7)%8 ? Z= 7\n"
    x1 = torch.tensor([[b + 3 for b in s1.encode("utf-8")]], dtype=torch.long)
    x2 = torch.tensor([[b + 3 for b in s2.encode("utf-8")]], dtype=torch.long)
    # First differing index
    diff_pos = next(i for i in range(x1.size(1)) if int(x1[0, i]) != int(x2[0, i]))
    assert diff_pos > 15

    with torch.no_grad():
        for t_steps in (1, 4, 8):
            lg1 = reasoner(x1, run_store=True, loop_steps=t_steps)
            lg2 = reasoner(x2, run_store=True, loop_steps=t_steps)
            prefix_diff = float((lg1[:, :diff_pos] - lg2[:, :diff_pos]).abs().max().item())
            suffix_diff = float((lg1[:, diff_pos:] - lg2[:, diff_pos:]).abs().max().item())
            assert prefix_diff < 1e-12, f"Future leak at T={t_steps}: prefix_diff={prefix_diff}"
            assert suffix_diff > 1e-4, f"Model ignored suffix change at T={t_steps}"


def test_reasoner_fp64_o1_streaming_parity() -> None:
    base = _make_smoke_base(use_store=True).double().eval()
    reasoner = CalciteXReasoner(
        base, use_settling_loop=True, use_nextlat=False, loop_train_steps=4
    ).double().eval()

    s = "Calcite-X Reasoner stream parity: Привет мир! Chain: a=2; b=(a+5)%8 ? b= 7\n"
    x = torch.tensor([[b + 3 for b in s.encode("utf-8")]], dtype=torch.long)

    with torch.no_grad():
        for t_steps in (1, 4):
            par = reasoner(x, run_store=True, loop_steps=t_steps)
            eng = CalciteXReasonerStreamEngine(reasoner, loop_steps=t_steps)
            st_lg, st = eng.prefill(x, return_all_logits=True)
            err = float((par - st_lg).abs().max().item())
            assert err < 1e-10, f"FP64 stream parity failed at T={t_steps}: err={err}"

        # O(1) RAM check: streaming memory after 2x longer sequence stays bounded & identical
        x_long = torch.cat([x, x, x], dim=1)
        eng4 = CalciteXReasonerStreamEngine(reasoner, loop_steps=4)
        _, st_short = eng4.prefill(x, return_all_logits=False)
        _, st_long = eng4.prefill(x_long, return_all_logits=False)
        assert st_short.memory_bytes() == st_long.memory_bytes(), (
            f"Streaming RAM grew with length: {st_short.memory_bytes()} vs {st_long.memory_bytes()}"
        )


def test_near_identity_init_and_live_step0_gradients() -> None:
    base = _make_smoke_base(use_store=True)
    x = torch.tensor(
        [
            [b + 3 for b in "Chain: a=3; b=(a+2)%8; c=(b+1)%8 ? c= 6\n".encode("utf-8")],
            [b + 3 for b in "Countdown: 4,6,8,2 -> 24 | Plan: 4*6=24\n".encode("utf-8")],
        ],
        dtype=torch.long,
    )
    # Pad to equal length
    max_l = max(len(r) for r in x)
    assert x.shape[1] == max_l

    with torch.no_grad():
        base.eval()
        lg_base = base(x[:, :-1], run_store=True)

    reasoner = CalciteXReasoner(
        base, use_settling_loop=True, use_nextlat=True, loop_train_steps=4, loop_grad_steps=4
    )
    with torch.no_grad():
        reasoner.eval()
        lg_init = reasoner(x[:, :-1], run_store=True, loop_steps=4)
    # Near-identity at step 0 (small bounded shift, zero shock to pretrained weights)
    init_shift = float((lg_init - lg_base).abs().max().item())
    assert init_shift < 0.75, f"Step-0 settling adapter shift too large: {init_shift}"

    # Live finite gradients on step 0 across loop, nextlat, and base
    reasoner.train()
    lg, aux = reasoner(
        x[:, :-1], run_store=True, loop_steps=4, return_aux=True, compute_prev_logits=True
    )
    assert aux.fp_loss is not None and aux.nextlat_loss is not None and aux.logits_prev is not None
    assert aux.sigma_eff is not None and aux.sigma_eff >= 0.0
    yb = x[:, 1:]
    ce_final = F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1))
    ce_prev = F.cross_entropy(aux.logits_prev.reshape(-1, lg.size(-1)), yb.reshape(-1))
    loss = (
        0.75 * ce_final
        + 0.25 * ce_prev
        + reasoner.lambda_fp * aux.fp_loss
        + aux.nextlat_loss
        + reasoner.get_sparsity_loss()
    )
    loss.backward()

    loop_gn = sum(
        float(p.grad.abs().sum().item())
        for p in reasoner.settling_loop.parameters()
        if p.grad is not None
    )
    nl_gn = sum(
        float(p.grad.abs().sum().item())
        for p in reasoner.nextlat_head.parameters()
        if p.grad is not None
    )
    base_gn = sum(
        float(p.grad.abs().sum().item())
        for p in reasoner.base.parameters()
        if p.grad is not None
    )
    assert loop_gn > 0.0 and nl_gn > 0.0 and base_gn > 0.0
    for n, p in reasoner.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {n}"


def test_zero_cheat_data_disjointness_and_oracles() -> None:
    # 1. GSM8K train vs test disjointness + exact answer parser
    tr_p = ROOT_DIR / "benchmarks" / "gsm8k" / "train.jsonl"
    te_p = ROOT_DIR / "benchmarks" / "gsm8k" / "test.jsonl"
    assert tr_p.is_file() and te_p.is_file()
    tr_qs = {json.loads(ln)["question"].strip() for ln in tr_p.read_text("utf-8").splitlines() if ln.strip()}
    te_qs = {json.loads(ln)["question"].strip() for ln in te_p.read_text("utf-8").splitlines() if ln.strip()}
    assert len(tr_qs & te_qs) == 0, "GSM8K train/test question overlap!"

    assert extract_gsm8k_answer("Step 1: 48+24=72.\n#### 72") == ("72", True)
    assert extract_gsm8k_answer("Total is $1,250.00\n#### 1,250") == ("1250", True)
    assert extract_gsm8k_answer("So the answer is 42.") == ("42", False)
    assert extract_gsm8k_answer("No numbers here") == (None, False)

    # 2. Countdown-4 disjointness + exact oracle sanity
    probs = generate_countdown_problems(500, seed=2026)
    tr_cd = probs[:400]
    te_cd = probs[400:]
    tr_keys = {(tuple(sorted(n)), t) for n, t, _ in tr_cd}
    te_keys = {(tuple(sorted(n)), t) for n, t, _ in te_cd}
    assert len(tr_keys & te_keys) == 0
    for nums, target, sol in te_cd[:20]:
        ok, eq3 = verify_countdown_solution(nums, target, sol)
        assert ok and eq3
        # Corrupted target fails oracle
        ok_bad, _ = verify_countdown_solution(nums, target + 999, sol)
        assert not ok_bad

    # 3. Mod-8 Pointer Chain exact math & ID/OOD disjointness
    id_set = generate_shuffled_mod_chain_dataset(100, 1, 5, seed=11)
    id_prompts = {r["prompt"] for r in id_set}
    ood_set = generate_shuffled_mod_chain_dataset(
        60, 6, 10, seed=22, forbidden_prompts=id_prompts
    )
    ood_prompts = {r["prompt"] for r in ood_set}
    assert len(id_prompts & ood_prompts) == 0
    for r in id_set[:10] + ood_set[:10]:
        assert r["prompt"].endswith("= ")
        assert r["answer"] in "01234567"
        # Independent ground-truth re-evaluation of the text equations!
        body, q_part = r["prompt"][len("Chain: ") :].split(" ? ")
        q_reg = q_part.split("=")[0].strip()
        rules: dict[str, tuple[str | None, int]] = {}
        for st in body.split("; "):
            lhs, rhs = st.split("=")
            if rhs.isdigit():
                rules[lhs] = (None, int(rhs))
            else:
                # "(x+b)%8"
                inner = rhs.split("%")[0].strip("()")
                p_reg, b_s = inner.split("+")
                rules[lhs] = (p_reg, int(b_s))
        cur = q_reg
        acc = 0
        hops = 0
        while True:
            parent, val = rules[cur]
            acc = (acc + val) % 8
            if parent is None:
                break
            cur = parent
            hops += 1
        assert str(acc) == r["answer"], f"Chain oracle mismatch: {acc} != {r['answer']}"
        assert hops == r["depth"], f"Chain depth mismatch: {hops} != {r['depth']}"
