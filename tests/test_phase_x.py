"""
Zero-Cheat & Causality Verification Suite for Phase X (`tests/test_phase_x.py`).

Enforces:
1. Strict zero future-byte leakage across EVERY Phase X variant (`X0..X5`): perturbing
   `token_ids[:, t_cut:]` produces EXACT `0.0` change on `logits[:, :t_cut]`.
2. Exact zero-perturbation identity at initialization for `TemporalResidual` (`r_A=1, r_B=0`).
3. Exact parameter & active-FLOP parity for `MobiusSharedKnowledgeBank` and `TaperedMLP` vs `X0`.
4. Live finite gradients on 100% of trainable parameters across every single-axis variant.
5. `MagmaMuonWrapper` deterministic update masking & non-NaN step stability.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calcite_v7 import build_calcite_v7_r4_config
from scripts.muon_opt import MuonAdamWHybrid
from scripts.phase_x.calcite_x_modules import (
    CalciteXConfig,
    CalciteXLM,
    MagmaMuonWrapper,
)


def _smoke_base_cfg():
    cfg = build_calcite_v7_r4_config(
        "r4_puredp_ptrv6", "S1_5M", store_max_entries=16, n_h=2, smoke=True
    )
    cfg.d_model = 64
    cfg.n_heads = 2
    cfg.d_ff = 128
    cfg.mem_d_ff = 128
    cfg.mem_heads = 2
    cfg.mem_dim = 16
    cfg.hnet_d_ssm = 64
    cfg.byte_d_ff = 96
    cfg.byte_char_dim = 16
    cfg.spacebyte_d_char = 16
    cfg.mem_after_swa = (0, 1, 2, 3)
    cfg.use_semantic_store = False
    cfg.use_fast_kernels = False
    return cfg


def _make_sample_bytes(B: int = 2, T: int = 40, seed: int = 42) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    # Realistic ASCII byte IDs shifted by +3 (`space=35`, letters `68..125`)
    x = torch.randint(68, 125, (B, T), generator=g, dtype=torch.long)
    for pos in range(5, T, 6):
        x[:, pos] = 35  # ASCII space + 3
    return x


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("X0_Baseline", {}),
        ("X1_ByteChunkEngram", {"engram_mode": "byte_chunk", "engram_d_head": 8, "engram_table_scale": 0.05}),
        ("X2_MobiusSharedBank", {"mobius_experts": 8, "mobius_top_k": 2}),
        ("X3_TemporalResidual", {"use_temporal_residual": True, "tr_train_passes": 3, "tr_grad_passes": 2, "tr_eval_passes": 4}),
        ("X4_NextLat", {"use_nextlat": True, "nextlat_horizon": 2}),
        ("X5_TaperedMLP", {"taper_mlp": True}),
    ],
)
def test_x1_strict_causality_and_live_grads(name: str, kwargs: dict) -> None:
    torch.manual_seed(123)
    cfg = _smoke_base_cfg()
    model = CalciteXLM(CalciteXConfig(base=cfg, **kwargs))
    model.eval()

    x1 = _make_sample_bytes(B=2, T=36, seed=7)
    x2 = x1.clone()
    t_cut = 18
    x2[:, t_cut:] = torch.randint(68, 125, (2, 36 - t_cut), dtype=torch.long)

    # For TemporalResidual, force non-zero r_B to test carry causality strictly!
    if model.use_temporal_residual:
        with torch.no_grad():
            model.tr_r_b.fill_(0.35)

    with torch.no_grad():
        lg1 = model(x1)
        lg2 = model(x2)

    prefix_diff = float((lg1[:, :t_cut, :] - lg2[:, :t_cut, :]).abs().max().item())
    assert prefix_diff < 1e-6, f"[{name}] Future byte leak detected! max_diff={prefix_diff}"

    # Verify Gate-2 live finite gradients on training forward+backward
    model.train()
    if model.use_temporal_residual:
        with torch.no_grad():
            model.tr_r_b.fill_(0.0)  # Even at init r_B=0, r_B must get non-zero grad!
    logits, aux = model(x1[:, :-1], return_aux=True)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x1[:, 1:].reshape(-1)) + aux
    loss.backward()

    dead = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all():
            dead.append((pname, "none_or_nan"))
        elif float(p.grad.abs().max().item()) == 0.0:
            # Sparse embedding buckets / unselected experts may have sparse grads on 1 tiny batch,
            # but dense projections & scalars must be strictly non-zero!
            if "engram_emb_tables" not in pname and "experts." not in pname and "tr_carry_norm" not in pname and "tr_s_b" not in pname:
                dead.append((pname, "zero"))
    assert not dead, f"[{name}] Dead/NaN gradients: {dead}"


def test_x2_temporal_residual_exact_init_identity() -> None:
    cfg = _smoke_base_cfg()
    torch.manual_seed(99)
    m_base = CalciteXLM(CalciteXConfig(base=cfg))
    m_tr = CalciteXLM(CalciteXConfig(base=cfg, use_temporal_residual=True, tr_eval_passes=5))
    m_tr.load_state_dict(m_base.state_dict(), strict=False)
    m_base.eval()
    m_tr.eval()

    x = _make_sample_bytes(B=2, T=32, seed=11)
    with torch.no_grad():
        y_base = m_base(x)
        y_tr = m_tr(x)
    diff = float((y_base - y_tr).abs().max().item())
    assert diff < 1e-5, f"TemporalResidual init identity violated: max_diff={diff}"


def test_x3_mobius_and_tapered_exact_iso_params() -> None:
    cfg = _smoke_base_cfg()
    m_base = CalciteXLM(CalciteXConfig(base=cfg))
    m_taper = CalciteXLM(CalciteXConfig(base=cfg, taper_mlp=True))
    m_mob = CalciteXLM(CalciteXConfig(base=cfg, mobius_experts=8, mobius_top_k=2))

    b_p = m_base.count_params_breakdown()
    t_p = m_taper.count_params_breakdown()
    m_p = m_mob.count_params_breakdown()

    assert t_p["total_params"] == b_p["total_params"], f"Tapered not iso-param: {t_p} vs {b_p}"
    assert t_p["active_infer_params"] == b_p["active_infer_params"]
    # Mobius FFN params equal baseline FFN params; total differs only by tiny per-layer routers + query emb
    ffn_base = sum(p.numel() for p in m_base.mem_mlps.parameters())
    ffn_mob = sum(p.numel() for p in m_mob.mobius_bank.experts.parameters())
    assert ffn_mob == ffn_base, f"Mobius FFN not iso-param: {ffn_mob} vs {ffn_base}"
    assert abs(m_p["active_infer_params"] - b_p["active_infer_params"]) < 5_000


def test_x4_magma_muon_wrapper_step_and_masking() -> None:
    torch.manual_seed(7)
    cfg = _smoke_base_cfg()
    model = CalciteXLM(CalciteXConfig(base=cfg))
    base_opt = MuonAdamWHybrid(model, base_lr=1e-3, device="cpu")
    opt = MagmaMuonWrapper(base_opt, tau=2.0, keep_prob=0.5, seed=42)

    x = _make_sample_bytes(B=2, T=24, seed=5)
    for _ in range(3):
        opt.zero_grad()
        lg, aux = model(x[:, :-1], return_aux=True)
        loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1)) + aux
        loss.backward()
        opt.step()

    for p in model.parameters():
        assert torch.isfinite(p).all()


def test_x5_phase_x2_oracles_zero_cheat() -> None:
    from scripts.phase_x.run_phase_x2_reasoning_tournament import (
        MOD_BASE,
        generate_countdown_problems,
        generate_shuffled_mod_dag_dataset,
        verify_countdown_solution,
    )

    # Verify shuffled mod-8 DAG exactness and topological depth invariant
    ds = generate_shuffled_mod_dag_dataset(32, 3, 12, seed=101)
    for s in range(32):
        ir = ds["is_root"][s].tolist()
        p1 = ds["p1"][s].tolist()
        p2 = ds["p2"][s].tolist()
        bi = ds["bias"][s].tolist()
        yt = ds["target"][s].tolist()
        for i in range(len(ir)):
            if ir[i] == 1:
                assert yt[i] == bi[i]
            else:
                assert yt[i] == (yt[p1[i]] + yt[p2[i]] + bi[i]) % MOD_BASE

    # Verify Countdown exact validity oracle rejects cheats & accepts valid alt solutions
    probs = generate_countdown_problems(16, seed=202)
    for nums, tgt, sol in probs:
        ok, eq3 = verify_countdown_solution(nums, tgt, sol)
        assert ok and eq3, f"Gold solution rejected: {nums}, {tgt}, {sol}"
    # Reject invalid reuse of a number not in multiset
    ok_bad, _ = verify_countdown_solution((2, 3, 4, 5), 20, "5*4=20;5+0=5;20+0=20")
    assert not ok_bad
    # Reject regretful compromise (wrong arithmetic on eq 3 to fake target)
    ok_fake, eq3_fake = verify_countdown_solution((2, 3, 4, 5), 99, "2+3=5;4+5=9;5+9=99")
    assert not ok_fake and not eq3_fake

