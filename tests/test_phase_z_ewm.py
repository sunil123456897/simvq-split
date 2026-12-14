"""
Unit, FP64 Parity, Causality, O(1) Branch Isolation, and Anti-Cheat Tests
for Phase Z (`Calcite-EWM`: Pure-Latent Energy World Model, `scripts/phase_z/ewm_core.py`).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.muon_opt import MuonAdamWHybrid
from scripts.phase_z.ewm_core import (
    VALID_EWM_MODES,
    CalciteEWM,
    CalciteEWMConfig,
    compute_latent_erank,
)


def _tiny_cfg(mode: str = "hard_ebm", **kw) -> CalciteEWMConfig:
    base = dict(
        d_latent=32,
        d_model=32,
        n_layers=2,
        mem_heads=2,
        mem_dim=16,
        n_h=2,
        d_ff=64,
        alpha_rank=8,
        out_gate_rank=8,
        dp_block_size=4,
        flow_hidden=48,
        flow_steps=3,
        energy_hidden=48,
        energy_cap=16.0,
        mode=mode,
        n_negatives=12,
        use_fast_kernels=False,
    )
    base.update(kw)
    return CalciteEWMConfig(**base)


def _rand_unit_seq(B: int, T: int, D: int, seed: int = 7, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((B, T, D), generator=g, dtype=dtype)
    return F.normalize(x, p=2, dim=-1)


def test_zero_future_leak_causality() -> None:
    torch.manual_seed(11)
    model = CalciteEWM(_tiny_cfg("hard_ebm")).eval()
    z1 = _rand_unit_seq(2, 10, 32, seed=1)
    z2 = z1.clone()
    z2[:, 5:] = _rand_unit_seq(2, 5, 32, seed=99)

    with torch.no_grad():
        h1, u1 = model.trunk(z1)
        h2, u2 = model.trunk(z2)

    assert float((h1[:, :5] - h2[:, :5]).abs().max().item()) == 0.0
    assert float((u1[:, :5] - u2[:, :5]).abs().max().item()) == 0.0
    assert float((h1[:, 5:] - h2[:, 5:]).abs().max().item()) > 1e-4

    # Autograd causality check: grad of h[:, 4] w.r.t. z[:, 5:] must be exact 0.0
    z_req = z1.clone().requires_grad_(True)
    h_req, _ = model.trunk(z_req)
    h_req[:, 4].sum().backward()
    assert z_req.grad is not None
    assert float(z_req.grad[:, 5:].abs().max().item()) == 0.0
    assert float(z_req.grad[:, :5].abs().max().item()) > 1e-6


def test_fp64_batch_vs_step_and_diff_step_parity() -> None:
    torch.manual_seed(22)
    model = CalciteEWM(_tiny_cfg("hard_ebm")).double().eval()
    z = _rand_unit_seq(2, 9, 32, seed=5, dtype=torch.float64)

    with torch.no_grad():
        h_batch, u_batch = model.trunk(z)

        st = model.trunk.init_state(2, z.device, torch.float64)
        h_steps = []
        u_steps = []
        for t in range(z.size(1)):
            ht, ut = model.trunk.step(z[:, t], st)
            h_steps.append(ht)
            u_steps.append(ut)
        h_step_all = torch.stack(h_steps, dim=1)
        u_step_all = torch.stack(u_steps, dim=1)

        st_d = model.trunk.init_state(2, z.device, torch.float64)
        h_diff = []
        for t in range(z.size(1)):
            hd, st_d = model.trunk.step_differentiable(z[:, t], st_d)
            h_diff.append(hd)
        h_diff_all = torch.stack(h_diff, dim=1)

    err_step = float((h_batch - h_step_all).abs().max().item())
    err_u = float((u_batch - u_step_all).abs().max().item())
    err_diff = float((h_batch - h_diff_all).abs().max().item())
    assert err_step < 1e-10, f"FP64 batch vs step mismatch: {err_step}"
    assert err_u < 1e-10, f"FP64 surprise mismatch: {err_u}"
    assert err_diff < 1e-10, f"FP64 batch vs step_differentiable mismatch: {err_diff}"


def test_o1_state_clone_and_branch_isolation() -> None:
    torch.manual_seed(33)
    model = CalciteEWM(_tiny_cfg("hard_ebm")).eval()
    z_short = _rand_unit_seq(1, 3, 32, seed=2)
    z_long = _rand_unit_seq(1, 20, 32, seed=2)

    with torch.no_grad():
        _, st_short = model.trunk.prefill(z_short)
        _, st_long = model.trunk.prefill(z_long)
        # Strict O(1) state memory regardless of history length
        assert st_short.memory_bytes_per_branch() == st_long.memory_bytes_per_branch()

        # Cloning must isolate parent state from branch mutation
        snap_S = [s.S_mat.clone() for s in st_short.dp_states]
        st_clone = st_short.clone()
        z_next_a = _rand_unit_seq(1, 1, 32, seed=101)[:, 0]
        z_next_b = _rand_unit_seq(1, 1, 32, seed=202)[:, 0]
        h_a, _ = model.trunk.step(z_next_a, st_clone)
        for s_orig, s_before in zip(st_short.dp_states, snap_S):
            assert float((s_orig.S_mat - s_before).abs().max().item()) == 0.0

        # Parallel K-branch repeat_interleave must match independent clones bit-for-bit
        st_rep = st_short.repeat_interleave(2)
        h_rep, _ = model.trunk.step(torch.cat([z_next_a, z_next_b], dim=0), st_rep)
        st_clone_b = st_short.clone()
        h_b, _ = model.trunk.step(z_next_b, st_clone_b)
        assert float((h_rep[0:1] - h_a).abs().max().item()) < 1e-6
        assert float((h_rep[1:2] - h_b).abs().max().item()) < 1e-6

        # gather_branches keeps exact branch 1
        st_g = st_rep.gather_branches(torch.tensor([1]))
        z_after = _rand_unit_seq(1, 1, 32, seed=303)[:, 0]
        h_g, _ = model.trunk.step(z_after, st_g)
        h_b2, _ = model.trunk.step(z_after, st_clone_b)
        assert float((h_g - h_b2).abs().max().item()) < 1e-6


def test_energy_temporal_asymmetry_and_boundedness() -> None:
    torch.manual_seed(44)
    model = CalciteEWM(_tiny_cfg("hard_ebm")).eval()
    assert model.energy_head is not None
    h = torch.randn(4, 32)
    za = F.normalize(torch.randn(4, 32), dim=-1)
    zb = F.normalize(torch.randn(4, 32), dim=-1)

    with torch.no_grad():
        e_ab = model.energy_head(h, za, zb)
        e_ba = model.energy_head(h, zb, za)
        assert float((e_ab - e_ba).abs().max().item()) > 1e-4

        # Extreme input boundedness
        e_ext = model.energy_head(h * 1e3, za * 1e3, zb * 1e3)
        assert bool(torch.isfinite(e_ext).all())
        assert float(e_ext.abs().max().item()) <= model.cfg.energy_cap + 1e-5


@pytest.mark.parametrize("mode", VALID_EWM_MODES)
def test_all_modes_step0_live_gradients(mode: str) -> None:
    torch.manual_seed(55)
    model = CalciteEWM(_tiny_cfg(mode)).train()
    z = _rand_unit_seq(4, 8, 32, seed=12)
    lens = torch.tensor([8, 7, 6, 8], dtype=torch.long)

    loss, _ = model.compute_training_loss(z, lens)
    assert bool(torch.isfinite(loss))
    loss.backward()

    dead = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # `dp.lex_logit` and `dp.lex_norm` are unused because `h_lex=None` in pure-latent mode
        if ".dp.lex_logit" in name or ".dp.lex_norm." in name:
            continue
        if p.grad is None or float(p.grad.abs().max().item()) == 0.0:
            dead.append(name)
    assert not dead, f"Dead Step-0 gradients in mode={mode}: {dead}"


def test_detached_trunk_mode_blocks_energy_grad_into_trunk() -> None:
    torch.manual_seed(66)
    cfg = _tiny_cfg("hard_ebm_detached_trunk", lambda_flow=0.0, lambda_sigreg=0.0, lambda_energy=1.0)
    model = CalciteEWM(cfg).train()
    z = _rand_unit_seq(4, 7, 32, seed=21)
    lens = torch.tensor([7, 7, 6, 5], dtype=torch.long)

    loss, _ = model.compute_training_loss(z, lens)
    loss.backward()

    for name, p in model.trunk.named_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Energy leaked into trunk.{name}"
    assert model.energy_head is not None
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in model.energy_head.parameters())


def test_cd_anti_collapse_guard_masks_exact_matches() -> None:
    torch.manual_seed(77)
    model = CalciteEWM(_tiny_cfg("hard_ebm", cd_cos_guard=0.94, cd_flow_steps=1)).eval()
    assert model.flow_head is not None
    # Force flow_head.sample to return exact z_pos -> every CD slot must be masked out (`False`)
    z = _rand_unit_seq(4, 6, 32, seed=9)
    lens = torch.tensor([6, 6, 6, 6], dtype=torch.long)
    h_seq, _ = model.trunk(z)
    valid = torch.ones(4, 5, dtype=torch.bool)

    orig_sample = model.flow_head.sample
    z_pos_flat = z[:, 1:][valid]

    def _perfect_sample(h_ctx, z_prev, *, eps=None, n_steps=2):
        # h_ctx has shape (N, k_cd, d_model)
        del z_prev, eps, n_steps
        return z_pos_flat.unsqueeze(1).expand(h_ctx.size(0), h_ctx.size(1), -1)

    model.flow_head.sample = _perfect_sample  # type: ignore[method-assign]
    try:
        neg_z, neg_mask = model._build_negatives(z, h_seq[:, :-1], valid, lens)
        # CD slots are immediately before the last `k_rand` slots (4 in tiny_cfg with n_neg=12 -> k_hard=3+4+2+4=13, k_rand=4)
        cd_mask = neg_mask[:, -8:-4]
        assert not bool(cd_mask.any()), "CD anti-collapse guard failed to mask exact matches!"
        # Meanwhile non-CD slots stay valid
        assert int(neg_mask.sum().item()) > 0
        assert neg_z.shape[:2] == neg_mask.shape
    finally:
        model.flow_head.sample = orig_sample  # type: ignore[method-assign]


def test_x1_flow_residual_and_multimodal_diversity() -> None:
    torch.manual_seed(112)
    model = CalciteEWM(_tiny_cfg("hard_ebm")).eval()
    assert model.flow_head is not None
    h = torch.randn(4, 32)
    z_prev = F.normalize(torch.randn(4, 32), dim=-1)
    eps1 = torch.randn(4, 32) / math.sqrt(32.0)
    eps2 = torch.randn(4, 32) / math.sqrt(32.0)
    with torch.no_grad():
        s1 = model.flow_head.sample(h, z_prev, eps=eps1, n_steps=6)
        s2 = model.flow_head.sample(h, z_prev, eps=eps2, n_steps=6)
        # Residual-Anchor Rectified Flow keeps samples in the local neighborhood of `z_prev`
        # AND maintains real multi-modal spread between distinct noise seeds (`cos(s1, s2) < 0.92`)!
        cos_anchor = float((s1 * z_prev).sum(dim=-1).mean().item())
        cos_pair = float((s1 * s2).sum(dim=-1).mean().item())
        assert cos_anchor > 0.65, f"Expected local anchor >0.65, got {cos_anchor}"
        assert cos_pair < 0.92, f"Flow collapsed to deterministic mean: cos(s1,s2)={cos_pair}"


def test_sigreg_anti_collapse_and_erank() -> None:
    torch.manual_seed(88)
    model = CalciteEWM(_tiny_cfg("hard_ebm"))
    assert model.sigreg is not None
    z_iso = torch.randn(128, 32)
    z_col = torch.ones(128, 32) * 0.5 + 1e-4 * torch.randn(128, 32)
    l_iso = float(model.sigreg(z_iso).item())
    l_col = float(model.sigreg(z_col).item())
    assert l_col > 10.0 * max(l_iso, 1e-4), f"SIGReg penalty too weak: iso={l_iso}, col={l_col}"
    assert compute_latent_erank(z_iso) > 0.70
    assert compute_latent_erank(z_col) < 0.90  # tiny isotropic noise on constant has high erank after centering; test rank-1
    v = torch.randn(128, 1) @ torch.randn(1, 32)
    assert compute_latent_erank(v) < 0.08


def test_goal_directed_beam_and_trust_region_refinement() -> None:
    torch.manual_seed(99)
    model = CalciteEWM(_tiny_cfg("hard_ebm")).eval()
    z_ctx = _rand_unit_seq(1, 5, 32, seed=4)
    z_goal = _rand_unit_seq(1, 1, 32, seed=8)[:, 0]

    # Snapshot weights to prove test-time refinement leaves model weights untouched
    w_before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    res_beam = model.plan_latent_bridge_beam(z_ctx, z_goal, horizon=3, n_branches=8, refine_steps=0, seed=1)
    assert res_beam["z_plan"].shape == (2, 32)
    assert res_beam["best_energy"] <= res_beam["median_energy"] + 1e-6
    norms = res_beam["z_plan"].norm(dim=-1)
    assert float((norms - 1.0).abs().max().item()) < 1e-4

    res_tr = model.plan_latent_bridge_beam(
        z_ctx, z_goal, horizon=3, n_branches=4, refine_steps=5, refine_mode="trust_eps", refine_lr=0.1, seed=1
    )
    res_fz = model.plan_latent_bridge_beam(
        z_ctx, z_goal, horizon=3, n_branches=4, refine_steps=5, refine_mode="free_z", refine_lr=0.1, seed=1
    )
    # Regression guard: refine_steps=1 must actually evaluate the post-step update (not be a no-op!)
    res_r0 = model.plan_latent_bridge_beam(
        z_ctx, z_goal, horizon=2, n_branches=4, refine_steps=0, seed=1
    )
    res_r1 = model.plan_latent_bridge_beam(
        z_ctx, z_goal, horizon=2, n_branches=4, refine_steps=1, refine_mode="free_z", refine_lr=0.2, seed=1
    )
    assert res_r1["best_energy"] < res_r0["best_energy"], (
        f"refine_steps=1 did not lower energy: r0={res_r0['best_energy']} vs r1={res_r1['best_energy']}"
    )
    assert float((res_r1["z_plan"] - res_r0["z_plan"]).abs().max().item()) > 1e-5
    assert res_tr["z_plan"].shape == (2, 32)
    assert res_fz["z_plan"].shape == (2, 32)
    assert math.isfinite(res_tr["best_energy"]) and math.isfinite(res_fz["best_energy"])
    assert res_tr["best_energy"] <= res_beam["median_energy"] + 1e-5

    for k, v in model.state_dict().items():
        assert float((v - w_before[k]).abs().max().item()) == 0.0, f"Test-time search mutated weight {k}!"


def test_trajectory_scoring_and_muon_step() -> None:
    torch.manual_seed(101)
    model = CalciteEWM(_tiny_cfg("hard_ebm")).train()
    z = _rand_unit_seq(4, 7, 32, seed=31)
    lens = torch.tensor([7, 7, 7, 7], dtype=torch.long)

    # Trajectory scoring contract
    model.eval()
    sc = model.score_trajectory_energy(z[:1], start_step=2)
    assert len(sc["step_energies"]) == 5
    assert abs(sc["sum_energy"] - sum(sc["step_energies"])) < 1e-5
    assert 2 <= sc["argmax_pos"] <= 6

    # MuonAdamWHybrid step sanity
    model.train()
    opt = MuonAdamWHybrid(model, base_lr=1e-3, muon_lr_mult=4.0, weight_decay=0.01, device="cpu")
    losses = []
    for _ in range(4):
        opt.zero_grad()
        loss, _ = model.compute_training_loss(z, lens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
    assert all(math.isfinite(x) for x in losses)
    assert losses[-1] < losses[0], f"Expected loss drop on synthetic batch: {losses}"
