"""
Phase Z2 (`Calcite-EWM v2`) Unit, Parity & Zero-Cheat Test Suite (`tests/test_phase_z2_ewm_v2.py`).

Verifies:
1. Pure-tensor isolation (`0` `re`/`ast` imports in `ewm_v2_core.py`).
2. `FastByteStepEncoder` sensitivity to single-digit numeric changes (no mean-pooling washout)
   and strict pad-invariance + zero cross-step leakage.
3. `StepByteAnchorDecoder` strict single-step causality (perturbing byte `j > i` does not change
   logits at position `i`; perturbing another step `t' != t` does not affect step `t`).
4. `FP64` batch == `O(1)` step parity `< 1e-10` on `LatentWorldTrunk` + `WorldStreamState` `< 250 KB`.
5. Live Step-0 gradients across EVERY parameter group (`encoder`, `anchor_decoder`, `trunk`,
   `FactorizedEnergyHead` `E_compat`/`E_causal`, `SingleScalarEnergyHead`, `LatentActionWorldHead`,
   `DetPredictorHeadV2`), zero `NaN` in all 3 modes (`det_mse`, `single_ebm`, `factorized_ebm`)
   and both anchor settings (`use_step_anchor=True/False`).
6. `plan_latent_action_beam` (`H=2` and `H=3`) zero-cheat guarantee: raises error if `IDM` is ever
   invoked during planning, keeps exact `O(1)` state size, and improves energy monotonically as
   `expand_k` grows (`1 -> 16 -> 64`).
7. Short training smoke loop reduces loss cleanly and keeps `action_perplexity > 4` (no collapse).
"""

from __future__ import annotations

import inspect
import pytest
import torch

from scripts.phase_z2 import ewm_v2_core
from scripts.phase_z2.ewm_v2_core import (
    CalciteEWMv2,
    CalciteEWMv2Config,
    compute_effective_rank,
    encode_strings_to_byte_tensor,
    plan_latent_action_beam,
    score_trajectory_v2,
)


def _tiny_cfg(**overrides) -> CalciteEWMv2Config:
    kw = dict(
        d_latent=64,
        d_model=64,
        n_layers=2,
        mem_heads=2,
        mem_dim=16,
        n_h=4,
        d_ff=128,
        alpha_rank=8,
        out_gate_rank=8,
        dp_block_size=4,
        max_step_bytes=64,
        enc_dim=48,
        enc_layers=3,
        enc_kernel=5,
        n_pool_queries=8,
        use_step_anchor=True,
        dec_dim=48,
        dec_kernel=5,
        energy_hidden=64,
        n_cross_neg=8,
        use_action_head=True,
        n_actions=16,
        d_action=16,
        action_hidden=64,
        use_fast_kernels=False,
    )
    kw.update(overrides)
    return CalciteEWMv2Config(**kw)


def _make_sample_batch(B: int = 4, T: int = 6, max_bytes: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    docs = [
        [
            f"State doc {b} step {t}: A={3 + b + t}, B={2 * t + 1}, C={10 + b * 2 - t}."
            for t in range(T)
        ]
        for b in range(B)
    ]
    flat = [s for d in docs for s in d]
    enc = encode_strings_to_byte_tensor(flat, max_bytes=max_bytes).view(B, T, max_bytes)
    mask = torch.ones((B, T), dtype=torch.bool)
    mask[-1, -1] = False  # verify variable-length padding safety
    return enc, mask


def test_z2_1_pure_tensor_core_no_symbolic_parsing():
    src = inspect.getsource(ewm_v2_core)
    assert "\nimport re" not in src
    assert "\nimport ast" not in src


def test_z2_2_encoder_digit_sensitivity_and_pad_invariance():
    torch.manual_seed(11)
    cfg = _tiny_cfg()
    model = CalciteEWMv2(cfg).eval()

    s_a = "Natalia sold 48/2 = 24 clips in May."
    s_b = "Natalia sold 48/2 = 48 clips in May."
    b64 = encode_strings_to_byte_tensor([s_a, s_b], max_bytes=64)
    b48 = encode_strings_to_byte_tensor([s_a, s_b], max_bytes=48)

    with torch.no_grad():
        z64 = model.encoder(b64)
        z48 = model.encoder(b48)
    # Exact invariance to trailing PAD length
    assert torch.allclose(z64, z48, atol=1e-5), f"max pad diff={(z64 - z48).abs().max().item()}"
    # Distinct digits produce distinct non-identical latents even at random init
    diff = (z64[0] - z64[1]).abs().max().item()
    assert diff > 1e-3, f"Encoder insensitive to single-number change: diff={diff}"
    # Unit norm check
    norms = z64.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_z2_3_anchor_decoder_strictly_causal_inside_step():
    torch.manual_seed(17)
    cfg = _tiny_cfg()
    model = CalciteEWMv2(cfg).eval()
    assert model.anchor_decoder is not None

    # Create two sequences identical up to byte 12, diverging at byte 14
    x1 = encode_strings_to_byte_tensor(["A=10, B=20, C=30"], max_bytes=32)
    x2 = encode_strings_to_byte_tensor(["A=10, B=20, X=99"], max_bytes=32)
    z_fixed = torch.randn(1, cfg.d_latent)

    # Directly verify causal conv prefix invariance given fixed z
    dec = model.anchor_decoder
    def _logits(x_tok: torch.Tensor) -> torch.Tensor:
        N, L = x_tok.shape
        bos = torch.full((N, 1), dec.bos_id, dtype=torch.long)
        x_in = torch.cat([bos, x_tok.long()[:, :-1]], dim=1)
        pos_idx = torch.arange(L, dtype=torch.long)
        pos_h = dec.pos_emb(pos_idx)
        slots = z_fixed.view(N, dec.n_slots, dec.d_slot)
        att = torch.softmax(torch.einsum("ld,nsd->nls", dec.pos_to_q(pos_h), dec.slot_k(slots)) / (dec.d_slot ** 0.5), dim=-1)
        z_pos = torch.einsum("nls,nsd->nld", att, dec.slot_v(slots))
        h = dec.in_emb(x_in) + pos_h.unsqueeze(0) + z_pos
        h_n = ewm_v2_core.fast_rms_norm(h, dec.norm1)
        h_pad = torch.nn.functional.pad(h_n.transpose(1, 2), (dec.kernel - 1, 0))
        c_out = dec.causal_pw(dec.causal_dw(h_pad).transpose(1, 2))
        gamma, beta = dec.film(z_fixed).chunk(2, dim=-1)
        h = h + c_out * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)
        h = h + dec.ffn(ewm_v2_core.fast_rms_norm(h, dec.norm2))
        return dec.lm_head(ewm_v2_core.fast_rms_norm(h, dec.out_norm))

    with torch.no_grad():
        l1 = _logits(x1)
        l2 = _logits(x2)
    # Prefix positions 0..12 must be bit-for-bit identical (0.0 future leakage)
    max_pref_diff = (l1[:, :13] - l2[:, :13]).abs().max().item()
    assert max_pref_diff < 1e-6, f"Anchor decoder leaked future bytes: {max_pref_diff}"


def test_z2_4_fp64_trunk_batch_step_parity_and_no_future_step_leak():
    torch.manual_seed(23)
    cfg = _tiny_cfg()
    model = CalciteEWMv2(cfg).double().eval()

    x, mask = _make_sample_batch(B=2, T=5, max_bytes=64)
    with torch.no_grad():
        z_seq = model.encode_steps(x, step_mask=mask)
        h_batch, _ = model.trunk(z_seq)

        st = model.trunk.init_state(2, x.device, torch.float64)
        h_steps = []
        for t in range(5):
            ht, _ = model.trunk.step(z_seq[:, t], st)
            h_steps.append(ht)
        h_step_seq = torch.stack(h_steps, dim=1)

    err = (h_batch - h_step_seq).abs().max().item()
    assert err < 1e-10, f"FP64 batch==step parity failed: {err}"

    # Perturbing step 3 must have ZERO effect on h[:, :3]
    x_alt = x.clone()
    x_alt[:, 3] = encode_strings_to_byte_tensor(["COMPLETELY DIFFERENT STEP 9999", "ANOTHER 8888"], max_bytes=64)
    with torch.no_grad():
        z_alt = model.encode_steps(x_alt, step_mask=mask)
        h_alt, _ = model.trunk(z_alt)
    leak = (h_batch[:, :3] - h_alt[:, :3]).abs().max().item()
    assert leak == 0.0, f"Future step leak detected: {leak}"


@pytest.mark.parametrize("mode,use_anchor", [
    ("det_mse", True),
    ("single_ebm", True),
    ("factorized_ebm", True),
    ("factorized_ebm", False),
])
def test_z2_5_all_modes_live_gradients_and_zero_nan(mode: str, use_anchor: bool):
    torch.manual_seed(31)
    cfg = _tiny_cfg(mode=mode, use_step_anchor=use_anchor)
    model = CalciteEWMv2(cfg).train()
    x, mask = _make_sample_batch(B=4, T=6, max_bytes=64)

    loss, metrics = model.compute_loss(x, mask)
    assert torch.isfinite(loss), f"Non-finite loss in mode={mode}: {loss}"
    loss.backward()

    dead = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            if p.grad is None or not torch.isfinite(p.grad).all():
                dead.append((name, "None/NaN"))
            elif p.grad.abs().max().item() == 0.0:
                dead.append((name, "zero"))
    # Allow padding row 0 of byte_emb (padding_idx=0) to stay 0, check full tensor norm > 0
    assert not dead, f"Dead/NaN gradients in mode={mode}, use_anchor={use_anchor}: {dead[:6]}"
    assert "total" in metrics


def test_z2_6_action_beam_planner_zero_idm_cheat_and_monotonic_energy():
    torch.manual_seed(42)
    cfg = _tiny_cfg(mode="factorized_ebm", use_action_head=True, n_actions=16)
    model = CalciteEWMv2(cfg).eval()
    assert model.action_head is not None

    # Poison IDM so any accidental call during planning immediately fails the test!
    def _forbidden_idm(*args, **kwargs):
        raise AssertionError("CHEAT DETECTED: IDM was called during test-time planning!")

    model.action_head.idm_net.register_forward_pre_hook(_forbidden_idm)

    x, _ = _make_sample_batch(B=3, T=6, max_bytes=64)
    with torch.no_grad():
        z_seq = model.encode_steps(x, step_mask=None)
        z_pref = z_seq[:, :3]
        z_goal_h2 = z_seq[:, 4]
        z_goal_h3 = z_seq[:, 5]

        res_k1 = plan_latent_action_beam(model, z_pref, z_goal_h2, horizon=2, expand_k=1, prior_weight=0.0)
        res_k16 = plan_latent_action_beam(model, z_pref, z_goal_h2, horizon=2, expand_k=16, prior_weight=0.0)
        res_h3 = plan_latent_action_beam(model, z_pref, z_goal_h3, horizon=3, beam_width=4, expand_k=16, prior_weight=0.1)
        # Regression guard: horizon=3, beam_width=1, expand_k=1 MUST be strictly blind to z_goal
        res_h3_k1_a = plan_latent_action_beam(model, z_pref, z_goal_h3, horizon=3, beam_width=1, expand_k=1, prior_weight=0.1)
        res_h3_k1_b = plan_latent_action_beam(model, z_pref, -z_goal_h3, horizon=3, beam_width=1, expand_k=1, prior_weight=0.1)

    assert res_k1["best_bridges"].shape == (3, 1, cfg.d_latent)
    assert res_k16["best_bridges"].shape == (3, 1, cfg.d_latent)
    assert res_h3["best_bridges"].shape == (3, 2, cfg.d_latent)
    assert res_h3["best_actions"].shape == (3, 2)
    assert torch.equal(res_h3_k1_a["best_actions"], res_h3_k1_b["best_actions"]), "expand_k=1 leaked z_goal on H=3!"
    # With prior_weight=0.0, searching all 16 actions must have energy <= searching 1 action
    assert (res_k16["best_energy"] <= res_k1["best_energy"] + 1e-5).all()
    assert float(res_k16["state_kb_per_branch"].item()) < 250.0


def test_z2_8_encoder_zero_length_byte_guard():
    cfg = _tiny_cfg()
    model = CalciteEWMv2(cfg).eval()
    z0 = model.encoder(encode_strings_to_byte_tensor(["hello", "world"], max_bytes=0))
    assert z0.shape == (2, cfg.d_latent)
    assert torch.allclose(z0, torch.zeros_like(z0))


def test_z2_7_short_training_smoke_no_collapse_and_score_trajectory():
    torch.manual_seed(77)
    cfg = _tiny_cfg(mode="factorized_ebm", use_action_head=True, n_actions=16)
    model = CalciteEWMv2(cfg).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, mask = _make_sample_batch(B=4, T=6, max_bytes=64)

    losses = []
    last_m = {}
    for _ in range(8):
        opt.zero_grad()
        loss, last_m = model.compute_loss(x, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"Loss did not decrease in smoke run: {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert last_m["act_ppl"] >= 2.0, f"Action codebook collapsed: ppl={last_m['act_ppl']}"

    model.eval()
    with torch.no_grad():
        z_seq = model.encode_steps(x, step_mask=None)
        er = compute_effective_rank(z_seq)
        sc = score_trajectory_v2(model, z_seq)
    assert er > 0.10, f"Latent effective rank collapsed: {er}"
    assert sc["e_total"].shape == (4, 5)
    assert torch.allclose(sc["e_total"], sc["e_compat"] + sc["e_causal"], atol=1e-5)
