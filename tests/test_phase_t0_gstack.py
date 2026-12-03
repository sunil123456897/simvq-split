"""Unit tests for Phase T0 G-Stack 3->6 growth, store LR isolation, and WSD helpers."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from calcite_v7 import CalciteV7LM
from scripts.phase_r.run_phase_t0_pretrain_velocity import (
    _apply_lr_scale,
    _build_full_and_half_configs,
    _compute_step_loss,
    _estimate_iso_quality_speedup,
    _make_opt,
    _wsd_lr_scale,
    grow_v7_gstack_3_to_6,
)


def _sample_dummy_batch(vocab_size: int, batch_size: int = 2, seq_len: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(1234)
    toks = torch.randint(3, min(128, vocab_size), (batch_size, seq_len + 1), generator=g, dtype=torch.long)
    return toks[:, :-1].contiguous(), toks[:, 1:].contiguous()


def test_gstack_3_to_6_trunk_only() -> None:
    torch.manual_seed(42)
    cfg_full, cfg_half = _build_full_and_half_configs(smoke=True)
    m_half = CalciteV7LM(cfg_half)
    m_full = CalciteV7LM(cfg_full)

    grow_v7_gstack_3_to_6(m_half, m_full, copy_store=False)

    sh = m_half.state_dict()
    sf = m_full.state_dict()
    for key in ("tok_emb.weight", "lm_head.weight", "norm_f.weight"):
        assert torch.equal(sh[key], sf[key]), f"Expected exact 1:1 copy for {key}"

    for i in range(3):
        assert torch.allclose(sf[f"dp_layers.{i + 3}.out_proj.weight"], sh[f"dp_layers.{i}.out_proj.weight"] * 0.5)
        assert torch.allclose(sf[f"mem_mlps.{i + 3}.w_down.weight"], sh[f"mem_mlps.{i}.w_down.weight"] * 0.5)
        assert torch.equal(sf[f"dp_layers.{i}.out_proj.weight"], sh[f"dp_layers.{i}.out_proj.weight"])

    xb, yb = _sample_dummy_batch(cfg_full.vocab_size)
    m_half.eval()
    m_full.eval()
    with torch.no_grad():
        pre_loss = float(F.cross_entropy(m_half(xb, run_store=False).float().reshape(-1, cfg_half.vocab_size), yb.reshape(-1)).item())
        post_loss = float(F.cross_entropy(m_full(xb, run_store=False).float().reshape(-1, cfg_full.vocab_size), yb.reshape(-1)).item())
    assert torch.isfinite(torch.tensor(pre_loss)) and torch.isfinite(torch.tensor(post_loss))
    assert abs(post_loss - pre_loss) < 0.5, f"Unexpected trunk G-Stack loss jump: {post_loss - pre_loss:+.4f}"

    m_full.train()
    m_full.zero_grad(set_to_none=True)
    loss, _ = _compute_step_loss(m_full, xb, yb, run_store=False, vocab_size=cfg_full.vocab_size)
    loss.backward()
    dead = [
        nm
        for nm, p in m_full.named_parameters()
        if p.requires_grad
        and (not nm.startswith("semantic_store."))
        and (p.grad is None or (not torch.isfinite(p.grad).all()) or float(p.grad.abs().max().item()) == 0.0)
    ]
    assert dead == [], f"Dead/non-finite trunk grads after G-Stack: {dead[:5]}"


def test_gstack_3_to_6_with_copy_store() -> None:
    torch.manual_seed(77)
    cfg_full, cfg_half = _build_full_and_half_configs(smoke=True)
    m_half = CalciteV7LM(cfg_half)
    m_full = CalciteV7LM(cfg_full)

    grow_v7_gstack_3_to_6(m_half, m_full, copy_store=True)

    sh = m_half.state_dict()
    sf = m_full.state_dict()
    split_keys = {
        "semantic_store.surp_bias_proj.weight",
        "semantic_store.null_u_proj.weight",
        "semantic_store.copy_gate_fc1.weight",
    }
    matched_count = 0
    for k, v in sh.items():
        if not k.startswith("semantic_store."):
            continue
        if k in split_keys:
            continue
        assert torch.equal(sf[k], v), f"Expected exact bit-for-bit store copy for {k}"
        matched_count += 1
    assert matched_count == 54

    for k in ("semantic_store.surp_bias_proj.weight", "semantic_store.null_u_proj.weight"):
        expected = torch.cat([sh[k] * 0.5, sh[k] * 0.5], dim=1)
        assert torch.allclose(sf[k], expected)

    d_m = int(cfg_half.d_model)
    cg_h = sh["semantic_store.copy_gate_fc1.weight"]
    cg_exp = torch.cat([cg_h[:, :d_m], cg_h[:, d_m : d_m + 3] * 0.5, cg_h[:, d_m : d_m + 3] * 0.5, cg_h[:, d_m + 3 :]], dim=1)
    assert torch.allclose(sf["semantic_store.copy_gate_fc1.weight"], cg_exp)

    xb, yb = _sample_dummy_batch(cfg_full.vocab_size, batch_size=2, seq_len=96)
    m_full.eval()
    with torch.no_grad():
        lg = m_full(xb, run_store=True)
    assert torch.isfinite(lg).all()

    m_full.train()
    m_full.zero_grad(set_to_none=True)
    loss, _ = _compute_step_loss(m_full, xb, yb, run_store=True, vocab_size=cfg_full.vocab_size)
    loss.backward()
    dead = [
        nm
        for nm, p in m_full.named_parameters()
        if p.requires_grad
        and (p.grad is None or (not torch.isfinite(p.grad).all()) or float(p.grad.abs().max().item()) == 0.0)
    ]
    assert dead == [], f"Dead/non-finite trunk+store grads after G-Stack copy_store=True: {dead[:5]}"


def test_make_opt_store_lr_mult_isolation() -> None:
    torch.manual_seed(9)
    cfg_full, _ = _build_full_and_half_configs(smoke=True)
    m_full = CalciteV7LM(cfg_full)
    base_lr = 1.2e-3
    opt = _make_opt(m_full, base_lr=base_lr, device="cpu", store_lr_mult=2.0)

    store_ids = {id(p) for n, p in m_full.named_parameters() if n.startswith("semantic_store.") and p.requires_grad}
    assert len(store_ids) > 0

    if opt.muon_group is not None:
        muon_ids = {id(p) for p in opt.muon_group["params"]}
        assert muon_ids.isdisjoint(store_ids), "semantic_store params must never enter Muon"

    assert opt.adamw is not None
    seen_store: set[int] = set()
    for g in opt.adamw.param_groups:
        g_ids = {id(p) for p in g["params"]}
        if g_ids & store_ids:
            assert g_ids <= store_ids, "Mixed store and non-store params in same AdamW group"
            assert g["lr_mult"] == pytest.approx(2.0)
            assert g["lr"] == pytest.approx(base_lr * 2.0)
            seen_store |= g_ids
        else:
            assert g["lr_mult"] == pytest.approx(1.0)
            assert g["lr"] == pytest.approx(base_lr)
    assert seen_store == store_ids

    _apply_lr_scale(opt, base_lr, 0.5)
    for g in opt.adamw.param_groups:
        g_ids = {id(p) for p in g["params"]}
        expected_lr = base_lr * 0.5 * (2.0 if (g_ids & store_ids) else 1.0)
        assert g["lr"] == pytest.approx(expected_lr)


def test_wsd_lr_scale_and_iso_speedup_clamp() -> None:
    assert _wsd_lr_scale(0.0) == pytest.approx(0.05)
    assert _wsd_lr_scale(0.5) == pytest.approx(1.0)
    assert _wsd_lr_scale(1.0) == pytest.approx(0.10)

    # Ignore run_store=False crossing; clamp cleanly to t_i when v_p <= target_bpb and rs_p is False
    cand_curve = [
        {"elapsed_sec": 7.5, "val_bpb_probe": 3.55, "run_store": False},
        {"elapsed_sec": 8.8, "val_bpb_probe": 3.54, "run_store": True},
        {"elapsed_sec": 10.0, "val_bpb_probe": 3.35, "run_store": True},
    ]
    sp = _estimate_iso_quality_speedup([], cand_curve, target_bpb=3.66, budget_sec=10.0)
    assert sp == pytest.approx(round(10.0 / 8.8, 3))

    # Never report speedup if only run_store=False crossed target
    cand_no_store = [
        {"elapsed_sec": 5.0, "val_bpb_probe": 3.50, "run_store": False},
        {"elapsed_sec": 10.0, "val_bpb_probe": 3.80, "run_store": True},
    ]
    assert _estimate_iso_quality_speedup([], cand_no_store, target_bpb=3.66, budget_sec=10.0) is None
