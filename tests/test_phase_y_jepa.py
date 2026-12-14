"""Unit & anti-collapse invariant tests for Phase Y (`Calcite-JEPA`: `Chunk-JEPA + SIGReg` & `STP`)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v7 import CalciteV7LM, build_calcite_v7_r4_config
from scripts.phase_y.jepa_v7 import (
    CalciteV7JEPAHead,
    SIGRegLoss,
    capture_v7_chunk_latents,
)


def test_sigreg_distinguishes_isotropic_gaussian_from_collapse() -> None:
    """SIGReg must yield O(1) loss on N(0, I) and massive penalty on constant or 1D collapsed embeddings."""
    torch.manual_seed(42)
    sig = SIGRegLoss(num_slices=256, num_knots=17)

    z_iso = torch.randn(1024, 64, requires_grad=True)
    l_iso = sig(z_iso)
    assert torch.isfinite(l_iso)
    assert 0.0 < float(l_iso.item()) < 5.0, f"Unexpected N(0,I) SIGReg={l_iso.item()}"
    l_iso.backward()
    assert z_iso.grad is not None and torch.isfinite(z_iso.grad).all()
    assert float(z_iso.grad.abs().max().item()) > 0.0

    # Global collapse to constant vector -> huge penalty
    z_const = torch.zeros(1024, 64)
    l_const = sig(z_const)
    assert float(l_const.item()) > 50.0 * float(l_iso.item()), (
        f"Constant collapse penalty too weak: {l_const.item()} vs {l_iso.item()}"
    )

    # Dimensional collapse onto 1D subspace -> strong penalty
    v = torch.randn(1024, 1)
    d = F.normalize(torch.randn(1, 64), dim=-1)
    z_rank1 = v @ d * math.sqrt(64.0)
    l_rank1 = sig(z_rank1)
    assert float(l_rank1.item()) > 15.0 * float(l_iso.item()), (
        f"Rank-1 collapse penalty too weak: {l_rank1.item()} vs {l_iso.item()}"
    )


def test_capture_v7_chunk_latents_is_bit_exact_and_live() -> None:
    """Zero-edit hook capture must preserve CalciteV7LM logits bit-for-bit and keep trunk grads live."""
    torch.manual_seed(123)
    cfg = build_calcite_v7_r4_config("r4_puredp_ptrv6", "S1_5M", smoke=True)
    m = CalciteV7LM(cfg).eval()
    xb = torch.randint(3, 128, (2, 64), dtype=torch.long)

    with torch.no_grad():
        lg_ref = m(xb)
        with capture_v7_chunk_latents(m) as cap:
            lg_cap = m(xb)
    assert torch.equal(lg_ref, lg_cap)
    assert cap["z_bar"] is not None and cap["valid_chunk"] is not None
    assert cap["z_bar"].shape[0] == 2 and cap["z_bar"].shape[-1] == cfg.d_model


@pytest.mark.parametrize(
    "mode",
    ("chunk_jepa_sigreg", "stp_geodesic_sigreg", "chunk_jepa_ema", "jepa_ema_stp_direct_sigreg"),
)
def test_jepa_head_gate2_100pct_live_grads_and_padding_invariance(mode: str) -> None:
    """Gate-2: 100% live finite grads across CalciteV7LM + JEPA head, and padding chunks ignored."""
    torch.manual_seed(8901)
    cfg = build_calcite_v7_r4_config("r4_puredp_ptrv6", "S1_5M", smoke=True)
    m = CalciteV7LM(cfg).train()
    head = CalciteV7JEPAHead(cfg.d_model, mode=mode, d_jepa=64, horizons=(1, 2, 4))

    raw = (
        "Key Orion -> 76NT9F6M. Some prose filler for chunk trajectory testing. "
        "Repeat Key Orion -> 76NT9F6M now!"
    ).encode("utf-8")
    seq = torch.tensor([[b + 3 for b in raw], [b + 3 for b in raw]], dtype=torch.long)
    xb, yb = seq[:, :-1], seq[:, 1:]

    with capture_v7_chunk_latents(m) as cap:
        lg = m(xb)
    zb, vc = cap["z_bar"], cap["valid_chunk"]
    assert zb is not None and vc is not None

    ce = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1))
    aux, metrics = head(zb, vc)
    assert torch.isfinite(aux) and float(aux.item()) > 0.0
    assert metrics

    loss = ce + m.get_sparsity_loss() + aux
    loss.backward()

    dead = []
    for name, p in list(m.named_parameters()) + list(head.named_parameters()):
        if not p.requires_grad:
            continue
        if p.grad is None or (not torch.isfinite(p.grad).all()) or float(p.grad.abs().max().item()) == 0.0:
            dead.append(name)
    assert not dead, f"[{mode}] Dead/non-finite Step-0 grads: {dead}"

    # Verify EMA update works cleanly
    head.update_ema()

    # Padding chunks with huge garbage values must not change JEPA/STP loss!
    with torch.no_grad():
        zb_pad = torch.cat((zb.detach(), torch.full((2, 4, cfg.d_model), 1e4)), dim=1)
        vc_pad = torch.cat((vc, torch.zeros((2, 4), dtype=torch.bool)), dim=1)
        torch.manual_seed(999)
        l1, _ = head(zb.detach(), vc)
        torch.manual_seed(999)
        l2, _ = head(zb_pad, vc_pad)
        assert abs(float(l1.item()) - float(l2.item())) < 1e-5, f"[{mode}] Padding leak: {l1} vs {l2}"


def test_sigreg_prevents_jepa_collapse_under_pure_jepa_optimization() -> None:
    """Optimizing Chunk-JEPA + SIGReg alone (no CE!) must reduce prediction error without rank collapse."""
    torch.manual_seed(77)
    D, Dj = 32, 16
    enc = nn.Linear(D, D)
    head = CalciteV7JEPAHead(
        D, mode="chunk_jepa_sigreg", d_jepa=Dj, horizons=(1, 2), lambda_aux=1.0, sigreg_weight=0.10
    )
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=3e-3)

    # Smooth AR(1) latent sequences with true predictable dynamics
    B, M = 16, 20
    xs = [torch.randn(B, D)]
    for _ in range(M - 1):
        xs.append(0.85 * xs[-1] + math.sqrt(1.0 - 0.85**2) * torch.randn(B, D))
    X = torch.stack(xs, dim=1)
    vc = torch.ones((B, M), dtype=torch.bool)

    pred0 = None
    pred_last = None
    for step in range(40):
        opt.zero_grad()
        zb = enc(X)
        loss, met = head(zb, vc)
        loss.backward()
        opt.step()
        if step == 0:
            pred0 = met["jepa_pred"]
        pred_last = met["jepa_pred"]

    assert pred0 is not None and pred_last is not None and pred_last < pred0, (
        f"JEPA pred did not improve: {pred0:.4f} -> {pred_last:.4f}"
    )
    with torch.no_grad():
        assert head.proj is not None and head.proj_norm is not None
        u = head.proj(head.proj_norm(enc(X))).reshape(-1, Dj)
        sv = torch.linalg.svdvals(u - u.mean(dim=0, keepdim=True))
        p = sv / sv.sum().clamp_min(1e-12)
        erank_ratio = math.exp(-(p * torch.log(p.clamp_min(1e-12))).sum().item()) / float(Dj)
    assert erank_ratio > 0.60, f"Representation collapsed! erank_ratio={erank_ratio:.3f}"
