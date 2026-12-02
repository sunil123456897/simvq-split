"""
Unit, Algebra, Triton Parity & Zero-Cheat Tests for `calcite_v7` (`tests/test_calcite_v7.py`).

Covers Probe 1 (`Gated DeltaProduct` `n_h in {2, 4}` + `KDA`) invariants:
1. AST Zero-Cheat purity (zero `re`/`ast`/`calcite_v2`, zero `dict`/`set` in `nn.Module`,
   zero legacy `P_mat`/`VoronoiCrystalLayer`/`ByteInductionCache`/`set_*_active`).
2. Exact Householder reflections (`n_h=1` swap, `n_h=2` 3-cycle, `n_h=4` 5-cycle in 1 step).
3. Free detached residual surprise `u_t = ||v_eff - S k||_2 / sqrt(D)` behavior.
4. Triton vs PyTorch reference forward + backward parity (`n_h in {2, 4}`, `D in {16, 32}`).
5. Norm boundedness over 512 adversarial steps (`L=2048` equivalent).
6. Exact -50.0% linear matrix state RAM vs `CalciteV5LM`, ±1% param budget, 100% AdamW gates.
7. UTF-8 zero mid-cuts & Gate-2 init-std + 100% live finite grads (incl. `byte_chunker.lex_up`).
8. Strict causality (`FP32` & `FP64`).
9. Streaming vs forward parity (`B=1,2`, Unbounded & Ring, full & split prefill+step, `FP32` & `FP64`),
   `argmax == 100%`, `o1_ram_constant`, exact `compute_v7_state_cache_kb` match.
10. Trunk gradient isolation & `return_store_diag` contract.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calcite_v5 import CalciteV5LM, build_calcite_v5_tier_config
from calcite_v7 import (
    CalciteV7LM,
    CalciteV7StreamEngine,
    StoreForwardDiagnostics,
    build_calcite_v7_tier_config,
    compute_v7_linear_matrix_kb,
    compute_v7_state_cache_kb,
)
from calcite_v7.delta_product import _CheckpointedDPMatrixScanFn, _dp_block_scan_jit


FORBIDDEN_IMPORTS = {"re", "ast", "inspect", "subprocess", "json", "pickle", "calcite_v2"}
FORBIDDEN_CALLS = {
    "eval",
    "exec",
    "compile",
    "isupper",
    "islower",
    "isdigit",
    "isalpha",
    "isalnum",
    "startswith",
    "endswith",
    "findall",
    "search",
    "fullmatch",
    "splitlines",
}
FORBIDDEN_NAMES = (
    "VoronoiCrystalLayer",
    "ByteInductionCache",
    "P_mat",
    "set_dca_active",
    "set_bic_active",
)


def test_v7_zero_cheat_ast_purity():
    pkg_dir = ROOT_DIR / "calcite_v7"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) >= 5

    for p in py_files:
        src = p.read_text(encoding="utf-8")
        for bad_tok in FORBIDDEN_NAMES:
            assert bad_tok not in src, f"Forbidden `{bad_tok}` reference in {p.name}"

        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in FORBIDDEN_IMPORTS, (
                        f"Forbidden import `{alias.name}` in {p.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in FORBIDDEN_IMPORTS, (
                    f"Forbidden from-import `{node.module}` in {p.name}"
                )
            elif isinstance(node, ast.Call):
                fn_name = None
                if isinstance(node.func, ast.Name):
                    fn_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    fn_name = node.func.attr
                if fn_name is not None:
                    assert fn_name not in FORBIDDEN_CALLS, (
                        f"Forbidden call `{fn_name}()` in {p.name}:{node.lineno}"
                    )

        for cls_node in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
            is_nn_mod = any(
                (isinstance(b, ast.Attribute) and b.attr == "Module")
                or (isinstance(b, ast.Name) and b.id.endswith("LM"))
                for b in cls_node.bases
            )
            if not is_nn_mod:
                continue
            for sub in ast.walk(cls_node):
                assert not isinstance(sub, (ast.Dict, ast.DictComp, ast.Set, ast.SetComp)), (
                    f"Forbidden dict/set state in nn.Module `{cls_node.name}` ({p.name}:{getattr(sub, 'lineno', '?')})"
                )


def _swap_key(bh: int, d: int, i: int, j: int) -> torch.Tensor:
    k = torch.zeros(bh, d, dtype=torch.float32)
    inv_s2 = 1.0 / (2.0**0.5)
    k[:, i] = inv_s2
    k[:, j] = -inv_s2
    return k


def test_v7_delta_product_exact_s5_reflections_and_cycles():
    torch.manual_seed(0)
    BH, D = 2, 8
    S0 = torch.randn(BH, D, D, dtype=torch.float32)
    q = torch.zeros(1, BH, D, dtype=torch.float32)
    a = torch.ones(1, BH, D, dtype=torch.float32)

    # 1. n_h=1: exact transposition (0 1)
    k1 = _swap_key(BH, D, 0, 1).view(1, BH, 1, D)
    v1 = torch.zeros_like(k1)
    b1 = torch.full((1, BH, 1), 2.0, dtype=torch.float32)
    _, _, S1 = _dp_block_scan_jit(S0, q, k1, v1, b1, a)
    assert float((S1.norm(dim=(1, 2)) - S0.norm(dim=(1, 2))).abs().max().item()) < 1e-5
    assert float((S1[:, :, 0] - S0[:, :, 1]).abs().max().item()) < 1e-5
    assert float((S1[:, :, 1] - S0[:, :, 0]).abs().max().item()) < 1e-5
    assert float((S1[:, :, 2:] - S0[:, :, 2:]).abs().max().item()) < 1e-5

    # 2. n_h=2: exact 3-cycle (0 1 2) in ONE chunk step
    k2 = torch.stack((_swap_key(BH, D, 0, 1), _swap_key(BH, D, 1, 2)), dim=1).unsqueeze(0)
    v2 = torch.zeros_like(k2)
    b2 = torch.full((1, BH, 2), 2.0, dtype=torch.float32)
    _, _, S2 = _dp_block_scan_jit(S0, q, k2, v2, b2, a)
    assert float((S2.norm(dim=(1, 2)) - S0.norm(dim=(1, 2))).abs().max().item()) < 1e-5
    assert float((S2[:, :, 0] - S0[:, :, 1]).abs().max().item()) < 1e-5
    assert float((S2[:, :, 1] - S0[:, :, 2]).abs().max().item()) < 1e-5
    assert float((S2[:, :, 2] - S0[:, :, 0]).abs().max().item()) < 1e-5
    assert float((S2[:, :, 3:] - S0[:, :, 3:]).abs().max().item()) < 1e-5

    # 3. n_h=4: exact 5-cycle (0 1 2 3 4) in ONE chunk step
    k4 = torch.stack(
        (
            _swap_key(BH, D, 0, 1),
            _swap_key(BH, D, 1, 2),
            _swap_key(BH, D, 2, 3),
            _swap_key(BH, D, 3, 4),
        ),
        dim=1,
    ).unsqueeze(0)
    v4 = torch.zeros_like(k4)
    b4 = torch.full((1, BH, 4), 2.0, dtype=torch.float32)
    _, _, S4 = _dp_block_scan_jit(S0, q, k4, v4, b4, a)
    assert float((S4.norm(dim=(1, 2)) - S0.norm(dim=(1, 2))).abs().max().item()) < 1e-5
    for dst, src in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0)):
        assert float((S4[:, :, dst] - S0[:, :, src]).abs().max().item()) < 1e-5
    assert float((S4[:, :, 5:] - S0[:, :, 5:]).abs().max().item()) < 1e-5


def test_v7_free_residual_surprise_behavior():
    torch.manual_seed(7)
    BH, D, N_H = 3, 16, 2
    k_a = F.normalize(torch.randn(BH, N_H, D), dim=-1)
    # Orthogonalize the two sub-step keys so sub-step 1 does not overwrite sub-step 0
    k_a[:, 1] = k_a[:, 1] - (k_a[:, 1] * k_a[:, 0]).sum(dim=-1, keepdim=True) * k_a[:, 0]
    k_a[:, 1] = F.normalize(k_a[:, 1], dim=-1)
    v_a = torch.randn(BH, N_H, D) * 1.2

    q_m = F.normalize(torch.randn(3, BH, D), dim=-1).requires_grad_(True)
    k_m = k_a.unsqueeze(0).expand(3, BH, N_H, D).clone().requires_grad_(True)
    v_m = torch.stack((v_a, v_a, -v_a), dim=0).requires_grad_(True)
    b_m = torch.ones(3, BH, N_H, requires_grad=True)
    a_m = torch.ones(3, BH, D, requires_grad=True)

    out, u_m = _CheckpointedDPMatrixScanFn.apply(q_m, k_m, v_m, b_m, a_m, 8)
    assert not u_m.requires_grad
    assert torch.isfinite(out).all() and torch.isfinite(u_m).all()
    assert (u_m >= 0.0).all() and (u_m <= 1.5).all()

    u0 = float(u_m[0].mean().item())
    u1 = float(u_m[1].mean().item())
    u2 = float(u_m[2].mean().item())
    assert u0 > 0.35, f"Expected high novelty surprise on first write, got {u0:.4f}"
    assert u1 < 1e-3, f"Expected near-zero surprise on repeated write, got {u1:.4f}"
    assert u2 > u0 * 1.4, f"Expected contradiction overwrite spike: u0={u0:.4f}, u2={u2:.4f}"


@pytest.mark.parametrize("n_h", [2, 4])
@pytest.mark.parametrize("head_dim", [16, 32])
def test_v7_triton_vs_reference_fwd_bwd_parity(n_h: int, head_dim: int):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton DeltaProduct parity test")

    from calcite_v7.dp_triton import dp_matrix_scan_triton, is_dp_triton_available

    dev = torch.device("cuda")
    if not is_dp_triton_available(dev, head_dim, n_h):
        pytest.skip("Triton DeltaProduct backend unavailable")

    torch.manual_seed(2026 + 100 * n_h + head_dim)
    M_len, BH, D = 73, 10, head_dim
    q0 = F.normalize(torch.randn(M_len, BH, D, device=dev, dtype=torch.float32), dim=-1)
    k0 = F.normalize(torch.randn(M_len, BH, n_h, D, device=dev, dtype=torch.float32), dim=-1)
    v0 = torch.randn(M_len, BH, n_h, D, device=dev, dtype=torch.float32) * 1.5
    b0 = 2.0 * torch.sigmoid(torch.randn(M_len, BH, n_h, device=dev, dtype=torch.float32))
    a0 = torch.sigmoid(1.5 + torch.randn(M_len, BH, D, device=dev, dtype=torch.float32))

    def _run_scan(use_triton: bool):
        q = q0.clone().detach().requires_grad_(True)
        k = k0.clone().detach().requires_grad_(True)
        v = v0.clone().detach().requires_grad_(True)
        b = b0.clone().detach().requires_grad_(True)
        a = a0.clone().detach().requires_grad_(True)
        if use_triton:
            out, u = dp_matrix_scan_triton(q, k, v, b, a, Bc=8)
        else:
            out, u = _CheckpointedDPMatrixScanFn.apply(q, k, v, b, a, 8)
        weights = torch.sin(torch.arange(out.numel(), device=dev, dtype=torch.float32).view_as(out))
        loss = (out * weights).sum()
        loss.backward()
        return out.detach(), u.detach(), (q.grad, k.grad, v.grad, b.grad, a.grad)

    out_ref, u_ref, grads_ref = _run_scan(False)
    out_tri, u_tri, grads_tri = _run_scan(True)
    assert float((out_ref - out_tri).abs().max().item()) < 5e-5
    assert float((u_ref - u_tri).abs().max().item()) < 5e-5

    for nm, gr, gt in zip(("dq", "dk", "dv", "db", "da"), grads_ref, grads_tri):
        max_abs = float((gr - gt).abs().max().item())
        rel_l2 = float((gr - gt).norm().item() / (gr.norm().item() + 1e-6))
        assert max_abs < 2e-4, f"Triton n_h={n_h} D={D} `{nm}` max_abs={max_abs:.3e}"
        assert rel_l2 < 1e-3, f"Triton n_h={n_h} D={D} `{nm}` rel_l2={rel_l2:.3e}"

    if head_dim == 32:
        torch.manual_seed(77 + n_h)
        cfg = build_calcite_v7_tier_config("S1_5M", n_h=n_h, smoke=True)
        cfg.mem_dim = 32
        cfg.mem_heads = 2
        cfg.d_model = 128
        model_fast = CalciteV7LM(cfg).to(dev).eval()
        xb = torch.randint(3, 64, (2, 72), device=dev)
        with torch.inference_mode():
            lg_tri = model_fast(xb).float()
            model_fast.set_fast_kernels(False)
            lg_ref = model_fast(xb).float()
            model_fast.set_fast_kernels(True)
            eng = CalciteV7StreamEngine(model_fast)
            lg_stm, _ = eng.prefill(xb, return_all_logits=True)
        assert float((lg_tri - lg_ref).abs().max().item()) < 2e-5
        assert float((lg_tri - lg_stm.float()).abs().max().item()) < 2e-5


@pytest.mark.parametrize("n_h", [2, 4])
def test_v7_norm_bounded_l2048(n_h: int):
    torch.manual_seed(999 + n_h)
    M_len, BH, D = 512, 4, 32
    q_m = F.normalize(torch.randn(M_len, BH, D, dtype=torch.float32), dim=-1)
    k_m = F.normalize(torch.randn(M_len, BH, n_h, D, dtype=torch.float32), dim=-1)
    v_m = torch.randn(M_len, BH, n_h, D, dtype=torch.float32) * 4.0
    b_m = torch.rand(M_len, BH, n_h, dtype=torch.float32) * 2.0
    a_m = torch.full((M_len, BH, D), 0.999, dtype=torch.float32)

    S0 = torch.zeros(BH, D, D, dtype=torch.float32)
    _, _, S_end = _dp_block_scan_jit(S0, q_m, k_m, v_m, b_m, a_m)
    fro_max = float(S_end.norm(dim=(1, 2)).max().item())
    assert torch.isfinite(S_end).all()
    assert fro_max < 60.0, f"DeltaProduct n_h={n_h} norm exploded: S_fro_max={fro_max:.2f}"


def test_v7_half_linear_state_ram_and_param_budget():
    for tier, expected_v5_mat_kb, expected_v7_mat_kb in (
        ("S1_5M", 80.0, 40.0),
        ("S2_25M", 192.0, 96.0),
    ):
        cfg_v5 = build_calcite_v5_tier_config(tier, use_semantic_store=True, store_max_entries=1024)
        v5_mat_kb = (
            len(cfg_v5.mem_after_swa) * cfg_v5.mem_heads * 2 * cfg_v5.mem_dim * cfg_v5.mem_dim * 4
        ) / 1024.0
        assert abs(v5_mat_kb - expected_v5_mat_kb) < 1e-6
        for n_h in (2, 4):
            cfg_v7 = build_calcite_v7_tier_config(
                tier, n_h=n_h, use_semantic_store=True, store_max_entries=1024
            )
            v7_mat_kb = compute_v7_linear_matrix_kb(cfg_v7, acc_bytes=4)
            assert abs(v7_mat_kb - expected_v7_mat_kb) < 1e-6
            assert abs(v7_mat_kb / v5_mat_kb - 0.5) < 1e-9

    # S1_5M parameter budget within ±1.0% of Calcite v6-DensePtr v3 (5,828,462)
    v5_ref = CalciteV5LM(build_calcite_v5_tier_config("S1_5M", use_semantic_store=True))
    v5_params = sum(p.numel() for p in v5_ref.parameters())
    assert v5_params == 5_828_462

    for n_h in (2, 4):
        cfg_v7 = build_calcite_v7_tier_config("S1_5M", n_h=n_h, use_semantic_store=True)
        m_v7 = CalciteV7LM(cfg_v7)
        v7_params = sum(p.numel() for p in m_v7.parameters())
        rel_diff = abs(v7_params - v5_params) / float(v5_params)
        assert rel_diff <= 0.01, f"n_h={n_h} param mismatch: {v7_params:,} vs {v5_params:,} ({rel_diff:.3%})"

        # Verify 0 semantic_store.* and 0 KDA/beta/g_out gate matrices enter Muon (`min(shape) < 32`)
        gate_suffixes = (
            ".alpha_down.weight",
            ".alpha_up.weight",
            ".beta_proj.weight",
            ".g_down.weight",
            ".g_up.weight",
        )
        muon_leaks = []
        for nm, p in m_v7.named_parameters():
            if not p.requires_grad or p.ndim < 2 or min(p.shape) < 32:
                continue
            if nm.startswith("semantic_store.") or nm.endswith(gate_suffixes):
                muon_leaks.append((nm, tuple(p.shape)))
        assert not muon_leaks, f"n_h={n_h} params leaked into Muon group: {muon_leaks}"


@pytest.mark.parametrize("n_h", [2, 4])
def test_v7_utf8_zero_mid_cuts_and_gate2_100pct_live_grads(n_h: int):
    torch.manual_seed(2026 + n_h)
    cfg = build_calcite_v7_tier_config("S1_5M", n_h=n_h, smoke=True)
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg)
    router_p = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    if router_p.is_file():
        model.byte_chunker.load_frozen_router(
            torch.load(router_p, map_location="cpu", weights_only=True)
        )
    else:
        model.byte_chunker.lock_router(True)

    # 1. Zero mid-UTF8 cuts
    model.eval()
    text = "Calcite v7 UTF-8 test: Привет, мир! 東京 🚀🌌🧪 2026 ∑∏∫ " * 3
    ids = [b + 3 for b in text.encode("utf-8")[:160]]
    xb_u = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode():
        _, _, ctx = model.byte_chunker.encode_to_chunks(model.tok_emb(xb_u), xb_u)
        raw_b = (xb_u - 3).clamp(min=0)
        is_cont = (xb_u >= 3) & ((raw_b & 0xC0) == 0x80)
        mid_cuts = int((ctx.b_mask & is_cont).sum().item())
    assert mid_cuts == 0, f"Mid-UTF8 splits detected: {mid_cuts}"

    # 2. Gate-2 init std & 100% live finite grads (incl. byte_chunker.lex_up)
    model.train()
    stds: dict[str, float] = {}
    hooks = []
    targets = [
        ("swa_last", model.swa_blocks[-1]),
        ("dp_0", model.dp_layers[0]),
        ("dp_1", model.dp_layers[-1]),
        ("norm_f", model.norm_f),
    ]
    for nm, mod in targets:
        hooks.append(
            mod.register_forward_hook(
                lambda _m, _i, out, k=nm: stds.__setitem__(
                    k, float((out[0] if isinstance(out, tuple) else out).detach().float().std().item())
                )
            )
        )

    xb = torch.randint(3, cfg.vocab_size, (3, 384))
    yb = torch.randint(3, cfg.vocab_size, (3, 384))
    try:
        lg = model(xb)
        assert torch.isfinite(lg).all()
        ce = F.cross_entropy(lg.reshape(-1, cfg.vocab_size), yb.reshape(-1))
        loss = ce + 1.0 * model.get_sparsity_loss()
        assert torch.isfinite(loss)
        loss.backward()
    finally:
        for h in hooks:
            h.remove()

    for k, v in stds.items():
        assert 0.01 < v <= 1.5, f"Out-of-bounds init std in `{k}`: {v}"

    assert model.byte_chunker.lex_up.weight.grad is not None
    assert float(model.byte_chunker.lex_up.weight.grad.abs().max().item()) > 0.0

    missing, nonfinite = [], []
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            missing.append(nm)
        elif not torch.isfinite(p.grad).all():
            nonfinite.append(nm)
        elif float(p.grad.abs().max().item()) == 0.0:
            missing.append(nm)
    assert not nonfinite, f"Non-finite grads: {nonfinite}"
    assert not missing, f"Zero/missing live grads: {missing}"


@pytest.mark.parametrize("n_h", [2, 4])
def test_v7_strict_causality(n_h: int):
    torch.manual_seed(303 + n_h)
    cfg = build_calcite_v7_tier_config("S1_5M", n_h=n_h, smoke=True, use_semantic_store=True)
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg).eval()
    router_p = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    if router_p.is_file():
        model.byte_chunker.load_frozen_router(
            torch.load(router_p, map_location="cpu", weights_only=True)
        )
    else:
        model.byte_chunker.lock_router(True)

    xb1 = torch.randint(3, cfg.vocab_size, (2, 96))
    xb2 = xb1.clone()
    xb2[:, 48:] = torch.randint(3, cfg.vocab_size, (2, 48))
    with torch.inference_mode():
        lg1 = model(xb1).float()
        lg2 = model(xb2).float()
        diff32_max = float((lg1[:, :48] - lg2[:, :48]).abs().max().item())
        m64 = model.double()
        diff64 = float((m64(xb1)[:, :48] - m64(xb2)[:, :48]).abs().max().item())
    assert diff32_max < 2e-6, f"FP32 future leakage (n_h={n_h}): {diff32_max:.3e}"
    assert diff64 < 1e-6, f"FP64 future leakage (n_h={n_h}): {diff64:.3e}"


@pytest.mark.parametrize("n_h", [2, 4])
@pytest.mark.parametrize("max_entries", [None, 8])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_v7_stream_parity_fp32_unbounded_and_ring(
    n_h: int, batch_size: int, max_entries: int | None
):
    torch.manual_seed(404 + n_h)
    cfg = build_calcite_v7_tier_config(
        "S1_5M", n_h=n_h, smoke=True, use_semantic_store=True, store_max_entries=max_entries
    )
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg).eval()
    router_p = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    if router_p.is_file():
        model.byte_chunker.load_frozen_router(
            torch.load(router_p, map_location="cpu", weights_only=True)
        )
    else:
        model.byte_chunker.lock_router(True)

    with torch.no_grad():
        for dp in model.dp_layers:
            nn.init.normal_(dp.conv_q.weight, std=0.2)
            nn.init.normal_(dp.conv_q.bias, std=0.05)
            nn.init.normal_(dp.conv_k.weight, std=0.2)
            nn.init.normal_(dp.conv_k.bias, std=0.05)
        assert model.semantic_store is not None
        model.semantic_store.null_bias.fill_(0.0)
        model.semantic_store.miss_fc2.weight.normal_(std=0.15)

    s1 = "Calcite v7 DeltaProduct test: Привет мир! Tokyo 東京 2026 [Vault Orion -> 76NT9F6M]. " * 4
    s2 = "Unsynced stream item two: 漢字 🚀 alpha beta gamma Sector Vega cipher #9Z4Q2L8P! " * 4
    enc1 = [b + 3 for b in s1.encode("utf-8")[:256]]
    enc2 = [b + 3 for b in s2.encode("utf-8")[:256]]
    xb = torch.tensor([enc1] if batch_size == 1 else [enc1, enc2], dtype=torch.long)

    with torch.inference_mode():
        lg_batch = model(xb).float()
        eng = CalciteV7StreamEngine(model)
        lg_stream, st = eng.prefill(xb, return_all_logits=True)
        max_err = float((lg_batch - lg_stream.float()).abs().max().item())
        arg_full = float((lg_batch.argmax(-1) == lg_stream.float().argmax(-1)).float().mean().item())

        st_split = eng.init_state(
            batch_size=batch_size, device=xb.device, dtype=model.tok_emb.weight.dtype
        )
        outs_sp = []
        lg_p1, st_split = eng.prefill(xb[:, :128], state=st_split, return_all_logits=True)
        outs_sp.append(lg_p1)
        for t in range(128, 256):
            lt, st_split = eng.step(xb[:, t], st_split)
            outs_sp.append(lt.unsqueeze(1))
        lg_sp = torch.cat(outs_sp, dim=1).float()
        split_err = float((lg_batch - lg_sp).abs().max().item())
        arg_sp = float((lg_batch.argmax(-1) == lg_sp.argmax(-1)).float().mean().item())

    assert max_err < 2e-5, f"Full parity failed (n_h={n_h}, B={batch_size}, cap={max_entries}): {max_err:.3e}"
    assert split_err < 2e-5, f"Split parity failed (n_h={n_h}, B={batch_size}, cap={max_entries}): {split_err:.3e}"
    assert arg_full == 1.0 and arg_sp == 1.0

    if max_entries is not None and batch_size == 1:
        xb_1k = torch.cat([xb[:, :256]] * 4, dim=1)
        with torch.inference_mode():
            _, st_128 = eng.prefill(xb_1k[:, :128])
            _, st_1024 = eng.prefill(xb_1k)
        assert st_128.memory_bytes() == st_1024.memory_bytes()
        cfg_kb = compute_v7_state_cache_kb(
            cfg, 32768, dtype_bytes=model.tok_emb.weight.element_size(), int_bytes=8
        )
        assert abs(st_1024.memory_bytes() / 1024.0 - cfg_kb) < 0.05, (
            f"Live RAM ({st_1024.memory_bytes()/1024.0:.2f} KB) != formula ({cfg_kb:.2f} KB)"
        )


@pytest.mark.parametrize("n_h", [2, 4])
@pytest.mark.parametrize("max_entries", [None, 6])
def test_v7_fp64_b2_split_parity(n_h: int, max_entries: int | None):
    torch.manual_seed(707 + n_h)
    cfg = build_calcite_v7_tier_config(
        "S1_5M", n_h=n_h, smoke=True, use_semantic_store=True, store_max_entries=max_entries
    )
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg).double().eval()
    model.byte_chunker.lock_router(True)

    with torch.no_grad():
        for dp in model.dp_layers:
            nn.init.normal_(dp.conv_q.weight, std=0.2)
            nn.init.normal_(dp.conv_k.weight, std=0.2)
        assert model.semantic_store is not None
        model.semantic_store.null_bias.fill_(0.0)
        model.semantic_store.miss_fc2.weight.normal_(std=0.15)

    s1 = "FP64 DeltaProduct audit: Привет мир! Tokyo 東京 2026 [Vault Orion -> 76NT9F6M]. " * 3
    s2 = "FP64 Unsynced item two: 漢字 🚀 Sector Vega cipher #9Z4Q2L8P! " * 3
    xb = torch.tensor(
        [[b + 3 for b in s1.encode("utf-8")[:160]], [b + 3 for b in s2.encode("utf-8")[:160]]],
        dtype=torch.long,
    )

    with torch.inference_mode():
        lg_batch = model(xb)
        eng = CalciteV7StreamEngine(model)
        lg_full, _ = eng.prefill(xb, return_all_logits=True)
        st_sp = eng.init_state(batch_size=2, device=xb.device, dtype=torch.float64)
        outs_sp = [eng.prefill(xb[:, :80], state=st_sp, return_all_logits=True)[0]]
        for t in range(80, 160):
            lt, st_sp = eng.step(xb[:, t], st_sp)
            outs_sp.append(lt.unsqueeze(1))
        lg_split = torch.cat(outs_sp, dim=1)

    err_full = float((lg_batch - lg_full).abs().max().item())
    err_split = float((lg_batch - lg_split).abs().max().item())
    assert err_full < 5e-6, f"FP64 B=2 full parity failed (n_h={n_h}, cap={max_entries}): {err_full:.3e}"
    assert err_split < 5e-6, f"FP64 B=2 split parity failed (n_h={n_h}, cap={max_entries}): {err_split:.3e}"


@pytest.mark.parametrize("n_h", [2, 4])
def test_v7_store_trunk_grad_isolation_and_diag(n_h: int):
    torch.manual_seed(607 + n_h)
    cfg = build_calcite_v7_tier_config("S1_5M", n_h=n_h, smoke=True, use_semantic_store=True)
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg)
    model.byte_chunker.lock_router(True)

    # 1. Exact return_store_diag parity & detached fields
    model.eval()
    xb = torch.randint(3, cfg.vocab_size, (2, 64), dtype=torch.long)
    with torch.no_grad():
        lg_plain = model(xb)
        lg_diag, diag = model(xb, return_store_diag=True)
    assert isinstance(diag, StoreForwardDiagnostics)
    assert float((lg_plain - lg_diag).abs().max().item()) == 0.0
    for f_t in (diag.g_copy, diag.c_hit, diag.miss_logits, diag.lm_logits):
        assert not f_t.requires_grad and torch.isfinite(f_t).all()

    # 2. Zero gradient leakage from semantic_store into dp_layers / swa_blocks / tok_emb
    model.train()
    model.zero_grad(set_to_none=True)
    e_tok = model.tok_emb(xb)
    z_in, h_lex, ctx = model.byte_chunker.encode_to_chunks(e_tok, xb)
    h = z_in
    for swa_i, blk in enumerate(model.swa_blocks):
        h = blk(h)
        mem_i = model._mem_at_swa[swa_i]
        if mem_i >= 0:
            h = h + model.dp_layers[mem_i](model.dp_norms[mem_i](h), h_lex=h_lex)
            h = h + model.mem_mlps[mem_i](model.mem_mlp_norms[mem_i](h))
    assert model.semantic_store is not None
    u_w = torch.stack([dp.last_write_surprise.mean(dim=-1) for dp in model.dp_layers], dim=-1)
    u_q = torch.stack([dp.last_query_surprise.mean(dim=-1) for dp in model.dp_layers], dim=-1)
    store_ctx = model.semantic_store.build_batch_store(h, u_w, u_q, ctx)
    dec_pre = model.byte_chunker.decode_pre_mlp(h, ctx)
    _, copy_probs, c_hit, g_copy = model.semantic_store.read_batch(
        dec_pre, store_ctx, ctx, u_q, model.tok_emb.weight
    )
    miss_logits = model.semantic_store.compute_miss_logits(dec_pre, c_hit, g_copy)
    store_loss = (
        copy_probs.pow(2).sum()
        + c_hit.pow(2).sum()
        + g_copy.pow(2).sum()
        + miss_logits.pow(2).sum()
        + model.get_sparsity_loss()
    )
    store_loss.backward()

    for nm, p in model.named_parameters():
        if nm.startswith(("dp_layers.", "swa_blocks.", "tok_emb.")):
            g_max = 0.0 if p.grad is None else float(p.grad.abs().max().item())
            assert g_max == 0.0, f"Gradient leaked from SemanticStore into `{nm}`: {g_max:.3e}"
