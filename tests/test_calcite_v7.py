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
import copy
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
    BlockAttnRes,
    BoundedEpisodicAttention,
    CalciteV7LM,
    CalciteV7StreamEngine,
    CausalByteSSMBlock,
    DensePtrV4Store,
    DensePtrV5Store,
    DensePtrV6Store,
    GatedDeltaProductLayer,
    HNetByteChunker,
    MoRDepthRouter,
    SharedKVLocalSWABlock,
    SpaceByteSSMChunker,
    StoreForwardDiagnostics,
    TernaryQATLinear,
    accelerate_v7_lut_model,
    apply_v7_ternary_qat,
    associative_ema_scan,
    build_calcite_v7_probe2_config,
    build_calcite_v7_probe2a_config,
    build_calcite_v7_probe3_config,
    build_calcite_v7_probe4_config,
    build_calcite_v7_probe4b_config,
    build_calcite_v7_probe4c_config,
    build_calcite_v7_probe4d_config,
    build_calcite_v7_r3_config,
    build_calcite_v7_r4_config,
    build_calcite_v7_tier_config,
    compute_v7_linear_matrix_kb,
    compute_v7_state_cache_kb,
    denseptr_fuse_logits_triton,
    denseptr_ptr_scatter_triton,
    denseptr_push_byte_triton,
    denseptr_score_topk_triton,
    dp_prefill_scan_triton,
    dp_step_triton,
    ema_scan_triton,
    get_fast_cpu_ops_info,
    is_fast_cpu_ops_available,
    is_fast_triton_ops_available,
    pack_v7_model_2bit_lut,
    rms_match,
    spacebyte_enforce_max_span_triton,
)
from simvq_split.quant_lut import compute_2bit_lut_footprint
from calcite_v7.delta_product import (
    _CheckpointedDPMatrixScanFn,
    _CheckpointedDPMatrixScanWithHistFn,
    _dp_block_scan_jit,
)
from calcite_v7.dp_triton import dp_matrix_scan_triton_with_hist, is_dp_triton_available
from calcite_v7.episodic_attn import _compute_kv_ring_lifetime_jit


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


# ---------------------------------------------------------------------------
# Probe 2: 3:1 Gated DeltaProduct + In-Trunk Bounded Episodic Attention
# ---------------------------------------------------------------------------


def test_v7_probe2_config_param_budget_ram_and_no_semantic_store():
    from scripts.muon_opt import MuonAdamWHybrid

    v5_ref = CalciteV5LM(build_calcite_v5_tier_config("S1_5M", use_semantic_store=True))
    v5_params = sum(p.numel() for p in v5_ref.parameters())

    cfg_p2 = build_calcite_v7_probe2_config("S1_5M", ring_cap=384, local_window=64, n_h=4)
    m_p2 = CalciteV7LM(cfg_p2)
    p2_params = sum(p.numel() for p in m_p2.parameters())

    assert m_p2.semantic_store is None
    assert len(m_p2.swa_blocks) == 0
    assert len(m_p2.dp_layers) == 3
    assert len(m_p2.bea_blocks) == 1
    assert abs(p2_params - v5_params) / v5_params < 0.015, (
        f"Probe 2 S1_5M param drift > 1.5%: {p2_params} vs v5 {v5_params}"
    )

    ram_32k_kb = compute_v7_state_cache_kb(cfg_p2, seq_len=32768, dtype_bytes=2, int_bytes=8)
    assert ram_32k_kb <= 600.0, f"Probe 2 32K O(1) RAM exceeded 600 KB: {ram_32k_kb:.2f} KB"

    # Every BEA control parameter must route to AdamW (min(shape) < 32 or ndim < 2)
    opt = MuonAdamWHybrid(
        m_p2,
        base_lr=1.8e-3,
        weight_decay=0.04,
        muon_lr_mult=6.0,
        device="cpu",
        woodbury_lr_mult=1.0,
        protect_crystal=False,
    )
    muon_ids = {id(p) for g in opt.param_groups if g.get("is_muon", False) for p in g["params"]}
    bea_ctrl_keys = (
        "logit_scale_logit",
        "gamma_log_logit",
        "gamma_rel_logit",
        "slot_prior_proj",
        "null_v",
        "null_bias",
        "null_len_logit",
        "null_q_proj",
    )
    for nm, p in m_p2.named_parameters():
        if any(k in nm for k in bea_ctrl_keys):
            assert id(p) not in muon_ids, f"BEA control param `{nm}` leaked into Muon!"

    # Config rejects semantic store with p2_3to1_episodic
    cfg_bad = build_calcite_v7_probe2_config("S1_5M", smoke=True)
    cfg_bad.use_semantic_store = True
    with pytest.raises(ValueError, match="use_semantic_store=False"):
        CalciteV7LM(cfg_bad)


def test_v7_probe2_eviction_keeps_high_surprise_and_cap_toggle():
    # 1. Exact lifetime eviction test: high-surprise needle survives over low-surprise filler
    M, W, cap = 40, 8, 6
    imp = torch.full((1, M), 0.1, dtype=torch.float64)
    valid = torch.ones((1, M), dtype=torch.bool)
    imp[0, 2] = 1.45  # early needle
    imp[0, 5] = 1.30  # second needle
    evict_at, tot_ev = _compute_kv_ring_lifetime_jit(imp, valid, W, cap)
    assert tot_ev > 0
    # Both high-surprise needles survive all the way to query M - 1
    assert int(evict_at[0, 2].item()) > M - 1
    assert int(evict_at[0, 5].item()) > M - 1
    # Low-surprise filler chunks are evicted before M - 1
    assert int((evict_at[0, : M - W] <= M - 1).sum().item()) == (M - W - cap)

    # 2. Zero-retraining cap toggle: when M <= W + cap, cap=M == cap=None with 0.0 diff
    torch.manual_seed(911)
    bea = BoundedEpisodicAttention(d_model=64, n_heads=4, n_kv_heads=4, local_window=8, ring_cap=16).eval()
    x = torch.randn(2, 24, 64)
    u_dp = torch.rand(2, 24)
    with torch.no_grad():
        y_cap = bea(x, u_dp=u_dp)
        bea.ring_cap = None
        y_unb = bea(x, u_dp=u_dp)
    assert float((y_cap - y_unb).abs().max().item()) == 0.0

    # When M > W + cap, cap=M actively evicts while cap=None retains all
    x_long = torch.randn(1, 48, 64)
    u_long = torch.rand(1, 48)
    with torch.no_grad():
        bea.ring_cap = None
        y_long_unb = bea(x_long, u_dp=u_long)
        assert bea._last_evictions_mean == 0.0
        bea.ring_cap = 8
        y_long_cap = bea(x_long, u_dp=u_long)
        assert bea._last_evictions_mean > 0.0
    assert float((y_long_unb - y_long_cap).abs().max().item()) > 1e-4


def test_v7_probe2_length_invariant_null_sink():
    torch.manual_seed(922)
    bea = BoundedEpisodicAttention(
        d_model=64, n_heads=4, n_kv_heads=4, local_window=16, ring_cap=None
    ).eval()
    with torch.no_grad():
        # Set uniform random orthogonal-like filler keys & calibrate c_len=1.0 for exact log-N invariance
        bea.gamma_log_logit.fill_(-12.0)  # ~0
        bea.gamma_rel_logit.fill_(-12.0)  # ~0
        bea.null_len_logit.fill_(0.54132485)  # softplus(0.54132) ~= 1.0
        bea.null_bias.fill_(1.0)
        bea.slot_prior_proj.weight.zero_()
        bea.slot_prior_proj.bias.zero_()
        bea.null_q_proj.weight.zero_()

        x_full = torch.randn(4, 256, 64)
        # Compare null mass at query t=15 (16 visible keys) vs t=255 (256 visible keys)
        _ = bea(x_full[:, :16, :])
        m_16 = float(bea._last_null_mass_t.item())
        _ = bea(x_full)
        m_256 = float(bea._last_null_mass_t.item())

    assert abs(m_256 - m_16) < 0.08, f"Null sink mass drifted with N: N=16 {m_16:.4f} vs N=256 {m_256:.4f}"


def test_v7_probe2_gate2_100pct_live_grads_and_zero_mid_utf8():
    torch.manual_seed(933)
    cfg = build_calcite_v7_probe2_config("S1_5M", smoke=True, ring_cap=None)
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg)
    router_p = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    if router_p.is_file():
        model.byte_chunker.load_frozen_router(
            torch.load(router_p, map_location="cpu", weights_only=True)
        )
    else:
        model.byte_chunker.lock_router(True)

    sample = (
        "Привет мир! Calcite v7 Probe 2 3:1 BEA тест: Tokyo 東京 2026 🚀 "
        "[Vault Orion -> 76NT9F6M] αβγ Ω Σ "
    ) * 4
    raw = sample.encode("utf-8")[:192]
    ids = torch.tensor([[b + 3 for b in raw], [b + 3 for b in raw]], dtype=torch.long)

    model.eval()
    with torch.inference_mode():
        _, _, ctx = model.byte_chunker.encode_to_chunks(model.tok_emb(ids), ids)
        raw_b = (ids - 3).clamp(min=0)
        is_cont = (ids >= 3) & ((raw_b & 0xC0) == 0x80)
        mid_cuts = int((ctx.b_mask & is_cont).sum().item())
    assert mid_cuts == 0, f"Mid-UTF8 splits detected in Probe 2: {mid_cuts}"

    model.train()
    logits = model(ids)
    init_std = float(logits.detach().float().std().item())
    assert 0.01 <= init_std <= 1.5, f"Init logits std out of [0.01, 1.5]: {init_std:.4f}"
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1))
    loss.backward()

    dead: list[str] = []
    nonfinite: list[str] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or float(p.grad.abs().max().item()) == 0.0:
            dead.append(name)
        elif not torch.isfinite(p.grad).all():
            nonfinite.append(name)
    assert not nonfinite, f"Non-finite Probe 2 grads: {nonfinite}"
    assert not dead, f"Dead Probe 2 trainable params: {dead}"


def test_v7_probe2_strict_causality():
    torch.manual_seed(944)
    cfg = build_calcite_v7_probe2_config("S1_5M", smoke=True, ring_cap=6, local_window=8)
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg).eval()
    model.byte_chunker.lock_router(True)

    xb = torch.randint(3, 128, (2, 160), dtype=torch.long)
    xb_mut = xb.clone()
    xb_mut[:, 96:] = torch.randint(3, 128, (2, 64), dtype=torch.long)

    with torch.no_grad():
        lg1 = model(xb)
        lg2 = model(xb_mut)
    diff_f32 = float((lg1[:, :96] - lg2[:, :96]).abs().max().item())
    assert diff_f32 < 2e-6, f"Probe 2 FP32 causality leak: {diff_f32:.3e}"

    model64 = model.double()
    with torch.no_grad():
        d1 = model64(xb)
        d2 = model64(xb_mut)
    diff_f64 = float((d1[:, :96] - d2[:, :96]).abs().max().item())
    assert diff_f64 < 1e-6, f"Probe 2 FP64 causality leak: {diff_f64:.3e}"


def test_v7_probe2_bea_isolated_fp64_split_parity_across_eviction():
    torch.manual_seed(955)
    W, cap, M, split_t = 8, 6, 40, 20
    bea = BoundedEpisodicAttention(
        d_model=64, n_heads=4, n_kv_heads=4, local_window=W, ring_cap=cap
    ).double().eval()
    x = torch.randn(1, M, 64, dtype=torch.float64)
    u_dp = torch.rand(1, M, dtype=torch.float64)
    # Inject distinct surprise spikes to exercise eviction & tie-breaking
    u_dp[0, 3] = 1.4
    u_dp[0, 11] = 1.35
    u_dp[0, 19] = 1.45

    with torch.no_grad():
        y_batch = bea(x, u_dp=u_dp)
        assert bea._last_evictions_mean > 0.0

        st_full = bea.init_stream_state(1, x.device, torch.float64)
        y_prefill = bea.prefill_with_state(x, u_dp, st_full)

        st_sp = bea.init_stream_state(1, x.device, torch.float64)
        y_p1 = bea.prefill_with_state(x[:, :split_t], u_dp[:, :split_t], st_sp)
        outs = [y_p1]
        for t in range(split_t, M):
            yt = bea.step(x[:, t], u_dp[:, t], st_sp)
            outs.append(yt.unsqueeze(1))
        y_split = torch.cat(outs, dim=1)

        st_step = bea.init_stream_state(1, x.device, torch.float64)
        y_steps = torch.stack(
            [bea.step(x[:, t], u_dp[:, t], st_step) for t in range(M)], dim=1
        )

    err_prefill = float((y_batch - y_prefill).abs().max().item())
    err_split = float((y_batch - y_split).abs().max().item())
    err_steps = float((y_batch - y_steps).abs().max().item())
    assert err_prefill < 1e-12, f"BEA FP64 prefill parity failed: {err_prefill:.3e}"
    assert err_split < 1e-12, f"BEA FP64 split parity across eviction failed: {err_split:.3e}"
    assert err_steps < 1e-12, f"BEA FP64 step-by-step parity across eviction failed: {err_steps:.3e}"


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("ring_cap", [None, 8])
def test_v7_probe2_full_model_stream_parity_unbounded_and_ring(
    batch_size: int, ring_cap: int | None
):
    torch.manual_seed(966 + batch_size + (0 if ring_cap is None else ring_cap))
    cfg = build_calcite_v7_probe2_config(
        "S1_5M", smoke=True, local_window=10, ring_cap=ring_cap, n_h=4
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

    s1 = "Calcite v7 Probe 2 3:1 BEA test: Привет мир! Tokyo 東京 2026 [Vault Orion -> 76NT9F6M]. " * 4
    s2 = "Unsynced BEA stream item two: 漢字 🚀 alpha beta gamma Sector Vega cipher #9Z4Q2L8P! " * 4
    enc1 = [b + 3 for b in s1.encode("utf-8")[:256]]
    enc2 = [b + 3 for b in s2.encode("utf-8")[:256]]
    xb = torch.tensor([enc1] if batch_size == 1 else [enc1, enc2], dtype=torch.long)

    with torch.inference_mode():
        lg_batch = model(xb).float()
        eng = CalciteV7StreamEngine(model)
        lg_stream, _ = eng.prefill(xb, return_all_logits=True)
        max_err = float((lg_batch - lg_stream.float()).abs().max().item())
        arg_full = float((lg_batch.argmax(-1) == lg_stream.float().argmax(-1)).float().mean().item())

        st_sp = eng.init_state(
            batch_size=batch_size, device=xb.device, dtype=model.tok_emb.weight.dtype
        )
        outs_sp = [eng.prefill(xb[:, :128], state=st_sp, return_all_logits=True)[0]]
        for t in range(128, 256):
            lt, st_sp = eng.step(xb[:, t], st_sp)
            outs_sp.append(lt.unsqueeze(1))
        lg_sp = torch.cat(outs_sp, dim=1).float()
        split_err = float((lg_batch - lg_sp).abs().max().item())
        arg_sp = float((lg_batch.argmax(-1) == lg_sp.argmax(-1)).float().mean().item())

    assert max_err < 2e-5, f"Probe 2 full parity failed (B={batch_size}, cap={ring_cap}): {max_err:.3e}"
    assert split_err < 2e-5, f"Probe 2 split parity failed (B={batch_size}, cap={ring_cap}): {split_err:.3e}"
    assert arg_full == 1.0 and arg_sp == 1.0

    # Also verify exact return_store_diag non-store fallback
    with torch.no_grad():
        lg_d, diag = model(xb[:, :64], return_store_diag=True)
    assert isinstance(diag, StoreForwardDiagnostics)
    assert float((model(xb[:, :64]) - lg_d).abs().max().item()) == 0.0

    if ring_cap is not None and batch_size == 1:
        xb_1k = torch.cat([xb[:, :256]] * 4, dim=1)
        with torch.inference_mode():
            _, st_128 = eng.prefill(xb_1k[:, :128])
            _, st_1024 = eng.prefill(xb_1k)
        assert st_128.memory_bytes() == st_1024.memory_bytes()
        cfg_kb = compute_v7_state_cache_kb(
            cfg, 32768, dtype_bytes=model.tok_emb.weight.element_size(), int_bytes=8
        )
        assert abs(st_1024.memory_bytes() / 1024.0 - cfg_kb) < 0.05, (
            f"Probe 2 live RAM ({st_1024.memory_bytes()/1024.0:.2f} KB) != formula ({cfg_kb:.2f} KB)"
        )


# ---------------------------------------------------------------------------
# Probe 2A (Option A): 2x SWA + 2x BEA + 2x DP(n_h=4) + DensePtrV4Store
# ---------------------------------------------------------------------------


def test_v7_probe2a_param_budget_ram_muon_and_trunk_grad_isolation():
    from scripts.muon_opt import MuonAdamWHybrid

    v5_ref = CalciteV5LM(build_calcite_v5_tier_config("S1_5M", use_semantic_store=True))
    v5_params = sum(p.numel() for p in v5_ref.parameters())

    cfg_2a = build_calcite_v7_probe2a_config("S1_5M")
    m_2a = CalciteV7LM(cfg_2a)
    p2a_params = sum(p.numel() for p in m_2a.parameters())

    assert isinstance(m_2a.semantic_store, DensePtrV4Store)
    assert len(m_2a.swa_blocks) == 2
    assert len(m_2a.bea_blocks) == 2
    assert len(m_2a.dp_layers) == 2
    assert abs(p2a_params - v5_params) / v5_params < 0.015, (
        f"Probe 2A S1_5M param drift > 1.5%: {p2a_params} vs v5 {v5_params}"
    )

    ram_32k_kb = compute_v7_state_cache_kb(cfg_2a, seq_len=32768, dtype_bytes=2, int_bytes=8)
    assert ram_32k_kb <= 600.0, f"Probe 2A 32K O(1) RAM exceeded 600 KB: {ram_32k_kb:.2f} KB"

    # Zero BEA control params & zero DensePtrV4Store params in Muon
    opt = MuonAdamWHybrid(
        m_2a,
        base_lr=1.8e-3,
        weight_decay=0.04,
        muon_lr_mult=6.0,
        device="cpu",
        woodbury_lr_mult=1.0,
        protect_crystal=False,
    )
    muon_ids = {id(p) for g in opt.param_groups if g.get("is_muon", False) for p in g["params"]}
    bea_ctrl_keys = (
        "logit_scale_logit",
        "gamma_log_logit",
        "gamma_rel_logit",
        "slot_prior_proj",
        "null_v",
        "null_bias",
        "null_len_logit",
        "null_q_proj",
    )
    for nm, p in m_2a.named_parameters():
        if nm.startswith("semantic_store.") or any(k in nm for k in bea_ctrl_keys):
            assert id(p) not in muon_ids, f"Param `{nm}` leaked into Muon!"

    # Zero gradient leakage from DensePtrV4Store into trunk & live g_miss even when g_copy is tiny
    torch.manual_seed(977)
    cfg_sm = build_calcite_v7_probe2a_config("S1_5M", smoke=True)
    cfg_sm.use_fast_kernels = False
    model = CalciteV7LM(cfg_sm)
    model.byte_chunker.lock_router(True)
    model.train()
    model.zero_grad(set_to_none=True)

    xb = torch.randint(3, cfg_sm.vocab_size, (2, 96), dtype=torch.long)
    e_tok = model.tok_emb(xb)
    z_in, h_lex, ctx = model.byte_chunker.encode_to_chunks(e_tok, xb)
    h = model.swa_blocks[0](z_in)
    h = model.swa_blocks[1](h)
    h = h + model.dp_layers[0](model.dp_norms[0](h), h_lex=h_lex)
    h = h + model.mem_mlps[0](model.mem_mlp_norms[0](h))
    h = model.bea_blocks[0](
        h, u_dp=model.dp_layers[0].last_write_surprise.mean(dim=-1), valid_chunk=ctx.valid_chunk
    )
    h = h + model.dp_layers[1](model.dp_norms[1](h), h_lex=h_lex)
    h = h + model.mem_mlps[1](model.mem_mlp_norms[1](h))
    u_w = torch.stack([dp.last_write_surprise.mean(dim=-1) for dp in model.dp_layers], dim=-1)
    u_q = torch.stack([dp.last_query_surprise.mean(dim=-1) for dp in model.dp_layers], dim=-1)
    h = model.bea_blocks[1](h, u_dp=u_w.mean(dim=-1), valid_chunk=ctx.valid_chunk)

    assert isinstance(model.semantic_store, DensePtrV4Store)
    store_ctx = model.semantic_store.build_batch_store(h, u_w, u_q, ctx)
    dec_pre = model.byte_chunker.decode_pre_mlp(h, ctx)
    _, copy_probs, c_hit, g_copy = model.semantic_store.read_batch(
        dec_pre, store_ctx, ctx, u_q, model.tok_emb.weight
    )
    miss_logits = model.semantic_store.compute_miss_logits(dec_pre, c_hit, g_copy)
    # Verify exact zero miss_logits when g_copy == 0 (n_vis == 0)
    zero_miss = model.semantic_store.compute_miss_logits(dec_pre, c_hit, torch.zeros_like(g_copy))
    assert float(zero_miss.abs().max().item()) == 0.0

    store_loss = (
        copy_probs.pow(2).sum()
        + c_hit.pow(2).sum()
        + g_copy.pow(2).sum()
        + miss_logits.pow(2).sum()
        + model.get_sparsity_loss()
    )
    store_loss.backward()

    for nm, p in model.named_parameters():
        if nm.startswith(("dp_layers.", "swa_blocks.", "bea_blocks.", "tok_emb.")):
            g_max = 0.0 if p.grad is None else float(p.grad.abs().max().item())
            assert g_max == 0.0, f"Gradient leaked from DensePtrV4Store into `{nm}`: {g_max:.3e}"
    assert model.semantic_store.miss_gate_fc1.weight.grad is not None
    assert float(model.semantic_store.miss_gate_fc1.weight.grad.abs().max().item()) > 0.0
    assert model.semantic_store.miss_gate_fc2.weight.grad is not None
    assert float(model.semantic_store.miss_gate_fc2.weight.grad.abs().max().item()) > 0.0


def test_v7_probe2a_denseptr_v4_fp64_parity_and_recency_uninverted():
    torch.manual_seed(988)
    d_model = 64
    store = DensePtrV4Store(
        d_model=d_model,
        vocab_size=259,
        n_surp_layers=2,
        lex_dim_per_head=16,
        sem_dim=12,
        ptr_dim=12,
        payload_len=12,
        write_win=24,
        query_win=16,
        top_k=4,
        min_byte_lag=12,
        max_entries=6,
    ).double().eval()

    # 1. Regression check: negative b_slot=-0.62 on matching NEW (rel=0.58) gets strictly
    #    higher recency boost than OLD (b_slot=+1.9, rel=0.17) both at init (4.0) and trained (2.0 -> ~8.5)
    cos_old = torch.tensor(0.73, dtype=torch.float64)
    cos_new = torch.tensor(0.80, dtype=torch.float64)
    bs_old = torch.tensor(1.90, dtype=torch.float64)
    bs_new = torch.tensor(-0.62, dtype=torch.float64)
    mg_old = float((torch.sigmoid(16.0 * (cos_old - 0.24)) * torch.sigmoid(1.5 * (bs_old + 1.2))).item())
    mg_new = float((torch.sigmoid(16.0 * (cos_new - 0.24)) * torch.sigmoid(1.5 * (bs_new + 1.2))).item())
    gamma_init = float(store._effective_gamma_rec(torch.float64).item())
    assert abs(gamma_init - 4.0) < 1e-4
    assert gamma_init * mg_new * 0.58 > gamma_init * mg_old * 0.17 + 0.9
    with torch.no_grad():
        orig_rec = store.recency_logit.clone()
        store.recency_logit.fill_(2.0)
        gamma_tr = float(store._effective_gamma_rec(torch.float64).item())
        store.recency_logit.copy_(orig_rec)
    assert gamma_tr * mg_new * 0.58 > gamma_tr * mg_old * 0.17 + 2.0

    # 2. Isolated DensePtrV4Store CPU FP64 streaming parity across eviction (< 1e-12)
    from calcite_v5.chunker import ChunkContext

    T, M = 80, 14
    split_t = 40
    tok_ids = torch.randint(3, 128, (1, T), dtype=torch.long)
    # 14 chunks placed every ~5-6 bytes
    gather_pos = torch.linspace(4, T - 1, steps=M).long().unsqueeze(0)
    fire_mask = torch.zeros(1, T, dtype=torch.bool)
    fire_mask[0, gather_pos[0]] = True
    slot_idx = (fire_mask.long().cumsum(dim=1) - 1).clamp(min=0)
    h_byte = torch.randn(1, T, d_model, dtype=torch.float64)
    h_chunk = torch.randn(1, M, d_model, dtype=torch.float64)
    dec_pre = torch.randn(1, T, d_model, dtype=torch.float64)
    u_w = torch.rand(1, M, 2, dtype=torch.float64)
    u_q = torch.rand(1, M, 2, dtype=torch.float64)
    tok_emb_w = torch.randn(259, d_model, dtype=torch.float64)
    valid_mask = torch.ones(1, T, dtype=torch.bool)
    valid_chunk = torch.ones(1, M, dtype=torch.bool)

    ctx_full = ChunkContext(
        b_mask=fire_mask,
        valid_mask=valid_mask,
        p_prob=fire_mask.double(),
        p_chunk=torch.ones(1, M, dtype=torch.float64),
        h_byte=h_byte,
        c_win8=h_byte,
        slot_idx=slot_idx,
        offset_in_chunk=torch.zeros(1, T, dtype=torch.long),
        valid_chunk=valid_chunk,
        token_ids=tok_ids,
        gather_pos=gather_pos,
    )
    with torch.no_grad():
        sctx_full = store.build_batch_store(h_chunk, u_w, u_q, ctx_full)
        _, cp_f, ch_f, gc_f = store.read_batch(dec_pre, sctx_full, ctx_full, u_q, tok_emb_w)
        ml_f = store.compute_miss_logits(dec_pre, ch_f, gc_f)

        # Split prefill (0..split_t) + byte-by-byte step (split_t..T)
        st = store.init_stream_state(1, torch.device("cpu"), torch.float64)
        gp_pre = gather_pos[0][gather_pos[0] < split_t].unsqueeze(0)
        M_pre = gp_pre.size(1)
        ctx_pre = ChunkContext(
            b_mask=fire_mask[:, :split_t],
            valid_mask=valid_mask[:, :split_t],
            p_prob=fire_mask[:, :split_t].double(),
            p_chunk=torch.ones(1, M_pre, dtype=torch.float64),
            h_byte=h_byte[:, :split_t],
            c_win8=h_byte[:, :split_t],
            slot_idx=slot_idx[:, :split_t],
            offset_in_chunk=torch.zeros(1, split_t, dtype=torch.long),
            valid_chunk=torch.ones(1, M_pre, dtype=torch.bool),
            token_ids=tok_ids[:, :split_t],
            gather_pos=gp_pre,
        )
        sctx_pre = store.build_batch_store(h_chunk[:, :M_pre], u_w[:, :M_pre], u_q[:, :M_pre], ctx_pre)
        store.prefill_populate_state(sctx_pre, u_q[:, :M_pre], tok_ids[:, :split_t], slot_idx[:, :split_t], st)
        _, cp_p, ch_p, gc_p = store.read_batch(dec_pre[:, :split_t], sctx_pre, ctx_pre, u_q[:, :M_pre], tok_emb_w)
        ml_p = store.compute_miss_logits(dec_pre[:, :split_t], ch_p, gc_p)

        cp_s, ch_s, gc_s, ml_s = [cp_p], [ch_p], [gc_p], [ml_p]
        c_idx = M_pre
        for t in range(split_t, T):
            store.push_byte_step(tok_ids[:, t], h_byte[:, t], st)
            if bool(fire_mask[0, t].item()):
                store.write_chunk_step(h_chunk[:, c_idx], u_w[:, c_idx], u_q[:, c_idx], c_idx, t, st)
                c_idx += 1
            _, cp_t, ch_t, gc_t = store.read_byte_step(dec_pre[:, t], c_idx - 1, t, st, tok_emb_w)
            ml_t = store.compute_miss_logits(dec_pre[:, t], ch_t, gc_t)
            cp_s.append(cp_t.unsqueeze(1))
            ch_s.append(ch_t.unsqueeze(1))
            gc_s.append(gc_t.unsqueeze(1))
            ml_s.append(ml_t.unsqueeze(1))

        err_cp = float((cp_f - torch.cat(cp_s, dim=1)).abs().max().item())
        err_ch = float((ch_f - torch.cat(ch_s, dim=1)).abs().max().item())
        err_gc = float((gc_f - torch.cat(gc_s, dim=1)).abs().max().item())
        err_ml = float((ml_f - torch.cat(ml_s, dim=1)).abs().max().item())

    assert max(err_cp, err_ch, err_gc, err_ml) < 1e-12, (
        f"DensePtrV4Store FP64 parity failed: cp={err_cp:.3e} ch={err_ch:.3e} gc={err_gc:.3e} ml={err_ml:.3e}"
    )


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("ring_mode", [False, True])
def test_v7_probe2a_gate2_100pct_live_grads_causality_and_stream_parity(
    batch_size: int, ring_mode: bool
):
    torch.manual_seed(999 + batch_size + (10 if ring_mode else 0))
    cfg = build_calcite_v7_probe2a_config(
        "S1_5M",
        bea_local_window=10,
        bea_ring_cap=8 if ring_mode else None,
        store_max_entries=12 if ring_mode else None,
        n_h=4,
        smoke=True,
    )
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg)
    router_p = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    if router_p.is_file():
        model.byte_chunker.load_frozen_router(
            torch.load(router_p, map_location="cpu", weights_only=True)
        )
    else:
        model.byte_chunker.lock_router(True)

    # 1. Zero mid-UTF8 cuts & Gate-2 100% live finite grads (on B=1, ring_mode=False)
    if batch_size == 1 and not ring_mode:
        sample = (
            "Привет мир! Calcite v7 Probe 2A тест: Tokyo 東京 2026 🚀 "
            "[Vault Orion -> 76NT9F6M] αβγ Ω Σ "
        ) * 4
        raw = sample.encode("utf-8")[:192]
        ids_g = torch.tensor([[b + 3 for b in raw], [b + 3 for b in raw]], dtype=torch.long)
        model.eval()
        with torch.inference_mode():
            _, _, ctx = model.byte_chunker.encode_to_chunks(model.tok_emb(ids_g), ids_g)
            raw_b = (ids_g - 3).clamp(min=0)
            is_cont = (ids_g >= 3) & ((raw_b & 0xC0) == 0x80)
            mid_cuts = int((ctx.b_mask & is_cont).sum().item())
        assert mid_cuts == 0, f"Mid-UTF8 splits detected in Probe 2A: {mid_cuts}"

        model.train()
        lg_g = model(ids_g)
        init_std = float(lg_g.detach().float().std().item())
        assert 0.01 <= init_std <= 1.5, f"Init logits std out of [0.01, 1.5]: {init_std:.4f}"
        loss = (
            F.cross_entropy(lg_g[:, :-1].reshape(-1, cfg.vocab_size), ids_g[:, 1:].reshape(-1))
            + model.get_sparsity_loss()
        )
        loss.backward()
        dead = [
            nm
            for nm, p in model.named_parameters()
            if p.requires_grad and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)
        ]
        nonfin = [
            nm
            for nm, p in model.named_parameters()
            if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        assert not nonfin, f"Non-finite Probe 2A grads: {nonfin}"
        assert not dead, f"Dead Probe 2A trainable params: {dead}"
        model.zero_grad(set_to_none=True)

        # Strict causality check
        model.eval()
        xb_c = torch.randint(3, 128, (2, 160), dtype=torch.long)
        xb_m = xb_c.clone()
        xb_m[:, 96:] = torch.randint(3, 128, (2, 64), dtype=torch.long)
        with torch.no_grad():
            c_diff = float((model(xb_c)[:, :96] - model(xb_m)[:, :96]).abs().max().item())
        assert c_diff < 2e-6, f"Probe 2A FP32 causality leak: {c_diff:.3e}"

    # 2. Full + Split streaming parity (`B=1,2`, Unbounded & Ring)
    model.eval()
    with torch.no_grad():
        for dp in model.dp_layers:
            nn.init.normal_(dp.conv_q.weight, std=0.2)
            nn.init.normal_(dp.conv_k.weight, std=0.2)
        assert model.semantic_store is not None
        model.semantic_store.null_bias.fill_(0.0)
        model.semantic_store.miss_fc2.weight.normal_(std=0.15)

    s1 = "Calcite v7 Probe 2A BEA+DensePtrV4: Привет мир! Tokyo 東京 2026 [Vault Orion -> 76NT9F6M]. " * 4
    s2 = "Unsynced item two: 漢字 🚀 alpha beta gamma Sector Vega cipher #9Z4Q2L8P! " * 4
    enc1 = [b + 3 for b in s1.encode("utf-8")[:256]]
    enc2 = [b + 3 for b in s2.encode("utf-8")[:256]]
    xb = torch.tensor([enc1] if batch_size == 1 else [enc1, enc2], dtype=torch.long)

    with torch.inference_mode():
        lg_batch = model(xb).float()
        eng = CalciteV7StreamEngine(model)
        lg_stream, _ = eng.prefill(xb, return_all_logits=True)
        max_err = float((lg_batch - lg_stream.float()).abs().max().item())
        arg_full = float((lg_batch.argmax(-1) == lg_stream.float().argmax(-1)).float().mean().item())

        st_sp = eng.init_state(
            batch_size=batch_size, device=xb.device, dtype=model.tok_emb.weight.dtype
        )
        outs_sp = [eng.prefill(xb[:, :128], state=st_sp, return_all_logits=True)[0]]
        for t in range(128, 256):
            lt, st_sp = eng.step(xb[:, t], st_sp)
            outs_sp.append(lt.unsqueeze(1))
        lg_sp = torch.cat(outs_sp, dim=1).float()
        split_err = float((lg_batch - lg_sp).abs().max().item())
        arg_sp = float((lg_batch.argmax(-1) == lg_sp.argmax(-1)).float().mean().item())

    assert max_err < 2e-5, f"Probe 2A full parity failed (B={batch_size}, ring={ring_mode}): {max_err:.3e}"
    assert split_err < 2e-5, f"Probe 2A split parity failed (B={batch_size}, ring={ring_mode}): {split_err:.3e}"
    assert arg_full == 1.0 and arg_sp == 1.0

    if ring_mode and batch_size == 1:
        xb_1k = torch.cat([xb[:, :256]] * 4, dim=1)
        with torch.inference_mode():
            _, st_128 = eng.prefill(xb_1k[:, :128])
            _, st_1024 = eng.prefill(xb_1k)
        assert st_128.memory_bytes() == st_1024.memory_bytes()
        cfg_kb = compute_v7_state_cache_kb(
            cfg, 32768, dtype_bytes=model.tok_emb.weight.element_size(), int_bytes=8
        )
        assert abs(st_1024.memory_bytes() / 1024.0 - cfg_kb) < 0.05, (
            f"Probe 2A live RAM ({st_1024.memory_bytes()/1024.0:.2f} KB) != formula ({cfg_kb:.2f} KB)"
        )


# ---------------------------------------------------------------------------
# Probe 3: Middle-Cycle MoR + Pass-1 Commit/Read-Only + BlockAttnRes + LoopCD
# ---------------------------------------------------------------------------


def test_v7_probe3_dp_triton_hist_and_readonly_fp64_parity():
    # 1. Isolated FP64 Pass-1 Commit + Read-Only Passes 2..3 exact parity + zero state mutation
    torch.manual_seed(301)
    dp = GatedDeltaProductLayer(
        d_model=64,
        mem_heads=4,
        mem_dim=16,
        n_h=4,
        alpha_rank=16,
        out_gate_rank=16,
        block_size=4,
        use_fast_kernels=False,
    ).double().eval()
    with torch.no_grad():
        nn.init.normal_(dp.conv_q.weight, std=0.2)
        nn.init.normal_(dp.conv_k.weight, std=0.2)

    B, M, D = 2, 19, 64
    x1 = torch.randn(B, M, D, dtype=torch.float64)
    h_lex = torch.randn(B, M, D, dtype=torch.float64)
    x2 = torch.randn(B, M, D, dtype=torch.float64)
    x3 = torch.randn(B, M, D, dtype=torch.float64)

    with torch.no_grad():
        y1_b, s_hist = dp.forward_commit(x1, h_lex=h_lex, need_s_hist=True)
        assert s_hist is not None and s_hist.shape == (B, M, 4, 16, 16)
        y2_b = dp.forward_readonly(x2, s_hist)
        y3_b = dp.forward_readonly(x3, s_hist)

        st = dp.init_stream_state(B, torch.device("cpu"), torch.float64)
        y1_s, y2_s, y3_s = [], [], []
        for t in range(M):
            y1_t = dp.step(x1[:, t], h_lex[:, t], st)
            s_snap = st.S_mat.clone()
            rz_snap = st.ring_z.clone()
            rs_snap = st.running_z_sum.clone()
            sc_snap = st.step_count
            y2_t = dp.read_only_step(x2[:, t], st)
            y3_t = dp.read_only_step(x3[:, t], st)
            assert torch.equal(st.S_mat, s_snap), "read_only_step mutated S_mat!"
            assert torch.equal(st.ring_z, rz_snap), "read_only_step mutated ring_z!"
            assert torch.equal(st.running_z_sum, rs_snap), "read_only_step mutated running_z_sum!"
            assert st.step_count == sc_snap, "read_only_step mutated step_count!"
            y1_s.append(y1_t)
            y2_s.append(y2_t)
            y3_s.append(y3_t)

        err1 = float((y1_b - torch.stack(y1_s, dim=1)).abs().max().item())
        err2 = float((y2_b - torch.stack(y2_s, dim=1)).abs().max().item())
        err3 = float((y3_b - torch.stack(y3_s, dim=1)).abs().max().item())
    assert err1 < 1e-12, f"DP commit FP64 parity failed: {err1:.3e}"
    assert err2 < 1e-12, f"DP readonly pass-2 FP64 parity failed: {err2:.3e}"
    assert err3 < 1e-12, f"DP readonly pass-3 FP64 parity failed: {err3:.3e}"

    # 2. Triton `dp_matrix_scan_triton_with_hist` forward + backward parity (when CUDA available)
    if torch.cuda.is_available() and is_dp_triton_available(torch.device("cuda"), 32, 4):
        dev = torch.device("cuda")
        torch.manual_seed(302)
        M_t, BH_t, nh_t, D_t = 17, 8, 4, 32
        q = F.normalize(torch.randn(M_t, BH_t, D_t, device=dev, dtype=torch.float32), dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(M_t, BH_t, nh_t, D_t, device=dev, dtype=torch.float32), dim=-1).requires_grad_(True)
        v = torch.randn(M_t, BH_t, nh_t, D_t, device=dev, dtype=torch.float32).requires_grad_(True)
        a = torch.sigmoid(torch.randn(M_t, BH_t, D_t, device=dev, dtype=torch.float32)).requires_grad_(True)
        b = (2.0 * torch.sigmoid(torch.randn(M_t, BH_t, nh_t, device=dev, dtype=torch.float32))).requires_grad_(True)

        out_tr, u_tr, sh_tr = dp_matrix_scan_triton_with_hist(q, k, v, b, a, Bc=8)
        go = torch.randn_like(out_tr)
        (out_tr * go).sum().backward()
        g_tr = [t.grad.detach().clone() for t in (q, k, v, b, a)]

        q2, k2, v2, b2, a2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v, b, a)]
        out_ref, u_ref, sh_ref = _CheckpointedDPMatrixScanWithHistFn.apply(q2, k2, v2, b2, a2, 8)
        (out_ref * go).sum().backward()
        g_ref = [t.grad.detach().clone() for t in (q2, k2, v2, b2, a2)]

        assert float((out_tr - out_ref).abs().max().item()) < 1e-5
        assert float((u_tr - u_ref).abs().max().item()) < 1e-5
        assert float((sh_tr - sh_ref).abs().max().item()) < 1e-5
        for idx, (gt, gr) in enumerate(zip(g_tr, g_ref)):
            err_g = float((gt - gr).abs().max().item())
            assert err_g < 2e-4, f"Triton hist backward grad[{idx}] drift: {err_g:.3e}"


def test_v7_probe3_shared_kv_swa_and_block_attnres_fp64_parity():
    torch.manual_seed(305)
    # 1. SharedKVLocalSWABlock commit + readonly FP64 parity + zero ring mutation
    blk = SharedKVLocalSWABlock(d_model=64, n_heads=4, d_ff=128, window_size=8).double().eval()
    B, M, D = 2, 21, 64
    x1 = torch.randn(B, M, D, dtype=torch.float64)
    x2 = torch.randn(B, M, D, dtype=torch.float64)
    with torch.no_grad():
        y1_b, k_st, v_st = blk.forward_commit(x1)
        y2_b = blk.forward_readonly(x2, k_st, v_st)

        k_ring = torch.zeros(B, 8, 4, 16, dtype=torch.float64)
        v_ring = torch.zeros(B, 8, 4, 16, dtype=torch.float64)
        y1_s, y2_s = [], []
        for pos in range(M):
            y1_t, k_ring, v_ring = blk.step_commit(x1[:, pos], k_ring, v_ring, pos)
            kr_snap, vr_snap = k_ring.clone(), v_ring.clone()
            y2_t = blk.step_readonly(x2[:, pos], k_ring, v_ring, pos)
            assert torch.equal(k_ring, kr_snap), "step_readonly mutated k_ring!"
            assert torch.equal(v_ring, vr_snap), "step_readonly mutated v_ring!"
            y1_s.append(y1_t)
            y2_s.append(y2_t)

        err1 = float((y1_b - torch.stack(y1_s, dim=1)).abs().max().item())
        err2 = float((y2_b - torch.stack(y2_s, dim=1)).abs().max().item())
    assert err1 < 1e-12, f"SharedKV SWA commit FP64 parity failed: {err1:.3e}"
    assert err2 < 1e-12, f"SharedKV SWA readonly FP64 parity failed: {err2:.3e}"

    # 2. BlockAttnRes live Step-0 grads + rms_match exact norm + MoRDepthRouter exact 0 skipping
    ar = BlockAttnRes(d_model=64)
    s0 = torch.randn(2, 8, 64, requires_grad=True)
    s1 = torch.randn(2, 8, 64, requires_grad=True)
    s2 = torch.randn(2, 8, 64, requires_grad=True)
    out_ar = ar([s0, s1, s2])
    out_ar.pow(2).sum().backward()
    assert ar.query.grad is not None and float(ar.query.grad.abs().max().item()) > 0.0
    assert (
        ar.key_norm.weight.grad is not None
        and float(ar.key_norm.weight.grad.abs().max().item()) > 0.0
    )

    x_cd = torch.randn(2, 8, 64, dtype=torch.float64) * 3.0
    ref_cd = torch.randn(2, 8, 64, dtype=torch.float64) * 0.5
    matched_exact = rms_match(x_cd, ref_cd, eps=1e-12)
    rms_me = torch.sqrt(matched_exact.pow(2).mean(dim=-1) + 1e-12)
    rms_re = torch.sqrt(ref_cd.pow(2).mean(dim=-1) + 1e-12)
    assert float((rms_me - rms_re).abs().max().item()) < 1e-10
    matched_def = rms_match(x_cd, ref_cd)
    rms_md = torch.sqrt(matched_def.pow(2).mean(dim=-1) + 1e-6)
    rms_rd = torch.sqrt(ref_cd.pow(2).mean(dim=-1) + 1e-6)
    assert float((rms_md - rms_rd).abs().max().item()) < 5e-6

    router = MoRDepthRouter(d_model=64, tau=0.35, init_bias=-4.0)
    with torch.no_grad():
        p_low, g_low = router(torch.zeros(2, 8, 64))
    assert float(p_low.max().item()) < 0.35
    assert float(g_low.abs().max().item()) == 0.0, "MoRDepthRouter failed exact 0.0 skipping!"


def test_v7_probe3_mor_zero_byte_ram_delta_param_budget_and_muon_routing():
    from scripts.muon_opt import MuonAdamWHybrid

    v5_ref = CalciteV5LM(build_calcite_v5_tier_config("S1_5M", use_semantic_store=True))
    v5_params = sum(p.numel() for p in v5_ref.parameters())

    cfg_iso = build_calcite_v7_probe3_config("isoparam_t1", "S1_5M", store_max_entries=1024)
    cfg_mor = build_calcite_v7_probe3_config("mor_t3", "S1_5M", store_max_entries=1024)
    cfg_flp = build_calcite_v7_probe3_config("isoflop_t1", "S1_5M", store_max_entries=1024)

    m_iso = CalciteV7LM(cfg_iso)
    m_mor = CalciteV7LM(cfg_mor)
    m_flp = CalciteV7LM(cfg_flp)

    p_iso = sum(p.numel() for p in m_iso.parameters())
    p_mor = sum(p.numel() for p in m_mor.parameters())
    assert abs(p_iso - v5_params) / v5_params < 0.015
    assert abs(p_mor - v5_params) / v5_params < 0.015
    assert len(m_flp.swa_blocks) == 7 and len(m_flp.dp_layers) == 4

    # Exact +0 B streaming RAM delta between MoR T=3 and IsoParam T=1!
    st_iso = CalciteV7StreamEngine(m_iso).init_state(1, torch.device("cpu"), torch.bfloat16)
    st_mor = CalciteV7StreamEngine(m_mor).init_state(1, torch.device("cpu"), torch.bfloat16)
    assert st_mor.memory_bytes() == st_iso.memory_bytes(), (
        f"MoR added streaming RAM! {st_mor.memory_bytes()} vs {st_iso.memory_bytes()}"
    )
    kb_formula = compute_v7_state_cache_kb(cfg_mor, 32768, dtype_bytes=2, int_bytes=8)
    assert abs(st_mor.memory_bytes() / 1024.0 - kb_formula) < 0.05

    # Zero MoR / BlockAttnRes / pass_emb / semantic_store params in Muon
    opt = MuonAdamWHybrid(
        m_mor,
        base_lr=1.8e-3,
        weight_decay=0.04,
        muon_lr_mult=6.0,
        device="cpu",
        woodbury_lr_mult=1.0,
        protect_crystal=False,
    )
    muon_ids = {id(p) for g in opt.param_groups if g.get("is_muon", False) for p in g["params"]}
    adamw_prefixes = (
        "semantic_store.",
        "mor_routers.",
        "attnres_",
        "pass_emb",
    )
    for nm, p in m_mor.named_parameters():
        if nm.startswith(adamw_prefixes):
            assert id(p) not in muon_ids, f"Probe 3 control param `{nm}` leaked into Muon!"


@pytest.mark.parametrize("arm", ["isoparam_t1", "mor_t3", "isoflop_t1"])
def test_v7_probe3_gate2_causality_dynamic_skip_and_stream_parity(arm: str):
    torch.manual_seed(320 + len(arm))
    cfg = build_calcite_v7_probe3_config(arm, "S1_5M", store_max_entries=16, smoke=True)
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg)
    router_p = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    if router_p.is_file():
        model.byte_chunker.load_frozen_router(
            torch.load(router_p, map_location="cpu", weights_only=True)
        )
    else:
        model.byte_chunker.lock_router(True)

    # 1. Gate-2: 100% live finite gradients on Step 0 + 0% mid-UTF8 cuts
    model.train()
    model.zero_grad(set_to_none=True)
    s_u = "Calcite v7 Probe 3 MoR+AttnRes: Привет мир! Tokyo 東京 🚀 [Key Orion -> 76NT9F6M]. " * 3
    enc = [b + 3 for b in s_u.encode("utf-8")[:160]]
    xb_tr = torch.tensor([enc, enc[::-1]], dtype=torch.long)
    logits = model(xb_tr)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), xb_tr[:, 1:].reshape(-1))
    loss = loss + 1.0 * model.get_sparsity_loss()
    loss.backward()

    dead = []
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max().item()) == 0.0:
            dead.append(nm)
    assert not dead, f"Probe 3 ({arm}) dead/non-finite Step-0 grads: {dead}"

    # 2. Strict causality check
    model.eval()
    with torch.no_grad():
        for dp in model.dp_layers:
            nn.init.normal_(dp.conv_q.weight, std=0.2)
            nn.init.normal_(dp.conv_k.weight, std=0.2)
        assert model.semantic_store is not None
        model.semantic_store.null_bias.fill_(0.0)
        model.semantic_store.miss_fc2.weight.normal_(std=0.15)
        if arm == "mor_t3":
            # Force a genuine mix of T=1 (skip P2+P3), T=2 (skip P3), and T=3 chunks!
            nn.init.normal_(model.mor_routers[0].proj.weight, std=1.2)
            model.mor_routers[0].proj.bias.fill_(-0.55)
            nn.init.normal_(model.mor_routers[1].proj.weight, std=1.2)
            model.mor_routers[1].proj.bias.fill_(-0.65)

        xb_a = xb_tr[:, :128].clone()
        xb_b = xb_a.clone()
        xb_b[:, 72:] = ((xb_b[:, 72:] + 19) % 200) + 3
        lg_a = model(xb_a).float()
        lg_b = model(xb_b).float()
        caus_err = float((lg_a[:, :72] - lg_b[:, :72]).abs().max().item())
    assert caus_err < 2e-6, f"Probe 3 ({arm}) causality violation: {caus_err:.3e}"

    # 3. Full + split streaming parity (B=1,2 FP32) + LoopCD-Hidden + exact FP64 B=1 (< 1e-11)
    s1 = "Calcite v7 Probe 3 stream item one: Привет мир! 東京 2026 [Vault Orion -> 76NT9F6M]. " * 4
    s2 = "Unsynced Probe 3 stream item two: 漢字 🚀 Sector Vega cipher #9Z4Q2L8P! " * 4
    e1 = [b + 3 for b in s1.encode("utf-8")[:224]]
    e2 = [b + 3 for b in s2.encode("utf-8")[:224]]

    omegas = (0.0, 0.25) if arm == "mor_t3" else (0.0,)
    for omega in omegas:
        model.set_loopcd_omega(omega)
        for bs in (1, 2):
            xb = torch.tensor([e1] if bs == 1 else [e1, e2], dtype=torch.long)
            with torch.inference_mode():
                lg_batch = model(xb).float()
                if arm == "mor_t3" and bs == 2 and omega == 0.0:
                    # Confirm mixed dynamic skipping actually exercised both skipped & active chunks
                    assert 0.05 < model._last_mor_p2_active_frac < 0.95, (
                        f"Expected mixed P2 skipping, got active_frac={model._last_mor_p2_active_frac:.3f}"
                    )
                eng = CalciteV7StreamEngine(model)
                lg_full, _ = eng.prefill(xb, return_all_logits=True)
                full_err = float((lg_batch - lg_full.float()).abs().max().item())
                arg_full = float((lg_batch.argmax(-1) == lg_full.float().argmax(-1)).float().mean().item())

                st_sp = eng.init_state(batch_size=bs, device=xb.device, dtype=model.tok_emb.weight.dtype)
                outs_sp = [eng.prefill(xb[:, :112], state=st_sp, return_all_logits=True)[0]]
                for t in range(112, 224):
                    lt, st_sp = eng.step(xb[:, t], st_sp)
                    outs_sp.append(lt.unsqueeze(1))
                lg_sp = torch.cat(outs_sp, dim=1).float()
                sp_err = float((lg_batch - lg_sp).abs().max().item())
                arg_sp = float((lg_batch.argmax(-1) == lg_sp.argmax(-1)).float().mean().item())

            assert full_err < 2e-5, f"Probe 3 ({arm}, w={omega}, B={bs}) full parity: {full_err:.3e}"
            assert sp_err < 2e-5, f"Probe 3 ({arm}, w={omega}, B={bs}) split parity: {sp_err:.3e}"
            assert arg_full == 1.0 and arg_sp == 1.0

    # 4. O(1) RAM invariance + full-model CPU FP64 parity (< 1e-11) on mor_t3 (with omega=0.25!)
    if arm == "mor_t3":
        xb_1 = torch.tensor([e1], dtype=torch.long)
        xb_1k = torch.cat([xb_1] * 4, dim=1)
        eng = CalciteV7StreamEngine(model)
        with torch.inference_mode():
            _, st_128 = eng.prefill(xb_1k[:, :128])
            _, st_896 = eng.prefill(xb_1k)
        assert st_128.memory_bytes() == st_896.memory_bytes()
        cfg_kb = compute_v7_state_cache_kb(
            cfg, 32768, dtype_bytes=model.tok_emb.weight.element_size(), int_bytes=8
        )
        assert abs(st_896.memory_bytes() / 1024.0 - cfg_kb) < 0.05

        model_64 = model.double().eval()
        eng_64 = CalciteV7StreamEngine(model_64)
        with torch.inference_mode():
            lg_b64 = model_64(xb_1[:, :160])
            lg_f64, _ = eng_64.prefill(xb_1[:, :160], return_all_logits=True)
            st64 = eng_64.init_state(1, torch.device("cpu"), torch.float64)
            outs64 = [eng_64.prefill(xb_1[:, :80], state=st64, return_all_logits=True)[0]]
            for t in range(80, 160):
                lt, st64 = eng_64.step(xb_1[:, t], st64)
                outs64.append(lt.unsqueeze(1))
            lg_s64 = torch.cat(outs64, dim=1)
        err_f64 = float((lg_b64 - lg_f64).abs().max().item())
        err_s64 = float((lg_b64 - lg_s64).abs().max().item())
        assert err_f64 < 1e-11, f"Probe 3 MoR FP64 full parity failed: {err_f64:.3e}"
        # Frozen `calcite_v5.chunker` byte_swa uses float32 RoPE cache (~2.3e-8 on split byte steps)
        assert err_s64 < 1e-7, f"Probe 3 MoR FP64 split parity failed: {err_s64:.3e}"

        # Isolated Probe-3 MoR trunk (`_step_backbone` vs batch trunk, omega=0.25, mixed T=1/2/3): < 1e-12!
        with torch.inference_mode():
            e_t = model_64.tok_emb(xb_1[:, :160])
            z_in64, h_lex64, _ = model_64.byte_chunker.encode_to_chunks(e_t, xb_1[:, :160])
            B_c, M_c, _ = z_in64.shape
            h_pre = model_64.swa_blocks[0](z_in64)
            bh_b = [z_in64, h_pre]
            h_c = model_64.attnres_pre_pass[0](bh_b) + model_64.pass_emb[0].to(torch.float64)
            h_c, k1, v1 = model_64.swa_blocks[1].forward_commit(h_c)
            dp0_o, s0 = model_64.dp_layers[0].forward_commit(
                model_64.dp_norms[0](h_c), h_lex=h_lex64, need_s_hist=True
            )
            h_c = h_c + dp0_o
            h_c = h_c + model_64.mem_mlps[0](model_64.mem_mlp_norms[0](h_c))
            h_c, k2, v2 = model_64.swa_blocks[2].forward_commit(h_c)
            dp1_o, s1 = model_64.dp_layers[1].forward_commit(
                model_64.dp_norms[1](h_c), h_lex=h_lex64, need_s_hist=True
            )
            h_c = h_c + dp1_o
            h_c = h_c + model_64.mem_mlps[1](model_64.mem_mlp_norms[1](h_c))
            m1_b = h_c
            mp_b = m1_b
            bh_b.append(m1_b)
            cg_b = torch.ones((B_c, M_c, 1), dtype=torch.float64)
            for p_i in range(1, int(cfg.mor_max_passes)):
                _, gr_b = model_64.mor_routers[p_i - 1](mp_b)
                cg_b = cg_b * gr_b
                hi_b = model_64.attnres_pre_pass[p_i](bh_b) + model_64.pass_emb[p_i].to(torch.float64)
                hp_b = model_64.swa_blocks[1].forward_readonly(hi_b, k1, v1)
                hp_b = hp_b + model_64.dp_layers[0].forward_readonly(model_64.dp_norms[0](hp_b), s0)
                hp_b = hp_b + model_64.mem_mlps[0](model_64.mem_mlp_norms[0](hp_b))
                hp_b = model_64.swa_blocks[2].forward_readonly(hp_b, k2, v2)
                hp_b = hp_b + model_64.dp_layers[1].forward_readonly(model_64.dp_norms[1](hp_b), s1)
                hp_b = hp_b + model_64.mem_mlps[1](model_64.mem_mlp_norms[1](hp_b))
                mc_b = mp_b + cg_b * (hp_b - mp_b)
                bh_b.append(mc_b)
                mp_b = mc_b
            bh_b[-1] = rms_match(mp_b + float(cfg.loopcd_omega) * (mp_b - m1_b), mp_b)
            bh_b.append(model_64.swa_blocks[3](model_64.attnres_pre_coda(bh_b)))
            h_trunk_b = model_64.attnres_final(bh_b)

            st_tr = eng_64.init_state(1, torch.device("cpu"), torch.float64)
            h_steps = []
            for t_c in range(M_c):
                ht_c, _, _ = eng_64._step_backbone(z_in64[:, t_c], h_lex64[:, t_c], st_tr)
                h_steps.append(ht_c)
            h_trunk_s = torch.stack(h_steps, dim=1)
        trunk_err64 = float((h_trunk_b - h_trunk_s).abs().max().item())
        assert trunk_err64 < 1e-12, f"Isolated Probe 3 MoR trunk FP64 parity failed: {trunk_err64:.3e}"


# ---------------------------------------------------------------------------
# Probe 4: H-Net Dynamic Chunking + 1-line UTF-8 Mask + A/B ByteEngram
# ---------------------------------------------------------------------------


def test_v7_probe4_associative_ema_and_byte_ssm_fp64_parity():
    torch.manual_seed(401)
    # 1. associative_ema_scan exactness (including a_t == 0.0 zero-NaN fwd+bwd)
    B, L, D = 2, 37, 24
    a = torch.sigmoid(torch.randn(B, L, D, dtype=torch.float64))
    a[:, 0, :] = 0.0  # matches H-Net EMA m=0 (p_0 = 1.0 -> 1 - p_0 = 0.0)
    a[:, 13, :5] = 0.0
    a.requires_grad_(True)
    b = torch.randn(B, L, D, dtype=torch.float64, requires_grad=True)

    s_par = associative_ema_scan(a, b)
    g_out = torch.randn_like(s_par)
    (s_par * g_out).sum().backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()
    assert b.grad is not None and torch.isfinite(b.grad).all()

    # Compare against exact sequential recurrence
    a2 = a.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    s_list = []
    s_cur = torch.zeros(B, D, dtype=torch.float64)
    for t in range(L):
        s_cur = a2[:, t] * s_cur + b2[:, t]
        s_list.append(s_cur)
    s_seq = torch.stack(s_list, dim=1)
    (s_seq * g_out).sum().backward()

    assert float((s_par.detach() - s_seq.detach()).abs().max().item()) < 1e-13
    assert float((a.grad - a2.grad).abs().max().item()) < 1e-12
    assert float((b.grad - b2.grad).abs().max().item()) < 1e-12

    # 2. CausalByteSSMBlock batch vs prefill+step FP64 parity (< 1e-12)
    blk = CausalByteSSMBlock(d_model=64, d_ssm=48, a_rank=16).double().eval()
    with torch.no_grad():
        nn.init.normal_(blk.conv4.weight, std=0.2)
        nn.init.normal_(blk.conv4.bias, std=0.05)
    x = torch.randn(2, 41, 64, dtype=torch.float64)
    with torch.no_grad():
        y_batch = blk(x)
        s_st = torch.zeros(2, 48, dtype=torch.float64)
        ring_u = torch.zeros(2, 3, 48, dtype=torch.float64)
        y_pre, s_st, ring_u = blk.prefill_with_state(x[:, :20], s_st, ring_u)
        ptr = 0
        outs = [y_pre]
        for t in range(20, 41):
            yt, ptr = blk.step(x[:, t], s_st, ring_u, ptr)
            outs.append(yt.unsqueeze(1))
        y_split = torch.cat(outs, dim=1)
    err_ssm = float((y_batch - y_split).abs().max().item())
    assert err_ssm < 1e-12, f"CausalByteSSMBlock FP64 split parity failed: {err_ssm:.3e}"


def test_v7_probe4_hnet_utf8_zero_mid_cuts_ratio_loss_and_muon_routing():
    from scripts.muon_opt import MuonAdamWHybrid

    # 1. Exact iso-parameter budget vs P3 IsoParam (5,861,372) and between Engram / NoEngram
    cfg_p3 = build_calcite_v7_probe3_config("isoparam_t1", "S1_5M", store_max_entries=1024)
    p3_params = sum(p.numel() for p in CalciteV7LM(cfg_p3).parameters())

    cfg_eng = build_calcite_v7_probe4_config(use_byte_engram=True, tier_name="S1_5M")
    cfg_no = build_calcite_v7_probe4_config(use_byte_engram=False, tier_name="S1_5M")
    m_eng = CalciteV7LM(cfg_eng)
    m_no = CalciteV7LM(cfg_no)
    assert isinstance(m_eng.byte_chunker, HNetByteChunker)
    assert isinstance(m_no.byte_chunker, HNetByteChunker)

    p_eng = sum(p.numel() for p in m_eng.parameters())
    p_no = sum(p.numel() for p in m_no.parameters())
    assert abs(p_eng - p3_params) / p3_params < 0.01, f"HNet_Engram param drift: {p_eng} vs {p3_params}"
    assert abs(p_no - p3_params) / p3_params < 0.01, f"HNet_NoEngram param drift: {p_no} vs {p3_params}"
    assert abs(p_no - p_eng) / p_eng < 0.01, f"A/B Engram param drift: {p_no} vs {p_eng}"

    # 2. Zero H-Net router / SSM decay / conv4 / BlockAttnRes / store params in Muon
    opt = MuonAdamWHybrid(
        m_eng,
        base_lr=1.8e-3,
        weight_decay=0.04,
        muon_lr_mult=6.0,
        device="cpu",
        woodbury_lr_mult=1.0,
        protect_crystal=False,
    )
    muon_ids = {id(p) for g in opt.param_groups if g.get("is_muon", False) for p in g["params"]}
    adamw_markers = (
        "router_",
        ".a_down.",
        ".a_up.",
        ".conv4.",
        "attnres_",
        "semantic_store.",
    )
    for nm, p in m_eng.named_parameters():
        if any(k in nm for k in adamw_markers):
            assert id(p) not in muon_ids, f"Probe 4 AdamW-only param `{nm}` leaked into Muon!"

    # 3. Adversarial multilingual + 4-byte Emoji + PAD: exact 0 mid-UTF8 cuts in batch AND streaming
    torch.manual_seed(405)
    cfg_sm = build_calcite_v7_probe4_config(use_byte_engram=True, tier_name="S1_5M", smoke=True)
    cfg_sm.use_fast_kernels = False
    model = CalciteV7LM(cfg_sm)
    adv_txt = "🚀🌌🧪😀🎉🔥 Привет мир! 東京日本語テスト αβγ∑∏∫ 𐍈 " * 4
    ids_adv = [b + 3 for b in adv_txt.encode("utf-8")[:224]] + [0] * 16
    xb_adv = torch.tensor([ids_adv], dtype=torch.long)

    model.train()
    model.zero_grad(set_to_none=True)
    e_tok = model.tok_emb(xb_adv)
    _, _, ctx = model.byte_chunker.encode_to_chunks(e_tok, xb_adv)
    raw_b = (xb_adv - 3).clamp(min=0)
    is_cont = (xb_adv >= 3) & ((raw_b & 0xC0) == 0x80)
    mid_cuts_batch = int((ctx.b_mask[:, 1:] & is_cont[:, 1:]).sum().item())
    assert mid_cuts_batch == 0, f"HNet batch made {mid_cuts_batch} mid-UTF8 cuts!"
    assert 0.08 <= model.byte_chunker._last_fire_rate <= 0.60, (
        f"Init fire rate out of healthy range [0.08, 0.60]: {model.byte_chunker._last_fire_rate:.3f}"
    )

    # Streaming 0 mid-UTF8 cuts check
    model.eval()
    st_ch = model.byte_chunker.init_stream_state(1, torch.device("cpu"), torch.float32)
    fires_s = []
    with torch.no_grad():
        for t in range(xb_adv.size(1)):
            ft, _, _, _, _, _, _ = model.byte_chunker.encode_byte_step(
                xb_adv[:, t], model.tok_emb(xb_adv[:, t]), st_ch, compute_lex=False
            )
            fires_s.append(bool(ft[0].item()))
    b_mask_s = torch.tensor([fires_s], dtype=torch.bool)
    assert torch.equal(b_mask_s, ctx.b_mask), "Streaming b_mask diverged from batch b_mask!"
    assert int((b_mask_s[:, 1:] & is_cont[:, 1:]).sum().item()) == 0

    # 4. Ratio loss flows live grads into router_q/router_k, while semantic_store.last_sparsity_loss stays isolated
    model.train()
    model.zero_grad(set_to_none=True)
    _ = model(xb_adv[:, :128])
    assert model.byte_chunker.last_ratio_loss is not None
    r_loss = model.get_sparsity_loss()
    r_loss.backward()
    assert model.byte_chunker.router_q.weight.grad is not None
    assert float(model.byte_chunker.router_q.weight.grad.abs().max().item()) > 0.0
    assert model.byte_chunker.router_k.weight.grad is not None
    assert float(model.byte_chunker.router_k.weight.grad.abs().max().item()) > 0.0

    # Store trunk isolation check (using semantic_store.last_sparsity_loss, NOT global ratio_loss)
    model.zero_grad(set_to_none=True)
    e_t = model.tok_emb(xb_adv[:, :128])
    z_in, h_lex, ctx_i = model.byte_chunker.encode_to_chunks(e_t, xb_adv[:, :128])
    h_t = model.swa_blocks[0](z_in)
    u_w = torch.rand(1, h_t.size(1), 2)
    u_q = torch.rand(1, h_t.size(1), 2)
    assert model.semantic_store is not None
    s_ctx = model.semantic_store.build_batch_store(h_t, u_w, u_q, ctx_i)
    dec_pre = model.byte_chunker.decode_pre_mlp(h_t, ctx_i)
    _, cp, ch, gc = model.semantic_store.read_batch(
        dec_pre, s_ctx, ctx_i, u_q, model.tok_emb.weight
    )
    ml = model.semantic_store.compute_miss_logits(dec_pre, ch, gc)
    store_only = cp.pow(2).sum() + ch.pow(2).sum() + gc.pow(2).sum() + ml.pow(2).sum()
    if model.semantic_store.last_sparsity_loss is not None:
        store_only = store_only + model.semantic_store.last_sparsity_loss
    store_only.backward()
    tok_g = 0.0 if model.tok_emb.weight.grad is None else float(model.tok_emb.weight.grad.abs().max().item())
    assert tok_g == 0.0, f"SemanticStore leaked gradient into tok_emb: {tok_g:.3e}"


@pytest.mark.parametrize("use_byte_engram", [True, False])
def test_v7_probe4_full_model_gate2_causality_and_fp64_1e11_parity(use_byte_engram: bool):
    torch.manual_seed(420 + int(use_byte_engram))
    cfg = build_calcite_v7_probe4_config(
        use_byte_engram=use_byte_engram,
        tier_name="S1_5M",
        store_max_entries=16,
        smoke=True,
    )
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg)

    # 1. Gate-2: 100% live finite Step-0 grads (NO frozen_utf8_router.pt!)
    model.train()
    model.zero_grad(set_to_none=True)
    s_u = "Calcite v7 Probe 4 H-Net 1-phase: Привет мир! 東京 🚀 [Key Orion -> 76NT9F6M]. " * 3
    enc = [b + 3 for b in s_u.encode("utf-8")[:160]]
    xb_tr = torch.tensor([enc, enc[::-1]], dtype=torch.long)
    logits = model(xb_tr)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), xb_tr[:, 1:].reshape(-1))
    loss = loss + 1.0 * model.get_sparsity_loss()
    loss.backward()

    dead = []
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max().item()) == 0.0:
            dead.append(nm)
    assert not dead, f"Probe 4 (engram={use_byte_engram}) dead/non-finite Step-0 grads: {dead}"

    # 2. Strict causality check
    model.eval()
    with torch.no_grad():
        for dp in model.dp_layers:
            nn.init.normal_(dp.conv_q.weight, std=0.2)
            nn.init.normal_(dp.conv_k.weight, std=0.2)
        assert isinstance(model.byte_chunker, HNetByteChunker)
        for blk in list(model.byte_chunker.enc_blocks) + list(model.byte_chunker.dec_blocks):
            nn.init.normal_(blk.conv4.weight, std=0.2)
        assert model.semantic_store is not None
        model.semantic_store.null_bias.fill_(0.0)
        model.semantic_store.miss_fc2.weight.normal_(std=0.15)

        xb_a = xb_tr[:, :128].clone()
        xb_b = xb_a.clone()
        xb_b[:, 72:] = ((xb_b[:, 72:] + 19) % 200) + 3
        lg_a = model(xb_a).float()
        lg_b = model(xb_b).float()
        caus_err = float((lg_a[:, :72] - lg_b[:, :72]).abs().max().item())
    assert caus_err < 2e-6, f"Probe 4 (engram={use_byte_engram}) causality violation: {caus_err:.3e}"

    # 3. Full + split streaming parity (B=1,2 FP32) + O(1) RAM invariance
    s1 = "Calcite v7 Probe 4 H-Net stream one: Привет мир! 東京 2026 [Vault Orion -> 76NT9F6M]. " * 4
    s2 = "Unsynced Probe 4 stream item two: 漢字 🚀 Sector Vega cipher #9Z4Q2L8P! " * 4
    e1 = [b + 3 for b in s1.encode("utf-8")[:224]]
    e2 = [b + 3 for b in s2.encode("utf-8")[:224]]

    for bs in (1, 2):
        xb = torch.tensor([e1] if bs == 1 else [e1, e2], dtype=torch.long)
        with torch.inference_mode():
            lg_batch = model(xb).float()
            eng = CalciteV7StreamEngine(model)
            lg_full, _ = eng.prefill(xb, return_all_logits=True)
            full_err = float((lg_batch - lg_full.float()).abs().max().item())
            arg_full = float((lg_batch.argmax(-1) == lg_full.float().argmax(-1)).float().mean().item())

            st_sp = eng.init_state(batch_size=bs, device=xb.device, dtype=model.tok_emb.weight.dtype)
            outs_sp = [eng.prefill(xb[:, :112], state=st_sp, return_all_logits=True)[0]]
            for t in range(112, 224):
                lt, st_sp = eng.step(xb[:, t], st_sp)
                outs_sp.append(lt.unsqueeze(1))
            lg_sp = torch.cat(outs_sp, dim=1).float()
            sp_err = float((lg_batch - lg_sp).abs().max().item())
            arg_sp = float((lg_batch.argmax(-1) == lg_sp.argmax(-1)).float().mean().item())

        assert full_err < 2e-5, f"Probe 4 (eng={use_byte_engram}, B={bs}) full parity: {full_err:.3e}"
        assert sp_err < 2e-5, f"Probe 4 (eng={use_byte_engram}, B={bs}) split parity: {sp_err:.3e}"
        assert arg_full == 1.0 and arg_sp == 1.0

    xb_1 = torch.tensor([e1], dtype=torch.long)
    xb_1k = torch.cat([xb_1] * 4, dim=1)
    eng = CalciteV7StreamEngine(model)
    with torch.inference_mode():
        _, st_128 = eng.prefill(xb_1k[:, :128])
        _, st_896 = eng.prefill(xb_1k)
    assert st_128.memory_bytes() == st_896.memory_bytes()
    cfg_kb = compute_v7_state_cache_kb(
        cfg, 32768, dtype_bytes=model.tok_emb.weight.element_size(), int_bytes=8
    )
    assert abs(st_896.memory_bytes() / 1024.0 - cfg_kb) < 0.05

    # 4. FULL-MODEL CPU FP64 B=1 full AND split parity < 1e-11 (zero Byte-SWA float32 RoPE drift!)
    model_64 = model.double().eval()
    eng_64 = CalciteV7StreamEngine(model_64)
    with torch.inference_mode():
        lg_b64 = model_64(xb_1[:, :160])
        lg_f64, _ = eng_64.prefill(xb_1[:, :160], return_all_logits=True)
        st64 = eng_64.init_state(1, torch.device("cpu"), torch.float64)
        outs64 = [eng_64.prefill(xb_1[:, :80], state=st64, return_all_logits=True)[0]]
        for t in range(80, 160):
            lt, st64 = eng_64.step(xb_1[:, t], st64)
            outs64.append(lt.unsqueeze(1))
        lg_s64 = torch.cat(outs64, dim=1)
    err_f64 = float((lg_b64 - lg_f64).abs().max().item())
    err_s64 = float((lg_b64 - lg_s64).abs().max().item())
    assert err_f64 < 1e-11, f"Probe 4 (eng={use_byte_engram}) FP64 full parity failed: {err_f64:.3e}"
    assert err_s64 < 1e-11, f"Probe 4 (eng={use_byte_engram}) FP64 split parity failed: {err_s64:.3e}"


# ---------------------------------------------------------------------------
# Probe 4B: Pure Zero-SWA/Zero-RoPE 4x DeltaProduct + HNetV2 Forensic Fixes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["pure_dp_v5", "hnet_v2_swa_dp", "pure_dp_hnet_v2"])
def test_v7_probe4b_puredp_and_hnet_v2_gate2_causality_and_fp64_parity(arm: str):
    from scripts.muon_opt import MuonAdamWHybrid

    # 1. Exact S1_5M param budget (±1.2% of P3 IsoParam), byte-accurate RAM, and Muon routing
    cfg_p3 = build_calcite_v7_probe3_config("isoparam_t1", "S1_5M", store_max_entries=1024)
    p3_params = sum(p.numel() for p in CalciteV7LM(cfg_p3).parameters())

    cfg_full = build_calcite_v7_probe4b_config(arm, "S1_5M", store_max_entries=1024)
    m_full = CalciteV7LM(cfg_full)
    n_p = sum(p.numel() for p in m_full.parameters())
    assert abs(n_p - p3_params) / p3_params < 0.012, f"Probe 4B ({arm}) param drift: {n_p} vs {p3_params}"
    if arm.startswith("pure_dp"):
        assert len(m_full.swa_blocks) == 0 and len(m_full.dp_layers) == 4

    st_bf16 = CalciteV7StreamEngine(m_full).init_state(1, torch.device("cpu"), torch.bfloat16)
    f_kb = compute_v7_state_cache_kb(cfg_full, 32768, dtype_bytes=2, int_bytes=8)
    assert abs(st_bf16.memory_bytes() / 1024.0 - f_kb) < 0.05

    opt = MuonAdamWHybrid(
        m_full,
        base_lr=1.8e-3,
        weight_decay=0.04,
        muon_lr_mult=6.0,
        device="cpu",
        woodbury_lr_mult=1.0,
        protect_crystal=False,
    )
    muon_ids = {id(p) for g in opt.param_groups if g.get("is_muon", False) for p in g["params"]}
    for nm, p in m_full.named_parameters():
        if any(k in nm for k in ("router_", ".a_down.", ".a_up.", ".conv4.", "attnres_", "semantic_store.")):
            assert id(p) not in muon_ids, f"Probe 4B ({arm}) AdamW-only param `{nm}` leaked into Muon!"
    del m_full, opt

    # 2. Gate-2 live grads, 0% mid-UTF8 cuts, forced-cut p_ema == 1.0, causality, and streaming parity
    torch.manual_seed(450 + len(arm))
    cfg = build_calcite_v7_probe4b_config(arm, "S1_5M", store_max_entries=16, smoke=True)
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg)
    if cfg.chunker_mode == "v5":
        router_p = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
        if router_p.is_file():
            model.byte_chunker.load_frozen_router(
                torch.load(router_p, map_location="cpu", weights_only=True)
            )
        else:
            model.byte_chunker.lock_router(True)

    model.train()
    model.zero_grad(set_to_none=True)
    s_u = "Calcite v7 Probe 4B Via Negativa: Привет мир! 東京 🚀 [Key Orion -> 76NT9F6M]. " * 3
    enc = [b + 3 for b in s_u.encode("utf-8")[:160]]
    xb_tr = torch.tensor([enc, enc[::-1]], dtype=torch.long)
    logits = model(xb_tr)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), xb_tr[:, 1:].reshape(-1))
    loss = loss + 1.0 * model.get_sparsity_loss()
    loss.backward()

    dead = [
        nm
        for nm, p in model.named_parameters()
        if p.requires_grad
        and (p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max().item()) == 0.0)
    ]
    assert not dead, f"Probe 4B ({arm}) dead/non-finite Step-0 grads: {dead}"

    # Verify 0 mid-UTF8 cuts + forced-span p_ema == 1.0 in HNetV2
    model.eval()
    with torch.no_grad():
        if isinstance(model.byte_chunker, HNetByteChunker):
            # Force all router probs < 0.5 by making router_k == router_q on identical repeated char
            xb_rep = torch.full((1, 32), ord("a") + 3, dtype=torch.long)
            _, _, ctx_r = model.byte_chunker.encode_to_chunks(model.tok_emb(xb_rep), xb_rep)
            # Every forced cut (p_prob < 0.5 at fired pos) must have p_chunk == 1.0!
            p_raw_g = torch.gather(ctx_r.p_prob, 1, ctx_r.gather_pos)
            forced_c = (p_raw_g < 0.5) & ctx_r.valid_chunk
            if bool(forced_c.any().item()):
                assert torch.all(ctx_r.p_chunk[forced_c] == 1.0), "HNetV2 forced cut p_chunk != 1.0!"

        for dp in model.dp_layers:
            nn.init.normal_(dp.conv_q.weight, std=0.2)
            nn.init.normal_(dp.conv_k.weight, std=0.2)
        if isinstance(model.byte_chunker, HNetByteChunker):
            for blk in list(model.byte_chunker.enc_blocks) + list(model.byte_chunker.dec_blocks):
                nn.init.normal_(blk.conv4.weight, std=0.2)
        assert model.semantic_store is not None
        model.semantic_store.null_bias.fill_(0.0)
        model.semantic_store.miss_fc2.weight.normal_(std=0.15)

        xb_a = xb_tr[:, :128].clone()
        xb_b = xb_a.clone()
        xb_b[:, 72:] = ((xb_b[:, 72:] + 19) % 200) + 3
        caus_err = float((model(xb_a).float()[:, :72] - model(xb_b).float()[:, :72]).abs().max().item())
    assert caus_err < 2e-6, f"Probe 4B ({arm}) causality violation: {caus_err:.3e}"

    s1 = "Calcite v7 Probe 4B stream one: Привет мир! 東京 2026 [Vault Orion -> 76NT9F6M]. " * 4
    s2 = "Unsynced Probe 4B stream item two: 漢字 🚀 Sector Vega cipher #9Z4Q2L8P! " * 4
    e1 = [b + 3 for b in s1.encode("utf-8")[:224]]
    e2 = [b + 3 for b in s2.encode("utf-8")[:224]]

    for bs in (1, 2):
        xb = torch.tensor([e1] if bs == 1 else [e1, e2], dtype=torch.long)
        with torch.inference_mode():
            lg_batch = model(xb).float()
            eng = CalciteV7StreamEngine(model)
            lg_full, _ = eng.prefill(xb, return_all_logits=True)
            full_err = float((lg_batch - lg_full.float()).abs().max().item())
            arg_full = float((lg_batch.argmax(-1) == lg_full.float().argmax(-1)).float().mean().item())

            st_sp = eng.init_state(batch_size=bs, device=xb.device, dtype=model.tok_emb.weight.dtype)
            outs_sp = [eng.prefill(xb[:, :112], state=st_sp, return_all_logits=True)[0]]
            for t in range(112, 224):
                lt, st_sp = eng.step(xb[:, t], st_sp)
                outs_sp.append(lt.unsqueeze(1))
            lg_sp = torch.cat(outs_sp, dim=1).float()
            sp_err = float((lg_batch - lg_sp).abs().max().item())
            arg_sp = float((lg_batch.argmax(-1) == lg_sp.argmax(-1)).float().mean().item())
        assert full_err < 2e-5 and sp_err < 2e-5, f"Probe 4B ({arm}, B={bs}): full={full_err:.3e}, sp={sp_err:.3e}"
        assert arg_full == 1.0 and arg_sp == 1.0

    # 3. Full-model CPU FP64 parity (< 1e-11 for HNetV2 arms!)
    xb_1 = torch.tensor([e1[:160]], dtype=torch.long)
    model_64 = model.double().eval()
    eng_64 = CalciteV7StreamEngine(model_64)
    with torch.inference_mode():
        lg_b64 = model_64(xb_1)
        lg_f64, _ = eng_64.prefill(xb_1, return_all_logits=True)
        st64 = eng_64.init_state(1, torch.device("cpu"), torch.float64)
        outs64 = [eng_64.prefill(xb_1[:, :80], state=st64, return_all_logits=True)[0]]
        for t in range(80, 160):
            lt, st64 = eng_64.step(xb_1[:, t], st64)
            outs64.append(lt.unsqueeze(1))
        lg_s64 = torch.cat(outs64, dim=1)
    err_f64 = float((lg_b64 - lg_f64).abs().max().item())
    err_s64 = float((lg_b64 - lg_s64).abs().max().item())
    assert err_f64 < 1e-11, f"Probe 4B ({arm}) FP64 full parity failed: {err_f64:.3e}"
    sp_tol = 1e-11 if cfg.chunker_mode == "hnet" else 1e-7
    assert err_s64 < sp_tol, f"Probe 4B ({arm}) FP64 split parity failed: {err_s64:.3e}"


# ---------------------------------------------------------------------------
# Probe 4C: SpaceByteSSMChunker + PureDP / 3DP+1SWA + Compact Ring512
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arm",
    ["spacebyte_swa_dp", "spacebyte_pure_dp_r512", "spacebyte_3dp1swa_r512"],
)
def test_v7_probe4c_spacebyte_and_3dp1swa_parity_and_budgets(arm: str):
    # 1. Exact S1_5M param budgets, 0-byte BF16 RAM formula match, and compact RAM targets
    cap_full = 1024 if arm == "spacebyte_swa_dp" else 512
    cfg_full = build_calcite_v7_probe4c_config(
        arm, "S1_5M", store_max_entries=cap_full, n_h=4, smoke=False
    )
    m_full = CalciteV7LM(cfg_full)
    assert isinstance(m_full.byte_chunker, SpaceByteSSMChunker)
    n_p = sum(p.numel() for p in m_full.parameters())
    assert 5_800_000 <= n_p <= 5_920_000, f"Probe 4C ({arm}) S1_5M params out of band: {n_p:,}"
    assert all(p.requires_grad for p in m_full.parameters()), "Zero frozen params expected"
    st_bf16 = CalciteV7StreamEngine(m_full).init_state(1, torch.device("cpu"), torch.bfloat16)
    live_kb = st_bf16.memory_bytes() / 1024.0
    form_kb = compute_v7_state_cache_kb(cfg_full, 32768, dtype_bytes=2, int_bytes=8)
    assert abs(live_kb - form_kb) < 0.01, f"Probe 4C ({arm}) live={live_kb:.2f} != form={form_kb:.2f}"
    if arm == "spacebyte_swa_dp":
        assert live_kb < 345.0, f"Expected < 345 KB, got {live_kb:.2f} KB"
    else:
        assert live_kb < 195.0, f"Expected compact Ring512 < 195 KB, got {live_kb:.2f} KB"
    del m_full, st_bf16

    # 2. Gate-2 live finite grads, 0.00% mid-UTF8 cuts, strict causality, O(1) RAM, CPU FP64 B=2 parity
    torch.manual_seed(470 + len(arm))
    cfg = build_calcite_v7_probe4c_config(arm, "S1_5M", store_max_entries=16, n_h=4, smoke=True)
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg)
    assert isinstance(model.byte_chunker, SpaceByteSSMChunker)

    model.train()
    model.zero_grad(set_to_none=True)
    s_u = (
        "Calcite v7 Probe 4C SpaceByteSSM: Привет мир! 東京 🚀 2026 "
        "[Sector Orion: 76NT9F6M] alpha=1, beta=2. "
    ) * 3
    enc = [b + 3 for b in s_u.encode("utf-8")[:160]]
    xb_tr = torch.tensor([enc, enc[::-1]], dtype=torch.long)
    logits = model(xb_tr)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), xb_tr[:, 1:].reshape(-1))
    loss = loss + 1.0 * model.get_sparsity_loss()
    loss.backward()

    dead = [
        nm
        for nm, p in model.named_parameters()
        if p.requires_grad
        and (p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max().item()) == 0.0)
    ]
    assert not dead, f"Probe 4C ({arm}) dead/non-finite Step-0 grads: {dead}"

    # Verify 0.00% mid-UTF8 cuts + strict causality + O(1) RAM L=128 -> L=512
    model.eval()
    with torch.no_grad():
        _, _, ctx_u = model.byte_chunker.encode_to_chunks(model.tok_emb(xb_tr[:1]), xb_tr[:1])
        raw_b = (xb_tr[:1] - 3).clamp(min=0)
        is_cont = (xb_tr[:1] >= 3) & ((raw_b & 0xC0) == 0x80)
        mid_cuts = int((ctx_u.b_mask[:, 1:] & is_cont[:, 1:]).sum().item())
        assert mid_cuts == 0, f"Probe 4C ({arm}) mid-UTF8 cuts detected: {mid_cuts}"

        for dp in model.dp_layers:
            nn.init.normal_(dp.conv_q.weight, std=0.2)
            nn.init.normal_(dp.conv_k.weight, std=0.2)
        for blk in list(model.byte_chunker.enc_blocks) + list(model.byte_chunker.dec_blocks):
            nn.init.normal_(blk.conv4.weight, std=0.2)
        assert model.semantic_store is not None
        model.semantic_store.null_bias.fill_(0.0)
        model.semantic_store.miss_fc2.weight.normal_(std=0.15)

        xb_a = xb_tr[:, :128].clone()
        xb_b = xb_a.clone()
        xb_b[:, 72:] = ((xb_b[:, 72:] + 19) % 200) + 3
        caus_err = float((model(xb_a).float()[:, :72] - model(xb_b).float()[:, :72]).abs().max().item())
    assert caus_err < 2e-6, f"Probe 4C ({arm}) causality violation: {caus_err:.3e}"

    s1 = "Calcite v7 Probe 4C stream one: Привет мир! 東京 2026 [Vault Orion: 76NT9F6M]. " * 6
    s2 = "Unsynced Probe 4C stream two: 漢字 🚀 Sector Vega cipher #9Z4Q2L8P! red=1 blue=2. " * 6
    e1 = [b + 3 for b in s1.encode("utf-8")[:512]]
    e2 = [b + 3 for b in s2.encode("utf-8")[:512]]

    with torch.inference_mode():
        eng = CalciteV7StreamEngine(model)
        xb_512 = torch.tensor([e1], dtype=torch.long)
        _, st_128 = eng.prefill(xb_512[:, :128])
        _, st_512 = eng.prefill(xb_512)
        assert st_128.memory_bytes() == st_512.memory_bytes(), f"Probe 4C ({arm}) RAM grew!"

    # Full-model CPU FP64 B=2 batch == prefill < 1e-11 AND batch == split(prefill+step) < 1e-10
    xb_2 = torch.tensor([e1[:160], e2[:160]], dtype=torch.long)
    model_64 = model.double().eval()
    eng_64 = CalciteV7StreamEngine(model_64)
    with torch.inference_mode():
        lg_b64 = model_64(xb_2)
        lg_f64, _ = eng_64.prefill(xb_2, return_all_logits=True)
        st64 = eng_64.init_state(2, torch.device("cpu"), torch.float64)
        outs64 = [eng_64.prefill(xb_2[:, :80], state=st64, return_all_logits=True)[0]]
        for t in range(80, 160):
            lt, st64 = eng_64.step(xb_2[:, t], st64)
            outs64.append(lt.unsqueeze(1))
        lg_s64 = torch.cat(outs64, dim=1)
    err_f64 = float((lg_b64 - lg_f64).abs().max().item())
    err_s64 = float((lg_b64 - lg_s64).abs().max().item())
    assert err_f64 < 1e-11, f"Probe 4C ({arm}) FP64 B=2 full parity failed: {err_f64:.3e}"
    assert err_s64 < 1e-10, f"Probe 4C ({arm}) FP64 B=2 split parity failed: {err_s64:.3e}"


# ---------------------------------------------------------------------------
# Probe 4D: CrispSpaceByte (0 enc SSM + 1 dec SSM, c_win8) + Compact Ring512
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arm",
    ["crisp_sb_swa_dp_r512", "crisp_sb_pure_dp_r512"],
)
def test_v7_probe4d_crisp_spacebyte_parity_and_budgets(arm: str):
    cfg_full = build_calcite_v7_probe4d_config(
        arm, "S1_5M", store_max_entries=512, n_h=4, smoke=False
    )
    m_full = CalciteV7LM(cfg_full)
    assert isinstance(m_full.byte_chunker, SpaceByteSSMChunker)
    assert m_full.byte_chunker.crisp_win8 is True
    assert len(m_full.byte_chunker.enc_blocks) == 0
    n_p = sum(p.numel() for p in m_full.parameters())
    assert 5_800_000 <= n_p <= 5_920_000, f"Probe 4D ({arm}) S1_5M params out of band: {n_p:,}"
    assert all(p.requires_grad for p in m_full.parameters()), "Zero frozen params expected"
    st_bf16 = CalciteV7StreamEngine(m_full).init_state(1, torch.device("cpu"), torch.bfloat16)
    live_kb = st_bf16.memory_bytes() / 1024.0
    form_kb = compute_v7_state_cache_kb(cfg_full, 32768, dtype_bytes=2, int_bytes=8)
    assert abs(live_kb - form_kb) < 0.01, f"Probe 4D ({arm}) live={live_kb:.2f} != form={form_kb:.2f}"
    assert live_kb < 190.0, f"Expected compact Ring512 < 190 KB, got {live_kb:.2f} KB"
    del m_full, st_bf16

    torch.manual_seed(480 + len(arm))
    cfg = build_calcite_v7_probe4d_config(arm, "S1_5M", store_max_entries=16, n_h=4, smoke=True)
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg)

    model.train()
    model.zero_grad(set_to_none=True)
    s_u = (
        "Calcite v7 Probe 4D CrispSpaceByte: Привет мир! 東京 🚀 2026 "
        "[Sector Orion: 76NT9F6M] Alpha holds jade, Beta holds cobalt. "
    ) * 3
    enc = [b + 3 for b in s_u.encode("utf-8")[:160]]
    xb_tr = torch.tensor([enc, enc[::-1]], dtype=torch.long)
    logits = model(xb_tr)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), xb_tr[:, 1:].reshape(-1))
    loss = loss + 1.0 * model.get_sparsity_loss()
    loss.backward()

    dead = [
        nm
        for nm, p in model.named_parameters()
        if p.requires_grad
        and (p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max().item()) == 0.0)
    ]
    assert not dead, f"Probe 4D ({arm}) dead/non-finite Step-0 grads: {dead}"

    model.eval()
    with torch.no_grad():
        _, _, ctx_u = model.byte_chunker.encode_to_chunks(model.tok_emb(xb_tr[:1]), xb_tr[:1])
        raw_b = (xb_tr[:1] - 3).clamp(min=0)
        is_cont = (xb_tr[:1] >= 3) & ((raw_b & 0xC0) == 0x80)
        mid_cuts = int((ctx_u.b_mask[:, 1:] & is_cont[:, 1:]).sum().item())
        assert mid_cuts == 0, f"Probe 4D ({arm}) mid-UTF8 cuts detected: {mid_cuts}"

        for dp in model.dp_layers:
            nn.init.normal_(dp.conv_q.weight, std=0.2)
            nn.init.normal_(dp.conv_k.weight, std=0.2)
        for blk in list(model.byte_chunker.dec_blocks):
            nn.init.normal_(blk.conv4.weight, std=0.2)
        assert model.semantic_store is not None
        model.semantic_store.null_bias.fill_(0.0)
        model.semantic_store.miss_fc2.weight.normal_(std=0.15)

        xb_a = xb_tr[:, :128].clone()
        xb_b = xb_a.clone()
        xb_b[:, 72:] = ((xb_b[:, 72:] + 19) % 200) + 3
        caus_err = float((model(xb_a).float()[:, :72] - model(xb_b).float()[:, :72]).abs().max().item())
    assert caus_err < 2e-6, f"Probe 4D ({arm}) causality violation: {caus_err:.3e}"

    s1 = "Calcite v7 Probe 4D stream one: Привет мир! 東京 2026 [Vault Orion: 76NT9F6M]. " * 6
    s2 = "Unsynced Probe 4D stream two: 漢字 🚀 Sector Vega cipher #9Z4Q2L8P! red=1 blue=2. " * 6
    e1 = [b + 3 for b in s1.encode("utf-8")[:512]]
    e2 = [b + 3 for b in s2.encode("utf-8")[:512]]

    with torch.inference_mode():
        eng = CalciteV7StreamEngine(model)
        xb_512 = torch.tensor([e1], dtype=torch.long)
        _, st_128 = eng.prefill(xb_512[:, :128])
        _, st_512 = eng.prefill(xb_512)
        assert st_128.memory_bytes() == st_512.memory_bytes(), f"Probe 4D ({arm}) RAM grew!"

    xb_2 = torch.tensor([e1[:160], e2[:160]], dtype=torch.long)
    model_64 = model.double().eval()
    eng_64 = CalciteV7StreamEngine(model_64)
    with torch.inference_mode():
        lg_b64 = model_64(xb_2)
        lg_f64, _ = eng_64.prefill(xb_2, return_all_logits=True)
        st64 = eng_64.init_state(2, torch.device("cpu"), torch.float64)
        outs64 = [eng_64.prefill(xb_2[:, :80], state=st64, return_all_logits=True)[0]]
        for t in range(80, 160):
            lt, st64 = eng_64.step(xb_2[:, t], st64)
            outs64.append(lt.unsqueeze(1))
        lg_s64 = torch.cat(outs64, dim=1)
    err_f64 = float((lg_b64 - lg_f64).abs().max().item())
    err_s64 = float((lg_b64 - lg_s64).abs().max().item())
    assert err_f64 < 1e-11, f"Probe 4D ({arm}) FP64 B=2 full parity failed: {err_f64:.3e}"
    assert err_s64 < 1e-10, f"Probe 4D ({arm}) FP64 B=2 split parity failed: {err_s64:.3e}"


# ---------------------------------------------------------------------------
# Probe 5: 2-Bit LUT QAT (QuEST + FP16 Protected Gates + PackedLUT Parity)
# ---------------------------------------------------------------------------


def test_v7_probe5_2bit_lut_qat_protected_gates_and_packed_parity():
    torch.manual_seed(501)
    cfg = build_calcite_v7_probe4d_config(
        "crisp_sb_pure_dp_r512", "S1_5M", store_max_entries=16, n_h=4, smoke=True
    )
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg)
    n_q, n_p = apply_v7_ternary_qat(model, trust_radius=1.5)
    assert n_q >= 25, f"Expected >=25 quantized body linears, got {n_q}"
    assert n_p >= 20, f"Expected >=20 protected FP16 gate/store linears, got {n_p}"

    # Verify strict FP16 gate protection: alpha/beta/out_gate, SSM decay, semantic_store, lm_head
    assert isinstance(model.lm_head, nn.Linear)
    for dp in model.dp_layers:
        assert isinstance(dp.alpha_down, nn.Linear)
        assert isinstance(dp.alpha_up, nn.Linear)
        assert isinstance(dp.beta_proj, nn.Linear)
        assert isinstance(dp.g_down, nn.Linear)
        assert isinstance(dp.g_up, nn.Linear)
        assert isinstance(dp.out_proj, TernaryQATLinear)
    for blk in model.byte_chunker.dec_blocks:
        assert isinstance(blk.a_down, nn.Linear)
        assert isinstance(blk.a_up, nn.Linear)
        assert isinstance(blk.out_proj, TernaryQATLinear)
    assert model.semantic_store is not None
    for sub in model.semantic_store.modules():
        assert not isinstance(sub, TernaryQATLinear), "semantic_store must remain strictly FP16"

    # Gate-2 100% live finite gradients under QuEST trust mask
    model.train()
    model.zero_grad(set_to_none=True)
    s_u = "Calcite v7 Probe 5 2-bit LUT QAT: Привет мир! 東京 2026 [Sector Orion: 76NT9F6M]. " * 3
    enc = [b + 3 for b in s_u.encode("utf-8")[:128]]
    xb = torch.tensor([enc, enc[::-1]], dtype=torch.long)
    lg = model(xb)
    loss = F.cross_entropy(lg[:, :-1].reshape(-1, cfg.vocab_size), xb[:, 1:].reshape(-1))
    loss = loss + model.get_sparsity_loss()
    loss.backward()
    dead = [
        nm
        for nm, p in model.named_parameters()
        if p.requires_grad
        and (p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max().item()) == 0.0)
    ]
    assert not dead, f"Probe 5 QAT dead/non-finite Step-0 grads: {dead}"

    # Physical uint8 PackedLUT2BitLinear parity (< 1e-4) + compression audit
    model.eval()
    packed = pack_v7_model_2bit_lut(model)
    fp = compute_2bit_lut_footprint(packed)
    assert fp["num_lut_layers"] == n_q
    assert fp["matrix_compression_vs_fp32"] >= 15.0, f"Unexpected LUT compression: {fp}"
    with torch.inference_mode():
        lg_qat = model(xb).float()
        lg_lut = packed(xb).float()
    max_err = float((lg_qat - lg_lut).abs().max().item())
    arg_match = float((lg_qat.argmax(-1) == lg_lut.argmax(-1)).float().mean().item() * 100.0)
    assert max_err < 1e-4, f"QAT vs PackedLUT2BitLinear mismatch: {max_err:.3e}"
    assert arg_match == 100.0, f"QAT vs PackedLUT2BitLinear argmax={arg_match:.2f}%"


def test_v7_s2_25m_iso_param_and_zero_byte_ram_budgets():
    specs = (
        (
            "pure_dp_v5_25m",
            build_calcite_v7_probe4b_config("pure_dp_v5", "S2_25M", store_max_entries=1024, n_h=4),
            450.0,
        ),
        (
            "crisp_sb_pure_dp_25m",
            build_calcite_v7_probe4d_config(
                "crisp_sb_pure_dp_r512", "S2_25M", store_max_entries=512, n_h=4
            ),
            285.0,
        ),
    )
    for tag, cfg, max_kb in specs:
        m = CalciteV7LM(cfg)
        n_p = sum(p.numel() for p in m.parameters())
        assert 23_900_000 <= n_p <= 24_200_000, f"S2_25M ({tag}) params={n_p:,} out of iso-param band"
        st = CalciteV7StreamEngine(m).init_state(1, torch.device("cpu"), torch.bfloat16)
        live_kb = st.memory_bytes() / 1024.0
        form_kb = compute_v7_state_cache_kb(cfg, 32768, dtype_bytes=2, int_bytes=8)
        assert abs(live_kb - form_kb) < 0.01, f"S2_25M ({tag}) live={live_kb:.2f} != form={form_kb:.2f}"
        assert live_kb <= max_kb, f"S2_25M ({tag}) live_kb={live_kb:.2f} > {max_kb}"
        del m, st


def test_probe4d_s3_85m_config_and_cache_budget():
    from experiments.scaling_phase_k.byte_baselines import (
        build_matched_baselines_for_tier,
        compute_rope_cache_kb,
    )
    from simvq_split.baselines import BaselineConfig

    cfg = build_calcite_v7_probe4d_config(
        "crisp_sb_pure_dp_r512", "S3_85M", store_max_entries=512, n_h=4
    )
    with torch.device("meta"):
        m_meta = CalciteV7LM(cfg)
    n_p = sum(p.numel() for p in m_meta.parameters())
    assert 80_000_000 <= n_p <= 90_000_000, f"S3_85M params={n_p:,} out of 80M..90M band"
    assert m_meta.semantic_store is not None
    for nm, p in m_meta.semantic_store.named_parameters():
        if p.ndim >= 2:
            assert min(p.shape) < 32, f"S3_85M semantic_store param `{nm}` shape={tuple(p.shape)} >= 32"

    cache_kb = compute_v7_state_cache_kb(cfg, 32768, dtype_bytes=2, int_bytes=8)
    assert cache_kb < 520.0, f"S3_85M 32K cache={cache_kb:.2f} KB exceeds 520 KB cap"
    matched = build_matched_baselines_for_tier("S3_85M", n_p)
    rcfg = BaselineConfig(**matched["RoPETransformerLM"]["config"])
    rope_kb = compute_rope_cache_kb(rcfg, 32768)
    assert rope_kb / cache_kb > 2000.0, f"Expected >2000x compression vs RoPE_85M, got {rope_kb / cache_kb:.1f}x"


def test_probe4d_s3_85m_smoke_forward():
    torch.manual_seed(8501)
    cfg = build_calcite_v7_probe4d_config(
        "crisp_sb_pure_dp_r512", "S3_85M", store_max_entries=16, n_h=4, smoke=True
    )
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg)
    s_u = "Calcite v7 S3_85M smoke: Привет мир! 東京 🚀 2026 [Key Orion -> 76NT9F6M]. " * 3
    raw = s_u.encode("utf-8")[:128]
    xb = torch.tensor([[b + 3 for b in raw]], dtype=torch.long)
    logits = model(xb)
    assert logits.shape == (1, len(raw), cfg.vocab_size)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), xb[:, 1:].reshape(-1))
    assert torch.isfinite(loss).item()

    # Verify 0 mid-UTF8 cuts on multilingual byte stream
    e_t = model.tok_emb(xb)
    _, _, ctx = model.byte_chunker.encode_to_chunks(e_t, xb)
    b_mask = ctx.b_mask[0].cpu().tolist()
    mid_cuts = sum(1 for i, f in enumerate(b_mask) if f and (0x80 <= raw[i] <= 0xBF))
    assert mid_cuts == 0, f"S3_85M CrispSpaceByte made {mid_cuts} mid-UTF8 cuts"


def test_v7_denseptr_v5_gate2_isolation_adamw_quat_and_fp64_parity():
    from scripts.muon_opt import MuonAdamWHybrid

    # 1. Exact O(1) RAM & param checks on S1_5M, S2_25M, S3_85M (Ring512, d_lex=36)
    tier_specs = (
        ("S1_5M", "crisp_sb_puredp_ptrv5_lag24", 5_700_000, 6_000_000, 212.6, 212.8),
        ("S1_5M", "crisp_sb_puredp_ptrv5_lag8", 5_700_000, 6_000_000, 212.6, 212.8),
        ("S2_25M", "crisp_sb_puredp_ptrv5_lag24", 23_900_000, 24_250_000, 311.4, 311.6),
        ("S3_85M", "crisp_sb_puredp_ptrv5_lag24", 84_000_000, 86_500_000, 525.1, 525.3),
    )
    for tier, arm, p_lo, p_hi, kb_lo, kb_hi in tier_specs:
        cfg_t = build_calcite_v7_r3_config(arm, tier, store_max_entries=512, n_h=4)
        with torch.device("meta"):
            m_meta = CalciteV7LM(cfg_t)
        assert isinstance(m_meta.semantic_store, DensePtrV5Store)
        n_p = sum(p.numel() for p in m_meta.parameters())
        assert p_lo <= n_p <= p_hi, f"{tier}/{arm} params={n_p:,} out of [{p_lo:,}, {p_hi:,}]"
        for nm, p in m_meta.semantic_store.named_parameters():
            if p.ndim >= 2:
                assert min(p.shape) < 32, f"{tier}/{arm} store param `{nm}` shape={tuple(p.shape)} >= 32"
        form_kb = compute_v7_state_cache_kb(cfg_t, 32768, dtype_bytes=2, int_bytes=8)
        assert kb_lo <= form_kb <= kb_hi, f"{tier}/{arm} form_kb={form_kb:.2f} out of [{kb_lo}, {kb_hi}]"

    # Live state RAM match on S1_5M and S2_25M
    for tier in ("S1_5M", "S2_25M"):
        cfg_live = build_calcite_v7_r3_config(
            "crisp_sb_puredp_ptrv5_lag24", tier, store_max_entries=512, n_h=4
        )
        m_live = CalciteV7LM(cfg_live)
        st_live = CalciteV7StreamEngine(m_live).init_state(1, torch.device("cpu"), torch.bfloat16)
        live_kb = st_live.memory_bytes() / 1024.0
        form_kb = compute_v7_state_cache_kb(cfg_live, 32768, dtype_bytes=2, int_bytes=8)
        assert abs(live_kb - form_kb) < 0.01, f"{tier} live={live_kb:.2f} != form={form_kb:.2f}"
        del m_live, st_live

    # 2. Gate-2 100% live Step-0 grads, 0 Muon & 0 QAT on semantic_store.*, mem_res isolation & causality
    for arm, exp_lag in (("crisp_sb_puredp_ptrv5_lag24", 24), ("crisp_sb_puredp_ptrv5_lag8", 8)):
        torch.manual_seed(7300 + exp_lag)
        cfg = build_calcite_v7_r3_config(arm, "S1_5M", store_max_entries=16, n_h=4, smoke=True)
        cfg.use_fast_kernels = False
        assert cfg.store_version == "v5"
        assert cfg.store_lex_dim_per_head == 36
        assert cfg.store_min_byte_lag == exp_lag

        model = CalciteV7LM(cfg)
        assert isinstance(model.semantic_store, DensePtrV5Store)

        # Verify 100% AdamW / 0 Muon on semantic_store.*
        opt = MuonAdamWHybrid(
            model,
            base_lr=1.8e-3,
            weight_decay=0.04,
            muon_lr_mult=6.0,
            device="cpu",
            woodbury_lr_mult=1.0,
            protect_crystal=False,
        )
        muon_ids = {id(p) for g in opt.param_groups if g.get("is_muon", False) for p in g["params"]}
        for nm, p in model.semantic_store.named_parameters():
            assert id(p) not in muon_ids, f"DensePtrV5 param `{nm}` leaked into Muon ({arm})"
        del opt

        # Verify 0 QAT layers inside semantic_store.*
        m_qat = CalciteV7LM(cfg)
        n_q, n_prot = apply_v7_ternary_qat(m_qat)
        assert n_q > 0 and n_prot > 0
        for nm, mod in m_qat.semantic_store.named_modules():
            assert not isinstance(mod, TernaryQATLinear), (
                f"DensePtrV5 submodule `{nm}` was wrongly quantized by apply_v7_ternary_qat"
            )
        del m_qat

        # Gate-2 live Step-0 grads on all parameters
        raw = (
            "Vault code Orion -> 76NT9F6M. Привет мир! Key Alpha = 99XZ. "
            "Repeat: Vault code Orion -> 76NT9F6M. End."
        ).encode("utf-8")[:96]
        xb = torch.tensor([[b + 3 for b in raw]], dtype=torch.long)
        logits, diag = model(xb, return_store_diag=True)
        assert isinstance(diag, StoreForwardDiagnostics)
        loss = (
            F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), xb[:, 1:].reshape(-1))
            + 1.0 * model.get_sparsity_loss()
        )
        assert torch.isfinite(loss).item()
        loss.backward()
        dead = [
            nm
            for nm, p in model.named_parameters()
            if p.requires_grad and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)
        ]
        assert not dead, f"Dead Step-0 grads in {arm}: {dead}"
        for nm, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all().item(), f"Non-finite grad in `{nm}` ({arm})"

        # Verify mem_res == 0 when n_vis == 0 AND 0.0 backward grad leak into tok_emb / dec_pre / trunk h
        model.zero_grad(set_to_none=True)
        e_t = model.tok_emb(xb)
        h_enc, _, ctx = model.byte_chunker.encode_to_chunks(e_t, xb)
        h_leaf = h_enc.detach().clone().requires_grad_(True)
        u_w = torch.full((1, h_leaf.size(1), len(model.dp_layers)), 0.6, dtype=h_leaf.dtype)
        u_q = torch.full((1, h_leaf.size(1), len(model.dp_layers)), 0.6, dtype=h_leaf.dtype)
        store_ctx = model.semantic_store.build_batch_store(h_leaf, u_w, u_q, ctx)
        dec_leaf = model.byte_chunker.decode_pre_mlp(h_leaf.detach(), ctx).detach().clone().requires_grad_(True)
        tok_w_leaf = model.tok_emb.weight.detach().clone().requires_grad_(True)
        mem_res, _, _, g_copy = model.semantic_store.read_batch(
            dec_leaf, store_ctx, ctx, u_q, tok_w_leaf
        )
        # Strictly zero on prefix positions where n_vis == 0
        assert float(mem_res[:, :exp_lag].abs().max().item()) == 0.0
        assert float(g_copy[:, :exp_lag].abs().max().item()) == 0.0
        assert float(mem_res[:, exp_lag:].abs().max().item()) > 0.0
        mem_res.pow(2).sum().backward()
        assert h_leaf.grad is None or float(h_leaf.grad.abs().max().item()) == 0.0
        assert dec_leaf.grad is None or float(dec_leaf.grad.abs().max().item()) == 0.0
        assert tok_w_leaf.grad is None or float(tok_w_leaf.grad.abs().max().item()) == 0.0
        assert model.semantic_store.mem_read_fc1.weight.grad is not None
        assert float(model.semantic_store.mem_read_fc1.weight.grad.abs().max().item()) > 0.0
        assert model.semantic_store.mem_read_fc2.weight.grad is not None
        assert float(model.semantic_store.mem_read_fc2.weight.grad.abs().max().item()) > 0.0

        # Strict causality check
        model.eval()
        xb_mut = xb.clone()
        cut = 48
        xb_mut[:, cut:] = ((xb_mut[:, cut:] - 3 + 17) % 256) + 3
        with torch.no_grad():
            l_a = model(xb)
            l_b = model(xb_mut)
        caus_diff = float((l_a[:, :cut] - l_b[:, :cut]).abs().max().item())
        assert caus_diff < 2e-6, f"Causality violation in {arm}: diff={caus_diff:.3e}"

        # Full-model CPU FP64 split prefill + step parity (< 1e-10, argmax == 100%)
        m64 = model.double().eval()
        eng = CalciteV7StreamEngine(m64)
        T = xb.size(1)
        split_t = 37
        with torch.no_grad():
            ref = m64(xb)
            st = eng.init_state(1, torch.device("cpu"), torch.float64)
            out_pre, st = eng.prefill(xb[:, :split_t], st, return_all_logits=True)
            steps = []
            for t in range(split_t, T):
                lg_t, st = eng.step(xb[:, t], st)
                steps.append(lg_t)
            stream_out = torch.cat([out_pre, torch.stack(steps, dim=1)], dim=1)
        max_err = float((ref - stream_out).abs().max().item())
        arg_match = float((ref.argmax(-1) == stream_out.argmax(-1)).float().mean().item())
        assert max_err < 1e-10, f"FP64 split parity failed for {arm}: max_err={max_err:.3e}"
        assert arg_match == 1.0, f"FP64 argmax mismatch for {arm}: {arg_match:.4f}"


def test_v7_fast_triton_max_span_bit_exact_parity():
    if not (torch.cuda.is_available() and is_fast_triton_ops_available(torch.device("cuda"))):
        pytest.skip("CUDA + Triton required for spacebyte_enforce_max_span_triton")

    from calcite_v7.spacebyte_chunker import _spacebyte_enforce_max_span_jit

    device = torch.device("cuda")
    torch.manual_seed(7401)
    for B, T, span_lim, force_first in (
        (1, 17, 8, True),
        (16, 128, 8, False),
        (32, 512, 8, True),
        (4, 1024, 10, False),
    ):
        b_raw = torch.rand(B, T, device=device) < 0.16
        valid = torch.rand(B, T, device=device) < 0.96
        valid[:, 0] = True
        can_fire = valid & (torch.rand(B, T, device=device) < 0.88)
        can_fire[:, 0] = True
        init_run = torch.randint(0, span_lim + 2, (B,), device=device, dtype=torch.long)

        rb, rf, ro, rr = _spacebyte_enforce_max_span_jit(
            b_raw, valid, can_fire, init_run, span_lim, force_first
        )
        tb, tf, to, tr = spacebyte_enforce_max_span_triton(
            b_raw, valid, can_fire, init_run, span_lim, force_first
        )
        assert torch.equal(rb, tb), f"b_out mismatch for {(B, T, span_lim, force_first)}"
        assert torch.equal(rf, tf), f"forced_out mismatch for {(B, T, span_lim, force_first)}"
        assert torch.equal(ro, to), f"off_out mismatch for {(B, T, span_lim, force_first)}"
        assert torch.equal(rr, tr), f"final_run mismatch for {(B, T, span_lim, force_first)}"


def test_v7_fast_triton_ema_scan_fwd_bwd_parity():
    if not (torch.cuda.is_available() and is_fast_triton_ops_available(torch.device("cuda"))):
        pytest.skip("CUDA + Triton required for ema_scan_triton")

    device = torch.device("cuda")
    torch.manual_seed(7402)
    B, L, D = 4, 257, 448
    a_base = torch.sigmoid(torch.randn(B, L, D, device=device, dtype=torch.float32) * 0.5 + 1.5)
    b_base = torch.randn(B, L, D, device=device, dtype=torch.float32) * 0.5
    grad_y = torch.randn(B, L, D, device=device, dtype=torch.float32)

    a_ref = a_base.clone().requires_grad_(True)
    b_ref = b_base.clone().requires_grad_(True)
    y_ref = associative_ema_scan(a_ref, b_ref)
    (y_ref * grad_y).sum().backward()

    a_tri = a_base.clone().requires_grad_(True)
    b_tri = b_base.clone().requires_grad_(True)
    y_tri = ema_scan_triton(a_tri, b_tri)
    (y_tri * grad_y).sum().backward()

    fwd_err = float((y_ref - y_tri).abs().max().item())
    da_err = float((a_ref.grad - a_tri.grad).abs().max().item())
    db_err = float((b_ref.grad - b_tri.grad).abs().max().item())
    assert fwd_err < 1e-5, f"ema_scan_triton fwd parity error {fwd_err:.3e} >= 1e-5"
    assert da_err < 1e-4, f"ema_scan_triton da parity error {da_err:.3e} >= 1e-4"
    assert db_err < 1e-4, f"ema_scan_triton db parity error {db_err:.3e} >= 1e-4"


def test_v7_fast_kernels_and_run_store_false_trunk_grad_identity():
    torch.manual_seed(7403)
    cfg = build_calcite_v7_r3_config(
        "crisp_sb_puredp_ptrv5_lag24", "S1_5M", store_max_entries=16, n_h=4, smoke=True
    )
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg)
    raw = (
        "Phase S-Train trunk grad identity check: Orion -> 76NT9F6M. "
        "Repeat: Orion -> 76NT9F6M. Привет мир! 2026."
    ).encode("utf-8")[:96]
    xb = torch.tensor([[b + 3 for b in raw]], dtype=torch.long)

    # 1. With run_store=False, trunk & tok_emb gradients come purely from lm_logits
    #    and semantic_store parameters receive zero gradient.
    model.zero_grad(set_to_none=True)
    lg_ns = model(xb, run_store=False)
    loss_ns = F.cross_entropy(lg_ns[:, :-1].reshape(-1, cfg.vocab_size), xb[:, 1:].reshape(-1))
    loss_ns.backward()
    grads_ns = {
        nm: p.grad.detach().clone()
        for nm, p in model.named_parameters()
        if not nm.startswith("semantic_store.") and p.grad is not None
    }
    assert len(grads_ns) > 50
    for nm, p in model.semantic_store.named_parameters():
        assert p.grad is None, f"semantic_store.{nm} unexpectedly got grad with run_store=False"

    # 2. Verify set_fast_kernels propagates to CausalByteSSMBlock dec_blocks
    model.set_fast_kernels(True)
    assert model.byte_chunker.use_fast_kernels is True
    for blk in model.byte_chunker.dec_blocks:
        assert blk.use_fast_kernels is True
    model.set_fast_kernels(False)
    for blk in model.byte_chunker.dec_blocks:
        assert blk.use_fast_kernels is False

    # 3. Verify lazy chunker telemetry properties work without breaking API
    assert model.byte_chunker.last_chunk_ratio >= 1.0
    assert 0.0 <= model.byte_chunker._last_fire_rate <= 1.0

    # 4. Full-model CPU FP64 split parity stays < 1e-10
    m64 = model.double().eval()
    eng = CalciteV7StreamEngine(m64)
    T = xb.size(1)
    with torch.no_grad():
        ref = m64(xb)
        st = eng.init_state(1, torch.device("cpu"), torch.float64)
        out_pre, st = eng.prefill(xb[:, :41], st, return_all_logits=True)
        steps = []
        for t in range(41, T):
            lt, st = eng.step(xb[:, t], st)
            steps.append(lt)
        stm = torch.cat([out_pre, torch.stack(steps, dim=1)], dim=1)
    assert float((ref - stm).abs().max().item()) < 1e-10


def test_v7_custom_op_dp_and_ema_fullgraph_compile_parity():
    if not (torch.cuda.is_available() and is_dp_triton_available(torch.device("cuda"), 32, 4)):
        pytest.skip("CUDA + Triton required for custom_op fullgraph compile parity")

    from calcite_v7.dp_triton import dp_matrix_scan_triton
    from scripts.phase_r.compile_v7 import compile_v7_modules, unwrap_compiled_state_dict

    device = torch.device("cuda")
    torch.manual_seed(7404)

    # 1. Verify custom_op dp_matrix_scan_triton (Bc=4 and Bc=8) matches reference autograd
    M_len, BH, D, N_H = 29, 8, 32, 4
    q0 = F.normalize(torch.randn(M_len, BH, D, device=device, dtype=torch.float32), dim=-1)
    k0 = F.normalize(torch.randn(M_len, BH, N_H, D, device=device, dtype=torch.float32), dim=-1)
    v0 = torch.randn(M_len, BH, N_H, D, device=device, dtype=torch.float32) * 0.5
    b0 = 2.0 * torch.sigmoid(torch.randn(M_len, BH, N_H, device=device, dtype=torch.float32))
    a0 = torch.sigmoid(torch.randn(M_len, BH, D, device=device, dtype=torch.float32) + 2.0)
    go = torch.randn(M_len, BH, D, device=device, dtype=torch.float32)

    q_r, k_r, v_r, b_r, a_r = [t.clone().requires_grad_(True) for t in (q0, k0, v0, b0, a0)]
    y_r, u_r = _CheckpointedDPMatrixScanFn.apply(q_r, k_r, v_r, b_r, a_r, 8)
    (y_r * go).sum().backward()

    for bc_test in (4, 8):
        q_t, k_t, v_t, b_t, a_t = [t.clone().requires_grad_(True) for t in (q0, k0, v0, b0, a0)]
        y_t, u_t = dp_matrix_scan_triton(q_t, k_t, v_t, b_t, a_t, Bc=bc_test)
        (y_t * go).sum().backward()
        assert float((y_r - y_t).abs().max().item()) < 1e-4
        assert float((u_r - u_t).abs().max().item()) < 1e-4
        for nm, gr, gt in (
            ("dq", q_r.grad, q_t.grad),
            ("dk", k_r.grad, k_t.grad),
            ("dv", v_r.grad, v_t.grad),
            ("db", b_r.grad, b_t.grad),
            ("da", a_r.grad, a_t.grad),
        ):
            err = float((gr - gt).abs().max().item())
            assert err < 1e-4, f"dp_matrix_scan_triton(Bc={bc_test}) {nm} err={err:.3e}"

    # 2. Verify fullgraph=True compile_v7_modules runs fwd+bwd across varying M_chunks
    #    and unwrap_compiled_state_dict matches exact uncompiled keys.
    cfg = build_calcite_v7_r3_config(
        "crisp_sb_puredp_ptrv5_lag24", "S1_5M", store_max_entries=None, n_h=4, smoke=True
    )
    model = CalciteV7LM(cfg).to(device)
    expected_keys = sorted(model.state_dict().keys())
    compile_v7_modules(model, compile_dp=True, compile_chunker=True, compile_store_head=True)
    model.train()

    # Two batches with different SpaceByte chunk densities (varying M_chunks)
    b_dense = torch.randint(35, 65, (4, 96), device=device, dtype=torch.long)
    b_sparse = torch.randint(97, 120, (4, 96), device=device, dtype=torch.long)
    for xb in (b_dense, b_sparse):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(xb, run_store=True)
            loss = F.cross_entropy(
                lg[:, :-1].float().reshape(-1, cfg.vocab_size), xb[:, 1:].reshape(-1)
            ) + model.get_sparsity_loss()
        assert torch.isfinite(loss).all()
        loss.backward()

    unwrapped = unwrap_compiled_state_dict(model)
    assert sorted(unwrapped.keys()) == expected_keys


def test_v7_sorted_microbatch_grad_invariance():
    from scripts.phase_r.compile_v7 import (
        recommended_sorted_splits,
        sort_batch_by_spacebyte_chunks,
    )

    assert recommended_sorted_splits("S2_25M", run_store=True) == (32, 32)
    assert recommended_sorted_splits("S2_25M", run_store=False) == (48, 16)
    assert recommended_sorted_splits("S3_85M", run_store=True) == (24, 24, 16)

    torch.manual_seed(7405)
    cfg = build_calcite_v7_r3_config(
        "crisp_sb_puredp_ptrv5_lag24", "S1_5M", store_max_entries=16, n_h=4, smoke=True
    )
    cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg).train()

    # Construct B=16 sequences with strongly varying SpaceByte chunk densities (prose vs punctuation)
    B, T = 16, 64
    rows = []
    for i in range(B):
        if i % 4 == 0:
            # Dense punctuation/digits -> high chunk count
            r = torch.tensor([((j * 7 + i) % 25) + 35 for j in range(T)], dtype=torch.long)
        else:
            # Pure lowercase ASCII -> low chunk count
            r = torch.tensor([((j + i) % 26) + 100 for j in range(T)], dtype=torch.long)
        rows.append(r)
    xb_all = torch.stack(rows, dim=0)
    yb_all = torch.roll(xb_all, shifts=-1, dims=1)

    # Unsorted equal split (8, 8)
    model.zero_grad(set_to_none=True)
    for st in (0, 8):
        lg = model(xb_all[st : st + 8], run_store=False)
        loss = F.cross_entropy(lg.reshape(-1, cfg.vocab_size), yb_all[st : st + 8].reshape(-1)) * 0.5
        loss.backward()
    grads_unsorted = {
        nm: p.grad.detach().clone()
        for nm, p in model.named_parameters()
        if p.grad is not None
    }

    # Length-sorted asymmetric split (12, 4) weighted by sz / B
    xb_s, yb_s = sort_batch_by_spacebyte_chunks(xb_all, yb_all, max_span=cfg.max_chunk_bytes)
    model.zero_grad(set_to_none=True)
    pos = 0
    for sz in (12, 4):
        lg = model(xb_s[pos : pos + sz], run_store=False)
        loss = F.cross_entropy(
            lg.reshape(-1, cfg.vocab_size), yb_s[pos : pos + sz].reshape(-1)
        ) * (float(sz) / float(B))
        loss.backward()
        pos += sz

    max_diff = 0.0
    for nm, g_ref in grads_unsorted.items():
        p = dict(model.named_parameters())[nm]
        assert p.grad is not None
        max_diff = max(max_diff, float((g_ref - p.grad).abs().max().item()))
    assert max_diff < 1e-5, f"Sorted asymmetric microbatch grad drift {max_diff:.3e} >= 1e-5"


def test_v7_denseptr_v6_gate2_isolation_adamw_quat_and_fp64_parity():
    from scripts.muon_opt import MuonAdamWHybrid

    torch.manual_seed(7501)
    cfg = build_calcite_v7_r4_config(
        "r4_puredp_ptrv6", "S1_5M", store_max_entries=16, n_h=4, smoke=True
    )
    cfg.use_fast_kernels = False
    assert cfg.store_version == "v6"
    assert cfg.store_lex_dim_per_head == 36
    assert cfg.store_min_byte_lag == 24

    model = CalciteV7LM(cfg)
    assert isinstance(model.semantic_store, DensePtrV6Store)
    # Removed template-memorizing trunk MLP `sb_h` must not exist
    assert not hasattr(model.semantic_store, "slot_bias_norm")
    assert not hasattr(model.semantic_store, "slot_bias_fc1")
    assert not hasattr(model.semantic_store, "slot_bias_fc2")

    # Verify +0 B streaming RAM vs DensePtrV5Store
    cfg_v5 = build_calcite_v7_r3_config(
        "crisp_sb_puredp_ptrv5_lag24", "S1_5M", store_max_entries=512, n_h=4, smoke=False
    )
    cfg_v6 = build_calcite_v7_r4_config(
        "r4_puredp_ptrv6", "S1_5M", store_max_entries=512, n_h=4, smoke=False
    )
    assert abs(compute_v7_state_cache_kb(cfg_v6, 32768) - compute_v7_state_cache_kb(cfg_v5, 32768)) < 1e-6

    # Verify 100% AdamW / 0 Muon on semantic_store.*
    opt = MuonAdamWHybrid(
        model,
        base_lr=1.8e-3,
        weight_decay=0.04,
        muon_lr_mult=6.0,
        device="cpu",
        woodbury_lr_mult=1.0,
        protect_crystal=False,
    )
    muon_ids = {id(p) for g in opt.param_groups if g.get("is_muon", False) for p in g["params"]}
    for nm, p in model.semantic_store.named_parameters():
        assert id(p) not in muon_ids, f"DensePtrV6 param `{nm}` leaked into Muon"
    del opt

    # Verify 0 QAT layers inside semantic_store.*
    m_qat = CalciteV7LM(cfg)
    n_q, n_prot = apply_v7_ternary_qat(m_qat)
    assert n_q > 0 and n_prot > 0
    for nm, mod in m_qat.semantic_store.named_modules():
        assert not isinstance(mod, TernaryQATLinear), (
            f"DensePtrV6 submodule `{nm}` was wrongly quantized"
        )
    del m_qat

    # Gate-2 live Step-0 grads on 100% of parameters (including null_len_logit & sem_scale_logit)
    raw = (
        "Vault code Orion -> 76NT9F6M. Привет мир! Key Alpha = 99XZ. "
        "Repeat: Vault code Orion -> 76NT9F6M. End."
    ).encode("utf-8")[:96]
    xb = torch.tensor([[b + 3 for b in raw]], dtype=torch.long)
    logits, diag = model(xb, return_store_diag=True)
    assert isinstance(diag, StoreForwardDiagnostics)
    loss = (
        F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), xb[:, 1:].reshape(-1))
        + 1.0 * model.get_sparsity_loss()
    )
    assert torch.isfinite(loss).item()
    loss.backward()
    dead = [
        nm
        for nm, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)
    ]
    assert not dead, f"Dead Step-0 grads in DensePtrV6: {dead}"
    for key_p in (
        "null_len_logit",
        "sem_scale_logit",
        "null_q_proj.weight",
        "surp_bias_proj.weight",
        "payload_val_bias.weight",
        "copy_ev_fc1.weight",
        "copy_ev_fc2.weight",
    ):
        p_t = dict(model.semantic_store.named_parameters())[key_p]
        assert p_t.grad is not None and float(p_t.grad.abs().max().item()) > 0.0

    # Strict prefix zeroing (`n_vis == 0`) & 0.0 backward grad leak into h / dec_pre / tok_emb
    model.zero_grad(set_to_none=True)
    e_t = model.tok_emb(xb)
    h_enc, _, ctx = model.byte_chunker.encode_to_chunks(e_t, xb)
    h_leaf = h_enc.detach().clone().requires_grad_(True)
    u_w = torch.full((1, h_leaf.size(1), len(model.dp_layers)), 0.6, dtype=h_leaf.dtype)
    u_q = torch.full((1, h_leaf.size(1), len(model.dp_layers)), 0.6, dtype=h_leaf.dtype)
    store_ctx = model.semantic_store.build_batch_store(h_leaf, u_w, u_q, ctx)
    dec_leaf = model.byte_chunker.decode_pre_mlp(h_leaf.detach(), ctx).detach().clone().requires_grad_(True)
    tok_w_leaf = model.tok_emb.weight.detach().clone().requires_grad_(True)
    mem_res, _, _, g_copy = model.semantic_store.read_batch(
        dec_leaf, store_ctx, ctx, u_q, tok_w_leaf
    )
    assert float(mem_res[:, :24].abs().max().item()) == 0.0
    assert float(g_copy[:, :24].abs().max().item()) == 0.0
    assert float(mem_res[:, 24:].abs().max().item()) > 0.0
    mem_res.pow(2).sum().backward()
    assert h_leaf.grad is None or float(h_leaf.grad.abs().max().item()) == 0.0
    assert dec_leaf.grad is None or float(dec_leaf.grad.abs().max().item()) == 0.0
    assert tok_w_leaf.grad is None or float(tok_w_leaf.grad.abs().max().item()) == 0.0

    # Full-model CPU FP64 split prefill + step parity (< 1e-10)
    m64 = model.double().eval()
    eng = CalciteV7StreamEngine(m64)
    T = xb.size(1)
    split_t = 37
    with torch.no_grad():
        ref = m64(xb)
        st = eng.init_state(1, torch.device("cpu"), torch.float64)
        out_pre, st = eng.prefill(xb[:, :split_t], st, return_all_logits=True)
        steps = []
        for t in range(split_t, T):
            lg_t, st = eng.step(xb[:, t], st)
            steps.append(lg_t)
        stream_out = torch.cat([out_pre, torch.stack(steps, dim=1)], dim=1)
    max_err = float((ref - stream_out).abs().max().item())
    assert max_err < 1e-10, f"DensePtrV6 FP64 split parity failed: {max_err:.3e}"
    assert float((ref.argmax(-1) == stream_out.argmax(-1)).float().mean().item()) == 1.0


def test_v7_p4d_dp_swa_gqa_parity_cache_compile_and_lut():
    from simvq_split.quant_lut import PackedLUT2BitLinear

    torch.manual_seed(7502)
    # 1. Verify full S1_5M / S2_25M iso-param & cache budgets
    for tier, max_kb in (("S1_5M", 265.0), ("S2_25M", 335.0)):
        c_pure = build_calcite_v7_r4_config("r4_puredp_ptrv6", tier, store_max_entries=512)
        c_hyb = build_calcite_v7_r4_config("r4_dp_swa48_ptrv6", tier, store_max_entries=512)
        kb_hyb = compute_v7_state_cache_kb(c_hyb, 32768)
        assert kb_hyb <= max_kb, f"{tier} hybrid 32K RAM {kb_hyb:.2f} KB > {max_kb}"
        m_p = CalciteV7LM(c_pure)
        m_h = CalciteV7LM(c_hyb)
        p_pure = sum(p.numel() for p in m_p.parameters())
        p_hyb = sum(p.numel() for p in m_h.parameters())
        assert abs(p_hyb - p_pure) / float(p_pure) <= 0.015, (
            f"{tier} iso-param drift: pure={p_pure:,}, hyb={p_hyb:,}"
        )
        # Live BF16 stream state matches compute_v7_state_cache_kb to < 0.05 KB
        eng_h = CalciteV7StreamEngine(m_h)
        st_h = eng_h.init_state(1, torch.device("cpu"), torch.bfloat16)
        live_kb = st_h.memory_bytes() / 1024.0
        assert abs(live_kb - kb_hyb) < 0.05, f"{tier} cache formula {kb_hyb:.2f} vs live {live_kb:.2f}"
        del m_p, m_h

    # 2. Smoke hybrid + S2_25M-shaped GQA (n_heads=8, n_kv_heads=2, Dh=56 -> d_model=448) checks
    cfg_sm = build_calcite_v7_r4_config(
        "r4_dp_swa48_ptrv6", "S1_5M", store_max_entries=16, n_h=4, smoke=True
    )
    cfg_sm.use_fast_kernels = False
    m_sm = CalciteV7LM(cfg_sm)

    # Gate-2 100% live Step-0 grads
    raw = (
        "Phase R-4 GQA hybrid check: [fox | 412] => 412#fox\n"
        "[oak | 819] => 819#oak\n[ink | 727] => 727#ink\n"
        "Vault Orion -> 76NT9F6M. End."
    ).encode("utf-8")
    xb = torch.tensor([[b + 3 for b in raw]], dtype=torch.long)
    lg = m_sm(xb)
    loss = (
        F.cross_entropy(lg[:, :-1].reshape(-1, cfg_sm.vocab_size), xb[:, 1:].reshape(-1))
        + 1.0 * m_sm.get_sparsity_loss()
    )
    loss.backward()
    dead = [
        nm
        for nm, p in m_sm.named_parameters()
        if p.requires_grad and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)
    ]
    assert not dead, f"Dead Step-0 grads in p4d_dp_swa_gqa: {dead}"

    # Verify sliding_window_sdpa across Bq=256 boundary (M > 256 chunks via punctuation-dense L=600)
    # and O(1) RAM invariance from L=128 to L=1024
    m_sm.eval()
    xb_long = torch.tensor([[35 + (i % 20) for i in range(600)]], dtype=torch.long)
    with torch.no_grad():
        lg_long = m_sm(xb_long)
    assert torch.isfinite(lg_long).all()
    eng_sm = CalciteV7StreamEngine(m_sm)
    with torch.no_grad():
        _, st128 = eng_sm.prefill(xb_long[:, :128], return_all_logits=False)
        _, st512 = eng_sm.prefill(xb_long[:, :512], return_all_logits=False)
    assert st128.memory_bytes() == st512.memory_bytes()

    # CPU FP64 split parity (< 1e-10) crossing W=16 chunk window
    m64 = m_sm.double().eval()
    eng64 = CalciteV7StreamEngine(m64)
    xb_fp64 = xb[:, :110]
    split_t = 47
    with torch.no_grad():
        ref = m64(xb_fp64)
        st64 = eng64.init_state(1, torch.device("cpu"), torch.float64)
        p1, st64 = eng64.prefill(xb_fp64[:, :split_t], st64, return_all_logits=True)
        steps = []
        for t in range(split_t, xb_fp64.size(1)):
            lt, st64 = eng64.step(xb_fp64[:, t], st64)
            steps.append(lt)
        stm = torch.cat([p1, torch.stack(steps, dim=1)], dim=1)
    max_err = float((ref - stm).abs().max().item())
    assert max_err < 1e-10, f"p4d_dp_swa_gqa FP64 split parity failed: {max_err:.3e}"
    assert float((ref.argmax(-1) == stm.argmax(-1)).float().mean().item()) == 1.0

    # Verify S2_25M-shaped GQA (d=448, H=8, kv=2, Dh=56) 2-bit LUT QAT + pack parity + row_aligned
    cfg_25_small = build_calcite_v7_r4_config(
        "r4_dp_swa48_ptrv6", "S2_25M", store_max_entries=16, n_h=4, smoke=False
    )
    cfg_25_small.d_ff = 256
    cfg_25_small.mem_d_ff = 256
    cfg_25_small.byte_d_ff = 128
    cfg_25_small.mem_heads = 4
    cfg_25_small.mem_dim = 16
    cfg_25_small.use_fast_kernels = False
    m_lut_src = CalciteV7LM(cfg_25_small).eval()
    apply_v7_ternary_qat(m_lut_src)
    m_lut = pack_v7_model_2bit_lut(m_lut_src).eval()
    for blk in m_lut.swa_blocks:
        for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            proj = getattr(blk.attn, proj_name)
            assert isinstance(proj, PackedLUT2BitLinear)
            assert proj.row_aligned is True
    with torch.no_grad():
        lg_qat = m_lut_src(xb[:, :64]).float()
        lg_pk = m_lut(xb[:, :64]).float()
    lut_err = float((lg_qat - lg_pk).abs().max().item())
    assert lut_err < 2e-5, f"p4d_dp_swa_gqa 2-bit LUT parity failed: {lut_err:.3e}"
    assert float((lg_qat.argmax(-1) == lg_pk.argmax(-1)).float().mean().item()) == 1.0

    # GPU compile_v7_modules + unwrap_compiled_state_dict parity across 2 chunk densities
    if torch.cuda.is_available() and is_dp_triton_available(torch.device("cuda"), 16, 4):
        from scripts.phase_r.compile_v7 import compile_v7_modules, unwrap_compiled_state_dict

        dev = torch.device("cuda")
        cfg_gpu = build_calcite_v7_r4_config(
            "r4_dp_swa48_ptrv6", "S1_5M", store_max_entries=None, n_h=4, smoke=True
        )
        m_gpu = CalciteV7LM(cfg_gpu).to(dev)
        exp_keys = sorted(m_gpu.state_dict().keys())
        compile_v7_modules(m_gpu)
        m_gpu.train()
        for xb_g in (
            torch.randint(35, 65, (4, 96), device=dev, dtype=torch.long),
            torch.randint(97, 120, (4, 96), device=dev, dtype=torch.long),
        ):
            m_gpu.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_g = m_gpu(xb_g, run_store=True)
                loss_g = F.cross_entropy(
                    lg_g[:, :-1].float().reshape(-1, cfg_gpu.vocab_size), xb_g[:, 1:].reshape(-1)
                ) + m_gpu.get_sparsity_loss()
            assert torch.isfinite(loss_g).all()
            loss_g.backward()
        assert sorted(unwrap_compiled_state_dict(m_gpu).keys()) == exp_keys


# ---------------------------------------------------------------------------
# Phase S-Infer: 2-bit LUT Accelerator, AVX-512F CPU Streaming, Triton & CUDA Graphs
# ---------------------------------------------------------------------------


def _build_s_infer_smoke_model(kind: str, *, max_entries: int | None = 16) -> CalciteV7LM:
    from calcite_v5.semantic_store import SurpriseGatedSemanticStore

    cfg = build_calcite_v7_r4_config(
        "r4_puredp_ptrv6", "S1_5M", store_max_entries=max_entries, smoke=True
    )
    cfg.store_max_entries = max_entries
    if kind in ("v3", "v4", "v5", "v6"):
        cfg.store_version = kind
        if kind in ("v3", "v4"):
            cfg.store_lex_dim_per_head = 24
    elif kind == "none":
        cfg.use_semantic_store = False
    else:
        raise ValueError(f"Unknown smoke kind: {kind}")
    model = CalciteV7LM(cfg).eval()
    if kind == "none":
        assert model.semantic_store is None
    else:
        assert model.semantic_store is not None
        expected_cls = {
            "v3": SurpriseGatedSemanticStore,
            "v4": DensePtrV4Store,
            "v5": DensePtrV5Store,
            "v6": DensePtrV6Store,
        }[kind]
        assert type(model.semantic_store) is expected_cls
        assert model.semantic_store.max_entries == max_entries
    return model


def test_v7_phase_s_infer_cpu_ops_and_lut_accel_parity():
    from calcite_v7.fast_cpu_ops import (
        denseptr_fuse_logits_cpu,
        denseptr_push_byte_cpu,
        denseptr_read_step_cpu,
        dp_prefill_scan_cpu,
        dp_step_cpu,
        ssm_step_cpu,
    )
    from calcite_v7.fast_stream import spacebyte_step_scalar_fsm
    from kernels.fast_packed_lut import FastPackedLUT2BitLinear, FusedPackedSwiGLU

    torch.manual_seed(8101)
    assert is_fast_cpu_ops_available(), f"fast_cpu_ops unavailable: {get_fast_cpu_ops_info()}"

    # 1. Direct C++ op parity: dp_step_cpu, dp_prefill_scan_cpu, ssm_step_cpu
    for D in (16, 32):
        for n_h in (2, 4):
            H, M = 4, 11
            S_init = torch.randn(H, D, D) * 0.1
            q = F.normalize(torch.randn(M, H, D), dim=-1)
            k = F.normalize(torch.randn(M, H, n_h, D), dim=-1)
            v = torch.randn(M, H, n_h, D) * 0.3
            beta = 2.0 * torch.sigmoid(torch.randn(M, H, n_h))
            alpha = torch.sigmoid(torch.randn(M, H, D))

            # Exact reference via `_dp_block_scan_jit` step-by-step
            S_ref = S_init.clone()
            outs_ref, u_ref, hist_ref = [], [], []
            for t in range(M):
                ot, ut, S_ref = _dp_block_scan_jit(
                    S_ref,
                    q[t : t + 1],
                    k[t : t + 1],
                    v[t : t + 1],
                    beta[t : t + 1],
                    alpha[t : t + 1],
                )
                outs_ref.append(ot[0])
                u_ref.append(ut[0])
                hist_ref.append(S_ref.clone())
            outs_ref_t = torch.stack(outs_ref, dim=0)
            u_ref_t = torch.stack(u_ref, dim=0)
            hist_ref_t = torch.stack(hist_ref, dim=0)

            S_pre = S_init.clone()
            o_pre, u_pre, h_pre = dp_prefill_scan_cpu(S_pre, q, k, v, beta, alpha, need_s_hist=True)
            assert h_pre is not None
            assert float((o_pre - outs_ref_t).abs().max().item()) < 2e-5
            assert float((u_pre - u_ref_t).abs().max().item()) < 2e-5
            assert float((S_pre - S_ref).abs().max().item()) < 2e-5
            assert float((h_pre - hist_ref_t).abs().max().item()) < 2e-5

            S_st = S_init.clone()
            for t in range(M):
                o_t, u_t = dp_step_cpu(S_st, q[t], k[t], v[t], beta[t], alpha[t])
                assert float((o_t - outs_ref_t[t]).abs().max().item()) < 2e-5
                assert float((u_t - u_ref_t[t]).abs().max().item()) < 2e-5
            assert float((S_st - S_ref).abs().max().item()) < 2e-5

    # ssm_step_cpu parity vs CausalByteSSMBlock.step
    blk = CausalByteSSMBlock(d_model=64, d_ssm=48, a_rank=16).eval()
    with torch.no_grad():
        nn.init.normal_(blk.conv4.weight, std=0.2)
        nn.init.normal_(blk.conv4.bias, std=0.05)
        s_ref_ssm = torch.randn(1, 48) * 0.2
        ring_ref = torch.randn(1, 3, 48) * 0.2
        s_cpu_ssm = s_ref_ssm.clone()
        ring_cpu = ring_ref.clone()
        cw = blk.conv4.weight.detach().squeeze(1).contiguous()
        cb = blk.conv4.bias.detach().contiguous()
        ptr_ref = 0
        for _ in range(8):
            x_t = torch.randn(1, 64)
            y_ref, ptr_ref = blk.step(x_t, s_ref_ssm, ring_ref, ptr_ref)
            x_n = blk.norm(x_t)
            u_t, g_t = blk.ug_proj(x_n).chunk(2, dim=-1)
            a_t = torch.sigmoid(blk.a_up(F.silu(blk.a_down(x_n))))
            mid_c = ssm_step_cpu(u_t, g_t, a_t, s_cpu_ssm, ring_cpu, cw, cb, blk.ssm_norm.weight, blk.ssm_norm.eps)
            y_cpu = x_t + blk.out_proj(mid_c)
            assert float((y_ref - y_cpu).abs().max().item()) < 2e-5

    # Direct denseptr_*_cpu parity across v3/v4/v5/v6 and n_fill in (0, 2, 16)
    raw_seq = (
        "Phase S-Infer CPU test: Привет 12345! Key Orion -> 76NT9F6M. "
        "Repeat Key Orion -> 76NT9F6M again."
    ).encode("utf-8")
    xb = torch.tensor([[b + 3 for b in raw_seq]], dtype=torch.long)

    for kind in ("v3", "v4", "v5", "v6", "none"):
        m_fast = _build_s_infer_smoke_model(kind, max_entries=16)
        m_ref = _build_s_infer_smoke_model(kind, max_entries=16)
        m_ref.load_state_dict(m_fast.state_dict())
        m_ref.use_fast_kernels = False
        with torch.no_grad():
            if m_fast.semantic_store is not None:
                m_fast.semantic_store.null_bias.fill_(0.0)
                m_fast.semantic_store.miss_fc2.weight.normal_(std=0.15)
                m_ref.load_state_dict(m_fast.state_dict())

        eng_f = CalciteV7StreamEngine(m_fast)
        eng_r = CalciteV7StreamEngine(m_ref)

        # Direct push_byte + read_step + fuse_logits spot check at n_fill in (0, 2, 16)
        if kind != "none":
            assert m_fast.semantic_store is not None
            st_mod = m_fast.semantic_store
            vid = int(kind[1:])
            for n_fill_t in (0, 2, 16):
                ss_c = st_mod.init_stream_state(1, torch.device("cpu"), torch.float32)
                ss_r = st_mod.init_stream_state(1, torch.device("cpu"), torch.float32)
                with torch.no_grad():
                    if n_fill_t > 0:
                        ss_r.k_lex[:, :n_fill_t].normal_(std=0.3)
                        ss_r.k_sem[:, :n_fill_t].normal_(std=0.3)
                        ss_r.payload_tok[:, :n_fill_t].random_(3, 128)
                        ss_r.b_slot[:, :n_fill_t].normal_(std=0.5)
                        ss_r.write_chunk_pos[:, :n_fill_t] = torch.arange(n_fill_t)
                        ss_r.write_byte_pos[:, :n_fill_t] = torch.arange(n_fill_t) * 4
                        ss_r.valid_slot[:, :n_fill_t] = True
                        ss_r.n_fill = n_fill_t
                    ss_r.last_u_q.fill_(0.6)
                    ss_c.k_lex.copy_(ss_r.k_lex)
                    ss_c.k_sem.copy_(ss_r.k_sem)
                    ss_c.payload_tok.copy_(ss_r.payload_tok)
                    ss_c.b_slot.copy_(ss_r.b_slot)
                    ss_c.write_chunk_pos.copy_(ss_r.write_chunk_pos)
                    ss_c.write_byte_pos.copy_(ss_r.write_byte_pos)
                    ss_c.valid_slot.copy_(ss_r.valid_slot)
                    ss_c.last_u_q.copy_(ss_r.last_u_q)
                    ss_c.n_fill = n_fill_t
                    tok_t = torch.tensor([68], dtype=torch.long)
                    hb_t = torch.randn(1, m_fast.cfg.d_model)
                    st_mod.push_byte_step(tok_t, hb_t, ss_r)
                    w_sw = torch.sigmoid(
                        st_mod.sal_w_fc2(F.silu(st_mod.sal_w_fc1(st_mod.sal_w_norm(hb_t))))
                    )
                    w_sq = torch.sigmoid(
                        st_mod.sal_q_fc2(F.silu(st_mod.sal_q_fc1(st_mod.sal_q_norm(hb_t))))
                    )
                    denseptr_push_byte_cpu(
                        68,
                        ss_c.z_w_ptr,
                        ss_c.z_q_ptr,
                        st_mod.ng_table_3,
                        st_mod.ng_table_4,
                        w_sw,
                        w_sq,
                        ss_c.ring_tok,
                        ss_c.ring_z_w,
                        ss_c.ring_z_q,
                        st_mod.hash_buckets,
                    )
                    ss_c.z_w_ptr = (ss_c.z_w_ptr + 1) % st_mod.write_win
                    ss_c.z_q_ptr = (ss_c.z_q_ptr + 1) % st_mod.query_win
                    dec_t = torch.randn(1, m_fast.cfg.d_model)
                    _, cp_r, ch_r, gc_r = st_mod.read_byte_step(
                        dec_t, n_fill_t + 4, (n_fill_t + 10) * 4, ss_r, m_fast.tok_emb.weight
                    )
                    q_sem = st_mod.sem_q_proj(st_mod.sem_q_norm(dec_t))
                    q_nn = st_mod.ptr_q_norm(dec_t)
                    q_ptr = st_mod.ptr_q_proj(q_nn)
                    qs_mod = (2.5 if vid == 6 else 4.0) * torch.tanh(
                        st_mod.null_q_proj(q_nn) + st_mod.null_u_proj(ss_c.last_u_q - 0.5)
                    )
                    cp_c, ch_c, hv_c, _, _ = denseptr_read_step_cpu(
                        ss_c.ring_z_q,
                        q_sem,
                        q_ptr,
                        qs_mod,
                        ss_c.k_lex,
                        ss_c.k_sem,
                        ss_c.payload_tok,
                        ss_c.b_slot,
                        ss_c.write_chunk_pos,
                        ss_c.write_byte_pos,
                        ss_c.valid_slot,
                        ss_c.ring_tok,
                        st_mod.ptr_tok_emb.weight,
                        st_mod.ptr_conv1.weight,
                        st_mod.ptr_conv1.bias,
                        st_mod.ptr_conv2.weight,
                        st_mod.ptr_conv2.bias,
                        st_mod.ptr_k_norm.weight,
                        st_mod.ptr_k_norm.eps,
                        m_fast.tok_emb.weight.detach(),
                        st_mod.lex_scale_logit,
                        st_mod.sem_scale_logit,
                        st_mod.ptr_scale_logit,
                        st_mod.cont_match_logit,
                        st_mod.null_bias,
                        st_mod.null_len_logit,
                        st_mod.recency_logit,
                        version_id=vid,
                        n_cur=n_fill_t,
                        cur_chunk_idx=n_fill_t + 4,
                        cur_byte_idx=(n_fill_t + 10) * 4,
                        top_k=st_mod.top_k,
                        min_byte_lag=st_mod.min_byte_lag,
                    )
                    assert float((cp_r - cp_c).abs().max().item()) < 2e-5
                    assert float((ch_r - ch_c).abs().max().item()) < 2e-5
                    lm_lg = torch.randn(1, m_fast.cfg.vocab_size)
                    miss_lg = st_mod.compute_miss_logits(dec_t, ch_r, gc_r)
                    fg_r = st_mod.fuse_logits(lm_lg, cp_r, ch_r, gc_r, miss_logits=miss_lg)
                    fg_c, arg_c = denseptr_fuse_logits_cpu(lm_lg, cp_c, ch_c, gc_r, miss_lg)
                    assert float((fg_r - fg_c).abs().max().item()) < 2e-5
                    assert arg_c == int(fg_r.argmax(dim=-1).item())
                    assert float(hv_c.item()) in (0.0, 1.0)

        # Full byte-0 streaming + split prefill+step + greedy generate + EOS early stop + O(1) RAM
        with torch.inference_mode():
            sf = eng_f.init_state(1)
            sr = eng_r.init_state(1)
            max_e = 0.0
            for t in range(xb.size(1)):
                lf, sf = eng_f.step(xb[:, t], sf)
                lr, sr = eng_r.step(xb[:, t], sr)
                max_e = max(max_e, float((lf - lr).abs().max().item()))
                assert int(lf.argmax(-1).item()) == int(lr.argmax(-1).item())
            assert max_e < 2e-5, f"CPU stream byte0 err {kind}: {max_e:.3e}"
            assert sf.memory_bytes() == sr.memory_bytes()

            _, sf_sp = eng_f.prefill(xb[:, :29], return_all_logits=False)
            _, sr_sp = eng_r.prefill(xb[:, :29], return_all_logits=False)
            max_sp = 0.0
            for t in range(29, xb.size(1)):
                lf, sf_sp = eng_f.step(xb[:, t], sf_sp)
                lr, sr_sp = eng_r.step(xb[:, t], sr_sp)
                max_sp = max(max_sp, float((lf - lr).abs().max().item()))
            assert max_sp < 2e-5, f"CPU stream split err {kind}: {max_sp:.3e}"

            gf, sgf = eng_f.generate(xb[:, :24], max_new_bytes=16, temperature=0.0)
            gr, sgr = eng_r.generate(xb[:, :24], max_new_bytes=16, temperature=0.0)
            assert torch.equal(gf, gr), f"CPU generate mismatch {kind}"
            assert sgf.total_bytes == sgr.total_bytes == 40
            assert sgf.memory_bytes() == sgr.memory_bytes()

            # EOS early stop parity
            eos_tok = int(gr[0, 26].item())
            gf_eos, sgf_eos = eng_f.generate(xb[:, :24], max_new_bytes=16, temperature=0.0, eos_token_id=eos_tok)
            gr_eos, sgr_eos = eng_r.generate(xb[:, :24], max_new_bytes=16, temperature=0.0, eos_token_id=eos_tok)
            assert torch.equal(gf_eos, gr_eos)
            assert sgf_eos.total_bytes == sgr_eos.total_bytes

    # 2. SpaceByte scalar FSM exactness on UTF-8 / punctuation / PAD / max_span
    ch = _build_s_infer_smoke_model("v6").byte_chunker
    assert isinstance(ch, SpaceByteSSMChunker)
    adv_ids = [b + 3 for b in "Привет 🚀, a_b! 12345678901234567890".encode("utf-8")] + [0, 0, 68]
    st_ch = ch.init_stream_state(1, torch.device("cpu"), torch.float32)
    pw, pp, rl = False, False, 0
    with torch.no_grad():
        for idx, tid in enumerate(adv_ids):
            f_s, off_s, pw, pp, rl = spacebyte_step_scalar_fsm(
                tid, pw, pp, rl, idx, ch.pad_token_id, ch.max_utf8_bytes
            )
            f_t, _, _, _, _, off_t, _ = ch.encode_byte_step(
                torch.tensor([tid]), torch.zeros(1, ch.d_model), st_ch, compute_lex=False
            )
            assert f_s == bool(f_t[0].item()) and off_s == int(off_t[0].item())

    # 3. accelerate_v7_lut_model (QAT->LUT + FastPacked + FusedSwiGLU) CPU parity under inference_mode
    m_qat = _build_s_infer_smoke_model("v6", max_entries=16)
    apply_v7_ternary_qat(m_qat)
    m_lut_acc = accelerate_v7_lut_model(m_qat, backend="cpu", fuse_swiglu=True, inplace=False)
    assert any(isinstance(sub, FastPackedLUT2BitLinear) for sub in m_lut_acc.modules())
    assert any(isinstance(sub, FusedPackedSwiGLU) for sub in m_lut_acc.modules())
    m_lut_ref = pack_v7_model_2bit_lut(copy.deepcopy(m_qat))
    m_lut_ref.use_fast_kernels = False
    with torch.inference_mode():
        gf_l, _ = CalciteV7StreamEngine(m_lut_acc).generate(xb[:, :24], max_new_bytes=16)
        gr_l, _ = CalciteV7StreamEngine(m_lut_ref).generate(xb[:, :24], max_new_bytes=16)
    assert torch.equal(gf_l, gr_l)

    # 4. CPU FP64 eager fallback remains exact (< 1e-10)
    m64 = _build_s_infer_smoke_model("v6", max_entries=16).double().eval()
    eng64 = CalciteV7StreamEngine(m64)
    with torch.no_grad():
        ref64 = m64(xb[:, :64])
        st64 = eng64.init_state(1, torch.device("cpu"), torch.float64)
        p64, st64 = eng64.prefill(xb[:, :28], st64, return_all_logits=True)
        steps64 = [eng64.step(xb[:, t], st64)[0] for t in range(28, 64)]
        out64 = torch.cat([p64, torch.stack(steps64, dim=1)], dim=1)
    assert float((ref64 - out64).abs().max().item()) < 1e-10

    # 5. CPU safety guards: deep >= 16-layer PureDP falls back cleanly to eager & OOB tok_id raises cleanly
    cfg_deep = build_calcite_v7_r4_config("r4_puredp_ptrv6", "S1_5M", store_max_entries=16, smoke=True)
    cfg_deep.store_max_entries = 16
    cfg_deep.mem_after_swa = tuple(range(16))
    m_deep = CalciteV7LM(cfg_deep).eval()
    eng_deep = CalciteV7StreamEngine(m_deep)
    st_deep = eng_deep.init_state(1, torch.device("cpu"), torch.float32)
    lg_deep, _ = eng_deep.step(torch.tensor([68], dtype=torch.long), st_deep)
    assert eng_deep._cpu_runner is None and torch.isfinite(lg_deep).all()

    m_oob = _build_s_infer_smoke_model("v6", max_entries=16)
    eng_oob = CalciteV7StreamEngine(m_oob)
    st_oob = eng_oob.init_state(1, torch.device("cpu"), torch.float32)
    with pytest.raises((RuntimeError, IndexError)):
        eng_oob.step(torch.tensor([999999], dtype=torch.long), st_oob)
    with pytest.raises((RuntimeError, IndexError)):
        eng_oob.step(torch.tensor([-5], dtype=torch.long), st_oob)


def test_v7_phase_s_infer_gpu_triton_and_cuda_graph_parity():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda")
    if not (is_fast_triton_ops_available(dev) and is_dp_triton_available(dev, 16, 4)):
        pytest.skip("Triton ops unavailable")

    torch.manual_seed(8102)

    # 1. Direct Triton DP inference kernels (step & prefill) parity
    for D in (16, 32):
        for n_h in (2, 4):
            H, M = 4, 12
            S0 = torch.randn(H, D, D, device=dev) * 0.1
            q = F.normalize(torch.randn(M, H, D, device=dev), dim=-1)
            k = F.normalize(torch.randn(M, H, n_h, D, device=dev), dim=-1)
            v = torch.randn(M, H, n_h, D, device=dev) * 0.3
            beta = 2.0 * torch.sigmoid(torch.randn(M, H, n_h, device=dev))
            alpha = torch.sigmoid(torch.randn(M, H, D, device=dev))

            S_ref = S0.clone()
            outs_r, u_r, h_r = [], [], []
            for t in range(M):
                ot, ut, S_ref = _dp_block_scan_jit(
                    S_ref,
                    q[t : t + 1],
                    k[t : t + 1],
                    v[t : t + 1],
                    beta[t : t + 1],
                    alpha[t : t + 1],
                )
                outs_r.append(ot[0])
                u_r.append(ut[0])
                h_r.append(S_ref.clone())
            outs_rt, u_rt, h_rt = torch.stack(outs_r), torch.stack(u_r), torch.stack(h_r)

            S_p = S0.clone()
            op, up, hp = dp_prefill_scan_triton(S_p, q, k, v, beta, alpha, need_s_hist=True)
            assert hp is not None
            assert float((op - outs_rt).abs().max().item()) < 2e-5
            assert float((up - u_rt).abs().max().item()) < 2e-5
            assert float((S_p - S_ref).abs().max().item()) < 2e-5
            assert float((hp - h_rt).abs().max().item()) < 2e-5

            S_s = S0.clone()
            for t in range(M):
                ot, ut = dp_step_triton(S_s, q[t], k[t], v[t], beta[t], alpha[t])
                assert float((ot - outs_rt[t]).abs().max().item()) < 2e-5
                assert float((ut - u_rt[t]).abs().max().item()) < 2e-5
            assert float((S_s - S_ref).abs().max().item()) < 2e-5

    # 2. Direct 4 Triton DensePtr kernels parity across v3/v4/v5/v6 and n_fill={0,2,16,512}
    for kind in ("v3", "v6"):
        m_st = _build_s_infer_smoke_model(kind, max_entries=512).to(dev)
        st = m_st.semantic_store
        assert st is not None
        vid = int(kind[1:])
        cap = 512
        for n_fill_t, n_vis_req in ((0, 0), (2, 1), (16, 3), (512, 200)):
            ss_t = st.init_stream_state(1, dev, torch.float32)
            ss_r = st.init_stream_state(1, dev, torch.float32)
            with torch.no_grad():
                if n_fill_t > 0:
                    ss_r.k_lex[:, :n_fill_t].normal_(std=0.3)
                    ss_r.k_sem[:, :n_fill_t].normal_(std=0.3)
                    ss_r.payload_tok[:, :n_fill_t].random_(3, 128)
                    ss_r.b_slot[:, :n_fill_t].normal_(std=0.4)
                    # First n_vis_req entries strictly before min_byte_lag, rest recent (invisible)
                    w_bytes = torch.full((n_fill_t,), 10000, device=dev, dtype=torch.long)
                    w_chunks = torch.full((n_fill_t,), 2500, device=dev, dtype=torch.long)
                    if n_vis_req > 0:
                        w_bytes[:n_vis_req] = torch.arange(n_vis_req, device=dev) * 4
                        w_chunks[:n_vis_req] = torch.arange(n_vis_req, device=dev)
                    ss_r.write_byte_pos[:, :n_fill_t] = w_bytes
                    ss_r.write_chunk_pos[:, :n_fill_t] = w_chunks
                    ss_r.valid_slot[:, :n_fill_t] = True
                    ss_r.n_fill = n_fill_t
                ss_r.last_u_q.fill_(0.55)
                ss_t.k_lex.copy_(ss_r.k_lex)
                ss_t.k_sem.copy_(ss_r.k_sem)
                ss_t.payload_tok.copy_(ss_r.payload_tok)
                ss_t.b_slot.copy_(ss_r.b_slot)
                ss_t.write_chunk_pos.copy_(ss_r.write_chunk_pos)
                ss_t.write_byte_pos.copy_(ss_r.write_byte_pos)
                ss_t.valid_slot.copy_(ss_r.valid_slot)
                ss_t.last_u_q.copy_(ss_r.last_u_q)
                ss_t.n_fill = n_fill_t

                tok_t = torch.tensor([72], device=dev, dtype=torch.long)
                hb_t = torch.randn(1, m_st.cfg.d_model, device=dev)
                st.push_byte_step(tok_t, hb_t, ss_r)
                w_sw = torch.sigmoid(
                    st.sal_w_fc2(F.silu(st.sal_w_fc1(st.sal_w_norm(hb_t))))
                )
                w_sq = torch.sigmoid(
                    st.sal_q_fc2(F.silu(st.sal_q_fc1(st.sal_q_norm(hb_t))))
                )
                meta = torch.tensor(
                    [72, 0, 10002, 2501, 1, 0, 0, n_fill_t, ss_t.z_w_ptr, ss_t.z_q_ptr],
                    device=dev,
                    dtype=torch.long,
                )
                rl_b = torch.zeros((1,), device=dev, dtype=torch.long)
                pw_b = torch.zeros((1,), device=dev, dtype=torch.bool)
                pp_b = torch.zeros((1,), device=dev, dtype=torch.bool)
                denseptr_push_byte_triton(
                    meta,
                    st.ng_table_3,
                    st.ng_table_4,
                    w_sw,
                    w_sq,
                    ss_t.ring_tok,
                    ss_t.ring_z_w,
                    ss_t.ring_z_q,
                    rl_b,
                    pw_b,
                    pp_b,
                    hash_buckets=st.hash_buckets,
                    payload_len=st.payload_len,
                    d_h=st.lex_dim_per_head,
                )
                dec_t = torch.randn(1, m_st.cfg.d_model, device=dev)
                _, cp_r, ch_r, gc_r = st.read_byte_step(
                    dec_t, 2501, 10002, ss_r, m_st.tok_emb.weight
                )
                q_sem = st.sem_q_proj(st.sem_q_norm(dec_t))
                q_nn = st.ptr_q_norm(dec_t)
                q_ptr = st.ptr_q_proj(q_nn)
                qs_mod = (2.5 if vid == 6 else 4.0) * torch.tanh(
                    st.null_q_proj(q_nn) + st.null_u_proj(ss_t.last_u_q - 0.5)
                )
                top_i, p_sl, sc_b = denseptr_score_topk_triton(
                    ss_t.ring_z_q,
                    q_sem,
                    qs_mod,
                    ss_t.k_lex,
                    ss_t.k_sem,
                    ss_t.b_slot,
                    ss_t.write_chunk_pos,
                    ss_t.write_byte_pos,
                    ss_t.valid_slot,
                    meta,
                    st.lex_scale_logit,
                    st.sem_scale_logit,
                    st.null_bias,
                    st.null_len_logit,
                    st.recency_logit,
                    version_id=vid,
                    cap=cap,
                    d_h=st.lex_dim_per_head,
                    sem_dim=st.sem_dim,
                    query_win=st.query_win,
                    top_k=st.top_k,
                    min_byte_lag=st.min_byte_lag,
                )
                top_tok = ss_t.payload_tok[0].index_select(0, top_i[0]).unsqueeze(0)
                top_pk = st._encode_payload_keys(top_tok, acc_dt=torch.float32)
                cp_t, _ = denseptr_ptr_scatter_triton(
                    q_ptr,
                    top_pk,
                    top_tok,
                    p_sl,
                    ss_t.ring_tok,
                    st.ptr_scale_logit,
                    st.cont_match_logit,
                    sc_b,
                    top_k=st.top_k,
                    payload_len=st.payload_len,
                    ptr_dim=st.ptr_dim,
                    vocab_size=st.vocab_size,
                    mask_ws_eq1=(vid == 6),
                )
                assert float((cp_r - cp_t).abs().max().item()) < 2e-5
                assert float((ch_r[0, 0] - sc_b[0]).abs().item()) < 2e-5
                lm_lg = torch.randn(1, m_st.cfg.vocab_size, device=dev)
                miss_lg = st.compute_miss_logits(dec_t, ch_r, gc_r)
                fg_r = st.fuse_logits(lm_lg, cp_r, ch_r, gc_r, miss_logits=miss_lg)
                fg_t = torch.empty_like(lm_lg)
                arg_t = torch.empty(1, device=dev, dtype=torch.long)
                denseptr_fuse_logits_triton(
                    lm_lg, cp_t, sc_b[0:1].view(1, 1), gc_r, miss_lg, fg_t, arg_t
                )
                assert float((fg_r - fg_t).abs().max().item()) < 2e-5
                assert int(arg_t[0].item()) == int(fg_r.argmax(dim=-1).item())

    # 3. Full CalciteV7StreamEngine(use_cuda_graph=True) parity across v3/v5/v6/none + LUT + BF16
    raw_seq = (
        "Phase S-Infer GPU CG check: Привет 12345! Key Orion -> 76NT9F6M. "
        "Repeat Key Orion -> 76NT9F6M now."
    ).encode("utf-8")
    xb_g = torch.tensor([[b + 3 for b in raw_seq]], device=dev, dtype=torch.long)
    xb_g2 = torch.roll(xb_g, shifts=11, dims=1)

    for kind in ("v3", "v5", "v6", "none"):
        m = _build_s_infer_smoke_model(kind, max_entries=16).to(dev)
        with torch.no_grad():
            if m.semantic_store is not None:
                m.semantic_store.null_bias.fill_(0.0)
                m.semantic_store.miss_fc2.weight.normal_(std=0.15)
        eng_cg = CalciteV7StreamEngine(m, use_cuda_graph=True)
        eng_eag = CalciteV7StreamEngine(m, use_cuda_graph=False)

        # byte-0 parity + O(1) RAM invariance
        sc, se = eng_cg.init_state(1, dev, torch.float32), eng_eag.init_state(1, dev, torch.float32)
        mem0 = sc.memory_bytes()
        max_b0 = 0.0
        for t in range(xb_g.size(1)):
            lc, sc = eng_cg.step(xb_g[:, t], sc)
            le, se = eng_eag.step(xb_g[:, t], se)
            max_b0 = max(max_b0, float((lc - le).abs().max().item()))
            assert int(lc.argmax(-1).item()) == int(le.argmax(-1).item())
        assert max_b0 < 2e-5, f"GPU CG byte0 {kind}: {max_b0:.3e}"
        assert sc.memory_bytes() == se.memory_bytes() == mem0

        # prefill -> CG -> eager -> CG handoff
        _, sm = eng_cg.prefill(xb_g[:, :22], return_all_logits=False)
        _, sr = eng_eag.prefill(xb_g[:, :22], return_all_logits=False)
        max_ho = 0.0
        for t in range(22, 48):
            eng_cg.enable_cuda_graph(not (30 <= t < 38))
            lm, sm = eng_cg.step(xb_g[:, t], sm)
            lr, sr = eng_eag.step(xb_g[:, t], sr)
            max_ho = max(max_ho, float((lm - lr).abs().max().item()))
        assert max_ho < 2e-5, f"GPU CG handoff {kind}: {max_ho:.3e}"

        # Interleaved two states on same CG engine
        eng_cg.enable_cuda_graph(True)
        s1c, s2c = eng_cg.init_state(1, dev, torch.float32), eng_cg.init_state(1, dev, torch.float32)
        s1e, s2e = eng_eag.init_state(1, dev, torch.float32), eng_eag.init_state(1, dev, torch.float32)
        for t in range(20):
            l1c, s1c = eng_cg.step(xb_g[:, t], s1c)
            l2c, s2c = eng_cg.step(xb_g2[:, t], s2c)
            l1e, s1e = eng_eag.step(xb_g[:, t], s1e)
            l2e, s2e = eng_eag.step(xb_g2[:, t], s2e)
            assert float((l1c - l1e).abs().max().item()) < 2e-5
            assert float((l2c - l2e).abs().max().item()) < 2e-5

        # inference_mode + greedy generate + EOS early stop
        with torch.inference_mode():
            gc_out, sgc = eng_cg.generate(xb_g[:, :24], max_new_bytes=16, temperature=0.0)
            ge_out, sge = eng_eag.generate(xb_g[:, :24], max_new_bytes=16, temperature=0.0)
            assert torch.equal(gc_out, ge_out)
            assert sgc.total_bytes == sge.total_bytes == 40
            eos_id = int(ge_out[0, 27].item())
            gc_eos, _ = eng_cg.generate(xb_g[:, :24], max_new_bytes=16, eos_token_id=eos_id)
            ge_eos, _ = eng_eag.generate(xb_g[:, :24], max_new_bytes=16, eos_token_id=eos_id)
            assert torch.equal(gc_eos, ge_eos)

    # 4. GPU 2-bit LUT accelerated CG + BF16 CG parity
    m_v6 = _build_s_infer_smoke_model("v6", max_entries=16).to(dev)
    m_bf16 = copy.deepcopy(m_v6).to(torch.bfloat16)
    with torch.inference_mode():
        sc_b, se_b = (
            CalciteV7StreamEngine(m_bf16, use_cuda_graph=True),
            CalciteV7StreamEngine(m_bf16, use_cuda_graph=False),
        )
        sb1, sb2 = sc_b.init_state(1, dev, torch.bfloat16), se_b.init_state(1, dev, torch.bfloat16)
        max_bf16 = 0.0
        for t in range(32):
            l1, sb1 = sc_b.step(xb_g[:, t], sb1)
            l2, sb2 = se_b.step(xb_g[:, t], sb2)
            max_bf16 = max(max_bf16, float((l1.float() - l2.float()).abs().max().item()))
        assert max_bf16 < 2e-3, f"GPU BF16 CG err: {max_bf16:.3e}"

    apply_v7_ternary_qat(m_v6)
    m_lut_gpu = accelerate_v7_lut_model(m_v6, backend="cuda", fuse_swiglu=True, inplace=False)
    m_lut_ref = pack_v7_model_2bit_lut(copy.deepcopy(m_v6))
    with torch.inference_mode():
        gl_c, _ = CalciteV7StreamEngine(m_lut_gpu, use_cuda_graph=True).generate(xb_g[:, :24], max_new_bytes=16)
        gl_r, _ = CalciteV7StreamEngine(m_lut_ref, use_cuda_graph=False).generate(xb_g[:, :24], max_new_bytes=16)
    assert torch.equal(gl_c, gl_r)

    # 5. Clean B=2 multi-item parity + fallback to eager when ineligible (unbounded, HNet, p4d_dp_swa_gqa, FP64)
    m_b2 = _build_s_infer_smoke_model("v6", max_entries=16).to(dev)
    eng_b2 = CalciteV7StreamEngine(m_b2, use_cuda_graph=True)
    eng_b2_ref = CalciteV7StreamEngine(m_b2, use_cuda_graph=False)
    xb_2 = torch.cat((xb_g[:, :24], xb_g2[:, :24]), dim=0)
    _, st_b2 = eng_b2.prefill(xb_2[:, :16], return_all_logits=False)
    _, st_b2_r = eng_b2_ref.prefill(xb_2[:, :16], return_all_logits=False)
    lg_b2_s, st_b2 = eng_b2.step(xb_2[:, 16], st_b2)
    lg_b2_r, st_b2_r = eng_b2_ref.step(xb_2[:, 16], st_b2_r)
    assert lg_b2_s.shape == (2, m_b2.cfg.vocab_size)
    assert float((lg_b2_s - lg_b2_r).abs().max().item()) < 2e-5

    for bad_model in (
        _build_s_infer_smoke_model("v6", max_entries=None).to(dev),
        _build_s_infer_smoke_model("v6", max_entries=16).double().to(dev),
        CalciteV7LM(build_calcite_v7_probe4_config(use_byte_engram=True, tier_name="S1_5M", smoke=True)).to(dev).eval(),
        CalciteV7LM(build_calcite_v7_r4_config("r4_dp_swa48_ptrv6", "S1_5M", store_max_entries=16, smoke=True)).to(dev).eval(),
    ):
        eng_fb = CalciteV7StreamEngine(bad_model, use_cuda_graph=True)
        _, st_fb = eng_fb.prefill(xb_g[:, :12], return_all_logits=False)
        lg_fb, _ = eng_fb.step(xb_g[:, 12], st_fb)
        assert eng_fb._cg_runner is None and torch.isfinite(lg_fb).all()

    # 6. External eager step on CG-attached state followed by CG detach to a 2nd state must preserve exact parity
    m_ext = _build_s_infer_smoke_model("v6", max_entries=16).to(dev)
    eng_cg_ext = CalciteV7StreamEngine(m_ext, use_cuda_graph=True)
    eng_eag_ext = CalciteV7StreamEngine(m_ext, use_cuda_graph=False)
    seq1 = torch.tensor([[68, 35, 69, 35, 70, 71, 35, 72]], device=dev, dtype=torch.long)
    seq2 = torch.tensor([[72, 73, 74, 75, 76, 77, 78, 79]], device=dev, dtype=torch.long)
    s_ref = eng_eag_ext.init_state(1, dev, torch.float32)
    lg_ref = torch.empty(0, device=dev)
    for t in range(seq1.size(1)):
        lg_ref, s_ref = eng_eag_ext.step(seq1[:, t], s_ref)
    s1 = eng_cg_ext.init_state(1, dev, torch.float32)
    s2 = eng_cg_ext.init_state(1, dev, torch.float32)
    _, s1 = eng_cg_ext.step(seq1[:, 0], s1)
    _, s1 = eng_eag_ext.step(seq1[:, 1], s1)
    _, s2 = eng_cg_ext.step(seq2[:, 0], s2)
    lg_mix = torch.empty(0, device=dev)
    for t in range(2, seq1.size(1)):
        lg_mix, s1 = eng_eag_ext.step(seq1[:, t], s1)
    assert float((lg_ref - lg_mix).abs().max().item()) < 2e-5
