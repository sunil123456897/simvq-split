"""
Unit & Zero-Cheat Architectural Tests for `calcite_v5` (`tests/test_calcite_v5.py`).

Covers all Stage 1 invariants:
1. AST Zero-Cheat purity (zero `re`/`ast`/`calcite_v2`, zero `torch.compile`, zero legacy
   crystal/BIC references, zero `dict`/`set` literals inside `nn.Module` classes).
2. Exact Householder orthogonal norm preservation & column swap (`S_5` primitive check).
3. Joseph-form SPD precision matrix `P_t` symmetry & strict positive definiteness over 500 adversarial steps.
4. Pre-frozen UTF-8 router loading & `0.00%` mid-UTF8 cuts on ASCII + Cyrillic + CJK + 4-byte Emoji.
5. Gate-2 init-std bounds & 100% finite live trainable gradients at initialization.
6. Exact `CalciteV5StreamEngine` vs batch `forward()` parity (`< 2e-5`) and strict `O(1)` RAM on `B=1` and `B=2`.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import pytest
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calcite_v5 import (
    CalciteV5LM,
    CalciteV5StreamEngine,
    build_calcite_v5_tier_config,
    compute_v5_state_cache_kb,
)
from calcite_v5.unified_memory import _uhw_m_block_scan_jit, _uhw_p_and_dual_nograd_jit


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
FORBIDDEN_NAMES = ("VoronoiCrystalLayer", "ByteInductionCache")


def test_v5_zero_cheat_ast_purity():
    pkg_dir = ROOT_DIR / "calcite_v5"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) >= 6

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


def test_v5_householder_reflection_and_s5_swap_exact():
    torch.manual_seed(0)
    BH, D = 2, 8
    M0 = torch.randn(BH, D, D, dtype=torch.float32)

    # Swap direction k = (e_0 - e_1) / sqrt(2) with beta = 2, alpha = 1, w = 0 -> M_0 @ S_{(0 1)}
    k_vec = torch.zeros(1, BH, D, 1, dtype=torch.float32)
    k_vec[:, :, 0, 0] = 1.0 / (2.0**0.5)
    k_vec[:, :, 1, 0] = -1.0 / (2.0**0.5)

    q_blk = torch.zeros(1, BH, D, 1, dtype=torch.float32)
    v_blk = torch.zeros(1, BH, D, 1, dtype=torch.float32)
    b_blk = torch.full((1, BH, D, 1), 2.0, dtype=torch.float32)
    w_blk = torch.zeros(1, BH, D, 1, dtype=torch.float32)
    a_blk = torch.ones(1, BH, 1, D, dtype=torch.float32)

    _, M_swapped = _uhw_m_block_scan_jit(M0, q_blk, k_vec, k_vec, v_blk, b_blk, w_blk, a_blk)

    norm_diff = (M_swapped.norm(dim=(1, 2)) - M0.norm(dim=(1, 2))).abs().max().item()
    assert norm_diff < 1e-5, f"Householder failed norm preservation: {norm_diff}"
    assert (M_swapped[:, :, 0] - M0[:, :, 1]).abs().max().item() < 1e-5
    assert (M_swapped[:, :, 1] - M0[:, :, 0]).abs().max().item() < 1e-5
    assert (M_swapped[:, :, 2:] - M0[:, :, 2:]).abs().max().item() < 1e-5


def test_v5_joseph_form_spd_invariance():
    torch.manual_seed(42)
    M_len, BH, D = 500, 3, 16
    q_m = F.normalize(torch.randn(M_len, BH, D, 1), dim=2)
    k_m = F.normalize(torch.randn(M_len, BH, D, 1), dim=2)
    # Mix repeated correlated keys + burst writes + aggressive decays
    k_m[50:150] = k_m[50:51].expand(100, BH, D, 1)
    w_m = torch.rand(M_len, BH, D, 1)
    a_m = torch.rand(M_len, BH, 1, D) * 0.99 + 0.01

    inv_lam = 1.0 / 0.04
    eye_D = torch.eye(D, dtype=torch.float32).unsqueeze(0).expand(BH, D, D)
    P = eye_D * inv_lam
    u_q, u_k, kd = _uhw_p_and_dual_nograd_jit(q_m, k_m, w_m, a_m, inv_lam, True)
    assert torch.isfinite(u_q).all() and (u_q >= 0.0).all() and (u_q <= 1.5).all()
    assert torch.isfinite(u_k).all() and (u_k >= 0.0).all() and (u_k <= 1.5).all()
    assert torch.isfinite(kd).all()
    assert kd.norm(dim=2).max().item() <= 2.55

    # Step manually through the exact Joseph update to inspect P_t eigenvalues after 500 adversarial steps
    for m in range(M_len):
        km = k_m[m]
        pk_w = torch.bmm(P, km)
        quad_w = (km * pk_w).sum(dim=1, keepdim=True)
        w_bar = w_m[m].mean(dim=1, keepdim=True)
        s_g = torch.sigmoid(14.0 * (w_bar - 0.35))
        nu = 0.90 * s_g * s_g
        quad = quad_w.clamp(min=1e-5)
        s_den = 1.0 + nu * quad
        g_vec = (nu / s_den) * pk_w
        r_vec = (torch.sqrt(nu) / s_den) * pk_w
        A = eye_D - torch.bmm(g_vec, km.transpose(1, 2))
        P_mid = torch.bmm(torch.bmm(A, P), A.transpose(1, 2)) + torch.bmm(r_vec, r_vec.transpose(1, 2))
        a_bar = a_m[m].mean(dim=-1, keepdim=True)
        rho = ((1.0 - a_bar) * 0.05).clamp(0.0, 0.02)
        P = (1.0 - rho) * P_mid + rho * (eye_D * inv_lam)
        P = 0.5 * (P + P.transpose(1, 2))

    sym_err = (P - P.transpose(1, 2)).abs().max().item()
    min_eig = torch.linalg.eigvalsh(P).min().item()
    assert sym_err < 1e-5, f"P_t asymmetry: {sym_err}"
    assert min_eig > 0.0, f"P_t lost positive definiteness: min_eig={min_eig}"


def test_v5_utf8_zero_mid_cuts_and_frozen_router():
    router_p = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    if not router_p.is_file():
        pytest.skip("frozen_utf8_router.pt not present")
    cfg = build_calcite_v5_tier_config("S1_5M", smoke=True)
    model = CalciteV5LM(cfg).eval()
    router_sd = torch.load(router_p, map_location="cpu", weights_only=True)
    model.byte_chunker.load_frozen_router(router_sd)
    assert model.byte_chunker.router_locked is True

    text = "Calcite v5 UTF-8 test: Привет, мир! 東京 🚀🌌🧪 2026 ∑∏∫ " * 3
    ids = [b + 3 for b in text.encode("utf-8")[:160]]
    xb = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode():
        _, _, ctx = model.byte_chunker.encode_to_chunks(model.tok_emb(xb), xb)
        raw_b = (xb - 3).clamp(min=0)
        is_cont = (xb >= 3) & ((raw_b & 0xC0) == 0x80)
        mid_cuts = int((ctx.b_mask & is_cont).sum().item())
    assert mid_cuts == 0, f"Mid-UTF8 splits detected: {mid_cuts}"


def test_v5_gate2_init_std_and_100pct_live_grads():
    torch.manual_seed(2026)
    cfg = build_calcite_v5_tier_config("S1_5M", smoke=True)
    model = CalciteV5LM(cfg)
    router_p = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    if router_p.is_file():
        model.byte_chunker.load_frozen_router(torch.load(router_p, map_location="cpu", weights_only=True))
    else:
        model.byte_chunker.lock_router(True)

    model.train()
    stds: dict[str, float] = {}
    hooks = []
    targets = [
        ("swa_last", model.swa_blocks[-1]),
        ("uhw_0", model.uhw_layers[0]),
        ("uhw_1", model.uhw_layers[-1]),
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
        sp = model.get_sparsity_loss()
        loss = ce + 0.35 * sp
        assert torch.isfinite(loss)
        loss.backward()
    finally:
        for h in hooks:
            h.remove()

    for k, v in stds.items():
        assert 0.01 < v <= 1.5, f"Out-of-bounds init std in `{k}`: {v}"

    missing = []
    nonfinite = []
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


@pytest.mark.parametrize("batch_size", [1, 2])
def test_v5_stream_vs_forward_exact_parity_and_o1_ram(batch_size: int):
    torch.manual_seed(101)
    cfg = build_calcite_v5_tier_config("S1_5M", smoke=True, use_semantic_store=False)
    cfg.use_fast_kernels = False
    model = CalciteV5LM(cfg).eval()
    router_p = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    if router_p.is_file():
        model.byte_chunker.load_frozen_router(torch.load(router_p, map_location="cpu", weights_only=True))
    else:
        model.byte_chunker.lock_router(True)

    with torch.no_grad():
        for u in model.uhw_layers:
            torch.nn.init.normal_(u.conv_q.weight, std=0.2)
            torch.nn.init.normal_(u.conv_q.bias, std=0.05)
            torch.nn.init.normal_(u.conv_k.weight, std=0.2)
            torch.nn.init.normal_(u.conv_k.bias, std=0.05)

    # Multi-byte UTF-8 sequence so batch=2 exercises unsynced chunk boundaries
    s1 = "Calcite v5 streaming parity test: Привет! 東京 🚀 2026 [key: 7X9K] " * 2
    s2 = "Different UTF-8 byte cadence: 漢字 🚀 alpha beta gamma delta " * 2
    enc1 = [b + 3 for b in s1.encode("utf-8")[:64]]
    enc2 = [b + 3 for b in s2.encode("utf-8")[:64]]
    xb = torch.tensor([enc1] if batch_size == 1 else [enc1, enc2], dtype=torch.long)

    with torch.inference_mode():
        lg_batch = model(xb)
        eng = CalciteV5StreamEngine(model)
        lg_stream, st = eng.prefill(xb, return_all_logits=True)

    max_err = float((lg_batch.float() - lg_stream.float()).abs().max().item())
    assert max_err < 2e-5, f"Stream vs forward parity exceeded 2e-5 (B={batch_size}): {max_err:.3e}"

    mem_before = st.memory_bytes()
    _, st_after = eng.generate(xb[:, :16], max_new_bytes=64, temperature=0.0, eos_token_id=None)
    # Verify O(1) memory stability across further streaming steps from st
    tok_tail = xb[:, -1]
    for _ in range(32):
        _, st = eng.step(tok_tail, st)
    mem_after = st.memory_bytes()
    assert mem_before == mem_after, f"Stream RAM grew: {mem_before} -> {mem_after}"
    assert mem_after == st_after.memory_bytes()
    if batch_size == 1:
        cfg_kb = compute_v5_state_cache_kb(
            cfg,
            32768,
            dtype_bytes=model.tok_emb.weight.element_size(),
            int_bytes=8,
        )
        assert abs(mem_after / 1024.0 - cfg_kb) < 0.05, (
            f"compute_v5_state_cache_kb ({cfg_kb:.2f}) drifted from live RAM ({mem_after/1024.0:.2f})"
        )


@pytest.mark.parametrize("head_dim", [16, 32])
def test_v5_triton_vs_reference_fwd_bwd_parity(head_dim: int):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton UHW scan parity test")

    from calcite_v5.uhw_triton import is_uhw_triton_available, uhw_matrix_scan_triton, uhw_p_dual_triton
    from calcite_v5.unified_memory import _CheckpointedUHWMatrixScanFn

    dev = torch.device("cuda")
    if not is_uhw_triton_available(dev, head_dim):
        pytest.skip("Triton UHW backend unavailable")

    torch.manual_seed(2026 + head_dim)
    M_len, BH, D = 73, 10, head_dim
    q0 = F.normalize(torch.randn(M_len, BH, D, 1, device=dev, dtype=torch.float32), dim=2)
    k0 = F.normalize(torch.randn(M_len, BH, D, 1, device=dev, dtype=torch.float32), dim=2)
    v0 = torch.randn(M_len, BH, D, 1, device=dev, dtype=torch.float32) * 1.5
    b0 = 2.0 * torch.sigmoid(torch.randn(M_len, BH, D, 1, device=dev, dtype=torch.float32))
    w0 = torch.sigmoid(torch.randn(M_len, BH, D, 1, device=dev, dtype=torch.float32))
    a0 = torch.sigmoid(1.5 + torch.randn(M_len, BH, 1, D, device=dev, dtype=torch.float32))

    # 1. Precision + dual key parity
    u_q_ref, u_k_ref, kd_ref = _uhw_p_and_dual_nograd_jit(q0, k0, w0, a0, 25.0, True)
    u_q_tri, u_k_tri, kd_tri = uhw_p_dual_triton(q0, k0, w0, a0, 25.0, True)
    assert float((u_q_ref - u_q_tri).abs().max().item()) < 5e-5
    assert float((u_k_ref - u_k_tri).abs().max().item()) < 5e-5
    assert float((kd_ref - kd_tri).abs().max().item()) < 5e-5

    # 2. Forward + Backward parity over ALL 6 inputs (`Bc=16` multi-block, `M_len % Bc != 0`)
    def _run_scan(use_triton: bool):
        q = q0.clone().detach().requires_grad_(True)
        k = k0.clone().detach().requires_grad_(True)
        v = v0.clone().detach().requires_grad_(True)
        b = b0.clone().detach().requires_grad_(True)
        w = w0.clone().detach().requires_grad_(True)
        a = a0.clone().detach().requires_grad_(True)
        if use_triton:
            out = uhw_matrix_scan_triton(q, k, kd_tri.detach(), v, b, w, a, Bc=16)
        else:
            out = _CheckpointedUHWMatrixScanFn.apply(q, k, kd_ref.detach(), v, b, w, a, 16)
        loss = (out * torch.sin(torch.arange(out.numel(), device=dev, dtype=torch.float32).view_as(out))).sum()
        loss.backward()
        return out.detach(), (q.grad, k.grad, v.grad, b.grad, w.grad, a.grad)

    out_ref, grads_ref = _run_scan(False)
    out_tri, grads_tri = _run_scan(True)
    assert float((out_ref - out_tri).abs().max().item()) < 5e-5

    for nm, gr, gt in zip(("dq", "dk", "dv", "db", "dw", "da"), grads_ref, grads_tri):
        max_abs = float((gr - gt).abs().max().item())
        rel_l2 = float((gr - gt).norm().item() / (gr.norm().item() + 1e-6))
        assert max_abs < 2e-4, f"Triton `{nm}` max_abs={max_abs:.3e}"
        assert rel_l2 < 1e-3, f"Triton `{nm}` rel_l2={rel_l2:.3e}"

    # Verify M_0 = 0 live STE write-key grad at m=0 (`dk[0]` strictly non-zero!)
    q_s = F.normalize(torch.randn(2, 4, D, 1, device=dev), dim=2).requires_grad_(True)
    k_s = F.normalize(torch.randn(2, 4, D, 1, device=dev), dim=2).requires_grad_(True)
    v_s = torch.randn(2, 4, D, 1, device=dev).requires_grad_(True)
    b_s = torch.ones(2, 4, D, 1, device=dev, requires_grad=True)
    w_s = torch.ones(2, 4, D, 1, device=dev, requires_grad=True) * 0.6
    a_s = torch.ones(2, 4, 1, D, device=dev, requires_grad=True) * 0.9
    kd_s = F.normalize(torch.randn(2, 4, D, 1, device=dev), dim=2)
    out_s = uhw_matrix_scan_triton(q_s, k_s, kd_s, v_s, b_s, w_s, a_s, Bc=16)
    (out_s[1].pow(2).sum()).backward()
    assert float(k_s.grad[0].abs().max().item()) > 1e-3, "Expected live STE write-key grad at m=0!"

    # 3. Full CalciteV5LM CUDA Triton stream == forward (< 2e-5) parity check
    if head_dim == 32:
        torch.manual_seed(77)
        cfg = build_calcite_v5_tier_config("S1_5M", smoke=True)
        cfg.mem_dim = 32
        cfg.mem_heads = 2
        cfg.d_model = 128
        model_fast = CalciteV5LM(cfg).to(dev).eval()
        xb = torch.randint(3, 64, (2, 72), device=dev)
        with torch.inference_mode():
            lg_tri = model_fast(xb).float()
            model_fast.set_fast_kernels(False)
            lg_ref = model_fast(xb).float()
            model_fast.set_fast_kernels(True)
            eng = CalciteV5StreamEngine(model_fast)
            lg_stm, _ = eng.prefill(xb, return_all_logits=True)
        assert float((lg_tri - lg_ref).abs().max().item()) < 2e-5
        assert float((lg_tri - lg_stm.float()).abs().max().item()) < 2e-5


def test_v5_uhw_norm_bounded_l2048():
    torch.manual_seed(999)
    M_len, BH, D = 512, 4, 32
    q_m = F.normalize(torch.randn(M_len, BH, D, 1, dtype=torch.float32), dim=2)
    k_m = F.normalize(torch.randn(M_len, BH, D, 1, dtype=torch.float32), dim=2)
    v_m = torch.randn(M_len, BH, D, 1, dtype=torch.float32) * 4.0
    b_m = torch.rand(M_len, BH, D, 1, dtype=torch.float32) * 2.0
    w_m = torch.full((M_len, BH, D, 1), 0.85, dtype=torch.float32)
    a_m = torch.full((M_len, BH, 1, D), 0.999, dtype=torch.float32)

    _, _, kd_m = _uhw_p_and_dual_nograd_jit(q_m, k_m, w_m, a_m, 25.0, True)
    M0 = torch.zeros(BH, D, D, dtype=torch.float32)
    _, M_end = _uhw_m_block_scan_jit(M0, q_m, k_m, kd_m, v_m, b_m, w_m, a_m)
    fro_max = float(M_end.norm(dim=(1, 2)).max().item())
    assert torch.isfinite(M_end).all()
    assert fro_max < 60.0, f"UHW matrix norm exploded: M_fro_max={fro_max:.2f}"


def test_v5_semantic_store_strict_causality():
    torch.manual_seed(303)
    cfg = build_calcite_v5_tier_config("S1_5M", smoke=True, use_semantic_store=True)
    cfg.use_fast_kernels = False
    model = CalciteV5LM(cfg).eval()
    router_p = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    if router_p.is_file():
        model.byte_chunker.load_frozen_router(torch.load(router_p, map_location="cpu", weights_only=True))
    else:
        model.byte_chunker.lock_router(True)

    assert model.semantic_store is not None

    xb1 = torch.randint(3, cfg.vocab_size, (2, 96))
    xb2 = xb1.clone()
    xb2[:, 48:] = torch.randint(3, cfg.vocab_size, (2, 48))
    with torch.inference_mode():
        lg1 = model(xb1).float()
        lg2 = model(xb2).float()
        d32 = (lg1[:, :48] - lg2[:, :48]).abs()
        diff32_max = float(d32.max().item())
        diff32_mean = float(d32.mean().item())
        m64 = model.double()
        diff64 = float((m64(xb1)[:, :48] - m64(xb2)[:, :48]).abs().max().item())
    assert diff32_mean < 2e-7, f"Semantic store FP32 mean leakage: {diff32_mean:.3e}"
    assert diff32_max < 2e-6, f"Semantic store FP32 max leakage (>4 ULP): {diff32_max:.3e}"
    assert diff64 < 1e-6, f"Semantic store leaked future bytes in FP64: {diff64:.3e}"


@pytest.mark.parametrize("max_entries", [None, 8])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_v5_semantic_store_stream_parity_unbounded_and_ring(batch_size: int, max_entries: int | None):
    torch.manual_seed(404)
    cfg = build_calcite_v5_tier_config(
        "S1_5M", smoke=True, use_semantic_store=True, store_max_entries=max_entries
    )
    cfg.store_write_thr_win = 10
    cfg.store_write_rank_k = 5
    cfg.use_fast_kernels = False
    model = CalciteV5LM(cfg).eval()
    router_p = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    if router_p.is_file():
        model.byte_chunker.load_frozen_router(torch.load(router_p, map_location="cpu", weights_only=True))
    else:
        model.byte_chunker.lock_router(True)

    # Randomize conv_q/k taps & null_bias low so 256 bytes exercise retrieval + eviction
    with torch.no_grad():
        for u in model.uhw_layers:
            torch.nn.init.normal_(u.conv_q.weight, std=0.2)
            torch.nn.init.normal_(u.conv_q.bias, std=0.05)
            torch.nn.init.normal_(u.conv_k.weight, std=0.2)
            torch.nn.init.normal_(u.conv_k.bias, std=0.05)
        assert model.semantic_store is not None
        model.semantic_store.null_bias.fill_(0.0)
        model.semantic_store.miss_fc2.weight.normal_(std=0.15)

    s1 = "Calcite v5 Semantic Store test: Привет мир! Tokyo 東京 2026 [Vault Orion -> 76NT9F6M]. " * 4
    s2 = "Unsynced stream item two: 漢字 🚀 alpha beta gamma Sector Vega cipher #9Z4Q2L8P! " * 4
    enc1 = [b + 3 for b in s1.encode("utf-8")[:256]]
    enc2 = [b + 3 for b in s2.encode("utf-8")[:256]]
    xb = torch.tensor([enc1] if batch_size == 1 else [enc1, enc2], dtype=torch.long)

    with torch.inference_mode():
        lg_batch = model(xb).float()
        eng = CalciteV5StreamEngine(model)
        lg_stream, st = eng.prefill(xb, return_all_logits=True)
        max_err = float((lg_batch - lg_stream.float()).abs().max().item())

        # Verify split prefill(128) + step(128)
        st_split = eng.init_state(batch_size=batch_size, device=xb.device, dtype=model.tok_emb.weight.dtype)
        outs_sp = []
        lg_p1, st_split = eng.prefill(xb[:, :128], state=st_split, return_all_logits=True)
        outs_sp.append(lg_p1)
        for t in range(128, 256):
            lt, st_split = eng.step(xb[:, t], st_split)
            outs_sp.append(lt.unsqueeze(1))
        lg_sp = torch.cat(outs_sp, dim=1).float()
        split_err = float((lg_batch - lg_sp).abs().max().item())

    assert max_err < 2e-5, f"Semantic store parity failed (B={batch_size}, cap={max_entries}): {max_err:.3e}"
    assert split_err < 2e-5, f"Semantic store split parity failed (B={batch_size}, cap={max_entries}): {split_err:.3e}"

    if batch_size == 1:
        assert st.store_state is not None
        assert st.store_state.total_writes >= 10, f"Expected >=10 writes to exercise ring, got {st.store_state.total_writes}"

    if max_entries is not None:
        xb_1k = torch.cat([xb[:, :256]] * 4, dim=1)
        with torch.inference_mode():
            _, st_128 = eng.prefill(xb_1k[:, :128])
            _, st_1024 = eng.prefill(xb_1k)
        assert st_128.memory_bytes() == st_1024.memory_bytes(), (
            f"Ring O(1) RAM grew from L=128 to L=1024: {st_128.memory_bytes()} -> {st_1024.memory_bytes()}"
        )
        cfg_kb = compute_v5_state_cache_kb(
            cfg,
            32768,
            dtype_bytes=model.tok_emb.weight.element_size(),
            int_bytes=8,
        )
        assert abs(st_1024.memory_bytes() / 1024.0 - cfg_kb) < 0.05


def test_v5_semantic_store_memory_budget_vs_rope_32k():
    cfg = build_calcite_v5_tier_config("S1_5M", use_semantic_store=True, store_max_entries=None)
    cfg_ring = build_calcite_v5_tier_config("S1_5M", use_semantic_store=True, store_max_entries=1024)
    # RoPE 5M L=32768 BF16 KV cache reference from Stage 0 / compute_rope_cache_kb:
    # 6 layers * 2 (K,V) * 256 * 32768 * 2 B = 196,608 KB
    rope_32k_kb = 196608.0
    v5_32k_unbounded_kb = compute_v5_state_cache_kb(cfg, seq_len=32768, dtype_bytes=2, write_rate=0.05)
    v5_32k_ring_kb = compute_v5_state_cache_kb(cfg_ring, seq_len=32768, dtype_bytes=2)
    assert v5_32k_unbounded_kb <= rope_32k_kb / 15.0, (
        f"Unbounded store too large: {v5_32k_unbounded_kb:.2f} KB vs {rope_32k_kb:.2f} KB"
    )
    assert v5_32k_unbounded_kb <= rope_32k_kb / 100.0
    assert v5_32k_ring_kb <= rope_32k_kb / 500.0


@pytest.mark.parametrize("max_entries", [None, 8])
def test_v5_semantic_store_fp64_b2_parity(max_entries: int | None):
    torch.manual_seed(707)
    cfg = build_calcite_v5_tier_config(
        "S1_5M", smoke=True, use_semantic_store=True, store_max_entries=max_entries
    )
    cfg.store_write_thr_win = 10
    cfg.store_write_rank_k = 5
    cfg.use_fast_kernels = False
    model = CalciteV5LM(cfg).double().eval()
    model.byte_chunker.lock_router(True)

    with torch.no_grad():
        for u in model.uhw_layers:
            torch.nn.init.normal_(u.conv_q.weight, std=0.2)
            torch.nn.init.normal_(u.conv_k.weight, std=0.2)
        assert model.semantic_store is not None
        model.semantic_store.null_bias.fill_(0.0)
        model.semantic_store.miss_fc2.weight.normal_(std=0.15)

    s1 = "FP64 Semantic Store audit: Привет мир! Tokyo 東京 2026 [Vault Orion -> 76NT9F6M]. " * 2
    s2 = "FP64 Unsynced item two: 漢字 🚀 Sector Vega cipher #9Z4Q2L8P! " * 2
    xb = torch.tensor(
        [[b + 3 for b in s1.encode("utf-8")[:128]], [b + 3 for b in s2.encode("utf-8")[:128]]],
        dtype=torch.long,
    )

    with torch.inference_mode():
        lg_batch = model(xb)
        eng = CalciteV5StreamEngine(model)
        lg_full, _ = eng.prefill(xb, return_all_logits=True)
        st_sp = eng.init_state(batch_size=2, device=xb.device, dtype=torch.float64)
        outs_sp = [eng.prefill(xb[:, :64], state=st_sp, return_all_logits=True)[0]]
        for t in range(64, 128):
            lt, st_sp = eng.step(xb[:, t], st_sp)
            outs_sp.append(lt.unsqueeze(1))
        lg_split = torch.cat(outs_sp, dim=1)

    err_full = float((lg_batch - lg_full).abs().max().item())
    err_split = float((lg_batch - lg_split).abs().max().item())
    assert err_full < 5e-6, f"FP64 B=2 full parity exceeded 5e-6 (cap={max_entries}): {err_full:.3e}"
    assert err_split < 5e-6, f"FP64 B=2 split parity exceeded 5e-6 (cap={max_entries}): {err_split:.3e}"


@pytest.mark.parametrize("max_entries", [None, 8])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_v5_vectorized_prefill_matches_step_by_step(batch_size: int, max_entries: int | None):
    torch.manual_seed(808)
    cfg = build_calcite_v5_tier_config(
        "S1_5M", smoke=True, use_semantic_store=True, store_max_entries=max_entries
    )
    cfg.store_write_thr_win = 10
    cfg.store_write_rank_k = 5
    cfg.use_fast_kernels = False
    model = CalciteV5LM(cfg).eval()
    router_p = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    if router_p.is_file():
        model.byte_chunker.load_frozen_router(torch.load(router_p, map_location="cpu", weights_only=True))
    else:
        model.byte_chunker.lock_router(True)

    with torch.no_grad():
        for u in model.uhw_layers:
            torch.nn.init.normal_(u.conv_q.weight, std=0.2)
            torch.nn.init.normal_(u.conv_q.bias, std=0.05)
            torch.nn.init.normal_(u.conv_k.weight, std=0.2)
            torch.nn.init.normal_(u.conv_k.bias, std=0.05)
        assert model.semantic_store is not None
        model.semantic_store.null_bias.fill_(0.0)
        model.semantic_store.miss_fc2.weight.normal_(std=0.15)

    s1 = "Vectorized prefill vs byte-step parity test: Привет мир! 東京 Orion -> 76NT9F6M! " * 3
    s2 = "Different length & ring wrap UTF-8 cadence: 漢字 🚀 Sector Vega cipher #9Z4Q2L8P! " * 3
    enc1 = [b + 3 for b in s1.encode("utf-8")[:144]]
    enc2 = [b + 3 for b in s2.encode("utf-8")[:144]]
    xb_full = torch.tensor([enc1] if batch_size == 1 else [enc1, enc2], dtype=torch.long)
    xb_pre, xb_tail = xb_full[:, :128], xb_full[:, 128:]

    with torch.inference_mode():
        lg_batch = model(xb_full).float()
        eng = CalciteV5StreamEngine(model)

        # Path 1: pure step-by-step from empty state over all 144 bytes
        st_ref = eng.init_state(batch_size=batch_size, device=xb_full.device, dtype=torch.float32)
        ref_logits = []
        for t in range(144):
            lt, st_ref = eng.step(xb_full[:, t], st_ref)
            ref_logits.append(lt.unsqueeze(1))
        lg_ref = torch.cat(ref_logits, dim=1).float()

        # Path 2: vectorized prefill(128, return_all_logits=True) + step(16)
        lg_pre_all, st_vec1 = eng.prefill(xb_pre, return_all_logits=True)
        vec1_tail = []
        for t in range(16):
            lt, st_vec1 = eng.step(xb_tail[:, t], st_vec1)
            vec1_tail.append(lt.unsqueeze(1))
        lg_vec1 = torch.cat([lg_pre_all] + vec1_tail, dim=1).float()

        # Path 3: vectorized prefill(128, return_all_logits=False) + step(16)
        lg_pre_last, st_vec2 = eng.prefill(xb_pre, return_all_logits=False)
        vec2_tail = []
        for t in range(16):
            lt, st_vec2 = eng.step(xb_tail[:, t], st_vec2)
            vec2_tail.append(lt.unsqueeze(1))
        lg_vec2_tail = torch.cat(vec2_tail, dim=1).float()

    assert float((lg_vec1 - lg_ref).abs().max().item()) < 2e-5
    assert float((lg_vec1 - lg_batch).abs().max().item()) < 2e-5
    assert float((lg_pre_last.float() - lg_ref[:, 127]).abs().max().item()) < 2e-5
    assert float((lg_vec2_tail - lg_ref[:, 128:]).abs().max().item()) < 2e-5


def test_v5_4_probe2b_disjoint_templates_cross_query_zero_overlap():
    from scripts.phase_q.run_phase_q_stage2_semantic_store import verify_disjoint_paraphrase_data

    audit = verify_disjoint_paraphrase_data()
    assert audit["cross_prefix_overlaps_4b_7b"] == 0
    assert audit["train_vs_eval_query_4b_overlaps"] == 0
    assert audit["disjoint_entities_ok"] is True
    assert audit["disjoint_templates_ok"] is True



def test_v6_denseptr_trunk_isolation_and_adamw_routing():
    from scripts.muon_opt import MuonAdamWHybrid

    torch.manual_seed(601)
    cfg = build_calcite_v5_tier_config("S1_5M", smoke=True, use_semantic_store=True)
    cfg.use_fast_kernels = False
    model = CalciteV5LM(cfg).train()
    model.byte_chunker.lock_router(True)

    opt = MuonAdamWHybrid(model, device="cpu", woodbury_lr_mult=1.0)
    muon_ids = {id(p) for p in (opt.muon_group["params"] if opt.muon_group is not None else [])}
    store_in_muon = [nm for nm, p in model.named_parameters() if nm.startswith("semantic_store.") and id(p) in muon_ids]
    assert not store_in_muon, f"Store weights routed to 6x Muon: {store_in_muon}"

    model.zero_grad(set_to_none=True)
    xb = torch.randint(3, cfg.vocab_size, (2, 192))
    yb = torch.randint(3, cfg.vocab_size, (2, 192))
    lg = model(xb)
    loss = F.cross_entropy(lg.reshape(-1, cfg.vocab_size), yb.reshape(-1)) + model.get_sparsity_loss()
    loss.backward()
    for nm, p in model.named_parameters():
        if p.requires_grad and nm.startswith("semantic_store."):
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Invalid grad on `{nm}`"
            assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad on `{nm}`"

    model.zero_grad(set_to_none=True)
    e_tok = model.tok_emb(xb)
    z_in, h_lex, ctx = model.byte_chunker.encode_to_chunks(e_tok, xb)
    h = z_in
    for swa_i, blk in enumerate(model.swa_blocks):
        h = blk(h)
        mem_i = model._mem_at_swa[swa_i]
        if mem_i >= 0:
            h = h + model.uhw_layers[mem_i](model.uhw_norms[mem_i](h), h_lex=h_lex)
            h = h + model.mem_mlps[mem_i](model.mem_mlp_norms[mem_i](h))
    u_w = torch.stack([u.last_write_surprise.mean(dim=-1) for u in model.uhw_layers], dim=-1)
    u_q = torch.stack([u.last_query_surprise.mean(dim=-1) for u in model.uhw_layers], dim=-1)
    assert model.semantic_store is not None
    store_ctx = model.semantic_store.build_batch_store(h, u_w, u_q, ctx)
    dec_pre = model.byte_chunker.decode_pre_mlp(h, ctx)
    mem_res, cp, c_hit, g_copy = model.semantic_store.read_batch(dec_pre, store_ctx, ctx, u_q, model.tok_emb.weight)
    assert float(mem_res.abs().max().item()) == 0.0, "Expected strictly zero mem_res in v3!"
    assert cp is not None and g_copy is not None
    (cp.pow(2).sum() + c_hit.pow(2).sum() + g_copy.pow(2).sum() + model.get_sparsity_loss()).backward()
    trunk_grads = [
        float(p.grad.abs().max().item())
        for nm, p in model.named_parameters()
        if p.requires_grad and not nm.startswith("semantic_store.") and p.grad is not None
    ]
    assert not trunk_grads or max(trunk_grads) == 0.0, f"Store->Trunk grad leak: {max(trunk_grads)}"

    # Verify compute_miss_logits outputs bounded logits <= 8.0 and sends ZERO grad to store retrieval/gates or trunk
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.semantic_store.miss_fc2.weight.normal_(std=0.2)
    z_in2, h_lex2, ctx2 = model.byte_chunker.encode_to_chunks(model.tok_emb(xb), xb)
    h2 = z_in2
    for swa_i, blk in enumerate(model.swa_blocks):
        h2 = blk(h2)
        mem_i = model._mem_at_swa[swa_i]
        if mem_i >= 0:
            h2 = h2 + model.uhw_layers[mem_i](model.uhw_norms[mem_i](h2), h_lex=h_lex2)
            h2 = h2 + model.mem_mlps[mem_i](model.mem_mlp_norms[mem_i](h2))
    u_w2 = torch.stack([u.last_write_surprise.mean(dim=-1) for u in model.uhw_layers], dim=-1)
    u_q2 = torch.stack([u.last_query_surprise.mean(dim=-1) for u in model.uhw_layers], dim=-1)
    sctx2 = model.semantic_store.build_batch_store(h2, u_w2, u_q2, ctx2)
    dec_pre2 = model.byte_chunker.decode_pre_mlp(h2, ctx2)
    mem_res2, cp2, ch2, gc2 = model.semantic_store.read_batch(dec_pre2, sctx2, ctx2, u_q2, model.tok_emb.weight)
    assert float(mem_res2.abs().max().item()) == 0.0
    ml = model.semantic_store.compute_miss_logits(dec_pre2, ch2, gc2)
    ml_max = float(ml.abs().max().item())
    assert 0.0 < ml_max <= 8.0 + 1e-6, f"Expected 0 < |miss_logits| <= 8.0, got {ml_max}"
    ml.pow(2).sum().backward()
    miss_prefixes = ("semantic_store.miss_norm.", "semantic_store.miss_fc1.", "semantic_store.miss_fc2.")
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if nm.startswith(miss_prefixes):
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert float(p.grad.abs().max().item()) > 0.0, f"Expected live grad on `{nm}` from miss_logits"
        elif p.grad is not None:
            gmax = float(p.grad.abs().max().item())
            assert gmax == 0.0, f"compute_miss_logits leaked grad to `{nm}`: {gmax}"


def test_v6_denseptr_surprise_gated_eviction_and_exact_parity():
    from calcite_v5.semantic_store import (
        SurpriseGatedSemanticStore,
        _compute_final_eviction_slots_b1_jit,
        _compute_surprise_eviction_lifetime_jit,
    )

    B, M, cap = 2, 16, 4
    u_score = torch.linspace(0.1, 0.25, M, dtype=torch.float64).unsqueeze(0).repeat(B, 1)
    u_score[:, 1] = 0.95
    u_score[:, 5] = 0.88
    valid = torch.ones((B, M), dtype=torch.bool)
    evict_at = _compute_surprise_eviction_lifetime_jit(u_score, valid, cap)
    assert int(evict_at[0, 1].item()) == M + 1 and int(evict_at[0, 5].item()) == M + 1
    assert int((evict_at[0] > (M - 1)).sum().item()) == cap

    slot_m, n_fill = _compute_final_eviction_slots_b1_jit(u_score[0], valid[0], cap)
    assert n_fill == cap and 1 in slot_m.tolist() and 5 in slot_m.tolist()

    ss = SurpriseGatedSemanticStore(d_model=64, max_entries=cap).double().eval()
    st = ss.init_stream_state(1, torch.device("cpu"), torch.float64)
    torch.manual_seed(602)
    for m in range(M):
        for t in range(4):
            ss.push_byte_step(torch.tensor([10 + (m * 4 + t) % 200]), torch.randn(1, 64, dtype=torch.float64), st)
        uw_m = torch.full((1, 2), float(u_score[0, m].item()), dtype=torch.float64)
        ss.write_chunk_step(torch.randn(1, 64, dtype=torch.float64), uw_m, torch.zeros((1, 2), dtype=torch.float64), m, m * 4, st)
    assert st.n_fill == cap and st.total_writes == M


def test_v6_denseptr_length_invariant_null_sink():
    from calcite_v5.semantic_store import SurpriseGatedSemanticStore

    ss = SurpriseGatedSemanticStore(d_model=64).double().eval()
    st = ss.init_stream_state(1, torch.device("cpu"), torch.float64)
    dec_pre_t = torch.randn(1, 64, dtype=torch.float64)
    mem0, cp0, ch0, gc0 = ss.read_byte_step(dec_pre_t, 5, 30, st, torch.empty(1))
    assert float(mem0.abs().max().item()) == 0.0 and float(cp0.abs().max().item()) == 0.0
    assert float(ch0.item()) == 0.0 and float(gc0.item()) == 0.0

    st_8 = ss.init_stream_state(1, torch.device("cpu"), torch.float64)
    st_256 = ss.init_stream_state(1, torch.device("cpu"), torch.float64)
    torch.manual_seed(603)
    h_bank = [torch.randn(1, 64, dtype=torch.float64) for _ in range(8)]
    tok_bank = [torch.tensor([40 + i]) for i in range(8)]
    with torch.no_grad():
        for m in range(256):
            hb = h_bank[m % 8]
            tk = tok_bank[m % 8]
            if m < 8:
                ss.push_byte_step(tk, hb, st_8)
                ss.write_chunk_step(hb, torch.full((1, 2), 0.5, dtype=torch.float64), torch.full((1, 2), 0.5, dtype=torch.float64), m, m * 4, st_8)
            ss.push_byte_step(tk, hb, st_256)
            ss.write_chunk_step(hb, torch.full((1, 2), 0.5, dtype=torch.float64), torch.full((1, 2), 0.5, dtype=torch.float64), m, m * 4, st_256)
        _, _, ch_8, _ = ss.read_byte_step(dec_pre_t, 260, 2000, st_8, torch.empty(1))
        _, _, ch_256, _ = ss.read_byte_step(dec_pre_t, 260, 2000, st_256, torch.empty(1))
    assert abs(float(ch_256.item()) - float(ch_8.item())) < 0.05, f"ch_8={ch_8.item():.4f}, ch_256={ch_256.item():.4f}"


def test_v6_denseptr_match_gated_recency_and_cont_fuse():
    from calcite_v5.semantic_store import SurpriseGatedSemanticStore

    ss = SurpriseGatedSemanticStore(d_model=64).double().eval()
    # Unmatched cos=0.0 or depressed b_slot=-3.0 suppresses recency hijack
    assert float(torch.sigmoid(torch.tensor(14.0 * (0.0 - 0.22))).item()) < 0.05
    assert float(torch.sigmoid(torch.tensor(2.0 * (-3.0))).item()) < 0.005
    # Continuation match strictly increases target probability in fuse_logits
    lm = torch.zeros(1, 1, 259, dtype=torch.float64)
    cp = torch.zeros(1, 1, 259, dtype=torch.float64)
    cp[0, 0, 70] = 0.9
    cp[0, 0, 71] = 0.1
    fused = ss.fuse_logits(lm, cp, torch.ones(1, 1, 1, dtype=torch.float64), torch.full((1, 1, 1), 0.8, dtype=torch.float64))
    probs = torch.softmax(fused, dim=-1)
    assert abs(float(probs.sum().item()) - 1.0) < 1e-9
    assert float(probs[0, 0, 70].item()) > 0.70 and float(probs[0, 0, 71].item()) > float(probs[0, 0, 10].item())


def test_v6_denseptr_ram_budget_32k_and_o1_ring1024():
    cfg = build_calcite_v5_tier_config("S1_5M", use_semantic_store=True, store_max_entries=None)
    cfg_ring = build_calcite_v5_tier_config("S1_5M", use_semantic_store=True, store_max_entries=1024)
    rope_32k_kb = 196608.0
    unbounded_kb = compute_v5_state_cache_kb(cfg, seq_len=32768, dtype_bytes=2)
    ring_kb = compute_v5_state_cache_kb(cfg_ring, seq_len=32768, dtype_bytes=2)
    assert unbounded_kb <= rope_32k_kb / 15.0, f"Unbounded 32K DensePtr bank too large: {unbounded_kb:.2f} KB"
    assert unbounded_kb <= rope_32k_kb / 80.0, f"Expected >= 80x < RoPE, got {unbounded_kb:.2f} KB"
    assert ring_kb <= rope_32k_kb / 400.0, f"Ring 1024 DensePtr bank too large: {ring_kb:.2f} KB"


def test_v6_denseptr_fp64_split_prefill_plus_step_across_eviction_boundary():
    cfg = build_calcite_v5_tier_config("S1_5M", smoke=True, use_semantic_store=True, store_max_entries=6)
    cfg.use_fast_kernels = False
    model = CalciteV5LM(cfg).double().eval()
    model.byte_chunker.lock_router(True)
    with torch.no_grad():
        assert model.semantic_store is not None
        model.semantic_store.null_bias.fill_(0.0)
        model.semantic_store.miss_fc2.weight.normal_(std=0.15)
        for u in model.uhw_layers:
            torch.nn.init.normal_(u.conv_q.weight, std=0.2)
            torch.nn.init.normal_(u.conv_k.weight, std=0.2)

    torch.manual_seed(606)
    xb = torch.randint(3, cfg.vocab_size, (1, 160), dtype=torch.long)
    eng = CalciteV5StreamEngine(model)
    with torch.no_grad():
        lg_batch = model(xb)
        lg_pre, st = eng.prefill(xb[:, :80], return_all_logits=True)
        step_outs = [lg_pre]
        for t in range(80, 160):
            lt, st = eng.step(xb[:, t], st)
            step_outs.append(lt.unsqueeze(1))
        lg_split = torch.cat(step_outs, dim=1)
    assert st.store_state is not None and st.store_state.total_writes > 10
    max_diff = float((lg_batch - lg_split).abs().max().item())
    assert max_diff < 5e-6, f"FP64 split eviction parity failed: {max_diff:.3e}"


def test_v5_return_store_diag_exact_parity_and_detached():
    from calcite_v5 import StoreForwardDiagnostics

    torch.manual_seed(607)
    for use_store in (True, False):
        cfg = build_calcite_v5_tier_config("S1_5M", smoke=True, use_semantic_store=use_store)
        cfg.use_fast_kernels = False
        model = CalciteV5LM(cfg).eval()
        model.byte_chunker.lock_router(True)
        xb = torch.randint(3, cfg.vocab_size, (2, 48), dtype=torch.long)

        with torch.no_grad():
            lg_plain = model(xb)
            lg_diag, diag = model(xb, return_store_diag=True)

        assert isinstance(diag, StoreForwardDiagnostics)
        assert float((lg_plain - lg_diag).abs().max().item()) == 0.0
        assert diag.g_copy.shape == (2, 48, 1)
        assert diag.c_hit.shape == (2, 48, 1)
        assert diag.miss_logits.shape == lg_plain.shape
        assert diag.lm_logits.shape == lg_plain.shape
        for tensor_field in (diag.g_copy, diag.c_hit, diag.miss_logits, diag.lm_logits):
            assert not tensor_field.requires_grad
            assert torch.isfinite(tensor_field).all()
        assert diag.valid_chunks_mean > 0.0
        if not use_store:
            assert float(diag.g_copy.abs().max().item()) == 0.0
            assert float(diag.miss_logits.abs().max().item()) == 0.0


def test_v5_one_run_law_and_phase_q_common_roundtrip(tmp_path: Path):
    from benchmarks.phase_q_common import load_v5_checkpoint, save_v5_checkpoint

    for p in sorted((ROOT_DIR / "calcite_v5").glob("*.py")):
        src = p.read_text(encoding="utf-8")
        assert "set_dca_active" not in src and "set_bic_active" not in src, (
            f"Forbidden bypass setter in {p.name}"
        )

    cfg = build_calcite_v5_tier_config("S1_5M", smoke=True, use_semantic_store=True)
    cfg.use_fast_kernels = False
    model = CalciteV5LM(cfg).eval()
    model.byte_chunker.lock_router(True)

    muon_like_store_params = [
        (nm, tuple(p.shape))
        for nm, p in model.named_parameters()
        if nm.startswith("semantic_store.") and p.requires_grad and p.ndim >= 2 and min(p.shape) >= 32
    ]
    assert not muon_like_store_params, (
        f"SemanticStore params would leak into Muon group: {muon_like_store_params}"
    )

    ckpt_path = tmp_path / "test_v5_roundtrip.pt"
    save_v5_checkpoint(ckpt_path, model, meta={"tag": "unit_test"})
    loaded, loaded_cfg, meta = load_v5_checkpoint(
        ckpt_path, device="cpu", store_max_entries=16, strict=True
    )
    assert loaded_cfg.store_max_entries == 16
    assert meta.get("tag") == "unit_test"

    xb = torch.randint(3, cfg.vocab_size, (1, 32), dtype=torch.long)
    with torch.no_grad():
        assert torch.allclose(model(xb), loaded(xb), atol=1e-6)

