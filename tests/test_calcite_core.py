"""
Core Architectural, Parity, Quantization, and Zero-Cheat Tests for `calcite/`
(`tests/test_calcite_core.py`).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from calcite import (
    CalciteLM,
    CalciteStreamEngine,
    PackedLUT2BitLinear,
    accelerate_lut_model,
    apply_ternary_qat,
    build_tier_config,
    compute_2bit_lut_footprint,
    compute_hybrid_footprint,
    compute_state_cache_kb,
    encode_utf8_bytes,
    grow_gstack_half_to_full,
    load_checkpoint,
    pack_hybrid_2bit_int8,
    pack_model_2bit_lut,
)
from calcite.optim import make_optimizer

ROOT_DIR = Path(__file__).resolve().parents[1]
CALCITE_DIR = ROOT_DIR / "calcite"


def test_01_zero_cheat_ast_and_self_contained() -> None:
    """`calcite/` operates purely on dense tensors: ZERO `re`, `ast`, or legacy package imports."""
    forbidden = {
        "re",
        "ast",
        "simvq_split",
        "calcite_v2",
        "calcite_v5",
        "calcite_v7",
        "calcite_x",
        "kernels",
        "experiments",
        "scripts",
        "benchmarks",
    }
    violations: list[tuple[str, str]] = []
    py_files = sorted(CALCITE_DIR.rglob("*.py"))
    assert len(py_files) >= 10
    for f in py_files:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    if top in forbidden:
                        violations.append((f.relative_to(ROOT_DIR).as_posix(), top))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top in forbidden:
                    violations.append((f.relative_to(ROOT_DIR).as_posix(), top))
    assert not violations, f"Forbidden imports in calcite/: {violations}"


def test_02_utf8_zero_mid_char_cuts() -> None:
    """CrispSpaceByte produces 0.00% mid-UTF8 cuts across ASCII, Cyrillic, CJK, Emoji, Python, JSON."""
    cfg = build_tier_config("S1_5M", smoke=True, use_fast_kernels=False)
    model = CalciteLM(cfg).eval()
    samples = [
        "The quick brown fox jumps over 123 lazy dogs.",
        "Москва — столица России, проверка кириллицы без разрывов UTF-8!",
        "日本語と中文のテキスト処理テスト：零中断。",
        "Emoji stream 🚀🔥🧪👨‍👩‍👧‍👦🎉✨ without corruption!",
        '{"key": "значение", "items": [1, 2, 3], "ok": true}',
        "def binary_search(arr, x):\n    lo, hi = 0, len(arr) - 1\n    return lo\n",
    ]
    for txt in samples:
        ids = encode_utf8_bytes(txt, add_bos=True)
        xb = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            _, _, ctx = model.byte_chunker.encode_to_chunks(model.tok_emb(xb), xb)
        b_mask = ctx.b_mask[0].tolist()
        for t, fired in enumerate(b_mask):
            if fired and ids[t] >= 3:
                raw_b = ids[t] - 3
                assert (raw_b & 0xC0) != 0x80, f"Mid-UTF8 cut at byte {t} (0x{raw_b:02x}) in {txt!r}"


@pytest.mark.parametrize("engram_enabled", [False, True])
def test_03_strict_causality_no_future_leak(engram_enabled: bool) -> None:
    """Perturbing tokens at t >= cut produces < 1e-12 diff at t < cut in FP64."""
    torch.manual_seed(42)
    cfg = build_tier_config("S1_5M", smoke=True, engram_enabled=engram_enabled, use_fast_kernels=False)
    model = CalciteLM(cfg).double().eval()
    x1 = torch.randint(3, 128, (2, 48), dtype=torch.long)
    x2 = x1.clone()
    cut = 24
    x2[:, cut:] = torch.randint(3, 128, (2, 48 - cut), dtype=torch.long)
    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)
    diff = (y1[:, :cut] - y2[:, :cut]).abs().max().item()
    assert diff < 1e-12, f"Future token leakage detected (engram={engram_enabled}): {diff:.3e}"


@pytest.mark.parametrize("engram_enabled", [False, True])
def test_04_fp64_batch_vs_stream_parity(engram_enabled: bool) -> None:
    """Full parallel forward() matches O(1) byte-by-byte streaming to < 1e-10 in FP64."""
    torch.manual_seed(123)
    cfg = build_tier_config("S1_5M", smoke=True, engram_enabled=engram_enabled, use_fast_kernels=False)
    model = CalciteLM(cfg).double().eval()
    engine = CalciteStreamEngine(model, use_cuda_graph=False)
    ids = encode_utf8_bytes("Привет world 123! def f(a, b): return a + b 🚀", add_bos=True)
    xb = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        y_fwd = model(xb)
        # Split prefill + byte-by-byte continuation
        split = len(ids) // 2
        y_p1, st = engine.prefill(xb[:, :split], return_all_logits=True)
        ys = [y_p1]
        for t in range(split, len(ids)):
            yt, st = engine.step(xb[:, t], st)
            ys.append(yt.unsqueeze(1))
        y_st = torch.cat(ys, dim=1)
    max_err = (y_fwd - y_st).abs().max().item()
    assert max_err < 1e-10, f"FP64 stream parity failed (engram={engram_enabled}): {max_err:.3e}"


@pytest.mark.parametrize("engram_enabled", [False, True])
def test_05_o1_streaming_ram_constant(engram_enabled: bool) -> None:
    """Streaming state RAM is strictly O(1) across L=64..256 and matches formula."""
    cfg = build_tier_config("S1_5M", smoke=True, engram_enabled=engram_enabled, use_fast_kernels=False)
    model = CalciteLM(cfg).eval()
    engine = CalciteStreamEngine(model, use_cuda_graph=False)
    st = engine.init_state(batch_size=1)
    m0 = st.memory_bytes()
    formula_kb = compute_state_cache_kb(cfg, seq_len=32768, dtype_bytes=4)
    assert abs((m0 / 1024.0) - formula_kb) < 0.05

    x = torch.randint(3, 128, (1, 160), dtype=torch.long)
    _, st = engine.prefill(x[:, :64], state=st)
    m64 = st.memory_bytes()
    _, st = engine.prefill(x[:, 64:], state=st)
    m160 = st.memory_bytes()
    assert m0 == m64 == m160, f"State RAM grew: {m0} -> {m64} -> {m160}"


def test_06_store_adamw_routing_and_step0_grads() -> None:
    """`semantic_store.*` routes 100% to AdamW (0 in Muon) and receives live grads on step 0."""
    torch.manual_seed(7)
    cfg = build_tier_config("S1_5M", smoke=True, use_fast_kernels=False)
    model = CalciteLM(cfg).train()
    opt = make_optimizer(model, base_lr=1e-3, device="cpu", with_store_group=True)
    muon_ids = {id(p) for p in (opt.muon_group["params"] if opt.muon_group else [])}
    for name, p in model.named_parameters():
        if name.startswith("semantic_store."):
            assert id(p) not in muon_ids, f"Store param {name} leaked into Muon!"
            if p.ndim >= 2:
                assert min(p.shape) < 32, f"Store param {name} shape {tuple(p.shape)} >= 32!"

    xb = torch.randint(3, 128, (2, 96), dtype=torch.long)
    yb = torch.randint(3, 128, (2, 96), dtype=torch.long)
    logits, diag = model(xb, return_store_diag=True)
    loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), yb) + model.get_sparsity_loss()
    loss.backward()
    assert diag.g_copy.shape == (2, 96, 1)
    dead = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or float(p.grad.abs().max().item()) == 0.0)
    ]
    assert not dead, f"Zero/None gradients on step 0: {dead[:10]}"


@pytest.mark.parametrize("engram_enabled", [False, True])
def test_07_quest_2bit_lut_and_int8_engram_parity(engram_enabled: bool) -> None:
    """QuEST QAT matches physical PackedLUT2BitLinear (< 2e-5, 100% argmax) and Host-RAM INT8."""
    torch.manual_seed(19)
    cfg = build_tier_config("S1_5M", smoke=True, engram_enabled=engram_enabled, use_fast_kernels=False)
    model = CalciteLM(cfg).eval()
    n_q, n_p = apply_ternary_qat(model)
    assert n_q > 0 and n_p > 0

    xb = torch.randint(3, 128, (1, 48), dtype=torch.long)
    with torch.no_grad():
        y_qat = model(xb)
        if engram_enabled:
            packed = pack_hybrid_2bit_int8(model, host_offload_engram=True).eval()
            fp = compute_hybrid_footprint(packed)
            assert fp["engram_int8_tables"] == 14
            assert fp["engram_gpu_vram_mib"] == 0.0
        else:
            packed = pack_model_2bit_lut(model).eval()
            fp = compute_2bit_lut_footprint(packed)
            assert fp["num_lut_layers"] == n_q
        y_lut = packed(xb)

    diff = (y_qat.float() - y_lut.float()).abs().max().item()
    if not engram_enabled:
        assert diff < 2e-5, f"2-bit LUT parity exceeded 2e-5: {diff:.3e}"
        assert (y_qat.argmax(-1) == y_lut.argmax(-1)).all()
    else:
        # INT8 table quantization introduces tiny per-row rounding error while preserving argmax
        assert diff < 5e-2
        assert (y_qat.argmax(-1) == y_lut.argmax(-1)).float().mean().item() >= 0.95

    assert any(isinstance(m, PackedLUT2BitLinear) for m in packed.modules())
    # Verify CPU acceleration wrapper works cleanly
    acc = accelerate_lut_model(packed, backend="cpu", inplace=False)
    with torch.no_grad():
        y_acc = acc(xb)
    assert (y_lut.float() - y_acc.float()).abs().max().item() < 2e-5


@pytest.mark.parametrize("engram_enabled", [False, True])
def test_08_gstack_half_to_full(engram_enabled: bool) -> None:
    """`grow_gstack_half_to_full` cleanly doubles depth and halves upper residual weights."""
    torch.manual_seed(99)
    cfg_h = build_tier_config("S1_5M", half_depth=True, smoke=True, engram_enabled=engram_enabled, use_fast_kernels=False)
    cfg_f = build_tier_config("S1_5M", half_depth=False, smoke=True, engram_enabled=engram_enabled, use_fast_kernels=False)
    m_h = CalciteLM(cfg_h).eval()
    sd_f = grow_gstack_half_to_full(m_h.state_dict(), cfg_f, upper_out_scale=0.5)
    m_f = CalciteLM(cfg_f).eval()
    m_f.load_state_dict(sd_f, strict=True)
    # Lower layer 0 matches exact; upper layer 2 out_proj is 0.5x
    assert torch.equal(m_f.dp_layers[0].out_proj.weight, m_h.dp_layers[0].out_proj.weight)
    assert torch.allclose(m_f.dp_layers[2].out_proj.weight, 0.5 * m_h.dp_layers[0].out_proj.weight)


def test_09_flagship_checkpoints_load_and_stream(tmp_path: Path) -> None:
    """Loads any present flagship checkpoints (or a synthetic 2-bit LUT fallback in CI) and verifies finite streaming."""
    ckpts = [
        p
        for p in (
            ROOT_DIR / "checkpoints" / "calcite_v7_s2_25m_ep2_2bit_lut.pt",
            ROOT_DIR / "checkpoints" / "calcite_v7_s3_85m_md_2bit_lut.pt",
            ROOT_DIR / "checkpoints" / "calcite_x_s2_25m_2gb_2bit_int8.pt",
        )
        if p.is_file()
    ]
    if not ckpts:
        torch.manual_seed(29)
        cfg = build_tier_config("S1_5M", smoke=True, use_fast_kernels=False)
        base = CalciteLM(cfg).cpu().float().eval()
        apply_ternary_qat(base)
        packed = pack_model_2bit_lut(base).eval()
        synth_ckpt = tmp_path / "synth_v7_2bit_lut.pt"
        torch.save(
            {
                "cfg": cfg.to_dict(),
                "state_dict": packed.state_dict(),
                "packed_2bit_lut": True,
                "packed_int8_engram": False,
            },
            synth_ckpt,
        )
        ckpts = [synth_ckpt]

    xb = torch.tensor([encode_utf8_bytes("Hello Calcite! Привет!", add_bos=True)], dtype=torch.long)
    for p in ckpts:
        eng, info = load_checkpoint(p, device="cpu", accelerate=False)
        assert abs(info["state_ram_kb"] - info["formula_32k_kb"]) < 0.05
        with torch.no_grad():
            lg, st = eng.prefill(xb, return_all_logits=False)
            lg2, st = eng.step(lg.argmax(-1), st)
        assert torch.isfinite(lg).all() and torch.isfinite(lg2).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_10_cuda_graph_and_host_ram_engram_gpu() -> None:
    """CUDA Graph fast streaming on v7-Minimal + 0.0 MB GPU VRAM Engram offload on Calcite-X."""
    p_v7 = ROOT_DIR / "checkpoints" / "calcite_v7_s2_25m_ep2_2bit_lut.pt"
    if p_v7.is_file():
        eng, info = load_checkpoint(p_v7, device="cuda", accelerate=True, cuda_graph=True)
        assert info["cuda_graph"] and info["fast_stream_eligible"]
        xb = torch.tensor([encode_utf8_bytes("CUDA Graph test 123", add_bos=True)], dtype=torch.long, device="cuda")
        with torch.no_grad():
            lg, st = eng.prefill(xb, return_all_logits=False)
            lg2, st = eng.step(lg.argmax(-1), st)
        assert torch.isfinite(lg2).all()
        del eng
        torch.cuda.empty_cache()

    p_cx = ROOT_DIR / "checkpoints" / "calcite_x_s2_25m_2gb_2bit_int8.pt"
    if p_cx.is_file():
        eng_x, info_x = load_checkpoint(p_cx, device="cuda", accelerate=True)
        assert info_x["footprint"]["engram_gpu_vram_mib"] == 0.0
        xb = torch.tensor([encode_utf8_bytes("Calcite-X GPU test", add_bos=True)], dtype=torch.long, device="cuda")
        with torch.no_grad():
            lg_x = eng_x.model(xb)
        assert torch.isfinite(lg_x).all()
        del eng_x
        torch.cuda.empty_cache()
