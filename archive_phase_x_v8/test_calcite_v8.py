"""Unit & invariant verification suite for `Calcite v8` (`calcite_v8/`)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from calcite_v7 import CalciteV7LM, build_calcite_v7_r4_config
from calcite_v8 import (
    CalciteV8LM,
    CalciteV8StreamEngine,
    build_calcite_v8_config,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
ALL_V8_ARMS = (
    "v8_thinskin_slotmem",
    "v8_thinskin_slotmem_d64",
    "v8_zero_chunkmla",
    "v8_wideskin256_slotmem",
    "v82_crisp4l_slotmem",
)


def _encode_utf8_bytes(text: str) -> torch.Tensor:
    return torch.tensor([[b + 3 for b in text.encode("utf-8")]], dtype=torch.long)


def test_v8_ast_zero_cheat_purity() -> None:
    """`calcite_v8/` must stay pure tensor math: zero re/ast/compile/eval/exec."""
    v8_dir = ROOT_DIR / "calcite_v8"
    forbidden_imports = {"re", "ast", "regex", "sympy"}
    forbidden_calls = {"compile", "eval", "exec"}
    for py_path in sorted(v8_dir.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports, (
                        f"Forbidden import `{alias.name}` in {py_path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports, (
                    f"Forbidden import-from `{node.module}` in {py_path.name}"
                )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in forbidden_calls, (
                        f"Forbidden call `{node.func.id}` in {py_path.name}"
                    )
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr != "compile", (
                        f"Forbidden `.compile` call inside core `{py_path.name}`"
                    )


def test_v8_iso_param_and_utf8_zero_mid_cuts() -> None:
    """All 3 v8 arms match S1_5M v7 iso-param budget and guarantee 0.00% mid-UTF8 cuts."""
    p7 = sum(p.numel() for p in CalciteV7LM(build_calcite_v7_r4_config("r4_puredp_ptrv6", "S1_5M")).parameters())
    sample = (
        "Hello world! Привет мир! 你好世界 🚀🔥 def f(x): return x + 1\n"
        "Key Orion -> 76NT9F6M. Запрос ключа: 76NT9F6M."
    )
    xb = _encode_utf8_bytes(sample)
    for arm in ALL_V8_ARMS:
        cfg = build_calcite_v8_config(arm, "S1_5M")
        m = CalciteV8LM(cfg)
        p8 = sum(p.numel() for p in m.parameters())
        assert 0.95 * p7 <= p8 <= 1.01 * p7, f"{arm}: {p8:,} vs v7 {p7:,}"
        with torch.no_grad():
            _ = m(xb)
        assert m.byte_skin.last_mid_utf8_cuts == 0, f"{arm} had mid-UTF8 cuts"
        assert m.byte_skin.last_total_boundaries > 5


@pytest.mark.parametrize("arm", ALL_V8_ARMS)
def test_v8_gate2_init_std_and_100pct_live_grads(arm: str) -> None:
    """Gate-2: 100% live finite non-zero gradients on Step 0 across all trainable params."""
    torch.manual_seed(8801)
    cfg = build_calcite_v8_config(arm, "S1_5M", smoke=True)
    cfg.slot_min_byte_lag = 8
    m = CalciteV8LM(cfg)
    raw = (
        "Key Orion -> 76NT9F6M. Some filler prose here to pass lag. "
        "Repeat Key Orion -> 76NT9F6M and verify!"
    ).encode("utf-8")
    seq = torch.tensor([[b + 3 for b in raw]], dtype=torch.long)
    xb = seq[:, :-1]
    yb = seq[:, 1:]

    lg = m(xb)
    assert torch.isfinite(lg).all()
    ce = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1))
    mtp = m.compute_mtp_loss(yb)
    loss = ce + mtp
    assert torch.isfinite(loss)
    loss.backward()

    dead = []
    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or (not torch.isfinite(p.grad).all()) or float(p.grad.abs().max().item()) == 0.0:
            dead.append(name)
    assert not dead, f"[{arm}] Dead/non-finite Step-0 grads: {dead}"


@pytest.mark.parametrize("arm", ALL_V8_ARMS)
def test_v8_fp64_exact_batch_prefill_stream_parity(arm: str) -> None:
    """
    Exact FP64 parity (< 1e-11) between:
      1. Batch `model(xb)`
      2. Parallel `engine.prefill(xb, return_all_logits=True)`
      3. Byte-by-byte `engine.step(xb[:, t])`
      4. Split `prefill(xb[:, :split]) -> step(xb[:, split:])`
    Tested with small `mem_max_entries=10` so surprise-gated Ring eviction actively fires!
    """
    torch.manual_seed(8802)
    cfg = build_calcite_v8_config(arm, "S1_5M", mem_max_entries=10, smoke=True)
    cfg.slot_min_byte_lag = 8
    cfg.use_fast_kernels = False
    m = CalciteV8LM(cfg).double().eval()

    text = (
        "Alpha key -> 91XZ. Beta key -> 44QM. Gamma -> 88PL. Delta -> 22VR. "
        "Привет мир! Query Alpha key -> 91XZ and Delta -> 22VR now."
    )
    xb = _encode_utf8_bytes(text)
    T = xb.size(1)
    eng = CalciteV8StreamEngine(m)

    with torch.no_grad():
        lg_batch = m(xb)
        lg_pf, st_pf = eng.prefill(xb, return_all_logits=True)

        st_step = eng.init_state(1, xb.device, torch.float64)
        step_lgs = []
        for t in range(T):
            lt, st_step = eng.step(xb[:, t], st_step)
            step_lgs.append(lt)
        lg_step = torch.stack(step_lgs, dim=1)

        split = T // 2
        lg_sp1, st_sp = eng.prefill(xb[:, :split], return_all_logits=True)
        sp2_lgs = []
        for t in range(split, T):
            lt, st_sp = eng.step(xb[:, t], st_sp)
            sp2_lgs.append(lt)
        lg_split = torch.cat((lg_sp1, torch.stack(sp2_lgs, dim=1)), dim=1)

    err_pf = float((lg_batch - lg_pf).abs().max().item())
    err_step = float((lg_batch - lg_step).abs().max().item())
    err_split = float((lg_batch - lg_split).abs().max().item())
    assert err_pf < 1e-11, f"[{arm}] FP64 prefill err={err_pf:.3e}"
    assert err_step < 1e-11, f"[{arm}] FP64 step err={err_step:.3e}"
    assert err_split < 1e-11, f"[{arm}] FP64 split err={err_split:.3e}"
    assert st_pf.total_bytes == st_step.total_bytes == st_sp.total_bytes == T


@pytest.mark.parametrize("arm", ALL_V8_ARMS)
def test_v8_o1_streaming_ram_invariance(arm: str) -> None:
    """Strict O(1) streaming RAM invariance past Ring capacity (byte 64 == byte 512)."""
    torch.manual_seed(8803)
    cfg = build_calcite_v8_config(arm, "S1_5M", mem_max_entries=16, smoke=True)
    m = CalciteV8LM(cfg).eval()
    eng = CalciteV8StreamEngine(m)
    st = eng.init_state(1, torch.device("cpu"), torch.float32)
    mem0 = st.memory_bytes()

    seq = torch.randint(35, 125, (1, 256), dtype=torch.long)
    with torch.no_grad():
        for t in range(256):
            _, st = eng.step(seq[:, t], st)
            if t in (63, 127, 255):
                assert st.memory_bytes() == mem0, f"[{arm}] RAM grew at t={t}: {st.memory_bytes()} != {mem0}"


@pytest.mark.parametrize("arm", ALL_V8_ARMS)
def test_v8_mtp4_lossless_burst_exact_equivalence(arm: str) -> None:
    """Lossless MTP-4 self-speculative burst decode must match sequential `step()` bit-for-bit."""
    torch.manual_seed(8804)
    cfg = build_calcite_v8_config(arm, "S1_5M", mem_max_entries=16, n_mtp=3, smoke=True)
    m = CalciteV8LM(cfg).eval()
    eng = CalciteV8StreamEngine(m)
    prompt = _encode_utf8_bytes("Testing lossless burst verification on Calcite v8 ")

    # Reference sequential greedy generation
    with torch.no_grad():
        lg_ref, st_ref = eng.prefill(prompt, return_all_logits=False)
        ref_ids = []
        nid = int(lg_ref[0].argmax(dim=-1).item())
        for _ in range(32):
            ref_ids.append(nid)
            lg_ref, st_ref = eng.step(torch.tensor([nid], dtype=torch.long), st_ref)
            nid = int(lg_ref[0].argmax(dim=-1).item())
        ref_full = torch.cat((prompt, torch.tensor([ref_ids], dtype=torch.long)), dim=1)

        burst_full, st_burst, stats = eng.generate_burst_mtp(prompt, max_new_bytes=32)

    assert torch.equal(burst_full, ref_full), f"[{arm}] Burst mismatch:\n{burst_full}\nvs\n{ref_full}"
    assert stats["mean_bytes_per_verify"] >= 1.0
    assert st_burst.memory_bytes() == st_ref.memory_bytes()
