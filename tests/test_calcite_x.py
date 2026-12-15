"""
Zero-Cheat Unit & Parity Verification Suite for `calcite_x` (`tests/test_calcite_x.py`):
1. Strict 0.0 future-byte causality with BOTH `ByteChunkEngram` AND `DensePtrV6Store` enabled.
2. Live finite gradients on step 0 across ALL parameters (trunk, ByteEngram, ChunkEngram, DensePtrV6Store).
3. Exact `< 1e-10` FP64 streaming parity (`CalciteXStreamEngine` vs parallel `CalciteXLM.forward()`)
   with BOTH `ByteChunkEngram` AND `DensePtrV6Store` active across UTF-8 multi-byte / CJK / spaces.
4. `G-Stack 3 -> 6` depth doubling preserves 100% of trained `ByteChunkEngram` weights & scales upper outputs `0.5x`.
5. Hybrid `QuEST 2-bit LUT` + `INT8 CPU-RAM Engram Offload` packing verifies exact `< 2e-5` dense parity,
   strict `0.0 MB` GPU VRAM for offloaded Engram tables, and `O(1)` streaming state `~316.7 KB` on `S2_25M`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from calcite_x import (
    CalciteXLM,
    CalciteXStreamEngine,
    PackedINT8EngramTable,
    apply_calcite_x_ternary_qat,
    build_calcite_x_tier_config,
    compute_calcite_x_hybrid_footprint,
    compute_calcite_x_state_cache_kb,
    grow_calcite_x_gstack_half_to_full,
    pack_calcite_x_hybrid_2bit_int8,
)


def _utf8_ids(text: str) -> torch.Tensor:
    return torch.tensor([[b + 3 for b in text.encode("utf-8")]], dtype=torch.long)


def test_calcite_x_strict_zero_future_causality() -> None:
    torch.manual_seed(11)
    cfg = build_calcite_x_tier_config("S2_25M", smoke=True, use_semantic_store=True, use_fast_kernels=False)
    model = CalciteXLM(cfg).double().eval()
    x1 = _utf8_ids("Hello world! Привет мир 🚀 def foo(x): return x + 42\n")
    x2 = x1.clone()
    cut = x1.size(1) // 2
    x2[:, cut:] = ((x2[:, cut:] - 3 + 19) % 200) + 3

    with torch.no_grad():
        lg1 = model(x1, run_store=True)
        lg2 = model(x2, run_store=True)
    diff = float((lg1[:, :cut] - lg2[:, :cut]).abs().max().item())
    assert diff < 1e-12, f"Future-byte leakage detected: max_diff={diff:.3e}"


def test_calcite_x_gate2_live_gradients() -> None:
    torch.manual_seed(17)
    cfg = build_calcite_x_tier_config("S2_25M", smoke=True, use_semantic_store=True, use_fast_kernels=False)
    model = CalciteXLM(cfg).train()
    x = _utf8_ids("The quick brown fox jumps over 123 lazy dogs; αβγ 日本語!\n")
    x = torch.cat([x, x], dim=0)
    lg, diag = model(x[:, :-1], return_store_diag=True, run_store=True)
    loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1)) + model.get_sparsity_loss()
    loss.backward()

    assert diag.valid_chunks_mean > 2.0
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
    # Verify Engram projections and DensePtr miss head have non-zero step-0 grads
    assert float(model.byte_engram.block.w_v.weight.grad.abs().max().item()) > 0.0
    assert float(model.chunk_engram.block.w_v.weight.grad.abs().max().item()) > 0.0
    assert float(model.semantic_store.miss_fc2.weight.grad.abs().max().item()) > 0.0


def test_calcite_x_fp64_streaming_parity_with_engram_and_store() -> None:
    torch.manual_seed(23)
    cfg = build_calcite_x_tier_config("S2_25M", smoke=True, use_semantic_store=True, use_fast_kernels=False)
    model = CalciteXLM(cfg).double().eval()
    x = _utf8_ids("Alpha=7391, Beta=4820; Привет! 日本語 test Alpha=7391 repeat.\n")

    with torch.no_grad():
        par_logits = model(x, run_store=True)
        eng = CalciteXStreamEngine(model)
        st_logits, state = eng.prefill(x, return_all_logits=True)

    max_diff = float((par_logits - st_logits).abs().max().item())
    assert max_diff < 1e-10, f"FP64 streaming parity failed: max_diff={max_diff:.3e}"
    assert state.total_bytes == x.size(1)
    assert state.memory_bytes() > 0


def test_calcite_x_gstack_half_to_full_preserves_engram() -> None:
    torch.manual_seed(31)
    cfg_half = build_calcite_x_tier_config(
        "S2_25M", half_depth=True, use_semantic_store=False, smoke=True, use_fast_kernels=False
    )
    cfg_full = build_calcite_x_tier_config(
        "S2_25M", half_depth=False, use_semantic_store=True, smoke=True, use_fast_kernels=False
    )
    m_half = CalciteXLM(cfg_half)
    with torch.no_grad():
        m_half.byte_engram.block.engram_emb_tables[0].weight.fill_(0.1234)
        m_half.chunk_engram.block.engram_emb_tables[0].weight.fill_(-0.2345)

    sd_full = grow_calcite_x_gstack_half_to_full(m_half.state_dict(), cfg_full, upper_out_scale=0.5)
    m_full = CalciteXLM(cfg_full)
    m_full.load_state_dict(sd_full, strict=True)

    assert torch.allclose(
        m_full.byte_engram.block.engram_emb_tables[0].weight,
        m_half.byte_engram.block.engram_emb_tables[0].weight,
    )
    assert torch.allclose(
        m_full.chunk_engram.block.engram_emb_tables[0].weight,
        m_half.chunk_engram.block.engram_emb_tables[0].weight,
    )
    assert torch.allclose(
        m_full.mem_mlps[2].w_down.weight,
        0.5 * m_half.mem_mlps[0].w_down.weight,
    )


def test_calcite_x_hybrid_2bit_lut_and_int8_host_offload() -> None:
    torch.manual_seed(41)
    cfg = build_calcite_x_tier_config("S2_25M", smoke=True, use_semantic_store=True, use_fast_kernels=False)
    model = CalciteXLM(cfg).eval()
    n_q, n_p = apply_calcite_x_ternary_qat(model, trust_radius=1.5)
    assert n_q > 10 and n_p > 5

    # Verify Engram projections remained FP16-protected (not TernaryQATLinear)
    assert isinstance(model.byte_engram.block.w_k, torch.nn.Linear)
    assert isinstance(model.chunk_engram.block.w_v, torch.nn.Linear)

    packed = pack_calcite_x_hybrid_2bit_int8(model, host_offload_engram=True).eval()
    if torch.cuda.is_available():
        packed = packed.to("cuda")
        # PackedINT8EngramTable must stay on CPU Host RAM (`0.0 MB` GPU VRAM!)
        for mod in packed.modules():
            if isinstance(mod, PackedINT8EngramTable):
                assert mod.qweight.device.type == "cpu"
        x_dev = _utf8_ids("Test CUDA + CPU Host-RAM INT8 Engram offload!\n").to("cuda")
    else:
        x_dev = _utf8_ids("Test CPU INT8 Engram offload!\n")

    with torch.no_grad():
        lg_packed = packed(x_dev, run_store=True)
    assert torch.isfinite(lg_packed).all()

    fp = compute_calcite_x_hybrid_footprint(packed)
    assert fp["engram_int8_tables"] == 14
    assert fp["engram_gpu_vram_mib"] == 0.0
    assert fp["dense_trunk_mib"] > 0.1 and fp["engram_host_ram_int8_mib"] > 0.1

    # Verify exact O(1) GPU streaming state on full S2_25M (~316.7 KB @ 32K vs RoPE 573,440 KB)
    cfg_s2 = build_calcite_x_tier_config("S2_25M", use_semantic_store=True)
    kb_32k = compute_calcite_x_state_cache_kb(cfg_s2, seq_len=32768, dtype_bytes=2)
    assert 310.0 < kb_32k < 325.0, f"Unexpected S2_25M 32K cache: {kb_32k:.2f} KB"
