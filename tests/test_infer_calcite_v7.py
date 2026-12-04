"""CPU-safe unit tests for `scripts/infer_calcite_v7.py`."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import pytest
import torch

from calcite_v7 import (
    CalciteV7LM,
    apply_v7_ternary_qat,
    build_calcite_v7_r4_config,
    is_fast_cpu_ops_available,
    pack_v7_model_2bit_lut,
)
from scripts.infer_calcite_v7 import (
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    PAD_ID,
    decode_utf8_bytes,
    encode_utf8_bytes,
    load_calcite_v7_runtime,
    main,
    stream_generate,
)


def _save_smoke_v7_ckpt(path: Path, *, packed_2bit_lut: bool) -> Path:
    torch.manual_seed(2026)
    cfg = build_calcite_v7_r4_config(
        "r4_puredp_ptrv6", "S1_5M", store_max_entries=16, smoke=True
    )
    cfg.store_max_entries = 16
    base = CalciteV7LM(cfg).cpu().float().eval()
    if packed_2bit_lut:
        base.set_fast_kernels(False)
        apply_v7_ternary_qat(base)
        model = pack_v7_model_2bit_lut(base).eval()
        blob = {
            "cfg": asdict(cfg),
            "packed_2bit_lut": True,
            "state_dict": model.state_dict(),
            "meta": {"tier": "S1_5M_smoke", "phase": "unit_test"},
        }
    else:
        blob = {
            "cfg": asdict(cfg),
            "state_dict": base.state_dict(),
            "meta": {"tier": "S1_5M_smoke", "phase": "unit_test"},
        }
    torch.save(blob, path)
    return path


def test_utf8_byte_roundtrip_multilingual() -> None:
    sample = "Hello, Привет! 東京 2026 🚀"
    ids = encode_utf8_bytes(sample, add_bos=True)
    assert ids[0] == BOS_ID
    assert all(BYTE_OFFSET <= tid < BYTE_OFFSET + 256 for tid in ids[1:])
    assert decode_utf8_bytes([PAD_ID, *ids, EOS_ID]) == sample


def test_load_and_generate_packed_2bit_lut_smoke(tmp_path: Path) -> None:
    ckpt = _save_smoke_v7_ckpt(tmp_path / "smoke_lut.pt", packed_2bit_lut=True)
    engine, info = load_calcite_v7_runtime(
        ckpt, device="cpu", store_max_entries=16, accelerate=True, cuda_graph=False
    )
    assert info["packed_2bit_lut"] is True
    assert info["device"] == "cpu"
    assert info["fast_stream_eligible"] is is_fast_cpu_ops_available()
    assert isinstance(info["footprint"], dict) and info["footprint"]["num_lut_layers"] > 0
    assert info["n_params"] == info["n_fp_params"] + info["footprint"]["packed_weights_count"]
    assert info["n_params"] > info["n_fp_params"]

    res1, st1 = stream_generate(engine, "Calcite v7", max_new_bytes=12, temperature=0.0)
    res2, _ = stream_generate(engine, "Calcite v7", max_new_bytes=12, temperature=0.0, top_k=16)
    assert res1["generated_ids"] == res2["generated_ids"]
    assert res1["n_gen_bytes"] > 0

    ram_before = st1.memory_bytes()
    res3, st2 = stream_generate(
        engine, " next turn", state=st1, max_new_bytes=10, temperature=0.0
    )
    assert st2.memory_bytes() == ram_before
    assert res3["state_ram_bytes"] == ram_before


def test_load_and_generate_fp32_sampled_and_empty_prompt(tmp_path: Path) -> None:
    ckpt = _save_smoke_v7_ckpt(tmp_path / "smoke_fp32.pt", packed_2bit_lut=False)
    engine, info = load_calcite_v7_runtime(
        ckpt, device="cpu", store_max_entries=16, accelerate=True, cuda_graph=False
    )
    assert info["packed_2bit_lut"] is False
    assert info["footprint"] is None

    streamed: list[str] = []
    res_a, _ = stream_generate(
        engine,
        "",
        max_new_bytes=10,
        temperature=0.8,
        top_k=16,
        seed=42,
        on_text=streamed.append,
    )
    res_b, _ = stream_generate(
        engine,
        "",
        max_new_bytes=10,
        temperature=0.8,
        top_k=16,
        seed=42,
    )
    assert res_a["n_prompt_bytes"] == 1
    assert res_a["generated_ids"] == res_b["generated_ids"]
    assert "".join(streamed) == res_a["generated_text"]


def test_cli_info_and_prompt_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt = _save_smoke_v7_ckpt(tmp_path / "smoke_cli.pt", packed_2bit_lut=True)

    rc_info = main(["--ckpt", str(ckpt), "--device", "cpu", "--ring", "16", "--info", "--json"])
    assert rc_info == 0
    out_info = json.loads(capsys.readouterr().out)
    assert out_info["packed_2bit_lut"] is True
    assert out_info["store_max_entries"] == 16

    rc_gen = main(
        [
            "--ckpt",
            str(ckpt),
            "--device",
            "cpu",
            "--ring",
            "16",
            "--prompt",
            "Привет",
            "--max-new-bytes",
            "8",
            "--json",
        ]
    )
    assert rc_gen == 0
    out_gen = json.loads(capsys.readouterr().out)
    assert out_gen["runtime"]["packed_2bit_lut"] is True
    assert out_gen["generation"]["n_gen_bytes"] <= 8
    assert isinstance(out_gen["generation"]["generated_text"], str)


def test_validation_and_cpu_ext_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = _save_smoke_v7_ckpt(tmp_path / "smoke_val.pt", packed_2bit_lut=True)

    with pytest.raises(ValueError, match="store_max_entries"):
        load_calcite_v7_runtime(ckpt, device="cpu", store_max_entries=0)
    with pytest.raises(ValueError, match="--ring"):
        main(["--ckpt", str(ckpt), "--device", "cpu", "--ring", "0", "--info"])
    with pytest.raises(ValueError, match="--threads"):
        main(["--ckpt", str(ckpt), "--device", "cpu", "--threads", "0", "--info"])

    import kernels.fast_packed_lut as fpl

    monkeypatch.setattr(fpl, "_load_cpu_ext", lambda: None)
    engine, info = load_calcite_v7_runtime(
        ckpt, device="cpu", store_max_entries=16, accelerate=True, cuda_graph=False
    )
    assert info["packed_2bit_lut"] is True
    res, _ = stream_generate(engine, "fallback", max_new_bytes=6, temperature=0.0)
    assert res["n_gen_bytes"] == 6

    with pytest.raises(ValueError, match="temperature"):
        stream_generate(engine, "x", max_new_bytes=4, temperature=-0.1)
    with pytest.raises(ValueError, match="top_k"):
        stream_generate(engine, "x", max_new_bytes=4, temperature=0.8, top_k=-2)
