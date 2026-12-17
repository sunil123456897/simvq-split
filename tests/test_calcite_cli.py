"""
CLI Inference & Release Downloader Tests (`tests/test_calcite_cli.py`).

Uses lightweight synthetic 2-bit LUT / Calcite-X checkpoints so CI stays 100%
self-contained without downloading GitHub Release weights, and also verifies
real flagship checkpoints whenever they are present locally.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from calcite import (
    CalciteLM,
    apply_ternary_qat,
    build_tier_config,
    pack_hybrid_2bit_int8,
    pack_model_2bit_lut,
)
from scripts.download_checkpoints import RELEASE_ASSETS, main as dl_main
from scripts.infer import main as infer_main

ROOT_DIR = Path(__file__).resolve().parents[1]


def _save_synth_ckpt(path: Path, *, engram_enabled: bool) -> dict[str, int]:
    torch.manual_seed(17)
    cfg = build_tier_config("S1_5M", smoke=True, engram_enabled=engram_enabled, use_fast_kernels=False)
    base = CalciteLM(cfg).cpu().float().eval()
    apply_ternary_qat(base)
    if engram_enabled:
        packed = pack_hybrid_2bit_int8(base, host_offload_engram=True).eval()
    else:
        packed = pack_model_2bit_lut(base).eval()
    torch.save(
        {
            "cfg": cfg.to_dict(),
            "state_dict": packed.state_dict(),
            "packed_2bit_lut": True,
            "packed_int8_engram": bool(engram_enabled),
        },
        path,
    )
    return {"d_model": int(cfg.d_model), "n_layers": int(cfg.n_layers)}


def test_cli_info_and_prompt_json(tmp_path: Path, capsys) -> None:
    ckpt = tmp_path / "synth_v7_2bit_lut.pt"
    dims = _save_synth_ckpt(ckpt, engram_enabled=False)

    rc = infer_main(["--ckpt", str(ckpt), "--device", "cpu", "--no-accelerate", "--info", "--json"])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["d_model"] == dims["d_model"]
    assert info["n_layers"] == dims["n_layers"]
    assert info["packed_2bit_lut"] is True
    assert abs(info["state_ram_kb"] - info["formula_32k_kb"]) < 0.05

    rc = infer_main(
        [
            "--ckpt",
            str(ckpt),
            "--device",
            "cpu",
            "--no-accelerate",
            "--prompt",
            "The capital of France is",
            "--max-new-bytes",
            "16",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    res = payload["result"]
    assert res["generated_bytes"] == 16
    assert isinstance(res["generated_text"], str)
    assert res["state_ram_kb"] == info["state_ram_kb"]


def test_cli_calcite_x_info_json(tmp_path: Path, capsys) -> None:
    ckpt = tmp_path / "synth_calcite_x_2bit_int8.pt"
    _save_synth_ckpt(ckpt, engram_enabled=True)

    rc = infer_main(["--ckpt", str(ckpt), "--device", "cpu", "--no-accelerate", "--info", "--json"])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["engram_enabled"] is True
    assert info["packed_int8_engram"] is True
    assert info["footprint"]["engram_gpu_vram_mib"] == 0.0
    assert info["footprint"]["engram_host_ram_int8_mib"] > 0.0


def test_download_checkpoints_list_and_verify(capsys) -> None:
    rc = dl_main(["--list"])
    assert rc == 0
    out = capsys.readouterr().out
    for key in RELEASE_ASSETS:
        assert key in out

    rc_v = dl_main(["--verify-only"])
    assert rc_v == 0


@pytest.mark.skipif(
    not (ROOT_DIR / "checkpoints" / "calcite_v7_s2_25m_ep2_2bit_lut.pt").is_file(),
    reason="Flagship weights not downloaded locally (run scripts/download_checkpoints.py).",
)
def test_cli_flagship_checkpoint_if_present(capsys) -> None:
    ckpt = ROOT_DIR / "checkpoints" / "calcite_v7_s2_25m_ep2_2bit_lut.pt"
    rc = infer_main(["--ckpt", str(ckpt), "--device", "cpu", "--no-accelerate", "--info", "--json"])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["d_model"] == 448
    assert info["n_layers"] == 6
    assert info["packed_2bit_lut"] is True
