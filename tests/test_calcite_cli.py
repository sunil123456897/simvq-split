"""
CLI Inference Tests (`tests/test_calcite_cli.py`) for `scripts/infer.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.infer import main as infer_main

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_cli_info_and_prompt_json(capsys) -> None:
    ckpt = ROOT_DIR / "checkpoints" / "calcite_v7_s2_25m_ep2_2bit_lut.pt"
    assert ckpt.is_file()

    rc = infer_main(["--ckpt", str(ckpt), "--device", "cpu", "--no-accelerate", "--info", "--json"])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["d_model"] == 448
    assert info["n_layers"] == 6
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


def test_cli_calcite_x_info_json(capsys) -> None:
    ckpt = ROOT_DIR / "checkpoints" / "calcite_x_s2_25m_2gb_2bit_int8.pt"
    assert ckpt.is_file()

    rc = infer_main(["--ckpt", str(ckpt), "--device", "cpu", "--no-accelerate", "--info", "--json"])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["engram_enabled"] is True
    assert info["packed_int8_engram"] is True
    assert info["footprint"]["engram_gpu_vram_mib"] == 0.0
    assert info["footprint"]["engram_host_ram_int8_mib"] > 30.0
