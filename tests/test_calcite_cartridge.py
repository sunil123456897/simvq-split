"""
Unit & CLI Tests (`tests/test_calcite_cartridge.py`) for `calcite/cartridge.py`
and `scripts/infer.py` zero-backprop episodic cartridge flags.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from calcite import (
    CalciteCartridge,
    CalciteConfig,
    CalciteLM,
    CalciteSemanticHead,
    apply_ternary_qat,
    build_tier_config,
    compute_blockwise_self_idf,
    decode_utf8_bytes,
    encode_utf8_bytes,
    pack_model_2bit_lut,
    trim_utf8_span_ids,
)
from scripts.infer import main as infer_main


def _make_tiny_model() -> CalciteLM:
    torch.manual_seed(7)
    cfg = CalciteConfig(
        d_model=128,
        n_layers=2,
        n_heads=4,
        d_ff=256,
        store_max_entries=64,
        engram_enabled=False,
    )
    return CalciteLM(cfg).eval()


def test_blockwise_self_idf_exact_parity() -> None:
    torch.manual_seed(0)
    k3 = F.normalize(torch.randn(512, 36, dtype=torch.float32), dim=-1).to(torch.float16)
    k4 = F.normalize(torch.randn(512, 36, dtype=torch.float32), dim=-1).to(torch.float16)
    sim_ref = 0.5 * (k3.float() @ k3.float().T + k4.float() @ k4.float().T)
    dup_ref = (sim_ref > 0.90).sum(dim=-1, dtype=torch.float32).clamp(min=1.0)
    idf_ref = torch.log(513.0 / (dup_ref + 1.0)) / math.log(513.0)
    idf_blk = compute_blockwise_self_idf(
        k3, k4, cos_dup_thresh=0.90, block_rows=96, normalize_by_log_n=True
    )
    assert float((idf_ref - idf_blk).abs().max().item()) < 1e-6


def test_utf8_span_boundary_repair_cyrillic() -> None:
    text = "Кириллический тест памяти Кальцит без разрывов UTF-8!"
    raw = np.asarray(encode_utf8_bytes(text), dtype=np.int64)
    for st in range(1, 18):
        for en in range(len(raw) - 12, len(raw)):
            repaired = trim_utf8_span_ids(raw[st:en])
            decoded = decode_utf8_bytes(repaired.tolist())
            assert "\ufffd" not in decoded


def test_cartridge_build_save_load_lexical_and_ood(tmp_path: Path) -> None:
    model = _make_tiny_model()
    corpus = (
        "Archive note: Project `ZephyrVault` uses access code X9Q4.\n"
        "Заметка архива: Станция КальцитКварц хранит ключ R7M2.\n"
        "Regular prose filler sentence describing clouds over mountains.\n"
        "Another neutral filler line about bridges and rivers in spring.\n"
        "Ordinary notes discussing weather patterns across northern plains.\n"
    )
    cart = CalciteCartridge.from_text(model, corpus, use_surprise=True, device="cpu")
    assert cart.n_chunks > 15
    assert cart.memory_mb() > 0.0

    # Save & reload bit-exact verification
    out_pt = tmp_path / "mini_cart.pt"
    cart.save(out_pt)
    loaded = CalciteCartridge.load(out_pt, device="cpu")
    assert loaded.n_chunks == cart.n_chunks
    assert loaded.n_bytes == cart.n_bytes
    assert torch.equal(loaded.k3_t, cart.k3_t)
    assert torch.equal(loaded.w_slot, cart.w_slot)

    # English entity lookup
    span_en, meta_en = loaded.retrieve_text(model, "What is the code for ZephyrVault?", lex_tau=0.45)
    assert meta_en["triggered"] is True
    assert meta_en["mode"] == "lexical"
    assert "X9Q4" in span_en

    # Russian Cyrillic entity lookup
    span_ru, meta_ru = loaded.retrieve_text(model, "Какой ключ у станции КальцитКварц?", lex_tau=0.45)
    assert meta_ru["triggered"] is True
    assert "R7M2" in span_ru
    assert "\ufffd" not in span_ru

    # Unrelated OOD query must NOT trigger
    span_ood, meta_ood = loaded.retrieve_text(
        model, "Completely unrelated submarine propulsion telemetry query", lex_tau=0.75
    )
    assert meta_ood["triggered"] is False
    assert span_ood == ""


def test_cartridge_semantic_head_hybrid_roundtrip(tmp_path: Path) -> None:
    model = _make_tiny_model()
    head = CalciteSemanticHead(d_in=model.cfg.d_model, d_out=64, n_heads=4, d_ff=128).eval()
    head_pt = tmp_path / "sem_head.pt"
    torch.save(
        {
            "arm": "unit_test_head",
            "d_in": model.cfg.d_model,
            "d_out": 64,
            "tau_cos": 0.1,
            "state_dict": head.state_dict(),
        },
        head_pt,
    )
    loaded_head, h_meta = CalciteSemanticHead.load(head_pt, device="cpu")
    assert h_meta["arm"] == "unit_test_head"

    corpus = (
        "Alpha note: luminous orb warming our daylight sky carries token SUN9.\n"
        "Beta note: frozen crystalline mountain peak stores token ICE4.\n"
    )
    cart = CalciteCartridge.from_text(
        model, corpus, semantic_head=loaded_head, sem_min_chunks=3, device="cpu"
    )
    assert cart.has_semantic is True
    assert len(cart.sem_starts) >= 2

    cart_pt = tmp_path / "hybrid_cart.pt"
    cart.save(cart_pt)
    reloaded = CalciteCartridge.load(cart_pt, device="cpu")
    assert reloaded.has_semantic is True

    # Force lexical miss with high lex_tau and confirm semantic fallback fires cleanly
    span, meta = reloaded.retrieve_text(
        model,
        "bright star in the daytime sky",
        semantic_head=loaded_head,
        lex_tau=99.0,
        sem_tau=-1.0,
    )
    assert meta["triggered"] is True
    assert meta["mode"] == "semantic"
    assert len(span) > 0


def test_cli_build_and_query_cartridge_json(tmp_path: Path, capsys) -> None:
    torch.manual_seed(11)
    cfg = build_tier_config("S1_5M", smoke=True, use_fast_kernels=False)
    base = CalciteLM(cfg).cpu().float().eval()
    apply_ternary_qat(base)
    packed = pack_model_2bit_lut(base).eval()
    ckpt = tmp_path / "synth_v7_2bit_lut.pt"
    torch.save(
        {
            "cfg": cfg.to_dict(),
            "state_dict": packed.state_dict(),
            "packed_2bit_lut": True,
            "packed_int8_engram": False,
        },
        ckpt,
    )

    doc = tmp_path / "facts.md"
    doc.write_text(
        "Archive record: Starport HyperionDock holds vault passkey V8K3.\n"
        "General background notes about tides, wind, and coastal navigation.\n"
        "Additional background paragraph describing forest trails and cedar trees.\n",
        encoding="utf-8",
    )
    cart_pt = tmp_path / "facts_cart.pt"

    rc = infer_main(
        [
            "--ckpt",
            str(ckpt),
            "--device",
            "cpu",
            "--no-accelerate",
            "--build-cartridge",
            str(doc),
            "--cartridge-out",
            str(cart_pt),
            "--json",
        ]
    )
    assert rc == 0
    build_out = json.loads(capsys.readouterr().out)
    assert cart_pt.is_file()
    assert build_out["cartridge"]["n_chunks"] > 10
    assert build_out["cartridge"]["source_files"] == 1

    rc = infer_main(
        [
            "--ckpt",
            str(ckpt),
            "--device",
            "cpu",
            "--no-accelerate",
            "--cartridge",
            str(cart_pt),
            "--cartridge-tau",
            "0.45",
            "--prompt",
            "What is the passkey for HyperionDock?",
            "--max-new-bytes",
            "12",
            "--json",
        ]
    )
    assert rc == 0
    q_out = json.loads(capsys.readouterr().out)
    res = q_out["result"]
    assert res["cartridge"]["triggered"] is True
    assert res["cartridge"]["mode"] == "lexical"
    assert res["generated_bytes"] == 12
