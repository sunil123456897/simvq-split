"""
Unified Runner for SemEnergyBench Controls (C0-C3) + Waves 1, 2, 3.

Usage:
  python -X utf8 -u -m research.sem_energy_lab.run_wave --wave all_12 --steps 1000 --seed 2026
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .bench import RESULTS_DIR, build_or_load_benchmark, cuda_cleanup, evaluate_model_on_bench
from .common import (
    ByteSpanEncoder,
    C0Char3gramControl,
    C1PureDPARModel,
    C2PureDPBiLMModel,
    C3BackpropDiscrimModel,
    CleanTrainingStream,
    train_backprop_arm,
)
from .wave1_models import (
    B2MPFMinimalFaultModel,
    B3FreeEnergyPureDPFPFModel,
    B6ZeroBPLSRDenseAMEqProp,
    train_b6_zero_bp,
)
from .wave2_models import (
    B1FSQPottsPLModel,
    B4OPFFactStyleFEModel,
    B5HAMUXCanvasFPFModel,
)
from .wave3_models import (
    B7MeaningFoldingCRAMModel,
    B8UnificationEngramModel,
)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_arm_result(res: dict[str, Any], seed: int, tag: str | None = None) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    name = tag or res["model"]
    out = RESULTS_DIR / f"{name}_s{seed}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    return out


def print_row(res: dict[str, Any]) -> None:
    fl = res["faultloc"]
    bi = res["belief_id"]
    bo = res["belief_ood"]
    bp = res["bridge_prose"]
    bdo = res["bridge_ood"]
    print(
        f"  {res['model']:<26s} | {res['params']/1e6:4.2f}M | "
        f"FL(p={fl['pair_acc']*100:5.1f} a={fl['auroc']:.3f} l={fl['loc_top1']*100:4.1f} "
        f"minE={fl['minimal_edit_pair']*100:5.1f}) | "
        f"BR_ID(p={bi['pair_acc']*100:4.1f} a={bi['auroc']:.3f} l={bi['loc_top1']*100:4.1f}) | "
        f"BR_OD(p={bo['pair_acc']*100:4.1f} a={bo['auroc']:.3f} ba={bo['bal_acc']*100:4.1f} q4={bo['query4_acc']*100:4.1f}) | "
        f"BRG(pr={bp['top1']*100:4.1f} od={bdo['top1']*100:4.1f})",
        flush=True,
    )


def verify_all_invariants(dev: torch.device) -> None:
    print("[Smoke-Tracer] Verifying ALL 3 Waves mathematical invariants...", flush=True)
    B, S, L = 2, 6, 32
    toks = torch.randint(3, 120, (B, S, L), device=dev)
    toks[:, :, 0] = 1
    toks[:, :, -1] = 2
    mask = torch.ones((B, S), dtype=torch.bool, device=dev)

    # C3: finite loss + live grads
    c3 = C3BackpropDiscrimModel().to(dev)
    l_c3, _ = c3.training_loss(toks, mask)
    l_c3.backward()
    assert torch.isfinite(l_c3)

    # B6a: 0 trainable autograd params + strict Lyapunov descent
    b6 = B6ZeroBPLSRDenseAMEqProp(seed=2026).to(dev)
    assert sum(1 for p in b6.parameters() if p.requires_grad) == 0
    x6 = b6.extract_span_features(toks)
    ctx6 = b6.build_directional_ctx(x6, mask)
    _, _, hist6 = b6.relax(ctx6.reshape(-1, 2 * b6.d_in) @ b6.W_ctx.T, n_steps=10, eta=0.25)
    for k in range(len(hist6) - 1):
        assert hist6[k + 1] <= hist6[k] + 1e-5
    b6.local_hebbian_step(toks, mask)

    # B3: live grads on assoc_w
    b3 = B3FreeEnergyPureDPFPFModel().to(dev)
    l3, _ = b3.training_loss(toks, mask)
    l3.backward()
    assert torch.isfinite(l3) and b3.layers[0].fe_dp.assoc_w.grad.abs().sum().item() > 0

    # B2: live grads on factor graph
    b2 = B2MPFMinimalFaultModel().to(dev)
    l2, _ = b2.training_loss(toks, mask)
    l2.backward()
    assert torch.isfinite(l2) and b2.pair_src.weight.grad.abs().sum().item() > 0

    # B1: FSQ-Potts live grads
    b1 = B1FSQPottsPLModel().to(dev)
    l1, _ = b1.training_loss(toks, mask)
    l1.backward()
    assert torch.isfinite(l1) and b1.potts_src.grad.abs().sum().item() > 0

    # B4: OPF live grads
    b4 = B4OPFFactStyleFEModel().to(dev)
    l4, _ = b4.training_loss(toks, mask)
    l4.backward()
    assert torch.isfinite(l4) and b4.P_orth.grad.abs().sum().item() > 0

    # B5: HAMUX exact analytical gradient match + monotone Lyapunov descent!
    b5 = B5HAMUXCanvasFPFModel().to(dev)
    h_t = torch.randn(B, S, b5.d_model, device=dev, dtype=torch.float32, requires_grad=True)
    x_c = torch.randn(B, S, b5.d_model, device=dev, dtype=torch.float32)
    cm = torch.ones(B, S, device=dev, dtype=torch.float32)
    cm[:, 2] = 0.0
    e_tot, _, g_ana = b5.canvas_energy_and_grad(h_t, x_c, cm, mask)
    g_auto = torch.autograd.grad(e_tot.sum(), h_t)[0]
    grad_err = (g_ana - g_auto).abs().max().item()
    assert grad_err < 1e-4, f"HAMUX grad_err={grad_err}"
    _, _, _, hist5 = b5.relax_canvas(h_t.detach(), x_c, cm, mask, n_steps=6, eta=0.35, fpf_no_grad_prefix=False)
    for k in range(len(hist5) - 1):
        assert hist5[k + 1] <= hist5[k] + 1e-5
    l5, _ = b5.training_loss(toks, mask)
    l5.backward()
    assert torch.isfinite(l5)

    # B7: exact antisymmetry of O_dir and symmetry of C_pol
    b7 = B7MeaningFoldingCRAMModel().to(dev)
    pots = b7.predict_4_potentials(b7.encoder(toks))
    assert (pots["o_dir"] + pots["o_dir"].transpose(-1, -2)).abs().max().item() < 1e-6
    assert (pots["c_pol"] - pots["c_pol"].transpose(-1, -2)).abs().max().item() < 1e-6
    l7, _ = b7.training_loss(toks, mask)
    l7.backward()
    assert torch.isfinite(l7)

    # B8: paid Engram axioms live grads
    b8 = B8UnificationEngramModel().to(dev)
    l8, _ = b8.training_loss(toks, mask)
    l8.backward()
    assert torch.isfinite(l8) and b8.engram_axioms.tables.grad.abs().sum().item() > 0

    del c3, b6, b3, b2, b1, b4, b5, b7, b8
    cuda_cleanup()
    print(f"[Smoke-Tracer] ALL 9 models passed invariants (HAMUX grad_err={grad_err:.2e})!", flush=True)


def run_controls(bench: dict[str, Any], stream: CleanTrainingStream, steps: int, batch_size: int, seed: int, dev: torch.device) -> None:
    print(f"\n=== CONTROLS C0..C3 (seed={seed}, steps={steps}, bs={batch_size}) ===", flush=True)
    res0 = evaluate_model_on_bench(C0Char3gramControl(), bench)
    res0["train"] = {"steps": 0, "elapsed_s": 0.0}
    save_arm_result(res0, seed)
    print_row(res0)

    for cls, save_enc in ((C1PureDPARModel, True), (C2PureDPBiLMModel, False), (C3BackpropDiscrimModel, False)):
        seed_all(seed)
        m = cls()
        tr = train_backprop_arm(m, stream, steps=steps, batch_size=batch_size, device=dev, log_every=250)
        res = evaluate_model_on_bench(m, bench)
        res["train"] = tr
        save_arm_result(res, seed)
        print_row(res)
        if save_enc:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(m.encoder.state_dict(), RESULTS_DIR / f"c1_encoder_s{seed}.pt")
        del m
        cuda_cleanup()


def run_wave1(bench: dict[str, Any], stream: CleanTrainingStream, steps: int, batch_size: int, seed: int, dev: torch.device) -> None:
    print(f"\n=== WAVE 1: B6a, B6b, B3, B2 (seed={seed}, steps={steps}, bs={batch_size}) ===", flush=True)
    seed_all(seed)
    b6a = B6ZeroBPLSRDenseAMEqProp(seed=seed)
    tr6a = train_b6_zero_bp(b6a, stream, steps=steps, batch_size=batch_size, device=dev, log_every=250)
    res6a = evaluate_model_on_bench(b6a, bench)
    res6a["train"] = tr6a
    save_arm_result(res6a, seed)
    print_row(res6a)
    del b6a
    cuda_cleanup()

    enc_path = RESULTS_DIR / f"c1_encoder_s{seed}.pt"
    if enc_path.exists():
        seed_all(seed)
        enc = ByteSpanEncoder(d_model=192)
        enc.load_state_dict(torch.load(enc_path, map_location="cpu", weights_only=True))
        b6b = B6ZeroBPLSRDenseAMEqProp(frozen_encoder=enc, seed=seed)
        tr6b = train_b6_zero_bp(b6b, stream, steps=steps, batch_size=batch_size, device=dev, log_every=250)
        res6b = evaluate_model_on_bench(b6b, bench)
        res6b["train"] = tr6b
        save_arm_result(res6b, seed)
        print_row(res6b)
        del b6b
        cuda_cleanup()

    seed_all(seed)
    b3 = B3FreeEnergyPureDPFPFModel()
    tr3 = train_backprop_arm(b3, stream, steps=steps, batch_size=batch_size, device=dev, log_every=250)
    for mode, tag in (("combined", "B3_FreeEnergy_PureDP_FPF"), ("pred_only", "B3_diag_pred_only"), ("fe_only", "B3_diag_fe_only")):
        b3.score_mode = mode
        r = evaluate_model_on_bench(b3, bench)
        r["model"] = tag
        r["train"] = tr3
        save_arm_result(r, seed, tag=tag)
        print_row(r)
    del b3
    cuda_cleanup()

    seed_all(seed)
    b2 = B2MPFMinimalFaultModel()
    tr2 = train_backprop_arm(b2, stream, steps=steps, batch_size=batch_size, device=dev, log_every=250)
    res2 = evaluate_model_on_bench(b2, bench)
    res2["train"] = tr2
    save_arm_result(res2, seed)
    print_row(res2)
    del b2
    cuda_cleanup()


def run_wave2(bench: dict[str, Any], stream: CleanTrainingStream, steps: int, batch_size: int, seed: int, dev: torch.device) -> None:
    print(f"\n=== WAVE 2: B1, B4, B5 (seed={seed}, steps={steps}, bs={batch_size}) ===", flush=True)
    seed_all(seed)
    b1 = B1FSQPottsPLModel()
    tr1 = train_backprop_arm(b1, stream, steps=steps, batch_size=batch_size, device=dev, log_every=250)
    res1 = evaluate_model_on_bench(b1, bench)
    res1["train"] = tr1
    save_arm_result(res1, seed)
    print_row(res1)
    del b1
    cuda_cleanup()

    seed_all(seed)
    b4 = B4OPFFactStyleFEModel()
    tr4 = train_backprop_arm(b4, stream, steps=steps, batch_size=batch_size, device=dev, log_every=250)
    for mode, tag in (("free_energy", "B4_OPF_FactStyle_FE"), ("fact_only", "B4_diag_fact_only")):
        b4.score_mode = mode
        r = evaluate_model_on_bench(b4, bench)
        r["model"] = tag
        r["train"] = tr4
        save_arm_result(r, seed, tag=tag)
        print_row(r)
    del b4
    cuda_cleanup()

    seed_all(seed)
    b5 = B5HAMUXCanvasFPFModel()
    tr5 = train_backprop_arm(b5, stream, steps=steps, batch_size=batch_size, device=dev, log_every=250)
    for mode, tag in (("combined", "B5_HAMUX_Canvas_FPF"), ("canvas_only", "B5_diag_canvas_only"), ("relax_pred_only", "B5_diag_relax_pred")):
        b5.score_mode = mode
        r = evaluate_model_on_bench(b5, bench)
        r["model"] = tag
        r["train"] = tr5
        save_arm_result(r, seed, tag=tag)
        print_row(r)
    del b5
    cuda_cleanup()


def run_wave3(bench: dict[str, Any], stream: CleanTrainingStream, steps: int, batch_size: int, seed: int, dev: torch.device) -> None:
    print(f"\n=== WAVE 3: B7, B8 (seed={seed}, steps={steps}, bs={batch_size}) ===", flush=True)
    for cls in (B7MeaningFoldingCRAMModel, B8UnificationEngramModel):
        seed_all(seed)
        m = cls()
        tr = train_backprop_arm(m, stream, steps=steps, batch_size=batch_size, device=dev, log_every=250)
        res = evaluate_model_on_bench(m, bench)
        res["train"] = tr
        save_arm_result(res, seed)
        print_row(res)
        del m
        cuda_cleanup()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", choices=["controls", "wave1", "wave2", "wave3", "all_12"], required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--clean-results", action="store_true")
    args = ap.parse_args()

    if args.clean_results and RESULTS_DIR.exists():
        for p in RESULTS_DIR.glob(f"*_s{args.seed}.json"):
            p.unlink()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bench = build_or_load_benchmark(force_rebuild=False)
    stream = CleanTrainingStream(bench, seed=args.seed)

    verify_all_invariants(dev)
    if args.wave in ("controls", "all_12"):
        run_controls(bench, stream, args.steps, args.batch_size, args.seed, dev)
    if args.wave in ("wave1", "all_12"):
        run_wave1(bench, stream, args.steps, args.batch_size, args.seed, dev)
    if args.wave in ("wave2", "all_12"):
        run_wave2(bench, stream, args.steps, args.batch_size, args.seed, dev)
    if args.wave in ("wave3", "all_12"):
        run_wave3(bench, stream, args.steps, args.batch_size, args.seed, dev)


if __name__ == "__main__":
    main()
