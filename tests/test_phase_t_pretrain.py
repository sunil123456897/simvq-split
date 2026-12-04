"""CPU-safe unit tests for Phase T1 pretrain runner (`scripts/phase_r/run_phase_t_pretrain_25m.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from calcite_v7 import CalciteV7LM, build_calcite_v7_r4_config
from scripts.phase_r.run_phase_t_pretrain_25m import (
    EpochWindowSampler,
    apply_phase_t_lrs,
    compute_phase_t_lrs,
    make_phase_t_opt,
    parse_args,
    run_pretrain,
)


def test_epoch_window_sampler_shift_disjoint_and_deterministic() -> None:
    # Monotonic synthetic memmap so 1-byte shift is exact: yb == xb + 1
    n_tok = 4096
    mm = np.arange(3, 3 + n_tok, dtype=np.uint16)
    sampler = EpochWindowSampler(mm, seq_len=32, batch_size=8, seed=2026)

    assert sampler.steps_per_epoch >= 10
    seen_ep0: set[int] = set()
    for s in range(1, sampler.steps_per_epoch + 1):
        starts = sampler.window_starts_at(s)
        for st in starts:
            assert int(st) not in seen_ep0, "Duplicate window within epoch 0!"
            seen_ep0.add(int(st))

    xb, yb = sampler.batch_at(3, "cpu")
    assert xb.shape == (8, 32) and yb.shape == (8, 32)
    assert torch.equal(yb, xb + 1), "Expected exact 1-byte shift without double-shift!"

    # Bit-exact resume at arbitrary step (including epoch 1)
    sampler_re = EpochWindowSampler(mm, seq_len=32, batch_size=8, seed=2026)
    step_ep1 = sampler.steps_per_epoch + 2
    xb1, yb1 = sampler.batch_at(step_ep1, "cpu")
    xb2, yb2 = sampler_re.batch_at(step_ep1, "cpu")
    assert torch.equal(xb1, xb2) and torch.equal(yb1, yb2)
    assert torch.equal(yb1, xb1 + 1)

    # Epoch 1 shifts byte grid offset relative to epoch 0
    st0 = sampler.window_starts_at(1)
    st1 = sampler.window_starts_at(sampler.steps_per_epoch + 1)
    assert int(st0[0]) % 32 == 0
    assert int(st1[0]) % 32 == (257 % 32)


def test_phase_t_schedule_and_store_lr_isolation() -> None:
    tot = 39177
    stack = 9794
    ep1 = 19588
    decay = 33300

    lr1, sm1, dec1 = compute_phase_t_lrs(
        1,
        total_steps=tot,
        stack_step=stack,
        ep1_steps=ep1,
        warmup_steps=500,
        decay_start_step=decay,
        rewarm_steps=50,
        base_lr=1.2e-3,
        min_lr=8.0e-5,
    )
    assert lr1 < 1.2e-3 and sm1 == 1.0 and not dec1

    # Right after G-Stack: re-warmup applies to trunk, store gets 2.0x
    lr_post, sm_post, _ = compute_phase_t_lrs(
        stack + 1,
        total_steps=tot,
        stack_step=stack,
        ep1_steps=ep1,
        warmup_steps=500,
        decay_start_step=decay,
        rewarm_steps=50,
        base_lr=1.2e-3,
        min_lr=8.0e-5,
    )
    assert 0.25 * 1.2e-3 <= lr_post < 0.35 * 1.2e-3
    assert sm_post == 2.0

    # Taper midpoint inside second half of epoch 1
    lr_mid, sm_mid, _ = compute_phase_t_lrs(
        17140,
        total_steps=tot,
        stack_step=stack,
        ep1_steps=ep1,
        warmup_steps=500,
        decay_start_step=decay,
        rewarm_steps=50,
        base_lr=1.2e-3,
        min_lr=8.0e-5,
    )
    assert abs(lr_mid - 1.2e-3) < 1e-12
    assert 1.1 < sm_mid < 1.9

    # Epoch 2 plateau & final decay
    lr_ep2, sm_ep2, dec_ep2 = compute_phase_t_lrs(
        25000,
        total_steps=tot,
        stack_step=stack,
        ep1_steps=ep1,
        warmup_steps=500,
        decay_start_step=decay,
        rewarm_steps=50,
        base_lr=1.2e-3,
        min_lr=8.0e-5,
    )
    assert abs(lr_ep2 - 1.2e-3) < 1e-12 and sm_ep2 == 1.0 and not dec_ep2

    lr_end, sm_end, dec_end = compute_phase_t_lrs(
        tot,
        total_steps=tot,
        stack_step=stack,
        ep1_steps=ep1,
        warmup_steps=500,
        decay_start_step=decay,
        rewarm_steps=50,
        base_lr=1.2e-3,
        min_lr=8.0e-5,
    )
    assert abs(lr_end - 8.0e-5) < 1e-10 and sm_end == 1.0 and dec_end

    # Optimizer store isolation + state_dict roundtrip
    cfg = build_calcite_v7_r4_config("r4_puredp_ptrv6", "S2_25M", store_max_entries=None, smoke=True)
    cfg.mem_after_swa = (0, 1, 2, 3, 4, 5)
    m = CalciteV7LM(cfg)
    opt = make_phase_t_opt(m, 1.2e-3, "cpu", with_store_group=True)
    store_groups = [pg for pg in opt.param_groups if pg.get("is_store_group")]
    assert len(store_groups) >= 1
    apply_phase_t_lrs(opt, 1.0e-3, 2.0)
    for pg in store_groups:
        assert abs(pg["lr"] - 2.0e-3) < 1e-12

    sd = opt.state_dict()
    opt2 = make_phase_t_opt(m, 1.2e-3, "cpu", with_store_group=True)
    opt2.load_state_dict(sd)


def test_phase_t_smoke_cpu_and_resume(tmp_path: Path) -> None:
    out_json = tmp_path / "smoke.json"
    out_ckpt = tmp_path / "final.pt"
    res_ckpt = tmp_path / "resume.pt"
    args1 = parse_args(
        [
            "--smoke",
            "--cpu",
            "--no-compile",
            "--max-steps",
            "8",
            "--save-every",
            "4",
            "--out-json",
            str(out_json),
            "--out-ckpt",
            str(out_ckpt),
            "--resume-ckpt",
            str(res_ckpt),
        ]
    )
    res1 = run_pretrain(args1)
    assert res1["completed"] is True
    assert res1["steps_done"] == 8
    assert res1["gstack_meta"]["live_grads_ok"] is True
    assert out_ckpt.is_file() and res_ckpt.is_file()

    # Resume for 2 more steps from saved resume checkpoint
    args2 = parse_args(
        [
            "--smoke",
            "--cpu",
            "--no-compile",
            "--resume",
            "--max-steps",
            "10",
            "--save-every",
            "2",
            "--out-json",
            str(out_json),
            "--out-ckpt",
            str(out_ckpt),
            "--resume-ckpt",
            str(res_ckpt),
        ]
    )
    res2 = run_pretrain(args2)
    assert res2["completed"] is True
    assert res2["steps_done"] == 10
    assert res2["final_metrics"]["store_diag"]["finite_logits"] is True
