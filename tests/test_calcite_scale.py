"""
Scale Training Infrastructure Tests (`tests/test_calcite_scale.py`):
- `ShardedByteStream` O(1) Feistel permutation & exact state_dict resume.
- Selective activation checkpointing (`mlp` / `full`) gradient parity.
- `MuonAdamWHybrid` + `DistributedMuonWrapper` + `WSDLRSchedule` + `compute_wsd_lrs`.
- Length-sorted microbatching (`sort_batch_by_spacebyte_chunks`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from calcite import CalciteLM, build_tier_config
from calcite.optim import WSDLRSchedule, apply_lrs, compute_wsd_lrs, make_optimizer
from calcite.training import (
    DistContext,
    DistributedMuonWrapper,
    ShardedByteStream,
    enable_activation_checkpointing,
    sort_batch_by_spacebyte_chunks,
)


def test_01_sharded_byte_stream_resume_and_bounded_cache(tmp_path: Path) -> None:
    """`ShardedByteStream` produces identical batches after checkpoint/resume with bounded open shards."""
    shards = []
    rng = np.random.default_rng(7)
    for dom, idx in (("en_edu", 0), ("en_edu", 1), ("code_py", 0)):
        sub = tmp_path / dom
        sub.mkdir(exist_ok=True)
        arr = rng.integers(35, 125, size=4096, dtype=np.uint16)
        sp = sub / f"{dom}_{idx:04d}.u16.bin"
        arr.tofile(str(sp))
        shards.append({"path": sp.relative_to(tmp_path).as_posix(), "domain": dom, "tokens": int(arr.size)})

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"shards": shards, "domain_weights": {"en_edu": 0.7, "code_py": 0.3}}),
        encoding="utf-8",
    )

    s1 = ShardedByteStream(manifest, seq_len=64, global_batch_size=8, seed=2026, max_open_shards=2)
    b0 = s1.next_batch()
    snap = s1.state_dict()
    b1 = s1.next_batch()
    b2 = s1.next_batch()
    assert s1.open_shard_handles <= 2

    s2 = ShardedByteStream(manifest, seq_len=64, global_batch_size=8, seed=2026, max_open_shards=2)
    s2.load_state_dict(snap)
    b1_r = s2.next_batch()
    b2_r = s2.next_batch()
    assert torch.equal(b1[0], b1_r[0]) and torch.equal(b1[1], b1_r[1])
    assert torch.equal(b2[0], b2_r[0]) and torch.equal(b2[1], b2_r[1])
    assert not torch.equal(b0[0], b1[0])


@pytest.mark.parametrize("ckpt_mode", ["mlp", "full"])
def test_02_activation_checkpointing_grad_parity(ckpt_mode: str) -> None:
    """Selective activation checkpointing matches eager forward & backward gradients to < 1e-5."""
    torch.manual_seed(11)
    cfg = build_tier_config("S1_5M", smoke=True, use_fast_kernels=False)
    m_ref = CalciteLM(cfg).train()
    m_ck = CalciteLM(cfg).train()
    m_ck.load_state_dict(m_ref.state_dict(), strict=True)
    enable_activation_checkpointing(m_ck, mode=ckpt_mode)

    xb = torch.randint(3, 128, (2, 64), dtype=torch.long)
    yb = torch.randint(3, 128, (2, 64), dtype=torch.long)

    y_ref = m_ref(xb)
    F.cross_entropy(y_ref.transpose(1, 2), yb).backward()

    y_ck = m_ck(xb)
    F.cross_entropy(y_ck.transpose(1, 2), yb).backward()

    assert (y_ref - y_ck).abs().max().item() < 1e-6
    for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_ck.named_parameters()):
        if p1.grad is not None:
            assert p2.grad is not None, f"Missing grad for {n1}"
            assert (p1.grad - p2.grad).abs().max().item() < 1e-5, f"Grad mismatch in {n1}"


def test_03_muon_zero1_wrapper_and_wsd_schedule() -> None:
    """`DistributedMuonWrapper` (single-rank) steps cleanly and `compute_wsd_lrs` follows WSD."""
    torch.manual_seed(3)
    cfg = build_tier_config("S1_5M", smoke=True, engram_enabled=True, use_fast_kernels=False)
    model = CalciteLM(cfg).train()
    base_opt = make_optimizer(model, base_lr=1e-3, device="cpu", engram_lr_mult=5.0)
    ctx = DistContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), backend="gloo", is_distributed=False)
    opt = DistributedMuonWrapper(base_opt, ctx)

    sched = WSDLRSchedule(base_lr=1e-3, min_lr=1e-4, warmup_steps=10, decay_steps=20, total_steps=100)
    assert sched.lr_at(1) < sched.lr_at(10)
    assert abs(sched.lr_at(50) - 1e-3) < 1e-9
    assert abs(sched.lr_at(100) - 1e-4) < 1e-9

    lr_w, sm_w, dec_w = compute_wsd_lrs(
        5, total_steps=100, stack_step=25, ep1_steps=100, warmup_steps=10,
        decay_start_step=85, rewarm_steps=10, base_lr=1e-3, min_lr=1e-4, store_lr_mult_peak=2.0
    )
    assert not dec_w and sm_w == 1.0 and lr_w < 1e-3
    lr_p, sm_p, _ = compute_wsd_lrs(
        40, total_steps=100, stack_step=25, ep1_steps=100, warmup_steps=10,
        decay_start_step=85, rewarm_steps=10, base_lr=1e-3, min_lr=1e-4, store_lr_mult_peak=2.0
    )
    assert abs(lr_p - 1e-3) < 1e-9 and sm_p == 2.0
    apply_lrs(opt.opt, lr_p, sm_p)

    xb = torch.randint(3, 128, (2, 48), dtype=torch.long)
    yb = torch.randint(3, 128, (2, 48), dtype=torch.long)
    opt.zero_grad(set_to_none=True)
    F.cross_entropy(model(xb).transpose(1, 2), yb).backward()
    opt.step()
    sd = opt.state_dict()
    opt.load_state_dict(sd)


def test_04_length_sorted_microbatching() -> None:
    """`sort_batch_by_spacebyte_chunks` preserves exact row multiset."""
    xb = torch.randint(3, 128, (8, 64), dtype=torch.long)
    yb = torch.randint(3, 128, (8, 64), dtype=torch.long)
    xs, ys = sort_batch_by_spacebyte_chunks(xb, yb)
    assert xs.shape == xb.shape and ys.shape == yb.shape
    orig_rows = sorted(row.tolist() for row in xb)
    sort_rows = sorted(row.tolist() for row in xs)
    assert orig_rows == sort_rows
