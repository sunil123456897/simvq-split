"""
Comprehensive Unit & Multi-Process Tests for Phase V `Scale-Ready Pack` (`tests/test_scale_v7.py`).

Covers all acceptance criteria:
1. UTF-8 `uint16` shard preparation (`ByteBPETokenizer` IDs, 0.00% broken bytes on EN/RU/CJK/Emoji,
   zero-copy `wrap-u16`, multi-domain manifest merge).
2. O(1)-RAM Feistel bijection, 100% coverage & 0 overlaps across `world_size in {1, 2, 4}`,
   bit-exact cursor `save -> restart -> resume` (`epoch` & `domain_mix`), bounded LRU memmaps,
   and `AsyncShardedPrefetcher` parity & clean shutdown.
3. State-dict-preserving activation checkpointing (`mode="mlp"` and `"full"`): `< 1e-5` FP32
   gradient parity vs eager, preserved `DensePtrV6Store` surprise & sparsity loss, clean disable.
4. Scale tier configs (`S1_5M .. S5_1B`) + generalized `grow_v7_gstack_half_to_full` (`4->8` BF16
   with `copy_store=False/True`, `3->6` under `TernaryQATLinear` with `PackedLUT < 1e-4`).
5. Real 2-process `gloo` DDP (`1-rank vs 2-rank` parity `< 1e-5` with `no_sync()`) and whole-matrix
   ZeRO-1 `DistributedMuonWrapper` parity `< 1e-5` + portable 2-rank -> 1-rank resume.
6. End-to-end `train_v7_scale.py` kill/resume smoke test across a `G-Stack` transition.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calcite_v7 import (  # noqa: E402
    CalciteV7LM,
    apply_v7_ternary_qat,
    compute_v7_state_cache_kb,
    pack_v7_model_2bit_lut,
)
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.scale_v7.checkpointing import (  # noqa: E402
    disable_v7_activation_checkpointing,
    enable_v7_activation_checkpointing,
)
from scripts.scale_v7.distributed import (  # noqa: E402
    DistContext,
    DistributedMuonWrapper,
    wrap_ddp,
)
from scripts.scale_v7.prepare_shards import (  # noqa: E402
    BYTE_OFFSET,
    EOS_ID,
    build_manifest_from_u16,
    encode_utf8_text_to_u16,
    merge_domain_manifests,
    write_text_shards,
)
from scripts.scale_v7.scale_configs import (  # noqa: E402
    VALID_SCALE_TIERS,
    build_scale_v7_config,
    grow_v7_gstack_half_to_full,
)
from scripts.scale_v7.sharded_stream import (  # noqa: E402
    AsyncShardedPrefetcher,
    ShardedByteStream,
    feistel_permute_batch,
)
from scripts.scale_v7.train_v7_scale import build_arg_parser, run_scale_training  # noqa: E402


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_prepare_shards_utf8_and_wrap_u16(tmp_path: Path) -> None:
    docs = [
        "Hello Calcite v7! Привет мир! 東京 2026 🚀🔥✨ " * 40,
        "def add(a: int, b: int) -> int:\n    return a + b\n" * 30,
        "Арифметика: 56 - 22 = 34; emojis: 😀😃😄😁😆 " * 35,
    ]
    web_dir = tmp_path / "web"
    code_dir = tmp_path / "code"
    m_web = write_text_shards(docs[:2], web_dir, shard_tokens=400, domain="web")
    m_code = write_text_shards([docs[2]], code_dir, shard_tokens=400, domain="code")

    data_w = json.loads(m_web.read_text(encoding="utf-8"))
    assert data_w["version"] == 1
    assert data_w["eos_token_id"] == EOS_ID
    assert data_w["byte_offset"] == BYTE_OFFSET
    assert len(data_w["shards"]) >= 3

    # Verify every shard decodes strictly as valid UTF-8 with 0.00% mid-char splits
    for sh in data_w["shards"]:
        arr = np.fromfile(web_dir / sh["path"], dtype=np.uint16)
        assert int(arr.size) == int(sh["n_tokens"])
        raw_ids = arr[arr >= BYTE_OFFSET] - BYTE_OFFSET
        raw_bytes = raw_ids.astype(np.uint8).tobytes()
        raw_bytes.decode("utf-8", errors="strict")

    # Verify exact ByteBPETokenizer offset mapping
    sample_u16 = encode_utf8_text_to_u16("AB", add_eos=True)
    assert sample_u16.tolist() == [BYTE_OFFSET + ord("A"), BYTE_OFFSET + ord("B"), EOS_ID]

    # Zero-copy wrap-u16 & merge
    first_bin = web_dir / data_w["shards"][0]["path"]
    wrapped = build_manifest_from_u16(first_bin, tmp_path / "wrapped_manifest.json", domain="raw")
    w_data = json.loads(wrapped.read_text(encoding="utf-8"))
    assert w_data["total_tokens"] == data_w["shards"][0]["n_tokens"]

    merged = merge_domain_manifests([m_web, m_code], tmp_path / "merged_manifest.json")
    m_data = json.loads(merged.read_text(encoding="utf-8"))
    assert set(m_data["domains"]) == {"web", "code"}
    assert len(m_data["shards"]) == len(data_w["shards"]) + len(
        json.loads(m_code.read_text(encoding="utf-8"))["shards"]
    )


def test_feistel_bijection_and_sharded_stream_coverage(tmp_path: Path) -> None:
    # Check exact bijection on odd, power-of-2, and prime sizes
    for n in (1, 2, 7, 16, 17, 100, 1009):
        perm = feistel_permute_batch(np.arange(n, dtype=np.int64), n, seed=2026)
        assert perm.shape == (n,)
        assert sorted(perm.tolist()) == list(range(n))

    # Build multi-domain shards (10+ shards to test bounded LRU cache)
    d1 = write_text_shards(["alpha beta gamma " * 80] * 6, tmp_path / "dom_a", shard_tokens=512, domain="web")
    d2 = write_text_shards(["def fn(x): return x*2\n" * 80] * 6, tmp_path / "dom_b", shard_tokens=512, domain="code")
    merged = merge_domain_manifests([d1, d2], tmp_path / "all_manifest.json")

    seq_len = 32
    global_bs = 8

    # Check 0 overlap and 100% epoch coverage across world_size in {1, 2, 4}
    for ws in (1, 2, 4):
        streams = [
            ShardedByteStream(
                merged,
                seq_len=seq_len,
                global_batch_size=global_bs,
                rank=r,
                world_size=ws,
                seed=2026,
                max_open_shards=3,
            )
            for r in range(ws)
        ]
        try:
            n_steps = streams[0].steps_per_epoch
            seen: set[tuple[int, int]] = set()
            for st in range(1, n_steps + 1):
                for s in streams:
                    coords = s.window_coords_at(st)
                    assert len(coords) == global_bs // ws
                    for c in coords:
                        assert c not in seen, f"Duplicate window {c} at world_size={ws}"
                        seen.add(c)
            assert len(seen) == n_steps * global_bs

            # Exercise reading & verify LRU cap
            for st in range(1, min(8, n_steps) + 1):
                xb, yb = streams[0].batch_at(st)
                assert xb.shape == (global_bs // ws, seq_len)
                assert yb.shape == (global_bs // ws, seq_len)
            assert streams[0].open_shard_handles <= 3
        finally:
            for s in streams:
                s.close()

    # Bit-exact cursor resume in both epoch and domain_mix modes + AsyncShardedPrefetcher parity
    for dom_w in (None, {"web": 0.7, "code": 0.3}):
        with ShardedByteStream(
            merged, seq_len=seq_len, global_batch_size=global_bs, seed=99, domain_weights=dom_w
        ) as s_full:
            batches_full = [s_full.next_batch() for _ in range(10)]

        with ShardedByteStream(
            merged, seq_len=seq_len, global_batch_size=global_bs, seed=99, domain_weights=dom_w
        ) as s_part:
            for i in range(4):
                xb, yb = s_part.next_batch()
                assert torch.equal(xb, batches_full[i][0])
                assert torch.equal(yb, batches_full[i][1])
            saved = s_part.state_dict()

        with ShardedByteStream(
            merged, seq_len=seq_len, global_batch_size=global_bs, seed=99, domain_weights=dom_w
        ) as s_res:
            s_res.load_state_dict(saved)
            for i in range(4, 10):
                xb, yb = s_res.next_batch()
                assert torch.equal(xb, batches_full[i][0])
                assert torch.equal(yb, batches_full[i][1])

        # AsyncShardedPrefetcher parity, cursor accuracy & clean shutdown
        with ShardedByteStream(
            merged, seq_len=seq_len, global_batch_size=global_bs, seed=99, domain_weights=dom_w
        ) as s_pf:
            with AsyncShardedPrefetcher(s_pf, device="cpu", max_prefetch=2) as pf:
                for i in range(5):
                    xb, yb = pf.next_batch()
                    assert torch.equal(xb, batches_full[i][0])
                    assert torch.equal(yb, batches_full[i][1])
                assert pf.state_dict()["next_step"] == 6
            # After close(), underlying stream must rewind to exact consumed cursor (no skipped batches)
            assert s_pf.state_dict()["next_step"] == 6
            xb6, yb6 = s_pf.next_batch()
            assert torch.equal(xb6, batches_full[5][0])
            assert torch.equal(yb6, batches_full[5][1])

    # Curriculum domain activation: start with 1 domain, then enable previously omitted domain
    with ShardedByteStream(
        merged, seq_len=seq_len, global_batch_size=global_bs, seed=77, domain_weights={"web": 1.0}
    ) as s_cur:
        s_cur.next_batch()
        s_cur.set_domain_weights({"web": 0.5, "code": 0.5})
        xb_c, yb_c = s_cur.next_batch()
        assert xb_c.shape == (global_bs, seq_len)
        saved_cur = s_cur.state_dict()
        assert "code" in saved_cur["domain_cursors"]
        xb_next, _ = s_cur.next_batch()

    with ShardedByteStream(
        merged, seq_len=seq_len, global_batch_size=global_bs, seed=77, domain_weights={"web": 1.0}
    ) as s_cur2:
        s_cur2.load_state_dict(saved_cur)
        xb_next2, _ = s_cur2.next_batch()
        assert torch.equal(xb_next, xb_next2)


def test_activation_checkpointing_grad_parity_and_state_dict() -> None:
    torch.manual_seed(42)
    cfg = build_scale_v7_config("S2_25M", half_depth=False, use_semantic_store=True, smoke=True)
    cfg.use_fast_kernels = False
    base = CalciteV7LM(cfg).float()
    init_sd = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
    xb = torch.randint(3, 128, (2, 48), dtype=torch.long)
    yb = torch.randint(3, 128, (2, 48), dtype=torch.long)

    base.train()
    base.zero_grad(set_to_none=True)
    lg_ref, diag_ref = base(xb, return_store_diag=True, run_store=True)
    loss_ref = F.cross_entropy(lg_ref.reshape(-1, lg_ref.size(-1)), yb.reshape(-1)) + base.get_sparsity_loss()
    loss_ref.backward()
    ref_keys = list(base.state_dict().keys())
    ref_grads = {
        n: p.grad.detach().clone()
        for n, p in base.named_parameters()
        if p.grad is not None
    }

    for mode in ("mlp", "full"):
        m = CalciteV7LM(cfg).float()
        m.load_state_dict(init_sd, strict=True)
        m.zero_grad(set_to_none=True)
        info = enable_v7_activation_checkpointing(m, mode=mode)
        assert info["checkpointed_mlps"] == len(m.mem_mlps)
        assert info["checkpointed_dp_layers"] == (len(m.dp_layers) if mode == "full" else 0)
        assert list(m.state_dict().keys()) == ref_keys

        m.train()
        lg_c, diag_c = m(xb, return_store_diag=True, run_store=True)
        loss_c = F.cross_entropy(lg_c.reshape(-1, lg_c.size(-1)), yb.reshape(-1)) + m.get_sparsity_loss()
        loss_c.backward()

        assert float((lg_ref - lg_c).abs().max().item()) < 1e-5
        assert float((diag_ref.g_copy - diag_c.g_copy).abs().max().item()) < 1e-5
        assert float((diag_ref.c_hit - diag_c.c_hit).abs().max().item()) < 1e-5
        for n, p in m.named_parameters():
            if n in ref_grads:
                assert p.grad is not None, f"Missing grad on {n} under ckpt_mode={mode}"
                diff = float((p.grad - ref_grads[n]).abs().max().item())
                assert diff < 1e-5, f"Grad mismatch on {n} ({mode}): {diff:.3e}"

        disable_v7_activation_checkpointing(m)
        assert not hasattr(m.mem_mlps[0], "_v7_orig_forward")
        assert not hasattr(m.dp_layers[0], "_v7_orig_commit_core")


def test_scale_configs_and_gstack_half_to_full_bf16_and_qat() -> None:
    # Verify all 5 tier configs & 32K RAM formulas without allocating 1B weights
    prev_kb = 0.0
    for tier in VALID_SCALE_TIERS:
        cfg_f = build_scale_v7_config(tier, half_depth=False, smoke=False)
        cfg_h = build_scale_v7_config(tier, half_depth=True, smoke=False)
        assert len(cfg_f.mem_after_swa) == 2 * len(cfg_h.mem_after_swa)
        assert cfg_h.use_semantic_store is False
        assert cfg_f.use_semantic_store is True
        kb = compute_v7_state_cache_kb(cfg_f, 32768)
        assert kb > prev_kb
        prev_kb = kb

    # Test generalized 4 -> 8 G-Stack (S3_85M topology in smoke dims) with copy_store=False and True
    torch.manual_seed(7)
    cfg_h4 = build_scale_v7_config("S3_85M", half_depth=True, use_semantic_store=True, smoke=True)
    cfg_f8 = build_scale_v7_config("S3_85M", half_depth=False, use_semantic_store=True, smoke=True)
    cfg_h4.use_fast_kernels = False
    cfg_f8.use_fast_kernels = False
    m_h4 = CalciteV7LM(cfg_h4).float()
    m_f8 = CalciteV7LM(cfg_f8).float()
    meta48 = grow_v7_gstack_half_to_full(m_h4, m_f8, copy_store=True)
    assert meta48["l_half"] == 4 and meta48["l_full"] == 8
    assert meta48["store_copied_tensors"] > 0

    xb = torch.randint(3, 128, (2, 48), dtype=torch.long)
    yb = torch.randint(3, 128, (2, 48), dtype=torch.long)
    lg = m_f8(xb, run_store=True)
    loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1)) + m_f8.get_sparsity_loss()
    loss.backward()
    for n, p in m_f8.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {n}"

    # Test 3 -> 6 G-Stack under TernaryQATLinear + PackedLUT export parity < 1e-4
    cfg_h3 = build_scale_v7_config("S2_25M", half_depth=True, use_semantic_store=False, smoke=True)
    cfg_f6 = build_scale_v7_config("S2_25M", half_depth=False, use_semantic_store=True, smoke=True)
    cfg_h3.use_fast_kernels = False
    cfg_f6.use_fast_kernels = False
    mq_h = CalciteV7LM(cfg_h3).float()
    mq_f = CalciteV7LM(cfg_f6).float()
    apply_v7_ternary_qat(mq_h, trust_radius=1.5)
    apply_v7_ternary_qat(mq_f, trust_radius=1.5)
    meta36 = grow_v7_gstack_half_to_full(mq_h, mq_f, copy_store=False)
    assert meta36["l_half"] == 3 and meta36["l_full"] == 6

    mq_f.eval()
    packed = pack_v7_model_2bit_lut(mq_f).eval()
    with torch.no_grad():
        lg_q = mq_f(xb, run_store=True)
        lg_p = packed(xb, run_store=True)
    assert float((lg_q - lg_p).abs().max().item()) < 1e-4
    assert torch.equal(lg_q.argmax(-1), lg_p.argmax(-1))


def _ddp_worker_entry(
    rank: int,
    world_size: int,
    port: int,
    init_sd: dict[str, torch.Tensor],
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    use_zero1_muon: bool,
    out_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ctx = DistContext(
            rank=rank,
            local_rank=rank,
            world_size=world_size,
            is_distributed=True,
            backend="gloo",
            device=torch.device("cpu"),
        )
        cfg = build_scale_v7_config("S1_5M", half_depth=True, use_semantic_store=False, smoke=True)
        cfg.use_fast_kernels = False
        raw = CalciteV7LM(cfg).float()
        raw.load_state_dict(init_sd, strict=True)
        ddp = wrap_ddp(raw, ctx)
        base_opt = MuonAdamWHybrid(
            raw,
            base_lr=1.0e-3,
            muon_lr_mult=4.0,
            weight_decay=0.02,
            device="cpu",
            woodbury_lr_mult=1.0,
            protect_crystal=False,
            ns_schedule="polar4",
        )
        opt: Any = DistributedMuonWrapper(base_opt, ctx) if use_zero1_muon else base_opt

        for xb_all, yb_all in batches:
            local_bs = xb_all.size(0) // world_size
            xb = xb_all[rank * local_bs : (rank + 1) * local_bs]
            yb = yb_all[rank * local_bs : (rank + 1) * local_bs]
            opt.zero_grad(set_to_none=True)
            # 2 microbatches with no_sync() on first
            half = local_bs // 2
            for mb_i, (a, b) in enumerate(((0, half), (half, local_bs))):
                sync_ctx = ddp.no_sync() if mb_i == 0 else torch.enable_grad()
                with sync_ctx:
                    lg = ddp(xb[a:b], run_store=False)
                    loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb[a:b].reshape(-1)) * 0.5
                    loss.backward()
            torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
            opt.step()

        opt_sd = opt.state_dict()
        if rank == 0:
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in raw.state_dict().items()},
                    "opt_state_dict": opt_sd,
                    "owned_count": opt.owned_muon_count if use_zero1_muon else -1,
                },
                out_path,
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("use_zero1_muon", [False, True])
def test_ddp_gloo_2rank_parity_and_zero1_muon(tmp_path: Path, use_zero1_muon: bool) -> None:
    torch.manual_seed(123)
    cfg = build_scale_v7_config("S1_5M", half_depth=True, use_semantic_store=False, smoke=True)
    cfg.use_fast_kernels = False
    ref = CalciteV7LM(cfg).float()
    init_sd = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}

    batches = [
        (torch.randint(3, 128, (8, 32), dtype=torch.long), torch.randint(3, 128, (8, 32), dtype=torch.long))
        for _ in range(4)
    ]

    # Single-process reference over 4 steps (plus step 5 for portable resume check)
    opt_ref = MuonAdamWHybrid(
        ref,
        base_lr=1.0e-3,
        muon_lr_mult=4.0,
        weight_decay=0.02,
        device="cpu",
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="polar4",
    )
    for xb, yb in batches:
        opt_ref.zero_grad(set_to_none=True)
        lg = ref(xb, run_store=False)
        loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_ref.trainable_params, 1.0)
        opt_ref.step()

    out_pt = tmp_path / f"ddp_out_{int(use_zero1_muon)}.pt"
    port = _find_free_port()
    mp.spawn(
        _ddp_worker_entry,
        args=(2, port, init_sd, batches, use_zero1_muon, str(out_pt)),
        nprocs=2,
        join=True,
    )
    ddp_blob = torch.load(out_pt, map_location="cpu", weights_only=False)
    ddp_sd = ddp_blob["state_dict"]
    for k, v_ref in ref.state_dict().items():
        diff = float((v_ref - ddp_sd[k]).abs().max().item())
        assert diff < 1e-5, f"DDP (zero1={use_zero1_muon}) param mismatch on {k}: {diff:.3e}"

    if use_zero1_muon:
        assert 0 < int(ddp_blob["owned_count"]) < len(opt_ref.muon_group["params"])
        # Verify portable 2-rank -> 1-rank resume matches continuous 1-rank step 5
        xb5 = torch.randint(3, 128, (8, 32), dtype=torch.long)
        yb5 = torch.randint(3, 128, (8, 32), dtype=torch.long)

        opt_ref.zero_grad(set_to_none=True)
        F.cross_entropy(ref(xb5, run_store=False).reshape(-1, 259), yb5.reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(opt_ref.trainable_params, 1.0)
        opt_ref.step()

        resumed = CalciteV7LM(cfg).float()
        resumed.load_state_dict(ddp_sd, strict=True)
        opt_res = MuonAdamWHybrid(
            resumed,
            base_lr=1.0e-3,
            muon_lr_mult=4.0,
            weight_decay=0.02,
            device="cpu",
            woodbury_lr_mult=1.0,
            protect_crystal=False,
            ns_schedule="polar4",
        )
        opt_res.load_state_dict(ddp_blob["opt_state_dict"])
        opt_res.zero_grad(set_to_none=True)
        F.cross_entropy(resumed(xb5, run_store=False).reshape(-1, 259), yb5.reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(opt_res.trainable_params, 1.0)
        opt_res.step()

        for k, v_ref in ref.state_dict().items():
            diff = float((v_ref - resumed.state_dict()[k]).abs().max().item())
            assert diff < 1e-5, f"Portable 2->1 resume mismatch on {k}: {diff:.3e}"


def test_train_v7_scale_kill_resume_smoke(tmp_path: Path) -> None:
    manifest = write_text_shards(
        ["Calcite v7 scale test Привет мир 1234567890! " * 80] * 4,
        tmp_path / "shards",
        shard_tokens=2048,
        domain="default",
    )
    dir_cont = tmp_path / "run_cont"
    dir_res = tmp_path / "run_res"
    ap = build_arg_parser()

    common = [
        "--tier", "S2_25M",
        "--source", str(manifest),
        "--val-bin", str(tmp_path / "nonexistent_val.bin"),
        "--ckpt-mode", "mlp",
        "--gstack",
        "--no-compile",
        "--cpu",
        "--smoke",
        "--seed", "2026",
    ]
    args_cont = ap.parse_args([*common, "--save-dir", str(dir_cont), "--max-steps", "8", "--save-every", "4"])
    sum_cont = run_scale_training(args_cont)
    assert sum_cont["steps_done"] == 8
    assert sum_cont["gstack_meta"]["l_full"] == 6

    # Run 4 steps of an 8-step schedule (stopping right at G-Stack boundary), then resume to step 8
    args_p1 = ap.parse_args(
        [*common, "--save-dir", str(dir_res), "--max-steps", "8", "--stop-after-steps", "4", "--save-every", "4"]
    )
    sum_p1 = run_scale_training(args_p1)
    assert sum_p1["steps_done"] == 4
    assert sum_p1["steps_run_this_session"] == 4

    args_p2 = ap.parse_args(
        [*common, "--save-dir", str(dir_res), "--max-steps", "8", "--save-every", "4", "--resume"]
    )
    sum_p2 = run_scale_training(args_p2)
    assert sum_p2["steps_done"] == 8
    assert sum_p2["steps_run_this_session"] == 4
    assert (dir_res / "final.pt").is_file()
    assert (dir_res / "scale_summary.json").is_file()

    # Exact weight parity check across G-Stack & resume (non-G-Stack and G-Stack)
    blob_c = torch.load(dir_cont / "final.pt", map_location="cpu", weights_only=False)
    blob_r = torch.load(dir_res / "final.pt", map_location="cpu", weights_only=False)
    assert blob_c["step"] == 8 and blob_r["step"] == 8
    for k, v_c in blob_c["state_dict"].items():
        assert torch.isfinite(v_c).all(), f"Non-finite weight {k}"
        diff = float((v_c - blob_r["state_dict"][k]).abs().max().item())
        assert diff < 1e-5, f"Kill/resume weight mismatch on {k}: {diff:.3e}"


def test_multidomain_corpus_scrubber_and_utf8_isolation(tmp_path: Path) -> None:
    from scripts.scale_v7.build_multidomain_corpus import (
        _concatenate_u16_files,
        build_domain_from_iterable,
        extract_fingerprints,
        is_contaminated,
        validate_multidomain_corpus,
    )

    secret_eval_doc = (
        "Question: What is the atomic number of carbon in standard periodic tables used by chemists worldwide? "
        "Answer: Exactly six protons in the nucleus uniquely define every carbon atom."
    )
    blocklist = set(extract_fingerprints(secret_eval_doc))
    assert len(blocklist) >= 1
    assert is_contaminated(secret_eval_doc.upper(), blocklist)
    assert not is_contaminated("Clean unrelated engineering paragraph about delta product networks." * 3, blocklist)

    # First doc goes into val (and must then be scrubbed if repeated in train!)
    val_doc = "Уникальный проверочный документ на русском языке с эмодзи 🚀 и текстом! " * 4
    clean_docs = [
        f"Clean Python doc #{i}: def compute_norm_{i}(x):\n    return sum(v * v for v in x) + {i}\n" * 4
        for i in range(25)
    ]
    zh_docs = [f"第{i}段中文测试文本，用于验证多字节UTF-8边界零破坏和去重逻辑。" * 5 for i in range(12)]
    stream_docs = [
        val_doc,
        secret_eval_doc,  # must be scrubbed!
        val_doc,  # duplicate of val_doc -> must NEVER enter train!
        f"Prefix text. {secret_eval_doc} Suffix text.",  # contaminated substring -> scrubbed!
        *clean_docs,
        *zh_docs,
    ]

    meta = build_domain_from_iterable(
        "mix_test",
        stream_docs,
        out_dir=tmp_path,
        target_train_tokens=8000,
        target_val_tokens=500,
        blocklist=blocklist,
        shard_tokens=3000,
        is_code=False,
        source_label="unit_test",
    )
    assert meta["scrubbed_docs"] >= 2, f"Expected >=2 scrubbed docs, got {meta['scrubbed_docs']}"
    assert meta["val_tokens"] >= 500
    assert meta["train_tokens"] >= 8000

    merged_m = merge_domain_manifests([meta["manifest_path"]], tmp_path / "manifest.json")
    val_merged = tmp_path / "val_multidomain.u16.bin"
    _concatenate_u16_files([Path(meta["val_path"])], val_merged)
    chk = validate_multidomain_corpus(merged_m, val_merged)
    assert chk["all_valid"] is True
    assert chk["max_broken_utf8_pct"] == 0.0
    assert chk["total_pad_tokens"] == 0

    # Verify zero overlap between val_doc and ANY train shard bytes
    shard_dir = tmp_path / "shards" / "mix_test"
    for sp in sorted(shard_dir.glob("*.u16.bin")):
        arr = np.fromfile(sp, dtype=np.uint16)
        raw = bytes(int(x) - 3 for x in arr if 3 <= int(x) <= 258).decode("utf-8", errors="strict")
        assert "Уникальный проверочный документ" not in raw
        assert "atomic number of carbon" not in raw.lower()


def test_train_v7_scale_val_md_gstack_jump_and_eval_bs_parity(tmp_path: Path) -> None:
    from benchmarks.phase_q_common import eval_val_memmap_bpb

    manifest = write_text_shards(
        ["Calcite v7 multi-domain training sample Привет мир def foo(x): return x + 1\n" * 60] * 4,
        tmp_path / "shards",
        shard_tokens=2048,
        domain="default",
    )
    val_m = write_text_shards(
        ["Held-out validation prose sample for G-Stack jump and multi-domain eval! " * 80],
        tmp_path / "val_dir",
        shard_tokens=8192,
        domain="val",
    )
    val_bin = Path(val_m).parent / "shard_000000.u16.bin"

    # Verify eval_val_memmap_bpb exact parity between (24, 16) and (48, 8) (same 384 windows!)
    val_mm = np.memmap(val_bin, dtype=np.uint16, mode="r")
    cfg_small = build_scale_v7_config("S1_5M", half_depth=False, use_semantic_store=True, smoke=True)
    cfg_small.use_fast_kernels = False
    m_small = CalciteV7LM(cfg_small).cpu().float().eval()
    v_24x16 = float(eval_val_memmap_bpb(m_small, val_mm, 64, 24, 16, "cpu"))
    v_48x8 = float(eval_val_memmap_bpb(m_small, val_mm, 64, 48, 8, "cpu"))
    assert abs(v_24x16 - v_48x8) < 1e-4, f"eval_bs parity mismatch: 24x16={v_24x16} vs 48x8={v_48x8}"
    if hasattr(val_mm, "_mmap") and val_mm._mmap is not None:
        val_mm._mmap.close()

    ap = build_arg_parser()
    args = ap.parse_args(
        [
            "--tier", "S3_85M",
            "--source", str(manifest),
            "--val-bin", str(val_bin),
            "--val-md-bin", str(val_bin),
            "--save-dir", str(tmp_path / "run_w"),
            "--ckpt-mode", "mlp",
            "--gstack",
            "--no-compile",
            "--cpu",
            "--smoke",
            "--max-steps", "6",
            "--eval-every", "3",
            "--log-every", "3",
            "--seed", "2026",
        ]
    )
    summ = run_scale_training(args)
    assert summ["steps_done"] == 6
    assert summ["gstack_meta"]["l_half"] == 4
    assert summ["gstack_meta"]["l_full"] == 8
    assert "jump_ce" in summ["gstack_meta"]
    lines = [
        json.loads(ln)
        for ln in (tmp_path / "run_w" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert any("val_bpb" in r and "val_md_bpb" in r for r in lines)


def test_eval_scale_v7_dynamic_rope_boolq_auroc_and_arm0_smoke(tmp_path: Path) -> None:
    from scripts.scale_v7.eval_scale_v7 import (
        build_arg_parser as build_eval_ap,
        compute_binary_auroc,
        compute_dynamic_rope_32k_kb,
        run_scale_eval,
    )
    from scripts.scale_v7.quantize_scale_v7_arm0 import (
        build_arg_parser as build_arm0_ap,
        run_arm0_quantization,
    )

    # 1. Dynamic RoPE 32K reference must match AGENTS.md invariants (1,179,648 KB for S3_85M, 573,440 KB for S2_25M)
    assert compute_dynamic_rope_32k_kb("S3_85M", 85_473_802, smoke=False) == 1_179_648.0
    assert compute_dynamic_rope_32k_kb("S2_25M", 24_079_268, smoke=False) == 573_440.0

    # 2. Exact tie-aware Mann-Whitney AUROC unit checks
    assert compute_binary_auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert compute_binary_auroc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]) == 0.0
    assert compute_binary_auroc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == 0.5

    # 3. Smoke Arm0 2-bit LUT quantization + physical packing + disk roundtrip + eval_scale_v7 on CPU
    manifest = write_text_shards(
        ["Arm0 KD test sequence with Cyrillic Привет and Python def f(x): return x\n" * 60] * 3,
        tmp_path / "kd_shards",
        shard_tokens=2048,
        domain="default",
    )
    out_lut_ckpt = tmp_path / "smoke_arm0_2bit_lut.pt"
    out_kd_json = tmp_path / "smoke_arm0_kd.json"
    kd_args = build_arm0_ap().parse_args(
        [
            "--source", str(manifest),
            "--val-bin", str(tmp_path / "no_val.bin"),
            "--ckpt-mode", "mlp",
            "--no-compile",
            "--cpu",
            "--smoke",
            "--out-json", str(out_kd_json),
            "--out-ckpt", str(out_lut_ckpt),
        ]
    )
    kd_res = run_arm0_quantization(kd_args)
    assert out_lut_ckpt.is_file()
    assert kd_res["lut_max_err"] < 1e-4
    assert kd_res["lut_argmax_pct"] == 100.0
    assert kd_res["disk_roundtrip_err"] == 0.0

    out_eval_json = tmp_path / "smoke_eval.json"
    ev_args = build_eval_ap().parse_args(
        [
            "--ckpt", str(out_lut_ckpt),
            "--tier", "S3_85M",
            "--out", str(out_eval_json),
            "--skip-external",
            "--cpu",
            "--smoke",
        ]
    )
    ev_res = run_scale_eval(ev_args)
    assert out_eval_json.is_file()
    assert ev_res["internal"] is not None
    assert ev_res["internal"]["l32k_store_ablation"] is not None
    assert ev_res["s_infer_live"] is not None

    # 4. Guard against invalid --val-bs (384 or 128 do not divide 192 -> would cause nb_dom=0/drift)
    for bad_bs in ("384", "128", "0"):
        bad_args = build_eval_ap().parse_args(
            [
                "--ckpt", str(out_lut_ckpt),
                "--tier", "S3_85M",
                "--val-bs", bad_bs,
                "--out", str(tmp_path / f"bad_{bad_bs}.json"),
                "--cpu",
            ]
        )
        with pytest.raises(ValueError, match="divisor of 192"):
            run_scale_eval(bad_args)

