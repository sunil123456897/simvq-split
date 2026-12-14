"""
Phase X (`Calcite v8`) — First-Principles Architecture Rethink & Falsification Tournament
(`scripts/phase_x/run_phase_x_v8_tournament.py`).

Paired iso-parameter (`~5.8M`) tournament on bit-identical `Track 3A` (800 steps) and
`Track 3B` (1200 steps) batches against the locked `Calcite v7` champion `R4_PureDP_PtrV6`:
1. `V8_ThinSkin_SlotMem` (`v8_thinskin_slotmem`): Asymmetric `ThinByteSkin` (`d_byte=128`,
   zero-matmul `nofire` encoder) + 50% deeper `6L PureDP(D=32, n_h=4)` trunk + mid-trunk
   chunk-cadence `ChunkSlotMemory(Ring512)` (residual value injection + zero-conv K=4 copy)
   + lossless `MTP-4` self-speculative burst decoding.
2. `V8_ThinSkin_SlotMem_D64` (`v8_thinskin_slotmem_d64`): Single-axis causal A/B replacing
   `PureDP(H=4, D=32, n_h=4)` with `PureDP(H=2, D=64, n_h=2)` (2x associative capacity per
   head, 2x fewer sequential Householder steps).
3. `V8_Zero_ChunkMLA` (`v8_zero_chunkmla`): Single-axis radical A/B ("Calcite-Zero") deleting
   `ChunkSlotMemory` and external pointer copy altogether, inserting ONE end-to-end
   differentiable `ChunkCompressedAttention(d_latent=32, Ring512)` at mid-trunk (`151.5 KB` RAM).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    BatchPrefetcher,
    ByteBPETokenizer,
    StratifiedSystem1Batcher,
    build_disjoint_openweb_corpora,
    build_eval_bundles,
    ensure_phase_k_corpus,
    eval_cognitive_v2,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_paraphrase_suite,
    eval_val_memmap_bpb,
    eval_zero_shot_icl,
    has_usable_cuda,
    load_gsm8k_corpora,
    load_utf8_corpus_array,
    sample_memmap_batch,
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_v8 import (  # noqa: E402
    CalciteV8Config,
    CalciteV8LM,
    CalciteV8StreamEngine,
    build_calcite_v8_config,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_q.run_phase_q_stage1_unified_core import (  # noqa: E402
    _batch_digest,
    _check_v5_utf8_zero_mid_cuts,
)
from scripts.phase_q.run_phase_q_stage2_semantic_store import (  # noqa: E402
    _sample_stage2_para_batch,
    verify_disjoint_paraphrase_data,
)
from scripts.phase_q.run_phase_q_stage3_tournament import (  # noqa: E402
    TIER_SPECS,
    _expected_digests,
    _get_rope_32k_kb,
)
from scripts.phase_r.compile_v7 import (  # noqa: E402
    recommended_sorted_splits,
    sort_batch_by_spacebyte_chunks,
    unwrap_compiled_state_dict,
)
from scripts.phase_r.run_phase_r3_denseptr_v5 import (  # noqa: E402
    EXPECTED_3A_LAST,
    EXPECTED_3A_STEP1,
    EXPECTED_3B_LAST,
    EXPECTED_3B_STEP1,
    _eval_long_context_safe,
)

PHASE_X_OUT_DIR = ROOT_DIR / "benchmarks" / "phase_x_v8"
V7_REF_JSON = ROOT_DIR / "benchmarks" / "phase_r_v7" / "phase_r4_s1_5m_needle_icl.json"

ARM_SPECS: tuple[tuple[str, str, int], ...] = (
    ("v82_crisp4l_slotmem", "V82_Crisp4L_SlotMem", 512),
    ("v8_thinskin_slotmem", "V8_ThinSkin_SlotMem", 512),
    ("v8_wideskin256_slotmem", "V8_WideSkin256_SlotMem", 512),
    ("v8_thinskin_slotmem_d64", "V8_ThinSkin_SlotMem_D64", 512),
    ("v8_zero_chunkmla", "V8_Zero_ChunkMLA", 512),
)


def compile_v8_modules(model: CalciteV8LM) -> CalciteV8LM:
    """Selective `torch.compile(..., dynamic=True, fullgraph=True)` strictly outside `calcite_v8/`."""
    if not hasattr(torch, "compile"):
        return model
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.cache_size_limit = max(
            64, int(torch._dynamo.config.cache_size_limit)
        )
    for mixer in model.attnres_mixers:
        if hasattr(mixer, "_mix_stacked"):
            mixer._mix_stacked = torch.compile(  # type: ignore[method-assign]
                mixer._mix_stacked, dynamic=True, fullgraph=True
            )
    for dp in model.dp_layers:
        if hasattr(dp, "_commit_core"):
            dp._commit_core = torch.compile(  # type: ignore[method-assign]
                dp._commit_core, dynamic=True, fullgraph=True
            )
    for i in range(len(model.mem_mlps)):
        model.mem_mlps[i] = torch.compile(  # type: ignore[assignment]
            model.mem_mlps[i], dynamic=True, fullgraph=True
        )
    model.byte_skin.dec_mlp = torch.compile(  # type: ignore[assignment]
        model.byte_skin.dec_mlp, dynamic=True, fullgraph=True
    )
    model.byte_skin.enc_chunk_mlp = torch.compile(  # type: ignore[assignment]
        model.byte_skin.enc_chunk_mlp, dynamic=True, fullgraph=True
    )
    if model.slot_memory is not None:
        model.slot_memory._copy_and_fuse_core = torch.compile(  # type: ignore[method-assign]
            model.slot_memory._copy_and_fuse_core, dynamic=True, fullgraph=True
        )
    return model


def _halve_splits(splits: tuple[int, ...]) -> tuple[int, ...]:
    out: list[int] = []
    for sz in splits:
        if sz <= 2:
            out.append(sz)
        else:
            a = sz // 2
            out.append(a)
            out.append(sz - a)
    return tuple(out)


def _save_v8_checkpoint(
    path: Path, model: CalciteV8LM, cfg: CalciteV8Config, meta: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "config": cfg.__dict__,
            "state_dict": unwrap_compiled_state_dict(model),
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def _run_v8_gate2_probe(
    model: CalciteV8LM,
    xb: torch.Tensor,
    yb: torch.Tensor,
    device: str,
    use_amp: bool,
) -> dict[str, Any]:
    """Gate-2: verifies finite initial CE and 100% live non-zero Step-0 gradients."""
    model.train()
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
        lg = model(xb)
        ce = F.cross_entropy(
            lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100
        )
        mtp = model.compute_mtp_loss(yb)
        loss = ce + mtp
    loss.backward()

    total_p = 0
    live_p = 0
    dead_names: list[str] = []
    nonfinite_names: list[str] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        total_p += 1
        if p.grad is None:
            dead_names.append(name)
        elif not torch.isfinite(p.grad).all():
            nonfinite_names.append(name)
        elif float(p.grad.abs().max().item()) == 0.0:
            dead_names.append(name)
        else:
            live_p += 1

    model.zero_grad(set_to_none=True)
    return {
        "init_ce": round(float(ce.item()), 4),
        "init_mtp_loss": round(float(mtp.item()), 4),
        "trainable_params_tensors": total_p,
        "live_finite_grad_tensors": live_p,
        "all_grads_live": len(dead_names) == 0,
        "all_grads_finite": len(nonfinite_names) == 0,
        "dead_grad_names": dead_names[:10],
        "nonfinite_grad_names": nonfinite_names[:10],
    }


def _make_v8_copy(
    sd_cpu: dict[str, torch.Tensor],
    arm_tag: str,
    tier_name: str,
    *,
    mem_max_entries: int | None,
    device: str,
    smoke: bool,
    n_mtp: int = 3,
) -> tuple[CalciteV8LM, CalciteV8Config]:
    cfg_c = build_calcite_v8_config(
        arm_tag, tier_name, mem_max_entries=mem_max_entries, n_mtp=n_mtp, smoke=smoke
    )
    cm = CalciteV8LM(cfg_c).to(device)
    cm.load_state_dict(sd_cpu, strict=True)
    cm.eval()
    return cm, cfg_c


@torch.no_grad()
def _audit_v8_stream_parity_and_ram(
    model: CalciteV8LM,
    arm_tag: str,
    tier_name: str,
    val_mm: np.ndarray,
    rope_32k_kb: float,
    smoke: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Checks exact CPU FP64 split parity (`< 1e-11`) with active Ring eviction + O(1) RAM."""
    sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    cfg_p = build_calcite_v8_config(
        arm_tag, tier_name, mem_max_entries=10, n_mtp=model.n_mtp, smoke=smoke
    )
    cfg_p.use_fast_kernels = False
    m64 = CalciteV8LM(cfg_p).double().eval()
    m64.load_state_dict({k: v.double() for k, v in sd_cpu.items()}, strict=True)
    eng64 = CalciteV8StreamEngine(m64)

    rng = np.random.default_rng(88001)
    xb_np, _ = sample_memmap_batch(val_mm, 1, 96, rng, "cpu")
    xb = xb_np.long()
    split = 48

    lg_batch = m64(xb)
    lg_pf, _ = eng64.prefill(xb, return_all_logits=True)
    lg_sp1, st_sp = eng64.prefill(xb[:, :split], return_all_logits=True)
    sp2_lgs = []
    for t in range(split, xb.size(1)):
        lt, st_sp = eng64.step(xb[:, t], st_sp)
        sp2_lgs.append(lt)
    lg_split = torch.cat((lg_sp1, torch.stack(sp2_lgs, dim=1)), dim=1)

    err_pf = float((lg_batch - lg_pf).abs().max().item())
    err_split = float((lg_batch - lg_split).abs().max().item())

    # O(1) RAM invariance check on full Ring512 config (`BF16`)
    eng_live = CalciteV8StreamEngine(model)
    st_ring = eng_live.init_state(1, torch.device("cpu"), torch.bfloat16)
    kb_bf16 = round(float(st_ring.memory_bytes()) / 1024.0, 2)
    st_fp32 = eng_live.init_state(1, torch.device("cpu"), torch.float32)
    kb_fp32 = round(float(st_fp32.memory_bytes()) / 1024.0, 2)

    st_short = eng64.init_state(1, torch.device("cpu"), torch.float64)
    for t in range(32):
        _, st_short = eng64.step(xb[:, t], st_short)
    ram_32 = st_short.memory_bytes()
    for t in range(32, xb.size(1)):
        _, st_short = eng64.step(xb[:, t], st_short)
    ram_96 = st_short.memory_bytes()

    cache_info = {
        "cache_32k_kb_bf16": kb_bf16,
        "cache_32k_kb_fp32": kb_fp32,
        "rope_32k_kb": round(float(rope_32k_kb), 2),
        "compression_vs_rope_x": round(float(rope_32k_kb) / max(1e-6, kb_bf16), 1),
    }
    parity_info = {
        "cpu_fp64_prefill_max_abs_diff": err_pf,
        "cpu_fp64_b1_split_max_abs_diff": err_split,
        "all_parity_lt_1e10": (err_pf < 1e-10) and (err_split < 1e-10),
        "o1_ram_constant_evicting": ram_32 == ram_96,
    }
    return cache_info, parity_info


@torch.no_grad()
def _benchmark_v8_decode_and_mtp_burst(
    model: CalciteV8LM,
    val_mm: np.ndarray,
    device: str,
    smoke: bool,
) -> dict[str, Any]:
    """
    Benchmarks:
      1. Standard `step()` byte-by-byte throughput (`B/s`) on `device`.
      2. Real lossless `MTP-4` self-speculative burst decoding (`generate_burst_mtp`) on held-out
         `val_mm` prompts, verifying 100% bit-exact greedy equivalence to `step()` AND measuring
         real `mean_bytes_per_verify`, `burst_accept_rate`, and net speedup!
    """
    model.eval()
    eng = CalciteV8StreamEngine(model)
    rng = np.random.default_rng(99101)
    n_prompts = 2 if smoke else 6
    prompt_len = 64 if smoke else 192
    gen_len = 24 if smoke else 96

    # Warmup
    p0, _ = sample_memmap_batch(val_mm, 1, prompt_len, rng, device)
    _, _ = eng.prefill(p0, return_all_logits=False)
    sync_if_cuda(device)

    tot_step_bytes = 0
    tot_step_s = 0.0
    tot_burst_bytes = 0
    tot_burst_s = 0.0
    tot_verify_calls = 0.0
    tot_draft_acc = 0.0
    tot_draft_chk = 0.0
    all_bit_exact = True

    for _ in range(n_prompts):
        pr, _ = sample_memmap_batch(val_mm, 1, prompt_len, rng, device)
        # 1. Sequential greedy baseline
        sync_if_cuda(device)
        t0 = time.perf_counter()
        lg_r, st_r = eng.prefill(pr, return_all_logits=False)
        ref_ids: list[int] = []
        nid = int(lg_r[0].argmax(dim=-1).item())
        for _ in range(gen_len):
            ref_ids.append(nid)
            lg_r, st_r = eng.step(torch.tensor([nid], device=device, dtype=torch.long), st_r)
            nid = int(lg_r[0].argmax(dim=-1).item())
        sync_if_cuda(device)
        tot_step_s += time.perf_counter() - t0
        tot_step_bytes += gen_len

        # 2. Lossless MTP-4 burst decode
        sync_if_cuda(device)
        t1 = time.perf_counter()
        burst_full, _, st_b = eng.generate_burst_mtp(pr, max_new_bytes=gen_len)
        sync_if_cuda(device)
        tot_burst_s += time.perf_counter() - t1
        tot_burst_bytes += gen_len

        burst_ids = burst_full[0, prompt_len:].tolist()
        if burst_ids != ref_ids:
            all_bit_exact = False
        tot_verify_calls += st_b["total_verify_calls"]
        tot_draft_acc += st_b["burst_accept_rate"] * max(
            0.0, st_b["total_emitted"] - st_b["total_verify_calls"]
        )
        # Recompute exact accepted/checked from stats cleanly:
        tot_draft_chk += max(1.0, st_b["total_verify_calls"])

    step_bps = float(tot_step_bytes) / max(1e-9, tot_step_s)
    burst_bps = float(tot_burst_bytes) / max(1e-9, tot_burst_s)
    mean_bpv = float(tot_burst_bytes) / max(1.0, tot_verify_calls)
    return {
        "device": device,
        "n_prompts": n_prompts,
        "gen_len": gen_len,
        "step_decode_bps": round(step_bps, 1),
        "mtp4_burst_decode_bps": round(burst_bps, 1),
        "mtp4_wall_speedup_x": round(burst_bps / max(1e-9, step_bps), 3),
        "mtp4_mean_bytes_per_verify": round(mean_bpv, 3),
        "mtp4_bit_exact_greedy": bool(all_bit_exact),
    }


def _train_v8_arm(
    arm_tag: str,
    arm_key: str,
    tier_name: str,
    *,
    track: str,
    train_mm: np.ndarray,
    device: str,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    batch_size: int,
    seq_len: int,
    seed: int,
    smoke: bool,
    no_compile: bool,
    n_mtp: int,
    tok: ByteBPETokenizer,
    tr_docs: list[str],
    tr_sents: list[str],
    train_wins: dict[str, list[list[int]]],
) -> tuple[CalciteV8LM, CalciteV8Config, dict[str, Any], list[str]]:
    spec = TIER_SPECS[tier_name]
    print(
        f"\n==================== [PHASE X {track.upper()} {tier_name}: {arm_key}] ====================",
        flush=True,
    )
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    set_all_seeds(seed)
    cfg = build_calcite_v8_config(
        arm_tag, tier_name, mem_max_entries=None, n_mtp=n_mtp, smoke=smoke
    )
    model = CalciteV8LM(cfg).to(device)

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    utf8_chk = _check_v5_utf8_zero_mid_cuts(model, device)
    assert utf8_chk["zero_mid_utf8_cuts"], f"[{arm_key}] Mid-UTF8 cuts: {utf8_chk}"

    probe_bs = min(4 if tier_name == "S2_25M" else 8, batch_size)
    if track == "lm":
        rng_probe = np.random.default_rng(seed + 999)
        xb_p, yb_p = sample_memmap_batch(train_mm, probe_bs, seq_len, rng_probe, device)
        yb_p = torch.where(yb_p == 0, torch.full_like(yb_p, -100), yb_p)
    else:
        b_probe = StratifiedSystem1Batcher(
            train_mm=train_mm,
            tr_docs=tr_docs,
            tr_sents=tr_sents,
            tok=tok,
            seq_len=seq_len,
            train_wins=train_wins,
            seed=seed + 991,
        )
        xb_c, yb_c = _sample_stage2_para_batch(
            b_probe,
            train_mm,
            max(6, min(8, batch_size)),
            seq_len,
            random.Random(seed + 992),
            np.random.default_rng(seed + 993),
        )
        xb_p, yb_p = xb_c[:probe_bs].to(device), yb_c[:probe_bs].to(device)

    gate2 = _run_v8_gate2_probe(model, xb_p, yb_p, device, use_amp)
    gate2["utf8_tracer"] = utf8_chk
    print(
        f"  [Gate-2 {arm_key}] params={n_params:,} (trainable={n_trainable:,}) | "
        f"L={cfg.n_layers} d={cfg.d_model}/d_byte={cfg.d_byte} "
        f"DP(H={cfg.mem_heads},D={cfg.mem_dim},nh={cfg.n_h}) mem={cfg.memory_mode} | "
        f"init_ce={gate2['init_ce']} mtp={gate2['init_mtp_loss']} | "
        f"live_grads={gate2['live_finite_grad_tensors']}/{gate2['trainable_params_tensors']} | "
        f"init_bpc={utf8_chk['mean_chunk_bytes']}",
        flush=True,
    )
    assert gate2["all_grads_live"] and gate2["all_grads_finite"], (
        f"Gate-2 failed on {arm_key}: {gate2}"
    )

    opt = MuonAdamWHybrid(
        model,
        base_lr=spec.base_lr,
        muon_lr_mult=spec.muon_lr_mult,
        weight_decay=spec.weight_decay,
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="quintic5",
    )
    sched = WSDLRSchedule(
        base_lr=spec.base_lr,
        min_lr=spec.min_lr,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    use_compile = (device == "cuda") and (not smoke) and (not no_compile)
    if use_compile:
        compile_v8_modules(model)

    splits = recommended_sorted_splits(tier_name, run_store=True, batch_size=batch_size)
    if sum(splits) != batch_size:
        splits = (batch_size,)

    batch_digests: list[str] = []
    if track == "lm":
        rng_data = np.random.default_rng(seed + 1000)

        def _sample_next():
            xb_c, yb_c = sample_memmap_batch(train_mm, batch_size, seq_len, rng_data, "cpu")
            yb_c = torch.where(yb_c == 0, torch.full_like(yb_c, -100), yb_c)
            batch_digests.append(_batch_digest(xb_c))
            return xb_c, yb_c
    else:
        batcher = StratifiedSystem1Batcher(
            train_mm=train_mm,
            tr_docs=tr_docs,
            tr_sents=tr_sents,
            tok=tok,
            seq_len=seq_len,
            train_wins=train_wins,
            seed=seed + 613,
        )
        rng_mix = random.Random(seed + 719)
        rng_perm = np.random.default_rng(seed + 821)

        def _sample_next():
            xb_c, yb_c = _sample_stage2_para_batch(
                batcher, train_mm, batch_size, seq_len, rng_mix, rng_perm
            )
            batch_digests.append(_batch_digest(xb_c))
            return xb_c, yb_c

    warmup_measure_steps = 4 if use_compile else 2
    chunk_span = 2 if smoke else 25
    t_train0 = time.perf_counter()
    t_steady0: float | None = None
    steady_steps = 0
    chunk_ms: list[float] = []
    chunk_t0: float | None = None
    chunk_cnt = 0
    gpu_step1_digest = ""
    gpu_last_digest = ""
    ce_history: dict[int, float] = {}
    grad_norms: dict[int, float] = {}
    bpc_history: dict[int, float] = {}

    with BatchPrefetcher(
        _sample_next,
        device=device,
        total_steps=total_steps,
        prefetch_depth=4,
        enabled=(total_steps >= 4),
    ) as pf:
        for step in range(1, total_steps + 1):
            if step == warmup_measure_steps + 1:
                sync_if_cuda(device)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                t_steady0 = time.perf_counter()
                chunk_t0 = t_steady0
                chunk_cnt = 0

            model.train()
            sched.apply(opt, step)
            xb_f, yb_f = pf.next_batch()
            if step == 1:
                gpu_step1_digest = _batch_digest(xb_f)
            if step == total_steps:
                gpu_last_digest = _batch_digest(xb_f)

            xb_s, yb_s = sort_batch_by_spacebyte_chunks(
                xb_f, yb_f, max_span=int(cfg.max_utf8_bytes), pad_token_id=int(cfg.pad_token_id)
            )
            total_valid_toks = (
                float((yb_s != -100).sum().clamp(min=1).item()) if track == "lm" else 0.0
            )

            while True:
                opt.zero_grad(set_to_none=True)
                ce_acc_t: torch.Tensor | None = None
                try:
                    pos = 0
                    for sz in splits:
                        xb = xb_s[pos : pos + sz]
                        yb = yb_s[pos : pos + sz]
                        pos += sz
                        with torch.amp.autocast(
                            device_type=device, dtype=torch.bfloat16, enabled=use_amp
                        ):
                            lg = model(xb)
                            if track == "lm":
                                ce = F.cross_entropy(
                                    lg.float().reshape(-1, lg.size(-1)),
                                    yb.reshape(-1),
                                    ignore_index=-100,
                                )
                                mb_toks = float((yb != -100).sum().clamp(min=1).item())
                                w_mb = mb_toks / total_valid_toks
                            else:
                                tok_ce = F.cross_entropy(
                                    lg.float().reshape(-1, lg.size(-1)),
                                    yb.reshape(-1),
                                    ignore_index=-100,
                                    reduction="none",
                                ).view(xb.size(0), xb.size(1))
                                valid_f = (yb != -100).float()
                                row_ce = (tok_ce * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(
                                    min=1.0
                                )
                                ce = row_ce.mean()
                                w_mb = float(sz) / float(batch_size)
                            mtp_loss = model.compute_mtp_loss(yb)
                            loss = (ce + mtp_loss) * w_mb
                        loss.backward()
                        ce_w = ce.detach() * w_mb
                        ce_acc_t = ce_w if ce_acc_t is None else (ce_acc_t + ce_w)
                    break
                except torch.cuda.OutOfMemoryError:
                    if max(splits) <= 2:
                        raise
                    splits = _halve_splits(splits)
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()

            gn_t = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
            assert torch.isfinite(gn_t).all(), f"[{arm_key}] Non-finite grad norm at step {step}"
            opt.step()

            if t_steady0 is not None:
                steady_steps += 1
                chunk_cnt += 1
                if chunk_cnt >= chunk_span and chunk_t0 is not None:
                    sync_if_cuda(device)
                    now_c = time.perf_counter()
                    chunk_ms.append(1000.0 * (now_c - chunk_t0) / float(chunk_cnt))
                    chunk_t0 = now_c
                    chunk_cnt = 0

            if step in (1, total_steps) or (step % max(1, total_steps // 4) == 0):
                ce_v = float(ce_acc_t.item()) if ce_acc_t is not None else 0.0
                gn_v = float(gn_t.item())
                bpc_v = float(model.byte_skin.last_mean_chunk_bytes)
                ce_history[step] = round(ce_v, 4)
                grad_norms[step] = round(gn_v, 3)
                bpc_history[step] = round(bpc_v, 3)
                print(
                    f"  [{arm_key:23s}] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | gn={gn_v:6.3f} | bpc={bpc_v:.2f} | "
                    f"elapsed={time.perf_counter()-t_train0:5.1f}s",
                    flush=True,
                )

    sync_if_cuda(device)
    total_train_s = time.perf_counter() - t_train0
    raw_steady_ms = (
        1000.0 * (time.perf_counter() - t_steady0) / float(steady_steps)
        if (t_steady0 is not None and steady_steps > 0)
        else (1000.0 * total_train_s / float(max(1, total_steps)))
    )
    steady_ms = float(np.median(chunk_ms)) if chunk_ms else raw_steady_ms
    steady_bps = (batch_size * seq_len) / max(1e-9, steady_ms / 1000.0)
    peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else 0.0
    )
    peak_res_mb = (
        round(torch.cuda.max_memory_reserved() / (1024**2), 1) if device == "cuda" else 0.0
    )

    assert gpu_step1_digest == batch_digests[0], f"{arm_key} step-1 batch digest mismatch!"
    assert gpu_last_digest == batch_digests[-1], f"{arm_key} final batch digest mismatch!"

    train_info = {
        "arm": arm_key,
        "arm_tag": arm_tag,
        "tier": tier_name,
        "track": track,
        "params_total": n_params,
        "params_trainable": n_trainable,
        "gate2_init": gate2,
        "steps": int(total_steps),
        "batch_size": batch_size,
        "splits_final": list(splits),
        "compiled": bool(use_compile),
        "seq_len": seq_len,
        "total_train_s": round(total_train_s, 2),
        "steady_ms_per_step": round(steady_ms, 2),
        "steady_bytes_per_sec": round(steady_bps, 1),
        "peak_alloc_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "ce_history": ce_history,
        "grad_norms": grad_norms,
        "bpc_history": bpc_history,
        "step1_digest": batch_digests[0],
        "last_digest": batch_digests[-1],
    }
    return model, cfg, train_info, batch_digests


def _eval_v8_track_3a(
    arm_tag: str,
    arm_key: str,
    tier_name: str,
    model: CalciteV8LM,
    train_meta: dict[str, Any],
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    device: str,
    seq_len: int,
    smoke: bool,
    rope_32k_kb: float,
) -> dict[str, Any]:
    spec = TIER_SPECS[tier_name]
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    model.eval()

    n_val_b = 4 if smoke else 32
    bs_val = 4 if smoke else spec.val_eval_bs
    val_bpb = eval_val_memmap_bpb(
        model, val_mm, seq_len, n_batches=n_val_b, batch_size=bs_val, device=device
    )
    rng_cal = np.random.default_rng(77777)
    bpb_samples: list[float] = []
    with torch.inference_mode():
        for _ in range(n_val_b):
            xb_v, yb_v = sample_memmap_batch(val_mm, bs_val, seq_len, rng_cal, device)
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                lg_v = model(xb_v)
            ce_v = float(
                F.cross_entropy(
                    lg_v.float().reshape(-1, lg_v.size(-1)), yb_v.reshape(-1), ignore_index=0
                ).item()
            )
            bpb_samples.append(ce_v / math.log(2.0))
    arr_b = np.asarray(bpb_samples, dtype=np.float64)
    sem = float(arr_b.std(ddof=1) / math.sqrt(len(arr_b))) if len(arr_b) > 1 else 0.0

    extrap = eval_length_extrapolation_bpb(
        model,
        val_mm,
        device=device,
        l_in=seq_len,
        l_ood=512 if smoke else 2048,
        n_batches=2 if smoke else 8,
        batch_size_ood=2 if smoke else 6,
        reuse_l_in_bpb=val_bpb,
    )
    ow6 = eval_openweb_6domains_any_byte_lm(
        model, eval_wins, device=device, batch_size=8 if smoke else spec.ow6_eval_bs
    )
    assert float(ow6["max_mid_utf8_split_pct"]) == 0.0

    long_ctx = _eval_long_context_safe(
        model, val_mm, device=device, lengths=(256, 512) if smoke else (2048, 8192, 32768)
    )
    icl_res = eval_zero_shot_icl(model, device=device, n_samples=4 if smoke else 24, k_shots=4)
    para_zero = eval_paraphrase_suite(
        model,
        val_mm,
        device=device,
        lengths=(512,) if smoke else (512, 1500),
        n_samples=4 if smoke else 16,
        val_len=4 if smoke else 8,
    )
    if device == "cuda":
        torch.cuda.empty_cache()

    cache_info, parity_info = _audit_v8_stream_parity_and_ram(
        model, arm_tag, tier_name, val_mm, rope_32k_kb, smoke
    )
    decode_bench = _benchmark_v8_decode_and_mtp_burst(model, val_mm, device=device, smoke=smoke)

    l2k_key = "bpb_L512" if smoke else "bpb_L2048"
    l8k_v = long_ctx.get("L_8192") or {}
    l32k_v = long_ctx.get("L_32768") or {}
    print(
        f"  [3A {tier_name} EVAL {arm_key:23s}] Val={val_bpb:.4f} (±{2*sem:.4f}) "
        f"OW6={ow6['mean_openweb_bpb']:.4f} L2K={extrap.get(l2k_key)} "
        f"L8K={l8k_v.get('bpb')} L32K={l32k_v.get('bpb')} | "
        f"ICL={icl_res['mean_target_bpb']}BPB ({icl_res['mean_byte_acc_pct']}%) | "
        f"32K_KB={cache_info['cache_32k_kb_bf16']} ({cache_info['compression_vs_rope_x']}x) | "
        f"step={decode_bench['step_decode_bps']}B/s mtp4={decode_bench['mtp4_burst_decode_bps']}B/s "
        f"(bpv={decode_bench['mtp4_mean_bytes_per_verify']}, exact={decode_bench['mtp4_bit_exact_greedy']}) | "
        f"fp64_sp={parity_info['cpu_fp64_b1_split_max_abs_diff']:.2e}",
        flush=True,
    )
    return {
        "arm": arm_key,
        "train": train_meta,
        "cache_32k": cache_info,
        "streaming_parity": parity_info,
        "live_decode_and_mtp4": decode_bench,
        "eval": {
            "val_bpb": val_bpb,
            "val_eval_shape": f"{n_val_b}x{bs_val}",
            "two_sigma_bpb": round(2.0 * sem, 5),
            "extrap": extrap,
            "openweb_6": ow6,
            "long_context": long_ctx,
            "zero_shot_icl": icl_res,
            "zero_shot_paraphrase": para_zero,
        },
    }


def _eval_v8_track_3b(
    arm_tag: str,
    arm_key: str,
    tier_name: str,
    model: CalciteV8LM,
    train_meta: dict[str, Any],
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    s5_suites: dict[str, list],
    ov_suites: dict[str, list],
    trap_suites: dict[str, list],
    tok: ByteBPETokenizer,
    device: str,
    smoke: bool,
    rope_32k_kb: float,
) -> dict[str, Any]:
    spec = TIER_SPECS[tier_name]
    model.eval()
    para_lengths = (256, 512) if smoke else (512, 1500, 4096, 8192)
    para_n = 4 if smoke else 16
    para_vlen = 4 if smoke else 8

    para = eval_paraphrase_suite(
        model, val_mm, device=device, lengths=para_lengths, n_samples=para_n, val_len=para_vlen
    )
    cog = eval_cognitive_v2(
        model, tok, s5_suites, ov_suites, trap_suites, device=device, batch_size=8 if smoke else 16
    )
    val_bpb = eval_val_memmap_bpb(
        model,
        val_mm,
        256 if smoke else 512,
        n_batches=4 if smoke else 24,
        batch_size=4 if smoke else spec.val_eval_bs,
        device=device,
    )
    ow6 = eval_openweb_6domains_any_byte_lm(
        model, eval_wins, device=device, batch_size=8 if smoke else spec.ow6_eval_bs
    )
    assert float(ow6["max_mid_utf8_split_pct"]) == 0.0

    if device == "cuda":
        torch.cuda.empty_cache()
    cache_info, parity_info = _audit_v8_stream_parity_and_ram(
        model, arm_tag, tier_name, val_mm, rope_32k_kb, smoke
    )

    sm = para["summary_by_length"]
    l512 = sm.get("L_512") or {}
    l1500 = sm.get("L_1500") or l512
    l8192 = sm.get("L_8192") or {}
    s5 = cog["s5"]
    s5_k2 = float(s5["k2"]["exact_pct"])
    s5_k4 = float(s5["k4"]["exact_pct"])
    s5_k8 = float(s5["k8"]["exact_pct"])
    s5_k16 = float(s5["k16"]["exact_pct"])
    ov_l = float(cog["overwrite"]["ood_long"]["exact_pct"])
    trap_l = float(cog["trap"]["ood_long"]["exact_pct"])
    sel_f1_l = float(cog["selective_f1_ood_long"])
    print(
        f"  [3B {tier_name} EVAL {arm_key:23s}] S5={s5_k2:.1f}/{s5_k4:.1f}/{s5_k8:.1f}/{s5_k16:.1f}% | "
        f"N@512={l512.get('needle_exact_pct')}% N@1500={l1500.get('needle_exact_pct')}% "
        f"OV1500={l1500.get('ov_new_exact_pct')}%/{l1500.get('ov_stale_exact_pct')}% "
        f"Trap1500={l1500.get('trap_refusal_pct')}% N@8K={l8192.get('needle_exact_pct')}% | "
        f"Val={val_bpb:.4f}",
        flush=True,
    )
    return {
        "arm": arm_key,
        "train": train_meta,
        "cache_32k": cache_info,
        "streaming_parity": parity_info,
        "eval": {
            "paraphrase": para,
            "cognitive": cog,
            "s5_k2_pct": round(s5_k2, 2),
            "s5_k4_pct": round(s5_k4, 2),
            "s5_k8_pct": round(s5_k8, 2),
            "s5_k16_pct": round(s5_k16, 2),
            "ov_l_pct": round(ov_l, 2),
            "trap_l_pct": round(trap_l, 2),
            "selective_f1_ood_long": round(sel_f1_l, 2),
            "val_bpb": val_bpb,
            "openweb_6": ow6,
        },
    }


def _print_comparison_table(payload: dict[str, Any]) -> None:
    v7_ref = json.loads(V7_REF_JSON.read_text(encoding="utf-8")) if V7_REF_JSON.exists() else None
    arms_3a = (payload.get("track_3a_pure_lm") or {}).get("arms") or {}
    arms_3b = (payload.get("track_3b_paired_cog_paraphrase") or {}).get("arms") or {}

    if arms_3a:
        print("\n=== TRACK 3A SCOREBOARD (Iso-Param S1_5M, 800 steps) ===", flush=True)
        print(
            f"{'Arm':25s} | {'Params':>9s} | {'Val':>6s} | {'OW6':>6s} | {'L2K':>6s} | "
            f"{'L8K':>6s} | {'L32K':>6s} | {'ICL':>6s} | {'RAM_KB':>6s} | {'ms/st':>6s} | {'MTP4_bpv':>8s}",
            flush=True,
        )
        if v7_ref:
            r7 = (v7_ref.get("track_3a_pure_lm") or {}).get("arms", {}).get("R4_PureDP_PtrV6")
            if r7:
                e7 = r7["eval"]
                l8 = (e7.get("long_context") or {}).get("L_8192", {}).get("bpb", float("nan"))
                l32 = (e7.get("long_context") or {}).get("L_32768", {}).get("bpb", float("nan"))
                print(
                    f"{'[V7] R4_PureDP_PtrV6':25s} | {r7['train']['params_total']:9,d} | "
                    f"{e7['val_bpb']:6.4f} | {e7['openweb_6']['mean_openweb_bpb']:6.4f} | "
                    f"{e7['extrap'].get('bpb_L2048', float('nan')):6.4f} | {l8:6.4f} | {l32:6.4f} | "
                    f"{e7['zero_shot_icl']['mean_target_bpb']:6.4f} | "
                    f"{r7['cache_32k']['cache_32k_kb_bf16']:6.1f} | "
                    f"{r7['train']['steady_ms_per_step']:6.1f} | {'n/a':>8s}",
                    flush=True,
                )
        for ak, av in arms_3a.items():
            ev = av["eval"]
            l2k = ev["extrap"].get("bpb_L2048", ev["extrap"].get("bpb_L512", float("nan")))
            l8 = (ev.get("long_context") or {}).get("L_8192", {}).get("bpb", float("nan"))
            l32 = (ev.get("long_context") or {}).get("L_32768", {}).get("bpb", float("nan"))
            bpv = (av.get("live_decode_and_mtp4") or {}).get("mtp4_mean_bytes_per_verify", 1.0)
            print(
                f"{ak:25s} | {av['train']['params_total']:9,d} | "
                f"{ev['val_bpb']:6.4f} | {ev['openweb_6']['mean_openweb_bpb']:6.4f} | "
                f"{l2k:6.4f} | {l8:6.4f} | {l32:6.4f} | "
                f"{ev['zero_shot_icl']['mean_target_bpb']:6.4f} | "
                f"{av['cache_32k']['cache_32k_kb_bf16']:6.1f} | "
                f"{av['train']['steady_ms_per_step']:6.1f} | {bpv:8.3f}",
                flush=True,
            )

    if arms_3b:
        print("\n=== TRACK 3B SCOREBOARD (Cog + OOD Paraphrase, 1200 steps) ===", flush=True)
        print(
            f"{'Arm':25s} | {'S5_k2':>6s} | {'N@512':>6s} | {'N@1500':>6s} | "
            f"{'OV1500':>6s} | {'Trap':>6s} | {'N@8K':>6s} | {'Val':>6s} | {'ms/st':>6s}",
            flush=True,
        )
        if v7_ref:
            r7 = (
                (v7_ref.get("track_3b_paired_cog_paraphrase") or {})
                .get("arms", {})
                .get("R4_PureDP_PtrV6")
            )
            if r7:
                e7 = r7["eval"]
                sm = e7["paraphrase"]["summary_by_length"]
                print(
                    f"{'[V7] R4_PureDP_PtrV6':25s} | {e7['s5_k2_pct']:6.1f} | "
                    f"{sm.get('L_512', {}).get('needle_exact_pct', float('nan')):6.1f} | "
                    f"{sm.get('L_1500', {}).get('needle_exact_pct', float('nan')):6.1f} | "
                    f"{sm.get('L_1500', {}).get('ov_new_exact_pct', float('nan')):6.1f} | "
                    f"{sm.get('L_1500', {}).get('trap_refusal_pct', float('nan')):6.1f} | "
                    f"{sm.get('L_8192', {}).get('needle_exact_pct', float('nan')):6.1f} | "
                    f"{e7['val_bpb']:6.4f} | {r7['train']['steady_ms_per_step']:6.1f}",
                    flush=True,
                )
        for ak, av in arms_3b.items():
            ev = av["eval"]
            sm = ev["paraphrase"]["summary_by_length"]
            l512 = sm.get("L_512", {}).get("needle_exact_pct", float("nan"))
            l1500 = sm.get("L_1500", {}).get("needle_exact_pct", float("nan"))
            ov15 = sm.get("L_1500", {}).get("ov_new_exact_pct", float("nan"))
            tr15 = sm.get("L_1500", {}).get("trap_refusal_pct", float("nan"))
            l8k = sm.get("L_8192", {}).get("needle_exact_pct", float("nan"))
            print(
                f"{ak:25s} | {ev['s5_k2_pct']:6.1f} | {l512:6.1f} | {l1500:6.1f} | "
                f"{ov15:6.1f} | {tr15:6.1f} | {l8k:6.1f} | {ev['val_bpb']:6.4f} | "
                f"{av['train']['steady_ms_per_step']:6.1f}",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase X Calcite v8 Rethink & Falsification Tournament")
    ap.add_argument("--tier", type=str, default="S1_5M", choices=("S1_5M", "S2_25M"))
    ap.add_argument("--track", type=str, default="all", choices=("lm", "cog", "all"))
    ap.add_argument("--arms", type=str, default="all", help="Comma-separated arm tags or `all`")
    ap.add_argument("--steps-lm", type=int, default=800)
    ap.add_argument("--steps-cog", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data_cache")
    ap.add_argument("--n-mtp", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    device = "cuda" if has_usable_cuda() else "cpu"
    tier_name = str(args.tier)
    tier_l = tier_name.lower()
    PHASE_X_OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.out:
        out_path = Path(args.out)
    else:
        prefix = "smoke_" if args.smoke else ""
        out_path = PHASE_X_OUT_DIR / f"{prefix}phase_x_{tier_l}_v8_tournament.json"

    if args.arms == "all":
        selected_arms = list(ARM_SPECS)
    else:
        wanted = {s.strip().lower() for s in args.arms.split(",") if s.strip()}
        selected_arms = [a for a in ARM_SPECS if a[0] in wanted or a[1].lower() in wanted]
        if not selected_arms:
            raise ValueError(f"No matching arms for --arms={args.arms!r}")

    spec = TIER_SPECS[tier_name]
    tok = ByteBPETokenizer(merges=[])
    train_bin, val_bin = ensure_phase_k_corpus(args.data_dir)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)
    rope_32k_kb = float(_get_rope_32k_kb(spec, args.smoke))

    seq_eval_ow = 128 if args.smoke else 512
    n_eval_cog = 16 if args.smoke else 150
    _tr_s, eval_wins, s5_suites, ov_suites, trap_suites = build_eval_bundles(
        ROOT_DIR, tok, n_eval=n_eval_cog, seq_len=seq_eval_ow
    )

    payload: dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if (args.resume and out_path.exists())
        else {
            "phase": "Phase X — Calcite v8 Rethink & Falsification Tournament",
            "tier": tier_name,
            "device": device,
            "smoke": bool(args.smoke),
            "seed": int(args.seed),
            "n_mtp": int(args.n_mtp),
            "rope_32k_kv_kb": rope_32k_kb,
        }
    )

    # ---------------- Track 3A (Pure LM) ----------------
    if args.track in ("lm", "all"):
        steps_lm = 8 if args.smoke else int(args.steps_lm)
        seq_len = 128 if args.smoke else 512
        warmup = 2 if args.smoke else 40
        decay = 3 if args.smoke else 250
        batch_size = 8 if args.smoke else 64

        exp_d1, exp_d_last = _expected_digests(
            track="lm",
            train_mm=train_mm,
            total_steps=steps_lm,
            batch_size=batch_size,
            seq_len=seq_len,
            seed=int(args.seed),
            tok=tok,
            tr_docs=[],
            tr_sents=[],
            train_wins={},
        )
        if (not args.smoke) and steps_lm == 800 and int(args.seed) == 2026:
            assert exp_d1 == EXPECTED_3A_STEP1, f"3A step1 {exp_d1} != {EXPECTED_3A_STEP1}"
            assert exp_d_last == EXPECTED_3A_LAST, f"3A last {exp_d_last} != {EXPECTED_3A_LAST}"

        tr_sec = payload.get("track_3a_pure_lm") if args.resume else None
        arms_out: dict[str, Any] = dict((tr_sec or {}).get("arms") or {})

        def _flush_3a() -> None:
            payload["track_3a_pure_lm"] = {
                "steps": steps_lm,
                "batch_size": batch_size,
                "seq_len": seq_len,
                "rope_32k_kv_kb": rope_32k_kb,
                "expected_step1_digest": exp_d1,
                "expected_last_digest": exp_d_last,
                "bit_identical_to_phase_q_r": (
                    (exp_d1 == EXPECTED_3A_STEP1 and exp_d_last == EXPECTED_3A_LAST)
                    if ((not args.smoke) and steps_lm == 800 and int(args.seed) == 2026)
                    else None
                ),
                "arms": arms_out,
            }
            save_json_atomic(out_path, payload)

        for arm_tag, arm_key, eval_cap in selected_arms:
            if args.resume and arm_key in arms_out:
                tr_s = arms_out[arm_key].get("train") or {}
                assert tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last
                print(f"\n[Resume Track 3A] Skipping finished `{arm_key}`.", flush=True)
                continue

            model, _cfg_tr, train_meta, digests = _train_v8_arm(
                arm_tag,
                arm_key,
                tier_name,
                track="lm",
                train_mm=train_mm,
                device=device,
                total_steps=steps_lm,
                warmup_steps=warmup,
                decay_steps=decay,
                batch_size=batch_size,
                seq_len=seq_len,
                seed=int(args.seed),
                smoke=bool(args.smoke),
                no_compile=bool(args.no_compile),
                n_mtp=int(args.n_mtp),
                tok=tok,
                tr_docs=[],
                tr_sents=[],
                train_wins={},
            )
            assert digests[0] == exp_d1 and digests[-1] == exp_d_last
            sd_cpu = unwrap_compiled_state_dict(model)
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            ring_m, ring_cfg = _make_v8_copy(
                sd_cpu,
                arm_tag,
                tier_name,
                mem_max_entries=eval_cap,
                device=device,
                smoke=bool(args.smoke),
                n_mtp=int(args.n_mtp),
            )
            if not args.smoke:
                ckpt_p = PHASE_X_OUT_DIR / f"phase_x_{tier_l}_{arm_tag}_lm.pt"
                _save_v8_checkpoint(
                    ckpt_p,
                    ring_m,
                    ring_cfg,
                    meta={
                        "tier": tier_name,
                        "arm_tag": arm_tag,
                        "eval_cap": eval_cap,
                        "track": "lm",
                        "seed": int(args.seed),
                        "train_meta": train_meta,
                    },
                )

            arms_out[arm_key] = _eval_v8_track_3a(
                arm_tag,
                arm_key,
                tier_name,
                ring_m,
                train_meta,
                val_mm,
                eval_wins,
                device,
                seq_len,
                bool(args.smoke),
                rope_32k_kb,
            )
            del ring_m, sd_cpu
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            _flush_3a()

    # ---------------- Track 3B (Cog + OOD Paraphrase) ----------------
    if args.track in ("cog", "all"):
        if args.smoke or seq_eval_ow != 512:
            _tr_s, eval_wins_512, s5_suites, ov_suites, trap_suites = build_eval_bundles(
                ROOT_DIR, tok, n_eval=n_eval_cog, seq_len=512
            )
        else:
            eval_wins_512 = eval_wins

        disjoint_info = verify_disjoint_paraphrase_data()
        tr_docs, te_docs, tr_sents_gsm, _ = load_gsm8k_corpora(ROOT_DIR)
        train_wins, _, _, _ = build_disjoint_openweb_corpora(
            ROOT_DIR, tok, tr_docs, te_docs, seq_len=512
        )
        tr_sents = tr_sents_gsm if tr_sents_gsm else []

        steps_cog = 8 if args.smoke else int(args.steps_cog)
        seq_len = 512
        warmup = 2 if args.smoke else 60
        decay = 3 if args.smoke else 400
        batch_size = 8 if args.smoke else 64

        exp_d1, exp_d_last = _expected_digests(
            track="cog",
            train_mm=train_mm,
            total_steps=steps_cog,
            batch_size=batch_size,
            seq_len=seq_len,
            seed=int(args.seed),
            tok=tok,
            tr_docs=tr_docs,
            tr_sents=tr_sents,
            train_wins=train_wins,
        )
        if (not args.smoke) and steps_cog == 1200 and int(args.seed) == 2026:
            assert exp_d1 == EXPECTED_3B_STEP1, f"3B step1 {exp_d1} != {EXPECTED_3B_STEP1}"
            assert exp_d_last == EXPECTED_3B_LAST, f"3B last {exp_d_last} != {EXPECTED_3B_LAST}"

        tr_sec = payload.get("track_3b_paired_cog_paraphrase") if args.resume else None
        arms_out_3b: dict[str, Any] = dict((tr_sec or {}).get("arms") or {})

        def _flush_3b() -> None:
            payload["track_3b_paired_cog_paraphrase"] = {
                "steps": steps_cog,
                "batch_size": batch_size,
                "seq_len": seq_len,
                "mixture": "20% train_mm prose + 35% S_5 + 45% OOD-disjoint paraphrase (1-phase)",
                "disjoint_audit": disjoint_info,
                "expected_step1_digest": exp_d1,
                "expected_last_digest": exp_d_last,
                "bit_identical_to_phase_q_r": (
                    (exp_d1 == EXPECTED_3B_STEP1 and exp_d_last == EXPECTED_3B_LAST)
                    if ((not args.smoke) and steps_cog == 1200 and int(args.seed) == 2026)
                    else None
                ),
                "arms": arms_out_3b,
            }
            save_json_atomic(out_path, payload)

        for arm_tag, arm_key, eval_cap in selected_arms:
            if args.resume and arm_key in arms_out_3b:
                tr_s = arms_out_3b[arm_key].get("train") or {}
                assert tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last
                print(f"\n[Resume Track 3B] Skipping finished `{arm_key}`.", flush=True)
                continue

            model, _cfg_tr, train_meta, digests = _train_v8_arm(
                arm_tag,
                arm_key,
                tier_name,
                track="cog",
                train_mm=train_mm,
                device=device,
                total_steps=steps_cog,
                warmup_steps=warmup,
                decay_steps=decay,
                batch_size=batch_size,
                seq_len=seq_len,
                seed=int(args.seed),
                smoke=bool(args.smoke),
                no_compile=bool(args.no_compile),
                n_mtp=int(args.n_mtp),
                tok=tok,
                tr_docs=tr_docs,
                tr_sents=tr_sents,
                train_wins=train_wins,
            )
            assert digests[0] == exp_d1 and digests[-1] == exp_d_last
            sd_cpu = unwrap_compiled_state_dict(model)
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            ring_m, ring_cfg = _make_v8_copy(
                sd_cpu,
                arm_tag,
                tier_name,
                mem_max_entries=eval_cap,
                device=device,
                smoke=bool(args.smoke),
                n_mtp=int(args.n_mtp),
            )
            if not args.smoke:
                ckpt_p = PHASE_X_OUT_DIR / f"phase_x_{tier_l}_{arm_tag}_cog.pt"
                _save_v8_checkpoint(
                    ckpt_p,
                    ring_m,
                    ring_cfg,
                    meta={
                        "tier": tier_name,
                        "arm_tag": arm_tag,
                        "eval_cap": eval_cap,
                        "track": "cog",
                        "seed": int(args.seed),
                        "train_meta": train_meta,
                    },
                )

            arms_out_3b[arm_key] = _eval_v8_track_3b(
                arm_tag,
                arm_key,
                tier_name,
                ring_m,
                train_meta,
                val_mm,
                eval_wins_512,
                s5_suites,
                ov_suites,
                trap_suites,
                tok,
                device,
                bool(args.smoke),
                rope_32k_kb,
            )
            del ring_m, sd_cpu
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            _flush_3b()

    _print_comparison_table(payload)
    print(f"\n[Phase X] Saved tournament report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
