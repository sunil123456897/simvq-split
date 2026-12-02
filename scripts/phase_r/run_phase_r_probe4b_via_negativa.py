"""
Phase R (`Calcite v7`) — Probe 4B: `Via Negativa` Extreme Simplification
(Pure Zero-SWA / Zero-RoPE `4x DeltaProduct` Trunk + Forensic `HNetV2` Fixes) on `S1_5M`.

Controlled 3-arm ablation against `v7-P3 IsoParam T=1` (`5.86M`, `347.14 KB`) and
`v7-P4 HNet NoEngram` (`5.87M`, `343.77 KB`):
1. `Calcite_v7_P4B_PureDP_v5`: `4x GatedDeltaProduct(H=4, D=32, n_h=4) + SwiGLU(928) + BlockAttnRes`
   (ZERO chunk `LocalSWA`, ZERO trunk `RoPE`) + `CalciteV5Chunker` (`~5.84M`, `344.14 KB`).
2. `Calcite_v7_P4B_HNetV2_SWA_DP`: `4 SWA + 2 DP(H=5, n_h=4) + BlockAttnRes` + `HNetV2 NoEngram`
   (forced-cut EMA `p=1.0`, `byte_offset_emb`, sharp `h_lex_chunk`, `max_span=10`, encoder `tau<=16`)
   (`~5.87M`, `343.77 KB`, ZERO `frozen_utf8_router.pt`, ZERO `ByteEngram`).
3. `Calcite_v7_P4B_PureDP_HNetV2`: `4x DP(H=4, D=32, n_h=4) + BlockAttnRes` + `HNetV2 NoEngram`
   (`~5.85M`, `340.77 KB`, ZERO attention, ZERO RoPE, ZERO frozen router, ZERO ByteEngram).

Hard invariants:
- `0`-byte diff on frozen `simvq_split/`, `calcite_v2/`, `experiments/`, `kernels/`, `calcite_v5/`, `scripts/phase_q/`.
- `One-Run Law`: 1 phase from random init, 1 `MuonAdamWHybrid`, `0.00%` mid-UTF8 cuts.
- Bit-identical SHA-256 `Track 3A` (800 steps) and `Track 3B` (1200 steps) batches vs `v6-DensePtr v3`.
- GPU `B=1,2`, CPU `FP32 B=2` `< 2e-5` (`argmax=100%`), `O(1)` RAM; full-model CPU `FP64 B=1` `< 1e-10` on HNetV2 arms.
"""

from __future__ import annotations

import argparse
import copy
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
    FROZEN_ROUTER_PATH,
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
from calcite_v7 import (  # noqa: E402
    CalciteV7Config,
    CalciteV7LM,
    CalciteV7StreamEngine,
    HNetByteChunker,
    build_calcite_v7_probe4b_config,
    compute_v7_state_cache_kb,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_q.run_phase_q_stage1_unified_core import (  # noqa: E402
    _assert_v5_router_unchanged,
    _batch_digest,
    _check_v5_utf8_zero_mid_cuts,
    _snapshot_v5_router_params,
    _unwrap_v5_state_dict,
)
from scripts.phase_q.run_phase_q_stage2_semantic_store import (  # noqa: E402
    _sample_stage2_para_batch,
    verify_disjoint_paraphrase_data,
)
from scripts.phase_q.run_phase_q_stage3_tournament import (  # noqa: E402
    TIER_SPECS,
    _eval_long_context_safe,
    _expected_digests,
    _get_rope_32k_kb,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import (  # noqa: E402
    BASELINE_S1_JSON,
    PHASE_R_OUT_DIR,
    V7_SPARSITY_WEIGHT,
    _collect_dp_telemetry,
    _compute_v7_32k_cache_info,
    _measure_v7_decode_one_device,
    _run_v7_gate2_probe,
    save_v7_checkpoint,
)
from scripts.phases_l_p.run_phase_p_5m_tournament import TWO_SIGMA_REF_BPB  # noqa: E402


PROBE3_REF_JSON: Path = PHASE_R_OUT_DIR / "probe3_s1_5m_mor_attnres.json"
PROBE4_REF_JSON: Path = PHASE_R_OUT_DIR / "probe4_s1_5m_hnet.json"

ARM_SPECS: tuple[tuple[str, str], ...] = (
    ("pure_dp_v5", "Calcite_v7_P4B_PureDP_v5"),
    ("hnet_v2_swa_dp", "Calcite_v7_P4B_HNetV2_SWA_DP"),
    ("pure_dp_hnet_v2", "Calcite_v7_P4B_PureDP_HNetV2"),
)


def _make_p4b_copy(
    sd_cpu: dict[str, torch.Tensor],
    arm_tag: str,
    *,
    store_max_entries: int | None,
    device: str,
    smoke: bool,
) -> tuple[CalciteV7LM, CalciteV7Config]:
    cfg_c = build_calcite_v7_probe4b_config(
        arm_tag,
        tier_name="S1_5M",
        store_max_entries=store_max_entries,
        n_h=4,
        smoke=smoke,
    )
    cm = CalciteV7LM(cfg_c).to(device)
    cm.load_state_dict(sd_cpu, strict=True)
    if not isinstance(cm.byte_chunker, HNetByteChunker):
        cm.byte_chunker.lock_router(True)
    cm.eval()
    return cm, cfg_c


@torch.no_grad()
def _benchmark_p4b_decode(
    model: CalciteV7LM, device: str, *, smoke: bool
) -> dict[str, Any]:
    prefill_len = 64 if smoke else 256
    gen_len = 16 if smoke else 128
    base_txt = (
        "Calcite v7 Probe 4B Via Negativa PureDP+HNetV2 decode speed audit 2026: "
        "Assigned vault token for sector Orion -> 76NT9F6M. Привет 東京! "
    ) * 8
    ids = [b + 3 for b in base_txt.encode("utf-8")[:prefill_len]]
    prompt_cpu = torch.tensor([ids], dtype=torch.long)

    out: dict[str, Any] = {}
    if device == "cuda":
        out["gpu"] = _measure_v7_decode_one_device(model, "v7_ring", "cuda", prompt_cpu, gen_len)
    cpu_copy = copy.deepcopy(model).cpu().float().eval()
    cpu_copy.set_fast_kernels(False)
    out["cpu"] = _measure_v7_decode_one_device(cpu_copy, "v7_ring", "cpu", prompt_cpu, gen_len)
    del cpu_copy
    return out


@torch.no_grad()
def _audit_p4b_stream_parity(
    model: CalciteV7LM,
    arm_tag: str,
    val_mm: np.ndarray,
    device: str,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """Verifies GPU `B=1,2`, CPU `FP32 B=2`, `O(1)` RAM, and full-model CPU `FP64 B=1` on HNetV2."""
    model.eval()
    eng = CalciteV7StreamEngine(model)
    is_hnet = isinstance(model.byte_chunker, HNetByteChunker)
    sample_text = (
        "Calcite v7 Probe 4B parity audit: Привет мир! Tokyo 東京 2026 🚀 "
        "Assigned vault token for sector Orion -> 76NT9F6M. "
        "Provide the passkey for Orion: 76NT9F6M\n"
    ) * 6
    seq_check = 128 if smoke else 192
    ids = [b + 3 for b in sample_text.encode("utf-8")[:seq_check]]

    out: dict[str, Any] = {}
    all_ok = True

    for bs in (1, 2):
        rows = [ids if r == 0 else list(reversed(ids)) for r in range(bs)]
        xb = torch.tensor(rows, dtype=torch.long, device=device)
        lg_fwd = model(xb).float()
        lg_stm, _ = eng.prefill(xb, return_all_logits=True)
        diff = (lg_fwd - lg_stm.float()).abs()
        max_err = float(diff.max().item())
        mean_err = float(diff.mean().item())
        logit_abs_max = float(lg_fwd.abs().max().item())
        rel_err = max_err / max(1.0, logit_abs_max)
        arg_match = float(
            (lg_fwd.argmax(-1) == lg_stm.float().argmax(-1)).float().mean().item() * 100.0
        )

        split_t = seq_check // 2
        st_sp = eng.init_state(batch_size=bs, device=xb.device, dtype=model.tok_emb.weight.dtype)
        outs_sp: list[torch.Tensor] = []
        lg_p1, st_sp = eng.prefill(xb[:, :split_t], state=st_sp, return_all_logits=True)
        outs_sp.append(lg_p1)
        for t in range(split_t, seq_check):
            lt, st_sp = eng.step(xb[:, t], st_sp)
            outs_sp.append(lt.unsqueeze(1))
        lg_sp = torch.cat(outs_sp, dim=1).float()
        sp_diff = (lg_fwd - lg_sp).abs()
        sp_max = float(sp_diff.max().item())
        sp_mean = float(sp_diff.mean().item())
        sp_rel = sp_max / max(1.0, logit_abs_max)
        sp_arg = float((lg_fwd.argmax(-1) == lg_sp.argmax(-1)).float().mean().item() * 100.0)

        assert mean_err < 2e-5 and sp_mean < 2e-5, (
            f"[{arm_tag} {device} B={bs}] mean >= 2e-5: full={mean_err:.3e}, split={sp_mean:.3e}"
        )
        assert rel_err < 2e-5 and sp_rel < 2e-5, (
            f"[{arm_tag} {device} B={bs}] rel >= 2e-5: full={rel_err:.3e}, split={sp_rel:.3e}"
        )
        assert max_err < 2e-4 and sp_max < 2e-4, (
            f"[{arm_tag} {device} B={bs}] max >= 2e-4: full={max_err:.3e}, split={sp_max:.3e}"
        )
        assert arg_match == 100.0 and sp_arg == 100.0

        all_ok = (
            all_ok
            and (mean_err < 2e-5)
            and (sp_mean < 2e-5)
            and (rel_err < 2e-5)
            and (sp_rel < 2e-5)
            and (max_err < 2e-4)
            and (sp_max < 2e-4)
            and (arg_match == 100.0)
            and (sp_arg == 100.0)
        )
        out[f"bs{bs}_max_abs_diff"] = round(max_err, 8)
        out[f"bs{bs}_mean_abs_diff"] = round(mean_err, 9)
        out[f"bs{bs}_rel_diff"] = round(rel_err, 8)
        out[f"bs{bs}_argmax_match_pct"] = round(arg_match, 4)
        out[f"bs{bs}_split_max_abs_diff"] = round(sp_max, 8)
        out[f"bs{bs}_split_mean_abs_diff"] = round(sp_mean, 9)
        out[f"bs{bs}_split_rel_diff"] = round(sp_rel, 8)

    # 1. CPU FP32 B=2 full + split parity
    cpu_m = copy.deepcopy(model).cpu().float().eval()
    cpu_m.set_fast_kernels(False)
    cpu_eng = CalciteV7StreamEngine(cpu_m)
    seq_cpu = 96 if smoke else 128
    ids_c = ids[:seq_cpu]
    xb_c = torch.tensor([ids_c, list(reversed(ids_c))], dtype=torch.long)
    lg_c_fwd = cpu_m(xb_c).float()
    lg_c_full, _ = cpu_eng.prefill(xb_c, return_all_logits=True)
    st_c = cpu_eng.init_state(batch_size=2, device=torch.device("cpu"), dtype=torch.float32)
    sp_c = [cpu_eng.prefill(xb_c[:, : seq_cpu // 2], state=st_c, return_all_logits=True)[0]]
    for t in range(seq_cpu // 2, seq_cpu):
        lt, st_c = cpu_eng.step(xb_c[:, t], st_c)
        sp_c.append(lt.unsqueeze(1))
    lg_c_sp = torch.cat(sp_c, dim=1).float()
    c_lmax = float(lg_c_fwd.abs().max().item())
    c_full_diff = (lg_c_fwd - lg_c_full.float()).abs()
    c_sp_diff = (lg_c_fwd - lg_c_sp).abs()
    c_full_max = float(c_full_diff.max().item())
    c_full_mean = float(c_full_diff.mean().item())
    c_full_rel = c_full_max / max(1.0, c_lmax)
    c_sp_max = float(c_sp_diff.max().item())
    c_sp_mean = float(c_sp_diff.mean().item())
    c_sp_rel = c_sp_max / max(1.0, c_lmax)
    c_arg = float((lg_c_fwd.argmax(-1) == lg_c_sp.argmax(-1)).float().mean().item() * 100.0)

    assert c_full_mean < 2e-5 and c_sp_mean < 2e-5
    assert c_full_rel < 2e-5 and c_sp_rel < 2e-5
    assert c_full_max < 2e-4 and c_sp_max < 2e-4
    assert c_arg == 100.0

    # 2. FULL-MODEL CPU FP64 B=1 parity (strict < 1e-10 on HNetV2; measured on all arms)
    fp64_full_err: float | None = None
    fp64_sp_err: float | None = None
    if is_hnet:
        cpu_m64 = copy.deepcopy(cpu_m).double().eval()
        eng64 = CalciteV7StreamEngine(cpu_m64)
        xb_64 = xb_c[:1]
        lg_64_fwd = cpu_m64(xb_64)
        lg_64_full, _ = eng64.prefill(xb_64, return_all_logits=True)
        st64 = eng64.init_state(1, torch.device("cpu"), torch.float64)
        sp64 = [eng64.prefill(xb_64[:, : seq_cpu // 2], state=st64, return_all_logits=True)[0]]
        for t in range(seq_cpu // 2, seq_cpu):
            lt, st64 = eng64.step(xb_64[:, t], st64)
            sp64.append(lt.unsqueeze(1))
        lg_64_sp = torch.cat(sp64, dim=1)
        fp64_full_err = float((lg_64_fwd - lg_64_full).abs().max().item())
        fp64_sp_err = float((lg_64_fwd - lg_64_sp).abs().max().item())
        assert fp64_full_err < 1e-11, (
            f"[{arm_tag} CPU FP64 B=1] full err >= 1e-11: {fp64_full_err:.3e}"
        )
        assert fp64_sp_err < 1e-10, (
            f"[{arm_tag} CPU FP64 B=1] split err >= 1e-10: {fp64_sp_err:.3e}"
        )
        del cpu_m64

    st_bf16 = cpu_eng.init_state(1, torch.device("cpu"), torch.bfloat16)
    live_bf16_bytes = int(st_bf16.memory_bytes())
    del cpu_m

    # 3. O(1) RAM invariance L=128 -> L=1024
    xb_1k, _ = sample_memmap_batch(val_mm, 1, 1024, np.random.default_rng(7001), device)
    _, st_128 = eng.prefill(xb_1k[:, :128])
    _, st_1024 = eng.prefill(xb_1k)
    b128 = int(st_128.memory_bytes())
    b1024 = int(st_1024.memory_bytes())
    assert b128 == b1024, f"[{arm_tag}] Ring1024 RAM grew L=128 -> L=1024: {b128} -> {b1024}"

    formula_kb = compute_v7_state_cache_kb(model.cfg, 32768, dtype_bytes=2, int_bytes=8)
    assert abs(live_bf16_bytes / 1024.0 - formula_kb) < 0.05

    all_ok = (
        all_ok
        and (c_full_mean < 2e-5)
        and (c_sp_mean < 2e-5)
        and (c_full_rel < 2e-5)
        and (c_sp_rel < 2e-5)
        and (c_full_max < 2e-4)
        and (c_sp_max < 2e-4)
        and (c_arg == 100.0)
        and (b128 == b1024)
        and ((not is_hnet) or (fp64_full_err is not None and fp64_full_err < 1e-11 and fp64_sp_err is not None and fp64_sp_err < 1e-10))
    )
    out["cpu_fp32_b2_max_abs_diff"] = round(c_full_max, 8)
    out["cpu_fp32_b2_split_max_abs_diff"] = round(c_sp_max, 8)
    out["cpu_fp32_b2_split_mean_abs_diff"] = round(c_sp_mean, 9)
    out["cpu_fp32_b2_split_rel_diff"] = round(c_sp_rel, 8)
    out["cpu_fp32_b2_argmax_match_pct"] = round(c_arg, 4)
    out["cpu_fp64_b1_full_max_abs_diff"] = fp64_full_err
    out["cpu_fp64_b1_split_max_abs_diff"] = fp64_sp_err
    out["o1_ram_constant_128_to_1024"] = True
    out["live_ring_bytes_bf16"] = live_bf16_bytes
    out["live_ring_kb_bf16"] = round(live_bf16_bytes / 1024.0, 2)
    out["live_ring_kb_fp32"] = round(b1024 / 1024.0, 2)
    out["deployed_ring_kb_bf16"] = round(formula_kb, 2)
    out["all_parity_lt_2e5"] = bool(all_ok)
    return out


@torch.no_grad()
def _collect_val_chunk_stats(
    model: CalciteV7LM, val_mm: np.ndarray, device: str, seq_len: int, *, smoke: bool
) -> dict[str, Any]:
    model.eval()
    rng = np.random.default_rng(7401)
    n_b = 2 if smoke else 8
    tot_b = 0
    tot_c = 0
    tot_mid = 0
    tot_forced = 0
    for _ in range(n_b):
        xb, _ = sample_memmap_batch(val_mm, 4 if smoke else 8, seq_len, rng, device)
        _, _, ctx = model.byte_chunker.encode_to_chunks(model.tok_emb(xb), xb)
        raw_b = (xb - 3).clamp(min=0)
        is_cont = (xb >= 3) & ((raw_b & 0xC0) == 0x80)
        tot_b += int(ctx.valid_mask.sum().item())
        tot_c += int(ctx.b_mask.sum().item())
        tot_mid += int((ctx.b_mask[:, 1:] & is_cont[:, 1:]).sum().item())
        if hasattr(ctx, "forced_mask") and ctx.forced_mask is not None:
            tot_forced += int(ctx.forced_mask.sum().item())
    assert tot_mid == 0, f"Chunker made {tot_mid} mid-UTF8 cuts on Val!"
    return {
        "val_bytes_per_chunk": round(tot_b / max(1, tot_c), 3),
        "val_mid_utf8_cuts": tot_mid,
        "val_forced_cut_pct": round(100.0 * tot_forced / max(1, tot_c), 2),
    }


def _train_p4b_arm(
    arm_tag: str,
    arm_key: str,
    router_state: dict[str, torch.Tensor] | None,
    *,
    track: str,
    train_mm: np.ndarray,
    device: str,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    batch_size: int,
    micro_bs: int,
    seq_len: int,
    seed: int,
    smoke: bool,
    tok: ByteBPETokenizer,
    tr_docs: list[str],
    tr_sents: list[str],
    train_wins: dict[str, list[list[int]]],
) -> tuple[CalciteV7LM, CalciteV7Config, dict[str, Any], list[str]]:
    spec = TIER_SPECS["S1_5M"]
    print(f"\n==================== [{track.upper()} S1_5M: {arm_key}] ====================", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    set_all_seeds(seed)
    cfg = build_calcite_v7_probe4b_config(
        arm_tag,
        tier_name="S1_5M",
        store_max_entries=None,
        n_h=4,
        smoke=smoke,
    )
    model = CalciteV7LM(cfg).to(device)
    is_hnet = isinstance(model.byte_chunker, HNetByteChunker)
    router_snap = None
    if not is_hnet:
        assert router_state is not None, f"[{arm_key}] CalciteV5Chunker requires frozen router state"
        model.byte_chunker.load_frozen_router(router_state)
        router_snap = _snapshot_v5_router_params(model)

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    utf8_chk = _check_v5_utf8_zero_mid_cuts(model, device)
    assert utf8_chk["zero_mid_utf8_cuts"], f"[{arm_key}] Mid-UTF8 cuts: {utf8_chk}"

    if track == "lm":
        rng_probe = np.random.default_rng(seed + 999)
        xb_p, yb_p = sample_memmap_batch(train_mm, min(8, batch_size), seq_len, rng_probe, device)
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
            min(8, batch_size),
            seq_len,
            random.Random(seed + 992),
            np.random.default_rng(seed + 993),
        )
        xb_p, yb_p = xb_c.to(device), yb_c.to(device)

    gate2 = _run_v7_gate2_probe(model, xb_p, yb_p, device, use_amp)
    gate2["utf8_tracer"] = utf8_chk
    print(
        f"  [Gate-2 {arm_key}] params={n_params:,} (trainable={n_trainable:,}) | "
        f"trunk={cfg.trunk_mode} chunker={cfg.chunker_mode}(hnet_v2={cfg.hnet_v2}) | "
        f"init_ce={gate2['init_ce']} | live_grads={gate2['live_finite_grad_tensors']}/{gate2['trainable_params_tensors']} | "
        f"init_bpc={utf8_chk['mean_chunk_bytes']}",
        flush=True,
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

    cur_mbs = min(batch_size, micro_bs)
    warmup_measure_steps = 2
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

            while True:
                opt.zero_grad(set_to_none=True)
                n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
                ce_acc_t: torch.Tensor | None = None
                try:
                    for st in range(0, batch_size, cur_mbs):
                        xb = xb_f[st : st + cur_mbs]
                        yb = yb_f[st : st + cur_mbs]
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
                            loss = (ce + V7_SPARSITY_WEIGHT * model.get_sparsity_loss()) / float(
                                n_acc
                            )
                        loss.backward()
                        ce_d = ce.detach()
                        ce_acc_t = ce_d if ce_acc_t is None else (ce_acc_t + ce_d)
                    break
                except torch.cuda.OutOfMemoryError:
                    if cur_mbs <= 2:
                        raise
                    cur_mbs = max(2, cur_mbs // 2)
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    print(f"  [OOM adapt] {arm_key} step={step}: mbs -> {cur_mbs}", flush=True)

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
                n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
                ce_v = float(ce_acc_t.item()) / float(n_acc) if ce_acc_t is not None else 0.0
                gn_v = float(gn_t.item())
                bpc_v = (
                    float(model.byte_chunker.last_chunk_ratio)
                    if hasattr(model.byte_chunker, "last_chunk_ratio")
                    else float(model.byte_chunker._last_chunk_ratio_t.item())
                )
                ce_history[step] = round(ce_v, 4)
                grad_norms[step] = round(gn_v, 3)
                bpc_history[step] = round(bpc_v, 3)
                print(
                    f"  [{arm_key:30s}] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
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
    peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else 0.0
    peak_res_mb = round(torch.cuda.max_memory_reserved() / (1024**2), 1) if device == "cuda" else 0.0

    assert gpu_step1_digest == batch_digests[0], f"{arm_key} step-1 batch digest mismatch!"
    assert gpu_last_digest == batch_digests[-1], f"{arm_key} final batch digest mismatch!"
    if router_snap is not None:
        _assert_v5_router_unchanged(model, router_snap, arm_key)

    del opt
    model.eval()
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    train_info = {
        "arm": arm_key,
        "probe4b_tag": arm_tag,
        "trunk_mode": cfg.trunk_mode,
        "chunker_mode": cfg.chunker_mode,
        "hnet_v2": bool(cfg.hnet_v2),
        "use_byte_engram": bool(cfg.use_byte_engram),
        "uses_frozen_router": bool(not is_hnet),
        "params_total": n_params,
        "params_trainable": n_trainable,
        "compiled": False,
        "gate2_init": gate2,
        "steps": int(total_steps),
        "batch_size": batch_size,
        "micro_bs_final": int(cur_mbs),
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


def _eval_p4b_track_3a(
    arm_tag: str,
    arm_key: str,
    model: CalciteV7LM,
    cfg: CalciteV7Config,
    train_meta: dict[str, Any],
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    device: str,
    seq_len: int,
    smoke: bool,
    rope_32k_kb: float,
) -> dict[str, Any]:
    spec = TIER_SPECS["S1_5M"]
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
        n_batches=2 if smoke else 12,
        batch_size_ood=2 if smoke else 4,
        reuse_l_in_bpb=val_bpb,
    )
    ow6 = eval_openweb_6domains_any_byte_lm(
        model, eval_wins, device=device, batch_size=8 if smoke else spec.ow6_eval_bs
    )
    assert float(ow6["max_mid_utf8_split_pct"]) == 0.0, f"[{arm_key}] OW6 mid-UTF8 cuts > 0!"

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
    val_chunk_stats = _collect_val_chunk_stats(model, val_mm, device, seq_len, smoke=smoke)
    cache_info = _compute_v7_32k_cache_info(
        model, cfg, "v7_ring", val_mm, device, smoke, rope_32k_kb
    )
    decode_bench = _benchmark_p4b_decode(model, device=device, smoke=smoke)
    parity_info = _audit_p4b_stream_parity(model, arm_tag, val_mm, device, smoke=smoke)
    dp_tel = _collect_dp_telemetry(model, val_mm, device, smoke=smoke)

    l2k_key = "bpb_L512" if smoke else "bpb_L2048"
    l8k_v = long_ctx.get("L_8192") or {}
    l32k_v = long_ctx.get("L_32768") or {}
    fp64_s = parity_info.get("cpu_fp64_b1_split_max_abs_diff")
    fp64_str = f"{fp64_s:.2e}" if fp64_s is not None else "n/a"
    print(
        f"  [3A S1_5M EVAL {arm_key:30s}] Val={val_bpb:.4f} OW6={ow6['mean_openweb_bpb']:.4f} "
        f"L2K={extrap.get(l2k_key)} L8K={l8k_v.get('bpb')} L32K={l32k_v.get('bpb')} | "
        f"ICL={icl_res['mean_target_bpb']}BPB ({icl_res['mean_byte_acc_pct']}%) | "
        f"bpc_val={val_chunk_stats['val_bytes_per_chunk']} | 32K_KB={cache_info['cache_32k_kb_bf16']} | "
        f"dec_gpu={((decode_bench.get('gpu') or {}).get('decode_bps'))}B/s | "
        f"fp64_sp={fp64_str}",
        flush=True,
    )
    return {
        "arm": arm_key,
        "train": train_meta,
        "cache_32k": cache_info,
        "chunk_stats": val_chunk_stats,
        "live_decode_throughput": decode_bench,
        "streaming_parity": parity_info,
        "delta_product_telemetry": dp_tel,
        "eval": {
            "val_bpb": val_bpb,
            "two_sigma_bpb": round(2.0 * sem, 5),
            "phase_m_ref_two_sigma_bpb": TWO_SIGMA_REF_BPB,
            "extrap": extrap,
            "openweb_6": ow6,
            "long_context": long_ctx,
            "zero_shot_icl": icl_res,
            "zero_shot_paraphrase": para_zero,
        },
    }


def _eval_p4b_track_3b(
    arm_tag: str,
    arm_key: str,
    model: CalciteV7LM,
    cfg: CalciteV7Config,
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
    spec = TIER_SPECS["S1_5M"]
    model.eval()
    para_lengths = (256, 512) if smoke else (512, 1500, 4096, 8192)
    para_n = 4 if smoke else 16
    para_vlen = 4 if smoke else 8

    para = eval_paraphrase_suite(
        model, val_mm, device=device, lengths=para_lengths, n_samples=para_n, val_len=para_vlen
    )
    cog = eval_cognitive_v2(
        model, tok, s5_suites, ov_suites, trap_suites, device=device, batch_size=8 if smoke else 24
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
    assert float(ow6["max_mid_utf8_split_pct"]) == 0.0, f"[{arm_key}] 3B OW6 mid-UTF8 cuts > 0!"

    val_chunk_stats = _collect_val_chunk_stats(
        model, val_mm, device, 256 if smoke else 512, smoke=smoke
    )
    cache_info = _compute_v7_32k_cache_info(
        model, cfg, "v7_ring", val_mm, device, smoke, rope_32k_kb
    )
    parity_info = _audit_p4b_stream_parity(model, arm_tag, val_mm, device, smoke=smoke)
    dp_tel = _collect_dp_telemetry(model, val_mm, device, smoke=smoke)

    sm = para["summary_by_length"]
    l1500 = sm.get("L_1500") or sm.get("L_512") or {}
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
        f"  [3B S1_5M EVAL {arm_key:30s}] S5={s5_k2:.1f}/{s5_k4:.1f}/{s5_k8:.1f}/{s5_k16:.1f}% | "
        f"Ndl@1500={l1500.get('needle_exact_pct')}% (b={l1500.get('needle_byte_pct')}%) "
        f"OV={l1500.get('ov_new_exact_pct')}%/{l1500.get('ov_stale_exact_pct')}% "
        f"Trap={l1500.get('trap_refusal_pct')}% | Ndl@8192={l8192.get('needle_exact_pct')}% | "
        f"Val={val_bpb:.4f} bpc={val_chunk_stats['val_bytes_per_chunk']} "
        f"forced={val_chunk_stats['val_forced_cut_pct']}%",
        flush=True,
    )
    return {
        "arm": arm_key,
        "train": train_meta,
        "cache_32k": cache_info,
        "chunk_stats": val_chunk_stats,
        "streaming_parity": parity_info,
        "delta_product_telemetry": dp_tel,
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


def _compute_probe4b_gates(
    payload: dict[str, Any], p3_ref: dict[str, Any] | None
) -> dict[str, Any]:
    arms_3a = (payload.get("track_3a_pure_lm") or {}).get("arms") or {}
    arms_3b = (payload.get("track_3b_paired_cog_paraphrase") or {}).get("arms") or {}
    g: dict[str, Any] = {}

    all_par_ok = True
    all_zero_utf8 = True
    max_fp64_split = 0.0
    for sec in (arms_3a, arms_3b):
        for a_val in sec.values():
            p = a_val.get("streaming_parity") or {}
            if not (p.get("all_parity_lt_2e5") and p.get("o1_ram_constant_128_to_1024")):
                all_par_ok = False
            fp64_s = p.get("cpu_fp64_b1_split_max_abs_diff")
            if fp64_s is not None:
                max_fp64_split = max(max_fp64_split, float(fp64_s))
            ow = (a_val.get("eval") or {}).get("openweb_6") or {}
            if float(ow.get("max_mid_utf8_split_pct", 1.0)) != 0.0:
                all_zero_utf8 = False

    g["all_arms_stream_parity_ok"] = bool(all_par_ok and bool(arms_3a or arms_3b))
    g["all_arms_zero_mid_utf8_cuts"] = bool(all_zero_utf8 and bool(arms_3a or arms_3b))
    g["max_hnet_v2_cpu_fp64_split_err"] = max_fp64_split

    if p3_ref is not None:
        for _tag, akey in ARM_SPECS:
            a3a = arms_3a.get(akey)
            if a3a is not None:
                g[f"val_3a_{_tag}_vs_p3_ctrl"] = round(
                    float(a3a["eval"]["val_bpb"]) - float(p3_ref["track_3a_val_bpb"]), 4
                )
            a3b = arms_3b.get(akey)
            if a3b is not None:
                g[f"s5_k16_{_tag}_vs_p3_ctrl"] = round(
                    float(a3b["eval"]["s5_k16_pct"]) - float(p3_ref["track_3b_s5"]["k16"]), 2
                )
    return g


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Phase R Probe 4B: Calcite v7 Via Negativa PureDP + Forensic HNetV2 (S1_5M)"
    )
    ap.add_argument("--track", choices=("lm", "cog", "all"), default="all")
    ap.add_argument("--steps-lm", type=int, default=800)
    ap.add_argument("--steps-cog", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data_cache")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", "--smoke-local", dest="smoke", action="store_true")
    args = ap.parse_args(argv)

    PHASE_R_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = (
        args.out
        if args.out is not None
        else (
            PHASE_R_OUT_DIR
            / (
                "smoke_probe4b_s1_5m_via_negativa.json"
                if args.smoke
                else "probe4b_s1_5m_via_negativa.json"
            )
        )
    )
    device = "cuda" if has_usable_cuda() else "cpu"
    spec = TIER_SPECS["S1_5M"]
    t0_all = time.perf_counter()

    assert BASELINE_S1_JSON.is_file(), f"Missing baseline JSON: {BASELINE_S1_JSON}"
    base_json = json.loads(BASELINE_S1_JSON.read_text(encoding="utf-8"))
    base_3a_arm = base_json["track_3a_pure_lm"]["arms"]["Calcite_v5_Ring1024_5M_1phase"]
    base_3b_arm = base_json["track_3b_paired_cog_paraphrase"]["arms"][
        "Calcite_v5_Ring1024_5M_1phase"
    ]
    base_ref = {
        "source_json": str(BASELINE_S1_JSON.relative_to(ROOT_DIR)),
        "arm": "Calcite_v5_Ring1024_5M_1phase",
        "params_total": base_3a_arm["train"]["params_total"],
        "ring1024_32k_kb_bf16": base_3a_arm["cache_32k"]["cache_32k_kb_bf16"],
        "track_3a_step1_digest": base_3a_arm["train"]["step1_digest"],
        "track_3a_last_digest": base_3a_arm["train"]["last_digest"],
        "track_3a_val_bpb": base_3a_arm["eval"]["val_bpb"],
        "track_3b_step1_digest": base_3b_arm["train"]["step1_digest"],
        "track_3b_last_digest": base_3b_arm["train"]["last_digest"],
    }

    p3_ref: dict[str, Any] | None = None
    if PROBE3_REF_JSON.is_file():
        p3_j = json.loads(PROBE3_REF_JSON.read_text(encoding="utf-8"))
        p3_3a = (p3_j.get("track_3a_pure_lm") or {}).get("arms", {}).get(
            "Calcite_v7_P3_IsoParam_T1"
        )
        p3_3b = (p3_j.get("track_3b_paired_cog_paraphrase") or {}).get("arms", {}).get(
            "Calcite_v7_P3_IsoParam_T1"
        )
        if p3_3a is not None and p3_3b is not None:
            p3_ref = {
                "source_json": str(PROBE3_REF_JSON.relative_to(ROOT_DIR)),
                "arm": "Calcite_v7_P3_IsoParam_T1",
                "params_total": p3_3a["train"]["params_total"],
                "ring1024_32k_kb_bf16": p3_3a["cache_32k"]["cache_32k_kb_bf16"],
                "track_3a_val_bpb": p3_3a["eval"]["val_bpb"],
                "track_3a_ow6_bpb": p3_3a["eval"]["openweb_6"]["mean_openweb_bpb"],
                "track_3a_icl_bpb": p3_3a["eval"]["zero_shot_icl"]["mean_target_bpb"],
                "track_3a_icl_acc_pct": p3_3a["eval"]["zero_shot_icl"]["mean_byte_acc_pct"],
                "track_3b_s5": {
                    k: p3_3b["eval"]["cognitive"]["s5"][k]["exact_pct"]
                    for k in ("k2", "k4", "k8", "k16")
                },
                "track_3b_needle_1500_exact_pct": p3_3b["eval"]["paraphrase"][
                    "summary_by_length"
                ]["L_1500"]["needle_exact_pct"],
                "track_3b_ov_1500_new_pct": p3_3b["eval"]["paraphrase"]["summary_by_length"][
                    "L_1500"
                ]["ov_new_exact_pct"],
                "track_3b_ov_1500_stale_pct": p3_3b["eval"]["paraphrase"]["summary_by_length"][
                    "L_1500"
                ]["ov_stale_exact_pct"],
                "track_3b_trap_1500_pct": p3_3b["eval"]["paraphrase"]["summary_by_length"][
                    "L_1500"
                ]["trap_refusal_pct"],
            }

    router_state: dict[str, torch.Tensor] | None = None
    if not args.smoke:
        assert FROZEN_ROUTER_PATH.is_file(), f"Missing frozen router: {FROZEN_ROUTER_PATH}"
        router_state = torch.load(FROZEN_ROUTER_PATH, map_location="cpu", weights_only=True)
    else:
        # In smoke mode, build a tiny dummy router state matching smoke b_dim=16
        cfg_tmp = build_calcite_v7_probe4b_config("pure_dp_v5", "S1_5M", smoke=True)
        m_tmp = CalciteV7LM(cfg_tmp)
        router_state = {
            k: v.detach().cpu().clone()
            for k, v in m_tmp.byte_chunker.state_dict().items()
            if k.startswith("router.")
        }
        del m_tmp

    tok = ByteBPETokenizer(merges=[])
    train_bin, val_bin = ensure_phase_k_corpus(args.data_dir)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)

    seq_eval_ow = 128 if args.smoke else 512
    n_eval_cog = 16 if args.smoke else 150
    _tr_s, eval_wins, s5_suites, ov_suites, trap_suites = build_eval_bundles(
        ROOT_DIR, tok, n_eval=n_eval_cog, seq_len=seq_eval_ow
    )

    if out_path.is_file() and (args.resume or args.track != "all"):
        payload: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {}

    payload["meta"] = {
        "phase": "Phase_R_Probe4B_Calcite_v7_ViaNegativa_PureDP_HNetV2",
        "tier": "S1_5M",
        "arms": [a[1] for a in ARM_SPECS],
        "seed": int(args.seed),
        "smoke": bool(args.smoke),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "steps_lm": 10 if args.smoke else int(args.steps_lm),
        "steps_cog": 10 if args.smoke else int(args.steps_cog),
        "base_lr": spec.base_lr,
        "min_lr": spec.min_lr,
        "muon_lr_mult": spec.muon_lr_mult,
        "use_compile": False,
        "last_track_run": args.track,
    }
    payload["baseline_v6_denseptr_v3"] = base_ref
    if p3_ref is not None:
        payload["baseline_v7_p3_isoparam_t1"] = p3_ref
    save_json_atomic(out_path, payload)

    rope_32k_kb = _get_rope_32k_kb(spec, args.smoke)

    # ---------------- Track 3A (Pure LM) ----------------
    if args.track in ("lm", "all"):
        steps_lm = 10 if args.smoke else int(args.steps_lm)
        seq_len = 128 if args.smoke else 512
        warmup = 2 if args.smoke else 40
        decay = 4 if args.smoke else 250
        batch_size = 8 if args.smoke else 64
        micro_bs = 4 if args.smoke else spec.micro_bs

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
            assert exp_d1 == base_ref["track_3a_step1_digest"]
            assert exp_d_last == base_ref["track_3a_last_digest"]

        tr_sec = payload.get("track_3a_pure_lm") if args.resume else None
        arms_out: dict[str, Any] = dict((tr_sec or {}).get("arms") or {})

        def _flush_3a() -> None:
            payload["track_3a_pure_lm"] = {
                "steps": steps_lm,
                "batch_size": batch_size,
                "micro_bs": micro_bs,
                "seq_len": seq_len,
                "rope_32k_kv_kb": rope_32k_kb,
                "expected_step1_digest": exp_d1,
                "expected_last_digest": exp_d_last,
                "bit_identical_to_v6_baseline": (
                    (
                        exp_d1 == base_ref["track_3a_step1_digest"]
                        and exp_d_last == base_ref["track_3a_last_digest"]
                    )
                    if ((not args.smoke) and steps_lm == 800 and int(args.seed) == 2026)
                    else None
                ),
                "arms": arms_out,
            }
            payload["probe4b_gates"] = _compute_probe4b_gates(payload, p3_ref)
            save_json_atomic(out_path, payload)

        for arm_tag, arm_key in ARM_SPECS:
            ckpt_p = PHASE_R_OUT_DIR / f"probe4b_s1_5m_{arm_tag}_lm.pt"
            if args.resume and arm_key in arms_out:
                tr_s = arms_out[arm_key].get("train") or {}
                assert tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last
                print(f"\n[Resume Track 3A] Skipping finished `{arm_key}`.", flush=True)
                continue

            if args.resume and (not args.smoke) and ckpt_p.is_file():
                blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                tr_s = (blob.get("meta") or {}).get("train_meta") or {}
                if tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last:
                    print(f"\n[Resume Track 3A] Loaded verified ckpt `{ckpt_p.name}`.", flush=True)
                    sd_cpu = blob["state_dict"]
                    ring_m, ring_cfg = _make_p4b_copy(
                        sd_cpu, arm_tag, store_max_entries=1024, device=device, smoke=False
                    )
                    arms_out[arm_key] = _eval_p4b_track_3a(
                        arm_tag,
                        arm_key,
                        ring_m,
                        ring_cfg,
                        tr_s,
                        val_mm,
                        eval_wins,
                        device,
                        seq_len,
                        False,
                        rope_32k_kb,
                    )
                    del ring_m, sd_cpu, blob
                    gc.collect()
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    _flush_3a()
                    continue

            model, _cfg_tr, train_meta, digests = _train_p4b_arm(
                arm_tag,
                arm_key,
                router_state if arm_tag == "pure_dp_v5" else None,
                track="lm",
                train_mm=train_mm,
                device=device,
                total_steps=steps_lm,
                warmup_steps=warmup,
                decay_steps=decay,
                batch_size=batch_size,
                micro_bs=micro_bs,
                seq_len=seq_len,
                seed=int(args.seed),
                smoke=bool(args.smoke),
                tok=tok,
                tr_docs=[],
                tr_sents=[],
                train_wins={},
            )
            assert digests[0] == exp_d1 and digests[-1] == exp_d_last
            sd_cpu = _unwrap_v5_state_dict(model)
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            ring_m, ring_cfg = _make_p4b_copy(
                sd_cpu, arm_tag, store_max_entries=1024, device=device, smoke=bool(args.smoke)
            )
            if not args.smoke:
                save_v7_checkpoint(
                    ckpt_p,
                    ring_m,
                    meta={
                        "tier": "S1_5M",
                        "probe4b_tag": arm_tag,
                        "track": "lm",
                        "seed": int(args.seed),
                        "train_meta": train_meta,
                    },
                )

            arms_out[arm_key] = _eval_p4b_track_3a(
                arm_tag,
                arm_key,
                ring_m,
                ring_cfg,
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

        steps_cog = 10 if args.smoke else int(args.steps_cog)
        seq_len = 512
        warmup = 2 if args.smoke else 60
        decay = 4 if args.smoke else 400
        batch_size = 8 if args.smoke else 64
        micro_bs = 4 if args.smoke else spec.micro_bs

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
            assert exp_d1 == base_ref["track_3b_step1_digest"]
            assert exp_d_last == base_ref["track_3b_last_digest"]

        tr_sec = payload.get("track_3b_paired_cog_paraphrase") if args.resume else None
        arms_out_3b: dict[str, Any] = dict((tr_sec or {}).get("arms") or {})

        def _flush_3b() -> None:
            payload["track_3b_paired_cog_paraphrase"] = {
                "steps": steps_cog,
                "batch_size": batch_size,
                "micro_bs": micro_bs,
                "seq_len": seq_len,
                "mixture": "20% train_mm prose + 35% S_5 + 45% OOD-disjoint paraphrase (1-phase)",
                "disjoint_audit": disjoint_info,
                "expected_step1_digest": exp_d1,
                "expected_last_digest": exp_d_last,
                "bit_identical_to_v6_baseline": (
                    (
                        exp_d1 == base_ref["track_3b_step1_digest"]
                        and exp_d_last == base_ref["track_3b_last_digest"]
                    )
                    if ((not args.smoke) and steps_cog == 1200 and int(args.seed) == 2026)
                    else None
                ),
                "arms": arms_out_3b,
            }
            payload["probe4b_gates"] = _compute_probe4b_gates(payload, p3_ref)
            save_json_atomic(out_path, payload)

        for arm_tag, arm_key in ARM_SPECS:
            ckpt_p = PHASE_R_OUT_DIR / f"probe4b_s1_5m_{arm_tag}_cog.pt"
            if args.resume and arm_key in arms_out_3b:
                tr_s = arms_out_3b[arm_key].get("train") or {}
                assert tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last
                print(f"\n[Resume Track 3B] Skipping finished `{arm_key}`.", flush=True)
                continue

            if args.resume and (not args.smoke) and ckpt_p.is_file():
                blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                tr_s = (blob.get("meta") or {}).get("train_meta") or {}
                if tr_s.get("step1_digest") == exp_d1 and tr_s.get("last_digest") == exp_d_last:
                    print(f"\n[Resume Track 3B] Loaded verified ckpt `{ckpt_p.name}`.", flush=True)
                    sd_cpu = blob["state_dict"]
                    ring_m, ring_cfg = _make_p4b_copy(
                        sd_cpu, arm_tag, store_max_entries=1024, device=device, smoke=False
                    )
                    arms_out_3b[arm_key] = _eval_p4b_track_3b(
                        arm_tag,
                        arm_key,
                        ring_m,
                        ring_cfg,
                        tr_s,
                        val_mm,
                        eval_wins_512,
                        s5_suites,
                        ov_suites,
                        trap_suites,
                        tok,
                        device,
                        False,
                        rope_32k_kb,
                    )
                    del ring_m, sd_cpu, blob
                    gc.collect()
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    _flush_3b()
                    continue

            model, _cfg_tr, train_meta, digests = _train_p4b_arm(
                arm_tag,
                arm_key,
                router_state if arm_tag == "pure_dp_v5" else None,
                track="cog",
                train_mm=train_mm,
                device=device,
                total_steps=steps_cog,
                warmup_steps=warmup,
                decay_steps=decay,
                batch_size=batch_size,
                micro_bs=micro_bs,
                seq_len=seq_len,
                seed=int(args.seed),
                smoke=bool(args.smoke),
                tok=tok,
                tr_docs=tr_docs,
                tr_sents=tr_sents,
                train_wins=train_wins,
            )
            assert digests[0] == exp_d1 and digests[-1] == exp_d_last
            sd_cpu = _unwrap_v5_state_dict(model)
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            ring_m, ring_cfg = _make_p4b_copy(
                sd_cpu, arm_tag, store_max_entries=1024, device=device, smoke=bool(args.smoke)
            )
            if not args.smoke:
                save_v7_checkpoint(
                    ckpt_p,
                    ring_m,
                    meta={
                        "tier": "S1_5M",
                        "probe4b_tag": arm_tag,
                        "track": "cog",
                        "seed": int(args.seed),
                        "train_meta": train_meta,
                    },
                )

            arms_out_3b[arm_key] = _eval_p4b_track_3b(
                arm_tag,
                arm_key,
                ring_m,
                ring_cfg,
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

    payload["meta"]["total_wall_s"] = round(time.perf_counter() - t0_all, 1)
    payload["probe4b_gates"] = _compute_probe4b_gates(payload, p3_ref)
    save_json_atomic(out_path, payload)
    print(f"\n[Probe 4B] Saved summary -> {out_path} ({payload['meta']['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
