"""
Phase X3: Calcite-X S2_25M Breakthrough Synthesis Showdown
(`scripts/phase_x/run_phase_x3_s2_showdown.py`).

Controlled S2_25M (25M active dense params) showdown comparing ONLY the empirically
proven Phase X1 winners against untouched `Calcite v7 S2_25M` on bit-identical fresh
6-domain UTF-8 batches (`en_edu`, `en_cosmo`, `code_py`, `math_edu`, `ru_web`, `zh_web`):
  - `S2_X0_CalciteV7`: baseline `Calcite v7-Minimal S2_25M` (`MuonAdamWHybrid polar4`).
  - `S2_X1_CalciteX_Engram_Magma`: `ByteChunkEngram` (`O(1)` offloadable lookup) + `MagmaMuonWrapper`.
  - `S2_X2_CalciteX_Engram_Mobius_Magma`: `S2_X1` + iso-param `MobiusSharedKnowledgeBank` (12 experts, top-2).

Evaluates:
  1. Held-out multi-domain `ValMD384` (paired 95% CI), all 6 per-domain val splits,
     `ValOW384`, `OW6` (0.00% mid-UTF8), and long-context `L2048` / `L8192`.
  2. REAL External Standard Zero-Shot Benchmarks (`ARC-Easy`, `ARC-Challenge`, `PIQA`,
     `HellaSwag`, `WinoGrande`, `LAMBADA-OpenAI`) with exact paired McNemar p-values
     against `S2_X0_CalciteV7` (testing whether offloading lexical memorization lifts
     downstream reasoning & commonsense accuracy, not just byte BPB!).
  3. Edge & Host-RAM Offload Audit: INT8 per-row quantization of sparse Engram tables
     (0 GPU VRAM at inference) + exact O(1) streaming state footprint.
"""

from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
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
    DATA_CACHE_DIR,
    ByteBPETokenizer,
    build_eval_bundles,
    eval_openweb_6domains_any_byte_lm,
    load_utf8_corpus_array,
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from experiments.cram_gsm8k.gsm8k_cram_solver import wilson_95_ci  # noqa: E402
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_r.eval_phase_t_external import (  # noqa: E402
    _enc_bytes,
    _load_external_tasks,
    score_continuation_logprobs,
)
from scripts.phase_x.calcite_x_modules import (  # noqa: E402
    CalciteXConfig,
    CalciteXLM,
    MagmaMuonWrapper,
)
from scripts.phase_x.run_phase_x1_lang_tournament import (  # noqa: E402
    DOMAIN_WEIGHTS,
    MULTIDOMAIN_DIR,
    PHASE_X_OUT_DIR,
    _amp_ctx,
    _batch_digest,
    _cuda_cleanup,
    build_in_ram_multidomain_batches,
    eval_memmap_per_seq_bpb,
    paired_ci_95,
)
from scripts.scale_v7.scale_configs import SCALE_TIER_SPECS, build_scale_v7_config  # noqa: E402


def _mcnemar_exact_p(cand_ok: list[bool], base_ok: list[bool]) -> dict[str, Any]:
    """Two-sided exact binomial McNemar test on discordant pairs `(n10, n01)`."""
    assert len(cand_ok) == len(base_ok)
    n10 = sum(1 for c, b in zip(cand_ok, base_ok) if c and not b)
    n01 = sum(1 for c, b in zip(cand_ok, base_ok) if (not c) and b)
    n = n10 + n01
    if n == 0:
        p_val = 1.0
    else:
        k = min(n10, n01)
        # Exact two-sided binomial sum P(X <= k) * 2 under Bin(n, 0.5)
        log_half_n = -float(n) * math.log(2.0)
        tail = 0.0
        for i in range(k + 1):
            log_c = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            tail += math.exp(log_c + log_half_n)
        p_val = min(1.0, 2.0 * tail)
    return {"n10_cand_only": int(n10), "n01_base_only": int(n01), "p_value": round(p_val, 6)}


def _eval_external_with_vectors(
    model: CalciteXLM,
    tasks: dict[str, Any],
    *,
    device: str,
    batch_size: int = 24,
) -> tuple[dict[str, Any], dict[str, list[bool]]]:
    """Runs zero-shot external suite and returns BOTH summary dicts AND per-item correctness vectors."""
    ext_summary: dict[str, Any] = {}
    ok_vecs: dict[str, list[bool]] = {}

    for name in ("ARC-Easy", "ARC-Challenge", "PIQA", "HellaSwag", "WinoGrande"):
        hf_repo, split, n_tot, items = tasks[name]
        t0 = time.perf_counter()
        flat_pairs: list[tuple[list[int], list[int]]] = []
        offsets: list[tuple[int, int, int]] = []
        for ctx_str, choices, gold_idx in items:
            st = len(flat_pairs)
            for ch in choices:
                if isinstance(ch, tuple):
                    c_j, t_j = ch
                    flat_pairs.append((_enc_bytes(str(c_j)), _enc_bytes(str(t_j))))
                else:
                    flat_pairs.append((_enc_bytes(ctx_str), _enc_bytes(str(ch))))
            offsets.append((st, len(flat_pairs), int(gold_idx)))

        scored = score_continuation_logprobs(
            model, flat_pairs, device=device, batch_size=batch_size, run_store=False
        )
        raw_hits: list[bool] = []
        norm_hits: list[bool] = []
        chance_sum = 0.0
        for st, en, gold in offsets:
            cands = scored[st:en]
            r_pred = max(range(len(cands)), key=lambda j: cands[j][0])
            n_pred = max(range(len(cands)), key=lambda j: cands[j][1])
            raw_hits.append(r_pred == gold)
            norm_hits.append(n_pred == gold)
            chance_sum += 1.0 / float(max(1, len(cands)))

        n_eval = len(items)
        n_norm = sum(norm_hits)
        n_raw = sum(raw_hits)
        norm_pct = 100.0 * n_norm / max(1, n_eval)
        raw_pct = 100.0 * n_raw / max(1, n_eval)
        ci_norm = wilson_95_ci(n_norm, n_eval)
        dt = time.perf_counter() - t0
        print(
            f"    [{name:14s} | n={n_eval}] acc_norm={norm_pct:5.2f}% [{ci_norm[0]:.1f},{ci_norm[1]:.1f}] "
            f"| acc_raw={raw_pct:5.2f}% | chance={100.0*chance_sum/max(1,n_eval):4.1f}% ({dt:.1f}s)",
            flush=True,
        )
        ext_summary[name] = {
            "hf_repo": hf_repo,
            "split": split,
            "n_eval": int(n_eval),
            "n_total": int(n_tot),
            "acc_norm_pct": round(norm_pct, 2),
            "acc_norm_ci95": [round(ci_norm[0], 2), round(ci_norm[1], 2)],
            "acc_raw_pct": round(raw_pct, 2),
            "chance_pct": round(100.0 * chance_sum / max(1, n_eval), 2),
        }
        ok_vecs[name] = norm_hits

    # LAMBADA-OpenAI (final-word exact match + target BPB + word PPL)
    hf_repo, split, n_tot, lb_pairs = tasks["LAMBADA"]
    t0 = time.perf_counter()
    scored_lb = score_continuation_logprobs(
        model, lb_pairs, device=device, batch_size=batch_size, run_store=False
    )
    lb_hits = [bool(ex) for _, _, ex in scored_lb]
    n_lb = len(lb_hits)
    tot_nll = -sum(slp for slp, _, _ in scored_lb)
    tot_bytes = sum(len(tgt) for _, tgt in lb_pairs)
    bpb = (tot_nll / max(1, tot_bytes)) / math.log(2.0)
    word_ppl = math.exp(min(50.0, tot_nll / max(1, n_lb)))
    acc_pct = 100.0 * sum(lb_hits) / max(1, n_lb)
    ci_lb = wilson_95_ci(sum(lb_hits), n_lb)
    dt = time.perf_counter() - t0
    print(
        f"    [{'LAMBADA-OpenAI':14s} | n={n_lb}] exact={acc_pct:5.2f}% [{ci_lb[0]:.1f},{ci_lb[1]:.1f}] "
        f"| target_bpb={bpb:.4f} | word_ppl={word_ppl:.1f} ({dt:.1f}s)",
        flush=True,
    )
    ext_summary["LAMBADA"] = {
        "hf_repo": hf_repo,
        "split": split,
        "n_eval": int(n_lb),
        "n_total": int(n_tot),
        "exact_match_pct": round(acc_pct, 2),
        "exact_match_ci95": [round(ci_lb[0], 2), round(ci_lb[1], 2)],
        "target_bpb": round(bpb, 4),
        "word_ppl": round(word_ppl, 2),
    }
    ok_vecs["LAMBADA"] = lb_hits

    return ext_summary, ok_vecs


@torch.no_grad()
def _audit_engram_int8_offload(
    model: CalciteXLM,
    val_md_mm: np.ndarray,
    *,
    n_seqs: int,
    seq_len: int,
    eval_bs: int,
    seed: int,
    device: str,
    fp_bpb: float,
) -> dict[str, Any]:
    """
    Tests DeepSeek Engram Host-RAM INT8 quantization & O(1) streaming state footprint:
    quantizes all `engram_emb_tables` per-row symmetric INT8 (`1 byte/param` in Host RAM,
    `0` GPU VRAM needed at inference), measures exact BPB degradation, and restores weights.
    """
    tables: list[torch.nn.Embedding] = []
    if model.byte_engram is not None:
        tables.extend(list(model.byte_engram.block.engram_emb_tables))
    if model.chunk_engram is not None:
        tables.extend(list(model.chunk_engram.block.engram_emb_tables))
    if not tables:
        return {}

    fp_slice_bpb, _, _ = eval_memmap_per_seq_bpb(
        model, val_md_mm, n_seqs=n_seqs, seq_len=seq_len, eval_bs=eval_bs, seed=seed, device=device
    )

    backups = [t.weight.detach().clone() for t in tables]
    total_elems = 0
    for tbl in tables:
        w = tbl.weight.data.float()
        total_elems += int(w.numel())
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
        tbl.weight.data.copy_(q.to(tbl.weight.dtype))

    int8_bpb, _, _ = eval_memmap_per_seq_bpb(
        model, val_md_mm, n_seqs=n_seqs, seq_len=seq_len, eval_bs=eval_bs, seed=seed, device=device
    )

    for tbl, orig in zip(tables, backups):
        tbl.weight.data.copy_(orig)

    # Exact O(1) streaming state added by ByteEngram + ChunkEngram (independent of sequence length!)
    d = int(model.cfg.d_model)
    extra_stream_bytes = (3 * d * 2) * (1 if model.byte_engram else 0) + (3 * d * 2) * (
        1 if model.chunk_engram else 0
    ) + 32
    total_rows = sum(int(t.num_embeddings) for t in tables)
    host_ram_mb = (total_elems + 2 * total_rows) / (1024.0 * 1024.0)

    del fp_bpb
    return {
        "sparse_engram_params": int(total_elems),
        "host_ram_int8_mb": round(host_ram_mb, 2),
        "gpu_vram_offloaded_mb": 0.0,
        "extra_o1_stream_state_kb": round(extra_stream_bytes / 1024.0, 3),
        "val_md_bpb_fp": round(fp_slice_bpb, 5),
        "val_md_bpb_int8_tables": round(int8_bpb, 5),
        "delta_int8_bpb": round(int8_bpb - fp_slice_bpb, 5),
    }


def build_x3_arms(smoke: bool) -> list[tuple[str, dict[str, Any], bool]]:
    tbl_scale = 0.06 if smoke else 1.5
    d_head = 8 if smoke else 24
    return [
        ("S2_X0_CalciteV7", {}, False),
        (
            "S2_X1_CalciteX_Engram_Magma",
            {
                "engram_mode": "byte_chunk",
                "engram_d_head": d_head,
                "engram_table_scale": tbl_scale,
            },
            True,
        ),
        (
            "S2_X2_CalciteX_Engram_Mobius_Magma",
            {
                "engram_mode": "byte_chunk",
                "engram_d_head": d_head,
                "engram_table_scale": tbl_scale,
                "mobius_experts": (8 if smoke else 12),
                "mobius_top_k": 2,
                "mobius_aux_weight": 0.01,
            },
            True,
        ),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase X3 S2_25M Calcite-X Breakthrough Showdown")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-bs", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-external", action="store_true")
    ap.add_argument("--arms", nargs="+", default=None, help="Optional subset of arm names")
    ap.add_argument("--out", default=str(PHASE_X_OUT_DIR / "phase_x3_s2_showdown.json"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    smoke = bool(args.smoke)
    steps = 16 if smoke else int(args.steps)
    batch_size = 8 if smoke else int(args.batch_size)
    micro_bs = 4 if smoke else int(args.micro_bs)
    assert batch_size % micro_bs == 0
    accum = batch_size // micro_bs
    seq_len = 128 if smoke else int(args.seq_len)
    n_val_md = 16 if smoke else 384
    n_val_dom = 8 if smoke else 64
    n_val_ow = 16 if smoke else 384
    n_l2k = 4 if smoke else 32
    n_l8k = 2 if smoke else 16
    eval_bs = 4 if smoke else 16

    tier = "S1_5M" if smoke else "S2_25M"
    tier_spec = SCALE_TIER_SPECS[tier]
    base_lr = float(tier_spec["base_lr"])
    min_lr = float(tier_spec["min_lr"])
    muon_lr_mult = float(tier_spec["muon_lr_mult"])
    wd = float(tier_spec["weight_decay"])

    manifest_path = MULTIDOMAIN_DIR / "manifest.json"
    val_md_path = MULTIDOMAIN_DIR / "val_multidomain.u16.bin"
    val_ow_path = DATA_CACHE_DIR / "val_utf8.u16.bin"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    assert val_md_path.is_file(), f"Missing {val_md_path}"
    assert val_ow_path.is_file(), f"Missing {val_ow_path}"

    print(
        f"\n=== [Phase X3: Calcite-X S2_25M Showdown] tier={tier} | steps={steps} | "
        f"B={batch_size} (mbs={micro_bs}x{accum}) | T={seq_len} | "
        f"fresh_bytes={(steps*batch_size*seq_len)/1e6:.2f}M | lr={base_lr} | device={device} ===",
        flush=True,
    )

    t_pre = time.perf_counter()
    x_batches, y_batches = build_in_ram_multidomain_batches(
        manifest_path,
        domain_weights=DOMAIN_WEIGHTS,
        total_steps=steps,
        batch_size=batch_size,
        seq_len=seq_len,
        seed=args.seed,
    )
    print(
        f"  Preloaded {steps * batch_size:,} fresh multi-domain windows "
        f"({x_batches.nbytes / 1e6:.1f} MB) in {time.perf_counter() - t_pre:.2f}s",
        flush=True,
    )

    val_md_mm = load_utf8_corpus_array(val_md_path)
    val_ow_mm = load_utf8_corpus_array(val_ow_path)
    dom_val_mms = {
        d: load_utf8_corpus_array(MULTIDOMAIN_DIR / "val" / f"val_{d}.u16.bin")
        for d in sorted(DOMAIN_WEIGHTS.keys())
        if (MULTIDOMAIN_DIR / "val" / f"val_{d}.u16.bin").is_file()
    }
    tok = ByteBPETokenizer(merges=[])
    _, eval_wins_ow6, _, _, _ = build_eval_bundles(
        ROOT_DIR, tok, n_eval=(12 if smoke else 150), seq_len=seq_len
    )

    ext_tasks: dict[str, Any] = {}
    if not args.skip_external:
        ext_max = 12 if smoke else None
        ext_tasks = _load_external_tasks(ext_max, seed=args.seed)

    arm_specs = build_x3_arms(smoke=smoke)
    if args.arms:
        want = set(args.arms)
        arm_specs = [a for a in arm_specs if a[0] in want]
        assert arm_specs, f"No matching arms in {args.arms}"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "meta": {
            "phase": "Phase_X3_S2_25M_CalciteX_Showdown",
            "tier": tier,
            "steps": steps,
            "batch_size": batch_size,
            "micro_bs": micro_bs,
            "seq_len": seq_len,
            "fresh_train_bytes": int(steps * batch_size * seq_len),
            "base_lr": base_lr,
            "weight_decay": wd,
            "seed": args.seed,
            "smoke": smoke,
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        },
        "arms": {},
    }

    baseline_md_arr: np.ndarray | None = None
    baseline_ext_vecs: dict[str, list[bool]] | None = None
    step1_ref: str | None = None
    last_ref: str | None = None

    for arm_name, x_kwargs, use_magma in arm_specs:
        print(f"\n--- [Phase X3 Arm: {arm_name}] ---", flush=True)
        _cuda_cleanup(device)
        set_all_seeds(args.seed)

        base_cfg = build_scale_v7_config(
            tier,
            half_depth=False,
            use_semantic_store=False,
            smoke=smoke,
        )
        base_cfg.use_fast_kernels = device == "cuda"
        if smoke:
            base_cfg.d_model = 128
            base_cfg.n_heads = 2
            base_cfg.d_ff = 256
            base_cfg.mem_d_ff = 256
            base_cfg.mem_heads = 2
            base_cfg.mem_dim = 16
            base_cfg.hnet_d_ssm = 128
            base_cfg.byte_d_ff = 128
            base_cfg.byte_char_dim = 16
            base_cfg.spacebyte_d_char = 16
            base_cfg.mem_after_swa = (0, 1, 2, 3)
        xcfg = CalciteXConfig(base=base_cfg, **x_kwargs)
        model = CalciteXLM(xcfg).to(device)
        p_info = model.count_params_breakdown()

        base_opt = MuonAdamWHybrid(
            model,
            base_lr=base_lr,
            muon_lr_mult=muon_lr_mult,
            weight_decay=wd,
            device=device,
            woodbury_lr_mult=1.0,
            protect_crystal=False,
            ns_schedule="polar4",
        )
        opt: Any = (
            MagmaMuonWrapper(base_opt, tau=2.0, keep_prob=0.5, ema_beta=0.9, seed=args.seed + 77)
            if use_magma
            else base_opt
        )
        wsd = WSDLRSchedule(
            base_lr=base_lr,
            min_lr=min_lr,
            total_steps=steps,
            warmup_steps=max(2, int(round(0.05 * steps))),
            decay_steps=max(4, int(round(0.20 * steps))),
            decay_mode="cosine",
        )

        print(
            f"  params: active={p_info['active_infer_params']:,} | sparse={p_info['sparse_engram_params']:,} | "
            f"total={p_info['total_params']:,} | magma={use_magma}",
            flush=True,
        )

        nan_steps = 0
        step1_digest = _batch_digest(torch.from_numpy(x_batches[0].astype(np.int64, copy=False)))
        last_digest = _batch_digest(torch.from_numpy(x_batches[steps - 1].astype(np.int64, copy=False)))
        step_times_ms: list[float] = []
        last_ce = 0.0
        last_aux = 0.0

        model.train()
        t_arm0 = time.perf_counter()
        for step in range(1, steps + 1):
            wsd.apply(opt, step)
            opt.zero_grad(set_to_none=True)

            xb_all = x_batches[step - 1]
            yb_all = y_batches[step - 1]

            sync_if_cuda(device)
            t_s0 = time.perf_counter()

            ce_accum = 0.0
            aux_accum = 0.0
            for m_i in range(accum):
                sl = slice(m_i * micro_bs, (m_i + 1) * micro_bs)
                xb = torch.from_numpy(xb_all[sl].astype(np.int64, copy=False)).to(device, non_blocking=True)
                yb = torch.from_numpy(yb_all[sl].astype(np.int64, copy=False)).to(device, non_blocking=True)
                yb = torch.where(yb == 0, torch.full_like(yb, -100), yb)

                with _amp_ctx(device):
                    logits, aux = model(xb, return_aux=True)
                    ce = F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)),
                        yb.reshape(-1),
                        ignore_index=-100,
                    )
                    loss = (ce + aux) / float(accum)

                if not torch.isfinite(loss):
                    nan_steps += 1
                    opt.zero_grad(set_to_none=True)
                    break
                loss.backward()
                ce_accum += float(ce.detach().item()) / float(accum)
                aux_accum += float(aux.detach().item()) / float(accum)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            sync_if_cuda(device)
            step_times_ms.append((time.perf_counter() - t_s0) * 1000.0)
            last_ce = ce_accum
            last_aux = aux_accum

            if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
                bpb_tr = last_ce / math.log(2.0)
                med_ms = float(np.median(step_times_ms[-20:]))
                eta_min = med_ms * (steps - step) / 60000.0
                print(
                    f"  [{arm_name}] step {step:4d}/{steps} | tr_bpb={bpb_tr:.4f} | "
                    f"aux={last_aux:.4f} | {med_ms:.1f} ms/st | ETA={eta_min:.1f}m",
                    flush=True,
                )

        train_sec = time.perf_counter() - t_arm0
        peak_mb = (
            float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            if device == "cuda"
            else 0.0
        )

        if step1_ref is None:
            step1_ref, last_ref = step1_digest, last_digest
        else:
            assert step1_digest == step1_ref and last_digest == last_ref, (
                f"Batch digest mismatch in {arm_name}!"
            )

        # 1. Internal Multi-Domain + OW6 + Long-Context Evaluations
        model.eval()
        val_md_bpb, val_md_arr, eval_ms = eval_memmap_per_seq_bpb(
            model,
            val_md_mm,
            n_seqs=n_val_md,
            seq_len=seq_len,
            eval_bs=eval_bs,
            seed=args.seed + 1000,
            device=device,
        )
        per_domain_bpb: dict[str, float] = {}
        for d_name, d_mm in dom_val_mms.items():
            d_bpb, _, _ = eval_memmap_per_seq_bpb(
                model,
                d_mm,
                n_seqs=n_val_dom,
                seq_len=seq_len,
                eval_bs=eval_bs,
                seed=args.seed + 2000,
                device=device,
            )
            per_domain_bpb[d_name] = round(d_bpb, 5)

        val_ow_bpb, _, _ = eval_memmap_per_seq_bpb(
            model,
            val_ow_mm,
            n_seqs=n_val_ow,
            seq_len=seq_len,
            eval_bs=eval_bs,
            seed=args.seed + 3000,
            device=device,
        )
        ow6 = eval_openweb_6domains_any_byte_lm(
            model, eval_wins_ow6, device, batch_size=(4 if smoke else 16)
        )
        assert float(ow6["max_mid_utf8_split_pct"]) == 0.0

        l2k_bpb, _, _ = eval_memmap_per_seq_bpb(
            model,
            val_md_mm,
            n_seqs=n_l2k,
            seq_len=(256 if smoke else 2048),
            eval_bs=(2 if smoke else 4),
            seed=args.seed + 4000,
            device=device,
        )
        l8k_bpb, _, _ = eval_memmap_per_seq_bpb(
            model,
            val_md_mm,
            n_seqs=n_l8k,
            seq_len=(256 if smoke else 8192),
            eval_bs=1,
            seed=args.seed + 4500,
            device=device,
        )

        # 2. Paired CI vs baseline
        paired_vs_base: dict[str, Any] = {}
        if baseline_md_arr is None:
            baseline_md_arr = val_md_arr
        else:
            paired_vs_base = paired_ci_95(val_md_arr, baseline_md_arr)

        # 3. External Zero-Shot Benchmark Suite + Exact McNemar p-values
        ext_res: dict[str, Any] = {}
        ext_mcnemar: dict[str, Any] = {}
        if ext_tasks:
            print(f"  [{arm_name}] Running external zero-shot benchmarks...", flush=True)
            ext_res, cur_vecs = _eval_external_with_vectors(
                model, ext_tasks, device=device, batch_size=(8 if smoke else 24)
            )
            if baseline_ext_vecs is None:
                baseline_ext_vecs = cur_vecs
            else:
                for tname in cur_vecs:
                    ext_mcnemar[tname] = _mcnemar_exact_p(cur_vecs[tname], baseline_ext_vecs[tname])

        # 4. Engram Host-RAM INT8 Offload & O(1) Stream Audit
        offload_audit = _audit_engram_int8_offload(
            model,
            val_md_mm,
            n_seqs=(16 if smoke else 128),
            seq_len=seq_len,
            eval_bs=eval_bs,
            seed=args.seed + 5000,
            device=device,
            fp_bpb=val_md_bpb,
        )

        arm_out = {
            "params": p_info,
            "use_magma": bool(use_magma),
            "train_sec": round(train_sec, 2),
            "median_ms_per_step": round(float(np.median(step_times_ms[min(10, len(step_times_ms) - 1) :])), 2),
            "peak_alloc_mb": round(peak_mb, 2),
            "nan_steps": int(nan_steps),
            "step1_digest": step1_digest,
            "last_digest": last_digest,
            "val_md_bpb_384": round(val_md_bpb, 5),
            "paired_vs_baseline": paired_vs_base,
            "per_domain_bpb": per_domain_bpb,
            "val_ow_bpb_384": round(val_ow_bpb, 5),
            "ow6_mean_bpb": round(float(ow6["mean_openweb_bpb"]), 5),
            "ow6_max_mid_utf8_pct": float(ow6["max_mid_utf8_split_pct"]),
            "l2048_bpb": round(l2k_bpb, 5),
            "l8192_bpb": round(l8k_bpb, 5),
            "eval_ms_per_seq": round(eval_ms, 3),
            "external_zero_shot": ext_res,
            "external_mcnemar_vs_base": ext_mcnemar,
            "engram_offload_int8_audit": offload_audit,
        }
        summary["arms"][arm_name] = arm_out
        save_json_atomic(out_path, summary)

        delta_s = (
            f" | delta={paired_vs_base['delta_bpb']:+.5f} "
            f"[{paired_vs_base['ci95_lo']:+.5f},{paired_vs_base['ci95_hi']:+.5f}] "
            f"sig={paired_vs_base['significant_win']}"
            if paired_vs_base
            else " | BASELINE"
        )
        print(
            f"  [DONE {arm_name}] ValMD={val_md_bpb:.5f}{delta_s} | OW6={arm_out['ow6_mean_bpb']:.4f} | "
            f"L2K={l2k_bpb:.4f} | L8K={l8k_bpb:.4f} | {arm_out['median_ms_per_step']} ms/st | "
            f"VRAM={peak_mb:.1f} MB",
            flush=True,
        )

        del model, opt, base_opt
        _cuda_cleanup(device)

    print(f"\nSaved Phase X3 S2_25M showdown -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
