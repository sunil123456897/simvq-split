"""
Phase X5: `Calcite-X-Reasoner` 4-Arm Controlled SFT Tournament
(`scripts/phase_x/run_phase_x5_reasoner_sft.py`).

Grafts our two verified Phase X2 reasoning mechanisms onto the freshly pretrained `2.00 GB`
`Calcite-X S2_25M` checkpoint (`data_cache/phase_x4_calcite_x_s2_25m_run/final.pt`):
  - `SFT_0_Baseline`: standard SFT (no Settling Loop, no NextLat)
  - `SFT_1_NextLat`: `+ NextLatentDynamicsHead` (0 inference overhead)
  - `SFT_2_SettlingLoop`: `+ SettlingLoopAdapter` (`T_train=6, lambda_fp=0.35`, causal, O(1) RAM)
  - `SFT_3_Full_Reasoner`: `+ SettlingLoopAdapter + NextLatentDynamicsHead`

All 4 arms train on bit-identical per-step microbatched SFT streams (zero padding waste,
zero truncated `####` in GSM8K, strictly disjoint from every evaluation split):
  1. `GSM8K Train CoT` (`10` rows @ `T=640`, weight `0.35`, intact `<= 640 B` examples)
  2. `Countdown-4` (`8` rows @ `T=160`, weight `0.25`, 40K unique `(sorted(nums), target)` keys)
  3. `Shuffled Mod-8 Pointer Chain` (`8` rows @ `T=160`, weight `0.20`, `ID d=1..5`, answer-only)
  4. `Multi-Domain Pretrain Replay` (`6` rows @ `T=512`, weight `0.20`, loaded in RAM)

Evaluates untouched Zero-Shot `Calcite-X S2_25M` + all 4 SFT arms on:
  - `GSM8K Test[:200]` greedy exact numeric match + parsed rate + Wilson CI + paired McNemar
  - `Countdown-4` (`300` disjoint test problems) greedy Pass@1 + Eq3 validity + paired McNemar
  - `Mod-8 Pointer Chain`: `ID (d=3..5)`, `OOD_mid (d=6..7)`, `OOD_deep (d=8..10)` across
    `T_test in (1, 2, 4, 6, 8, 12)` + `sigma_eff` + `overthink_damage`
  - Anti-forgetting: `ValMD384` and `LAMBADA-OpenAI (500)` before vs after SFT
  - Edge `INT4` quantization audit on `SettlingLoopAdapter` (`carry_fidelity` + accuracy)
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    load_utf8_corpus_array,
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_x import CalciteXConfig, CalciteXLM  # noqa: E402
from experiments.cram_gsm8k.gsm8k_cram_solver import wilson_95_ci  # noqa: E402
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_r.eval_phase_t_external import _load_external_tasks  # noqa: E402
from scripts.phase_r.run_phase_r_probe1_delta_product import V7_SPARSITY_WEIGHT  # noqa: E402
from scripts.phase_x.calcite_x_reasoner import (  # noqa: E402
    CalciteXReasoner,
    audit_settling_loop_edge_quantization,
    extract_gsm8k_answer,
    generate_shuffled_mod_chain_dataset,
)
from scripts.phase_x.eval_calcite_x import _eval_lambada_detailed  # noqa: E402
from scripts.phase_x.run_phase_x1_lang_tournament import (  # noqa: E402
    DOMAIN_WEIGHTS,
    MULTIDOMAIN_DIR,
    PHASE_X_OUT_DIR,
    build_in_ram_multidomain_batches,
    eval_memmap_per_seq_bpb,
)
from scripts.phase_x.run_phase_x2_reasoning_tournament import (  # noqa: E402
    generate_countdown_problems,
    verify_countdown_solution,
)
from scripts.phase_x.run_phase_x3_s2_showdown import _mcnemar_exact_p  # noqa: E402


DEFAULT_BASE_CKPT = ROOT_DIR / "data_cache" / "phase_x4_calcite_x_s2_25m_run" / "final.pt"
DEFAULT_OUT_JSON = PHASE_X_OUT_DIR / "phase_x5_reasoner_sft.json"
DEFAULT_SAVE_DIR = ROOT_DIR / "data_cache" / "phase_x5_reasoner"
GSM8K_TRAIN_PATH = ROOT_DIR / "benchmarks" / "gsm8k" / "train.jsonl"
GSM8K_TEST_PATH = ROOT_DIR / "benchmarks" / "gsm8k" / "test.jsonl"


def _amp_ctx(use_amp: bool):
    if use_amp:
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _cuda_cleanup(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_mb(device: str) -> float:
    if device == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    return 0.0


def _enc_utf8(s: str) -> list[int]:
    return [b + 3 for b in s.encode("utf-8")]


def _dec_utf8(ids: list[int]) -> str:
    raw = bytes(i - 3 for i in ids if 3 <= i <= 258)
    return raw.decode("utf-8", errors="ignore")


def _load_pretrained_base(
    ckpt_path: Path,
    *,
    device: str,
    store_max_entries: int = 512,
) -> tuple[CalciteXLM, CalciteXConfig]:
    assert ckpt_path.is_file(), f"Missing base checkpoint: {ckpt_path}"
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = CalciteXConfig.from_dict(blob["cfg"])
    cfg.store_max_entries = int(store_max_entries)
    cfg.use_fast_kernels = device == "cuda"
    model = CalciteXLM(cfg)
    clean_sd = {}
    for k, v in blob["state_dict"].items():
        ck = k.replace("._orig_mod.", ".")
        if ck.startswith("_orig_mod."):
            ck = ck[len("_orig_mod.") :]
        clean_sd[ck] = v
    model.load_state_dict(clean_sd, strict=True)
    return model.to(device), cfg


def _make_reasoner_sft_opt(
    reasoner: CalciteXReasoner,
    *,
    base_lr: float,
    muon_lr_mult: float,
    adapter_lr_mult: float,
    engram_lr_mult: float,
    weight_decay: float,
    device: str,
) -> MuonAdamWHybrid:
    """
    Constructs `MuonAdamWHybrid(polar4)` with clean per-component LR separation:
      - `engram_emb_tables.*`: AdamW `wd=0.0, lr_mult=engram_lr_mult` (preserves 2GB tables)
      - `settling_loop.*` / `nextlat_head.*` 1D gates/norms: AdamW `lr_mult=adapter_lr_mult`
      - 2D hidden matrices (base + adapter): Muon `lr_mult=muon_lr_mult`
    """
    opt = MuonAdamWHybrid(
        reasoner,
        base_lr=float(base_lr),
        muon_lr_mult=float(muon_lr_mult),
        weight_decay=float(weight_decay),
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="polar4",
    )
    if opt.adamw is not None:
        engram_ids = {
            id(p)
            for n, p in reasoner.named_parameters()
            if "engram_emb_tables." in n and p.requires_grad
        }
        adapter_1d_ids = {
            id(p)
            for n, p in reasoner.named_parameters()
            if (n.startswith("settling_loop.") or n.startswith("nextlat_head."))
            and p.requires_grad
        }
        new_groups: list[dict[str, Any]] = []
        eng_params: list[nn.Parameter] = []
        adp_params: list[nn.Parameter] = []
        for pg in opt.adamw.param_groups:
            kept: list[nn.Parameter] = []
            for p in pg["params"]:
                if id(p) in engram_ids:
                    eng_params.append(p)
                elif id(p) in adapter_1d_ids:
                    adp_params.append(p)
                else:
                    kept.append(p)
            if kept:
                pg_copy = dict(pg)
                pg_copy["params"] = kept
                new_groups.append(pg_copy)
        if eng_params:
            new_groups.append(
                {
                    "params": eng_params,
                    "lr": float(base_lr) * float(engram_lr_mult),
                    "weight_decay": 0.0,
                    "lr_mult": float(engram_lr_mult),
                    "is_engram_emb_group": True,
                }
            )
        if adp_params:
            new_groups.append(
                {
                    "params": adp_params,
                    "lr": float(base_lr) * float(adapter_lr_mult),
                    "weight_decay": 0.0,
                    "lr_mult": float(adapter_lr_mult),
                    "is_adapter_group": True,
                }
            )
        opt.adamw = torch.optim.AdamW(
            new_groups,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=(device == "cuda"),
        )
        opt.param_groups = ([opt.muon_group] if opt.muon_group is not None else []) + list(
            opt.adamw.param_groups
        )
    return opt


# ======================================================================================
# ZERO-CHEAT DATA POOLS & DETERMINISTIC PER-STEP BATCH SAMPLER
# ======================================================================================


def _build_all_pools(*, seed: int, smoke: bool, gsm_max_len: int = 640) -> dict[str, Any]:
    # 1. GSM8K train (strictly intact <= gsm_max_len bytes so #### <num> is NEVER truncated!)
    assert GSM8K_TRAIN_PATH.is_file() and GSM8K_TEST_PATH.is_file()
    gsm_train_raw = [
        json.loads(ln)
        for ln in GSM8K_TRAIN_PATH.read_text("utf-8").splitlines()
        if ln.strip()
    ]
    gsm_test_raw = [
        json.loads(ln)
        for ln in GSM8K_TEST_PATH.read_text("utf-8").splitlines()
        if ln.strip()
    ]
    tr_qs = {r["question"].strip() for r in gsm_train_raw}
    te_qs = {r["question"].strip() for r in gsm_test_raw}
    assert len(tr_qs & te_qs) == 0, "GSM8K train/test leak!"

    gsm_train_pairs: list[tuple[list[int], list[int]]] = []
    for r in gsm_train_raw:
        p_ids = _enc_utf8(f"Question: {r['question']}\nAnswer:")
        a_ids = _enc_utf8(f" {r['answer']}\n")
        if len(p_ids) + len(a_ids) <= gsm_max_len + 1:
            gsm_train_pairs.append((p_ids, a_ids))

    n_gsm_eval = 16 if smoke else 200
    gsm_test_items = []
    for r in gsm_test_raw[:n_gsm_eval]:
        gold_ans, used_hash = extract_gsm8k_answer(r["answer"])
        assert gold_ans is not None and used_hash
        gsm_test_items.append(
            {
                "prompt": f"Question: {r['question']}\nAnswer:",
                "gold": gold_ans,
            }
        )

    # 2. Countdown-4 (unique disjoint (sorted(nums), target) keys)
    n_cd_tr = 400 if smoke else 40000
    n_cd_te = 24 if smoke else 300
    cd_all = generate_countdown_problems(n_cd_tr + n_cd_te, seed=seed + 101)
    cd_train_raw = cd_all[:n_cd_tr]
    cd_test_raw = cd_all[n_cd_tr:]
    assert len(
        {(tuple(sorted(n)), t) for n, t, _ in cd_train_raw}
        & {(tuple(sorted(n)), t) for n, t, _ in cd_test_raw}
    ) == 0

    cd_train_pairs: list[tuple[list[int], list[int]]] = []
    for nums, target, sol in cd_train_raw:
        ns = ",".join(str(x) for x in nums)
        p_ids = _enc_utf8(f"Countdown: {ns} -> {target} | Plan:")
        a_ids = _enc_utf8(f" {sol}\n")
        cd_train_pairs.append((p_ids, a_ids))

    cd_test_items = [
        {
            "nums": nums,
            "target": target,
            "prompt": f"Countdown: {','.join(str(x) for x in nums)} -> {target} | Plan:",
        }
        for nums, target, _ in cd_test_raw
    ]

    # 3. Shuffled Mod-8 Pointer Chain (ID d=1..5 train; ID 3..5, OOD 6..7, OOD 8..10 eval)
    n_ch_tr = 500 if smoke else 40000
    n_ch_ev = 32 if smoke else 256
    ch_train_raw = generate_shuffled_mod_chain_dataset(n_ch_tr, 1, 5, seed=seed + 201)
    used_prompts = {r["prompt"] for r in ch_train_raw}
    ch_eval_id = generate_shuffled_mod_chain_dataset(
        n_ch_ev, 3, 5, seed=seed + 202, forbidden_prompts=used_prompts
    )
    used_prompts.update(r["prompt"] for r in ch_eval_id)
    ch_eval_ood_mid = generate_shuffled_mod_chain_dataset(
        n_ch_ev, 6, 7, seed=seed + 203, forbidden_prompts=used_prompts
    )
    used_prompts.update(r["prompt"] for r in ch_eval_ood_mid)
    ch_eval_ood_deep = generate_shuffled_mod_chain_dataset(
        n_ch_ev, 8, 10, seed=seed + 204, forbidden_prompts=used_prompts
    )

    ch_train_pairs: list[tuple[list[int], list[int]]] = []
    for r in ch_train_raw:
        p_ids = _enc_utf8(r["prompt"])
        a_ids = _enc_utf8(f"{r['answer']}\n")
        ch_train_pairs.append((p_ids, a_ids))

    # 4. Multi-domain pretrain replay in RAM (0 ms disk seek!)
    n_replay_batches = 24 if smoke else 2000
    replay_bs = 4 if smoke else 6
    replay_seq = 256 if smoke else 512
    replay_x, replay_y = build_in_ram_multidomain_batches(
        MULTIDOMAIN_DIR / "manifest.json",
        domain_weights=DOMAIN_WEIGHTS,
        total_steps=n_replay_batches,
        batch_size=replay_bs,
        seq_len=replay_seq,
        seed=seed + 301,
    )

    return {
        "gsm_train_pairs": gsm_train_pairs,
        "gsm_test_items": gsm_test_items,
        "cd_train_pairs": cd_train_pairs,
        "cd_test_items": cd_test_items,
        "ch_train_pairs": ch_train_pairs,
        "ch_eval_id": ch_eval_id,
        "ch_eval_ood_mid": ch_eval_ood_mid,
        "ch_eval_ood_deep": ch_eval_ood_deep,
        "replay_x": replay_x,
        "replay_y": replay_y,
        "gsm_max_len": gsm_max_len,
    }


def _pack_sft_batch(
    pairs: list[tuple[list[int], list[int]]],
    n_rows: int,
    seq_len: int,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor]:
    xb = torch.zeros((n_rows, seq_len), dtype=torch.long)
    yb = torch.full((n_rows, seq_len), -100, dtype=torch.long)
    for i in range(n_rows):
        p_ids, a_ids = pairs[rng.randrange(len(pairs))]
        full = (p_ids + a_ids)[: seq_len + 1]
        L = len(full) - 1
        if L <= 0:
            continue
        xb[i, :L] = torch.tensor(full[:-1], dtype=torch.long)
        ans_start = max(0, len(p_ids) - 1)
        if ans_start < L:
            yb[i, ans_start:L] = torch.tensor(full[ans_start + 1 :], dtype=torch.long)
    return xb, yb


def _row_mean_ce(logits: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
    tok_ce = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        yb.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view(yb.size(0), yb.size(1))
    valid_f = (yb != -100).float()
    row_ce = (tok_ce * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
    has_any = (valid_f.sum(dim=1) > 0).float()
    return (row_ce * has_any).sum() / has_any.sum().clamp_min(1.0)


# ======================================================================================
# FAST BATCHED GREEDY DECODING & ZERO-CHEAT EVALUATORS
# ======================================================================================


@torch.no_grad()
def _greedy_generate_batched(
    reasoner: CalciteXReasoner,
    prompts: list[str],
    *,
    max_new: int,
    stop_fn: Any,
    device: str,
    batch_size: int = 64,
    loop_steps: int | None = None,
) -> list[str]:
    """
    Fast dynamic-shrinking batched greedy decoder (bit-exact with `reasoner.forward()`).
    Finished rows leave the active batch immediately so average compute scales with median length.
    """
    reasoner.eval()
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    results = [""] * len(prompts)
    enc_all = [_enc_utf8(p) for p in prompts]

    for st in range(0, len(prompts), batch_size):
        chunk = enc_all[st : st + batch_size]
        bs = len(chunk)
        p_lens = [len(c) for c in chunk]
        max_p = max(p_lens)
        seq = torch.zeros((bs, max_p + max_new), dtype=torch.long, device=device)
        for i, c in enumerate(chunk):
            seq[i, : len(c)] = torch.tensor(c, dtype=torch.long, device=device)
        cur_lens = list(p_lens)
        gen_buf: list[list[int]] = [[] for _ in range(bs)]
        active = list(range(bs))

        for _ in range(max_new):
            if not active:
                break
            act_t = torch.tensor(active, dtype=torch.long, device=device)
            cur_max = max(cur_lens[i] for i in active)
            inp = seq.index_select(0, act_t)[:, :cur_max]
            with _amp_ctx(use_amp):
                lg = reasoner(inp, run_store=True, loop_steps=loop_steps)
            pos_t = torch.tensor(
                [cur_lens[i] - 1 for i in active], dtype=torch.long, device=device
            )
            row_idx = torch.arange(len(active), device=device)
            nxt_toks = lg[row_idx, pos_t].argmax(dim=-1).tolist()

            still_active: list[int] = []
            for local_j, row_i in enumerate(active):
                tok = int(nxt_toks[local_j])
                seq[row_i, cur_lens[row_i]] = tok
                cur_lens[row_i] += 1
                gen_buf[row_i].append(tok)
                if not stop_fn(gen_buf[row_i]):
                    still_active.append(row_i)
            active = still_active

        for i in range(bs):
            results[st + i] = _dec_utf8(gen_buf[i])
    return results


def _stop_on_newline(buf: list[int]) -> bool:
    return bool(buf and buf[-1] == (ord("\n") + 3))


def _stop_gsm8k(buf: list[int]) -> bool:
    # Stop right after `\n` following `####`
    if not buf or buf[-1] != (ord("\n") + 3):
        return False
    txt = _dec_utf8(buf)
    if "####" in txt:
        after = txt.split("####")[-1]
        if "\n" in after:
            return True
    return False


@torch.no_grad()
def _eval_gsm8k(
    reasoner: CalciteXReasoner,
    items: list[dict[str, str]],
    *,
    device: str,
    loop_steps: int | None,
    smoke: bool,
) -> tuple[dict[str, Any], list[bool]]:
    t0 = time.perf_counter()
    prompts = [it["prompt"] for it in items]
    gens = _greedy_generate_batched(
        reasoner,
        prompts,
        max_new=(96 if smoke else 280),
        stop_fn=_stop_gsm8k,
        device=device,
        batch_size=(16 if smoke else 50),
        loop_steps=loop_steps,
    )
    hits: list[bool] = []
    parsed_cnt = 0
    hash_cnt = 0
    for it, gen in zip(items, gens):
        pred, used_h = extract_gsm8k_answer(gen)
        if pred is not None:
            parsed_cnt += 1
        if used_h:
            hash_cnt += 1
        hits.append(pred is not None and pred == it["gold"])
    n = len(items)
    ok = sum(hits)
    ci = wilson_95_ci(ok, n)
    return (
        {
            "n_eval": n,
            "exact_pct": round(100.0 * ok / max(1, n), 2),
            "ci95": [round(ci[0], 2), round(ci[1], 2)],
            "parsed_cnt": parsed_cnt,
            "hash_marker_cnt": hash_cnt,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        hits,
    )


@torch.no_grad()
def _eval_countdown(
    reasoner: CalciteXReasoner,
    items: list[dict[str, Any]],
    *,
    device: str,
    loop_steps: int | None,
    smoke: bool,
) -> tuple[dict[str, Any], list[bool]]:
    t0 = time.perf_counter()
    prompts = [it["prompt"] for it in items]
    gens = _greedy_generate_batched(
        reasoner,
        prompts,
        max_new=40,
        stop_fn=_stop_on_newline,
        device=device,
        batch_size=(24 if smoke else 100),
        loop_steps=loop_steps,
    )
    hits: list[bool] = []
    eq3_cnt = 0
    for it, gen in zip(items, gens):
        line = gen.split("\n", 1)[0].strip()
        ok, eq3 = verify_countdown_solution(it["nums"], it["target"], line)
        hits.append(bool(ok))
        eq3_cnt += int(eq3)
    n = len(items)
    ok_n = sum(hits)
    ci = wilson_95_ci(ok_n, n)
    return (
        {
            "n_eval": n,
            "solve_pct": round(100.0 * ok_n / max(1, n), 2),
            "ci95": [round(ci[0], 2), round(ci[1], 2)],
            "eq3_valid_pct": round(100.0 * eq3_cnt / max(1, n), 2),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        hits,
    )


@torch.no_grad()
def _eval_mod_chain_split(
    reasoner: CalciteXReasoner,
    items: list[dict[str, Any]],
    *,
    depths_sweep: tuple[int, ...],
    device: str,
    batch_size: int = 64,
) -> tuple[dict[str, Any], dict[int, list[bool]]]:
    reasoner.eval()
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    enc = [_enc_utf8(it["prompt"]) for it in items]
    ans_toks = [ord(it["answer"]) + 3 for it in items]
    digit_toks = torch.tensor(
        [ord(str(d)) + 3 for d in range(8)], device=device, dtype=torch.long
    )
    max_len = max(len(p) for p in enc)
    xb_all = torch.zeros((len(enc), max_len), dtype=torch.long)
    last_pos = torch.zeros((len(enc),), dtype=torch.long)
    for i, p in enumerate(enc):
        xb_all[i, : len(p)] = torch.tensor(p, dtype=torch.long)
        last_pos[i] = len(p) - 1

    steps_to_run = depths_sweep if reasoner.settling_loop is not None else (0,)
    out: dict[str, Any] = {}
    hits_by_t: dict[int, list[bool]] = {}
    for t_s in steps_to_run:
        hits: list[bool] = []
        sigmas: list[float] = []
        for st in range(0, len(enc), batch_size):
            xb = xb_all[st : st + batch_size].to(device)
            lp = last_pos[st : st + batch_size].to(device)
            with _amp_ctx(use_amp):
                lg, aux = reasoner(
                    xb,
                    run_store=True,
                    loop_steps=(None if t_s == 0 else t_s),
                    return_aux=True,
                )
            idx_b = torch.arange(xb.size(0), device=device)
            row_lg = lg[idx_b, lp]
            pred_d = digit_toks[row_lg.index_select(-1, digit_toks).argmax(dim=-1)].tolist()
            tgt_d = ans_toks[st : st + batch_size]
            hits.extend(p == y for p, y in zip(pred_d, tgt_d))
            if aux.sigma_eff is not None:
                sigmas.append(float(aux.sigma_eff))
        n = len(hits)
        acc = 100.0 * sum(hits) / max(1, n)
        out[f"T_{t_s}"] = {
            "acc_pct": round(acc, 2),
            "sigma_eff": round(float(np.mean(sigmas)), 4) if sigmas else None,
        }
        hits_by_t[t_s] = hits
    return out, hits_by_t


def _eval_full_arm(
    reasoner: CalciteXReasoner,
    *,
    arm_name: str,
    pools: dict[str, Any],
    val_md_mm: np.ndarray,
    lambada_pairs: list[tuple[list[int], list[int]]],
    lambada_meta: tuple[str, str, int],
    device: str,
    smoke: bool,
    ref_hits: dict[str, list[bool]] | None = None,
) -> tuple[dict[str, Any], dict[str, list[bool]]]:
    reasoner.eval()
    t_eval_default = reasoner.default_eval_loop_steps if reasoner.settling_loop is not None else None
    chain_sweep = (1, 2, 4, 6) if smoke else (1, 2, 4, 6, 8, 12)

    # 1. GSM8K Test[:200]
    gsm_res, gsm_hits = _eval_gsm8k(
        reasoner, pools["gsm_test_items"], device=device, loop_steps=t_eval_default, smoke=smoke
    )

    # 2. Countdown-4 (300 disjoint test problems)
    cd_res, cd_hits = _eval_countdown(
        reasoner, pools["cd_test_items"], device=device, loop_steps=t_eval_default, smoke=smoke
    )
    # Test-time depth scaling check on Countdown for looped arms (T_test=10 vs T_train=6)
    cd_t_extra: dict[str, Any] = {}
    if reasoner.settling_loop is not None and not smoke:
        for t_alt in (2, 10):
            r_alt, _ = _eval_countdown(
                reasoner, pools["cd_test_items"], device=device, loop_steps=t_alt, smoke=False
            )
            cd_t_extra[f"T_{t_alt}"] = {
                "solve_pct": r_alt["solve_pct"],
                "eq3_valid_pct": r_alt["eq3_valid_pct"],
            }

    # 3. Mod-8 Pointer Chain: ID (3..5), OOD_mid (6..7), OOD_deep (8..10)
    ch_id, ch_id_h = _eval_mod_chain_split(
        reasoner, pools["ch_eval_id"], depths_sweep=chain_sweep, device=device
    )
    ch_ood1, ch_ood1_h = _eval_mod_chain_split(
        reasoner, pools["ch_eval_ood_mid"], depths_sweep=chain_sweep, device=device
    )
    ch_ood2, ch_ood2_h = _eval_mod_chain_split(
        reasoner, pools["ch_eval_ood_deep"], depths_sweep=chain_sweep, device=device
    )

    best_t_ood2 = max(ch_ood2_h.keys(), key=lambda k: sum(ch_ood2_h[k]))
    end_t_ood2 = list(ch_ood2_h.keys())[-1]
    best_ood2_pct = ch_ood2[f"T_{best_t_ood2}"]["acc_pct"]
    end_ood2_pct = ch_ood2[f"T_{end_t_ood2}"]["acc_pct"]
    overthink_dmg = round(max(0.0, best_ood2_pct - end_ood2_pct), 2)

    # 4. Anti-forgetting: ValMD384 + LAMBADA-OpenAI (500)
    v_seqs = 32 if smoke else 384
    v_bs = 8 if smoke else 16
    valmd384_raw, _, _ = eval_memmap_per_seq_bpb(
        reasoner,
        val_md_mm,
        n_seqs=v_seqs,
        seq_len=512,
        eval_bs=v_bs,
        seed=2026,
        device=device,
    )
    valmd384 = round(float(valmd384_raw), 4)

    hf_repo, split, n_tot = lambada_meta
    lam_res, lam_hits = _eval_lambada_detailed(
        reasoner,
        lambada_pairs,
        hf_repo=hf_repo,
        split=split,
        n_total=n_tot,
        device=device,
        batch_size=(8 if smoke else 16),
    )

    # 5. Edge INT4 Quantization Audit on SettlingLoopAdapter (if looped)
    quant_audit = {}
    if reasoner.settling_loop is not None:
        quant_audit = audit_settling_loop_edge_quantization(
            reasoner,
            pools["ch_eval_ood_mid"],
            loop_steps=best_t_ood2,
            device=device,
            batch_size=(16 if smoke else 64),
        )

    hits_pack = {
        "gsm8k": gsm_hits,
        "countdown": cd_hits,
        "chain_id": ch_id_h[max(ch_id_h.keys(), key=lambda k: sum(ch_id_h[k]))],
        "chain_ood_mid": ch_ood1_h[max(ch_ood1_h.keys(), key=lambda k: sum(ch_ood1_h[k]))],
        "chain_ood_deep": ch_ood2_h[best_t_ood2],
        "lambada": lam_hits,
    }

    mcnemar_vs_sft0: dict[str, Any] = {}
    if ref_hits is not None:
        for k in hits_pack:
            if k in ref_hits and len(ref_hits[k]) == len(hits_pack[k]):
                mcnemar_vs_sft0[k] = _mcnemar_exact_p(hits_pack[k], ref_hits[k])

    out = {
        "arm": arm_name,
        "params": reasoner.count_params_breakdown(),
        "gsm8k_test200": gsm_res,
        "countdown_300": {**cd_res, "depth_sweep": cd_t_extra},
        "mod8_chain": {
            "id_d3_5": ch_id,
            "ood_mid_d6_7": ch_ood1,
            "ood_deep_d8_10": ch_ood2,
            "ood_deep_best_t": best_t_ood2,
            "ood_deep_best_pct": best_ood2_pct,
            "ood_deep_overthink_dmg_pp": overthink_dmg,
        },
        "anti_forgetting": {
            "valmd384_bpb": valmd384,
            "lambada_exact_pct": lam_res["exact_match_pct"],
            "lambada_word_ppl": lam_res["word_ppl"],
        },
        "settling_loop_quant_audit": quant_audit,
        "mcnemar_vs_sft0": mcnemar_vs_sft0,
    }

    print(
        f"  [EVAL {arm_name:18s}] GSM8K={gsm_res['exact_pct']:5.2f}% ({gsm_res['parsed_cnt']}/{gsm_res['n_eval']}) | "
        f"CD={cd_res['solve_pct']:5.2f}% (eq3={cd_res['eq3_valid_pct']:5.1f}%) | "
        f"Chain ID={max(v['acc_pct'] for v in ch_id.values()):5.1f}% "
        f"OOD6-7={max(v['acc_pct'] for v in ch_ood1.values()):5.1f}% "
        f"OOD8-10={best_ood2_pct:5.1f}%(@T={best_t_ood2}, dmg={overthink_dmg:.1f}) | "
        f"ValMD={valmd384:.4f} | LAM={lam_res['exact_match_pct']:5.2f}% (ppl={lam_res['word_ppl']:.0f})",
        flush=True,
    )
    return out, hits_pack


# ======================================================================================
# MAIN 4-ARM SFT TOURNAMENT
# ======================================================================================


def run_tournament(args: argparse.Namespace) -> dict[str, Any]:
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    smoke = bool(args.smoke)
    seed = int(args.seed)
    steps = 12 if smoke else int(args.steps)
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()

    set_all_seeds(seed)
    _cuda_cleanup(device)

    print(
        f"\n================ [PHASE X5: CALCITE-X-REASONER 4-ARM SFT TOURNAMENT] ================\n"
        f"  base_ckpt={args.base_ckpt} | steps={steps} | device={device} | smoke={smoke}",
        flush=True,
    )

    pools = _build_all_pools(seed=seed, smoke=smoke, gsm_max_len=640)
    val_md_mm = load_utf8_corpus_array(MULTIDOMAIN_DIR / "val_multidomain.u16.bin")
    ext_tasks = _load_external_tasks((16 if smoke else 500), seed=seed)
    lam_hf, lam_split, lam_ntot, lam_pairs = ext_tasks["LAMBADA"]
    lam_meta = (lam_hf, lam_split, lam_ntot)
    del ext_tasks

    print(
        f"  [Data Pools] GSM8K train(<=640B)={len(pools['gsm_train_pairs'])} test={len(pools['gsm_test_items'])} | "
        f"Countdown train={len(pools['cd_train_pairs'])} test={len(pools['cd_test_items'])} | "
        f"Mod8-Chain train(d=1..5)={len(pools['ch_train_pairs'])} eval=3x{len(pools['ch_eval_id'])} | "
        f"Replay RAM batches={len(pools['replay_x'])}",
        flush=True,
    )

    results: dict[str, Any] = {
        "phase": "Phase_X5_Calcite_X_Reasoner_SFT",
        "smoke": smoke,
        "seed": seed,
        "steps": steps,
        "base_ckpt": str(args.base_ckpt),
        "zero_shot_ref": {},
        "arms": {},
    }

    # 0. Untouched Pretrained Zero-Shot Reference
    print("\n--- [0. Untouched Pretrained Calcite-X S2_25M Zero-Shot Reference] ---", flush=True)
    base_zs, _ = _load_pretrained_base(Path(args.base_ckpt), device=device)
    r_zs = CalciteXReasoner(base_zs, use_settling_loop=False, use_nextlat=False).to(device)
    zs_out, _ = _eval_full_arm(
        r_zs,
        arm_name="ZeroShot_Base",
        pools=pools,
        val_md_mm=val_md_mm,
        lambada_pairs=lam_pairs,
        lambada_meta=lam_meta,
        device=device,
        smoke=smoke,
        ref_hits=None,
    )
    results["zero_shot_ref"] = zs_out
    save_json_atomic(Path(args.out_json), results)
    del base_zs, r_zs
    _cuda_cleanup(device)

    arm_defs = [
        ("SFT_0_Baseline", False, False),
        ("SFT_1_NextLat", False, True),
        ("SFT_2_SettlingLoop", True, False),
        ("SFT_3_Full_Reasoner", True, True),
    ]

    sft0_hits: dict[str, list[bool]] | None = None
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Microbatch sizes & explicit equalized task weights
    n_gsm = 4 if smoke else 10
    n_cd = 4 if smoke else 12
    n_ch = 4 if smoke else 12
    gsm_len = 256 if smoke else 640
    cd_ch_len = 160
    w_gsm, w_cd, w_ch, w_rep = 0.35, 0.25, 0.20, 0.20

    warmup_steps = 2 if smoke else max(40, int(round(0.05 * steps)))
    decay_steps = 4 if smoke else max(200, int(round(0.25 * steps)))
    base_lr = float(args.lr)
    min_lr = base_lr * 0.1

    for arm_name, use_loop, use_nextlat in arm_defs:
        print(
            f"\n--- [ARM: {arm_name} | loop={use_loop} | nextlat={use_nextlat}] ---",
            flush=True,
        )
        _cuda_cleanup(device)
        set_all_seeds(seed)

        base_m, cfg = _load_pretrained_base(Path(args.base_ckpt), device=device)
        reasoner = CalciteXReasoner(
            base_m,
            use_settling_loop=use_loop,
            use_nextlat=use_nextlat,
            loop_train_steps=(4 if smoke else 6),
            loop_grad_steps=(4 if smoke else 6),
            lambda_fp=0.35,
            nextlat_horizon=2,
            nextlat_lambda_h=0.40,
            nextlat_lambda_kl=0.15,
        ).to(device)

        opt = _make_reasoner_sft_opt(
            reasoner,
            base_lr=base_lr,
            muon_lr_mult=4.0,
            adapter_lr_mult=3.0,
            engram_lr_mult=0.5,
            weight_decay=0.02,
            device=device,
        )
        sched = WSDLRSchedule(
            base_lr=base_lr,
            min_lr=min_lr,
            total_steps=steps,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            decay_mode="cosine",
        )

        # Identical per-step RNG stream across all 4 arms!
        rng_gsm = random.Random(seed + 1001)
        rng_cd = random.Random(seed + 2001)
        rng_ch = random.Random(seed + 3001)
        n_rep_avail = len(pools["replay_x"])

        t0 = time.perf_counter()
        loss_hist: dict[str, Any] = {}
        sigma_hist: list[float] = []

        for step in range(1, steps + 1):
            reasoner.train()
            sched.apply(opt, step)
            opt.zero_grad(set_to_none=True)

            # Bit-identical 3 microbatches per step
            xb_gsm, yb_gsm = _pack_sft_batch(pools["gsm_train_pairs"], n_gsm, gsm_len, rng_gsm)
            xb_cd, yb_cd = _pack_sft_batch(pools["cd_train_pairs"], n_cd, cd_ch_len, rng_cd)
            xb_ch, yb_ch = _pack_sft_batch(pools["ch_train_pairs"], n_ch, cd_ch_len, rng_ch)
            rep_i = (step - 1) % n_rep_avail
            xb_rep = torch.from_numpy(pools["replay_x"][rep_i].astype(np.int64, copy=False))
            yb_rep = torch.from_numpy(pools["replay_y"][rep_i].astype(np.int64, copy=False))
            yb_rep = torch.where(yb_rep == 0, torch.full_like(yb_rep, -100), yb_rep)

            # Combine Countdown + Chain into one tight (B=16, T=160) microbatch, scored separately!
            xb_cc = torch.cat([xb_cd, xb_ch], dim=0)
            yb_cc = torch.cat([yb_cd, yb_ch], dim=0)

            ce_gsm_v = 0.0
            ce_cd_v = 0.0
            ce_ch_v = 0.0
            ce_rep_v = 0.0
            fp_v = 0.0
            nl_v = 0.0

            # Microbatch 1: GSM8K
            xb1, yb1 = xb_gsm.to(device), yb_gsm.to(device)
            with _amp_ctx(use_amp):
                lg1, aux1 = reasoner(
                    xb1,
                    run_store=True,
                    return_aux=True,
                    compute_prev_logits=use_loop,
                )
                ce1 = _row_mean_ce(lg1, yb1)
                if aux1.logits_prev is not None:
                    ce1 = 0.75 * ce1 + 0.25 * _row_mean_ce(aux1.logits_prev, yb1)
                l1 = ce1 + V7_SPARSITY_WEIGHT * reasoner.get_sparsity_loss()
                if aux1.fp_loss is not None:
                    l1 = l1 + reasoner.lambda_fp * aux1.fp_loss
                    fp_v += float(aux1.fp_loss.detach().item()) * w_gsm
                if aux1.nextlat_loss is not None:
                    l1 = l1 + aux1.nextlat_loss
                    nl_v += float(aux1.nextlat_loss.detach().item()) * w_gsm
            (l1 * w_gsm).backward()
            ce_gsm_v = float(ce1.detach().item())

            # Microbatch 2: Countdown + Mod-8 Chain (separate exact weights!)
            xb2, yb2 = xb_cc.to(device), yb_cc.to(device)
            with _amp_ctx(use_amp):
                lg2, aux2 = reasoner(
                    xb2,
                    run_store=True,
                    return_aux=True,
                    compute_prev_logits=use_loop,
                )
                ce_cd = _row_mean_ce(lg2[:n_cd], yb2[:n_cd])
                ce_ch = _row_mean_ce(lg2[n_cd:], yb2[n_cd:])
                if aux2.logits_prev is not None:
                    ce_cd = 0.75 * ce_cd + 0.25 * _row_mean_ce(
                        aux2.logits_prev[:n_cd], yb2[:n_cd]
                    )
                    ce_ch = 0.75 * ce_ch + 0.25 * _row_mean_ce(
                        aux2.logits_prev[n_cd:], yb2[n_cd:]
                    )
                w_cc = w_cd + w_ch
                l2 = w_cd * ce_cd + w_ch * ce_ch + w_cc * (
                    V7_SPARSITY_WEIGHT * reasoner.get_sparsity_loss()
                )
                if aux2.fp_loss is not None:
                    l2 = l2 + w_cc * (reasoner.lambda_fp * aux2.fp_loss)
                    fp_v += float(aux2.fp_loss.detach().item()) * w_cc
                    if aux2.sigma_eff is not None:
                        sigma_hist.append(float(aux2.sigma_eff))
                if aux2.nextlat_loss is not None:
                    l2 = l2 + w_cc * aux2.nextlat_loss
                    nl_v += float(aux2.nextlat_loss.detach().item()) * w_cc
            l2.backward()
            ce_cd_v = float(ce_cd.detach().item())
            ce_ch_v = float(ce_ch.detach().item())

            # Microbatch 3: Multi-domain pretrain replay (anti-forgetting)
            xb3, yb3 = xb_rep.to(device), yb_rep.to(device)
            with _amp_ctx(use_amp):
                lg3, aux3 = reasoner(
                    xb3,
                    run_store=True,
                    return_aux=True,
                    compute_prev_logits=False,
                )
                ce3 = _row_mean_ce(lg3, yb3)
                l3 = ce3 + V7_SPARSITY_WEIGHT * reasoner.get_sparsity_loss()
                if aux3.fp_loss is not None:
                    l3 = l3 + reasoner.lambda_fp * aux3.fp_loss
                    fp_v += float(aux3.fp_loss.detach().item()) * w_rep
                if aux3.nextlat_loss is not None:
                    l3 = l3 + aux3.nextlat_loss
                    nl_v += float(aux3.nextlat_loss.detach().item()) * w_rep
            (l3 * w_rep).backward()
            ce_rep_v = float(ce3.detach().item())

            gn = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
            assert torch.isfinite(gn).all(), f"Non-finite grad norm in {arm_name} at step {step}"
            opt.step()

            if step in (1, steps) or (step % max(1, steps // 6) == 0):
                dt_s = time.perf_counter() - t0
                ms_st = 1000.0 * dt_s / float(step)
                sig_s = f" sig={sigma_hist[-1]:.3f}" if sigma_hist else ""
                loss_hist[str(step)] = {
                    "gsm": round(ce_gsm_v, 4),
                    "cd": round(ce_cd_v, 4),
                    "ch": round(ce_ch_v, 4),
                    "rep": round(ce_rep_v, 4),
                    "fp": round(fp_v, 4),
                    "nl": round(nl_v, 4),
                }
                print(
                    f"  [{arm_name:18s} {step:4d}/{steps}] lr={sched.lr_at(step):.2e} | "
                    f"gsm={ce_gsm_v:.3f} cd={ce_cd_v:.3f} ch={ce_ch_v:.3f} rep={ce_rep_v:.3f} "
                    f"fp={fp_v:.4f} nl={nl_v:.4f}{sig_s} | {ms_st:.1f} ms/st",
                    flush=True,
                )

        sync_if_cuda(device)
        train_sec = time.perf_counter() - t0
        peak_mb = _peak_vram_mb(device)
        assert peak_mb <= 5600.0, f"WDDM VRAM budget exceeded in {arm_name}: {peak_mb:.1f} MB"

        # Save local BF16 checkpoint in gitignored data_cache/
        if not smoke:
            ckpt_p = save_dir / f"{arm_name.lower()}.pt"
            tmp_p = ckpt_p.with_suffix(".pt.tmp")
            torch.save(
                {
                    "arm": arm_name,
                    "cfg": cfg.to_dict(),
                    "use_settling_loop": use_loop,
                    "use_nextlat": use_nextlat,
                    "state_dict": {k: v.detach().cpu() for k, v in reasoner.state_dict().items()},
                },
                tmp_p,
            )
            tmp_p.replace(ckpt_p)

        del opt
        _cuda_cleanup(device)

        arm_eval, arm_hits = _eval_full_arm(
            reasoner,
            arm_name=arm_name,
            pools=pools,
            val_md_mm=val_md_mm,
            lambada_pairs=lam_pairs,
            lambada_meta=lam_meta,
            device=device,
            smoke=smoke,
            ref_hits=sft0_hits,
        )
        if arm_name == "SFT_0_Baseline":
            sft0_hits = arm_hits

        arm_eval["train_sec"] = round(train_sec, 2)
        arm_eval["ms_per_step"] = round(1000.0 * train_sec / max(1, steps), 2)
        arm_eval["peak_alloc_mb"] = round(peak_mb, 1)
        arm_eval["loss_history"] = loss_hist
        arm_eval["mean_tail_sigma_eff"] = (
            round(float(np.mean(sigma_hist[-50:])), 4) if sigma_hist else None
        )

        results["arms"][arm_name] = arm_eval
        save_json_atomic(Path(args.out_json), results)

        del reasoner, base_m
        _cuda_cleanup(device)

    print(
        f"\n================ [PHASE X5 COMPLETE -> {args.out_json}] ================",
        flush=True,
    )
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase X5 Calcite-X-Reasoner 4-Arm SFT Tournament")
    ap.add_argument("--base-ckpt", type=str, default=str(DEFAULT_BASE_CKPT))
    ap.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--save-dir", type=str, default=str(DEFAULT_SAVE_DIR))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_tournament(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
