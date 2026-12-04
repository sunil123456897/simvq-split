"""
Phase U (`Calcite v7-Minimal`) — No-BPTT Energy-Based `System-2` (`CRAM+z / UEBR`, Besag PL)
on top of Frozen Pretrained `Calcite v7-Minimal` (`S2_25M`, `2-bit LUT` & `BF16`, `d_model=448`)
(`scripts/phase_u/run_phase_u_v7_system2.py`).

Zero-Cheat & Frozen-Dir Invariants:
  - `0`-byte diff in `experiments/`, `calcite_v7/`, and all 6 frozen directories.
  - Captures exact post-`norm_f` byte representations (`[B, L, 448]`) via `model.lm_head`
    forward pre-hook + chunk-aligned `DeltaProduct` epistemic surprise (`last_chunk_query_surprise`)
    + token-level `VarEntropy(logits)`.
  - Runs the strict Phase J Zero-Cheat protocol (`d_model=448` passed directly into
    `OpenGraphCRAMSolver` / `UEBROpenGraphSolver`):
      1) `--smoke`: gradcheck, `100%` live finite grads, `64/32/32` GSM8K + `32` Stress, `0` vault reads.
      2) Full ablation ladder on frozen `Calcite v7-Minimal 2-bit LUT` (`8.09 MB`):
         `B0` (`seeds 2026, 2027` -> `2*sigma`), `A3` (`seeds 2026, 2027`, Besag PL, `0` BPTT),
         plus `A3_BF16` (`seed 2026`) retention comparison.
      3) Stop-Crane Gate (`BlindDev` & `BlindDev-Stress`) BEFORE opening single-shot sealed OOD
         vaults (`MultiArith-600`, `ASDiv-A`, `SVAMP-1000`, `max_calls=1` each) and `GSM8K test.jsonl`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import save_json_atomic  # noqa: E402
from calcite_v7 import (  # noqa: E402
    CalciteV7Config,
    CalciteV7LM,
    apply_v7_ternary_qat,
    pack_v7_model_2bit_lut,
)
from experiments.cram_gsm8k.cram_open_graph import OpenGraphCRAMSolver  # noqa: E402
from experiments.cram_gsm8k.slot_extractor import (  # noqa: E402
    ExtractedSlot,
    TrainInducedQuantityExtractor,
)
from experiments.cram_gsm8k.spherical_alu import SphericalBase10RegisterALU  # noqa: E402
from experiments.uebr_system2.tier1_gaq_extractor import (  # noqa: E402
    SingleShotMathVault,
    _compute_manifest_sha,
    _load_features_npz,
    _save_features_npz,
    build_blind_dev_stress_split,
    build_prompt_for_all_slots,
)
from experiments.uebr_system2.uebr_graph_solver import (  # noqa: E402
    _ANCHOR_TRAIN_CACHE,
    UEBROpenGraphSolver,
    verify_matrix_laplacian_gradcheck,
)
from run_phase_j_uebr_benchmark import (  # noqa: E402
    ASDIV_PATH,
    GSM8K_TRAIN_PATH,
    MULTIARITH_PATH,
    SVAMP_PATH,
    _load_gsm8k_train_splits,
    _verify_all_live_grads,
    evaluate_math_split,
)
from simvq_split.quant_lut import compute_2bit_lut_footprint  # noqa: E402
from simvq_split.tokenizer import ByteBPETokenizer  # noqa: E402

GSM8K_TEST_PATH = ROOT_DIR / "benchmarks" / "gsm8k" / "test.jsonl"
PHASE_U_OUT_DIR = ROOT_DIR / "benchmarks" / "phase_u_v7"
PHASE_U_CACHE_DIR = PHASE_U_OUT_DIR / "cache"
DEFAULT_LUT_CKPT = ROOT_DIR / "checkpoints" / "calcite_v7_s2_25m_ep2_2bit_lut.pt"
DEFAULT_BF16_CKPT = ROOT_DIR / "benchmarks" / "phase_r_v7" / "phase_t_s2_25m_ep2_bf16.pt"
DEFAULT_OUT_JSON = PHASE_U_OUT_DIR / "phase_u_v7_system2_results.json"
PHASE_J_REF_JSON = ROOT_DIR / "benchmarks" / "phase_j_uebr_system2_results.json"


def _cfg_from_dict(d: Dict[str, Any]) -> CalciteV7Config:
    valid = set(CalciteV7Config.__dataclass_fields__.keys())
    kw: Dict[str, Any] = {}
    for k, v in d.items():
        if k not in valid:
            continue
        kw[k] = tuple(v) if isinstance(v, list) else v
    return CalciteV7Config(**kw)


def load_calcite_v7_checkpoint(
    ckpt_path: Path,
    *,
    device: str = "cuda",
    store_max_entries: int = 512,
) -> Tuple[CalciteV7LM, CalciteV7Config, Dict[str, Any]]:
    """Loads either a `BF16/FP32` or physically packed `2-bit LUT` `CalciteV7LM` checkpoint."""
    src = Path(ckpt_path)
    assert src.is_file(), f"Missing Calcite v7 checkpoint: {src}"
    blob = torch.load(src, map_location="cpu", weights_only=False)
    cfg = _cfg_from_dict(blob["cfg"])
    cfg.store_max_entries = int(store_max_entries)
    if device == "cpu":
        cfg.use_fast_kernels = False

    is_lut = bool(blob.get("packed_2bit_lut", False))
    base = CalciteV7LM(cfg).cpu().float().eval()
    if is_lut:
        base.set_fast_kernels(False)
        apply_v7_ternary_qat(base)
        model = pack_v7_model_2bit_lut(base).eval()
        model.load_state_dict(blob["state_dict"], strict=True)
        fp_info = compute_2bit_lut_footprint(model)
    else:
        model = base
        model.load_state_dict(blob["state_dict"], strict=True)
        fp_info = None

    model = model.to(device).eval()
    meta: Dict[str, Any] = {
        "ckpt_path": str(src),
        "packed_2bit_lut": is_lut,
        "d_model": int(cfg.d_model),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "footprint": fp_info,
    }
    return model, cfg, meta


@torch.no_grad()
def extract_calcite_v7_features_from_model(
    model: CalciteV7LM,
    cfg: CalciteV7Config,
    questions: Sequence[str],
    slots_per_q: Sequence[Sequence[ExtractedSlot]],
    extractor: TrainInducedQuantityExtractor,
    *,
    device: str = "cuda",
    batch_size: int = 32,
    post_window: int = 16,
    max_prompt_bytes: int = 768,
    lam_var: float = 0.05,
    split_tag: str = "split",
) -> Tuple[List[Dict[str, object]], Dict[str, Any]]:
    """Extracts frozen `CalciteV7LM` post-`norm_f` hidden states + `DeltaProduct` surprise + `VarEntropy`."""
    if not questions:
        return [], {"n_prompts": 0, "cached": False}

    t0 = time.perf_counter()
    eff_dev = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    model.eval()
    d_model = int(cfg.d_model)
    tok = ByteBPETokenizer(merges=[])
    use_amp = eff_dev == "cuda" and torch.cuda.is_bf16_supported()

    captured: Dict[str, torch.Tensor] = {}

    def _pre_hook(_mod, inp):
        captured["h_norm"] = inp[0].detach()

    hook_h = model.lm_head.register_forward_pre_hook(_pre_hook)

    prepared = [
        build_prompt_for_all_slots(
            extractor=extractor,
            q_text=q,
            slots=sl,
            tok=tok,
            post_window=post_window,
            max_prompt_bytes=max_prompt_bytes,
        )
        for q, sl in zip(questions, slots_per_q)
    ]
    order = sorted(range(len(questions)), key=lambda i: len(prepared[i][0]))
    pad_id = int(tok.PAD_ID)
    out_list: List[Dict[str, object]] = [{} for _ in range(len(questions))]

    try:
        for b0 in range(0, len(order), batch_size):
            b_idxs = order[b0 : b0 + batch_size]
            lens = [len(prepared[qi][0]) for qi in b_idxs]
            max_l = max(lens)
            xb = torch.tensor(
                [prepared[qi][0] + [pad_id] * (max_l - len(prepared[qi][0])) for qi in b_idxs],
                dtype=torch.long,
                device=eff_dev,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(xb)
            h_batch = captured["h_norm"].float().cpu().numpy()

            lg_f = logits.float()
            lp = F.log_softmax(lg_f, dim=-1)
            p = lp.exp()
            ent = -(p * lp).sum(dim=-1, keepdim=True)
            varent_batch = (p * ((-lp - ent) ** 2)).sum(dim=-1).cpu().numpy()

            # Map chunk-level DeltaProduct query surprise `[B, M]` to byte positions `[B, L]`
            u_chunk = getattr(model, "last_chunk_query_surprise", None)
            if u_chunk is not None:
                u_c = u_chunk.float()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    _, _, chunk_ctx = model.byte_chunker.encode_to_chunks(model.tok_emb(xb), xb)
                slot_idx = chunk_ctx.slot_idx.clamp(min=0, max=max(0, u_c.size(1) - 1))
                u_batch = torch.gather(u_c, 1, slot_idx).cpu().numpy()
            else:
                u_batch = np.zeros((len(b_idxs), max_l), dtype=np.float32)

            for r_i, orig_i in enumerate(b_idxs):
                t_ids, n_sp, p_sp, q_idx = prepared[orig_i]
                l_i = len(t_ids)
                h_seq = h_batch[r_i, :l_i]
                u_seq = u_batch[r_i, :l_i]
                ve_seq = varent_batch[r_i, :l_i]

                h_q = h_seq[q_idx].astype(np.float32)
                u_q = float(u_seq[q_idx])
                ve_q = float(ve_seq[q_idx])
                k_sl = len(n_sp)
                if k_sl > 0:
                    h_num = np.stack(
                        [h_seq[a:b].mean(axis=0) for a, b in n_sp], axis=0
                    ).astype(np.float32)
                    h_post = np.stack(
                        [h_seq[a:b].mean(axis=0) for a, b in p_sp], axis=0
                    ).astype(np.float32)
                    u_sl = np.array(
                        [float(u_seq[a:b].mean()) for a, b in p_sp], dtype=np.float32
                    )
                    ve_sl = np.array(
                        [float(ve_seq[a:b].mean()) for a, b in p_sp], dtype=np.float32
                    )
                    u_q = max(u_q, float(np.percentile(u_sl, 75)))
                else:
                    h_num = np.zeros((0, d_model), dtype=np.float32)
                    h_post = np.zeros((0, d_model), dtype=np.float32)
                    u_sl = np.zeros((0,), dtype=np.float32)
                    ve_sl = np.zeros((0,), dtype=np.float32)

                u_risk = float(u_q + lam_var * ve_q)
                out_list[orig_i] = {
                    "h_num": h_num,
                    "h_post": h_post,
                    "h_q": h_q,
                    "u_slots": u_sl,
                    "varent_slots": ve_sl,
                    "u_prob": u_q,
                    "varent_q": ve_q,
                    "u_risk": u_risk,
                    "beam_plans": [],
                }
            if ((b0 // batch_size) + 1) % 25 == 0 or (b0 + len(b_idxs)) >= len(order):
                done_n = min(b0 + len(b_idxs), len(order))
                print(
                    f"  [Calcite v7 Extract | {split_tag}] {done_n}/{len(order)} prompts "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    finally:
        hook_h.remove()

    u_probs = np.array([float(f["u_prob"]) for f in out_list], dtype=np.float64)
    ve_qs = np.array([float(f["varent_q"]) for f in out_list], dtype=np.float64)
    u_risks = np.array([float(f["u_risk"]) for f in out_list], dtype=np.float64)
    stats = {
        "n_prompts": len(out_list),
        "cached": False,
        "d_model": d_model,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "u_dp_mean": round(float(u_probs.mean()), 4),
        "u_dp_std": round(float(u_probs.std()), 4),
        "u_dp_p75": round(float(np.percentile(u_probs, 75)), 4),
        "varent_q_mean": round(float(ve_qs.mean()), 4),
        "u_risk_mean": round(float(u_risks.mean()), 4),
        "u_risk_p95": round(float(np.percentile(u_risks, 95)), 4),
    }
    return out_list, stats


@torch.no_grad()
def extract_calcite_v7_features(
    questions: Sequence[str],
    slots_per_q: Sequence[Sequence[ExtractedSlot]],
    extractor: TrainInducedQuantityExtractor,
    ckpt_path: Path,
    *,
    cache_path: Optional[Path] = None,
    device: str = "cuda",
    batch_size: int = 32,
    post_window: int = 16,
    max_prompt_bytes: int = 768,
    reuse_cache: bool = True,
    lam_var: float = 0.05,
    split_tag: str = "split",
    loaded_bundle: Optional[Tuple[CalciteV7LM, CalciteV7Config, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, object]], Dict[str, Any]]:
    """SHA-256 cached feature extraction wrapper for frozen `CalciteV7LM` (`2-bit LUT` or `BF16`)."""
    ckpt_p = Path(ckpt_path)
    assert ckpt_p.is_file(), f"Missing Calcite v7 checkpoint: {ckpt_p}"
    ckpt_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
    manifest_sha = _compute_manifest_sha(
        ckpt_sha + "|v7_dp_v1", questions, slots_per_q, post_window
    )

    if reuse_cache and cache_path is not None:
        cached = _load_features_npz(cache_path, manifest_sha)
        if cached is not None:
            print(
                f"  [Calcite v7 Extract | {split_tag}] loaded SHA-256 cache "
                f"({len(cached)} prompts): {cache_path.name}",
                flush=True,
            )
            u_r = np.array([float(f["u_risk"]) for f in cached], dtype=np.float64)
            return cached, {
                "n_prompts": len(cached),
                "cached": True,
                "u_risk_mean": round(float(u_r.mean()), 4),
                "u_risk_p95": round(float(np.percentile(u_r, 95)), 4),
            }

    if loaded_bundle is not None:
        model, cfg, meta = loaded_bundle
    else:
        model, cfg, meta = load_calcite_v7_checkpoint(ckpt_p, device=device)

    feats, stats = extract_calcite_v7_features_from_model(
        model,
        cfg,
        questions,
        slots_per_q,
        extractor,
        device=device,
        batch_size=batch_size,
        post_window=post_window,
        max_prompt_bytes=max_prompt_bytes,
        lam_var=lam_var,
        split_tag=split_tag,
    )
    stats["packed_2bit_lut"] = bool(meta["packed_2bit_lut"])
    if meta.get("footprint") is not None:
        stats["total_lut_kb"] = round(float(meta["footprint"]["total_lut_kb"]), 2)
    if cache_path is not None:
        _save_features_npz(cache_path, manifest_sha, feats, d_model=int(cfg.d_model))

    if loaded_bundle is None:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return feats, stats


def _load_gsm8k_test() -> List[Dict[str, str]]:
    assert GSM8K_TEST_PATH.is_file(), f"Missing {GSM8K_TEST_PATH}"
    with open(GSM8K_TEST_PATH, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows


def run_smoke_tracer(ckpt_path: Path, device: str) -> int:
    print("=== [Phase U | Tracer #1 Smoke] Calcite v7 (d=448) + UEBR System-2 ===", flush=True)
    t0 = time.perf_counter()
    grad_err = verify_matrix_laplacian_gradcheck(seed=2026)
    assert grad_err < 1e-7, f"Matrix Laplacian gradcheck failed: {grad_err}"
    print(f"  [Check 1] Matrix-RHS float64 gradcheck max_err = {grad_err:.2e}", flush=True)

    tr_all, cal_all, dev_all = _load_gsm8k_train_splits()
    tr_s, cal_s, dev_s = tr_all[:64], cal_all[:32], dev_all[:32]
    ext = TrainInducedQuantityExtractor()
    ext.fit(tr_all[:600])
    stress_s = build_blind_dev_stress_split(dev_s, ext, seed=2026)

    sl_tr = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in tr_s]
    sl_cal = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in cal_s]
    sl_dev = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in dev_s]
    sl_str = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in stress_s]

    bundle = load_calcite_v7_checkpoint(ckpt_path, device=device)
    d_model = int(bundle[1].d_model)
    f_tr, st_tr = extract_calcite_v7_features(
        [str(it["question"]) for it in tr_s], sl_tr, ext, ckpt_path,
        device=device, reuse_cache=False, split_tag="smoke_tr64", loaded_bundle=bundle,
    )
    f_cal, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in cal_s], sl_cal, ext, ckpt_path,
        device=device, reuse_cache=False, split_tag="smoke_cal32", loaded_bundle=bundle,
    )
    f_dev, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in dev_s], sl_dev, ext, ckpt_path,
        device=device, reuse_cache=False, split_tag="smoke_dev32", loaded_bundle=bundle,
    )
    f_str, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in stress_s], sl_str, ext, ckpt_path,
        device=device, reuse_cache=False, split_tag="smoke_str32", loaded_bundle=bundle,
    )
    del bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  [Check 2] Extracted d_model={d_model} | stats={st_tr}", flush=True)

    alu = SphericalBase10RegisterALU(d_sub=15, num_digits=12, seed=3301)
    solver = UEBROpenGraphSolver(
        extractor=ext, alu=alu, d_model=d_model, device=device, seed=2026,
        use_birkhoff_qap=True, use_rlns_and_null=True, use_gaq_bridge=True, use_spd_laplacian=True,
    )
    fit_st = solver.fit_bptt_free(tr_s, sl_tr, f_tr, epochs=2, batch_size=32, lr=0.006)
    live_p, tot_p = _verify_all_live_grads(solver, tr_s, sl_tr, f_tr)
    assert live_p == tot_p, f"Dead grads detected: {live_p}/{tot_p}"
    assert float(fit_st["laplacian_min_eig"]) > 0.0
    assert float(fit_st["epc_max_err"]) < 1e-4
    assert float(fit_st["wm_eff_min_pen"]) > 0.0

    solver.calibrate_on_split(cal_s, sl_cal, f_cal)
    r_dev = evaluate_math_split(solver, dev_s, sl_dev, f_dev, "Smoke_Dev32")
    r_str = evaluate_math_split(solver, stress_s, sl_str, f_str, "Smoke_Str32")
    assert float(r_dev["max_norm_drift"]) < 1e-6 and float(r_str["max_norm_drift"]) < 1e-6
    assert float(r_str.get("birkhoff_lossless_pct", 100.0)) == 100.0
    print(
        f"  [Check 3] Live grads={live_p}/{tot_p} | Dev32={r_dev['pass1_pct']}% | "
        f"Str32={r_str['pass1_pct']}% | elapsed={time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    print("PHASE U SMOKE TRACER PASSED", flush=True)
    return 0


def run_phase_u(args: argparse.Namespace) -> Dict[str, Any]:
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    lut_ckpt = Path(args.lut_ckpt)
    bf16_ckpt = Path(args.bf16_ckpt) if args.bf16_ckpt else None

    if args.smoke:
        target = lut_ckpt if lut_ckpt.is_file() else bf16_ckpt
        assert target is not None and target.is_file(), f"Missing smoke checkpoint: {lut_ckpt}"
        run_smoke_tracer(target, device)
        return {"smoke_passed": True}

    t_all0 = time.perf_counter()
    grad_err = verify_matrix_laplacian_gradcheck(seed=2026)
    assert grad_err < 1e-7, f"Matrix Laplacian gradcheck failed: {grad_err}"

    tr_items, cal_items, dev_items = _load_gsm8k_train_splits()
    ext = TrainInducedQuantityExtractor()
    ext.fit(tr_items)
    stress_items = build_blind_dev_stress_split(dev_items, ext, seed=2026)

    # Sealed single-shot OOD vaults (`read_questions_only()` ONLY for feature extraction!)
    ma_vault = SingleShotMathVault(MULTIARITH_PATH, max_calls=1)
    as_vault = SingleShotMathVault(ASDIV_PATH, max_calls=1)
    sv_vault = SingleShotMathVault(SVAMP_PATH, max_calls=1)
    ma_q_only = ma_vault.read_questions_only()
    as_q_only = as_vault.read_questions_only()
    sv_q_only = sv_vault.read_questions_only()

    gsm_test_raw = _load_gsm8k_test()
    gsm_test_q_only = [str(it["question"]) for it in gsm_test_raw]

    sl_tr = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in tr_items]
    sl_cal = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in cal_items]
    sl_dev = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in dev_items]
    sl_str = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in stress_items]
    sl_ma = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in ma_q_only]
    sl_as = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in as_q_only]
    sl_sv = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in sv_q_only]
    sl_gt = [ext.extract_slots(q, include_aux_consts=True)[0] for q in gsm_test_q_only]

    PHASE_U_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    reuse = not args.no_reuse_cache

    # 1. Extract frozen Calcite v7-Minimal 2-bit LUT features (single load, reused across splits)
    print(f"\n=== [Phase U | Extract Frozen Calcite v7 2-bit LUT: {lut_ckpt.name}] ===", flush=True)
    lut_bundle = load_calcite_v7_checkpoint(lut_ckpt, device=device)
    d_model = int(lut_bundle[1].d_model)
    lut_meta = lut_bundle[2]

    f_tr, st_tr = extract_calcite_v7_features(
        [str(it["question"]) for it in tr_items], sl_tr, ext, lut_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_lut_gsm8k_tr6000.npz",
        device=device, reuse_cache=reuse, split_tag="v7_lut_tr6000", loaded_bundle=lut_bundle,
    )
    f_cal, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in cal_items], sl_cal, ext, lut_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_lut_gsm8k_cal736.npz",
        device=device, reuse_cache=reuse, split_tag="v7_lut_cal736", loaded_bundle=lut_bundle,
    )
    f_dev, st_dev = extract_calcite_v7_features(
        [str(it["question"]) for it in dev_items], sl_dev, ext, lut_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_lut_gsm8k_dev737.npz",
        device=device, reuse_cache=reuse, split_tag="v7_lut_dev737", loaded_bundle=lut_bundle,
    )
    f_str, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in stress_items], sl_str, ext, lut_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_lut_gsm8k_stress737.npz",
        device=device, reuse_cache=reuse, split_tag="v7_lut_stress737", loaded_bundle=lut_bundle,
    )
    f_ma, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in ma_q_only], sl_ma, ext, lut_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_lut_multiarith600.npz",
        device=device, reuse_cache=reuse, split_tag="v7_lut_multiarith600", loaded_bundle=lut_bundle,
    )
    f_as, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in as_q_only], sl_as, ext, lut_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_lut_asdiv2078.npz",
        device=device, reuse_cache=reuse, split_tag="v7_lut_asdiv2078", loaded_bundle=lut_bundle,
    )
    f_sv, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in sv_q_only], sl_sv, ext, lut_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_lut_svamp1000.npz",
        device=device, reuse_cache=reuse, split_tag="v7_lut_svamp1000", loaded_bundle=lut_bundle,
    )
    f_gt, _ = extract_calcite_v7_features(
        gsm_test_q_only, sl_gt, ext, lut_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_lut_gsm8k_test1319.npz",
        device=device, reuse_cache=reuse, split_tag="v7_lut_gsm8k_test1319", loaded_bundle=lut_bundle,
    )
    del lut_bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    alu = SphericalBase10RegisterALU(d_sub=15, num_digits=12, seed=3301)

    def _run_solver(
        label: str,
        seed: int,
        *,
        is_baseline: bool,
        feats_tr: List[Dict[str, object]],
        feats_cal: List[Dict[str, object]],
        feats_dev: List[Dict[str, object]],
        feats_str: List[Dict[str, object]],
    ) -> Tuple[Any, Dict[str, Any]]:
        print(f"\n=== [Phase U | {label} | seed={seed} | d_model={d_model}] ===", flush=True)
        t_fit0 = time.perf_counter()
        if is_baseline:
            slv: Any = OpenGraphCRAMSolver(ext, alu, d_model=d_model, device=device, seed=seed)
            fit_r = slv.fit_bptt_free(tr_items, sl_tr, feats_tr, epochs=10, batch_size=128, lr=0.018)
        else:
            slv = UEBROpenGraphSolver(
                ext, alu, d_model=d_model, device=device, seed=seed,
                use_birkhoff_qap=True, use_rlns_and_null=True,
                use_gaq_bridge=True, use_spd_laplacian=True,
            )
            fit_r = slv.fit_bptt_free(tr_items, sl_tr, feats_tr, epochs=10, batch_size=96, lr=0.006)
        fit_wall = time.perf_counter() - t_fit0
        cal_r = slv.calibrate_on_split(cal_items, sl_cal, feats_cal)
        dev_r = evaluate_math_split(slv, dev_items, sl_dev, feats_dev, f"{label}_BlindDev")
        str_r = evaluate_math_split(slv, stress_items, sl_str, feats_str, f"{label}_BlindDevStress")
        print(
            f"-> [{label}] fit={fit_wall:.1f}s (0 BPTT) | "
            f"BlindDev={dev_r['pass1_pct']}% (Unary={dev_r['unary_ablation_pass1_pct']}%, "
            f"Pass@5={dev_r['pass5_pct']}%, Oracle={dev_r['oracle_pct']}%) | "
            f"Stress={str_r['pass1_pct']}% (Pass@5={str_r['pass5_pct']}%)",
            flush=True,
        )
        return slv, {
            "fit": fit_r,
            "fit_wall_sec": round(fit_wall, 2),
            "bptt_steps": 0,
            "cal": cal_r,
            "blind_dev": dev_r,
            "blind_dev_stress": str_r,
        }

    b0_s26, b0_26_rep = _run_solver(
        "B0_v7_lut_seed2026", 2026, is_baseline=True,
        feats_tr=f_tr, feats_cal=f_cal, feats_dev=f_dev, feats_str=f_str,
    )
    _, b0_27_rep = _run_solver(
        "B0_v7_lut_seed2027", 2027, is_baseline=True,
        feats_tr=f_tr, feats_cal=f_cal, feats_dev=f_dev, feats_str=f_str,
    )
    a3_s26, a3_26_rep = _run_solver(
        "A3_v7_lut_seed2026", 2026, is_baseline=False,
        feats_tr=f_tr, feats_cal=f_cal, feats_dev=f_dev, feats_str=f_str,
    )
    _, a3_27_rep = _run_solver(
        "A3_v7_lut_seed2027", 2027, is_baseline=False,
        feats_tr=f_tr, feats_cal=f_cal, feats_dev=f_dev, feats_str=f_str,
    )

    # Optional BF16 teacher comparison on BlindDev & BlindDev-Stress
    bf16_rep: Optional[Dict[str, Any]] = None
    if bf16_ckpt is not None and bf16_ckpt.is_file():
        print(f"\n=== [Phase U | Extract Frozen Calcite v7 BF16: {bf16_ckpt.name}] ===", flush=True)
        bf_bundle = load_calcite_v7_checkpoint(bf16_ckpt, device=device)
        bf_tr, st_bf = extract_calcite_v7_features(
            [str(it["question"]) for it in tr_items], sl_tr, ext, bf16_ckpt,
            cache_path=PHASE_U_CACHE_DIR / "v7_bf16_gsm8k_tr6000.npz",
            device=device, reuse_cache=reuse, split_tag="v7_bf16_tr6000", loaded_bundle=bf_bundle,
        )
        bf_cal, _ = extract_calcite_v7_features(
            [str(it["question"]) for it in cal_items], sl_cal, ext, bf16_ckpt,
            cache_path=PHASE_U_CACHE_DIR / "v7_bf16_gsm8k_cal736.npz",
            device=device, reuse_cache=reuse, split_tag="v7_bf16_cal736", loaded_bundle=bf_bundle,
        )
        bf_dev, _ = extract_calcite_v7_features(
            [str(it["question"]) for it in dev_items], sl_dev, ext, bf16_ckpt,
            cache_path=PHASE_U_CACHE_DIR / "v7_bf16_gsm8k_dev737.npz",
            device=device, reuse_cache=reuse, split_tag="v7_bf16_dev737", loaded_bundle=bf_bundle,
        )
        bf_str, _ = extract_calcite_v7_features(
            [str(it["question"]) for it in stress_items], sl_str, ext, bf16_ckpt,
            cache_path=PHASE_U_CACHE_DIR / "v7_bf16_gsm8k_stress737.npz",
            device=device, reuse_cache=reuse, split_tag="v7_bf16_stress737", loaded_bundle=bf_bundle,
        )
        del bf_bundle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Clear process-level anchor cache before switching from 2-bit LUT to BF16 features
        # so `Wlm0` and `train_packs` are strictly computed from BF16 features (zero mismatch).
        _ANCHOR_TRAIN_CACHE.clear()
        _, bf16_rep = _run_solver(
            "A3_v7_bf16_seed2026", 2026, is_baseline=False,
            feats_tr=bf_tr, feats_cal=bf_cal, feats_dev=bf_dev, feats_str=bf_str,
        )
        bf16_rep["extract_stats"] = st_bf

    # Two-sigma noise floor & Stop-Crane Gate
    ts_dev = round(
        2.0 * abs(float(b0_26_rep["blind_dev"]["pass1_pct"]) - float(b0_27_rep["blind_dev"]["pass1_pct"])),
        2,
    )
    ts_str = round(
        2.0 * abs(float(b0_26_rep["blind_dev_stress"]["pass1_pct"]) - float(b0_27_rep["blind_dev_stress"]["pass1_pct"])),
        2,
    )
    mean_b0_dev = 0.5 * (float(b0_26_rep["blind_dev"]["pass1_pct"]) + float(b0_27_rep["blind_dev"]["pass1_pct"]))
    mean_b0_str = 0.5 * (float(b0_26_rep["blind_dev_stress"]["pass1_pct"]) + float(b0_27_rep["blind_dev_stress"]["pass1_pct"]))
    mean_a3_dev = 0.5 * (float(a3_26_rep["blind_dev"]["pass1_pct"]) + float(a3_27_rep["blind_dev"]["pass1_pct"]))
    mean_a3_str = 0.5 * (float(a3_26_rep["blind_dev_stress"]["pass1_pct"]) + float(a3_27_rep["blind_dev_stress"]["pass1_pct"]))

    stop_crane_ok = (
        (mean_a3_dev - mean_b0_dev) > max(ts_dev, 0.25)
        and (mean_a3_str - mean_b0_str) > max(ts_str, 0.50)
        and float(a3_26_rep["fit"]["wm_eff_min_pen"]) > 0.0
        and float(a3_27_rep["fit"]["wm_eff_min_pen"]) > 0.0
        and float(a3_26_rep["fit"]["laplacian_min_eig"]) > 0.0
        and float(a3_27_rep["fit"]["laplacian_min_eig"]) > 0.0
        and float(a3_26_rep["fit"]["epc_max_err"]) < 1e-4
        and float(a3_27_rep["fit"]["epc_max_err"]) < 1e-4
        and float(a3_26_rep["blind_dev_stress"]["birkhoff_lossless_pct"]) == 100.0
        and float(a3_26_rep["blind_dev"]["max_norm_drift"]) < 1e-6
    )

    sealed_ood: Dict[str, Any] = {}
    gsm8k_test_rep: Optional[Dict[str, Any]] = None
    gsm8k_test_calls = 0

    if not stop_crane_ok:
        print(
            f"\n[STOP-CRANE TRIGGERED] mean_B0_dev={mean_b0_dev:.2f}% -> mean_A3_dev={mean_a3_dev:.2f}% "
            f"(2s={ts_dev:.2f}pp) | mean_B0_str={mean_b0_str:.2f}% -> mean_A3_str={mean_a3_str:.2f}% "
            f"(2s={ts_str:.2f}pp)",
            flush=True,
        )
    else:
        print("\n=== [Phase U | Stop-Crane PASSED -> Single-Shot Sealed OOD & GSM8K Test] ===", flush=True)
        ma_full = ma_vault.open_once()
        sealed_ood["MultiArith_600"] = {
            "B0_base": evaluate_math_split(b0_s26, ma_full, sl_ma, f_ma, "Sealed_MultiArith_B0"),
            "A3_uebr": evaluate_math_split(a3_s26, ma_full, sl_ma, f_ma, "Sealed_MultiArith_A3"),
        }
        print(
            f"  [MultiArith-600] B0={sealed_ood['MultiArith_600']['B0_base']['pass1_pct']}% -> "
            f"A3={sealed_ood['MultiArith_600']['A3_uebr']['pass1_pct']}%",
            flush=True,
        )

        as_full = as_vault.open_once()
        sealed_ood["ASDiv_A"] = {
            "B0_base": evaluate_math_split(b0_s26, as_full, sl_as, f_as, "Sealed_ASDivA_B0"),
            "A3_uebr": evaluate_math_split(a3_s26, as_full, sl_as, f_as, "Sealed_ASDivA_A3"),
        }
        print(
            f"  [ASDiv-A (N=2078)] B0={sealed_ood['ASDiv_A']['B0_base']['pass1_pct']}% -> "
            f"A3={sealed_ood['ASDiv_A']['A3_uebr']['pass1_pct']}%",
            flush=True,
        )

        sv_full = sv_vault.open_once()
        sealed_ood["SVAMP_1000"] = {
            "B0_base": evaluate_math_split(b0_s26, sv_full, sl_sv, f_sv, "Sealed_SVAMP_B0"),
            "A3_uebr": evaluate_math_split(a3_s26, sv_full, sl_sv, f_sv, "Sealed_SVAMP_A3"),
        }
        print(
            f"  [SVAMP-1000] B0={sealed_ood['SVAMP_1000']['B0_base']['pass1_pct']}% -> "
            f"A3={sealed_ood['SVAMP_1000']['A3_uebr']['pass1_pct']}%",
            flush=True,
        )

        gsm8k_test_calls = 1
        gsm8k_test_rep = {
            "B0_base": evaluate_math_split(b0_s26, gsm_test_raw, sl_gt, f_gt, "GSM8K_Test_B0"),
            "A3_uebr": evaluate_math_split(a3_s26, gsm_test_raw, sl_gt, f_gt, "GSM8K_Test_A3"),
        }
        print(
            f"  [GSM8K Test (N={len(gsm_test_raw)})] B0={gsm8k_test_rep['B0_base']['pass1_pct']}% -> "
            f"A3={gsm8k_test_rep['A3_uebr']['pass1_pct']}% "
            f"(Pass@5={gsm8k_test_rep['A3_uebr']['pass5_pct']}%, "
            f"Oracle={gsm8k_test_rep['A3_uebr']['oracle_pct']}%)",
            flush=True,
        )

    # Load Phase J Tier-1 reference numbers if available
    phase_j_ref: Dict[str, Any] = {}
    if PHASE_J_REF_JSON.is_file():
        pj = json.loads(PHASE_J_REF_JSON.read_text(encoding="utf-8"))
        lad = pj.get("ablation_ladder") or {}
        phase_j_ref = {
            "A3_seed2026_blind_dev_pct": (lad.get("A3_full_uebr_seed2026") or {}).get("blind_dev", {}).get("pass1_pct"),
            "A3_seed2026_stress_pct": (lad.get("A3_full_uebr_seed2026") or {}).get("blind_dev_stress", {}).get("pass1_pct"),
            "MultiArith_A3_pct": (pj.get("sealed_ood_benchmarks") or {}).get("MultiArith_600", {}).get("A3_uebr", {}).get("pass1_pct"),
            "ASDivA_A3_pct": (pj.get("sealed_ood_benchmarks") or {}).get("ASDiv_A", {}).get("A3_uebr", {}).get("pass1_pct"),
        }

    out_payload: Dict[str, Any] = {
        "phase": "Phase_U_Calcite_v7_NoBPTT_UEBR_System2",
        "protocol": {
            "device": device,
            "d_model": d_model,
            "lut_ckpt": str(lut_ckpt),
            "bf16_ckpt": str(bf16_ckpt) if bf16_ckpt else None,
            "lut_footprint": lut_meta.get("footprint"),
            "matrix_laplacian_gradcheck_max_err": float(grad_err),
            "bptt_steps": 0,
            "multiarith_vault_calls_used": ma_vault.calls_used,
            "asdiv_vault_calls_used": as_vault.calls_used,
            "svamp_vault_calls_used": sv_vault.calls_used,
            "gsm8k_test_calls_used": gsm8k_test_calls,
            "elapsed_sec": round(time.perf_counter() - t_all0, 2),
        },
        "extraction_stats": {
            "v7_lut_tr6000": st_tr,
            "v7_lut_dev737": st_dev,
        },
        "two_sigma_noise_floor": {
            "blind_dev_pass1_pp": ts_dev,
            "stress_dev_pass1_pp": ts_str,
            "mean_b0_blind_dev_pct": round(mean_b0_dev, 2),
            "mean_a3_blind_dev_pct": round(mean_a3_dev, 2),
            "mean_b0_stress_pct": round(mean_b0_str, 2),
            "mean_a3_stress_pct": round(mean_a3_str, 2),
        },
        "stop_crane_passed": bool(stop_crane_ok),
        "ablation_ladder": {
            "B0_v7_lut_seed2026": b0_26_rep,
            "B0_v7_lut_seed2027": b0_27_rep,
            "A3_v7_lut_seed2026": a3_26_rep,
            "A3_v7_lut_seed2027": a3_27_rep,
            "A3_v7_bf16_seed2026": bf16_rep,
        },
        "sealed_ood_benchmarks": sealed_ood,
        "gsm8k_test_single_shot": gsm8k_test_rep,
        "phase_j_tier1_ref": phase_j_ref,
    }
    save_json_atomic(args.out_json, out_payload)
    print(f"\n[Phase U DONE] saved -> {args.out_json}", flush=True)
    return out_payload


def _make_zero_lm_feats(slots_per_q: Sequence[Sequence[ExtractedSlot]], d_model: int) -> List[Dict[str, object]]:
    """Constructs zeroed LM-feature control (`h=0, u_risk=0`) to isolate symbolic Uf/Pf/Rf baseline."""
    out: List[Dict[str, object]] = []
    for sl in slots_per_q:
        k = len(sl)
        out.append(
            {
                "h_num": np.zeros((k, d_model), dtype=np.float32),
                "h_post": np.zeros((k, d_model), dtype=np.float32),
                "h_q": np.zeros((d_model,), dtype=np.float32),
                "u_slots": np.zeros((k,), dtype=np.float32),
                "varent_slots": np.zeros((k,), dtype=np.float32),
                "u_prob": 0.0,
                "varent_q": 0.0,
                "u_risk": 0.0,
                "beam_plans": [],
            }
        )
    return out


def run_patch_bf16_and_nolm(args: argparse.Namespace) -> Dict[str, Any]:
    """Re-runs cache-cleared `A3_v7_bf16_seed2026` and zero-LM `A3_no_lm_control_seed2026`
    on BlindDev & BlindDev-Stress without touching single-shot sealed OOD vaults."""
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    out_p = Path(args.out_json)
    assert out_p.is_file(), f"Missing existing Phase U results JSON: {out_p}"
    rep = json.loads(out_p.read_text(encoding="utf-8"))
    d_model = int(rep["protocol"]["d_model"])

    tr_items, cal_items, dev_items = _load_gsm8k_train_splits()
    ext = TrainInducedQuantityExtractor()
    ext.fit(tr_items)
    stress_items = build_blind_dev_stress_split(dev_items, ext, seed=2026)

    sl_tr = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in tr_items]
    sl_cal = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in cal_items]
    sl_dev = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in dev_items]
    sl_str = [ext.extract_slots(str(it["question"]), include_aux_consts=True)[0] for it in stress_items]

    bf16_ckpt = Path(args.bf16_ckpt)
    assert bf16_ckpt.is_file(), f"Missing BF16 checkpoint: {bf16_ckpt}"
    bf_tr, st_bf = extract_calcite_v7_features(
        [str(it["question"]) for it in tr_items], sl_tr, ext, bf16_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_bf16_gsm8k_tr6000.npz",
        device=device, reuse_cache=True, split_tag="v7_bf16_tr6000",
    )
    bf_cal, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in cal_items], sl_cal, ext, bf16_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_bf16_gsm8k_cal736.npz",
        device=device, reuse_cache=True, split_tag="v7_bf16_cal736",
    )
    bf_dev, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in dev_items], sl_dev, ext, bf16_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_bf16_gsm8k_dev737.npz",
        device=device, reuse_cache=True, split_tag="v7_bf16_dev737",
    )
    bf_str, _ = extract_calcite_v7_features(
        [str(it["question"]) for it in stress_items], sl_str, ext, bf16_ckpt,
        cache_path=PHASE_U_CACHE_DIR / "v7_bf16_gsm8k_stress737.npz",
        device=device, reuse_cache=True, split_tag="v7_bf16_stress737",
    )

    alu = SphericalBase10RegisterALU(d_sub=15, num_digits=12, seed=3301)

    def _fit_eval(label: str, ftr, fcal, fdev, fstr) -> Dict[str, Any]:
        _ANCHOR_TRAIN_CACHE.clear()
        print(f"\n=== [Phase U Control | {label} | cache cleared | d={d_model}] ===", flush=True)
        t0 = time.perf_counter()
        slv = UEBROpenGraphSolver(
            ext, alu, d_model=d_model, device=device, seed=2026,
            use_birkhoff_qap=True, use_rlns_and_null=True,
            use_gaq_bridge=True, use_spd_laplacian=True,
        )
        fit_r = slv.fit_bptt_free(tr_items, sl_tr, ftr, epochs=10, batch_size=96, lr=0.006)
        fit_wall = time.perf_counter() - t0
        cal_r = slv.calibrate_on_split(cal_items, sl_cal, fcal)
        dev_r = evaluate_math_split(slv, dev_items, sl_dev, fdev, f"{label}_BlindDev")
        str_r = evaluate_math_split(slv, stress_items, sl_str, fstr, f"{label}_BlindDevStress")
        print(
            f"-> [{label}] fit={fit_wall:.1f}s | BlindDev={dev_r['pass1_pct']}% "
            f"(U={dev_r['unary_ablation_pass1_pct']}%, P5={dev_r['pass5_pct']}%) | "
            f"Stress={str_r['pass1_pct']}% (P5={str_r['pass5_pct']}%)",
            flush=True,
        )
        return {
            "fit": fit_r,
            "fit_wall_sec": round(fit_wall, 2),
            "bptt_steps": 0,
            "anchor_cache_cleared": True,
            "cal": cal_r,
            "blind_dev": dev_r,
            "blind_dev_stress": str_r,
        }

    bf16_clean = _fit_eval("A3_v7_bf16_seed2026_clean", bf_tr, bf_cal, bf_dev, bf_str)
    bf16_clean["extract_stats"] = st_bf

    z_tr = _make_zero_lm_feats(sl_tr, d_model)
    z_cal = _make_zero_lm_feats(sl_cal, d_model)
    z_dev = _make_zero_lm_feats(sl_dev, d_model)
    z_str = _make_zero_lm_feats(sl_str, d_model)
    nolm_rep = _fit_eval("A3_no_lm_control_seed2026", z_tr, z_cal, z_dev, z_str)

    rep["ablation_ladder"]["A3_v7_bf16_seed2026"] = bf16_clean
    rep["ablation_ladder"]["A3_no_lm_control_seed2026"] = nolm_rep
    rep["protocol"]["bf16_anchor_cache_cleared"] = True
    save_json_atomic(out_p, rep)
    print(f"\n[Phase U Patch DONE] updated -> {out_p}", flush=True)
    return rep


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase U: No-BPTT UEBR System-2 on Calcite v7-Minimal")
    ap.add_argument("--lut-ckpt", type=Path, default=DEFAULT_LUT_CKPT)
    ap.add_argument("--bf16-ckpt", type=Path, default=DEFAULT_BF16_CKPT)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--patch-bf16-and-nolm", action="store_true")
    ap.add_argument("--no-reuse-cache", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.patch_bf16_and_nolm:
        run_patch_bf16_and_nolm(args)
    else:
        run_phase_u(args)


if __name__ == "__main__":
    main()
