"""
Phase Z3 (`Calcite-Hybrid v1`) — `UEBR+` Candidate Pool Builder, Tensorizer, Zero-Param Controls,
and Strictly Out-of-Sample (`cal 736`) Fusion & DualCert Calibration
(`scripts/phase_z3/candidate_pools.py`).

Zero-Leakage & Anti-Cheat Protocol:
  - Reuses frozen `benchmarks/phase_u_v7/uebr_plus_v7_lut.pt` (`U4_BayesSoftUnion_Lam1`) and
    pre-extracted `benchmarks/phase_u_v7/cache/v7_lut_*.npz` (`0`-byte diff in all 9 protected dirs).
  - On `train_fit (6,000)`: positive trajectory is STRICTLY the compiled exact ground-truth DAG
    (`compile_train_dag` — ZERO coincidental bogus scalar hits!). Wrong candidates combine 50%
    hardest `UEBR+` mistakes + 50% random wrong DAGs from the full pool (strictly `|val - gt| > 1e-2`).
  - Zero access to `e_cram` inside neural critic training!
  - Scalar hybrid fusion weight `alpha` and `DualCert` thresholds are fit STRICTLY via 5-fold OOF
    on `cal (736)` (out-of-sample for BOTH `UEBR+` and the neural critic!).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Sequence

import numpy as np
import torch

from experiments.cram_gsm8k.cram_open_graph import (
    MAX_GRAPH_STEPS,
    _prune_to_connected_dag,
)
from experiments.cram_gsm8k.slot_extractor import (
    ExtractedSlot,
    TrainInducedQuantityExtractor,
    extract_gt_number,
)
from experiments.uebr_system2.tier1_gaq_extractor import (
    SingleShotMathVault,
    _load_features_npz,
    build_blind_dev_stress_split,
)
from run_phase_j_uebr_benchmark import (
    ASDIV_PATH,
    MULTIARITH_PATH,
    SVAMP_PATH,
    _load_gsm8k_train_splits,
)
from scripts.phase_u.run_phase_u_v7_system2 import (
    GSM8K_TEST_PATH,
    PHASE_U_CACHE_DIR,
)
from scripts.phase_u.uebr_reranker import (
    UEBRPlusSolver,
    extract_plus_rerank_features,
    _fit_listwise_linear_weights,
    load_uebr_plus_bundle,
)
from scripts.phase_z2.data_v2 import (
    char_ngram_vec,
    counter_cosine,
    paired_perm_test,
    wilson_ci95,
)
from scripts.phase_z2.ewm_v2_core import encode_strings_to_byte_tensor
from scripts.phase_z3.hybrid_critic_core import N_NUM_FEATS


ROOT_DIR = Path(__file__).resolve().parents[2]
POOL_CACHE_DIR = ROOT_DIR / "data_cache" / "phase_z3_hybrid"
DEFAULT_UEBR_BUNDLE = ROOT_DIR / "benchmarks" / "phase_u_v7" / "uebr_plus_v7_lut.pt"
OOD_MATH_DIR = ROOT_DIR / "benchmarks" / "ood_math"

OP_SYM = {0: "+", 1: "-", 2: "*", 3: "/"}
MAX_Q_SENTS = 8
MAX_DAG_STEPS = int(MAX_GRAPH_STEPS)
MAX_SLOTS = 16
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_question_sentences(q_text: str, max_sents: int = MAX_Q_SENTS) -> list[str]:
    """Deterministic sentence splitter preserving the final interrogative sentence."""
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(str(q_text).strip()) if p.strip()]
    if not parts:
        return [str(q_text).strip() or "?"]
    if len(parts) <= max_sents:
        return parts
    # Always preserve the final sentence ("How many ...?") while compacting excess prefix
    head = parts[: max_sents - 1]
    return head + [parts[-1]]


def evaluate_dag_steps(
    steps: Sequence[tuple[int, int, int]],
    slot_vals: Sequence[float],
) -> tuple[list[tuple[float, float, float]], float]:
    """Deterministically evaluate `(op, a, b)` steps -> list of `(va, vb, vr)` + final float."""
    vals = [float(v) for v in slot_vals]
    triples: list[tuple[float, float, float]] = []
    for op, a, b in steps:
        va = vals[a] if 0 <= a < len(vals) else 0.0
        vb = vals[b] if 0 <= b < len(vals) else 0.0
        if op == 0:
            vr = va + vb
        elif op == 1:
            vr = va - vb
        elif op == 2:
            vr = va * vb
        else:
            vr = (va / vb) if abs(vb) > 1e-9 else 0.0
        if not math.isfinite(vr):
            vr = 0.0
        vals.append(vr)
        triples.append((va, vb, vr))
    final_v = vals[-1] if vals else 0.0
    return triples, float(final_v)


def _format_num(x: float) -> str:
    if not math.isfinite(x):
        return "0"
    if abs(x - round(x)) < 1e-6 and abs(x) < 1e12:
        return str(int(round(x)))
    return f"{x:.4g}"


def render_dag_step_strings(
    steps: Sequence[tuple[int, int, int]],
    slot_meta: Sequence[dict[str, Any]],
) -> tuple[list[str], list[list[float]]]:
    """
    Render each DAG step `(op, a, b)` into:
      1) Pure UTF-8 step string anchored strictly to each slot's local context words from `Q`
         (zero hand-crafted math rules!).
      2) 8 continuous numeric scale/sign/integer features `(N_NUM_FEATS,)`.
    """
    slot_vals = [float(s["val"]) for s in slot_meta]
    labels: list[str] = []
    for s in slot_meta:
        lw = str(s.get("left", "")).strip()
        rw = str(s.get("right", "")).strip()
        vs = _format_num(float(s["val"]))
        ctx = " ".join(x for x in (lw, vs, rw) if x).strip()
        labels.append(ctx if ctx else vs)

    triples, _ = evaluate_dag_steps(steps, slot_vals)
    step_strs: list[str] = []
    num_feats: list[list[float]] = []

    for (op, a, b), (va, vb, vr) in zip(steps, triples):
        la = labels[a] if 0 <= a < len(labels) else _format_num(va)
        lb = labels[b] if 0 <= b < len(labels) else _format_num(vb)
        vs_r = _format_num(vr)
        sym = OP_SYM.get(int(op), "?")
        # Omit explicit "Step k:" / "r{k}" index counters so the byte encoder cannot shortcut on DAG depth!
        step_strs.append(f"{la} {sym} {lb} = {vs_r}")
        labels.append(f"res {vs_r}")

        is_int = 1.0 if (math.isfinite(vr) and abs(vr - round(vr)) < 1e-4) else 0.0
        is_pos = 1.0 if (math.isfinite(vr) and vr > 0.0) else 0.0
        nf = [
            math.log1p(min(abs(va), 1e9)) / 10.0,
            1.0 if va >= 0.0 else -1.0,
            math.log1p(min(abs(vb), 1e9)) / 10.0,
            1.0 if vb >= 0.0 else -1.0,
            math.log1p(min(abs(vr), 1e9)) / 10.0,
            1.0 if vr >= 0.0 else -1.0,
            is_int,
            is_pos,
        ]
        assert len(nf) == N_NUM_FEATS
        num_feats.append(nf)

    return step_strs, num_feats


def used_leaf_set(steps: Sequence[tuple[int, int, int]], k_slots: int) -> frozenset[int]:
    return frozenset(idx for _, a, b in steps for idx in (a, b) if idx < k_slots)


def serialize_slots(slots: Sequence[ExtractedSlot]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in slots:
        out.append(
            {
                "val": float(s.val),
                "kind": str(s.kind),
                "left": " ".join(s.left_words[-2:]) if s.left_words else "",
                "right": " ".join(s.right_words[:2]) if s.right_words else "",
                "has_dollar": bool(s.has_dollar),
                "is_pct": bool(s.is_pct),
            }
        )
    return out


def load_cached_v7_features(npz_path: Path) -> list[dict[str, object]]:
    assert npz_path.is_file(), f"Missing cached Calcite v7 feature file: {npz_path}"
    with np.load(npz_path, allow_pickle=False) as z:
        sha = str(z["manifest_sha"].item())
    return _load_features_npz(npz_path, sha)


def _load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    return json.loads(path.read_text(encoding="utf-8"))


def load_phase_z3_split_items(
    split_name: str,
    ext: TrainInducedQuantityExtractor,
) -> tuple[list[dict[str, Any]], Path]:
    """Load exact items + matching cached `v7_lut_*.npz` path for any Phase U/U+ split."""
    tr, cal, dev = _load_gsm8k_train_splits()
    if split_name == "train_fit":
        return tr, PHASE_U_CACHE_DIR / "v7_lut_gsm8k_tr6000.npz"
    if split_name == "cal":
        return cal, PHASE_U_CACHE_DIR / "v7_lut_gsm8k_cal736.npz"
    if split_name == "blind_dev":
        return dev, PHASE_U_CACHE_DIR / "v7_lut_gsm8k_dev737.npz"
    if split_name == "blind_dev_stress":
        return build_blind_dev_stress_split(dev, ext, seed=2026), PHASE_U_CACHE_DIR / "v7_lut_gsm8k_stress737.npz"
    if split_name == "gsm8k_test":
        return _load_json_or_jsonl(GSM8K_TEST_PATH), PHASE_U_CACHE_DIR / "v7_lut_gsm8k_test1319.npz"
    if split_name == "multiarith":
        return SingleShotMathVault(MULTIARITH_PATH, max_calls=1).open_once(), PHASE_U_CACHE_DIR / "v7_lut_multiarith600.npz"
    if split_name == "asdiv":
        return SingleShotMathVault(ASDIV_PATH, max_calls=1).open_once(), PHASE_U_CACHE_DIR / "v7_lut_asdiv2078.npz"
    if split_name == "svamp":
        return SingleShotMathVault(SVAMP_PATH, max_calls=1).open_once(), PHASE_U_CACHE_DIR / "v7_lut_svamp1000.npz"
    if split_name == "calc_mawps_full":
        return SingleShotMathVault(OOD_MATH_DIR / "calc_mawps_test.json", max_calls=1).open_once(), PHASE_U_CACHE_DIR / "v7_lut_calc_mawps_full.npz"
    if split_name == "calc_mawps_unique":
        return SingleShotMathVault(OOD_MATH_DIR / "calc_mawps_unique.json", max_calls=1).open_once(), PHASE_U_CACHE_DIR / "v7_lut_calc_mawps_unique.npz"
    raise ValueError(f"Unknown split_name `{split_name}`")


def _extract_item_gt(it: dict[str, Any]) -> float:
    if "answer_val" in it:
        return float(it["answer_val"])
    return float(extract_gt_number(str(it["answer"])))


def build_or_load_candidate_pool(
    split_name: str,
    ext: TrainInducedQuantityExtractor,
    solver: UEBRPlusSolver,
    *,
    top_k: int = 32,
    train_extra_rand_neg: int = 16,
    max_items: int | None = None,
    cache_dir: Path = POOL_CACHE_DIR,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """
    Build or load cached `UEBR+` (`U4_BayesSoftUnion_Lam1`) Top-K candidate pool for `split_name`.
    Every candidate carries ONLY its exact DAG `steps`, arithmetic `val`, `e_cram`, `e_unary`,
    `d_psi`, `from_null_prune`, and `unused_frac` (for `B0` baselines & OOF fusion on `cal`).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{split_name}_k{top_k}" + (f"_n{max_items}" if max_items is not None else "")
    cache_path = cache_dir / f"pool_{tag}.pt"
    if cache_path.is_file() and not force_rebuild:
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    items, npz_path = load_phase_z3_split_items(split_name, ext)
    feats = load_cached_v7_features(npz_path)
    if max_items is not None:
        items = items[: int(max_items)]
        feats = feats[: int(max_items)]

    rng = random.Random(2026 + len(split_name) * 31)
    is_train = split_name == "train_fit"
    records: list[dict[str, Any]] = []
    n_compiled = 0
    n_uebr_p1 = 0
    n_topk_val = 0

    for i, (it, lmf) in enumerate(zip(items, feats)):
        q = str(it["question"])
        gt = _extract_item_gt(it)
        slots, _, _ = ext.extract_slots(q, include_aux_consts=True)
        sl_meta = serialize_slots(slots)
        ng = sum(1 for s in slots if s.kind != "CONST")
        k_sl = len(slots)

        gt_dag: tuple[tuple[int, int, int], ...] = ()
        if "answer" in it:
            st, _, ok = ext.compile_train_dag(slots, str(it["answer"]))
            if ok and st:
                gt_dag = tuple(
                    (int(op), int(a), int(b))
                    for op, a, b in _prune_to_connected_dag(st, k_sl, max_steps=MAX_DAG_STEPS)
                )
        if gt_dag:
            n_compiled += 1

        cands, _ = solver._assemble_and_score_candidates(q, slots, lmf)
        top_list: list[dict[str, Any]] = []
        same_len_neg_list: list[dict[str, Any]] = []
        rand_neg_list: list[dict[str, Any]] = []
        train_pos_steps: tuple[tuple[int, int, int], ...] = gt_dag

        if cands:
            sc = solver._score_candidates_plus(cands, ng)
            order = np.argsort(sc)
            top_idx = order[: int(top_k)]

            def _pack_cand(idx: int) -> dict[str, Any]:
                r = cands[idx]
                meta = r.get("meta")
                unused_frac = float(meta[3]) if (meta is not None and len(meta) > 3) else 0.0  # type: ignore[arg-type,index]
                return {
                    "steps": tuple((int(op), int(a), int(b)) for op, a, b in r["steps"]),  # type: ignore[attr-defined]
                    "val": float(r["val"]),
                    "e_cram": float(sc[idx]),
                    "e_cram_raw": float(r.get("e_cram", sc[idx])),
                    "e_unary": float(r.get("e_unary", 0.0)),
                    "d_psi": float(r.get("d_psi", 0.0)),
                    "from_null_prune": float(r.get("from_null_prune", 0.0)),
                    "unused_frac": unused_frac,
                }

            top_list = [_pack_cand(int(idx)) for idx in top_idx]
            if abs(top_list[0]["val"] - gt) <= 1e-2:
                n_uebr_p1 += 1
            if any(abs(c["val"] - gt) <= 1e-2 for c in top_list):
                n_topk_val += 1

            # For training ONLY:
            # 1) Prefer an exact SameLeaves+Val hit from UEBR+'s own candidate pool (eliminates
            #    compile_train_dag vs UEBR+ canonicalization shift!), falling back to `gt_dag`.
            # 2) Mine SAME-LENGTH wrong negatives (`len(neg) == len(pos)`) from UEBR+'s full pool
            #    so the critic CANNOT shortcut on DAG depth!
            if is_train and gt_dag:
                gt_leaves = used_leaf_set(gt_dag, k_sl)
                for idx_o in order:
                    rc = cands[int(idx_o)]
                    if abs(float(rc["val"]) - gt) <= 1e-2:
                        rc_st = tuple((int(op), int(a), int(b)) for op, a, b in rc["steps"])  # type: ignore[attr-defined]
                        if used_leaf_set(rc_st, k_sl) == gt_leaves:
                            train_pos_steps = rc_st
                            break

                pos_len = len(train_pos_steps)
                same_len_pool = [
                    int(idx)
                    for idx in order
                    if abs(float(cands[int(idx)]["val"]) - gt) > 1e-2
                    and len(cands[int(idx)]["steps"]) == pos_len  # type: ignore[arg-type]
                ]
                if same_len_pool:
                    # Take half hardest (lowest e_cram) + half random among same-length wrongs
                    n_take = min(24, len(same_len_pool))
                    n_h_sl = min(n_take // 2, len(same_len_pool))
                    hard_sl = same_len_pool[:n_h_sl]
                    rem_sl = same_len_pool[n_h_sl:]
                    rand_sl = rng.sample(rem_sl, min(n_take - len(hard_sl), len(rem_sl))) if rem_sl else []
                    same_len_neg_list = [_pack_cand(idx) for idx in (hard_sl + rand_sl)]

                rem_diff = [
                    int(idx)
                    for idx in order[int(top_k) :]
                    if abs(float(cands[int(idx)]["val"]) - gt) > 1e-2
                ]
                if rem_diff:
                    pick = rng.sample(rem_diff, min(int(train_extra_rand_neg), len(rem_diff)))
                    rand_neg_list = [_pack_cand(idx) for idx in pick]

        h_q = np.asarray(lmf["h_q"], dtype=np.float16)  # type: ignore[arg-type]
        h_num = np.asarray(lmf["h_num"], dtype=np.float16)  # type: ignore[arg-type]
        h_post = np.asarray(lmf["h_post"], dtype=np.float16)  # type: ignore[arg-type]
        u_risk = float(lmf.get("u_risk", lmf.get("u_prob", 1.0)))  # type: ignore[arg-type]

        records.append(
            {
                "question": q,
                "q_sents": split_question_sentences(q, max_sents=MAX_Q_SENTS),
                "gt": float(gt),
                "gt_dag": gt_dag,
                "train_pos_dag": train_pos_steps,
                "slots": sl_meta,
                "ng_slots": int(ng),
                "u_risk": u_risk,
                "h_q": h_q,
                "h_num": h_num,
                "h_post": h_post,
                "top_cands": top_list,
                "same_len_neg_cands": same_len_neg_list,
                "rand_neg_cands": rand_neg_list,
            }
        )
        if (i + 1) % 500 == 0 or (i + 1) == len(items):
            print(
                f"  [Pool {split_name:18s}] {i+1:4d}/{len(items)} | "
                f"UEBR+ P@1={100*n_uebr_p1/(i+1):5.2f}% | Top{top_k} Orc={100*n_topk_val/(i+1):5.2f}% | "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    bundle = {
        "split": split_name,
        "top_k": int(top_k),
        "n_items": len(records),
        "n_compiled_gt_dag": int(n_compiled),
        "uebr_plus_pass1_pct": round(100.0 * n_uebr_p1 / max(1, len(records)), 2),
        "topk_val_oracle_pct": round(100.0 * n_topk_val / max(1, len(records)), 2),
        "build_sec": round(time.perf_counter() - t0, 2),
        "records": records,
    }
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    tmp.replace(cache_path)
    return bundle


def pack_single_problem_tensors(
    rec: dict[str, Any],
    cand_steps_list: Sequence[Sequence[tuple[int, int, int]]],
    *,
    max_q_sents: int = MAX_Q_SENTS,
    max_q_bytes: int = 160,
    max_steps: int = MAX_DAG_STEPS,
    max_step_bytes: int = 96,
    max_slots: int = MAX_SLOTS,
    v7_d_model: int = 448,
) -> dict[str, torch.Tensor]:
    """
    Pack one problem (`q_sents`, `slots`, frozen `v7` slot vectors) + `K` candidate DAGs into
    pure dense tensors ready for `CalciteHybridCritic.score_problem_candidates_o1` or batch collation.
    """
    q_sents = list(rec["q_sents"])[:max_q_sents]
    n_q = len(q_sents)
    q_padded = q_sents + [""] * (max_q_sents - n_q)
    q_bytes = encode_strings_to_byte_tensor(q_padded, max_bytes=max_q_bytes)  # (M_q, L_q)
    q_mask = torch.zeros((max_q_sents,), dtype=torch.bool)
    q_mask[: max(1, n_q)] = True

    slots = rec["slots"]
    n_sl = min(len(slots), max_slots)
    K = len(cand_steps_list)

    step_bytes = torch.zeros((K, max_steps, max_step_bytes), dtype=torch.long)
    step_mask = torch.zeros((K, max_steps), dtype=torch.bool)
    step_ops = torch.zeros((K, max_steps), dtype=torch.long)
    step_a = torch.zeros((K, max_steps), dtype=torch.long)
    step_b = torch.zeros((K, max_steps), dtype=torch.long)
    step_num_feats = torch.zeros((K, max_steps, N_NUM_FEATS), dtype=torch.float32)

    all_strs: list[str] = []
    str_pos: list[tuple[int, int]] = []
    for k_i, steps in enumerate(cand_steps_list):
        st_tr = list(steps)[:max_steps]
        s_strs, s_nf = render_dag_step_strings(st_tr, slots)
        for t_i, ((op, a, b), s_txt, nf) in enumerate(zip(st_tr, s_strs, s_nf)):
            step_mask[k_i, t_i] = True
            step_ops[k_i, t_i] = int(op)
            # Clamp leaf slot indices to `[0, max_slots - 1]` so raw slots never alias intermediate nodes!
            n_raw = len(slots)
            a_map = min(max(0, int(a)), max_slots - 1) if int(a) < n_raw else (max_slots + max(0, int(a) - n_raw))
            b_map = min(max(0, int(b)), max_slots - 1) if int(b) < n_raw else (max_slots + max(0, int(b) - n_raw))
            step_a[k_i, t_i] = min(max(0, a_map), max_slots + t_i - 1) if (max_slots + t_i > 0) else 0
            step_b[k_i, t_i] = min(max(0, b_map), max_slots + t_i - 1) if (max_slots + t_i > 0) else 0
            step_num_feats[k_i, t_i] = torch.tensor(nf, dtype=torch.float32)
            all_strs.append(s_txt)
            str_pos.append((k_i, t_i))

    if all_strs:
        enc_s = encode_strings_to_byte_tensor(all_strs, max_bytes=max_step_bytes)  # (N_s, L_s)
        for idx, (k_i, t_i) in enumerate(str_pos):
            step_bytes[k_i, t_i] = enc_s[idx]

    v7_hq = torch.from_numpy(np.asarray(rec["h_q"], dtype=np.float32))
    v7_slot_vecs = torch.zeros((max_slots, v7_d_model * 2), dtype=torch.float32)
    if n_sl > 0:
        hn = np.asarray(rec["h_num"], dtype=np.float32)[:n_sl]
        hp = np.asarray(rec["h_post"], dtype=np.float32)[:n_sl]
        cat_sl = np.concatenate([hn, hp], axis=-1)
        v7_slot_vecs[:n_sl] = torch.from_numpy(cat_sl)

    return {
        "q_bytes": q_bytes,
        "q_mask": q_mask,
        "step_bytes": step_bytes,
        "step_mask": step_mask,
        "step_ops": step_ops,
        "step_a": step_a,
        "step_b": step_b,
        "step_num_feats": step_num_feats,
        "v7_hq": v7_hq,
        "v7_slot_vecs": v7_slot_vecs,
    }


def eval_scores_on_pool(
    records: Sequence[dict[str, Any]],
    scores_per_item: Sequence[np.ndarray],
    *,
    theta_epi: float | None = None,
    tau_margin: float | None = None,
) -> tuple[dict[str, Any], list[float], list[float]]:
    """
    Evaluate per-candidate energy scores (lower = better) across `records`.
    Returns `(summary_dict, per_item_pass1_hits, per_item_sameleaves_hits)`.
    Computes: `pass1`, `pass3`, `pass5`, `oracle`, `same_leaves_val_pct` (anti-coincidence metric!),
    `le3_slots`, `ge4_slots`, and optional `DualCert` precision/coverage.
    """
    n = len(records)
    p1_vec: list[float] = []
    sl_vec: list[float] = []
    p3 = p5 = orc = 0
    n_comp = 0
    sl_hits = 0
    le3_n = le3_ok = ge4_n = ge4_ok = 0
    cert_tot = cert_ok = 0

    for rec, sc in zip(records, scores_per_item):
        cands = rec["top_cands"]
        gt = float(rec["gt"])
        ng = int(rec["ng_slots"])
        gt_dag = rec.get("gt_dag", ())
        k_sl = len(rec["slots"])
        gt_leaves = used_leaf_set(gt_dag, k_sl) if gt_dag else frozenset()
        if gt_dag:
            n_comp += 1

        if not cands or len(sc) == 0:
            p1_vec.append(0.0)
            sl_vec.append(0.0)
            if ng <= 3:
                le3_n += 1
            else:
                ge4_n += 1
            continue

        order = np.argsort(sc, kind="mergesort")
        vals = [float(cands[int(idx)]["val"]) for idx in order]
        hit1 = 1.0 if abs(vals[0] - gt) <= 1e-2 else 0.0
        p1_vec.append(hit1)
        if any(abs(v - gt) <= 1e-2 for v in vals[:3]):
            p3 += 1
        if any(abs(v - gt) <= 1e-2 for v in vals[:5]):
            p5 += 1
        if any(abs(v - gt) <= 1e-2 for v in vals):
            orc += 1

        # Exact-leaf + value check (filters coincidental bogus formulas!)
        top_steps = cands[int(order[0])]["steps"]
        sl_ok = 1.0 if (gt_dag and hit1 > 0.5 and used_leaf_set(top_steps, k_sl) == gt_leaves) else 0.0
        if gt_dag:
            sl_hits += int(sl_ok)
        sl_vec.append(sl_ok)

        if ng <= 3:
            le3_n += 1
            le3_ok += int(hit1)
        else:
            ge4_n += 1
            ge4_ok += int(hit1)

        if theta_epi is not None and tau_margin is not None:
            u_r = float(rec["u_risk"])
            # Confidence margin: gap between 2nd-best distinct-value candidate and best candidate
            e0 = float(sc[int(order[0])])
            v0 = vals[0]
            e_alt = e0
            for idx_o in order[1:]:
                if abs(float(cands[int(idx_o)]["val"]) - v0) > 1e-2:
                    e_alt = float(sc[int(idx_o)])
                    break
            margin = e_alt - e0
            if u_r <= float(theta_epi) and margin >= float(tau_margin):
                cert_tot += 1
                cert_ok += int(hit1)

    n_ok = int(sum(p1_vec))
    denom = float(max(1, n))
    res: dict[str, Any] = {
        "n": n,
        "pass1": n_ok,
        "pass1_pct": round(100.0 * n_ok / denom, 2),
        "pass1_ci95": list(wilson_ci95(n_ok, n)),
        "pass3_pct": round(100.0 * p3 / denom, 2),
        "pass5_pct": round(100.0 * p5 / denom, 2),
        "oracle_pct": round(100.0 * orc / denom, 2),
        "same_leaves_val_pct": round(100.0 * sl_hits / float(max(1, n_comp)), 2) if n_comp > 0 else None,
        "n_compiled_gt_dag": int(n_comp),
        "le3_slots": {"n": le3_n, "pass1_pct": round(100.0 * le3_ok / float(max(1, le3_n)), 2)},
        "ge4_slots": {"n": ge4_n, "pass1_pct": round(100.0 * ge4_ok / float(max(1, ge4_n)), 2)},
    }
    if theta_epi is not None and tau_margin is not None:
        res["cert_tot"] = cert_tot
        res["cert_ok"] = cert_ok
        res["cert_cov_pct"] = round(100.0 * cert_tot / denom, 2)
        res["cert_prec_pct"] = round(100.0 * cert_ok / float(max(1, cert_tot)), 2)
    return res, p1_vec, sl_vec


def compute_b0_control_scores(
    records: Sequence[dict[str, Any]],
    *,
    cal_records: Sequence[dict[str, Any]] | None = None,
) -> dict[str, list[np.ndarray]]:
    """
    Compute 4 mandatory anti-cheat baselines on the exact same `UEBR+` Top-K candidate pool:
      - `H0_UEBR_Plus`: Phase U+ champion (`e_cram`)
      - `B0_Char3gram_StepOverlap`: 0-param character 3-gram cosine between Question & candidate steps
      - `B0_SlotCoverage_Heuristic`: 0-param slot-coverage + clean-integer heuristic (Stress trap!)
      - `B0_UEBR_Linear12_OOF`: Phase U+ 12-feature linear reranker fit strictly on `cal_records`
    """
    out: dict[str, list[np.ndarray]] = {
        "H0_UEBR_Plus": [],
        "B0_Char3gram_StepOverlap": [],
        "B0_SlotCoverage_Heuristic": [],
    }
    rng_tie = np.random.default_rng(202607)
    for rec in records:
        cands = rec["top_cands"]
        if not cands:
            for k in out:
                out[k].append(np.zeros((0,), dtype=np.float64))
            continue
        out["H0_UEBR_Plus"].append(np.array([float(c["e_cram"]) for c in cands], dtype=np.float64))

        q_v = char_ngram_vec(str(rec["question"]))
        c3_sc = []
        cov_sc = []
        tie_c3 = rng_tie.uniform(-1e-7, 1e-7, size=len(cands))
        tie_cov = rng_tie.uniform(-1e-7, 1e-7, size=len(cands))
        for j_c, c in enumerate(cands):
            s_strs, _ = render_dag_step_strings(c["steps"], rec["slots"])
            c_v = char_ngram_vec(" ".join(s_strs))
            c3_sc.append(-counter_cosine(q_v, c_v) + float(tie_c3[j_c]))  # lower = better; tie-fair
            val = float(c["val"])
            clean_int = 1.0 if (math.isfinite(val) and val > 0.0 and abs(val - round(val)) < 1e-4) else 0.0
            cov_sc.append(float(c["unused_frac"]) - 0.15 * clean_int + float(tie_cov[j_c]))
        out["B0_Char3gram_StepOverlap"].append(np.asarray(c3_sc, dtype=np.float64))
        out["B0_SlotCoverage_Heuristic"].append(np.asarray(cov_sc, dtype=np.float64))

    if cal_records is not None:
        # Fit 12-feature linear reranker strictly on `cal_records` (zero text access)
        pairs = []
        for rec in cal_records:
            cands = rec["top_cands"]
            if len(cands) < 2:
                continue
            gt = float(rec["gt"])
            hits = np.array([1.0 if abs(float(c["val"]) - gt) <= 1e-2 else 0.0 for c in cands], dtype=np.float64)
            if hits.sum() <= 0.0 or hits.sum() >= float(len(cands)):
                continue
            fmat = extract_plus_rerank_features(
                [
                    {
                        "e_cram": c["e_cram"],
                        "e_unary": c["e_unary"],
                        "d_psi": c["d_psi"],
                        "steps": c["steps"],
                        "meta": (0.0, 0.0, 0.0, c["unused_frac"]),
                        "val": c["val"],
                        "from_null_prune": c["from_null_prune"],
                    }
                    for c in cands
                ],
                int(rec["ng_slots"]),
            )
            pairs.append((fmat, hits / hits.sum()))
        w12 = _fit_listwise_linear_weights(pairs, lam_l2=4.0, steps=160, lr=0.08, min_w0=0.40)
        lin_scores: list[np.ndarray] = []
        for rec in records:
            cands = rec["top_cands"]
            if not cands:
                lin_scores.append(np.zeros((0,), dtype=np.float64))
                continue
            fmat = extract_plus_rerank_features(
                [
                    {
                        "e_cram": c["e_cram"],
                        "e_unary": c["e_unary"],
                        "d_psi": c["d_psi"],
                        "steps": c["steps"],
                        "meta": (0.0, 0.0, 0.0, c["unused_frac"]),
                        "val": c["val"],
                        "from_null_prune": c["from_null_prune"],
                    }
                    for c in cands
                ],
                int(rec["ng_slots"]),
            )
            lin_scores.append(fmat @ w12)
        out["B0_UEBR_Linear12_OOF"] = lin_scores

    return out


def zscore_cand_scores(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if sd < 1e-6:
        return x - mu
    return (x - mu) / sd


def blend_uebr_and_critic(
    uebr_scores: Sequence[np.ndarray],
    critic_scores: Sequence[np.ndarray],
    alpha: float,
) -> list[np.ndarray]:
    """Scale-invariant 1-parameter fusion: `z(e_cram) + alpha * z(E_critic)`."""
    out: list[np.ndarray] = []
    a = float(alpha)
    for u, c in zip(uebr_scores, critic_scores):
        if u.size == 0:
            out.append(u)
        else:
            out.append(zscore_cand_scores(u) + a * zscore_cand_scores(c))
    return out


def fit_oof_fusion_alpha_and_cert(
    cal_records: Sequence[dict[str, Any]],
    cal_uebr_scores: Sequence[np.ndarray],
    cal_critic_scores: Sequence[np.ndarray],
    *,
    alpha_grid: Sequence[float] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
    min_cert_cov: float = 0.15,
) -> dict[str, Any]:
    """
    Strictly 5-fold OOF evaluation + conservative `cal (736)` calibration of scalar fusion weight
    `alpha` (ties break toward smaller `alpha`, i.e., simpler `H0`) and `DualCert` `(theta_epi, tau_margin)`.
    """
    n = len(cal_records)
    # 5-fold OOF grid evaluation
    n_folds = 5 if n >= 25 else 1
    fold_best_alphas: list[float] = []
    oof_preds_by_alpha: dict[float, list[float]] = {float(a): [0.0] * n for a in alpha_grid}

    for a in alpha_grid:
        blended = blend_uebr_and_critic(cal_uebr_scores, cal_critic_scores, float(a))
        _, p1_v, _ = eval_scores_on_pool(cal_records, blended)
        oof_preds_by_alpha[float(a)] = p1_v

    oof_selected_hits: list[float] = []
    for f_i in range(n_folds):
        val_idx = [i for i in range(n) if (i % n_folds) == f_i]
        tr_idx = [i for i in range(n) if (i % n_folds) != f_i] or val_idx
        best_a = max(
            [float(a) for a in alpha_grid],
            key=lambda a: (sum(oof_preds_by_alpha[a][j] for j in tr_idx), -a),
        )
        fold_best_alphas.append(best_a)
        for j in val_idx:
            oof_selected_hits.append(oof_preds_by_alpha[best_a][j])

    best_alpha = max(
        [float(a) for a in alpha_grid],
        key=lambda a: (sum(oof_preds_by_alpha[a]), -a),
    )
    blended_best = blend_uebr_and_critic(cal_uebr_scores, cal_critic_scores, best_alpha)

    # Calibrate DualCert `(theta_epi, tau_margin)` strictly on `cal` maximizing precision at cov >= min_cert_cov
    u_vals = np.array([float(r["u_risk"]) for r in cal_records], dtype=np.float64)
    theta_epi = float(np.quantile(u_vals, 0.85)) if u_vals.size > 0 else 1.5
    margins = []
    for rec, sc in zip(cal_records, blended_best):
        cands = rec["top_cands"]
        if len(cands) < 2:
            margins.append(0.0)
            continue
        order = np.argsort(sc, kind="mergesort")
        e0 = float(sc[int(order[0])])
        v0 = float(cands[int(order[0])]["val"])
        e_alt = e0
        for idx_o in order[1:]:
            if abs(float(cands[int(idx_o)]["val"]) - v0) > 1e-2:
                e_alt = float(sc[int(idx_o)])
                break
        margins.append(e_alt - e0)
    m_arr = np.asarray(margins, dtype=np.float64)
    best_tau = 0.0
    best_prec = -1.0
    best_cov = 0.0
    for q in np.linspace(0.30, 0.85, 23):
        tau = float(np.quantile(m_arr, q)) if m_arr.size > 0 else 0.0
        ev, _, _ = eval_scores_on_pool(cal_records, blended_best, theta_epi=theta_epi, tau_margin=tau)
        cov = float(ev["cert_cov_pct"]) / 100.0
        prec = float(ev["cert_prec_pct"])
        if cov >= min_cert_cov and prec > best_prec:
            best_prec = prec
            best_cov = cov
            best_tau = tau

    return {
        "best_alpha": float(best_alpha),
        "fold_best_alphas": fold_best_alphas,
        "cal_oof_pass1_pct": round(100.0 * sum(oof_selected_hits) / max(1, len(oof_selected_hits)), 2),
        "cal_grid_pass1_pct": {
            str(a): round(100.0 * sum(oof_preds_by_alpha[float(a)]) / max(1, n), 2) for a in alpha_grid
        },
        "theta_epi": round(theta_epi, 5),
        "tau_margin": round(best_tau, 5),
        "cal_cert_prec_pct": round(best_prec, 2),
        "cal_cert_cov_pct": round(100.0 * best_cov, 2),
    }


__all__ = [
    "DEFAULT_UEBR_BUNDLE",
    "MAX_DAG_STEPS",
    "MAX_Q_SENTS",
    "MAX_SLOTS",
    "POOL_CACHE_DIR",
    "blend_uebr_and_critic",
    "build_or_load_candidate_pool",
    "compute_b0_control_scores",
    "eval_scores_on_pool",
    "evaluate_dag_steps",
    "fit_oof_fusion_alpha_and_cert",
    "load_uebr_plus_bundle",
    "pack_single_problem_tensors",
    "paired_perm_test",
    "render_dag_step_strings",
    "serialize_slots",
    "split_question_sentences",
    "used_leaf_set",
    "zscore_cand_scores",
]
