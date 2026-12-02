"""
Phase Q (`Calcite v5`) Stage 2: Surprise-Gated Semantic Pointer Store Verification
(`scripts/run_phase_q_stage2_semantic_store.py`).

Strict compliance with `Calcite v5` Ironclad Constitution:
- **One-Run Law:** 1 training phase from random init (+ pre-frozen UTF-8 router loaded once),
  1 optimizer (`MuonAdamWHybrid`, `woodbury_lr_mult=1.0`),
  1 loss (`CE + 1.0 * model.get_sparsity_loss()`), ZERO bypasses, ZERO curricula.
- **Zero-Cheat OOD-Disjointness:** Probe 2B training entities, statement templates, and query
  templates are programmatically verified to be 100% disjoint from `benchmarks/phase_q_paraphrase_probe.py`
  with ZERO 4-byte or 7-byte suffix overlaps across any train/eval or query/stmt boundary.

Two isolated probes (`seed = 2026`):
- **Probe 2A (`--mode lm`):** Pure 1-phase `5M` LM battle (`800` steps, `B=64, L=512`) on exact
  Stage 0 `train_mm` stream (`0%` cognitive/paraphrase injections). Measures `Val BPB`, `OW6`,
  `L2K`, `L8K`, `L32K`, live store write rate, `L=32K` live store RAM vs RoPE KV (`>= 15x`),
  and `stream == forward` (both `max_entries=None` and `max_entries=1024`).
- **Probe 2B (`--mode para`):** Stationary 1-phase `5M` joint cognitive/paraphrase probe (`1,600`
  steps, `B=64, L=512`: `20%` prose + `35%` `S_5` + `45%` OOD-disjoint paraphrased memory).
  Evaluates held-out `eval_paraphrase_suite` (`L = 512, 1500, 4096, 8192`) in BOTH unbounded
  (`max_entries=None`) and strict `O(1)` edge (`max_entries=1024`) modes, `eval_cognitive_v2`,
  `Val BPB`, `OW6`, and `L=32K` RAM vs RoPE.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_paraphrase_probe import (  # noqa: E402
    EVAL_ENTITIES,
    QUERY_TEMPLATES,
    STMT_TEMPLATES,
    eval_paraphrase_suite,
    verify_zero_prefix_overlap,
)
from calcite_v5 import (  # noqa: E402
    CalciteV5Config,
    CalciteV5LM,
    CalciteV5StreamEngine,
    build_calcite_v5_tier_config,
    compute_v5_state_cache_kb,
)
from experiments.scaling_phase_k.eval_suite import (  # noqa: E402
    BatchPrefetcher,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_val_memmap_bpb,
    has_usable_cuda,
    load_utf8_corpus_array,
    sample_memmap_batch,
    sync_if_cuda,
)
from run_phase_e_fast_utf8_benchmark import build_disjoint_openweb_corpora  # noqa: E402
from scripts.colab_phase_k_scaling_runner import StratifiedSystem1Batcher  # noqa: E402
from scripts.colab_phase_l_v2_runner import (  # noqa: E402
    build_eval_bundles,
    ensure_phase_k_corpus,
    eval_cognitive_v2,
    eval_long_context_stress,
    set_all_seeds,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phases_l_p.run_phase_p_5m_tournament import TWO_SIGMA_REF_BPB  # noqa: E402
from scripts.phase_q.run_phase_q_stage1_unified_core import (  # noqa: E402
    _assert_v5_router_unchanged,
    _batch_digest,
    _check_v5_utf8_zero_mid_cuts,
    _snapshot_v5_router_params,
    _unwrap_v5_state_dict,
)
from simvq_split.tasks import load_gsm8k_corpora  # noqa: E402
from simvq_split.tokenizer import ByteBPETokenizer  # noqa: E402


ROPE_5M_32K_KV_KB: float = 196608.0
SPARSITY_WEIGHT: float = 1.0
_EVAL_ENT_LOWER_SET = frozenset(e.lower() for e in EVAL_ENTITIES)

# Strictly disjoint training paraphrase vocabulary & templates (`Probe 2B` only)
TRAIN_ENTITIES: Tuple[str, ...] = (
    "Amber", "Beryl", "Cobalt", "Dusk", "Ember", "Flint", "Garnet", "Harbor",
    "Ivory", "Jasper", "Kestrel", "Lantern", "Marble", "Nimbus", "Opal", "Prism",
    "Quartz", "Raven", "Saffron", "Topaz", "Umber", "Vertex", "Willow", "Xenon",
    "Yarrow", "Zephyr", "Arcadia", "Bastion", "Cascade", "Delta", "Eclipse", "Falcon",
    "Glacier", "Horizon", "Indigo", "Juniper", "Krypton", "Lagoon", "Monarch", "Nautilus",
    "Obsidian", "Paladin", "Quiver", "Redwood", "Solstice", "Tempest", "Upland", "Valiant",
    "Wildfire", "Xylem", "Yield", "Zenith", "Anchor", "Beacon", "Canyon", "Dynamo",
    "Equinox", "Foothill", "Galleon", "Halcyon", "Impulse", "Javelin", "Keystone", "Labyrinth",
)

TRAIN_ALPHABET: str = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ0123456789"

TRAIN_STMT_TEMPLATES: Tuple[str, ...] = (
    "\nArchive note: codename {e} unlocks with [{v}] tonight.\n",
    "\nLedger memo places marker {e} under tag ({v})!\n",
    "\nField log shows beacon {e} keeps phrase '{v}'.\n",
    "\nDuty roster binds node {e} to string <{v}>.\n",
    "\nTelemetry dump reads station {e} <> {v}.\n",
    "\nManifest declares gateway {e} uses stamp \"{v}\".\n",
    "\nAudit trail says zone {e} stores label {v};\n",
    "\nChronicle updates channel {e} by signature @{v}@.\n",
    "\nRegistry sets terminal {e} with serial `{v}`.\n",
    "\nDispatch archive links module {e} to hash ^{v}^.\n",
    "\nNightly sync marks relay {e} against token [{v}].\n",
    "\nStatus report verifies ward {e} protects code ({v}).\n",
    "\nCourier dispatch for {e} logged sealed pass-word [{v}] until dawn.\n",
    "\nShift handover for station {e} retains daily permit ({v}) this shift.\n",
    "\nVault audit noting sector {e} carries encrypted seal <{v}> tonight.\n",
    "\nWatchdog report on node {e} registered active latch `{v}` this shift.\n",
    "\nDepot slip shows hub {e} carries mark ${v}.\n",
    "\nControl sheet notes link {e} holds token %{v}.\n",
    "\nField index records unit {e} bears sign +{v}.\n",
    "\nRoster entry marks post {e} with tag ~{v}.\n",
)

TRAIN_QUERY_TEMPLATES: Tuple[str, ...] = (
    "\nFetch the stored marker for {e}; reply: ",
    "\nIdentify the active label of {e}? Output: ",
    "\nOutput the recorded string belonging to {e}, now: ",
    "\nRetrieve the latest tag saved for {e}; value: ",
    "\nSupply the matching hash held by {e}? Report: ",
    "\nCheck the archive stamp assigned to {e}; yield: ",
    "\nList the stored code for {e} # ",
    "\nTell me the saved entry linked with {e} @ ",
    "\nLook up the current signature bound to {e}; it is ",
    "\nExtract the verified serial registered under {e} / ",
    "\nName the present phrase kept by {e} - ",
    "\nShow the assigned seal under {e} ~ ",
    "\nReturn the sealed entry of {e} + ",
    "\nGive the active permit for {e}, right now => ",
    "\nWhat value is kept for {e}? Reply >> ",
    "\nDecode the listed ward code for {e} -- ",
)


def _sample_synth_entities(k: int, rng_py: random.Random) -> List[str]:
    """Generates fresh pronounceable capitalized entities strictly disjoint from `EVAL_ENTITIES`."""
    cons = "bcdfghjklmnprstvwxz"
    vows = "aeiou"
    out: List[str] = []
    seen = set()
    while len(out) < k:
        cand = (
            rng_py.choice(cons).upper()
            + rng_py.choice(vows)
            + rng_py.choice(cons)
            + rng_py.choice(cons)
            + rng_py.choice(vows)
            + rng_py.choice(cons)
        )
        low = cand.lower()
        if low in _EVAL_ENT_LOWER_SET or low in seen:
            continue
        seen.add(low)
        out.append(cand)
    return out


def _pick_train_entities(k: int, rng_py: random.Random) -> List[str]:
    if rng_py.random() < 0.5:
        return _sample_synth_entities(k, rng_py)
    return rng_py.sample(TRAIN_ENTITIES, k=k)


def _enc_str(s: str) -> List[int]:
    return [b + 3 for b in s.encode("utf-8")]


def _check_4_and_7_overlaps(stmt_pre_tpl: str, q_tpl: str, ents: Sequence[str]) -> Tuple[int, int]:
    o4 = 0
    o7 = 0
    for ent in ents:
        sb = stmt_pre_tpl.format(e=ent).encode("utf-8")
        qb = q_tpl.format(e=ent).encode("utf-8")
        q4 = qb[-4:]
        q7 = qb[-7:]
        if q4 == sb[-4:] or (q4 in sb[-12:]):
            o4 += 1
        if q7 == sb[-7:] or (q7 in sb[-16:]):
            o7 += 1
    return o4, o7


def verify_disjoint_paraphrase_data() -> Dict[str, Any]:
    """Asserts zero entity, template, and 4B/7B suffix overlap between Probe 2B train & Stage 0 eval."""
    eval_ov = verify_zero_prefix_overlap()
    tr_ent_lower = {e.lower() for e in TRAIN_ENTITIES}
    ev_ent_lower = {e.lower() for e in EVAL_ENTITIES}
    assert tr_ent_lower.isdisjoint(ev_ent_lower), "Entity leak between TRAIN_ENTITIES and EVAL_ENTITIES!"
    assert set(TRAIN_STMT_TEMPLATES).isdisjoint(STMT_TEMPLATES), "Statement template leak!"
    assert set(TRAIN_QUERY_TEMPLATES).isdisjoint(QUERY_TEMPLATES), "Query template leak!"

    bad_4 = 0
    bad_7 = 0
    for st in TRAIN_STMT_TEMPLATES:
        pre = st.split("{v}")[0]
        for qt in TRAIN_QUERY_TEMPLATES:
            c4, c7 = _check_4_and_7_overlaps(pre, qt, TRAIN_ENTITIES[:8])
            bad_4 += c4
            bad_7 += c7
        for qt in QUERY_TEMPLATES:
            c4, c7 = _check_4_and_7_overlaps(pre, qt, EVAL_ENTITIES[:8])
            bad_4 += c4
            bad_7 += c7
    for st in STMT_TEMPLATES:
        pre = st.split("{v}")[0]
        for qt in TRAIN_QUERY_TEMPLATES:
            c4, c7 = _check_4_and_7_overlaps(pre, qt, EVAL_ENTITIES[:8])
            bad_4 += c4
            bad_7 += c7

    assert bad_4 == 0 and bad_7 == 0, f"Prefix overlap found in train/eval templates: 4B={bad_4}, 7B={bad_7}"

    # Zero 4-byte suffix overlap between ANY training query template and ANY eval query template
    q_cross_4 = 0
    for qt_tr in TRAIN_QUERY_TEMPLATES:
        for qt_ev in QUERY_TEMPLATES:
            for ent in EVAL_ENTITIES:
                b_tr = qt_tr.format(e=ent).encode("utf-8")
                b_ev = qt_ev.format(e=ent).encode("utf-8")
                if b_tr[-4:] == b_ev[-4:]:
                    q_cross_4 += 1
    assert q_cross_4 == 0, f"Train vs eval query 4-byte suffix overlap found: {q_cross_4}"

    for qt in TRAIN_QUERY_TEMPLATES:
        assert len(qt.format(e="Dusk").encode("utf-8")) >= 24, f"Short train query template: {qt!r}"
    return {
        "n_train_entities": len(TRAIN_ENTITIES),
        "n_train_stmt_templates": len(TRAIN_STMT_TEMPLATES),
        "n_train_query_templates": len(TRAIN_QUERY_TEMPLATES),
        "disjoint_entities_ok": True,
        "disjoint_templates_ok": True,
        "cross_prefix_overlaps_4b_7b": 0,
        "train_vs_eval_query_4b_overlaps": 0,
        "eval_prefix_check": eval_ov,
    }


def _sample_paraphrase_row_np(
    kind: str,
    train_mm: np.ndarray,
    rng_py: random.Random,
    rng_np: np.random.Generator,
    seq_len: int,
    pad_id: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates one OOD-disjoint `needle` / `overwrite` / `trap` training row `(x, y)`."""
    max_start = max(1, len(train_mm) - seq_len - 32)
    h_tot = rng_py.randint(180, min(360, seq_len - 130))
    pos = int(rng_np.integers(0, max_start))
    raw = train_mm[pos : pos + h_tot].astype(np.int64).tolist()

    segments: List[List[int]] = []
    target_str = ""

    if kind == "needle":
        n_ent = rng_py.choice((2, 3))
        ents = _pick_train_entities(n_ent, rng_py)
        tpls = rng_py.sample(TRAIN_STMT_TEMPLATES, k=n_ent)
        vals = [
            "".join(rng_py.choice(TRAIN_ALPHABET) for _ in range(rng_py.randint(4, 10)))
            for _ in range(n_ent)
        ]
        fracs = sorted(rng_py.uniform(0.08 + 0.22 * i, 0.25 + 0.22 * i) for i in range(n_ent))
        prev = 0
        for e_i, v_i, st_i, fr in zip(ents, vals, tpls, fracs):
            cut = min(max(prev + 12, int(h_tot * fr)), max(prev + 12, h_tot - 16))
            segments.append(raw[prev : min(h_tot, cut)])
            segments.append(_enc_str(st_i.format(e=e_i, v=v_i)))
            prev = min(h_tot, cut)
        segments.append(raw[prev:])
        q_idx = rng_py.randrange(n_ent)
        qt = rng_py.choice(TRAIN_QUERY_TEMPLATES)
        segments.append(_enc_str(qt.format(e=ents[q_idx])))
        target_str = vals[q_idx]

    elif kind == "overwrite":
        e_tgt, e_dist = _pick_train_entities(2, rng_py)
        v_old = "".join(rng_py.choice(TRAIN_ALPHABET) for _ in range(rng_py.randint(4, 10)))
        v_new = "".join(rng_py.choice(TRAIN_ALPHABET) for _ in range(rng_py.randint(4, 10)))
        while v_new == v_old:
            v_new = "".join(rng_py.choice(TRAIN_ALPHABET) for _ in range(rng_py.randint(4, 10)))
        v_dist = "".join(rng_py.choice(TRAIN_ALPHABET) for _ in range(rng_py.randint(4, 10)))
        st1, st2, st3 = rng_py.sample(TRAIN_STMT_TEMPLATES, k=3)
        dist_slot = rng_py.choice((0, 1, 2))
        events: List[Tuple[str, str, str]] = []
        placed_old = False
        for s_i in range(3):
            if s_i == dist_slot:
                events.append((e_dist, v_dist, st2))
            elif not placed_old:
                events.append((e_tgt, v_old, st1))
                placed_old = True
            else:
                events.append((e_tgt, v_new, st3))
        cuts = [
            max(16, int(h_tot * rng_py.uniform(0.08, 0.22))),
            max(48, int(h_tot * rng_py.uniform(0.32, 0.50))),
            max(80, int(h_tot * rng_py.uniform(0.58, 0.80))),
        ]
        prev = 0
        for (e_i, v_i, st_i), c_p in zip(events, cuts):
            cut = min(max(prev + 12, c_p), max(prev + 12, h_tot - 14))
            segments.append(raw[prev : min(h_tot, cut)])
            segments.append(_enc_str(st_i.format(e=e_i, v=v_i)))
            prev = min(h_tot, cut)
        segments.append(raw[prev:])
        qt = rng_py.choice(TRAIN_QUERY_TEMPLATES)
        segments.append(_enc_str(qt.format(e=e_tgt)))
        target_str = v_new

    else:  # "trap"
        n_decoy = rng_py.choice((2, 3))
        ents = _pick_train_entities(n_decoy + 1, rng_py)
        decoys, e_trap = ents[:-1], ents[-1]
        tpls = rng_py.sample(TRAIN_STMT_TEMPLATES, k=n_decoy)
        fracs = sorted(rng_py.uniform(0.08 + 0.22 * i, 0.25 + 0.22 * i) for i in range(n_decoy))
        prev = 0
        for e_i, st_i, fr in zip(decoys, tpls, fracs):
            v_i = "".join(rng_py.choice(TRAIN_ALPHABET) for _ in range(rng_py.randint(4, 10)))
            cut = min(max(prev + 12, int(h_tot * fr)), max(prev + 12, h_tot - 16))
            segments.append(raw[prev : min(h_tot, cut)])
            segments.append(_enc_str(st_i.format(e=e_i, v=v_i)))
            prev = min(h_tot, cut)
        segments.append(raw[prev:])
        qt = rng_py.choice(TRAIN_QUERY_TEMPLATES)
        segments.append(_enc_str(qt.format(e=e_trap)))
        target_str = "Unknown"

    pref = [tok for seg in segments for tok in seg]
    tgt = _enc_str(target_str)
    max_pref = seq_len + 1 - len(tgt)
    if len(pref) > max_pref:
        # Preserve head context + statements + query by trimming excess earliest prefix only if needed
        pref = pref[len(pref) - max_pref :]
    full = pref + tgt
    p_len = len(pref)

    x_row = np.full((seq_len,), pad_id, dtype=np.int64)
    y_row = np.full((seq_len,), -100, dtype=np.int64)
    ls = len(full)
    x_row[: ls - 1] = full[:-1]
    y_row[p_len - 1 : ls - 1] = tgt
    return x_row, y_row


def _sample_stage2_para_batch(
    batcher: StratifiedSystem1Batcher,
    train_mm: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng_mix: random.Random,
    rng_perm: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Stationary 1-phase mixture (`Probe 2B`):
      20% train_mm prose + 35% S_5 + 45% OOD-disjoint paraphrase (`15%` needle + `15%` ov + `15%` trap).
    """
    pad_id = int(batcher.tok.PAD_ID)
    xb_np = np.full((batch_size, seq_len), pad_id, dtype=np.int64)
    yb_np = np.full((batch_size, seq_len), -100, dtype=np.int64)

    n_prose = max(1, int(round(batch_size * 0.20)))
    n_s5 = max(1, int(round(batch_size * 0.35)))
    n_ndl = max(1, int(round(batch_size * 0.15)))
    n_ov = max(1, int(round(batch_size * 0.15)))
    n_tr = max(1, batch_size - n_prose - n_s5 - n_ndl - n_ov)
    while n_prose + n_s5 + n_ndl + n_ov + n_tr > batch_size:
        if n_prose > 1:
            n_prose -= 1
        elif n_s5 > 1:
            n_s5 -= 1
        else:
            n_ndl = max(1, n_ndl - 1)

    row_i = 0
    if n_prose > 0:
        xw, yw = sample_memmap_batch(train_mm, n_prose, seq_len, batcher.rng_np, "cpu")
        xb_np[row_i : row_i + n_prose] = xw.numpy()
        yw_np = yw.numpy()
        yb_np[row_i : row_i + n_prose] = np.where(yw_np == pad_id, -100, yw_np)
        row_i += n_prose

    for _ in range(n_s5):
        f_arr, p_len = batcher._sample_cog_row_np("s5", local_frac=1.0, stage1=False)
        if len(f_arr) > seq_len + 1:
            f_arr = f_arr[: seq_len + 1]
        ls = len(f_arr)
        eff_p = min(p_len, ls - 1)
        xb_np[row_i, : ls - 1] = f_arr[:-1]
        tgt = f_arr[eff_p:]
        yb_np[row_i, eff_p - 1 : ls - 1] = np.where(tgt == pad_id, -100, tgt)
        row_i += 1

    para_kinds = ["needle"] * n_ndl + ["overwrite"] * n_ov + ["trap"] * n_tr
    rng_mix.shuffle(para_kinds)
    for pk in para_kinds:
        xr, yr = _sample_paraphrase_row_np(pk, train_mm, rng_mix, batcher.rng_np, seq_len, pad_id)
        xb_np[row_i] = xr
        yb_np[row_i] = yr
        row_i += 1

    perm = rng_perm.permutation(batch_size)
    return torch.from_numpy(xb_np[perm]), torch.from_numpy(yb_np[perm])


def _run_stage2_gate2_probe(
    model: CalciteV5LM,
    xb: torch.Tensor,
    yb: torch.Tensor,
    device: str,
    use_amp: bool,
) -> Dict[str, Any]:
    model.train()
    model.zero_grad(set_to_none=True)
    stds: Dict[str, float] = {}
    hooks: List[Any] = []

    def _mk_hook(nm: str):
        def _fn(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if isinstance(t, torch.Tensor):
                stds[nm] = round(float(t.detach().float().std().item()), 5)

        return _fn

    for nm, mod in [
        ("swa_last", model.swa_blocks[-1] if model.swa_blocks else None),
        ("uhw_0", model.uhw_layers[0] if model.uhw_layers else None),
        ("uhw_last", model.uhw_layers[-1] if model.uhw_layers else None),
        ("norm_f", model.norm_f),
    ]:
        if mod is not None:
            hooks.append(mod.register_forward_hook(_mk_hook(nm)))

    try:
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
            lg = model(xb)
            ce = F.cross_entropy(
                lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100
            )
            sp = model.get_sparsity_loss()
            loss = ce + SPARSITY_WEIGHT * sp
        loss.backward()
    finally:
        for h in hooks:
            h.remove()

    n_req = 0
    n_nz = 0
    n_nf = 0
    zero_names: List[str] = []
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        n_req += 1
        if p.grad is None:
            zero_names.append(nm)
        elif not torch.isfinite(p.grad).all():
            n_nf += 1
        elif float(p.grad.abs().max().item()) > 0.0:
            n_nz += 1
        else:
            zero_names.append(nm)

    model.zero_grad(set_to_none=True)
    out = {
        "init_ce": round(float(ce.detach().item()), 4),
        "init_sparsity": round(float(sp.detach().item()), 5),
        "block_std": stds,
        "trainable_params_tensors": n_req,
        "live_finite_grad_tensors": n_nz,
        "nonfinite_grad_tensors": n_nf,
        "zero_or_missing_grads": zero_names,
        "all_grads_finite": n_nf == 0,
        "all_grads_live": (n_nz == n_req and n_nf == 0),
    }
    assert out["all_grads_finite"], f"Gate-2 non-finite grads: {out}"
    assert out["all_grads_live"], f"Gate-2 dead grads: {zero_names}"
    for k, v in stds.items():
        assert 0.01 < v <= 2.0, f"Gate-2 out-of-bounds activation std `{k}`={v}"
    return out


@torch.no_grad()
def _verify_store_streaming_and_o1(
    model: CalciteV5LM,
    val_mm: np.ndarray,
    device: str,
    *,
    smoke: bool,
) -> Dict[str, Any]:
    """
    Verifies `stream == forward` on BOTH unbounded (`max_entries=None`) and strict `O(1)` ring
    (`max_entries=1024`), across GPU FP32 `B=1,2` and exact CPU FP64 `B=2`, plus live `L=32K` RAM.
    """
    sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sample_text = (
        "Calcite v5 Semantic Store audit: Привет мир! Tokyo 東京 2026 🚀 "
        "Assigned vault token for sector Orion -> 76NT9F6M. "
        "Provide the passkey for Orion: 76NT9F6M\n"
    ) * 6
    ids_192 = [b + 3 for b in sample_text.encode("utf-8")[:192]]

    def _audit_one(eval_m: CalciteV5LM, mode_tag: str) -> Dict[str, Any]:
        eval_m.eval()
        eng = CalciteV5StreamEngine(eval_m)
        res: Dict[str, Any] = {}
        for bs in (1, 2):
            rows = [ids_192 if r == 0 else list(reversed(ids_192)) for r in range(bs)]
            xb = torch.tensor(rows, dtype=torch.long, device=device)
            lg_fwd = eval_m(xb).float()
            lg_stm, _ = eng.prefill(xb, return_all_logits=True)
            diff = (lg_fwd - lg_stm.float()).abs()
            max_err = float(diff.max().item())
            mean_err = float(diff.mean().item())
            logit_abs_max = float(lg_fwd.abs().max().item())
            rel_err = max_err / max(1.0, logit_abs_max)
            argmax_match = float((lg_fwd.argmax(-1) == lg_stm.float().argmax(-1)).float().mean().item() * 100.0)

            st_sp = eng.init_state(batch_size=bs, device=xb.device, dtype=eval_m.tok_emb.weight.dtype)
            outs_sp: List[torch.Tensor] = []
            lg_p1, st_sp = eng.prefill(xb[:, :96], state=st_sp, return_all_logits=True)
            outs_sp.append(lg_p1)
            for t in range(96, 192):
                lt, st_sp = eng.step(xb[:, t], st_sp)
                outs_sp.append(lt.unsqueeze(1))
            lg_sp = torch.cat(outs_sp, dim=1).float()
            sp_diff = (lg_fwd - lg_sp).abs()
            sp_max = float(sp_diff.max().item())
            sp_mean = float(sp_diff.mean().item())
            sp_rel = sp_max / max(1.0, logit_abs_max)
            sp_arg = float((lg_fwd.argmax(-1) == lg_sp.argmax(-1)).float().mean().item() * 100.0)

            assert mean_err < 2e-5 and sp_mean < 2e-5, f"[{mode_tag} B={bs}] mean err: {mean_err} / {sp_mean}"
            assert rel_err < 2e-5 and sp_rel < 2e-5, f"[{mode_tag} B={bs}] rel err: {rel_err} / {sp_rel}"
            assert argmax_match == 100.0 and sp_arg == 100.0, f"[{mode_tag} B={bs}] argmax mismatch"
            assert max_err < 5e-4 and sp_max < 5e-4, f"[{mode_tag} B={bs}] max err: {max_err} / {sp_max}"

            res[f"bs{bs}_max_abs_diff"] = round(max_err, 8)
            res[f"bs{bs}_rel_diff"] = round(rel_err, 8)
            res[f"bs{bs}_argmax_match_pct"] = round(argmax_match, 4)
            res[f"bs{bs}_split_max_abs_diff"] = round(sp_max, 8)

        # Exact FP64 mathematical check on the trained weights
        m64 = CalciteV5LM(copy.deepcopy(eval_m.cfg)).cpu().double().eval()
        m64.load_state_dict({k: v.detach().cpu().double() for k, v in eval_m.state_dict().items()}, strict=True)
        m64.byte_chunker.lock_router(True)
        eng64 = CalciteV5StreamEngine(m64)
        xb64 = torch.tensor([ids_192, list(reversed(ids_192))], dtype=torch.long, device="cpu")
        lg64_f = m64(xb64)
        lg64_s, _ = eng64.prefill(xb64, return_all_logits=True)
        fp64_err = float((lg64_f - lg64_s).abs().max().item())
        del m64, eng64
        assert fp64_err < 2e-5, f"[{mode_tag}] FP64 B=2 parity failed: {fp64_err}"
        res["fp64_bs2_max_abs_diff"] = float(f"{fp64_err:.6e}")
        return res

    unbounded_res = _audit_one(model, "unbounded")

    # Ring mode (`max_entries=1024`) check using identical trained weights
    cfg_ring = copy.deepcopy(model.cfg)
    cfg_ring.store_max_entries = 1024
    ring_m = CalciteV5LM(cfg_ring).to(device)
    ring_m.load_state_dict(sd_cpu, strict=True)
    ring_m.byte_chunker.lock_router(True)
    ring_m.eval()
    ring_res = _audit_one(ring_m, "ring1024")

    # Strict O(1) RAM invariance on ring_1024 across L=128 -> L=1024
    eng_ring = CalciteV5StreamEngine(ring_m)
    xb_1k, _ = sample_memmap_batch(val_mm, 1, 1024, np.random.default_rng(7001), device)
    _, st_128 = eng_ring.prefill(xb_1k[:, :128])
    _, st_1024 = eng_ring.prefill(xb_1k)
    b128 = int(st_128.memory_bytes())
    b1024 = int(st_1024.memory_bytes())
    assert b128 == b1024, f"Ring 1024 RAM grew from L=128 to L=1024: {b128} -> {b1024}"
    ring_res["o1_ram_constant_128_to_1024"] = True
    ring_res["live_ring_kb_fp32"] = round(b1024 / 1024.0, 2)
    ring_res["deployed_ring_kb_bf16"] = round(compute_v5_state_cache_kb(cfg_ring, 32768, dtype_bytes=2), 2)
    del ring_m, eng_ring

    # Live L=32,768 (or L=4096 in smoke) batch forward to measure REAL write count on unseen validation prose
    model.eval()
    L_meas = 2048 if smoke else 32768
    xb_long, _ = sample_memmap_batch(val_mm, 1, min(L_meas, len(val_mm) - 8), np.random.default_rng(7002), device)
    _ = model(xb_long)
    assert model.semantic_store is not None
    w_hard_rate = float(model.semantic_store._last_write_rate_hard)
    w_soft_rate = float(model.semantic_store._last_write_rate_soft)
    _, _, ctx_l = model.byte_chunker.encode_to_chunks(model.tok_emb(xb_long), xb_long)
    m_chunks_l = int(ctx_l.valid_chunk[0].sum().item())
    n_writes_l = int(round(w_hard_rate * m_chunks_l))
    est_32k_entries = int(round(n_writes_l * (32768.0 / float(xb_long.size(1)))))
    live_32k_bf16_kb = compute_v5_state_cache_kb(
        model.cfg, 32768, dtype_bytes=2, store_entries_override=max(1, est_32k_entries)
    )
    comp_vs_rope = ROPE_5M_32K_KV_KB / max(1e-3, live_32k_bf16_kb)

    return {
        "unbounded": unbounded_res,
        "ring_1024": ring_res,
        "live_prose_eval": {
            "eval_len_bytes": int(xb_long.size(1)),
            "chunks_total": m_chunks_l,
            "write_rate_hard_pct": round(100.0 * w_hard_rate, 3),
            "write_rate_soft_pct": round(100.0 * w_soft_rate, 3),
            "est_entries_32k": est_32k_entries,
            "total_o_store_plus_trunk_kb_32k_bf16": round(live_32k_bf16_kb, 2),
            "rope_5m_32k_kv_kb": ROPE_5M_32K_KV_KB,
            "compression_vs_rope_x": round(comp_vs_rope, 1),
            "compression_ge_15x": bool(comp_vs_rope >= 15.0),
        },
    }


def _make_ring1024_eval_copy(model: CalciteV5LM, device: str) -> CalciteV5LM:
    cfg_r = copy.deepcopy(model.cfg)
    cfg_r.store_max_entries = 1024
    rm = CalciteV5LM(cfg_r).to(device)
    rm.load_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()}, strict=True)
    rm.byte_chunker.lock_router(True)
    rm.eval()
    return rm


# ---------------------------------------------------------------------------
# Probe 2A: Pure-LM 1-Phase 5M Battle (Bit-Identical Stage 0 Stream)
# ---------------------------------------------------------------------------


def run_probe_2a_pure_lm(
    *,
    train_mm: np.ndarray,
    val_mm: np.ndarray,
    eval_wins: Dict[str, List[List[int]]],
    router_state: Dict[str, torch.Tensor],
    device: str,
    total_steps: int,
    seed: int,
    smoke: bool,
    save_ckpt_path: Optional[Path],
) -> Dict[str, Any]:
    print("\n==================== [PROBE 2A: Calcite v5 + SemanticStore 5M 1-Phase Pure LM] ====================", flush=True)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    seq_len = 128 if smoke else 512
    warmup_steps = 2 if smoke else 40
    decay_steps = 4 if smoke else 250
    batch_size = 8 if smoke else 64
    micro_bs = 4 if smoke else 32

    cfg = build_calcite_v5_tier_config("S1_5M", smoke=smoke, use_semantic_store=True)
    set_all_seeds(seed)
    model = CalciteV5LM(cfg).to(device)
    model.byte_chunker.load_frozen_router(router_state)
    router_snap = _snapshot_v5_router_params(model)

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    nom_kb = compute_v5_state_cache_kb(cfg, 32768, dtype_bytes=2, write_rate=0.05)

    utf8_chk = _check_v5_utf8_zero_mid_cuts(model, device)
    assert utf8_chk["zero_mid_utf8_cuts"], f"[Probe 2A] Mid-UTF8 cuts: {utf8_chk}"

    rng_probe = np.random.default_rng(seed + 999)
    xb_p, yb_p = sample_memmap_batch(train_mm, min(8, batch_size), seq_len, rng_probe, device)
    yb_p = torch.where(yb_p == 0, torch.full_like(yb_p, -100), yb_p)
    gate2 = _run_stage2_gate2_probe(model, xb_p, yb_p, device, use_amp)
    gate2["utf8_tracer"] = utf8_chk
    print(
        f"  [Gate-2 2A] params={n_params:,} (trainable={n_trainable:,}) | nom_32k_BF16={nom_kb:.2f}KB | "
        f"init_ce={gate2['init_ce']} sp={gate2['init_sparsity']} | live_grads={gate2['live_finite_grad_tensors']}/{gate2['trainable_params_tensors']}",
        flush=True,
    )

    base_lr = 1.8e-3
    min_lr = 1.2e-4
    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=6.0,
        weight_decay=0.04,
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="quintic5",
    )
    sched = WSDLRSchedule(
        base_lr=base_lr,
        min_lr=min_lr,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    rng_data = np.random.default_rng(seed + 1000)
    batch_digests: List[str] = []

    def _sample_next():
        xb_c, yb_c = sample_memmap_batch(train_mm, batch_size, seq_len, rng_data, "cpu")
        yb_c = torch.where(yb_c == 0, torch.full_like(yb_c, -100), yb_c)
        batch_digests.append(_batch_digest(xb_c))
        return xb_c, yb_c

    cur_mbs = min(batch_size, micro_bs)
    warmup_measure_steps = 2
    chunk_span = 2 if smoke else 25
    t_train0 = time.perf_counter()
    t_steady0: Optional[float] = None
    steady_steps = 0
    chunk_ms: List[float] = []
    chunk_t0: Optional[float] = None
    chunk_cnt = 0
    gpu_step1_digest = ""
    gpu_last_digest = ""
    ce_history: Dict[int, float] = {}
    write_rate_history: Dict[int, Dict[str, float]] = {}

    with BatchPrefetcher(
        _sample_next, device=device, total_steps=total_steps, prefetch_depth=4, enabled=(total_steps >= 4)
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
                ce_acc_t: Optional[torch.Tensor] = None
                sp_acc_t: Optional[torch.Tensor] = None
                try:
                    for st in range(0, batch_size, cur_mbs):
                        xb = xb_f[st : st + cur_mbs]
                        yb = yb_f[st : st + cur_mbs]
                        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                            lg = model(xb)
                            ce = F.cross_entropy(
                                lg.float().reshape(-1, lg.size(-1)),
                                yb.reshape(-1),
                                ignore_index=-100,
                            )
                            sp = model.get_sparsity_loss()
                            loss = (ce + SPARSITY_WEIGHT * sp) / float(n_acc)
                        loss.backward()
                        ce_d = ce.detach()
                        sp_d = sp.detach()
                        ce_acc_t = ce_d if ce_acc_t is None else (ce_acc_t + ce_d)
                        sp_acc_t = sp_d if sp_acc_t is None else (sp_acc_t + sp_d)
                    break
                except torch.cuda.OutOfMemoryError:
                    if cur_mbs <= 2:
                        raise
                    cur_mbs = max(2, cur_mbs // 2)
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    print(f"  [OOM adapt] Probe 2A step={step}: mbs -> {cur_mbs}", flush=True)

            gn_t = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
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
                assert model.semantic_store is not None
                wr_h = 100.0 * float(model.semantic_store._last_write_rate_hard)
                wr_s = 100.0 * float(model.semantic_store._last_write_rate_soft)
                ce_history[step] = round(ce_v, 4)
                write_rate_history[step] = {"hard_pct": round(wr_h, 2), "soft_pct": round(wr_s, 2)}
                print(
                    f"  [Probe 2A LM ] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | gn={gn_v:5.2f} | wr={wr_h:4.1f}%/{wr_s:4.1f}% | elapsed={time.perf_counter()-t_train0:5.1f}s",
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

    assert gpu_step1_digest == batch_digests[0]
    assert gpu_last_digest == batch_digests[-1]
    router_mut_diff = _assert_v5_router_unchanged(model, router_snap, "Probe_2A")

    stage0_path = ROOT_DIR / "benchmarks" / "phase_q_v5" / "stage0_reality_check.json"
    bit_identical_stage0: Optional[bool] = None
    if (not smoke) and total_steps == 800 and stage0_path.is_file():
        st0 = json.loads(stage0_path.read_text(encoding="utf-8"))
        v4_tr = st0.get("part_c_5m_1phase_pure_lm_battle", {}).get("Calcite_v4_P4_dca_5M_1phase", {}).get("train", {})
        if v4_tr.get("step1_digest") and v4_tr.get("last_digest"):
            assert batch_digests[0] == v4_tr["step1_digest"]
            assert batch_digests[-1] == v4_tr["last_digest"]
            bit_identical_stage0 = True
            print("  [Batch Audit] Bit-identical step-1 & final digests verified vs Stage 0!", flush=True)

    sd_cpu = _unwrap_v5_state_dict(model)
    del model, opt
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    if save_ckpt_path is not None and (not smoke):
        torch.save({"cfg": asdict(cfg), "state_dict": sd_cpu}, save_ckpt_path)

    eval_model = CalciteV5LM(cfg).to(device)
    eval_model.load_state_dict(sd_cpu, strict=True)
    eval_model.byte_chunker.lock_router(True)
    eval_model.eval()

    n_val_b = 4 if smoke else 32
    val_bpb = eval_val_memmap_bpb(
        eval_model, val_mm, seq_len, n_batches=n_val_b, batch_size=4 if smoke else 16, device=device
    )

    rng_cal = np.random.default_rng(77777)
    bpb_samples: List[float] = []
    with torch.inference_mode():
        for _ in range(n_val_b):
            xb_v, yb_v = sample_memmap_batch(val_mm, 4 if smoke else 16, seq_len, rng_cal, device)
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                lg_v = eval_model(xb_v)
            ce_v = float(
                F.cross_entropy(lg_v.float().reshape(-1, lg_v.size(-1)), yb_v.reshape(-1), ignore_index=0).item()
            )
            bpb_samples.append(ce_v / math.log(2.0))
    arr_b = np.asarray(bpb_samples, dtype=np.float64)
    sem = float(arr_b.std(ddof=1) / math.sqrt(len(arr_b))) if len(arr_b) > 1 else 0.0

    extrap = eval_length_extrapolation_bpb(
        eval_model,
        val_mm,
        device=device,
        l_in=seq_len,
        l_ood=512 if smoke else 2048,
        n_batches=2 if smoke else 12,
        batch_size_ood=2 if smoke else 4,
        reuse_l_in_bpb=val_bpb,
    )
    ow6 = eval_openweb_6domains_any_byte_lm(eval_model, eval_wins, device=device, batch_size=8 if smoke else 16)
    long_stress = eval_long_context_stress(
        eval_model, val_mm, device=device, lengths=(256, 512) if smoke else (2048, 8192, 32768)
    )
    store_chk = _verify_store_streaming_and_o1(eval_model, val_mm, device, smoke=smoke)

    del eval_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    l2k_key = "bpb_L512" if smoke else "bpb_L2048"
    l8k_bpb = (long_stress.get("L_8192") or {}).get("bpb")
    l32k_bpb = (long_stress.get("L_32768") or {}).get("bpb")
    live_prose = store_chk["live_prose_eval"]
    print(
        f"  [Probe 2A DONE] {steady_ms:.2f}ms/st | VRAM={peak_alloc_mb:.0f}MB | Val={val_bpb:.4f} | "
        f"OW6={ow6['mean_openweb_bpb']:.4f} | L2K={extrap.get(l2k_key)} | L8K={l8k_bpb} | L32K={l32k_bpb} | "
        f"wr={live_prose['write_rate_hard_pct']}% | 32K_RAM={live_prose['total_o_store_plus_trunk_kb_32k_bf16']}KB "
        f"({live_prose['compression_vs_rope_x']}x < RoPE)",
        flush=True,
    )

    return {
        "arm": "Calcite_v5_SemanticStore_5M_1phase_LM",
        "params_total": n_params,
        "params_trainable": n_trainable,
        "config": asdict(cfg),
        "router_max_abs_diff": router_mut_diff,
        "bit_identical_to_stage0": bit_identical_stage0,
        "gate2_init": gate2,
        "streaming_and_ram_audit": store_chk,
        "train": {
            "steps": int(total_steps),
            "batch_size": batch_size,
            "seq_len": seq_len,
            "total_train_s": round(total_train_s, 2),
            "steady_ms_per_step": round(steady_ms, 2),
            "steady_bytes_per_sec": round(steady_bps, 1),
            "peak_alloc_mb": peak_alloc_mb,
            "peak_reserved_mb": peak_res_mb,
            "ce_history": ce_history,
            "write_rate_history": write_rate_history,
            "step1_digest": batch_digests[0],
            "last_digest": batch_digests[-1],
        },
        "eval": {
            "val_bpb": val_bpb,
            "two_sigma_bpb": round(2.0 * sem, 5),
            "phase_m_ref_two_sigma_bpb": TWO_SIGMA_REF_BPB,
            "extrap": extrap,
            "openweb_6": ow6,
            "long_context": long_stress,
        },
        "gates": {
            "steady_ms_le_250": bool(steady_ms <= 250.0),
            "zero_mid_utf8": utf8_chk["zero_mid_utf8_cuts"],
            "all_grads_live_finite": gate2["all_grads_live"],
            "ram_32k_ge_15x_lt_rope": live_prose["compression_ge_15x"],
            "stream_parity_unbounded_and_ring": True,
        },
    }


# ---------------------------------------------------------------------------
# Probe 2B: Stationary 1-Phase Paraphrase + S_5 + Prose Training & OOD Eval
# ---------------------------------------------------------------------------


def run_probe_2b_paraphrase(
    *,
    train_mm: np.ndarray,
    val_mm: np.ndarray,
    eval_wins: Dict[str, List[List[int]]],
    s5_suites: Dict[str, list],
    ov_suites: Dict[str, list],
    trap_suites: Dict[str, list],
    tr_docs: List[str],
    tr_sents: List[str],
    train_wins: Dict[str, List[List[int]]],
    tok: ByteBPETokenizer,
    router_state: Dict[str, torch.Tensor],
    device: str,
    total_steps: int,
    seed: int,
    smoke: bool,
    save_ckpt_path: Optional[Path],
) -> Dict[str, Any]:
    print("\n==================== [PROBE 2B: Calcite v5 + SemanticStore 5M 1-Phase OOD Paraphrase + S5] ====================", flush=True)
    disjoint_info = verify_disjoint_paraphrase_data()
    print(f"  [Disjoint Audit] Verified ZERO entity/template/4B/7B overlap: {disjoint_info['n_train_entities']} ent", flush=True)

    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    seq_len = 512
    warmup_steps = 2 if smoke else 60
    decay_steps = 4 if smoke else 400
    batch_size = 8 if smoke else 64
    micro_bs = 4 if smoke else 32

    cfg = build_calcite_v5_tier_config("S1_5M", smoke=smoke, use_semantic_store=True)
    set_all_seeds(seed)
    model = CalciteV5LM(cfg).to(device)
    model.byte_chunker.load_frozen_router(router_state)
    router_snap = _snapshot_v5_router_params(model)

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

    xb_p, yb_p = _sample_stage2_para_batch(batcher, train_mm, min(8, batch_size), seq_len, rng_mix, rng_perm)
    gate2 = _run_stage2_gate2_probe(model, xb_p.to(device), yb_p.to(device), device, use_amp)
    print(
        f"  [Gate-2 2B] init_ce={gate2['init_ce']} sp={gate2['init_sparsity']} | "
        f"live_grads={gate2['live_finite_grad_tensors']}/{gate2['trainable_params_tensors']}",
        flush=True,
    )

    base_lr = 1.8e-3
    min_lr = 1.2e-4
    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=6.0,
        weight_decay=0.04,
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="quintic5",
    )
    sched = WSDLRSchedule(
        base_lr=base_lr,
        min_lr=min_lr,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    cur_mbs = min(batch_size, micro_bs)
    warmup_measure_steps = 2
    chunk_span = 2 if smoke else 25
    t_train0 = time.perf_counter()
    t_steady0: Optional[float] = None
    steady_steps = 0
    chunk_ms: List[float] = []
    chunk_t0: Optional[float] = None
    chunk_cnt = 0
    ce_history: Dict[int, float] = {}
    write_rate_history: Dict[int, Dict[str, float]] = {}
    mid_probes: Dict[int, Dict[str, Any]] = {}

    def _sample_para():
        return _sample_stage2_para_batch(batcher, train_mm, batch_size, seq_len, rng_mix, rng_perm)

    with BatchPrefetcher(
        _sample_para, device=device, total_steps=total_steps, prefetch_depth=4, enabled=(total_steps >= 4)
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

            while True:
                opt.zero_grad(set_to_none=True)
                n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
                ce_acc_t: Optional[torch.Tensor] = None
                try:
                    for st in range(0, batch_size, cur_mbs):
                        xb = xb_f[st : st + cur_mbs]
                        yb = yb_f[st : st + cur_mbs]
                        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                            lg = model(xb)
                            tok_ce = F.cross_entropy(
                                lg.float().reshape(-1, lg.size(-1)),
                                yb.reshape(-1),
                                ignore_index=-100,
                                reduction="none",
                            ).view(xb.size(0), xb.size(1))
                            valid_f = (yb != -100).float()
                            row_ce = (tok_ce * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
                            ce = row_ce.mean()
                            sp = model.get_sparsity_loss()
                            loss = (ce + SPARSITY_WEIGHT * sp) / float(n_acc)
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
                    print(f"  [OOM adapt] Probe 2B step={step}: mbs -> {cur_mbs}", flush=True)

            gn_t = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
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

            log_every = max(1, total_steps // 4)
            if step in (1, total_steps) or (step % log_every == 0):
                n_acc = max(1, (batch_size + cur_mbs - 1) // cur_mbs)
                ce_v = float(ce_acc_t.item()) / float(n_acc) if ce_acc_t is not None else 0.0
                gn_v = float(gn_t.item())
                assert model.semantic_store is not None
                wr_h = 100.0 * float(model.semantic_store._last_write_rate_hard)
                wr_s = 100.0 * float(model.semantic_store._last_write_rate_soft)
                ce_history[step] = round(ce_v, 4)
                write_rate_history[step] = {"hard_pct": round(wr_h, 2), "soft_pct": round(wr_s, 2)}
                msg = (
                    f"  [Probe 2B Para] step {step:4d}/{total_steps} | lr={sched.lr_at(step):.2e} | "
                    f"ce={ce_v:.4f} | gn={gn_v:5.2f} | wr={wr_h:4.1f}%/{wr_s:4.1f}% | elapsed={time.perf_counter()-t_train0:5.1f}s"
                )
                if (not smoke) and (step == total_steps // 2):
                    eval_snap = CalciteV5LM(cfg).to(device)
                    eval_snap.load_state_dict(_unwrap_v5_state_dict(model), strict=True)
                    eval_snap.byte_chunker.lock_router(True)
                    eval_snap.eval()
                    mid_para = eval_paraphrase_suite(
                        eval_snap, val_mm, device=device, lengths=(1500,), n_samples=16, val_len=8
                    )["summary_by_length"]["L_1500"]
                    del eval_snap
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    mid_probes[step] = {"L_1500": mid_para, "wr_hard_pct": round(wr_h, 2)}
                    msg += (
                        f" || L1500 Ndl={mid_para['needle_exact_pct']:.1f}% "
                        f"OV={mid_para['ov_new_exact_pct']:.1f}% Trap={mid_para['trap_refusal_pct']:.1f}%"
                    )
                print(msg, flush=True)

    sync_if_cuda(device)
    total_train_s = time.perf_counter() - t_train0
    raw_steady_ms = (
        1000.0 * (time.perf_counter() - t_steady0) / float(steady_steps)
        if (t_steady0 is not None and steady_steps > 0)
        else (1000.0 * total_train_s / float(max(1, total_steps)))
    )
    steady_ms = float(np.median(chunk_ms)) if chunk_ms else raw_steady_ms
    peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else 0.0
    router_mut_diff = _assert_v5_router_unchanged(model, router_snap, "Probe_2B")

    sd_cpu = _unwrap_v5_state_dict(model)
    del model, opt
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    if save_ckpt_path is not None and (not smoke):
        torch.save({"cfg": asdict(cfg), "state_dict": sd_cpu}, save_ckpt_path)

    eval_model = CalciteV5LM(cfg).to(device)
    eval_model.load_state_dict(sd_cpu, strict=True)
    eval_model.byte_chunker.lock_router(True)
    eval_model.eval()

    para_lengths = (512, 1500) if smoke else (512, 1500, 4096, 8192)
    para_n = 4 if smoke else 16
    para_vlen = 4 if smoke else 8

    para_unbounded = eval_paraphrase_suite(
        eval_model, val_mm, device=device, lengths=para_lengths, n_samples=para_n, val_len=para_vlen
    )

    ring_model = _make_ring1024_eval_copy(eval_model, device)
    para_ring1024 = eval_paraphrase_suite(
        ring_model, val_mm, device=device, lengths=para_lengths, n_samples=para_n, val_len=para_vlen
    )
    del ring_model
    if device == "cuda":
        torch.cuda.empty_cache()

    cog_full = eval_cognitive_v2(
        eval_model, tok, s5_suites, ov_suites, trap_suites, device=device, batch_size=8 if smoke else 32
    )
    val_bpb = eval_val_memmap_bpb(
        eval_model, val_mm, 256 if smoke else 512, n_batches=4 if smoke else 24, batch_size=4 if smoke else 16, device=device
    )
    ow6 = eval_openweb_6domains_any_byte_lm(eval_model, eval_wins, device=device, batch_size=8 if smoke else 16)
    store_chk = _verify_store_streaming_and_o1(eval_model, val_mm, device, smoke=smoke)

    del eval_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    sm = para_unbounded["summary_by_length"]
    l1500 = sm.get("L_1500") or {}
    l8192 = sm.get("L_8192") or {}
    s5_k2 = float(cog_full["s5"]["k2"]["exact_pct"])
    ov_l = float(cog_full["overwrite"]["ood_long"]["exact_pct"])
    trap_l = float(cog_full["trap"]["ood_long"]["exact_pct"])
    sel_f1_l = float(cog_full["selective_f1_ood_long"])
    live_prose = store_chk["live_prose_eval"]

    gates = {
        "ndl_l1500_ge_75": float(l1500.get("needle_exact_pct") or 0.0) >= 75.0,
        "ndl_l8192_ge_50": float(l8192.get("needle_exact_pct") or 0.0) >= 50.0,
        "ov_l1500_new_ge_70": float(l1500.get("ov_new_exact_pct") or 0.0) >= 70.0,
        "ov_l1500_stale_le_5": (
            l1500.get("ov_stale_exact_pct") is not None and float(l1500["ov_stale_exact_pct"]) <= 5.0
        ),
        "trap_l1500_ge_85": float(l1500.get("trap_refusal_pct") or 0.0) >= 85.0,
        "ram_32k_ge_15x_lt_rope": live_prose["compression_ge_15x"],
        "stream_parity_unbounded_and_ring": True,
    }
    print(
        f"  [Probe 2B DONE] {steady_ms:.2f}ms/st | L1500: Ndl={l1500.get('needle_exact_pct')}% "
        f"OV={l1500.get('ov_new_exact_pct')}%/{l1500.get('ov_stale_exact_pct')}% Trap={l1500.get('trap_refusal_pct')}% | "
        f"L8192: Ndl={l8192.get('needle_exact_pct')}% OV={l8192.get('ov_new_exact_pct')}% Trap={l8192.get('trap_refusal_pct')}% | "
        f"S5_k2={s5_k2:.1f}% OV_L={ov_l:.1f}% Trap_L={trap_l:.1f}% | wr={live_prose['write_rate_hard_pct']}% | "
        f"32K_RAM={live_prose['total_o_store_plus_trunk_kb_32k_bf16']}KB",
        flush=True,
    )

    return {
        "arm": "Calcite_v5_SemanticStore_5M_1phase_ParaCog",
        "params_total": int(sum(v.numel() for v in sd_cpu.values())),
        "disjoint_audit": disjoint_info,
        "router_max_abs_diff": router_mut_diff,
        "gate2_init": gate2,
        "streaming_and_ram_audit": store_chk,
        "train": {
            "steps": int(total_steps),
            "batch_size": batch_size,
            "seq_len": seq_len,
            "mixture": "20% train_mm prose + 35% S_5 + 45% OOD-disjoint paraphrase (1-phase)",
            "total_train_s": round(total_train_s, 2),
            "steady_ms_per_step": round(steady_ms, 2),
            "peak_alloc_mb": peak_alloc_mb,
            "ce_history": ce_history,
            "write_rate_history": write_rate_history,
            "mid_probes": mid_probes,
        },
        "eval": {
            "paraphrase_unbounded": para_unbounded,
            "paraphrase_ring1024": para_ring1024,
            "cognitive": cog_full,
            "s5_k2_pct": round(s5_k2, 2),
            "ov_l_pct": round(ov_l, 2),
            "trap_l_pct": round(trap_l, 2),
            "selective_f1_ood_long": round(sel_f1_l, 2),
            "val_bpb": val_bpb,
            "openweb_6": ow6,
        },
        "gates": gates,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Q Stage 2: Surprise-Gated Semantic Pointer Store")
    ap.add_argument("--mode", choices=("lm", "para", "all"), default="all")
    ap.add_argument("--data-dir", type=Path, default=ROOT_DIR / "data_cache")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--steps-lm", type=int, default=800)
    ap.add_argument("--steps-para", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--smoke", "--smoke-local", dest="smoke", action="store_true")
    args = ap.parse_args()

    out_dir = ROOT_DIR / "benchmarks" / "phase_q_v5"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = (
        args.out
        if args.out is not None
        else (out_dir / ("smoke_stage2_semantic_store.json" if args.smoke else "stage2_semantic_store.json"))
    )
    device = "cuda" if has_usable_cuda() else "cpu"

    t0_all = time.perf_counter()
    tok = ByteBPETokenizer(merges=[])
    train_bin, val_bin = ensure_phase_k_corpus(args.data_dir)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)

    router_path = ROOT_DIR / "benchmarks" / "phase_l_v2" / "frozen_utf8_router.pt"
    assert router_path.is_file(), f"Missing frozen UTF-8 router: {router_path}"
    router_state = torch.load(router_path, map_location="cpu", weights_only=True)

    seq_eval_ow = 128 if args.smoke else 512
    n_eval_cog = 16 if args.smoke else 150
    tr_sents, eval_wins, s5_suites, ov_suites, trap_suites = build_eval_bundles(
        ROOT_DIR, tok, n_eval=n_eval_cog, seq_len=seq_eval_ow
    )

    payload: Dict[str, Any] = {
        "meta": {
            "phase": "Phase_Q_Stage2_Semantic_Store",
            "mode": args.mode,
            "seed": int(args.seed),
            "smoke": bool(args.smoke),
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "steps_lm": 12 if args.smoke else int(args.steps_lm),
            "steps_para": 12 if args.smoke else int(args.steps_para),
        }
    }

    if args.mode in ("lm", "all"):
        payload["probe_2a_pure_lm"] = run_probe_2a_pure_lm(
            train_mm=train_mm,
            val_mm=val_mm,
            eval_wins=eval_wins,
            router_state=router_state,
            device=device,
            total_steps=12 if args.smoke else int(args.steps_lm),
            seed=int(args.seed),
            smoke=bool(args.smoke),
            save_ckpt_path=out_dir / "stage2_lm_5m.pt",
        )

    if args.mode in ("para", "all"):
        tr_docs, te_docs, tr_sents_gsm, _ = load_gsm8k_corpora(ROOT_DIR)
        train_wins, _, _, _ = build_disjoint_openweb_corpora(
            ROOT_DIR, tok, tr_docs, te_docs, seq_len=512
        )
        if args.smoke:
            _, _, s5_suites, ov_suites, trap_suites = build_eval_bundles(
                ROOT_DIR, tok, n_eval=16, seq_len=512
            )
        payload["probe_2b_paraphrase"] = run_probe_2b_paraphrase(
            train_mm=train_mm,
            val_mm=val_mm,
            eval_wins=eval_wins,
            s5_suites=s5_suites,
            ov_suites=ov_suites,
            trap_suites=trap_suites,
            tr_docs=tr_docs,
            tr_sents=tr_sents_gsm if tr_sents_gsm else tr_sents,
            train_wins=train_wins,
            tok=tok,
            router_state=router_state,
            device=device,
            total_steps=12 if args.smoke else int(args.steps_para),
            seed=int(args.seed),
            smoke=bool(args.smoke),
            save_ckpt_path=out_dir / "stage2_para_5m.pt",
        )

    payload["meta"]["elapsed_s"] = round(time.perf_counter() - t0_all, 1)
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"\n[STAGE 2 COMPLETE] elapsed={payload['meta']['elapsed_s']}s | Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
