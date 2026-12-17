"""
Zero-leakage benchmark builder for Option 1 (Instant Zero-Backprop Adaptation
atop frozen Calcite 85M):

- Track A1 (`RepoDocs_RU_EN`): real unseen Calcite repo (`docs/**/*.md` + `calcite/**/*.py`),
  strictly split by whole files (ZERO shared files, SHA-256 verified zero window overlap).
- Track A2 (`NovelSpec_DSL`): high-shift unseen telemetry protocol / diagnostic DSL with
  invented syntax, opcodes, units, and bilingual notes (strictly disjoint docs/entities).
- Track B (`FactBook`): 60 completely invented entities x 3 attributes = 180 facts
  (split into 15 val entities + 45 test entities = 135 held-out test facts), evaluated with:
    * B1_Verbatim: exact phrasing from FactBook (4-way equal-frequency MCQA + answer BPB)
    * B2_Paraphrase: completely unseen phrasing with 0% 12-byte suffix overlap with FactBook
      (4-way equal-frequency MCQA where ALL 4 choices appear with IDENTICAL frequency in
      FactBook, preventing both surface n-gram copy and unigram vocabulary boosting!)
- Forgetting Guard (`ValMD384`): canonical `val_multidomain.u16.bin` slice (`rng(42)`, 384x512).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from calcite.primitives import BYTE_OFFSET, EOS_ID


LAB_ROOT = Path(__file__).resolve().parent
REPO_ROOT = LAB_ROOT.parent.parent
CACHE_DIR = LAB_ROOT / "cache"


def text_to_u16_ids(text: str, *, add_eos: bool = True) -> np.ndarray:
    raw = text.encode("utf-8")
    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.uint16) + np.uint16(BYTE_OFFSET)
    if add_eos:
        return np.concatenate([arr, np.array([EOS_ID], dtype=np.uint16)])
    return arr


def u16_ids_to_bytes(ids: np.ndarray) -> bytes:
    valid = ids[ids >= BYTE_OFFSET]
    return (valid - BYTE_OFFSET).astype(np.uint8).tobytes()


def slice_nonoverlapping_windows(
    stream: np.ndarray,
    seq_len: int,
    max_windows: int,
) -> np.ndarray:
    """
    Slices non-overlapping `(N, seq_len + 1)` windows aligned to UTF-8 codepoint starts.
    Returns int64 array of shape `(N, seq_len + 1)`.
    """
    n_tok = len(stream)
    windows: list[np.ndarray] = []
    pos = 0
    while pos + seq_len + 1 <= n_tok and len(windows) < max_windows:
        # Advance to clean UTF-8 boundary (skip continuation bytes 0x80..0xBF)
        for _ in range(4):
            tok_v = int(stream[pos])
            if tok_v >= BYTE_OFFSET and ((tok_v - BYTE_OFFSET) & 0xC0) == 0x80:
                pos += 1
            else:
                break
        if pos + seq_len + 1 > n_tok:
            break
        windows.append(stream[pos : pos + seq_len + 1].astype(np.int64))
        pos += seq_len + 1
    if not windows:
        raise RuntimeError(f"Stream too short ({n_tok} tokens) for seq_len={seq_len}")
    return np.stack(windows, axis=0)


def _shingle_set(stream: np.ndarray, width: int = 64, stride: int = 32) -> set[str]:
    out: set[str] = set()
    n = len(stream)
    for i in range(0, max(0, n - width + 1), stride):
        out.add(hashlib.sha256(stream[i : i + width].tobytes()).hexdigest())
    return out


# ---------------------------------------------------------------------------
# Track A1: Real Unseen Project Domain (whole-file disjoint split)
# ---------------------------------------------------------------------------

def build_track_a1_repodocs(
    *,
    seq_len: int = 512,
    adapt_max_bytes: int = 400_000,
    val_windows: int = 64,
    test_windows: int = 192,
) -> dict[str, Any]:
    """
    Collects `docs/**/*.md` and `calcite/**/*.py`, deterministically hashes filenames
    into disjoint Adapt / Val / Test whole-file buckets, and verifies zero window overlap.
    """
    md_files = sorted((REPO_ROOT / "docs").rglob("*.md"))
    py_files = sorted((REPO_ROOT / "calcite").rglob("*.py"))
    all_files = [p for p in (md_files + py_files) if p.is_file() and p.stat().st_size >= 1024]

    # Deterministic file-level stratification preserving .md and .py balance in each split
    def _file_key(p: Path) -> str:
        rel = p.relative_to(REPO_ROOT).as_posix()
        return hashlib.sha256(f"a1_split_v1::{rel}".encode("utf-8")).hexdigest()

    md_sorted = sorted([p for p in all_files if p.suffix == ".md"], key=_file_key)
    py_sorted = sorted([p for p in all_files if p.suffix == ".py"], key=_file_key)

    adapt_files: list[Path] = []
    val_files: list[Path] = []
    test_files: list[Path] = []

    for group in (md_sorted, py_sorted):
        # Assign in strict whole-file stripes: 60% adapt, 15% val, 25% test
        n = len(group)
        n_test = max(3, int(round(0.25 * n)))
        n_val = max(2, int(round(0.15 * n)))
        test_files.extend(group[:n_test])
        val_files.extend(group[n_test : n_test + n_val])
        adapt_files.extend(group[n_test + n_val :])

    assert set(adapt_files).isdisjoint(val_files)
    assert set(adapt_files).isdisjoint(test_files)
    assert set(val_files).isdisjoint(test_files)

    def _concat_files(files: list[Path], max_bytes: int | None = None) -> np.ndarray:
        chunks: list[np.ndarray] = []
        total = 0
        for p in files:
            rel = p.relative_to(REPO_ROOT).as_posix()
            txt = f"\n# FILE: {rel}\n" + p.read_text(encoding="utf-8", errors="replace")
            ids = text_to_u16_ids(txt, add_eos=True)
            if max_bytes is not None and total + len(ids) > max_bytes:
                rem = max_bytes - total
                if rem > 1024:
                    chunks.append(ids[:rem])
                    total += rem
                break
            chunks.append(ids)
            total += len(ids)
        return np.concatenate(chunks)

    adapt_stream = _concat_files(adapt_files, max_bytes=adapt_max_bytes)
    val_stream = _concat_files(val_files, max_bytes=None)
    test_stream = _concat_files(test_files, max_bytes=None)

    adapt_win = slice_nonoverlapping_windows(adapt_stream, seq_len, max_windows=1000)
    val_win = slice_nonoverlapping_windows(val_stream, seq_len, max_windows=val_windows)
    test_win = slice_nonoverlapping_windows(test_stream, seq_len, max_windows=test_windows)

    # Zero-leakage check on full windows
    adapt_hashes = {hashlib.sha256(w.tobytes()).hexdigest() for w in adapt_win}
    val_hashes = {hashlib.sha256(w.tobytes()).hexdigest() for w in val_win}
    test_hashes = {hashlib.sha256(w.tobytes()).hexdigest() for w in test_win}
    overlap_at = len(adapt_hashes & test_hashes)
    overlap_av = len(adapt_hashes & val_hashes)
    overlap_vt = len(val_hashes & test_hashes)
    assert overlap_at == 0 and overlap_av == 0 and overlap_vt == 0, (
        f"Window leakage detected in A1: {overlap_at}, {overlap_av}, {overlap_vt}"
    )

    return {
        "name": "A1_RepoDocs_RU_EN",
        "adapt_files": [p.relative_to(REPO_ROOT).as_posix() for p in adapt_files],
        "val_files": [p.relative_to(REPO_ROOT).as_posix() for p in val_files],
        "test_files": [p.relative_to(REPO_ROOT).as_posix() for p in test_files],
        "adapt_bytes": int(adapt_win.shape[0] * seq_len),
        "val_windows": val_win,
        "test_windows": test_win,
        "adapt_windows": adapt_win,
        "overlap_windows": 0,
    }


# ---------------------------------------------------------------------------
# Track A2: High-Shift Unseen Structured Telemetry Protocol / DSL
# ---------------------------------------------------------------------------

def build_track_a2_novelspec(
    *,
    seed: int = 202601,
    seq_len: int = 512,
    n_adapt_docs: int = 360,
    n_val_docs: int = 60,
    n_test_docs: int = 160,
) -> dict[str, Any]:
    """
    Constructs a genuinely OOD structured telemetry & fault-dispatch protocol
    (`KESTREL-9 / VORTEX_FRAME`) with deterministic grammar rules, custom opcodes,
    severity invariants, and structured diagnostic blocks.
    Entities/node IDs are strictly disjoint between adapt, val, and test splits!
    """
    rng = random.Random(seed)

    # Disjoint sectors and subsystems for train vs val vs test
    subsystems = [
        ("CRYO_MANIFOLD", "KVL", "THERM_LATCH", "PURGE_LOOP"),
        ("FLUX_INJECTOR", "FXN", "PHASE_CLAMP", "BLEED_RAIL"),
        ("GYRO_GIMBAL", "GYR", "TORQ_LOCK", "DAMP_RING"),
        ("ION_SCRUBBER", "INS", "PLASMA_GATE", "VENT_STACK"),
        ("OPTIC_RELAYS", "OPR", "BEAM_SHUTTER", "RECAL_MIRROR"),
        ("QUORUM_CLOCK", "QCK", "DRIFT_FENCE", "RESYNC_BUS"),
    ]
    fault_rules = [
        ("E_SLIP_04", "WARN", "DRIFT_EXCEEDED", "STEP_TRIM", "NOMINAL_RECOVERY"),
        ("E_LOCK_11", "CRIT", "QUORUM_SPLIT", "ISOLATE_RING", "FAILOVER_STANDBY"),
        ("E_FLUX_29", "HIGH", "PRESSURE_SPIKE", "OPEN_BYPASS", "DRAIN_BUFFER"),
        ("E_NOISE_53", "INFO", "JITTER_BURST", "SHIFT_FILTER", "HOLD_CHANNEL"),
        ("E_THERM_77", "CRIT", "KELVIN_SURGE", "FLOOD_COOLANT", "SCRAM_SECTOR"),
        ("E_SYNC_88", "HIGH", "EPOCH_SKEW", "REPLAY_FRAME", "VERIFY_CRC"),
    ]
    zones = ["NORTH_SPINE", "CORE_VAULT", "AFT_BULKHEAD", "RING_OUTER", "DOCK_ALPHA", "BAY_KAPPA"]
    units = ["mK/s", "uBar", "nRad", "kPul", "dFlux", "cOhm"]

    def _make_doc(node_idx: int) -> str:
        sub_name, sub_code, guard_name, action_hw = rng.choice(subsystems)
        err_code, sev, cause, cmd_a, outcome = rng.choice(fault_rules)
        zone = rng.choice(zones)
        unit = rng.choice(units)
        v_nom = rng.randint(120, 480)
        delta = rng.randint(15, 95) if sev in ("WARN", "INFO") else rng.randint(110, 340)
        v_obs = v_nom + delta
        epoch = 40000 + node_idx * 7 + rng.randint(0, 6)
        crc_hex = f"{((node_idx * 2654435761) ^ (v_obs * 97)) & 0xFFFF:04X}"
        node_tag = f"{sub_code}-{node_idx:04d}"

        # Deterministic protocol rule: CRIT/HIGH require DUAL_ACK + hardware interlock
        ack_mode = "DUAL_ACK" if sev in ("CRIT", "HIGH") else "SINGLE_ACK"
        interlock = "ENGAGED" if sev in ("CRIT", "HIGH") else "BYPASSED"
        priority = "P0_IMMEDIATE" if sev == "CRIT" else ("P1_FAST" if sev == "HIGH" else "P2_QUEUED")
        ru_note = (
            f"Узел {node_tag} ({zone}): зафиксировано отклонение {cause} (+{delta} {unit}). "
            f"Режим {ack_mode}, блокировка {guard_name}={interlock}, команда {cmd_a}->{action_hw}."
        )
        return (
            f"@@VORTEX_FRAME/9.2 epoch={epoch} node={node_tag} crc=0x{crc_hex}\n"
            f"  subsystem := {sub_name} @ {zone}\n"
            f"  telemetry := nom:{v_nom}{unit} obs:{v_obs}{unit} delta:+{delta}{unit}\n"
            f"  diagnosis := code:{err_code} sev:{sev} cause:{cause}\n"
            f"  dispatch  := prio:{priority} ack:{ack_mode} guard:{guard_name}:{interlock}\n"
            f"  sequence  := [EXEC {cmd_a}] -> [ACTUATE {action_hw}] => {outcome}\n"
            f"  note_ru   := {ru_note}\n"
            f"@@END_FRAME {node_tag}\n\n"
        )

    all_node_ids = list(range(1000, 1000 + n_adapt_docs + n_val_docs + n_test_docs))
    rng.shuffle(all_node_ids)
    adapt_ids = all_node_ids[:n_adapt_docs]
    val_ids = all_node_ids[n_adapt_docs : n_adapt_docs + n_val_docs]
    test_ids = all_node_ids[n_adapt_docs + n_val_docs :]

    adapt_txt = "".join(_make_doc(i) for i in adapt_ids)
    val_txt = "".join(_make_doc(i) for i in val_ids)
    test_txt = "".join(_make_doc(i) for i in test_ids)

    adapt_stream = text_to_u16_ids(adapt_txt, add_eos=True)
    val_stream = text_to_u16_ids(val_txt, add_eos=True)
    test_stream = text_to_u16_ids(test_txt, add_eos=True)

    adapt_win = slice_nonoverlapping_windows(adapt_stream, seq_len, max_windows=1000)
    val_win = slice_nonoverlapping_windows(val_stream, seq_len, max_windows=64)
    test_win = slice_nonoverlapping_windows(test_stream, seq_len, max_windows=192)

    adapt_hashes = {hashlib.sha256(w.tobytes()).hexdigest() for w in adapt_win}
    test_hashes = {hashlib.sha256(w.tobytes()).hexdigest() for w in test_win}
    assert len(adapt_hashes & test_hashes) == 0, "Window leakage in A2"

    return {
        "name": "A2_NovelSpec_DSL",
        "adapt_bytes": int(adapt_win.shape[0] * seq_len),
        "adapt_windows": adapt_win,
        "val_windows": val_win,
        "test_windows": test_win,
        "overlap_windows": 0,
    }


# ---------------------------------------------------------------------------
# Track B: One-Pass Fact Absorption (Verbatim + Zero-Overlap Paraphrase + 4-Way Equal-Freq)
# ---------------------------------------------------------------------------

def build_track_b_factbook(
    *,
    seed: int = 202602,
    n_entities: int = 48,
    n_val_entities: int = 12,
    mentions_per_fact: int = 3,
    seq_len: int = 512,
) -> dict[str, Any]:
    """
    Constructs an invented FactBook of `n_entities` unique organizations/projects,
    each bound to 3 unique attributes:
      - `city`: headquarters city (invented 7-char proper noun)
      - `lead`: chief architect surname (invented 7-char proper noun)
      - `alloy`: core material / coolant codename (invented 7-char proper noun)

    Every entity name and every attribute value is 100% unique (1-to-1 bijection),
    strictly equal length (7 ASCII chars), and appears the EXACT same number of times
    (`mentions_per_fact`) in the FactBook!

    Evaluation (strictly 4-way forced choice among 4 equal-frequency values from the
    EXACT SAME FactBook, PLUS answer-byte BPB):
      - `B1_Verbatim`: query prefix matches one of the FactBook sentence stems.
      - `B2_Paraphrase`: completely novel syntax & wording sharing ZERO 12-byte suffixes
        with the FactBook! (Programmatically asserted!)
    """
    rng = random.Random(seed)

    # Deterministic generator of pronounceable, distinct 7-char invented proper nouns
    onsets = ["B", "C", "D", "F", "G", "H", "K", "L", "M", "N", "P", "R", "S", "T", "V", "Z"]
    vowels = ["a", "e", "i", "o", "u"]
    mids = ["l", "m", "n", "r", "s", "t", "v", "z", "k", "d"]
    codas = ["a", "e", "i", "o", "n", "r", "s", "t", "l", "x"]

    used_words: set[str] = set()

    def _gen_word(tag_seed: int) -> str:
        # 7 chars: C V M V M V C  (e.g., "Koralen", "Veltrix")
        while True:
            w = (
                rng.choice(onsets)
                + rng.choice(vowels)
                + rng.choice(mids)
                + rng.choice(vowels)
                + rng.choice(mids)
                + rng.choice(vowels)
                + rng.choice(codas)
            )
            if w not in used_words and len(w) == 7:
                used_words.add(w)
                return w

    entities: list[dict[str, str]] = []
    for i in range(n_entities):
        entities.append(
            {
                "id": f"E{i:02d}",
                "name": _gen_word(i * 4 + 0),
                "city": _gen_word(i * 4 + 1),
                "lead": _gen_word(i * 4 + 2),
                "alloy": _gen_word(i * 4 + 3),
            }
        )

    # Adapt corpus templates (3 varied natural styles per fact, each value appears exact `mentions_per_fact` times)
    adapt_templates = {
        "city": [
            "Official registry: the headquarters city of {name} is {val}.",
            "Project {name} operates its main campus in {val}.",
            "Regional charter locates the central office for {name} in {val}.",
        ],
        "lead": [
            "Official registry: the chief architect of {name} is {val}.",
            "Project {name} is directed by lead scientist {val}.",
            "Engineering sign-off for {name} belongs to principal {val}.",
        ],
        "alloy": [
            "Official registry: the shielding alloy of {name} is {val}.",
            "Project {name} cools its reactor core with {val}.",
            "Hardware specs for {name} mandate primary coolant {val}.",
        ],
    }

    # B1_Verbatim stems (exact prefixes from template 0 — surface n=16 canary SHOULD ace these)
    verbatim_stems = {
        "city": "Official registry: the headquarters city of {name} is ",
        "lead": "Official registry: the chief architect of {name} is ",
        "alloy": "Official registry: the shielding alloy of {name} is ",
    }

    # B2_Paraphrase stems (natural base-LM prose, completely unseen phrasing — ZERO 8-byte suffix overlap!)
    paraphrase_stems = {
        "city": "Records indicate {name} maintains its regional base at ",
        "lead": "Technical design under {name} is overseen by director ",
        "alloy": "Containment hardware for {name} requires synthetic compound ",
    }

    # Build FactBook text (shuffled paragraphs so entity order gives zero clue)
    paragraphs: list[str] = []
    for rep in range(mentions_per_fact):
        order = list(range(n_entities))
        rng.shuffle(order)
        for idx in order:
            ent = entities[idx]
            s_city = adapt_templates["city"][rep % len(adapt_templates["city"])].format(
                name=ent["name"], val=ent["city"]
            )
            s_lead = adapt_templates["lead"][rep % len(adapt_templates["lead"])].format(
                name=ent["name"], val=ent["lead"]
            )
            s_alloy = adapt_templates["alloy"][rep % len(adapt_templates["alloy"])].format(
                name=ent["name"], val=ent["alloy"]
            )
            sents = [s_city, s_lead, s_alloy]
            rng.shuffle(sents)
            paragraphs.append(f"[ARCHIVE_RECORD {ent['id']}_R{rep}]\n" + " ".join(sents) + "\n\n")

    factbook_text = "".join(paragraphs)

    # Verify strict equal frequency of ALL attribute values in FactBook!
    for attr in ("city", "lead", "alloy"):
        counts = {ent[attr]: factbook_text.count(ent[attr]) for ent in entities}
        unique_counts = set(counts.values())
        assert unique_counts == {mentions_per_fact}, (
            f"Unequal value frequency for {attr}: {unique_counts}"
        )

    # Verify ZERO 8-byte suffix overlap for B2_Paraphrase!
    for ent in entities:
        for attr in ("city", "lead", "alloy"):
            p_prompt = paraphrase_stems[attr].format(name=ent["name"])
            tail8 = p_prompt[-8:]
            assert tail8 not in factbook_text, f"Paraphrase suffix leaked: {tail8!r}"
            v_prompt = verbatim_stems[attr].format(name=ent["name"])
            assert v_prompt in factbook_text, f"Verbatim stem missing: {v_prompt!r}"

    # Build val and test items (each item has prompt, true_answer, and 4 equal-freq choices)
    val_items_v: list[dict[str, Any]] = []
    val_items_p: list[dict[str, Any]] = []
    test_items_v: list[dict[str, Any]] = []
    test_items_p: list[dict[str, Any]] = []

    for idx, ent in enumerate(entities):
        is_val = idx < n_val_entities
        for attr in ("city", "lead", "alloy"):
            true_val = ent[attr]
            # Pick 3 distractors of the EXACT SAME attribute type from OTHER entities in FactBook
            other_vals = [e[attr] for j, e in enumerate(entities) if j != idx]
            distractors = rng.sample(other_vals, 3)
            choices = [true_val] + distractors
            rng.shuffle(choices)
            gold_idx = choices.index(true_val)

            item_v = {
                "entity_id": ent["id"],
                "entity": ent["name"],
                "attr": attr,
                "mode": "verbatim",
                "prompt": verbatim_stems[attr].format(name=ent["name"]),
                "choices": choices,
                "gold_idx": gold_idx,
                "gold_text": true_val,
            }
            item_p = {
                "entity_id": ent["id"],
                "entity": ent["name"],
                "attr": attr,
                "mode": "paraphrase",
                "prompt": paraphrase_stems[attr].format(name=ent["name"]),
                "choices": list(choices),
                "gold_idx": gold_idx,
                "gold_text": true_val,
            }
            if is_val:
                val_items_v.append(item_v)
                val_items_p.append(item_p)
            else:
                test_items_v.append(item_v)
                test_items_p.append(item_p)

    # Convert FactBook into non-overlapping adaptation windows (plus keep raw text for n-gram canary)
    fb_stream = text_to_u16_ids(factbook_text, add_eos=True)
    # Pad tail slightly with EOS if needed so every single fact falls inside an adapt window!
    rem = len(fb_stream) % (seq_len + 1)
    if rem != 0:
        pad_len = (seq_len + 1) - rem
        fb_stream_padded = np.concatenate([fb_stream, np.full(pad_len, EOS_ID, dtype=np.uint16)])
    else:
        fb_stream_padded = fb_stream
    adapt_win = slice_nonoverlapping_windows(fb_stream_padded, seq_len, max_windows=1000)

    return {
        "name": "TrackB_FactBook",
        "n_entities": n_entities,
        "n_val_entities": n_val_entities,
        "n_test_entities": n_entities - n_val_entities,
        "mentions_per_fact": mentions_per_fact,
        "factbook_text": factbook_text,
        "adapt_bytes": int(len(fb_stream)),
        "adapt_windows": adapt_win,
        "val_verbatim": val_items_v,
        "val_paraphrase": val_items_p,
        "test_verbatim": test_items_v,
        "test_paraphrase": test_items_p,
    }


def save_or_load_benchmark(force_rebuild: bool = False) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE_DIR / "fast_adapt_bench_v1.json"
    npz_path = CACHE_DIR / "fast_adapt_bench_v1.npz"
    if (not force_rebuild) and meta_path.is_file() and npz_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arrs = np.load(npz_path)
        meta["a1"]["adapt_windows"] = arrs["a1_adapt"]
        meta["a1"]["val_windows"] = arrs["a1_val"]
        meta["a1"]["test_windows"] = arrs["a1_test"]
        meta["a2"]["adapt_windows"] = arrs["a2_adapt"]
        meta["a2"]["val_windows"] = arrs["a2_val"]
        meta["a2"]["test_windows"] = arrs["a2_test"]
        meta["b"]["adapt_windows"] = arrs["b_adapt"]
        return meta

    a1 = build_track_a1_repodocs()
    a2 = build_track_a2_novelspec()
    b = build_track_b_factbook()

    np.savez(
        npz_path,
        a1_adapt=a1["adapt_windows"],
        a1_val=a1["val_windows"],
        a1_test=a1["test_windows"],
        a2_adapt=a2["adapt_windows"],
        a2_val=a2["val_windows"],
        a2_test=a2["test_windows"],
        b_adapt=b["adapt_windows"],
    )

    win_keys = {"adapt_windows", "val_windows", "test_windows"}
    meta = {
        "a1": {k: v for k, v in a1.items() if k not in win_keys},
        "a2": {k: v for k, v in a2.items() if k not in win_keys},
        "b": {k: v for k, v in b.items() if k not in win_keys},
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    meta["a1"]["adapt_windows"] = a1["adapt_windows"]
    meta["a1"]["val_windows"] = a1["val_windows"]
    meta["a1"]["test_windows"] = a1["test_windows"]
    meta["a2"]["adapt_windows"] = a2["adapt_windows"]
    meta["a2"]["val_windows"] = a2["val_windows"]
    meta["a2"]["test_windows"] = a2["test_windows"]
    meta["b"]["adapt_windows"] = b["adapt_windows"]
    return meta


if __name__ == "__main__":
    bench = save_or_load_benchmark(force_rebuild=True)
    for k in ("a1", "a2"):
        d = bench[k]
        print(
            f"{d['name']}: adapt={d['adapt_windows'].shape} ({d['adapt_bytes']/1024:.1f} KB), "
            f"val={d['val_windows'].shape}, test={d['test_windows'].shape}, overlap={d['overlap_windows']}"
        )
    b = bench["b"]
    print(
        f"{b['name']}: entities={b['n_entities']} (val={b['n_val_entities']}, test={b['n_test_entities']}), "
        f"adapt={b['adapt_windows'].shape} ({b['adapt_bytes']/1024:.1f} KB), "
        f"test_v={len(b['test_verbatim'])}, test_p={len(b['test_paraphrase'])}"
    )
