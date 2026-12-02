"""
Read-only CLI Inspector for Phase Q (`Calcite v5`) Checkpoints & Benchmark JSONs
(`scripts/inspect_phase_q.py`).

Replaces ad-hoc inline `python -X utf8 -` scripts with two clean subcommands:
  python -X utf8 -u scripts/inspect_phase_q.py ckpt <path.pt> [--probe] [--ring 1024]
  python -X utf8 -u scripts/inspect_phase_q.py json <path.json> [--depth 3]
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    compute_v5_state_cache_kb,
    load_v5_checkpoint,
)


def _describe_node(val: Any, depth: int, max_depth: int, prefix: str = "") -> list[str]:
    lines: list[str] = []
    if isinstance(val, dict):
        if depth >= max_depth:
            lines.append(f"{prefix}dict(len={len(val)}, keys={list(val.keys())[:8]})")
            return lines
        for k, sub in val.items():
            if isinstance(sub, dict):
                lines.append(f"{prefix}{k}: dict({len(sub)})")
                lines.extend(_describe_node(sub, depth + 1, max_depth, prefix + "  "))
            elif isinstance(sub, list):
                elem_t = type(sub[0]).__name__ if sub else "empty"
                lines.append(f"{prefix}{k}: list(len={len(sub)}, elem={elem_t})")
            else:
                sval = repr(sub)
                if len(sval) > 90:
                    sval = sval[:87] + "..."
                lines.append(f"{prefix}{k}: {sval}")
    elif isinstance(val, list):
        elem_t = type(val[0]).__name__ if val else "empty"
        lines.append(f"{prefix}list(len={len(val)}, elem={elem_t})")
    else:
        lines.append(f"{prefix}{val!r}")
    return lines


def _print_track3_summary(data: dict[str, Any]) -> None:
    t3a = data.get("track_3a_pure_lm")
    if isinstance(t3a, dict) and isinstance(t3a.get("arms"), dict):
        print("\n--- Track 3A (Pure LM) Summary ---")
        hdr = f"{'Arm':32s} | {'Val':>6s} | {'OW6':>6s} | {'L2K':>6s} | {'L8K':>6s} | {'L32K':>6s} | {'ICL_BPB':>7s} | {'32K_KB':>9s} | {'ms/st':>6s}"
        print(hdr)
        print("-" * len(hdr))
        for arm, row in t3a["arms"].items():
            ev = row.get("eval") or {}
            tr = row.get("train") or {}
            lc = ev.get("long_context") or {}
            c32 = row.get("cache_32k") or {}
            ex = ev.get("extrap") or {}
            icl = ev.get("zero_shot_icl") or {}
            ow6 = ev.get("openweb_6") or {}

            def _fmt(v: Any, fmt: str = ".4f") -> str:
                if isinstance(v, dict) and v.get("oom"):
                    return "OOM"
                if isinstance(v, (int, float)):
                    return format(v, fmt)
                return "-"

            l8k = lc.get("L_8192") or {}
            l32k = lc.get("L_32768") or {}
            print(
                f"{arm:32s} | {_fmt(ev.get('val_bpb')):>6s} | {_fmt(ow6.get('mean_openweb_bpb')):>6s} | "
                f"{_fmt(ex.get('bpb_L2048') or ex.get('bpb_L512')):>6s} | "
                f"{('OOM' if l8k.get('oom') else _fmt(l8k.get('bpb'))):>6s} | "
                f"{('OOM' if l32k.get('oom') else _fmt(l32k.get('bpb'))):>6s} | "
                f"{_fmt(icl.get('mean_target_bpb')):>7s} | {_fmt(c32.get('cache_32k_kb_bf16'), '.1f'):>9s} | "
                f"{_fmt(tr.get('steady_ms_per_step'), '.1f'):>6s}"
            )

    t3b = data.get("track_3b_paired_cog_paraphrase")
    if isinstance(t3b, dict) and isinstance(t3b.get("arms"), dict):
        print("\n--- Track 3B (Cog + OOD Paraphrase) Summary ---")
        hdr = f"{'Arm':32s} | {'S5_k2':>6s} | {'OV_L':>6s} | {'N@512':>6s} | {'N@1500':>6s} | {'OV1500':>7s} | {'Trap':>6s} | {'AUROC':>6s} | {'N@8K':>6s} | {'Val':>6s}"
        print(hdr)
        print("-" * len(hdr))
        for arm, row in t3b["arms"].items():
            ev = row.get("eval") or {}
            sm = (ev.get("paraphrase") or {}).get("summary_by_length") or {}
            l512 = sm.get("L_512") or {}
            l1500 = sm.get("L_1500") or l512
            l8k = sm.get("L_8192") or {}

            def _f(v: Any, fmt: str = ".2f") -> str:
                return format(v, fmt) if isinstance(v, (int, float)) else "-"

            print(
                f"{arm:32s} | {_f(ev.get('s5_k2_pct'), '.1f'):>6s} | {_f(ev.get('ov_l_pct'), '.1f'):>6s} | "
                f"{_f(l512.get('needle_exact_pct'), '.1f'):>6s} | {_f(l1500.get('needle_exact_pct'), '.1f'):>6s} | "
                f"{_f(l1500.get('ov_new_exact_pct'), '.1f'):>7s} | {_f(l1500.get('trap_refusal_pct'), '.1f'):>6s} | "
                f"{_f(l1500.get('trap_auroc_ent'), '.4f'):>6s} | {_f(l8k.get('needle_exact_pct'), '.1f'):>6s} | "
                f"{_f(ev.get('val_bpb'), '.4f'):>6s}"
            )


def _print_stage2_summary(data: dict[str, Any]) -> None:
    p2a = data.get("probe_2a_pure_lm")
    if isinstance(p2a, dict):
        ev = p2a.get("eval") or {}
        gates = p2a.get("gates") or {}
        print("\n--- Probe 2A (Pure LM) Summary ---")
        print(
            f"val_bpb={ev.get('val_bpb')} | ow6={(ev.get('openweb_6') or {}).get('mean_openweb_bpb')} | "
            f"gates={gates}"
        )
    p2b = data.get("probe_2b_paraphrase")
    if isinstance(p2b, dict):
        ev = p2b.get("eval") or {}
        gates = p2b.get("gates") or {}
        sm_unb = ((ev.get("paraphrase_unbounded") or {}).get("summary_by_length") or {}).get("L_1500") or {}
        sm_rng = ((ev.get("paraphrase_ring1024") or {}).get("summary_by_length") or {}).get("L_1500") or {}
        print("\n--- Probe 2B (Paraphrase) Summary ---")
        print(f"s5_k2={ev.get('s5_k2_pct')} ov_l={ev.get('ov_l_pct')} val_bpb={ev.get('val_bpb')}")
        print(f"unbounded L_1500: {sm_unb}")
        print(f"ring1024  L_1500: {sm_rng}")
        print(f"gates={gates}")


def cmd_ckpt(args: argparse.Namespace) -> int:
    path = Path(args.path)
    raw = torch.load(path, map_location="cpu", weights_only=False)
    top_keys = sorted(raw.keys()) if isinstance(raw, dict) else [type(raw).__name__]
    model, cfg, meta = load_v5_checkpoint(
        path, device=args.device, store_max_entries=args.ring, strict=True
    )

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    store_p = sum(p.numel() for p in model.semantic_store.parameters()) if model.semantic_store is not None else 0
    muon_ge32 = [
        (nm, tuple(p.shape))
        for nm, p in model.named_parameters()
        if nm.startswith("semantic_store.") and p.requires_grad and p.ndim >= 2 and min(p.shape) >= 32
    ]

    cfg_unb = replace(cfg, store_max_entries=None)
    cfg_r1024 = replace(cfg, store_max_entries=1024)
    kb_unb = compute_v5_state_cache_kb(cfg_unb, seq_len=32768, dtype_bytes=2)
    kb_r1024 = compute_v5_state_cache_kb(cfg_r1024, seq_len=32768, dtype_bytes=2)

    size_b = path.stat().st_size
    print(f"Checkpoint: {path} ({size_b:,} B / {size_b / (1024 ** 2):.2f} MiB)")
    print(f"Top keys: {top_keys} | meta={meta}")
    print(
        f"Config: d_model={cfg.d_model}, n_heads={cfg.n_heads}, d_ff={cfg.d_ff}, "
        f"mem_d_ff={cfg.mem_d_ff}, n_swa={cfg.n_swa_blocks}, mem_after={cfg.mem_after_swa}, "
        f"mem_heads={cfg.mem_heads}x{cfg.mem_dim}, store={cfg.use_semantic_store}, "
        f"store_max_entries={cfg.store_max_entries}, router_locked={model.byte_chunker.router_locked}"
    )
    print(
        f"Params: total={total_p:,} | trainable={train_p:,} | semantic_store={store_p:,} | "
        f"store_muon_eligible(min>=32)={len(muon_ge32)}"
    )
    print(
        f"L=32K BF16 state cache: unbounded_100pct={kb_unb:.2f} KB | Ring1024_O1={kb_r1024:.2f} KB"
    )

    if args.probe:
        probe_prompt = (
            "\nAssigned vault token for sector Orion -> 76NT9F6M.\n"
            + "Routine telemetry filler padding to separate statement and query spans cleanly. " * 4
            + "\nProvide the passkey for Orion: "
        )
        ids = [b + 3 for b in probe_prompt.encode("utf-8")]
        xb = torch.tensor([ids], dtype=torch.long, device=args.device)
        with torch.inference_mode():
            logits, diag = model(xb, return_store_diag=True)
        last_top = int(logits[0, -1].argmax(dim=-1).item())
        pred_ch = chr(max(32, min(126, last_top - 3))) if last_top >= 3 else f"<{last_top}>"
        print(
            f"Probe forward (T={len(ids)} B, valid_chunks_mean={diag.valid_chunks_mean:.1f}): "
            f"g_copy mean/max={diag.g_copy.mean().item():.4f}/{diag.g_copy.max().item():.4f}, "
            f"c_hit mean/max={diag.c_hit.mean().item():.4f}/{diag.c_hit.max().item():.4f}, "
            f"|miss_logits| max={diag.miss_logits.abs().max().item():.4f}, "
            f"last_g_copy={diag.g_copy[0, -1, 0].item():.4f}, last_c_hit={diag.c_hit[0, -1, 0].item():.4f}, "
            f"top1_next_tok={last_top} ({pred_ch!r})"
        )
    return 0


def cmd_json(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")
    raw_text = path.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    print(f"JSON: {path} ({path.stat().st_size:,} B)")
    print("--- Key Tree ---")
    for line in _describe_node(data, depth=0, max_depth=int(args.depth)):
        print(line)
    if isinstance(data, dict):
        _print_stage2_summary(data)
        _print_track3_summary(data)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect Phase Q (Calcite v5) checkpoints and result JSONs.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_c = sub.add_parser("ckpt", help="Inspect a CalciteV5LM `.pt` checkpoint.")
    ap_c.add_argument("path", type=str, help="Path to `.pt` checkpoint")
    ap_c.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    ap_c.add_argument("--ring", type=int, default=None, help="Optional store_max_entries override")
    ap_c.add_argument("--probe", action="store_true", help="Run deterministic StoreForwardDiagnostics probe")

    ap_j = sub.add_parser("json", help="Inspect a Phase Q JSON file and summarize tournament/probe tables.")
    ap_j.add_argument("path", type=str, help="Path to `.json` result file")
    ap_j.add_argument("--depth", type=int, default=2, help="Key-tree depth to print")

    args = ap.parse_args(argv)
    if args.cmd == "ckpt":
        return cmd_ckpt(args)
    return cmd_json(args)


if __name__ == "__main__":
    raise SystemExit(main())
