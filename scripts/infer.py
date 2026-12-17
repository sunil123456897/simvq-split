"""
Unified Calcite Streaming Inference & Checkpoint Inspector CLI (`scripts/infer.py`).

Loads any `Calcite` checkpoint (`v7-Minimal 2-bit LUT`, `Calcite-X 2-bit+INT8 Host-RAM`,
or `BF16/FP32`), automatically enables GPU CUDA-Graphs + Triton / CPU AVX-512F acceleration,
and provides `--info`, single-shot `--prompt` streaming, and a stateful `O(1)`-RAM REPL.
"""

from __future__ import annotations

import argparse
import codecs
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable

import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calcite import (  # noqa: E402
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    CalciteCartridge,
    CalciteSemanticHead,
    CalciteStreamEngine,
    CalciteStreamState,
    decode_utf8_bytes,
    encode_utf8_bytes,
    load_checkpoint,
)
from calcite.eval_utils import sync_if_cuda  # noqa: E402

DEFAULT_CKPT = ROOT_DIR / "checkpoints" / "calcite_v7_s3_85m_md_2bit_lut.pt"


def _sample_next_token(logits_1d: torch.Tensor, *, temperature: float, top_k: int) -> int:
    if temperature <= 0.0:
        return int(logits_1d.argmax(dim=-1).item())
    scaled = logits_1d.float() / float(temperature)
    if top_k > 0 and top_k < int(scaled.numel()):
        vals, idx = torch.topk(scaled, k=int(top_k))
        probs = F.softmax(vals, dim=-1)
        pick = int(torch.multinomial(probs, num_samples=1).item())
        return int(idx[pick].item())
    probs = F.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def stream_generate(
    engine: CalciteStreamEngine,
    prompt: str,
    *,
    state: CalciteStreamState | None = None,
    max_new_bytes: int = 128,
    temperature: float = 0.0,
    top_k: int = 0,
    add_bos: bool = False,
    stop_on_eos: bool = True,
    seed: int | None = None,
    on_text: Callable[[str], None] | None = None,
    cartridge: CalciteCartridge | None = None,
    semantic_head: CalciteSemanticHead | None = None,
    cartridge_tau: float = 0.75,
    cartridge_sem_tau: float = 0.50,
    cartridge_top_k: int = 3,
) -> tuple[dict[str, Any], CalciteStreamState]:
    """Streams prefill + byte-level generation over `CalciteStreamEngine` with `O(1)` RAM."""
    if float(temperature) < 0.0:
        raise ValueError(f"`temperature` must be >= 0.0, got {temperature}.")
    if int(top_k) < 0:
        raise ValueError(f"`top_k` must be >= 0, got {top_k}.")
    if seed is not None:
        torch.manual_seed(int(seed))

    m = engine.model
    dev = m.tok_emb.weight.device
    dev_type = dev.type

    cartridge_meta: dict[str, Any] | None = None
    effective_prompt = prompt
    if cartridge is not None:
        retrieved_text, cartridge_meta = cartridge.retrieve_text(
            m,
            prompt,
            semantic_head=semantic_head,
            top_k=int(cartridge_top_k),
            lex_tau=float(cartridge_tau),
            sem_tau=float(cartridge_sem_tau),
        )
        if retrieved_text:
            effective_prompt = f"{retrieved_text}\n{prompt}"

    prompt_ids = encode_utf8_bytes(effective_prompt, add_bos=add_bos)
    if not prompt_ids:
        prompt_ids = [BOS_ID]
    prompt_t = torch.tensor([prompt_ids], device=dev, dtype=torch.long)

    sync_if_cuda(dev_type)
    t_pre0 = time.perf_counter()
    logits, state = engine.prefill(prompt_t, state=state, return_all_logits=False)
    sync_if_cuda(dev_type)
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    n_gen = max(0, int(max_new_bytes))
    gen_ids: list[int] = []
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    text_parts: list[str] = []

    def _emit_token(tok_id: int) -> None:
        if BYTE_OFFSET <= tok_id < BYTE_OFFSET + 256:
            chunk = decoder.decode(bytes([tok_id - BYTE_OFFSET]), final=False)
            if chunk:
                text_parts.append(chunk)
                if on_text is not None:
                    on_text(chunk)

    sync_if_cuda(dev_type)
    t_dec0 = time.perf_counter()
    stopped_on_eos = False
    if n_gen > 0:
        next_tok = _sample_next_token(logits[0], temperature=temperature, top_k=top_k)
        for step_i in range(n_gen):
            if stop_on_eos and next_tok == EOS_ID:
                stopped_on_eos = True
                break
            gen_ids.append(next_tok)
            _emit_token(next_tok)
            if step_i + 1 < n_gen:
                tok_t = torch.tensor([next_tok], device=dev, dtype=torch.long)
                logits, state = engine.step(tok_t, state)
                next_tok = _sample_next_token(logits[0], temperature=temperature, top_k=top_k)
    sync_if_cuda(dev_type)
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0

    tail = decoder.decode(b"", final=True)
    if tail:
        text_parts.append(tail)
        if on_text is not None:
            on_text(tail)

    n_out = len(gen_ids)
    decode_bps = (n_out / max(decode_ms / 1000.0, 1e-9)) if n_out > 0 else 0.0
    result = {
        "prompt": prompt,
        "prompt_bytes": len(prompt_ids),
        "generated_text": "".join(text_parts),
        "generated_bytes": n_out,
        "stopped_on_eos": stopped_on_eos,
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "decode_bytes_per_sec": round(decode_bps, 2),
        "total_context_bytes": int(state.total_bytes),
        "state_ram_kb": round(state.memory_bytes() / 1024.0, 2),
    }
    if cartridge_meta is not None:
        result["cartridge"] = cartridge_meta
    return result, state


def _format_info(info: dict[str, Any]) -> str:
    mode = "Calcite-X (2-bit LUT + INT8 Engram)" if info["packed_int8_engram"] else (
        "Calcite-X (BF16/FP32)" if info["engram_enabled"] else (
            "Calcite v7-Minimal (2-bit LUT)" if info["packed_2bit_lut"] else "Calcite v7-Minimal (BF16/FP32)"
        )
    )
    lines = [
        f"Checkpoint : {info['ckpt_path']} ({info['ckpt_bytes'] / (1024 * 1024):.2f} MiB)",
        f"Mode       : {mode}",
        f"Device     : {info['device']} | dtype={info['dtype']} | cuda_graph={info['cuda_graph']} | fast_stream={info['fast_stream_eligible']}",
        f"Model      : d_model={info['d_model']}, layers={info['n_layers']}, params={info['n_params']:,} "
        f"(active_dense={info['params']['active_dense_params']:,}, sparse_engram={info['params']['sparse_engram_params']:,})",
        f"O(1) State : {info['state_ram_kb']:.2f} KB (32K formula={info['formula_32k_kb']:.2f} KB, store_cap={info['store_max_entries']})",
    ]
    fp = info.get("footprint")
    if isinstance(fp, dict):
        if "total_hybrid_mib" in fp:
            lines.append(
                f"Footprint  : dense_trunk={fp['dense_trunk_mib']:.2f} MiB GPU + "
                f"engram={fp['engram_host_ram_int8_mib']:.2f} MiB Host-RAM "
                f"(engram_vram={fp['engram_gpu_vram_mib']:.2f} MiB, total={fp['total_hybrid_mib']:.2f} MiB)"
            )
        elif "total_lut_kb" in fp:
            lines.append(
                f"Footprint  : {fp['total_lut_kb'] / 1024.0:.2f} MiB ({fp['num_lut_layers']} LUT layers, "
                f"{fp['matrix_compression_vs_fp32']:.1f}x matrix compression)"
            )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unified Calcite O(1) streaming inference CLI (v7-Minimal & Calcite-X)."
    )
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="Path to Calcite .pt checkpoint.")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--dtype", choices=("auto", "fp32", "bf16"), default="auto")
    p.add_argument("--store-cap", type=int, default=None, help="Override DensePtr Ring capacity.")
    p.add_argument("--no-accelerate", action="store_true", help="Disable CUDA/AVX-512F acceleration.")
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable GPU CUDA Graphs.")
    p.add_argument("--info", action="store_true", help="Print checkpoint & O(1) RAM info and exit.")
    p.add_argument("--prompt", type=str, default=None, help="Single-shot prompt to complete.")
    p.add_argument("--max-new-bytes", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--add-bos", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--build-cartridge",
        type=Path,
        nargs="+",
        default=None,
        help="Ingest one or more text/code files or directories into a zero-backprop cartridge.",
    )
    p.add_argument(
        "--cartridge-out",
        type=Path,
        default=None,
        help="Output .pt path when using `--build-cartridge`.",
    )
    p.add_argument(
        "--cartridge",
        type=Path,
        default=None,
        help="Load a pre-built zero-backprop CalciteCartridge .pt file for prompt/REPL recall.",
    )
    p.add_argument(
        "--semantic-head",
        type=Path,
        default=None,
        help="Optional CalciteSemanticHead .pt checkpoint for zero-overlap semantic fallback.",
    )
    p.add_argument("--cartridge-tau", type=float, default=0.75, help="Lexical ChunkJL trigger threshold.")
    p.add_argument("--cartridge-sem-tau", type=float, default=0.50, help="Semantic fallback cosine threshold.")
    p.add_argument("--cartridge-top-k", type=int, default=3, help="Max episodic spans prepended per query.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.ckpt.is_file():
        raise FileNotFoundError(
            f"Missing Calcite checkpoint: {args.ckpt}. "
            "Download release weights first: `python -X utf8 -u scripts/download_checkpoints.py`"
        )
    engine, info = load_checkpoint(
        args.ckpt,
        device=args.device,
        dtype=args.dtype,
        store_max_entries=args.store_cap,
        accelerate=not args.no_accelerate,
        cuda_graph=not args.no_cuda_graph,
    )

    if args.info:
        if args.json:
            print(json.dumps(info, indent=2, default=str))
        else:
            print(_format_info(info))
        return 0

    dev = engine.model.tok_emb.weight.device
    sem_head: CalciteSemanticHead | None = None
    sem_meta: dict[str, Any] | None = None
    if args.semantic_head is not None:
        sem_head, sem_meta = CalciteSemanticHead.load(args.semantic_head, device=dev)

    if args.build_cartridge is not None:
        if args.cartridge_out is None:
            raise ValueError("`--cartridge-out <path.pt>` is required with `--build-cartridge`.")
        cart = CalciteCartridge.from_paths(
            engine.model,
            args.build_cartridge,
            semantic_head=sem_head,
            device=dev,
        )
        saved_path = cart.save(args.cartridge_out)
        c_info = {**cart.info(), "saved_path": str(saved_path), "file_bytes": saved_path.stat().st_size}
        if sem_meta is not None:
            c_info["semantic_head"] = sem_meta
        if args.json:
            print(json.dumps({"info": info, "cartridge": c_info}, indent=2, default=str))
        else:
            print(
                f"[cartridge] Saved {saved_path} ({c_info['file_bytes'] / (1024 * 1024):.2f} MiB) | "
                f"corpus={c_info['n_bytes']:,} B | chunks={c_info['n_chunks']:,} | "
                f"sem_spans={c_info['n_sem_spans']:,} | ingest={c_info['ingest_s']:.2f}s"
            )
        return 0

    cartridge: CalciteCartridge | None = None
    if args.cartridge is not None:
        cartridge = CalciteCartridge.load(args.cartridge, device=dev)

    if args.prompt is not None:
        on_text = (
            None
            if args.json
            else (lambda chunk: (sys.stdout.write(chunk), sys.stdout.flush()))
        )
        if not args.json:
            sys.stdout.write(args.prompt)
            sys.stdout.flush()
        res, _ = stream_generate(
            engine,
            args.prompt,
            max_new_bytes=args.max_new_bytes,
            temperature=args.temperature,
            top_k=args.top_k,
            add_bos=args.add_bos,
            seed=args.seed,
            on_text=on_text,
            cartridge=cartridge,
            semantic_head=sem_head,
            cartridge_tau=args.cartridge_tau,
            cartridge_sem_tau=args.cartridge_sem_tau,
            cartridge_top_k=args.cartridge_top_k,
        )
        if args.json:
            print(json.dumps({"info": info, "result": res}, indent=2, default=str))
        else:
            c_tag = ""
            if "cartridge" in res:
                cm = res["cartridge"]
                c_tag = f" | cart={cm['mode']}({cm['score']:.2f}, {cm['recall_ms']:.1f}ms)"
            sys.stdout.write(
                f"\n\n[prefill={res['prefill_ms']:.1f}ms | decode={res['decode_ms']:.1f}ms | "
                f"{res['decode_bytes_per_sec']:.1f} B/s | ctx={res['total_context_bytes']} B | "
                f"state={res['state_ram_kb']:.2f} KB{c_tag}]\n"
            )
            sys.stdout.flush()
        return 0

    # Interactive stateful O(1)-RAM REPL
    print(_format_info(info))
    if cartridge is not None:
        ci = cartridge.info()
        print(
            f"Cartridge  : {args.cartridge} ({ci['n_bytes']:,} B, {ci['n_chunks']:,} chunks, "
            f"mem={ci['memory_mb']:.2f} MB, semantic={ci['has_semantic']})"
        )
    print("Interactive O(1)-RAM REPL. Commands: /reset, /stats, /quit")
    state: CalciteStreamState | None = None
    while True:
        try:
            line = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        cmd = line.strip()
        if not cmd:
            continue
        if cmd in ("/quit", "/exit"):
            break
        if cmd == "/reset":
            state = None
            print("[state reset]")
            continue
        if cmd == "/stats":
            if state is None:
                print("[state empty]")
            else:
                print(
                    f"[ctx={state.total_bytes} B | chunks={state.chunk_pos} | "
                    f"state_ram={state.memory_bytes() / 1024.0:.2f} KB]"
                )
            continue
        res, state = stream_generate(
            engine,
            line,
            state=state,
            max_new_bytes=args.max_new_bytes,
            temperature=args.temperature,
            top_k=args.top_k,
            add_bos=(state is None and args.add_bos),
            seed=args.seed,
            on_text=lambda chunk: (sys.stdout.write(chunk), sys.stdout.flush()),
            cartridge=cartridge,
            semantic_head=sem_head,
            cartridge_tau=args.cartridge_tau,
            cartridge_sem_tau=args.cartridge_sem_tau,
            cartridge_top_k=args.cartridge_top_k,
        )
        sys.stdout.write(
            f"\n[{res['decode_bytes_per_sec']:.1f} B/s | ctx={res['total_context_bytes']} B | "
            f"state={res['state_ram_kb']:.2f} KB]\n"
        )
        sys.stdout.flush()
    return 0


# Re-export codec helpers for external tests
__all__ = [
    "DEFAULT_CKPT",
    "decode_utf8_bytes",
    "encode_utf8_bytes",
    "load_checkpoint",
    "main",
    "stream_generate",
]

if __name__ == "__main__":
    raise SystemExit(main())
