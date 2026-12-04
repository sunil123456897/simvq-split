"""
Calcite v7-Minimal Streaming Inference & Checkpoint Inspector CLI (`scripts/infer_calcite_v7.py`).

Loads any `CalciteV7LM` checkpoint (`checkpoints/calcite_v7_s2_25m_ep2_2bit_lut.pt` by default,
or `BF16`/`FP32` checkpoints), automatically enables `Phase S-Infer` acceleration
(`CUDA Graphs + Triton` on GPU, `AVX-512F` C++ kernels + `FastPackedLUT2BitLinear` on CPU),
and provides `--info`, single-shot `--prompt` streaming, and a stateful `O(1)`-RAM REPL.
"""

from __future__ import annotations

import argparse
import codecs
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Iterable

import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calcite_v7 import (  # noqa: E402
    CalciteV7Config,
    CalciteV7LM,
    CalciteV7StreamEngine,
    CalciteV7StreamState,
    accelerate_v7_lut_model,
    apply_v7_ternary_qat,
    compute_v7_state_cache_kb,
    pack_v7_model_2bit_lut,
)
from calcite_v7.fast_stream import is_minimal_fast_stream_eligible  # noqa: E402
from simvq_split.quant_lut import compute_2bit_lut_footprint  # noqa: E402

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = 3
DEFAULT_CKPT = ROOT_DIR / "checkpoints" / "calcite_v7_s2_25m_ep2_2bit_lut.pt"


def _sync_if_cuda(device_type: str) -> None:
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _cfg_from_dict(d: dict[str, Any]) -> CalciteV7Config:
    valid_fields = set(CalciteV7Config.__dataclass_fields__.keys())
    kw: dict[str, Any] = {}
    for k, v in d.items():
        if k not in valid_fields:
            continue
        kw[k] = tuple(v) if isinstance(v, list) else v
    return CalciteV7Config(**kw)


def encode_utf8_bytes(text: str, *, add_bos: bool = False) -> list[int]:
    """Encodes UTF-8 text into raw `Calcite v7` byte token IDs (`3..258`)."""
    out = [BOS_ID] if add_bos else []
    out.extend(BYTE_OFFSET + b for b in text.encode("utf-8"))
    return out


def decode_utf8_bytes(token_ids: Iterable[int]) -> str:
    """Decodes `Calcite v7` byte token IDs into a UTF-8 string, skipping control IDs."""
    buf = bytearray()
    for tid in token_ids:
        t = int(tid)
        if BYTE_OFFSET <= t < BYTE_OFFSET + 256:
            buf.append(t - BYTE_OFFSET)
    return buf.decode("utf-8", errors="replace")


def load_calcite_v7_runtime(
    ckpt_path: Path | str = DEFAULT_CKPT,
    *,
    device: str = "auto",
    dtype: str = "auto",
    store_max_entries: int | None = 512,
    accelerate: bool = True,
    cuda_graph: bool = True,
) -> tuple[CalciteV7StreamEngine, dict[str, Any]]:
    """
    Loads a `Calcite v7` checkpoint (`packed_2bit_lut` or `BF16/FP32`) into a ready
    `CalciteV7StreamEngine` with `Phase S-Infer` GPU/CPU acceleration properly enabled.
    """
    src = Path(ckpt_path)
    if not src.is_file():
        raise FileNotFoundError(f"Missing Calcite v7 checkpoint: {src}")

    if device == "auto":
        eff_dev = "cuda" if torch.cuda.is_available() else "cpu"
    elif device in ("cuda", "cpu"):
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via `--device cuda`, but CUDA is unavailable.")
        eff_dev = device
    else:
        raise ValueError(f"Unsupported device `{device}`: expected 'auto', 'cuda', or 'cpu'.")

    if dtype not in ("auto", "fp32", "bf16"):
        raise ValueError(f"Unsupported dtype `{dtype}`: expected 'auto', 'fp32', or 'bf16'.")

    blob = torch.load(src, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or "cfg" not in blob or "state_dict" not in blob:
        raise ValueError(f"Checkpoint `{src}` is missing required `cfg` / `state_dict` keys.")

    cfg = _cfg_from_dict(blob["cfg"])
    if store_max_entries is not None:
        if int(store_max_entries) < 1:
            raise ValueError(f"`store_max_entries` must be >= 1, got {store_max_entries}.")
        cfg.store_max_entries = int(store_max_entries)
    elif cfg.store_max_entries is None:
        cfg.store_max_entries = 512

    is_lut = bool(blob.get("packed_2bit_lut", False))
    base = CalciteV7LM(cfg).cpu().float().eval()
    total_params = int(sum(p.numel() for p in base.parameters()))

    if is_lut:
        base.set_fast_kernels(False)
        apply_v7_ternary_qat(base)
        model = pack_v7_model_2bit_lut(base).eval()
        model.load_state_dict(blob["state_dict"], strict=True)
        fp_info = compute_2bit_lut_footprint(model)
        model = model.to(eff_dev).eval()
        if accelerate:
            model = accelerate_v7_lut_model(model, backend="auto", fuse_swiglu=True, inplace=True)
        # Re-enable fast streaming kernels explicitly on BOTH CUDA and CPU after QAT/LUT export.
        model.set_fast_kernels(bool(accelerate))
        eff_dtype = torch.float32
    else:
        model = base
        model.load_state_dict(blob["state_dict"], strict=True)
        if eff_dev == "cpu":
            eff_dtype = torch.float32
        elif dtype == "bf16" or (dtype == "auto" and torch.cuda.is_bf16_supported()):
            eff_dtype = torch.bfloat16
        else:
            eff_dtype = torch.float32
        model = model.to(device=eff_dev, dtype=eff_dtype).eval()
        model.set_fast_kernels(bool(accelerate))
        fp_info = None

    use_cg = eff_dev == "cuda" and bool(cuda_graph) and bool(accelerate)
    engine = CalciteV7StreamEngine(model, use_cuda_graph=use_cg)

    dev_obj = torch.device(eff_dev)
    probe_state = engine.init_state(batch_size=1, device=dev_obj, dtype=model.tok_emb.weight.dtype)
    fast_eligible = is_minimal_fast_stream_eligible(model, probe_state, device_type=eff_dev)
    dtype_bytes = 2 if model.tok_emb.weight.dtype == torch.bfloat16 else 4
    fp_params = int(sum(p.numel() for p in model.parameters()))

    info: dict[str, Any] = {
        "ckpt_path": str(src),
        "ckpt_bytes": int(src.stat().st_size),
        "device": eff_dev,
        "dtype": str(eff_dtype).replace("torch.", ""),
        "packed_2bit_lut": is_lut,
        "accelerated": bool(accelerate),
        "cuda_graph": use_cg,
        "fast_stream_eligible": bool(fast_eligible),
        "trunk_mode": str(cfg.trunk_mode),
        "d_model": int(cfg.d_model),
        "n_layers": int(len(model.dp_layers)),
        "n_params": total_params,
        "n_fp_params": fp_params,
        "store_version": str(cfg.store_version) if model.semantic_store is not None else "none",
        "store_max_entries": int(cfg.store_max_entries) if cfg.store_max_entries is not None else None,
        "state_ram_kb": round(probe_state.memory_bytes() / 1024.0, 2),
        "formula_32k_kb": round(
            float(compute_v7_state_cache_kb(cfg, 32768, dtype_bytes=dtype_bytes)), 2
        ),
        "footprint": fp_info,
        "ckpt_meta": blob.get("meta") or {},
    }
    return engine, info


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
    engine: CalciteV7StreamEngine,
    prompt: str,
    *,
    state: CalciteV7StreamState | None = None,
    max_new_bytes: int = 128,
    temperature: float = 0.0,
    top_k: int = 0,
    add_bos: bool = False,
    stop_on_eos: bool = True,
    seed: int | None = None,
    on_text: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], CalciteV7StreamState]:
    """
    Runs streaming prefill + byte-level generation over `CalciteV7StreamEngine`,
    preserving `O(1)` streaming state and emitting clean incremental UTF-8 chunks.
    """
    if float(temperature) < 0.0:
        raise ValueError(f"`temperature` must be >= 0.0, got {temperature}.")
    if int(top_k) < 0:
        raise ValueError(f"`top_k` must be >= 0, got {top_k}.")
    if seed is not None:
        torch.manual_seed(int(seed))

    m = engine.model
    dev = m.tok_emb.weight.device
    dev_type = dev.type

    prompt_ids = encode_utf8_bytes(prompt, add_bos=add_bos)
    if not prompt_ids:
        prompt_ids = [BOS_ID]
    prompt_t = torch.tensor([prompt_ids], device=dev, dtype=torch.long)

    _sync_if_cuda(dev_type)
    t_pre0 = time.perf_counter()
    logits, state = engine.prefill(prompt_t, state=state, return_all_logits=False)
    _sync_if_cuda(dev_type)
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

    decode_ms = 0.0
    if n_gen > 0:
        greedy_fast = float(temperature) == 0.0
        fast_runner = None
        if greedy_fast:
            if engine.use_cuda_graph and is_minimal_fast_stream_eligible(
                m, state, device_type="cuda"
            ):
                fast_runner = engine._get_cg_runner(state)
            elif is_minimal_fast_stream_eligible(m, state, device_type="cpu"):
                fast_runner = engine._get_cpu_runner()

        was_training = m.training
        if was_training:
            m.train(False)
        try:
            _sync_if_cuda(dev_type)
            t_dec0 = time.perf_counter()
            if fast_runner is not None:
                next_id = int(logits[0].argmax(dim=-1).item())
                for _ in range(n_gen):
                    gen_ids.append(next_id)
                    _emit_token(next_id)
                    if stop_on_eos and next_id == EOS_ID:
                        break
                    next_id = fast_runner.step_greedy_int(next_id, state)
            else:
                cur_logits = logits
                for _ in range(n_gen):
                    next_id = _sample_next_token(
                        cur_logits[0], temperature=temperature, top_k=top_k
                    )
                    gen_ids.append(next_id)
                    _emit_token(next_id)
                    if stop_on_eos and next_id == EOS_ID:
                        break
                    tok_t = torch.tensor([next_id], device=dev, dtype=torch.long)
                    cur_logits, state = engine.step(tok_t, state)
            _sync_if_cuda(dev_type)
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        finally:
            if was_training:
                m.train(True)

    tail = decoder.decode(b"", final=True)
    if tail:
        text_parts.append(tail)
        if on_text is not None:
            on_text(tail)

    n_emitted = len(gen_ids)
    bps = (n_emitted / (decode_ms / 1000.0)) if decode_ms > 0.0 and n_emitted > 0 else 0.0
    n_fill = int(state.store_state.n_fill) if state.store_state is not None else 0

    result = {
        "prompt": prompt,
        "generated_text": "".join(text_parts),
        "generated_ids": gen_ids,
        "n_prompt_bytes": len(prompt_ids),
        "n_gen_bytes": n_emitted,
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "bytes_per_sec": round(bps, 2),
        "state_ram_bytes": int(state.memory_bytes()),
        "store_n_fill": n_fill,
    }
    return result, state


def _print_info(info: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
        return
    fp = info.get("footprint")
    lut_str = (
        f"yes ({fp['num_lut_layers']} layers, {fp['total_lut_kb'] / 1024.0:.2f} MiB footprint)"
        if isinstance(fp, dict)
        else "no"
    )
    print(f"Checkpoint : {info['ckpt_path']} ({info['ckpt_bytes']:,} B)")
    print(f"Device     : {info['device']} ({info['dtype']}) | fast_stream={info['fast_stream_eligible']} | cuda_graph={info['cuda_graph']}")
    print(f"Model      : trunk={info['trunk_mode']} | d_model={info['d_model']} | layers={info['n_layers']} | params={info['n_params']:,}")
    print(f"2-bit LUT  : {lut_str}")
    print(f"O(1) State : {info['state_ram_kb']:.2f} KB live (formula 32K={info['formula_32k_kb']:.2f} KB, store={info['store_version']} cap={info['store_max_entries']})")


def _run_repl(engine: CalciteV7StreamEngine, info: dict[str, Any], args: argparse.Namespace) -> int:
    _print_info(info, as_json=False)
    print("Interactive O(1)-state REPL. Commands: :reset, :stats, :quit", file=sys.stderr, flush=True)
    state: CalciteV7StreamState | None = None
    while True:
        try:
            line = input("\n> ")
        except EOFError:
            print(file=sys.stderr)
            break
        except KeyboardInterrupt:
            print(file=sys.stderr)
            break
        cmd = line.strip()
        if cmd in (":quit", ":exit", ":q"):
            break
        if cmd == ":reset":
            state = None
            print("[state reset]", file=sys.stderr, flush=True)
            continue
        if cmd == ":stats":
            if state is None:
                print("[no active state]", file=sys.stderr, flush=True)
            else:
                n_fill = int(state.store_state.n_fill) if state.store_state is not None else 0
                print(
                    f"[bytes={state.total_bytes}, ram={state.memory_bytes() / 1024.0:.2f} KB, store_fill={n_fill}]",
                    file=sys.stderr,
                    flush=True,
                )
            continue

        turn_prompt = line if state is None else f"\n{line}"
        res, state = stream_generate(
            engine,
            turn_prompt,
            state=state,
            max_new_bytes=args.max_new_bytes,
            temperature=args.temperature,
            top_k=args.top_k,
            add_bos=(args.bos and state is None),
            stop_on_eos=not args.no_eos,
            seed=args.seed,
            on_text=lambda s: print(s, end="", flush=True),
        )
        print(
            f"\n[{res['n_gen_bytes']} B | prefill {res['prefill_ms']:.1f} ms | "
            f"decode {res['decode_ms']:.1f} ms ({res['bytes_per_sec']:.1f} B/s) | "
            f"RAM {res['state_ram_bytes'] / 1024.0:.2f} KB | store {res['store_n_fill']}]",
            file=sys.stderr,
            flush=True,
        )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Calcite v7-Minimal streaming inference & checkpoint inspector CLI."
    )
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="Path to Calcite v7 .pt checkpoint")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--dtype", choices=("auto", "fp32", "bf16"), default="auto")
    p.add_argument(
        "--threads",
        type=int,
        default=None,
        help="PyTorch CPU thread count (defaults to 1 on CPU for peak AVX-512F L3 throughput)",
    )
    p.add_argument("--ring", type=int, default=512, help="O(1) DensePtr ring capacity")
    p.add_argument("--no-accel", action="store_true", help="Disable fast Triton/CUDA/AVX-512F kernels")
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable GPU CUDA Graph runner")
    p.add_argument("--info", action="store_true", help="Print checkpoint & runtime summary and exit")
    p.add_argument("--prompt", type=str, default=None, help="Run single-shot generation for this prompt")
    p.add_argument("--max-new-bytes", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--bos", action="store_true", help="Prepend BOS token (ID=1) to prompt")
    p.add_argument("--no-eos", action="store_true", help="Do not stop generation on EOS token (ID=2)")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p.add_argument(
        "--system2",
        type=Path,
        default=None,
        help="Optional path to a fitted no-BPTT UEBR+ System-2 bundle (.pt) for online routing",
    )
    p.add_argument(
        "--sys2-mode",
        choices=("auto", "system1", "system2"),
        default="auto",
        help="Routing mode when --system2 is provided (default: auto online trigger)",
    )
    p.add_argument(
        "--sys2-trigger",
        type=float,
        default=None,
        help="Optional override for online u_risk trigger threshold",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.ring < 1:
        raise ValueError(f"`--ring` must be >= 1, got {args.ring}.")
    if args.temperature < 0.0:
        raise ValueError(f"`--temperature` must be >= 0.0, got {args.temperature}.")
    if args.top_k < 0:
        raise ValueError(f"`--top-k` must be >= 0, got {args.top_k}.")
    if args.threads is not None and args.threads < 1:
        raise ValueError(f"`--threads` must be >= 1, got {args.threads}.")
    if args.sys2_trigger is not None and (not math.isfinite(args.sys2_trigger) or args.sys2_trigger < 0.0):
        raise ValueError(f"`--sys2-trigger` must be finite and >= 0.0, got {args.sys2_trigger}.")
    if args.system2 is not None and args.prompt is None and not args.info:
        raise ValueError("`--system2` requires `--prompt` (interactive REPL runs System-1 only).")
    eff_threads = args.threads
    if eff_threads is None and (args.device == "cpu" or (args.device == "auto" and not torch.cuda.is_available())):
        eff_threads = 1
    orig_threads = torch.get_num_threads()
    if eff_threads is not None:
        torch.set_num_threads(int(eff_threads))

    engine: CalciteV7StreamEngine | None = None
    try:
        engine, info = load_calcite_v7_runtime(
            args.ckpt,
            device=args.device,
            dtype=args.dtype,
            store_max_entries=args.ring,
            accelerate=not args.no_accel,
            cuda_graph=not args.no_cuda_graph,
        )
        if args.info:
            _print_info(info, as_json=args.json)
            return 0
        if args.prompt is not None:
            if args.system2 is not None:
                from scripts.calcite_v7_dual_system import CalciteV7DualSystemEngine

                dual = CalciteV7DualSystemEngine.from_bundle(
                    engine, args.system2, trigger_u_risk=args.sys2_trigger
                )
                out_dual = dual.respond(
                    args.prompt,
                    mode=args.sys2_mode,
                    max_new_bytes=args.max_new_bytes,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    add_bos=args.bos,
                    stop_on_eos=not args.no_eos,
                    seed=args.seed,
                    on_text=(None if args.json else (lambda s: print(s, end="", flush=True))),
                )
                if args.json:
                    print(
                        json.dumps({"runtime": info, "dual_system": out_dual}, ensure_ascii=False, indent=2),
                        flush=True,
                    )
                else:
                    print(flush=True)
                    print(
                        f"[route={out_dual['route']} | triggered={out_dual['system2_triggered']} | "
                        f"u_risk={out_dual.get('u_risk', '-')} | dual_cert={out_dual.get('dual_certified', '-')}]",
                        file=sys.stderr,
                        flush=True,
                    )
                return 0
            if args.json:
                res, _ = stream_generate(
                    engine,
                    args.prompt,
                    max_new_bytes=args.max_new_bytes,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    add_bos=args.bos,
                    stop_on_eos=not args.no_eos,
                    seed=args.seed,
                )
                print(json.dumps({"runtime": info, "generation": res}, ensure_ascii=False, indent=2), flush=True)
            else:
                res, _ = stream_generate(
                    engine,
                    args.prompt,
                    max_new_bytes=args.max_new_bytes,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    add_bos=args.bos,
                    stop_on_eos=not args.no_eos,
                    seed=args.seed,
                    on_text=lambda s: print(s, end="", flush=True),
                )
                print(flush=True)
                print(
                    f"[{res['n_gen_bytes']} B | prefill {res['prefill_ms']:.1f} ms | "
                    f"decode {res['decode_ms']:.1f} ms ({res['bytes_per_sec']:.1f} B/s) | "
                    f"RAM {res['state_ram_bytes'] / 1024.0:.2f} KB | store {res['store_n_fill']}]",
                    file=sys.stderr,
                    flush=True,
                )
            return 0
        return _run_repl(engine, info, args)
    finally:
        if engine is not None:
            engine.enable_cuda_graph(False)
        if eff_threads is not None:
            torch.set_num_threads(orig_threads)


if __name__ == "__main__":
    raise SystemExit(main())
