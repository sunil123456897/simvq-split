"""
Phase S-Infer Streaming & 2-bit LUT Runtime Benchmark (`scripts/phase_r/bench_phase_s_infer_speedup.py`).

Measures exact before/after streaming decode (`step()`, greedy `generate()`) and vectorized
`prefill()` throughput, numerical parity, and strict `O(1)` RAM invariance across 3 real
`S2_25M` models on RTX 5060 8 GB (GPU) and Ryzen 5 7500F AVX-512F (CPU):
1. Real trained `S2_25M R4_PureDP_PtrV6` (`phase_r4_s2_25m_r4_puredp_ptrv6_lm.pt`, `DensePtrV6`, `311.45 KB` 32K RAM)
2. Real trained `S2_25M Stage-2 KD 2-bit LUT` (`phase_r2b_s2_25m_stage2_kd_2bit_lut.pt`, `DensePtrV3`, `8.05 MB` weights)
3. Packed `S2_25M R4_PureDP_PtrV6` `2-bit LUT` (`8.09 MB` weights, `DensePtrV6`, packed from checkpoint #1)
"""

from __future__ import annotations

import argparse
import copy
import gc
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_v7 import (  # noqa: E402
    CalciteV7Config,
    CalciteV7LM,
    CalciteV7StreamEngine,
    accelerate_v7_lut_model,
    apply_v7_ternary_qat,
    build_calcite_v7_r4_config,
    compute_v7_state_cache_kb,
    get_fast_cpu_ops_info,
    pack_v7_model_2bit_lut,
)
from kernels.fast_packed_lut import get_lut_backend_info  # noqa: E402
from simvq_split.quant_lut import compute_2bit_lut_footprint  # noqa: E402

PHASE_R_OUT_DIR = ROOT_DIR / "benchmarks" / "phase_r_v7"
CKPT_R4_PTRV6 = PHASE_R_OUT_DIR / "phase_r4_s2_25m_r4_puredp_ptrv6_lm.pt"
CKPT_R2B_LUT = PHASE_R_OUT_DIR / "phase_r2b_s2_25m_stage2_kd_2bit_lut.pt"
DEFAULT_OUT_JSON = PHASE_R_OUT_DIR / "phase_s_infer_speedup_benchmark.json"
MAX_VRAM_MB = 5600.0

SAMPLE_TEXT = (
    "Calcite v7-Minimal Phase S-Infer benchmark: Привет мир! Tokyo 東京 2026. "
    "Vault Orion cipher -> 76NT9F6M; Sector Vega key -> 9Z4Q2L8P; "
    "Record #412 maps fox to 412#fox and oak to 819#oak. "
    "Verify strict O(1) Ring512 streaming memory and bit-exact 2-bit LUT parity.\n"
)


def _make_byte_seq(length: int, device: torch.device) -> torch.Tensor:
    raw = SAMPLE_TEXT.encode("utf-8")
    reps = (int(length) // len(raw)) + 2
    buf = (raw * reps)[: int(length)]
    return torch.tensor([[b + 3 for b in buf]], device=device, dtype=torch.long)


def _cfg_from_dict(d: dict[str, Any]) -> CalciteV7Config:
    kw: dict[str, Any] = {}
    valid_fields = set(CalciteV7Config.__dataclass_fields__.keys())
    for k, v in d.items():
        if k not in valid_fields:
            continue
        if isinstance(v, list):
            kw[k] = tuple(v)
        else:
            kw[k] = v
    return CalciteV7Config(**kw)


def _set_all_fast_kernels(model: CalciteV7LM, enabled: bool) -> None:
    flag = bool(enabled)
    model.use_fast_kernels = flag
    if hasattr(model.byte_chunker, "use_fast_kernels"):
        model.byte_chunker.use_fast_kernels = flag
    for attr in ("enc_blocks", "dec_blocks"):
        blks = getattr(model.byte_chunker, attr, None)
        if blks is not None:
            for blk in blks:
                if hasattr(blk, "use_fast_kernels"):
                    blk.use_fast_kernels = flag
    for dp in model.dp_layers:
        dp.use_fast_kernels = flag


def _cuda_cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _cuda_peak_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    assert mb <= MAX_VRAM_MB, f"VRAM peak {mb:.1f} MB exceeded WDDM cap {MAX_VRAM_MB:.1f} MB"
    return round(mb, 2)


def _load_r4_ptrv6_model(*, smoke: bool) -> tuple[CalciteV7LM, dict[str, Any]]:
    if smoke:
        cfg = build_calcite_v7_r4_config("r4_puredp_ptrv6", "S1_5M", store_max_entries=64, smoke=True)
        cfg.store_max_entries = 64
        m = CalciteV7LM(cfg).eval()
        return m, {"source": "smoke_synthetic", "tier": "S1_5M_smoke"}
    assert CKPT_R4_PTRV6.is_file(), f"Missing checkpoint: {CKPT_R4_PTRV6}"
    obj = torch.load(CKPT_R4_PTRV6, map_location="cpu", weights_only=False)
    cfg = _cfg_from_dict(obj["cfg"])
    if cfg.store_max_entries is None:
        cfg.store_max_entries = 512
    m = CalciteV7LM(cfg).eval()
    m.load_state_dict(obj["state_dict"], strict=True)
    return m, {
        "source": str(CKPT_R4_PTRV6.relative_to(ROOT_DIR)).replace("\\", "/"),
        "tier": str(obj.get("meta", {}).get("tier", "S2_25M")),
        "n_params": int(sum(p.numel() for p in m.parameters())),
    }


def _load_r2b_lut_model(*, smoke: bool) -> tuple[CalciteV7LM, dict[str, Any]]:
    if smoke:
        cfg = build_calcite_v7_r4_config("r4_puredp_ptrv6", "S1_5M", store_max_entries=64, smoke=True)
        cfg.store_max_entries = 64
        cfg.store_version = "v3"
        cfg.store_lex_dim_per_head = 24
        m = CalciteV7LM(cfg).eval()
        apply_v7_ternary_qat(m)
        m_lut = pack_v7_model_2bit_lut(m).eval()
        return m_lut, {"source": "smoke_synthetic_lut_v3", "tier": "S1_5M_smoke"}
    assert CKPT_R2B_LUT.is_file(), f"Missing checkpoint: {CKPT_R2B_LUT}"
    obj = torch.load(CKPT_R2B_LUT, map_location="cpu", weights_only=False)
    cfg = _cfg_from_dict(obj["cfg"])
    if cfg.store_max_entries is None:
        cfg.store_max_entries = 512
    m = CalciteV7LM(cfg).eval()
    apply_v7_ternary_qat(m)
    m_lut = pack_v7_model_2bit_lut(m).eval()
    m_lut.load_state_dict(obj["state_dict"], strict=True)
    return m_lut, {
        "source": str(CKPT_R2B_LUT.relative_to(ROOT_DIR)).replace("\\", "/"),
        "tier": "S2_25M",
    }


def _time_step_decode(
    engine: CalciteV7StreamEngine,
    prompt: torch.Tensor,
    step_seq: torch.Tensor,
    *,
    repeats: int,
    warmup_bytes: int,
    device_type: str,
) -> dict[str, Any]:
    n_bytes = int(step_seq.size(1))
    # Warmup (populates CUDA graphs / Triton / CPU caches)
    with torch.inference_mode():
        _, st_w = engine.prefill(prompt, return_all_logits=False)
        for t in range(min(warmup_bytes, n_bytes)):
            _, st_w = engine.step(step_seq[:, t], st_w)
    sync_if_cuda(device_type)

    bps_runs: list[float] = []
    ms_runs: list[float] = []
    n_fill_end = 0
    for _ in range(repeats):
        with torch.inference_mode():
            _, st = engine.prefill(prompt, return_all_logits=False)
            sync_if_cuda(device_type)
            t0 = time.perf_counter()
            for t in range(n_bytes):
                _, st = engine.step(step_seq[:, t], st)
            sync_if_cuda(device_type)
            dt_s = time.perf_counter() - t0
            n_fill_end = int(st.store_state.n_fill) if st.store_state is not None else 0
        bps_runs.append(n_bytes / max(dt_s, 1e-9))
        ms_runs.append((dt_s * 1000.0) / n_bytes)

    return {
        "bytes_per_sec": round(float(statistics.median(bps_runs)), 2),
        "ms_per_byte": round(float(statistics.median(ms_runs)), 4),
        "n_bytes": n_bytes,
        "prompt_len": int(prompt.size(1)),
        "store_n_fill": n_fill_end,
        "repeats": repeats,
    }


def _time_greedy_generate(
    engine: CalciteV7StreamEngine,
    prompt: torch.Tensor,
    *,
    max_new_bytes: int,
    repeats: int,
    device_type: str,
) -> dict[str, Any]:
    with torch.inference_mode():
        engine.generate(prompt, max_new_bytes=min(16, max_new_bytes), temperature=0.0)
    sync_if_cuda(device_type)

    # Measure prompt prefill overhead separately so decode-only B/s is also visible
    prefill_times: list[float] = []
    total_times: list[float] = []
    for _ in range(repeats):
        with torch.inference_mode():
            sync_if_cuda(device_type)
            tp0 = time.perf_counter()
            engine.prefill(prompt, return_all_logits=False)
            sync_if_cuda(device_type)
            prefill_times.append(time.perf_counter() - tp0)

            t0 = time.perf_counter()
            out_ids, _ = engine.generate(prompt, max_new_bytes=max_new_bytes, temperature=0.0)
            sync_if_cuda(device_type)
            total_times.append(time.perf_counter() - t0)
            assert out_ids.size(1) == prompt.size(1) + max_new_bytes

    med_total = float(statistics.median(total_times))
    med_pre = float(statistics.median(prefill_times))
    decode_s = max(med_total - med_pre, 1e-9)
    return {
        "e2e_bytes_per_sec": round(max_new_bytes / max(med_total, 1e-9), 2),
        "decode_bytes_per_sec": round(max_new_bytes / decode_s, 2),
        "e2e_ms": round(med_total * 1000.0, 2),
        "prefill_ms": round(med_pre * 1000.0, 2),
        "max_new_bytes": max_new_bytes,
        "prompt_len": int(prompt.size(1)),
    }


def _check_stream_parity(
    eng_fast: CalciteV7StreamEngine,
    eng_ref: CalciteV7StreamEngine,
    prompt: torch.Tensor,
    step_seq: torch.Tensor,
    *,
    gen_bytes: int = 24,
) -> dict[str, Any]:
    with torch.inference_mode():
        lf0, sf = eng_fast.prefill(prompt, return_all_logits=False)
        lr0, sr = eng_ref.prefill(prompt, return_all_logits=False)
        max_err = float((lf0.float() - lr0.float()).abs().max().item())
        arg_ok = int(int(lf0.argmax(-1).item()) == int(lr0.argmax(-1).item()))
        total = 1
        for t in range(step_seq.size(1)):
            lf, sf = eng_fast.step(step_seq[:, t], sf)
            lr, sr = eng_ref.step(step_seq[:, t], sr)
            max_err = max(max_err, float((lf.float() - lr.float()).abs().max().item()))
            arg_ok += int(int(lf.argmax(-1).item()) == int(lr.argmax(-1).item()))
            total += 1
        gf, _ = eng_fast.generate(prompt, max_new_bytes=gen_bytes, temperature=0.0)
        gr, _ = eng_ref.generate(prompt, max_new_bytes=gen_bytes, temperature=0.0)
        gen_exact = bool(torch.equal(gf, gr))
    return {
        "max_abs_err": float(f"{max_err:.4e}"),
        "argmax_match": round(arg_ok / float(total), 6),
        "generate_exact": gen_exact,
        "n_checked_bytes": total,
    }


def _check_o1_ram(
    model: CalciteV7LM, device: torch.device, dtype: torch.dtype, lengths: tuple[int, ...]
) -> dict[str, Any]:
    eng = CalciteV7StreamEngine(model, use_cuda_graph=False)
    mem_by_len: dict[str, int] = {}
    with torch.inference_mode():
        for ln in lengths:
            seq = _make_byte_seq(ln, device)
            _, st = eng.prefill(seq, return_all_logits=False)
            mem_by_len[str(ln)] = int(st.memory_bytes())
    vals = list(mem_by_len.values())
    formula_kb = float(
        compute_v7_state_cache_kb(
            model.cfg,
            32768,
            dtype_bytes=torch.empty((), dtype=dtype).element_size(),
            int_bytes=8,
        )
    )
    live_kb = vals[0] / 1024.0
    formula_err_kb = abs(live_kb - formula_kb)
    return {
        "memory_bytes_by_len": mem_by_len,
        "live_kb": round(live_kb, 2),
        "formula_32k_kb": round(formula_kb, 2),
        "formula_diff_kb": round(formula_err_kb, 4),
        "o1_ram_constant": (len(set(vals)) == 1) and (formula_err_kb < 0.05),
    }


def bench_config1_r4_ptrv6(
    *, smoke: bool, device: torch.device
) -> dict[str, Any]:
    print("\n=== Config 1: Real S2_25M R4_PureDP_PtrV6 (DensePtrV6) ===", flush=True)
    m_cpu, meta = _load_r4_ptrv6_model(smoke=smoke)
    prompt_len = 64 if smoke else 2560
    decode_bytes = 32 if smoke else 128
    cpu_bytes = 24 if smoke else 64
    repeats = 1 if smoke else 3
    prefill_lens = (128, 512) if smoke else (256, 4096, 32768)
    ram_lens = (64, 256) if smoke else (128, 512, 32768)

    res: dict[str, Any] = {"meta": meta, "gpu": {}, "cpu": {}, "parity": {}, "o1_ram": {}}

    # 1A. GPU FP32 parity (CG vs eager)
    _cuda_cleanup()
    m_gpu_f32 = copy.deepcopy(m_cpu).to(device=device, dtype=torch.float32).eval()
    p_par = _make_byte_seq(64, device)
    s_par = _make_byte_seq(48, device)
    res["parity"]["gpu_fp32_cg_vs_eager"] = _check_stream_parity(
        CalciteV7StreamEngine(m_gpu_f32, use_cuda_graph=True),
        CalciteV7StreamEngine(m_gpu_f32, use_cuda_graph=False),
        p_par,
        s_par,
        gen_bytes=24,
    )
    res["gpu"]["peak_alloc_mb_fp32"] = _cuda_peak_mb()
    del m_gpu_f32
    _cuda_cleanup()

    # 1B. GPU BF16 decode (eager vs CG), generate, prefill, parity, O(1) RAM
    m_gpu_bf16 = copy.deepcopy(m_cpu).to(device=device, dtype=torch.bfloat16).eval()
    prompt_g = _make_byte_seq(prompt_len, device)
    step_g = _make_byte_seq(decode_bytes, device)

    res["parity"]["gpu_bf16_cg_vs_eager"] = _check_stream_parity(
        CalciteV7StreamEngine(m_gpu_bf16, use_cuda_graph=True),
        CalciteV7StreamEngine(m_gpu_bf16, use_cuda_graph=False),
        p_par,
        s_par,
        gen_bytes=24,
    )
    res["o1_ram"] = _check_o1_ram(m_gpu_bf16, device, torch.bfloat16, ram_lens)

    eng_eag = CalciteV7StreamEngine(m_gpu_bf16, use_cuda_graph=False)
    eng_cg = CalciteV7StreamEngine(m_gpu_bf16, use_cuda_graph=True)
    bf16_eag_step = _time_step_decode(
        eng_eag, prompt_g, step_g, repeats=repeats, warmup_bytes=16, device_type="cuda"
    )
    bf16_cg_step = _time_step_decode(
        eng_cg, prompt_g, step_g, repeats=repeats, warmup_bytes=32, device_type="cuda"
    )
    bf16_eag_gen = _time_greedy_generate(
        eng_eag, prompt_g[:, :128] if prompt_len > 128 else prompt_g, max_new_bytes=decode_bytes, repeats=repeats, device_type="cuda"
    )
    bf16_cg_gen = _time_greedy_generate(
        eng_cg, prompt_g[:, :128] if prompt_len > 128 else prompt_g, max_new_bytes=decode_bytes, repeats=repeats, device_type="cuda"
    )
    res["gpu"]["bf16_step_eager"] = bf16_eag_step
    res["gpu"]["bf16_step_cuda_graph"] = bf16_cg_step
    res["gpu"]["bf16_step_speedup"] = round(
        bf16_cg_step["bytes_per_sec"] / max(bf16_eag_step["bytes_per_sec"], 1e-9), 2
    )
    res["gpu"]["bf16_generate_eager"] = bf16_eag_gen
    res["gpu"]["bf16_generate_cuda_graph"] = bf16_cg_gen
    res["gpu"]["bf16_generate_decode_speedup"] = round(
        bf16_cg_gen["decode_bytes_per_sec"] / max(bf16_eag_gen["decode_bytes_per_sec"], 1e-9), 2
    )
    eng_cg.enable_cuda_graph(False)

    # Vectorized prefill speedup (`use_fast_kernels=False` vs `True`)
    prefill_res: dict[str, Any] = {}
    for ln in prefill_lens:
        seq_p = _make_byte_seq(ln, device)
        row: dict[str, Any] = {}
        for mode_name, fk in (("unfused_eager", False), ("fast_triton", True)):
            _set_all_fast_kernels(m_gpu_bf16, fk)
            eng_p = CalciteV7StreamEngine(m_gpu_bf16, use_cuda_graph=False)
            with torch.inference_mode():
                eng_p.prefill(seq_p, return_all_logits=False)
            sync_if_cuda("cuda")
            ts = []
            for _ in range(repeats):
                with torch.inference_mode():
                    t0 = time.perf_counter()
                    eng_p.prefill(seq_p, return_all_logits=False)
                    sync_if_cuda("cuda")
                    ts.append(time.perf_counter() - t0)
            med_s = float(statistics.median(ts))
            row[mode_name] = {
                "ms": round(med_s * 1000.0, 2),
                "bytes_per_sec": round(ln / max(med_s, 1e-9), 1),
            }
        row["speedup"] = round(
            row["fast_triton"]["bytes_per_sec"] / max(row["unfused_eager"]["bytes_per_sec"], 1e-9),
            2,
        )
        prefill_res[f"L{ln}"] = row
    _set_all_fast_kernels(m_gpu_bf16, True)
    res["gpu"]["bf16_prefill"] = prefill_res
    res["gpu"]["peak_alloc_mb_bf16"] = _cuda_peak_mb()
    del m_gpu_bf16, eng_eag, eng_cg
    _cuda_cleanup()

    # 1C. CPU FP32 eager (`use_fast_kernels=False`) vs fast (`fast_cpu_ops`) at threads=1 and 6
    m_cpu_ref = copy.deepcopy(m_cpu).eval()
    _set_all_fast_kernels(m_cpu_ref, False)
    _set_all_fast_kernels(m_cpu, True)
    p_cpu_par = _make_byte_seq(48, torch.device("cpu"))
    s_cpu_par = _make_byte_seq(32, torch.device("cpu"))
    res["parity"]["cpu_fp32_fast_vs_eager"] = _check_stream_parity(
        CalciteV7StreamEngine(m_cpu),
        CalciteV7StreamEngine(m_cpu_ref),
        p_cpu_par,
        s_cpu_par,
        gen_bytes=16,
    )

    p_cpu = _make_byte_seq(min(prompt_len, 2560), torch.device("cpu"))
    s_cpu = _make_byte_seq(cpu_bytes, torch.device("cpu"))
    orig_threads = torch.get_num_threads()
    try:
        for n_th in (1, 6):
            torch.set_num_threads(n_th)
            e_r = _time_step_decode(
                CalciteV7StreamEngine(m_cpu_ref),
                p_cpu,
                s_cpu,
                repeats=1 if smoke else 2,
                warmup_bytes=8,
                device_type="cpu",
            )
            e_f = _time_step_decode(
                CalciteV7StreamEngine(m_cpu),
                p_cpu,
                s_cpu,
                repeats=1 if smoke else 2,
                warmup_bytes=12,
                device_type="cpu",
            )
            res["cpu"][f"fp32_t{n_th}_eager"] = e_r
            res["cpu"][f"fp32_t{n_th}_fast"] = e_f
            res["cpu"][f"fp32_t{n_th}_speedup"] = round(
                e_f["bytes_per_sec"] / max(e_r["bytes_per_sec"], 1e-9), 2
            )
    finally:
        torch.set_num_threads(orig_threads)

    print(
        f"  GPU BF16 step: eager={bf16_eag_step['bytes_per_sec']} -> CG={bf16_cg_step['bytes_per_sec']} B/s "
        f"({res['gpu']['bf16_step_speedup']}x), gen_dec={bf16_cg_gen['decode_bytes_per_sec']} B/s",
        flush=True,
    )
    print(
        f"  CPU FP32 t1: eager={res['cpu']['fp32_t1_eager']['bytes_per_sec']} -> "
        f"fast={res['cpu']['fp32_t1_fast']['bytes_per_sec']} B/s ({res['cpu']['fp32_t1_speedup']}x); "
        f"t6: {res['cpu']['fp32_t6_eager']['bytes_per_sec']} -> {res['cpu']['fp32_t6_fast']['bytes_per_sec']} B/s",
        flush=True,
    )
    return res


def bench_lut_config(
    label: str,
    m_lut_naive_cpu: CalciteV7LM,
    meta: dict[str, Any],
    *,
    smoke: bool,
    device: torch.device,
    include_intermediate_ablations: bool,
) -> dict[str, Any]:
    print(f"\n=== {label} ===", flush=True)
    prompt_len = 64 if smoke else 2560
    decode_bytes = 32 if smoke else 128
    cpu_bytes = 24 if smoke else 64
    repeats = 1 if smoke else 3
    ram_lens = (64, 256) if smoke else (128, 512, 32768)

    fp = compute_2bit_lut_footprint(m_lut_naive_cpu)
    res: dict[str, Any] = {
        "meta": {
            **meta,
            "lut_footprint_kb": round(float(fp["total_lut_kb"]), 2),
            "lut_footprint_mb": round(float(fp["total_lut_kb"]) / 1024.0, 2),
            "num_lut_layers": int(fp["num_lut_layers"]),
        },
        "gpu": {},
        "cpu": {},
        "parity": {},
        "o1_ram": {},
    }

    # GPU benchmarks
    _cuda_cleanup()
    m_gpu_naive = copy.deepcopy(m_lut_naive_cpu).to(device).eval()
    m_gpu_acc = accelerate_v7_lut_model(
        m_gpu_naive, backend="cuda_ext", fuse_swiglu=True, inplace=False
    )

    p_par = _make_byte_seq(64, device)
    s_par = _make_byte_seq(48, device)
    res["parity"]["gpu_lut_cg_vs_naive"] = _check_stream_parity(
        CalciteV7StreamEngine(m_gpu_acc, use_cuda_graph=True),
        CalciteV7StreamEngine(m_gpu_naive, use_cuda_graph=False),
        p_par,
        s_par,
        gen_bytes=24,
    )
    res["o1_ram"] = _check_o1_ram(m_gpu_acc, device, torch.float32, ram_lens)

    prompt_g = _make_byte_seq(prompt_len, device)
    step_g = _make_byte_seq(decode_bytes, device)
    prompt_gen = prompt_g[:, :128] if prompt_len > 128 else prompt_g

    g_naive = _time_step_decode(
        CalciteV7StreamEngine(m_gpu_naive, use_cuda_graph=False),
        prompt_g,
        step_g,
        repeats=repeats,
        warmup_bytes=12,
        device_type="cuda",
    )
    res["gpu"]["naive_packed_eager"] = g_naive

    if include_intermediate_ablations:
        g_acc_eag = _time_step_decode(
            CalciteV7StreamEngine(m_gpu_acc, use_cuda_graph=False),
            prompt_g,
            step_g,
            repeats=repeats,
            warmup_bytes=12,
            device_type="cuda",
        )
        res["gpu"]["accel_lut_eager"] = g_acc_eag

    eng_cg = CalciteV7StreamEngine(m_gpu_acc, use_cuda_graph=True)
    g_acc_cg = _time_step_decode(
        eng_cg, prompt_g, step_g, repeats=repeats, warmup_bytes=32, device_type="cuda"
    )
    g_acc_gen = _time_greedy_generate(
        eng_cg, prompt_gen, max_new_bytes=decode_bytes, repeats=repeats, device_type="cuda"
    )
    res["gpu"]["accel_lut_cuda_graph"] = g_acc_cg
    res["gpu"]["accel_lut_generate_cuda_graph"] = g_acc_gen
    res["gpu"]["step_speedup_vs_naive"] = round(
        g_acc_cg["bytes_per_sec"] / max(g_naive["bytes_per_sec"], 1e-9), 2
    )
    res["gpu"]["peak_alloc_mb"] = _cuda_peak_mb()
    eng_cg.enable_cuda_graph(False)
    del m_gpu_naive, m_gpu_acc, eng_cg
    _cuda_cleanup()

    # CPU benchmarks
    m_cpu_naive = copy.deepcopy(m_lut_naive_cpu).eval()
    _set_all_fast_kernels(m_cpu_naive, False)
    m_cpu_acc_fast = accelerate_v7_lut_model(
        m_lut_naive_cpu, backend="cpu_ext", fuse_swiglu=True, inplace=False
    )
    _set_all_fast_kernels(m_cpu_acc_fast, True)

    p_cpu_par = _make_byte_seq(48, torch.device("cpu"))
    s_cpu_par = _make_byte_seq(32, torch.device("cpu"))
    res["parity"]["cpu_lut_fast_vs_naive"] = _check_stream_parity(
        CalciteV7StreamEngine(m_cpu_acc_fast),
        CalciteV7StreamEngine(m_cpu_naive),
        p_cpu_par,
        s_cpu_par,
        gen_bytes=16,
    )

    p_cpu = _make_byte_seq(min(prompt_len, 2560), torch.device("cpu"))
    s_cpu = _make_byte_seq(cpu_bytes, torch.device("cpu"))
    orig_threads = torch.get_num_threads()
    try:
        for n_th in (1, 6):
            torch.set_num_threads(n_th)
            c_naive = _time_step_decode(
                CalciteV7StreamEngine(m_cpu_naive),
                p_cpu,
                s_cpu,
                repeats=1 if smoke else 2,
                warmup_bytes=6,
                device_type="cpu",
            )
            res["cpu"][f"t{n_th}_naive_eager"] = c_naive

            if include_intermediate_ablations:
                _set_all_fast_kernels(m_cpu_acc_fast, False)
                c_acc_only = _time_step_decode(
                    CalciteV7StreamEngine(m_cpu_acc_fast),
                    p_cpu,
                    s_cpu,
                    repeats=1 if smoke else 2,
                    warmup_bytes=8,
                    device_type="cpu",
                )
                res["cpu"][f"t{n_th}_accel_lut_only"] = c_acc_only
                _set_all_fast_kernels(m_cpu_acc_fast, True)

            c_full = _time_step_decode(
                CalciteV7StreamEngine(m_cpu_acc_fast),
                p_cpu,
                s_cpu,
                repeats=1 if smoke else 2,
                warmup_bytes=12,
                device_type="cpu",
            )
            c_gen = _time_greedy_generate(
                CalciteV7StreamEngine(m_cpu_acc_fast),
                p_cpu[:, :128] if p_cpu.size(1) > 128 else p_cpu,
                max_new_bytes=cpu_bytes,
                repeats=1 if smoke else 2,
                device_type="cpu",
            )
            res["cpu"][f"t{n_th}_accel_lut_fast_cpu_ops"] = c_full
            res["cpu"][f"t{n_th}_generate_fast_cpu_ops"] = c_gen
            res["cpu"][f"t{n_th}_speedup_vs_naive"] = round(
                c_full["bytes_per_sec"] / max(c_naive["bytes_per_sec"], 1e-9), 2
            )
    finally:
        torch.set_num_threads(orig_threads)

    print(
        f"  GPU LUT: naive={g_naive['bytes_per_sec']} -> CG={g_acc_cg['bytes_per_sec']} B/s "
        f"({res['gpu']['step_speedup_vs_naive']}x), gen_dec={g_acc_gen['decode_bytes_per_sec']} B/s",
        flush=True,
    )
    print(
        f"  CPU LUT t1: naive={res['cpu']['t1_naive_eager']['bytes_per_sec']} -> "
        f"full={res['cpu']['t1_accel_lut_fast_cpu_ops']['bytes_per_sec']} B/s ({res['cpu']['t1_speedup_vs_naive']}x); "
        f"t6: {res['cpu']['t6_naive_eager']['bytes_per_sec']} -> {res['cpu']['t6_accel_lut_fast_cpu_ops']['bytes_per_sec']} B/s",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase S-Infer Streaming & 2-bit LUT Benchmark")
    parser.add_argument("--smoke", action="store_true", help="Run fast synthetic smoke benchmark")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU is required for Phase S-Infer benchmark"
    device = torch.device("cuda")
    set_all_seeds(2026)

    out_path = args.out
    if out_path is None:
        out_path = (PHASE_R_OUT_DIR / "smoke_phase_s_infer.json") if args.smoke else DEFAULT_OUT_JSON

    try:
        import triton

        triton_ver = str(triton.__version__)
    except Exception:
        triton_ver = "unavailable"

    t_start = time.perf_counter()
    cfg1 = bench_config1_r4_ptrv6(smoke=args.smoke, device=device)

    m_r2b_lut, meta_r2b = _load_r2b_lut_model(smoke=args.smoke)
    cfg2 = bench_lut_config(
        "Config 2: Real S2_25M Stage-2 KD 2-bit LUT (DensePtrV3, 8.05 MB)",
        m_r2b_lut,
        meta_r2b,
        smoke=args.smoke,
        device=device,
        include_intermediate_ablations=True,
    )
    del m_r2b_lut
    _cuda_cleanup()

    m_r4_src, meta_r4 = _load_r4_ptrv6_model(smoke=args.smoke)
    apply_v7_ternary_qat(m_r4_src)
    m_r4_lut = pack_v7_model_2bit_lut(m_r4_src).eval()
    del m_r4_src
    cfg3 = bench_lut_config(
        "Config 3: Packed S2_25M R4_PureDP_PtrV6 2-bit LUT (DensePtrV6, 8.09 MB)",
        m_r4_lut,
        {**meta_r4, "packed_on_the_fly": True},
        smoke=args.smoke,
        device=device,
        include_intermediate_ablations=False,
    )
    del m_r4_lut
    _cuda_cleanup()

    # Check parity & O(1) RAM gates
    gates = {
        "cfg1_gpu_fp32_parity": cfg1["parity"]["gpu_fp32_cg_vs_eager"]["max_abs_err"] < 2e-5
        and cfg1["parity"]["gpu_fp32_cg_vs_eager"]["argmax_match"] == 1.0
        and cfg1["parity"]["gpu_fp32_cg_vs_eager"]["generate_exact"],
        "cfg1_gpu_bf16_parity": cfg1["parity"]["gpu_bf16_cg_vs_eager"]["max_abs_err"] < 2e-3
        and cfg1["parity"]["gpu_bf16_cg_vs_eager"]["argmax_match"] == 1.0
        and cfg1["parity"]["gpu_bf16_cg_vs_eager"]["generate_exact"],
        "cfg1_cpu_fp32_parity": cfg1["parity"]["cpu_fp32_fast_vs_eager"]["max_abs_err"] < 2e-5
        and cfg1["parity"]["cpu_fp32_fast_vs_eager"]["argmax_match"] == 1.0
        and cfg1["parity"]["cpu_fp32_fast_vs_eager"]["generate_exact"],
        "cfg1_o1_ram": bool(cfg1["o1_ram"]["o1_ram_constant"]),
        "cfg2_gpu_lut_parity": cfg2["parity"]["gpu_lut_cg_vs_naive"]["max_abs_err"] < 2e-5
        and cfg2["parity"]["gpu_lut_cg_vs_naive"]["argmax_match"] == 1.0
        and cfg2["parity"]["gpu_lut_cg_vs_naive"]["generate_exact"],
        "cfg2_cpu_lut_parity": cfg2["parity"]["cpu_lut_fast_vs_naive"]["max_abs_err"] < 2e-5
        and cfg2["parity"]["cpu_lut_fast_vs_naive"]["argmax_match"] == 1.0
        and cfg2["parity"]["cpu_lut_fast_vs_naive"]["generate_exact"],
        "cfg2_o1_ram": bool(cfg2["o1_ram"]["o1_ram_constant"]),
        "cfg3_gpu_lut_parity": cfg3["parity"]["gpu_lut_cg_vs_naive"]["max_abs_err"] < 2e-5
        and cfg3["parity"]["gpu_lut_cg_vs_naive"]["argmax_match"] == 1.0
        and cfg3["parity"]["gpu_lut_cg_vs_naive"]["generate_exact"],
        "cfg3_cpu_lut_parity": cfg3["parity"]["cpu_lut_fast_vs_naive"]["max_abs_err"] < 2e-5
        and cfg3["parity"]["cpu_lut_fast_vs_naive"]["argmax_match"] == 1.0
        and cfg3["parity"]["cpu_lut_fast_vs_naive"]["generate_exact"],
        "cfg3_o1_ram": bool(cfg3["o1_ram"]["o1_ram_constant"]),
    }

    payload: dict[str, Any] = {
        "phase": "Phase S-Infer",
        "smoke": bool(args.smoke),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "hardware": {
            "gpu_name": str(torch.cuda.get_device_name(0)),
            "cpu_platform": str(platform.processor() or platform.machine()),
            "torch_version": str(torch.__version__),
            "triton_version": triton_ver,
            "fast_cpu_ops": get_fast_cpu_ops_info(),
            "lut_backends": get_lut_backend_info(),
            "vram_cap_mb": MAX_VRAM_MB,
        },
        "configs": {
            "r4_puredp_ptrv6_real_25m": cfg1,
            "stage2_kd_2bit_lut_real_25m": cfg2,
            "r4_puredp_ptrv6_packed_2bit_lut_25m": cfg3,
        },
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }

    save_json_atomic(out_path, payload)
    print(f"\nSaved benchmark JSON to: {out_path} (all_gates_passed={payload['all_gates_passed']})", flush=True)
    assert payload["all_gates_passed"], f"One or more Phase S-Infer gates failed: {gates}"


if __name__ == "__main__":
    main()
