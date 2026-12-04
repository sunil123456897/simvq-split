"""
Phase T3 (`Calcite v7-Minimal`) — Post-Pretrain Dual Fork (`scripts/phase_r/run_phase_t_posttrain_25m.py`):
  - `--mode lut` (T3-A): `QuEST 2-bit LUT` Stage-2 QAT+KD Closure (`500` steps `AdamW`,
    `KL T=1.5, alpha=0.5`, `DensePtrV6Store` FP16-protected) -> physical `uint8` packing
    into `checkpoints/calcite_v7_s2_25m_ep2_2bit_lut.pt` (`~8.09 MB`), `< 1e-4` logits parity
    (`argmax=100%`), `0.0` disk round-trip, and live `Phase S-Infer` GPU/CPU streaming speed.
  - `--mode sft` (T3-B): Post-Pretrain Cognitive / Retrieval + GSM8K-train SFT + LM Replay
    (`1,200` steps from pretrained `BF16` champion, zero overlap with eval entities or GSM8K
    dev/test) -> evaluates `S5`, `Needle@512..8K`, `OV@1500..8K`, `Trap@4K..8K`, `4-shot ICL`,
    `Val`, `OW6`, and `L2048`.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import gc
import json
from pathlib import Path
import random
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
    StratifiedSystem1Batcher,
    build_disjoint_openweb_corpora,
    build_eval_bundles,
    ensure_phase_k_corpus,
    eval_cognitive_v2,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_paraphrase_suite,
    eval_val_memmap_bpb,
    eval_zero_shot_icl,
    load_gsm8k_corpora,
    load_utf8_corpus_array,
    sample_memmap_batch,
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
    compute_v7_state_cache_kb,
    pack_v7_model_2bit_lut,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_q.run_phase_q_stage2_semantic_store import (  # noqa: E402
    _sample_stage2_para_batch,
    verify_disjoint_paraphrase_data,
)
from scripts.phase_r.bench_phase_s_infer_speedup import (  # noqa: E402
    _make_byte_seq,
    _set_all_fast_kernels,
    _time_step_decode,
)
from scripts.phase_r.compile_v7 import (  # noqa: E402
    compile_v7_modules,
    recommended_sorted_splits,
    sort_batch_by_spacebyte_chunks,
    unwrap_compiled_state_dict,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import (  # noqa: E402
    PHASE_R_OUT_DIR,
    V7_SPARSITY_WEIGHT,
)
from scripts.phase_r.run_phase_r_probe5_2bit_qat import _build_adamw_for_v7  # noqa: E402
from scripts.phase_r.run_phase_t0_pretrain_velocity import (  # noqa: E402
    MAX_VRAM_MB,
    _amp_ctx,
    _cfg_from_dict,
    _check_vram_mb,
    _cuda_cleanup,
    _probe_store_alive,
)
from simvq_split.quant_lut import compute_2bit_lut_footprint  # noqa: E402

DEFAULT_TEACHER_CKPT = PHASE_R_OUT_DIR / "phase_t_s2_25m_ep2_bf16.pt"
DEFAULT_LUT_OUT_CKPT = ROOT_DIR / "checkpoints" / "calcite_v7_s2_25m_ep2_2bit_lut.pt"
DEFAULT_LUT_OUT_JSON = PHASE_R_OUT_DIR / "phase_t3a_s2_25m_2bit_lut_closure.json"
DEFAULT_SFT_OUT_CKPT = PHASE_R_OUT_DIR / "phase_t3b_s2_25m_sft_cog.pt"
DEFAULT_SFT_OUT_JSON = PHASE_R_OUT_DIR / "phase_t3b_s2_25m_sft_cog.json"
GSM8K_TRAIN_PATH = ROOT_DIR / "benchmarks" / "gsm8k" / "train.jsonl"


def _load_bf16_ckpt(path: Path, device: str, *, store_max_entries: int | None) -> tuple[CalciteV7LM, CalciteV7Config]:
    assert path.is_file(), f"Missing teacher checkpoint: {path}"
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = _cfg_from_dict(blob["cfg"])
    cfg.store_max_entries = store_max_entries
    if device == "cpu":
        cfg.use_fast_kernels = False
    model = CalciteV7LM(cfg).to(device)
    model.load_state_dict(blob["state_dict"], strict=True)
    return model, cfg


def run_mode_lut(args: argparse.Namespace) -> dict[str, Any]:
    """T3-A: Stage-2 QuEST 2-bit LUT QAT+KD Closure + Physical Packing + S-Infer Benchmark."""
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    smoke = bool(args.smoke)
    set_all_seeds(int(args.seed))
    _cuda_cleanup()

    train_bin, val_bin = ensure_phase_k_corpus(DATA_CACHE_DIR)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)
    tok = ByteBPETokenizer(merges=[])
    # `_sample_stage2_para_batch` requires `seq_len >= 512` (haystack >= 180 + 130) even in `--smoke`
    seq_len = 512
    _, eval_wins, _, _, _ = build_eval_bundles(
        ROOT_DIR, tok, n_eval=(16 if smoke else 150), seq_len=seq_len
    )

    teacher, cfg = _load_bf16_ckpt(Path(args.teacher_ckpt), device, store_max_entries=None)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = copy.deepcopy(teacher).to(device)
    for p in student.parameters():
        p.requires_grad_(True)
    n_q, n_p = apply_v7_ternary_qat(student, trust_radius=float(args.trust_radius))

    total_steps = 6 if smoke else int(args.lut_steps)
    warmup_steps = 2 if smoke else max(20, total_steps // 25)
    decay_steps = 2 if smoke else max(80, int(round(0.30 * total_steps)))
    batch_size = 16 if smoke else 64
    micro_bs = 8 if smoke else 16
    lr_peak = float(args.lut_lr)
    lr_min = lr_peak * 0.1
    kd_temp = 1.5
    kd_alpha = 0.5

    opt = _build_adamw_for_v7(student, lr=lr_peak, weight_decay=0.01, device=device)
    sched = WSDLRSchedule(
        base_lr=lr_peak,
        min_lr=lr_min,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )
    trainable_params = [p for p in student.parameters() if p.requires_grad]
    rng_data = np.random.default_rng(int(args.seed) + 5500)
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()

    print(
        f"\n=== [Phase T3-A | QuEST 2-bit LUT Stage-2 KD] teacher={Path(args.teacher_ckpt).name} "
        f"| qat_layers={n_q} protected_fp16={n_p} | steps={total_steps} | lr={lr_peak:.1e} ===",
        flush=True,
    )

    t0 = time.perf_counter()
    ce_hist: dict[int, float] = {}
    kd_hist: dict[int, float] = {}
    for step in range(1, total_steps + 1):
        student.train()
        sched.apply(opt, step)
        xb_f, yb_f = sample_memmap_batch(train_mm, batch_size, seq_len, rng_data, device)
        yb_f = torch.where(yb_f == 0, torch.full_like(yb_f, -100), yb_f)

        opt.zero_grad(set_to_none=True)
        n_acc = max(1, (batch_size + micro_bs - 1) // micro_bs)
        ce_acc = 0.0
        kd_acc = 0.0
        for st in range(0, batch_size, micro_bs):
            xb = xb_f[st : st + micro_bs]
            yb = yb_f[st : st + micro_bs]
            with torch.no_grad(), _amp_ctx(use_amp):
                lg_t = teacher(xb).float()
            with _amp_ctx(use_amp):
                lg_s = student(xb).float()
                ce = F.cross_entropy(
                    lg_s.reshape(-1, lg_s.size(-1)), yb.reshape(-1), ignore_index=-100
                )
                valid_m = (yb != -100).reshape(-1)
                ls_flat = lg_s.reshape(-1, lg_s.size(-1))[valid_m]
                lt_flat = lg_t.reshape(-1, lg_t.size(-1))[valid_m]
                log_ps = F.log_softmax(ls_flat / kd_temp, dim=-1)
                pt = F.softmax(lt_flat / kd_temp, dim=-1)
                kd = F.kl_div(log_ps, pt, reduction="batchmean") * (kd_temp * kd_temp)
                loss = (
                    (1.0 - kd_alpha) * ce
                    + kd_alpha * kd
                    + V7_SPARSITY_WEIGHT * student.get_sparsity_loss()
                ) / float(n_acc)
            loss.backward()
            ce_acc += float(ce.detach().item())
            kd_acc += float(kd.detach().item())

        gn = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        assert torch.isfinite(gn).all(), f"Non-finite grad norm at KD step {step}"
        opt.step()

        if step in (1, total_steps) or (step % max(1, total_steps // 5) == 0):
            ce_v = ce_acc / float(n_acc)
            kd_v = kd_acc / float(n_acc)
            ce_hist[step] = round(ce_v, 4)
            kd_hist[step] = round(kd_v, 4)
            print(
                f"  [T3-A KD step {step:4d}/{total_steps}] lr={sched.lr_at(step):.2e} | "
                f"ce={ce_v:.4f} | kd={kd_v:.4f} | gn={float(gn.item()):.3f} | "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    sync_if_cuda(device)
    train_sec = time.perf_counter() - t0
    peak_mb = _check_vram_mb("PhaseT3A_KD")

    del teacher, opt
    student.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Physical uint8 2-bit LUT packing + parity + strict disk round-trip
    cfg_eval = copy.deepcopy(cfg)
    cfg_eval.store_max_entries = 16 if smoke else 512
    cpu_qat = CalciteV7LM(cfg_eval).cpu().float().eval()
    cpu_qat.set_fast_kernels(False)
    apply_v7_ternary_qat(cpu_qat, trust_radius=float(args.trust_radius))
    cpu_qat.load_state_dict({k: v.detach().cpu().float() for k, v in student.state_dict().items()}, strict=True)
    packed_cpu = pack_v7_model_2bit_lut(cpu_qat).eval()
    footprint = compute_2bit_lut_footprint(packed_cpu)

    sample = "Calcite v7 Phase T3-A 2-bit LUT parity: Привет мир! 東京 2026 [Vault Orion: 76NT9F6M]. " * 3
    xb_c = torch.tensor([[b + 3 for b in sample.encode("utf-8")[:128]]], dtype=torch.long)
    with torch.no_grad():
        lg_q = cpu_qat(xb_c).float()
        lg_p = packed_cpu(xb_c).float()
    lut_max_err = float((lg_q - lg_p).abs().max().item())
    lut_argmax = float((lg_q.argmax(-1) == lg_p.argmax(-1)).float().mean().item() * 100.0)
    assert lut_max_err < 1e-4, f"PackedLUT vs QAT mismatch: {lut_max_err:.3e}"
    assert lut_argmax == 100.0, f"PackedLUT argmax={lut_argmax:.2f}%"

    cfg_eval.use_fast_kernels = True
    ckpt_dst = (
        PHASE_R_OUT_DIR / "smoke_phase_t3a_2bit_lut.pt"
        if smoke
        else Path(args.lut_out_ckpt)
    )
    ckpt_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = ckpt_dst.with_suffix(".pt.tmp")
    torch.save(
        {
            "cfg": asdict(cfg_eval),
            "packed_2bit_lut": True,
            "state_dict": {k: v.detach().cpu() for k, v in packed_cpu.state_dict().items()},
            "meta": {
                "phase": "Phase_T3A_S2_25M_2Bit_LUT_Closure",
                "teacher_ckpt": str(args.teacher_ckpt),
                "footprint": footprint,
                "lut_max_err": lut_max_err,
            },
        },
        tmp_p,
    )
    tmp_p.replace(ckpt_dst)
    ckpt_bytes = int(ckpt_dst.stat().st_size)

    # Strict disk round-trip verification
    re_blob = torch.load(ckpt_dst, map_location="cpu", weights_only=False)
    re_base = CalciteV7LM(cfg_eval).cpu().float().eval()
    re_base.set_fast_kernels(False)
    apply_v7_ternary_qat(re_base, trust_radius=float(args.trust_radius))
    re_packed = pack_v7_model_2bit_lut(re_base).eval()
    re_packed.load_state_dict(re_blob["state_dict"], strict=True)
    with torch.no_grad():
        lg_re = re_packed(xb_c).float()
    roundtrip_err = float((lg_p - lg_re).abs().max().item())
    assert roundtrip_err == 0.0, f"Disk round-trip diff={roundtrip_err:.3e}"
    del student, cpu_qat, re_base, re_packed, re_blob
    _cuda_cleanup()

    # Quick internal eval + live Phase S-Infer benchmark (GPU CUDA Graph + CPU AVX-512F)
    packed_dev = copy.deepcopy(packed_cpu).to(device).eval()
    val_bpb = float(
        eval_val_memmap_bpb(
            packed_dev, val_mm, seq_len, n_batches=(4 if smoke else 24), batch_size=(8 if smoke else 16), device=device
        )
    )
    ow6 = eval_openweb_6domains_any_byte_lm(packed_dev, eval_wins, device, batch_size=(8 if smoke else 16))
    assert float(ow6["max_mid_utf8_split_pct"]) == 0.0
    extrap = eval_length_extrapolation_bpb(
        packed_dev, val_mm, device=device, l_in=seq_len, l_ood=(256 if smoke else 2048),
        n_batches=(2 if smoke else 8), batch_size_ood=(2 if smoke else 4), reuse_l_in_bpb=val_bpb,
    )
    store_diag = _probe_store_alive(packed_dev, val_mm, seq_len, device)

    s_infer: dict[str, Any] = {
        "state_32k_kb": round(float(compute_v7_state_cache_kb(cfg_eval, 32768)), 2),
    }
    if device == "cuda":
        acc_gpu = accelerate_v7_lut_model(packed_dev, backend="cuda_ext", fuse_swiglu=True, inplace=False)
        _set_all_fast_kernels(acc_gpu, True)
        eng_gpu = CalciteV7StreamEngine(acc_gpu, use_cuda_graph=True)
        pr_len = 64 if smoke else 2400
        st_len = 16 if smoke else 256
        s_infer["gpu_cuda_graph_ring512"] = _time_step_decode(
            eng_gpu,
            _make_byte_seq(pr_len, torch.device("cuda")),
            _make_byte_seq(st_len, torch.device("cuda")),
            repeats=(1 if smoke else 3),
            warmup_bytes=(4 if smoke else 32),
            device_type="cuda",
        )
        del eng_gpu, acc_gpu
        _cuda_cleanup()

    # Single-thread CPU AVX-512F streaming benchmark
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        acc_cpu = accelerate_v7_lut_model(packed_cpu, backend="cpu_ext", fuse_swiglu=True, inplace=False)
        _set_all_fast_kernels(acc_cpu, True)
        eng_cpu = CalciteV7StreamEngine(acc_cpu, use_cuda_graph=False)
        s_infer["cpu_avx512_t1_ring512"] = _time_step_decode(
            eng_cpu,
            _make_byte_seq(64 if smoke else 2400, torch.device("cpu")),
            _make_byte_seq(16 if smoke else 128, torch.device("cpu")),
            repeats=(1 if smoke else 2),
            warmup_bytes=(4 if smoke else 16),
            device_type="cpu",
        )
        del eng_cpu, acc_cpu
    finally:
        torch.set_num_threads(prev_threads)

    del packed_dev, packed_cpu
    _cuda_cleanup()

    out_json = (
        PHASE_R_OUT_DIR / "smoke_phase_t3a_2bit_lut.json"
        if smoke
        else Path(args.lut_out_json)
    )
    payload: dict[str, Any] = {
        "phase": "Phase_T3A_S2_25M_2Bit_LUT_Closure",
        "smoke": smoke,
        "teacher_ckpt": str(args.teacher_ckpt),
        "packed_ckpt": str(ckpt_dst),
        "packed_ckpt_mb": round(ckpt_bytes / (1024.0 * 1024.0), 2),
        "footprint": footprint,
        "qat_layers": int(n_q),
        "protected_fp16_layers": int(n_p),
        "steps": int(total_steps),
        "train_sec": round(train_sec, 2),
        "peak_alloc_mb": peak_mb,
        "lut_max_err": lut_max_err,
        "lut_argmax_pct": lut_argmax,
        "disk_roundtrip_err": roundtrip_err,
        "val_bpb_384": round(val_bpb, 4),
        "ow6_bpb": round(float(ow6["mean_openweb_bpb"]), 4),
        "extrap": extrap,
        "store_diag": store_diag,
        "s_infer_live": s_infer,
        "ce_history": ce_hist,
        "kd_history": kd_hist,
    }
    save_json_atomic(out_json, payload)
    print(
        f"[Phase T3-A DONE] ckpt={ckpt_dst.name} ({payload['packed_ckpt_mb']} MiB) | "
        f"Val={payload['val_bpb_384']} | OW6={payload['ow6_bpb']} | "
        f"parity={lut_max_err:.2e} ({lut_argmax:.1f}%) | "
        f"GPU={((s_infer.get('gpu_cuda_graph_ring512') or {}).get('bytes_per_sec'))} B/s | "
        f"CPU_t1={((s_infer.get('cpu_avx512_t1_ring512') or {}).get('bytes_per_sec'))} B/s",
        flush=True,
    )
    return payload


def _load_gsm8k_train_cot(max_rows: int = 6000) -> list[tuple[list[int], list[int]]]:
    assert GSM8K_TRAIN_PATH.is_file(), f"Missing {GSM8K_TRAIN_PATH}"
    out: list[tuple[list[int], list[int]]] = []
    with open(GSM8K_TRAIN_PATH, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= max_rows:
                break
            if not line.strip():
                continue
            r = json.loads(line)
            p_ids = [b + 3 for b in f"Question: {r['question']}\nAnswer:".encode("utf-8")]
            a_ids = [b + 3 for b in f" {r['answer']}\n".encode("utf-8")]
            out.append((p_ids, a_ids))
    return out


def _sample_gsm8k_cot_batch(
    cot_pool: list[tuple[list[int], list[int]]],
    batch_n: int,
    seq_len: int,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor]:
    xb = torch.zeros((batch_n, seq_len), dtype=torch.long)
    yb = torch.full((batch_n, seq_len), -100, dtype=torch.long)
    for i in range(batch_n):
        p_ids, a_ids = cot_pool[rng.randrange(len(cot_pool))]
        full = (p_ids + a_ids)[: seq_len + 1]
        if len(full) < 2:
            continue
        L = len(full) - 1
        xb[i, :L] = torch.tensor(full[:-1], dtype=torch.long)
        # Train strictly on answer bytes (mask prompt bytes to -100)
        ans_start = max(0, len(p_ids) - 1)
        if ans_start < L:
            yb[i, ans_start:L] = torch.tensor(full[ans_start + 1 :], dtype=torch.long)
    return xb, yb


def run_mode_sft(args: argparse.Namespace) -> dict[str, Any]:
    """T3-B: Post-Pretrain Track-3B Retrieval + GSM8K-train[:6000] CoT SFT + LM Replay."""
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    smoke = bool(args.smoke)
    seed = int(args.seed)
    set_all_seeds(seed)
    _cuda_cleanup()

    verify_disjoint_paraphrase_data()
    train_bin, val_bin = ensure_phase_k_corpus(DATA_CACHE_DIR)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)
    tok = ByteBPETokenizer(merges=[])
    # `_sample_stage2_para_batch` requires `seq_len >= 512` (haystack >= 180 + 130) even in `--smoke`
    seq_len = 512
    _, eval_wins, s5_suites, ov_suites, trap_suites = build_eval_bundles(
        ROOT_DIR, tok, n_eval=(16 if smoke else 150), seq_len=seq_len
    )
    tr_docs, te_docs, tr_sents_gsm, _ = load_gsm8k_corpora(ROOT_DIR)
    train_wins, _, _, _ = build_disjoint_openweb_corpora(
        ROOT_DIR, tok, tr_docs, te_docs, seq_len=seq_len
    )
    tr_sents = tr_sents_gsm if tr_sents_gsm else []
    cot_pool = _load_gsm8k_train_cot(max_rows=(64 if smoke else 6000))

    model, cfg = _load_bf16_ckpt(Path(args.teacher_ckpt), device, store_max_entries=None)
    if device == "cuda" and (not smoke) and (not args.no_compile):
        compile_v7_modules(model, compile_dp=True, compile_chunker=True, compile_store_head=True)

    total_steps = 8 if smoke else int(args.sft_steps)
    warmup_steps = 2 if smoke else 60
    decay_steps = 3 if smoke else 300
    batch_size = 16 if smoke else 64
    lr_peak = float(args.sft_lr)
    lr_min = lr_peak * 0.1
    splits = (8, 8) if smoke else recommended_sorted_splits("S2_25M", batch_size=batch_size, run_store=True)

    opt = MuonAdamWHybrid(
        model,
        base_lr=lr_peak,
        muon_lr_mult=5.0,
        weight_decay=0.04,
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="polar4",
    )
    sched = WSDLRSchedule(
        base_lr=lr_peak,
        min_lr=lr_min,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_mode="cosine",
    )

    batcher = StratifiedSystem1Batcher(
        train_mm=train_mm, tr_docs=tr_docs, tr_sents=tr_sents,
        tok=tok, seq_len=seq_len, train_wins=train_wins, seed=seed + 613,
    )
    rng_mix = random.Random(seed + 719)
    rng_perm = np.random.default_rng(seed + 821)
    rng_lm = np.random.default_rng(seed + 929)
    rng_cot = random.Random(seed + 1031)
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()

    n_para = (batch_size * 9) // 16  # 36/64 (56.25%) Track 3B retrieval/paraphrase
    n_lm = batch_size // 4            # 16/64 (25.0%) pure LM replay
    n_cot = batch_size - n_para - n_lm  # 12/64 (18.75%) GSM8K train[:6000] CoT

    print(
        f"\n=== [Phase T3-B | Post-Pretrain Track-3B + GSM8K SFT] base={Path(args.teacher_ckpt).name} "
        f"| mix=para:{n_para}/lm:{n_lm}/cot:{n_cot} | steps={total_steps} | lr={lr_peak:.1e} ===",
        flush=True,
    )

    t0 = time.perf_counter()
    ce_hist: dict[int, float] = {}
    for step in range(1, total_steps + 1):
        model.train()
        sched.apply(opt, step)

        xb_p, yb_p = _sample_stage2_para_batch(batcher, train_mm, n_para, seq_len, rng_mix, rng_perm)
        xb_l, yb_l = sample_memmap_batch(train_mm, n_lm, seq_len, rng_lm, "cpu")
        yb_l = torch.where(yb_l == 0, torch.full_like(yb_l, -100), yb_l)
        xb_c, yb_c = _sample_gsm8k_cot_batch(cot_pool, n_cot, seq_len, rng_cot)

        xb_all = torch.cat([xb_p, xb_l, xb_c], dim=0).to(device)
        yb_all = torch.cat([yb_p, yb_l, yb_c], dim=0).to(device)
        xb_s, yb_s = sort_batch_by_spacebyte_chunks(xb_all, yb_all, max_span=cfg.max_chunk_bytes)

        opt.zero_grad(set_to_none=True)
        pos = 0
        ce_accum = 0.0
        for sz in splits:
            xb = xb_s[pos : pos + sz]
            yb = yb_s[pos : pos + sz]
            pos += sz
            w_mb = float(sz) / float(batch_size)
            with _amp_ctx(use_amp):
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
                loss = ce + V7_SPARSITY_WEIGHT * model.get_sparsity_loss()
            (loss * w_mb).backward()
            ce_accum += float(ce.detach().item()) * w_mb

        gn = torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0)
        assert torch.isfinite(gn).all(), f"Non-finite grad norm at SFT step {step}"
        opt.step()

        if step in (1, total_steps) or (step % max(1, total_steps // 6) == 0):
            ce_hist[step] = round(ce_accum, 4)
            print(
                f"  [T3-B SFT step {step:4d}/{total_steps}] lr={sched.lr_at(step):.2e} | "
                f"ce={ce_accum:.4f} | gn={float(gn.item()):.3f} | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    sync_if_cuda(device)
    train_sec = time.perf_counter() - t0
    peak_mb = _check_vram_mb("PhaseT3B_SFT")

    sd_cpu = unwrap_compiled_state_dict(model)
    del model, opt
    _cuda_cleanup()

    cfg_eval = copy.deepcopy(cfg)
    cfg_eval.store_max_entries = 16 if smoke else 512
    ckpt_dst = PHASE_R_OUT_DIR / "smoke_phase_t3b_sft.pt" if smoke else Path(args.sft_out_ckpt)
    ckpt_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = ckpt_dst.with_suffix(".pt.tmp")
    torch.save(
        {
            "cfg": asdict(cfg_eval),
            "state_dict": sd_cpu,
            "meta": {
                "phase": "Phase_T3B_S2_25M_SFT_Cog",
                "base_ckpt": str(args.teacher_ckpt),
                "steps": int(total_steps),
            },
        },
        tmp_p,
    )
    tmp_p.replace(ckpt_dst)

    m_eval = CalciteV7LM(cfg_eval).to(device)
    m_eval.load_state_dict(sd_cpu, strict=True)
    m_eval.eval()

    para_lengths = (256, 512) if smoke else (512, 1500, 4096, 8192)
    para = eval_paraphrase_suite(
        m_eval, val_mm, device=device, lengths=para_lengths,
        n_samples=(4 if smoke else 16), val_len=(4 if smoke else 8),
    )
    cog = eval_cognitive_v2(
        m_eval, tok, s5_suites, ov_suites, trap_suites, device=device, batch_size=(8 if smoke else 16)
    )
    val_bpb = float(
        eval_val_memmap_bpb(
            m_eval, val_mm, seq_len, n_batches=(4 if smoke else 24), batch_size=(8 if smoke else 16), device=device
        )
    )
    ow6 = eval_openweb_6domains_any_byte_lm(m_eval, eval_wins, device, batch_size=(8 if smoke else 16))
    assert float(ow6["max_mid_utf8_split_pct"]) == 0.0
    extrap = eval_length_extrapolation_bpb(
        m_eval, val_mm, device=device, l_in=seq_len, l_ood=(256 if smoke else 2048),
        n_batches=(2 if smoke else 8), batch_size_ood=(2 if smoke else 4), reuse_l_in_bpb=val_bpb,
    )
    icl = eval_zero_shot_icl(m_eval, device=device, n_samples=(4 if smoke else 24), k_shots=4)
    store_diag = _probe_store_alive(m_eval, val_mm, seq_len, device)

    del m_eval
    _cuda_cleanup()

    out_json = PHASE_R_OUT_DIR / "smoke_phase_t3b_sft.json" if smoke else Path(args.sft_out_json)
    s5 = cog["s5"]
    sm = para["summary_by_length"]
    l8k = sm.get("L_8192") or sm.get("L_512") or {}
    payload: dict[str, Any] = {
        "phase": "Phase_T3B_S2_25M_SFT_Cog",
        "smoke": smoke,
        "base_ckpt": str(args.teacher_ckpt),
        "sft_ckpt": str(ckpt_dst),
        "steps": int(total_steps),
        "train_sec": round(train_sec, 2),
        "peak_alloc_mb": peak_mb,
        "ce_history": ce_hist,
        "val_bpb_384": round(val_bpb, 4),
        "ow6_bpb": round(float(ow6["mean_openweb_bpb"]), 4),
        "extrap": extrap,
        "zero_shot_icl": icl,
        "store_diag": store_diag,
        "s5_summary": {
            "k2": float(s5["k2"]["exact_pct"]),
            "k4": float(s5["k4"]["exact_pct"]),
            "k8": float(s5["k8"]["exact_pct"]),
            "k16": float(s5["k16"]["exact_pct"]),
        },
        "paraphrase": para,
        "cognitive": cog,
    }
    save_json_atomic(out_json, payload)
    print(
        f"[Phase T3-B DONE] Val={payload['val_bpb_384']} | OW6={payload['ow6_bpb']} | "
        f"ICL={icl['mean_byte_acc_pct']}% | S5={payload['s5_summary']} | "
        f"Ndl@8K={l8k.get('needle_exact_pct')}% OV@8K={l8k.get('ov_new_exact_pct')}% "
        f"Trap@8K={l8k.get('trap_refusal_pct')}%",
        flush=True,
    )
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase T3 Post-Pretrain Dual Fork (2-bit LUT KD & Track-3B SFT)")
    ap.add_argument("--mode", choices=("lut", "sft", "all"), default="all")
    ap.add_argument("--teacher-ckpt", type=Path, default=DEFAULT_TEACHER_CKPT)
    ap.add_argument("--lut-out-ckpt", type=Path, default=DEFAULT_LUT_OUT_CKPT)
    ap.add_argument("--lut-out-json", type=Path, default=DEFAULT_LUT_OUT_JSON)
    ap.add_argument("--sft-out-ckpt", type=Path, default=DEFAULT_SFT_OUT_CKPT)
    ap.add_argument("--sft-out-json", type=Path, default=DEFAULT_SFT_OUT_JSON)
    ap.add_argument("--lut-steps", type=int, default=500)
    ap.add_argument("--lut-lr", type=float, default=2.0e-4)
    ap.add_argument("--trust-radius", type=float, default=1.5)
    ap.add_argument("--sft-steps", type=int, default=1200)
    ap.add_argument("--sft-lr", type=float, default=4.0e-4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode in ("lut", "all"):
        run_mode_lut(args)
    if args.mode in ("sft", "all"):
        run_mode_sft(args)


if __name__ == "__main__":
    main()
