"""
Shared Evaluation, Sampling, Checkpointing, and Statistics Helpers (`calcite/eval_utils.py`).

Preserves the exact `Val384` / `ValMD384` (`rng(42)`, UTF-8 boundary alignment, fixed
`n_batches * batch_size = 384`) protocol for historical continuity across Phases T-W / X4+.
"""

from __future__ import annotations

from contextlib import nullcontext
import gc
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant import PackedLUT2BitLinear


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_if_cuda(device_type: str) -> None:
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def is_lut_model(model: nn.Module) -> bool:
    return any(isinstance(m, PackedLUT2BitLinear) for m in model.modules())


def amp_ctx(device: str, *, enabled: bool = True):
    if enabled and device == "cuda" and torch.cuda.is_available():
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast("cuda", dtype=dt, enabled=True)
    return nullcontext()


def cuda_cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mb(device: str) -> float:
    if device == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    return 0.0


def save_json_atomic(path: Path | str, payload: dict[str, Any]) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(dst)


def save_pt_atomic(path: Path | str, payload: dict[str, Any]) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(dst)


def load_u16_corpus(path: Path | str, max_ram_mb: int = 2048) -> np.ndarray:
    """Loads `uint16` UTF-8 binary into RAM if `<= max_ram_mb`, else read-only memmap."""
    p = Path(path)
    size_mb = float(p.stat().st_size) / (1024.0 * 1024.0)
    if size_mb <= float(max_ram_mb):
        return np.fromfile(str(p), dtype=np.uint16)
    return np.memmap(str(p), dtype=np.uint16, mode="r")


def sample_memmap_batch(
    mm: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples `uint16` byte sequences aligned to UTF-8 codepoint boundaries."""
    max_start = len(mm) - seq_len - 6
    starts = rng.integers(0, max_start, size=batch_size)
    rows = np.empty((batch_size, seq_len + 1), dtype=np.int64)
    for r_idx, st in enumerate(starts):
        s = int(st)
        for _ in range(3):
            tok_v = int(mm[s])
            if tok_v >= 3 and ((tok_v - 3) & 0xC0) == 0x80:
                s += 1
            else:
                break
        rows[r_idx] = mm[s : s + seq_len + 1]
    t = torch.from_numpy(rows)
    if device == "cuda" and torch.cuda.is_available():
        t = t.pin_memory().to(device=device, non_blocking=True)
    elif device != "cpu":
        t = t.to(device=device)
    return t[:, :-1], t[:, 1:]


@torch.inference_mode()
def eval_val_memmap_bpb(
    model: nn.Module,
    val_mm: np.ndarray,
    seq_len: int = 512,
    n_batches: int = 48,
    batch_size: int = 8,
    device: str = "cuda",
) -> float:
    """
    Evaluates BPB on `val_mm` using fixed `rng(42)`. Keep `n_batches * batch_size == 384`
    constant across tiers (`24x16`, `48x8`, `96x4`) to avoid sample-slice bias.
    """
    model.eval()
    rng = np.random.default_rng(42)
    nlls: list[torch.Tensor] = []
    use_amp = (device == "cuda") and torch.cuda.is_available() and (not is_lut_model(model))
    for _ in range(int(n_batches)):
        xb, yb = sample_memmap_batch(val_mm, int(batch_size), int(seq_len), rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg = model(xb)
        ce = F.cross_entropy(lg.float().transpose(1, 2), yb, ignore_index=0)
        nlls.append(ce.detach())
    mean_nll = float(torch.stack(nlls).mean().item())
    return round(mean_nll / math.log(2.0), 4)


@torch.inference_mode()
def eval_length_extrapolation_bpb(
    model: nn.Module,
    val_mm: np.ndarray,
    seq_len: int = 2048,
    n_batches: int = 8,
    batch_size: int = 4,
    device: str = "cuda",
) -> dict[str, float]:
    """Evaluates long-context BPB + `tail_minus_head` (`n_batches * batch_size == 32`)."""
    model.eval()
    rng = np.random.default_rng(1337)
    all_bpb: list[float] = []
    head_bpb: list[float] = []
    tail_bpb: list[float] = []
    use_amp = (device == "cuda") and torch.cuda.is_available() and (not is_lut_model(model))
    q_len = max(1, int(seq_len) // 4)
    for _ in range(int(n_batches)):
        xb, yb = sample_memmap_batch(val_mm, int(batch_size), int(seq_len), rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg = model(xb)
        loss_tok = F.cross_entropy(
            lg.float().transpose(1, 2), yb, ignore_index=0, reduction="none"
        )
        inv_ln2 = 1.0 / math.log(2.0)
        all_bpb.append(float(loss_tok.mean().item()) * inv_ln2)
        head_bpb.append(float(loss_tok[:, :q_len].mean().item()) * inv_ln2)
        tail_bpb.append(float(loss_tok[:, -q_len:].mean().item()) * inv_ln2)
    m_all = float(np.mean(all_bpb))
    m_head = float(np.mean(head_bpb))
    m_tail = float(np.mean(tail_bpb))
    return {
        "bpb": round(m_all, 4),
        "head_bpb": round(m_head, 4),
        "tail_bpb": round(m_tail, 4),
        "tail_minus_head": round(m_tail - m_head, 4),
    }


@torch.no_grad()
def probe_store_alive(
    model: nn.Module,
    val_mm: np.ndarray,
    *,
    seq_len: int = 512,
    batch_size: int = 4,
    device: str = "cuda",
) -> dict[str, Any]:
    """Probes `StoreForwardDiagnostics` (`g_copy`, `c_hit`, `write_rate`) on a fixed batch."""
    if getattr(model, "semantic_store", None) is None:
        return {"enabled": False}
    model.eval()
    rng = np.random.default_rng(777)
    xb, _ = sample_memmap_batch(val_mm, int(batch_size), int(seq_len), rng, device)
    use_amp = (device == "cuda") and torch.cuda.is_available() and (not is_lut_model(model))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        _, diag = model(xb, return_store_diag=True)
    return {
        "enabled": True,
        "g_copy_mean": round(float(diag.g_copy.float().mean().item()), 5),
        "c_hit_mean": round(float(diag.c_hit.float().mean().item()), 5),
        "write_rate_hard": round(float(diag.write_rate_hard), 4),
        "write_rate_soft": round(float(diag.write_rate_soft), 4),
        "valid_chunks_mean": round(float(diag.valid_chunks_mean), 2),
    }


def wilson_95_ci(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval in percentage points `[0, 100]`."""
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n))) / denom
    return round(max(0.0, (center - half) * 100.0), 2), round(
        min(100.0, (center + half) * 100.0), 2
    )


def mcnemar_exact_p(n10: int, n01: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs `(n10, n01)`."""
    n = int(n10) + int(n01)
    if n == 0:
        return 1.0
    k = min(int(n10), int(n01))
    cdf = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return float(min(1.0, 2.0 * cdf))
