"""
Scale Training Infrastructure for `calcite` (`calcite/training.py`):
- `O(1)`-RAM Feistel `ShardedByteStream` + `AsyncShardedPrefetcher` with cursor rewind.
- Selective activation checkpointing (`mlp` / `full`) & `torch.compile` (`fullgraph=True`,
  length-sorted microbatching, `unwrap_compiled_state_dict`).
- Multi-GPU `torchrun` DDP + whole-matrix ZeRO-1 `DistributedMuonWrapper`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import queue
import threading
from typing import Any, Mapping

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.utils.checkpoint as ckpt_utils

from .chunker import SpaceByteSSMChunker, _spacebyte_enforce_max_span_jit
from .kernels.fast_triton_ops import (
    is_fast_triton_ops_available,
    spacebyte_enforce_max_span_triton,
)
from .model import CalciteLM
from .optim import MuonAdamWHybrid
from .quant import TernaryQATLinear

V7_SPARSITY_WEIGHT: float = 1.0
_MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_SPLITMIX_B = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_C = np.uint64(0x94D049BB133111EB)


# --- O(1) Sharded Byte Stream ---

def _feistel_round_fn(r: np.ndarray, key: np.uint64, mask: np.uint64) -> np.ndarray:
    z = (r + key) & _MASK64
    z = ((z ^ (z >> np.uint64(30))) * _SPLITMIX_B) & _MASK64
    z = ((z ^ (z >> np.uint64(27))) * _SPLITMIX_C) & _MASK64
    z = z ^ (z >> np.uint64(31))
    return z & mask


def feistel_permute_batch(indices: np.ndarray, n: int, seed: int) -> np.ndarray:
    """
    Deterministic O(1)-memory bijection mapping `indices in [0, n)` onto `[0, n)`.

    Uses a 4-round balanced Feistel cipher with cycle-walking so any `n >= 1` is permuted
    bijectively with zero duplicates, 100% coverage, and zero allocation of an `N`-element table.
    """
    n_i = int(n)
    if n_i <= 0:
        raise ValueError(f"Permutation domain n must be >= 1, got {n_i}")
    idx = np.asarray(indices, dtype=np.uint64)
    if n_i == 1:
        return np.zeros(idx.shape, dtype=np.int64)

    bits = int((n_i - 1).bit_length())
    if bits % 2 != 0:
        bits += 1
    half = bits // 2
    half_u = np.uint64(half)
    half_mask = np.uint64((1 << half) - 1)

    base_i = int(seed) & 0xFFFFFFFFFFFFFFFF
    keys = [
        np.uint64((base_i + (r + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
        for r in range(4)
    ]

    x = idx.copy()
    n_u = np.uint64(n_i)
    active = np.ones(x.shape, dtype=bool)
    while True:
        cur = x[active]
        left = (cur >> half_u) & half_mask
        right = cur & half_mask
        for rk in keys:
            f_val = _feistel_round_fn(right, rk, half_mask)
            left, right = right, left ^ f_val
        cur = (left << half_u) | right
        x[active] = cur
        active = x >= n_u
        if not bool(active.any()):
            break
    return x.astype(np.int64, copy=False)


@dataclass(frozen=True)
class ShardMeta:
    shard_id: int
    path: Path
    domain: str
    n_tokens: int
    n_windows: int
    win_start: int
    win_end: int


class _BoundedMemmapCache:
    """Bounded LRU cache of read-only `uint16` memmaps so open file descriptors & RSS stay O(1)."""

    def __init__(self, max_open: int = 8) -> None:
        self.max_open = max(1, int(max_open))
        self._cache: OrderedDict[Path, np.memmap] = OrderedDict()

    @property
    def open_count(self) -> int:
        return len(self._cache)

    def get(self, path: Path) -> np.memmap:
        mm = self._cache.get(path)
        if mm is not None:
            self._cache.move_to_end(path)
            return mm
        mm = np.memmap(path, dtype=np.uint16, mode="r")
        self._cache[path] = mm
        while len(self._cache) > self.max_open:
            _, evicted = self._cache.popitem(last=False)
            if hasattr(evicted, "_mmap") and evicted._mmap is not None:
                evicted._mmap.close()
        return mm

    def close(self) -> None:
        while self._cache:
            _, mm = self._cache.popitem(last=False)
            if hasattr(mm, "_mmap") and mm._mmap is not None:
                mm._mmap.close()


def _resolve_manifest_entries(source: Path | str) -> list[dict[str, Any]]:
    src = Path(source)
    if src.is_dir():
        src = src / "manifest.json"
    if not src.is_file():
        raise FileNotFoundError(f"Shard source not found: {src}")
    if src.suffix.lower() == ".bin":
        n_bytes = int(src.stat().st_size)
        if n_bytes < 2 or (n_bytes % 2) != 0:
            raise ValueError(f"Invalid uint16 binary corpus size ({n_bytes} bytes): {src}")
        return [
            {
                "shard_id": 0,
                "path": src.resolve(),
                "domain": "default",
                "n_tokens": n_bytes // 2,
            }
        ]
    data = json.loads(src.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for i, entry in enumerate(data["shards"]):
        sp = Path(entry["path"])
        if not sp.is_absolute():
            sp = (src.parent / sp).resolve()
        if not sp.is_file():
            raise FileNotFoundError(f"Shard file listed in {src} not found: {sp}")
        n_tok = int(entry.get("n_tokens", sp.stat().st_size // 2))
        out.append(
            {
                "shard_id": int(entry.get("shard_id", i)),
                "path": sp,
                "domain": str(entry.get("domain", "default")),
                "n_tokens": n_tok,
            }
        )
    return out


class ShardedByteStream:
    """
    Deterministic sharded UTF-8 byte stream supporting single-GPU and multi-rank DDP.

    Modes:
    - `domain_weights=None` (`epoch` mode): visits every disjoint `seq_len` window across all
      shards exactly once per epoch across all `world_size` ranks (`0` overlap, `100%` coverage).
    - `domain_weights={...}` (`domain_mix` mode): samples windows per global step from each
      domain's independent O(1) Feistel stream according to normalized weights.
    """

    def __init__(
        self,
        source: Path | str,
        *,
        seq_len: int,
        global_batch_size: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 2026,
        domain_weights: Mapping[str, float] | None = None,
        max_open_shards: int = 8,
    ) -> None:
        self.source = Path(source)
        self.seq_len = int(seq_len)
        self.global_batch_size = int(global_batch_size)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)

        if self.seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {self.seq_len}")
        if self.world_size < 1 or not (0 <= self.rank < self.world_size):
            raise ValueError(f"Invalid rank={self.rank} for world_size={self.world_size}")
        if self.global_batch_size < self.world_size or (self.global_batch_size % self.world_size) != 0:
            raise ValueError(
                f"global_batch_size={self.global_batch_size} must be divisible by world_size={self.world_size}"
            )
        self.local_batch_size = self.global_batch_size // self.world_size
        self._memmaps = _BoundedMemmapCache(max_open=max_open_shards)

        raw_entries = _resolve_manifest_entries(self.source)
        self.shards: list[ShardMeta] = []
        cum = 0
        for e in raw_entries:
            n_tok = int(e["n_tokens"])
            n_win = max(0, (n_tok - 1 - (self.seq_len - 1)) // self.seq_len)
            if n_win <= 0:
                continue
            self.shards.append(
                ShardMeta(
                    shard_id=int(e["shard_id"]),
                    path=Path(e["path"]),
                    domain=str(e["domain"]),
                    n_tokens=n_tok,
                    n_windows=n_win,
                    win_start=cum,
                    win_end=cum + n_win,
                )
            )
            cum += n_win

        if cum < self.global_batch_size:
            raise ValueError(
                f"Corpus has only {cum} disjoint windows (< global_batch_size={self.global_batch_size}) "
                f"at seq_len={self.seq_len}."
            )
        self.total_windows = cum
        self.total_tokens = int(sum(s.n_tokens for s in self.shards))
        self.steps_per_epoch = self.total_windows // self.global_batch_size
        self._shard_ends = np.array([s.win_end for s in self.shards], dtype=np.int64)

        self._domain_shards: dict[str, list[ShardMeta]] = {}
        self._domain_ends: dict[str, np.ndarray] = {}
        self._domain_total_windows: dict[str, int] = {}
        for dom in sorted({s.domain for s in self.shards}):
            dom_list: list[ShardMeta] = []
            d_cum = 0
            for s in self.shards:
                if s.domain == dom:
                    dom_list.append(
                        ShardMeta(
                            shard_id=s.shard_id,
                            path=s.path,
                            domain=dom,
                            n_tokens=s.n_tokens,
                            n_windows=s.n_windows,
                            win_start=d_cum,
                            win_end=d_cum + s.n_windows,
                        )
                    )
                    d_cum += s.n_windows
            self._domain_shards[dom] = dom_list
            self._domain_ends[dom] = np.array([s.win_end for s in dom_list], dtype=np.int64)
            self._domain_total_windows[dom] = d_cum

        self.domain_weights: dict[str, float] | None = None
        self._domain_names: tuple[str, ...] = tuple(sorted(self._domain_shards.keys()))
        self._domain_probs: np.ndarray | None = None
        if domain_weights is not None:
            self.set_domain_weights(domain_weights)

        self._next_step: int = 1
        self._domain_cursors: dict[str, int] = {d: 0 for d in sorted(self._domain_shards.keys())}

    @property
    def open_shard_handles(self) -> int:
        return self._memmaps.open_count

    def set_domain_weights(self, domain_weights: Mapping[str, float]) -> None:
        if not domain_weights:
            raise ValueError("domain_weights cannot be empty.")
        cleaned: dict[str, float] = {}
        for d, w in domain_weights.items():
            if d not in self._domain_shards:
                raise KeyError(
                    f"Unknown domain `{d}` in domain_weights; available: {sorted(self._domain_shards)}"
                )
            wf = float(w)
            if wf < 0.0 or not np.isfinite(wf):
                raise ValueError(f"Invalid weight {w} for domain `{d}`")
            if wf > 0.0:
                cleaned[d] = wf
        tot = sum(cleaned.values())
        if tot <= 0.0:
            raise ValueError("Sum of domain_weights must be > 0.")
        self.domain_weights = {d: w / tot for d, w in sorted(cleaned.items())}
        self._domain_names = tuple(self.domain_weights.keys())
        self._domain_probs = np.array([self.domain_weights[d] for d in self._domain_names], dtype=np.float64)

    def _read_windows(
        self,
        shards: list[ShardMeta],
        shard_ends: np.ndarray,
        win_ids: np.ndarray,
        epoch_offset: int,
    ) -> np.ndarray:
        span = self.seq_len + 1
        buf = np.empty((len(win_ids), span), dtype=np.int64)
        s_indices = np.searchsorted(shard_ends, win_ids, side="right")
        for i, (si, wid) in enumerate(zip(s_indices.tolist(), win_ids.tolist())):
            sm = shards[si]
            local_w = wid - sm.win_start
            start_pos = epoch_offset + local_w * self.seq_len
            mm = self._memmaps.get(sm.path)
            buf[i] = mm[start_pos : start_pos + span]
        return buf

    def window_coords_at(self, global_step_1based: int) -> list[tuple[int, int]]:
        """
        Returns exact `(shard_id, start_token_pos)` for this rank at 1-based `global_step`
        in `epoch` mode (useful for coverage/disjointness verification).
        """
        if self.domain_weights is not None:
            raise RuntimeError("window_coords_at() is defined for `epoch` mode (domain_weights=None).")
        idx0 = int(global_step_1based) - 1
        if idx0 < 0:
            raise ValueError(f"global_step must be >= 1, got {global_step_1based}")
        epoch = idx0 // self.steps_per_epoch
        step_in_ep = idx0 % self.steps_per_epoch
        lo = step_in_ep * self.global_batch_size + self.rank * self.local_batch_size
        raw_idx = np.arange(lo, lo + self.local_batch_size, dtype=np.int64)
        win_ids = feistel_permute_batch(raw_idx, self.total_windows, self.seed + 100003 * epoch)
        off = (epoch * 257) % self.seq_len
        s_indices = np.searchsorted(self._shard_ends, win_ids, side="right")
        coords: list[tuple[int, int]] = []
        for si, wid in zip(s_indices.tolist(), win_ids.tolist()):
            sm = self.shards[si]
            local_w = wid - sm.win_start
            coords.append((sm.shard_id, off + local_w * self.seq_len))
        return coords

    def batch_at(
        self,
        global_step_1based: int,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Random-access deterministic batch for `epoch` mode (O(1) seek, zero RAM overhead)."""
        if self.domain_weights is not None:
            raise RuntimeError("Use next_batch() with state_dict() in `domain_mix` mode.")
        idx0 = int(global_step_1based) - 1
        if idx0 < 0:
            raise ValueError(f"global_step must be >= 1, got {global_step_1based}")
        epoch = idx0 // self.steps_per_epoch
        step_in_ep = idx0 % self.steps_per_epoch
        lo = step_in_ep * self.global_batch_size + self.rank * self.local_batch_size
        raw_idx = np.arange(lo, lo + self.local_batch_size, dtype=np.int64)
        win_ids = feistel_permute_batch(raw_idx, self.total_windows, self.seed + 100003 * epoch)
        off = (epoch * 257) % self.seq_len
        buf = self._read_windows(self.shards, self._shard_ends, win_ids, off)
        self._next_step = int(global_step_1based) + 1
        return self._to_tensors(buf, device)

    def next_batch(
        self,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advances the internal stream cursor by 1 global step and returns this rank's `(xb, yb)`."""
        step = self._next_step
        if self.domain_weights is None:
            return self.batch_at(step, device=device)

        assert self._domain_probs is not None
        rng_step = np.random.default_rng(self.seed + 104729 * step)
        dom_draws = rng_step.choice(len(self._domain_names), size=self.global_batch_size, p=self._domain_probs)
        span = self.seq_len + 1
        buf = np.empty((self.local_batch_size, span), dtype=np.int64)
        r_lo = self.rank * self.local_batch_size
        r_hi = r_lo + self.local_batch_size

        for g_pos, d_i in enumerate(dom_draws.tolist()):
            dom = self._domain_names[d_i]
            cur = self._domain_cursors[dom]
            self._domain_cursors[dom] = cur + 1
            if r_lo <= g_pos < r_hi:
                n_w = self._domain_total_windows[dom]
                dom_epoch = cur // n_w
                dom_idx = cur % n_w
                dom_seed = self.seed + 100003 * dom_epoch + 997 * (d_i + 1)
                wid = int(feistel_permute_batch(np.array([dom_idx], dtype=np.int64), n_w, dom_seed)[0])
                off = (dom_epoch * 257) % self.seq_len
                row = self._read_windows(
                    self._domain_shards[dom],
                    self._domain_ends[dom],
                    np.array([wid], dtype=np.int64),
                    off,
                )[0]
                buf[g_pos - r_lo] = row

        self._next_step = step + 1
        return self._to_tensors(buf, device)

    @staticmethod
    def _to_tensors(buf: np.ndarray, device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        dev = torch.device(device)
        t = torch.from_numpy(buf)
        if dev.type == "cuda" and torch.cuda.is_available():
            t = t.pin_memory().to(dev, non_blocking=True)
        elif dev.type != "cpu":
            t = t.to(dev)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()

    def state_dict(self) -> dict[str, Any]:
        return {
            "next_step": int(self._next_step),
            "seed": int(self.seed),
            "seq_len": int(self.seq_len),
            "global_batch_size": int(self.global_batch_size),
            "domain_weights": dict(self.domain_weights) if self.domain_weights is not None else None,
            "domain_cursors": {k: int(v) for k, v in self._domain_cursors.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._next_step = int(state["next_step"])
        saved_w = state.get("domain_weights")
        if saved_w is not None:
            self.set_domain_weights(saved_w)
        saved_c = state.get("domain_cursors") or {}
        for d in sorted(self._domain_shards.keys()):
            if d in saved_c:
                self._domain_cursors[d] = int(saved_c[d])
            else:
                self._domain_cursors.setdefault(d, 0)

    def close(self) -> None:
        self._memmaps.close()

    def __enter__(self) -> "ShardedByteStream":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class AsyncShardedPrefetcher:
    """
    Lightweight 1-thread background prefetcher over `ShardedByteStream` (overlaps disk reads
    with GPU compute and cleans up cleanly on `.close()` / context exit).
    """

    def __init__(
        self,
        stream: ShardedByteStream,
        *,
        device: str | torch.device = "cpu",
        max_prefetch: int = 2,
    ) -> None:
        self.stream = stream
        self.device = torch.device(device)
        self._last_state: dict[str, Any] = stream.state_dict()
        self._q: queue.Queue[tuple[torch.Tensor, torch.Tensor, dict[str, Any]] | BaseException | None] = (
            queue.Queue(maxsize=max(1, int(max_prefetch)))
        )
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            while not self._stop.is_set():
                xb, yb = self.stream.next_batch(device="cpu")
                snap = self.stream.state_dict()
                if self.device.type == "cuda" and torch.cuda.is_available():
                    xb = xb.pin_memory()
                    yb = yb.pin_memory()
                while not self._stop.is_set():
                    try:
                        self._q.put((xb, yb, snap), timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # pragma: no cover
            self._q.put(exc)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        item = self._q.get()
        if isinstance(item, BaseException):
            raise item
        assert item is not None
        xb, yb, snap = item
        self._last_state = snap
        if self.device.type == "cuda" and torch.cuda.is_available():
            return xb.to(self.device, non_blocking=True), yb.to(self.device, non_blocking=True)
        if self.device.type != "cpu":
            return xb.to(self.device), yb.to(self.device)
        return xb, yb

    def state_dict(self) -> dict[str, Any]:
        """Returns the exact consumer-side stream cursor (zero prefetch drift)."""
        return {
            **self._last_state,
            "domain_weights": (
                dict(self._last_state["domain_weights"])
                if self._last_state.get("domain_weights") is not None
                else None
            ),
            "domain_cursors": dict(self._last_state.get("domain_cursors") or {}),
        }

    def close(self) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=2.0)
        # Rewind underlying stream to the exact last consumed batch cursor
        self.stream.load_state_dict(self._last_state)

    def __enter__(self) -> "AsyncShardedPrefetcher":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

# --- Compile & Length-Sorted Microbatching ---

def sort_batch_by_spacebyte_chunks(
    xb: torch.Tensor,
    yb: torch.Tensor,
    *,
    max_span: int = 10,
    pad_token_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sorts batch rows by exact `SpaceByte` chunk count before slicing into microbatches.

    Eliminates `32%–43%` padding waste across variable-density UTF-8/code/CJK rows while
    preserving exact accumulated cross-entropy gradients when microbatches are weighted by `sz / B`.
    """
    B, T = xb.shape
    if B <= 2 or T <= 1:
        return xb, yb
    valid_mask = xb != int(pad_token_id)
    valid_mask[:, 0] = True
    is_cont, is_ws, is_alnum, is_punct = SpaceByteSSMChunker._byte_class_flags(xb)
    can_fire = valid_mask & (~is_cont)

    prev_ws = torch.zeros_like(is_ws)
    prev_punct = torch.zeros_like(is_punct)
    prev_ws[:, 1:] = is_ws[:, :-1]
    prev_punct[:, 1:] = is_punct[:, :-1]

    b_raw = ((is_ws & (~prev_ws)) | (prev_punct & is_alnum)) & can_fire
    b_raw[:, 0] = True
    init_run = torch.zeros((B,), device=xb.device, dtype=torch.long)
    if is_fast_triton_ops_available(xb.device):
        b_mask, _, _, _ = spacebyte_enforce_max_span_triton(
            b_raw, valid_mask, can_fire, init_run, int(max_span), True
        )
    else:
        b_mask, _, _, _ = _spacebyte_enforce_max_span_jit(
            b_raw, valid_mask, can_fire, init_run, int(max_span), True
        )
    order = torch.argsort(b_mask.long().sum(dim=1), stable=True)
    return xb.index_select(0, order), yb.index_select(0, order)


def recommended_sorted_splits(
    tier: str,
    *,
    run_store: bool = True,
    batch_size: int = 64,
) -> tuple[int, ...]:
    """
    Returns WDDM-safe sorted microbatch splits (`peak_alloc_mb <= 5.6 GB` on RTX 5060 8 GB).
    """
    b = int(batch_size)
    if b == 64:
        if tier == "S1_5M":
            return (32, 32)
        if tier == "S2_25M":
            return (32, 32) if run_store else (48, 16)
        if tier == "S3_85M":
            return (24, 24, 16)
    if b <= 16:
        return (b,)
    half = b // 2
    return (half, b - half)


def compile_v7_modules(
    model: CalciteLM,
    *,
    compile_dp: bool = True,
    compile_chunker: bool = True,
    compile_store_head: bool = True,
) -> CalciteLM:
    """
    In-place selective `torch.compile(..., dynamic=True, fullgraph=True)` of pure-tensor
    `CalciteLM` submodules (`BlockAttnRes._mix_stacked`, `GatedDeltaProductLayer._commit_core`,
    `mem_mlps`, `CausalByteSSMBlock`, `enc_mlp`/`dec_mlp`, and `DensePtr` miss/fuse head).
    """
    if not hasattr(torch, "compile"):
        return model

    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.cache_size_limit = max(
            64, int(torch._dynamo.config.cache_size_limit)
        )

    def _compile_attnres_list(mixers) -> None:
        if mixers is None:
            return
        for mixer in mixers:
            if hasattr(mixer, "_mix_stacked"):
                mixer._mix_stacked = torch.compile(  # type: ignore[method-assign]
                    mixer._mix_stacked, dynamic=True, fullgraph=True
                )

    _compile_attnres_list(getattr(model, "attnres_mixers", None))
    _compile_attnres_list(getattr(model, "attnres_pre_pass", None))
    for attr in ("attnres_pre_coda", "attnres_final"):
        m_single = getattr(model, attr, None)
        if m_single is not None and hasattr(m_single, "_mix_stacked"):
            m_single._mix_stacked = torch.compile(  # type: ignore[method-assign]
                m_single._mix_stacked, dynamic=True, fullgraph=True
            )

    if compile_dp:
        for dp in model.dp_layers:
            if hasattr(dp, "_commit_core"):
                dp._commit_core = torch.compile(  # type: ignore[method-assign]
                    dp._commit_core, dynamic=True, fullgraph=True
                )

    for i in range(len(model.mem_mlps)):
        model.mem_mlps[i] = torch.compile(  # type: ignore[assignment]
            model.mem_mlps[i], dynamic=True, fullgraph=True
        )

    for blk in model.swa_blocks:
        if hasattr(blk, "mlp"):
            blk.mlp = torch.compile(  # type: ignore[assignment]
                blk.mlp, dynamic=True, fullgraph=True
            )

    if compile_chunker:
        ch = model.byte_chunker
        for attr in ("enc_mlp", "dec_mlp"):
            mod = getattr(ch, attr, None)
            if mod is not None:
                setattr(ch, attr, torch.compile(mod, dynamic=True, fullgraph=True))
        for attr in ("enc_blocks", "dec_blocks"):
            blks = getattr(ch, attr, None)
            if blks is not None:
                for i in range(len(blks)):
                    blks[i] = torch.compile(  # type: ignore[assignment]
                        blks[i], dynamic=True, fullgraph=True
                    )

    if compile_store_head and model.semantic_store is not None:
        st = model.semantic_store
        if hasattr(st, "compute_miss_logits"):
            st.compute_miss_logits = torch.compile(  # type: ignore[method-assign]
                st.compute_miss_logits, dynamic=True, fullgraph=True
            )
        if hasattr(st, "fuse_logits"):
            st.fuse_logits = torch.compile(  # type: ignore[method-assign]
                st.fuse_logits, dynamic=True, fullgraph=True
            )

    return model


def unwrap_compiled_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extracts a clean CPU `state_dict` stripping any `._orig_mod.` keys from `torch.compile`."""
    out: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        clean_k = k.replace("._orig_mod.", ".")
        if clean_k.startswith("_orig_mod."):
            clean_k = clean_k[len("_orig_mod.") :]
        out[clean_k] = v.detach().cpu().clone()
    return out

# --- Selective Activation Checkpointing & Scale Compile ---

VALID_CKPT_MODES: tuple[str, ...] = ("none", "mlp", "full")


def _make_mlp_ckpt_forward(mlp: nn.Module, orig_fwd: Any) -> Any:
    def _ckpt_forward(x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or not mlp.training:
            return orig_fwd(x)
        return ckpt_utils.checkpoint(orig_fwd, x, use_reentrant=False)

    return _ckpt_forward


def _make_dp_ckpt_commit_core(dp: nn.Module, orig_core: Any) -> Any:
    def _ckpt_commit_core(
        x: torch.Tensor, h_lex: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not torch.is_grad_enabled() or not dp.training:
            return orig_core(x, h_lex)
        if h_lex is None:
            return ckpt_utils.checkpoint(
                lambda x_in: orig_core(x_in, None), x, use_reentrant=False
            )
        return ckpt_utils.checkpoint(orig_core, x, h_lex, use_reentrant=False)

    return _ckpt_commit_core


def disable_v7_activation_checkpointing(model: CalciteLM) -> None:
    """Restores original `forward` / `_commit_core` methods patched by checkpointing."""
    for mlp in getattr(model, "mem_mlps", ()):
        if hasattr(mlp, "_v7_orig_forward"):
            mlp.forward = mlp._v7_orig_forward  # type: ignore[method-assign]
            delattr(mlp, "_v7_orig_forward")
    for dp in getattr(model, "dp_layers", ()):
        if hasattr(dp, "_v7_orig_commit_core"):
            dp._commit_core = dp._v7_orig_commit_core  # type: ignore[method-assign]
            delattr(dp, "_v7_orig_commit_core")


def enable_v7_activation_checkpointing(
    model: CalciteLM,
    mode: str = "mlp",
) -> dict[str, int]:
    """
    Enables activation checkpointing on `CalciteLM` without altering `state_dict()` keys.
    """
    m = str(mode).lower()
    if m not in VALID_CKPT_MODES:
        raise ValueError(f"Unknown ckpt_mode `{mode}`: expected one of {VALID_CKPT_MODES}")

    disable_v7_activation_checkpointing(model)
    n_mlps = 0
    n_dps = 0

    if m in ("mlp", "full"):
        for mlp in getattr(model, "mem_mlps", ()):
            orig_fwd = mlp.forward
            mlp._v7_orig_forward = orig_fwd  # type: ignore[attr-defined]
            mlp.forward = _make_mlp_ckpt_forward(mlp, orig_fwd)  # type: ignore[method-assign]
            n_mlps += 1

    if m == "full":
        for dp in getattr(model, "dp_layers", ()):
            if hasattr(dp, "_commit_core"):
                orig_core = dp._commit_core
                dp._v7_orig_commit_core = orig_core  # type: ignore[attr-defined]
                dp._commit_core = _make_dp_ckpt_commit_core(dp, orig_core)  # type: ignore[method-assign]
                n_dps += 1

    return {"checkpointed_mlps": n_mlps, "checkpointed_dp_layers": n_dps}


def _module_has_qat(mod: nn.Module) -> bool:
    return any(isinstance(sub, TernaryQATLinear) for sub in mod.modules())


def compile_v7_for_scale(
    model: CalciteLM,
    *,
    ckpt_mode: str = "none",
    is_qat: bool = False,
    compile_qat: bool = True,
) -> dict[str, Any]:
    """
    Applies selective `torch.compile(..., dynamic=True, fullgraph=True)` safely alongside
    activation checkpointing and `TernaryQATLinear`.

    Because `quantize_ternary_weights_ls` and `quest_ternary_ste` are pure tensor ops,
    `compile_qat=True` fuses QAT linear layers cleanly unless disabled (`compile_qat=False`).
    """
    cm = str(ckpt_mode).lower()
    if cm not in VALID_CKPT_MODES:
        raise ValueError(f"Unknown ckpt_mode `{ckpt_mode}`: expected one of {VALID_CKPT_MODES}")

    allow_qat_compile = (not is_qat) or bool(compile_qat)
    info: dict[str, Any] = {
        "compiled_attnres": 0,
        "compiled_dp": 0,
        "compiled_mlps": 0,
        "compiled_chunker": 0,
        "compiled_store_head": 0,
        "ckpt_mode": cm,
        "is_qat": bool(is_qat),
        "compile_qat": bool(compile_qat),
    }
    if not hasattr(torch, "compile"):
        return info

    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.cache_size_limit = max(
            64, int(torch._dynamo.config.cache_size_limit)
        )

    # Whole-trunk single fullgraph compile for `p4b_pure_dp` when `ckpt_mode="none"`.
    # Eliminates ~32 per-microbatch CompiledFunction boundaries & fuses all O(L) BlockAttnRes sums
    # (-1.3 GB VRAM and -100+ ms/step vs per-layer compile).
    whole_trunk_compiled = False
    if (
        cm == "none"
        and getattr(model, "trunk_mode", "") == "p4b_pure_dp"
        and hasattr(model, "_forward_p4b_trunk")
        and (
            allow_qat_compile
            or (
                not any(_module_has_qat(dp) for dp in model.dp_layers)
                and not any(_module_has_qat(mlp) for mlp in model.mem_mlps)
            )
        )
    ):
        model._forward_p4b_trunk = torch.compile(  # type: ignore[method-assign]
            model._forward_p4b_trunk, dynamic=True, fullgraph=True
        )
        info["compiled_whole_trunk"] = 1
        info["compiled_attnres"] = len(getattr(model, "attnres_mixers", ()))
        info["compiled_dp"] = len(model.dp_layers)
        info["compiled_mlps"] = len(model.mem_mlps)
        whole_trunk_compiled = True

    if not whole_trunk_compiled:
        for attr in ("attnres_mixers", "attnres_pre_pass"):
            mixers = getattr(model, attr, None)
            if mixers is not None:
                for mixer in mixers:
                    if hasattr(mixer, "_mix_stacked"):
                        mixer._mix_stacked = torch.compile(  # type: ignore[method-assign]
                            mixer._mix_stacked, dynamic=True, fullgraph=True
                        )
                        info["compiled_attnres"] += 1
                    if hasattr(mixer, "_mix_with_logits"):
                        mixer._mix_with_logits = torch.compile(  # type: ignore[method-assign]
                            mixer._mix_with_logits, dynamic=True, fullgraph=True
                        )
        for attr in ("attnres_pre_coda", "attnres_final"):
            m_single = getattr(model, attr, None)
            if m_single is not None and hasattr(m_single, "_mix_stacked"):
                m_single._mix_stacked = torch.compile(  # type: ignore[method-assign]
                    m_single._mix_stacked, dynamic=True, fullgraph=True
                )
                info["compiled_attnres"] += 1

        # Compile DP commit core when not checkpointed
        if cm != "full":
            for dp in model.dp_layers:
                if hasattr(dp, "_commit_core") and (allow_qat_compile or not _module_has_qat(dp)):
                    dp._commit_core = torch.compile(  # type: ignore[method-assign]
                        dp._commit_core, dynamic=True, fullgraph=True
                    )
                    info["compiled_dp"] += 1

        # Compile mem_mlps for both `none` and `mlp` (safe under `use_reentrant=False` checkpointing)
        if cm in ("none", "mlp"):
            for i in range(len(model.mem_mlps)):
                if allow_qat_compile or not _module_has_qat(model.mem_mlps[i]):
                    model.mem_mlps[i] = torch.compile(  # type: ignore[assignment]
                        model.mem_mlps[i], dynamic=True, fullgraph=True
                    )
                    info["compiled_mlps"] += 1

    # Compile byte_chunker: fuse entire byte-level encoder/decoder paths on SpaceByte
    ch = model.byte_chunker
    if (
        hasattr(ch, "_encode_byte_core")
        and hasattr(ch, "_decode_pre_core")
        and hasattr(ch, "decode_post_mlp")
        and (allow_qat_compile or not _module_has_qat(ch))
    ):
        ch._encode_byte_core = torch.compile(  # type: ignore[method-assign]
            ch._encode_byte_core, dynamic=True, fullgraph=True
        )
        ch._decode_pre_core = torch.compile(  # type: ignore[method-assign]
            ch._decode_pre_core, dynamic=True, fullgraph=True
        )
        ch.decode_post_mlp = torch.compile(  # type: ignore[method-assign]
            ch.decode_post_mlp, dynamic=True, fullgraph=True
        )
        info["compiled_chunker"] += 3
    else:
        for attr in ("enc_mlp", "dec_mlp"):
            mod = getattr(ch, attr, None)
            if mod is not None and (allow_qat_compile or not _module_has_qat(mod)):
                setattr(ch, attr, torch.compile(mod, dynamic=True, fullgraph=True))
                info["compiled_chunker"] += 1
        for attr in ("enc_blocks", "dec_blocks"):
            blks = getattr(ch, attr, None)
            if blks is not None:
                for i in range(len(blks)):
                    if allow_qat_compile or not _module_has_qat(blks[i]):
                        blks[i] = torch.compile(  # type: ignore[assignment]
                            blks[i], dynamic=True, fullgraph=True
                        )
                        info["compiled_chunker"] += 1

    if hasattr(model, "_lm_head_from_byte"):
        model._lm_head_from_byte = torch.compile(  # type: ignore[method-assign]
            model._lm_head_from_byte, dynamic=True, fullgraph=True
        )
        info["compiled_chunker"] += 1

    # DensePtr store head is always FP16/BF16-protected (0 QAT layers)
    if model.semantic_store is not None:
        st = model.semantic_store
        if hasattr(st, "_build_batch_core"):
            st._build_batch_core = torch.compile(  # type: ignore[method-assign]
                st._build_batch_core, dynamic=True, fullgraph=True
            )
            info["compiled_store_head"] += 1
        if hasattr(st, "_read_batch_block"):
            st._read_batch_block = torch.compile(  # type: ignore[method-assign]
                st._read_batch_block, dynamic=True, fullgraph=True
            )
            info["compiled_store_head"] += 1
        if hasattr(st, "compute_miss_logits"):
            st.compute_miss_logits = torch.compile(  # type: ignore[method-assign]
                st.compute_miss_logits, dynamic=True, fullgraph=True
            )
            info["compiled_store_head"] += 1
        if hasattr(st, "fuse_logits"):
            st.fuse_logits = torch.compile(  # type: ignore[method-assign]
                st.fuse_logits, dynamic=True, fullgraph=True
            )
            info["compiled_store_head"] += 1

    return info

# --- Distributed DDP & Whole-Matrix ZeRO-1 Muon ---

@dataclass(frozen=True)
class DistContext:
    rank: int
    local_rank: int
    world_size: int
    is_distributed: bool
    backend: str
    device: torch.device

    @property
    def is_master(self) -> bool:
        return self.rank == 0


def select_dist_backend(device: torch.device) -> str:
    if device.type == "cuda" and platform.system() != "Windows" and dist.is_nccl_available():
        return "nccl"
    return "gloo"


def init_distributed(*, force_cpu: bool = False) -> DistContext:
    """
    Initializes `torch.distributed` when launched via `torchrun` (`WORLD_SIZE > 1`), or returns
    a single-process `DistContext` (`rank=0, world_size=1`) cleanly otherwise.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    use_cuda = (not force_cpu) and torch.cuda.is_available()
    if use_cuda:
        dev_idx = local_rank % max(1, torch.cuda.device_count())
        torch.cuda.set_device(dev_idx)
        device = torch.device(f"cuda:{dev_idx}")
    else:
        device = torch.device("cpu")

    if world_size <= 1:
        return DistContext(
            rank=0,
            local_rank=0,
            world_size=1,
            is_distributed=False,
            backend="none",
            device=device,
        )

    backend = select_dist_backend(device)
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return DistContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        is_distributed=True,
        backend=backend,
        device=device,
    )


def cleanup_distributed(ctx: DistContext) -> None:
    if ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def wrap_ddp(model: nn.Module, ctx: DistContext) -> nn.Module:
    if not ctx.is_distributed:
        return model
    device_ids = [ctx.device.index] if ctx.device.type == "cuda" else None
    return nn.parallel.DistributedDataParallel(
        model,
        device_ids=device_ids,
        find_unused_parameters=False,
    )


def unwrap_model(model: nn.Module) -> nn.Module:
    while isinstance(model, nn.parallel.DistributedDataParallel):
        model = model.module
    return model


def sync_any_nonfinite(flag: bool, ctx: DistContext) -> bool:
    if not ctx.is_distributed or not dist.is_initialized():
        return bool(flag)
    t = torch.tensor([1 if flag else 0], dtype=torch.int64, device=ctx.device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(int(t.item()) > 0)


def _greedy_assign_owners(params: list[nn.Parameter], world_size: int) -> list[int]:
    """Deterministic greedy load-balancing of whole 2D matrices across `world_size` ranks."""
    loads = [0] * world_size
    owners = [0] * len(params)
    order = sorted(range(len(params)), key=lambda i: (-int(params[i].numel()), i))
    for idx in order:
        r = min(range(world_size), key=lambda k: (loads[k], k))
        owners[idx] = r
        loads[r] += int(params[idx].numel())
    return owners


class DistributedMuonWrapper:
    """
    Whole-matrix ZeRO-1 wrapper around `MuonAdamWHybrid` (`0`-byte diff in `scripts/muon_opt.py`).

    Each rank keeps momentum buffers and executes Newton-Schulz orthogonalization ONLY on its
    `1/world_size` share of whole 2D matrices, then broadcasts updated weights to peers.
    `state_dict()` gathers all momentum buffers by canonical global index so checkpoints are
    100% portable across different `world_size` values (`1 <-> 2 <-> 4 <-> 8`).
    """

    def __init__(self, opt: MuonAdamWHybrid, ctx: DistContext) -> None:
        self.opt = opt
        self.ctx = ctx
        self._all_muon_params: list[nn.Parameter] = (
            list(opt.muon_group["params"]) if opt.muon_group is not None else []
        )
        self._all_trainable_params: list[nn.Parameter] = list(opt.trainable_params)
        self._owners: list[int] = (
            _greedy_assign_owners(self._all_muon_params, ctx.world_size)
            if (ctx.is_distributed and len(self._all_muon_params) > 0)
            else [0] * len(self._all_muon_params)
        )
        self._owned_global_indices: list[int] = [
            i for i, owner in enumerate(self._owners) if owner == ctx.rank
        ]

        if ctx.is_distributed and opt.muon_group is not None:
            owned_params = [self._all_muon_params[i] for i in self._owned_global_indices]
            opt.muon_group["params"] = owned_params
            opt._sync_param_groups()
            opt._rebuild_muon_buckets()

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.opt.param_groups

    @property
    def trainable_params(self) -> list[nn.Parameter]:
        # Expose ALL trainable params so `clip_grad_norm_` computes the exact global norm
        return self._all_trainable_params

    @property
    def owned_muon_count(self) -> int:
        return len(self._owned_global_indices)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.opt.zero_grad(set_to_none=set_to_none)
        if self.ctx.is_distributed:
            for p, owner in zip(self._all_muon_params, self._owners):
                if owner != self.ctx.rank:
                    if set_to_none:
                        p.grad = None
                    elif p.grad is not None:
                        p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self.opt.step()
        if self.ctx.is_distributed and self._all_muon_params:
            for p, owner in zip(self._all_muon_params, self._owners):
                dist.broadcast(p.data, src=owner)
    
    def state_dict(self) -> dict[str, Any]:
        """Returns a world-size-agnostic `MuonAdamWHybrid`-compatible state_dict on rank 0."""
        local_sd = self.opt.state_dict()
        if not self.ctx.is_distributed or not self._all_muon_params:
            return local_sd

        local_bufs = local_sd.get("muon_bufs") or {}
        global_bufs: dict[int, torch.Tensor] = {}
        for g_idx, (p, owner) in enumerate(zip(self._all_muon_params, self._owners)):
            if owner == self.ctx.rank:
                l_idx = self._owned_global_indices.index(g_idx)
                has_buf = l_idx in local_bufs
                flag = torch.tensor([1 if has_buf else 0], dtype=torch.int64, device=self.ctx.device)
                buf_t = (
                    local_bufs[l_idx].to(device=self.ctx.device, dtype=p.dtype).contiguous()
                    if has_buf
                    else torch.empty_like(p.data)
                )
            else:
                flag = torch.zeros((1,), dtype=torch.int64, device=self.ctx.device)
                buf_t = torch.empty_like(p.data)

            dist.broadcast(flag, src=owner)
            if int(flag.item()) == 1:
                dist.broadcast(buf_t, src=owner)
                if self.ctx.is_master:
                    global_bufs[g_idx] = buf_t.detach().cpu().clone()

        return {
            "adamw": local_sd.get("adamw"),
            "muon_bufs": global_bufs,
            "muon_group": local_sd.get("muon_group"),
            "muon_momentum": local_sd.get("muon_momentum", self.opt.muon_momentum),
            "ns_steps": local_sd.get("ns_steps", self.opt.ns_steps),
            "ns_schedule": local_sd.get("ns_schedule", self.opt.ns_schedule),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not self.ctx.is_distributed or not self._all_muon_params:
            self.opt.load_state_dict(state_dict)
            return

        global_bufs = state_dict.get("muon_bufs") or {}
        local_bufs: dict[int, torch.Tensor] = {}
        for l_idx, g_idx in enumerate(self._owned_global_indices):
            if g_idx in global_bufs:
                local_bufs[l_idx] = global_bufs[g_idx]
            elif str(g_idx) in global_bufs:
                local_bufs[l_idx] = global_bufs[str(g_idx)]

        remapped = dict(state_dict)
        remapped["muon_bufs"] = local_bufs
        self.opt.load_state_dict(remapped)


# Clean aliases
enable_activation_checkpointing = enable_v7_activation_checkpointing
disable_activation_checkpointing = disable_v7_activation_checkpointing
compile_for_scale = compile_v7_for_scale
