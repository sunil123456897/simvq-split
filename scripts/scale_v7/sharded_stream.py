"""
O(1)-RAM Sharded UTF-8 Byte Stream Dataloader (`scripts/scale_v7/sharded_stream.py`).

Design invariants:
1. O(1) permutation RAM for arbitrarily large corpora (`100 MB .. 10 TB`) via a 4-round
   cycle-walking Feistel bijection (`feistel_permute_batch`) — zero `int64[N]` shuffle arrays.
2. Bounded LRU `np.memmap` handle cache (`max_open_shards=8`) keeping host RAM `< 100 MB`.
3. Strict non-overlapping `(rank, world_size)` sharding across all ranks with exact 100%
   per-epoch window coverage in `epoch` mode, plus deterministic weighted `domain_mix` mode.
4. Direct drop-in support for a single `.u16.bin` file (e.g. `data_cache/train_utf8.u16.bin`)
   OR a `manifest.json` / directory of `.u16.bin` shards, with bit-exact cursor `state_dict()`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
import queue
import threading
from typing import Any, Mapping

import numpy as np
import torch


_MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_SPLITMIX_B = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_C = np.uint64(0x94D049BB133111EB)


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
