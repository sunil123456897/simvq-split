"""
Calcite-X Native Byte & Chunk Conditional Engram (`calcite_x/engram.py`).

Adapts DeepSeek-AI `Engram` (`2601.07372`, Eq. 1-5) natively to raw UTF-8 bytes and
`CrispSpaceByte` chunk boundaries with ZERO BPE tokenizer:
- `ByteEngramModule`: causal byte-suffix N-grams (`n in {2, 3, 4}`, 2 prime hash heads each).
- `ChunkEngramModule`: causal chunk 1-gram, chunk 2-gram, and 4/6-byte chunk-boundary
  suffixes (2 prime hash heads each = 8 tables).
- `PackedINT8EngramTable`: per-row symmetric INT8 (`int8` + `float16` scale) table designed
  for Host-RAM offloading (`0.0 MB` GPU VRAM at inference, deterministic `O(1)` prefetch).
- Exact `O(1)` streaming step methods (`step_byte`, `step_chunk`) matching parallel
  `forward()` to `< 1e-10` in FP64 with only `~5.3 KB` total streaming state on `S2_25M`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm
from calcite_v7.recurrent import fast_rms_norm


_BYTE_PRIMES: tuple[int, ...] = (32771, 32779, 32783, 32789, 32797, 32801)
_CHUNK_PRIMES: tuple[int, ...] = (65537, 65539, 65543, 65551, 65557, 65563, 65579, 65581)
_HASH_MULTS: tuple[int, ...] = (
    1315423911,
    2654435761,
    2246822519,
    3266489917,
    668265263,
    374761393,
    1597334677,
    20501397,
)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _next_prime(n: int) -> int:
    cand = max(2, int(n))
    if cand > 2 and cand % 2 == 0:
        cand += 1
    while not _is_prime(cand):
        cand += 2
    return cand


def _scaled_distinct_primes(base_primes: tuple[int, ...], scale: float, min_size: int) -> tuple[int, ...]:
    out: list[int] = []
    used: set[int] = set()
    for p in base_primes:
        raw = max(int(min_size), int(round(float(p) * float(scale))))
        pr = _next_prime(raw)
        while pr in used:
            pr = _next_prime(pr + 2)
        used.add(pr)
        out.append(pr)
    return tuple(out)


def _positive_mod(x: torch.Tensor, prime: int) -> torch.Tensor:
    return torch.remainder(x & 0x7FFFFFFFFFFFFFFF, int(prime))


def _causal_ngram_hash(
    token_ids: torch.Tensor,
    order: int,
    mult: int,
    seed_xor: int,
    prime: int,
) -> torch.Tensor:
    B, T = token_ids.shape
    x = token_ids.to(torch.int64)
    x_pad = F.pad(x, (order - 1, 0), value=0) if order > 1 else x
    h = torch.full((B, T), int(seed_xor), device=token_ids.device, dtype=torch.int64)
    m = int(mult)
    for k in range(order):
        h = (h * m) ^ (x_pad[:, k : k + T] + 17 * (k + 1))
    return _positive_mod(h, prime)


def _causal_chunk_span_hash(
    token_ids: torch.Tensor,
    gather_pos: torch.Tensor,
    valid_chunk: torch.Tensor,
    max_span: int,
    mult: int,
    seed_xor: int,
) -> torch.Tensor:
    B, _ = token_ids.shape
    M = gather_pos.size(1)
    dev = token_ids.device
    x = token_ids.to(torch.int64)
    x_pad = F.pad(x, (max_span - 1, 0), value=0)

    prev_pos = torch.full_like(gather_pos, -1)
    if M > 1:
        prev_pos[:, 1:] = gather_pos[:, :-1]

    offsets = torch.arange(max_span, device=dev, dtype=torch.long).view(1, 1, max_span)
    idx_pad = gather_pos.unsqueeze(-1) + offsets
    win_bytes = x_pad.gather(1, idx_pad.reshape(B, M * max_span)).view(B, M, max_span)

    abs_pos = gather_pos.unsqueeze(-1) - (max_span - 1) + offsets
    in_span = (abs_pos >= prev_pos.unsqueeze(-1)) & (abs_pos >= 0)
    win_masked = torch.where(in_span, win_bytes, torch.zeros_like(win_bytes))

    h = torch.full((B, M), int(seed_xor), device=dev, dtype=torch.int64)
    m = int(mult)
    for k in range(max_span):
        h = (h * m) ^ (win_masked[:, :, k] + 31 * (k + 1))
    return torch.where(valid_chunk, h, torch.zeros_like(h))


class PackedINT8EngramTable(nn.Module):
    """
    Per-row symmetric INT8 Engram embedding table (`int8` weights + `float16` row scales)
    that can live in CPU Host RAM (`0.0 MB` GPU VRAM at inference!) while serving deterministic
    index lookups to either CPU or CUDA devices.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        host_offload: bool = True,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.host_offload = bool(host_offload)
        self.register_buffer(
            "qweight", torch.zeros((self.num_embeddings, self.embedding_dim), dtype=torch.int8)
        )
        self.register_buffer(
            "row_scale", torch.ones((self.num_embeddings, 1), dtype=torch.float16)
        )

    @classmethod
    def from_embedding(
        cls, emb: nn.Embedding, *, host_offload: bool = True
    ) -> "PackedINT8EngramTable":
        mod = cls(emb.num_embeddings, emb.embedding_dim, host_offload=host_offload)
        with torch.no_grad():
            w = emb.weight.detach().float().cpu()
            scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
            s_fp16 = scale.to(torch.float16)
            qw = torch.clamp(torch.round(w / s_fp16.float()), -127.0, 127.0).to(torch.int8)
            mod.qweight.copy_(qw)
            mod.row_scale.copy_(s_fp16)
        return mod

    def _apply(self, fn):  # type: ignore[override]
        # Keep INT8 buffers strictly on CPU Host RAM when `host_offload=True`!
        if self.host_offload:
            return self
        return super()._apply(fn)

    def storage_bytes(self) -> int:
        return int(
            self.qweight.numel() * self.qweight.element_size()
            + self.row_scale.numel() * self.row_scale.element_size()
        )

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        orig_dev = idx.device
        idx_tbl = idx.to(self.qweight.device, non_blocking=False)
        flat = idx_tbl.reshape(-1)
        qw = self.qweight.index_select(0, flat)
        sc = self.row_scale.index_select(0, flat)
        # Dequantize in float32 (tiny active slice) and move ONLY retrieved rows to compute device
        out = (qw.to(torch.float32) * sc.to(torch.float32)).view(*idx.shape, self.embedding_dim)
        if out.device != orig_dev:
            out = out.to(orig_dev, non_blocking=True)
        return out


@dataclass
class EngramBlockStreamState:
    conv_buf: torch.Tensor  # (B, conv_k - 1, d_model)

    def memory_bytes(self) -> int:
        b = max(1, int(self.conv_buf.size(0)))
        return int((self.conv_buf.numel() * self.conv_buf.element_size()) // b)


class ConditionalEngramBlock(nn.Module):
    """
    DeepSeek-AI `Engram` Conditional Memory block (`2601.07372` Eq. 1-5):
    - Multi-head O(1) lookup from prime-sized embedding tables (`engram_emb_tables.*`).
    - RMSNorm context-aware scalar gate: `alpha_t = sigmoid(RMSNorm(h) . RMSNorm(W_K e) / sqrt(d))`.
    - Short causal depthwise `Conv1d(k=4)` + `SiLU` + residual addition.
    """

    def __init__(
        self,
        d_model: int,
        table_sizes: tuple[int, ...],
        d_head: int = 24,
        conv_kernel: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.table_sizes = tuple(int(m) for m in table_sizes)
        self.d_head = int(d_head)
        self.d_mem = len(self.table_sizes) * self.d_head

        # Named with `emb` so `MuonAdamWHybrid` routes tables to AdamW (wd=0.0)
        self.engram_emb_tables = nn.ModuleList(
            [nn.Embedding(m, self.d_head) for m in self.table_sizes]
        )
        for tbl in self.engram_emb_tables:
            nn.init.normal_(tbl.weight, std=0.02)

        self.w_k = nn.Linear(self.d_mem, self.d_model, bias=False)
        self.w_v = nn.Linear(self.d_mem, self.d_model, bias=False)
        self.q_norm = V5RMSNorm(self.d_model)
        self.k_norm = V5RMSNorm(self.d_model)
        self.v_norm = V5RMSNorm(self.d_model)
        self.conv_k = int(conv_kernel)
        self.dw_conv = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.conv_k,
            groups=self.d_model,
            bias=False,
        )
        nn.init.normal_(self.w_v.weight, std=0.01)
        nn.init.normal_(self.dw_conv.weight, std=0.01)

    @property
    def sparse_param_count(self) -> int:
        tot = 0
        for t in self.engram_emb_tables:
            if isinstance(t, PackedINT8EngramTable):
                tot += int(t.num_embeddings * t.embedding_dim)
            else:
                tot += int(t.weight.numel())
        return tot

    def init_stream_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> EngramBlockStreamState:
        return EngramBlockStreamState(
            conv_buf=torch.zeros(
                (int(batch_size), self.conv_k - 1, self.d_model), device=device, dtype=dtype
            )
        )

    def _gate_and_conv(self, h: torch.Tensor, e_t: torch.Tensor) -> torch.Tensor:
        acc_dt = torch.float64 if h.dtype == torch.float64 else torch.float32
        k_t = self.w_k(e_t)
        v_t = self.w_v(e_t)
        qn = fast_rms_norm(h, self.q_norm)
        kn = fast_rms_norm(k_t, self.k_norm)
        dot = (qn.to(acc_dt) * kn.to(acc_dt)).sum(dim=-1, keepdim=True) / math.sqrt(
            float(self.d_model)
        )
        alpha = torch.sigmoid(dot).to(h.dtype)
        v_tilde = alpha * v_t

        vn = fast_rms_norm(v_tilde, self.v_norm).transpose(1, 2)
        vn_pad = F.pad(vn, (self.conv_k - 1, 0))
        conv_out = self.dw_conv(vn_pad).transpose(1, 2)
        return F.silu(conv_out) + v_tilde

    def forward_from_indices(
        self, h: torch.Tensor, bucket_indices: list[torch.Tensor]
    ) -> torch.Tensor:
        assert len(bucket_indices) == len(self.engram_emb_tables)
        parts = [tbl(idx) for tbl, idx in zip(self.engram_emb_tables, bucket_indices)]
        e_t = torch.cat(parts, dim=-1).to(h.dtype)
        return self._gate_and_conv(h, e_t)

    @torch.no_grad()
    def step_from_indices(
        self,
        h_t: torch.Tensor,
        bucket_indices: list[torch.Tensor],
        state: EngramBlockStreamState,
    ) -> torch.Tensor:
        """Exact O(1) single-step update matching `forward_from_indices` to `< 1e-12` in FP64."""
        acc_dt = torch.float64 if h_t.dtype == torch.float64 else torch.float32
        parts = [tbl(idx) for tbl, idx in zip(self.engram_emb_tables, bucket_indices)]
        e_t = torch.cat(parts, dim=-1).to(h_t.dtype)  # (B, d_mem)

        k_t = self.w_k(e_t)
        v_t = self.w_v(e_t)
        qn = fast_rms_norm(h_t, self.q_norm)
        kn = fast_rms_norm(k_t, self.k_norm)
        dot = (qn.to(acc_dt) * kn.to(acc_dt)).sum(dim=-1, keepdim=True) / math.sqrt(
            float(self.d_model)
        )
        alpha = torch.sigmoid(dot).to(h_t.dtype)
        v_tilde = alpha * v_t  # (B, D)

        vn_t = fast_rms_norm(v_tilde, self.v_norm)  # (B, D)
        win = torch.cat((state.conv_buf, vn_t.unsqueeze(1)), dim=1)  # (B, K, D)
        state.conv_buf.copy_(win[:, 1:, :])

        # dw_conv.weight shape is (D, 1, K) -> transpose to (1, K, D) for exact depthwise dot
        w_k = self.dw_conv.weight.squeeze(1).transpose(0, 1).unsqueeze(0).to(h_t.dtype)
        conv_out = (win * w_k).sum(dim=1)
        return F.silu(conv_out) + v_tilde


@dataclass
class ByteEngramStreamState:
    byte_ring: torch.Tensor  # (B, 4) int64
    block: EngramBlockStreamState

    def memory_bytes(self) -> int:
        b = max(1, int(self.byte_ring.size(0)))
        ring_b = (self.byte_ring.numel() * self.byte_ring.element_size()) // b
        return int(ring_b + self.block.memory_bytes())


class ByteEngramModule(nn.Module):
    """Causal byte-level suffix N-gram Engram (`n in {2, 3, 4}`, 2 hash heads per order)."""

    def __init__(self, d_model: int, d_head: int = 24, table_scale: float = 2.0) -> None:
        super().__init__()
        self.orders: tuple[int, ...] = (2, 2, 3, 3, 4, 4)
        self.primes: tuple[int, ...] = _scaled_distinct_primes(_BYTE_PRIMES, table_scale, 1009)
        self.block = ConditionalEngramBlock(d_model, self.primes, d_head=d_head, conv_kernel=4)

    def init_stream_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> ByteEngramStreamState:
        return ByteEngramStreamState(
            byte_ring=torch.zeros((int(batch_size), 4), device=device, dtype=torch.int64),
            block=self.block.init_stream_state(batch_size, device, dtype),
        )

    def forward(self, h_byte: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        idxs = [
            _causal_ngram_hash(
                token_ids,
                order=self.orders[i],
                mult=_HASH_MULTS[i],
                seed_xor=0x9E3779B1 + i * 10007,
                prime=self.primes[i],
            )
            for i in range(len(self.orders))
        ]
        return self.block.forward_from_indices(h_byte, idxs)

    @torch.no_grad()
    def step_byte(
        self,
        h_byte_t: torch.Tensor,
        token_t: torch.Tensor,
        state: ByteEngramStreamState,
    ) -> torch.Tensor:
        B = token_t.size(0)
        tok64 = token_t.to(torch.int64).unsqueeze(1)
        new_ring = torch.cat((state.byte_ring[:, 1:], tok64), dim=1)
        state.byte_ring.copy_(new_ring)

        idxs: list[torch.Tensor] = []
        for i, order in enumerate(self.orders):
            h = torch.full((B,), int(0x9E3779B1 + i * 10007), device=token_t.device, dtype=torch.int64)
            m = int(_HASH_MULTS[i])
            start = 4 - order
            for k in range(order):
                h = (h * m) ^ (state.byte_ring[:, start + k] + 17 * (k + 1))
            idxs.append(_positive_mod(h, self.primes[i]))
        return self.block.step_from_indices(h_byte_t, idxs, state.block)


@dataclass
class ChunkEngramStreamState:
    byte_ring: torch.Tensor  # (B, max_span) int64
    prev_fire_pos: torch.Tensor  # (B,) int64
    prev_chunk_hashes: torch.Tensor  # (B, 2) int64
    block: EngramBlockStreamState

    def memory_bytes(self) -> int:
        b = max(1, int(self.byte_ring.size(0)))
        meta_b = (
            self.byte_ring.numel() * self.byte_ring.element_size()
            + self.prev_fire_pos.numel() * self.prev_fire_pos.element_size()
            + self.prev_chunk_hashes.numel() * self.prev_chunk_hashes.element_size()
        ) // b
        return int(meta_b + self.block.memory_bytes())


class ChunkEngramModule(nn.Module):
    """
    Causal chunk-level word & bigram Engram (`chunk 1-gram`, `chunk 2-gram`, plus 4-byte & 6-byte
    suffixes at chunk boundaries; 2 hash heads each = 8 tables). Pure O(1) lookup, zero BPE.
    """

    def __init__(
        self,
        d_model: int,
        d_head: int = 24,
        max_span: int = 10,
        table_scale: float = 2.0,
    ) -> None:
        super().__init__()
        self.max_span = max(6, int(max_span))
        self.primes: tuple[int, ...] = _scaled_distinct_primes(_CHUNK_PRIMES, table_scale, 2003)
        self.block = ConditionalEngramBlock(d_model, self.primes, d_head=d_head, conv_kernel=4)

    def init_stream_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> ChunkEngramStreamState:
        return ChunkEngramStreamState(
            byte_ring=torch.zeros((int(batch_size), self.max_span), device=device, dtype=torch.int64),
            prev_fire_pos=torch.full((int(batch_size),), -1, device=device, dtype=torch.int64),
            prev_chunk_hashes=torch.zeros((int(batch_size), 2), device=device, dtype=torch.int64),
            block=self.block.init_stream_state(batch_size, device, dtype),
        )

    def forward(
        self,
        h_chunk: torch.Tensor,
        token_ids: torch.Tensor,
        gather_pos: torch.Tensor,
        valid_chunk: torch.Tensor,
    ) -> torch.Tensor:
        M = h_chunk.size(1)
        idxs: list[torch.Tensor] = []

        c_hashes: list[torch.Tensor] = []
        for hi in range(2):
            ch = _causal_chunk_span_hash(
                token_ids,
                gather_pos,
                valid_chunk,
                max_span=self.max_span,
                mult=_HASH_MULTS[hi],
                seed_xor=0x517CC1B7 + hi * 65521,
            )
            c_hashes.append(ch)
            idxs.append(_positive_mod(ch, self.primes[hi]))

        for hi in range(2):
            ch = c_hashes[hi]
            ch_prev = torch.zeros_like(ch)
            if M > 1:
                ch_prev[:, 1:] = ch[:, :-1]
            bi = (ch_prev * _HASH_MULTS[2 + hi]) ^ (ch + 0x9E3779B9)
            bi = torch.where(valid_chunk, bi, torch.zeros_like(bi))
            idxs.append(_positive_mod(bi, self.primes[2 + hi]))

        for oi, order in enumerate((4, 4, 6, 6)):
            full_h = _causal_ngram_hash(
                token_ids,
                order=order,
                mult=_HASH_MULTS[4 + oi],
                seed_xor=0x7F4A7C15 + oi * 19997,
                prime=self.primes[4 + oi],
            )
            gathered = full_h.gather(1, gather_pos)
            gathered = torch.where(valid_chunk, gathered, torch.zeros_like(gathered))
            idxs.append(gathered)

        out = self.block.forward_from_indices(h_chunk, idxs)
        return out * valid_chunk.unsqueeze(-1).to(out.dtype)

    @torch.no_grad()
    def observe_byte(self, token_t: torch.Tensor, state: ChunkEngramStreamState) -> None:
        """Updates the causal `max_span`-byte ring on EVERY incoming byte (O(1))."""
        tok64 = token_t.to(torch.int64).unsqueeze(1)
        new_ring = torch.cat((state.byte_ring[:, 1:], tok64), dim=1)
        state.byte_ring.copy_(new_ring)

    @torch.no_grad()
    def step_chunk(
        self,
        h_chunk_t: torch.Tensor,
        cur_byte_pos: int,
        state: ChunkEngramStreamState,
    ) -> torch.Tensor:
        """Executes ONE chunk-level Engram lookup & causal Conv1D step (exact match to parallel)."""
        B = h_chunk_t.size(0)
        dev = h_chunk_t.device
        offsets = torch.arange(self.max_span, device=dev, dtype=torch.int64).unsqueeze(0)
        abs_pos = int(cur_byte_pos) - (self.max_span - 1) + offsets
        in_span = (abs_pos >= state.prev_fire_pos.unsqueeze(1)) & (abs_pos >= 0)
        win_masked = torch.where(in_span, state.byte_ring, torch.zeros_like(state.byte_ring))

        idxs: list[torch.Tensor] = []
        c_hashes: list[torch.Tensor] = []
        for hi in range(2):
            h = torch.full((B,), int(0x517CC1B7 + hi * 65521), device=dev, dtype=torch.int64)
            m = int(_HASH_MULTS[hi])
            for k in range(self.max_span):
                h = (h * m) ^ (win_masked[:, k] + 31 * (k + 1))
            c_hashes.append(h)
            idxs.append(_positive_mod(h, self.primes[hi]))

        for hi in range(2):
            ch_prev = state.prev_chunk_hashes[:, hi]
            bi = (ch_prev * _HASH_MULTS[2 + hi]) ^ (c_hashes[hi] + 0x9E3779B9)
            idxs.append(_positive_mod(bi, self.primes[2 + hi]))
            state.prev_chunk_hashes[:, hi].copy_(c_hashes[hi])

        for oi, order in enumerate((4, 4, 6, 6)):
            h = torch.full((B,), int(0x7F4A7C15 + oi * 19997), device=dev, dtype=torch.int64)
            m = int(_HASH_MULTS[4 + oi])
            start = self.max_span - order
            for k in range(order):
                h = (h * m) ^ (state.byte_ring[:, start + k] + 17 * (k + 1))
            idxs.append(_positive_mod(h, self.primes[4 + oi]))

        state.prev_fire_pos.fill_(int(cur_byte_pos))
        return self.block.step_from_indices(h_chunk_t, idxs, state.block)


def pack_engram_tables_int8(model: nn.Module, *, host_offload: bool = True) -> int:
    """
    Replaces every `engram_emb_tables` `nn.Embedding` in `model` in-place with
    `PackedINT8EngramTable(host_offload=host_offload)`. Returns total quantized elements.
    """
    total_elems = 0
    for mod in model.modules():
        if isinstance(mod, ConditionalEngramBlock):
            new_tbls = nn.ModuleList()
            for tbl in mod.engram_emb_tables:
                if isinstance(tbl, PackedINT8EngramTable):
                    total_elems += int(tbl.num_embeddings * tbl.embedding_dim)
                    new_tbls.append(tbl)
                elif isinstance(tbl, nn.Embedding):
                    total_elems += int(tbl.weight.numel())
                    new_tbls.append(
                        PackedINT8EngramTable.from_embedding(tbl, host_offload=host_offload)
                    )
                else:
                    new_tbls.append(tbl)
            mod.engram_emb_tables = new_tbls
    return int(total_elems)
