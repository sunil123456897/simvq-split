"""
Unified Strict-O(1) Byte-Streaming Engine (`calcite/streaming.py`).

Matches full parallel `CalciteLM.forward()` to `< 1e-10` in FP64 (and `< 2e-5` in FP32/LUT)
for BOTH `Calcite v7-Minimal` (with automatic GPU CUDA-Graph + Triton & CPU AVX-512F fast
runners) and `Calcite-X` (with `ByteChunkEngram` + `DensePtrV6Store`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from .chunker import SpaceByteStreamState
from .delta_product import DeltaProductStreamState
from .dense_ptr import SemanticStoreStreamState
from .engram import ByteEngramStreamState, ChunkEngramStreamState
from .kernels.fast_stream import (
    _MinimalCPUFastRunner,
    _MinimalCUDAGraphRunner,
    is_minimal_fast_stream_eligible,
)
from .model import CalciteConfig, CalciteLM
from .primitives import fast_rms_norm


@dataclass
class CalciteStreamState:
    chunker: SpaceByteStreamState
    dp_states: List[DeltaProductStreamState]
    chunk_pos: int
    total_bytes: int
    backbone_ticks: int
    byte_engram_state: Optional[ByteEngramStreamState] = None
    chunk_engram_state: Optional[ChunkEngramStreamState] = None
    store_state: Optional[SemanticStoreStreamState] = None
    item_states: Optional[List["CalciteStreamState"]] = None

    def memory_bytes(self) -> int:
        if self.item_states is not None:
            return sum(s.memory_bytes() for s in self.item_states) // max(1, len(self.item_states))
        total = self.chunker.memory_bytes()
        for ds in self.dp_states:
            total += ds.memory_bytes()
        if self.byte_engram_state is not None:
            total += self.byte_engram_state.memory_bytes()
        if self.chunk_engram_state is not None:
            total += self.chunk_engram_state.memory_bytes()
        if self.store_state is not None:
            total += self.store_state.memory_bytes()
        return int(total)


class CalciteStreamEngine:
    """Exact `O(1)`-RAM byte-streaming engine for `CalciteLM` (v7-Minimal and Calcite-X)."""

    def __init__(self, model: CalciteLM, use_cuda_graph: bool = False) -> None:
        self.model = model
        self.cfg: CalciteConfig = model.cfg
        self.use_cuda_graph: bool = bool(use_cuda_graph)
        self._cg_runner: Optional[_MinimalCUDAGraphRunner] = None
        self._cpu_runner: Optional[_MinimalCPUFastRunner] = None

    def enable_cuda_graph(self, enabled: bool = True) -> None:
        self.use_cuda_graph = bool(enabled)
        if (not self.use_cuda_graph) and self._cg_runner is not None:
            self._cg_runner.detach_current()
            self._cg_runner = None

    def _get_cg_runner(self, state: CalciteStreamState) -> _MinimalCUDAGraphRunner:
        cur_z = state.chunker.cur_z_bar
        dev = cur_z.device
        dt = cur_z.dtype
        if (
            self._cg_runner is None
            or self._cg_runner.device != dev
            or self._cg_runner.dtype != dt
        ):
            if self._cg_runner is not None:
                self._cg_runner.detach_current()
            self._cg_runner = _MinimalCUDAGraphRunner(self.model, dev, dt)
        return self._cg_runner

    def _get_cpu_runner(self) -> _MinimalCPUFastRunner:
        if self._cpu_runner is None:
            self._cpu_runner = _MinimalCPUFastRunner(self.model)
        return self._cpu_runner

    def init_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> CalciteStreamState:
        dev = device or self.model.tok_emb.weight.device
        dt = dtype or self.model.tok_emb.weight.dtype
        with torch.inference_mode(False), torch.no_grad():
            if batch_size > 1:
                items = [self.init_state(1, dev, dt) for _ in range(batch_size)]
                first = items[0]
                return CalciteStreamState(
                    chunker=first.chunker,
                    dp_states=first.dp_states,
                    chunk_pos=0,
                    total_bytes=0,
                    backbone_ticks=0,
                    byte_engram_state=first.byte_engram_state,
                    chunk_engram_state=first.chunk_engram_state,
                    store_state=first.store_state,
                    item_states=items,
                )

            dp_states = [dp.init_stream_state(1, dev, dt) for dp in self.model.dp_layers]
            be_state = (
                self.model.byte_engram.init_stream_state(1, dev, dt)
                if self.model.byte_engram is not None
                else None
            )
            ce_state = (
                self.model.chunk_engram.init_stream_state(1, dev, dt)
                if self.model.chunk_engram is not None
                else None
            )
            store_state = (
                self.model.semantic_store.init_stream_state(1, dev, dt)
                if self.model.semantic_store is not None
                else None
            )
            return CalciteStreamState(
                chunker=self.model.byte_chunker.init_stream_state(1, dev, dt),
                dp_states=dp_states,
                chunk_pos=0,
                total_bytes=0,
                backbone_ticks=0,
                byte_engram_state=be_state,
                chunk_engram_state=ce_state,
                store_state=store_state,
                item_states=None,
            )

    @torch.no_grad()
    def _step_backbone(
        self,
        z_in_t: torch.Tensor,
        h_lex_t: torch.Tensor,
        state: CalciteStreamState,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        m = self.model
        h = z_in_t
        hist_ar: List[torch.Tensor] = [h]
        ar_idx = 0

        def _mix_ar(h_cur: torch.Tensor) -> torch.Tensor:
            nonlocal ar_idx
            if len(hist_ar) >= 2:
                h_cur = m.attnres_mixers[ar_idx](hist_ar)
                ar_idx += 1
            return h_cur

        u_w_parts: List[torch.Tensor] = []
        u_q_parts: List[torch.Tensor] = []
        for mem_i in range(m.n_layers):
            if mem_i == 1 and m.chunk_engram is not None and state.chunk_engram_state is not None:
                h = h + m.chunk_engram.step_chunk(h, state.total_bytes, state.chunk_engram_state)
                hist_ar[-1] = h

            h = _mix_ar(h)
            dp_layer = m.dp_layers[mem_i]
            h = h + dp_layer.step(
                fast_rms_norm(h, m.dp_norms[mem_i]), h_lex_t, state.dp_states[mem_i]
            )
            if dp_layer.last_write_surprise is not None:
                u_w_parts.append(dp_layer.last_write_surprise[:, 0].mean(dim=-1))
            if dp_layer.last_query_surprise is not None:
                u_q_parts.append(dp_layer.last_query_surprise[:, 0].mean(dim=-1))
            hist_ar.append(h)

            h = _mix_ar(h)
            h = h + m.mem_mlps[mem_i](fast_rms_norm(h, m.mem_mlp_norms[mem_i]))
            hist_ar.append(h)

        h = _mix_ar(h)
        state.chunk_pos += 1
        state.backbone_ticks += 1
        u_w_t = torch.stack(u_w_parts, dim=-1) if u_w_parts else None
        u_q_t = torch.stack(u_q_parts, dim=-1) if u_q_parts else None
        return h, u_w_t, u_q_t

    @torch.no_grad()
    def step(
        self,
        token_t: torch.Tensor,
        state: CalciteStreamState,
    ) -> Tuple[torch.Tensor, CalciteStreamState]:
        """Consumes ONE byte `(B,)` and returns `(logits_t, state)`."""
        if token_t.ndim == 0:
            token_t = token_t.unsqueeze(0)
        B = token_t.size(0)
        if state.item_states is not None:
            outs: List[torch.Tensor] = []
            for b in range(B):
                lg_b, _ = self.step(token_t[b : b + 1], state.item_states[b])
                outs.append(lg_b)
            state.total_bytes = state.item_states[0].total_bytes
            state.backbone_ticks = sum(s.backbone_ticks for s in state.item_states)
            state.chunk_pos = max(s.chunk_pos for s in state.item_states)
            return torch.cat(outs, dim=0), state

        m = self.model
        was_training = m.training
        if was_training:
            m.train(False)
        try:
            dev_type = state.chunker.cur_z_bar.device.type
            if dev_type == "cuda":
                if self.use_cuda_graph and is_minimal_fast_stream_eligible(
                    m, state, device_type="cuda"
                ):
                    logits_t = self._get_cg_runner(state).step_tensor(token_t, state)
                    return logits_t, state
            elif dev_type == "cpu":
                if is_minimal_fast_stream_eligible(m, state, device_type="cpu"):
                    logits_t = self._get_cpu_runner().step_tensor(token_t, state)
                    return logits_t, state

            ch = m.byte_chunker
            e_tok_t = m.tok_emb(token_t)
            fire_t, p_t, h_byte_t, c_norm_t, win8_t, offset_t, _ = ch.encode_byte_step(
                token_t, e_tok_t, state.chunker, compute_lex=False
            )
            if m.chunk_engram is not None and state.chunk_engram_state is not None:
                m.chunk_engram.observe_byte(token_t, state.chunk_engram_state)
            if m.semantic_store is not None and state.store_state is not None:
                m.semantic_store.push_byte_step(token_t, h_byte_t, state.store_state)

            if bool(fire_t[0].item()):
                h_lex_t = ch.compute_lex_from_win8(win8_t)
                z_hat_new, u_w_t, u_q_t = self._step_backbone(h_byte_t, h_lex_t, state)
                if (
                    m.semantic_store is not None
                    and state.store_state is not None
                    and u_w_t is not None
                    and u_q_t is not None
                ):
                    m.semantic_store.write_chunk_step(
                        z_hat_new,
                        u_w_t,
                        u_q_t,
                        state.chunk_pos - 1,
                        state.total_bytes,
                        state.store_state,
                    )
            else:
                z_hat_new = None

            dec_pre_t = ch.decode_byte_step_pre_mlp(
                z_hat_new, fire_t, p_t, h_byte_t, c_norm_t, offset_t, state.chunker
            )
            engram_byte_t = (
                m.byte_engram.step_byte(dec_pre_t, token_t, state.byte_engram_state)
                if (m.byte_engram is not None and state.byte_engram_state is not None)
                else None
            )

            if m.semantic_store is not None and state.store_state is not None:
                mem_res_t, copy_probs_t, c_hit_t, g_copy_t = m.semantic_store.read_byte_step(
                    dec_pre_t,
                    state.chunk_pos - 1,
                    state.total_bytes,
                    state.store_state,
                    m.tok_emb.weight,
                )
                dec_fused_t = dec_pre_t + mem_res_t
                if engram_byte_t is not None:
                    dec_fused_t = dec_fused_t + engram_byte_t
                h_dec_t = ch.decode_byte_step_post_mlp(dec_fused_t)
                lm_logits_t = m._lm_head_from_byte(h_dec_t)
                miss_logits_t = m.semantic_store.compute_miss_logits(dec_pre_t, c_hit_t, g_copy_t)
                logits_t = m.semantic_store.fuse_logits(
                    lm_logits_t, copy_probs_t, c_hit_t, g_copy_t, miss_logits=miss_logits_t
                )
            else:
                dec_fused_t = (
                    dec_pre_t + engram_byte_t if engram_byte_t is not None else dec_pre_t
                )
                h_dec_t = ch.decode_byte_step_post_mlp(dec_fused_t)
                logits_t = m._lm_head_from_byte(h_dec_t)

            state.total_bytes += 1
            if state.store_state is not None:
                state.store_state.byte_pos = state.total_bytes
            return logits_t, state
        finally:
            if was_training:
                m.train(True)

    @torch.no_grad()
    def _prefill_vectorized_b1(
        self,
        token_ids: torch.Tensor,
        state: CalciteStreamState,
        return_all_logits: bool,
    ) -> Tuple[torch.Tensor, CalciteStreamState]:
        """Vectorized fresh-state prefill for `v7-Minimal` (no Engram)."""
        m = self.model
        ch = m.byte_chunker
        B, T = token_ids.shape
        assert B == 1

        was_training = m.training
        if was_training:
            m.train(False)
        try:
            e_tok = m.tok_emb(token_ids)
            z_in, h_lex_chunk, ctx = ch.prefill_encode_with_state(e_tok, token_ids, state.chunker)
            M_valid = z_in.size(1)

            h = z_in
            hist_ar: List[torch.Tensor] = [h]
            ar_idx = 0

            def _mix_ar(h_cur: torch.Tensor) -> torch.Tensor:
                nonlocal ar_idx
                if len(hist_ar) >= 2:
                    h_cur = m.attnres_mixers[ar_idx](hist_ar)
                    ar_idx += 1
                return h_cur

            for mem_i in range(m.n_layers):
                h = _mix_ar(h)
                dp_layer = m.dp_layers[mem_i]
                h = h + dp_layer.prefill_with_state(
                    m.dp_norms[mem_i](h), h_lex_chunk, state.dp_states[mem_i]
                )
                hist_ar.append(h)
                h = _mix_ar(h)
                h = h + m.mem_mlps[mem_i](m.mem_mlp_norms[mem_i](h))
                hist_ar.append(h)
            h = _mix_ar(h)

            state.chunk_pos += M_valid
            state.backbone_ticks += M_valid

            q_surps = [
                dp.last_query_surprise.mean(dim=-1)
                for dp in m.dp_layers
                if dp.last_query_surprise is not None
            ]
            w_surps = [
                dp.last_write_surprise.mean(dim=-1)
                for dp in m.dp_layers
                if dp.last_write_surprise is not None
            ]

            dec_pre = ch.prefill_decode_pre_mlp_with_state(h, ctx, state.chunker)
            if m.semantic_store is not None and state.store_state is not None and q_surps and w_surps:
                u_w_stack = torch.stack(w_surps, dim=-1)
                u_q_stack = torch.stack(q_surps, dim=-1)
                store_ctx = m.semantic_store.build_batch_store(h, u_w_stack, u_q_stack, ctx)
                m.semantic_store.prefill_populate_state(
                    store_ctx, u_q_stack, token_ids, ctx.slot_idx, state.store_state
                )
                if return_all_logits:
                    mem_res, copy_probs, c_hit, g_copy = m.semantic_store.read_batch(
                        dec_pre, store_ctx, ctx, u_q_stack, m.tok_emb.weight
                    )
                    h_byte = ch.decode_post_mlp(dec_pre + mem_res)
                    lm_logits = m._lm_head_from_byte(h_byte)
                    miss_logits = m.semantic_store.compute_miss_logits(dec_pre, c_hit, g_copy)
                    out_logits = m.semantic_store.fuse_logits(
                        lm_logits, copy_probs, c_hit, g_copy, miss_logits=miss_logits
                    )
                else:
                    last_dec_pre = dec_pre[:, -1]
                    mem_res_t, copy_probs_t, c_hit_t, g_copy_t = m.semantic_store.read_byte_step(
                        last_dec_pre,
                        state.chunk_pos - 1,
                        T - 1,
                        state.store_state,
                        m.tok_emb.weight,
                    )
                    h_dec_t = ch.decode_byte_step_post_mlp(last_dec_pre + mem_res_t)
                    lm_logits_t = m._lm_head_from_byte(h_dec_t)
                    miss_logits_t = m.semantic_store.compute_miss_logits(
                        last_dec_pre, c_hit_t, g_copy_t
                    )
                    out_logits = m.semantic_store.fuse_logits(
                        lm_logits_t, copy_probs_t, c_hit_t, g_copy_t, miss_logits=miss_logits_t
                    )
            else:
                if return_all_logits:
                    out_logits = m._lm_head_from_byte(ch.decode_post_mlp(dec_pre))
                else:
                    out_logits = m._lm_head_from_byte(ch.decode_byte_step_post_mlp(dec_pre[:, -1]))

            state.total_bytes += T
            if state.store_state is not None:
                state.store_state.byte_pos = state.total_bytes
            return out_logits, state
        finally:
            if was_training:
                m.train(True)

    @torch.no_grad()
    def prefill(
        self,
        token_ids: torch.Tensor,
        state: Optional[CalciteStreamState] = None,
        return_all_logits: bool = False,
    ) -> Tuple[torch.Tensor, CalciteStreamState]:
        """Vectorized prefill from fresh state for `v7-Minimal`, exact byte loop otherwise."""
        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(0)
        B, T = token_ids.shape
        if state is None:
            state = self.init_state(batch_size=B, device=token_ids.device)
        if T == 0:
            raise ValueError("prefill requires T >= 1")

        if state.item_states is not None:
            outs: List[torch.Tensor] = []
            for b in range(B):
                lg_b, _ = self.prefill(
                    token_ids[b : b + 1],
                    state=state.item_states[b],
                    return_all_logits=return_all_logits,
                )
                outs.append(lg_b)
            state.total_bytes = state.item_states[0].total_bytes
            state.backbone_ticks = sum(s.backbone_ticks for s in state.item_states)
            state.chunk_pos = max(s.chunk_pos for s in state.item_states)
            return torch.cat(outs, dim=0), state

        if (
            state.total_bytes == 0
            and T > 1
            and self.model.byte_engram is None
            and self.model.chunk_engram is None
        ):
            return self._prefill_vectorized_b1(token_ids, state, return_all_logits)

        all_logits: List[torch.Tensor] = []
        last_logits: Optional[torch.Tensor] = None
        for t in range(T):
            lg, state = self.step(token_ids[:, t], state)
            last_logits = lg
            if return_all_logits:
                all_logits.append(lg)
        if return_all_logits:
            return torch.stack(all_logits, dim=1), state
        assert last_logits is not None
        return last_logits, state

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_bytes: int = 64,
        temperature: float = 0.0,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, CalciteStreamState]:
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        logits, state = self.prefill(prompt_ids, return_all_logits=False)
        n_gen = int(max_new_bytes)
        if n_gen <= 0:
            return prompt_ids, state

        if prompt_ids.size(0) == 1 and temperature <= 0.0:
            m = self.model
            fast_runner: Optional[_MinimalCUDAGraphRunner | _MinimalCPUFastRunner] = None
            if self.use_cuda_graph and is_minimal_fast_stream_eligible(
                m, state, device_type="cuda"
            ):
                fast_runner = self._get_cg_runner(state)
            elif is_minimal_fast_stream_eligible(m, state, device_type="cpu"):
                fast_runner = self._get_cpu_runner()
            if fast_runner is not None:
                was_training = m.training
                if was_training:
                    m.train(False)
                try:
                    next_id = int(logits[0].argmax(dim=-1).item())
                    gen_ids: List[int] = []
                    eos_i = int(eos_token_id) if eos_token_id is not None else -1
                    for _ in range(n_gen):
                        gen_ids.append(next_id)
                        if eos_token_id is not None and next_id == eos_i:
                            break
                        next_id = fast_runner.step_greedy_int(next_id, state)
                finally:
                    if was_training:
                        m.train(True)
                gen_t = torch.tensor(
                    [gen_ids], device=prompt_ids.device, dtype=prompt_ids.dtype
                )
                return torch.cat((prompt_ids, gen_t), dim=1), state

        generated = [prompt_ids]
        for _ in range(n_gen):
            if temperature <= 0.0:
                next_tok = logits.argmax(dim=-1)
            else:
                probs = F.softmax(logits.float() / float(temperature), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
            generated.append(next_tok.unsqueeze(1))
            if eos_token_id is not None and bool((next_tok == int(eos_token_id)).all().item()):
                break
            logits, state = self.step(next_tok, state)
        return torch.cat(generated, dim=1), state
