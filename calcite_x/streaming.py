"""
Calcite-X Strict-O(1) Byte-Streaming Engine (`calcite_x/streaming.py`).

Matches full parallel `CalciteXLM.forward()` to `< 1e-10` in FP64 across BOTH
`ByteChunkEngram` and `DensePtrV6Store`, while keeping GPU streaming state strictly
O(1) (`~316.7 KB` @ `32K` on `S2_25M`, `1,810x` smaller than RoPE KV cache).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from calcite_v5.semantic_store import SemanticStoreStreamState
from calcite_v7.delta_product import DeltaProductStreamState
from calcite_v7.recurrent import fast_rms_norm
from calcite_v7.spacebyte_chunker import SpaceByteStreamState

from .engram import ByteEngramStreamState, ChunkEngramStreamState
from .model import CalciteXLM


@dataclass
class CalciteXStreamState:
    chunker: SpaceByteStreamState
    dp_states: list[DeltaProductStreamState]
    chunk_pos: int
    total_bytes: int
    backbone_ticks: int
    byte_engram_state: ByteEngramStreamState | None = None
    chunk_engram_state: ChunkEngramStreamState | None = None
    store_state: SemanticStoreStreamState | None = None
    item_states: list["CalciteXStreamState"] | None = None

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


class CalciteXStreamEngine:
    """Exact O(1)-RAM streaming inference engine for `CalciteXLM`."""

    def __init__(self, model: CalciteXLM) -> None:
        self.model = model
        self.cfg = model.cfg

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> CalciteXStreamState:
        dev = device or self.model.tok_emb.weight.device
        dt = dtype or self.model.tok_emb.weight.dtype
        with torch.inference_mode(False), torch.no_grad():
            if batch_size > 1:
                items = [self.init_state(1, dev, dt) for _ in range(batch_size)]
                first = items[0]
                return CalciteXStreamState(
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
            return CalciteXStreamState(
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
        state: CalciteXStreamState,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        m = self.model
        h = z_in_t
        hist_ar: list[torch.Tensor] = [h]
        ar_idx = 0

        def _mix_ar(h_cur: torch.Tensor) -> torch.Tensor:
            nonlocal ar_idx
            if len(hist_ar) >= 2:
                h_cur = m.attnres_mixers[ar_idx](hist_ar)
                ar_idx += 1
            return h_cur

        u_w_parts: list[torch.Tensor] = []
        u_q_parts: list[torch.Tensor] = []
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
        state: CalciteXStreamState,
    ) -> tuple[torch.Tensor, CalciteXStreamState]:
        """Consumes ONE byte `(B,)` and returns `(logits_t, state)`."""
        if token_t.ndim == 0:
            token_t = token_t.unsqueeze(0)
        B = token_t.size(0)
        if state.item_states is not None:
            outs: list[torch.Tensor] = []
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
    def prefill(
        self,
        token_ids: torch.Tensor,
        state: CalciteXStreamState | None = None,
        *,
        return_all_logits: bool = False,
    ) -> tuple[torch.Tensor, CalciteXStreamState]:
        B, T = token_ids.shape
        if state is None:
            state = self.init_state(B, device=token_ids.device, dtype=self.model.tok_emb.weight.dtype)
        outs: list[torch.Tensor] = []
        last_lg: torch.Tensor | None = None
        for t in range(T):
            last_lg, state = self.step(token_ids[:, t], state)
            if return_all_logits:
                outs.append(last_lg.unsqueeze(1))
        if return_all_logits:
            return torch.cat(outs, dim=1), state
        assert last_lg is not None
        return last_lg, state

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_bytes: int = 64,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, CalciteXStreamState]:
        logits_t, state = self.prefill(prompt_ids, return_all_logits=False)
        gen = [prompt_ids]
        for _ in range(int(max_new_bytes)):
            if float(temperature) <= 0.0:
                nxt = logits_t.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits_t.float() / float(temperature), dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            gen.append(nxt)
            logits_t, state = self.step(nxt.squeeze(1), state)
        return torch.cat(gen, dim=1), state
