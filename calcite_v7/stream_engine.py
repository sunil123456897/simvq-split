"""
Calcite v7 Strict-O(1) / Sparse Streaming Inference Engine (`calcite_v7/stream_engine.py`).

Matches batch `CalciteV7LM.forward()` to `< 2e-5` across both `B = 1` and unsynced `B > 1`
batches while keeping linear DeltaProduct state at -50% RAM (single `S_mat` per layer).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from calcite_v5.chunker import ChunkerV5StreamState
from calcite_v5.semantic_store import SemanticStoreStreamState

from .delta_product import DeltaProductStreamState
from .episodic_attn import EpisodicKVStreamState
from .fast_stream import (
    _MinimalCPUFastRunner,
    _MinimalCUDAGraphRunner,
    is_minimal_fast_stream_eligible,
)
from .hnet_chunker import HNetStreamState
from .model import CalciteV7Config, CalciteV7LM
from .recurrent import rms_match
from .spacebyte_chunker import SpaceByteStreamState


@dataclass
class CalciteV7StreamState:
    chunker: ChunkerV5StreamState | HNetStreamState | SpaceByteStreamState
    swa_k_rings: List[torch.Tensor]
    swa_v_rings: List[torch.Tensor]
    dp_states: List[DeltaProductStreamState]
    chunk_pos: int
    total_bytes: int
    backbone_ticks: int
    bea_states: Optional[List[EpisodicKVStreamState]] = None
    store_state: Optional[SemanticStoreStreamState] = None
    item_states: Optional[List["CalciteV7StreamState"]] = None

    def memory_bytes(self) -> int:
        if self.item_states is not None:
            return sum(s.memory_bytes() for s in self.item_states) // max(1, len(self.item_states))
        b = max(1, int(self.swa_k_rings[0].size(0))) if self.swa_k_rings else 1
        total = self.chunker.memory_bytes()
        for kr, vr in zip(self.swa_k_rings, self.swa_v_rings):
            total += (kr.numel() * kr.element_size() + vr.numel() * vr.element_size()) // b
        for ds in self.dp_states:
            total += ds.memory_bytes()
        if self.bea_states is not None:
            for bs in self.bea_states:
                total += bs.memory_bytes()
        if self.store_state is not None:
            total += self.store_state.memory_bytes()
        return int(total)


class CalciteV7StreamEngine:
    """Exact byte-streaming engine for `CalciteV7LM` (Probe 1..4 / Phase S-Infer)."""

    def __init__(self, model: CalciteV7LM, use_cuda_graph: bool = False):
        self.model = model
        self.cfg: CalciteV7Config = model.cfg
        self.use_cuda_graph: bool = bool(use_cuda_graph)
        self._cg_runner: Optional[_MinimalCUDAGraphRunner] = None
        self._cpu_runner: Optional[_MinimalCPUFastRunner] = None

    def enable_cuda_graph(self, enabled: bool = True) -> None:
        self.use_cuda_graph = bool(enabled)
        if (not self.use_cuda_graph) and self._cg_runner is not None:
            self._cg_runner.detach_current()
            self._cg_runner = None

    def _get_cg_runner(self, state: CalciteV7StreamState) -> _MinimalCUDAGraphRunner:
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
    ) -> CalciteV7StreamState:
        dev = device or self.model.tok_emb.weight.device
        dt = dtype or self.model.tok_emb.weight.dtype
        with torch.inference_mode(False), torch.no_grad():
            if batch_size > 1:
                items = [self.init_state(1, dev, dt) for _ in range(batch_size)]
                first = items[0]
                return CalciteV7StreamState(
                    chunker=first.chunker,
                    swa_k_rings=first.swa_k_rings,
                    swa_v_rings=first.swa_v_rings,
                    dp_states=first.dp_states,
                    chunk_pos=0,
                    total_bytes=0,
                    backbone_ticks=0,
                    bea_states=first.bea_states,
                    store_state=first.store_state,
                    item_states=items,
                )

            k_rings = [
                torch.zeros(
                    1,
                    int(blk.attn.window_size),
                    int(getattr(blk.attn, "n_kv_heads", blk.attn.n_heads)),
                    int(blk.attn.head_dim),
                    device=dev,
                    dtype=dt,
                )
                for blk in self.model.swa_blocks
            ]
            v_rings = [
                torch.zeros(
                    1,
                    int(blk.attn.window_size),
                    int(getattr(blk.attn, "n_kv_heads", blk.attn.n_heads)),
                    int(blk.attn.head_dim),
                    device=dev,
                    dtype=dt,
                )
                for blk in self.model.swa_blocks
            ]
            dp_states = [dp.init_stream_state(1, dev, dt) for dp in self.model.dp_layers]
            bea_states = (
                [blk.init_stream_state(1, dev, dt) for blk in self.model.bea_blocks]
                if len(self.model.bea_blocks) > 0
                else None
            )
            store_state = (
                self.model.semantic_store.init_stream_state(1, dev, dt)
                if self.model.semantic_store is not None
                else None
            )
            return CalciteV7StreamState(
                chunker=self.model.byte_chunker.init_stream_state(1, dev, dt),
                swa_k_rings=k_rings,
                swa_v_rings=v_rings,
                dp_states=dp_states,
                chunk_pos=0,
                total_bytes=0,
                backbone_ticks=0,
                bea_states=bea_states,
                store_state=store_state,
                item_states=None,
            )

    @torch.no_grad()
    def _step_backbone(
        self,
        z_in_t: torch.Tensor,
        h_lex_t: torch.Tensor,
        state: CalciteV7StreamState,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        m = self.model
        pos = state.chunk_pos
        h = z_in_t
        use_dca = m.dca_mixers is not None
        hist: List[torch.Tensor] = [h] if use_dca else []
        dca_idx = 0
        u_w_parts: List[torch.Tensor] = []
        u_q_parts: List[torch.Tensor] = []

        def _mix(h_cur: torch.Tensor) -> torch.Tensor:
            nonlocal dca_idx
            if use_dca and m.dca_mixers is not None and len(hist) >= 2:
                h_cur = m.dca_mixers[dca_idx](h_cur, hist)
                dca_idx += 1
            return h_cur

        if m.trunk_mode == "p2_3to1_episodic":
            assert state.bea_states is not None
            n_stages = len(m.bea_blocks)
            for st in range(n_stages):
                stage_u: List[torch.Tensor] = []
                for j in range(3):
                    dp_i = st * 3 + j
                    h = _mix(h)
                    dp_layer = m.dp_layers[dp_i]
                    h = h + dp_layer.step(
                        m.dp_norms[dp_i](h), h_lex_t, state.dp_states[dp_i]
                    )
                    if dp_layer.last_write_surprise is not None:
                        u_w_i = dp_layer.last_write_surprise[:, 0].mean(dim=-1)
                        u_w_parts.append(u_w_i)
                        stage_u.append(u_w_i)
                    if dp_layer.last_query_surprise is not None:
                        u_q_parts.append(dp_layer.last_query_surprise[:, 0].mean(dim=-1))
                    h = h + m.mem_mlps[dp_i](m.mem_mlp_norms[dp_i](h))
                    if use_dca:
                        hist.append(h)

                u_stage_t = torch.stack(stage_u, dim=0).mean(dim=0) if stage_u else None
                h = _mix(h)
                h = m.bea_blocks[st].step(h, u_stage_t, state.bea_states[st])
                if use_dca:
                    hist.append(h)
        elif m.trunk_mode == "p2a_bea_dp_ptr":
            assert state.bea_states is not None
            # Block 0: LocalSWA_0
            h = _mix(h)
            h, state.swa_k_rings[0], state.swa_v_rings[0] = m.swa_blocks[0].step(
                h, state.swa_k_rings[0], state.swa_v_rings[0], pos
            )
            if use_dca:
                hist.append(h)
            # Block 1: LocalSWA_1
            h = _mix(h)
            h, state.swa_k_rings[1], state.swa_v_rings[1] = m.swa_blocks[1].step(
                h, state.swa_k_rings[1], state.swa_v_rings[1], pos
            )
            if use_dca:
                hist.append(h)
            # Block 2: DP_0 + MLP_0
            h = _mix(h)
            dp0 = m.dp_layers[0]
            h = h + dp0.step(m.dp_norms[0](h), h_lex_t, state.dp_states[0])
            u_w0_t: Optional[torch.Tensor] = None
            if dp0.last_write_surprise is not None:
                u_w0_t = dp0.last_write_surprise[:, 0].mean(dim=-1)
                u_w_parts.append(u_w0_t)
            if dp0.last_query_surprise is not None:
                u_q_parts.append(dp0.last_query_surprise[:, 0].mean(dim=-1))
            if use_dca:
                hist.append(h)
            h = _mix(h)
            h = h + m.mem_mlps[0](m.mem_mlp_norms[0](h))
            if use_dca:
                hist.append(h)
            # Block 3: BEA_0 (induction layer 1; free DP_0 write surprise + KVzap prior)
            h = _mix(h)
            h = m.bea_blocks[0].step(h, u_w0_t, state.bea_states[0])
            if use_dca:
                hist.append(h)
            # Block 4: DP_1 + MLP_1
            h = _mix(h)
            dp1 = m.dp_layers[1]
            h = h + dp1.step(m.dp_norms[1](h), h_lex_t, state.dp_states[1])
            if dp1.last_write_surprise is not None:
                u_w_parts.append(dp1.last_write_surprise[:, 0].mean(dim=-1))
            if dp1.last_query_surprise is not None:
                u_q_parts.append(dp1.last_query_surprise[:, 0].mean(dim=-1))
            if use_dca:
                hist.append(h)
            h = _mix(h)
            h = h + m.mem_mlps[1](m.mem_mlp_norms[1](h))
            if use_dca:
                hist.append(h)
            # Block 5: BEA_1 (induction layer 2; free DP_0+DP_1 residual surprise + KVzap prior)
            u_stage_t = torch.stack(u_w_parts, dim=0).mean(dim=0) if u_w_parts else None
            h = _mix(h)
            h = m.bea_blocks[1].step(h, u_stage_t, state.bea_states[1])
            if use_dca:
                hist.append(h)
        elif m.trunk_mode == "p3_mor_attnres":
            if int(m.cfg.mor_max_passes) == 1:
                hist_ar: List[torch.Tensor] = [h]
                ar_idx = 0

                def _mix_ar(h_cur: torch.Tensor) -> torch.Tensor:
                    nonlocal ar_idx
                    if len(hist_ar) >= 2:
                        h_cur = m.attnres_mixers[ar_idx](hist_ar)
                        ar_idx += 1
                    return h_cur

                for swa_i, blk in enumerate(m.swa_blocks):
                    h = _mix_ar(h)
                    h, state.swa_k_rings[swa_i], state.swa_v_rings[swa_i] = blk.step(
                        h, state.swa_k_rings[swa_i], state.swa_v_rings[swa_i], pos
                    )
                    hist_ar.append(h)

                    mem_i = m._mem_at_swa[swa_i]
                    if mem_i >= 0:
                        h = _mix_ar(h)
                        dp_layer = m.dp_layers[mem_i]
                        h = h + dp_layer.step(
                            m.dp_norms[mem_i](h), h_lex_t, state.dp_states[mem_i]
                        )
                        if dp_layer.last_write_surprise is not None:
                            u_w_parts.append(dp_layer.last_write_surprise[:, 0].mean(dim=-1))
                        if dp_layer.last_query_surprise is not None:
                            u_q_parts.append(dp_layer.last_query_surprise[:, 0].mean(dim=-1))
                        hist_ar.append(h)
                        h = _mix_ar(h)
                        h = h + m.mem_mlps[mem_i](m.mem_mlp_norms[mem_i](h))
                        hist_ar.append(h)
                h = _mix_ar(h)
            else:
                assert (
                    m.pass_emb is not None
                    and m.attnres_pre_coda is not None
                    and m.attnres_final is not None
                )
                acc_dt = torch.float64 if h.dtype == torch.float64 else torch.float32

                # Prelude
                h_pre, state.swa_k_rings[0], state.swa_v_rings[0] = m.swa_blocks[0].step_commit(
                    h, state.swa_k_rings[0], state.swa_v_rings[0], pos
                )
                block_hist: List[torch.Tensor] = [h, h_pre]

                # Pass 1 (Commit)
                h_cur = m.attnres_pre_pass[0](block_hist) + m.pass_emb[0].to(h.dtype)
                h_cur, state.swa_k_rings[1], state.swa_v_rings[1] = m.swa_blocks[1].step_commit(
                    h_cur, state.swa_k_rings[1], state.swa_v_rings[1], pos
                )
                dp0 = m.dp_layers[0]
                h_cur = h_cur + dp0.step(m.dp_norms[0](h_cur), h_lex_t, state.dp_states[0])
                if dp0.last_write_surprise is not None:
                    u_w_parts.append(dp0.last_write_surprise[:, 0].mean(dim=-1))
                if dp0.last_query_surprise is not None:
                    u_q_parts.append(dp0.last_query_surprise[:, 0].mean(dim=-1))
                h_cur = h_cur + m.mem_mlps[0](m.mem_mlp_norms[0](h_cur))

                h_cur, state.swa_k_rings[2], state.swa_v_rings[2] = m.swa_blocks[2].step_commit(
                    h_cur, state.swa_k_rings[2], state.swa_v_rings[2], pos
                )
                dp1 = m.dp_layers[1]
                h_cur = h_cur + dp1.step(m.dp_norms[1](h_cur), h_lex_t, state.dp_states[1])
                if dp1.last_write_surprise is not None:
                    u_w_parts.append(dp1.last_write_surprise[:, 0].mean(dim=-1))
                if dp1.last_query_surprise is not None:
                    u_q_parts.append(dp1.last_query_surprise[:, 0].mean(dim=-1))
                h_cur = h_cur + m.mem_mlps[1](m.mem_mlp_norms[1](h_cur))

                m_1 = h_cur
                m_prev = m_1
                block_hist.append(m_1)

                # Passes 2..T (Read-Only + real dynamic compute skipping when cum_g == 0)
                cum_g = torch.ones((h.size(0), 1), device=h.device, dtype=acc_dt)
                for p in range(1, int(m.cfg.mor_max_passes)):
                    _, g_raw = m.mor_routers[p - 1](m_prev)
                    cum_g = cum_g * g_raw
                    if bool((cum_g > 0.0).any().item()):
                        hp = m.attnres_pre_pass[p](block_hist) + m.pass_emb[p].to(h.dtype)
                        hp = m.swa_blocks[1].step_readonly(
                            hp, state.swa_k_rings[1], state.swa_v_rings[1], pos
                        )
                        hp = hp + dp0.read_only_step(m.dp_norms[0](hp), state.dp_states[0])
                        hp = hp + m.mem_mlps[0](m.mem_mlp_norms[0](hp))
                        hp = m.swa_blocks[2].step_readonly(
                            hp, state.swa_k_rings[2], state.swa_v_rings[2], pos
                        )
                        hp = hp + dp1.read_only_step(m.dp_norms[1](hp), state.dp_states[1])
                        hp = hp + m.mem_mlps[1](m.mem_mlp_norms[1](hp))
                        m_cur = m_prev + cum_g.to(m_prev.dtype) * (hp - m_prev)
                    else:
                        m_cur = m_prev
                    block_hist.append(m_cur)
                    m_prev = m_cur

                if float(m.cfg.loopcd_omega) != 0.0:
                    m_cd = rms_match(
                        m_prev + float(m.cfg.loopcd_omega) * (m_prev - m_1), m_prev
                    )
                    block_hist[-1] = m_cd

                # Coda + final BlockAttnRes readout
                h_coda_in = m.attnres_pre_coda(block_hist)
                h_coda, state.swa_k_rings[3], state.swa_v_rings[3] = m.swa_blocks[3].step_commit(
                    h_coda_in, state.swa_k_rings[3], state.swa_v_rings[3], pos
                )
                block_hist.append(h_coda)
                h = m.attnres_final(block_hist)
        elif m.trunk_mode == "p4b_pure_dp":
            hist_ar_p4b: List[torch.Tensor] = [h]
            ar_idx_p4b = 0

            def _mix_ar_p4b(h_cur: torch.Tensor) -> torch.Tensor:
                nonlocal ar_idx_p4b
                if len(hist_ar_p4b) >= 2:
                    h_cur = m.attnres_mixers[ar_idx_p4b](hist_ar_p4b)
                    ar_idx_p4b += 1
                return h_cur

            for mem_i in range(len(m.dp_layers)):
                h = _mix_ar_p4b(h)
                dp_layer = m.dp_layers[mem_i]
                h = h + dp_layer.step(m.dp_norms[mem_i](h), h_lex_t, state.dp_states[mem_i])
                if dp_layer.last_write_surprise is not None:
                    u_w_parts.append(dp_layer.last_write_surprise[:, 0].mean(dim=-1))
                if dp_layer.last_query_surprise is not None:
                    u_q_parts.append(dp_layer.last_query_surprise[:, 0].mean(dim=-1))
                hist_ar_p4b.append(h)
                h = _mix_ar_p4b(h)
                h = h + m.mem_mlps[mem_i](m.mem_mlp_norms[mem_i](h))
                hist_ar_p4b.append(h)
            h = _mix_ar_p4b(h)
        elif m.trunk_mode == "p4c_3dp_1swa":
            hist_ar_p4c: List[torch.Tensor] = [h]
            ar_idx_p4c = 0

            def _mix_ar_p4c(h_cur: torch.Tensor) -> torch.Tensor:
                nonlocal ar_idx_p4c
                if len(hist_ar_p4c) >= 2:
                    h_cur = m.attnres_mixers[ar_idx_p4c](hist_ar_p4c)
                    ar_idx_p4c += 1
                return h_cur

            for mem_i in range(len(m.dp_layers)):
                h = _mix_ar_p4c(h)
                dp_layer = m.dp_layers[mem_i]
                h = h + dp_layer.step(m.dp_norms[mem_i](h), h_lex_t, state.dp_states[mem_i])
                if dp_layer.last_write_surprise is not None:
                    u_w_parts.append(dp_layer.last_write_surprise[:, 0].mean(dim=-1))
                if dp_layer.last_query_surprise is not None:
                    u_q_parts.append(dp_layer.last_query_surprise[:, 0].mean(dim=-1))
                hist_ar_p4c.append(h)
                h = _mix_ar_p4c(h)
                h = h + m.mem_mlps[mem_i](m.mem_mlp_norms[mem_i](h))
                hist_ar_p4c.append(h)
                if mem_i == m._p4c_swa_after_dp:
                    h = _mix_ar_p4c(h)
                    h, state.swa_k_rings[0], state.swa_v_rings[0] = m.swa_blocks[0].step(
                        h, state.swa_k_rings[0], state.swa_v_rings[0], pos
                    )
                    hist_ar_p4c.append(h)
            h = _mix_ar_p4c(h)
        elif m.trunk_mode == "p4d_dp_swa_gqa":
            hist_ar_p4d: List[torch.Tensor] = [h]
            ar_idx_p4d = 0

            def _mix_ar_p4d(h_cur: torch.Tensor) -> torch.Tensor:
                nonlocal ar_idx_p4d
                if len(hist_ar_p4d) >= 2:
                    h_cur = m.attnres_mixers[ar_idx_p4d](hist_ar_p4d)
                    ar_idx_p4d += 1
                return h_cur

            for mem_i in range(len(m.dp_layers)):
                h = _mix_ar_p4d(h)
                dp_layer = m.dp_layers[mem_i]
                h = h + dp_layer.step(m.dp_norms[mem_i](h), h_lex_t, state.dp_states[mem_i])
                if dp_layer.last_write_surprise is not None:
                    u_w_parts.append(dp_layer.last_write_surprise[:, 0].mean(dim=-1))
                if dp_layer.last_query_surprise is not None:
                    u_q_parts.append(dp_layer.last_query_surprise[:, 0].mean(dim=-1))
                hist_ar_p4d.append(h)
                h = _mix_ar_p4d(h)
                h = h + m.mem_mlps[mem_i](m.mem_mlp_norms[mem_i](h))
                hist_ar_p4d.append(h)
                swa_i = m._swa_at_dp[mem_i]
                if swa_i >= 0:
                    h = _mix_ar_p4d(h)
                    h, state.swa_k_rings[swa_i], state.swa_v_rings[swa_i] = m.swa_blocks[swa_i].step(
                        h, state.swa_k_rings[swa_i], state.swa_v_rings[swa_i], pos
                    )
                    hist_ar_p4d.append(h)
            h = _mix_ar_p4d(h)
        else:
            for swa_i, blk in enumerate(m.swa_blocks):
                h = _mix(h)
                h, state.swa_k_rings[swa_i], state.swa_v_rings[swa_i] = blk.step(
                    h, state.swa_k_rings[swa_i], state.swa_v_rings[swa_i], pos
                )
                if use_dca:
                    hist.append(h)

                mem_i = m._mem_at_swa[swa_i]
                if mem_i >= 0:
                    h = _mix(h)
                    dp_layer = m.dp_layers[mem_i]
                    h = h + dp_layer.step(
                        m.dp_norms[mem_i](h), h_lex_t, state.dp_states[mem_i]
                    )
                    if dp_layer.last_write_surprise is not None:
                        u_w_parts.append(dp_layer.last_write_surprise[:, 0].mean(dim=-1))
                    if dp_layer.last_query_surprise is not None:
                        u_q_parts.append(dp_layer.last_query_surprise[:, 0].mean(dim=-1))
                    if use_dca:
                        hist.append(h)
                    h = _mix(h)
                    h = h + m.mem_mlps[mem_i](m.mem_mlp_norms[mem_i](h))
                    if use_dca:
                        hist.append(h)

        h = _mix(h)
        state.chunk_pos += 1
        state.backbone_ticks += 1
        u_w_t = torch.stack(u_w_parts, dim=-1) if u_w_parts else None
        u_q_t = torch.stack(u_q_parts, dim=-1) if u_q_parts else None
        return h, u_w_t, u_q_t

    @torch.no_grad()
    def step(
        self,
        token_t: torch.Tensor,
        state: CalciteV7StreamState,
    ) -> Tuple[torch.Tensor, CalciteV7StreamState]:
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

            if m.semantic_store is not None and state.store_state is not None:
                dec_pre_t = ch.decode_byte_step_pre_mlp(
                    z_hat_new, fire_t, p_t, h_byte_t, c_norm_t, offset_t, state.chunker
                )
                mem_res_t, copy_probs_t, c_hit_t, g_copy_t = m.semantic_store.read_byte_step(
                    dec_pre_t,
                    state.chunk_pos - 1,
                    state.total_bytes,
                    state.store_state,
                    m.tok_emb.weight,
                )
                h_dec_t = ch.decode_byte_step_post_mlp(dec_pre_t + mem_res_t)
                lm_logits_t = m.lm_head(m.norm_f(h_dec_t))
                miss_logits_t = m.semantic_store.compute_miss_logits(dec_pre_t, c_hit_t, g_copy_t)
                logits_t = m.semantic_store.fuse_logits(
                    lm_logits_t, copy_probs_t, c_hit_t, g_copy_t, miss_logits=miss_logits_t
                )
            else:
                h_dec_t = ch.decode_byte_step(
                    z_hat_new,
                    fire_t,
                    p_t,
                    h_byte_t,
                    c_norm_t,
                    offset_t,
                    state.chunker,
                    mem_residual_t=None,
                )
                logits_t = m.lm_head(m.norm_f(h_dec_t))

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
        state: CalciteV7StreamState,
        return_all_logits: bool,
    ) -> Tuple[torch.Tensor, CalciteV7StreamState]:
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
            use_dca = m.dca_mixers is not None
            hist: List[torch.Tensor] = [h] if use_dca else []
            dca_idx = 0

            def _mix(h_cur: torch.Tensor) -> torch.Tensor:
                nonlocal dca_idx
                if use_dca and m.dca_mixers is not None and len(hist) >= 2:
                    h_cur = m.dca_mixers[dca_idx](h_cur, hist)
                    dca_idx += 1
                return h_cur

            if m.trunk_mode == "p2_3to1_episodic":
                assert state.bea_states is not None
                n_stages = len(m.bea_blocks)
                for st in range(n_stages):
                    stage_u: List[torch.Tensor] = []
                    for j in range(3):
                        dp_i = st * 3 + j
                        h = _mix(h)
                        dp_layer = m.dp_layers[dp_i]
                        h = h + dp_layer.prefill_with_state(
                            m.dp_norms[dp_i](h), h_lex_chunk, state.dp_states[dp_i]
                        )
                        if dp_layer.last_write_surprise is not None:
                            stage_u.append(dp_layer.last_write_surprise.mean(dim=-1))
                        h = h + m.mem_mlps[dp_i](m.mem_mlp_norms[dp_i](h))
                        if use_dca:
                            hist.append(h)

                    u_stage = torch.stack(stage_u, dim=0).mean(dim=0) if stage_u else None
                    h = _mix(h)
                    h = m.bea_blocks[st].prefill_with_state(h, u_stage, state.bea_states[st])
                    if use_dca:
                        hist.append(h)
            elif m.trunk_mode == "p2a_bea_dp_ptr":
                assert state.bea_states is not None
                stage_u_p: List[torch.Tensor] = []
                # Block 0: LocalSWA_0
                h = _mix(h)
                h, state.swa_k_rings[0], state.swa_v_rings[0] = m.swa_blocks[0].prefill_with_state(
                    h, state.swa_k_rings[0], state.swa_v_rings[0]
                )
                if use_dca:
                    hist.append(h)
                # Block 1: LocalSWA_1
                h = _mix(h)
                h, state.swa_k_rings[1], state.swa_v_rings[1] = m.swa_blocks[1].prefill_with_state(
                    h, state.swa_k_rings[1], state.swa_v_rings[1]
                )
                if use_dca:
                    hist.append(h)
                # Block 2: DP_0 + MLP_0
                h = _mix(h)
                dp0 = m.dp_layers[0]
                h = h + dp0.prefill_with_state(m.dp_norms[0](h), h_lex_chunk, state.dp_states[0])
                u_w0_p = (
                    dp0.last_write_surprise.mean(dim=-1)
                    if dp0.last_write_surprise is not None
                    else None
                )
                if u_w0_p is not None:
                    stage_u_p.append(u_w0_p)
                if use_dca:
                    hist.append(h)
                h = _mix(h)
                h = h + m.mem_mlps[0](m.mem_mlp_norms[0](h))
                if use_dca:
                    hist.append(h)
                # Block 3: BEA_0
                h = _mix(h)
                h = m.bea_blocks[0].prefill_with_state(h, u_w0_p, state.bea_states[0])
                if use_dca:
                    hist.append(h)
                # Block 4: DP_1 + MLP_1
                h = _mix(h)
                dp1 = m.dp_layers[1]
                h = h + dp1.prefill_with_state(m.dp_norms[1](h), h_lex_chunk, state.dp_states[1])
                if dp1.last_write_surprise is not None:
                    stage_u_p.append(dp1.last_write_surprise.mean(dim=-1))
                if use_dca:
                    hist.append(h)
                h = _mix(h)
                h = h + m.mem_mlps[1](m.mem_mlp_norms[1](h))
                if use_dca:
                    hist.append(h)
                # Block 5: BEA_1
                u_stage_p = torch.stack(stage_u_p, dim=0).mean(dim=0) if stage_u_p else None
                h = _mix(h)
                h = m.bea_blocks[1].prefill_with_state(h, u_stage_p, state.bea_states[1])
                if use_dca:
                    hist.append(h)
            elif m.trunk_mode == "p3_mor_attnres":
                if int(m.cfg.mor_max_passes) == 1:
                    hist_ar: List[torch.Tensor] = [h]
                    ar_idx = 0

                    def _mix_ar(h_cur: torch.Tensor) -> torch.Tensor:
                        nonlocal ar_idx
                        if len(hist_ar) >= 2:
                            h_cur = m.attnres_mixers[ar_idx](hist_ar)
                            ar_idx += 1
                        return h_cur

                    for swa_i, blk in enumerate(m.swa_blocks):
                        h = _mix_ar(h)
                        h, state.swa_k_rings[swa_i], state.swa_v_rings[swa_i] = (
                            blk.prefill_with_state(
                                h, state.swa_k_rings[swa_i], state.swa_v_rings[swa_i]
                            )
                        )
                        hist_ar.append(h)

                        mem_i = m._mem_at_swa[swa_i]
                        if mem_i >= 0:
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
                else:
                    assert (
                        m.pass_emb is not None
                        and m.attnres_pre_coda is not None
                        and m.attnres_final is not None
                    )
                    B_c, M_c, _ = h.shape
                    acc_dt = torch.float64 if h.dtype == torch.float64 else torch.float32

                    # Prelude
                    h_pre, state.swa_k_rings[0], state.swa_v_rings[0] = (
                        m.swa_blocks[0].prefill_with_state(
                            h, state.swa_k_rings[0], state.swa_v_rings[0]
                        )
                    )
                    block_hist: List[torch.Tensor] = [h, h_pre]

                    # Pass 1 (Commit)
                    h_cur = m.attnres_pre_pass[0](block_hist) + m.pass_emb[0].to(h.dtype)
                    (
                        h_cur,
                        k1,
                        v1,
                        state.swa_k_rings[1],
                        state.swa_v_rings[1],
                    ) = m.swa_blocks[1].prefill_commit_with_state(
                        h_cur, state.swa_k_rings[1], state.swa_v_rings[1]
                    )
                    dp0_o, s0 = m.dp_layers[0].prefill_commit_with_state(
                        m.dp_norms[0](h_cur),
                        h_lex_chunk,
                        state.dp_states[0],
                        need_s_hist=True,
                    )
                    assert s0 is not None
                    h_cur = h_cur + dp0_o
                    h_cur = h_cur + m.mem_mlps[0](m.mem_mlp_norms[0](h_cur))

                    (
                        h_cur,
                        k2,
                        v2,
                        state.swa_k_rings[2],
                        state.swa_v_rings[2],
                    ) = m.swa_blocks[2].prefill_commit_with_state(
                        h_cur, state.swa_k_rings[2], state.swa_v_rings[2]
                    )
                    dp1_o, s1 = m.dp_layers[1].prefill_commit_with_state(
                        m.dp_norms[1](h_cur),
                        h_lex_chunk,
                        state.dp_states[1],
                        need_s_hist=True,
                    )
                    assert s1 is not None
                    h_cur = h_cur + dp1_o
                    h_cur = h_cur + m.mem_mlps[1](m.mem_mlp_norms[1](h_cur))

                    m_1 = h_cur
                    m_prev = m_1
                    block_hist.append(m_1)

                    # Passes 2..T (Read-Only)
                    cum_g = torch.ones((B_c, M_c, 1), device=h.device, dtype=acc_dt)
                    for p in range(1, int(m.cfg.mor_max_passes)):
                        _, g_raw = m.mor_routers[p - 1](m_prev)
                        cum_g = cum_g * g_raw
                        if bool((cum_g > 0.0).any().item()):
                            h_in = m.attnres_pre_pass[p](block_hist) + m.pass_emb[p].to(h.dtype)
                            hp = m.swa_blocks[1].forward_readonly(h_in, k1, v1)
                            hp = hp + m.dp_layers[0].forward_readonly(m.dp_norms[0](hp), s0)
                            hp = hp + m.mem_mlps[0](m.mem_mlp_norms[0](hp))
                            hp = m.swa_blocks[2].forward_readonly(hp, k2, v2)
                            hp = hp + m.dp_layers[1].forward_readonly(m.dp_norms[1](hp), s1)
                            hp = hp + m.mem_mlps[1](m.mem_mlp_norms[1](hp))
                            m_cur = m_prev + cum_g.to(m_prev.dtype) * (hp - m_prev)
                        else:
                            m_cur = m_prev
                        block_hist.append(m_cur)
                        m_prev = m_cur

                    if float(m.cfg.loopcd_omega) != 0.0:
                        m_cd = rms_match(
                            m_prev + float(m.cfg.loopcd_omega) * (m_prev - m_1), m_prev
                        )
                        block_hist[-1] = m_cd

                    # Coda + final BlockAttnRes readout
                    h_coda, state.swa_k_rings[3], state.swa_v_rings[3] = (
                        m.swa_blocks[3].prefill_with_state(
                            m.attnres_pre_coda(block_hist),
                            state.swa_k_rings[3],
                            state.swa_v_rings[3],
                        )
                    )
                    block_hist.append(h_coda)
                    h = m.attnres_final(block_hist)
            elif m.trunk_mode == "p4b_pure_dp":
                hist_ar_p4b: List[torch.Tensor] = [h]
                ar_idx_p4b = 0

                def _mix_ar_p4b(h_cur: torch.Tensor) -> torch.Tensor:
                    nonlocal ar_idx_p4b
                    if len(hist_ar_p4b) >= 2:
                        h_cur = m.attnres_mixers[ar_idx_p4b](hist_ar_p4b)
                        ar_idx_p4b += 1
                    return h_cur

                for mem_i in range(len(m.dp_layers)):
                    h = _mix_ar_p4b(h)
                    dp_layer = m.dp_layers[mem_i]
                    h = h + dp_layer.prefill_with_state(
                        m.dp_norms[mem_i](h), h_lex_chunk, state.dp_states[mem_i]
                    )
                    hist_ar_p4b.append(h)
                    h = _mix_ar_p4b(h)
                    h = h + m.mem_mlps[mem_i](m.mem_mlp_norms[mem_i](h))
                    hist_ar_p4b.append(h)
                h = _mix_ar_p4b(h)
            elif m.trunk_mode == "p4c_3dp_1swa":
                hist_ar_p4c: List[torch.Tensor] = [h]
                ar_idx_p4c = 0

                def _mix_ar_p4c(h_cur: torch.Tensor) -> torch.Tensor:
                    nonlocal ar_idx_p4c
                    if len(hist_ar_p4c) >= 2:
                        h_cur = m.attnres_mixers[ar_idx_p4c](hist_ar_p4c)
                        ar_idx_p4c += 1
                    return h_cur

                for mem_i in range(len(m.dp_layers)):
                    h = _mix_ar_p4c(h)
                    dp_layer = m.dp_layers[mem_i]
                    h = h + dp_layer.prefill_with_state(
                        m.dp_norms[mem_i](h), h_lex_chunk, state.dp_states[mem_i]
                    )
                    hist_ar_p4c.append(h)
                    h = _mix_ar_p4c(h)
                    h = h + m.mem_mlps[mem_i](m.mem_mlp_norms[mem_i](h))
                    hist_ar_p4c.append(h)
                    if mem_i == m._p4c_swa_after_dp:
                        h = _mix_ar_p4c(h)
                        h, state.swa_k_rings[0], state.swa_v_rings[0] = (
                            m.swa_blocks[0].prefill_with_state(
                                h, state.swa_k_rings[0], state.swa_v_rings[0]
                            )
                        )
                        hist_ar_p4c.append(h)
                h = _mix_ar_p4c(h)
            elif m.trunk_mode == "p4d_dp_swa_gqa":
                hist_ar_p4d_pf: List[torch.Tensor] = [h]
                ar_idx_p4d_pf = 0

                def _mix_ar_p4d_pf(h_cur: torch.Tensor) -> torch.Tensor:
                    nonlocal ar_idx_p4d_pf
                    if len(hist_ar_p4d_pf) >= 2:
                        h_cur = m.attnres_mixers[ar_idx_p4d_pf](hist_ar_p4d_pf)
                        ar_idx_p4d_pf += 1
                    return h_cur

                for mem_i in range(len(m.dp_layers)):
                    h = _mix_ar_p4d_pf(h)
                    dp_layer = m.dp_layers[mem_i]
                    h = h + dp_layer.prefill_with_state(
                        m.dp_norms[mem_i](h), h_lex_chunk, state.dp_states[mem_i]
                    )
                    hist_ar_p4d_pf.append(h)
                    h = _mix_ar_p4d_pf(h)
                    h = h + m.mem_mlps[mem_i](m.mem_mlp_norms[mem_i](h))
                    hist_ar_p4d_pf.append(h)
                    swa_i = m._swa_at_dp[mem_i]
                    if swa_i >= 0:
                        h = _mix_ar_p4d_pf(h)
                        h, state.swa_k_rings[swa_i], state.swa_v_rings[swa_i] = (
                            m.swa_blocks[swa_i].prefill_with_state(
                                h, state.swa_k_rings[swa_i], state.swa_v_rings[swa_i]
                            )
                        )
                        hist_ar_p4d_pf.append(h)
                h = _mix_ar_p4d_pf(h)
            else:
                for swa_i, blk in enumerate(m.swa_blocks):
                    h = _mix(h)
                    h, state.swa_k_rings[swa_i], state.swa_v_rings[swa_i] = blk.prefill_with_state(
                        h, state.swa_k_rings[swa_i], state.swa_v_rings[swa_i]
                    )
                    if use_dca:
                        hist.append(h)

                    mem_i = m._mem_at_swa[swa_i]
                    if mem_i >= 0:
                        h = _mix(h)
                        dp_layer = m.dp_layers[mem_i]
                        h = h + dp_layer.prefill_with_state(
                            m.dp_norms[mem_i](h), h_lex_chunk, state.dp_states[mem_i]
                        )
                        if use_dca:
                            hist.append(h)
                        h = _mix(h)
                        h = h + m.mem_mlps[mem_i](m.mem_mlp_norms[mem_i](h))
                        if use_dca:
                            hist.append(h)

            h = _mix(h)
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
                    lm_logits = m.lm_head(m.norm_f(h_byte))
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
                    lm_logits_t = m.lm_head(m.norm_f(h_dec_t))
                    miss_logits_t = m.semantic_store.compute_miss_logits(
                        last_dec_pre, c_hit_t, g_copy_t
                    )
                    out_logits = m.semantic_store.fuse_logits(
                        lm_logits_t, copy_probs_t, c_hit_t, g_copy_t, miss_logits=miss_logits_t
                    )
            else:
                if return_all_logits:
                    out_logits = m.lm_head(m.norm_f(ch.decode_post_mlp(dec_pre)))
                else:
                    out_logits = m.lm_head(m.norm_f(ch.decode_byte_step_post_mlp(dec_pre[:, -1])))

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
        state: Optional[CalciteV7StreamState] = None,
        return_all_logits: bool = False,
    ) -> Tuple[torch.Tensor, CalciteV7StreamState]:
        """Vectorized zero-growth prefill from fresh state (byte loop fallback if extending state)."""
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

        if state.total_bytes == 0 and T > 1:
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
    ) -> Tuple[torch.Tensor, CalciteV7StreamState]:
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
