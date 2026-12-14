"""
Calcite v8 Language Model & Exact O(1) Streaming Engine (`calcite_v8/model.py`).

Clean post-v7 architectural rethink (Phase X) built from 3 deep orthogonal primitives:
1. `ThinByteSkin` (`d_byte << d_model`): zero-matmul `nofire` byte encoder, chunk-cadence
   `c_win8 -> d_model` projection, narrow `d_byte` local decoder, optional lossless `MTP-4`
   self-speculative burst drafting (`0.00%` mid-UTF8 cuts).
2. `PureDP + BlockAttnRes` deeper chunk trunk (`GatedDeltaProductLayer` supporting both
   `D=32, n_h=4` and `D=64, n_h=2` with `O(L)` `BlockAttnRes` Q_eff precomputation).
3. Mid-trunk (`L/2`) chunk-cadence memory ablation:
   - `memory_mode="slot_mem"`: `ChunkSlotMemory` (`Ring512`, 0 Conv1ds, 0 salience/miss MLPs,
     mid-trunk latent residual read for multi-hop reasoning + zero-conv 4-slot byte copy).
   - `memory_mode="chunk_mla"`: `ChunkCompressedAttention` ("Calcite-Zero": 1 compressed
     `d_latent=32` chunk attention layer with surprise eviction, zero external pointer copy).
   - `memory_mode="none"`: pure trunk control.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm
from calcite_v7.delta_product import DeltaProductStreamState, GatedDeltaProductLayer
from calcite_v7.recurrent import BlockAttnRes, fast_rms_norm
from simvq_split.baselines import SwiGLU

from .byte_skin import ThinByteSkin, ThinByteSkinState
from .chunk_mla import ChunkCompressedAttention, ChunkMLAStreamState
from .slot_memory import ChunkSlotMemory, SlotMemoryChunkCache, SlotMemoryStreamState


@dataclass
class CalciteV8Config:
    vocab_size: int = 259
    d_model: int = 256
    d_byte: int = 128
    d_char: int = 32
    byte_d_ff: int = 256
    enc_chunk_d_ff: int = 256
    use_per_byte_enc_mlp: bool = False
    n_layers: int = 6
    mem_d_ff: int = 640
    mem_heads: int = 4
    mem_dim: int = 32
    n_h: int = 4
    alpha_rank: int = 24
    out_gate_rank: int = 24
    dp_block_size: int = 8
    max_utf8_bytes: int = 8
    pad_token_id: int = 0
    # Mid-trunk memory axis: "slot_mem" | "chunk_mla" | "none"
    memory_mode: str = "slot_mem"
    mid_layer_idx: int = 3
    mem_max_entries: int | None = 512
    # ChunkSlotMemory hyperparameters
    slot_lex_dim_per_head: int = 24
    slot_sem_dim: int = 20
    slot_val_dim: int = 32
    slot_ptr_dim: int = 16
    slot_payload_len: int = 20
    slot_write_win: int = 64
    slot_query_win: int = 40
    slot_top_k: int = 4
    slot_min_byte_lag: int = 24
    # ChunkCompressedAttention hyperparameters ("chunk_mla")
    mla_heads: int = 4
    mla_latent_dim: int = 32
    # Lossless MTP-4 burst draft heads (`n_mtp=3` predicts t+2, t+3, t+4)
    n_mtp: int = 3
    mtp_loss_weight: float = 0.08
    use_fast_kernels: bool = True


class CalciteV8LM(nn.Module):
    """Pure-tensor Calcite v8 language model (`0` symbolic hacks, exact `O(1)` streaming)."""

    def __init__(self, cfg: CalciteV8Config):
        super().__init__()
        self.cfg = cfg
        self.use_fast_kernels = bool(cfg.use_fast_kernels)
        self.n_layers = int(cfg.n_layers)
        self.mid_layer_idx = int(max(1, min(self.n_layers - 1, cfg.mid_layer_idx)))
        self.memory_mode = str(cfg.memory_mode)
        if self.memory_mode not in ("slot_mem", "chunk_mla", "none"):
            raise ValueError(f"Unknown memory_mode `{self.memory_mode}`")

        # Narrow byte embedding (`d_byte` width instead of full `d_model`)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_byte)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        self.byte_skin = ThinByteSkin(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            d_byte=cfg.d_byte,
            d_char=cfg.d_char,
            byte_d_ff=cfg.byte_d_ff,
            enc_chunk_d_ff=cfg.enc_chunk_d_ff,
            use_per_byte_enc_mlp=cfg.use_per_byte_enc_mlp,
            max_utf8_bytes=cfg.max_utf8_bytes,
            pad_token_id=cfg.pad_token_id,
            use_fast_kernels=cfg.use_fast_kernels,
        )

        # Deeper multi-timescale chunk-level PureDP + BlockAttnRes trunk
        dp_modes = [
            "fast_mid"
            if i == 0
            else ("mid_slow" if i == self.n_layers - 1 else "multiband")
            for i in range(self.n_layers)
        ]
        self.dp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(self.n_layers)])
        self.dp_layers = nn.ModuleList(
            [
                GatedDeltaProductLayer(
                    d_model=cfg.d_model,
                    mem_heads=cfg.mem_heads,
                    mem_dim=cfg.mem_dim,
                    n_h=cfg.n_h,
                    alpha_rank=cfg.alpha_rank,
                    out_gate_rank=cfg.out_gate_rank,
                    timescale_mode=dp_modes[i],
                    block_size=cfg.dp_block_size,
                    use_fast_kernels=cfg.use_fast_kernels,
                )
                for i in range(self.n_layers)
            ]
        )
        self.mem_mlp_norms = nn.ModuleList([V5RMSNorm(cfg.d_model) for _ in range(self.n_layers)])
        self.mem_mlps = nn.ModuleList(
            [SwiGLU(cfg.d_model, cfg.mem_d_ff) for _ in range(self.n_layers)]
        )
        # `2 * n_layers` BlockAttnRes depth mixers (after each DP and each SwiGLU)
        self.attnres_mixers = nn.ModuleList(
            [BlockAttnRes(cfg.d_model) for _ in range(2 * self.n_layers)]
        )

        # Mid-trunk chunk-cadence memory primitive at layer `mid_layer_idx`
        self.slot_memory: Optional[ChunkSlotMemory] = None
        self.chunk_mla: Optional[ChunkCompressedAttention] = None
        if self.memory_mode == "slot_mem":
            self.slot_memory = ChunkSlotMemory(
                d_model=cfg.d_model,
                d_byte=cfg.d_byte,
                vocab_size=cfg.vocab_size,
                n_surp=self.mid_layer_idx,
                d_lex_h=cfg.slot_lex_dim_per_head,
                d_sem=cfg.slot_sem_dim,
                d_val=cfg.slot_val_dim,
                d_ptr=cfg.slot_ptr_dim,
                payload_len=cfg.slot_payload_len,
                write_win=cfg.slot_write_win,
                query_win=cfg.slot_query_win,
                top_k=cfg.slot_top_k,
                min_byte_lag=cfg.slot_min_byte_lag,
                max_entries=cfg.mem_max_entries,
            )
        elif self.memory_mode == "chunk_mla":
            self.chunk_mla = ChunkCompressedAttention(
                d_model=cfg.d_model,
                n_heads=cfg.mla_heads,
                d_latent=cfg.mla_latent_dim,
                n_surp=self.mid_layer_idx,
                max_entries=cfg.mem_max_entries,
            )

        # Byte-level LM head (weight-tied to `tok_emb`!) + detached lossless MTP-4 draft heads
        self.norm_f = V5RMSNorm(cfg.d_byte)
        self.lm_head = nn.Linear(cfg.d_byte, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.n_mtp = int(max(0, cfg.n_mtp))
        self.mtp_loss_weight = float(cfg.mtp_loss_weight)
        self.mtp_projs = nn.ModuleList(
            [nn.Linear(cfg.d_byte, cfg.d_byte, bias=False) for _ in range(self.n_mtp)]
        )
        self.mtp_norms = nn.ModuleList([V5RMSNorm(cfg.d_byte) for _ in range(self.n_mtp)])
        with torch.no_grad():
            for p in self.mtp_projs:
                nn.init.normal_(p.weight, std=0.02)

        self._last_h_dec: Optional[torch.Tensor] = None
        self._last_mtp_loss: Optional[torch.Tensor] = None

    @property
    def byte_chunker(self) -> ThinByteSkin:
        return self.byte_skin

    @property
    def semantic_store(self) -> Optional[ChunkSlotMemory]:
        return self.slot_memory

    def get_sparsity_loss(self) -> torch.Tensor:
        return torch.zeros((), device=self.tok_emb.weight.device, dtype=torch.float32)

    def compute_mtp_logits_from_h(
        self, h_dec: torch.Tensor, *, detach_base: bool = False
    ) -> List[torch.Tensor]:
        if self.n_mtp <= 0:
            return []
        hb = h_dec.detach() if detach_base else h_dec
        hn = fast_rms_norm(hb, self.norm_f)
        w_lm = self.lm_head.weight.detach() if detach_base else self.lm_head.weight
        outs: List[torch.Tensor] = []
        for k in range(self.n_mtp):
            hk = hb + F.silu(self.mtp_projs[k](hn))
            outs.append(F.linear(fast_rms_norm(hk, self.mtp_norms[k]), w_lm))
        return outs

    def compute_mtp_loss(self, targets: torch.Tensor) -> torch.Tensor:
        if self.n_mtp <= 0 or self.mtp_loss_weight <= 0.0 or self._last_h_dec is None:
            return torch.zeros((), device=targets.device, dtype=torch.float32)
        h_dec = self._last_h_dec
        T = targets.size(1)
        # Detach base `h_dec` & `lm_head.weight` so MTP draft heads impose 0.0000 BPB tax on primary LM!
        mtp_logits = self.compute_mtp_logits_from_h(h_dec, detach_base=True)
        acc: Optional[torch.Tensor] = None
        cnt = 0
        for k, lg_k in enumerate(mtp_logits):
            shift = k + 1  # predicts targets[:, shift:] from position [:, :-shift]
            if T <= shift:
                continue
            ce_k = F.cross_entropy(
                lg_k[:, :-shift, :].float().reshape(-1, lg_k.size(-1)),
                targets[:, shift:].reshape(-1),
                ignore_index=-100,
            )
            acc = ce_k if acc is None else (acc + ce_k)
            cnt += 1
        if acc is None or cnt == 0:
            return torch.zeros((), device=targets.device, dtype=torch.float32)
        loss = (acc / float(cnt)) * self.mtp_loss_weight
        self._last_mtp_loss = loss.detach()
        return loss

    def _forward_trunk(
        self,
        z_in: torch.Tensor,
        h_lex: torch.Tensor,
        token_ids: torch.Tensor,
        gather_pos: torch.Tensor,
        valid_chunk: torch.Tensor,
        *,
        slot_state: Optional[SlotMemoryStreamState] = None,
        mla_state: Optional[ChunkMLAStreamState] = None,
        byte_offset_base: int = 0,
        chunk_offset_base: int = 0,
    ) -> Tuple[
        torch.Tensor,
        Optional[SlotMemoryChunkCache],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[dict[str, torch.Tensor]],
        Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ]:
        h = z_in
        dt = h.dtype
        use_fast_ar = dt != torch.float64 and hasattr(F, "rms_norm")
        if use_fast_ar:
            q_eff = torch.stack(
                [ar.key_norm.weight.to(dt) * ar.query.to(dt) for ar in self.attnres_mixers],
                dim=-1,
            )
            ar_eps = float(self.attnres_mixers[0].key_norm.eps)
            h_f = F.rms_norm(h, (h.size(-1),), None, ar_eps)
            hist_h = [h]
            hist_scores = [torch.matmul(h_f, q_eff)]
        else:
            hist_h = [h]
            hist_scores = []

        def _ar_push_mix(h_new: torch.Tensor, ar_i: int) -> torch.Tensor:
            hist_h.append(h_new)
            if use_fast_ar:
                hn = F.rms_norm(h_new, (h_new.size(-1),), None, ar_eps)
                hist_scores.append(torch.matmul(hn, q_eff))
                lg = torch.stack([sc[..., ar_i] for sc in hist_scores], dim=-1)
                w = F.softmax(lg.float(), dim=-1).to(dt)
                out = w[..., 0:1] * hist_h[0]
                for k in range(1, len(hist_h)):
                    out = out + w[..., k : k + 1] * hist_h[k]
                return out
            return self.attnres_mixers[ar_i](hist_h)

        u_mid_list: List[torch.Tensor] = []
        slot_cache: Optional[SlotMemoryChunkCache] = None
        prev1 = prev2 = prev3 = None
        write_pack: Optional[dict[str, torch.Tensor]] = None
        mla_pack: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        ar_idx = 0

        for i in range(self.n_layers):
            dp_out, _ = self.dp_layers[i].forward_commit(
                fast_rms_norm(h, self.dp_norms[i]),
                h_lex,
                need_s_hist=False,
            )
            h = _ar_push_mix(h + dp_out, ar_idx)
            ar_idx += 1
            if i < self.mid_layer_idx:
                u_i = self.dp_layers[i].last_query_surprise
                assert u_i is not None
                u_mid_list.append(u_i.mean(dim=-1, keepdim=True))

            mlp_out = self.mem_mlps[i](fast_rms_norm(h, self.mem_mlp_norms[i]))
            h = _ar_push_mix(h + mlp_out, ar_idx)
            ar_idx += 1

            # Mid-trunk chunk-cadence memory read + write right after layer `mid_layer_idx - 1`
            if i + 1 == self.mid_layer_idx:
                u_mid = torch.cat(u_mid_list, dim=-1)  # (B, M, mid_layer_idx)
                if self.slot_memory is not None:
                    delta_h, slot_cache, prev1, prev2, prev3, write_pack = (
                        self.slot_memory.query_and_write_mid_trunk(
                            h,
                            u_mid,
                            token_ids,
                            gather_pos,
                            valid_chunk,
                            state=slot_state,
                            byte_offset_base=byte_offset_base,
                            chunk_offset_base=chunk_offset_base,
                        )
                    )
                    h = h + delta_h
                elif self.chunk_mla is not None:
                    delta_h, c_kv_new, b_new, ev_new = self.chunk_mla.forward_batch(
                        h, u_mid, valid_chunk, state=mla_state
                    )
                    h = h + delta_h
                    mla_pack = (c_kv_new, b_new, ev_new)

        return h, slot_cache, prev1, prev2, prev3, write_pack, mla_pack

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        return_mtp: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, List[torch.Tensor]]:
        e_tok = self.tok_emb(token_ids)
        z_in, h_lex, ctx = self.byte_chunker.encode_to_chunks(e_tok, token_ids)
        assert ctx.gather_pos is not None

        z_bar, slot_cache, prev1, prev2, prev3, _, _ = self._forward_trunk(
            z_in, h_lex, token_ids, ctx.gather_pos, ctx.valid_chunk
        )
        dec_pre, h_dec, _, _, _ = self.byte_skin.decode_bytes_batch(z_bar, ctx)
        self._last_h_dec = h_dec

        lm_logits = self.lm_head(fast_rms_norm(h_dec, self.norm_f))
        if self.slot_memory is not None and slot_cache is not None:
            assert prev1 is not None and prev2 is not None and prev3 is not None
            logits = self.slot_memory.read_copy_and_fuse_batch(
                lm_logits, dec_pre, ctx.slot_idx, slot_cache, prev1, prev2, prev3
            )
        else:
            logits = lm_logits

        if return_mtp:
            return logits, self.compute_mtp_logits_from_h(h_dec)
        return logits


@dataclass
class CalciteV8StreamState:
    skin: ThinByteSkinState
    dp_states: List[DeltaProductStreamState]
    slot_state: Optional[SlotMemoryStreamState] = None
    mla_state: Optional[ChunkMLAStreamState] = None
    total_bytes: int = 0
    chunk_pos: int = 0
    backbone_ticks: int = 0
    item_states: Optional[List["CalciteV8StreamState"]] = None

    def memory_bytes(self) -> int:
        if self.item_states is not None:
            return self.item_states[0].memory_bytes()
        total = self.skin.memory_bytes()
        for ds in self.dp_states:
            total += ds.memory_bytes()
        if self.slot_state is not None:
            total += self.slot_state.memory_bytes()
        if self.mla_state is not None:
            total += self.mla_state.memory_bytes()
        return total

    def clone(self) -> "CalciteV8StreamState":
        if self.item_states is not None:
            return CalciteV8StreamState(
                skin=self.skin.clone(),
                dp_states=[],
                item_states=[s.clone() for s in self.item_states],
                total_bytes=self.total_bytes,
                chunk_pos=self.chunk_pos,
                backbone_ticks=self.backbone_ticks,
            )
        return CalciteV8StreamState(
            skin=self.skin.clone(),
            dp_states=[
                DeltaProductStreamState(
                    S_mat=ds.S_mat.clone(),
                    ring_z=ds.ring_z.clone(),
                    running_z_sum=ds.running_z_sum.clone(),
                    z_ptr=int(ds.z_ptr),
                    step_count=int(ds.step_count),
                )
                for ds in self.dp_states
            ],
            slot_state=self.slot_state.clone() if self.slot_state is not None else None,
            mla_state=self.mla_state.clone() if self.mla_state is not None else None,
            total_bytes=int(self.total_bytes),
            chunk_pos=int(self.chunk_pos),
            backbone_ticks=int(self.backbone_ticks),
        )


class CalciteV8StreamEngine:
    """Exact `O(1)` streaming inference engine for `CalciteV8LM` with lossless `MTP-4` burst mode."""

    def __init__(self, model: CalciteV8LM):
        self.model = model

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> CalciteV8StreamState:
        m = self.model
        if batch_size > 1:
            items = [self.init_state(1, device, dtype) for _ in range(batch_size)]
            return CalciteV8StreamState(
                skin=items[0].skin,
                dp_states=[],
                item_states=items,
            )
        skin = m.byte_skin.init_stream_state(1, device, dtype)
        dp_states = [dp.init_stream_state(1, device, dtype) for dp in m.dp_layers]
        slot_state = (
            m.slot_memory.init_stream_state(1, device, dtype)
            if m.slot_memory is not None
            else None
        )
        mla_state = (
            m.chunk_mla.init_stream_state(1, device, dtype)
            if m.chunk_mla is not None
            else None
        )
        return CalciteV8StreamState(
            skin=skin,
            dp_states=dp_states,
            slot_state=slot_state,
            mla_state=mla_state,
        )

    @torch.no_grad()
    def _step_trunk(
        self,
        z_in_t: torch.Tensor,
        h_lex_t: torch.Tensor,
        state: CalciteV8StreamState,
    ) -> torch.Tensor:
        m = self.model
        h = z_in_t
        hist_h = [h]
        ar_idx = 0
        u_mid_list: List[torch.Tensor] = []

        for i in range(m.n_layers):
            dp_out = m.dp_layers[i].step(
                fast_rms_norm(h, m.dp_norms[i]),
                h_lex_t,
                state.dp_states[i],
            )
            h = h + dp_out
            hist_h.append(h)
            h = m.attnres_mixers[ar_idx](hist_h)
            ar_idx += 1
            if i < m.mid_layer_idx:
                u_i = m.dp_layers[i].last_query_surprise
                assert u_i is not None
                u_mid_list.append(u_i.mean(dim=-1))  # (1, 1)

            mlp_out = m.mem_mlps[i](fast_rms_norm(h, m.mem_mlp_norms[i]))
            h = h + mlp_out
            hist_h.append(h)
            h = m.attnres_mixers[ar_idx](hist_h)
            ar_idx += 1

            if i + 1 == m.mid_layer_idx:
                u_mid = torch.cat(u_mid_list, dim=-1)  # (1, mid_layer_idx)
                if m.slot_memory is not None and state.slot_state is not None:
                    delta_h = m.slot_memory.query_and_write_chunk_step(
                        h, u_mid, state.chunk_pos, state.total_bytes, state.slot_state
                    )
                    h = h + delta_h
                elif m.chunk_mla is not None and state.mla_state is not None:
                    delta_h = m.chunk_mla.step(h, u_mid, state.chunk_pos, state.mla_state)
                    h = h + delta_h

        state.chunk_pos += 1
        state.backbone_ticks += 1
        return h

    @torch.no_grad()
    def step_with_hdec(
        self,
        token_t: torch.Tensor,
        state: CalciteV8StreamState,
    ) -> Tuple[torch.Tensor, torch.Tensor, CalciteV8StreamState]:
        if state.item_states is not None:
            outs_l, outs_h = [], []
            for b in range(len(state.item_states)):
                lb, hb, _ = self.step_with_hdec(token_t[b : b + 1], state.item_states[b])
                outs_l.append(lb)
                outs_h.append(hb)
            state.total_bytes = state.item_states[0].total_bytes
            state.chunk_pos = max(s.chunk_pos for s in state.item_states)
            state.backbone_ticks = sum(s.backbone_ticks for s in state.item_states)
            return torch.cat(outs_l, dim=0), torch.cat(outs_h, dim=0), state

        m = self.model
        tok_1 = token_t.view(-1)
        e_tok_t = m.tok_emb(tok_1)

        # 1. Byte encoding + optional chunk projection
        fire_t, off_t, win8_t, h_byte_t, z_in_t, h_lex_t = m.byte_skin.encode_byte_step(
            tok_1, e_tok_t, state.skin
        )
        # 2. Zero-matmul byte push into slot memory rings
        prev1 = prev2 = prev3 = None
        if m.slot_memory is not None and state.slot_state is not None:
            prev1, prev2, prev3 = m.slot_memory.push_byte_step(tok_1, state.slot_state)

        # 3. Optional chunk tick (runs 1x per ~5 bytes!)
        if bool(fire_t[0].item()):
            assert z_in_t is not None and h_lex_t is not None
            z_bar_t = self._step_trunk(z_in_t, h_lex_t, state)
            m.byte_skin.commit_chunk_to_byte(z_bar_t, state.skin)

        # 4. Local byte decode (`d_byte` width)
        dec_pre_t, h_dec_t = m.byte_skin.decode_byte_step(h_byte_t, win8_t, off_t, state.skin)
        lm_logits = m.lm_head(fast_rms_norm(h_dec_t, m.norm_f))

        # 5. Zero-conv byte copy over ONLY K=4 already-fetched chunk payloads
        if m.slot_memory is not None and state.slot_state is not None:
            assert prev1 is not None and prev2 is not None and prev3 is not None
            logits = m.slot_memory.read_copy_and_fuse_step(
                lm_logits, dec_pre_t, prev1, prev2, prev3, state.slot_state
            )
        else:
            logits = lm_logits

        state.total_bytes += 1
        if state.slot_state is not None:
            state.slot_state.byte_pos = state.total_bytes
        return logits, h_dec_t, state

    @torch.no_grad()
    def step(
        self, token_t: torch.Tensor, state: CalciteV8StreamState
    ) -> Tuple[torch.Tensor, CalciteV8StreamState]:
        logits, _, state = self.step_with_hdec(token_t, state)
        return logits, state

    @torch.no_grad()
    def prefill(
        self,
        prompt_ids: torch.Tensor,
        *,
        state: Optional[CalciteV8StreamState] = None,
        return_all_logits: bool = False,
    ) -> Tuple[torch.Tensor, CalciteV8StreamState]:
        """
        Parallel batch prefill for fresh prompts (`state is None`) or exact chunk-preserving
        continuation (`state is not None`).
        """
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        B, T = prompt_ids.shape
        dev = prompt_ids.device
        dt = self.model.tok_emb.weight.dtype

        if B > 1 or state is not None or T <= 4:
            st = self.init_state(B, dev, dt) if state is None else state
            all_lg: List[torch.Tensor] = []
            last_lg = torch.zeros((B, self.model.cfg.vocab_size), device=dev, dtype=torch.float32)
            for t in range(T):
                last_lg, st = self.step(prompt_ids[:, t], st)
                if return_all_logits:
                    all_lg.append(last_lg.unsqueeze(1))
            if return_all_logits:
                return torch.cat(all_lg, dim=1), st
            return last_lg, st

        # Fast parallel prefill for fresh `B=1` prompt
        m = self.model
        st = self.init_state(1, dev, dt)
        e_tok = m.tok_emb(prompt_ids)
        z_in, h_lex, ctx, final_win8, final_ws, final_pu, final_rl = m.byte_skin.encode_chunks(
            prompt_ids, e_tok
        )
        assert ctx.gather_pos is not None
        M = int(ctx.valid_chunk.sum().item())

        # Run trunk layer-by-layer with exact prefill state capture
        h = z_in
        hist_h = [h]
        ar_idx = 0
        u_mid_list: List[torch.Tensor] = []
        slot_cache: Optional[SlotMemoryChunkCache] = None
        prev1 = prev2 = prev3 = None
        write_pack: Optional[dict[str, torch.Tensor]] = None
        mla_pack: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

        for i in range(m.n_layers):
            dp_out = m.dp_layers[i].prefill_with_state(
                fast_rms_norm(h, m.dp_norms[i]),
                h_lex,
                st.dp_states[i],
            )
            h = h + dp_out
            hist_h.append(h)
            h = m.attnres_mixers[ar_idx](hist_h)
            ar_idx += 1
            if i < m.mid_layer_idx:
                u_i = m.dp_layers[i].last_query_surprise
                assert u_i is not None
                u_mid_list.append(u_i.mean(dim=-1, keepdim=True))

            mlp_out = m.mem_mlps[i](fast_rms_norm(h, m.mem_mlp_norms[i]))
            h = h + mlp_out
            hist_h.append(h)
            h = m.attnres_mixers[ar_idx](hist_h)
            ar_idx += 1

            if i + 1 == m.mid_layer_idx:
                u_mid = torch.cat(u_mid_list, dim=-1)
                if m.slot_memory is not None:
                    delta_h, slot_cache, prev1, prev2, prev3, write_pack = (
                        m.slot_memory.query_and_write_mid_trunk(
                            h, u_mid, prompt_ids, ctx.gather_pos, ctx.valid_chunk
                        )
                    )
                    h = h + delta_h
                elif m.chunk_mla is not None:
                    delta_h, c_kv_new, b_new, ev_new = m.chunk_mla.forward_batch(
                        h, u_mid, ctx.valid_chunk
                    )
                    h = h + delta_h
                    mla_pack = (c_kv_new, b_new, ev_new)

        dec_pre, h_dec, final_z_byte, final_dec_s, final_dec_ring = (
            m.byte_skin.decode_bytes_batch(h, ctx)
        )
        lm_logits = m.lm_head(fast_rms_norm(h_dec, m.norm_f))
        if m.slot_memory is not None and slot_cache is not None:
            assert prev1 is not None and prev2 is not None and prev3 is not None
            logits_all = m.slot_memory.read_copy_and_fuse_batch(
                lm_logits, dec_pre, ctx.slot_idx, slot_cache, prev1, prev2, prev3
            )
        else:
            logits_all = lm_logits

        # Populate exact streaming states
        st.skin.c_win8_ring.copy_(final_win8)
        st.skin.cur_z_byte.copy_(final_z_byte)
        st.skin.dec_s.copy_(final_dec_s)
        st.skin.dec_u_ring.copy_(final_dec_ring)
        st.skin.dec_ptr = 0
        st.skin.prev_ws.copy_(final_ws)
        st.skin.prev_punct.copy_(final_pu)
        st.skin.run_len.copy_(final_rl)
        st.skin.step_idx = T
        st.total_bytes = T
        st.chunk_pos = M
        st.backbone_ticks = M

        if m.slot_memory is not None and st.slot_state is not None and write_pack is not None:
            ss = st.slot_state
            ss.ring_z_w.copy_(write_pack["final_zw"])
            ss.ring_z_q.copy_(write_pack["final_zq"])
            ss.ring_tok.copy_(write_pack["final_rt"])
            for ci in range(M):
                m.slot_memory.write_slot_to_state(
                    write_pack["k_lex"][:, ci],
                    write_pack["k_sem"][:, ci],
                    write_pack["v_slot"][:, ci],
                    write_pack["payload_tok"][:, ci],
                    write_pack["b_slot"][:, ci],
                    write_pack["evict_score"][:, ci],
                    int(write_pack["write_chunk_pos"][0, ci].item()),
                    int(write_pack["write_byte_pos"][0, ci].item()),
                    ss,
                )
            assert slot_cache is not None
            last_m = max(0, M - 1)
            ss.cur_top_payload.copy_(slot_cache.top_payload[:, last_m])
            ss.cur_p_slot.copy_(slot_cache.p_slot[:, last_m])
            ss.cur_c_hit.copy_(slot_cache.c_hit[:, last_m])
            ss.cur_has_vis.copy_(slot_cache.has_vis[:, last_m])
            ss.cur_lex_max.copy_(slot_cache.lex_max[:, last_m])
            ss.byte_pos = T

        if m.chunk_mla is not None and st.mla_state is not None and mla_pack is not None:
            c_kv_new, b_new, ev_new = mla_pack
            for ci in range(M):
                m.chunk_mla.write_chunk_to_state(
                    c_kv_new[:, ci], b_new[:, ci], ev_new[:, ci], ci, st.mla_state
                )

        if return_all_logits:
            return logits_all, st
        return logits_all[:, -1, :], st

    def _predict_nofire_burst_len(
        self,
        cand_ids: List[int],
        skin: ThinByteSkinState,
    ) -> int:
        """Pure-scalar causal check of how many consecutive candidate bytes keep `fire == False`."""
        p_ws = bool(skin.prev_ws[0].item())
        p_pu = bool(skin.prev_punct[0].item())
        rl = int(skin.run_len[0].item())
        step_i = int(skin.step_idx)
        pad_id = self.model.byte_skin.pad_token_id
        max_span = self.model.byte_skin.max_utf8_bytes

        n_ok = 0
        for tid in cand_ids:
            if step_i == 0:
                break
            valid = tid != pad_id
            raw = tid - 3
            is_byte = valid and (3 <= tid <= 258)
            is_cont = is_byte and ((raw & 0xC0) == 0x80)
            can_fire = valid and (not is_cont)
            is_ws = is_byte and (raw == 0x20 or (0x09 <= raw <= 0x0D))
            is_alnum = is_byte and (
                (0x30 <= raw <= 0x39)
                or (0x41 <= raw <= 0x5A)
                or (0x61 <= raw <= 0x7A)
                or (raw == 0x5F)
                or (raw >= 0xC0)
            )
            is_pu = is_byte and (not is_ws) and (not is_alnum) and (not is_cont)
            b_raw = can_fire and ((is_ws and (not p_ws)) or (p_pu and is_alnum))
            fire = can_fire and (b_raw or (rl >= max_span))
            if fire:
                break
            n_ok += 1
            p_ws = is_ws
            p_pu = is_pu
            rl = rl + 1 if valid else rl
            step_i += 1
        return n_ok

    @torch.no_grad()
    def generate_burst_mtp(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_bytes: int = 64,
        eos_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, CalciteV8StreamState, dict[str, float]]:
        """
        100% lossless greedy `MTP-4` self-speculative burst decoding (`B=1`).
        Verifies consecutive `nofire` drafted bytes in ONE batched narrow-skin forward pass
        with zero trunk calls and zero Ring512 scans, returning bit-identical output to `step()`.
        """
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        assert prompt_ids.size(0) == 1
        dev = prompt_ids.device
        m = self.model
        n_gen = int(max_new_bytes)
        if n_gen <= 0:
            _, st = self.prefill(prompt_ids, return_all_logits=False)
            return prompt_ids, st, {"mean_bytes_per_verify": 1.0, "burst_accept_rate": 0.0}

        # Prefill up to T-1 then step final prompt token to get `h_dec` for initial draft
        if prompt_ids.size(1) > 1:
            _, st = self.prefill(prompt_ids[:, :-1], return_all_logits=False)
        else:
            st = self.init_state(1, dev, m.tok_emb.weight.dtype)
        last_lg, last_hdec, st = self.step_with_hdec(prompt_ids[:, -1], st)

        gen_ids: List[int] = []
        next_id = int(last_lg[0].argmax(dim=-1).item())
        eos_i = int(eos_token_id) if eos_token_id is not None else -1

        total_verify_calls = 0
        total_emitted = 0
        total_draft_checked = 0
        total_draft_accepted = 0

        while len(gen_ids) < n_gen:
            gen_ids.append(next_id)
            total_emitted += 1
            if eos_token_id is not None and next_id == eos_i:
                break
            if len(gen_ids) >= n_gen:
                break

            # Draft `n_mtp` future bytes from `last_hdec`
            if m.n_mtp > 0:
                mtp_lgs = m.compute_mtp_logits_from_h(last_hdec)
                draft_ids = [int(lg[0].argmax(dim=-1).item()) for lg in mtp_lgs]
            else:
                draft_ids = []

            rem = n_gen - len(gen_ids)
            cands = [next_id, *draft_ids[: max(0, rem - 1)]]
            k_nf = self._predict_nofire_burst_len(cands, st.skin)

            if k_nf <= 1:
                # Either `next_id` fires the trunk or draft[0] fires -> single exact step
                total_verify_calls += 1
                last_lg, last_hdec, st = self.step_with_hdec(
                    torch.tensor([next_id], device=dev, dtype=torch.long), st
                )
                next_id = int(last_lg[0].argmax(dim=-1).item())
                continue

            # Batched lossless verification of `k_nf` consecutive `nofire` bytes!
            total_verify_calls += 1
            burst_toks = torch.tensor([cands[:k_nf]], device=dev, dtype=torch.long)  # (1, k_nf)
            e_seq = m.tok_emb(burst_toks)
            win8_seq, _ = m.byte_skin._build_win8_batch(e_seq, init_win8=st.skin.c_win8_ring)

            # Build exact offset sequence without mutating `st` yet
            rl0 = int(st.skin.run_len[0].item())
            off_list: List[int] = []
            cur_rl = rl0
            for tid in cands[:k_nf]:
                off_list.append(min(cur_rl, m.byte_skin.max_utf8_bytes))
                if tid != m.byte_skin.pad_token_id:
                    cur_rl += 1
            off_seq = torch.tensor([off_list], device=dev, dtype=torch.long)

            dec_pre_seq, h_dec_seq, _, _ = m.byte_skin.decode_nofire_burst(
                e_seq, win8_seq, off_seq, st.skin
            )
            lm_seq = m.lm_head(fast_rms_norm(h_dec_seq, m.norm_f))

            if m.slot_memory is not None and st.slot_state is not None:
                # Compute exact (prev1, prev2, prev3) for each burst byte via `ring_tok`
                pad3 = st.slot_state.ring_tok[:, -3:].to(device=dev, dtype=torch.long)
                ext = torch.cat((pad3, burst_toks), dim=1)
                p1_s, p2_s, p3_s = ext[:, 3:], ext[:, 2:-1], ext[:, 1:-2]
                dummy_slot = torch.zeros((1, k_nf), device=dev, dtype=torch.long)
                dummy_hc = torch.zeros((1, k_nf), device=dev, dtype=torch.bool)
                dummy_cache = SlotMemoryChunkCache(
                    top_payload=st.slot_state.cur_top_payload.unsqueeze(1),
                    p_slot=st.slot_state.cur_p_slot.unsqueeze(1),
                    c_hit=st.slot_state.cur_c_hit.unsqueeze(1),
                    has_vis=st.slot_state.cur_has_vis.unsqueeze(1),
                    lex_max=st.slot_state.cur_lex_max.unsqueeze(1),
                )
                logits_seq = m.slot_memory.read_copy_and_fuse_batch(
                    lm_seq,
                    dec_pre_seq,
                    dummy_slot,
                    dummy_cache,
                    p1_s,
                    p2_s,
                    p3_s,
                    has_chunk=dummy_hc,
                    state=st.slot_state,
                )
            else:
                logits_seq = lm_seq

            pred_ids = [int(logits_seq[0, j].argmax(dim=-1).item()) for j in range(k_nf)]
            # Accept longest exact matching prefix against `cands[1:]`
            n_acc = 0
            for j in range(k_nf - 1):
                total_draft_checked += 1
                if pred_ids[j] == cands[j + 1]:
                    n_acc += 1
                    total_draft_accepted += 1
                else:
                    break

            # Advance exact state for the `1 + n_acc` verified tokens (zero trunk calls!)
            n_commit = 1 + n_acc
            for j in range(n_commit):
                tid_j = cands[j]
                t_j = torch.tensor([tid_j], device=dev, dtype=torch.long)
                e_j = e_seq[:, j, :]
                _, off_j, win8_j, h_byte_j, _, _ = m.byte_skin.encode_byte_step(t_j, e_j, st.skin)
                if m.slot_memory is not None and st.slot_state is not None:
                    m.slot_memory.push_byte_step(t_j, st.slot_state)
                # Advance narrow dec_ssm state exactly
                z_off_j = (
                    fast_rms_norm(st.skin.cur_z_byte, m.byte_skin.dechunk_byte_norm)
                    + m.byte_skin.byte_offset_emb(off_j)
                )
                dec_in_j = h_byte_j + m.byte_skin.dec_fuse(
                    fast_rms_norm(torch.cat((z_off_j, win8_j), dim=-1), m.byte_skin.dec_fuse_norm)
                )
                _, new_ptr = m.byte_skin.dec_ssm.step(
                    dec_in_j, st.skin.dec_s, st.skin.dec_u_ring, st.skin.dec_ptr
                )
                st.skin.dec_ptr = int(new_ptr)
                st.total_bytes += 1
                if st.slot_state is not None:
                    st.slot_state.byte_pos = st.total_bytes

            # Emit the `n_acc` accepted draft bytes (`cands[1..n_acc]`)
            hit_eos = False
            for j in range(n_acc):
                tok_em = cands[j + 1]
                gen_ids.append(tok_em)
                total_emitted += 1
                if eos_token_id is not None and tok_em == eos_i:
                    hit_eos = True
                    break
                if len(gen_ids) >= n_gen:
                    break
            if hit_eos or len(gen_ids) >= n_gen:
                break

            next_id = pred_ids[n_acc]
            last_hdec = h_dec_seq[:, n_acc, :]

        gen_t = torch.tensor([gen_ids], device=dev, dtype=prompt_ids.dtype)
        stats = {
            "mean_bytes_per_verify": float(total_emitted) / float(max(1, total_verify_calls)),
            "burst_accept_rate": float(total_draft_accepted) / float(max(1, total_draft_checked)),
            "total_emitted": float(total_emitted),
            "total_verify_calls": float(total_verify_calls),
        }
        return torch.cat((prompt_ids, gen_t), dim=1), st, stats


def build_calcite_v8_config(
    arm: str = "v8_thinskin_slotmem",
    tier_name: str = "S1_5M",
    *,
    mem_max_entries: int | None = 512,
    n_mtp: int = 3,
    smoke: bool = False,
) -> CalciteV8Config:
    """
    Iso-parameter config builder matching `Calcite v7 R4_PureDP_PtrV6` (`~5.86M` @ `S1_5M`,
    `~24.1M` @ `S2_25M`, `~85.5M` @ `S3_85M`):
    - `v8_thinskin_slotmem`: `ThinByteSkin` (`d_byte=d_model/2..3`) + deeper `6L/9L/12L`
      `PureDP(D=32, n_h=4)` + mid-trunk `ChunkSlotMemory(Ring512)` + lossless `MTP-4`.
    - `v8_thinskin_slotmem_d64`: single-axis A/B replacing `DP(D=32, n_h=4)` with
      `DP(H/2, D=64, n_h=2)` (2x associative capacity per head, 2x fewer sequential steps).
    - `v8_zero_chunkmla`: single-axis A/B deleting `ChunkSlotMemory` entirely and inserting
      ONE compressed `ChunkCompressedAttention(d_latent=32, Ring512)` at mid-trunk.
    """
    arm_l = str(arm).lower()
    valid_arms = (
        "v8_thinskin_slotmem",
        "v8_thinskin_slotmem_d64",
        "v8_zero_chunkmla",
        "v8_wideskin256_slotmem",
        "v82_crisp4l_slotmem",
    )
    if arm_l not in valid_arms:
        raise ValueError(f"Unknown Calcite v8 arm `{arm}`: expected {valid_arms}")

    if smoke:
        if arm_l == "v82_crisp4l_slotmem":
            base_d, d_byte, d_char, b_dff, enc_dff = 128, 128, 16, 160, 160
            n_layers, mid_idx, per_byte_enc = 4, 2, True
            m_heads, m_dim, n_h, mem_dff, mem_mode = 4, 16, 4, 224, "slot_mem"
        elif arm_l == "v8_wideskin256_slotmem":
            base_d, d_byte, d_char, b_dff, enc_dff = 128, 128, 16, 160, 128
            n_layers, mid_idx, per_byte_enc = 4, 2, False
            m_heads, m_dim, n_h, mem_dff, mem_mode = 4, 16, 4, 192, "slot_mem"
        else:
            base_d, d_byte, d_char, b_dff, enc_dff = 128, 64, 16, 128, 128
            n_layers, mid_idx, per_byte_enc = 4, 2, False
            if arm_l == "v8_thinskin_slotmem_d64":
                m_heads, m_dim, n_h, mem_dff = 2, 32, 2, 224
            else:
                m_heads, m_dim, n_h, mem_dff = 4, 16, 4, 224
            mem_mode = "chunk_mla" if arm_l == "v8_zero_chunkmla" else "slot_mem"
        cap = min(int(mem_max_entries), 16) if mem_max_entries is not None else None
        return CalciteV8Config(
            d_model=base_d,
            d_byte=d_byte,
            d_char=d_char,
            byte_d_ff=b_dff,
            enc_chunk_d_ff=enc_dff,
            use_per_byte_enc_mlp=per_byte_enc,
            n_layers=n_layers,
            mid_layer_idx=mid_idx,
            mem_d_ff=mem_dff,
            mem_heads=m_heads,
            mem_dim=m_dim,
            n_h=n_h,
            alpha_rank=16,
            out_gate_rank=16,
            memory_mode=mem_mode,
            mem_max_entries=cap,
            slot_lex_dim_per_head=16,
            slot_sem_dim=16,
            slot_val_dim=24,
            slot_ptr_dim=16,
            mla_heads=2,
            mla_latent_dim=16,
            n_mtp=n_mtp,
        )

    if tier_name == "S1_5M":
        # Target exact iso-param ~5.82M matching `V7 R4_PureDP_PtrV6` (5,824,926 params)!
        if arm_l == "v82_crisp4l_slotmem":
            # Exact single-axis causal match to V7 CrispSpaceByte(256)+4L PureDP, swapping DensePtrV6 -> ChunkSlotMemory + MTP-4!
            base_d, d_byte, d_char, b_dff, enc_dff = 256, 256, 32, 352, 352
            n_layers, mid_idx, per_byte_enc = 4, 2, True
            m_heads, m_dim, n_h, mem_dff, mem_mode = 4, 32, 4, 960, "slot_mem"
        elif arm_l == "v8_wideskin256_slotmem":
            # Full-width d_byte=256 decoder + ZERO-matmul nofire encoder + 5L trunk (+25% depth vs V7 4L!)
            base_d, d_byte, d_char, b_dff, enc_dff = 256, 256, 32, 352, 256
            n_layers, mid_idx, per_byte_enc = 5, 2, False
            m_heads, m_dim, n_h, mem_dff, mem_mode = 4, 32, 4, 704, "slot_mem"
        else:
            base_d, d_byte, d_char, b_dff, enc_dff = 256, 128, 32, 256, 256
            n_layers, mid_idx, per_byte_enc = 6, 3, False
            if arm_l == "v8_thinskin_slotmem":
                m_heads, m_dim, n_h, mem_dff, mem_mode = 4, 32, 4, 640, "slot_mem"
            elif arm_l == "v8_thinskin_slotmem_d64":
                m_heads, m_dim, n_h, mem_dff, mem_mode = 2, 64, 2, 832, "slot_mem"
            else:
                m_heads, m_dim, n_h, mem_dff, mem_mode = 4, 32, 4, 640, "chunk_mla"
        return CalciteV8Config(
            d_model=base_d,
            d_byte=d_byte,
            d_char=d_char,
            byte_d_ff=b_dff,
            enc_chunk_d_ff=enc_dff,
            use_per_byte_enc_mlp=per_byte_enc,
            n_layers=n_layers,
            mid_layer_idx=mid_idx,
            mem_d_ff=mem_dff,
            mem_heads=m_heads,
            mem_dim=m_dim,
            n_h=n_h,
            alpha_rank=24,
            out_gate_rank=24,
            memory_mode=mem_mode,
            mem_max_entries=mem_max_entries,
            slot_lex_dim_per_head=24,
            slot_sem_dim=20,
            slot_val_dim=24,
            slot_ptr_dim=16,
            mla_heads=4,
            mla_latent_dim=32,
            n_mtp=n_mtp,
        )

    if tier_name == "S2_25M":
        # Target ~24.1M iso-param
        if arm_l == "v82_crisp4l_slotmem":
            base_d, d_byte, d_char, b_dff, enc_dff = 448, 448, 32, 640, 640
            n_layers, mid_idx, per_byte_enc = 6, 3, True
            m_heads, m_dim, n_h, mem_dff, mem_mode = 6, 32, 4, 1408, "slot_mem"
        elif arm_l == "v8_wideskin256_slotmem":
            base_d, d_byte, d_char, b_dff, enc_dff = 448, 384, 32, 640, 448
            n_layers, mid_idx, per_byte_enc = 7, 3, False
            m_heads, m_dim, n_h, mem_dff, mem_mode = 6, 32, 4, 1152, "slot_mem"
        else:
            base_d, d_byte, d_char, b_dff, enc_dff = 448, 192, 32, 384, 448
            n_layers, mid_idx, per_byte_enc = 9, 4, False
            if arm_l == "v8_thinskin_slotmem":
                m_heads, m_dim, n_h, mem_dff, mem_mode = 6, 32, 4, 1152, "slot_mem"
            elif arm_l == "v8_thinskin_slotmem_d64":
                m_heads, m_dim, n_h, mem_dff, mem_mode = 3, 64, 2, 1408, "slot_mem"
            else:
                m_heads, m_dim, n_h, mem_dff, mem_mode = 6, 32, 4, 1152, "chunk_mla"
        return CalciteV8Config(
            d_model=base_d,
            d_byte=d_byte,
            d_char=d_char,
            byte_d_ff=b_dff,
            enc_chunk_d_ff=enc_dff,
            use_per_byte_enc_mlp=per_byte_enc,
            n_layers=n_layers,
            mid_layer_idx=mid_idx,
            mem_d_ff=mem_dff,
            mem_heads=m_heads,
            mem_dim=m_dim,
            n_h=n_h,
            alpha_rank=24,
            out_gate_rank=24,
            memory_mode=mem_mode,
            mem_max_entries=mem_max_entries,
            slot_lex_dim_per_head=24,
            slot_sem_dim=24,
            slot_val_dim=28,
            slot_ptr_dim=16,
            mla_heads=6,
            mla_latent_dim=32,
            n_mtp=n_mtp,
        )

    if tier_name == "S3_85M":
        # Target ~85.5M iso-param
        if arm_l == "v82_crisp4l_slotmem":
            base_d, d_byte, d_char, b_dff, enc_dff = 768, 768, 32, 1024, 1024
            n_layers, mid_idx, per_byte_enc = 8, 4, True
            m_heads, m_dim, n_h, mem_dff, mem_mode = 10, 32, 4, 2560, "slot_mem"
        elif arm_l == "v8_wideskin256_slotmem":
            base_d, d_byte, d_char, b_dff, enc_dff = 768, 512, 32, 1024, 768
            n_layers, mid_idx, per_byte_enc = 10, 5, False
            m_heads, m_dim, n_h, mem_dff, mem_mode = 10, 32, 4, 1920, "slot_mem"
        else:
            base_d, d_byte, d_char, b_dff, enc_dff = 768, 256, 32, 512, 768
            n_layers, mid_idx, per_byte_enc = 12, 6, False
            if arm_l == "v8_thinskin_slotmem":
                m_heads, m_dim, n_h, mem_dff, mem_mode = 10, 32, 4, 1856, "slot_mem"
            elif arm_l == "v8_thinskin_slotmem_d64":
                m_heads, m_dim, n_h, mem_dff, mem_mode = 5, 64, 2, 2304, "slot_mem"
            else:
                m_heads, m_dim, n_h, mem_dff, mem_mode = 10, 32, 4, 1856, "chunk_mla"
        return CalciteV8Config(
            d_model=base_d,
            d_byte=d_byte,
            d_char=d_char,
            byte_d_ff=b_dff,
            enc_chunk_d_ff=enc_dff,
            use_per_byte_enc_mlp=per_byte_enc,
            n_layers=n_layers,
            mid_layer_idx=mid_idx,
            mem_d_ff=mem_dff,
            mem_heads=m_heads,
            mem_dim=m_dim,
            n_h=n_h,
            alpha_rank=24,
            out_gate_rank=24,
            memory_mode=mem_mode,
            mem_max_entries=mem_max_entries,
            slot_lex_dim_per_head=24,
            slot_sem_dim=24,
            slot_val_dim=30,
            slot_ptr_dim=16,
            mla_heads=8,
            mla_latent_dim=32,
            n_mtp=n_mtp,
        )

    raise ValueError(f"Unknown tier `{tier_name}`: expected ('S1_5M', 'S2_25M', 'S3_85M')")
