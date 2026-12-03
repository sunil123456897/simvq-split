"""
Fast `Calcite v7-Minimal` Streaming Runners (`calcite_v7/fast_stream.py`, Phase S-Infer).

Provides zero-overhead `B=1` streaming execution for `Calcite v7-Minimal`
(`SpaceByteSSMChunker(crisp_win8=True, n_ssm=1)` + `p4b_pure_dp` + `DensePtr v3/v4/v5/v6`
fixed-cap Ring or `store=None`) on both GPU and CPU while preserving exact `< 2e-5` parity,
strict `O(1)` streaming RAM (`memory_bytes()` unchanged), and safe eager handoff:
1. `spacebyte_step_scalar_fsm`: bit-exact scalar SpaceByte boundary rule (eliminates mid-step
   GPU->CPU sync bubbles so each byte runs in ONE unified CUDA Graph replay).
2. `_MinimalCUDAGraphRunner`: captures 2 static CUDA Graphs (`g_step_nofire`, `g_step_fire`)
   fed by a single 80-byte `step_meta` H2D tensor, backed by `dp_step_triton` and the 4 fused
   `DensePtr` Triton kernels, with `weakref` attach/detach lifecycle protection.
3. `_MinimalCPUFastRunner`: single-thread AVX-512F/AVX2 C++ step runner (`fast_cpu_ops`)
   eliminating Python/ATen per-byte dispatch overhead on L3-resident `2-bit LUT` & `FP32` CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Tuple
import weakref

import torch
import torch.nn.functional as F

from calcite_v5.semantic_store import SurpriseGatedSemanticStore

from .dense_ptr import DensePtrV4Store, DensePtrV5Store, DensePtrV6Store
from .dp_triton import dp_step_triton, is_dp_triton_available
from .fast_cpu_ops import (
    attnres_mix_cpu,
    dec_fuse_prep_cpu,
    denseptr_fuse_logits_cpu,
    denseptr_push_byte_cpu,
    denseptr_read_step_cpu,
    dp_prep_cpu,
    dp_step_fused_cpu,
    enc_win8_step_cpu,
    is_fast_cpu_ops_available,
    linear_silu_linear_cpu,
    rms_norm_cpu,
    ssm_step_cpu,
)
from .fast_triton_ops import (
    denseptr_fuse_logits_triton,
    denseptr_ptr_scatter_triton,
    denseptr_push_byte_triton,
    denseptr_score_topk_triton,
    is_fast_triton_ops_available,
)
from .recurrent import fast_rms_norm
from .spacebyte_chunker import SpaceByteSSMChunker

if TYPE_CHECKING:
    from .model import CalciteV7LM
    from .stream_engine import CalciteV7StreamState


def spacebyte_step_scalar_fsm(
    tok_id: int,
    prev_ws: bool,
    prev_punct: bool,
    run_len: int,
    step_idx: int,
    pad_id: int,
    max_span: int,
) -> Tuple[bool, int, bool, bool, int]:
    """
    Bit-exact scalar equivalent of `SpaceByteSSMChunker._byte_class_flags` +
    `SpaceByteSSMChunker.encode_byte_step` boundary FSM.
    Returns `(fire, offset, new_prev_ws, new_prev_punct, new_run_len)`.
    """
    tid = int(tok_id)
    is_byte = tid >= 3
    raw = (tid - 3) if is_byte else 0
    is_cont = is_byte and ((raw & 0xC0) == 0x80)
    is_ws = is_byte and (raw == 0x20 or (0x09 <= raw <= 0x0D))
    is_alnum = is_byte and (
        (0x30 <= raw <= 0x39)
        or (0x41 <= raw <= 0x5A)
        or (0x61 <= raw <= 0x7A)
        or (raw == 0x5F)
    )
    is_punct = is_byte and (raw < 0x80) and (not is_ws) and (not is_alnum)
    vt = tid != int(pad_id)

    if int(step_idx) == 0:
        return True, 0, is_ws, is_punct, 1

    can_fire = vt and (not is_cont)
    b_raw = ((is_ws and (not prev_ws)) or (prev_punct and is_alnum)) and can_fire
    fire = can_fire and (b_raw or (int(run_len) >= int(max_span)))
    offset = 0 if fire else (int(run_len) if int(run_len) < int(max_span) else int(max_span))
    if vt:
        new_run_len = 1 if fire else (int(run_len) + 1)
    else:
        new_run_len = int(run_len)
    return fire, offset, is_ws, is_punct, new_run_len


def _resolve_store_version_id(store: Optional[SurpriseGatedSemanticStore]) -> int:
    if store is None:
        return 0
    if isinstance(store, DensePtrV6Store):
        return 6
    if isinstance(store, DensePtrV5Store):
        return 5
    if isinstance(store, DensePtrV4Store):
        return 4
    return 3


def _canonicalize_ring_inplace(ring: torch.Tensor, ptr: int) -> None:
    k = int(ring.size(1))
    if k <= 1 or ptr == 0:
        return
    p = int(ptr) % k
    if p == 0:
        return
    ring.copy_(torch.cat((ring[:, p:], ring[:, :p]), dim=1))


def _shift_ring_append_graph_safe(ring: torch.Tensor, new_val: torch.Tensor) -> None:
    if ring.size(1) > 1:
        tmp = ring[:, 1:].clone()
        ring[:, :-1].copy_(tmp)
    ring[:, -1].copy_(new_val)


def is_minimal_fast_stream_eligible(
    model: "CalciteV7LM",
    state: "CalciteV7StreamState",
    *,
    device_type: str,
) -> bool:
    """Shared eligibility gate for `_MinimalCUDAGraphRunner` and `_MinimalCPUFastRunner`."""
    if state.item_states is not None or (not bool(model.use_fast_kernels)):
        return False
    ch = model.byte_chunker
    if not isinstance(ch, SpaceByteSSMChunker):
        return False
    if (not ch.crisp_win8) or len(ch.dec_blocks) != 1:
        return False
    if model.trunk_mode != "p4b_pure_dp" or len(model.dp_layers) == 0:
        return False
    cur_z = state.chunker.cur_z_bar
    if cur_z.device.type != device_type:
        return False
    if device_type == "cpu":
        if cur_z.dtype != torch.float32:
            return False
        if not is_fast_cpu_ops_available():
            return False
        if 2 * len(model.dp_layers) + 1 > 32:
            return False
        for dp in model.dp_layers:
            if dp.D > 64:
                return False
    else:
        if cur_z.dtype == torch.float64:
            return False
        if not is_fast_triton_ops_available(cur_z.device):
            return False
        for dp in model.dp_layers:
            if not is_dp_triton_available(cur_z.device, dp.D, dp.n_h):
                return False

    st = model.semantic_store
    if st is not None:
        if state.store_state is None or st.max_entries is None:
            return False
        cap = int(st.max_entries)
        if cap < 1 or cap > 2048:
            return False
        if int(st.top_k) > 8 or int(st.payload_len) < 3 or int(st.payload_len) > 32:
            return False
        if device_type == "cpu" and (
            int(st.lex_dim_per_head) > 64 or int(st.sem_dim) > 64 or int(st.ptr_dim) > 32
        ):
            return False
    return True


def _compute_store_b_slot_and_evict(
    store: SurpriseGatedSemanticStore,
    version_id: int,
    h_det: torch.Tensor,
    u_w_a: torch.Tensor,
    ptr_k_t: torch.Tensor,
    dt: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if version_id == 6:
        assert isinstance(store, DensePtrV6Store)
        return store._compute_v6_b_slot(u_w_a, ptr_k_t, dt, torch.float32)
    sb_h = store.slot_bias_fc2(
        F.silu(store.slot_bias_fc1(fast_rms_norm(h_det, store.slot_bias_norm)))
    )
    sb_u = store.surp_bias_proj((u_w_a - 0.5).to(dt))
    sb_p = store.payload_val_bias(ptr_k_t.max(dim=1).values.to(dt))
    scale = 3.5 if version_id == 3 else 3.0
    b_slot_t = scale * torch.tanh((sb_h + sb_u + sb_p).squeeze(-1).float())
    ev_t = u_w_a.mean(dim=-1) + 0.5 * torch.sigmoid(b_slot_t)
    return b_slot_t, ev_t


@dataclass
class _CGBuffers:
    # Chunker state buffers
    c_win8_ring: torch.Tensor
    cur_z_bar: torch.Tensor
    dec_s: torch.Tensor
    dec_u_ring: torch.Tensor
    run_len: torch.Tensor
    prev_ws: torch.Tensor
    prev_punct: torch.Tensor
    # Per-DP state buffers
    dp_S_mats: List[torch.Tensor]
    dp_ring_zs: List[torch.Tensor]
    dp_running_z_sums: List[torch.Tensor]
    # Optional DensePtr store buffers
    k_lex: Optional[torch.Tensor]
    k_sem: Optional[torch.Tensor]
    payload_tok: Optional[torch.Tensor]
    b_slot: Optional[torch.Tensor]
    evict_score: Optional[torch.Tensor]
    write_chunk_pos: Optional[torch.Tensor]
    write_byte_pos: Optional[torch.Tensor]
    valid_slot: Optional[torch.Tensor]
    ring_z_w: Optional[torch.Tensor]
    ring_z_q: Optional[torch.Tensor]
    ring_tok: Optional[torch.Tensor]
    last_u_q: Optional[torch.Tensor]
    # Static scratch & I/O buffers
    hist_buf: torch.Tensor
    step_meta: torch.Tensor
    logits_out: torch.Tensor
    argmax_out: torch.Tensor
    ones_bool: torch.Tensor
    # Optional Triton store scratch
    sim_buf: Optional[torch.Tensor]
    sr_buf: Optional[torch.Tensor]
    vis_buf: Optional[torch.Tensor]
    top_idx_buf: Optional[torch.Tensor]
    p_slot_buf: Optional[torch.Tensor]
    scalars_buf: Optional[torch.Tensor]
    scratch_w: Optional[torch.Tensor]
    scratch_tok: Optional[torch.Tensor]
    copy_probs_buf: Optional[torch.Tensor]
    ev_feat_5_buf: Optional[torch.Tensor]


class _MinimalCUDAGraphRunner:
    """Two-graph (`g_step_nofire`, `g_step_fire`) static CUDA Graph runner for `Calcite v7-Minimal`."""

    def __init__(self, model: "CalciteV7LM", device: torch.device, dtype: torch.dtype):
        self.model = model
        self.device = device
        self.dtype = dtype
        self.store = model.semantic_store
        self.version_id = _resolve_store_version_id(self.store)
        self.cap = int(self.store.max_entries) if (self.store is not None and self.store.max_entries is not None) else 0

        self._attached_ref: Optional[weakref.ReferenceType["CalciteV7StreamState"]] = None
        self._expected_total_bytes: int = -1
        self._cur_z_bar_ptr: int = -1
        self._prev_ws: bool = False
        self._prev_punct: bool = False
        self._run_len: int = 0

        with torch.inference_mode(False), torch.no_grad():
            self._step_meta_cpu = torch.zeros((10,), dtype=torch.long, pin_memory=True)
            self._step_meta_np = self._step_meta_cpu.numpy()
            self._bufs = self._alloc_buffers()
            self._g_nofire, self._g_fire = self._capture_graphs()

    def _alloc_buffers(self) -> _CGBuffers:
        m = self.model
        ch = m.byte_chunker
        assert isinstance(ch, SpaceByteSSMChunker)
        dev = self.device
        dt = self.dtype
        n_dp = len(m.dp_layers)

        dp_S = [torch.zeros((dp.H, dp.D, dp.D), device=dev, dtype=torch.float32) for dp in m.dp_layers]
        dp_rz = [torch.zeros((1, 3, dp.d_model), device=dev, dtype=dt) for dp in m.dp_layers]
        dp_rs = [torch.zeros((1, dp.d_model), device=dev, dtype=torch.float32) for dp in m.dp_layers]

        st = self.store
        if st is not None:
            cap = self.cap
            k_eff = min(int(st.top_k), max(1, cap))
            kp = k_eff * int(st.payload_len)
            k_lex = torch.zeros((1, cap, st.lex_dim), device=dev, dtype=dt)
            k_sem = torch.zeros((1, cap, st.sem_dim), device=dev, dtype=dt)
            payload_tok = torch.zeros((1, cap, st.payload_len), device=dev, dtype=torch.int16)
            b_slot = torch.zeros((1, cap), device=dev, dtype=torch.float32)
            evict_score = torch.zeros((1, cap), device=dev, dtype=torch.float32)
            write_chunk_pos = torch.zeros((1, cap), device=dev, dtype=torch.int32)
            write_byte_pos = torch.zeros((1, cap), device=dev, dtype=torch.int32)
            valid_slot = torch.zeros((1, cap), device=dev, dtype=torch.bool)
            ring_z_w = torch.zeros((1, st.write_win, st.lex_dim), device=dev, dtype=dt)
            ring_z_q = torch.zeros((1, st.query_win, st.lex_dim), device=dev, dtype=dt)
            ring_tok = torch.zeros((1, st.payload_len), device=dev, dtype=torch.int16)
            last_u_q = torch.zeros((1, st.n_surp), device=dev, dtype=torch.float32)

            sim_buf = torch.empty((cap,), device=dev, dtype=torch.float32)
            sr_buf = torch.empty((cap,), device=dev, dtype=torch.float32)
            vis_buf = torch.empty((cap,), device=dev, dtype=torch.int8)
            top_idx_buf = torch.empty((1, k_eff), device=dev, dtype=torch.long)
            p_slot_buf = torch.empty((1, k_eff), device=dev, dtype=torch.float32)
            scalars_buf = torch.empty((5,), device=dev, dtype=torch.float32)
            scratch_w = torch.empty((kp,), device=dev, dtype=torch.float32)
            scratch_tok = torch.empty((kp,), device=dev, dtype=torch.int32)
            copy_probs_buf = torch.empty((1, st.vocab_size), device=dev, dtype=torch.float32)
            ev_feat_5_buf = torch.empty((1, 5), device=dev, dtype=torch.float32)
        else:
            k_lex = k_sem = payload_tok = b_slot = evict_score = None
            write_chunk_pos = write_byte_pos = valid_slot = None
            ring_z_w = ring_z_q = ring_tok = last_u_q = None
            sim_buf = sr_buf = vis_buf = top_idx_buf = p_slot_buf = None
            scalars_buf = scratch_w = scratch_tok = copy_probs_buf = ev_feat_5_buf = None

        return _CGBuffers(
            c_win8_ring=torch.zeros((1, 8, ch.d_char), device=dev, dtype=dt),
            cur_z_bar=torch.zeros((1, ch.d_model), device=dev, dtype=dt),
            dec_s=torch.zeros((1, ch.d_ssm), device=dev, dtype=torch.float32),
            dec_u_ring=torch.zeros((1, 3, ch.d_ssm), device=dev, dtype=dt),
            run_len=torch.zeros((1,), device=dev, dtype=torch.long),
            prev_ws=torch.zeros((1,), device=dev, dtype=torch.bool),
            prev_punct=torch.zeros((1,), device=dev, dtype=torch.bool),
            dp_S_mats=dp_S,
            dp_ring_zs=dp_rz,
            dp_running_z_sums=dp_rs,
            k_lex=k_lex,
            k_sem=k_sem,
            payload_tok=payload_tok,
            b_slot=b_slot,
            evict_score=evict_score,
            write_chunk_pos=write_chunk_pos,
            write_byte_pos=write_byte_pos,
            valid_slot=valid_slot,
            ring_z_w=ring_z_w,
            ring_z_q=ring_z_q,
            ring_tok=ring_tok,
            last_u_q=last_u_q,
            hist_buf=torch.zeros((1, 2 * n_dp + 1, m.cfg.d_model), device=dev, dtype=dt),
            step_meta=torch.tensor([65, 0, 0, 0, 1, 0, 0, 0, 0, 0], device=dev, dtype=torch.long),
            logits_out=torch.zeros((1, m.cfg.vocab_size), device=dev, dtype=torch.float32),
            argmax_out=torch.zeros((1,), device=dev, dtype=torch.long),
            ones_bool=torch.ones((1, 1), device=dev, dtype=torch.bool),
            sim_buf=sim_buf,
            sr_buf=sr_buf,
            vis_buf=vis_buf,
            top_idx_buf=top_idx_buf,
            p_slot_buf=p_slot_buf,
            scalars_buf=scalars_buf,
            scratch_w=scratch_w,
            scratch_tok=scratch_tok,
            copy_probs_buf=copy_probs_buf,
            ev_feat_5_buf=ev_feat_5_buf,
        )

    def _state_tensors_to_reset(self) -> List[torch.Tensor]:
        b = self._bufs
        ts: List[torch.Tensor] = [
            b.c_win8_ring,
            b.cur_z_bar,
            b.dec_s,
            b.dec_u_ring,
            b.run_len,
            b.prev_ws,
            b.prev_punct,
            b.hist_buf,
            b.logits_out,
            b.argmax_out,
        ]
        ts.extend(b.dp_S_mats)
        ts.extend(b.dp_ring_zs)
        ts.extend(b.dp_running_z_sums)
        if b.k_lex is not None:
            assert (
                b.k_sem is not None
                and b.payload_tok is not None
                and b.b_slot is not None
                and b.evict_score is not None
                and b.write_chunk_pos is not None
                and b.write_byte_pos is not None
                and b.valid_slot is not None
                and b.ring_z_w is not None
                and b.ring_z_q is not None
                and b.ring_tok is not None
                and b.last_u_q is not None
            )
            ts.extend(
                [
                    b.k_lex,
                    b.k_sem,
                    b.payload_tok,
                    b.b_slot,
                    b.evict_score,
                    b.write_chunk_pos,
                    b.write_byte_pos,
                    b.valid_slot,
                    b.ring_z_w,
                    b.ring_z_q,
                    b.ring_tok,
                    b.last_u_q,
                ]
            )
        return ts

    def _graph_body(self, do_fire: bool) -> None:
        m = self.model
        ch = m.byte_chunker
        assert isinstance(ch, SpaceByteSSMChunker)
        assert ch.enc_norm_in is not None and ch.enc_up is not None
        assert ch.dec_fuse_norm is not None and ch.dec_fuse is not None
        b = self._bufs
        dt = self.dtype
        sm = b.step_meta
        tok_in = sm[0:1]
        offset_t = sm[1:2]

        # 1. Byte encode (`CrispSpaceByte`)
        e_tok_t = m.tok_emb(tok_in)
        if e_tok_t.dtype != dt:
            e_tok_t = e_tok_t.to(dt)
        _shift_ring_append_graph_safe(b.c_win8_ring, e_tok_t[:, : ch.d_char])
        win8_t = b.c_win8_ring.reshape(1, 8 * ch.d_char)
        c_norm_t = fast_rms_norm(win8_t, ch.enc_norm_in)
        h_enc0_t = e_tok_t + ch.enc_up(c_norm_t)
        h_byte_t = h_enc0_t + ch.enc_mlp(fast_rms_norm(h_enc0_t, ch.enc_mlp_norm))

        # 2. Store byte push + FSM scalar tensor sync
        st = self.store
        if st is not None:
            assert (
                b.ring_tok is not None
                and b.ring_z_w is not None
                and b.ring_z_q is not None
            )
            w_sw = torch.sigmoid(
                st.sal_w_fc2(F.silu(st.sal_w_fc1(fast_rms_norm(h_byte_t, st.sal_w_norm))))
            )
            w_sq = torch.sigmoid(
                st.sal_q_fc2(F.silu(st.sal_q_fc1(fast_rms_norm(h_byte_t, st.sal_q_norm))))
            )
            denseptr_push_byte_triton(
                sm,
                st.ng_table_3,
                st.ng_table_4,
                w_sw,
                w_sq,
                b.ring_tok,
                b.ring_z_w,
                b.ring_z_q,
                b.run_len,
                b.prev_ws,
                b.prev_punct,
                hash_buckets=st.hash_buckets,
                payload_len=st.payload_len,
                d_h=st.lex_dim_per_head,
            )
        else:
            b.run_len.copy_(sm[4:5])
            b.prev_ws.copy_(sm[5:6] != 0)
            b.prev_punct.copy_(sm[6:7] != 0)

        # 3. Optional chunk tick: PureDP backbone + DensePtr write_chunk_step
        if do_fire:
            h_lex_t = ch.compute_lex_from_win8(win8_t)
            h = h_byte_t
            b.hist_buf[:, 0].copy_(h)
            hist_len = 1
            ar_idx = 0
            # On fire, step_meta[3] = cur_chunk_idx = old_chunk_pos, so new dp.step_count = cur_chunk_idx + 1,
            # and denom = step_count + 2 = cur_chunk_idx + 3.
            dp_denom = (sm[3:4] + 3).to(torch.float32).view(1, 1)
            u_parts: List[torch.Tensor] = []

            for mem_i, dp in enumerate(m.dp_layers):
                if hist_len >= 2:
                    h = m.attnres_mixers[ar_idx]._mix_stacked(b.hist_buf[:, :hist_len])
                    ar_idx += 1
                x_t = fast_rms_norm(h, m.dp_norms[mem_i])
                x_u_t = dp._safe_unit(x_t)
                w_lex = torch.sigmoid(dp.lex_logit.float())
                z_u_t = dp._safe_unit(
                    w_lex * dp._safe_unit(fast_rms_norm(h_lex_t, dp.lex_norm))
                    + (1.0 - w_lex) * x_u_t
                )
                rs = b.dp_running_z_sums[mem_i]
                rs.add_(z_u_t)
                zc_t = (z_u_t - rs / dp_denom).to(dt)

                rz = b.dp_ring_zs[mem_i]
                wq = dp.conv_q.weight.squeeze(1)
                if wq.dtype != dt:
                    wq = wq.to(dt)
                qc_t = (
                    rz[:, 0] * wq[:, 0]
                    + rz[:, 1] * wq[:, 1]
                    + rz[:, 2] * wq[:, 2]
                    + zc_t * wq[:, 3]
                )
                if dp.conv_q.bias is not None:
                    bq = dp.conv_q.bias if dp.conv_q.bias.dtype == dt else dp.conv_q.bias.to(dt)
                    qc_t = qc_t + bq

                wk = dp.conv_k.weight.squeeze(1)
                if wk.dtype != dt:
                    wk = wk.to(dt)
                kc_t = (
                    rz[:, 0] * wk[:, 0]
                    + rz[:, 1] * wk[:, 1]
                    + rz[:, 2] * wk[:, 2]
                    + zc_t * wk[:, 3]
                )
                if dp.conv_k.bias is not None:
                    bk = dp.conv_k.bias if dp.conv_k.bias.dtype == dt else dp.conv_k.bias.to(dt)
                    kc_t = kc_t + bk
                _shift_ring_append_graph_safe(rz, zc_t)

                qt = dp._safe_unit(
                    dp.q_proj(fast_rms_norm(qc_t, dp.qk_norm)).view(1, dp.H, dp.D)
                ).reshape(dp.H, dp.D)
                kt = dp._safe_unit(
                    dp.k_proj(fast_rms_norm(kc_t, dp.qk_norm)).view(1, dp.H, dp.n_h, dp.D)
                ).reshape(dp.H, dp.n_h, dp.D)
                vt = dp.v_proj(x_t).float().reshape(dp.H, dp.n_h, dp.D)
                at = torch.sigmoid(dp.alpha_up(F.silu(dp.alpha_down(x_t)))).float().reshape(
                    dp.H, dp.D
                )
                bt = (2.0 * torch.sigmoid(dp.beta_proj(x_t))).float().reshape(dp.H, dp.n_h)
                g_out_t = torch.sigmoid(dp.g_up(F.silu(dp.g_down(x_t)))).to(dt)

                out_bh, u_bh = dp_step_triton(b.dp_S_mats[mem_i], qt, kt, vt, bt, at)
                u_parts.append(u_bh.mean().view(1))
                read_t = out_bh.reshape(1, dp.total_dim).to(dt)
                h = h + dp.out_proj(fast_rms_norm(read_t, dp.out_norm) * g_out_t)
                b.hist_buf[:, hist_len].copy_(h)
                hist_len += 1

                h = m.attnres_mixers[ar_idx]._mix_stacked(b.hist_buf[:, :hist_len])
                ar_idx += 1
                h = h + m.mem_mlps[mem_i](fast_rms_norm(h, m.mem_mlp_norms[mem_i]))
                b.hist_buf[:, hist_len].copy_(h)
                hist_len += 1

            h = m.attnres_mixers[ar_idx]._mix_stacked(b.hist_buf[:, :hist_len])
            b.cur_z_bar.copy_(h)

            if st is not None:
                assert (
                    b.k_lex is not None
                    and b.k_sem is not None
                    and b.payload_tok is not None
                    and b.b_slot is not None
                    and b.evict_score is not None
                    and b.write_chunk_pos is not None
                    and b.write_byte_pos is not None
                    and b.valid_slot is not None
                    and b.ring_z_w is not None
                    and b.ring_tok is not None
                    and b.last_u_q is not None
                )
                u_vec = torch.cat(u_parts, dim=0).unsqueeze(0)
                b.last_u_q.copy_(u_vec)
                d_h = st.lex_dim_per_head
                pool_w = b.ring_z_w.float().mean(dim=1)
                k_lex_t = torch.cat(
                    (st._safe_unit(pool_w[:, :d_h]), st._safe_unit(pool_w[:, d_h:])), dim=-1
                ).to(dt)
                k_sem_t = st._safe_unit(
                    st.sem_k_proj(fast_rms_norm(h, st.sem_k_norm))
                ).to(dt)
                pay_t = b.ring_tok
                ptr_k_t = st._encode_payload_keys(pay_t, acc_dt=torch.float32)
                b_slot_t, ev_t = _compute_store_b_slot_and_evict(
                    st, self.version_id, h, u_vec, ptr_k_t, dt
                )

                cap = self.cap
                min_u = b.evict_score[0].min()
                is_min = b.evict_score[0] <= (min_u + 1e-12)
                cur_c_t = sm[3:4]
                tie_m = torch.where(
                    is_min,
                    b.write_chunk_pos[0].long(),
                    cur_c_t.expand(cap) + 2,
                )
                evict_idx = torch.argmin(tie_m).view(1)
                n_fill_before = sm[7:8]
                slot_idx = torch.where(
                    n_fill_before < cap,
                    n_fill_before.clamp(max=cap - 1),
                    evict_idx,
                )
                b.k_lex.index_copy_(1, slot_idx, k_lex_t.unsqueeze(1))
                b.k_sem.index_copy_(1, slot_idx, k_sem_t.unsqueeze(1))
                b.payload_tok.index_copy_(1, slot_idx, pay_t.unsqueeze(1))
                b.b_slot.index_copy_(1, slot_idx, b_slot_t.unsqueeze(1))
                b.evict_score.index_copy_(1, slot_idx, ev_t.unsqueeze(1))
                b.write_chunk_pos.index_copy_(1, slot_idx, cur_c_t.to(torch.int32).view(1, 1))
                b.write_byte_pos.index_copy_(1, slot_idx, sm[2:3].to(torch.int32).view(1, 1))
                b.valid_slot.index_copy_(1, slot_idx, b.ones_bool)

        # 4. Byte decode pre-MLP (`dechunk + 1x CausalByteSSMBlock`)
        z_normed = fast_rms_norm(b.cur_z_bar, ch.dechunk_norm) + ch.byte_offset_emb(offset_t).to(dt)
        dec_cat = torch.cat((z_normed, c_norm_t.to(dt)), dim=-1)
        dec_in = h_byte_t + ch.dec_fuse(fast_rms_norm(dec_cat, ch.dec_fuse_norm))
        blk = ch.dec_blocks[0]
        x_n = fast_rms_norm(dec_in, blk.norm)
        u_t, g_t = blk.ug_proj(x_n).chunk(2, dim=-1)
        wd = blk.conv4.weight.squeeze(1)
        if wd.dtype != dt:
            wd = wd.to(dt)
        ru = b.dec_u_ring
        u_conv = (
            ru[:, 0] * wd[:, 0]
            + ru[:, 1] * wd[:, 1]
            + ru[:, 2] * wd[:, 2]
            + u_t * wd[:, 3]
        )
        if blk.conv4.bias is not None:
            bd = blk.conv4.bias if blk.conv4.bias.dtype == dt else blk.conv4.bias.to(dt)
            u_conv = u_conv + bd
        _shift_ring_append_graph_safe(ru, u_t)
        a_t = torch.sigmoid(blk.a_up(F.silu(blk.a_down(x_n)))).float()
        b.dec_s.mul_(a_t).add_((1.0 - a_t) * F.silu(u_conv).float())
        dec_pre_t = dec_in + blk.out_proj(
            fast_rms_norm(b.dec_s.to(dt), blk.ssm_norm) * F.silu(g_t)
        )

        # 5. DensePtr read + decode post-MLP + lm_head + miss_logits + fuse_logits
        if st is not None:
            assert (
                b.k_lex is not None
                and b.k_sem is not None
                and b.payload_tok is not None
                and b.b_slot is not None
                and b.write_chunk_pos is not None
                and b.write_byte_pos is not None
                and b.valid_slot is not None
                and b.ring_z_q is not None
                and b.ring_tok is not None
                and b.last_u_q is not None
                and b.sim_buf is not None
                and b.sr_buf is not None
                and b.vis_buf is not None
                and b.top_idx_buf is not None
                and b.p_slot_buf is not None
                and b.scalars_buf is not None
                and b.scratch_w is not None
                and b.scratch_tok is not None
                and b.copy_probs_buf is not None
                and b.ev_feat_5_buf is not None
            )
            vid = self.version_id
            q_sem_raw = st.sem_q_proj(fast_rms_norm(dec_pre_t, st.sem_q_norm))
            q_null_n = fast_rms_norm(dec_pre_t, st.ptr_q_norm)
            q_sink_scale = 2.5 if vid == 6 else 4.0
            q_sink_mod = q_sink_scale * torch.tanh(
                (st.null_q_proj(q_null_n) + st.null_u_proj((b.last_u_q - 0.5).to(dt))).float()
            )
            top_idx, p_slot, scalars = denseptr_score_topk_triton(
                b.ring_z_q,
                q_sem_raw,
                q_sink_mod,
                b.k_lex,
                b.k_sem,
                b.b_slot,
                b.write_chunk_pos,
                b.write_byte_pos,
                b.valid_slot,
                sm,
                st.lex_scale_logit,
                st.sem_scale_logit,
                st.null_bias,
                st.null_len_logit,
                st.recency_logit,
                version_id=vid,
                cap=self.cap,
                d_h=st.lex_dim_per_head,
                sem_dim=st.sem_dim,
                query_win=st.query_win,
                top_k=st.top_k,
                min_byte_lag=st.min_byte_lag,
                sim_buf=b.sim_buf,
                sr_buf=b.sr_buf,
                vis_buf=b.vis_buf,
                top_idx_out=b.top_idx_buf,
                p_slot_out=b.p_slot_buf,
                scalars_out=b.scalars_buf,
            )
            top_tok = b.payload_tok[0].index_select(0, top_idx[0]).unsqueeze(0)
            top_pk = st._encode_payload_keys(top_tok, acc_dt=torch.float32)
            q_ptr_raw = st.ptr_q_proj(q_null_n)
            copy_probs_t, ev_feat_5 = denseptr_ptr_scatter_triton(
                q_ptr_raw,
                top_pk,
                top_tok,
                p_slot,
                b.ring_tok,
                st.ptr_scale_logit,
                st.cont_match_logit,
                scalars,
                top_k=min(st.top_k, max(1, self.cap)),
                payload_len=st.payload_len,
                ptr_dim=st.ptr_dim,
                vocab_size=st.vocab_size,
                mask_ws_eq1=(vid == 6),
                scratch_w=b.scratch_w,
                scratch_tok=b.scratch_tok,
                copy_probs_out=b.copy_probs_buf,
                ev_feat_5_out=b.ev_feat_5_buf,
            )
            c_hit_t = scalars[0:1].view(1, 1)
            has_vis_f = scalars[1:2].view(1, 1)

            if vid in (5, 6):
                gate_in = torch.cat(
                    (dec_pre_t, (b.last_u_q - 0.5).to(dt), ev_feat_5[:, :4].to(dt)), dim=-1
                )
                g_logit = st.copy_gate_fc2(F.silu(st.copy_gate_fc1(gate_in))).float()
                if vid == 6:
                    assert isinstance(st, DensePtrV6Store)
                    g_logit = g_logit + st.copy_ev_fc2(
                        F.silu(st.copy_ev_fc1(ev_feat_5.to(dt)))
                    ).float()
                g_copy_t = torch.sigmoid(g_logit) * has_vis_f

                assert isinstance(st, DensePtrV5Store)
                mem_emb = torch.matmul(copy_probs_t, m.tok_emb.weight.detach().float()).to(dt)
                mem_res_t = (c_hit_t.to(dt) * has_vis_f.to(dt)) * st.mem_read_fc2(
                    F.silu(st.mem_read_fc1(fast_rms_norm(mem_emb, st.mem_read_norm)))
                )
                h_dec_t = ch.decode_byte_step_post_mlp(dec_pre_t + mem_res_t)
            else:
                gate_in = torch.cat((dec_pre_t, (b.last_u_q - 0.5).to(dt)), dim=-1)
                g_copy_t = (
                    torch.sigmoid(st.copy_gate_fc2(F.silu(st.copy_gate_fc1(gate_in))).float())
                    * has_vis_f
                )
                h_dec_t = ch.decode_byte_step_post_mlp(dec_pre_t)

            lm_logits_t = m.lm_head(fast_rms_norm(h_dec_t, m.norm_f))
            miss_logits_t = st.compute_miss_logits(dec_pre_t, c_hit_t, g_copy_t)
            denseptr_fuse_logits_triton(
                lm_logits_t,
                copy_probs_t,
                c_hit_t,
                g_copy_t,
                miss_logits_t,
                b.logits_out,
                b.argmax_out,
            )
        else:
            h_dec_t = ch.decode_byte_step_post_mlp(dec_pre_t)
            lm_logits_t = m.lm_head(fast_rms_norm(h_dec_t, m.norm_f))
            b.logits_out.copy_(lm_logits_t.float())
            b.argmax_out.copy_(b.logits_out.argmax(dim=-1))

    def _capture_graphs(self) -> Tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph]:
        reset_ts = self._state_tensors_to_reset()
        snaps = [t.clone() for t in reset_ts]

        def _restore() -> None:
            for t, sp in zip(reset_ts, snaps):
                t.copy_(sp)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                self._graph_body(False)
                _restore()
                self._graph_body(True)
                _restore()
        torch.cuda.current_stream(self.device).wait_stream(s)

        g_nf = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_nf):
            self._graph_body(False)
        _restore()

        g_f = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_f):
            self._graph_body(True)
        _restore()
        torch.cuda.synchronize(self.device)
        return g_nf, g_f

    def _clone_bufs_to_state(self, state: "CalciteV7StreamState") -> None:
        b = self._bufs
        cs = state.chunker

        def _detach(cur: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
            return buf.clone() if cur.data_ptr() == buf.data_ptr() else cur

        cs.c_win8_ring = _detach(cs.c_win8_ring, b.c_win8_ring)
        cs.cur_z_bar = _detach(cs.cur_z_bar, b.cur_z_bar)
        cs.dec_s[0] = _detach(cs.dec_s[0], b.dec_s)
        cs.dec_u_rings[0] = _detach(cs.dec_u_rings[0], b.dec_u_ring)
        cs.run_len = _detach(cs.run_len, b.run_len)
        cs.prev_ws = _detach(cs.prev_ws, b.prev_ws)
        cs.prev_punct = _detach(cs.prev_punct, b.prev_punct)
        for i, ds in enumerate(state.dp_states):
            ds.S_mat = _detach(ds.S_mat, b.dp_S_mats[i])
            ds.ring_z = _detach(ds.ring_z, b.dp_ring_zs[i])
            ds.running_z_sum = _detach(ds.running_z_sum, b.dp_running_z_sums[i])
        ss = state.store_state
        if ss is not None and b.k_lex is not None:
            assert (
                b.k_sem is not None
                and b.payload_tok is not None
                and b.b_slot is not None
                and b.evict_score is not None
                and b.write_chunk_pos is not None
                and b.write_byte_pos is not None
                and b.valid_slot is not None
                and b.ring_z_w is not None
                and b.ring_z_q is not None
                and b.ring_tok is not None
                and b.last_u_q is not None
            )
            ss.k_lex = _detach(ss.k_lex, b.k_lex)
            ss.k_sem = _detach(ss.k_sem, b.k_sem)
            ss.payload_tok = _detach(ss.payload_tok, b.payload_tok)
            ss.b_slot = _detach(ss.b_slot, b.b_slot)
            ss.evict_score = _detach(ss.evict_score, b.evict_score)
            ss.write_chunk_pos = _detach(ss.write_chunk_pos, b.write_chunk_pos)
            ss.write_byte_pos = _detach(ss.write_byte_pos, b.write_byte_pos)
            ss.valid_slot = _detach(ss.valid_slot, b.valid_slot)
            ss.ring_z_w = _detach(ss.ring_z_w, b.ring_z_w)
            ss.ring_z_q = _detach(ss.ring_z_q, b.ring_z_q)
            ss.ring_tok = _detach(ss.ring_tok, b.ring_tok)
            ss.last_u_q = _detach(ss.last_u_q, b.last_u_q)

    def detach_current(self) -> None:
        if self._attached_ref is not None:
            old = self._attached_ref()
            if old is not None:
                with torch.inference_mode(False), torch.no_grad():
                    self._clone_bufs_to_state(old)
            self._attached_ref = None
            self._expected_total_bytes = -1
            self._cur_z_bar_ptr = -1

    def _ensure_attached(self, state: "CalciteV7StreamState") -> None:
        if (
            self._attached_ref is not None
            and self._attached_ref() is state
            and state.total_bytes == self._expected_total_bytes
            and state.chunker.cur_z_bar.data_ptr() == self._cur_z_bar_ptr
        ):
            return

        if self._attached_ref is not None:
            old = self._attached_ref()
            if old is not None and old is not state:
                self._clone_bufs_to_state(old)

        b = self._bufs
        cs = state.chunker
        # Canonicalize circular rings on source before copying into static buffers
        _canonicalize_ring_inplace(cs.dec_u_rings[0], cs.dec_ptrs[0])
        cs.dec_ptrs[0] = 0
        b.c_win8_ring.copy_(cs.c_win8_ring)
        b.cur_z_bar.copy_(cs.cur_z_bar)
        b.dec_s.copy_(cs.dec_s[0])
        b.dec_u_ring.copy_(cs.dec_u_rings[0])
        b.run_len.copy_(cs.run_len)
        b.prev_ws.copy_(cs.prev_ws)
        b.prev_punct.copy_(cs.prev_punct)

        self._prev_ws = bool(cs.prev_ws[0].item())
        self._prev_punct = bool(cs.prev_punct[0].item())
        self._run_len = int(cs.run_len[0].item())

        cs.c_win8_ring = b.c_win8_ring
        cs.cur_z_bar = b.cur_z_bar
        cs.dec_s[0] = b.dec_s
        cs.dec_u_rings[0] = b.dec_u_ring
        cs.run_len = b.run_len
        cs.prev_ws = b.prev_ws
        cs.prev_punct = b.prev_punct

        for i, ds in enumerate(state.dp_states):
            _canonicalize_ring_inplace(ds.ring_z, ds.z_ptr)
            ds.z_ptr = 0
            b.dp_S_mats[i].copy_(ds.S_mat)
            b.dp_ring_zs[i].copy_(ds.ring_z)
            b.dp_running_z_sums[i].copy_(ds.running_z_sum)
            ds.S_mat = b.dp_S_mats[i]
            ds.ring_z = b.dp_ring_zs[i]
            ds.running_z_sum = b.dp_running_z_sums[i]

        ss = state.store_state
        if ss is not None and b.k_lex is not None:
            assert (
                b.k_sem is not None
                and b.payload_tok is not None
                and b.b_slot is not None
                and b.evict_score is not None
                and b.write_chunk_pos is not None
                and b.write_byte_pos is not None
                and b.valid_slot is not None
                and b.ring_z_w is not None
                and b.ring_z_q is not None
                and b.ring_tok is not None
                and b.last_u_q is not None
            )
            _canonicalize_ring_inplace(ss.ring_tok, ss.tok_ptr)
            ss.tok_ptr = 0
            b.k_lex.copy_(ss.k_lex)
            b.k_sem.copy_(ss.k_sem)
            b.payload_tok.copy_(ss.payload_tok)
            b.b_slot.copy_(ss.b_slot)
            b.evict_score.copy_(ss.evict_score)
            b.write_chunk_pos.copy_(ss.write_chunk_pos)
            b.write_byte_pos.copy_(ss.write_byte_pos)
            b.valid_slot.copy_(ss.valid_slot)
            b.ring_z_w.copy_(ss.ring_z_w)
            b.ring_z_q.copy_(ss.ring_z_q)
            b.ring_tok.copy_(ss.ring_tok)
            b.last_u_q.copy_(ss.last_u_q)

            ss.k_lex = b.k_lex
            ss.k_sem = b.k_sem
            ss.payload_tok = b.payload_tok
            ss.b_slot = b.b_slot
            ss.evict_score = b.evict_score
            ss.write_chunk_pos = b.write_chunk_pos
            ss.write_byte_pos = b.write_byte_pos
            ss.valid_slot = b.valid_slot
            ss.ring_z_w = b.ring_z_w
            ss.ring_z_q = b.ring_z_q
            ss.ring_tok = b.ring_tok
            ss.last_u_q = b.last_u_q

        self._attached_ref = weakref.ref(state)
        self._expected_total_bytes = state.total_bytes
        self._cur_z_bar_ptr = cs.cur_z_bar.data_ptr()

    def _replay_one(self, tok_id: int, state: "CalciteV7StreamState") -> None:
        self._ensure_attached(state)
        ch = self.model.byte_chunker
        assert isinstance(ch, SpaceByteSSMChunker)
        cs = state.chunker
        fire, offset, new_ws, new_pu, new_rl = spacebyte_step_scalar_fsm(
            tok_id,
            self._prev_ws,
            self._prev_punct,
            self._run_len,
            cs.step_idx,
            ch.pad_token_id,
            ch.max_utf8_bytes,
        )
        cur_byte_idx = state.total_bytes
        cur_chunk_idx = state.chunk_pos if fire else (state.chunk_pos - 1)
        ss = state.store_state
        n_fill_before = ss.n_fill if ss is not None else 0
        zw_ptr = ss.z_w_ptr if ss is not None else 0
        zq_ptr = ss.z_q_ptr if ss is not None else 0

        arr = self._step_meta_np
        arr[0] = tok_id
        arr[1] = offset
        arr[2] = cur_byte_idx
        arr[3] = cur_chunk_idx
        arr[4] = new_rl
        arr[5] = 1 if new_ws else 0
        arr[6] = 1 if new_pu else 0
        arr[7] = n_fill_before
        arr[8] = zw_ptr
        arr[9] = zq_ptr

        self._bufs.step_meta.copy_(self._step_meta_cpu, non_blocking=True)
        if fire:
            self._g_fire.replay()
        else:
            self._g_nofire.replay()

        # Sync Python FSM & state counters in exact lockstep with GPU buffers
        self._prev_ws = new_ws
        self._prev_punct = new_pu
        self._run_len = new_rl
        cs.step_idx += 1
        state.total_bytes += 1
        if fire:
            state.chunk_pos += 1
            state.backbone_ticks += 1
            for ds in state.dp_states:
                ds.step_count += 1
        if ss is not None and self.store is not None:
            ss.z_w_ptr = (zw_ptr + 1) % self.store.write_win
            ss.z_q_ptr = (zq_ptr + 1) % self.store.query_win
            ss.byte_pos = state.total_bytes
            if fire:
                if ss.n_fill < self.cap:
                    ss.n_fill += 1
                ss.total_writes += 1
                ss.chunk_seen += 1
        self._expected_total_bytes = state.total_bytes

    def step_tensor(self, token_t: torch.Tensor, state: "CalciteV7StreamState") -> torch.Tensor:
        with torch.inference_mode(False), torch.no_grad():
            tok_id = int(token_t[0].item())
            self._replay_one(tok_id, state)
            return self._bufs.logits_out.clone()

    def step_greedy_int(self, tok_id: int, state: "CalciteV7StreamState") -> int:
        with torch.inference_mode(False), torch.no_grad():
            self._replay_one(tok_id, state)
            return int(self._bufs.argmax_out[0].item())


class _MinimalCPUFastRunner:
    """Single-thread AVX-512F/AVX2 C++ fast streaming runner for `Calcite v7-Minimal` on CPU."""

    def __init__(self, model: "CalciteV7LM"):
        self.model = model
        self.store = model.semantic_store
        self.version_id = _resolve_store_version_id(self.store)
        self.cap = (
            int(self.store.max_entries)
            if (self.store is not None and self.store.max_entries is not None)
            else 0
        )
        with torch.inference_mode(False), torch.no_grad():
            self._empty = torch.empty((0,), dtype=torch.float32)
            self._zero_1x1 = torch.zeros((1, 1), dtype=torch.float32)
            self._hist_buf = torch.zeros(
                (1, 2 * len(model.dp_layers) + 1, model.cfg.d_model), dtype=torch.float32
            )
            self._tok_emb_w = model.tok_emb.weight.detach().float().contiguous()
            self._norm_f_w = model.norm_f.weight.detach().float().contiguous()
            self._norm_f_eps = float(model.norm_f.eps)
            self._lm_is_lin = isinstance(model.lm_head, torch.nn.Linear)
            self._lm_w = (
                model.lm_head.weight.detach().float().contiguous()
                if self._lm_is_lin
                else self._empty
            )
            self._lm_b = (
                model.lm_head.bias.detach().float().contiguous()
                if (self._lm_is_lin and model.lm_head.bias is not None)
                else self._empty
            )

            self._dp_wq: List[torch.Tensor] = []
            self._dp_wk: List[torch.Tensor] = []
            self._dp_bq: List[torch.Tensor] = []
            self._dp_bk: List[torch.Tensor] = []
            self._dp_lex_logit: List[float] = []
            self._dp_alpha_lin: List[bool] = []
            self._dp_g_lin: List[bool] = []
            self._dp_beta_lin: List[bool] = []
            for dp in model.dp_layers:
                self._dp_wq.append(dp.conv_q.weight.detach().squeeze(1).float().contiguous())
                self._dp_wk.append(dp.conv_k.weight.detach().squeeze(1).float().contiguous())
                self._dp_bq.append(
                    dp.conv_q.bias.detach().float().contiguous()
                    if dp.conv_q.bias is not None
                    else self._empty
                )
                self._dp_bk.append(
                    dp.conv_k.bias.detach().float().contiguous()
                    if dp.conv_k.bias is not None
                    else self._empty
                )
                self._dp_lex_logit.append(float(dp.lex_logit.detach().float().item()))
                self._dp_alpha_lin.append(
                    isinstance(dp.alpha_down, torch.nn.Linear)
                    and isinstance(dp.alpha_up, torch.nn.Linear)
                )
                self._dp_g_lin.append(
                    isinstance(dp.g_down, torch.nn.Linear)
                    and isinstance(dp.g_up, torch.nn.Linear)
                )
                self._dp_beta_lin.append(isinstance(dp.beta_proj, torch.nn.Linear))

            ch = model.byte_chunker
            assert isinstance(ch, SpaceByteSSMChunker)
            self._off_emb_w = ch.byte_offset_emb.weight.detach().float().contiguous()
            blk = ch.dec_blocks[0]
            self._dec_cw = blk.conv4.weight.detach().squeeze(1).float().contiguous()
            self._dec_cb = (
                blk.conv4.bias.detach().float().contiguous()
                if blk.conv4.bias is not None
                else None
            )
            self._dec_a_lin = isinstance(blk.a_down, torch.nn.Linear) and isinstance(
                blk.a_up, torch.nn.Linear
            )

            self._ptr_c1_wt: Optional[torch.Tensor] = None
            self._ptr_c2_wt: Optional[torch.Tensor] = None
            if self.store is not None:
                self._ptr_c1_wt = (
                    self.store.ptr_conv1.weight.detach().float().permute(0, 2, 1).contiguous()
                )
                self._ptr_c2_wt = (
                    self.store.ptr_conv2.weight.detach().float().permute(0, 2, 1).contiguous()
                )

    def _lin_b(self, mod: torch.nn.Linear) -> torch.Tensor:
        return mod.bias if mod.bias is not None else self._empty

    def _run_step_int(
        self, tok_id: int, state: "CalciteV7StreamState"
    ) -> Tuple[torch.Tensor, int]:
        m = self.model
        ch = m.byte_chunker
        assert isinstance(ch, SpaceByteSSMChunker)
        assert ch.enc_norm_in is not None and ch.enc_up is not None
        assert ch.dec_fuse_norm is not None and ch.dec_fuse is not None
        cs = state.chunker
        e = self._empty

        # Ensure chronological ring layout on entry (O(1) no-op after first call)
        if cs.dec_ptrs[0] != 0:
            _canonicalize_ring_inplace(cs.dec_u_rings[0], cs.dec_ptrs[0])
            cs.dec_ptrs[0] = 0
        for ds in state.dp_states:
            if ds.z_ptr != 0:
                _canonicalize_ring_inplace(ds.ring_z, ds.z_ptr)
                ds.z_ptr = 0
        ss = state.store_state
        if ss is not None and ss.tok_ptr != 0:
            _canonicalize_ring_inplace(ss.ring_tok, ss.tok_ptr)
            ss.tok_ptr = 0

        fire, offset, new_ws, new_pu, new_rl = spacebyte_step_scalar_fsm(
            tok_id,
            bool(cs.prev_ws[0].item()),
            bool(cs.prev_punct[0].item()),
            int(cs.run_len[0].item()),
            cs.step_idx,
            ch.pad_token_id,
            ch.max_utf8_bytes,
        )
        cs.prev_ws[0] = new_ws
        cs.prev_punct[0] = new_pu
        cs.run_len[0] = new_rl
        cs.step_idx += 1

        # 1. Byte encode (fused C++ tok_emb + win8 ring shift + enc_norm_in)
        e_tok_t, win8_t, c_norm_t = enc_win8_step_cpu(
            tok_id,
            self._tok_emb_w,
            cs.c_win8_ring,
            ch.enc_norm_in.weight,
            ch.enc_norm_in.eps,
        )
        h_enc0_t = e_tok_t + ch.enc_up(c_norm_t)
        h_byte_t = h_enc0_t + ch.enc_mlp(
            rms_norm_cpu(h_enc0_t, ch.enc_mlp_norm.weight, ch.enc_mlp_norm.eps)
        )

        # 2. Store push (fused sal_w & sal_q MLPs + C++ ring_tok / n-gram hash push)
        st = self.store
        if st is not None and ss is not None:
            w_sw = linear_silu_linear_cpu(
                h_byte_t,
                st.sal_w_norm.weight,
                st.sal_w_norm.eps,
                st.sal_w_fc1.weight,
                self._lin_b(st.sal_w_fc1),
                st.sal_w_fc2.weight,
                self._lin_b(st.sal_w_fc2),
                1,
            )
            w_sq = linear_silu_linear_cpu(
                h_byte_t,
                st.sal_q_norm.weight,
                st.sal_q_norm.eps,
                st.sal_q_fc1.weight,
                self._lin_b(st.sal_q_fc1),
                st.sal_q_fc2.weight,
                self._lin_b(st.sal_q_fc2),
                1,
            )
            denseptr_push_byte_cpu(
                tok_id,
                ss.z_w_ptr,
                ss.z_q_ptr,
                st.ng_table_3,
                st.ng_table_4,
                w_sw,
                w_sq,
                ss.ring_tok,
                ss.ring_z_w,
                ss.ring_z_q,
                st.hash_buckets,
            )
            ss.z_w_ptr = (ss.z_w_ptr + 1) % st.write_win
            ss.z_q_ptr = (ss.z_q_ptr + 1) % st.query_win

        # 3. Optional chunk tick (PureDP + BlockAttnRes + write_chunk)
        if fire:
            h_lex_t = ch.lex_up(rms_norm_cpu(win8_t, ch.lex_norm.weight, ch.lex_norm.eps))
            h = h_byte_t
            hb = self._hist_buf
            hb[:, 0].copy_(h)
            hist_len = 1
            ar_idx = 0
            u_vals: List[float] = []

            for mem_i, dp in enumerate(m.dp_layers):
                if hist_len >= 2:
                    ar_m = m.attnres_mixers[ar_idx]
                    h = attnres_mix_cpu(
                        hb, hist_len, ar_m.key_norm.weight, ar_m.key_norm.eps, ar_m.query
                    )
                    ar_idx += 1
                ds = state.dp_states[mem_i]
                ds.step_count += 1
                x_t, qc_n, kc_n = dp_prep_cpu(
                    h,
                    h_lex_t,
                    m.dp_norms[mem_i].weight,
                    m.dp_norms[mem_i].eps,
                    dp.lex_norm.weight,
                    dp.lex_norm.eps,
                    self._dp_lex_logit[mem_i],
                    ds.running_z_sum,
                    ds.step_count,
                    ds.ring_z,
                    self._dp_wq[mem_i],
                    self._dp_bq[mem_i],
                    self._dp_wk[mem_i],
                    self._dp_bk[mem_i],
                    dp.qk_norm.weight,
                    dp.qk_norm.eps,
                )
                q_raw = dp.q_proj(qc_n)
                k_raw = dp.k_proj(kc_n)
                v_t = dp.v_proj(x_t)
                if self._dp_alpha_lin[mem_i]:
                    a_raw = linear_silu_linear_cpu(
                        x_t,
                        e,
                        0.0,
                        dp.alpha_down.weight,
                        self._lin_b(dp.alpha_down),
                        dp.alpha_up.weight,
                        self._lin_b(dp.alpha_up),
                        0,
                    )
                else:
                    a_raw = dp.alpha_up(F.silu(dp.alpha_down(x_t)))
                if self._dp_beta_lin[mem_i]:
                    b_raw = linear_silu_linear_cpu(
                        x_t, e, 0.0, dp.beta_proj.weight, self._lin_b(dp.beta_proj), e, e, 0
                    )
                else:
                    b_raw = dp.beta_proj(x_t)
                if self._dp_g_lin[mem_i]:
                    g_out_t = linear_silu_linear_cpu(
                        x_t,
                        e,
                        0.0,
                        dp.g_down.weight,
                        self._lin_b(dp.g_down),
                        dp.g_up.weight,
                        self._lin_b(dp.g_up),
                        1,
                    )
                else:
                    g_out_t = torch.sigmoid(dp.g_up(F.silu(dp.g_down(x_t))))

                out_gated, u_mean = dp_step_fused_cpu(
                    ds.S_mat,
                    q_raw,
                    k_raw,
                    v_t,
                    b_raw,
                    a_raw,
                    dp.out_norm.weight,
                    dp.out_norm.eps,
                    g_out_t,
                )
                u_vals.append(u_mean)
                h = h + dp.out_proj(out_gated)
                hb[:, hist_len].copy_(h)
                hist_len += 1

                ar_m = m.attnres_mixers[ar_idx]
                h = attnres_mix_cpu(
                    hb, hist_len, ar_m.key_norm.weight, ar_m.key_norm.eps, ar_m.query
                )
                ar_idx += 1
                h = h + m.mem_mlps[mem_i](
                    rms_norm_cpu(h, m.mem_mlp_norms[mem_i].weight, m.mem_mlp_norms[mem_i].eps)
                )
                hb[:, hist_len].copy_(h)
                hist_len += 1

            ar_m = m.attnres_mixers[ar_idx]
            h = attnres_mix_cpu(
                hb, hist_len, ar_m.key_norm.weight, ar_m.key_norm.eps, ar_m.query
            )
            cs.cur_z_bar.copy_(h)
            state.chunk_pos += 1
            state.backbone_ticks += 1

            if st is not None and ss is not None:
                u_vec = torch.tensor([u_vals], dtype=torch.float32)
                st.write_chunk_step(
                    h,
                    u_vec,
                    u_vec,
                    state.chunk_pos - 1,
                    state.total_bytes,
                    ss,
                )

        # 4. Byte decode pre-MLP (fused dechunk prep + C++ SSM step)
        dec_cat_n = dec_fuse_prep_cpu(
            cs.cur_z_bar,
            ch.dechunk_norm.weight,
            ch.dechunk_norm.eps,
            offset,
            self._off_emb_w,
            c_norm_t,
            ch.dec_fuse_norm.weight,
            ch.dec_fuse_norm.eps,
        )
        dec_in = h_byte_t + ch.dec_fuse(dec_cat_n)
        blk = ch.dec_blocks[0]
        x_n = rms_norm_cpu(dec_in, blk.norm.weight, blk.norm.eps)
        u_t, g_t = blk.ug_proj(x_n).chunk(2, dim=-1)
        if self._dec_a_lin:
            a_t = linear_silu_linear_cpu(
                x_n,
                e,
                0.0,
                blk.a_down.weight,
                self._lin_b(blk.a_down),
                blk.a_up.weight,
                self._lin_b(blk.a_up),
                1,
            )
        else:
            a_t = torch.sigmoid(blk.a_up(F.silu(blk.a_down(x_n))))
        ssm_mid = ssm_step_cpu(
            u_t,
            g_t,
            a_t,
            cs.dec_s[0],
            cs.dec_u_rings[0],
            self._dec_cw,
            self._dec_cb,
            blk.ssm_norm.weight,
            blk.ssm_norm.eps,
        )
        dec_pre_t = dec_in + blk.out_proj(ssm_mid)

        # 5. DensePtr read + decode post-MLP + lm_head + miss_logits + fuse_logits
        if st is not None and ss is not None:
            assert self._ptr_c1_wt is not None and self._ptr_c2_wt is not None
            vid = self.version_id
            q_sem_raw = linear_silu_linear_cpu(
                dec_pre_t,
                st.sem_q_norm.weight,
                st.sem_q_norm.eps,
                st.sem_q_proj.weight,
                e,
                e,
                e,
                0,
            )
            q_null_n = rms_norm_cpu(dec_pre_t, st.ptr_q_norm.weight, st.ptr_q_norm.eps)
            q_ptr_raw = linear_silu_linear_cpu(q_null_n, e, 0.0, st.ptr_q_proj.weight, e, e, e, 0)
            q_sink_scale = 2.5 if vid == 6 else 4.0
            nq_v = linear_silu_linear_cpu(q_null_n, e, 0.0, st.null_q_proj.weight, e, e, e, 0)
            nu_v = linear_silu_linear_cpu(
                ss.last_u_q - 0.5, e, 0.0, st.null_u_proj.weight, e, e, e, 0
            )
            q_sink_mod = q_sink_scale * torch.tanh(nq_v + nu_v)

            copy_probs_t, c_hit_t, has_vis_f, ev_feat_5, mem_emb = denseptr_read_step_cpu(
                ss.ring_z_q,
                q_sem_raw,
                q_ptr_raw,
                q_sink_mod,
                ss.k_lex,
                ss.k_sem,
                ss.payload_tok,
                ss.b_slot,
                ss.write_chunk_pos,
                ss.write_byte_pos,
                ss.valid_slot,
                ss.ring_tok,
                st.ptr_tok_emb.weight,
                self._ptr_c1_wt,
                st.ptr_conv1.bias,
                self._ptr_c2_wt,
                st.ptr_conv2.bias,
                st.ptr_k_norm.weight,
                st.ptr_k_norm.eps,
                self._tok_emb_w,
                st.lex_scale_logit,
                st.sem_scale_logit,
                st.ptr_scale_logit,
                st.cont_match_logit,
                st.null_bias,
                st.null_len_logit,
                st.recency_logit,
                version_id=vid,
                n_cur=ss.n_fill,
                cur_chunk_idx=state.chunk_pos - 1,
                cur_byte_idx=state.total_bytes,
                top_k=st.top_k,
                min_byte_lag=st.min_byte_lag,
            )

            has_vis_now = float(has_vis_f[0, 0].item()) > 0.5
            if has_vis_now:
                if vid in (5, 6):
                    gate_in = torch.cat((dec_pre_t, ss.last_u_q - 0.5, ev_feat_5[:, :4]), dim=-1)
                    g_logit = linear_silu_linear_cpu(
                        gate_in,
                        e,
                        0.0,
                        st.copy_gate_fc1.weight,
                        self._lin_b(st.copy_gate_fc1),
                        st.copy_gate_fc2.weight,
                        self._lin_b(st.copy_gate_fc2),
                        0,
                    )
                    if vid == 6:
                        assert isinstance(st, DensePtrV6Store)
                        g_logit = g_logit + linear_silu_linear_cpu(
                            ev_feat_5,
                            e,
                            0.0,
                            st.copy_ev_fc1.weight,
                            self._lin_b(st.copy_ev_fc1),
                            st.copy_ev_fc2.weight,
                            self._lin_b(st.copy_ev_fc2),
                            0,
                        )
                    g_copy_t = torch.sigmoid(g_logit)
                    assert isinstance(st, DensePtrV5Store)
                    mem_res_t = c_hit_t * linear_silu_linear_cpu(
                        mem_emb,
                        st.mem_read_norm.weight,
                        st.mem_read_norm.eps,
                        st.mem_read_fc1.weight,
                        self._lin_b(st.mem_read_fc1),
                        st.mem_read_fc2.weight,
                        self._lin_b(st.mem_read_fc2),
                        0,
                    )
                    dec_post_in = dec_pre_t + mem_res_t
                else:
                    gate_in = torch.cat((dec_pre_t, ss.last_u_q - 0.5), dim=-1)
                    g_copy_t = linear_silu_linear_cpu(
                        gate_in,
                        e,
                        0.0,
                        st.copy_gate_fc1.weight,
                        self._lin_b(st.copy_gate_fc1),
                        st.copy_gate_fc2.weight,
                        self._lin_b(st.copy_gate_fc2),
                        1,
                    )
                    dec_post_in = dec_pre_t
                if vid >= 4:
                    assert isinstance(st, DensePtrV4Store)
                    dec_m_n = rms_norm_cpu(dec_pre_t, st.miss_norm.weight, st.miss_norm.eps)
                    g_miss = linear_silu_linear_cpu(
                        dec_m_n,
                        e,
                        0.0,
                        st.miss_gate_fc1.weight,
                        self._lin_b(st.miss_gate_fc1),
                        st.miss_gate_fc2.weight,
                        self._lin_b(st.miss_gate_fc2),
                        1,
                    )
                    if float(g_copy_t[0, 0].item()) <= 0.0:
                        g_miss = self._zero_1x1
                    miss_gate = 1.0 - (1.0 - g_copy_t) * (1.0 - g_miss)
                    miss_w = (miss_gate * (1.0 - c_hit_t).pow(2)).clamp(0.0, 1.0)
                    miss_raw = linear_silu_linear_cpu(
                        dec_m_n,
                        e,
                        0.0,
                        st.miss_fc1.weight,
                        self._lin_b(st.miss_fc1),
                        st.miss_fc2.weight,
                        self._lin_b(st.miss_fc2),
                        0,
                    )
                    miss_logits_t: Optional[torch.Tensor] = miss_w * (
                        10.0 * torch.tanh(miss_raw * 0.1)
                    )
                else:
                    miss_w = g_copy_t * (1.0 - c_hit_t).pow(2)
                    miss_delta = linear_silu_linear_cpu(
                        dec_pre_t,
                        st.miss_norm.weight,
                        st.miss_norm.eps,
                        st.miss_fc1.weight,
                        self._lin_b(st.miss_fc1),
                        st.miss_fc2.weight,
                        self._lin_b(st.miss_fc2),
                        5,
                    )
                    miss_logits_t = miss_w * miss_delta
            else:
                g_copy_t = self._zero_1x1
                dec_post_in = dec_pre_t
                miss_logits_t = None

            h_dec_t = dec_post_in + ch.dec_mlp(
                rms_norm_cpu(dec_post_in, ch.dec_norm.weight, ch.dec_norm.eps)
            )
            if self._lm_is_lin:
                lm_logits_t = linear_silu_linear_cpu(
                    h_dec_t, self._norm_f_w, self._norm_f_eps, self._lm_w, self._lm_b, e, e, 0
                )
            else:
                lm_logits_t = m.lm_head(rms_norm_cpu(h_dec_t, self._norm_f_w, self._norm_f_eps))
            logits_t, arg_id = denseptr_fuse_logits_cpu(
                lm_logits_t, copy_probs_t, c_hit_t, g_copy_t, miss_logits_t
            )
        else:
            h_dec_t = dec_pre_t + ch.dec_mlp(
                rms_norm_cpu(dec_pre_t, ch.dec_norm.weight, ch.dec_norm.eps)
            )
            if self._lm_is_lin:
                logits_t = linear_silu_linear_cpu(
                    h_dec_t, self._norm_f_w, self._norm_f_eps, self._lm_w, self._lm_b, e, e, 0
                )
            else:
                logits_t = m.lm_head(rms_norm_cpu(h_dec_t, self._norm_f_w, self._norm_f_eps))
            arg_id = int(logits_t.argmax(dim=-1).item())

        state.total_bytes += 1
        if ss is not None:
            ss.byte_pos = state.total_bytes
        return logits_t, arg_id

    def step_tensor(self, token_t: torch.Tensor, state: "CalciteV7StreamState") -> torch.Tensor:
        with torch.inference_mode(False), torch.no_grad():
            logits_t, _ = self._run_step_int(int(token_t[0].item()), state)
            return logits_t

    def step_greedy_int(self, tok_id: int, state: "CalciteV7StreamState") -> int:
        with torch.inference_mode(False), torch.no_grad():
            _, arg_id = self._run_step_int(tok_id, state)
            return arg_id
