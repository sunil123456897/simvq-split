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

from ..dense_ptr import DensePtrV4Store, DensePtrV5Store, DensePtrV6Store, SurpriseGatedSemanticStore
from .dp_triton import dp_step_raw_triton, is_dp_triton_available
from .fast_cpu_ops import (
    _load_cpu_ops_ext,
    denseptr_fuse_logits_cpu,
    denseptr_push_byte_cpu,
    denseptr_read_step_cpu,
    dp_prep_cpu,
    dp_step_fused_cpu,
    is_fast_cpu_ops_available,
    linear_silu_linear_cpu,
    rms_norm_cpu,
)
from .fast_triton_ops import (
    add_rms_norm_triton,
    attnres_push_and_mix_triton,
    dec_fuse_prep_triton,
    denseptr_fuse_logits_triton,
    denseptr_miss_logits_v4_triton,
    denseptr_ptr_scatter_triton,
    denseptr_push_byte_triton,
    denseptr_read_queries_triton,
    denseptr_score_topk_triton,
    dp_out_gate_norm_triton,
    dp_prep_step_triton,
    enc_win8_step_triton,
    encode_payload_keys_triton,
    is_fast_triton_ops_available,
    linear_silu_linear_triton,
    ssm_step_triton,
)
from ..primitives import fast_rms_norm
from ..chunker import SpaceByteSSMChunker

if TYPE_CHECKING:
    from ..model import CalciteLM as CalciteV7LM
    from ..streaming import CalciteStreamState as CalciteV7StreamState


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
    if getattr(model, "byte_engram", None) is not None or getattr(model, "chunk_engram", None) is not None:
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
    hist_norm_buf: torch.Tensor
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
            self._ptr_c1_wt_cg: Optional[torch.Tensor] = None
            self._ptr_c2_wt_cg: Optional[torch.Tensor] = None
            if self.store is not None:
                self._ptr_c1_wt_cg = (
                    self.store.ptr_conv1.weight.detach().float().permute(2, 1, 0).contiguous()
                )
                self._ptr_c2_wt_cg = (
                    self.store.ptr_conv2.weight.detach().float().permute(2, 1, 0).contiguous()
                )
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
            hist_norm_buf=torch.zeros((1, 2 * n_dp + 1, m.cfg.d_model), device=dev, dtype=torch.float32),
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
            b.hist_norm_buf,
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
        use_f32_triton = dt == torch.float32

        # 1. Byte encode (`CrispSpaceByte`, fused 1-CTA Triton `enc_win8_step_triton` + `add_rms_norm`)
        e_tok_t, win8_t, c_norm_t = enc_win8_step_triton(
            sm,
            m.tok_emb.weight,
            b.c_win8_ring,
            ch.enc_norm_in.weight,
            ch.enc_norm_in.eps,
        )
        h_enc0_t, h_enc0_n = add_rms_norm_triton(
            e_tok_t, ch.enc_up(c_norm_t), ch.enc_mlp_norm.weight, ch.enc_mlp_norm.eps
        )
        h_byte_t = h_enc0_t + ch.enc_mlp(h_enc0_n)

        def _fused_small_mlp(
            x_in: torch.Tensor,
            fc1: torch.nn.Module,
            fc2: torch.nn.Module,
            *,
            norm_mod: Optional[torch.nn.Module] = None,
            act_out: int = 0,
            out_dt: Optional[torch.dtype] = None,
        ) -> torch.Tensor:
            if (
                use_f32_triton
                and isinstance(fc1, torch.nn.Linear)
                and isinstance(fc2, torch.nn.Linear)
                and int(fc1.out_features) <= 64
            ):
                nw = norm_mod.weight if norm_mod is not None else None
                ne = float(norm_mod.eps) if norm_mod is not None else 1e-6
                return linear_silu_linear_triton(
                    x_in,
                    fc1.weight,
                    fc1.bias,
                    fc2.weight,
                    fc2.bias,
                    norm_w=nw,
                    norm_eps=ne,
                    act_out=act_out,
                    out_dtype=out_dt,
                )
            y = fast_rms_norm(x_in, norm_mod) if norm_mod is not None else x_in  # type: ignore[arg-type]
            y = fc2(F.silu(fc1(y)))
            if act_out == 1:
                y = torch.sigmoid(y)
            return y.to(out_dt) if out_dt is not None else y

        # 2. Store byte push + FSM scalar tensor sync
        st = self.store
        if st is not None:
            assert (
                b.ring_tok is not None
                and b.ring_z_w is not None
                and b.ring_z_q is not None
            )
            w_sw = _fused_small_mlp(
                h_byte_t, st.sal_w_fc1, st.sal_w_fc2, norm_mod=st.sal_w_norm, act_out=1
            )
            w_sq = _fused_small_mlp(
                h_byte_t, st.sal_q_fc1, st.sal_q_fc2, norm_mod=st.sal_q_norm, act_out=1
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
            if use_f32_triton:
                attnres_push_and_mix_triton(
                    h, b.hist_buf, b.hist_norm_buf, 1, None, None, 1e-6
                )
            else:
                b.hist_buf[:, 0].copy_(h)
            hist_len = 1
            ar_idx = 0
            u_parts: List[torch.Tensor] = []

            for mem_i, dp in enumerate(m.dp_layers):
                if use_f32_triton:
                    x_t, qc_n, kc_n = dp_prep_step_triton(
                        h,
                        h_lex_t,
                        sm,
                        m.dp_norms[mem_i].weight,
                        m.dp_norms[mem_i].eps,
                        dp.lex_norm.weight,
                        dp.lex_norm.eps,
                        dp.lex_logit,
                        b.dp_running_z_sums[mem_i],
                        b.dp_ring_zs[mem_i],
                        dp.conv_q.weight.squeeze(1).contiguous(),
                        dp.conv_q.bias,
                        dp.conv_k.weight.squeeze(1).contiguous(),
                        dp.conv_k.bias,
                        dp.qk_norm.weight,
                        dp.qk_norm.eps,
                    )
                else:
                    x_t = fast_rms_norm(h, m.dp_norms[mem_i])
                    x_u = dp._safe_unit(x_t.float())
                    h_lex_n = fast_rms_norm(h_lex_t, dp.lex_norm)
                    w_lex = torch.sigmoid(dp.lex_logit.float())
                    z_u = dp._safe_unit(
                        w_lex * dp._safe_unit(h_lex_n.float()) + (1.0 - w_lex) * x_u
                    )
                    b.dp_running_z_sums[mem_i].add_(z_u)
                    step_denom = sm[3:4].float().view(1, 1) + 3.0
                    zc = (z_u - b.dp_running_z_sums[mem_i] / step_denom).to(dt)
                    win4 = torch.cat((b.dp_ring_zs[mem_i], zc.unsqueeze(1)), dim=1)
                    _shift_ring_append_graph_safe(b.dp_ring_zs[mem_i], zc)
                    wq = dp.conv_q.weight.squeeze(1).transpose(0, 1).unsqueeze(0)
                    wk = dp.conv_k.weight.squeeze(1).transpose(0, 1).unsqueeze(0)
                    qc = (win4 * wq).sum(dim=1)
                    kc = (win4 * wk).sum(dim=1)
                    if dp.conv_q.bias is not None:
                        qc = qc + dp.conv_q.bias
                    if dp.conv_k.bias is not None:
                        kc = kc + dp.conv_k.bias
                    qc_n = fast_rms_norm(qc, dp.qk_norm)
                    kc_n = fast_rms_norm(kc, dp.qk_norm)
                q_raw = dp.q_proj(qc_n)
                k_raw = dp.k_proj(kc_n)
                v_t = dp.v_proj(x_t)
                a_raw = _fused_small_mlp(x_t, dp.alpha_down, dp.alpha_up)
                b_raw = dp.beta_proj(x_t)
                g_raw = _fused_small_mlp(x_t, dp.g_down, dp.g_up)

                read_t, u_bh = dp_step_raw_triton(
                    b.dp_S_mats[mem_i], q_raw, k_raw, v_t, b_raw, a_raw, dt
                )
                u_parts.append(u_bh.mean().view(1))
                out_gated = dp_out_gate_norm_triton(
                    read_t, dp.out_norm.weight, dp.out_norm.eps, g_raw
                )
                dp_delta = dp.out_proj(out_gated)
                hist_len += 1
                ar_m = m.attnres_mixers[ar_idx]
                if use_f32_triton:
                    h, h_mlp_n = attnres_push_and_mix_triton(  # type: ignore[misc]
                        h,
                        b.hist_buf,
                        b.hist_norm_buf,
                        hist_len,
                        ar_m.key_norm.weight,
                        ar_m.query,
                        ar_m.key_norm.eps,
                        h_delta=dp_delta,
                        next_norm_w=m.mem_mlp_norms[mem_i].weight,
                        next_norm_eps=m.mem_mlp_norms[mem_i].eps,
                    )
                else:
                    h = h + dp_delta
                    b.hist_buf[:, hist_len - 1].copy_(h)
                    h = ar_m._mix_stacked(b.hist_buf[:, :hist_len])
                    h_mlp_n = fast_rms_norm(h, m.mem_mlp_norms[mem_i])
                ar_idx += 1

                mlp_delta = m.mem_mlps[mem_i](h_mlp_n)
                hist_len += 1
                ar_m = m.attnres_mixers[ar_idx]
                if use_f32_triton:
                    h = attnres_push_and_mix_triton(  # type: ignore[assignment]
                        h,
                        b.hist_buf,
                        b.hist_norm_buf,
                        hist_len,
                        ar_m.key_norm.weight,
                        ar_m.query,
                        ar_m.key_norm.eps,
                        h_delta=mlp_delta,
                    )
                else:
                    h = h + mlp_delta
                    b.hist_buf[:, hist_len - 1].copy_(h)
                    h = ar_m._mix_stacked(b.hist_buf[:, :hist_len])
                ar_idx += 1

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
                if use_f32_triton and self._ptr_c1_wt_cg is not None and self._ptr_c2_wt_cg is not None:
                    ptr_k_t = encode_payload_keys_triton(
                        pay_t,
                        st.ptr_tok_emb.weight,
                        self._ptr_c1_wt_cg,
                        st.ptr_conv1.bias,
                        self._ptr_c2_wt_cg,
                        st.ptr_conv2.bias,
                        st.ptr_k_norm.weight,
                        st.ptr_k_norm.eps,
                    )
                else:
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

        # 4. Byte decode pre-MLP (fused `dec_fuse_prep_triton` + `ssm_step_triton`)
        dec_cat_n = dec_fuse_prep_triton(
            sm,
            b.cur_z_bar,
            ch.dechunk_norm.weight,
            ch.dechunk_norm.eps,
            ch.byte_offset_emb.weight,
            c_norm_t,
            ch.dec_fuse_norm.weight,
            ch.dec_fuse_norm.eps,
        )
        blk = ch.dec_blocks[0]
        dec_in, x_n = add_rms_norm_triton(
            h_byte_t, ch.dec_fuse(dec_cat_n), blk.norm.weight, blk.norm.eps
        )
        ug_t = blk.ug_proj(x_n)
        a_raw_t = _fused_small_mlp(x_n, blk.a_down, blk.a_up)
        if use_f32_triton:
            ssm_mid = ssm_step_triton(
                ug_t,
                a_raw_t,
                b.dec_u_ring,
                b.dec_s,
                blk.conv4.weight.squeeze(1).contiguous(),
                blk.conv4.bias,
                blk.ssm_norm.weight,
                blk.ssm_norm.eps,
            )
        else:
            u_t, g_t = ug_t.chunk(2, dim=-1)
            a_t = torch.sigmoid(a_raw_t)
            win4 = torch.cat((b.dec_u_ring, u_t.unsqueeze(1)), dim=1)
            _shift_ring_append_graph_safe(b.dec_u_ring, u_t)
            cw = blk.conv4.weight.squeeze(1).transpose(0, 1).unsqueeze(0)
            u_conv = (win4 * cw).sum(dim=1)
            if blk.conv4.bias is not None:
                u_conv = u_conv + blk.conv4.bias
            u_act = F.silu(u_conv)
            b.dec_s.copy_(a_t.float() * b.dec_s + (1.0 - a_t.float()) * u_act.float())
            ssm_mid = fast_rms_norm(b.dec_s.to(dt), blk.ssm_norm) * F.silu(g_t)
        dec_pre_t = dec_in + blk.out_proj(ssm_mid)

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
            q_sink_scale = 2.5 if vid == 6 else 4.0
            if (
                use_f32_triton
                and st.sem_q_proj.bias is None
                and st.ptr_q_proj.bias is None
                and st.null_q_proj.bias is None
                and st.null_u_proj.bias is None
            ):
                q_sem_raw, q_ptr_raw, q_sink_mod = denseptr_read_queries_triton(
                    dec_pre_t,
                    b.last_u_q,
                    st.sem_q_norm.weight,
                    st.sem_q_norm.eps,
                    st.sem_q_proj.weight,
                    st.ptr_q_norm.weight,
                    st.ptr_q_norm.eps,
                    st.ptr_q_proj.weight,
                    st.null_q_proj.weight,
                    st.null_u_proj.weight,
                    q_sink_scale,
                )
            else:
                q_sem_raw = st.sem_q_proj(fast_rms_norm(dec_pre_t, st.sem_q_norm))
                q_null_n = fast_rms_norm(dec_pre_t, st.ptr_q_norm)
                q_sink_mod = q_sink_scale * torch.tanh(
                    (st.null_q_proj(q_null_n) + st.null_u_proj((b.last_u_q - 0.5).to(dt))).float()
                )
                q_ptr_raw = st.ptr_q_proj(q_null_n)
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
            if use_f32_triton and self._ptr_c1_wt_cg is not None and self._ptr_c2_wt_cg is not None:
                top_pk = encode_payload_keys_triton(
                    top_tok,
                    st.ptr_tok_emb.weight,
                    self._ptr_c1_wt_cg,
                    st.ptr_conv1.bias,
                    self._ptr_c2_wt_cg,
                    st.ptr_conv2.bias,
                    st.ptr_k_norm.weight,
                    st.ptr_k_norm.eps,
                )
            else:
                top_pk = st._encode_payload_keys(top_tok, acc_dt=torch.float32)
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
                g_logit = _fused_small_mlp(
                    gate_in, st.copy_gate_fc1, st.copy_gate_fc2, out_dt=torch.float32
                )
                if vid == 6:
                    assert isinstance(st, DensePtrV6Store)
                    g_logit = g_logit + _fused_small_mlp(
                        ev_feat_5.to(dt), st.copy_ev_fc1, st.copy_ev_fc2, out_dt=torch.float32
                    )
                g_copy_t = torch.sigmoid(g_logit) * has_vis_f

                assert isinstance(st, DensePtrV5Store)
                mem_emb = torch.matmul(copy_probs_t, m.tok_emb.weight.detach().float()).to(dt)
                mem_res_t = (c_hit_t.to(dt) * has_vis_f.to(dt)) * _fused_small_mlp(
                    mem_emb,
                    st.mem_read_fc1,
                    st.mem_read_fc2,
                    norm_mod=st.mem_read_norm,
                )
                dec_post_in, dec_post_n = add_rms_norm_triton(
                    dec_pre_t, mem_res_t, ch.dec_norm.weight, ch.dec_norm.eps
                )
                _, h_dec_n = add_rms_norm_triton(
                    dec_post_in, ch.dec_mlp(dec_post_n), m.norm_f.weight, m.norm_f.eps
                )
            else:
                gate_in = torch.cat((dec_pre_t, (b.last_u_q - 0.5).to(dt)), dim=-1)
                g_copy_t = (
                    _fused_small_mlp(
                        gate_in, st.copy_gate_fc1, st.copy_gate_fc2, act_out=1, out_dt=torch.float32
                    )
                    * has_vis_f
                )
                _, h_dec_n = add_rms_norm_triton(
                    dec_pre_t,
                    ch.dec_mlp(fast_rms_norm(dec_pre_t, ch.dec_norm)),
                    m.norm_f.weight,
                    m.norm_f.eps,
                )

            lm_logits_t = m.lm_head(h_dec_n)
            if use_f32_triton and vid >= 4 and isinstance(st, DensePtrV4Store):
                miss_logits_t = denseptr_miss_logits_v4_triton(
                    dec_pre_t,
                    c_hit_t,
                    g_copy_t,
                    st.miss_norm.weight,
                    st.miss_norm.eps,
                    st.miss_gate_fc1.weight,
                    st.miss_gate_fc1.bias,
                    st.miss_gate_fc2.weight,
                    st.miss_gate_fc2.bias,
                    st.miss_fc1.weight,
                    st.miss_fc1.bias,
                    st.miss_fc2.weight,
                    st.miss_fc2.bias,
                )
            else:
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
            self._hist_norm_buf = torch.zeros(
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

            # Pre-extract direct C++ T-MAC weight descriptors (eliminates nn.Module.__getattr__
            # and FastPackedLUT2BitLinear.forward Python dispatch overhead on CPU decode).
            from .fast_packed_lut import (
                FastPackedLUT2BitLinear,
                FusedPackedSwiGLU,
                _load_cpu_ext,
            )

            lut_cpu_mod = _load_cpu_ext()

            def _extract_tmac(mod: torch.nn.Module):
                if (
                    lut_cpu_mod is not None
                    and isinstance(mod, FastPackedLUT2BitLinear)
                    and mod.packed_u8.device.type == "cpu"
                ):
                    p_blk, sc_blk, bias_f32 = mod._ensure_cpu_blk16_cache(lut_cpu_mod)
                    return (
                        p_blk,
                        sc_blk,
                        bias_f32,
                        int(mod.out_features),
                        int(mod.in_features),
                        int(mod.k_bytes),
                        bool(mod.row_aligned),
                        mod.bias_fp16 is not None,
                    )
                return None

            def _extract_swiglu_tmac(mlp_mod: torch.nn.Module):
                if isinstance(mlp_mod, FusedPackedSwiGLU):
                    gu = _extract_tmac(mlp_mod.w_gate_up)
                    dn = _extract_tmac(mlp_mod.w_down)
                    if gu is not None and dn is not None and gu[6] and dn[6]:
                        return (
                            gu[0], gu[1], gu[2], gu[7],
                            dn[0], dn[1], dn[2], dn[7],
                            dn[4], dn[3], gu[5], dn[5],
                        )
                return None

            self._ar_cache = [
                (
                    ar_m.key_norm.weight.detach().float().contiguous(),
                    float(ar_m.key_norm.eps),
                    ar_m.query.detach().float().contiguous(),
                )
                for ar_m in model.attnres_mixers
            ]

            self._dp_wq: List[torch.Tensor] = []
            self._dp_wk: List[torch.Tensor] = []
            self._dp_bq: List[torch.Tensor] = []
            self._dp_bk: List[torch.Tensor] = []
            self._dp_lex_logit: List[float] = []
            self._dp_alpha_lin: List[bool] = []
            self._dp_g_lin: List[bool] = []
            self._dp_beta_lin: List[bool] = []
            self._dp_fused_specs: List[Optional[tuple]] = []
            self._mlp_tmac_specs: List[Optional[tuple]] = []
            self._mlp_norm_cache: List[Tuple[torch.Tensor, float]] = []
            for mem_i, dp in enumerate(model.dp_layers):
                wq_t = dp.conv_q.weight.detach().squeeze(1).float().contiguous()
                wk_t = dp.conv_k.weight.detach().squeeze(1).float().contiguous()
                bq_t = (
                    dp.conv_q.bias.detach().float().contiguous()
                    if dp.conv_q.bias is not None
                    else self._empty
                )
                bk_t = (
                    dp.conv_k.bias.detach().float().contiguous()
                    if dp.conv_k.bias is not None
                    else self._empty
                )
                ll_val = float(dp.lex_logit.detach().float().item())
                a_lin = isinstance(dp.alpha_down, torch.nn.Linear) and isinstance(
                    dp.alpha_up, torch.nn.Linear
                )
                g_lin = isinstance(dp.g_down, torch.nn.Linear) and isinstance(
                    dp.g_up, torch.nn.Linear
                )
                b_lin = isinstance(dp.beta_proj, torch.nn.Linear)
                self._dp_wq.append(wq_t)
                self._dp_wk.append(wk_t)
                self._dp_bq.append(bq_t)
                self._dp_bk.append(bk_t)
                self._dp_lex_logit.append(ll_val)
                self._dp_alpha_lin.append(a_lin)
                self._dp_g_lin.append(g_lin)
                self._dp_beta_lin.append(b_lin)

                q_tm = _extract_tmac(dp.q_proj)
                k_tm = _extract_tmac(dp.k_proj)
                v_tm = _extract_tmac(dp.v_proj)
                o_tm = _extract_tmac(dp.out_proj)
                if (
                    q_tm is not None
                    and k_tm is not None
                    and v_tm is not None
                    and o_tm is not None
                    and q_tm[6]
                    and k_tm[6]
                    and v_tm[6]
                    and o_tm[6]
                    and a_lin
                    and g_lin
                    and b_lin
                ):
                    self._dp_fused_specs.append(
                        (
                            model.dp_norms[mem_i].weight.detach().float().contiguous(),
                            float(model.dp_norms[mem_i].eps),
                            dp.lex_norm.weight.detach().float().contiguous(),
                            float(dp.lex_norm.eps),
                            ll_val,
                            wq_t,
                            bq_t,
                            wk_t,
                            bk_t,
                            dp.qk_norm.weight.detach().float().contiguous(),
                            float(dp.qk_norm.eps),
                            q_tm[0], q_tm[1], q_tm[2], q_tm[7], q_tm[5],
                            k_tm[0], k_tm[1], k_tm[2], k_tm[7], k_tm[5],
                            v_tm[0], v_tm[1], v_tm[2], v_tm[7], v_tm[5],
                            dp.alpha_down.weight.detach().float().contiguous(),
                            self._lin_b(dp.alpha_down),
                            dp.alpha_up.weight.detach().float().contiguous(),
                            self._lin_b(dp.alpha_up),
                            dp.beta_proj.weight.detach().float().contiguous(),
                            self._lin_b(dp.beta_proj),
                            dp.g_down.weight.detach().float().contiguous(),
                            self._lin_b(dp.g_down),
                            dp.g_up.weight.detach().float().contiguous(),
                            self._lin_b(dp.g_up),
                            dp.out_norm.weight.detach().float().contiguous(),
                            float(dp.out_norm.eps),
                            o_tm[0], o_tm[1], o_tm[2], o_tm[7], o_tm[5],
                        )
                    )
                else:
                    self._dp_fused_specs.append(None)

                self._mlp_tmac_specs.append(_extract_swiglu_tmac(model.mem_mlps[mem_i]))
                self._mlp_norm_cache.append(
                    (
                        model.mem_mlp_norms[mem_i].weight.detach().float().contiguous(),
                        float(model.mem_mlp_norms[mem_i].eps),
                    )
                )

            ch = model.byte_chunker
            assert isinstance(ch, SpaceByteSSMChunker)
            assert ch.enc_norm_in is not None and ch.enc_up is not None
            assert ch.dec_fuse_norm is not None and ch.dec_fuse is not None
            self._ext = _load_cpu_ops_ext()
            assert self._ext is not None
            self._ch = ch
            self._pad_token_id = int(ch.pad_token_id)
            self._max_utf8_bytes = int(ch.max_utf8_bytes)
            self._dp_layers = list(model.dp_layers)
            self._mem_mlps = list(model.mem_mlps)
            self._enc_up_tm = _extract_tmac(ch.enc_up)
            self._enc_mlp_tm = _extract_swiglu_tmac(ch.enc_mlp)
            self._lex_up_tm = _extract_tmac(ch.lex_up)
            self._dec_fuse_tm = _extract_tmac(ch.dec_fuse)
            self._dec_mlp_tm = _extract_swiglu_tmac(ch.dec_mlp)
            self._enc_norm_in_w = ch.enc_norm_in.weight.detach().float().contiguous()
            self._enc_norm_in_eps = float(ch.enc_norm_in.eps)
            self._enc_mlp_norm_w = ch.enc_mlp_norm.weight.detach().float().contiguous()
            self._enc_mlp_norm_eps = float(ch.enc_mlp_norm.eps)
            self._lex_norm_w = ch.lex_norm.weight.detach().float().contiguous()
            self._lex_norm_eps = float(ch.lex_norm.eps)
            self._dechunk_norm_w = ch.dechunk_norm.weight.detach().float().contiguous()
            self._dechunk_norm_eps = float(ch.dechunk_norm.eps)
            self._dec_fuse_norm_w = ch.dec_fuse_norm.weight.detach().float().contiguous()
            self._dec_fuse_norm_eps = float(ch.dec_fuse_norm.eps)
            self._dec_norm_w = ch.dec_norm.weight.detach().float().contiguous()
            self._dec_norm_eps = float(ch.dec_norm.eps)
            self._off_emb_w = ch.byte_offset_emb.weight.detach().float().contiguous()
            blk = ch.dec_blocks[0]
            self._dec_blk = blk
            self._dec_blk_norm_w = blk.norm.weight.detach().float().contiguous()
            self._dec_blk_norm_eps = float(blk.norm.eps)
            self._dec_ssm_norm_w = blk.ssm_norm.weight.detach().float().contiguous()
            self._dec_ssm_norm_eps = float(blk.ssm_norm.eps)
            self._dec_ug_tm = _extract_tmac(blk.ug_proj)
            self._dec_out_tm = _extract_tmac(blk.out_proj)
            self._dec_cw = blk.conv4.weight.detach().squeeze(1).float().contiguous()
            self._dec_cb = (
                blk.conv4.bias.detach().float().contiguous()
                if blk.conv4.bias is not None
                else None
            )
            self._dec_cb_t = self._dec_cb if self._dec_cb is not None else self._empty
            self._dec_a_lin = isinstance(blk.a_down, torch.nn.Linear) and isinstance(
                blk.a_up, torch.nn.Linear
            )
            if self._dec_a_lin:
                self._dec_a_w1 = blk.a_down.weight.detach().float().contiguous()
                self._dec_a_b1 = self._lin_b(blk.a_down)
                self._dec_a_w2 = blk.a_up.weight.detach().float().contiguous()
                self._dec_a_b2 = self._lin_b(blk.a_up)

            self._ptr_c1_wt: Optional[torch.Tensor] = None
            self._ptr_c2_wt: Optional[torch.Tensor] = None
            self._st_push_spec: Optional[tuple] = None
            self._st_write_v6_spec: Optional[tuple] = None
            self._st_read_v6_spec: Optional[tuple] = None
            self._st_write_win = 0
            self._st_query_win = 0
            self._st_hash_buckets = 0
            self._st_top_k = 0
            self._st_min_byte_lag = 0
            self._st_cap = 0
            if self.store is not None:
                st = self.store
                self._ptr_c1_wt = (
                    st.ptr_conv1.weight.detach().float().permute(0, 2, 1).contiguous()
                )
                self._ptr_c2_wt = (
                    st.ptr_conv2.weight.detach().float().permute(0, 2, 1).contiguous()
                )
                self._st_write_win = int(st.write_win)
                self._st_query_win = int(st.query_win)
                self._st_hash_buckets = int(st.hash_buckets)
                self._st_top_k = int(st.top_k)
                self._st_min_byte_lag = int(st.min_byte_lag)
                self._st_cap = int(st.max_entries) if st.max_entries is not None else 0
                self._st_push_spec = (
                    st.sal_w_norm.weight.detach().float().contiguous(),
                    float(st.sal_w_norm.eps),
                    st.sal_w_fc1.weight.detach().float().contiguous(),
                    self._lin_b(st.sal_w_fc1),
                    st.sal_w_fc2.weight.detach().float().contiguous(),
                    self._lin_b(st.sal_w_fc2),
                    st.sal_q_norm.weight.detach().float().contiguous(),
                    float(st.sal_q_norm.eps),
                    st.sal_q_fc1.weight.detach().float().contiguous(),
                    self._lin_b(st.sal_q_fc1),
                    st.sal_q_fc2.weight.detach().float().contiguous(),
                    self._lin_b(st.sal_q_fc2),
                    st.ng_table_3.detach().float().contiguous(),
                    st.ng_table_4.detach().float().contiguous(),
                )
                if self.version_id == 6 and isinstance(st, DensePtrV6Store):
                    ptr_tok_emb_w = st.ptr_tok_emb.weight.detach().float().contiguous()
                    ptr_c1_b = st.ptr_conv1.bias.detach().float().contiguous()
                    ptr_c2_b = st.ptr_conv2.bias.detach().float().contiguous()
                    ptr_k_nw = st.ptr_k_norm.weight.detach().float().contiguous()
                    ptr_k_eps = float(st.ptr_k_norm.eps)
                    if self._st_cap > 0:
                        self._st_write_v6_spec = (
                            st.sem_k_norm.weight.detach().float().contiguous(),
                            float(st.sem_k_norm.eps),
                            st.sem_k_proj.weight.detach().float().contiguous(),
                            self._lin_b(st.sem_k_proj),
                            ptr_tok_emb_w,
                            self._ptr_c1_wt,
                            ptr_c1_b,
                            self._ptr_c2_wt,
                            ptr_c2_b,
                            ptr_k_nw,
                            ptr_k_eps,
                            st.surp_bias_proj.weight.detach().float().contiguous(),
                            self._lin_b(st.surp_bias_proj),
                            st.payload_val_bias.weight.detach().float().contiguous(),
                            self._lin_b(st.payload_val_bias),
                        )
                    self._st_read_v6_spec = (
                        st.sem_q_norm.weight.detach().float().contiguous(),
                        float(st.sem_q_norm.eps),
                        st.sem_q_proj.weight.detach().float().contiguous(),
                        st.ptr_q_norm.weight.detach().float().contiguous(),
                        float(st.ptr_q_norm.eps),
                        st.ptr_q_proj.weight.detach().float().contiguous(),
                        st.null_q_proj.weight.detach().float().contiguous(),
                        st.null_u_proj.weight.detach().float().contiguous(),
                        ptr_tok_emb_w,
                        self._ptr_c1_wt,
                        ptr_c1_b,
                        self._ptr_c2_wt,
                        ptr_c2_b,
                        ptr_k_nw,
                        ptr_k_eps,
                        self._tok_emb_w,
                        st.lex_scale_logit.detach().float().contiguous(),
                        st.sem_scale_logit.detach().float().contiguous(),
                        st.ptr_scale_logit.detach().float().contiguous(),
                        st.cont_match_logit.detach().float().contiguous(),
                        st.null_bias.detach().float().contiguous(),
                        st.null_len_logit.detach().float().contiguous(),
                        st.recency_logit.detach().float().contiguous(),
                        st.copy_gate_fc1.weight.detach().float().contiguous(),
                        self._lin_b(st.copy_gate_fc1),
                        st.copy_gate_fc2.weight.detach().float().contiguous(),
                        self._lin_b(st.copy_gate_fc2),
                        st.copy_ev_fc1.weight.detach().float().contiguous(),
                        self._lin_b(st.copy_ev_fc1),
                        st.copy_ev_fc2.weight.detach().float().contiguous(),
                        self._lin_b(st.copy_ev_fc2),
                        st.mem_read_norm.weight.detach().float().contiguous(),
                        float(st.mem_read_norm.eps),
                        st.mem_read_fc1.weight.detach().float().contiguous(),
                        self._lin_b(st.mem_read_fc1),
                        st.mem_read_fc2.weight.detach().float().contiguous(),
                        self._lin_b(st.mem_read_fc2),
                        st.miss_norm.weight.detach().float().contiguous(),
                        float(st.miss_norm.eps),
                        st.miss_gate_fc1.weight.detach().float().contiguous(),
                        self._lin_b(st.miss_gate_fc1),
                        st.miss_gate_fc2.weight.detach().float().contiguous(),
                        self._lin_b(st.miss_gate_fc2),
                        st.miss_fc1.weight.detach().float().contiguous(),
                        self._lin_b(st.miss_fc1),
                        st.miss_fc2.weight.detach().float().contiguous(),
                        self._lin_b(st.miss_fc2),
                    )

    def _lin_b(self, mod: torch.nn.Linear) -> torch.Tensor:
        return mod.bias.detach().float().contiguous() if mod.bias is not None else self._empty

    def _run_step_int(
        self, tok_id: int, state: "CalciteV7StreamState"
    ) -> Tuple[torch.Tensor, int]:
        ext = self._ext
        ch = self._ch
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
            self._pad_token_id,
            self._max_utf8_bytes,
        )
        cs.prev_ws[0] = new_ws
        cs.prev_punct[0] = new_pu
        cs.run_len[0] = new_rl
        cs.step_idx += 1

        # 1. Byte encode (direct C++ ext calls: zero @no_grad wrapper overhead)
        enc_res = ext.enc_win8_step_cpu(
            tok_id,
            self._tok_emb_w,
            cs.c_win8_ring,
            self._enc_norm_in_w,
            self._enc_norm_in_eps,
        )
        e_tok_t, win8_t, c_norm_t = enc_res[0], enc_res[1], enc_res[2]
        if self._enc_up_tm is not None:
            tm = self._enc_up_tm
            h_enc0_t = ext.tmac_gemv_fast_cpu(
                c_norm_t, tm[0], tm[1], tm[2], tm[3], tm[4], tm[5], tm[6], tm[7], e_tok_t
            )
        else:
            h_enc0_t = e_tok_t + ch.enc_up(c_norm_t)
        if self._enc_mlp_tm is not None:
            sm = self._enc_mlp_tm
            h_byte_t = ext.tmac_swiglu_res_cpu(
                h_enc0_t,
                self._enc_mlp_norm_w,
                self._enc_mlp_norm_eps,
                sm[0], sm[1], sm[2], sm[3],
                sm[4], sm[5], sm[6], sm[7],
                sm[8], sm[9], sm[10], sm[11],
            )
        else:
            h_byte_t = h_enc0_t + ch.enc_mlp(
                ext.rms_norm_cpu(h_enc0_t, self._enc_mlp_norm_w, self._enc_mlp_norm_eps)
            )

        # 2. Store push (single fused C++ sal_w + sal_q + ring_tok + n-gram hash push)
        st = self.store
        if st is not None and ss is not None:
            ps = self._st_push_spec
            if ps is not None:
                ext.denseptr_push_sal_byte_cpu(
                    tok_id,
                    ss.z_w_ptr,
                    ss.z_q_ptr,
                    h_byte_t,
                    ps[0], ps[1], ps[2], ps[3], ps[4], ps[5],
                    ps[6], ps[7], ps[8], ps[9], ps[10], ps[11],
                    ps[12], ps[13],
                    ss.ring_tok,
                    ss.ring_z_w,
                    ss.ring_z_q,
                    self._st_hash_buckets,
                )
            else:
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
            ss.z_w_ptr = (ss.z_w_ptr + 1) % self._st_write_win
            ss.z_q_ptr = (ss.z_q_ptr + 1) % self._st_query_win

        # 3. Optional chunk tick (PureDP + O(L) BlockAttnRes + fused C++ T-MAC + write_chunk)
        if fire:
            lex_n = ext.rms_norm_cpu(win8_t, self._lex_norm_w, self._lex_norm_eps)
            if self._lex_up_tm is not None:
                tm = self._lex_up_tm
                h_lex_t = ext.tmac_gemv_fast_cpu(
                    lex_n, tm[0], tm[1], tm[2], tm[3], tm[4], tm[5], tm[6], tm[7], e
                )
            else:
                h_lex_t = ch.lex_up(lex_n)
            h = h_byte_t
            hb = self._hist_buf
            hnb = self._hist_norm_buf
            ar_cache = self._ar_cache
            ext.attnres_push_mix_cpu(h, hb, hnb, 1, e, 1e-6, e, False)
            hist_len = 1
            ar_idx = 0
            u_vals: List[float] = []
            dp_states = state.dp_states
            dp_specs = self._dp_fused_specs
            mlp_specs = self._mlp_tmac_specs
            mlp_norms = self._mlp_norm_cache
            dp_layers = self._dp_layers
            mem_mlps = self._mem_mlps

            for mem_i in range(len(dp_layers)):
                ds = dp_states[mem_i]
                ds.step_count += 1
                spec = dp_specs[mem_i]
                if spec is not None:
                    h, u_mean = ext.dp_layer_tmac_step_cpu(
                        h, h_lex_t,
                        spec[0], spec[1], spec[2], spec[3], spec[4],
                        ds.running_z_sum, ds.step_count, ds.ring_z,
                        spec[5], spec[6], spec[7], spec[8], spec[9], spec[10],
                        spec[11], spec[12], spec[13], spec[14], spec[15],
                        spec[16], spec[17], spec[18], spec[19], spec[20],
                        spec[21], spec[22], spec[23], spec[24], spec[25],
                        spec[26], spec[27], spec[28], spec[29],
                        spec[30], spec[31],
                        spec[32], spec[33], spec[34], spec[35],
                        ds.S_mat, spec[36], spec[37],
                        spec[38], spec[39], spec[40], spec[41], spec[42],
                    )
                    u_vals.append(float(u_mean))
                else:
                    m = self.model
                    dp = dp_layers[mem_i]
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
                            x_t, e, 0.0, dp.alpha_down.weight, self._lin_b(dp.alpha_down),
                            dp.alpha_up.weight, self._lin_b(dp.alpha_up), 0,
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
                            x_t, e, 0.0, dp.g_down.weight, self._lin_b(dp.g_down),
                            dp.g_up.weight, self._lin_b(dp.g_up), 1,
                        )
                    else:
                        g_out_t = torch.sigmoid(dp.g_up(F.silu(dp.g_down(x_t))))

                    out_gated, u_mean = dp_step_fused_cpu(
                        ds.S_mat, q_raw, k_raw, v_t, b_raw, a_raw,
                        dp.out_norm.weight, dp.out_norm.eps, g_out_t,
                    )
                    u_vals.append(u_mean)
                    h = h + dp.out_proj(out_gated)

                hist_len += 1
                ar_kw, ar_eps, ar_q = ar_cache[ar_idx]
                h = ext.attnres_push_mix_cpu(h, hb, hnb, hist_len, ar_kw, ar_eps, ar_q, True)
                ar_idx += 1

                sm = mlp_specs[mem_i]
                mn_w, mn_eps = mlp_norms[mem_i]
                if sm is not None:
                    h = ext.tmac_swiglu_res_cpu(
                        h, mn_w, mn_eps,
                        sm[0], sm[1], sm[2], sm[3],
                        sm[4], sm[5], sm[6], sm[7],
                        sm[8], sm[9], sm[10], sm[11],
                    )
                else:
                    h = h + mem_mlps[mem_i](ext.rms_norm_cpu(h, mn_w, mn_eps))

                hist_len += 1
                ar_kw, ar_eps, ar_q = ar_cache[ar_idx]
                h = ext.attnres_push_mix_cpu(h, hb, hnb, hist_len, ar_kw, ar_eps, ar_q, True)
                ar_idx += 1

            cs.cur_z_bar.copy_(h)
            state.chunk_pos += 1
            state.backbone_ticks += 1

            if st is not None and ss is not None:
                ws = self._st_write_v6_spec
                if ws is not None:
                    ss.n_fill = int(
                        ext.denseptr_write_chunk_v6_cpu(
                            h,
                            u_vals,
                            state.chunk_pos - 1,
                            state.total_bytes,
                            ss.n_fill,
                            self._st_cap,
                            ws[0], ws[1], ws[2], ws[3],
                            ws[4], ws[5], ws[6], ws[7], ws[8], ws[9], ws[10],
                            ws[11], ws[12], ws[13], ws[14],
                            ss.last_u_q,
                            ss.ring_z_w,
                            ss.ring_tok,
                            ss.k_lex,
                            ss.k_sem,
                            ss.payload_tok,
                            ss.b_slot,
                            ss.evict_score,
                            ss.write_chunk_pos,
                            ss.write_byte_pos,
                            ss.valid_slot,
                        )
                    )
                    ss.total_writes += 1
                    ss.chunk_seen += 1
                else:
                    u_vec = torch.tensor([u_vals], dtype=torch.float32)
                    st.write_chunk_step(
                        h,
                        u_vec,
                        u_vec,
                        state.chunk_pos - 1,
                        state.total_bytes,
                        ss,
                    )

        # 4. Byte decode pre-MLP (direct C++ ext calls)
        dec_cat_n = ext.dec_fuse_prep_cpu(
            cs.cur_z_bar,
            self._dechunk_norm_w,
            self._dechunk_norm_eps,
            offset,
            self._off_emb_w,
            c_norm_t,
            self._dec_fuse_norm_w,
            self._dec_fuse_norm_eps,
        )
        if self._dec_fuse_tm is not None:
            tm = self._dec_fuse_tm
            dec_in = ext.tmac_gemv_fast_cpu(
                dec_cat_n, tm[0], tm[1], tm[2], tm[3], tm[4], tm[5], tm[6], tm[7], h_byte_t
            )
        else:
            dec_in = h_byte_t + ch.dec_fuse(dec_cat_n)
        blk = self._dec_blk
        x_n = ext.rms_norm_cpu(dec_in, self._dec_blk_norm_w, self._dec_blk_norm_eps)
        if self._dec_ug_tm is not None:
            tm = self._dec_ug_tm
            ug_t = ext.tmac_gemv_fast_cpu(
                x_n, tm[0], tm[1], tm[2], tm[3], tm[4], tm[5], tm[6], tm[7], e
            )
        else:
            ug_t = blk.ug_proj(x_n)
        u_t, g_t = ug_t.chunk(2, dim=-1)
        if self._dec_a_lin:
            a_t = ext.linear_silu_linear_cpu(
                x_n, e, 0.0, self._dec_a_w1, self._dec_a_b1, self._dec_a_w2, self._dec_a_b2, 1
            )
        else:
            a_t = torch.sigmoid(blk.a_up(F.silu(blk.a_down(x_n))))
        ssm_mid = ext.ssm_step_cpu(
            u_t.contiguous(),
            g_t.contiguous(),
            a_t,
            cs.dec_s[0],
            cs.dec_u_rings[0],
            self._dec_cw,
            self._dec_cb_t,
            self._dec_ssm_norm_w,
            self._dec_ssm_norm_eps,
        )
        if self._dec_out_tm is not None:
            tm = self._dec_out_tm
            dec_pre_t = ext.tmac_gemv_fast_cpu(
                ssm_mid, tm[0], tm[1], tm[2], tm[3], tm[4], tm[5], tm[6], tm[7], dec_in
            )
        else:
            dec_pre_t = dec_in + blk.out_proj(ssm_mid)

        # 5. DensePtr read + decode post-MLP + lm_head + miss_logits + fuse_logits
        if st is not None and ss is not None:
            rs = self._st_read_v6_spec
            if rs is not None and self._lm_is_lin:
                dec_post_in, copy_probs_t, c_hit_v, g_copy_v, miss_logits_t, has_miss = (
                    ext.denseptr_read_v6_full_cpu(
                        dec_pre_t,
                        ss.last_u_q,
                        ss.ring_z_q,
                        ss.k_lex,
                        ss.k_sem,
                        ss.payload_tok,
                        ss.b_slot,
                        ss.write_chunk_pos,
                        ss.write_byte_pos,
                        ss.valid_slot,
                        ss.ring_tok,
                        rs[0], rs[1], rs[2],
                        rs[3], rs[4], rs[5],
                        rs[6], rs[7],
                        rs[8], rs[9], rs[10], rs[11], rs[12], rs[13], rs[14],
                        rs[15],
                        rs[16], rs[17], rs[18], rs[19], rs[20], rs[21], rs[22],
                        rs[23], rs[24], rs[25], rs[26],
                        rs[27], rs[28], rs[29], rs[30],
                        rs[31], rs[32], rs[33], rs[34], rs[35], rs[36],
                        rs[37], rs[38], rs[39], rs[40], rs[41], rs[42],
                        rs[43], rs[44], rs[45], rs[46],
                        ss.n_fill,
                        state.chunk_pos - 1,
                        state.total_bytes,
                        self._st_top_k,
                        self._st_min_byte_lag,
                    )
                )
                if self._dec_mlp_tm is not None:
                    sm = self._dec_mlp_tm
                    h_dec_t = ext.tmac_swiglu_res_cpu(
                        dec_post_in,
                        self._dec_norm_w,
                        self._dec_norm_eps,
                        sm[0], sm[1], sm[2], sm[3],
                        sm[4], sm[5], sm[6], sm[7],
                        sm[8], sm[9], sm[10], sm[11],
                    )
                else:
                    h_dec_t = dec_post_in + ch.dec_mlp(
                        ext.rms_norm_cpu(dec_post_in, self._dec_norm_w, self._dec_norm_eps)
                    )
                logits_t, arg_id_i = ext.lm_head_fuse_cpu(
                    h_dec_t,
                    self._norm_f_w,
                    self._norm_f_eps,
                    self._lm_w,
                    self._lm_b,
                    copy_probs_t,
                    float(c_hit_v),
                    float(g_copy_v),
                    miss_logits_t,
                    bool(has_miss),
                )
                arg_id = int(arg_id_i)
            else:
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

                if self._dec_mlp_tm is not None:
                    sm = self._dec_mlp_tm
                    h_dec_t = ext.tmac_swiglu_res_cpu(
                        dec_post_in,
                        self._dec_norm_w,
                        self._dec_norm_eps,
                        sm[0], sm[1], sm[2], sm[3],
                        sm[4], sm[5], sm[6], sm[7],
                        sm[8], sm[9], sm[10], sm[11],
                    )
                else:
                    h_dec_t = dec_post_in + ch.dec_mlp(
                        ext.rms_norm_cpu(dec_post_in, self._dec_norm_w, self._dec_norm_eps)
                    )
                if self._lm_is_lin:
                    lm_logits_t = ext.linear_silu_linear_cpu(
                        h_dec_t, self._norm_f_w, self._norm_f_eps, self._lm_w, self._lm_b, e, e, 0
                    )
                else:
                    lm_logits_t = self.model.lm_head(
                        ext.rms_norm_cpu(h_dec_t, self._norm_f_w, self._norm_f_eps)
                    )
                logits_t, arg_id = denseptr_fuse_logits_cpu(
                    lm_logits_t, copy_probs_t, c_hit_t, g_copy_t, miss_logits_t
                )
        else:
            if self._dec_mlp_tm is not None:
                sm = self._dec_mlp_tm
                h_dec_t = ext.tmac_swiglu_res_cpu(
                    dec_pre_t,
                    self._dec_norm_w,
                    self._dec_norm_eps,
                    sm[0], sm[1], sm[2], sm[3],
                    sm[4], sm[5], sm[6], sm[7],
                    sm[8], sm[9], sm[10], sm[11],
                )
            else:
                h_dec_t = dec_pre_t + ch.dec_mlp(
                    ext.rms_norm_cpu(dec_pre_t, self._dec_norm_w, self._dec_norm_eps)
                )
            if self._lm_is_lin:
                logits_t = ext.linear_silu_linear_cpu(
                    h_dec_t, self._norm_f_w, self._norm_f_eps, self._lm_w, self._lm_b, e, e, 0
                )
            else:
                logits_t = self.model.lm_head(
                    ext.rms_norm_cpu(h_dec_t, self._norm_f_w, self._norm_f_eps)
                )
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
