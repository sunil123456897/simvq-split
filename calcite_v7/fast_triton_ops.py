"""
Fused Register-Resident Triton Kernels for `Calcite v7` (`calcite_v7/fast_triton_ops.py`, Phase S-Train).

Eliminates the two largest eager/JIT bottlenecks identified by live RTX 5060 profiling while
preserving exact parity and strict zero-overhead CPU/FP64 fallbacks:
1. `spacebyte_enforce_max_span_triton`: single-launch `(B,)` register-resident Triton kernel
   replacing `_spacebyte_enforce_max_span_jit` (`141–382 ms` -> `< 0.05 ms`), bit-for-bit
   identical across all `(B, T, span_lim, force_first, init_run_len)`.
2. `ema_scan_triton`: register-resident forward + backward `torch.autograd.Function` for
   `s_t = a_t * s_{t-1} + b_t` (`CausalByteSSMBlock`), replacing `O(log L)` Hillis-Steele
   doubling intermediates (`18x` lower VRAM + `>10x` faster, `< 1e-5` FP32 parity).
"""

from __future__ import annotations

import torch

from kernels.fast_calcite_scans import prepare_cuda_build_env

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_CUDA_ENV_PREPARED = False


def _ensure_triton_cuda_env() -> None:
    global _CUDA_ENV_PREPARED
    if not _CUDA_ENV_PREPARED:
        prepare_cuda_build_env()
        _CUDA_ENV_PREPARED = True


def is_fast_triton_ops_available(device: torch.device) -> bool:
    return bool(_HAS_TRITON and device.type == "cuda")


if _HAS_TRITON:

    @triton.jit
    def _spacebyte_max_span_triton_kernel(
        b_raw_ptr,
        valid_ptr,
        can_ptr,
        init_ptr,
        b_out_ptr,
        f_out_ptr,
        off_out_ptr,
        final_ptr,
        T,
        span_lim,
        FORCE_FIRST: tl.constexpr,
    ):
        pid = tl.program_id(0)
        base = pid * T
        run_len = tl.load(init_ptr + pid).to(tl.int32)

        if FORCE_FIRST:
            if T > 0:
                tl.store(b_out_ptr + base, tl.full((), 1, dtype=tl.int8))
                tl.store(f_out_ptr + base, tl.full((), 0, dtype=tl.int8))
                tl.store(off_out_ptr + base, tl.full((), 0, dtype=tl.int64))
                run_len = tl.full((), 1, dtype=tl.int32)
            t_start = 1
        else:
            t_start = 0

        for t in range(t_start, T):
            idx = base + t
            br = tl.load(b_raw_ptr + idx) != 0
            vt = tl.load(valid_ptr + idx) != 0
            cf = tl.load(can_ptr + idx) != 0
            ge = run_len >= span_lim
            is_f = cf & (~br) & ge
            fire = cf & (br | ge)
            off = tl.where(fire, 0, tl.minimum(run_len, span_lim))
            tl.store(b_out_ptr + idx, fire.to(tl.int8))
            tl.store(f_out_ptr + idx, is_f.to(tl.int8))
            tl.store(off_out_ptr + idx, off.to(tl.int64))
            next_run = tl.where(fire, 1, run_len + 1)
            run_len = tl.where(vt, next_run, run_len)

        tl.store(final_ptr + pid, run_len.to(tl.int64))

    @triton.jit
    def _ema_scan_fwd_kernel(
        a_ptr,
        b_ptr,
        out_ptr,
        L,
        D,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        base = pid_b * L * D + d_offs

        s = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for t in range(L):
            off = base + t * D
            a_t = tl.load(a_ptr + off, mask=d_mask, other=0.0)
            b_t = tl.load(b_ptr + off, mask=d_mask, other=0.0)
            s = a_t * s + b_t
            tl.store(out_ptr + off, s, mask=d_mask)

    @triton.jit
    def _ema_scan_bwd_kernel(
        a_ptr,
        s_ptr,
        grad_out_ptr,
        da_ptr,
        db_ptr,
        L,
        D,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        base = pid_b * L * D + d_offs

        carry = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for rev_i in range(L):
            t = L - 1 - rev_i
            off = base + t * D
            g_t = tl.load(grad_out_ptr + off, mask=d_mask, other=0.0)
            a_t = tl.load(a_ptr + off, mask=d_mask, other=0.0)
            ds = g_t + carry
            tl.store(db_ptr + off, ds, mask=d_mask)
            has_prev = t > 0
            prev_t = tl.maximum(t - 1, 0)
            prev_off = base + prev_t * D
            s_prev = tl.load(s_ptr + prev_off, mask=d_mask & has_prev, other=0.0)
            tl.store(da_ptr + off, ds * s_prev, mask=d_mask)
            carry = a_t * ds

    @triton.jit
    def _denseptr_push_byte_kernel(
        step_meta_ptr,
        ng3_ptr,
        ng4_ptr,
        w_sw_ptr,
        w_sq_ptr,
        ring_tok_ptr,
        ring_zw_ptr,
        ring_zq_ptr,
        run_len_ptr,
        prev_ws_ptr,
        prev_punct_ptr,
        HASH_BUCKETS: tl.constexpr,
        HASH_POW2: tl.constexpr,
        D_H: tl.constexpr,
        BLOCK_DH: tl.constexpr,
        P: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        t0 = tl.load(step_meta_ptr + 0).to(tl.int64)
        new_rl = tl.load(step_meta_ptr + 4).to(tl.int64)
        new_ws = tl.load(step_meta_ptr + 5).to(tl.int64)
        new_pu = tl.load(step_meta_ptr + 6).to(tl.int64)
        zw_ptr = tl.load(step_meta_ptr + 8).to(tl.int64)
        zq_ptr = tl.load(step_meta_ptr + 9).to(tl.int64)

        t1 = tl.load(ring_tok_ptr + (P - 1)).to(tl.int64)
        t2 = tl.load(ring_tok_ptr + (P - 2)).to(tl.int64)
        t3 = tl.load(ring_tok_ptr + (P - 3)).to(tl.int64)

        p_offs = tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        src_p = tl.minimum(p_offs + 1, P - 1)
        shifted_tok = tl.load(ring_tok_ptr + src_p, mask=p_mask, other=0)
        tl.debug_barrier()
        new_ring_tok = tl.where(p_offs == (P - 1), t0.to(tl.int16), shifted_tok)
        tl.store(ring_tok_ptr + p_offs, new_ring_tok, mask=p_mask)

        tl.store(run_len_ptr + 0, new_rl)
        tl.store(prev_ws_ptr + 0, (new_ws != 0).to(tl.int8))
        tl.store(prev_punct_ptr + 0, (new_pu != 0).to(tl.int8))

        v3 = (t0 >= 3) & (t1 >= 3) & (t2 >= 3)
        v4 = v3 & (t3 >= 3)
        raw3 = t0 * 1009 + t1 * 263 + t2 * 67 + 17
        raw4 = t0 * 131071 + t1 * 4099 + t2 * 257 + t3 * 31 + 53
        if HASH_POW2:
            h3 = raw3 & (HASH_BUCKETS - 1)
            h4 = raw4 & (HASH_BUCKETS - 1)
        else:
            h3 = raw3 % HASH_BUCKETS
            h4 = raw4 % HASH_BUCKETS

        d_offs = tl.arange(0, BLOCK_DH)
        d_mask = d_offs < D_H
        u3 = tl.where(v3, tl.load(ng3_ptr + h3 * D_H + d_offs, mask=d_mask, other=0.0).to(tl.float32), 0.0)
        u4 = tl.where(v4, tl.load(ng4_ptr + h4 * D_H + d_offs, mask=d_mask, other=0.0).to(tl.float32), 0.0)

        w_sw0 = tl.load(w_sw_ptr + 0).to(tl.float32)
        w_sw1 = tl.load(w_sw_ptr + 1).to(tl.float32)
        w_sq0 = tl.load(w_sq_ptr + 0).to(tl.float32)
        w_sq1 = tl.load(w_sq_ptr + 1).to(tl.float32)

        lex_dim = 2 * D_H
        zw_base = zw_ptr * lex_dim
        zq_base = zq_ptr * lex_dim
        tl.store(ring_zw_ptr + zw_base + d_offs, w_sw0 * u3, mask=d_mask)
        tl.store(ring_zw_ptr + zw_base + D_H + d_offs, w_sw1 * u4, mask=d_mask)
        tl.store(ring_zq_ptr + zq_base + d_offs, w_sq0 * u3, mask=d_mask)
        tl.store(ring_zq_ptr + zq_base + D_H + d_offs, w_sq1 * u4, mask=d_mask)

    @triton.jit
    def _denseptr_score_topk_kernel(
        ring_zq_ptr,
        q_sem_raw_ptr,
        q_sink_mod_ptr,
        k_lex_ptr,
        k_sem_ptr,
        b_slot_ptr,
        w_cpos_ptr,
        w_bpos_ptr,
        v_slot_ptr,
        step_meta_ptr,
        lex_scale_logit_ptr,
        sem_scale_logit_ptr,
        null_bias_ptr,
        null_len_logit_ptr,
        recency_logit_ptr,
        sim_buf_ptr,
        sr_buf_ptr,
        vis_buf_ptr,
        top_idx_ptr,
        p_slot_ptr,
        scalars_out_ptr,
        CAP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TILE_N: tl.constexpr,
        D_H: tl.constexpr,
        BLOCK_DH: tl.constexpr,
        SEM_DIM: tl.constexpr,
        BLOCK_SEM: tl.constexpr,
        W_Q: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        MIN_BYTE_LAG: tl.constexpr,
        SEM_SOFTPLUS: tl.constexpr,
        SQRT_LOG1P: tl.constexpr,
        S_SEM_MIN: tl.constexpr,
        S_SEM_MAX: tl.constexpr,
        NULL_LEN_MIN: tl.constexpr,
        NULL_LEN_MAX: tl.constexpr,
        REC_MULT: tl.constexpr,
        REC_CLAMP: tl.constexpr,
        MG_SLOPE: tl.constexpr,
        MG_SHIFT: tl.constexpr,
        REC_SLOPE: tl.constexpr,
        REC_SHIFT: tl.constexpr,
    ):
        # 1. Permutation-invariant query lexical mean over ring_z_q & exact DensePtr `_safe_unit`
        d_offs = tl.arange(0, BLOCK_DH)
        d_mask = d_offs < D_H
        lex_dim = 2 * D_H
        sum_q3 = tl.zeros((BLOCK_DH,), dtype=tl.float32)
        sum_q4 = tl.zeros((BLOCK_DH,), dtype=tl.float32)
        for w in range(W_Q):
            w_base = w * lex_dim
            sum_q3 += tl.load(ring_zq_ptr + w_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            sum_q4 += tl.load(ring_zq_ptr + w_base + D_H + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        inv_wq = 1.0 / W_Q
        pq3 = sum_q3 * inv_wq
        pq4 = sum_q4 * inv_wq
        n3 = tl.maximum(tl.sqrt(tl.sum(pq3 * pq3, axis=0)), 1e-6)
        n4 = tl.maximum(tl.sqrt(tl.sum(pq4 * pq4, axis=0)), 1e-6)
        ql3 = pq3 / n3
        ql4 = pq4 / n4

        s_offs = tl.arange(0, BLOCK_SEM)
        s_mask = s_offs < SEM_DIM
        qs_raw = tl.load(q_sem_raw_ptr + s_offs, mask=s_mask, other=0.0).to(tl.float32)
        ns = tl.maximum(tl.sqrt(tl.sum(qs_raw * qs_raw, axis=0)), 1e-6)
        q_sem = qs_raw / ns

        # 2. Live scalar parameters (matching DensePtr v3/v4/v5/v6 exact clamps)
        lsl0 = tl.load(lex_scale_logit_ptr + 0).to(tl.float32)
        lsl1 = tl.load(lex_scale_logit_ptr + 1).to(tl.float32)
        s_lex3 = tl.minimum(tl.maximum(tl.where(lsl0 > 20.0, lsl0, tl.log(1.0 + tl.exp(lsl0))), 2.0), 24.0)
        s_lex4 = tl.minimum(tl.maximum(tl.where(lsl1 > 20.0, lsl1, tl.log(1.0 + tl.exp(lsl1))), 2.0), 24.0)

        ssl = tl.load(sem_scale_logit_ptr + 0).to(tl.float32)
        s_sem = tl.minimum(
            tl.maximum(tl.where(ssl > 20.0, ssl, tl.log(1.0 + tl.exp(ssl))), S_SEM_MIN),
            S_SEM_MAX,
        )
        nb_raw = tl.load(null_bias_ptr + 0).to(tl.float32)
        null_base = tl.minimum(tl.maximum(nb_raw, -4.0), 14.0)

        nll = tl.load(null_len_logit_ptr + 0).to(tl.float32)
        null_len_c = tl.minimum(
            tl.maximum(tl.where(nll > 20.0, nll, tl.log(1.0 + tl.exp(nll))), NULL_LEN_MIN),
            NULL_LEN_MAX,
        )
        rl = tl.load(recency_logit_ptr + 0).to(tl.float32)
        gamma_rec = REC_MULT * tl.minimum(
            tl.maximum(tl.where(rl > 20.0, rl, tl.log(1.0 + tl.exp(rl))), 0.0),
            REC_CLAMP,
        )

        cur_byte_idx = tl.load(step_meta_ptr + 2).to(tl.int64)
        cur_chunk_idx = tl.load(step_meta_ptr + 3).to(tl.int64)
        byte_thresh = cur_byte_idx - MIN_BYTE_LAG
        c_denom = tl.maximum(cur_chunk_idx.to(tl.float32), 1.0)

        # 3. Coalesced tiled scoring over CAP slots (TILE_N=64 -> zero register blowup)
        n_vis_acc = tl.full((), 0.0, dtype=tl.float32)
        s_max_acc = tl.full((), -1e30, dtype=tl.float32)
        lex_max_acc = tl.full((), -1e30, dtype=tl.float32)
        t_offs = tl.arange(0, TILE_N)

        for n0 in range(0, CAP, TILE_N):
            idx_n = n0 + t_offs
            n_m = idx_n < CAP

            k3 = tl.load(
                k_lex_ptr + idx_n[:, None] * lex_dim + d_offs[None, :],
                mask=n_m[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            k4 = tl.load(
                k_lex_ptr + idx_n[:, None] * lex_dim + D_H + d_offs[None, :],
                mask=n_m[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            ks = tl.load(
                k_sem_ptr + idx_n[:, None] * SEM_DIM + s_offs[None, :],
                mask=n_m[:, None] & s_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            cos3 = tl.sum(k3 * ql3[None, :], axis=1)
            cos4 = tl.sum(k4 * ql4[None, :], axis=1)
            cos_sem = tl.sum(ks * q_sem[None, :], axis=1)

            bs = tl.load(b_slot_ptr + idx_n, mask=n_m, other=0.0).to(tl.float32)
            vs = tl.load(v_slot_ptr + idx_n, mask=n_m, other=0) != 0
            wb = tl.load(w_bpos_ptr + idx_n, mask=n_m, other=0).to(tl.int64)
            wc = tl.load(w_cpos_ptr + idx_n, mask=n_m, other=0).to(tl.float32)

            vis_t = n_m & vs & (wb <= byte_thresh)
            if SEM_SOFTPLUS:
                x_sp = 6.0 * (cos_sem - 0.20)
                cos_sem_eff = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp))) / 6.0
            else:
                cos_sem_eff = cos_sem

            sim_t = s_lex3 * cos3 + s_lex4 * cos4 + s_sem * cos_sem_eff + bs
            sim_m_t = tl.where(vis_t, sim_t, -1e4)

            cos_lex_avg = 0.5 * (cos3 + cos4)
            cos_lex_m = tl.where(vis_t, cos_lex_avg, -1e4)
            mg = (1.0 / (1.0 + tl.exp(-(MG_SLOPE * (cos_lex_avg - MG_SHIFT))))) * (
                1.0 / (1.0 + tl.exp(-(REC_SLOPE * (bs + REC_SHIFT))))
            )
            rel_pos = tl.minimum(tl.maximum(wc / c_denom, 0.0), 1.0)
            sr_t = sim_t + gamma_rec * mg * rel_pos
            sr_m_t = tl.where(vis_t, sr_t, -1e4)

            tl.store(sim_buf_ptr + idx_n, sim_m_t, mask=n_m)
            tl.store(sr_buf_ptr + idx_n, sr_m_t, mask=n_m)
            tl.store(vis_buf_ptr + idx_n, vis_t.to(tl.int8), mask=n_m)

            n_vis_acc += tl.sum(vis_t.to(tl.float32), axis=0)
            s_max_acc = tl.maximum(s_max_acc, tl.max(tl.where(n_m, sim_m_t, -1e30), axis=0))
            lex_max_acc = tl.maximum(lex_max_acc, tl.max(tl.where(n_m, cos_lex_m, -1e30), axis=0))

        tl.debug_barrier()
        # 4. Contrastive null sink `c_hit` & deterministic smallest-index top-K over CAP
        has_vis = n_vis_acc > 0.5
        q_sink_mod = tl.load(q_sink_mod_ptr + 0).to(tl.float32)
        log_term = tl.log(1.0 + n_vis_acc)
        if SQRT_LOG1P:
            len_pen = tl.sqrt(log_term)
        else:
            len_pen = log_term
        s_null = null_base + q_sink_mod + null_len_c * len_pen
        s_max = tl.where(has_vis, s_max_acc, s_null)
        m_hit = tl.maximum(s_null, s_max)
        exp_null = tl.exp(tl.minimum(tl.maximum(s_null - m_hit, -60.0), 20.0))

        n_offs = tl.arange(0, BLOCK_N)
        n_full_mask = n_offs < CAP
        sim_all = tl.load(sim_buf_ptr + n_offs, mask=n_full_mask, other=-1e4)
        vis_all = tl.load(vis_buf_ptr + n_offs, mask=n_full_mask, other=0) != 0
        exp_sim = tl.exp(tl.minimum(tl.maximum(sim_all - m_hit, -60.0), 20.0)) * vis_all.to(tl.float32)
        sum_sim = tl.sum(exp_sim, axis=0)
        c_hit = tl.minimum(tl.maximum(sum_sim / tl.maximum(exp_null + sum_sim, 1e-6), 0.0), 1.0)
        ev_lex_max = tl.where(has_vis, tl.minimum(tl.maximum(lex_max_acc, -1.0), 1.0), 0.0)

        work = tl.load(sr_buf_ptr + n_offs, mask=n_full_mask, other=-1e30)
        work = tl.where(n_full_mask, work, -1e30)

        k_offs = tl.arange(0, BLOCK_K)
        k_mask = k_offs < TOP_K
        top_vals_vec = tl.full((BLOCK_K,), -1e4, dtype=tl.float32)
        top_vis_vec = tl.zeros((BLOCK_K,), dtype=tl.int8)
        for k_i in tl.static_range(TOP_K):
            mx = tl.max(work, axis=0)
            idx_k = tl.min(tl.where(work == mx, n_offs, CAP), axis=0)
            is_vis_k = tl.load(vis_buf_ptr + idx_k)
            tl.store(top_idx_ptr + k_i, idx_k.to(tl.int64))
            top_vals_vec = tl.where(k_offs == k_i, mx, top_vals_vec)
            top_vis_vec = tl.where(k_offs == k_i, is_vis_k, top_vis_vec)
            work = tl.where(n_offs == idx_k, -1e30, work)

        tv_b = (top_vis_vec != 0) & k_mask
        tv_m = tl.where(tv_b, top_vals_vec, -1e4)
        any_tv = tl.sum(tv_b.to(tl.int32), axis=0) > 0
        tv_max = tl.where(any_tv, tl.max(tl.where(k_mask, tv_m, -1e30), axis=0), 0.0)
        exp_top = tl.exp(tl.minimum(tl.maximum(tv_m - tv_max, -60.0), 20.0)) * tv_b.to(tl.float32)
        p_slot = exp_top / tl.maximum(tl.sum(exp_top, axis=0), 1e-6)
        tl.store(p_slot_ptr + k_offs, p_slot, mask=k_mask)

        # scalars_out: [c_hit, has_vis_f, s_null, s_max, ev_lex_max]
        tl.store(scalars_out_ptr + 0, c_hit)
        tl.store(scalars_out_ptr + 1, tl.where(has_vis, 1.0, 0.0))
        tl.store(scalars_out_ptr + 2, s_null)
        tl.store(scalars_out_ptr + 3, s_max)
        tl.store(scalars_out_ptr + 4, ev_lex_max)

    @triton.jit
    def _denseptr_ptr_scatter_kernel(
        q_ptr_raw_ptr,
        top_pk_ptr,
        top_tok_ptr,
        p_slot_ptr,
        ring_tok_ptr,
        ptr_scale_logit_ptr,
        cont_match_logit_ptr,
        scalars_in_ptr,
        scratch_w_ptr,
        scratch_tok_ptr,
        copy_probs_ptr,
        ev_feat_5_ptr,
        TOP_K: tl.constexpr,
        P: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_KP: tl.constexpr,
        PTR_DIM: tl.constexpr,
        BLOCK_PTR: tl.constexpr,
        VOCAB_SIZE: tl.constexpr,
        MASK_WS_EQ1: tl.constexpr,
    ):
        d_offs = tl.arange(0, BLOCK_PTR)
        d_mask = d_offs < PTR_DIM
        qp_raw = tl.load(q_ptr_raw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        q_ptr = qp_raw / tl.maximum(tl.sqrt(tl.sum(qp_raw * qp_raw, axis=0)), 1e-6)

        psl = tl.load(ptr_scale_logit_ptr + 0).to(tl.float32)
        ptr_scale = tl.minimum(tl.maximum(tl.where(psl > 20.0, psl, tl.log(1.0 + tl.exp(psl))), 2.0), 24.0)
        cml = tl.load(cont_match_logit_ptr + 0).to(tl.float32)
        cont_scale = tl.minimum(tl.maximum(tl.where(cml > 20.0, cml, tl.log(1.0 + tl.exp(cml))), 0.0), 10.0)

        prev1 = tl.load(ring_tok_ptr + (P - 1)).to(tl.int32)
        prev2 = tl.load(ring_tok_ptr + (P - 2)).to(tl.int32)
        prev3 = tl.load(ring_tok_ptr + (P - 3)).to(tl.int32)
        p1_raw = prev1 - 3
        p1_is_ws = (prev1 >= 3) & ((p1_raw == 0x20) | ((p1_raw >= 0x09) & (p1_raw <= 0x0D)))

        p_offs = tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        cont_mass_acc = tl.full((), 0.0, dtype=tl.float32)

        for k_i in tl.static_range(TOP_K):
            pk_base = k_i * P * PTR_DIM
            pk_k = tl.load(
                top_pk_ptr + pk_base + p_offs[:, None] * PTR_DIM + d_offs[None, :],
                mask=p_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            logits_k = tl.sum(pk_k * q_ptr[None, :], axis=1) * ptr_scale

            tok_base = k_i * P
            tok_raw = tl.load(top_tok_ptr + tok_base + p_offs, mask=p_mask, other=0).to(tl.int32)
            tok_l = tl.minimum(tl.maximum(tok_raw, 0), VOCAB_SIZE - 1)

            tm1 = tl.load(
                top_tok_ptr + tok_base + tl.maximum(p_offs - 1, 0),
                mask=(p_offs >= 1) & p_mask,
                other=0,
            ).to(tl.int32)
            tm2 = tl.load(
                top_tok_ptr + tok_base + tl.maximum(p_offs - 2, 0),
                mask=(p_offs >= 2) & p_mask,
                other=0,
            ).to(tl.int32)
            tm3 = tl.load(
                top_tok_ptr + tok_base + tl.maximum(p_offs - 3, 0),
                mask=(p_offs >= 3) & p_mask,
                other=0,
            ).to(tl.int32)
            tm1 = tl.minimum(tl.maximum(tm1, 0), VOCAB_SIZE - 1)
            tm2 = tl.minimum(tl.maximum(tm2, 0), VOCAB_SIZE - 1)
            tm3 = tl.minimum(tl.maximum(tm3, 0), VOCAB_SIZE - 1)

            eq1_any = (tm1 == prev1) & (prev1 >= 3)
            if MASK_WS_EQ1:
                eq1 = eq1_any & (~p1_is_ws)
            else:
                eq1 = eq1_any
            eq2 = eq1_any & (tm2 == prev2) & (prev2 >= 3)
            eq3 = eq2 & (tm3 == prev3) & (prev3 >= 3)

            logits_k = logits_k + cont_scale * (
                eq1.to(tl.float32) + 1.5 * eq2.to(tl.float32) + 2.0 * eq3.to(tl.float32)
            )

            tok_valid = (tok_l > 0) & p_mask
            ptr_m = tl.where(tok_valid, logits_k, -1e4)
            any_v = tl.sum(tok_valid.to(tl.int32), axis=0) > 0
            ptr_max = tl.where(any_v, tl.max(tl.where(p_mask, ptr_m, -1e30), axis=0), 0.0)
            exp_ptr = tl.exp(tl.minimum(tl.maximum(ptr_m - ptr_max, -60.0), 20.0)) * tok_valid.to(tl.float32)
            p_ptr = exp_ptr / tl.maximum(tl.sum(exp_ptr, axis=0), 1e-6)

            ps_k = tl.load(p_slot_ptr + k_i).to(tl.float32)
            w_k = ps_k * p_ptr
            cont_mass_acc += tl.sum(w_k * ((eq1 | eq2) & p_mask).to(tl.float32), axis=0)

            tl.store(scratch_w_ptr + tok_base + p_offs, w_k, mask=p_mask)
            tl.store(scratch_tok_ptr + tok_base + p_offs, tok_l, mask=p_mask)

        tl.debug_barrier()
        # Zero-atomic deterministic vocab scatter across tiles of 32 vocab IDs
        KP: tl.constexpr = TOP_K * P
        kp_offs = tl.arange(0, BLOCK_KP)
        kp_mask = kp_offs < KP
        w_kp = tl.load(scratch_w_ptr + kp_offs, mask=kp_mask, other=0.0)
        tok_kp = tl.load(scratch_tok_ptr + kp_offs, mask=kp_mask, other=-1)

        ptr_top1 = tl.full((), 0.0, dtype=tl.float32)
        v_tile = tl.arange(0, 32)
        for v0 in range(0, VOCAB_SIZE, 32):
            v_offs = v0 + v_tile
            v_m = v_offs < VOCAB_SIZE
            eq_v = kp_mask[None, :] & (tok_kp[None, :] == v_offs[:, None])
            cp_v = tl.sum(tl.where(eq_v, w_kp[None, :], 0.0), axis=1)
            tl.store(copy_probs_ptr + v_offs, cp_v, mask=v_m)
            ptr_top1 = tl.maximum(ptr_top1, tl.max(tl.where(v_m, cp_v, 0.0), axis=0))

        c_hit = tl.load(scalars_in_ptr + 0)
        has_vis = tl.load(scalars_in_ptr + 1) > 0.5
        s_null = tl.load(scalars_in_ptr + 2)
        s_max = tl.load(scalars_in_ptr + 3)
        ev_lex_max = tl.load(scalars_in_ptr + 4)

        ev_ch = tl.where(has_vis, c_hit, 0.0)
        ev_margin = tl.where(has_vis, tl.minimum(tl.maximum((s_max - s_null) / 8.0, -2.0), 2.0), 0.0)
        ev_top1 = tl.where(has_vis, ptr_top1, 0.0)
        ev_lex = tl.where(has_vis, ev_lex_max, 0.0)
        ev_cont = tl.where(has_vis, cont_mass_acc, 0.0)

        tl.store(ev_feat_5_ptr + 0, ev_ch)
        tl.store(ev_feat_5_ptr + 1, ev_margin)
        tl.store(ev_feat_5_ptr + 2, ev_top1)
        tl.store(ev_feat_5_ptr + 3, ev_lex)
        tl.store(ev_feat_5_ptr + 4, ev_cont)

    @triton.jit
    def _enc_win8_step_kernel(
        step_meta_ptr,
        tok_emb_ptr,
        c_win8_ring_ptr,
        enc_norm_w_ptr,
        e_tok_out_ptr,
        win8_out_ptr,
        c_norm_out_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        D_CHAR: tl.constexpr,
        W8: tl.constexpr,
        BLOCK_W8: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """Fused `tok_emb[tid]` + in-place `c_win8_ring` shift + `rms_norm(win8, enc_norm_in)`."""
        tid = tl.load(step_meta_ptr + 0).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        e_tok = tl.load(tok_emb_ptr + tid * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        tl.store(e_tok_out_ptr + d_offs, e_tok, mask=d_mask)

        w_offs = tl.arange(0, BLOCK_W8)
        w_mask = w_offs < W8
        # Chronological shift left by D_CHAR; last D_CHAR elements come from e_tok[:D_CHAR]
        src_idx = tl.minimum(w_offs + D_CHAR, W8 - 1)
        old_val = tl.load(c_win8_ring_ptr + src_idx, mask=w_mask, other=0.0).to(tl.float32)
        tail_idx = tl.maximum(w_offs - (W8 - D_CHAR), 0)
        is_tail = (w_offs >= (W8 - D_CHAR)) & w_mask
        tail_val = tl.load(tok_emb_ptr + tid * D + tail_idx, mask=is_tail, other=0.0).to(tl.float32)
        new_win8 = tl.where(is_tail, tail_val, old_val)
        tl.debug_barrier()
        tl.store(c_win8_ring_ptr + w_offs, new_win8, mask=w_mask)
        tl.store(win8_out_ptr + w_offs, new_win8, mask=w_mask)

        sq = tl.sum(tl.where(w_mask, new_win8 * new_win8, 0.0), axis=0)
        inv_rms = tl.rsqrt(sq / W8 + EPS)
        nw = tl.load(enc_norm_w_ptr + w_offs, mask=w_mask, other=0.0).to(tl.float32)
        tl.store(c_norm_out_ptr + w_offs, new_win8 * inv_rms * nw, mask=w_mask)

    @triton.jit
    def _dec_fuse_prep_kernel(
        step_meta_ptr,
        cur_z_bar_ptr,
        dechunk_norm_w_ptr,
        off_emb_ptr,
        c_norm_ptr,
        dec_fuse_norm_w_ptr,
        out_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        W8: tl.constexpr,
        CAT_D: tl.constexpr,
        BLOCK_CAT: tl.constexpr,
        EPS_DEC: tl.constexpr,
        EPS_FUSE: tl.constexpr,
    ):
        """Fused `rms_norm(cur_z_bar) + off_emb[offset]` + `cat(z_normed, c_norm)` + `rms_norm(dec_fuse_norm)`."""
        offset = tl.load(step_meta_ptr + 1).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        z = tl.load(cur_z_bar_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        z_inv = tl.rsqrt(tl.sum(tl.where(d_mask, z * z, 0.0), axis=0) / D + EPS_DEC)

        c_offs = tl.arange(0, BLOCK_CAT)
        c_mask = c_offs < CAT_D
        is_z = c_offs < D
        c_z_idx = tl.minimum(c_offs, D - 1)
        c_w_idx = tl.maximum(c_offs - D, 0)
        # Recompute z_normed on BLOCK_CAT lanes directly to avoid SMEM roundtrip
        zv = tl.load(cur_z_bar_ptr + c_z_idx, mask=is_z, other=0.0).to(tl.float32)
        dwv = tl.load(dechunk_norm_w_ptr + c_z_idx, mask=is_z, other=0.0).to(tl.float32)
        oev = tl.load(off_emb_ptr + offset * D + c_z_idx, mask=is_z, other=0.0).to(tl.float32)
        cnv = tl.load(c_norm_ptr + c_w_idx, mask=(c_offs >= D) & c_mask, other=0.0).to(tl.float32)
        zn = (zv * z_inv * dwv).to(cur_z_bar_ptr.dtype.element_ty).to(tl.float32)
        z_off = (zn + oev).to(cur_z_bar_ptr.dtype.element_ty).to(tl.float32)
        cat_v = tl.where(is_z, z_off, cnv)
        # Unused z_normed dummy reference avoided by using cat_v
        cat_inv = tl.rsqrt(tl.sum(tl.where(c_mask, cat_v * cat_v, 0.0), axis=0) / CAT_D + EPS_FUSE)
        fw = tl.load(dec_fuse_norm_w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + c_offs, cat_v * cat_inv * fw, mask=c_mask)

    @triton.jit
    def _ssm_step_triton_kernel(
        ug_ptr,
        a_raw_ptr,
        dec_u_ring_ptr,
        dec_s_ptr,
        conv_w_ptr,
        conv_b_ptr,
        ssm_norm_w_ptr,
        out_ptr,
        D_SSM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """Fused CausalByteSSMBlock step: conv4 + in-place ring shift + EMA + RMSNorm * SiLU(g)."""
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D_SSM
        u_t = tl.load(ug_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g_t = tl.load(ug_ptr + D_SSM + offs, mask=mask, other=0.0).to(tl.float32)
        a_t = tl.sigmoid(tl.load(a_raw_ptr + offs, mask=mask, other=0.0).to(tl.float32))

        r0 = tl.load(dec_u_ring_ptr + 0 * D_SSM + offs, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(dec_u_ring_ptr + 1 * D_SSM + offs, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(dec_u_ring_ptr + 2 * D_SSM + offs, mask=mask, other=0.0).to(tl.float32)

        w0 = tl.load(conv_w_ptr + offs * 4 + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(conv_w_ptr + offs * 4 + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(conv_w_ptr + offs * 4 + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(conv_w_ptr + offs * 4 + 3, mask=mask, other=0.0).to(tl.float32)
        u_conv = r0 * w0 + r1 * w1 + r2 * w2 + u_t * w3
        if HAS_BIAS:
            u_conv = u_conv + tl.load(conv_b_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        tl.store(dec_u_ring_ptr + 0 * D_SSM + offs, r1, mask=mask)
        tl.store(dec_u_ring_ptr + 1 * D_SSM + offs, r2, mask=mask)
        tl.store(dec_u_ring_ptr + 2 * D_SSM + offs, u_t, mask=mask)

        u_act = u_conv * tl.sigmoid(u_conv)
        s_prev = tl.load(dec_s_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s_new = a_t * s_prev + (1.0 - a_t) * u_act
        tl.store(dec_s_ptr + offs, s_new, mask=mask)

        s_inv = tl.rsqrt(tl.sum(tl.where(mask, s_new * s_new, 0.0), axis=0) / D_SSM + EPS)
        nw = tl.load(ssm_norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g_act = g_t * tl.sigmoid(g_t)
        tl.store(out_ptr + offs, (s_new * s_inv * nw) * g_act, mask=mask)

    @triton.jit
    def _dp_prep_step_triton_kernel(
        h_ptr,
        h_lex_ptr,
        step_meta_ptr,
        dp_norm_w_ptr,
        lex_norm_w_ptr,
        lex_logit_ptr,
        running_z_sum_ptr,
        ring_z_ptr,
        wq_ptr,
        bq_ptr,
        wk_ptr,
        bk_ptr,
        qk_norm_w_ptr,
        x_out_ptr,
        qc_n_out_ptr,
        kc_n_out_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_BQ: tl.constexpr,
        HAS_BK: tl.constexpr,
        EPS_DP: tl.constexpr,
        EPS_LEX: tl.constexpr,
        EPS_QK: tl.constexpr,
    ):
        """
        Fused DeltaProduct pre-projection step (replaces ~25 PyTorch micro-kernels per layer):
        `dp_norm` -> `safe_unit` -> `lex_norm` -> `z_u` -> `running_z_sum` -> `conv_q/conv_k`
        -> in-place `ring_z` shift -> `qk_norm(qc)` & `qk_norm(kc)`.
        """
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        h_inv = tl.rsqrt(tl.sum(tl.where(mask, h * h, 0.0), axis=0) / D + EPS_DP)
        dp_w = tl.load(dp_norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x_t = h * h_inv * dp_w
        tl.store(x_out_ptr + offs, x_t, mask=mask)

        x_norm = tl.sqrt(tl.sum(tl.where(mask, x_t * x_t, 0.0), axis=0) + 1e-12)
        x_u = x_t / tl.maximum(x_norm, 1e-6)

        hl = tl.load(h_lex_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        hl_inv = tl.rsqrt(tl.sum(tl.where(mask, hl * hl, 0.0), axis=0) / D + EPS_LEX)
        lex_w = tl.load(lex_norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        hl_n = hl * hl_inv * lex_w
        hl_norm = tl.sqrt(tl.sum(tl.where(mask, hl_n * hl_n, 0.0), axis=0) + 1e-12)
        hl_u = hl_n / tl.maximum(hl_norm, 1e-6)

        w_lex = tl.sigmoid(tl.load(lex_logit_ptr + 0).to(tl.float32))
        z_mix = w_lex * hl_u + (1.0 - w_lex) * x_u
        z_norm = tl.sqrt(tl.sum(tl.where(mask, z_mix * z_mix, 0.0), axis=0) + 1e-12)
        z_u = z_mix / tl.maximum(z_norm, 1e-6)

        rs = tl.load(running_z_sum_ptr + offs, mask=mask, other=0.0).to(tl.float32) + z_u
        tl.store(running_z_sum_ptr + offs, rs, mask=mask)
        denom = tl.load(step_meta_ptr + 3).to(tl.float32) + 3.0
        zc = z_u - rs / denom

        r0 = tl.load(ring_z_ptr + 0 * D + offs, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(ring_z_ptr + 1 * D + offs, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(ring_z_ptr + 2 * D + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(ring_z_ptr + 0 * D + offs, r1, mask=mask)
        tl.store(ring_z_ptr + 1 * D + offs, r2, mask=mask)
        tl.store(ring_z_ptr + 2 * D + offs, zc, mask=mask)

        wq0 = tl.load(wq_ptr + offs * 4 + 0, mask=mask, other=0.0).to(tl.float32)
        wq1 = tl.load(wq_ptr + offs * 4 + 1, mask=mask, other=0.0).to(tl.float32)
        wq2 = tl.load(wq_ptr + offs * 4 + 2, mask=mask, other=0.0).to(tl.float32)
        wq3 = tl.load(wq_ptr + offs * 4 + 3, mask=mask, other=0.0).to(tl.float32)
        qc = r0 * wq0 + r1 * wq1 + r2 * wq2 + zc * wq3
        if HAS_BQ:
            qc = qc + tl.load(bq_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        wk0 = tl.load(wk_ptr + offs * 4 + 0, mask=mask, other=0.0).to(tl.float32)
        wk1 = tl.load(wk_ptr + offs * 4 + 1, mask=mask, other=0.0).to(tl.float32)
        wk2 = tl.load(wk_ptr + offs * 4 + 2, mask=mask, other=0.0).to(tl.float32)
        wk3 = tl.load(wk_ptr + offs * 4 + 3, mask=mask, other=0.0).to(tl.float32)
        kc = r0 * wk0 + r1 * wk1 + r2 * wk2 + zc * wk3
        if HAS_BK:
            kc = kc + tl.load(bk_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        qk_w = tl.load(qk_norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        qc_inv = tl.rsqrt(tl.sum(tl.where(mask, qc * qc, 0.0), axis=0) / D + EPS_QK)
        kc_inv = tl.rsqrt(tl.sum(tl.where(mask, kc * kc, 0.0), axis=0) / D + EPS_QK)
        tl.store(qc_n_out_ptr + offs, qc * qc_inv * qk_w, mask=mask)
        tl.store(kc_n_out_ptr + offs, kc * kc_inv * qk_w, mask=mask)

    @triton.jit
    def _add_rms_norm_kernel(
        a_ptr,
        b_ptr,
        w_ptr,
        sum_out_ptr,
        norm_out_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """Fused `s = a + b; n = rms_norm(s, w, eps)` in 1 CTA."""
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        s = (
            tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            + tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        )
        s = s.to(sum_out_ptr.dtype.element_ty).to(tl.float32)
        tl.store(sum_out_ptr + offs, s, mask=mask)
        inv = tl.rsqrt(tl.sum(tl.where(mask, s * s, 0.0), axis=0) / D + EPS)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(norm_out_ptr + offs, s * inv * w, mask=mask)

    @triton.jit
    def _linear_silu_linear_kernel(
        x_ptr,
        norm_w_ptr,
        w1_ptr,
        b1_ptr,
        w2_ptr,
        b2_ptr,
        out_ptr,
        D_IN: tl.constexpr,
        H_MID: tl.constexpr,
        D_OUT: tl.constexpr,
        BLOCK_H: tl.constexpr,
        TILE_K: tl.constexpr,
        TILE_O: tl.constexpr,
        HAS_NORM: tl.constexpr,
        HAS_B1: tl.constexpr,
        HAS_B2: tl.constexpr,
        ACT_OUT: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """
        Single-CTA fused 2-layer small MLP (`optional rms_norm -> fc1 -> silu -> fc2 -> optional act`)
        for `B=1` streaming (`H_MID <= 64`). Eliminates 5-7 micro-kernels + cuBLAS dot/reduce overhead.
        """
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H_MID
        k_offs = tl.arange(0, TILE_K)

        inv_rms = tl.full((), 1.0, dtype=tl.float32)
        if HAS_NORM:
            sq = tl.full((), 0.0, dtype=tl.float32)
            for k0 in range(0, D_IN, TILE_K):
                km = (k0 + k_offs) < D_IN
                xv = tl.load(x_ptr + k0 + k_offs, mask=km, other=0.0).to(tl.float32)
                sq = sq + tl.sum(tl.where(km, xv * xv, 0.0), axis=0)
            inv_rms = tl.rsqrt(sq / D_IN + EPS)

        h_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if HAS_B1:
            h_acc = tl.load(b1_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)

        for k0 in range(0, D_IN, TILE_K):
            km = (k0 + k_offs) < D_IN
            xv = tl.load(x_ptr + k0 + k_offs, mask=km, other=0.0).to(tl.float32)
            if HAS_NORM:
                nw = tl.load(norm_w_ptr + k0 + k_offs, mask=km, other=0.0).to(tl.float32)
                xv = (xv * inv_rms * nw).to(x_ptr.dtype.element_ty).to(tl.float32)
            w1_idx = h_offs[:, None] * D_IN + (k0 + k_offs)[None, :]
            w1_m = h_mask[:, None] & km[None, :]
            w1_tile = tl.load(w1_ptr + w1_idx, mask=w1_m, other=0.0).to(tl.float32)
            h_acc = h_acc + tl.sum(w1_tile * xv[None, :], axis=1)

        h_act = tl.where(h_mask, h_acc * tl.sigmoid(h_acc), 0.0).to(x_ptr.dtype.element_ty).to(tl.float32)

        o_offs = tl.arange(0, TILE_O)
        for o0 in range(0, D_OUT, TILE_O):
            om = (o0 + o_offs) < D_OUT
            w2_idx = (o0 + o_offs)[:, None] * H_MID + h_offs[None, :]
            w2_m = om[:, None] & h_mask[None, :]
            w2_tile = tl.load(w2_ptr + w2_idx, mask=w2_m, other=0.0).to(tl.float32)
            y = tl.sum(w2_tile * h_act[None, :], axis=1)
            if HAS_B2:
                y = y + tl.load(b2_ptr + o0 + o_offs, mask=om, other=0.0).to(tl.float32)
            if ACT_OUT == 1:
                y = tl.sigmoid(y)
            tl.store(out_ptr + o0 + o_offs, y, mask=om)

    @triton.jit
    def _dp_out_gate_norm_kernel(
        read_ptr,
        out_norm_w_ptr,
        g_raw_ptr,
        out_ptr,
        D_TOT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """Fused `rms_norm(read_t, out_norm) * sigmoid(g_raw)` in 1 CTA."""
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D_TOT
        r = tl.load(read_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(tl.where(mask, r * r, 0.0), axis=0) / D_TOT + EPS)
        nw = tl.load(out_norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gr = tl.load(g_raw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rn = (r * inv * nw).to(out_ptr.dtype.element_ty).to(tl.float32)
        gv = tl.sigmoid(gr).to(out_ptr.dtype.element_ty).to(tl.float32)
        tl.store(out_ptr + offs, rn * gv, mask=mask)

    @triton.jit
    def _attnres_push_and_mix_kernel(
        h_base_ptr,
        h_delta_ptr,
        hist_buf_ptr,
        hist_norm_buf_ptr,
        key_norm_w_ptr,
        query_ptr,
        next_norm_w_ptr,
        out_ptr,
        out_norm_ptr,
        K_LEN: tl.constexpr,
        DO_ADD: tl.constexpr,
        DO_MIX: tl.constexpr,
        DO_NEXT_NORM: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EPS: tl.constexpr,
        NEXT_EPS: tl.constexpr,
    ):
        """
        O(L) single-CTA BlockAttnRes step: optionally adds `h_base + h_delta`, pushes into
        `hist_buf` / `hist_norm_buf`, mixes `softmax(<hist_norm, w*q>) @ hist_buf`, and
        optionally emits `rms_norm(out, next_norm_w)` (replaces ~10 micro-kernels per sub-layer).
        """
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        h_new = tl.load(h_base_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if DO_ADD:
            h_new = (
                h_new + tl.load(h_delta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            ).to(h_base_ptr.dtype.element_ty).to(tl.float32)
        h_inv = tl.rsqrt(tl.sum(tl.where(mask, h_new * h_new, 0.0), axis=0) / D + EPS)
        h_hat = h_new * h_inv
        slot_off = tl.cast(K_LEN - 1, tl.int64) * D + offs
        tl.store(hist_buf_ptr + slot_off, h_new, mask=mask)
        tl.store(hist_norm_buf_ptr + slot_off, h_hat, mask=mask)

        if DO_MIX:
            kw = tl.load(key_norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            qv = tl.load(query_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            q_eff = kw * qv

            l_max = tl.full((), -1.0e30, dtype=tl.float32)
            for k in tl.static_range(K_LEN):
                if k == K_LEN - 1:
                    vk_hat = h_hat
                else:
                    vk_hat = tl.load(hist_norm_buf_ptr + k * D + offs, mask=mask, other=0.0).to(tl.float32)
                lk = tl.sum(tl.where(mask, vk_hat * q_eff, 0.0), axis=0)
                l_max = tl.maximum(l_max, lk)

            w_sum = tl.full((), 0.0, dtype=tl.float32)
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
            for k in tl.static_range(K_LEN):
                if k == K_LEN - 1:
                    vk_hat = h_hat
                    vk = h_new
                else:
                    vk_hat = tl.load(hist_norm_buf_ptr + k * D + offs, mask=mask, other=0.0).to(tl.float32)
                    vk = tl.load(hist_buf_ptr + k * D + offs, mask=mask, other=0.0).to(tl.float32)
                lk = tl.sum(tl.where(mask, vk_hat * q_eff, 0.0), axis=0)
                ek = tl.exp(lk - l_max)
                w_sum = w_sum + ek
                acc = acc + ek * vk

            h_out = (acc / w_sum).to(out_ptr.dtype.element_ty).to(tl.float32)
            tl.store(out_ptr + offs, h_out, mask=mask)
            if DO_NEXT_NORM:
                n_inv = tl.rsqrt(tl.sum(tl.where(mask, h_out * h_out, 0.0), axis=0) / D + NEXT_EPS)
                nw = tl.load(next_norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(out_norm_ptr + offs, h_out * n_inv * nw, mask=mask)

    @triton.jit
    def _denseptr_read_queries_kernel(
        dec_pre_ptr,
        last_u_q_ptr,
        sem_nw_ptr,
        sem_w_ptr,
        ptr_nw_ptr,
        ptr_w_ptr,
        null_q_w_ptr,
        null_u_w_ptr,
        q_sem_out_ptr,
        q_ptr_out_ptr,
        q_sink_out_ptr,
        D: tl.constexpr,
        SEM_DIM: tl.constexpr,
        PTR_DIM: tl.constexpr,
        N_SURP: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_SEM: tl.constexpr,
        BLOCK_PTR: tl.constexpr,
        BLOCK_U: tl.constexpr,
        TILE_K: tl.constexpr,
        EPS_SEM: tl.constexpr,
        EPS_PTR: tl.constexpr,
        Q_SINK_SCALE: tl.constexpr,
    ):
        """Fuses sem_q_norm+proj, ptr_q_norm+proj, and null_q/u_proj+tanh into 1 CTA."""
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        x = tl.load(dec_pre_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        sq = tl.sum(tl.where(d_mask, x * x, 0.0), axis=0) / D
        inv_sem = tl.rsqrt(sq + EPS_SEM)
        inv_ptr = tl.rsqrt(sq + EPS_PTR)

        s_offs = tl.arange(0, BLOCK_SEM)
        s_mask = s_offs < SEM_DIM
        p_offs = tl.arange(0, BLOCK_PTR)
        p_mask = p_offs < PTR_DIM
        acc_sem = tl.zeros((BLOCK_SEM,), dtype=tl.float32)
        acc_ptr = tl.zeros((BLOCK_PTR,), dtype=tl.float32)
        acc_nq = tl.full((), 0.0, dtype=tl.float32)

        for k0 in tl.static_range(0, D, TILE_K):
            k_offs = k0 + tl.arange(0, TILE_K)
            k_mask = k_offs < D
            xk = tl.load(dec_pre_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            snw = tl.load(sem_nw_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            pnw = tl.load(ptr_nw_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            xn_s = (xk * inv_sem * snw).to(dec_pre_ptr.dtype.element_ty).to(tl.float32)
            xn_p = (xk * inv_ptr * pnw).to(dec_pre_ptr.dtype.element_ty).to(tl.float32)

            ws = tl.load(
                sem_w_ptr + s_offs[:, None] * D + k_offs[None, :],
                mask=s_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_sem += tl.sum(ws * xn_s[None, :], axis=1)

            wp = tl.load(
                ptr_w_ptr + p_offs[:, None] * D + k_offs[None, :],
                mask=p_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_ptr += tl.sum(wp * xn_p[None, :], axis=1)

            wnq = tl.load(null_q_w_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            acc_nq += tl.sum(tl.where(k_mask, xn_p * wnq, 0.0), axis=0)

        u_offs = tl.arange(0, BLOCK_U)
        u_mask = u_offs < N_SURP
        uv = tl.load(last_u_q_ptr + u_offs, mask=u_mask, other=0.0).to(tl.float32) - 0.5
        wnu = tl.load(null_u_w_ptr + u_offs, mask=u_mask, other=0.0).to(tl.float32)
        acc_nu = tl.sum(tl.where(u_mask, uv * wnu, 0.0), axis=0)
        z = acc_nq + acc_nu
        q_sink = Q_SINK_SCALE * (2.0 * tl.sigmoid(2.0 * z) - 1.0)

        tl.store(q_sem_out_ptr + s_offs, acc_sem, mask=s_mask)
        tl.store(q_ptr_out_ptr + p_offs, acc_ptr, mask=p_mask)
        tl.store(q_sink_out_ptr, q_sink)

    @triton.jit
    def _encode_payload_keys_kernel(
        tok_ptr,
        emb_ptr,
        c1_wt_ptr,
        c1_b_ptr,
        c2_wt_ptr,
        c2_b_ptr,
        pn_w_ptr,
        out_ptr,
        P: tl.constexpr,
        PTR_DIM: tl.constexpr,
        VOCAB_SIZE: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_C: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """
        Register-resident `DensePtr` payload encoder (`grid=(K,)`) replacing embedding +
        2x cuDNN `implicit_convolve_sgemm` + RMSNorm + safe_unit (11 kernels -> 1).
        Expects `c1_wt` shaped `(5, ci, co)` and `c2_wt` shaped `(3, ci, co)`.
        """
        pid = tl.program_id(0).to(tl.int64)
        p_offs = tl.arange(0, BLOCK_P)
        p_mask = p_offs < P
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < PTR_DIM

        acc1 = tl.zeros((BLOCK_P, BLOCK_C), dtype=tl.float32)
        w_stride = PTR_DIM * PTR_DIM
        for tap in tl.static_range(5):
            p_src = p_offs + (tap - 2)
            v_src = (p_src >= 0) & (p_src < P) & p_mask
            p_safe = tl.minimum(tl.maximum(p_src, 0), P - 1)
            tids = tl.load(tok_ptr + pid * P + p_safe, mask=v_src, other=0).to(tl.int64)
            tids = tl.minimum(tl.maximum(tids, 0), VOCAB_SIZE - 1)
            e_s = tl.load(
                emb_ptr + tids[:, None] * PTR_DIM + c_offs[None, :],
                mask=v_src[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            w1 = tl.load(
                c1_wt_ptr + tap * w_stride + c_offs[:, None] * PTR_DIM + c_offs[None, :],
                mask=c_mask[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc1 += tl.dot(e_s, w1, allow_tf32=False)

        b1 = tl.load(c1_b_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        z1 = (acc1 + b1[None, :]).to(emb_ptr.dtype.element_ty).to(tl.float32)
        x1 = tl.where(p_mask[:, None] & c_mask[None, :], z1 * tl.sigmoid(z1), 0.0).to(emb_ptr.dtype.element_ty).to(tl.float32)

        s_m1 = (p_offs[:, None] - 1 == p_offs[None, :]).to(tl.float32)
        s_p1 = (p_offs[:, None] + 1 == p_offs[None, :]).to(tl.float32)
        x1_m1 = tl.dot(s_m1, x1, allow_tf32=False)
        x1_p1 = tl.dot(s_p1, x1, allow_tf32=False)

        w2_0 = tl.load(
            c2_wt_ptr + 0 * w_stride + c_offs[:, None] * PTR_DIM + c_offs[None, :],
            mask=c_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w2_1 = tl.load(
            c2_wt_ptr + 1 * w_stride + c_offs[:, None] * PTR_DIM + c_offs[None, :],
            mask=c_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w2_2 = tl.load(
            c2_wt_ptr + 2 * w_stride + c_offs[:, None] * PTR_DIM + c_offs[None, :],
            mask=c_mask[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        b2 = tl.load(c2_b_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        z2 = (
            tl.dot(x1_m1, w2_0, allow_tf32=False)
            + tl.dot(x1, w2_1, allow_tf32=False)
            + tl.dot(x1_p1, w2_2, allow_tf32=False)
            + b2[None, :]
        ).to(emb_ptr.dtype.element_ty).to(tl.float32)
        x2 = (x1 + z2 * tl.sigmoid(z2)).to(emb_ptr.dtype.element_ty).to(tl.float32)

        inv_rms = tl.rsqrt(
            tl.sum(tl.where(c_mask[None, :], x2 * x2, 0.0), axis=1, keep_dims=True) / PTR_DIM + EPS
        )
        pnw = tl.load(pn_w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        x2n = x2 * inv_rms * pnw[None, :]
        nrm = tl.sqrt(tl.sum(tl.where(c_mask[None, :], x2n * x2n, 0.0), axis=1, keep_dims=True))
        out = x2n / tl.maximum(nrm, 1e-6)
        tl.store(
            out_ptr + pid * P * PTR_DIM + p_offs[:, None] * PTR_DIM + c_offs[None, :],
            out,
            mask=p_mask[:, None] & c_mask[None, :],
        )

    @triton.jit
    def _denseptr_miss_logits_v4_kernel(
        dec_pre_ptr,
        c_hit_ptr,
        g_copy_ptr,
        miss_nw_ptr,
        mg_w1_ptr,
        mg_b1_ptr,
        mg_w2_ptr,
        mg_b2_ptr,
        mf_w1_ptr,
        mf_b1_ptr,
        mf_w2_ptr,
        mf_b2_ptr,
        out_ptr,
        D: tl.constexpr,
        H_MG: tl.constexpr,
        H_MF: tl.constexpr,
        V: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_MG: tl.constexpr,
        BLOCK_MF: tl.constexpr,
        TILE_K: tl.constexpr,
        TILE_O: tl.constexpr,
        HAS_MGB1: tl.constexpr,
        HAS_MGB2: tl.constexpr,
        HAS_MFB1: tl.constexpr,
        HAS_MFB2: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """Fuses DensePtr v4/v5/v6 `compute_miss_logits` (15 micro-kernels -> 1 CTA)."""
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        x = tl.load(dec_pre_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(tl.where(d_mask, x * x, 0.0), axis=0) / D + EPS)

        mg_offs = tl.arange(0, BLOCK_MG)
        mg_mask = mg_offs < H_MG
        mf_offs = tl.arange(0, BLOCK_MF)
        mf_mask = mf_offs < H_MF
        acc_mg = tl.zeros((BLOCK_MG,), dtype=tl.float32)
        acc_mf = tl.zeros((BLOCK_MF,), dtype=tl.float32)

        for k0 in tl.static_range(0, D, TILE_K):
            k_offs = k0 + tl.arange(0, TILE_K)
            k_mask = k_offs < D
            xk = tl.load(dec_pre_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            nw = tl.load(miss_nw_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
            xn = (xk * inv * nw).to(dec_pre_ptr.dtype.element_ty).to(tl.float32)

            wmg = tl.load(
                mg_w1_ptr + mg_offs[:, None] * D + k_offs[None, :],
                mask=mg_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_mg += tl.sum(wmg * xn[None, :], axis=1)

            wmf = tl.load(
                mf_w1_ptr + mf_offs[:, None] * D + k_offs[None, :],
                mask=mf_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_mf += tl.sum(wmf * xn[None, :], axis=1)

        if HAS_MGB1:
            acc_mg += tl.load(mg_b1_ptr + mg_offs, mask=mg_mask, other=0.0).to(tl.float32)
        h_mg = tl.where(mg_mask, acc_mg * tl.sigmoid(acc_mg), 0.0).to(dec_pre_ptr.dtype.element_ty).to(tl.float32)
        wmg2 = tl.load(mg_w2_ptr + mg_offs, mask=mg_mask, other=0.0).to(tl.float32)
        mg_logit = tl.sum(h_mg * wmg2, axis=0)
        if HAS_MGB2:
            mg_logit += tl.load(mg_b2_ptr).to(tl.float32)

        g_copy = tl.load(g_copy_ptr).to(tl.float32)
        c_hit = tl.load(c_hit_ptr).to(tl.float32)
        g_miss = tl.where(g_copy > 0.0, tl.sigmoid(mg_logit), 0.0)
        miss_gate = 1.0 - (1.0 - g_copy) * (1.0 - g_miss)
        omc = 1.0 - c_hit
        miss_w = tl.minimum(tl.maximum(miss_gate * omc * omc, 0.0), 1.0)

        if HAS_MFB1:
            acc_mf += tl.load(mf_b1_ptr + mf_offs, mask=mf_mask, other=0.0).to(tl.float32)
        h_mf = tl.where(mf_mask, acc_mf * tl.sigmoid(acc_mf), 0.0).to(dec_pre_ptr.dtype.element_ty).to(tl.float32)

        for o0 in tl.static_range(0, V, TILE_O):
            o_offs = o0 + tl.arange(0, TILE_O)
            o_mask = o_offs < V
            wmf2 = tl.load(
                mf_w2_ptr + o_offs[:, None] * H_MF + mf_offs[None, :],
                mask=o_mask[:, None] & mf_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            raw = tl.sum(wmf2 * h_mf[None, :], axis=1)
            if HAS_MFB2:
                raw += tl.load(mf_b2_ptr + o_offs, mask=o_mask, other=0.0).to(tl.float32)
            out_v = miss_w * (10.0 * (2.0 * tl.sigmoid(0.2 * raw) - 1.0))
            tl.store(out_ptr + o_offs, out_v, mask=o_mask)

    @triton.jit
    def _unpack_tmac_lut_kernel(
        packed_ptr,
        scales_ptr,
        out_ptr,
        total_bytes,
        k_bytes,
        in_features,
        g32,
        ROW_ALIGNED: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        """
        Ultra-fast base-3 2-bit T-MAC unpacker (`uint8` -> dense FP16/FP32) for Tensor-Core
        prefill (`n_tot >= 64`). Preserves exact `{-1, 0, +1} * scale_fp16` bit-for-bit.
        """
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
        mask = offs < total_bytes
        c_raw = tl.load(packed_ptr + offs, mask=mask, other=40).to(tl.int32)
        c = tl.minimum(c_raw, 80)

        o = offs // k_bytes
        b = offs - o * k_bytes
        if ROW_ALIGNED:
            sc = tl.load(scales_ptr + o * g32 + (b >> 3), mask=mask, other=0.0).to(tl.float32)
        else:
            sc = tl.load(scales_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        hi = (c * 57) >> 9
        lo = c - hi * 9
        d1 = (lo * 11) >> 5
        d0 = lo - d1 * 3
        d3 = (hi * 11) >> 5
        d2 = hi - d3 * 3

        w0 = (d0 - 1).to(tl.float32) * sc
        w1 = (d1 - 1).to(tl.float32) * sc
        w2 = (d2 - 1).to(tl.float32) * sc
        w3 = (d3 - 1).to(tl.float32) * sc

        col_base = b * 4
        row_base = o * in_features
        tl.store(out_ptr + row_base + col_base + 0, w0, mask=mask & (col_base + 0 < in_features))
        tl.store(out_ptr + row_base + col_base + 1, w1, mask=mask & (col_base + 1 < in_features))
        tl.store(out_ptr + row_base + col_base + 2, w2, mask=mask & (col_base + 2 < in_features))
        tl.store(out_ptr + row_base + col_base + 3, w3, mask=mask & (col_base + 3 < in_features))

    @triton.jit
    def _denseptr_fuse_logits_kernel(
        lm_logits_ptr,
        copy_probs_ptr,
        c_hit_ptr,
        g_copy_ptr,
        miss_logits_ptr,
        out_logits_ptr,
        out_argmax_ptr,
        VOCAB_SIZE: tl.constexpr,
        BLOCK_V: tl.constexpr,
        HAS_MISS: tl.constexpr,
    ):
        v_offs = tl.arange(0, BLOCK_V)
        v_mask = v_offs < VOCAB_SIZE
        lm_f = tl.load(lm_logits_ptr + v_offs, mask=v_mask, other=-1e30).to(tl.float32)
        if HAS_MISS:
            lm_f = lm_f + tl.load(miss_logits_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32)

        mx = tl.max(tl.where(v_mask, lm_f, -1e30), axis=0)
        lse = mx + tl.log(tl.sum(tl.where(v_mask, tl.exp(lm_f - mx), 0.0), axis=0))
        log_p = lm_f - lse

        c_hit = tl.load(c_hit_ptr + 0).to(tl.float32)
        g_copy = tl.load(g_copy_ptr + 0).to(tl.float32)
        lam = tl.minimum(tl.maximum(c_hit * g_copy, 0.0), 0.995)
        base_log = log_p + tl.log(1.0 - lam)

        cp = tl.minimum(tl.maximum(tl.load(copy_probs_ptr + v_offs, mask=v_mask, other=0.0).to(tl.float32), 0.0), 1.0)
        has_cp = (cp > 0.0) & (lam > 0.0)
        log_cp = tl.log(tl.maximum(lam * cp, 1e-30))
        hi = tl.maximum(base_log, log_cp)
        lo = tl.minimum(base_log, log_cp)
        fused_hit = hi + tl.log(1.0 + tl.exp(lo - hi))
        out_v = tl.where(has_cp, fused_hit, base_log)

        tl.store(out_logits_ptr + v_offs, out_v, mask=v_mask)
        mx_out = tl.max(tl.where(v_mask, out_v, -1e30), axis=0)
        arg = tl.min(tl.where(v_mask & (out_v == mx_out), v_offs, VOCAB_SIZE), axis=0)
        tl.store(out_argmax_ptr + 0, arg.to(tl.int64))


def spacebyte_enforce_max_span_triton(
    b_raw: torch.Tensor,
    valid_mask: torch.Tensor,
    can_fire: torch.Tensor,
    init_run_len: torch.Tensor,
    max_span: int,
    force_first: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Bit-exact CUDA Triton replacement for `_spacebyte_enforce_max_span_jit`.
    Single `(B,)` launch with register-resident `run_len` and zero Python/JIT loop overhead.
    """
    if not is_fast_triton_ops_available(b_raw.device):
        raise RuntimeError("spacebyte_enforce_max_span_triton requires CUDA + Triton")
    _ensure_triton_cuda_env()

    B, T = int(b_raw.size(0)), int(b_raw.size(1))
    span_lim = max(1, int(max_span))
    br_c = b_raw.contiguous().view(torch.int8)
    vm_c = valid_mask.contiguous().view(torch.int8)
    cf_c = can_fire.contiguous().view(torch.int8)
    ir_c = init_run_len.contiguous()

    b_out = torch.empty((B, T), device=b_raw.device, dtype=torch.int8)
    f_out = torch.empty((B, T), device=b_raw.device, dtype=torch.int8)
    off_out = torch.empty((B, T), device=b_raw.device, dtype=torch.long)
    final_run = torch.empty((B,), device=b_raw.device, dtype=torch.long)

    _spacebyte_max_span_triton_kernel[(B,)](
        br_c,
        vm_c,
        cf_c,
        ir_c,
        b_out,
        f_out,
        off_out,
        final_run,
        T,
        span_lim,
        FORCE_FIRST=bool(force_first),
    )
    return b_out.view(torch.bool), f_out.view(torch.bool), off_out, final_run


class _EmaScanTritonFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        _ensure_triton_cuda_env()
        orig_dt = a.dtype
        a_f = a.float().contiguous()
        b_f = b.float().contiguous()
        B, L, D = int(a_f.size(0)), int(a_f.size(1)), int(a_f.size(2))
        out = torch.empty_like(a_f)
        if L > 0 and B > 0 and D > 0:
            block_d = 128
            grid = (B, triton.cdiv(D, block_d))
            _ema_scan_fwd_kernel[grid](a_f, b_f, out, L, D, BLOCK_D=block_d)
        ctx.save_for_backward(a_f, out)
        ctx.orig_dt = orig_dt
        return out.to(orig_dt) if orig_dt != torch.float32 else out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a_f, s_out = ctx.saved_tensors
        orig_dt = ctx.orig_dt
        g_f = grad_out.float().contiguous()
        B, L, D = int(a_f.size(0)), int(a_f.size(1)), int(a_f.size(2))
        da = torch.empty_like(a_f)
        db = torch.empty_like(a_f)
        if L > 0 and B > 0 and D > 0:
            block_d = 128
            grid = (B, triton.cdiv(D, block_d))
            _ema_scan_bwd_kernel[grid](a_f, s_out, g_f, da, db, L, D, BLOCK_D=block_d)
        if orig_dt != torch.float32:
            return da.to(orig_dt), db.to(orig_dt)
        return da, db


_HAS_EMA_CUSTOM_OP = False

if _HAS_TRITON and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("calcite_v7::ema_scan_fwd", mutates_args=())
    def _ema_scan_fwd_op(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        _ensure_triton_cuda_env()
        a_f = a.float().contiguous()
        b_f = b.float().contiguous()
        B, L, D = int(a_f.size(0)), int(a_f.size(1)), int(a_f.size(2))
        out = torch.empty_like(a_f)
        if L > 0 and B > 0 and D > 0:
            block_d = 128
            grid = (B, triton.cdiv(D, block_d))
            _ema_scan_fwd_kernel[grid](a_f, b_f, out, L, D, BLOCK_D=block_d)
        return out

    @_ema_scan_fwd_op.register_fake
    def _(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        del b
        return torch.empty(a.shape, device=a.device, dtype=torch.float32)

    @torch.library.custom_op("calcite_v7::ema_scan_bwd", mutates_args=())
    def _ema_scan_bwd_op(
        a: torch.Tensor, s: torch.Tensor, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a_f = a.float().contiguous()
        s_f = s.float().contiguous()
        g_f = grad_out.float().contiguous()
        B, L, D = int(a_f.size(0)), int(a_f.size(1)), int(a_f.size(2))
        da = torch.empty_like(a_f)
        db = torch.empty_like(a_f)
        if L > 0 and B > 0 and D > 0:
            block_d = 128
            grid = (B, triton.cdiv(D, block_d))
            _ema_scan_bwd_kernel[grid](a_f, s_f, g_f, da, db, L, D, BLOCK_D=block_d)
        return da, db

    @_ema_scan_bwd_op.register_fake
    def _(
        a: torch.Tensor, s: torch.Tensor, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del s, grad_out
        return (
            torch.empty(a.shape, device=a.device, dtype=torch.float32),
            torch.empty(a.shape, device=a.device, dtype=torch.float32),
        )

    def _setup_ema_scan_ctx(ctx, inputs, output) -> None:
        a, _b = inputs
        ctx.save_for_backward(a, output)

    def _ema_scan_bwd_bridge(ctx, grad_out: torch.Tensor):
        a, s = ctx.saved_tensors
        return _ema_scan_bwd_op(a, s, grad_out)

    _ema_scan_fwd_op.register_autograd(_ema_scan_bwd_bridge, setup_context=_setup_ema_scan_ctx)
    _HAS_EMA_CUSTOM_OP = True


def ema_scan_triton(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Register-resident Triton EMA scan `s_t = a_t * s_{t-1} + b_t` (`s_{-1} = 0`) over `dim=1`.
    Uses O(1) intermediate buffers in autograd (`18x` lower VRAM than doubling scan) and
    `torch.library.custom_op` for zero-graph-break `fullgraph=True` compilation.
    """
    if not is_fast_triton_ops_available(a.device):
        raise RuntimeError("ema_scan_triton requires CUDA + Triton")
    if _HAS_EMA_CUSTOM_OP:
        orig_dt = a.dtype
        out = _ema_scan_fwd_op(a, b)
        return out.to(orig_dt) if orig_dt != torch.float32 else out
    if int(a.size(1)) <= 1:
        return b
    return _EmaScanTritonFn.apply(a, b)


@torch.no_grad()
def denseptr_push_byte_triton(
    step_meta: torch.Tensor,
    ng_table_3: torch.Tensor,
    ng_table_4: torch.Tensor,
    w_sw: torch.Tensor,
    w_sq: torch.Tensor,
    ring_tok: torch.Tensor,
    ring_z_w: torch.Tensor,
    ring_z_q: torch.Tensor,
    run_len_buf: torch.Tensor,
    prev_ws_buf: torch.Tensor,
    prev_punct_buf: torch.Tensor,
    *,
    hash_buckets: int,
    payload_len: int,
    d_h: int,
) -> None:
    """Single-CTA CUDA-Graph-safe `DensePtr` byte push + chunker FSM scalar sync."""
    _ensure_triton_cuda_env()
    hb = int(hash_buckets)
    _denseptr_push_byte_kernel[(1,)](
        step_meta,
        ng_table_3,
        ng_table_4,
        w_sw,
        w_sq,
        ring_tok,
        ring_z_w,
        ring_z_q,
        run_len_buf,
        prev_ws_buf.view(torch.int8),
        prev_punct_buf.view(torch.int8),
        HASH_BUCKETS=hb,
        HASH_POW2=((hb & (hb - 1)) == 0),
        D_H=int(d_h),
        BLOCK_DH=triton.next_power_of_2(max(16, int(d_h))),
        P=int(payload_len),
        BLOCK_P=triton.next_power_of_2(max(16, int(payload_len))),
        num_warps=2,
    )


@torch.no_grad()
def denseptr_score_topk_triton(
    ring_z_q: torch.Tensor,
    q_sem_raw: torch.Tensor,
    q_sink_mod: torch.Tensor,
    k_lex: torch.Tensor,
    k_sem: torch.Tensor,
    b_slot: torch.Tensor,
    write_chunk_pos: torch.Tensor,
    write_byte_pos: torch.Tensor,
    valid_slot: torch.Tensor,
    step_meta: torch.Tensor,
    lex_scale_logit: torch.Tensor,
    sem_scale_logit: torch.Tensor,
    null_bias: torch.Tensor,
    null_len_logit: torch.Tensor,
    recency_logit: torch.Tensor,
    *,
    version_id: int,
    cap: int,
    d_h: int,
    sem_dim: int,
    query_win: int,
    top_k: int,
    min_byte_lag: int,
    sim_buf: torch.Tensor | None = None,
    sr_buf: torch.Tensor | None = None,
    vis_buf: torch.Tensor | None = None,
    top_idx_out: torch.Tensor | None = None,
    p_slot_out: torch.Tensor | None = None,
    scalars_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Single-CTA CUDA-Graph-safe `DensePtr v3/v4/v5/v6` lexical/semantic scoring, contrastive
    null sink `c_hit`, and deterministic smallest-index top-K over static `cap <= 2048`.
    Returns `(top_idx (1, K) int64, p_slot (1, K) fp32, scalars (5,) fp32=[c_hit, has_vis, s_null, s_max, ev_lex_max])`.
    """
    _ensure_triton_cuda_env()
    dev = ring_z_q.device
    cap_i = int(cap)
    k_eff = min(int(top_k), max(1, cap_i))
    if sim_buf is None:
        sim_buf = torch.empty((cap_i,), device=dev, dtype=torch.float32)
    if sr_buf is None:
        sr_buf = torch.empty((cap_i,), device=dev, dtype=torch.float32)
    if vis_buf is None:
        vis_buf = torch.empty((cap_i,), device=dev, dtype=torch.int8)
    if top_idx_out is None:
        top_idx_out = torch.empty((1, k_eff), device=dev, dtype=torch.long)
    if p_slot_out is None:
        p_slot_out = torch.empty((1, k_eff), device=dev, dtype=torch.float32)
    if scalars_out is None:
        scalars_out = torch.empty((5,), device=dev, dtype=torch.float32)

    vid = int(version_id)
    if vid == 6:
        sem_sp, sqrt_l1p = True, True
        s_sem_min, s_sem_max = 0.0, 6.0
        nl_min, nl_max = 0.20, 0.90
        rec_mult, rec_clamp = 4.0, 7.0
        mg_slope, mg_shift = 16.0, 0.24
        rec_slope, rec_shift = 1.5, 1.0
    elif vid in (4, 5):
        sem_sp, sqrt_l1p = False, False
        s_sem_min, s_sem_max = 0.5, 8.0
        nl_min, nl_max = 0.5, 2.0
        rec_mult, rec_clamp = 4.0, 7.0
        mg_slope, mg_shift = 16.0, 0.24
        rec_slope, rec_shift = 1.5, 1.2
    else:
        sem_sp, sqrt_l1p = False, False
        s_sem_min, s_sem_max = 0.5, 8.0
        nl_min, nl_max = 0.5, 2.0
        rec_mult, rec_clamp = 1.0, 12.0
        mg_slope, mg_shift = 14.0, 0.22
        rec_slope, rec_shift = 2.0, 0.0

    block_n = triton.next_power_of_2(max(16, cap_i))
    block_k = triton.next_power_of_2(max(2, k_eff))
    num_warps = 4 if block_n <= 512 else 8

    _denseptr_score_topk_kernel[(1,)](
        ring_z_q,
        q_sem_raw,
        q_sink_mod,
        k_lex,
        k_sem,
        b_slot,
        write_chunk_pos,
        write_byte_pos,
        valid_slot.view(torch.int8),
        step_meta,
        lex_scale_logit,
        sem_scale_logit,
        null_bias,
        null_len_logit,
        recency_logit,
        sim_buf,
        sr_buf,
        vis_buf,
        top_idx_out,
        p_slot_out,
        scalars_out,
        CAP=cap_i,
        BLOCK_N=block_n,
        TILE_N=64,
        D_H=int(d_h),
        BLOCK_DH=triton.next_power_of_2(max(16, int(d_h))),
        SEM_DIM=int(sem_dim),
        BLOCK_SEM=triton.next_power_of_2(max(16, int(sem_dim))),
        W_Q=int(query_win),
        TOP_K=k_eff,
        BLOCK_K=block_k,
        MIN_BYTE_LAG=int(min_byte_lag),
        SEM_SOFTPLUS=sem_sp,
        SQRT_LOG1P=sqrt_l1p,
        S_SEM_MIN=s_sem_min,
        S_SEM_MAX=s_sem_max,
        NULL_LEN_MIN=nl_min,
        NULL_LEN_MAX=nl_max,
        REC_MULT=rec_mult,
        REC_CLAMP=rec_clamp,
        MG_SLOPE=mg_slope,
        MG_SHIFT=mg_shift,
        REC_SLOPE=rec_slope,
        REC_SHIFT=rec_shift,
        num_warps=num_warps,
    )
    return top_idx_out, p_slot_out, scalars_out


@torch.no_grad()
def denseptr_ptr_scatter_triton(
    q_ptr_raw: torch.Tensor,
    top_pk: torch.Tensor,
    top_tok: torch.Tensor,
    p_slot: torch.Tensor,
    ring_tok: torch.Tensor,
    ptr_scale_logit: torch.Tensor,
    cont_match_logit: torch.Tensor,
    scalars_in: torch.Tensor,
    *,
    top_k: int,
    payload_len: int,
    ptr_dim: int,
    vocab_size: int,
    mask_ws_eq1: bool,
    scratch_w: torch.Tensor | None = None,
    scratch_tok: torch.Tensor | None = None,
    copy_probs_out: torch.Tensor | None = None,
    ev_feat_5_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Single-CTA CUDA-Graph-safe `DensePtr` pointer logits, continuation lock-on, zero-atomic
    vocab scatter (`copy_probs`), and 5-scalar evidence vector `ev_feat_5`.
    """
    _ensure_triton_cuda_env()
    dev = q_ptr_raw.device
    k_i = int(top_k)
    p_i = int(payload_len)
    kp = k_i * p_i
    v_i = int(vocab_size)
    if scratch_w is None:
        scratch_w = torch.empty((kp,), device=dev, dtype=torch.float32)
    if scratch_tok is None:
        scratch_tok = torch.empty((kp,), device=dev, dtype=torch.int32)
    if copy_probs_out is None:
        copy_probs_out = torch.empty((1, v_i), device=dev, dtype=torch.float32)
    if ev_feat_5_out is None:
        ev_feat_5_out = torch.empty((1, 5), device=dev, dtype=torch.float32)

    _denseptr_ptr_scatter_kernel[(1,)](
        q_ptr_raw,
        top_pk,
        top_tok,
        p_slot,
        ring_tok,
        ptr_scale_logit,
        cont_match_logit,
        scalars_in,
        scratch_w,
        scratch_tok,
        copy_probs_out,
        ev_feat_5_out,
        TOP_K=k_i,
        P=p_i,
        BLOCK_P=triton.next_power_of_2(max(16, p_i)),
        BLOCK_KP=triton.next_power_of_2(max(16, kp)),
        PTR_DIM=int(ptr_dim),
        BLOCK_PTR=triton.next_power_of_2(max(16, int(ptr_dim))),
        VOCAB_SIZE=v_i,
        MASK_WS_EQ1=bool(mask_ws_eq1),
        num_warps=4,
    )
    return copy_probs_out, ev_feat_5_out


@torch.no_grad()
def enc_win8_step_triton(
    step_meta: torch.Tensor,
    tok_emb_w: torch.Tensor,
    c_win8_ring: torch.Tensor,
    enc_norm_w: torch.Tensor,
    enc_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_cuda_env()
    dev = c_win8_ring.device
    dt = c_win8_ring.dtype
    d_model = int(tok_emb_w.size(1))
    d_char = int(c_win8_ring.size(2))
    w8 = 8 * d_char
    e_tok = torch.empty((1, d_model), device=dev, dtype=dt)
    win8 = torch.empty((1, w8), device=dev, dtype=dt)
    c_norm = torch.empty((1, w8), device=dev, dtype=dt)
    _enc_win8_step_kernel[(1,)](
        step_meta,
        tok_emb_w,
        c_win8_ring,
        enc_norm_w,
        e_tok,
        win8,
        c_norm,
        D=d_model,
        BLOCK_D=triton.next_power_of_2(d_model),
        D_CHAR=d_char,
        W8=w8,
        BLOCK_W8=triton.next_power_of_2(w8),
        EPS=float(enc_norm_eps),
        num_warps=4,
    )
    return e_tok, win8, c_norm


@torch.no_grad()
def dec_fuse_prep_triton(
    step_meta: torch.Tensor,
    cur_z_bar: torch.Tensor,
    dechunk_norm_w: torch.Tensor,
    dechunk_norm_eps: float,
    off_emb_w: torch.Tensor,
    c_norm: torch.Tensor,
    dec_fuse_norm_w: torch.Tensor,
    dec_fuse_norm_eps: float,
) -> torch.Tensor:
    _ensure_triton_cuda_env()
    dev = cur_z_bar.device
    dt = cur_z_bar.dtype
    d_model = int(cur_z_bar.size(1))
    w8 = int(c_norm.size(1))
    cat_d = d_model + w8
    out = torch.empty((1, cat_d), device=dev, dtype=dt)
    _dec_fuse_prep_kernel[(1,)](
        step_meta,
        cur_z_bar,
        dechunk_norm_w,
        off_emb_w,
        c_norm,
        dec_fuse_norm_w,
        out,
        D=d_model,
        BLOCK_D=triton.next_power_of_2(d_model),
        W8=w8,
        CAT_D=cat_d,
        BLOCK_CAT=triton.next_power_of_2(cat_d),
        EPS_DEC=float(dechunk_norm_eps),
        EPS_FUSE=float(dec_fuse_norm_eps),
        num_warps=4,
    )
    return out


@torch.no_grad()
def ssm_step_triton(
    ug: torch.Tensor,
    a_raw: torch.Tensor,
    dec_u_ring: torch.Tensor,
    dec_s: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    ssm_norm_w: torch.Tensor,
    ssm_norm_eps: float,
) -> torch.Tensor:
    _ensure_triton_cuda_env()
    dev = dec_u_ring.device
    dt = dec_u_ring.dtype
    d_ssm = int(dec_s.size(1))
    out = torch.empty((1, d_ssm), device=dev, dtype=dt)
    has_bias = conv_b is not None
    _ssm_step_triton_kernel[(1,)](
        ug,
        a_raw,
        dec_u_ring,
        dec_s,
        conv_w,
        conv_b if has_bias else conv_w,
        ssm_norm_w,
        out,
        D_SSM=d_ssm,
        BLOCK_D=triton.next_power_of_2(d_ssm),
        HAS_BIAS=has_bias,
        EPS=float(ssm_norm_eps),
        num_warps=4,
    )
    return out


@torch.no_grad()
def dp_prep_step_triton(
    h: torch.Tensor,
    h_lex: torch.Tensor,
    step_meta: torch.Tensor,
    dp_norm_w: torch.Tensor,
    dp_norm_eps: float,
    lex_norm_w: torch.Tensor,
    lex_norm_eps: float,
    lex_logit: torch.Tensor,
    running_z_sum: torch.Tensor,
    ring_z: torch.Tensor,
    wq: torch.Tensor,
    bq: torch.Tensor | None,
    wk: torch.Tensor,
    bk: torch.Tensor | None,
    qk_norm_w: torch.Tensor,
    qk_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_cuda_env()
    dev = h.device
    dt = h.dtype
    d_model = int(h.size(1))
    x_out = torch.empty((1, d_model), device=dev, dtype=dt)
    qc_n = torch.empty((1, d_model), device=dev, dtype=dt)
    kc_n = torch.empty((1, d_model), device=dev, dtype=dt)
    has_bq = bq is not None
    has_bk = bk is not None
    _dp_prep_step_triton_kernel[(1,)](
        h,
        h_lex,
        step_meta,
        dp_norm_w,
        lex_norm_w,
        lex_logit,
        running_z_sum,
        ring_z,
        wq,
        bq if has_bq else wq,
        wk,
        bk if has_bk else wk,
        qk_norm_w,
        x_out,
        qc_n,
        kc_n,
        D=d_model,
        BLOCK_D=triton.next_power_of_2(d_model),
        HAS_BQ=has_bq,
        HAS_BK=has_bk,
        EPS_DP=float(dp_norm_eps),
        EPS_LEX=float(lex_norm_eps),
        EPS_QK=float(qk_norm_eps),
        num_warps=4,
    )
    return x_out, qc_n, kc_n


@torch.no_grad()
def add_rms_norm_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    _ensure_triton_cuda_env()
    d_model = int(a.size(-1))
    s_out = torch.empty_like(a)
    n_out = torch.empty_like(a)
    _add_rms_norm_kernel[(1,)](
        a,
        b,
        norm_w,
        s_out,
        n_out,
        D=d_model,
        BLOCK_D=triton.next_power_of_2(d_model),
        EPS=float(eps),
        num_warps=4,
    )
    return s_out, n_out


@torch.no_grad()
def linear_silu_linear_triton(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor,
    b2: torch.Tensor | None,
    *,
    norm_w: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    act_out: int = 0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    _ensure_triton_cuda_env()
    d_in = int(w1.size(1))
    h_mid = int(w1.size(0))
    d_out = int(w2.size(0))
    dt = out_dtype if out_dtype is not None else x.dtype
    out = torch.empty((1, d_out), device=x.device, dtype=dt)
    block_h = triton.next_power_of_2(max(16, h_mid))
    tile_k = 128 if block_h <= 32 else 64
    tile_o = 128 if d_out >= 64 else triton.next_power_of_2(max(16, d_out))
    has_norm = norm_w is not None
    has_b1 = b1 is not None
    has_b2 = b2 is not None
    _linear_silu_linear_kernel[(1,)](
        x,
        norm_w if has_norm else x,
        w1,
        b1 if has_b1 else w1,
        w2,
        b2 if has_b2 else w2,
        out,
        D_IN=d_in,
        H_MID=h_mid,
        D_OUT=d_out,
        BLOCK_H=block_h,
        TILE_K=tile_k,
        TILE_O=tile_o,
        HAS_NORM=has_norm,
        HAS_B1=has_b1,
        HAS_B2=has_b2,
        ACT_OUT=int(act_out),
        EPS=float(norm_eps),
        num_warps=4,
    )
    return out


@torch.no_grad()
def dp_out_gate_norm_triton(
    read_t: torch.Tensor,
    out_norm_w: torch.Tensor,
    out_norm_eps: float,
    g_raw: torch.Tensor,
) -> torch.Tensor:
    _ensure_triton_cuda_env()
    d_tot = int(read_t.size(-1))
    out = torch.empty_like(read_t)
    _dp_out_gate_norm_kernel[(1,)](
        read_t,
        out_norm_w,
        g_raw,
        out,
        D_TOT=d_tot,
        BLOCK_D=triton.next_power_of_2(d_tot),
        EPS=float(out_norm_eps),
        num_warps=4,
    )
    return out


@torch.no_grad()
def attnres_push_and_mix_triton(
    h_base: torch.Tensor,
    hist_buf: torch.Tensor,
    hist_norm_buf: torch.Tensor,
    k_len: int,
    key_norm_w: torch.Tensor | None,
    query: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    h_delta: torch.Tensor | None = None,
    next_norm_w: torch.Tensor | None = None,
    next_norm_eps: float = 1e-6,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    _ensure_triton_cuda_env()
    d_model = int(h_base.size(1))
    do_add = h_delta is not None
    do_mix = key_norm_w is not None and query is not None and int(k_len) >= 2
    do_next_norm = do_mix and (next_norm_w is not None)
    out = torch.empty((1, d_model), device=h_base.device, dtype=h_base.dtype) if do_mix else h_base
    out_norm = (
        torch.empty((1, d_model), device=h_base.device, dtype=h_base.dtype)
        if do_next_norm
        else out
    )
    _attnres_push_and_mix_kernel[(1,)](
        h_base,
        h_delta if do_add else h_base,
        hist_buf,
        hist_norm_buf,
        key_norm_w if do_mix else h_base,
        query if do_mix else h_base,
        next_norm_w if do_next_norm else h_base,
        out,
        out_norm,
        K_LEN=int(k_len),
        DO_ADD=do_add,
        DO_MIX=do_mix,
        DO_NEXT_NORM=do_next_norm,
        D=d_model,
        BLOCK_D=triton.next_power_of_2(d_model),
        EPS=float(eps),
        NEXT_EPS=float(next_norm_eps),
        num_warps=4,
    )
    if do_next_norm:
        return out, out_norm
    return out


@torch.no_grad()
def unpack_tmac_lut_triton(
    packed_u8: torch.Tensor,
    scales_fp16: torch.Tensor,
    out_features: int,
    in_features: int,
    k_bytes: int,
    row_aligned: bool,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Unpacks 2-bit T-MAC weights `(out_features, k_bytes)` into `(out_features, in_features)`."""
    _ensure_triton_cuda_env()
    out_f = int(out_features)
    in_f = int(in_features)
    kb = int(k_bytes)
    total_b = out_f * kb
    w_out = torch.empty((out_f, in_f), device=packed_u8.device, dtype=out_dtype)
    if total_b == 0:
        return w_out
    g32 = (in_f // 32) if row_aligned else 0
    BLOCK_B = 256
    grid = ((total_b + BLOCK_B - 1) // BLOCK_B,)
    _unpack_tmac_lut_kernel[grid](
        packed_u8,
        scales_fp16,
        w_out,
        total_b,
        kb,
        in_f,
        g32,
        ROW_ALIGNED=bool(row_aligned),
        BLOCK_B=BLOCK_B,
        num_warps=4,
    )
    return w_out


@torch.no_grad()
def denseptr_fuse_logits_triton(
    lm_logits: torch.Tensor,
    copy_probs: torch.Tensor,
    c_hit: torch.Tensor,
    g_copy: torch.Tensor,
    miss_logits: torch.Tensor | None,
    out_logits: torch.Tensor,
    out_argmax: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-CTA CUDA-Graph-safe `DensePtr.fuse_logits` + greedy `argmax`."""
    _ensure_triton_cuda_env()
    v_i = int(lm_logits.size(-1))
    has_miss = miss_logits is not None
    _denseptr_fuse_logits_kernel[(1,)](
        lm_logits,
        copy_probs,
        c_hit,
        g_copy,
        miss_logits if miss_logits is not None else lm_logits,
        out_logits,
        out_argmax,
        VOCAB_SIZE=v_i,
        BLOCK_V=triton.next_power_of_2(max(16, v_i)),
        HAS_MISS=has_miss,
        num_warps=4,
    )
    return out_logits, out_argmax


@torch.no_grad()
def denseptr_read_queries_triton(
    dec_pre: torch.Tensor,
    last_u_q: torch.Tensor,
    sem_nw: torch.Tensor,
    sem_eps: float,
    sem_w: torch.Tensor,
    ptr_nw: torch.Tensor,
    ptr_eps: float,
    ptr_w: torch.Tensor,
    null_q_w: torch.Tensor,
    null_u_w: torch.Tensor,
    q_sink_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_cuda_env()
    dev = dec_pre.device
    dt = dec_pre.dtype
    d_model = int(dec_pre.size(-1))
    sem_dim = int(sem_w.size(0))
    ptr_dim = int(ptr_w.size(0))
    n_surp = int(last_u_q.size(-1))
    q_sem = torch.empty((1, sem_dim), device=dev, dtype=dt)
    q_ptr = torch.empty((1, ptr_dim), device=dev, dtype=dt)
    q_sink = torch.empty((1, 1), device=dev, dtype=torch.float32)
    _denseptr_read_queries_kernel[(1,)](
        dec_pre,
        last_u_q,
        sem_nw,
        sem_w,
        ptr_nw,
        ptr_w,
        null_q_w,
        null_u_w,
        q_sem,
        q_ptr,
        q_sink,
        D=d_model,
        SEM_DIM=sem_dim,
        PTR_DIM=ptr_dim,
        N_SURP=n_surp,
        BLOCK_D=triton.next_power_of_2(d_model),
        BLOCK_SEM=triton.next_power_of_2(max(16, sem_dim)),
        BLOCK_PTR=triton.next_power_of_2(max(16, ptr_dim)),
        BLOCK_U=triton.next_power_of_2(max(16, n_surp)),
        TILE_K=64,
        EPS_SEM=float(sem_eps),
        EPS_PTR=float(ptr_eps),
        Q_SINK_SCALE=float(q_sink_scale),
        num_warps=4,
    )
    return q_sem, q_ptr, q_sink


@torch.no_grad()
def encode_payload_keys_triton(
    tok_ids: torch.Tensor,
    ptr_tok_emb: torch.Tensor,
    c1_wt: torch.Tensor,
    c1_b: torch.Tensor,
    c2_wt: torch.Tensor,
    c2_b: torch.Tensor,
    ptr_k_nw: torch.Tensor,
    ptr_k_eps: float,
) -> torch.Tensor:
    """Fused payload key encoder for `(K, P)` or `(1, K, P)` int16/int64 tokens -> `(..., P, ptr_dim)` fp32."""
    _ensure_triton_cuda_env()
    orig_shape = tok_ids.shape
    p_len = int(orig_shape[-1])
    k_tot = int(tok_ids.numel() // p_len)
    ptr_dim = int(ptr_tok_emb.size(1))
    vocab_size = int(ptr_tok_emb.size(0))
    out = torch.empty((*orig_shape, ptr_dim), device=tok_ids.device, dtype=torch.float32)
    _encode_payload_keys_kernel[(k_tot,)](
        tok_ids.contiguous(),
        ptr_tok_emb,
        c1_wt,
        c1_b,
        c2_wt,
        c2_b,
        ptr_k_nw,
        out,
        P=p_len,
        PTR_DIM=ptr_dim,
        VOCAB_SIZE=vocab_size,
        BLOCK_P=triton.next_power_of_2(max(16, p_len)),
        BLOCK_C=triton.next_power_of_2(max(16, ptr_dim)),
        EPS=float(ptr_k_eps),
        num_warps=2,
    )
    return out


@torch.no_grad()
def denseptr_miss_logits_v4_triton(
    dec_pre: torch.Tensor,
    c_hit: torch.Tensor,
    g_copy: torch.Tensor,
    miss_nw: torch.Tensor,
    miss_eps: float,
    mg_w1: torch.Tensor,
    mg_b1: torch.Tensor | None,
    mg_w2: torch.Tensor,
    mg_b2: torch.Tensor | None,
    mf_w1: torch.Tensor,
    mf_b1: torch.Tensor | None,
    mf_w2: torch.Tensor,
    mf_b2: torch.Tensor | None,
) -> torch.Tensor:
    _ensure_triton_cuda_env()
    d_model = int(dec_pre.size(-1))
    h_mg = int(mg_w1.size(0))
    h_mf = int(mf_w1.size(0))
    v_sz = int(mf_w2.size(0))
    out = torch.empty((1, v_sz), device=dec_pre.device, dtype=torch.float32)
    has_mgb1 = mg_b1 is not None
    has_mgb2 = mg_b2 is not None
    has_mfb1 = mf_b1 is not None
    has_mfb2 = mf_b2 is not None
    _denseptr_miss_logits_v4_kernel[(1,)](
        dec_pre,
        c_hit,
        g_copy,
        miss_nw,
        mg_w1,
        mg_b1 if has_mgb1 else mg_w1,
        mg_w2,
        mg_b2 if has_mgb2 else mg_w2,
        mf_w1,
        mf_b1 if has_mfb1 else mf_w1,
        mf_w2,
        mf_b2 if has_mfb2 else mf_w2,
        out,
        D=d_model,
        H_MG=h_mg,
        H_MF=h_mf,
        V=v_sz,
        BLOCK_D=triton.next_power_of_2(d_model),
        BLOCK_MG=triton.next_power_of_2(max(16, h_mg)),
        BLOCK_MF=triton.next_power_of_2(max(16, h_mf)),
        TILE_K=64,
        TILE_O=128,
        HAS_MGB1=has_mgb1,
        HAS_MGB2=has_mgb2,
        HAS_MFB1=has_mfb1,
        HAS_MFB2=has_mfb2,
        EPS=float(miss_eps),
        num_warps=4,
    )
    return out
