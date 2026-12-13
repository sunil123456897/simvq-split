"""
Fused Register-Resident Triton Kernels for `GatedDeltaProductLayer` (`calcite_v7/dp_triton.py`).

Holds a single `(BLOCK_D, BLOCK_D)` fp32 matrix state `S_t` (and adjoint `G_t` in backward)
inside GPU registers across chunks `t = 0 .. M_len - 1`, implementing:
- KDA channel-wise decay `S <- S * alpha_t`
- `N_H in {1, 2, 3, 4}` sequential generalized Householder-Delta updates (`beta in (0, 2)`)
  with soft RMS-bounded values `v_eff = v / sqrt(1 + mean(v^2))`
- Free detached residual surprise `u_t = min(mean_j(||v_eff_j - S^{(j)} k_j||_2 / sqrt(D)), 1.5)`
- Canonical inclusive-causal read-after-update `y_t = S_t @ q_t`
- Exact chunk-checkpointed backward scan for `(dq, dk, dv, db, da)`.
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


def is_dp_triton_available(device: torch.device, head_dim: int, n_h: int) -> bool:
    return bool(
        _HAS_TRITON
        and device.type == "cuda"
        and 1 <= int(head_dim) <= 64
        and int(n_h) in (1, 2, 3, 4)
    )


if _HAS_TRITON:

    @triton.jit
    def _dp_fwd_triton_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        b_ptr,
        a_ptr,
        out_ptr,
        u_ptr,
        S_starts_ptr,
        S_hist_ptr,
        M_len,
        n_blocks,
        BH,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        N_H: tl.constexpr,
        Bc: tl.constexpr,
        STORE_HIST: tl.constexpr,
        IS_POW2: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        BH_i64 = tl.cast(BH, tl.int64)
        offs = tl.arange(0, BLOCK_D)
        m1 = offs < D
        m2 = m1[:, None] & m1[None, :]
        mat_offs = offs[:, None] * D + offs[None, :]

        S = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)
        stride_m_d = BH_i64 * D
        stride_m_nhd = BH_i64 * (N_H * D)
        stride_m_nh = BH_i64 * N_H
        stride_mat = tl.cast(D, tl.int64) * D
        inv_D = 1.0 / D
        inv_nh = 1.0 / N_H

        for bi in range(n_blocks):
            st_off = (tl.cast(bi, tl.int64) * BH_i64 + bh) * stride_mat + mat_offs
            if IS_POW2:
                tl.store(S_starts_ptr + st_off, S)
            else:
                tl.store(S_starts_ptr + st_off, S, mask=m2)
            s = bi * Bc
            for off in range(Bc):
                m = s + off
                if m < M_len:
                    m_i64 = tl.cast(m, tl.int64)
                    vec_off = m_i64 * stride_m_d + bh * D + offs
                    if IS_POW2:
                        am = tl.load(a_ptr + vec_off).to(tl.float32)
                        qm = tl.load(q_ptr + vec_off).to(tl.float32)
                        S = S * am[None, :]
                    else:
                        am = tl.load(a_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                        qm = tl.load(q_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                        S = (S * am[None, :]) * m2
                    u_acc = tl.full((), 0.0, dtype=tl.float32)

                    for j in tl.static_range(N_H):
                        kv_off = m_i64 * stride_m_nhd + (bh * N_H + j) * D + offs
                        b_off = m_i64 * stride_m_nh + bh * N_H + j
                        if IS_POW2:
                            kj = tl.load(k_ptr + kv_off).to(tl.float32)
                            vj = tl.load(v_ptr + kv_off).to(tl.float32)
                        else:
                            kj = tl.load(k_ptr + kv_off, mask=m1, other=0.0).to(tl.float32)
                            vj = tl.load(v_ptr + kv_off, mask=m1, other=0.0).to(tl.float32)
                        bj = tl.load(b_ptr + b_off).to(tl.float32)

                        sv = tl.rsqrt(1.0 + tl.sum(vj * vj, axis=0) * inv_D)
                        v_eff = vj * sv
                        p = tl.sum(S * kj[None, :], axis=1)
                        r = v_eff - p
                        u_acc = u_acc + tl.sqrt(tl.sum(r * r, axis=0) * inv_D + 1e-8)
                        if IS_POW2:
                            S = S + (bj * r)[:, None] * kj[None, :]
                        else:
                            S = (S + (bj * r)[:, None] * kj[None, :]) * m2

                    if STORE_HIST:
                        hist_off = (m_i64 * BH_i64 + bh) * stride_mat + mat_offs
                        if IS_POW2:
                            tl.store(S_hist_ptr + hist_off, S)
                        else:
                            tl.store(S_hist_ptr + hist_off, S, mask=m2)

                    y = tl.sum(S * qm[None, :], axis=1)
                    if IS_POW2:
                        tl.store(out_ptr + vec_off, y)
                    else:
                        tl.store(out_ptr + vec_off, y, mask=m1)
                    u_val = tl.minimum(u_acc * inv_nh, 1.5)
                    tl.store(u_ptr + m_i64 * BH_i64 + bh, u_val)

    @triton.jit
    def _dp_step_raw_triton_kernel(
        S_io_ptr,
        q_raw_ptr,
        k_raw_ptr,
        v_ptr,
        b_raw_ptr,
        a_raw_ptr,
        out_ptr,
        u_ptr,
        BH,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        N_H: tl.constexpr,
        IS_POW2: tl.constexpr,
    ):
        """
        Fused single-step DeltaProduct kernel accepting RAW projection outputs:
        computes `safe_unit(q_raw)`, `safe_unit(k_raw)`, `sigmoid(a_raw)`, `2*sigmoid(b_raw)`,
        updates `S_io` in-place, and writes `out` `(BH, D)` and `u` `(BH,)`.
        Eliminates ~14 micro-kernels per DP layer inside CUDA Graph.
        """
        bh = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        m1 = offs < D
        m2 = m1[:, None] & m1[None, :]
        mat_offs = offs[:, None] * D + offs[None, :]
        stride_mat = tl.cast(D, tl.int64) * D
        s_base = bh * stride_mat + mat_offs

        if IS_POW2:
            S = tl.load(S_io_ptr + s_base).to(tl.float32)
        else:
            S = tl.load(S_io_ptr + s_base, mask=m2, other=0.0).to(tl.float32)
        inv_D = 1.0 / D
        inv_nh = 1.0 / N_H

        vec_off = bh * D + offs
        if IS_POW2:
            a_raw = tl.load(a_raw_ptr + vec_off).to(tl.float32)
            q_raw = tl.load(q_raw_ptr + vec_off).to(tl.float32)
        else:
            a_raw = tl.load(a_raw_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
            q_raw = tl.load(q_raw_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)

        am = tl.sigmoid(a_raw).to(a_raw_ptr.dtype.element_ty).to(tl.float32)
        qn = tl.sqrt(tl.sum(q_raw * q_raw, axis=0) + 1e-12)
        qm = q_raw / tl.maximum(qn, 1e-6)
        if IS_POW2:
            S = S * am[None, :]
        else:
            S = (S * am[None, :]) * m2

        u_acc = tl.full((), 0.0, dtype=tl.float32)
        for j in tl.static_range(N_H):
            kv_off = (bh * N_H + j) * D + offs
            b_off = bh * N_H + j
            if IS_POW2:
                k_raw = tl.load(k_raw_ptr + kv_off).to(tl.float32)
                vj = tl.load(v_ptr + kv_off).to(tl.float32)
            else:
                k_raw = tl.load(k_raw_ptr + kv_off, mask=m1, other=0.0).to(tl.float32)
                vj = tl.load(v_ptr + kv_off, mask=m1, other=0.0).to(tl.float32)
            b_raw = tl.load(b_raw_ptr + b_off).to(tl.float32)
            kn = tl.sqrt(tl.sum(k_raw * k_raw, axis=0) + 1e-12)
            kj = k_raw / tl.maximum(kn, 1e-6)
            bj = (2.0 * tl.sigmoid(b_raw).to(b_raw_ptr.dtype.element_ty).to(tl.float32)).to(
                b_raw_ptr.dtype.element_ty
            ).to(tl.float32)

            sv = tl.rsqrt(1.0 + tl.sum(vj * vj, axis=0) * inv_D)
            v_eff = vj * sv
            p = tl.sum(S * kj[None, :], axis=1)
            r = v_eff - p
            u_acc = u_acc + tl.sqrt(tl.sum(r * r, axis=0) * inv_D + 1e-8)
            if IS_POW2:
                S = S + (bj * r)[:, None] * kj[None, :]
            else:
                S = (S + (bj * r)[:, None] * kj[None, :]) * m2

        y = tl.sum(S * qm[None, :], axis=1)
        if IS_POW2:
            tl.store(out_ptr + vec_off, y)
            tl.store(u_ptr + bh, tl.minimum(u_acc * inv_nh, 1.5))
            tl.store(S_io_ptr + s_base, S)
        else:
            tl.store(out_ptr + vec_off, y, mask=m1)
            tl.store(u_ptr + bh, tl.minimum(u_acc * inv_nh, 1.5))
            tl.store(S_io_ptr + s_base, S, mask=m2)

    @triton.jit
    def _dp_infer_scan_triton_kernel(
        S_io_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        b_ptr,
        a_ptr,
        out_ptr,
        u_ptr,
        S_hist_ptr,
        M_len,
        BH,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        N_H: tl.constexpr,
        SINGLE_STEP: tl.constexpr,
        STORE_HIST: tl.constexpr,
        IS_POW2: tl.constexpr,
    ):
        """
        Inference-only in-place DeltaProduct scan (`load S_io -> scan -> store S_io`).
        `SINGLE_STEP=True` executes one chunk step (`step()`); `SINGLE_STEP=False` executes
        `M_len` steps (`prefill_commit_with_state()`), optionally writing `S_hist`.
        """
        bh = tl.program_id(0).to(tl.int64)
        BH_i64 = tl.cast(BH, tl.int64)
        offs = tl.arange(0, BLOCK_D)
        m1 = offs < D
        m2 = m1[:, None] & m1[None, :]
        mat_offs = offs[:, None] * D + offs[None, :]
        stride_mat = tl.cast(D, tl.int64) * D
        s_base = bh * stride_mat + mat_offs

        if IS_POW2:
            S = tl.load(S_io_ptr + s_base).to(tl.float32)
        else:
            S = tl.load(S_io_ptr + s_base, mask=m2, other=0.0).to(tl.float32)
        inv_D = 1.0 / D
        inv_nh = 1.0 / N_H

        if SINGLE_STEP:
            vec_off = bh * D + offs
            if IS_POW2:
                am = tl.load(a_ptr + vec_off).to(tl.float32)
                qm = tl.load(q_ptr + vec_off).to(tl.float32)
                S = S * am[None, :]
            else:
                am = tl.load(a_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                qm = tl.load(q_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                S = (S * am[None, :]) * m2
            u_acc = tl.full((), 0.0, dtype=tl.float32)
            for j in tl.static_range(N_H):
                kv_off = (bh * N_H + j) * D + offs
                b_off = bh * N_H + j
                if IS_POW2:
                    kj = tl.load(k_ptr + kv_off).to(tl.float32)
                    vj = tl.load(v_ptr + kv_off).to(tl.float32)
                else:
                    kj = tl.load(k_ptr + kv_off, mask=m1, other=0.0).to(tl.float32)
                    vj = tl.load(v_ptr + kv_off, mask=m1, other=0.0).to(tl.float32)
                bj = tl.load(b_ptr + b_off).to(tl.float32)

                sv = tl.rsqrt(1.0 + tl.sum(vj * vj, axis=0) * inv_D)
                v_eff = vj * sv
                p = tl.sum(S * kj[None, :], axis=1)
                r = v_eff - p
                u_acc = u_acc + tl.sqrt(tl.sum(r * r, axis=0) * inv_D + 1e-8)
                if IS_POW2:
                    S = S + (bj * r)[:, None] * kj[None, :]
                else:
                    S = (S + (bj * r)[:, None] * kj[None, :]) * m2

            y = tl.sum(S * qm[None, :], axis=1)
            if IS_POW2:
                tl.store(out_ptr + vec_off, y)
                tl.store(u_ptr + bh, tl.minimum(u_acc * inv_nh, 1.5))
                tl.store(S_io_ptr + s_base, S)
            else:
                tl.store(out_ptr + vec_off, y, mask=m1)
                tl.store(u_ptr + bh, tl.minimum(u_acc * inv_nh, 1.5))
                tl.store(S_io_ptr + s_base, S, mask=m2)
        else:
            stride_m_d = BH_i64 * D
            stride_m_nhd = BH_i64 * (N_H * D)
            stride_m_nh = BH_i64 * N_H
            for m in range(M_len):
                m_i64 = tl.cast(m, tl.int64)
                vec_off = m_i64 * stride_m_d + bh * D + offs
                if IS_POW2:
                    am = tl.load(a_ptr + vec_off).to(tl.float32)
                    qm = tl.load(q_ptr + vec_off).to(tl.float32)
                    S = S * am[None, :]
                else:
                    am = tl.load(a_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    qm = tl.load(q_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    S = (S * am[None, :]) * m2

                u_acc = tl.full((), 0.0, dtype=tl.float32)
                for j in tl.static_range(N_H):
                    kv_off = m_i64 * stride_m_nhd + (bh * N_H + j) * D + offs
                    b_off = m_i64 * stride_m_nh + bh * N_H + j
                    if IS_POW2:
                        kj = tl.load(k_ptr + kv_off).to(tl.float32)
                        vj = tl.load(v_ptr + kv_off).to(tl.float32)
                    else:
                        kj = tl.load(k_ptr + kv_off, mask=m1, other=0.0).to(tl.float32)
                        vj = tl.load(v_ptr + kv_off, mask=m1, other=0.0).to(tl.float32)
                    bj = tl.load(b_ptr + b_off).to(tl.float32)

                    sv = tl.rsqrt(1.0 + tl.sum(vj * vj, axis=0) * inv_D)
                    v_eff = vj * sv
                    p = tl.sum(S * kj[None, :], axis=1)
                    r = v_eff - p
                    u_acc = u_acc + tl.sqrt(tl.sum(r * r, axis=0) * inv_D + 1e-8)
                    if IS_POW2:
                        S = S + (bj * r)[:, None] * kj[None, :]
                    else:
                        S = (S + (bj * r)[:, None] * kj[None, :]) * m2

                if STORE_HIST:
                    hist_off = (m_i64 * BH_i64 + bh) * stride_mat + mat_offs
                    if IS_POW2:
                        tl.store(S_hist_ptr + hist_off, S)
                    else:
                        tl.store(S_hist_ptr + hist_off, S, mask=m2)

                y = tl.sum(S * qm[None, :], axis=1)
                if IS_POW2:
                    tl.store(out_ptr + vec_off, y)
                else:
                    tl.store(out_ptr + vec_off, y, mask=m1)
                tl.store(u_ptr + m_i64 * BH_i64 + bh, tl.minimum(u_acc * inv_nh, 1.5))

            if IS_POW2:
                tl.store(S_io_ptr + s_base, S)
            else:
                tl.store(S_io_ptr + s_base, S, mask=m2)

    @triton.jit
    def _dp_bwd_triton_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        b_ptr,
        a_ptr,
        S_starts_ptr,
        grad_out_ptr,
        S_pre_buf_ptr,
        R_buf_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        db_ptr,
        da_ptr,
        M_len,
        n_blocks,
        BH,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        N_H: tl.constexpr,
        Bc: tl.constexpr,
        IS_POW2: tl.constexpr,
    ):
        """
        Backward scan using 6x smaller L2-resident `S_pre_buf` (`1` matrix/step vs `N_H+2`)
        plus exact rank-1 algebraic rollback `S^{(j)} = S^{(j+1)} - (bj * rj) k_j^T`.
        """
        bh = tl.program_id(0).to(tl.int64)
        BH_i64 = tl.cast(BH, tl.int64)
        offs = tl.arange(0, BLOCK_D)
        m1 = offs < D
        m2 = m1[:, None] & m1[None, :]
        mat_offs = offs[:, None] * D + offs[None, :]

        G = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)
        stride_m_d = BH_i64 * D
        stride_m_nhd = BH_i64 * (N_H * D)
        stride_m_nh = BH_i64 * N_H
        stride_mat = tl.cast(D, tl.int64) * D
        buf_s_base = bh * tl.cast(Bc, tl.int64) * stride_mat
        buf_r_base = bh * tl.cast(Bc * N_H, tl.int64) * D
        inv_D = 1.0 / D

        for b_rev in range(n_blocks):
            bi = n_blocks - 1 - b_rev
            s = bi * Bc
            blen = tl.minimum(Bc, M_len - s)

            st_off = (tl.cast(bi, tl.int64) * BH_i64 + bh) * stride_mat + mat_offs
            if IS_POW2:
                S = tl.load(S_starts_ptr + st_off).to(tl.float32)
            else:
                S = tl.load(S_starts_ptr + st_off, mask=m2, other=0.0).to(tl.float32)

            # Single forward replay inside block `bi`: save ONLY `S_pre` and 1D residual `r_j`.
            for off in range(Bc):
                if off < blen:
                    m_i64 = tl.cast(s + off, tl.int64)
                    s_slot = buf_s_base + tl.cast(off, tl.int64) * stride_mat + mat_offs
                    if IS_POW2:
                        tl.store(S_pre_buf_ptr + s_slot, S)
                    else:
                        tl.store(S_pre_buf_ptr + s_slot, S, mask=m2)

                    vec_off = m_i64 * stride_m_d + bh * D + offs
                    if IS_POW2:
                        am = tl.load(a_ptr + vec_off).to(tl.float32)
                        S = S * am[None, :]
                    else:
                        am = tl.load(a_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                        S = (S * am[None, :]) * m2

                    r_step_base = buf_r_base + tl.cast(off * N_H, tl.int64) * D
                    for j in tl.static_range(N_H):
                        kv_off = m_i64 * stride_m_nhd + (bh * N_H + j) * D + offs
                        b_off = m_i64 * stride_m_nh + bh * N_H + j
                        if IS_POW2:
                            kj = tl.load(k_ptr + kv_off).to(tl.float32)
                            vj = tl.load(v_ptr + kv_off).to(tl.float32)
                        else:
                            kj = tl.load(k_ptr + kv_off, mask=m1, other=0.0).to(tl.float32)
                            vj = tl.load(v_ptr + kv_off, mask=m1, other=0.0).to(tl.float32)
                        bj = tl.load(b_ptr + b_off).to(tl.float32)

                        sv = tl.rsqrt(1.0 + tl.sum(vj * vj, axis=0) * inv_D)
                        p = tl.sum(S * kj[None, :], axis=1)
                        rj = vj * sv - p
                        if IS_POW2:
                            tl.store(R_buf_ptr + r_step_base + j * D + offs, rj)
                            S = S + (bj * rj)[:, None] * kj[None, :]
                        else:
                            tl.store(R_buf_ptr + r_step_base + j * D + offs, rj, mask=m1)
                            S = (S + (bj * rj)[:, None] * kj[None, :]) * m2

            # Reverse pass inside block `bi` (`S` starts at `S_after[blen - 1]`)
            for r_idx in range(Bc):
                off = Bc - 1 - r_idx
                if off < blen:
                    m_i64 = tl.cast(s + off, tl.int64)
                    vec_off = m_i64 * stride_m_d + bh * D + offs
                    if IS_POW2:
                        qm = tl.load(q_ptr + vec_off).to(tl.float32)
                        am = tl.load(a_ptr + vec_off).to(tl.float32)
                        gym = tl.load(grad_out_ptr + vec_off).to(tl.float32)
                    else:
                        qm = tl.load(q_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                        am = tl.load(a_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                        gym = tl.load(grad_out_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)

                    dqm = tl.sum(S * gym[:, None], axis=0)
                    if IS_POW2:
                        tl.store(dq_ptr + vec_off, dqm)
                        G = G + gym[:, None] * qm[None, :]
                    else:
                        tl.store(dq_ptr + vec_off, dqm, mask=m1)
                        G = (G + gym[:, None] * qm[None, :]) * m2

                    r_step_base = buf_r_base + tl.cast(off * N_H, tl.int64) * D
                    for j_rev in tl.static_range(N_H):
                        j = N_H - 1 - j_rev
                        kv_off = m_i64 * stride_m_nhd + (bh * N_H + j) * D + offs
                        b_off = m_i64 * stride_m_nh + bh * N_H + j
                        if IS_POW2:
                            kj = tl.load(k_ptr + kv_off).to(tl.float32)
                            vj = tl.load(v_ptr + kv_off).to(tl.float32)
                            rj = tl.load(R_buf_ptr + r_step_base + j * D + offs)
                        else:
                            kj = tl.load(k_ptr + kv_off, mask=m1, other=0.0).to(tl.float32)
                            vj = tl.load(v_ptr + kv_off, mask=m1, other=0.0).to(tl.float32)
                            rj = tl.load(R_buf_ptr + r_step_base + j * D + offs, mask=m1, other=0.0)
                        bj = tl.load(b_ptr + b_off).to(tl.float32)
                        sv = tl.rsqrt(1.0 + tl.sum(vj * vj, axis=0) * inv_D)

                        br = bj * rj
                        if IS_POW2:
                            S = S - br[:, None] * kj[None, :]
                        else:
                            S = (S - br[:, None] * kj[None, :]) * m2

                        gk = tl.sum(G * kj[None, :], axis=1)
                        dbj = tl.sum(gk * rj, axis=0)
                        g_r = bj * gk
                        dot_gv = tl.sum(g_r * vj, axis=0)
                        dvj = sv * g_r - (sv * sv * sv * inv_D * dot_gv) * vj
                        g_p = -g_r
                        dkj = tl.sum(G * br[:, None], axis=0) + tl.sum(S * g_p[:, None], axis=0)
                        if IS_POW2:
                            G = G + g_p[:, None] * kj[None, :]
                            tl.store(dk_ptr + kv_off, dkj)
                            tl.store(dv_ptr + kv_off, dvj)
                        else:
                            G = (G + g_p[:, None] * kj[None, :]) * m2
                            tl.store(dk_ptr + kv_off, dkj, mask=m1)
                            tl.store(dv_ptr + kv_off, dvj, mask=m1)
                        tl.store(db_ptr + b_off, dbj)

                    s_slot = buf_s_base + tl.cast(off, tl.int64) * stride_mat + mat_offs
                    if IS_POW2:
                        S_pre = tl.load(S_pre_buf_ptr + s_slot).to(tl.float32)
                    else:
                        S_pre = tl.load(S_pre_buf_ptr + s_slot, mask=m2, other=0.0).to(tl.float32)
                    dam = tl.sum(G * S_pre, axis=0)
                    if IS_POW2:
                        tl.store(da_ptr + vec_off, dam)
                        G = G * am[None, :]
                    else:
                        tl.store(da_ptr + vec_off, dam, mask=m1)
                        G = (G * am[None, :]) * m2
                    S = S_pre


class _TritonDPMatrixScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_m: torch.Tensor,
        k_m: torch.Tensor,
        v_m: torch.Tensor,
        b_m: torch.Tensor,
        a_m: torch.Tensor,
        Bc: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ensure_triton_cuda_env()
        with torch.amp.autocast(q_m.device.type, enabled=False):
            M_len, BH, D = q_m.shape
            N_H = k_m.shape[2]
            q_f = q_m.float().contiguous()
            k_f = k_m.float().contiguous()
            v_f = v_m.float().contiguous()
            b_f = b_m.float().contiguous()
            a_f = a_m.float().contiguous()

            Bc_i = int(Bc)
            n_blocks = max(1, (M_len + Bc_i - 1) // Bc_i)
            BLOCK_D = triton.next_power_of_2(D)
            num_warps = 1 if BLOCK_D <= 32 else 4
            is_pow2 = D == BLOCK_D

            out = torch.empty((M_len, BH, D), device=q_m.device, dtype=torch.float32)
            u_m = torch.empty((M_len, BH), device=q_m.device, dtype=torch.float32)
            S_starts = torch.empty((n_blocks, BH, D, D), device=q_m.device, dtype=torch.float32)
            dummy_hist = S_starts

            _dp_fwd_triton_kernel[(BH,)](
                q_f,
                k_f,
                v_f,
                b_f,
                a_f,
                out,
                u_m,
                S_starts,
                dummy_hist,
                M_len,
                n_blocks,
                BH,
                D=D,
                BLOCK_D=BLOCK_D,
                N_H=N_H,
                Bc=Bc_i,
                STORE_HIST=False,
                IS_POW2=is_pow2,
                num_warps=num_warps,
            )

        ctx.save_for_backward(q_f, k_f, v_f, b_f, a_f, S_starts)
        ctx.Bc = Bc_i
        ctx.N_H = N_H
        ctx.mark_non_differentiable(u_m)
        return out, u_m

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_u: torch.Tensor | None):
        del grad_u
        q_f, k_f, v_f, b_f, a_f, S_starts = ctx.saved_tensors
        Bc_i = int(ctx.Bc)
        N_H = int(ctx.N_H)
        M_len, BH, D = q_f.shape
        n_blocks = S_starts.size(0)
        BLOCK_D = triton.next_power_of_2(D)
        num_warps = 1 if BLOCK_D <= 32 else 4
        is_pow2 = D == BLOCK_D

        with torch.amp.autocast(q_f.device.type, enabled=False):
            go_f = grad_out.reshape(M_len, BH, D).float().contiguous()
            S_pre_buf = torch.empty(
                (BH, Bc_i, D, D), device=q_f.device, dtype=torch.float32
            )
            R_buf = torch.empty(
                (BH, Bc_i, N_H, D), device=q_f.device, dtype=torch.float32
            )
            dq = torch.empty_like(q_f)
            dk = torch.empty_like(k_f)
            dv = torch.empty_like(v_f)
            db = torch.empty_like(b_f)
            da = torch.empty_like(a_f)

            _dp_bwd_triton_kernel[(BH,)](
                q_f,
                k_f,
                v_f,
                b_f,
                a_f,
                S_starts,
                go_f,
                S_pre_buf,
                R_buf,
                dq,
                dk,
                dv,
                db,
                da,
                M_len,
                n_blocks,
                BH,
                D=D,
                BLOCK_D=BLOCK_D,
                N_H=N_H,
                Bc=Bc_i,
                IS_POW2=is_pow2,
                num_warps=num_warps,
            )

        return dq, dk, dv, db, da, None


_HAS_DP_CUSTOM_OP = False

if _HAS_TRITON and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("calcite_v7::dp_scan_fwd", mutates_args=())
    def _dp_scan_fwd_op(
        q_m: torch.Tensor,
        k_m: torch.Tensor,
        v_m: torch.Tensor,
        b_m: torch.Tensor,
        a_m: torch.Tensor,
        Bc: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _ensure_triton_cuda_env()
        M_len, BH, D = q_m.shape
        N_H = k_m.shape[2]
        q_f = q_m.float().contiguous()
        k_f = k_m.float().contiguous()
        v_f = v_m.float().contiguous()
        b_f = b_m.float().contiguous()
        a_f = a_m.float().contiguous()

        Bc_i = int(Bc)
        n_blocks = max(1, (M_len + Bc_i - 1) // Bc_i)
        BLOCK_D = triton.next_power_of_2(D)
        num_warps = 1 if BLOCK_D <= 32 else 4
        is_pow2 = D == BLOCK_D

        out = torch.empty((M_len, BH, D), device=q_m.device, dtype=torch.float32)
        u_m = torch.empty((M_len, BH), device=q_m.device, dtype=torch.float32)
        S_starts = torch.empty((n_blocks, BH, D, D), device=q_m.device, dtype=torch.float32)

        _dp_fwd_triton_kernel[(BH,)](
            q_f,
            k_f,
            v_f,
            b_f,
            a_f,
            out,
            u_m,
            S_starts,
            S_starts,
            M_len,
            n_blocks,
            BH,
            D=D,
            BLOCK_D=BLOCK_D,
            N_H=N_H,
            Bc=Bc_i,
            STORE_HIST=False,
            IS_POW2=is_pow2,
            num_warps=num_warps,
        )
        return out, u_m, S_starts

    @_dp_scan_fwd_op.register_fake
    def _(
        q_m: torch.Tensor,
        k_m: torch.Tensor,
        v_m: torch.Tensor,
        b_m: torch.Tensor,
        a_m: torch.Tensor,
        Bc: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del k_m, v_m, b_m, a_m
        M_len, BH, D = q_m.shape
        n_blocks = (M_len + Bc - 1) // Bc
        return (
            torch.empty((M_len, BH, D), device=q_m.device, dtype=torch.float32),
            torch.empty((M_len, BH), device=q_m.device, dtype=torch.float32),
            torch.empty((n_blocks, BH, D, D), device=q_m.device, dtype=torch.float32),
        )

    @torch.library.custom_op("calcite_v7::dp_scan_bwd", mutates_args=())
    def _dp_scan_bwd_op(
        q_m: torch.Tensor,
        k_m: torch.Tensor,
        v_m: torch.Tensor,
        b_m: torch.Tensor,
        a_m: torch.Tensor,
        S_starts: torch.Tensor,
        grad_out: torch.Tensor,
        Bc: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        M_len, BH, D = q_m.shape
        N_H = k_m.shape[2]
        n_blocks = S_starts.size(0)
        Bc_i = int(Bc)
        BLOCK_D = triton.next_power_of_2(D)
        num_warps = 1 if BLOCK_D <= 32 else 4
        is_pow2 = D == BLOCK_D

        q_f = q_m.float().contiguous()
        k_f = k_m.float().contiguous()
        v_f = v_m.float().contiguous()
        b_f = b_m.float().contiguous()
        a_f = a_m.float().contiguous()
        go_f = grad_out.reshape(M_len, BH, D).float().contiguous()

        S_pre_buf = torch.empty(
            (BH, Bc_i, D, D), device=q_f.device, dtype=torch.float32
        )
        R_buf = torch.empty(
            (BH, Bc_i, N_H, D), device=q_f.device, dtype=torch.float32
        )
        dq = torch.empty_like(q_f)
        dk = torch.empty_like(k_f)
        dv = torch.empty_like(v_f)
        db = torch.empty_like(b_f)
        da = torch.empty_like(a_f)

        _dp_bwd_triton_kernel[(BH,)](
            q_f,
            k_f,
            v_f,
            b_f,
            a_f,
            S_starts,
            go_f,
            S_pre_buf,
            R_buf,
            dq,
            dk,
            dv,
            db,
            da,
            M_len,
            n_blocks,
            BH,
            D=D,
            BLOCK_D=BLOCK_D,
            N_H=N_H,
            Bc=Bc_i,
            IS_POW2=is_pow2,
            num_warps=num_warps,
        )
        return dq, dk, dv, db, da

    @_dp_scan_bwd_op.register_fake
    def _(
        q_m: torch.Tensor,
        k_m: torch.Tensor,
        v_m: torch.Tensor,
        b_m: torch.Tensor,
        a_m: torch.Tensor,
        S_starts: torch.Tensor,
        grad_out: torch.Tensor,
        Bc: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del S_starts, grad_out, Bc
        return (
            torch.empty(q_m.shape, device=q_m.device, dtype=torch.float32),
            torch.empty(k_m.shape, device=k_m.device, dtype=torch.float32),
            torch.empty(v_m.shape, device=v_m.device, dtype=torch.float32),
            torch.empty(b_m.shape, device=b_m.device, dtype=torch.float32),
            torch.empty(a_m.shape, device=a_m.device, dtype=torch.float32),
        )

    def _setup_dp_scan_ctx(ctx, inputs, output) -> None:
        q_m, k_m, v_m, b_m, a_m, Bc = inputs
        _out, _u_m, S_starts = output
        ctx.save_for_backward(q_m, k_m, v_m, b_m, a_m, S_starts)
        ctx.Bc = Bc

    def _dp_scan_bwd_bridge(ctx, grad_out, grad_u, grad_S):
        del grad_u, grad_S
        q_m, k_m, v_m, b_m, a_m, S_starts = ctx.saved_tensors
        dq, dk, dv, db, da = _dp_scan_bwd_op(
            q_m, k_m, v_m, b_m, a_m, S_starts, grad_out, ctx.Bc
        )
        return dq, dk, dv, db, da, None

    _dp_scan_fwd_op.register_autograd(_dp_scan_bwd_bridge, setup_context=_setup_dp_scan_ctx)
    _HAS_DP_CUSTOM_OP = True


def dp_matrix_scan_triton(
    q_m: torch.Tensor,
    k_m: torch.Tensor,
    v_m: torch.Tensor,
    b_m: torch.Tensor,
    a_m: torch.Tensor,
    Bc: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    bc_i = int(Bc)
    # With 6x smaller `S_pre_buf` (`(BH, Bc, D, D)`), `Bc=8` fits hot in L2 while halving `S_starts` VRAM.
    bc_eff = bc_i
    if _HAS_DP_CUSTOM_OP:
        out, u_m, _ = _dp_scan_fwd_op(q_m, k_m, v_m, b_m, a_m, bc_eff)
        return out, u_m
    return _TritonDPMatrixScanFn.apply(q_m, k_m, v_m, b_m, a_m, bc_eff)


class _TritonDPMatrixScanWithHistFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_m: torch.Tensor,
        k_m: torch.Tensor,
        v_m: torch.Tensor,
        b_m: torch.Tensor,
        a_m: torch.Tensor,
        Bc: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _ensure_triton_cuda_env()
        with torch.amp.autocast(q_m.device.type, enabled=False):
            M_len, BH, D = q_m.shape
            N_H = k_m.shape[2]
            q_f = q_m.float().contiguous()
            k_f = k_m.float().contiguous()
            v_f = v_m.float().contiguous()
            b_f = b_m.float().contiguous()
            a_f = a_m.float().contiguous()

            Bc_i = int(Bc)
            n_blocks = max(1, (M_len + Bc_i - 1) // Bc_i)
            BLOCK_D = triton.next_power_of_2(D)
            num_warps = 1 if BLOCK_D <= 32 else 4
            is_pow2 = D == BLOCK_D

            out = torch.empty((M_len, BH, D), device=q_m.device, dtype=torch.float32)
            u_m = torch.empty((M_len, BH), device=q_m.device, dtype=torch.float32)
            S_starts = torch.empty((n_blocks, BH, D, D), device=q_m.device, dtype=torch.float32)
            S_hist = torch.empty((M_len, BH, D, D), device=q_m.device, dtype=torch.float32)

            _dp_fwd_triton_kernel[(BH,)](
                q_f,
                k_f,
                v_f,
                b_f,
                a_f,
                out,
                u_m,
                S_starts,
                S_hist,
                M_len,
                n_blocks,
                BH,
                D=D,
                BLOCK_D=BLOCK_D,
                N_H=N_H,
                Bc=Bc_i,
                STORE_HIST=True,
                IS_POW2=is_pow2,
                num_warps=num_warps,
            )

        ctx.save_for_backward(q_f, k_f, v_f, b_f, a_f, S_starts)
        ctx.Bc = Bc_i
        ctx.N_H = N_H
        ctx.mark_non_differentiable(u_m, S_hist)
        return out, u_m, S_hist

    @staticmethod
    def backward(
        ctx,
        grad_out: torch.Tensor,
        grad_u: torch.Tensor | None,
        grad_s_hist: torch.Tensor | None,
    ):
        del grad_s_hist
        return _TritonDPMatrixScanFn.backward(ctx, grad_out, grad_u)


def dp_matrix_scan_triton_with_hist(
    q_m: torch.Tensor,
    k_m: torch.Tensor,
    v_m: torch.Tensor,
    b_m: torch.Tensor,
    a_m: torch.Tensor,
    Bc: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _TritonDPMatrixScanWithHistFn.apply(q_m, k_m, v_m, b_m, a_m, int(Bc))


@torch.no_grad()
def dp_step_raw_triton(
    S_mat: torch.Tensor,
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_t: torch.Tensor,
    b_raw: torch.Tensor,
    a_raw: torch.Tensor,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused single-step DeltaProduct kernel accepting RAW projection outputs `(1, H*D)`,
    `(1, H*N_H*D)`, `(1, H*N_H*D)`, `(1, H*N_H)`, `(1, H*D)`.
    Returns `(read_t (1, H*D) in out_dtype, u_t (H,) in float32)`.
    """
    _ensure_triton_cuda_env()
    BH = int(S_mat.size(0))
    D = int(S_mat.size(1))
    N_H = int(b_raw.numel() // max(1, BH))
    out = torch.empty((1, BH * D), device=S_mat.device, dtype=out_dtype)
    u_out = torch.empty((BH,), device=S_mat.device, dtype=torch.float32)
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 1 if (BLOCK_D <= 32 and BH >= 32) else (4 if BLOCK_D <= 32 else 8)
    _dp_step_raw_triton_kernel[(BH,)](
        S_mat,
        q_raw,
        k_raw,
        v_t,
        b_raw,
        a_raw,
        out,
        u_out,
        BH,
        D=D,
        BLOCK_D=BLOCK_D,
        N_H=N_H,
        IS_POW2=(D == BLOCK_D),
        num_warps=num_warps,
    )
    return out, u_out


@torch.no_grad()
def dp_step_triton(
    S_mat: torch.Tensor,
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    b_t: torch.Tensor,
    a_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Single-step register-resident in-place DeltaProduct Triton kernel (`step()`, CUDA-Graph safe).
    Mutates `S_mat` `(BH, D, D)` fp32 in-place and returns `(out_t (BH, D), u_t (BH,))`.
    """
    _ensure_triton_cuda_env()
    BH, D = int(q_t.size(0)), int(q_t.size(1))
    N_H = int(k_t.size(1))
    q_f = q_t.float().contiguous()
    k_f = k_t.float().contiguous()
    v_f = v_t.float().contiguous()
    b_f = b_t.float().contiguous()
    a_f = a_t.float().contiguous()
    out = torch.empty((BH, D), device=S_mat.device, dtype=torch.float32)
    u_out = torch.empty((BH,), device=S_mat.device, dtype=torch.float32)
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 1 if (BLOCK_D <= 32 and BH >= 32) else (4 if BLOCK_D <= 32 else 8)
    is_pow2 = D == BLOCK_D

    _dp_infer_scan_triton_kernel[(BH,)](
        S_mat,
        q_f,
        k_f,
        v_f,
        b_f,
        a_f,
        out,
        u_out,
        out,
        1,
        BH,
        D=D,
        BLOCK_D=BLOCK_D,
        N_H=N_H,
        SINGLE_STEP=True,
        STORE_HIST=False,
        IS_POW2=is_pow2,
        num_warps=num_warps,
    )
    return out, u_out


@torch.no_grad()
def dp_prefill_scan_triton(
    S_mat: torch.Tensor,
    q_m: torch.Tensor,
    k_m: torch.Tensor,
    v_m: torch.Tensor,
    b_m: torch.Tensor,
    a_m: torch.Tensor,
    *,
    need_s_hist: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Vectorized prefill register-resident in-place DeltaProduct Triton kernel.
    Mutates `S_mat` `(BH, D, D)` fp32 in-place and returns `(out_m, u_m, s_hist_m | None)`.
    """
    _ensure_triton_cuda_env()
    M_len, BH, D = int(q_m.size(0)), int(q_m.size(1)), int(q_m.size(2))
    N_H = int(k_m.size(2))
    q_f = q_m.float().contiguous()
    k_f = k_m.float().contiguous()
    v_f = v_m.float().contiguous()
    b_f = b_m.float().contiguous()
    a_f = a_m.float().contiguous()
    out = torch.empty((M_len, BH, D), device=S_mat.device, dtype=torch.float32)
    u_m = torch.empty((M_len, BH), device=S_mat.device, dtype=torch.float32)
    s_hist = (
        torch.empty((M_len, BH, D, D), device=S_mat.device, dtype=torch.float32)
        if need_s_hist
        else None
    )
    if M_len == 0:
        return out, u_m, s_hist
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 1 if (BLOCK_D <= 32 and BH >= 32) else (4 if BLOCK_D <= 32 else 8)
    is_pow2 = D == BLOCK_D

    _dp_infer_scan_triton_kernel[(BH,)](
        S_mat,
        q_f,
        k_f,
        v_f,
        b_f,
        a_f,
        out,
        u_m,
        s_hist if s_hist is not None else out,
        M_len,
        BH,
        D=D,
        BLOCK_D=BLOCK_D,
        N_H=N_H,
        SINGLE_STEP=False,
        STORE_HIST=bool(need_s_hist),
        IS_POW2=is_pow2,
        num_warps=num_warps,
    )
    return out, u_m, s_hist
