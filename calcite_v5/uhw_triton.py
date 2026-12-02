"""
Fused Register-Resident Triton Kernels for `UnifiedHouseholderWoodburyLayer` (`calcite_v5/uhw_triton.py`).

Holds `(BLOCK_D, BLOCK_D)` fp32 matrix states `P_t` and `M_t` (and adjoint `G_t`)
inside GPU registers across chunks `t = 0 .. M_len - 1`, implementing:
- Bounded blended Kalman dual write keys (`0.5 * k + 0.5 * k_rls`)
- Residual-coupled contractive Householder-Delta update (`r = max(1 - b, 0)`) with
  unit-scale value & delta normalization (`inv_D = 1 / D`) and live STE write-key grad
- Exact chunk-checkpointed backward scan.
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


def is_uhw_triton_available(device: torch.device, head_dim: int) -> bool:
    return bool(_HAS_TRITON and device.type == "cuda" and 1 <= int(head_dim) <= 64)


if _HAS_TRITON:

    @triton.jit
    def _uhw_p_dual_triton_kernel(
        q_ptr,
        k_ptr,
        w_ptr,
        a_ptr,
        u_q_ptr,
        u_k_ptr,
        kd_ptr,
        M_len,
        BH,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        inv_lam,
        lam_reg,
        USE_KALMAN: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        m1 = offs < D
        m2 = m1[:, None] & m1[None, :]
        diag_mask = (offs[:, None] == offs[None, :]) & m2

        P = tl.where(diag_mask, inv_lam, 0.0).to(tl.float32)
        stride_m = tl.cast(BH, tl.int64) * D
        inv_D = 1.0 / D

        for m in range(M_len):
            m_i64 = tl.cast(m, tl.int64)
            vec_off = m_i64 * stride_m + bh * D + offs
            qm = tl.load(q_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
            km = tl.load(k_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
            wm = tl.load(w_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
            am = tl.load(a_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)

            pq = tl.sum(P * qm[None, :], axis=1)
            dot_qp = tl.sum(qm * pq, axis=0)
            uq_val = tl.minimum(tl.maximum(lam_reg * dot_qp, 0.0), 1.5)

            pk = tl.sum(P * km[None, :], axis=1)
            quad_w = tl.sum(km * pk, axis=0)
            uk_val = tl.minimum(tl.maximum(lam_reg * quad_w, 0.0), 1.5)

            scal_off = m_i64 * tl.cast(BH, tl.int64) + bh
            tl.store(u_q_ptr + scal_off, uq_val)
            tl.store(u_k_ptr + scal_off, uk_val)

            if USE_KALMAN:
                norm_pk = tl.sqrt(tl.sum(pk * pk, axis=0) + 1e-8)
                denom_w = tl.maximum(quad_w, 0.65 * norm_pk) + 1e-5
                k_rls = (pk / denom_w) * m1
                kd = (0.5 * km + 0.5 * k_rls) * m1
            else:
                kd = km
            tl.store(kd_ptr + vec_off, kd, mask=m1)

            w_bar = tl.sum(wm, axis=0) * inv_D
            s_g = 1.0 / (1.0 + tl.exp(-14.0 * (w_bar - 0.35)))
            nu = 0.90 * s_g * s_g

            quad = tl.maximum(quad_w, 1e-5)
            s_den = 1.0 + nu * quad
            P_mid = P - (nu / s_den) * (pk[:, None] * pk[None, :])

            a_bar = tl.sum(am, axis=0) * inv_D
            rho = tl.minimum(tl.maximum((1.0 - a_bar) * 0.05, 0.0), 0.02)
            P = (1.0 - rho) * P_mid + tl.where(diag_mask, rho * inv_lam, 0.0)
            P = 0.5 * (P + tl.trans(P)) * m2

    @triton.jit
    def _uhw_m_fwd_triton_kernel(
        q_ptr,
        k_ptr,
        kd_ptr,
        v_ptr,
        b_ptr,
        w_ptr,
        a_ptr,
        out_ptr,
        M_starts_ptr,
        M_len,
        n_blocks,
        BH,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        Bc: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        m1 = offs < D
        m2 = m1[:, None] & m1[None, :]
        mat_offs = offs[:, None] * D + offs[None, :]

        M = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)
        stride_m = tl.cast(BH, tl.int64) * D
        stride_mat = tl.cast(D, tl.int64) * D
        inv_D = 1.0 / D

        for bi in range(n_blocks):
            st_off = (tl.cast(bi, tl.int64) * tl.cast(BH, tl.int64) + bh) * stride_mat + mat_offs
            tl.store(M_starts_ptr + st_off, M, mask=m2)
            s = bi * Bc
            for off in range(Bc):
                m = s + off
                if m < M_len:
                    m_i64 = tl.cast(m, tl.int64)
                    vec_off = m_i64 * stride_m + bh * D + offs
                    qm = tl.load(q_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    km = tl.load(k_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    kdm = tl.load(kd_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    vm = tl.load(v_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    bm = tl.load(b_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    wm = tl.load(w_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    am = tl.load(a_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)

                    y = tl.sum(M * qm[None, :], axis=1)
                    tl.store(out_ptr + vec_off, y, mask=m1)

                    sv = tl.rsqrt(1.0 + tl.sum(vm * vm, axis=0) * inv_D)
                    v_eff = vm * sv
                    M_dec = M * am[None, :]
                    p = tl.sum(M_dec * km[None, :], axis=1)
                    r = tl.maximum(1.0 - bm, 0.0)
                    delta = wm * (v_eff - r * p)
                    sd = tl.rsqrt(1.0 + tl.sum(delta * delta, axis=0) * inv_D)
                    Delta = delta * sd
                    M = (
                        M_dec
                        - (bm * p)[:, None] * km[None, :]
                        + Delta[:, None] * kdm[None, :]
                    ) * m2

    @triton.jit
    def _uhw_m_bwd_triton_kernel(
        q_ptr,
        k_ptr,
        kd_ptr,
        v_ptr,
        b_ptr,
        w_ptr,
        a_ptr,
        M_starts_ptr,
        grad_out_ptr,
        M_blk_buf_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        db_ptr,
        dw_ptr,
        da_ptr,
        M_len,
        n_blocks,
        BH,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        Bc: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        m1 = offs < D
        m2 = m1[:, None] & m1[None, :]
        mat_offs = offs[:, None] * D + offs[None, :]

        G = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)
        stride_m = tl.cast(BH, tl.int64) * D
        stride_mat = tl.cast(D, tl.int64) * D
        inv_D = 1.0 / D
        buf_bh_base = bh * tl.cast(Bc, tl.int64) * stride_mat

        for b_rev in range(n_blocks):
            bi = n_blocks - 1 - b_rev
            s = bi * Bc
            blen = tl.minimum(Bc, M_len - s)

            st_off = (tl.cast(bi, tl.int64) * tl.cast(BH, tl.int64) + bh) * stride_mat + mat_offs
            M = tl.load(M_starts_ptr + st_off, mask=m2, other=0.0).to(tl.float32)

            for off in range(Bc):
                if off < blen:
                    m = s + off
                    m_i64 = tl.cast(m, tl.int64)
                    vec_off = m_i64 * stride_m + bh * D + offs
                    buf_off = buf_bh_base + tl.cast(off, tl.int64) * stride_mat + mat_offs
                    tl.store(M_blk_buf_ptr + buf_off, M, mask=m2)

                    km = tl.load(k_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    kdm = tl.load(kd_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    vm = tl.load(v_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    bm = tl.load(b_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    wm = tl.load(w_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    am = tl.load(a_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)

                    sv = tl.rsqrt(1.0 + tl.sum(vm * vm, axis=0) * inv_D)
                    v_eff = vm * sv
                    M_dec = M * am[None, :]
                    p = tl.sum(M_dec * km[None, :], axis=1)
                    r = tl.maximum(1.0 - bm, 0.0)
                    delta = wm * (v_eff - r * p)
                    sd = tl.rsqrt(1.0 + tl.sum(delta * delta, axis=0) * inv_D)
                    Delta = delta * sd
                    M = (
                        M_dec
                        - (bm * p)[:, None] * km[None, :]
                        + Delta[:, None] * kdm[None, :]
                    ) * m2

            for r_idx in range(Bc):
                off = Bc - 1 - r_idx
                if off < blen:
                    m = s + off
                    m_i64 = tl.cast(m, tl.int64)
                    vec_off = m_i64 * stride_m + bh * D + offs
                    buf_off = buf_bh_base + tl.cast(off, tl.int64) * stride_mat + mat_offs

                    M_prev = tl.load(M_blk_buf_ptr + buf_off, mask=m2, other=0.0).to(tl.float32)
                    qm = tl.load(q_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    km = tl.load(k_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    kdm = tl.load(kd_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    vm = tl.load(v_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    bm = tl.load(b_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    wm = tl.load(w_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    am = tl.load(a_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)
                    gym = tl.load(grad_out_ptr + vec_off, mask=m1, other=0.0).to(tl.float32)

                    sv = tl.rsqrt(1.0 + tl.sum(vm * vm, axis=0) * inv_D)
                    v_eff = vm * sv
                    M_dec = M_prev * am[None, :]
                    p = tl.sum(M_dec * km[None, :], axis=1)
                    r = tl.maximum(1.0 - bm, 0.0)
                    delta = wm * (v_eff - r * p)
                    sd = tl.rsqrt(1.0 + tl.sum(delta * delta, axis=0) * inv_D)
                    Delta = delta * sd

                    u_er = tl.sum(G * km[None, :], axis=1)
                    u_wr = tl.sum(G * kdm[None, :], axis=1)
                    dot_ud = tl.sum(u_wr * delta, axis=0)
                    g_delta = sd * u_wr - (sd * sd * sd * inv_D * dot_ud) * delta

                    dwm = g_delta * (v_eff - r * p)
                    gv_eff = g_delta * wm
                    dot_gv = tl.sum(gv_eff * vm, axis=0)
                    dvm = sv * gv_eff - (sv * sv * sv * inv_D * dot_gv) * vm

                    mask_keep = bm < 1.0
                    dbm = -p * u_er + tl.where(mask_keep, g_delta * wm * p, 0.0)
                    gp = -bm * u_er - g_delta * wm * r

                    dkm = tl.sum(G * (Delta - bm * p)[:, None], axis=0) + tl.sum(
                        M_dec * gp[:, None], axis=0
                    )
                    G_dec = G + gp[:, None] * km[None, :]
                    dam = tl.sum(G_dec * M_prev, axis=0)
                    dqm = tl.sum(M_prev * gym[:, None], axis=0)
                    G = (G_dec * am[None, :] + gym[:, None] * qm[None, :]) * m2

                    tl.store(dq_ptr + vec_off, dqm, mask=m1)
                    tl.store(dk_ptr + vec_off, dkm, mask=m1)
                    tl.store(dv_ptr + vec_off, dvm, mask=m1)
                    tl.store(db_ptr + vec_off, dbm, mask=m1)
                    tl.store(dw_ptr + vec_off, dwm, mask=m1)
                    tl.store(da_ptr + vec_off, dam, mask=m1)


class _TritonUHWMatrixScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_m: torch.Tensor,
        k_m: torch.Tensor,
        kd_m: torch.Tensor,
        v_m: torch.Tensor,
        b_m: torch.Tensor,
        w_m: torch.Tensor,
        a_m: torch.Tensor,
        Bc: int,
    ) -> torch.Tensor:
        _ensure_triton_cuda_env()
        with torch.amp.autocast(q_m.device.type, enabled=False):
            M_len, BH, D = q_m.shape[0], q_m.shape[1], q_m.shape[2]
            q_f = q_m.reshape(M_len, BH, D).float().contiguous()
            k_f = k_m.reshape(M_len, BH, D).float().contiguous()
            kd_f = kd_m.reshape(M_len, BH, D).float().contiguous()
            v_f = v_m.reshape(M_len, BH, D).float().contiguous()
            b_f = b_m.reshape(M_len, BH, D).float().contiguous()
            w_f = w_m.reshape(M_len, BH, D).float().contiguous()
            a_f = a_m.reshape(M_len, BH, D).float().contiguous()

            Bc_i = int(Bc)
            n_blocks = max(1, (M_len + Bc_i - 1) // Bc_i)
            BLOCK_D = triton.next_power_of_2(D)
            num_warps = 4 if BLOCK_D <= 32 else 8

            out = torch.empty((M_len, BH, D), device=q_m.device, dtype=torch.float32)
            M_starts = torch.empty((n_blocks, BH, D, D), device=q_m.device, dtype=torch.float32)

            _uhw_m_fwd_triton_kernel[(BH,)](
                q_f,
                k_f,
                kd_f,
                v_f,
                b_f,
                w_f,
                a_f,
                out,
                M_starts,
                M_len,
                n_blocks,
                BH,
                D=D,
                BLOCK_D=BLOCK_D,
                Bc=Bc_i,
                num_warps=num_warps,
            )

        ctx.save_for_backward(q_f, k_f, kd_f, v_f, b_f, w_f, a_f, M_starts)
        ctx.Bc = Bc_i
        ctx.q_was_4d = (q_m.ndim == 4)
        ctx.a_was_row = (a_m.ndim == 4 and a_m.shape[2] == 1)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_f, k_f, kd_f, v_f, b_f, w_f, a_f, M_starts = ctx.saved_tensors
        Bc_i = int(ctx.Bc)
        M_len, BH, D = q_f.shape
        n_blocks = M_starts.size(0)
        BLOCK_D = triton.next_power_of_2(D)
        num_warps = 4 if BLOCK_D <= 32 else 8

        with torch.amp.autocast(q_f.device.type, enabled=False):
            go_f = grad_out.reshape(M_len, BH, D).float().contiguous()
            M_blk_buf = torch.empty((BH, Bc_i, D, D), device=q_f.device, dtype=torch.float32)
            dq = torch.empty_like(q_f)
            dk = torch.empty_like(k_f)
            dv = torch.empty_like(v_f)
            db = torch.empty_like(b_f)
            dw = torch.empty_like(w_f)
            da = torch.empty_like(a_f)

            _uhw_m_bwd_triton_kernel[(BH,)](
                q_f,
                k_f,
                kd_f,
                v_f,
                b_f,
                w_f,
                a_f,
                M_starts,
                go_f,
                M_blk_buf,
                dq,
                dk,
                dv,
                db,
                dw,
                da,
                M_len,
                n_blocks,
                BH,
                D=D,
                BLOCK_D=BLOCK_D,
                Bc=Bc_i,
                num_warps=num_warps,
            )

            if ctx.q_was_4d:
                dq = dq.unsqueeze(-1)
                dk = dk.unsqueeze(-1)
                dv = dv.unsqueeze(-1)
                db = db.unsqueeze(-1)
                dw = dw.unsqueeze(-1)
                da = da.unsqueeze(2) if ctx.a_was_row else da.unsqueeze(-1)

        return dq, dk, None, dv, db, dw, da, None


@torch.no_grad()
def uhw_p_dual_triton(
    q_m: torch.Tensor,
    k_m: torch.Tensor,
    w_m: torch.Tensor,
    a_m: torch.Tensor,
    inv_lam: float,
    use_kalman: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ensure_triton_cuda_env()
    M_len, BH, D = q_m.shape[0], q_m.shape[1], q_m.shape[2]
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 4 if BLOCK_D <= 32 else 8

    with torch.amp.autocast(q_m.device.type, enabled=False):
        q_f = q_m.detach().reshape(M_len, BH, D).float().contiguous()
        k_f = k_m.detach().reshape(M_len, BH, D).float().contiguous()
        w_f = w_m.detach().reshape(M_len, BH, D).float().contiguous()
        a_f = a_m.detach().reshape(M_len, BH, D).float().contiguous()

        u_q = torch.empty((M_len, BH), device=q_m.device, dtype=torch.float32)
        u_k = torch.empty((M_len, BH), device=q_m.device, dtype=torch.float32)
        kd_out = torch.empty((M_len, BH, D), device=q_m.device, dtype=torch.float32)

        _uhw_p_dual_triton_kernel[(BH,)](
            q_f,
            k_f,
            w_f,
            a_f,
            u_q,
            u_k,
            kd_out,
            M_len,
            BH,
            D=D,
            BLOCK_D=BLOCK_D,
            inv_lam=float(inv_lam),
            lam_reg=1.0 / float(inv_lam),
            USE_KALMAN=bool(use_kalman),
            num_warps=num_warps,
        )
        if q_m.ndim == 4:
            kd_out = kd_out.unsqueeze(-1)
        return u_q, u_k, kd_out


def uhw_matrix_scan_triton(
    q_m: torch.Tensor,
    k_m: torch.Tensor,
    kd_m: torch.Tensor,
    v_m: torch.Tensor,
    b_m: torch.Tensor,
    w_m: torch.Tensor,
    a_m: torch.Tensor,
    Bc: int = 16,
) -> torch.Tensor:
    return _TritonUHWMatrixScanFn.apply(q_m, k_m, kd_m, v_m, b_m, w_m, a_m, int(Bc))
