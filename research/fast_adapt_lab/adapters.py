"""
Zero-Backprop Fast Adaptation Modules & Honest Backprop/Canary Controls
atop frozen `Calcite 85M` (`research/fast_adapt_lab/adapters.py`).

Contenders:
  0. `Base_Frozen`             : unmodified Calcite 85M
  1. `Canary_NGram`            : pure surface byte n-gram cache (n in 12,8,6,4)
  2. `ZBP_kNN_LM`              : non-parametric cosine kNN-LM on frozen `h_norm` (O(N) diagnostic)
  3. `ZBP_Bohning_Ridge`       : O(1) closed-form Bohning-Newton linear head (1-pass & K-pass MM, 0 autograd)
                                 + optional Mahalanobis Familiarity Energy Gate (0 peeking at ValMD)
  4. `ZBP_RandomFeat_Newton`   : O(1) nonlinear GELU random-feature closed-form Bohning-Newton (0 autograd)
                                 + optional Mahalanobis Familiarity Energy Gate
  5. `ZBP_SparseDelta_Mem`     : O(1) streaming Kanerva Top-K sparse-key Delta-rule fast weights (0 inversion, 0 autograd)
  6. `BP_Head_AdamW`           : real PyTorch AdamW backprop on exact same `769 x 259` head (1 ep & 5 ep)
  7. `BP_LoRA_FullBackbone`    : real PyTorch AdamW rank-16 LoRA across ALL 8 PureDP + SwiGLU layers + head (1 ep & 5 ep)
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite.eval_utils import is_lut_model, peak_vram_mb
from calcite.primitives import PAD_ID, UTF8_VOCAB_SIZE


# ---------------------------------------------------------------------------
# Feature & Base-Logit Extractor (Bit-Exact Pre-Hook on `model.lm_head`)
# ---------------------------------------------------------------------------

class CalciteFeatureTap:
    """
    Non-invasive forward_pre_hook on `model.lm_head` capturing `h_norm = RMSNorm(h_byte)`
    while returning the exact unmodified `model(token_ids)` fused logits.
    Works identically on BF16 (`final.pt`) and packed 2-bit LUT checkpoints.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.use_amp = (not is_lut_model(model)) and torch.cuda.is_available()
        self._captured: torch.Tensor | None = None
        self._hook = model.lm_head.register_forward_pre_hook(self._pre_hook)

    def _pre_hook(self, module: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
        self._captured = inp[0]

    @torch.inference_mode()
    def forward_batch(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._captured = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
            logits = self.model(x)
        assert self._captured is not None, "lm_head pre-hook did not capture h_norm"
        return self._captured.detach(), logits.detach()

    @torch.inference_mode()
    def extract_windows(
        self,
        windows: np.ndarray,
        *,
        batch_size: int = 8,
        device: str = "cuda",
        store_cpu_fp16: bool = True,
    ) -> dict[str, Any]:
        """
        Extracts `(H, base_logits, Y)` for `(N, L+1)` windows in a single frozen pass.
        Returns CPU FP16 tensors (`H: (N_tok, d)`, `base_logits: (N_tok, V)`, `Y: (N_tok,)`)
        plus exact extraction time and peak VRAM.
        """
        self.model.eval()
        n_win = int(windows.shape[0])
        hs: list[torch.Tensor] = []
        lgs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for start in range(0, n_win, batch_size):
            blk = torch.from_numpy(windows[start : start + batch_size]).to(device=device, dtype=torch.long)
            xb = blk[:, :-1]
            yb = blk[:, 1:]
            h, lg = self.forward_batch(xb)
            if store_cpu_fp16:
                hs.append(h.reshape(-1, h.size(-1)).to(device="cpu", dtype=torch.float16))
                lgs.append(lg.reshape(-1, lg.size(-1)).to(device="cpu", dtype=torch.float16))
                ys.append(yb.reshape(-1).to(device="cpu", dtype=torch.int16))
            else:
                hs.append(h.reshape(-1, h.size(-1)))
                lgs.append(lg.reshape(-1, lg.size(-1)))
                ys.append(yb.reshape(-1))
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        vram = peak_vram_mb(device)
        return {
            "H": torch.cat(hs, dim=0),
            "logits": torch.cat(lgs, dim=0),
            "Y": torch.cat(ys, dim=0),
            "extract_s": float(elapsed),
            "extract_vram_mb": float(vram),
        }

    def close(self) -> None:
        self._hook.remove()


# ---------------------------------------------------------------------------
# Mahalanobis Familiarity Energy Gate (Zero-Backprop, Zero Peeking at ValMD)
# ---------------------------------------------------------------------------

class MahalanobisEnergyGate:
    """
    Zero-backprop out-of-distribution energy gate built strictly from the adapted domain's
    own feature statistics `(mu, Sigma)`:
      d_M^2(h) = (h - mu)^T (Sigma + reg*I)^{-1} (h - mu)
      g(h)     = sigmoid((tau - d_M^2(h)) / scale)

    Calibrated strictly from the adapted domain's own `d_M^2` quantiles (NEVER peeks at ValMD!).
    Low d_M^2 (familiar adapted domain) -> g -> 1; high d_M^2 (old/unseen domain) -> g -> 0.
    """

    def __init__(self, reg_frac: float = 0.05, q_center: float = 0.90, temp_mult: float = 0.25):
        self.reg_frac = float(reg_frac)
        self.q_center = float(q_center)
        self.temp_mult = float(temp_mult)
        self.mu: torch.Tensor | None = None       # (D,) float32
        self.L_cov: torch.Tensor | None = None    # (D, D) float32 Cholesky factor of Sigma + reg I
        self.tau: float = 0.0
        self.scale: float = 1.0

    @torch.inference_mode()
    def fit(self, H_cpu: torch.Tensor, *, device: str = "cuda", chunk: int = 16384) -> None:
        n, d = H_cpu.shape
        # Pass 1: mean & second moment in float64 for exact stability
        s1 = torch.zeros(d, device=device, dtype=torch.float64)
        s2 = torch.zeros((d, d), device=device, dtype=torch.float64)
        for i in range(0, n, chunk):
            hb = H_cpu[i : i + chunk].to(device=device, dtype=torch.float64)
            s1 += hb.sum(dim=0)
            s2 += hb.T @ hb
        mu = s1 / float(n)
        cov = s2 / float(n) - torch.outer(mu, mu)
        cov = 0.5 * (cov + cov.T)
        tr_mean = float(torch.trace(cov).item()) / float(d)
        reg = max(1e-4, self.reg_frac * tr_mean)
        cov_reg = cov + reg * torch.eye(d, device=device, dtype=torch.float64)
        L = torch.linalg.cholesky(cov_reg)
        self.mu = mu.float()
        self.L_cov = L.float()

        # Calibrate tau & scale strictly from adapted domain's own d_M^2 quantiles
        dists: list[torch.Tensor] = []
        for i in range(0, n, chunk):
            hb = H_cpu[i : i + chunk].to(device=device, dtype=torch.float32)
            dists.append(self.mahalanobis_sq(hb).cpu())
        all_d = torch.cat(dists, dim=0)
        q50 = float(torch.quantile(all_d, 0.50).item())
        q_hi = float(torch.quantile(all_d, self.q_center).item())
        iqr = max(1.0, float(torch.quantile(all_d, 0.75).item() - torch.quantile(all_d, 0.25).item()))
        self.tau = q_hi + 0.5 * iqr
        self.scale = max(1.0, self.temp_mult * max(iqr, q_hi - q50))

    @torch.inference_mode()
    def mahalanobis_sq(self, h: torch.Tensor) -> torch.Tensor:
        assert self.mu is not None and self.L_cov is not None
        diff = (h.float() - self.mu.to(h.device)).T  # (D, N)
        sol = torch.linalg.solve_triangular(self.L_cov.to(h.device), diff, upper=False)
        return sol.pow(2).sum(dim=0)  # (N,)

    @torch.inference_mode()
    def gate(self, h: torch.Tensor) -> torch.Tensor:
        d2 = self.mahalanobis_sq(h)
        return torch.sigmoid((self.tau - d2) / self.scale).unsqueeze(-1)  # (N, 1)


# ---------------------------------------------------------------------------
# Canary 1: Zero-Neural Variable-Order Byte N-Gram Cache
# ---------------------------------------------------------------------------

class CanaryNGramCache:
    """
    Pure surface byte suffix cache (`n in (12, 8, 6, 4)`), ZERO neural parameters.
    Interpolates empirical next-byte probability with frozen Calcite base probs.
    """

    def __init__(self, orders: tuple[int, ...] = (16, 12, 8, 6, 4)):
        self.orders = orders
        self.tables: dict[int, dict[bytes, dict[int, int]]] = {n: {} for n in orders}
        self.lam: float = 0.5
        self.smooth: float = 0.5
        self.fit_s: float = 0.0

    def fit(self, windows: np.ndarray) -> None:
        t0 = time.perf_counter()
        self.tables = {n: {} for n in self.orders}
        for row in windows:
            seq = row.tolist()
            L = len(seq)
            bseq = bytes((t - 3) if t >= 3 else 0 for t in seq)
            for t in range(1, L):
                y = int(seq[t])
                if y == PAD_ID:
                    continue
                for n in self.orders:
                    if t >= n:
                        key = bseq[t - n : t]
                        d = self.tables[n].get(key)
                        if d is None:
                            self.tables[n][key] = {y: 1}
                        else:
                            d[y] = d.get(y, 0) + 1
        self.fit_s = time.perf_counter() - t0

    def memory_mb(self) -> float:
        entries = sum(len(tbl) for tbl in self.tables.values())
        # Rough conservative accounting: ~96 bytes per Python dict entry + small counts dict
        return float(entries * 96) / (1024.0 * 1024.0)

    def predict_probs_for_seq(
        self,
        seq_ids: np.ndarray,
        base_logits: torch.Tensor,
        *,
        lam: float | None = None,
    ) -> torch.Tensor:
        """
        `seq_ids`: 1D int64 input token IDs `(L,)` (exact `x` fed to Calcite).
        `base_logits`: `(L, V)` float32 logits predicting `y_t = next token after x[:t+1]`.
        """
        eff_lam = self.lam if lam is None else float(lam)
        p_base = F.softmax(base_logits.float(), dim=-1).cpu().numpy()
        L, V = p_base.shape
        bseq = bytes((int(t) - 3) if int(t) >= 3 else 0 for t in seq_ids)
        out = p_base.copy()
        for t in range(L):
            matched = None
            for n in self.orders:
                if t + 1 >= n:
                    key = bseq[t + 1 - n : t + 1]
                    d = self.tables[n].get(key)
                    if d is not None:
                        matched = d
                        break
            if matched is not None:
                tot = float(sum(matched.values())) + self.smooth
                # Effective blend weight scales smoothly with support count
                w = eff_lam * (tot - self.smooth) / tot
                row = (1.0 - w) * out[t]
                inv = w / float(sum(matched.values()))
                for tok_id, cnt in matched.items():
                    if 0 <= tok_id < V:
                        row[tok_id] += cnt * inv
                out[t] = row
        return torch.from_numpy(np.log(np.clip(out, 1e-12, 1.0))).to(base_logits.device)


# ---------------------------------------------------------------------------
# Diagnostic 2: Zero-Backprop Non-Parametric Cosine kNN-LM (`O(N)` Memory)
# ---------------------------------------------------------------------------

class ZBPKNNLM:
    """
    Khandelwal-style non-parametric kNN-LM over frozen `Calcite 85M` `h_norm` vectors.
    `O(N)` memory & search — serves as an X-ray upper bound of frozen `h_norm` geometry.
    """

    def __init__(self, k: int = 32, temp: float = 0.08, lam: float = 0.35, sim_thresh: float = 0.0):
        self.k = int(k)
        self.temp = float(temp)
        self.lam = float(lam)
        self.sim_thresh = float(sim_thresh)
        self.keys_gpu: torch.Tensor | None = None  # (N, D) float16 unit-normalized
        self.vals_gpu: torch.Tensor | None = None  # (N,) int64
        self.fit_s: float = 0.0

    @torch.inference_mode()
    def fit(self, H_cpu: torch.Tensor, Y_cpu: torch.Tensor, *, device: str = "cuda") -> None:
        t0 = time.perf_counter()
        mask = Y_cpu != PAD_ID
        H_v = H_cpu[mask]
        Y_v = Y_cpu[mask].to(dtype=torch.long)
        # Normalize in chunks on GPU and store as FP16 on GPU (fits easily: 400K x 768 x 2B = 600MB)
        n = H_v.size(0)
        out_k = torch.empty((n, H_v.size(1)), device=device, dtype=torch.float16)
        chunk = 32768
        for i in range(0, n, chunk):
            hb = H_v[i : i + chunk].to(device=device, dtype=torch.float32)
            out_k[i : i + chunk] = F.normalize(hb, dim=-1).to(torch.float16)
        self.keys_gpu = out_k
        self.vals_gpu = Y_v.to(device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        self.fit_s = time.perf_counter() - t0

    def memory_mb(self) -> float:
        if self.keys_gpu is None or self.vals_gpu is None:
            return 0.0
        b = self.keys_gpu.numel() * self.keys_gpu.element_size() + self.vals_gpu.numel() * 2
        return float(b) / (1024.0 * 1024.0)

    @torch.inference_mode()
    def predict_log_probs(
        self,
        h: torch.Tensor,
        base_logits: torch.Tensor,
        *,
        lam: float | None = None,
        temp: float | None = None,
        sim_thresh: float | None = None,
        q_chunk: int = 1024,
        k_chunk: int = 65536,
    ) -> torch.Tensor:
        assert self.keys_gpu is not None and self.vals_gpu is not None
        eff_lam = self.lam if lam is None else float(lam)
        eff_temp = self.temp if temp is None else float(temp)
        eff_th = self.sim_thresh if sim_thresh is None else float(sim_thresh)
        device = base_logits.device
        V = base_logits.size(-1)
        orig_shape = base_logits.shape
        h_flat = h.reshape(-1, h.size(-1))
        lg_flat = base_logits.reshape(-1, V).float()
        nq = h_flat.size(0)
        nk = self.keys_gpu.size(0)
        k_use = min(self.k, nk)
        out_lp = torch.empty_like(lg_flat)

        for qs in range(0, nq, q_chunk):
            qe = min(nq, qs + q_chunk)
            q = F.normalize(h_flat[qs:qe].float(), dim=-1).to(torch.float16)  # (B, D)
            best_sim = torch.full((qe - qs, k_use), -1e4, device=device, dtype=torch.float32)
            best_idx = torch.zeros((qe - qs, k_use), device=device, dtype=torch.long)
            for ks in range(0, nk, k_chunk):
                ke = min(nk, ks + k_chunk)
                sims = (q @ self.keys_gpu[ks:ke].T).float()  # (B, kc)
                kk = min(k_use, ke - ks)
                c_sim, c_idx = torch.topk(sims, kk, dim=-1)
                c_idx = c_idx + ks
                comb_sim = torch.cat([best_sim, c_sim], dim=-1)
                comb_idx = torch.cat([best_idx, c_idx], dim=-1)
                best_sim, pos = torch.topk(comb_sim, k_use, dim=-1)
                best_idx = torch.gather(comb_idx, 1, pos)

            max_sim = best_sim[:, 0:1]  # (B, 1)
            # Softmax weights over top-k neighbors
            w_nb = F.softmax(best_sim / eff_temp, dim=-1)  # (B, k)
            nb_toks = self.vals_gpu[best_idx]              # (B, k)
            p_knn = torch.zeros((qe - qs, V), device=device, dtype=torch.float32)
            p_knn.scatter_add_(1, nb_toks, w_nb)

            p_base = F.softmax(lg_flat[qs:qe], dim=-1)
            if eff_th > 0.0:
                gate = torch.sigmoid((max_sim - eff_th) / 0.05)
                l_eff = eff_lam * gate
            else:
                l_eff = eff_lam
            p_mix = (1.0 - l_eff) * p_base + l_eff * p_knn
            out_lp[qs:qe] = torch.log(p_mix.clamp_min(1e-12))

        return out_lp.view(orig_shape)


# ---------------------------------------------------------------------------
# Contender 3 & 4: Closed-Form Bohning-Newton Ridge (Linear OR Nonlinear Random Features)
# ---------------------------------------------------------------------------

class ZBPBohningNewtonAdapter:
    """
    Exact ZERO-BACKPROP Closed-Form Bohning-MM Solver for multinomial cross-entropy:
      logits_adapted = logits_base + gate(h) * (phi(h) @ W)

    Using Bohning's exact global curvature bound (`0.5 * I >= diag(p) - p p^T`):
      G_0 = (0.5 / N) * sum_t phi(h_t) phi(h_t)^T
      L   = cholesky(G_0 + lambda * I)   (computed ONCE!)
      Pass 1 (1-pass pure closed-form):
        W^(1) = solve(L, (1/N) * sum_t phi(h_t) (e_{y_t} - p_{base,t})^T)
      Pass k+1 (optional K-pass MM refinement, STILL 0 autograd, monotonic CE descent!):
        W^(k+1) = W^(k) + solve(L, (1/N) * sum_t phi(h_t) (e_{y_t} - p_t^(k))^T - lambda * W^(k))

    Supports:
      - `rf_dim == 0`: pure linear head (`769 x 259`, `0.76 MB`)
      - `rf_dim > 0` : nonlinear GELU random-feature expansion + linear skip (`[h, GELU(h@R+b), 1]`)
      - Optional `MahalanobisEnergyGate` calibrated strictly on adapted domain's own `h_norm`.
    """

    def __init__(
        self,
        d_in: int = 768,
        vocab_size: int = UTF8_VOCAB_SIZE,
        *,
        rf_dim: int = 0,
        rf_seed: int = 1337,
        lam: float = 1e-3,
        n_mm_passes: int = 1,
        use_gate: bool = False,
        gate_q_center: float = 0.90,
    ):
        self.d_in = int(d_in)
        self.vocab_size = int(vocab_size)
        self.rf_dim = int(rf_dim)
        self.rf_seed = int(rf_seed)
        self.lam = float(lam)
        self.n_mm_passes = int(n_mm_passes)
        self.use_gate = bool(use_gate)
        self.gate_q_center = float(gate_q_center)

        self.d_feat = self.d_in + self.rf_dim + 1
        self.R_rf: torch.Tensor | None = None
        self.b_rf: torch.Tensor | None = None
        self.W: torch.Tensor | None = None  # (d_feat, V) float32
        self.gate: MahalanobisEnergyGate | None = None
        self.solve_s: float = 0.0
        self.solve_vram_mb: float = 0.0
        self.mm_losses: list[float] = []

    def _init_rf(self, device: str) -> None:
        if self.rf_dim <= 0:
            self.R_rf = None
            self.b_rf = None
            return
        g = torch.Generator(device="cpu").manual_seed(self.rf_seed)
        R = torch.randn((self.d_in, self.rf_dim), generator=g, dtype=torch.float32)
        # Unit-norm columns scaled by 1/sqrt(d_in) so h @ R has O(1) variance
        R = F.normalize(R, dim=0) * math.sqrt(float(self.d_in)) / math.sqrt(float(self.d_in))
        # Actually h_norm has RMS ~ 1 -> ||h|| ~ sqrt(d_in); scaling col norm to 1/sqrt(d_in)*sqrt(d_in)=1 gives std(h@r)~1
        b = (torch.rand((self.rf_dim,), generator=g, dtype=torch.float32) - 0.5) * 1.0
        self.R_rf = R.to(device=device)
        self.b_rf = b.to(device=device)

    @torch.inference_mode()
    def _featurize(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        ones = torch.ones((hf.size(0), 1), device=hf.device, dtype=torch.float32)
        if self.rf_dim <= 0 or self.R_rf is None or self.b_rf is None:
            return torch.cat([hf, ones], dim=-1)
        scale = math.sqrt(float(self.d_in) / float(self.rf_dim))
        rf = F.gelu(hf @ self.R_rf.to(hf.device) + self.b_rf.to(hf.device)) * scale
        return torch.cat([hf, rf, ones], dim=-1)

    @torch.inference_mode()
    def fit(
        self,
        H_cpu: torch.Tensor,
        logits_cpu: torch.Tensor,
        Y_cpu: torch.Tensor,
        *,
        device: str = "cuda",
        chunk: int = 8192,
        lam_override: float | None = None,
        n_mm_override: int | None = None,
    ) -> None:
        eff_lam = self.lam if lam_override is None else float(lam_override)
        eff_mm = self.n_mm_passes if n_mm_override is None else int(n_mm_override)

        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        self._init_rf(device)
        mask = Y_cpu != PAD_ID
        idx_valid = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        N = int(idx_valid.numel())
        V = self.vocab_size
        D = self.d_feat

        # Pass 1: accumulate exact Gram G_0 = (0.5 / N) Phi^T Phi and RHS R_0 = (1/N) Phi^T (Y - P_base)
        G = torch.zeros((D, D), device=device, dtype=torch.float64)
        R0 = torch.zeros((D, V), device=device, dtype=torch.float64)
        ce0_sum = 0.0

        for s in range(0, N, chunk):
            sel = idx_valid[s : s + chunk]
            hb = H_cpu[sel].to(device=device, dtype=torch.float32)
            lgb = logits_cpu[sel].to(device=device, dtype=torch.float32)
            yb = Y_cpu[sel].to(device=device, dtype=torch.long)

            phi = self._featurize(hb)  # (B, D)
            p_base = F.softmax(lgb, dim=-1)
            ce0_sum += float(F.cross_entropy(lgb, yb, reduction="sum").item())

            # residual = e_y - p_base
            resid = -p_base
            resid.scatter_add_(1, yb.unsqueeze(1), torch.ones((yb.size(0), 1), device=device, dtype=torch.float32))

            phi64 = phi.double()
            G += phi64.T @ phi64
            R0 += phi64.T @ resid.double()

        G_0 = (0.5 / float(N)) * G
        G_reg = G_0 + eff_lam * torch.eye(D, device=device, dtype=torch.float64)
        # Do not regularize bias term (last coordinate) heavily
        G_reg[-1, -1] = G_0[-1, -1] + 1e-6
        L = torch.linalg.cholesky(G_reg)

        R0_mean = R0 / float(N)
        W64 = torch.cholesky_solve(R0_mean, L)
        self.mm_losses = [ce0_sum / float(N)]

        # Optional K-pass Bohning-MM refinement (reusing the EXACT same Cholesky factor L!)
        for _k in range(1, eff_mm):
            Rk = torch.zeros((D, V), device=device, dtype=torch.float64)
            cek_sum = 0.0
            W32 = W64.float()
            for s in range(0, N, chunk):
                sel = idx_valid[s : s + chunk]
                hb = H_cpu[sel].to(device=device, dtype=torch.float32)
                lgb = logits_cpu[sel].to(device=device, dtype=torch.float32)
                yb = Y_cpu[sel].to(device=device, dtype=torch.long)

                phi = self._featurize(hb)
                lg_cur = lgb + phi @ W32
                cek_sum += float(F.cross_entropy(lg_cur, yb, reduction="sum").item())
                p_cur = F.softmax(lg_cur, dim=-1)
                resid = -p_cur
                resid.scatter_add_(1, yb.unsqueeze(1), torch.ones((yb.size(0), 1), device=device, dtype=torch.float32))
                Rk += phi.double().T @ resid.double()
            pen_prev = 0.5 * eff_lam * float(W64[:-1].pow(2).sum().item())
            self.mm_losses.append(cek_sum / float(N) + pen_prev)

            # Exact MM step: W_{k+1} = W_k + (G_0 + lam I)^{-1} ( (1/N) Phi^T (Y - P_k) - lam * W_k )
            reg_term = eff_lam * W64
            reg_term[-1] = 1e-6 * W64[-1]
            rhs = (Rk / float(N)) - reg_term
            step = torch.cholesky_solve(rhs, L)
            W64 = W64 + step

        self.W = W64.float()

        if self.use_gate:
            self.gate = MahalanobisEnergyGate(q_center=self.gate_q_center)
            self.gate.fit(H_cpu[idx_valid], device=device)
        else:
            self.gate = None

        if device == "cuda":
            torch.cuda.synchronize()
        self.solve_s = time.perf_counter() - t0
        self.solve_vram_mb = peak_vram_mb(device)

    def memory_mb(self) -> float:
        if self.W is None:
            return 0.0
        b = self.W.numel() * 4  # FP32 weights (fixed random seed regenerates R_rf without storage)
        if self.gate is not None and self.gate.L_cov is not None:
            b += self.gate.L_cov.numel() * 4
        return float(b) / (1024.0 * 1024.0)

    def param_count(self) -> int:
        return int(self.W.numel()) if self.W is not None else 0

    @torch.inference_mode()
    def predict_logits(
        self,
        h: torch.Tensor,
        base_logits: torch.Tensor,
        *,
        alpha: float = 1.0,
        use_gate_override: bool | None = None,
    ) -> torch.Tensor:
        assert self.W is not None
        orig_shape = base_logits.shape
        hf = h.reshape(-1, h.size(-1)).float()
        phi = self._featurize(hf)
        delta = (phi @ self.W.to(hf.device)) * float(alpha)
        apply_gate = self.use_gate if use_gate_override is None else bool(use_gate_override)
        if apply_gate and self.gate is not None:
            g = self.gate.gate(hf)  # (N, 1)
            delta = delta * g
        return base_logits.float() + delta.view(orig_shape)


# ---------------------------------------------------------------------------
# Contender 5: Pure Streaming Kanerva Sparse-Key Fast-Weight Delta Memory (`0` Inversion)
# ---------------------------------------------------------------------------

class ZBPSparseDeltaMem:
    """
    Pure streaming associative fast-weight memory (`O(1)` RAM, `0` matrix inversion, `0` autograd):
      k_t = normalize(TopK(ReLU(h_t @ R_k + b_k), k_top))   in R^{D_k}
      Per micro-block:
        p_cur = softmax(logits_base + k_t @ S_mem)
        r_t   = e_{y_t} - p_cur
        S_mem <- (1 - wd) * S_mem + eta * (k_t^T @ r_t) / (slot_hits + alpha_slot)

    Directly mirrors `DeltaProduct` / Kanerva SDM fast-weight associative writing.
    """

    def __init__(
        self,
        d_in: int = 768,
        d_keys: int = 4096,
        k_top: int = 64,
        vocab_size: int = UTF8_VOCAB_SIZE,
        *,
        eta: float = 2.0,
        alpha_slot: float = 4.0,
        n_passes: int = 2,
        seed: int = 2027,
        use_gate: bool = False,
    ):
        self.d_in = int(d_in)
        self.d_keys = int(d_keys)
        self.k_top = int(k_top)
        self.vocab_size = int(vocab_size)
        self.eta = float(eta)
        self.alpha_slot = float(alpha_slot)
        self.n_passes = int(n_passes)
        self.seed = int(seed)
        self.use_gate = bool(use_gate)

        self.R_k: torch.Tensor | None = None
        self.b_k: torch.Tensor | None = None
        self.S_mem: torch.Tensor | None = None      # (D_k, V) float32
        self.slot_hits: torch.Tensor | None = None  # (D_k,) float32
        self.gate: MahalanobisEnergyGate | None = None
        self.solve_s: float = 0.0
        self.solve_vram_mb: float = 0.0

    def _init_proj(self, device: str) -> None:
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        R = F.normalize(torch.randn((self.d_in, self.d_keys), generator=g, dtype=torch.float32), dim=0)
        b = (torch.rand((self.d_keys,), generator=g, dtype=torch.float32) - 0.5) * 0.5
        self.R_k = R.to(device=device)
        self.b_k = b.to(device=device)

    @torch.inference_mode()
    def _encode_keys(self, h: torch.Tensor) -> torch.Tensor:
        assert self.R_k is not None and self.b_k is not None
        u = F.relu(h.float() @ self.R_k.to(h.device) + self.b_k.to(h.device))
        vals, idx = torch.topk(u, self.k_top, dim=-1)
        k_sp = torch.zeros_like(u)
        k_sp.scatter_(1, idx, vals)
        return F.normalize(k_sp, dim=-1, eps=1e-6)

    @torch.inference_mode()
    def fit(
        self,
        H_cpu: torch.Tensor,
        logits_cpu: torch.Tensor,
        Y_cpu: torch.Tensor,
        *,
        device: str = "cuda",
        block_size: int = 128,
        eta_override: float | None = None,
        alpha_override: float | None = None,
        n_passes_override: int | None = None,
    ) -> None:
        eff_eta = self.eta if eta_override is None else float(eta_override)
        eff_alpha = self.alpha_slot if alpha_override is None else float(alpha_override)
        eff_passes = self.n_passes if n_passes_override is None else int(n_passes_override)

        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        self._init_proj(device)
        mask = Y_cpu != PAD_ID
        idx_valid = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        N = int(idx_valid.numel())

        S = torch.zeros((self.d_keys, self.vocab_size), device=device, dtype=torch.float32)
        hits = torch.zeros((self.d_keys,), device=device, dtype=torch.float32)

        for p_idx in range(eff_passes):
            step_eta = eff_eta / (1.0 + 0.5 * p_idx)
            for s in range(0, N, block_size):
                sel = idx_valid[s : s + block_size]
                hb = H_cpu[sel].to(device=device, dtype=torch.float32)
                lgb = logits_cpu[sel].to(device=device, dtype=torch.float32)
                yb = Y_cpu[sel].to(device=device, dtype=torch.long)

                k = self._encode_keys(hb)  # (B, D_k), unit norm per row
                lg_cur = lgb + k @ S
                p_cur = F.softmax(lg_cur, dim=-1)
                resid = -p_cur
                resid.scatter_add_(1, yb.unsqueeze(1), torch.ones((yb.size(0), 1), device=device, dtype=torch.float32))

                # Per-slot squared-key energy accumulation (diagonal Kaczmarz / AdaGrad-like stability, 0 autograd)
                slot_e = k.pow(2).sum(dim=0)
                hits = hits + slot_e
                denom = (hits + eff_alpha).unsqueeze(-1)  # (D_k, 1)
                S = S + step_eta * ((k.T @ resid) / denom)

        self.S_mem = S
        self.slot_hits = hits

        if self.use_gate:
            self.gate = MahalanobisEnergyGate(q_center=0.90)
            self.gate.fit(H_cpu[idx_valid], device=device)
        else:
            self.gate = None

        if device == "cuda":
            torch.cuda.synchronize()
        self.solve_s = time.perf_counter() - t0
        self.solve_vram_mb = peak_vram_mb(device)

    def memory_mb(self) -> float:
        if self.S_mem is None:
            return 0.0
        b = self.S_mem.numel() * 4
        if self.gate is not None and self.gate.L_cov is not None:
            b += self.gate.L_cov.numel() * 4
        return float(b) / (1024.0 * 1024.0)

    def param_count(self) -> int:
        return int(self.S_mem.numel()) if self.S_mem is not None else 0

    @torch.inference_mode()
    def predict_logits(
        self,
        h: torch.Tensor,
        base_logits: torch.Tensor,
        *,
        alpha: float = 1.0,
        use_gate_override: bool | None = None,
    ) -> torch.Tensor:
        assert self.S_mem is not None
        orig_shape = base_logits.shape
        hf = h.reshape(-1, h.size(-1)).float()
        k = self._encode_keys(hf)
        delta = (k @ self.S_mem.to(hf.device)) * float(alpha)
        apply_gate = self.use_gate if use_gate_override is None else bool(use_gate_override)
        if apply_gate and self.gate is not None:
            delta = delta * self.gate.gate(hf)
        return base_logits.float() + delta.view(orig_shape)


# ---------------------------------------------------------------------------
# Backprop Control 1: `BP_Head_AdamW` (Matched `769 x 259` Residual Head)
# ---------------------------------------------------------------------------

class BPHeadAdapter:
    """Real PyTorch AdamW backprop on the exact same `769 x 259` logit residual head."""

    def __init__(self, d_in: int = 768, vocab_size: int = UTF8_VOCAB_SIZE, lr: float = 3e-3, wd: float = 1e-2):
        self.d_in = int(d_in)
        self.vocab_size = int(vocab_size)
        self.lr = float(lr)
        self.wd = float(wd)
        self.head: nn.Linear | None = None
        self.train_s: float = 0.0
        self.train_vram_mb: float = 0.0

    def fit(
        self,
        H_cpu: torch.Tensor,
        logits_cpu: torch.Tensor,
        Y_cpu: torch.Tensor,
        *,
        epochs: int = 1,
        batch_tokens: int = 2048,
        device: str = "cuda",
        seed: int = 2026,
    ) -> None:
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        head = nn.Linear(self.d_in, self.vocab_size, bias=True).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()

        opt = torch.optim.AdamW(head.parameters(), lr=self.lr, weight_decay=self.wd)
        mask = Y_cpu != PAD_ID
        idx_valid = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        N = int(idx_valid.numel())
        n_steps = max(1, epochs * math.ceil(N / batch_tokens))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=self.lr * 0.05)

        g = torch.Generator(device="cpu").manual_seed(seed)
        for _ep in range(epochs):
            perm = idx_valid[torch.randperm(N, generator=g)]
            for s in range(0, N, batch_tokens):
                sel = perm[s : s + batch_tokens]
                hb = H_cpu[sel].to(device=device, dtype=torch.float32)
                lgb = logits_cpu[sel].to(device=device, dtype=torch.float32)
                yb = Y_cpu[sel].to(device=device, dtype=torch.long)

                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(lgb + head(hb), yb)
                loss.backward()
                opt.step()
                sched.step()

        self.head = head.eval()
        if device == "cuda":
            torch.cuda.synchronize()
        self.train_s = time.perf_counter() - t0
        self.train_vram_mb = peak_vram_mb(device)

    def memory_mb(self) -> float:
        if self.head is None:
            return 0.0
        n_p = sum(p.numel() for p in self.head.parameters())
        return float(n_p * 4) / (1024.0 * 1024.0)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.head.parameters()) if self.head is not None else 0

    @torch.inference_mode()
    def predict_logits(self, h: torch.Tensor, base_logits: torch.Tensor) -> torch.Tensor:
        assert self.head is not None
        return base_logits.float() + self.head(h.float())


# ---------------------------------------------------------------------------
# Backprop Control 2: Full-Depth Rank-16 LoRA across ALL 8 PureDP + SwiGLU Layers + Head
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Non-destructive parallel rank-r LoRA wrapper around a frozen nn.Linear."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        in_f = int(base.in_features)
        out_f = int(base.out_features)
        dev = base.weight.device
        # Keep LoRA weights in FP32 for clean AdamW updates while casting output to base dtype
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "w_gate", "w_up", "w_down")


@contextmanager
def attach_calcite_lora(model: nn.Module, *, rank: int = 16, alpha: float = 32.0, adapt_lm_head: bool = True):
    """
    Temporarily injects rank-r LoRA into all 8 `dp_layers` + `mem_mlps` (+ optional `lm_head`
    full residual via LoRA rank=min(64, 259)) and GUARANTEES exact restoration of the original
    frozen model on exit!
    """
    saved_req: dict[str, bool] = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    replaced: list[tuple[nn.Module, str, nn.Linear]] = []
    trainable: list[nn.Parameter] = []

    for mod_name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                if child_name in LORA_TARGETS and ("dp_layers" in mod_name or "mem_mlps" in mod_name):
                    wrapped = LoRALinear(child, rank=rank, alpha=alpha)
                    setattr(mod, child_name, wrapped)
                    replaced.append((mod, child_name, child))
                    trainable.extend([wrapped.lora_A, wrapped.lora_B])

    if adapt_lm_head and isinstance(model.lm_head, nn.Linear):
        orig_head = model.lm_head
        wrapped_head = LoRALinear(orig_head, rank=min(64, orig_head.out_features), alpha=float(min(64, orig_head.out_features)))
        model.lm_head = wrapped_head
        replaced.append((model, "lm_head", orig_head))
        trainable.extend([wrapped_head.lora_A, wrapped_head.lora_B])

    try:
        yield trainable
    finally:
        for parent, attr, orig_lin in replaced:
            setattr(parent, attr, orig_lin)
        for n, p in model.named_parameters():
            if n in saved_req:
                p.requires_grad_(saved_req[n])


def train_calcite_lora(
    model: nn.Module,
    adapt_windows: np.ndarray,
    trainable: list[nn.Parameter],
    *,
    epochs: int = 1,
    batch_size: int = 4,
    lr: float = 3e-4,
    wd: float = 1e-2,
    device: str = "cuda",
    seed: int = 2026,
) -> dict[str, float]:
    """Trains attached LoRA parameters with full PyTorch autograd through all 8 layers of Calcite 85M."""
    torch.manual_seed(seed)
    model.train()
    use_amp = (not is_lut_model(model)) and torch.cuda.is_available()

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)
    n_win = int(adapt_windows.shape[0])
    n_steps = max(1, epochs * math.ceil(n_win / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)

    rng = np.random.default_rng(seed)
    last_loss = 0.0
    for _ep in range(epochs):
        order = rng.permutation(n_win)
        for s in range(0, n_win, batch_size):
            idx = order[s : s + batch_size]
            blk = torch.from_numpy(adapt_windows[idx]).to(device=device, dtype=torch.long)
            xb = blk[:, :-1]
            yb = blk[:, 1:]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                lg = model(xb)
            loss = F.cross_entropy(lg.float().transpose(1, 2), yb, ignore_index=PAD_ID)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            last_loss = float(loss.item())

    model.eval()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    vram = peak_vram_mb(device)
    n_params = sum(p.numel() for p in trainable)
    return {
        "train_s": float(elapsed),
        "train_vram_mb": float(vram),
        "n_params": int(n_params),
        "memory_mb": float(n_params * 4) / (1024.0 * 1024.0),
        "last_loss": last_loss,
    }
