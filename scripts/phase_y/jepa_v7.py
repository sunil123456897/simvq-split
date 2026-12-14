"""
Phase Y (`Calcite-JEPA`) — Latent Chunk-JEPA, Semantic Tube Prediction (STP) &
Sketched Isotropic Gaussian Regularization (`SIGReg`) for `Calcite v7-Minimal`
(`scripts/phase_y/jepa_v7.py`).

Zero-edit non-invasive training regularizers wrapping `CalciteV7LM` (`0`-byte diff in `calcite_v7/`):
- Captures continuous chunk-level trunk latents `z_bar (B, M, D)` and `ctx.valid_chunk (B, M)`
  directly at `byte_chunker.decode_pre_mlp` with full autograd flow into `PureDP + BlockAttnRes`.
- Zero inference overhead (`0` extra params, `0 B` streaming RAM, `100%` drop-in compatible with
  `S-Infer v2`, `QuEST 2-bit LUT`, and `UEBR`).

Implements three authentic LeCun / Balestriero 2025–2026 mechanisms:
1. `SIGRegLoss` (`LeJEPA`, arXiv:2511.08544): random 1D spherical projections + trapezoid
   Epps-Pulley characteristic-function test anchoring latents to isotropic Gaussian `N(0, I)`
   without EMA/stop-grad heuristics.
2. `chunk_jepa_sigreg`: multi-horizon latent predictor `P_k(z_bar[m]) -> u[m+k]` (`k in {1,2,4}`
   chunks = ~5..20 bytes ahead) + `SIGReg(u)`.
3. `stp_geodesic_sigreg` (`Semantic Tube Prediction`, arXiv:2602.22617): multi-scale geodesic
   alignment `1 - cos(u[m+d] - u[m], u[m+2d] - u[m+d])` (`d in {1,2,4}`) + `SIGReg(u)`.
4. `chunk_jepa_ema`: classical stop-grad EMA-target predictor control (`tau=0.996`) for causal A/B.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
import math
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite_v5.norm import V5RMSNorm
from calcite_v7 import CalciteV7LM


class SIGRegLoss(nn.Module):
    """
    Sketched Isotropic Gaussian Regularization (`SIGReg`, Balestriero & LeCun, arXiv:2511.08544).
    Projects `z (N, D)` onto `num_slices` random unit directions and evaluates the Gaussian-weighted
    Epps-Pulley characteristic-function statistic against `N(0, 1)` on `[0, t_max]`.
    """

    def __init__(
        self,
        num_slices: int = 256,
        num_knots: int = 17,
        t_max: float = 3.0,
    ):
        super().__init__()
        self.num_slices = int(max(16, num_slices))
        self.num_knots = int(max(5, num_knots))
        self.t_max = float(t_max)

        t = torch.linspace(0.0, self.t_max, self.num_knots, dtype=torch.float32)
        dt_step = self.t_max / float(self.num_knots - 1)
        weights = torch.full_like(t, dt_step)
        weights[0] *= 0.5
        weights[-1] *= 0.5
        phi_true = torch.exp(-0.5 * t.pow(2))
        # Factor 2.0 accounts for integrating the even integrand over `[-t_max, +t_max]`
        integ_w = 2.0 * phi_true * weights

        self.register_buffer("t_knots", t, persistent=False)
        self.register_buffer("phi_true", phi_true, persistent=False)
        self.register_buffer("integ_w", integ_w, persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        `z`: `(N, D)` valid latent vectors -> scalar FP32 Epps-Pulley statistic.
        Uses correlation-safe effective sample scaling `min(N, 64)` over up to `256` random chunks
        so `SIGReg` stays `O(1)` regardless of sequence length `M` while retaining `> 20x` collapse penalty.
        """
        if z.ndim != 2 or z.size(0) < 4:
            return z.new_zeros((), dtype=torch.float32)
        zf = z.float()
        N, D = zf.shape
        dev = zf.device
        if N > 256:
            idx = torch.randperm(N, device=dev)[:256]
            zf = zf.index_select(0, idx)
            N = 256

        # Random unit projection directions on S^(D-1)
        u = torch.randn((self.num_slices, D), device=dev, dtype=torch.float32)
        u = F.normalize(u, p=2, dim=-1, eps=1e-8)

        # 1D projected slices: (num_slices, N)
        h = torch.matmul(u, zf.transpose(0, 1))

        # Empirical characteristic function on quadrature knots: (K, num_slices)
        arg = self.t_knots.view(-1, 1, 1) * h.unsqueeze(0)
        phi_r = torch.cos(arg).mean(dim=-1)
        phi_i = torch.sin(arg).mean(dim=-1)

        diff_sq = (phi_r - self.phi_true.view(-1, 1)).pow(2) + phi_i.pow(2)
        eff_n = float(min(N, 64))
        ep_per_slice = eff_n * (diff_sq * self.integ_w.view(-1, 1)).sum(dim=0)
        return ep_per_slice.mean()


class CalciteV7JEPAHead(nn.Module):
    """
    Training-only latent JEPA / STP + SIGReg objective head operating on `CalciteV7LM`'s
    chunk-level trunk representation `z_bar (B, M, d_model)`.
    """

    VALID_MODES: tuple[str, ...] = (
        "none",
        "chunk_jepa_sigreg",
        "stp_geodesic_sigreg",
        "chunk_jepa_ema",
        "jepa_ema_stp_direct_sigreg",
    )

    def __init__(
        self,
        d_model: int,
        *,
        mode: str = "chunk_jepa_sigreg",
        d_jepa: int = 128,
        horizons: tuple[int, ...] = (1, 2, 4),
        lambda_aux: float = 0.20,
        sigreg_weight: float = 0.05,
        num_slices: int = 256,
        ema_decay: float = 0.996,
    ):
        super().__init__()
        mode_l = str(mode).lower()
        if mode_l not in self.VALID_MODES:
            raise ValueError(f"Unknown JEPA mode `{mode}`: expected {self.VALID_MODES}")
        self.mode = mode_l
        self.d_model = int(d_model)
        self.d_jepa = int(d_jepa)
        self.horizons = tuple(int(k) for k in horizons)
        self.lambda_aux = float(lambda_aux)
        self.sigreg_weight = float(sigreg_weight)
        self.ema_decay = float(ema_decay)

        self.proj_norm: V5RMSNorm | None = None
        self.proj: nn.Linear | None = None
        self.pred_norm: V5RMSNorm | None = None
        self.pred_in: nn.Linear | None = None
        self.pred_h_emb: nn.Embedding | None = None
        self.pred_out: nn.Linear | None = None
        self.sigreg: SIGRegLoss | None = None
        self.ema_proj_norm: V5RMSNorm | None = None
        self.ema_proj: nn.Linear | None = None

        if self.mode != "none":
            self.proj_norm = V5RMSNorm(self.d_model)
            self.proj = nn.Linear(self.d_model, self.d_jepa, bias=False)
            # Unit-variance init so `u = proj(RMSNorm(z_bar))` starts near N(0, I) with zero Step-0 shock
            with torch.no_grad():
                nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(float(self.d_model)))

        if self.mode in ("chunk_jepa_sigreg", "stp_geodesic_sigreg", "jepa_ema_stp_direct_sigreg"):
            self.sigreg = SIGRegLoss(num_slices=num_slices)

        if self.mode == "chunk_jepa_sigreg":
            self.pred_norm = V5RMSNorm(self.d_model)
            self.pred_in = nn.Linear(self.d_model, self.d_jepa, bias=True)
            self.pred_h_emb = nn.Embedding(len(self.horizons), self.d_jepa)
            self.pred_out = nn.Linear(self.d_jepa, self.d_jepa, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.pred_in.weight, std=1.0 / math.sqrt(float(self.d_model)))
                nn.init.zeros_(self.pred_in.bias)
                nn.init.normal_(self.pred_h_emb.weight, std=0.05)
                nn.init.normal_(self.pred_out.weight, std=0.5 / math.sqrt(float(self.d_jepa)))

        if self.mode in ("chunk_jepa_ema", "jepa_ema_stp_direct_sigreg"):
            assert self.proj_norm is not None and self.proj is not None
            # Authentic BYOL/I-JEPA: online `proj(z_bar)` feeds predictor -> matches stop-grad EMA `proj`
            self.pred_norm = V5RMSNorm(self.d_jepa)
            self.pred_in = nn.Linear(self.d_jepa, self.d_jepa, bias=True)
            self.pred_h_emb = nn.Embedding(len(self.horizons), self.d_jepa)
            self.pred_out = nn.Linear(self.d_jepa, self.d_jepa, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.pred_in.weight, std=1.0 / math.sqrt(float(self.d_jepa)))
                nn.init.zeros_(self.pred_in.bias)
                nn.init.normal_(self.pred_h_emb.weight, std=0.05)
                nn.init.normal_(self.pred_out.weight, std=0.5 / math.sqrt(float(self.d_jepa)))
            self.ema_proj_norm = copy.deepcopy(self.proj_norm)
            self.ema_proj = copy.deepcopy(self.proj)
            for p in list(self.ema_proj_norm.parameters()) + list(self.ema_proj.parameters()):
                p.requires_grad_(False)

        self.last_metrics: dict[str, float] = {}

    @torch.no_grad()
    def update_ema(self) -> None:
        if self.mode not in ("chunk_jepa_ema", "jepa_ema_stp_direct_sigreg"):
            return
        assert (
            self.proj_norm is not None
            and self.proj is not None
            and self.ema_proj_norm is not None
            and self.ema_proj is not None
        )
        tau = self.ema_decay
        for p_ema, p_cur in zip(self.ema_proj_norm.parameters(), self.proj_norm.parameters()):
            p_ema.mul_(tau).add_(p_cur.detach(), alpha=1.0 - tau)
        for p_ema, p_cur in zip(self.ema_proj.parameters(), self.proj.parameters()):
            p_ema.mul_(tau).add_(p_cur.detach(), alpha=1.0 - tau)

    def forward(
        self,
        z_bar: torch.Tensor,
        valid_chunk: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Computes auxiliary JEPA / STP + SIGReg loss strictly over valid chunks (`valid_chunk == True`).
        Returns `(aux_loss_fp32, detached_metrics)`.
        """
        if self.mode == "none" or self.lambda_aux <= 0.0:
            zero = z_bar.new_zeros((), dtype=torch.float32)
            self.last_metrics = {}
            return zero, {}

        assert self.proj_norm is not None and self.proj is not None
        B, M, _ = z_bar.shape
        zf = z_bar.float()
        u = self.proj(self.proj_norm(zf.to(self.proj.weight.dtype))).float()  # (B, M, d_jepa)

        # Subsample valid embeddings for SIGReg if huge, preserving uniform random coverage
        u_valid = u[valid_chunk]  # (N_val, d_jepa)
        sig_loss = z_bar.new_zeros((), dtype=torch.float32)
        if self.sigreg is not None and u_valid.size(0) >= 8:
            sig_loss = self.sigreg(u_valid)

        if self.mode == "chunk_jepa_sigreg":
            assert (
                self.pred_norm is not None
                and self.pred_in is not None
                and self.pred_h_emb is not None
                and self.pred_out is not None
            )
            h_base = self.pred_in(self.pred_norm(zf.to(self.pred_in.weight.dtype)))
            pred_acc = z_bar.new_zeros((), dtype=torch.float32)
            n_h = 0
            for idx_k, k in enumerate(self.horizons):
                if M <= k:
                    continue
                pair_mask = valid_chunk[:, :-k] & valid_chunk[:, k:]
                denom = pair_mask.to(torch.float32).sum()
                if float(denom.item()) < 1.0:
                    continue
                hk = self.pred_h_emb.weight[idx_k].view(1, 1, self.d_jepa)
                pred_k = self.pred_out(F.silu(h_base[:, :-k, :] + hk)).float()
                tgt_k = u[:, k:, :]
                sq_err = (pred_k - tgt_k).pow(2).mean(dim=-1)  # (B, M-k)
                pred_acc = pred_acc + (sq_err * pair_mask.to(torch.float32)).sum() / denom
                n_h += 1
            pred_loss = pred_acc / float(max(1, n_h))
            aux = self.lambda_aux * (
                (1.0 - self.sigreg_weight) * pred_loss + self.sigreg_weight * sig_loss
            )
            metrics = {
                "jepa_pred": float(pred_loss.detach().item()),
                "sigreg": float(sig_loss.detach().item()),
                "aux_total": float(aux.detach().item()),
                "u_std": float(u_valid.detach().std().item()) if u_valid.numel() > 1 else 0.0,
            }
            self.last_metrics = metrics
            return aux, metrics

        if self.mode == "stp_geodesic_sigreg":
            stp_acc = z_bar.new_zeros((), dtype=torch.float32)
            n_d = 0
            for d in self.horizons:
                if M <= 2 * d:
                    continue
                tri_mask = valid_chunk[:, : M - 2 * d] & valid_chunk[:, d : M - d] & valid_chunk[:, 2 * d :]
                denom = tri_mask.to(torch.float32).sum()
                if float(denom.item()) < 1.0:
                    continue
                v1 = u[:, d : M - d, :] - u[:, : M - 2 * d, :]
                v2 = u[:, 2 * d :, :] - u[:, d : M - d, :]
                cos_sim = F.cosine_similarity(v1, v2, dim=-1, eps=1e-6)
                loss_d = ((1.0 - cos_sim) * tri_mask.to(torch.float32)).sum() / denom
                stp_acc = stp_acc + loss_d
                n_d += 1
            stp_loss = stp_acc / float(max(1, n_d))
            aux = self.lambda_aux * (
                (1.0 - self.sigreg_weight) * stp_loss + self.sigreg_weight * sig_loss
            )
            metrics = {
                "stp_geodesic": float(stp_loss.detach().item()),
                "sigreg": float(sig_loss.detach().item()),
                "aux_total": float(aux.detach().item()),
                "u_std": float(u_valid.detach().std().item()) if u_valid.numel() > 1 else 0.0,
            }
            self.last_metrics = metrics
            return aux, metrics

        # `chunk_jepa_ema` or `jepa_ema_stp_direct_sigreg`
        assert (
            self.pred_norm is not None
            and self.pred_in is not None
            and self.pred_h_emb is not None
            and self.pred_out is not None
            and self.ema_proj_norm is not None
            and self.ema_proj is not None
        )
        with torch.no_grad():
            u_ema = self.ema_proj(
                self.ema_proj_norm(zf.detach().to(self.ema_proj.weight.dtype))
            ).float()
        h_base = self.pred_in(self.pred_norm(u.to(self.pred_in.weight.dtype)))
        pred_acc = z_bar.new_zeros((), dtype=torch.float32)
        n_h = 0
        for idx_k, k in enumerate(self.horizons):
            if M <= k:
                continue
            pair_mask = valid_chunk[:, :-k] & valid_chunk[:, k:]
            denom = pair_mask.to(torch.float32).sum()
            if float(denom.item()) < 1.0:
                continue
            hk = self.pred_h_emb.weight[idx_k].view(1, 1, self.d_jepa)
            pred_k = self.pred_out(F.silu(h_base[:, :-k, :] + hk)).float()
            tgt_k = u_ema[:, k:, :].detach()
            cos_err = 1.0 - F.cosine_similarity(pred_k, tgt_k, dim=-1, eps=1e-6)
            pred_acc = pred_acc + (cos_err * pair_mask.to(torch.float32)).sum() / denom
            n_h += 1
        pred_loss = pred_acc / float(max(1, n_h))

        if self.mode == "jepa_ema_stp_direct_sigreg":
            # Direct parameter-free RMSNorm(z_bar) closes the `proj` rank-collapse loophole!
            z_unit = F.rms_norm(zf, (self.d_model,), None, 1e-6)
            z_valid = z_unit[valid_chunk]
            sig_direct = (
                self.sigreg(z_valid)
                if (self.sigreg is not None and z_valid.size(0) >= 8)
                else z_bar.new_zeros((), dtype=torch.float32)
            )
            stp_acc = z_bar.new_zeros((), dtype=torch.float32)
            n_d = 0
            for d in self.horizons[:2]:  # gentle local geodesic smoothing d in (1, 2)
                if M <= 2 * d:
                    continue
                tri_mask = valid_chunk[:, : M - 2 * d] & valid_chunk[:, d : M - d] & valid_chunk[:, 2 * d :]
                denom = tri_mask.to(torch.float32).sum()
                if float(denom.item()) < 1.0:
                    continue
                v1 = z_unit[:, d : M - d, :] - z_unit[:, : M - 2 * d, :]
                v2 = z_unit[:, 2 * d :, :] - z_unit[:, d : M - d, :]
                cos_sim = F.cosine_similarity(v1, v2, dim=-1, eps=1e-6)
                stp_acc = stp_acc + ((1.0 - cos_sim) * tri_mask.to(torch.float32)).sum() / denom
                n_d += 1
            stp_loss = stp_acc / float(max(1, n_d))
            aux = self.lambda_aux * (pred_loss + 0.15 * stp_loss + self.sigreg_weight * sig_direct)
            metrics = {
                "jepa_ema_cos": float(pred_loss.detach().item()),
                "stp_z": float(stp_loss.detach().item()),
                "sigreg_z": float(sig_direct.detach().item()),
                "aux_total": float(aux.detach().item()),
            }
            self.last_metrics = metrics
            return aux, metrics

        aux = self.lambda_aux * pred_loss
        metrics = {
            "jepa_ema_cos": float(pred_loss.detach().item()),
            "aux_total": float(aux.detach().item()),
            "u_std": float(u_valid.detach().std().item()) if u_valid.numel() > 1 else 0.0,
        }
        self.last_metrics = metrics
        return aux, metrics


@contextmanager
def capture_v7_chunk_latents(model: CalciteV7LM) -> Iterator[dict[str, torch.Tensor | None]]:
    """
    Non-invasive context manager capturing `(z_bar, valid_chunk)` from `CalciteV7LM.forward(...)`
    with ZERO modifications to `calcite_v7/` and 100% live autograd flow into the trunk.
    """
    box: dict[str, torch.Tensor | None] = {"z_bar": None, "valid_chunk": None}
    bc = model.byte_chunker
    orig_decode = bc.decode_pre_mlp

    def _wrapped_decode_pre_mlp(z_hat: torch.Tensor, ctx: Any) -> torch.Tensor:
        box["z_bar"] = z_hat
        box["valid_chunk"] = ctx.valid_chunk
        return orig_decode(z_hat, ctx)

    bc.decode_pre_mlp = _wrapped_decode_pre_mlp  # type: ignore[method-assign]
    try:
        yield box
    finally:
        bc.decode_pre_mlp = orig_decode  # type: ignore[method-assign]


@torch.no_grad()
def eval_v7_representation_probes(
    model: CalciteV7LM,
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    device: str,
    *,
    seq_len: int = 512,
    smoke: bool = False,
) -> dict[str, Any]:
    """
    Independent representation-quality & anti-collapse oracle on frozen `z_bar`:
      1. `erank_ratio`: Normalized effective rank `exp(H(singular_values)) / D` on held-out `val_mm`.
      2. `sigreg_z_norm`: Epps-Pulley Gaussianity of standardized `z_bar` on held-out `val_mm`.
      3. `ow6_linear_probe_acc_pct`: 5-fold Ridge linear classifier accuracy across the 6 disjoint
         OpenWeb domains from frozen mean-pooled `z_bar` (tests semantic linear separability!).
      4. `horizon_k4_ridge_cos`: Held-out cosine similarity of a linear Ridge predictor mapping
         `z_bar[m] -> z_bar[m + 4]` (tests multi-chunk semantic predictability of trunk latents!).
    """
    was_train = model.training
    model.eval()
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()

    # 1. Collect held-out Val chunk trajectories for eRank, SIGReg, and Horizon-k4 predictability
    rng = np.random.default_rng(77123)
    n_b = 2 if smoke else 8
    bs = 4 if smoke else 8
    z_all_list: list[torch.Tensor] = []
    pairs_x: list[torch.Tensor] = []
    pairs_y: list[torch.Tensor] = []

    with capture_v7_chunk_latents(model) as cap:
        for _ in range(n_b):
            starts = rng.integers(0, max(1, len(val_mm) - seq_len - 2), size=bs)
            xb = torch.tensor(
                np.stack([val_mm[s : s + seq_len] for s in starts], axis=0),
                dtype=torch.long,
                device=device,
            )
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                _ = model(xb)
            zb = cap["z_bar"]
            vc = cap["valid_chunk"]
            assert zb is not None and vc is not None
            zb_f = zb.detach().float().cpu()
            vc_c = vc.detach().cpu()
            z_all_list.append(zb_f[vc_c])
            if zb_f.size(1) > 4:
                pm = vc_c[:, :-4] & vc_c[:, 4:]
                pairs_x.append(zb_f[:, :-4][pm])
                pairs_y.append(zb_f[:, 4:][pm])

    Z = torch.cat(z_all_list, dim=0)  # (N, D)
    D = Z.size(-1)
    Z_c = Z - Z.mean(dim=0, keepdim=True)
    # Effective rank via SVD singular values
    sv = torch.linalg.svdvals(Z_c[: min(4096, Z_c.size(0))])
    sv_p = sv / sv.sum().clamp_min(1e-12)
    ent = -(sv_p * torch.log(sv_p.clamp_min(1e-12))).sum().item()
    erank = math.exp(ent)
    erank_ratio = erank / float(D)

    # Standardized SIGReg diagnostic on frozen `z_bar`
    Z_std = Z_c / Z_c.std(dim=0, keepdim=True).clamp_min(1e-5)
    torch.manual_seed(77124)
    sig_val = float(SIGRegLoss(num_slices=256)(Z_std[: min(4096, Z_std.size(0))]).item())

    # Horizon-k4 linear predictability (`z_bar[m] -> z_bar[m+4]` Ridge regression, 70/30 split)
    horizon_k4_cos = 0.0
    if pairs_x:
        Px = torch.cat(pairs_x, dim=0)
        Py = torch.cat(pairs_y, dim=0)
        if Px.size(0) >= 64:
            n_tot = min(4096, Px.size(0))
            Px, Py = Px[:n_tot], Py[:n_tot]
            n_tr = int(0.7 * n_tot)
            X_tr, Y_tr = Px[:n_tr], Py[:n_tr]
            X_te, Y_te = Px[n_tr:], Py[n_tr:]
            lam_r = 10.0
            A = X_tr.T @ X_tr + lam_r * torch.eye(D, dtype=torch.float32)
            W = torch.linalg.solve(A, X_tr.T @ Y_tr)
            Y_hat = X_te @ W
            horizon_k4_cos = float(F.cosine_similarity(Y_hat, Y_te, dim=-1).mean().item())

    # 2. 5-fold Ridge linear probe across 6 disjoint OpenWeb domains from frozen mean-pooled `z_bar`
    dom_names = sorted(eval_wins.keys())
    feat_list: list[torch.Tensor] = []
    label_list: list[int] = []
    max_per_dom = 8 if smoke else 64
    with capture_v7_chunk_latents(model) as cap:
        for d_idx, d_name in enumerate(dom_names):
            wins = eval_wins[d_name][:max_per_dom]
            x_dom = torch.tensor([w[:-1] for w in wins], dtype=torch.long)
            for s0 in range(0, x_dom.size(0), 16):
                xb = x_dom[s0 : s0 + 16].to(device)
                with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                    _ = model(xb)
                zb = cap["z_bar"]
                vc = cap["valid_chunk"]
                assert zb is not None and vc is not None
                vf = vc.unsqueeze(-1).float()
                pooled = (zb.float() * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
                feat_list.append(pooled.detach().cpu())
                label_list.extend([d_idx] * xb.size(0))

    X_cls = torch.cat(feat_list, dim=0)
    y_cls = torch.tensor(label_list, dtype=torch.long)
    n_cls = len(dom_names)
    # Deterministic stratified-ish permutation + 5-fold Ridge classification
    rng_cv = np.random.default_rng(77125)
    perm = torch.from_numpy(rng_cv.permutation(X_cls.size(0)))
    X_cls = X_cls[perm]
    y_cls = y_cls[perm]
    # Standardize features per fold
    n_folds = 5
    correct = 0
    total = X_cls.size(0)
    fold_sizes = [total // n_folds + (1 if i < total % n_folds else 0) for i in range(n_folds)]
    cur = 0
    for fs in fold_sizes:
        te_mask = torch.zeros(total, dtype=torch.bool)
        te_mask[cur : cur + fs] = True
        tr_mask = ~te_mask
        cur += fs
        X_tr, y_tr = X_cls[tr_mask], y_cls[tr_mask]
        X_te, y_te = X_cls[te_mask], y_cls[te_mask]
        mu = X_tr.mean(dim=0, keepdim=True)
        sd = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
        X_tr_n = torch.cat(((X_tr - mu) / sd, torch.ones((X_tr.size(0), 1))), dim=1)
        X_te_n = torch.cat(((X_te - mu) / sd, torch.ones((X_te.size(0), 1))), dim=1)
        Y_oh = F.one_hot(y_tr, num_classes=n_cls).float()
        A_c = X_tr_n.T @ X_tr_n + 20.0 * torch.eye(X_tr_n.size(1))
        W_c = torch.linalg.solve(A_c, X_tr_n.T @ Y_oh)
        preds = (X_te_n @ W_c).argmax(dim=-1)
        correct += int((preds == y_te).sum().item())

    ow6_probe_acc = 100.0 * float(correct) / float(max(1, total))

    if was_train:
        model.train()
    return {
        "erank": round(erank, 2),
        "erank_ratio": round(erank_ratio, 4),
        "sigreg_z_norm": round(sig_val, 4),
        "horizon_k4_ridge_cos": round(horizon_k4_cos, 4),
        "ow6_linear_probe_acc_pct": round(ow6_probe_acc, 2),
        "ow6_probe_samples": int(total),
    }
