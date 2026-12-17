"""
Wave 2 Models for SemEnergyBench (Unified Pure Semantic-Space Energy Interface):
  - B1_FSQ_Potts_PL: Discrete FSQ factorized semantic codes (K=8 factors x C=8 levels)
    + context-modulated Potts factor-graph energy trained by exact Besag Masked
    Pseudolikelihood (CRAM Eq. 5, 0 BPTT / 0 HVP) + Simplex Potts ODE relaxation!
    Scored 100% by pure Potts PL + ODE energy (0 byte decoder at eval).
  - B4_OPF_FactStyle_FE: Orthogonal Projection Factorization (OPF, JEPA-Anything)
    splitting span vectors into strictly orthogonal z_fact (128d) and z_style (64d),
    scoring pure Thermodynamic Free Energy F = E_fact - T * H_style (0 byte decoder at eval).
  - B5_HAMUX_Canvas_FPF: Non-autoregressive bidirectional HAMUX / Energy Transformer
    canvas with strictly monotone Lyapunov energy (dE/dt <= 0) trained via Masked PL +
    Fixed-Point Forcing (0 BPTT through K=6 relaxation steps, 0 HVP).
    Scored 100% by pure HAMUX canvas energy + masked relaxation cosine discrepancy!
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite.primitives import RMSNorm

from .bench import BaseEnergyModel
from .common import (
    ByteSpanEncoder,
    ConditionalByteSpanDecoder,
    PureDPSpanBlock,
    encode_passages_tensor,
)

# =============================================================================
# 1. Branch #1: Discrete FSQ-Potts Factor Energy + Exact Masked PL (0 BPTT / 0 HVP)
# =============================================================================


class B1FSQPottsPLModel(nn.Module, BaseEnergyModel):
    name = "B1_FSQ_Potts_PL"

    def __init__(self, d_model: int = 192, k_factors: int = 8, c_states: int = 8, max_rel: int = 8):
        super().__init__()
        self.d_model = d_model
        self.K = k_factors
        self.C = c_states
        self.max_rel = max_rel

        self.encoder = ByteSpanEncoder(d_model=d_model)
        self.to_fsq = nn.Linear(d_model, k_factors)
        self.code_emb = nn.Embedding(k_factors * c_states, d_model)
        self.code_norm = RMSNorm(d_model)

        r_potts = 24
        self.potts_src = nn.Parameter(torch.randn(k_factors, c_states, r_potts) * 0.15)
        self.potts_dst = nn.Parameter(torch.randn(k_factors, c_states, r_potts) * 0.15)
        self.potts_rel = nn.Embedding(2 * max_rel + 1, r_potts)
        self.potts_bias = nn.Parameter(torch.zeros(k_factors, c_states))

        self.bos_fwd = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_bwd = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fwd_layers = nn.ModuleList([PureDPSpanBlock(d_model=d_model, d_ff=384) for _ in range(2)])
        self.bwd_layers = nn.ModuleList([PureDPSpanBlock(d_model=d_model, d_ff=384) for _ in range(2)])
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)
        self.ctx_to_field = nn.Linear(d_model, k_factors * c_states)
        # Training-only byte recon anchor from discrete codes z_disc (keeps FSQ codes sharp!)
        self.recon_dec = ConditionalByteSpanDecoder(d_cond=d_model, d_dec=96)

    def count_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("recon_dec."))

    def quantize_fsq(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = torch.tanh(self.to_fsq(x).float())
        scaled = 0.5 * (raw + 1.0) * float(self.C - 1)
        codes = torch.round(scaled).clamp(0, self.C - 1).long()
        bins = torch.arange(self.C, device=x.device, dtype=torch.float32).view(1, 1, 1, self.C)
        soft_p = F.softmax(-4.0 * (scaled.unsqueeze(-1) - bins).pow(2), dim=-1)
        hard_p = F.one_hot(codes, num_classes=self.C).float()
        p_ste = hard_p + (soft_p - soft_p.detach())
        emb_tbl = self.code_emb.weight.view(self.K, self.C, self.d_model).float()
        z_disc = self.code_norm(torch.einsum("bskc,kcd->bsd", p_ste, emb_tbl).to(x.dtype))
        return codes, p_ste, z_disc

    def _loo_discrete_ctx(self, z_disc: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, S, _ = z_disc.shape
        vf = valid_mask.unsqueeze(-1).to(z_disc.dtype)
        zm = z_disc * vf
        hf = torch.cat([self.bos_fwd.expand(B, 1, -1), zm[:, :-1, :]], dim=1)
        for blk in self.fwd_layers:
            hf, _ = blk(hf)
        zr = torch.flip(zm, dims=[1])
        hb = torch.cat([self.eos_bwd.expand(B, 1, -1), zr[:, :-1, :]], dim=1)
        for blk in self.bwd_layers:
            hb, _ = blk(hb)
        hb = torch.flip(hb, dims=[1])
        return self.norm_f(self.fuse(torch.cat([hf, hb], dim=-1)))

    def compute_potts_fields(self, p_codes: torch.Tensor, z_disc: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, S, K, C = p_codes.shape
        src_msg = torch.einsum("bskc,kcr->bsr", p_codes, self.potts_src) * valid_mask.unsqueeze(-1).float()
        idx = torch.arange(S, device=p_codes.device)
        rel = (idx.unsqueeze(0) - idx.unsqueeze(1)).clamp(-self.max_rel, self.max_rel) + self.max_rel
        rw = self.potts_rel(rel).float() * (1.0 - torch.eye(S, device=p_codes.device)).unsqueeze(-1)
        agg = torch.einsum("bjr,jir->bir", src_msg, rw) / float(max(1, S - 1))
        h_pair = torch.einsum("bsr,kcr->bskc", agg, self.potts_dst)
        c_loo = self._loo_discrete_ctx(z_disc, valid_mask)
        h_ctx = self.ctx_to_field(c_loo).float().view(B, S, K, C)
        return h_pair + h_ctx + self.potts_bias.view(1, 1, K, C)

    def training_loss(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, S, _ = tokens.shape
        x = self.encoder(tokens)
        codes, p_ste, z_disc = self.quantize_fsq(x)
        h_fields = self.compute_potts_fields(p_ste, z_disc, valid_mask)

        # 1. Exact Besag Masked Pseudolikelihood over discrete FSQ factors (CRAM Eq. 5, 0 BPTT!)
        pl_per = F.cross_entropy(h_fields.reshape(-1, self.C), codes.reshape(-1), reduction="none").view(B, S, self.K).mean(dim=-1)
        vf = valid_mask.float()
        l_pl = ((pl_per * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)).mean()

        # 2. Reconstruction anchor on discrete FSQ codes (prevents trivial constant codebook!)
        sub_idx = torch.randint(0, S, (B, 2), device=tokens.device)
        b_idx = torch.arange(B, device=tokens.device).unsqueeze(1).expand(B, 2)
        l_rec = self.recon_dec.span_nll(z_disc[b_idx, sub_idx], tokens[b_idx, sub_idx]).mean()

        # 3. Marginal bin-entropy balance so all K*C discrete bins stay utilized
        marg = p_ste.reshape(-1, self.K, self.C).mean(dim=0).clamp(min=1e-6)
        ent = -(marg * marg.log()).sum(dim=-1).mean()
        l_ent = math.log(float(self.C)) - ent

        loss = l_pl + 0.6 * l_rec + 0.1 * l_ent
        return loss, {"pl": float(l_pl.item()), "rec": float(l_rec.item()), "ent": float(ent.item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, mask = encode_passages_tensor(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            x = self.encoder(toks)
            codes, p_ste, z_disc = self.quantize_fsq(x)
            h_fields = self.compute_potts_fields(p_ste, z_disc, mask)
            B, S, K, C = h_fields.shape

            # Simplex Potts ODE relaxation (CRAM Eq. 2-3, 4 steps)
            v_ode = h_fields.clone()
            emb_tbl = self.code_emb.weight.view(K, C, self.d_model).float()
            for _ in range(4):
                p_ode = F.softmax(v_ode, dim=-1)
                z_ode = self.code_norm(torch.einsum("bskc,kcd->bsd", p_ode, emb_tbl).to(x.dtype))
                h_next = self.compute_potts_fields(p_ode, z_ode, mask)
                v_ode = 0.65 * v_ode + 0.35 * h_next

            potts_pl = F.cross_entropy(h_fields.reshape(-1, C), codes.reshape(-1), reduction="none").view(B, S, K).mean(dim=-1)
            potts_ode = F.cross_entropy(v_ode.reshape(-1, C), codes.reshape(-1), reduction="none").view(B, S, K).mean(dim=-1)
            per = 0.7 * potts_pl + 0.3 * potts_ode
        vf = mask.float()
        tot = (per * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)
        return tot.float().cpu().tolist(), [per[b, : len(passages[b])].float().cpu().tolist() for b in range(len(passages))]


# =============================================================================
# 2. Branch #4: Orthogonal OPF Fact/Style Split + Thermodynamic Free Energy
# =============================================================================


class B4OPFFactStyleFEModel(nn.Module, BaseEnergyModel):
    """
    Branch #4: Pure semantic-space 1-axis ablation over C2_PureDP_BiLM adding exact OPF
    orthogonal split (z_fact 128d perp z_style 64d) and Thermodynamic Free Energy
    F_t = E_fact(t) - T * H_style(t) (0 byte decoder at eval!).
    """

    name = "B4_OPF_FactStyle_FE"

    def __init__(self, d_model: int = 192, d_fact: int = 128, d_style: int = 64):
        super().__init__()
        self.d_model = d_model
        self.d_fact = d_fact
        self.d_style = d_style
        self.tau_nce = 0.08
        self.temp_T = 0.06
        self.score_mode = "free_energy"  # 'free_energy' | 'fact_only'

        self.encoder = ByteSpanEncoder(d_model=d_model)
        Q, _ = torch.linalg.qr(torch.randn(d_model, d_model))
        self.P_orth = nn.Parameter(Q)

        self.fact_up = nn.Linear(d_fact, d_model, bias=False)
        self.bos_fwd = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_bwd = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fwd_layers = nn.ModuleList([PureDPSpanBlock(d_model=d_model, d_ff=384) for _ in range(3)])
        self.bwd_layers = nn.ModuleList([PureDPSpanBlock(d_model=d_model, d_ff=384) for _ in range(3)])
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)

        self.pred_fact = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_fact))
        self.pred_style = nn.Linear(d_model, 2 * d_style)
        self.recon_dec = ConditionalByteSpanDecoder(d_cond=d_model, d_dec=96)

    def count_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("recon_dec."))

    def split_opf(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        proj = torch.matmul(x.float(), self.P_orth.float())
        z_fact = proj[..., : self.d_fact]
        z_style = proj[..., self.d_fact :]
        gram = self.P_orth.float().T @ self.P_orth.float()
        eye = torch.eye(self.d_model, device=x.device, dtype=torch.float32)
        l_orth = (gram - eye).pow(2).sum() / float(self.d_model)
        return z_fact, z_style, l_orth

    def _loo_fact_ctx(self, z_fact: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, S, _ = z_fact.shape
        x_f = self.fact_up(z_fact.to(self.fact_up.weight.dtype))
        vf = valid_mask.unsqueeze(-1).to(x_f.dtype)
        xm = x_f * vf
        hf = torch.cat([self.bos_fwd.expand(B, 1, -1), xm[:, :-1, :]], dim=1)
        for blk in self.fwd_layers:
            hf, _ = blk(hf)
        xr = torch.flip(xm, dims=[1])
        hb = torch.cat([self.eos_bwd.expand(B, 1, -1), xr[:, :-1, :]], dim=1)
        for blk in self.bwd_layers:
            hb, _ = blk(hb)
        hb = torch.flip(hb, dims=[1])
        return self.norm_f(self.fuse(torch.cat([hf, hb], dim=-1)))

    def forward_components(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.encoder(tokens)
        z_fact, z_style, l_orth = self.split_opf(x)
        c_fact = self._loo_fact_ctx(z_fact, valid_mask)
        hat_fact = F.normalize(self.pred_fact(c_fact).float(), dim=-1, eps=1e-6)
        tgt_fact = F.normalize(z_fact, dim=-1, eps=1e-6)
        e_fact = 1.0 - (hat_fact * tgt_fact).sum(dim=-1)

        mu_s, logv_s = self.pred_style(c_fact).float().chunk(2, dim=-1)
        logv_s = logv_s.clamp(-4.0, 2.0)
        var_s = torch.exp(logv_s)
        nll_style = 0.5 * (((z_style.detach() - mu_s).pow(2) / var_s) + logv_s).mean(dim=-1)
        h_style = 0.5 * (1.0 + math.log(2.0 * math.pi) + logv_s).mean(dim=-1)
        return {
            "x": x, "z_fact": z_fact, "z_style": z_style, "hat_fact": hat_fact,
            "tgt_fact": tgt_fact, "l_orth": l_orth, "e_fact": e_fact,
            "nll_style": nll_style, "h_style": h_style,
        }

    def training_loss(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, S, _ = tokens.shape
        out = self.forward_components(tokens, valid_mask)
        vf = valid_mask.float()
        vm = valid_mask.reshape(-1)

        # In-batch + intra-doc InfoNCE strictly in orthogonal fact subspace
        hf_v = out["hat_fact"].reshape(B * S, self.d_fact)[vm]
        tf_v = out["tgt_fact"].reshape(B * S, self.d_fact)[vm]
        l_nce = F.cross_entropy((hf_v @ tf_v.T) / self.tau_nce, torch.arange(hf_v.size(0), device=tokens.device))

        sim_doc = torch.einsum("bid,bjd->bij", out["hat_fact"], out["tgt_fact"]) / self.tau_nce
        sim_doc = sim_doc.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        doc_labels = torch.arange(S, device=tokens.device).unsqueeze(0).expand(B, S)
        l_doc = F.cross_entropy(sim_doc.reshape(-1, S), doc_labels.reshape(-1), reduction="none").view(B, S)
        l_doc = (l_doc * vf).sum() / vf.sum().clamp(min=1.0)

        l_style = ((out["nll_style"] * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)).mean()
        std_f = torch.sqrt(out["z_fact"].reshape(-1, self.d_fact)[vm].var(dim=0) + 1e-4)
        std_s = torch.sqrt(out["z_style"].reshape(-1, self.d_style)[vm].var(dim=0) + 1e-4)
        l_var = F.relu(0.5 - std_f).mean() + F.relu(0.5 - std_s).mean()

        sub_idx = torch.randint(0, S, (B, 2), device=tokens.device)
        b_idx = torch.arange(B, device=tokens.device).unsqueeze(1).expand(B, 2)
        l_rec = self.recon_dec.span_nll(out["x"][b_idx, sub_idx], tokens[b_idx, sub_idx]).mean()

        loss = l_nce + 0.5 * l_doc + 0.15 * l_style + 0.5 * out["l_orth"] + 0.25 * l_var + 0.25 * l_rec
        return loss, {"nce": float(l_nce.item()), "doc": float(l_doc.item()), "orth": float(out["l_orth"].item()), "h_sty": float(out["h_style"].mean().item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, mask = encode_passages_tensor(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            out = self.forward_components(toks, mask)
        per = out["e_fact"] if self.score_mode == "fact_only" else (out["e_fact"] - self.temp_T * out["h_style"])
        vf = mask.float()
        tot = (per * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)
        return tot.float().cpu().tolist(), [per[b, : len(passages[b])].float().cpu().tolist() for b in range(len(passages))]


# =============================================================================
# 3. Branch #5: Non-Autoregressive Bidirectional HAMUX Canvas + FPF (0 BPTT / 0 HVP)
# =============================================================================


class B5HAMUXCanvasFPFModel(nn.Module, BaseEnergyModel):
    """
    Branch #5: Non-autoregressive bidirectional HAMUX / Energy Transformer canvas
    with exact analytical monotone Lyapunov energy (dE/dt <= 0) trained via
    Masked-Span InfoNCE + Fixed-Point Forcing (0 BPTT through K=6 relaxation steps, 0 HVP!).
    """

    name = "B5_HAMUX_Canvas_FPF"

    def __init__(self, d_model: int = 192, n_heads: int = 4, d_head: int = 48, m_hopfield: int = 512, k_relax: int = 6, max_ord_dist: int = 4):
        super().__init__()
        self.d_model = d_model
        self.H = n_heads
        self.dh = d_head
        self.M = m_hopfield
        self.k_relax = k_relax
        self.max_ord_dist = max_ord_dist
        self.beta_att = 1.0 / math.sqrt(float(d_head))
        self.tau_nce = 0.08
        self.score_mode = "combined"  # 'combined' | 'canvas_only' | 'relax_pred_only'

        self.encoder = ByteSpanEncoder(d_model=d_model)
        self.mask_vec = nn.Parameter(torch.randn(1, 1, d_model) * 0.05)
        self.pos_emb = nn.Embedding(24, d_model)

        self.W_att = nn.Parameter(torch.randn(n_heads, d_model, d_head) * (1.0 / math.sqrt(d_model)))
        self.Xi = nn.Parameter(torch.randn(m_hopfield, d_model) * (0.5 / math.sqrt(d_model)))
        self.ord_U = nn.Parameter(torch.randn(max_ord_dist, d_model, 48) * (0.4 / math.sqrt(d_model)))
        self.ord_V = nn.Parameter(torch.randn(max_ord_dist, d_model, 48) * (0.4 / math.sqrt(d_model)))

        self.out_norm = RMSNorm(d_model)
        self.pred_head = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.recon_dec = ConditionalByteSpanDecoder(d_cond=d_model, d_dec=96)

    def count_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("recon_dec."))

    def canvas_energy_and_grad(
        self,
        h: torch.Tensor,
        x_clamp: torch.Tensor,
        clamp_mask: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, D = h.shape
        vf = valid_mask.float()
        e_reg_i = 0.5 * h.pow(2).mean(dim=-1)
        g_reg = h / float(D)

        q = torch.einsum("bsd,hdk->bshk", h, self.W_att.float())
        scale = self.beta_att / math.sqrt(float(D))
        sim = torch.einsum("bihk,bjhk->bhij", q, q) * scale
        pair_v = (valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)) & (~torch.eye(S, device=h.device, dtype=torch.bool).unsqueeze(0))
        sim_m = sim.masked_fill(~pair_v.unsqueeze(1), -1e4)
        lse = torch.logsumexp(sim_m, dim=-1)
        has_nb = pair_v.any(dim=-1).unsqueeze(1).float()  # (B, 1, S)
        e_att_i = -(lse * has_nb).mean(dim=1) / (self.beta_att * math.sqrt(float(D)))
        A = F.softmax(sim_m, dim=-1) * has_nb.unsqueeze(-1)
        dq = -torch.einsum("bhij,bjhk->bihk", A + A.transpose(-1, -2), q) / float(self.H * D)
        g_att = torch.einsum("bshk,hdk->bsd", dq, self.W_att.float())

        r_hn = F.relu(torch.einsum("bsd,md->bsm", h, self.Xi.float()))
        e_hn_i = -0.5 * r_hn.pow(2).mean(dim=-1)
        g_hn = -torch.einsum("bsm,md->bsd", r_hn, self.Xi.float()) / float(self.M)

        e_ord_i = torch.zeros((B, S), device=h.device, dtype=torch.float32)
        g_ord = torch.zeros_like(h)
        max_d = min(self.max_ord_dist, S - 1)
        for d in range(1, max_d + 1):
            u_l = torch.einsum("bsd,dr->bsr", h[:, :-d, :], self.ord_U[d - 1].float())
            v_r = torch.einsum("bsd,dr->bsr", h[:, d:, :], self.ord_V[d - 1].float())
            m_pair = (valid_mask[:, :-d] & valid_mask[:, d:]).float()
            dot = (u_l * v_r).sum(dim=-1) * m_pair / float(D)
            e_ord_i[:, :-d] = e_ord_i[:, :-d] - 0.5 * dot
            e_ord_i[:, d:] = e_ord_i[:, d:] - 0.5 * dot
            g_ord[:, :-d, :] = g_ord[:, :-d, :] - torch.einsum("bsr,dr->bsd", v_r * m_pair.unsqueeze(-1), self.ord_U[d - 1].float()) / float(D)
            g_ord[:, d:, :] = g_ord[:, d:, :] - torch.einsum("bsr,dr->bsd", u_l * m_pair.unsqueeze(-1), self.ord_V[d - 1].float()) / float(D)

        alpha_c = 2.0
        diff_c = (h - x_clamp) * clamp_mask.unsqueeze(-1)
        e_clamp_i = 0.5 * alpha_c * diff_c.pow(2).mean(dim=-1)
        g_clamp = (alpha_c / float(D)) * diff_c

        per_span = (e_reg_i + e_att_i + e_hn_i + e_ord_i + e_clamp_i) * vf
        return per_span.sum(dim=-1), per_span, (g_reg + g_att + g_hn + g_ord + g_clamp) * vf.unsqueeze(-1)

    def relax_canvas(
        self,
        h0: torch.Tensor,
        x_clamp: torch.Tensor,
        clamp_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        n_steps: int,
        eta: float = 0.35,
        fpf_no_grad_prefix: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[float]]:
        hist: list[float] = []
        h = h0.float()
        x_c = x_clamp.float()
        cm = clamp_mask.float()

        if fpf_no_grad_prefix and n_steps > 1:
            with torch.no_grad():
                h_cur = h.detach()
                e_cur, _, g_cur = self.canvas_energy_and_grad(h_cur, x_c.detach(), cm, valid_mask)
                hist.append(float(e_cur.mean().item()))
                for _ in range(n_steps - 1):
                    h_next = h_cur - eta * g_cur
                    e_next, _, g_next = self.canvas_energy_and_grad(h_next, x_c.detach(), cm, valid_mask)
                    acc = (e_next <= e_cur + 1e-5).view(-1, 1, 1)
                    h_cur = torch.where(acc, h_next, h_cur)
                    e_cur = torch.where(acc.view(-1), e_next, e_cur)
                    g_cur = torch.where(acc, g_next, g_cur)
                    hist.append(float(e_cur.mean().item()))
            h_fpf = h_cur.detach()
            _, _, g_f = self.canvas_energy_and_grad(h_fpf, x_c, cm, valid_mask)
            h_final = h_fpf - eta * g_f
            e_end, per_end, _ = self.canvas_energy_and_grad(h_final, x_c, cm, valid_mask)
            hist.append(float(e_end.mean().item()))
            return h_final, e_end, per_end, hist

        e_cur, per_cur, g_cur = self.canvas_energy_and_grad(h, x_c, cm, valid_mask)
        hist.append(float(e_cur.mean().item()))
        for _ in range(n_steps):
            h_next = h - eta * g_cur
            e_next, per_next, g_next = self.canvas_energy_and_grad(h_next, x_c, cm, valid_mask)
            acc = (e_next <= e_cur + 1e-5).view(-1, 1, 1)
            h = torch.where(acc, h_next, h)
            e_cur = torch.where(acc.view(-1), e_next, e_cur)
            per_cur = torch.where(acc.view(-1, 1), per_next, per_cur)
            g_cur = torch.where(acc, g_next, g_cur)
            hist.append(float(e_cur.mean().item()))
        return h, e_cur, per_cur, hist

    def training_loss(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, S, _ = tokens.shape
        x = self.encoder(tokens)
        pos = self.pos_emb(torch.arange(S, device=tokens.device).clamp(max=23)).unsqueeze(0)
        x_pos = x + pos

        is_masked = (torch.rand((B, S), device=tokens.device) < 0.25) & valid_mask
        none_m = is_masked.sum(dim=-1) == 0
        if none_m.any():
            for b in none_m.nonzero(as_tuple=False).squeeze(-1).tolist():
                is_masked[b, int(torch.randint(0, max(1, int(valid_mask[b].sum().item())), (1,)).item())] = True

        clamp_mask = (valid_mask & (~is_masked)).float()
        h0 = torch.where(is_masked.unsqueeze(-1), self.mask_vec + pos, x_pos)
        h_fin, e_fin, _, _ = self.relax_canvas(h0, x_pos, clamp_mask, valid_mask, n_steps=self.k_relax, eta=0.35, fpf_no_grad_prefix=True)

        pred = F.normalize(self.pred_head(self.out_norm(h_fin.to(x.dtype))).float(), dim=-1, eps=1e-6)
        tgt = F.normalize(x.float(), dim=-1, eps=1e-6)

        # Masked-span InfoNCE against all valid batch spans + intra-document spans
        m_flat = is_masked.reshape(-1)
        all_v = valid_mask.reshape(-1)
        p_m = pred.reshape(B * S, self.d_model)[m_flat]
        t_pool = tgt.reshape(B * S, self.d_model)[all_v]
        labels = (torch.cumsum(all_v.long(), dim=0) - 1)[m_flat]
        l_nce = F.cross_entropy((p_m @ t_pool.T) / self.tau_nce, labels)

        sim_doc = torch.einsum("bid,bjd->bij", pred, tgt) / self.tau_nce
        sim_doc = sim_doc.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        doc_labels = torch.arange(S, device=tokens.device).unsqueeze(0).expand(B, S)
        l_doc = F.cross_entropy(sim_doc.reshape(-1, S), doc_labels.reshape(-1), reduction="none").view(B, S)
        l_doc = (l_doc * is_masked.float()).sum() / is_masked.float().sum().clamp(min=1.0)

        # Explicit Lyapunov energy calibration on clean vs rolled passage
        perm_s = torch.roll(torch.arange(S, device=tokens.device), shifts=max(1, S // 2))
        x_swap = x[:, perm_s, :] + pos
        e_clean_raw, _, _ = self.canvas_energy_and_grad(x_pos.float(), x_pos.float(), valid_mask.float(), valid_mask)
        e_swap_raw, _, _ = self.canvas_energy_and_grad(x_swap.float(), x_swap.float(), valid_mask.float(), valid_mask)
        l_ec = F.softplus(0.5 + (e_clean_raw - e_swap_raw) / float(S)).mean()

        sub_idx = torch.randint(0, S, (B, 2), device=tokens.device)
        b_idx = torch.arange(B, device=tokens.device).unsqueeze(1).expand(B, 2)
        l_rec = self.recon_dec.span_nll(x[b_idx, sub_idx], tokens[b_idx, sub_idx]).mean()

        loss = l_nce + 0.5 * l_doc + 0.3 * l_ec + 0.25 * l_rec
        return loss, {"nce": float(l_nce.item()), "doc": float(l_doc.item()), "ec": float(l_ec.item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, mask = encode_passages_tensor(passages, dev)
        B, S, _ = toks.shape
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            x = self.encoder(toks)
            pos = self.pos_emb(torch.arange(S, device=dev).clamp(max=23)).unsqueeze(0)
            x_pos = x + pos
            tgt = F.normalize(x.float(), dim=-1, eps=1e-6)

            _, _, per_canvas, _ = self.relax_canvas(x_pos, x_pos, mask.float(), mask, n_steps=4, eta=0.30, fpf_no_grad_prefix=False)

            x_rep = x_pos.unsqueeze(1).expand(B, S, S, self.d_model).reshape(B * S, S, self.d_model)
            m_rep = mask.unsqueeze(1).expand(B, S, S).reshape(B * S, S)
            diag_m = torch.eye(S, device=dev, dtype=torch.bool).unsqueeze(0).expand(B, S, S).reshape(B * S, S)
            h0_rep = torch.where(diag_m.unsqueeze(-1), self.mask_vec + pos.expand(B * S, S, self.d_model), x_rep)
            h_fin_rep, _, _, _ = self.relax_canvas(h0_rep, x_rep, (m_rep & (~diag_m)).float(), m_rep, n_steps=self.k_relax, eta=0.35, fpf_no_grad_prefix=False)
            d_idx = torch.arange(S, device=dev)
            h_diag = h_fin_rep.view(B, S, S, self.d_model)[:, d_idx, d_idx, :]
            pred = F.normalize(self.pred_head(self.out_norm(h_diag.to(x.dtype))).float(), dim=-1, eps=1e-6)
            per_relax = 1.0 - (pred * tgt).sum(dim=-1)

        if self.score_mode == "canvas_only":
            per = per_canvas
        elif self.score_mode == "relax_pred_only":
            per = per_relax
        else:
            per = per_relax + 0.35 * per_canvas
        vf = mask.float()
        tot = (per * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)
        return tot.float().cpu().tolist(), [per[b, : len(passages[b])].float().cpu().tolist() for b in range(len(passages))]
