"""
Wave 3 Models for SemEnergyBench (Unified Pure Semantic-Space Energy Interface):
  - B7_MeaningFolding_CRAM: AlphaFold-style 1-pass predictor of 4 universal semantic
    constraint potentials (Entity/Coref, Antisymmetric Causal Order, Polarity/Contradiction,
    State Conservation) + parameter-free Classical CRAM Global Folder (timeline folding +
    Ising/Potts frustration relaxation + triangle transitivity, 0 BPTT).
    Scored 100% by pure Classical CRAM Folding Frustration (0 byte decoder at eval!).
  - B8_Unification_Engram: Compiler type-unification (pre_i, post_i, anti_i) + sparse
    byte-3gram hashed Paid-Axiom Engram Bank (c_axiom >= 0.25, Occam's razor!).
    Scored 100% by pure Unification + Paid-Axiom Energy (0 byte decoder at eval!).
Both share `make_generic_neighbors` (exact data match to C3_Backprop_Discrim!).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite.primitives import PAD_ID, RMSNorm

from .bench import BaseEnergyModel
from .common import (
    ByteSpanEncoder,
    ConditionalByteSpanDecoder,
    encode_passages_tensor,
    make_generic_neighbors,
)

# =============================================================================
# 1. Branch #7: Meaning Folding (4 Universal Semantic Invariants + Classical CRAM Folder)
# =============================================================================


class B7MeaningFoldingCRAMModel(nn.Module, BaseEnergyModel):
    name = "B7_MeaningFolding_CRAM"

    def __init__(self, d_model: int = 192, d_pot: int = 96):
        super().__init__()
        self.d_model = d_model
        self.d_pot = d_pot

        self.encoder = ByteSpanEncoder(d_model=d_model)
        # Training-only byte recon anchor keeping encoder sharp on digits/entities/negation
        self.recon_dec = ConditionalByteSpanDecoder(d_cond=d_model, d_dec=96)

        # Strictly position-free local span projections for the 4 universal invariant potentials!
        self.ent_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_pot))
        self.ord_src = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_pot))
        self.ord_dst = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_pot))
        self.pol_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_pot))
        self.pol_mlp = nn.Sequential(nn.Linear(3 * d_pot, d_pot), nn.SiLU(), nn.Linear(d_pot, 1))
        self.cons_src = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_pot))
        self.cons_dst = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_pot))
        self.ent_bias = nn.Parameter(torch.tensor(0.0))
        self.cons_bias = nn.Parameter(torch.tensor(0.0))

    def count_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("recon_dec."))

    def predict_4_potentials(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        B, S, _ = x.shape
        inv_s = 1.0 / math.sqrt(float(self.d_pot))

        # 1. Symmetric Entity/Coref P_ent(i, j) in (0, 1)
        ue = F.normalize(self.ent_proj(x).float(), dim=-1, eps=1e-6)
        ent_logits = torch.einsum("bid,bjd->bij", ue, ue) * 4.0 + self.ent_bias
        p_ent = torch.sigmoid(ent_logits)

        # 2. STRICTLY Antisymmetric Temporal/Causal Order O_dir(i, j) = -O_dir(j, i) in (-1, 1)
        os_ = self.ord_src(x).float()
        od_ = self.ord_dst(x).float()
        raw_ord = torch.einsum("bid,bjd->bij", os_, od_) * inv_s
        ord_logits = raw_ord - raw_ord.transpose(-1, -2)
        o_dir = torch.tanh(ord_logits)

        # 3. Symmetric Polarity / Agreement-Contradiction C_pol(i, j) in (-1, 1)
        up = F.normalize(self.pol_proj(x).float(), dim=-1, eps=1e-6)
        ui = up.unsqueeze(2).expand(B, S, S, self.d_pot)
        uj = up.unsqueeze(1).expand(B, S, S, self.d_pot)
        pol_logits = self.pol_mlp(torch.cat([ui + uj, ui * uj, (ui - uj).abs()], dim=-1)).squeeze(-1)
        pol_logits = 0.5 * (pol_logits + pol_logits.transpose(-1, -2))
        c_pol = torch.tanh(pol_logits)

        # 4. Directional State/Quantity Continuation Link Q_cons(i, j) in (0, 1)
        cs = F.normalize(self.cons_src(x).float(), dim=-1, eps=1e-6)
        cd = F.normalize(self.cons_dst(x).float(), dim=-1, eps=1e-6)
        cons_logits = torch.einsum("bid,bjd->bij", cs, cd) * 4.0 + self.cons_bias
        q_cons = torch.sigmoid(cons_logits)

        return {
            "ent_logits": ent_logits, "p_ent": p_ent,
            "ord_logits": ord_logits, "o_dir": o_dir,
            "pol_logits": pol_logits, "c_pol": c_pol,
            "cons_logits": cons_logits, "q_cons": q_cons,
        }

    @staticmethod
    @torch.no_grad()
    def classical_cram_fold(pots: dict[str, torch.Tensor], valid_mask: torch.Tensor, n_steps: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
        p_ent = pots["p_ent"].float()
        o_dir = pots["o_dir"].float()
        c_pol = pots["c_pol"].float()
        q_cons = pots["q_cons"].float()
        B, S, _ = p_ent.shape
        dev = p_ent.device

        vf = valid_mask.float()
        pair_v = (valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)) & (~torch.eye(S, device=dev, dtype=torch.bool).unsqueeze(0))
        pv = pair_v.float()
        idx = torch.arange(S, device=dev)
        upper = (idx.unsqueeze(1) < idx.unsqueeze(0)).float().unsqueeze(0) * pv

        # (a) 1D Causal Timeline Folding
        tau = torch.linspace(-1.0, 1.0, steps=S, device=dev).unsqueeze(0).expand(B, S).clone()
        for _ in range(n_steps):
            dt = tau.unsqueeze(1) - tau.unsqueeze(2)
            sig = torch.sigmoid(4.0 * (0.35 - dt * o_dir)) * pv
            g_tau = (sig * o_dir).sum(dim=-1) / pv.sum(dim=-1).clamp(min=1.0)
            tau = tau - 0.25 * g_tau
            tau = (tau - (tau * vf).sum(dim=-1, keepdim=True) / vf.sum(dim=-1, keepdim=True).clamp(min=1.0)) * vf

        dt_obs = tau.unsqueeze(1) - tau.unsqueeze(2)
        ord_viol = (F.relu(-o_dir) + 0.5 * F.relu(-dt_obs)) * upper
        e_ord_span = (ord_viol.sum(dim=-1) + ord_viol.sum(dim=-2)) / pv.sum(dim=-1).clamp(min=1.0)

        # (b) Classical CRAM Ising/Potts Spin Folding
        q_sym = 0.5 * (q_cons + q_cons.transpose(-1, -2))
        J = (p_ent * c_pol + 0.4 * (q_sym - 0.5)) * pv
        J = 0.5 * (J + J.transpose(-1, -2))
        s = torch.ones((B, S), device=dev) * 0.5 * vf
        for _ in range(n_steps):
            field = torch.einsum("bij,bj->bi", J, s) / pv.sum(dim=-1).clamp(min=1.0)
            s = torch.tanh(2.5 * (field + 0.15)) * vf
        field_fin = torch.einsum("bij,bj->bi", J, s) / pv.sum(dim=-1).clamp(min=1.0)
        e_spin_span = (-s * field_fin + 0.5 * F.relu(-s)) * vf

        # (c) AlphaFold-style Exact Triangle Transitivity Frustration
        o_pos = F.relu(o_dir) * pv
        tri_ord = torch.einsum("bij,bjk->bik", o_pos, o_pos) / vf.sum(dim=-1).view(B, 1, 1).clamp(min=1.0)
        tri_viol = F.relu(tri_ord - o_dir) * pv
        e_tri_span = 0.5 * (tri_viol.sum(dim=-1) + tri_viol.sum(dim=-2)) / pv.sum(dim=-1).clamp(min=1.0)

        # (d) Adjacent State Continuation Link Energy
        e_cons_span = torch.zeros((B, S), device=dev)
        if S > 1:
            adj_v = (valid_mask[:, :-1] & valid_mask[:, 1:]).float()
            idx_a = torch.arange(S - 1, device=dev)
            gap = (1.0 - q_cons[:, idx_a, idx_a + 1]) * adj_v
            e_cons_span[:, :-1] += 0.5 * gap
            e_cons_span[:, 1:] += 0.5 * gap

        per_span = (1.2 * e_ord_span + 1.5 * e_spin_span + 0.6 * e_tri_span + 1.0 * e_cons_span) * vf
        tot = per_span.sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)
        return tot, per_span

    def training_loss(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, S, _ = tokens.shape
        x = self.encoder(tokens)
        pots = self.predict_4_potentials(x)

        pair_v = (valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)) & (~torch.eye(S, device=tokens.device, dtype=torch.bool).unsqueeze(0))
        idx = torch.arange(S, device=tokens.device)
        upper = (idx.unsqueeze(1) < idx.unsqueeze(0)).unsqueeze(0) & pair_v

        l_ord = F.binary_cross_entropy_with_logits(pots["ord_logits"][upper], torch.ones(int(upper.sum().item()), device=tokens.device))

        adj = (idx.unsqueeze(0) == idx.unsqueeze(1) + 1).unsqueeze(0) & pair_v
        non_adj = pair_v & (~adj)
        l_cons = 0.5 * (
            F.binary_cross_entropy_with_logits(pots["cons_logits"][adj], torch.ones(int(adj.sum().item()), device=tokens.device))
            + F.binary_cross_entropy_with_logits(pots["cons_logits"][non_adj], torch.zeros(int(non_adj.sum().item()), device=tokens.device))
        )

        neg_toks, _, site_mask = make_generic_neighbors(tokens, valid_mask)
        x_neg = self.encoder(neg_toks)
        pots_neg = self.predict_4_potentials(x_neg)

        l_ent_pos = F.binary_cross_entropy_with_logits(pots["ent_logits"][pair_v], torch.ones(int(pair_v.sum().item()), device=tokens.device))
        l_pol_pos = F.binary_cross_entropy_with_logits(pots["pol_logits"][pair_v], torch.ones(int(pair_v.sum().item()), device=tokens.device))

        x_shift = torch.roll(x, shifts=1, dims=0)
        ue1 = F.normalize(self.ent_proj(x).float(), dim=-1, eps=1e-6)
        ue2 = F.normalize(self.ent_proj(x_shift).float(), dim=-1, eps=1e-6)
        ent_cross = torch.einsum("bid,bjd->bij", ue1, ue2) * 4.0 + self.ent_bias
        l_ent_neg = F.binary_cross_entropy_with_logits(ent_cross[pair_v], torch.zeros(int(pair_v.sum().item()), device=tokens.device))

        touch_fault = (site_mask.unsqueeze(1) + site_mask.unsqueeze(2) > 0.5) & pair_v
        l_pol_neg = (
            F.binary_cross_entropy_with_logits(pots_neg["pol_logits"][touch_fault], torch.zeros(int(touch_fault.sum().item()), device=tokens.device))
            if touch_fault.any()
            else torch.zeros((), device=tokens.device)
        )

        sub_idx = torch.randint(0, S, (B, 2), device=tokens.device)
        b_idx = torch.arange(B, device=tokens.device).unsqueeze(1).expand(B, 2)
        l_rec = self.recon_dec.span_nll(x[b_idx, sub_idx], tokens[b_idx, sub_idx]).mean()

        loss = 0.8 * l_ord + 0.6 * l_cons + 0.5 * (l_ent_pos + l_ent_neg) + 0.7 * (l_pol_pos + l_pol_neg) + 0.25 * l_rec
        return loss, {"ord": float(l_ord.item()), "cons": float(l_cons.item()), "pol": float((l_pol_pos + l_pol_neg).item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, mask = encode_passages_tensor(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            x = self.encoder(toks)
            pots = self.predict_4_potentials(x)
            e_tot, e_per = self.classical_cram_fold(pots, mask, n_steps=12)
        return e_tot.float().cpu().tolist(), [e_per[b, : len(passages[b])].float().cpu().tolist() for b in range(len(passages))]


# =============================================================================
# 2. Branch #8: Type-Unification (pre, post, anti) + Paid-Axiom Engram Bank
# =============================================================================


class PaidAxiomEngramBank(nn.Module):
    def __init__(self, n_buckets: int = 2048, d_sig: int = 128, n_heads: int = 4):
        super().__init__()
        self.n_buckets = n_buckets
        self.d_sig = d_sig
        self.n_heads = n_heads
        self.tables = nn.Parameter(torch.randn(n_heads, n_buckets, d_sig) * 0.15)
        self.log_axiom_cost = nn.Parameter(torch.tensor(-0.7))
        self.register_buffer("h_primes", torch.tensor([[131, 137, 149], [193, 197, 199], [257, 263, 269], [311, 313, 317]], dtype=torch.int64))

    def lookup(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, L = tokens.shape
        flat = tokens.reshape(B * S, L).to(torch.int64)
        valid3 = (flat[:, :-2] != PAD_ID) & (flat[:, 1:-1] != PAD_ID) & (flat[:, 2:] != PAD_ID)
        v_cnt = valid3.float().sum(dim=-1, keepdim=True).clamp(min=1.0)

        ax_heads: list[torch.Tensor] = []
        for h in range(self.n_heads):
            p0, p1, p2 = self.h_primes[h, 0], self.h_primes[h, 1], self.h_primes[h, 2]
            bkt = (flat[:, :-2] * p0 + flat[:, 1:-1] * p1 + flat[:, 2:] * p2).remainder(self.n_buckets)
            emb = F.embedding(bkt, self.tables[h])
            pooled = (emb * valid3.unsqueeze(-1).to(emb.dtype)).sum(dim=1) / v_cnt.to(emb.dtype)
            ax_heads.append(F.normalize(pooled.float(), dim=-1, eps=1e-6))

        axioms = torch.stack(ax_heads, dim=1).view(B, S, self.n_heads, self.d_sig)
        c_axiom = 0.25 + F.softplus(self.log_axiom_cost.float())
        return axioms, c_axiom


class B8UnificationEngramModel(nn.Module, BaseEnergyModel):
    name = "B8_Unification_Engram"

    def __init__(self, d_model: int = 192, d_sig: int = 128):
        super().__init__()
        self.d_model = d_model
        self.d_sig = d_sig
        self.encoder = ByteSpanEncoder(d_model=d_model)
        self.recon_dec = ConditionalByteSpanDecoder(d_cond=d_model, d_dec=96)

        self.pre_head = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_sig))
        self.post_head = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_sig))
        self.anti_head = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_sig))
        self.engram_axioms = PaidAxiomEngramBank(n_buckets=2048, d_sig=d_sig, n_heads=4)
        self.tau_softmin = 0.15

    def count_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("recon_dec."))

    def compute_unification_energy(self, tokens: torch.Tensor, x: torch.Tensor, valid_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        B, S, _ = x.shape
        dev = x.device
        vf = valid_mask.float()

        pre = F.normalize(self.pre_head(x).float(), dim=-1, eps=1e-6)
        post = F.normalize(self.post_head(x).float(), dim=-1, eps=1e-6)
        anti = F.normalize(self.anti_head(x).float(), dim=-1, eps=1e-6)

        cost_mat = 1.0 - torch.einsum("bid,bjd->bij", post, pre)
        idx = torch.arange(S, device=dev)
        strict_past = (idx.unsqueeze(1) < idx.unsqueeze(0)).unsqueeze(0) & valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
        cost_past = cost_mat.masked_fill(~strict_past, 1e4)
        has_past = strict_past.any(dim=1)
        d_ctx_past = -self.tau_softmin * torch.logsumexp(-cost_past / self.tau_softmin, dim=1)
        d_ctx_past = torch.where(has_past, d_ctx_past, torch.full_like(d_ctx_past, 2.0))

        axioms, c_axiom = self.engram_axioms.lookup(tokens)
        ax_cost = 1.0 - torch.einsum("bsd,bshd->bsh", pre, axioms)
        d_ax = c_axiom + (-self.tau_softmin * torch.logsumexp(-ax_cost / self.tau_softmin, dim=-1))

        pair_choice = torch.stack([d_ctx_past, d_ax], dim=-1)
        e_pre = -self.tau_softmin * torch.logsumexp(-pair_choice / self.tau_softmin, dim=-1)
        axiom_pull = (d_ax < d_ctx_past).float() * has_past.float()

        has_future = strict_past.any(dim=2)
        cost_fut = cost_mat.masked_fill(~strict_past, 1e4)
        d_ctx_fut = -self.tau_softmin * torch.logsumexp(-cost_fut / self.tau_softmin, dim=2)
        e_fut = torch.where(has_future, d_ctx_fut, torch.zeros_like(d_ctx_fut))

        clash_mat = F.relu(torch.einsum("bid,bjd->bij", post, anti)) * strict_past.float()
        e_contra = clash_mat.max(dim=1).values

        per_span = (e_pre + 0.4 * e_fut + 0.8 * e_contra) * vf
        tot = per_span.sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)
        return {
            "tot": tot, "per_span": per_span, "pre": pre, "post": post,
            "axiom_pull_rate": axiom_pull.sum() / has_past.float().sum().clamp(min=1.0),
        }

    def training_loss(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, S, _ = tokens.shape
        x = self.encoder(tokens)
        u_pos = self.compute_unification_energy(tokens, x, valid_mask)
        neg_toks, neg_mask, site_mask = make_generic_neighbors(tokens, valid_mask)
        x_neg = self.encoder(neg_toks)
        u_neg = self.compute_unification_energy(neg_toks, x_neg, neg_mask)

        l_clean = u_pos["tot"].mean()
        l_margin = F.softplus(0.6 + (u_pos["tot"] - u_neg["tot"]) * 3.0).mean()

        has_site = site_mask.sum(dim=-1) > 0.5
        if has_site.any():
            sm = site_mask[has_site]
            um = (valid_mask[has_site].float() - sm).clamp(min=0.0)
            ef = (u_neg["per_span"][has_site] * sm).sum(dim=-1) / sm.sum(dim=-1).clamp(min=1.0)
            ec = (u_neg["per_span"][has_site] * um).sum(dim=-1) / um.sum(dim=-1).clamp(min=1.0)
            l_loc = F.softplus(0.3 + (ec - ef) * 3.0).mean()
        else:
            l_loc = torch.zeros((), device=tokens.device)

        vm = valid_mask.reshape(-1)
        pre_f = u_pos["pre"].reshape(-1, self.d_sig)[vm]
        post_f = u_pos["post"].reshape(-1, self.d_sig)[vm]
        eye = torch.eye(pre_f.size(0), device=tokens.device)
        l_spread = 0.5 * ((pre_f @ pre_f.T - eye).pow(2).mean() + (post_f @ post_f.T - eye).pow(2).mean())

        sub_idx = torch.randint(0, S, (B, 2), device=tokens.device)
        b_idx = torch.arange(B, device=tokens.device).unsqueeze(1).expand(B, 2)
        l_rec = self.recon_dec.span_nll(x[b_idx, sub_idx], tokens[b_idx, sub_idx]).mean()

        loss = 0.5 * l_clean + 0.9 * l_margin + 0.5 * l_loc + 0.3 * l_spread + 0.25 * l_rec
        return loss, {"unif": float(l_clean.item()), "marg": float(l_margin.item()), "ax_r": float(u_pos["axiom_pull_rate"].item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, mask = encode_passages_tensor(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            x = self.encoder(toks)
            u = self.compute_unification_energy(toks, x, mask)
        return u["tot"].float().cpu().tolist(), [u["per_span"][b, : len(passages[b])].float().cpu().tolist() for b in range(len(passages))]
