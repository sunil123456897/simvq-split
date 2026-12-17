"""
Shared pure-byte codec, byte-level decoder, deterministic clean training stream,
and the 3 fair control baselines (C0_Char3gram, C1_PureDP_AR, C2_PureDP_BiLM).

Zero edits to `calcite/` — imports `GatedDeltaProductLayer`, `RMSNorm`, `SwiGLU`,
and `MuonAdamWHybrid` read-only.
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from calcite.delta_product import GatedDeltaProductLayer
from calcite.optim import MuonAdamWHybrid, make_optimizer
from calcite.primitives import BOS_ID, EOS_ID, PAD_ID, RMSNorm, SwiGLU, UTF8_VOCAB_SIZE

from .bench import BaseEnergyModel, SPAN_BYTES, cuda_cleanup, encode_span_bytes

# =============================================================================
# 1. Pure-Byte Span Encoder & Conditional Byte Decoder (Shared Across Arms)
# =============================================================================


class GatedDilatedByteBlock(nn.Module):
    def __init__(self, d: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        self.norm = RMSNorm(d)
        pad = (kernel_size - 1) * dilation // 2
        self.dw = nn.Conv1d(d, d, kernel_size, padding=pad, dilation=dilation, groups=d)
        self.pw = nn.Linear(d, 2 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # x: (N, L, d), pad_mask: (N, L) float 1=valid, 0=pad
        h = self.norm(x) * pad_mask.unsqueeze(-1)
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        a, g = self.pw(h).chunk(2, dim=-1)
        h = a * F.silu(g)
        return x + self.out(h) * pad_mask.unsqueeze(-1)


class ByteSpanEncoder(nn.Module):
    """
    Pure raw UTF-8 byte encoder: (B, S, L) -> (B, S, d_model).
    Uses 3 gated dilated conv blocks + 4 learned attention pooling queries
    so entity names, digits, and negations stay sharply separated.
    """

    def __init__(self, d_model: int = 192, d_byte: int = 96, n_queries: int = 4):
        super().__init__()
        self.d_model = d_model
        self.d_byte = d_byte
        self.n_queries = n_queries
        self.emb = nn.Embedding(UTF8_VOCAB_SIZE, d_byte, padding_idx=PAD_ID)
        self.blocks = nn.ModuleList([
            GatedDilatedByteBlock(d_byte, kernel_size=5, dilation=1),
            GatedDilatedByteBlock(d_byte, kernel_size=5, dilation=2),
            GatedDilatedByteBlock(d_byte, kernel_size=5, dilation=4),
        ])
        self.norm = RMSNorm(d_byte)
        self.pool_q = nn.Parameter(torch.randn(n_queries, d_byte) * (d_byte ** -0.5))
        self.proj = nn.Linear(n_queries * d_byte, d_model, bias=False)
        self.out_norm = RMSNorm(d_model)

    def forward(self, span_tokens: torch.Tensor) -> torch.Tensor:
        # span_tokens: (B, S, L) long
        B, S, L = span_tokens.shape
        flat = span_tokens.reshape(B * S, L)
        valid = (flat != PAD_ID).to(torch.float32)  # (N, L)
        h = self.emb(flat)
        for blk in self.blocks:
            h = blk(h, valid)
        h = self.norm(h)
        # Attention pooling with n_queries
        scores = torch.einsum("nld,qd->nql", h, self.pool_q) * (self.d_byte ** -0.5)
        scores = scores.masked_fill(valid.unsqueeze(1) < 0.5, -1e4)
        attn = F.softmax(scores, dim=-1)
        pooled = torch.einsum("nql,nld->nqd", attn, h).reshape(B * S, self.n_queries * self.d_byte)
        out = self.out_norm(self.proj(pooled))
        # Zero out completely padded spans
        span_valid = (valid.sum(dim=-1, keepdim=True) > 0.5).to(out.dtype)
        return (out * span_valid).reshape(B, S, self.d_model)


class CausalByteConvBlock(nn.Module):
    def __init__(self, d: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.norm = RMSNorm(d)
        self.dw = nn.Conv1d(d, d, kernel_size, dilation=dilation, groups=d)
        self.pw = nn.Linear(d, 2 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h = F.pad(h, (self.pad, 0))
        h = self.dw(h).transpose(1, 2)
        a, g = self.pw(h).chunk(2, dim=-1)
        return x + self.out(a * F.silu(g))


class ConditionalByteSpanDecoder(nn.Module):
    """
    Fast strictly-causal byte-level GRU decoder conditioned on a span context vector c_t:
      - Hidden state h_0 = tanh(cond_to_h0(c_t)) + per-step FiLM/additive cond projection
        allows sequentially unpacking multi-entity bindings (subject, object, room, number)
        at arbitrary byte offsets!
      - Supports 15% null-context training (`drop_ctx_prob`) so `span_neg_pmi(cond, tokens)`
        computes exact `-PMI(s_t; ctx) = NLL(s_t | ctx) - NLL(s_t | 0)`, canceling
        unconditional byte spelling rarity and OOD vocabulary shift!
    """

    def __init__(self, d_cond: int = 192, d_dec: int = 128):
        super().__init__()
        self.d_dec = d_dec
        self.emb = nn.Embedding(UTF8_VOCAB_SIZE, d_dec, padding_idx=PAD_ID)
        self.cond_to_h0 = nn.Linear(d_cond, d_dec, bias=True)
        self.cond_to_in = nn.Linear(d_cond, d_dec, bias=False)
        self.gru = nn.GRU(d_dec, d_dec, num_layers=1, batch_first=True)
        self.norm = RMSNorm(d_dec)
        self.lm_head = nn.Linear(d_dec, UTF8_VOCAB_SIZE, bias=False)

    def _forward_logits(self, cond: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
        # cond: (N, d_cond), x_in: (N, L-1)
        h0 = torch.tanh(self.cond_to_h0(cond)).unsqueeze(0).contiguous()  # (1, N, d_dec)
        c_in = self.cond_to_in(cond).unsqueeze(1)  # (N, 1, d_dec)
        inp = self.emb(x_in) + 0.5 * c_in
        out, _ = self.gru(inp, h0)
        return self.lm_head(self.norm(out))

    def span_nll(self, cond: torch.Tensor, span_tokens: torch.Tensor, drop_ctx_prob: float = 0.0) -> torch.Tensor:
        """
        cond: (B, S, d_cond)
        span_tokens: (B, S, L) long
        Returns per-span mean byte NLL in nats: (B, S) float32.
        """
        B, S, L = span_tokens.shape
        x_in = span_tokens[:, :, :-1].reshape(B * S, L - 1)
        y_tgt = span_tokens[:, :, 1:].reshape(B * S, L - 1)
        c_flat = cond.reshape(B * S, -1)
        if drop_ctx_prob > 0.0 and self.training:
            keep = (torch.rand((B * S, 1), device=cond.device) >= drop_ctx_prob).to(c_flat.dtype)
            c_flat = c_flat * keep

        logits = self._forward_logits(c_flat, x_in)
        loss_tok = F.cross_entropy(
            logits.reshape(-1, UTF8_VOCAB_SIZE).float(),
            y_tgt.reshape(-1),
            ignore_index=PAD_ID,
            reduction="none",
        ).reshape(B * S, L - 1)
        valid = (y_tgt != PAD_ID).float()
        denom = valid.sum(dim=-1).clamp(min=1.0)
        per_span = (loss_tok * valid).sum(dim=-1) / denom
        return per_span.reshape(B, S)

    def span_neg_pmi(self, cond: torch.Tensor, span_tokens: torch.Tensor) -> torch.Tensor:
        """
        Exact Excess Contextual Energy = NLL(s_t | cond) - NLL(s_t | 0) = -PMI(s_t; cond).
        Cancels 100% of unconditional byte spelling rarity, length bias & OOD vocab shift!
        """
        nll_cond = self.span_nll(cond, span_tokens, drop_ctx_prob=0.0)
        nll_null = self.span_nll(torch.zeros_like(cond), span_tokens, drop_ctx_prob=0.0)
        return nll_cond - nll_null


# =============================================================================
# 2. PureDP Block Wrapper (Reusing calcite.delta_product.GatedDeltaProductLayer)
# =============================================================================


class PureDPSpanBlock(nn.Module):
    def __init__(self, d_model: int = 192, n_heads: int = 4, head_dim: int = 32, n_h: int = 4, d_ff: int = 512):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.dp = GatedDeltaProductLayer(
            d_model=d_model,
            mem_heads=n_heads,
            mem_dim=head_dim,
            n_h=n_h,
            alpha_rank=16,
            out_gate_rank=16,
        )
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.dp(self.norm1(x))
        u = self.dp.last_write_surprise
        if u is None:
            u = torch.zeros(x.shape[0], x.shape[1], device=x.device, dtype=x.dtype)
        x = x + y
        x = x + self.mlp(self.norm2(x))
        return x, u


# =============================================================================
# 3. Deterministic Clean Batch Sampler (Identical Stream Across All Arms)
# =============================================================================


def encode_passages_tensor(
    passages: list[list[str]],
    device: torch.device,
    max_len: int = SPAN_BYTES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packs variable-length list of span-lists into (B, S_max, max_len) + valid_mask (B, S_max)."""
    B = len(passages)
    S_max = max(len(p) for p in passages)
    arr = np.zeros((B, S_max, max_len), dtype=np.int64)
    mask = np.zeros((B, S_max), dtype=np.bool_)
    for b, p in enumerate(passages):
        for s, txt in enumerate(p):
            arr[b, s] = encode_span_bytes(txt, max_len=max_len)
            mask[b, s] = True
    return torch.from_numpy(arr).to(device), torch.from_numpy(mask).to(device)


class CleanTrainingStream:
    """
    Deterministic, strictly CLEAN training stream (60% real multidomain prose, 40% clean BeliefRev).
    Zero test corruptions, zero contradiction labels, bit-identical across all arms for same seed!
    Pre-encodes all training spans into CPU uint16 tensors once so GPU training is bottleneck-free.
    """

    def __init__(self, bench: dict[str, Any], seed: int = 2026):
        self.seed = seed
        self.prose_list: list[list[str]] = bench["train_prose"]
        self.belief_list: list[list[str]] = [ep["clean_spans"] for ep in bench["belief_train"]]

        # Pre-encode into fast numpy arrays
        self.prose_arr = np.zeros((len(self.prose_list), 8, SPAN_BYTES), dtype=np.uint16)
        for i, p in enumerate(self.prose_list):
            for s, txt in enumerate(p[:8]):
                self.prose_arr[i, s] = encode_span_bytes(txt, SPAN_BYTES)

        self.belief_max_s = max(len(p) for p in self.belief_list)
        self.belief_arr = np.zeros((len(self.belief_list), self.belief_max_s, SPAN_BYTES), dtype=np.uint16)
        self.belief_mask = np.zeros((len(self.belief_list), self.belief_max_s), dtype=np.bool_)
        for i, p in enumerate(self.belief_list):
            for s, txt in enumerate(p):
                self.belief_arr[i, s] = encode_span_bytes(txt, SPAN_BYTES)
                self.belief_mask[i, s] = True

    def sample_batch(self, step: int, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Returns (tokens [B, S, L] long, valid_mask [B, S] bool, batch_digest)."""
        rng = random.Random(self.seed * 1_000_003 + step * 97 + 13)
        # Alternate or mix? Fix uniform S per batch for clean dense compute:
        # 60% prose batches (S=8), 40% clean BeliefRev batches (S=belief_max_s)
        is_prose = (step % 5) in (0, 1, 2)
        if is_prose:
            idxs = [rng.randrange(len(self.prose_arr)) for _ in range(batch_size)]
            toks = torch.from_numpy(self.prose_arr[idxs].astype(np.int64)).to(device, non_blocking=True)
            mask = torch.ones((batch_size, 8), dtype=torch.bool, device=device)
            tag = f"P:{idxs[:4]}"
        else:
            idxs = [rng.randrange(len(self.belief_arr)) for _ in range(batch_size)]
            toks = torch.from_numpy(self.belief_arr[idxs].astype(np.int64)).to(device, non_blocking=True)
            mask = torch.from_numpy(self.belief_mask[idxs]).to(device, non_blocking=True)
            tag = f"B:{idxs[:4]}"
        digest = hashlib.sha256(f"{self.seed}:{step}:{tag}".encode()).hexdigest()[:12]
        return toks, mask, digest


def make_lab_optimizer(model: nn.Module, base_lr: float = 1.2e-3, muon_lr_mult: float = 3.5, wd: float = 0.02, device: str = "cuda"):
    return make_optimizer(
        model,
        base_lr=base_lr,
        device=device,
        with_store_group=False,
        weight_decay=wd,
        muon_lr_mult=muon_lr_mult,
        ns_schedule="polar4",
    )


def cosine_wsd_lr(step: int, total_steps: int, warmup: int = 80, min_mult: float = 0.1) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    decay_start = int(0.75 * total_steps)
    if step < decay_start:
        return 1.0
    prog = float(step - decay_start) / float(max(1, total_steps - decay_start))
    return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def set_opt_lr_mult(opt: MuonAdamWHybrid, mult: float, base_lr: float = 1.2e-3) -> None:
    for pg in opt.param_groups:
        pg["lr"] = base_lr * float(pg.get("lr_mult", 1.0)) * mult


# =============================================================================
# 4. Control C0: Zero-Parameter Char3gram Baseline
# =============================================================================


class C0Char3gramControl(BaseEnergyModel):
    """
    0-parameter character 3-gram coherence control.
    Span energy = 1 - mean Jaccard/cosine similarity of span i to rest of passage
                  (plus neighbor continuity penalty).
    Total energy = mean span energy.
    """

    name = "C0_Char3gram"

    @staticmethod
    def _trigrams(s: str) -> dict[str, float]:
        s_low = " " + " ".join(s.lower().split()) + " "
        counts: dict[str, float] = {}
        for i in range(max(0, len(s_low) - 2)):
            g = s_low[i : i + 3]
            counts[g] = counts.get(g, 0.0) + 1.0
        norm = math.sqrt(sum(v * v for v in counts.values())) + 1e-8
        return {k: v / norm for k, v in counts.items()}

    @staticmethod
    def _cos(a: dict[str, float], b: dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(k, 0.0) for k, v in a.items())

    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        tots: list[float] = []
        pers: list[list[float]] = []
        for p in passages:
            vecs = [self._trigrams(s) for s in p]
            S = len(vecs)
            se: list[float] = []
            for i in range(S):
                # Mean similarity to rest + extra weight on immediate neighbors
                sim_rest = 0.0
                for j in range(S):
                    if i == j:
                        continue
                    sim_rest += self._cos(vecs[i], vecs[j])
                sim_rest /= max(1, S - 1)
                nb = 0.0
                cnt = 0
                if i > 0:
                    nb += self._cos(vecs[i], vecs[i - 1])
                    cnt += 1
                if i + 1 < S:
                    nb += self._cos(vecs[i], vecs[i + 1])
                    cnt += 1
                nb /= max(1, cnt)
                # Higher energy = less coherent
                se.append(1.0 - 0.5 * sim_rest - 0.5 * nb)
            tots.append(float(np.mean(se)))
            pers.append(se)
        return tots, pers


# =============================================================================
# 5. Control C1: PureDP Autoregressive Causal Backprop LM (~2.1M params)
# =============================================================================


class C1PureDPARModel(nn.Module, BaseEnergyModel):
    """
    Strong causal backprop control in pure semantic span space:
      - ByteSpanEncoder (with 0.25*self_recon_nll encoder-only anchor preserving exact
        digits, entities & polarity without wasting core gradients on spelling!)
      - 4x PureDP(n_h=4) -> right-shifted causal context h_t -> predicts next span x_t
        via in-document + in-batch InfoNCE (100% clean self-supervised, 0 test leaks).
      - Pure semantic energy (eval uses ZERO byte decoder!):
        span_energy_t = 1 - cos(pred(h_t), x_t) on unit sphere S^{d-1}.
    """

    name = "C1_PureDP_AR"

    def __init__(self, d_model: int = 192, n_layers: int = 4, d_ff: int = 512):
        super().__init__()
        self.d_model = d_model
        self.encoder = ByteSpanEncoder(d_model=d_model)
        self.bos_ctx = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.layers = nn.ModuleList([PureDPSpanBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.pred_head = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        # Training-only byte autoencoder anchor on encoder output x (NEVER used for scoring!)
        self.recon_dec = ConditionalByteSpanDecoder(d_cond=d_model, d_dec=96)
        self.tau_nce = 0.08

    def count_params(self) -> int:
        # Exclude training-only recon_dec from active inference param count
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("recon_dec."))

    def forward_pred_and_target(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = tokens.shape
        x = self.encoder(tokens)  # (B, S, d)
        # Strict causal shift right: pos t sees x_0 .. x_{t-1}
        h = torch.cat([self.bos_ctx.expand(B, 1, -1), x[:, :-1, :]], dim=1)
        for blk in self.layers:
            h, _ = blk(h)
        h = self.norm_f(h)
        pred = F.normalize(self.pred_head(h).float(), dim=-1, eps=1e-6)
        tgt = F.normalize(x.float(), dim=-1, eps=1e-6)
        return pred, tgt, x

    def forward_span_energies(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pred, tgt, _ = self.forward_pred_and_target(tokens, valid_mask)
        per_span = 1.0 - (pred * tgt).sum(dim=-1)  # (B, S) in [0, 2]
        vf = valid_mask.float()
        if tokens.size(1) > 1:
            vf_ctx = vf.clone()
            vf_ctx[:, 0] = 0.0
            tot = (per_span * vf_ctx).sum(dim=-1) / vf_ctx.sum(dim=-1).clamp(min=1.0)
            # Span 0 has no causal history; set to passage mean so it does not hijack localization argmax
            per_span = torch.cat([tot.unsqueeze(1), per_span[:, 1:]], dim=1)
        else:
            tot = (per_span * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)
        return tot, per_span

    def training_loss(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, S, _ = tokens.shape
        pred, tgt, x = self.forward_pred_and_target(tokens, valid_mask)
        # Exclude pos 0 from causal NCE (no prior span)
        vm = valid_mask.clone()
        if S > 1:
            vm[:, 0] = False
        vm_f = vm.reshape(-1)
        p_v = pred.reshape(B * S, self.d_model)[vm_f]
        t_all = tgt.reshape(B * S, self.d_model)
        # Global in-batch + in-document InfoNCE (all valid spans in batch as negatives)
        all_v = valid_mask.reshape(-1)
        t_pool = t_all[all_v]
        # Map each active query index in [0..B*S-1] to its index in t_pool
        pool_map = torch.cumsum(all_v.long(), dim=0) - 1
        labels = pool_map[vm_f]
        logits = (p_v @ t_pool.T) / self.tau_nce
        l_nce = F.cross_entropy(logits, labels)

        # Hard intra-document InfoNCE (must pick true t over OTHER spans of the SAME passage!)
        sim_doc = torch.einsum("bid,bjd->bij", pred, tgt) / self.tau_nce  # (B, S, S)
        sim_doc = sim_doc.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        doc_labels = torch.arange(S, device=tokens.device).unsqueeze(0).expand(B, S)
        l_doc = F.cross_entropy(sim_doc.reshape(-1, S), doc_labels.reshape(-1), reduction="none").view(B, S)
        l_doc = (l_doc * vm.float()).sum() / vm.float().sum().clamp(min=1.0)

        # Encoder-only byte reconstruction anchor (keeps digits, entities, polarity sharp!)
        # Subsample 2 spans/passage for speed
        sub_idx = torch.randint(0, S, (B, 2), device=tokens.device)
        b_idx = torch.arange(B, device=tokens.device).unsqueeze(1).expand(B, 2)
        x_sub = x[b_idx, sub_idx]
        t_sub = tokens[b_idx, sub_idx]
        l_rec = self.recon_dec.span_nll(x_sub, t_sub).mean()

        loss = l_nce + 0.5 * l_doc + 0.25 * l_rec
        return loss, {"nce": float(l_nce.item()), "doc": float(l_doc.item()), "rec": float(l_rec.item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, mask = encode_passages_tensor(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            tot, per = self.forward_span_energies(toks, mask)
        out_tot = tot.float().cpu().tolist()
        out_per = [per[b, : len(passages[b])].float().cpu().tolist() for b in range(len(passages))]
        return out_tot, out_per


# =============================================================================
# 6. Control C2: Bidirectional PureDP Masked-Span Backprop LM (~2.8M params)
# =============================================================================


class C2PureDPBiLMModel(nn.Module, BaseEnergyModel):
    """
    Strong bidirectional backprop control in pure semantic span space (exact theoretical
    twin of linear Masked PL):
      - Forward 3x PureDP (strictly s_{<t}) + Backward 3x PureDP (strictly s_{>t})
        -> c_{-t} has EXACT ZERO access to span t!
      - Trained via Leave-One-Out Masked-Span InfoNCE (in-batch + intra-doc) +
        encoder-only byte recon anchor.
      - Pure semantic energy: span_energy_t = 1 - cos(pred(c_{-t}), x_t).
    """

    name = "C2_PureDP_BiLM"

    def __init__(self, d_model: int = 192, n_layers: int = 3, d_ff: int = 384):
        super().__init__()
        self.d_model = d_model
        self.encoder = ByteSpanEncoder(d_model=d_model)
        self.bos_fwd = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_bwd = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fwd_layers = nn.ModuleList([PureDPSpanBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.bwd_layers = nn.ModuleList([PureDPSpanBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)
        self.pred_head = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.recon_dec = ConditionalByteSpanDecoder(d_cond=d_model, d_dec=96)
        self.tau_nce = 0.08

    def count_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("recon_dec."))

    def encode_leave_one_out_ctx(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        vf = valid_mask.unsqueeze(-1).to(x.dtype)
        x_masked = x * vf

        hf = torch.cat([self.bos_fwd.expand(B, 1, -1), x_masked[:, :-1, :]], dim=1)
        for blk in self.fwd_layers:
            hf, _ = blk(hf)

        x_rev = torch.flip(x_masked, dims=[1])
        hb = torch.cat([self.eos_bwd.expand(B, 1, -1), x_rev[:, :-1, :]], dim=1)
        for blk in self.bwd_layers:
            hb, _ = blk(hb)
        hb = torch.flip(hb, dims=[1])

        return self.norm_f(self.fuse(torch.cat([hf, hb], dim=-1)))

    def forward_span_energies(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.encoder(tokens)
        c_loo = self.encode_leave_one_out_ctx(x, valid_mask)
        pred = F.normalize(self.pred_head(c_loo).float(), dim=-1, eps=1e-6)
        tgt = F.normalize(x.float(), dim=-1, eps=1e-6)
        per_span = 1.0 - (pred * tgt).sum(dim=-1)
        vf = valid_mask.float()
        tot = (per_span * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)
        return tot, per_span

    def training_loss(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, S, _ = tokens.shape
        x = self.encoder(tokens)
        c_loo = self.encode_leave_one_out_ctx(x, valid_mask)
        pred = F.normalize(self.pred_head(c_loo).float(), dim=-1, eps=1e-6)
        tgt = F.normalize(x.float(), dim=-1, eps=1e-6)

        all_v = valid_mask.reshape(-1)
        p_v = pred.reshape(B * S, self.d_model)[all_v]
        t_v = tgt.reshape(B * S, self.d_model)[all_v]
        logits = (p_v @ t_v.T) / self.tau_nce
        l_nce = F.cross_entropy(logits, torch.arange(p_v.size(0), device=tokens.device))

        sim_doc = torch.einsum("bid,bjd->bij", pred, tgt) / self.tau_nce
        sim_doc = sim_doc.masked_fill(~valid_mask.unsqueeze(1), -1e4)
        doc_labels = torch.arange(S, device=tokens.device).unsqueeze(0).expand(B, S)
        l_doc = F.cross_entropy(sim_doc.reshape(-1, S), doc_labels.reshape(-1), reduction="none").view(B, S)
        l_doc = (l_doc * valid_mask.float()).sum() / valid_mask.float().sum().clamp(min=1.0)

        sub_idx = torch.randint(0, S, (B, 2), device=tokens.device)
        b_idx = torch.arange(B, device=tokens.device).unsqueeze(1).expand(B, 2)
        l_rec = self.recon_dec.span_nll(x[b_idx, sub_idx], tokens[b_idx, sub_idx]).mean()

        loss = l_nce + 0.5 * l_doc + 0.25 * l_rec
        return loss, {"nce": float(l_nce.item()), "doc": float(l_doc.item()), "rec": float(l_rec.item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, mask = encode_passages_tensor(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            tot, per = self.forward_span_energies(toks, mask)
        out_tot = tot.float().cpu().tolist()
        out_per = [per[b, : len(passages[b])].float().cpu().tolist() for b in range(len(passages))]
        return out_tot, out_per


# =============================================================================
# 6b. Generic Domain-Agnostic Self-Supervised 1-Span Neighbor Generator & Control C3
# =============================================================================


def make_generic_neighbors(tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Strictly domain-agnostic self-supervised 1-span neighbors N(x) shared identically by
    C3_Backprop_Discrim, B2_MPF, B7_MeaningFolding, and B8_Unification (0 test-template leakage!):
      - 1/3 intra-passage span swap (2 spans swapped)
      - 1/3 cross-batch single-span substitution
      - 1/3 intra-span generic UTF-8 space-delimited word swap (pure byte 0x20 + 3 = 35!)
    Returns (neg_tokens, neg_mask, site_mask [B, S] float where 1 = perturbed site).
    """
    B, S, L = tokens.shape
    neg = tokens.clone()
    site_mask = torch.zeros((B, S), device=tokens.device, dtype=torch.float32)
    SPACE_ID = 32 + 3  # UTF-8 space + BYTE_OFFSET

    for b in range(B):
        n_val = int(valid_mask[b].sum().item())
        if n_val < 3:
            continue
        mode = b % 3
        if mode == 0:
            i = random.randint(0, n_val - 2)
            j = random.randint(i + 1, n_val - 1)
            tmp = neg[b, i].clone()
            neg[b, i] = neg[b, j]
            neg[b, j] = tmp
            site_mask[b, i] = 1.0
            site_mask[b, j] = 1.0
        elif mode == 1:
            k = random.randint(0, n_val - 1)
            other = (b + random.randint(1, max(1, B - 1))) % B
            other_n = max(1, int(valid_mask[other].sum().item()))
            ok = random.randint(0, other_n - 1)
            neg[b, k] = tokens[other, ok]
            site_mask[b, k] = 1.0
        else:
            k = random.randint(0, n_val - 1)
            row = neg[b, k]
            non_pad = (row != PAD_ID).nonzero(as_tuple=False).squeeze(-1)
            done = False
            if non_pad.numel() > 10:
                end_i = int(non_pad[-1].item())
                sp = (row[1:end_i] == SPACE_ID).nonzero(as_tuple=False).squeeze(-1) + 1
                if sp.numel() >= 3:
                    bounds = [1] + [int(p.item()) for p in sp] + [end_i]
                    segs = [row[bounds[m] : bounds[m + 1]].clone() for m in range(len(bounds) - 1)]
                    long_idx = [m for m, sg in enumerate(segs) if sg.numel() >= 4]
                    if len(long_idx) >= 2:
                        a_i, b_i = random.sample(long_idx, 2)
                        sa, sb = segs[a_i], segs[b_i]
                        sa_body, sa_pref = (sa[1:], sa[:1]) if (a_i > 0 and sa[0].item() == SPACE_ID) else (sa, sa[:0])
                        sb_body, sb_pref = (sb[1:], sb[:1]) if (b_i > 0 and sb[0].item() == SPACE_ID) else (sb, sb[:0])
                        segs[a_i] = torch.cat([sa_pref, sb_body])
                        segs[b_i] = torch.cat([sb_pref, sa_body])
                        rebuilt = torch.cat([row[:1]] + segs + [row[end_i : end_i + 1]])[:L]
                        neg[b, k].fill_(PAD_ID)
                        neg[b, k, : rebuilt.numel()] = rebuilt
                        site_mask[b, k] = 1.0
                        done = True
            if not done:
                other = (b + 1) % B
                neg[b, k] = tokens[other, k % max(1, int(valid_mask[other].sum().item()))]
                site_mask[b, k] = 1.0
    return neg, valid_mask, site_mask


class C3BackpropDiscrimModel(nn.Module, BaseEnergyModel):
    """
    Fair data-matched backprop discriminator control for B2_MPF, B7_Folding, B8_Unification:
      Exact same bidirectional PureDP trunk as C2 + standard backprop per-span anomaly
      classifier trained with binary cross-entropy on the EXACT SAME `make_generic_neighbors`!
      If an energy model (MPF, CRAM Folding, Unification) beats C3, the win comes from the
      ENERGY STRUCTURE itself, NOT from seeing generic swap augmentations!
    """

    name = "C3_Backprop_Discrim"

    def __init__(self, d_model: int = 192, n_layers: int = 3, d_ff: int = 384):
        super().__init__()
        self.d_model = d_model
        self.encoder = ByteSpanEncoder(d_model=d_model)
        self.bos_fwd = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.eos_bwd = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fwd_layers = nn.ModuleList([PureDPSpanBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.bwd_layers = nn.ModuleList([PureDPSpanBlock(d_model=d_model, d_ff=d_ff) for _ in range(n_layers)])
        self.fuse = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_f = RMSNorm(d_model)
        self.cls_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        self.recon_dec = ConditionalByteSpanDecoder(d_cond=d_model, d_dec=96)

    def count_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("recon_dec."))

    def _loo_ctx(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        vf = valid_mask.unsqueeze(-1).to(x.dtype)
        xm = x * vf
        hf = torch.cat([self.bos_fwd.expand(B, 1, -1), xm[:, :-1, :]], dim=1)
        for blk in self.fwd_layers:
            hf, _ = blk(hf)
        xr = torch.flip(xm, dims=[1])
        hb = torch.cat([self.eos_bwd.expand(B, 1, -1), xr[:, :-1, :]], dim=1)
        for blk in self.bwd_layers:
            hb, _ = blk(hb)
        hb = torch.flip(hb, dims=[1])
        return self.norm_f(self.fuse(torch.cat([hf, hb], dim=-1)))

    def forward_logits(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.encoder(tokens)
        c_loo = self._loo_ctx(x, valid_mask)
        per_logit = self.cls_head(torch.cat([x, c_loo], dim=-1)).squeeze(-1).float()
        vf = valid_mask.float()
        tot = (per_logit * vf).sum(dim=-1) / vf.sum(dim=-1).clamp(min=1.0)
        return tot, per_logit, x

    def training_loss(self, tokens: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        B, S, _ = tokens.shape
        tot_pos, per_pos, x = self.forward_logits(tokens, valid_mask)
        neg_toks, neg_mask, site_mask = make_generic_neighbors(tokens, valid_mask)
        tot_neg, per_neg, _ = self.forward_logits(neg_toks, neg_mask)

        # Standard backprop BCE: clean spans -> 0, perturbed sites -> 1, whole passage clean 0 vs neg 1
        l_pass = (
            F.binary_cross_entropy_with_logits(tot_pos, torch.zeros_like(tot_pos))
            + F.binary_cross_entropy_with_logits(tot_neg, torch.ones_like(tot_neg))
        ) * 0.5
        vf = valid_mask.float()
        l_site_pos = (F.binary_cross_entropy_with_logits(per_pos, torch.zeros_like(per_pos), reduction="none") * vf).sum() / vf.sum().clamp(min=1.0)
        l_site_neg = (F.binary_cross_entropy_with_logits(per_neg, site_mask, reduction="none") * vf).sum() / vf.sum().clamp(min=1.0)

        sub_idx = torch.randint(0, S, (B, 2), device=tokens.device)
        b_idx = torch.arange(B, device=tokens.device).unsqueeze(1).expand(B, 2)
        l_rec = self.recon_dec.span_nll(x[b_idx, sub_idx], tokens[b_idx, sub_idx]).mean()

        loss = l_pass + 0.5 * (l_site_pos + l_site_neg) + 0.25 * l_rec
        return loss, {"bce": float(l_pass.item()), "site": float((l_site_pos + l_site_neg).item()), "rec": float(l_rec.item())}

    @torch.no_grad()
    def score_passages(self, passages: list[list[str]]) -> tuple[list[float], list[list[float]]]:
        self.eval()
        dev = next(self.parameters()).device
        toks, mask = encode_passages_tensor(passages, dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            tot, per, _ = self.forward_logits(toks, mask)
        out_tot = tot.float().cpu().tolist()
        out_per = [per[b, : len(passages[b])].float().cpu().tolist() for b in range(len(passages))]
        return out_tot, out_per


# =============================================================================
# 7. Shared Standard Training Loop (Matched Budget, VRAM Guard, Digest Logged)
# =============================================================================


def train_backprop_arm(
    model: nn.Module,
    stream: CleanTrainingStream,
    steps: int = 900,
    batch_size: int = 32,
    base_lr: float = 1.2e-3,
    muon_lr_mult: float = 3.5,
    device: torch.device | None = None,
    log_every: int = 150,
    vram_cap_mb: float = 5500.0,
) -> dict[str, Any]:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    model.train()
    opt = make_lab_optimizer(model, base_lr=base_lr, muon_lr_mult=muon_lr_mult, device=str(dev))

    t0 = time.perf_counter()
    first_digest = ""
    last_digest = ""
    last_metrics: dict[str, float] = {}
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    for step in range(steps):
        toks, mask, dig = stream.sample_batch(step, batch_size, dev)
        if step == 0:
            first_digest = dig
        last_digest = dig

        mult = cosine_wsd_lr(step, steps, warmup=min(80, steps // 8))
        set_opt_lr_mult(opt, mult, base_lr=base_lr)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            loss, metrics = model.training_loss(toks, mask)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step} in {getattr(model, 'name', 'model')}: {loss}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_metrics = metrics

        if (step + 1) % log_every == 0 or step == 0 or step == steps - 1:
            el = time.perf_counter() - t0
            vram = (torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if dev.type == "cuda" else 0.0
            m_str = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"  [{getattr(model, 'name', 'arm')}] step {step+1:4d}/{steps} | {m_str} | {el:.1f}s | vram={vram:.0f}MB", flush=True)
            if vram > vram_cap_mb:
                raise RuntimeError(f"VRAM cap exceeded: {vram:.1f}MB > {vram_cap_mb}MB")

    elapsed = time.perf_counter() - t0
    peak_vram = (torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if dev.type == "cuda" else 0.0
    return {
        "steps": steps,
        "batch_size": batch_size,
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mb": round(peak_vram, 1),
        "first_digest": first_digest,
        "last_digest": last_digest,
        "final_train_metrics": last_metrics,
    }
