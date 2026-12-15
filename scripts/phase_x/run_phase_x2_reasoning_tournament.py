"""
Phase X2: OOD Depth-Extrapolating Reasoning & Lookahead Planning Tournament
(`scripts/phase_x/run_phase_x2_reasoning_tournament.py`).

Two strictly zero-cheat, validity-oracle-scored reasoning testbeds that directly probe
capabilities invisible to standard language BPB:

- Track 2A (OOD Depth Extrapolation — `Think Shallow, Solve Deep` + `Flow Reasoning Models`):
  Shuffled 16-node modular-arithmetic dependency DAGs (`r_v = (r_a + r_b + d) mod 8`).
  Trained strictly on depth `k in [1..6]`, evaluated strictly OOD on unseen depths
  `k in [8..9], [10..12], [14..15]` across test-time depths `T_test in {4, 8, 16, 32, 64}`:
  - `R0_FixedDepth_6L`: standard 6-layer non-looped baseline.
  - `R1_NaiveLoop_NoFP`: 2-layer weight-tied loop + input recall, NO fixed-point settling loss.
  - `R2_SettlingLoop_FP`: identical to `R1` + single terminal fixed-point objective (`2608.18222`).
  - `R3_LoopedFlow_FPF`: Fixed-Point Forcing discrete flow denoiser (`2606.29150`, ZERO BPTT!).
  - Plus `What Survives...` (`2606.26488`) edge-quantization audit (`FP32`, `INT8`, `naive INT4`,
    `per-channel INT4` + `carry-trajectory fidelity`) on the winning recursive reasoner.

- Track 2B (`Countdown` Lookahead Planning — `NextLat` + `Temporal Residual` + `Free Transformer`):
  4-number arithmetic planning `[a, b, c, d] -> T` with exact validity oracle (disjoint held-out
  problems, scoring BOTH full solve rate AND Eq. 3 validity / regretful-compromise rate):
  - `P0_PureDP_Baseline`: standard `Calcite v7` `PureDP` sequence trunk.
  - `P1_PureDP_NextLat`: `PureDP + NextLat` belief-state loss (`0` inference overhead).
  - `P2_PureDP_TemporalResidual`: `PureDP + Temporal Residual Stream B` (+ causal zero-carry check).
  - `P3_PureDP_FreeLatentZ`: `PureDP + Free Transformer` discrete latent plan `Z` (`2510.17558`).
"""

from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_v5.norm import V5RMSNorm  # noqa: E402
from calcite_v7.delta_product import GatedDeltaProductLayer  # noqa: E402
from calcite_v7.recurrent import fast_rms_norm  # noqa: E402
from simvq_split.baselines import SwiGLU  # noqa: E402


PHASE_X_OUT_DIR = ROOT_DIR / "benchmarks" / "phase_x"
MOD_BASE = 4
N_NODES = 16


def _cuda_cleanup(device: str) -> None:
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


# ======================================================================================
# TRACK 2A: SHUFFLED MOD-8 DEPENDENCY DAG (STRICT OOD DEPTH EXTRAPOLATION)
# ======================================================================================


def generate_shuffled_mod_dag_dataset(
    n_samples: int,
    min_depth: int,
    max_depth: int,
    *,
    seed: int,
    n_nodes: int = N_NODES,
    mod_base: int = MOD_BASE,
) -> dict[str, torch.Tensor]:
    """
    Generates `n_samples` shuffled `n_nodes`-register modular arithmetic DAGs with exact
    critical-path depth in `[min_depth, max_depth]`.

    Node encoding (per slot `i in 0..n_nodes-1`):
      - `is_root[i]`: 1 if constant root (`val = bias`), 0 if internal (`val = (val[p1] + val[p2] + bias) mod M`).
      - `p1[i], p2[i]`: parent slot indices in `[0..n_nodes-1]` (self for root).
      - `bias[i]`: constant offset in `[0..mod_base-1]`.
    Target: exact value `y[i] in [0..mod_base-1]` for all `n_nodes` slots, plus `leaf_idx`
    (a slot at exact depth `d`, guaranteed impossible to solve in `< d` message-passing rounds).
    """
    rng = random.Random(int(seed))
    is_root = np.zeros((n_samples, n_nodes), dtype=np.int64)
    p1 = np.zeros((n_samples, n_nodes), dtype=np.int64)
    p2 = np.zeros((n_samples, n_nodes), dtype=np.int64)
    bias = np.zeros((n_samples, n_nodes), dtype=np.int64)
    target = np.zeros((n_samples, n_nodes), dtype=np.int64)
    leaf_idx = np.zeros((n_samples,), dtype=np.int64)
    depths_arr = np.zeros((n_samples,), dtype=np.int64)

    for s in range(n_samples):
        d_target = rng.randint(int(min_depth), int(max_depth))
        assert d_target <= n_nodes - 1
        # Build topological spine of exact length `d_target + 1` nodes (0 -> 1 -> ... -> d_target)
        # Remaining nodes attach randomly to earlier topological nodes with depth <= d_target
        topo_vals = [0] * n_nodes
        topo_depth = [0] * n_nodes
        topo_root = [0] * n_nodes
        topo_p1 = [0] * n_nodes
        topo_p2 = [0] * n_nodes
        topo_bias = [0] * n_nodes

        # Node 0 is root (depth 0)
        topo_root[0] = 1
        topo_bias[0] = rng.randrange(mod_base)
        topo_vals[0] = topo_bias[0]

        # Spine nodes 1..d_target guarantee exact critical depth `d_target`
        for u in range(1, d_target + 1):
            topo_root[u] = 0
            a = u - 1  # forces exact depth u
            b = rng.randrange(u)  # second parent from any earlier node (depth <= u-1)
            if rng.random() < 0.5:
                a, b = b, a
            d_b = rng.randrange(mod_base)
            topo_p1[u] = a
            topo_p2[u] = b
            topo_bias[u] = d_b
            topo_vals[u] = (topo_vals[a] + topo_vals[b] + d_b) % mod_base
            topo_depth[u] = u

        # Fill remaining nodes (d_target + 1 .. n_nodes - 1) as extra roots or shallow branches
        for u in range(d_target + 1, n_nodes):
            if rng.random() < 0.30:
                topo_root[u] = 1
                topo_bias[u] = rng.randrange(mod_base)
                topo_vals[u] = topo_bias[u]
                topo_depth[u] = 0
            else:
                # Attach to predecessors with depth < d_target so max depth stays exact `d_target`
                cands = [v for v in range(u) if topo_depth[v] < d_target]
                a = rng.choice(cands)
                b = rng.choice(cands)
                d_b = rng.randrange(mod_base)
                topo_root[u] = 0
                topo_p1[u] = a
                topo_p2[u] = b
                topo_bias[u] = d_b
                topo_vals[u] = (topo_vals[a] + topo_vals[b] + d_b) % mod_base
                topo_depth[u] = 1 + max(topo_depth[a], topo_depth[b])

        # Randomly permute slot indices so NO positional/causal shortcut exists!
        perm = list(range(n_nodes))
        rng.shuffle(perm)
        # perm[topo_u] = physical_slot
        for u in range(n_nodes):
            slot = perm[u]
            is_root[s, slot] = topo_root[u]
            p1[s, slot] = slot if topo_root[u] == 1 else perm[topo_p1[u]]
            p2[s, slot] = slot if topo_root[u] == 1 else perm[topo_p2[u]]
            bias[s, slot] = topo_bias[u]
            target[s, slot] = topo_vals[u]

        leaf_idx[s] = perm[d_target]
        depths_arr[s] = d_target

    return {
        "is_root": torch.from_numpy(is_root),
        "p1": torch.from_numpy(p1),
        "p2": torch.from_numpy(p2),
        "bias": torch.from_numpy(bias),
        "target": torch.from_numpy(target),
        "leaf_idx": torch.from_numpy(leaf_idx),
        "depth": torch.from_numpy(depths_arr),
    }


class _BidirectionalBlock(nn.Module):
    """Pre-LN Transformer block (bidirectional attention over graph slots + SwiGLU)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.norm1 = V5RMSNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.norm2 = V5RMSNorm(self.d_model)
        self.mlp = SwiGLU(self.d_model, int(d_ff))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = fast_rms_norm(x, self.norm1)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.o_proj(y)
        x = x + self.mlp(fast_rms_norm(x, self.norm2))
        return x


class DAGReasonerModel(nn.Module):
    """
    Unified iso-parameter container for Track 2A (`R0_FixedDepth_6L`, `R1_NaiveLoop_NoFP`,
    `R2_SettlingLoop_FP`, `R3_LoopedFlow_FPF`).
    """

    def __init__(
        self,
        mode: str,
        *,
        d_model: int = 192,
        n_heads: int = 6,
        n_nodes: int = N_NODES,
        mod_base: int = MOD_BASE,
    ) -> None:
        super().__init__()
        self.mode = str(mode)
        self.d_model = int(d_model)
        self.n_nodes = int(n_nodes)
        self.mod_base = int(mod_base)

        # Shared pure-tensor node encoder (concatenated non-colliding sub-embeddings!)
        d_q = d_model // 4
        d_e = d_model // 8
        assert 3 * d_q + 2 * d_e == d_model, f"d_model={d_model} must be divisible by 8"
        self.slot_emb = nn.Embedding(n_nodes, d_q)
        self.p1_emb = nn.Embedding(n_nodes, d_q)
        self.p2_emb = nn.Embedding(n_nodes, d_q)
        self.bias_emb = nn.Embedding(mod_base, d_e)
        self.root_emb = nn.Embedding(2, d_e)
        self.in_proj = nn.Linear(d_model, d_model, bias=False)

        if self.mode == "fixed_6l":
            # 6 distinct blocks (d_ff = 2 * d_model) -> max 6 hops
            self.blocks = nn.ModuleList(
                [_BidirectionalBlock(d_model, n_heads, 2 * d_model) for _ in range(6)]
            )
            self.z_norm = None
            self.flow_proj = None
        else:
            # 1 weight-tied block (d_ff = 18 * d_model) -> iso-param (<= R0), exact 1 hop per loop step
            self.blocks = nn.ModuleList(
                [_BidirectionalBlock(d_model, n_heads, 18 * d_model)]
            )
            # Pre-LN residual carry + direct input recall (`Think Shallow, Solve Deep`)
            self.z_norm = V5RMSNorm(d_model)
            if self.mode == "looped_flow_fpf":
                # Stateful denoiser conditioning on Gaussian interpolant I_t and flow time t
                self.flow_proj = nn.Linear(mod_base + 1, d_model, bias=False)
            else:
                self.flow_proj = None

        self.out_norm = V5RMSNorm(d_model)
        self.head = nn.Linear(d_model, mod_base, bias=False)

    def encode_graph(
        self, is_root: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        B, N = is_root.shape
        slots = torch.arange(N, device=is_root.device).unsqueeze(0).expand(B, N)
        e = torch.cat(
            (
                self.slot_emb(slots),
                self.p1_emb(p1),
                self.p2_emb(p2),
                self.bias_emb(bias),
                self.root_emb(is_root),
            ),
            dim=-1,
        )
        return self.in_proj(e)

    def step_latent(self, z: torch.Tensor, x_enc: torch.Tensor) -> torch.Tensor:
        assert self.z_norm is not None
        h = fast_rms_norm(z, self.z_norm) + x_enc
        for blk in self.blocks:
            h = blk(h)
        return h

    def forward_fixed(
        self, is_root: torch.Tensor, p1: torch.Tensor, p2: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        h = self.encode_graph(is_root, p1, p2, bias)
        for blk in self.blocks:
            h = blk(h)
        return self.head(fast_rms_norm(h, self.out_norm))

    def forward_looped(
        self,
        is_root: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        bias: torch.Tensor,
        *,
        n_steps: int,
        grad_steps: int = 8,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        x_enc = self.encode_graph(is_root, p1, p2, bias)
        z = x_enc.clone()
        logits_hist: list[torch.Tensor] = []
        z_hist: list[torch.Tensor] = [z]
        n_nograd = max(0, int(n_steps) - int(grad_steps)) if self.training else 0

        for step_i in range(int(n_steps)):
            if self.training and step_i < n_nograd:
                with torch.no_grad():
                    z = self.step_latent(z, x_enc)
                z = z.detach()
            else:
                z = self.step_latent(z, x_enc)
            z_hist.append(z)
            logits_hist.append(self.head(fast_rms_norm(z, self.out_norm)))
        return logits_hist, z_hist

    def denoise_flow_step(
        self,
        x_enc: torch.Tensor,
        z_prev: torch.Tensor,
        x_t: torch.Tensor,
        t_val: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stateful looped-flow denoiser `D_t(I_t, z_prev; c) -> (logits, z_next)` (`2608.05751`)."""
        assert self.flow_proj is not None and self.z_norm is not None
        t_exp = t_val.view(-1, 1, 1).expand(x_enc.size(0), x_enc.size(1), 1)
        h = fast_rms_norm(z_prev, self.z_norm) + x_enc + self.flow_proj(torch.cat((x_t, t_exp), dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.head(fast_rms_norm(h, self.out_norm)), h

    @torch.no_grad()
    def sample_flow(
        self,
        is_root: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        bias: torch.Tensor,
        *,
        n_steps: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Algorithm 2 (`2608.05751`): deterministic Euler integration from pure Gaussian noise `x_0 ~ N(0, I)`."""
        B, N = is_root.shape
        x_enc = self.encode_graph(is_root, p1, p2, bias)
        g = torch.Generator(device=x_enc.device)
        g.manual_seed(12345 + int(n_steps))
        x_cur = torch.randn((B, N, self.mod_base), generator=g, device=x_enc.device, dtype=x_enc.dtype)
        z = x_enc.clone()
        dt = 1.0 / float(max(1, n_steps))
        z_hist: list[torch.Tensor] = [z]
        logits = x_cur
        for i in range(int(n_steps)):
            t_cur_f = float(i) * dt
            t_next_f = float(i + 1) * dt
            t_cur = torch.full((B,), t_cur_f, device=x_enc.device, dtype=x_enc.dtype)
            logits, z = self.denoise_flow_step(x_enc, z, x_cur, t_cur)
            probs = F.softmax(logits.float(), dim=-1).to(x_enc.dtype)
            step_frac = min(1.0, (t_next_f - t_cur_f) / max(1e-4, 1.0 - t_cur_f))
            x_cur = x_cur + step_frac * (probs - x_cur)
            z_hist.append(z)
        return logits, z_hist


@torch.no_grad()
def _eval_dag_split(
    model: DAGReasonerModel,
    split: dict[str, torch.Tensor],
    *,
    depths_sweep: tuple[int, ...],
    device: str,
    batch_size: int = 256,
) -> dict[str, Any]:
    model.eval()
    N_tot = int(split["is_root"].size(0))
    out: dict[str, Any] = {}
    sweep = (6,) if model.mode == "fixed_6l" else depths_sweep
    for hc in sweep:
        board_ok = 0
        leaf_ok = 0
        sigma_effs: list[float] = []
        for s0 in range(0, N_tot, batch_size):
            s1 = min(N_tot, s0 + batch_size)
            ir = split["is_root"][s0:s1].to(device)
            p1 = split["p1"][s0:s1].to(device)
            p2 = split["p2"][s0:s1].to(device)
            bi = split["bias"][s0:s1].to(device)
            yt = split["target"][s0:s1].to(device)
            lf = split["leaf_idx"][s0:s1].to(device)

            if model.mode == "fixed_6l":
                logits = model.forward_fixed(ir, p1, p2, bi)
            elif model.mode == "looped_flow_fpf":
                logits, p_hist = model.sample_flow(ir, p1, p2, bi, n_steps=hc)
                if len(p_hist) >= 3:
                    d_last = (p_hist[-1] - p_hist[-2]).float().norm(dim=-1).mean().item()
                    d_prev = (p_hist[-2] - p_hist[-3]).float().norm(dim=-1).mean().item()
                    if d_prev > 1e-8:
                        sigma_effs.append(d_last / d_prev)
            else:
                l_hist, z_hist = model.forward_looped(ir, p1, p2, bi, n_steps=hc, grad_steps=0)
                logits = l_hist[-1]
                if len(z_hist) >= 3:
                    d_last = (z_hist[-1] - z_hist[-2]).float().norm(dim=-1).mean().item()
                    d_prev = (z_hist[-2] - z_hist[-3]).float().norm(dim=-1).mean().item()
                    if d_prev > 1e-8:
                        sigma_effs.append(d_last / d_prev)

            pred = logits.argmax(dim=-1)
            board_ok += int((pred == yt).all(dim=1).sum().item())
            idx_b = torch.arange(pred.size(0), device=device)
            leaf_ok += int((pred[idx_b, lf] == yt[idx_b, lf]).sum().item())

        out[f"hc_{hc}"] = {
            "board_em": round(board_ok / max(1, N_tot), 4),
            "leaf_em": round(leaf_ok / max(1, N_tot), 4),
            "sigma_eff": round(float(np.mean(sigma_effs)), 4) if sigma_effs else None,
        }
    return out


@torch.no_grad()
def _audit_edge_quantization_on_recursive(
    model: DAGReasonerModel,
    ood_split: dict[str, torch.Tensor],
    *,
    hc: int,
    device: str,
) -> dict[str, Any]:
    """
    Tests `What Survives When You Compress a Recursive Reasoner for the Edge` (`2606.26488`):
    compares FP32, INT8, naive per-tensor INT4, and calibrated per-channel INT4 on `model.blocks`,
    measuring BOTH `board_em` AND label-free `carry-trajectory fidelity` (`cos(z_q, z_fp32)`).
    """
    model.eval()
    ir = ood_split["is_root"][:256].to(device)
    p1 = ood_split["p1"][:256].to(device)
    p2 = ood_split["p2"][:256].to(device)
    bi = ood_split["bias"][:256].to(device)
    yt = ood_split["target"][:256].to(device)
    lf = ood_split["leaf_idx"][:256].to(device)

    orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def _run_and_state() -> tuple[float, float, torch.Tensor]:
        if model.mode == "looped_flow_fpf":
            lg, ph = model.sample_flow(ir, p1, p2, bi, n_steps=hc)
            z_end = ph[-1].float()
        else:
            lh, zh = model.forward_looped(ir, p1, p2, bi, n_steps=hc, grad_steps=0)
            lg = lh[-1]
            z_end = zh[-1].float()
        pred = lg.argmax(dim=-1)
        b_em = float((pred == yt).all(dim=1).float().mean().item())
        idx_b = torch.arange(pred.size(0), device=device)
        l_em = float((pred[idx_b, lf] == yt[idx_b, lf]).float().mean().item())
        return b_em, l_em, z_end

    fp_b, fp_l, z_ref = _run_and_state()
    results: dict[str, Any] = {
        "FP32": {"board_em": round(fp_b, 4), "leaf_em": round(fp_l, 4), "carry_fidelity": 1.0}
    }

    for tag, bits, per_channel in [
        ("INT8_per_ch", 8, True),
        ("INT4_naive_tensor", 4, False),
        ("INT4_calib_per_ch", 4, True),
    ]:
        q_sd = {}
        qmax = float((1 << (bits - 1)) - 1)
        for k, v in orig_sd.items():
            if k.startswith("blocks.") and v.ndim == 2:
                if per_channel:
                    scale = v.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
                else:
                    scale = v.abs().amax().clamp_min(1e-8) / qmax
                q_sd[k] = torch.clamp(torch.round(v / scale), -qmax, qmax) * scale
            else:
                q_sd[k] = v.clone()
        model.load_state_dict(q_sd, strict=True)
        qb, ql, z_q = _run_and_state()
        fid = float(F.cosine_similarity(z_q.reshape(-1, z_q.size(-1)), z_ref.reshape(-1, z_ref.size(-1)), dim=-1).mean().item())
        results[tag] = {
            "board_em": round(qb, 4),
            "leaf_em": round(ql, 4),
            "carry_fidelity": round(fid, 4),
        }

    model.load_state_dict(orig_sd, strict=True)
    return results


def run_track_2a(
    *,
    device: str,
    seed: int,
    smoke: bool,
) -> dict[str, Any]:
    print(f"\n================ [TRACK 2A: OOD DEPTH EXTRAPOLATION (MOD-{MOD_BASE} DAG)] ================", flush=True)
    n_train = 1024 if smoke else 64000
    n_eval = 128 if smoke else 1024
    steps = 40 if smoke else 4000
    bs = 64 if smoke else 128
    d_model = 96 if smoke else 192
    n_heads = 4 if smoke else 6
    t_train = 8
    depths_sweep = (4, 8, 16, 32, 64) if not smoke else (4, 8, 16)

    tr_data = generate_shuffled_mod_dag_dataset(n_train, 1, 6, seed=seed + 10)
    ev_id = generate_shuffled_mod_dag_dataset(n_eval, 4, 6, seed=seed + 20)
    ev_ood1 = generate_shuffled_mod_dag_dataset(n_eval, 8, 9, seed=seed + 30)
    ev_ood2 = generate_shuffled_mod_dag_dataset(n_eval, 10, 12, seed=seed + 40)
    ev_ood3 = generate_shuffled_mod_dag_dataset(n_eval, 14, 15, seed=seed + 50)

    arm_defs = [
        ("R0_FixedDepth_6L", "fixed_6l", 0.0),
        ("R1_NaiveLoop_NoFP", "looped_no_fp", 0.0),
        ("R2_SettlingLoop_FP", "looped_fp", 0.5),
        ("R3_LoopedFlow_NoBPTT", "looped_flow_fpf", 0.0),
    ]

    track_res: dict[str, Any] = {
        "meta": {"mod_base": MOD_BASE, "train_depth": "1..6", "n_train": n_train, "steps": steps, "t_train": t_train},
        "arms": {},
    }

    warmup = min(150, max(1, steps // 10))
    for arm_name, mode, lambda_fp in arm_defs:
        print(f"\n--- [2A: {arm_name}] ---", flush=True)
        _cuda_cleanup(device)
        set_all_seeds(seed)
        model = DAGReasonerModel(mode, d_model=d_model, n_heads=n_heads).to(device)
        n_params = int(sum(p.numel() for p in model.parameters()))
        base_lr = 1.0e-3
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)

        rng_idx = np.random.default_rng(seed + 500)
        t0 = time.perf_counter()
        model.train()
        for step in range(1, steps + 1):
            if step <= warmup:
                lr_cur = base_lr * (float(step) / float(warmup))
            else:
                prog = float(step - warmup) / float(max(1, steps - warmup))
                lr_cur = 3e-5 + 0.5 * (base_lr - 3e-5) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur

            idx = torch.from_numpy(rng_idx.integers(0, n_train, size=bs))
            ir = tr_data["is_root"][idx].to(device)
            p1 = tr_data["p1"][idx].to(device)
            p2 = tr_data["p2"][idx].to(device)
            bi = tr_data["bias"][idx].to(device)
            yt = tr_data["target"][idx].to(device)

            opt.zero_grad(set_to_none=True)
            if mode == "fixed_6l":
                logits = model.forward_fixed(ir, p1, p2, bi)
                loss = F.cross_entropy(logits.reshape(-1, MOD_BASE), yt.reshape(-1))
            elif mode == "looped_flow_fpf":
                # Thinking with Looped Flows (`2608.05751` Alg. 1): ZERO BPTT via `sg(z)`,
                # independent Gaussian noise `x_0 ~ N(0, I)` at each step (zero cross-step shortcut!).
                x_enc = model.encode_graph(ir, p1, p2, bi)
                y_oh = F.one_hot(yt, num_classes=MOD_BASE).float()
                t_grid, _ = torch.sort(torch.rand((bs, t_train), device=device), dim=1)
                t_grid[:, 0] = 0.0
                z = x_enc.detach()
                ce_sum = x_enc.new_zeros(())
                for si in range(t_train):
                    t_s = t_grid[:, si]
                    t_v = t_s.view(bs, 1, 1)
                    eps = torch.randn_like(y_oh)
                    x_t = (1.0 - t_v) * eps + t_v * y_oh
                    lg_s, z_next = model.denoise_flow_step(x_enc, z.detach(), x_t, t_s)
                    ce_sum = ce_sum + F.cross_entropy(lg_s.reshape(-1, MOD_BASE), yt.reshape(-1))
                    z = z_next.detach()
                loss = ce_sum / float(t_train)
            else:
                # Deep supervision over last 3 steps (steps 6, 7, 8) + optional terminal FP settling loss
                l_hist, z_hist = model.forward_looped(ir, p1, p2, bi, n_steps=t_train, grad_steps=t_train)
                ce_terms = [
                    F.cross_entropy(lg.reshape(-1, MOD_BASE), yt.reshape(-1))
                    for lg in l_hist[-3:]
                ]
                loss = sum(ce_terms) / float(len(ce_terms))
                if lambda_fp > 0.0:
                    # Exact terminal fixed-point settling loss (`Think Shallow, Solve Deep` Sec. 5.4)
                    z_last = z_hist[-1]
                    z_prev = z_hist[-2].detach()
                    fp_rel = (z_last - z_prev).pow(2).sum(dim=-1) / (
                        z_last.detach().pow(2).sum(dim=-1) + 1e-4
                    )
                    loss = loss + float(lambda_fp) * fp_rel.mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
                print(f"  [{arm_name}] step {step:4d}/{steps} | loss={float(loss.item()):.4f}", flush=True)

        sync_if_cuda(device)
        train_sec = time.perf_counter() - t0

        id_res = _eval_dag_split(model, ev_id, depths_sweep=depths_sweep, device=device)
        ood1_res = _eval_dag_split(model, ev_ood1, depths_sweep=depths_sweep, device=device)
        ood2_res = _eval_dag_split(model, ev_ood2, depths_sweep=depths_sweep, device=device)
        ood3_res = _eval_dag_split(model, ev_ood3, depths_sweep=depths_sweep, device=device)

        # Compute overthink damage on OOD1 (`best_EM - EM@max_hc`)
        b_vals = [v["board_em"] for v in ood1_res.values()]
        best_ood1 = max(b_vals)
        end_ood1 = list(ood1_res.values())[-1]["board_em"]
        overthink_dmg = round(max(0.0, best_ood1 - end_ood1), 4)

        q_audit = {}
        if mode in ("looped_fp", "looped_flow_fpf"):
            q_audit = _audit_edge_quantization_on_recursive(
                model, ev_ood1, hc=(16 if smoke else 32), device=device
            )

        arm_out = {
            "params": n_params,
            "train_sec": round(train_sec, 2),
            "id_k4_6": id_res,
            "ood_k8_9": ood1_res,
            "ood_k10_12": ood2_res,
            "ood_k14_15": ood3_res,
            "ood1_best_board_em": round(best_ood1, 4),
            "ood1_overthink_damage": overthink_dmg,
            "edge_quant_audit": q_audit,
        }
        track_res["arms"][arm_name] = arm_out
        print(
            f"  [DONE {arm_name}] params={n_params:,} | {train_sec:.1f}s | "
            f"ID@8={list(id_res.values())[min(1, len(id_res)-1)]['board_em']:.3f} | "
            f"OOD(8-9) best={best_ood1:.3f} (dmg={overthink_dmg:.3f}) | "
            f"OOD(10-12)@max={list(ood2_res.values())[-1]['board_em']:.3f} | "
            f"OOD(14-15)@max={list(ood3_res.values())[-1]['board_em']:.3f}",
            flush=True,
        )
        del model, opt
        _cuda_cleanup(device)

    return track_res


# ======================================================================================
# TRACK 2B: COUNTDOWN LOOKAHEAD PLANNING (`NextLat` + `TemporalResidual` + `FreeLatentZ`)
# ======================================================================================

CD_VOCAB = "0123456789+-*=;,|:> ."
CD_STOI = {ch: i + 3 for i, ch in enumerate(CD_VOCAB)}  # 0=PAD, 1=BOS, 2=EOS
CD_ITOS = {i + 3: ch for i, ch in enumerate(CD_VOCAB)}
CD_VOCAB_SIZE = len(CD_VOCAB) + 3


def _encode_cd(s: str) -> list[int]:
    return [1] + [CD_STOI[c] for c in s] + [2]


def _decode_cd(ids: list[int]) -> str:
    out = []
    for i in ids:
        if i == 2:
            break
        if i in CD_ITOS:
            out.append(CD_ITOS[i])
    return "".join(out)


def generate_countdown_problems(
    n_total: int, *, seed: int, max_val: int = 25, target_max: int = 100
) -> list[tuple[tuple[int, ...], int, str]]:
    """
    Generates unique solvable 4-number Countdown problems `(nums, target, solution_str)`
    using `+`, `-`, `*` (positive intermediate results <= 100). Disjoint keys by `(sorted(nums), target)`.
    """
    rng = random.Random(int(seed))
    seen: set[tuple[tuple[int, ...], int]] = set()
    problems: list[tuple[tuple[int, ...], int, str]] = []
    ops = ("+", "-", "*")

    while len(problems) < n_total:
        nums = [rng.randint(1, max_val) for _ in range(4)]
        avail = list(nums)
        steps_s: list[str] = []
        ok = True
        for _ in range(3):
            i, j = rng.sample(range(len(avail)), 2)
            a, b = avail[i], avail[j]
            op = rng.choice(ops)
            if op == "+":
                r = a + b
            elif op == "-":
                if a < b:
                    a, b = b, a
                r = a - b
            else:
                r = a * b
            if r <= 0 or r > target_max:
                ok = False
                break
            steps_s.append(f"{a}{op}{b}={r}")
            nxt = [v for k, v in enumerate(avail) if k != i and k != j] + [r]
            avail = nxt
        if not ok:
            continue
        target = avail[0]
        key = (tuple(sorted(nums)), target)
        if key in seen:
            continue
        seen.add(key)
        sol = ";".join(steps_s)
        problems.append((tuple(nums), target, sol))
    return problems


def verify_countdown_solution(nums: tuple[int, ...], target: int, pred_sol: str) -> tuple[bool, bool]:
    """
    Exact validity oracle for Countdown (`NextLat` Fig. 5 metric!).
    Returns `(full_valid_and_hits_target, eq3_arithmetically_valid)`.
    """
    parts = [p.strip() for p in pred_sol.strip().split(";") if p.strip()]
    if len(parts) != 3:
        return False, False
    avail = list(nums)
    eq3_valid = False
    all_valid = True
    last_r = -1
    for idx, part in enumerate(parts):
        if "=" not in part:
            all_valid = False
            continue
        lhs, rhs_s = part.split("=", 1)
        if not rhs_s.isdigit():
            all_valid = False
            continue
        rhs = int(rhs_s)
        op_found = None
        for op in ("+", "-", "*"):
            if op in lhs:
                op_found = op
                break
        if op_found is None:
            all_valid = False
            continue
        a_s, b_s = lhs.split(op_found, 1)
        if not (a_s.isdigit() and b_s.isdigit()):
            all_valid = False
            continue
        a, b = int(a_s), int(b_s)
        calc = a + b if op_found == "+" else (a - b if op_found == "-" else a * b)
        arith_ok = calc == rhs
        if idx == 2:
            eq3_valid = arith_ok
        if not arith_ok:
            all_valid = False
        if all_valid:
            if a in avail:
                avail.remove(a)
                if b in avail:
                    avail.remove(b)
                    avail.append(rhs)
                else:
                    all_valid = False
            else:
                all_valid = False
        last_r = rhs
    return bool(all_valid and last_r == target), bool(eq3_valid)


class PureDPCountdownLM(nn.Module):
    """
    Compact pure-recurrent `PureDP` (`Calcite v7` sequence mixer) LM for Track 2B Countdown,
    cleanly isolating:
    - `baseline`: standard 4-layer `PureDP + SwiGLU`
    - `nextlat`: `+ NextLat` dynamics predictor (`SmoothL1 + frozen-head KL`, 0 inference overhead)
    - `temporal_residual`: `+ Temporal Residual Stream B` (Arora et al., Jacobi train + exact decode)
    - `free_latent_z`: `+ The Free Transformer` (`2510.17558`: 4-bit discrete latent `Z` at mid-layer)
    """

    def __init__(
        self,
        mode: str,
        *,
        vocab_size: int = CD_VOCAB_SIZE,
        d_model: int = 192,
        n_layers: int = 4,
        d_ff: int = 512,
        mem_heads: int = 4,
        mem_dim: int = 24,
    ) -> None:
        super().__init__()
        self.mode = str(mode)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        self.dp_norms = nn.ModuleList([V5RMSNorm(d_model) for _ in range(n_layers)])
        self.dp_layers = nn.ModuleList(
            [
                GatedDeltaProductLayer(
                    d_model=d_model,
                    mem_heads=mem_heads,
                    mem_dim=mem_dim,
                    n_h=4,
                    alpha_rank=16,
                    out_gate_rank=16,
                    timescale_mode=("fast_mid" if i == 0 else ("mid_slow" if i == n_layers - 1 else "multiband")),
                    block_size=8,
                    use_fast_kernels=True,
                )
                for i in range(n_layers)
            ]
        )
        self.mlp_norms = nn.ModuleList([V5RMSNorm(d_model) for _ in range(n_layers)])
        self.mlps = nn.ModuleList([SwiGLU(d_model, d_ff) for _ in range(n_layers)])
        self.norm_f = V5RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=0.02)

        # Mode-specific single-axis heads
        if self.mode == "temporal_residual":
            n_sub = 2 * n_layers
            self.tr_r_a = nn.Parameter(torch.ones(n_sub))
            self.tr_r_b = nn.Parameter(torch.zeros(n_sub))
            self.tr_s_b = nn.Parameter(torch.ones(n_sub))
            self.tr_carry_norm = V5RMSNorm(d_model)
            nn.init.constant_(self.tr_carry_norm.weight, 0.25)
        elif self.mode == "nextlat":
            self.nl_h_norm = V5RMSNorm(d_model)
            self.nl_e_norm = V5RMSNorm(d_model)
            self.nl_fc1 = nn.Linear(2 * d_model, 2 * d_model, bias=False)
            self.nl_fc2 = nn.Linear(2 * d_model, d_model, bias=False)
            nn.init.normal_(self.nl_fc2.weight, std=0.01)
        elif self.mode == "free_latent_z":
            # Exact Free Transformer (`2510.17558` Fig. 2): 1 non-causal encoder block at L//2 -> 4 bits (16 codes)
            self.z_bits = 4
            self.z_codes = 1 << self.z_bits
            self.enc_blk = _BidirectionalBlock(d_model, 4, d_ff)
            self.enc_readout = nn.Linear(d_model, self.z_bits, bias=True)
            self.z_post_proj = nn.Linear(self.z_codes, d_model, bias=False)
            nn.init.normal_(self.z_post_proj.weight, std=0.02)

    def _run_layers(
        self,
        h: torch.Tensor,
        *,
        start_layer: int = 0,
        end_layer: int | None = None,
        b_stream: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        end_l = self.n_layers if end_layer is None else int(end_layer)
        sub_i = 2 * start_layer
        for i in range(start_layer, end_l):
            if b_stream is not None:
                u = self.tr_r_a[sub_i].to(h.dtype) * h + self.tr_r_b[sub_i].to(h.dtype) * b_stream
                dp_out, *_ = self.dp_layers[i]._commit_core(fast_rms_norm(u, self.dp_norms[i]), None)
                h = h + dp_out
                b_stream = b_stream + self.tr_s_b[sub_i].to(h.dtype) * dp_out
            else:
                dp_out, *_ = self.dp_layers[i]._commit_core(fast_rms_norm(h, self.dp_norms[i]), None)
                h = h + dp_out
            sub_i += 1
            if b_stream is not None:
                u = self.tr_r_a[sub_i].to(h.dtype) * h + self.tr_r_b[sub_i].to(h.dtype) * b_stream
                m_out = self.mlps[i](fast_rms_norm(u, self.mlp_norms[i]))
                h = h + m_out
                b_stream = b_stream + self.tr_s_b[sub_i].to(h.dtype) * m_out
            else:
                h = h + self.mlps[i](fast_rms_norm(h, self.mlp_norms[i]))
            sub_i += 1
        return h, b_stream

    def forward_train(
        self, x_in: torch.Tensor, y_tgt: torch.Tensor, sol_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.tok_emb(x_in)
        aux = e.new_zeros((), dtype=torch.float32)

        if self.mode == "temporal_residual":
            b_in = torch.zeros_like(e)
            h = e
            k_tot, k_grad = 4, 2
            for p_i in range(k_tot):
                if p_i < k_tot - k_grad:
                    with torch.no_grad():
                        h, b_out = self._run_layers(e, b_stream=b_in)
                        assert b_out is not None
                        b_nxt = torch.zeros_like(b_out)
                        b_nxt[:, 1:, :] = fast_rms_norm(b_out[:, :-1, :], self.tr_carry_norm)
                        b_in = b_nxt.detach()
                else:
                    h, b_out = self._run_layers(e, b_stream=b_in)
                    assert b_out is not None
                    if p_i < k_tot - 1:
                        b_nxt = torch.zeros_like(b_out)
                        b_nxt[:, 1:, :] = fast_rms_norm(b_out[:, :-1, :], self.tr_carry_norm)
                        b_in = b_nxt
        elif self.mode == "free_latent_z":
            mid = self.n_layers // 2
            h_mid, _ = self._run_layers(e, start_layer=0, end_layer=mid)
            # Non-causal encoder over full sequence produces global sequence plan Z (16 one-hot via STE)
            h_enc = self.enc_blk(h_mid)
            # Pool over valid tokens
            mask_f = (x_in != 0).float().unsqueeze(-1)
            pooled = (h_enc.float() * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
            bit_logits = self.enc_readout(pooled.to(h_enc.dtype)).float()  # (B, 4)
            bit_probs = torch.sigmoid(bit_logits)
            # Exact binary mapper -> 16-way categorical probability over `{0,1}^4` + STE one-hot
            bits_table = torch.tensor(
                [[(c >> b) & 1 for b in range(self.z_bits)] for c in range(self.z_codes)],
                device=e.device,
                dtype=torch.float32,
            )  # (16, 4)
            p_b = bit_probs.unsqueeze(1)  # (B, 1, 4)
            code_probs = (bits_table.unsqueeze(0) * p_b + (1.0 - bits_table.unsqueeze(0)) * (1.0 - p_b)).prod(dim=-1)
            # Straight-through categorical sample
            sample_idx = torch.multinomial(code_probs.clamp_min(1e-7), 1).squeeze(-1)
            z_hard = F.one_hot(sample_idx, num_classes=self.z_codes).float()
            z_ste = z_hard + (code_probs - code_probs.detach())
            # Free-bits KL (0.5 nats/seq free floor, exact Free Transformer §3.3)
            kl_nats = (code_probs * (torch.log(code_probs.clamp_min(1e-7)) + math.log(self.z_codes))).sum(dim=-1)
            aux = aux + 0.15 * torch.clamp(kl_nats - 0.5, min=0.0).mean()
            z_vec = self.z_post_proj(z_ste.to(h_mid.dtype)).unsqueeze(1)
            h, _ = self._run_layers(h_mid + z_vec, start_layer=mid, end_layer=self.n_layers)
        else:
            h, _ = self._run_layers(e)

        logits = self.lm_head(fast_rms_norm(h, self.norm_f))
        ce_per = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            y_tgt.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(y_tgt)
        # Weight solution tokens 2x to focus learning on planning equations
        w_tok = torch.where(sol_mask, torch.full_like(ce_per, 2.0), torch.ones_like(ce_per))
        valid = (y_tgt != -100).float()
        ce = (ce_per * w_tok * valid).sum() / (w_tok * valid).sum().clamp_min(1.0)

        if self.mode == "nextlat" and h.size(1) > 2:
            # 2-step recursive NextLat dynamics loss + frozen-head KL
            h_cur = h[:, :-1, :]
            D = self.d_model
            nl_h = e.new_zeros((), dtype=torch.float32)
            nl_kl = e.new_zeros((), dtype=torch.float32)
            for si in (1, 2):
                M_s = h.size(1) - si
                cat = torch.cat(
                    (
                        fast_rms_norm(h_cur[:, :M_s, :], self.nl_h_norm),
                        fast_rms_norm(e[:, si:, :].detach(), self.nl_e_norm),
                    ),
                    dim=-1,
                )
                h_pred = h_cur[:, :M_s, :] + self.nl_fc2(F.silu(self.nl_fc1(cat)))
                h_tgt = h[:, si:, :].detach()
                m_v = (x_in[:, si:] != 0).float()
                denom = m_v.sum().clamp_min(1.0)
                pn = F.rms_norm(h_pred.float(), (D,), None, 1e-6)
                tn = F.rms_norm(h_tgt.float(), (D,), None, 1e-6)
                nl_h = nl_h + (F.smooth_l1_loss(pn, tn, reduction="none", beta=0.5).mean(dim=-1) * m_v).sum() / denom
                if si == 1:
                    wd = self.lm_head.weight.detach().float()
                    gd = self.norm_f.weight.detach().float()
                    lt = F.log_softmax(F.linear(F.rms_norm(h_tgt.float(), (D,), gd, 1e-6), wd), dim=-1)
                    lp = F.log_softmax(F.linear(F.rms_norm(h_pred.float(), (D,), gd, 1e-6), wd), dim=-1)
                    nl_kl = nl_kl + ((lt.exp() * (lt - lp)).sum(dim=-1) * m_v).sum() / denom
                h_cur = h_pred
            aux = aux + 0.25 * nl_h + 0.15 * nl_kl

        return ce, aux

    @torch.no_grad()
    def greedy_generate(
        self,
        prompt_ids: list[list[int]],
        *,
        max_new: int = 36,
        device: str,
        zero_carry_ablation: bool = False,
        z_code_id: int | None = None,
    ) -> list[str]:
        """Exact greedy decoding (with exact fixed-point carry for TemporalResidual!)."""
        self.eval()
        B = len(prompt_ids)
        max_p = max(len(p) for p in prompt_ids)
        # Left-pad prompts not needed: we track per-row lengths cleanly via right-pad + step cursor
        seq = torch.zeros((B, max_p + max_new), dtype=torch.long, device=device)
        cur_lens = [len(p) for p in prompt_ids]
        for b, p in enumerate(prompt_ids):
            seq[b, : len(p)] = torch.tensor(p, dtype=torch.long, device=device)
        done = [False] * B

        z_vec = None
        if self.mode == "free_latent_z":
            cid = 0 if z_code_id is None else int(z_code_id) % self.z_codes
            z_oh = F.one_hot(torch.full((B,), cid, device=device, dtype=torch.long), num_classes=self.z_codes).float()
            z_vec = self.z_post_proj(z_oh).unsqueeze(1)

        for _ in range(max_new):
            if all(done):
                break
            cur_max = max(cur_lens)
            inp = seq[:, :cur_max]
            e = self.tok_emb(inp)
            if self.mode == "temporal_residual":
                k_eval = 1 if zero_carry_ablation else 8
                b_in = torch.zeros_like(e)
                h = e
                for p_i in range(k_eval):
                    h, b_out = self._run_layers(e, b_stream=b_in)
                    assert b_out is not None
                    if p_i < k_eval - 1:
                        b_nxt = torch.zeros_like(b_out)
                        if b_out.size(1) > 1:
                            b_nxt[:, 1:, :] = fast_rms_norm(b_out[:, :-1, :], self.tr_carry_norm)
                        b_in = b_nxt
            elif self.mode == "free_latent_z":
                mid = self.n_layers // 2
                h_mid, _ = self._run_layers(e, start_layer=0, end_layer=mid)
                assert z_vec is not None
                h, _ = self._run_layers(h_mid + z_vec, start_layer=mid, end_layer=self.n_layers)
            else:
                h, _ = self._run_layers(e)

            logits = self.lm_head(fast_rms_norm(h, self.norm_f))
            for b in range(B):
                if done[b]:
                    continue
                pos = cur_lens[b] - 1
                nxt_tok = int(logits[b, pos].argmax().item())
                seq[b, cur_lens[b]] = nxt_tok
                cur_lens[b] += 1
                if nxt_tok == 2:
                    done[b] = True

        outs: list[str] = []
        for b in range(B):
            gen_ids = seq[b, len(prompt_ids[b]) : cur_lens[b]].tolist()
            outs.append(_decode_cd(gen_ids))
        return outs


def run_track_2b(
    *,
    device: str,
    seed: int,
    smoke: bool,
) -> dict[str, Any]:
    print("\n================ [TRACK 2B: COUNTDOWN LOOKAHEAD PLANNING (PureDP)] ================", flush=True)
    n_train = 1500 if smoke else 40000
    n_test = 64 if smoke else 500
    steps = 40 if smoke else 4000
    bs = 32 if smoke else 128
    d_model = 96 if smoke else 192
    d_ff = 256 if smoke else 512

    all_probs = generate_countdown_problems(n_train + n_test, seed=seed + 777)
    train_probs = all_probs[:n_train]
    test_probs = all_probs[n_train:]

    # Build padded training tensors with 8 filler thinking dots `........` before solution
    # so TemporalResidual has space for silent lookahead computation!
    filler = "........"

    def _fmt_prompt(nums: tuple[int, ...], tgt: int) -> str:
        return ",".join(str(x) for x in nums) + f"|{tgt}>{filler}|"

    enc_seqs: list[list[int]] = []
    prompt_lens: list[int] = []
    for nums, tgt, sol in train_probs:
        pr = _fmt_prompt(nums, tgt)
        p_ids = [1] + [CD_STOI[c] for c in pr]
        s_ids = [CD_STOI[c] for c in sol] + [2]
        enc_seqs.append(p_ids + s_ids)
        prompt_lens.append(len(p_ids))

    max_len = max(len(s) for s in enc_seqs)
    x_all = np.zeros((n_train, max_len - 1), dtype=np.int64)
    y_all = np.full((n_train, max_len - 1), -100, dtype=np.int64)
    sol_mask_all = np.zeros((n_train, max_len - 1), dtype=bool)
    for i, seq in enumerate(enc_seqs):
        L = len(seq) - 1
        x_all[i, :L] = seq[:-1]
        y_all[i, :L] = seq[1:]
        # Supervise solution tokens (after prompt_len - 1)
        p_end = prompt_lens[i] - 1
        y_all[i, :p_end] = -100
        sol_mask_all[i, p_end:L] = True

    x_t = torch.from_numpy(x_all)
    y_t = torch.from_numpy(y_all)
    sm_t = torch.from_numpy(sol_mask_all)

    test_prompts = [[1] + [CD_STOI[c] for c in _fmt_prompt(n, t)] for n, t, _ in test_probs]

    arms = [
        ("P0_PureDP_Baseline", "baseline"),
        ("P1_PureDP_NextLat", "nextlat"),
        ("P2_PureDP_TemporalResidual", "temporal_residual"),
        ("P3_PureDP_FreeLatentZ", "free_latent_z"),
    ]

    track_res: dict[str, Any] = {
        "meta": {"n_train": n_train, "n_test": n_test, "steps": steps, "filler_len": len(filler)},
        "arms": {},
    }

    for arm_name, mode in arms:
        print(f"\n--- [2B: {arm_name}] ---", flush=True)
        _cuda_cleanup(device)
        set_all_seeds(seed)
        model = PureDPCountdownLM(mode, d_model=d_model, n_layers=4, d_ff=d_ff).to(device)
        n_params = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

        rng_idx = np.random.default_rng(seed + 888)
        t0 = time.perf_counter()
        model.train()
        for step in range(1, steps + 1):
            idx = torch.from_numpy(rng_idx.integers(0, n_train, size=bs))
            xb = x_t[idx].to(device)
            yb = y_t[idx].to(device)
            smb = sm_t[idx].to(device)

            opt.zero_grad(set_to_none=True)
            ce, aux = model.forward_train(xb, yb, smb)
            loss = ce + aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
                print(
                    f"  [{arm_name}] step {step:4d}/{steps} | ce={float(ce.item()):.4f} aux={float(aux.item()):.4f}",
                    flush=True,
                )

        sync_if_cuda(device)
        train_sec = time.perf_counter() - t0

        # Evaluate Pass@1 greedy on disjoint held-out test problems
        preds: list[str] = []
        for s0 in range(0, n_test, 64):
            preds.extend(model.greedy_generate(test_prompts[s0 : s0 + 64], device=device))
        solved = 0
        eq3_ok = 0
        for (nums, tgt, _), pr_sol in zip(test_probs, preds):
            ok_full, ok_eq3 = verify_countdown_solution(nums, tgt, pr_sol)
            solved += int(ok_full)
            eq3_ok += int(ok_eq3)

        extra: dict[str, Any] = {}
        if mode == "temporal_residual":
            # Causal zero-carry ablation: verify if carried stream B actually causes the gain!
            preds_nc: list[str] = []
            for s0 in range(0, n_test, 64):
                preds_nc.extend(
                    model.greedy_generate(
                        test_prompts[s0 : s0 + 64], device=device, zero_carry_ablation=True
                    )
                )
            solved_nc = sum(
                int(verify_countdown_solution(nums, tgt, pr_sol)[0])
                for (nums, tgt, _), pr_sol in zip(test_probs, preds_nc)
            )
            extra["nocarry_solve_rate"] = round(solved_nc / max(1, n_test), 4)
            extra["carry_causal_lift"] = round((solved - solved_nc) / max(1, n_test), 4)
            extra["tr_r_b_abs_mean"] = round(float(model.tr_r_b.detach().abs().mean().item()), 4)
        elif mode == "free_latent_z":
            # Also measure Best-of-4 latent plan codes `Z in {0, 1, 2, 3}` (oracle-verifiable test-time planning!)
            bo4_solved = 0
            per_z_preds: list[list[str]] = []
            for zid in range(4):
                zp: list[str] = []
                for s0 in range(0, n_test, 64):
                    zp.extend(model.greedy_generate(test_prompts[s0 : s0 + 64], device=device, z_code_id=zid))
                per_z_preds.append(zp)
            for qi, (nums, tgt, _) in enumerate(test_probs):
                if any(verify_countdown_solution(nums, tgt, per_z_preds[zid][qi])[0] for zid in range(4)):
                    bo4_solved += 1
            extra["pass_at_4_latent_z"] = round(bo4_solved / max(1, n_test), 4)

        arm_out = {
            "params": n_params,
            "train_sec": round(train_sec, 2),
            "solve_rate_pass1": round(solved / max(1, n_test), 4),
            "eq3_validity": round(eq3_ok / max(1, n_test), 4),
            "extra": extra,
        }
        track_res["arms"][arm_name] = arm_out
        print(
            f"  [DONE {arm_name}] params={n_params:,} | {train_sec:.1f}s | "
            f"Solve@1={arm_out['solve_rate_pass1']*100:.2f}% | Eq3Valid={arm_out['eq3_validity']*100:.2f}% | {extra}",
            flush=True,
        )
        del model, opt
        _cuda_cleanup(device)

    return track_res


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase X2 Reasoning & OOD Depth Extrapolation Tournament")
    ap.add_argument("--tracks", nargs="+", default=["2a", "2b"], choices=["2a", "2b"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(PHASE_X_OUT_DIR / "phase_x2_reasoning_tournament.json"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    if out_path.exists() and not args.smoke:
        import json

        try:
            summary = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    summary["meta"] = {
        "seed": args.seed,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "smoke": bool(args.smoke),
    }

    if "2a" in args.tracks:
        summary["track_2a_ood_dag"] = run_track_2a(device=device, seed=args.seed, smoke=args.smoke)
        save_json_atomic(out_path, summary)
    if "2b" in args.tracks:
        summary["track_2b_countdown"] = run_track_2b(device=device, seed=args.seed, smoke=args.smoke)
        save_json_atomic(out_path, summary)

    print(f"\nSaved Phase X2 reasoning tournament -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
