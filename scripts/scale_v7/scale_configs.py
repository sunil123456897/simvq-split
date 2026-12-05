"""
Verified Scale Tier Blueprints (`S1_5M .. S5_1B`), Generalized Even-Depth `G-Stack`,
and Width-Transfer `coord-check` for `Calcite v7-Minimal` (`scripts/scale_v7/scale_configs.py`).
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    DATA_CACHE_DIR,
    ensure_phase_k_corpus,
    load_utf8_corpus_array,
    sample_memmap_batch,
    set_all_seeds,
)
from calcite_v7 import (  # noqa: E402
    CalciteV7Config,
    CalciteV7LM,
    build_calcite_v7_r4_config,
    compute_v7_state_cache_kb,
)
from scripts.phase_r.compile_v7 import (  # noqa: E402
    sort_batch_by_spacebyte_chunks,
    unwrap_compiled_state_dict,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import V7_SPARSITY_WEIGHT  # noqa: E402
from scripts.phase_r.run_phase_t_pretrain_25m import make_phase_t_opt  # noqa: E402
from scripts.scale_v7.checkpointing import enable_v7_activation_checkpointing  # noqa: E402


SCALE_TIER_SPECS: dict[str, dict[str, Any]] = {
    "S1_5M": {
        "d_model": 256,
        "n_heads": 4,
        "n_layers": 4,
        "d_ff": 1040,
        "mem_heads": 4,
        "mem_dim": 32,
        "byte_d_ff": 384,
        "byte_char_dim": 32,
        "store_latent_dim": 64,
        "store_max_entries": 512,
        "base_lr": 1.8e-3,
        "min_lr": 1.0e-4,
        "weight_decay": 0.04,
        "muon_lr_mult": 5.0,
        "default_splits": (32, 32),
    },
    "S2_25M": {
        "d_model": 448,
        "n_heads": 7,
        "n_layers": 6,
        "d_ff": 1920,
        "mem_heads": 6,
        "mem_dim": 32,
        "byte_d_ff": 576,
        "byte_char_dim": 48,
        "store_latent_dim": 96,
        "store_max_entries": 512,
        "base_lr": 1.2e-3,
        "min_lr": 8.0e-5,
        "weight_decay": 0.04,
        "muon_lr_mult": 5.0,
        "default_splits": (32, 16, 16),
    },
    "S3_85M": {
        "d_model": 768,
        "n_heads": 12,
        "n_layers": 8,
        "d_ff": 3072,
        "mem_heads": 10,
        "mem_dim": 32,
        "byte_d_ff": 960,
        "byte_char_dim": 64,
        "store_latent_dim": 128,
        "store_max_entries": 512,
        "base_lr": 8.0e-4,
        "min_lr": 6.0e-5,
        "weight_decay": 0.05,
        "muon_lr_mult": 5.0,
        "default_splits": (16, 16, 16, 8, 8),
    },
    "S4_300M": {
        "d_model": 1024,
        "n_heads": 16,
        "n_layers": 16,
        "d_ff": 4096,
        "mem_heads": 16,
        "mem_dim": 32,
        "byte_d_ff": 1280,
        "byte_char_dim": 64,
        "store_latent_dim": 192,
        "store_max_entries": 512,
        "base_lr": 5.5e-4,
        "min_lr": 4.0e-5,
        "weight_decay": 0.06,
        "muon_lr_mult": 5.0,
        "default_splits": (16, 16, 16, 16),
    },
    "S5_1B": {
        "d_model": 1536,
        "n_heads": 24,
        "n_layers": 24,
        "d_ff": 6144,
        "mem_heads": 24,
        "mem_dim": 32,
        "byte_d_ff": 1920,
        "byte_char_dim": 64,
        "store_latent_dim": 256,
        "store_max_entries": 1024,
        "base_lr": 3.5e-4,
        "min_lr": 3.0e-5,
        "weight_decay": 0.08,
        "muon_lr_mult": 5.0,
        "default_splits": (8, 8, 8, 8, 8, 8, 8, 8),
    },
}

VALID_SCALE_TIERS: tuple[str, ...] = tuple(SCALE_TIER_SPECS.keys())


def build_scale_v7_config(
    tier: str,
    *,
    half_depth: bool = False,
    use_semantic_store: bool | None = None,
    store_max_entries: int | None = None,
    smoke: bool = False,
) -> CalciteV7Config:
    """
    Constructs a verified `CalciteV7Config` (`R4_PureDP_PtrV6`) for `S1_5M .. S5_1B`.

    When `half_depth=True` (pre-G-Stack warmup), defaults `use_semantic_store=False` so DDP
    never encounters unused `semantic_store` parameters; pass `use_semantic_store=True` to
    explicitly keep the store instantiated on the half-depth model.
    """
    if tier not in SCALE_TIER_SPECS:
        raise ValueError(f"Unknown scale tier `{tier}`: expected one of {VALID_SCALE_TIERS}")
    spec = SCALE_TIER_SPECS[tier]

    eff_store = (not half_depth) if use_semantic_store is None else bool(use_semantic_store)
    eff_cap = (
        int(spec["store_max_entries"])
        if store_max_entries is None
        else (int(store_max_entries) if store_max_entries > 0 else None)
    )

    if tier in ("S1_5M", "S2_25M", "S3_85M"):
        cfg = build_calcite_v7_r4_config(
            "r4_puredp_ptrv6",
            tier,
            store_max_entries=(16 if smoke else eff_cap),
            n_h=4,
            smoke=smoke,
        )
    else:
        cfg = build_calcite_v7_r4_config(
            "r4_puredp_ptrv6",
            "S3_85M",
            store_max_entries=(16 if smoke else eff_cap),
            n_h=4,
            smoke=smoke,
        )
        if not smoke:
            cfg.d_model = int(spec["d_model"])
            cfg.n_heads = int(spec["n_heads"])
            cfg.d_ff = int(spec["d_ff"])
            cfg.mem_d_ff = int(spec["d_ff"])
            cfg.mem_heads = int(spec["mem_heads"])
            cfg.mem_dim = int(spec["mem_dim"])
            cfg.hnet_d_ssm = int(spec["d_model"])
            cfg.byte_d_ff = int(spec["byte_d_ff"])
            cfg.byte_char_dim = int(spec["byte_char_dim"])
            cfg.spacebyte_d_char = int(spec["byte_char_dim"])
            cfg.store_latent_dim = int(spec["store_latent_dim"])

    n_full = int(spec["n_layers"]) if not smoke else min(8, int(spec["n_layers"]))
    assert n_full >= 2 and (n_full % 2) == 0, f"Tier {tier} must have even layer count, got {n_full}"
    n_active = (n_full // 2) if half_depth else n_full
    cfg.mem_after_swa = tuple(range(n_active))
    cfg.use_semantic_store = bool(eff_store)
    return cfg


@torch.no_grad()
def grow_v7_gstack_half_to_full(
    model_half: CalciteV7LM,
    model_full: CalciteV7LM,
    *,
    copy_store: bool = False,
) -> dict[str, Any]:
    """
    Generalized deterministic G-Stack growth from `L_half` to `2 * L_half` layers
    (`2->4`, `3->6`, `4->8`, `6->12`, `8->16`, `12->24`) for `Calcite v7-Minimal` (`p4b_pure_dp`).

    Works seamlessly on both BF16 `nn.Linear` and `TernaryQATLinear` (`weight`/`bias` names match).
    Dampens upper stacked residual outputs (`out_proj.weight`, `w_down.weight`) by `0.5x`.
    """
    sd_h = unwrap_compiled_state_dict(model_half)
    sd_f = {k: v.detach().cpu().clone() for k, v in model_full.state_dict().items()}

    l_half = len(model_half.dp_layers)
    l_full = len(model_full.dp_layers)
    if l_half < 1 or l_full != 2 * l_half:
        raise ValueError(
            f"grow_v7_gstack_half_to_full requires L_full == 2 * L_half (L_half >= 1), "
            f"got {l_half} -> {l_full}"
        )

    copied = 0
    damped = 0

    # 1. Exact 1:1 copy for embeddings, chunker, final norm, and lm_head
    for k, v in sd_h.items():
        if k.startswith(("tok_emb.", "byte_chunker.", "norm_f.", "lm_head.")):
            assert k in sd_f and sd_f[k].shape == v.shape, f"Shape mismatch on `{k}`"
            sd_f[k] = v.clone()
            copied += 1

    # 2. Stack DP layers, DP norms, mem_mlps, and mem_mlp_norms: [0..L_half-1] -> [0..L_half-1, L_half..2*L_half-1]
    prefixes = ("dp_layers.", "dp_norms.", "mem_mlps.", "mem_mlp_norms.")
    for k, v in sd_h.items():
        for pref in prefixes:
            if k.startswith(pref):
                rest = k[len(pref) :]
                idx_str, suffix = rest.split(".", 1)
                src_i = int(idx_str)
                dst_lo = f"{pref}{src_i}.{suffix}"
                dst_hi = f"{pref}{src_i + l_half}.{suffix}"
                sd_f[dst_lo] = v.clone()
                v_hi = v.clone()
                if suffix in ("out_proj.weight", "w_down.weight"):
                    v_hi.mul_(0.5)
                    damped += 1
                sd_f[dst_hi] = v_hi
                copied += 2
                break

    # 3. Map BlockAttnRes mixers: half has 2*L_half (0 .. 2*L_half-1), full has 4*L_half (0 .. 4*L_half-1)
    n_mix_half = 2 * l_half
    n_mix_full = 4 * l_half
    assert len(model_half.attnres_mixers) == n_mix_half
    assert len(model_full.attnres_mixers) == n_mix_full
    for k, v in sd_h.items():
        if k.startswith("attnres_mixers."):
            rest = k[len("attnres_mixers.") :]
            idx_str, suffix = rest.split(".", 1)
            src_i = int(idx_str)
            if src_i <= n_mix_half - 2:
                sd_f[f"attnres_mixers.{src_i}.{suffix}"] = v.clone()
                copied += 1
            if src_i == n_mix_half - 1:
                sd_f[f"attnres_mixers.{n_mix_full - 1}.{suffix}"] = v.clone()
                copied += 1
            # Middle mixers: indices (n_mix_half - 1) .. (n_mix_full - 2)
            sd_f[f"attnres_mixers.{src_i + n_mix_half - 1}.{suffix}"] = v.clone()
            copied += 1

    # 4. Optional function-preserving DensePtrV6Store copy (`n_surp: L_half -> 2*L_half`)
    store_copied = 0
    if copy_store and model_half.semantic_store is not None and model_full.semantic_store is not None:
        d_m = int(model_half.cfg.d_model)
        copied_store: set[str] = set()
        for k, v in sd_h.items():
            if not k.startswith("semantic_store."):
                continue
            if k in ("semantic_store.surp_bias_proj.weight", "semantic_store.null_u_proj.weight"):
                sd_f[k] = torch.cat([v * 0.5, v * 0.5], dim=1)
            elif k == "semantic_store.copy_gate_fc1.weight":
                sd_f[k] = torch.cat(
                    [
                        v[:, :d_m],
                        v[:, d_m : d_m + l_half] * 0.5,
                        v[:, d_m : d_m + l_half] * 0.5,
                        v[:, d_m + l_half :],
                    ],
                    dim=1,
                )
            else:
                assert k in sd_f and sd_f[k].shape == v.shape, f"Store shape mismatch on `{k}`"
                sd_f[k] = v.clone()
            copied_store.add(k)
        full_store_keys = {k for k in sd_f if k.startswith("semantic_store.")}
        assert copied_store == full_store_keys, (
            f"Uncopied semantic_store keys: {sorted(full_store_keys - copied_store)}"
        )
        store_copied = len(copied_store)

    model_full.load_state_dict(sd_f, strict=True)
    return {
        "l_half": l_half,
        "l_full": l_full,
        "n_copied_tensors": copied,
        "damped_residual_weights": damped,
        "store_copied_tensors": store_copied,
    }


def run_coord_check(
    tiers: Sequence[str] = ("S1_5M", "S2_25M", "S3_85M"),
    *,
    steps: int = 50,
    seq_len: int = 512,
    batch_size: int = 64,
    device: str = "cuda",
    ckpt_mode: str = "mlp",
    seed: int = 2026,
    smoke: bool = False,
) -> dict[str, Any]:
    """
    Width-transfer `coord-check` across `tiers`: runs `steps` training iterations using
    `SCALE_TIER_SPECS` LR/WD and tracks `loss`, `grad_norm`, `peak_alloc_mb`, and pre-`lm_head`
    hidden RMS norm across checkpoints to verify stable scaling across `5M -> 25M -> 85M`.
    """
    train_bin, _ = ensure_phase_k_corpus(DATA_CACHE_DIR)
    train_mm = load_utf8_corpus_array(train_bin)
    use_amp = device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    eff_seq = 128 if smoke else int(seq_len)
    eff_bs = 16 if smoke else int(batch_size)
    eff_steps = 6 if smoke else int(steps)
    probe_steps = sorted({1, max(1, eff_steps // 5), max(1, eff_steps // 2), eff_steps})

    results: dict[str, Any] = {}
    for tier in tiers:
        gc.collect()
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        set_all_seeds(seed)
        spec = SCALE_TIER_SPECS[tier]
        cfg = build_scale_v7_config(
            tier, half_depth=False, use_semantic_store=True, store_max_entries=None, smoke=smoke
        )
        model = CalciteV7LM(cfg).to(device)
        ckpt_info = enable_v7_activation_checkpointing(model, mode=ckpt_mode)
        n_params = int(sum(p.numel() for p in model.parameters()))
        ram_32k_kb = round(compute_v7_state_cache_kb(cfg, 32768), 2)

        opt = make_phase_t_opt(
            model,
            base_lr=float(spec["base_lr"]),
            device=device,
            with_store_group=True,
            weight_decay=float(spec["weight_decay"]),
        )
        splits = (8, 8) if smoke else tuple(int(s) for s in spec["default_splits"])
        if sum(splits) != eff_bs:
            half = eff_bs // 2
            splits = (half, eff_bs - half)

        h_rms_buf: list[float] = []

        def _pre_hook(_mod: Any, inp: tuple[torch.Tensor, ...]) -> None:
            x = inp[0].detach().float()
            h_rms_buf.append(float(torch.sqrt(x.pow(2).mean()).item()))

        hook_h = model.lm_head.register_forward_pre_hook(_pre_hook)
        rng_data = np.random.default_rng(seed + 404)
        traj: list[dict[str, Any]] = []
        all_finite = True

        try:
            for st in range(1, eff_steps + 1):
                model.train()
                # Short linear warmup over first 10 steps
                warm_scale = min(1.0, float(st) / float(max(1, min(10, eff_steps))))
                eff_lr = float(spec["base_lr"]) * warm_scale
                for pg in opt.param_groups:
                    pg["lr"] = eff_lr * float(pg.get("lr_mult", 1.0))

                xb_raw, yb_raw = sample_memmap_batch(train_mm, eff_bs, eff_seq, rng_data, device)
                xb_f, yb_f = sort_batch_by_spacebyte_chunks(xb_raw, yb_raw)
                yb_f = torch.where(yb_f == 0, torch.full_like(yb_f, -100), yb_f)

                opt.zero_grad(set_to_none=True)
                h_rms_buf.clear()
                ce_acc = 0.0
                off = 0
                for sz in splits:
                    xb = xb_f[off : off + sz]
                    yb = yb_f[off : off + sz]
                    off += sz
                    wt = float(sz) / float(eff_bs)
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            lg = model(xb, run_store=True)
                            ce = F.cross_entropy(
                                lg.reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100
                            )
                            loss = (ce + V7_SPARSITY_WEIGHT * model.get_sparsity_loss()) * wt
                    else:
                        lg = model(xb, run_store=True)
                        ce = F.cross_entropy(
                            lg.reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100
                        )
                        loss = (ce + V7_SPARSITY_WEIGHT * model.get_sparsity_loss()) * wt
                    loss.backward()
                    ce_acc += float(ce.detach().item()) * wt

                gn = float(torch.nn.utils.clip_grad_norm_(opt.trainable_params, 1.0).item())
                if not (np.isfinite(ce_acc) and np.isfinite(gn)):
                    all_finite = False
                    break
                opt.step()

                if st in probe_steps:
                    traj.append(
                        {
                            "step": st,
                            "ce": round(ce_acc, 4),
                            "grad_norm": round(gn, 4),
                            "h_rms": round(float(np.mean(h_rms_buf)) if h_rms_buf else 0.0, 4),
                        }
                    )
        finally:
            hook_h.remove()

        peak_mb = (
            round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1)
            if (device == "cuda" and torch.cuda.is_available())
            else 0.0
        )
        results[tier] = {
            "params": n_params,
            "ram_32k_kb": ram_32k_kb,
            "base_lr": float(spec["base_lr"]),
            "weight_decay": float(spec["weight_decay"]),
            "ckpt_info": ckpt_info,
            "peak_alloc_mb": peak_mb,
            "all_finite": all_finite,
            "trajectory": traj,
        }
        del model, opt
        gc.collect()
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results
