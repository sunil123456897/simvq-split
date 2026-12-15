"""
Phase X4: Full-Scale `Calcite-X S2_25M` Multi-Domain Pretrain (`2.00 GB`, `61,034` steps,
`81.9 B/param`, `0%` repeats) on `RTX 5060 8 GB` (`scripts/phase_x/train_calcite_x_2gb.py`).

Direct apples-to-apples comparison against Phase W `Calcite v7 S3_85M` (`85.5M` active params,
exact same `2.00 GB` 6-domain corpus & `ValMD384`/`Val384` evals) and Phase T `Calcite v7 S2_25M`:
- Architecture: `CalciteXLM` (`CrispSpaceByte` + `6x PureDP(n_h=4)` + `BlockAttnRes` +
  `ByteChunkEngram` (`table_scale=2.0, d_head=24` -> `34.6M` offloadable sparse params,
  `+1.3%` active params) + `DensePtrV6Store Ring512`, `316.7 KB` O(1) GPU RAM @ 32K).
- Optimizer: `MuonAdamWHybrid(polar4)` wrapped with `MagmaMuonWrapper` (`tau=2.0, p=0.5`)
  + dedicated `store_lr_mult` (`2.0 -> 1.0`) + dedicated `engram_lr_mult` (`wd=0.0`).
- Speed & WDDM safety: `G-Stack 3L -> 6L` @ `25%`, `compile_v7_for_scale`, `sort_batch_by_spacebyte_chunks`,
  `enable_v7_activation_checkpointing`, `ShardedByteStream(max_open_shards=72)` +
  `AsyncShardedPrefetcher(max_prefetch=4)`, atomic `resume.pt` / `plateau.pt` / `final.pt`.

Includes built-in pre-flight probes:
  - `--probe-engram-lr`: fast 500-step `S1_5M` ablation over `engram_lr_mult in {1.0, 3.0, 5.0}`.
  - `--probe-vram`: fast `S2_25M` WDDM VRAM & speed probe for both `3L` and `6L+store` stages.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
from pathlib import Path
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
    DATA_CACHE_DIR,
    eval_val_memmap_bpb,
    load_utf8_corpus_array,
    sample_memmap_batch,
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_x import (  # noqa: E402
    CalciteXConfig,
    CalciteXLM,
    build_calcite_x_tier_config,
    compute_calcite_x_state_cache_kb,
    grow_calcite_x_gstack_half_to_full,
)
from scripts.experiment_velocity import WSDLRSchedule  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_r.compile_v7 import (  # noqa: E402
    sort_batch_by_spacebyte_chunks,
    unwrap_compiled_state_dict,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import V7_SPARSITY_WEIGHT  # noqa: E402
from scripts.phase_r.run_phase_t_pretrain_25m import compute_phase_t_lrs  # noqa: E402
from scripts.phase_x.calcite_x_modules import MagmaMuonWrapper  # noqa: E402
from scripts.phase_x.run_phase_x1_lang_tournament import (  # noqa: E402
    DOMAIN_WEIGHTS,
    MULTIDOMAIN_DIR,
    PHASE_X_OUT_DIR,
    build_in_ram_multidomain_batches,
    eval_memmap_per_seq_bpb,
    paired_ci_95,
)
from scripts.scale_v7.checkpointing import (  # noqa: E402
    VALID_CKPT_MODES,
    compile_v7_for_scale,
    enable_v7_activation_checkpointing,
)
from scripts.scale_v7.scale_configs import SCALE_TIER_SPECS  # noqa: E402
from scripts.scale_v7.sharded_stream import (  # noqa: E402
    _resolve_manifest_entries,
)


class SuperBlockShardedLoader:
    """
    Zero-seek sequential super-block dataloader for 2.00 GB multi-domain shards:
    Partitions each domain's disjoint `(seq_len + 1)` windows into `n_blocks` contiguous
    slices (~100 MB / block = ~200 MB uint16 in RAM, loaded sequentially in < 1s once every
    ~3,000 steps -> `io ~ 0.1 ms/step` instead of 579 ms/step random cold disk seeks!).
    Guarantees 0% repeats across 1.0 epoch, exact domain mix in every super-block, and
    bit-exact resumability via `state_dict()` / `load_state_dict()`.
    """

    def __init__(
        self,
        manifest_path: Path,
        *,
        seq_len: int,
        batch_size: int,
        n_blocks: int = 20,
        seed: int = 2026,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.seq_len = int(seq_len)
        self.win_stride = self.seq_len + 1
        self.batch_size = int(batch_size)
        self.n_blocks = max(1, int(n_blocks))
        self.seed = int(seed)

        entries = _resolve_manifest_entries(self.manifest_path)
        by_dom: dict[str, list[tuple[Path, int]]] = {}
        for e in entries:
            sp = Path(e["path"])
            n_tok = int(e["n_tokens"])
            n_win = n_tok // self.win_stride
            if n_win > 0:
                by_dom.setdefault(str(e["domain"]), []).append((sp, n_win))

        self._doms = sorted(by_dom.keys())
        self._dom_shards = by_dom
        self._dom_tot_wins = {d: sum(w for _, w in by_dom[d]) for d in self._doms}

        # Precompute exact per-block batch counts so `steps_per_epoch` is exact
        self._block_win_ranges: list[dict[str, tuple[int, int]]] = []
        self._block_steps: list[int] = []
        for b in range(self.n_blocks):
            ranges: dict[str, tuple[int, int]] = {}
            tot_w = 0
            for d in self._doms:
                dw = self._dom_tot_wins[d]
                lo = (dw * b) // self.n_blocks
                hi = (dw * (b + 1)) // self.n_blocks
                ranges[d] = (lo, hi)
                tot_w += hi - lo
            self._block_win_ranges.append(ranges)
            self._block_steps.append(tot_w // self.batch_size)

        self.steps_per_epoch = int(sum(self._block_steps))
        self._epoch = 0
        self._block_idx = 0
        self._step_in_block = 0
        self._loaded_key: tuple[int, int] | None = None
        self._x_cur: np.ndarray | None = None
        self._y_cur: np.ndarray | None = None

    def _read_dom_slice(self, dom: str, win_lo: int, win_hi: int) -> np.ndarray:
        need = win_hi - win_lo
        if need <= 0:
            return np.empty((0, self.win_stride), dtype=np.uint16)
        parts: list[np.ndarray] = []
        cur = 0
        for sp, nw in self._dom_shards[dom]:
            s_lo = cur
            s_hi = cur + nw
            cur = s_hi
            ov_lo = max(win_lo, s_lo)
            ov_hi = min(win_hi, s_hi)
            if ov_hi > ov_lo:
                mm = np.memmap(sp, dtype=np.uint16, mode="r")
                tok_lo = (ov_lo - s_lo) * self.win_stride
                tok_hi = (ov_hi - s_lo) * self.win_stride
                arr = np.array(mm[tok_lo:tok_hi], dtype=np.uint16, copy=True).reshape(
                    ov_hi - ov_lo, self.win_stride
                )
                parts.append(arr)
                if hasattr(mm, "_mmap") and mm._mmap is not None:
                    mm._mmap.close()
        return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

    def _ensure_block(self, epoch: int, block_idx: int) -> None:
        key = (int(epoch), int(block_idx))
        if self._loaded_key == key and self._x_cur is not None:
            return
        self._x_cur = None
        self._y_cur = None
        gc.collect()
        # Deterministic epoch-shuffled block order
        b_order = np.random.default_rng(self.seed + 99991 * epoch).permutation(self.n_blocks)
        phys_b = int(b_order[block_idx])
        ranges = self._block_win_ranges[phys_b]
        chunks = [self._read_dom_slice(d, *ranges[d]) for d in self._doms]
        all_w = np.concatenate(chunks, axis=0)
        rng = np.random.default_rng(self.seed + 100003 * epoch + 7919 * phys_b)
        perm = rng.permutation(len(all_w))
        n_use = (len(all_w) // self.batch_size) * self.batch_size
        all_w = all_w[perm[:n_use]]
        n_st = n_use // self.batch_size
        self._x_cur = np.ascontiguousarray(all_w[:, :-1].reshape(n_st, self.batch_size, self.seq_len))
        self._y_cur = np.ascontiguousarray(all_w[:, 1:].reshape(n_st, self.batch_size, self.seq_len))
        self._loaded_key = key

    def next_batch(self, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_block(self._epoch, self._block_idx)
        assert self._x_cur is not None and self._y_cur is not None
        xb = torch.from_numpy(self._x_cur[self._step_in_block].astype(np.int64, copy=False))
        yb = torch.from_numpy(self._y_cur[self._step_in_block].astype(np.int64, copy=False))
        self._step_in_block += 1
        if self._step_in_block >= self._x_cur.shape[0]:
            self._step_in_block = 0
            self._block_idx += 1
            if self._block_idx >= self.n_blocks:
                self._block_idx = 0
                self._epoch += 1
        if device == "cuda" and torch.cuda.is_available():
            return xb.pin_memory().to("cuda", non_blocking=True), yb.pin_memory().to("cuda", non_blocking=True)
        return xb.to(device), yb.to(device)

    def state_dict(self) -> dict[str, Any]:
        return {
            "epoch": int(self._epoch),
            "block_idx": int(self._block_idx),
            "step_in_block": int(self._step_in_block),
            "n_blocks": int(self.n_blocks),
            "seed": int(self.seed),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._epoch = int(state["epoch"])
        self._block_idx = int(state["block_idx"])
        self._step_in_block = int(state["step_in_block"])
        self._loaded_key = None
        self._x_cur = None
        self._y_cur = None


DEFAULT_SAVE_DIR = DATA_CACHE_DIR / "phase_x4_calcite_x_s2_25m_run"
DEFAULT_OUT_JSON = PHASE_X_OUT_DIR / "phase_x4_calcite_x_s2_25m_pretrain.json"


def _amp_ctx(device: str):
    if device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _cuda_cleanup(device: str) -> None:
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_mb(device: str) -> float:
    if device == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    return 0.0


def _save_atomic_pt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _load_state_dict_unwrapped(raw_model: nn.Module, clean_sd: dict[str, torch.Tensor]) -> None:
    cur_keys = list(raw_model.state_dict().keys())
    mapped: dict[str, torch.Tensor] = {}
    for k in cur_keys:
        ck = k.replace("._orig_mod.", ".")
        if ck.startswith("_orig_mod."):
            ck = ck[len("_orig_mod.") :]
        if ck not in clean_sd:
            raise KeyError(f"Missing key `{ck}` (for `{k}`) in checkpoint state_dict.")
        mapped[k] = clean_sd[ck]
    raw_model.load_state_dict(mapped, strict=True)


def _parse_splits(splits_str: str, batch_size: int) -> tuple[int, ...]:
    if splits_str:
        parts = tuple(int(x.strip()) for x in splits_str.split(",") if x.strip())
        if sum(parts) != batch_size or any(p <= 0 for p in parts):
            raise ValueError(f"--micro-splits {parts} must sum to batch_size={batch_size}")
        return parts
    if batch_size == 64:
        return (32, 16, 16)
    if batch_size <= 16:
        return (batch_size,)
    half = batch_size // 2
    return (half, batch_size - half)


class ResumableMagmaWrapper(MagmaMuonWrapper):
    """Extends `MagmaMuonWrapper` with deterministic `state_dict()` / `load_state_dict()`."""

    def state_dict(self) -> dict[str, Any]:
        mg = self.base_opt.muon_group
        ema_list: list[float] = []
        if mg is not None:
            for p in mg["params"]:
                ema_list.append(float(self._s_ema.get(id(p), 0.5)))
        return {
            "base_opt": self.base_opt.state_dict(),
            "ema_list": ema_list,
            "rng_state": self._rng.get_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.base_opt.load_state_dict(state["base_opt"])
        mg = self.base_opt.muon_group
        ema_list = state.get("ema_list") or []
        self._s_ema = {}
        if mg is not None and len(ema_list) == len(mg["params"]):
            for p, val in zip(mg["params"], ema_list):
                self._s_ema[id(p)] = float(val)
        if state.get("rng_state") is not None:
            self._rng.set_state(state["rng_state"])


def make_calcite_x_opt(
    model: CalciteXLM,
    *,
    base_lr: float,
    weight_decay: float,
    device: str,
    with_store_group: bool,
    engram_lr_mult: float = 1.0,
    use_magma: bool = True,
    seed: int = 2026,
) -> Any:
    """
    Constructs `MuonAdamWHybrid(polar4)` with:
      - Dedicated AdamW group `is_store_group=True` for `semantic_store.*` (0 in Muon).
      - Dedicated AdamW group `is_engram_emb_group=True` (`wd=0.0`, `lr_mult=engram_lr_mult`)
        for `engram_emb_tables.*` (0 in Muon).
      - Optional `ResumableMagmaWrapper` on Muon 2D trunk blocks.
    """
    opt = MuonAdamWHybrid(
        model,
        base_lr=float(base_lr),
        muon_lr_mult=5.0,
        weight_decay=float(weight_decay),
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="polar4",
    )
    if opt.adamw is not None:
        store_ids = (
            {
                id(p)
                for n, p in model.named_parameters()
                if n.startswith("semantic_store.") and p.requires_grad
            }
            if with_store_group
            else set()
        )
        engram_emb_ids = {
            id(p)
            for n, p in model.named_parameters()
            if "engram_emb_tables." in n and p.requires_grad
        }
        if opt.muon_group is not None:
            bad_st = [p for p in opt.muon_group["params"] if id(p) in store_ids]
            bad_en = [p for p in opt.muon_group["params"] if id(p) in engram_emb_ids]
            assert not bad_st, "semantic_store params must be 100% AdamW"
            assert not bad_en, "engram_emb_tables params must be 100% AdamW"

        new_groups: list[dict[str, Any]] = []
        for g in opt.adamw.param_groups:
            p_other = [p for p in g["params"] if id(p) not in store_ids and id(p) not in engram_emb_ids]
            p_store = [p for p in g["params"] if id(p) in store_ids]
            p_engram = [p for p in g["params"] if id(p) in engram_emb_ids]
            if p_other:
                g_k = {k: v for k, v in g.items() if k != "params"}
                g_k["params"] = p_other
                g_k["is_store_group"] = False
                g_k["is_engram_emb_group"] = False
                new_groups.append(g_k)
            if p_store:
                g_s = {k: v for k, v in g.items() if k != "params"}
                g_s["params"] = p_store
                g_s["lr_mult"] = 1.0
                g_s["is_store_group"] = True
                g_s["is_engram_emb_group"] = False
                new_groups.append(g_s)
            if p_engram:
                g_e = {k: v for k, v in g.items() if k != "params"}
                g_e["params"] = p_engram
                g_e["weight_decay"] = 0.0
                g_e["lr_mult"] = float(engram_lr_mult)
                g_e["is_store_group"] = False
                g_e["is_engram_emb_group"] = True
                new_groups.append(g_e)

        use_fused = device == "cuda" and torch.cuda.is_available()
        opt.adamw = torch.optim.AdamW(new_groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
        opt._sync_param_groups()

    if use_magma:
        return ResumableMagmaWrapper(opt, tau=2.0, keep_prob=0.5, ema_beta=0.9, seed=seed + 77)
    return opt


def apply_calcite_x_lrs(
    opt: Any,
    eff_lr: float,
    store_lr_mult: float,
    engram_lr_mult: float,
) -> None:
    for pg in opt.param_groups:
        if bool(pg.get("is_store_group", False)):
            mult = float(store_lr_mult)
        elif bool(pg.get("is_engram_emb_group", False)):
            mult = float(engram_lr_mult)
        else:
            mult = float(pg.get("lr_mult", 1.0))
        pg["lr"] = float(eff_lr) * mult


def _compile_calcite_x_stage(
    model: CalciteXLM, *, ckpt_mode: str, use_compile: bool, device: str
) -> dict[str, Any]:
    compile_info: dict[str, Any] = {}
    if use_compile and device == "cuda" and torch.cuda.is_available():
        compile_info = compile_v7_for_scale(model, ckpt_mode=ckpt_mode, is_qat=False)
    ckpt_info = enable_v7_activation_checkpointing(model, mode=ckpt_mode)
    return {"compile_info": compile_info, "ckpt_info": ckpt_info}


@torch.no_grad()
def _fixed_val_ce_probe(
    model: CalciteXLM, val_mm: np.ndarray, *, seq_len: int, device: str, n_batches: int = 8, bs: int = 8
) -> float:
    was_train = model.training
    model.eval()
    rng = np.random.default_rng(424242)
    ces: list[float] = []
    for _ in range(n_batches):
        xb, yb = sample_memmap_batch(val_mm, bs, seq_len, rng, device)
        yb = torch.where(yb == 0, torch.full_like(yb, -100), yb)
        with _amp_ctx(device):
            lg = model(xb, run_store=bool(model.semantic_store is not None))
        ce = float(
            F.cross_entropy(
                lg.float().reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100
            ).item()
        )
        ces.append(ce)
    if was_train:
        model.train()
    return float(np.mean(ces))


def _train_step_microbatched(
    model: CalciteXLM,
    opt: Any,
    xb: torch.Tensor,
    yb: torch.Tensor,
    splits: tuple[int, ...],
    *,
    device: str,
    run_store: bool,
) -> tuple[bool, float, float]:
    """Runs one full gradient-accumulated step with chunk-length sorting & NaN guard."""
    B = int(xb.size(0))
    if device == "cuda" and len(splits) > 1:
        xb, yb = sort_batch_by_spacebyte_chunks(
            xb, yb, max_span=model.cfg.max_utf8_bytes, pad_token_id=model.cfg.pad_token_id
        )

    opt.zero_grad(set_to_none=True)
    ce_acc = 0.0
    sp_acc = 0.0
    off = 0
    for sz in splits:
        xm = xb[off : off + sz]
        ym = yb[off : off + sz]
        off += sz
        ym_ce = torch.where(ym == 0, torch.full_like(ym, -100), ym)
        weight = float(sz) / float(B)

        with _amp_ctx(device):
            logits = model(xm, run_store=run_store)
            ce = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                ym_ce.reshape(-1),
                ignore_index=-100,
            )
            sp = model.get_sparsity_loss().float() if run_store else ce.new_zeros(())
            loss = (ce + float(V7_SPARSITY_WEIGHT) * sp) * weight

        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            return False, float("nan"), float("nan")
        loss.backward()
        ce_acc += float(ce.detach().item()) * weight
        sp_acc += float(sp.detach().item()) * weight

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not torch.isfinite(grad_norm):
        opt.zero_grad(set_to_none=True)
        return False, float("nan"), float("nan")
    opt.step()
    return True, ce_acc, sp_acc


# ======================================================================================
# PRE-FLIGHT PROBE 1: `engram_lr_mult` (`1.0` vs `3.0` vs `5.0`) on S1_5M (500 steps)
# ======================================================================================


def run_probe_engram_lr(*, device: str, seed: int, steps: int = 500) -> dict[str, Any]:
    print(f"\n=== [Pre-Flight Probe 1: engram_lr_mult (1.0 / 3.0 / 5.0) on S1_5M, {steps} steps] ===", flush=True)
    val_md_mm = load_utf8_corpus_array(MULTIDOMAIN_DIR / "val_multidomain.u16.bin")
    x_batches, y_batches = build_in_ram_multidomain_batches(
        MULTIDOMAIN_DIR / "manifest.json",
        domain_weights=DOMAIN_WEIGHTS,
        total_steps=steps,
        batch_size=64,
        seq_len=512,
        seed=seed + 300,
    )
    spec = SCALE_TIER_SPECS["S1_5M"]
    base_lr = float(spec["base_lr"])
    min_lr = float(spec["min_lr"])
    wd = float(spec["weight_decay"])

    results: dict[str, Any] = {"steps": steps, "arms": {}}
    base_arr: np.ndarray | None = None
    best_mult = 1.0
    best_bpb = 999.0

    for mult in (1.0, 3.0, 5.0):
        tag = f"engram_lr_{mult:.1f}x"
        _cuda_cleanup(device)
        set_all_seeds(seed)
        cfg = build_calcite_x_tier_config(
            "S1_5M",
            half_depth=False,
            use_semantic_store=False,
            engram_enabled=True,
            engram_d_head=16,
            engram_table_scale=1.0,
            use_fast_kernels=(device == "cuda"),
        )
        model = CalciteXLM(cfg).to(device)
        opt = make_calcite_x_opt(
            model,
            base_lr=base_lr,
            weight_decay=wd,
            device=device,
            with_store_group=False,
            engram_lr_mult=mult,
            use_magma=True,
            seed=seed,
        )
        wsd = WSDLRSchedule(
            base_lr=base_lr,
            min_lr=min_lr,
            total_steps=steps,
            warmup_steps=max(5, int(round(0.06 * steps))),
            decay_steps=max(10, int(round(0.20 * steps))),
            decay_mode="cosine",
        )
        t0 = time.perf_counter()
        nans = 0
        model.train()
        for step in range(1, steps + 1):
            lr_now = wsd.lr_at(step)
            apply_calcite_x_lrs(opt, lr_now, store_lr_mult=1.0, engram_lr_mult=mult)
            xb = torch.from_numpy(x_batches[step - 1].astype(np.int64, copy=False)).to(device)
            yb = torch.from_numpy(y_batches[step - 1].astype(np.int64, copy=False)).to(device)
            ok, _, _ = _train_step_microbatched(
                model, opt, xb, yb, (32, 32), device=device, run_store=False
            )
            if not ok:
                nans += 1
        sync_if_cuda(device)
        dt = time.perf_counter() - t0
        val_bpb, arr, _ = eval_memmap_per_seq_bpb(
            model, val_md_mm, n_seqs=256, seq_len=512, eval_bs=16, seed=seed + 900, device=device
        )
        ci = {}
        if base_arr is None:
            base_arr = arr
        else:
            ci = paired_ci_95(arr, base_arr)
        results["arms"][tag] = {
            "engram_lr_mult": mult,
            "val_md256_bpb": round(val_bpb, 5),
            "paired_vs_1x": ci,
            "nan_skips": nans,
            "elapsed_sec": round(dt, 2),
        }
        print(
            f"  [{tag}] ValMD256={val_bpb:.5f} | ci={ci} | nan={nans} | {dt:.1f}s",
            flush=True,
        )
        if nans == 0 and val_bpb < best_bpb:
            best_bpb = val_bpb
            best_mult = mult
        del model, opt
        _cuda_cleanup(device)

    results["winner_engram_lr_mult"] = best_mult
    save_json_atomic(PHASE_X_OUT_DIR / "phase_x4_engram_lr_probe.json", results)
    print(f"  [Probe 1 WINNER] engram_lr_mult = {best_mult:.1f}x (ValMD256={best_bpb:.5f})", flush=True)
    return results


# ======================================================================================
# PRE-FLIGHT PROBE 2: Real S2_25M WDDM VRAM, `compile`, `G-Stack`, and Stream Speed
# ======================================================================================


def run_probe_vram(
    *,
    device: str,
    seed: int,
    table_scale: float,
    d_head: int,
    ckpt_mode: str,
    splits: tuple[int, ...],
    use_compile: bool,
) -> dict[str, Any]:
    print(
        f"\n=== [Pre-Flight Probe 2: S2_25M WDDM VRAM & Speed | scale={table_scale} d_head={d_head} "
        f"ckpt={ckpt_mode} splits={splits} compile={use_compile}] ===",
        flush=True,
    )
    val_md_mm = load_utf8_corpus_array(MULTIDOMAIN_DIR / "val_multidomain.u16.bin")
    loader = SuperBlockShardedLoader(
        MULTIDOMAIN_DIR / "manifest.json",
        seq_len=512,
        batch_size=64,
        n_blocks=20,
        seed=seed,
    )
    out: dict[str, Any] = {
        "table_scale": table_scale,
        "d_head": d_head,
        "ckpt_mode": ckpt_mode,
        "splits": list(splits),
        "use_compile": use_compile,
    }
    for stage_tag, half_depth, use_store in [
        ("stage1_3L_nostore", True, False),
        ("stage2_6L_with_store", False, True),
    ]:
        _cuda_cleanup(device)
        set_all_seeds(seed)
        cfg = build_calcite_x_tier_config(
            "S2_25M",
            half_depth=half_depth,
            use_semantic_store=use_store,
            engram_enabled=True,
            engram_d_head=d_head,
            engram_table_scale=table_scale,
            store_max_entries=512,
            use_fast_kernels=(device == "cuda"),
        )
        model = CalciteXLM(cfg).to(device)
        p_info = model.count_params_breakdown()
        _compile_calcite_x_stage(model, ckpt_mode=ckpt_mode, use_compile=use_compile, device=device)
        opt = make_calcite_x_opt(
            model,
            base_lr=1.2e-3,
            weight_decay=0.04,
            device=device,
            with_store_group=use_store,
            engram_lr_mult=5.0,
            use_magma=True,
            seed=seed,
        )
        step_ms: list[float] = []
        io_ms: list[float] = []
        model.train()
        for i in range(12):
            ti0 = time.perf_counter()
            xb, yb = loader.next_batch(device)
            sync_if_cuda(device)
            ti1 = time.perf_counter()
            ok, ce_v, _ = _train_step_microbatched(
                model, opt, xb, yb, splits, device=device, run_store=use_store
            )
            sync_if_cuda(device)
            t1 = time.perf_counter()
            assert ok and math.isfinite(ce_v), f"Non-finite step in {stage_tag} iter {i}"
            if i >= 4:
                io_ms.append((ti1 - ti0) * 1000.0)
                step_ms.append((t1 - ti0) * 1000.0)
        _ = _fixed_val_ce_probe(model, val_md_mm, seq_len=512, device=device, n_batches=4, bs=16)
        peak_mb = _peak_vram_mb(device)
        med_ms = float(np.median(step_ms))
        med_io = float(np.median(io_ms))
        cache_kb = compute_calcite_x_state_cache_kb(cfg, seq_len=32768, dtype_bytes=2)
        out[stage_tag] = {
            "params": p_info,
            "median_ms_per_step": round(med_ms, 2),
            "median_io_ms": round(med_io, 2),
            "peak_vram_mb": round(peak_mb, 1),
            "cache_32k_kb_bf16": round(cache_kb, 2),
            "wddm_safe": bool(peak_mb <= 5500.0),
        }
        print(
            f"  [{stage_tag}] active={p_info['active_dense_params']:,} | sparse={p_info['sparse_engram_params']:,} | "
            f"step={med_ms:.1f} ms (io={med_io:.1f} ms) | peak_VRAM={peak_mb:.1f} MB | "
            f"32K_cache={cache_kb:.2f} KB | safe={peak_mb <= 5500.0}",
            flush=True,
        )
        del model, opt
        _cuda_cleanup(device)

    # Project total 2.00 GB (61,034 steps) runtime
    s1_ms = out["stage1_3L_nostore"]["median_ms_per_step"]
    s2_ms = out["stage2_6L_with_store"]["median_ms_per_step"]
    est_hours = ((15258 * s1_ms) + (45776 * s2_ms)) / (1000.0 * 3600.0)
    out["projected_2gb_hours"] = round(est_hours, 2)
    save_json_atomic(PHASE_X_OUT_DIR / "phase_x4_s2_vram_probe.json", out)
    print(f"  [Projected 2.00 GB (61,034 steps) runtime]: {est_hours:.2f} hours", flush=True)
    return out


# ======================================================================================
# FULL 2.00 GB PRETRAIN (`61,034` steps, `G-Stack 3L -> 6L`, `DensePtrV6Store`, `Magma`)
# ======================================================================================


def run_pretrain(args: argparse.Namespace) -> dict[str, Any]:
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    smoke = bool(args.smoke)
    seed = int(args.seed)
    set_all_seeds(seed)
    _cuda_cleanup(device)
    if device == "cuda":
        torch.set_float32_matmul_precision("high")

    tier = str(args.tier)
    spec = SCALE_TIER_SPECS[tier]
    base_lr = float(args.base_lr if args.base_lr is not None else spec["base_lr"])
    min_lr = float(args.min_lr if args.min_lr is not None else spec["min_lr"])
    wd = float(args.weight_decay if args.weight_decay is not None else spec["weight_decay"])
    engram_lr_mult = float(args.engram_lr_mult)
    store_lr_mult_peak = float(args.store_lr_mult)
    seq_len = 128 if smoke else int(args.seq_len)
    batch_size = 16 if smoke else int(args.batch_size)
    splits = (8, 8) if smoke else _parse_splits(args.micro_splits, batch_size)
    eval_bs = 4 if smoke else 16
    eval_nb = 4 if smoke else 24  # 24 * 16 = 384 exact canonical slice

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    resume_path = save_dir / "resume.pt"
    plateau_path = save_dir / "plateau.pt"
    final_path = save_dir / "final.pt"
    metrics_jsonl = save_dir / "metrics.jsonl"

    source_path = Path(args.source)
    val_md_mm = load_utf8_corpus_array(Path(args.val_md_bin))
    val_ow_mm = load_utf8_corpus_array(Path(args.val_bin))

    stream = SuperBlockShardedLoader(
        source_path,
        seq_len=seq_len,
        batch_size=batch_size,
        n_blocks=(2 if smoke else 20),
        seed=seed,
    )
    ep1_steps = int(stream.steps_per_epoch)
    total_steps = (
        16
        if smoke
        else (
            int(args.max_steps)
            if args.max_steps is not None
            else max(1, int(round(ep1_steps * float(args.epochs))))
        )
    )
    stack_step = int(round(float(args.stack_frac) * total_steps)) if args.gstack else 0
    decay_start_step = int(round((1.0 - float(args.decay_frac)) * total_steps))
    warmup_steps = 2 if smoke else int(args.warmup_steps)
    rewarm_steps = 2 if smoke else int(args.rewarm_steps)

    cfg_half = build_calcite_x_tier_config(
        tier,
        half_depth=True,
        use_semantic_store=False,
        engram_enabled=True,
        engram_d_head=int(args.engram_d_head),
        engram_table_scale=float(args.engram_table_scale),
        store_max_entries=int(args.store_max_entries),
        use_fast_kernels=(device == "cuda"),
        smoke=smoke,
    )
    cfg_full = build_calcite_x_tier_config(
        tier,
        half_depth=False,
        use_semantic_store=True,
        engram_enabled=True,
        engram_d_head=int(args.engram_d_head),
        engram_table_scale=float(args.engram_table_scale),
        store_max_entries=int(args.store_max_entries),
        use_fast_kernels=(device == "cuda"),
        smoke=smoke,
    )

    # Check if resuming from existing `resume.pt`
    start_step = 1
    in_full_stage = not bool(args.gstack)
    nan_skips = 0
    gstack_jump_ce: float | None = None
    trajectory: list[dict[str, Any]] = []
    elapsed_prev_sec = 0.0
    plateau_saved = False

    if args.resume and resume_path.is_file():
        print(f"  [RESUME] Loading {resume_path}...", flush=True)
        blob = torch.load(resume_path, map_location="cpu", weights_only=False)
        start_step = int(blob["step"]) + 1
        in_full_stage = bool(blob["in_full_stage"])
        nan_skips = int(blob.get("nan_skips", 0))
        gstack_jump_ce = blob.get("gstack_jump_ce")
        trajectory = list(blob.get("trajectory") or [])
        elapsed_prev_sec = float(blob.get("elapsed_sec", 0.0))
        plateau_saved = bool(blob.get("plateau_saved", False))
        stream.load_state_dict(blob["stream_state"])

        active_cfg = cfg_full if in_full_stage else cfg_half
        model = CalciteXLM(active_cfg).to(device)
        _load_state_dict_unwrapped(model, blob["model_state_dict"])
        _compile_calcite_x_stage(
            model, ckpt_mode=str(args.ckpt_mode), use_compile=bool(args.use_compile), device=device
        )
        opt = make_calcite_x_opt(
            model,
            base_lr=base_lr,
            weight_decay=wd,
            device=device,
            with_store_group=in_full_stage,
            engram_lr_mult=engram_lr_mult,
            use_magma=bool(args.use_magma),
            seed=seed,
        )
        opt.load_state_dict(blob["opt_state_dict"])
        print(
            f"  [RESUME OK] step={start_step}/{total_steps} | full_stage={in_full_stage} | "
            f"prev_time={elapsed_prev_sec/60.0:.1f}m",
            flush=True,
        )
    else:
        active_cfg = cfg_full if in_full_stage else cfg_half
        model = CalciteXLM(active_cfg).to(device)
        _compile_calcite_x_stage(
            model, ckpt_mode=str(args.ckpt_mode), use_compile=bool(args.use_compile), device=device
        )
        opt = make_calcite_x_opt(
            model,
            base_lr=base_lr,
            weight_decay=wd,
            device=device,
            with_store_group=in_full_stage,
            engram_lr_mult=engram_lr_mult,
            use_magma=bool(args.use_magma),
            seed=seed,
        )

    p_full = CalciteXLM(cfg_full).count_params_breakdown()
    cache_32k_kb = compute_calcite_x_state_cache_kb(cfg_full, seq_len=32768, dtype_bytes=2)
    print(
        f"\n=== [Phase X4 Calcite-X Pretrain] tier={tier} | steps={total_steps:,} ({(total_steps*batch_size*seq_len)/1e6:.2f} MB) | "
        f"active={p_full['active_dense_params']:,} | sparse={p_full['sparse_engram_params']:,} | "
        f"32K_RAM={cache_32k_kb:.2f} KB | G-Stack@{stack_step} | decay@{decay_start_step} | "
        f"engram_lr={engram_lr_mult}x | magma={args.use_magma} | splits={splits} ===",
        flush=True,
    )

    # Exact Phase W milestone steps for 1-to-1 trajectory comparison
    milestone_steps = (
        {4, 8, 12, total_steps}
        if smoke
        else {3000, 9000, 15000, 18000, 30000, 42000, 51000, 57000, total_steps}
    )

    t_run0 = time.perf_counter()
    recent_ms: list[float] = []
    peak_overall_mb = 0.0
    last_good_sd_cpu: dict[str, torch.Tensor] | None = None

    model.train()
    for step in range(start_step, total_steps + 1):
        # G-Stack transition at `stack_step + 1` (after finishing step `stack_step`)
        if (not in_full_stage) and stack_step > 0 and step == stack_step + 1:
            pre_ce = _fixed_val_ce_probe(
                model, val_md_mm, seq_len=seq_len, device=device, n_batches=(4 if smoke else 8), bs=8
            )
            sd_half = unwrap_compiled_state_dict(model)
            sd_full = grow_calcite_x_gstack_half_to_full(sd_half, cfg_full, upper_out_scale=0.5)

            del model, opt
            _cuda_cleanup(device)

            in_full_stage = True
            model = CalciteXLM(cfg_full).to(device)
            model.load_state_dict(sd_full, strict=True)
            post_ce = _fixed_val_ce_probe(
                model, val_md_mm, seq_len=seq_len, device=device, n_batches=(4 if smoke else 8), bs=8
            )
            gstack_jump_ce = round(post_ce - pre_ce, 5)
            print(
                f"\n  [G-STACK 3L->6L @ step {stack_step}] pre_val_ce={pre_ce:.4f} -> "
                f"post_val_ce={post_ce:.4f} | jump_ce={gstack_jump_ce:+.5f}",
                flush=True,
            )
            _compile_calcite_x_stage(
                model, ckpt_mode=str(args.ckpt_mode), use_compile=bool(args.use_compile), device=device
            )
            opt = make_calcite_x_opt(
                model,
                base_lr=base_lr,
                weight_decay=wd,
                device=device,
                with_store_group=True,
                engram_lr_mult=engram_lr_mult,
                use_magma=bool(args.use_magma),
                seed=seed + 1000,
            )
            model.train()
            recent_ms.clear()

        eff_lr, store_m, _ = compute_phase_t_lrs(
            step,
            total_steps=total_steps,
            stack_step=stack_step,
            ep1_steps=total_steps,
            warmup_steps=warmup_steps,
            decay_start_step=decay_start_step,
            rewarm_steps=rewarm_steps,
            base_lr=base_lr,
            min_lr=min_lr,
            store_lr_mult_peak=store_lr_mult_peak,
        )
        apply_calcite_x_lrs(opt, eff_lr, store_lr_mult=store_m, engram_lr_mult=engram_lr_mult)

        # Save plateau checkpoint right before WSD decay starts
        if (not plateau_saved) and step == decay_start_step + 1 and not smoke:
            _save_atomic_pt(
                plateau_path,
                {
                    "cfg": (cfg_full if in_full_stage else cfg_half).to_dict(),
                    "state_dict": unwrap_compiled_state_dict(model),
                    "step": step - 1,
                    "meta": {
                        "tier": tier,
                        "engram_lr_mult": engram_lr_mult,
                        "use_magma": bool(args.use_magma),
                    },
                },
            )
            plateau_saved = True
            print(f"  [PLATEAU SAVED] -> {plateau_path} @ step {step - 1}", flush=True)

        t_s0 = time.perf_counter()
        xb, yb = stream.next_batch(device)
        ok, ce_v, sp_v = _train_step_microbatched(
            model, opt, xb, yb, splits, device=device, run_store=in_full_stage
        )
        sync_if_cuda(device)
        dt_ms = (time.perf_counter() - t_s0) * 1000.0
        recent_ms.append(dt_ms)
        if len(recent_ms) > 50:
            recent_ms.pop(0)

        cur_peak = _peak_vram_mb(device)
        if cur_peak > peak_overall_mb:
            peak_overall_mb = cur_peak
        if cur_peak > float(args.vram_cap_mb):
            raise RuntimeError(
                f"WDDM VRAM guard tripped at step {step}: {cur_peak:.1f} MB > {args.vram_cap_mb} MB"
            )

        if not ok:
            nan_skips += 1
            print(f"  [WARN NaN/Inf skip #{nan_skips} @ step {step}]", flush=True)
            if last_good_sd_cpu is not None and nan_skips >= 3:
                _load_state_dict_unwrapped(model, last_good_sd_cpu)
                print("  [ROLLBACK] Restored last clean checkpoint weights!", flush=True)
            continue

        if step % max(1, int(args.log_every)) == 0 or step == 1 or step in milestone_steps:
            med_ms = float(np.median(recent_ms))
            eta_h = (med_ms * (total_steps - step)) / (1000.0 * 3600.0)
            bytes_mb = (step * batch_size * seq_len) / 1e6
            print(
                f"  [step {step:5d}/{total_steps} | {bytes_mb:7.1f} MB | {'6L+st' if in_full_stage else '3L   '}] "
                f"ce={ce_v:.4f} (bpb={ce_v/math.log(2.0):.4f}) | lr={eff_lr:.2e} st={store_m:.2f} | "
                f"{med_ms:.1f} ms/st | VRAM={cur_peak:.0f} MB | ETA={eta_h:.2f}h",
                flush=True,
            )

        if step in milestone_steps:
            model.eval()
            val_ow = float(
                eval_val_memmap_bpb(model, val_ow_mm, seq_len, eval_nb, eval_bs, device)
            )
            val_md = float(
                eval_val_memmap_bpb(model, val_md_mm, seq_len, eval_nb, eval_bs, device)
            )
            model.train()
            rec = {
                "step": int(step),
                "stage": "6L_store" if in_full_stage else "3L",
                "bytes_mb": round((step * batch_size * seq_len) / 1e6, 2),
                "eff_lr": round(eff_lr, 7),
                "store_lr_mult": round(store_m, 3),
                "train_ce": round(ce_v, 5),
                "val384_bpb": round(val_ow, 5),
                "val_md384_bpb": round(val_md, 5),
                "median_ms_per_step": round(float(np.median(recent_ms)), 2),
                "peak_vram_mb": round(cur_peak, 1),
                "elapsed_sec": round(elapsed_prev_sec + (time.perf_counter() - t_run0), 1),
            }
            trajectory.append(rec)
            _append_jsonl(metrics_jsonl, rec)
            print(
                f"  >>> [MILESTONE step {step:5d}] Val384={val_ow:.4f} | ValMD384={val_md:.4f} | "
                f"VRAM={cur_peak:.0f} MB <<<",
                flush=True,
            )

        if (step % max(1, int(args.save_every)) == 0 or step == total_steps) and not smoke:
            clean_sd = unwrap_compiled_state_dict(model)
            last_good_sd_cpu = clean_sd
            _save_atomic_pt(
                resume_path,
                {
                    "step": int(step),
                    "in_full_stage": bool(in_full_stage),
                    "cfg": (cfg_full if in_full_stage else cfg_half).to_dict(),
                    "model_state_dict": clean_sd,
                    "opt_state_dict": opt.state_dict(),
                    "stream_state": stream.state_dict(),
                    "nan_skips": int(nan_skips),
                    "gstack_jump_ce": gstack_jump_ce,
                    "trajectory": trajectory,
                    "elapsed_sec": float(elapsed_prev_sec + (time.perf_counter() - t_run0)),
                    "plateau_saved": bool(plateau_saved),
                },
            )

    total_sec = elapsed_prev_sec + (time.perf_counter() - t_run0)
    final_sd = unwrap_compiled_state_dict(model)
    _save_atomic_pt(
        final_path,
        {
            "cfg": (cfg_full if in_full_stage else cfg_half).to_dict(),
            "state_dict": final_sd,
            "packed_2bit_lut": False,
            "packed_int8_engram": False,
            "meta": {
                "phase": "Phase_X4_CalciteX_2GB_Pretrain",
                "tier": tier,
                "total_steps": int(total_steps),
                "total_bytes": int(total_steps * batch_size * seq_len),
                "bytes_per_active_param": round(
                    float(total_steps * batch_size * seq_len) / float(p_full["active_dense_params"]),
                    2,
                ),
                "engram_lr_mult": engram_lr_mult,
                "use_magma": bool(args.use_magma),
                "gstack_jump_ce": gstack_jump_ce,
                "nan_skips": int(nan_skips),
                "peak_vram_mb": round(peak_overall_mb, 1),
                "total_sec": round(total_sec, 1),
            },
        },
    )

    last_m = trajectory[-1] if trajectory else {}
    summary = {
        "phase": "Phase_X4_CalciteX_S2_25M_2GB_Pretrain",
        "tier": tier,
        "smoke": smoke,
        "params": p_full,
        "cache_32k_kb_bf16": round(cache_32k_kb, 2),
        "total_steps": int(total_steps),
        "total_bytes": int(total_steps * batch_size * seq_len),
        "bytes_per_active_param": round(
            float(total_steps * batch_size * seq_len) / float(p_full["active_dense_params"]), 2
        ),
        "base_lr": base_lr,
        "min_lr": min_lr,
        "weight_decay": wd,
        "engram_lr_mult": engram_lr_mult,
        "store_lr_mult_peak": store_lr_mult_peak,
        "use_magma": bool(args.use_magma),
        "gstack_step": int(stack_step),
        "gstack_jump_ce": gstack_jump_ce,
        "nan_skips": int(nan_skips),
        "peak_vram_mb": round(peak_overall_mb, 1),
        "total_sec": round(total_sec, 1),
        "total_hours": round(total_sec / 3600.0, 3),
        "final_val384_bpb": last_m.get("val384_bpb"),
        "final_val_md384_bpb": last_m.get("val_md384_bpb"),
        "final_ckpt": str(final_path),
        "plateau_ckpt": str(plateau_path) if plateau_saved else None,
        "trajectory": trajectory,
    }
    save_json_atomic(Path(args.out), summary)
    print(
        f"\n[Phase X4 DONE] saved -> {final_path} | json -> {args.out} | "
        f"Val384={summary['final_val384_bpb']} | ValMD384={summary['final_val_md384_bpb']} | "
        f"VRAM={peak_overall_mb:.1f} MB | {total_sec/3600.0:.2f}h",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase X4 Calcite-X S2_25M 2GB Multi-Domain Pretrainer")
    ap.add_argument("--probe-engram-lr", action="store_true")
    ap.add_argument("--probe-vram", action="store_true")
    ap.add_argument("--probe-steps", type=int, default=500)
    ap.add_argument("--tier", default="S2_25M", choices=("S1_5M", "S2_25M", "S3_85M"))
    ap.add_argument("--source", default=str(MULTIDOMAIN_DIR / "manifest.json"))
    ap.add_argument("--val-bin", default=str(DATA_CACHE_DIR / "val_utf8.u16.bin"))
    ap.add_argument("--val-md-bin", default=str(MULTIDOMAIN_DIR / "val_multidomain.u16.bin"))
    ap.add_argument("--save-dir", default=str(DEFAULT_SAVE_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--engram-d-head", type=int, default=24)
    ap.add_argument("--engram-table-scale", type=float, default=2.0)
    ap.add_argument("--engram-lr-mult", type=float, default=5.0)
    ap.add_argument("--store-lr-mult", type=float, default=2.0)
    ap.add_argument("--store-max-entries", type=int, default=512)
    ap.add_argument("--ckpt-mode", default="none", choices=VALID_CKPT_MODES)
    ap.add_argument("--gstack", action="store_true", default=True)
    ap.add_argument("--no-gstack", dest="gstack", action="store_false")
    ap.add_argument("--stack-frac", type=float, default=0.25)
    ap.add_argument("--rewarm-steps", type=int, default=300)
    ap.add_argument("--compile", dest="use_compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="use_compile", action="store_false")
    ap.add_argument("--magma", dest="use_magma", action="store_true", default=True)
    ap.add_argument("--no-magma", dest="use_magma", action="store_false")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-splits", default="32,16,16")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--decay-frac", type=float, default=0.15)
    ap.add_argument("--base-lr", type=float, default=None)
    ap.add_argument("--min-lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--vram-cap-mb", type=float, default=5500.0)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    if args.probe_engram_lr:
        run_probe_engram_lr(device=device, seed=int(args.seed), steps=int(args.probe_steps))
        return
    if args.probe_vram:
        splits = _parse_splits(args.micro_splits, int(args.batch_size))
        run_probe_vram(
            device=device,
            seed=int(args.seed),
            table_scale=float(args.engram_table_scale),
            d_head=int(args.engram_d_head),
            ckpt_mode=str(args.ckpt_mode),
            splits=splits,
            use_compile=bool(args.use_compile),
        )
        return

    run_pretrain(args)


if __name__ == "__main__":
    main()
