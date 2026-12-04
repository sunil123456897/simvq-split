"""
Phase T1 (`Calcite v7-Minimal`) — Full-Scale `S2_25M` Pretrain (`2.0` epochs = `1,283.8 MB`,
`53.3 B/param`) on `RTX 5060 8 GB` (`scripts/phase_r/run_phase_t_pretrain_25m.py`).

Combines the verified speedup stack (`Phase S-Train` + `Phase T0` winner `C2_GStack_StoreFrom45_LR2x`):
  - Architecture: `R4_PureDP_PtrV6` (`CrispSpaceByte` + `6x PureDP(n_h=4)` + `BlockAttnRes` +
    `DensePtrV6Store`, `24,079,268` params, `311.5 KB` `O(1)` RAM @ `32K`, `0` attention, `0` tokenizer).
  - Non-overlapping deterministic `EpochWindowSampler` over `data_cache/train_utf8.u16.bin`
    (`641,881,325` bytes/epoch, exact 1-byte shift, bit-exact `--resume`).
  - `G-Stack 3->6` at `25%` of total steps (`~321 MB` fast 3L trunk warmup) -> immediate
    `DensePtrV6Store` activation with `store_lr_mult` (`2.0` hold -> cosine taper to `1.0` by
    end of epoch 1) + WSD cosine decay on final `15%`, saving resumable plateau snapshots
    (`ep1_plateau.pt`, `ep2_plateau.pt`) for zero-waste WSD branching.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.phase_q_common import (  # noqa: E402
    DATA_CACHE_DIR,
    ByteBPETokenizer,
    build_eval_bundles,
    ensure_phase_k_corpus,
    eval_length_extrapolation_bpb,
    eval_openweb_6domains_any_byte_lm,
    eval_val_memmap_bpb,
    eval_zero_shot_icl,
    load_utf8_corpus_array,
    sample_memmap_batch,
    save_json_atomic,
    set_all_seeds,
    sync_if_cuda,
)
from calcite_v7 import (  # noqa: E402
    CalciteV7Config,
    CalciteV7LM,
    build_calcite_v7_r4_config,
)
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402
from scripts.phase_r.compile_v7 import (  # noqa: E402
    compile_v7_modules,
    recommended_sorted_splits,
    sort_batch_by_spacebyte_chunks,
    unwrap_compiled_state_dict,
)
from scripts.phase_r.run_phase_r_probe1_delta_product import PHASE_R_OUT_DIR  # noqa: E402
from scripts.phase_r.run_phase_t0_pretrain_velocity import (  # noqa: E402
    MAX_VRAM_MB,
    _amp_ctx,
    _build_full_and_half_configs,
    _cfg_from_dict,
    _check_vram_mb,
    _compute_step_loss,
    _cuda_cleanup,
    _eval_val_bpb_probe,
    _probe_store_alive,
    _warmup_compile_steps,
    grow_v7_gstack_3_to_6,
)

DEFAULT_OUT_JSON = PHASE_R_OUT_DIR / "phase_t_s2_25m_pretrain.json"
DEFAULT_FINAL_CKPT = PHASE_R_OUT_DIR / "phase_t_s2_25m_ep2_bf16.pt"
DEFAULT_RESUME_CKPT = PHASE_R_OUT_DIR / "phase_t_s2_25m_resume.pt"
DEFAULT_EP1_PLATEAU = PHASE_R_OUT_DIR / "phase_t_s2_25m_ep1_plateau.pt"
DEFAULT_EP2_PLATEAU = PHASE_R_OUT_DIR / "phase_t_s2_25m_ep2_plateau.pt"


class EpochWindowSampler:
    """
    Deterministic non-overlapping epoch window sampler over a 1D `uint16` UTF-8 memmap.

    Every epoch `e` shifts the grid origin by `(e * 257) % seq_len`, partitions all
    disjoint `seq_len`-byte windows, and permutes them with `seed + 100003 * e`.
    Returns `(xb, yb)` with exact 1-byte shift (`yb[:, t] == next_byte(xb[:, t])`),
    matching `sample_memmap_batch` and `_compute_step_loss`.
    """

    def __init__(
        self,
        mm: np.ndarray,
        seq_len: int,
        batch_size: int,
        seed: int = 2026,
    ) -> None:
        self.mm = mm
        self.n_tokens = int(len(mm))
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        if self.n_tokens < self.seq_len + 2:
            raise ValueError(
                f"Corpus too small ({self.n_tokens} tokens) for seq_len={self.seq_len}"
            )
        # Use conservative window count valid for any epoch offset in [0, seq_len - 1]
        self.n_windows = (self.n_tokens - 1 - (self.seq_len - 1)) // self.seq_len
        self.steps_per_epoch = self.n_windows // self.batch_size
        if self.steps_per_epoch < 1:
            raise ValueError(
                f"Corpus has only {self.n_windows} windows < batch_size={self.batch_size}"
            )
        self._cached_epoch: int = -1
        self._cached_perm: np.ndarray | None = None
        self._cached_off: int = 0

    def _ensure_epoch(self, epoch: int) -> None:
        if epoch == self._cached_epoch and self._cached_perm is not None:
            return
        off = (int(epoch) * 257) % self.seq_len
        rng = np.random.default_rng(self.seed + 100003 * int(epoch))
        self._cached_perm = rng.permutation(self.n_windows).astype(np.int64, copy=False)
        self._cached_off = off
        self._cached_epoch = int(epoch)

    def window_starts_at(self, global_step_1based: int) -> np.ndarray:
        """Returns exact start byte indices `[batch_size]` for 1-based `global_step`."""
        idx0 = int(global_step_1based) - 1
        if idx0 < 0:
            raise ValueError(f"global_step must be >= 1, got {global_step_1based}")
        epoch = idx0 // self.steps_per_epoch
        step_in_ep = idx0 % self.steps_per_epoch
        self._ensure_epoch(epoch)
        assert self._cached_perm is not None
        lo = step_in_ep * self.batch_size
        win_ids = self._cached_perm[lo : lo + self.batch_size]
        return self._cached_off + win_ids * self.seq_len

    def batch_at(
        self, global_step_1based: int, device: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self.window_starts_at(global_step_1based)
        span = self.seq_len + 1
        buf = np.empty((self.batch_size, span), dtype=np.int64)
        for i, s in enumerate(starts):
            buf[i] = self.mm[int(s) : int(s) + span]
        t = torch.from_numpy(buf)
        if device == "cuda" and torch.cuda.is_available():
            t = t.pin_memory().to("cuda", non_blocking=True)
        elif device != "cpu":
            t = t.to(device)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()


def compute_phase_t_lrs(
    step: int,
    *,
    total_steps: int,
    stack_step: int,
    ep1_steps: int,
    warmup_steps: int,
    decay_start_step: int,
    rewarm_steps: int,
    base_lr: float,
    min_lr: float,
    store_lr_mult_peak: float = 2.0,
) -> tuple[float, float, bool]:
    """
    Computes `(eff_lr, store_lr_mult, in_decay)` for 1-based `step`.

    - Linear warmup over `1 .. warmup_steps`.
    - Soft trunk re-warmup (`0.25 -> 1.0`) over `rewarm_steps` right after `G-Stack 3->6`.
    - `store_lr_mult`: `store_lr_mult_peak` during first half of post-stack epoch-1 plateau,
      cosine taper `store_lr_mult_peak -> 1.0` over the second half of epoch 1, then `1.0`.
    - WSD cosine decay `base_lr -> min_lr` over `decay_start_step + 1 .. total_steps`.
    """
    s = max(1, int(step))
    tot = max(1, int(total_steps))
    min_scale = float(min_lr) / max(float(base_lr), 1e-12)

    if warmup_steps > 0 and s <= warmup_steps:
        lr_scale = max(0.05, float(s) / float(warmup_steps))
        in_decay = False
    elif s > decay_start_step and tot > decay_start_step:
        prog = min(1.0, max(0.0, float(s - decay_start_step) / float(tot - decay_start_step)))
        lr_scale = min_scale + 0.5 * (1.0 - min_scale) * (1.0 + math.cos(math.pi * prog))
        in_decay = True
    else:
        lr_scale = 1.0
        in_decay = False

    if stack_step > 0 and rewarm_steps > 0 and stack_step < s <= stack_step + rewarm_steps:
        rw = float(s - stack_step) / float(rewarm_steps)
        lr_scale *= 0.25 + 0.75 * rw

    if stack_step <= 0:
        store_mult = 1.0
    elif s <= stack_step:
        store_mult = 1.0
    else:
        taper_end = max(stack_step + 2, int(ep1_steps))
        hold_end = stack_step + max(1, (taper_end - stack_step) // 2)
        if s <= hold_end:
            store_mult = float(store_lr_mult_peak)
        elif s <= taper_end:
            tp = min(1.0, max(0.0, float(s - hold_end) / float(max(1, taper_end - hold_end))))
            store_mult = 1.0 + 0.5 * (float(store_lr_mult_peak) - 1.0) * (
                1.0 + math.cos(math.pi * tp)
            )
        else:
            store_mult = 1.0

    return float(base_lr) * lr_scale, float(store_mult), in_decay


def make_phase_t_opt(
    model: CalciteV7LM,
    base_lr: float,
    device: str,
    *,
    with_store_group: bool = True,
    weight_decay: float = 0.04,
) -> MuonAdamWHybrid:
    """
    Constructs `MuonAdamWHybrid(..., ns_schedule='polar4')` with a permanent dedicated
    AdamW param group (`is_store_group=True`) for `semantic_store.*` parameters so
    `store_lr_mult` can taper smoothly (`2.0 -> 1.0`) without recreating AdamW state
    and `--resume` / `--branch-from` always match param-group counts exactly.
    """
    opt = MuonAdamWHybrid(
        model,
        base_lr=base_lr,
        muon_lr_mult=5.0,
        weight_decay=weight_decay,
        device=device,
        woodbury_lr_mult=1.0,
        protect_crystal=False,
        ns_schedule="polar4",
    )
    if with_store_group and opt.adamw is not None:
        store_ids = {
            id(p)
            for n, p in model.named_parameters()
            if n.startswith("semantic_store.") and p.requires_grad
        }
        if opt.muon_group is not None:
            muon_store = [p for p in opt.muon_group["params"] if id(p) in store_ids]
            assert not muon_store, "semantic_store params must be 100% AdamW (0 in Muon)"
        new_groups: list[dict[str, Any]] = []
        for g in opt.adamw.param_groups:
            non_store = [p for p in g["params"] if id(p) not in store_ids]
            in_store = [p for p in g["params"] if id(p) in store_ids]
            if non_store:
                g_keep = {k: v for k, v in g.items() if k != "params"}
                g_keep["params"] = non_store
                g_keep["is_store_group"] = False
                new_groups.append(g_keep)
            if in_store:
                g_st = {k: v for k, v in g.items() if k != "params"}
                g_st["params"] = in_store
                g_st["lr_mult"] = 1.0
                g_st["is_store_group"] = True
                new_groups.append(g_st)
        use_fused = device == "cuda" and torch.cuda.is_available()
        opt.adamw = torch.optim.AdamW(new_groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
        opt._sync_param_groups()
    return opt


def apply_phase_t_lrs(
    opt: MuonAdamWHybrid, eff_lr: float, store_lr_mult: float
) -> None:
    for pg in opt.param_groups:
        mult = (
            float(store_lr_mult)
            if bool(pg.get("is_store_group", False))
            else float(pg.get("lr_mult", 1.0))
        )
        pg["lr"] = float(eff_lr) * mult


def _save_atomic_pt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _save_inference_ckpt(
    path: Path,
    model: CalciteV7LM,
    cfg: CalciteV7Config,
    meta: dict[str, Any],
) -> None:
    cfg_d = asdict(cfg)
    _save_atomic_pt(
        path,
        {
            "cfg": cfg_d,
            "state_dict": unwrap_compiled_state_dict(model),
            "meta": meta,
        },
    )


def _save_resume_ckpt(
    path: Path,
    *,
    model: CalciteV7LM,
    cfg: CalciteV7Config,
    opt: MuonAdamWHybrid,
    step: int,
    stage: str,
    bytes_seen: int,
    elapsed_train_s: float,
    compile_sec: float,
    gstack_meta: dict[str, Any],
    milestones: list[dict[str, Any]],
    extra_meta: dict[str, Any],
) -> None:
    _save_atomic_pt(
        path,
        {
            "cfg": asdict(cfg),
            "state_dict": unwrap_compiled_state_dict(model),
            "opt_state_dict": opt.state_dict(),
            "step": int(step),
            "stage": str(stage),
            "bytes_seen": int(bytes_seen),
            "elapsed_train_s": float(elapsed_train_s),
            "compile_sec": float(compile_sec),
            "gstack_meta": gstack_meta,
            "milestones": milestones,
            "meta": extra_meta,
        },
    )


@torch.no_grad()
def _eval_milestone(
    model: CalciteV7LM,
    active_cfg: CalciteV7Config,
    *,
    stage: str,
    step: int,
    bytes_seen: int,
    elapsed_train_s: float,
    last_ce: float,
    val_mm: np.ndarray,
    eval_wins: dict[str, list[list[int]]],
    seq_len: int,
    device: str,
    smoke: bool,
) -> dict[str, Any]:
    """Runs constant-slice milestone eval on an unwrapped clean eval copy."""
    sd_cpu = unwrap_compiled_state_dict(model)
    cfg_eval = _cfg_from_dict(asdict(active_cfg))
    cfg_eval.store_max_entries = 16 if smoke else 512

    m_eval = CalciteV7LM(cfg_eval).to(device)
    m_eval.load_state_dict(sd_cpu, strict=True)
    m_eval.eval()

    val_n_batches = 4 if smoke else 24
    val_bs = 8 if smoke else 16
    l2048_batches = 2 if smoke else 8
    l2048_bs = 2 if smoke else 4

    run_store = stage == "6L"
    if not run_store:
        val_bpb = _eval_val_bpb_probe(
            m_eval, val_mm, seq_len, val_n_batches, val_bs, device, run_store=False
        )
        rec: dict[str, Any] = {
            "step": int(step),
            "stage": stage,
            "run_store": False,
            "bytes_seen": int(bytes_seen),
            "bytes_seen_mb": round(bytes_seen / 1e6, 3),
            "elapsed_train_sec": round(elapsed_train_s, 2),
            "train_ce": round(float(last_ce), 4),
            "val_bpb": val_bpb,
            "ow6_bpb": None,
            "l2048_bpb": None,
            "icl_byte_acc_pct": None,
            "store_diag": None,
        }
    else:
        val_bpb = float(
            eval_val_memmap_bpb(m_eval, val_mm, seq_len, val_n_batches, val_bs, device)
        )
        ow6_res = eval_openweb_6domains_any_byte_lm(
            m_eval, eval_wins, device, batch_size=(8 if smoke else 16)
        )
        assert float(ow6_res["max_mid_utf8_split_pct"]) == 0.0
        extrap_res = eval_length_extrapolation_bpb(
            m_eval,
            val_mm,
            device,
            l_in=seq_len,
            l_ood=(256 if smoke else 2048),
            n_batches=l2048_batches,
            batch_size_ood=l2048_bs,
            reuse_l_in_bpb=val_bpb,
        )
        icl_res = eval_zero_shot_icl(
            m_eval, device=device, n_samples=(4 if smoke else 24), k_shots=4
        )
        store_diag = _probe_store_alive(m_eval, val_mm, seq_len, device)
        assert store_diag["finite_logits"], f"Non-finite store logits at step {step}"
        l_key = "bpb_L256" if smoke else "bpb_L2048"
        rec = {
            "step": int(step),
            "stage": stage,
            "run_store": True,
            "bytes_seen": int(bytes_seen),
            "bytes_seen_mb": round(bytes_seen / 1e6, 3),
            "elapsed_train_sec": round(elapsed_train_s, 2),
            "train_ce": round(float(last_ce), 4),
            "val_bpb": round(val_bpb, 4),
            "ow6_bpb": round(float(ow6_res["mean_openweb_bpb"]), 4),
            "ow6_regimes": {
                k: round(float(v["byte_bpb"]), 4)
                for k, v in (ow6_res.get("regimes") or {}).items()
            },
            "ow6_max_mid_utf8_pct": float(ow6_res["max_mid_utf8_split_pct"]),
            "l2048_bpb": round(float(extrap_res[l_key]), 4),
            "extrap": extrap_res,
            "icl_target_bpb": icl_res.get("mean_target_bpb"),
            "icl_byte_acc_pct": icl_res.get("mean_byte_acc_pct"),
            "icl_exact_match_pct": icl_res.get("mean_exact_match_pct"),
            "icl_greedy_exact_pct": icl_res.get("mean_greedy_exact_pct"),
            "store_diag": store_diag,
        }

    del m_eval, sd_cpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def run_pretrain(args: argparse.Namespace) -> dict[str, Any]:
    device = "cuda" if (not args.cpu and torch.cuda.is_available()) else "cpu"
    smoke = bool(args.smoke)
    seed = int(args.seed)
    set_all_seeds(seed)

    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = "CPU"

    train_bin, val_bin = ensure_phase_k_corpus(DATA_CACHE_DIR)
    train_mm = load_utf8_corpus_array(train_bin)
    val_mm = load_utf8_corpus_array(val_bin)
    tok = ByteBPETokenizer(merges=[])
    seq_eval_ow = 128 if smoke else 512
    n_eval_ow = 16 if smoke else 150
    _, eval_wins, _, _, _ = build_eval_bundles(
        ROOT_DIR, tok, n_eval=n_eval_ow, seq_len=seq_eval_ow
    )

    seq_len = 128 if smoke else int(args.seq_len)
    batch_size = 16 if smoke else int(args.batch_size)
    sampler = EpochWindowSampler(train_mm, seq_len=seq_len, batch_size=batch_size, seed=seed)

    ep1_steps = sampler.steps_per_epoch
    if smoke:
        total_steps = int(args.max_steps) if args.max_steps is not None else 12
        stack_step = 0 if args.branch_from else max(2, total_steps // 3)
        warmup_steps = 2
        rewarm_steps = 2
        decay_start_step = max(stack_step + 2, int(round(0.75 * total_steps)))
        ep1_steps_sched = max(stack_step + 4, int(round(0.65 * total_steps)))
    else:
        total_steps = (
            int(args.max_steps)
            if args.max_steps is not None
            else int(round(float(args.epochs) * float(ep1_steps)))
        )
        stack_step = 0 if args.branch_from else int(round(float(args.stack_frac) * float(total_steps)))
        warmup_steps = 0 if args.branch_from else int(args.warmup_steps)
        rewarm_steps = 0 if args.branch_from else int(args.rewarm_steps)
        decay_start_step = int(round((1.0 - float(args.decay_frac)) * float(total_steps)))
        ep1_steps_sched = ep1_steps

    base_lr = float(args.base_lr)
    min_lr = float(args.min_lr)
    store_lr_mult_peak = float(args.store_lr_mult)

    out_json = (
        PHASE_R_OUT_DIR / "smoke_phase_t_s2_25m_pretrain.json"
        if (smoke and args.out_json == DEFAULT_OUT_JSON)
        else Path(args.out_json)
    )
    final_ckpt = (
        PHASE_R_OUT_DIR / "smoke_phase_t_s2_25m_bf16.pt"
        if (smoke and args.out_ckpt == DEFAULT_FINAL_CKPT)
        else Path(args.out_ckpt)
    )
    resume_ckpt = (
        PHASE_R_OUT_DIR / "smoke_phase_t_s2_25m_resume.pt"
        if (smoke and args.resume_ckpt == DEFAULT_RESUME_CKPT)
        else Path(args.resume_ckpt)
    )
    ep1_plateau_ckpt = (
        PHASE_R_OUT_DIR / "smoke_phase_t_s2_25m_ep1_plateau.pt"
        if smoke
        else Path(args.ep1_plateau_ckpt)
    )
    ep2_plateau_ckpt = (
        PHASE_R_OUT_DIR / "smoke_phase_t_s2_25m_ep2_plateau.pt"
        if smoke
        else Path(args.ep2_plateau_ckpt)
    )

    cfg_full, cfg_half = _build_full_and_half_configs(smoke=smoke)
    n_params_3l = int(sum(p.numel() for p in CalciteV7LM(cfg_half).parameters()))
    n_params_6l = int(sum(p.numel() for p in CalciteV7LM(cfg_full).parameters()))

    _cuda_cleanup()
    step = 0
    bytes_seen = 0
    elapsed_train_s = 0.0
    compile_sec = 0.0
    gstack_meta: dict[str, Any] = {}
    milestones: list[dict[str, Any]] = []
    stage = "6L" if (stack_step == 0) else "3L"

    resume_src: Path | None = None
    if args.branch_from:
        resume_src = Path(args.branch_from)
        assert resume_src.is_file(), f"Missing --branch-from checkpoint: {resume_src}"
    elif args.resume and resume_ckpt.is_file():
        resume_src = resume_ckpt

    if resume_src is not None:
        blob = torch.load(resume_src, map_location="cpu", weights_only=False)
        stage = str(blob.get("stage", "6L"))
        active_cfg = cfg_half if stage == "3L" else cfg_full
        model = CalciteV7LM(active_cfg).to(device)
        model.load_state_dict(blob["state_dict"], strict=True)
        if not args.no_compile and device == "cuda":
            compile_v7_modules(
                model,
                compile_dp=True,
                compile_chunker=True,
                compile_store_head=(stage == "6L"),
            )
        opt = make_phase_t_opt(model, base_lr, device, with_store_group=(stage == "6L"))
        if "opt_state_dict" in blob:
            opt.load_state_dict(blob["opt_state_dict"])
        step = int(blob.get("step", 0))
        bytes_seen = int(blob.get("bytes_seen", step * batch_size * seq_len))
        elapsed_train_s = float(blob.get("elapsed_train_s", 0.0))
        compile_sec = float(blob.get("compile_sec", 0.0))
        gstack_meta = dict(blob.get("gstack_meta") or {})
        milestones = list(blob.get("milestones") or [])
        print(
            f"[Phase T1] Loaded {resume_src.name}: stage={stage}, step={step}/{total_steps}, "
            f"bytes={bytes_seen/1e6:.2f} MB, elapsed={elapsed_train_s/60:.1f} min",
            flush=True,
        )
        del blob
        gc.collect()
    else:
        active_cfg = cfg_half if stage == "3L" else cfg_full
        model = CalciteV7LM(active_cfg).to(device)
        if not args.no_compile and device == "cuda":
            compile_v7_modules(
                model,
                compile_dp=True,
                compile_chunker=True,
                compile_store_head=(stage == "6L"),
            )
        opt = make_phase_t_opt(model, base_lr, device, with_store_group=(stage == "6L"))

    run_store_now = stage == "6L"
    splits_now = (
        (8, 8)
        if smoke
        else (
            (32, 16, 16)
            if (run_store_now and batch_size == 64)
            else recommended_sorted_splits("S2_25M", batch_size=batch_size, run_store=run_store_now)
        )
    )

    # Untimed compiler warmup (3 steps in real mode, 1 in smoke)
    warmup_n = 1 if smoke else 3
    if device == "cuda" and (not args.no_compile):
        t_c0 = time.perf_counter()
        rng_warm = np.random.default_rng(seed + 9999 + step)
        _warmup_compile_steps(
            model,
            opt,
            train_mm,
            active_cfg,
            seq_len,
            splits_now,
            batch_size,
            run_store=run_store_now,
            vocab_size=active_cfg.vocab_size,
            rng_warm=rng_warm,
            device=device,
            n_steps=warmup_n,
        )
        compile_sec += time.perf_counter() - t_c0
        torch.cuda.reset_peak_memory_stats()

    # Build milestone eval schedule
    store_hold_end = (
        stack_step + max(1, (ep1_steps_sched - stack_step) // 2) if stack_step > 0 else 0
    )
    if smoke:
        eval_steps = {s for s in (stack_step, total_steps) if 0 < s <= total_steps}
    else:
        cand_evals = [
            stack_step,
            store_hold_end,
            ep1_steps,
            int(round(1.5 * ep1_steps)),
            decay_start_step,
            total_steps,
        ]
        eval_steps = {s for s in cand_evals if step < s <= total_steps}

    print(
        f"[Phase T1] S2_25M Calcite v7-Minimal | device={gpu_name} | epochs={args.epochs} "
        f"| total_steps={total_steps} ({total_steps*batch_size*seq_len/1e6:.2f} MB, "
        f"{(total_steps*batch_size*seq_len)/n_params_6l:.2f} B/param) | stack_step={stack_step} "
        f"| decay_start={decay_start_step} | eval_steps={sorted(eval_steps)}",
        flush=True,
    )

    peak_vram_max = 0.0
    last_ce = 0.0
    log_every = 2 if smoke else int(args.log_every)
    save_every = 6 if smoke else int(args.save_every)
    window_t0 = time.perf_counter()
    window_steps = 0
    t_wall0 = time.perf_counter()

    while step < total_steps:
        next_step = step + 1

        # Trigger G-Stack 3->6 + DensePtrV6Store transition right before step `stack_step + 1`
        if stage == "3L" and stack_step > 0 and step == stack_step:
            tc0 = time.perf_counter()
            model.eval()
            rng_gs = np.random.default_rng(seed + 5555)
            xb_gs, yb_gs = sample_memmap_batch(val_mm, 4, seq_len, rng_gs, device)
            with torch.no_grad(), _amp_ctx(device == "cuda"):
                lg_pre = model(xb_gs, run_store=False)
                pre_loss = float(
                    F.cross_entropy(
                        lg_pre.float().reshape(-1, cfg_half.vocab_size),
                        yb_gs.reshape(-1),
                        ignore_index=0,
                    ).item()
                )

            model_full = CalciteV7LM(cfg_full).to(device)
            grow_v7_gstack_3_to_6(model, model_full, copy_store=False)
            with torch.no_grad(), _amp_ctx(device == "cuda"):
                lg_post = model_full(xb_gs, run_store=False)
                post_loss = float(
                    F.cross_entropy(
                        lg_post.float().reshape(-1, cfg_full.vocab_size),
                        yb_gs.reshape(-1),
                        ignore_index=0,
                    ).item()
                )

            # Live gradient verification on 1 stacked microbatch (both trunk and store)
            model_full.train()
            model_full.zero_grad(set_to_none=True)
            loss_chk, _ = _compute_step_loss(
                model_full, xb_gs, yb_gs, run_store=True, vocab_size=cfg_full.vocab_size
            )
            loss_chk.backward()
            dead_stack = [
                nm
                for nm, p in model_full.named_parameters()
                if p.requires_grad
                and (
                    p.grad is None
                    or (not torch.isfinite(p.grad).all())
                    or float(p.grad.abs().max().item()) == 0.0
                )
            ]
            model_full.zero_grad(set_to_none=True)

            del model, opt
            _cuda_cleanup()
            model = model_full
            active_cfg = cfg_full
            stage = "6L"
            run_store_now = True
            splits_now = (
                (8, 8)
                if smoke
                else (
                    (32, 16, 16)
                    if batch_size == 64
                    else recommended_sorted_splits("S2_25M", batch_size=batch_size, run_store=True)
                )
            )
            if not args.no_compile and device == "cuda":
                compile_v7_modules(
                    model, compile_dp=True, compile_chunker=True, compile_store_head=True
                )
            opt = make_phase_t_opt(model, base_lr, device, with_store_group=True)
            if not args.no_compile and device == "cuda":
                rng_w2 = np.random.default_rng(seed + 19999)
                _warmup_compile_steps(
                    model,
                    opt,
                    train_mm,
                    active_cfg,
                    seq_len,
                    splits_now,
                    batch_size,
                    run_store=True,
                    vocab_size=active_cfg.vocab_size,
                    rng_warm=rng_w2,
                    device=device,
                    n_steps=warmup_n,
                )
                torch.cuda.reset_peak_memory_stats()
            compile_sec += time.perf_counter() - tc0

            loss_jump = post_loss - pre_loss
            gstack_meta = {
                "stack_at_step": int(step),
                "stack_at_sec": round(elapsed_train_s, 2),
                "pre_stack_loss": round(pre_loss, 4),
                "post_stack_loss": round(post_loss, 4),
                "loss_jump": round(loss_jump, 4),
                "live_grads_ok": len(dead_stack) == 0,
                "dead_grads_count": len(dead_stack),
                "dead_grads_sample": dead_stack[:5],
            }
            print(
                f"  [G-Stack 3->6 @ step={step} | t={elapsed_train_s/60:.1f}m] "
                f"loss {pre_loss:.4f} -> {post_loss:.4f} (jump={loss_jump:+.4f}) | "
                f"live_grads_ok={gstack_meta['live_grads_ok']} | splits={splits_now}",
                flush=True,
            )
            assert math.isfinite(post_loss), "Non-finite post-stack loss!"
            assert abs(loss_jump) < 0.15, f"Excessive G-Stack loss jump: {loss_jump:+.4f}"
            assert gstack_meta["live_grads_ok"], f"Dead grads after G-Stack: {dead_stack[:5]}"
            window_t0 = time.perf_counter()
            window_steps = 0

        eff_lr, store_mult, _ = compute_phase_t_lrs(
            next_step,
            total_steps=total_steps,
            stack_step=stack_step,
            ep1_steps=ep1_steps_sched,
            warmup_steps=warmup_steps,
            decay_start_step=decay_start_step,
            rewarm_steps=rewarm_steps,
            base_lr=base_lr,
            min_lr=min_lr,
            store_lr_mult_peak=store_lr_mult_peak,
        )
        apply_phase_t_lrs(opt, eff_lr, store_mult)

        sync_if_cuda(device)
        t0 = time.perf_counter()
        xb_all, yb_all = sampler.batch_at(next_step, device)
        xb_s, yb_s = sort_batch_by_spacebyte_chunks(
            xb_all, yb_all, max_span=active_cfg.max_chunk_bytes
        )

        model.train()
        opt.zero_grad(set_to_none=True)
        pos = 0
        ce_accum = 0.0
        for sz in splits_now:
            xb = xb_s[pos : pos + sz]
            yb = yb_s[pos : pos + sz]
            pos += sz
            w_mb = float(sz) / float(batch_size)
            loss_mb, ce_val = _compute_step_loss(
                model,
                xb,
                yb,
                run_store=run_store_now,
                vocab_size=active_cfg.vocab_size,
            )
            (loss_mb * w_mb).backward()
            ce_accum += ce_val * w_mb

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(gn).all(), f"Non-finite grad norm at step {next_step}"
        opt.step()
        sync_if_cuda(device)
        dt_step = time.perf_counter() - t0

        assert math.isfinite(ce_accum), f"Non-finite CE at step {next_step}"
        step = next_step
        elapsed_train_s += dt_step
        bytes_seen += batch_size * seq_len
        last_ce = ce_accum
        window_steps += 1

        if device == "cuda":
            cur_peak = _check_vram_mb(f"PhaseT1_{stage}_step{step}")
            peak_vram_max = max(peak_vram_max, cur_peak)

        if step == 1 or (step % log_every == 0) or step == total_steps:
            dt_win = max(time.perf_counter() - window_t0, 1e-6)
            ms_win = 1000.0 * dt_win / max(1, window_steps)
            mb_hr_win = (window_steps * batch_size * seq_len / 1e6) / (dt_win / 3600.0)
            rem_steps = total_steps - step
            eta_min = (rem_steps * ms_win / 1000.0) / 60.0
            ep_now = float(step) / float(max(1, ep1_steps))
            print(
                f"  [step {step:5d}/{total_steps} | ep={ep_now:.2f} | {stage} st={int(run_store_now)}] "
                f"ce={last_ce:.4f} | lr={eff_lr:.2e} | st_mult={store_mult:.2f} | "
                f"{ms_win:5.1f} ms/st ({mb_hr_win:5.1f} MB/h) | peak={peak_vram_max:.0f} MB | "
                f"eta={eta_min:5.1f}m",
                flush=True,
            )
            window_t0 = time.perf_counter()
            window_steps = 0

        # Periodic milestone evaluation & atomic telemetry flush
        if step in eval_steps:
            m_rec = _eval_milestone(
                model,
                active_cfg,
                stage=stage,
                step=step,
                bytes_seen=bytes_seen,
                elapsed_train_s=elapsed_train_s,
                last_ce=last_ce,
                val_mm=val_mm,
                eval_wins=eval_wins,
                seq_len=seq_len,
                device=device,
                smoke=smoke,
            )
            milestones.append(m_rec)
            print(
                f"  >>> [MILESTONE step={step} ({stage}) | {bytes_seen/1e6:.1f} MB] "
                f"Val={m_rec['val_bpb']} | OW6={m_rec['ow6_bpb']} | L2048={m_rec['l2048_bpb']} | "
                f"ICL_bacc={m_rec['icl_byte_acc_pct']}% | store={m_rec['store_diag']}",
                flush=True,
            )
            window_t0 = time.perf_counter()
            window_steps = 0

            # Flush intermediate telemetry JSON atomically
            partial_payload = _build_summary_payload(
                args=args,
                gpu_name=gpu_name,
                n_params_3l=n_params_3l,
                n_params_6l=n_params_6l,
                step=step,
                total_steps=total_steps,
                stack_step=stack_step,
                decay_start_step=decay_start_step,
                ep1_steps=ep1_steps,
                bytes_seen=bytes_seen,
                elapsed_train_s=elapsed_train_s,
                compile_sec=compile_sec,
                wall_sec=time.perf_counter() - t_wall0,
                peak_vram_max=peak_vram_max,
                gstack_meta=gstack_meta,
                milestones=milestones,
                completed=(step == total_steps),
                final_ckpt=str(final_ckpt),
            )
            save_json_atomic(out_json, partial_payload)

        # Save WSD plateau snapshots for zero-waste branching
        if (not smoke) and stage == "6L" and step == ep1_steps:
            _save_resume_ckpt(
                ep1_plateau_ckpt,
                model=model,
                cfg=active_cfg,
                opt=opt,
                step=step,
                stage=stage,
                bytes_seen=bytes_seen,
                elapsed_train_s=elapsed_train_s,
                compile_sec=compile_sec,
                gstack_meta=gstack_meta,
                milestones=milestones,
                extra_meta={"snapshot": "ep1_plateau", "seed": seed},
            )
            print(f"  [CKPT] Saved ep1 plateau snapshot -> {ep1_plateau_ckpt.name}", flush=True)

        if (not smoke) and stage == "6L" and step == decay_start_step:
            _save_resume_ckpt(
                ep2_plateau_ckpt,
                model=model,
                cfg=active_cfg,
                opt=opt,
                step=step,
                stage=stage,
                bytes_seen=bytes_seen,
                elapsed_train_s=elapsed_train_s,
                compile_sec=compile_sec,
                gstack_meta=gstack_meta,
                milestones=milestones,
                extra_meta={"snapshot": "ep2_plateau_pre_decay", "seed": seed},
            )
            print(
                f"  [CKPT] Saved ep2 pre-decay plateau snapshot -> {ep2_plateau_ckpt.name}",
                flush=True,
            )

        # Periodic resumable checkpoint
        if (step % save_every == 0) or (step == total_steps):
            _save_resume_ckpt(
                resume_ckpt,
                model=model,
                cfg=active_cfg,
                opt=opt,
                step=step,
                stage=stage,
                bytes_seen=bytes_seen,
                elapsed_train_s=elapsed_train_s,
                compile_sec=compile_sec,
                gstack_meta=gstack_meta,
                milestones=milestones,
                extra_meta={"seed": seed, "epochs": float(args.epochs)},
            )

    # Save final clean inference checkpoint
    final_meta = {
        "phase": "Phase_T1_S2_25M_Pretrain",
        "epochs": float(args.epochs),
        "steps": int(step),
        "bytes_seen": int(bytes_seen),
        "bytes_per_param": round(float(bytes_seen) / float(n_params_6l), 2),
        "seed": seed,
        "gstack_meta": gstack_meta,
        "final_milestone": milestones[-1] if milestones else None,
    }
    _save_inference_ckpt(final_ckpt, model, active_cfg, final_meta)

    payload = _build_summary_payload(
        args=args,
        gpu_name=gpu_name,
        n_params_3l=n_params_3l,
        n_params_6l=n_params_6l,
        step=step,
        total_steps=total_steps,
        stack_step=stack_step,
        decay_start_step=decay_start_step,
        ep1_steps=ep1_steps,
        bytes_seen=bytes_seen,
        elapsed_train_s=elapsed_train_s,
        compile_sec=compile_sec,
        wall_sec=time.perf_counter() - t_wall0,
        peak_vram_max=peak_vram_max,
        gstack_meta=gstack_meta,
        milestones=milestones,
        completed=True,
        final_ckpt=str(final_ckpt),
    )
    save_json_atomic(out_json, payload)
    print(
        f"\n[Phase T1 DONE] ckpt={final_ckpt.name} | json={out_json.name} | "
        f"bytes={bytes_seen/1e6:.2f} MB ({bytes_seen/n_params_6l:.2f} B/p) | "
        f"train={elapsed_train_s/60:.1f} min | peak={peak_vram_max:.1f} MB",
        flush=True,
    )

    del model, opt
    _cuda_cleanup()
    return payload


def _build_summary_payload(
    *,
    args: argparse.Namespace,
    gpu_name: str,
    n_params_3l: int,
    n_params_6l: int,
    step: int,
    total_steps: int,
    stack_step: int,
    decay_start_step: int,
    ep1_steps: int,
    bytes_seen: int,
    elapsed_train_s: float,
    compile_sec: float,
    wall_sec: float,
    peak_vram_max: float,
    gstack_meta: dict[str, Any],
    milestones: list[dict[str, Any]],
    completed: bool,
    final_ckpt: str,
) -> dict[str, Any]:
    ms_per_step = (elapsed_train_s * 1000.0) / max(1, step)
    mb_per_hr = (bytes_seen / 1e6) / max(elapsed_train_s / 3600.0, 1e-9)
    return {
        "phase": "Phase_T1_S2_25M_Full_Pretrain",
        "smoke": bool(args.smoke),
        "completed": bool(completed),
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "vram_cap_mb": MAX_VRAM_MB,
        "seed": int(args.seed),
        "epochs_target": float(args.epochs),
        "branch_from": str(args.branch_from) if args.branch_from else None,
        "n_params_3l": int(n_params_3l),
        "n_params_6l": int(n_params_6l),
        "steps_done": int(step),
        "total_steps": int(total_steps),
        "stack_step": int(stack_step),
        "decay_start_step": int(decay_start_step),
        "steps_per_epoch": int(ep1_steps),
        "bytes_seen": int(bytes_seen),
        "bytes_seen_mb": round(bytes_seen / 1e6, 3),
        "bytes_per_param": round(float(bytes_seen) / float(max(1, n_params_6l)), 2),
        "pure_train_sec": round(elapsed_train_s, 2),
        "compile_sec": round(compile_sec, 2),
        "wall_sec": round(wall_sec, 2),
        "ms_per_step": round(ms_per_step, 2),
        "throughput_mb_per_hr": round(mb_per_hr, 2),
        "peak_alloc_mb": round(peak_vram_max, 2),
        "gstack_meta": gstack_meta,
        "final_ckpt": final_ckpt,
        "final_metrics": milestones[-1] if milestones else None,
        "milestones": milestones,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase T1 Calcite v7 S2_25M Full Pretrain")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--base-lr", type=float, default=1.2e-3)
    ap.add_argument("--min-lr", type=float, default=8.0e-5)
    ap.add_argument("--store-lr-mult", type=float, default=2.0)
    ap.add_argument("--stack-frac", type=float, default=0.25)
    ap.add_argument("--decay-frac", type=float, default=0.15)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--rewarm-steps", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--branch-from", type=str, default=None)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-ckpt", type=Path, default=DEFAULT_FINAL_CKPT)
    ap.add_argument("--resume-ckpt", type=Path, default=DEFAULT_RESUME_CKPT)
    ap.add_argument("--ep1-plateau-ckpt", type=Path, default=DEFAULT_EP1_PLATEAU)
    ap.add_argument("--ep2-plateau-ckpt", type=Path, default=DEFAULT_EP2_PLATEAU)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_pretrain(args)


if __name__ == "__main__":
    main()
