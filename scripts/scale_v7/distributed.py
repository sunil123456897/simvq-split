"""
Multi-GPU `torchrun` DDP & Whole-Matrix ZeRO-1 `DistributedMuonWrapper` (`scripts/scale_v7/distributed.py`).

Design invariants:
- `0`-byte diff in `scripts/muon_opt.py` and `calcite_v7/`.
- Auto-selects `nccl` on Linux CUDA clusters and `gloo` on Windows/CPU (enabling real 2-rank
  DDP & ZeRO-1 Muon tests locally on Windows without renting cloud GPUs).
- `DistributedMuonWrapper` shards `Muon` 2D matrices across ranks by WHOLE matrices (never
  flattening 2D tensors like naive FSDP, which would break Newton-Schulz orthogonalization),
  cutting `muon_bufs` VRAM and Newton-Schulz compute by `world_size` while keeping portable
  rank-agnostic `state_dict()` checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import platform
import sys
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kernels.fast_calcite_scans import clear_fast_qat_cache  # noqa: E402
from scripts.muon_opt import MuonAdamWHybrid  # noqa: E402


@dataclass(frozen=True)
class DistContext:
    rank: int
    local_rank: int
    world_size: int
    is_distributed: bool
    backend: str
    device: torch.device

    @property
    def is_master(self) -> bool:
        return self.rank == 0


def select_dist_backend(device: torch.device) -> str:
    if device.type == "cuda" and platform.system() != "Windows" and dist.is_nccl_available():
        return "nccl"
    return "gloo"


def init_distributed(*, force_cpu: bool = False) -> DistContext:
    """
    Initializes `torch.distributed` when launched via `torchrun` (`WORLD_SIZE > 1`), or returns
    a single-process `DistContext` (`rank=0, world_size=1`) cleanly otherwise.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    use_cuda = (not force_cpu) and torch.cuda.is_available()
    if use_cuda:
        dev_idx = local_rank % max(1, torch.cuda.device_count())
        torch.cuda.set_device(dev_idx)
        device = torch.device(f"cuda:{dev_idx}")
    else:
        device = torch.device("cpu")

    if world_size <= 1:
        return DistContext(
            rank=0,
            local_rank=0,
            world_size=1,
            is_distributed=False,
            backend="none",
            device=device,
        )

    backend = select_dist_backend(device)
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return DistContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        is_distributed=True,
        backend=backend,
        device=device,
    )


def cleanup_distributed(ctx: DistContext) -> None:
    if ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def wrap_ddp(model: nn.Module, ctx: DistContext) -> nn.Module:
    if not ctx.is_distributed:
        return model
    device_ids = [ctx.device.index] if ctx.device.type == "cuda" else None
    return nn.parallel.DistributedDataParallel(
        model,
        device_ids=device_ids,
        find_unused_parameters=False,
    )


def unwrap_model(model: nn.Module) -> nn.Module:
    while isinstance(model, nn.parallel.DistributedDataParallel):
        model = model.module
    return model


def sync_any_nonfinite(flag: bool, ctx: DistContext) -> bool:
    if not ctx.is_distributed or not dist.is_initialized():
        return bool(flag)
    t = torch.tensor([1 if flag else 0], dtype=torch.int64, device=ctx.device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(int(t.item()) > 0)


def _greedy_assign_owners(params: list[nn.Parameter], world_size: int) -> list[int]:
    """Deterministic greedy load-balancing of whole 2D matrices across `world_size` ranks."""
    loads = [0] * world_size
    owners = [0] * len(params)
    order = sorted(range(len(params)), key=lambda i: (-int(params[i].numel()), i))
    for idx in order:
        r = min(range(world_size), key=lambda k: (loads[k], k))
        owners[idx] = r
        loads[r] += int(params[idx].numel())
    return owners


class DistributedMuonWrapper:
    """
    Whole-matrix ZeRO-1 wrapper around `MuonAdamWHybrid` (`0`-byte diff in `scripts/muon_opt.py`).

    Each rank keeps momentum buffers and executes Newton-Schulz orthogonalization ONLY on its
    `1/world_size` share of whole 2D matrices, then broadcasts updated weights to peers.
    `state_dict()` gathers all momentum buffers by canonical global index so checkpoints are
    100% portable across different `world_size` values (`1 <-> 2 <-> 4 <-> 8`).
    """

    def __init__(self, opt: MuonAdamWHybrid, ctx: DistContext) -> None:
        self.opt = opt
        self.ctx = ctx
        self._all_muon_params: list[nn.Parameter] = (
            list(opt.muon_group["params"]) if opt.muon_group is not None else []
        )
        self._all_trainable_params: list[nn.Parameter] = list(opt.trainable_params)
        self._owners: list[int] = (
            _greedy_assign_owners(self._all_muon_params, ctx.world_size)
            if (ctx.is_distributed and len(self._all_muon_params) > 0)
            else [0] * len(self._all_muon_params)
        )
        self._owned_global_indices: list[int] = [
            i for i, owner in enumerate(self._owners) if owner == ctx.rank
        ]

        if ctx.is_distributed and opt.muon_group is not None:
            owned_params = [self._all_muon_params[i] for i in self._owned_global_indices]
            opt.muon_group["params"] = owned_params
            opt._sync_param_groups()
            opt._rebuild_muon_buckets()

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.opt.param_groups

    @property
    def trainable_params(self) -> list[nn.Parameter]:
        # Expose ALL trainable params so `clip_grad_norm_` computes the exact global norm
        return self._all_trainable_params

    @property
    def owned_muon_count(self) -> int:
        return len(self._owned_global_indices)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.opt.zero_grad(set_to_none=set_to_none)
        if self.ctx.is_distributed:
            for p, owner in zip(self._all_muon_params, self._owners):
                if owner != self.ctx.rank:
                    if set_to_none:
                        p.grad = None
                    elif p.grad is not None:
                        p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self.opt.step()
        if self.ctx.is_distributed and self._all_muon_params:
            for p, owner in zip(self._all_muon_params, self._owners):
                dist.broadcast(p.data, src=owner)
            clear_fast_qat_cache()

    def state_dict(self) -> dict[str, Any]:
        """Returns a world-size-agnostic `MuonAdamWHybrid`-compatible state_dict on rank 0."""
        local_sd = self.opt.state_dict()
        if not self.ctx.is_distributed or not self._all_muon_params:
            return local_sd

        local_bufs = local_sd.get("muon_bufs") or {}
        global_bufs: dict[int, torch.Tensor] = {}
        for g_idx, (p, owner) in enumerate(zip(self._all_muon_params, self._owners)):
            if owner == self.ctx.rank:
                l_idx = self._owned_global_indices.index(g_idx)
                has_buf = l_idx in local_bufs
                flag = torch.tensor([1 if has_buf else 0], dtype=torch.int64, device=self.ctx.device)
                buf_t = (
                    local_bufs[l_idx].to(device=self.ctx.device, dtype=p.dtype).contiguous()
                    if has_buf
                    else torch.empty_like(p.data)
                )
            else:
                flag = torch.zeros((1,), dtype=torch.int64, device=self.ctx.device)
                buf_t = torch.empty_like(p.data)

            dist.broadcast(flag, src=owner)
            if int(flag.item()) == 1:
                dist.broadcast(buf_t, src=owner)
                if self.ctx.is_master:
                    global_bufs[g_idx] = buf_t.detach().cpu().clone()

        return {
            "adamw": local_sd.get("adamw"),
            "muon_bufs": global_bufs,
            "muon_group": local_sd.get("muon_group"),
            "muon_momentum": local_sd.get("muon_momentum", self.opt.muon_momentum),
            "ns_steps": local_sd.get("ns_steps", self.opt.ns_steps),
            "ns_schedule": local_sd.get("ns_schedule", self.opt.ns_schedule),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not self.ctx.is_distributed or not self._all_muon_params:
            self.opt.load_state_dict(state_dict)
            return

        global_bufs = state_dict.get("muon_bufs") or {}
        local_bufs: dict[int, torch.Tensor] = {}
        for l_idx, g_idx in enumerate(self._owned_global_indices):
            if g_idx in global_bufs:
                local_bufs[l_idx] = global_bufs[g_idx]
            elif str(g_idx) in global_bufs:
                local_bufs[l_idx] = global_bufs[str(g_idx)]

        remapped = dict(state_dict)
        remapped["muon_bufs"] = local_bufs
        self.opt.load_state_dict(remapped)
