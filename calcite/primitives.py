"""
Self-contained tensor primitives, UTF-8 byte tokenizer, and CUDA/MSVC build environment
discovery for `calcite` (`calcite/primitives.py`).

Pure-tensor contract: ZERO regex (`re`), ZERO `ast`, ZERO symbolic host logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID: int = 0
BOS_ID: int = 1
EOS_ID: int = 2
BYTE_OFFSET: int = 3
UTF8_VOCAB_SIZE: int = 259


def _acc_dtype_for(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


class RMSNorm(nn.Module):
    """Fused `F.rms_norm` with autocast-dtype preservation and exact FP64 support."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self._norm_shape = (int(dim),)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev_type = x.device.type
        if dev_type in ("cuda", "cpu") and torch.is_autocast_enabled(dev_type):
            dt = torch.get_autocast_dtype(dev_type)
        else:
            dt = x.dtype

        if x.dtype == dt:
            w = self.weight if self.weight.dtype == dt else self.weight.to(dt)
            return F.rms_norm(x, self._norm_shape, w, self.eps)

        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return F.rms_norm(x, self._norm_shape, w, self.eps).to(dt)


# Backward-compatible alias used inside ported submodules.
V5RMSNorm = RMSNorm


def fast_rms_norm(x: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
    """Fused `F.rms_norm` for non-FP64 tensors with exact `RMSNorm` fallback on FP64."""
    dt = x.dtype
    if dt != torch.float64 and hasattr(F, "rms_norm"):
        return F.rms_norm(x, (norm.weight.numel(),), norm.weight.to(dt), norm.eps)
    return norm(x)


class SwiGLU(nn.Module):
    """Parameter-matched SwiGLU FFN (`w_gate`, `w_up`, `w_down`, no bias)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(int(d_model), int(d_ff), bias=False)
        self.w_up = nn.Linear(int(d_model), int(d_ff), bias=False)
        self.w_down = nn.Linear(int(d_ff), int(d_model), bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class BlockAttnRes(nn.Module):
    """Kimi `Block AttnRes`: convex depth attention with one learnable pseudo-query `q in R^d`."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = int(d_model)
        self.key_norm = RMSNorm(self.d_model)
        self.query = nn.Parameter(torch.empty(self.d_model, dtype=torch.float32))
        with torch.no_grad():
            nn.init.normal_(self.query, std=0.02)

    def _mix_with_logits(self, logits: torch.Tensor, v_stack: torch.Tensor) -> torch.Tensor:
        dt = v_stack.dtype
        acc = _acc_dtype_for(dt)
        weights = F.softmax(logits.to(acc), dim=-1).to(dt).unsqueeze(-2)
        return torch.matmul(weights, v_stack).squeeze(-2)

    def _mix_stacked(self, v_stack: torch.Tensor) -> torch.Tensor:
        dt = v_stack.dtype
        acc = _acc_dtype_for(dt)
        if dt != torch.float64 and hasattr(F, "rms_norm"):
            k_stack = fast_rms_norm(v_stack, self.key_norm)
            logits = torch.matmul(k_stack, self.query.to(dt)).to(acc)
            weights = F.softmax(logits, dim=-1).to(dt).unsqueeze(-2)
            return torch.matmul(weights, v_stack).squeeze(-2)
        k_stack = self.key_norm(v_stack).to(acc)
        q = self.query.to(acc)
        logits = (k_stack * q).sum(dim=-1)
        weights = F.softmax(logits, dim=-1).unsqueeze(-1)
        out = (weights * v_stack.to(acc)).sum(dim=-2)
        return out.to(dt)

    def forward(self, states: list[torch.Tensor]) -> torch.Tensor:
        if len(states) == 1:
            return states[0]
        return self._mix_stacked(torch.stack(states, dim=-2))


@dataclass
class ChunkContext:
    b_mask: torch.Tensor
    valid_mask: torch.Tensor
    p_prob: torch.Tensor
    p_chunk: torch.Tensor
    h_byte: torch.Tensor
    c_win8: torch.Tensor
    slot_idx: torch.Tensor
    offset_in_chunk: torch.Tensor
    valid_chunk: torch.Tensor
    token_ids: torch.Tensor
    chunk_counts: torch.Tensor | None = None
    gather_pos: torch.Tensor | None = None


@dataclass
class StoreForwardDiagnostics:
    """Detached per-forward SemanticStore telemetry for inspection & debugging."""

    g_copy: torch.Tensor
    c_hit: torch.Tensor
    miss_logits: torch.Tensor
    lm_logits: torch.Tensor
    write_rate_hard: float
    write_rate_soft: float
    valid_chunks_mean: float


class ByteTokenizer:
    """Lossless raw UTF-8 byte codec (`PAD=0, BOS=1, EOS=2, bytes=3..258`, vocab=259)."""

    PAD_ID = PAD_ID
    BOS_ID = BOS_ID
    EOS_ID = EOS_ID
    BYTE_OFFSET = BYTE_OFFSET
    vocab_size = UTF8_VOCAB_SIZE

    def __init__(self, merges: Iterable[tuple[int, int]] | None = None):
        if merges:
            raise ValueError("Calcite operates strictly on raw UTF-8 bytes (`merges=[]`).")

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        out: list[int] = [self.BOS_ID] if add_bos else []
        out.extend(self.BYTE_OFFSET + b for b in text.encode("utf-8"))
        if add_eos:
            out.append(self.EOS_ID)
        return out

    def decode(self, token_ids: Iterable[int]) -> str:
        buf = bytearray()
        for tid in token_ids:
            t = int(tid)
            if self.BYTE_OFFSET <= t < self.BYTE_OFFSET + 256:
                buf.append(t - self.BYTE_OFFSET)
        return buf.decode("utf-8", errors="replace")


def encode_utf8_bytes(text: str, *, add_bos: bool = False) -> list[int]:
    out = [BOS_ID] if add_bos else []
    out.extend(BYTE_OFFSET + b for b in text.encode("utf-8"))
    return out


def decode_utf8_bytes(token_ids: Iterable[int]) -> str:
    buf = bytearray()
    for tid in token_ids:
        t = int(tid)
        if BYTE_OFFSET <= t < BYTE_OFFSET + 256:
            buf.append(t - BYTE_OFFSET)
    return buf.decode("utf-8", errors="replace")


def _depthwise_conv4_shift_add(
    x: torch.Tensor, conv: nn.Conv1d, dilation: int
) -> torch.Tensor:
    """Exact coalesced `(B, T, D)` 4-tap causal depthwise conv without channel transpose."""
    T = x.size(1)
    d = int(dilation)
    xp = F.pad(x, (0, 0, 3 * d, 0))
    w = conv.weight.squeeze(1)
    if w.dtype != x.dtype:
        w = w.to(x.dtype)
    out = (
        xp[:, 0:T] * w[:, 0]
        + xp[:, d : d + T] * w[:, 1]
        + xp[:, 2 * d : 2 * d + T] * w[:, 2]
        + xp[:, 3 * d : 3 * d + T] * w[:, 3]
    )
    if conv.bias is not None:
        b = conv.bias if conv.bias.dtype == x.dtype else conv.bias.to(x.dtype)
        out = out + b
    return out


def _dw_conv4_step_circular(
    x_t: torch.Tensor,
    ring: torch.Tensor,
    ptr: int,
    conv: nn.Conv1d,
    dilation: int,
) -> tuple[torch.Tensor, int]:
    """Exact 1-byte circular-ring 4-tap depthwise conv step (zero `.cat()`/`.clone()`)."""
    ring_len = 3 * int(dilation)
    d = int(dilation)
    dt = x_t.dtype
    w = conv.weight.squeeze(1)
    if w.dtype != dt:
        w = w.to(dt)
    c = (
        ring[:, ptr] * w[:, 0]
        + ring[:, (ptr + d) % ring_len] * w[:, 1]
        + ring[:, (ptr + 2 * d) % ring_len] * w[:, 2]
        + x_t * w[:, 3]
    )
    if conv.bias is not None:
        b = conv.bias if conv.bias.dtype == dt else conv.bias.to(dt)
        c = c + b
    ring[:, ptr] = x_t
    return c, (ptr + 1) % ring_len


def _compact_b_mask_zero_argsort_pytorch(
    b_mask: torch.Tensor, m_cap: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact O(B * T) zero-`argsort` compaction in pure PyTorch matching
    `rank_key.argsort(dim=1)[:, :m_cap]` bit-for-bit on both valid and padded tail slots.
    """
    B, T = b_mask.shape
    M_max = int(m_cap)
    dev = b_mask.device
    if B == 0 or T == 0:
        return (
            torch.zeros((B,), device=dev, dtype=torch.long),
            torch.empty((B, T), device=dev, dtype=torch.long),
            torch.zeros((B, M_max), device=dev, dtype=torch.long),
        )

    b_l = b_mask.long()
    csum_t = b_l.cumsum(dim=1)
    chunk_counts = csum_t[:, -1]
    slot_idx = (csum_t - 1).clamp(min=0, max=max(0, M_max - 1))

    csum_f = (~b_mask).long().cumsum(dim=1)
    dest = torch.where(b_mask, csum_t - 1, chunk_counts.unsqueeze(1) + (csum_f - 1))
    t_idx = torch.arange(T, device=dev, dtype=torch.long).unsqueeze(0).expand(B, T)
    gather_full = torch.empty((B, T), device=dev, dtype=torch.long)
    gather_full.scatter_(1, dest, t_idx)
    if M_max <= T:
        gather_pos = gather_full[:, :M_max].contiguous()
    else:
        gather_pos = F.pad(gather_full, (0, M_max - T), value=0).contiguous()
    return chunk_counts, slot_idx, gather_pos


def _prepend_env_path(var_name: str, dirs: list[str]) -> None:
    if not dirs:
        return
    sep = os.pathsep
    cur = os.environ.get(var_name, "")
    existing = [p for p in cur.split(sep) if p]
    existing_norm = {os.path.normcase(os.path.normpath(p)) for p in existing}
    to_add: list[str] = []
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        nd = os.path.normcase(os.path.normpath(d))
        if nd not in existing_norm:
            to_add.append(d)
            existing_norm.add(nd)
    if to_add:
        os.environ[var_name] = sep.join(to_add + existing)


def _find_vs2022_vcvars64() -> Path | None:
    if sys.platform != "win32":
        return None
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = Path(pf86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.is_file():
        try:
            proc = subprocess.run(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            inst = proc.stdout.strip().splitlines()
            if inst:
                cand = Path(inst[0].strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.is_file():
                    return cand
        except Exception:
            pass

    for root in (
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft Visual Studio",
        Path(pf86) / "Microsoft Visual Studio",
    ):
        for year in ("2022", "2019"):
            for edition in ("Community", "Professional", "Enterprise", "BuildTools"):
                cand = root / year / edition / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.is_file():
                    return cand
    return None


@lru_cache(maxsize=1)
def _activate_windows_msvc_env() -> str | None:
    if sys.platform != "win32":
        return shutil.which("g++") or shutil.which("clang++")
    cl_now = shutil.which("cl")
    if cl_now and os.environ.get("INCLUDE") and os.environ.get("LIB"):
        return cl_now
    vcvars = _find_vs2022_vcvars64()
    if vcvars is None:
        return cl_now
    try:
        proc = subprocess.run(
            f'call "{vcvars}" >nul && set',
            shell=True,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            for line in proc.stdout.splitlines():
                if "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if not k:
                    continue
                ku = k.upper()
                if ku == "PATH":
                    _prepend_env_path("PATH", [p for p in v.split(os.pathsep) if p])
                elif ku in ("INCLUDE", "LIB", "LIBPATH"):
                    _prepend_env_path(k, [p for p in v.split(os.pathsep) if p])
                else:
                    os.environ[k] = v
            os.environ["DISTUTILS_USE_SDK"] = "1"
            os.environ["MSSdk"] = "1"
    except Exception:
        pass
    return shutil.which("cl")


def _discover_nvidia_pip_roots() -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    cand_dirs: list[Path] = []
    try:
        spec = importlib.util.find_spec("nvidia")
        if spec is not None and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                cand_dirs.append(Path(loc))
    except Exception:
        pass
    for key in ("platlib", "purelib"):
        p = sysconfig.get_path(key)
        if p:
            cand_dirs.append(Path(p) / "nvidia")
    for d in cand_dirs:
        if d.is_dir():
            nd = os.path.normcase(str(d.resolve()))
            if nd not in seen:
                seen.add(nd)
                roots.append(d.resolve())
    return roots


@lru_cache(maxsize=1)
def prepare_cuda_build_env() -> dict[str, object]:
    """
    Auto-discovers MSVC (`vcvars64.bat`/`cl.exe`) on Windows and `nvcc` + CUDA headers/libs
    (supporting standard CUDA Toolkits and pip `nvidia-cuda-*-cu13` wheels). Updates
    `os.environ` and `torch.utils.cpp_extension.CUDA_HOME` idempotently.
    """
    is_win = sys.platform == "win32"
    nvcc_exe = "nvcc.exe" if is_win else "nvcc"
    cxx_path = (
        _activate_windows_msvc_env()
        if is_win
        else (shutil.which("g++") or shutil.which("clang++"))
    )

    include_paths: list[str] = []
    lib_paths: list[str] = []
    bin_paths: list[str] = []
    nvcc_path: str | None = shutil.which("nvcc")
    cuda_home: str | None = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")

    torch_cu = str(getattr(torch.version, "cuda", "") or "")
    toolkit_cands: list[Path] = []
    if cuda_home:
        toolkit_cands.append(Path(cuda_home))
    if is_win:
        tk_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if tk_root.is_dir():
            found = sorted(tk_root.glob("v*"), reverse=True)
            if torch_cu:
                found.sort(
                    key=lambda p: (not p.name.startswith(f"v{torch_cu}"), p.name),
                    reverse=False,
                )
            toolkit_cands.extend(found)
    else:
        for p_str in ("/usr/local/cuda", "/usr/local/cuda-13.0", "/usr/local/cuda-12.8"):
            p = Path(p_str)
            if p.is_dir():
                toolkit_cands.append(p)

    for tk in toolkit_cands:
        cand_nvcc = tk / "bin" / nvcc_exe
        if cand_nvcc.is_file():
            if nvcc_path is None:
                nvcc_path = str(cand_nvcc)
            if not cuda_home or not (Path(cuda_home) / "bin" / nvcc_exe).is_file():
                cuda_home = str(tk)
            bin_paths.append(str(tk / "bin"))
            if (tk / "include").is_dir():
                include_paths.append(str(tk / "include"))
            for sub in ("lib/x64", "lib64", "lib"):
                lp = tk / sub
                if lp.is_dir():
                    lib_paths.append(str(lp))
            break

    for nv_root in _discover_nvidia_pip_roots():
        for pkg_name in (
            "cu13",
            "cuda_nvcc",
            "cuda_runtime",
            "cuda_cccl",
            "cublas",
            "cusparse",
            "cusolver",
            "curand",
        ):
            pdir = nv_root / pkg_name
            if not pdir.is_dir():
                continue
            for extra_nvcc in (pdir / "bin" / nvcc_exe, pdir / "bin" / "x86_64" / nvcc_exe):
                if extra_nvcc.is_file():
                    if nvcc_path is None:
                        nvcc_path = str(extra_nvcc)
                    if not cuda_home or not (Path(cuda_home) / "bin" / nvcc_exe).is_file():
                        cuda_home = str(pdir)
                    bin_paths.append(str(extra_nvcc.parent))
            for inc_sub in ("include", "include/cccl"):
                inc_d = pdir / inc_sub
                if inc_d.is_dir():
                    include_paths.append(str(inc_d))
            for bin_sub in ("bin", "bin/x64", "nvvm/bin"):
                bd = pdir / bin_sub
                if bd.is_dir():
                    bin_paths.append(str(bd))
            for lib_sub in ("lib/x64", "lib64", "lib"):
                ld = pdir / lib_sub
                if ld.is_dir():
                    lib_paths.append(str(ld))

    def _dedup(items: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for it in items:
            if not it or not os.path.isdir(it):
                continue
            norm = os.path.normcase(os.path.normpath(it))
            if norm not in seen:
                seen.add(norm)
                out.append(it)
        return out

    bin_paths = _dedup(bin_paths)
    include_paths = _dedup(include_paths)
    lib_paths = _dedup(lib_paths)

    _prepend_env_path("PATH", bin_paths)
    if is_win:
        _prepend_env_path("INCLUDE", include_paths)
        _prepend_env_path("LIB", lib_paths)
    if nvcc_path is None:
        nvcc_path = shutil.which("nvcc")
    if cuda_home:
        cur_ch = os.environ.get("CUDA_HOME")
        if not cur_ch or not (Path(cur_ch) / "bin" / nvcc_exe).is_file():
            os.environ["CUDA_HOME"] = cuda_home
        cur_cp = os.environ.get("CUDA_PATH")
        if not cur_cp or not (Path(cur_cp) / "bin" / nvcc_exe).is_file():
            os.environ["CUDA_PATH"] = cuda_home
        try:
            import torch.utils.cpp_extension as _ce

            if not _ce.CUDA_HOME or not (Path(_ce.CUDA_HOME) / "bin" / nvcc_exe).is_file():
                _ce.CUDA_HOME = cuda_home
        except Exception:
            pass

    if is_win:
        extra_cflags = ["/O2", "/EHsc", "/Zc:preprocessor", "/wd4267", "/wd4244", "/wd4068"]
        extra_cuda_cflags = [
            "-O3",
            "--use_fast_math",
            "-allow-unsupported-compiler",
            "-Xcompiler",
            "/O2",
            "-Xcompiler",
            "/EHsc",
            "-Xcompiler",
            "/Zc:preprocessor",
        ]
        extra_ldflags = [f"/LIBPATH:{lp}" for lp in lib_paths]
    else:
        extra_cflags = ["-O3"]
        extra_cuda_cflags = ["-O3", "--use_fast_math"]
        extra_ldflags = [f"-L{lp}" for lp in lib_paths]

    return {
        "nvcc_path": nvcc_path,
        "cuda_home": cuda_home,
        "cxx_path": cxx_path,
        "include_paths": include_paths,
        "lib_paths": lib_paths,
        "extra_cflags": extra_cflags,
        "extra_cuda_cflags": extra_cuda_cflags,
        "extra_ldflags": extra_ldflags,
    }
