"""
Automated Repository Guardrail (`scripts/repo_guardrail.py`).

Shared deterministic checks used by `.git/hooks/pre-commit`, CI, and phase validators:
1. Zero diff on untouched `simvq_split/baselines.py` vs `HEAD`.
2. Ruff syntax/fatal lint check (`E9,F63,F7,F82`) across core packages (incl. `calcite_v7`),
   tests, scripts, and runners, plus dead-code lint (`F401,F841`) on `Calcite v5` Phase Q
   and active `Calcite v7` (`calcite_v7/`, `scripts/phase_r`, `scripts/phase_u`, CLI, tests).
3. Zero-Cheat `pytest tests/test_anti_cheat.py -q` (>= 17 laws), v3 CUDA/QAT
   `tests/test_fast_calcite_scans.py -q`, CPU-fast LUT/v3.1 suites, CPU-fast
   `tests/test_calcite_v5.py -q` (`>= 29 passed`), and CPU-fast `Calcite v7` + Phase T0/T/U + CLI
   suites (`>= 80 passed`, `CUDA_VISIBLE_DEVICES="-1"`).
4. `AGENTS.md` size cap (`<= 24,000 B`, prevents silent context truncation).
5. UTF-8 (no BOM / U+FFFD) and Russian lexical quarantine across repository Markdown docs.
6. Size gate rejecting any newly staged Git files (`> 50 MiB`).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

RUFF_TARGETS = (
    "simvq_split",
    "calcite_v2",
    "calcite_v5",
    "calcite_v7",
    "kernels",
    "tests",
    "scripts",
    "experiments",
    "run_simvq_split_benchmark.py",
    "run_phase_b_byte_benchmark.py",
    "run_phase_e_fast_utf8_benchmark.py",
    "run_phase_f_utf8_cram_benchmark.py",
    "run_phase_j_uebr_benchmark.py",
)

OPTIONAL_RUFF_TARGETS = (
    "benchmarks/phase_q_common.py",
    "benchmarks/phase_q_paraphrase_probe.py",
    "benchmarks/phase_q_icl_probe.py",
    "scripts/inspect_phase_q.py",
)

PHASE_Q_STRICT_RUFF_TARGETS = (
    "calcite_v5",
    "tests/test_calcite_v5.py",
    "benchmarks/phase_q_common.py",
    "benchmarks/phase_q_paraphrase_probe.py",
    "benchmarks/phase_q_icl_probe.py",
    "scripts/inspect_phase_q.py",
)

V7_STRICT_RUFF_TARGETS = (
    "calcite_v7",
    "scripts/phase_r",
    "scripts/phase_u",
    "scripts/scale_v7",
    "scripts/infer_calcite_v7.py",
    "scripts/calcite_v7_dual_system.py",
    "tests/test_calcite_v7.py",
    "tests/test_phase_t_pretrain.py",
    "tests/test_phase_t0_gstack.py",
    "tests/test_phase_u_v7_system2.py",
    "tests/test_phase_u_plus_and_dual_system.py",
    "tests/test_infer_calcite_v7.py",
    "tests/test_scale_v7.py",
)

FORBIDDEN_PHRASES = (
    "не просто",
    "является",
    "являются",
    "осуществлять",
    "осуществляется",
    "в рамках",
    "симфония",
    "гобелен",
    "квантовый скачок",
    "бесшовная экосистема",
    "уникальный опыт",
    "феноменальный",
    "колоссальный",
    "в заключение",
    "таким образом",
)


AGENTS_MD_MAX_BYTES = 24_000
MAX_STAGED_FILE_BYTES = 50 * 1024 * 1024


def collect_guarded_markdown_paths(root: Path) -> list[Path]:
    """Return existing repository Markdown documents governed by UTF-8 and lexical quarantine."""
    reports_dir = root / "docs" / "reports"
    candidates: list[Path] = [
        root / "README.md",
        root / "docs" / "HISTORY.md",
        reports_dir / "SimVQ_Split_Benchmark_Report.md",
        *sorted(reports_dir.glob("Phase_*_Report.md")),
        reports_dir / "Post_Transformer_Architecture_v5_Blueprint.md",
        root / "AGENTS.md",
        root / "CODING_STANDARDS.md",
    ]
    synth_dir = root / "research" / "post_transformer_synthesis"
    if synth_dir.is_dir():
        candidates.extend(sorted(synth_dir.glob("*.md")))
    skill_dir = root / ".agents" / "skills" / "calcite-phase-runner"
    if skill_dir.is_dir():
        candidates.extend(sorted(skill_dir.rglob("*.md")))
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in candidates:
        if p.exists() and p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def check_agents_md_size(root: Path, max_bytes: int = AGENTS_MD_MAX_BYTES) -> int:
    """Assert `AGENTS.md` stays within the 24 KB rule context cap."""
    p = root / "AGENTS.md"
    size = p.stat().st_size
    if size > max_bytes:
        raise AssertionError(
            f"`AGENTS.md` exceeds {max_bytes:,} B rule cap ({size:,} B); condense or move archive pointers to references/."
        )
    return size


def check_baselines_untouched(root: Path) -> None:
    """Assert `simvq_split/baselines.py` has a zero-byte git diff against `HEAD`."""
    res = subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "simvq_split/baselines.py"],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = (res.stdout + "\n" + res.stderr).strip()
        raise AssertionError(f"`simvq_split/baselines.py` must stay untouched vs HEAD!\n{detail}")


def check_ruff_lint(root: Path) -> None:
    """Run ruff fatal lint (`E9,F63,F7,F82`) across all sources plus `F401,F841` on active Phase Q."""
    targets = list(RUFF_TARGETS) + [t for t in OPTIONAL_RUFF_TARGETS if (root / t).exists()]
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--select",
            "E9,F63,F7,F82",
            *targets,
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = (res.stdout + "\n" + res.stderr).strip()
        raise AssertionError(f"Ruff fatal lint check failed!\n{detail}")

    strict_targets = [
        t
        for t in (*PHASE_Q_STRICT_RUFF_TARGETS, *V7_STRICT_RUFF_TARGETS)
        if (root / t).exists()
    ]
    if strict_targets:
        res_strict = subprocess.run(
            [
                sys.executable,
                "-m",
                "ruff",
                "check",
                "--select",
                "E9,F63,F7,F82,F401,F841",
                *strict_targets,
            ],
            cwd=str(root),
            capture_output=True,
            text=True,
        )
        if res_strict.returncode != 0:
            detail = (res_strict.stdout + "\n" + res_strict.stderr).strip()
            raise AssertionError(
                f"Phase Q / Calcite v7 strict ruff check (incl. F401,F841) failed!\n{detail}"
            )


def check_anti_cheat_pytest(root: Path) -> str:
    """Run `pytest tests/test_anti_cheat.py -q` and require at least 17 passing laws."""
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(root / "tests" / "test_anti_cheat.py"),
            "-q",
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    m = re.search(r"(\d+)\s+passed", res.stdout)
    if res.returncode != 0 or m is None or int(m.group(1)) < 17 or "failed" in res.stdout:
        detail = (res.stdout + "\n" + res.stderr).strip()
        raise AssertionError(f"Zero-Cheat pytest suite (>= 17 laws) failed!\n{detail}")
    return res.stdout.strip()


def check_markdown_quarantine(root: Path, paths: list[Path] | None = None) -> int:
    """Verify UTF-8 integrity (no BOM, no U+FFFD) and zero forbidden clichés across docs."""
    targets = collect_guarded_markdown_paths(root) if paths is None else paths
    for p in targets:
        raw = p.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM detected in {p}"
        text = raw.decode("utf-8")
        assert "\ufffd" not in text, f"UTF-8 replacement char found in {p}"
        low = text.lower()
        for phrase in FORBIDDEN_PHRASES:
            assert phrase not in low, f"Forbidden cliche `{phrase}` found in {p.name}!"
    return len(targets)


def check_fast_kernels_pytest(root: Path) -> str:
    """Run `pytest tests/test_fast_calcite_scans.py -q` (v3 CUDA/QAT + `AdamW(fused=True)` regression)."""
    test_p = root / "tests" / "test_fast_calcite_scans.py"
    if not test_p.exists():
        return "skipped (not present)"
    res = subprocess.run(
        [sys.executable, "-m", "pytest", str(test_p), "-q"],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    m = re.search(r"(\d+)\s+passed", res.stdout)
    if res.returncode != 0 or m is None or int(m.group(1)) < 5 or "failed" in res.stdout:
        detail = (res.stdout + "\n" + res.stderr).strip()
        raise AssertionError(f"v3 CUDA/QAT pytest suite (>= 5 tests) failed!\n{detail}")
    return res.stdout.strip()


def check_lut_and_v31_pytest(root: Path) -> str:
    """
    Run CPU-fast deterministic `tests/test_phase_g_lut_and_scale.py` and
    `tests/test_calcite_v31_optimizations.py` (`CUDA_VISIBLE_DEVICES="-1"`) so pre-commit
    verifies `kernels/fast_packed_lut.py`, `CalciteStreamEngine`, and Wave 2+3 v3.1 invariants
    without contending with GPU workloads or triggering slow Triton cold compiles.
    """
    specs = (
        (root / "tests" / "test_phase_g_lut_and_scale.py", 5),
        (root / "tests" / "test_calcite_v31_optimizations.py", 8),
    )
    paths: list[str] = []
    min_passed = 0
    for p, min_cnt in specs:
        if p.exists():
            paths.append(str(p))
            min_passed += min_cnt
    if not paths:
        return "skipped (not present)"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    res = subprocess.run(
        [sys.executable, "-m", "pytest", *paths, "-q"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
    )
    m = re.search(r"(\d+)\s+passed", res.stdout)
    if res.returncode != 0 or m is None or int(m.group(1)) < min_passed or "failed" in res.stdout:
        detail = (res.stdout + "\n" + res.stderr).strip()
        raise AssertionError(
            f"LUT & Calcite v3.1 pytest suite (>= {min_passed} tests) failed!\n{detail}"
        )
    return res.stdout.strip()


def check_calcite_v5_pytest(root: Path, min_passed: int = 29) -> str:
    """Run CPU-fast `tests/test_calcite_v5.py -q` (`CUDA_VISIBLE_DEVICES='-1'`) gating Phase Q."""
    test_p = root / "tests" / "test_calcite_v5.py"
    if not test_p.exists():
        return "skipped (not present)"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    res = subprocess.run(
        [sys.executable, "-m", "pytest", str(test_p), "-q"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
    )
    m = re.search(r"(\d+)\s+passed", res.stdout)
    if res.returncode != 0 or m is None or int(m.group(1)) < min_passed or "failed" in res.stdout:
        detail = (res.stdout + "\n" + res.stderr).strip()
        raise AssertionError(
            f"Calcite v5 CPU pytest suite (>= {min_passed} passed) failed!\n{detail}"
        )
    return res.stdout.strip()


def check_calcite_v7_pytest(root: Path, min_passed: int = 94) -> str:
    """Run CPU-fast `Calcite v7` core + Phase T0/T/U/U+/V/W + Dual-System CLI pytest suite (`CUDA_VISIBLE_DEVICES='-1'`)."""
    candidates = (
        root / "tests" / "test_calcite_v7.py",
        root / "tests" / "test_phase_t_pretrain.py",
        root / "tests" / "test_phase_t0_gstack.py",
        root / "tests" / "test_phase_u_v7_system2.py",
        root / "tests" / "test_phase_u_plus_and_dual_system.py",
        root / "tests" / "test_infer_calcite_v7.py",
        root / "tests" / "test_scale_v7.py",
    )
    paths = [str(p) for p in candidates if p.exists()]
    if not paths:
        return "skipped (not present)"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    res = subprocess.run(
        [sys.executable, "-m", "pytest", *paths, "-q"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
    )
    m = re.search(r"(\d+)\s+passed", res.stdout)
    if res.returncode != 0 or m is None or int(m.group(1)) < min_passed or "failed" in res.stdout:
        detail = (res.stdout + "\n" + res.stderr).strip()
        raise AssertionError(
            f"Calcite v7 CPU pytest suite (>= {min_passed} passed) failed!\n{detail}"
        )
    return res.stdout.strip()


def check_no_large_staged_files(root: Path, max_bytes: int = MAX_STAGED_FILE_BYTES) -> int:
    """Reject newly added/modified staged Git files larger than `max_bytes` (default 50 MiB)."""
    res = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = (res.stdout + "\n" + res.stderr).strip()
        raise AssertionError(f"git diff --cached failed while checking staged sizes!\n{detail}")
    checked = 0
    for rel in [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]:
        p = root / rel
        if not p.is_file():
            continue
        checked += 1
        sz = p.stat().st_size
        if sz > max_bytes:
            raise AssertionError(
                f"Staged file `{rel}` exceeds {max_bytes / (1024 ** 2):.1f} MiB limit "
                f"({sz / (1024 ** 2):.2f} MiB); track heavy `.pt` checkpoints via `.gitignore`."
            )
    return checked


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    check_baselines_untouched(root)
    print("OK baselines: 0-byte diff vs HEAD", flush=True)
    check_ruff_lint(root)
    print("OK ruff: fatal + Phase Q & v7 strict clean", flush=True)
    pytest_out = check_anti_cheat_pytest(root)
    print(f"OK pytest: {pytest_out.splitlines()[-1]}", flush=True)
    fk_out = check_fast_kernels_pytest(root)
    print(f"OK fast_kernels: {fk_out.splitlines()[-1]}", flush=True)
    v31_out = check_lut_and_v31_pytest(root)
    print(f"OK lut_v31: {v31_out.splitlines()[-1]}", flush=True)
    v5_out = check_calcite_v5_pytest(root)
    print(f"OK calcite_v5: {v5_out.splitlines()[-1]}", flush=True)
    v7_out = check_calcite_v7_pytest(root)
    print(f"OK calcite_v7: {v7_out.splitlines()[-1]}", flush=True)
    n_staged = check_no_large_staged_files(root)
    print(f"OK staged_size: {n_staged} staged files <= 50 MiB", flush=True)
    agents_b = check_agents_md_size(root)
    print(f"OK AGENTS.md: {agents_b:,} B <= {AGENTS_MD_MAX_BYTES:,} B", flush=True)
    n_docs = check_markdown_quarantine(root)
    print(f"OK quarantine: {n_docs} Markdown files verified clean", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
