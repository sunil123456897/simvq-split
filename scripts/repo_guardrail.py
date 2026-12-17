"""
Automated Repository Guardrail (`scripts/repo_guardrail.py`).

Shared deterministic checks used by `.git/hooks/pre-commit` and CI:
1. Ruff lint check (rules sourced directly from `pyproject.toml`) across `calcite`, `scripts`, and `tests`.
2. Pure-tensor AST isolation gate on `calcite/` (zero `re`/`ast`/legacy imports).
3. CPU-fast `pytest` suite (`test_calcite_core.py`, `test_calcite_scale.py`, `test_calcite_cli.py`, `test_calcite_cartridge.py`).
4. `AGENTS.md` size cap (`<= 16,000 B`).
5. UTF-8 hygiene (no BOM / U+FFFD replacement chars) across active Markdown docs.
6. Size gate rejecting any newly staged Git files (`> 50 MiB`).
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import subprocess
import sys

RUFF_TARGETS = ("calcite", "scripts", "tests")
AGENTS_MD_MAX_BYTES = 16_000
MAX_STAGED_FILE_BYTES = 50 * 1024 * 1024

FORBIDDEN_CORE_IMPORTS = {
    "re",
    "ast",
    "simvq_split",
    "calcite_v2",
    "calcite_v5",
    "calcite_v7",
    "calcite_x",
    "kernels",
    "experiments",
    "scripts",
    "benchmarks",
}


def check_ruff_lint(root: Path) -> None:
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            *RUFF_TARGETS,
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = (res.stdout + "\n" + res.stderr).strip()
        raise AssertionError(f"Ruff lint check failed:\n{detail}")


def check_core_ast_isolation(root: Path) -> int:
    core_dir = root / "calcite"
    files = sorted(core_dir.rglob("*.py"))
    if not files:
        raise AssertionError("Missing `calcite/` source files.")
    bad: list[tuple[str, str]] = []
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    if top in FORBIDDEN_CORE_IMPORTS:
                        bad.append((f.relative_to(root).as_posix(), top))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_CORE_IMPORTS:
                    bad.append((f.relative_to(root).as_posix(), top))
    if bad:
        raise AssertionError(f"Forbidden imports inside `calcite/`: {bad}")
    return len(files)


def check_cpu_pytest(root: Path, min_passed: int = 22) -> int:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_calcite_core.py",
            "tests/test_calcite_scale.py",
            "tests/test_calcite_cli.py",
            "tests/test_calcite_cartridge.py",
            "-q",
        ],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
    )
    out = (res.stdout + "\n" + res.stderr).strip()
    if res.returncode != 0:
        raise AssertionError(f"CPU pytest failed:\n{out}")
    m = re.search(r"(\d+)\s+passed", out)
    n_passed = int(m.group(1)) if m else 0
    if n_passed < min_passed:
        raise AssertionError(f"Expected >= {min_passed} passed tests, got {n_passed}:\n{out}")
    return n_passed


def check_agents_md_size(root: Path, max_bytes: int = AGENTS_MD_MAX_BYTES) -> int:
    p = root / "AGENTS.md"
    size = p.stat().st_size
    if size > max_bytes:
        raise AssertionError(f"`AGENTS.md` exceeds {max_bytes:,} B cap ({size:,} B).")
    return size


def check_markdown_utf8(root: Path) -> int:
    candidates = [
        root / "README.md",
        root / "AGENTS.md",
        root / "CODING_STANDARDS.md",
        root / "docs" / "IDEAS_LEDGER.md",
        root / "docs" / "HISTORY.md",
        *sorted((root / "docs" / "reports").glob("*.md")),
    ]
    checked = 0
    for p in candidates:
        if not p.is_file():
            continue
        raw = p.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            raise AssertionError(f"UTF-8 BOM detected in {p.relative_to(root)}")
        txt = raw.decode("utf-8")
        if "\ufffd" in txt:
            raise AssertionError(f"Broken UTF-8 (U+FFFD) detected in {p.relative_to(root)}")
        checked += 1
    return checked


def check_staged_file_sizes(root: Path, max_bytes: int = MAX_STAGED_FILE_BYTES) -> int:
    res = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=AM"],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return 0
    oversized: list[tuple[str, int]] = []
    staged = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    for rel in staged:
        p = root / rel
        if p.is_file() and p.stat().st_size > max_bytes:
            oversized.append((rel, p.stat().st_size))
    if oversized:
        raise AssertionError(
            f"Staged files exceed {max_bytes / (1024 * 1024):.0f} MiB limit: {oversized}"
        )
    return len(staged)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    check_ruff_lint(root)
    n_core = check_core_ast_isolation(root)
    n_passed = check_cpu_pytest(root)
    agents_b = check_agents_md_size(root)
    n_md = check_markdown_utf8(root)
    n_staged = check_staged_file_sizes(root)
    print(
        f"[guardrail] PASS | ruff=OK | core_files={n_core} (pure tensors) | "
        f"cpu_pytest={n_passed} passed | AGENTS.md={agents_b:,}B | "
        f"utf8_md={n_md} | staged_checked={n_staged}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
