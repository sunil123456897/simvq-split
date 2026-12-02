"""
Compatible CLI alias for Phase Q Stage 3 (`S2_25M` 1-Phase Tournament).

Delegates cleanly to `scripts/run_phase_q_stage3_tournament.py --tier S2_25M`.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.phase_q.run_phase_q_stage3_tournament import main as _tournament_main  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    _tournament_main(["--tier", "S2_25M", *raw])


if __name__ == "__main__":
    main()
