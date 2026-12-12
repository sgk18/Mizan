"""Evaluator CLI entrypoint. Implemented by Team 5."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


def main() -> int:
    print("Evaluator stub ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
