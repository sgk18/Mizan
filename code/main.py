"""Mizan CLI entrypoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mizan campaign budget allocation agent")
    p.add_argument("--limit", type=int, default=None, help="Run at most N requests")
    p.add_argument("--cases", type=str, default=None, help="Comma-separated case_ids")
    p.add_argument("--input", type=str, default=None, help="Input CSV path (default: dataset/marketing_requests.csv)")
    p.add_argument("--output", type=str, default=None, help="Output CSV path (default: output.csv)")
    p.add_argument("--workers", type=int, default=8, help="Concurrent worker count")
    p.add_argument("--resume", action="store_true", help="Skip cases already valid in output CSV")
    p.add_argument("--offline", action="store_true", help="Replay from cache only; fail on cache miss")
    return p


def main() -> int:
    args = build_parser().parse_args()
    print(f"Mizan Wave 0 stub CLI parsed args: {vars(args)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
