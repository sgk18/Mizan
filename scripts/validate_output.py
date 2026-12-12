"""CLI validator for Mizan output.csv against SUBMISSION.md and output_json.md."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from mizan.validators import EXPECTED_HEADER, validate_output_csv  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate generated output.csv against SUBMISSION.md contract.")
    parser.add_argument("--csv", default="output.csv", help="Path to output CSV (default: output.csv)")
    parser.add_argument(
        "--requests",
        default="dataset/marketing_requests.csv",
        help="Path to input marketing_requests CSV (default: dataset/marketing_requests.csv)",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=None,
        help="Optional explicit expected data row count",
    )
    parser.add_argument(
        "--allow-crlf",
        action="store_true",
        help="Downgrade CRLF line ending check from error to warning (useful when inspecting upstream sample_output.csv)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    csv_path = Path(args.csv)
    req_path = Path(args.requests) if args.requests else None

    result = validate_output_csv(
        csv_path=csv_path,
        requests_csv_path=req_path,
        expected_count=args.expected_count,
        allow_crlf=args.allow_crlf,
    )

    row_count = 0
    crlf_count = 0
    lf_only_count = 0
    header_ok = False
    if csv_path.exists():
        raw = csv_path.read_bytes()
        crlf_count = raw.count(b"\r\n")
        lf_only_count = raw.count(b"\n") - crlf_count
        try:
            text = raw.decode("utf-8")
            rows = list(csv.reader(io.StringIO(text, newline="")))
            if rows:
                header_ok = tuple(rows[0]) == EXPECTED_HEADER
                row_count = max(0, len(rows) - 1)
        except UnicodeDecodeError:
            pass

    if args.json:
        payload = {
            "ok": result.ok,
            "csv": str(csv_path),
            "requests": str(req_path) if req_path else None,
            "rows": row_count,
            "header_ok": header_ok,
            "crlf_lines": crlf_count,
            "lf_only_lines": lf_only_count,
            "errors": result.errors,
            "warnings": result.warnings,
        }
        print(json.dumps(payload, indent=2))
    else:
        status = "PASS" if result.ok else "FAIL"
        print(f"validate_output: {status}")
        print(f"  csv:          {csv_path}")
        print(f"  requests:     {req_path}")
        print(f"  rows:         {row_count}")
        print(f"  header_ok:    {header_ok}")
        print(f"  line_endings: crlf={crlf_count}, lf_only={lf_only_count}")
        if result.warnings:
            print(f"  warnings ({len(result.warnings)}):")
            for w in result.warnings:
                print(f"    - {w}")
        if result.errors:
            print(f"  errors ({len(result.errors)}):")
            for e in result.errors:
                print(f"    - {e}")

    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
