"""AST and regex anti-hardcode check over code/ (excluding code/tests/)."""

from __future__ import annotations

import argparse
import ast
import io
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ID_PATTERN = re.compile(
    r"\b(?:case|campaign|scope|ad|arm|outcome-report|secondary-report|ad-limit|ab-test|video-segment|delivery)_\d+\b",
    re.IGNORECASE,
)

# Common English words that are also client brand names: match exact brand capitalization only.
CASE_SENSITIVE_BRANDS = {
    "Amazon",
    "Apple",
    "Bose",
    "Cursor",
    "Fanout",
    "Lovable",
    "Nike",
    "Postman",
    "Ramp",
    "Square",
    "Stripe",
    "Target",
}

EXCLUDED_TOP_DIRS = {"tests", "traces", "__pycache__", ".pytest_cache"}
EXCLUDED_REL_FILES = {
    Path("evaluation/evaluation.md"),
    Path("evaluation/usage_report.md"),
}
SCANNED_EXTENSIONS = {".py", ".md", ".txt", ".yaml", ".yml", ".json", ".toml"}
ALLOW_MARKER = "no-hardcode-allow"


@dataclass(frozen=True)
class Finding:
    path: Path
    line: int
    kind: str
    match: str


def load_brand_patterns(briefs_dir: Path) -> list[tuple[str, re.Pattern[str]]]:
    """Extract brand names from dataset/campaign_briefs/*.md and compile word-boundary regexes."""
    brands: list[str] = []
    seen: set[str] = set()

    if briefs_dir.exists():
        for md_path in sorted(briefs_dir.glob("*.md")):
            first_line = md_path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
            raw_brand = first_line.lstrip("# ").split("·")[0].strip()
            candidates = [raw_brand]
            ascii_brand = raw_brand.replace("\u2019", "'")
            if ascii_brand != raw_brand:
                candidates.append(ascii_brand)
            for cand in list(candidates):
                if cand.endswith("'s") or cand.endswith("\u2019s"):
                    candidates.append(cand[:-2])
            for cand in candidates:
                if cand and cand not in seen:
                    seen.add(cand)
                    brands.append(cand)

    patterns: list[tuple[str, re.Pattern[str]]] = []
    for brand in brands:
        flags = 0 if brand in CASE_SENSITIVE_BRANDS else re.IGNORECASE
        pat = re.compile(r"\b" + re.escape(brand) + r"\b", flags)
        patterns.append((brand, pat))
    return patterns


def _scan_text_lines(
    text: str,
    base_line: int,
    file_path: Path,
    brand_patterns: list[tuple[str, re.Pattern[str]]],
    source_lines: list[str] | None = None,
) -> list[Finding]:
    findings: list[Finding] = []
    for offset, line_text in enumerate(text.splitlines()):
        lineno = base_line + offset
        if ALLOW_MARKER in line_text:
            continue
        if source_lines and 1 <= lineno <= len(source_lines) and ALLOW_MARKER in source_lines[lineno - 1]:
            continue
        for m in ID_PATTERN.finditer(line_text):
            findings.append(Finding(file_path, lineno, "hardcoded_id", m.group(0)))
        for brand, pat in brand_patterns:
            for m in pat.finditer(line_text):
                findings.append(Finding(file_path, lineno, "brand_name", f"{brand} ({m.group(0)})"))
    return findings


def scan_python_file(
    py_path: Path,
    brand_patterns: list[tuple[str, re.Pattern[str]]],
) -> list[Finding]:
    """Use AST to inspect Python string literals and tokenize to inspect comments."""
    raw = py_path.read_text(encoding="utf-8")
    source_lines = raw.splitlines()
    findings: list[Finding] = []

    try:
        tree = ast.parse(raw, filename=str(py_path))
    except SyntaxError as exc:
        return [Finding(py_path, exc.lineno or 1, "syntax_error", str(exc))]

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            findings.extend(
                _scan_text_lines(
                    node.value,
                    getattr(node, "lineno", 1),
                    py_path,
                    brand_patterns,
                    source_lines=source_lines,
                )
            )

    try:
        tokens = tokenize.generate_tokens(io.StringIO(raw).readline)
        for tok in tokens:
            if tok.type == tokenize.COMMENT:
                findings.extend(
                    _scan_text_lines(
                        tok.string,
                        tok.start[0],
                        py_path,
                        brand_patterns,
                        source_lines=source_lines,
                    )
                )
    except tokenize.TokenError:
        pass

    return findings


def iter_target_files(code_dir: Path) -> Iterable[Path]:
    for path in sorted(code_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SCANNED_EXTENSIONS:
            continue
        rel = path.relative_to(code_dir)
        if any(part in EXCLUDED_TOP_DIRS for part in rel.parts):
            continue
        if rel in EXCLUDED_REL_FILES:
            continue
        yield path


def scan_codebase(code_dir: Path, briefs_dir: Path) -> list[Finding]:
    brand_patterns = load_brand_patterns(briefs_dir)
    findings: list[Finding] = []
    for path in iter_target_files(code_dir):
        if path.suffix.lower() == ".py":
            findings.extend(scan_python_file(path, brand_patterns))
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
            findings.extend(_scan_text_lines(text, 1, path, brand_patterns))
    return findings


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Check code/ for hardcoded dataset IDs or brand names.")
    parser.add_argument("--code-dir", default=str(repo_root / "code"), help="Path to code/ directory")
    parser.add_argument(
        "--briefs-dir",
        default=str(repo_root / "dataset" / "campaign_briefs"),
        help="Path to dataset/campaign_briefs/ directory",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress summary when clean")
    args = parser.parse_args()

    code_dir = Path(args.code_dir)
    briefs_dir = Path(args.briefs_dir)
    findings = scan_codebase(code_dir, briefs_dir)

    if findings:
        print(f"FAIL: Found {len(findings)} potential hardcoded reference(s) in {code_dir}:")
        for f in findings:
            print(f"  {f.path}:{f.line}: [{f.kind}] {f.match}")
        return 1

    if not args.quiet:
        scanned_count = sum(1 for _ in iter_target_files(code_dir))
        print(f"PASS: no_hardcode_check scanned {scanned_count} file(s) in {code_dir}; 0 violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
