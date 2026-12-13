"""Clean staging, trace redaction, and ZIP packaging script for Mizan submissions."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_sk", re.compile(r"sk-[A-Za-z0-9_-]{12,}")),
    ("google_aq", re.compile(r"AQ\.[A-Za-z0-9_-]{12,}")),
    ("google_aiza", re.compile(r"AIza[0-9A-Za-z_-]{12,}")),
    ("nvidia_nvapi", re.compile(r"nvapi-[A-Za-z0-9_-]{12,}")),
    ("github_ghp", re.compile(r"ghp_[A-Za-z0-9]{12,}")),
    ("bearer_token", re.compile(r"Bearer\s+[A-Za-z0-9._-]{16,}")),
    ("url_basic_auth", re.compile(r"https?://[^/\s:@\"']+:[^/\s@\"']+@", re.IGNORECASE)),
)

# Synthetic unit-test fixtures intentionally embedded in code/tests/test_manifest.py.
ALLOWED_TEST_FIXTURE_LITERALS: dict[str, tuple[str, ...]] = {
    "tests/test_manifest.py": (
        "sk-secret-do-not-leak-999",
        "sk-test-super-secret-llm-key-42",
        "AIzaSyFakeSecretToken987654",
        "https://user:pass@secret.example.com",
        "https://admin:hunter2@api.internal.local",
    ),
}

CODE_EXCLUDED_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
    ".cache",
    ".git",
    "dataset",
    "submission-stage",
    "agent-trace",
}
CODE_EXCLUDED_FILE_NAMES = {
    ".env",
    "output.csv",
    "code.zip",
    "code.zip.old",
    "agent-trace.zip",
    "chat_transcript.zip",
}
CODE_EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pyd", ".zip", ".tmp", ".key", ".pem", ".sqlite", ".sqlite3"}

MIZAN_SESSION_MARKERS = (
    "projects\\mizan",
    "projects/mizan",
    "mizan-wt-",
    "hackerrank-orchestrate-december26",
)


def _redact_text(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    out = text
    for name, pat in SECRET_PATTERNS:
        matches = pat.findall(out)
        if matches:
            counts[name] = counts.get(name, 0) + len(matches)
            if name == "url_basic_auth":
                out = pat.sub("https://[REDACTED]@", out)
            elif name == "bearer_token":
                out = pat.sub("Bearer [REDACTED]", out)
            else:
                out = pat.sub("[REDACTED]", out)
    return out, counts


def _default_antigravity_brain() -> Path:
    return Path.home() / ".gemini" / "antigravity" / "brain"


def _default_claude_projects() -> Path:
    return Path.home() / ".claude" / "projects"


def discover_antigravity_transcripts(brain_dir: Path) -> list[Path]:
    """Return Antigravity transcript.jsonl files belonging to this Mizan repository."""
    if not brain_dir.exists():
        return []
    found: list[Path] = []
    for tpath in sorted(brain_dir.rglob("transcript.jsonl")):
        txt = tpath.read_text(encoding="utf-8", errors="replace").lower()
        if any(marker in txt for marker in MIZAN_SESSION_MARKERS):
            found.append(tpath)
    return found


def discover_claude_transcripts(claude_projects_dir: Path) -> list[Path]:
    """Return Claude Code JSONL transcripts from c--projects-Mizan (case-insensitive)."""
    if not claude_projects_dir.exists():
        return []
    found: list[Path] = []
    for folder in sorted(claude_projects_dir.iterdir()):
        if not folder.is_dir():
            continue
        low_name = folder.name.lower()
        if "mizan" in low_name:
            found.extend(sorted(folder.rglob("*.jsonl")))
    return found


def _write_zip_from_dir(source_dir: Path, zip_path: Path, *, include_root_dir: bool) -> list[str]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_name(f"{zip_path.name}.tmp")
    if tmp_zip.exists():
        tmp_zip.unlink()

    members: list[str] = []
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(p for p in source_dir.rglob("*") if p.is_file()):
            rel = file_path.relative_to(source_dir.parent if include_root_dir else source_dir)
            arcname = rel.as_posix()
            zf.write(file_path, arcname=arcname)
            members.append(arcname)

    with zipfile.ZipFile(tmp_zip, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP integrity check failed on {zip_path.name}: corrupt member {bad}")

    os.replace(tmp_zip, zip_path)
    return members


def _rotate_previous_zip(zip_path: Path) -> Path | None:
    if not zip_path.exists():
        return None
    old_path = zip_path.with_name(f"{zip_path.name}.old")
    if old_path.exists():
        old_path.unlink()
    os.replace(zip_path, old_path)
    return old_path


def build_traces(
    *,
    repo_root: Path,
    out_dir: Path,
    antigravity_dir: Path,
    claude_dir: Path,
    log_path: Path | None = None,
    dry_run: bool = False,
) -> dict[str, object]:
    """Stage & redact coding-agent traces and package agent-trace.zip + chat_transcript.zip."""
    log_src = log_path or (repo_root / "log.txt")
    if not log_src.exists():
        raise FileNotFoundError(f"Missing required development log: {log_src}")

    ag_files = discover_antigravity_transcripts(antigravity_dir)
    cl_files = discover_claude_transcripts(claude_dir)
    if not ag_files and not cl_files:
        raise RuntimeError(
            f"No Mizan coding-agent traces found under {antigravity_dir} or {claude_dir}."
        )

    redaction_totals: dict[str, int] = {}
    staged_rel_paths: list[str] = []

    with tempfile.TemporaryDirectory(prefix="mizan_trace_stage_") as tmp_str:
        tmp_root = Path(tmp_str)
        trace_stage = tmp_root / "agent-trace"
        trace_stage.mkdir(parents=True, exist_ok=True)

        for tpath in ag_files:
            rel_from_brain = tpath.relative_to(antigravity_dir)
            dest = trace_stage / "antigravity" / rel_from_brain
            dest.parent.mkdir(parents=True, exist_ok=True)
            raw = tpath.read_text(encoding="utf-8", errors="replace")
            cleaned, counts = _redact_text(raw)
            for k, v in counts.items():
                redaction_totals[k] = redaction_totals.get(k, 0) + v
            dest.write_text(cleaned, encoding="utf-8", newline="\n")
            staged_rel_paths.append(dest.relative_to(tmp_root).as_posix())

        for cpath in cl_files:
            rel_from_projects = cpath.relative_to(claude_dir)
            dest = trace_stage / "claude-code" / rel_from_projects
            dest.parent.mkdir(parents=True, exist_ok=True)
            raw = cpath.read_text(encoding="utf-8", errors="replace")
            cleaned, counts = _redact_text(raw)
            for k, v in counts.items():
                redaction_totals[k] = redaction_totals.get(k, 0) + v
            dest.write_text(cleaned, encoding="utf-8", newline="\n")
            staged_rel_paths.append(dest.relative_to(tmp_root).as_posix())

        log_raw = log_src.read_text(encoding="utf-8")
        _, log_counts = _redact_text(log_raw)
        if log_counts:
            raise RuntimeError(f"Unredacted secret pattern detected in {log_src}: {log_counts}")

        summary: dict[str, object] = {
            "antigravity_sessions": len(ag_files),
            "claude_sessions": len(cl_files),
            "staged_files": len(staged_rel_paths),
            "redactions": redaction_totals,
            "dry_run": dry_run,
        }

        if dry_run:
            summary["agent_trace_members_sample"] = staged_rel_paths[:10]
            return summary

        out_dir.mkdir(parents=True, exist_ok=True)
        agent_trace_zip = out_dir / "agent-trace.zip"
        chat_zip = out_dir / "chat_transcript.zip"
        _rotate_previous_zip(agent_trace_zip)
        _rotate_previous_zip(chat_zip)

        inner_members = _write_zip_from_dir(trace_stage, agent_trace_zip, include_root_dir=True)

        chat_stage = tmp_root / "chat_stage"
        chat_stage.mkdir(parents=True, exist_ok=True)
        shutil.copy2(log_src, chat_stage / "log.txt")
        shutil.copy2(agent_trace_zip, chat_stage / "agent-trace.zip")
        outer_members = _write_zip_from_dir(chat_stage, chat_zip, include_root_dir=False)

        summary["agent_trace_zip"] = str(agent_trace_zip)
        summary["agent_trace_members"] = len(inner_members)
        summary["chat_transcript_zip"] = str(chat_zip)
        summary["chat_transcript_members"] = outer_members
        return summary


def _is_forbidden_code_filename(file_name: str, suffix: str) -> bool:
    low_name = file_name.lower()
    if file_name in CODE_EXCLUDED_FILE_NAMES:
        return True
    if low_name.startswith(".env.") and low_name != ".env.example":
        return True
    if ".sqlite" in low_name:
        return True
    if suffix.lower() in CODE_EXCLUDED_SUFFIXES:
        return True
    return False


def _should_exclude_code_path(rel_parts: tuple[str, ...], file_name: str, suffix: str) -> bool:
    if any(part in CODE_EXCLUDED_DIR_NAMES for part in rel_parts[:-1]):
        return True
    return _is_forbidden_code_filename(file_name, suffix)


def collect_code_files(code_dir: Path) -> list[tuple[Path, Path]]:
    """Return sorted (src_path, rel_path_inside_code_zip) tuples."""
    if not code_dir.exists():
        raise FileNotFoundError(f"code/ directory not found: {code_dir}")
    selected: list[tuple[Path, Path]] = []
    for path in sorted(code_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(code_dir)
        if _should_exclude_code_path(rel.parts, path.name, path.suffix):
            continue
        selected.append((path, rel))
    return selected


def build_code_zip(
    *,
    repo_root: Path,
    out_dir: Path,
    dry_run: bool = False,
) -> dict[str, object]:
    """Stage clean code/ contents (+ RUN_MANIFEST.json if present) into code.zip."""
    code_dir = repo_root / "code"
    selected = collect_code_files(code_dir)

    manifest_candidates = [
        repo_root / "RUN_MANIFEST.json",
        code_dir / "RUN_MANIFEST.json",
    ]
    extra_manifest = next((p for p in manifest_candidates if p.exists() and p.is_file()), None)

    rel_list = [rel.as_posix() for _, rel in selected]
    if extra_manifest is not None and "RUN_MANIFEST.json" not in rel_list:
        rel_list.append("RUN_MANIFEST.json")

    if dry_run:
        return {
            "dry_run": True,
            "staged_files": len(rel_list),
            "has_run_manifest": extra_manifest is not None,
            "sample_members": rel_list[:15],
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    code_zip = out_dir / "code.zip"
    _rotate_previous_zip(code_zip)

    with tempfile.TemporaryDirectory(prefix="mizan_code_stage_") as tmp_str:
        stage_dir = Path(tmp_str) / "submission-stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        for src, rel in selected:
            dest = stage_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        if extra_manifest is not None and not (stage_dir / "RUN_MANIFEST.json").exists():
            shutil.copy2(extra_manifest, stage_dir / "RUN_MANIFEST.json")
        members = _write_zip_from_dir(stage_dir, code_zip, include_root_dir=False)

    return {
        "dry_run": False,
        "code_zip": str(code_zip),
        "staged_files": len(members),
        "has_run_manifest": extra_manifest is not None,
    }


def _scan_text_for_secrets(text: str, rel_name: str) -> list[str]:
    sanitized = text
    for literal in ALLOWED_TEST_FIXTURE_LITERALS.get(rel_name, ()):
        sanitized = sanitized.replace(literal, "[TEST_FIXTURE_ALLOWED]")

    hits: list[str] = []
    for name, pat in SECRET_PATTERNS:
        if pat.search(sanitized):
            hits.append(name)
    return hits


def _scan_zip_for_secrets(zip_path: Path) -> list[str]:
    findings: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            findings.append(f"{zip_path.name}: corrupt ZIP entry {bad}")
            return findings
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".mp4", ".sqlite", ".zip")):
                continue
            raw_bytes = zf.read(info)
            text = raw_bytes.decode("utf-8", errors="ignore")
            hits = _scan_text_for_secrets(text, name)
            if hits:
                findings.append(f"{zip_path.name}::{name}: secret pattern(s) {hits}")
    return findings


def verify_submission_artifacts(
    *,
    repo_root: Path,
    out_dir: Path,
    log_path: Path | None = None,
    check_extract: bool = True,
    strict_submission: bool = True,
) -> dict[str, object]:
    """Verify ZIP integrity, layout, exclusions, clean-dir extraction, and zero secrets."""
    errors: list[str] = []
    warnings: list[str] = []

    def _report_missing_or_incomplete(msg: str) -> None:
        if strict_submission:
            errors.append(msg)
        else:
            warnings.append(msg)

    code_zip = out_dir / "code.zip"
    agent_trace_zip = out_dir / "agent-trace.zip"
    chat_zip = out_dir / "chat_transcript.zip"
    resolved_log = log_path or (repo_root / "log.txt")

    if resolved_log.exists():
        log_hits = _scan_text_for_secrets(resolved_log.read_text(encoding="utf-8"), "log.txt")
        if log_hits:
            errors.append(f"{resolved_log} contains secret pattern(s): {log_hits}")
    else:
        errors.append(f"Missing log.txt at {resolved_log}")

    if chat_zip.exists():
        with zipfile.ZipFile(chat_zip, "r") as zf:
            members = set(zf.namelist())
            if members != {"log.txt", "agent-trace.zip"}:
                errors.append(f"chat_transcript.zip root entries must be {{'log.txt', 'agent-trace.zip'}}, got {sorted(members)}")
            if "agent-trace.zip" in members:
                with tempfile.TemporaryDirectory(prefix="mizan_verify_inner_") as tmp_in:
                    inner_path = Path(tmp_in) / "agent-trace.zip"
                    inner_path.write_bytes(zf.read("agent-trace.zip"))
                    errors.extend(_scan_zip_for_secrets(inner_path))
            if "log.txt" in members:
                log_inner = zf.read("log.txt").decode("utf-8", errors="ignore")
                inner_hits = _scan_text_for_secrets(log_inner, "log.txt")
                if inner_hits:
                    errors.append(f"chat_transcript.zip::log.txt contains secret pattern(s): {inner_hits}")
    else:
        _report_missing_or_incomplete(f"chat_transcript.zip not present in {out_dir}")

    if agent_trace_zip.exists():
        errors.extend(_scan_zip_for_secrets(agent_trace_zip))
    else:
        _report_missing_or_incomplete(f"agent-trace.zip not present in {out_dir}")

    if code_zip.exists():
        errors.extend(_scan_zip_for_secrets(code_zip))
        with zipfile.ZipFile(code_zip, "r") as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            info_by_name = {i.filename: i for i in infos}
            names = [i.filename for i in infos]
            name_set = set(names)
            for req in (
                "README.md",
                "INTERVIEW_NOTES.md",
                "main.py",
                "requirements.txt",
                ".env.example",
                "mizan/schemas.py",
                "mizan/prompts/planner.md",
                "mizan/prompts/critic.md",
                "mizan/prompts/creative_describe.md",
                "evaluation/main.py",
                "evaluation/evaluation.md",
                "evaluation/usage_report.md",
            ):
                if req not in name_set:
                    errors.append(f"code.zip missing required entry: {req}")

            for report_name in ("evaluation/evaluation.md", "evaluation/usage_report.md"):
                info = info_by_name.get(report_name)
                if info is not None and info.file_size <= 0:
                    _report_missing_or_incomplete(f"code.zip::{report_name} is empty (0 bytes)")

            trace_infos = [
                i for i in infos
                if i.filename.startswith("traces/") and i.filename.lower().endswith(".jsonl") and i.file_size > 0
            ]
            if not trace_infos:
                _report_missing_or_incomplete("code.zip has no non-empty traces/*.jsonl files")

            for member in names:
                parts = member.split("/")
                if any(p in CODE_EXCLUDED_DIR_NAMES for p in parts):
                    errors.append(f"code.zip contains forbidden directory in {member}")
                m_path = Path(member)
                if _is_forbidden_code_filename(m_path.name, m_path.suffix):
                    errors.append(f"code.zip contains forbidden file: {member}")

        if check_extract:
            with tempfile.TemporaryDirectory(prefix="mizan_code_extract_") as tmp_ex:
                ex_dir = Path(tmp_ex)
                with zipfile.ZipFile(code_zip, "r") as zf:
                    zf.extractall(ex_dir)
                proc = subprocess.run(
                    [sys.executable, str(ex_dir / "main.py"), "--help"],
                    cwd=str(ex_dir),
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if proc.returncode != 0:
                    errors.append(f"Extracted code.zip main.py --help failed ({proc.returncode}): {proc.stderr}")
    else:
        _report_missing_or_incomplete(f"code.zip not present in {out_dir}")

    return {
        "ok": len(errors) == 0,
        "strict_submission": strict_submission,
        "errors": errors,
        "warnings": warnings,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Package and verify Mizan submission ZIP artifacts.")
    p.add_argument("--build-traces", action="store_true", help="Export/redact traces and build agent-trace.zip + chat_transcript.zip")
    p.add_argument("--build-code", action="store_true", help="Stage clean code/ and build code.zip")
    p.add_argument("--verify", action="store_true", help="Verify ZIP integrity, layout, extraction, and secret scan")
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="Downgrade missing ZIPs / empty Wave 6 reports & traces to warnings (for pre-freeze worktree checks)",
    )
    p.add_argument("--dry-run", action="store_true", help="Inspect staging counts without writing ZIP files")
    p.add_argument("--out-dir", type=str, default=str(REPO_ROOT), help="Target directory for ZIP artifacts (default: repo root)")
    p.add_argument("--log-path", type=str, default=str(REPO_ROOT / "log.txt"), help="Path to shared log.txt")
    p.add_argument("--antigravity-dir", type=str, default=str(_default_antigravity_brain()), help="Antigravity brain/ root")
    p.add_argument("--claude-dir", type=str, default=str(_default_claude_projects()), help="Claude Code projects/ root")
    return p


def main(argv: Iterable[str] | None = None) -> int:
    import json

    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if not (args.build_traces or args.build_code or args.verify):
        build_parser().print_help()
        return 1

    out_dir = Path(args.out_dir).resolve()
    log_path = Path(args.log_path).resolve()
    antigravity_dir = Path(args.antigravity_dir).resolve()
    claude_dir = Path(args.claude_dir).resolve()

    report: dict[str, object] = {}
    if args.build_traces:
        report["traces"] = build_traces(
            repo_root=REPO_ROOT,
            out_dir=out_dir,
            antigravity_dir=antigravity_dir,
            claude_dir=claude_dir,
            log_path=log_path,
            dry_run=args.dry_run,
        )
    if args.build_code:
        report["code"] = build_code_zip(
            repo_root=REPO_ROOT,
            out_dir=out_dir,
            dry_run=args.dry_run,
        )
    if args.verify:
        ver = verify_submission_artifacts(
            repo_root=REPO_ROOT,
            out_dir=out_dir,
            log_path=log_path,
            check_extract=not args.dry_run,
            strict_submission=not args.allow_partial,
        )
        report["verify"] = ver
        print(json.dumps(report, indent=2))
        return 0 if ver["ok"] else 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
