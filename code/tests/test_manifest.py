"""Unit tests for mizan.manifest (RUN_MANIFEST.json generation and secret redaction)."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from mizan.config import Settings, resolve_dataset_dir  # noqa: E402
from mizan.manifest import (  # noqa: E402
    MANIFEST_FILENAME,
    build_run_manifest,
    compute_dataset_hashes,
    compute_prompt_hashes,
    write_run_manifest,
)


def _make_settings(
    tmp_path: Path,
    *,
    api_key: str = "sk-secret-do-not-leak-999",
    base_url: str = "https://user:pass@secret.example.com/v1?api_key=leakme",
) -> Settings:
    return Settings(
        llm_base_url=base_url,
        llm_api_key=api_key,
        llm_provider="openai_compat",
        model_planner="gemini-3.5-flash",
        model_vision="gemini-3.5-flash-lite",
        model_critic="gemini-3.5-flash-lite",
        model_judge="gemini-3.5-flash",
        temperature=0.0,
        max_tokens=4096,
        max_case_tokens=120000,
        cost_cap_usd=22.0,
        offline=False,
        cache_dir=tmp_path / ".cache",
        usage_ledger_path=tmp_path / "usage.jsonl",
        traces_dir=tmp_path / "traces",
        dataset_dir=resolve_dataset_dir(),
    )


def test_manifest_fields_hashes_and_write_beside_output(tmp_path: Path) -> None:
    ds_dir = tmp_path / "mini_ds"
    ds_dir.mkdir()
    (ds_dir / "requests.csv").write_bytes(b"case_id\nc_1\n")
    (ds_dir / "metrics.sqlite").write_bytes(b"sqlite-placeholder-bytes")
    (ds_dir / "notes.md").write_text("ignored non-csv-sqlite", encoding="utf-8")
    sub = ds_dir / "media"
    sub.mkdir()
    (sub / "nested.csv").write_text("should_not_appear\n", encoding="utf-8")

    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "planner.md").write_text("planner prompt v1", encoding="utf-8")
    (prompts_dir / "critic.md").write_text("critic prompt v1", encoding="utf-8")

    settings = _make_settings(tmp_path)
    out_csv = tmp_path / "out_dir" / "output.csv"
    out_csv.parent.mkdir()
    out_csv.write_text("case_id\nc_1\n", encoding="utf-8")

    manifest_path = write_run_manifest(
        out_csv,
        settings=settings,
        dataset_dir=ds_dir,
        prompts_dir=prompts_dir,
        run_started_at="2026-12-13T00:00:00+00:00",
        run_finished_at="2026-12-13T00:05:00+00:00",
        row_count=30,
        degraded_count=1,
        llm_calls_count=10,
        cache_hit_rate=0.4,
        total_input_tokens=12000,
        total_output_tokens=2500,
    )

    assert manifest_path == out_csv.parent / MANIFEST_FILENAME
    raw_bytes = manifest_path.read_bytes()
    assert b"\r\n" not in raw_bytes

    data = json.loads(raw_bytes.decode("utf-8"))
    expected_keys = {
        "git_commit",
        "git_dirty",
        "dataset_hashes",
        "models",
        "prompt_hashes",
        "lessons_version",
        "cache_hit_rate",
        "llm_calls_count",
        "total_input_tokens",
        "total_output_tokens",
        "run_started_at",
        "run_finished_at",
        "row_count",
        "degraded_count",
    }
    assert set(data.keys()) == expected_keys
    assert isinstance(data["git_commit"], str) and len(data["git_commit"]) > 0
    assert isinstance(data["git_dirty"], bool)
    assert data["lessons_version"] is None
    assert data["models"] == {
        "planner": "gemini-3.5-flash",
        "vision": "gemini-3.5-flash-lite",
        "critic": "gemini-3.5-flash-lite",
        "judge": "gemini-3.5-flash",
    }
    assert set(data["dataset_hashes"].keys()) == {"requests.csv", "metrics.sqlite"}
    assert data["dataset_hashes"]["requests.csv"] == hashlib.sha256(b"case_id\nc_1\n").hexdigest()
    assert data["dataset_hashes"]["metrics.sqlite"] == hashlib.sha256(b"sqlite-placeholder-bytes").hexdigest()

    assert set(data["prompt_hashes"].keys()) == {"critic.md", "planner.md"}
    assert data["prompt_hashes"]["planner.md"] == hashlib.sha256(b"planner prompt v1").hexdigest()
    assert data["prompt_hashes"]["critic.md"] == hashlib.sha256(b"critic prompt v1").hexdigest()

    assert data["cache_hit_rate"] == 0.4
    assert data["llm_calls_count"] == 10
    assert data["total_input_tokens"] == 12000
    assert data["total_output_tokens"] == 2500
    assert data["run_started_at"] == "2026-12-13T00:00:00+00:00"
    assert data["run_finished_at"] == "2026-12-13T00:05:00+00:00"
    assert data["row_count"] == 30
    assert data["degraded_count"] == 1


def test_manifest_infers_ledger_rows_and_degraded_counts(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    ledger_entries = [
        {
            "timestamp": "2026-12-12T23:59:00+00:00",
            "model": "gemini-3.5-flash",
            "input_tokens": 9999,
            "output_tokens": 9999,
            "cached": False,
        },
        {
            "timestamp": "2026-12-13T00:01:00+00:00",
            "model": "gemini-3.5-flash",
            "input_tokens": 100,
            "output_tokens": 20,
            "cached": True,
        },
        {
            "timestamp": "2026-12-13T00:02:00+00:00",
            "model": "gemini-3.5-flash",
            "input_tokens": 300,
            "output_tokens": 50,
            "cached": False,
        },
        {
            "timestamp": "2026-12-13T00:03:00+00:00",
            "model": "gemini-3.5-flash-lite",
            "input_tokens": 200,
            "output_tokens": 30,
            "cached": True,
        },
    ]
    settings.usage_ledger_path.write_text(
        "\n".join(json.dumps(e) for e in ledger_entries) + "\n",
        encoding="utf-8",
    )

    out_csv = tmp_path / "output.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "rationale"])
        w.writerow(["c_a", "Normal rationale"])
        w.writerow(["c_b", "Fallback [Deterministic fallback: timeout]"])
        w.writerow(["c_c", "Trace marked degraded"])

    settings.traces_dir.mkdir(parents=True)
    (settings.traces_dir / "c_a.jsonl").write_text(json.dumps({"degraded": False}) + "\n", encoding="utf-8")
    (settings.traces_dir / "c_c.jsonl").write_text(json.dumps({"degraded": True}) + "\n", encoding="utf-8")

    manifest = build_run_manifest(
        settings=settings,
        run_started_at="2026-12-13T00:00:00+00:00",
        run_finished_at="2026-12-13T00:05:00+00:00",
        output_path=out_csv,
        lessons_version="v2",
    )

    assert manifest["lessons_version"] == "v2"
    assert manifest["llm_calls_count"] == 3
    assert manifest["cache_hit_rate"] == round(2 / 3, 4)
    assert manifest["total_input_tokens"] == 600
    assert manifest["total_output_tokens"] == 100
    assert manifest["row_count"] == 3
    assert manifest["degraded_count"] == 2
    assert set(manifest["prompt_hashes"].keys()) >= {"planner.md", "critic.md", "creative_describe.md"}
    assert len(manifest["dataset_hashes"]) > 0


def test_manifest_never_leaks_secrets_or_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_llm = "sk-test-super-secret-llm-key-42"
    secret_gem = "AIzaSyFakeSecretToken987654"
    secret_url = "https://admin:hunter2@api.internal.local/openai/?token=topsecret"

    monkeypatch.setenv("LLM_API_KEY", secret_llm)
    monkeypatch.setenv("GEMINI_API_KEY", secret_gem)
    monkeypatch.setenv("LLM_BASE_URL", secret_url)

    settings = _make_settings(tmp_path, api_key=secret_llm, base_url=secret_url)
    out_csv = tmp_path / "output.csv"
    out_csv.write_text("case_id\n", encoding="utf-8")

    manifest_path = write_run_manifest(out_csv, settings=settings)
    raw_text = manifest_path.read_text(encoding="utf-8")

    for forbidden in (
        secret_llm,
        secret_gem,
        secret_url,
        "hunter2",
        "topsecret",
        "llm_api_key",
        "LLM_API_KEY",
        "GEMINI_API_KEY",
        "llm_base_url",
    ):
        assert forbidden not in raw_text, f"Secret or credential field {forbidden!r} leaked into RUN_MANIFEST.json!"

    # Also verify real dataset_hashes & prompt_hashes helpers work against repo
    ds_hashes = compute_dataset_hashes()
    pr_hashes = compute_prompt_hashes()
    assert "marketing_requests.csv" in ds_hashes
    assert "planner.md" in pr_hashes


def test_manifest_since_iso_handles_z_and_offset_timezones(tmp_path: Path) -> None:
    """Ensure Z and +00:00 / offset UTC timestamps compare accurately via datetime."""
    settings = _make_settings(tmp_path)
    entries = [
        # Strictly earlier (23:59:59Z < 00:00:00+00:00) -> excluded
        {"timestamp": "2026-12-12T23:59:59Z", "input_tokens": 1000, "output_tokens": 100, "cached": False},
        # Equal instant in +05:30 (05:30:00+05:30 == 00:00:00Z) -> included
        {"timestamp": "2026-12-13T05:30:00+05:30", "input_tokens": 100, "output_tokens": 20, "cached": True},
        # Later with Z suffix -> included ("Z" > "+" lexicographically, but datetime handles both)
        {"timestamp": "2026-12-13T00:01:00Z", "input_tokens": 200, "output_tokens": 30, "cached": False},
    ]
    settings.usage_ledger_path.write_text(
        "\n".join(json.dumps(e) for e in entries) + "\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "output.csv"
    out_csv.write_text("case_id\n", encoding="utf-8")

    # Note: "+00:00" vs "Z" fails naive string compare ("+" < "Z"), so use Z vs +00:00 both ways
    m1 = build_run_manifest(
        settings=settings,
        run_started_at="2026-12-13T00:00:00+00:00",
        output_path=out_csv,
    )
    assert m1["llm_calls_count"] == 2
    assert m1["total_input_tokens"] == 300
    assert m1["total_output_tokens"] == 50
    assert m1["cache_hit_rate"] == 0.5

    m2 = build_run_manifest(
        settings=settings,
        run_started_at="2026-12-13T00:00:00Z",
        output_path=out_csv,
    )
    assert m2["llm_calls_count"] == 2
    assert m2["total_input_tokens"] == 300
    assert m2["total_output_tokens"] == 50
