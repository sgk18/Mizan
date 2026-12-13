"""Environment-driven configuration for Mizan. Never hardcode secrets here."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent

for _candidate in (REPO_ROOT / ".env", CODE_DIR / ".env", Path.cwd() / ".env"):
    if _candidate.exists():
        load_dotenv(_candidate, override=False)
        break


def resolve_dataset_dir(explicit: str | Path | None = None) -> Path:
    """Resolve the dataset directory from explicit flag, env var, cwd, or repo root."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    for env_key in ("DATASET_DIR", "MIZAN_DATASET_DIR"):
        env_dir = os.environ.get(env_key)
        if env_dir:
            candidates.append(Path(env_dir))
    candidates.extend([
        Path.cwd() / "dataset",
        REPO_ROOT / "dataset",
        CODE_DIR / "dataset",
    ])
    for cand in candidates:
        if cand.exists() and cand.is_dir():
            return cand.resolve()
    return (REPO_ROOT / "dataset").resolve()


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_provider: str
    model_planner: str
    model_vision: str
    model_critic: str
    model_judge: str
    temperature: float
    max_tokens: int
    max_case_tokens: int
    cost_cap_usd: float
    offline: bool
    cache_dir: Path
    usage_ledger_path: Path
    traces_dir: Path
    dataset_dir: Path = REPO_ROOT / "dataset"
    llm_fallback_models: tuple[str, ...] = ()
    critic_max_rounds: int = 2
    seed_initial_context: bool = False


def get_settings(offline: bool | None = None) -> Settings:
    base_url = os.environ.get(
        "LLM_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY") or ""
    provider = os.environ.get("LLM_PROVIDER", "openai_compat")
    env_offline = os.environ.get("MIZAN_OFFLINE", "0").strip() in ("1", "true", "yes")

    root_for_cache = REPO_ROOT if (REPO_ROOT / "dataset").exists() else Path.cwd()
    cache_dir = Path(os.environ.get("MIZAN_CACHE_DIR", str(root_for_cache / ".cache")))
    usage_ledger_path = Path(
        os.environ.get("MIZAN_USAGE_LEDGER", str(root_for_cache / "usage.jsonl"))
    )
    traces_dir = Path(os.environ.get("MIZAN_TRACES_DIR", str(CODE_DIR / "traces")))

    raw_fallbacks = os.environ.get("LLM_FALLBACK_MODELS", "")
    fallback_models = tuple(m.strip() for m in raw_fallbacks.split(",") if m.strip())

    return Settings(
        llm_base_url=base_url,
        llm_api_key=api_key,
        llm_provider=provider,
        model_planner=os.environ.get("MODEL_PLANNER", "gemini-3.5-flash-lite"),
        model_vision=os.environ.get("MODEL_VISION", "gemini-3.5-flash-lite"),
        model_critic=os.environ.get("MODEL_CRITIC", "gemini-3.5-flash-lite"),
        model_judge=os.environ.get("MODEL_JUDGE", "gemini-3.5-flash-lite"),
        temperature=float(os.environ.get("LLM_TEMPERATURE", "0.0")),
        max_tokens=int(os.environ.get("LLM_MAX_TOKENS", "4096")),
        max_case_tokens=int(os.environ.get("MIZAN_MAX_CASE_TOKENS", "120000")),
        cost_cap_usd=float(os.environ.get("MIZAN_COST_CAP_USD", "22.0")),
        offline=env_offline if offline is None else offline,
        cache_dir=cache_dir,
        usage_ledger_path=usage_ledger_path,
        traces_dir=traces_dir,
        dataset_dir=resolve_dataset_dir(),
        llm_fallback_models=fallback_models,
        critic_max_rounds=int(os.environ.get("MIZAN_CRITIC_MAX_ROUNDS", "2")),
        seed_initial_context=os.environ.get("MIZAN_SEED_CONTEXT", "0").strip() in ("1", "true", "yes"),
    )
