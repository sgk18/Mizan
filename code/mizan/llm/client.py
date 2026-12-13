"""Centralized LLM client: OpenAI-compatible + Anthropic adapters, retry, disk cache, ledger."""

from __future__ import annotations

import base64
import hashlib
import json
import random
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

import httpx
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from mizan.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)

_LEDGER_LOCK = threading.Lock()
_EXHAUSTED_LOCK = threading.Lock()
_EXHAUSTED_MODELS: dict[str, float] = {}
_EXHAUSTED_TTL_SECONDS = 7200.0
_GEMMA_TPM_LOCK = threading.Lock()
_GEMMA_TPM_WINDOWS: dict[str, list[tuple[float, int]]] = {}
_GEMMA_TPM_LIMIT = 12000
_GEMMA_TPM_WINDOW_SECS = 62.0


class OfflineCacheMissError(RuntimeError):
    """Raised in offline mode when a required LLM call is not found in the disk cache."""


class TokenCapExceededError(RuntimeError):
    """Raised when a case exceeds its per-case token budget."""


class _DailyQuotaExhaustedError(RuntimeError):
    """Internal signal that a model hit its daily RPD quota and should fail over immediately."""


class _TransientFallbackError(RuntimeError):
    """Internal signal that a model stayed unavailable (503/5xx) after retries and should fail over for this call."""


def _extract_retry_delay_secs(exc: Exception) -> float | None:
    msg = str(exc)
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"retryDelay['\"]?\s*:\s*['\"](\d+)s", msg, flags=re.IGNORECASE)
    if m2:
        return float(m2.group(1))
    return None


def _record_gemma_tpm(model: str, tokens: int) -> None:
    now = time.monotonic()
    with _GEMMA_TPM_LOCK:
        cutoff = now - _GEMMA_TPM_WINDOW_SECS
        win = [item for item in _GEMMA_TPM_WINDOWS.get(model, ()) if item[0] > cutoff]
        win.append((now, tokens))
        _GEMMA_TPM_WINDOWS[model] = win


def _gemma_has_headroom(model: str, est_tokens: int) -> bool:
    now = time.monotonic()
    with _GEMMA_TPM_LOCK:
        cutoff = now - _GEMMA_TPM_WINDOW_SECS
        win = [item for item in _GEMMA_TPM_WINDOWS.get(model, ()) if item[0] > cutoff]
        _GEMMA_TPM_WINDOWS[model] = win
        used = sum(tok for _, tok in win)
        return used == 0 or used + est_tokens <= _GEMMA_TPM_LIMIT


def _pace_gemma_tpm(model: str, est_tokens: int) -> None:
    """Smoothly pace gemma-4 calls inside each model's 15k free-tier TPM bucket."""
    while True:
        wait_s = 0.0
        now = time.monotonic()
        with _GEMMA_TPM_LOCK:
            cutoff = now - _GEMMA_TPM_WINDOW_SECS
            win = [item for item in _GEMMA_TPM_WINDOWS.get(model, ()) if item[0] > cutoff]
            _GEMMA_TPM_WINDOWS[model] = win
            used = sum(tok for _, tok in win)
            if used == 0 or used + est_tokens <= _GEMMA_TPM_LIMIT:
                win.append((now, est_tokens))
                return
            wait_s = max(0.25, (win[0][0] + _GEMMA_TPM_WINDOW_SECS) - now)
        time.sleep(min(wait_s, 15.0))


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc)
    lowered = msg.lower()
    return (
        "perday" in lowered
        or "generaterequestsperday" in lowered
        or "per day" in lowered
        or "requests per day" in lowered
        or "credit_balance_exhausted" in lowered
        or "insufficient_quota" in lowered
    )


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict[str, Any]]
    input_tokens: int
    output_tokens: int
    model: str
    cached: bool
    latency_ms: float
    raw: dict[str, Any]


def encode_image_data_url(image_path: str | Path, mime_type: str = "image/jpeg") -> str:
    """Read an image file and encode it as a base64 data URL."""
    data = Path(image_path).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


def _canonical_hash(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class LLMClient:
    """Single gateway for every LLM/VLM call across Mizan."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.llm_cache_dir = self.settings.cache_dir / "llm"
        self.llm_cache_dir.mkdir(parents=True, exist_ok=True)
        self._openai_client: OpenAI | None = None
        self._client_lock = threading.Lock()

    def _get_openai_client(self) -> OpenAI:
        with self._client_lock:
            if self._openai_client is None:
                if not self.settings.llm_api_key:
                    raise RuntimeError("LLM_API_KEY is not configured in environment or .env")
                self._openai_client = OpenAI(
                    api_key=self.settings.llm_api_key,
                    base_url=self.settings.llm_base_url,
                    timeout=60.0,
                    max_retries=0,
                )
            return self._openai_client

    def _record_usage(
        self,
        *,
        model: str,
        role: str,
        case_id: str | None,
        input_tokens: int,
        output_tokens: int,
        cached: bool,
        latency_ms: float,
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": self.settings.llm_provider,
            "model": model,
            "role": role,
            "case_id": case_id,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached": cached,
            "latency_ms": round(latency_ms, 2),
        }
        self.settings.usage_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, ensure_ascii=True) + "\n"
        with _LEDGER_LOCK:
            with self.settings.usage_ledger_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(line)

    def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        model: str | None = None,
        role: str = "planner",
        case_id: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        use_cache: bool = True,
    ) -> LLMResponse:
        chosen_model = model or self.settings.model_planner
        temp = self.settings.temperature if temperature is None else temperature
        capped_tokens = min(
            max_tokens if max_tokens is not None else self.settings.max_tokens,
            self.settings.max_tokens,
        )

        candidate_models: list[str] = [chosen_model]
        for fb in getattr(self.settings, "llm_fallback_models", ()):
            if fb and fb not in candidate_models:
                candidate_models.append(fb)

        def _cache_file_for(m_name: str) -> tuple[str, Path]:
            payload: dict[str, Any] = {
                "provider": self.settings.llm_provider,
                "base_url": self.settings.llm_base_url,
                "model": m_name,
                "messages": messages,
                "tools": tools,
                "tool_choice": tool_choice,
                "response_format": response_format,
                "temperature": temp,
                "max_tokens": capped_tokens,
            }
            ck = _canonical_hash(payload)
            return ck, self.llm_cache_dir / f"{ck}.json"

        if use_cache:
            for cand in candidate_models:
                _, cfile = _cache_file_for(cand)
                if cfile.exists():
                    data = json.loads(cfile.read_text(encoding="utf-8"))
                    self._record_usage(
                        model=cand,
                        role=role,
                        case_id=case_id,
                        input_tokens=int(data.get("input_tokens", 0)),
                        output_tokens=int(data.get("output_tokens", 0)),
                        cached=True,
                        latency_ms=0.0,
                    )
                    return LLMResponse(
                        content=data.get("content", ""),
                        tool_calls=data.get("tool_calls", []),
                        input_tokens=int(data.get("input_tokens", 0)),
                        output_tokens=int(data.get("output_tokens", 0)),
                        model=cand,
                        cached=True,
                        latency_ms=0.0,
                        raw=data.get("raw", {}),
                    )

        primary_key, _ = _cache_file_for(chosen_model)
        if self.settings.offline:
            raise OfflineCacheMissError(
                f"Offline cache miss for role={role}, model={chosen_model}, key={primary_key[:12]}"
            )

        now = time.monotonic()
        with _EXHAUSTED_LOCK:
            active_models = [
                m for m in candidate_models
                if (exp := _EXHAUSTED_MODELS.get(m)) is None or now >= exp
            ]
        if not active_models:
            active_models = list(candidate_models)

        est_for_router = max(
            500,
            (len(json.dumps(messages, ensure_ascii=True, default=str)) + len(json.dumps(tools or [], ensure_ascii=True))) // 3,
        )
        # Prefer active gemma-4 sibling that currently has TPM headroom when primary gemma-4 is saturated.
        ready_models: list[str] = []
        deferred_models: list[str] = []
        for m in active_models:
            if "gemma-4" in m.lower() and not _gemma_has_headroom(m, est_for_router):
                deferred_models.append(m)
            else:
                ready_models.append(m)
        ordered_models = ready_models + deferred_models

        last_err: Exception | None = None
        serving_model = ordered_models[0]
        resp_data: dict[str, Any] | None = None
        t0 = time.perf_counter()
        for cand_idx, cand in enumerate(ordered_models):
            serving_model = cand
            has_more_cands = cand_idx < len(ordered_models) - 1
            try:
                if self.settings.llm_provider == "anthropic":
                    resp_data = self._call_anthropic_with_retry(
                        model=cand,
                        messages=messages,
                        temperature=temp,
                        max_tokens=capped_tokens,
                    )
                else:
                    call_kw: dict[str, Any] = {
                        "model": cand,
                        "messages": messages,
                        "tools": tools,
                        "tool_choice": tool_choice,
                        "response_format": response_format,
                        "temperature": temp,
                        "max_tokens": capped_tokens,
                    }
                    if has_more_cands:
                        call_kw["allow_fast_failover"] = True
                    resp_data = self._call_openai_with_retry(**call_kw)
                break
            except _DailyQuotaExhaustedError as exc:
                last_err = exc
                with _EXHAUSTED_LOCK:
                    _EXHAUSTED_MODELS[cand] = time.monotonic() + _EXHAUSTED_TTL_SECONDS
                continue
            except _TransientFallbackError as exc:
                last_err = exc
                continue
        if resp_data is None:
            raise RuntimeError(f"All candidate models exhausted daily quota: {last_err}") from last_err
        latency_ms = (time.perf_counter() - t0) * 1000.0

        _txt = str(resp_data.get("content", "") or "")
        _tcs = resp_data.get("tool_calls") or []
        _cacheable = bool(_tcs) or (bool(_txt.strip()) and not ("<thought>" in _txt and "</thought>" not in _txt))
        if use_cache and _cacheable:
            _, cache_file = _cache_file_for(serving_model)
            cache_file.write_text(
                json.dumps(resp_data, ensure_ascii=True),
                encoding="utf-8",
            )

        self._record_usage(
            model=serving_model,
            role=role,
            case_id=case_id,
            input_tokens=int(resp_data.get("input_tokens", 0)),
            output_tokens=int(resp_data.get("output_tokens", 0)),
            cached=False,
            latency_ms=latency_ms,
        )

        return LLMResponse(
            content=resp_data.get("content", ""),
            tool_calls=resp_data.get("tool_calls", []),
            input_tokens=int(resp_data.get("input_tokens", 0)),
            output_tokens=int(resp_data.get("output_tokens", 0)),
            model=serving_model,
            cached=False,
            latency_ms=latency_ms,
            raw=resp_data.get("raw", {}),
        )

    def _call_openai_with_retry(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        response_format: dict[str, Any] | None,
        temperature: float,
        max_tokens: int,
        allow_fast_failover: bool = False,
    ) -> dict[str, Any]:
        client = self._get_openai_client()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if response_format is not None:
            kwargs["response_format"] = response_format

        last_err: Exception | None = None
        max_attempts = 6
        is_gemma4 = "gemma-4" in model.lower()
        est_in_tokens = (
            max(500, (len(json.dumps(messages, ensure_ascii=True, default=str)) + len(json.dumps(tools or [], ensure_ascii=True))) // 3)
            if is_gemma4
            else 0
        )
        for attempt in range(max_attempts):
            try:
                if is_gemma4 and attempt == 0:
                    _pace_gemma_tpm(model, est_in_tokens)
                completion = client.chat.completions.create(**kwargs)
                msg = completion.choices[0].message
                tool_calls_out: list[dict[str, Any]] = []
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        tc_dict: dict[str, Any] = {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        extra_tc = getattr(tc, "extra_content", None)
                        if extra_tc is None and hasattr(tc, "model_dump"):
                            extra_tc = tc.model_dump().get("extra_content")
                        if extra_tc is not None:
                            tc_dict["extra_content"] = extra_tc
                        tool_calls_out.append(tc_dict)
                usage = getattr(completion, "usage", None)
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                if is_gemma4 and attempt > 0 and in_tok > 0:
                    _record_gemma_tpm(model, in_tok)
                return {
                    "content": msg.content or "",
                    "tool_calls": tool_calls_out,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "raw": completion.model_dump() if hasattr(completion, "model_dump") else {},
                }
            except Exception as exc:
                last_err = exc
                status_code = getattr(exc, "status_code", None)
                if status_code == 429 and _is_daily_quota_error(exc):
                    raise _DailyQuotaExhaustedError(str(exc)) from exc
                if status_code == 429 and allow_fast_failover:
                    raise _TransientFallbackError(str(exc)) from exc
                if status_code in (400, 401, 403, 404):
                    break
                if (status_code in (500, 502, 503, 504) or status_code is None) and allow_fast_failover:
                    raise _TransientFallbackError(str(exc)) from exc
                if status_code not in (429, 500, 502, 503, 504) and status_code is not None and attempt >= 2:
                    break
                if attempt == max_attempts - 1:
                    if status_code in (429, 500, 502, 503, 504) or status_code is None:
                        raise _TransientFallbackError(str(exc)) from exc
                    break
                base = min(2 ** (attempt + 1), 16) if status_code == 429 else min(2 ** attempt, 12)
                if status_code == 429:
                    sched = (6.0, 12.0, 18.0, 22.0, 26.0)
                    hint = _extract_retry_delay_secs(exc)
                    delay = min(max(hint + 1.0, 6.0), 70.0) if hint is not None else sched[min(attempt, len(sched) - 1)]
                else:
                    delay = base
                time.sleep(delay + random.uniform(0.0, 1.5))
        raise RuntimeError(f"OpenAI-compatible LLM call failed after retries: {last_err}") from last_err

    def _call_anthropic_with_retry(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        allow_fast_failover: bool = False,
    ) -> dict[str, Any]:
        if not self.settings.llm_api_key:
            raise RuntimeError("LLM_API_KEY is not configured for Anthropic adapter")
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        non_sys = [m for m in messages if m.get("role") != "system"]
        url = self.settings.llm_base_url.rstrip("/") + "/v1/messages"
        headers = {
            "x-api-key": self.settings.llm_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": non_sys,
        }
        if system_parts:
            body["system"] = "\n\n".join(str(p) for p in system_parts)

        last_err: Exception | None = None
        for attempt in range(4):
            try:
                r = httpx.post(url, headers=headers, json=body, timeout=90.0)
                r.raise_for_status()
                payload = r.json()
                text_chunks = [
                    b.get("text", "") for b in payload.get("content", []) if b.get("type") == "text"
                ]
                usage = payload.get("usage", {})
                return {
                    "content": "".join(text_chunks),
                    "tool_calls": [],
                    "input_tokens": int(usage.get("input_tokens", 0)),
                    "output_tokens": int(usage.get("output_tokens", 0)),
                    "raw": payload,
                }
            except Exception as exc:
                last_err = exc
                if attempt == 3:
                    break
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"Anthropic LLM call failed after retries: {last_err}") from last_err

    def chat_structured(
        self,
        *,
        messages: list[dict[str, Any]],
        schema: Type[T],
        model: str | None = None,
        role: str = "planner",
        case_id: str | None = None,
        max_tokens: int | None = None,
    ) -> tuple[T, list[LLMResponse]]:
        """Call the model expecting JSON matching `schema`, with 1 repair attempt."""
        responses: list[LLMResponse] = []
        resp = self.chat(
            messages=messages,
            model=model,
            role=role,
            case_id=case_id,
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
        )
        responses.append(resp)
        def _parse_schema(raw_content: str) -> T:
            cleaned = _strip_json_fences(raw_content)
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
                    return schema.model_validate(parsed[0])
            except json.JSONDecodeError:
                pass
            return schema.model_validate_json(cleaned)

        try:
            return _parse_schema(resp.content), responses
        except (ValidationError, ValueError) as first_err:
            repair_messages = list(messages) + [
                {"role": "assistant", "content": resp.content},
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON failed schema validation with this error:\n"
                        f"{first_err}\n"
                        f"Return ONLY valid JSON matching schema {schema.__name__} with no markdown fences."
                    ),
                },
            ]
            resp2 = self.chat(
                messages=repair_messages,
                model=model,
                role=f"{role}_repair",
                case_id=case_id,
                response_format={"type": "json_object"},
                max_tokens=max_tokens,
            )
            responses.append(resp2)
            return _parse_schema(resp2.content), responses


def _strip_json_fences(text: str) -> str:
    import re

    stripped = re.sub(r"<thought>.*?</thought>", "", text, flags=re.DOTALL).strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped
