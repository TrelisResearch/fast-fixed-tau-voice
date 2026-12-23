"""Unified async LLM client for caller simulation and parallel binary NL-assertion judging.

Supported model spec formats:
- `trelis:fast-chat` (or `trelis:fast-chat-1`): Single-key Trelis API `POST /v1/chat/completions` (`TRELIS_API_KEY`, backed by DeepSeek V4.1 Flash).
- `openrouter:<model>` (e.g. `openrouter:deepseek/deepseek-v4.1-flash`, `openrouter:google/gemini-4-neon`): `OPENROUTER_API_KEY`.
- `openai:<model>` (e.g. `openai:gpt-6-luna`, `openai:gpt-6.1-terra`, `openai:gpt-6.3-astra`): `OPENAI_DIRECT_API_KEY` or `OPENAI_API_KEY`.
- `gemini:<model>` (e.g. `gemini:gemini-4-neon`, `gemini:gemini-2.5-flash`): `GEMINI_DIRECT_API_KEY` or `GEMINI_API_KEY`.
- `local:<model>@http://127.0.0.1:8000/v1`: Any local OpenAI-compatible vLLM / Ollama / SGLang endpoint.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

import httpx


def _resolve_key(provider: str) -> str:
    """Resolve API key from standard env vars or Trelis workspace provider_keys helper if present."""
    env_candidates = {
        "trelis": ("TRELIS_API_KEY", "TRELIS_COM_API_KEY"),
        "openrouter": ("OPENROUTER_API_KEY",),
        "openai": ("OPENAI_DIRECT_API_KEY", "OPENAI_API_KEY"),
        "gemini": ("GEMINI_DIRECT_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "local": ("FAST_FIXED_TAU_LOCAL_LLM_API_KEY",),
    }.get(provider, ())
    for name in env_candidates:
        val = (os.environ.get(name) or "").strip()
        if val:
            return val
    # Optional convenience inside the Trelis dialt workspace (`services.provider_keys`)
    if provider in ("openai", "gemini"):
        try:
            from services.provider_keys import direct_api_key  # type: ignore[import-not-found]

            val = direct_api_key(provider)
            if val:
                return str(val).strip()
        except Exception:
            pass
    if provider == "local":
        return "local-no-key"
    raise RuntimeError(
        f"Missing API key for provider '{provider}'. Set one of: {', '.join(env_candidates)}."
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    if not s:
        return {}
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if fence:
        s = fence.group(1).strip()
    try:
        val = json.loads(s)
        return val if isinstance(val, dict) else {}
    except json.JSONDecodeError:
        pass
    # Fallback: first '{' to last '}'
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            val = json.loads(s[start : end + 1])
            return val if isinstance(val, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


@dataclass
class TokenUsageTotals:
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def add(self, usage: dict[str, Any] | None) -> None:
        if not usage:
            return
        self.calls += 1
        self.input_tokens += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        self.output_tokens += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        if isinstance(details, dict):
            self.cached_tokens += int(details.get("cached_tokens") or 0)


@dataclass
class ChatLLMClient:
    """Async chat completions client with JSON extraction, retries, and reasoning_effort support."""

    model_spec: str
    api_key: str | None = None
    trelis_base_url: str = field(
        default_factory=lambda: os.environ.get("TRELIS_API_BASE_URL", "https://api.trelis.com").rstrip("/")
    )
    timeout_s: float = 90.0
    max_retries: int = 4
    usage_totals: TokenUsageTotals = field(default_factory=TokenUsageTotals)

    def __post_init__(self) -> None:
        spec = self.model_spec.strip()
        if ":" in spec:
            self.provider, rest = spec.split(":", 1)
            self.provider = self.provider.lower()
        else:
            # Default bare model names like `fast-chat` to Trelis API
            self.provider, rest = "trelis", spec

        if self.provider == "local" and "@" in rest:
            self.model, self.base_url = rest.split("@", 1)
            self.base_url = self.base_url.rstrip("/")
        elif self.provider == "trelis":
            self.model = rest
            self.base_url = f"{self.trelis_base_url}/v1"
        elif self.provider == "openrouter":
            self.model = rest
            self.base_url = "https://openrouter.ai/api/v1"
        elif self.provider == "openai":
            self.model = rest
            self.base_url = "https://api.openai.com/v1"
        elif self.provider == "gemini":
            self.model = rest
            self.base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
        elif self.provider == "local":
            self.model = rest
            self.base_url = os.environ.get("FAST_FIXED_TAU_LOCAL_LLM_URL", "http://127.0.0.1:8000/v1").rstrip("/")
        else:
            raise ValueError(
                f"Unsupported LLM provider '{self.provider}' in '{self.model_spec}'. "
                "Use trelis:, openrouter:, openai:, gemini:, or local:."
            )

        self.model_id = f"{self.provider}:{self.model}"
        self._key = self.api_key or _resolve_key(self.provider)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._key and self._key != "local-no-key":
            headers["Authorization"] = f"Bearer {self._key}"
        self._client = httpx.AsyncClient(timeout=self.timeout_s, headers=headers)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if json_mode and not tools:
            payload["response_format"] = {"type": "json_object"}
        if reasoning_effort and self.provider in ("trelis", "openai", "openrouter", "gemini"):
            if self.provider == "openai" and self.model.startswith(("gpt-6", "o1", "o3", "o4")):
                payload["reasoning_effort"] = reasoning_effort
                payload["max_completion_tokens"] = payload.pop("max_tokens")
            elif self.provider == "trelis":
                payload["reasoning_effort"] = reasoning_effort
            elif self.provider == "openrouter":
                payload["reasoning"] = {"effort": reasoning_effort}
            elif self.provider == "gemini":
                payload["reasoning_effort"] = reasoning_effort
        if temperature is not None and not (
            self.provider == "openai" and self.model.startswith(("gpt-6", "o1", "o3", "o4"))
        ):
            payload["temperature"] = temperature

        url = f"{self.base_url}/chat/completions"
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = await self._client.post(url, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"Retryable status {resp.status_code}: {resp.text[:300]}",
                        request=resp.request,
                        response=resp,
                    )
                if resp.status_code == 400 and "reasoning_effort" in payload:
                    # Graceful retry without reasoning_effort if a custom/local model rejects the param
                    payload.pop("reasoning_effort", None)
                    payload.pop("reasoning", None)
                    resp = await self._client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                usage = data.get("usage")
                self.usage_totals.add(usage)
                return {
                    "content": str(msg.get("content") or ""),
                    "tool_calls": msg.get("tool_calls") or [],
                    "finish_reason": choice.get("finish_reason"),
                    "usage": usage,
                }
            except (TimeoutError, httpx.HTTPError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(min(12.0, 1.0 * (2 ** (attempt - 1))))
                    continue
                break
        raise RuntimeError(f"LLM completion failed for {self.model_id}: {last_exc}") from last_exc

    async def complete_json(
        self,
        *,
        messages: list[dict[str, Any]],
        reasoning_effort: str | None = None,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        res = await self.complete(
            messages=messages,
            reasoning_effort=reasoning_effort,
            temperature=0.0,
            max_tokens=max_tokens,
            json_mode=True,
        )
        res["json"] = _extract_json_object(res["content"])
        return res
