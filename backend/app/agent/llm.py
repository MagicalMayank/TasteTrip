"""LLM adapter interface + Ollama and OpenAI-compatible (Groq/Gemini/OpenRouter) adapters."""
from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx
from pydantic import BaseModel

from app.config import Settings, get_settings


class LLMError(RuntimeError):
    """Any failure while talking to the model."""


class LLMUnavailableError(LLMError):
    """The model backend is not reachable or not configured."""


class LLMResponse(BaseModel):
    content: str = ""
    model: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMAdapter(ABC):
    """Provider-agnostic chat interface used by the agent and the eval harness."""

    model: str = ""
    spec: str = ""

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        num_predict: int | None = None,
    ) -> LLMResponse:
        ...

    async def aclose(self) -> None:  # pragma: no cover - trivial
        return None


class OllamaAdapter(LLMAdapter):
    """Talks to a local Ollama server via POST /api/chat (non-streaming)."""

    def __init__(self, model: str, settings: Settings | None = None, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings or get_settings()
        self.model = model
        self.spec = model
        self.base_url = self.settings.ollama_base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.settings.llm_timeout_s, connect=5.0),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        num_predict: int | None = None,
    ) -> LLMResponse:
        s = self.settings
        options: dict[str, Any] = {
            "temperature": s.llm_temperature if temperature is None else temperature,
            "num_ctx": s.llm_num_ctx,
            "num_predict": num_predict if num_predict is not None else s.llm_num_predict_draft,
        }
        if s.llm_seed is not None:
            options["seed"] = s.llm_seed
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if json_schema is not None:
            payload["format"] = json_schema
        elif json_mode:
            payload["format"] = "json"

        t0 = time.perf_counter()
        try:
            resp = await self._client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(
                f"Ollama is not reachable at {self.base_url}. Start it with `ollama serve` and make sure the model is pulled: `ollama pull {self.model}`."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMError(f"Ollama request timed out after {s.llm_timeout_s:g}s (model {self.model}).") from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code == 404:
            raise LLMError(
                f"Ollama model '{self.model}' not found. Pull it with `ollama pull {self.model}` or set TASTETRIP_MODEL."
            )
        if resp.status_code >= 400:
            raise LLMError(f"Ollama error {resp.status_code}: {resp.text[:400]}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMError("Ollama returned a non-JSON response") from exc
        content = str((data.get("message") or {}).get("content") or "")
        return LLMResponse(
            content=content,
            model=str(data.get("model") or self.model),
            latency_ms=round(latency_ms, 1),
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
        )


class OpenAICompatAdapter(LLMAdapter):
    """OpenAI-compatible chat completions (Groq, Gemini, OpenRouter, OpenAI)."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key: str,
        provider: str,
        settings: Settings | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise LLMUnavailableError(f"Missing API key for provider '{provider}'.")
        self.settings = settings or get_settings()
        self.model = model
        self.provider = provider
        self.spec = f"{provider}:{model}"
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.settings.llm_timeout_s, connect=10.0),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        num_predict: int | None = None,
    ) -> LLMResponse:
        s = self.settings
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": s.llm_temperature if temperature is None else temperature,
            "max_tokens": num_predict if num_predict is not None else s.llm_num_predict_draft,
        }
        if json_mode or json_schema is not None:
            payload["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        try:
            resp = await self._client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
            )
        except httpx.TimeoutException as exc:
            raise LLMError(f"{self.provider} request timed out after {s.llm_timeout_s:g}s") from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"{self.provider} request failed: {exc}") from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise LLMError(f"{self.provider} error {resp.status_code}: {resp.text[:400]}")
        data = resp.json()
        try:
            content = str(data["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{self.provider} returned an unexpected response shape") from exc
        usage = data.get("usage") or {}
        return LLMResponse(
            content=content,
            model=str(data.get("model") or self.model),
            latency_ms=round(latency_ms, 1),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )


_PROVIDERS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    # provider: (base_url, key env var, extra env names)
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", ()),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", ("GOOGLE_API_KEY",)),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", ()),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", ()),
}


def make_adapter(spec: str | None = None, settings: Settings | None = None) -> LLMAdapter:
    """Build an adapter from a spec: Ollama tag or ``provider:model`` for hosted APIs."""
    settings = settings or get_settings()
    spec = (spec or settings.model).strip()
    if ":" in spec:
        prefix, rest = spec.split(":", 1)
        if prefix == "ollama":
            return OllamaAdapter(rest, settings)
        if prefix in _PROVIDERS:
            base_url, key_env, extras = _PROVIDERS[prefix]
            api_key = os.getenv(key_env) or next((os.getenv(e) for e in extras if os.getenv(e)), "")
            if not api_key:
                raise LLMUnavailableError(f"{key_env} is not set; cannot use model spec '{spec}'.")
            return OpenAICompatAdapter(rest, base_url=base_url, api_key=api_key, provider=prefix, settings=settings)
    # Bare Ollama tag, e.g. "qwen2.5:7b" or "llama3.1:8b".
    return OllamaAdapter(spec, settings)
