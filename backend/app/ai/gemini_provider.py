"""Google AI Studio (Gemini API) provider built on the official google-genai SDK."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai._gaos.errors import GenAiError

from app.ai.base import (
    AIProvider,
    ChatCompletionResult,
    ChatMessage,
    ConnectionTestResult,
    ModelInfo,
)
from app.ai.errors import (
    AIAuthError,
    AIConfigError,
    AIModelError,
    AINetworkError,
    AIProviderError,
    AIRateLimitError,
    AIUpstreamError,
)
from app.core.config import Settings
from app.security.redaction import redact_secrets

try:
    import httpx2
except ImportError:  # pragma: no cover - httpx2 is bundled with google-genai
    httpx2 = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_DEPRECATED_PREFIXES = ("gemini-1.", "gemini-2.0", "gemini-2.5")

_CURATED_GEMINI_MODELS: tuple[ModelInfo, ...] = (
    ModelInfo(id="gemini-4-hydrogen", name="Gemini 4 Hydrogen (Fast & Balanced)", context_length=1_000_000),
    ModelInfo(id="gemini-4-argon", name="Gemini 4 Argon (Efficient Reasoning)", context_length=1_000_000),
    ModelInfo(id="gemini-4-neon", name="Gemini 4 Neon (Frontier Intelligence)", context_length=1_000_000),
    ModelInfo(id="gemini-4-carbon", name="Gemini 4 Carbon (Strongest Reasoning)", context_length=1_000_000),
    ModelInfo(id="gemini-3.5-flash-lite", name="Gemini 3.5 Flash-Lite (Ultra Fast)", context_length=1_000_000),
    ModelInfo(id="gemini-3.1-flash-lite", name="Gemini 3.1 Flash-Lite", context_length=1_000_000),
    ModelInfo(id="gemma-4-31b-it", name="Gemma 4 31B IT", context_length=131_072),
    ModelInfo(id="gemma-4-26b-a4b-it", name="Gemma 4 26B-A4B MoE IT", context_length=131_072),
)


def _is_timeout_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
        return True
    if httpx2 is not None and isinstance(exc, httpx2.TimeoutException):
        return True
    return False


def _is_network_error(exc: Exception) -> bool:
    if isinstance(exc, (OSError, httpx.RequestError)):
        return True
    if httpx2 is not None and isinstance(exc, httpx2.RequestError):
        return True
    return False


def _build_interaction_payload(messages: list[ChatMessage]) -> tuple[str | None, Any]:
    """Convert internal ChatMessages into Interactions API system_instruction + input steps."""
    system_parts: list[str] = []
    steps: list[dict[str, Any]] = []

    for msg in messages:
        if msg.role == "system":
            if msg.content.strip():
                system_parts.append(msg.content.strip())
        elif msg.role == "user":
            steps.append(
                {
                    "type": "user_input",
                    "content": [{"type": "text", "text": msg.content}],
                }
            )
        elif msg.role == "assistant":
            steps.append(
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": msg.content}],
                }
            )

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    if len(steps) == 1 and steps[0]["type"] == "user_input":
        return system_instruction, steps[0]["content"][0]["text"]
    return system_instruction, steps


class GeminiProvider(AIProvider):
    """Official Google AI Studio provider powered by google-genai Interactions API."""

    name = "gemini"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._models_cache: list[ModelInfo] = []
        self._models_cached_at: float = 0.0
        self._cache_ttl_seconds: float = 300.0
        self._client: genai.Client | None = None
        self._last_api_key: str = ""

    def _get_api_key(self) -> str:
        if not self._settings.has_configured_gemini_key():
            raise AIConfigError(
                "GEMINI_API_KEY is missing or still set to a placeholder in .env."
            )
        return self._settings.gemini_api_key.get_secret_value().strip()

    def _get_client(self) -> genai.Client:
        api_key = self._get_api_key()
        if self._client is None or api_key != self._last_api_key:
            self._last_api_key = api_key
            timeout_ms = int(self._settings.gemini_timeout_seconds * 1000)
            self._client = genai.Client(
                api_key=api_key,
                http_options={"timeout": timeout_ms},
            )
        return self._client

    def _translate_exception(self, exc: Exception, model_id: str) -> AIProviderError:
        secrets = self._settings.active_secrets()
        raw = redact_secrets(str(exc), secrets)

        if isinstance(exc, AIProviderError):
            return exc
        if _is_timeout_error(exc):
            return AINetworkError(
                f"Timed out waiting for Google AI Studio after {self._settings.gemini_timeout_seconds:.0f}s."
            )

        status_code: int | None = None
        if isinstance(exc, GenAiError):
            status_code = getattr(exc, "status_code", None)
        elif isinstance(exc, genai_errors.APIError):
            status_code = getattr(exc, "code", None)

        if status_code is None:
            status_code = getattr(exc, "status_code", None)
        if status_code is None:
            status_code = getattr(exc, "code", None)
        if status_code is None:
            response = getattr(exc, "response", None)
            status_code = getattr(response, "status_code", None)
        try:
            status_code = int(status_code) if status_code is not None else None
        except (TypeError, ValueError):
            status_code = None
        if status_code is None:
            match = re.search(r"\bError code:\s*(\d{3})\b", raw, re.IGNORECASE)
            if match:
                status_code = int(match.group(1))

        if status_code is not None:
            if status_code in (401, 403):
                return AIAuthError(
                    "Google AI Studio rejected GEMINI_API_KEY. Verify your key at aistudio.google.com and update .env."
                )
            if status_code == 429:
                return AIRateLimitError(
                    "Google AI Studio rate limit or quota exceeded (429). Retry shortly or switch models."
                )
            if status_code == 404:
                return AIModelError(
                    f"Model '{model_id}' was not found on Google AI Studio."
                )
            if status_code == 400:
                return AIModelError(
                    f"Google AI Studio rejected the request for '{model_id}': {raw}"
                )
            if status_code >= 500:
                return AIUpstreamError(
                    f"Google AI Studio service returned an upstream error ({status_code})."
                )
            return AIProviderError(f"Google AI Studio error ({status_code}): {raw}")

        if _is_network_error(exc):
            return AINetworkError(
                "Cannot reach Google AI Studio API. Check your internet connection."
            )

        return AIProviderError(f"Unexpected Google AI Studio error: {raw}")

    async def list_models(self, *, force_refresh: bool = False) -> list[ModelInfo]:
        now = time.monotonic()
        if (
            not force_refresh
            and self._models_cache
            and (now - self._models_cached_at) < self._cache_ttl_seconds
        ):
            return self._models_cache

        if not self._settings.has_configured_gemini_key():
            return list(_CURATED_GEMINI_MODELS)

        client = self._get_client()
        discovered: dict[str, ModelInfo] = {}
        try:
            async for model in await client.aio.models.list():
                raw_name = str(getattr(model, "name", "") or "").strip()
                model_id = raw_name.removeprefix("models/")
                if not model_id or model_id.startswith(_DEPRECATED_PREFIXES):
                    continue
                if not any(tag in model_id for tag in ("gemini-", "gemma-")):
                    continue
                if any(skip in model_id for skip in ("embedding", "tts", "image", "lyria", "omni", "genie", "live", "transcribe")):
                    continue
                discovered[model_id] = ModelInfo(
                    id=model_id,
                    name=str(getattr(model, "display_name", None) or model_id),
                    context_length=getattr(model, "input_token_limit", None),
                    is_free=False,
                )
        except Exception as exc:
            raise self._translate_exception(exc, self._settings.gemini_model) from exc

        for fallback in _CURATED_GEMINI_MODELS:
            discovered.setdefault(fallback.id, fallback)

        models = sorted(discovered.values(), key=lambda m: m.id)
        self._models_cache = models
        self._models_cached_at = now
        return models

    async def verify_model(self, model_id: str) -> bool:
        models = await self.list_models()
        return any(m.id == model_id for m in models)

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.6,  # Kept in interface signature; Gemini 4 omits sampling overrides
        max_tokens: int = 800,
    ) -> ChatCompletionResult:
        del temperature
        target_model = (model or self._settings.gemini_model).strip()
        client = self._get_client()
        system_instruction, payload_input = _build_interaction_payload(messages)

        max_attempts = 3
        last_err: AIProviderError | None = None

        for attempt in range(max_attempts):
            started = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": target_model,
                    "input": payload_input,
                    "generation_config": {"max_output_tokens": max_tokens},
                    "store": False,
                }
                if system_instruction:
                    kwargs["system_instruction"] = system_instruction

                interaction = await client.aio.interactions.create(**kwargs)
                latency_ms = (time.perf_counter() - started) * 1000.0
                usage = getattr(interaction, "usage", None)
                return ChatCompletionResult(
                    content=(getattr(interaction, "output_text", None) or "").strip(),
                    model=target_model,
                    latency_ms=round(latency_ms, 1),
                    prompt_tokens=getattr(usage, "total_input_tokens", None) if usage else None,
                    completion_tokens=getattr(usage, "total_output_tokens", None) if usage else None,
                )
            except Exception as exc:
                translated = self._translate_exception(exc, target_model)
                last_err = translated
                if not translated.retryable or attempt >= max_attempts - 1:
                    raise translated from exc
                backoff = min(4.0, 0.8 * (2**attempt))
                logger.warning(
                    "Gemini attempt %s/%s failed (%s); retrying in %.1fs",
                    attempt + 1,
                    max_attempts,
                    translated.code,
                    backoff,
                )
                await asyncio.sleep(backoff)

        assert last_err is not None
        raise last_err

    async def stream_chat(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.6,
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        del temperature
        target_model = (model or self._settings.gemini_model).strip()
        client = self._get_client()
        system_instruction, payload_input = _build_interaction_payload(messages)

        try:
            kwargs: dict[str, Any] = {
                "model": target_model,
                "input": payload_input,
                "generation_config": {"max_output_tokens": max_tokens},
                "store": False,
                "stream": True,
            }
            if system_instruction:
                kwargs["system_instruction"] = system_instruction

            stream = await client.aio.interactions.create(**kwargs)
            async for event in stream:
                if getattr(event, "event_type", None) == "step.delta":
                    delta = getattr(event, "delta", None)
                    if delta is not None and getattr(delta, "type", None) == "text":
                        text = getattr(delta, "text", None)
                        if text:
                            yield text
        except Exception as exc:
            raise self._translate_exception(exc, target_model) from exc

    async def test_connection(self, *, model: str | None = None) -> ConnectionTestResult:
        target_model = (model or self._settings.gemini_model).strip()
        started = time.perf_counter()

        if not self._settings.has_configured_gemini_key():
            return ConnectionTestResult(
                ok=False,
                provider=self.name,
                model=target_model,
                model_verified=False,
                latency_ms=0.0,
                message="GEMINI_API_KEY is not configured in .env yet.",
            )

        try:
            models = await self.list_models(force_refresh=True)
            model_verified = any(m.id == target_model for m in models)
            probe = await self.chat(
                [
                    ChatMessage(role="system", content="You are a connectivity check."),
                    ChatMessage(role="user", content="Reply with exactly: ONLINE"),
                ],
                model=target_model,
                max_tokens=16,
            )
            total_ms = round((time.perf_counter() - started) * 1000.0, 1)
            return ConnectionTestResult(
                ok=True,
                provider=self.name,
                model=probe.model,
                model_verified=model_verified,
                latency_ms=total_ms,
                available_model_count=len(models),
                message=f"Connected to Google AI Studio ({probe.model}) in {total_ms:.0f} ms.",
                details={"probe_reply": probe.content},
            )
        except AIProviderError as exc:
            total_ms = round((time.perf_counter() - started) * 1000.0, 1)
            return ConnectionTestResult(
                ok=False,
                provider=self.name,
                model=target_model,
                model_verified=False,
                latency_ms=total_ms,
                message=exc.user_message,
                details={"error_code": exc.code},
            )

    async def aclose(self) -> None:
        if self._client is not None:
            try:
                await self._client.aio.aclose()
            except Exception:
                pass
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
