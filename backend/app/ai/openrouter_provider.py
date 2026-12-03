"""OpenRouter AI provider built on the official OpenAI-compatible SDK and httpx."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator

import httpx
import openai
from openai import AsyncOpenAI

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
    AICreditsError,
    AIModelError,
    AINetworkError,
    AIProviderError,
    AIRateLimitError,
    AIUpstreamError,
)
from app.core.config import Settings
from app.security.redaction import redact_secrets

logger = logging.getLogger(__name__)


class OpenRouterProvider(AIProvider):
    """Modular OpenRouter implementation using https://openrouter.ai/api/v1."""

    name = "openrouter"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._models_cache: list[ModelInfo] = []
        self._models_cached_at: float = 0.0
        self._cache_ttl_seconds: float = 300.0
        self._http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.openrouter_timeout_seconds),
        )
        self._sdk_client: AsyncOpenAI | None = None
        self._last_api_key: str = ""

    def _get_api_key(self) -> str:
        if not self._settings.has_configured_api_key():
            raise AIConfigError(
                "OPENROUTER_API_KEY is missing or still set to a placeholder in .env."
            )
        return self._settings.openrouter_api_key.get_secret_value().strip()

    def _get_sdk_client(self) -> AsyncOpenAI:
        api_key = self._get_api_key()
        if self._sdk_client is None or api_key != self._last_api_key:
            self._last_api_key = api_key
            self._sdk_client = AsyncOpenAI(
                base_url=self._settings.openrouter_base_url.rstrip("/"),
                api_key=api_key,
                timeout=self._settings.openrouter_timeout_seconds,
                max_retries=0,  # Controlled retries handled explicitly below
                default_headers={
                    "HTTP-Referer": self._settings.openrouter_site_url,
                    "X-Title": self._settings.openrouter_app_name,
                },
            )
        return self._sdk_client

    def _translate_exception(self, exc: Exception, model_id: str) -> AIProviderError:
        secrets = self._settings.active_secrets()
        raw = redact_secrets(str(exc), secrets)

        if isinstance(exc, AIProviderError):
            return exc
        if isinstance(exc, openai.AuthenticationError):
            return AIAuthError(
                "OpenRouter rejected the API key (401). Rotate/update OPENROUTER_API_KEY in .env."
            )
        if isinstance(exc, openai.PermissionDeniedError):
            return AIAuthError("OpenRouter permission denied (403) for this key or model.")
        if isinstance(exc, openai.RateLimitError):
            return AIRateLimitError(
                "OpenRouter rate limit exceeded (429). Wait briefly or switch to another model."
            )
        if isinstance(exc, openai.NotFoundError):
            return AIModelError(
                f"Model '{model_id}' was not found or is unavailable on OpenRouter."
            )
        if isinstance(exc, openai.BadRequestError):
            return AIModelError(f"OpenRouter rejected the request for '{model_id}': {raw}")
        if isinstance(exc, openai.APIStatusError):
            if exc.status_code == 402:
                return AICreditsError()
            if exc.status_code == 429:
                return AIRateLimitError()
            if exc.status_code == 401:
                return AIAuthError()
            if exc.status_code == 404:
                return AIModelError(f"Model '{model_id}' is unavailable on OpenRouter.")
            if exc.status_code >= 500:
                return AIUpstreamError(f"OpenRouter provider error ({exc.status_code}).")
            return AIProviderError(f"OpenRouter error ({exc.status_code}): {raw}")
        if isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException)):
            return AINetworkError(
                f"Timed out waiting for OpenRouter after {self._settings.openrouter_timeout_seconds:.0f}s."
            )
        if isinstance(exc, (openai.APIConnectionError, httpx.RequestError)):
            return AINetworkError("Cannot reach OpenRouter API. Check your internet connection.")

        return AIProviderError(f"Unexpected OpenRouter error: {raw}")

    async def list_models(self, *, force_refresh: bool = False) -> list[ModelInfo]:
        now = time.monotonic()
        if (
            not force_refresh
            and self._models_cache
            and (now - self._models_cached_at) < self._cache_ttl_seconds
        ):
            return self._models_cache

        url = f"{self._settings.openrouter_base_url.rstrip('/')}/models"
        headers: dict[str, str] = {"Accept": "application/json"}
        if self._settings.has_configured_api_key():
            headers["Authorization"] = (
                f"Bearer {self._settings.openrouter_api_key.get_secret_value().strip()}"
            )

        try:
            resp = await self._http_client.get(url, headers=headers)
            if resp.status_code == 401:
                raise AIAuthError()
            if resp.status_code >= 500:
                raise AIUpstreamError(f"OpenRouter /models returned {resp.status_code}.")
            resp.raise_for_status()
            payload = resp.json()
        except AIProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise AINetworkError("Timed out loading OpenRouter models catalog.") from exc
        except httpx.RequestError as exc:
            raise AINetworkError("Network error while loading OpenRouter models catalog.") from exc
        except Exception as exc:
            raise AIProviderError(redact_secrets(str(exc), self._settings.active_secrets())) from exc

        models: list[ModelInfo] = []
        for item in payload.get("data", []):
            model_id = str(item.get("id", "")).strip()
            if not model_id:
                continue
            pricing = item.get("pricing") or {}
            prompt_p = str(pricing.get("prompt", "")) if pricing.get("prompt") is not None else None
            comp_p = (
                str(pricing.get("completion", ""))
                if pricing.get("completion") is not None
                else None
            )
            is_free = model_id.endswith(":free") or (prompt_p in {"0", "0.0"} and comp_p in {"0", "0.0"})
            models.append(
                ModelInfo(
                    id=model_id,
                    name=str(item.get("name") or model_id),
                    context_length=item.get("context_length"),
                    pricing_prompt=prompt_p,
                    pricing_completion=comp_p,
                    is_free=is_free,
                )
            )

        models.sort(key=lambda m: m.id)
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
        temperature: float = 0.6,
        max_tokens: int = 800,
    ) -> ChatCompletionResult:
        target_model = (model or self._settings.openrouter_model).strip()
        client = self._get_sdk_client()
        payload = [{"role": m.role, "content": m.content} for m in messages]

        max_attempts = self._settings.openrouter_max_retries + 1
        last_err: AIProviderError | None = None

        for attempt in range(max_attempts):
            started = time.perf_counter()
            try:
                response = await client.chat.completions.create(
                    model=target_model,
                    messages=payload,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                latency_ms = (time.perf_counter() - started) * 1000.0
                choice = response.choices[0] if response.choices else None
                text = (choice.message.content if choice and choice.message else "") or ""
                usage = getattr(response, "usage", None)
                return ChatCompletionResult(
                    content=text.strip(),
                    model=getattr(response, "model", None) or target_model,
                    latency_ms=round(latency_ms, 1),
                    prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                    completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                )
            except Exception as exc:
                translated = self._translate_exception(exc, target_model)
                last_err = translated
                if not translated.retryable or attempt >= max_attempts - 1:
                    raise translated from exc
                backoff = min(4.0, 0.8 * (2**attempt))
                logger.warning(
                    "OpenRouter attempt %s/%s failed (%s); retrying in %.1fs",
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
        target_model = (model or self._settings.openrouter_model).strip()
        client = self._get_sdk_client()
        payload = [{"role": m.role, "content": m.content} for m in messages]

        try:
            stream = await client.chat.completions.create(
                model=target_model,
                messages=payload,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    yield content
        except Exception as exc:
            raise self._translate_exception(exc, target_model) from exc

    async def test_connection(self, *, model: str | None = None) -> ConnectionTestResult:
        target_model = (model or self._settings.openrouter_model).strip()
        started = time.perf_counter()

        if not self._settings.has_configured_api_key():
            return ConnectionTestResult(
                ok=False,
                provider=self.name,
                model=target_model,
                model_verified=False,
                latency_ms=0.0,
                message="OPENROUTER_API_KEY is not configured in .env yet.",
            )

        try:
            models = await self.list_models(force_refresh=True)
            model_verified = any(m.id == target_model for m in models)
            if not model_verified:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
                return ConnectionTestResult(
                    ok=False,
                    provider=self.name,
                    model=target_model,
                    model_verified=False,
                    latency_ms=latency_ms,
                    available_model_count=len(models),
                    message=f"Model '{target_model}' was not found in OpenRouter's live catalog.",
                )

            probe = await self.chat(
                [
                    ChatMessage(role="system", content="You are a connectivity check."),
                    ChatMessage(role="user", content="Reply with exactly: ONLINE"),
                ],
                model=target_model,
                temperature=0.0,
                max_tokens=16,
            )
            total_ms = round((time.perf_counter() - started) * 1000.0, 1)
            return ConnectionTestResult(
                ok=True,
                provider=self.name,
                model=probe.model,
                model_verified=True,
                latency_ms=total_ms,
                available_model_count=len(models),
                message=f"Connected to OpenRouter ({probe.model}) in {total_ms:.0f} ms.",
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
        await self._http_client.aclose()
        if self._sdk_client is not None:
            await self._sdk_client.close()
