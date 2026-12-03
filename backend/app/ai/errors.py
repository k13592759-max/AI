"""Typed AI provider error taxonomy with safe user-facing messages."""

from __future__ import annotations

from app.security.redaction import redact_secrets


class AIProviderError(Exception):
    """Base error raised by AI providers, safe for UI display."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "provider_error",
        status_code: int = 502,
        retryable: bool = False,
    ) -> None:
        safe_msg = redact_secrets(message)
        super().__init__(safe_msg)
        self.user_message = safe_msg
        self.code = code
        self.status_code = status_code
        self.retryable = retryable


class AIConfigError(AIProviderError):
    def __init__(self, message: str = "OpenRouter API key is not configured.") -> None:
        super().__init__(message, code="missing_api_key", status_code=400, retryable=False)


class AIAuthError(AIProviderError):
    def __init__(
        self,
        message: str = "Authentication failed. Check your rotated OPENROUTER_API_KEY in .env.",
    ) -> None:
        super().__init__(message, code="invalid_api_key", status_code=401, retryable=False)


class AICreditsError(AIProviderError):
    def __init__(
        self,
        message: str = "Insufficient OpenRouter credits. Add credits or switch to a free/lower-cost model.",
    ) -> None:
        super().__init__(message, code="insufficient_credits", status_code=402, retryable=False)


class AIRateLimitError(AIProviderError):
    def __init__(
        self,
        message: str = "OpenRouter rate limit reached. Please retry in a few seconds or switch models.",
    ) -> None:
        super().__init__(message, code="rate_limited", status_code=429, retryable=True)


class AIModelError(AIProviderError):
    def __init__(self, message: str = "Requested model is unavailable on OpenRouter.") -> None:
        super().__init__(message, code="model_unavailable", status_code=404, retryable=False)


class AINetworkError(AIProviderError):
    def __init__(
        self,
        message: str = "Network timeout or connection failure while reaching OpenRouter.",
    ) -> None:
        super().__init__(message, code="network_error", status_code=503, retryable=True)


class AIUpstreamError(AIProviderError):
    def __init__(
        self,
        message: str = "OpenRouter upstream provider returned a temporary error.",
    ) -> None:
        super().__init__(message, code="upstream_error", status_code=502, retryable=True)
