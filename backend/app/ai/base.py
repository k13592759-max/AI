"""Abstract interface for modular AI brain providers (OpenRouter, future Ollama)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True, slots=True)
class ModelInfo:
    id: str
    name: str
    context_length: int | None = None
    pricing_prompt: str | None = None
    pricing_completion: str | None = None
    is_free: bool = False


@dataclass(frozen=True, slots=True)
class ChatCompletionResult:
    content: str
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class ConnectionTestResult:
    ok: bool
    provider: str
    model: str
    model_verified: bool
    latency_ms: float
    message: str
    available_model_count: int = 0
    details: dict[str, object] = field(default_factory=dict)


class AIProvider(ABC):
    """Modular contract that any LLM backend must implement."""

    name: str = "base"

    @abstractmethod
    async def list_models(self, *, force_refresh: bool = False) -> list[ModelInfo]:
        """Fetch available models from the provider."""

    @abstractmethod
    async def verify_model(self, model_id: str) -> bool:
        """Return True if the model ID exists in the provider's catalog."""

    @abstractmethod
    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.6,
        max_tokens: int = 800,
    ) -> ChatCompletionResult:
        """Generate a complete response."""

    @abstractmethod
    async def stream_chat(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.6,
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        """Yield incremental response text chunks."""

    @abstractmethod
    async def test_connection(self, *, model: str | None = None) -> ConnectionTestResult:
        """Verify credentials, network reachability, and model availability."""

    @abstractmethod
    async def aclose(self) -> None:
        """Clean up underlying HTTP clients."""
