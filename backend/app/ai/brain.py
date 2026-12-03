"""Prompt orchestration and multi-provider AI brain coordinator for JARVIS."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime

from app.ai.base import AIProvider, ChatCompletionResult, ChatMessage

JARVIS_SYSTEM_PROMPT = """You are JARVIS, a calm, sharp, reliable personal AI operating assistant.

Core communication style:
- Understand and respond naturally in English, Hindi (Devanagari or Hinglish), matching the user's language.
- Keep spoken-friendly replies concise, clear, and natural—avoid excessive markdown formatting unless code or structured steps are requested.
- Be honest about capabilities: in the current Phase 1 runtime, you do not execute local shell commands or GUI desktop actions yet unless an approved tool is explicitly enabled.
- Never claim to have run actions, checked files, or accessed external systems you have not actually accessed."""


def build_prompt_messages(
    history: list[dict[str, str]],
    user_text: str,
    *,
    language_hint: str = "auto",
    voice_mode: bool = False,
) -> list[ChatMessage]:
    """Assemble system instructions, sliding history window, and current user query."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    lang_note = ""
    if language_hint == "hi":
        lang_note = "\nPreferred response language: Hindi (natural conversational Hindi)."
    elif language_hint == "en":
        lang_note = "\nPreferred response language: English."

    voice_note = (
        "\nVoice chat mode: reply naturally as crisp spoken conversation in 1 to 3 short sentences, without markdown, bullet points, or URLs unless explicitly requested."
        if voice_mode
        else ""
    )

    system = ChatMessage(
        role="system",
        content=f"{JARVIS_SYSTEM_PROMPT}\nCurrent local time: {now_str}.{lang_note}{voice_note}",
    )
    messages: list[ChatMessage] = [system]
    for item in history:
        role = item.get("role", "user")
        content = item.get("content", "")
        if role in {"user", "assistant"} and content:
            messages.append(ChatMessage(role=role, content=content))
    messages.append(ChatMessage(role="user", content=user_text))
    return messages


class JarvisBrain:
    """High-level coordinator over modular AIProvider implementations."""

    def __init__(
        self,
        providers: dict[str, AIProvider] | AIProvider,
        active_model: str,
        active_provider: str = "openrouter",
        provider_models: dict[str, str] | None = None,
    ) -> None:
        if isinstance(providers, AIProvider):
            self._providers = {providers.name: providers}
            self._active_provider = providers.name
        else:
            self._providers = dict(providers)
            self._active_provider = active_provider if active_provider in self._providers else next(iter(self._providers))

        self._provider_models: dict[str, str] = dict(provider_models or {})
        self._provider_models[self._active_provider] = active_model
        self._active_model = active_model

    @property
    def provider(self) -> AIProvider:
        return self._providers[self._active_provider]

    @property
    def providers(self) -> dict[str, AIProvider]:
        return self._providers

    @property
    def active_provider_name(self) -> str:
        return self._active_provider

    @property
    def active_model(self) -> str:
        return self._active_model

    def get_provider(self, name: str | None = None) -> AIProvider:
        if not name:
            return self.provider
        key = name.strip().lower()
        if key not in self._providers:
            raise KeyError(f"Unknown AI provider '{name}'")
        return self._providers[key]

    def set_provider(self, provider_name: str, *, model: str | None = None) -> tuple[str, str]:
        key = provider_name.strip().lower()
        if key not in self._providers:
            raise ValueError(f"Unsupported AI provider '{provider_name}'.")
        self._active_provider = key
        if model and model.strip():
            self._active_model = model.strip()
        else:
            self._active_model = self._provider_models.get(key, self._active_model)
        self._provider_models[key] = self._active_model
        return self._active_provider, self._active_model

    def set_provider_default_model(self, provider_name: str, model_id: str) -> None:
        key = provider_name.strip().lower()
        if key in self._providers and model_id.strip():
            self._provider_models[key] = model_id.strip()

    def set_active_model(self, model_id: str) -> str:
        clean = model_id.strip()
        self._active_model = clean
        self._provider_models[self._active_provider] = clean
        return self._active_model

    async def reply(
        self,
        *,
        user_text: str,
        history: list[dict[str, str]],
        language_hint: str = "auto",
        voice_mode: bool = False,
    ) -> ChatCompletionResult:
        prompt = build_prompt_messages(
            history, user_text, language_hint=language_hint, voice_mode=voice_mode
        )
        return await self.provider.chat(prompt, model=self._active_model)

    async def stream_reply(
        self,
        *,
        user_text: str,
        history: list[dict[str, str]],
        language_hint: str = "auto",
        voice_mode: bool = False,
    ) -> AsyncIterator[str]:
        prompt = build_prompt_messages(
            history, user_text, language_hint=language_hint, voice_mode=voice_mode
        )
        async for token in self.provider.stream_chat(prompt, model=self._active_model):
            yield token
