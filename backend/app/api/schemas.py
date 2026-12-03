"""Pydantic request and response schemas for JARVIS API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    session_id: str = Field(default="default", min_length=1, max_length=64)
    language: Literal["auto", "en", "hi"] = "auto"
    speak: bool | None = None


class ModelSelectRequest(BaseModel):
    model: str = Field(..., min_length=2, max_length=160)


class ProviderSelectRequest(BaseModel):
    provider: Literal["openrouter", "gemini"]
    model: str | None = Field(default=None, min_length=2, max_length=160)


class SpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    language: Literal["auto", "en", "hi"] = "auto"


class TaskCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    notes: str = Field(default="", max_length=2000)
    priority: Literal["low", "normal", "high"] = "normal"
    due_at: str | None = Field(default=None, max_length=64)


class TaskUpdateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    notes: str | None = Field(default=None, max_length=2000)
    status: Literal["todo", "in_progress", "done"] | None = None
    priority: Literal["low", "normal", "high"] | None = None
    due_at: str | None = Field(default=None, max_length=64)


class SettingsUpdateRequest(BaseModel):
    active_provider: Literal["openrouter", "gemini"] | None = None
    active_model: str | None = Field(default=None, min_length=2, max_length=160)
    wakeword_threshold: float | None = Field(default=None, ge=0.1, le=0.95)
    stt_language: Literal["auto", "en", "hi"] | None = None
    tts_engine: Literal["auto", "edge", "piper"] | None = None
    tts_voice_en: str | None = Field(default=None, min_length=3, max_length=120)
    tts_voice_hi: str | None = Field(default=None, min_length=3, max_length=120)
    neural_voice_en: str | None = Field(default=None, min_length=3, max_length=120)
    neural_voice_hi: str | None = Field(default=None, min_length=3, max_length=120)
    tts_speed: float | None = Field(default=None, ge=0.6, le=1.6)
    speak_text_replies: bool | None = None
    barge_in_enabled: bool | None = None
    input_device: int | None = Field(default=None, ge=-1)
    output_device: int | None = Field(default=None, ge=-1)
