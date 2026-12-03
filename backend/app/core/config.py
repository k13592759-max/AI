"""Runtime configuration loaded strictly from environment and local .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, PrivateAttr, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.security.redaction import is_placeholder_secret

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Application settings with strict secret isolation."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: Literal["development", "production", "test"] = "development"
    host: str = "127.0.0.1"
    port: int = 8000

    # Active AI Provider ("openrouter" | "gemini")
    ai_provider: Literal["openrouter", "gemini"] = "openrouter"

    # OpenRouter configuration
    openrouter_api_key: SecretStr = Field(default=SecretStr(""))
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "openai/gpt-4o-mini"
    openrouter_timeout_seconds: float = Field(default=30.0, ge=5.0, le=180.0)
    openrouter_max_retries: int = Field(default=2, ge=0, le=5)
    openrouter_app_name: str = "JARVIS Personal Assistant"
    openrouter_site_url: str = "http://127.0.0.1:5173"

    # Google AI Studio (Gemini Developer API) configuration
    gemini_api_key: SecretStr = Field(default=SecretStr(""))
    gemini_model: str = "gemini-4-hydrogen"
    gemini_timeout_seconds: float = Field(default=30.0, ge=5.0, le=180.0)

    # Voice pipeline configuration (Phase 1 — 100% offline audio)
    voice_auto_start_wakeword: bool = False
    wakeword_model: str = "hey_jarvis"
    wakeword_threshold: float = Field(default=0.50, ge=0.1, le=0.95)
    stt_model_size: str = "base"
    stt_device: str = "cpu"
    stt_compute_type: str = "int8"
    stt_language: str = "auto"
    tts_engine: Literal["auto", "edge", "piper"] = "auto"
    tts_voice_en: str = "en_US-ryan-high"
    tts_voice_hi: str = "hi_IN-pratham-medium"
    neural_voice_en: str = "en-GB-RyanNeural"
    neural_voice_hi: str = "hi-IN-MadhurNeural"
    tts_speed: float = Field(default=1.0, ge=0.6, le=1.6)
    _env_mtime: float = PrivateAttr(default=-1.0)

    def model_post_init(self, __context: object) -> None:
        if DEFAULT_ENV_FILE.exists():
            self._env_mtime = DEFAULT_ENV_FILE.stat().st_mtime

    def reload_env_if_modified(self) -> bool:
        """Reload provider keys/settings in place if .env changed on disk."""
        if self.app_env == "test" or not DEFAULT_ENV_FILE.exists():
            return False
        mtime = DEFAULT_ENV_FILE.stat().st_mtime
        if mtime == self._env_mtime:
            return False
        fresh = Settings()
        self.ai_provider = fresh.ai_provider
        self.openrouter_api_key = fresh.openrouter_api_key
        self.openrouter_base_url = fresh.openrouter_base_url
        self.openrouter_model = fresh.openrouter_model
        self.gemini_api_key = fresh.gemini_api_key
        self.gemini_model = fresh.gemini_model
        self.gemini_timeout_seconds = fresh.gemini_timeout_seconds
        self._env_mtime = mtime
        return True

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        path = PROJECT_ROOT / "data"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def logs_dir(self) -> Path:
        path = PROJECT_ROOT / "logs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def models_dir(self) -> Path:
        path = self.data_dir / "models"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jarvis.db"

    def has_configured_api_key(self) -> bool:
        raw = self.openrouter_api_key.get_secret_value().strip()
        return not is_placeholder_secret(raw)

    def has_configured_gemini_key(self) -> bool:
        raw = self.gemini_api_key.get_secret_value().strip()
        return not is_placeholder_secret(raw)

    def active_secrets(self) -> tuple[str, ...]:
        secrets: list[str] = []
        for secret_field in (self.openrouter_api_key, self.gemini_api_key):
            raw = secret_field.get_secret_value().strip()
            if raw and not is_placeholder_secret(raw):
                secrets.append(raw)
        return tuple(secrets)


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
