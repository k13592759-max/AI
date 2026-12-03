"""Secret redaction and security helpers for JARVIS."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-or-v1-[A-Za-z0-9_-]{12,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{12,}", re.IGNORECASE),
    re.compile(r"((?:OPENROUTER|GEMINI)_API_KEY\s*=\s*)([^\s\"']+)"),
)

_PLACEHOLDER_KEYS = {
    "",
    "your_new_rotated_api_key",
    "your_openrouter_api_key",
    "changeme",
    "replace_me",
}


def is_placeholder_secret(value: str | None) -> bool:
    """Return True if a secret value is empty or an obvious placeholder."""
    if not value:
        return True
    normalized = value.strip().lower()
    return normalized in _PLACEHOLDER_KEYS or normalized.startswith("your_")


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Mask API keys and bearer tokens before logging or returning error strings."""
    if not text:
        return text

    masked = text
    for secret in extra_secrets:
        if secret and not is_placeholder_secret(secret) and len(secret) >= 8:
            masked = masked.replace(secret, "***REDACTED***")

    masked = _KEY_PATTERNS[0].sub("sk-or-v1-***REDACTED***", masked)
    masked = _KEY_PATTERNS[1].sub("sk-***REDACTED***", masked)
    masked = _KEY_PATTERNS[2].sub("AIza***REDACTED***", masked)
    masked = _KEY_PATTERNS[3].sub(r"\1***REDACTED***", masked)
    masked = _KEY_PATTERNS[4].sub(r"\1***REDACTED***", masked)
    return masked


class SecretMaskingFilter(logging.Filter):
    """Logging filter that strips sensitive values from log messages and args."""

    def __init__(self, secrets_provider: callable[[], Sequence[str]] | None = None) -> None:
        super().__init__()
        self._secrets_provider = secrets_provider

    def filter(self, record: logging.LogRecord) -> bool:
        extra = self._secrets_provider() if self._secrets_provider else ()
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg, extra)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(str(v), extra) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a, extra) if isinstance(a, str) else a
                    for a in record.args
                )
        return True
