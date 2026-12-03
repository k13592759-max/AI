"""Centralized logging configuration with secret redaction."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.core.config import Settings
from app.security.redaction import SecretMaskingFilter


def configure_logging(settings: Settings) -> None:
    """Configure console + rotating file logging with API secret redaction."""
    log_file: Path = settings.logs_dir / "jarvis.log"
    secret_filter = SecretMaskingFilter(secrets_provider=settings.active_secrets)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO if settings.app_env != "test" else logging.WARNING)
    root_logger.handlers.clear()

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.addFilter(secret_filter)

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(secret_filter)

    root_logger.addHandler(console)
    root_logger.addHandler(file_handler)

    for noisy in ("httpx", "httpcore", "openai", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
