"""FastAPI application entrypoint and lifecycle wiring for JARVIS."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.ai.brain import JarvisBrain
from app.ai.gemini_provider import GeminiProvider
from app.ai.openrouter_provider import OpenRouterProvider
from app.api.routes import router
from app.core.config import Settings, get_settings
from app.core.logging_config import configure_logging
from app.core.state import AssistantState, RealtimeHub
from app.database.db import DatabaseManager
from app.speech.pipeline import VoiceOrchestrator

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
logger = logging.getLogger(__name__)


@dataclass
class JarvisContainer:
    settings: Settings
    db: DatabaseManager
    hub: RealtimeHub
    brain: JarvisBrain
    voice: VoiceOrchestrator


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Create and configure the JARVIS FastAPI application."""
    settings = custom_settings or get_settings()
    configure_logging(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = DatabaseManager(settings.db_path)
        saved = await db.get_settings_map()

        providers = {
            "openrouter": OpenRouterProvider(settings),
            "gemini": GeminiProvider(settings),
        }

        saved_provider = saved.get("active_provider")
        if saved_provider in providers:
            active_provider = str(saved_provider)
        else:
            active_provider = settings.ai_provider

        if (
            active_provider == "openrouter"
            and not settings.has_configured_api_key()
            and settings.has_configured_gemini_key()
        ):
            active_provider = "gemini"
        elif (
            active_provider == "gemini"
            and not settings.has_configured_gemini_key()
            and settings.has_configured_api_key()
        ):
            active_provider = "openrouter"

        provider_models = {
            "openrouter": str(saved.get("model_openrouter") or settings.openrouter_model),
            "gemini": str(saved.get("model_gemini") or settings.gemini_model),
        }
        active_model = str(saved.get(f"model_{active_provider}") or provider_models[active_provider])
        provider_models[active_provider] = active_model

        hub = RealtimeHub(active_model=active_model, active_provider=active_provider)
        hub.bind_loop(asyncio.get_running_loop())

        brain = JarvisBrain(
            providers=providers,
            active_model=active_model,
            active_provider=active_provider,
            provider_models=provider_models,
        )
        voice = VoiceOrchestrator(settings=settings, hub=hub, db=db, brain=brain)
        voice.bind_loop(asyncio.get_running_loop())
        if saved:
            voice.apply_preferences(saved)

        active_key_ok = (
            settings.has_configured_gemini_key()
            if active_provider == "gemini"
            else settings.has_configured_api_key()
        )
        if not active_key_ok:
            needed_var = "GEMINI_API_KEY" if active_provider == "gemini" else "OPENROUTER_API_KEY"
            hub.update_state(
                state=AssistantState.IDLE,
                detail=f"Set {needed_var} in .env to enable AI replies",
            )
        else:
            hub.update_state(state=AssistantState.IDLE, detail="Ready")

        if settings.voice_auto_start_wakeword:
            try:
                voice.start_wakeword()
            except Exception as exc:
                logger.warning("Auto-start wakeword failed: %s", exc)

        app.state.jarvis = JarvisContainer(
            settings=settings,
            db=db,
            hub=hub,
            brain=brain,
            voice=voice,
        )
        logger.info("JARVIS backend started on http://%s:%s", settings.host, settings.port)

        try:
            yield
        finally:
            logger.info("Shutting down JARVIS backend...")
            voice.stop_wakeword()
            voice.stop_speaking()
            for p in providers.values():
                await p.aclose()

    app = FastAPI(
        title="JARVIS Personal AI Assistant",
        version="0.1.0",
        lifespan=lifespan,
    )

    allowed_origins = [
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
        "https://k13592759-max.github.io",
    ]
    app.state.jarvis_allowed_origins = frozenset(allowed_origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
