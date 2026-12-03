"""Authoritative JARVIS state machine and real-time WebSocket event hub."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from fastapi import WebSocket
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class AssistantState(str, Enum):
    """Required HUD & runtime states for JARVIS."""

    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    THINKING = "thinking"
    SPEAKING = "speaking"
    EXECUTING = "executing"
    OFFLINE = "offline"
    ERROR = "error"


class StateSnapshot(BaseModel):
    """Serializable snapshot broadcast to connected HUD clients."""

    state: AssistantState = AssistantState.IDLE
    detail: str = "Ready"
    error: str | None = None
    audio_level: float = Field(default=0.0, ge=0.0, le=1.0)
    wakeword_active: bool = False
    active_provider: str = "openrouter"
    active_model: str = ""
    stt_ready: bool = False
    tts_ready: bool = False
    wakeword_ready: bool = False
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class RealtimeHub:
    """Thread-safe WebSocket broadcaster and authoritative state store."""

    def __init__(self, active_model: str = "", active_provider: str = "openrouter") -> None:
        self._connections: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._snapshot = StateSnapshot(active_model=active_model, active_provider=active_provider)
        self._last_level_emit: float = 0.0

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind the main FastAPI asyncio loop so worker threads can emit safely."""
        self._loop = loop

    @property
    def snapshot(self) -> StateSnapshot:
        return self._snapshot

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.add(websocket)
        await self._send_safe(
            websocket,
            {"type": "state", "payload": self._snapshot.model_dump()},
        )

    def disconnect(self, websocket: WebSocket) -> None:
        self._connections.discard(websocket)

    def update_state(
        self,
        *,
        state: AssistantState | None = None,
        detail: str | None = None,
        error: str | None = None,
        clear_error: bool = False,
        audio_level: float | None = None,
        wakeword_active: bool | None = None,
        active_provider: str | None = None,
        active_model: str | None = None,
        stt_ready: bool | None = None,
        tts_ready: bool | None = None,
        wakeword_ready: bool | None = None,
    ) -> StateSnapshot:
        """Mutate snapshot fields and broadcast state change to clients."""
        updates: dict[str, Any] = {"updated_at": datetime.now(timezone.utc).isoformat()}
        if state is not None:
            updates["state"] = state
        if detail is not None:
            updates["detail"] = detail
        if clear_error:
            updates["error"] = None
        elif error is not None:
            updates["error"] = error
        if audio_level is not None:
            updates["audio_level"] = max(0.0, min(1.0, float(audio_level)))
        if wakeword_active is not None:
            updates["wakeword_active"] = wakeword_active
        if active_provider is not None:
            updates["active_provider"] = active_provider
        if active_model is not None:
            updates["active_model"] = active_model
        if stt_ready is not None:
            updates["stt_ready"] = stt_ready
        if tts_ready is not None:
            updates["tts_ready"] = tts_ready
        if wakeword_ready is not None:
            updates["wakeword_ready"] = wakeword_ready

        self._snapshot = self._snapshot.model_copy(update=updates)
        self.emit_threadsafe("state", self._snapshot.model_dump())
        return self._snapshot

    def emit_audio_level(self, level: float) -> None:
        """Throttle live audio level events (~15 Hz) to protect UI performance."""
        now = time.monotonic()
        if now - self._last_level_emit < 0.065:
            return
        self._last_level_emit = now
        clamped = max(0.0, min(1.0, float(level)))
        self._snapshot = self._snapshot.model_copy(update={"audio_level": clamped})
        self.emit_threadsafe("audio_level", {"level": clamped})

    def emit_threadsafe(self, event_type: str, payload: dict[str, Any]) -> None:
        """Schedule an event broadcast from any sync or worker thread."""
        if not self._loop or self._loop.is_closed():
            return
        message = {"type": event_type, "payload": payload}
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None

        if running is self._loop:
            self._loop.create_task(self.broadcast(message))
        else:
            asyncio.run_coroutine_threadsafe(self.broadcast(message), self._loop)

    async def broadcast(self, message: dict[str, Any]) -> None:
        if not self._connections:
            return
        stale: list[WebSocket] = []
        for ws in list(self._connections):
            ok = await self._send_safe(ws, message)
            if not ok:
                stale.append(ws)
        for ws in stale:
            self._connections.discard(ws)

    @staticmethod
    async def _send_safe(ws: WebSocket, message: dict[str, Any]) -> bool:
        try:
            await ws.send_json(message)
            return True
        except Exception as exc:
            logger.debug("WebSocket send failed, dropping client: %s", exc)
            return False
