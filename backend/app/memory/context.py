"""Memory interface seam (Phase 1 session context, ready for Phase 3 semantic vector memory)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from app.database.db import DatabaseManager


class MemoryStore(ABC):
    """Contract for short-term and long-term memory retrieval."""

    @abstractmethod
    async def load_context(self, session_id: str, limit: int = 16) -> list[dict[str, Any]]:
        """Return recent relevant turns for prompt construction."""


class SessionMemoryStore(MemoryStore):
    """Phase 1 SQLite-backed sliding conversation window."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    async def load_context(self, session_id: str = "default", limit: int = 16) -> list[dict[str, Any]]:
        return await self._db.get_recent_messages(session_id=session_id, limit=limit)
