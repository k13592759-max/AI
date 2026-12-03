"""SQLite persistence layer for conversations, tasks, non-secret settings, and audit logs."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.security.redaction import redact_secrets


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatabaseManager:
    """Thread-safe SQLite manager with WAL mode and parameterized queries."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    language TEXT DEFAULT 'auto',
                    model TEXT DEFAULT '',
                    source TEXT DEFAULT 'text',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session_created
                    ON messages(session_id, created_at);

                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    notes TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'todo',
                    priority TEXT NOT NULL DEFAULT 'normal',
                    due_at TEXT DEFAULT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    async def add_message(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        language: str = "auto",
        model: str = "",
        source: str = "text",
    ) -> dict[str, Any]:
        record = {
            "id": str(uuid.uuid4()),
            "session_id": session_id,
            "role": role,
            "content": content,
            "language": language,
            "model": model,
            "source": source,
            "created_at": _utc_now(),
        }

        def _insert() -> None:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO messages (id, session_id, role, content, language, model, source, created_at)
                    VALUES (:id, :session_id, :role, :content, :language, :model, :source, :created_at)
                    """,
                    record,
                )

        await asyncio.to_thread(_insert)
        return record

    async def get_recent_messages(
        self,
        session_id: str = "default",
        limit: int = 24,
    ) -> list[dict[str, Any]]:
        def _query() -> list[dict[str, Any]]:
            with self._lock, self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, session_id, role, content, language, model, source, created_at
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
                return [dict(r) for r in reversed(rows)]

        return await asyncio.to_thread(_query)

    async def clear_messages(self, session_id: str = "default") -> int:
        def _delete() -> int:
            with self._lock, self._connect() as conn:
                cur = conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                return cur.rowcount

        return await asyncio.to_thread(_delete)

    async def list_tasks(self) -> list[dict[str, Any]]:
        def _query() -> list[dict[str, Any]]:
            with self._lock, self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, title, notes, status, priority, due_at, created_at, updated_at
                    FROM tasks
                    ORDER BY CASE status WHEN 'todo' THEN 0 WHEN 'in_progress' THEN 1 ELSE 2 END,
                             created_at DESC
                    """
                ).fetchall()
                return [dict(r) for r in rows]

        return await asyncio.to_thread(_query)

    async def create_task(
        self,
        *,
        title: str,
        notes: str = "",
        priority: str = "normal",
        due_at: str | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        record = {
            "id": str(uuid.uuid4()),
            "title": title.strip(),
            "notes": notes.strip(),
            "status": "todo",
            "priority": priority,
            "due_at": due_at,
            "created_at": now,
            "updated_at": now,
        }

        def _insert() -> None:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO tasks (id, title, notes, status, priority, due_at, created_at, updated_at)
                    VALUES (:id, :title, :notes, :status, :priority, :due_at, :created_at, :updated_at)
                    """,
                    record,
                )

        await asyncio.to_thread(_insert)
        return record

    async def update_task(self, task_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {"title", "notes", "status", "priority", "due_at"}
        updates = {k: v for k, v in fields.items() if k in allowed and v is not None}
        if not updates:
            return await self.get_task(task_id)
        updates["updated_at"] = _utc_now()

        def _update() -> dict[str, Any] | None:
            set_clause = ", ".join(f"{col} = :{col}" for col in updates)
            params = {**updates, "id": task_id}
            with self._lock, self._connect() as conn:
                cur = conn.execute(f"UPDATE tasks SET {set_clause} WHERE id = :id", params)
                if cur.rowcount == 0:
                    return None
                row = conn.execute(
                    "SELECT id, title, notes, status, priority, due_at, created_at, updated_at FROM tasks WHERE id = ?",
                    (task_id,),
                ).fetchone()
                return dict(row) if row else None

        return await asyncio.to_thread(_update)

    async def get_task(self, task_id: str) -> dict[str, Any] | None:
        def _query() -> dict[str, Any] | None:
            with self._lock, self._connect() as conn:
                row = conn.execute(
                    "SELECT id, title, notes, status, priority, due_at, created_at, updated_at FROM tasks WHERE id = ?",
                    (task_id,),
                ).fetchone()
                return dict(row) if row else None

        return await asyncio.to_thread(_query)

    async def delete_task(self, task_id: str) -> bool:
        def _delete() -> bool:
            with self._lock, self._connect() as conn:
                cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
                return cur.rowcount > 0

        return await asyncio.to_thread(_delete)

    async def get_settings_map(self) -> dict[str, Any]:
        def _query() -> dict[str, Any]:
            with self._lock, self._connect() as conn:
                rows = conn.execute("SELECT key, value FROM settings").fetchall()
                result: dict[str, Any] = {}
                for row in rows:
                    try:
                        result[row["key"]] = json.loads(row["value"])
                    except json.JSONDecodeError:
                        result[row["key"]] = row["value"]
                return result

        return await asyncio.to_thread(_query)

    async def save_settings_map(self, values: dict[str, Any]) -> None:
        now = _utc_now()

        def _upsert() -> None:
            with self._lock, self._connect() as conn:
                for key, val in values.items():
                    if "api_key" in key.lower() or "secret" in key.lower() or "token" in key.lower():
                        continue  # Never persist secrets in SQLite
                    conn.execute(
                        """
                        INSERT INTO settings (key, value, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                        """,
                        (key, json.dumps(val), now),
                    )

        await asyncio.to_thread(_upsert)

    async def write_audit(
        self,
        *,
        event_type: str,
        actor: str,
        detail: str,
        status: str = "ok",
    ) -> None:
        safe_detail = redact_secrets(detail)
        record = (str(uuid.uuid4()), event_type, actor, safe_detail, status, _utc_now())

        def _insert() -> None:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO audit_logs (id, event_type, actor, detail, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    record,
                )

        await asyncio.to_thread(_insert)

    async def list_audit_logs(self, limit: int = 30) -> list[dict[str, Any]]:
        def _query() -> list[dict[str, Any]]:
            with self._lock, self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, event_type, actor, detail, status, created_at
                    FROM audit_logs
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(r) for r in rows]

        return await asyncio.to_thread(_query)
