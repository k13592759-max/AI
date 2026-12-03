"""REST and WebSocket routes for JARVIS backend."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict
from typing import Any

import openwakeword.utils
import piper.download_voices
from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect

from app.ai.errors import AIProviderError
from app.api.schemas import (
    ChatRequest,
    ModelSelectRequest,
    ProviderSelectRequest,
    SettingsUpdateRequest,
    SpeakRequest,
    TaskCreateRequest,
    TaskUpdateRequest,
)
from app.core.state import AssistantState
from app.core.system_info import collect_system_info

logger = logging.getLogger(__name__)
router = APIRouter()


def _container(request_or_ws: Request | WebSocket) -> Any:
    return request_or_ws.app.state.jarvis


def _mask_secret(raw: str, configured: bool) -> tuple[bool, str]:
    if not configured:
        return False, "Not configured (update .env)"
    tail = raw.strip()[-4:] if len(raw.strip()) >= 4 else "****"
    return True, f"Configured (...{tail})"


def _provider_statuses(settings: Any) -> dict[str, dict[str, Any]]:
    or_ok, or_msg = _mask_secret(
        settings.openrouter_api_key.get_secret_value(),
        settings.has_configured_api_key(),
    )
    gem_ok, gem_msg = _mask_secret(
        settings.gemini_api_key.get_secret_value(),
        settings.has_configured_gemini_key(),
    )
    return {
        "openrouter": {"configured": or_ok, "status": or_msg, "label": "OpenRouter"},
        "gemini": {"configured": gem_ok, "status": gem_msg, "label": "Google AI Studio (Gemini)"},
    }


def _sync_runtime_env(c: Any) -> None:
    """Apply updated .env credentials/provider without requiring server restart."""
    if not c.settings.reload_env_if_modified():
        return
    c.brain.set_provider_default_model("openrouter", c.settings.openrouter_model)
    c.brain.set_provider_default_model("gemini", c.settings.gemini_model)

    cur = c.brain.active_provider_name
    if cur == "openrouter" and not c.settings.has_configured_api_key() and c.settings.has_configured_gemini_key():
        prov, model_id = c.brain.set_provider("gemini", model=c.settings.gemini_model)
        c.hub.update_state(active_provider=prov, active_model=model_id, clear_error=True, detail="Ready")
    elif cur == "gemini" and not c.settings.has_configured_gemini_key() and c.settings.has_configured_api_key():
        prov, model_id = c.brain.set_provider("openrouter", model=c.settings.openrouter_model)
        c.hub.update_state(active_provider=prov, active_model=model_id, clear_error=True, detail="Ready")
    elif cur == "gemini" and c.settings.has_configured_gemini_key():
        model_id = c.brain.set_active_model(c.settings.gemini_model)
        c.hub.update_state(active_model=model_id, clear_error=True, detail="Ready")


@router.get("/api/health")
async def health(request: Request) -> dict[str, Any]:
    c = _container(request)
    _sync_runtime_env(c)
    statuses = _provider_statuses(c.settings)
    active_prov = c.brain.active_provider_name
    active_status = statuses.get(active_prov, {"configured": False, "status": "Unknown"})
    return {
        "status": "ok",
        "env": c.settings.app_env,
        "provider": active_prov,
        "active_provider": active_prov,
        "active_model": c.brain.active_model,
        "api_key_configured": active_status["configured"],
        "api_key_status": active_status["status"],
        "providers": statuses,
        "state": c.hub.snapshot.model_dump(),
    }


@router.get("/api/system/info")
async def system_info(request: Request) -> dict[str, Any]:
    c = _container(request)
    info = await asyncio.to_thread(collect_system_info)
    info["voice_models"] = c.voice.refresh_model_readiness()
    info["piper_local_voices"] = c.voice.tts.available_local_voices()
    return info


@router.get("/api/ai/models")
async def list_ai_models(
    request: Request,
    provider: str | None = Query(default=None, max_length=32),
    refresh: bool = False,
    free_only: bool = False,
    search: str = Query(default="", max_length=100),
) -> dict[str, Any]:
    c = _container(request)
    _sync_runtime_env(c)
    try:
        target_provider = c.brain.get_provider(provider)
        models = await target_provider.list_models(force_refresh=refresh)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AIProviderError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.user_message) from exc

    q = search.strip().lower()
    filtered = [
        asdict(m)
        for m in models
        if (not free_only or m.is_free) and (not q or q in m.id.lower() or q in m.name.lower())
    ]
    return {
        "provider": target_provider.name,
        "active_model": c.brain.active_model,
        "total": len(filtered),
        "models": filtered,
    }


@router.post("/api/ai/provider")
async def select_ai_provider(request: Request, body: ProviderSelectRequest) -> dict[str, Any]:
    c = _container(request)
    try:
        active_provider, active_model = c.brain.set_provider(body.provider, model=body.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    c.hub.update_state(
        active_provider=active_provider,
        active_model=active_model,
        clear_error=True,
    )
    await c.db.save_settings_map(
        {
            "active_provider": active_provider,
            "active_model": active_model,
            f"model_{active_provider}": active_model,
        }
    )
    await c.db.write_audit(
        event_type="provider_switch",
        actor="user",
        detail=f"AI provider switched to {active_provider} ({active_model})",
    )
    return {"active_provider": active_provider, "active_model": active_model}


@router.post("/api/ai/model")
async def select_ai_model(request: Request, body: ModelSelectRequest) -> dict[str, Any]:
    c = _container(request)
    model_id = c.brain.set_active_model(body.model.strip())
    prov = c.brain.active_provider_name
    c.hub.update_state(active_model=model_id)
    await c.db.save_settings_map(
        {"active_model": model_id, f"model_{prov}": model_id}
    )
    await c.db.write_audit(
        event_type="model_switch",
        actor="user",
        detail=f"Active model switched to {model_id} on {prov}",
    )
    return {"active_provider": prov, "active_model": model_id}


@router.post("/api/ai/test-connection")
async def test_ai_connection(
    request: Request,
    provider: str | None = Query(default=None, max_length=32),
    model: str | None = Query(default=None, max_length=160),
) -> dict[str, Any]:
    c = _container(request)
    _sync_runtime_env(c)
    try:
        target_provider = c.brain.get_provider(provider)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    target_model = model.strip() if model else (
        c.brain.active_model
        if target_provider.name == c.brain.active_provider_name
        else None
    )
    result = await target_provider.test_connection(model=target_model)
    await c.db.write_audit(
        event_type="ai_connection_test",
        actor="user",
        detail=result.message,
        status="ok" if result.ok else "error",
    )
    if result.ok:
        c.hub.update_state(clear_error=True)
    return asdict(result)


@router.get("/api/chat/history")
async def get_chat_history(
    request: Request,
    session_id: str = Query(default="default", max_length=64),
    limit: int = Query(default=40, ge=1, le=200),
) -> dict[str, Any]:
    c = _container(request)
    messages = await c.db.get_recent_messages(session_id=session_id, limit=limit)
    return {"session_id": session_id, "messages": messages}


@router.delete("/api/chat/history")
async def clear_chat_history(
    request: Request,
    session_id: str = Query(default="default", max_length=64),
) -> dict[str, Any]:
    c = _container(request)
    deleted = await c.db.clear_messages(session_id=session_id)
    c.hub.emit_threadsafe("chat_cleared", {"session_id": session_id})
    return {"deleted": deleted}


@router.post("/api/chat")
async def send_chat(request: Request, body: ChatRequest) -> dict[str, Any]:
    c = _container(request)
    _sync_runtime_env(c)
    user_msg = await c.db.add_message(
        session_id=body.session_id,
        role="user",
        content=body.message.strip(),
        language=body.language,
        source="text",
    )
    c.hub.emit_threadsafe("chat_message", user_msg)

    try:
        assistant_msg = await c.voice.generate_and_speak_reply(
            user_text=body.message.strip(),
            session_id=body.session_id,
            language_hint=body.language,
            speak=body.speak,
        )
    except AIProviderError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.user_message) from exc

    return {"user": user_msg, "assistant": assistant_msg}


@router.get("/api/voice/status")
async def voice_status(request: Request) -> dict[str, Any]:
    c = _container(request)
    return {
        "readiness": c.voice.refresh_model_readiness(),
        "preferences": c.voice.get_preferences(),
        "piper_local_voices": c.voice.tts.available_local_voices(),
        "state": c.hub.snapshot.model_dump(),
    }


@router.post("/api/voice/wakeword/start")
async def start_wakeword(request: Request) -> dict[str, Any]:
    c = _container(request)
    try:
        c.voice.start_wakeword()
    except Exception as exc:
        c.hub.update_state(state=AssistantState.ERROR, detail="Wake-word start failed", error=str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"wakeword_active": True}


@router.post("/api/voice/wakeword/stop")
async def stop_wakeword(request: Request) -> dict[str, Any]:
    c = _container(request)
    c.voice.stop_wakeword()
    return {"wakeword_active": False}


@router.post("/api/voice/listen")
async def listen_once(request: Request) -> dict[str, Any]:
    c = _container(request)
    c.voice.trigger_manual_listen()
    return {"listening_triggered": True}


@router.post("/api/voice/stop-speaking")
async def stop_speaking(request: Request) -> dict[str, Any]:
    c = _container(request)
    c.voice.stop_speaking()
    return {"stopped": True}


@router.post("/api/voice/speak")
async def speak_text(request: Request, body: SpeakRequest) -> dict[str, Any]:
    c = _container(request)
    asyncio.create_task(c.voice.speak_async(body.text, language_hint=body.language))
    return {"speaking": True}


@router.post("/api/voice/download-models")
async def download_voice_models(request: Request) -> dict[str, Any]:
    c = _container(request)

    def _download() -> dict[str, bool]:
        openwakeword.utils.download_models([c.settings.wakeword_model])
        piper_dir = c.settings.models_dir / "piper"
        piper_dir.mkdir(parents=True, exist_ok=True)
        for voice_name in (c.voice.tts.voice_en, c.voice.tts.voice_hi):
            if voice_name:
                piper.download_voices.download_voice(voice_name, piper_dir)
        c.voice.stt.ensure_loaded()
        return c.voice.refresh_model_readiness()

    c.hub.update_state(state=AssistantState.PROCESSING, detail="Downloading/verifying voice models...")
    try:
        readiness = await asyncio.to_thread(_download)
        c.hub.update_state(state=AssistantState.IDLE, detail="Voice models ready", clear_error=True)
        return {"ok": True, "readiness": readiness}
    except Exception as exc:
        c.hub.update_state(state=AssistantState.ERROR, detail="Model download failed", error=str(exc))
        raise HTTPException(status_code=500, detail=f"Model download error: {exc}") from exc


@router.get("/api/tasks")
async def list_tasks(request: Request) -> dict[str, Any]:
    c = _container(request)
    return {"tasks": await c.db.list_tasks()}


@router.post("/api/tasks")
async def create_task(request: Request, body: TaskCreateRequest) -> dict[str, Any]:
    c = _container(request)
    task = await c.db.create_task(
        title=body.title,
        notes=body.notes,
        priority=body.priority,
        due_at=body.due_at,
    )
    return {"task": task}


@router.patch("/api/tasks/{task_id}")
async def update_task(request: Request, task_id: str, body: TaskUpdateRequest) -> dict[str, Any]:
    c = _container(request)
    task = await c.db.update_task(
        task_id,
        title=body.title,
        notes=body.notes,
        status=body.status,
        priority=body.priority,
        due_at=body.due_at,
    )
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"task": task}


@router.delete("/api/tasks/{task_id}")
async def delete_task(request: Request, task_id: str) -> dict[str, Any]:
    c = _container(request)
    deleted = await c.db.delete_task(task_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"deleted": True}


@router.get("/api/settings")
async def get_settings_endpoint(request: Request) -> dict[str, Any]:
    c = _container(request)
    _sync_runtime_env(c)
    statuses = _provider_statuses(c.settings)
    active_prov = c.brain.active_provider_name
    active_status = statuses.get(active_prov, {"configured": False, "status": "Unknown"})
    return {
        "active_provider": active_prov,
        "api_key_configured": active_status["configured"],
        "api_key_status": active_status["status"],
        "providers": statuses,
        "openrouter_base_url": c.settings.openrouter_base_url,
        "active_model": c.brain.active_model,
        "piper_local_voices": c.voice.tts.available_local_voices(),
        **c.voice.get_preferences(),
    }


@router.patch("/api/settings")
async def update_settings_endpoint(request: Request, body: SettingsUpdateRequest) -> dict[str, Any]:
    c = _container(request)
    payload = body.model_dump(exclude_unset=True)
    if "active_provider" in payload and payload["active_provider"]:
        prov, model_id = c.brain.set_provider(
            payload["active_provider"],
            model=payload.get("active_model"),
        )
        c.hub.update_state(active_provider=prov, active_model=model_id, clear_error=True)
        payload["active_model"] = model_id
        payload[f"model_{prov}"] = model_id
    elif "active_model" in payload and payload["active_model"]:
        model_id = c.brain.set_active_model(payload["active_model"])
        c.hub.update_state(active_model=model_id)
        payload[f"model_{c.brain.active_provider_name}"] = model_id

    if "input_device" in payload and payload["input_device"] == -1:
        payload["input_device"] = None
    if "output_device" in payload and payload["output_device"] == -1:
        payload["output_device"] = None

    c.voice.apply_preferences(payload)
    await c.db.save_settings_map(payload)
    return await get_settings_endpoint(request)


@router.get("/api/audit")
async def get_audit_logs(
    request: Request,
    limit: int = Query(default=25, ge=1, le=100),
) -> dict[str, Any]:
    c = _container(request)
    return {"logs": await c.db.list_audit_logs(limit=limit)}


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    origin = ws.headers.get("origin")
    allowed_origins = getattr(ws.app.state, "jarvis_allowed_origins", frozenset())
    if origin and origin not in allowed_origins:
        await ws.close(code=1008, reason="Origin not allowed")
        return

    c = _container(ws)
    await c.hub.connect(ws)
    try:
        while True:
            msg = await ws.receive_json()
            action = str(msg.get("type", "")).strip()
            if action == "ping":
                await ws.send_json({"type": "pong", "payload": {}})
            elif action == "voice.listen":
                c.voice.trigger_manual_listen()
            elif action == "voice.stop_speaking":
                c.voice.stop_speaking()
            elif action == "voice.start_wakeword":
                try:
                    c.voice.start_wakeword()
                except Exception as exc:
                    c.hub.update_state(
                        state=AssistantState.ERROR,
                        detail="Wake-word start failed",
                        error=str(exc),
                    )
            elif action == "voice.stop_wakeword":
                c.voice.stop_wakeword()
    except WebSocketDisconnect:
        c.hub.disconnect(ws)
    except Exception as exc:
        logger.debug("WebSocket error: %s", exc)
        c.hub.disconnect(ws)
