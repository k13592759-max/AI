"""Unit and integration tests for JARVIS Phase 1 backend."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import numpy as np
import openai
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from google.genai._gaos.errors import GenAiError

from app.ai.base import ChatCompletionResult, ChatMessage, ModelInfo
from app.ai.errors import (
    AIAuthError,
    AIConfigError,
    AICreditsError,
    AIModelError,
    AINetworkError,
    AIRateLimitError,
)
from app.ai.gemini_provider import GeminiProvider, _build_interaction_payload
from app.ai.openrouter_provider import OpenRouterProvider
from app.core.config import PROJECT_ROOT, Settings
from app.main import create_app
from app.security.redaction import is_placeholder_secret, redact_secrets
from app.speech.audio_io import (
    resample_pcm_int16,
    resolve_input_stream_params,
    resolve_output_stream_params,
)
from app.speech.stt import FasterWhisperSTT
from app.speech.tts import (
    EdgeNeuralTTSEngine,
    HybridTTSEngine,
    PiperTTSEngine,
    clean_text_for_speech,
    contains_devanagari,
)
from app.speech.wakeword import WakeWordEngine


def test_secret_redaction_and_placeholders() -> None:
    assert is_placeholder_secret("")
    assert is_placeholder_secret("YOUR_NEW_ROTATED_API_KEY")
    assert not is_placeholder_secret("sk-or-v1-realkey1234567890")

    secret = "sk-or-v1-abc123def456ghi789"
    gemini_secret = "AIzaSyTestExampleKey1234567890abcd"
    raw = f"Auth failed with Bearer {secret} and GEMINI_API_KEY={gemini_secret}"
    masked = redact_secrets(raw, extra_secrets=(secret, gemini_secret))
    assert secret not in masked
    assert gemini_secret not in masked
    assert "REDACTED" in masked


def test_openrouter_error_mapping() -> None:
    settings = Settings(openrouter_api_key="sk-or-v1-testsecret123456789")
    provider = OpenRouterProvider(settings)

    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp_401 = httpx.Response(401, request=req)
    resp_402 = httpx.Response(402, request=req)
    resp_429 = httpx.Response(429, request=req)
    resp_404 = httpx.Response(404, request=req)

    assert isinstance(
        provider._translate_exception(
            openai.AuthenticationError("bad key", response=resp_401, body=None),
            "openai/gpt-4o-mini",
        ),
        AIAuthError,
    )
    assert isinstance(
        provider._translate_exception(
            openai.APIStatusError("no credits", response=resp_402, body=None),
            "openai/gpt-4o-mini",
        ),
        AICreditsError,
    )
    assert isinstance(
        provider._translate_exception(
            openai.RateLimitError("slow down", response=resp_429, body=None),
            "openai/gpt-4o-mini",
        ),
        AIRateLimitError,
    )
    assert isinstance(
        provider._translate_exception(
            openai.NotFoundError("missing", response=resp_404, body=None),
            "bad/model",
        ),
        AIModelError,
    )
    assert isinstance(
        provider._translate_exception(
            openai.APITimeoutError(request=req),
            "openai/gpt-4o-mini",
        ),
        AINetworkError,
    )
    asyncio.run(provider.aclose())


@pytest.mark.asyncio
async def test_openrouter_missing_key_raises_config_error() -> None:
    settings = Settings(openrouter_api_key="YOUR_NEW_ROTATED_API_KEY")
    provider = OpenRouterProvider(settings)
    with pytest.raises(AIConfigError):
        await provider.chat([ChatMessage(role="user", content="hello")])
    result = await provider.test_connection()
    assert not result.ok
    assert "not configured" in result.message.lower()
    await provider.aclose()


def test_piper_offline_synthesis_en_and_hi() -> None:
    piper_dir = PROJECT_ROOT / "data" / "models" / "piper"
    tts = PiperTTSEngine(
        models_dir=piper_dir,
        voice_en="en_US-ryan-high",
        voice_hi="hi_IN-pratham-medium",
    )
    assert tts.is_voice_downloaded("en_US-ryan-high")
    assert tts.is_voice_downloaded("hi_IN-pratham-medium")

    assert contains_devanagari("नमस्ते जार्विस")
    assert not contains_devanagari("Hello JARVIS")
    assert clean_text_for_speech("**Hello** [world](https://example.com)") == "Hello world"

    pcm_en, sr_en = tts.synthesize_to_pcm("Systems online, sir.", speed=1.0, preferred_language="en")
    assert pcm_en.dtype == np.int16
    assert pcm_en.size > 4000
    assert sr_en >= 16000
    assert int(np.max(np.abs(pcm_en))) < 32700  # Anti-clipping headroom preserved

    pcm_hi, sr_hi = tts.synthesize_to_pcm("नमस्ते, मैं जार्विस हूँ।", speed=1.0, preferred_language="auto")
    assert pcm_hi.dtype == np.int16
    assert pcm_hi.size > 4000
    assert sr_hi >= 16000

    # HybridTTSEngine falls back cleanly to offline Piper if Edge fails
    edge = EdgeNeuralTTSEngine()
    edge.synthesize_to_pcm = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline"))  # type: ignore[method-assign]
    hybrid = HybridTTSEngine(piper=tts, edge=edge, mode="auto")
    fallback_pcm, fallback_sr = hybrid.synthesize_to_pcm("Fallback online.", preferred_language="en")
    assert fallback_pcm.size > 4000
    assert fallback_sr >= 16000


def test_openwakeword_onnx_silence() -> None:
    ww = WakeWordEngine(model_name="hey_jarvis", threshold=0.5)
    assert ww.is_model_downloaded()
    silence = np.zeros(WakeWordEngine.FRAME_SAMPLES, dtype=np.int16)
    triggered, score = ww.process_frame(silence)
    assert triggered is False
    assert 0.0 <= score <= 1.0


def test_faster_whisper_silence() -> None:
    stt = FasterWhisperSTT(
        model_size="base",
        device="cpu",
        compute_type="int8",
        download_root=PROJECT_ROOT / "data" / "models" / "whisper",
    )
    assert stt.is_model_downloaded()
    silence = np.zeros(16000, dtype=np.int16)
    res = stt.transcribe_pcm(silence, language="auto")
    assert res.text == ""


@pytest.mark.asyncio
async def test_openrouter_public_models_catalog_live() -> None:
    settings = Settings(openrouter_api_key="YOUR_NEW_ROTATED_API_KEY")
    provider = OpenRouterProvider(settings)
    models = await provider.list_models(force_refresh=True)
    assert len(models) > 50
    assert any(m.id == "openai/gpt-4o-mini" for m in models)
    await provider.aclose()


@pytest.mark.asyncio
async def test_gemini_provider_payload_errors_and_models() -> None:
    settings = Settings(
        openrouter_api_key="YOUR_NEW_ROTATED_API_KEY",
        gemini_api_key="YOUR_GOOGLE_AI_STUDIO_API_KEY",
        gemini_model="gemini-4-hydrogen",
    )
    provider = GeminiProvider(settings)

    # Missing key behavior
    with pytest.raises(AIConfigError):
        await provider.chat([ChatMessage(role="user", content="hello")])
    conn = await provider.test_connection()
    assert not conn.ok
    assert "gemini_api_key" in conn.message.lower()

    # Curated model catalog excludes deprecated models
    models = await provider.list_models()
    ids = [m.id for m in models]
    assert "gemini-4-hydrogen" in ids
    assert not any(m.startswith(("gemini-1.", "gemini-2.")) for m in ids)

    # Multi-turn payload conversion
    sys_inst, steps = _build_interaction_payload(
        [
            ChatMessage(role="system", content="You are JARVIS."),
            ChatMessage(role="user", content="Hi"),
            ChatMessage(role="assistant", content="Hello sir."),
            ChatMessage(role="user", content="Status?"),
        ]
    )
    assert sys_inst == "You are JARVIS."
    assert isinstance(steps, list) and len(steps) == 3
    assert steps[0]["type"] == "user_input"
    assert steps[1]["type"] == "model_output"

    # GenAiError status code mapping
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1/interactions")
    assert isinstance(
        provider._translate_exception(
            GenAiError("denied", httpx.Response(403, request=req)), "gemini-4-hydrogen"
        ),
        AIAuthError,
    )
    assert isinstance(
        provider._translate_exception(
            GenAiError("quota", httpx.Response(429, request=req)), "gemini-4-hydrogen"
        ),
        AIRateLimitError,
    )
    assert isinstance(
        provider._translate_exception(
            GenAiError("missing", httpx.Response(404, request=req)), "bad-model"
        ),
        AIModelError,
    )
    assert isinstance(
        provider._translate_exception(httpx.TimeoutException("timeout", request=req), "gemini-4-hydrogen"),
        AINetworkError,
    )
    await provider.aclose()


def test_fastapi_endpoints_tasks_settings_and_ws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Settings, "db_path", property(lambda self: tmp_path / "test_jarvis.db"))
    settings = Settings(
        app_env="test",
        ai_provider="openrouter",
        openrouter_api_key="YOUR_NEW_ROTATED_API_KEY",
        openrouter_model="openai/gpt-4o-mini",
        gemini_api_key="YOUR_GOOGLE_AI_STUDIO_API_KEY",
        gemini_model="gemini-4-hydrogen",
    )
    app = create_app(settings)

    with TestClient(app) as client:
        # Override DB path cleanly via container swap? Verify health & system info first
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["api_key_configured"] is False
        assert "YOUR_NEW_ROTATED_API_KEY" not in health.text

        # The published HUD is allowed to call the backend; unrelated browser origins are not.
        cors = client.options(
            "/api/health",
            headers={
                "Origin": "https://k13592759-max.github.io",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert cors.headers["access-control-allow-origin"] == "https://k13592759-max.github.io"

        sys_res = client.get("/api/system/info")
        assert sys_res.status_code == 200
        sys_data = sys_res.json()
        assert sys_data["ram_total_gb"] > 0
        assert sys_data["voice_models"]["wakeword_ready"] is True
        assert sys_data["voice_models"]["tts_ready"] is True

        # Task CRUD
        created = client.post("/api/tasks", json={"title": "Test Phase 1", "priority": "high"})
        assert created.status_code == 200
        task_id = created.json()["task"]["id"]

        patched = client.patch(f"/api/tasks/{task_id}", json={"status": "done"})
        assert patched.status_code == 200
        assert patched.json()["task"]["status"] == "done"

        deleted = client.delete(f"/api/tasks/{task_id}")
        assert deleted.status_code == 200

        # Settings update & non-secret persistence
        upd = client.patch("/api/settings", json={"tts_speed": 1.15, "stt_language": "en"})
        assert upd.status_code == 200
        assert upd.json()["tts_speed"] == 1.15
        assert upd.json()["stt_language"] == "en"

        # Multi-provider switch (OpenRouter <-> Google AI Studio)
        sw = client.post("/api/ai/provider", json={"provider": "gemini"})
        assert sw.status_code == 200
        assert sw.json()["active_provider"] == "gemini"
        assert sw.json()["active_model"] == "gemini-4-hydrogen"
        gem_models = client.get("/api/ai/models?provider=gemini")
        assert gem_models.status_code == 200
        assert any(m["id"] == "gemini-4-hydrogen" for m in gem_models.json()["models"])

        sw_back = client.post("/api/ai/provider", json={"provider": "openrouter"})
        assert sw_back.status_code == 200
        assert sw_back.json()["active_provider"] == "openrouter"
        assert sw_back.json()["active_model"] == "openai/gpt-4o-mini"

        # Chat endpoint with mocked stream_reply so we verify full orchestration
        async def _fake_stream(**kwargs):
            for tok in ("Good ", "evening, ", "sir."):
                yield tok

        app.state.jarvis.brain.stream_reply = _fake_stream  # type: ignore[method-assign]
        chat_res = client.post("/api/chat", json={"message": "Hey JARVIS, status?", "speak": False})
        assert chat_res.status_code == 200
        assert chat_res.json()["assistant"]["content"] == "Good evening, sir."

        # Clean up test chat message
        client.delete("/api/chat/history")

        # WebSocket initial state + ping/pong
        with client.websocket_connect("/ws") as ws:
            first = ws.receive_json()
            assert first["type"] == "state"
            ws.send_json({"type": "ping"})
            pong = ws.receive_json()
            assert pong["type"] == "pong"

        with client.websocket_connect(
            "/ws", headers={"origin": "https://k13592759-max.github.io"}
        ) as ws:
            assert ws.receive_json()["type"] == "state"

        with pytest.raises(WebSocketDisconnect) as rejected:
            with client.websocket_connect("/ws", headers={"origin": "https://attacker.example"}):
                pass
        assert rejected.value.code == 1008


def test_stale_openrouter_model_does_not_leak_into_gemini_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "stale_test.db"
    monkeypatch.setattr(Settings, "db_path", property(lambda self: db_file))

    from app.database.db import DatabaseManager

    async def _seed() -> None:
        db = DatabaseManager(db_file)
        await db.save_settings_map({"active_model": "google/gemma-4-26b-a4b-it:free"})

    asyncio.run(_seed())

    settings = Settings(
        app_env="test",
        ai_provider="gemini",
        openrouter_api_key="",
        gemini_api_key="AIzaSyTestFakeKeyForUnitTest1234567890",
        gemini_model="gemini-3.5-flash-lite",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["active_provider"] == "gemini"
        assert health["active_model"] == "gemini-3.5-flash-lite"
        assert health["state"]["active_model"] == "gemini-3.5-flash-lite"
        assert health["api_key_configured"] is True
        assert "AIzaSyTestFakeKeyForUnitTest1234567890" not in str(health)


def test_audio_resampling_and_device_negotiation() -> None:
    src = np.linspace(-10000, 10000, 2205, dtype=np.int16)  # 0.1s @ 22050 Hz
    dst = resample_pcm_int16(src, 22050, 48000)
    assert dst.dtype == np.int16
    assert abs(dst.size - 4800) <= 2

    dev_out, sr_out, ch_out = resolve_output_stream_params(999999, 22050)
    assert dev_out is None
    assert sr_out > 0
    assert ch_out in (1, 2)

    dev_in, sr_in = resolve_input_stream_params(999999, 16000)
    assert dev_in is None
    assert sr_in > 0
