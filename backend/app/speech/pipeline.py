"""Real-time offline voice orchestrator: Wake Word -> VAD -> STT -> AI Brain -> Piper TTS."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from typing import Any

import numpy as np

from app.ai.brain import JarvisBrain
from app.ai.errors import AIProviderError
from app.core.config import Settings
from app.core.state import AssistantState, RealtimeHub
from app.database.db import DatabaseManager
from app.speech.audio_io import (
    AudioDeviceError,
    CompatibleInputStream,
    InterruptibleAudioPlayer,
    compute_rms_level,
)
from app.speech.stt import FasterWhisperSTT
from app.speech.tts import (
    EdgeNeuralTTSEngine,
    HybridTTSEngine,
    PiperTTSEngine,
    TTSModelNotReadyError,
)
from app.speech.wakeword import WakeWordEngine, WakeWordNotReadyError

logger = logging.getLogger(__name__)


class VoiceOrchestrator:
    """Coordinates microphone capture, wake word, Whisper STT, AI reply, and Piper TTS."""

    SAMPLE_RATE = 16000
    FRAME_SAMPLES = 1280  # 80 ms per frame

    def __init__(
        self,
        *,
        settings: Settings,
        hub: RealtimeHub,
        db: DatabaseManager,
        brain: JarvisBrain,
    ) -> None:
        self._settings = settings
        self._hub = hub
        self._db = db
        self._brain = brain

        self.player = InterruptibleAudioPlayer()
        self.wakeword = WakeWordEngine(
            model_name=settings.wakeword_model,
            threshold=settings.wakeword_threshold,
        )
        self.stt = FasterWhisperSTT(
            model_size=settings.stt_model_size,
            device=settings.stt_device,
            compute_type=settings.stt_compute_type,
            download_root=settings.models_dir / "whisper",
        )
        self.tts = HybridTTSEngine(
            piper=PiperTTSEngine(
                models_dir=settings.models_dir / "piper",
                voice_en=settings.tts_voice_en,
                voice_hi=settings.tts_voice_hi,
            ),
            edge=EdgeNeuralTTSEngine(
                voice_en=settings.neural_voice_en,
                voice_hi=settings.neural_voice_hi,
            ),
            mode=settings.tts_engine,
        )

        self._input_device: int | None = None
        self._stt_language: str = settings.stt_language
        self._tts_speed: float = settings.tts_speed
        self._speak_text_replies: bool = False
        self._barge_in_enabled: bool = False

        self._loop: asyncio.AbstractEventLoop | None = None
        self._wakeword_thread: threading.Thread | None = None
        self._stop_wakeword_event = threading.Event()
        self._manual_listen_event = threading.Event()
        self._cancel_listen_event = threading.Event()
        self._turn_lock = threading.Lock()
        self._oneshot_active = False

        self.refresh_model_readiness()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def refresh_model_readiness(self) -> dict[str, bool]:
        ww_ok = self.wakeword.is_model_downloaded()
        stt_ok = self.stt.is_model_downloaded()
        tts_ok = self.tts.is_voice_downloaded(self.tts.voice_en) or bool(
            self.tts.available_local_voices()
        )
        self._hub.update_state(
            wakeword_ready=ww_ok,
            stt_ready=stt_ok,
            tts_ready=tts_ok,
        )
        return {"wakeword_ready": ww_ok, "stt_ready": stt_ok, "tts_ready": tts_ok}

    def get_preferences(self) -> dict[str, Any]:
        return {
            "wakeword_active": self.is_wakeword_running,
            "wakeword_threshold": self.wakeword.threshold,
            "stt_language": self._stt_language,
            "tts_engine": self.tts.mode,
            "tts_voice_en": self.tts.voice_en,
            "tts_voice_hi": self.tts.voice_hi,
            "neural_voice_en": self.tts.edge.voice_en,
            "neural_voice_hi": self.tts.edge.voice_hi,
            "tts_speed": self._tts_speed,
            "speak_text_replies": self._speak_text_replies,
            "barge_in_enabled": self._barge_in_enabled,
            "input_device": self._input_device,
            "output_device": self.player._device_index,
        }

    def apply_preferences(self, prefs: dict[str, Any]) -> dict[str, Any]:
        if "wakeword_threshold" in prefs and prefs["wakeword_threshold"] is not None:
            self.wakeword.set_threshold(float(prefs["wakeword_threshold"]))
        if "stt_language" in prefs and prefs["stt_language"]:
            self._stt_language = str(prefs["stt_language"])
        if "tts_engine" in prefs and prefs["tts_engine"]:
            self.tts.set_mode(prefs["tts_engine"])
        if "tts_voice_en" in prefs or "tts_voice_hi" in prefs:
            self.tts.set_voices(
                voice_en=prefs.get("tts_voice_en"),
                voice_hi=prefs.get("tts_voice_hi"),
            )
        if "neural_voice_en" in prefs or "neural_voice_hi" in prefs:
            self.tts.edge.set_voices(
                voice_en=prefs.get("neural_voice_en"),
                voice_hi=prefs.get("neural_voice_hi"),
            )
        if "tts_speed" in prefs and prefs["tts_speed"] is not None:
            self._tts_speed = max(0.6, min(1.6, float(prefs["tts_speed"])))
        if "speak_text_replies" in prefs and prefs["speak_text_replies"] is not None:
            self._speak_text_replies = bool(prefs["speak_text_replies"])
        if "barge_in_enabled" in prefs and prefs["barge_in_enabled"] is not None:
            self._barge_in_enabled = bool(prefs["barge_in_enabled"])
        if "input_device" in prefs:
            self._input_device = prefs["input_device"]
        if "output_device" in prefs:
            self.player.set_device(prefs["output_device"])
        self.refresh_model_readiness()
        return self.get_preferences()

    @property
    def is_wakeword_running(self) -> bool:
        return self._wakeword_thread is not None and self._wakeword_thread.is_alive()

    def start_wakeword(self) -> None:
        if self.is_wakeword_running:
            return
        self.wakeword.ensure_loaded()
        self._stop_wakeword_event.clear()
        self._wakeword_thread = threading.Thread(
            target=self._wakeword_worker,
            name="jarvis-wakeword-loop",
            daemon=True,
        )
        self._wakeword_thread.start()
        self._hub.update_state(
            state=AssistantState.IDLE,
            detail="Listening for 'Hey JARVIS'",
            clear_error=True,
            wakeword_active=True,
        )

    def stop_wakeword(self) -> None:
        self._stop_wakeword_event.set()
        self._cancel_listen_event.set()
        if self._wakeword_thread and self._wakeword_thread.is_alive():
            self._wakeword_thread.join(timeout=2.0)
        self._wakeword_thread = None
        self._hub.update_state(
            wakeword_active=False,
            audio_level=0.0,
            state=AssistantState.IDLE,
            detail="Standby",
        )

    def trigger_manual_listen(self) -> None:
        """Start one voice turn immediately (interrupting speech if active)."""
        self.stop_speaking()
        self._cancel_listen_event.clear()
        if self.is_wakeword_running:
            self._manual_listen_event.set()
            return
        if self._oneshot_active:
            return
        threading.Thread(
            target=self._oneshot_listen_worker,
            name="jarvis-oneshot-listen",
            daemon=True,
        ).start()

    def stop_speaking(self) -> None:
        """Stop TTS playback immediately."""
        self.player.stop()
        self._cancel_listen_event.set()
        if self._hub.snapshot.state == AssistantState.SPEAKING:
            self._hub.update_state(
                state=AssistantState.IDLE,
                detail="Interrupted",
                audio_level=0.0,
            )

    def _wakeword_worker(self) -> None:
        logger.info("Starting wake-word microphone loop")
        pre_roll: deque[np.ndarray] = deque(maxlen=6)  # ~480 ms pre-wake context
        try:
            with CompatibleInputStream(device_index=self._input_device) as stream:
                while not self._stop_wakeword_event.is_set():
                    if self._manual_listen_event.is_set():
                        self._manual_listen_event.clear()
                        self._capture_and_process_from_stream(stream, pre_roll=list(pre_roll))
                        pre_roll.clear()
                        self.wakeword.reset()
                        continue

                    frame, overflowed = stream.read_frame()
                    if overflowed:
                        logger.debug("Audio input overflow while idling")

                    # Avoid self-triggering wake word from speaker output during TTS playback
                    if self.player.is_playing:
                        if self._barge_in_enabled and compute_rms_level(frame) > 0.42:
                            logger.info("Barge-in energy detected; interrupting playback")
                            self.player.stop()
                            self._capture_and_process_from_stream(stream, pre_roll=[frame])
                            pre_roll.clear()
                            self.wakeword.reset()
                        continue

                    pre_roll.append(frame)
                    self._hub.emit_audio_level(compute_rms_level(frame))
                    triggered, score = self.wakeword.process_frame(frame)
                    if triggered:
                        logger.info("Wake word triggered (score=%.3f)", score)
                        self._hub.emit_threadsafe("wakeword_detected", {"score": round(score, 3)})
                        self._capture_and_process_from_stream(stream, pre_roll=list(pre_roll))
                        pre_roll.clear()
                        self.wakeword.reset()
        except WakeWordNotReadyError as exc:
            logger.warning("Wake-word model missing: %s", exc)
            self._hub.update_state(
                state=AssistantState.ERROR,
                detail="Wake-word model missing",
                error=str(exc),
                wakeword_active=False,
            )
        except Exception as exc:
            logger.exception("Microphone stream failure in wake-word loop")
            self._hub.update_state(
                state=AssistantState.ERROR,
                detail="Microphone error",
                error=f"Microphone input error: {exc}",
                wakeword_active=False,
                audio_level=0.0,
            )

    def _oneshot_listen_worker(self) -> None:
        self._oneshot_active = True
        self._cancel_listen_event.clear()
        try:
            with CompatibleInputStream(device_index=self._input_device) as stream:
                self._capture_and_process_from_stream(stream, pre_roll=[])
        except Exception as exc:
            logger.exception("Push-to-talk microphone failure")
            self._hub.update_state(
                state=AssistantState.ERROR,
                detail="Microphone error",
                error=f"Microphone input error: {exc}",
                audio_level=0.0,
            )
        finally:
            self._oneshot_active = False

    def _capture_and_process_from_stream(
        self,
        stream: CompatibleInputStream,
        *,
        pre_roll: list[np.ndarray],
    ) -> None:
        if not self._turn_lock.acquire(blocking=False):
            return
        try:
            self._cancel_listen_event.clear()
            self._hub.update_state(
                state=AssistantState.LISTENING,
                detail="Listening...",
                clear_error=True,
            )
            pcm = self._record_utterance(stream, pre_roll=pre_roll)
            if pcm.size == 0 or self._cancel_listen_event.is_set():
                self._hub.update_state(
                    state=AssistantState.IDLE,
                    detail="Standby" if not self.is_wakeword_running else "Listening for 'Hey JARVIS'",
                    audio_level=0.0,
                )
                return

            self._hub.update_state(
                state=AssistantState.PROCESSING,
                detail="Transcribing speech...",
                audio_level=0.0,
            )
            transcript = self.stt.transcribe_pcm(pcm, language=self._stt_language)
            self.refresh_model_readiness()

            if not transcript.text:
                self._hub.update_state(
                    state=AssistantState.IDLE,
                    detail="No speech detected",
                    audio_level=0.0,
                )
                return

            if self._loop and not self._loop.is_closed():
                fut = asyncio.run_coroutine_threadsafe(
                    self._handle_transcribed_turn(transcript.text, transcript.language),
                    self._loop,
                )
                fut.result(timeout=90)
        except Exception as exc:
            logger.exception("Voice turn failed")
            self._hub.update_state(
                state=AssistantState.ERROR,
                detail="Voice pipeline error",
                error=str(exc),
                audio_level=0.0,
            )
        finally:
            self._turn_lock.release()

    def _record_utterance(
        self,
        stream: CompatibleInputStream,
        *,
        pre_roll: list[np.ndarray],
        max_wait_speech_sec: float = 4.5,
        silence_stop_sec: float = 1.15,
        max_utterance_sec: float = 15.0,
    ) -> np.ndarray:
        """Record speech from open mic stream with adaptive energy endpointing."""
        frames: list[np.ndarray] = list(pre_roll)
        # Measure quick ambient baseline (~240ms) for adaptive threshold
        baseline_levels: list[float] = []
        speech_started = False
        start_time = time.monotonic()
        last_speech_time = start_time
        speech_threshold = 0.08

        while not self._stop_wakeword_event.is_set() and not self._cancel_listen_event.is_set():
            frame, _ = stream.read_frame()
            level = compute_rms_level(frame)
            self._hub.emit_audio_level(level)

            now = time.monotonic()
            if len(baseline_levels) < 3 and not speech_started:
                baseline_levels.append(level)
                speech_threshold = max(0.06, min(0.22, float(np.mean(baseline_levels)) * 2.2 + 0.035))

            frames.append(frame)
            if level >= speech_threshold:
                speech_started = True
                last_speech_time = now

            elapsed = now - start_time
            if not speech_started and elapsed >= max_wait_speech_sec:
                return np.zeros(0, dtype=np.int16)
            if speech_started and (now - last_speech_time) >= silence_stop_sec:
                break
            if elapsed >= max_utterance_sec:
                break

        return np.concatenate(frames) if frames else np.zeros(0, dtype=np.int16)

    async def _handle_transcribed_turn(self, user_text: str, detected_language: str) -> None:
        session_id = "default"
        user_msg = await self._db.add_message(
            session_id=session_id,
            role="user",
            content=user_text,
            language=detected_language,
            source="voice",
        )
        self._hub.emit_threadsafe("chat_message", user_msg)

        await self.generate_and_speak_reply(
            user_text=user_text,
            session_id=session_id,
            language_hint=self._stt_language if self._stt_language != "auto" else detected_language,
            speak=True,
            voice_mode=True,
        )

    async def generate_and_speak_reply(
        self,
        *,
        user_text: str,
        session_id: str = "default",
        language_hint: str = "auto",
        speak: bool | None = None,
        voice_mode: bool = False,
    ) -> dict[str, Any]:
        """Generate streamed AI reply, save to DB, and optionally speak cleanly."""
        should_speak = self._speak_text_replies if speak is None else speak
        history = await self._db.get_recent_messages(session_id=session_id, limit=16)
        # Exclude the most recent user message if already persisted just prior
        if history and history[-1]["role"] == "user" and history[-1]["content"] == user_text:
            history = history[:-1]

        self._hub.update_state(
            state=AssistantState.THINKING,
            detail=f"Thinking ({self._brain.active_model})...",
            clear_error=True,
        )

        chunks: list[str] = []
        stream_id = f"stream-{int(time.time() * 1000)}"
        try:
            async for delta in self._brain.stream_reply(
                user_text=user_text,
                history=history,
                language_hint=language_hint,
                voice_mode=voice_mode or should_speak,
            ):
                chunks.append(delta)
                self._hub.emit_threadsafe(
                    "chat_delta",
                    {"stream_id": stream_id, "delta": delta, "model": self._brain.active_model},
                )
        except AIProviderError as exc:
            self._hub.update_state(
                state=AssistantState.ERROR,
                detail="AI provider error",
                error=exc.user_message,
                audio_level=0.0,
            )
            raise

        full_text = "".join(chunks).strip()
        assistant_msg = await self._db.add_message(
            session_id=session_id,
            role="assistant",
            content=full_text,
            language=language_hint,
            model=self._brain.active_model,
            source="ai",
        )
        self._hub.emit_threadsafe("chat_message", assistant_msg)

        if should_speak and full_text:
            await self.speak_async(full_text, language_hint=language_hint)
        else:
            self._hub.update_state(
                state=AssistantState.IDLE,
                detail="Listening for 'Hey JARVIS'" if self.is_wakeword_running else "Ready",
                audio_level=0.0,
            )
        return assistant_msg

    async def speak_async(self, text: str, *, language_hint: str = "auto") -> None:
        """Speak text via offline Piper TTS without blocking the asyncio loop."""
        self._hub.update_state(
            state=AssistantState.SPEAKING,
            detail="Speaking...",
            clear_error=True,
        )
        try:
            await asyncio.to_thread(
                self.tts.speak,
                text,
                player=self.player,
                speed=self._tts_speed,
                preferred_language=language_hint,
                on_level=self._hub.emit_audio_level,
            )
            self.refresh_model_readiness()
            self._hub.update_state(
                state=AssistantState.IDLE,
                detail="Listening for 'Hey JARVIS'" if self.is_wakeword_running else "Ready",
                audio_level=0.0,
            )
        except (TTSModelNotReadyError, AudioDeviceError) as exc:
            logger.warning("TTS unavailable: %s", exc)
            self._hub.update_state(
                state=AssistantState.ERROR,
                detail="Audio output error",
                error=str(exc),
                audio_level=0.0,
            )
