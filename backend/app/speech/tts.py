"""Text-to-Speech engines: Neural HD (Edge TTS) with clean Piper ONNX offline fallback."""

from __future__ import annotations

import asyncio
import io
import logging
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import av
import edge_tts
import numpy as np
from piper.config import SynthesisConfig
from piper.voice import PiperVoice

from app.speech.audio_io import InterruptibleAudioPlayer

logger = logging.getLogger(__name__)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")

TTSEngineMode = Literal["auto", "edge", "piper"]


class TTSModelNotReadyError(RuntimeError):
    """Raised when no TTS engine or voice model is ready."""


def contains_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text))


def clean_text_for_speech(text: str) -> str:
    """Strip markdown syntax and excess symbols so spoken output sounds natural."""
    cleaned = _CODE_BLOCK_RE.sub("Code snippet provided in chat.", text)
    cleaned = _MARKDOWN_LINK_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[`*_#>~|]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _speed_to_edge_rate(speed: float) -> str:
    clamped = max(0.6, min(1.6, float(speed)))
    pct = int(round((clamped - 1.0) * 100))
    return f"{pct:+d}%"


def _decode_mp3_to_pcm_int16(mp3_bytes: bytes, target_rate: int = 24000) -> tuple[np.ndarray, int]:
    """Decode compressed MP3 bytes to clean mono int16 PCM with headroom."""
    if not mp3_bytes:
        return np.zeros(0, dtype=np.int16), target_rate
    container = av.open(io.BytesIO(mp3_bytes))
    resampler = av.AudioResampler(format="s16", layout="mono", rate=target_rate)
    chunks: list[np.ndarray] = []
    for frame in container.decode(audio=0):
        for resampled in resampler.resample(frame):
            chunks.append(resampled.to_ndarray().reshape(-1))
    container.close()
    if not chunks:
        return np.zeros(0, dtype=np.int16), target_rate
    pcm = np.concatenate(chunks).astype(np.float32) * 0.88  # Anti-clipping headroom
    return np.clip(np.rint(pcm), -32768, 32767).astype(np.int16), target_rate


class EdgeNeuralTTSEngine:
    """Crisp Neural HD TTS via Microsoft Edge neural voices (online)."""

    def __init__(
        self,
        *,
        voice_en: str = "en-GB-RyanNeural",
        voice_hi: str = "hi-IN-MadhurNeural",
    ) -> None:
        self._voice_en = voice_en
        self._voice_hi = voice_hi

    @property
    def voice_en(self) -> str:
        return self._voice_en

    @property
    def voice_hi(self) -> str:
        return self._voice_hi

    def set_voices(self, *, voice_en: str | None = None, voice_hi: str | None = None) -> None:
        if voice_en:
            self._voice_en = voice_en.strip()
        if voice_hi:
            self._voice_hi = voice_hi.strip()

    def _select_voice(self, text: str, preferred_language: str) -> str:
        want_hi = preferred_language == "hi" or (
            preferred_language == "auto" and contains_devanagari(text)
        )
        return self._voice_hi if want_hi else self._voice_en

    async def synthesize_async(
        self,
        text: str,
        *,
        speed: float = 1.0,
        preferred_language: str = "auto",
    ) -> tuple[np.ndarray, int]:
        spoken = clean_text_for_speech(text)
        if not spoken:
            return np.zeros(0, dtype=np.int16), 24000
        voice = self._select_voice(spoken, preferred_language)
        rate = _speed_to_edge_rate(speed)
        comm = edge_tts.Communicate(spoken, voice=voice, rate=rate)
        buf = bytearray()
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                buf.extend(chunk["data"])
        return await asyncio.to_thread(_decode_mp3_to_pcm_int16, bytes(buf), 24000)

    def synthesize_to_pcm(
        self,
        text: str,
        *,
        speed: float = 1.0,
        preferred_language: str = "auto",
    ) -> tuple[np.ndarray, int]:
        return asyncio.run(
            asyncio.wait_for(
                self.synthesize_async(
                    text,
                    speed=speed,
                    preferred_language=preferred_language,
                ),
                timeout=12.0,
            )
        )


class PiperTTSEngine:
    """Offline Piper ONNX voice synthesizer with clean headroom and bilingual routing."""

    def __init__(
        self,
        *,
        models_dir: Path,
        voice_en: str = "en_US-ryan-high",
        voice_hi: str = "hi_IN-pratham-medium",
    ) -> None:
        self._models_dir = models_dir
        self._models_dir.mkdir(parents=True, exist_ok=True)
        self._voice_en = voice_en
        self._voice_hi = voice_hi
        self._loaded: dict[str, PiperVoice] = {}
        self._lock = threading.Lock()

    @property
    def voice_en(self) -> str:
        return self._voice_en

    @property
    def voice_hi(self) -> str:
        return self._voice_hi

    def set_voices(self, *, voice_en: str | None = None, voice_hi: str | None = None) -> None:
        if voice_en:
            self._voice_en = voice_en.strip()
        if voice_hi:
            self._voice_hi = voice_hi.strip()

    def _voice_files(self, voice_name: str) -> tuple[Path, Path]:
        onnx = self._models_dir / f"{voice_name}.onnx"
        cfg = self._models_dir / f"{voice_name}.onnx.json"
        return onnx, cfg

    def is_voice_downloaded(self, voice_name: str) -> bool:
        onnx, cfg = self._voice_files(voice_name)
        return onnx.exists() and onnx.stat().st_size > 0 and cfg.exists()

    def available_local_voices(self) -> list[str]:
        return sorted(
            p.stem
            for p in self._models_dir.glob("*.onnx")
            if (self._models_dir / f"{p.stem}.onnx.json").exists()
        )

    def _select_voice_name(self, text: str, preferred_language: str) -> str:
        want_hi = preferred_language == "hi" or (
            preferred_language == "auto" and contains_devanagari(text)
        )
        if want_hi and self.is_voice_downloaded(self._voice_hi):
            return self._voice_hi
        if self.is_voice_downloaded(self._voice_en):
            return self._voice_en
        local = self.available_local_voices()
        if local:
            return local[0]
        raise TTSModelNotReadyError(
            f"No Piper voice model found in {self._models_dir}. "
            "Run scripts/download_models.py or click 'Download Voice Models'."
        )

    def _get_voice(self, voice_name: str) -> PiperVoice:
        with self._lock:
            if voice_name not in self._loaded:
                onnx, cfg = self._voice_files(voice_name)
                if not onnx.exists() or not cfg.exists():
                    raise TTSModelNotReadyError(f"Piper voice '{voice_name}' files are missing.")
                logger.info("Loading offline Piper voice '%s'", voice_name)
                self._loaded[voice_name] = PiperVoice.load(onnx, config_path=cfg, use_cuda=False)
            return self._loaded[voice_name]

    def synthesize_to_pcm(
        self,
        text: str,
        *,
        speed: float = 1.0,
        preferred_language: str = "auto",
    ) -> tuple[np.ndarray, int]:
        """Synthesize text into a clean mono int16 PCM array with -2 dB headroom."""
        spoken = clean_text_for_speech(text)
        if not spoken:
            return np.zeros(0, dtype=np.int16), 22050

        voice_name = self._select_voice_name(spoken, preferred_language)
        voice = self._get_voice(voice_name)
        clamped_speed = max(0.6, min(1.6, float(speed)))
        syn_cfg = SynthesisConfig(
            length_scale=round(1.0 / clamped_speed, 3),
            noise_scale=0.50,
            noise_w_scale=0.65,
            normalize_audio=True,
            volume=0.78,
        )

        chunks: list[np.ndarray] = []
        sample_rate = voice.config.sample_rate
        pause = np.zeros(int(sample_rate * 0.08), dtype=np.float32)

        for idx, audio_chunk in enumerate(voice.synthesize(spoken, syn_config=syn_cfg)):
            if idx > 0:
                chunks.append(pause)
            chunks.append(np.asarray(audio_chunk.audio_float_array, dtype=np.float32))
            sample_rate = audio_chunk.sample_rate

        if not chunks:
            return np.zeros(0, dtype=np.int16), sample_rate
        merged = np.concatenate(chunks)
        pcm = np.clip(np.rint(merged * 32767.0), -32768, 32767).astype(np.int16)
        return pcm, sample_rate

    def speak(
        self,
        text: str,
        *,
        player: InterruptibleAudioPlayer,
        speed: float = 1.0,
        preferred_language: str = "auto",
        on_level: Callable[[float], None] | None = None,
    ) -> bool:
        """Synthesize and play text via speaker; returns False if interrupted."""
        pcm, sample_rate = self.synthesize_to_pcm(
            text,
            speed=speed,
            preferred_language=preferred_language,
        )
        return player.play_pcm_int16(pcm, sample_rate, on_level=on_level)


class HybridTTSEngine:
    """Routes speech to Neural HD (Edge TTS) with automatic offline Piper fallback."""

    def __init__(
        self,
        *,
        piper: PiperTTSEngine,
        edge: EdgeNeuralTTSEngine,
        mode: TTSEngineMode = "auto",
    ) -> None:
        self.piper = piper
        self.edge = edge
        self._mode: TTSEngineMode = mode

    @property
    def mode(self) -> TTSEngineMode:
        return self._mode

    def set_mode(self, mode: TTSEngineMode) -> None:
        if mode in ("auto", "edge", "piper"):
            self._mode = mode

    # Preserve Piper-compatible accessors for existing callers
    @property
    def voice_en(self) -> str:
        return self.piper.voice_en

    @property
    def voice_hi(self) -> str:
        return self.piper.voice_hi

    def set_voices(self, *, voice_en: str | None = None, voice_hi: str | None = None) -> None:
        self.piper.set_voices(voice_en=voice_en, voice_hi=voice_hi)

    def is_voice_downloaded(self, voice_name: str) -> bool:
        return self.piper.is_voice_downloaded(voice_name)

    def available_local_voices(self) -> list[str]:
        return self.piper.available_local_voices()

    def synthesize_to_pcm(
        self,
        text: str,
        *,
        speed: float = 1.0,
        preferred_language: str = "auto",
    ) -> tuple[np.ndarray, int]:
        if self._mode in ("auto", "edge"):
            try:
                pcm, sr = self.edge.synthesize_to_pcm(
                    text,
                    speed=speed,
                    preferred_language=preferred_language,
                )
                if pcm.size > 0:
                    return pcm, sr
            except Exception as exc:
                if self._mode == "edge":
                    raise TTSModelNotReadyError(f"Neural TTS failed: {exc}") from exc
                logger.warning("Neural Edge TTS unavailable (%s); falling back to Piper", exc)

        return self.piper.synthesize_to_pcm(
            text,
            speed=speed,
            preferred_language=preferred_language,
        )

    def speak(
        self,
        text: str,
        *,
        player: InterruptibleAudioPlayer,
        speed: float = 1.0,
        preferred_language: str = "auto",
        on_level: Callable[[float], None] | None = None,
    ) -> bool:
        pcm, sample_rate = self.synthesize_to_pcm(
            text,
            speed=speed,
            preferred_language=preferred_language,
        )
        return player.play_pcm_int16(pcm, sample_rate, on_level=on_level)
