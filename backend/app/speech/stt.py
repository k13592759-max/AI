"""Offline Speech-to-Text engine powered by faster-whisper (int8 CPU)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    text: str
    language: str
    language_probability: float
    duration_seconds: float


class FasterWhisperSTT:
    """Multilingual English + Hindi offline speech recognizer."""

    def __init__(
        self,
        *,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        download_root: Path,
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._download_root = download_root
        self._download_root.mkdir(parents=True, exist_ok=True)
        self._model: WhisperModel | None = None

    def is_model_downloaded(self) -> bool:
        target = f"faster-whisper-{self._model_size}"
        return any(
            target in p.name and p.is_dir()
            for p in self._download_root.iterdir()
        ) or any(self._download_root.glob("**/model.bin"))

    def ensure_loaded(self) -> WhisperModel:
        if self._model is None:
            local_only = self.is_model_downloaded()
            logger.info(
                "Loading faster-whisper model '%s' (%s/%s, local_only=%s)",
                self._model_size,
                self._device,
                self._compute_type,
                local_only,
            )
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
                download_root=str(self._download_root),
                local_files_only=local_only,
            )
        return self._model

    def transcribe_pcm(
        self,
        pcm_int16: np.ndarray,
        *,
        language: str = "auto",
    ) -> TranscriptionResult:
        """Transcribe 16 kHz mono int16 PCM audio directly without disk I/O."""
        if pcm_int16.size == 0:
            return TranscriptionResult(
                text="",
                language="en",
                language_probability=0.0,
                duration_seconds=0.0,
            )

        model = self.ensure_loaded()
        audio_f32 = np.asarray(pcm_int16, dtype=np.float32) / 32768.0
        lang_arg = None if language in ("", "auto") else language

        segments, info = model.transcribe(
            audio_f32,
            language=lang_arg,
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        text = re.sub(r"\s+", " ", text)
        return TranscriptionResult(
            text=text,
            language=getattr(info, "language", "en") or "en",
            language_probability=float(getattr(info, "language_probability", 0.0) or 0.0),
            duration_seconds=float(getattr(info, "duration", 0.0) or 0.0),
        )
