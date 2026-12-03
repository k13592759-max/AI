"""Offline wake-word detection using openWakeWord ONNX runtime."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import openwakeword
from openwakeword.model import Model as OWWModel

logger = logging.getLogger(__name__)


class WakeWordNotReadyError(RuntimeError):
    """Raised when openWakeWord ONNX models have not been downloaded yet."""


class WakeWordEngine:
    """Detects 'Hey JARVIS' from 16 kHz mono 80 ms PCM frames."""

    FRAME_SAMPLES = 1280  # 80 ms @ 16 kHz

    def __init__(
        self,
        *,
        model_name: str = "hey_jarvis",
        threshold: float = 0.50,
        cooldown_seconds: float = 1.8,
    ) -> None:
        self._model_name = model_name
        self._threshold = threshold
        self._cooldown_seconds = cooldown_seconds
        self._model: OWWModel | None = None
        self._last_trigger_at: float = 0.0

    @property
    def threshold(self) -> float:
        return self._threshold

    def set_threshold(self, value: float) -> None:
        self._threshold = max(0.1, min(0.95, float(value)))

    def is_model_downloaded(self) -> bool:
        try:
            paths = openwakeword.get_pretrained_model_paths("onnx")
        except Exception:
            return False
        key = self._model_name.replace(" ", "_")
        return any(key in Path(p).name and Path(p).exists() for p in paths)

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.is_model_downloaded():
            raise WakeWordNotReadyError(
                f"Wake-word ONNX model '{self._model_name}' is not downloaded yet. "
                "Click 'Download Voice Models' or run scripts/download_models.py."
            )
        self._model = OWWModel(
            wakeword_models=[self._model_name],
            inference_framework="onnx",
        )
        logger.info("Loaded openWakeWord ONNX model '%s'", self._model_name)

    def reset(self) -> None:
        if self._model is not None:
            self._model.reset()

    def process_frame(self, pcm_int16: np.ndarray) -> tuple[bool, float]:
        """Evaluate one 1280-sample int16 frame. Returns (triggered, score)."""
        self.ensure_loaded()
        assert self._model is not None

        if pcm_int16.size != self.FRAME_SAMPLES:
            return False, 0.0

        scores = self._model.predict(pcm_int16)
        best_score = max((float(v) for v in scores.values()), default=0.0)
        now = time.monotonic()
        if best_score >= self._threshold and (now - self._last_trigger_at) >= self._cooldown_seconds:
            self._last_trigger_at = now
            self._model.reset()
            return True, best_score
        return False, best_score
