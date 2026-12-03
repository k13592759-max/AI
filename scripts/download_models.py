"""Idempotent CLI helper to download/verify JARVIS Phase 1 offline voice models."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import openwakeword.utils  # noqa: E402
import piper.download_voices  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

from app.core.config import get_settings  # noqa: E402


def main() -> None:
    settings = get_settings()
    piper_dir = settings.models_dir / "piper"
    whisper_dir = settings.models_dir / "whisper"
    piper_dir.mkdir(parents=True, exist_ok=True)
    whisper_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Checking openWakeWord model '{settings.wakeword_model}'...")
    openwakeword.utils.download_models([settings.wakeword_model])

    print(f"[2/3] Checking Piper offline voices ({settings.tts_voice_en}, {settings.tts_voice_hi})...")
    for voice in (settings.tts_voice_en, settings.tts_voice_hi):
        if voice:
            piper.download_voices.download_voice(voice, piper_dir)

    print(f"[3/3] Checking faster-whisper '{settings.stt_model_size}' ({settings.stt_compute_type})...")
    WhisperModel(
        settings.stt_model_size,
        device=settings.stt_device,
        compute_type=settings.stt_compute_type,
        download_root=str(whisper_dir),
    )
    print("All Phase 1 offline voice models are ready.")


if __name__ == "__main__":
    main()
