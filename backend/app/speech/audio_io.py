"""Audio device discovery, sample-rate negotiation, and interruptible I/O."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)


class AudioDeviceError(RuntimeError):
    """Raised when microphone or speaker hardware cannot be opened."""


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    index: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    is_default_input: bool
    is_default_output: bool


def list_audio_devices() -> list[AudioDeviceInfo]:
    """Enumerate available microphone and speaker devices safely."""
    try:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        default_in, default_out = sd.default.device
    except Exception as exc:
        logger.warning("Failed to query audio devices: %s", exc)
        return []

    result: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        host_idx = int(dev.get("hostapi", 0))
        host_name = (
            str(hostapis[host_idx].get("name", ""))
            if 0 <= host_idx < len(hostapis)
            else ""
        )
        # Prefer MME and Windows DirectSound / WASAPI over raw WDM-KS kernel entries for stability
        if "WDM-KS" in host_name:
            continue
        max_in = int(dev.get("max_input_channels", 0))
        max_out = int(dev.get("max_output_channels", 0))
        if max_in == 0 and max_out == 0:
            continue
        result.append(
            AudioDeviceInfo(
                index=idx,
                name=str(dev.get("name", f"Device {idx}")),
                hostapi=host_name,
                max_input_channels=max_in,
                max_output_channels=max_out,
                default_samplerate=float(dev.get("default_samplerate", 16000.0)),
                is_default_input=(idx == default_in),
                is_default_output=(idx == default_out),
            )
        )
    return result


def compute_rms_level(pcm_int16: np.ndarray) -> float:
    """Return normalized audio energy level in [0.0, 1.0]."""
    if pcm_int16.size == 0:
        return 0.0
    samples = pcm_int16.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    return min(1.0, rms * 4.5)


def resample_pcm_int16(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample mono int16 PCM cleanly using exact integer polyphase ratios."""
    arr = np.asarray(samples, dtype=np.int16).reshape(-1)
    if arr.size == 0 or src_rate == dst_rate or src_rate <= 0 or dst_rate <= 0:
        return arr
    divisor = math.gcd(src_rate, dst_rate)
    up = dst_rate // divisor
    down = src_rate // divisor
    resampled = resample_poly(arr.astype(np.float32), up, down)
    return np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)


def resolve_output_stream_params(
    device_index: int | None,
    preferred_rate: int,
) -> tuple[int | None, int, int]:
    """Find a supported (device_index, sample_rate, channels) for OutputStream."""
    candidates: list[int | None] = [device_index] if device_index is not None else [None]
    if device_index is not None:
        candidates.append(None)  # Fallback to OS default if selected device disappeared

    for dev in candidates:
        try:
            info = sd.query_devices(dev, kind="output")
            default_sr = int(round(float(info.get("default_samplerate", preferred_rate))))
        except Exception:
            continue

        rates = list(dict.fromkeys([preferred_rate, default_sr, 48000, 44100, 22050, 16000]))
        for sr in rates:
            for ch in (1, 2):
                try:
                    sd.check_output_settings(device=dev, channels=ch, samplerate=sr)
                    return dev, sr, ch
                except Exception:
                    continue

    raise AudioDeviceError("No compatible speaker output configuration found.")


def resolve_input_stream_params(
    device_index: int | None,
    preferred_rate: int = 16000,
) -> tuple[int | None, int]:
    """Find a supported (device_index, sample_rate) for mono InputStream."""
    candidates: list[int | None] = [device_index] if device_index is not None else [None]
    if device_index is not None:
        candidates.append(None)

    for dev in candidates:
        try:
            info = sd.query_devices(dev, kind="input")
            default_sr = int(round(float(info.get("default_samplerate", preferred_rate))))
        except Exception:
            continue

        rates = list(dict.fromkeys([preferred_rate, default_sr, 48000, 44100, 16000]))
        for sr in rates:
            try:
                sd.check_input_settings(device=dev, channels=1, samplerate=sr)
                return dev, sr
            except Exception:
                continue

    raise AudioDeviceError("No compatible microphone input configuration found.")


class CompatibleInputStream:
    """Context-managed mono int16 input stream that normalizes frames to 16 kHz."""

    TARGET_RATE = 16000
    TARGET_FRAME_SAMPLES = 1280  # 80 ms @ 16 kHz

    def __init__(self, device_index: int | None = None) -> None:
        self._device_index = device_index
        self._stream: sd.InputStream | None = None
        self._capture_rate: int = self.TARGET_RATE
        self._capture_blocksize: int = self.TARGET_FRAME_SAMPLES

    def __enter__(self) -> CompatibleInputStream:
        dev, sr = resolve_input_stream_params(self._device_index, self.TARGET_RATE)
        self._capture_rate = sr
        self._capture_blocksize = max(
            1,
            int(round(self.TARGET_FRAME_SAMPLES * sr / self.TARGET_RATE)),
        )
        self._stream = sd.InputStream(
            samplerate=sr,
            channels=1,
            dtype="int16",
            blocksize=self._capture_blocksize,
            device=dev,
        )
        self._stream.start()
        return self

    def read_frame(self) -> tuple[np.ndarray, bool]:
        assert self._stream is not None
        data, overflowed = self._stream.read(self._capture_blocksize)
        raw = data.reshape(-1).copy()
        if self._capture_rate == self.TARGET_RATE:
            return raw, bool(overflowed)
        normalized = resample_pcm_int16(raw, self._capture_rate, self.TARGET_RATE)
        if normalized.size > self.TARGET_FRAME_SAMPLES:
            normalized = normalized[: self.TARGET_FRAME_SAMPLES]
        elif normalized.size < self.TARGET_FRAME_SAMPLES:
            normalized = np.pad(normalized, (0, self.TARGET_FRAME_SAMPLES - normalized.size))
        return normalized, bool(overflowed)

    def __exit__(self, *args: object) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
            finally:
                self._stream.close()
                self._stream = None


class InterruptibleAudioPlayer:
    """Plays PCM audio chunks with auto-resampling and near-instant barge-in cancellation."""

    def __init__(self, device_index: int | None = None) -> None:
        self._device_index = device_index
        self._stop_event = threading.Event()
        self._play_lock = threading.Lock()
        self._is_playing = False

    def set_device(self, device_index: int | None) -> None:
        self._device_index = device_index

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    def stop(self) -> None:
        """Immediately halt active audio playback."""
        self._stop_event.set()

    def play_pcm_int16(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        on_level: Callable[[float], None] | None = None,
    ) -> bool:
        """Play mono int16 samples synchronously; returns False if interrupted."""
        if samples.size == 0:
            return True

        with self._play_lock:
            self._stop_event.clear()
            self._is_playing = True
            interrupted = False
            try:
                target_dev, target_sr, target_ch = resolve_output_stream_params(
                    self._device_index,
                    sample_rate,
                )
                mono = resample_pcm_int16(samples, sample_rate, target_sr)
                if target_ch == 2:
                    pcm = np.column_stack((mono, mono))
                else:
                    pcm = mono.reshape(-1, 1)

                chunk_frames = max(256, int(target_sr * 0.05))  # 50 ms responsiveness
                with sd.OutputStream(
                    samplerate=target_sr,
                    channels=target_ch,
                    dtype="int16",
                    device=target_dev,
                ) as stream:
                    for start in range(0, len(pcm), chunk_frames):
                        if self._stop_event.is_set():
                            interrupted = True
                            break
                        chunk = pcm[start : start + chunk_frames]
                        stream.write(chunk)
                        if on_level is not None:
                            on_level(compute_rms_level(chunk))
            except AudioDeviceError:
                raise
            except Exception as exc:
                raise AudioDeviceError(f"Speaker playback error: {exc}") from exc
            finally:
                self._is_playing = False
                if on_level is not None:
                    on_level(0.0)

        return not interrupted
