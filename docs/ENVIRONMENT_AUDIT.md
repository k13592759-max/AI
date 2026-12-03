# JARVIS — Phase 0 Environment Audit & Stack Compatibility

**Audit Date:** 2026-12-02  
**Target Workspace:** `C:\Users\krish\OneDrive\Desktop\jarvis`  
**Existing Unrelated Workspace Left Untouched:** `C:\Users\krish\OneDrive\Desktop\AapliGo` (Expo / React Native / Supabase project)

---

## 1. Observed Hardware & OS

| Component | Observed Detail | Architectural Implication |
|---|---|---|
| **OS** | Windows 11 (`10.0.26300.0`, 64-bit AMD64) | Use Windows-compatible wheels (`win_amd64`), WASAPI/SDL audio capture & playback, and forward-slash/Pathlib normalization. |
| **CPU** | AMD64 Family 25 Model 68 Stepping 1 (Ryzen 7 7435HS), 16 logical cores | Strong multi-core CPU performance; ideal for `int8` CPU inference in `faster-whisper`, `openWakeWord`, and `Piper TTS`. |
| **GPU** | NVIDIA GeForce RTX 2050, 4096 MiB VRAM (~1443 MiB used at desktop idle, ~2.6 GB free), Driver 621.40, CUDA UMD 13.5 (`nvcc` not installed) | Reserve VRAM carefully; avoid loading heavy local LLMs + Whisper GPU simultaneously on 4 GB VRAM. Phase 1 speech runs cleanly on CPU `int8`/ONNX with near-zero VRAM impact. |
| **RAM** | 15.82 GB Total Physical Memory, 4.74 GB Available during audit | Keep total JARVIS backend footprint under ~700 MB–1.2 GB RAM (`faster-whisper` `base` `int8` ~250 MB, `openWakeWord` ONNX ~40 MB, `Piper` ONNX ~80 MB). |
| **Audio Input** | `Microphone Array (Realtek(R) Audio)` | Verified present via SDL2 audio enumeration. |
| **Audio Output** | `Speakers (Realtek(R) Audio)`, `FxSound Speakers (FxSound Audio Enhancer)` | Verified present via SDL2 audio enumeration. |

---

## 2. Observed Developer Toolchain

| Tool | Status | Path / Version | Notes |
|---|---|---|---|
| **Python** | Installed (Not on PATH) | `C:\Users\krish\AppData\Local\Programs\Python\Python313\python.exe` (`3.13.15`, 64-bit, SQLite `3.50.4`, OpenSSL `3.0.21`) | Bare `python` hits Microsoft Store `WindowsApps\python.exe` alias; `py -0p` reports no Pythons. Always use explicit interpreter / project `backend\.venv\Scripts\python.exe`. |
| **Node.js / npm** | Installed | `Node v24.21.0`, `npm 11.19.0` | Ready for React + TypeScript + Vite frontend. (`pnpm`/`bun` not installed). |
| **Git** | Installed | `git version 2.56.0.windows.1` | Ready for repository initialization and phase checkpoints. |
| **VS Code** | Installed | `C:\Program Files\Microsoft VS Code\bin\code.cmd` | Ready for Phase 2 app launch integration. |
| **C/C++ Compiler** | MinGW GCC only | `gcc.exe 13.2.0` (`C:\MinGW\bin`); MSVC Build Tools (`vswhere.exe`) not found | Avoid source builds requiring MSVC; select packages with pre-built `cp313-win_amd64` binary wheels (`sounddevice`, `ctranslate2`, `onnxruntime`, `piper-tts`). |
| **FFmpeg** | Not on PATH | Missing | PyAV (`av` wheel bundled with `faster-whisper`) provides in-process decoding; `sounddevice` + Python `wave` handles raw 16 kHz PCM capture/playback without requiring global `ffmpeg.exe`. |
| **Ollama** | Not installed | Missing (`C:\Users\krish\gemma4-ollama` folder exists) | Optional local LLM provider reserved for Phase 4+; OpenRouter is primary in Phase 1. |

---

## 3. Phase 1 Compatibility Decisions

1. **Isolated Python 3.13 Virtual Environment (`backend\.venv`)**: Eliminates PATH ambiguity with `WindowsApps\python.exe` and keeps `AapliGo` and global site-packages clean.
2. **OpenRouter via Official `openai` Python SDK + `httpx`**: Configured with `base_url=https://openrouter.ai/api/v1`, explicit timeouts, bounded retries, rate-limit/credit/auth error classification, and live `/models` verification.
3. **100% Offline Voice Pipeline (Phase 1)**:
   - **Wake Word**: `openwakeword` (`hey_jarvis`) running via `onnxruntime` on Windows (`inference_framework="onnx"`, avoiding Linux-only `tflite-runtime`).
   - **STT**: `faster-whisper` (`base` multilingual model for English + Hindi, `device="cpu"`, `compute_type="int8"`) + energy/Silero VAD endpointing.
   - **TTS**: `piper-tts` offline ONNX voice synthesis (English primary + Hindi voice model support) with interruptible audio playback (`sounddevice` / `pygame.mixer`).
   - **Audio I/O**: `sounddevice` (PortAudio wheel, NumPy `float32`/`int16` arrays, zero MSVC compilation needed).
4. **Frontend Stack**: React + TypeScript + Vite + Framer Motion + native WebSocket client connecting exclusively to `http://127.0.0.1:8000` / `ws://127.0.0.1:8000` by default.
