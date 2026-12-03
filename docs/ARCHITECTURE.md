# JARVIS — Technical Architecture

**Project:** JARVIS (Personal AI Operating Assistant)  
**Target Environment:** Windows 11 (Phase 1 primary) & Pop!_OS 24.04 (Linux-compatible design), Ryzen 7 7435HS, RTX 2050 4 GB VRAM, 16 GB RAM.

---

## 1. Design Principles

1. **Modular & Swappable Providers**: AI providers (`OpenRouter` now, `Ollama` later), Speech-to-Text (`faster-whisper`), Wake Word (`openWakeWord`), Text-to-Speech (`Piper`), and Memory (`SQLite` + future vector index) sit behind narrow Python interfaces.
2. **Resource-Disciplined for 4 GB VRAM / 16 GB RAM**:
   - Phase 1 runs `openWakeWord` (ONNX CPU), `faster-whisper` (`base` multilingual, `int8` CPU), and `Piper TTS` (ONNX CPU), keeping RTX 2050 VRAM completely free and backend RAM well below ~1 GB.
   - Lazy model loading + explicit unloading/cleanup on shutdown.
3. **Security First**:
   - Credentials live exclusively in `.env` (gitignored), loaded via `pydantic-settings` `SecretStr`.
   - API keys are never exposed in frontend code, REST responses, WebSocket frames, or logs.
   - Backend binds strictly to `127.0.0.1` by default with explicit localhost CORS allowlist.
   - Phase 2+ computer automation tools require explicit allowlisting, path sandboxing, and human confirmation for destructive/external actions.
4. **Honest State Machine**:
   - Backend owns the single authoritative assistant state: `idle | listening | processing | thinking | speaking | executing | offline | error`.
   - Every state transition and error is emitted in real time over `/ws`.

---

## 2. High-Level System Architecture

```mermaid
flowchart LR
    UI["React + Vite + Framer Motion HUD (127.0.0.1:5173)"]
    API["FastAPI REST + WebSocket Server (127.0.0.1:8000)"]
    SM["Assistant State Machine & Event Bus"]
    VOICE["Offline Voice Engine\n(sounddevice -> openWakeWord -> VAD -> faster-whisper -> Piper TTS)"]
    AI["AI Provider Layer\n(AIProvider ABC -> OpenRouterProvider + GeminiProvider / Future Ollama)"]
    DB["SQLite Persistence\n(conversations, messages, tasks, settings, audit_logs)"]
    SEC["Security & Validation\n(Secret redaction, CORS lock, input limits, Phase 2 permission gate)"]

    UI <-->|"REST + WebSocket (/ws)"| API
    API <--> SM
    SM <--> VOICE
    SM <--> AI
    API <--> DB
    SM --> SEC
    AI -->|"HTTPS (OpenAI SDK + httpx)"| OR["OpenRouter API (openrouter.ai/api/v1)"]
    AI -->|"HTTPS (google-genai SDK)"| GEM["Google AI Studio (Gemini API)"]
```

---

## 3. Voice Interaction Pipeline (Phase 1 — 100% Offline Audio)

```mermaid
sequenceDiagram
    participant Mic as Microphone (16kHz PCM)
    participant WW as openWakeWord (ONNX)
    participant STT as VAD + faster-whisper (int8 CPU)
    participant Brain as OpenRouter Provider
    participant TTS as Piper TTS (ONNX)
    participant Spk as Speakers

    Mic->>WW: 80ms (1280 samples) frames [state=idle]
    WW-->>STT: Trigger ("Hey JARVIS" score >= threshold) [state=listening]
    Mic->>STT: Capture utterance until trailing silence / max duration
    STT-->>Brain: Transcribed text + detected language (en/hi) [state=processing -> thinking]
    Brain-->>TTS: Streamed response text [state=speaking]
    TTS->>Spk: Chunked PCM audio playback (interruptible via Stop / barge-in)
    Spk-->>WW: Playback complete -> cooldown -> [state=idle]
```

### Bilingual Hindi + English Strategy
- **STT**: `faster-whisper` multilingual `base` (`language=None` auto-detect, or user-locked `en` / `hi` in Settings) handles English, Hindi, and natural Hinglish queries.
- **LLM Prompting**: System prompt instructs JARVIS to match the user's language naturally (English, Hindi, or natural Hinglish) concisely for spoken output while preserving technical accuracy.
- **TTS**: `Piper TTS` routes sentences containing Devanagari characters (or when forced to `hi` voice) to an offline `hi_IN` Piper model when installed, and English text to an `en_GB`/`en_US` Piper model, with configurable playback speed (`length_scale`).

---

## 4. Module Layout

| Package | Responsibility |
|---|---|
| `backend/app/core` | Settings (`pydantic-settings`), secret-safe logging, state machine, WebSocket connection manager |
| `backend/app/security` | Secret redaction helpers, path/command safety guards (Phase 2 seam), audit log writer |
| `backend/app/ai` | `AIProvider` interface, `OpenRouterProvider`, live model discovery, error taxonomy, prompt builder |
| `backend/app/speech` | `sounddevice` audio capture/playback, `openWakeWord` engine, VAD + `faster-whisper` STT, `Piper` TTS, orchestrator |
| `backend/app/database` | Async-safe SQLite manager (`data/jarvis.db`) for chat history, tasks, settings, and audit logs |
| `backend/app/memory` | Phase 1 short-term sliding context window; Phase 3 semantic retrieval interface seam |
| `backend/app/tools` & `automation` & `vision` & `integrations` | Modular Phase 2–6 extension interfaces |
| `backend/app/api` | REST endpoints (`/api/health`, `/api/chat`, `/api/ai/*`, `/api/voice/*`, `/api/tasks`, `/api/settings`, `/api/system/info`) + `/ws` |
| `frontend/src` | React + TypeScript HUD: central animated orb, voice controls, chat stream, model picker, tasks, system telemetry, settings |

---

## 5. Phased Roadmap Alignment

- **Phase 0 (Done)**: Hardware/software audit, compatibility matrix, project architecture.
- **Phase 1 (Current Target)**: FastAPI backend, secure OpenRouter integration + live model test, 100% offline wake word (`Hey JARVIS`) + `faster-whisper` + `Piper TTS`, React HUD connected over WebSocket, verified tests & launch guide.
- **Phase 2**: Allowlisted desktop automation (apps, URLs, scoped file search, user confirmation modal).
- **Phase 3**: Long-term semantic memory (SQLite + embeddings) with user inspection/edit/delete UI.
- **Phase 4**: Internet research, document ingestion, tool calling orchestration, Ollama local LLM fallback.
- **Phase 5**: Advanced HUD polish, audio spectrum visualizer, shortcut hotkeys.
- **Phase 6–7**: Android companion app, token-authenticated LAN/tunnel pairing, security & load audit.
