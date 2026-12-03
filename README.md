# JARVIS — Personal AI Operating Assistant

Modular personal AI assistant built with **FastAPI**, **React + TypeScript + Vite + Framer Motion**, **OpenRouter**, and an **offline Python 3.13 voice stack** (`openWakeWord`, `faster-whisper`, `Piper TTS`).

## Current Phase: Phase 1 (Working Voice Assistant & HUD)

- **Backend**: FastAPI + WebSocket real-time state machine + SQLite session/task store
- **AI Brain**: Modular `AIProvider` interface with OpenRouter (`openai` SDK + `httpx`), live `/models` verification, streaming responses, and resilient error handling
- **Offline Voice**:
  - Wake Word: `openWakeWord` (`hey_jarvis`, ONNX)
  - STT: `faster-whisper` (`base` `int8` CPU, multilingual English + Hindi)
  - TTS: `Piper TTS` (offline ONNX English + Hindi routing, interruptible playback)
- **Frontend**: Futuristic dark HUD with animated state orb, voice controls, streaming chat, live model switcher, task tracker, real-time system telemetry, and voice settings

## Quick Docs

- [Environment Audit](docs/ENVIRONMENT_AUDIT.md)
- [Technical Architecture](docs/ARCHITECTURE.md)
- [Launch Guide](docs/LAUNCH_GUIDE.md) *(added once Phase 1 verification completes)*

## GitHub Pages

The Pages workflow builds the existing React HUD from `frontend/` and publishes it under `/jarvis-ai/`.
To connect the published HUD to a private backend, configure the repository Actions variable
`JARVIS_API_BASE_URL` with the HTTPS origin of the PC's Tailscale Serve endpoint. This hostname is
embedded in the public frontend bundle, so it must not contain credentials. Keep the FastAPI backend
bound to `127.0.0.1`, use Tailscale Serve (not Funnel), and restrict access with tailnet access rules.
Without this variable, the HUD still loads but backend features remain disconnected on GitHub Pages.

In **Settings → Pages → Build and deployment**, set **Source** to **GitHub Actions**.
