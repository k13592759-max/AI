# JARVIS — Phase 1 Launch & Verification Guide

## 1. Configure Your AI Provider Credentials (OpenRouter and/or Google AI Studio)

1. Open `C:\Users\krish\OneDrive\Desktop\jarvis\.env` in VS Code or Notepad.
2. Add either your **Google AI Studio** key (from `https://aistudio.google.com/apikey`), your rotated **OpenRouter** key, or both:
   ```dotenv
   # Set AI_PROVIDER to "gemini" or "openrouter" (you can also switch live in the HUD)
   AI_PROVIDER=gemini

   GEMINI_API_KEY=AIza...
   GEMINI_MODEL=gemini-4-hydrogen

   OPENROUTER_API_KEY=sk-or-v1-...
   OPENROUTER_MODEL=openai/gpt-4o-mini
   ```
   *(If you leave `AI_PROVIDER=openrouter` with only `GEMINI_API_KEY` filled in, JARVIS auto-selects Google AI Studio on startup. Never commit `.env`, paste keys into logs/screenshots, or put keys in `frontend/`.)*

---

## 2. Launch JARVIS on Windows 11

### Option A — Single-Command Launcher (PowerShell)
```powershell
cd C:\Users\krish\OneDrive\Desktop\jarvis
powershell -ExecutionPolicy Bypass -File .\scripts\start_jarvis.ps1
```

### Option B — Two Terminals (Recommended During Development)

**Terminal 1 (FastAPI Backend):**
```powershell
cd C:\Users\krish\OneDrive\Desktop\jarvis\backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 (React + Vite HUD Frontend):**
```powershell
cd C:\Users\krish\OneDrive\Desktop\jarvis\frontend
npm run dev
```

Open your browser to: **http://127.0.0.1:5173**

---

## 3. First Milestone Checklist ("Hey JARVIS, how are you?")

1. **Confirm HUD Link**: Top bar displays `LINK ONLINE` and state `IDLE`.
2. **Verify OpenRouter**: Click **Test API** (or open **Settings -> Test Connection**) to verify your rotated key and live model availability.
3. **Offline Voice Check**:
   - Click **Voice Check (English Piper)** or **Voice Check (Hindi Piper)** in Quick Actions to verify speaker playback.
   - Click **Arm Hey JARVIS**, wait for status `Listening for 'Hey JARVIS'`, and say: **"Hey JARVIS, how are you?"**
   - Or click **Listen Now** for immediate Push-to-Talk.
   - Click **Interrupt / Stop Audio** anytime while JARVIS is speaking to stop playback immediately.

---

## 4. Helpful Maintenance Commands

- **Verify / Re-download Offline Voice Models**:
  ```powershell
  cd C:\Users\krish\OneDrive\Desktop\jarvis
  .\backend\.venv\Scripts\python.exe .\scripts\download_models.py
  ```
- **Run Backend Tests**:
  ```powershell
  cd C:\Users\krish\OneDrive\Desktop\jarvis\backend
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- **Typecheck & Build Frontend**:
  ```powershell
  cd C:\Users\krish\OneDrive\Desktop\jarvis\frontend
  npm run build
  ```
