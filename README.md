# Priya Voice Recovery Agent

FastAPI browser voice agent:

Browser mic -> WebSocket -> VAD/RMS gate -> Sarvam STT -> deterministic EMI policy -> LLM phrasing -> Sarvam TTS -> browser playback.

## Production Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Configure `.env` from `.env.example`.

Required:

```env
SARVAM_API_KEY=...
SARVAM_STT_MODE=transcribe
SAVE_DEBUG_AUDIO=false
DEBUG_AUDIO_LOGS=false
```

3. Start:

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

4. Health check:

```text
GET /health
```

5. Open:

```text
http://localhost:8000/
```

Use `?debug=1` in the browser URL only when debugging frontend audio.
