"""Shared configuration for the browser voice recovery agent."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.resolve()
DATA_FILE = BASE_DIR / "data.json"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:14b-instruct")
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "120"))
OLLAMA_OPTIONS = {
    "num_predict": int(os.getenv("OLLAMA_NUM_PREDICT", "56")),
    "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "1024")),
    "temperature": float(os.getenv("OLLAMA_TEMPERATURE", "0.35")),
    "top_p": float(os.getenv("OLLAMA_TOP_P", "0.9")),
}
AGENT_RESPONSE_LANGUAGE = os.getenv("AGENT_RESPONSE_LANGUAGE", "auto")

SARVAM_STT_URL = os.getenv("SARVAM_STT_URL", "https://api.sarvam.ai/speech-to-text")
SARVAM_STT_MODEL = os.getenv("SARVAM_STT_MODEL", "saarika:v2.5")
SARVAM_STT_LANGUAGE_CODE = os.getenv("SARVAM_STT_LANGUAGE_CODE", "unknown")
SARVAM_TIMEOUT = int(os.getenv("SARVAM_TIMEOUT", "30"))

VAD_SPEECH_RMS = float(os.getenv("VAD_SPEECH_RMS", "300"))
VAD_SILENCE_MS_TO_END = int(os.getenv("VAD_SILENCE_MS_TO_END", "900"))
VAD_MIN_UTTERANCE_MS = int(os.getenv("VAD_MIN_UTTERANCE_MS", "220"))
VAD_MAX_UTTERANCE_MS = int(os.getenv("VAD_MAX_UTTERANCE_MS", "15000"))
VAD_PRE_ROLL_MS = int(os.getenv("VAD_PRE_ROLL_MS", "400"))
VAD_BARGE_RMS = float(os.getenv("VAD_BARGE_RMS", "850"))
VAD_BARGE_PEAK_RMS = float(os.getenv("VAD_BARGE_PEAK_RMS", "1200"))
VAD_BARGE_SCORE_MS = int(os.getenv("VAD_BARGE_SCORE_MS", "1450"))

SARVAM_TTS_URL = os.getenv("SARVAM_TTS_URL", "https://api.sarvam.ai/text-to-speech/stream")
SARVAM_TTS_TIMEOUT = int(os.getenv("SARVAM_TTS_TIMEOUT", "30"))
TTS_MODEL = os.getenv("TTS_MODEL", "bulbul:v3")
TTS_SPEAKER = os.getenv("TTS_SPEAKER", "simran")
TTS_SAMPLE_RATE = int(os.getenv("TTS_SAMPLE_RATE", "22050"))
TTS_LANGUAGE = os.getenv("TTS_LANGUAGE", "en-IN")
TTS_ENABLED = os.getenv("TTS_ENABLED", "true").lower() in {"1", "true", "yes", "on"}

FAN_FILE = Path(os.getenv("FAN_FILE", str(BASE_DIR / "fan.mp3")))
HONK_FILE = Path(os.getenv("HONK_FILE", str(BASE_DIR / "honk.mp3")))
FAN_VOLUME = float(os.getenv("FAN_VOLUME", "0.08"))
HONK_VOLUME = float(os.getenv("HONK_VOLUME", "0.10"))

