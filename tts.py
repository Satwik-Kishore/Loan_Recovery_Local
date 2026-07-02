"""Sarvam TTS helper for browser WAV playback."""

from __future__ import annotations

import os
import re
import time

import requests
from dotenv import load_dotenv

load_dotenv()

SARVAM_TTS_URL = os.getenv("SARVAM_TTS_URL", "https://api.sarvam.ai/text-to-speech/stream")
SARVAM_TTS_TIMEOUT = int(os.getenv("SARVAM_TTS_TIMEOUT", "30"))
TTS_MODEL = os.getenv("TTS_MODEL", "bulbul:v3")
TTS_SPEAKER = os.getenv("TTS_SPEAKER", "simran")
TTS_SAMPLE_RATE = int(os.getenv("TTS_SAMPLE_RATE", "22050"))
TTS_LANGUAGE = os.getenv("TTS_LANGUAGE", "en-IN")
TTS_ENABLED = os.getenv("TTS_ENABLED", "true").lower() in {"1", "true", "yes", "on"}


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[₹]", "rupees ", text)
    text = re.sub(r"\bPTP\b", "promise to pay", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def detect_tts_language(text: str) -> str:
    if any("\u0900" <= ch <= "\u097F" for ch in text):
        return "hi-IN"
    if any("\u0A80" <= ch <= "\u0AFF" for ch in text):
        return "gu-IN"
    if any("\u0980" <= ch <= "\u09FF" for ch in text):
        return "bn-IN"
    if any("\u0A00" <= ch <= "\u0A7F" for ch in text):
        return "pa-IN"
    if any(word in text.lower() for word in ["aap", "nahi", "rupaye", "kar", "ji"]):
        return "hi-IN"
    return TTS_LANGUAGE


def pace_for(text: str) -> float:
    sensitive = ("sorry", "difficult", "hardship", "hospital", "medical", "struggling")
    return 0.92 if any(word in text.lower() for word in sensitive) else 1.0


def sarvam_tts_wav(text: str, *, language_code: str | None = None) -> bytes:
    if not TTS_ENABLED:
        return b""

    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key:
        print("[TTS] SARVAM_API_KEY missing")
        return b""

    spoken_text = clean_for_speech(text)
    if not spoken_text:
        return b""

    lang = language_code or detect_tts_language(spoken_text)
    headers = {
        "api-subscription-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "text": spoken_text,
        "target_language_code": lang,
        "speaker": TTS_SPEAKER,
        "model": TTS_MODEL,
        "pace": pace_for(spoken_text),
        "speech_sample_rate": TTS_SAMPLE_RATE,
        "output_audio_codec": "wav",
        "enable_preprocessing": True,
    }

    start = time.perf_counter()
    with requests.post(
        SARVAM_TTS_URL,
        headers=headers,
        json=payload,
        stream=True,
        timeout=SARVAM_TTS_TIMEOUT,
    ) as resp:
        if resp.status_code != 200:
            print(f"[TTS] HTTP {resp.status_code}: {resp.text[:200]}")
            return b""
        audio = b"".join(chunk for chunk in resp.iter_content(chunk_size=4096) if chunk)

    print(f"[TTS] {int((time.perf_counter() - start) * 1000)}ms lang={lang} bytes={len(audio)}")
    return audio
