"""
Sarvam STT wrapper compatible with FastAPI voice server.
Accepts WAV bytes and returns {"text": "..."}.
"""

import os
import time
import random
import requests
from dotenv import load_dotenv

load_dotenv()

SARVAM_STT_URL = os.getenv("SARVAM_STT_URL", "https://api.sarvam.ai/speech-to-text")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "").strip()

SARVAM_STT_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v3")
SARVAM_STT_MODE = os.getenv("SARVAM_STT_MODE", "transcribe")
SARVAM_STT_LANGUAGE = os.getenv("SARVAM_STT_LANGUAGE_CODE", "unknown")
SARVAM_TIMEOUT = int(os.getenv("SARVAM_TIMEOUT", "20"))

RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}

STT_ERROR_TOKEN = "__STT_ERROR__"


def transcribe_audio_file(wav_bytes: bytes) -> dict:
    """
    Compatible with your server:
    Input : WAV bytes (already PCM->WAV converted in server)
    Output: {"text": "..."}
    """

    if not wav_bytes or len(wav_bytes) < 1000:
        return {"text": ""}

    if not SARVAM_API_KEY:
        print("[STT] ❌ Missing SARVAM_API_KEY")
        return {"text": ""}

    files = {
        "file": ("audio.wav", wav_bytes, "audio/wav")
    }

    headers = {
        "api-subscription-key": SARVAM_API_KEY
    }

    lang = SARVAM_STT_LANGUAGE.strip() or "unknown"
    if lang.lower() in {"auto", "detect", "multilingual"}:
        lang = "unknown"

    mode = SARVAM_STT_MODE.strip().lower() or "transcribe"
    if mode == "translate":
        print("[STT] ⚠ SARVAM_STT_MODE=translate outputs English. Using transcribe instead.")
        mode = "transcribe"

    data = {
        "model": SARVAM_STT_MODEL,
        "language_code": lang,
        "mode": mode,
        "with_timestamps": "false"
    }

    start = time.perf_counter()

    for attempt in range(1, 4):
        try:
            resp = requests.post(
                SARVAM_STT_URL,
                headers=headers,
                files=files,
                data=data,
                timeout=SARVAM_TIMEOUT
            )

            if resp.status_code == 200:
                result = resp.json()
                text = (result.get("transcript") or "").strip()
                detected_language = result.get("language_code") or lang
                language_probability = result.get("language_probability")

                print(
                    f"[STT] {int((time.perf_counter() - start) * 1000)}ms "
                    f"model={SARVAM_STT_MODEL} mode={mode} "
                    f"lang={detected_language} prob={language_probability} text='{text}'"
                )

                return {
                    "text": text,
                    "language_code": detected_language,
                    "language_probability": language_probability,
                }

            print(f"[STT] HTTP {resp.status_code} attempt {attempt}: {resp.text[:200]}")

            if resp.status_code in RETRYABLE_HTTP:
                time.sleep(0.5 * attempt + random.uniform(0, 0.3))
                continue

            return {"text": ""}

        except requests.exceptions.Timeout:
            print(f"[STT] timeout attempt {attempt}")
            time.sleep(0.5 * attempt + random.uniform(0, 0.3))

        except Exception as e:
            print(f"[STT] error: {e}")
            return {"text": ""}

    return {"text": ""}
