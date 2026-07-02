"""Sarvam speech-to-text helpers for browser PCM16 audio."""

from __future__ import annotations

import io
import os
import random
import time
import wave

import numpy as np
import requests

from config import SARVAM_STT_LANGUAGE_CODE, SARVAM_STT_MODEL, SARVAM_STT_URL, SARVAM_TIMEOUT

STT_ERROR_TOKEN = "__STT_ERROR__"
RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}


def pcm16_bytes_to_wav_bytes(pcm16: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


def rms_pcm16(pcm16: bytes) -> float:
    if len(pcm16) < 2:
        return 0.0
    arr = np.frombuffer(pcm16[: len(pcm16) - (len(pcm16) % 2)], dtype=np.int16)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr.astype(np.float32) ** 2)))


def duration_secs_pcm16(pcm16: bytes, sample_rate: int = 16000) -> float:
    return len(pcm16) / 2 / sample_rate


def sarvam_stt_from_pcm16(pcm16: bytes, sample_rate: int = 16000, *, language_code: str | None = None) -> str:
    if duration_secs_pcm16(pcm16, sample_rate) < 0.15:
        return ""

    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key:
        print("[STT] SARVAM_API_KEY missing")
        return STT_ERROR_TOKEN

    wav_bytes = pcm16_bytes_to_wav_bytes(pcm16, sample_rate)
    files = {"file": ("browser_audio.wav", wav_bytes, "audio/wav")}
    headers = {"api-subscription-key": api_key}
    lang = (language_code or SARVAM_STT_LANGUAGE_CODE or "unknown").strip()
    if lang.lower() in {"auto", "detect", "multilingual"}:
        lang = "unknown"
    data = {"model": SARVAM_STT_MODEL, "language_code": lang, "with_timestamps": "false"}

    start = time.perf_counter()
    for attempt in range(1, 4):
        try:
            resp = requests.post(SARVAM_STT_URL, headers=headers, files=files, data=data, timeout=SARVAM_TIMEOUT)
            if resp.status_code == 200:
                result = resp.json()
                text = (result.get("transcript") or "").strip()
                print(f"[STT] {int((time.perf_counter() - start) * 1000)}ms lang={result.get('language_code', lang)} text={text!r}")
                return text
            print(f"[STT] HTTP {resp.status_code} attempt {attempt}/3: {resp.text[:200]}")
            if resp.status_code in RETRYABLE_HTTP:
                time.sleep(0.5 * attempt + random.uniform(0, 0.3))
                continue
            return STT_ERROR_TOKEN
        except requests.exceptions.Timeout as e:
            print(f"[STT] timeout attempt {attempt}/3: {e}")
            time.sleep(0.5 * attempt + random.uniform(0, 0.3))
        except Exception as e:
            print(f"[STT] error: {e}")
            return STT_ERROR_TOKEN
    return STT_ERROR_TOKEN
