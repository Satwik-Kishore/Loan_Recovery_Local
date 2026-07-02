"""Sarvam TTS helpers for browser WAV output and optional local playback."""

from __future__ import annotations

import io
import os
import queue
import random
import re
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import requests

from config import (
    BASE_DIR,
    FAN_FILE,
    FAN_VOLUME,
    HONK_FILE,
    HONK_VOLUME,
    SARVAM_TTS_TIMEOUT,
    SARVAM_TTS_URL,
    TTS_ENABLED,
    TTS_LANGUAGE,
    TTS_MODEL,
    TTS_SAMPLE_RATE,
    TTS_SPEAKER,
)

try:
    import pyaudio
except ImportError:
    pyaudio = None

AUDIO_CHANNELS = 1
CHUNK_SIZE = 2048
_playback_lock = threading.Lock()
_warning_printed = False


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[₹]", "rupees ", text)
    text = re.sub(r"\bPTP\b", "promise to pay", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def pace_for(text: str) -> float:
    sensitive = ("sorry", "difficult", "hardship", "hospital", "medical", "struggling")
    return 0.92 if any(word in text.lower() for word in sensitive) else 1.0


def detect_tts_language(text: str) -> str:
    if any("\u0900" <= ch <= "\u097F" for ch in text):
        return "hi-IN"
    if any("\u0A80" <= ch <= "\u0AFF" for ch in text):
        return "gu-IN"
    if any("\u0B80" <= ch <= "\u0BFF" for ch in text):
        return "ta-IN"
    if any("\u0C00" <= ch <= "\u0C7F" for ch in text):
        return "te-IN"
    if any("\u0C80" <= ch <= "\u0CFF" for ch in text):
        return "kn-IN"
    if any("\u0D00" <= ch <= "\u0D7F" for ch in text):
        return "ml-IN"
    if any("\u0980" <= ch <= "\u09FF" for ch in text):
        return "bn-IN"
    if any("\u0A00" <= ch <= "\u0A7F" for ch in text):
        return "pa-IN"
    if any(w in text.lower() for w in ["aap", "nahi", "rupaye", "kar", "ji", "ptp"]):
        return "hi-IN"
    return "en-IN"


def _candidate_audio_paths(name_or_path: str | Path) -> list[Path]:
    p = Path(name_or_path)
    roots = [p.parent if p.is_absolute() else None, BASE_DIR, Path.cwd(), Path(__file__).parent]
    out: list[Path] = []
    seen: set[str] = set()
    if p.is_absolute():
        out.append(p)
    for root in roots:
        if root is None:
            continue
        cand = Path(root) / p.name
        key = str(cand)
        if key not in seen:
            seen.add(key)
            out.append(cand)
    return out


def _resolve_audio_file(name_or_path: str | Path) -> Optional[Path]:
    for cand in _candidate_audio_paths(name_or_path):
        if cand.exists():
            return cand
    return None


def _linear_gain_to_db(value: float, *, default_db: float) -> float:
    try:
        value = float(value)
    except Exception:
        return default_db
    if value <= 0:
        return -120.0
    return max(-32.0, min(-10.0, 20.0 * np.log10(value) - 3.0))


def _load_audio_segment(path: str | Path):
    try:
        from pydub import AudioSegment
    except Exception as e:
        print(f"[BG] pydub unavailable; background disabled: {e}")
        return None
    resolved = _resolve_audio_file(path)
    if resolved is None:
        return None
    try:
        return AudioSegment.from_file(str(resolved)).set_channels(1)
    except Exception as e:
        print(f"[BG] could not load {path}: {e}")
        return None


def _loop_segment(seg, duration_ms: int):
    if seg is None or duration_ms <= 0 or len(seg) == 0:
        return None
    return (seg * (int(duration_ms / len(seg)) + 2))[:duration_ms]


def mix_background_into_wav(wav_bytes: bytes, *, include_honk: bool = False) -> bytes:
    try:
        from pydub import AudioSegment
    except Exception:
        return wav_bytes
    try:
        bot = AudioSegment.from_file(io.BytesIO(wav_bytes), format="wav").set_channels(1)
    except Exception:
        return wav_bytes

    mixed = bot
    fan = _load_audio_segment(FAN_FILE)
    if fan is not None:
        fan = fan.set_frame_rate(bot.frame_rate).set_sample_width(bot.sample_width)
        fan_loop = _loop_segment(fan, len(bot))
        if fan_loop is not None:
            mixed = mixed.overlay(fan_loop.apply_gain(_linear_gain_to_db(FAN_VOLUME, default_db=-28.0)))

    if include_honk:
        candidates = [_resolve_audio_file(p) for p in (BASE_DIR / "honk.mp3", BASE_DIR / "honk2.mp3", BASE_DIR / "honk3.mp3", HONK_FILE)]
        candidates = [p for p in candidates if p is not None]
        if candidates:
            honk = _load_audio_segment(random.choice(candidates))
            if honk is not None:
                honk = honk.set_frame_rate(bot.frame_rate).set_sample_width(bot.sample_width)
                clip_ms = min(len(honk), random.randint(1500, 3500))
                if clip_ms > 250:
                    start_ms = random.randint(0, max(0, len(honk) - clip_ms))
                    clip = honk[start_ms:start_ms + clip_ms].fade_out(min(400, clip_ms // 3))
                    pos_ms = random.randint(250, max(250, max(250, len(bot) - clip_ms)))
                    mixed = mixed.overlay(clip.apply_gain(_linear_gain_to_db(HONK_VOLUME, default_db=-24.0)), position=pos_ms)

    out = io.BytesIO()
    mixed.export(out, format="wav")
    return out.getvalue()


def sarvam_tts_wav(
    text: str,
    *,
    language_code: Optional[str] = None,
    add_background: bool = False,
    include_honk: bool = False,
) -> bytes:
    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY missing")
    spoken_text = clean_for_speech(text)
    lang = language_code or detect_tts_language(spoken_text)
    headers = {"api-subscription-key": api_key, "Content-Type": "application/json"}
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
    with requests.post(SARVAM_TTS_URL, headers=headers, json=payload, stream=True, timeout=SARVAM_TTS_TIMEOUT) as resp:
        if resp.status_code != 200:
            raise RuntimeError(f"TTS API error {resp.status_code}: {resp.text[:300]}")
        audio = b"".join(c for c in resp.iter_content(chunk_size=4096) if c)
    print(f"[TTS] {int((time.perf_counter() - start) * 1000)}ms lang={lang} bytes={len(audio)}")
    return mix_background_into_wav(audio, include_honk=include_honk) if add_background else audio


def sarvam_tts_sentence_stream(text: str, *, language_code: Optional[str] = None) -> bytes:
    return sarvam_tts_wav(text, language_code=language_code, add_background=False, include_honk=False)


def _pcm_chunks(response):
    buffered = b""
    header_removed = False
    for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
        if not chunk:
            continue
        if header_removed:
            yield chunk
            continue
        buffered += chunk
        if not buffered.startswith(b"RIFF"):
            header_removed = True
            yield buffered
            buffered = b""
            continue
        data_index = buffered.find(b"data")
        if data_index >= 0 and len(buffered) >= data_index + 8:
            header_removed = True
            yield buffered[data_index + 8 :]
            buffered = b""


def tts_available() -> bool:
    return bool(TTS_ENABLED and os.getenv("SARVAM_API_KEY") and pyaudio is not None)


def _print_setup_warning_once() -> None:
    global _warning_printed
    if _warning_printed or not TTS_ENABLED:
        return
    _warning_printed = True
    if not os.getenv("SARVAM_API_KEY"):
        print("⚠ TTS disabled: set SARVAM_API_KEY in .env")
    elif pyaudio is None:
        print("⚠ TTS disabled: install PyAudio for local speaker playback")


def speak_text_live(text: str, lang: str | None = None) -> None:
    """Backwards-compatible local speaker playback used by older CLI code."""
    if not tts_available():
        _print_setup_warning_once()
        return

    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    language = lang or TTS_LANGUAGE
    spoken_text = clean_for_speech(text)
    payload = {
        "text": spoken_text,
        "target_language_code": language,
        "speaker": TTS_SPEAKER,
        "model": TTS_MODEL,
        "pace": pace_for(spoken_text),
        "speech_sample_rate": TTS_SAMPLE_RATE,
        "output_audio_codec": "wav",
        "enable_preprocessing": True,
    }
    headers = {"api-subscription-key": api_key, "Content-Type": "application/json"}
    audio_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=32)

    def producer() -> None:
        try:
            with requests.post(SARVAM_TTS_URL, headers=headers, json=payload, stream=True, timeout=(10, 30)) as response:
                response.raise_for_status()
                for pcm in _pcm_chunks(response):
                    audio_queue.put(pcm)
        except Exception as exc:
            print(f"⚠ Sarvam TTS error: {exc}")
        finally:
            audio_queue.put(None)

    with _playback_lock:
        audio = pyaudio.PyAudio()
        stream = audio.open(format=pyaudio.paInt16, channels=AUDIO_CHANNELS, rate=TTS_SAMPLE_RATE, output=True, frames_per_buffer=CHUNK_SIZE)
        threading.Thread(target=producer, daemon=True).start()
        try:
            while True:
                chunk = audio_queue.get(timeout=35)
                if chunk is None:
                    break
                stream.write(chunk)
        finally:
            stream.stop_stream()
            stream.close()
            audio.terminate()
