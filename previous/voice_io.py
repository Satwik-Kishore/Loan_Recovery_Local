"""Browser/WebSocket voice I/O compatibility exports."""

from stt import STT_ERROR_TOKEN, duration_secs_pcm16, pcm16_bytes_to_wav_bytes, rms_pcm16, sarvam_stt_from_pcm16
from tts import _resolve_audio_file, detect_tts_language, mix_background_into_wav, sarvam_tts_sentence_stream, sarvam_tts_wav

__all__ = [
    "STT_ERROR_TOKEN",
    "duration_secs_pcm16",
    "pcm16_bytes_to_wav_bytes",
    "rms_pcm16",
    "sarvam_stt_from_pcm16",
    "_resolve_audio_file",
    "detect_tts_language",
    "mix_background_into_wav",
    "sarvam_tts_sentence_stream",
    "sarvam_tts_wav",
]
