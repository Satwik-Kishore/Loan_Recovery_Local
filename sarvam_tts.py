"""Backward-compatible import shim for older CLI code."""

from tts import speak_text_live, tts_available

__all__ = ["speak_text_live", "tts_available"]
