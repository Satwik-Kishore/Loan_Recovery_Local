"""Ollama LLM client used by the recovery agent core."""

from __future__ import annotations

import json
import time
from typing import Iterable

import requests

from config import OLLAMA_KEEP_ALIVE, OLLAMA_MODEL, OLLAMA_OPTIONS, OLLAMA_TIMEOUT, OLLAMA_URL


def ns_to_s(ns) -> float:
    return (ns or 0) / 1_000_000_000


class OllamaClient:
    def __init__(
        self,
        *,
        url: str = OLLAMA_URL,
        model: str = OLLAMA_MODEL,
        options: dict | None = None,
        keep_alive: str = OLLAMA_KEEP_ALIVE,
        timeout: int = OLLAMA_TIMEOUT,
    ) -> None:
        self.url = url
        self.model = model
        self.options = options or dict(OLLAMA_OPTIONS)
        self.keep_alive = keep_alive
        self.timeout = timeout

    def warm_up(self) -> None:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Warm up. Reply with ok."}],
            "stream": False,
            "options": {**self.options, "num_predict": 1},
            "keep_alive": self.keep_alive,
        }
        try:
            requests.post(self.url, json=payload, timeout=self.timeout).raise_for_status()
        except requests.RequestException as exc:
            print(f"[LLM] warmup failed: {exc}")

    def classify_identity(self, text: str) -> str | None:
        tool = {
            "type": "function",
            "function": {
                "name": "record_identity_status",
                "description": "Record whether the speaker says they are the named customer.",
                "parameters": {
                    "type": "object",
                    "properties": {"status": {"type": "string", "enum": ["CONFIRMED", "DENIED", "UNCLEAR"]}},
                    "required": ["status"],
                },
            },
        }
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Classify only the speaker's identity claim. Negation has priority. "
                        "Call record_identity_status once."
                    ),
                },
                {"role": "user", "content": text},
            ],
            "tools": [tool],
            "stream": False,
            "options": {"num_predict": 32, "num_ctx": 1024, "temperature": 0},
            "keep_alive": self.keep_alive,
        }
        try:
            response = requests.post(self.url, json=payload, timeout=30)
            response.raise_for_status()
            calls = response.json().get("message", {}).get("tool_calls", [])
            if calls:
                args = calls[0].get("function", {}).get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                status = args.get("status")
                if status in {"CONFIRMED", "DENIED", "UNCLEAR"}:
                    return status
        except (requests.RequestException, ValueError, json.JSONDecodeError, AttributeError):
            return None
        return None

    def complete(self, messages: list[dict[str, str]]) -> tuple[str, dict]:
        chunks: list[str] = []
        raw = {}
        first_token_at = None
        start = time.time()
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": self.options,
            "keep_alive": self.keep_alive,
        }
        with requests.post(self.url, json=payload, stream=True, timeout=self.timeout) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                event = json.loads(line)
                token = event.get("message", {}).get("content", "")
                if token:
                    first_token_at = first_token_at or time.time()
                    chunks.append(token)
                if event.get("done"):
                    raw = event
        text = "".join(chunks).strip()
        meta = {
            "wall_ms": int((time.time() - start) * 1000),
            "ttft_ms": int(((first_token_at or time.time()) - start) * 1000),
            "prompt_tokens": raw.get("prompt_eval_count", 0),
            "output_tokens": raw.get("eval_count", 0),
            "raw": raw,
        }
        return text, meta

    def stream_text(self, messages: list[dict[str, str]]) -> Iterable[str]:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": self.options,
            "keep_alive": self.keep_alive,
        }
        with requests.post(self.url, json=payload, stream=True, timeout=self.timeout) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                event = json.loads(line)
                token = event.get("message", {}).get("content", "")
                if token:
                    yield token
