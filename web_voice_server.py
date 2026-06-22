"""FastAPI WebSocket server for browser-based voice calls.

Run:
    python -m uvicorn web_voice_server:app --host 0.0.0.0 --port 8000 --reload

Open:
    http://localhost:8000/call
"""

from __future__ import annotations

import asyncio
import base64
import json
import random
import time
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent_core import RecoveryAgentSession, load_customers, make_session
from config import (
    DATA_FILE,
    SARVAM_STT_LANGUAGE_CODE,
    VAD_BARGE_PEAK_RMS,
    VAD_BARGE_RMS,
    VAD_BARGE_SCORE_MS,
    VAD_MAX_UTTERANCE_MS,
    VAD_MIN_UTTERANCE_MS,
    VAD_PRE_ROLL_MS,
    VAD_SILENCE_MS_TO_END,
    VAD_SPEECH_RMS,
)
from voice_io import STT_ERROR_TOKEN, _resolve_audio_file, rms_pcm16, sarvam_stt_from_pcm16, sarvam_tts_sentence_stream, sarvam_tts_wav

BASE_DIR = Path(__file__).parent.resolve()
FRONTEND_DIR = BASE_DIR / "frontend"
DYNAMIC_CALLS_DIR = BASE_DIR / "dynamic_call_records"
SESSIONS: dict[str, "CallRuntime"] = {}

app = FastAPI(title="Loan Recovery Web Voice API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _as_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(str(value).strip()))
    except Exception:
        return default


def _clean_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value).strip()


def resolve_customer_ref(customers: list[dict[str, Any]], ref: Any = 0) -> tuple[int, dict[str, Any]]:
    raw = str(ref if ref is not None else "0").strip() or "0"
    if raw.isdigit():
        idx = int(raw)
        if 0 <= idx < len(customers):
            return idx, customers[idx]
    candidate_fields = ("loan_id", "list_id", "user_id", "phone_number", "alt_phone", "refrence_mobile", "reference_mobile", "title", "first_name", "customer_name")
    raw_norm = raw.lower()
    raw_digits = "".join(ch for ch in raw if ch.isdigit())
    for i, c in enumerate(customers):
        for field in candidate_fields:
            val = c.get(field)
            if val is None:
                continue
            val_str = str(val).strip()
            if val_str.lower() == raw_norm:
                return i, c
            val_digits = "".join(ch for ch in val_str if ch.isdigit())
            if raw_digits and val_digits and val_digits == raw_digits:
                return i, c
    raise HTTPException(status_code=404, detail=f"Customer not found for '{raw}'.")


def normalize_frontend_customer(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="customer_data must be a JSON object")
    first_name = _clean_str(data.get("first_name") or data.get("name") or data.get("customer_name"))
    loan_id_raw = data.get("loan_id") or data.get("loanId") or data.get("Loan_id") or data.get("id")
    due_amount = _as_int(data.get("due_amount") or data.get("installment_amount") or data.get("emi_amount"), 0)
    errors = []
    if not first_name:
        errors.append("first_name is required")
    if due_amount <= 0:
        errors.append("due_amount/installment_amount must be greater than 0")
    if loan_id_raw in (None, ""):
        errors.append("loan_id is required")
    if errors:
        raise HTTPException(status_code=400, detail="; ".join(errors))

    c = dict(data)
    c["source"] = c.get("source") or "frontend"
    c["first_name"] = first_name
    c["customer_name"] = _clean_str(c.get("customer_name") or c.get("name"), first_name)
    c["phone_number"] = _clean_str(c.get("phone_number") or c.get("phone") or c.get("mobile"), "")
    c["loan_id"] = _as_int(loan_id_raw, 0) if str(loan_id_raw).strip().isdigit() else _clean_str(loan_id_raw)
    c["due_amount"] = due_amount
    c["installment_amount"] = _as_int(c.get("installment_amount"), due_amount) or due_amount
    c["Loan_date"] = _clean_str(c.get("Loan_date") or c.get("loan_date") or c.get("date"), date.today().isoformat())
    c["Max_ptp_extension"] = _as_int(c.get("Max_ptp_extension") or c.get("max_ptp_extension"), 3)
    c["max_ptp_extension"] = c["Max_ptp_extension"]
    c["PTP_bucket"] = str(_as_int(c.get("PTP_bucket"), 0))
    c["account_number"] = _clean_str(c.get("account_number"), f"LOAN-{c['loan_id']}")
    return c


def persist_dynamic_call_snapshot(call_id: str, runtime: "CallRuntime") -> None:
    try:
        DYNAMIC_CALLS_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "call_id": call_id,
            "created_at": runtime.started_at,
            "saved_at": time.time(),
            "customer": runtime.session.customer,
            "state": runtime.session._state(),
            "events": runtime.session.events,
            "transcript": runtime.transcript,
        }
        (DYNAMIC_CALLS_DIR / f"{call_id}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        print(f"[dynamic snapshot] failed: {e}")


@dataclass
class AudioDetector:
    sample_rate: int = 16000
    speech_rms: float = VAD_SPEECH_RMS
    silence_ms_to_end: int = VAD_SILENCE_MS_TO_END
    min_utterance_ms: int = VAD_MIN_UTTERANCE_MS
    max_utterance_ms: int = VAD_MAX_UTTERANCE_MS
    pre_roll_ms: int = VAD_PRE_ROLL_MS
    barge_rms: float = VAD_BARGE_RMS
    barge_peak_rms: float = VAD_BARGE_PEAK_RMS
    barge_score_ms_to_trigger: int = VAD_BARGE_SCORE_MS
    chunks: list[bytes] = field(default_factory=list)
    pre_roll: list[bytes] = field(default_factory=list)
    speech_started: bool = False
    silence_ms: int = 0
    speech_ms: int = 0
    total_ms: int = 0
    barge_score_ms: int = 0
    barge_peak: float = 0.0
    barge_triggered_current_utterance: bool = False

    def reset(self) -> None:
        self.chunks.clear()
        self.speech_started = False
        self.silence_ms = 0
        self.speech_ms = 0
        self.total_ms = 0
        self.barge_score_ms = 0
        self.barge_peak = 0.0
        self.barge_triggered_current_utterance = False

    def push(self, pcm16: bytes, *, bot_playing: bool) -> tuple[Optional[bytes], bool, dict[str, Any]]:
        if not pcm16:
            return None, False, {}
        chunk_ms = max(1, int((len(pcm16) / 2 / self.sample_rate) * 1000))
        level = rms_pcm16(pcm16)
        is_voice = level >= self.speech_rms
        self.pre_roll.append(pcm16)
        max_pre_chunks = max(1, int(self.pre_roll_ms / chunk_ms))
        if len(self.pre_roll) > max_pre_chunks:
            self.pre_roll = self.pre_roll[-max_pre_chunks:]

        if is_voice:
            if not self.speech_started:
                self.speech_started = True
                self.chunks = list(self.pre_roll)
                self.silence_ms = 0
                self.speech_ms = 0
                self.total_ms = 0
            self.chunks.append(pcm16)
            self.speech_ms += chunk_ms
            self.silence_ms = 0
        elif self.speech_started:
            self.chunks.append(pcm16)
            self.silence_ms += chunk_ms
        if self.speech_started:
            self.total_ms += chunk_ms

        barge_trigger = False
        if bot_playing and self.speech_started and not self.barge_triggered_current_utterance:
            if level >= self.barge_rms:
                self.barge_score_ms += chunk_ms
                self.barge_peak = max(self.barge_peak, level)
            else:
                self.barge_score_ms = max(0, self.barge_score_ms - int(chunk_ms * 0.6))
            if self.barge_score_ms >= self.barge_score_ms_to_trigger and self.barge_peak >= self.barge_peak_rms:
                self.barge_triggered_current_utterance = True
                barge_trigger = True

        complete = None
        if self.speech_started:
            if (self.speech_ms >= self.min_utterance_ms and self.silence_ms >= self.silence_ms_to_end) or self.total_ms >= self.max_utterance_ms:
                complete = b"".join(self.chunks)
                self.reset()
        return complete, barge_trigger, {"rms": int(level), "speech_ms": self.speech_ms, "silence_ms": self.silence_ms, "bot_playing": bot_playing}


@dataclass
class CallRuntime:
    call_id: str
    session: RecoveryAgentSession
    stt_language_code: str = SARVAM_STT_LANGUAGE_CODE
    detector: AudioDetector = field(default_factory=AudioDetector)
    bot_playing: bool = False
    barge_capture_active: bool = False
    processing_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    started_at: float = field(default_factory=time.time)
    transcript: list[dict[str, Any]] = field(default_factory=list)
    last_debug_sent: float = 0.0
    last_playback_ended_at: float = 0.0
    last_customer_text: str = ""
    last_customer_text_at: float = 0.0
    closed: bool = False
    last_event_count: int = 0


async def ws_send(ws: WebSocket, runtime: CallRuntime, payload: dict[str, Any]) -> None:
    try:
        async with runtime.send_lock:
            await ws.send_text(json.dumps(payload, ensure_ascii=False))
    except Exception:
        pass


async def send_agent_debug(ws: WebSocket, runtime: CallRuntime, result: dict[str, Any]) -> None:
    events = result.get("events") or []
    new_events = events[runtime.last_event_count :]
    runtime.last_event_count = len(events)
    filtered = [e for e in new_events if e.get("event") in {"stage_transition", "bot_reply_final", "call_started", "llm_call_error", "session_stopped_by_user"}]
    if filtered:
        await ws_send(ws, runtime, {"type": "agent_debug", "events": filtered})


async def send_bot_reply(ws: WebSocket, runtime: CallRuntime, bot_text: str, *, final: bool = False, outcome: Optional[str] = None) -> None:
    runtime.transcript.append({"speaker": "bot", "text": bot_text, "ts": time.time()})
    await ws_send(ws, runtime, {"type": "bot_text", "text": bot_text, "final": final, "outcome": outcome})
    try:
        tts_start = time.time()
        wav_bytes = await asyncio.to_thread(sarvam_tts_wav, bot_text, add_background=False, include_honk=False)
        await ws_send(ws, runtime, {
            "type": "bot_audio_wav",
            "audio": base64.b64encode(wav_bytes).decode("ascii"),
            "mime": "audio/wav",
            "final": final,
            "outcome": outcome,
            "tts_ms": int((time.time() - tts_start) * 1000),
        })
    except Exception as e:
        await ws_send(ws, runtime, {"type": "error", "where": "tts", "message": str(e)})


async def send_bot_reply_streaming(ws: WebSocket, runtime: CallRuntime, sentence_stream, *, llm_start: float, stt_ms: int = 0) -> tuple[bool, Optional[str]]:
    sentences: list[str] = []
    should_end = False
    outcome = None
    chunk_index = 0
    llm_ms = None
    tts_total_ms = 0
    for item in sentence_stream:
        if llm_ms is None:
            llm_ms = int((time.time() - llm_start) * 1000)
        if item["type"] == "sentence":
            sentence = item["text"]
            sentences.append(sentence)
            await ws_send(ws, runtime, {"type": "bot_text_chunk", "text": sentence, "index": chunk_index})
            try:
                tts_start = time.time()
                wav_bytes = await asyncio.to_thread(sarvam_tts_sentence_stream, sentence)
                tts_ms = int((time.time() - tts_start) * 1000)
                tts_total_ms += tts_ms
                await ws_send(ws, runtime, {
                    "type": "bot_audio_chunk",
                    "audio": base64.b64encode(wav_bytes).decode("ascii"),
                    "mime": "audio/wav",
                    "index": chunk_index,
                    "tts_ms": tts_ms,
                })
            except Exception as e:
                await ws_send(ws, runtime, {"type": "error", "where": "tts", "message": str(e)})
            chunk_index += 1
        elif item["type"] == "done":
            full_text = item.get("bot_text", " ".join(sentences)).strip()
            should_end = bool(item.get("should_end_call"))
            outcome = item.get("outcome")
            runtime.transcript.append({"speaker": "bot", "text": full_text, "ts": time.time()})
            await ws_send(ws, runtime, {"type": "bot_audio_done", "bot_text": full_text, "total_chunks": chunk_index, "final": should_end, "outcome": outcome, "llm_ms": llm_ms or 0})
            print(f"[LATENCY] STT: {stt_ms}ms | LLM: {llm_ms or 0}ms | TTS: {tts_total_ms}ms", flush=True)
            await ws_send(ws, runtime, {"type": "agent_state", "state": item.get("state", {}), "customer": runtime.session.customer})
            await send_agent_debug(ws, runtime, item)
            break
    return should_end, outcome


async def process_customer_audio(ws: WebSocket, runtime: CallRuntime, pcm16: bytes) -> None:
    if runtime.closed or runtime.session.closed or runtime.processing_lock.locked():
        return
    async with runtime.processing_lock:
        await ws_send(ws, runtime, {"type": "stt_started"})
        stt_start = time.time()
        text = await asyncio.to_thread(
            sarvam_stt_from_pcm16,
            pcm16,
            runtime.detector.sample_rate,
            language_code=runtime.stt_language_code,
        )
        stt_ms = int((time.time() - stt_start) * 1000)
        await ws_send(ws, runtime, {"type": "latency", "phase": "stt", "ms": stt_ms})
        if text == STT_ERROR_TOKEN:
            text = STT_ERROR_TOKEN
            await ws_send(ws, runtime, {"type": "transcript", "speaker": "system", "text": "STT service error"})
        elif not text.strip():
            await ws_send(ws, runtime, {"type": "transcript", "speaker": "system", "text": "No clear speech detected"})
            return

        now = time.time()
        if text == runtime.last_customer_text and now - runtime.last_customer_text_at < 2.5:
            return
        runtime.last_customer_text = text
        runtime.last_customer_text_at = now
        if text != STT_ERROR_TOKEN:
            runtime.transcript.append({"speaker": "customer", "text": text, "ts": now})
            await ws_send(ws, runtime, {"type": "transcript", "speaker": "customer", "text": text})

        llm_start = time.time()
        should_end, outcome = await send_bot_reply_streaming(ws, runtime, runtime.session.handle_user_text_stream(text), llm_start=llm_start, stt_ms=stt_ms)
        persist_dynamic_call_snapshot(runtime.call_id, runtime)
        if should_end:
            runtime.closed = True
            await ws_send(ws, runtime, {"type": "call_ended", "outcome": outcome, "events": runtime.session.events, "customer": runtime.session.customer, "state": runtime.session._state()})


@app.get("/")
async def root():
    index = FRONTEND_DIR / "call.html"
    if index.exists():
        return FileResponse(str(index))
    return HTMLResponse("<h1>Loan Recovery Web Voice API</h1><p>Put frontend/call.html beside this server or open /docs.</p>")


@app.get("/call")
async def call_page():
    index = FRONTEND_DIR / "call.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="frontend/call.html not found")
    return FileResponse(str(index))


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/bg/{filename}")
async def background_audio(filename: str):
    if filename not in {"fan.mp3", "honk.mp3", "honk2.mp3", "honk3.mp3"}:
        raise HTTPException(status_code=404, detail="background file not allowed")
    path = _resolve_audio_file(filename)
    if path is None:
        raise HTTPException(status_code=404, detail=f"{filename} not found")
    return FileResponse(str(path), media_type="audio/mpeg")


@app.get("/health")
async def health():
    return {"ok": True, "time": time.time(), "sessions": len(SESSIONS)}


@app.get("/customer")
async def customer(index: Optional[int] = None, ref: Optional[str] = None):
    customers = load_customers(DATA_FILE)
    resolved_index, c = resolve_customer_ref(customers, ref if ref is not None else (index if index is not None else 0))
    return {"index": resolved_index, "customer": c, "ptp_available": _as_int(c.get("PTP_bucket"), 0) < 2}


class CustomerValidateRequest(BaseModel):
    customer_data: dict[str, Any]


@app.post("/customer/validate")
async def validate_customer(req: CustomerValidateRequest):
    c = normalize_frontend_customer(req.customer_data)
    return {"ok": True, "customer": c, "ptp_available": _as_int(c.get("PTP_bucket"), 0) < 2 and _as_int(c.get("Max_ptp_extension"), 0) > 0}


class TextTestRequest(BaseModel):
    text: str
    customer_index: Optional[int] = None
    customer_ref: Optional[str] = None
    customer_data: Optional[dict[str, Any]] = None


@app.post("/test/text")
async def test_text(req: TextTestRequest):
    if req.customer_data:
        session = RecoveryAgentSession(normalize_frontend_customer(req.customer_data), all_customers=None, customer_index=0, data_file=DATA_FILE)
        opening = session.start()
        response = session.handle_user_text(req.text)
        return {"opening": opening, "response": response, "source": "frontend_customer_data", "customer": session.customer}
    customers = load_customers(DATA_FILE)
    resolved_index, _ = resolve_customer_ref(customers, req.customer_ref if req.customer_ref is not None else (req.customer_index if req.customer_index is not None else 0))
    session = make_session(resolved_index, DATA_FILE)
    opening = session.start()
    response = session.handle_user_text(req.text)
    return {"opening": opening, "response": response, "resolved_index": resolved_index}


@app.get("/sessions")
async def sessions():
    return {"sessions": [{"call_id": r.call_id, "age_sec": round(time.time() - r.started_at, 1), "state": r.session._state()} for r in SESSIONS.values()]}


@app.websocket("/ws/call")
async def ws_call(ws: WebSocket):
    await ws.accept()
    runtime: Optional[CallRuntime] = None
    processing_tasks: set[asyncio.Task] = set()
    try:
        await ws.send_text(json.dumps({"type": "ready", "message": "send start"}, ensure_ascii=False))
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await ws.send_text(json.dumps({"type": "error", "message": "invalid json"}))
                continue
            typ = msg.get("type")

            if typ == "start":
                call_id = str(uuid.uuid4())[:8]
                if isinstance(msg.get("customer_data"), dict):
                    customer_record = normalize_frontend_customer(msg["customer_data"])
                    session = RecoveryAgentSession(customer_record, all_customers=None, customer_index=0, data_file=DATA_FILE)
                    source = "frontend_customer_data"
                else:
                    customers = load_customers(DATA_FILE)
                    customer_index, customer_record = resolve_customer_ref(customers, msg.get("customer_ref", msg.get("customer_index", 0)))
                    session = RecoveryAgentSession(customer_record, all_customers=customers, customer_index=customer_index, data_file=DATA_FILE)
                    source = "data_json"
                runtime = CallRuntime(
                    call_id=call_id,
                    session=session,
                    stt_language_code=str(msg.get("stt_language_code") or SARVAM_STT_LANGUAGE_CODE),
                )
                SESSIONS[call_id] = runtime
                start_result = session.start()
                persist_dynamic_call_snapshot(call_id, runtime)
                await ws_send(ws, runtime, {"type": "call_started", "call_id": call_id, "source": source, "customer": runtime.session.customer, "state": start_result["state"]})
                await send_agent_debug(ws, runtime, start_result)
                await send_bot_reply(ws, runtime, start_result["bot_text"])
                continue

            if runtime is None:
                await ws.send_text(json.dumps({"type": "error", "message": "call not started"}))
                continue

            if typ == "playback_started":
                runtime.bot_playing = True
                continue
            if typ == "playback_ended":
                runtime.bot_playing = False
                runtime.last_playback_ended_at = time.time()
                if not runtime.barge_capture_active:
                    runtime.detector.reset()
                continue
            if typ == "stop":
                runtime.closed = True
                result = runtime.session.stop()
                persist_dynamic_call_snapshot(runtime.call_id, runtime)
                await send_agent_debug(ws, runtime, result)
                await ws_send(ws, runtime, {"type": "call_ended", "outcome": result.get("outcome"), "events": result.get("events", []), "customer": runtime.session.customer, "state": runtime.session._state()})
                for task in list(processing_tasks):
                    task.cancel()
                await ws.close()
                break
            if typ == "text":
                text = str(msg.get("text", ""))
                runtime.transcript.append({"speaker": "customer", "text": text, "ts": time.time()})
                await ws_send(ws, runtime, {"type": "transcript", "speaker": "customer", "text": text})
                result = runtime.session.handle_user_text(text)
                await ws_send(ws, runtime, {"type": "agent_state", "state": result.get("state", {})})
                await send_agent_debug(ws, runtime, result)
                await send_bot_reply(ws, runtime, result.get("bot_text", ""), final=bool(result.get("should_end_call")), outcome=result.get("outcome"))
                if result.get("should_end_call"):
                    runtime.closed = True
                    persist_dynamic_call_snapshot(runtime.call_id, runtime)
                    await ws_send(ws, runtime, {"type": "call_ended", "outcome": result.get("outcome"), "events": result.get("events", []), "customer": runtime.session.customer, "state": runtime.session._state()})
                continue
            if typ == "audio_chunk":
                try:
                    pcm16 = base64.b64decode(msg.get("audio", ""))
                except Exception:
                    continue
                now = time.time()
                if (not runtime.bot_playing) and (now - runtime.last_playback_ended_at < 0.65) and not runtime.barge_capture_active:
                    runtime.detector.reset()
                    continue
                utterance, barge, debug = runtime.detector.push(pcm16, bot_playing=runtime.bot_playing)
                if now - runtime.last_debug_sent > 2.0:
                    runtime.last_debug_sent = now
                    await ws_send(ws, runtime, {"type": "audio_debug", "debug": debug})
                if barge:
                    runtime.bot_playing = False
                    runtime.barge_capture_active = True
                    await ws_send(ws, runtime, {"type": "stop_playback", "reason": "barge_in", "debug": debug})
                if utterance:
                    if runtime.bot_playing and not runtime.barge_capture_active:
                        runtime.detector.reset()
                        continue
                    runtime.barge_capture_active = False
                    task = asyncio.create_task(process_customer_audio(ws, runtime, utterance))
                    processing_tasks.add(task)
                    task.add_done_callback(lambda t: processing_tasks.discard(t))
                continue

            await ws_send(ws, runtime, {"type": "error", "message": f"unknown type: {typ}"})
    except WebSocketDisconnect:
        pass
    finally:
        if runtime is not None:
            SESSIONS.pop(runtime.call_id, None)
        for task in processing_tasks:
            task.cancel()
