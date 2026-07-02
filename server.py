import asyncio
import base64
import uuid
import wave
import io
import os
import numpy as np
import webrtcvad
import time
from datetime import datetime

from fastapi import FastAPI, WebSocket
from starlette.websockets import WebSocketDisconnect

from llm_bot import ask_priya
from conversation_policy import decide_next_action
from stt_test import transcribe_audio_file
from tts import sarvam_tts_wav

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


app = FastAPI()

app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")

CALLS = {}

RATE = 16000
FRAME_MS = 30
FRAME_SIZE = int(RATE * FRAME_MS / 1000) * 2
MIN_UTTERANCE_MS = int(os.getenv("VAD_MIN_UTTERANCE_MS", "300"))
MAX_UTTERANCE_MS = int(os.getenv("VAD_MAX_UTTERANCE_MS", "15000"))
MIN_SPEECH_RMS = float(os.getenv("VAD_SPEECH_RMS", "300"))
SILENCE_FRAMES_TO_END = max(1, int(os.getenv("VAD_SILENCE_MS_TO_END", "450")) // FRAME_MS)
SAVE_DEBUG_AUDIO = os.getenv("SAVE_DEBUG_AUDIO", "false").lower() in {"1", "true", "yes", "on"}
DEBUG_AUDIO_LOGS = os.getenv("DEBUG_AUDIO_LOGS", "false").lower() in {"1", "true", "yes", "on"}

DEBUG_DIR = "debug_audio"
os.makedirs(DEBUG_DIR, exist_ok=True)


def log(cid, msg):
    print(f"[CALL {cid}] {msg}")


def pcm_to_wav(pcm):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(pcm)
    return buf.getvalue()


def pcm_duration_ms(pcm):
    return int((len(pcm) / 2 / RATE) * 1000)


def pcm_rms(pcm):
    if len(pcm) < 2:
        return 0.0
    arr = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype=np.int16)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr.astype(np.float32) ** 2)))


def resolve_language(stt_language, text):
    lang = (stt_language or "").strip()
    if lang and lang.lower() != "unknown":
        return lang
    if any("\u0900" <= ch <= "\u097F" for ch in text):
        return "hi-IN"
    if any("\u0A80" <= ch <= "\u0AFF" for ch in text):
        return "gu-IN"
    if any("\u0A00" <= ch <= "\u0A7F" for ch in text):
        return "pa-IN"
    if any("\u0980" <= ch <= "\u09FF" for ch in text):
        return "bn-IN"
    return "en-IN"


async def safe_send(ws, data):
    try:
        await ws.send_json(data)
    except:
        pass


async def process_current_speech(ws, cid, s, reason):
    if not s["speech"]:
        log(cid, f"{reason}: no buffered speech to process")
        s["silence"] = 0
        return

    pcm = b"".join(s["speech"])
    s["speech"] = []
    s["silence"] = 0

    wav_audio = pcm_to_wav(pcm)

    log(cid, f"speech segment detected reason={reason}")

    duration_ms = pcm_duration_ms(pcm)
    energy = pcm_rms(pcm)
    log(cid, f"segment stats duration={duration_ms}ms rms={energy:.1f} min_duration={MIN_UTTERANCE_MS}ms min_rms={MIN_SPEECH_RMS}")

    if SAVE_DEBUG_AUDIO:
        path = os.path.join(DEBUG_DIR, f"utt_{cid}_{datetime.now().strftime('%H%M%S_%f')}.wav")
        with open(path, "wb") as f:
            f.write(wav_audio)
        log(cid, f"saved debug wav {path}")

    if duration_ms < MIN_UTTERANCE_MS or energy < MIN_SPEECH_RMS:
        log(cid, f"ignored noise duration={duration_ms}ms rms={energy:.1f}")
        return

    s["accept_audio"] = False
    s["bot_busy"] = True

    # Tell the browser to stop sending mic audio before STT/LLM/TTS work starts.
    await safe_send(ws, {"type": "bot_start"})

    # ================= STT =================
    stt_start = time.perf_counter()
    stt = await asyncio.to_thread(transcribe_audio_file, wav_audio)
    text = stt.get("text", "").strip()
    stt_language = resolve_language(stt.get("language_code"), text)

    log(cid, f"STT {int((time.perf_counter() - stt_start) * 1000)}ms lang={stt_language}: {text}")

    if not text:
        s["bot_busy"] = False
        await safe_send(ws, {"type": "bot_end"})
        return

    await safe_send(ws, {
        "type": "transcript",
        "text": text
    })

    # ================= CHAT MEMORY =================
    s["messages"].append({
        "role": "user",
        "content": text
    })

    decision = decide_next_action(s, text)
    s["stage"] = decision.stage
    s["refusal_count"] = decision.refusal_count
    if decision.ptp_date:
        s["ptp_date"] = decision.ptp_date
    log(
        cid,
        f"policy action={decision.action} stage={decision.stage} "
        f"refusal_count={decision.refusal_count} ptp_date={decision.ptp_date} reason={decision.reason}"
    )

    # ================= LLM =================
    llm_start = time.perf_counter()
    reply = await asyncio.to_thread(
        ask_priya,
        s["messages"],
        stt_language,
        s["refusal_count"],
        decision.action,
        decision.ptp_date
    )
    log(cid, f"LLM {int((time.perf_counter() - llm_start) * 1000)}ms")

    s["messages"].append({
        "role": "assistant",
        "content": reply
    })

    # ================= SEND BOT =================
    await safe_send(ws, {
        "type": "bot_text",
        "text": reply
    })

    # ================= TTS =================
    try:
        tts_start = time.perf_counter()
        tts_audio = await asyncio.to_thread(sarvam_tts_wav, reply)
        if tts_audio:
            await safe_send(ws, {
                "type": "bot_audio",
                "audio": base64.b64encode(tts_audio).decode("ascii"),
                "mime": "audio/wav"
            })
            log(cid, f"TTS {int((time.perf_counter() - tts_start) * 1000)}ms bytes={len(tts_audio)}")
    except Exception as e:
        log(cid, f"TTS skipped: {e}")

    if decision.action in {"TODAY_PAYMENT_CLOSING", "CONFIRM_PTP", "FORWARD_SENIOR"}:
        s["bot_busy"] = False
        await safe_send(ws, {"type": "bot_end"})
        await safe_send(ws, {"type": "call_end", "reason": decision.action})
        log(cid, f"call ended reason={decision.action}")
        await ws.close()
        return

    s["bot_busy"] = False
    await safe_send(ws, {"type": "bot_end"})


@app.get("/")
def home():
    return FileResponse("frontend/call.html")


@app.get("/health")
def health():
    return {"status": "ok", "active_calls": len(CALLS)}


@app.websocket("/ws/call")
async def call(ws: WebSocket):
    await ws.accept()

    cid = str(uuid.uuid4())

    log(cid, "connected")

    CALLS[cid] = {
        "vad": webrtcvad.Vad(2),
        "buffer": bytearray(),
        "speech": [],
        "silence": 0,
        "messages": [],
        "stage": "permission",
        "refusal_count": 0,
        "ptp_date": None,
        "accept_audio": True,
        "bot_busy": False,
        "audio_chunks": 0,
        "vad_frames": 0,
        "speech_frames": 0,
        "last_vad_log": 0.0
    }

    s = CALLS[cid]

    await safe_send(ws, {
        "type": "call_started",
        "call_id": cid
    })

    try:
        while True:

            msg = await ws.receive_json()
            t = msg["type"]

            if t == "audio_chunk":
                if not s["accept_audio"] or s["bot_busy"]:
                    if DEBUG_AUDIO_LOGS:
                        log(cid, f"audio_chunk ignored accept_audio={s['accept_audio']} bot_busy={s['bot_busy']}")
                    continue

                audio = base64.b64decode(msg["audio"])
                s["audio_chunks"] += 1
                s["buffer"] += audio
                if DEBUG_AUDIO_LOGS:
                    log(cid, f"audio_chunk #{s['audio_chunks']} received bytes={len(audio)} buffer={len(s['buffer'])}")

                while len(s["buffer"]) >= FRAME_SIZE:

                    frame = s["buffer"][:FRAME_SIZE]
                    s["buffer"] = s["buffer"][FRAME_SIZE:]
                    s["vad_frames"] += 1

                    try:
                        speech = s["vad"].is_speech(frame, RATE)
                    except:
                        speech = False

                    if speech:
                        s["speech"].append(frame)
                        s["silence"] = 0
                        s["speech_frames"] += 1
                        collected_ms = pcm_duration_ms(b"".join(s["speech"]))
                        now = time.monotonic()
                        if DEBUG_AUDIO_LOGS and now - s["last_vad_log"] >= 0.25:
                            log(cid, f"VAD speech frame={s['vad_frames']} speech_frames={s['speech_frames']} collected_ms={collected_ms}")
                            s["last_vad_log"] = now
                        if collected_ms >= MAX_UTTERANCE_MS:
                            s["silence"] = SILENCE_FRAMES_TO_END + 1
                            log(cid, f"max utterance reached {collected_ms}ms; forcing segment finalize")
                    else:
                        if DEBUG_AUDIO_LOGS and s["speech"]:
                            s["silence"] += 1
                            log(cid, f"VAD silence frame={s['vad_frames']} silence_count={s['silence']}/{SILENCE_FRAMES_TO_END}")
                        elif s["speech"]:
                            s["silence"] += 1

                    if s["silence"] > SILENCE_FRAMES_TO_END and len(s["speech"]) > 0:
                        await process_current_speech(ws, cid, s, "vad_silence")

            elif t == "end_of_utterance":
                if not s["accept_audio"] or s["bot_busy"]:
                    log(cid, f"end_of_utterance ignored accept_audio={s['accept_audio']} bot_busy={s['bot_busy']}")
                    continue
                log(cid, f"end_of_utterance received speech_frames={len(s['speech'])} silence_count={s['silence']}")
                await process_current_speech(ws, cid, s, "client_end")

            elif t == "mic_resumed":
                s["buffer"] = bytearray()
                s["speech"] = []
                s["silence"] = 0
                s["accept_audio"] = True
                log(cid, "mic resumed")

            elif t == "stop":
                break

    except WebSocketDisconnect:
        log(cid, "disconnected")

    except Exception as e:
        log(cid, f"ERROR {e}")

    finally:
        if cid in CALLS:
            del CALLS[cid]
