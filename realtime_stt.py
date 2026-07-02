# realtime_stt.py

import os
import json
import websockets

from dotenv import load_dotenv

load_dotenv()

SARVAM_KEY = os.getenv("SARVAM_API_KEY")


async def connect_sarvam():

    url = (
        "wss://api.sarvam.ai/speech-to-text/ws"
        "?model=saaras:v3"
        "&language_code=unknown"
    )

    ws = await websockets.connect(
        url,
        additional_headers={
            "api-subscription-key": SARVAM_KEY
        },
        ping_interval=None
    )

    print("✅ SARVAM multilingual realtime connected")
    return ws




async def send_audio(ws, pcm):

    """
    Send PCM16 audio to Sarvam realtime
    """

    payload = {

        "audio": {

            "data": pcm.hex(),

            "encoding": "pcm_s16le",

            "sample_rate": 16000

        }

    }


    await ws.send(
        json.dumps(payload)
    )



async def receive_transcript(ws):

    """
    Receive Sarvam transcript events
    """

    try:

        msg = await ws.recv()


        data = json.loads(msg)


        print("[SARVAM]", data)


        # normal transcript response

        if data.get("type") == "transcript":

            return data.get(
                "text",
                ""
            )


        # fallback

        if "transcript" in data:

            return data["transcript"]



        return ""



    except Exception as e:

        print(
            "[SARVAM RECEIVE ERROR]",
            e
        )

        return ""