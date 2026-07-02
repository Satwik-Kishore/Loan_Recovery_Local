import time
import threading
from stt import detect_language
from llm_bot import ask_priya


class VoiceCallEngine:

    def __init__(self):
        self.messages = []
        self.language = "en-US"
        self.refusal_count = 0
        self.interrupted = False
        self.lock = threading.Lock()

    # -------------------------
    # AUDIO INIT
    # -------------------------
    def init_language(self, audio_file):
        print("[ENGINE] Detecting language...")
        result = detect_language(audio_file)
        self.language = result.get("language", "en-US")
        print("[ENGINE] Language:", self.language)

    # -------------------------
    # INTERRUPTION HANDLER
    # -------------------------
    def interrupt(self):
        with self.lock:
            self.interrupted = True
            print("\n📞 USER INTERRUPTED (cutting response)\n")

    def reset_interrupt(self):
        with self.lock:
            self.interrupted = False

    # -------------------------
    # PROCESS USER INPUT
    # -------------------------
    def process(self, user_text):

        self.reset_interrupt()

        if any(w in user_text.lower() for w in ["nahi", "nahin", "time", "baad"]):
            self.refusal_count += 1

        self.messages.append({"role": "user", "content": user_text})

        # simulate interruption check BEFORE LLM response
        if self.interrupted:
            return "⛔ Interrupted before processing"

        reply = ask_priya(
            self.messages,
            self.language,
            self.refusal_count
        )

        # if interrupted during generation
        if self.interrupted:
            return "⛔ Response cancelled due to interruption"

        self.messages.append({"role": "assistant", "content": reply})

        return reply