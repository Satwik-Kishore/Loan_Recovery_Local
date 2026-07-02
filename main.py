from stream_engine import VoiceCallEngine
import time
import threading

engine = VoiceCallEngine()

audio = input("🎤 Audio file: ")
engine.init_language(audio)


def user_simulation():
    while True:
        msg = input("\n💬 User: ")

        if msg == "cut":
            engine.interrupt()
            continue

        if msg == "/exit":
            break

        reply = engine.process(msg)
        print("\n🤖 Priya:", reply)


user_simulation()