import ollama
import traceback
import time
from datetime import datetime, timedelta
from stt_test import detect_language

MODEL = "hf.co/tifin-india/sarvam-m-24b-q6-k-gguf:Q6_K"


# =========================
# LOGGING
# =========================

def log(msg):
    print(f"[LOG] {msg}")


def log_error(e):
    print("\n[ERROR]")
    print(str(e))
    print("\n[TRACEBACK]")
    print(traceback.format_exc())


# =========================
# AUDIO LANGUAGE DETECTION
# =========================

def get_language_from_audio(audio_file):
    try:
        start = time.perf_counter()

        log("Detecting language from audio ONLY...")

        result = detect_language(audio_file)

        language = result.get("language", "unknown")

        print(f"⚡ STT Latency: {(time.perf_counter()-start)*1000:.2f} ms")

        log(f"Detected language: {language}")

        if language == "unknown":
            language = "en-US"

        return language

    except Exception as e:
        log_error(e)
        return "en-US"


# =========================
# REFUSAL DETECTION
# =========================

def detect_refusal(text):
    text = text.lower()

    words = [
        "nahi", "nahin", "nhi",
        "time chahiye", "zyada",
        "baad me", "abhi nahi",
        "5 din", "6 din", "7 din"
    ]

    return any(w in text for w in words)


# =========================
# END CALL CHECK
# =========================

def should_end_call(reply):
    return any(
        w in reply.lower()
        for w in ["senior", "forward", "senior team"]
    )


# =========================
# SMART PTP ENGINE (ONLY ADDITION)
# =========================

def get_dynamic_ptp_days(text, refusal_count):

    text = text.lower()

    # strong willingness → 1 day
    if any(w in text for w in ["aaj", "today", "abhi", "kar dunga", "kar dungi"]):
        return 1

    # normal delay → 2 days
    if any(w in text for w in ["kal", "tomorrow", "2 din"]):
        return 2

    # strong delay → 3 days max
    if any(w in text for w in ["3 din", "zyada time", "week", "7 din"]):
        return 3

    # repeated refusal → max pressure
    if refusal_count >= 1:
        return 3

    return 2


# =========================
# DATE FIX
# =========================

def fill_date(reply, ptp_days):
    ptp_date = (datetime.now() + timedelta(days=ptp_days)).strftime("%d-%m-%Y")
    return reply.replace("<DATE>", ptp_date)


# =========================
# LLM FUNCTION (UNCHANGED FLOW)
# =========================

def ask_priya(messages, language, refusal_count):

    try:
        start = time.perf_counter()

        log(f"LLM request | language={language}")

        today = datetime.now()

        if language.startswith("hi"):

            system = f"""

तुम्हारा नाम प्रिया है।

तुम EMI रिकवरी एजेंट हो।

ग्राहक की ₹2500 की EMI बाकी है।

आज की तारीख: {today.strftime("%d-%m-%Y")}


⚠️ RULE:
एक response में सिर्फ ONE step बोलना है।


CALL FLOW:


STEP 1:
"नमस्ते, मैं प्रिया बोल रही हूँ EMI टीम से।
क्या मैं आपसे 2 मिनट बात कर सकती हूँ?"


STEP 2:
"आपकी ₹2500 की EMI बाकी है।
क्या आप आज payment कर पाएंगे?"


STEP 3:
"कब तक payment कर पाएंगे?"


STEP 4:
अगर 1–3 दिन:
"ठीक है, मैंने आपकी payment date <DATE> के लिए confirm कर दी है।
कृपया समय पर payment करें।
Late charges और CIBIL impact हो सकता है।"


STEP 5:
अगर >3 दिन:
"मैं maximum 3 दिन तक ही payment date confirm कर सकती हूँ।
क्या आप अगले 3 दिनों में payment कर पाएंगे?"


STEP 6:
Second refusal:
"EMI ज्यादा delay होने से problem बढ़ सकती है।
क्या हम 3 दिन के अंदर payment कर सकते हैं?"


STEP 7:
Third refusal:
"ठीक है, मैं आपकी कॉल senior team को forward कर रही हूँ।"


RULES:
- One step per response only
- No merging lines
- No account details
- No payment plans
- Simple Hindi only

Refusal count: {refusal_count}

"""

        elif language.startswith("gu"):

            system = """

તમે EMI એજન્ટ છો.

₹2500 EMI બાકી છે.

એક જવાબ = એક પ્રશ્ન.

Max PTP 3 દિવસ.

2 વાર ના પછી senior team forward.

"""

        else:

            system = """

You are EMI recovery agent.

₹2500 EMI pending.

One step per response.

No account details.

After 2 refusals forward call.

"""

        response = ollama.chat(
            model=MODEL,
            messages=[{"role": "system", "content": system}] + messages,
            think=False,
            options={
                "temperature": 0.2,
                "num_ctx": 8192,
                "num_predict": 120
            }
        )

        print(f"⚡ LLM Latency: {(time.perf_counter()-start)*1000:.2f} ms")

        return response["message"]["content"]

    except Exception as e:
        log_error(e)
        return "Error"


# =========================
# MAIN LOOP
# =========================

if __name__ == "__main__":

    print("\n🤖 Priya EMI Recovery Bot Started")
    print("Audio = Language | Text = Customer message\n")

    audio_file = input("🎤 Enter audio file path: ")

    language = get_language_from_audio(audio_file)

    print("\n🌐 Detected Language:", language)

    messages = []
    refusal_count = 0

    while True:

        try:

            customer = input("\n💬 Customer: ")

            if customer.strip() == "/exit":
                print("Bye 👋")
                break

            if detect_refusal(customer):
                refusal_count += 1

            messages.append({
                "role": "user",
                "content": customer
            })

            total_start = time.perf_counter()

            # LLM RESPONSE
            reply = ask_priya(messages, language, refusal_count)

            # 🔥 ONLY FIX ADDED HERE
            ptp_days = get_dynamic_ptp_days(customer, refusal_count)
            reply = fill_date(reply, ptp_days)

            print("\n🤖 Priya:", reply)

            messages.append({
                "role": "assistant",
                "content": reply
            })

            print(
                f"🚀 Total Bot Latency: {(time.perf_counter()-total_start)*1000:.2f} ms"
            )

            if should_end_call(reply):
                print("\n📞 Call ended")
                break

        except Exception as e:
            log_error(e)