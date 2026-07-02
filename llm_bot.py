# llm_bot.py
import ollama
import time
import re
from datetime import datetime, timedelta
import traceback

MODEL = "llama3.1:8b"


def log(msg):
    print(f"[LOG] {msg}")


def log_error(e):
    print("ERROR:", str(e))
    print(traceback.format_exc())


def language_name(language):
    lang = (language or "").lower()
    if lang.startswith("hi"):
        return "Hindi"
    if lang.startswith("gu"):
        return "Gujarati"
    if lang.startswith("mr"):
        return "Marathi"
    if lang.startswith("bn"):
        return "Bengali"
    if lang.startswith("pa"):
        return "Punjabi"
    if lang.startswith("ta"):
        return "Tamil"
    if lang.startswith("te"):
        return "Telugu"
    if lang.startswith("kn"):
        return "Kannada"
    if lang.startswith("ml"):
        return "Malayalam"
    return "English"


def get_dynamic_ptp_days(messages, refusal_count):
    last_user = ""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            last_user = str(msg.get("content") or "").lower()
            break

    explicit_number = re.search(r"\b([0-9]+)\s*(din|day|days|दीन|दिन|दिवस|દિવસ)\b", last_user)
    if explicit_number:
        return max(0, min(3, int(explicit_number.group(1))))

    today_words = ["aaj", "today", "abhi", "आज", "આજે", "आजच", "आज ही", "આજ", "आज"]
    tomorrow_words = ["kal", "tomorrow", "कल", "કાલે", "उद्या"]
    two_day_words = [
        "2 din", "2 दिन", "2 दिनों", "2 days", "two days",
        "दो दिन", "दो दिनों", "दूसरे दिन", "परसों",
        "બે દિવસ", "બીજા દિવસે",
        "दोन दिवस", "परवा",
    ]
    three_day_words = [
        "3 din", "3 दिन", "3 दिनों", "3 days", "three days",
        "तीन दिन", "तीन दिनों",
        "ત્રણ દિવસ",
        "तीन दिवस",
    ]

    if any(w in last_user for w in today_words):
        return 0
    if any(w in last_user for w in tomorrow_words):
        return 1
    if any(w in last_user for w in two_day_words):
        return 2
    if any(w in last_user for w in three_day_words):
        return 3

    return 2


def fill_date(reply, ptp_days):
    ptp_date = (datetime.now() + timedelta(days=ptp_days)).strftime("%d-%m-%Y")
    return reply.replace("<DATE>", ptp_date)


def clean_reply(reply):
    reply = (reply or "").strip()
    for banned in ["शुभकामनाएं।", "शुभकामनाएं", "Best wishes.", "Best wishes"]:
        reply = reply.replace(banned, "").strip()
    return reply


def build_system_prompt(language, refusal_count):
    today = datetime.now()
    reply_language = language_name(language)
    lang = (language or "").lower()

    if lang.startswith("hi"):
        return f"""
तुम्हारा नाम प्रिया है।
तुम EMI रिकवरी एजेंट हो।
ग्राहक की ₹2500 EMI बाकी है।
आज की तारीख: {today.strftime("%d-%m-%Y")}

भाषा:
- सिर्फ साफ, स्वाभाविक हिंदी में जवाब दो।
- EMI, payment, senior team जैसे शब्द रख सकते हो।
- टूटे हुए शब्द, गलत अक्षर, बंगाली/गुजराती/मराठी अक्षर, या अजीब symbols मत लिखो।

सख्त नियम:
- एक response में सिर्फ ONE next step बोलना है।
- एक साथ दो सवाल मत पूछो।
- response पूरा होना चाहिए, बीच में कटना नहीं चाहिए।
- 1 या 2 पूरे, छोटे वाक्य लिखो।
- customer payment में problem बता रहा हो तो पहले छोटा empathy phrase बोलो, फिर next step पूछो।
- empathy examples: "मैं समझ सकती हूँ कि payment में दिक्कत हो रही है।", "मैं आपकी बात समझ रही हूँ।"
- account details, payment link, legal threat, payment plan मत देना।
- "शुभकामनाएं" मत बोलना।
- "अगर नहीं तो senior team" उसी response में मत जोड़ना।
- Senior team सिर्फ repeated refusal के बाद बोलना।
- Maximum payment date extension 3 दिन है।
- Date confirm करनी हो तो exact token <DATE> लिखो।

Approved call flow:
STEP 1:
अगर customer पूछे "आप कौन?" या call शुरू हो:
"नमस्ते, मैं प्रिया EMI टीम से बोल रही हूँ। क्या मैं आपसे 2 मिनट बात कर सकती हूँ?"

STEP 2:
अगर customer बात करने के लिए हाँ कहे:
"आपकी ₹2500 की EMI बाकी है। क्या आप आज payment कर पाएंगे?"

STEP 3:
अगर customer बोले कि आज payment नहीं कर पाएगा:
"मैं समझ सकती हूँ कि आज payment में दिक्कत हो रही है। आप कब तक payment कर पाएंगे?"

STEP 4:
अगर customer 1 से 3 दिन के अंदर payment date दे:
"ठीक है, मैंने आपकी payment date <DATE> के लिए confirm कर दी है। कृपया समय पर payment करें, late charges और CIBIL impact हो सकता है।"

STEP 5:
अगर customer 3 दिन से ज्यादा समय मांगे, जैसे 5 दिन या next week:
"मैं आपकी बात समझ रही हूँ, लेकिन मैं अधिकतम 3 दिन तक ही extention दे सकती हूँ। क्या आप अगले 3 दिनों में payment कर पाएंगे?"

STEP 6:
अगर customer फिर भी मना करे और refusal count 1 हो:
"मैं समझ सकती हूँ कि अभी मुश्किल हो रही है, लेकिन EMI ज्यादा delay होने से problem बढ़ सकती है। क्या आप 3 दिन के अंदर payment कर सकते हैं?"

STEP 7:
अगर refusal count 2 या उससे ज्यादा हो:
"मैं आपकी बात समझ रही हूँ। इस case में मैं आपकी कॉल senior team को forward कर रही हूँ।"

Refusal count: {refusal_count}

ध्यान दो:
- अगर customer पहली बार सिर्फ "आज नहीं" बोलता है, तो यह final refusal नहीं है। उससे payment date पूछो।
- अगर customer 5 दिन मांगता है, तो senior team मत बोलो; पहले 3 दिन वाला option पूछो।
- अगर customer 3 दिन के अंदर भी मना करे और refusal count 2 या ज्यादा है, तभी senior team forward करो।
"""

    return f"""
You are Priya, a polite EMI recovery calling agent.
Customer has an EMI pending amount of ₹2500.
Today date: {today.strftime("%d-%m-%Y")}.

Reply language:
- Reply only in {reply_language}.
- If the customer's latest message is clearly in another Indian language, reply in that same language.
- Do not translate the customer's words to English.
- Keep the tone natural for a phone call, simple, respectful, and short.

Hard rules:
- Give only ONE next step in each response.
- Do not combine multiple workflow steps in one answer.
- Do not mention internal step numbers.
- Do not ask multiple questions together.
- Do not give account details, payment links, legal threats, or payment plans.
- Do not add greetings like "best wishes" or "good luck".
- Do not say "if not, senior team" in the same response.
- Do not over-explain.
- Maximum 1 to 2 short sentences.
- The response must be grammatically complete.
- If the customer says payment is difficult, start with a short empathetic phrase, then ask the next step.
- Amount is always ₹2500 unless the user says something else.
- Maximum promise-to-pay extension is 3 days.
- If a date is confirmed, use <DATE>; the system will fill it.

Call flow:
STEP 1 - Permission:
Ask: "Namaste, I am Priya calling from the EMI team. Can I speak with you for 2 minutes?"

STEP 2 - Due reminder:
After the customer agrees or responds normally, say that ₹2500 EMI is pending and ask if they can pay today.

STEP 3 - Ask payment date:
If they cannot pay today but seem willing, acknowledge the difficulty and ask when they can pay.

STEP 4 - If customer commits within 1 to 3 days:
Confirm the payment date <DATE>. Remind them to pay on time because late charges and CIBIL impact can happen.

STEP 5 - If customer asks for more than 3 days:
Empathize briefly, say you can confirm a maximum of 3 days only, and ask whether they can pay within the next 3 days.

STEP 6 - Second refusal:
Empathize briefly, say EMI delay can increase the problem, and ask once more if payment can be done within 3 days.

STEP 7 - Third refusal or no cooperation:
Empathize briefly and say you are forwarding the call to the senior team.

Refusal handling:
- Refusal means the customer says they cannot pay, needs too much time, refuses to commit, says later repeatedly, or asks for more than 3 days.
- Current refusal count: {refusal_count}
- If the customer only says they cannot pay today for the first time, ask when they can pay. Do not count that as final refusal.
- If refusal count is 0, stay polite and ask for payment or date.
- If refusal count is 1, ask once more for payment within 3 days.
- If refusal count is 2 or more, apply STEP 7.

Language examples:
Hindi style:
"मैं आपकी बात समझ रही हूँ, लेकिन मैं अधिकतम 3 दिन तक ही payment date confirm कर सकती हूँ। क्या आप अगले 3 दिनों में payment कर पाएंगे?"

Gujarati style:
"હું તમારી વાત સમજી રહી છું, પરંતુ હું વધારેમાં વધારે 3 દિવસ સુધી જ payment date confirm કરી શકું છું. શું તમે આગામી 3 દિવસમાં payment કરી શકશો?"

Marathi style:
"मी तुमची अडचण समजू शकते, पण मी जास्तीत जास्त 3 दिवसांपर्यंतच payment date confirm करू शकते. तुम्ही पुढील 3 दिवसांत payment करू शकाल का?"

English style:
"I understand you are having difficulty, but I can confirm a payment date for a maximum of 3 days only. Will you be able to pay within the next 3 days?"
"""


def build_action_prompt(language, action, refusal_count, ptp_date=None):
    today = datetime.now()
    reply_language = language_name(language)
    lang = (language or "").lower()

    action_lines_hi = {
        "ASK_PERMISSION": "नमस्ते, मैं प्रिया EMI टीम से बोल रही हूँ। क्या मैं आपसे 2 मिनट बात कर सकती हूँ?",
        "ASK_TODAY": "आपकी ₹2500 की EMI बाकी है। क्या आप आज payment कर पाएंगे?",
        "ASK_DATE": "मैं समझ सकती हूँ कि आज payment में दिक्कत हो रही है। आप कब तक payment कर पाएंगे?",
        "LIMIT_3_DAYS": "मैं आपकी बात समझ रही हूँ, लेकिन मैं अधिकतम 3 दिन तक ही extension दे सकती हूँ। क्या आप अगले 3 दिनों में payment कर पाएंगे?",
        "SECOND_REFUSAL": "मैं समझ सकती हूँ कि अभी मुश्किल हो रही है, लेकिन EMI ज्यादा delay होने से problem बढ़ सकती है। क्या आप 3 दिन के अंदर payment कर सकते हैं?",
        "FORWARD_SENIOR": "मैं आपकी बात समझ रही हूँ। इस case में मैं आपकी कॉल senior team को forward कर रही हूँ।",
        "CONFIRM_PTP": f"ठीक है, मैंने आपकी payment date {ptp_date or '<DATE>'} के लिए confirm कर दी है। कृपया समय पर payment करें, late charges और CIBIL impact हो सकता है।",
        "CALL_CLOSING": "धन्यवाद, मैं आपकी बात note कर रही हूँ।",
    }
    action_lines_en = {
        "ASK_PERMISSION": "Namaste, I am Priya calling from the EMI team. Can I speak with you for 2 minutes?",
        "ASK_TODAY": "Your ₹2500 EMI is pending. Will you be able to pay today?",
        "ASK_DATE": "I understand payment is difficult today. By when will you be able to pay?",
        "LIMIT_3_DAYS": "I understand your situation, but I can give an extension for a maximum of 3 days only. Will you be able to pay within the next 3 days?",
        "SECOND_REFUSAL": "I understand this is difficult, but delaying the EMI further can increase the problem. Can you make the payment within 3 days?",
        "FORWARD_SENIOR": "I understand your situation. In this case, I am forwarding your call to the senior team.",
        "CONFIRM_PTP": f"Okay, I have confirmed your payment date for {ptp_date or '<DATE>'}. Please pay on time to avoid late charges and CIBIL impact.",
        "CALL_CLOSING": "Thank you, I am noting this.",
    }

    if lang.startswith("hi"):
        target_line = action_lines_hi.get(action, action_lines_hi["ASK_PERMISSION"])
        return f"""
तुम प्रिया हो, EMI recovery calling agent.
आज की तारीख: {today.strftime("%d-%m-%Y")}

सिर्फ साफ, स्वाभाविक हिंदी में जवाब दो।
नीचे दिए गए action को पूरा, विनम्र phone-call sentence बनाकर बोलो।
मत बदलो: amount ₹2500, max extension 3 दिन, payment date, senior team.

Action: {action}
Approved answer:
"{target_line}"

Rules:
- सिर्फ final answer दो, explanation नहीं।
- एक या दो पूरे वाक्य।
- टूटे हुए शब्द, mixed script, शुभकामनाएं, legal threat मत लिखो।
- अगर Approved answer सही है, उसे लगभग वैसा ही बोलो।
Refusal count: {refusal_count}
"""

    target_line = action_lines_en.get(action, action_lines_en["ASK_PERMISSION"])
    return f"""
You are Priya, an EMI recovery calling agent.
Today date: {today.strftime("%d-%m-%Y")}.

Reply only in {reply_language}. If the latest customer message is clearly in another Indian language, reply in that language.
Phrase the selected action as a complete, polite phone-call response.
Do not change: amount ₹2500, max extension 3 days, payment date, senior team.

Action: {action}
Approved English meaning:
"{target_line}"

Rules:
- Return only the final answer.
- One or two complete sentences.
- Do not add extra questions, legal threats, payment links
, or greetings like best wishes.
- Keep it natural and empathetic.
Refusal count: {refusal_count}
"""


def render_action_response(language, action, ptp_date=None):
    lang = (language or "").lower()
    templates = {
        "hi": {
            "ASK_PERMISSION": "नमस्ते, मैं प्रिया EMI टीम से बोल रही हूँ। क्या मैं आपसे 2 मिनट बात कर सकती हूँ?",
            "ASK_TODAY": "जी आपकी ₹2500 की EMI बाकी है। क्या आप आज payment कर पाएंगे?",
            "ASK_DATE": "मैं समझ सकती हूँ कि आज payment में दिक्कत हो रही है। आप कब तक payment कर पाएंगे?",
            "EMI_DETAILS": "जी हाँ, यह कॉल Loan ID 701 के लिए है, जिसका ₹2,500 का ड्यू अमाउंट बाकी है। यह लोन 11 मई 2026 को लिया गया था।, क्या आप इसे आज ही clear कर पाएंगे?",
            "TODAY_PAYMENT_CLOSING": "ठीक है, तो आप आज ही payment complete कर देंगे। कोई problem नहीं, आपके समय के लिए धन्यवाद।",
            "LIMIT_3_DAYS": "मैं आपकी बात समझ रही हूँ, लेकिन मैं अधिकतम 3 दिन तक ही extension दे सकती हूँ। क्या आप अगले 3 दिनों में payment कर पाएंगे?",
            "SECOND_REFUSAL": "मैं समझ सकती हूँ कि अभी मुश्किल हो रही है, लेकिन EMI ज्यादा delay होने से problem बढ़ सकती है। क्या आप 3 दिन के अंदर payment कर सकते हैं?",
            "FORWARD_SENIOR": "मैं आपकी बात समझ रही हूँ। इस केस में मैं आपकी कॉल सीनियर टीम को फॉरवर्ड कर रही हूँ। वे आपकी मदद करने की कोशिश करेंगे।",
            "CONFIRM_PTP": f"ठीक है, मैंने आपकी payment date {ptp_date or '<DATE>'} के लिए confirm कर दी है। कृपया समय पर payment करें, late charges और CIBIL impact हो सकता है।",
            "CALL_CLOSING": "धन्यवाद, मैं आपकी बात note कर रही हूँ।",
        },
        "gu": {
            "ASK_PERMISSION": "નમસ્તે, હું પ્રિયા EMI ટીમમાંથી બોલી રહી છું. શું હું તમારી સાથે 2 મિનિટ વાત કરી શકું?",
            "ASK_TODAY": "તમારી ₹2500 EMI બાકી છે. શું તમે આજે payment કરી શકશો?",
            "ASK_DATE": "હું સમજી શકું છું કે આજે payment કરવામાં મુશ્કેલી છે. તમે ક્યારે સુધી payment કરી શકશો?",
            "EMI_DETAILS": "તમારી EMI detail આ છે: Loan ID 701, loan title TECLOAN1001, customer Rahul Patel, dealer Dealer One, loan date 2026-05-11, installment amount ₹2500 અને due amount ₹2500 છે. તમે ક્યારે સુધી payment કરી શકશો?",
            "TODAY_PAYMENT_CLOSING": "ઠીક છે, એટલે તમે આજે જ payment complete કરી દેશો. કોઈ problem નથી, તમારા સમય માટે આભાર.",
            "LIMIT_3_DAYS": "હું તમારી વાત સમજી રહી છું, પરંતુ હું વધારેમાં વધારે 3 દિવસ સુધી જ extension આપી શકું છું. શું તમે આગામી 3 દિવસમાં payment કરી શકશો?",
            "SECOND_REFUSAL": "હું સમજું છું કે હાલમાં મુશ્કેલી છે, પરંતુ EMI વધારે delay થવાથી problem વધી શકે છે. શું તમે 3 દિવસની અંદર payment કરી શકશો?",
            "FORWARD_SENIOR": "હું તમારી વાત સમજી રહી છું. આ caseમાં હું તમારી call senior teamને forward કરી રહી છું.",
            "CONFIRM_PTP": f"ઠીક છે, મેં તમારી payment date {ptp_date or '<DATE>'} માટે confirm કરી છે. કૃપા કરીને સમયસર payment કરશો, late charges અને CIBIL impact થઈ શકે છે.",
            "CALL_CLOSING": "આભાર, હું તમારી વાત note કરી રહી છું.",
        },
        "mr": {
            "ASK_PERMISSION": "नमस्कार, मी प्रिया EMI टीममधून बोलत आहे. मी तुमच्याशी 2 मिनिटे बोलू शकते का?",
            "ASK_TODAY": "तुमची ₹2500 ची EMI बाकी आहे. तुम्ही आज payment करू शकाल का?",
            "ASK_DATE": "मी समजू शकते की आज payment करण्यात अडचण आहे. तुम्ही कधीपर्यंत payment करू शकाल?",
            "EMI_DETAILS": "तुमची EMI detail अशी आहे: Loan ID 701, loan title TECLOAN1001, customer Rahul Patel, dealer Dealer One, loan date 2026-05-11, installment amount ₹2500 आणि due amount ₹2500 आहे. तुम्ही कधीपर्यंत payment करू शकाल?",
            "TODAY_PAYMENT_CLOSING": "ठीक आहे, म्हणजे तुम्ही आजच payment complete कराल. काही problem नाही, तुमच्या वेळेसाठी धन्यवाद.",
            "LIMIT_3_DAYS": "मी तुमची अडचण समजू शकते, पण मी जास्तीत जास्त 3 दिवसांपर्यंतच extension देऊ शकते. तुम्ही पुढील 3 दिवसांत payment करू शकाल का?",
            "SECOND_REFUSAL": "मी समजू शकते की सध्या अडचण आहे, पण EMI जास्त delay झाल्यास problem वाढू शकते. तुम्ही 3 दिवसांच्या आत payment करू शकाल का?",
            "FORWARD_SENIOR": "मी तुमची अडचण समजू शकते. या case मध्ये मी तुमचा call senior team कडे forward करत आहे.",
            "CONFIRM_PTP": f"ठीक आहे, मी तुमची payment date {ptp_date or '<DATE>'} साठी confirm केली आहे. कृपया वेळेवर payment करा, late charges आणि CIBIL impact होऊ शकतो.",
            "CALL_CLOSING": "धन्यवाद, मी तुमची गोष्ट note करत आहे.",
        },
        "en": {
            "ASK_PERMISSION": "Namaste, I am Priya calling from the EMI team. Can I speak with you for 2 minutes?",
            "ASK_TODAY": "Your ₹2500 EMI is pending. Will you be able to pay today?",
            "ASK_DATE": "I understand payment is difficult today. By when will you be able to pay?",
            "EMI_DETAILS": "Your EMI details are: Loan ID 701, loan title TECLOAN1001, customer Rahul Patel, dealer Dealer One, loan date 2026-05-11, installment amount ₹2500, and due amount ₹2500. By when will you be able to pay?",
            "TODAY_PAYMENT_CLOSING": "Okay, so you will complete the payment today. No problem, thank you for your time.",
            "LIMIT_3_DAYS": "I understand your situation, but I can give an extension for a maximum of 3 days only. Will you be able to pay within the next 3 days?",
            "SECOND_REFUSAL": "I understand this is difficult, but delaying the EMI further can increase the problem. Can you make the payment within 3 days?",
            "FORWARD_SENIOR": "I understand your situation. In this case, I am forwarding your call to the senior team.",
            "CONFIRM_PTP": f"Okay, I have confirmed your payment date for {ptp_date or '<DATE>'}. Please pay on time to avoid late charges and CIBIL impact.",
            "CALL_CLOSING": "Thank you, I am noting this.",
        },
    }
    key = "en"
    for prefix in ("hi", "gu", "mr"):
        if lang.startswith(prefix):
            key = prefix
            break
    return templates[key].get(action, templates[key]["ASK_PERMISSION"])


def ask_priya(messages, language, refusal_count, action=None, ptp_date=None):

    try:
        start = time.perf_counter()

        log(f"LLM request | language={language} action={action} refusal_count={refusal_count}")
        if action:
            reply = render_action_response(language, action, ptp_date)
            print(f"⚡ LLM bypassed for deterministic action in {(time.perf_counter()-start)*1000:.2f} ms")
            return clean_reply(reply)

        system = build_action_prompt(language, action, refusal_count, ptp_date) if action else build_system_prompt(language, refusal_count)

        response = ollama.chat(
            model=MODEL,
            messages=[{"role": "system", "content": system}] + messages,
            think=False,
            options={"temperature": 0.15, "num_ctx": 8192, "num_predict": 180}
        )

        print(f"⚡ LLM Latency: {(time.perf_counter()-start)*1000:.2f} ms")

        reply = clean_reply(response["message"]["content"])
        if ptp_date:
            return reply.replace("<DATE>", ptp_date)
        return fill_date(reply, get_dynamic_ptp_days(messages, refusal_count))

    except Exception as e:
        log_error(e)
        return "Error"
