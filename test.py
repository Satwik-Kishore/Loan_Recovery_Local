import requests
import json
import re
import time
from datetime import datetime, timedelta

from sarvam_tts import speak_text_live

# =====================================================
# CONFIG
# =====================================================

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL      = "llama3.1:8b"
DEBUG      = False

# Keep responses short and the model resident. Lowering num_predict prevents
# Ollama from spending time generating beyond this call's 40-word requirement.
OLLAMA_KEEP_ALIVE = "30m"
OLLAMA_OPTIONS = {
    "num_predict": 56,
    "num_ctx": 1024,
    "temperature": 0.35,
    "top_p": 0.9,
}

# =====================================================
# LEAD DATA
# =====================================================

lead = {
    "account_number":    "TECLOAN1001",
    "customer_name":     "Rahul Patel",
    "due_amount":        2500,
    "installment_amount":2500,
    "max_ptp_extension": 3,
    "loan_id":           701
}

# =====================================================
# FIXED PTP DATE  (today + max_ptp_extension)
# Used as the CEILING the agent proposes ("I can offer a 3-day extension").
# The actual deadline that gets confirmed can be EARLIER if the customer
# commits to fewer days (e.g. "today", "1 day", "2 days") — see compute_due_date().
# =====================================================
FIXED_PTP_DATE = (datetime.now() + timedelta(days=lead["max_ptp_extension"])).strftime("%Y-%m-%d")

def compute_due_date(days) -> str:
    """
    Turn a day-count into an actual deadline, clamped to [0, max_ptp_extension].
    days=0  → today
    days=N  → today + N days (N capped at the policy max)
    """
    days = max(0, min(int(days), lead["max_ptp_extension"]))
    return (datetime.now() + timedelta(days=days)).strftime("%Y-%m-%d")


def current_ptp_offer_days() -> int:
    """Honor a customer's in-policy request; otherwise offer the policy max."""
    requested = state.get("requested_extension_days")
    if requested is not None and 0 < requested <= lead["max_ptp_extension"]:
        return requested
    return lead["max_ptp_extension"]

# =====================================================
# STATE
# =====================================================

state = {
    # Stage machine:
    # VERIFY_IDENTITY → PAYMENT_DISCUSSION → ASK_TODAY → PTP_OFFER
    #   → NEGOTIATE → PTP_CAPTURE (amount only) → PTP_CONFIRMATION → CLOSING
    "stage":    "VERIFY_IDENTITY",
    "verified": False,
    "identity_recheck_from_stage": None,

    "intent": None,          # None | "PROMISE_TO_PAY" | "REFUSAL" | "NEEDS_TIME"

    "hardship_flagged": False,
    "customer_reason":  None,   # HARDSHIP | SALARY_DELAY | OTHER
    "customer_reason_detail": None,
    "empathy_turns": 0,
    "struggle_turns": 0,

    # PTP — date is computed from what the customer actually commits to
    # (today / N days), capped at max_ptp_extension. Never free-text from
    # the customer though — they can only narrow the day-count, not the date.
    "ptp_date":              None,
    "ptp_amount":            None,
    "ptp_offered_days":      None,
    "asked_today_payment":   False,
    "today_payment_refused": False,

    "requested_extension_days": None,  # None=not specified, 0=today, N=N days

    "negotiate_attempts": 0,
    "last_negotiation_turn": None,
    "turn_id": 0,
    "ptp_offer_refusals": 0,
    "refusal_count": 0,
    "last_prompt_stage": None,

    "needs_escalation":  False,
    "escalation_reason": None,

    "ptp_confirmed": False,

    "outcome": None,
}

MAX_NEGOTIATE_ATTEMPTS = 2

history = []


def contains_phrase(text: str, phrase: str) -> bool:
    """Match a word or phrase without triggering on partial words."""
    pattern = r'(?<!\w)' + re.escape(phrase).replace(r'\ ', r'\s+') + r'(?!\w)'
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def contains_any_phrase(text: str, phrases) -> bool:
    return any(contains_phrase(text, phrase) for phrase in phrases)


def has_yes_no_only(text: str) -> bool:
    return text.strip().lower() in {"yes", "no", "ok", "okay", "haan", "nahi", "nope"}


def extract_requested_days(text: str) -> int | None:
    t = text.lower()

    word_days = {"one": 1, "two": 2, "three": 3}
    word_match = re.search(
        r'\b(one|two|three)\s+(?:more\s+)?(?:working\s+)?days?\b',
        t,
    )
    if word_match:
        return word_days[word_match.group(1)]

    payment_match = re.search(
        r'\b(?:i\s+)?(?:can|will|would|could)?\s*pay\s+(?:after|in|within)\s+(\d+)\s*(?:working\s*)?days?\b',
        t,
    )
    if payment_match:
        return int(payment_match.group(1))

    matches = [
        int(m.group(1))
        for m in re.finditer(r'(\d+)\s*(?:more\s+)?(?:working\s*)?days?', t)
    ]
    if not matches:
        return None

    under_policy = [days for days in matches if days <= lead["max_ptp_extension"]]
    return under_policy[-1] if under_policy else matches[-1]

# =====================================================
# OFF-SCRIPT DETECTION
# =====================================================

OFF_SCRIPT_KWS = (
    "loan detail", "account detail", "loan id", "account number",
    "loan amount", "emi amount", "loan number", "tell me about",
    "what is my", "balance", "principal", "interest", "outstanding",
)

def is_off_script(text: str) -> bool:
    t = text.lower()
    return any(kw in t for kw in OFF_SCRIPT_KWS)

def loan_detail_snippet() -> str:
    """One-sentence factual answer the LLM can use when an off-script question fires."""
    return (
        f"Loan ID {lead['loan_id']}, account {lead['account_number']}, "
        f"overdue EMI ₹{lead['due_amount']}."
    )


def classify_identity_statement(text: str) -> str:
    """Use an Ollama tool call to classify identity; rules are only a safe fallback."""
    t = text.strip().lower()
    denial_phrases = (
        "not rahul", "not mr rahul", "wrong person", "wrong number",
        "rahul is not here", "this isn't rahul", "this is not rahul",
        "i am not him", "i'm not him",
    )
    confirmation_phrases = ("i am rahul", "i'm rahul", "rahul speaking", "this is rahul")

    fallback = "UNRELATED"
    if contains_any_phrase(t, denial_phrases):
        fallback = "DENIED"
    elif contains_any_phrase(t, confirmation_phrases):
        fallback = "CONFIRMED"
    elif state["stage"] == "VERIFY_IDENTITY":
        if contains_any_phrase(t, YES_WORDS):
            fallback = "CONFIRMED"
        elif contains_any_phrase(t, NO_WORDS):
            fallback = "DENIED"

    # Clear statements do not need a second model inference. The LLM tool is
    # reserved for ambiguous identity language, where semantic judgment helps.
    if fallback != "UNRELATED":
        return fallback

    identity_related = (
        state["stage"] == "VERIFY_IDENTITY"
        or fallback != "UNRELATED"
        or contains_any_phrase(t, ("rahul", "account holder", "wrong person", "wrong number"))
    )
    if not identity_related:
        return "UNRELATED"

    tool = {
        "type": "function",
        "function": {
            "name": "record_identity_status",
            "description": "Record whether the speaker says they are Rahul Patel.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["CONFIRMED", "DENIED", "UNCLEAR"],
                    }
                },
                "required": ["status"],
            },
        },
    }
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Classify only the speaker's identity claim. Negation has priority: "
                    "'I am not Rahul' is DENIED. Call record_identity_status once."
                ),
            },
            {"role": "user", "content": text},
        ],
        "tools": [tool],
        "stream": False,
        "options": {"num_predict": 32, "num_ctx": 1024, "temperature": 0},
        "keep_alive": OLLAMA_KEEP_ALIVE,
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=30)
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
        pass

    return fallback if fallback != "UNRELATED" else "UNCLEAR"

# =====================================================
# EXTRACTION
# =====================================================

def extract_information(text: str, allow_reason: bool = True) -> None:
    t = text.lower()

    # ── Hardship (serious) ────────────────────────────
    hardship_kws = (
        "hospital", "hospitalised", "hospitalized", "medical", "accident",
        "job loss", "lost job", "emergency"
    )
    for kw in hardship_kws:
        matched = kw in t if kw.startswith("hospital") else contains_phrase(t, kw)
        if matched:
            state["hardship_flagged"] = True
            state["customer_reason"]  = "HARDSHIP"
            state["customer_reason_detail"] = state["customer_reason_detail"] or text.strip()

    # ── Salary delay (mild) ───────────────────────────
    if contains_phrase(t, "salary") and not state["hardship_flagged"]:
        state["customer_reason"] = "SALARY_DELAY"
        state["customer_reason_detail"] = state["customer_reason_detail"] or text.strip()

    if (
        allow_reason
        and state["stage"] != "VERIFY_IDENTITY"
        and state["stage"] != "IDENTITY_RECHECK"
        and state["verified"]
        and state["customer_reason"] is None
        and len(t.split()) >= 4
        and not has_yes_no_only(t)
    ):
        state["customer_reason"] = "OTHER"
        detail = text.strip()
        old_detail = state["customer_reason_detail"]
        if not old_detail:
            state["customer_reason_detail"] = detail
        elif detail.lower() not in old_detail.lower():
            state["customer_reason_detail"] = f"{old_detail}; later added: {detail}"[-400:]

    # Keep useful later context (rent, eviction, money management, etc.) so
    # the model does not forget the real situation or invent a different one.
    if (
        allow_reason
        and state["verified"]
        and state["customer_reason"] is not None
        and len(t.split()) >= 4
        and not has_yes_no_only(t)
        and not contains_any_phrase(t, ("pay today", "pay in", "pay after", "promise to pay"))
        and extract_requested_days(t) is None
        and not contains_any_phrase(t, ("extension", "more day", "need time", "ptp", "payment arrangement"))
    ):
        detail = text.strip()
        old_detail = state["customer_reason_detail"] or ""
        if detail.lower() not in old_detail.lower():
            state["customer_reason_detail"] = f"{old_detail}; later added: {detail}"[-400:].lstrip("; ")

    # ── Hard refusals ─────────────────────────────────
    for kw in ("not paying", "won't pay", "will not pay", "don't call", "cannot pay", "can not pay", "cant pay", "can't pay"):
        if contains_phrase(t, kw):
            state["refusal_count"] += 1
            state["intent"] = "REFUSAL"

    # ── Time / extension request ──────────────────────
    time_kws = ["time", "days", "week", "extension", "baad", "kal", "parso", "thoda", "late"]
    if contains_any_phrase(t, time_kws) and state["intent"] not in ("REFUSAL",):
        state["intent"] = "NEEDS_TIME"

    # ── Payment commitment ────────────────────────────
    for kw in ("i will pay", "can pay", "pay after", "pay in", "promise to pay", "okay", "ok fine"):
        if state["intent"] != "REFUSAL" and contains_phrase(t, kw):
            state["intent"] = "PROMISE_TO_PAY"

    # ── Explicit "today" commitment (0 days) ──────────────────────────────
    # Guard against negations like "no i cannot pay today" — that's a
    # refusal of today, NOT a commitment to pay today.
    neg_words = ("no", "not", "nahi", "nahin", "cant", "cannot", "can't", "wont", "won't")
    negated = any(re.search(rf'\b{re.escape(w)}\b', t) for w in neg_words)
    if re.search(r'\btoday\b', t) and not negated:
        state["requested_extension_days"] = 0

    # ── Parse explicit "N day(s)" request (drives the actual deadline) ────────
    requested_days = extract_requested_days(t)
    if requested_days is not None:
        state["requested_extension_days"] = requested_days

    # ── Parse amount (only if customer explicitly states one) ────────────────
    am = re.search(r'\b\d{3,6}\b', text)
    if am:
        amount = int(am.group())
        if amount > 100:
            state["ptp_amount"] = amount


# =====================================================
# BUSINESS RULES
# =====================================================

def evaluate_rules() -> None:
    # ── 1. Identity first ─────────────────────────────
    if state["stage"] == "IDENTITY_RECHECK":
        return
    if not state["verified"]:
        state["stage"] = "VERIFY_IDENTITY"
        return

    # ── 2. Already confirmed → lock to CLOSING ────────
    if state["ptp_confirmed"]:
        state["stage"] = "CLOSING"
        return

    if state["stage"] == "PTP_RECHECK" and state["intent"] != "PROMISE_TO_PAY":
        return

    # ── 3. Understand the reason briefly, then move to a resolution ─────────
    if state["customer_reason"] is None:
        state["stage"] = "PAYMENT_DISCUSSION"
        return

    if (
        state["intent"] is None
        and state["struggle_turns"] < 2
    ):
        state["stage"] = "PAYMENT_DISCUSSION"
        return

    # ── 4. Hard refusal cap ───────────────────────────
    if state["refusal_count"] >= 4:
        state["needs_escalation"]  = True
        state["escalation_reason"] = "MULTIPLE_REFUSALS"
        state["stage"] = "ESCALATION"
        return

    # ── 5. Customer said they'll pay without us asking → close ───────────────
    if state["intent"] == "PROMISE_TO_PAY" and not state["asked_today_payment"]:
        days = state["requested_extension_days"] if state["requested_extension_days"] is not None else lead["max_ptp_extension"]
        state["ptp_date"]   = compute_due_date(days)
        state["ptp_amount"] = state["ptp_amount"] or lead["due_amount"]
        state["stage"] = "PTP_CONFIRMATION"
        return

    # ── 6. Ask if they can pay TODAY before offering PTP ─────────────────────
    if not state["asked_today_payment"]:
        state["stage"] = "ASK_TODAY"
        return

    # ── 7. They said yes to paying today → close ─────────────────────────────
    if state["asked_today_payment"] and not state["today_payment_refused"]:
        if state["intent"] == "PROMISE_TO_PAY":
            # Default to TODAY (0 days) since that's literally what was asked —
            # unless the customer explicitly named a different day-count.
            days = state["requested_extension_days"] if state["requested_extension_days"] is not None else 0
            state["ptp_date"]   = compute_due_date(days)
            state["ptp_amount"] = state["ptp_amount"] or lead["due_amount"]
            state["stage"] = "PTP_CONFIRMATION"
            return

    # ── 8. PTP accepted → date reflects what was actually agreed ──────────────
    if state["intent"] == "PROMISE_TO_PAY" and state["ptp_offered_days"] is not None:
        days = state["requested_extension_days"] if state["requested_extension_days"] is not None else state["ptp_offered_days"]
        state["ptp_date"] = compute_due_date(days)
        if state["ptp_amount"] is None:
            state["stage"] = "PTP_CAPTURE"
        else:
            state["stage"] = "PTP_CONFIRMATION"
        return

    # ── 9. Customer asked for MORE days than allowed → NEGOTIATE ─────────────
    over_limit = (
        state["requested_extension_days"] is not None and
        state["requested_extension_days"] > lead["max_ptp_extension"]
    )
    if over_limit or state["stage"] == "NEGOTIATE":
        if state["last_negotiation_turn"] != state["turn_id"]:
            state["last_negotiation_turn"] = state["turn_id"]
            if state["negotiate_attempts"] >= MAX_NEGOTIATE_ATTEMPTS:
                state["needs_escalation"]  = True
                state["escalation_reason"] = "PTP_EXTENSION_LIMIT_EXCEEDED"
                state["stage"] = "ESCALATION"
            else:
                state["negotiate_attempts"] += 1
                state["stage"] = "NEGOTIATE"
        else:
            state["stage"] = "NEGOTIATE"
        return

    # ── 10. Offer PTP (refused today / needs time / hardship) ────────────────
    if state["today_payment_refused"] or state["intent"] == "NEEDS_TIME" or state["hardship_flagged"]:
        if state["ptp_offered_days"] is None:
            state["stage"] = "PTP_OFFER"
            return
        # PTP already offered & accepted — date reflects what was agreed
        days = state["requested_extension_days"] if state["requested_extension_days"] is not None else state["ptp_offered_days"]
        state["ptp_date"]   = compute_due_date(days)
        state["ptp_amount"] = state["ptp_amount"] or lead["due_amount"]
        state["stage"] = "PTP_CONFIRMATION"
        return

    # ── 11. Default ───────────────────────────────────
    state["stage"] = "PAYMENT_DISCUSSION"


# =====================================================
# PROMPT
# =====================================================

def build_history_summary() -> str:
    """
    One-line summary of where the call stands so far, built from `state`.
    This replaces feeding the model a growing raw transcript — everything
    that actually matters (reason, refusals, PTP status, negotiation
    progress) is already tracked in state, so there's no need to re-send
    prior turns verbatim. This is what keeps the prompt flat instead of
    growing every turn.
    """
    bits = []
    if state["customer_reason_detail"]:
        bits.append(f"customer already gave reason: {state['customer_reason_detail']}")
    if state["asked_today_payment"]:
        bits.append(
            "already asked if they can pay today, customer "
            + ("refused" if state["today_payment_refused"] else "responded positively")
        )
    if state["empathy_turns"] > 0:
        bits.append(f"{state['empathy_turns']} empathy/problem-focused turn(s) already used")
    if state["ptp_offered_days"] is not None:
        bits.append(f"a {state['ptp_offered_days']}-day PTP has already been offered/accepted")
    if state["negotiate_attempts"] > 0:
        bits.append(f"negotiated on the day-count {state['negotiate_attempts']} time(s)")
    if state["refusal_count"] > 0:
        bits.append(f"{state['refusal_count']} hard refusal(s) recorded")
    return "; ".join(bits) if bits else "call just started, no prior context yet"


def build_prompt(off_script_detail: str = "") -> str:
    ptp_max  = lead["max_ptp_extension"]
    offer_days = current_ptp_offer_days()
    offer_date = compute_due_date(offer_days)
    reason   = state.get("customer_reason") or "not stated"
    reason_detail = state.get("customer_reason_detail") or "not stated"

    off_script_block = ""
    if off_script_detail:
        off_script_block = f"""
OFF-SCRIPT SIDE QUESTION
  → Customer asked something outside the collection flow.
  → Answer it in ONE short sentence using ONLY this fact: "{off_script_detail}"
  → Then immediately return to the current stage's question — no re-introduction.
  → Total response still within 40 words.
"""

    # ── One instruction block per stage. ONLY the current stage's block is
    # sent to the model — previously ALL stages were sent every turn, which
    # was the single biggest contributor to prompt size (~700 tokens, most
    # of it instructions for stages the conversation isn't even in).
    stage_blocks = {
        "VERIFY_IDENTITY": f"Ask whether this is {lead['customer_name']}.",
        "PAYMENT_DISCUSSION": (
            f"Do not introduce yourself. If reason is unknown, mention overdue EMI ₹{lead['due_amount']} and ask its cause. "
            f"Otherwise warmly reflect '{reason_detail}' and ask how they are managing or which expense pressures them. "
            "Do not repeat the cause, invent facts, suggest loans, or ask housing/personal details."
        ),
        "ASK_TODAY": (
            f"Warmly acknowledge '{reason_detail}', then gently ask only whether they can clear ₹{lead['due_amount']} today. "
            "Do not ask hardship/medical details or mention PTP."
        ),
        "PTP_OFFER": (
            f"Briefly acknowledge '{reason_detail}'. Offer exactly {offer_days} day(s), due {offer_date}, "
            "and ask whether they accept. Never ask them to choose a date."
        ),
        "NEGOTIATE": (
            f"They requested {state['requested_extension_days']} days; maximum is {ptp_max}, due {FIXED_PTP_DATE}. "
            "State that limit, briefly warn of possible late fees/CIBIL impact, and ask if they accept it. "
            "Do not revisit the reason or promise another plan."
        ),
        "PTP_CAPTURE": f"Ask only whether they confirm ₹{lead['due_amount']}; date is {state['ptp_date'] or FIXED_PTP_DATE}.",
        "PTP_RECHECK": (
            f"They did not confirm ₹{state['ptp_amount'] or lead['due_amount']} by "
            f"{state['ptp_date'] or FIXED_PTP_DATE}. Ask their single concern with amount or date; do not close."
        ),
        "ESCALATION": f"Politely say the {ptp_max}-day limit cannot be exceeded and the case will go to a senior. Ask nothing.",
    }

    current_stage_block = stage_blocks.get(state["stage"], "")

    return f"""
You are Priya, a warm Indian NBFC collections agent.
Stage={state['stage']}; customer={lead['customer_name']}; due=₹{lead['due_amount']}; reason={reason_detail}; progress={build_history_summary()}.
{off_script_block}
CURRENT TASK:
{current_stage_block}
RULES: Maximum 35 words and exactly ONE question (zero in ESCALATION). Never request a date, contacts, proof, medical/personal details, or invent facts/amounts. Never repeat a known reason. Identity denial overrides payment. Be natural, kind, and non-repetitive.
"""


# =====================================================
# LLM
# =====================================================

def ns_to_s(ns) -> float:
    """Ollama reports duration fields in nanoseconds."""
    return (ns or 0) / 1_000_000_000


def warm_up_model() -> None:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Warm up. Reply with ok."}],
        "stream": False,
        "options": {**OLLAMA_OPTIONS, "num_predict": 1},
        "keep_alive": OLLAMA_KEEP_ALIVE,
    }

    print(f"\nLoading {MODEL} in Ollama, please wait...")
    try:
        start = time.time()
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        elapsed = time.time() - start
        print(f"Model ready in {elapsed:.2f}s.")
    except requests.RequestException as exc:
        print(f"Warning: model warmup failed ({exc}). Continuing anyway.")


def llm_response(user_message: str, off_script_detail: str = "") -> str:
    messages = [{"role": "system", "content": build_prompt(off_script_detail)}]

    # ── Only the single most recent line is carried forward, for tone
    # continuity (so the model doesn't repeat itself word-for-word).
    # Everything else that matters — reason, refusals, PTP status,
    # negotiation count — is already in build_prompt()'s "Progress so far"
    # line via `state`. Previously `history[-6:]` re-sent up to 3 full
    # turns every call, which is why the payload kept growing turn over
    # turn. Now the payload stays roughly flat for the whole call.
    if history:
        messages.append(history[-1])

    messages.append({"role": "user", "content": user_message})

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "options": OLLAMA_OPTIONS,
        "keep_alive": OLLAMA_KEEP_ALIVE,
    }

    if DEBUG:
        approx_chars = sum(len(m["content"]) for m in messages)
        print("\n" + "▓" * 50)
        print(f"  OUTGOING PAYLOAD  (~{approx_chars} chars ≈ {approx_chars // 4} tokens, rough estimate)")
        print("▓" * 50)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        print("▓" * 50)

    raw = {}
    raw_events = []
    chunks = []
    first_token_at = None
    printed_priya = False

    try:
        wall_start = time.time()
        with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=120) as response:
            response.raise_for_status()

            print("\nPriya:\n", end="", flush=True)
            printed_priya = True

            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue

                event = json.loads(line)
                if DEBUG:
                    raw_events.append(event)

                token = event.get("message", {}).get("content", "")
                if token:
                    if first_token_at is None:
                        first_token_at = time.time()
                    chunks.append(token)
                    print(token, end="", flush=True)

                if event.get("done"):
                    raw = event

        wall_end = time.time()
        print()

        answer = "".join(chunks).strip()
        if not answer:
            raise ValueError("Ollama stream did not include message.content")
    except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
        answer = "I'm sorry, there is a temporary system issue. Please try again in a moment."
        if not printed_priya:
            print("\nPriya:\n", end="", flush=True)
        print(answer)
        speak_text_live(answer)
        if DEBUG:
            print(f"\nLLM request failed: {exc}")
        history.append({"role": "user",      "content": user_message})
        history.append({"role": "assistant", "content": answer})
        return answer

    wall_latency = wall_end - wall_start

    # ── Ollama's own internal timing breakdown (nanoseconds → seconds) ───────
    total_dur       = ns_to_s(raw.get("total_duration"))
    load_dur        = ns_to_s(raw.get("load_duration"))
    prompt_eval_dur = ns_to_s(raw.get("prompt_eval_duration"))
    eval_dur        = ns_to_s(raw.get("eval_duration"))
    prompt_tokens   = raw.get("prompt_eval_count", 0)
    output_tokens   = raw.get("eval_count", 0)

    tok_per_sec = (output_tokens / eval_dur) if eval_dur > 0 else 0
    ttft = (first_token_at - wall_start) if first_token_at is not None else wall_latency

    print(
        f"⏱ Latency: first token {ttft:.2f}s | total {wall_latency:.2f}s | "
        f"load {load_dur:.2f}s | prompt {prompt_eval_dur:.2f}s/{prompt_tokens} tok | "
        f"output {eval_dur:.2f}s/{output_tokens} tok | {tok_per_sec:.1f} tok/s"
    )
    speak_text_live(answer)

    if DEBUG:
        print("\n" + "═" * 50)
        print("  LATENCY BREAKDOWN")
        print("═" * 50)
        print(f"  wall-clock round trip : {wall_latency:.2f}s")
        if first_token_at is not None:
            print(f"  time to first token   : {(first_token_at - wall_start):.2f}s")
        print(f"  ollama total_duration : {total_dur:.2f}s")
        print(f"    model load          : {load_dur:.2f}s   ← non-zero = model reloaded into memory")
        print(f"    prompt eval         : {prompt_eval_dur:.2f}s  ({prompt_tokens} prompt tokens)")
        print(f"    generation (eval)   : {eval_dur:.2f}s  ({output_tokens} output tokens, {tok_per_sec:.1f} tok/s)")
        print(f"  network/overhead      : {(wall_latency - total_dur):.2f}s  ← wall_latency minus ollama total_duration")
        print("─" * 50)
        print("  RAW OLLAMA RESPONSE")
        print("─" * 50)
        print(json.dumps(raw_events or raw, indent=2, ensure_ascii=False))
        print("═" * 50)

    history.append({"role": "user",      "content": user_message})
    history.append({"role": "assistant", "content": answer})
    return answer


# =====================================================
# OPENING GREETING
# =====================================================

warm_up_model()

opening = (
    f"Hello, am I speaking with {lead['customer_name']}?\n"
    f"This is Priya calling from the collections team.\n"
    f"Could you confirm you are the account holder?\n"
)
print(f"\nPriya:\n{opening}")
speak_text_live(opening)

# =====================================================
# MAIN LOOP
# =====================================================

YES_WORDS = ("yes", "ok", "okay", "sure", "haan", "ha", "theek", "agree",
             "alright", "theek hai", "correct", "confirm")
NO_WORDS  = ("no", "nahi", "nhi", "na", "nope", "cant", "can't", "cannot", "can not", "wont", "won't", "not today", "not possible")


def has_yes(text: str) -> bool:
    return contains_any_phrase(text, YES_WORDS)


def has_no(text: str) -> bool:
    return contains_any_phrase(text, NO_WORDS)


while True:
    customer_input = input("\nCustomer: ").strip()

    if customer_input.lower() == "exit":
        break

    state["turn_id"] += 1
    lowered = customer_input.lower()

    # ── Identity safety gate: it runs before every collection rule ───────────
    # Once identity is questioned, no debt information is discussed until the
    # contradiction is resolved. A confirmed denial ends the call immediately.
    if state["stage"] == "IDENTITY_RECHECK":
        if has_yes(lowered):
            state["outcome"] = "WRONG_PARTY"
            reply = "Thank you for confirming. I’m sorry for the inconvenience. I’ll end the call now. Have a good day."
            print(f"\nPriya:\n{reply}")
            speak_text_live(reply)
            print("\n☎ CALL OUTCOME: Wrong party — no account details disclosed")
            break
        if has_no(lowered) or contains_any_phrase(
            lowered, ("i am rahul", "i'm rahul", "rahul speaking", "this is rahul")
        ):
            state["verified"] = True
            state["stage"] = state["identity_recheck_from_stage"] or "PAYMENT_DISCUSSION"
            state["identity_recheck_from_stage"] = None
            reply = "Thank you for clarifying. Let’s continue."
            print(f"\nPriya:\n{reply}")
            speak_text_live(reply)
            continue

        reply = f"I need to be certain: are you confirming that you are not {lead['customer_name']}?"
        print(f"\nPriya:\n{reply}")
        speak_text_live(reply)
        continue

    identity_status = classify_identity_statement(customer_input)

    if identity_status == "DENIED":
        state["identity_recheck_from_stage"] = (
            state["stage"] if state["stage"] != "VERIFY_IDENTITY" else None
        )
        state["verified"] = False
        state["stage"] = "IDENTITY_RECHECK"
        reply = f"Just to confirm, are you saying that you are not {lead['customer_name']}?"
        print(f"\nPriya:\n{reply}")
        speak_text_live(reply)
        continue

    if state["stage"] == "VERIFY_IDENTITY":
        if identity_status == "CONFIRMED":
            state["verified"] = True
            state["stage"] = "PAYMENT_DISCUSSION"
        else:
            reply = f"Could you please confirm whether you are {lead['customer_name']}?"
            print(f"\nPriya:\n{reply}")
            speak_text_live(reply)
            continue

    extract_information(customer_input, allow_reason=identity_status == "UNRELATED")

    # ── PTP_CONFIRMATION: this message IS the customer's confirm/deny ─────────
    # FIX: don't rely on YES_WORDS alone — extract_information() already
    # classified intent (e.g. "i can pay in 3 days" → PROMISE_TO_PAY) even
    # when no literal "yes" token is present. Trust that too.
    if state["stage"] == "PTP_CONFIRMATION" and state["ptp_date"] and state["ptp_amount"]:
        declined  = has_no(lowered)
        confirmed = (
            has_yes(lowered) or state["intent"] == "PROMISE_TO_PAY"
        ) and not declined

        if confirmed:
            state["ptp_confirmed"] = True
            evaluate_rules()   # → CLOSING

            print("\n" + "─" * 42)
            print(f"  STAGE            : {state['stage']}")
            print(f"  negotiate_attempts: {state['negotiate_attempts']}/{MAX_NEGOTIATE_ATTEMPTS}")
            print(f"  refusal_count    : {state['refusal_count']}")
            print("─" * 42)

            closing = (
                f"Thank you for confirming, Mr. {lead['customer_name']}. "
                f"We've noted your promise to pay ₹{state['ptp_amount']} by {state['ptp_date']}. "
                f"Have a good day!"
            )
            print(f"\nPriya:\n{closing}")
            speak_text_live(closing)
            print(f"\n✅ CALL OUTCOME: PTP Confirmed — {state['ptp_date']} | ₹{state['ptp_amount']}")
            break
        else:
            state["intent"] = None
            state["stage"] = "PTP_RECHECK"
            evaluate_rules()

            print("\n" + "─" * 42)
            print(f"  STAGE            : {state['stage']}")
            print(f"  ptp_date         : {state['ptp_date']} (fixed={FIXED_PTP_DATE})")
            print(f"  ptp_amount       : {state['ptp_amount']}")
            print(f"  negotiate_attempts: {state['negotiate_attempts']}/{MAX_NEGOTIATE_ATTEMPTS}")
            print(f"  refusal_count    : {state['refusal_count']}")
            print("─" * 42)

            llm_response(customer_input)
            state["last_prompt_stage"] = state["stage"]
            state["empathy_turns"] += 1
            continue

    # ── ASK_TODAY: register yes/no to paying today ────────────────────────────
    if state["stage"] == "ASK_TODAY" and state["last_prompt_stage"] == "ASK_TODAY":
        if has_no(lowered):
            state["asked_today_payment"] = True
            state["today_payment_refused"] = True
        elif has_yes(lowered) or state["intent"] == "PROMISE_TO_PAY":
            state["asked_today_payment"] = True
            state["intent"] = "PROMISE_TO_PAY"

    # ── PTP_OFFER: customer accepts the fixed-date offer (or names fewer days) ─
    elif state["stage"] == "PTP_OFFER" and state["last_prompt_stage"] == "PTP_OFFER":
        accepted = has_yes(lowered) and not has_no(lowered)
        requested_days = extract_requested_days(lowered)
        if requested_days is not None and requested_days <= lead["max_ptp_extension"]:
            accepted = True
        if accepted and state["ptp_offered_days"] is None:
            state["ptp_offered_days"] = current_ptp_offer_days()
            state["intent"]           = "PROMISE_TO_PAY"
            state["ptp_amount"]       = state["ptp_amount"] or lead["due_amount"]
            # ptp_date is computed by evaluate_rules() from requested_extension_days
            # (if the customer named a day-count) or ptp_offered_days otherwise.
        elif has_no(lowered):
            state["ptp_offer_refusals"] += 1
            state["stage"] = "NEGOTIATE"

    # ── NEGOTIATE: customer accepts ≤ max days ────────────────────────────────
    elif state["stage"] == "NEGOTIATE" and state["last_prompt_stage"] == "NEGOTIATE":
        accepted = has_yes(lowered)
        requested_days = extract_requested_days(lowered)
        if requested_days is not None and requested_days <= lead["max_ptp_extension"]:
            accepted = True
        if accepted:
            state["ptp_offered_days"] = lead["max_ptp_extension"]
            state["intent"]           = "PROMISE_TO_PAY"
            state["ptp_amount"]       = state["ptp_amount"] or lead["due_amount"]
            # Honor the customer's own number if they gave one this turn
            # (extract_information already parsed it into requested_extension_days);
            # only fall back to the negotiated max if they just said "yes".
            if state["requested_extension_days"] is None:
                state["requested_extension_days"] = lead["max_ptp_extension"]

    # ── PTP_CAPTURE: customer confirms amount ─────────────────────────────────
    elif state["stage"] == "PTP_CAPTURE" and state["last_prompt_stage"] == "PTP_CAPTURE":
        if has_yes(lowered):
            state["ptp_amount"] = state["ptp_amount"] or lead["due_amount"]
            # ptp_date was already correctly computed by evaluate_rules() when
            # this stage was entered — don't overwrite it here.

    elif state["stage"] == "PTP_RECHECK" and state["last_prompt_stage"] == "PTP_RECHECK":
        if state["intent"] == "PROMISE_TO_PAY":
            state["ptp_amount"] = state["ptp_amount"] or lead["due_amount"]
            if state["ptp_offered_days"] is None:
                state["ptp_offered_days"] = lead["max_ptp_extension"]

    evaluate_rules()

    # ── Detect off-script loan-detail question ────────────────────────────────
    detail = loan_detail_snippet() if is_off_script(customer_input) else ""

    # ── Debug ─────────────────────────────────────────────────────────────────
    print("\n" + "─" * 42)
    print(f"  STAGE            : {state['stage']}")
    print(f"  ptp_date         : {state['ptp_date']} (fixed={FIXED_PTP_DATE})")
    print(f"  ptp_amount       : {state['ptp_amount']}")
    print(f"  reason_detail    : {state['customer_reason_detail']}")
    print(f"  struggle_turns   : {state['struggle_turns']}/2")
    print(f"  negotiate_attempts: {state['negotiate_attempts']}/{MAX_NEGOTIATE_ATTEMPTS}")
    print(f"  refusal_count    : {state['refusal_count']}")
    if detail:
        print(f"  [off-script]     : loan detail injected")
    print("─" * 42)

    # PTP dates are business-critical, so render this offer deterministically.
    # This also avoids an LLM call (and its latency) for a simple date offer.
    if state["stage"] == "PTP_OFFER" and not detail:
        offer_days = current_ptp_offer_days()
        offer_date = compute_due_date(offer_days)
        day_label = "day" if offer_days == 1 else "days"
        reply = (
            f"I understand. I can offer a {offer_days}-{day_label} extension, "
            f"making the payment due on {offer_date}. Would you like to accept this arrangement?"
        )
        history.append({"role": "user", "content": customer_input})
        history.append({"role": "assistant", "content": reply})
        print(f"\nPriya:\n{reply}")
        print("⏱ Latency: template response <0.01s")
        speak_text_live(reply)
        state["last_prompt_stage"] = state["stage"]
        continue

    # ── FIX: PTP_CONFIRMATION question is fully templated — never let the
    # LLM generate it. This is the exact line the call outcome is logged
    # against, so it must not drift (e.g. relapsing into NEGOTIATE phrasing
    # just because the customer's message contained "3 days").
    if state["stage"] == "PTP_CONFIRMATION":
        amt = state["ptp_amount"] or lead["due_amount"]
        reply = (
            f"Just to confirm — you'll pay ₹{amt} by {state['ptp_date']}. "
            f"Is that correct?"
        )
        history.append({"role": "user",      "content": customer_input})
        history.append({"role": "assistant", "content": reply})
        print(f"\nPriya:\n{reply}")
        speak_text_live(reply)
        state["last_prompt_stage"] = state["stage"]
        continue

    reply = llm_response(customer_input, off_script_detail=detail)
    if state["stage"] == "PAYMENT_DISCUSSION" and state["customer_reason"] is not None:
        state["struggle_turns"] += 1
    if state["stage"] in ("ASK_TODAY", "PTP_RECHECK"):
        state["empathy_turns"] += 1
    state["last_prompt_stage"] = state["stage"]

    # ── Terminal: escalation ──────────────────────────────────────────────────
    if state["stage"] == "ESCALATION":
        print(f"\n📞 CALL OUTCOME: Escalated — {state['escalation_reason']}")
        break
