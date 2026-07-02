"""Deterministic EMI call policy for Priya.

The LLM should phrase the selected action, not decide business policy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

MAX_PTP_DAYS = 3

@dataclass
class PolicyDecision:
    action: str
    stage: str
    refusal_count: int
    ptp_days: int | None = None
    ptp_date: str | None = None
    reason: str = ""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _has_any(text: str, words: list[str]) -> bool:
    return any(word in text for word in words)


def extract_ptp_days(text: str) -> int | None:
    text = _norm(text)
    explicit = re.search(r"\b([0-9]+)\s*(din|day|days|दिन|दिवस|દિવસ)\b", text)
    if explicit:
        return max(0, int(explicit.group(1)))

    today_words = ["aaj", "today", "abhi", "आज", "आज ही", "આજે", "આજ", "आजच"]
    tomorrow_words = ["kal", "tomorrow", "कल", "કાલે", "उद्या"]
    two_day_words = [
        "two days", "2 days", "2 din", "2 दिन", "2 दिनों",
        "दो दिन", "दो दिनों", "दूसरे दिन", "परसों",
        "બે દિવસ", "બીજા દિવસે",
        "दोन दिवस", "परवा",
    ]
    three_day_words = [
        "three days", "3 days", "3 din", "3 दिन", "3 दिनों",
        "तीन दिन", "तीन दिनों",
        "ત્રણ દિવસ",
        "तीन दिवस",
    ]
    four_day_words = ["4 दिन", "4 days", "चार दिन", "चार दिनों", "ચાર દિવસ", "चार दिवस"]
    five_day_words = ["5 दिन", "5 days", "पांच दिन", "पाँच दिन", "પાંચ દિવસ", "पाच दिवस"]
    six_plus_words = [
        "6 दिन", "7 दिन", "6 days", "7 days", "छह दिन", "सात दिन",
        "છ દિવસ", "સાત દિવસ", "सहा दिवस", "सात दिवस",
        "week", "next week", "हफ्ते", "सप्ताह", "અઠવાડિયું", "आठवडा",
    ]

    if _has_any(text, today_words):
        return 0
    if _has_any(text, tomorrow_words):
        return 1
    if _has_any(text, two_day_words):
        return 2
    if _has_any(text, three_day_words):
        return 3
    if _has_any(text, four_day_words):
        return 4
    if _has_any(text, five_day_words):
        return 5
    if _has_any(text, six_plus_words):
        return 7
    return None


def is_agreement(text: str) -> bool:
    text = _norm(text)
    return _has_any(text, [
        "yes", "haan", "han", "ha", "ok", "okay", "sure",
        "हाँ", "हां", "ठीक", "बोलो", "बोलिए",
        "હા", "બરાબર", "બોલો",
        "हो", "ठीक", "बोला",
    ])


def is_negative(text: str) -> bool:
    text = _norm(text)
    return _has_any(text, [
        "no", "nahi", "nahin", "nhi", "cannot", "can't", "not possible",
        "नहीं", "नही", "ना", "न कर", "नहीं कर", "नहीं हो",
        "ના", "નથી", "નહીં",
        "नाही", "होणार नाही", "करू शकत नाही",
    ])


def is_identity_question(text: str) -> bool:
    text = _norm(text)
    return _has_any(text, [
        "who", "kaun", "कौन", "कौन बोल", "आप कौन",
        "કોણ", "તમે કોણ",
        "कोण", "तुम्ही कोण",
    ])


def is_short_today_payment(text: str) -> bool:
    text = _norm(text)
    return _has_any(text, [
        "30 min", "30 minutes", "thirty minutes", "half hour", "half an hour",
        "1 hr", "1 hour", "one hour", "in an hour",
        "aadha ghanta", "adhe ghante", "ek ghanta", "ek ghante",
        "30 मिनट", "तीस मिनट", "आधा घंटा", "आधे घंटे", "एक घंटा", "एक घंटे",
        "૩૦ મિનિટ", "અડધો કલાક", "એક કલાક",
        "३० मिनिट", "अर्धा तास", "एक तास",
    ])


def is_emi_detail_question(text: str) -> bool:
    text = _norm(text)
    detail_terms = [
        "detail", "details", "tell me", "explain",
        "बताओ", "बताएं", "बताएंगे", "बताना", "बताइए", "बताये", "बता दो",
        "डिटेल", "डीटेल", "पूरी जानकारी", "जानकारी", "समझाओ", "किस बात", "कौन सी emi",
        "કહો", "બતાવો", "વિગત", "ડિટેલ", "માહિતી",
        "माहिती", "तपशील", "सांगा",
    ]
    emi_terms = [
        "emi", "e m i", "ईएमआई", "इएमआई", "एमआई", "ई एम आई",
        "loan", "account", "balance", "outstanding", "amount",
        "लोन", "खाता", "अकाउंट", "बैलेंस", "बकाया", "राशि",
        "લોન", "એકાઉન્ટ", "બાકી", "રકમ",
        "कर्ज", "खाते", "बाकी", "रक्कम",
    ]
    context_terms = ["इसका", "इसके बारे", "इस emi", "इस ईएमआई", "this", "it", "about it"]
    return _has_any(text, detail_terms) and (_has_any(text, emi_terms) or _has_any(text, context_terms))


def _date_after(days: int, today: date | None = None) -> str:
    base = today or datetime.now().date()
    return (base + timedelta(days=days)).strftime("%d-%m-%Y")


def decide_next_action(state: dict, text: str, *, today: date | None = None) -> PolicyDecision:
    stage = state.get("stage", "permission")
    refusal_count = int(state.get("refusal_count", 0))
    ptp_days = extract_ptp_days(text)
    negative = is_negative(text)

    if stage == "permission":
        return PolicyDecision("ASK_PERMISSION", "due", refusal_count, reason="opening")

    if stage == "due":
        return PolicyDecision("ASK_TODAY", "ask_date", refusal_count, reason="permission_done")

    if stage == "ask_date":
        if is_short_today_payment(text):
            return PolicyDecision("TODAY_PAYMENT_CLOSING", "closed", refusal_count, reason="short_today_payment")
        if is_emi_detail_question(text):
            return PolicyDecision("EMI_DETAILS", "ask_date", refusal_count, reason="emi_detail_question")
        if negative and ptp_days == 0:
            return PolicyDecision("ASK_DATE", "ask_date", refusal_count, reason="cannot_pay_today")
        if negative and ptp_days is not None and ptp_days <= MAX_PTP_DAYS :
            return PolicyDecision("ASK_DATE", "ask_date", refusal_count, reason="negative_date_mention")
        if ptp_days is not None:
            if ptp_days <= MAX_PTP_DAYS:
                return PolicyDecision("CONFIRM_PTP", "confirmed", refusal_count, ptp_days, _date_after(ptp_days, today), "commitment_within_limit")
            refusal_count += 1
            return PolicyDecision("LIMIT_3_DAYS", "limit_3", refusal_count, reason="asked_more_than_3_days")
        if negative:
            return PolicyDecision("ASK_DATE", "ask_date", refusal_count, reason="cannot_pay_today")
        return PolicyDecision("ASK_DATE", "ask_date", refusal_count, reason="need_date")

    if stage == "limit_3":
        if is_short_today_payment(text):
            return PolicyDecision("TODAY_PAYMENT_CLOSING", "closed", refusal_count, reason="short_today_payment")
        if is_emi_detail_question(text):
            return PolicyDecision("EMI_DETAILS", "limit_3", refusal_count, reason="emi_detail_question")
        if negative:
            refusal_count += 1
            if refusal_count >= 2:
                return PolicyDecision("FORWARD_SENIOR", "forwarded", refusal_count, reason="repeated_refusal")
            return PolicyDecision("SECOND_REFUSAL", "limit_3", refusal_count, reason="first_refusal_after_limit")
        if ptp_days is not None and ptp_days <= MAX_PTP_DAYS:
            return PolicyDecision("CONFIRM_PTP", "confirmed", refusal_count, ptp_days, _date_after(ptp_days, today), "accepted_within_limit")
        if ptp_days is not None and ptp_days > MAX_PTP_DAYS:
            refusal_count += 1
            if refusal_count >= 2:
                return PolicyDecision("FORWARD_SENIOR", "forwarded", refusal_count, reason="repeated_refusal")
            return PolicyDecision("SECOND_REFUSAL", "limit_3", refusal_count, reason="first_refusal_after_limit")
        return PolicyDecision("LIMIT_3_DAYS", "limit_3", refusal_count, reason="unclear_after_limit")

    if stage in {"confirmed", "forwarded", "closed"}:
        return PolicyDecision("CALL_CLOSING", stage, refusal_count, reason="terminal")

    return PolicyDecision("ASK_PERMISSION", "due", refusal_count, reason="fallback")
