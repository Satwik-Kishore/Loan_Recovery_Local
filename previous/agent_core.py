"""Loan-recovery conversation core.

This is the browser-safe version of the original v1.py state machine: no
input(), no local speaker, no FastAPI imports.  Web/API/CLI layers call the
session methods here.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Optional

import requests

from config import AGENT_RESPONSE_LANGUAGE, DATA_FILE
from llm_core import OllamaClient

YES_WORDS = ("yes", "ok", "okay", "sure", "haan", "ha", "theek", "agree", "alright", "theek hai", "correct", "confirm")
NO_WORDS = ("no", "nahi", "nhi", "na", "nope", "cant", "can't", "cannot", "can not", "wont", "won't", "not today", "not possible")
NEED_TIME_PATTERNS = (
    "need time", "more time", "some time", "extra time", "few days", "in two days",
    "in 2 days", "after two days", "after 2 days", "extension", "later",
    "baad", "samay", "time chahiye", "વખત", "સમય", "वेळ", "समय",
)
MAX_NEGOTIATE_ATTEMPTS = 1
STT_ERROR_TOKEN = "__STT_ERROR__"


def contains_phrase(text: str, phrase: str) -> bool:
    pattern = r"(?<!\w)" + re.escape(phrase).replace(r"\ ", r"\s+") + r"(?!\w)"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def contains_any_phrase(text: str, phrases) -> bool:
    return any(contains_phrase(text, phrase) for phrase in phrases)


def has_yes_no_only(text: str) -> bool:
    return text.strip().lower() in {"yes", "no", "ok", "okay", "haan", "nahi", "nope"}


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


def normalize_customer(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize incoming lead data to the keys expected by the policy core."""
    c = dict(raw or {})
    first_name = _clean_str(c.get("first_name") or c.get("customer_name") or c.get("name"), "Customer")
    due_amount = _as_int(c.get("due_amount") or c.get("installment_amount") or c.get("emi_amount"), 0)
    max_ext = _as_int(c.get("Max_ptp_extension") or c.get("max_ptp_extension"), 3)
    c["first_name"] = first_name
    c["customer_name"] = _clean_str(c.get("customer_name"), first_name)
    c["account_number"] = _clean_str(c.get("account_number"), _clean_str(c.get("title"), ""))
    c["loan_id"] = c.get("loan_id") or c.get("loanId") or c.get("id") or 0
    c["due_amount"] = due_amount
    c["installment_amount"] = _as_int(c.get("installment_amount"), due_amount) or due_amount
    c["Max_ptp_extension"] = max(0, max_ext)
    c["max_ptp_extension"] = max(0, max_ext)
    c["PTP_bucket"] = str(_as_int(c.get("PTP_bucket"), 0))
    c["phone_number"] = _clean_str(c.get("phone_number") or c.get("phone") or c.get("mobile"), "")
    return c


def load_customers(data_file: str | Path = DATA_FILE) -> list[dict[str, Any]]:
    path = Path(data_file) 
    if not path.exists():
        return [
            normalize_customer(
                {
                    "account_number": "TECLOAN1001",
                    "customer_name": "Rahul Patel",
                    "first_name": "Rahul",
                    "due_amount": 2500,
                    "installment_amount": 2500,
                    "max_ptp_extension": 3,
                    "loan_id": 701,
                }
            )
        ]
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        rows = data.get("customers") or data.get("data") or [data]
    else:
        rows = data
    return [normalize_customer(x) for x in rows if isinstance(x, dict)]


def make_session(index: int = 0, data_file: str | Path = DATA_FILE) -> "RecoveryAgentSession":
    customers = load_customers(data_file)
    index = max(0, min(index, len(customers) - 1))
    return RecoveryAgentSession(customers[index], all_customers=customers, customer_index=index, data_file=data_file)


class RecoveryAgentSession:
    def __init__(
        self,
        customer: dict[str, Any],
        *,
        all_customers: Optional[list[dict[str, Any]]] = None,
        customer_index: int = 0,
        data_file: str | Path = DATA_FILE,
        llm: Optional[OllamaClient] = None,
    ) -> None:
        self.customer = normalize_customer(customer)
        self.all_customers = all_customers
        self.customer_index = customer_index
        self.data_file = Path(data_file)
        self.llm = llm or OllamaClient()
        self.history: list[dict[str, str]] = []
        self.events: list[dict[str, Any]] = []
        self.closed = False
        self.state = self._initial_state()

    @property
    def lead(self) -> dict[str, Any]:
        return self.customer

    @property
    def customer_name(self) -> str:
        return self.lead.get("customer_name") or self.lead.get("first_name") or "Customer"

    @property
    def due_amount(self) -> int:
        return _as_int(self.lead.get("due_amount"), 0)

    @property
    def max_ptp_extension(self) -> int:
        return _as_int(self.lead.get("Max_ptp_extension") or self.lead.get("max_ptp_extension"), 3)

    @property
    def fixed_ptp_date(self) -> str:
        return self.compute_due_date(self.max_ptp_extension)

    @property
    def today_date(self) -> str:
        return datetime.now().strftime("%Y-%m-%d")

    def _initial_state(self) -> dict[str, Any]:
        return {
            "stage": "VERIFY_IDENTITY",
            "verified": False,
            "identity_recheck_from_stage": None,
            "intent": None,
            "hardship_flagged": False,
            "customer_reason": None,
            "customer_reason_detail": None,
            "empathy_turns": 0,
            "struggle_turns": 0,
            "ptp_date": None,
            "ptp_amount": None,
            "ptp_offer_presented_days": None,
            "ptp_offer_presented_date": None,
            "ptp_offered_days": None,
            "asked_today_payment": False,
            "today_payment_refused": False,
            "today_refusal_reason_requested": False,
            "context_followups_remaining": 0,
            "requested_extension_days": None,
            "negotiate_attempts": 0,
            "last_negotiation_turn": None,
            "turn_id": 0,
            "ptp_offer_refusals": 0,
            "refusal_count": 0,
            "last_prompt_stage": None,
            "needs_escalation": False,
            "escalation_reason": None,
            "ptp_confirmed": False,
            "outcome": None,
        }

    def _event(self, event: str, **data: Any) -> None:
        self.events.append({"event": event, "ts": time.time(), **data})

    def _state(self) -> dict[str, Any]:
        return dict(self.state)

    def start(self) -> dict[str, Any]:
        opening = (
            f"Hello, am I speaking with {self.customer_name}? "
            "This is Priya calling from the EMI club.  8 "
            "Could you confirm you are the account holder?"
        )
        self.history.append({"role": "assistant", "content": opening})
        self._event("call_started", stage=self.state["stage"], bot_text=opening)
        return {"bot_text": opening, "state": self._state(), "events": self.events, "should_end_call": False}

    def stop(self) -> dict[str, Any]:
        self.closed = True
        self.state["outcome"] = self.state.get("outcome") or "STOPPED_BY_USER"
        self._event("session_stopped_by_user", outcome=self.state["outcome"])
        return {"bot_text": "", "state": self._state(), "events": self.events, "outcome": self.state["outcome"], "should_end_call": True}

    def compute_due_date(self, days) -> str:
        days = max(0, min(int(days), self.max_ptp_extension))
        return (datetime.now() + timedelta(days=days)).strftime("%Y-%m-%d")

    def date_label(self, iso_date: str | None) -> str:
        if not iso_date:
            return "the agreed date"
        if iso_date == self.today_date:
            return "today"
        if iso_date == self.compute_due_date(1):
            return "tomorrow"
        return iso_date

    def likely_payment_reason(self, text: str) -> bool:
        t = text.lower()
        reason_words = (
            "salary", "job", "income", "money", "fund", "cash", "payment", "pay",
            "financial", "finance", "business", "loss", "rent", "expense", "medical",
            "hospital", "accident", "family", "emergency", "delay", "late", "problem",
            "issue", "struggle", "unable", "cannot", "can't", "short", "bank", "account",
            "emi", "loan", "debt", "work", "client", "customer", "transfer",
        )
        return any(contains_phrase(t, word) for word in reason_words)

    def current_ptp_offer_days(self) -> int:
        requested = self.state.get("requested_extension_days")
        if requested is not None and 0 < requested <= self.max_ptp_extension:
            return requested
        return self.max_ptp_extension

    def has_yes(self, text: str) -> bool:
        return contains_any_phrase(text, YES_WORDS)

    def has_no(self, text: str) -> bool:
        return contains_any_phrase(text, NO_WORDS)

    def has_need_time(self, text: str) -> bool:
        t = text.lower()
        return contains_any_phrase(t, NEED_TIME_PATTERNS) or self.extract_requested_days(t) is not None

    def extract_requested_days(self, text: str) -> int | None:
        t = text.lower()
        word_days = {"one": 1, "two": 2, "three": 3}
        word_match = re.search(r"\b(one|two|three)\s+(?:more\s+)?(?:working\s+)?days?\b", t)
        if word_match:
            return word_days[word_match.group(1)]
        payment_match = re.search(r"\b(?:i\s+)?(?:can|will|would|could)?\s*pay\s+(?:after|in|within)\s+(\d+)\s*(?:working\s*)?days?\b", t)
        if payment_match:
            return int(payment_match.group(1))
        matches = [int(m.group(1)) for m in re.finditer(r"(\d+)\s*(?:more\s+)?(?:working\s*)?days?", t)]
        if not matches:
            return None
        under_policy = [days for days in matches if days <= self.max_ptp_extension]
        return under_policy[-1] if under_policy else matches[-1]

    def extract_payment_date(self, text: str) -> str | None:
        t = text.lower()
        today = datetime.now().date()
        iso_match = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", t)
        if iso_match:
            try:
                return datetime(*map(int, iso_match.groups())).strftime("%Y-%m-%d")
            except ValueError:
                return None
        months = {
            "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
            "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7,
            "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
            "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
        }
        month_names = "|".join(months)
        dated = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({month_names})(?:\s+(20\d{{2}}))?\b", t)
        if not dated:
            dated = re.search(rf"\b({month_names})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(20\d{{2}}))?\b", t)
            if dated:
                month_name, day_text, year_text = dated.groups()
            else:
                month_name = day_text = year_text = None
        else:
            day_text, month_name, year_text = dated.groups()
        if day_text and month_name:
            year = int(year_text) if year_text else today.year
            try:
                candidate = datetime(year, months[month_name], int(day_text)).date()
                if not year_text and candidate < today:
                    candidate = datetime(year + 1, months[month_name], int(day_text)).date()
                return candidate.isoformat()
            except ValueError:
                return None
        if contains_any_phrase(t, ("pay on", "payment on", "will pay", "can pay", "by the", "on the")):
            bare = re.search(r"\b(?:on|by)\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)\b", t)
            if bare:
                day = int(bare.group(1))
                for month_offset in (0, 1):
                    month = today.month + month_offset
                    year = today.year + (month - 1) // 12
                    month = (month - 1) % 12 + 1
                    try:
                        candidate = datetime(year, month, day).date()
                    except ValueError:
                        continue
                    if candidate >= today:
                        return candidate.isoformat()
        return None

    def payment_date_within_policy(self, iso_date: str | None) -> bool:
        return bool(iso_date and self.today_date <= iso_date <= self.fixed_ptp_date)

    def classify_identity_statement(self, text: str) -> str:
        t = text.strip().lower()
        denial_phrases = ("not rahul", "not mr rahul", "wrong person", "wrong number", "rahul is not here", "this isn't rahul", "this is not rahul", "i am not him", "i'm not him")
        confirmation_phrases = ("i am rahul", "i'm rahul", "rahul speaking", "this is rahul")
        first = str(self.lead.get("first_name") or "").lower()
        full = str(self.customer_name).lower()
        if first and f"not {first}" in t:
            return "DENIED"
        if full and f"not {full}" in t:
            return "DENIED"
        if contains_any_phrase(t, denial_phrases):
            return "DENIED"
        if contains_any_phrase(t, confirmation_phrases) or (first and contains_phrase(t, f"i am {first}")):
            return "CONFIRMED"
        if self.state["stage"] == "VERIFY_IDENTITY":
            if self.has_yes(t):
                return "CONFIRMED"
            if self.has_no(t):
                return "DENIED"
        identity_related = self.state["stage"] == "VERIFY_IDENTITY" or contains_any_phrase(t, ("account holder", "wrong person", "wrong number")) or (first and first in t)
        if not identity_related:
            return "UNRELATED"
        return self.llm.classify_identity(text) or "UNCLEAR"

    def extract_information(self, text: str, allow_reason: bool = True) -> None:
        s = self.state
        t = text.lower()
        previous_reason = s.get("customer_reason")
        current_inability_reason_provided = False
        negated = any(re.search(rf"\b{re.escape(w)}\b", t) for w in ("no", "not", "nahi", "nahin", "cant", "cannot", "can't", "wont", "won't"))
        explicit_today_refusal = re.search(r"\btoday\b", t) and negated and contains_any_phrase(t, ("pay", "clear", "payment", "possible"))
        if contains_any_phrase(t, ("forgot", "forgotten", "slipped my mind", "yaad nahi", "bhool gaya", "bhul gaya")):
            s["customer_reason"] = "FORGOT_PAYMENT"
            s["customer_reason_detail"] = text.strip()
            s["context_followups_remaining"] = 0
        for kw in ("hospital", "hospitalised", "hospitalized", "medical", "accident", "job loss", "lost job", "emergency"):
            if (kw in t if kw.startswith("hospital") else contains_phrase(t, kw)):
                s["hardship_flagged"] = True
                current_inability_reason_provided = True
                s["customer_reason"] = "HARDSHIP"
                s["customer_reason_detail"] = s["customer_reason_detail"] or text.strip()
                if previous_reason != "HARDSHIP":
                    s["context_followups_remaining"] = 2
        if contains_phrase(t, "salary") and not s["hardship_flagged"]:
            current_inability_reason_provided = True
            s["customer_reason"] = "SALARY_DELAY"
            s["customer_reason_detail"] = s["customer_reason_detail"] or text.strip()
            if previous_reason != "SALARY_DELAY":
                s["context_followups_remaining"] = 2
        financial_words = ("money", "financial", "finance", "fund", "cash", "income", "job", "rent", "expense", "business", "loss", "bank")
        if contains_any_phrase(t, financial_words) and s["customer_reason"] not in {"HARDSHIP", "SALARY_DELAY"}:
            current_inability_reason_provided = True
            s["customer_reason"] = "FINANCIAL"
            s["customer_reason_detail"] = s["customer_reason_detail"] or text.strip()
            if previous_reason != "FINANCIAL":
                s["context_followups_remaining"] = 2
        if allow_reason and not explicit_today_refusal and s["stage"] not in {"VERIFY_IDENTITY", "IDENTITY_RECHECK"} and s["verified"] and s["customer_reason"] is None and len(t.split()) >= 4 and not has_yes_no_only(t) and self.likely_payment_reason(t):
            s["customer_reason"] = "OTHER"
            s["customer_reason_detail"] = text.strip()
        if allow_reason and s["verified"] and s["customer_reason"] is not None and len(t.split()) >= 4 and not has_yes_no_only(t) and self.extract_requested_days(t) is None:
            if not contains_any_phrase(t, ("pay today", "pay in", "pay after", "promise to pay", "extension", "more day", "need time", "ptp", "payment arrangement")):
                old = s["customer_reason_detail"] or ""
                if text.strip().lower() not in old.lower():
                    s["customer_reason_detail"] = f"{old}; later added: {text.strip()}"[-400:].lstrip("; ")
        for kw in ("not paying", "won't pay", "will not pay", "don't call", "cannot pay", "can not pay", "cant pay", "can't pay"):
            if contains_phrase(t, kw):
                s["refusal_count"] += 1
                s["intent"] = "REFUSAL"
        if (contains_any_phrase(t, ["days", "week", "extension", "baad", "kal", "parso", "thoda", "late"]) or self.has_need_time(t)) and s["intent"] != "REFUSAL":
            s["intent"] = "NEEDS_TIME"
        for kw in ("i will pay", "can pay", "pay after", "pay in", "promise to pay", "okay", "ok fine"):
            if s["intent"] != "REFUSAL" and contains_phrase(t, kw):
                s["intent"] = "PROMISE_TO_PAY"
        if explicit_today_refusal:
            s["asked_today_payment"] = True
            s["today_payment_refused"] = True
            if not current_inability_reason_provided:
                s["customer_reason"] = None
                s["customer_reason_detail"] = None
                s["context_followups_remaining"] = 0
                s["today_refusal_reason_requested"] = False
        if re.search(r"\btoday\b", t) and not negated:
            s["requested_extension_days"] = 0
        requested_days = self.extract_requested_days(t)
        if requested_days is not None:
            s["requested_extension_days"] = requested_days
        am = re.search(r"\b\d{3,6}\b", text)
        if am:
            amount = int(am.group())
            if amount > 100:
                s["ptp_amount"] = amount

    def evaluate_rules(self) -> None:
        s = self.state
        old_stage = s["stage"]
        if s["stage"] == "IDENTITY_RECHECK":
            return
        if not s["verified"]:
            s["stage"] = "VERIFY_IDENTITY"
        elif s["ptp_confirmed"]:
            s["stage"] = "CLOSING"
        elif s["stage"] == "PTP_RECHECK" and s["intent"] != "PROMISE_TO_PAY":
            if s["asked_today_payment"] and s["today_payment_refused"]:
                s["stage"] = "PTP_OFFER" if s["ptp_offer_presented_days"] is None else "NEGOTIATE"
        elif s["customer_reason"] is None:
            if s["today_payment_refused"]:
                s["today_refusal_reason_requested"] = True
                s["stage"] = "TODAY_REFUSAL_REASON"
            else:
                s["stage"] = "PAYMENT_DISCUSSION"
        elif s["stage"] == "TODAY_REFUSAL_REASON":
            s["stage"] = "PAYMENT_DISCUSSION" if s["context_followups_remaining"] > 0 else "PTP_OFFER"
        elif s["context_followups_remaining"] > 0:
            s["stage"] = "PAYMENT_DISCUSSION"
        elif s["refusal_count"] >= 4:
            s["needs_escalation"] = True
            s["escalation_reason"] = "MULTIPLE_REFUSALS"
            s["stage"] = "ESCALATION"
        elif s["intent"] == "PROMISE_TO_PAY" and not s["asked_today_payment"]:
            days = s["requested_extension_days"] if s["requested_extension_days"] is not None else self.max_ptp_extension
            s["ptp_date"] = self.compute_due_date(days)
            s["ptp_amount"] = s["ptp_amount"] or self.due_amount
            s["stage"] = "PTP_CONFIRMATION"
        elif not s["asked_today_payment"]:
            s["stage"] = "ASK_TODAY"
        elif s["asked_today_payment"] and not s["today_payment_refused"] and s["intent"] == "PROMISE_TO_PAY":
            days = s["requested_extension_days"] if s["requested_extension_days"] is not None else 0
            s["ptp_date"] = self.compute_due_date(days)
            s["ptp_amount"] = s["ptp_amount"] or self.due_amount
            s["stage"] = "PTP_CONFIRMATION"
        elif s["intent"] == "PROMISE_TO_PAY" and s["ptp_offered_days"] is not None:
            days = s["requested_extension_days"] if s["requested_extension_days"] is not None else s["ptp_offered_days"]
            s["ptp_date"] = self.compute_due_date(days)
            s["stage"] = "PTP_CONFIRMATION" if s["ptp_amount"] is not None else "PTP_CAPTURE"
        elif (s["requested_extension_days"] is not None and s["requested_extension_days"] > self.max_ptp_extension) or s["stage"] == "NEGOTIATE" or (s["ptp_offer_presented_days"] is not None and s["intent"] == "NEEDS_TIME"):
            if s["last_negotiation_turn"] != s["turn_id"]:
                s["last_negotiation_turn"] = s["turn_id"]
                if s["negotiate_attempts"] >= MAX_NEGOTIATE_ATTEMPTS:
                    s["needs_escalation"] = True
                    s["escalation_reason"] = "PTP_EXTENSION_LIMIT_EXCEEDED"
                    s["stage"] = "ESCALATION"
                else:
                    s["negotiate_attempts"] += 1
                    s["stage"] = "NEGOTIATE"
            else:
                s["stage"] = "NEGOTIATE"
        elif s["today_payment_refused"] or s["intent"] == "NEEDS_TIME" or s["hardship_flagged"]:
            s["stage"] = "PTP_OFFER" if s["ptp_offer_presented_days"] is None else "NEGOTIATE"
        else:
            s["stage"] = "PAYMENT_DISCUSSION"
        if old_stage != s["stage"]:
            self._event("stage_transition", from_stage=old_stage, to_stage=s["stage"])

    def is_off_script(self, text: str) -> bool:
        kws = ("loan detail", "account detail", "loan id", "account number", "loan amount", "emi amount", "loan number", "tell me about", "what is my", "balance", "principal", "interest", "outstanding")
        return any(kw in text.lower() for kw in kws)

    def loan_detail_snippet(self) -> str:
        return f"Loan ID {self.lead.get('loan_id')}, account {self.lead.get('account_number')}, overdue EMI ₹{self.due_amount}."

    def build_history_summary(self) -> str:
        s = self.state
        bits = []
        if s["customer_reason_detail"]:
            bits.append(f"customer already gave reason: {s['customer_reason_detail']}")
        if s["asked_today_payment"]:
            bits.append("already asked if they can pay today, customer " + ("refused" if s["today_payment_refused"] else "responded positively"))
        if s["ptp_offered_days"] is not None:
            bits.append(f"a {s['ptp_offered_days']}-day PTP has already been accepted")
        elif s["ptp_offer_presented_days"] is not None:
            bits.append(f"a {s['ptp_offer_presented_days']}-day PTP has already been offered but not accepted")
        if s["negotiate_attempts"] > 0:
            bits.append(f"negotiated on the day-count {s['negotiate_attempts']} time(s)")
        if s["refusal_count"] > 0:
            bits.append(f"{s['refusal_count']} hard refusal(s) recorded")
        return "; ".join(bits) if bits else "call just started, no prior context yet"

    def build_prompt(self, off_script_detail: str = "") -> str:
        s = self.state
        offer_days = self.current_ptp_offer_days()
        offer_date = self.compute_due_date(offer_days)
        reason_detail = s.get("customer_reason_detail") or "not stated"
        language_rule = (
            "Reply in the same language/script as the customer's latest message when you can."
            if AGENT_RESPONSE_LANGUAGE.lower() == "auto"
            else f"Reply in this locale/language: {AGENT_RESPONSE_LANGUAGE}."
        )
        off_script_block = ""
        if off_script_detail:
            off_script_block = f"""
OFF-SCRIPT SIDE QUESTION
Answer in ONE short sentence using ONLY this fact: "{off_script_detail}"
Then immediately return to the current stage's question.
"""
        stage_blocks = {
            "VERIFY_IDENTITY": f"Ask whether this is {self.customer_name}.",
            "PAYMENT_DISCUSSION": f"Reason category is {s.get('customer_reason') or 'unknown'} and the customer's words were '{reason_detail}'. Give one brief empathetic statement, then ask one context-specific follow-up. For financial issues ask about payment capacity or essential expenses; for medical hardship ask only generally about wellbeing or its payment impact. Never use a generic budgeting question. This is supportive turn {3 - min(2, s.get('context_followups_remaining', 0))} of 2.",
            "TODAY_REFUSAL_REASON": f"The customer has declined paying ₹{self.due_amount} today. Ask specifically why payment is not possible today. Do not offer an extension yet and do not repeat an earlier reason as the current reason.",
            "ASK_TODAY": f"Warmly acknowledge '{reason_detail}', then gently ask only whether they can clear ₹{self.due_amount} today. Do not mention PTP. This question must be asked only once.",
            "PTP_OFFER": f"Briefly acknowledge '{reason_detail}'. Offer exactly {offer_days} day(s), due {offer_date}, and ask whether they accept. Never ask them to choose a date.",
            "NEGOTIATE": f"The customer wants more time after the PTP offer. Maximum allowed extension is {self.max_ptp_extension} day(s), due {self.fixed_ptp_date}. Do not offer a new date and do not repeat the original offer as if it is new. State the policy limit and ask if they can accept this maximum.",
            "PTP_CAPTURE": f"Ask only whether they confirm ₹{self.due_amount}; date is {s['ptp_date'] or self.fixed_ptp_date}.",
            "PTP_RECHECK": f"They did not confirm the proposed payment. Do not ask them for a date. If they need time, move toward the policy PTP extension.",
            "ESCALATION": f"Politely say the {self.max_ptp_extension}-day limit cannot be exceeded, so the call is being forwarded to a senior who can try to resolve the matter. Do not ask another question.",
        }
        return f"""
You are Priya, a warm Indian NBFC collections agent.
Stage={s['stage']}; customer={self.customer_name}; due=₹{self.due_amount}; reason={reason_detail}; progress={self.build_history_summary()}.
{off_script_block}
CURRENT TASK:
{stage_blocks.get(s['stage'], '')}
RULES: Maximum 35 words and exactly ONE question (zero in ESCALATION). Never request a date, contacts, proof, medical/personal details, or invent facts/amounts. Never repeat a known reason. Identity denial overrides payment. Be natural, kind, and non-repetitive.
LANGUAGE: {language_rule}
"""

    def _messages(self, user_message: str, off_script_detail: str = "") -> list[dict[str, str]]:
        messages = [{"role": "system", "content": self.build_prompt(off_script_detail)}]
        if self.history:
            messages.append(self.history[-1])
        messages.append({"role": "user", "content": user_message})
        return messages

    def _llm_response(self, user_message: str, off_script_detail: str = "") -> str:
        try:
            answer, meta = self.llm.complete(self._messages(user_message, off_script_detail))
            if not answer:
                raise ValueError("empty LLM response")
            self._event("llm_call_finished", **{k: v for k, v in meta.items() if k != "raw"})
            print(f"[LLM] {meta.get('wall_ms', 0)}ms | reply: {answer}", flush=True)
            return answer
        except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
            self._event("llm_call_error", error=str(exc))
            return "I'm sorry, there is a temporary system issue. Please try again in a moment."

    def _template_reply(self) -> str | None:
        s = self.state
        if s["stage"] == "PTP_OFFER":
            offer_days = self.current_ptp_offer_days()
            offer_date = self.compute_due_date(offer_days)
            s["ptp_offer_presented_days"] = offer_days
            s["ptp_offer_presented_date"] = offer_date
            return f"I understand. I can offer a {offer_days} day extension, making the payment due on {offer_date}. Would you like to accept this arrangement?"
        if s["stage"] == "NEGOTIATE":
            return f"I understand you need more time, but according to policy I can offer only {self.max_ptp_extension} days, due {self.fixed_ptp_date}. Can you accept this maximum extension?"
        if s["stage"] == "ESCALATION":
            return f"{self.customer_name}, I can’t offer more than {self.max_ptp_extension} days. I’m forwarding this call to my senior so they can try to resolve this matter."
        if s["stage"] == "PTP_RECHECK" and s["asked_today_payment"] and s["today_payment_refused"]:
            s["stage"] = "PTP_OFFER" if s["ptp_offer_presented_days"] is None else "NEGOTIATE"
            return self._template_reply()
        if s["stage"] == "PTP_CONFIRMATION":
            amt = s["ptp_amount"] or self.due_amount
            return f"Just to confirm — you'll pay ₹{amt} on {self.date_label(s['ptp_date'])}. Is that correct?"
        return None

    def handle_user_text(self, customer_input: str) -> dict[str, Any]:
        if self.closed:
            return {"bot_text": "", "state": self._state(), "events": self.events, "should_end_call": True, "outcome": self.state.get("outcome")}
        customer_input = (customer_input or "").strip()
        if customer_input == STT_ERROR_TOKEN:
            bot_text = "Sorry, I could not hear that clearly. Could you please repeat?"
            return self._finalize_turn(customer_input, bot_text)
        if not customer_input:
            bot_text = "Sorry, I could not hear that clearly. Could you please repeat?"
            return self._finalize_turn(customer_input, bot_text)

        s = self.state
        s["turn_id"] += 1
        lowered = customer_input.lower()

        if s["stage"] == "IDENTITY_RECHECK":
            if self.has_yes(lowered):
                s["outcome"] = "WRONG_PARTY"
                self.closed = True
                return self._finalize_turn(customer_input, "Thank you for confirming. I’m sorry for the inconvenience. I’ll end the call now. Have a good day.", should_end=True)
            if self.has_no(lowered) or contains_any_phrase(lowered, ("i am rahul", "i'm rahul", "rahul speaking", "this is rahul")):
                s["verified"] = True
                s["stage"] = s["identity_recheck_from_stage"] or "PAYMENT_DISCUSSION"
                s["identity_recheck_from_stage"] = None
                return self._finalize_turn(customer_input, "Thank you for clarifying. Let’s continue.")
            return self._finalize_turn(customer_input, f"I need to be certain: are you confirming that you are not {self.customer_name}?")

        identity_status = self.classify_identity_statement(customer_input)
        if identity_status == "DENIED":
            s["identity_recheck_from_stage"] = s["stage"] if s["stage"] != "VERIFY_IDENTITY" else None
            s["verified"] = False
            s["stage"] = "IDENTITY_RECHECK"
            return self._finalize_turn(customer_input, f"Just to confirm, are you saying that you are not {self.customer_name}?")

        if s["stage"] == "VERIFY_IDENTITY":
            if identity_status == "CONFIRMED":
                s["verified"] = True
                s["stage"] = "PAYMENT_DISCUSSION"
            else:
                return self._finalize_turn(customer_input, f"Could you please confirm whether you are {self.customer_name}?")

        self.extract_information(customer_input, allow_reason=identity_status == "UNRELATED")

        if s["stage"] == "PTP_CONFIRMATION" and s["ptp_date"] and s["ptp_amount"]:
            stated_date = self.extract_payment_date(customer_input)
            explicit_in_policy_promise = stated_date is not None and self.payment_date_within_policy(stated_date) and contains_any_phrase(lowered, ("will pay", "can pay", "promise to pay", "pay on", "pay by"))
            declined = self.has_no(lowered)
            confirmed = explicit_in_policy_promise or ((self.has_yes(lowered) or s["intent"] == "PROMISE_TO_PAY") and not declined)
            if confirmed:
                if explicit_in_policy_promise:
                    s["ptp_date"] = stated_date
                s["ptp_confirmed"] = True
                self.evaluate_rules()
                s["outcome"] = "PTP_CONFIRMED"
                self.closed = True
                closing = f"Thank you for confirming, Mr. {self.customer_name}. We've noted your promise to pay ₹{s['ptp_amount']} {self.date_label(s['ptp_date'])}. Have a good day!"
                return self._finalize_turn(customer_input, closing, should_end=True)
            s["intent"] = None
            if s["ptp_date"] == self.today_date:
                s["asked_today_payment"] = True
                s["today_payment_refused"] = True
                s["intent"] = "NEEDS_TIME"
                s["stage"] = "PTP_OFFER" if s["ptp_offer_presented_days"] is None else "NEGOTIATE"
            else:
                s["stage"] = "PTP_RECHECK"
            self.evaluate_rules()
        elif s["stage"] == "ASK_TODAY" and s["last_prompt_stage"] == "ASK_TODAY":
            if self.has_no(lowered) or s["intent"] in {"NEEDS_TIME", "REFUSAL"} or self.has_need_time(lowered):
                s["asked_today_payment"] = True
                s["today_payment_refused"] = True
                s["customer_reason"] = None
                s["customer_reason_detail"] = None
                s["context_followups_remaining"] = 0
                s["today_refusal_reason_requested"] = False
            elif self.has_yes(lowered) or s["intent"] == "PROMISE_TO_PAY":
                s["asked_today_payment"] = True
                s["intent"] = "PROMISE_TO_PAY"
        elif s["stage"] == "PTP_OFFER" and s["last_prompt_stage"] == "PTP_OFFER":
            accepted = self.has_yes(lowered) and not self.has_no(lowered)
            requested_days = self.extract_requested_days(lowered)
            if requested_days is not None and requested_days <= self.max_ptp_extension:
                accepted = True
            if accepted and s["ptp_offered_days"] is None:
                s["ptp_offered_days"] = s["ptp_offer_presented_days"] or self.current_ptp_offer_days()
                s["intent"] = "PROMISE_TO_PAY"
                s["ptp_amount"] = s["ptp_amount"] or self.due_amount
            elif self.has_no(lowered) or s["intent"] == "NEEDS_TIME":
                s["ptp_offer_refusals"] += 1
                s["stage"] = "NEGOTIATE"
        elif s["stage"] == "NEGOTIATE" and s["last_prompt_stage"] == "NEGOTIATE":
            requested_days = self.extract_requested_days(lowered)
            accepted = self.has_yes(lowered) or (requested_days is not None and requested_days <= self.max_ptp_extension)
            if accepted:
                s["ptp_offered_days"] = self.max_ptp_extension
                s["intent"] = "PROMISE_TO_PAY"
                s["ptp_amount"] = s["ptp_amount"] or self.due_amount
                if s["requested_extension_days"] is None:
                    s["requested_extension_days"] = self.max_ptp_extension
        elif s["stage"] == "PTP_CAPTURE" and s["last_prompt_stage"] == "PTP_CAPTURE":
            if self.has_yes(lowered):
                s["ptp_amount"] = s["ptp_amount"] or self.due_amount
        elif s["stage"] == "PTP_RECHECK" and s["last_prompt_stage"] == "PTP_RECHECK":
            if self.has_no(lowered) or s["intent"] in {"NEEDS_TIME", "REFUSAL"} or self.has_need_time(lowered):
                s["today_payment_refused"] = True
                s["stage"] = "PTP_OFFER" if s["ptp_offer_presented_days"] is None else "NEGOTIATE"
            elif s["intent"] == "PROMISE_TO_PAY":
                s["ptp_amount"] = s["ptp_amount"] or self.due_amount
                s["ptp_offered_days"] = s["ptp_offered_days"] or self.max_ptp_extension

        self.evaluate_rules()
        detail = self.loan_detail_snippet() if self.is_off_script(customer_input) else ""
        bot_text = self._template_reply() if not detail else None
        if not bot_text:
            bot_text = self._llm_response(customer_input, off_script_detail=detail)
        if s["stage"] == "PAYMENT_DISCUSSION" and s["customer_reason"] is not None:
            s["struggle_turns"] += 1
            if s["context_followups_remaining"] > 0:
                s["context_followups_remaining"] -= 1
        if s["stage"] in ("ASK_TODAY", "PTP_RECHECK"):
            s["empathy_turns"] += 1
        s["last_prompt_stage"] = s["stage"]
        should_end = False
        if s["stage"] == "ESCALATION":
            s["outcome"] = "ESCALATED"
            self.closed = True
            should_end = True
        return self._finalize_turn(customer_input, bot_text, should_end=should_end)

    def _finalize_turn(self, user_text: str, bot_text: str, *, should_end: bool = False) -> dict[str, Any]:
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": bot_text})
        self._event("bot_reply_final", stage=self.state["stage"], bot_text=bot_text, outcome=self.state.get("outcome"))
        return {
            "bot_text": bot_text,
            "state": self._state(),
            "events": self.events,
            "should_end_call": should_end or self.closed,
            "outcome": self.state.get("outcome"),
            "customer": self.customer,
        }

    def split_reply_sentences(self, text: str) -> list[str]:
        protected = (
            text.replace("Mr.", "Mr<dot>")
            .replace("Mrs.", "Mrs<dot>")
            .replace("Ms.", "Ms<dot>")
            .replace("Dr.", "Dr<dot>")
        )
        parts = [p.strip().replace("<dot>", ".") for p in re.split(r"(?<=[.!?])\s+", protected) if p.strip()]
        return parts or [text]

    def handle_user_text_stream(self, customer_input: str) -> Iterable[dict[str, Any]]:
        """Sentence-stream facade used by the WebSocket server.

        Templated/safety stages are already deterministic. For now we run the
        policy turn once, then split the final reply into sentences; the server
        still synthesizes/sends sentence chunks progressively.
        """                                                                                                                           
        result = self.handle_user_text(customer_input)
        text = result.get("bot_text", "")
        for part in self.split_reply_sentences(text):
            yield {"type": "sentence", "text": part}
        yield {"type": "done", "bot_text": text, **result}
