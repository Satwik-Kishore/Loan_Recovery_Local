import unittest
from unittest.mock import patch

from agent_core import RecoveryAgentSession


class FakeLLM:
    def classify_identity(self, _text):
        return "UNRELATED"

    def complete(self, _messages):
        return "How are you managing the overdue payment?", {}


def session_at(stage, **state):
    session = RecoveryAgentSession(
        {"customer_name": "Rahul", "first_name": "Rahul", "due_amount": 2500, "max_ptp_extension": 3},
        llm=FakeLLM(),                      
    )
    session.state.update({"verified": True, "stage": stage, "customer_reason": "OTHER", **state})
    return session


class RepaymentFlowTests(unittest.TestCase):
    def test_forgotten_payment_goes_directly_to_today_question(self):
        session = session_at("PAYMENT_DISCUSSION", customer_reason=None, customer_reason_detail=None)
        result = session.handle_user_text("Sorry, I forgot about the payment.")
        self.assertEqual(result["state"]["customer_reason"], "FORGOT_PAYMENT")
        self.assertEqual(result["state"]["stage"], "ASK_TODAY")

    def test_today_refusal_asks_for_current_reason_before_extension(self):
        session = session_at("ASK_TODAY", last_prompt_stage="ASK_TODAY")
        result = session.handle_user_text("No, I cannot.") 
        self.assertEqual(result["state"]["stage"], "TODAY_REFUSAL_REASON")
        self.assertIsNone(result["state"]["customer_reason"])

    def test_financial_refusal_reason_gets_two_contextual_turns(self):
        session = session_at(
            "TODAY_REFUSAL_REASON",
            customer_reason=None,
            customer_reason_detail=None,
            asked_today_payment=True,
            today_payment_refused=True,
            today_refusal_reason_requested=True,
        )
        first = session.handle_user_text("My salary is delayed and I have no money.")
        self.assertEqual(first["state"]["stage"], "PAYMENT_DISCUSSION")
        self.assertEqual(first["state"]["context_followups_remaining"], 1)

        second = session.handle_user_text("I am struggling with essential expenses.")
        self.assertEqual(second["state"]["stage"], "PAYMENT_DISCUSSION")
        self.assertEqual(second["state"]["context_followups_remaining"], 0)

    def test_explicit_today_refusal_asks_reason(self):
        session = session_at("PAYMENT_DISCUSSION")
        result = session.handle_user_text("I cannot pay it today.")
        self.assertEqual(result["state"]["stage"], "TODAY_REFUSAL_REASON")

    def test_second_request_beyond_limit_escalates_without_repeating(self):
        session = session_at(
            "PTP_OFFER",
            asked_today_payment=True,
            today_payment_refused=True,
            ptp_offer_presented_days=3,
            ptp_offer_presented_date="2026-06-25",
            last_prompt_stage="PTP_OFFER",
        )
        first = session.handle_user_text("No, I need more time.")
        self.assertEqual(first["state"]["stage"], "NEGOTIATE")

        second = session.handle_user_text("No, I need more time.")
        self.assertEqual(second["state"]["stage"], "ESCALATION")
        self.assertTrue(second["should_end_call"])
        self.assertNotEqual(first["bot_text"], second["bot_text"])

    @patch("agent_core.datetime")
    def test_specific_date_within_deadline_completes_call(self, mock_datetime):
        mock_datetime.now.return_value = __import__("datetime").datetime(2026, 6, 22, 10, 0)
        mock_datetime.side_effect = lambda *args, **kwargs: __import__("datetime").datetime(*args, **kwargs)
        session = session_at(
            "PTP_CONFIRMATION",
            asked_today_payment=True,
            today_payment_refused=True,
            ptp_offer_presented_days=3,
            ptp_offered_days=3,
            ptp_date="2026-06-25",
            ptp_amount=2500,
            last_prompt_stage="PTP_CONFIRMATION",
        )
        result = session.handle_user_text("Aa no, I will pay on 25th.")
        self.assertEqual(result["outcome"], "PTP_CONFIRMED")
        self.assertTrue(result["should_end_call"])
        self.assertIn("2026-06-25", result["bot_text"])


if __name__ == "__main__":
    unittest.main()
