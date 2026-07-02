import sys
import types
import unittest

sys.modules.setdefault("ollama", types.SimpleNamespace())

from conversation_policy import decide_next_action
from llm_bot import render_action_response


class DemoPolicyTests(unittest.TestCase):
    def test_short_today_payment_closes_call(self):
        decision = decide_next_action(
            {"stage": "ask_date", "refusal_count": 0},
            "मैं 30 mins में payment कर दूंगा",
        )

        self.assertEqual(decision.action, "TODAY_PAYMENT_CLOSING")
        self.assertEqual(decision.stage, "closed")

    def test_one_hour_payment_closes_call(self):
        decision = decide_next_action(
            {"stage": "ask_date", "refusal_count": 0},
            "I will pay in 1 hr",
        )

        self.assertEqual(decision.action, "TODAY_PAYMENT_CLOSING")
        self.assertEqual(decision.stage, "closed")

    def test_emi_details_include_lead_fields(self):
        reply = render_action_response("hi-IN", "EMI_DETAILS")

        self.assertIn("Loan ID 701", reply)
        self.assertIn("TECLOAN1001", reply)
        self.assertIn("Rahul Patel", reply)
        self.assertIn("₹2500", reply)


if __name__ == "__main__":
    unittest.main()
