"""OpenRouter cross-family client: pinning, reservations, conservative charges and key hygiene (fake transport)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from data_gen import openrouter_client as O
from data_gen.deepseek_client import BudgetExceededError, InvalidUsageError

KEY = "sk-or-test-SECRET-123"
MODEL = "vendor/open-model"
MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "write code"}]


def ok_body(content="```swift\nlet x = 1\n```", pt=40, ct=20, cost=0.00001, model=MODEL, provider="P1"):
    return json.dumps({"model": model, "provider": provider, "choices": [{"message": {"content": content}}],
                       "usage": {"prompt_tokens": pt, "completion_tokens": ct, "cost": cost}}).encode()


class FakeTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[dict] = []

    def __call__(self, url, headers, body, timeout):
        self.requests.append({"url": url, "headers": headers, "body": json.loads(body)})
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class ClientTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def client(self, *responses, budget=0.01, name="state", **kw):
        t = FakeTransport(*responses)
        c = O.OpenRouterClient(model=MODEL, price_in_per_m=0.1, price_out_per_m=0.3, max_budget_usd=budget,
                               provider_order=("P1",), budget_state_path=self.tmp / f"{name}.json",
                               call_log_path=self.tmp / f"{name}_calls.jsonl", transport=t, key_loader=lambda: KEY,
                               sleep=lambda s: None, **kw)
        return c, t

    def call(self, c, **kw):
        return c.chat(model=MODEL, messages=MSGS, max_tokens=100, temperature=0.2, role="cross", seed_id="s",
                      root_id="s", **kw)

    def assert_no_key_on_disk(self):
        for p in self.tmp.iterdir():
            self.assertNotIn(KEY, p.read_text())

    def test_request_shape_and_success_charge(self):
        c, t = self.client((200, ok_body(cost=0.0000001)))
        reply, usage = self.call(c)
        self.assertEqual(reply, "```swift\nlet x = 1\n```")
        body = t.requests[0]["body"]
        self.assertEqual(body["model"], MODEL)
        self.assertEqual(body["messages"], MSGS)
        self.assertEqual(body["provider"], {"order": ["P1"], "allow_fallbacks": False, "data_collection": "deny"})
        self.assertEqual(body["usage"], {"include": True})
        self.assertEqual(t.requests[0]["headers"]["Authorization"], f"Bearer {KEY}")
        computed = (40 * 0.1 + 20 * 0.3) / 1e6
        self.assertAlmostEqual(usage["cost_usd"], computed)       # computed > reported
        self.assertAlmostEqual(c.usd_spent, computed)
        state = json.loads((self.tmp / "state.json").read_text())
        self.assertEqual((state["calls"], state["model"]), (1, MODEL))
        self.assertAlmostEqual(c.remaining_budget_usd(), 0.01 - computed)
        self.assert_no_key_on_disk()

    def test_reported_cost_wins_when_larger(self):
        c, _ = self.client((200, ok_body(cost=0.00005)))
        self.assertAlmostEqual(self.call(c)[1]["cost_usd"], 0.00005)

    def test_refuses_before_sending_when_over_budget(self):
        c, t = self.client((200, ok_body()), budget=0.0)
        with self.assertRaises(BudgetExceededError):
            self.call(c)
        self.assertEqual(t.requests, [])

    def test_pinned_model_only(self):
        c, t = self.client((200, ok_body()))
        with self.assertRaises(InvalidUsageError):
            c.chat(model="other/model", messages=MSGS, max_tokens=100, temperature=0.2)
        self.assertEqual(t.requests, [])

    def test_missing_usage_charges_reservation_and_stops(self):
        bad = json.dumps({"model": MODEL, "provider": "P1", "choices": [{"message": {"content": "x"}}]}).encode()
        c, _ = self.client((200, bad))
        reserve = c.worst_case_usd(MSGS, 100)
        with self.assertRaises(InvalidUsageError):
            self.call(c)
        self.assertAlmostEqual(c.usd_spent, reserve)
        self.assertEqual(c.reserved, 0.0)
        self.assert_no_key_on_disk()

    def test_cost_above_reservation_or_wrong_model_stops(self):
        c, _ = self.client((200, ok_body(cost=1.0)))
        with self.assertRaises(InvalidUsageError):
            self.call(c)
        self.assertAlmostEqual(c.usd_spent, 1.0)
        for i, body in enumerate((ok_body(model="vendor/other"), ok_body(provider="P9"))):
            c, _ = self.client((200, body), name=f"s{i}")
            with self.assertRaises(InvalidUsageError):
                self.call(c)
            self.assertGreaterEqual(c.usd_spent, c.worst_case_usd(MSGS, 100) - 1e-15)

    def test_transport_failure_charges_reservation(self):
        c, _ = self.client(TimeoutError(f"timed out with {KEY}"))
        with self.assertRaises(InvalidUsageError) as cm:
            self.call(c)
        self.assertNotIn(KEY, str(cm.exception))
        self.assertAlmostEqual(c.usd_spent, c.worst_case_usd(MSGS, 100))
        self.assert_no_key_on_disk()

    def test_http_errors_retry_then_fail(self):
        c, t = self.client((429, b"{}"), (200, ok_body()))
        self.call(c, retries=2)
        self.assertEqual(len(t.requests), 2)
        c, _ = self.client((400, b"{}"), name="other")
        with self.assertRaises(RuntimeError):
            self.call(c, retries=3)
        self.assertEqual(c.usd_spent, 0.0)

    def test_uncertain_http_errors_charge_reservation_and_stop(self):
        # A gateway timeout or server error may have reached a provider: charge the reservation, never retry.
        for i, status in enumerate((408, 500, 502, 503, 504, 520)):
            c, t = self.client((status, b"{}"), (200, ok_body()), name=f"u{i}")
            reserve = c.worst_case_usd(MSGS, 100)
            with self.assertRaises(InvalidUsageError):
                self.call(c, retries=3)
            self.assertEqual(len(t.requests), 1)
            self.assertAlmostEqual(c.usd_spent, reserve)
            self.assertEqual(c.reserved, 0.0)
            log = [json.loads(l) for l in (self.tmp / f"u{i}_calls.jsonl").read_text().splitlines()]
            self.assertEqual((log[0]["status"], log[0]["charge_uncertain"]), (f"http_{status}", True))

    def test_error_body_is_logged_truncated(self):
        body = json.dumps({"error": {"code": 429, "message": "Provider returned error",
                                     "metadata": {"provider_name": "P1", "raw": "x" * 2000}}}).encode()
        c, _ = self.client((429, body), name="eb")
        with self.assertRaises(RuntimeError):
            self.call(c)
        log = [json.loads(l) for l in (self.tmp / "eb_calls.jsonl").read_text().splitlines()]
        self.assertIn("Provider returned error", log[0]["error_body"])
        self.assertLessEqual(len(log[0]["error_body"]), 600)
        self.assert_no_key_on_disk()

    def test_nonbilling_http_errors_charge_zero(self):
        for i, status in enumerate((400, 401, 402, 403, 404, 429)):
            c, _ = self.client((status, b"{}"), name=f"n{i}")
            with self.assertRaises(RuntimeError) as cm:
                self.call(c)
            self.assertNotIsInstance(cm.exception, InvalidUsageError)
            self.assertEqual(c.usd_spent, 0.0)

    def test_nonfinite_or_boolean_cost_charges_reservation(self):
        for i, cost in enumerate((float("nan"), float("inf"), True, False, "0.001", None)):
            raw = json.dumps({"model": MODEL, "provider": "P1", "choices": [{"message": {"content": "x"}}],
                              "usage": {"prompt_tokens": 4, "completion_tokens": 2, "cost": cost}}).encode()
            c, _ = self.client((200, raw), name=f"c{i}")
            reserve = c.worst_case_usd(MSGS, 100)
            with self.assertRaises(InvalidUsageError):
                self.call(c)
            self.assertAlmostEqual(c.usd_spent, reserve)
            state = json.loads((self.tmp / f"c{i}.json").read_text())
            self.assertAlmostEqual(state["usd_spent"], reserve)

    def test_rejects_nonfinite_or_boolean_settings(self):
        bad = ({"price_in_per_m": float("nan")}, {"price_out_per_m": float("inf")}, {"price_in_per_m": True},
               {"max_budget_usd": float("nan")}, {"max_budget_usd": True}, {"max_budget_usd": float("inf")})
        for kw in bad:
            args = dict(model=MODEL, price_in_per_m=0.1, price_out_per_m=0.3, max_budget_usd=0.01,
                        provider_order=("P1",), budget_state_path=self.tmp / "s4.json",
                        call_log_path=self.tmp / "c4.jsonl")
            args.update(kw)
            with self.assertRaises(ValueError, msg=str(kw)):
                O.OpenRouterClient(**args)

    def test_rejects_corrupt_saved_state(self):
        for i, spent in enumerate(("NaN", "Infinity", "true", "-1")):
            p = self.tmp / f"bad{i}.json"
            p.write_text(f'{{"model": "{MODEL}", "usd_spent": {spent}, "calls": 1}}')
            with self.assertRaises(ValueError):
                O.OpenRouterClient(model=MODEL, price_in_per_m=0.1, price_out_per_m=0.3, max_budget_usd=0.01,
                                   provider_order=("P1",), budget_state_path=p, call_log_path=self.tmp / "c5.jsonl")

    def test_rejects_bad_max_tokens_before_sending(self):
        c, t = self.client((200, ok_body()))
        for mt in (0, -5, True, 1.5):
            with self.assertRaises(InvalidUsageError):
                c.chat(model=MODEL, messages=MSGS, max_tokens=mt, temperature=0.2)
        self.assertEqual((t.requests, c.usd_spent), ([], 0.0))

    def test_reasoning_setting_is_pinned_and_sent(self):
        c, t = self.client((200, ok_body()), reasoning={"effort": "low", "exclude": True})
        self.call(c)
        self.assertEqual(t.requests[0]["body"]["reasoning"], {"effort": "low", "exclude": True})
        self.assertEqual(c.summary()["reasoning"], {"effort": "low", "exclude": True})
        c, t = self.client((200, ok_body()), name="plain")
        self.call(c)
        self.assertNotIn("reasoning", t.requests[0]["body"])
        self.assertIsNone(c.summary()["reasoning"])
        for bad in ({"effort": "extreme"}, {"effort": "low", "exclude": "yes"}, {"effort": "low", "x": 1}):
            with self.assertRaises(ValueError, msg=str(bad)):
                self.client(reasoning=bad, name="bad")

    def test_quantization_pin_is_sent_and_recorded(self):
        c, t = self.client((200, ok_body()), quantizations=("bf16",))
        self.call(c)
        self.assertEqual(t.requests[0]["body"]["provider"], {"order": ["P1"], "allow_fallbacks": False,
                                                              "data_collection": "deny", "quantizations": ["bf16"]})
        self.assertEqual(c.summary()["quantizations"], ["bf16"])
        for bad in ((), ("",), "bf16"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.client(quantizations=bad, name="badq")

    def test_state_carries_over_and_must_match_model(self):
        c, _ = self.client((200, ok_body()))
        self.call(c)
        again = O.OpenRouterClient(model=MODEL, price_in_per_m=0.1, price_out_per_m=0.3, max_budget_usd=0.01,
                                   provider_order=("P1",), budget_state_path=self.tmp / "state.json",
                                   call_log_path=self.tmp / "state_calls.jsonl", transport=FakeTransport(),
                                   key_loader=lambda: KEY)
        self.assertAlmostEqual(again.usd_spent, c.usd_spent)
        with self.assertRaises(ValueError):
            O.OpenRouterClient(model="vendor/other", price_in_per_m=0.1, price_out_per_m=0.3, max_budget_usd=0.01,
                               provider_order=("P1",), budget_state_path=self.tmp / "state.json",
                               call_log_path=self.tmp / "state_calls.jsonl")

    def test_requires_pinning(self):
        for kw in ({"provider_order": ()}, {"model": ""}, {"price_in_per_m": 0.0}):
            args = dict(model=MODEL, price_in_per_m=0.1, price_out_per_m=0.3, max_budget_usd=0.01,
                        provider_order=("P1",), budget_state_path=self.tmp / "s2.json",
                        call_log_path=self.tmp / "c2.jsonl")
            args.update(kw)
            with self.assertRaises(ValueError):
                O.OpenRouterClient(**args)

    def test_key_is_loaded_lazily(self):
        loads = []
        O.OpenRouterClient(model=MODEL, price_in_per_m=0.1, price_out_per_m=0.3, max_budget_usd=0.01,
                           provider_order=("P1",), budget_state_path=self.tmp / "s3.json",
                           call_log_path=self.tmp / "c3.jsonl", key_loader=lambda: loads.append(1) or KEY)
        self.assertEqual(loads, [])


if __name__ == "__main__":
    unittest.main()
