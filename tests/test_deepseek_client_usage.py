"""Mocked-HTTP tests for fail-closed raw usage validation in DeepSeekClient."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from data_gen import deepseek_client as dc


class _FakeHTTPResponse:
    def __init__(self, payload: dict | str) -> None:
        self._raw = (
            payload.encode("utf-8")
            if isinstance(payload, str)
            else json.dumps(payload).encode("utf-8")
        )

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *exc) -> None:
        return None


def _valid_payload(usage: dict, content: str = "func f() -> Int { 1 }") -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": usage,
    }


class TestDeepSeekClientRawUsageHTTP(unittest.TestCase):
    def _make_client(self, td: str, *, initial: float = 1.0, cap: float = 2.0) -> tuple[dc.DeepSeekClient, Path, Path]:
        budget_path = Path(td) / "budget.json"
        call_log = Path(td) / "calls.jsonl"
        client = dc.DeepSeekClient(
            max_budget_usd=cap,
            off_peak_only=True,
            initial_usd_spent=initial,
            budget_state_path=budget_path,
            call_log_path=call_log,
            api_key="test-key",
        )
        return client, budget_path, call_log

    def test_valid_cached_responses_via_mocked_http(self) -> None:
        msgs = [{"role": "user", "content": "Write a Swift function."}]
        with tempfile.TemporaryDirectory() as td:
            client, budget_path, call_log = self._make_client(td, initial=2.053139612, cap=2.203139612)
            # Case 1: explicit prompt_cache_hit_tokens + prompt_cache_miss_tokens + total_tokens
            p1 = _valid_payload({
                "prompt_tokens": 100,
                "prompt_cache_hit_tokens": 64,
                "prompt_cache_miss_tokens": 36,
                "completion_tokens": 50,
                "total_tokens": 150,
                "prompt_tokens_details": {"cached_tokens": 64},
            })
            # Case 2: prompt_tokens_details.cached_tokens only (miss derived as prompt - hit)
            p2 = _valid_payload({
                "prompt_tokens": 80,
                "prompt_tokens_details": {"cached_tokens": 32},
                "completion_tokens": 40,
            })
            responses = [_FakeHTTPResponse(p1), _FakeHTTPResponse(p2)]
            with mock.patch.object(dc, "is_off_peak_utc", return_value=(True, "ok")), \
                 mock.patch.object(dc.urllib.request, "urlopen", side_effect=responses):
                _, u1 = client.chat(model="deepseek-flash", messages=msgs, max_tokens=200, role="gen", retries=1)
                _, u2 = client.chat(model="deepseek-flash", messages=msgs, max_tokens=200, role="indep_verify", retries=1)

            self.assertEqual((u1["cache_hit_tokens"], u1["cache_miss_tokens"], u1["completion_tokens"]), (64, 36, 50))
            self.assertEqual((u2["cache_hit_tokens"], u2["cache_miss_tokens"], u2["completion_tokens"]), (32, 48, 40))
            c1 = dc.estimate_cost_usd("deepseek-flash", 64, 36, 50, is_off_peak=True)
            c2 = dc.estimate_cost_usd("deepseek-flash", 32, 48, 40, is_off_peak=True)
            self.assertAlmostEqual(client.usage.usd_spent, 2.053139612 + c1 + c2, places=12)
            self.assertEqual(client.usage.calls, 2)
            self.assertEqual(client.reserved_usd, 0.0)

            # Restart check: new client loads exact persisted ledger
            client2 = dc.DeepSeekClient(
                max_budget_usd=2.203139612,
                off_peak_only=True,
                budget_state_path=budget_path,
                call_log_path=call_log,
                api_key="test-key",
            )
            self.assertEqual(client2.usage.calls, 2)
            self.assertEqual(client2.usage.cache_hit_tokens, 96)
            self.assertEqual(client2.usage.cache_miss_tokens, 84)
            self.assertEqual(client2.usage.completion_tokens, 90)
            self.assertAlmostEqual(client2.usage.usd_spent, 2.053139612 + c1 + c2, places=12)

    def test_malformed_usage_fails_closed_before_ledger_mutation_and_no_retry(self) -> None:
        msgs = [{"role": "user", "content": "Write a Swift function."}]
        bad_payloads = [
            ("missing_usage", {"choices": [{"message": {"content": "ok"}}]}),
            ("null_usage", {"choices": [{"message": {"content": "ok"}}], "usage": None}),
            ("empty_usage", _valid_payload({})),
            ("missing_cache_split", _valid_payload({"prompt_tokens": 50, "completion_tokens": 20})),
            ("negative_hit", _valid_payload({"prompt_tokens": 50, "prompt_cache_hit_tokens": -1, "prompt_cache_miss_tokens": 51, "completion_tokens": 20})),
            ("bool_prompt", _valid_payload({"prompt_tokens": True, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 1, "completion_tokens": 20})),
            ("bool_completion", _valid_payload({"prompt_tokens": 50, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 50, "completion_tokens": False})),
            ("float_count", _valid_payload({"prompt_tokens": 50.0, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 50, "completion_tokens": 20})),
            ("string_count", _valid_payload({"prompt_tokens": "50", "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 50, "completion_tokens": 20})),
            ("hit_miss_mismatch", _valid_payload({"prompt_tokens": 50, "prompt_cache_hit_tokens": 20, "prompt_cache_miss_tokens": 25, "completion_tokens": 20})),
            ("details_mismatch", _valid_payload({"prompt_tokens": 50, "prompt_cache_hit_tokens": 20, "prompt_cache_miss_tokens": 30, "prompt_tokens_details": {"cached_tokens": 10}, "completion_tokens": 20})),
            ("total_mismatch", _valid_payload({"prompt_tokens": 50, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 50, "completion_tokens": 20, "total_tokens": 99})),
            ("zero_prompt", _valid_payload({"prompt_tokens": 0, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0, "completion_tokens": 20})),
            ("zero_completion", _valid_payload({"prompt_tokens": 50, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 50, "completion_tokens": 0})),
            ("prompt_over_bound", _valid_payload({"prompt_tokens": 999_999, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 999_999, "completion_tokens": 20})),
            ("completion_over_max_tokens", _valid_payload({"prompt_tokens": 50, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 50, "completion_tokens": 201})),
        ]
        for name, payload in bad_payloads:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as td:
                client, budget_path, call_log = self._make_client(td, initial=2.053139612, cap=2.203139612)
                urlopen_mock = mock.Mock(return_value=_FakeHTTPResponse(payload))
                with mock.patch.object(dc, "is_off_peak_utc", return_value=(True, "ok")), \
                     mock.patch.object(dc.urllib.request, "urlopen", urlopen_mock):
                    with self.assertRaises(dc.InvalidUsageError):
                        client.chat(
                            model="deepseek-flash",
                            messages=msgs,
                            max_tokens=200,
                            role="gen",
                            retries=3,  # must NOT retry on InvalidUsageError
                        )
                self.assertEqual(urlopen_mock.call_count, 1, f"{name} must not retry")
                self.assertEqual(client.usage.calls, 0)
                self.assertAlmostEqual(client.usage.usd_spent, 2.053139612, places=12)
                self.assertFalse(budget_path.exists(), f"{name} must not persist budget mutation")
                self.assertEqual(client.reserved_usd, 0.0)
                entries = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(entries), 1)
                self.assertEqual(entries[0]["status"], "invalid_usage")
                self.assertTrue(entries[0]["charge_uncertain"])
                self.assertIsNone(entries[0]["cost_usd"])

    def test_concurrency_and_interruption_isolation(self) -> None:
        msgs = [{"role": "user", "content": "Concurrent Swift request."}]
        with tempfile.TemporaryDirectory() as td:
            client, budget_path, call_log = self._make_client(td, initial=2.053139612, cap=2.203139612)
            seq = {"n": 0}
            seq_lock = threading.Lock()

            def _fake_urlopen(req, timeout=120):
                with seq_lock:
                    idx = seq["n"]
                    seq["n"] += 1
                if idx == 1:
                    # Missing usage on one concurrent worker
                    return _FakeHTTPResponse({"choices": [{"message": {"content": "oops"}}]})
                if idx == 2:
                    # Transport interruption on another worker
                    raise TimeoutError("simulated socket read timeout")
                return _FakeHTTPResponse(_valid_payload({
                    "prompt_tokens": 100,
                    "prompt_cache_hit_tokens": 50,
                    "prompt_cache_miss_tokens": 50,
                    "completion_tokens": 40,
                    "total_tokens": 140,
                }))

            with mock.patch.object(dc, "is_off_peak_utc", return_value=(True, "ok")), \
                 mock.patch.object(dc.urllib.request, "urlopen", side_effect=_fake_urlopen):
                with ThreadPoolExecutor(max_workers=4) as ex:
                    futs = [
                        ex.submit(
                            client.chat,
                            model="deepseek-flash",
                            messages=msgs,
                            max_tokens=200,
                            role="gen",
                            retries=1,
                            seed_id=f"r4_q2_00150{i}",
                        )
                        for i in range(4)
                    ]
                    ok_count = 0
                    invalid_count = 0
                    err_count = 0
                    for fut in futs:
                        try:
                            fut.result()
                            ok_count += 1
                        except dc.InvalidUsageError:
                            invalid_count += 1
                        except RuntimeError:
                            err_count += 1

            self.assertEqual((ok_count, invalid_count, err_count), (2, 1, 1))
            self.assertEqual(client.usage.calls, 2)
            self.assertEqual(client.reserved_usd, 0.0)
            expected_inc = 2 * dc.estimate_cost_usd("deepseek-flash", 50, 50, 40, is_off_peak=True)
            self.assertAlmostEqual(client.usage.usd_spent, 2.053139612 + expected_inc, places=12)

            entries = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(entries), 4)
            statuses = sorted(e["status"] for e in entries)
            self.assertEqual(statuses, ["exception", "invalid_usage", "ok", "ok"])
            for e in entries:
                if e["status"] != "ok":
                    self.assertTrue(e["charge_uncertain"])
                    self.assertIsNone(e["cost_usd"])


if __name__ == "__main__":
    unittest.main()
