"""Offline unit, mocked-HTTP, and stop-boundary tests for Round 4 §2 Batch 8."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from data_gen import deepseek_client as dc
from data_gen import round4_batch7 as b7
from data_gen import round4_batch8 as b8
from data_gen import round4_batch8_control as b8c
from data_gen import round4_batch8_prep as b8p
from data_gen.dedup import file_sha256
from data_gen.round4_batch5 import fingerprint
from data_gen.round4_deepseek_synth import BudgetExceededError


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *exc) -> None:
        return None


def _synth_row(
    rid: str,
    family_id: str,
    *,
    batch_id: int = 8,
    track: str = "context_unit",
    eligible: bool = True,
) -> dict:
    return {
        "id": rid,
        "root_id": f"root_{family_id}",
        "root_fingerprint": family_id.replace("fam_", "") + "0" * 48,
        "family_id": family_id,
        "batch_id": batch_id,
        "track": track,
        "category": (
            "Generics & Where Constraints"
            if track == "context_unit"
            else "Boundary & Edge-Case Arrays/Strings"
        ),
        "user": f"Task prompt for {rid} in {family_id}",
        "context": "NONE" if track == "algo_unit" else f"protocol P_{rid} {{}}",
        "assistant": f"func f_{rid}(_ x: Int) -> Int {{ return x }}",
        "tests": f"assert(f_{rid}(1) == 1)",
        "repaired": False,
        "train_only": not eligible,
        "independently_verified": eligible,
        "independent_status": "indep_pass" if eligible else "indep_fail",
        "independent_verifier": "deepseek-flash",
    }


class TestBatch8DispatchAndStopBoundaries(unittest.TestCase):
    def test_wave_review_gate_and_partial_dispatch(self) -> None:
        # Start of Wave 1 (context): dispatch 4 of 12
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.START,
            ctx_attempted=0,
            algo_attempted=0,
            ctx_duplicates=0,
            algo_duplicates=0,
            net_new_ctx=0,
            net_new_algo=0,
            active_wave_pending_count=12,
            remaining_dispatchable_count=120,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (4, None, None))

        # Mid-wave with awaiting pass in same wave -> continues finishing wave
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.START + 0.005,
            ctx_attempted=4,
            algo_attempted=0,
            ctx_duplicates=0,
            algo_duplicates=0,
            net_new_ctx=0,
            net_new_algo=0,
            active_wave_pending_count=8,
            remaining_dispatchable_count=116,
            awaiting_prior_wave=False,
            awaiting_any=True,
        )
        self.assertEqual((n, stop, term), (4, None, None))

        # End of Wave 1 with awaiting pass -> blocks advancing to Wave 2
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.START + 0.012,
            ctx_attempted=12,
            algo_attempted=0,
            ctx_duplicates=1,
            algo_duplicates=0,
            net_new_ctx=0,
            net_new_algo=0,
            active_wave_pending_count=12,
            remaining_dispatchable_count=108,
            awaiting_prior_wave=True,
            awaiting_any=True,
        )
        self.assertEqual((n, stop, term), (0, "review_pending", None))

    def test_duplicate_stops_overall_and_per_track(self) -> None:
        # Context 2/12 (>10%) at wave 1 boundary -> stops
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.START + 0.012,
            ctx_attempted=12,
            algo_attempted=0,
            ctx_duplicates=2,
            algo_duplicates=0,
            net_new_ctx=3,
            net_new_algo=0,
            active_wave_pending_count=12,
            remaining_dispatchable_count=108,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "duplicate_limit", "duplicate_limit"))

        # Overall 2/24 (8.3% <= 10%), context 0/12, algo 2/12 (16.7% > 10%) -> duplicate_limit_algo!
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.START + 0.025,
            ctx_attempted=12,
            algo_attempted=12,
            ctx_duplicates=0,
            algo_duplicates=2,
            net_new_ctx=3,
            net_new_algo=2,
            active_wave_pending_count=12,
            remaining_dispatchable_count=96,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "duplicate_limit_algo", "duplicate_limit_algo"))

        # Overall 4/48 (8.3% <= 10%), context 4/36 (11.1% > 10%), algo 0/12 -> duplicate_limit_context!
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.START + 0.050,
            ctx_attempted=36,
            algo_attempted=12,
            ctx_duplicates=4,
            algo_duplicates=0,
            net_new_ctx=8,
            net_new_algo=2,
            active_wave_pending_count=12,
            remaining_dispatchable_count=72,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "duplicate_limit_context", "duplicate_limit_context"))

    def test_per_track_yield_boundaries_at_48_60_72(self) -> None:
        # Context at 36 with 0 gains -> does NOT trigger yield_limit
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.START + 0.05,
            ctx_attempted=36,
            algo_attempted=24,
            ctx_duplicates=1,
            algo_duplicates=1,
            net_new_ctx=0,
            net_new_algo=0,
            active_wave_pending_count=12,
            remaining_dispatchable_count=60,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (4, None, None))

        # Context at 48 with 3 gains (<4/48) -> yield_limit_context
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.START + 0.08,
            ctx_attempted=48,
            algo_attempted=24,
            ctx_duplicates=2,
            algo_duplicates=1,
            net_new_ctx=3,
            net_new_algo=3,
            active_wave_pending_count=12,
            remaining_dispatchable_count=48,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "yield_limit_context", "yield_limit_context"))

        # Context at 48 with 4 gains (4/48 = 8.33% >= 8%) -> continues
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.START + 0.08,
            ctx_attempted=48,
            algo_attempted=24,
            ctx_duplicates=2,
            algo_duplicates=1,
            net_new_ctx=4,
            net_new_algo=3,
            active_wave_pending_count=12,
            remaining_dispatchable_count=48,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (4, None, None))

        # Context at 60 with 4 gains (<5/60) -> yield_limit_context
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.START + 0.10,
            ctx_attempted=60,
            algo_attempted=36,
            ctx_duplicates=2,
            algo_duplicates=1,
            net_new_ctx=4,
            net_new_algo=5,
            active_wave_pending_count=12,
            remaining_dispatchable_count=24,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "yield_limit_context", "yield_limit_context"))

        # Algo at 48 with 3 gains (<4/48) -> yield_limit_algo
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.START + 0.11,
            ctx_attempted=60,
            algo_attempted=48,
            ctx_duplicates=2,
            algo_duplicates=2,
            net_new_ctx=10,
            net_new_algo=3,
            active_wave_pending_count=12,
            remaining_dispatchable_count=12,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "yield_limit_algo", "yield_limit_algo"))

        # Context at 72 with 5 gains (<6/72) -> yield_limit_context
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.START + 0.12,
            ctx_attempted=72,
            algo_attempted=48,
            ctx_duplicates=2,
            algo_duplicates=2,
            net_new_ctx=5,
            net_new_algo=6,
            active_wave_pending_count=0,
            remaining_dispatchable_count=0,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "yield_limit_context", "yield_limit_context"))

        # Context at 72 with 6 gains (>=6/72) and Algo at 48 with 4 gains (>=4/48) -> exhausted
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.START + 0.12,
            ctx_attempted=72,
            algo_attempted=48,
            ctx_duplicates=2,
            algo_duplicates=2,
            net_new_ctx=6,
            net_new_algo=4,
            active_wave_pending_count=0,
            remaining_dispatchable_count=0,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "exhausted", "exhausted"))

    def test_reserve_exhaustion_and_spend_bounds(self) -> None:
        n, stop, term = b8.compute_dispatch_and_stop(
            spent=b8.CAP - 0.0039,
            ctx_attempted=40,
            algo_attempted=24,
            ctx_duplicates=1,
            algo_duplicates=1,
            net_new_ctx=8,
            net_new_algo=4,
            active_wave_pending_count=8,
            remaining_dispatchable_count=56,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "verification_reserve", "verification_reserve"))

        with self.assertRaisesRegex(ValueError, "outside"):
            b8.compute_dispatch_and_stop(
                spent=b8.CAP + 0.0001,
                ctx_attempted=12,
                algo_attempted=0,
                ctx_duplicates=0,
                algo_duplicates=0,
                net_new_ctx=2,
                net_new_algo=0,
                active_wave_pending_count=12,
                remaining_dispatchable_count=108,
                awaiting_prior_wave=False,
                awaiting_any=False,
            )


class TestBatch8ClientAndReconciliation(unittest.TestCase):
    def test_rate_and_reserve_verification(self) -> None:
        info = b8.verify_flash_rates_and_reserve()
        self.assertEqual(info["model"], "deepseek-flash")
        self.assertEqual(info["off_peak_rates_per_1m"], [0.003, 0.15, 0.60])
        self.assertLessEqual(info["worst_case_two_call_usd"], b8.ROOT_RESERVE)

    def test_batch8_and_batch7_clients_reject_missing_usage_via_mocked_http(self) -> None:
        msgs = [{"role": "user", "content": "Hello Swift"}]
        missing_usage_resp = {"choices": [{"message": {"content": "func ok() -> Int { 1 }"}}]}

        for cls in (b8._Batch8Client, b7._Batch7Client):
            with self.subTest(client=cls.__name__), tempfile.TemporaryDirectory() as td:
                budget_path = Path(td) / "budget.json"
                call_log = Path(td) / "calls.jsonl"
                client = cls(
                    max_budget_usd=b8.CAP,
                    off_peak_only=True,
                    initial_usd_spent=b8.START,
                    budget_state_path=budget_path,
                    call_log_path=call_log,
                    api_key="test-key",
                )
                with mock.patch.object(dc, "is_off_peak_utc", return_value=(True, "ok")), \
                     mock.patch.object(dc.urllib.request, "urlopen", return_value=_FakeHTTPResponse(missing_usage_resp)):
                    with self.assertRaises(dc.InvalidUsageError):
                        client.chat(model="deepseek-flash", messages=msgs, max_tokens=2000, role="gen")
                self.assertEqual(client.usage.calls, 0)
                self.assertAlmostEqual(client.usage.usd_spent, b8.START, places=12)
                self.assertFalse(budget_path.exists())
                log_rows = [json.loads(l) for l in call_log.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(log_rows), 1)
                self.assertEqual(log_rows[0]["status"], "invalid_usage")
                self.assertIsNone(log_rows[0]["cost_usd"])

    def test_batch8_client_enforces_envelope_and_accepts_valid_http(self) -> None:
        msgs = [{"role": "user", "content": "Hello Swift"}]
        with tempfile.TemporaryDirectory() as td:
            client = b8._Batch8Client(
                max_budget_usd=b8.CAP,
                off_peak_only=True,
                initial_usd_spent=b8.START,
                budget_state_path=Path(td) / "budget.json",
                call_log_path=Path(td) / "calls.jsonl",
                api_key="test-key",
            )
            with self.assertRaises(BudgetExceededError):
                client.chat(model="deepseek-flash", messages=msgs, max_tokens=2000, role="gen", thinking=True)
            with self.assertRaises(BudgetExceededError):
                client.chat(model="deepseek-v4-pro", messages=msgs, max_tokens=2000, role="gen")
            with self.assertRaises(BudgetExceededError):
                client.chat(model="deepseek-flash", messages=msgs, max_tokens=2001, role="gen")
            with self.assertRaises(BudgetExceededError):
                client.chat(model="deepseek-flash", messages=msgs, max_tokens=1601, role="indep_verify")
            with self.assertRaises(BudgetExceededError):
                client.chat(model="deepseek-flash", messages=[{"role": "user", "content": "x" * 5900}], max_tokens=2000, role="gen")

            valid_resp = {
                "choices": [{"message": {"content": "func ok() -> Int { 1 }"}}],
                "usage": {
                    "prompt_tokens": 120,
                    "prompt_cache_hit_tokens": 64,
                    "prompt_cache_miss_tokens": 56,
                    "completion_tokens": 80,
                    "total_tokens": 200,
                },
            }
            with mock.patch.object(dc, "is_off_peak_utc", return_value=(True, "ok")), \
                 mock.patch.object(dc.urllib.request, "urlopen", return_value=_FakeHTTPResponse(valid_resp)):
                reply, u = client.chat(model="deepseek-flash", messages=msgs, max_tokens=2000, role="gen")
            self.assertEqual(reply, "func ok() -> Int { 1 }")
            self.assertEqual((u["cache_hit_tokens"], u["cache_miss_tokens"], u["completion_tokens"]), (64, 56, 80))

    def test_quality_batch8_dual_track_recluster_and_baseline_protection(self) -> None:
        base_sft = [
            _synth_row(f"a_{i}", f"fam_a_{i:04d}", batch_id=1, track="algo_unit")
            for i in range(b8.BASELINE_ALGO)
        ] + [
            _synth_row(f"c_{i}", f"fam_c_{i:04d}", batch_id=7, track="context_unit")
            for i in range(b8.BASELINE_CTX)
        ]
        new_ctx = _synth_row("r4_q2_001501", "fam_new_ctx_01", batch_id=8, track="context_unit")
        new_algo = _synth_row("r4_q2_001513", "fam_new_algo_01", batch_id=8, track="algo_unit")

        # Unreviewed -> quarantined, net gains 0/0
        summary, awaiting, net_ctx, net_algo = b8.quality_batch8(base_sft, [], [new_ctx, new_algo], [])
        self.assertEqual((net_ctx, net_algo), (0, 0))
        self.assertEqual(sorted(awaiting), ["r4_q2_001501", "r4_q2_001513"])

        # Both accepted with valid 2x probes -> net gains 1/1 (73 algo / 47 ctx)
        reviews = [
            {
                "id": "r4_q2_001501",
                "track": new_ctx["track"],
                "family_id": new_ctx["family_id"],
                "source_sha256": fingerprint(new_ctx),
                "note": "Verified clean context boundary probe.",
                "status": "pass",
                "probe": "assert(true == true)\nprint(\"ok\")",
                "expected_stdout": "ok",
                "observed_stdout": ["ok", "ok"],
                "runs": 2,
                "decision": "accept",
            },
            {
                "id": "r4_q2_001513",
                "track": new_algo["track"],
                "family_id": new_algo["family_id"],
                "source_sha256": fingerprint(new_algo),
                "note": "Verified clean algo boundary probe.",
                "status": "pass",
                "probe": "assert(1 + 1 == 2)\nprint(\"ok\")",
                "expected_stdout": "ok",
                "observed_stdout": ["ok", "ok"],
                "runs": 2,
                "decision": "accept",
            },
        ]
        summary2, awaiting2, net_ctx2, net_algo2 = b8.quality_batch8(base_sft, [], [new_ctx, new_algo], reviews)
        self.assertEqual((net_ctx2, net_algo2), (1, 1))
        self.assertEqual(summary2["eligible"], {"algo_unit": 73, "context_unit": 47})
        self.assertEqual(awaiting2, {})

    def test_call_reconciliation_and_inflight_lock(self) -> None:
        stage1_ledger = {
            "calls": 100,
            "cache_hit_tokens": 1000,
            "cache_miss_tokens": 2000,
            "completion_tokens": 3000,
            "usd_spent_exact": b8.START,
        }
        attempts = [{"seed_id": "r4_q2_001501", "root_id": "root_1", "independently_verified": True, "status": "pass"}]
        c1 = dc.estimate_cost_usd("deepseek-flash", 640, 450, 1200, is_off_peak=True)
        c2 = dc.estimate_cost_usd("deepseek-flash", 0, 700, 500, is_off_peak=True)
        calls = [
            {
                "seed_id": "r4_q2_001501", "root_id": "root_1", "model": "deepseek-flash",
                "role": "gen", "attempt": 1, "status": "ok", "is_off_peak": True,
                "cache_hit_tokens": 640, "cache_miss_tokens": 450, "completion_tokens": 1200,
                "cost_usd": round(c1, 8),
            },
            {
                "seed_id": "r4_q2_001501", "root_id": "root_1", "model": "deepseek-flash",
                "role": "indep_verify", "attempt": 1, "status": "ok", "is_off_peak": True,
                "cache_hit_tokens": 0, "cache_miss_tokens": 700, "completion_tokens": 500,
                "cost_usd": round(c2, 8),
            },
        ]
        b8_ledger = {
            "calls": 102,
            "cache_hit_tokens": 1640,
            "cache_miss_tokens": 3150,
            "completion_tokens": 4700,
            "usd_spent_exact": b8.START + c1 + c2,
        }
        b8._check_batch8_calls(attempts, calls, stage1_ledger, b8_ledger)

        # Reject invalid_usage entry in call log
        bad_calls = calls + [{"seed_id": "r4_q2_001502", "status": "invalid_usage", "charge_uncertain": True, "cost_usd": None}]
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            b8._check_batch8_calls(attempts, bad_calls, stage1_ledger, b8_ledger)

        # Single-writer flock check
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / b8.LOCK_FILE
            with lp.open("a+") as f1, lp.open("a+") as f2:
                fcntl.flock(f1, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(f2, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_catalog_and_prompt_pins_match_live_files(self) -> None:
        self.assertEqual(file_sha256(b8p.BATCH8_OPERATIONS), b8.CATALOG_SHA256)
        pv = b8.verify_pinned_prompts()
        self.assertEqual(pv, b8.PINNED_PROMPT_VERSIONS)

    def test_inflight_marker_and_sticky_stop_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            (sd / b8.MARKER_FILE).write_text('["r4_q2_001501"]\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unresolved in-flight"):
                b8.inspect(stage_dir=sd)
            (sd / b8.MARKER_FILE).unlink()
            (sd / b8.STOP_FILE).write_text(json.dumps({"stop_reason": "corrupt_reason"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                b8._read_tripped_stop(sd)
            (sd / b8.STOP_FILE).write_text(json.dumps({"stop_reason": "yield_limit_algo"}), encoding="utf-8")
            self.assertEqual(b8._read_tripped_stop(sd), "yield_limit_algo")


if __name__ == "__main__":
    unittest.main()
