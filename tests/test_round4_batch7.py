"""Offline unit and mock tests for Round 4 §2 Batch 7 Stage 1 launcher, stops, and safety gates."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from data_gen import deepseek_client as dc
from data_gen import round4_batch7 as b7
from data_gen import round4_batch7_prep as b7p
from data_gen.round4_batch5 import fingerprint
from data_gen.round4_deepseek_synth import BudgetExceededError


def _synth_row(
    rid: str,
    family_id: str,
    *,
    batch_id: int = 7,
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
        "category": "Protocols, Associated Types & Scope",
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


class TestBatch7DispatchAndStopBoundaries(unittest.TestCase):
    def test_partial_wave_and_wave_boundary_review_gate(self):
        # Start of Wave 1: 4 of 12 dispatched
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.START,
            attempted=0,
            pending_count=60,
            wave_pending_count=12,
            duplicates=0,
            net_new_ctx=0,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (4, None, None))

        # Mid-wave (4 attempted, 8 left in Wave 1): awaiting pass in CURRENT wave does NOT block finishing Wave 1
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.START + 0.004,
            attempted=4,
            pending_count=56,
            wave_pending_count=8,
            duplicates=0,
            net_new_ctx=0,
            awaiting_prior_wave=False,
            awaiting_any=True,
        )
        self.assertEqual((n, stop, term), (4, None, None))

        # End of Wave 1 (12 attempted, next pending is Wave 2): awaiting pass in Wave 1 BLOCKS advancing
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.START + 0.010,
            attempted=12,
            pending_count=48,
            wave_pending_count=12,
            duplicates=1,
            net_new_ctx=0,
            awaiting_prior_wave=True,
            awaiting_any=True,
        )
        self.assertEqual((n, stop, term), (0, "review_pending", None))

    def test_duplicate_boundaries_at_wave_boundaries(self):
        # 1/12 = 8.33% <= 10% -> continues
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.START + 0.010,
            attempted=12,
            pending_count=48,
            wave_pending_count=12,
            duplicates=1,
            net_new_ctx=2,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (4, None, None))

        # 2/12 = 16.67% > 10% -> duplicate_limit
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.START + 0.010,
            attempted=12,
            pending_count=48,
            wave_pending_count=12,
            duplicates=2,
            net_new_ctx=2,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "duplicate_limit", "duplicate_limit"))

        # 6/60 = 10.00% <= 10% -> not duplicate_limit (exhausted with >=5 gains)
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.START + 0.045,
            attempted=60,
            pending_count=0,
            wave_pending_count=0,
            duplicates=6,
            net_new_ctx=5,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "exhausted", "exhausted"))

        # 7/60 = 11.67% > 10% -> duplicate_limit
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.START + 0.045,
            attempted=60,
            pending_count=0,
            wave_pending_count=0,
            duplicates=7,
            net_new_ctx=8,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "duplicate_limit", "duplicate_limit"))

    def test_yield_boundaries_at_48_and_60(self):
        # At 36: 0 gains does NOT stop for yield_limit
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.START + 0.025,
            attempted=36,
            pending_count=24,
            wave_pending_count=12,
            duplicates=3,
            net_new_ctx=0,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (4, None, None))

        # At 48: 3 gains (6.25% < 8%) -> yield_limit
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.START + 0.035,
            attempted=48,
            pending_count=12,
            wave_pending_count=12,
            duplicates=4,
            net_new_ctx=3,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "yield_limit", "yield_limit"))

        # At 48: 4 gains (8.33% >= 8%) -> continues into Wave 5
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.START + 0.035,
            attempted=48,
            pending_count=12,
            wave_pending_count=12,
            duplicates=4,
            net_new_ctx=4,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (3, None, None))  # $0.015 left -> int(0.015/0.004)=3

        # At 60: 4 gains (6.67% < 8%) -> yield_limit
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.START + 0.045,
            attempted=60,
            pending_count=0,
            wave_pending_count=0,
            duplicates=4,
            net_new_ctx=4,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "yield_limit", "yield_limit"))

        # At 60: 5 gains (8.33% >= 8%) -> exhausted
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.START + 0.045,
            attempted=60,
            pending_count=0,
            wave_pending_count=0,
            duplicates=4,
            net_new_ctx=5,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "exhausted", "exhausted"))

    def test_reserve_exhaustion_and_sticky_stop(self):
        # $0.0039 remaining (< $0.004) with no awaiting -> verification_reserve
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.CAP - 0.0039,
            attempted=55,
            pending_count=5,
            wave_pending_count=5,
            duplicates=2,
            net_new_ctx=6,
            awaiting_prior_wave=False,
            awaiting_any=False,
        )
        self.assertEqual((n, stop, term), (0, "verification_reserve", "verification_reserve"))

        # $0.0039 remaining with awaiting pass mid-wave -> review_pending first (preserves partial wave)
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.CAP - 0.0039,
            attempted=55,
            pending_count=5,
            wave_pending_count=5,
            duplicates=2,
            net_new_ctx=6,
            awaiting_prior_wave=False,
            awaiting_any=True,
        )
        self.assertEqual((n, stop, term), (0, "review_pending", None))

        # Sticky stop never clears even if inputs look healthy
        n, stop, term = b7.compute_dispatch_and_stop(
            spent=b7.START,
            attempted=12,
            pending_count=48,
            wave_pending_count=12,
            duplicates=0,
            net_new_ctx=10,
            awaiting_prior_wave=False,
            awaiting_any=False,
            tripped_stop="duplicate_limit",
        )
        self.assertEqual((n, stop, term), (0, "duplicate_limit", "duplicate_limit"))

        # Spend above CAP fails closed
        with self.assertRaisesRegex(ValueError, "outside"):
            b7.compute_dispatch_and_stop(
                spent=b7.CAP + 0.0001,
                attempted=12,
                pending_count=48,
                wave_pending_count=12,
                duplicates=0,
                net_new_ctx=2,
                awaiting_prior_wave=False,
                awaiting_any=False,
            )


class TestBatch7ClientRatesAndSafety(unittest.TestCase):
    def test_rate_and_reserve_verification(self):
        info = b7.verify_flash_rates_and_reserve()
        self.assertEqual(info["worst_case_two_call_usd"], 0.00396)
        self.assertLessEqual(info["worst_case_two_call_usd"], b7.ROOT_RESERVE)

        # Doubled Flash rates invalidate $0.004 reserve -> fails closed
        with mock.patch.dict(b7.OFF_PEAK_PRICING_PER_1M, {"deepseek-flash": (0.006, 0.30, 1.20)}):
            with self.assertRaisesRegex(ValueError, "Unexpected deepseek-flash"):
                b7.verify_flash_rates_and_reserve()

    def test_batch7_client_enforces_envelope_no_truncation_and_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = b7._Batch7Client(
                max_budget_usd=b7.CAP,
                off_peak_only=True,
                initial_usd_spent=b7.START,
                budget_state_path=Path(tmp) / "budget.json",
                call_log_path=Path(tmp) / "calls.jsonl",
                api_key="test-key",
            )
            # Thinking forbidden
            with self.assertRaises(BudgetExceededError):
                client.chat(
                    model="deepseek-flash",
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=100,
                    role="gen",
                    thinking=True,
                )
            # Non-flash model forbidden
            with self.assertRaises(BudgetExceededError):
                client.chat(
                    model="deepseek-v4-pro",
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=100,
                    role="gen",
                )
            # Over 6000-byte blind input rejected (never truncated!)
            with self.assertRaises(BudgetExceededError):
                client.chat(
                    model="deepseek-flash",
                    messages=[{"role": "user", "content": "x" * 5900}],
                    max_tokens=1600,
                    role="indep_verify",
                )
            # Unknown/mismatched usage fails closed
            with mock.patch.object(
                dc.DeepSeekClient,
                "chat",
                return_value=("ok", {"cache_hit_tokens": 0, "cache_miss_tokens": 100, "completion_tokens": 50, "cost_usd": 9.99}),
            ):
                with self.assertRaisesRegex(RuntimeError, "Charge mismatch"):
                    client.chat(
                        model="deepseek-flash",
                        messages=[{"role": "user", "content": "hello"}],
                        max_tokens=100,
                        role="gen",
                    )

    def test_quality_batch7_reclusters_and_blocks_stale_reviews(self):
        base_rows = [
            _synth_row(f"a_{i}", f"fam_a{i:015d}", batch_id=2, track="algo_unit", eligible=True)
            for i in range(72)
        ] + [
            _synth_row(f"c_{i}", f"fam_c{i:015d}", batch_id=2, track="context_unit", eligible=True)
            for i in range(37)
        ]
        fresh_row = _synth_row("r4_q2_001441", "fam_b70000000000001", batch_id=7, track="context_unit", eligible=True)

        # Unreviewed Batch 7 pass is quarantined (net_new_ctx = 0) and returned in awaiting
        summary, awaiting, net_new = b7.quality_batch7(base_rows, [], [fresh_row], [])
        self.assertEqual(summary["eligible"], {"algo_unit": 72, "context_unit": 37})
        self.assertEqual(net_new, 0)
        self.assertEqual(list(awaiting.keys()), ["r4_q2_001441"])

        # Accepted with valid source_sha256 + 2x probe -> net_new_ctx = 1, algo preserved at 72
        valid_rev = {
            "id": "r4_q2_001441",
            "family_id": fresh_row["family_id"],
            "source_sha256": fingerprint(fresh_row),
            "note": "checked contract",
            "probe": "assert(S_r4_q2_001441().f() == 1)",
            "status": "pass",
            "runs": 2,
            "decision": "accept",
        }
        summary2, awaiting2, net_new2 = b7.quality_batch7(base_rows, [], [fresh_row], [valid_rev])
        self.assertEqual(summary2["eligible"], {"algo_unit": 72, "context_unit": 38})
        self.assertEqual(net_new2, 1)
        self.assertEqual(awaiting2, {})

        # Stale source_sha256 fails closed
        stale_rev = dict(valid_rev, source_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "stale"):
            b7.quality_batch7(base_rows, [], [fresh_row], [stale_rev])

    def test_inflight_marker_and_lock_and_call_reconciliation(self):
        # Concurrent lock fails closed
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / b7.LOCK_FILE
            with lp.open("a+", encoding="utf-8") as f1, lp.open("a+", encoding="utf-8") as f2:
                fcntl.flock(f1, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(f2, fcntl.LOCK_EX | fcntl.LOCK_NB)

        # Call reconciliation catches missing/mismatched charges
        ckpt = {"calls": 10, "usd_spent_exact": b7.START, "cache_hit_tokens": 0, "cache_miss_tokens": 0, "completion_tokens": 0}
        att = [{"seed_id": "r4_q2_001441", "root_id": "root_1", "status": "pass", "independently_verified": True, "repair_attempted": False}]
        gen_cost = dc.estimate_cost_usd("deepseek-flash", 0, 1000, 500, is_off_peak=True)
        calls_missing_indep = [{
            "status": "ok", "attempt": 1, "seed_id": "r4_q2_001441", "root_id": "root_1",
            "model": "deepseek-flash", "role": "gen", "is_off_peak": True,
            "cache_hit_tokens": 0, "cache_miss_tokens": 1000, "completion_tokens": 500,
            "cost_usd": round(gen_cost, 8),
        }]
        ledger = {"calls": 11, "usd_spent_exact": b7.START + gen_cost, "cache_hit_tokens": 0, "cache_miss_tokens": 1000, "completion_tokens": 500}
        with self.assertRaisesRegex(ValueError, "Missing Batch 7 indep_verify"):
            b7._check_batch7_calls(att, calls_missing_indep, ckpt, ledger)

    def test_catalog_and_prompt_pins_match_live_files(self):
        b7.verify_pinned_prompts()
        b7.verify_flash_rates_and_reserve()
        self.assertEqual(b7.file_sha256(b7p.BATCH7_OPERATIONS), b7.CATALOG_SHA256)

    def test_sticky_stop_file_and_inflight_marker_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp)
            self.assertIsNone(b7._read_tripped_stop(sd))
            b7._record_tripped_stop(
                sd,
                "duplicate_limit",
                {
                    "attempted": 12,
                    "remaining": 48,
                    "duplicates": 2,
                    "duplicate_rate": 0.166667,
                    "net_new_context_families": 2,
                    "reviewed_net_yield": 0.166667,
                    "cumulative_usd": 2.015,
                    "reviewed_inventory": {},
                },
            )
            self.assertEqual(b7._read_tripped_stop(sd), "duplicate_limit")
            # Attempting to overwrite with a different stop preserves the original sticky stop
            b7._record_tripped_stop(
                sd,
                "exhausted",
                {
                    "attempted": 60,
                    "remaining": 0,
                    "duplicates": 2,
                    "duplicate_rate": 0.033333,
                    "net_new_context_families": 5,
                    "reviewed_net_yield": 0.083333,
                    "cumulative_usd": 2.05,
                    "reviewed_inventory": {},
                },
            )
            self.assertEqual(b7._read_tripped_stop(sd), "duplicate_limit")

            # Corrupt stop file fails closed
            (sd / b7.STOP_FILE).write_text(json.dumps({"stop_reason": "bogus"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Corrupt Batch 7 stop"):
                b7._read_tripped_stop(sd)

            # In-flight marker blocks inspect() fail-closed before touching any data
            (sd / b7.MARKER_FILE).write_text('["r4_q2_001441"]', encoding="utf-8")
            with mock.patch.object(b7, "verify_checkpoint6_snapshot"):
                with self.assertRaisesRegex(ValueError, "Unresolved in-flight Batch 7"):
                    b7.inspect(stage_dir=sd, overlay={"pairs": {}, "all_conservative_flags": []})


if __name__ == "__main__":
    unittest.main()
