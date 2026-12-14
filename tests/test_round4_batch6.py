"""Offline mock tests for the separately gated Batch 6 (117-attempt) launcher."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from data_gen import round4_batch6 as b6


def _setup_mock_checkpoint5(root: Path) -> None:
    snap = b6.BASE / "checkpoint5_partial_snapshot"
    shutil.copytree(snap, root / snap.name)
    shutil.copytree(b6.BASE / "checkpoint4_review", root / "checkpoint4_review")
    shutil.copytree(b6.BASE / "checkpoint5_audit", root / "checkpoint5_audit")
    for name in b6.read(snap / "sha256.json"):
        if name == "quality_flags.jsonl":
            continue
        shutil.copyfile(snap / name, root / name)


class TestBatch6Launcher(unittest.TestCase):
    def test_limits_shortened_dispatches_and_stops(self):
        summary = {"track_minimum_met": False}
        # Normal full wave (12) and shortened catalog waves (Wave 5 = 11, Wave 9 = 10)
        self.assertEqual(b6.wave_size(b6.START, 117, 12, summary, {}), 12)
        self.assertEqual(b6.wave_size(b6.START, 69, 11, summary, {}), 11)
        self.assertEqual(b6.wave_size(b6.START, 22, 10, summary, {}), 10)
        # Shortened dispatch when reserve budget < full wave
        self.assertEqual(b6.wave_size(b6.CAP - 0.015, 20, 12, summary, {}), 3)
        self.assertEqual(b6.wave_size(b6.CAP - 0.005, 10, 10, summary, {}), 1)
        self.assertEqual(b6.wave_size(b6.CAP - 0.001, 10, 10, summary, {}), 0)
        # Pending review blocks
        self.assertEqual(b6.wave_size(b6.START, 105, 12, summary, {"r4_q2_001321": {}}), 0)
        # Quotas met stops
        self.assertEqual(b6.wave_size(b6.START, 105, 12, {"track_minimum_met": True}, {}), 0)
        # Cumulative duplicate_limit (> 10% of attempted = 117 - remaining)
        self.assertEqual(b6.wave_size(b6.START, 105, 12, summary, {}, duplicates=2), 0)  # 2/12 = 16.7% > 10%
        self.assertEqual(b6.wave_size(b6.START, 105, 12, summary, {}, duplicates=1), 12)  # 1/12 = 8.3% <= 10%
        self.assertEqual(b6.wave_size(b6.START, 93, 12, summary, {}, duplicates=3), 0)  # 3/24 = 12.5% > 10%
        self.assertEqual(b6.wave_size(b6.START, 93, 12, summary, {}, duplicates=2), 12)  # 2/24 = 8.3% <= 10%
        # Sticky tripped stop never resets
        self.assertEqual(b6.wave_size(b6.START, 105, 12, summary, {}, duplicates=0, tripped_stop="duplicate_limit"), 0)
        # Bounds checking
        for spent, rem, wp in [
            (b6.START, 118, 12),
            (b6.CAP + 0.01, 10, 10),
            (b6.START - 0.01, 10, 10),
            (b6.START, 10, 11),
        ]:
            with self.assertRaises(ValueError):
                b6.wave_size(spent, rem, wp, summary, {})

    def test_no_implicit_spend(self):
        if not (b6.BASE / "r4_call_log.jsonl").exists():
            self.skipTest("No local ledger")
        fake_report = {"tripped_stop": None}
        with (
            patch.object(b6, "inspect", return_value=(fake_report, {}, [], [])),
            patch.object(b6, "generate") as gen,
            patch("sys.argv", ["batch6"]),
            patch("builtins.print"),
        ):
            b6.main()
            gen.assert_not_called()

    def test_mocked_staging_interruption_restart_review_exclusions_and_stops(self):
        snap = b6.BASE / "checkpoint5_partial_snapshot"
        if not snap.exists():
            self.skipTest("Local checkpoint 5 snapshot required")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _setup_mock_checkpoint5(root)

            # Stage queue and verify baseline 92/104, exact 117-ID digest, and 3 skips excluded.
            b6.batch6_queue(root, stage=True)
            report, awaiting, wave, rows = b6.inspect(root)
            self.assertEqual(report["reviewed_inventory"]["eligible"], {"algo_unit": 92, "context_unit": 104})
            self.assertEqual(report["reviewed_inventory"]["deficits"], {"algo_unit": 8, "context_unit": 0})
            self.assertEqual(report["attempted"], 0)
            self.assertEqual(report["remaining"], 117)
            self.assertEqual(report["active_wave"], 1)
            self.assertEqual(report["next_wave"], 12)
            self.assertEqual(report["approved_117_ids_sha256"], b6.APPROVED_117_IDS_SHA256)
            self.assertEqual(report["skipped_seed_ids"], ["r4_q2_001373", "r4_q2_001425", "r4_q2_001428"])
            self.assertEqual([i.seed_id for i in wave], [f"r4_q2_{s:06d}" for s in range(1321, 1333)])

            # Truncated queue fails closed.
            backup = (root / b6.BATCH6_QUEUE).read_bytes()
            (root / b6.BATCH6_QUEUE).write_bytes(backup[:-40])
            with self.assertRaises(ValueError):
                b6.inspect(root)
            (root / b6.BATCH6_QUEUE).write_bytes(backup)

            # Tampered audit decisions fail closed.
            dec_path = root / "checkpoint5_audit/audit_decisions.jsonl"
            dec_backup = dec_path.read_bytes()
            dec_path.write_bytes(dec_backup + b"\n")
            with self.assertRaisesRegex(ValueError, "audit decisions"):
                b6.inspect(root)
            dec_path.write_bytes(dec_backup)

            # Unresolved in-flight marker blocks restart until manually reconciled.
            marker = root / b6.MARKER
            marker.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "in-flight"):
                b6.inspect(root)
            marker.rename(root / "simulated_interruption.json")

            # Mock Wave 1: 1 blind pass + 11 parse failures (no duplicates).
            sample = ("Obsidian fixture prompt", "", "fixtureBatch6Entry", "sentinel", "privateChecks")
            payload = {
                "choices": [{"message": {"content": "mock\nreply"}}],
                "usage": {"prompt_tokens": 500, "prompt_cache_hit_tokens": 0,
                                 "prompt_cache_miss_tokens": 500, "completion_tokens": 500},
            }
            balance = {"is_available": True, "balance_infos": [{"currency": "USD", "total_balance": "5.0"}]}
            with (
                patch.object(b6, "CompilePool"),
                patch.object(b6, "swift_version", return_value="Swift version 6.4.2"),
                patch.object(b6, "is_off_peak_utc", return_value=(True, "mock")),
                patch("data_gen.deepseek_client.is_off_peak_utc", return_value=(True, "mock")),
                patch("data_gen.deepseek_client.load_api_key", return_value="mock"),
                patch.object(b6._Batch4Client, "get_balance", return_value=balance),
                patch.object(b6, "HeldOutDedup") as public,
                patch.object(b6, "load_prior_v3_index") as prior,
                patch("data_gen.round4_deepseek_synth.parse_five_sections", side_effect=[sample] + [None] * 11),
                patch("data_gen.round4_deepseek_synth.verify_in_docker_deterministic", return_value=(True, "pass", "")),
                patch("urllib.request.urlopen") as http,
            ):
                public.return_value.check.return_value = (False, "")
                prior.return_value.check_record.return_value = (False, "")
                http.return_value.__enter__.return_value.read.return_value = json.dumps(payload).encode()

                b6.generate(root, wave, rows)
                self.assertEqual(http.call_count, 13)  # 12 gen + 1 blind verify

                # Pending review blocks next wave and holds reviewed inventory at 92/104.
                report, awaiting, blocked, _ = b6.inspect(root)
                self.assertEqual(report["attempted"], 12)
                self.assertEqual(report["remaining"], 105)
                self.assertEqual(report["stop_reason"], "review_pending")
                self.assertEqual(len(awaiting), 1)
                self.assertEqual(blocked, [])
                self.assertEqual(report["reviewed_inventory"]["eligible"], {"algo_unit": 92, "context_unit": 104})
                with self.assertRaises(ValueError):
                    b6.generate(root, blocked, rows)

                # Local boundary review accepts the candidate -> 93/104, Wave 2 unblocked.
                with patch.object(b6, "verify_in_docker_deterministic", return_value=(True, "pass", "")):
                    b6.review(root, awaiting, {next(iter(awaiting)): ["contract ok", "assert(mockBoundaryCheck)"]})
                report, awaiting, next_wave, _ = b6.inspect(root)
                self.assertEqual(awaiting, {})
                self.assertEqual(report["reviewed_inventory"]["eligible"], {"algo_unit": 93, "context_unit": 104})
                self.assertEqual(report["active_wave"], 2)
                self.assertEqual(next_wave[0].seed_id, "r4_q2_001333")
                self.assertAlmostEqual(report["increment_usd"], 13 * 0.000375)
                self.assertEqual(http.call_count, 13)

                # Sticky stop cannot be reset across restarts.
                b6._record_tripped_stop(root, "duplicate_limit", report)
                stopped_report, _, stopped_wave, _ = b6.inspect(root)
                self.assertEqual(stopped_report["next_wave"], 0)
                self.assertEqual(stopped_report["stop_reason"], "duplicate_limit")
                self.assertEqual(stopped_wave, [])

    def test_wave5_and_wave9_respect_skips_and_wave_boundaries(self):
        snap = b6.BASE / "checkpoint5_partial_snapshot"
        if not snap.exists():
            self.skipTest("Local checkpoint 5 snapshot required")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _setup_mock_checkpoint5(root)
            q_path = b6.batch6_queue(root, stage=True)
            rows = b6._read_jsonl(q_path)
            b6_rows = [r for r in rows[1320:1440] if r["seed_id"] not in b6.SKIP_SEED_IDS]
            wave_counts = {}
            for r in b6_rows:
                w = b6._wave_index(r["seed_id"])
                wave_counts[w] = wave_counts.get(w, 0) + 1
            self.assertEqual(wave_counts, {1: 12, 2: 12, 3: 12, 4: 12, 5: 11, 6: 12, 7: 12, 8: 12, 9: 10, 10: 12})
            self.assertEqual(sum(wave_counts.values()), 117)


if __name__ == "__main__":
    unittest.main()
