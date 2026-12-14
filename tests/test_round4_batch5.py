import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_gen import round4_batch5 as b


class TestBatch5(unittest.TestCase):
    def test_limits(self):
        summary = {"track_minimum_met": False}
        self.assertEqual(b.wave_size(b.START, 72, summary, {}), 12)
        self.assertEqual(b.wave_size(b.CAP - .005, 10, summary, {}), 1)
        self.assertEqual(b.wave_size(b.CAP - .001, 10, summary, {}), 0)
        self.assertEqual(b.wave_size(b.START, 72, summary, {"x": 1}), 0)
        self.assertEqual(b.wave_size(b.START, 72, {"track_minimum_met": True}, {}), 0)
        for spent, pending in [(b.START, 73), (b.CAP + .01, 5), (0, 10)]:
            with self.assertRaises(ValueError):
                b.wave_size(spent, pending, summary, {})

    def test_no_implicit_spend(self):
        with patch.object(b, "inspect", return_value=({}, {}, [], [])), patch.object(b, "generate") as gen:
            if not (b.BASE / "r4_call_log.jsonl").exists():
                self.skipTest("No local ledger")
            with patch("sys.argv", ["batch5"]), patch("builtins.print"):
                b.main()
            gen.assert_not_called()

    def test_duplicate_stop(self):
        summary = {"track_minimum_met": False}
        self.assertEqual(b.wave_size(b.START, 60, summary, {}, 3), 0)
        self.assertEqual(b.wave_size(b.START, 48, summary, {}, 4), 0)
        self.assertEqual(b.wave_size(b.START, 52, summary, {}, 2), 12)

    def test_mocked_wave_and_restart(self):
        snap = b.BASE / "checkpoint4_snapshot"
        if not snap.exists():
            self.skipTest("Local checkpoint required")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree(snap, root / snap.name)
            shutil.copytree(b.BASE / "checkpoint4_review", root / "checkpoint4_review")
            for name in b.read(snap / "sha256.json"):
                shutil.copyfile(snap / name, root / name)
            b.batch5_queue(root, stage=True)
            result, _, wave, rows = b.inspect(root)
            self.assertEqual(result["reviewed_inventory"]["eligible"], {"algo_unit": 93, "context_unit": 104})
            self.assertEqual(wave[0].seed_id, "r4_q2_001249")
            self.assertEqual(len(wave), 12)
            backup = (root / b.BATCH5_QUEUE).read_bytes()
            (root / b.BATCH5_QUEUE).write_bytes(backup[:-30])
            with self.assertRaises(ValueError):
                b.inspect(root)
            (root / b.BATCH5_QUEUE).write_bytes(backup)
            marker = root / b.MARKER
            marker.write_text("[]")
            with self.assertRaisesRegex(ValueError, "in-flight"):
                b.inspect(root)
            marker.rename(root / "simulated_interruption")
            sample = ("Moonstone quartz fixture", "", "fixtureEntry", "sentinel", "privateChecks")
            payload = {"choices": [{"message": {"content": "mock\nreply"}}],
                       "usage": {"prompt_tokens": 500, "prompt_cache_hit_tokens": 0,
                                 "prompt_cache_miss_tokens": 500, "completion_tokens": 500}}
            balance = {"is_available": True, "balance_infos": [{"currency": "USD", "total_balance": "1"}]}
            with (patch.object(b, "CompilePool"), patch.object(b, "swift_version", return_value="Swift version 6.4.2"),
                  patch.object(b, "is_off_peak_utc", return_value=(True, "mock")),
                  patch("data_gen.deepseek_client.is_off_peak_utc", return_value=(True, "mock")),
                  patch("data_gen.deepseek_client.load_api_key", return_value="mock"),
                  patch.object(b._Batch4Client, "get_balance", return_value=balance),
                  patch.object(b, "HeldOutDedup") as public, patch.object(b, "load_prior_v3_index") as prior,
                  patch("data_gen.round4_deepseek_synth.parse_five_sections", side_effect=[sample]+[None]*11),
                  patch("data_gen.round4_deepseek_synth.verify_in_docker_deterministic", return_value=(True,"pass","")),
                  patch("urllib.request.urlopen") as http):
                public.return_value.check.return_value = (False,"")
                prior.return_value.check_record.return_value = (False,"")
                http.return_value.__enter__.return_value.read.return_value = json.dumps(payload).encode()
                b.generate(root, wave, rows)
                self.assertEqual(http.call_count, 13)
                result, awaiting, blocked, _ = b.inspect(root)
                self.assertEqual(result["attempted"], 12)
                self.assertEqual(len(awaiting), 1)
                self.assertEqual(blocked, [])
                self.assertEqual(result["reviewed_inventory"]["eligible"]["algo_unit"], 93)
                with self.assertRaises(ValueError):
                    b.generate(root, blocked, rows)
                with patch.object(b, "verify_in_docker_deterministic", return_value=(True,"pass","")):
                    b.review(root, awaiting, {next(iter(awaiting)): ["fixture", "assert(mockBoundary)"]})
                result, _, next_wave, _ = b.inspect(root)
                self.assertEqual(result["reviewed_inventory"]["eligible"]["algo_unit"], 94)
                self.assertEqual(next_wave[0].seed_id, "r4_q2_001261")
                self.assertAlmostEqual(result["increment_usd"], 13 * .000375)
                self.assertEqual(http.call_count, 13)
