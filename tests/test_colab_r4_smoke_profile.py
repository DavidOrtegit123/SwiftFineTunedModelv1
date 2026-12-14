"""Offline tests for scripts/colab_r4_smoke_profile.py (docs/ROUND4_OPUS_S2_SMOKE_BRIEF.md Part 2).

CPU only: a tiny random Qwen2 built with the local tokenizer, mocked Swift reward, no download, no Swift execution.
The end-to-end test is skipped without torch, transformers or the local tokenizer. Run with:
    uv run --offline --with torch --with transformers python -m unittest tests.test_colab_r4_smoke_profile
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts import colab_r4_smoke_profile as S

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAS_STACK = True
except ImportError:
    HAS_STACK = False

REPO = Path(__file__).resolve().parents[1]
TOKENIZER = REPO / S.DRY_RUN_TOKENIZER
HAS_TOKENIZER = (TOKENIZER / "tokenizer.json").is_file() or (TOKENIZER / "tokenizer_config.json").is_file()


class TestStatHelpers(unittest.TestCase):
    def test_percentiles(self):
        p = S.percentiles([4.0, 1.0, 3.0, 2.0, 5.0])
        self.assertEqual((p["n"], p["min"], p["median"], p["max"]), (5, 1.0, 3.0, 5.0))
        self.assertAlmostEqual(p["p90"], 4.6)
        self.assertAlmostEqual(p["mean"], 3.0)
        self.assertIsNone(S.percentiles([])["median"])

    def test_suggest_max_kl_rule(self):
        s = S.suggest_max_kl([0.010, 0.012, 0.011, 0.013, 0.020])
        # p90 = 0.0172, max = 0.020 -> max(0.0344, 0.025) = 0.0344 -> rounded up to 2 sig figs = 0.035
        self.assertAlmostEqual(s["suggested_max_kl"], 0.035)
        self.assertGreaterEqual(s["suggested_max_kl"], 1.25 * 0.020)
        self.assertEqual(s["flagged_loose_default"], S.FLAGGED_LOOSE_MAX_KL)

    def test_suggest_max_kl_needs_four_finite_values(self):
        s = S.suggest_max_kl([0.01, 0.02, float("nan"), float("inf"), 0.03])
        self.assertIsNone(s["suggested_max_kl"])
        self.assertEqual(s["observed"]["n"], 3)

    def test_round_up_two_significant_figures(self):
        self.assertAlmostEqual(S._round_up_2sig(0.0341), 0.035)
        self.assertAlmostEqual(S._round_up_2sig(0.035), 0.035)
        self.assertAlmostEqual(S._round_up_2sig(1234.0), 1300.0)
        self.assertEqual(S._round_up_2sig(0.0), 0.0)

    def test_lr_schedules(self):
        sft = S.sft_lr_lambda(20)
        self.assertAlmostEqual(sft(0), 1.0)  # warmup of 1 step at 20 total
        self.assertGreaterEqual(min(sft(s) for s in range(20)), 0.05)
        grpo = S.grpo_lr_lambda(10)
        self.assertAlmostEqual(grpo(0), 1 / 3)
        self.assertAlmostEqual(grpo(10), 0.1)
        self.assertTrue(all(0.0 < grpo(s) <= 1.0 for s in range(12)))


class TestToyFixtures(unittest.TestCase):
    def test_toy_rows_shape(self):
        rows = S.toy_rows()
        self.assertEqual(len(rows), len(S.TOY_TASKS))
        self.assertGreaterEqual(sum(bool(r["context"]) for r in rows), 2)
        for r in rows:
            self.assertTrue(r["smoke_fixture"])
            self.assertNotIn("assistant", r)  # SFT targets are base-model greedy, never hand-written
            self.assertIn(r["entrypoint"], r["user"])
            self.assertEqual(r["kind"], "unit_assert")
        self.assertEqual(len({r["id"] for r in rows}), len(rows))

    def test_toy_rows_clear_heldout_dedup(self):
        from data_gen.dedup import HeldOutDedup
        dd = HeldOutDedup()
        for r in S.toy_rows():
            hit, why = dd.check(r["user"], "", context=r["context"], tests=r["tests"], entrypoint=r["entrypoint"])
            self.assertFalse(hit, f"{r['id']}: {why}")

    def test_mock_score_never_runs_swift(self):
        item = S.toy_rows()[0]
        a, _ = S.mock_score(item, "```swift\nfunc x() {}\n```")
        b, _ = S.mock_score(item, "no code")
        self.assertTrue(math.isfinite(a) and math.isfinite(b))

    def test_launcher_bundles_profiler(self):
        from scripts.make_phase_launcher import DEFAULT_PATHS
        self.assertIn("scripts/colab_r4_smoke_profile.py", DEFAULT_PATHS)
        for dep in ("scripts/bf16_optim.py", "scripts/train_state.py", "scripts/colab_phase2_sft.py",
                    "scripts/colab_phase3_grpo.py", "scripts/colab_soup_sweep.py", "eval"):
            self.assertIn(dep, DEFAULT_PATHS)

    def test_parse_args_dry_run_caps(self):
        a = S.parse_args(["--cpu-dry-run", "--output-dir", "/tmp/x"])
        self.assertLessEqual(a.sft_target_tokens, 24)
        self.assertLessEqual(a.max_new_tokens, 16)
        self.assertEqual(sorted(a.precision_list), ["bf16_kahan", "fp32_master_bf16"])


@unittest.skipUnless(HAS_STACK and HAS_TOKENIZER, "needs torch, transformers and the local tokenizer")
class TestCpuDryRun(unittest.TestCase):
    """One end-to-end dry run shared by the schema assertions below."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        out = Path(cls.tmp.name) / "run"
        cls.backup = Path(cls.tmp.name) / "drive"
        cls.rep = S.run(S.parse_args(["--cpu-dry-run", "--output-dir", str(out), "--backup-dir", str(cls.backup),
                                      "--sft-steps", "3", "--grpo-steps", "4", "--seed", "7"]))
        cls.out = out

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_report_on_disk_matches(self):
        disk = json.loads((self.out / S.REPORT_FILE).read_text())
        self.assertEqual(disk["version"], S.REPORT_VERSION)
        self.assertEqual(disk["checks"], self.rep["checks"])
        mirrored = self.backup / "r4_smoke_profile_report" / S.REPORT_FILE
        self.assertTrue(mirrored.is_file())

    def test_engineering_only_flags(self):
        r = self.rep
        self.assertTrue(r["engineering_only"])
        self.assertFalse(r["efficacy_claims"])
        self.assertFalse(r["heldout_eval_files_read"])
        self.assertEqual(r["data"]["sft_targets"], "base_model_greedy")
        self.assertEqual(r["grpo"]["reward_backend"], "mock (dry run)")

    def test_all_checks_pass(self):
        self.assertTrue(self.rep["all_checks_passed"], self.rep["checks"])
        for key in ("sft_fp32_master_bf16_resume", "sft_bf16_kahan_resume", "grpo_reload", "soup"):
            self.assertIn(key, self.rep["checks"])

    def test_both_precisions_profiled(self):
        sft = self.rep["sft"]
        self.assertEqual(set(sft), {"fp32_master_bf16", "bf16_kahan"})
        self.assertEqual(sft["bf16_kahan"]["optimizer"], "KahanAdamW")
        self.assertEqual(sft["fp32_master_bf16"]["optimizer"], "AdamW")
        for s in sft.values():
            self.assertEqual(s["steps"], 3)
            self.assertTrue(s["finite"])
            self.assertGreater(s["update"]["frac_moved"], 0)
            self.assertGreater(s["update"]["rmsnorm_frac_moved"], 0)
            self.assertIn("timing", s)

    def test_resume_parity(self):
        for p, s in self.rep["sft"].items():
            res = s["resume"]
            self.assertFalse(res["skipped"])
            self.assertTrue(res["passed"], p)
            self.assertEqual(res["step_dtypes"], ["torch.float32"])
        self.assertEqual(self.rep["sft"]["bf16_kahan"]["resume"]["master_lo_dtypes"], ["torch.int16"])

    def test_grpo_step_kl_calibration(self):
        g = self.rep["grpo"]
        self.assertEqual(g["precision"], S.GRPO_PRECISION)
        self.assertEqual(g["steps"], 4)
        st = g["step_kl"]
        self.assertEqual(st["n"] + g["skipped_steps"], 4)
        if st["n"]:
            self.assertLessEqual(st["min"], st["median"])
            self.assertLessEqual(st["median"], st["p90"])
            self.assertLessEqual(st["p90"], st["max"])
        cal = g["max_kl_calibration"]
        self.assertEqual(cal["observed"]["n"], st["n"])
        if st["n"] >= 4:
            self.assertGreaterEqual(cal["suggested_max_kl"], 1.25 * st["max"])
        self.assertTrue(g["reload"]["passed"])
        self.assertEqual(g["reload"]["bf16_elements_differ"], 0)

    def test_soup_uses_fp32_parents(self):
        soup = self.rep["soup"]
        self.assertTrue(soup["passed"])
        self.assertEqual(soup["fp32_parents_auto"]["parent_precision"], {"sft": "fp32", "grpo": "fp32"})
        self.assertEqual(soup["fp32_parents_never"]["parent_precision"], {"sft": "bf16", "grpo": "bf16"})
        for a in ("0.20", "0.35", "0.50"):
            self.assertIn(a, soup["fp32_parents_auto"]["soup_bf16_cast"])


if __name__ == "__main__":
    unittest.main()
