"""Offline tests for the read-only v3 HumanEval contamination aggregation and sensitivity helpers."""
from __future__ import annotations

import math
import unittest

from data_gen.round4_v3_he_contamination import (
    build_adjudication,
    diff_in_diff,
    exposure_lists,
    parse_verdicts,
    permutation_p,
    subset_pass,
    wilson,
)


def rec(split, task, cls, eq=False, unc=False, origin="section1"):
    return {"split": split, "he": task, "class": cls, "equivalent": eq, "uncertain": unc, "origin": origin}


class TestWilson(unittest.TestCase):
    def test_matches_reference_values(self):
        lo, hi = wilson(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=4)
        self.assertAlmostEqual(hi, 0.7634, places=4)
        lo, hi = wilson(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.2775, places=4)
        self.assertEqual(wilson(0, 0), (0.0, 0.0))


class TestVerdicts(unittest.TestCase):
    def test_identical_duplicates_ok_conflicts_rejected(self):
        v = parse_verdicts(["1|partial|||a", "2|generic|1||b", "1|partial|||a", "3|substantive||1|c"])
        self.assertEqual(v[1]["class"], "partial")
        self.assertIs(v[2]["equivalent"], True)
        self.assertIs(v[3]["uncertain"], True)
        with self.assertRaises(ValueError):
            parse_verdicts(["1|partial|||a", "1|generic|0||a"])
        with self.assertRaises(ValueError):
            parse_verdicts(["1|leaky|||a"])
        with self.assertRaises(ValueError):
            parse_verdicts(["1|partial|1||equivalent only allowed for generic"])

    def test_build_adjudication_requires_exact_coverage(self):
        cands = [{"split": "sft_train", "he": "HumanEval_3_below_zero", "content_key": "a"},
                 {"split": "rl_problems", "he": "HumanEval_3_below_zero", "content_key": "b"}]
        out = build_adjudication(cands, parse_verdicts(["0|substantive|||x", "1|false_positive|||y"]), "section1")
        self.assertEqual([r["class"] for r in out], ["substantive", "false_positive"])
        self.assertTrue(all(r["origin"] == "section1" and r["index"] == i for i, r in enumerate(out)))
        with self.assertRaises(ValueError):
            build_adjudication(cands, parse_verdicts(["0|substantive|||x"]), "section1")
        with self.assertRaises(ValueError):
            build_adjudication(cands, parse_verdicts(["0|generic|0||x", "1|generic|0||y", "2|generic|0||z"]),
                               "section1")


class TestExposure(unittest.TestCase):
    def test_most_severe_level_and_training_union(self):
        recs = [
            rec("sft_train", "HumanEval_1_a", "partial"),
            rec("sft_train", "HumanEval_1_a", "substantive"),
            rec("rl_problems", "HumanEval_2_b", "partial"),
            rec("sft_train", "HumanEval_3_c", "generic", eq=True),
            rec("sft_train", "HumanEval_4_d", "generic", eq=False),
            rec("sft_val", "HumanEval_5_e", "substantive", unc=True),
            rec("sft_train", "HumanEval_6_f", "false_positive"),
        ]
        ex = exposure_lists(recs)
        self.assertEqual(ex["sft_train"]["strict"], ["HumanEval_1_a"])
        self.assertEqual(ex["sft_train"]["broad"], ["HumanEval_1_a"])
        self.assertEqual(ex["sft_train"]["functional"], ["HumanEval_1_a", "HumanEval_3_c"])
        self.assertEqual(ex["training"]["broad"], ["HumanEval_1_a", "HumanEval_2_b"])
        self.assertEqual(ex["sft_val"]["strict"], ["HumanEval_5_e"])
        self.assertEqual(ex["sft_val"]["strict_certain"], [])
        self.assertEqual(ex["training"]["strict_certain"], ["HumanEval_1_a"])

    def test_sorted_by_humaneval_number(self):
        recs = [rec("sft_train", "HumanEval_10_x", "substantive"), rec("sft_train", "HumanEval_9_y", "substantive")]
        self.assertEqual(exposure_lists(recs)["sft_train"]["strict"], ["HumanEval_9_y", "HumanEval_10_x"])


class TestSensitivityMath(unittest.TestCase):
    def test_subset_pass_counts_only_listed_tasks(self):
        k, n, rate, lo, hi = subset_pass({"a": True, "b": False, "c": True}, ["a", "b"])
        self.assertEqual((k, n, rate), (1, 2, 0.5))
        self.assertTrue(lo < 0.5 < hi)
        self.assertEqual(subset_pass({"a": True}, [])[:3], (0, 0, 0.0))

    def test_diff_in_diff_and_seeded_permutation(self):
        tasks = [f"t{i}" for i in range(20)]
        exposed = tasks[:5]
        base = {t: False for t in tasks}
        model = {t: (t in exposed) for t in tasks}
        self.assertAlmostEqual(diff_in_diff(model, base, exposed, tasks), 1.0)
        p = permutation_p(model, base, exposed, tasks, n_perm=2000, seed=0)
        self.assertTrue(0 < p < 0.01)
        self.assertEqual(permutation_p(model, base, exposed, tasks, n_perm=2000, seed=0), p)
        flat = {t: True for t in tasks}
        self.assertEqual(diff_in_diff(flat, base, exposed, tasks), 0.0)
        self.assertEqual(permutation_p(flat, base, exposed, tasks, n_perm=500, seed=0), 1.0)


if __name__ == "__main__":
    unittest.main()
