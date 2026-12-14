"""Controls for the Round 4 §2 detector variants (offline, $0). The authoritative screen is never modified."""
import unittest

from data_gen import round4_overlap_screen as S
from data_gen import round4_detector_variants as V


def row(assistant="", user=""):
    return {"source": "r4_deepseek_algo_unit", "user": user, "assistant": assistant}


class VariantCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tasks, missing = S.load_eval_tasks()
        assert not missing
        cls.base = S.prepare_tasks(tasks)
        tasks2, _ = S.load_eval_tasks()
        cls.dropped = V.filter_simple_arrays(tasks2)
        cls.filtered = S.prepare_tasks(tasks2)

    def block(self, rec, *, label_only=False, filtered=False):
        prep = self.filtered if filtered else self.base
        return V.blocking(V.detect_hits_variant(rec, prep, label_only=label_only))

    def sig(self, rec, task, **kw):
        prep = self.filtered if kw.pop("filtered", False) else self.base
        hits = {h["task"]: h["signals"] for h in V.detect_hits_variant(rec, prep, label_only=kw.pop("label_only", False))}
        return hits.get(task, {})


class LabelOnlyTests(VariantCase):
    def test_type_versus_label_control(self):
        rec = row("func parse(_ raw: String) -> [String] { raw.split(separator: \",\").map(String.init) }")
        self.assertIn("S_sig", self.sig(rec, "SwiftEval_0", label_only=False))
        self.assertIn("SwiftEval_0", self.block(rec))
        self.assertNotIn("S_sig", self.sig(rec, "SwiftEval_0", label_only=True))
        self.assertNotIn("SwiftEval_0", self.block(rec, label_only=True))

    def test_genuine_labeled_call_control(self):
        rec = row("let value = try parse(string: input)\nprint(value)")
        for lo in (False, True):
            self.assertIn("S_sig", self.sig(rec, "SwiftEval_0", label_only=lo))
            self.assertEqual(self.block(rec, label_only=lo)["SwiftEval_0"]["tier"], "strong")

    def test_labeled_definition_with_generic_types_is_kept(self):
        rec = row("func has_close_elements(numbers: Dictionary<String, Double>, threshold: Double) -> Bool { false }")
        self.assertEqual(self.block(rec, label_only=True)["HumanEval_0_has_close_elements"]["tier"], "strong")
        self.assertIn("S_sig", self.sig(rec, "HumanEval_0_has_close_elements", label_only=True))

    def test_untyped_cross_language_parameters_are_labels(self):
        rec = row("def is_sorted(lst):\n    return lst == sorted(lst)")
        for lo in (False, True):
            self.assertIn("S_sig", self.sig(rec, "HumanEval_126_is_sorted", label_only=lo))

    def test_argument_value_after_colon_is_not_a_label(self):
        rec = row("let r = compare(a: game, b: guess)")
        self.assertIn("S_sig", self.sig(rec, "HumanEval_152_compare", label_only=False))
        self.assertNotIn("S_sig", self.sig(rec, "HumanEval_152_compare", label_only=True))

    def test_label_identifiers(self):
        self.assertEqual(V.label_identifiers("_ raw: String"), {"", "raw"})
        self.assertEqual(V.label_identifiers("numbers: [String: Int], threshold: Double = 0.5"),
                         {"numbers", "threshold"})
        self.assertEqual(V.label_identifiers("a, b=3"), {"a", "b"})


class ArrayFilterTests(VariantCase):
    def test_simple_array_predicate(self):
        for lit in ("[0,1,2,3,4,5]", "[6,5,4,3,2,1,0]", "[0,0,0,0,0,0]", "[-6,-5,-4,-3,-2]", "[8,8,8,8,8,8,8,8]"):
            self.assertTrue(V.is_simple_int_array(lit), lit)
        for lit in ("[1,3,2,4,5,6,7]", "[1,2,2,2,3,4]", "[2,4,6,8,10]", "[1.0,2.0,3.0,4.0,5.0]", "[5]",
                    '["a","b","c","d","e"]', "[1,-2,2,-2,5,-5,4,-4]"):
            self.assertFalse(V.is_simple_int_array(lit), lit)

    def test_simple_array_no_longer_counts(self):
        self.assertGreater(self.dropped, 0)
        rec = row("let xs = [1, 2, 3, 4, 5, 6, 7]\nprint(xs.count)")
        self.assertIn("S_lit", self.sig(rec, "HumanEval_126_is_sorted"))
        self.assertNotIn("S_lit", self.sig(rec, "HumanEval_126_is_sorted", filtered=True))

    def test_distinctive_array_control_is_kept(self):
        rec = row("let xs = [1, 3, 2, 4, 5, 6, 7]\nprint(xs.count)")
        for f in (False, True):
            self.assertIn("[1,3,2,4,5,6,7]", self.sig(rec, "HumanEval_126_is_sorted", filtered=f).get("S_lit", []))
            self.assertEqual(self.block(rec, filtered=f)["HumanEval_126_is_sorted"]["tier"], "medium")


class FidelityTests(VariantCase):
    def test_baseline_variant_equals_authoritative_detector(self):
        recs = [
            row("func parse(_ raw: String) -> Int { 0 }"),
            row("func has_close_elements_with_tolerance(numbers: [Double], threshold: Double) -> Bool { false }"),
            row("def has_close_elements(numbers, threshold):\n    return False"),
            row("let xs = [1, 2, 3, 4, 5, 6, 7]", user="Sort the list in ascending order " * 10),
            {"id": "humaneval_12", "user": "x", "assistant": "func longest(strings: [String]) -> String? { nil }"},
        ]
        for rec in recs:
            self.assertEqual(V.detect_hits_variant(rec, self.base, label_only=False), S.detect_hits(rec, self.base))


class VerdictReuseTests(unittest.TestCase):
    def setUp(self):
        sig = {"S_lit": ["[0,1,2,3,4,5]"]}
        self.rows = [
            {"id": "r1", "split": "sft", "family": "fA", "content_key": "c1", "hits": [{"task": "T1", "signals": sig}]},
            {"id": "r1", "split": "rl", "family": "fA", "content_key": "c1r", "hits": []},
            {"id": "r2", "split": "sft", "family": "fB", "content_key": "c2", "hits": [{"task": "T2", "signals": sig}]},
        ]
        self.cur = {("r1", "sft"): "c1", ("r1", "rl"): "c1r", ("r2", "sft"): "c2"}

    def fp(self, rid, fam, task, verdict="false_positive", uncertain=False):
        return {"id": rid, "family": fam, "task": task, "verdict": verdict, "uncertain": uncertain}

    def test_unique_complete_verdicts_are_usable(self):
        res = V.validate_verdicts([self.fp("r1", "fA", "T1"), self.fp("r2", "fB", "T2")], self.rows, self.cur,
                                  {"fA", "fB"})
        self.assertEqual(res["usable_false_positive"], {("r1", "T1"), ("r2", "T2")})
        self.assertTrue(res["complete"])
        self.assertEqual(res["problems"], [])

    def test_conflicting_verdicts_stay_open(self):
        rv = [self.fp("r1", "fA", "T1"), self.fp("r1", "fA", "T1", verdict="derived"), self.fp("r2", "fB", "T2")]
        res = V.validate_verdicts(rv, self.rows, self.cur, {"fA", "fB"})
        self.assertNotIn(("r1", "T1"), res["usable_false_positive"])
        self.assertIn({"key": ["r1", "T1"], "problem": "conflicting_verdicts"}, res["problems"])

    def test_family_content_missing_and_unmatched_verdicts_fail(self):
        cur = {**self.cur, ("r1", "rl"): "changed"}
        rv = [self.fp("r1", "fA", "T1"), self.fp("r2", "fX", "T2"), self.fp("r2", "fB", "T9")]
        res = V.validate_verdicts(rv, self.rows, cur, {"fA", "fB"})
        self.assertEqual(res["usable_false_positive"], set())
        probs = {(tuple(p["key"]), p["problem"]) for p in res["problems"]}
        self.assertIn((("r1", "T1"), "content_changed_or_missing"), probs)
        self.assertIn((("r2", "T2"), "family_mismatch"), probs)
        self.assertIn((("r2", "T9"), "no_matching_checkpoint10_hit"), probs)

    def test_missing_verdict_marks_incomplete(self):
        res = V.validate_verdicts([self.fp("r1", "fA", "T1")], self.rows, self.cur, {"fA", "fB"})
        self.assertFalse(res["complete"])
        self.assertIn({"key": ["r2", "T2"], "problem": "missing_verdict"}, res["problems"])

    def test_uncertain_false_positive_is_not_usable(self):
        res = V.validate_verdicts([self.fp("r1", "fA", "T1", uncertain=True), self.fp("r2", "fB", "T2")],
                                  self.rows, self.cur, {"fA", "fB"})
        self.assertNotIn(("r1", "T1"), res["usable_false_positive"])


if __name__ == "__main__":
    unittest.main()
