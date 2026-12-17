"""Calibrated tier spec: form quotas, split sizing, the pilot band rule and lint (offline, no Swift execution)."""
from __future__ import annotations

import unittest

from data_gen import round4_tier_spec as S

TASK_SECTIONS = {
    "TASK": "Return the number of even values.",
    "CONTEXT": "",
    "HEADER": "func countEven(_ xs: [Int]) -> Int",
    "SOLUTION": "func countEven(_ xs: [Int]) -> Int {\n    xs.filter { $0 % 2 == 0 }.count\n}",
    "TESTS": "assert(countEven([1, 2, 4]) == 2)\nassert(countEven([]) == 0)\nassert(countEven([3]) == 0)",
    "WRONG": "func countEven(_ xs: [Int]) -> Int {\n    xs.count\n}",
}


def sections(**over) -> dict:
    return {**TASK_SECTIONS, **over}


class ConstantsTests(unittest.TestCase):
    def test_brief_numbers(self):
        self.assertEqual(S.FORMS, ("algorithm", "context_function", "context_type"))
        self.assertEqual(S.FORM_SHARES, {"algorithm": 4, "context_function": 3, "context_type": 3})
        self.assertEqual(S.FORM_TRACK, {"algorithm": "algo_unit", "context_function": "context_unit",
                                        "context_type": "context_unit"})
        self.assertEqual(S.SPLITS, ("dev_cal", "sealed_cal"))
        self.assertEqual((S.PILOT_SIZE, S.TARGET_PER_SPLIT, S.MIN_PER_SPLIT, S.MAX_PILOT_ROUNDS), (40, 100, 80, 2))
        self.assertEqual(S.SPEC_LEVELS, ("core", "basic", "harder"))
        lim = S.DIFFICULTY_LIMITS
        self.assertEqual((lim["core"].max_solution_lines, lim["core"].max_checks), (20, 8))
        self.assertEqual((lim["basic"].max_solution_lines, lim["basic"].max_checks), (12, 5))
        self.assertEqual(set(lim["basic"].forbidden_tokens), {"associatedtype", "where"})
        self.assertGreater(lim["medium"].max_solution_lines, 20)

    def test_slot_difficulty(self):
        self.assertEqual([S.slot_difficulty("core", i) for i in range(4)], ["core"] * 4)
        self.assertEqual([S.slot_difficulty("basic", i) for i in range(4)], ["basic"] * 4)
        self.assertEqual([S.slot_difficulty("harder", i) for i in range(4)], ["core", "medium", "core", "medium"])
        with self.assertRaises(S.TierSpecError):
            S.slot_difficulty("medium", 0)


class QuotaTests(unittest.TestCase):
    def test_form_quotas(self):
        self.assertEqual(S.form_quotas(40), {"algorithm": 16, "context_function": 12, "context_type": 12})
        self.assertEqual(S.form_quotas(100), {"algorithm": 40, "context_function": 30, "context_type": 30})
        self.assertEqual(S.form_quotas(80), {"algorithm": 32, "context_function": 24, "context_type": 24})
        for n in range(1, 120):
            self.assertEqual(sum(S.form_quotas(n).values()), n)
        self.assertEqual(S.form_quotas(85), {"algorithm": 34, "context_function": 26, "context_type": 25})

    def test_split_quotas_full_and_partial(self):
        full = S.tier_split_quotas({"algorithm": 90, "context_function": 70, "context_type": 61})
        self.assertEqual(full["dev_cal"], {"algorithm": 40, "context_function": 30, "context_type": 30})
        self.assertEqual(full["sealed_cal"], full["dev_cal"])
        # 53 type targets allow at most 26 per split: n = 88 gives 35/27/26, n = 89 would need 27.
        part = S.tier_split_quotas({"algorithm": 90, "context_function": 70, "context_type": 53})
        self.assertEqual(part["dev_cal"], {"algorithm": 35, "context_function": 27, "context_type": 26})
        self.assertEqual(S.form_quotas(89)["context_type"], 27)

    def test_split_quotas_shortage_stops(self):
        with self.assertRaises(S.TierSpecError):
            S.tier_split_quotas({"algorithm": 90, "context_function": 70, "context_type": 47})
        with self.assertRaises(S.TierSpecError):
            S.tier_split_quotas({"algorithm": 200, "context_function": 200})


class BandTests(unittest.TestCase):
    def test_edges_accept(self):
        self.assertEqual(S.band_decision(12, 80, 1), "accept")   # exactly 15%
        self.assertEqual(S.band_decision(40, 80, 1), "accept")   # exactly 50%
        self.assertEqual(S.band_decision(25, 80, 2), "accept")

    def test_misses(self):
        self.assertEqual(S.band_decision(11, 80, 1), "easier")
        self.assertEqual(S.band_decision(41, 80, 1), "harder")
        self.assertEqual(S.band_decision(0, 80, 1), "easier")
        self.assertEqual(S.band_decision(11, 80, 2), "stop")
        self.assertEqual(S.band_decision(41, 80, 2), "stop")
        self.assertEqual(S.next_spec_level("easier"), "basic")
        self.assertEqual(S.next_spec_level("harder"), "harder")

    def test_invalid(self):
        for args in ((0, 0, 1), (5, 4, 1), (-1, 80, 1), (10, 80, 0), (10, 80, 3)):
            with self.assertRaises(S.TierSpecError):
                S.band_decision(*args)


class LintTests(unittest.TestCase):
    def test_clean_algorithm_passes(self):
        self.assertEqual(S.lint_sections(sections(), "algorithm", "core"), [])
        self.assertEqual(S.count_checks(TASK_SECTIONS["TESTS"]), 3)

    def test_check_counts(self):
        many = "\n".join(f"assert(countEven([{i}]) == {1 - i % 2})" for i in range(9))
        self.assertIn("too_many_checks", S.lint_sections(sections(TESTS=many), "algorithm", "core"))
        six = "\n".join(many.splitlines()[:6])
        self.assertEqual(S.lint_sections(sections(TESTS=six), "algorithm", "core"), [])
        self.assertIn("too_many_checks", S.lint_sections(sections(TESTS=six), "algorithm", "basic"))
        two = "assert(countEven([2]) == 1)\nassert(countEven([]) == 0)"
        self.assertIn("too_few_checks", S.lint_sections(sections(TESTS=two), "algorithm", "core"))

    def test_solution_length_ignores_blank_and_comment_lines(self):
        body = "\n".join(["    // note", ""] * 30)
        ok = "func countEven(_ xs: [Int]) -> Int {\n" + body + "\n    return 0\n}"
        self.assertNotIn("solution_too_long", S.lint_sections(sections(SOLUTION=ok), "algorithm", "basic"))
        long = "func countEven(_ xs: [Int]) -> Int {\n" + "    _ = 1\n" * 20 + "    return 0\n}"
        self.assertIn("solution_too_long", S.lint_sections(sections(SOLUTION=long), "algorithm", "core"))
        self.assertNotIn("solution_too_long", S.lint_sections(sections(SOLUTION=long), "algorithm", "medium"))

    def test_test_lines_must_be_assert_or_setup(self):
        setup = ("var c = Counter()\nc.add(2)\n_ = try? c.load()\ndo {\n    let v = try c.value()\n"
                 "    assert(v == 2)\n} catch {\n    assert(false)\n}\nassert(c.total == 2)\nassert(c.total > 0)")
        self.assertEqual(S.lint_sections(sections(TESTS=setup), "algorithm", "core"), [])
        for bad in ("for x in [1, 2] { assert(countEven([x]) >= 0) }", "print(countEven([1]))",
                    "if countEven([2]) == 1 { assert(true) }", "func helper() -> Int { 1 }"):
            tests = TASK_SECTIONS["TESTS"] + "\n" + bad
            self.assertIn("test_not_assert_or_setup", S.lint_sections(sections(TESTS=tests), "algorithm", "core"),
                          bad)

    def test_forbidden_apis(self):
        cases = {"SOLUTION": ["import Darwin", "let t = Date()", "let r = Int.random(in: 0...3)",
                              "DispatchQueue.main.async {}", "print(xs)", "Thread.sleep(forTimeInterval: 1)",
                              "exit(0)"],
                 "TESTS": ["fatalError(\"x\")", "precondition(true)"],
                 "CONTEXT": ["import XCTest", "let u = URLSession.shared"]}
        for key, snippets in cases.items():
            for snip in snippets:
                sec = sections(**{key: TASK_SECTIONS.get(key, "") + "\n" + snip})
                form = "context_function" if key == "CONTEXT" else "algorithm"
                self.assertIn("forbidden_api", S.lint_sections(sec, form, "core"), (key, snip))
        # Domain words that merely contain an API name are fine.
        ok = sections(SOLUTION=TASK_SECTIONS["SOLUTION"] + "\nlet exitCount = 0\nstruct Threadbare {}")
        self.assertEqual(S.lint_sections(ok, "algorithm", "core"), [])

    def test_level_tokens_and_form_shape(self):
        gen = sections(SOLUTION="func countEven<C: Collection>(_ xs: C) -> Int where C.Element == Int {\n"
                                "    xs.filter { $0 % 2 == 0 }.count\n}")
        self.assertEqual(S.lint_sections(gen, "algorithm", "core"), [])
        self.assertIn("level_forbidden_where", S.lint_sections(gen, "algorithm", "basic"))
        assoc = sections(CONTEXT="protocol Bin { associatedtype Item }")
        self.assertIn("level_forbidden_associatedtype", S.lint_sections(assoc, "context_function", "basic"))
        self.assertIn("algorithm_with_context", S.lint_sections(sections(CONTEXT="struct P {}"), "algorithm",
                                                                "core"))
        for form in ("context_function", "context_type"):
            self.assertIn("context_missing", S.lint_sections(sections(), form, "core"))
        # "where" in the prose TASK is not code.
        self.assertEqual(S.lint_sections(sections(TASK="Count values where even."), "algorithm", "basic"), [])

    def test_unknown_form_or_difficulty(self):
        with self.assertRaises(S.TierSpecError):
            S.lint_sections(sections(), "algo", "core")
        with self.assertRaises(S.TierSpecError):
            S.lint_sections(sections(), "algorithm", "harder")


if __name__ == "__main__":
    unittest.main()
