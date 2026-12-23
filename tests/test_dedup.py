"""Unit tests for held-out benchmark deduplication."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from data_gen.dedup import MBPP_SWIFT_PATH, HeldOutDedup
from data_gen.py_to_swift import translate
from eval.benchmarks import (
    load_humaneval_swift, load_mbpp_swift, load_swifteval, render_humaneval_user, render_swifteval_user,
)


class TestHeldOutDedup(unittest.TestCase):
    def setUp(self) -> None:
        self.dedup = HeldOutDedup()

    def test_catches_all_swifteval_prompts(self) -> None:
        for pid, prob in load_swifteval(include_apple_only=True).items():
            rendered = render_swifteval_user(prob)
            contaminated, reason = self.dedup.check(rendered)
            self.assertTrue(contaminated, msg=f"Missed swifteval {pid}")
            self.assertTrue(reason)

    def test_catches_all_humaneval_prompts(self) -> None:
        for pid, prob in load_humaneval_swift().items():
            rendered = render_humaneval_user(prob)
            contaminated, reason = self.dedup.check(rendered)
            self.assertTrue(contaminated, msg=f"Missed humaneval {pid}")
            self.assertTrue(reason)

    def test_allows_clean_unrelated_swift_tasks(self) -> None:
        clean_cases = [
            (
                "Implement a generic RingBuffer<Element> in Swift with fixed capacity, enqueue, dequeue, and count.",
                "struct RingBuffer<Element> { private var buf: [Element?]; mutating func enqueue(_ x: Element) {} }",
            ),
            (
                "Write a Swift function `topologicalSort(vertices: Int, edges: [(Int, Int)]) -> [Int]?` using Kahn's algorithm.",
                "func topologicalSort(vertices: Int, edges: [(Int, Int)]) -> [Int]? { return [] }",
            ),
            (
                "Implement a Swift function `levenshteinDistance(_ a: String, _ b: String) -> Int` using dynamic programming.",
                "func levenshteinDistance(_ a: String, _ b: String) -> Int { return 0 }",
            ),
        ]
        for prompt, code in clean_cases:
            contaminated, reason = self.dedup.check(prompt, code)
            self.assertFalse(contaminated, msg=f"False positive ({reason}) on: {prompt}")


class TestMbppScreen(unittest.TestCase):
    """MBPP-Swift is evaluation only from Round 6 on. Closed rounds keep the three-file default."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.dedup = HeldOutDedup(mbpp_path=MBPP_SWIFT_PATH)
        cls.tasks = load_mbpp_swift()

    def test_default_keeps_the_three_files_closed_rounds_were_built_with(self) -> None:
        self.assertEqual(set(HeldOutDedup().source_counts), {"swifteval", "humaneval_swift", "baseline_prompts"})

    def test_records_the_mbpp_file_it_screened(self) -> None:
        self.assertEqual(self.dedup.source_counts["mbpp_swift"], 396)
        self.assertEqual(self.dedup.source_hashes["mbpp_swift"],
                         "97e5cb01eb7f0b41acb777930abc6d3991aea6341e52b0e25687b386ac7827b5")

    def test_catches_every_rendered_mbpp_prompt(self) -> None:
        missed = [k for k, p in self.tasks.items() if not self.dedup.check(render_humaneval_user(p))[0]]
        self.assertEqual(missed, [])

    def test_catches_every_mbpp_description_reused_under_another_function_name(self) -> None:
        """The match must come from the description itself, not from the stock opening every MBPP task shares."""
        missed = []
        for k, p in self.tasks.items():
            text = " ".join(re.findall(r"^///\s?(.*)$", p["prompt"], re.M)).replace("swiftthon", "python")
            prompt = f"{text} Name it `zqx` and handle empty input.\n\nfunc zqx(_ v: [Int]) -> Int"
            hit, why = self.dedup.check(prompt)
            if not hit or not why.startswith("description:mbpp:"):
                missed.append((k, why))
        self.assertEqual(missed, [])

    def test_catches_the_python_wording_of_a_task(self) -> None:
        """MultiPL-E turned `list` into `array`. The Python source data still says `list`."""
        hit, why = self.dedup.check("Write a function to sort a given matrix in ascending order according to the sum "
                                    "of its rows. Then return it.\n\nfunc zqx(_ v: [[Int]]) -> [[Int]]")
        self.assertEqual((hit, why.split(":")[0]), (True, "description"))
        task = next(p for p in self.tasks.values() if "from a given array of" in p["prompt"])
        text = " ".join(re.findall(r"^///\s?(.*)$", task["prompt"], re.M)).replace("array", "list")
        hit, why = self.dedup.check(f"{text}\n\nfunc zqx(_ v: [Int]) -> Int")
        self.assertEqual((hit, why.split(":")[0]), (True, "description"))

    def test_catches_copied_mbpp_tests(self) -> None:
        task = next(p for p in self.tasks.values() if p["tests"].count("assert(") >= 3)
        hit, why = self.dedup.check("An unrelated request about kayak races.", tests=task["tests"])
        self.assertTrue(hit)
        self.assertIn("mbpp", why)

    @staticmethod
    def reworded_copy(tests: str) -> str:
        """Only the assertions, with every function and argument label renamed."""
        lines = [x for x in tests.splitlines() if "assert(" in x]
        rename = lambda m: m.group(0) if m.group(0)[0] == '"' else ("zqx(" if m.group(0)[-1] == "(" else "v:")
        return "\n".join(re.sub(r'"(?:[^"\\]|\\.)*"|\b(?!assert\b)[A-Za-z_]\w*[(:]', rename, x) for x in lines)

    def test_catches_reworded_tasks_by_their_test_values(self) -> None:
        prompt = "An unrelated request about kayak races."
        for tasks, missed in ((self.tasks, ["mbpp_568_empty_list", "mbpp_572_two_unique_nums"]),
                              (load_humaneval_swift(), [])):
            got = [k for k, p in tasks.items() if not self.dedup.check(prompt, tests=self.reworded_copy(p["tests"]))[0]]
            self.assertEqual(got, missed)

    def test_common_small_values_are_not_a_match(self) -> None:
        tests = ("assert(zqx(v: 2) == 2)\nassert(zqx(v: 3) == 5)\nassert(ok == true)\nassert(done == false)\n"
                 "assert(zqx(v: [1, 2, 3, 4, 5, 6]) == [6, 5, 4, 3, 2, 1])")
        self.assertEqual(self.dedup.check("An unrelated request about kayak races.", tests=tests), (False, ""))

    def test_catches_a_translated_python_copy(self) -> None:
        t = translate("def zqx(v, w):\n    return v", ["assert zqx('hello', 'l') == 'heo'", "assert zqx('abcda', 'a') == 'bcd'",
                                                       "assert zqx('PHP', 'P') == 'H'"])
        hit, why = self.dedup.check("An unrelated request about kayak races.", tests=t.tests)
        self.assertEqual((hit, why), (True, "test_values:mbpp:mbpp_11_remove_Occ:3"))
        area = next(p for k, p in self.tasks.items() if k.startswith("mbpp_") and "-> Double" in p["prompt"]
                    and len(re.findall(r"assert\(\w+\(\w+: \d+\) == [\d.]+\)", p["tests"])) == 3)
        python = [f"assert zqx({a}) == {b}" for a, b in re.findall(r"\(\w+: (\d+)\) == ([\d.]+)\)", area["tests"])]
        self.assertTrue(self.dedup.check("An unrelated request about kayak races.",
                                         tests=translate("def zqx(v):\n    return v", python).tests)[0])

    def test_default_ignores_test_values_as_closed_rounds_did(self) -> None:
        task = self.tasks["mbpp_11_remove_Occ"]
        self.assertEqual(HeldOutDedup().check("An unrelated request about kayak races.",
                                              tests=self.reworded_copy(task["tests"])), (False, ""))

    def test_missing_or_empty_mbpp_file_stops(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                HeldOutDedup(mbpp_path=Path(d) / "missing.jsonl")
            empty = Path(d) / "empty.jsonl"
            empty.write_text("")
            with self.assertRaises(ValueError):
                HeldOutDedup(mbpp_path=empty)

    def test_still_allows_unrelated_tasks(self) -> None:
        for prompt, code in (
            ("Implement a generic RingBuffer<Element> in Swift with fixed capacity, enqueue, dequeue, and count.",
             "struct RingBuffer<Element> { private var buf: [Element?]; mutating func enqueue(_ x: Element) {} }"),
            ("Write a Swift function `topologicalSort(vertices: Int, edges: [(Int, Int)]) -> [Int]?` using Kahn's "
             "algorithm.", "func topologicalSort(vertices: Int, edges: [(Int, Int)]) -> [Int]? { return [] }"),
            ("Write a function that groups tide readings by harbor and returns the highest reading for each one.",
             "func highestTides(_ readings: [(String, Double)]) -> [String: Double] { return [:] }"),
            ("Write a function to find the sum of all even values in a list of sensor readings.",
             "func zqx(_ v: [Int]) -> Int { return 0 }"),
            ("Write a function to check whether the given string is a valid hex color.",
             "func zqx(_ s: String) -> Bool { return false }"),
            ("Write a python function to find the longest streak of days with rain.",
             "func zqx(_ v: [Bool]) -> Int { return 0 }"),
        ):
            hit, why = self.dedup.check(prompt, code)
            self.assertFalse(hit, msg=f"False positive ({why}) on: {prompt}")


if __name__ == "__main__":
    unittest.main()
