import json
import tempfile
import threading
import unittest
from pathlib import Path

from scripts import round6_judge_pairs as jp


class ShortList(unittest.TestCase):
    def test_named_tasks_come_first_and_nothing_repeats(self):
        self.assertEqual(jp.short_list(["M3", "H7"], ["H7", "M94", "M3", "S1"]), ["M3", "H7", "M94", "S1"])

    def test_the_summary_of_step_one_is_read_for_each_row(self):
        saved = [{"ids": ["a", "b"], "reply": "[1] sum an array | M3 same\n[2] merge images | no, no", "found": {}}]
        self.assertEqual(jp.summaries(saved), {"a": "sum an array", "b": "merge images"})


class Prompt(unittest.TestCase):
    def test_shows_the_task_and_only_its_candidates_without_the_id(self):
        text = jp.pair_prompt({"id": "r6_x", "name": "f", "user": "Task: Adds one."}, ["M3", "H7"],
                              {"M3": "M3 not_prime: Finds primes.", "H7": "H7 filter: Filters.", "S1": "S1 other"})
        self.assertEqual(text, "Task:\nf: Task: Adds one.\n\nCandidates:\nM3 not_prime: Finds primes.\nH7 filter: Filters.")


class Brief(unittest.TestCase):
    def test_keeps_the_description_and_one_example_without_the_signature(self):
        self.assertEqual(jp.brief("M94 index_minimum: Returns the first value of the tuple with the smallest second value. func index_minimum(t: [(String, Int)]) -> String | index_minimum(t: [(\"a\", 3)]) == \"a\""),
                         'M94 index_minimum: Returns the first value of the tuple with the smallest second value. | index_minimum(t: [("a", 3)]) == "a"')
        self.assertEqual(jp.brief("H1 f: Adds one to every number in the array. >>> f(n: [1]) [2] >>> f(n: [2]) [3] func f(n: [Int]) -> [Int]"),
                         "H1 f: Adds one to every number in the array. | f(n: [1]) [2]")

    def test_a_line_that_starts_with_code_is_only_cut(self):
        line = "H9 g: func helper(x: Int) -> Int { x } " + "Finds the thing. " * 30
        self.assertEqual(jp.brief(line), line[:250])


class Parse(unittest.TestCase):
    def test_reads_one_grade_per_candidate(self):
        got = jp.parse_pairs("core: smallest value\nM94 | nothing | same\nM3 | another problem | different\nH7 | largest, not smallest | variant", ["M94", "M3", "H7"])
        self.assertEqual(got, [("M94", "same"), ("M3", "different"), ("H7", "variant")])

    def test_a_reply_that_skips_or_repeats_a_candidate_is_no_answer(self):
        self.assertIsNone(jp.parse_pairs("M94 | nothing | same", ["M94", "M3"]))
        self.assertIsNone(jp.parse_pairs("M94 | a | same\nM94 | b | different\nM3 | c | same", ["M94", "M3"]))
        self.assertIsNone(jp.parse_pairs("no idea", ["M94"]))

    def test_codes_outside_the_short_list_are_ignored(self):
        self.assertEqual(jp.parse_pairs("M94 | a | same\nH1 | b | same", ["M94"]), [("M94", "same")])


class Combine(unittest.TestCase):
    ONE = {"a": [("M3", "same")], "b": [("M3", "related")], "c": [("H7", "variant")]}
    TWO = {"a": [("M3", "different")], "b": [("M94", "same")]}

    def test_step_two_alone(self):
        self.assertEqual(jp.combine(self.ONE, self.TWO, "two"), self.TWO)

    def test_either_step_keeps_the_flags_of_both(self):
        got = jp.combine(self.ONE, self.TWO, "either")
        self.assertEqual(got, {"a": [("M3", "different"), ("M3", "same")], "b": [("M94", "same"), ("M3", "related")],
                               "c": [("H7", "variant")]})


class FakeClient:
    def __init__(self, fail_after=None):
        self.n, self.fail_after, self.lock = 0, fail_after, threading.Lock()

    def chat(self, **kw):
        with self.lock:
            if self.n == self.fail_after:
                raise RuntimeError("cap")
            self.n += 1
        return "M3 | x | different", {"cost_usd": 0.001}


class Ask(unittest.TestCase):
    def test_a_restart_asks_only_for_the_missing_rows(self):
        rows = [{"id": f"r{i}", "name": "f", "user": "x"} for i in range(5)]
        lists, lines = {r["id"]: ["M3"] for r in rows}, {"M3": "M3 a"}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.jsonl"
            self.assertIn("cap", jp.ask(rows, lists, lines, path, FakeClient(3), workers=1))
            second = FakeClient()
            self.assertIsNone(jp.ask(rows, lists, lines, path, second, workers=2))
            self.assertEqual(second.n, 2)
            self.assertEqual(sorted(json.loads(x)["id"] for x in path.read_text().splitlines()), sorted(lists))


if __name__ == "__main__":
    unittest.main()
