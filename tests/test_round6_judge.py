import json
import tempfile
import threading
import unittest
from pathlib import Path

from scripts import round6_judge as rj


def labels(n_new=60, n_repair=42, n_hard=8, n_variant=400):
    out = [{"id": f"n{i}", "benchmark": "b", "label": "same", "from": "new"} for i in range(n_new)]
    out += [{"id": f"r{i}", "benchmark": "b", "label": "same", "from": "repair"} for i in range(n_repair)]
    out += [{"id": f"h{i}", "benchmark": "b", "label": "same", "from": "sample2"} for i in range(n_hard)]
    return out + [{"id": f"v{i}", "benchmark": "b", "label": "variant", "from": "new"} for i in range(n_variant)]


class Split(unittest.TestCase):
    def setUp(self):
        self.unrelated = [f"u{i}" for i in range(564)]
        self.parts = rj.split(labels(50), self.unrelated)

    def test_sizes_are_the_ones_in_the_plan_and_nothing_is_in_both_parts(self):
        kinds = {p: [t["label"] for t in rows.values()] for p, rows in self.parts.items()}
        self.assertEqual([kinds["try"].count(k) for k in ("same", "variant", "none")], [20, 60, 100])
        self.assertEqual([kinds["test"].count(k) for k in ("same", "variant", "none")], [80, 240, 464])
        self.assertFalse(set(self.parts["try"]) & set(self.parts["test"]))

    def test_rows_found_only_by_the_random_checks_are_all_in_the_test(self):
        self.assertEqual({i for i, t in self.parts["test"].items() if t["hard"]}, {f"h{i}" for i in range(8)})
        self.assertFalse(any(t["hard"] for t in self.parts["try"].values()))

    def test_the_split_does_not_depend_on_the_order_of_the_input(self):
        self.assertEqual(rj.split(labels(50)[::-1], self.unrelated[::-1]), self.parts)


class Prompt(unittest.TestCase):
    def test_a_benchmark_line_has_its_code_its_text_and_one_example(self):
        line = rj.benchmark_line("M94", "mbpp_94_index_minimum",
                                 "\n/// Returns the first value of the tuple with the smallest second value.\nfunc index_minimum(t: [(String, Int)]) -> String {\n",
                                 "}\nassert(index_minimum(t: [(\"a\", 3)]) == \"a\")\nassert(index_minimum(t: [(\"b\", 1)]) == \"b\")")
        self.assertEqual(line, "M94 index_minimum: Returns the first value of the tuple with the smallest second value. "
                               "func index_minimum(t: [(String, Int)]) -> String | index_minimum(t: [(\"a\", 3)]) == \"a\"")

    def test_the_real_list_has_every_benchmark_task_once(self):
        tasks = rj.benchmarks()
        self.assertEqual(len(tasks), 579)
        self.assertEqual(len({k for k, _ in tasks.values()}), 579)
        self.assertTrue(all(line.startswith(code + " ") and "\n" not in line for code, (_, line) in tasks.items()))

    def test_rows_are_numbered_and_carry_no_label_or_id(self):
        text = rj.user_prompt([{"id": "r6_x", "name": "f", "user": "Complete the following Swift function.\n\n```swift\n/// Adds one.\nfunc f(n: Int) -> Int {\n}\n```"},
                               {"id": "r6_y", "name": "g", "user": "Write Swift code for the following task.\n\nTask: Doubles n.\n\nReturn only the complete Swift implementation in a single code block. Do not include tests."}])
        self.assertEqual(text, "[1] f: Adds one. func f(n: Int) -> Int { }\n[2] g: Doubles n.")


class Parse(unittest.TestCase):
    CODES = {"H7", "M94", "M3"}

    def test_reads_matches_and_none(self):
        got = rj.parse("[1] key of the smallest value | M94 same\n[2] parse a URL | none\n[3] filter names | H7 variant, M3 same", 3, self.CODES)
        self.assertEqual(got, {1: [("M94", "same")], 2: [], 3: [("H7", "variant"), ("M3", "same")]})

    def test_a_missing_unreadable_or_repeated_line_is_no_answer(self):
        self.assertEqual(rj.parse("[1] a | maybe\n[2] b | M94 same\n[2] b | none\n[9] c | none", 3, self.CODES), {})

    def test_an_unknown_code_is_no_answer_but_known_ones_beside_it_count(self):
        self.assertEqual(rj.parse("[1] a | M999 same\n[2] b | M999 same, M3 variant", 2, self.CODES), {2: [("M3", "variant")]})


    def test_only_no_means_nothing_is_close(self):
        self.assertEqual(rj.parse("[1] merge two images | no, no, no, no, no\n[2] a | no, maybe", 2, self.CODES), {1: []})

    def test_close_tasks_that_do_not_match_are_kept_with_their_grade(self):
        self.assertEqual(rj.parse("[1] sum an array | M3 same, H7 related, M94 no", 1, self.CODES),
                         {1: [("M3", "same"), ("H7", "related"), ("M94", "no")]})


class FakeClient:
    def __init__(self, fail_after=None):
        self.calls, self.fail_after, self.lock = [], fail_after, threading.Lock()

    def chat(self, **kw):
        with self.lock:
            if self.fail_after is not None and len(self.calls) >= self.fail_after:
                raise RuntimeError("cap")
            self.calls.append(kw)
        n = kw["messages"][1]["content"].count("[")
        return "\n".join(f"[{i + 1}] x | none" for i in range(n)), {"cost_usd": 0.001}


class Ask(unittest.TestCase):
    ROWS = [{"id": f"r{i}", "name": "f", "user": f"Task: do {i}."} for i in range(25)]

    def test_every_row_is_asked_once_and_a_restart_asks_only_the_rest(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "answers.jsonl"
            first = FakeClient(fail_after=2)
            self.assertIn("cap", rj.ask(self.ROWS, "sys", {"M3"}, path, first, workers=1))
            second = FakeClient()
            self.assertIsNone(rj.ask(self.ROWS, "sys", {"M3"}, path, second, workers=2))
            saved = [json.loads(x) for x in path.read_text().splitlines()]
            self.assertEqual((len(first.calls), len(second.calls)), (2, 1))
            self.assertEqual(sorted(i for a in saved for i in a["ids"]), sorted(r["id"] for r in self.ROWS))
            self.assertTrue(all(c["messages"][0]["content"] == "sys" and c["temperature"] == 0.0 for c in second.calls))


class Score(unittest.TestCase):
    def truth(self):
        t = {f"s{i}": {"label": "same", "benchmark": "k94", "hard": i < 8, "from": "new"} for i in range(80)}
        t |= {f"v{i}": {"label": "variant", "benchmark": "k94", "hard": False, "from": "new"} for i in range(240)}
        return t | {f"u{i}": {"label": "none", "benchmark": None, "hard": False, "from": "check"} for i in range(464)}

    def answers(self, flagged_same=72, right=64, flagged_none=46, skip_hard=0):
        out = {f"s{i}": [("k94" if i < right else "k3", "same")] if i < flagged_same else [] for i in range(80)}
        for i in range(skip_hard):
            out[f"s{i}"] = []
            out[f"s{79 - i}"] = [("k94", "same")]
        out |= {f"u{i}": [("k3", "variant")] if i < flagged_none else [] for i in range(464)}
        return out | {f"v{i}": [("k94", "variant")] for i in range(240)}

    def test_exactly_on_every_mark_passes(self):
        got = rj.score(self.truth(), self.answers(), usd=1.70 * 784 / 7864, rows=7864)
        self.assertTrue(got["pass"], got)
        self.assertEqual((got["same_flagged"], got["same_right_task"], got["false_alarms"]), (72, 64, 46))

    def test_one_below_or_above_a_mark_fails(self):
        for bad in ({"flagged_same": 71}, {"right": 63}, {"flagged_none": 47}, {"skip_hard": 2}):
            self.assertFalse(rj.score(self.truth(), self.answers(**bad), usd=0.1, rows=7864)["pass"], bad)
        self.assertFalse(rj.score(self.truth(), self.answers(), usd=0.18, rows=7864)["pass"])

    def test_the_cost_limit_can_be_set_by_a_later_plan(self):
        self.assertTrue(rj.score(self.truth(), self.answers(), usd=0.21, rows=7864, limit=2.20)["pass"])
        self.assertFalse(rj.score(self.truth(), self.answers(), usd=0.23, rows=7864, limit=2.20)["pass"])

    def test_only_same_and_variant_flag_a_row(self):
        answers = self.answers()
        answers["s79"] = [("k94", "related"), ("k3", "no")]
        answers["u463"] = [("k3", "related")]
        got = rj.score(self.truth(), answers, usd=0.1, rows=7864)
        self.assertEqual((got["same_flagged"], got["false_alarms"], got["no_answer"]), (72, 46, 0))
        self.assertEqual((got["same_right_task_named_with_any_grade"], got["same_right_task_named_first"]), (65, 65))

    def test_a_row_without_an_answer_is_a_miss(self):
        answers = self.answers()
        del answers["s0"]
        got = rj.score(self.truth(), answers, usd=0.1, rows=7864)
        self.assertEqual((got["same_flagged"], got["no_answer"], got["pass"]), (71, 1, False))


if __name__ == "__main__":
    unittest.main()
