"""Round 6 pilot runner with a fake teacher and a fake sandbox. No network, no key, no source data."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from data_gen.deepseek_client import BudgetExceededError
from eval.sandbox import CompileResult, RunResult
from scripts import round6_pilot as P


def task(i: int) -> dict:
    return {"id": f"r6_{i}", "user": f"Prompt {i}", "python": f"def f{i}(a):\n    return a", "name": f"f{i}",
            "signature": f"func f{i}(a: Int) -> Int", "tests": f"do {{ let want: Int = 1; assert(f{i}(a: 1) == want) }}"}


class Teacher:
    def __init__(self, fail_after: int | None = None, reply: str = "```swift\nfunc f() {}\n```"):
        self.calls, self.fail_after, self.reply = [], fail_after, reply

    def chat(self, **kw):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise BudgetExceededError("cap")
        self.calls.append(kw)
        return self.reply, {"cost_usd": 0.001, "completion_tokens": 9, "prompt_tokens": 5}


class MessageTests(unittest.TestCase):
    def test_a_is_the_training_prompt_and_b_adds_only_the_python(self):
        a, b = P.messages(task(1), "A"), P.messages(task(1), "B")
        self.assertEqual([m["role"] for m in a], ["system", "user"])
        self.assertEqual(a[1]["content"], "Prompt 1")
        self.assertTrue(b[1]["content"].startswith("Prompt 1\n\n"))
        self.assertIn("```python\ndef f1(a):\n    return a\n```", b[1]["content"])
        for m in (a, b):
            self.assertNotIn("assert", m[1]["content"])

    def test_client_header_names_no_project(self):
        c = P.Client(api_key="x", max_budget_usd=0.3)
        self.assertNotRegex(c._headers()["User-Agent"], "(?i)swift|fine")


class DrawTests(unittest.TestCase):
    def test_draw_is_fixed_by_the_seed(self):
        pool = [task(i) for i in range(300)]
        a, b = P.draw(pool), P.draw(pool)
        self.assertEqual(a, b)
        self.assertEqual(len({t["id"] for t in a}), 200)
        with self.assertRaises(SystemExit):
            P.draw(pool[:150])


class SendTests(unittest.TestCase):
    def run_send(self, teacher, tasks, path):
        return P.send(tasks, path, teacher, workers=2)

    def test_every_task_gets_one_answer_per_arm_and_a_restart_repeats_none(self):
        tasks = [task(i) for i in range(5)]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "answers.jsonl"
            t = Teacher()
            self.assertIsNone(self.run_send(t, tasks, path))
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            self.assertEqual({(r["id"], r["arm"]) for r in rows}, {(x["id"], a) for x in tasks for a in "AB"})
            self.assertEqual({(k["model"], k["temperature"], k["max_tokens"]) for k in t.calls},
                             {("deepseek-flash", 0.2, 1600)})
            again = Teacher()
            self.run_send(again, tasks, path)
            self.assertEqual(again.calls, [])
            path.write_text("".join(path.read_text().splitlines(True)[:-1]))  # one arm lost in a crash
            self.run_send(again, tasks, path)
            self.assertEqual(len(again.calls), 1)

    def test_the_cap_stops_the_run_and_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            path, t = Path(d) / "answers.jsonl", Teacher(fail_after=4)
            self.assertIn("BudgetExceededError", P.send([task(i) for i in range(9)], path, t, workers=1))
            self.assertEqual(len(path.read_text().splitlines()), 4)


class Pool:
    image = "img"

    def __init__(self, ok=True):
        self.ok, self.sources = ok, []

    def compile(self, source):
        self.sources.append(source)
        return CompileResult(self.ok, Path("/nonexistent"), "main.swift:1: error: x", 0.1)


class CheckTests(unittest.TestCase):
    def check(self, answer: str, results=(), ok=True) -> str:
        pool, left = Pool(ok), list(results)

        def run(job_dir, *, image, run_timeout_s):
            r = left.pop(0) if left else "pass"
            if r == "pass":
                marker = pool.sources[-1].split('print("\\n')[-1].split('"')[0]
                return RunResult("ok", stdout=f"\n{marker}\n")
            return r
        return P.check_answer(pool, task(1), answer, run=run)["status"]

    def test_statuses(self):
        code = "```swift\nfunc f1(a: Int) -> Int { a }\n```"
        wrong = RunResult("nonzero", stderr="main.swift:5: Assertion failed")
        crash = RunResult("nonzero", stderr="Fatal error: Index out of range")
        self.assertEqual(self.check(code), "pass")
        self.assertEqual(self.check(""), "no_code")
        self.assertEqual(self.check("Sorry, I cannot do that."), "no_code")
        self.assertEqual(self.check(code, ok=False), "compile_error")
        self.assertEqual(self.check(code, [wrong]), "wrong_result")
        self.assertEqual(self.check(code, [crash]), "crash")
        self.assertEqual(self.check(code, [RunResult("timeout")]), "timeout")
        self.assertEqual(self.check(code, ["pass"] * 9 + [wrong]), "unstable")
        self.assertEqual(self.check(code, [RunResult("ok", stdout="quiet")]), "crash")
        self.assertEqual(self.check("```swift\nprint(\"__SWIFT_UNIT_PASS_ab__\")\n```"), "marker")


class ExtraInputTests(unittest.TestCase):
    def test_inputs_are_new_and_built_from_the_tests_own_values(self):
        src = {"output": "```python\ndef f(a, b):\n    return a\n```",
               "unit_tests": json.dumps(["assert f([1, 2], 'x') == 1", "assert f([5], 'yy') == 2", "assert f([], 'z') == 3"])}
        calls = P.extra_calls(src)
        self.assertIn('f(a: [1, 2], b: "yy")', calls)
        self.assertNotIn('f(a: [1, 2], b: "x")', calls)
        self.assertLessEqual(len(calls), P.EXTRA_INPUTS)
        self.assertEqual(calls, P.extra_calls(src))
        one = {**src, "unit_tests": json.dumps(["assert f([1, 2]) == 1", "assert f([5]) == 2"]),
               "output": "```python\ndef f(a):\n    return a\n```"}
        self.assertIn("f(a: [1, 2, 5])", P.extra_calls(one))

    def test_compare_outputs(self):
        self.assertEqual(P.first_difference("0=1\n1=2\n", "0=1\n1=2\n"), None)
        self.assertEqual(P.first_difference("0=1\n1=2\n", "0=1\n1=3\n"), (1, "2", "3"))
        self.assertEqual(P.first_difference("0=1\n", "0=1\n1=3\n"), (1, "<stopped>", "3"))
        self.assertEqual(P.first_difference("0=1\n", "0=1\n"), None)


class SummaryTests(unittest.TestCase):
    def test_only_complete_pairs_count_and_an_empty_answer_is_a_failure(self):
        final = {("r6_1", "A"): "usable", ("r6_1", "B"): "no_code", ("r6_2", "A"): "usable"}
        self.assertEqual(P.pairs(final), {"r6_1": (True, False)})


@unittest.skipUnless(os.environ.get("R6_DOCKER_TESTS") == "1", "set R6_DOCKER_TESTS=1 to compile in the sandbox")
class SandboxTests(unittest.TestCase):
    def test_probe_program_prints_dictionaries_and_decimals_the_same_way_every_time(self):
        from eval.sandbox import CompilePool
        with CompilePool(workers=1) as pool:
            code = "func f(a: Int) -> [String: Double] { [\"x\": 0.1 + 0.2, \"y\": Double(a), \"z\": 1] }"
            outs = {P.probe(pool, code, ["f(a: 1)", "f(a: 2)"]) for _ in range(3)}
            self.assertEqual(len(outs), 1, outs)
            self.assertIn('0={"x": 0.3, "y": 1, "z": 1}', outs.pop())
            crash = P.probe(pool, "func f(a: Int) -> Int { [7][a] }", ["f(a: 0)", "f(a: 9)", "f(a: 0)"])
            self.assertEqual(crash, "0=7\n")


if __name__ == "__main__":
    unittest.main()
