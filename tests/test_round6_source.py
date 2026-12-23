"""Round 6 source filters and the frozen training-prompt script. Fixtures are hand-written, none is source data."""
from __future__ import annotations

import json
import unittest

from data_gen.py_to_swift import translate
from data_gen.round6_source import Dropped, as_row, compared_tests, prepare, render, swift_description, unique_rows

DESC = ("You are given a list of tide levels. Write a Python function `peak` that returns the highest one, or None if "
        "the list is empty.\n\n**Input:**\n- A list of integers `v` (0 ≤ len(v) ≤ 100).\n\n**Output:**\n- An integer.\n\n"
        "**Sample Input:**\n```python\n[4, 9, 2]\n```\n\n**Sample Output:**\n```\n9\n```\n\n**Note:** Levels can repeat.")
CODE = "def peak(v):\n    return max(v) if v else None"
TESTS = ["\nassert peak([4, 9, 2]) == 9\n", "\nassert peak([]) == None\n", "\nassert peak([5]) == 5\n",
         "\nassert peak([-1, -7]) == -1\n"]


def row(**kw) -> dict:
    judge = {k: {"score": 5, "justification": "x"} for k in
             ("requirement_conformance", "logical_correctness", "edge_case_consideration")}
    return {"id": "r1", "input": DESC, "output": f"Here:\n```python\n{CODE}\n```", "domain": "generic",
            "generation_algorithm": "self-instruct", "llm_judgement": json.dumps(judge),
            "unit_tests": json.dumps(TESTS), "tests_execution_status": json.dumps(["pass"] * 4),
            "average_test_score": 1.0, **kw}


class DescriptionTests(unittest.TestCase):
    def test_python_words_become_swift_and_the_python_sample_goes(self):
        text = swift_description(DESC, "peak")
        self.assertIn("You are given an array of tide levels. Write a Swift function `peak`", text)
        self.assertIn("or nil if the array is empty", text)
        self.assertIn("`v` (0 ≤ v.count ≤ 100)", text)
        self.assertIn("Levels can repeat.", text)
        for gone in ("Sample", "```", "Python", "None", "list", "[4, 9, 2]"):
            self.assertNotIn(gone, text)

    def test_ordinary_lists_and_linked_lists_keep_their_name(self):
        self.assertIn("a linked list", swift_description("Return the length of a linked list given its values.", "f"))
        self.assertIn("a shopping list", swift_description("Count the items in a shopping list of names.", "f"))

    def drop(self, reason: str, text: str):
        with self.assertRaises(Dropped) as e:
            swift_description(text, "f")
        self.assertEqual(e.exception.reason, reason, text)

    def test_descriptions_that_do_not_describe_a_swift_function_are_dropped(self):
        self.drop("console_io", "The first line contains an integer `n`. Return the sum of the values.")
        self.drop("console_io", "Given two numbers, print a single integer, their product.")
        self.drop("console_io", "Write a program that adds two numbers and returns the result.")
        self.drop("python_only", "Return the ratio and raise a ValueError when the divisor is zero.")
        self.drop("python_only", "Use a list comprehension to square every number in the input.")
        self.drop("python_only", "Return a value of type List[int] with the squares of the inputs.")
        self.drop("python_only", "Return the values the way Python's sorted would order them.")
        self.drop("code_left", "Complete this function so that it adds numbers.\n```python\ndef f(a):\n    pass\n```")
        self.drop("other_function", "Write a function `g` that returns the sum of the two numbers given.")
        self.drop("length", "Add numbers.")
        self.drop("python_only", "Return the total for each key, for instance `{'b': 13, 'c': 17}` for two keys.")
        self.drop("python_only", "Write a function `f(text: str) -> list` that extracts every address from the text.")
        self.drop("code_left", "Return the sum of the numbers. For the example above, the output should be 12.")
        self.drop("console_io", "Return YES or NO for each test case, depending on whether the word is sorted.")

    def test_len_of_an_element(self):
        self.assertIn("1 ≤ words[i].count ≤ 9", swift_description("Join the given words, where 1 ≤ len(words[i]) ≤ 9.", "f"))


class RenderTests(unittest.TestCase):
    def test_sample_is_shown_in_swift_only_when_a_test_confirms_it(self):
        task = translate(CODE, TESTS)
        doc = render(DESC, task, "doc")
        self.assertIn("/// >>> peak(v: [4, 9, 2])\n/// 9\nfunc peak(v: [Int]) -> Int? {\n\n}", doc)
        self.assertEqual(doc.count(">>>"), 1)
        plain = render(DESC, task, "plain")
        self.assertIn("Example: `peak(v: [4, 9, 2])` returns `9`.", plain)
        self.assertIn("```swift\nfunc peak(v: [Int]) -> Int?\n```", plain)
        wrong = render(DESC.replace("```\n9\n```", "```\n8\n```"), task, "doc")
        self.assertNotIn(">>>", wrong)

    def test_sample_forms(self):
        code = "def f(a, b):\n    return a"
        task = translate(code, ["assert f(1, 'x') == 'q'", "assert f(2, 'y') == 'r'", "assert f(3, 'z') == 's'"])
        head = "Combine the number and the text into one new text value.\n\n"
        for given, want, n in (("1\n\"x\"", '"q"', 1), ("a = 1\nb = 'x'", "q", 1), ("(1, 'x')", "'q'", 1),
                               ("f(1, 'x')\nf(2, 'y')", "'q'\n'r'", 2), ("print(f(1, 'x'))", "q", 1), ("1 x", "q", 0)):
            text = f"{head}**Sample Input:**\n```\n{given}\n```\n\n**Sample Output:**\n```\n{want}\n```"
            self.assertEqual(render(text, task, "doc").count(">>>"), n, given)


class PrepareTests(unittest.TestCase):
    def test_a_good_row(self):
        r = prepare(row())
        self.assertEqual((r["name"], r["signature"]), ("peak", "func peak(v: [Int]) -> Int?"))
        self.assertIn(r["format"], ("doc", "plain"))
        self.assertEqual(r["tests"].count("assert("), 4)
        self.assertEqual(r["python"], CODE)
        self.assertEqual(prepare(row())["user"], r["user"])

    def drop(self, reason: str, **kw):
        with self.assertRaises(Dropped) as e:
            prepare(row(**kw))
        self.assertEqual(e.exception.reason, reason)

    def test_source_filters(self):
        self.drop("test_status", tests_execution_status=json.dumps(["pass", "fail", "pass", "pass"]))
        self.drop("test_status", average_test_score=0.9)
        low = json.loads(row()["llm_judgement"])
        low["edge_case_consideration"]["score"] = 3
        self.drop("judge", llm_judgement=json.dumps(low))
        self.drop("few_assertions", unit_tests=json.dumps(TESTS[:2]), tests_execution_status='["pass", "pass"]')
        self.drop("swift:raises", output="```python\ndef peak(v):\n    if not v: raise ValueError\n    return 1\n```")
        self.drop("same_result", unit_tests=json.dumps([f"assert peak([{i}, 9]) == 9" for i in range(4)]))

    def test_formats_follow_the_40_to_45_ratio(self):
        n = sum(prepare(row(id=f"row{i}"))["format"] == "doc" for i in range(1000))
        self.assertAlmostEqual(n / 1000, 40 / 85, delta=0.05)


def task(rid: str, name: str, text: str, lines: list[str]) -> dict:
    src = row(id=rid, input=text, output=f"```python\ndef {name}(v):\n    return v\n```",
              unit_tests=json.dumps([f"assert {name}({x}" for x in lines]), tests_execution_status=json.dumps(["pass"] * len(lines)))
    return prepare(src)


class UniqueTests(unittest.TestCase):
    TIDE = "Work out the average height of the tide readings that the harbour master wrote down during one stormy week."
    BREAD = "Convert the weight of every loaf from ounces into kilograms, then add a baker's margin of two percent."

    def test_shared_test_helper_does_not_make_two_tasks_duplicates(self):
        a = task("a", "tide_mean", self.TIDE, ["[1.5, 2.5]) == 2.0", "[4.25]) == 4.25", "[0.5, 1.0]) == 0.75"])
        b = task("b", "loaf_kilos", self.BREAD, ["[16.0]) == 0.4627", "[8.5]) == 0.2458", "[3.5]) == 0.1012"])
        self.assertIn("closeEnough", a["tests"])
        self.assertNotIn("closeEnough", compared_tests(a["tests"]))
        self.assertNotIn("let want", compared_tests(a["tests"]))
        self.assertIn("tide_mean(v: [4.25])", compared_tests(a["tests"]))
        kept, reasons = unique_rows([a, b], [])
        self.assertEqual(([k["id"] for k in kept], reasons), ([a["id"], b["id"]], {}))

    def test_near_duplicates_of_a_kept_row_or_of_the_round_5_rows_go(self):
        lines = ["[1, 2]) == 2", "[7]) == 7", "[3, 5]) == 5"]
        a = task("a", "tide_mean", self.TIDE, lines)
        again = task("c", "weekly_level", self.TIDE.replace("stormy", "quiet"), lines)
        kept, reasons = unique_rows([a, again], [])
        self.assertEqual(([k["id"] for k in kept], sum(reasons.values())), ([a["id"]], 1))
        kept, _ = unique_rows([a], [{"id": "r5", "user": f"Write Swift code.\n\nTask: {self.TIDE}", "assistant": "x"}])
        self.assertEqual(kept, [])

    def test_training_row(self):
        a = task("a", "tide_mean", self.TIDE, ["[1, 2]) == 2", "[7]) == 7", "[3, 5]) == 5"])
        r = as_row(a, "func tide_mean(v: [Int]) -> Int { 0 }")
        self.assertEqual((r["user"], r["assistant"]), (a["user"], "```swift\nfunc tide_mean(v: [Int]) -> Int { 0 }\n```"))
        self.assertEqual((r["context"], r["kind"], r["family_id"]), ("", "unit_assert", a["id"]))
        self.assertNotIn("python", r)


if __name__ == "__main__":
    unittest.main()
