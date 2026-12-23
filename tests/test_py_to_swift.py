"""Python signature and assertion translation for Round 6. Every fixture here is hand-written, none is source data."""
from __future__ import annotations

import os
import unittest

from data_gen.py_to_swift import Untranslatable, translate


def sig(code: str, *tests: str) -> str:
    return translate(code, list(tests)).signature


class SignatureTests(unittest.TestCase):
    def test_types_come_from_the_values_when_nothing_is_annotated(self):
        self.assertEqual(sig("def f(a, b, c, d):\n    return a", "assert f(1, 'x', True, 2.5) == [1, 2]"),
                         "func f(a: Int, b: String, c: Bool, d: Double) -> [Int]")

    def test_collections(self):
        self.assertEqual(sig("def f(a, b, c):\n    return a", "assert f([[1]], {'k': [1.5]}, {3}) == ('a', 2)"),
                         "func f(a: [[Int]], b: [String: [Double]], c: Set<Int>) -> (String, Int)")

    def test_int_and_float_values_make_a_double_everywhere(self):
        t = translate("def f(a):\n    return a", ["assert f([1, 2]) == 3", "assert f([0.5]) == 0.5"])
        self.assertEqual(t.signature, "func f(a: [Double]) -> Double")
        self.assertIn("f(a: [1.0, 2.0])", t.tests)

    def test_none_makes_an_optional(self):
        t = translate("def f(a):\n    return a", ["assert f([1]) == 1", "assert f([]) is None"])
        self.assertEqual(t.signature, "func f(a: [Int]) -> Int?")
        self.assertIn("nil", t.tests)

    def test_annotations_widen_and_fill_in_what_values_leave_open(self):
        code = "from typing import *\ndef f(a: List[int], b: float, c: 'Optional[str]') -> Dict[str, int]:\n    return {}"
        self.assertEqual(sig(code, "assert f([], 2, 'x') == {}"),
                         "func f(a: [Int], b: Double, c: String?) -> [String: Int]")

    def test_new_style_union_annotation(self):
        self.assertEqual(sig("def f(a: list[int]) -> int | None:\n    return 1", "assert f([1]) == 1"),
                         "func f(a: [Int]) -> Int?")

    def test_keyword_and_default_arguments_are_placed_by_name(self):
        t = translate("def f(a, b=2, *, c='z'):\n    return a",
                      ["assert f(1) == 1", "assert f(b=5, a=3) == 3", "assert f(4, 6, c='q') == 4"])
        self.assertEqual(t.signature, "func f(a: Int, b: Int, c: String) -> Int")
        for call in ('f(a: 1, b: 2, c: "z")', 'f(a: 3, b: 5, c: "z")', 'f(a: 4, b: 6, c: "q")'):
            self.assertIn(call, t.tests)


class AssertionTests(unittest.TestCase):
    CODE = "def f(a):\n    return a"

    def test_accepted_forms(self):
        t = translate(self.CODE, ["assert f(1) == True", "assert f(2) is False", "assert f(3)", "assert not f(4)",
                                  "assert True == f(5), 'message'"])
        self.assertEqual((t.kept, t.dropped), (5, 0))
        self.assertEqual(t.tests.count("assert("), 5)

    def test_unsupported_forms_are_dropped_and_counted(self):
        t = translate(self.CODE, ["assert f(1) == 1", "assert f(2) != 3", "assert len(f(3)) == 1", "x = f(1)",
                                  "assert f(other) == 2", "assert f([0] * 3) == 2", "not python ("])
        self.assertEqual((t.kept, t.dropped), (1, 6))

    def test_repeated_assertions_count_once(self):
        self.assertEqual(translate(self.CODE, ["assert f(1) == 1", "assert f( 1 ) == 1"]).kept, 1)

    def test_tolerance_checks(self):
        t = translate(self.CODE, ["assert abs(f(1) - 0.33) < 1e-2"])
        self.assertEqual(t.signature, "func f(a: Int) -> Double")
        self.assertIn("< 0.01", t.tests)

    def test_decimal_results_allow_rounding_and_name_each_value_once(self):
        t = translate(self.CODE, ["assert f(1) == 0.3", "assert f(2) == 0.6"])
        self.assertEqual(t.tests.count("func closeEnough("), 1)
        self.assertIn("assert(closeEnough(f(a: 1), 0.3))", t.tests)
        self.assertNotIn("closeEnough", translate(self.CODE, ["assert f(1) == 3"]).tests)

    def test_strings_are_escaped(self):
        t = translate(self.CODE, [r"""assert f('a"b\\(c)\n\t\x00é') == ''"""])
        self.assertIn(r'''f(a: "a\"b\\(c)\n\t\u{0}é")''', t.tests)


class RefusalTests(unittest.TestCase):
    def refuse(self, reason: str, code: str, *tests: str):
        with self.assertRaises(Untranslatable) as e:
            translate(code, list(tests))
        self.assertEqual(e.exception.reason, reason)

    def test_never_guesses_a_type(self):
        f = "def f(a):\n    return a"
        self.refuse("unknown_type", f, "assert f([]) == 1")
        self.refuse("unknown_type", f, "assert f(1) == []")
        self.refuse("no_result", f, "assert f(1) is None")
        self.refuse("mixed_types", f, "assert f(1) == 1", "assert f('a') == 1")
        self.refuse("mixed_types", f, "assert f([1, 'a']) == 1")
        self.refuse("mixed_types", f, "assert f(1) == True", "assert f(1) == 2")
        self.refuse("mixed_types", "def f(a: str):\n    return a", "assert f(1) == 1")

    def test_shapes_swift_cannot_express_or_compare(self):
        f = "def f(a):\n    return a"
        self.refuse("mixed_types", f, "assert f((1, 2)) == 1", "assert f((1, 2, 3)) == 1")
        self.refuse("tuple_size", f, "assert f((1,)) == 1")
        self.refuse("not_hashable", f, "assert f({(1, 2): 3}) == 1")
        self.refuse("not_comparable", f, "assert f(1) == {'a': (1, 2)}")
        self.refuse("number_range", f, "assert f(9223372036854775808) == 1")

    def test_functions_whose_contract_does_not_carry_over(self):
        self.refuse("raises", "def f(a):\n    if a: raise ValueError\n    return a", "assert f(0) == 0")
        self.refuse("no_function", "class C:\n    def f(self, a): return a", "assert f(0) == 0")
        self.refuse("arguments", "def f(*a):\n    return a", "assert f(0) == 0")
        self.refuse("async_or_generator", "async def f(a):\n    return a", "assert f(0) == 0")
        self.refuse("async_or_generator", "def f(a):\n    yield a", "assert f(0) == 0")
        self.refuse("swift_keyword", "def f(func):\n    return 1", "assert f(0) == 0")
        self.refuse("bad_python", "def f(a:\n", "assert f(0) == 0")
        self.refuse("no_assertions", "def f(a):\n    return a", "print(f(1))")
        self.refuse("several_functions", "def f(a): return a\ndef g(a): return a", "assert f(0) == 0",
                    "assert g(0) == 0")


@unittest.skipUnless(os.environ.get("R6_DOCKER_TESTS") == "1", "set R6_DOCKER_TESTS=1 to compile in the sandbox")
class SandboxTests(unittest.TestCase):
    """The emitted Swift compiles, passes for a right answer and fails for a wrong one."""

    CASES = [
        ("def f(a, b):\n    return a", ["assert f([1, 2], 'q\"\\\\(x)') == {'q': [1, 2]}", "assert f([], 'e') == {}"],
         "{ return a.isEmpty ? [:] : [\"q\": a] }", "{ return [:] }"),
        ("def f(a):\n    return a", ["assert f(3) == [(1, 'a'), (2, 'b')]", "assert f(0) == []"],
         "{ return a == 0 ? [] : [(1, \"a\"), (2, \"b\")] }", "{ return [(1, \"a\")] }"),
        ("def f(a):\n    return a", ["assert f((1, 2.5)) == (2.5, 1)", "assert f((0, 0)) == (0, 0)"],
         "{ return (a.1, a.0) }", "{ return (a.1 + 1, a.0) }"),
        ("def f(a):\n    return a", ["assert f({1, 2}) == {2, 3}", "assert f({5}) == {6}"],
         "{ return Set(a.map { $0 + 1 }) }", "{ return a }"),
        ("def f(a):\n    return a", ["assert f([0.1, 0.2]) == 0.3", "assert f([1]) == 1"],
         "{ return a.reduce(0, +) }", "{ return a.reduce(0, +) + 0.001 }"),
        ("def f(a):\n    return a", ["assert f([1, None]) == None", "assert f([4]) == 4"],
         "{ return a.contains { $0 == nil } ? nil : a[0] }", "{ return 4 }"),
        ("def f(a):\n    return a", ["assert abs(f(3) - 0.333) < 1e-2", "assert f(1) == 1"],
         "{ return 1 / Double(a) }", "{ return 1 }"),
        ("def f(a):\n    return a", ["assert f(2)", "assert not f(3)"],
         "{ return a % 2 == 0 }", "{ return true }"),
    ]

    def test_right_answers_pass_and_wrong_answers_fail(self):
        from concurrent.futures import ThreadPoolExecutor

        from data_gen.round4_context_synth_v2 import DockerExecutor, verify
        jobs = []
        for code, tests, right, wrong in self.CASES:
            t = translate(code, tests)
            self.assertEqual(t.dropped, 0, tests)
            jobs += [(t, right, "pass"), (t, wrong, "fail")]
        with DockerExecutor(workers=4) as ex, ThreadPoolExecutor(4) as pool:
            got = list(pool.map(lambda j: verify(ex, "", f"{j[0].signature} {j[1]}", j[0].tests), jobs))
        for (t, body, want), have in zip(jobs, got):
            self.assertEqual(have, want, f"{t.signature} {body}\n{t.tests}")


if __name__ == "__main__":
    unittest.main()
