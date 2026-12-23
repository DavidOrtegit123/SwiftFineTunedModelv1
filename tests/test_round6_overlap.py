import json
import os
import unittest

from data_gen import round6_behavior as beh
from data_gen import round6_overlap as ov

DOCKER = os.environ.get("R6_DOCKER_TESTS") == "1"


class ReadSwiftValues(unittest.TestCase):
    def test_values(self):
        for text, want in [
            ("f(a: 1, b: -2.5) == true", ([1, -2.5], True)),
            (r'f(s: "a\"b\n") == nil', (['a"b\n'], None)),
            ("f(l: [] as [Int]) == [1, 2]", ([[]], [1, 2])),
            ('f(d: ["a" : 1, "b" : 2]) == [:]', ([{"a": 1, "b": 2}], {})),
            ("f(t: [(1, 2), (3, 4)]) == (5, 6)", ([[(1, 2), (3, 4)]], (5, 6))),
            ('f(x: [.success(1), .failure(-0.5)]) == .intValue(3)', ([[1, -0.5]], 3)),
            ("f(d: [(1, 2) : 3]) == 4", ([{(1, 2): 3}], 4)),
        ]:
            self.assertEqual(ov.read_assertion(text), want, text)

    def test_unknown_syntax_is_an_error_not_a_skip(self):
        with self.assertRaises(ValueError):
            ov.read_assertion("f(a: 1 + 2) == 3")

    def test_every_public_assertion_is_read(self):
        cases = ov.benchmark_cases()
        self.assertEqual(len(cases), 554)
        self.assertEqual(sum(map(len, cases.values())), 2335)


class SameResult(unittest.TestCase):
    def test_other_forms_of_the_same_answer(self):
        for got, want in [("XIX", "xix"), ((1, 2), [1, 2]), ({3, 1}, [1, 3]), (0.333, 1 / 3), ("", None), (-1, None),
                          ({"b": 2, "a": 1}, [("b", 2), ("a", 1)]), (2, 2.0), ([(1, "A")], [[1, "a"]])]:
            self.assertTrue(beh.same(got, want), (got, want))

    def test_different_answers(self):
        for got, want in [(5, 6), (1000, 1005), ("ab", "ba"), ([1, 2], [2, 1]), (None, 0), (None, False), ([1], 1),
                          ({"a": 1}, {"a": 2}), ("1", 1), (float("nan"), 1.0)]:
            self.assertFalse(beh.same(got, want), (got, want))


class ArgumentForms(unittest.TestCase):
    def forms(self, n, args):
        return [(whole, f(args)) for whole, f in beh.argument_forms(n, n, [args])]

    def test_orders_dropped_packed_and_unpacked(self):
        self.assertEqual(self.forms(2, [1, 2]), [(True, (1, 2)), (True, (2, 1))])
        self.assertEqual(self.forms(1, [[7, 8], 2]), [(False, ([7, 8],)), (False, (2,)), (False, ([[7, 8], 2],))])
        self.assertEqual(self.forms(3, [[1, 2, 3]]), [(False, (1, 2, 3))])
        self.assertEqual(self.forms(3, [1, 2]), [])


class Openings(unittest.TestCase):
    def test_removes_only_stock_words(self):
        text = "You are given a string `s`. Your task is to write a function `is_prime` that returns true if n is prime."
        out = ov.strip_openings(text)
        for gone in ("You are given", "Your task", "write a function"):
            self.assertNotIn(gone, out)
        for kept in ("a string `s`", "`is_prime`", "returns true if n is prime"):
            self.assertIn(kept, out)

    def test_pattern_is_frozen(self):
        self.assertEqual(ov.pattern_sha256(), ov.OPENINGS_SHA256)


class Wording(unittest.TestCase):
    def setUp(self):
        self.w = ov.Wording([{"name": f"f{i}", "user": f"Your task is to write a function that returns the value {w} of the array."}
                             for i, w in enumerate(["first", "last", "sum", "largest", "colour", "weather"])],
                            {"b_1": "/// Write a function to find the nth catalan number.\nfunc catalan(n: Int) -> Int {\n",
                             "b_2": "/// Write a function to return the value sum of the array.\nfunc total(a: [Int]) -> Int {\n"})

    def test_a_rare_shared_word_scores_high_and_stock_words_do_not(self):
        near = self.w.scores("Your task is to write a function that computes the nth Catalan number.")
        far = self.w.scores("Your task is to write a function that reports the weather in the city.")
        self.assertGreater(near["b_1"], 0.5)
        self.assertLess(max(far.values()), 0.2)

    def test_unseen_words_get_the_largest_weight(self):
        self.assertEqual(self.w.weight("zzz"), max(map(self.w.weight, ["zzz", "catalan", "array", "value"])))

    def test_examples_and_constraints_are_ignored(self):
        a = "Return the nth Catalan number."
        b = a + "\n\n**Constraints:**\n- 1 <= n <= 9 weather\n\nExample: `catalan(n: 3)` returns `5`."
        self.assertEqual(ov.words(a), ov.words(b))


class EasyTasks(unittest.TestCase):
    def test_tasks_that_a_trivial_answer_solves(self):
        easy = ov.easy_tasks(ov.benchmark_cases())
        for t in ("mbpp_477_is_lower", "mbpp_587_list_tuple", "mbpp_404_minimum", "mbpp_309_maximum", "mbpp_792_count_list",
                  "mbpp_89_closest_num", "HumanEval_48_is_palindrome",
                  "HumanEval_23_strlen", "HumanEval_27_flip_case", "HumanEval_28_concatenate", "mbpp_565_split"):  # some with empty input
            self.assertIn(t, easy)
        for t in ("mbpp_635_heap_sort", "mbpp_130_max_occurrences", "HumanEval_25_factorize", "HumanEval_156_int_to_mini_roman",
                  "HumanEval_55_fib", "HumanEval_58_common", "HumanEval_13_greatest_common_divisor"):
            self.assertNotIn(t, easy)


class Verdict(unittest.TestCase):
    KW = dict(exact={}, scores={"r": {"b": 0.3, "c": 0.05, "d": 0.05}}, easy={"c"}, line=0.5, floor=0.1)

    def reasons(self, result, **kw):
        return ov.verdict("r", {"r": result}, **{**self.KW, **kw})

    def test_clean_row(self):
        self.assertEqual(self.reasons({"status": "done", "match": [], "unresolved": []}), [])

    def test_match_unresolved_and_failed_runs_are_rejected(self):
        self.assertEqual(self.reasons({"status": "done", "match": ["b"], "unresolved": []}), ["behavior:b"])
        self.assertEqual(self.reasons({"status": "done", "match": [], "unresolved": ["b"]}), ["unresolved:b"])
        self.assertEqual(self.reasons({"status": "not_loaded", "match": [], "unresolved": []}), ["not_run:not_loaded"])
        self.assertEqual(ov.verdict("r", {}, **self.KW), ["not_run:missing"])

    def test_a_match_with_changed_arguments_also_needs_similar_wording(self):
        run = {"status": "done", "match": [], "unresolved": [], "loose_match": ["d"], "loose_unresolved": ["b"]}
        self.assertEqual(self.reasons(run), ["unresolved:b"])
        self.assertEqual(self.reasons({"status": "done", "match": ["d"], "unresolved": []}), ["behavior:d"])

    def test_easy_tasks_also_need_similar_wording(self):
        self.assertEqual(self.reasons({"status": "done", "match": ["c"], "unresolved": []}), [])
        self.assertEqual(self.reasons({"status": "done", "match": ["c"], "unresolved": []}, floor=0.01), ["behavior:c"])

    def test_wording_and_exact_checks(self):
        ok = {"status": "done", "match": [], "unresolved": []}
        self.assertEqual(self.reasons(ok, line=0.3), ["wording:b"])
        self.assertEqual(self.reasons(ok, exact={"r": "identifier_match:x"}), ["exact:identifier_match:x"])


class ExactChecks(unittest.TestCase):
    def row(self, body, name="zqx_total", want=3):
        sig = f"func {name}(a: Int) -> Int"
        return {"id": "r", "name": name, "signature": sig, "tests": f"assert({name}(a: 77123) == {want})",
                "user": f"Task: {body}\n\nImplement this declaration:\n```swift\n{sig}\n```"}

    def test_shared_wording_alone_does_not_reject(self):
        for body in ("You are given a string s. Your task is to write a function that returns the number of apples.",
                     "Given an array of strings where each string consists of only digits, return the longest run."):
            self.assertEqual(ov.exact_flags([self.row(body)]), {}, body)

    def test_names_and_whole_descriptions_reject(self):
        self.assertIn("identifier", ov.exact_flags([self.row("Count apples.", name="fizz_buzz")])["r"])
        self.assertIn("identifier", ov.exact_flags([self.row("Count apples.", name="fizzBuzz")])["r"])
        body = "Your task is this. Write a python function to find the sum of xor of all pairs of numbers in the given list."
        self.assertIn("description:mbpp", ov.exact_flags([self.row(body)])["r"])

    def test_a_benchmark_name_in_the_answer_still_counts(self):
        r = {**self.row("Count apples."), "answer": "func isPrime(_ n: Int) -> Bool { n > 1 }"}
        self.assertIn("identifier", ov.exact_flags([r])["r"])


class Reports(unittest.TestCase):
    def test_table_counts_rejections_per_label(self):
        labels = [{"id": "a", "label": "same"}, {"id": "b", "label": "same"}, {"id": "c", "label": "different"}]
        self.assertEqual(ov._table(labels, {"x": {"a", "c", "unlabelled"}}),
                         {"x": {"same": "1/2", "variant": "0/0", "different": "1/1"}})

    def test_every_reason_belongs_to_a_layer(self):
        for reason, layer in [("exact:identifier_match:x", "1_exact"), ("behavior:t", "2_behavior"), ("unresolved:t", "2_behavior"),
                              ("not_run:out_of_time", "2_behavior"), ("wording:t", "3_wording")]:
            self.assertEqual(ov._layer(reason), layer)

    def growth(self, tasks, corpus=()):
        return ov._growth((tasks, list(corpus), 0, [1, 2, len(tasks)]))

    def task(self, name, body, clear=True):
        sig = f"func {name}(a: Int) -> Int"
        return {"id": name, "name": name, "signature": sig, "tests": f"assert({name}(a: 1) == 2)", "clear": clear,
                "user": f"Task: {body}\n\nImplement this declaration:\n```swift\n{sig}\n```"}

    def test_growth_counts_only_clear_and_unique_rows(self):
        a = self.task("count_apples", "Count the ripe apples hanging on every tree of the northern orchard after rain.")
        copy = {**a, "id": "copy"}
        b = self.task("tide_height", "Estimate tomorrow's tide from moon phase, harbour depth and wind pressure readings.")
        self.assertEqual(self.growth([a, copy, b])[-1], 2)
        self.assertEqual(self.growth([a, {**b, "clear": False}, copy])[-1], 1)
        self.assertEqual(self.growth([a, b], corpus=[{**ov.as_row(a), "assistant": ""}])[-1], 1)


@unittest.skipUnless(DOCKER, "set R6_DOCKER_TESTS=1 to run in the Swift image")
class InTheSandbox(unittest.TestCase):
    CASES = {"double": [([1], 2), ([4], 8), ([10], 20)], "big": [([10**9], 1), ([3], 6), ([2], 4)]}

    def run_rows(self, **answers):
        return ov.run_behavior([{"id": k, "name": "f", "python": v} for k, v in answers.items()], self.CASES, workers=2)

    def test_match_and_clean(self):
        got = self.run_rows(twice="def f(x):\n    return x * 2", minus="def f(x):\n    print('noise')\n    return -x",
                            crash="def f(x):\n    raise ValueError(x)")
        self.assertEqual(got["twice"]["match"], ["double"])
        packed = ov.run_behavior([{"id": "p", "name": "f", "python": "def f(x):\n    return sum(x)"}],
                                 {"add": [([1, 2], 3), ([4, 5], 9), ([7, 7], 14)]}, workers=1)["p"]
        self.assertEqual((packed["match"], packed["loose_match"]), ([], ["add"]))
        for k in ("minus", "crash"):
            self.assertEqual((got[k]["status"], got[k]["match"], got[k]["unresolved"]), ("done", [], []), k)

    def test_nothing_that_could_not_be_judged_is_called_clean(self):
        got = self.run_rows(
            broken="def f(x) return x", other="def g(x):\n    return x",
            loop="def f(x):\n    while True: pass",
            c_loop="def f(x):\n    return sum(range(10**13))",
            swallows="def f(x):\n    while True:\n        try:\n            while True: pass\n        except BaseException: pass",
            memory="def f(x):\n    return len([0] * (x * 10**9))",
            quits="import os\ndef f(x):\n    os._exit(0)",
            slow="def f(x):\n    n = 0\n    for _ in range(x): n += 2\n    return n")
        self.assertEqual({got[k]["status"] for k in ("broken", "other")}, {"not_loaded"})
        for k in ("loop", "c_loop", "swallows", "memory", "quits"):
            self.assertTrue(got[k]["unresolved"] or got[k]["status"] != "done", (k, got[k]))
        # right on f(3) and f(2), too slow on f(10**9): nothing was seen to be wrong, so 'big' stays unresolved
        self.assertEqual((got["slow"]["match"], got["slow"]["unresolved"]), (["double"], ["big"]))

    def test_every_benchmark_task_is_matched_by_its_own_lookup_table(self):
        cases = ov.benchmark_cases()
        got = ov.run_behavior(ov.lookup_answers(cases), cases, workers=4)
        missed = [t for t in cases if t not in got[t]["match"]]
        self.assertEqual(missed, [])


if __name__ == "__main__":
    unittest.main()
