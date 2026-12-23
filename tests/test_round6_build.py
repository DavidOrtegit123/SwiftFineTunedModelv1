import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from scripts import round6_build as rb

DOCKER = os.environ.get("R6_DOCKER_TESTS") == "1"


class Signatures(unittest.TestCase):
    def test_key_ignores_order_optionals_and_number_kind(self):
        a = rb.argument_key("func f(xs: [Int], label: String?) -> Int")
        b = rb.argument_key("func g(name: String, ys: [Double]) -> [String]")
        self.assertEqual(a, b)

    def test_key_reads_nested_types_and_defaults(self):
        self.assertEqual(rb.argument_key("func f(m: [String: (Int, Int)], k: Int = 3) -> Bool"),
                         ("Num", "[String: (Num, Num)]"))
        self.assertEqual(rb.argument_key("func f() -> Int"), ())

    def test_text_and_list_of_text_are_different(self):
        self.assertNotEqual(rb.argument_key("func f(a: String) -> Int"), rb.argument_key("func f(a: [String]) -> Int"))


class OwnCases(unittest.TestCase):
    def test_reads_plain_and_rounded_checks(self):
        tests = ("func closeEnough(_ a: Double, _ b: Double) -> Bool { abs(a - b) <= 1e-9 * max(1, abs(b)) }\n"
                 "do { let want: [Int] = [1, 2]; assert(f(a: 3, b: \"x == y\") == want) }\n"
                 "assert(closeEnough(f(a: 1, b: \"z\"), 2.5))\n")
        self.assertEqual(rb.own_cases(tests), [([3, "x == y"], [1, 2]), ([1, "z"], 2.5)])

    def test_a_check_that_cannot_be_read_is_left_out(self):
        self.assertEqual(rb.own_cases("do { let want: Int = odd(); assert(f(a: 1) == want) }"), [])


def near(*pairs, ids="abcdef"):
    out = {i: set() for i in ids}
    for x, y in pairs:
        out[x].add(y)
        out[y].add(x)
    return out


class Pick(unittest.TestCase):
    def pick(self, order, text=(), behavior=(), old=(), unreadable=()):
        twins = near(*behavior, ids="abcdefXY")
        calls = []

        def same(new, kept):
            calls.append(list(new))
            return {i: None if i in unreadable else twins[i] & {*new, *kept, *old} for i in new}
        return rb.pick(list(order), near(*text), same, set(old)), calls

    def test_keeps_one_of_each_text_and_behavior_group(self):
        self.assertEqual(self.pick("abcd", text=[("a", "b")], behavior=[("c", "d")])[0], ["a", "c"])

    def test_a_row_that_repeats_the_old_pool_is_dropped(self):
        self.assertEqual(self.pick("ab", behavior=[("a", "X")], old="X")[0], ["b"])

    def test_a_row_blocked_by_a_dropped_row_gets_its_turn(self):
        # b is a near duplicate of a, but a goes because it repeats X
        kept, calls = self.pick("ab", text=[("a", "b")], behavior=[("a", "X")], old="X")
        self.assertEqual((kept, calls), (["b"], [["a"], ["b"]]))

    def test_a_row_that_could_not_be_compared_is_dropped(self):
        self.assertEqual(self.pick("ab", unreadable="a")[0], ["b"])


class Twins(unittest.TestCase):
    def test_both_directions_are_needed(self):
        got = {"a": {"b", "c"}, "b": {"a"}, "c": set()}
        self.assertEqual(rb.twins(["a"], got, done={"a", "b", "c"}, readable={"a", "b", "c"}), {"a": {"b"}})

    def test_one_direction_counts_when_the_other_row_did_not_finish(self):
        got = {"a": {"b"}, "b": set()}
        self.assertEqual(rb.twins(["a"], got, done={"a"}, readable={"a", "b"}), {"a": {"b"}})

    def test_unfinished_or_unreadable_rows_are_unknown(self):
        self.assertEqual(rb.twins(["a", "b"], {"a": set(), "b": set()}, done={"a"}, readable={"b"}), {"a": None, "b": None})


class Batches(unittest.TestCase):
    MAP = {n: [[t, 0, 100]] for n, t in enumerate(["x"] * 6 + ["y"] * 3 + ["z"] * 2)}

    def test_two_of_the_best_type_and_one_of_each_other(self):
        got = rb.next_batch(self.MAP, set(), {"x": .1, "y": .3, "z": .2})
        kinds = [self.MAP[n][0][0] for n in got]
        self.assertEqual((len(set(got)), kinds.count("y"), kinds.count("z"), kinds.count("x")), (5, 2, 2, 1))

    def test_a_finished_type_passes_its_place_on_and_done_files_never_return(self):
        got = rb.next_batch(self.MAP, {6, 7, 8}, {"x": .1, "y": .3, "z": .2})
        self.assertEqual((len(got), set(got) & {6, 7, 8}), (5, set()))
        self.assertEqual(len(rb.next_batch(self.MAP, set(range(9)), {"z": .2})), 2)
        self.assertEqual(rb.next_batch(self.MAP, set(self.MAP), {}), [])

    def test_the_order_is_fixed(self):
        self.assertEqual(rb.next_batch(self.MAP, set(), {"x": .1}), rb.next_batch(self.MAP, set(), {"x": .1}))

    def test_a_mixed_file_counts_as_its_largest_type(self):
        self.assertEqual(rb.main_type([["x", 0, 10], ["y", 10, 30], ["x", 40, 15]]), "y")

    def test_rate_comes_from_the_last_batch_that_had_enough_of_the_type(self):
        reports = [{"source_rows": {"x": 5000, "y": 5000}, "new_distinct": {"x": 50, "y": 500}},
                   {"source_rows": {"x": 5000, "y": 10}, "new_distinct": {"x": 5, "y": 9}}]
        self.assertEqual(rb.rates(reports), {"x": .001, "y": .1})

    def test_stop_rules(self):
        self.assertIsNone(rb.stop_reason(7899, 3, 8.1))
        self.assertEqual(rb.stop_reason(7900, 3, 9), "target")
        self.assertEqual(rb.stop_reason(100, 0, 9), "all files used")
        self.assertEqual(rb.stop_reason(100, 3, 7.9), "disk")


class ReadingLists(unittest.TestCase):
    def test_dropped_matches_are_full_matches_of_easy_tasks_with_little_shared_wording(self):
        ran = {"match": ["easy_far", "easy_near", "hard"], "loose_match": ["easy_far2"]}
        scores = {"easy_far": .02, "easy_near": .3, "hard": .01, "easy_far2": .01}
        self.assertEqual(rb.dropped_matches(ran, scores, {"easy_far", "easy_near", "easy_far2"}), ["easy_far"])

    def test_names_are_compared_by_word(self):
        self.assertEqual(rb.name_likeness("mbpp_57_find_Max_Num", "findMaxNums"), 1)
        self.assertEqual(rb.name_likeness("HumanEval_31_is_prime", "is_even"), 1 / 3)
        self.assertEqual(rb.name_likeness("swifteval_10", "get"), 0)

    def test_nearest_uses_wording_and_name(self):
        scores = {"a": {"mbpp_1_sum_list": .5}, "b": {"mbpp_1_sum_list": .2}, "c": {"mbpp_1_sum_list": .3}}
        names = {"a": "area", "b": "sumList", "c": "volume"}
        self.assertEqual(rb.nearest(scores, names, 2), {"mbpp_1_sum_list": ["b", "a"]})

    def test_labels_remove_every_same_row_and_all_but_one_variant_per_task(self):
        labels = [{"id": "a", "benchmark": "t1", "label": "same"}, {"id": "b", "benchmark": "t1", "label": "variant"},
                  {"id": "c", "benchmark": "t1", "label": "variant"}, {"id": "d", "benchmark": "t2", "label": "variant"},
                  {"id": "d", "benchmark": "t3", "label": "same"}, {"id": "e", "benchmark": "t2", "label": "different"}]
        self.assertEqual(rb.to_remove(labels, ["e", "c", "b", "a", "d"]), {"a": "same", "d": "same", "b": "variant"})

    def test_a_variant_of_two_tasks_uses_both_places(self):
        labels = [{"id": "a", "benchmark": t, "label": "variant"} for t in ("t1", "t2")]
        labels += [{"id": "b", "benchmark": "t2", "label": "variant"}, {"id": "c", "benchmark": "t3", "label": "variant"}]
        self.assertEqual(rb.to_remove(labels, ["a", "b", "c"]), {"b": "variant"})

    def test_no_variant_stays_when_the_row_count_allows_it(self):
        labels = [{"id": "a", "benchmark": "t1", "label": "variant"}, {"id": "b", "benchmark": "t2", "label": "same"},
                  {"id": "c", "benchmark": "t3", "label": "different"}]
        self.assertEqual(rb.to_remove(labels, ["a", "b", "c"], keep_one=False), {"a": "variant", "b": "same"})

    def test_an_unknown_label_or_row_is_refused(self):
        for bad in ({"id": "a", "benchmark": "t1", "label": "smae"}, {"id": "zz", "benchmark": "t1", "label": "same"}):
            with self.assertRaises(ValueError):
                rb.to_remove([bad], ["a"])


class Cleaning(unittest.TestCase):
    def test_rows_leave_for_the_first_reason_that_applies(self):
        rows = [{"id": i} for i in "abcd"]
        left, why = rb.leave_out(rows, [("label", {"a": "same", "b": "variant"}), ("private", {"b", "c"})])
        self.assertEqual([r["id"] for r in left], ["d"])
        self.assertEqual(why, {"label": 2, "private": 1})

    def test_the_sample_has_enough_of_every_type_and_is_fixed(self):
        rows = [{"id": f"{t}{n}", "domain": t, "generation_algorithm": "x"} for t, many in (("a", 900), ("b", 30), ("c", 70)) for n in range(many)]
        got = rb.reading_sample(rows, 300, 50, seed=1)
        of = lambda t: sum(i.startswith(t) for i in got)
        self.assertEqual((len(got), len(set(got)), of("b")), (300, 300, 30))
        self.assertGreaterEqual(of("c"), 50)
        self.assertGreater(of("a"), 150)
        self.assertEqual(got, rb.reading_sample(rows[::-1], 300, 50, seed=1))
        self.assertNotEqual(got, rb.reading_sample(rows, 300, 50, seed=2))

    def test_the_repair_removes_labelled_rows_and_draws_only_rows_not_read_before(self):
        row = lambda i: {"id": i, "domain": "generic", "generation_algorithm": "evol-instruct"}
        rows = [row(f"r{n:03}") for n in range(100)]
        label = lambda i, kind: {"id": i, "benchmark": "mbpp_1", "label": kind}
        labels = [label("r000", "same"), label("r001", "variant"), label("r002", "variant"), label("r003", "different")]
        left, count, sample = rb.repair_rows(rows, labels, read={"r004", "r005"}, n=30, each=10, seed=7)
        self.assertEqual([r["id"] for r in left], [f"r{n:03}" for n in range(3, 100)])
        self.assertEqual(count, {"same": 1, "variant": 2})
        self.assertEqual(len(set(sample)), 30)
        self.assertFalse({"r000", "r001", "r002", "r004", "r005"} & set(sample))
        every = rb.repair_rows(rows, labels, read={"r004", "r005"}, n=100, each=10, seed=7)[2]
        self.assertEqual(sorted(every), [f"r{n:03}" for n in (3, *range(6, 100))])
        with self.assertRaises(ValueError):
            rb.repair_rows(rows, [label("gone", "same")], read=set(), n=30, each=10, seed=7)


class Download(unittest.TestCase):
    def test_a_wrong_file_is_refused_and_never_gets_the_final_name(self):
        with tempfile.TemporaryDirectory() as d:
            source, out = Path(d) / "source", Path(d) / "out.parquet"
            source.write_bytes(b"data")
            good = {"size": 4, "sha256": hashlib.sha256(b"data").hexdigest()}
            with self.assertRaises(ValueError):
                rb.fetch(source.as_uri(), out, {**good, "sha256": "0" * 64})
            self.assertFalse(out.exists())
            rb.fetch(source.as_uri(), out, good)
            self.assertEqual(out.read_bytes(), b"data")


@unittest.skipUnless(DOCKER, "set R6_DOCKER_TESTS=1")
class InTheSandbox(unittest.TestCase):
    def row(self, name, body, cases):
        tests = "\n".join(f"do {{ let want: Int = {w}; assert({name}(a: {a}, b: {b}) == want) }}" for a, b, w in cases)
        return {"id": name, "name": name, "signature": f"func {name}(a: Int, b: Int) -> Int", "tests": tests,
                "python": f"def {name}(a, b):\n    {body}\n"}

    def test_same_behavior_is_found_in_both_directions_only(self):
        total = self.row("total", "return a + b", [(1, 2, 3), (4, 4, 8), (0, 5, 5)])
        added = self.row("added", "return b + a", [(7, 2, 9), (1, 1, 2), (3, 0, 3)])
        other = self.row("other", "return a * b", [(1, 2, 2), (4, 4, 16), (0, 5, 0)])
        slow = self.row("slow", "while True: pass", [(1, 2, 2), (4, 4, 16), (0, 5, 0)])
        got = rb.same_behavior([added, other, slow], [total])
        self.assertEqual((got["added"], got["other"]), ({"total"}, set()))
        self.assertFalse(got["slow"])


if __name__ == "__main__":
    unittest.main()
