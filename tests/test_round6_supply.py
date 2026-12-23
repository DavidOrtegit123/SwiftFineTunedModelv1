import random
import unittest

from data_gen import round6_supply as sup
from data_gen.round6_source import as_row, unique_rows


def task(name, body, clear=True):
    sig = f"func {name}(a: Int) -> Int"
    return {"id": name, "name": name, "signature": sig, "tests": f"assert({name}(a: 1) == 2)", "clear": clear,
            "user": f"Task: {body}\n\nImplement this declaration:\n```swift\n{sig}\n```"}


A = task("count_apples", "Count the ripe apples hanging on every tree of the northern orchard after rain.")
B = task("tide_height", "Estimate tomorrow's tide from moon phase, harbour depth and wind pressure readings.")
C = task("queue_wait", "Work out how long the last customer waits when two cashiers serve a line of shoppers.")


def count(first, second, corpus=(), seed=0):
    rows = [t for t in first + second if t["clear"]]
    return sup.count(first, second, sup.near_duplicates(rows, list(corpus), workers=1), seed)


class Count(unittest.TestCase):
    def test_second_file_adds_only_rows_that_the_first_does_not_have(self):
        self.assertEqual(count([A, B], [{**A, "id": "copy"}, C])[2:], [2, 3])

    def test_first_file_is_counted_before_the_second_whatever_the_seed(self):
        for seed in range(5):
            self.assertEqual(count([A], [B, C], seed=seed)[2:], [1, 3])

    def test_rejected_rows_and_corpus_rows_never_count(self):
        self.assertEqual(count([A, {**B, "clear": False}], [C])[2:], [1, 2])
        self.assertEqual(count([A, B], [C], corpus=[{**as_row(A), "id": "round5"}])[2:], [1, 2])

    def test_replay_gives_the_same_rows_as_unique_rows(self):
        rng = random.Random(3)
        words = "orchard harbour lantern copper violin meadow glacier ticket saddle pepper canyon ribbon walnut engine".split()
        rows = [task(f"f{i}", " ".join(rng.choices(words, k=9))) for i in range(60)]
        near = sup.near_duplicates(rows, [as_row(rows[0])], workers=2)
        sizes = set()
        for seed in range(6):
            order = random.Random(seed).sample(rows, len(rows))
            want = [t["id"] for t in unique_rows(order, [as_row(rows[0])])[0]]
            self.assertEqual(sup.keep([t["id"] for t in order], near), set(want))
            sizes.add(len(want))
        self.assertTrue(all(1 < n < 59 for n in sizes), sizes)  # the example really has near duplicates


class Projection(unittest.TestCase):
    def test_steady_growth(self):
        # each doubling multiplies the count by 2 ** 0.5
        self.assertAlmostEqual(sup.steady(100, 100 * 2 ** .5, 8), 100 * 2 ** 1.5)

    def test_slowing_equals_steady_when_growth_does_not_slow(self):
        n = [100 * 2 ** (.5 * k) for k in range(4)]
        self.assertAlmostEqual(sup.slowing(n, 8), sup.steady(n[2], n[3], 8))

    def test_slowing_lowers_the_exponent_by_the_same_step_each_doubling(self):
        n = [100, 100 * 2 ** .9, 100 * 2 ** 1.7, 100 * 2 ** 2.4]  # .9, .8, .7, so .6 and .5 come next
        self.assertAlmostEqual(sup.slowing(n, 8), 100 * 2 ** (2.4 + .6 + .5))

    def test_slowing_never_speeds_up_or_shrinks(self):
        up = [100, 100 * 2 ** .5, 100 * 2 ** 1.1, 100 * 2 ** 1.8]
        self.assertAlmostEqual(sup.slowing(up, 8), sup.steady(up[2], up[3], 8))
        flat = [100, 190, 220, 221]
        self.assertGreaterEqual(sup.slowing(flat, 50), 221)

    def test_files_needed(self):
        f = lambda files: 100 * files
        self.assertEqual(sup.files_needed(f, 1000), 10)
        self.assertIsNone(sup.files_needed(f, 5001))


class Rule(unittest.TestCase):
    def test_verdicts(self):
        for low, slow, want in [(5469, 5469, "enough"), (6000, 5468, "borderline"), (5468, 6000, "borderline"), (10, 10, "not_enough")]:
            self.assertEqual(sup.verdict(low, slow), want)


if __name__ == "__main__":
    unittest.main()
