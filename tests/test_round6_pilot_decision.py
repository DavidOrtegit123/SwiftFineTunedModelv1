"""The Round 6 pilot's decision rule on made-up results."""
from __future__ import annotations

import json
import unittest

from eval.round6_pilot_decision import CONFIG_PATH, decide


def pairs(both: int, only_a: int, only_b: int, neither: int) -> list[tuple[bool, bool]]:
    return [(True, True)] * both + [(True, False)] * only_a + [(False, True)] * only_b + [(False, False)] * neither


def run(p, *, usd=0.0004, unique=2000, read=(0, 0), wrong=0.0, need=5469, spend=0.16):
    return decide(p, usd_per_answer={"A": usd, "B": usd}, unique_filtered_rows=unique, b_supported=read,
                  wrong_share=wrong, rows_needed=need, pilot_usd=spend)


class PilotDecisionTests(unittest.TestCase):
    def test_clear_pass_uses_a(self):
        d = run(pairs(100, 20, 22, 58))
        self.assertEqual((d["verdict"], d["arm"], d["usable"]), ("go", "A", 120))

    def test_the_bar_applies_to_the_chosen_arm_not_the_better_one(self):
        d = run(pairs(80, 15, 24, 81))  # A 95, B 104, interval includes 0
        self.assertEqual((d["arm"], d["usable"], d["verdict"]), ("A", 95, "ask_owner"))

    def test_low_yield_that_is_still_affordable_goes_to_the_owner(self):
        self.assertEqual(run(pairs(70, 20, 22, 88), usd=0.0003)["verdict"], "ask_owner")

    def test_low_yield_that_is_not_affordable_stops(self):
        self.assertEqual(run(pairs(70, 20, 22, 88), usd=0.0007)["verdict"], "stop_cost")

    def test_an_unfinished_run_is_not_decided(self):
        self.assertEqual(run(pairs(80, 10, 10, 30))["verdict"], "incomplete")

    def test_150_complete_pairs_are_enough(self):
        self.assertEqual(run(pairs(90, 10, 10, 40))["verdict"], "go")

    def test_b_needs_both_a_clear_gain_and_support_from_the_descriptions(self):
        gain = pairs(100, 5, 40, 55)
        self.assertEqual(run(gain, read=(16, 20))["arm"], "B")
        self.assertEqual(run(gain, read=(15, 20))["arm"], "A")
        self.assertEqual(run(gain, read=(0, 0))["arm"], "B")  # A never failed on a value, so B copied no mistake
        self.assertEqual(run(pairs(100, 20, 28, 52), read=(20, 20))["arm"], "A")  # gain within noise

    def test_thin_supply_asks_for_a_second_file(self):
        self.assertEqual(run(pairs(100, 20, 22, 58), unique=500)["verdict"], "measure_second_file")

    def test_too_many_wrong_answers_among_passing_rows_goes_to_the_owner(self):
        self.assertEqual(run(pairs(100, 20, 22, 58), wrong=0.11)["verdict"], "ask_owner")

    def test_limits_match_the_recipe(self):
        c = json.loads(CONFIG_PATH.read_text())
        self.assertEqual(c["target"]["new_rows_needed"],
                         c["target"]["training_rows"] + c["target"]["validation_rows"] - c["target"]["round5_rows_reused"])
        d = decide(pairs(100, 20, 22, 58), usd_per_answer={"A": 0.0004, "B": 0.0004}, unique_filtered_rows=2000,
                   b_supported=(0, 0), wrong_share=0.0, pilot_usd=0.16)
        self.assertEqual(d["rows_needed"], c["target"]["new_rows_needed"])


if __name__ == "__main__":
    unittest.main()
