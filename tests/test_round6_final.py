import unittest

from scripts import round6_final as rf


class Pool(unittest.TestCase):
    ROWS = [{"id": f"r{i}"} for i in range(50)]

    def test_leaves_out_read_and_labelled_rows_and_the_order_is_fixed(self):
        got = rf.pool(self.ROWS, {"r1", "r2"}, {"r3"})
        self.assertEqual(set(got), {f"r{i}" for i in range(50)} - {"r1", "r2", "r3"})
        self.assertEqual(got, rf.pool(self.ROWS[::-1], {"r1", "r2"}, {"r3"}))
        self.assertNotEqual(got, sorted(got))


class Survivors(unittest.TestCase):
    def test_flagged_unreadable_and_unanswered_rows_are_dropped(self):
        one = {"a": [], "b": [("M3", "same")], "c": [], "d": [], "f": []}  # step one could not be read for e
        two = {"a": [("M3", "different")], "b": [("M3", "different")], "c": [("M3", "variant")], "d": None, "e": [("M3", "different")]}
        left, why = rf.survivors(list("abcdef"), one, two)
        self.assertEqual(left, ["a", "b"])
        self.assertEqual(why, {"flagged": 1, "unreadable": 3})


class Audit(unittest.TestCase):
    def test_candidates_are_merged_and_sorted_so_they_show_no_grade_or_rank(self):
        self.assertEqual(rf.audit_list(["M94", "H7"], ["M3", "H7"]), ["H7", "M3", "M94"])

    def test_gates(self):
        self.assertEqual(rf.gate(300, 2), "go on")
        self.assertEqual(rf.gate(300, 3), "stop")
        self.assertEqual(rf.gate(1000, 4), "pass")
        self.assertEqual(rf.gate(1000, 5), "stop")
        self.assertEqual(rf.gate(600, 5), "stop")

    def test_upper_limit_matches_the_table_agreed_with_astra(self):
        self.assertEqual([rf.upper_left(6700, 1000, x) for x in range(5)], [18, 28, 37, 46, 54])


if __name__ == "__main__":
    unittest.main()
