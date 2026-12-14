"""Offline family-level review and per-track minimums."""

import unittest

from data_gen.round4_quality import review_families


def family(i, track="algo_unit"):
    return {"family_id": str(i), "members": [{"id": str(i)}],
            "eligible_for_holdout": True, "track": track}


class TestQualityReview(unittest.TestCase):
    def test_surplus_cannot_cover_missing_track(self):
        families = [family(i) for i in range(100)]
        families.extend(family(i, "context_unit") for i in range(100, 211))
        self.assertTrue(review_families(families, [])[1]["track_minimum_met"])
        families[0]["members"].append({"id": "sibling"})
        for decision in ("exclude", "quarantine"):
            kept, result = review_families(families, [
                {"id": "sibling", "family_id": "0", "decision": decision}
            ])
            self.assertNotIn(families[0], kept)
            self.assertFalse(result["track_minimum_met"])
            self.assertEqual(result["deficits"], {"algo_unit": 1, "context_unit": 0})
            self.assertEqual(result["rows"], 210)
        self.assertEqual(len(families[0]["members"]), 2)

    def test_mismatched_decisions_and_duplicate_ids_fail_closed(self):
        flag = {"id": "1", "family_id": "1", "decision": "exclude"}
        for change in ({"id": "missing"}, {"family_id": "2"}, {"decision": "accept"}):
            with self.assertRaises(ValueError):
                review_families([family(1)], [dict(flag, **change)])
        with self.assertRaises(ValueError):
            review_families([family(1), family(1)], [])

    def test_removing_bad_member_cannot_promote_a_training_family(self):
        mixed = dict(family(1), eligible_for_holdout=False)
        mixed["members"].append({"id": "bad"})
        kept, result = review_families([mixed, family(2)], [
            {"id": "bad", "family_id": "1", "decision": "exclude"},
            {"id": "1", "family_id": "1", "decision": "quarantine"},
        ])
        self.assertEqual(kept, [family(2)])
        self.assertEqual(result["excluded_families"], 1)
        self.assertEqual(result["quarantined_families"], 0)
        self.assertEqual(result["eligible"]["algo_unit"], 1)
