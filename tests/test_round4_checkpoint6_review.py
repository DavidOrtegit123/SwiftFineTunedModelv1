"""Regression tests for Checkpoint 6 review layer and Batch 2/3 58-case dispositions."""
from __future__ import annotations

import copy
import unittest

from data_gen.round4_batch5 import prior_flags, read
from data_gen.round4_batch6 import BASE, REVIEW as BATCH6_REVIEW
from data_gen.round4_batch6_prep import _batch5_blocked_flags, validate_audit_decisions
from data_gen.round4_checkpoint6_review import (
    PRIOR_BATCH3_EXCLUSIONS,
    apply_checkpoint6_review,
    filter_blocked_records,
    validate_batch23_dispositions,
    validate_checkpoint6_decisions,
    verify_all,
    verify_batch23_queues,
)
from data_gen.round4_lineage import _read_jsonl, reconcile_continuation
from data_gen.round4_quality import review_families
from data_gen.round4_split import cluster_candidate_families


class TestCheckpoint6ReviewLayer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.b2_rows, cls.b3_open, cls.open_58 = verify_batch23_queues(BASE)
        cls.records = reconcile_continuation(BASE, BASE / "r4_batch6_queue.jsonl")
        snap5 = BASE / "checkpoint5_partial_snapshot"
        cls.sft = _read_jsonl(snap5 / "r4_pilot_reconciled_sft.jsonl") + cls.records["sft"]
        cls.rl = _read_jsonl(snap5 / "r4_pilot_reconciled_rl.jsonl") + cls.records["rl"]
        cls.repairs = _read_jsonl(snap5 / "r4_pilot_reconciled_repairs.jsonl") + cls.records["repairs"]
        cls.state = cls.records["state"]
        cls.b6_revs = _read_jsonl(BASE / BATCH6_REVIEW)
        cls.c6_decisions = _read_jsonl(BASE / "checkpoint6_review/checkpoint6_decisions.jsonl")
        cls.b23_dispositions = _read_jsonl(BASE / "checkpoint6_review/batch23_dispositions.jsonl")

        evidence = read(BASE / "checkpoint5_audit/audit_evidence.json")
        audit_decisions = _read_jsonl(BASE / "checkpoint5_audit/audit_decisions.jsonl")
        actionable_audit, _ = validate_audit_decisions(cls.sft, evidence, audit_decisions)
        b5_blocked = _batch5_blocked_flags(cls.sft, _read_jsonl(BASE / "r4_batch5_review_queue.jsonl"))
        b6_accepted = {r["id"] for r in cls.b6_revs if r["decision"] == "accept"}
        b6_fresh = {r["id"]: r for r in cls.sft if r.get("batch_id") == 6}
        b6_blocked = [
            {"id": k, "family_id": b6_fresh[k]["family_id"], "decision": "exclude"}
            for k in b6_fresh if k not in b6_accepted
        ]
        cls.base_flags = prior_flags(BASE) + b5_blocked + actionable_audit + b6_blocked

    def test_live_verify_all_and_invariants(self) -> None:
        summary = verify_all(BASE)
        self.assertEqual(summary["pairs"], 403)
        self.assertEqual(summary["repairs"], 31)
        rc = summary["recount"]
        self.assertEqual(rc["historical_checkpoint6"]["eligible"], {"algo_unit": 102, "context_unit": 104})
        self.assertEqual(rc["after_checkpoint6_5_decisions"]["eligible"], {"algo_unit": 97, "context_unit": 104})
        self.assertEqual(rc["after_checkpoint6_5_decisions"]["families"], 344)
        self.assertEqual(rc["after_checkpoint6_5_decisions"]["rows"], 372)
        self.assertEqual(rc["with_all_58_withheld"]["families"], 286)
        self.assertEqual(rc["with_all_58_withheld"]["rows"], 314)
        retained_n = len(rc["retained_training_only_ids"])
        self.assertEqual(retained_n, 3)
        self.assertEqual(rc["after_batch23_dispositions"]["families"], 286 + retained_n)
        self.assertEqual(rc["after_batch23_dispositions"]["rows"], 314 + retained_n)
        self.assertEqual(rc["after_batch23_dispositions"]["eligible"], {"algo_unit": 97, "context_unit": 104})
        self.assertFalse(rc["after_batch23_dispositions"]["track_minimum_met"])

    def test_checkpoint6_decisions_fail_closed(self) -> None:
        # Missing record
        with self.assertRaises(ValueError):
            validate_checkpoint6_decisions(self.sft, self.b6_revs, self.c6_decisions[:-1])
        # Duplicate record
        with self.assertRaises(ValueError):
            validate_checkpoint6_decisions(self.sft, self.b6_revs, self.c6_decisions + [self.c6_decisions[0]])
        # Stale source_sha256
        stale = copy.deepcopy(self.c6_decisions)
        stale[0]["source_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            validate_checkpoint6_decisions(self.sft, self.b6_revs, stale)
        # Mismatched family_id
        bad_fam = copy.deepcopy(self.c6_decisions)
        bad_fam[0]["family_id"] = "fam_0000000000000000"
        with self.assertRaises(ValueError):
            validate_checkpoint6_decisions(self.sft, self.b6_revs, bad_fam)

    def test_batch23_dispositions_fail_closed(self) -> None:
        # Missing record
        with self.assertRaises(ValueError):
            validate_batch23_dispositions(
                self.sft, self.rl, self.state, self.repairs, self.b2_rows, self.b3_open, self.b23_dispositions[:-1]
            )
        # Duplicate record
        with self.assertRaises(ValueError):
            validate_batch23_dispositions(
                self.sft, self.rl, self.state, self.repairs, self.b2_rows, self.b3_open,
                self.b23_dispositions + [self.b23_dispositions[0]],
            )
        # Stale source_sha256
        stale = copy.deepcopy(self.b23_dispositions)
        stale[0]["source_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            validate_batch23_dispositions(
                self.sft, self.rl, self.state, self.repairs, self.b2_rows, self.b3_open, stale
            )
        # Mismatched family_id
        bad_fam = copy.deepcopy(self.b23_dispositions)
        bad_fam[0]["family_id"] = "fam_deadbeef00000000"
        with self.assertRaises(ValueError):
            validate_batch23_dispositions(
                self.sft, self.rl, self.state, self.repairs, self.b2_rows, self.b3_open, bad_fam
            )
        # Reopening a prior Batch 3 exclusion must fail closed
        reopened = copy.deepcopy(self.b23_dispositions)
        reopened[0]["id"] = sorted(PRIOR_BATCH3_EXCLUSIONS)[0]
        with self.assertRaises(ValueError):
            validate_batch23_dispositions(
                self.sft, self.rl, self.state, self.repairs, self.b2_rows, self.b3_open, reopened
            )
        # Retained case without Docker verification must fail closed
        unverified = copy.deepcopy(self.b23_dispositions)
        for rec in unverified:
            if rec["decision"] == "retain_training_only":
                rec["docker_verified"] = False
                break
        with self.assertRaises(ValueError):
            validate_batch23_dispositions(
                self.sft, self.rl, self.state, self.repairs, self.b2_rows, self.b3_open, unverified
            )

    def test_family_wide_blocking_across_sft_rl_repairs_and_no_promotion(self) -> None:
        # Block a multi-member family that has repairs and verify all SFT, RL, and repair rows are removed.
        repair_fids = {r["family_id"] for r in self.repairs}
        self.assertTrue(repair_fids)
        target_fid = sorted(repair_fids)[0]
        filtered = filter_blocked_records(self.sft, self.rl, self.repairs, {target_fid})
        self.assertFalse(any(r["family_id"] == target_fid for r in filtered["sft"]))
        self.assertFalse(any(r["family_id"] == target_fid for r in filtered["rl"]))
        self.assertFalse(any(r["family_id"] == target_fid for r in filtered["repairs"]))

        # Retaining any subset of the 58 training-only cases can never increase holdout eligibility above 97/104.
        c6_flags = validate_checkpoint6_decisions(self.sft, self.b6_revs, self.c6_decisions)
        b23_actionable, b23_retained = validate_batch23_dispositions(
            self.sft, self.rl, self.state, self.repairs, self.b2_rows, self.b3_open, self.b23_dispositions
        )
        rc = apply_checkpoint6_review(
            self.sft, self.rl, self.repairs, self.base_flags, c6_flags, b23_actionable, b23_retained, self.open_58
        )
        self.assertEqual(rc["after_batch23_dispositions"]["eligible"], {"algo_unit": 97, "context_unit": 104})
        self.assertEqual(rc["after_batch23_dispositions"]["deficits"], {"algo_unit": 3, "context_unit": 0})
        self.assertFalse(rc["after_batch23_dispositions"]["track_minimum_met"])

    def test_deterministic_replay_under_reversed_input_order(self) -> None:
        c6_flags = validate_checkpoint6_decisions(self.sft, self.b6_revs, list(reversed(self.c6_decisions)))
        b23_actionable, b23_retained = validate_batch23_dispositions(
            list(reversed(self.sft)),
            list(reversed(self.rl)),
            list(reversed(self.state)),
            list(reversed(self.repairs)),
            list(reversed(self.b2_rows)),
            list(reversed(self.b3_open)),
            list(reversed(self.b23_dispositions)),
        )
        rc1 = apply_checkpoint6_review(
            self.sft, self.rl, self.repairs, self.base_flags, c6_flags, b23_actionable, b23_retained, self.open_58
        )
        rc2 = apply_checkpoint6_review(
            list(reversed(self.sft)),
            list(reversed(self.rl)),
            list(reversed(self.repairs)),
            list(reversed(self.base_flags)),
            list(reversed(c6_flags)),
            list(reversed(b23_actionable)),
            list(reversed(b23_retained)),
            list(reversed(self.open_58)),
        )
        self.assertEqual(rc1, rc2)

    def test_independent_track_minima_rejects_surplus_substitution(self) -> None:
        # Even with 104 context (>= 100), 97 algorithm (< 100) must report track_minimum_met=False.
        families = cluster_candidate_families(self.sft, strict_lineage=True)
        c6_flags = validate_checkpoint6_decisions(self.sft, self.b6_revs, self.c6_decisions)
        _, summary = review_families(families, self.base_flags + c6_flags)
        self.assertGreaterEqual(summary["eligible"]["context_unit"], 104)
        self.assertEqual(summary["eligible"]["algo_unit"], 97)
        self.assertEqual(summary["deficits"], {"algo_unit": 3, "context_unit": 0})
        self.assertFalse(summary["track_minimum_met"])


if __name__ == "__main__":
    unittest.main()
