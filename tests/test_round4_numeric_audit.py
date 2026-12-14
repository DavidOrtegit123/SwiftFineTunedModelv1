"""Regression tests for Round 4 §2 Batch 2/3 final adjudication and numeric-boundary audit."""
from __future__ import annotations

import copy
import unittest

from data_gen.round4_batch5 import prior_flags, read
from data_gen.round4_batch6 import BASE, REVIEW as BATCH6_REVIEW
from data_gen.round4_batch6_prep import _batch5_blocked_flags, validate_audit_decisions
from data_gen.round4_checkpoint6_review import (
    filter_blocked_records,
    validate_checkpoint6_decisions,
    verify_batch23_queues,
)
from data_gen.round4_lineage import _read_jsonl, reconcile_continuation
from data_gen.round4_numeric_audit import (
    AUDIT_DIR,
    apply_numeric_audit,
    extract_target_95,
    validate_batch23_final_decision,
    validate_numeric_audit,
    verify_all,
)


class TestRound4NumericAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.b2_rows, cls.b3_open, cls.open_58 = verify_batch23_queues(BASE)
        cls.records = reconcile_continuation(BASE, BASE / "r4_batch6_queue.jsonl")
        snap5 = BASE / "checkpoint5_partial_snapshot"
        cls.sft = _read_jsonl(snap5 / "r4_pilot_reconciled_sft.jsonl") + cls.records["sft"]
        cls.rl = _read_jsonl(snap5 / "r4_pilot_reconciled_rl.jsonl") + cls.records["rl"]
        cls.repairs = _read_jsonl(snap5 / "r4_pilot_reconciled_repairs.jsonl") + cls.records["repairs"]
        cls.b6_revs = _read_jsonl(BASE / BATCH6_REVIEW)

        evidence5 = read(BASE / "checkpoint5_audit/audit_evidence.json")
        audit_decisions5 = _read_jsonl(BASE / "checkpoint5_audit/audit_decisions.jsonl")
        actionable_audit5, _ = validate_audit_decisions(cls.sft, evidence5, audit_decisions5)
        b5_blocked = _batch5_blocked_flags(cls.sft, _read_jsonl(BASE / "r4_batch5_review_queue.jsonl"))
        b6_accepted = {r["id"] for r in cls.b6_revs if r["decision"] == "accept"}
        b6_fresh = {r["id"]: r for r in cls.sft if r.get("batch_id") == 6}
        b6_blocked = [
            {"id": k, "family_id": b6_fresh[k]["family_id"], "decision": "exclude"}
            for k in b6_fresh if k not in b6_accepted
        ]
        cls.base_flags = prior_flags(BASE) + b5_blocked + actionable_audit5 + b6_blocked
        cls.c6_flags = validate_checkpoint6_decisions(
            cls.sft, cls.b6_revs, _read_jsonl(BASE / "checkpoint6_review/checkpoint6_decisions.jsonl")
        )
        cls.b23_orig = _read_jsonl(BASE / "checkpoint6_review/batch23_dispositions.jsonl")
        cls.final_actionable, cls.final_retained = validate_batch23_final_decision(
            cls.sft, cls.b23_orig, cls.open_58
        )
        cls.prior_and_b23_flags = cls.base_flags + cls.c6_flags + cls.final_actionable
        cls.target_members, cls.target_fams = extract_target_95(cls.sft, cls.prior_and_b23_flags)
        cls.screen_rows = _read_jsonl(AUDIT_DIR / "screen_95.jsonl")
        cls.probe_evidence = read(AUDIT_DIR / "probe_evidence.json")
        cls.decisions = _read_jsonl(AUDIT_DIR / "numeric_audit_decisions.jsonl")

    def test_live_verify_all_and_recount_invariants(self) -> None:
        summary = verify_all(BASE)
        self.assertEqual(summary["batch23_orig_recount"]["excluded_families"], 72)
        self.assertEqual(summary["batch23_orig_recount"]["quarantined_families"], 14)
        self.assertEqual(summary["batch23_final_recount"]["excluded_families"], 73)
        self.assertEqual(summary["batch23_final_recount"]["quarantined_families"], 13)
        self.assertEqual(summary["batch23_final_recount"]["eligible"], {"algo_unit": 97, "context_unit": 104})

        stats = summary["audit_stats"]
        self.assertEqual(stats["screened_total"], 95)
        self.assertEqual(stats["flagged"], 25)
        self.assertEqual(stats["controls"], 2)
        self.assertEqual(stats["screened_out"], 68)
        self.assertEqual(stats["decisions_by_type"], {"exclude": 16, "quarantine": 9})
        self.assertEqual(stats["distinct_blocked_families"], 25)

        rc = summary["recount"]
        conf = rc["confirmed_after_exclusions"]
        cons = rc["conservative_after_exclusions_and_quarantines"]
        self.assertEqual(conf["families"], 273)
        self.assertEqual(conf["rows"], 301)
        self.assertEqual(conf["excluded_families"], 89)
        self.assertEqual(conf["quarantined_families"], 13)
        self.assertEqual(conf["eligible"], {"algo_unit": 81, "context_unit": 104})
        self.assertEqual(conf["deficits"], {"algo_unit": 19, "context_unit": 0})
        self.assertFalse(conf["track_minimum_met"])

        self.assertEqual(cons["families"], 264)
        self.assertEqual(cons["rows"], 290)
        self.assertEqual(cons["excluded_families"], 89)
        self.assertEqual(cons["quarantined_families"], 22)
        self.assertEqual(cons["eligible"], {"algo_unit": 72, "context_unit": 104})
        self.assertEqual(cons["deficits"], {"algo_unit": 28, "context_unit": 0})
        self.assertFalse(cons["track_minimum_met"])

    def test_numeric_audit_fail_closed_missing_stale_duplicate_conflicting(self) -> None:
        # Missing decision
        with self.assertRaises(ValueError):
            validate_numeric_audit(self.target_members, self.screen_rows, self.probe_evidence, self.decisions[:-1])
        # Duplicate decision
        with self.assertRaises(ValueError):
            validate_numeric_audit(
                self.target_members, self.screen_rows, self.probe_evidence, self.decisions + [self.decisions[0]]
            )
        # Conflicting decision for same ID
        conflict = copy.deepcopy(self.decisions)
        dup = copy.deepcopy(conflict[0])
        dup["decision"] = "quarantine" if dup["decision"] == "exclude" else "exclude"
        with self.assertRaises(ValueError):
            validate_numeric_audit(self.target_members, self.screen_rows, self.probe_evidence, conflict + [dup])
        # Stale source_sha256 in decision
        stale = copy.deepcopy(self.decisions)
        stale[0]["source_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            validate_numeric_audit(self.target_members, self.screen_rows, self.probe_evidence, stale)
        # Stale source_sha256 in screen
        stale_screen = copy.deepcopy(self.screen_rows)
        stale_screen[0]["source_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            validate_numeric_audit(self.target_members, stale_screen, self.probe_evidence, self.decisions)
        # Control failure must fail closed
        bad_ctrl = copy.deepcopy(self.probe_evidence)
        bad_ctrl["probes"]["r4_q2_000337"]["probe_runs"][0]["run_status"] = "nonzero"
        bad_ctrl["probes"]["r4_q2_000337"]["probe_runs"][1]["run_status"] = "nonzero"
        with self.assertRaises(ValueError):
            validate_numeric_audit(self.target_members, self.screen_rows, bad_ctrl, self.decisions)
        # Replay disagreement must fail closed
        disagree = copy.deepcopy(self.probe_evidence)
        disagree["probes"]["r4_b3_0093"]["probe_runs"][1]["run_status"] = "ok"
        with self.assertRaises(ValueError):
            validate_numeric_audit(self.target_members, self.screen_rows, disagree, self.decisions)

    def test_sibling_blocking_gray_code_family_and_no_promotion(self) -> None:
        audit_flags, _ = validate_numeric_audit(
            self.target_members, self.screen_rows, self.probe_evidence, self.decisions
        )
        rc = apply_numeric_audit(
            self.sft, self.rl, self.repairs, self.prior_and_b23_flags, audit_flags, self.final_retained
        )
        blocked_fids = set(rc["blocked_conservative_family_ids"])
        # Quarantining r4_q2_000468 must block the entire 3-member Gray code family fam_fac1101ee8895a22
        gray_fid = "fam_fac1101ee8895a22"
        self.assertIn(gray_fid, blocked_fids)
        filtered = filter_blocked_records(self.sft, self.rl, self.repairs, blocked_fids)
        gray_siblings = {"r4_q2_000013", "r4_q2_000413", "r4_q2_000468"}
        for split_key in ("sft", "rl", "repairs"):
            remaining_ids = {r["id"] for r in filtered[split_key]}
            self.assertTrue(remaining_ids.isdisjoint(gray_siblings))
            self.assertFalse(any(r["family_id"] == gray_fid for r in filtered[split_key]))

        # Two-member path family (both screened out) remains intact and eligible
        path_siblings = {"r4_q2_000168", "r4_q2_000320"}
        self.assertTrue(path_siblings.issubset({r["id"] for r in filtered["sft"]}))

        # Verify zero promotion: conservative eligible algorithm count strictly equals 72 (97 - 25)
        self.assertEqual(rc["conservative_after_exclusions_and_quarantines"]["eligible"]["algo_unit"], 72)

    def test_deterministic_replay_under_reversed_input_order(self) -> None:
        flags1, stats1 = validate_numeric_audit(
            self.target_members, self.screen_rows, self.probe_evidence, self.decisions
        )
        flags2, stats2 = validate_numeric_audit(
            list(reversed(self.target_members)),
            list(reversed(self.screen_rows)),
            self.probe_evidence,
            list(reversed(self.decisions)),
        )
        self.assertEqual(stats1, stats2)
        rc1 = apply_numeric_audit(
            self.sft, self.rl, self.repairs, self.prior_and_b23_flags, flags1, self.final_retained
        )
        rc2 = apply_numeric_audit(
            list(reversed(self.sft)),
            list(reversed(self.rl)),
            list(reversed(self.repairs)),
            list(reversed(self.prior_and_b23_flags)),
            list(reversed(flags2)),
            list(reversed(self.final_retained)),
        )
        self.assertEqual(rc1, rc2)


if __name__ == "__main__":
    unittest.main()
