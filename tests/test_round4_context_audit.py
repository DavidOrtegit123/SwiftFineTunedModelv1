"""Regression tests for Round 4 §2 final numeric adjudication and 106-member context audit."""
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
from data_gen.round4_context_audit import (
    CONTEXT_AUDIT_DIR,
    apply_context_audit,
    extract_target_106_context,
    validate_context_audit,
    validate_numeric_final_decision,
    verify_all,
)
from data_gen.round4_lineage import _read_jsonl, reconcile_continuation
from tests.private_data import requires_private
from data_gen.round4_numeric_audit import AUDIT_DIR as NUMERIC_AUDIT_DIR, validate_batch23_final_decision


@requires_private(BASE / "checkpoint2_snapshot/sha256.json", BASE / "r4_batch6_queue.jsonl",
                  BASE / "checkpoint5_partial_snapshot", BASE / "checkpoint5_audit/audit_evidence.json")
class TestRound4ContextAudit(unittest.TestCase):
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
        cls.final_b23_actionable, cls.final_b23_retained = validate_batch23_final_decision(
            cls.sft, cls.b23_orig, cls.open_58
        )
        cls.prior_and_b23_flags = cls.base_flags + cls.c6_flags + cls.final_b23_actionable
        cls.orig_num_decs = _read_jsonl(NUMERIC_AUDIT_DIR / "numeric_audit_decisions.jsonl")
        cls.numeric_final_flags = validate_numeric_final_decision(cls.sft, cls.orig_num_decs)
        cls.target_106, cls.target_104_fams = extract_target_106_context(
            cls.sft, cls.prior_and_b23_flags + cls.numeric_final_flags
        )
        cls.screen_rows = _read_jsonl(CONTEXT_AUDIT_DIR / "screen_106.jsonl")
        cls.probe_evidence = read(CONTEXT_AUDIT_DIR / "probe_evidence.json")
        cls.decisions = _read_jsonl(CONTEXT_AUDIT_DIR / "context_audit_decisions.jsonl")

    def test_live_verify_all_and_recount_invariants(self) -> None:
        summary = verify_all(BASE)
        stats = summary["context_audit_stats"]
        self.assertEqual(stats["screened_total"], 106)
        self.assertEqual(stats["flagged"], 58)
        self.assertEqual(stats["controls"], 2)
        self.assertEqual(stats["screened_out"], 46)
        self.assertEqual(stats["decisions_by_member"], {"exclude": 46, "quarantine": 12})
        self.assertEqual(stats["decisions_by_family"], {"exclude": 46, "quarantine": 11})
        self.assertEqual(stats["distinct_blocked_families"], 57)

        rc = summary["recount"]
        # Numeric final recounts
        ne = rc["numeric_final_exclusions_only"]
        nc = rc["numeric_final_conservative"]
        self.assertEqual((ne["families"], ne["rows"], ne["excluded_families"], ne["quarantined_families"]), (270, 298, 92, 13))
        self.assertEqual(ne["eligible"], {"algo_unit": 78, "context_unit": 104})
        self.assertEqual((nc["families"], nc["rows"], nc["excluded_families"], nc["quarantined_families"]), (264, 290, 92, 19))
        self.assertEqual(nc["eligible"], {"algo_unit": 72, "context_unit": 104})

        # Context audit recounts
        ce = rc["context_exclusions_only"]
        cc = rc["context_conservative"]
        self.assertEqual(ce["eligible"], {"algo_unit": 72, "context_unit": 58})
        self.assertEqual(ce["deficits"], {"algo_unit": 28, "context_unit": 42})
        self.assertEqual(ce["excluded_families"], 138)
        self.assertEqual(ce["quarantined_families"], 19)
        self.assertFalse(ce["track_minimum_met"])

        self.assertEqual(cc["eligible"], {"algo_unit": 72, "context_unit": 47})
        self.assertEqual(cc["deficits"], {"algo_unit": 28, "context_unit": 53})
        self.assertEqual(cc["excluded_families"], 138)
        self.assertEqual(cc["quarantined_families"], 30)
        self.assertFalse(cc["track_minimum_met"])

    def test_fail_closed_missing_stale_duplicate_conflicting_and_infra_errors(self) -> None:
        # Missing decision
        with self.assertRaises(ValueError):
            validate_context_audit(self.target_106, self.screen_rows, self.probe_evidence, self.decisions[:-1])
        # Duplicate decision
        with self.assertRaises(ValueError):
            validate_context_audit(
                self.target_106, self.screen_rows, self.probe_evidence, self.decisions + [self.decisions[0]]
            )
        # Conflicting intra-family decision (fam_e1dc8e8aa3342d0b: r4_b2_0044 vs r4_b2_0123)
        conflict = copy.deepcopy(self.decisions)
        for rec in conflict:
            if rec["id"] == "r4_b2_0123":
                rec["decision"] = "exclude"
        with self.assertRaises(ValueError):
            validate_context_audit(self.target_106, self.screen_rows, self.probe_evidence, conflict)
        # Stale source_sha256 in decision and screen
        stale = copy.deepcopy(self.decisions)
        stale[0]["source_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            validate_context_audit(self.target_106, self.screen_rows, self.probe_evidence, stale)
        stale_screen = copy.deepcopy(self.screen_rows)
        stale_screen[0]["source_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            validate_context_audit(self.target_106, stale_screen, self.probe_evidence, self.decisions)
        # Infrastructure error (timeout) must fail closed
        infra_err = copy.deepcopy(self.probe_evidence)
        infra_err["probes"]["r4_b2_0013"]["probe_runs"][0]["run_status"] = "timeout"
        infra_err["probes"]["r4_b2_0013"]["probe_runs"][1]["run_status"] = "timeout"
        with self.assertRaises(ValueError):
            validate_context_audit(self.target_106, self.screen_rows, infra_err, self.decisions)
        # Control failure must fail closed
        bad_ctrl = copy.deepcopy(self.probe_evidence)
        bad_ctrl["probes"]["r4_q2_000871"]["probe_runs"][0]["run_status"] = "nonzero"
        bad_ctrl["probes"]["r4_q2_000871"]["probe_runs"][1]["run_status"] = "nonzero"
        with self.assertRaises(ValueError):
            validate_context_audit(self.target_106, self.screen_rows, bad_ctrl, self.decisions)
        # Inconsistent observed_value_runs must fail closed
        bad_val = copy.deepcopy(self.probe_evidence)
        bad_val["probes"]["r4_b1_0127"]["observed_value_runs"][1]["stdout"] = "DIFFERENT"
        with self.assertRaises(ValueError):
            validate_context_audit(self.target_106, self.screen_rows, bad_val, self.decisions)
        # Inconsistent secondary_probe_runs must fail closed
        bad_sec = copy.deepcopy(self.probe_evidence)
        bad_sec["probes"]["r4_b2_0013"]["secondary_probe_runs"] = [
            {"compile_ok": True, "run_status": "nonzero", "exit_code": 133, "stdout": ""},
            {"compile_ok": True, "run_status": "ok", "exit_code": 0, "stdout": ""},
        ]
        with self.assertRaises(ValueError):
            validate_context_audit(self.target_106, self.screen_rows, bad_sec, self.decisions)

    def test_sibling_blocking_debouncer_and_retry_families_and_no_promotion(self) -> None:
        ctx_flags, _ = validate_context_audit(
            self.target_106, self.screen_rows, self.probe_evidence, self.decisions
        )
        rc = apply_context_audit(
            self.sft,
            self.rl,
            self.repairs,
            self.prior_and_b23_flags,
            self.numeric_final_flags,
            ctx_flags,
            self.final_b23_retained,
        )
        blocked_fids = set(rc["blocked_conservative_family_ids"])
        # Both multi-member context families must be completely blocked across SFT, RL, and repairs
        debouncer_fid = "fam_65dce65c3b821037"  # r4_b2_0034 (excluded) + r4_b2_0096 (screened_out sibling)
        retry_fid = "fam_e1dc8e8aa3342d0b"      # r4_b2_0044 + r4_b2_0123 (both quarantined)
        self.assertIn(debouncer_fid, blocked_fids)
        self.assertIn(retry_fid, blocked_fids)

        filtered = filter_blocked_records(self.sft, self.rl, self.repairs, blocked_fids)
        blocked_siblings = {"r4_b2_0034", "r4_b2_0096", "r4_b2_0044", "r4_b2_0123"}
        for split_key in ("sft", "rl", "repairs"):
            remaining_ids = {r["id"] for r in filtered[split_key]}
            self.assertTrue(remaining_ids.isdisjoint(blocked_siblings))
            self.assertFalse(any(r["family_id"] in {debouncer_fid, retry_fid} for r in filtered[split_key]))

        # Zero promotion: conservative eligible counts are strictly 72 algo / 47 context
        self.assertEqual(rc["context_conservative"]["eligible"], {"algo_unit": 72, "context_unit": 47})

    def test_deterministic_replay_under_reversed_input_order(self) -> None:
        flags1, stats1 = validate_context_audit(
            self.target_106, self.screen_rows, self.probe_evidence, self.decisions
        )
        flags2, stats2 = validate_context_audit(
            list(reversed(self.target_106)),
            list(reversed(self.screen_rows)),
            self.probe_evidence,
            list(reversed(self.decisions)),
        )
        self.assertEqual(stats1, stats2)
        rc1 = apply_context_audit(
            self.sft,
            self.rl,
            self.repairs,
            self.prior_and_b23_flags,
            self.numeric_final_flags,
            flags1,
            self.final_b23_retained,
        )
        rc2 = apply_context_audit(
            list(reversed(self.sft)),
            list(reversed(self.rl)),
            list(reversed(self.repairs)),
            list(reversed(self.prior_and_b23_flags)),
            list(reversed(self.numeric_final_flags)),
            list(reversed(flags2)),
            list(reversed(self.final_b23_retained)),
        )
        self.assertEqual(rc1, rc2)


if __name__ == "__main__":
    unittest.main()
