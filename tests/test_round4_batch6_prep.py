"""Offline tests for Checkpoint 5 audit decision layer and Batch 6 catalog prep."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from data_gen import round4_batch5 as b5
from data_gen import round4_batch6_prep as b6
from data_gen.round4_lineage import _read_jsonl


def _synthetic_row(rid: str, family_id: str, *, eligible: bool = True, track: str = "algo_unit") -> dict:
    return {
        "id": rid,
        "root_id": f"root_{family_id}",
        "root_fingerprint": family_id.replace("fam_", "") + "0" * 48,
        "family_id": family_id,
        "track": track,
        "category": "Graphs, Intervals & Scheduling Boundaries",
        "user": f"Unique prompt for {rid} in {family_id}",
        "context": "NONE",
        "assistant": f"func solve_{rid}(_ x: Int) -> Int {{ return x }}",
        "tests": f"assert(solve_{rid}(1) == 1)",
        "repaired": False,
        "train_only": not eligible,
        "independently_verified": eligible,
        "independent_status": "indep_pass" if eligible else "indep_fail",
        "independent_verifier": "deepseek-flash",
    }


def _make_checkpoint5_fixture(tmp_dir: Path) -> Path:
    """Create an isolated Checkpoint 5 working directory from the immutable snapshot."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    snap5 = b6.BASE / "checkpoint5_partial_snapshot"
    manifest = json.loads((snap5 / "sha256.json").read_text(encoding="utf-8"))
    for subdir in (
        "checkpoint2_snapshot",
        "checkpoint3_snapshot",
        "checkpoint4_snapshot",
        "checkpoint4_review",
        "checkpoint5_partial_snapshot",
        "checkpoint5_audit",
    ):
        src = b6.BASE / subdir
        if src.exists():
            (tmp_dir / subdir).symlink_to(src)
    for name in manifest:
        shutil.copy2(snap5 / name, tmp_dir / name)
    return tmp_dir


class TestAuditDecisionsAndBatch6Prep(unittest.TestCase):
    def test_source_tampering_and_stale_evidence_fail_closed(self):
        r1 = _synthetic_row("r_exc", "fam_1111111111111111")
        r2 = _synthetic_row("r_ret", "fam_2222222222222222")
        rows = [r1, r2]
        ev = {
            "records": [
                {
                    "id": "r_exc",
                    "family_id": r1["family_id"],
                    "source_sha256": b5.fingerprint(r1),
                    "classification": "confirmed_failure",
                    "reproducible": True,
                    "run1_status": "run_nonzero",
                    "run2_status": "run_nonzero",
                },
                {
                    "id": "r_ret",
                    "family_id": r2["family_id"],
                    "source_sha256": b5.fingerprint(r2),
                    "classification": "ambiguous_contract",
                    "reproducible": True,
                    "run1_status": "run_nonzero",
                    "run2_status": "run_nonzero",
                },
            ]
        }
        decisions = [
            {
                "id": "r_exc",
                "family_id": r1["family_id"],
                "source_sha256": b5.fingerprint(r1),
                "audit_classification": "confirmed_failure",
                "decision": "exclude",
                "probe_disposition": "reproducible_contract_failure",
                "reason": "Confirmed failure",
            },
            {
                "id": "r_ret",
                "family_id": r2["family_id"],
                "source_sha256": b5.fingerprint(r2),
                "audit_classification": "ambiguous_contract",
                "decision": "retain",
                "probe_disposition": "out_of_scope_precondition",
                "reason": "Out of scope precondition",
            },
        ]
        actionable, retained = b6.validate_audit_decisions(rows, ev, decisions)
        self.assertEqual(len(actionable), 1)
        self.assertEqual(actionable[0]["id"], "r_exc")
        self.assertEqual(len(retained), 1)
        self.assertEqual(retained[0]["id"], "r_ret")

        # Source tampering on screened row must fail closed.
        tampered_rows = copy.deepcopy(rows)
        tampered_rows[0]["user"] += " modified"
        with self.assertRaisesRegex(ValueError, "Stale or tampered"):
            b6.validate_audit_decisions(tampered_rows, ev, decisions)

        # Missing required decision fails.
        with self.assertRaisesRegex(ValueError, "Missing audit decisions"):
            b6.validate_audit_decisions(rows, ev, decisions[:1])

        # Duplicate decision fails.
        with self.assertRaisesRegex(ValueError, "duplicate decision"):
            b6.validate_audit_decisions(rows, ev, decisions + [decisions[0]])

        # Retain decision cannot be disguised as passing probe.
        bad_retain = copy.deepcopy(decisions)
        bad_retain[1]["probe_disposition"] = "reproducible_pass"
        with self.assertRaisesRegex(ValueError, "out_of_scope_precondition"):
            b6.validate_audit_decisions(rows, ev, bad_retain)

        # Retain decision fails if source lost independent verification.
        unverified_rows = copy.deepcopy(rows)
        unverified_rows[1]["independently_verified"] = False
        unverified_ev = copy.deepcopy(ev)
        unverified_ev["records"][1]["source_sha256"] = b5.fingerprint(unverified_rows[1])
        unverified_dec = copy.deepcopy(decisions)
        unverified_dec[1]["source_sha256"] = b5.fingerprint(unverified_rows[1])
        with self.assertRaisesRegex(ValueError, "independent verification"):
            b6.validate_audit_decisions(unverified_rows, unverified_ev, unverified_dec)

    def test_whole_family_blocking_across_siblings(self):
        # Two members sharing one family_id: excluding/quarantining one blocks the entire family.
        sib_a = _synthetic_row("r_sib_a", "fam_aaaaaaaaaaaaaaaa")
        sib_b = _synthetic_row("r_sib_b", "fam_aaaaaaaaaaaaaaaa")
        keep = _synthetic_row("r_keep", "fam_bbbbbbbbbbbbbbbb")
        rows = [sib_a, sib_b, keep]
        ev = {
            "records": [
                {
                    "id": "r_sib_a",
                    "family_id": "fam_aaaaaaaaaaaaaaaa",
                    "source_sha256": b5.fingerprint(sib_a),
                    "classification": "confirmed_failure",
                    "reproducible": True,
                    "run1_status": "run_nonzero",
                    "run2_status": "run_nonzero",
                }
            ]
        }
        for decision in ("exclude", "quarantine"):
            dec = [
                {
                    "id": "r_sib_a",
                    "family_id": "fam_aaaaaaaaaaaaaaaa",
                    "source_sha256": b5.fingerprint(sib_a),
                    "audit_classification": "confirmed_failure",
                    "decision": decision,
                    "probe_disposition": "reproducible_contract_failure",
                    "reason": "Whole-family test",
                }
            ]
            result = b6.apply_audit_decisions(rows, [], [], ev, dec)
            self.assertEqual(result["historical_batch5"]["families"], 2)
            self.assertEqual(result["historical_batch5"]["rows"], 3)
            self.assertEqual(result["reviewed_after_audit"]["families"], 1)
            self.assertEqual(result["reviewed_after_audit"]["rows"], 1)
            self.assertEqual(result["reviewed_after_audit"]["eligible"]["algo_unit"], 1)

    def test_catalog_banned_patterns_and_duplicate_checks(self):
        entries = b6.validate_batch6_catalog(b6.BATCH6_OPERATIONS)
        self.assertEqual(len(entries), 120)

        raw = json.loads(b6.BATCH6_OPERATIONS.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp) / "bad_catalog.json"

            # Banned ASCII/parent pattern rejected.
            bad_ascii = copy.deepcopy(raw)
            bad_ascii["waves"][0]["operations"][0]["input_structure"] = "ASCII string of length 10"
            tmp_path.write_text(json.dumps(bad_ascii), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Banned text/parent"):
                b6.validate_batch6_catalog(tmp_path)

            bad_parent = copy.deepcopy(raw)
            bad_parent["waves"][0]["operations"][0]["operation"] = "compute tree depth from parent array"
            tmp_path.write_text(json.dumps(bad_parent), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Banned text/parent"):
                b6.validate_batch6_catalog(tmp_path)

            # Duplicate operation inside catalog rejected.
            bad_dup = copy.deepcopy(raw)
            bad_dup["waves"][1]["operations"][0]["operation"] = bad_dup["waves"][0]["operations"][0]["operation"]
            tmp_path.write_text(json.dumps(bad_dup), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate operation"):
                b6.validate_batch6_catalog(tmp_path)

    def test_historical_95_104_vs_reviewed_92_104_and_local_integrity(self):
        if not (b6.BASE / "checkpoint5_partial_snapshot/sha256.json").exists():
            self.skipTest("Local checkpoint 5 snapshot required")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_base = _make_checkpoint5_fixture(Path(tmp))
            recount = b6.recount_checkpoint5_audit(tmp_base, check_overlaps=True)
            self.assertEqual(recount["verified_snapshot_files"], 29)
            self.assertEqual(recount["public_and_v3_hits"], 0)
            self.assertEqual(recount["historical_batch5"]["families"], 342)
            self.assertEqual(recount["historical_batch5"]["rows"], 370)
            self.assertEqual(recount["historical_batch5"]["eligible"], {"algo_unit": 95, "context_unit": 104})
            self.assertEqual(recount["confirmed_exclusions_only"]["families"], 340)
            self.assertEqual(recount["confirmed_exclusions_only"]["rows"], 368)
            self.assertEqual(recount["confirmed_exclusions_only"]["eligible"], {"algo_unit": 93, "context_unit": 104})
            self.assertEqual(recount["reviewed_after_audit"]["families"], 339)
            self.assertEqual(recount["reviewed_after_audit"]["rows"], 367)
            self.assertEqual(recount["reviewed_after_audit"]["excluded_families"], 15)
            self.assertEqual(recount["reviewed_after_audit"]["quarantined_families"], 9)
            self.assertEqual(recount["reviewed_after_audit"]["eligible"], {"algo_unit": 92, "context_unit": 104})
            self.assertEqual(recount["reviewed_after_audit"]["deficits"], {"algo_unit": 8, "context_unit": 0})
            self.assertFalse(recount["reviewed_after_audit"]["track_minimum_met"])
            self.assertEqual([r["id"] for r in recount["retained_decisions"]], ["r4_q2_001114"])

            # Historical Batch 5 launcher still reports 95/104 and paused duplicate_limit.
            b5_report, awaiting, wave, _ = b5.inspect(tmp_base)
            self.assertEqual(b5_report["attempted"], 24)
            self.assertEqual(b5_report["remaining"], 48)
            self.assertEqual(b5_report["next_wave"], 0)
            self.assertEqual(b5_report["stop_reason"], "duplicate_limit")
            self.assertEqual(b5_report["reviewed_inventory"]["eligible"], {"algo_unit": 95, "context_unit": 104})
            self.assertEqual(b5_report["cumulative_usd"], 1.984510664)
            self.assertEqual(b5_report["ceiling_usd"], 2.032295132)
            self.assertEqual(awaiting, {})
            self.assertEqual(wave, [])

    def test_dry_run_deterministic_order_and_retired_collision_rejection(self):
        prefix = b6.BASE / "checkpoint5_partial_snapshot" / b5.BATCH5_QUEUE
        pilot = b6.BASE / "checkpoint5_partial_snapshot/r4_pilot_roots_v1.json"
        if not prefix.exists():
            self.skipTest("Local checkpoint 5 snapshot required")

        existing1, new1 = b6.build_batch6_dry_run_items(prefix, pilot, b6.BATCH6_OPERATIONS)
        existing2, new2 = b6.build_batch6_dry_run_items(prefix, pilot, b6.BATCH6_OPERATIONS)
        self.assertEqual(new1, new2)
        self.assertEqual(len(existing1), 1320)
        self.assertEqual(len(new1), 120)
        self.assertEqual(new1[0].seed_id, "r4_q2_001321")
        self.assertEqual(new1[-1].seed_id, "r4_q2_001440")
        self.assertTrue(all(i.batch_id == 6 and i.model == "deepseek-flash" and i.track == "algo_unit" for i in new1))

        # Injecting a retired Batch 4 operation, an untouched Batch 5 operation, or a pilot topic must fail closed.
        retired_b4_op = next(
            i.operation for i in existing1[1222:1248] if not b6.BANNED_TEXT_RE.search(i.operation)
        )
        untouched_b5_op = next(
            i.operation for i in existing1[1272:1320] if not b6.BANNED_TEXT_RE.search(i.operation)
        )
        _, _, pilot_topics = b6.load_pilot_excluded_roots(pilot)
        pilot_op = next(t for t in pilot_topics if not b6.BANNED_TEXT_RE.search(t))
        raw = json.loads(b6.BATCH6_OPERATIONS.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp) / "colliding_catalog.json"
            for colliding_op, pattern in (
                (retired_b4_op, "collides with historical queue"),
                (untouched_b5_op, "collides with historical queue"),
                (pilot_op, "collides with pilot root"),
            ):
                mod = copy.deepcopy(raw)
                mod["waves"][0]["operations"][0]["operation"] = colliding_op
                tmp_path.write_text(json.dumps(mod), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, pattern):
                    b6.build_batch6_dry_run_items(prefix, pilot, tmp_path)

        with tempfile.TemporaryDirectory() as tmp_base_dir:
            tmp_base = _make_checkpoint5_fixture(Path(tmp_base_dir))
            dry = b6.dry_run_batch6_queue(tmp_base, b6.BATCH6_OPERATIONS)
        self.assertEqual(dry["prefix_rows"], 1320)
        self.assertEqual(dry["new_rows"], 120)
        self.assertEqual(dry["total_dry_run_rows"], 1440)
        self.assertEqual(dry["seed_id_range"], ["r4_q2_001321", "r4_q2_001440"])
        self.assertTrue(dry["novelty"]["clean"])
        self.assertEqual(dry["novelty"]["heldout_eval_hits"], [])
        self.assertEqual(dry["novelty"]["near_historical_matches"], [])
        self.assertEqual(dry["novelty"]["near_internal_matches"], [])
        self.assertEqual(dry["novelty"]["v3_entries_checked"], 1588)
        self.assertEqual(dry["novelty"]["r4_entries_checked"], 391)
        self.assertEqual(dry["novelty"]["v3_prompt_hits"], [])
        self.assertEqual(dry["novelty"]["r4_prompt_hits"], [])
        self.assertEqual(
            dry["reference_original_catalog_sha256"],
            "8db510c7f715237d7c7ed6013a1f26228963ad4d364b761238364f279090155c",
        )
        self.assertEqual(
            dry["reference_reviewed_catalog_sha256"],
            "fc41095a5303d378e9cfd0d346821bc5bc5ffa9272fff13ffd26d5a137208fe6",
        )
        self.assertEqual(
            dry["preserved_reviewed_catalog_sha256"],
            "fc41095a5303d378e9cfd0d346821bc5bc5ffa9272fff13ffd26d5a137208fe6",
        )

    def test_prompt_index_screen_catches_known_original_hits_and_blocks_unresolved(self):
        prefix = b6.BASE / "checkpoint5_partial_snapshot" / b5.BATCH5_QUEUE
        pilot = b6.BASE / "checkpoint5_partial_snapshot/r4_pilot_roots_v1.json"
        if not prefix.exists():
            self.skipTest("Local checkpoint 5 snapshot required")

        # Original 8db510c7... descriptions that triggered v3 (r3_algo_0617) and Round 4 (r4_b3_0109).
        orig_001373 = (
            "return lexicographically smallest valid topological execution order of tasks "
            "or empty array if cyclic"
        )
        orig_001398 = (
            "return length of longest contiguous subarray whose maximum minus minimum "
            "is at most bound limit"
        )

        raw = json.loads(b6.BATCH6_OPERATIONS.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_base = _make_checkpoint5_fixture(Path(tmp) / "base")
            (Path(tmp) / "base").mkdir(exist_ok=True)
            tmp_path = Path(tmp) / "orig_hits_catalog.json"
            mod = copy.deepcopy(raw)
            # Wave 5 slot 5 = 001373 (index 4, 4); Wave 7 slot 6 = 001398 (index 6, 5).
            mod["waves"][4]["operations"][4]["operation"] = orig_001373
            mod["waves"][6]["operations"][5]["operation"] = orig_001398
            tmp_path.write_text(json.dumps(mod), encoding="utf-8")

            _, new_items = b6.build_batch6_dry_run_items(prefix, pilot, tmp_path)
            screen = b6.screen_operations_against_prompt_indexes(new_items, base=tmp_base)
            self.assertFalse(screen["clean"])
            self.assertEqual(screen["v3_entries_checked"], 1588)
            self.assertEqual(screen["r4_entries_checked"], 391)
            self.assertEqual([h["seed_id"] for h in screen["v3_prompt_hits"]], ["r4_q2_001373"])
            self.assertIn("r3_algo_0617", screen["v3_prompt_hits"][0]["reason"])
            self.assertEqual([h["seed_id"] for h in screen["r4_prompt_hits"]], ["r4_q2_001398"])
            self.assertIn("r4_b3_0109", screen["r4_prompt_hits"][0]["reason"])

            # Default dry_run_batch6_queue must fail closed on unresolved prompt hits.
            with self.assertRaisesRegex(ValueError, "Unresolved v3/Round 4 prompt overlap hits"):
                b6.dry_run_batch6_queue(tmp_base, tmp_path)

    def test_clarified_slots_have_no_unused_parameters_or_ambiguous_format(self):
        entries = b6.validate_batch6_catalog(b6.BATCH6_OPERATIONS)
        by_suf = {f"{1321 + i:06d}": e for i, e in enumerate(entries)}
        # 001329: explicit slice length m and [bestStartIndex, bestSum] format
        self.assertIn("sample count m", by_suf["001329"]["input_structure"])
        self.assertIn("[bestStartIndex, bestSum]", by_suf["001329"]["operation"])
        # 001353: unused target parameter removed
        self.assertNotIn("target", by_suf["001353"]["input_structure"].casefold())
        # 001392: unused shift amount r removed
        self.assertNotIn("shift amount", by_suf["001392"]["input_structure"].casefold())
        # 001407: explicit ordered vertex sequence (path order, not sorted membership)
        self.assertIn("ordered vertex sequence", by_suf["001407"]["operation"])
        self.assertNotIn("sorted vertex indices", by_suf["001407"]["operation"])
        # 001346: direct isolated DAG vertices wording
        self.assertIn("isolated vertices", by_suf["001346"]["operation"])
        self.assertIn("indegree zero and outdegree zero", by_suf["001346"]["operation"])
        # 001352: direct cycle count including fixed points
        self.assertIn("disjoint cycles", by_suf["001352"]["operation"])
        self.assertIn("fixed points", by_suf["001352"]["operation"])
        # 001373: general directed prerequisite graph, unit tasks, empty case and cycle handling
        self.assertIn("directed prerequisite graph", by_suf["001373"]["input_structure"])
        self.assertNotIn("acyclic", by_suf["001373"]["input_structure"].casefold())
        self.assertIn("unit-duration tasks", by_suf["001373"]["operation"])
        self.assertIn("when n is zero", by_suf["001373"]["operation"])
        self.assertIn("cycle", by_suf["001373"]["operation"])
        # 001422: compare element values, return indices
        self.assertIn("element value", by_suf["001422"]["operation"])


if __name__ == "__main__":
    unittest.main()
