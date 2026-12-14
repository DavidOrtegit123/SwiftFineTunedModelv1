"""Regression and negative tests for Round 4 §2 training supply decision binding,
local v3 coverage & full historical export checks, and future Batch 10 negative controls."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from data_gen.dedup import file_sha256
from data_gen.round4_batch6 import BASE
from data_gen.round4_batch9_control import SURVIVING_75_ALGO_FAMILIES_SHA256
from data_gen.round4_batch10 import GROUP_JOURNAL_PREFIX, verify_group_journals
from data_gen.round4_checkpoint9_control import SURVIVING_51_CTX_FAMILIES_SHA256
from data_gen.round4_quality import ROOT
from data_gen.round4_training_audit import AUDIT_DIR
from data_gen.round4_training_decision import (
    TRAINING_AUDIT_MANIFEST_SHA256,
    TRAINING_SUPPLY_DECISION_FILE,
    TRAINING_SUPPLY_DECISION_SHA256,
    validate_training_supply_decision,
)
from data_gen.round4_v3_feasibility import (
    MANIFEST_PATH,
    audit_full_v3_historical_exports,
    select_deterministic_v3_sample,
    verify_frozen_manifest_bindings,
)


class TestTrainingSupplyDecisionBinding(unittest.TestCase):
    def test_binds_decision_and_reproduces_both_inventory_rows(self) -> None:
        res = validate_training_supply_decision(check_overlaps=False)
        self.assertEqual(res["training_audit_manifest_sha256"], TRAINING_AUDIT_MANIFEST_SHA256)
        self.assertEqual(res["training_supply_decision_sha256"], TRAINING_SUPPLY_DECISION_SHA256)
        self.assertEqual(res["untrimmed_noop_repairs"], 24)

        # Row 1: Historical audit (132 / 134 / 0 / 233 / 45, 75/51, 6/7)
        self.assertEqual(res["audit_conservative"]["families"], 132)
        self.assertEqual(res["audit_conservative"]["rows"], 134)
        self.assertEqual(res["audit_conservative"]["excluded_families"], 233)
        self.assertEqual(res["audit_conservative"]["quarantined_families"], 45)
        self.assertEqual(res["audit_conservative"]["eligible"], {"algo_unit": 75, "context_unit": 51})
        self.assertEqual(res["audit_filtered_counts"], {"sft": 134, "rl": 134, "repairs": 0})
        self.assertEqual(res["audit_training_only"]["families"], 6)
        self.assertEqual(res["audit_training_only"]["pairs"], 7)

        # Row 2: After Astra review (130 / 131 / 0 / 235 / 45, 75/51, 4/4)
        self.assertEqual(res["after_review_conservative"]["families"], 130)
        self.assertEqual(res["after_review_conservative"]["rows"], 131)
        self.assertEqual(res["after_review_conservative"]["excluded_families"], 235)
        self.assertEqual(res["after_review_conservative"]["quarantined_families"], 45)
        self.assertEqual(res["after_review_conservative"]["eligible"], {"algo_unit": 75, "context_unit": 51})
        self.assertEqual(res["after_review_filtered_counts"], {"sft": 131, "rl": 131, "repairs": 0})
        self.assertEqual(res["after_review_training_only"]["families"], 4)
        self.assertEqual(res["after_review_training_only"]["pairs"], 4)
        self.assertEqual(
            res["after_review_training_only"]["by_track"],
            {"algo_unit": 1, "context_unit": 3},
        )
        self.assertEqual(
            res["after_review_training_only"]["ids"],
            ["r4_q2_000018", "r4_q2_000701", "r4_q2_000709", "r4_q2_000751"],
        )
        self.assertEqual(res["surviving_75_algo_families_sha256"], SURVIVING_75_ALGO_FAMILIES_SHA256)
        self.assertEqual(res["surviving_51_context_families_sha256"], SURVIVING_51_CTX_FAMILIES_SHA256)
        self.assertTrue(res["zero_sibling_leakage"])

        # Sibling r4_b2_0073 must be blocked along with r4_b2_0006 across SFT, RL, repairs
        for split in ("sft", "rl", "repairs"):
            ids = {r["id"] for r in res["filtered_after_review"][split]}
            self.assertNotIn("r4_b2_0006", ids)
            self.assertNotIn("r4_b2_0073", ids)
            self.assertNotIn("r4_b3_0019", ids)

    def test_rejects_stale_fingerprint_and_altered_decision(self) -> None:
        orig = json.loads(TRAINING_SUPPLY_DECISION_FILE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            # 1. Stale source_sha256 in changes
            bad_fp = json.loads(json.dumps(orig))
            bad_fp["changes"][0]["source_sha256"] = "0" * 64
            p1 = Path(td) / "bad_fp.json"
            p1.write_text(json.dumps(bad_fp), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_training_supply_decision(
                    decision_path=p1, verify_pinned_decision_sha=False
                )

            # 2. Altered decision (pinned SHA check rejects modified file)
            bad_dec = json.loads(json.dumps(orig))
            bad_dec["changes"][0]["decision"] = "quarantine"
            p2 = Path(td) / "bad_dec.json"
            p2.write_text(json.dumps(bad_dec), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_training_supply_decision(
                    decision_path=p2, verify_pinned_decision_sha=True
                )
            # Even with verify_pinned_decision_sha=False, conservative summary mismatch fails closed
            with self.assertRaises(ValueError):
                validate_training_supply_decision(
                    decision_path=p2, verify_pinned_decision_sha=False
                )

            # 3. Duplicate change ID
            bad_dup = json.loads(json.dumps(orig))
            bad_dup["changes"].append(dict(bad_dup["changes"][0]))
            p3 = Path(td) / "bad_dup.json"
            p3.write_text(json.dumps(bad_dup), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_training_supply_decision(
                    decision_path=p3, verify_pinned_decision_sha=False
                )

            # 4. Altered survivor hash fails closed
            bad_surv = json.loads(json.dumps(orig))
            bad_surv["surviving_algo_families_sha256"] = "f" * 64
            p4 = Path(td) / "bad_surv.json"
            p4.write_text(json.dumps(bad_surv), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_training_supply_decision(
                    decision_path=p4, verify_pinned_decision_sha=False
                )

    def test_rejects_missing_or_duplicate_audit_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Missing evidence file in audit dir
            ad1 = Path(td) / "audit_missing"
            shutil.copytree(AUDIT_DIR, ad1)
            (ad1 / "training_audit_repairs.jsonl").unlink()
            with self.assertRaises(ValueError):
                validate_training_supply_decision(
                    audit_dir=ad1, verify_pinned_audit_sha=False
                )

            # 2. Duplicate member row (even if manifest is recomputed)
            ad2 = Path(td) / "audit_dup"
            shutil.copytree(AUDIT_DIR, ad2)
            mem_p = ad2 / "training_audit_members.jsonl"
            lines = mem_p.read_text(encoding="utf-8").splitlines()
            mem_p.write_text("\n".join(lines + [lines[0]]) + "\n", encoding="utf-8")
            man = json.loads((ad2 / "sha256.json").read_text(encoding="utf-8"))
            man["training_audit_members.jsonl"] = file_sha256(mem_p)
            (ad2 / "sha256.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_training_supply_decision(
                    audit_dir=ad2, verify_pinned_audit_sha=False
                )


class TestV3CoverageAndHistoricalExportAudit(unittest.TestCase):
    def test_frozen_manifest_bindings_unchanged(self) -> None:
        info = verify_frozen_manifest_bindings(MANIFEST_PATH)
        self.assertTrue(info["rules_frozen"])
        self.assertFalse(info["families_frozen"])
        self.assertTrue(info["sealed_eval_locked"])
        self.assertEqual(len(info["bindings"]), 5)

    def test_full_historical_export_fails_closed_when_missing(self) -> None:
        res = audit_full_v3_historical_exports(ROOT / "data/synth/round3")
        self.assertEqual(res["status"], "missing_inputs")
        self.assertFalse(res["clearance_inferred"])
        self.assertEqual(
            set(res["missing_files"]),
            {"sft_train.jsonl", "sft_val.jsonl", "rl_problems.jsonl", "round3_data_report.json"},
        )

    def test_zero_hits_cannot_clear_incomplete_historical_exports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for name in ("sft_train.jsonl", "sft_val.jsonl", "rl_problems.jsonl"):
                (d / name).touch()
            (d / "round3_data_report.json").write_text(
                json.dumps({"sft_train_rows": 5367, "sft_val_rows": 237, "rl_problems_total": 1184}),
                encoding="utf-8",
            )
            for records in (None, [{"id": "r4_partial", "user": "Partial reference index"}]):
                with self.subTest(r4_records=records):
                    scan = audit_full_v3_historical_exports(d, r4_records=records)
                    self.assertEqual(scan["total_public_eval_hits"], 0)
                    self.assertEqual(scan["total_round4_hits"], 0)
                    self.assertFalse(scan["clearance_inferred"])

    def test_full_historical_export_fixture_handles_weighted_derived_and_overlaps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Clean synthetic row + 2x weighted copy + auto_context_split derived copy + public-eval hit
            clean_row = {
                "id": "v3_clean_1",
                "source": "r3_deepseek_algo_unit",
                "user": "Write a Swift function computing the weighted prefix sum of non-negative sensor ticks.",
                "assistant": "```swift\nfunc weightedSensorTicks(_ ticks: [Int]) -> [Int] { return ticks }\n```",
            }
            derived_row = {
                "id": "v3_derived_1",
                "source": "auto_context_split",
                "user": "Implement a helper struct `TelemetryWindowAggregator` using pre-existing `TickFrame`.",
                "assistant": "```swift\nstruct TelemetryWindowAggregator { func count() -> Int { 0 } }\n```",
            }
            # Public eval hit against HumanEval_48_is_palindrome
            pub_hit_row = {
                "id": "v3_pub_1",
                "source": "opc_evol_swift",
                "user": "Write a Swift function `func is_palindrome(text: String) -> Bool` to check if a string is a palindrome.",
                "assistant": "```swift\nfunc is_palindrome(text: String) -> Bool { return String(text.reversed()) == text }\n```",
            }
            # Round 4 overlap fixture
            r4_row = {
                "id": "r4_fixture_1",
                "family_id": "fam_fixture_1",
                "user": "Write a Swift function computing the weighted prefix sum of non-negative sensor ticks.",
                "assistant": "```swift\nfunc weightedSensorTicks(_ ticks: [Int]) -> [Int] { return ticks }\n```",
            }

            (d / "sft_train.jsonl").write_text(
                "\n".join(json.dumps(r) for r in [clean_row, clean_row, derived_row, pub_hit_row]) + "\n",
                encoding="utf-8",
            )
            (d / "sft_val.jsonl").write_text(json.dumps(clean_row) + "\n", encoding="utf-8")
            (d / "rl_problems.jsonl").write_text(
                json.dumps({
                    "id": "v3_rl_1",
                    "source": "r3_deepseek_algo_unit",
                    "user": "Write a Swift function computing the weighted prefix sum of non-negative sensor ticks.",
                    "context": "",
                    "tests": "assert(weightedSensorTicks([1, 2]) == [1, 2])",
                })
                + "\n",
                encoding="utf-8",
            )
            (d / "round3_data_report.json").write_text(
                json.dumps({"sft_train_rows": 4, "sft_val_rows": 1, "rl_problems_total": 1}),
                encoding="utf-8",
            )

            res = audit_full_v3_historical_exports(d, r4_records=[r4_row])
            self.assertEqual(res["status"], "checked")
            self.assertFalse(res["clearance_inferred"])
            self.assertEqual(res["splits"]["sft_train"]["weighted_duplicate_copies"], 1)
            self.assertEqual(res["splits"]["sft_train"]["derived_copy_rows"], 1)
            self.assertGreaterEqual(res["total_public_eval_hits"], 1)
            self.assertGreaterEqual(res["total_round4_hits"], 1)

    def test_deterministic_sampler_ordering_is_permutation_invariant(self) -> None:
        fams = [
            {"family_id": f"fam_{i:04d}", "track": "algo_unit", "members": [{"id": f"r3_{i}", "category": "A"}]}
            for i in range(20)
        ]
        s1 = select_deterministic_v3_sample(fams, per_track=12)["algo_unit"]
        s2 = select_deterministic_v3_sample(list(reversed(fams)), per_track=12)["algo_unit"]
        self.assertEqual([x["family_id"] for x in s1], [x["family_id"] for x in s2])
        self.assertEqual(len(s1), 12)
        self.assertEqual([x["sample_hash"] for x in s1], sorted(x["sample_hash"] for x in s1))


class TestBatch10FutureNegativeControls(unittest.TestCase):
    """Record Astra's documented Batch 10 repeat pairs and launcher journal defect as negative controls."""

    def test_recorded_batch10_to_batch9_repeat_pairs_exist_in_catalogs(self) -> None:
        b9 = json.loads((ROOT / "configs/round4_s2_batch9_operations.json").read_text(encoding="utf-8"))
        b10 = json.loads((ROOT / "configs/round4_s2_batch10_operations.json").read_text(encoding="utf-8"))
        b9_ops = [op for w in b9["waves"] for op in w["operations"]]
        b10_ops = [op for w in b10["waves"] for op in w["operations"]]
        b9_ids = {f"r4_q2_{1621 + i:06d}" for i in range(len(b9_ops))}
        b10_ids = {f"r4_q2_{1681 + i:06d}" for i in range(len(b10_ops))}
        repeat_pairs = [
            ("r4_q2_001683", "r4_q2_001623"),
            ("r4_q2_001684", "r4_q2_001624"),
            ("r4_q2_001686", "r4_q2_001626"),
            ("r4_q2_001689", "r4_q2_001629"),
            ("r4_q2_001690", "r4_q2_001630"),
            ("r4_q2_001691", "r4_q2_001631"),
            ("r4_q2_001692", "r4_q2_001632"),
            ("r4_q2_001693", "r4_q2_001633"),
            ("r4_q2_001694", "r4_q2_001634"),
            ("r4_q2_001695", "r4_q2_001635"),
            ("r4_q2_001696", "r4_q2_001636"),
            ("r4_q2_001697", "r4_q2_001637"),
            ("r4_q2_001699", "r4_q2_001663"),
            ("r4_q2_001700", "r4_q2_001628"),
            ("r4_q2_001706", "r4_q2_001622"),
        ]
        self.assertEqual(len(repeat_pairs), 15)
        for proposed_id, prior_id in repeat_pairs:
            self.assertIn(proposed_id, b10_ids)
            self.assertIn(prior_id, b9_ids)

    def test_documents_batch10_journal_cross_group_reorder_defect(self) -> None:
        """Negative control documenting the known dormant launcher bug: verify_group_journals
        currently accepts 8 reversed state rows across 2 valid 4-root journals instead of
        validating each contiguous 4-row slice against its own group."""
        qids = [f"r4_q2_{1681 + i:06d}" for i in range(8)]
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            (sd / f"{GROUP_JOURNAL_PREFIX}r4_q2_001681.json").write_text(json.dumps(qids[0:4]), encoding="utf-8")
            (sd / f"{GROUP_JOURNAL_PREFIX}r4_q2_001685.json").write_text(json.dumps(qids[4:8]), encoding="utf-8")
            reversed_attempts = [{"seed_id": s} for s in reversed(qids)]
            # Dormant launcher currently accepts this; when Batch 10 is revisited, this must raise ValueError.
            groups = verify_group_journals(sd, qids, reversed_attempts)
            self.assertEqual(len(groups), 2)


if __name__ == "__main__":
    unittest.main()
