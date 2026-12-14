"""Regression and negative tests for Round 4 §2 Checkpoint 9 control, Batch 10 safeguards,
local method-signature screening, ownership/access-level gate checks, and 36-op catalog."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from data_gen.dedup import file_sha256
from data_gen.deepseek_client import estimate_cost_usd
from data_gen.round4_batch6 import BASE
from data_gen.round4_batch9 import PINNED_PROMPT_VERSIONS
from data_gen.round4_batch10 import (
    BUDGET_FILE,
    CALL_LOG_FILE,
    GROUP_JOURNAL_PREFIX,
    MARKER_FILE,
    MAX_DISPATCH_GROUP,
    RL_FILE,
    SFT_FILE,
    STATE_FILE,
    compute_dispatch_and_stop,
    generate,
    reconcile_inflight_group,
    verify_group_journals,
)
from data_gen.round4_batch10_gate import check_sft_record_v2
from data_gen.round4_batch10_prep import (
    BATCH10_OPERATIONS,
    screen_batch10_catalog,
    verify_001622_positive_control,
)
from data_gen.round4_checkpoint9_control import (
    BATCH9_DECISION_FILE,
    PENDING_85_FAMILIES_SHA256,
    PENDING_108_MEMBERS_SHA256,
    SURVIVING_51_CTX_FAMILIES_SHA256,
    validate_checkpoint9_decision_overlay,
    verify_checkpoint9_snapshot,
)
from data_gen.round4_lineage import _read_jsonl
from data_gen.round4_quality import ROOT
from data_gen.round4_training_audit import validate_training_audit


class _DummyItem:
    def __init__(self, seed_id: str, idx: int) -> None:
        self.seed_id = seed_id
        self.batch_id = 10
        self.track = "context_unit"
        self.category = "Unicode, String.Index & Parsing"
        self.model = "deepseek-flash"
        self.root_id = f"root_{idx:04d}"
        self.family_id = f"fam_{idx:04d}"
        self.root_fingerprint = f"fp_{idx:04d}"


class TestCheckpoint9ControlAndOverlay(unittest.TestCase):
    def test_pinned_quality_gate_v1_bytes_unchanged(self) -> None:
        actual = file_sha256(ROOT / "data_gen/round4_quality_gate.py")
        self.assertEqual(actual, PINNED_PROMPT_VERSIONS["quality_gate_module_sha256"])

    def test_checkpoint9_control_reproduces_75_52_and_75_51(self) -> None:
        ov = validate_checkpoint9_decision_overlay(check_overlaps=False)
        self.assertEqual(ov["pre_override_conservative"]["eligible"], {"algo_unit": 75, "context_unit": 52})
        self.assertEqual(ov["conservative"]["eligible"], {"algo_unit": 75, "context_unit": 51})
        self.assertEqual(ov["conservative"]["deficits"], {"algo_unit": 25, "context_unit": 49})
        self.assertEqual(ov["conservative"]["families"], 214)
        self.assertEqual(ov["conservative"]["rows"], 238)
        self.assertEqual(ov["conservative"]["excluded_families"], 161)
        self.assertEqual(ov["conservative"]["quarantined_families"], 35)
        self.assertEqual(ov["surviving_51_context_families_sha256"], SURVIVING_51_CTX_FAMILIES_SHA256)
        self.assertEqual(ov["pending_training_only"]["families"], 85)
        self.assertEqual(ov["pending_training_only"]["members"], 108)
        self.assertEqual(ov["pending_training_only"]["repair_links"], 31)
        self.assertEqual(ov["pending_training_only"]["family_ids_sha256"], PENDING_85_FAMILIES_SHA256)
        self.assertEqual(ov["pending_training_only"]["member_ids_sha256"], PENDING_108_MEMBERS_SHA256)

    def test_rejects_missing_journal_or_inflight_marker_in_checkpoint9(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work9 = Path(td) / "batch9"
            shutil.copytree(BASE / "batch9", work9)
            (work9 / "r4_batch9_group_r4_q2_001629.json").unlink()
            with self.assertRaises(ValueError):
                verify_checkpoint9_snapshot(base=BASE, stage_dir=work9)

        with tempfile.TemporaryDirectory() as td:
            work9 = Path(td) / "batch9"
            shutil.copytree(BASE / "batch9", work9)
            (work9 / "r4_batch9_inflight.json").write_text('["r4_q2_001633"]', encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_checkpoint9_snapshot(base=BASE, stage_dir=work9)

    def test_rejects_stale_duplicate_or_conflicting_decision_overlay(self) -> None:
        orig = json.loads(BATCH9_DECISION_FILE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            # 1. Stale source_sha256
            bad1 = json.loads(json.dumps(orig))
            bad1["changes"][0]["source_sha256"] = "0" * 64
            p1 = Path(td) / "bad1.json"
            p1.write_text(json.dumps(bad1), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_checkpoint9_decision_overlay(
                    decision_path=p1, verify_pinned_decision_sha=False
                )

            # 2. Duplicate ID
            bad2 = json.loads(json.dumps(orig))
            bad2["changes"].append(dict(bad2["changes"][0]))
            p2 = Path(td) / "bad2.json"
            p2.write_text(json.dumps(bad2), encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_checkpoint9_decision_overlay(
                    decision_path=p2, verify_pinned_decision_sha=False
                )


class TestBatch10SafeguardsAndScreening(unittest.TestCase):
    def test_rejects_group_over_four_at_planning(self) -> None:
        for bad_size in (0, 5, 12):
            with self.assertRaises(ValueError):
                compute_dispatch_and_stop(
                    spent=2.106333146,
                    attempted=0,
                    duplicates=0,
                    net_new_ctx=0,
                    net_new_non_generics=0,
                    distinct_non_generic_categories=0,
                    active_wave_pending_count=12,
                    remaining_dispatchable_count=36,
                    awaiting_prior_wave=False,
                    awaiting_any=False,
                    group_size=bad_size,
                )
        n, stop_r, term = compute_dispatch_and_stop(
            spent=2.106333146,
            attempted=0,
            duplicates=0,
            net_new_ctx=0,
            net_new_non_generics=0,
            distinct_non_generic_categories=0,
            active_wave_pending_count=12,
            remaining_dispatchable_count=36,
            awaiting_prior_wave=False,
            awaiting_any=False,
            group_size=MAX_DISPATCH_GROUP,
        )
        self.assertEqual((n, stop_r, term), (4, None, None))

    def test_rejects_group_over_four_at_dispatch_before_client_access(self) -> None:
        called = {"client": False}

        def bomb_client(**kwargs):
            called["client"] = True
            raise AssertionError("Client must never be constructed for group > 4")

        with tempfile.TemporaryDirectory() as td:
            group = [_DummyItem(f"r4_q2_00168{i}", i) for i in range(1, 6)]
            with self.assertRaises(ValueError):
                generate(
                    BASE,
                    Path(td),
                    group,
                    [],
                    prior_ledger={"usd_spent_exact": 2.106333146, "calls": 100, "cache_hit_tokens": 0, "cache_miss_tokens": 0, "completion_tokens": 0},
                    prior_call_offset=0,
                    client_factory=bomb_client,
                )
        self.assertFalse(called["client"])

    def test_group_journal_coverage_allows_in_group_reorder_and_rejects_gaps_or_overlaps(self) -> None:
        qids = [f"r4_q2_{1681 + i:06d}" for i in range(12)]
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            (sd / f"{GROUP_JOURNAL_PREFIX}r4_q2_001681.json").write_text(json.dumps(qids[0:4]), encoding="utf-8")
            (sd / f"{GROUP_JOURNAL_PREFIX}r4_q2_001685.json").write_text(json.dumps(qids[4:8]), encoding="utf-8")
            # Out-of-order completion WITHIN each group is valid
            attempts = [{"seed_id": s} for s in [qids[3], qids[1], qids[0], qids[2], qids[7], qids[4], qids[6], qids[5]]]
            groups = verify_group_journals(sd, qids, attempts)
            self.assertEqual(len(groups), 2)

            # Missing journal fails closed
            (sd / f"{GROUP_JOURNAL_PREFIX}r4_q2_001685.json").unlink()
            with self.assertRaises(ValueError):
                verify_group_journals(sd, qids, attempts)

            # Overlapping journal fails closed
            (sd / f"{GROUP_JOURNAL_PREFIX}r4_q2_001685.json").write_text(
                json.dumps([qids[4], qids[3], qids[5], qids[6]]), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                verify_group_journals(sd, qids, attempts)

            # Group > 4 fails closed
            (sd / f"{GROUP_JOURNAL_PREFIX}r4_q2_001685.json").write_text(
                json.dumps(qids[4:9]), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                verify_group_journals(sd, qids, attempts + [{"seed_id": qids[8]}])

    def test_reconcile_inflight_group_fails_closed_on_uncertain_charge_or_missing_row(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            gids = ["r4_q2_001681", "r4_q2_001682"]
            (sd / MARKER_FILE).write_text(json.dumps(gids), encoding="utf-8")
            prior_ledger = {
                "calls": 10,
                "usd_spent_exact": 2.106333146,
                "cache_hit_tokens": 1000,
                "cache_miss_tokens": 500,
                "completion_tokens": 200,
            }
            c1 = estimate_cost_usd("deepseek-flash", 100, 200, 50, is_off_peak=True)
            c2 = estimate_cost_usd("deepseek-flash", 100, 200, 50, is_off_peak=True)
            (sd / STATE_FILE).write_text(
                "\n".join(
                    json.dumps({
                        "seed_id": sid,
                        "root_id": f"root_{idx}",
                        "family_id": f"fam_{idx}",
                        "root_fingerprint": f"fp_{idx}",
                        "track": "context_unit",
                        "category": "Unicode, String.Index & Parsing",
                        "batch_id": 10,
                        "model": "deepseek-flash",
                        "status": "quality_gate_rejected",
                        "repaired": False,
                    })
                    for idx, sid in enumerate(gids, 1)
                )
                + "\n",
                encoding="utf-8",
            )
            (sd / SFT_FILE).write_text("", encoding="utf-8")
            (sd / RL_FILE).write_text("", encoding="utf-8")
            (sd / BUDGET_FILE).write_text(
                json.dumps({
                    "calls": 12,
                    "usd_spent_exact": prior_ledger["usd_spent_exact"] + c1 + c2,
                    "cache_hit_tokens": 1200,
                    "cache_miss_tokens": 900,
                    "completion_tokens": 300,
                }),
                encoding="utf-8",
            )
            # 1. Clean reconciliation passes while marker is active
            calls = [
                {
                    "status": "ok",
                    "attempt": 1,
                    "seed_id": sid,
                    "root_id": f"root_{idx}",
                    "model": "deepseek-flash",
                    "role": "gen",
                    "is_off_peak": True,
                    "cache_hit_tokens": 100,
                    "cache_miss_tokens": 200,
                    "completion_tokens": 50,
                    "cost_usd": round(c1, 8),
                }
                for idx, sid in enumerate(gids, 1)
            ]
            (sd / CALL_LOG_FILE).write_text("\n".join(json.dumps(c) for c in calls) + "\n", encoding="utf-8")
            reconcile_inflight_group(
                stage_dir=sd, group_ids=gids, prior_ledger=prior_ledger, prior_call_offset=0
            )
            self.assertTrue((sd / MARKER_FILE).exists())

            # 2. Uncertain charge fails closed and marker remains
            calls[1]["charge_uncertain"] = True
            (sd / CALL_LOG_FILE).write_text("\n".join(json.dumps(c) for c in calls) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                reconcile_inflight_group(
                    stage_dir=sd, group_ids=gids, prior_ledger=prior_ledger, prior_call_offset=0
                )
            self.assertTrue((sd / MARKER_FILE).exists())

    def test_positive_controls_001622_001624_001626(self) -> None:
        # 001622 local method-signature screen
        pc = verify_001622_positive_control()
        self.assertFalse(pc["raw_hit"])
        self.assertTrue(pc["expanded_hit"])
        self.assertEqual(pc["expanded_reason"], "identifier_match:increment")

        # 001624 / 001626 / 001625 / 001631 in Batch 10 additive gate
        b9_rows = {r["id"]: r for r in _read_jsonl(BASE / "checkpoint9_snapshot/r4_batch9_sft.jsonl")}
        r1624 = check_sft_record_v2(b9_rows["r4_q2_001624"])
        self.assertEqual(r1624.status, "review")
        self.assertIn("contradictory_declaration_ownership", [f.rule for f in r1624.findings])

        r1626 = check_sft_record_v2(b9_rows["r4_q2_001626"])
        self.assertEqual(r1626.status, "review")
        self.assertIn("access_level_contradiction", [f.rule for f in r1626.findings])

        self.assertEqual(check_sft_record_v2(b9_rows["r4_q2_001625"]).status, "pass")
        self.assertEqual(check_sft_record_v2(b9_rows["r4_q2_001631"]).status, "pass")

    def test_batch10_36_operation_catalog_screens_clean(self) -> None:
        res = screen_batch10_catalog(catalog_path=BATCH10_OPERATIONS)
        self.assertTrue(res["clean"], msg=json.dumps(res, indent=2))
        self.assertEqual(res["total_items"], 36)
        self.assertEqual(res["id_range"], "r4_q2_001681..r4_q2_001716")
        self.assertEqual(res["prefix_rows"], 1680)
        self.assertEqual(res["generics_count"], 6)
        self.assertEqual(res["non_generics_count"], 30)
        self.assertEqual(res["oversized_count"], 0)
        self.assertEqual(res["public_hits"], [])
        self.assertEqual(res["v3_hits"], [])
        self.assertEqual(res["r4_438_hits"], [])
        self.assertEqual(res["type_name_collisions"], [])

    def test_validate_training_audit_layer(self) -> None:
        res = validate_training_audit()
        self.assertEqual(res["verified_files"], 5)
        self.assertEqual(res["docker_probes_verified"], 33)
        self.assertEqual(res["post_audit_conservative"]["eligible"], {"algo_unit": 75, "context_unit": 51})
        self.assertEqual(res["post_audit_conservative"]["families"], 132)
        self.assertEqual(res["post_audit_conservative"]["rows"], 134)
        self.assertEqual(res["post_audit_conservative"]["excluded_families"], 233)
        self.assertEqual(res["post_audit_conservative"]["quarantined_families"], 45)
        self.assertEqual(res["post_audit_filtered_counts"], {"sft": 134, "rl": 134, "repairs": 0})


if __name__ == "__main__":
    unittest.main()
