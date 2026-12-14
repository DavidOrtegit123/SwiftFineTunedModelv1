"""Comprehensive offline regression tests for Round 4 §2 v3 feasibility decision binding
and read-only historical v3 exposure/coverage auditing.

Strictly $0 offline; all stand-in historical export fixtures live exclusively in
`tempfile.TemporaryDirectory()` and never touch production data directories.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from typing import Any

from data_gen.dedup import file_sha256
from data_gen.round4_batch5 import fingerprint
from data_gen.round4_checkpoint9_control import SURVIVING_51_CTX_FAMILIES_SHA256
from data_gen.round4_quality import ROOT
from data_gen.round4_split import DEFAULT_PUBLIC_EVAL_FILES, cluster_candidate_families
from data_gen.round4_training_decision import (
    TRAINING_SUPPLY_DECISION_SHA256,
    validate_training_supply_decision,
)
from data_gen.round4_v3_decision import (
    SURVIVING_74_ALGO_FAMILIES_SHA256,
    V3_FEASIBILITY_DECISION_FILE,
    V3_FEASIBILITY_DECISION_SHA256,
    V3_FEASIBILITY_DIR,
    V3_FEASIBILITY_MANIFEST_SHA256,
    apply_and_verify_v3_decision,
    validate_v3_feasibility_decision,
)
from data_gen.round4_v3_exposure_audit import (
    DEFAULT_HISTORICAL_EXPORT_DIR,
    EXPECTED_HISTORICAL_V3_COUNTS,
    audit_historical_v3_exposure,
)
from data_gen.round4_v3_feasibility import V3_RL_PATH, V3_SFT_PATH
from data_gen.round4_lineage import _read_jsonl
from scripts.colab_round2_data import format_context_prompt


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def _make_clean_archive_fixture(td: Path) -> dict[str, Any]:
    """Build a small, completely self-consistent temporary historical v3 export fixture
    covering every real schema: DeepSeek SFT/RL (2x context in train, 1x in val),
    MBPP nested problem.prompt/problem.tests + ID-less SFT with both Template 0 & 1,
    ID-less HF SFT (standard + messages + instruction/output wrappers), and a valid
    cross-split `auto_context_split` derived copy whose parent lives in `sft_val`.
    """
    # 1. Pinned DeepSeek rows (2 rows: 1 algo, 1 context)
    ds_algo_sft = {
        "id": "r3_algo_9001",
        "source": "r3_deepseek_algo_unit",
        "category": "Math",
        "system": "You are a Swift assistant.",
        "user": (
            "Write a Swift function for the following task.\n\n"
            "Task: Compute the alternating harmonic telemetry checksum over non-negative beacon deltas.\n\n"
            "Implement this function:\n```swift\nfunc beaconDeltaChecksum(_ deltas: [Int]) -> Int\n```"
        ),
        "assistant": (
            "```swift\nfunc beaconDeltaChecksum(_ deltas: [Int]) -> Int {\n"
            "    var total = 0\n"
            "    for (i, d) in deltas.enumerated() {\n"
            "        total += (i % 2 == 0) ? d : -d\n"
            "    }\n"
            "    return total\n"
            "}\n```"
        ),
        "verified": "compile_and_test",
    }
    ds_algo_rl = {
        "id": "r3_algo_9001",
        "source": "r3_deepseek_algo_unit",
        "track": "algo_unit",
        "kind": "unit_test",
        "category": "Math",
        "system": "You are a Swift assistant.",
        "user": ds_algo_sft["user"],
        "context": "",
        "tests": "assert(beaconDeltaChecksum([10, 3, 5]) == 12)\nassert(beaconDeltaChecksum([]) == 0)",
        "pass_marker": "__SWIFT_UNIT_PASS__",
    }

    ds_ctx_code_ctx = "protocol RelayMetricPolicy {\n    func thresholdLimit() -> Int\n}"
    ds_ctx_sft = {
        "id": "r3_ctx_9002",
        "source": "r3_deepseek_context_unit",
        "category": "Protocols",
        "system": "You are a Swift assistant.",
        "user": format_context_prompt(
            "Implement a relay throttle meter that checks observed packet bursts against the policy limit.",
            ds_ctx_code_ctx,
            "struct RelayThrottleMeter",
        ),
        "assistant": (
            "```swift\nstruct RelayThrottleMeter {\n"
            "    let policy: RelayMetricPolicy\n"
            "    func exceeds(_ burst: Int) -> Bool { return burst > policy.thresholdLimit() }\n"
            "}\n```"
        ),
        "verified": "compile_and_test",
    }
    ds_ctx_rl = {
        "id": "r3_ctx_9002",
        "source": "r3_deepseek_context_unit",
        "track": "context_unit",
        "kind": "unit_test",
        "category": "Protocols",
        "system": "You are a Swift assistant.",
        "user": ds_ctx_sft["user"],
        "context": ds_ctx_code_ctx,
        "tests": (
            "struct FixedPolicy: RelayMetricPolicy { func thresholdLimit() -> Int { 4 } }\n"
            "assert(RelayThrottleMeter(policy: FixedPolicy()).exceeds(5) == true)"
        ),
        "pass_marker": "__SWIFT_UNIT_PASS__",
    }

    # 2. MBPP nested RL rows (2 rows) + ID-less SFT rows using Template 0 and Template 1
    mbpp1_prompt = "/// Return triple the positive altitude gain for a glider ascent.\nfunc gliderTripleGain(meters: Int) -> Int {"
    mbpp1_tests = "assert(gliderTripleGain(meters: 4) == 12)\nassert(gliderTripleGain(meters: 0) == 0)"
    mbpp1_rl = {
        "id": "mbpp_swift:mbpp_901_glider_gain",
        "source": "mbpp_swift",
        "kind": "multipl_e",
        "system": "You are a Swift assistant.",
        "user": (
            "Complete the following Swift function.\n\n"
            f"```swift\n{mbpp1_prompt}\n```\n\n"
            "Return only the complete Swift implementation (including the full function "
            "declaration and any needed imports or helpers) in a single ```swift code block. "
            "Do not include tests, assert statements, or example usage."
        ),
        "problem": {
            "id": 901,
            "name": "mbpp_901_glider_gain",
            "prompt": mbpp1_prompt,
            "tests": mbpp1_tests,
        },
    }
    # Template 1 alternate wrapper, NO id!
    mbpp1_sft = {
        "source": "mbpp_swift_verified",
        "category": "algorithms",
        "system": "You are a Swift assistant.",
        "user": (
            "Implement this Swift function according to its doc comment and signature:\n\n"
            f"```swift\n{mbpp1_prompt}\n```\n\n"
            "Provide only the complete Swift code inside one ```swift fenced block."
        ),
        "assistant": "```swift\nfunc gliderTripleGain(meters: Int) -> Int {\n    return max(0, meters) * 3\n}\n```",
        "verified": "compile_and_test",
    }

    # 3. ID-less HF rows including alternate wrappers + valid parent for auto_context_split (in sft_val!)
    parent_ctx = "enum HarborSignalMode {\n    case calm\n    case gale\n}"
    parent_sol = (
        "struct HarborBeaconController {\n"
        "    let mode: HarborSignalMode\n"
        "    func intervalSeconds() -> Int {\n"
        "        switch mode {\n"
        "        case .calm: return 15\n"
        "        case .gale: return 3\n"
        "        }\n"
        "    }\n"
        "}"
    )
    hf_parent_val = {
        "source": "opc_evol_swift",
        "category": "general_swift",
        "system": "You are a Swift assistant.",
        "user": "Write a Swift enum HarborSignalMode and struct HarborBeaconController returning beacon intervals.",
        "assistant": f"```swift\n{parent_ctx}\n\n{parent_sol}\n```",
        "verified": "swiftc_typecheck",
    }
    derived_split_train = {
        "source": "auto_context_split",
        "category": "general_swift",
        "system": "You are a Swift assistant.",
        "user": format_context_prompt(
            "Write a Swift enum HarborSignalMode and struct HarborBeaconController returning beacon intervals.",
            parent_ctx,
            "struct HarborBeaconController",
        ),
        "assistant": f"```swift\n{parent_sol}\n```",
        "verified": "swiftc_context_split_no_redecl",
    }
    # Alternate wrapper: chat messages format (ID-less)
    hf_messages_row = {
        "source": "magicoder_oss_swift",
        "category": "general_swift",
        "messages": [
            {"role": "system", "content": "You are a Swift assistant."},
            {"role": "user", "content": "Create a Swift helper struct OrchardCrateLabel storing crate weight and orchard code."},
            {
                "role": "assistant",
                "content": "```swift\nstruct OrchardCrateLabel {\n    let code: String\n    let grams: Int\n}\n```",
            },
        ],
        "verified": "swiftc_typecheck",
    }
    # Alternate wrapper: instruction/output format (ID-less)
    hf_inst_row = {
        "source": "evol_code80k_swift",
        "category": "general_swift",
        "instruction": "Write a Swift function computing nautical fathom depth converted into decimeters.",
        "output": "```swift\nfunc fathomsToDecimeters(_ fathoms: Int) -> Int {\n    return fathoms * 18\n}\n```",
        "verified": "swiftc_typecheck",
    }

    # sft_train has weighted 2x copies of ds_ctx_sft, derived_split_train, and mbpp1_sft
    sft_train = [
        ds_ctx_sft,
        copy.deepcopy(ds_ctx_sft),
        derived_split_train,
        copy.deepcopy(derived_split_train),
        mbpp1_sft,
        copy.deepcopy(mbpp1_sft),
        hf_messages_row,
        hf_inst_row,
    ]
    sft_val = [ds_algo_sft, hf_parent_val]
    rl_problems = [ds_algo_rl, ds_ctx_rl, mbpp1_rl]

    train_by_source: dict[str, int] = {}
    for r in sft_train:
        train_by_source[r["source"]] = train_by_source.get(r["source"], 0) + 1
    rl_by_source: dict[str, int] = {}
    for r in rl_problems:
        rl_by_source[r["source"]] = rl_by_source.get(r["source"], 0) + 1

    report = {
        "sft_train_rows": len(sft_train),
        "sft_val_rows": len(sft_val),
        "rl_problems_total": len(rl_problems),
        "rl_context_count": 1,
        "rl_algo_count": 2,
        "train_by_source": train_by_source,
        "rl_by_source": rl_by_source,
        "auto_context_splits_unique": 1,
        "mbpp_stats": {"rl_problems": 1, "solved_verified": 1},
    }

    # Clean unrelated Round 4 pair
    r4_sft = [
        {
            "id": "r4_fix_0001",
            "family_id": "fam_r4_fix_0001",
            "track": "algo_unit",
            "source": "r4_deepseek_algo_unit",
            "user": "Write a Swift function computing crystalline lattice reflection parity for hexagonal tiles.",
            "assistant": (
                "```swift\nfunc hexLatticeParity(_ coords: [(Int, Int)]) -> Int {\n"
                "    return coords.reduce(0) { ($0 ^ ($1.0 &+ $1.1)) & 1 }\n"
                "}\n```"
            ),
            "context": "",
            "tests": "assert(hexLatticeParity([(1, 2), (3, 4)]) == 0)",
        }
    ]
    r4_rl = [
        {
            "id": "r4_fix_0001",
            "family_id": "fam_r4_fix_0001",
            "track": "algo_unit",
            "user": r4_sft[0]["user"],
            "context": "",
            "tests": r4_sft[0]["tests"],
        }
    ]

    _write_jsonl(td / "sft_train.jsonl", sft_train)
    _write_jsonl(td / "sft_val.jsonl", sft_val)
    _write_jsonl(td / "rl_problems.jsonl", rl_problems)
    (td / "round3_data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    return {
        "sft_train": sft_train,
        "sft_val": sft_val,
        "rl_problems": rl_problems,
        "report": report,
        "pinned_sft": [ds_algo_sft, ds_ctx_sft],
        "pinned_rl": [ds_algo_rl, ds_ctx_rl],
        "r4_sft": r4_sft,
        "r4_rl": r4_rl,
        "expected_counts": {
            "sft_train_rows": len(sft_train),
            "sft_val_rows": len(sft_val),
            "rl_problems_total": len(rl_problems),
            "rl_context_count": 1,
            "rl_algo_count": 2,
        },
    }


def _rewrite_export_and_report(
    td: Path,
    sft_train: list[dict[str, Any]],
    sft_val: list[dict[str, Any]],
    rl_problems: list[dict[str, Any]],
    *,
    auto_splits_unique: int | None = None,
) -> dict[str, int]:
    train_by_source: dict[str, int] = {}
    for r in sft_train:
        train_by_source[r["source"]] = train_by_source.get(r["source"], 0) + 1
    rl_by_source: dict[str, int] = {}
    for r in rl_problems:
        rl_by_source[r["source"]] = rl_by_source.get(r["source"], 0) + 1
    rl_ctx = sum(1 for r in rl_problems if str(r.get("context") or "").strip())
    rl_algo = len(rl_problems) - rl_ctx
    report: dict[str, Any] = {
        "sft_train_rows": len(sft_train),
        "sft_val_rows": len(sft_val),
        "rl_problems_total": len(rl_problems),
        "rl_context_count": rl_ctx,
        "rl_algo_count": rl_algo,
        "train_by_source": train_by_source,
        "rl_by_source": rl_by_source,
        "mbpp_stats": {"rl_problems": rl_by_source.get("mbpp_swift", 0)},
    }
    if auto_splits_unique is not None:
        report["auto_context_splits_unique"] = auto_splits_unique
    _write_jsonl(td / "sft_train.jsonl", sft_train)
    _write_jsonl(td / "sft_val.jsonl", sft_val)
    _write_jsonl(td / "rl_problems.jsonl", rl_problems)
    (td / "round3_data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {
        "sft_train_rows": len(sft_train),
        "sft_val_rows": len(sft_val),
        "rl_problems_total": len(rl_problems),
        "rl_context_count": rl_ctx,
        "rl_algo_count": rl_algo,
    }


class TestV3FeasibilityDecisionBinding(unittest.TestCase):
    """Tests Deliverable 1: live decision binding, both-side whole-family blocks, and failure modes."""

    prev_bound: dict[str, Any]
    v3_sft_rows: list[dict[str, Any]]
    v3_rl_rows: list[dict[str, Any]]
    decision_payload: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.prev_bound = validate_training_supply_decision(check_overlaps=False)
        cls.v3_sft_rows = _read_jsonl(V3_SFT_PATH)
        cls.v3_rl_rows = _read_jsonl(V3_RL_PATH)
        cls.decision_payload = json.loads(V3_FEASIBILITY_DECISION_FILE.read_text(encoding="utf-8"))

    def test_live_decision_binding_reproduces_74_51_and_blocks_both_families(self) -> None:
        res = validate_v3_feasibility_decision(prev_bound=self.prev_bound, check_overlaps=False)
        self.assertEqual(res["training_supply_decision_sha256"], TRAINING_SUPPLY_DECISION_SHA256)
        self.assertEqual(res["v3_feasibility_manifest_sha256"], V3_FEASIBILITY_MANIFEST_SHA256)
        self.assertEqual(res["v3_feasibility_verified_files"], 5)
        self.assertEqual(res["v3_feasibility_decision_sha256"], V3_FEASIBILITY_DECISION_SHA256)

        # Previous 75/51 -> Post-decision 74/51 exact counts
        self.assertEqual(res["previous_conservative"]["eligible"], {"algo_unit": 75, "context_unit": 51})
        post = res["after_v3_decision_conservative"]
        self.assertEqual(post["families"], 129)
        self.assertEqual(post["rows"], 130)
        self.assertEqual(post["excluded_families"], 236)
        self.assertEqual(post["quarantined_families"], 45)
        self.assertEqual(post["eligible"], {"algo_unit": 74, "context_unit": 51})
        self.assertEqual(post["deficits"], {"algo_unit": 26, "context_unit": 49})
        self.assertFalse(post["track_minimum_met"])
        self.assertEqual(res["filtered_counts"], {"sft": 130, "rl": 130, "repairs": 0})
        self.assertEqual(
            res["training_only_ids"],
            ["r4_q2_000018", "r4_q2_000701", "r4_q2_000709", "r4_q2_000751"],
        )
        self.assertEqual(res["surviving_74_algo_families_sha256"], SURVIVING_74_ALGO_FAMILIES_SHA256)
        self.assertEqual(res["surviving_51_context_families_sha256"], SURVIVING_51_CTX_FAMILIES_SHA256)
        self.assertFalse(res["full_v3_clearance"])
        self.assertFalse(res["assignment_authorized"])
        self.assertEqual(res["new_spend_usd"], 0)

        # Rederived joined-only hits (single-view SFT & RL miss both!)
        self.assertEqual(len(res["rederived_changes"]), 1)
        ch = res["rederived_changes"][0]
        self.assertEqual(ch["r4_id"], "r4_q2_000772")
        self.assertEqual(ch["r4_family_id"], "fam_5b74f0bbf50829de")
        self.assertEqual(ch["v3_family_id"], "fam_38902d93aa99fc2b")
        self.assertEqual(ch["sft_view_matches"], {})
        self.assertEqual(ch["rl_view_matches"], {})
        self.assertEqual(
            ch["joined_view_matches"],
            {"r3_algo_0064": "code_ngram_overlap:11", "r3_algo_0350": "code_ngram_overlap:11"},
        )
        self.assertTrue(ch["joined_only_detection"])

        # Complete absence from Round 4 SFT, RL, repairs AND from local v3 surviving pool
        for split in ("sft", "rl", "repairs"):
            ids = {r["id"] for r in res["filtered_r4"][split]}
            fids = {r["family_id"] for r in res["filtered_r4"][split]}
            self.assertNotIn("r4_q2_000772", ids)
            self.assertNotIn("fam_5b74f0bbf50829de", fids)
        surv_v3_fids = {f["family_id"] for f in res["surviving_v3_families"]}
        surv_v3_mids = {m["id"] for f in res["surviving_v3_families"] for m in f["members"]}
        self.assertNotIn("fam_38902d93aa99fc2b", surv_v3_fids)
        self.assertNotIn("r3_algo_0064", surv_v3_mids)
        self.assertNotIn("r3_algo_0350", surv_v3_mids)
        self.assertEqual(res["surviving_v3_row_count"], 792)

    def test_rejects_stale_sft_and_rl_fingerprints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Stale source_sha256
            bad_sft_fp = copy.deepcopy(self.decision_payload)
            bad_sft_fp["changes"][0]["source_sha256"] = "0" * 64
            p1 = Path(td) / "bad_sft_fp.json"
            p1.write_text(json.dumps(bad_sft_fp), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Stale source_sha256"):
                validate_v3_feasibility_decision(
                    decision_path=p1, verify_pinned_decision_sha=False, prev_bound=self.prev_bound
                )

            # Stale rl_sha256
            bad_rl_fp = copy.deepcopy(self.decision_payload)
            bad_rl_fp["changes"][0]["rl_sha256"] = "f" * 64
            p2 = Path(td) / "bad_rl_fp.json"
            p2.write_text(json.dumps(bad_rl_fp), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Stale rl_sha256"):
                validate_v3_feasibility_decision(
                    decision_path=p2, verify_pinned_decision_sha=False, prev_bound=self.prev_bound
                )

    def test_rejects_changed_evidence_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Tamper with step2 evidence file without updating sha256.json
            ev1 = Path(td) / "ev_tampered"
            shutil.copytree(V3_FEASIBILITY_DIR, ev1)
            (ev1 / "step2_v3_coverage_audit.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                validate_v3_feasibility_decision(
                    feasibility_dir=ev1,
                    verify_pinned_feasibility_sha=False,
                    prev_bound=self.prev_bound,
                )

            # 2. Tamper with step4 and even recompute sha256.json -> rejected by pinned manifest & content checks
            ev2 = Path(td) / "ev_rehashed"
            shutil.copytree(V3_FEASIBILITY_DIR, ev2)
            s4_path = ev2 / "step4_token_and_weighting_analysis.json"
            s4 = json.loads(s4_path.read_text(encoding="utf-8"))
            s4["token_reproduction_332_screening"]["supervised_tokens"] = 999999
            s4_path.write_text(json.dumps(s4), encoding="utf-8")
            man = json.loads((ev2 / "sha256.json").read_text(encoding="utf-8"))
            man["step4_token_and_weighting_analysis.json"] = file_sha256(s4_path)
            (ev2 / "sha256.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest digest mismatch"):
                validate_v3_feasibility_decision(
                    feasibility_dir=ev2,
                    verify_pinned_feasibility_sha=True,
                    prev_bound=self.prev_bound,
                )
            with self.assertRaisesRegex(ValueError, "supervised tokens mismatch"):
                validate_v3_feasibility_decision(
                    feasibility_dir=ev2,
                    verify_pinned_feasibility_sha=False,
                    prev_bound=self.prev_bound,
                )

    def test_rejects_missing_siblings_on_both_round4_and_v3_sides(self) -> None:
        # 1. Missing RL sibling on Round 4 side
        truncated_r4_rl = [r for r in self.prev_bound["all_rl_rows"] if r["id"] != "r4_q2_000772"]
        with self.assertRaisesRegex(ValueError, "SFT/RL pair mismatch"):
            apply_and_verify_v3_decision(
                decision=self.decision_payload,
                all_sft_rows=self.prev_bound["all_sft_rows"],
                all_rl_rows=truncated_r4_rl,
                all_repairs=self.prev_bound["all_repairs"],
                all_families=self.prev_bound["all_families"],
                prior_kept_families=self.prev_bound["kept_after_review"],
                v3_sft_rows=self.v3_sft_rows,
                v3_rl_rows=self.v3_rl_rows,
                expected_training_supply_decision_sha=TRAINING_SUPPLY_DECISION_SHA256,
                expected_feasibility_manifest_sha=V3_FEASIBILITY_MANIFEST_SHA256,
                prior_flags=self.prev_bound["flags_after_review"],
            )

        # 2. Missing v3 sibling (`r3_algo_0350`) -> reclustered v3 family hash changes / rederived matches fail closed!
        v3_sft_missing = [r for r in self.v3_sft_rows if r["id"] != "r3_algo_0350"]
        v3_rl_missing = [r for r in self.v3_rl_rows if r["id"] != "r3_algo_0350"]
        with self.assertRaisesRegex(ValueError, "v3_family_id not found|Rederived joined matches"):
            apply_and_verify_v3_decision(
                decision=self.decision_payload,
                all_sft_rows=self.prev_bound["all_sft_rows"],
                all_rl_rows=self.prev_bound["all_rl_rows"],
                all_repairs=self.prev_bound["all_repairs"],
                all_families=self.prev_bound["all_families"],
                prior_kept_families=self.prev_bound["kept_after_review"],
                v3_sft_rows=v3_sft_missing,
                v3_rl_rows=v3_rl_missing,
                expected_training_supply_decision_sha=TRAINING_SUPPLY_DECISION_SHA256,
                expected_feasibility_manifest_sha=V3_FEASIBILITY_MANIFEST_SHA256,
                prior_flags=self.prev_bound["flags_after_review"],
            )

        # 3. Missing Round 4 sibling from `all_families` (member dropped from family list)
        tampered_fams = copy.deepcopy(self.prev_bound["all_families"])
        for fam in tampered_fams:
            if len(fam["members"]) >= 2:
                fam["members"].pop()
                break
        with self.assertRaisesRegex(ValueError, "missing from all_families|membership drift"):
            apply_and_verify_v3_decision(
                decision=self.decision_payload,
                all_sft_rows=self.prev_bound["all_sft_rows"],
                all_rl_rows=self.prev_bound["all_rl_rows"],
                all_repairs=self.prev_bound["all_repairs"],
                all_families=tampered_fams,
                prior_kept_families=self.prev_bound["kept_after_review"],
                v3_sft_rows=self.v3_sft_rows,
                v3_rl_rows=self.v3_rl_rows,
                expected_training_supply_decision_sha=TRAINING_SUPPLY_DECISION_SHA256,
                expected_feasibility_manifest_sha=V3_FEASIBILITY_MANIFEST_SHA256,
                prior_flags=self.prev_bound["flags_after_review"],
            )

    def test_reordered_input_is_completely_invariant(self) -> None:
        res_orig = apply_and_verify_v3_decision(
            decision=self.decision_payload,
            all_sft_rows=self.prev_bound["all_sft_rows"],
            all_rl_rows=self.prev_bound["all_rl_rows"],
            all_repairs=self.prev_bound["all_repairs"],
            all_families=self.prev_bound["all_families"],
            prior_kept_families=self.prev_bound["kept_after_review"],
            v3_sft_rows=self.v3_sft_rows,
            v3_rl_rows=self.v3_rl_rows,
            expected_training_supply_decision_sha=TRAINING_SUPPLY_DECISION_SHA256,
            expected_feasibility_manifest_sha=V3_FEASIBILITY_MANIFEST_SHA256,
            prior_flags=self.prev_bound["flags_after_review"],
        )
        res_rev = apply_and_verify_v3_decision(
            decision=self.decision_payload,
            all_sft_rows=list(reversed(self.prev_bound["all_sft_rows"])),
            all_rl_rows=list(reversed(self.prev_bound["all_rl_rows"])),
            all_repairs=list(reversed(self.prev_bound["all_repairs"])),
            all_families=list(reversed(self.prev_bound["all_families"])),
            prior_kept_families=list(reversed(self.prev_bound["kept_after_review"])),
            v3_sft_rows=list(reversed(self.v3_sft_rows)),
            v3_rl_rows=list(reversed(self.v3_rl_rows)),
            expected_training_supply_decision_sha=TRAINING_SUPPLY_DECISION_SHA256,
            expected_feasibility_manifest_sha=V3_FEASIBILITY_MANIFEST_SHA256,
            prior_flags=list(reversed(self.prev_bound["flags_after_review"])),
        )
        self.assertEqual(res_orig["rederived_changes"], res_rev["rederived_changes"])
        self.assertEqual(res_orig["surviving_algo_families_sha256"], res_rev["surviving_algo_families_sha256"])
        self.assertEqual(res_orig["surviving_context_families_sha256"], res_rev["surviving_context_families_sha256"])
        self.assertEqual(res_orig["filtered_counts"], res_rev["filtered_counts"])
        self.assertEqual(res_orig["blocked_r4_family_ids"], res_rev["blocked_r4_family_ids"])
        self.assertEqual(res_orig["blocked_v3_family_ids"], res_rev["blocked_v3_family_ids"])
        self.assertEqual(res_orig["surviving_v3_row_count"], res_rev["surviving_v3_row_count"])

class TestJoinedOnlySyntheticBinding(unittest.TestCase):
    """Fast synthetic regression for an overlap detectable only after joining SFT and RL views."""

    def test_detects_unrecorded_overlap_visible_only_after_joining(self) -> None:
        """Construct a synthetic v3 pair whose SFT view alone and RL view alone each share
        <10 code 7-grams with a surviving Round 4 pair, while the joined SFT+RL view crosses
        the 10-gram threshold — binder must detect it and fail closed."""
        # Shared block A (14 words -> 8 code 7-grams < 10) + shared block B (14 words -> 8 code 7-grams < 10),
        # each padded with distinct non-overlapping Swift code so 5-gram containment < 0.45 in single views.
        # Together after joining SFT+RL: 16 shared code 7-grams -> triggers code_ngram_overlap >= 10 ONLY when joined!
        part_a = (
            "var alphaBeaconDelta = gammaPulseRate + epsilonWaveShift; "
            "let betaPhaseNorm = alphaBeaconDelta + zetaFluxStep + deltaDriftSpan"
        )
        part_b = (
            "let omegaOrbitSpan = thetaDriftCount + kappaPhaseOffset; "
            "let sigmaBoundFloor = omegaOrbitSpan + lambdaSignalFloor; "
            "assert(sigmaBoundFloor > 0)"
        )

        r4_target_sft = {
            "id": "r4_synth_joined_1",
            "root_id": "r4_synth_joined_1",
            "family_id": "fam_r4_synth_joined_1",
            "track": "algo_unit",
            "user": "Compute custom orbital beacon pulse alignment using integer drift offsets.",
            "assistant": (
                "```swift\nfunc orbitalPulseAlign(_ inputA: Int, _ inputB: Int, _ inputC: Int) -> Int {\n"
                "    let gammaPulseRate = inputA * 2\n"
                "    let epsilonWaveShift = inputB * 3\n"
                "    let zetaFluxStep = inputC * 5\n"
                "    let orbitMarginFirst = inputA + 17\n"
                "    let orbitMarginSecond = inputB + 29\n"
                "    let orbitMarginThird = inputC + 41\n"
                f"    {part_a}\n"
                "    return alphaBeaconDelta + orbitMarginFirst + orbitMarginSecond + orbitMarginThird\n"
                "}\n```"
            ),
            "context": "",
            "independently_verified": True,
            "repaired": False,
            "train_only": False,
        }
        r4_target_rl = {
            "id": "r4_synth_joined_1",
            "root_id": "r4_synth_joined_1",
            "family_id": "fam_r4_synth_joined_1",
            "track": "algo_unit",
            "user": r4_target_sft["user"],
            "context": "",
            "tests": (
                "let orbitalCaseOne = orbitalPulseAlign(1, 2, 3)\n"
                "let orbitalCaseTwo = orbitalPulseAlign(4, 5, 6)\n"
                "let orbitalCaseThree = orbitalPulseAlign(7, 8, 9)\n"
                "let thetaDriftCount = orbitalCaseOne + orbitalCaseTwo\n"
                "let kappaPhaseOffset = orbitalCaseThree + 11\n"
                "let lambdaSignalFloor = 0\n"
                f"{part_b}\n"
                "assert(orbitalCaseTwo > orbitalCaseOne)\n"
            ),
        }
        # Second unrelated Round 4 family that is explicitly excluded by decision
        r4_excl_sft = {
            "id": "r4_synth_excl_2",
            "root_id": "r4_synth_excl_2",
            "family_id": "fam_r4_synth_excl_2",
            "track": "algo_unit",
            "user": "Evaluate quartz resonator decay over sequential thermal steps.",
            "assistant": (
                "```swift\nfunc quartzDecayStep(_ initialAmp: Int, _ thermalDrag: Int, _ dampingFactor: Int) -> Int {\n"
                "    var currentAmp = initialAmp - thermalDrag\n"
                "    let residualEnergy = currentAmp * dampingFactor\n"
                "    return residualEnergy + thermalDrag\n"
                "}\n```"
            ),
            "context": "",
            "independently_verified": True,
            "repaired": False,
            "train_only": False,
        }
        r4_excl_rl = {
            "id": "r4_synth_excl_2",
            "root_id": "r4_synth_excl_2",
            "family_id": "fam_r4_synth_excl_2",
            "track": "algo_unit",
            "user": r4_excl_sft["user"],
            "context": "",
            "tests": (
                "let baselineQuartz = quartzDecayStep(20, 4, 3)\n"
                "let secondaryQuartz = quartzDecayStep(12, 2, 5)\n"
                "assert(baselineQuartz == 52 && secondaryQuartz == 52)"
            ),
        }

        r4_fams = cluster_candidate_families([r4_target_sft, r4_excl_sft], strict_lineage=True)

        # v3 pair matching r4_synth_excl_2 (recorded in decision)
        v3_excl_sft = {
            "id": "r3_synth_excl_a",
            "source": "r3_deepseek_algo_unit",
            "user": "Determine thermal quartz resonator residual output from step parameters.",
            "assistant": r4_excl_sft["assistant"],
        }
        v3_excl_rl = {
            "id": "r3_synth_excl_a",
            "source": "r3_deepseek_algo_unit",
            "track": "algo_unit",
            "user": v3_excl_sft["user"],
            "context": "",
            "tests": r4_excl_rl["tests"],
        }
        # v3 pair with joined-only overlap against SURVIVING r4_synth_joined_1 (unrecorded!)
        v3_joined_only_sft = {
            "id": "r3_synth_joined_b",
            "source": "r3_deepseek_algo_unit",
            "user": "Aggregate solar flux adjustments across independent telemetry windows.",
            "assistant": (
                "```swift\nfunc solarWindowTotal(_ firstVal: Int, _ secondVal: Int, _ thirdVal: Int) -> Int {\n"
                "    let gammaPulseRate = firstVal + 13\n"
                "    let epsilonWaveShift = secondVal + 19\n"
                "    let zetaFluxStep = thirdVal + 23\n"
                "    let solarGuardAlpha = firstVal * 7\n"
                "    let solarGuardBeta = secondVal * 11\n"
                "    let solarGuardGamma = thirdVal * 13\n"
                f"    {part_a}\n"
                "    return alphaBeaconDelta + solarGuardAlpha + solarGuardBeta + solarGuardGamma\n"
                "}\n```"
            ),
        }
        v3_joined_only_rl = {
            "id": "r3_synth_joined_b",
            "source": "r3_deepseek_algo_unit",
            "track": "algo_unit",
            "user": v3_joined_only_sft["user"],
            "context": "",
            "tests": (
                "let solarProbeAlpha = solarWindowTotal(2, 3, 4)\n"
                "let solarProbeBeta = solarWindowTotal(5, 6, 7)\n"
                "let solarProbeGamma = solarWindowTotal(8, 9, 10)\n"
                "let thetaDriftCount = solarProbeAlpha + solarProbeBeta\n"
                "let kappaPhaseOffset = solarProbeGamma + 31\n"
                "let lambdaSignalFloor = 1\n"
                f"{part_b}\n"
                "assert(solarProbeGamma > solarProbeAlpha)\n"
            ),
        }

        v3_fams = cluster_candidate_families([
            {**v3_excl_sft, "context": "", "tests": v3_excl_rl["tests"], "track": "algo_unit"},
            {**v3_joined_only_sft, "context": "", "tests": v3_joined_only_rl["tests"], "track": "algo_unit"},
        ])
        v3_excl_fid = next(
            f["family_id"] for f in v3_fams if any(m["id"] == "r3_synth_excl_a" for m in f["members"])
        )

        # Verify single-view SFT and RL miss r3_synth_joined_b <-> r4_synth_joined_1, while joined catches it
        from data_gen.round4_v3_decision import find_cross_corpus_overlaps
        self.assertNotIn("r3_synth_joined_b", find_cross_corpus_overlaps([v3_joined_only_sft], [r4_target_sft]))
        self.assertNotIn("r3_synth_joined_b", find_cross_corpus_overlaps([v3_joined_only_rl], [r4_target_rl]))
        joined_check = find_cross_corpus_overlaps(
            [{**v3_joined_only_sft, "context": "", "tests": v3_joined_only_rl["tests"]}],
            [{**r4_target_sft, "context": "", "tests": r4_target_rl["tests"]}],
        )
        self.assertIn("r3_synth_joined_b", joined_check)

        # Decision only blocks r4_synth_excl_2 -> must FAIL CLOSED because r4_synth_joined_1 overlaps via joined view!
        fake_decision = {
            "training_supply_decision_sha256": "a" * 64,
            "v3_feasibility_manifest_sha256": "b" * 64,
            "full_v3_clearance": False,
            "assignment_authorized": False,
            "new_spend_usd": 0,
            "changes": [
                {
                    "id": "r4_synth_excl_2",
                    "family_id": r4_excl_sft["family_id"],
                    "source_sha256": fingerprint(r4_excl_sft),
                    "rl_sha256": fingerprint(r4_excl_rl),
                    "prior": "eligible_for_holdout",
                    "decision": "exclude",
                    "reason": "Fixture exclusion",
                    "v3_family_id": v3_excl_fid,
                    "v3_joined_matches": {"r3_synth_excl_a": "exact_code_hash"},
                }
            ],
            "filtered_counts": {"sft": 1, "rl": 1, "repairs": 0},
            "training_only_ids": [],
            "surviving_algo_families_sha256": "c" * 64,
            "surviving_context_families_sha256": "d" * 64,
        }
        with self.assertRaisesRegex(ValueError, "Unblocked v3 <-> Round 4 overlap"):
            apply_and_verify_v3_decision(
                decision=fake_decision,
                all_sft_rows=[r4_target_sft, r4_excl_sft],
                all_rl_rows=[r4_target_rl, r4_excl_rl],
                all_repairs=[],
                all_families=r4_fams,
                prior_kept_families=r4_fams,
                v3_sft_rows=[v3_excl_sft, v3_joined_only_sft],
                v3_rl_rows=[v3_excl_rl, v3_joined_only_rl],
                expected_training_supply_decision_sha="a" * 64,
                expected_feasibility_manifest_sha="b" * 64,
                enforce_pinned_real_counts=False,
            )


class TestHistoricalV3ExposureCoverageAudit(unittest.TestCase):
    """Tests Deliverables 2 & 3: coverage vs clearance separation, real schemas, lineage, and reconciliation."""

    def test_absent_archive_returns_missing_inputs_and_no_clearance(self) -> None:
        # The real archive was recovered read-only into DEFAULT_HISTORICAL_EXPORT_DIR, so
        # the absent case is exercised on a missing child of a temporary directory. The
        # recovered archive is never touched, moved or required to be absent.
        with tempfile.TemporaryDirectory() as td:
            missing_dir = Path(td) / DEFAULT_HISTORICAL_EXPORT_DIR.name
            self.assertFalse(missing_dir.exists())
            res = audit_historical_v3_exposure(missing_dir)
            self.assertEqual(res["status"], "missing_inputs")
            self.assertFalse(res["coverage_valid"])
            self.assertFalse(res["reference_indexes_complete"])
            self.assertFalse(res["clearance_granted"])
            self.assertEqual(
                set(res["missing_files"]),
                {"sft_train.jsonl", "sft_val.jsonl", "rl_problems.jsonl", "round3_data_report.json"},
            )
            # Ensure audit never creates stand-in directory or files
            self.assertFalse(missing_dir.exists())
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_empty_and_truncated_exports_fail_coverage_and_never_clear(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 1. Exact Astra counterexample: empty JSONL files + plausible report counts + no R4 index
            for name in ("sft_train.jsonl", "sft_val.jsonl", "rl_problems.jsonl"):
                (d / name).touch()
            (d / "round3_data_report.json").write_text(
                json.dumps({
                    "sft_train_rows": 5367,
                    "sft_val_rows": 237,
                    "rl_problems_total": 1184,
                    "train_by_source": {"opc_evol_swift": 5367},
                    "rl_by_source": {"r3_deepseek_algo_unit": 1184},
                }),
                encoding="utf-8",
            )
            res_empty = audit_historical_v3_exposure(d, r4_sft_rows=None, r4_rl_rows=None)
            self.assertEqual(res_empty["status"], "invalid_coverage")
            self.assertFalse(res_empty["coverage_valid"])
            self.assertFalse(res_empty["reference_indexes_complete"])
            self.assertFalse(res_empty["clearance_granted"])

            # 2. Truncated JSONL line in sft_train.jsonl
            fx = _make_clean_archive_fixture(d)
            with (d / "sft_train.jsonl").open("a", encoding="utf-8") as fh:
                fh.write('{"source": "opc_evol_swift", "user": "truncated')
            res_trunc = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=fx["expected_counts"],
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res_trunc["status"], "invalid_coverage")
            self.assertFalse(res_trunc["coverage_valid"])
            self.assertFalse(res_trunc["clearance_granted"])
            self.assertTrue(any("malformed/truncated JSON" in i for i in res_trunc["coverage_issues"]))

    def test_inconsistent_report_and_missing_references_fail_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fx = _make_clean_archive_fixture(d)

            # 1. Report source totals inconsistent with actual file
            bad_rep = copy.deepcopy(fx["report"])
            bad_rep["train_by_source"]["opc_evol_swift"] = 999
            (d / "round3_data_report.json").write_text(json.dumps(bad_rep), encoding="utf-8")
            res_rep = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=fx["expected_counts"],
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res_rep["status"], "invalid_coverage")
            self.assertFalse(res_rep["clearance_granted"])

            # Restore valid report
            (d / "round3_data_report.json").write_text(json.dumps(fx["report"]), encoding="utf-8")

            # 2. Incomplete Round 4 index (expects 438, given 1)
            res_r4 = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=438,
                expected_counts=fx["expected_counts"],
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res_r4["status"], "invalid_coverage")
            self.assertFalse(res_r4["reference_indexes_complete"])
            self.assertFalse(res_r4["clearance_granted"])

            # 3. Missing one public eval file
            bad_pub = dict(DEFAULT_PUBLIC_EVAL_FILES)
            bad_pub["swifteval"] = d / "nonexistent_swifteval.jsonl"
            res_pub = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=fx["expected_counts"],
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
                public_eval_files=bad_pub,
            )
            self.assertEqual(res_pub["status"], "invalid_coverage")
            self.assertFalse(res_pub["reference_indexes_complete"])
            self.assertFalse(res_pub["clearance_granted"])

            # 4. Expected export SHA-256 mismatch
            res_sha = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=fx["expected_counts"],
                expected_file_sha256={"sft_train.jsonl": "0" * 64},
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res_sha["status"], "invalid_coverage")
            self.assertFalse(res_sha["clearance_granted"])

            # 5. Default expected historical counts (5367/237/1184) reject small fixture
            res_default_counts = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=EXPECTED_HISTORICAL_V3_COUNTS,
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res_default_counts["status"], "invalid_coverage")
            self.assertFalse(res_default_counts["clearance_granted"])

    def test_clean_real_schema_fixture_clears_and_resolves_cross_split_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fx = _make_clean_archive_fixture(d)
            res = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=fx["expected_counts"],
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res["status"], "clear")
            self.assertTrue(res["coverage_valid"])
            self.assertTrue(res["reference_indexes_complete"])
            self.assertTrue(res["clearance_granted"])
            self.assertEqual(res["unresolved_match_count"], 0)
            self.assertEqual(res["affected_round4_families"]["all_affected_family_ids"], [])
            # Verify weighted duplicates, ID-less SFT rows, alternate wrappers, joins, and cross-split derived lineage
            cs = res["counts_and_sources"]
            self.assertEqual(cs["weighted_duplicate_copies_by_split"].get("sft_train"), 3)
            self.assertGreaterEqual(cs["idless_sft_row_count"], 5)
            self.assertIn("messages_chat", cs["wrapper_style_counts"])
            self.assertIn("instruction_output", cs["wrapper_style_counts"])
            self.assertIn("mbpp_nested_rl", cs["wrapper_style_counts"])

            xl = res["cross_split_lineage"]
            self.assertEqual(xl["joined_deepseek_count"], 2)
            self.assertEqual(xl["joined_mbpp_count"], 1)
            self.assertEqual(xl["sft_train_rl_deepseek_link_count"], 1)
            self.assertEqual(xl["sft_val_rl_deepseek_link_count"], 1)
            self.assertEqual(xl["derived_resolved_link_count"], 1)
            self.assertEqual(xl["derived_cross_split_link_count"], 1)

    def test_mbpp_nested_prompt_tests_and_alternate_wrappers_catch_overlaps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fx = _make_clean_archive_fixture(d)
            # Round 4 row whose tests match ONLY MBPP nested `problem.tests` (not user prompt!)
            r4_mbpp_hit_sft = {
                "id": "r4_mbpp_overlap_1",
                "family_id": "fam_r4_mbpp_overlap_1",
                "track": "algo_unit",
                "user": "Compute thermal glider elevation step gain from input telemetry.",
                "assistant": "```swift\nfunc elevationStepGain(_ m: Int) -> Int { return m * 3 }\n```",
                "context": "",
                "tests": (
                    "let gliderCheckOne = gliderTripleGain(meters: 4)\n"
                    "let gliderCheckTwo = gliderTripleGain(meters: 0)\n"
                    "assert(gliderCheckOne == 12 && gliderCheckTwo == 0)"
                ),
            }
            # Put rich matching tests inside MBPP nested problem.tests ONLY (not in `user`)
            fx["rl_problems"][2]["problem"]["tests"] = r4_mbpp_hit_sft["tests"]
            r4_mbpp_hit_rl = {
                "id": "r4_mbpp_overlap_1",
                "family_id": "fam_r4_mbpp_overlap_1",
                "track": "algo_unit",
                "user": r4_mbpp_hit_sft["user"],
                "context": "",
                "tests": r4_mbpp_hit_sft["tests"],
            }
            # Also add a messages-wrapped SFT row hitting a second Round 4 family AND a separate public-eval hit
            r4_msg_hit_sft = {
                "id": "r4_msg_overlap_2",
                "family_id": "fam_r4_msg_overlap_2",
                "track": "algo_unit",
                "user": "Write a Swift function computing nautical fathom depth converted into decimeters.",
                "assistant": "```swift\nfunc fathomsToDecimeters(_ fathoms: Int) -> Int { return fathoms * 18 }\n```",
                "context": "",
                "tests": "assert(fathomsToDecimeters(2) == 36)",
            }
            r4_msg_hit_rl = {
                "id": "r4_msg_overlap_2",
                "family_id": "fam_r4_msg_overlap_2",
                "track": "algo_unit",
                "user": r4_msg_hit_sft["user"],
                "context": "",
                "tests": r4_msg_hit_sft["tests"],
            }
            pub_hit_sft = {
                "source": "opc_evol_swift",
                "category": "general_swift",
                "system": "You are a Swift assistant.",
                "user": "Write a Swift function `func is_palindrome(text: String) -> Bool` checking palindromes.",
                "assistant": "```swift\nfunc is_palindrome(text: String) -> Bool { return String(text.reversed()) == text }\n```",
                "verified": "swiftc_typecheck",
            }
            sft_train = fx["sft_train"] + [pub_hit_sft]
            exp_counts = _rewrite_export_and_report(
                d, sft_train, fx["sft_val"], fx["rl_problems"], auto_splits_unique=1
            )

            res = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"] + [r4_mbpp_hit_sft, r4_msg_hit_sft],
                r4_rl_rows=fx["r4_rl"] + [r4_mbpp_hit_rl, r4_msg_hit_rl],
                expected_r4_pair_count=3,
                expected_counts=exp_counts,
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res["status"], "blocked")
            self.assertTrue(res["coverage_valid"])
            self.assertFalse(res["clearance_granted"])
            # Both Round 4 families blocked: one via MBPP nested problem.tests, one via instruction/output wrapper!
            self.assertEqual(
                set(res["affected_round4_families"]["all_affected_family_ids"]),
                {"fam_r4_mbpp_overlap_1", "fam_r4_msg_overlap_2"},
            )
            self.assertGreaterEqual(res["historical_round4_overlap_counts"]["rl_problems"], 1)
            self.assertGreaterEqual(res["historical_round4_overlap_counts"]["joined_mbpp"], 1)
            self.assertGreaterEqual(res["historical_round4_overlap_counts"]["sft_train"], 1)
            # Public eval hit reported separately from Round 4 overlaps!
            self.assertGreaterEqual(res["historical_public_eval_overlap_counts"]["sft_train"], 1)
            self.assertEqual(res["historical_public_eval_unique_hit_clusters"], 1)

    def test_preserves_lineage_before_collapsing_equal_content_and_catches_lineage_only_hit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fx = _make_clean_archive_fixture(d)
            # Copy #1 has NO lineage metadata; Copy #2 has IDENTICAL text/code but carries parent_id pointing to R4!
            copy_no_lineage = {
                "source": "opc_evol_swift",
                "category": "general_swift",
                "system": "You are a Swift assistant.",
                "user": "Implement a standalone Swift helper formatting maritime buoy latitudes.",
                "assistant": "```swift\nfunc formatBuoyLat(_ deg: Int) -> String { return \"\\(deg)N\" }\n```",
                "verified": "swiftc_typecheck",
            }
            copy_with_lineage = {
                **copy_no_lineage,
                "parent_id": "r4_fix_0001_copy2",  # suffix-stripped matches r4_fix_0001!
            }
            sft_train = fx["sft_train"] + [copy_no_lineage, copy_with_lineage]
            exp_counts = _rewrite_export_and_report(
                d, sft_train, fx["sft_val"], fx["rl_problems"], auto_splits_unique=1
            )
            res = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=exp_counts,
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res["status"], "blocked")
            self.assertFalse(res["clearance_granted"])
            # Lineage-only hit detected despite completely disjoint Swift prompt/code and earlier lineage-free duplicate!
            self.assertEqual(res["historical_round4_overlap_counts"]["lineage_only"], 1)
            self.assertIn("fam_r4_fix_0001", res["affected_round4_families"]["all_affected_family_ids"])
            self.assertIn(
                "lineage_only",
                res["affected_round4_families"]["by_family"]["fam_r4_fix_0001"]["splits_or_views"],
            )

    def test_blocks_ambiguous_parent_and_orphan_derived_copy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fx = _make_clean_archive_fixture(d)
            # 1. Ambiguous parent: add a SECOND distinct parent containing the same HarborSignalMode + HarborBeaconController
            second_parent = {
                "source": "magicoder_oss_swift",
                "category": "general_swift",
                "system": "You are a Swift assistant.",
                "user": "Build a harbor signaling suite including HarborSignalMode, HarborBeaconController, and logging.",
                "assistant": (
                    "```swift\n"
                    "enum HarborSignalMode {\n    case calm\n    case gale\n}\n\n"
                    "struct HarborBeaconController {\n"
                    "    let mode: HarborSignalMode\n"
                    "    func intervalSeconds() -> Int {\n"
                    "        switch mode {\n"
                    "        case .calm: return 15\n"
                    "        case .gale: return 3\n"
                    "        }\n"
                    "    }\n"
                    "}\n\n"
                    "func extraHarborDiagnostic() -> String { return \"ok\" }\n"
                    "```"
                ),
                "verified": "swiftc_typecheck",
            }
            sft_train = fx["sft_train"] + [second_parent]
            exp_counts = _rewrite_export_and_report(
                d, sft_train, fx["sft_val"], fx["rl_problems"], auto_splits_unique=1
            )
            res_amb = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=exp_counts,
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res_amb["status"], "blocked")
            self.assertFalse(res_amb["clearance_granted"])
            self.assertTrue(any(u["kind"] == "ambiguous_parent" for u in res_amb["unresolved_matches"]))

            # 2. Orphan derived copy (parent removed from sft_val) -> blocked!
            sft_val_no_parent = [r for r in fx["sft_val"] if r["source"] != "opc_evol_swift"]
            exp_counts2 = _rewrite_export_and_report(
                d, fx["sft_train"], sft_val_no_parent, fx["rl_problems"], auto_splits_unique=1
            )
            res_orphan = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=exp_counts2,
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res_orphan["status"], "blocked")
            self.assertFalse(res_orphan["clearance_granted"])
            self.assertTrue(any(u["kind"] == "unresolved_derived_parent" for u in res_orphan["unresolved_matches"]))

    def test_pinned_reconciliation_explains_public_dedup_drops_and_flags_unexplained_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fx = _make_clean_archive_fixture(d)
            # Add a 3rd pinned row that FAILS current HeldOutDedup (is_palindrome) and is absent from export
            pinned_pub_sft = {
                "id": "r3_algo_9999_pub",
                "source": "r3_deepseek_algo_unit",
                "category": "Strings",
                "system": "You are a Swift assistant.",
                "user": "Write a Swift function `func is_palindrome(text: String) -> Bool`.",
                "assistant": "```swift\nfunc is_palindrome(text: String) -> Bool { return String(text.reversed()) == text }\n```",
                "verified": "compile_and_test",
            }
            pinned_pub_rl = {
                "id": "r3_algo_9999_pub",
                "source": "r3_deepseek_algo_unit",
                "track": "algo_unit",
                "kind": "unit_test",
                "system": "You are a Swift assistant.",
                "user": pinned_pub_sft["user"],
                "context": "",
                "tests": "assert(is_palindrome(text: \"aba\"))",
            }
            res_explained = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=fx["expected_counts"],
                pinned_v3_sft_rows=fx["pinned_sft"] + [pinned_pub_sft],
                pinned_v3_rl_rows=fx["pinned_rl"] + [pinned_pub_rl],
                expected_pinned_v3_count=3,
            )
            self.assertEqual(res_explained["status"], "clear")
            self.assertTrue(res_explained["clearance_granted"])
            self.assertEqual(
                res_explained["pinned_v3_reconciliation"]["sft"]["missing_explained_by_current_public_dedup"],
                ["r3_algo_9999_pub"],
            )
            self.assertEqual(
                res_explained["pinned_v3_reconciliation"]["sft"]["missing_unexplained"],
                [],
            )

            # Now add a clean pinned row absent from export -> unexplained_missing -> BLOCKED!
            pinned_clean_missing_sft = {
                "id": "r3_algo_9998_missing",
                "source": "r3_deepseek_algo_unit",
                "category": "Math",
                "system": "You are a Swift assistant.",
                "user": "Write a Swift function computing triangular lantern counts for festival arches.",
                "assistant": "```swift\nfunc lanternArchCount(_ n: Int) -> Int { return n * (n + 1) / 2 }\n```",
                "verified": "compile_and_test",
            }
            pinned_clean_missing_rl = {
                "id": "r3_algo_9998_missing",
                "source": "r3_deepseek_algo_unit",
                "track": "algo_unit",
                "kind": "unit_test",
                "system": "You are a Swift assistant.",
                "user": pinned_clean_missing_sft["user"],
                "context": "",
                "tests": "assert(lanternArchCount(4) == 10)",
            }
            res_unexp = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=fx["expected_counts"],
                pinned_v3_sft_rows=fx["pinned_sft"] + [pinned_clean_missing_sft],
                pinned_v3_rl_rows=fx["pinned_rl"] + [pinned_clean_missing_rl],
                expected_pinned_v3_count=3,
            )
            self.assertEqual(res_unexp["status"], "blocked")
            self.assertFalse(res_unexp["clearance_granted"])
            self.assertEqual(
                res_unexp["pinned_v3_reconciliation"]["sft"]["missing_unexplained"],
                ["r3_algo_9998_missing"],
            )
            self.assertTrue(
                any(u["kind"] == "unexplained_missing_pinned_row" for u in res_unexp["unresolved_matches"])
            )

    def test_reports_train_val_rl_and_joined_deepseek_overlaps_separately(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fx = _make_clean_archive_fixture(d)
            # Already-blocked R4 family matching sft_val (`ds_algo_sft`)
            r4_val_hit_sft = {
                "id": "r4_val_hit",
                "family_id": "fam_r4_val_hit",
                "track": "algo_unit",
                "user": fx["sft_val"][0]["user"],
                "assistant": fx["sft_val"][0]["assistant"],
                "context": "",
                "tests": fx["rl_problems"][0]["tests"],
            }
            r4_val_hit_rl = {
                "id": "r4_val_hit",
                "family_id": "fam_r4_val_hit",
                "track": "algo_unit",
                "user": r4_val_hit_sft["user"],
                "context": "",
                "tests": r4_val_hit_sft["tests"],
            }
            # Surviving R4 family matching sft_train (`ds_ctx_sft`)
            r4_tr_hit_sft = {
                "id": "r4_tr_hit",
                "family_id": "fam_r4_tr_hit",
                "track": "context_unit",
                "user": fx["sft_train"][0]["user"],
                "assistant": fx["sft_train"][0]["assistant"],
                "context": fx["rl_problems"][1]["context"],
                "tests": fx["rl_problems"][1]["tests"],
            }
            r4_tr_hit_rl = {
                "id": "r4_tr_hit",
                "family_id": "fam_r4_tr_hit",
                "track": "context_unit",
                "user": r4_tr_hit_sft["user"],
                "context": r4_tr_hit_sft["context"],
                "tests": r4_tr_hit_sft["tests"],
            }

            res = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"] + [r4_val_hit_sft, r4_tr_hit_sft],
                r4_rl_rows=fx["r4_rl"] + [r4_val_hit_rl, r4_tr_hit_rl],
                r4_blocked_family_ids={"fam_r4_val_hit"},
                expected_r4_pair_count=3,
                expected_counts=fx["expected_counts"],
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res["status"], "blocked")
            self.assertFalse(res["clearance_granted"])
            # Separate split reporting
            self.assertGreaterEqual(res["historical_round4_overlap_counts"]["sft_train"], 1)
            self.assertGreaterEqual(res["historical_round4_overlap_counts"]["sft_val"], 1)
            self.assertGreaterEqual(res["historical_round4_overlap_counts"]["rl_problems"], 2)
            self.assertGreaterEqual(res["historical_round4_overlap_counts"]["joined_deepseek"], 2)
            # Affected Round 4 families clearly distinguish already-blocked vs newly affected surviving!
            aff = res["affected_round4_families"]
            self.assertEqual(aff["already_blocked_family_ids"], ["fam_r4_val_hit"])
            self.assertEqual(aff["newly_affected_surviving_family_ids"], ["fam_r4_tr_hit"])
            self.assertEqual(aff["all_affected_family_ids"], ["fam_r4_tr_hit", "fam_r4_val_hit"])

    def test_pinned_content_changed_extra_deepseek_and_idless_joined_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fx = _make_clean_archive_fixture(d)

            # 1. Modify content of a pinned ID in export -> pinned_id_content_changed blocks clearance
            tampered_val = copy.deepcopy(fx["sft_val"])
            tampered_val[0]["assistant"] = (
                "```swift\nfunc beaconDeltaChecksum(_ deltas: [Int]) -> Int { return deltas.count }\n```"
            )
            exp_counts = _rewrite_export_and_report(
                d, fx["sft_train"], tampered_val, fx["rl_problems"], auto_splits_unique=1
            )
            res_mod = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=exp_counts,
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res_mod["status"], "blocked")
            self.assertFalse(res_mod["clearance_granted"])
            self.assertTrue(
                any(u["kind"] == "pinned_id_content_changed" for u in res_mod["unresolved_matches"])
            )

            # 2. Extra unexplained DeepSeek ID in export -> flagged AND still scanned for overlaps
            extra_ds = {
                "id": "r3_algo_extra_7777",
                "source": "r3_deepseek_algo_unit",
                "category": "Math",
                "system": "You are a Swift assistant.",
                "user": "Write a Swift function summing odd prime offsets in a telemetry strip.",
                "assistant": "```swift\nfunc oddPrimeStripSum(_ xs: [Int]) -> Int { return xs.reduce(0, +) }\n```",
                "verified": "compile_and_test",
            }
            exp_counts2 = _rewrite_export_and_report(
                d, fx["sft_train"] + [extra_ds], fx["sft_val"], fx["rl_problems"], auto_splits_unique=1
            )
            res_extra = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=exp_counts2,
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res_extra["status"], "blocked")
            self.assertFalse(res_extra["clearance_granted"])
            self.assertTrue(
                any(u["kind"] == "unexplained_extra_deepseek_row" for u in res_extra["unresolved_matches"])
            )

            # 3. ID-stripped DeepSeek SFT row still reconciles by content AND joins to RL via prompt fallback
            idless_val = copy.deepcopy(fx["sft_val"])
            del idless_val[0]["id"]
            exp_counts3 = _rewrite_export_and_report(
                d, fx["sft_train"], idless_val, fx["rl_problems"], auto_splits_unique=1
            )
            res_idless = audit_historical_v3_exposure(
                d,
                r4_sft_rows=fx["r4_sft"],
                r4_rl_rows=fx["r4_rl"],
                expected_r4_pair_count=1,
                expected_counts=exp_counts3,
                pinned_v3_sft_rows=fx["pinned_sft"],
                pinned_v3_rl_rows=fx["pinned_rl"],
                expected_pinned_v3_count=2,
            )
            self.assertEqual(res_idless["status"], "clear")
            self.assertTrue(res_idless["clearance_granted"])
            self.assertEqual(len(res_idless["pinned_v3_reconciliation"]["sft"]["matched_content_only"]), 1)
            self.assertEqual(res_idless["cross_split_lineage"]["joined_deepseek_count"], 2)


def _joined_only_audit_rows() -> dict[str, Any]:
    """Synthetic DeepSeek pair whose overlap with a surviving Round 4 pair is visible ONLY in the
    joined SFT+RL view (same construction as `TestJoinedOnlySyntheticBinding`), plus one clean pair."""
    part_a = (
        "var alphaBeaconDelta = gammaPulseRate + epsilonWaveShift; "
        "let betaPhaseNorm = alphaBeaconDelta + zetaFluxStep + deltaDriftSpan"
    )
    part_b = (
        "let omegaOrbitSpan = thetaDriftCount + kappaPhaseOffset; "
        "let sigmaBoundFloor = omegaOrbitSpan + lambdaSignalFloor; "
        "assert(sigmaBoundFloor > 0)"
    )
    r4_sft = {
        "id": "r4_synth_joined_1",
        "root_id": "r4_synth_joined_1",
        "family_id": "fam_r4_synth_joined_1",
        "track": "algo_unit",
        "user": "Compute custom orbital beacon pulse alignment using integer drift offsets.",
        "assistant": (
            "```swift\nfunc orbitalPulseAlign(_ inputA: Int, _ inputB: Int, _ inputC: Int) -> Int {\n"
            "    let gammaPulseRate = inputA * 2\n"
            "    let epsilonWaveShift = inputB * 3\n"
            "    let zetaFluxStep = inputC * 5\n"
            "    let orbitMarginFirst = inputA + 17\n"
            "    let orbitMarginSecond = inputB + 29\n"
            "    let orbitMarginThird = inputC + 41\n"
            f"    {part_a}\n"
            "    return alphaBeaconDelta + orbitMarginFirst + orbitMarginSecond + orbitMarginThird\n"
            "}\n```"
        ),
        "context": "",
    }
    r4_rl = {
        "id": "r4_synth_joined_1",
        "root_id": "r4_synth_joined_1",
        "family_id": "fam_r4_synth_joined_1",
        "track": "algo_unit",
        "user": r4_sft["user"],
        "context": "",
        "tests": (
            "let orbitalCaseOne = orbitalPulseAlign(1, 2, 3)\n"
            "let orbitalCaseTwo = orbitalPulseAlign(4, 5, 6)\n"
            "let orbitalCaseThree = orbitalPulseAlign(7, 8, 9)\n"
            "let thetaDriftCount = orbitalCaseOne + orbitalCaseTwo\n"
            "let kappaPhaseOffset = orbitalCaseThree + 11\n"
            "let lambdaSignalFloor = 0\n"
            f"{part_b}\n"
            "assert(orbitalCaseTwo > orbitalCaseOne)\n"
        ),
    }
    v3_sft = {
        "id": "r3_synth_joined_b",
        "source": "r3_deepseek_algo_unit",
        "system": "You are a Swift assistant.",
        "user": "Aggregate solar flux adjustments across independent telemetry windows.",
        "assistant": (
            "```swift\nfunc solarWindowTotal(_ firstVal: Int, _ secondVal: Int, _ thirdVal: Int) -> Int {\n"
            "    let gammaPulseRate = firstVal + 13\n"
            "    let epsilonWaveShift = secondVal + 19\n"
            "    let zetaFluxStep = thirdVal + 23\n"
            "    let solarGuardAlpha = firstVal * 7\n"
            "    let solarGuardBeta = secondVal * 11\n"
            "    let solarGuardGamma = thirdVal * 13\n"
            f"    {part_a}\n"
            "    return alphaBeaconDelta + solarGuardAlpha + solarGuardBeta + solarGuardGamma\n"
            "}\n```"
        ),
        "verified": "compile_and_test",
    }
    v3_rl = {
        "id": "r3_synth_joined_b",
        "source": "r3_deepseek_algo_unit",
        "system": "You are a Swift assistant.",
        "user": v3_sft["user"],
        "context": "",
        "tests": (
            "let solarProbeAlpha = solarWindowTotal(2, 3, 4)\n"
            "let solarProbeBeta = solarWindowTotal(5, 6, 7)\n"
            "let solarProbeGamma = solarWindowTotal(8, 9, 10)\n"
            "let thetaDriftCount = solarProbeAlpha + solarProbeBeta\n"
            "let kappaPhaseOffset = solarProbeGamma + 31\n"
            "let lambdaSignalFloor = 1\n"
            f"{part_b}\n"
            "assert(solarProbeGamma > solarProbeAlpha)\n"
        ),
    }
    clean_sft = {
        "id": "r3_synth_clean_c",
        "source": "r3_deepseek_algo_unit",
        "system": "You are a Swift assistant.",
        "user": "Tally clockwise glyph rotations recorded by a lighthouse lens controller.",
        "assistant": (
            "```swift\nfunc glyphRotationTally(_ turns: [Int]) -> Int {\n"
            "    var lensTotal = 0\n"
            "    for quarterTurn in turns where quarterTurn > 0 { lensTotal += quarterTurn }\n"
            "    return lensTotal\n"
            "}\n```"
        ),
        "verified": "compile_and_test",
    }
    clean_rl = {
        "id": "r3_synth_clean_c",
        "source": "r3_deepseek_algo_unit",
        "system": "You are a Swift assistant.",
        "user": clean_sft["user"],
        "context": "",
        "tests": "assert(glyphRotationTally([1, -2, 3]) == 4)\nassert(glyphRotationTally([]) == 0)\n",
    }
    return {
        "r4_sft": r4_sft, "r4_rl": r4_rl, "v3_sft": v3_sft, "v3_rl": v3_rl,
        "clean_sft": clean_sft, "clean_rl": clean_rl,
    }


class TestJoinedViewSurvivesDeepSeekIdDrift(unittest.TestCase):
    """A renamed/suffixed DeepSeek ID on either side of an SFT/RL pair must not hide a
    joined-only exposure of a surviving Round 4 family (false clearance regression)."""

    def _audit(self, d: Path, rows: dict[str, Any], sft_train, rl_problems) -> dict[str, Any]:
        exp_counts = _rewrite_export_and_report(d, sft_train, [rows["clean_sft"]], rl_problems)
        return audit_historical_v3_exposure(
            d,
            r4_sft_rows=[rows["r4_sft"]],
            r4_rl_rows=[rows["r4_rl"]],
            r4_blocked_family_ids=set(),
            expected_r4_pair_count=1,
            expected_counts=exp_counts,
            pinned_v3_sft_rows=[rows["v3_sft"], rows["clean_sft"]],
            pinned_v3_rl_rows=[rows["v3_rl"], rows["clean_rl"]],
            expected_pinned_v3_count=2,
        )

    def test_id_drift_on_either_side_cannot_hide_joined_only_exposure(self) -> None:
        rows = _joined_only_audit_rows()
        drifted_sft = {**rows["v3_sft"], "id": "r3_synth_joined_b_w2"}
        drifted_rl = {**rows["v3_rl"], "id": "r3_synth_joined_b_w2"}
        variants = {
            "exact_ids_control": ([rows["v3_sft"]], [rows["v3_rl"], rows["clean_rl"]]),
            "sft_id_drift": ([drifted_sft], [rows["v3_rl"], rows["clean_rl"]]),
            "rl_id_drift": ([rows["v3_sft"]], [drifted_rl, rows["clean_rl"]]),
        }
        for name, (sft_train, rl_problems) in variants.items():
            with self.subTest(variant=name), tempfile.TemporaryDirectory() as td:
                res = self._audit(Path(td), rows, sft_train, rl_problems)
                self.assertTrue(res["coverage_valid"], res.get("coverage_issues"))
                # Joined-only: no single-view overlap may be what catches it
                counts = res["historical_round4_overlap_counts"]
                self.assertEqual(
                    (counts["sft_train"], counts["sft_val"], counts["rl_problems"]), (0, 0, 0)
                )
                self.assertGreaterEqual(counts["joined_deepseek"], 1)
                self.assertEqual(res["status"], "blocked")
                self.assertFalse(res["clearance_granted"])
                self.assertEqual(
                    res["affected_round4_families"]["newly_affected_surviving_family_ids"],
                    ["fam_r4_synth_joined_1"],
                )


if __name__ == "__main__":
    unittest.main()
