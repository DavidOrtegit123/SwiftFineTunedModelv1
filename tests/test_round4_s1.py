"""Comprehensive offline tests for Round 4 §1 split manifest, family dedup,
leakage guards, and frozen evaluation configuration.
"""

from __future__ import annotations

import copy
import json
import random
import tempfile
import unittest
from pathlib import Path

from data_gen.dedup import (
    BASELINE_PROMPTS_PATH,
    HUMANEVAL_PATH,
    SWIFTEVAL_PATH,
    CorpusDedupIndex,
    HeldOutDedup,
)
from data_gen.round4_split import (
    DEFAULT_PRIOR_V3_FILES,
    DEFAULT_PUBLIC_EVAL_FILES,
    LeakageError,
    SealedEvalLockedError,
    SplitManifestError,
    assign_family_splits,
    audit_round4_splits,
    cluster_candidate_families,
    create_scaffold_manifest,
    populate_and_freeze_manifest,
    route_augmented_records,
    verify_manifest_integrity,
)
from eval.round4_eval import (
    EvalConfigError,
    assert_split_allowed_for_scoring,
    build_frozen_eval_config,
    compare_private_dev_reports,
    leave_one_family_out_sensitivity,
    paired_bootstrap_pp,
    select_best_candidate,
    summarize_task_outcomes,
    verify_eval_config,
)
from scripts.augment_context_splits import extract_context_split
from scripts.colab_round2_data import format_context_prompt

REPO = Path(__file__).resolve().parents[1]


def _make_novel_record(
    idx: int,
    *,
    track: str = "algo_unit",
    category: str = "TopicA",
    family_id: str = "",
    repaired: bool = False,
    independently_verified: bool = True,
) -> dict:
    """Create a synthetic, self-contained, distinct Swift task fixture for testing.

    Uses unique per-index domain vocabulary so distinct indices represent genuinely
    distinct task families (never sharing template prompt/code n-grams).
    """
    w = [f"tok{idx:04d}k{j}" for j in range(12)]
    w_a, w_b, w_c, w_d = w[0], w[1], w[2], w[3]
    token = f"Zeta{idx:04d}Kestrel"

    if track == "context_unit":
        ctx = (
            f"protocol {token}Policy {{\n"
            f"    func assess{token}(_{w_a}: Int, {w_b}: Int) -> Bool\n"
            f"}}\n"
            f"enum {token}Verdict: Equatable {{ case {w_c}(Int), {w_d} }}"
        )
        entry = f"struct {token}Gate: {token}Policy"
        task = (
            f"Build `{token}Gate` in {category} covering {w[4]} {w[5]} {w[6]} {w[7]} "
            f"with {w[8]} {w[9]} {w[10]} {w[11]} telemetry rules."
        )
        user = format_context_prompt(task, ctx, entry)
        sol = (
            f"struct {token}Gate: {token}Policy {{\n"
            f"    let {w_a}Bias: Int = {idx + 5}\n"
            f"    func assess{token}(_{w_a}: Int, {w_b}: Int) -> Bool {{\n"
            f"        let {w_c}Score = {w_a} + {w_a}Bias\n"
            f"        return {w_c}Score <= {w_b} * 2\n"
            f"    }}\n"
            f"    func decide{token}(_{w_a}: Int, {w_b}: Int) -> {token}Verdict {{\n"
            f"        return assess{token}(_{w_a}: {w_a}, {w_b}: {w_b}) ? .{w_c}({w_b} - {w_a}) : .{w_d}\n"
            f"    }}\n"
            f"}}"
        )
        tests = (
            f"let g{idx} = {token}Gate()\n"
            f"assert(g{idx}.assess{token}(_{w_a}: 1, {w_b}: {idx + 10}) == true)\n"
            f"assert(g{idx}.decide{token}(_{w_a}: 99999, {w_b}: 1) == .{w_d})"
        )
    else:
        ctx = ""
        entry = f"func compute{token}(_{w_a}: [Int], {w_b}: Int) -> Int"
        user = (
            "Write a Swift function for the following task.\n\n"
            f"Task: Author `compute{token}` in {category} processing {w[4]} {w[5]} {w[6]} {w[7]} "
            f"and {w[8]} {w[9]} {w[10]} {w[11]} numeric streams.\n\n"
            f"Implement this function:\n```swift\n{entry}\n```\n\n"
            "Return only the complete Swift implementation in a single ```swift code block. "
            "Do not include tests, example usage, or a main function."
        )
        sol = (
            f"func compute{token}(_{w_a}: [Int], {w_b}: Int) -> Int {{\n"
            f"    guard {w_b} > 0 else {{ return -{idx + 1} }}\n"
            f"    var {w_c}Total = {idx * 13 + 7}\n"
            f"    for ({w_d}Pos, {w_a}Val) in {w_a}.enumerated() where {w_d}Pos % {w_b} == 0 {{\n"
            f"        {w_c}Total += {w_a}Val * ({w_d}Pos + 2)\n"
            f"    }}\n"
            f"    return {w_c}Total\n"
            f"}}"
        )
        tests = (
            f"assert(compute{token}(_{w_a}: [], {w_b}: 1) == {idx * 13 + 7})\n"
            f"assert(compute{token}(_{w_a}: [3, 4, 5], {w_b}: 2) == {idx * 13 + 7 + 3 * 2 + 5 * 4})"
        )

    rec = {
        "id": f"r4_{'ctx' if track == 'context_unit' else 'algo'}_{idx:04d}",
        "track": track,
        "category": category,
        "source": f"r4_synth_{track}",
        "user": user,
        "context": ctx,
        "entrypoint": entry,
        "assistant": f"```swift\n{sol}\n```",
        "tests": tests,
        "repaired": repaired,
        "independently_verified": independently_verified,
    }
    if family_id:
        rec["family_id"] = family_id
    return rec


class TestFailClosedPublicDedup(unittest.TestCase):
    def setUp(self) -> None:
        self.dedup = HeldOutDedup(require_files=True)

    def test_catches_all_three_public_eval_files(self) -> None:
        self.assertEqual(self.dedup.source_counts["swifteval"], 28)
        self.assertEqual(self.dedup.source_counts["humaneval_swift"], 158)
        self.assertEqual(self.dedup.source_counts["baseline_prompts"], 183)

        with open(BASELINE_PROMPTS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                contam, reason = self.dedup.check(r["user"])
                self.assertTrue(contam, msg=f"Missed baseline prompt {r['benchmark']}:{r['problem_id']}")
                self.assertTrue(reason)

    def test_fails_closed_on_missing_or_empty_public_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "does_not_exist.jsonl"
            with self.assertRaises(FileNotFoundError):
                HeldOutDedup(baseline_prompts_path=missing, require_files=True)
            with self.assertRaises(FileNotFoundError):
                HeldOutDedup(swifteval_path=missing, require_files=True)
            with self.assertRaises(FileNotFoundError):
                HeldOutDedup(humaneval_path=missing, require_files=True)

            empty = Path(td) / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                HeldOutDedup(baseline_prompts_path=empty, require_files=True)

    def test_catches_snake_to_camelcase_and_response_only_leakage(self) -> None:
        # camelCase rename of HumanEval's `has_close_elements` & `separate_paren_groups`
        c1, r1 = self.dedup.check(
            "Write a Swift helper.",
            "func hasCloseElements(_ numbers: [Double], _ threshold: Double) -> Bool { return false }",
        )
        self.assertTrue(c1, msg="Failed to catch camelCase evasion of has_close_elements")
        self.assertIn("canonical_identifier_match", r1)

        c2, r2 = self.dedup.check(
            "Write a Swift helper.",
            "func separateParenGroups(_ parenString: String) -> [String] { return [] }",
        )
        self.assertTrue(c2, msg="Failed to catch camelCase evasion of separate_paren_groups")
        self.assertIn("canonical_identifier_match", r2)

        # Paraphrased prompt, but SwiftEval context leaked into context/response
        se_first = json.loads(SWIFTEVAL_PATH.read_text(encoding="utf-8").splitlines()[0])
        c3, r3 = self.dedup.check(
            "Build a custom parser.",
            "",
            context=se_first["context"],
        )
        self.assertTrue(c3, msg="Failed to catch context-only leakage from SwiftEval")
        self.assertTrue(r3)

    def test_allows_clean_boilerplate_wrapped_novel_tasks(self) -> None:
        for i in range(10):
            rec = _make_novel_record(i, track="context_unit" if i % 2 == 0 else "algo_unit")
            c, reason = self.dedup.check(
                rec["user"], rec["assistant"], context=rec["context"], tests=rec["tests"]
            )
            self.assertFalse(c, msg=f"False positive on clean novel record {i}: {reason}")


class TestDeterministicStratifiedAssignment(unittest.TestCase):
    def test_permutation_invariant_and_stratified_quotas(self) -> None:
        cats_ctx = ["Protocols", "Codable", "Optionals"]
        cats_alg = ["Graphs", "DP", "Strings"]
        records = []
        idx = 1
        for c in cats_ctx:
            for _ in range(50):
                records.append(_make_novel_record(idx, track="context_unit", category=c))
                idx += 1
        for c in cats_alg:
            for _ in range(50):
                records.append(_make_novel_record(idx, track="algo_unit", category=c))
                idx += 1

        fams_a = cluster_candidate_families(records)
        assign_a, stats_a = assign_family_splits(fams_a, private_dev_target=100, sealed_test_target=100)

        self.assertEqual(stats_a["split_counts"], {"private_dev": 100, "sealed_test": 100, "train": 100})
        self.assertFalse(stats_a["low_yield_warning"])

        # Check 50/50 track balance in both holdouts
        dev_tracks = {tr: 0 for tr in ("context_unit", "algo_unit")}
        sealed_tracks = {tr: 0 for tr in ("context_unit", "algo_unit")}
        for f in fams_a:
            sp = assign_a[f["family_id"]]
            if sp == "private_dev":
                dev_tracks[f["track"]] += 1
            elif sp == "sealed_test":
                sealed_tracks[f["track"]] += 1
        self.assertEqual(dev_tracks, {"context_unit": 50, "algo_unit": 50})
        self.assertEqual(sealed_tracks, {"context_unit": 50, "algo_unit": 50})

        # Shuffled orders must yield identical family IDs and split assignments
        for seed in (7, 99, 2026):
            shuffled = list(records)
            random.Random(seed).shuffle(shuffled)
            fams_b = cluster_candidate_families(shuffled)
            assign_b, stats_b = assign_family_splits(fams_b, private_dev_target=100, sealed_test_target=100)
            self.assertEqual(assign_a, assign_b)
            self.assertEqual(stats_a["stratum_counts"], stats_b["stratum_counts"])

    def test_low_yield_protects_holdouts_and_excludes_repaired_from_holdouts(self) -> None:
        records = []
        for i in range(1, 121):
            tr = "context_unit" if i % 2 == 0 else "algo_unit"
            records.append(_make_novel_record(i, track=tr, category="Cat1"))
        # Add 20 repaired tasks (must NEVER enter private_dev or sealed_test)
        for i in range(121, 141):
            records.append(_make_novel_record(i, track="algo_unit", category="Cat1", repaired=True))

        fams = cluster_candidate_families(records)
        assign, stats = assign_family_splits(fams, private_dev_target=100, sealed_test_target=100)

        # All 120 clean families reserved for holdouts (60 dev, 60 sealed); 20 repaired go to train
        self.assertEqual(stats["split_counts"]["private_dev"], 60)
        self.assertEqual(stats["split_counts"]["sealed_test"], 60)
        self.assertEqual(stats["split_counts"]["train"], 20)
        self.assertTrue(stats["low_yield_warning"])

        for f in fams:
            if not f["eligible_for_holdout"]:
                self.assertEqual(assign[f["family_id"]], "train")


class TestFamilyClusteringAndLeakageGuards(unittest.TestCase):
    def setUp(self) -> None:
        self.scaffold = create_scaffold_manifest(
            quotas={"private_dev_target": 6, "sealed_test_target": 6},
            require_files=True,
        )

    def _build_populated_fixture(self):
        candidates = []
        for i in range(1, 19):
            tr = "context_unit" if i <= 9 else "algo_unit"
            cat = f"Cat{(i % 3) + 1}"
            candidates.append(_make_novel_record(i, track=tr, category=cat))
        return populate_and_freeze_manifest(self.scaffold, candidates, require_files=True)

    def test_variants_repairs_context_splits_and_weighted_copies_enforce_family_isolation(self) -> None:
        # 1. Include an explicit variant (_v2) AND a renamed content-paraphrase variant before splitting
        candidates = [_make_novel_record(i, track="context_unit" if i <= 9 else "algo_unit", category="Cat1") for i in range(1, 19)]

        base = candidates[0]
        # Variant A: suffix _v2
        var_suffix = copy.deepcopy(base)
        var_suffix["id"] = base["id"] + "_v2"
        # Variant B: completely new ID, slightly paraphrased prompt, same code/entrypoint
        var_renamed = copy.deepcopy(base)
        var_renamed["id"] = "completely_unrelated_id_999"
        var_renamed["user"] = var_renamed["user"].replace("telemetry", "metrics")

        candidates.extend([var_suffix, var_renamed])
        frozen, split_records = populate_and_freeze_manifest(self.scaffold, candidates, require_files=True)

        # All 3 members must cluster into ONE family in the frozen manifest
        matching_fams = [
            (fid, meta)
            for fid, meta in frozen["families"].items()
            if base["id"] in meta["member_ids"]
        ]
        self.assertEqual(len(matching_fams), 1)
        base_fid, base_meta = matching_fams[0]
        self.assertEqual(set(base_meta["member_ids"]), {base["id"], var_suffix["id"], var_renamed["id"]})
        if base_meta["split"] in ("private_dev", "sealed_test"):
            # Holdouts retain strictly 1 canonical task per family, and suppressed variants
            # are permanently blocked from training!
            self.assertEqual(
                sum(1 for r in split_records[base_meta["split"]] if r["family_id"] == base_fid),
                1,
            )
            with self.assertRaises(LeakageError):
                route_augmented_records(
                    frozen,
                    [var_renamed],
                    purpose="sft_train",
                    holdout_records=split_records["private_dev"] + split_records["sealed_test"],
                    require_files=True,
                )
        else:
            self.assertEqual(
                sum(1 for r in split_records["train"] if r["family_id"] == base_fid),
                3,
            )

        # 2. Pick one train family and one holdout (private_dev) family
        train_rec = split_records["train"][0]
        dev_rec = split_records["private_dev"][0]
        sealed_rec = split_records["sealed_test"][0]
        holdouts = split_records["private_dev"] + split_records["sealed_test"]

        # 2a. Train repair (distinct repaired code) + weighted copy (exact duplicate) are permitted in train
        train_repair = copy.deepcopy(train_rec)
        train_repair["id"] = train_rec["id"] + "_repair1"
        train_repair["assistant"] = train_repair["assistant"].replace("return", "let _repairedCheck = true\n        _ = _repairedCheck\n        return", 1)
        train_repair["derivation_kind"] = "repair"
        train_copy = copy.deepcopy(train_rec)
        train_copy["derivation_kind"] = "weighted_copy"

        routed_train = route_augmented_records(
            frozen,
            [train_rec, train_repair, train_copy],
            purpose="sft_train",
            holdout_records=holdouts,
            require_files=True,
        )
        self.assertEqual(len(routed_train), 3)

        # 2b. Full audit passes with train weighted copies & repairs, 0 cross-split violations
        clean_report = audit_round4_splits(
            manifest=frozen,
            splits={
                "train_sft": routed_train,
                "train_rl": [train_rec],
                "private_dev": split_records["private_dev"],
                "sealed_test": split_records["sealed_test"],
            },
            require_files=True,
            fail_closed=True,
            audit_prior_v3_against_public=False,
        )
        self.assertTrue(clean_report["passed"])
        self.assertEqual(clean_report["round4_splits"]["train_sft"]["intra_bucket_weighted_copies"], 1)

        # 2c. Holdout repair with family_id STRIPPED & ID renamed MUST FAIL CLOSED
        sneaky_repair = copy.deepcopy(dev_rec)
        sneaky_repair.pop("family_id", None)
        sneaky_repair.pop("split", None)
        sneaky_repair["id"] = "disguised_repair_777"
        sneaky_repair["assistant"] = sneaky_repair["assistant"].replace("return", "// repaired\n        return")
        with self.assertRaises(LeakageError):
            route_augmented_records(
                frozen,
                [sneaky_repair],
                purpose="repair_train",
                holdout_records=holdouts,
                require_files=True,
            )

        # 2d. Holdout family in RL, calibration, or teacher_prompt MUST FAIL CLOSED
        for forbidden_purpose in ("rl_train", "calibration", "teacher_prompt", "sft_train"):
            with self.assertRaises(LeakageError):
                route_augmented_records(
                    frozen,
                    [sealed_rec],
                    purpose=forbidden_purpose,
                    holdout_records=holdouts,
                    require_files=True,
                )

        # 2e. Real `extract_context_split` derived from a holdout family (even with lineage stripped!) MUST FAIL CLOSED
        ctx_dev = next((r for r in holdouts if r["track"] == "context_unit"), None)
        self.assertIsNotNone(ctx_dev)
        # Combine context + solution to mimic a multi-declaration Swift file split by extract_context_split
        full_code = ctx_dev["context"] + "\n\n" + ctx_dev["assistant"].replace("```swift\n", "").replace("\n```", "")
        split_res = extract_context_split("Rewritten unrelated summary text for testing context split", full_code)
        self.assertIsNotNone(split_res, msg="extract_context_split should parse test context fixture")
        task_s, ctx_s, entry_s, sol_s = split_res
        sneaky_ctx_split = {
            "id": "auto_split_disguised_001",
            "source": "auto_context_split",
            "user": format_context_prompt(task_s, ctx_s, entry_s),
            "assistant": f"```swift\n{sol_s}\n```",
        }
        with self.assertRaises(LeakageError):
            route_augmented_records(
                frozen,
                [sneaky_ctx_split],
                purpose="context_split_train",
                holdout_records=holdouts,
                require_files=True,
            )

        # Also caught by audit_round4_splits even if someone bypassed route_augmented_records
        with self.assertRaises(LeakageError):
            audit_round4_splits(
                manifest=frozen,
                splits={
                    "train_sft": [train_rec, sneaky_ctx_split],
                    "private_dev": split_records["private_dev"],
                    "sealed_test": split_records["sealed_test"],
                },
                require_files=True,
                fail_closed=True,
                audit_prior_v3_against_public=False,
            )

    def test_rejects_collisions_with_real_v3_sft_rl_and_all_public_files(self) -> None:
        v3_sft_sample = json.loads(
            DEFAULT_PRIOR_V3_FILES["v3_deepseek_sft"].read_text(encoding="utf-8").splitlines()[0]
        )
        v3_rl_sample = json.loads(
            DEFAULT_PRIOR_V3_FILES["v3_deepseek_rl"].read_text(encoding="utf-8").splitlines()[1]
        )
        se_sample = json.loads(SWIFTEVAL_PATH.read_text(encoding="utf-8").splitlines()[0])
        he_sample = json.loads(HUMANEVAL_PATH.read_text(encoding="utf-8").splitlines()[0])
        bp_sample = json.loads(BASELINE_PROMPTS_PATH.read_text(encoding="utf-8").splitlines()[0])

        # Disguise IDs so only content/family dedup catches them
        leaked_v3_sft = dict(v3_sft_sample, id="fake_new_v3_sft")
        leaked_v3_rl = dict(v3_rl_sample, id="fake_new_v3_rl")
        leaked_se = {"id": "fake_se", "user": se_sample["query"], "context": se_sample["context"], "assistant": "```swift\nfunc x(){}\n```"}
        leaked_he = {"id": "fake_he", "user": he_sample["prompt"], "assistant": "```swift\nfunc x(){}\n```"}
        leaked_bp = {"id": "fake_bp", "user": bp_sample["user"], "assistant": "```swift\nfunc x(){}\n```"}

        clean = [_make_novel_record(i, track="algo_unit", category="Cat1") for i in range(1, 7)]
        frozen, _ = populate_and_freeze_manifest(
            self.scaffold,
            clean + [leaked_v3_sft, leaked_v3_rl, leaked_se, leaked_he, leaked_bp],
            require_files=True,
        )
        pop = frozen["population_report"]
        self.assertEqual(pop["rejected_public_eval"], 3)
        self.assertEqual(pop["rejected_prior_v3"], 2)
        self.assertEqual(pop["clean_candidates"], 6)

    def test_freeze_before_augmentation_tamper_and_sealed_lock(self) -> None:
        rec = _make_novel_record(500, track="algo_unit", category="Cat1")
        # 1. Unfrozen scaffold MUST refuse augmentation routing
        with self.assertRaises(SplitManifestError):
            route_augmented_records(self.scaffold, [rec], purpose="sft_train", require_files=True)

        frozen, split_records = self._build_populated_fixture()

        # 2. Tampering with manifest fails hash check
        tampered = copy.deepcopy(frozen)
        tampered["assignment_rules"]["salt"] = "tampered-salt"
        with self.assertRaises(SplitManifestError):
            verify_manifest_integrity(tampered, verify_reference_files=False)

        # 3. Sealed test access fails closed while sealed_eval_locked=True
        with self.assertRaises(SealedEvalLockedError):
            route_augmented_records(
                frozen,
                split_records["sealed_test"],
                purpose="sealed_test_eval",
                require_files=True,
            )

        # 4. Missing prior v3 reference file fails closed
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                audit_round4_splits(
                    prior_v3_files={"v3_deepseek_sft": Path(td) / "missing.jsonl"},
                    require_files=True,
                    fail_closed=True,
                )


class TestFrozenEvalConfigAndGuards(unittest.TestCase):
    def test_on_disk_frozen_artifacts_verify_cleanly(self) -> None:
        cfg_path = REPO / "configs/round4_eval_config.json"
        man_path = REPO / "configs/round4_split_manifest.json"
        rep_path = REPO / "results/round4_s1_overlap_report.json"
        self.assertTrue(cfg_path.exists())
        self.assertTrue(man_path.exists())
        self.assertTrue(rep_path.exists())

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        man = json.loads(man_path.read_text(encoding="utf-8"))
        rep = json.loads(rep_path.read_text(encoding="utf-8"))

        verify_eval_config(cfg, require_sealed_locked=True)
        verify_manifest_integrity(man, verify_reference_files=True, repo_root=REPO)
        self.assertEqual(man["eval_config"]["config_hash"], cfg["config_hash"])
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["violation_count"], 0)
        self.assertEqual(rep["public_eval_reference"]["counts"], {"baseline_prompts": 183, "humaneval_swift": 158, "swifteval": 28})

    def test_eval_config_rejects_seed_overlap_tamper_and_sealed_scoring(self) -> None:
        cfg = build_frozen_eval_config()
        verify_eval_config(cfg, require_sealed_locked=True)

        # Sealed test scoring is fail-closed blocked
        with self.assertRaises(SealedEvalLockedError):
            assert_split_allowed_for_scoring("sealed_test", cfg)
        with self.assertRaises(SealedEvalLockedError):
            summarize_task_outcomes([], eval_config=cfg, tag="bad", split_name="sealed_test")

        # Tampered hash fails
        bad_hash = copy.deepcopy(cfg)
        bad_hash["decoding"]["private_dev"]["temperature"] = 0.8
        with self.assertRaises(EvalConfigError):
            verify_eval_config(bad_hash)

        # Overlapping training & decoding seeds fails even with recomputed hash
        from eval.round4_eval import compute_eval_config_hash

        bad_seeds = copy.deepcopy(cfg)
        bad_seeds["seeds"]["decoding_seeds"] = [42, 202]
        bad_seeds["decoding"]["private_dev"]["seeds"] = [42, 202]
        bad_seeds["config_hash"] = compute_eval_config_hash(bad_seeds)
        with self.assertRaises(EvalConfigError):
            verify_eval_config(bad_seeds)

    def test_selection_bootstrap_and_family_sensitivity(self) -> None:
        cfg = build_frozen_eval_config()

        def _make_outcomes(ctx_pass_flags: list[bool], ctx_comp_flags: list[bool], algo_pass_flags: list[bool]) -> list[dict]:
            rows = []
            for seed in (101, 202):
                for i, (p, c) in enumerate(zip(ctx_pass_flags, ctx_comp_flags)):
                    rows.append({
                        "task_id": f"ctx_{i}",
                        "family_id": f"fam_ctx_{i}",
                        "track": "context_unit",
                        "category": "Protocols",
                        "seed": seed,
                        "sample_idx": 0,
                        "compiled": c,
                        "passed": p,
                        "status": "pass" if p else ("test_fail" if c else "compile_error"),
                        "error_bucket": "pass" if p else ("test_fail" if c else "type_mismatch"),
                        "gen_tokens": 120,
                    })
                for i, p in enumerate(algo_pass_flags):
                    rows.append({
                        "task_id": f"alg_{i}",
                        "family_id": f"fam_alg_{i}",
                        "track": "algo_unit",
                        "category": "DP",
                        "seed": seed,
                        "sample_idx": 0,
                        "compiled": True,
                        "passed": p,
                        "status": "pass" if p else "test_fail",
                        "error_bucket": "pass" if p else "test_fail",
                        "gen_tokens": 90,
                    })
            return rows

        base_rep = summarize_task_outcomes(
            _make_outcomes([True, False, False, False], [True, True, False, False], [True, True, False, False]),
            eval_config=cfg,
            tag="SwiftCoder-0.5B-RLVR",
            cost_metric=1.0,
        )
        # Candidate A improves across 3 families (robust!)
        cand_a = summarize_task_outcomes(
            _make_outcomes([True, True, True, False], [True, True, True, True], [True, True, True, False]),
            eval_config=cfg,
            tag="r4_cand_a",
            cost_metric=2.0,
        )
        # Candidate B improves ONLY on 1 family -> hinges_on_single_family=True!
        cand_b = summarize_task_outcomes(
            _make_outcomes([True, True, False, False], [True, True, True, False], [True, True, False, False]),
            eval_config=cfg,
            tag="r4_cand_b",
            cost_metric=1.5,
        )

        cmp_a = compare_private_dev_reports(cand_a, base_rep, eval_config=cfg)
        self.assertTrue(cmp_a["promotion_gate_passed"])
        self.assertFalse(cmp_a["leave_one_family_out"]["hinges_on_single_family"])

        cmp_b = compare_private_dev_reports(cand_b, base_rep, eval_config=cfg)
        self.assertTrue(cmp_b["leave_one_family_out"]["hinges_on_single_family"])
        self.assertFalse(cmp_b["promotion_gate_passed"])

        # Deterministic bootstrap check
        b1 = paired_bootstrap_pp(cand_a["overall"]["per_task_pass_rate"], base_rep["overall"]["per_task_pass_rate"], draws=1000)
        b2 = paired_bootstrap_pp(cand_a["overall"]["per_task_pass_rate"], base_rep["overall"]["per_task_pass_rate"], draws=1000)
        self.assertEqual(b1, b2)

        # Tie-breaking: pass@1 -> compile_rate -> cost
        tie_hi_cost = copy.deepcopy(cand_b)
        tie_hi_cost["tag"] = "tie_hi_cost"
        tie_hi_cost["cost_metric"] = 5.0
        tie_lo_cost = copy.deepcopy(cand_b)
        tie_lo_cost["tag"] = "tie_lo_cost"
        tie_lo_cost["cost_metric"] = 0.5
        winner = select_best_candidate([tie_hi_cost, tie_lo_cost])
        self.assertEqual(winner["tag"], "tie_lo_cost")


if __name__ == "__main__":
    unittest.main()
