"""Offline regression tests for Round 4 §2 final context decision, quality gate, and hardening."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from data_gen import round3_deepseek_synth as r3
from data_gen import round4_deepseek_synth as r4s
from data_gen import round4_hardening as h
from data_gen import round4_quality as rq
from data_gen import round4_quality_gate as qg
from data_gen.dedup import CorpusDedupIndex, HeldOutDedup
from data_gen.round4_queue import R4QueueItem
from data_gen.round4_split import cluster_candidate_families


def _synth_row(
    rid: str,
    family_id: str,
    *,
    track: str = "algo_unit",
    eligible: bool = True,
) -> dict:
    return {
        "id": rid,
        "root_id": f"root_{family_id}",
        "root_fingerprint": family_id.replace("fam_", "") + "0" * 48,
        "family_id": family_id,
        "track": track,
        "category": "TestCat",
        "user": f"Task prompt for {rid} in {family_id}",
        "context": "NONE" if track == "algo_unit" else "protocol P {}",
        "assistant": f"func f_{rid}(_ x: Int) -> Int {{ return x }}",
        "tests": f"assert(f_{rid}(1) == 1)",
        "repaired": False,
        "train_only": not eligible,
        "independently_verified": eligible,
        "independent_status": "indep_pass" if eligible else "indep_fail",
        "independent_verifier": "deepseek-flash",
    }


def _dummy_queue_item(seed_id: str = "r4_q2_009999", track: str = "context_unit") -> R4QueueItem:
    return R4QueueItem(
        seed_id=seed_id,
        root_id="root_deadbeefcafebabe",
        family_id="fam_deadbeefcafebabe",
        root_fingerprint="a" * 64,
        queue_version="r4.q2.v1",
        batch_id=7,
        bucket="ctx_decl_protocols_codable" if track == "context_unit" else "algo_boundaries",
        track=track,
        category="Protocols, Associated Types & Scope",
        difficulty="medium",
        model="deepseek-flash",
        operation="test hardening operation",
        input_structure="test input",
        behavioral_contract="test contract",
        created_utc="2026-12-12T00:00:00+00:00",
    )


class TestFinalDecisionAndTrackMinimum(unittest.TestCase):
    def test_track_surplus_cannot_hide_other_track_shortfall(self):
        """Independent track check: 150 algo + 99 context must still fail track_minimum_met."""
        rows = [
            _synth_row(f"a_{i}", f"fam_a{i:015d}", track="algo_unit", eligible=True)
            for i in range(150)
        ] + [
            _synth_row(f"c_{i}", f"fam_c{i:015d}", track="context_unit", eligible=True)
            for i in range(99)
        ]
        fams = cluster_candidate_families(rows, strict_lineage=True)
        _, summary = rq.review_families(fams, [])
        self.assertEqual(summary["eligible"], {"algo_unit": 150, "context_unit": 99})
        self.assertEqual(summary["deficits"], {"algo_unit": 0, "context_unit": 1})
        self.assertFalse(summary["track_minimum_met"])

        # Missing required flag in strict lineage must fail closed
        bad = copy.deepcopy(rows[0])
        del bad["independently_verified"]
        with self.assertRaises(Exception):
            cluster_candidate_families([bad], strict_lineage=True)

    def test_final_context_decision_tampering_fails_closed(self):
        if not (h.BASE / "checkpoint6_context_audit/sha256.json").exists():
            self.skipTest("Local checkpoint6_context_audit required")

        layers = h._load_all_base_layers(base=h.BASE)
        orig_json = json.loads(h.CONTEXT_DECISION_FILE.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad_decision.json"
            # Tampering changes SHA-256 -> fails closed immediately
            mod = copy.deepcopy(orig_json)
            mod["decisions"]["exclude"].pop()
            bad_path.write_text(json.dumps(mod), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                h.validate_context_final_decision(
                    layers["target_106"],
                    layers["screen_106"],
                    layers["orig_ctx_decs"],
                    decision_path=bad_path,
                    base=h.BASE,
                )

            # Even if hash pin is bypassed in unit test, structural checks fail closed on
            # missing, duplicate, conflicting, or stale records
            with mock.patch.object(h, "CONTEXT_DECISION_FILE_SHA256", new=h.file_sha256(bad_path)):
                with self.assertRaisesRegex(ValueError, "do not match 58 original"):
                    h.validate_context_final_decision(
                        layers["target_106"],
                        layers["screen_106"],
                        layers["orig_ctx_decs"],
                        decision_path=bad_path,
                        base=h.BASE,
                    )

            # Conflicting ID in both exclude and quarantine fails closed
            conflict = copy.deepcopy(orig_json)
            conflict["decisions"]["quarantine"].append(conflict["decisions"]["exclude"][0])
            bad_path.write_text(json.dumps(conflict), encoding="utf-8")
            with mock.patch.object(h, "CONTEXT_DECISION_FILE_SHA256", new=h.file_sha256(bad_path)):
                with self.assertRaisesRegex(ValueError, "Conflicting IDs"):
                    h.validate_context_final_decision(
                        layers["target_106"],
                        layers["screen_106"],
                        layers["orig_ctx_decs"],
                        decision_path=bad_path,
                        base=h.BASE,
                    )

            # Stale source_sha256 on override fails closed
            stale = copy.deepcopy(orig_json)
            stale["overrides"][0]["source_sha256"] = "0" * 64
            bad_path.write_text(json.dumps(stale), encoding="utf-8")
            with mock.patch.object(h, "CONTEXT_DECISION_FILE_SHA256", new=h.file_sha256(bad_path)):
                with self.assertRaisesRegex(ValueError, "override validation failed"):
                    h.validate_context_final_decision(
                        layers["target_106"],
                        layers["screen_106"],
                        layers["orig_ctx_decs"],
                        decision_path=bad_path,
                        base=h.BASE,
                    )


class TestRevisedPromptsAndOfflineQualityGate(unittest.TestCase):
    def test_revised_r4_prompts_preserve_round3_and_require_contracts(self):
        self.assertNotEqual(qg.R4_TRACK_A_SYSTEM_PROMPT, r3.TRACK_A_SYSTEM_PROMPT)
        self.assertNotEqual(qg.R4_TRACK_B_SYSTEM_PROMPT, r3.TRACK_B_SYSTEM_PROMPT)
        for keyword in ("initializer", "default", "precedence", "overflow", "ENTRYPOINT", "assertionFailure"):
            self.assertIn(keyword.lower(), qg.R4_TRACK_A_SYSTEM_PROMPT.lower())
        for keyword in ("overflow", "ENTRYPOINT", "assertionFailure"):
            self.assertIn(keyword.lower(), qg.R4_TRACK_B_SYSTEM_PROMPT.lower())

    def test_negative_controls_supplied_helpers_and_declared_defaults_pass(self):
        # Negative control 1: legitimate supplied helper struct with body in CONTEXT + declared default in protocol
        ctx = """
struct HelperCalc {
    static func clamp(_ x: Int, limit: Int) -> Int {
        return x > limit ? limit : x
    }
}
enum LimitError: Error, Equatable {
    case negativeLimit
}
protocol QuotaChecking {
    init(limit: Int, strict: Bool = false) throws
    func allow(_ amount: Int) -> Bool
}
""".strip()
        task = (
            "Implement `QuotaChecker` conforming to `QuotaChecking`. "
            "Throw `LimitError.negativeLimit` if `limit < 0`. Use `HelperCalc` if helpful. "
            "Assume all inputs are small non-negative integers (0 <= amount <= 1000)."
        )
        entry = "struct QuotaChecker: QuotaChecking"
        sol = """
struct QuotaChecker: QuotaChecking {
    let limit: Int
    let strict: Bool
    init(limit: Int, strict: Bool = false) throws {
        guard limit >= 0 else { throw LimitError.negativeLimit }
        self.limit = limit
        self.strict = strict
    }
    func allow(_ amount: Int) -> Bool {
        strict ? amount < limit : amount <= limit
    }
}
""".strip()
        tests = """
let q1 = try! QuotaChecker(limit: 10)
assert(q1.allow(10))
let q2 = try! QuotaChecker(limit: 10, strict: true)
assert(!q2.allow(10))
do {
    _ = try QuotaChecker(limit: -1)
    assertionFailure("Expected negativeLimit")
} catch let e as LimitError {
    assert(e == .negativeLimit)
} catch {
    assertionFailure("Unexpected error")
}
""".strip()
        res = qg.check_parsed_task(
            track="context_unit",
            task=task,
            context=ctx,
            entrypoint=entry,
            solution=sol,
            tests=tests,
        )
        self.assertEqual(res.status, "pass", f"Unexpected findings on negative control: {res.findings}")

    def test_definite_rejections_answer_disclosure_hidden_init_vacuous_and_missing_fail(self):
        # 1. Answer disclosure in ENTRYPOINT
        sol = "struct Box {\n    let x: Int\n    init(x: Int) { self.x = x }\n    func get() -> Int { return x }\n}"
        res_disc = qg.check_parsed_task(
            track="context_unit",
            task="Implement Box.",
            context="protocol P { func get() -> Int }",
            entrypoint=sol,
            solution=sol,
            tests="assert(Box(x: 1).get() == 1)",
        )
        self.assertEqual(res_disc.status, "reject")
        self.assertIn("answer_disclosure", res_disc.defect_classes)

        # 2. Undeclared initializer & undeclared default
        res_init = qg.check_parsed_task(
            track="context_unit",
            task="Implement `Counter` conforming to `Countable`.",
            context="protocol Countable { var count: Int { get } }",
            entrypoint="struct Counter: Countable",
            solution="struct Counter: Countable { let count: Int; init(_ c: Int) { self.count = c } }",
            tests="assert(Counter(5).count == 5)",
        )
        self.assertEqual(res_init.status, "reject")
        self.assertIn("undeclared_initializer", res_init.defect_classes)

        # 3. Vacuous assertion + suspicious index reuse
        res_vac = qg.check_parsed_task(
            track="context_unit",
            task="Implement `Tok`.",
            context="protocol T { func find(_ s: String) -> Range<String.Index> }",
            entrypoint="struct Tok: T",
            solution="struct Tok: T { func find(_ s: String) -> Range<String.Index> { s.startIndex..<s.endIndex } }",
            tests=(
                'let r = Tok().find("abc")\n'
                'assert(r == r)\n'
                'assert(String("xyz"[r.lowerBound..<r.upperBound]) == "a" || true)\n'
            ),
        )
        self.assertEqual(res_vac.status, "reject")
        self.assertIn("vacuous_test", res_vac.defect_classes)

        # 4. Missing failure assertion in do/catch
        res_catch = qg.check_parsed_task(
            track="context_unit",
            task="Implement `Guard` throwing `E.bad` on negative input.",
            context="enum E: Error, Equatable { case bad }\nprotocol G { func check(_ x: Int) throws }",
            entrypoint="struct Guard: G",
            solution="struct Guard: G { func check(_ x: Int) throws { if x < 0 { throw E.bad } } }",
            tests="do { try Guard().check(-1) } catch { assert(error as? E == .bad) }",
        )
        self.assertEqual(res_catch.status, "reject")
        self.assertIn("missing_failure_assertion", res_catch.defect_classes)

    def test_uncertain_case_routed_to_review_not_rejected(self):
        res = qg.check_parsed_task(
            track="algo_unit",
            task="Return the sum of elements in the array.",
            context="NONE",
            entrypoint="func total(_ xs: [Int]) -> Int",
            solution="func total(_ xs: [Int]) -> Int { xs.reduce(0, +) }",
            tests="assert(total([1, 2, 3]) == 6)",
        )
        self.assertEqual(res.status, "review")
        self.assertEqual(res.reject_reasons, [])
        self.assertIn("numeric_overflow", res.defect_classes)

    def test_pipeline_placement_after_dedup_before_docker_and_blind_verify(self):
        """With mocks: dedup runs first, definite gate reject skips Docker+blind, review keeps separate."""
        bad_reply = """
===TASK===
Implement `Counter` conforming to `Countable` to expose a stored integer count for read-only inspection. The count must preserve the exact integer value provided at construction time without clamping.
===CONTEXT===
```swift
protocol Countable {
    var count: Int { get }
}
```
===ENTRYPOINT===
```swift
struct Counter: Countable
```
===SOLUTION===
```swift
struct Counter: Countable {
    let count: Int
    init(_ c: Int) {
        self.count = c
    }
}
```
===TESTS===
```swift
assert(Counter(5).count == 5)
assert(Counter(0).count == 0)
assert(Counter(-3).count == -3)
assert(Counter(42).count == 42)
```
""".strip()

        review_reply = """
===TASK===
Return the sum of all integers in `xs`. For an empty array, return zero. Negative values must be included normally in the running total.
===CONTEXT===
NONE
===ENTRYPOINT===
```swift
func sumAll(_ xs: [Int]) -> Int
```
===SOLUTION===
```swift
func sumAll(_ xs: [Int]) -> Int {
    let total = xs.reduce(0, +)
    return total
}
```
===TESTS===
```swift
assert(sumAll([1, 2, 3]) == 6)
assert(sumAll([]) == 0)
assert(sumAll([-2, 5]) == 3)
assert(sumAll([10]) == 10)
assert(sumAll([-1, -2, -3]) == -6)
```
""".strip()

        class FakeClient:
            def __init__(self, reply_text: str):
                self.reply_text = reply_text
                self.calls: list[dict] = []

            def chat(self, **kwargs):
                self.calls.append(kwargs)
                return self.reply_text, {
                    "cost_usd": 0.0005,
                    "cache_hit_tokens": 0,
                    "cache_miss_tokens": 100,
                    "completion_tokens": 50,
                }

        class FakePublicDedup:
            def check(self, prompt_text: str, code_text: str):
                return False, ""

        class FakeCorpusIndex:
            def __init__(self, hit: bool = False):
                self.hit = hit
                self.added: list[str] = []

            def check_record(self, rec: dict):
                return (True, "dup_mock") if self.hit else (False, "")

            def add_record(self, rec: dict, label: str = ""):
                self.added.append(label)

        # Case 1: Definite gate rejection skips BOTH Docker and blind verification
        with (
            mock.patch.object(r4s, "verify_in_docker_deterministic") as m_docker,
            mock.patch.object(r4s, "run_independent_verification") as m_blind,
        ):
            client = FakeClient(bad_reply)
            out = r4s.process_one_r4_queue_item(
                _dummy_queue_item("r4_q2_009901", "context_unit"),
                client,  # type: ignore[arg-type]
                None,  # type: ignore[arg-type]
                FakePublicDedup(),  # type: ignore[arg-type]
                FakeCorpusIndex(hit=False),  # type: ignore[arg-type]
                FakeCorpusIndex(hit=False),  # type: ignore[arg-type]
                threading.Lock(),
                use_revised_r4_prompts=True,
                enable_quality_gate=True,
            )
            self.assertEqual(out["status"], "quality_gate_rejected")
            self.assertEqual(out["gate_status"], "reject")
            self.assertEqual(out["quality_gate_status"], "reject")
            self.assertTrue(out["quality_gate_reasons"])
            self.assertIn("undeclared_initializer", out["quality_gate_defect_classes"])
            self.assertEqual(client.calls[0]["messages"][0]["content"], qg.R4_TRACK_A_SYSTEM_PROMPT)
            m_docker.assert_not_called()
            m_blind.assert_not_called()

        # Case 1b: Later failure (Docker fail) still persists consistent quality_gate_* fields
        with (
            mock.patch.object(r4s, "verify_in_docker_deterministic", return_value=(False, "test_compile_error", "err")),
            mock.patch.object(r4s, "run_independent_verification") as m_blind,
        ):
            out_fail = r4s.process_one_r4_queue_item(
                _dummy_queue_item("r4_q2_009904", "algo_unit"),
                FakeClient(review_reply),  # type: ignore[arg-type]
                None,  # type: ignore[arg-type]
                FakePublicDedup(),  # type: ignore[arg-type]
                FakeCorpusIndex(hit=False),  # type: ignore[arg-type]
                FakeCorpusIndex(hit=False),  # type: ignore[arg-type]
                threading.Lock(),
                max_repairs=0,
                use_revised_r4_prompts=True,
                enable_quality_gate=True,
            )
            self.assertEqual(out_fail["status"], "test_compile_error")
            self.assertEqual(out_fail["quality_gate_status"], "review")
            self.assertTrue(out_fail["quality_gate_reasons"])
            self.assertIn("numeric_overflow", out_fail["quality_gate_defect_classes"])
            m_blind.assert_not_called()

        # Case 2: Dedup runs BEFORE quality gate, preserving duplicate accounting
        with (
            mock.patch.object(r4s, "verify_in_docker_deterministic") as m_docker,
            mock.patch.object(r4s, "run_independent_verification") as m_blind,
        ):
            out_dup = r4s.process_one_r4_queue_item(
                _dummy_queue_item("r4_q2_009902", "context_unit"),
                FakeClient(bad_reply),  # type: ignore[arg-type]
                None,  # type: ignore[arg-type]
                FakePublicDedup(),  # type: ignore[arg-type]
                FakeCorpusIndex(hit=False),  # type: ignore[arg-type]
                FakeCorpusIndex(hit=True),  # type: ignore[arg-type]
                threading.Lock(),
                enable_quality_gate=True,
            )
            self.assertEqual(out_dup["status"], "dedup_dropped_r4_dup")
            m_docker.assert_not_called()
            m_blind.assert_not_called()

        # Case 3: Uncertain `review` case proceeds, records review status separately, preserves blind inputs
        with (
            mock.patch.object(r4s, "verify_in_docker_deterministic", return_value=(True, "ok", "")) as m_docker,
            mock.patch.object(r4s, "run_independent_verification", return_value=(True, "indep_pass", 0.0002)) as m_blind,
        ):
            r4_idx = FakeCorpusIndex(hit=False)
            out_rev = r4s.process_one_r4_queue_item(
                _dummy_queue_item("r4_q2_009903", "algo_unit"),
                FakeClient(review_reply),  # type: ignore[arg-type]
                None,  # type: ignore[arg-type]
                FakePublicDedup(),  # type: ignore[arg-type]
                FakeCorpusIndex(hit=False),  # type: ignore[arg-type]
                r4_idx,  # type: ignore[arg-type]
                threading.Lock(),
                use_revised_r4_prompts=True,
                enable_quality_gate=True,
            )
            self.assertEqual(out_rev["status"], "pass")
            self.assertEqual(out_rev["quality_gate_status"], "review")
            self.assertIn("numeric_overflow", out_rev["quality_gate_defect_classes"])
            m_docker.assert_called_once()
            m_blind.assert_called_once()
            # Blind verifier receives only sft_user, never teacher solution
            blind_kwargs = m_blind.call_args.kwargs
            self.assertNotIn("reduce(0, +)", blind_kwargs["sft_user"])
            self.assertEqual(r4_idx.added, ["r4_q2_009903"])

    def test_legacy_process_one_r4_seed_normal_and_repair_paths(self):
        """Legacy process_one_r4_seed runs normal and repair paths cleanly without NameError."""
        algo_reply = """
===TASK===
Return double the input integer `x` for any small integer input in `-1000...1000`. Zero returns zero and negative inputs preserve their sign.
===CONTEXT===
NONE
===ENTRYPOINT===
```swift
func dbl(_ x: Int) -> Int
```
===SOLUTION===
```swift
func dbl(_ x: Int) -> Int {
    return x + x
}
```
===TESTS===
```swift
assert(dbl(0) == 0)
assert(dbl(3) == 6)
assert(dbl(-4) == -8)
assert(dbl(10) == 20)
assert(dbl(1) == 2)
```
""".strip()

        class SeqClient:
            def __init__(self, replies: list[str]):
                self.replies = list(replies)
                self.calls = 0

            def chat(self, **kwargs):
                idx = min(self.calls, len(self.replies) - 1)
                self.calls += 1
                return self.replies[idx], {
                    "cost_usd": 0.0004,
                    "cache_hit_tokens": 0,
                    "cache_miss_tokens": 80,
                    "completion_tokens": 40,
                }

        class FakePublicDedup:
            def check(self, prompt_text: str, code_text: str):
                return False, ""

        class FakeCorpusIndex:
            def __init__(self):
                self.added: list[str] = []

            def check_record(self, rec: dict):
                return False, ""

            def add_record(self, rec: dict, label: str = ""):
                self.added.append(label)

        spec = r4s.R4SeedSpec(
            seed_id="r4_b3_9999",
            bucket="algo_boundaries",
            track="algo_unit",
            category="Numeric, Bitwise & Combinatorial Boundaries",
            topic="double an integer",
            difficulty="easy",
            variant=1,
            model="deepseek-flash",
        )

        # Normal path
        with (
            mock.patch.object(r4s, "verify_in_docker_deterministic", return_value=(True, "pass", "")),
            mock.patch.object(r4s, "run_independent_verification", return_value=(True, "indep_pass", 0.0002)),
        ):
            r4_idx = FakeCorpusIndex()
            out_norm = r4s.process_one_r4_seed(
                spec,
                SeqClient([algo_reply]),  # type: ignore[arg-type]
                None,  # type: ignore[arg-type]
                FakePublicDedup(),  # type: ignore[arg-type]
                FakeCorpusIndex(),  # type: ignore[arg-type]
                r4_idx,  # type: ignore[arg-type]
                threading.Lock(),
                max_repairs=1,
                enable_independent_verify=True,
            )
            self.assertEqual(out_norm["status"], "pass")
            self.assertFalse(out_norm["repaired"])
            self.assertTrue(out_norm["independently_verified"])
            self.assertEqual(r4_idx.added, ["r4_b3_9999"])

        # Repair path (first Docker fails, repair succeeds)
        with (
            mock.patch.object(
                r4s,
                "verify_in_docker_deterministic",
                side_effect=[(False, "sol_compile_error", "line 1 error"), (True, "pass", "")],
            ),
            mock.patch.object(r4s, "run_independent_verification") as m_indep,
        ):
            r4_idx2 = FakeCorpusIndex()
            out_rep = r4s.process_one_r4_seed(
                spec,
                SeqClient([algo_reply, algo_reply]),  # type: ignore[arg-type]
                None,  # type: ignore[arg-type]
                FakePublicDedup(),  # type: ignore[arg-type]
                FakeCorpusIndex(),  # type: ignore[arg-type]
                r4_idx2,  # type: ignore[arg-type]
                threading.Lock(),
                max_repairs=1,
                enable_independent_verify=True,
            )
            self.assertEqual(out_rep["status"], "pass")
            self.assertTrue(out_rep["repaired"])
            self.assertTrue(out_rep["repair_attempted"])
            self.assertTrue(out_rep["train_only"])
            self.assertIsNotNone(out_rep["repair_pair"])
            m_indep.assert_not_called()
            self.assertEqual(r4_idx2.added, ["r4_b3_9999"])


class TestEndToEndHardeningVerification(unittest.TestCase):
    def test_verify_all_live_recount_replay_and_probes(self):
        if not (h.HARDENING_DIR / "sha256.json").exists():
            self.skipTest("Local checkpoint6_hardening artifacts required")

        res = h.verify_all()
        self.assertEqual(res["context_final_stats"]["exclude_members"], 54)
        self.assertEqual(res["context_final_stats"]["quarantine_members"], 13)
        self.assertEqual(res["context_final_stats"]["distinct_blocked_families"], 66)

        rec = res["recount"]
        self.assertEqual(rec["final_exclusions_only"]["eligible"], {"algo_unit": 72, "context_unit": 50})
        self.assertEqual(rec["final_exclusions_only"]["families"], 210)
        self.assertEqual(rec["final_exclusions_only"]["rows"], 235)

        self.assertEqual(rec["final_conservative"]["eligible"], {"algo_unit": 72, "context_unit": 38})
        self.assertEqual(rec["final_conservative"]["families"], 198)
        self.assertEqual(rec["final_conservative"]["rows"], 222)
        self.assertEqual(rec["final_conservative"]["excluded_families"], 146)
        self.assertEqual(rec["final_conservative"]["quarantined_families"], 31)
        self.assertEqual(rec["final_conservative"]["deficits"], {"algo_unit": 28, "context_unit": 62})
        self.assertFalse(rec["final_conservative"]["track_minimum_met"])
        self.assertEqual(rec["filtered_conservative_counts"], {"sft": 222, "rl": 222, "repairs": 31})
        self.assertEqual(rec["surviving_38_context_members_sha256"], h.SURVIVING_38_CTX_MEMBERS_SHA256)
        self.assertEqual(rec["surviving_38_context_families_sha256"], h.SURVIVING_38_CTX_FAMILIES_SHA256)

        # Training supply split: 110 holdout-eligible + 88 holdout-ineligible = 198 surviving families
        sup = rec["training_supply_by_track"]
        self.assertEqual(
            sup["algo_unit"]["holdout_eligible_families"] + sup["context_unit"]["holdout_eligible_families"],
            110,
        )
        self.assertEqual(
            sup["algo_unit"]["holdout_ineligible_families"] + sup["context_unit"]["holdout_ineligible_families"],
            88,
        )

        # Docker probes: control 000871 passes 2/2; 000922 and 001063 both trap 2/2
        probes = res["probe_outcomes"]
        self.assertEqual(probes["r4_q2_000871"]["run_status"], "ok")
        self.assertEqual(probes["r4_q2_000871"]["exit_code"], 0)
        self.assertEqual(probes["r4_q2_000922"]["run_status"], "nonzero")
        self.assertEqual(probes["r4_q2_001063"]["run_status"], "nonzero")

    def test_validate_hardening_decision_overlay(self):
        if not (h.HARDENING_DIR / "sha256.json").exists() or not h.HARDENING_DECISION_FILE.exists():
            self.skipTest("Local checkpoint6_hardening and overlay decision required")

        ov = h.validate_hardening_decision_overlay()
        self.assertEqual(ov["context_exclusions_only"]["eligible"], {"algo_unit": 72, "context_unit": 48})
        self.assertEqual(ov["context_exclusions_only"]["families"], 208)
        self.assertEqual(ov["context_exclusions_only"]["rows"], 233)
        self.assertEqual(ov["conservative"]["eligible"], {"algo_unit": 72, "context_unit": 37})
        self.assertEqual(ov["conservative"]["families"], 197)
        self.assertEqual(ov["conservative"]["rows"], 221)
        self.assertEqual(ov["filtered_conservative_counts"], {"sft": 221, "rl": 221, "repairs": 31})
        self.assertEqual(ov["surviving_37_context_members_sha256"], h.SURVIVING_37_CTX_MEMBERS_SHA256)
        self.assertEqual(ov["surviving_37_context_families_sha256"], h.SURVIVING_37_CTX_FAMILIES_SHA256)

        # Tampered overlay fails closed
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_overlay.json"
            bad.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                h.validate_hardening_decision_overlay(overlay_path=bad)


if __name__ == "__main__":
    unittest.main()
