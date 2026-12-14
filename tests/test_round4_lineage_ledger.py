"""Offline tests for the Round 4 §2 ten-case v3 lineage ledger.

Fixtures are synthetic and in memory. No archive, network, execution or scoring.
"""
from __future__ import annotations

import copy
import unittest

from data_gen.round4_lineage_ledger import (
    MBPP_USER_TEMPLATES,
    Round4Index,
    attribute_context_child,
    attribute_mbpp_sft,
    build_lineage_ledger,
    content_key_of,
    load_archived_mbpp_templates,
    partition_family_hits,
    reconstruct_context_child,
    summarize_blocks,
)

SYS = "You are an expert Swift programmer."


def rl_row(name: str, doc: str, sig: str, tests: str) -> dict:
    prompt = f"\n/// {doc}\n{sig}\n"
    return {
        "id": f"mbpp_swift:{name}",
        "source": "mbpp_swift",
        "kind": "multipl_e",
        "system": SYS,
        "user": MBPP_USER_TEMPLATES[0].replace("{prompt}", prompt.strip()),
        "problem": {"id": 1, "name": name, "prompt": prompt, "tests": tests},
    }


def mbpp_sft(rl: dict, template_index: int, code: str) -> dict:
    return {
        "source": "mbpp_swift_verified",
        "category": "algorithms",
        "system": SYS,
        "user": MBPP_USER_TEMPLATES[template_index].replace("{prompt}", rl["problem"]["prompt"].strip()),
        "assistant": f"```swift\n{code}\n```",
        "verified": "compile_and_test",
    }


TESTS_A = (
    "\nassert(bell_number(n: 2) == 2)\nassert(bell_number(n: 10) == 115975)\n"
    "assert(bell_number(n: 7) == 877)\n"
)
TESTS_B = (
    "\nassert(bell_Number(n: 3) == 5)\nassert(bell_Number(n: 4) == 15)\n"
    "assert(bell_Number(n: 5) == 52)\n"
)
RL_A = rl_row("mbpp_67_bell_number", "Write a function to find the number of ways to partition a set of Bell numbers.",
              "func bell_number(n: Int) -> Int {", TESTS_A)
RL_B = rl_row("mbpp_608_bell_Number", "Write a swiftthon function to find nth bell number.",
              "func bell_Number(n: Int) -> Int {", TESTS_B)
SFT_B = mbpp_sft(RL_B, 1, "func bell_Number(n: Int) -> Int {\n    return n <= 1 ? 1 : n * 3\n}")

PARENT_CODE = (
    "enum ArithmeticError: Error {\n    case overflow\n}\n\n"
    "func addTwoIntegers(_ a: Int, _ b: Int) throws -> Int {\n"
    "    let (sum, doesOverflow) = a.addingReportingOverflow(b)\n"
    "    if doesOverflow {\n        throw ArithmeticError.overflow\n    }\n    return sum\n}"
)
PARENT_A = {
    "source": "magicoder_evol_swift",
    "category": "general_swift",
    "system": SYS,
    "user": "Convert the following Java code into Swift.\n\nJava Code:\n```java\nint add(int a, int b)\n```",
    "assistant": f"Here it is:\n```swift\n{PARENT_CODE}\n```\nDone.",
    "verified": "swiftc_typecheck",
}
PARENT_B = {
    "source": "opc1_inf_swift",
    "category": "general_swift",
    "system": SYS,
    "user": "I have this Java code that adds two integers. How can I convert it into Swift?",
    "assistant": f"In Swift:\n```swift\n{PARENT_CODE}\n```",
    "verified": "swiftc_typecheck",
}


def r4_pair(rid: str, fam: str, track: str, user: str, code: str, tests: str) -> tuple[dict, dict]:
    sft = {"id": rid, "family_id": fam, "track": track, "user": user, "assistant": f"```swift\n{code}\n```"}
    rl = {"id": rid, "family_id": fam, "track": track, "user": user, "tests": tests}
    return sft, rl


def make_index(pairs: list[tuple[dict, dict]]) -> Round4Index:
    return Round4Index([p[0] for p in pairs], [p[1] for p in pairs])


R4_X = r4_pair("r4_x", "fam_x", "algo_unit", "Sum the squares of every value in a list of integers.",
               "func sumSquares(_ a: [Int]) -> Int { a.reduce(0) { $0 + $1 * $1 } }", TESTS_A)
R4_Y = r4_pair("r4_y", "fam_y", "algo_unit", "Count the vowels in a sentence and return the total number.",
               "func countVowels(_ s: String) -> Int { s.filter { \"aeiou\".contains($0) }.count }", TESTS_B)
R4_Z = r4_pair("r4_z", "fam_z", "context_unit", "Render a calendar grid for a month with leading blanks.",
               "struct CalendarGrid { let days: Int }", "\nassert(CalendarGrid(days: 30).days == 30)\n")


class TestArchivedTemplates(unittest.TestCase):
    def test_module_templates_equal_archived_conversion_source(self) -> None:
        self.assertEqual(tuple(load_archived_mbpp_templates()), MBPP_USER_TEMPLATES)
        self.assertEqual(len(MBPP_USER_TEMPLATES), 2)


class TestMbppAttribution(unittest.TestCase):
    def test_unique_attribution_uses_exact_doc_comment_and_case(self) -> None:
        res = attribute_mbpp_sft([SFT_B, copy.deepcopy(SFT_B)], {RL_A["id"]: [RL_A], RL_B["id"]: [RL_B]})
        self.assertEqual(res["attribution"], "unique")
        self.assertEqual(res["attributed_id"], RL_B["id"])
        self.assertEqual(res["candidates"][RL_B["id"]]["template_index"], 1)
        self.assertFalse(res["candidates"][RL_A["id"]]["reconstructs_exactly"])
        self.assertEqual(res["copies"], {"count": 2, "identical": True})

    def test_candidate_order_does_not_change_result(self) -> None:
        fwd = attribute_mbpp_sft([SFT_B], {RL_A["id"]: [RL_A], RL_B["id"]: [RL_B]})
        rev = attribute_mbpp_sft([SFT_B], {RL_B["id"]: [RL_B], RL_A["id"]: [RL_A]})
        self.assertEqual(fwd, rev)

    def test_shared_name_alone_is_not_attribution(self) -> None:
        other = rl_row("mbpp_900_bell_Number", "Write a function that returns a different Bell quantity.",
                       "func bell_Number(n: Int) -> Int {", TESTS_B)
        res = attribute_mbpp_sft([SFT_B], {RL_A["id"]: [RL_A], other["id"]: [other]})
        self.assertEqual(res["attribution"], "no_match")
        self.assertIsNone(res["attributed_id"])

    def test_two_candidates_reconstructing_is_conflicting(self) -> None:
        twin = copy.deepcopy(RL_B)
        twin["id"] = "mbpp_swift:mbpp_999_bell_Number"
        res = attribute_mbpp_sft([SFT_B], {RL_B["id"]: [RL_B], twin["id"]: [twin]})
        self.assertEqual(res["attribution"], "conflicting_evidence")
        self.assertIn("multiple_candidates_reconstruct", res["issues"])
        self.assertIsNone(res["attributed_id"])

    def test_missing_candidate_or_prompt_leaves_case_open(self) -> None:
        res = attribute_mbpp_sft([SFT_B], {RL_A["id"]: [], RL_B["id"]: [RL_B]})
        self.assertEqual(res["attribution"], "missing_evidence")
        self.assertIsNone(res["attributed_id"])
        broken = copy.deepcopy(RL_A)
        del broken["problem"]["prompt"]
        res = attribute_mbpp_sft([SFT_B], {RL_A["id"]: [broken], RL_B["id"]: [RL_B]})
        self.assertEqual(res["attribution"], "missing_evidence")
        res = attribute_mbpp_sft([], {RL_A["id"]: [RL_A], RL_B["id"]: [RL_B]})
        self.assertEqual(res["attribution"], "missing_evidence")

    def test_conflicting_copies_or_duplicate_ids_are_conflicting(self) -> None:
        altered = copy.deepcopy(SFT_B)
        altered["assistant"] = "```swift\nfunc bell_Number(n: Int) -> Int { 0 }\n```"
        res = attribute_mbpp_sft([SFT_B, altered], {RL_A["id"]: [RL_A], RL_B["id"]: [RL_B]})
        self.assertEqual(res["attribution"], "conflicting_evidence")
        self.assertIn("sft_copy_mismatch", res["issues"])
        dup = copy.deepcopy(RL_B)
        dup["problem"]["tests"] = TESTS_A
        res = attribute_mbpp_sft([SFT_B], {RL_A["id"]: [RL_A], RL_B["id"]: [RL_B, dup]})
        self.assertEqual(res["attribution"], "conflicting_evidence")
        self.assertIsNone(res["attributed_id"])


class TestContextAttribution(unittest.TestCase):
    def test_full_row_reconstruction_selects_parent_with_matching_task(self) -> None:
        child = reconstruct_context_child(PARENT_A)
        self.assertIsNotNone(child)
        self.assertNotEqual(child, reconstruct_context_child(PARENT_B))
        res = attribute_context_child(
            [child, copy.deepcopy(child)], {"pa": [PARENT_A], "pb": [PARENT_B]}, expected_copies=2
        )
        self.assertEqual(res["attribution"], "unique")
        self.assertEqual(res["attributed_parent"], "pa")
        self.assertTrue(res["shared_dedup_key"])
        rev = attribute_context_child(
            [child, copy.deepcopy(child)], {"pb": [PARENT_B], "pa": [PARENT_A]}, expected_copies=2
        )
        self.assertEqual(res, rev)

    def test_copy_mismatch_or_missing_copy_leaves_case_open(self) -> None:
        child = reconstruct_context_child(PARENT_A)
        altered = dict(child, category="algorithms")
        res = attribute_context_child([child, altered], {"pa": [PARENT_A], "pb": [PARENT_B]}, expected_copies=2)
        self.assertEqual(res["attribution"], "conflicting_evidence")
        res = attribute_context_child([child], {"pa": [PARENT_A], "pb": [PARENT_B]}, expected_copies=2)
        self.assertEqual(res["attribution"], "missing_evidence")
        res = attribute_context_child([child, child], {"pa": [PARENT_A], "pb": []}, expected_copies=2)
        self.assertEqual(res["attribution"], "missing_evidence")

    def test_two_parents_reconstructing_is_conflicting(self) -> None:
        child = reconstruct_context_child(PARENT_A)
        twin = dict(PARENT_A, source="opc_evol_swift")
        res = attribute_context_child([child], {"pa": [PARENT_A], "pt": [twin]}, expected_copies=1)
        self.assertEqual(res["attribution"], "conflicting_evidence")
        self.assertIsNone(res["attributed_parent"])


def _export_fixture() -> dict[str, list[dict]]:
    child = reconstruct_context_child(PARENT_A)
    return {
        "sft_train": [SFT_B, PARENT_A, child, PARENT_B, copy.deepcopy(SFT_B), copy.deepcopy(child)],
        "sft_val": [],
        "rl_problems": [RL_A, RL_B],
    }


def _cases(export: dict[str, list[dict]]) -> list[dict]:
    child_key = content_key_of(export["sft_train"][2], "sft_train")
    return [
        {
            "kind": "ambiguous_mbpp_join",
            "sft_content_key": content_key_of(SFT_B, "sft_train"),
            "sft_splits": ["sft_train"],
            "candidate_rl_ids": [RL_A["id"], RL_B["id"]],
        },
        {
            "kind": "ambiguous_parent",
            "derived_content_key": child_key,
            "derived_occurrences": [
                {"split": "sft_train", "row_index": 2},
                {"split": "sft_train", "row_index": 5},
            ],
            "candidate_parent_content_keys": [
                content_key_of(PARENT_A, "sft_train"),
                content_key_of(PARENT_B, "sft_train"),
            ],
        },
    ]


STATUS = {
    "fam_x": {"status": "kept", "track": "algo_unit"},
    "fam_y": {"status": "quarantined", "track": "algo_unit"},
    "fam_z": {"status": "kept", "track": "context_unit"},
    "fam_e": {"status": "excluded", "track": "algo_unit"},
    "fam_v": {"status": "blocked_v3_exposure", "track": "context_unit"},
}


class TestLedger(unittest.TestCase):
    def test_containment_unions_families_across_alternatives(self) -> None:
        export = _export_fixture()
        ledger = build_lineage_ledger(_cases(export), export_rows=export,
                                      r4_index=make_index([R4_X, R4_Y, R4_Z]), family_status=STATUS)
        mbpp = next(c for c in ledger["cases"] if c["kind"] == "ambiguous_mbpp_join")
        self.assertEqual(mbpp["attribution"]["attributed_id"], RL_B["id"])
        self.assertTrue(mbpp["comparisons_complete"])
        self.assertEqual(mbpp["affected_family_ids"], ["fam_x", "fam_y"])
        # Both candidate RL rows are themselves v3 RL training rows, so their hits are direct.
        self.assertEqual(mbpp["proven_exposure_family_ids"], ["fam_x", "fam_y"])
        self.assertEqual(mbpp["contained_risk_only_family_ids"], [])
        kinds = {v["view_kind"] for v in mbpp["views"]}
        self.assertEqual(kinds, {"joined_mbpp", "rl_candidate", "sft_cluster"})
        joined_edges = sorted(v["edge"] for v in mbpp["views"] if v["view_kind"] == "joined_mbpp")
        self.assertEqual(joined_edges, ["alternative_edge", "attributed_edge"])
        ctx = next(c for c in ledger["cases"] if c["kind"] == "ambiguous_parent")
        self.assertEqual(ctx["attribution"]["attributed_parent"], content_key_of(PARENT_A, "sft_train"))
        self.assertTrue(ctx["comparisons_complete"])
        self.assertFalse(ctx["open"])
        self.assertFalse(ledger["clearance_granted"])
        self.assertEqual(ledger["summary"]["new_block_family_ids"], ["fam_x", "fam_y"])

    def test_ledger_is_invariant_to_candidate_order(self) -> None:
        export = _export_fixture()
        idx = make_index([R4_X, R4_Y, R4_Z])
        fwd = build_lineage_ledger(_cases(export), export_rows=export, r4_index=idx, family_status=STATUS)
        rev_cases = _cases(export)
        for c in rev_cases:
            for k in ("candidate_rl_ids", "candidate_parent_content_keys", "derived_occurrences"):
                if k in c:
                    c[k] = list(reversed(c[k]))
        rev = build_lineage_ledger(list(reversed(rev_cases)), export_rows=export, r4_index=idx,
                                   family_status=STATUS)
        self.assertEqual(fwd, rev)

    def test_missing_candidate_row_keeps_case_open_and_screens_rest(self) -> None:
        export = _export_fixture()
        export["rl_problems"] = [RL_B]
        ledger = build_lineage_ledger(_cases(export), export_rows=export,
                                      r4_index=make_index([R4_X, R4_Y, R4_Z]), family_status=STATUS)
        mbpp = next(c for c in ledger["cases"] if c["kind"] == "ambiguous_mbpp_join")
        self.assertTrue(mbpp["open"])
        self.assertFalse(mbpp["comparisons_complete"])
        self.assertEqual(mbpp["attribution"]["attribution"], "missing_evidence")
        self.assertIn("fam_y", mbpp["affected_family_ids"])
        joined_edges = {v["edge"] for v in mbpp["views"] if v["view_kind"] == "joined_mbpp" and v["complete"]}
        self.assertEqual(joined_edges, {"unattributed_edge"})

    def test_unknown_case_kind_stays_open(self) -> None:
        export = _export_fixture()
        cases = _cases(export) + [{"kind": "unresolved_mbpp_join", "sft_content_key": "deadbeef"}]
        ledger = build_lineage_ledger(cases, export_rows=export,
                                      r4_index=make_index([R4_X, R4_Y, R4_Z]), family_status=STATUS)
        odd = next(c for c in ledger["cases"] if c["kind"] == "unresolved_mbpp_join")
        self.assertTrue(odd["open"])
        self.assertGreaterEqual(ledger["summary"]["open_case_count"], 1)


class TestFamilyPartition(unittest.TestCase):
    def test_contained_risk_is_only_reached_through_unproven_edges(self) -> None:
        def hit(f: str) -> dict:
            return {"r4_family_id": f, "r4_id": f"r4_{f}", "r4_track": "algo_unit", "r4_view": "r4_sft", "reason": "x"}
        views = [
            {"edge": "standalone", "complete": True, "hits": [hit("fam_a")]},
            {"edge": "alternative_edge", "complete": True, "hits": [hit("fam_b"), hit("fam_a")]},
            {"edge": "unattributed_edge", "complete": True, "hits": [hit("fam_c")]},
            {"edge": "attributed_edge", "complete": True, "hits": [hit("fam_d")]},
        ]
        res = partition_family_hits(views)
        self.assertEqual(res["affected_family_ids"], ["fam_a", "fam_b", "fam_c", "fam_d"])
        self.assertEqual(res["proven_exposure_family_ids"], ["fam_a", "fam_d"])
        self.assertEqual(res["contained_risk_only_family_ids"], ["fam_b", "fam_c"])


class TestBlockSummary(unittest.TestCase):
    def test_blocks_only_surviving_families_and_never_downgrade(self) -> None:
        res = summarize_blocks(["fam_x", "fam_e", "fam_v", "fam_y"], STATUS)
        self.assertEqual(res["new_block_family_ids"], ["fam_x", "fam_y"])
        self.assertEqual(res["already_blocked_family_ids"], ["fam_e", "fam_v"])
        self.assertEqual(res["track_counts_before"]["algo_unit"], {"kept": 1, "quarantined": 1})
        self.assertEqual(res["track_counts_after"]["algo_unit"], {"kept": 0, "quarantined": 0})
        self.assertEqual(res["track_counts_after"]["context_unit"], {"kept": 1, "quarantined": 0})

    def test_unknown_family_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            summarize_blocks(["fam_unknown"], STATUS)


if __name__ == "__main__":
    unittest.main()
