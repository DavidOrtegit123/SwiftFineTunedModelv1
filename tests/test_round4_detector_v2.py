"""Controls for the Round 4 §2 versioned screen, detector v2 (offline, $0). Never grants clearance."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from data_gen import round4_detector_v2 as D
from data_gen import round4_detector_variants as V
from data_gen import round4_overlap_screen as S


def row(assistant="", user=""):
    return {"source": "r4_deepseek_algo_unit", "user": user, "assistant": assistant}


CALIB = ["let xs = [1, 2, 3]", "print(\"hello world\")"]


class PrepCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prep, cls.calib = D.build_prep(CALIB)
        tasks, _ = S.load_eval_tasks()
        cls.base = S.prepare_tasks(tasks)
        S.calibrate_literals(cls.base, CALIB)

    def hits(self, rec, prep=None):
        return {h["task"]: h["signals"] for h in D.detect(rec, prep or self.prep)}

    def block(self, rec, prep=None):
        return D.blocking(D.detect(rec, prep or self.prep))


class ExactChangeTests(PrepCase):
    def test_predicate_is_the_checkpoint12_function(self):
        self.assertIs(D.is_simple_int_array, V.is_simple_int_array)

    def test_preparation_equals_checkpoint12_array_filter(self):
        p12, c12 = V.build_prep(CALIB, array_filter=True)
        self.assertEqual(self.calib, c12)
        self.assertGreater(self.calib["simple_array_literals_dropped"], 0)
        self.assertEqual(D.detector_spec(self.prep, self.calib)["spec_sha256"], D.detector_spec(p12, c12)["spec_sha256"])

    def test_spec_hash_detects_any_literal_change(self):
        spec = D.detector_spec(self.prep, self.calib)
        self.prep["tasks"][0]["lits"].add("[9,1,9,1,9,1]")
        try:
            self.assertNotEqual(D.detector_spec(self.prep, self.calib)["spec_sha256"], spec["spec_sha256"])
        finally:
            self.prep["tasks"][0]["lits"].discard("[9,1,9,1,9,1]")

    def test_hits_equal_checkpoint12_variant(self):
        p12, _ = V.build_prep(CALIB, array_filter=True)
        for rec in (row("func flipCaseAndSort(text: String) -> String { text }"),
                    row("let xs = [1, 2, 3, 4, 5, 6, 7]\nlet ys = [1, 3, 2, 4, 5, 6, 7]"),
                    row("func parse(_ raw: String) -> Int { 0 }"),
                    {"id": "humaneval_12", "user": "x", "assistant": "func longest(strings: [String]) -> String? { nil }"}):
            self.assertEqual(D.detect(rec, self.prep), V.detect_hits_variant(rec, p12, label_only=False))

    def test_simple_array_dropped_distinctive_kept(self):
        simple = row("let xs = [1, 2, 3, 4, 5, 6, 7]\nprint(xs.count)")
        self.assertIn("S_lit", self.hits(simple, self.base).get("HumanEval_126_is_sorted", {}))
        self.assertNotIn("S_lit", self.hits(simple).get("HumanEval_126_is_sorted", {}))
        distinct = row("let xs = [1, 3, 2, 4, 5, 6, 7]\nprint(xs.count)")
        self.assertEqual(self.block(distinct)["HumanEval_126_is_sorted"]["tier"], "medium")


class SignatureUnchangedTests(PrepCase):
    def test_he27_type_label_extended_name_is_retained(self):
        rec = row("func flipCaseModifyAndSort(text: String) -> String { String(text.reversed()) }")
        sig = self.hits(rec)["HumanEval_27_flip_case"]
        self.assertEqual(sig.get("S_ext"), "flipcasemodifyandsort")
        self.assertEqual(self.block(rec)["HumanEval_27_flip_case"]["tier"], "strong")

    def test_type_versus_label_signature_still_matches(self):
        rec = row("func parse(_ raw: String) -> [String] { raw.split(separator: \",\").map(String.init) }")
        self.assertIn("S_sig", self.hits(rec)["SwiftEval_0"])

    def test_signatures_equal_historical_detector_without_arrays(self):
        for rec in (row("func has_close_elements_with_tolerance(numbers: [Double], threshold: Double) -> Bool { false }"),
                    row("def is_sorted(lst):\n    return lst == sorted(lst)"),
                    row("let r = compare(a: game, b: guess)")):
            self.assertEqual(D.detect(rec, self.prep), S.detect_hits(rec, self.base))


class DerivedLossTests(unittest.TestCase):
    def test_only_pairs_the_baseline_blocks_count_as_losses(self):
        base, new = {("k1", "T1"), ("k2", "T2")}, {("k1", "T1")}
        self.assertEqual(D.derived_lost(base, new), {("k2", "T2")})
        self.assertEqual(D.derived_lost(new, new), set())  # a pair neither version blocks is not a loss


class MissingInputTests(unittest.TestCase):
    def test_missing_eval_file_stops(self):
        files = {**S.EVAL_FILES, "humaneval": Path(tempfile.gettempdir()) / "absent_dir_r4v2" / "he.jsonl"}
        with self.assertRaises(SystemExit) as cm:
            D.build_prep(CALIB, files)
        self.assertIn("missing inputs, no clearance", str(cm.exception))

    def test_missing_spec_stops(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                D.load_frozen_prep(Path(d) / "absent" / "detector_spec.json")

    def test_tampered_spec_stops_and_matching_spec_loads(self):
        prep, calib = D.build_prep(CALIB)
        spec = D.detector_spec(prep, calib)
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(D, "v3_calibration_texts", return_value=([], CALIB)):
            p = Path(d) / "detector_spec.json"
            p.write_text(json.dumps(spec))
            _, got = D.load_frozen_prep(p)
            self.assertEqual(got["spec_sha256"], spec["spec_sha256"])
            p.write_text(json.dumps({**spec, "spec_sha256": "0" * 64}))
            with self.assertRaises(SystemExit):
                D.load_frozen_prep(p)


SIG = {"S_lit": ["[4,9,1,7,3,8]", "[2,7,1,8,2,8]"]}


def r(rid, split, fam, ck, *tasks):
    return {"id": rid, "split": split, "family": fam, "content_key": ck,
            "hits": [{"task": t, "signals": SIG} for t in tasks]}


def v(rid, fam, task, verdict="false_positive", uncertain=False):
    return {"id": rid, "family": fam, "task": task, "verdict": verdict, "uncertain": uncertain}


class VerdictTests(unittest.TestCase):
    def setUp(self):
        self.basis = [r("r1", "sft", "fA", "c1", "T1"), r("r1", "rl", "fA", "c1r"),
                      r("r2", "sft", "fB", "c2", "T2"), r("r2", "rl", "fB", "c2r")]
        self.surv = {"fA", "fB"}

    def res(self, verdicts, current=None):
        return D.resolve_verdicts(verdicts, self.basis, current or self.basis, self.surv)

    def probs(self, res):
        return {(tuple(p["key"]), p["problem"]) for p in res["problems"]}

    def test_unique_certain_false_positives_resolve(self):
        res = self.res([v("r1", "fA", "T1"), v("r2", "fB", "T2")])
        self.assertEqual(res["resolved"], [["r1", "T1"], ["r2", "T2"]])
        self.assertEqual((res["open"], res["problems"], res["complete"]), ([], [], True))

    def test_missing_verdict_stays_open(self):
        res = self.res([v("r1", "fA", "T1")])
        self.assertEqual(res["open"], [["r2", "T2"]])
        self.assertFalse(res["complete"])
        self.assertIn((("r2", "T2"), "missing_verdict"), self.probs(res))

    def test_conflicting_verdicts_stay_open_even_if_one_is_false_positive(self):
        res = self.res([v("r1", "fA", "T1"), v("r1", "fA", "T1", verdict="derived"), v("r2", "fB", "T2")])
        self.assertIn(["r1", "T1"], res["open"])
        self.assertIn((("r1", "T1"), "conflicting_verdicts"), self.probs(res))
        res = self.res([v("r1", "fA", "T1"), v("r1", "fA", "T1", uncertain=True), v("r2", "fB", "T2")])
        self.assertIn(["r1", "T1"], res["open"])

    def test_duplicate_identical_verdicts_are_not_conflicts(self):
        res = self.res([v("r1", "fA", "T1"), v("r1", "fA", "T1"), v("r2", "fB", "T2")])
        self.assertEqual(res["open"], [])

    def test_uncertain_and_derived_verdicts_stay_open(self):
        res = self.res([v("r1", "fA", "T1", uncertain=True), v("r2", "fB", "T2", verdict="derived")])
        self.assertEqual(res["open"], [["r1", "T1"], ["r2", "T2"]])
        self.assertEqual(res["problems"], [])

    def test_family_and_content_changes_stay_open(self):
        cur = [r("r1", "sft", "fA", "c1", "T1"), r("r1", "rl", "fA", "CHANGED"),
               r("r2", "sft", "fC", "c2", "T2"), r("r2", "rl", "fC", "c2r")]
        res = D.resolve_verdicts([v("r1", "fA", "T1"), v("r2", "fB", "T2")], self.basis, cur, {"fA", "fC"})
        self.assertEqual(res["open"], [["r1", "T1"], ["r2", "T2"]])
        self.assertEqual(self.probs(res), {(("r1", "T1"), "content_changed_or_missing"),
                                           (("r2", "T2"), "family_mismatch")})

    def test_row_absent_from_basis_stays_open(self):
        cur = self.basis + [r("r3", "sft", "fA", "c3", "T1"), r("r3", "rl", "fA", "c3r")]
        res = D.resolve_verdicts([v("r1", "fA", "T1"), v("r2", "fB", "T2"), v("r3", "fA", "T1")],
                                 self.basis, cur, self.surv)
        self.assertEqual(res["open"], [["r3", "T1"]])
        self.assertIn((("r3", "T1"), "content_changed_or_missing"), self.probs(res))

    def test_new_hit_needs_its_own_verdict(self):
        cur = [r("r1", "sft", "fA", "c1", "T1", "T9")] + self.basis[1:]
        res = D.resolve_verdicts([v("r1", "fA", "T1"), v("r2", "fB", "T2"), v("r1", "fA", "T9")],
                                 self.basis, cur, self.surv)
        self.assertEqual(res["open"], [["r1", "T9"]])
        self.assertIn((("r1", "T9"), "no_matching_reviewed_hit"), self.probs(res))

    def test_verdict_for_dropped_hit_is_reported_not_used(self):
        cur = [r("r1", "sft", "fA", "c1")] + self.basis[1:]
        res = D.resolve_verdicts([v("r1", "fA", "T1"), v("r2", "fB", "T2")], self.basis, cur, self.surv)
        self.assertEqual(res["verdicts_without_current_hit"], [["r1", "T1"]])
        self.assertEqual((res["resolved"], res["open"]), ([["r2", "T2"]], []))

    def test_non_surviving_families_are_not_reviewed(self):
        res = D.resolve_verdicts([], self.basis, self.basis, {"fA"})
        self.assertEqual(res["open"], [["r1", "T1"]])


def rep_for(rows, fams):
    return {"rows": rows, "summary": {}, "families": fams}


class FamilyResolutionTests(unittest.TestCase):
    def det(self, rid, fam, *tasks, other=False):
        reasons = [{"layer": "detector", "tasks": list(tasks), "tiers": ["strong"]}] if tasks else []
        if other:
            reasons.append({"layer": "translation_gate"})
        return {"id": rid, "family": fam, "reasons": reasons}

    def fam(self, prior="kept", scr="needs_review"):
        final = "needs_review" if scr == "needs_review" else scr
        return {"prior_effective": prior, "screen_restriction": scr, "final": final}

    def test_outcomes(self):
        rows = [self.det("a", "fA", "T1"), self.det("b", "fB", "T1", "T2"), self.det("c", "fC", "T1", other=True),
                self.det("d", "fD", "T1")]
        fams = {"fA": self.fam(), "fB": self.fam(), "fC": self.fam(scr="quarantined"),
                "fD": self.fam(prior="blocked_v3_exposure"), "fE": self.fam(scr="none")}
        fams["fD"]["final"] = "blocked_v3_exposure"
        fams["fE"]["final"] = "kept"
        rep = D.apply_strict_resolution(rep_for(rows, fams), {"resolved": [["a", "T1"], ["b", "T1"], ["c", "T1"],
                                                                          ["d", "T1"]]})
        after = {f: x["after_review"] for f, x in rep["families"].items()}
        self.assertEqual(after, {"fA": "kept", "fB": "needs_review", "fC": "quarantined",
                                 "fD": "blocked_v3_exposure", "fE": "kept"})
        self.assertEqual(rep["summary"]["open_review_families"], ["fB", "fC"])
        self.assertFalse(rep["clearance_granted"])


class ParityArtifactTests(unittest.TestCase):
    def test_verify_pins_passes_and_fails_closed_on_detector_mismatch(self):
        if not (D.CP12 / "sha256.txt").is_file():
            self.skipTest("checkpoint 12 evidence not present")
        pins = D.verify_pins()
        self.assertEqual(pins["checkpoint12_manifest_sha256"], D.CP12_MANIFEST_SHA256)
        self.assertEqual(pins["checkpoint12_detector_pins_verified"], sorted(D.CP12_DETECTOR_PINS))
        orig_sha = D.file_sha

        def tampered(p: Path) -> str:
            return "0" * 64 if p.name == "round4_detector_variants.py" else orig_sha(p)

        with mock.patch.object(D, "file_sha", side_effect=tampered):
            with self.assertRaises(SystemExit) as cm:
                D.verify_pins()
            self.assertIn("round4_detector_variants.py", str(cm.exception))

    def test_recorded_parity_passes_and_matches_spec(self):
        p = D.OUT_DIR / "parity.json"
        if not p.is_file():
            self.skipTest("parity not run")
        rep = json.loads(p.read_text())
        spec = json.loads(D.SPEC_PATH.read_text())
        self.assertEqual(rep["acceptance_failures"], [])
        self.assertEqual(rep["spec_sha256"], spec["spec_sha256"])
        self.assertEqual(spec["version"], D.DETECTOR_VERSION)
        self.assertFalse(rep["clearance_granted"])
        self.assertEqual(D.acceptance(rep), [])


if __name__ == "__main__":
    unittest.main()
