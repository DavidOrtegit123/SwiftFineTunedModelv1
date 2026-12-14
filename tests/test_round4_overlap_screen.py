import json
import tempfile
import unittest
from pathlib import Path

from data_gen import round4_overlap_screen as S

HE = {json.loads(l)["name"]: json.loads(l) for l in S.EVAL_FILES["humaneval"].read_text().splitlines()}


def row(user="", assistant="", source="opc1_inf_swift", rid=None, **kw):
    r = {"source": source, "user": user, "assistant": assistant}
    if rid:
        r["id"] = rid
    r.update(kw)
    return r


class ScreenCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tasks, missing = S.load_eval_tasks()
        assert not missing
        cls.prep = S.prepare_tasks(tasks)

    def blocking(self, record):
        hits = S.detect_hits(record, self.prep)
        return {h["task"]: S.hit_tiers(h["signals"]) for h in hits if S.hit_tiers(h["signals"]) != "weak"}

    def deny(self, **kw):
        base = [{"content_key": "A", "class": "substantive", "equivalent": False, "uncertain": False,
                 "he": "HumanEval_0_has_close_elements", "split": "sft_train"}]
        return S.build_denylist(base + kw.get("extra", []))


class DetectorTests(ScreenCase):
    def test_multi_hit_not_masked(self):
        code = ("func has_close_elements(numbers: [Double], threshold: Double) -> Bool { return false }\n"
                "func separate_paren_groups(paren_string: String) -> [String] { return [] }\n"
                "func parse(string: String) throws -> JSON { fatalError() }")
        b = self.blocking(row(assistant="```swift\n" + code + "\n```"))
        self.assertEqual(b["HumanEval_0_has_close_elements"], "strong")
        self.assertEqual(b["HumanEval_1_separate_paren_groups"], "strong")

    def test_harness_boilerplate_alone_is_not_a_hit(self):
        harness = HE["HumanEval_0_has_close_elements"]["tests"].split("assert")[0]
        self.assertFalse(self.blocking(row(assistant="```swift\n" + harness + "\n```")))

    def test_cross_language_definition_is_detected(self):
        py = "def has_close_elements(numbers, threshold):\n    return False"
        hits = {h["task"]: h["signals"] for h in S.detect_hits(row(assistant=py), self.prep)}
        self.assertIn("S_name", hits["HumanEval_0_has_close_elements"])
        self.assertIn("def", hits["HumanEval_0_has_close_elements"]["S_xdef"])

    def test_renamed_variant_extends_entry_name_with_parameters(self):
        code = "func has_close_elements_with_tolerance(numbers: [Double], threshold: Double) -> Bool { false }"
        self.assertEqual(self.blocking(row(assistant=code))["HumanEval_0_has_close_elements"], "strong")

    def test_common_names_are_weak_and_do_not_block(self):
        hits = S.detect_hits(row(assistant="func add(x: Int, y: Int) -> Int { x + y }"), self.prep)
        self.assertTrue(any("S_name_common" in h["signals"] for h in hits))
        self.assertFalse(self.blocking(row(assistant="func add(x: Int, y: Int) -> Int { x + y }")))

    def test_swifteval_task_and_baseline_prompt_are_covered(self):
        text = json.loads(Path(S.EVAL_FILES["baseline"]).read_text().splitlines()[0])["user"]
        b = self.blocking(row(user=text))
        self.assertTrue(any(k.startswith(("baseline_", "SwiftEval_")) for k in b), b)

    def test_missing_eval_file_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            tasks, missing = S.load_eval_tasks({"humaneval": Path(d) / "nope.jsonl"})
        self.assertEqual(tasks, [])
        self.assertEqual(len(missing), 1)


class DenylistTests(ScreenCase):
    def test_uncertain_derived_stays_excluded_and_equivalent_is_quarantined(self):
        extra = [
            {"content_key": "B", "class": "partial", "equivalent": False, "uncertain": True, "he": "HumanEval_5_x",
             "split": "sft_train"},
            {"content_key": "C", "class": "generic", "equivalent": True, "uncertain": False, "he": "HumanEval_6_x",
             "split": "sft_train"},
            {"content_key": "D", "class": "generic", "equivalent": False, "uncertain": False, "he": "HumanEval_7_x",
             "split": "sft_train"},
            {"content_key": "E", "class": "false_positive", "equivalent": False, "uncertain": False,
             "he": "HumanEval_8_x", "split": "sft_train"},
        ]
        d = S.build_denylist([
            {"content_key": "A", "class": "substantive", "equivalent": False, "uncertain": False,
             "he": "HumanEval_0_x", "split": "sft_train"}] + extra)
        self.assertEqual(d["keys"]["B"]["restriction"], "excluded")
        self.assertEqual(d["keys"]["C"]["restriction"], "quarantined")
        self.assertNotIn("D", d["keys"])
        self.assertNotIn("E", d["keys"])

    def test_strongest_restriction_wins_and_all_reasons_are_kept(self):
        adj = [
            {"content_key": "K", "class": "generic", "equivalent": True, "uncertain": False, "he": "HumanEval_1_x",
             "split": "sft_train"},
            {"content_key": "K", "class": "partial", "equivalent": False, "uncertain": False, "he": "HumanEval_2_x",
             "split": "sft_train"},
        ]
        d = S.build_denylist(adj)
        self.assertEqual(d["keys"]["K"]["restriction"], "excluded")
        self.assertEqual({r["kind"] for r in d["keys"]["K"]["reasons"]}, {"equivalent_only", "derived"})

    def test_family_sibling_and_feed_and_translation_layers(self):
        deny = self.deny()
        fams = {"fam_x": "excluded"}
        sib = S.classify_record(row(user="unrelated", assistant="print(1)"), "Z", "fam_x", deny, fams, self.prep)
        self.assertEqual(sib["restriction"], "excluded")
        evol = S.classify_record(row(source="magicoder_evol_swift"), "Y", "fam_y", deny, {}, self.prep)
        self.assertEqual(evol["restriction"], "excluded")
        port = S.classify_record(row(user="could you port this to swift? def f(x): return x"), "W", "fam_w", deny, {},
                                 self.prep)
        self.assertEqual(port["restriction"], "quarantined")
        fence = S.classify_record(row(assistant="```python\nprint(1)\n```\n```swift\nprint(1)\n```"), "V", "fam_v",
                                  deny, {}, self.prep)
        self.assertEqual(fence["restriction"], "quarantined")

    def test_denylist_off_reports_detector_only_and_clean_row_stays_clean(self):
        deny = self.deny()
        r = row(user="Sum the numbers in an array.", assistant="```swift\nfunc total(_ xs: [Int]) -> Int { xs.reduce(0, +) }\n```")
        self.assertEqual(S.classify_record(r, "A", "fam_a", deny, {}, self.prep, use_denylist=True)["restriction"],
                         "excluded")
        self.assertEqual(S.classify_record(r, "A", "fam_a", deny, {}, self.prep, use_denylist=False)["restriction"],
                         "none")

    def test_detector_hit_requires_review_never_clearance(self):
        r = row(assistant="func has_close_elements(numbers: [Double], threshold: Double) -> Bool { false }")
        res = S.classify_record(r, "N", "fam_n", self.deny(), {}, self.prep)
        self.assertEqual(res["restriction"], "needs_review")


@unittest.skipUnless((S.EXPORTS / "sft_train.jsonl").is_file() and S.ADJ_PATH.is_file(), "recovered exports absent")
class ReplayTests(unittest.TestCase):
    def test_zero_escapes_and_full_coverage_on_known_derived_keys(self):
        adj = S.load_adjudication()
        rows, missing = S.load_rows()
        self.assertFalse(missing)
        tasks, _ = S.load_eval_tasks()
        prep = S.prepare_tasks(tasks)
        deny = S.build_denylist(adj, S.load_reviews())
        keep = set(deny["keys"]) | {r["content_key"] for r in rows[:150]}
        sub = [r for r in rows if r["content_key"] in keep]
        rep = S.replay(sub, adj, prep, S.load_reviews())
        self.assertEqual(rep["derived_keys"], 161)
        self.assertEqual(rep["combined"]["escapes"], 0)
        c = rep["denylist_coverage"]
        self.assertEqual(c["excluded"], c["derived_rows"])
        self.assertEqual(c["equivalent_quarantined_or_stronger"], c["equivalent_only_rows"])
        self.assertEqual(rep["detector_only"]["denylist"], "off")


class Round4ScreenTests(ScreenCase):
    """Screen applied to Round 4 candidate pairs: family aggregation, prior blocks and fail-closed inputs."""

    def pair(self, rid, fam, user="Write Swift code.", assistant="func ok() {}", tests="assert(true)"):
        base = {"id": rid, "family_id": fam, "source": "r4_deepseek_algo_boundaries", "track": "algo_unit",
                "user": user}
        return dict(base, assistant=assistant), dict(base, tests=tests, kind="unit_assert")

    def run_screen(self, pairs, status, newly=()):
        sft = [p[0] for p in pairs]
        rl = [p[1] for p in pairs]
        return S.screen_round4(sft, rl, status, set(newly), self.deny(), self.prep)

    def test_rl_member_hit_restricts_the_whole_family(self):
        clean = self.pair("r4_a", "fam_a")
        hit_s, hit_r = self.pair("r4_b", "fam_b")
        hit_r = dict(hit_r, tests="func has_close_elements(numbers: [Double], threshold: Double) -> Bool")
        sib = self.pair("r4_c", "fam_b")
        rep = self.run_screen([clean, (hit_s, hit_r), sib], {"fam_a": "kept", "fam_b": "kept"})
        fams = rep["families"]
        self.assertEqual(fams["fam_a"]["screen_restriction"], "none")
        self.assertEqual(fams["fam_b"]["screen_restriction"], "needs_review")
        self.assertEqual(fams["fam_b"]["members_hit"], ["r4_b"])
        self.assertIn("HumanEval_0_has_close_elements", fams["fam_b"]["tasks"])
        self.assertFalse(rep["clearance_granted"])

    def test_prior_blocks_are_preserved_and_never_downgraded(self):
        pairs = [self.pair("r4_x", "fam_x"), self.pair("r4_y", "fam_y"), self.pair("r4_z", "fam_z")]
        rep = self.run_screen(pairs, {"fam_x": "excluded", "fam_y": "quarantined", "fam_z": "kept"},
                              newly={"fam_z"})
        f = rep["families"]
        self.assertEqual(f["fam_x"]["final"], "excluded")
        self.assertEqual(f["fam_y"]["final"], "quarantined")
        self.assertEqual(f["fam_z"]["final"], "blocked_v3_exposure")
        self.assertEqual(rep["summary"]["surviving_families_screened"], 1)  # quarantined fam_y still survives

    def test_feed_and_translation_layers_apply_to_round4_rows(self):
        tr = self.pair("r4_t", "fam_t", user="Translate this Python code to Swift:\n```python\ndef f(x): return x\n```")
        rep = self.run_screen([tr], {"fam_t": "kept"})
        self.assertEqual(rep["families"]["fam_t"]["screen_restriction"], "quarantined")

    def test_unknown_family_or_mismatched_pairs_fail_closed(self):
        with self.assertRaises(SystemExit):
            self.run_screen([self.pair("r4_u", "fam_u")], {})
        s, r = self.pair("r4_v", "fam_v")
        with self.assertRaises(SystemExit):
            S.screen_round4([s], [dict(r, id="r4_w")], {"fam_v": "kept"}, set(), self.deny(), self.prep)

    def test_review_resolves_only_fully_false_positive_detector_hits(self):
        hit = "func has_close_elements(numbers: [Double], threshold: Double) -> Bool"
        p1 = self.pair("r4_p", "fam_p", assistant=hit)
        p2 = self.pair("r4_q", "fam_q", assistant=hit)
        p3 = self.pair("r4_r", "fam_r", assistant=hit)
        tr = self.pair("r4_t", "fam_t", user="Translate this Python code to Swift:\n```python\ndef f(x): return x\n```")
        rep = self.run_screen([p1, p2, p3, tr], {"fam_p": "kept", "fam_q": "kept", "fam_r": "quarantined",
                                                  "fam_t": "kept"})
        t = "HumanEval_0_has_close_elements"
        reviews = [{"id": "r4_p", "task": t, "verdict": "false_positive"},
                   {"id": "r4_q", "task": t, "verdict": "false_positive", "uncertain": True},
                   {"id": "r4_r", "task": t, "verdict": "false_positive"},
                   {"id": "r4_t", "task": t, "verdict": "false_positive"}]
        S.apply_round4_review(rep, reviews)
        f = rep["families"]
        self.assertEqual(f["fam_p"]["after_review"], "kept")
        self.assertEqual(f["fam_q"]["after_review"], "needs_review")  # uncertain verdict stays open
        self.assertEqual(f["fam_r"]["after_review"], "quarantined")  # prior quarantine is kept
        self.assertEqual(f["fam_t"]["after_review"], "quarantined")  # translation gate is never reviewed away
        self.assertEqual(rep["summary"]["open_review_families"], ["fam_q", "fam_t"])
        self.assertFalse(rep["clearance_granted"])


if __name__ == "__main__":
    unittest.main()
