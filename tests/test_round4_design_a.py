"""Offline fixture tests for Round 4 Design A: exact 25/25 quotas, rules-hash binding and builder isolation.

Fixtures only (synthetic tasks from `tests.test_round4_s1`); no real assignment, generation, Docker or scoring. The
public eval and prior v3 reference files are read for screening exactly as in the existing §1 tests.
    uv run --offline python -m unittest tests.test_round4_design_a
"""
from __future__ import annotations

import copy
import json
import random
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from data_gen import round4_dataset_builder as B
from data_gen import round4_split as S
from eval import round4_eval_v2 as V2
from eval.round4_eval import EvalConfigError
from tests.test_round4_dataset_builder import screens
from tests.test_round4_eval_v2 import FakePool, emitted_marker
from tests.private_data import fixture_prior_v3_files, requires_private
from tests.test_round4_s1 import _make_novel_record

REPO = Path(__file__).resolve().parents[1]
SYSTEM = "You are an expert Swift programmer."
ALGO_CATS = ("Graphs", "DP", "Strings")
CTX_CATS = ("Protocols", "Codable")


def pair(idx: int, track: str, category: str, **flags) -> tuple[dict, dict]:
    base = _make_novel_record(idx, track=track, category=category)
    sft = base | {"family_id": f"fam_src_{idx:04d}", "source": "fixture", "system": SYSTEM, "train_only": False,
                  "holdout_eligible": True, "independently_verified": True, "repaired": False} | flags
    rl = {k: v for k, v in sft.items() if k != "assistant"} | {"kind": "unit_assert",
                                                                "pass_marker": "per_job_secret_v2"}
    return sft, rl


def fixture_rows(*, n_algo: int = 52, n_ctx: int = 50, broken_ctx: int | None = None) -> tuple[list, list]:
    """52 eligible algorithm and exactly 50 eligible context families (one with a sibling variant), plus
    train-only and repaired rows. `broken_ctx` clears independent verification on one context family."""
    sft, rl = [], []
    idx = 1
    for i in range(n_algo):
        s, r = pair(idx, "algo_unit", ALGO_CATS[i % 3]); sft.append(s); rl.append(r); idx += 1
    for i in range(n_ctx):
        flags = {"independently_verified": False} if broken_ctx == i else {}
        s, r = pair(idx, "context_unit", CTX_CATS[i % 2], **flags); sft.append(s); rl.append(r); idx += 1
    # Sibling variant of the first context family: same source family, renamed id.
    s, r = copy.deepcopy(sft[n_algo]), copy.deepcopy(rl[n_algo])
    s["id"] = r["id"] = s["id"] + "_v2"
    sft.append(s); rl.append(r)
    for track in ("algo_unit", "context_unit", "algo_unit", "context_unit"):
        s, r = pair(idx, track, "Misc", train_only=True, holdout_eligible=False); sft.append(s); rl.append(r); idx += 1
    s, r = pair(idx, "algo_unit", "Misc", repaired=True); sft.append(s); rl.append(r)
    return sft, rl


def populate(scaffold_manifest: dict, sft: list, rl: list) -> tuple[dict, dict]:
    """Populate against fixture prior-v3 corpora, so the unit tests need no private data."""
    return S.populate_design_a_manifest(scaffold_manifest, sft, rl, prior_v3_files=fixture_prior_v3_files())


def scaffold() -> dict:
    return json.loads((REPO / S.DESIGN_A_MANIFEST_PATH).read_text())


def design_a_config() -> dict:
    return json.loads((REPO / V2.DESIGN_A_CONFIG_PATH).read_text())


def rehash(m: dict) -> dict:
    m["manifest_hash"] = S.compute_manifest_hash(m)
    return m


class DesignAFixture(unittest.TestCase):
    """Populate once from the on-disk scaffold (so the fixture shares the bound rules hash)."""

    @classmethod
    def setUpClass(cls):
        cls.sft, cls.rl = fixture_rows()
        cls.manifest, cls.reps = populate(scaffold(), cls.sft, cls.rl)
        cls.fams = cls.manifest["families"]

    def split_ids(self, split: str) -> set[str]:
        return {m for meta in self.fams.values() if meta["split"] == split for m in meta["member_ids"]}


class RulesAndConfigTests(unittest.TestCase):
    def test_on_disk_scaffold_config_and_frozen_files(self):
        m = scaffold()
        S.verify_design_a_manifest(m, populated=False, verify_reference_files=False)
        for name, meta in m["reference_corpora"]["public_eval"].items():  # tracked, so checked everywhere
            self.assertEqual(S.file_sha256(REPO / meta["path"]), meta["sha256"], name)
        self.assertEqual(m["rules_hash"], S.compute_rules_hash(m))
        self.assertEqual(m["assignment_rules"]["quotas"]["per_track"], S.DESIGN_A_TRACK_QUOTAS)
        self.assertEqual(m["predecessor"]["manifest_hash"], V2.SPLIT_MANIFEST_HASH)
        cfg = design_a_config()
        V2.verify_eval_config_design_a(cfg, require_sealed_locked=True)
        self.assertEqual(cfg["provenance"]["split_rules_hash"], m["rules_hash"])
        legacy = json.loads((REPO / S.LEGACY_MANIFEST_PATH).read_text())
        v2 = json.loads((REPO / V2.V2_CONFIG_PATH).read_text())
        self.assertEqual(legacy["manifest_hash"], S.LEGACY_MANIFEST_HASH)
        self.assertEqual(legacy["schema_version"], S.MANIFEST_SCHEMA_VERSION)
        V2.verify_eval_config_v2(v2, require_sealed_locked=True)
        self.assertEqual(v2["config_hash"], V2.V2_CONFIG_HASH)
        for k in ("marker_policy", "marker_policy_hash", "decoding", "seeds", "scoring", "prompt_format", "compiler"):
            self.assertEqual(cfg[k], v2[k], k)
        self.assertTrue(cfg["decoding"]["sealed_test"]["locked"])
        self.assertFalse(cfg["decoding"]["sealed_test"]["allow_scoring"])

    @requires_private(*S.DEFAULT_PRIOR_V3_FILES.values())
    def test_private_prior_v3_corpora_match_scaffold_hashes(self):
        S.verify_design_a_manifest(scaffold(), populated=False, verify_reference_files=True)

    def test_config_tampering_and_cross_version_rejected(self):
        v2 = json.loads((REPO / V2.V2_CONFIG_PATH).read_text())
        good = design_a_config()

        def retouch(c):
            c["config_hash"] = V2.compute_eval_config_v2_hash(c)
            return c

        cases = {
            "hash": lambda c: c.__setitem__("config_hash", "0" * 64),
            "rules hash": lambda c: c["provenance"].__setitem__("split_rules_hash", "0" * 64),
            "decoding": lambda c: c["decoding"]["private_dev"].__setitem__("temperature", 0.7),
            "quotas": lambda c: c["holdout_quotas"]["per_track"]["private_dev"].__setitem__("algo_unit", 26),
            "sealed unlock": lambda c: c["decoding"]["sealed_test"].__setitem__("allow_scoring", True),
            "binding": lambda c: c["report_binding"].__setitem__("require_matching_split_rules_hash", False),
        }
        for name, fn in cases.items():
            with self.subTest(name):
                c = copy.deepcopy(good)
                fn(c)
                if name != "hash":
                    retouch(c)
                with self.assertRaises(EvalConfigError):
                    V2.verify_eval_config_design_a(c)
        with self.assertRaises(EvalConfigError):
            V2.verify_eval_config_v2(good)
        with self.assertRaises(EvalConfigError):
            V2.verify_eval_config_design_a(v2)
        V2.verify_scoring_config(v2)  # dispatch keeps v2 behaviour
        V2.verify_scoring_config(good)

    def test_rules_tampering_rejected(self):
        m = scaffold()
        m["assignment_rules"]["quotas"]["borrow_across_tracks"] = True
        with self.assertRaises(S.SplitManifestError):
            S.verify_design_a_manifest(rehash(m))  # rules hash no longer matches
        m["rules_hash"] = S.compute_rules_hash(m)
        with self.assertRaises(S.SplitManifestError):
            S.verify_design_a_manifest(rehash(m))  # consistent hashes, but not the implemented rules


class ExactQuotaTests(DesignAFixture):
    def test_exact_track_quotas_and_one_representative(self):
        tracks = {s: Counter(meta["track"] for meta in self.fams.values() if meta["split"] == s)
                  for s in S.VALID_SPLITS}
        self.assertEqual(dict(tracks["private_dev"]), {"algo_unit": 25, "context_unit": 25})
        self.assertEqual(dict(tracks["sealed_test"]), {"algo_unit": 25, "context_unit": 25})
        self.assertEqual(dict(tracks["train"]), {"algo_unit": 5, "context_unit": 2})  # 2 spare + 3 ineligible algo
        self.assertEqual({s: len(v) for s, v in self.reps.items()}, {"private_dev": 50, "sealed_test": 50})
        for split, reps in self.reps.items():
            for rep in reps:
                meta = self.fams[rep["family_id"]]
                self.assertEqual(meta["split"], split)
                self.assertEqual(meta["canonical_holdout_member_id"], rep["id"])
                self.assertEqual(rep["sft"]["id"], rep["rl"]["id"])
        self.assertFalse(self.split_ids("private_dev") & self.split_ids("sealed_test"))
        report = self.manifest["population_report"]
        self.assertEqual(report["eligible_by_track"], {"algo_unit": 52, "context_unit": 50})
        self.assertEqual(report["holdout_members_suppressed"], 1)
        self.assertEqual(report["ineligibility_reasons"],
                         {"holdout_eligible_not_true": 4, "repaired_not_false": 1, "train_only_not_false": 4})

    def test_whole_family_grouping_across_views(self):
        sibling = self.sft[52]["id"]
        fid = next(f for f, m in self.fams.items() if sibling in m["member_ids"])
        self.assertEqual(self.fams[fid]["member_ids"], sorted([sibling, sibling + "_v2"]))
        self.assertIn(self.fams[fid]["split"], S.HOLDOUT_SPLITS)  # all 50 context families are held out
        self.assertEqual(self.fams[fid]["canonical_holdout_member_id"], sibling)

    def test_deterministic_and_permutation_invariant(self):
        order = list(range(len(self.sft)))
        random.Random(2026).shuffle(order)
        other, _ = populate(
            scaffold(), [self.sft[i] for i in order], [self.rl[i] for i in reversed(order)])
        self.assertEqual({f: m["split"] for f, m in other["families"].items()},
                         {f: m["split"] for f, m in self.fams.items()})
        self.assertEqual(other["stratum_counts"], self.manifest["stratum_counts"])

    def test_categories_are_stratified_within_track(self):
        per_cat = Counter((m["track"], m["category"], m["split"]) for m in self.fams.values())
        for cat in CTX_CATS:  # 25 per category, alternating dev/sealed
            self.assertLessEqual(abs(per_cat["context_unit", cat, "private_dev"]
                                     - per_cat["context_unit", cat, "sealed_test"]), 1)
        for cat in ALGO_CATS:
            held = per_cat["algo_unit", cat, "private_dev"] + per_cat["algo_unit", cat, "sealed_test"]
            self.assertGreaterEqual(held, 16)


class ShortageAndEligibilityTests(unittest.TestCase):
    def test_one_missing_context_family_stops_without_borrowing(self):
        sft, rl = fixture_rows(n_algo=60, broken_ctx=7)
        with self.assertRaisesRegex(S.SplitManifestError, r"context_unit: 49 eligible < 50 required"):
            populate(scaffold(), sft, rl)

    def test_assignment_never_borrows(self):
        fams = [{"family_id": f"a{i:03d}", "track": "algo_unit", "category": "c", "eligible_for_holdout": True}
                for i in range(200)]
        fams += [{"family_id": f"c{i:03d}", "track": "context_unit", "category": "c", "eligible_for_holdout": i != 0}
                 for i in range(50)]
        with self.assertRaisesRegex(S.SplitManifestError, "no cross-track borrowing"):
            S.assign_design_a_splits(fams)
        fams[-50]["eligible_for_holdout"] = True
        assignments, stats = S.assign_design_a_splits(fams)
        self.assertEqual(stats["split_track_counts"]["private_dev"], {"algo_unit": 25, "context_unit": 25})
        self.assertEqual(stats["split_track_counts"]["sealed_test"], {"algo_unit": 25, "context_unit": 25})

    def test_flags_must_be_explicit_on_every_member(self):
        ok, _ = pair(1, "algo_unit", "c")
        self.assertEqual(S.design_a_ineligibility([ok]), [])
        for key, bad in (("independently_verified", None), ("repaired", None), ("train_only", True),
                         ("holdout_eligible", False), ("repaired", True)):
            row = {k: v for k, v in ok.items() if k != key} if bad is None else ok | {key: bad}
            self.assertTrue(S.design_a_ineligibility([ok, row]), key)
        ctx, _ = pair(2, "context_unit", "c")
        self.assertEqual(S.design_a_ineligibility([ok, ctx]), ["mixed_track"])

    def test_paired_views_must_match(self):
        s, r = pair(1, "algo_unit", "c")
        S.pair_design_a_views([s], [r])
        for name, sft, rl in (("missing rl", [s], []), ("duplicate", [s, s], [r]),
                              ("flag", [s], [r | {"repaired": True}]), ("family", [s], [r | {"family_id": "x"}])):
            with self.subTest(name), self.assertRaises(S.SplitManifestError):
                S.pair_design_a_views(sft, rl)


class BuilderRoutingTests(DesignAFixture):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name: str, obj) -> Path:
        p = self.tmp / name
        if isinstance(obj, list):
            p.write_text("".join(json.dumps(r) + "\n" for r in obj))
        else:
            p.write_text(json.dumps(obj))
        return p

    def build(self, sft=None, rl=None, manifest=None, **kw) -> dict:
        s = self.write("sft.jsonl", self.sft if sft is None else sft)
        r = self.write("rl.jsonl", self.rl if rl is None else rl)
        m = self.write("design_a.json", self.manifest if manifest is None else manifest)
        return B.build([s], [r], self.tmp / "out", split_manifest_path=m, screens=screens(), **kw)

    def refused(self, *a, **kw) -> list[str]:
        with self.assertRaises(B.BuildError) as cm:
            self.build(*a, **kw)
        self.assertFalse((self.tmp / "out").exists(), "a refused build must write nothing")
        return cm.exception.violations

    def read(self, name: str) -> list[dict]:
        return [json.loads(x) for x in (self.tmp / "out" / name).read_text().splitlines()]

    def test_paired_routing_and_sealed_isolation(self):
        man = self.build()
        train, val, rl = self.read("sft_train.jsonl"), self.read("sft_val.jsonl"), self.read("rl_problems.jsonl")
        reps = {r["id"] for r in self.reps["private_dev"]}
        self.assertEqual({r["id"] for r in val}, reps)
        self.assertEqual(Counter(r["track"] for r in val), {"algo_unit": 25, "context_unit": 25})
        train_ids = self.split_ids("train")
        self.assertEqual({r["id"] for r in train}, train_ids)
        self.assertEqual({r["id"] for r in rl}, train_ids)
        sealed = B.sealed_identifiers(self.manifest)
        self.assertEqual(len(sealed & self.split_ids("sealed_test")), 50)
        for name in ("sft_train.jsonl", "sft_val.jsonl", "rl_problems.jsonl", "dataset_manifest.json"):
            text = (self.tmp / "out" / name).read_text()
            self.assertFalse([x for x in sealed if json.dumps(x) in text], name)
        dev = self.split_ids("private_dev")
        self.assertFalse({r["id"] for r in train + rl} & (dev | self.split_ids("sealed_test")))
        routing = man["design_a_routing"]
        self.assertEqual(routing["rules_hash"], self.manifest["rules_hash"])
        self.assertEqual(routing["sealed_rows_excluded"], 100)  # 50 families, both views
        self.assertEqual(routing["dev_members_excluded"], len(dev) - 50)
        self.assertEqual(man["outputs"]["sft_val.jsonl"]["rows"], 50)
        self.assertTrue(man["invariants"]["sealed_absent_from_outputs"])

    def test_sibling_is_excluded_with_its_family(self):
        sibling = self.sft[52]["id"] + "_v2"
        self.build()
        for name in ("sft_train.jsonl", "sft_val.jsonl", "rl_problems.jsonl"):
            self.assertNotIn(sibling, {r["id"] for r in self.read(name)})

    def test_unknown_and_alias_membership_refused(self):
        sealed_fid = next(f for f, m in self.fams.items() if m["split"] == "sealed_test")
        sealed_src = self.fams[sealed_fid]["source_family_ids"][0]
        train_id = next(i for i in sorted(self.split_ids("train")))
        new_s, new_r = pair(900, "algo_unit", "c", family_id=sealed_src)  # unknown id posing as a sealed sibling
        v = self.refused(sft=self.sft + [new_s], rl=self.rl + [new_r])
        self.assertTrue(any("unknown to the Design A manifest" in x for x in v), v)
        relabel = [r | {"family_id": sealed_src} if r["id"] == train_id else r for r in self.sft]
        v = self.refused(sft=relabel)  # a training row whose source family is sealed
        self.assertTrue(any("conflicting membership" in x for x in v), v)
        sealed_member = self.fams[sealed_fid]["member_ids"][0]
        train_src = next(r["family_id"] for r in self.sft if r["id"] == train_id)
        relabel = [r | {"family_id": train_src} if r["id"] == sealed_member else r for r in self.rl]
        v = self.refused(rl=relabel)  # a sealed row relabelled into a training family
        self.assertTrue(any("conflicting membership" in x for x in v), v)

    def test_ambiguous_manifest_membership_refused(self):
        m = copy.deepcopy(self.manifest)
        train_fid = next(f for f, x in m["families"].items() if x["split"] == "train")
        dev_fid = next(f for f, x in m["families"].items() if x["split"] == "private_dev")
        m["families"][train_fid]["member_ids"].append(m["families"][dev_fid]["member_ids"][0])
        v = self.refused(manifest=rehash(m))
        self.assertTrue(any("listed in families" in x for x in v), v)

    def test_view_disagreement_and_representative_tamper_refused(self):
        rep = self.reps["private_dev"][0]["id"]
        v = self.refused(rl=[r | {"category": "Other"} if r["id"] == rep else r for r in self.rl])
        self.assertTrue(any("views disagree" in x for x in v), v)
        v = self.refused(sft=[r | {"assistant": r["assistant"] + "\n"} if r["id"] == rep else r for r in self.sft])
        self.assertTrue(any("differs from the manifest-bound row" in x for x in v), v)
        sealed = self.reps["sealed_test"][0]["id"]
        flip = lambda rows: [r | {"repaired": True} if r["id"] == sealed else r for r in rows]  # noqa: E731
        v = self.refused(sft=flip(self.sft), rl=flip(self.rl))
        self.assertEqual([x for x in v if "not eligible" in x],
                         [f"holdout family {self.reps['sealed_test'][0]['family_id']}: member rows are not eligible "
                          "(repaired_not_false)"])

    def test_missing_or_changed_member_views_refused(self):
        train = min(self.split_ids("train"))
        sealed = min(self.split_ids("sealed_test"))
        self.refused(rl=[r for r in self.rl if r["id"] != train])
        self.refused(sft=[r for r in self.sft if r["id"] != sealed],
                     rl=[r for r in self.rl if r["id"] != sealed])
        self.refused(sft=[r | {"assistant": r["assistant"] + "\n"} if r["id"] == train else r
                          for r in self.sft])

    def test_rules_or_config_mismatch_refused(self):
        other = S.create_design_a_scaffold(prior_v3_files=fixture_prior_v3_files(), salt="another-salt")
        m, _ = populate(other, self.sft, self.rl)
        v = self.refused(manifest=m)
        self.assertTrue(any("not the bound" in x for x in v), v)
        cfg = design_a_config()
        cfg["decoding"]["private_dev"]["temperature"] = 0.9
        bad_cfg = self.write("cfg.json", cfg)
        v = self.refused(design_a_config_path=bad_cfg)
        self.assertTrue(any("Design A split manifest refused" in x for x in v), v)
        v = self.refused(manifest=scaffold())
        self.assertTrue(any("not populated" in x for x in v), v)
        with self.assertRaises(B.BuildError):
            self.build(holdout_path=self.write("h.json", ["fam_x"]))

    def test_sealed_screen_entries_are_redacted(self):
        sealed_id = sorted(self.split_ids("sealed_test"))[0]
        train_id = sorted(self.split_ids("train"))[0]

        def detector(sft, rl):
            return [], {"verdict_resolution": {"resolved": [[sealed_id, "t"], [train_id, "t"]]}}
        s, r = self.write("sft.jsonl", self.sft), self.write("rl.jsonl", self.rl)
        m = self.write("design_a.json", self.manifest)
        man = B.build([s], [r], self.tmp / "out", split_manifest_path=m, screens=screens(detector=detector))
        self.assertEqual(man["detector_v2"]["verdict_resolution"]["resolved"], [[train_id, "t"]])
        self.assertEqual(man["design_a_routing"]["sealed_entries_redacted_from_screen_info"], 1)


class ScoringBindingTests(DesignAFixture):
    def setUp(self):
        self.cfg = design_a_config()
        self.dev = {r["id"]: r["rl"] | {"family_id": r["family_id"]} for r in self.reps["private_dev"]}

    def score(self, completions, manifest=None, split="private_dev", tag="cand"):
        pool = FakePool()

        def fake_run(job_dir, image=None, run_timeout_s=None):
            return mock.Mock(status="ok", stdout="\n" + emitted_marker(pool.sources[-1]) + "\n", stderr="")
        with mock.patch.object(V2, "run_binary", fake_run), mock.patch.object(V2, "cleanup_job", lambda d: None):
            return V2.score_private_dev_completions_v2(
                completions, self.dev, eval_config=self.cfg, manifest=manifest or self.manifest,
                split_name=split, pool=pool, tag=tag)

    def completions(self):
        return [{"task_id": tid, "seed": s, "text": "```swift\nlet ok = 1\n```"} for tid in sorted(self.dev)
                for s in (101, 202)]

    def test_reports_bind_rules_hash_and_compare(self):
        a, b = self.score(self.completions()), self.score(self.completions(), tag="base")
        self.assertEqual(a["schema_version"], V2.DESIGN_A_REPORT_SCHEMA_VERSION)
        self.assertEqual(a["split_rules_hash"], self.manifest["rules_hash"])
        self.assertEqual(a["eval_config_hash"], self.cfg["config_hash"])
        self.assertEqual(len(a["task_outcomes"]), 100)
        self.assertTrue(all(o["passed"] for o in a["task_outcomes"]))
        V2.compare_private_dev_reports_v2(a, b, eval_config=self.cfg)
        V2.select_best_candidate_v2([a, b], eval_config=self.cfg)

    def test_mismatched_reports_rejected(self):
        a, b = self.score(self.completions()), self.score(self.completions(), tag="base")
        v2_cfg = json.loads((REPO / V2.V2_CONFIG_PATH).read_text())
        for name, mutate in (("rules", lambda r: r.__setitem__("split_rules_hash", "0" * 64)),
                             ("rules absent", lambda r: r.pop("split_rules_hash")),
                             ("config", lambda r: r.__setitem__("eval_config_hash", v2_cfg["config_hash"])),
                             ("schema", lambda r: r.__setitem__("schema_version", V2.EVAL_REPORT_V2_SCHEMA_VERSION))):
            with self.subTest(name):
                bad = copy.deepcopy(a)
                mutate(bad)
                with self.assertRaises(V2.ReportBindingError):
                    V2.compare_private_dev_reports_v2(bad, b, eval_config=self.cfg)
        with self.assertRaises(V2.ReportBindingError):  # a Design A report is not a v2 report
            V2.compare_private_dev_reports_v2(a, b, eval_config=v2_cfg)
        fewer = copy.deepcopy(b)
        fewer["task_outcomes"] = [o for o in fewer["task_outcomes"] if o["task_id"] != sorted(self.dev)[0]]
        with self.assertRaises(V2.ReportBindingError):
            V2.compare_private_dev_reports_v2(a, fewer, eval_config=self.cfg)
        with self.assertRaises(V2.ReportBindingError):
            V2.select_best_candidate_v2([a, fewer], eval_config=self.cfg)

    def test_problem_bound_to_representative(self):
        tid = min(self.dev)
        self.dev[tid]["tests"] += "\n"
        with self.assertRaises(V2.ReportBindingError):
            self.score(self.completions())

    def test_only_canonical_dev_representatives_scored(self):
        sibling = self.sft[52]["id"] + "_v2"
        for tid in (sibling, self.reps["sealed_test"][0]["id"], sorted(self.split_ids("train"))[0]):
            with self.subTest(tid), self.assertRaises((V2.ReportBindingError, S.SealedEvalLockedError)):
                self.score([{"task_id": tid, "seed": 101, "text": "x"}])
        with self.assertRaises(V2.ReportBindingError):
            self.score(self.completions(), manifest=scaffold())
        other, _ = populate(S.create_design_a_scaffold(prior_v3_files=fixture_prior_v3_files(), salt="x"), self.sft, self.rl)
        with self.assertRaises(V2.ReportBindingError):
            self.score(self.completions(), manifest=other)

    def test_sealed_lock(self):
        with self.assertRaises(S.SealedEvalLockedError):
            V2.assert_split_allowed_for_scoring_v2("sealed_test", self.cfg, self.manifest)
        sealed = self.reps["sealed_test"][0]
        with self.assertRaises(S.SealedEvalLockedError):
            S.route_augmented_records(self.manifest, [sealed["rl"]], purpose="sealed_test_eval")
        with self.assertRaises(S.LeakageError):
            S.route_augmented_records(self.manifest, [sealed["sft"]], purpose="sft_train")


if __name__ == "__main__":
    unittest.main()
