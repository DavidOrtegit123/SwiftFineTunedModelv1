"""Calibrated tier split rules: scaffold, verification and deterministic form-stratified assignment (offline)."""
from __future__ import annotations

import copy
import unittest
from collections import Counter

from data_gen import round4_tier_split as TS
from data_gen import round4_tier_spec as S
from data_gen.round4_split import SplitManifestError


def pool(counts: dict[str, int], batch: str = "full_1") -> dict[str, dict]:
    return {f"fam_{form}_{i:03d}": {"form": form, "batch": batch} for form, n in counts.items() for i in range(n)}


def rehash(m: dict) -> dict:
    m["manifest_hash"] = TS.compute_tier_manifest_hash(m)
    return m


class ScaffoldTests(unittest.TestCase):
    def setUp(self):
        self.m = TS.create_tier_scaffold()

    def test_scaffold_verifies_empty_and_locked(self):
        TS.verify_tier_manifest(self.m, populated=False)
        self.assertEqual((self.m["families"], self.m["families_frozen"], self.m["status"]), ({}, False, "scaffold"))
        guard = self.m["rules"]["sealed_guard"]
        self.assertEqual(guard, {"sealed_split": "sealed_cal", "sealed_eval_locked": True,
                                 "allow_sealed_scoring": False, "max_sealed_evaluations": 1,
                                 "requires_astra_finalist_lock": True})
        self.assertEqual(self.m["rules"]["splits"], ["dev_cal", "sealed_cal"])
        self.assertEqual(self.m["rules"]["eligibility"]["exclude_batch_prefix"], "pilot_")
        with self.assertRaises(SplitManifestError):
            TS.verify_tier_manifest(self.m, populated=True)

    def test_tampering_is_refused(self):
        for mutate in (lambda m: m["rules"]["sealed_guard"].update(sealed_eval_locked=False),
                       lambda m: m["rules"].update(salt="other"),
                       lambda m: m["rules"]["size"].update(minimum_per_split=50),
                       lambda m: m["rules"]["eval_config_base"].update(config_hash="0" * 64),
                       lambda m: m.update(families={"fam_x": {}})):
            m = copy.deepcopy(self.m)
            mutate(m)
            with self.assertRaises(SplitManifestError):
                TS.verify_tier_manifest(rehash(m))
        m = copy.deepcopy(self.m)
        m["status"] = "frozen"
        with self.assertRaises(SplitManifestError):  # hash not updated
            TS.verify_tier_manifest(m)
        with self.assertRaises(SplitManifestError):
            TS.verify_tier_manifest(self.m, expected_rules_hash="0" * 64)


class AssignmentTests(unittest.TestCase):
    def test_exact_quotas_alternation_and_determinism(self):
        fams = pool({"algorithm": 90, "context_function": 70, "context_type": 66})
        a, stats = TS.assign_tier_splits(fams)
        self.assertEqual(stats["per_split"], 100)
        self.assertEqual(stats["surplus"], {"algorithm": 10, "context_function": 10, "context_type": 6})
        for split in S.SPLITS:
            got = Counter(fams[f]["form"] for f, s in a.items() if s == split)
            self.assertEqual(dict(got), S.form_quotas(100))
        self.assertEqual(a, TS.assign_tier_splits(dict(reversed(list(fams.items()))))[0])
        other, _ = TS.assign_tier_splits(fams, salt="another-salt")
        self.assertNotEqual(a, other)

    def test_reduced_size_and_shortage(self):
        fams = pool({"algorithm": 90, "context_function": 70, "context_type": 53})
        a, stats = TS.assign_tier_splits(fams)
        self.assertEqual(stats["per_split"], 88)
        with self.assertRaises(SplitManifestError):
            TS.assign_tier_splits(pool({"algorithm": 90, "context_function": 70, "context_type": 47}))

    def test_pilot_and_unknown_forms_refused(self):
        fams = pool({"algorithm": 90, "context_function": 70, "context_type": 66})
        fams.update(pool({"algorithm": 1}, batch="pilot_1"))
        with self.assertRaises(SplitManifestError):
            TS.assign_tier_splits(fams)
        with self.assertRaises(SplitManifestError):
            TS.assign_tier_splits({"fam_x": {"form": "algo", "batch": "full_1"}})

    def test_populated_family_verification(self):
        fams = pool({"algorithm": 80, "context_function": 60, "context_type": 60})
        a, _ = TS.assign_tier_splits(fams)
        families = {fid: {"split": s, "form": fams[fid]["form"], "track": S.FORM_TRACK[fams[fid]["form"]],
                          "batch": "full_1", "representative_sha256": {"sft": "a" * 64, "rl": "b" * 64}}
                    for fid, s in a.items()}
        TS._verify_families(families)
        broken = copy.deepcopy(families)
        next(iter(broken.values()))["batch"] = "pilot_2"
        with self.assertRaises(SplitManifestError):
            TS._verify_families(broken)
        lopsided = copy.deepcopy(families)
        fid = next(f for f, m in lopsided.items() if m["split"] == "dev_cal")
        lopsided[fid]["split"] = "sealed_cal"
        with self.assertRaises(SplitManifestError):
            TS._verify_families(lopsided)


# ---------------------------------------------------------------------------------------------- populate and freeze

FULL_PARTS = ({"algorithm": 4, "context_function": 0, "context_type": 1},
              {"algorithm": 76, "context_function": 60, "context_type": 59})


def no_heldout(**_):
    return False, ""


class FreezeTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.scaffold = TS.create_tier_scaffold()

    def tearDown(self):
        self._tmp.cleanup()

    def parts(self, name="r", second=None, tags=("a", "b"), batch="full_1"):
        from tests.test_round4_tier_eval import write_pilot
        return [write_pilot(self.tmp / name / "p1", counts=dict(FULL_PARTS[0]), batch=batch, tag=tags[0],
                            start_index=0, attempts=40),
                write_pilot(self.tmp / name / "p2", counts=dict(FULL_PARTS[1]), batch=batch, tag=tags[1],
                            **({"start_index": 40, "attempts": 746} | (second or {})))]

    def freeze(self, dirs, **kw):
        sft, rl, runs = TS.load_tier_runs(dirs)
        return TS.populate_tier_manifest(self.scaffold, sft, rl, runs=runs, held_out=kw.pop("held_out", no_heldout),
                                         **kw)

    def test_freeze_two_parts(self):
        from data_gen.round4_split import design_a_row_sha256
        dirs = self.parts()
        frozen = self.freeze(dirs)
        TS.verify_tier_manifest(frozen, populated=True, expected_rules_hash=self.scaffold["rules_hash"])
        self.assertEqual((frozen["status"], frozen["families_frozen"]), ("populated_frozen", True))
        per = Counter((m["split"], m["form"]) for m in frozen["families"].values())
        for split in S.SPLITS:
            self.assertEqual({f: per[(split, f)] for f in S.FORMS},
                             {"algorithm": 40, "context_function": 30, "context_type": 30})
        sft, rl, _ = TS.load_tier_runs(dirs)
        by_id = {r["id"]: r for r in rl}
        sft_by_id = {r["id"]: r for r in sft}
        for fid, m in frozen["families"].items():
            self.assertEqual(m["representative_sha256"]["rl"], design_a_row_sha256(by_id[m["member_id"]]))
            self.assertEqual(m["representative_sha256"]["sft"], design_a_row_sha256(sft_by_id[m["member_id"]]))
            self.assertEqual(fid, by_id[m["member_id"]]["family_id"])
        rep = frozen["population_report"]
        self.assertEqual((rep["input_ids"], rep["assigned"], rep["unassigned"]), (200, 200, 0))
        self.assertEqual(len(rep["runs"]), 2)
        self.assertEqual(rep["held_out_rechecked_views"], 400)
        again = self.freeze(dirs)
        self.assertEqual({k: v["split"] for k, v in again["families"].items()},
                         {k: v["split"] for k, v in frozen["families"].items()})

    def test_freeze_refusals(self):
        import json
        with self.assertRaises(SplitManifestError):  # pilot batch
            TS.load_tier_runs(self.parts(name="pilot", batch="pilot_1"))
        dirs = self.parts(name="dup", tags=("a", "a"))
        with self.assertRaises(SplitManifestError):  # duplicate ids across parts
            self.freeze(dirs)
        with self.assertRaises(SplitManifestError):  # overlapping slot ranges
            TS.load_tier_runs(self.parts(name="ov", second={"start_index": 10}))
        with self.assertRaises(SplitManifestError):  # held-out hit is a hard refusal
            self.freeze(self.parts(name="ho"), held_out=lambda **kw: (True, "ngram_overlap:humaneval:x"))
        with self.assertRaises(SplitManifestError):  # already frozen scaffold
            frozen = self.freeze(self.parts(name="ff"))
            sft, rl, runs = TS.load_tier_runs(self.parts(name="ff2", tags=("c", "d")))
            TS.populate_tier_manifest(frozen, sft, rl, runs=runs, held_out=no_heldout)
        for i, (view, field, value) in enumerate((("rl", "form", "algorithm"), ("sft", "repaired", True),
                                                  ("rl", "source", "other"), ("sft", "holdout_eligible", False))):
            dirs = self.parts(name=f"bad{i}", tags=(f"e{i}", f"f{i}"))
            path = dirs[1] / f"{view}.jsonl"
            rows = [json.loads(l) for l in path.read_text().splitlines()]
            target = next(r for r in rows if r.get(field) != value)
            target[field] = value
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaises(SplitManifestError, msg=f"{view}.{field}"):
                self.freeze(dirs)


if __name__ == "__main__":
    unittest.main()
