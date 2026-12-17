"""Full-v3 coverage screen of the frozen calibrated tier (offline, fixtures only)."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from data_gen import round4_tier_v3_screen as V


def swift_fn(name: str, op: str) -> str:
    return (f"func {name}(_ values: [Int], limit: Int) -> [Int] {{\n"
            f"    var out: [Int] = []\n"
            f"    for v in values where v {op} limit {{\n"
            f"        out.append(v * 3 + 1)\n"
            f"    }}\n"
            f"    return out.sorted()\n"
            f"}}\n")


def clean_fn(name: str) -> str:
    return (f"struct {name.capitalize()}Gauge {{\n"
            f"    let readings: [Double]\n"
            f"    func {name}() -> Double? {{\n"
            f"        guard let top = readings.max() else {{ return nil }}\n"
            f"        return top / Double(readings.count)\n"
            f"    }}\n"
            f"}}\n")


def other_fn(name: str) -> str:
    return (f"enum {name.capitalize()}Error: Error {{ case empty }}\n"
            f"func {name}(_ text: String) throws -> [Character] {{\n"
            f"    if text.isEmpty {{ throw {name.capitalize()}Error.empty }}\n"
            f"    return Array(Set(text.lowercased())).filter {{ $0.isLetter }}\n"
            f"}}\n")


def row(rid: str, family: str, name: str, op: str, prompt: str) -> dict:
    code = {"clean": clean_fn, "other": other_fn}[op](name) if op in ("clean", "other") else swift_fn(name, op)
    return {"id": rid, "family_id": family, "user": prompt,
            "assistant": f"```swift\n{code}```", "tests": f"assert({name}([1], limit: 0) == [4])"}


CLEAN_PROMPT = "Return the doubled odd entries of a list of temperatures, keeping their original order."
SEEDED_PROMPT = "Collect each value above a limit, transform it, and return the results in ascending order."


def write_corpus(root: Path, rows_by_file: dict[str, list[dict]]) -> dict[str, str]:
    root.mkdir(parents=True, exist_ok=True)
    pins = {}
    for name, rows in rows_by_file.items():
        data = "".join(json.dumps(r) + "\n" for r in rows).encode()
        (root / name).write_bytes(data)
        pins[name] = hashlib.sha256(data).hexdigest()
    return pins


def corpus_rows() -> dict[str, list[dict]]:
    return {"sft_train.jsonl": [row("v3_a", "v3fam_a", "pickAbove", ">", SEEDED_PROMPT)],
            "sft_val.jsonl": [row("v3_b", "v3fam_b", "lettersOnce", "other", "Count vowels in a sentence.")],
            "rl_problems.jsonl": [row("v3_c", "v3fam_c", "uniqueGlyphs", "other", "Find duplicates in an array.")]}


def family(split: str, form: str, rid: str, name: str, op: str, prompt: str) -> dict:
    r = row(rid, f"fam_{rid}", name, op, prompt)
    return {"split": split, "form": form, "member_id": rid, "sft": dict(r), "rl": dict(r)}


class TempCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class IndexTests(TempCase):
    def test_pins_match_the_full_audit(self):
        self.assertEqual(V.FULL_V3_PINS["sft_train.jsonl"][:8], "ceaa4341")
        self.assertEqual(V.FULL_V3_PINS["sft_val.jsonl"][:8], "591426ae")
        self.assertEqual(V.FULL_V3_PINS["rl_problems.jsonl"][:8], "3177bf49")

    def test_builds_index_and_counts_rows(self):
        pins = write_corpus(self.tmp / "v3", corpus_rows())
        index, counts = V.build_full_v3_index(self.tmp / "v3", pins)
        self.assertEqual(counts, {"rl_problems.jsonl": 1, "sft_train.jsonl": 1, "sft_val.jsonl": 1})
        self.assertEqual(len(index.entries), 3)

    def test_refuses_hash_mismatch(self):
        pins = write_corpus(self.tmp / "v3", corpus_rows())
        pins["sft_val.jsonl"] = "0" * 64
        with self.assertRaises(V.V3ScreenError):
            V.build_full_v3_index(self.tmp / "v3", pins)

    def test_refuses_missing_file(self):
        pins = write_corpus(self.tmp / "v3", corpus_rows())
        (self.tmp / "v3" / "rl_problems.jsonl").unlink()
        with self.assertRaises(V.V3ScreenError):
            V.build_full_v3_index(self.tmp / "v3", pins)

    def test_refuses_empty_file_even_when_pinned(self):
        rows = corpus_rows()
        rows["sft_val.jsonl"] = []
        pins = write_corpus(self.tmp / "v3", rows)
        with self.assertRaises(V.V3ScreenError):
            V.build_full_v3_index(self.tmp / "v3", pins)


class ScreenTests(TempCase):
    def setUp(self):
        super().setUp()
        pins = write_corpus(self.tmp / "v3", corpus_rows())
        self.index, _ = V.build_full_v3_index(self.tmp / "v3", pins)

    def families(self) -> dict[str, dict]:
        return {
            "fam_d1": family("dev_cal", "algorithm", "d1", "pickAbove", ">", SEEDED_PROMPT),
            "fam_d2": family("dev_cal", "context_type", "d2", "peakRatio", "clean", CLEAN_PROMPT),
            "fam_s1": family("sealed_cal", "algorithm", "s1secret", "pickAbove", ">", SEEDED_PROMPT),
            "fam_s2": family("sealed_cal", "context_function", "s2secret", "meanSpread", "clean", CLEAN_PROMPT),
        }

    def test_seeded_dev_match_is_flagged_and_clean_family_is_not(self):
        agg, dev_hits = V.screen_families(self.families(), self.index)
        self.assertEqual(agg["by_split"]["dev_cal"], {"families": 2, "families_hit": 1})
        self.assertEqual(agg["by_split_form"]["dev_cal"]["algorithm"], {"families": 1, "families_hit": 1})
        self.assertEqual(agg["by_split_form"]["dev_cal"]["context_type"], {"families": 1, "families_hit": 0})
        self.assertEqual([h["member_id"] for h in dev_hits], ["d1"])
        self.assertTrue(all(m["corpus_file"] == "sft_train.jsonl" for m in dev_hits[0]["matches"]))
        self.assertEqual(agg["reason_kinds"]["dev_cal"], {"exact_prompt_raw_hash": 1})  # first check that fires

    def test_sealed_hits_are_counted_without_identifiers(self):
        agg, dev_hits = V.screen_families(self.families(), self.index)
        self.assertEqual(agg["by_split"]["sealed_cal"], {"families": 2, "families_hit": 1})
        self.assertTrue(all(h["split"] == "dev_cal" for h in dev_hits))
        text = json.dumps(agg)
        for secret in ("s1secret", "s2secret", "fam_s1", "fam_s2", "v3_a"):
            self.assertNotIn(secret, text)

    def test_every_family_needs_both_views(self):
        fams = self.families()
        del fams["fam_d2"]["sft"]
        with self.assertRaises(V.V3ScreenError):
            V.screen_families(fams, self.index)


class FrozenViewTests(TempCase):
    def test_returns_both_splits_and_refuses_changed_rows(self):
        from data_gen import round4_tier_split as TS
        from tests.test_round4_tier_split import FULL_PARTS, no_heldout
        from tests.test_round4_tier_eval import write_pilot
        dirs = [write_pilot(self.tmp / "p1", counts=dict(FULL_PARTS[0]), batch="full_1", tag="a",
                            start_index=0, attempts=40),
                write_pilot(self.tmp / "p2", counts=dict(FULL_PARTS[1]), batch="full_1", tag="b",
                            start_index=40, attempts=746)]
        sft, rl, runs = TS.load_tier_runs(dirs)
        manifest = TS.populate_tier_manifest(TS.create_tier_scaffold(), sft, rl, runs=runs, held_out=no_heldout)
        fams = V.frozen_tier_families(manifest, dirs)
        self.assertEqual(len(fams), 200)
        self.assertEqual(sum(f["split"] == "sealed_cal" for f in fams.values()), 100)
        self.assertTrue(all({"sft", "rl", "form", "member_id"} <= set(f) for f in fams.values()))
        lines = (dirs[1] / "rl.jsonl").read_text().splitlines()
        first = json.loads(lines[0])
        first["tests"] = first.get("tests", "") + "\n// edited"
        lines[0] = json.dumps(first)
        (dirs[1] / "rl.jsonl").write_text("\n".join(lines) + "\n")
        with self.assertRaises(V.V3ScreenError):
            V.frozen_tier_families(manifest, dirs)


class OutputTests(TempCase):
    def test_writes_private_modes_and_refuses_overwrite(self):
        out = self.tmp / "screen"
        V.write_private(out, {"schema_version": V.SCREEN_SCHEMA_VERSION}, [{"member_id": "d1"}])
        self.assertEqual(stat.S_IMODE(os.stat(out).st_mode), 0o700)
        for name in ("aggregate.json", "dev_hits.jsonl"):
            self.assertEqual(stat.S_IMODE(os.stat(out / name).st_mode), 0o600)
        with self.assertRaises(V.V3ScreenError):
            V.write_private(out, {}, [])


if __name__ == "__main__":
    unittest.main()
