"""Calibrated tier scoring: tier config binding, v2-equivalent persisted scoring, the job ledger and the pilot report.

Fakes only: no Docker, no Swift execution, no model. The v2 scorer is the reference for outcome equivalence.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from data_gen import round4_tier_spec as S
from data_gen import round4_tier_synth as T
from data_gen.round4_split import SealedEvalLockedError
from data_gen.round4_tier_split import create_tier_scaffold
from eval import round4_eval_v2 as V2
from eval import round4_tier_eval as E
from eval.round4_eval import EvalConfigError
from tests.test_round4_eval_v2 import PROBLEMS, FakePool, emitted_marker, v2_config
from tests.test_round4_tier_synth import FIXTURES

REPO = Path(__file__).resolve().parents[1]


def base_and_manifest():
    base = json.loads((REPO / V2.DESIGN_A_CONFIG_PATH).read_text())
    return base, create_tier_scaffold()


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.base, self.manifest = base_and_manifest()
        self.patch = mock.patch.object(E, "load_tier_provenance", lambda repo=REPO: (self.base, self.manifest))
        self.patch.start()
        self.cfg = E.build_eval_config_tier(self.base, self.manifest)

    def tearDown(self):
        self.patch.stop()
        self._tmp.cleanup()


# ---------------------------------------------------------------------------------------------- config

class ConfigTests(TempDirCase):
    def test_config_inherits_design_a_and_binds_rules(self):
        E.verify_eval_config_tier(self.cfg)
        for k in ("decoding", "compiler", "prompt_format", "marker_policy", "scoring", "seeds"):
            self.assertEqual(self.cfg[k], self.base[k], k)
        self.assertEqual(self.cfg["provenance"]["split_rules_hash"], self.manifest["rules_hash"])
        self.assertEqual(self.cfg["provenance"]["base_config_hash"], self.base["config_hash"])
        self.assertEqual(self.cfg["tier"]["pilot"]["form_quotas"], S.form_quotas(40))
        self.assertEqual(self.cfg["tier"]["pilot"]["band_inclusive"], ["3/20", "1/2"])
        self.assertTrue(self.cfg["decoding"]["sealed_test"]["locked"])

    def test_tampering_refused(self):
        for mutate in (lambda c: c["decoding"]["private_dev"].update(temperature=0.7),
                       lambda c: c["compiler"].update(run_timeout_s=50),
                       lambda c: c["tier"]["pilot"].update(max_rounds=3),
                       lambda c: c["provenance"].update(split_rules_hash="0" * 64),
                       lambda c: c["decoding"]["sealed_test"].update(locked=False)):
            c = copy.deepcopy(self.cfg)
            mutate(c)
            c["config_hash"] = V2.compute_eval_config_v2_hash(c)
            with self.assertRaises(EvalConfigError):
                E.verify_eval_config_tier(c)
        c = copy.deepcopy(self.cfg)
        c["tier"]["scorable_splits"].append("sealed_cal")
        with self.assertRaises(EvalConfigError):  # hash not updated
            E.verify_eval_config_tier(c)

    def test_split_guard(self):
        E.assert_tier_split_allowed("pilot", self.cfg)
        with self.assertRaises(SealedEvalLockedError):
            E.assert_tier_split_allowed("sealed_cal", self.cfg)
        with self.assertRaises(SealedEvalLockedError):
            E.assert_tier_split_allowed("sealed_test", self.cfg)
        missing = self.tmp / "no_split.json"
        for split in ("dev_cal", "private_dev", "train"):
            with self.assertRaises(V2.ReportBindingError):
                E.assert_tier_split_allowed(split, self.cfg, manifest_path=missing)

    def test_on_disk_scaffold_when_present(self):
        self.patch.stop()
        try:
            paths = (REPO / E.TIER_CONFIG_PATH, REPO / E.TIER_MANIFEST_PATH)
            if not all(p.exists() for p in paths):
                self.skipTest("tier scaffold files not written yet")
            from data_gen.round4_tier_split import verify_tier_manifest
            manifest = json.loads(paths[1].read_text())
            verify_tier_manifest(manifest, populated=False)
            E.verify_eval_config_tier(json.loads(paths[0].read_text()))
        finally:
            self.patch.start()


# ---------------------------------------------------------------------------------------------- scoring

def behave(src: str):
    marker = emitted_marker(src)
    if "case_pass" in src:
        return SimpleNamespace(status="ok", stdout=f"out\n{marker}\n", stderr="", exit_code=0)
    if "case_fail" in src:
        return SimpleNamespace(status="ok", stdout="out\n", stderr="", exit_code=0)
    if "case_timeout" in src:
        return SimpleNamespace(status="timeout", stdout="", stderr="", exit_code=None)
    if "case_crash" in src:
        return SimpleNamespace(status="nonzero", stdout=f"partial\n{marker}\n", stderr="Fatal error: boom",
                               exit_code=132)
    if "case_double" in src:
        return SimpleNamespace(status="ok", stdout=f"{marker}\n{marker}\n", stderr="", exit_code=0)
    raise AssertionError("unscripted source")


def comp(tid, seed, code=None, text=None):
    return {"task_id": tid, "seed": seed, "text": text if text is not None else f"```swift\n{code}\n```"}


MIXED = [
    comp("t1", 101, "func f() -> Int { 1 } // case_pass"),
    comp("t2", 101, "func g() -> Int { 2 } // case_fail"),
    comp("t1", 202, "func f() -> Int { 1 } // case_timeout"),
    comp("t2", 202, "func g() -> Int { 2 } // case_crash"),
    comp("t1", 303, "func f() -> Int { 1 } // case_double"),
    comp("t1", 404, text=""),
    comp("t1", 505, "let s = \"__SWIFT_UNIT_PASS\""),
    comp("t1", 606, text="<think>unfinished"),
]


def run_v2(completions, pool):
    def fake_run(job_dir, image=None, run_timeout_s=None):
        return behave(pool.sources[-1])
    with mock.patch.object(V2, "run_binary", fake_run), mock.patch.object(V2, "cleanup_job", lambda d: None):
        return V2.score_private_dev_completions_v2(completions, PROBLEMS, eval_config=v2_config(),
                                                   split_name="private_dev", pool=pool)["task_outcomes"]


def run_tier(completions, pool, ledger, fake_run=None):
    cfg = v2_config()
    fake_run = fake_run or (lambda job_dir, image=None, run_timeout_s=None: behave(pool.sources[-1]))
    with mock.patch.object(E, "run_binary", fake_run), mock.patch.object(E, "cleanup_job", lambda d: None):
        return E.score_jobs(completions, PROBLEMS, flags=tuple(cfg["compiler"]["flags"]),
                            run_timeout_s=int(cfg["compiler"]["run_timeout_s"]),
                            thinking=cfg["prompt_format"]["thinking"], pool=pool, ledger=ledger)


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class PersistedScoringTests(TempDirCase):
    def test_outcomes_equal_v2(self):
        with E.JobLedger(self.tmp / "ledger.jsonl") as ledger:
            mine = run_tier(MIXED, FakePool(), ledger)
        self.assertEqual(mine, run_v2(MIXED, FakePool()))
        self.assertEqual([o["status"] for o in mine], ["pass", "test_fail", "timeout", "test_fail", "test_fail",
                                                       "empty_code", "marker_in_code", "thinking_leak"])
        stderr = "error: cannot find 'h' in scope near print(\"\\n{SOURCE_MARKER}\")"
        with E.JobLedger(self.tmp / "ledger2.jsonl") as ledger2:
            mine = run_tier(MIXED[:2], FakePool(compile_ok=False, stderr=stderr), ledger2)
        self.assertEqual(mine, run_v2(MIXED[:2], FakePool(compile_ok=False, stderr=stderr)))
        self.assertTrue(all(o["status"] == "compile_error" for o in mine))
        raws = [r for r in read(self.tmp / "ledger2.jsonl") if r["type"] == "raw"]
        self.assertEqual([r["stage"] for r in raws], ["compile", "compile"])
        self.assertTrue(all("__SWIFT_UNIT_PASS_" not in r["stderr_head"] for r in raws))

    def test_ledger_records_everything(self):
        ledger = E.JobLedger(self.tmp / "ledger.jsonl")
        run_tier(MIXED, FakePool(), ledger)
        ledger.close()
        s = E.ledger_summary(self.tmp / "ledger.jsonl")
        self.assertEqual(s, {"planned": 8, "started": 8, "raw": 5, "finished": 8, "job_errors": 0,
                             "stopped": False, "done": True, "unsent": 0})
        crash = next(r for r in read(self.tmp / "ledger.jsonl") if r["type"] == "raw" and r["status"] == "nonzero")
        self.assertEqual((crash["stage"], crash["exit_code"], crash["stderr_head"]), ("run", 132, "Fatal error: boom"))
        self.assertEqual(stat.S_IMODE(os.stat(self.tmp / "ledger.jsonl").st_mode), 0o600)
        with self.assertRaises(FileExistsError):
            E.JobLedger(self.tmp / "ledger.jsonl")

    def test_raw_record_survives_a_later_guard(self):
        calls = {"n": 0}
        real = E.marker_line_passed

        def guard(stdout, marker):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("guard tripped")
            return real(stdout, marker)

        ledger = E.JobLedger(self.tmp / "ledger.jsonl")
        with mock.patch.object(E, "marker_line_passed", guard):
            with self.assertRaises(RuntimeError):
                run_tier(MIXED, FakePool(), ledger)
        ledger.close()
        recs = read(self.tmp / "ledger.jsonl")
        keys = [E.job_key(c) for c in MIXED]
        raw = [r for r in recs if r["type"] == "raw"]
        self.assertEqual([r["job"] for r in raw], keys[:2])
        self.assertEqual((raw[1]["status"], raw[1]["exit_code"]), ("ok", 0))
        stop = next(r for r in recs if r["type"] == "stop")
        self.assertEqual((stop["finished"], stop["failed"], stop["submitted_unfinished"]), (keys[:1], keys[1:2], []))
        self.assertEqual(stop["unsent"], keys[2:])
        self.assertEqual(E.ledger_summary(self.tmp / "ledger.jsonl")["unsent"], 6)

    def test_stderr_head_is_bounded_and_redacted(self):
        marker = V2.new_job_marker()
        head = E._stderr_head("é" * 3000 + marker + "x" * 5000, marker)
        self.assertLessEqual(len(head.encode("utf-8")), E.STDERR_HEAD_BYTES)
        self.assertNotIn("__SWIFT_UNIT_PASS_", head)

    def test_public_entry_guards_before_any_job(self):
        pool = FakePool()
        for split, exc in (("sealed_cal", SealedEvalLockedError), ("dev_cal", V2.ReportBindingError)):
            with self.assertRaises(exc):
                E.score_completions_persisted(MIXED, PROBLEMS, eval_config=self.cfg, split_name=split, pool=pool,
                                              ledger=None, manifest_path=self.tmp / "no_split.json")
        tagged = [dict(MIXED[0], split="sealed_cal")]
        with self.assertRaises(SealedEvalLockedError):
            E.score_completions_persisted(tagged, PROBLEMS, eval_config=self.cfg, split_name="pilot", pool=pool,
                                          ledger=None)
        self.assertEqual(pool.sources, [])
        with self.assertRaises(V2.ReportBindingError), E.JobLedger(self.tmp / "l3.jsonl") as l3:
            run_tier([comp("t9", 101, "x")], FakePool(), l3)
        with self.assertRaises(V2.ReportBindingError), E.JobLedger(self.tmp / "l4.jsonl") as l4:
            run_tier([MIXED[0], MIXED[0]], FakePool(), l4)


# ---------------------------------------------------------------------------------------------- pilot

def write_pilot(root: Path, counts=None, batch="pilot_1", tag="t", **summary_over) -> Path:
    counts = counts or S.form_quotas(40)
    sft_rows, rl_rows = [], []
    for form, n in counts.items():
        spec = next(T.slot(i) for i in range(10) if T.slot(i)["form"] == form)
        for k in range(n):
            sft, rl = T.make_tier_rows(f"r4cal_{batch}_{tag}_{form}_{k:03d}", spec, FIXTURES[form], model="m",
                                       cross_model="c", cross_family=True, batch=batch)
            sft_rows.append(sft)
            rl_rows.append(rl)
    root.mkdir(parents=True)
    for name, rows in (("sft.jsonl", sft_rows), ("rl.jsonl", rl_rows)):
        (root / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {"version": S.TIER_VERSION, "batch": batch, "spec_level": "core", "retained_by_form": counts,
               "retained_ids": [r["id"] for r in rl_rows], **summary_over}
    (root / "summary.json").write_text(json.dumps(summary))
    return root


class PilotTests(TempDirCase):
    def test_load_complete_pilot(self):
        problems, sha, summary = E.load_pilot_problems(write_pilot(self.tmp / "p"))
        self.assertEqual(len(problems), 40)
        self.assertEqual(len(sha), 64)
        self.assertEqual({r["category"] for r in problems.values()}, set(S.FORMS))

    def test_refusals(self):
        bad = {
            "incomplete": dict(counts={"algorithm": 15, "context_function": 12, "context_type": 12}),
            "not a pilot": dict(batch="full_1"),
            "dry run": dict(dry_run=True),
            "wrong version": dict(version="r4-cal-tier-v0"),
            "ids": dict(retained_ids=["x"]),
        }
        for i, (why, kw) in enumerate(bad.items()):
            counts = kw.pop("counts", None)
            batch = kw.pop("batch", "pilot_1")
            if batch != "pilot_1":
                path = write_pilot(self.tmp / f"b{i}", batch=batch)
            else:
                path = write_pilot(self.tmp / f"b{i}", counts=counts, **kw)
            with self.assertRaises(E.PilotError, msg=why):
                E.load_pilot_problems(path)

    def two_parts(self, name="m", first=None, second=None, tags=("a", "b")):
        first = {"counts": {"algorithm": 10, "context_function": 7, "context_type": 2}, "start_index": 0,
                 "attempts": 52} | (first or {})
        second = {"counts": {"algorithm": 6, "context_function": 5, "context_type": 10}, "start_index": 52,
                  "attempts": 74} | (second or {})
        return [write_pilot(self.tmp / name / "p1", tag=tags[0], **first),
                write_pilot(self.tmp / name / "p2", tag=tags[1], **second)]

    def test_load_pilot_in_two_parts(self):
        parts = self.two_parts()
        problems, sha, summary = E.load_pilot_problems(parts)
        self.assertEqual(len(problems), 40)
        raw = b"".join((p / "rl.jsonl").read_bytes() for p in parts)
        self.assertEqual(sha, hashlib.sha256(raw).hexdigest())
        self.assertEqual((summary["batch"], summary["spec_level"]), ("pilot_1", "core"))
        self.assertEqual(summary["retained_by_form"], S.form_quotas(40))
        self.assertEqual([x["dir"] for x in summary["parts"]], [str(p) for p in parts])
        self.assertEqual(list(problems), [json.loads(l)["id"] for p in parts for l in (p / "rl.jsonl").read_text().splitlines()])
        # One directory still hashes exactly its own rl.jsonl.
        one = write_pilot(self.tmp / "single")
        self.assertEqual(E.load_pilot_problems(one)[1], hashlib.sha256((one / "rl.jsonl").read_bytes()).hexdigest())
        self.assertEqual(E.load_pilot_problems([one])[1], E.load_pilot_problems(one)[1])

    def test_two_part_refusals(self):
        cases = {
            "same ids": dict(tags=("a", "a")),
            "overlapping slots": dict(second={"start_index": 40}),
            "out of order": dict(first={"start_index": 200}),
            "batch differs": dict(second={"batch": "pilot_2"}),
            "spec differs": dict(second={"spec_level": "basic"}),
            "combined quota": dict(second={"counts": {"algorithm": 6, "context_function": 5, "context_type": 9}}),
        }
        for i, (why, kw) in enumerate(cases.items()):
            with self.assertRaises(E.PilotError, msg=why):
                E.load_pilot_problems(self.two_parts(name=f"r{i}", **kw))
        with self.assertRaises(E.PilotError):
            E.load_pilot_problems([])
        p = self.two_parts(name="dup")
        with self.assertRaises(E.PilotError):
            E.load_pilot_problems([p[0], p[0]])

    def frozen_tier(self, name="t"):
        from data_gen import round4_tier_split as TS
        dirs = [write_pilot(self.tmp / name / "p1", counts={"algorithm": 4, "context_function": 0, "context_type": 1},
                            batch="full_1", tag="a", start_index=0, attempts=40),
                write_pilot(self.tmp / name / "p2", counts={"algorithm": 76, "context_function": 60,
                                                            "context_type": 59},
                            batch="full_1", tag="b", start_index=40, attempts=746)]
        sft, rl, runs = TS.load_tier_runs(dirs)
        frozen = TS.populate_tier_manifest(self.manifest, sft, rl, runs=runs, held_out=lambda **kw: (False, ""))
        path = self.tmp / name / "split.json"
        path.write_text(json.dumps(frozen))
        return dirs, path, frozen

    def test_dev_cal_binding(self):
        dirs, path, frozen = self.frozen_tier()
        E.assert_tier_split_allowed("dev_cal", self.cfg, manifest_path=path)
        with self.assertRaises(SealedEvalLockedError):
            E.assert_tier_split_allowed("sealed_cal", self.cfg, manifest_path=path)
        problems, sha, mhash = E.load_dev_cal_problems(dirs, self.cfg, manifest_path=path)
        self.assertEqual(len(problems), 100)
        self.assertEqual(mhash, frozen["manifest_hash"])
        self.assertEqual(len(sha), 64)
        dev = {m["member_id"] for m in frozen["families"].values() if m["split"] == "dev_cal"}
        self.assertEqual(set(problems), dev)
        self.assertEqual(Counter(r["category"] for r in problems.values()),
                         Counter({"algorithm": 40, "context_function": 30, "context_type": 30}))
        # Tampered manifest or rows are refused.
        bad = json.loads(path.read_text())
        next(iter(bad["families"].values()))["split"] = "sealed_cal" if next(iter(bad["families"].values()))[
            "split"] == "dev_cal" else "dev_cal"
        tampered = self.tmp / "t" / "tampered.json"
        tampered.write_text(json.dumps(bad))
        with self.assertRaises(V2.ReportBindingError):
            E.assert_tier_split_allowed("dev_cal", self.cfg, manifest_path=tampered)
        rl_path = dirs[1] / "rl.jsonl"
        rows = [json.loads(l) for l in rl_path.read_text().splitlines()]
        devrow = next(r for r in rows if r["id"] in dev)
        devrow["tests"] += "\n// edited"
        rl_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaises(V2.ReportBindingError):
            E.load_dev_cal_problems(dirs, self.cfg, manifest_path=path)

    def dev_outcomes(self, problems, pass_ids_by_seed):
        rows = []
        for tid in sorted(problems):
            for seed in (101, 202):
                ok = tid in pass_ids_by_seed.get(seed, set())
                rows.append({"task_id": tid, "seed": seed, "sample_idx": 0, "category": problems[tid]["category"],
                             "family_id": problems[tid]["family_id"], "passed": ok, "compiled": True,
                             "status": "pass" if ok else "test_fail", "error_bucket": "pass" if ok else "test_fail",
                             "gen_tokens": 10})
        return rows

    def test_dev_report_and_compare(self):
        dirs, path, frozen = self.frozen_tier(name="dr")
        problems, digest, mhash = E.load_dev_cal_problems(dirs, self.cfg, manifest_path=path)
        ids = sorted(problems)
        by_form = {f: [t for t in ids if problems[t]["category"] == f] for f in S.FORMS}
        ref_pass = set(ids[:20])
        kw = dict(eval_config=self.cfg, manifest_hash=mhash, problems_sha256=digest)
        ref = E.dev_report(self.dev_outcomes(problems, {101: ref_pass, 202: ref_pass}), problems, tag="ref",
                           model_sha256="a" * 64, **kw)
        self.assertEqual((ref["draws"], ref["passes"], ref["overall"]["pass_at_1"]), (200, 40, 0.2))
        self.assertEqual(ref["split"], "dev_cal")
        self.assertNotIn("per_task_pass_rate", ref["overall"])
        self.assertEqual(set(ref["by_form"]), set(S.FORMS))
        with self.assertRaises(E.ReportBindingError):  # incomplete plan
            E.dev_report(self.dev_outcomes(problems, {})[:-1], problems, tag="x", model_sha256="a" * 64, **kw)
        # Candidate: +30 tasks overall, but every context_type task it used to pass now fails.
        better = (ref_pass | set(by_form["algorithm"]) | set(by_form["context_function"])) - set(
            by_form["context_type"])
        cand_out = self.dev_outcomes(problems, {101: better, 202: better})
        ref_out = self.dev_outcomes(problems, {101: ref_pass, 202: ref_pass})
        cand = E.dev_report(cand_out, problems, tag="cand", model_sha256="b" * 64, **kw)
        cmp_ = E.compare_dev_outcomes(cand_out, ref_out, cand, ref)
        self.assertEqual(cmp_["overall_pass_at_1_bootstrap"]["units"], 100)
        self.assertGreater(cmp_["overall_pass_at_1_bootstrap"]["ci95_pp"][0], 0)
        lost = sum(problems[t]["category"] == "context_type" for t in ref_pass)
        self.assertAlmostEqual(cmp_["by_form_delta_pp"]["context_type"], -100.0 * lost / 30, places=2)
        self.assertEqual(cmp_["default_rule"]["ci_lower_above_zero"], True)
        self.assertEqual(cmp_["default_rule"]["no_form_loses_more_than_10pp"], lost * 100.0 / 30 <= 10)
        self.assertFalse(cmp_["is_promotion_decision"])
        same = E.compare_dev_outcomes(ref_out, ref_out, ref, ref)
        self.assertEqual(same["overall_pass_at_1_bootstrap"]["delta_pp"], 0.0)
        self.assertFalse(same["default_rule"]["meets_default_selection_rule"])
        other = dict(ref, manifest_hash="f" * 64)
        with self.assertRaises(E.ReportBindingError):
            E.compare_dev_outcomes(cand_out, ref_out, cand, other)
        with self.assertRaises(E.ReportBindingError):
            E.compare_dev_outcomes(cand_out[:-2], ref_out, cand, ref)

    def outcomes(self, problems, passes):
        rows = []
        for n, (tid, seed) in enumerate((t, s) for t in sorted(problems) for s in (101, 202)):
            rows.append({"task_id": tid, "seed": seed, "sample_idx": 0, "category": problems[tid]["category"],
                         "passed": n < passes, "compiled": True, "status": "pass" if n < passes else "test_fail",
                         "error_bucket": "pass" if n < passes else "test_fail", "gen_tokens": 10})
        return rows

    def test_report_band_decisions(self):
        problems, sha, _ = E.load_pilot_problems(write_pilot(self.tmp / "p"))
        kw = dict(eval_config=self.cfg, spec_level="core", problems_sha256=sha, model_sha256="f" * 64)
        rep = E.pilot_report(self.outcomes(problems, 20), problems, pilot_round=1, **kw)
        self.assertEqual((rep["draws"], rep["passes"], rep["decision"], rep["next_spec_level"]),
                         (80, 20, "accept", None))
        self.assertEqual(set(rep["by_form"]), set(S.FORMS))
        self.assertNotIn("per_task_pass_rate", rep["overall"])
        self.assertEqual(E.pilot_report(self.outcomes(problems, 12), problems, pilot_round=1, **kw)["decision"],
                         "accept")
        low = E.pilot_report(self.outcomes(problems, 8), problems, pilot_round=1, **kw)
        self.assertEqual((low["decision"], low["next_spec_level"]), ("easier", "basic"))
        high = E.pilot_report(self.outcomes(problems, 60), problems, pilot_round=1, **kw)
        self.assertEqual((high["decision"], high["next_spec_level"]), ("harder", "harder"))
        self.assertEqual(E.pilot_report(self.outcomes(problems, 8), problems, pilot_round=2, **kw)["decision"], "stop")
        with self.assertRaises(E.PilotError):
            E.pilot_report(self.outcomes(problems, 20)[:-1], problems, pilot_round=1, **kw)


if __name__ == "__main__":
    unittest.main()
