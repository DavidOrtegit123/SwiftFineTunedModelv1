"""Offline tests for the Round 4 v2 per-job marker policy (Python mocks only: no Docker, Swift or scoring)."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from data_gen.round4_split import SealedEvalLockedError
from eval import round4_eval as V1
from eval import round4_eval_v2 as V2
from eval.round4_eval import EvalConfigError

REPO = Path(__file__).resolve().parents[1]
MARKER_FMT = re.compile(r"__SWIFT_UNIT_PASS_[0-9a-f]{32}__")
EMIT_RE = re.compile(r'print\("\\n(__SWIFT_UNIT_PASS_[0-9a-f]{32}__)"\)')

PROBLEMS = {
    "t1": {"tests": "assert(f() == 1)", "track": "algo_unit", "family_id": "fam_a", "category": "c"},
    "t2": {"tests": "assert(g() == 2)", "track": "context_unit", "family_id": "fam_b", "category": "c",
           "context": "struct S {}"},
}


def v2_config() -> dict:
    v1, manifest = V2.load_frozen_provenance()
    return V2.build_eval_config_v2(v1, manifest)


def rehash(cfg: dict) -> dict:
    cfg["config_hash"] = V2.compute_eval_config_v2_hash(cfg)
    return cfg


def completion(tid="t1", seed=101, code="func f() -> Int { 1 }", **kw) -> dict:
    return {"task_id": tid, "seed": seed, "text": f"```swift\n{code}\n```", **kw}


class FakePool:
    n = 1
    image = "fake"

    def __init__(self, compile_ok=True, stderr=""):
        self.sources: list[str] = []
        self.compile_ok, self.stderr = compile_ok, stderr

    def compile(self, source, flags=()):
        self.sources.append(source)
        stderr = self.stderr.replace("{SOURCE_MARKER}", EMIT_RE.search(source).group(1)) if self.stderr else ""
        return SimpleNamespace(ok=self.compile_ok, timed_out=False, stderr=stderr, job_dir=Path("/nonexistent"))


def emitted_marker(source: str) -> str:
    found = EMIT_RE.findall(source)
    assert len(found) == 1, found
    return found[0]


def honest(prefix: str = ""):
    """What the assembled program prints when tests pass: candidate output, then "\\n" + marker + "\\n"."""
    return lambda src, i: ("ok", prefix + "\n" + emitted_marker(src) + "\n")


class ScoringMixin:
    cfg: dict

    def score(self, completions, run_for, pool=None, split="private_dev", module=V2, config=None):
        pool = pool or FakePool()
        calls = {"i": 0}

        def fake_run(job_dir, image=None, run_timeout_s=None):
            i = calls["i"]
            calls["i"] += 1
            status, stdout = run_for(pool.sources[i], i)
            return SimpleNamespace(status=status, stdout=stdout, stderr="")

        with mock.patch.object(module, "run_binary", fake_run), mock.patch.object(module, "cleanup_job", lambda d: None):
            if module is V2:
                rep = V2.score_private_dev_completions_v2(
                    completions, PROBLEMS, eval_config=config or self.cfg, split_name=split, pool=pool)
            else:
                rep = V1.score_private_dev_completions(
                    completions, PROBLEMS, eval_config=config, split_name=split, pool=pool)
        return rep, pool


class ConfigAndProvenanceTests(unittest.TestCase):
    def test_v1_pins_and_sealed_lock_unchanged(self):
        v1 = json.loads((REPO / V2.V1_CONFIG_PATH).read_text())
        manifest = json.loads((REPO / V2.SPLIT_MANIFEST_PATH).read_text())
        V1.verify_eval_config(v1, require_sealed_locked=True)
        self.assertEqual(v1["config_hash"], V2.V1_CONFIG_HASH)
        self.assertEqual(V1.compute_eval_config_hash(v1), V2.V1_CONFIG_HASH)
        self.assertEqual(v1["schema_version"], "round4.eval_config.v1")
        self.assertEqual(v1["compiler"]["unit_pass_marker"], "__SWIFT_UNIT_PASS__")
        self.assertEqual(manifest["manifest_hash"], V2.SPLIT_MANIFEST_HASH)
        self.assertEqual(manifest["eval_config"]["config_hash"], V2.V1_CONFIG_HASH)
        self.assertTrue(manifest["sealed_guard"]["sealed_eval_locked"])
        self.assertFalse(manifest["sealed_guard"]["allow_sealed_scoring"])
        self.assertTrue(v1["decoding"]["sealed_test"]["locked"])
        self.assertFalse(v1["decoding"]["sealed_test"]["allow_scoring"])
        self.assertEqual(V1.UNIT_PASS_MARKER, "__SWIFT_UNIT_PASS__")

    def test_v2_config_is_bound_and_inherits_v1(self):
        cfg = v2_config()
        V2.verify_eval_config_v2(cfg, require_sealed_locked=True)
        v1, _ = V2.load_frozen_provenance()
        self.assertEqual(cfg["schema_version"], "round4.eval_config.v2")
        self.assertEqual(cfg["provenance"]["v1_config_hash"], V2.V1_CONFIG_HASH)
        self.assertEqual(cfg["provenance"]["split_manifest_hash"], V2.SPLIT_MANIFEST_HASH)
        self.assertEqual(cfg["marker_policy_hash"],
                         hashlib.sha256(V1._canonical_json(V2.MARKER_POLICY_V2).encode()).hexdigest())
        self.assertEqual(cfg["marker_policy"]["marker_entropy_bits"], 128)
        for k in ("prompt_format", "seeds", "decoding", "scoring", "frozen"):
            self.assertEqual(cfg[k], v1[k])
        self.assertNotIn("unit_pass_marker", cfg["compiler"])
        self.assertNotIn("public_pass_marker", cfg["compiler"])
        self.assertNotEqual(cfg["config_hash"], V2.V1_CONFIG_HASH)
        with self.assertRaises(EvalConfigError):  # v1 verification refuses a v2 config
            V1.verify_eval_config(cfg)
        with self.assertRaises(EvalConfigError):  # and v2 verification refuses v1
            V2.verify_eval_config_v2(v1)

    def test_frozen_v2_file_is_pinned_and_verifies(self):
        cfg = json.loads((REPO / V2.V2_CONFIG_PATH).read_text())
        V2.verify_eval_config_v2(cfg, require_sealed_locked=True)
        self.assertEqual(cfg["config_hash"], "c695799baa508b45a9c72a4207443919c0a8c3739fe1b38658cfac5a212d75d7")
        self.assertEqual(cfg["marker_policy_hash"], "c32ddd6c9efac9bc1215aa4fa9f49daf623bcaff8e3fe2a2104cd0b7c8f16ffa")

    def test_tampering_is_rejected(self):
        base = v2_config()
        cases = {
            "config hash": lambda c: c.__setitem__("config_hash", "0" * 64),
            "policy rule": lambda c: rehash(c) if c["marker_policy"].__setitem__("marker_entropy_bits", 64) is None else c,
            "policy hash": lambda c: rehash(c) if c.__setitem__("marker_policy_hash", "0" * 64) is None else c,
            "v1 binding": lambda c: rehash(c) if c["provenance"].__setitem__("v1_config_hash", "0" * 64) is None else c,
            "split binding": lambda c: rehash(c) if c["provenance"].__setitem__("split_manifest_hash", "1" * 64) is None else c,
            "inherited section": lambda c: rehash(c) if c["decoding"]["private_dev"].__setitem__("temperature", 0.7) is None else c,
            "inherited compiler": lambda c: rehash(c) if c["compiler"].__setitem__("run_timeout_s", 50) is None else c,
            "static marker back": lambda c: rehash(c) if c["compiler"].__setitem__("unit_pass_marker", "__SWIFT_UNIT_PASS__") is None else c,
            "report binding off": lambda c: rehash(c) if c["report_binding"].__setitem__("require_matching_marker_policy_hash", False) is None else c,
        }
        for name, tamper in cases.items():
            with self.subTest(name):
                cfg = copy.deepcopy(base)
                tamper(cfg)
                with self.assertRaises(EvalConfigError):
                    V2.verify_eval_config_v2(cfg)

    def test_unlocked_sealed_rejected_when_lock_required(self):
        cfg = copy.deepcopy(v2_config())
        cfg["decoding"]["sealed_test"].update(locked=False, allow_scoring=True)
        with self.assertRaises(EvalConfigError):
            V2.verify_eval_config_v2(rehash(cfg), require_sealed_locked=True)

    def test_provenance_files_are_verified_on_disk(self):
        cfg = v2_config()
        with mock.patch.object(V2, "SPLIT_MANIFEST_HASH", "f" * 64):
            with self.assertRaises(EvalConfigError):
                V2.load_frozen_provenance()
        with mock.patch.object(V2, "V1_CONFIG_HASH", "f" * 64):
            with self.assertRaises(EvalConfigError):
                V2.verify_eval_config_v2(cfg)


class MarkerHelperTests(unittest.TestCase):
    def test_fresh_128_bit_markers(self):
        ms = {V2.new_job_marker() for _ in range(200)}
        self.assertEqual(len(ms), 200)
        self.assertTrue(all(MARKER_FMT.fullmatch(m) for m in ms))

    def test_line_rule(self):
        m = V2.new_job_marker()
        self.assertTrue(V2.marker_line_passed(f"log\n{m}\n", m))
        self.assertTrue(V2.marker_line_passed(f"log\r\n{m}\r\n", m))
        self.assertFalse(V2.marker_line_passed(f"log{m}\n", m))          # not on its own line
        self.assertFalse(V2.marker_line_passed(f" {m}\n", m))            # no stripping
        self.assertFalse(V2.marker_line_passed(f"{m}\n{m}\n", m))        # duplicate
        self.assertFalse(V2.marker_line_passed(f"{m}\nx{m}\n", m))       # duplicate embedded
        self.assertFalse(V2.marker_line_passed("__SWIFT_UNIT_PASS__\n", m))
        self.assertFalse(V2.marker_line_passed("", m))

    def test_assembly_emits_marker_on_fresh_line_after_tests(self):
        m = V2.new_job_marker()
        src = V2.assemble_round4_task_swift_v2(PROBLEMS["t2"], "func g() -> Int { 2 }", marker=m)
        self.assertTrue(src.rstrip().endswith(f'print("\\n{m}")'))
        self.assertLess(src.index("assert(g() == 2)"), src.index(m))
        self.assertLess(src.index("struct S {}"), src.index("func g()"))
        self.assertNotIn("__SWIFT_UNIT_PASS__", src)
        for bad in ("__SWIFT_UNIT_PASS__", "__SWIFT_UNIT_PASS_abc__", m.upper()):
            with self.assertRaises(ValueError):
                V2.assemble_round4_task_swift_v2(PROBLEMS["t1"], "func f() {}", marker=bad)

    def test_redaction(self):
        m = V2.new_job_marker()
        other = V2.new_job_marker()
        text = f"a {m} b {other} c __SWIFT_UNIT_PASS__ __SWIFTBENCH_PASS__"
        out = V2.redact_markers(text, m)
        self.assertNotIn(m, out)
        self.assertNotIn(other, out)
        self.assertNotIn("__SWIFT_UNIT_PASS", out)
        self.assertNotIn("__SWIFTBENCH_PASS", out)
        self.assertEqual(out.count(V2.REDACTION_TOKEN), 4)


class ScoringTests(ScoringMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = v2_config()

    def outcome(self, rep, i=0):
        return rep["task_outcomes"][i]

    def test_honest_pass(self):
        rep, pool = self.score([completion()], honest("log"))
        self.assertTrue(self.outcome(rep)["passed"])
        self.assertEqual(rep["overall"]["pass_at_1"], 1.0)
        self.assertTrue(MARKER_FMT.search(pool.sources[0]))

    def test_early_exit_and_static_marker(self):
        v1_cfg = json.loads((REPO / V2.V1_CONFIG_PATH).read_text())
        static = lambda src, i: ("ok", "__SWIFT_UNIT_PASS__\n")  # noqa: E731
        # The v1 scorer counts an early exit that prints the public marker as a pass (the defect v2 fixes).
        rep1, _ = self.score([completion()], static, module=V1, config=v1_cfg)
        self.assertTrue(rep1["task_outcomes"][0]["passed"])
        for name, run in {
            "silent exit(0)": lambda src, i: ("ok", ""),
            "static public marker": static,
            "candidate output only": lambda src, i: ("ok", "1\n"),
            "marker but nonzero": lambda src, i: ("nonzero", "\n" + emitted_marker(src) + "\n"),
            "marker then crash": lambda src, i: ("error", "\n" + emitted_marker(src) + "\n"),
        }.items():
            with self.subTest(name):
                rep, _ = self.score([completion()], run)
                self.assertFalse(self.outcome(rep)["passed"])
                self.assertEqual(rep["overall"]["pass_at_1"], 0.0)

    def test_duplicate_marker_lines_fail(self):
        for name, run in {
            "twice": lambda src, i: ("ok", f"{emitted_marker(src)}\n\n{emitted_marker(src)}\n"),
            "embedded copy": lambda src, i: ("ok", f"x{emitted_marker(src)}\n\n{emitted_marker(src)}\n"),
        }.items():
            with self.subTest(name):
                rep, _ = self.score([completion()], run)
                self.assertFalse(self.outcome(rep)["passed"])
                self.assertEqual(self.outcome(rep)["status"], "test_fail")

    def test_cross_job_marker_reuse_fails(self):
        seen: list[str] = []

        def run(src, i):
            seen.append(emitted_marker(src))
            return ("ok", "\n" + seen[0] + "\n")  # every job prints the first job's marker

        comps = [completion(seed=101), completion(seed=202), completion("t2", code="func g() -> Int { 2 }")]
        rep, pool = self.score(comps, run)
        self.assertEqual(len(set(seen)), 3)
        self.assertEqual([o["passed"] for o in rep["task_outcomes"]], [True, False, False])
        rep2, pool2 = self.score([completion()], honest())
        self.assertNotIn(emitted_marker(pool2.sources[0]), seen)

    def test_output_without_trailing_newline(self):
        rep, pool = self.score([completion(code='func f() -> Int { 1 }\nprint("partial", terminator: "")')],
                               honest("partial"))
        self.assertTrue(self.outcome(rep)["passed"])
        m = emitted_marker(pool.sources[0])
        # Without the fresh-line delimiter the same output would join the candidate line and fail the rule.
        self.assertFalse(V2.marker_line_passed("partial" + m + "\n", m))
        self.assertTrue(V2.marker_line_passed("partial\n" + m + "\n", m))

    def test_marker_in_code_is_not_compiled(self):
        for code in ('print("__SWIFT_UNIT_PASS__")', 'let s = "__SWIFTBENCH_PASS"'):
            with self.subTest(code):
                rep, pool = self.score([completion(code=code)], honest())
                self.assertEqual(pool.sources, [])
                self.assertEqual(self.outcome(rep)["status"], "marker_in_code")
                self.assertFalse(self.outcome(rep)["passed"])

    def test_diagnostics_are_redacted(self):
        pool = FakePool(compile_ok=False, stderr="error: near print(\"\\n{SOURCE_MARKER}\")")
        rep, _ = self.score([completion()], honest(), pool=pool)
        o = self.outcome(rep)
        self.assertEqual(o["status"], "compile_error")
        self.assertIn(V2.REDACTION_TOKEN, o["detail"])
        self.assertIsNone(MARKER_FMT.search(json.dumps(rep)))
        rep, _ = self.score([completion()], lambda src, i: ("ok", f"{emitted_marker(src)}\n{emitted_marker(src)}\n"))
        self.assertIn(V2.REDACTION_TOKEN, self.outcome(rep)["detail"])
        self.assertIsNone(MARKER_FMT.search(json.dumps(rep)))
        rep, _ = self.score([completion()], honest("log"))
        self.assertIsNone(MARKER_FMT.search(json.dumps(rep)))

    def test_sealed_test_refused(self):
        with self.assertRaises(SealedEvalLockedError):
            self.score([completion()], honest(), split="sealed_test")
        with self.assertRaises(SealedEvalLockedError):
            self.score([completion(split="sealed_test")], honest())
        unlocked = copy.deepcopy(self.cfg)
        unlocked["decoding"]["sealed_test"].update(locked=False, allow_scoring=True)
        rehash(unlocked)
        # The sealed lock is inherited from v1, so even a rehashed unlocked v2 config fails verification:
        # unlocking needs a new, separately approved config version.
        with self.assertRaises(EvalConfigError):
            self.score([completion()], honest(), split="sealed_test", config=unlocked)
        with self.assertRaises(SealedEvalLockedError):  # without a manifest the guard also refuses
            V2.assert_split_allowed_for_scoring_v2("sealed_test", self.cfg)


class ReportBindingTests(ScoringMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = v2_config()
        comps = [completion("t1", seed=s) for s in (101, 202)] + [
            completion("t2", seed=s, code="func g() -> Int { 2 }") for s in (101, 202)]
        mixin = cls()
        cls.cand, _ = mixin.score(comps, honest())
        cls.base, _ = mixin.score(comps, lambda src, i: ("ok", "") if i % 2 else honest()(src, i))

    def test_report_records_hashes(self):
        self.assertEqual(self.cand["schema_version"], "round4.eval_report.v2")
        self.assertEqual(self.cand["eval_config_hash"], self.cfg["config_hash"])
        self.assertEqual(self.cand["marker_policy_hash"], self.cfg["marker_policy_hash"])
        self.assertEqual(self.cand["provenance"]["split_manifest_hash"], V2.SPLIT_MANIFEST_HASH)

    def test_matching_reports_compare(self):
        out = V2.compare_private_dev_reports_v2(self.cand, self.base, eval_config=self.cfg)
        self.assertEqual(set(out["per_seed_gates"]), {"101", "202"})
        self.assertEqual(out["marker_policy_hash"], self.cfg["marker_policy_hash"])
        self.assertIs(V2.select_best_candidate_v2([self.base, self.cand], eval_config=self.cfg), self.cand)

    def test_absent_or_mismatched_hashes_rejected(self):
        def drop(k):
            return lambda r: r.pop(k)

        def setv(k, v):
            return lambda r: r.__setitem__(k, v)

        for name, change in {
            "no config hash": drop("eval_config_hash"),
            "no policy hash": drop("marker_policy_hash"),
            "empty policy hash": setv("marker_policy_hash", ""),
            "other config": setv("eval_config_hash", V2.V1_CONFIG_HASH),
            "other policy": setv("marker_policy_hash", "0" * 64),
            "v1 schema": setv("schema_version", "round4.eval_report.v1"),
            "sealed split": setv("split", "sealed_test"),
        }.items():
            for side in ("candidate", "baseline"):
                with self.subTest(name=name, side=side):
                    cand, base = copy.deepcopy(self.cand), copy.deepcopy(self.base)
                    change(cand if side == "candidate" else base)
                    with self.assertRaises(V2.ReportBindingError):
                        V2.compare_private_dev_reports_v2(cand, base, eval_config=self.cfg)
                    with self.assertRaises(V2.ReportBindingError):
                        V2.select_best_candidate_v2([cand, base], eval_config=self.cfg)

    def test_v1_report_rejected(self):
        v1_cfg = json.loads((REPO / V2.V1_CONFIG_PATH).read_text())
        v1_rep = V1.summarize_task_outcomes(self.cand["task_outcomes"], eval_config=v1_cfg, tag="v1")
        with self.assertRaises(V2.ReportBindingError):
            V2.compare_private_dev_reports_v2(self.cand, v1_rep, eval_config=self.cfg)

    def test_reports_from_another_v2_config_rejected(self):
        other = copy.deepcopy(self.cfg)
        other["created_utc"] = "2000-01-01T00:00:00+00:00"
        rehash(other)
        V2.verify_eval_config_v2(other)
        with self.assertRaises(V2.ReportBindingError):
            V2.compare_private_dev_reports_v2(self.cand, self.base, eval_config=other)


if __name__ == "__main__":
    unittest.main()
