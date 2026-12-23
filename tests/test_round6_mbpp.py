"""MBPP-Swift as an evaluation-only benchmark: pinned data, unchanged public suite, scoring and pooled comparison."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from eval import benchmarks as BM
from eval import round6_pooled_compare as P
from eval import score as S
from scripts import round4_public_transfer as T

CONFIG = json.loads(P.CONFIG_PATH.read_text(encoding="utf-8"))
# Recorded in data/runs/round5_transfer/*_report.json: the public suite must stay comparable with those reports.
PUBLIC_SHA = "9f298a6b57cbd4b74960b67d3f597836eb3ec029a9a98f5ea677b514d33f2f2e"


class DataTests(unittest.TestCase):
    def test_file_is_the_pinned_396_tasks(self):
        self.assertEqual(hashlib.sha256(BM.MBPP_PATH.read_bytes()).hexdigest(), CONFIG["mbpp_swift"]["sha256"])
        probs = BM.load_mbpp_swift()
        self.assertEqual(len(probs), 396)
        self.assertTrue(all("func " in p["prompt"] and "assert(" in p["tests"] for p in probs.values()))

    def test_flagged_tasks_exist(self):
        flagged = CONFIG["mbpp_swift"]["resembles_round5_training"]
        self.assertEqual(len(flagged), len(set(flagged)))
        self.assertLessEqual(set(flagged), set(BM.load_mbpp_swift()))


class SuiteTests(unittest.TestCase):
    def test_public_suite_is_unchanged(self):
        self.assertEqual(T.public_files_sha256(), PUBLIC_SHA)
        self.assertEqual({p["benchmark"] for p in T.load_public_problems().values()}, {"humaneval_swift", "swifteval"})

    def test_mbpp_suite_uses_the_humaneval_prompt(self):
        probs = T.load_public_problems("mbpp")
        self.assertEqual(len(probs), 396)
        tid, row = next(iter(sorted(probs.items())))
        self.assertEqual(tid, f"mbpp_swift:{row['problem_id']}")
        self.assertEqual(row["user"], BM.render_humaneval_user(BM.load_mbpp_swift()[row["problem_id"]]))
        self.assertNotEqual(T.public_files_sha256("mbpp"), PUBLIC_SHA)

    def test_suite_is_read_from_the_run_metadata(self):
        self.assertEqual(T.suite_of({"tasks": {"humaneval_swift": 158, "swifteval": 25}}), "public")
        self.assertEqual(T.suite_of({"tasks": {"mbpp_swift": 396}}), "mbpp")
        with self.assertRaises(T.TransferError):
            T.suite_of({"tasks": {"humaneval_swift": 158}})


class FakePool:
    n, image = 1, "x"

    def compile(self, source, flags):
        self.source = source
        return SimpleNamespace(ok=True, timed_out=False, stderr="", job_dir=None)


class ScoreTests(unittest.TestCase):
    def score(self, status):
        prob = {"name": "m", "prompt": "/// Add one.\nfunc f(x: Int) -> Int {\n", "tests": "}\n\nassert(f(x: 1) == 2)"}
        row = {"benchmark": "mbpp_swift", "problem_id": "m", "tag": "t",
               "text": "```swift\nfunc f(x: Int) -> Int { return x + 1 }\n```"}
        path = Path(self.enterContext(__import__("tempfile").TemporaryDirectory())) / "in.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        pool = FakePool()

        def run(job_dir, image):
            marker = BM.MARKER_RE.search(pool.source).group(0)
            return SimpleNamespace(status=status, stdout=f"\n{marker}\n" if status == "ok" else "", stderr="")
        with mock.patch.object(S, "run_binary", run), mock.patch.object(S, "cleanup_job"):
            rep = S.score_file(path, pool=pool, swifteval_probs={}, humaneval_probs={}, mbpp_probs={"m": prob})
        self.assertIn("assert(f(x: 1) == 2)", pool.source)
        return rep["benchmarks"]["mbpp_swift"]["statuses"]

    def test_pass(self):
        self.assertEqual(self.score("ok"), {"pass": 1})

    def test_failed_assert_is_a_test_failure(self):
        self.assertEqual(self.score("nonzero"), {"test_fail": 1})


def report(bench, per_problem, tag="a", **kw):
    n = len(per_problem)
    return {"tag": tag, "decoding": {"seeds": [1, 2]}, "docker_image": "i", "public_files_sha256": bench,
            "model_files_sha256": {"model.safetensors": tag},
            "benchmarks": {bench: {"problems": n, "samples_per_problem": 2, "total_samples": 2 * n,
                                   "per_problem_passed": per_problem}}, **kw}


class PooledTests(unittest.TestCase):
    def setUp(self):
        he = [f"HumanEval_{i}_x" for i in range(1, 162)]
        self.he, self.mb = {k: 0 for k in he}, {k: 0 for k in BM.load_mbpp_swift()}

    def compare(self, a_he, a_mb, **kw):
        ref = (report("humaneval_swift", self.he, "b"), report("mbpp_swift", self.mb, "b"))
        return P.compare((report("humaneval_swift", a_he), report("mbpp_swift", a_mb, **kw)), ref, draws=200)

    def test_pooled_counts_every_task_once(self):
        out = self.compare({k: 2 for k in self.he}, dict(self.mb))
        n = len(self.he) + 396
        self.assertEqual(out["pooled"]["units"], n)
        self.assertAlmostEqual(out["pooled"]["delta_pp"], round(100 * len(self.he) / n, 2))
        self.assertEqual(out["humaneval_no_strict_overlap"]["units"], len(self.he) - 38)
        flagged = len(CONFIG["mbpp_swift"]["resembles_round5_training"])
        self.assertEqual(out["mbpp_not_flagged"]["units"], 396 - flagged)

    def test_resampling_stays_inside_each_benchmark(self):
        # Constant differences inside each benchmark: a stratified bootstrap has no spread at all.
        out = self.compare({k: 2 for k in self.he}, dict(self.mb))
        self.assertEqual(*out["pooled"]["ci95_pp"])

    def test_refuses_mixed_models_settings_or_tasks(self):
        with self.assertRaises(P.PooledError):
            self.compare(dict(self.he), dict(self.mb), docker_image="other")
        with self.assertRaises(P.PooledError):
            self.compare(dict(self.he), dict(self.mb), model_files_sha256={"model.safetensors": "z"})
        with self.assertRaises(P.PooledError):
            self.compare(dict(self.he), dict(list(self.mb.items())[1:]))


if __name__ == "__main__":
    unittest.main()
