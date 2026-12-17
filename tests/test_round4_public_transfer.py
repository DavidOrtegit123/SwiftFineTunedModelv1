"""Round 4 public transfer check: problem loading, completion binding and the pre-registered comparison (offline)."""
from __future__ import annotations

import unittest

from eval import benchmarks as BM
from scripts import round4_dev_generate as G
from scripts import round4_public_transfer as T

DECODING = {"do_sample": True, "max_new_tokens": 8, "samples_per_problem_per_seed": 1, "seeds": [101, 202],
            "temperature": 0.2, "thinking": "off", "top_k": 0, "top_p": 0.95}


class ProblemTests(unittest.TestCase):
    def test_loads_both_public_benchmarks_with_historical_prompts(self):
        probs = T.load_public_problems()
        he = {k: v for k, v in probs.items() if v["benchmark"] == "humaneval_swift"}
        se = {k: v for k, v in probs.items() if v["benchmark"] == "swifteval"}
        self.assertEqual((len(he), len(se)), (158, 25))
        name, row = next(iter(sorted(he.items())))
        self.assertEqual(name, f"humaneval_swift:{row['problem_id']}")
        self.assertEqual(row["system"], BM.SYSTEM_PROMPT)
        self.assertEqual(row["user"], BM.render_humaneval_user(BM.load_humaneval_swift()[row["problem_id"]]))
        sid, srow = next(iter(sorted(se.items())))
        self.assertEqual(srow["user"], BM.render_swifteval_user(BM.load_swifteval()[srow["problem_id"]]))
        self.assertTrue(all(v["track"] == v["category"] == v["benchmark"] for v in probs.values()))

    def test_public_hash_is_stable_and_covers_both_files(self):
        self.assertEqual(T.public_files_sha256(), T.public_files_sha256())
        self.assertEqual(len(T.public_files_sha256()), 64)


def completions(problems: dict, fp: str, passing: set[str] = frozenset()) -> list[dict]:
    rows = []
    for seed, tid, k in G.job_order(problems, DECODING):
        rec = {"task_id": tid, "family_id": problems[tid]["benchmark"], "track": problems[tid]["track"],
               "category": problems[tid]["category"], "seed": seed, "sample_idx": k, "text": f"```swift\n// {tid}\n```",
               "gen_tokens": 3, "finish": "eos"}
        rec["completion_sha256"] = G.completion_hash(rec, fp)
        rows.append(rec)
    return rows


class ScoreRowTests(unittest.TestCase):
    def setUp(self):
        self.problems = {k: v for k, v in list(sorted(T.load_public_problems().items()))[:3]}

    def test_converts_bound_completions(self):
        rows = T.to_score_rows(completions(self.problems, "fp"), "fp", self.problems, DECODING, tag="m")
        self.assertEqual(len(rows), 6)
        self.assertEqual({(r["benchmark"], r["problem_id"]) for r in rows},
                         {(v["benchmark"], v["problem_id"]) for v in self.problems.values()})
        self.assertTrue(all(r["thinking"] == "off" and r["tag"] == "m" for r in rows))

    def test_refuses_foreign_or_edited_completions(self):
        rows = completions(self.problems, "fp")
        with self.assertRaises(T.TransferError):
            T.to_score_rows(rows, "other-run", self.problems, DECODING, tag="m")
        rows[1]["text"] += "\n// edited"
        with self.assertRaises(T.TransferError):
            T.to_score_rows(rows, "fp", self.problems, DECODING, tag="m")

    def test_refuses_incomplete_plan(self):
        with self.assertRaises(T.TransferError):
            T.to_score_rows(completions(self.problems, "fp")[:-1], "fp", self.problems, DECODING, tag="m")


def report(per_problem: dict[str, dict[str, int]], samples: int = 2) -> dict:
    return {"tag": "x", "benchmarks": {b: {"problems": len(p), "samples_per_problem": samples,
                                            "total_samples": samples * len(p), "per_problem_passed": p}
                                        for b, p in per_problem.items()}}


class CompareTests(unittest.TestCase):
    def test_humaneval_rule_and_swifteval_descriptive(self):
        he_c = {f"t{i}": 2 for i in range(40)} | {f"u{i}": 0 for i in range(40)}
        he_r = {f"t{i}": 0 for i in range(40)} | {f"u{i}": 0 for i in range(40)}
        se = {str(i): 1 for i in range(5)}
        out = T.compare_reports(report({"humaneval_swift": he_c, "swifteval": se}),
                                report({"humaneval_swift": he_r, "swifteval": se}))
        he = out["humaneval_swift"]
        self.assertEqual(he["bootstrap"]["delta_pp"], 50.0)
        self.assertTrue(he["transfers"])
        self.assertNotIn("transfers", out["swifteval"])
        self.assertTrue(out["swifteval"]["descriptive_only"])
        self.assertFalse(out["is_promotion_decision"])

    def test_no_transfer_when_interval_spans_zero(self):
        he = {f"t{i}": i % 3 for i in range(60)}
        out = T.compare_reports(report({"humaneval_swift": he}), report({"humaneval_swift": he}))
        self.assertFalse(out["humaneval_swift"]["transfers"])

    def test_refuses_mismatched_tasks_or_samples(self):
        a = report({"humaneval_swift": {"t0": 1, "t1": 0}})
        with self.assertRaises(T.TransferError):
            T.compare_reports(a, report({"humaneval_swift": {"t0": 1, "t2": 0}}))
        with self.assertRaises(T.TransferError):
            T.compare_reports(a, report({"humaneval_swift": {"t0": 1, "t1": 0}}, samples=1))


if __name__ == "__main__":
    unittest.main()
