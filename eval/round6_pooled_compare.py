"""Paired comparison on HumanEval-Swift and MBPP-Swift together (Round 6). It never promotes or publishes a model.

    uv run --offline --no-sync python -m eval.round6_pooled_compare \\
        --candidate HE_REPORT.json MBPP_REPORT.json --reference HE_REPORT.json MBPP_REPORT.json --out OUT.json

Reports come from `scripts.round4_public_transfer score`. The pooled interval resamples tasks inside each benchmark, so
the 158 to 396 mix stays fixed. Settings and the list of flagged MBPP tasks: configs/round6_step1_scoring.json.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO / "configs/round6_step1_scoring.json"
HE, MBPP = "humaneval_swift", "mbpp_swift"
SAME = ("decoding", "docker_image", "public_files_sha256")


class PooledError(ValueError):
    pass


def strict_overlap_numbers() -> set[int]:
    """HumanEval task numbers with strict v3 training overlap, from the README appendix."""
    for line in (REPO / "README.md").read_text(encoding="utf-8").splitlines():
        c = [x.strip() for x in line.split("|")]
        if len(c) == 6 and c[1:3] == ["Training", "Strict"]:
            out = {int(x) for x in c[4].split(",")}
            if len(out) == int(c[3]):
                return out
    raise PooledError("strict overlap row not found in README.md")


def task_rates(report: dict, bench: str) -> dict[str, float]:
    b = report["benchmarks"][bench]
    n = int(b["samples_per_problem"])
    if n < 1 or b["total_samples"] != n * b["problems"] or len(b["per_problem_passed"]) != b["problems"]:
        raise PooledError(f"{bench}: every problem needs the same number of samples")
    return {k: v / n for k, v in b["per_problem_passed"].items()}


def stratified_bootstrap(strata: list[list[float]], draws: int, seed: int = 42) -> dict[str, Any]:
    """Paired differences per benchmark -> mean over all tasks and its 95% interval, in percentage points."""
    rng, n = random.Random(seed), sum(map(len, strata))
    boot = sorted(sum(sum(rng.choices(d, k=len(d))) for d in strata) for _ in range(draws))
    flat = [x for d in strata for x in d]
    lo, hi = boot[int(0.025 * draws)], boot[int(0.975 * draws) - 1]
    return {"units": n, "delta_pp": round(100 * sum(flat) / n, 2), "ci95_pp": [round(100 * x / n, 2) for x in (lo, hi)],
            "wins": sum(x > 0 for x in flat), "losses": sum(x < 0 for x in flat), "ties": sum(x == 0 for x in flat)}


def compare(cand: tuple[dict, dict], ref: tuple[dict, dict], *, draws: int = 20000) -> dict[str, Any]:
    """`cand` and `ref`: (HumanEval-Swift report, MBPP-Swift report) of one model each."""
    for he, mb in (cand, ref):
        if he["model_files_sha256"]["model.safetensors"] != mb["model_files_sha256"]["model.safetensors"]:
            raise PooledError("the two reports of one side come from different models")
    if len({json.dumps(r["decoding"], sort_keys=True) + r["docker_image"] for r in (*cand, *ref)}) != 1:
        raise PooledError("reports differ in decoding or Swift image")
    rates = {}
    for i, bench in enumerate((HE, MBPP)):
        if any(cand[i].get(k) != ref[i].get(k) for k in SAME):
            raise PooledError(f"{bench}: reports differ on one of {SAME}")
        c, r = task_rates(cand[i], bench), task_rates(ref[i], bench)
        if set(c) != set(r):
            raise PooledError(f"{bench}: candidate and reference differ in tasks")
        rates[bench] = (c, r)
    strict = strict_overlap_numbers()
    flagged = set(json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["mbpp_swift"]["resembles_round5_training"])
    he_all, mb_all = sorted(rates[HE][0]), sorted(rates[MBPP][0])
    he_clean = [k for k in he_all if int(re.search(r"HumanEval_(\d+)_", k)[1]) not in strict]
    mb_clean = [k for k in mb_all if k not in flagged]
    out: dict[str, Any] = {"candidate": cand[0]["tag"], "reference": ref[0]["tag"], "is_promotion_decision": False}
    for name, he, mb in (("pooled", he_all, mb_all), ("humaneval_swift", he_all, []), ("mbpp_swift", [], mb_all),
                         ("humaneval_no_strict_overlap", he_clean, []), ("mbpp_not_flagged", [], mb_clean),
                         ("pooled_clean", he_clean, mb_clean)):
        pairs = [[(rates[b][0][k], rates[b][1][k]) for k in keys] for b, keys in ((HE, he), (MBPP, mb)) if keys]
        flat = [p for s in pairs for p in s]
        out[name] = {"candidate_pass_at_1": round(100 * sum(c for c, _ in flat) / len(flat), 2),
                     "reference_pass_at_1": round(100 * sum(r for _, r in flat) / len(flat), 2),
                     **stratified_bootstrap([[c - r for c, r in s] for s in pairs], draws)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate", nargs=2, type=Path, required=True, metavar=("HE", "MBPP"))
    ap.add_argument("--reference", nargs=2, type=Path, required=True, metavar=("HE", "MBPP"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from eval.round4_design_a_dev import write_private
    read = lambda paths: tuple(json.loads(p.read_text(encoding="utf-8")) for p in paths)  # noqa: E731
    result = json.dumps(compare(read(a.candidate), read(a.reference)), indent=1)
    write_private(a.out, (result + "\n").encode("utf-8"))
    print(result)


if __name__ == "__main__":
    main()
