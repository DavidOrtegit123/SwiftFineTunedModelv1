"""Score Colab-generated Swift completions in Docker swift:6.4 and write reports.

Usage:
  python -m eval.score data/runs/qwen2.5-coder-0.5b.jsonl --workers 4
  python -m eval.score data/runs/ --workers 4 --summary results/baseline_summary.md
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .benchmarks import (
    assemble_humaneval_swift,
    assemble_swifteval,
    code_mentions_marker,
    extract_code,
    load_humaneval_swift,
    load_swifteval,
    marker_passed,
    new_pass_marker,
    redact_markers,
    strip_thinking,
)
from .sandbox import (
    CompilePool,
    LocalCompilePool,
    cleanup_job,
    run_binary,
    run_binary_local,
    swift_version,
)

REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "results"
FLAGS_SWIFT5 = ("-swift-version", "5", "-Onone")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if n < k:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def classify_compile_error(stderr: str) -> str:
    s = stderr.lower()
    if "string.index" in s or "subscript" in s and "string" in s:
        return "string_index"
    if "value of optional type" in s or "must be unwrapped" in s or "cannot force unwrap" in s:
        return "optional_unwrap"
    if "does not conform to protocol" in s or "protocol stub" in s or "type does not conform" in s:
        return "protocol_conformance"
    if "cannot find" in s and "in scope" in s:
        return "cannot_find_in_scope"
    if "invalid redeclaration" in s or "redeclaration of" in s:
        return "redeclaration"
    if "sendable" in s or "actor-isolated" in s or "concurrency" in s or "async" in s and "await" in s:
        return "concurrency_async"
    if "cannot convert" in s or "cannot assign value of type" in s or "binary operator" in s or "cannot call value" in s:
        return "type_mismatch"
    if "expected" in s and ("'}'" in s or "')'" in s or "expression" in s or "declaration" in s or "pattern" in s):
        return "syntax_or_brace"
    return "other_compile_error"


def score_file(
    in_path: Path,
    *,
    pool: CompilePool | LocalCompilePool,
    swifteval_probs: dict[str, dict],
    humaneval_probs: dict[str, dict],
    mbpp_probs: dict[str, dict] | None = None,
    flags: tuple[str, ...] = FLAGS_SWIFT5,
    backend: str = "docker",
) -> dict:
    with open(in_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f"{in_path} has no rows")

    def eval_one(r: dict) -> dict:
        bench = r["benchmark"]
        pid = str(r["problem_id"])
        thinking = r.get("thinking", "off")
        answer, think_err = strip_thinking(r.get("text", ""), thinking)
        if think_err:
            return {
                **r,
                "compiled": False,
                "passed": False,
                "status": think_err,
                "error_bucket": think_err,
                "detail": "",
            }

        code = extract_code(answer)
        if not code.strip():
            return {
                **r,
                "compiled": False,
                "passed": False,
                "status": "empty_code",
                "error_bucket": "empty_code",
                "detail": "",
            }

        if code_mentions_marker(code):
            return {
                **r,
                "compiled": False,
                "passed": False,
                "status": "marker_in_code",
                "error_bucket": "marker_in_code",
                "detail": "",
            }
        marker = new_pass_marker()  # per-job secret: a fixed public marker could be printed by the candidate
        if bench == "swifteval":
            source = assemble_swifteval(swifteval_probs[pid], code, marker=marker)
        elif bench == "humaneval_swift":
            source = assemble_humaneval_swift(humaneval_probs[pid], code, marker=marker)
        elif bench == "mbpp_swift" and mbpp_probs is not None:
            source = assemble_humaneval_swift(mbpp_probs[pid], code, marker=marker)
        else:
            raise ValueError(f"Unknown benchmark: {bench}")

        c = pool.compile(source, flags=flags)
        try:
            if not c.ok:
                status = "compile_timeout" if c.timed_out else "compile_error"
                bucket = "compile_timeout" if c.timed_out else classify_compile_error(c.stderr)
                return {
                    **r,
                    "compiled": False,
                    "passed": False,
                    "status": status,
                    "error_bucket": bucket,
                    "detail": redact_markers(c.stderr, marker)[-500:],
                }
            if backend == "colab":
                res = run_binary_local(c.job_dir)
            else:
                res = run_binary(c.job_dir, image=pool.image)
            passed = res.status == "ok" and marker_passed(res.stdout, marker)
            if passed:
                status = "pass"
                bucket = "pass"
            elif res.status == "ok":
                status = "test_fail"
                bucket = "test_fail"
            elif res.status == "nonzero":
                # MultiPL-E `assert(...)` failures terminate with SIGTRAP/SIGILL (nonzero exit).
                status = "test_fail" if bench in ("humaneval_swift", "mbpp_swift") else "runtime_crash"
                bucket = status
            else:
                status = res.status
                bucket = res.status
            detail = redact_markers((res.stdout + "\n" + res.stderr).strip(), marker)[-500:]
            return {
                **r,
                "compiled": True,
                "passed": passed,
                "status": status,
                "error_bucket": bucket,
                "detail": detail,
            }
        finally:
            cleanup_job(c.job_dir)

    with ThreadPoolExecutor(max_workers=pool.n) as ex:
        scored = list(ex.map(eval_one, rows))

    first = scored[0]
    tag = first.get("tag") or in_path.stem
    by_bench: dict[str, list[dict]] = defaultdict(list)
    for r in scored:
        by_bench[r["benchmark"]].append(r)

    benchmarks_summary: dict[str, dict] = {}
    for bench, brows in sorted(by_bench.items()):
        n_total = len(brows)
        n_compiled = sum(r["compiled"] for r in brows)
        n_passed = sum(r["passed"] for r in brows)
        per_prob_counts: dict[str, list[bool]] = defaultdict(list)
        for r in brows:
            per_prob_counts[str(r["problem_id"])].append(bool(r["passed"]))

        n_probs = len(per_prob_counts)
        samples_per_prob = max(len(v) for v in per_prob_counts.values())
        p1_unbiased = sum(pass_at_k(len(v), sum(v), 1) for v in per_prob_counts.values()) / n_probs
        p5_unbiased = (
            sum(pass_at_k(len(v), sum(v), 5) for v in per_prob_counts.values()) / n_probs
            if samples_per_prob >= 5
            else None
        )
        toks = sum(int(r.get("gen_tokens", 0)) for r in brows)
        gen_secs = float(brows[0].get("bench_gen_seconds", 0.0))

        summary = {
            "problems": n_probs,
            "samples_per_problem": samples_per_prob,
            "total_samples": n_total,
            "pass_at_1": round(p1_unbiased, 4),
            "pass_at_1_wilson95": list(wilson(n_passed, n_total)),
            "pass_at_5": round(p5_unbiased, 4) if p5_unbiased is not None else None,
            "compile_rate": round(n_compiled / n_total, 4),
            "passed_samples": n_passed,
            "compiled_samples": n_compiled,
            "statuses": dict(Counter(r["status"] for r in brows).most_common()),
            "error_buckets": dict(
                Counter(r["error_bucket"] for r in brows if not r["passed"]).most_common()
            ),
            "mean_gen_tokens": round(toks / n_total, 1),
            "gen_seconds": round(gen_secs, 1),
            "tok_per_s": round(toks / gen_secs, 1) if gen_secs > 0 else 0.0,
            "per_problem_passed": {
                pid: sum(vals) for pid, vals in sorted(per_prob_counts.items())
            },
        }
        benchmarks_summary[bench] = summary
        p5_str = f", pass@5 {p5_unbiased:.1%}" if p5_unbiased is not None else ""
        print(
            f"[{tag}] {bench}: pass@1 {p1_unbiased:.1%}{p5_str} | "
            f"compile {n_compiled / n_total:.1%} | {summary['statuses']}",
            flush=True,
        )

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tag": tag,
        "model_id": first.get("model_id", ""),
        "thinking": first.get("thinking", "off"),
        "source_file": str(in_path),
        "flags": list(flags),
        "benchmarks": benchmarks_summary,
    }


def write_markdown_summary(reports: list[dict], out_path: Path, swift_ver: str) -> None:
    lines = [
        "# Baseline Sweep Summary",
        "",
        f"- **Scored (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}Z`",
        f"- **Toolchain:** `{swift_ver}` (`-swift-version 5 -Onone`)",
        "",
        "| Model Tag | Thinking | SwiftEval-25 pass@1 | SwiftEval-25 compile | HumanEval-Swift pass@1 | HumanEval-Swift compile | Mean tok |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for rep in reports:
        se = rep["benchmarks"].get("swifteval")
        he = rep["benchmarks"].get("humaneval_swift")
        se_p1 = f"{se['pass_at_1']:.1%}" if se else "—"
        se_c = f"{se['compile_rate']:.1%}" if se else "—"
        he_p1 = f"{he['pass_at_1']:.1%}" if he else "—"
        he_c = f"{he['compile_rate']:.1%}" if he else "—"
        tok = se["mean_gen_tokens"] if se else (he["mean_gen_tokens"] if he else 0.0)
        lines.append(
            f"| `{rep['tag']}` | `{rep['thinking']}` | **{se_p1}** | {se_c} | **{he_p1}** | {he_c} | {tok:.0f} |"
        )

    lines.extend(["", "## Top Failure Buckets", ""])
    for rep in reports:
        lines.append(f"### `{rep['tag']}` (`{rep['model_id']}`, thinking=`{rep['thinking']}`)")
        for bench, s in rep["benchmarks"].items():
            top = ", ".join(f"`{k}`={v}" for k, v in list(s["error_buckets"].items())[:6]) or "none"
            lines.append(f"- **{bench}**: {top}")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Swift benchmark JSONL files in Docker or Linux Colab VM.")
    ap.add_argument("inputs", nargs="+", type=Path, help="JSONL files or directories containing JSONL files.")
    ap.add_argument("--workers", type=int, default=4, help="Parallel compile/run workers.")
    ap.add_argument("--backend", choices=["docker", "colab"], default="docker", help="Execution backend (docker on macOS; colab on disposable Linux VM).")
    ap.add_argument("--image", type=str, default=None, help="Override Docker Swift image.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory for per-model JSON reports.",
    )
    ap.add_argument(
        "--summary",
        type=Path,
        default=RESULTS_DIR / "baseline_summary.md",
        help="Output Markdown summary table path.",
    )
    args = ap.parse_args()

    files: list[Path] = []
    for p in args.inputs:
        if p.is_dir():
            files.extend(sorted(p.glob("*.jsonl")))
        elif p.is_file():
            files.append(p)
    if not files:
        raise SystemExit("No .jsonl files found to score.")

    swifteval_probs = load_swifteval()
    humaneval_probs = load_humaneval_swift()
    ver = swift_version(args.image, backend=args.backend)
    print(f"Swift toolchain ({args.backend}): {ver}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict] = []
    pool_ctx = (
        LocalCompilePool(workers=args.workers)
        if args.backend == "colab"
        else CompilePool(workers=args.workers, image=args.image)
    )
    with pool_ctx as pool:
        for fpath in files:
            rep = score_file(
                fpath,
                pool=pool,
                swifteval_probs=swifteval_probs,
                humaneval_probs=humaneval_probs,
                backend=args.backend,
            )
            rep["swift_version"] = ver
            out_json = args.out_dir / f"{rep['tag']}.json"
            out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            reports.append(rep)

    write_markdown_summary(reports, args.summary, ver)
    print(f"\nWrote Markdown summary to {args.summary}")


if __name__ == "__main__":
    main()
