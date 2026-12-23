"""Round 4 public transfer check: stock vs the Design A control on the public Swift benchmarks (descriptive).

Approved as item 3 of docs/ROUND4_OPUS_REPORTING_PROPOSAL.md. It asks whether the stock -> control gain on the
DeepSeek-authored `dev_cal` tier also appears on benchmarks written by others. Pre-registered:

* Models: pinned stock and the control final only, chosen in advance (control is the untreated reference arm).
* Decoding: the frozen tier `private_dev` policy (2 seeds, temperature 0.2, top-p 0.95, 1,024 tokens, thinking off)
  through the tested Design A sampler, so both models draw common random numbers per (seed, task).
* Prompts: the historical public templates (`eval.benchmarks`). Scoring: the existing public harness
  (`eval.score.score_file`) in the pinned Swift image, which is never pulled.
* HumanEval-Swift (158): paired task bootstrap, 20,000 draws, seed 42; "transfers" only if the 95% lower bound > 0.
  SwiftEval-25: descriptive only. Nothing here promotes a model, chooses an arm or changes the release.

The public files are evaluation-only: this module reads them to build prompts and never writes training data.
Outputs are private (git-ignored, 0600, never overwritten).

    uv run --offline --no-sync --with torch --with transformers python -m scripts.round4_public_transfer generate \\
        --model-dir MODEL --tag stock --expect-model-sha256 SHA --out data/runs/round4_transfer/stock.jsonl
    uv run --offline --no-sync python -m scripts.round4_public_transfer score \\
        --completions data/runs/round4_transfer/stock.jsonl --out data/runs/round4_transfer/stock_report.json
    uv run --offline --no-sync python -m scripts.round4_public_transfer compare \\
        --candidate .../control_report.json --reference .../stock_report.json --out .../compare.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval import benchmarks as BM  # noqa: E402
from scripts import round4_dev_generate as G  # noqa: E402

GEN_SCHEMA_VERSION = "round4.public_transfer.completions.v1"
REPORT_SCHEMA_VERSION = "round4.public_transfer.report.v1"
COMPARE_SCHEMA_VERSION = "round4.public_transfer.compare.v1"
PRIMARY = "humaneval_swift"
DESCRIPTIVE = "swifteval"
MBPP = "mbpp_swift"  # evaluation only since Round 6; compared by eval.round6_pooled_compare
SUITES = {"public": (PRIMARY, DESCRIPTIVE), "mbpp": (MBPP,)}


class TransferError(RuntimeError):
    pass


def load_public_problems(suite: str = "public") -> dict[str, dict[str, Any]]:
    """task id -> prompt row: HumanEval-Swift (158) and Linux-runnable SwiftEval-25 with the historical templates, or
    MBPP-Swift (396) with the HumanEval-Swift template."""
    out: dict[str, dict[str, Any]] = {}
    sources = {PRIMARY: (BM.load_humaneval_swift, BM.render_humaneval_user),
               DESCRIPTIVE: (BM.load_swifteval, BM.render_swifteval_user),
               MBPP: (BM.load_mbpp_swift, BM.render_humaneval_user)}
    for bench in SUITES[suite]:
        load, render = sources[bench]
        for pid, p in load().items():
            out[f"{bench}:{pid}"] = {"system": BM.SYSTEM_PROMPT, "user": render(p), "track": bench,
                                     "category": bench, "benchmark": bench, "problem_id": str(pid)}
    return out


def suite_of(meta: dict) -> str:
    for suite, benches in SUITES.items():
        if set(meta["tasks"]) == set(benches):
            return suite
    raise TransferError(f"unknown benchmark set {sorted(meta['tasks'])}")


def public_files_sha256(suite: str = "public") -> str:
    h = hashlib.sha256()
    for path in {"public": (BM.HUMANEVAL_PATH, BM.SWIFTEVAL_PATH), "mbpp": (BM.MBPP_PATH,)}[suite]:
        h.update(hashlib.sha256(path.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def to_score_rows(rows: list[dict], run_fingerprint: str, problems: dict[str, dict], decoding: dict, *,
                  tag: str) -> list[dict]:
    """Bound, complete completions -> rows for `eval.score.score_file`."""
    plan = G.job_order(problems, decoding)
    if len(rows) != len(plan):
        raise TransferError(f"{len(rows)} completions for a plan of {len(plan)}")
    out = []
    for r, (seed, tid, k) in zip(rows, plan):
        if (r.get("seed"), r.get("task_id"), r.get("sample_idx")) != (seed, tid, k):
            raise TransferError("completions do not follow the planned job order")
        if r.get("completion_sha256") != G.completion_hash(r, run_fingerprint):
            raise TransferError(f"completion {tid}/{seed} does not match the run fingerprint or was edited")
        p = problems[tid]
        out.append({"benchmark": p["benchmark"], "problem_id": p["problem_id"], "text": r["text"],
                    "thinking": "off", "tag": tag, "seed": seed, "sample_idx": k, "gen_tokens": r["gen_tokens"],
                    "finish": r["finish"]})
    return out


def _rates(rep: dict, bench: str) -> tuple[dict[str, float], int]:
    b = rep["benchmarks"][bench]
    n = int(b["samples_per_problem"])
    if n < 1 or int(b["total_samples"]) != n * int(b["problems"]) or len(b["per_problem_passed"]) != b["problems"]:
        raise TransferError(f"{bench}: every problem needs the same number of samples")
    return {str(k): v / n for k, v in b["per_problem_passed"].items()}, n


def compare_reports(cand: dict, ref: dict) -> dict[str, Any]:
    """Pre-registered: HumanEval-Swift transfer iff the paired 95% lower bound > 0. SwiftEval-25 descriptive."""
    from eval.round4_eval import paired_bootstrap_pp
    if set(cand["benchmarks"]) != set(ref["benchmarks"]) or PRIMARY not in cand["benchmarks"]:
        raise TransferError("reports must cover the same benchmarks, including HumanEval-Swift")
    out: dict[str, Any] = {"schema_version": COMPARE_SCHEMA_VERSION, "candidate": cand.get("tag"),
                           "reference": ref.get("tag"), "is_promotion_decision": False}
    for bench in sorted(cand["benchmarks"]):
        (c, nc), (r, nr) = _rates(cand, bench), _rates(ref, bench)
        if set(c) != set(r) or nc != nr:
            raise TransferError(f"{bench}: candidate and reference differ in tasks or samples")
        res = {"tasks": len(c), "samples_per_task": nc,
               "candidate_pass_at_1": round(100 * sum(c.values()) / len(c), 2),
               "reference_pass_at_1": round(100 * sum(r.values()) / len(r), 2),
               "bootstrap": paired_bootstrap_pp(c, r)}
        if bench == PRIMARY:
            res["transfers"] = res["bootstrap"]["ci95_pp"][0] > 0
        else:
            res["descriptive_only"] = True
        out[bench] = res
    return out


# ---------------------------------------------------------------------------------------------- CLI

def _config() -> dict:
    from eval.round4_tier_eval import _load_config
    return _load_config()


def cmd_generate(a: argparse.Namespace) -> None:
    from eval.round4_design_a_dev import check_private_out, write_private
    cfg = _config()
    decoding = G.decoding_policy(cfg)
    problems = load_public_problems(a.suite)
    model_dir = a.model_dir.expanduser().resolve()
    hashes = G.model_dir_hashes(model_dir)
    if hashes.get("model.safetensors") != a.expect_model_sha256.lower():
        raise TransferError("model.safetensors SHA-256 differs from --expect-model-sha256")
    out = a.out.expanduser().resolve()
    meta_path = out.with_name(out.name + ".meta.json")
    import torch
    import transformers
    device = G.pick_device(a.device)
    meta = {"schema_version": GEN_SCHEMA_VERSION, "tag": a.tag, "model_dir": str(model_dir),
            "model_files_sha256": hashes, "dtype": a.dtype, "device": str(device),
            "eval_config_hash": cfg["config_hash"], "public_files_sha256": public_files_sha256(a.suite),
            "tasks": {b: sum(p["benchmark"] == b for p in problems.values()) for b in SUITES[a.suite]},
            "decoding": decoding, "seed_domain": G.SEED_DOMAIN, "sampler": G.SAMPLER,
            "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__}}
    meta["fingerprint"] = G.fingerprint(meta)
    if a.resume:
        if json.loads(meta_path.read_text(encoding="utf-8")) != meta:
            raise TransferError("--resume refused: model, data, decoding, device or versions changed")
    else:
        check_private_out(out)
        write_private(meta_path, (json.dumps(meta, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    tok, model = G.load_model(model_dir, a.dtype, device)
    stats = G.generate_completions(model, tok, problems, families={k: v["benchmark"] for k, v in problems.items()},
                                   decoding=decoding, out=out, device=device, run_fingerprint=meta["fingerprint"],
                                   resume=a.resume, max_seconds=None if a.max_minutes is None else a.max_minutes * 60)
    print(json.dumps({"tag": a.tag, **stats}, indent=1))
    if not stats["complete"]:
        raise SystemExit(3)


def cmd_score(a: argparse.Namespace) -> None:
    from eval.round4_design_a_dev import check_private_out, write_private
    from eval.sandbox import CompilePool
    from eval.score import score_file
    cfg = _config()
    comp = a.completions.expanduser().resolve()
    meta = json.loads(comp.with_name(comp.name + ".meta.json").read_text(encoding="utf-8"))
    suite = suite_of(meta)
    if meta.get("schema_version") != GEN_SCHEMA_VERSION or meta["public_files_sha256"] != public_files_sha256(suite):
        raise TransferError("completions were not generated by this check on the current public files")
    rows = [json.loads(line) for line in comp.read_text(encoding="utf-8").splitlines() if line.strip()]
    score_rows = to_score_rows(rows, meta["fingerprint"], load_public_problems(suite), meta["decoding"], tag=meta["tag"])
    out = check_private_out(a.out)
    staged = write_private(out.with_name(out.stem + "_score_input.jsonl"),
                           "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in score_rows).encode("utf-8"))
    image = cfg["compiler"]["docker_image"]
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode != 0:
        raise SystemExit(f"pinned Swift image {image} is not available locally; refusing to pull")
    with CompilePool(workers=a.workers, image=image) as pool:
        rep = score_file(staged, pool=pool, swifteval_probs=BM.load_swifteval(),
                         humaneval_probs=BM.load_humaneval_swift(),
                         mbpp_probs=BM.load_mbpp_swift() if suite == "mbpp" else None)
    rep.update({"schema_version": REPORT_SCHEMA_VERSION, "tag": meta["tag"], "docker_image": image,
                "generation_fingerprint": meta["fingerprint"], "model_files_sha256": meta["model_files_sha256"],
                "public_files_sha256": meta["public_files_sha256"], "decoding": meta["decoding"]})
    write_private(out, (json.dumps(rep, indent=1, sort_keys=True) + "\n").encode("utf-8"))


def cmd_compare(a: argparse.Namespace) -> None:
    from eval.round4_design_a_dev import write_private
    cand, ref = (json.loads(p.read_text(encoding="utf-8")) for p in (a.candidate, a.reference))
    for k in ("schema_version", "public_files_sha256", "decoding", "docker_image"):
        if cand.get(k) != ref.get(k):
            raise TransferError(f"reports differ on {k}")
    result = compare_reports(cand, ref)
    write_private(a.out, (json.dumps(result, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    print(json.dumps(result, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model-dir", type=Path, required=True)
    g.add_argument("--tag", required=True)
    g.add_argument("--expect-model-sha256", required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--suite", default="public", choices=tuple(SUITES))
    g.add_argument("--resume", action="store_true")
    g.add_argument("--max-minutes", type=float)
    g.add_argument("--device", default="auto")
    g.add_argument("--dtype", default="bf16", choices=("bf16", "fp32", "fp16"))
    s = sub.add_parser("score")
    s.add_argument("--completions", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--workers", type=int, default=4)
    c = sub.add_parser("compare")
    c.add_argument("--candidate", type=Path, required=True)
    c.add_argument("--reference", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "generate":
        import os
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        cmd_generate(a)
    elif a.cmd == "score":
        cmd_score(a)
    else:
        cmd_compare(a)


if __name__ == "__main__":
    main()
