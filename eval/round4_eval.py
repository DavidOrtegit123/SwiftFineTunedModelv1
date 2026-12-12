"""Frozen Round 4 §1 evaluation configuration, sealed-set guard, private-dev scorer,
and paired bootstrap / family-sensitivity comparator.

All generated Swift compiles and executes exclusively inside `eval.sandbox`
(disposable `--network none --read-only` Docker `swift:6.4-bookworm` on macOS).
Sealed test tasks remain fail-closed locked until finalists are approved by Astra.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data_gen.round4_split import SealedEvalLockedError, verify_manifest_integrity
from eval.benchmarks import (
    APPLE_ONLY_SWIFTEVAL,
    HUMANEVAL_USER_TEMPLATE,
    PASS_MARKER,
    SWIFTEVAL_CONTEXT_BLOCK,
    SWIFTEVAL_USER_TEMPLATE,
    SYSTEM_PROMPT,
    extract_code,
    strip_thinking,
)
from eval.sandbox import (
    DEFAULT_IMAGE,
    FALLBACK_IMAGE,
    CompilePool,
    LocalCompilePool,
    cleanup_job,
    run_binary,
    run_binary_local,
)
from eval.score import FLAGS_SWIFT5, classify_compile_error, pass_at_k, wilson

EVAL_CONFIG_SCHEMA_VERSION = "round4.eval_config.v1"
UNIT_PASS_MARKER = "__SWIFT_UNIT_PASS__"

R4_CONTEXT_USER_TEMPLATE = (
    "Write Swift code for the following task.\n\n"
    "Task: {task}\n\n"
    "{context_block}"
    "Implement this declaration:\n"
    "```swift\n{entrypoint}\n```\n\n"
    "Return only the complete Swift implementation in a single ```swift code block. "
    "Do not include tests, example usage, or a main function."
)

R4_ALGO_USER_TEMPLATE = (
    "Write a Swift function for the following task.\n\n"
    "Task: {task}\n\n"
    "Implement this function:\n"
    "```swift\n{entrypoint}\n```\n\n"
    "Return only the complete Swift implementation in a single ```swift code block. "
    "Do not include tests, example usage, or a main function."
)

TRAINING_SEEDS_FROZEN: tuple[int, ...] = (42,)
DECODING_SEEDS_FROZEN: tuple[int, int] = (101, 202)
BOOTSTRAP_SEED_FROZEN: int = 42


class EvalConfigError(ValueError):
    """Raised when the frozen Round 4 evaluation config is invalid or tampered with."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_eval_config_hash(config: dict[str, Any]) -> str:
    payload = {k: v for k, v in config.items() if k != "config_hash"}
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def build_frozen_eval_config() -> dict[str, Any]:
    """Construct the frozen Round 4 §1 evaluation configuration."""
    templates = {
        "system_prompt": SYSTEM_PROMPT,
        "swifteval_user_template": SWIFTEVAL_USER_TEMPLATE,
        "swifteval_context_block": SWIFTEVAL_CONTEXT_BLOCK,
        "humaneval_user_template": HUMANEVAL_USER_TEMPLATE,
        "round4_context_user_template": R4_CONTEXT_USER_TEMPLATE,
        "round4_algo_user_template": R4_ALGO_USER_TEMPLATE,
    }
    template_hashes = {k: _sha256_str(v) for k, v in templates.items()}

    cfg: dict[str, Any] = {
        "schema_version": EVAL_CONFIG_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "frozen": True,
        "prompt_format": {
            "thinking": "off",
            "templates": templates,
            "template_hashes": template_hashes,
        },
        "compiler": {
            "docker_image": DEFAULT_IMAGE,
            "docker_image_tag": FALLBACK_IMAGE,
            "flags": list(FLAGS_SWIFT5),
            "compile_timeout_s": 60,
            "run_timeout_s": 5,
            "host_execution_forbidden": True,
            "sandbox_flags": ["--network", "none", "--read-only", "--cap-drop", "ALL"],
            "unit_pass_marker": UNIT_PASS_MARKER,
            "public_pass_marker": PASS_MARKER,
        },
        "seeds": {
            "training_seeds": list(TRAINING_SEEDS_FROZEN),
            "decoding_seeds": list(DECODING_SEEDS_FROZEN),
            "bootstrap_seed": BOOTSTRAP_SEED_FROZEN,
        },
        "decoding": {
            "private_dev": {
                "seeds": list(DECODING_SEEDS_FROZEN),
                "samples_per_problem_per_seed": 1,
                "do_sample": True,
                "temperature": 0.2,
                "top_p": 0.95,
                "top_k": 0,
                "max_new_tokens": 1024,
                "thinking": "off",
            },
            "sealed_test": {
                "seeds": list(DECODING_SEEDS_FROZEN),
                "samples_per_problem_per_seed": 1,
                "do_sample": True,
                "temperature": 0.2,
                "top_p": 0.95,
                "top_k": 0,
                "max_new_tokens": 1024,
                "thinking": "off",
                "locked": True,
                "allow_scoring": False,
                "max_evaluations": 1,
                "requires_astra_finalist_lock": True,
            },
            "public_final_swifteval": {
                "seed": DECODING_SEEDS_FROZEN[0],
                "n_samples": 20,
                "do_sample": True,
                "temperature": 0.2,
                "top_p": 0.95,
                "top_k": 0,
                "max_new_tokens": 1024,
                "thinking": "off",
                "excluded_apple_only_ids": sorted(APPLE_ONLY_SWIFTEVAL),
                "historical_n5_label": "swifteval_n5_historical",
            },
            "public_final_humaneval_swift": {
                "seed": DECODING_SEEDS_FROZEN[0],
                "n_samples": 1,
                "do_sample": False,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "max_new_tokens": 1024,
                "thinking": "off",
            },
        },
        "scoring": {
            "primary_metric": "dev_pass_at_1",
            "guardrails": [
                "dev_compile_rate",
                "context_pass_at_1",
                "context_compile_rate",
                "algo_pass_at_1",
                "algo_compile_rate",
            ],
            "selection_tiebreakers": [
                "dev_pass_at_1",
                "dev_compile_rate",
                "cost_metric",
            ],
            "task_level_outcomes_required": True,
            "promotion_gates": {
                "baseline_model_tag": "SwiftCoder-0.5B-RLVR",
                "require_both_decoding_seeds": True,
                "require_dev_pass_at_1_gain": True,
                "require_context_compile_gain": True,
                "max_algo_pass_at_1_regression_pp": 2.0,
                "require_paired_family_sensitivity": True,
            },
            "paired_bootstrap": {
                "draws": 20000,
                "seed": BOOTSTRAP_SEED_FROZEN,
                "ci_indices": [500, 19499],
                "reset_rng_per_comparison": True,
            },
        },
    }
    cfg["config_hash"] = compute_eval_config_hash(cfg)
    return cfg


def verify_eval_config(config: dict[str, Any], *, require_sealed_locked: bool = True) -> None:
    """Fail-closed validation of a frozen Round 4 evaluation configuration."""
    if config.get("schema_version") != EVAL_CONFIG_SCHEMA_VERSION:
        raise EvalConfigError(f"Unsupported eval config schema: {config.get('schema_version')!r}")
    if not config.get("frozen"):
        raise EvalConfigError("Round 4 eval config is not marked frozen=True")

    expected_hash = config.get("config_hash")
    actual_hash = compute_eval_config_hash(config)
    if not expected_hash or expected_hash != actual_hash:
        raise EvalConfigError(
            f"Eval config hash mismatch: expected={expected_hash!r}, actual={actual_hash!r}"
        )

    # Verify seed separation & two distinct decoding seeds
    seeds = config.get("seeds") or {}
    train_seeds = set(seeds.get("training_seeds") or [])
    decode_seeds = list(seeds.get("decoding_seeds") or [])
    if len(decode_seeds) != 2 or len(set(decode_seeds)) != 2:
        raise EvalConfigError(f"Exactly two distinct decoding seeds required; got {decode_seeds!r}")
    if train_seeds & set(decode_seeds):
        raise EvalConfigError(
            f"Training seeds {sorted(train_seeds)} and decoding seeds {decode_seeds} must be disjoint"
        )

    # Verify decoding config matches frozen seeds
    dev_dec = (config.get("decoding") or {}).get("private_dev") or {}
    if list(dev_dec.get("seeds") or []) != decode_seeds:
        raise EvalConfigError("private_dev decoding seeds do not match top-level decoding_seeds")
    if dev_dec.get("thinking") != "off":
        raise EvalConfigError("private_dev thinking must be 'off'")

    sealed_dec = (config.get("decoding") or {}).get("sealed_test") or {}
    if require_sealed_locked and (not sealed_dec.get("locked", False) or sealed_dec.get("allow_scoring", False)):
        raise EvalConfigError("sealed_test must remain locked=True and allow_scoring=False until finalists are fixed")

    # Verify prompt template hashes match live code (prevent silent template drift)
    pf = config.get("prompt_format") or {}
    expected_templates = {
        "system_prompt": SYSTEM_PROMPT,
        "swifteval_user_template": SWIFTEVAL_USER_TEMPLATE,
        "swifteval_context_block": SWIFTEVAL_CONTEXT_BLOCK,
        "humaneval_user_template": HUMANEVAL_USER_TEMPLATE,
        "round4_context_user_template": R4_CONTEXT_USER_TEMPLATE,
        "round4_algo_user_template": R4_ALGO_USER_TEMPLATE,
    }
    recorded_hashes = pf.get("template_hashes") or {}
    for k, tmpl in expected_templates.items():
        if recorded_hashes.get(k) != _sha256_str(tmpl):
            raise EvalConfigError(f"Prompt template '{k}' drifted from frozen eval config hash")

    # Verify compiler flags & sandbox rule
    comp = config.get("compiler") or {}
    if tuple(comp.get("flags") or ()) != FLAGS_SWIFT5:
        raise EvalConfigError(f"Unexpected compiler flags: {comp.get('flags')!r}")
    if not comp.get("host_execution_forbidden", False):
        raise EvalConfigError("host_execution_forbidden must be True")


def assert_split_allowed_for_scoring(
    split_name: str,
    eval_config: dict[str, Any],
    manifest: dict[str, Any] | None = None,
) -> None:
    """Fail-closed guard preventing accidental evaluation of sealed_test."""
    verify_eval_config(eval_config, require_sealed_locked=False)
    if manifest is not None:
        verify_manifest_integrity(manifest, verify_reference_files=False)

    if split_name == "sealed_test":
        sealed_cfg = (eval_config.get("decoding") or {}).get("sealed_test") or {}
        if sealed_cfg.get("locked", True) or not sealed_cfg.get("allow_scoring", False):
            raise SealedEvalLockedError(
                "Refusing to evaluate sealed_test: eval_config sealed_test.locked is True."
            )
        if manifest is not None:
            guard = manifest.get("sealed_guard") or {}
            if guard.get("sealed_eval_locked", True) or not guard.get("allow_sealed_scoring", False):
                raise SealedEvalLockedError(
                    "Refusing to evaluate sealed_test: manifest sealed_guard.sealed_eval_locked is True."
                )


def assemble_round4_task_swift(
    problem: dict[str, Any],
    code: str,
    *,
    pass_marker: str = UNIT_PASS_MARKER,
) -> str:
    """Assemble Foundation + optional context + candidate solution + unit tests + pass marker."""
    parts = [
        "import Foundation\n"
        "#if canImport(FoundationXML)\nimport FoundationXML\n#endif\n"
        "#if canImport(FoundationNetworking)\nimport FoundationNetworking\n#endif"
    ]
    ctx = str(problem.get("context") or "").strip()
    if ctx:
        parts.append(ctx)
    parts.append(code.strip())
    parts.append(str(problem["tests"]).strip())
    parts.append(f'print("{pass_marker}")')
    return "\n\n".join(parts) + "\n"


def score_private_dev_completions(
    completions: list[dict[str, Any]],
    problems_by_id: dict[str, dict[str, Any]],
    *,
    eval_config: dict[str, Any],
    manifest: dict[str, Any] | None = None,
    split_name: str = "private_dev",
    pool: CompilePool | LocalCompilePool,
    backend: str = "docker",
    tag: str = "candidate",
    model_id: str = "",
    cost_metric: float = 0.0,
) -> dict[str, Any]:
    """Compile and run completions for private_dev exclusively inside `eval.sandbox`.

    Refuses sealed_test tasks fail-closed, validates every completion's family against
    the manifest if provided, and persists full task-level outcomes.
    """
    assert_split_allowed_for_scoring(split_name, eval_config, manifest)
    if not completions:
        raise ValueError("No completions provided to score")

    manifest_fams = (manifest or {}).get("families") or {}
    for c in completions:
        if c.get("split") == "sealed_test":
            raise SealedEvalLockedError(f"Completion for task '{c.get('task_id')}' is tagged sealed_test")
        fid = str(c.get("family_id") or "")
        if fid and fid in manifest_fams and manifest_fams[fid]["split"] == "sealed_test":
            raise SealedEvalLockedError(f"Completion family '{fid}' belongs to locked sealed_test")

    flags = tuple(eval_config["compiler"]["flags"])
    run_timeout_s = int(eval_config["compiler"]["run_timeout_s"])
    pass_marker = str(eval_config["compiler"]["unit_pass_marker"])
    thinking = str(eval_config["prompt_format"]["thinking"])

    def _eval_one(row: dict[str, Any]) -> dict[str, Any]:
        tid = str(row["task_id"])
        prob = problems_by_id[tid]
        fid = str(row.get("family_id") or prob.get("family_id") or "")
        track = str(row.get("track") or prob.get("track") or ("context_unit" if prob.get("context") else "algo_unit"))
        category = str(row.get("category") or prob.get("category") or "uncategorized")
        seed = int(row["seed"])
        sample_idx = int(row.get("sample_idx", 0))
        gen_tokens = int(row.get("gen_tokens", 0))

        base_outcome = {
            "task_id": tid,
            "family_id": fid,
            "track": track,
            "category": category,
            "seed": seed,
            "sample_idx": sample_idx,
            "gen_tokens": gen_tokens,
        }

        answer, think_err = strip_thinking(str(row.get("text", "")), thinking)
        if think_err:
            return {
                **base_outcome,
                "compiled": False,
                "passed": False,
                "status": think_err,
                "error_bucket": think_err,
                "detail": "",
            }

        code = extract_code(answer)
        if not code.strip():
            return {
                **base_outcome,
                "compiled": False,
                "passed": False,
                "status": "empty_code",
                "error_bucket": "empty_code",
                "detail": "",
            }

        source = assemble_round4_task_swift(prob, code, pass_marker=pass_marker)
        comp = pool.compile(source, flags=flags)
        try:
            if not comp.ok:
                status = "compile_timeout" if comp.timed_out else "compile_error"
                bucket = "compile_timeout" if comp.timed_out else classify_compile_error(comp.stderr)
                return {
                    **base_outcome,
                    "compiled": False,
                    "passed": False,
                    "status": status,
                    "error_bucket": bucket,
                    "detail": comp.stderr[-500:],
                }
            if backend == "colab":
                res = run_binary_local(comp.job_dir, run_timeout_s=run_timeout_s)
            else:
                res = run_binary(comp.job_dir, image=pool.image, run_timeout_s=run_timeout_s)
            passed = res.status == "ok" and pass_marker in res.stdout
            if passed:
                status, bucket = "pass", "pass"
            elif res.status in ("ok", "nonzero"):
                status, bucket = "test_fail", "test_fail"
            else:
                status, bucket = res.status, res.status
            detail = (res.stdout + "\n" + res.stderr).strip()[-500:]
            return {
                **base_outcome,
                "compiled": True,
                "passed": passed,
                "status": status,
                "error_bucket": bucket,
                "detail": detail,
            }
        finally:
            cleanup_job(comp.job_dir)

    with ThreadPoolExecutor(max_workers=pool.n) as ex:
        outcomes = list(ex.map(_eval_one, completions))

    return summarize_task_outcomes(
        outcomes,
        eval_config=eval_config,
        tag=tag,
        model_id=model_id,
        split_name=split_name,
        cost_metric=cost_metric,
    )


def _aggregate_slice(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "tasks": 0,
            "samples": 0,
            "pass_at_1": 0.0,
            "pass_at_1_wilson95": [0.0, 0.0],
            "compile_rate": 0.0,
            "passed_samples": 0,
            "compiled_samples": 0,
            "statuses": {},
            "error_buckets": {},
            "mean_gen_tokens": 0.0,
            "per_task_pass_rate": {},
            "per_task_compile_rate": {},
        }
    n_total = len(rows)
    n_comp = sum(1 for r in rows if r["compiled"])
    n_pass = sum(1 for r in rows if r["passed"])
    by_task_pass: dict[str, list[bool]] = defaultdict(list)
    by_task_comp: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        tid = str(r["task_id"])
        by_task_pass[tid].append(bool(r["passed"]))
        by_task_comp[tid].append(bool(r["compiled"]))

    n_tasks = len(by_task_pass)
    p1 = sum(pass_at_k(len(v), sum(v), 1) for v in by_task_pass.values()) / n_tasks
    comp_rate = sum(sum(v) / len(v) for v in by_task_comp.values()) / n_tasks
    toks = sum(int(r.get("gen_tokens", 0)) for r in rows)

    return {
        "tasks": n_tasks,
        "samples": n_total,
        "pass_at_1": round(p1, 4),
        "pass_at_1_wilson95": list(wilson(n_pass, n_total)),
        "compile_rate": round(comp_rate, 4),
        "passed_samples": n_pass,
        "compiled_samples": n_comp,
        "statuses": dict(Counter(r["status"] for r in rows).most_common()),
        "error_buckets": dict(Counter(r["error_bucket"] for r in rows if not r["passed"]).most_common()),
        "mean_gen_tokens": round(toks / n_total, 1),
        "per_task_pass_rate": {
            tid: round(sum(vals) / len(vals), 4) for tid, vals in sorted(by_task_pass.items())
        },
        "per_task_compile_rate": {
            tid: round(sum(vals) / len(vals), 4) for tid, vals in sorted(by_task_comp.items())
        },
    }


def summarize_task_outcomes(
    outcomes: list[dict[str, Any]],
    *,
    eval_config: dict[str, Any],
    tag: str,
    model_id: str = "",
    split_name: str = "private_dev",
    cost_metric: float = 0.0,
) -> dict[str, Any]:
    """Summarize task-level outcomes into overall, per-seed, per-track, and per-category metrics."""
    assert_split_allowed_for_scoring(split_name, eval_config)
    overall = _aggregate_slice(outcomes)

    by_seed: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_track: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in outcomes:
        by_seed[str(r["seed"])].append(r)
        by_track[str(r["track"])].append(r)
        by_category[str(r["category"])].append(r)

    per_seed_summary: dict[str, dict[str, Any]] = {}
    for seed_k, srows in sorted(by_seed.items(), key=lambda kv: int(kv[0])):
        s_overall = _aggregate_slice(srows)
        s_ctx = _aggregate_slice([r for r in srows if r["track"] == "context_unit"])
        s_alg = _aggregate_slice([r for r in srows if r["track"] == "algo_unit"])
        per_seed_summary[seed_k] = {
            "overall": s_overall,
            "context_unit": s_ctx,
            "algo_unit": s_alg,
        }

    return {
        "schema_version": "round4.eval_report.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tag": tag,
        "model_id": model_id,
        "split": split_name,
        "eval_config_hash": eval_config["config_hash"],
        "cost_metric": float(cost_metric),
        "overall": overall,
        "by_seed": per_seed_summary,
        "by_track": {k: _aggregate_slice(v) for k, v in sorted(by_track.items())},
        "by_category": {k: _aggregate_slice(v) for k, v in sorted(by_category.items())},
        "task_outcomes": outcomes,
    }


def paired_bootstrap_pp(
    candidate_by_id: dict[str, float],
    control_by_id: dict[str, float],
    *,
    draws: int = 20000,
    seed: int = BOOTSTRAP_SEED_FROZEN,
    ci_indices: tuple[int, int] = (500, 19499),
) -> dict[str, Any]:
    """Paired bootstrap by sorted unit ID (exact match with Astra's 3B review methodology)."""
    shared_ids = sorted(set(candidate_by_id.keys()) & set(control_by_id.keys()))
    if not shared_ids:
        raise ValueError("No shared IDs for paired bootstrap comparison")

    diffs = [candidate_by_id[k] - control_by_id[k] for k in shared_ids]
    n = len(diffs)
    observed_pp = (sum(diffs) / n) * 100.0
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    ties = n - wins - losses

    rng = random.Random(seed)
    boot_deltas = sorted(
        (sum(diffs[rng.randrange(n)] for _ in range(n)) / n) * 100.0
        for _ in range(draws)
    )
    lo_idx = max(0, min(draws - 1, ci_indices[0]))
    hi_idx = max(0, min(draws - 1, ci_indices[1]))

    return {
        "units": n,
        "delta_pp": round(observed_pp, 2),
        "ci95_pp": [round(boot_deltas[lo_idx], 2), round(boot_deltas[hi_idx], 2)],
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def leave_one_family_out_sensitivity(
    candidate_outcomes: list[dict[str, Any]],
    control_outcomes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check whether overall pass@1 gain hinges on any single task family."""
    cand_by_task: dict[str, list[bool]] = defaultdict(list)
    ctrl_by_task: dict[str, list[bool]] = defaultdict(list)
    task_to_fam: dict[str, str] = {}

    for r in candidate_outcomes:
        tid = str(r["task_id"])
        cand_by_task[tid].append(bool(r["passed"]))
        task_to_fam[tid] = str(r.get("family_id") or tid)
    for r in control_outcomes:
        tid = str(r["task_id"])
        ctrl_by_task[tid].append(bool(r["passed"]))
        task_to_fam.setdefault(tid, str(r.get("family_id") or tid))

    shared = sorted(set(cand_by_task.keys()) & set(ctrl_by_task.keys()))
    if not shared:
        raise ValueError("No shared tasks for leave-one-family-out check")

    task_diffs = {
        tid: (sum(cand_by_task[tid]) / len(cand_by_task[tid]))
        - (sum(ctrl_by_task[tid]) / len(ctrl_by_task[tid]))
        for tid in shared
    }
    overall_pp = (sum(task_diffs.values()) / len(shared)) * 100.0

    families = sorted({task_to_fam[tid] for tid in shared})
    lofo_deltas: dict[str, float] = {}
    for fam in families:
        kept = [task_diffs[tid] for tid in shared if task_to_fam[tid] != fam]
        if kept:
            lofo_deltas[fam] = round((sum(kept) / len(kept)) * 100.0, 2)

    if lofo_deltas:
        worst_fam, min_lofo = min(lofo_deltas.items(), key=lambda kv: (kv[1], kv[0]))
    else:
        worst_fam, min_lofo = "", round(overall_pp, 2)

    return {
        "families_evaluated": len(families),
        "overall_delta_pp": round(overall_pp, 2),
        "min_lofo_delta_pp": min_lofo,
        "most_influential_family_id": worst_fam,
        "hinges_on_single_family": bool(overall_pp > 0 and min_lofo <= 0),
    }


def compare_private_dev_reports(
    candidate_report: dict[str, Any],
    baseline_report: dict[str, Any],
    *,
    eval_config: dict[str, Any],
) -> dict[str, Any]:
    """Compare candidate vs baseline on private_dev against Astra's Round 4 promotion gates."""
    verify_eval_config(eval_config, require_sealed_locked=False)
    boot_cfg = eval_config["scoring"]["paired_bootstrap"]
    gates = eval_config["scoring"]["promotion_gates"]
    req_seeds = [str(s) for s in eval_config["seeds"]["decoding_seeds"]]

    overall_boot = paired_bootstrap_pp(
        candidate_report["overall"]["per_task_pass_rate"],
        baseline_report["overall"]["per_task_pass_rate"],
        draws=int(boot_cfg["draws"]),
        seed=int(boot_cfg["seed"]),
        ci_indices=(int(boot_cfg["ci_indices"][0]), int(boot_cfg["ci_indices"][1])),
    )

    lofo = leave_one_family_out_sensitivity(
        candidate_report["task_outcomes"],
        baseline_report["task_outcomes"],
    )

    per_seed_checks: dict[str, dict[str, Any]] = {}
    all_seeds_pass = True
    max_algo_reg = float(gates["max_algo_pass_at_1_regression_pp"])

    for s in req_seeds:
        if s not in candidate_report["by_seed"] or s not in baseline_report["by_seed"]:
            raise ValueError(f"Missing required decoding seed '{s}' in private_dev reports")
        c_s = candidate_report["by_seed"][s]
        b_s = baseline_report["by_seed"][s]

        dev_p1_delta = round((c_s["overall"]["pass_at_1"] - b_s["overall"]["pass_at_1"]) * 100.0, 2)
        ctx_comp_delta = round((c_s["context_unit"]["compile_rate"] - b_s["context_unit"]["compile_rate"]) * 100.0, 2)
        algo_p1_delta = round((c_s["algo_unit"]["pass_at_1"] - b_s["algo_unit"]["pass_at_1"]) * 100.0, 2)

        seed_ok = (
            dev_p1_delta > 0.0
            and ctx_comp_delta > 0.0
            and algo_p1_delta >= -max_algo_reg
        )
        all_seeds_pass = all_seeds_pass and seed_ok
        per_seed_checks[s] = {
            "dev_pass_at_1_delta_pp": dev_p1_delta,
            "context_compile_delta_pp": ctx_comp_delta,
            "algo_pass_at_1_delta_pp": algo_p1_delta,
            "seed_gate_passed": seed_ok,
        }

    return {
        "candidate_tag": candidate_report["tag"],
        "baseline_tag": baseline_report["tag"],
        "overall_pass_at_1_bootstrap": overall_boot,
        "leave_one_family_out": lofo,
        "per_seed_gates": per_seed_checks,
        "promotion_gate_passed": bool(all_seeds_pass and not lofo["hinges_on_single_family"]),
    }


def select_best_candidate(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Select best checkpoint by private_dev pass@1, then compile rate, then lowest cost."""
    if not reports:
        raise ValueError("No candidate reports provided for selection")
    return sorted(
        reports,
        key=lambda r: (
            -float(r["overall"]["pass_at_1"]),
            -float(r["overall"]["compile_rate"]),
            float(r.get("cost_metric", 0.0)),
            str(r.get("tag", "")),
        ),
    )[0]


def main() -> None:
    ap = argparse.ArgumentParser(description="Round 4 §1 frozen evaluation config CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    init_p = sub.add_parser("init-config", help="Write frozen configs/round4_eval_config.json.")
    init_p.add_argument("--out", type=Path, default=REPO / "configs/round4_eval_config.json")

    ver_p = sub.add_parser("verify-config", help="Verify frozen eval config hash and invariants.")
    ver_p.add_argument("--config", type=Path, default=REPO / "configs/round4_eval_config.json")

    args = ap.parse_args()

    if args.cmd == "init-config":
        cfg = build_frozen_eval_config()
        verify_eval_config(cfg, require_sealed_locked=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote frozen Round 4 eval config to {args.out} (hash={cfg['config_hash'][:16]})")

    elif args.cmd == "verify-config":
        if not args.config.exists():
            raise FileNotFoundError(f"Eval config not found: {args.config}")
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        verify_eval_config(cfg, require_sealed_locked=True)
        print(f"Eval config VERIFIED: {args.config} (hash={cfg['config_hash'][:16]})")


if __name__ == "__main__":
    main()
