"""Round 4 evaluation policy v2: per-job secret pass markers for the private-dev scorer.

v1 (`eval/round4_eval.py`, `configs/round4_eval_config.json`, hash e698c836…) is left untouched for
replay. Its scorer counts a pass when the fixed public string `__SWIFT_UNIT_PASS__` appears anywhere in
stdout of a run that exits zero, so a candidate that prints it and exits before the tests would pass.

v2 is a separate, versioned config that
- inherits every v1 section unchanged and is explicitly bound to the v1 config hash and the frozen split
  manifest hash (`86727ed2…`), both verified on disk;
- carries a hashed marker policy: a fresh 128-bit marker per job, printed on a fresh line after the tests,
  a pass only when the run status is `ok` and exactly one stdout line equals the marker, candidate code that
  mentions any marker prefix is rejected, and markers are redacted from every stored diagnostic;
- writes `round4.eval_report.v2` reports that record the config and policy hashes, and refuses promotion
  comparisons or selection when either hash is absent or mismatched.

All generated Swift still compiles and runs only inside `eval.sandbox`. The sealed test set stays locked.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import secrets
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data_gen.round4_split import SealedEvalLockedError, verify_manifest_integrity
from eval.benchmarks import MARKER_PREFIXES, extract_code, strip_thinking
from eval.round4_eval import (
    EVAL_CONFIG_SCHEMA_VERSION as V1_SCHEMA_VERSION,
    EvalConfigError,
    _aggregate_slice,
    _canonical_json,
    leave_one_family_out_sensitivity,
    paired_bootstrap_pp,
    select_best_candidate,
    verify_eval_config as verify_eval_config_v1,
)
from eval.sandbox import CompilePool, LocalCompilePool, cleanup_job, run_binary, run_binary_local
from eval.score import classify_compile_error

EVAL_CONFIG_V2_SCHEMA_VERSION = "round4.eval_config.v2"
EVAL_REPORT_V2_SCHEMA_VERSION = "round4.eval_report.v2"
V1_CONFIG_PATH = "configs/round4_eval_config.json"
V1_CONFIG_HASH = "e698c8361dd3b083652e7b0685a939cf98cbca99936f8d8c7a148405ab3c3157"
SPLIT_MANIFEST_PATH = "configs/round4_split_manifest.json"
SPLIT_MANIFEST_HASH = "86727ed20ea0d847dafd7ff5ebad733d24c7b740a0db872e4b636f82178b0c6b"
V2_CONFIG_PATH = "configs/round4_eval_config_v2.json"

MARKER_PREFIX = "__SWIFT_UNIT_PASS"
MARKER_ENTROPY_BYTES = 16  # 128 bits
MARKER_RE = re.compile(r"__SWIFT(?:BENCH|_UNIT)_PASS(?:_[0-9a-f]*)?__")
REDACTION_TOKEN = "<redacted-pass-marker>"

# The policy is part of the code: a config whose policy differs from this, or whose recorded hash does not
# match, is rejected. Changing any rule below requires a new policy version and a new config.
MARKER_POLICY_V2: dict[str, Any] = {
    "version": "r4-marker-v2",
    "marker_prefix": MARKER_PREFIX,
    "marker_format": "{prefix}_{32 lowercase hex}__",
    "marker_entropy_bits": MARKER_ENTROPY_BYTES * 8,
    "marker_source": "secrets.token_hex per job, never persisted",
    "emission": "after all tests, print(\"\\n\" + marker): the marker starts on a fresh line",
    "pass_rule": "run status ok and exactly one stdout line equal to the marker and exactly one occurrence",
    "reject_code_mentioning_prefixes": list(MARKER_PREFIXES),
    "redact_diagnostics": True,
    "redaction_token": REDACTION_TOKEN,
}

# Sections removed from or added to the inherited v1 config. Everything else must equal v1 exactly.
_V1_COMPILER_MARKER_KEYS = ("unit_pass_marker", "public_pass_marker")
_V2_ONLY_KEYS = ("marker_policy", "marker_policy_hash", "provenance", "report_binding")
_UNCOMPARED_KEYS = ("schema_version", "created_utc", "config_hash", "compiler") + _V2_ONLY_KEYS


class ReportBindingError(ValueError):
    """Raised when a report is not bound to the expected v2 config and marker policy."""


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def compute_marker_policy_hash(policy: dict[str, Any]) -> str:
    return _sha256_json(policy)


def compute_eval_config_v2_hash(config: dict[str, Any]) -> str:
    return _sha256_json({k: v for k, v in config.items() if k != "config_hash"})


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise EvalConfigError(f"Required frozen file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_frozen_provenance(repo: Path = REPO) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and verify the v1 config and the frozen split manifest that v2 is bound to."""
    v1 = _read_json(repo / V1_CONFIG_PATH)
    manifest = _read_json(repo / SPLIT_MANIFEST_PATH)
    verify_eval_config_v1(v1, require_sealed_locked=True)
    if v1.get("config_hash") != V1_CONFIG_HASH:
        raise EvalConfigError(f"v1 eval config hash changed: {v1.get('config_hash')!r}")
    verify_manifest_integrity(manifest, verify_reference_files=False)
    if manifest.get("manifest_hash") != SPLIT_MANIFEST_HASH:
        raise EvalConfigError(f"Frozen split manifest hash changed: {manifest.get('manifest_hash')!r}")
    if (manifest.get("eval_config") or {}).get("config_hash") != V1_CONFIG_HASH:
        raise EvalConfigError("Frozen split manifest is no longer bound to the v1 eval config")
    guard = manifest.get("sealed_guard") or {}
    if not guard.get("sealed_eval_locked", False) or guard.get("allow_sealed_scoring", True):
        raise EvalConfigError("Frozen split manifest no longer keeps sealed_test locked")
    return v1, manifest


def build_eval_config_v2(v1: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """Derive the v2 config from the verified v1 config; only the marker rules change."""
    cfg = copy.deepcopy(v1)
    for k in _V1_COMPILER_MARKER_KEYS:
        cfg["compiler"].pop(k, None)
    cfg["compiler"]["pass_marker_policy"] = MARKER_POLICY_V2["version"]
    cfg["schema_version"] = EVAL_CONFIG_V2_SCHEMA_VERSION
    cfg["created_utc"] = datetime.now(timezone.utc).isoformat()
    cfg["marker_policy"] = copy.deepcopy(MARKER_POLICY_V2)
    cfg["marker_policy_hash"] = compute_marker_policy_hash(MARKER_POLICY_V2)
    cfg["provenance"] = {
        "v1_config_path": V1_CONFIG_PATH,
        "v1_config_hash": v1["config_hash"],
        "split_manifest_path": SPLIT_MANIFEST_PATH,
        "split_manifest_hash": manifest["manifest_hash"],
        "inherits_v1_sections_unchanged": True,
    }
    cfg["report_binding"] = {
        "report_schema_version": EVAL_REPORT_V2_SCHEMA_VERSION,
        "require_matching_config_hash": True,
        "require_matching_marker_policy_hash": True,
        "applies_to": ["compare_private_dev_reports_v2", "select_best_candidate_v2"],
    }
    cfg.pop("config_hash", None)
    cfg["config_hash"] = compute_eval_config_v2_hash(cfg)
    return cfg


def verify_eval_config_v2(
    config: dict[str, Any],
    *,
    require_sealed_locked: bool = True,
    repo: Path = REPO,
) -> None:
    """Fail-closed validation of the v2 config, its policy and its binding to frozen provenance."""
    if config.get("schema_version") != EVAL_CONFIG_V2_SCHEMA_VERSION:
        raise EvalConfigError(f"Unsupported v2 eval config schema: {config.get('schema_version')!r}")
    if not config.get("frozen"):
        raise EvalConfigError("Round 4 v2 eval config is not marked frozen=True")
    expected, actual = config.get("config_hash"), compute_eval_config_v2_hash(config)
    if not expected or expected != actual:
        raise EvalConfigError(f"v2 eval config hash mismatch: expected={expected!r}, actual={actual!r}")

    policy = config.get("marker_policy")
    if policy != MARKER_POLICY_V2:
        raise EvalConfigError("v2 marker policy differs from the policy implemented in code")
    if config.get("marker_policy_hash") != compute_marker_policy_hash(MARKER_POLICY_V2):
        raise EvalConfigError("v2 marker policy hash mismatch")
    if (config.get("compiler") or {}).get("pass_marker_policy") != MARKER_POLICY_V2["version"]:
        raise EvalConfigError("v2 compiler section does not name the marker policy")
    if any(k in (config.get("compiler") or {}) for k in _V1_COMPILER_MARKER_KEYS):
        raise EvalConfigError("v2 config must not carry the static v1 pass markers")

    prov = config.get("provenance") or {}
    if prov.get("v1_config_hash") != V1_CONFIG_HASH or prov.get("split_manifest_hash") != SPLIT_MANIFEST_HASH:
        raise EvalConfigError("v2 eval config is not bound to the frozen v1 config and split manifest")
    if prov.get("v1_config_path") != V1_CONFIG_PATH or prov.get("split_manifest_path") != SPLIT_MANIFEST_PATH:
        raise EvalConfigError("v2 provenance paths changed")
    binding = config.get("report_binding") or {}
    if (binding.get("report_schema_version") != EVAL_REPORT_V2_SCHEMA_VERSION
            or not binding.get("require_matching_config_hash")
            or not binding.get("require_matching_marker_policy_hash")):
        raise EvalConfigError("v2 report binding must require matching config and policy hashes")

    v1, _ = load_frozen_provenance(repo)
    for k in sorted(set(v1) | set(config)):
        if k in _UNCOMPARED_KEYS:
            continue
        if v1.get(k) != config.get(k):
            raise EvalConfigError(f"v2 section '{k}' differs from the frozen v1 config")
    v1_compiler = {k: v for k, v in v1["compiler"].items() if k not in _V1_COMPILER_MARKER_KEYS}
    v2_compiler = {k: v for k, v in config["compiler"].items() if k != "pass_marker_policy"}
    if v1_compiler != v2_compiler:
        raise EvalConfigError("v2 compiler section differs from v1 beyond the marker policy")
    if v1.get("schema_version") != V1_SCHEMA_VERSION:
        raise EvalConfigError("Unexpected v1 schema")

    sealed = (config.get("decoding") or {}).get("sealed_test") or {}
    if require_sealed_locked and (not sealed.get("locked", False) or sealed.get("allow_scoring", False)):
        raise EvalConfigError("sealed_test must remain locked=True and allow_scoring=False")


def assert_split_allowed_for_scoring_v2(
    split_name: str,
    eval_config: dict[str, Any],
    manifest: dict[str, Any] | None = None,
    *,
    repo: Path = REPO,
) -> None:
    """Fail-closed guard preventing evaluation of sealed_test under the v2 policy."""
    verify_eval_config_v2(eval_config, require_sealed_locked=False, repo=repo)
    if manifest is not None:
        verify_manifest_integrity(manifest, verify_reference_files=False)
    if split_name == "sealed_test":
        sealed_cfg = (eval_config.get("decoding") or {}).get("sealed_test") or {}
        if sealed_cfg.get("locked", True) or not sealed_cfg.get("allow_scoring", False):
            raise SealedEvalLockedError("Refusing to evaluate sealed_test: v2 eval_config sealed_test.locked is True.")
        guard = (manifest or {}).get("sealed_guard") or {}
        if manifest is None or guard.get("sealed_eval_locked", True) or not guard.get("allow_sealed_scoring", False):
            raise SealedEvalLockedError("Refusing to evaluate sealed_test: manifest sealed_guard is locked or absent.")


# ---------------------------------------------------------------------------------------------- markers

def new_job_marker() -> str:
    """A fresh 128-bit marker for one compile-and-run job. Never stored in outcomes or reports."""
    return f"{MARKER_PREFIX}_{secrets.token_hex(MARKER_ENTROPY_BYTES)}__"


def marker_line_passed(stdout: str, marker: str) -> bool:
    """Exactly one stdout line equals the marker (no stripping) and the marker occurs exactly once."""
    lines = stdout.replace("\r\n", "\n").split("\n")
    return lines.count(marker) == 1 and stdout.count(marker) == 1


def redact_markers(text: str, marker: str | None = None) -> str:
    if marker:
        text = text.replace(marker, REDACTION_TOKEN)
    return MARKER_RE.sub(REDACTION_TOKEN, text)


def assemble_round4_task_swift_v2(problem: dict[str, Any], code: str, *, marker: str) -> str:
    """Foundation + optional context + candidate + unit tests, then the marker on a fresh line."""
    if not re.fullmatch(rf"{MARKER_PREFIX}_[0-9a-f]{{{MARKER_ENTROPY_BYTES * 2}}}__", marker):
        raise ValueError("v2 assembly requires a fresh per-job marker")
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
    parts.append(f'print("\\n{marker}")')
    return "\n\n".join(parts) + "\n"


# ---------------------------------------------------------------------------------------------- scoring

def score_private_dev_completions_v2(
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
    repo: Path = REPO,
) -> dict[str, Any]:
    """Compile and run completions inside `eval.sandbox` under the v2 marker policy."""
    assert_split_allowed_for_scoring_v2(split_name, eval_config, manifest, repo=repo)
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
    thinking = str(eval_config["prompt_format"]["thinking"])

    def _eval_one(row: dict[str, Any]) -> dict[str, Any]:
        tid = str(row["task_id"])
        prob = problems_by_id[tid]
        base = {
            "task_id": tid,
            "family_id": str(row.get("family_id") or prob.get("family_id") or ""),
            "track": str(row.get("track") or prob.get("track")
                         or ("context_unit" if prob.get("context") else "algo_unit")),
            "category": str(row.get("category") or prob.get("category") or "uncategorized"),
            "seed": int(row["seed"]),
            "sample_idx": int(row.get("sample_idx", 0)),
            "gen_tokens": int(row.get("gen_tokens", 0)),
        }

        def fail(status: str, bucket: str, detail: str = "", compiled: bool = False) -> dict[str, Any]:
            return {**base, "compiled": compiled, "passed": False, "status": status,
                    "error_bucket": bucket, "detail": detail}

        answer, think_err = strip_thinking(str(row.get("text", "")), thinking)
        if think_err:
            return fail(think_err, think_err)
        code = extract_code(answer)
        if not code.strip():
            return fail("empty_code", "empty_code")
        if any(p in code for p in MARKER_PREFIXES):
            return fail("marker_in_code", "marker_in_code")

        marker = new_job_marker()
        source = assemble_round4_task_swift_v2(prob, code, marker=marker)
        comp = pool.compile(source, flags=flags)
        try:
            if not comp.ok:
                status = "compile_timeout" if comp.timed_out else "compile_error"
                bucket = "compile_timeout" if comp.timed_out else classify_compile_error(comp.stderr)
                return fail(status, bucket, redact_markers(comp.stderr, marker)[-500:])
            if backend == "colab":
                res = run_binary_local(comp.job_dir, run_timeout_s=run_timeout_s)
            else:
                res = run_binary(comp.job_dir, image=pool.image, run_timeout_s=run_timeout_s)
            passed = res.status == "ok" and marker_line_passed(res.stdout, marker)
            if passed:
                status = bucket = "pass"
            elif res.status in ("ok", "nonzero"):
                status = bucket = "test_fail"
            else:
                status = bucket = res.status
            detail = redact_markers((res.stdout + "\n" + res.stderr).strip(), marker)[-500:]
            return {**base, "compiled": True, "passed": passed, "status": status,
                    "error_bucket": bucket, "detail": detail}
        finally:
            cleanup_job(comp.job_dir)

    with ThreadPoolExecutor(max_workers=pool.n) as ex:
        outcomes = list(ex.map(_eval_one, completions))

    return summarize_task_outcomes_v2(
        outcomes, eval_config=eval_config, tag=tag, model_id=model_id,
        split_name=split_name, cost_metric=cost_metric, repo=repo,
    )


def summarize_task_outcomes_v2(
    outcomes: list[dict[str, Any]],
    *,
    eval_config: dict[str, Any],
    tag: str,
    model_id: str = "",
    split_name: str = "private_dev",
    cost_metric: float = 0.0,
    repo: Path = REPO,
) -> dict[str, Any]:
    """Same aggregation as v1, written as a v2 report bound to the config and policy hashes."""
    assert_split_allowed_for_scoring_v2(split_name, eval_config, repo=repo)
    by_seed: dict[str, list[dict[str, Any]]] = {}
    by_track: dict[str, list[dict[str, Any]]] = {}
    by_category: dict[str, list[dict[str, Any]]] = {}
    for r in outcomes:
        by_seed.setdefault(str(r["seed"]), []).append(r)
        by_track.setdefault(str(r["track"]), []).append(r)
        by_category.setdefault(str(r["category"]), []).append(r)
    per_seed = {
        s: {
            "overall": _aggregate_slice(rows),
            "context_unit": _aggregate_slice([r for r in rows if r["track"] == "context_unit"]),
            "algo_unit": _aggregate_slice([r for r in rows if r["track"] == "algo_unit"]),
        }
        for s, rows in sorted(by_seed.items(), key=lambda kv: int(kv[0]))
    }
    return {
        "schema_version": EVAL_REPORT_V2_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tag": tag,
        "model_id": model_id,
        "split": split_name,
        "eval_config_hash": eval_config["config_hash"],
        "marker_policy_version": eval_config["marker_policy"]["version"],
        "marker_policy_hash": eval_config["marker_policy_hash"],
        "provenance": dict(eval_config["provenance"]),
        "cost_metric": float(cost_metric),
        "overall": _aggregate_slice(outcomes),
        "by_seed": per_seed,
        "by_track": {k: _aggregate_slice(v) for k, v in sorted(by_track.items())},
        "by_category": {k: _aggregate_slice(v) for k, v in sorted(by_category.items())},
        "task_outcomes": outcomes,
    }


def verify_report_binding(report: dict[str, Any], eval_config: dict[str, Any]) -> None:
    """Reject a report whose schema, config hash or marker policy hash is absent or mismatched."""
    name = report.get("tag", "<untagged>")
    if report.get("schema_version") != EVAL_REPORT_V2_SCHEMA_VERSION:
        raise ReportBindingError(f"Report '{name}' is not a {EVAL_REPORT_V2_SCHEMA_VERSION} report")
    for key, expected in (("eval_config_hash", eval_config.get("config_hash")),
                          ("marker_policy_hash", eval_config.get("marker_policy_hash"))):
        got = report.get(key)
        if not got or not expected or got != expected:
            raise ReportBindingError(f"Report '{name}' {key} is absent or mismatched: {got!r} != {expected!r}")
    if report.get("split") != "private_dev":
        raise ReportBindingError(f"Report '{name}' is not a private_dev report")


def compare_private_dev_reports_v2(
    candidate_report: dict[str, Any],
    baseline_report: dict[str, Any],
    *,
    eval_config: dict[str, Any],
    repo: Path = REPO,
) -> dict[str, Any]:
    """v1 promotion gates, applied only to reports bound to this v2 config and marker policy."""
    verify_eval_config_v2(eval_config, require_sealed_locked=False, repo=repo)
    verify_report_binding(candidate_report, eval_config)
    verify_report_binding(baseline_report, eval_config)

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
    lofo = leave_one_family_out_sensitivity(candidate_report["task_outcomes"], baseline_report["task_outcomes"])

    max_algo_reg = float(gates["max_algo_pass_at_1_regression_pp"])
    per_seed: dict[str, dict[str, Any]] = {}
    all_ok = True
    for s in req_seeds:
        if s not in candidate_report["by_seed"] or s not in baseline_report["by_seed"]:
            raise ValueError(f"Missing required decoding seed '{s}' in private_dev reports")
        c, b = candidate_report["by_seed"][s], baseline_report["by_seed"][s]
        dev = round((c["overall"]["pass_at_1"] - b["overall"]["pass_at_1"]) * 100.0, 2)
        ctx = round((c["context_unit"]["compile_rate"] - b["context_unit"]["compile_rate"]) * 100.0, 2)
        alg = round((c["algo_unit"]["pass_at_1"] - b["algo_unit"]["pass_at_1"]) * 100.0, 2)
        ok = dev > 0.0 and ctx > 0.0 and alg >= -max_algo_reg
        all_ok = all_ok and ok
        per_seed[s] = {"dev_pass_at_1_delta_pp": dev, "context_compile_delta_pp": ctx,
                       "algo_pass_at_1_delta_pp": alg, "seed_gate_passed": ok}

    return {
        "candidate_tag": candidate_report["tag"],
        "baseline_tag": baseline_report["tag"],
        "eval_config_hash": eval_config["config_hash"],
        "marker_policy_hash": eval_config["marker_policy_hash"],
        "overall_pass_at_1_bootstrap": overall_boot,
        "leave_one_family_out": lofo,
        "per_seed_gates": per_seed,
        "promotion_gate_passed": bool(all_ok and not lofo["hinges_on_single_family"]),
    }


def select_best_candidate_v2(
    reports: list[dict[str, Any]], *, eval_config: dict[str, Any], repo: Path = REPO
) -> dict[str, Any]:
    verify_eval_config_v2(eval_config, require_sealed_locked=False, repo=repo)
    for r in reports:
        verify_report_binding(r, eval_config)
    return select_best_candidate(reports)


def main() -> None:
    ap = argparse.ArgumentParser(description="Round 4 v2 (per-job marker) eval config CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    init_p = sub.add_parser("init-config", help="Write configs/round4_eval_config_v2.json from verified v1.")
    init_p.add_argument("--out", type=Path, default=REPO / V2_CONFIG_PATH)
    ver_p = sub.add_parser("verify-config", help="Verify the v2 config, policy and provenance binding.")
    ver_p.add_argument("--config", type=Path, default=REPO / V2_CONFIG_PATH)
    args = ap.parse_args()

    if args.cmd == "init-config":
        if args.out.exists():
            raise SystemExit(f"Refusing to overwrite frozen v2 config: {args.out}")
        v1, manifest = load_frozen_provenance()
        cfg = build_eval_config_v2(v1, manifest)
        verify_eval_config_v2(cfg, require_sealed_locked=True)
        args.out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote Round 4 v2 eval config to {args.out} (hash={cfg['config_hash'][:16]}, "
              f"policy={cfg['marker_policy_hash'][:16]})")
    else:
        cfg = _read_json(args.config)
        verify_eval_config_v2(cfg, require_sealed_locked=True)
        print(f"v2 eval config VERIFIED: {args.config} (hash={cfg['config_hash'][:16]}, "
              f"policy={cfg['marker_policy_hash'][:16]})")


if __name__ == "__main__":
    main()
