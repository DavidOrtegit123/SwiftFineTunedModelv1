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

Design A (`configs/round4_eval_config_design_a.json`) is a further versioned config derived from v2. It keeps the
v2 marker policy, decoding, seeds, gates and sealed lock unchanged, and binds the Design A split rules by their
population-invariant `rules_hash` (`configs/round4_split_manifest_design_a.json`). Its reports use their own schema,
carry that rules hash, and are refused when any of config, policy or rules hash is absent or mismatched.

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
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data_gen.round4_split import (
    DESIGN_A_MANIFEST_PATH,
    DESIGN_A_SCHEMA_VERSION,
    DESIGN_A_TRACK_QUOTAS,
    SealedEvalLockedError,
    SplitManifestError,
    design_a_row_sha256,
    verify_design_a_manifest,
    verify_manifest_integrity,
)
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
V2_CONFIG_HASH = "c695799baa508b45a9c72a4207443919c0a8c3739fe1b38658cfac5a212d75d7"
DESIGN_A_CONFIG_SCHEMA_VERSION = "round4.eval_config.design_a.v1"
DESIGN_A_REPORT_SCHEMA_VERSION = "round4.eval_report.design_a.v1"
DESIGN_A_CONFIG_PATH = "configs/round4_eval_config_design_a.json"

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
# Sections the Design A config may change relative to the frozen v2 config. Everything else must equal v2 exactly.
_DESIGN_A_CHANGED_KEYS = ("schema_version", "created_utc", "config_hash", "provenance", "report_binding",
                          "holdout_quotas")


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
    """Fail-closed guard preventing evaluation of sealed_test under the v2 or Design A policy."""
    verify_scoring_config(eval_config, require_sealed_locked=False, repo=repo)
    if manifest is not None:
        verify_manifest_integrity(manifest, verify_reference_files=False)
        if is_design_a_config(eval_config):
            try:
                verify_design_a_manifest(
                    manifest, expected_rules_hash=eval_config["provenance"]["split_rules_hash"])
            except SplitManifestError as e:
                raise ReportBindingError(f"Manifest does not match the Design A scoring config: {e}") from e
    if split_name == "sealed_test":
        sealed_cfg = (eval_config.get("decoding") or {}).get("sealed_test") or {}
        if sealed_cfg.get("locked", True) or not sealed_cfg.get("allow_scoring", False):
            raise SealedEvalLockedError("Refusing to evaluate sealed_test: v2 eval_config sealed_test.locked is True.")
        guard = (manifest or {}).get("sealed_guard") or {}
        if manifest is None or guard.get("sealed_eval_locked", True) or not guard.get("allow_sealed_scoring", False):
            raise SealedEvalLockedError("Refusing to evaluate sealed_test: manifest sealed_guard is locked or absent.")


# ---------------------------------------------------------------------------------------------- Design A


def is_design_a_config(config: dict[str, Any]) -> bool:
    return config.get("schema_version") == DESIGN_A_CONFIG_SCHEMA_VERSION


def verify_scoring_config(config: dict[str, Any], *, require_sealed_locked: bool = True, repo: Path = REPO) -> None:
    """Verify a v2 or Design A scoring config by its schema; anything else is refused."""
    if is_design_a_config(config):
        verify_eval_config_design_a(config, require_sealed_locked=require_sealed_locked, repo=repo)
    else:
        verify_eval_config_v2(config, require_sealed_locked=require_sealed_locked, repo=repo)


def load_design_a_provenance(repo: Path = REPO) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and verify the frozen v2 config and the Design A rules manifest (scaffold or populated)."""
    v2 = _read_json(repo / V2_CONFIG_PATH)
    verify_eval_config_v2(v2, require_sealed_locked=True, repo=repo)
    if v2.get("config_hash") != V2_CONFIG_HASH:
        raise EvalConfigError(f"Frozen v2 eval config hash changed: {v2.get('config_hash')!r}")
    manifest = _read_json(repo / DESIGN_A_MANIFEST_PATH)
    try:
        verify_design_a_manifest(manifest)
    except SplitManifestError as e:
        raise EvalConfigError(f"Design A split rules failed verification: {e}") from e
    eval_bind = manifest.get("eval_config") or {}
    if eval_bind.get("config_hash") != V2_CONFIG_HASH or eval_bind.get("path") != V2_CONFIG_PATH:
        raise EvalConfigError("Design A split rules are not based on the frozen v2 eval config")
    return v2, manifest


def build_eval_config_design_a(v2: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """Derive the Design A config from verified v2: only provenance, report binding and quotas change."""
    cfg = copy.deepcopy(v2)
    cfg.pop("config_hash", None)
    cfg["schema_version"] = DESIGN_A_CONFIG_SCHEMA_VERSION
    cfg["created_utc"] = datetime.now(timezone.utc).isoformat()
    cfg["provenance"] = {
        "base_config_path": V2_CONFIG_PATH,
        "base_config_hash": v2["config_hash"],
        "v1_config_hash": V1_CONFIG_HASH,
        "legacy_split_manifest_hash": SPLIT_MANIFEST_HASH,
        "split_rules_path": DESIGN_A_MANIFEST_PATH,
        "split_rules_schema_version": DESIGN_A_SCHEMA_VERSION,
        "split_rules_hash": manifest["rules_hash"],
        "inherits_v2_sections_unchanged": True,
    }
    cfg["report_binding"] = {
        "report_schema_version": DESIGN_A_REPORT_SCHEMA_VERSION,
        "require_matching_config_hash": True,
        "require_matching_marker_policy_hash": True,
        "require_matching_split_rules_hash": True,
        "require_canonical_private_dev_representatives": True,
        "applies_to": ["compare_private_dev_reports_v2", "select_best_candidate_v2"],
    }
    cfg["holdout_quotas"] = {"per_track": copy.deepcopy(DESIGN_A_TRACK_QUOTAS), "representatives_per_family": 1}
    cfg["config_hash"] = compute_eval_config_v2_hash(cfg)
    return cfg


def verify_eval_config_design_a(
    config: dict[str, Any],
    *,
    require_sealed_locked: bool = True,
    repo: Path = REPO,
) -> None:
    """Fail-closed validation of the Design A config and its binding to v2 and the Design A rules hash."""
    if not is_design_a_config(config):
        raise EvalConfigError(f"Unsupported Design A eval config schema: {config.get('schema_version')!r}")
    if not config.get("frozen"):
        raise EvalConfigError("Design A eval config is not marked frozen=True")
    expected, actual = config.get("config_hash"), compute_eval_config_v2_hash(config)
    if not expected or expected != actual:
        raise EvalConfigError(f"Design A eval config hash mismatch: expected={expected!r}, actual={actual!r}")
    if config.get("marker_policy") != MARKER_POLICY_V2 or (
            config.get("marker_policy_hash") != compute_marker_policy_hash(MARKER_POLICY_V2)):
        raise EvalConfigError("Design A marker policy differs from the v2 policy implemented in code")

    v2, manifest = load_design_a_provenance(repo)
    for k in sorted(set(v2) | set(config)):
        if k not in _DESIGN_A_CHANGED_KEYS and v2.get(k) != config.get(k):
            raise EvalConfigError(f"Design A section '{k}' differs from the frozen v2 config")

    prov = config.get("provenance") or {}
    want = {
        "base_config_path": V2_CONFIG_PATH, "base_config_hash": V2_CONFIG_HASH, "v1_config_hash": V1_CONFIG_HASH,
        "legacy_split_manifest_hash": SPLIT_MANIFEST_HASH, "split_rules_path": DESIGN_A_MANIFEST_PATH,
        "split_rules_schema_version": DESIGN_A_SCHEMA_VERSION, "split_rules_hash": manifest["rules_hash"],
        "inherits_v2_sections_unchanged": True,
    }
    if prov != want:
        raise EvalConfigError("Design A provenance is not bound to frozen v2 and the on-disk Design A rules hash")
    binding = config.get("report_binding") or {}
    if (binding.get("report_schema_version") != DESIGN_A_REPORT_SCHEMA_VERSION
            or not all(binding.get(k) for k in ("require_matching_config_hash", "require_matching_marker_policy_hash",
                                                "require_matching_split_rules_hash",
                                                "require_canonical_private_dev_representatives"))):
        raise EvalConfigError("Design A report binding must require matching config, policy and rules hashes")
    if config.get("holdout_quotas") != {"per_track": DESIGN_A_TRACK_QUOTAS, "representatives_per_family": 1}:
        raise EvalConfigError("Design A holdout quotas differ from the implemented 25/25 per split")

    sealed = (config.get("decoding") or {}).get("sealed_test") or {}
    if require_sealed_locked and (not sealed.get("locked", False) or sealed.get("allow_scoring", False)):
        raise EvalConfigError("sealed_test must remain locked=True and allow_scoring=False")


def _check_design_a_completions(completions: list[dict[str, Any]], manifest: dict[str, Any] | None,
                                problems_by_id: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Design A scores one canonical representative per private_dev family, from a populated manifest only."""
    if manifest is None or manifest.get("families_frozen") is not True:
        raise ReportBindingError("Design A scoring requires the populated Design A manifest")
    reps = {meta["canonical_holdout_member_id"]: fid for fid, meta in manifest["families"].items()
            if meta["split"] == "private_dev"}
    for c in completions:
        tid, fid = str(c.get("task_id") or ""), str(c.get("family_id") or "")
        if tid not in reps:
            raise ReportBindingError(f"Completion task '{tid}' is not a canonical private_dev representative")
        if fid and fid != reps[tid]:
            raise ReportBindingError(f"Completion task '{tid}' names family '{fid}', manifest says '{reps[tid]}'")
        prob = problems_by_id.get(tid)
        meta = manifest["families"][reps[tid]]
        if not prob or prob.get("id") != tid:
            raise ReportBindingError(f"Missing or mislabelled Design A problem '{tid}'")
        # The dev loader may replace the source family with its canonical component.
        sources = meta["source_family_ids"] if prob.get("family_id") == reps[tid] else [prob.get("family_id")]
        if not any(design_a_row_sha256(prob | {"family_id": source}) == meta["representative_sha256"]["rl"]
                   for source in sources):
            raise ReportBindingError(f"Problem '{tid}' differs from the frozen dev representative")
        for key in ("track", "category"):
            if c.get(key) and c[key] != prob.get(key):
                raise ReportBindingError(f"Completion task '{tid}' disagrees with its problem on {key}")
    return reps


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
    dev_families = (_check_design_a_completions(completions, manifest, problems_by_id)
                    if is_design_a_config(eval_config) else {})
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
            "family_id": str(dev_families.get(tid) or row.get("family_id") or prob.get("family_id") or ""),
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
    report = {
        "schema_version": eval_config["report_binding"]["report_schema_version"],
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
    if is_design_a_config(eval_config):
        report["split_rules_hash"] = eval_config["provenance"]["split_rules_hash"]
    return report


def verify_report_binding(report: dict[str, Any], eval_config: dict[str, Any]) -> None:
    """Reject a report whose schema, config hash or marker policy hash is absent or mismatched."""
    name = report.get("tag", "<untagged>")
    schema = (eval_config.get("report_binding") or {}).get("report_schema_version") or EVAL_REPORT_V2_SCHEMA_VERSION
    if report.get("schema_version") != schema:
        raise ReportBindingError(f"Report '{name}' is not a {schema} report")
    keys = [("eval_config_hash", eval_config.get("config_hash")),
            ("marker_policy_hash", eval_config.get("marker_policy_hash"))]
    if is_design_a_config(eval_config):
        keys.append(("split_rules_hash", (eval_config.get("provenance") or {}).get("split_rules_hash")))
    for key, expected in keys:
        got = report.get(key)
        if not got or not expected or got != expected:
            raise ReportBindingError(f"Report '{name}' {key} is absent or mismatched: {got!r} != {expected!r}")
    if report.get("split") != "private_dev":
        raise ReportBindingError(f"Report '{name}' is not a private_dev report")


def _require_same_dev_tasks(reports: list[dict[str, Any]]) -> None:
    coverage = {frozenset(str(o["task_id"]) for o in r["task_outcomes"]) for r in reports}
    if len(coverage) > 1:
        raise ReportBindingError("Design A reports must cover the same dev tasks")


def compare_private_dev_reports_v2(
    candidate_report: dict[str, Any],
    baseline_report: dict[str, Any],
    *,
    eval_config: dict[str, Any],
    repo: Path = REPO,
) -> dict[str, Any]:
    """v1 promotion gates, applied only to reports bound to this v2 (or Design A) config and marker policy."""
    verify_scoring_config(eval_config, require_sealed_locked=False, repo=repo)
    verify_report_binding(candidate_report, eval_config)
    verify_report_binding(baseline_report, eval_config)
    if is_design_a_config(eval_config):
        _require_same_dev_tasks([candidate_report, baseline_report])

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
    verify_scoring_config(eval_config, require_sealed_locked=False, repo=repo)
    for r in reports:
        verify_report_binding(r, eval_config)
    if is_design_a_config(eval_config):
        _require_same_dev_tasks(reports)
    return select_best_candidate(reports)


# ---------------------------------------------------------------------------------------------- Design A arms

DESIGN_A_ARM_RULE = "design_a_arm_v1"


def check_completion_coverage(completions: list[dict[str, Any]], problem_ids: set[str] | list[str],
                              eval_config: dict[str, Any]) -> None:
    """Every dev task × configured decoding seed × sample index exactly once, and nothing else."""
    dec = eval_config["decoding"]["private_dev"]
    n = int(dec["samples_per_problem_per_seed"])
    want = Counter((int(s), str(t), k) for s in dec["seeds"] for t in problem_ids for k in range(n))
    try:
        got = Counter((int(c["seed"]), str(c["task_id"]), int(c.get("sample_idx", 0))) for c in completions)
    except (KeyError, TypeError, ValueError) as e:
        raise ReportBindingError(f"completion rows lack seed, task_id or sample_idx: {e}")
    if got != want:
        missing, extra = sum((want - got).values()), sum((got - want).values())
        raise ReportBindingError(f"completions must cover each dev task x seed x sample exactly once "
                                 f"({missing} missing, {extra} extra or duplicated)")


def compare_design_a_arms(
    treatment_report: dict[str, Any],
    control_report: dict[str, Any],
    *,
    eval_config: dict[str, Any],
    repo: Path = REPO,
) -> dict[str, Any]:
    """The preregistered treatment-vs-control rule (results/round4_design_a_sft_results.md), not a promotion gate.

    Prefer treatment only if, on every decoding seed, overall pass@1 and context compile rate are higher and
    algorithm pass@1 is not lower (0 pp allowed loss), and the overall gain stays positive when any one dev family
    is dropped. Otherwise retain control. Promotion against the released baseline is `compare_private_dev_reports_v2`.
    """
    if not is_design_a_config(eval_config):
        raise ReportBindingError("the arm rule applies to Design A reports only")
    base = compare_private_dev_reports_v2(treatment_report, control_report, eval_config=eval_config, repo=repo)
    per_seed: dict[str, dict[str, Any]] = {}
    for s, g in base["per_seed_gates"].items():
        ok = (g["dev_pass_at_1_delta_pp"] > 0 and g["context_compile_delta_pp"] > 0
              and g["algo_pass_at_1_delta_pp"] >= 0)
        per_seed[s] = {k: g[k] for k in ("dev_pass_at_1_delta_pp", "context_compile_delta_pp",
                                          "algo_pass_at_1_delta_pp")} | {"seed_rule_passed": ok}
    lofo = base["leave_one_family_out"]
    survives = lofo["min_lofo_delta_pp"] > 0
    prefer = bool(per_seed) and all(v["seed_rule_passed"] for v in per_seed.values()) and survives
    return {
        "rule": DESIGN_A_ARM_RULE,
        "treatment_tag": treatment_report["tag"],
        "control_tag": control_report["tag"],
        "eval_config_hash": base["eval_config_hash"],
        "marker_policy_hash": base["marker_policy_hash"],
        "split_rules_hash": eval_config["provenance"]["split_rules_hash"],
        "overall_pass_at_1_bootstrap": base["overall_pass_at_1_bootstrap"],
        "leave_one_family_out": lofo,
        "gain_survives_any_one_family_dropped": survives,
        "per_seed": per_seed,
        "arm_decision": "prefer_treatment" if prefer else "retain_control",
        "is_promotion_decision": False,
    }


def _aggregate_view(report: dict[str, Any]) -> dict[str, Any]:
    """Aggregates only (no task or family identifiers) for terminal output."""
    def pick(sl: dict[str, Any]) -> dict[str, Any]:
        return {k: sl[k] for k in ("tasks", "samples", "pass_at_1", "compile_rate", "statuses")}
    return {"tag": report["tag"], "overall": pick(report["overall"]),
            "by_seed": {s: {k: pick(v[k]) for k in ("overall", "context_unit", "algo_unit")}
                        for s, v in report["by_seed"].items()}}


def _load_scoring_inputs(args) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    from data_gen import round4_dataset_builder as B
    from eval.round4_design_a_dev import load_dev_problems
    cfg = _read_json(args.config)
    verify_eval_config_design_a(cfg, require_sealed_locked=True)
    manifest = B.load_design_a_manifest(args.split_manifest, args.config)
    return cfg, manifest, load_dev_problems(args.problems, manifest)


def _check_generation_meta(meta: dict[str, Any], cfg: dict[str, Any], manifest: dict[str, Any],
                           problems_path: Path) -> None:
    from data_gen.round4_dataset_builder import sha256_bytes
    from scripts.round4_dev_generate import GEN_SCHEMA_VERSION, SAMPLER, SEED_DOMAIN, fingerprint
    if meta.get("fingerprint") != fingerprint({k: v for k, v in meta.items() if k != "fingerprint"}):
        raise ReportBindingError("invalid generation fingerprint")
    weights = (meta.get("model_files_sha256") or {}).get("model.safetensors")
    if not isinstance(weights, str) or len(weights) != 64 or any(c not in "0123456789abcdef" for c in weights):
        raise ReportBindingError("missing or invalid model.safetensors SHA-256")
    expect = {"schema_version": GEN_SCHEMA_VERSION, "sampler": SAMPLER, "seed_domain": SEED_DOMAIN,
              "eval_config_hash": cfg["config_hash"], "split_rules_hash": cfg["provenance"]["split_rules_hash"],
              "manifest_hash": manifest["manifest_hash"], "problems_sha256": sha256_bytes(problems_path.read_bytes()),
              "decoding": cfg["decoding"]["private_dev"]}
    for k, v in expect.items():
        if meta.get(k) != v:
            raise ReportBindingError(f"generation metadata {k} does not match the scoring inputs")


def _cmd_score_dev(args) -> None:
    import subprocess
    from eval.round4_design_a_dev import check_private_out, write_private
    cfg, manifest, problems = _load_scoring_inputs(args)
    check_private_out(args.out)
    from scripts.round4_dev_generate import completion_hash
    if not 1 <= args.workers <= 4:
        raise ReportBindingError("score-dev requires 1 to 4 workers")
    completions = [json.loads(line) for line in args.completions.read_bytes().splitlines()
                   if line.strip()]
    check_completion_coverage(completions, set(problems), cfg)
    meta_path = args.completions.with_name(args.completions.name + ".meta.json")
    if not meta_path.is_file():
        raise ReportBindingError(f"missing generation metadata {meta_path.name}")
    meta = _read_json(meta_path)
    _check_generation_meta(meta, cfg, manifest, args.problems)
    if meta.get("tag") != args.tag:
        raise ReportBindingError(f"generation tag {meta.get('tag')!r} != --tag {args.tag!r}")
    if any(c.get("completion_sha256") != completion_hash(c, meta["fingerprint"]) for c in completions):
        raise ReportBindingError("completion content or generation fingerprint mismatch")
    model_id = f"{meta['tag']}@{meta['model_files_sha256']['model.safetensors']}"
    image = cfg["compiler"]["docker_image"]
    # Never let Docker pull: the pinned digest must already be local.
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode != 0:
        raise SystemExit(f"pinned Swift image {image} is not available locally; refusing to pull")
    with CompilePool(workers=args.workers, image=image,
                     compile_timeout_s=int(cfg["compiler"]["compile_timeout_s"])) as pool:
        report = score_private_dev_completions_v2(
            completions, problems, eval_config=cfg, manifest=manifest, split_name="private_dev", pool=pool,
            backend="docker", tag=args.tag, model_id=model_id)
    report["generation"] = {k: meta[k] for k in (
        "fingerprint", "model_files_sha256", "device", "dtype", "versions", "manifest_hash", "problems_sha256",
        "sampler", "seed_domain")}
    write_private(args.out, (json.dumps(report, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode())
    print(json.dumps(_aggregate_view(report), indent=1))


def _cmd_compare(args) -> None:
    from eval.round4_design_a_dev import write_private
    cfg = _read_json(args.config)
    a, b = _read_json(args.first), _read_json(args.second)
    verify_eval_config_design_a(cfg, require_sealed_locked=True)
    for key in ("manifest_hash", "problems_sha256", "device", "dtype", "versions", "sampler", "seed_domain"):
        if key not in a.get("generation", {}) or a["generation"][key] != b.get("generation", {}).get(key):
            raise ReportBindingError(f"unmatched generation settings: {key}")
    for report in (a, b):
        check_completion_coverage(report["task_outcomes"], set(report["overall"]["per_task_pass_rate"]), cfg)
    if args.cmd == "compare-arms":
        result = compare_design_a_arms(a, b, eval_config=cfg)
    else:
        result = compare_private_dev_reports_v2(a, b, eval_config=cfg)
    if args.out:
        write_private(args.out, (json.dumps(result, indent=1, sort_keys=True) + "\n").encode())
    shown = {k: v for k, v in result.items() if k != "leave_one_family_out"}
    shown["leave_one_family_out"] = {k: v for k, v in result["leave_one_family_out"].items()
                                     if k != "most_influential_family_id"}
    print(json.dumps(shown, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description="Round 4 v2 (per-job marker) eval config CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    init_p = sub.add_parser("init-config", help="Write configs/round4_eval_config_v2.json from verified v1.")
    init_p.add_argument("--out", type=Path, default=REPO / V2_CONFIG_PATH)
    ver_p = sub.add_parser("verify-config", help="Verify the v2 config, policy and provenance binding.")
    ver_p.add_argument("--config", type=Path, default=REPO / V2_CONFIG_PATH)
    da_p = sub.add_parser("init-design-a-config", help="Write the Design A config from v2 and the Design A rules.")
    da_p.add_argument("--out", type=Path, default=REPO / DESIGN_A_CONFIG_PATH)
    dv_p = sub.add_parser("verify-design-a-config", help="Verify the Design A config and its bindings.")
    dv_p.add_argument("--config", type=Path, default=REPO / DESIGN_A_CONFIG_PATH)
    sc_p = sub.add_parser("score-dev", help="Score Design A private-dev completions in the pinned Docker sandbox.")
    sc_p.add_argument("--completions", type=Path, required=True)
    sc_p.add_argument("--problems", type=Path, required=True)
    sc_p.add_argument("--split-manifest", type=Path, required=True)
    sc_p.add_argument("--config", type=Path, default=REPO / DESIGN_A_CONFIG_PATH)
    sc_p.add_argument("--tag", required=True)
    sc_p.add_argument("--out", type=Path, required=True, help="private (git-ignored) report path")
    sc_p.add_argument("--workers", type=int, default=4)
    for name, first, second, help_ in (
            ("compare-arms", "--treatment", "--control", "Preregistered Design A treatment-vs-control rule."),
            ("promote", "--candidate", "--baseline", "Frozen promotion gates against the released baseline.")):
        p = sub.add_parser(name, help=help_)
        p.add_argument(first, dest="first", type=Path, required=True)
        p.add_argument(second, dest="second", type=Path, required=True)
        p.add_argument("--config", type=Path, default=REPO / DESIGN_A_CONFIG_PATH)
        p.add_argument("--out", type=Path, help="optional private (git-ignored) result path")
    args = ap.parse_args()

    if args.cmd == "score-dev":
        _cmd_score_dev(args)
        return
    if args.cmd in ("compare-arms", "promote"):
        _cmd_compare(args)
        return

    if args.cmd in ("init-design-a-config", "verify-design-a-config"):
        if args.cmd == "init-design-a-config":
            if args.out.exists():
                raise SystemExit(f"Refusing to overwrite Design A config: {args.out}")
            cfg = build_eval_config_design_a(*load_design_a_provenance())
            verify_eval_config_design_a(cfg, require_sealed_locked=True)
            args.out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            path = args.out
        else:
            cfg = _read_json(args.config)
            verify_eval_config_design_a(cfg, require_sealed_locked=True)
            path = args.config
        print(f"Design A eval config OK: {path} (hash={cfg['config_hash'][:16]}, "
              f"rules={cfg['provenance']['split_rules_hash'][:16]})")
        return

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
