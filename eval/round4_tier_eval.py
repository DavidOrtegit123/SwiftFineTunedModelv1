"""Round 4 calibrated tier scoring: tier eval config, a persisted scorer and the pilot band report.

Brief: docs/ROUND4_OPUS_CALIBRATED_TIER.md. The tier config is the frozen Design A config with only provenance,
report binding, quotas and a `tier` section changed: decoding, compiler, sandbox, prompts and `r4-marker-v2` are
inherited unchanged.

**Harness persistence fix.** `score_completions_persisted` scores exactly like `score_private_dev_completions_v2`
(same extraction, assembly, marker rule, statuses and buckets), but appends every job's start, raw compile or run
result (status, exit code, first 4 KiB of redacted stderr) and outcome to a private JSONL ledger before any later
check can raise. If a job raises, no further job starts and a stop record lists finished, failed and unsent jobs.

Scorable splits: `pilot`, and `dev_cal` only against the private frozen tier manifest
(`data/synth/round4/cal_tier_private/split.json`) verified under the config's rules hash, with every problem row
checked against its frozen representative hash (`load_dev_cal_problems`). `sealed_cal` stays locked.

    uv run --offline python -m eval.round4_tier_eval scaffold
    ... python -m eval.round4_tier_eval pilot-generate --model-dir STOCK --pilot-dir RUN --out OUT.jsonl
    uv run --offline python -m eval.round4_tier_eval pilot-score --pilot-dir RUN --completions OUT.jsonl \\
        --out-dir data/synth/round4/cal_tier_private/pilot_1_score --pilot-round 1
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data_gen import round4_dataset_builder as B
from data_gen.round4_split import SealedEvalLockedError, SplitManifestError
from data_gen.round4_tier_spec import (BAND, FORM_TRACK, FORMS, MAX_PILOT_ROUNDS, MIN_PER_SPLIT, PILOT_SIZE,
                                       SPLITS, TARGET_PER_SPLIT, TIER_VERSION, band_decision, form_quotas,
                                       next_spec_level)
from data_gen.round4_split import design_a_row_sha256
from data_gen.round4_tier_split import (TIER_FROZEN_MANIFEST_PATH, TIER_MANIFEST_PATH, TIER_SCHEMA_VERSION,
                                        load_tier_runs, verify_tier_manifest)
from eval.benchmarks import MARKER_PREFIXES, extract_code, strip_thinking
from eval.round4_eval import EvalConfigError, _aggregate_slice, paired_bootstrap_pp
from eval.round4_eval_v2 import (DESIGN_A_CONFIG_PATH, MARKER_POLICY_V2, ReportBindingError,
                                 assemble_round4_task_swift_v2, compute_eval_config_v2_hash,
                                 compute_marker_policy_hash, marker_line_passed, new_job_marker, redact_markers,
                                 verify_eval_config_design_a)
from eval.sandbox import cleanup_job, run_binary
from eval.score import classify_compile_error

TIER_CONFIG_SCHEMA_VERSION = "round4.eval_config.cal_tier.v1"
TIER_REPORT_SCHEMA_VERSION = "round4.eval_report.cal_tier.v1"
PILOT_REPORT_SCHEMA_VERSION = "round4.cal_tier.pilot_report.v1"
PILOT_GEN_SCHEMA_VERSION = "round4.cal_tier.pilot_completions.v1"
DEV_GEN_SCHEMA_VERSION = "round4.cal_tier.dev_completions.v1"
DEV_REPORT_SCHEMA_VERSION = "round4.cal_tier.dev_report.v1"
DEV_COMPARE_SCHEMA_VERSION = "round4.cal_tier.dev_compare.v1"
FORM_LOSS_LIMIT_PP = 10.0  # brief: default selection rule, no form loses more than 10 points
TIER_CONFIG_PATH = "configs/round4_eval_config_cal_tier.json"
STOCK_MODEL = {"repo": "Qwen/Qwen2.5-Coder-0.5B-Instruct", "revision": "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"}
STDERR_HEAD_BYTES = 4096
SCORABLE_SPLITS = ("pilot", "dev_cal")
_TIER_CHANGED_KEYS = ("schema_version", "created_utc", "config_hash", "provenance", "report_binding",
                      "holdout_quotas", "tier")


class PilotError(ValueError):
    """Fail-closed refusal of a pilot batch, its completions or its report."""


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise EvalConfigError(f"required file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------- config

def tier_section() -> dict[str, Any]:
    return {
        "tier_version": TIER_VERSION,
        "scorable_splits": list(SCORABLE_SPLITS),
        "pilot": {"size": PILOT_SIZE, "form_quotas": form_quotas(PILOT_SIZE),
                  "band_inclusive": [str(BAND[0]), str(BAND[1])], "max_rounds": MAX_PILOT_ROUNDS,
                  "decoding_section": "private_dev", "stock_model": dict(STOCK_MODEL)},
        "harness": {"persist_before_guards": True, "stderr_head_bytes": STDERR_HEAD_BYTES,
                    "stop_on_first_job_error": True},
        "analysis": {"primary": "pooled pass@1", "bootstrap": "paired over tasks", "bootstrap_draws": 20000,
                     "bootstrap_seed": 42,
                     "default_selection_rule": "paired 95% CI on dev_cal excludes zero and no form loses more "
                                               "than 10 points"},
    }


def tier_quotas() -> dict[str, Any]:
    return {"splits": list(SPLITS), "per_form_target": form_quotas(TARGET_PER_SPLIT),
            "per_form_minimum": form_quotas(MIN_PER_SPLIT), "representatives_per_family": 1}


def _tier_report_binding() -> dict[str, Any]:
    return {"report_schema_version": TIER_REPORT_SCHEMA_VERSION, "require_matching_config_hash": True,
            "require_matching_marker_policy_hash": True, "require_matching_split_rules_hash": True,
            "applies_to": ["pilot_report", "dev_cal_reports"]}


def load_tier_provenance(repo: Path = REPO) -> tuple[dict[str, Any], dict[str, Any]]:
    """The verified Design A config and the verified on-disk tier manifest (scaffold or populated)."""
    base = _read_json(repo / DESIGN_A_CONFIG_PATH)
    verify_eval_config_design_a(base, require_sealed_locked=True, repo=repo)
    manifest = _read_json(repo / TIER_MANIFEST_PATH)
    try:
        verify_tier_manifest(manifest, repo=repo)
    except SplitManifestError as e:
        raise EvalConfigError(f"tier split rules failed verification: {e}") from e
    return base, manifest


def _provenance(base: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    return {"base_config_path": DESIGN_A_CONFIG_PATH, "base_config_hash": base["config_hash"],
            "split_rules_path": TIER_MANIFEST_PATH, "split_rules_schema_version": TIER_SCHEMA_VERSION,
            "split_rules_hash": manifest["rules_hash"], "inherits_design_a_sections_unchanged": True}


def build_eval_config_tier(base: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(base)
    cfg.pop("config_hash", None)
    cfg.update(schema_version=TIER_CONFIG_SCHEMA_VERSION, created_utc=datetime.now(timezone.utc).isoformat(),
               provenance=_provenance(base, manifest), report_binding=_tier_report_binding(),
               holdout_quotas=tier_quotas(), tier=tier_section())
    cfg["config_hash"] = compute_eval_config_v2_hash(cfg)
    return cfg


def verify_eval_config_tier(config: dict[str, Any], *, require_sealed_locked: bool = True,
                            repo: Path = REPO) -> None:
    if config.get("schema_version") != TIER_CONFIG_SCHEMA_VERSION:
        raise EvalConfigError(f"unsupported tier eval config schema {config.get('schema_version')!r}")
    if not config.get("frozen"):
        raise EvalConfigError("tier eval config is not marked frozen=True")
    if config.get("config_hash") != compute_eval_config_v2_hash(config):
        raise EvalConfigError("tier eval config hash mismatch")
    if config.get("marker_policy") != MARKER_POLICY_V2 or (
            config.get("marker_policy_hash") != compute_marker_policy_hash(MARKER_POLICY_V2)):
        raise EvalConfigError("tier marker policy differs from r4-marker-v2")
    base, manifest = load_tier_provenance(repo)
    for k in sorted(set(base) | set(config)):
        if k not in _TIER_CHANGED_KEYS and base.get(k) != config.get(k):
            raise EvalConfigError(f"tier config section '{k}' differs from the frozen Design A config")
    if config.get("provenance") != _provenance(base, manifest):
        raise EvalConfigError("tier provenance is not bound to Design A and the on-disk tier rules hash")
    if config.get("report_binding") != _tier_report_binding() or config.get("holdout_quotas") != tier_quotas():
        raise EvalConfigError("tier report binding or quotas differ from code")
    if config.get("tier") != tier_section():
        raise EvalConfigError("tier section differs from code")
    sealed = (config.get("decoding") or {}).get("sealed_test") or {}
    if require_sealed_locked and (not sealed.get("locked", False) or sealed.get("allow_scoring", False)):
        raise EvalConfigError("the sealed decoding section must remain locked")


def load_frozen_tier_manifest(eval_config: dict[str, Any], manifest_path: Path | None = None,
                              repo: Path = REPO) -> dict[str, Any]:
    """The private frozen tier manifest, verified populated under the rules hash the tier config binds."""
    path = Path(manifest_path) if manifest_path is not None else repo / TIER_FROZEN_MANIFEST_PATH
    try:
        manifest = _read_json(path)
        verify_tier_manifest(manifest, populated=True,
                             expected_rules_hash=eval_config["provenance"]["split_rules_hash"], repo=repo)
    except (OSError, json.JSONDecodeError, KeyError, EvalConfigError, SplitManifestError) as e:
        raise ReportBindingError(f"dev_cal needs the frozen tier manifest: {type(e).__name__}: {e}") from None
    return manifest


def assert_tier_split_allowed(split_name: str, eval_config: dict[str, Any], repo: Path = REPO,
                              manifest_path: Path | None = None) -> None:
    verify_eval_config_tier(eval_config, repo=repo)
    if split_name in ("sealed_cal", "sealed_test"):
        raise SealedEvalLockedError(f"Refusing to score {split_name}: the sealed lock is active")
    if split_name == "dev_cal":
        load_frozen_tier_manifest(eval_config, manifest_path, repo)
        return
    if split_name != "pilot":
        raise ReportBindingError(f"split {split_name!r} is not scorable under the tier config")


# ---------------------------------------------------------------------------------------------- ledger

def job_key(c: dict[str, Any]) -> str:
    return f"{c['task_id']}:{int(c['seed'])}:{int(c.get('sample_idx', 0))}"


def _stderr_head(text: str, marker: str | None) -> str:
    return redact_markers(text or "", marker).encode("utf-8")[:STDERR_HEAD_BYTES].decode("utf-8", errors="ignore")


class JobLedger:
    """Append-only private JSONL (created exclusively, mode 0600). Every record is flushed when written."""

    def __init__(self, path: Path):
        path = Path(path)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = path
        self._f = os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8")
        self._lock = threading.Lock()
        self.planned: list[str] = []
        self.started: set[str] = set()
        self.finished: set[str] = set()
        self.failed: set[str] = set()

    def write(self, rec: dict[str, Any]) -> None:
        with self._lock:
            self._f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
            self._f.flush()
            os.fsync(self._f.fileno())

    def plan(self, keys: list[str], **meta) -> None:
        self.planned = list(keys)
        self.write({"type": "plan", "jobs": self.planned, **meta})

    def start(self, key: str) -> None:
        with self._lock:
            self.started.add(key)
        self.write({"type": "start", "job": key})

    def raw(self, key: str, **rec) -> None:
        self.write({"type": "raw", "job": key, **rec})

    def outcome(self, key: str, outcome: dict[str, Any]) -> None:
        self.write({"type": "outcome", "job": key, "outcome": outcome})
        with self._lock:
            self.finished.add(key)

    def error(self, key: str, exc: BaseException) -> None:
        with self._lock:
            self.failed.add(key)
        self.write({"type": "job_error", "job": key, "error": f"{type(exc).__name__}: {str(exc)[:300]}"})

    def stop(self, exc: BaseException) -> None:
        self.write({"type": "stop", "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                    "finished": sorted(self.finished), "failed": sorted(self.failed),
                    "submitted_unfinished": sorted(self.started - self.finished - self.failed),
                    "unsent": [k for k in self.planned if k not in self.started]})

    def done(self) -> None:
        self.write({"type": "done", "finished": len(self.finished)})

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "JobLedger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def ledger_summary(path: Path) -> dict[str, Any]:
    recs = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    kinds = Counter(r["type"] for r in recs)
    plan = next((r["jobs"] for r in recs if r["type"] == "plan"), [])
    stop = next((r for r in recs if r["type"] == "stop"), None)
    return {"planned": len(plan), "started": kinds["start"], "raw": kinds["raw"], "finished": kinds["outcome"],
            "job_errors": kinds["job_error"], "stopped": stop is not None, "done": kinds["done"] == 1,
            "unsent": len(stop["unsent"]) if stop else 0}


# ---------------------------------------------------------------------------------------------- scoring

def _score_one(row: dict[str, Any], prob: dict[str, Any], *, flags: tuple[str, ...], run_timeout_s: int,
               thinking: str, pool, ledger: JobLedger, key: str) -> dict[str, Any]:
    """`score_private_dev_completions_v2._eval_one` for the docker backend, plus raw records in the ledger."""
    tid = str(row["task_id"])
    base = {
        "task_id": tid,
        "family_id": str(row.get("family_id") or prob.get("family_id") or ""),
        "track": str(row.get("track") or prob.get("track") or ("context_unit" if prob.get("context") else "algo_unit")),
        "category": str(row.get("category") or prob.get("category") or "uncategorized"),
        "seed": int(row["seed"]),
        "sample_idx": int(row.get("sample_idx", 0)),
        "gen_tokens": int(row.get("gen_tokens", 0)),
    }

    def fail(status: str, bucket: str, detail: str = "", compiled: bool = False) -> dict[str, Any]:
        return {**base, "compiled": compiled, "passed": False, "status": status, "error_bucket": bucket,
                "detail": detail}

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
            ledger.raw(key, stage="compile", status=status, exit_code=getattr(comp, "exit_code", None),
                       stderr_head=_stderr_head(comp.stderr, marker))
            bucket = "compile_timeout" if comp.timed_out else classify_compile_error(comp.stderr)
            return fail(status, bucket, redact_markers(comp.stderr, marker)[-500:])
        res = run_binary(comp.job_dir, image=pool.image, run_timeout_s=run_timeout_s)
        ledger.raw(key, stage="run", status=res.status, exit_code=getattr(res, "exit_code", None),
                   stderr_head=_stderr_head(getattr(res, "stderr", ""), marker))
        passed = res.status == "ok" and marker_line_passed(res.stdout, marker)
        if passed:
            status = bucket = "pass"
        elif res.status in ("ok", "nonzero"):
            status = bucket = "test_fail"
        else:
            status = bucket = res.status
        detail = redact_markers((res.stdout + "\n" + res.stderr).strip(), marker)[-500:]
        return {**base, "compiled": True, "passed": passed, "status": status, "error_bucket": bucket,
                "detail": detail}
    finally:
        cleanup_job(comp.job_dir)


_UNSENT = object()


def score_jobs(completions: list[dict[str, Any]], problems_by_id: dict[str, dict[str, Any]], *,
               flags: tuple[str, ...], run_timeout_s: int, thinking: str, pool, ledger: JobLedger,
               **plan_meta) -> list[dict[str, Any]]:
    """Score in order with `pool.n` workers. After any job raises, no new job starts; the stop is recorded."""
    keys = [job_key(c) for c in completions]
    if len(set(keys)) != len(keys):
        raise ReportBindingError("duplicate (task, seed, sample) jobs in completions")
    missing = sorted({str(c["task_id"]) for c in completions} - set(problems_by_id))
    if missing:
        raise ReportBindingError(f"{len(missing)} completion tasks have no problem")
    ledger.plan(keys, **plan_meta)
    halt = threading.Event()

    def one(c: dict[str, Any], key: str):
        if halt.is_set():
            return _UNSENT
        ledger.start(key)
        try:
            out = _score_one(c, problems_by_id[str(c["task_id"])], flags=flags, run_timeout_s=run_timeout_s,
                             thinking=thinking, pool=pool, ledger=ledger, key=key)
        except BaseException as e:
            halt.set()
            ledger.error(key, e)
            raise
        ledger.outcome(key, out)
        return out

    with ThreadPoolExecutor(max_workers=max(1, int(pool.n))) as ex:
        futs = [ex.submit(one, c, k) for c, k in zip(completions, keys)]
        wait(futs)
    errors = [f.exception() for f in futs if f.exception() is not None]
    if errors:
        ledger.stop(errors[0])
        raise errors[0]
    ledger.done()
    return [f.result() for f in futs]


def score_completions_persisted(completions: list[dict[str, Any]], problems_by_id: dict[str, dict[str, Any]], *,
                                eval_config: dict[str, Any], split_name: str, pool, ledger: JobLedger,
                                repo: Path = REPO, manifest_path: Path | None = None) -> list[dict[str, Any]]:
    assert_tier_split_allowed(split_name, eval_config, repo=repo, manifest_path=manifest_path)
    if not completions:
        raise ValueError("no completions to score")
    for c in completions:
        if c.get("split") in ("sealed_cal", "sealed_test"):
            raise SealedEvalLockedError(f"completion for {c.get('task_id')!r} is tagged {c.get('split')}")
    return score_jobs(completions, problems_by_id, flags=tuple(eval_config["compiler"]["flags"]),
                      run_timeout_s=int(eval_config["compiler"]["run_timeout_s"]),
                      thinking=str(eval_config["prompt_format"]["thinking"]), pool=pool, ledger=ledger,
                      split=split_name, eval_config_hash=eval_config["config_hash"])


# ---------------------------------------------------------------------------------------------- dev_cal

def load_dev_cal_problems(run_dirs: list[Path], eval_config: dict[str, Any], *, manifest_path: Path | None = None,
                          repo: Path = REPO) -> tuple[dict[str, dict[str, Any]], str, str]:
    """(dev_cal problems by id, sha256 of their rows in manifest order, manifest hash). Never returns sealed rows.

    Every dev_cal family's member must be present in the given runs, and both of its views must hash to the frozen
    representative hashes."""
    manifest = load_frozen_tier_manifest(eval_config, manifest_path, repo)
    try:
        sft, rl, _ = load_tier_runs(run_dirs)
    except SplitManifestError as e:
        raise ReportBindingError(f"dev_cal runs refused: {e}") from None
    views = {"sft": {r["id"]: r for r in sft}, "rl": {r["id"]: r for r in rl}}
    problems: dict[str, dict[str, Any]] = {}
    for fid in sorted(manifest["families"]):
        meta = manifest["families"][fid]
        if meta["split"] != "dev_cal":
            continue
        rid = meta["member_id"]
        for v in ("sft", "rl"):
            row = views[v].get(rid)
            if row is None or design_a_row_sha256(row) != meta["representative_sha256"][v]:
                raise ReportBindingError(f"dev_cal {fid}: {v} row missing or changed since the freeze")
        problems[rid] = views["rl"][rid]
    want = manifest["population_report"]["quotas"]["dev_cal"]
    got = {f: sum(r["category"] == f for r in problems.values()) for f in FORMS}
    if got != {f: want[f] for f in FORMS}:
        raise ReportBindingError(f"dev_cal form counts {got} differ from the frozen quotas {want}")
    digest = hashlib.sha256("".join(design_a_row_sha256(r) for r in problems.values()).encode()).hexdigest()
    return problems, digest, manifest["manifest_hash"]


def _brief(rows: list[dict[str, Any]]) -> dict[str, Any]:
    agg = _aggregate_slice(rows)
    return {k: agg[k] for k in ("tasks", "samples", "pass_at_1", "pass_at_1_wilson95", "compile_rate",
                                "passed_samples", "compiled_samples", "error_buckets")}


def dev_report(outcomes: list[dict[str, Any]], problems: dict[str, dict[str, Any]], *, eval_config: dict[str, Any],
               manifest_hash: str, problems_sha256: str, tag: str, model_sha256: str) -> dict[str, Any]:
    """Aggregate dev_cal report bound to config, manifest, problems and weights. No task identifiers."""
    seeds = [int(s) for s in eval_config["decoding"]["private_dev"]["seeds"]]
    samples = int(eval_config["decoding"]["private_dev"]["samples_per_problem_per_seed"])
    want = sorted(f"{t}:{s}:{k}" for t in problems for s in seeds for k in range(samples))
    if sorted(job_key(o) for o in outcomes) != want:
        raise ReportBindingError(f"dev_cal outcomes do not cover the plan exactly ({len(outcomes)} vs {len(want)})")
    return {
        "schema_version": DEV_REPORT_SCHEMA_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "split": "dev_cal", "tag": tag, "model_sha256": model_sha256,
        "eval_config_hash": eval_config["config_hash"], "marker_policy_hash": eval_config["marker_policy_hash"],
        "split_rules_hash": eval_config["provenance"]["split_rules_hash"], "manifest_hash": manifest_hash,
        "problems_sha256": problems_sha256, "draws": len(outcomes),
        "passes": sum(bool(o["passed"]) for o in outcomes),
        "overall": _brief(outcomes),
        "by_form": {f: _brief([o for o in outcomes if o["category"] == f]) for f in FORMS},
        "by_seed": {str(s): _brief([o for o in outcomes if int(o["seed"]) == s]) for s in seeds},
    }


def _task_pass(outcomes: list[dict[str, Any]], form: str | None = None) -> dict[str, float]:
    by: dict[str, list[bool]] = {}
    for o in outcomes:
        if form is None or o["category"] == form:
            by.setdefault(str(o["task_id"]), []).append(bool(o["passed"]))
    return {t: sum(v) / len(v) for t, v in by.items()}


def compare_dev_outcomes(cand_outcomes: list[dict[str, Any]], ref_outcomes: list[dict[str, Any]],
                         cand_report: dict[str, Any], ref_report: dict[str, Any]) -> dict[str, Any]:
    """Pre-registered dev_cal comparison: paired bootstrap over tasks (20,000 draws, seed 42) on pooled pass@1,
    per-form deltas, and the brief's default selection rule. Descriptive here: never a promotion decision."""
    for k in ("split", "eval_config_hash", "marker_policy_hash", "split_rules_hash", "manifest_hash",
              "problems_sha256"):
        if cand_report.get(k) != ref_report.get(k):
            raise ReportBindingError(f"reports differ on {k}")
    for rows, rep_ in ((cand_outcomes, cand_report), (ref_outcomes, ref_report)):
        if len(rows) != rep_["draws"] or sum(bool(o["passed"]) for o in rows) != rep_["passes"]:
            raise ReportBindingError(f"outcomes do not match report {rep_['tag']}")
    cand, ref = _task_pass(cand_outcomes), _task_pass(ref_outcomes)
    if set(cand) != set(ref):
        raise ReportBindingError("candidate and reference cover different tasks")
    overall = paired_bootstrap_pp(cand, ref)
    by_form = {}
    for f in FORMS:
        c, r = _task_pass(cand_outcomes, f), _task_pass(ref_outcomes, f)
        by_form[f] = round(100.0 * (sum(c.values()) / len(c) - sum(r.values()) / len(r)), 2) if c else 0.0
    by_seed = {s: round(100.0 * (cand_report["by_seed"][s]["pass_at_1"] - ref_report["by_seed"][s]["pass_at_1"]), 2)
               for s in ref_report["by_seed"]}
    ci_ok = overall["ci95_pp"][0] > 0
    forms_ok = min(by_form.values()) >= -FORM_LOSS_LIMIT_PP
    return {
        "schema_version": DEV_COMPARE_SCHEMA_VERSION, "candidate": cand_report["tag"],
        "reference": ref_report["tag"], "manifest_hash": ref_report["manifest_hash"],
        "eval_config_hash": ref_report["eval_config_hash"], "problems_sha256": ref_report["problems_sha256"],
        "candidate_pass_at_1": cand_report["overall"]["pass_at_1"],
        "reference_pass_at_1": ref_report["overall"]["pass_at_1"],
        "overall_pass_at_1_bootstrap": overall, "by_form_delta_pp": by_form, "by_seed_delta_pp": by_seed,
        "compile_rate_delta_pp": round(100.0 * (cand_report["overall"]["compile_rate"]
                                                - ref_report["overall"]["compile_rate"]), 2),
        "default_rule": {"ci_lower_above_zero": ci_ok, "no_form_loses_more_than_10pp": forms_ok,
                         "meets_default_selection_rule": ci_ok and forms_ok},
        "is_promotion_decision": False,
    }


# ---------------------------------------------------------------------------------------------- pilot

def _load_pilot_part(run_dir: Path) -> tuple[list[dict[str, Any]], bytes, dict[str, Any]]:
    """(rl rows, raw rl.jsonl bytes, summary) for one live pilot run directory, rows checked against its summary."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if summary.get("dry_run") or summary.get("version") != TIER_VERSION:
        raise PilotError("not a live tier generator run")
    if not str(summary.get("batch", "")).startswith("pilot_"):
        raise PilotError(f"batch {summary.get('batch')!r} is not a pilot")
    raw = (run_dir / "rl.jsonl").read_bytes()
    rl, sft = B.read_jsonl(run_dir / "rl.jsonl"), B.read_jsonl(run_dir / "sft.jsonl")
    ids = summary.get("retained_ids")
    if [r["id"] for r in rl] != ids or [r["id"] for r in sft] != ids:
        raise PilotError("pilot rows do not match the retained IDs")
    v = B.check_schema(sft, rl) + B.rl_marker_violations(rl)
    if v:
        raise PilotError(f"pilot schema refused: {v[:5]}")
    for r in rl:
        if (r.get("generator_version") != TIER_VERSION or r.get("batch") != summary["batch"]
                or r.get("category") not in FORMS or r.get("track") != FORM_TRACK[r["category"]]
                or r.get("kind") != "unit_assert"):
            raise PilotError(f"pilot row {r.get('id')} does not match the tier generator output")
    counts = {f: sum(r["category"] == f for r in rl) for f in FORMS}
    if any(summary.get("retained_by_form", {}).get(f, 0) != counts[f] for f in FORMS):
        raise PilotError("summary retained_by_form does not match the rows")
    return rl, raw, summary


def load_pilot_problems(run_dirs: Path | list[Path] | tuple[Path, ...]
                        ) -> tuple[dict[str, dict[str, Any]], str, dict[str, Any]]:
    """(problems by id, sha256, summary) for a complete pilot batch; anything else is refused.

    A pilot may come in parts: a run and its continuations, listed in slot order. The parts must share the batch label
    and spec level, cover disjoint slot ranges and disjoint IDs and families, and together meet the pilot quota. The
    hash is over the parts' `rl.jsonl` bytes concatenated in order, so one directory hashes exactly its own file.
    """
    dirs = [Path(run_dirs)] if isinstance(run_dirs, (str, Path)) else [Path(d) for d in run_dirs]
    if not dirs:
        raise PilotError("no pilot directory given")
    if len({d.resolve() for d in dirs}) != len(dirs):
        raise PilotError("a pilot directory is listed twice")
    parts = [_load_pilot_part(d) for d in dirs]
    first = parts[0][2]
    if len(parts) > 1:
        for d, (_, _, sm) in zip(dirs, parts):
            if sm.get("batch") != first["batch"] or sm.get("spec_level") != first.get("spec_level"):
                raise PilotError(f"{d.name}: batch or spec level differs from the first part")
            if type(sm.get("start_index")) is not int or type(sm.get("attempts")) is not int:
                raise PilotError(f"{d.name}: summary lacks start_index or attempts")
        for (_, _, a), (_, _, b) in zip(parts, parts[1:]):
            if a["start_index"] + a["attempts"] > b["start_index"]:
                raise PilotError("pilot parts overlap in slots or are out of order")
    rows = [r for rl, _, _ in parts for r in rl]
    if len({r["id"] for r in rows}) != len(rows) or len({r["family_id"] for r in rows}) != len(rows):
        raise PilotError("pilot parts share IDs or families")
    by_form = {f: sum(r["category"] == f for r in rows) for f in FORMS}
    if by_form != form_quotas(PILOT_SIZE):
        raise PilotError(f"pilot is incomplete: {by_form} != {form_quotas(PILOT_SIZE)}")
    raw = b"".join(r for _, r, _ in parts)
    summary = dict(first) if len(parts) == 1 else {
        "version": TIER_VERSION, "batch": first["batch"], "spec_level": first.get("spec_level"),
        "retained_by_form": by_form, "retained_ids": [r["id"] for r in rows],
        "parts": [{"dir": str(d), "start_index": sm["start_index"], "attempts": sm["attempts"],
                   "retained": len(rl), "rl_sha256": hashlib.sha256(rw).hexdigest()}
                  for d, (rl, rw, sm) in zip(dirs, parts)]}
    return {r["id"]: r for r in rows}, hashlib.sha256(raw).hexdigest(), summary


def pilot_report(outcomes: list[dict[str, Any]], problems: dict[str, dict[str, Any]], *, eval_config: dict[str, Any],
                 pilot_round: int, spec_level: str, problems_sha256: str, model_sha256: str) -> dict[str, Any]:
    seeds = [int(s) for s in eval_config["decoding"]["private_dev"]["seeds"]]
    samples = int(eval_config["decoding"]["private_dev"]["samples_per_problem_per_seed"])
    want = sorted(f"{t}:{s}:{k}" for t in problems for s in seeds for k in range(samples))
    got = sorted(job_key(o) for o in outcomes)
    if got != want:
        raise PilotError(f"pilot outcomes do not cover the plan exactly ({len(got)} vs {len(want)} draws)")
    passes, draws = sum(bool(o["passed"]) for o in outcomes), len(outcomes)
    decision = band_decision(passes, draws, pilot_round)

    def brief(rows: list[dict[str, Any]]) -> dict[str, Any]:
        agg = _aggregate_slice(rows)
        return {k: agg[k] for k in ("tasks", "samples", "pass_at_1", "pass_at_1_wilson95", "compile_rate",
                                    "passed_samples", "compiled_samples", "error_buckets")}

    return {
        "schema_version": PILOT_REPORT_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "eval_config_hash": eval_config["config_hash"],
        "marker_policy_hash": eval_config["marker_policy_hash"],
        "split_rules_hash": eval_config["provenance"]["split_rules_hash"],
        "model": dict(STOCK_MODEL), "model_sha256": model_sha256, "problems_sha256": problems_sha256,
        "pilot_round": pilot_round, "spec_level": spec_level,
        "band_inclusive": [float(BAND[0]), float(BAND[1])],
        "draws": draws, "passes": passes, "pass_rate": round(passes / draws, 6),
        "decision": decision,
        "next_spec_level": next_spec_level(decision) if decision in ("easier", "harder") else None,
        "overall": brief(outcomes),
        "by_form": {f: brief([o for o in outcomes if o["category"] == f]) for f in FORMS},
        "by_seed": {str(s): brief([o for o in outcomes if int(o["seed"]) == s]) for s in seeds},
    }


# ---------------------------------------------------------------------------------------------- CLI

def _write_new(path: Path, data: bytes, mode: int) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def cmd_scaffold(_: argparse.Namespace) -> None:
    from data_gen.round4_tier_split import create_tier_scaffold
    manifest = create_tier_scaffold()
    verify_tier_manifest(manifest, populated=False)
    base = _read_json(REPO / DESIGN_A_CONFIG_PATH)
    verify_eval_config_design_a(base, require_sealed_locked=True)
    for p in (REPO / TIER_MANIFEST_PATH, REPO / TIER_CONFIG_PATH):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p.relative_to(REPO)}")
    _write_new(REPO / TIER_MANIFEST_PATH, (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode(), 0o644)
    cfg = build_eval_config_tier(base, manifest)
    _write_new(REPO / TIER_CONFIG_PATH, (json.dumps(cfg, indent=1, sort_keys=True) + "\n").encode(), 0o644)
    verify_eval_config_tier(cfg)
    print(json.dumps({"manifest": TIER_MANIFEST_PATH, "rules_hash": manifest["rules_hash"],
                      "manifest_hash": manifest["manifest_hash"], "config": TIER_CONFIG_PATH,
                      "config_hash": cfg["config_hash"]}, indent=1))


def _load_config() -> dict[str, Any]:
    cfg = _read_json(REPO / TIER_CONFIG_PATH)
    verify_eval_config_tier(cfg)
    return cfg


def cmd_pilot_generate(a: argparse.Namespace) -> None:
    """Stock (or any local) model on a complete pilot batch with the frozen private_dev decoding."""
    from eval.round4_design_a_dev import check_private_out, write_private
    from scripts import round4_dev_generate as G
    cfg = _load_config()
    decoding = G.decoding_policy(cfg)
    problems, problems_sha, summary = load_pilot_problems(a.pilot_dir)
    model_dir = a.model_dir.expanduser().resolve()
    hashes = G.model_dir_hashes(model_dir)
    if a.expect_model_sha256 and hashes.get("model.safetensors") != a.expect_model_sha256.lower():
        raise PilotError("model.safetensors SHA-256 differs from --expect-model-sha256")
    out = a.out.expanduser().resolve()
    meta_path = out.with_name(out.name + ".meta.json")
    import torch
    import transformers
    device = G.pick_device(a.device)
    meta = {"schema_version": PILOT_GEN_SCHEMA_VERSION, "tag": a.tag, "model_dir": str(model_dir),
            "model_files_sha256": hashes, "dtype": a.dtype, "device": str(device),
            "eval_config_hash": cfg["config_hash"], "pilot_batch": summary["batch"],
            "spec_level": summary["spec_level"], "problems_sha256": problems_sha, "decoding": decoding,
            "seed_domain": G.SEED_DOMAIN, "sampler": G.SAMPLER,
            "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__}}
    meta["fingerprint"] = G.fingerprint(meta)
    if a.resume:
        if json.loads(meta_path.read_text(encoding="utf-8")) != meta:
            raise PilotError("--resume refused: model, data, decoding, device or versions changed")
    else:
        check_private_out(out)
        write_private(meta_path, (json.dumps(meta, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    tok, model = G.load_model(model_dir, a.dtype, device)
    stats = G.generate_completions(model, tok, problems, families={i: r["family_id"] for i, r in problems.items()},
                                   decoding=decoding, out=out, device=device, run_fingerprint=meta["fingerprint"],
                                   resume=a.resume, max_seconds=None if a.max_minutes is None else a.max_minutes * 60)
    print(json.dumps({"tag": a.tag, **stats}, indent=1))
    if not stats["complete"]:
        raise SystemExit(3)


def cmd_pilot_score(a: argparse.Namespace) -> None:
    """Docker scoring of pilot completions with the persisted ledger; prints aggregates only."""
    from eval.round4_design_a_dev import check_private_out, write_private
    from eval.sandbox import CompilePool
    cfg = _load_config()
    problems, problems_sha, summary = load_pilot_problems(a.pilot_dir)
    meta = json.loads(Path(str(a.completions) + ".meta.json").read_text(encoding="utf-8"))
    if (meta.get("schema_version") != PILOT_GEN_SCHEMA_VERSION or meta.get("problems_sha256") != problems_sha
            or meta.get("eval_config_hash") != cfg["config_hash"]
            or meta.get("decoding") != cfg["decoding"]["private_dev"]):
        raise PilotError("completions were not generated for this pilot under the tier config")
    from scripts.round4_dev_generate import completion_hash
    completions = B.read_jsonl(a.completions)
    if any(c.get("completion_sha256") != completion_hash(c, meta["fingerprint"]) for c in completions):
        raise PilotError("completion content or generation fingerprint mismatch")
    out_dir = a.out_dir.expanduser().resolve()
    for name in ("ledger.jsonl", "outcomes.jsonl", "pilot_report.json"):
        check_private_out(out_dir / name)
    image = cfg["compiler"]["docker_image"]
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode != 0:
        raise SystemExit(f"pinned Swift image {image} is not available locally; refusing to pull")
    ledger = JobLedger(out_dir / "ledger.jsonl")
    try:
        with CompilePool(workers=a.workers, image=image,
                         compile_timeout_s=int(cfg["compiler"]["compile_timeout_s"])) as pool:
            outcomes = score_completions_persisted(completions, problems, eval_config=cfg, split_name="pilot",
                                                   pool=pool, ledger=ledger)
    finally:
        ledger.close()
    write_private(out_dir / "outcomes.jsonl", B.jsonl_bytes(outcomes))
    report = pilot_report(outcomes, problems, eval_config=cfg, pilot_round=a.pilot_round,
                          spec_level=summary["spec_level"], problems_sha256=problems_sha,
                          model_sha256=meta["model_files_sha256"].get("model.safetensors", ""))
    write_private(out_dir / "pilot_report.json", (json.dumps(report, indent=1, sort_keys=True) + "\n").encode())
    print(json.dumps({k: report[k] for k in ("pilot_round", "spec_level", "draws", "passes", "pass_rate",
                                             "decision", "next_spec_level")}
                     | {"compile_rate": report["overall"]["compile_rate"],
                        "by_form_pass_at_1": {f: report["by_form"][f]["pass_at_1"] for f in FORMS}}, indent=1))


def cmd_dev_generate(a: argparse.Namespace) -> None:
    """A local model on the frozen dev_cal problems with the frozen private_dev decoding."""
    from eval.round4_design_a_dev import check_private_out, write_private
    from scripts import round4_dev_generate as G
    cfg = _load_config()
    decoding = G.decoding_policy(cfg)
    problems, digest, mhash = load_dev_cal_problems(a.runs, cfg)
    model_dir = a.model_dir.expanduser().resolve()
    hashes = G.model_dir_hashes(model_dir)
    if hashes.get("model.safetensors") != a.expect_model_sha256.lower():
        raise ReportBindingError("model.safetensors SHA-256 differs from --expect-model-sha256")
    out = a.out.expanduser().resolve()
    meta_path = out.with_name(out.name + ".meta.json")
    import torch
    import transformers
    device = G.pick_device(a.device)
    meta = {"schema_version": DEV_GEN_SCHEMA_VERSION, "split": "dev_cal", "tag": a.tag, "model_dir": str(model_dir),
            "model_files_sha256": hashes, "dtype": a.dtype, "device": str(device),
            "eval_config_hash": cfg["config_hash"], "manifest_hash": mhash, "problems_sha256": digest,
            "decoding": decoding, "seed_domain": G.SEED_DOMAIN, "sampler": G.SAMPLER,
            "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__}}
    meta["fingerprint"] = G.fingerprint(meta)
    if a.resume:
        if json.loads(meta_path.read_text(encoding="utf-8")) != meta:
            raise ReportBindingError("--resume refused: model, data, decoding, device or versions changed")
    else:
        check_private_out(out)
        write_private(meta_path, (json.dumps(meta, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    tok, model = G.load_model(model_dir, a.dtype, device)
    stats = G.generate_completions(model, tok, problems, families={i: r["family_id"] for i, r in problems.items()},
                                   decoding=decoding, out=out, device=device, run_fingerprint=meta["fingerprint"],
                                   resume=a.resume, max_seconds=None if a.max_minutes is None else a.max_minutes * 60)
    print(json.dumps({"tag": a.tag, **stats}, indent=1))
    if not stats["complete"]:
        raise SystemExit(3)


def cmd_dev_score(a: argparse.Namespace) -> None:
    """Docker scoring of dev_cal completions with the persisted ledger; aggregates only."""
    from eval.round4_design_a_dev import check_private_out, write_private
    from eval.sandbox import CompilePool
    from scripts.round4_dev_generate import completion_hash, fingerprint
    cfg = _load_config()
    problems, digest, mhash = load_dev_cal_problems(a.runs, cfg)
    meta = json.loads(Path(str(a.completions) + ".meta.json").read_text(encoding="utf-8"))
    if (meta.get("schema_version") != DEV_GEN_SCHEMA_VERSION or meta.get("split") != "dev_cal"
            or meta.get("problems_sha256") != digest or meta.get("manifest_hash") != mhash
            or meta.get("eval_config_hash") != cfg["config_hash"]
            or meta.get("decoding") != cfg["decoding"]["private_dev"]
            or meta.get("fingerprint") != fingerprint({k: v for k, v in meta.items() if k != "fingerprint"})):
        raise ReportBindingError("completions were not generated for dev_cal under the tier config and manifest")
    completions = B.read_jsonl(a.completions)
    if any(c.get("completion_sha256") != completion_hash(c, meta["fingerprint"]) for c in completions):
        raise ReportBindingError("completion content or generation fingerprint mismatch")
    out_dir = a.out_dir.expanduser().resolve()
    for name in ("ledger.jsonl", "outcomes.jsonl", "dev_report.json"):
        check_private_out(out_dir / name)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    image = cfg["compiler"]["docker_image"]
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode != 0:
        raise SystemExit(f"pinned Swift image {image} is not available locally; refusing to pull")
    ledger = JobLedger(out_dir / "ledger.jsonl")
    try:
        with CompilePool(workers=a.workers, image=image,
                         compile_timeout_s=int(cfg["compiler"]["compile_timeout_s"])) as pool:
            outcomes = score_completions_persisted(completions, problems, eval_config=cfg, split_name="dev_cal",
                                                   pool=pool, ledger=ledger)
    finally:
        ledger.close()
    write_private(out_dir / "outcomes.jsonl", B.jsonl_bytes(outcomes))
    report = dev_report(outcomes, problems, eval_config=cfg, manifest_hash=mhash, problems_sha256=digest,
                        tag=meta["tag"], model_sha256=meta["model_files_sha256"]["model.safetensors"])
    write_private(out_dir / "dev_report.json", (json.dumps(report, indent=1, sort_keys=True) + "\n").encode())
    print(json.dumps({"tag": report["tag"], "draws": report["draws"], "passes": report["passes"],
                      "pass_at_1": report["overall"]["pass_at_1"], "compile_rate": report["overall"]["compile_rate"],
                      "by_form_pass_at_1": {f: report["by_form"][f]["pass_at_1"] for f in FORMS}}, indent=1))


def cmd_dev_compare(a: argparse.Namespace) -> None:
    from eval.round4_design_a_dev import check_private_out, write_private
    loaded = []
    for d in (a.candidate, a.reference):
        loaded.append((B.read_jsonl(d / "outcomes.jsonl"), _read_json(d / "dev_report.json")))
    result = compare_dev_outcomes(loaded[0][0], loaded[1][0], loaded[0][1], loaded[1][1])
    out = check_private_out(a.out)
    write_private(out, (json.dumps(result, indent=1, sort_keys=True) + "\n").encode())
    print(json.dumps({k: result[k] for k in ("candidate", "reference", "candidate_pass_at_1", "reference_pass_at_1",
                                             "overall_pass_at_1_bootstrap", "by_form_delta_pp", "by_seed_delta_pp",
                                             "compile_rate_delta_pp", "default_rule")}, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scaffold", help="write the tier manifest scaffold and eval config (refuses to overwrite)")
    g = sub.add_parser("pilot-generate")
    g.add_argument("--model-dir", type=Path, required=True)
    g.add_argument("--pilot-dir", type=Path, nargs="+", required=True, help="pilot run and continuations, in order")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--tag", default="stock")
    g.add_argument("--expect-model-sha256")
    g.add_argument("--resume", action="store_true")
    g.add_argument("--device", default="auto")
    g.add_argument("--dtype", default="bf16", choices=("bf16", "fp32", "fp16"))
    g.add_argument("--max-minutes", type=float)
    s = sub.add_parser("pilot-score")
    s.add_argument("--pilot-dir", type=Path, nargs="+", required=True, help="pilot run and continuations, in order")
    s.add_argument("--completions", type=Path, required=True)
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--pilot-round", type=int, required=True, choices=range(1, MAX_PILOT_ROUNDS + 1))
    s.add_argument("--workers", type=int, default=4)
    dg = sub.add_parser("dev-generate")
    dg.add_argument("--model-dir", type=Path, required=True)
    dg.add_argument("--runs", type=Path, nargs="+", required=True, help="tier runs the manifest was frozen from")
    dg.add_argument("--out", type=Path, required=True)
    dg.add_argument("--tag", required=True)
    dg.add_argument("--expect-model-sha256", required=True)
    dg.add_argument("--resume", action="store_true")
    dg.add_argument("--device", default="auto")
    dg.add_argument("--dtype", default="bf16", choices=("bf16", "fp32", "fp16"))
    dg.add_argument("--max-minutes", type=float)
    ds = sub.add_parser("dev-score")
    ds.add_argument("--runs", type=Path, nargs="+", required=True)
    ds.add_argument("--completions", type=Path, required=True)
    ds.add_argument("--out-dir", type=Path, required=True)
    ds.add_argument("--workers", type=int, default=4)
    dc = sub.add_parser("dev-compare")
    dc.add_argument("--candidate", type=Path, required=True, help="dev-score output directory")
    dc.add_argument("--reference", type=Path, required=True, help="dev-score output directory")
    dc.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    {"scaffold": cmd_scaffold, "pilot-generate": cmd_pilot_generate, "pilot-score": cmd_pilot_score,
     "dev-generate": cmd_dev_generate, "dev-score": cmd_dev_score, "dev-compare": cmd_dev_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
