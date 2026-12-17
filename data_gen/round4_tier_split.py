"""Round 4 calibrated tier split rules: `dev_cal` / `sealed_cal` manifest scaffold, verification and assignment.

Modeled on the Design A splitter (`round4_split.py`, unchanged): deterministic whole-family assignment with exact
per-form quotas (largest remainder, `round4_tier_spec.tier_split_quotas`), salted SHA-256 order within each form and
dev/sealed alternation. Pilot batches are never eligible. `sealed_cal` carries a copy of the Design A sealed guard:
locked, at most one evaluation, only for a declared finalist after user approval.

The scaffold binds the rules hash; a later offline step populates and freezes families before any `dev_cal` use.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from data_gen.round4_split import (DEFAULT_PUBLIC_EVAL_FILES, DESIGN_A_PAIRED_FIELDS, DESIGN_A_REQUIRED_FLAGS,
                                   DESIGN_A_VIEWS, SplitManifestError, _deterministic_family_key,
                                   design_a_row_sha256, design_a_view_sha256)
from data_gen.round4_tier_spec import (FORM_SHARES, FORM_TRACK, FORMS, MIN_PER_SPLIT, SPLITS, TARGET_PER_SPLIT,
                                       TIER_VERSION, TierSpecError, form_quotas, tier_split_quotas)

REPO = Path(__file__).resolve().parents[1]
TIER_SCHEMA_VERSION = "round4.split_manifest.cal_tier.v1"
TIER_MANIFEST_PATH = "configs/round4_split_manifest_cal_tier.json"
TIER_ALGORITHM = "sha256_form_stratified_exact_quota_alternating_v1"
TIER_SALT = "swiftcoder-round4-cal-tier-v1"
DESIGN_A_CONFIG_PATH = "configs/round4_eval_config_design_a.json"
TIER_SOURCE = "deepseek_cal_tier"
TIER_FROZEN_MANIFEST_PATH = "data/synth/round4/cal_tier_private/split.json"  # git-ignored, 0600
TIER_SEALED_GUARD: dict[str, Any] = {
    "sealed_split": "sealed_cal",
    "sealed_eval_locked": True,
    "allow_sealed_scoring": False,
    "max_sealed_evaluations": 1,
    "requires_astra_finalist_lock": True,
}
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj).encode("utf-8")).hexdigest()


def tier_rules(base_config_hash: str) -> dict[str, Any]:
    """Every rule the scaffold binds. Changing one requires a new schema version and a new manifest."""
    return {
        "tier_version": TIER_VERSION,
        "algorithm": TIER_ALGORITHM,
        "salt": TIER_SALT,
        "splits": list(SPLITS),
        "forms": {f: {"share_per_10": FORM_SHARES[f], "track": FORM_TRACK[f]} for f in FORMS},
        "size": {"target_per_split": TARGET_PER_SPLIT, "minimum_per_split": MIN_PER_SPLIT},
        "eligibility": {
            "source": TIER_SOURCE,
            "generator_version": TIER_VERSION,
            "require_explicit_member_flags": dict(DESIGN_A_REQUIRED_FLAGS, holdout_eligible=True),
            "require_paired_views": list(DESIGN_A_VIEWS),
            "require_paired_view_agreement": list(DESIGN_A_PAIRED_FIELDS) + ["form", "batch"],
            "exclude_batch_prefix": "pilot_",
            "one_member_per_family": True,
        },
        "sealed_guard": dict(TIER_SEALED_GUARD),
        "eval_config_base": {"path": DESIGN_A_CONFIG_PATH, "config_hash": base_config_hash},
    }


def compute_tier_manifest_hash(manifest: dict[str, Any]) -> str:
    return _sha({k: v for k, v in manifest.items() if k != "manifest_hash"})


def _design_a_config_hash(repo: Path = REPO) -> str:
    from eval.round4_eval_v2 import verify_eval_config_design_a
    cfg = json.loads((repo / DESIGN_A_CONFIG_PATH).read_text(encoding="utf-8"))
    verify_eval_config_design_a(cfg, require_sealed_locked=True, repo=repo)
    return cfg["config_hash"]


def create_tier_scaffold(repo: Path = REPO) -> dict[str, Any]:
    rules = tier_rules(_design_a_config_hash(repo))
    m = {
        "schema_version": TIER_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "scaffold",
        "rules": rules,
        "rules_hash": _sha(rules),
        "families_frozen": False,
        "families": {},
        "population_report": None,
    }
    m["manifest_hash"] = compute_tier_manifest_hash(m)
    return m


def verify_tier_manifest(m: dict[str, Any], *, populated: bool | None = None, expected_rules_hash: str | None = None,
                         verify_base_config: bool = True, repo: Path = REPO) -> None:
    """Fail closed on any difference from the rules implemented here, a hash mismatch or an unlocked sealed guard."""
    if m.get("schema_version") != TIER_SCHEMA_VERSION:
        raise SplitManifestError(f"unsupported tier manifest schema {m.get('schema_version')!r}")
    rules = m.get("rules") or {}
    base = (rules.get("eval_config_base") or {}).get("config_hash", "")
    if rules != tier_rules(base):
        raise SplitManifestError("tier rules differ from the rules implemented in code")
    if verify_base_config and base != _design_a_config_hash(repo):
        raise SplitManifestError("tier rules are not bound to the on-disk Design A eval config")
    if m.get("rules_hash") != _sha(rules):
        raise SplitManifestError("tier rules hash mismatch")
    if expected_rules_hash is not None and m["rules_hash"] != expected_rules_hash:
        raise SplitManifestError("tier rules hash differs from the scoring config binding")
    if m.get("manifest_hash") != compute_tier_manifest_hash(m):
        raise SplitManifestError("tier manifest hash mismatch")
    guard = rules["sealed_guard"]
    if not guard["sealed_eval_locked"] or guard["allow_sealed_scoring"]:
        raise SplitManifestError("sealed_cal must stay locked")
    frozen = m.get("families_frozen") is True
    if populated is not None and populated != frozen:
        raise SplitManifestError(f"expected a {'populated' if populated else 'scaffold'} tier manifest")
    if not frozen:
        if m.get("families") or m.get("population_report") is not None or m.get("status") != "scaffold":
            raise SplitManifestError("an unfrozen tier manifest must be an empty scaffold")
        return
    _verify_families(m["families"])


def _verify_families(families: dict[str, Any]) -> None:
    counts: dict[str, Counter] = {s: Counter() for s in SPLITS}
    for fid, meta in families.items():
        form = meta.get("form")
        if meta.get("split") not in SPLITS or form not in FORMS or meta.get("track") != FORM_TRACK.get(form):
            raise SplitManifestError(f"family {fid}: invalid split, form or track")
        if str(meta.get("batch", "")).startswith("pilot_"):
            raise SplitManifestError(f"family {fid}: pilot batches never enter the tier")
        reps = meta.get("representative_sha256") or {}
        if sorted(reps) != sorted(DESIGN_A_VIEWS) or not all(_SHA_RE.match(str(v)) for v in reps.values()):
            raise SplitManifestError(f"family {fid}: representative hashes must cover {DESIGN_A_VIEWS}")
        counts[meta["split"]][form] += 1
    n = sum(counts[SPLITS[0]].values())
    if not (MIN_PER_SPLIT <= n <= TARGET_PER_SPLIT):
        raise SplitManifestError(f"{n} families per split is outside {MIN_PER_SPLIT}..{TARGET_PER_SPLIT}")
    for s in SPLITS:
        if dict(counts[s]) != {f: q for f, q in form_quotas(n).items() if q}:
            raise SplitManifestError(f"{s} form counts {dict(counts[s])} != {form_quotas(n)}")


def assign_tier_splits(families: dict[str, dict[str, Any]], *, salt: str = TIER_SALT,
                       target: int = TARGET_PER_SPLIT, minimum: int = MIN_PER_SPLIT) -> tuple[dict[str, str], dict]:
    """family_id -> split for the largest feasible size; surplus families stay unassigned.

    Within each form, families are ordered by SHA-256(salt:form:family_id); the first 2·q alternate dev_cal,
    sealed_cal. A shortage below `minimum` per split raises before anything is assigned."""
    for fid, meta in families.items():
        if meta.get("form") not in FORMS:
            raise SplitManifestError(f"family {fid}: unknown form {meta.get('form')!r}")
        if str(meta.get("batch", "")).startswith("pilot_"):
            raise SplitManifestError(f"family {fid}: pilot batches never enter the tier")
    available = Counter(meta["form"] for meta in families.values())
    try:
        quotas = tier_split_quotas(dict(available), target, minimum)
    except TierSpecError as e:
        raise SplitManifestError(str(e)) from e
    q = quotas[SPLITS[0]]
    out: dict[str, str] = {}
    for form in FORMS:
        ordered = sorted((fid for fid, meta in families.items() if meta["form"] == form),
                         key=lambda fid: _deterministic_family_key(salt, fid, phase=form))
        for k, fid in enumerate(ordered[:2 * q[form]]):
            out[fid] = SPLITS[k % 2]
    stats = {"per_split": sum(q.values()), "quotas": copy.deepcopy(quotas), "available": dict(available),
             "surplus": {f: available[f] - 2 * q[f] for f in FORMS}}
    return out, stats


# ---------------------------------------------------------------------------------------------- populate and freeze

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_tier_runs(run_dirs: list[Path]) -> tuple[list[dict], list[dict], list[dict[str, Any]]]:
    """(sft rows, rl rows, run records) for live non-pilot tier runs in slot order: a run and its continuations.

    Each run's rows must equal its summary's retained IDs in both views; the runs must share one batch label and
    cover ordered, non-overlapping slot ranges."""
    dirs = [Path(d) for d in run_dirs]
    if not dirs or len({d.resolve() for d in dirs}) != len(dirs):
        raise SplitManifestError("give each tier run directory once")
    sft_all: list[dict] = []
    rl_all: list[dict] = []
    runs: list[dict[str, Any]] = []
    for d in dirs:
        summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        batch = str(summary.get("batch", ""))
        if summary.get("dry_run") or summary.get("version") != TIER_VERSION:
            raise SplitManifestError(f"{d.name}: not a live tier generator run")
        if batch.startswith("pilot_") or not batch:
            raise SplitManifestError(f"{d.name}: pilot batches never enter the tier")
        if type(summary.get("start_index")) is not int or type(summary.get("attempts")) is not int:
            raise SplitManifestError(f"{d.name}: summary lacks start_index or attempts")
        sft, rl = _read_jsonl(d / "sft.jsonl"), _read_jsonl(d / "rl.jsonl")
        ids = summary.get("retained_ids")
        if [r.get("id") for r in sft] != ids or [r.get("id") for r in rl] != ids:
            raise SplitManifestError(f"{d.name}: rows do not match the retained IDs")
        runs.append({"dir": d.name, "batch": batch, "start_index": summary["start_index"],
                     "attempts": summary["attempts"], "retained": len(ids),
                     "sft_sha256": hashlib.sha256((d / "sft.jsonl").read_bytes()).hexdigest(),
                     "rl_sha256": hashlib.sha256((d / "rl.jsonl").read_bytes()).hexdigest()})
        sft_all += sft
        rl_all += rl
    if len({r["batch"] for r in runs}) != 1:
        raise SplitManifestError("tier runs must share one batch label")
    for a, b in zip(runs, runs[1:]):
        if a["start_index"] + a["attempts"] > b["start_index"]:
            raise SplitManifestError("tier runs overlap in slots or are out of order")
    return sft_all, rl_all, runs


def _pair_tier_views(sft: list[dict], rl: list[dict], eligibility: dict[str, Any]) -> dict[str, dict[str, dict]]:
    """id -> {"sft", "rl"}: both views once each, agreeing on every paired field, eligible under the rules."""
    out: dict[str, dict[str, dict]] = {}
    problems: list[str] = []
    for view, rows in zip(DESIGN_A_VIEWS, (sft, rl)):
        for r in rows:
            rid = str(r.get("id") or "")
            if not rid or view in out.setdefault(rid, {}):
                problems.append(f"{view}: missing or duplicate id {rid!r}")
            else:
                out[rid][view] = r
    families: Counter = Counter()
    for rid, views in out.items():
        if sorted(views) != sorted(DESIGN_A_VIEWS):
            problems.append(f"{rid}: missing a view")
            continue
        for k in eligibility["require_paired_view_agreement"]:
            if views["sft"].get(k) != views["rl"].get(k):
                problems.append(f"{rid}: views disagree on {k!r}")
        for view, r in views.items():
            for flag, want in eligibility["require_explicit_member_flags"].items():
                if r.get(flag) is not want:
                    problems.append(f"{rid} {view}: {flag} is not {want}")
            if r.get("source") != eligibility["source"] or r.get("generator_version") != eligibility[
                    "generator_version"]:
                problems.append(f"{rid} {view}: source or generator version outside the rules")
            if str(r.get("batch", "")).startswith(eligibility["exclude_batch_prefix"]):
                problems.append(f"{rid} {view}: pilot batch")
            if r.get("form") not in FORMS or r.get("track") != FORM_TRACK.get(r.get("form")):
                problems.append(f"{rid} {view}: invalid form or track")
        families[views["rl"].get("family_id")] += 1
    if eligibility.get("one_member_per_family"):
        problems += [f"family {f}: {n} members" for f, n in families.items() if n != 1 or not f]
    if problems:
        raise SplitManifestError(f"tier views refused ({len(problems)}): " + "; ".join(problems[:20]))
    return out


def _default_held_out():
    from data_gen.dedup import HeldOutDedup
    files = DEFAULT_PUBLIC_EVAL_FILES
    return HeldOutDedup(swifteval_path=files["swifteval"], humaneval_path=files["humaneval_swift"],
                        baseline_prompts_path=files["baseline_prompts"], require_files=True).check


def populate_tier_manifest(scaffold: dict[str, Any], sft: list[dict], rl: list[dict], *, runs: list[dict],
                           held_out=None) -> dict[str, Any]:
    """Pair and check both views, re-run the held-out screen (any hit refuses), assign, record hashes and freeze."""
    verify_tier_manifest(scaffold, populated=False)
    rules = scaffold["rules"]
    views = _pair_tier_views(sft, rl, rules["eligibility"])
    check = held_out or _default_held_out()
    hits: list[str] = []
    for rid in sorted(views):
        for view in DESIGN_A_VIEWS:
            r = views[rid][view]
            is_pub, why = check(prompt=str(r.get("user") or ""), response=str(r.get("assistant") or ""),
                                context=str(r.get("context") or ""), tests=str(r.get("tests") or ""),
                                entrypoint=str(r.get("entrypoint") or ""))
            if is_pub:
                hits.append(f"{rid} {view}: {why}")
    if hits:
        raise SplitManifestError(f"held-out recheck refused {len(hits)} views: " + "; ".join(hits[:10]))
    fams = {views[rid]["rl"]["family_id"]: {"form": views[rid]["rl"]["form"], "batch": views[rid]["rl"]["batch"],
                                            "member_id": rid} for rid in views}
    assignment, stats = assign_tier_splits(fams, salt=rules["salt"], target=rules["size"]["target_per_split"],
                                           minimum=rules["size"]["minimum_per_split"])
    now = datetime.now(timezone.utc).isoformat()
    families = {}
    for fid in sorted(assignment):
        rid = fams[fid]["member_id"]
        form = fams[fid]["form"]
        families[fid] = {"split": assignment[fid], "form": form, "track": FORM_TRACK[form],
                         "batch": fams[fid]["batch"], "member_id": rid,
                         "representative_sha256": {v: design_a_row_sha256(views[rid][v]) for v in DESIGN_A_VIEWS}}
    frozen = copy.deepcopy(scaffold)
    frozen.update(status="populated_frozen", families_frozen=True, families_frozen_utc=now, families=families)
    frozen["population_report"] = {
        "runs": runs,
        "input_ids": len(views),
        "held_out_rechecked_views": len(views) * len(DESIGN_A_VIEWS),
        "available_by_form": stats["available"],
        "quotas": stats["quotas"],
        "assigned": len(assignment),
        "unassigned": len(views) - len(assignment),
        "surplus_by_form": stats["surplus"],
        "split_form_counts": {s: dict(Counter(m["form"] for m in families.values() if m["split"] == s))
                              for s in SPLITS},
        "clean_view_sha256": {v: design_a_view_sha256([views[r][v] for r in views]) for v in DESIGN_A_VIEWS},
    }
    frozen["manifest_hash"] = compute_tier_manifest_hash(frozen)
    verify_tier_manifest(frozen, populated=True, expected_rules_hash=scaffold["rules_hash"])
    return frozen


def main(argv: list[str] | None = None) -> None:
    """freeze: assign the tier runs and write the frozen manifest privately (refuses to overwrite)."""
    import argparse
    import os
    import subprocess
    ap = argparse.ArgumentParser(description="Freeze the calibrated tier split (offline)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--runs", type=Path, nargs="+", required=True, help="tier run and continuations, in slot order")
    f.add_argument("--out", type=Path, default=REPO / TIER_FROZEN_MANIFEST_PATH)
    a = ap.parse_args(argv)
    out = a.out.expanduser().resolve()
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    if subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", str(out)], capture_output=True).returncode:
        raise SystemExit(f"{out} is not git-ignored; the frozen tier manifest must stay private")
    scaffold = json.loads((REPO / TIER_MANIFEST_PATH).read_text(encoding="utf-8"))
    sft, rl, runs = load_tier_runs(a.runs)
    frozen = populate_tier_manifest(scaffold, sft, rl, runs=runs)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(frozen, indent=1, sort_keys=True) + "\n")
    rep = frozen["population_report"]
    print(json.dumps({"out": str(out.relative_to(REPO)), "rules_hash": frozen["rules_hash"],
                      "manifest_hash": frozen["manifest_hash"], "assigned": rep["assigned"],
                      "unassigned": rep["unassigned"], "split_form_counts": rep["split_form_counts"],
                      "held_out_rechecked_views": rep["held_out_rechecked_views"],
                      "clean_view_sha256": rep["clean_view_sha256"]}, indent=1))


if __name__ == "__main__":
    main()
