"""Offline verifier for Round 4 §2 final numeric adjudication and 106-member context audit.

Strictly $0 offline and read-only: never calls any API, never modifies historical
snapshots, queues, flags, ledger, stop records, or frozen split/eval rules, and
never materializes a training or split dataset.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

from data_gen.dedup import file_sha256
from data_gen.round4_batch5 import fingerprint, prior_flags, read
from data_gen.round4_batch6 import BASE, REVIEW as BATCH6_REVIEW, inspect as inspect_batch6
from data_gen.round4_batch6_prep import _batch5_blocked_flags, validate_audit_decisions, verify_frozen_rules
from data_gen.round4_checkpoint6_review import (
    filter_blocked_records,
    validate_batch23_dispositions,
    validate_checkpoint6_decisions,
    verify_batch23_queues,
    verify_checkpoint6_snapshot,
)
from data_gen.round4_lineage import _read_jsonl, reconcile_continuation
from data_gen.round4_numeric_audit import (
    AUDIT_DIR as NUMERIC_AUDIT_DIR,
    DECISION_FILE as BATCH23_DECISION_FILE,
    extract_target_95,
    validate_batch23_final_decision,
    validate_numeric_audit,
)
from data_gen.round4_quality import check_pairs, review_families
from data_gen.round4_split import cluster_candidate_families
from eval.sandbox import DEFAULT_IMAGE

REPO = Path(__file__).resolve().parents[1]
NUMERIC_DECISION_FILE = REPO / "results/round4_s2_numeric_decision.json"
CONTEXT_AUDIT_DIR = BASE / "checkpoint6_context_audit"

NUMERIC_AUDIT_MANIFEST_SHA256 = "a0b998047973965b5b7d828d81607be08b91cc1c6d71dafd62c235c46a236c62"
NUMERIC_DECISION_FILE_SHA256 = "df2a8aae1434cb697f474c33eaa730533ca075a351c2e06a0b76dda42a6dc94f"
CONTEXT_AUDIT_MANIFEST_SHA256 = "220189c324c0e93c36b3d0f8daed0a2e8c25dfa6ca939d40e5d6c48be3e7eeee"
REQUIRED_CONTEXT_MANIFEST_FILES = frozenset({
    "screen_106.jsonl",
    "probe_evidence.json",
    "context_audit_decisions.jsonl",
})

TARGET_106_MEMBERS_SHA256 = "edafe3c6a648be1d67579305e0568fdca1603b7405e912d4194ec2469d56bcd3"
TARGET_104_FAMILIES_SHA256 = "ec7000b282bcd10a14fd7412b53bb0459002e78b04cdc69bae8f1014ec59d705"

NUMERIC_OVERRIDES_EXPECTED = ("r4_q2_000175", "r4_q2_000201", "r4_q2_000748")
CONTEXT_CONTROLS = frozenset({"r4_q2_000474", "r4_q2_000871"})
VALID_SCREEN_STATUSES = frozenset({"flagged", "control", "screened_out"})
VALID_AUDIT_DECISIONS = frozenset({"exclude", "quarantine"})
VALID_EVIDENCE_MODES = frozenset({"dynamic_probe", "static_contract"})
INFRA_ERROR_STATUSES = frozenset({"error", "timeout", "killed", "output_truncated", "compile_error"})


def _id_list_sha256(ids: list[str]) -> str:
    unique_sorted = sorted(set(ids))
    return hashlib.sha256(("\n".join(unique_sorted) + "\n").encode("utf-8")).hexdigest()


def _validate_run_pair(runs: Any, label: str, rid: str, *, require_ok: bool = False) -> tuple[str, int, str]:
    """Fail-closed validation of a 2x isolated Docker run pair."""
    if not isinstance(runs, list) or len(runs) != 2:
        raise ValueError(f"Expected 2 runs for {label} on {rid}")
    for idx, r in enumerate(runs):
        if not isinstance(r, dict):
            raise ValueError(f"Malformed run record {idx} in {label} for {rid}")
        if r.get("compile_ok") is not True:
            raise ValueError(f"Compile/infrastructure failure in {label}[{idx}] for {rid}")
        st = r.get("run_status")
        if st in INFRA_ERROR_STATUSES or st not in ("ok", "nonzero"):
            raise ValueError(f"Infrastructure error status {st!r} in {label}[{idx}] for {rid}")
        if require_ok and (st != "ok" or r.get("exit_code") != 0):
            raise ValueError(f"{label}[{idx}] did not pass cleanly for {rid}: {st}/{r.get('exit_code')}")
    sig0 = (runs[0]["run_status"], runs[0]["exit_code"], runs[0].get("stdout", ""))
    sig1 = (runs[1]["run_status"], runs[1]["exit_code"], runs[1].get("stdout", ""))
    if sig0 != sig1:
        raise ValueError(f"Replay disagreement in {label} for {rid}: {sig0} vs {sig1}")
    return sig0


def validate_numeric_final_decision(
    sft_rows: list[dict[str, Any]],
    orig_numeric_decisions: list[dict[str, Any]],
    decision_path: Path = NUMERIC_DECISION_FILE,
    base: Path = BASE,
) -> list[dict[str, str]]:
    """Validate Astra's final 25-case numeric decision JSON (19 exclude / 6 quarantine)."""
    num_sha_path = base / "checkpoint6_numeric_audit/sha256.json"
    if file_sha256(num_sha_path) != NUMERIC_AUDIT_MANIFEST_SHA256:
        raise ValueError("checkpoint6_numeric_audit/sha256.json digest mismatch")
    if file_sha256(decision_path) != NUMERIC_DECISION_FILE_SHA256:
        raise ValueError("round4_s2_numeric_decision.json digest mismatch")

    dec_data = read(decision_path)
    if dec_data.get("numeric_audit_manifest_sha256") != NUMERIC_AUDIT_MANIFEST_SHA256:
        raise ValueError("Numeric decision file numeric_audit_manifest_sha256 mismatch")
    if dec_data.get("numeric_audit_decisions_sha256") != file_sha256(
        base / "checkpoint6_numeric_audit/numeric_audit_decisions.jsonl"
    ):
        raise ValueError("Numeric decision file numeric_audit_decisions_sha256 mismatch")

    sft_by_id = {r["id"]: r for r in sft_rows}
    orig_by_id = {r["id"]: r for r in orig_numeric_decisions}
    if len(orig_by_id) != 25:
        raise ValueError(f"Expected 25 original numeric audit decisions, got {len(orig_by_id)}")

    overrides = dec_data.get("overrides", [])
    if len(overrides) != 3:
        raise ValueError(f"Expected 3 numeric overrides, got {len(overrides)}")
    ov_by_id = {}
    for ov in overrides:
        rid = ov.get("id")
        if rid not in NUMERIC_OVERRIDES_EXPECTED or rid in ov_by_id:
            raise ValueError(f"Unexpected or duplicate numeric override ID: {rid!r}")
        if (
            ov.get("proposed") != "quarantine"
            or ov.get("decision") != "exclude"
            or ov.get("family_id") != sft_by_id[rid]["family_id"]
            or ov.get("source_sha256") != fingerprint(sft_by_id[rid])
            or orig_by_id[rid]["decision"] != "quarantine"
        ):
            raise ValueError(f"Numeric override validation failed for {rid}")
        ov_by_id[rid] = ov
    if tuple(sorted(ov_by_id)) != NUMERIC_OVERRIDES_EXPECTED:
        raise ValueError("Numeric override ID set mismatch")

    decs = dec_data.get("decisions", {})
    excl = set(decs.get("exclude", []))
    quar = set(decs.get("quarantine", []))
    if excl & quar:
        raise ValueError("Overlapping IDs in final numeric decision sets")
    if len(excl) != 19 or len(quar) != 6:
        raise ValueError(f"Expected 19/6 numeric decisions, got {len(excl)}/{len(quar)}")
    if sorted(excl | quar) != sorted(orig_by_id):
        raise ValueError("Final numeric decision IDs do not match original 25 flagged IDs")

    for rid in sorted(orig_by_id):
        expected = ov_by_id[rid]["decision"] if rid in ov_by_id else orig_by_id[rid]["decision"]
        actual = "exclude" if rid in excl else "quarantine"
        if actual != expected:
            raise ValueError(f"Unexplained numeric decision mismatch for {rid}: {actual} vs {expected}")

    return [
        {"id": rid, "family_id": sft_by_id[rid]["family_id"], "decision": "exclude"}
        for rid in sorted(excl)
    ] + [
        {"id": rid, "family_id": sft_by_id[rid]["family_id"], "decision": "quarantine"}
        for rid in sorted(quar)
    ]


def extract_target_106_context(
    sft_rows: list[dict[str, Any]],
    prior_through_numeric_flags: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the exact 106 members and 104 eligible context families in the final conservative view."""
    families = cluster_candidate_families(sft_rows, strict_lineage=True)
    kept, _ = review_families(families, prior_through_numeric_flags)
    target_fams: list[dict[str, Any]] = []
    target_members: list[dict[str, Any]] = []
    for fam in kept:
        if fam["track"] == "context_unit" and fam["eligible_for_holdout"]:
            target_fams.append(fam)
            target_members.extend(fam["members"])

    m_sha = _id_list_sha256([m["id"] for m in target_members])
    f_sha = _id_list_sha256([f["family_id"] for f in target_fams])
    if len(target_members) != 106 or m_sha != TARGET_106_MEMBERS_SHA256:
        raise ValueError(f"Target 106 context member list mismatch: n={len(target_members)} sha={m_sha}")
    if len(target_fams) != 104 or f_sha != TARGET_104_FAMILIES_SHA256:
        raise ValueError(f"Target 104 context family list mismatch: n={len(target_fams)} sha={f_sha}")
    return target_members, target_fams


def validate_context_audit(
    target_members: list[dict[str, Any]],
    screen_rows: list[dict[str, Any]],
    probe_evidence: dict[str, Any],
    decisions: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Fail-closed validation of screen_106, probe_evidence, and context_audit_decisions."""
    by_id = {m["id"]: m for m in target_members}
    if len(by_id) != 106:
        raise ValueError(f"Expected 106 unique target context members, got {len(by_id)}")

    # 1. Validate screen_106
    seen_screen: set[str] = set()
    flagged_ids: set[str] = set()
    control_ids: set[str] = set()
    for rec in screen_rows:
        rid = rec.get("id")
        if not rid or rid in seen_screen:
            raise ValueError(f"Missing or duplicate screen ID: {rid!r}")
        if rid not in by_id:
            raise ValueError(f"Unexpected screen ID outside target 106: {rid!r}")
        seen_screen.add(rid)
        row = by_id[rid]
        if rec.get("family_id") != row["family_id"]:
            raise ValueError(f"Screen family_id mismatch for {rid}")
        if rec.get("source_sha256") != fingerprint(row):
            raise ValueError(f"Stale screen source_sha256 for {rid}")
        st = rec.get("screen_status")
        if st not in VALID_SCREEN_STATUSES:
            raise ValueError(f"Invalid screen_status {st!r} for {rid}")
        if not isinstance(rec.get("reason"), str) or not rec["reason"].strip():
            raise ValueError(f"Missing screen reason for {rid}")
        if st == "flagged":
            flagged_ids.add(rid)
        elif st == "control":
            control_ids.add(rid)

    if seen_screen != set(by_id):
        raise ValueError(f"Missing screen records: {sorted(set(by_id) - seen_screen)}")
    if control_ids != set(CONTEXT_CONTROLS):
        raise ValueError(f"Control set mismatch: {sorted(control_ids)}")

    # 2. Validate probe_evidence
    if probe_evidence.get("docker_image") != DEFAULT_IMAGE:
        raise ValueError(f"Unexpected Docker image in probe evidence: {probe_evidence.get('docker_image')!r}")
    if probe_evidence.get("swift_flags") != ["-swift-version", "5", "-Onone"]:
        raise ValueError(f"Unexpected Swift flags in probe evidence: {probe_evidence.get('swift_flags')!r}")
    iso = probe_evidence.get("sandbox_isolation", {})
    if iso.get("network") != "none" or iso.get("read_only_root") is not True or iso.get("runs_per_check") != 2:
        raise ValueError(f"Sandbox isolation contract violated in probe evidence: {iso}")

    probes = probe_evidence.get("probes", {})
    expected_probed = flagged_ids | set(CONTEXT_CONTROLS)
    if set(probes) != expected_probed:
        raise ValueError("Probe evidence IDs do not match flagged + controls")

    dynamic_count = 0
    static_count = 0
    value_check_count = 0
    secondary_count = 0
    for rid, prec in probes.items():
        row = by_id[rid]
        if prec.get("family_id") != row["family_id"] or prec.get("source_sha256") != fingerprint(row):
            raise ValueError(f"Stale or mismatched probe digest for {rid}")
        mode = prec.get("evidence_mode")
        if mode not in VALID_EVIDENCE_MODES:
            raise ValueError(f"Invalid evidence_mode {mode!r} for {rid}")
        _validate_run_pair(prec.get("original_runs"), "original_runs", rid, require_ok=True)
        if mode == "dynamic_probe":
            dynamic_count += 1
            status, code, _ = _validate_run_pair(prec.get("probe_runs"), "probe_runs", rid)
            if rid in CONTEXT_CONTROLS:
                if status != "ok" or code != 0:
                    raise ValueError(f"Control {rid} failed diagnostic probe")
            else:
                if status == "ok" and code == 0:
                    raise ValueError(f"Flagged dynamic member {rid} unexpectedly passed primary probe")
        else:
            static_count += 1
            if rid in CONTEXT_CONTROLS:
                raise ValueError(f"Control {rid} must use dynamic_probe evidence_mode")
        if "observed_value_runs" in prec:
            value_check_count += 1
            _validate_run_pair(prec.get("observed_value_runs"), "observed_value_runs", rid)
        if "secondary_probe_runs" in prec:
            secondary_count += 1
            _validate_run_pair(prec.get("secondary_probe_runs"), "secondary_probe_runs", rid)

    # 3. Validate separate decisions
    seen_dec: dict[str, str] = {}
    family_dec: dict[str, str] = {}
    audit_flags: list[dict[str, str]] = []
    for rec in decisions:
        rid = rec.get("id")
        if not rid:
            raise ValueError("Context decision record missing ID")
        if rid in seen_dec:
            raise ValueError(f"Duplicate or conflicting context audit decision for {rid}")
        if rid not in flagged_ids:
            raise ValueError(f"Context decision ID {rid!r} is not in flagged set")
        row = by_id[rid]
        if rec.get("family_id") != row["family_id"]:
            raise ValueError(f"Context decision family_id mismatch for {rid}")
        if rec.get("source_sha256") != fingerprint(row):
            raise ValueError(f"Stale context decision source_sha256 for {rid}")
        dec = rec.get("decision")
        if dec not in VALID_AUDIT_DECISIONS:
            raise ValueError(f"Invalid context audit decision {dec!r} for {rid}")
        if not isinstance(rec.get("rationale"), str) or not rec["rationale"].strip():
            raise ValueError(f"Missing rationale for {rid}")
        fid = row["family_id"]
        if fid in family_dec and family_dec[fid] != dec:
            raise ValueError(f"Conflicting family decisions for {fid}: {family_dec[fid]} vs {dec}")
        family_dec[fid] = dec
        seen_dec[rid] = dec
        audit_flags.append({"id": rid, "family_id": fid, "decision": dec})

    if set(seen_dec) != flagged_ids:
        missing = sorted(flagged_ids - set(seen_dec))
        raise ValueError(f"Missing context audit decisions for flagged IDs: {missing}")

    fam_by_dec = Counter(family_dec.values())
    stats = {
        "screened_total": len(seen_screen),
        "flagged": len(flagged_ids),
        "controls": len(control_ids),
        "screened_out": len(seen_screen) - len(flagged_ids) - len(control_ids),
        "dynamic_probes": dynamic_count,
        "static_contracts": static_count,
        "observed_value_checks": value_check_count,
        "secondary_probes": secondary_count,
        "decisions_by_member": dict(Counter(seen_dec.values())),
        "decisions_by_family": dict(fam_by_dec),
        "distinct_blocked_families": len(family_dec),
    }
    return audit_flags, stats


def validate_context_manifest(audit_dir: Path = CONTEXT_AUDIT_DIR) -> dict[str, str]:
    """Verify pinned context audit manifest digest and all required entries."""
    sha_path = audit_dir / "sha256.json"
    if not sha_path.exists():
        raise ValueError("Missing checkpoint6_context_audit/sha256.json")
    if file_sha256(sha_path) != CONTEXT_AUDIT_MANIFEST_SHA256:
        raise ValueError("checkpoint6_context_audit/sha256.json digest mismatch")
    checksums = read(sha_path)
    if set(checksums) != REQUIRED_CONTEXT_MANIFEST_FILES:
        raise ValueError(f"Context manifest entry set mismatch: {sorted(checksums)}")
    for name, expected in checksums.items():
        fp = audit_dir / name
        if not fp.exists() or file_sha256(fp) != expected:
            raise ValueError(f"checkpoint6_context_audit file checksum mismatch: {name}")
    return checksums


def apply_context_audit(
    sft_rows: list[dict[str, Any]],
    rl_rows: list[dict[str, Any]],
    repair_rows: list[dict[str, Any]],
    prior_and_b23_flags: list[dict[str, Any]],
    numeric_final_flags: list[dict[str, str]],
    context_audit_flags: list[dict[str, str]],
    retained_training_only: list[dict[str, Any]],
) -> dict[str, Any]:
    """Replay numeric-final and context-audit recounts in memory."""
    families = cluster_candidate_families(sft_rows, strict_lineage=True)

    num_excl_only = [f for f in numeric_final_flags if f["decision"] == "exclude"]
    _, s_num_excl = review_families(families, prior_and_b23_flags + num_excl_only)
    _, s_num_cons = review_families(families, prior_and_b23_flags + numeric_final_flags)

    base_before_ctx = prior_and_b23_flags + numeric_final_flags
    ctx_excl_only = [f for f in context_audit_flags if f["decision"] == "exclude"]
    kept_ctx_excl, s_ctx_excl = review_families(families, base_before_ctx + ctx_excl_only)
    kept_ctx_cons, s_ctx_cons = review_families(families, base_before_ctx + context_audit_flags)

    for kept_view in (kept_ctx_excl, kept_ctx_cons):
        kept_by_id = {m["id"]: fam for fam in kept_view for m in fam["members"]}
        for ret in retained_training_only:
            fam = kept_by_id.get(ret["id"])
            if fam is None or fam["eligible_for_holdout"]:
                raise ValueError(f"Retained training-only case {ret['id']} missing or promoted")
        for cid in CONTEXT_CONTROLS:
            fam = kept_by_id.get(cid)
            if fam is None or not fam["eligible_for_holdout"]:
                raise ValueError(f"Context control {cid} unexpectedly dropped from eligible holdout pool")

    kept_cons_fids = {f["family_id"] for f in kept_ctx_cons}
    blocked_cons_fids = {f["family_id"] for f in families} - kept_cons_fids
    filtered_cons = filter_blocked_records(sft_rows, rl_rows, repair_rows, blocked_cons_fids)
    if len(filtered_cons["sft"]) != s_ctx_cons["rows"] or len(filtered_cons["rl"]) != s_ctx_cons["rows"]:
        raise ValueError("Filtered conservative SFT/RL row count mismatch")
    if any(r["family_id"] in blocked_cons_fids for k in ("sft", "rl", "repairs") for r in filtered_cons[k]):
        raise ValueError("Blocked family leaked into conservative filtered records")

    if s_ctx_excl["track_minimum_met"] or s_ctx_cons["track_minimum_met"]:
        raise ValueError("track_minimum_met must be False when either track eligible < 100")

    return {
        "numeric_final_exclusions_only": s_num_excl,
        "numeric_final_conservative": s_num_cons,
        "context_exclusions_only": s_ctx_excl,
        "context_conservative": s_ctx_cons,
        "filtered_conservative_counts": {k: len(v) for k, v in filtered_cons.items()},
        "blocked_conservative_family_count": len(blocked_cons_fids),
        "blocked_conservative_family_ids": sorted(blocked_cons_fids),
    }


def verify_all(
    base: Path = BASE,
    batch23_decision_path: Path = BATCH23_DECISION_FILE,
    numeric_decision_path: Path = NUMERIC_DECISION_FILE,
) -> dict[str, Any]:
    """End-to-end $0 offline verification of final numeric adjudication and 106-member context audit."""
    snap6_info = verify_checkpoint6_snapshot(base)
    rules_info = verify_frozen_rules()
    report6, awaiting6, next_wave6, _ = inspect_batch6(base, check_overlaps=True)
    if awaiting6 or next_wave6 or report6["stop_reason"] != "track_targets_met":
        raise ValueError("Historical Batch 6 terminal stop state changed")

    b2_rows, b3_open, open_58_ids = verify_batch23_queues(base)
    validate_context_manifest(base / "checkpoint6_context_audit")

    records = reconcile_continuation(base, base / "r4_batch6_queue.jsonl")
    snap5 = base / "checkpoint5_partial_snapshot"
    pairs = {
        k: _read_jsonl(snap5 / f"r4_pilot_reconciled_{k}.jsonl") + records[k]
        for k in ("sft", "rl", "repairs")
    }
    check_pairs(**pairs)

    evidence5 = read(base / "checkpoint5_audit/audit_evidence.json")
    audit_decisions5 = _read_jsonl(base / "checkpoint5_audit/audit_decisions.jsonl")
    actionable_audit5, _ = validate_audit_decisions(pairs["sft"], evidence5, audit_decisions5)
    b5_blocked = _batch5_blocked_flags(pairs["sft"], _read_jsonl(base / "r4_batch5_review_queue.jsonl"))
    b6_revs = _read_jsonl(base / BATCH6_REVIEW)
    b6_accepted = {r["id"] for r in b6_revs if r["decision"] == "accept"}
    b6_fresh = {r["id"]: r for r in pairs["sft"] if r.get("batch_id") == 6}
    b6_blocked = [
        {"id": k, "family_id": b6_fresh[k]["family_id"], "decision": "exclude"}
        for k in b6_fresh if k not in b6_accepted
    ]
    base_flags = prior_flags(base) + b5_blocked + actionable_audit5 + b6_blocked

    c6_decisions = _read_jsonl(base / "checkpoint6_review/checkpoint6_decisions.jsonl")
    b23_orig = _read_jsonl(base / "checkpoint6_review/batch23_dispositions.jsonl")
    c6_flags = validate_checkpoint6_decisions(pairs["sft"], b6_revs, c6_decisions)
    validate_batch23_dispositions(
        pairs["sft"], pairs["rl"], records["state"], pairs["repairs"], b2_rows, b3_open, b23_orig
    )
    final_b23_actionable, final_b23_retained = validate_batch23_final_decision(
        pairs["sft"], b23_orig, open_58_ids, decision_path=batch23_decision_path, base=base
    )
    prior_and_b23_flags = base_flags + c6_flags + final_b23_actionable

    # Validate original numeric audit and final numeric decision separately
    target_95, _ = extract_target_95(pairs["sft"], prior_and_b23_flags)
    orig_num_decs = _read_jsonl(base / "checkpoint6_numeric_audit/numeric_audit_decisions.jsonl")
    validate_numeric_audit(
        target_95,
        _read_jsonl(base / "checkpoint6_numeric_audit/screen_95.jsonl"),
        read(base / "checkpoint6_numeric_audit/probe_evidence.json"),
        orig_num_decs,
    )
    numeric_final_flags = validate_numeric_final_decision(
        pairs["sft"], orig_num_decs, decision_path=numeric_decision_path, base=base
    )

    # Extract and validate 106-member context audit
    target_106, _ = extract_target_106_context(pairs["sft"], prior_and_b23_flags + numeric_final_flags)
    ctx_dir = base / "checkpoint6_context_audit"
    ctx_flags, ctx_stats = validate_context_audit(
        target_106,
        _read_jsonl(ctx_dir / "screen_106.jsonl"),
        read(ctx_dir / "probe_evidence.json"),
        _read_jsonl(ctx_dir / "context_audit_decisions.jsonl"),
    )

    recount = apply_context_audit(
        pairs["sft"],
        pairs["rl"],
        pairs["repairs"],
        prior_and_b23_flags,
        numeric_final_flags,
        ctx_flags,
        final_b23_retained,
    )

    return {
        "checkpoint6_snapshot": snap6_info,
        "frozen_rules": rules_info,
        "numeric_audit_manifest_sha256": NUMERIC_AUDIT_MANIFEST_SHA256,
        "numeric_decision_file_sha256": NUMERIC_DECISION_FILE_SHA256,
        "context_audit_manifest_sha256": CONTEXT_AUDIT_MANIFEST_SHA256,
        "target_106_members_sha256": TARGET_106_MEMBERS_SHA256,
        "target_104_families_sha256": TARGET_104_FAMILIES_SHA256,
        "context_audit_stats": ctx_stats,
        "recount": {k: v for k, v in recount.items() if k != "blocked_conservative_family_ids"},
    }


if __name__ == "__main__":
    print(json.dumps(verify_all(), indent=2))
