"""Offline verifier for Round 4 §2 Batch 2/3 final adjudication and numeric-boundary audit.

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
    apply_checkpoint6_review,
    filter_blocked_records,
    validate_batch23_dispositions,
    validate_checkpoint6_decisions,
    verify_batch23_queues,
    verify_checkpoint6_snapshot,
)
from data_gen.round4_lineage import _read_jsonl, reconcile_continuation
from data_gen.round4_quality import check_pairs, review_families
from data_gen.round4_split import cluster_candidate_families
from eval.sandbox import DEFAULT_IMAGE

REPO = Path(__file__).resolve().parents[1]
DECISION_FILE = REPO / "results/round4_s2_batch23_decision.json"
AUDIT_DIR = BASE / "checkpoint6_numeric_audit"

REVIEW_MANIFEST_SHA256 = "0c1ade7193cd232fefac15c0a6e13f4fcc6c6c2c76c949ff19fccc008f39adcd"
DECISION_FILE_SHA256 = "a9f5f01ac936825d3ea13736e004976c32481286e47790a55475a382ff3ade90"
TARGET_95_IDS_SHA256 = "2b89c8f01c4118e7500b2d5eb785eb35a16577fa978457dc0e2a2646786761f7"
TARGET_92_FAMILIES_SHA256 = "0aa9a3bbf3f432e51ab010675fe156d73b5202fd40fca12490166e62bf7b8869"

CONTROLS = frozenset({"r4_q2_000337", "r4_q2_000504"})
VALID_SCREEN_STATUSES = frozenset({"flagged", "control", "screened_out"})
VALID_AUDIT_DECISIONS = frozenset({"exclude", "quarantine"})


def _id_list_sha256(ids: list[str]) -> str:
    unique_sorted = sorted(set(ids))
    return hashlib.sha256(("\n".join(unique_sorted) + "\n").encode("utf-8")).hexdigest()


def validate_batch23_final_decision(
    sft_rows: list[dict[str, Any]],
    orig_dispositions: list[dict[str, Any]],
    open_58_ids: list[str],
    decision_path: Path = DECISION_FILE,
    base: Path = BASE,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Validate Astra's final 58-case decision JSON (52 exclude, 3 quarantine, 3 retain)."""
    review_sha_path = base / "checkpoint6_review/sha256.json"
    if file_sha256(review_sha_path) != REVIEW_MANIFEST_SHA256:
        raise ValueError("checkpoint6_review/sha256.json digest mismatch")
    if file_sha256(decision_path) != DECISION_FILE_SHA256:
        raise ValueError("round4_s2_batch23_decision.json digest mismatch")

    dec_data = read(decision_path)
    if dec_data.get("review_manifest_sha256") != REVIEW_MANIFEST_SHA256:
        raise ValueError("Decision file review_manifest_sha256 mismatch")
    if dec_data.get("batch23_dispositions_sha256") != file_sha256(base / "checkpoint6_review/batch23_dispositions.jsonl"):
        raise ValueError("Decision file batch23_dispositions_sha256 mismatch")

    sft_by_id = {r["id"]: r for r in sft_rows}
    orig_by_id = {r["id"]: r for r in orig_dispositions}

    overrides = dec_data.get("overrides", [])
    if len(overrides) != 1:
        raise ValueError(f"Expected 1 override, found {len(overrides)}")
    ov = overrides[0]
    if (
        ov.get("id") != "r4_q2_000625"
        or ov.get("proposed") != "quarantine"
        or ov.get("decision") != "exclude"
        or ov.get("family_id") != sft_by_id["r4_q2_000625"]["family_id"]
        or ov.get("source_sha256") != fingerprint(sft_by_id["r4_q2_000625"])
        or orig_by_id["r4_q2_000625"]["decision"] != "quarantine"
    ):
        raise ValueError("Override record for r4_q2_000625 failed validation")

    decs = dec_data.get("decisions", {})
    excl = set(decs.get("exclude", []))
    quar = set(decs.get("quarantine", []))
    ret = set(decs.get("retain_training_only", []))
    if (excl & quar) or (excl & ret) or (quar & ret):
        raise ValueError("Overlapping IDs in Batch 2/3 final decision sets")
    if len(excl) != 52 or len(quar) != 3 or len(ret) != 3:
        raise ValueError(f"Expected 52/3/3 decisions, got {len(excl)}/{len(quar)}/{len(ret)}")
    if sorted(excl | quar | ret) != sorted(open_58_ids):
        raise ValueError("Final decision IDs do not match sorted open 58 IDs")

    for rid in open_58_ids:
        expected = ov["decision"] if rid == ov["id"] else orig_by_id[rid]["decision"]
        actual = "exclude" if rid in excl else ("quarantine" if rid in quar else "retain_training_only")
        if actual != expected:
            raise ValueError(f"Unexplained decision mismatch for {rid}: {actual} vs {expected}")

    actionable = [
        {"id": rid, "family_id": sft_by_id[rid]["family_id"], "decision": "exclude"}
        for rid in sorted(excl)
    ] + [
        {"id": rid, "family_id": sft_by_id[rid]["family_id"], "decision": "quarantine"}
        for rid in sorted(quar)
    ]
    retained = [orig_by_id[rid] for rid in sorted(ret)]
    return actionable, retained


def extract_target_95(
    sft_rows: list[dict[str, Any]],
    prior_and_b23_flags: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the exact 95 members and 92 eligible algorithm families (pilot through Batch 5)."""
    families = cluster_candidate_families(sft_rows, strict_lineage=True)
    kept, _ = review_families(families, prior_and_b23_flags)
    target_fams: list[dict[str, Any]] = []
    target_members: list[dict[str, Any]] = []
    for fam in kept:
        if fam["track"] == "algo_unit" and fam["eligible_for_holdout"]:
            batches = {m.get("batch_id") for m in fam["members"]}
            if batches == {6}:
                continue
            if 6 in batches:
                raise ValueError(f"Unexpected mixed Batch 6 family: {fam['family_id']}")
            target_fams.append(fam)
            target_members.extend(fam["members"])

    m_sha = _id_list_sha256([m["id"] for m in target_members])
    f_sha = _id_list_sha256([f["family_id"] for f in target_fams])
    if len(target_members) != 95 or m_sha != TARGET_95_IDS_SHA256:
        raise ValueError(f"Target 95 member list mismatch: n={len(target_members)} sha={m_sha}")
    if len(target_fams) != 92 or f_sha != TARGET_92_FAMILIES_SHA256:
        raise ValueError(f"Target 92 family list mismatch: n={len(target_fams)} sha={f_sha}")
    return target_members, target_fams


def validate_numeric_audit(
    target_members: list[dict[str, Any]],
    screen_rows: list[dict[str, Any]],
    probe_evidence: dict[str, Any],
    decisions: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Fail-closed validation of screen_95, probe_evidence, and numeric_audit_decisions."""
    by_id = {m["id"]: m for m in target_members}
    if len(by_id) != 95:
        raise ValueError(f"Expected 95 unique target members, got {len(by_id)}")

    # 1. Validate screen_95
    seen_screen: set[str] = set()
    flagged_ids: set[str] = set()
    control_ids: set[str] = set()
    for rec in screen_rows:
        rid = rec.get("id")
        if not rid or rid in seen_screen:
            raise ValueError(f"Missing or duplicate screen ID: {rid!r}")
        if rid not in by_id:
            raise ValueError(f"Unexpected screen ID outside target 95: {rid!r}")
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
    if control_ids != set(CONTROLS):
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
    expected_probed = flagged_ids | set(CONTROLS)
    if set(probes) != expected_probed:
        raise ValueError("Probe evidence IDs do not match flagged + controls")

    for rid, prec in probes.items():
        row = by_id[rid]
        if prec.get("family_id") != row["family_id"] or prec.get("source_sha256") != fingerprint(row):
            raise ValueError(f"Stale or mismatched probe digest for {rid}")
        orig_runs = prec.get("original_runs", [])
        probe_runs = prec.get("probe_runs", [])
        if len(orig_runs) != 2 or len(probe_runs) != 2:
            raise ValueError(f"Expected 2x original and 2x probe runs for {rid}")
        if any(not r.get("compile_ok") or r.get("run_status") != "ok" for r in orig_runs):
            raise ValueError(f"Original tests did not pass 2/2 for {rid}")
        if (probe_runs[0]["run_status"], probe_runs[0]["exit_code"]) != (probe_runs[1]["run_status"], probe_runs[1]["exit_code"]):
            raise ValueError(f"Probe replay disagreement for {rid}")
        if rid in CONTROLS:
            if probe_runs[0]["run_status"] != "ok" or probe_runs[0]["exit_code"] != 0:
                raise ValueError(f"Control {rid} failed diagnostic probe")
        else:
            if probe_runs[0]["run_status"] == "ok" and probe_runs[0]["exit_code"] == 0:
                raise ValueError(f"Flagged member {rid} unexpectedly passed primary diagnostic probe")

    # 3. Validate separate decisions (detect missing, stale, duplicate, conflicting)
    seen_dec: dict[str, str] = {}
    family_dec: dict[str, str] = {}
    audit_flags: list[dict[str, str]] = []
    for rec in decisions:
        rid = rec.get("id")
        if not rid:
            raise ValueError("Decision record missing ID")
        if rid in seen_dec:
            raise ValueError(f"Duplicate or conflicting numeric audit decision for {rid}")
        if rid not in flagged_ids:
            raise ValueError(f"Decision ID {rid!r} is not in flagged set")
        row = by_id[rid]
        if rec.get("family_id") != row["family_id"]:
            raise ValueError(f"Decision family_id mismatch for {rid}")
        if rec.get("source_sha256") != fingerprint(row):
            raise ValueError(f"Stale decision source_sha256 for {rid}")
        dec = rec.get("decision")
        if dec not in VALID_AUDIT_DECISIONS:
            raise ValueError(f"Invalid numeric audit decision {dec!r} for {rid}")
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
        raise ValueError(f"Missing numeric audit decisions for flagged IDs: {missing}")

    stats = {
        "screened_total": len(seen_screen),
        "flagged": len(flagged_ids),
        "controls": len(control_ids),
        "screened_out": len(seen_screen) - len(flagged_ids) - len(control_ids),
        "decisions_by_type": dict(Counter(seen_dec.values())),
        "distinct_blocked_families": len(family_dec),
    }
    return audit_flags, stats


def apply_numeric_audit(
    sft_rows: list[dict[str, Any]],
    rl_rows: list[dict[str, Any]],
    repair_rows: list[dict[str, Any]],
    prior_and_b23_flags: list[dict[str, Any]],
    audit_flags: list[dict[str, str]],
    retained_training_only: list[dict[str, Any]],
) -> dict[str, Any]:
    """Replay confirmed (exclude-only) and conservative (exclude + quarantine) recounts in memory."""
    families = cluster_candidate_families(sft_rows, strict_lineage=True)

    _, s_baseline = review_families(families, prior_and_b23_flags)
    excl_only = [f for f in audit_flags if f["decision"] == "exclude"]
    kept_confirmed, s_confirmed = review_families(families, prior_and_b23_flags + excl_only)
    kept_conservative, s_conservative = review_families(families, prior_and_b23_flags + audit_flags)

    # Verify zero promotion for retained training-only cases and controls
    for kept_view in (kept_confirmed, kept_conservative):
        kept_by_id = {m["id"]: fam for fam in kept_view for m in fam["members"]}
        for ret in retained_training_only:
            fam = kept_by_id.get(ret["id"])
            if fam is None or fam["eligible_for_holdout"]:
                raise ValueError(f"Retained training-only case {ret['id']} missing or promoted")
        for cid in CONTROLS:
            fam = kept_by_id.get(cid)
            if fam is None or not fam["eligible_for_holdout"]:
                raise ValueError(f"Control {cid} unexpectedly dropped from eligible holdout pool")

    # Verify whole-family sibling blocking across SFT, RL, and repairs
    kept_cons_fids = {f["family_id"] for f in kept_conservative}
    blocked_cons_fids = {f["family_id"] for f in families} - kept_cons_fids
    filtered_cons = filter_blocked_records(sft_rows, rl_rows, repair_rows, blocked_cons_fids)
    if len(filtered_cons["sft"]) != s_conservative["rows"] or len(filtered_cons["rl"]) != s_conservative["rows"]:
        raise ValueError("Filtered conservative SFT/RL row count mismatch")
    if any(r["family_id"] in blocked_cons_fids for k in ("sft", "rl", "repairs") for r in filtered_cons[k]):
        raise ValueError("Blocked family leaked into conservative filtered records")

    # Verify independent track minima (no surplus substitution)
    if s_confirmed["track_minimum_met"] or s_conservative["track_minimum_met"]:
        raise ValueError("track_minimum_met must be False when algorithm eligible < 100")

    return {
        "baseline_after_batch23_final": s_baseline,
        "confirmed_after_exclusions": s_confirmed,
        "conservative_after_exclusions_and_quarantines": s_conservative,
        "filtered_conservative_counts": {k: len(v) for k, v in filtered_cons.items()},
        "blocked_conservative_family_count": len(blocked_cons_fids),
        "blocked_conservative_family_ids": sorted(blocked_cons_fids),
    }


def verify_all(base: Path = BASE, decision_path: Path = DECISION_FILE) -> dict[str, Any]:
    """End-to-end $0 offline verification of Batch 2/3 final adjudication and numeric audit."""
    snap6_info = verify_checkpoint6_snapshot(base)
    rules_info = verify_frozen_rules()
    report6, awaiting6, next_wave6, _ = inspect_batch6(base, check_overlaps=True)
    if awaiting6 or next_wave6 or report6["stop_reason"] != "track_targets_met":
        raise ValueError("Historical Batch 6 terminal stop state changed")

    b2_rows, b3_open, open_58_ids = verify_batch23_queues(base)

    # Verify checkpoint6_numeric_audit checksums
    audit_dir = base / "checkpoint6_numeric_audit"
    audit_sha_path = audit_dir / "sha256.json"
    audit_checksums = read(audit_sha_path)
    for name, expected in audit_checksums.items():
        fp = audit_dir / name
        if not fp.exists() or file_sha256(fp) != expected:
            raise ValueError(f"checkpoint6_numeric_audit file checksum mismatch: {name}")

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
    orig_actionable, orig_retained = validate_batch23_dispositions(
        pairs["sft"], pairs["rl"], records["state"], pairs["repairs"], b2_rows, b3_open, b23_orig
    )
    final_actionable, final_retained = validate_batch23_final_decision(
        pairs["sft"], b23_orig, open_58_ids, decision_path=decision_path, base=base
    )

    # Reproduce both rows of the 58-case recount
    rc_orig = apply_checkpoint6_review(
        pairs["sft"], pairs["rl"], pairs["repairs"], base_flags, c6_flags, orig_actionable, orig_retained, open_58_ids
    )
    rc_final = apply_checkpoint6_review(
        pairs["sft"], pairs["rl"], pairs["repairs"], base_flags, c6_flags, final_actionable, final_retained, open_58_ids
    )

    prior_and_b23_flags = base_flags + c6_flags + final_actionable
    target_members, target_fams = extract_target_95(pairs["sft"], prior_and_b23_flags)

    screen_rows = _read_jsonl(audit_dir / "screen_95.jsonl")
    probe_evidence = read(audit_dir / "probe_evidence.json")
    numeric_decisions = _read_jsonl(audit_dir / "numeric_audit_decisions.jsonl")
    audit_flags, audit_stats = validate_numeric_audit(target_members, screen_rows, probe_evidence, numeric_decisions)

    recount = apply_numeric_audit(
        pairs["sft"], pairs["rl"], pairs["repairs"], prior_and_b23_flags, audit_flags, final_retained
    )

    return {
        "checkpoint6_snapshot": snap6_info,
        "frozen_rules": rules_info,
        "review_manifest_sha256": REVIEW_MANIFEST_SHA256,
        "decision_file_sha256": DECISION_FILE_SHA256,
        "numeric_audit_manifest_sha256": file_sha256(audit_sha_path),
        "target_95_ids_sha256": TARGET_95_IDS_SHA256,
        "target_92_families_sha256": TARGET_92_FAMILIES_SHA256,
        "batch23_orig_recount": rc_orig["after_batch23_dispositions"],
        "batch23_final_recount": rc_final["after_batch23_dispositions"],
        "audit_stats": audit_stats,
        "recount": {
            k: v for k, v in recount.items() if k != "blocked_conservative_family_ids"
        },
    }


if __name__ == "__main__":
    print(json.dumps(verify_all(), indent=2))
