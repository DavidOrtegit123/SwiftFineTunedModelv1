"""Offline Checkpoint 6 & Batch 2/3 review layer verifier.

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
from data_gen.round4_lineage import CHECKPOINT2_MANIFEST_SHA256, _read_jsonl, reconcile_continuation
from data_gen.round4_quality import check_pairs, review_families
from data_gen.round4_split import cluster_candidate_families

CHECKPOINT6_MANIFEST_SHA256 = "0ea324c2069a0960a8281c2fb29b7cc9d3c2f5b4ab5e412cf274f04ebd6f2e92"
BATCH2_REVIEW_SHA256 = "43881e8cc36c89d832a1d8a9f6e7e070648f434f7c9f039f06eaac0492c55d8a"
BATCH3_REVIEW_SHA256 = "9e6868f5e93a9fea5cb48b85be42698fdc727b65711c767fcf3dd8b528d16245"
OPEN_58_IDS_SHA256 = "54f6ab49f370acf3d8a615b64d1a6c6946762beb79fc6aaa751a09561cfe8582"

PRIOR_BATCH3_EXCLUSIONS = frozenset({"r4_q2_001165", "r4_q2_001186", "r4_q2_001192"})
EXPECTED_CHECKPOINT6_FIVE = {
    "r4_q2_001329": "exclude",
    "r4_q2_001330": "exclude",
    "r4_q2_001349": "exclude",
    "r4_q2_001355": "exclude",
    "r4_q2_001334": "quarantine",
}
VALID_BATCH23_DECISIONS = frozenset({"exclude", "quarantine", "retain_training_only"})


def verify_checkpoint6_snapshot(base: Path = BASE) -> dict[str, Any]:
    """Verify all 38 Checkpoint 6 snapshot files and matching working copies."""
    snap = base / "checkpoint6_snapshot"
    manifest_path = snap / "sha256.json"
    if not manifest_path.exists() or file_sha256(manifest_path) != CHECKPOINT6_MANIFEST_SHA256:
        raise ValueError("Checkpoint 6 snapshot manifest missing or changed")
    manifest = read(manifest_path)
    if len(manifest) != 38:
        raise ValueError(f"Expected 38 Checkpoint 6 snapshot entries, found {len(manifest)}")
    for name, expected in manifest.items():
        snap_file = snap / name
        if not snap_file.exists() or file_sha256(snap_file) != expected:
            raise ValueError(f"Checkpoint 6 snapshot file mismatch: {name}")
        if name == "quality_flags.jsonl":
            work_file = base / "checkpoint4_review/quality_flags.jsonl"
        elif name in ("audit_evidence.json", "audit_decisions.jsonl"):
            work_file = base / "checkpoint5_audit" / name
        else:
            work_file = base / name
        if not work_file.exists() or file_sha256(work_file) != expected:
            raise ValueError(f"Working copy mismatch against Checkpoint 6 snapshot: {name}")
    return {
        "checkpoint6_manifest_sha256": CHECKPOINT6_MANIFEST_SHA256,
        "verified_files": len(manifest),
    }


def verify_batch23_queues(base: Path = BASE) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Verify Checkpoint 2 snapshot (15 files), Batch 2/3 queues, prior exclusions, and sorted 58 open IDs."""
    snap2 = base / "checkpoint2_snapshot"
    manifest2_path = snap2 / "sha256.json"
    if not manifest2_path.exists() or file_sha256(manifest2_path) != CHECKPOINT2_MANIFEST_SHA256:
        raise ValueError("Checkpoint 2 snapshot manifest missing or changed")
    manifest2 = read(manifest2_path)
    if len(manifest2) != 15:
        raise ValueError(f"Expected 15 Checkpoint 2 snapshot entries, found {len(manifest2)}")
    for name, expected in manifest2.items():
        sf = snap2 / name
        if not sf.exists() or file_sha256(sf) != expected:
            raise ValueError(f"Checkpoint 2 snapshot file mismatch: {name}")

    b2_work = base / "r4_batch2_review_queue.jsonl"
    b2_snap = snap2 / "r4_batch2_review_queue.jsonl"
    if file_sha256(b2_work) != BATCH2_REVIEW_SHA256 or file_sha256(b2_snap) != BATCH2_REVIEW_SHA256:
        raise ValueError("Batch 2 review queue digest mismatch")

    b3_snap6 = base / "checkpoint6_snapshot/r4_batch3_review_queue.jsonl"
    b3_work = base / "r4_batch3_review_queue.jsonl"
    if file_sha256(b3_snap6) != BATCH3_REVIEW_SHA256 or file_sha256(b3_work) != BATCH3_REVIEW_SHA256:
        raise ValueError("Batch 3 review queue digest mismatch")

    b2_rows = _read_jsonl(b2_work)
    b3_rows = _read_jsonl(b3_snap6)
    b3_excl = {r["id"] for r in b3_rows if r.get("training_review") == "exclude"}
    if b3_excl != PRIOR_BATCH3_EXCLUSIONS:
        raise ValueError(f"Prior Batch 3 exclusions changed: {sorted(b3_excl)}")
    b3_open = [r for r in b3_rows if r.get("training_review") == "review"]
    if len(b2_rows) != 56 or len(b3_open) != 2:
        raise ValueError(f"Expected 56 Batch 2 + 2 Batch 3 open rows, got {len(b2_rows)} + {len(b3_open)}")

    open_58 = sorted([r["id"] for r in b2_rows] + [r["id"] for r in b3_open])
    if len(open_58) != 58 or len(set(open_58)) != 58:
        raise ValueError("Open 58 IDs contain duplicates or wrong count")
    digest = hashlib.sha256(("\n".join(open_58) + "\n").encode("utf-8")).hexdigest()
    if digest != OPEN_58_IDS_SHA256:
        raise ValueError(f"Sorted 58 open IDs digest mismatch: {digest}")
    return b2_rows, b3_open, open_58


def validate_checkpoint6_decisions(
    rows: list[dict[str, Any]],
    b6_reviews: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Fail-closed validation of the 5 Checkpoint 6 review decisions."""
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate candidate ID in source rows")
    b6_by_id = {r["id"]: r for r in b6_reviews}
    seen: set[str] = set()
    flags: list[dict[str, str]] = []
    for rec in decisions:
        rid = rec.get("id")
        if not rid or rid in seen:
            raise ValueError(f"Missing or duplicate Checkpoint 6 decision ID: {rid!r}")
        if rid not in EXPECTED_CHECKPOINT6_FIVE:
            raise ValueError(f"Unexpected Checkpoint 6 decision ID: {rid!r}")
        seen.add(rid)
        row = by_id.get(rid)
        rev = b6_by_id.get(rid)
        if row is None or rev is None:
            raise ValueError(f"Unknown Checkpoint 6 candidate ID: {rid}")
        if rec.get("family_id") != row["family_id"] or rev["family_id"] != row["family_id"]:
            raise ValueError(f"Mismatched family_id for Checkpoint 6 decision {rid}")
        expected_fp = fingerprint(row)
        if rec.get("source_sha256") != expected_fp or rev["source_sha256"] != expected_fp:
            raise ValueError(f"Stale or mismatched source_sha256 for Checkpoint 6 decision {rid}")
        dec = rec.get("decision")
        if dec != EXPECTED_CHECKPOINT6_FIVE[rid]:
            raise ValueError(f"Unexpected decision {dec!r} for {rid}")
        flags.append({"id": rid, "family_id": row["family_id"], "decision": dec})
    if seen != set(EXPECTED_CHECKPOINT6_FIVE):
        missing = sorted(set(EXPECTED_CHECKPOINT6_FIVE) - seen)
        raise ValueError(f"Missing Checkpoint 6 decision records: {missing}")
    return flags


def validate_batch23_dispositions(
    sft_rows: list[dict[str, Any]],
    rl_rows: list[dict[str, Any]],
    state_rows: list[dict[str, Any]],
    repair_rows: list[dict[str, Any]],
    b2_rows: list[dict[str, Any]],
    b3_open: list[dict[str, Any]],
    dispositions: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Fail-closed validation of all 58 Batch 2/3 training-only dispositions.

    Returns (actionable_flags_for_exclude_or_quarantine, retained_training_only_records).
    """
    sft_by_id = {r["id"]: r for r in sft_rows}
    rl_by_id = {r["id"]: r for r in rl_rows}
    state_by_id = {r["seed_id"]: r for r in state_rows}
    repair_parents = {r["parent_id"] for r in repair_rows}
    families = cluster_candidate_families(sft_rows, strict_lineage=True)
    fam_by_member = {m["id"]: fam for fam in families for m in fam["members"]}

    expected_meta: dict[str, dict[str, Any]] = {}
    for r in b2_rows:
        expected_meta[r["id"]] = {"batch": 2, "category": r["category"], "blind_status": r["independent_status"]}
    for r in b3_open:
        expected_meta[r["id"]] = {"batch": 3, "category": r["category"], "blind_status": r["independent_status"]}

    seen: set[str] = set()
    actionable: list[dict[str, str]] = []
    retained: list[dict[str, Any]] = []

    for rec in dispositions:
        rid = rec.get("id")
        if not rid or rid in seen:
            raise ValueError(f"Missing or duplicate Batch 2/3 disposition ID: {rid!r}")
        if rid in PRIOR_BATCH3_EXCLUSIONS:
            raise ValueError(f"Prior Batch 3 exclusion must not be reopened: {rid}")
        if rid not in expected_meta:
            raise ValueError(f"Unexpected Batch 2/3 disposition ID: {rid!r}")
        seen.add(rid)

        sft = sft_by_id.get(rid)
        rl = rl_by_id.get(rid)
        st = state_by_id.get(rid)
        fam = fam_by_member.get(rid)
        if not sft or not rl or not st or not fam:
            raise ValueError(f"Missing live pair/state/family for {rid}")

        meta = expected_meta[rid]
        if (
            rec.get("batch") != meta["batch"]
            or rec.get("blind_status") != meta["blind_status"]
            or sft["independent_status"] != meta["blind_status"]
            or st["indep_status"] != meta["blind_status"]
            or sft["category"] != meta["category"]
            or rl["category"] != meta["category"]
        ):
            raise ValueError(f"Metadata mismatch for {rid}")
        if rec.get("family_id") != fam["family_id"] or sft["family_id"] != fam["family_id"]:
            raise ValueError(f"Mismatched family_id for {rid}")
        if rec.get("source_sha256") != fingerprint(sft):
            raise ValueError(f"Stale or mismatched source_sha256 for {rid}")
        if (
            len(fam["members"]) != 1
            or fam["eligible_for_holdout"]
            or not sft["train_only"]
            or not rl["train_only"]
            or sft["independently_verified"]
            or rl["independently_verified"]
            or rid in repair_parents
        ):
            raise ValueError(f"Open case {rid} violates training-only singleton invariant")

        dec = rec.get("decision")
        if dec not in VALID_BATCH23_DECISIONS:
            raise ValueError(f"Invalid Batch 2/3 decision {dec!r} for {rid}")
        for req_field in ("quoted_contract_clause", "relevant_test", "independent_expectation", "observed_outcome", "rationale"):
            if not isinstance(rec.get(req_field), str) or not rec[req_field].strip():
                raise ValueError(f"Missing required evidence field {req_field!r} for {rid}")

        if dec == "retain_training_only":
            if rec.get("docker_verified") is not True:
                raise ValueError(f"Retained case {rid} must be Docker-verified twice")
            retained.append(rec)
        else:
            actionable.append({"id": rid, "family_id": fam["family_id"], "decision": dec})

    if seen != set(expected_meta):
        missing = sorted(set(expected_meta) - seen)
        raise ValueError(f"Missing Batch 2/3 disposition records: {missing}")
    return actionable, retained


def filter_blocked_records(
    sft_rows: list[dict[str, Any]],
    rl_rows: list[dict[str, Any]],
    repair_rows: list[dict[str, Any]],
    blocked_family_ids: set[str],
) -> dict[str, list[dict[str, Any]]]:
    """Return in-memory views with whole-family blocking applied across SFT, RL, and repairs."""
    return {
        "sft": [r for r in sft_rows if r["family_id"] not in blocked_family_ids],
        "rl": [r for r in rl_rows if r["family_id"] not in blocked_family_ids],
        "repairs": [r for r in repair_rows if r["family_id"] not in blocked_family_ids],
    }


def apply_checkpoint6_review(
    sft_rows: list[dict[str, Any]],
    rl_rows: list[dict[str, Any]],
    repair_rows: list[dict[str, Any]],
    base_flags: list[dict[str, Any]],
    c6_flags: list[dict[str, str]],
    b23_actionable: list[dict[str, str]],
    b23_retained: list[dict[str, Any]],
    open_58_ids: list[str],
) -> dict[str, Any]:
    """Cluster full inventory first and apply Checkpoint 6 + Batch 2/3 decisions in memory."""
    families = cluster_candidate_families(sft_rows, strict_lineage=True)
    fam_by_member = {m["id"]: fam for fam in families for m in fam["members"]}

    _, s_hist = review_families(families, base_flags)
    _, s_4excl = review_families(families, base_flags + [f for f in c6_flags if f["decision"] == "exclude"])
    _, s_97 = review_families(families, base_flags + c6_flags)
    withhold_58 = [{"id": rid, "family_id": fam_by_member[rid]["family_id"], "decision": "quarantine"} for rid in open_58_ids]
    _, s_withheld = review_families(families, base_flags + c6_flags + withhold_58)

    final_flags = base_flags + c6_flags + b23_actionable
    kept_final, s_final = review_families(families, final_flags)
    kept_fids = {f["family_id"] for f in kept_final}
    blocked_fids = {f["family_id"] for f in families} - kept_fids

    # Verify zero promotion for retained training-only cases
    kept_by_id = {m["id"]: fam for fam in kept_final for m in fam["members"]}
    for ret in b23_retained:
        fam = kept_by_id.get(ret["id"])
        if fam is None or fam["eligible_for_holdout"]:
            raise ValueError(f"Retained training-only case {ret['id']} missing or promoted to holdout")

    # Verify family-wide blocking across SFT, RL, and repairs
    filtered = filter_blocked_records(sft_rows, rl_rows, repair_rows, blocked_fids)
    if len(filtered["sft"]) != s_final["rows"] or len(filtered["rl"]) != s_final["rows"]:
        raise ValueError("Filtered SFT/RL row count mismatch against kept family rows")
    if any(r["family_id"] in blocked_fids for k in ("sft", "rl", "repairs") for r in filtered[k]):
        raise ValueError("Blocked family leaked into filtered records")

    # Enforce invariants from the Astra brief
    retained_n = len(b23_retained)
    if s_final["families"] != 286 + retained_n or s_final["rows"] != 314 + retained_n:
        raise ValueError(
            f"Final kept invariant violated: expected ({286 + retained_n}, {314 + retained_n}), "
            f"got ({s_final['families']}, {s_final['rows']})"
        )
    if s_final["eligible"] != {"algo_unit": 97, "context_unit": 104} or s_final["track_minimum_met"]:
        raise ValueError(f"Final eligibility invariant violated: {s_final}")

    return {
        "historical_checkpoint6": s_hist,
        "after_4_failures_excluded": s_4excl,
        "after_checkpoint6_5_decisions": s_97,
        "with_all_58_withheld": s_withheld,
        "after_batch23_dispositions": s_final,
        "filtered_counts": {k: len(v) for k, v in filtered.items()},
        "blocked_family_count": len(blocked_fids),
        "retained_training_only_ids": sorted(r["id"] for r in b23_retained),
    }


def verify_all(base: Path = BASE) -> dict[str, Any]:
    """End-to-end $0 offline verification of Checkpoint 6, Batch 2/3 queues, and review layer."""
    snap6_info = verify_checkpoint6_snapshot(base)
    rules_info = verify_frozen_rules()
    report6, awaiting6, next_wave6, _ = inspect_batch6(base, check_overlaps=True)
    if awaiting6 or next_wave6 or report6["stop_reason"] != "track_targets_met":
        raise ValueError("Historical Batch 6 terminal stop state changed")

    b2_rows, b3_open, open_58_ids = verify_batch23_queues(base)

    review_dir = base / "checkpoint6_review"
    sha_path = review_dir / "sha256.json"
    checksums = read(sha_path)
    for name, expected in checksums.items():
        fp = review_dir / name
        if not fp.exists() or file_sha256(fp) != expected:
            raise ValueError(f"checkpoint6_review file checksum mismatch: {name}")

    records = reconcile_continuation(base, base / "r4_batch6_queue.jsonl")
    snap5 = base / "checkpoint5_partial_snapshot"
    pairs = {
        k: _read_jsonl(snap5 / f"r4_pilot_reconciled_{k}.jsonl") + records[k]
        for k in ("sft", "rl", "repairs")
    }
    check_pairs(**pairs)

    evidence = read(base / "checkpoint5_audit/audit_evidence.json")
    audit_decisions = _read_jsonl(base / "checkpoint5_audit/audit_decisions.jsonl")
    actionable_audit, _ = validate_audit_decisions(pairs["sft"], evidence, audit_decisions)
    b5_reviews = _read_jsonl(base / "r4_batch5_review_queue.jsonl")
    b5_blocked = _batch5_blocked_flags(pairs["sft"], b5_reviews)
    b6_revs = _read_jsonl(base / BATCH6_REVIEW)
    b6_accepted = {r["id"] for r in b6_revs if r["decision"] == "accept"}
    b6_fresh = {r["id"]: r for r in pairs["sft"] if r.get("batch_id") == 6}
    b6_blocked = [
        {"id": k, "family_id": b6_fresh[k]["family_id"], "decision": "exclude"}
        for k in b6_fresh if k not in b6_accepted
    ]
    base_flags = prior_flags(base) + b5_blocked + actionable_audit + b6_blocked

    c6_decisions = _read_jsonl(review_dir / "checkpoint6_decisions.jsonl")
    b23_dispositions = _read_jsonl(review_dir / "batch23_dispositions.jsonl")

    c6_flags = validate_checkpoint6_decisions(pairs["sft"], b6_revs, c6_decisions)
    b23_actionable, b23_retained = validate_batch23_dispositions(
        pairs["sft"], pairs["rl"], records["state"], pairs["repairs"], b2_rows, b3_open, b23_dispositions
    )
    recount = apply_checkpoint6_review(
        pairs["sft"], pairs["rl"], pairs["repairs"], base_flags, c6_flags, b23_actionable, b23_retained, open_58_ids
    )

    by_group = Counter((r["group"], r["decision"]) for r in b23_dispositions)
    by_decision = Counter(r["decision"] for r in b23_dispositions)

    return {
        "checkpoint6_snapshot": snap6_info,
        "frozen_rules": rules_info,
        "review_sha256_manifest": file_sha256(sha_path),
        "pairs": len(pairs["sft"]),
        "repairs": len(pairs["repairs"]),
        "batch23_counts_by_decision": dict(by_decision),
        "batch23_counts_by_group": {f"{g}:{d}": n for (g, d), n in sorted(by_group.items())},
        "recount": recount,
    }


if __name__ == "__main__":
    print(json.dumps(verify_all(), indent=2))
