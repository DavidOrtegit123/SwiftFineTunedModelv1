"""Batch 6: separately gated 117-attempt Flash launcher with pinned catalog, audit layer, and boundary review."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import re
import threading
from typing import Any

from data_gen.dedup import CorpusDedupIndex, HeldOutDedup, file_sha256
from data_gen.deepseek_client import is_off_peak_utc
from data_gen.round4_batch5 import (
    BATCH5_QUEUE,
    IMAGE,
    MARKER as BATCH5_MARKER,
    REVIEW as BATCH5_REVIEW,
    append,
    fingerprint,
    prior_flags,
    read,
)
from data_gen.round4_batch6_prep import (
    AUDIT_DECISIONS_SHA256,
    AUDIT_EVIDENCE_SHA256,
    BATCH6_OPERATIONS,
    CHECKPOINT5_MANIFEST_SHA256,
    _batch5_blocked_flags,
    build_batch6_dry_run_items,
    validate_audit_decisions,
    verify_frozen_rules,
)
from data_gen.round4_deepseek_synth import (
    BATCH4_ROOT_RESERVE,
    _Batch4Client,
    _check_batch_calls,
    extract_code,
    load_prior_v3_index,
    process_one_r4_queue_item,
    verify_in_docker_deterministic,
)
from data_gen.round4_lineage import _audit_overlaps, _read_jsonl, reconcile_continuation
from data_gen.round4_quality import ROOT, check_pairs, review_families
from data_gen.round4_queue import load_pending_queue_items
from data_gen.round4_split import cluster_candidate_families
from eval.sandbox import CompilePool, swift_version

BASE = ROOT / "data/synth/round4"
BATCH6_QUEUE = "r4_batch6_queue.jsonl"
CATALOG_SHA256 = "8dd6a412f545d0ec4a40294ab42fc92fc3906a4ab63c665f0dd91a2ed4f92ecc"
SKIP_SEED_IDS = frozenset({"r4_q2_001373", "r4_q2_001425", "r4_q2_001428"})
APPROVED_117_IDS_SHA256 = "c088c859d52be4f4cfeff5bbd47f042d0ef7eb8498636beef557253c78bb893a"
MAX_ATTEMPTS = 117
START = 1.984510664
CAP = 2.074510664
REVIEW = "r4_batch6_review_queue.jsonl"
MARKER = "r4_batch6_inflight.json"
STOP_FILE = "r4_batch6_stop.json"
TERMINAL_STOPS = frozenset({"duplicate_limit", "track_targets_met", "exhausted", "verification_reserve"})

# Working files that must remain byte-identical to checkpoint5_partial_snapshot throughout Batch 6.
IMMUTABLE_PRE_BATCH6_FILES = (
    BATCH5_QUEUE,
    BATCH5_REVIEW,
    "r4_batch5_report.json",
    "r4_pilot_roots_v1.json",
    "quality_flags.jsonl",
)


def _wave_index(seed_id: str) -> int:
    seq = int(seed_id.rsplit("_", 1)[1])
    if not 1321 <= seq <= 1440:
        raise ValueError(f"Seed ID outside Batch 6 range: {seed_id}")
    return (seq - 1321) // 12 + 1


def verify_checkpoint5_base(base: Path = BASE, catalog_path: Path = BATCH6_OPERATIONS) -> dict[str, Any]:
    """Verify Checkpoint 5 partial snapshot, immutable pre-Batch-6 files, audit artifacts, catalog, and frozen rules."""
    snap = base / "checkpoint5_partial_snapshot"
    manifest_path = snap / "sha256.json"
    if not manifest_path.exists() or file_sha256(manifest_path) != CHECKPOINT5_MANIFEST_SHA256:
        raise ValueError("Checkpoint 5 partial snapshot manifest missing or changed")
    manifest = read(manifest_path)
    if len(manifest) != 29:
        raise ValueError(f"Expected 29 snapshot entries, found {len(manifest)}")
    for name, expected in manifest.items():
        snap_file = snap / name
        if not snap_file.exists() or file_sha256(snap_file) != expected:
            raise ValueError(f"Checkpoint 5 snapshot file mismatch: {name}")
    for name in IMMUTABLE_PRE_BATCH6_FILES:
        expected = manifest[name]
        work_file = base / "checkpoint4_review/quality_flags.jsonl" if name == "quality_flags.jsonl" else base / name
        if not work_file.exists() or file_sha256(work_file) != expected:
            raise ValueError(f"Immutable pre-Batch-6 file changed: {name}")

    evidence_path = base / "checkpoint5_audit/audit_evidence.json"
    decisions_path = base / "checkpoint5_audit/audit_decisions.jsonl"
    if not evidence_path.exists() or file_sha256(evidence_path) != AUDIT_EVIDENCE_SHA256:
        raise ValueError("Checkpoint 5 audit evidence missing or changed")
    if not decisions_path.exists() or file_sha256(decisions_path) != AUDIT_DECISIONS_SHA256:
        raise ValueError("Checkpoint 5 audit decisions missing or changed")
    if not catalog_path.exists() or file_sha256(catalog_path) != CATALOG_SHA256:
        raise ValueError("Batch 6 catalog missing or digest mismatch")
    if (base / BATCH5_MARKER).exists():
        raise ValueError("Unexpected in-flight Batch 5 marker")
    if (base / MARKER).exists():
        raise ValueError("Unresolved in-flight Batch 6 wave. Reconcile manually before restart.")

    rules_info = verify_frozen_rules()
    return {
        "snapshot_manifest_sha256": CHECKPOINT5_MANIFEST_SHA256,
        "verified_snapshot_files": len(manifest),
        "audit_evidence_sha256": AUDIT_EVIDENCE_SHA256,
        "audit_decisions_sha256": AUDIT_DECISIONS_SHA256,
        "catalog_sha256": CATALOG_SHA256,
        **rules_info,
    }


def batch6_queue(base: Path = BASE, *, stage: bool = False, catalog_path: Path = BATCH6_OPERATIONS) -> Path:
    """Build or verify the 1,440-row Batch 6 queue (exact 1,320-row prefix + 120 pinned Batch 6 rows)."""
    if not catalog_path.exists() or file_sha256(catalog_path) != CATALOG_SHA256:
        raise ValueError("Batch 6 catalog missing or digest mismatch")
    snap = base / "checkpoint5_partial_snapshot"
    prefix_path = snap / BATCH5_QUEUE
    pilot_path = snap / "r4_pilot_roots_v1.json"
    _, new_items = build_batch6_dry_run_items(prefix_path, pilot_path, catalog_path)

    approved_ids = [item.seed_id for item in new_items if item.seed_id not in SKIP_SEED_IDS]
    ids_hash = hashlib.sha256(("\n".join(approved_ids) + "\n").encode("utf-8")).hexdigest()
    if len(approved_ids) != MAX_ATTEMPTS or ids_hash != APPROVED_117_IDS_SHA256:
        raise ValueError(f"Approved 117-ID list digest mismatch: {ids_hash}")

    expected_bytes = prefix_path.read_bytes() + "".join(
        json.dumps(item.to_dict(), ensure_ascii=False) + "\n" for item in new_items
    ).encode("utf-8")

    queue_path = base / BATCH6_QUEUE
    if stage and not queue_path.exists():
        queue_path.write_bytes(expected_bytes)
    elif not queue_path.exists() or queue_path.read_bytes() != expected_bytes:
        raise ValueError("Batch 6 queue missing or differs from pinned prefix + 120-slot catalog")
    return queue_path


def wave_size(
    spent: float,
    remaining: int,
    wave_pending_count: int,
    summary: dict[str, Any],
    awaiting: dict[str, Any],
    duplicates: int = 0,
    tripped_stop: str | None = None,
) -> int:
    """Compute next authorized dispatch size respecting wave boundaries, $0.004 reserve, and all stops."""
    if not START <= round(spent, 9) <= CAP or not 0 <= remaining <= MAX_ATTEMPTS:
        raise ValueError("Batch 6 budget or root count outside bounds")
    if not 0 <= wave_pending_count <= remaining:
        raise ValueError("Batch 6 wave pending count outside bounds")
    attempted = MAX_ATTEMPTS - remaining
    if tripped_stop is not None:
        return 0
    if awaiting or summary["track_minimum_met"] or duplicates * 10 > attempted:
        return 0
    return min(12, wave_pending_count, remaining, int((CAP - spent) / BATCH4_ROOT_RESERVE))


def quality_batch6(
    rows: list[dict[str, Any]],
    earlier_flags: list[dict[str, Any]],
    b5_reviews: list[dict[str, Any]],
    evidence: dict[str, Any],
    decisions: list[dict[str, Any]],
    b6_reviews: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Recluster full inventory first and apply all prior, Batch 5, audit, and Batch 6 review decisions."""
    actionable_audit, retained_audit = validate_audit_decisions(rows, evidence, decisions)
    b5_blocked = _batch5_blocked_flags(rows, b5_reviews)

    fresh = {r["id"]: r for r in rows if r.get("batch_id") == 6}
    checked: set[str] = set()
    for rev in b6_reviews:
        key = rev["id"]
        if key in checked or key not in fresh or rev["source_sha256"] != fingerprint(fresh[key]):
            raise ValueError(f"Unmatched or repeated Batch 6 boundary review: {key}")
        if rev["decision"] == "accept":
            if (
                not fresh[key]["independently_verified"]
                or rev["status"] != "pass"
                or not rev["probe"]
                or rev["runs"] != 2
            ):
                raise ValueError(f"Missing blind or boundary verification for {key}")
        elif rev["decision"] != "exclude":
            raise ValueError(f"Unknown Batch 6 decision for {key}")
        checked.add(key)
    accepted = {r["id"] for r in b6_reviews if r["decision"] == "accept"}

    # Cluster full input before filtering so a rejected sibling can never promote a family.
    families = cluster_candidate_families(rows, strict_lineage=True)
    b6_blocked = [
        {
            "id": k,
            "family_id": fresh[k]["family_id"],
            "decision": "exclude" if k in checked else "quarantine",
        }
        for k in fresh
        if k not in accepted
    ]
    all_flags = list(earlier_flags) + b5_blocked + actionable_audit + b6_blocked
    kept_families, summary = review_families(families, all_flags)

    kept_by_id = {m["id"]: fam for fam in kept_families for m in fam["members"]}
    for ret in retained_audit:
        fam = kept_by_id.get(ret["id"])
        if fam is None or not fam["eligible_for_holdout"]:
            raise ValueError(f"Retained audit record {ret['id']} lost eligibility after review")

    return summary, {k: fresh[k] for k in fresh.keys() - checked}


def _read_tripped_stop(base: Path) -> str | None:
    stop_path = base / STOP_FILE
    if not stop_path.exists():
        return None
    data = read(stop_path)
    reason = data.get("stop_reason")
    if reason not in TERMINAL_STOPS:
        raise ValueError(f"Corrupt Batch 6 stop record: {reason!r}")
    return reason


def _record_tripped_stop(base: Path, reason: str, report: dict[str, Any]) -> None:
    stop_path = base / STOP_FILE
    if stop_path.exists():
        existing = read(stop_path)
        if existing.get("stop_reason") not in TERMINAL_STOPS:
            raise ValueError("Corrupt existing Batch 6 stop record")
        return
    payload = {
        "stop_reason": reason,
        "attempted": report["attempted"],
        "remaining": report["remaining"],
        "duplicate_rate": report["duplicate_rate"],
        "cumulative_usd": report["cumulative_usd"],
        "ceiling_usd": CAP,
        "reviewed_inventory": report["reviewed_inventory"],
    }
    stop_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def inspect(
    base: Path = BASE,
    *,
    catalog_path: Path = BATCH6_OPERATIONS,
    check_overlaps: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[Any], list[dict[str, Any]]]:
    """Verify full Batch 6 integrity, reconcile ledger and reviews, and compute the next authorized dispatch."""
    verify_checkpoint5_base(base, catalog_path=catalog_path)
    queue = batch6_queue(base, stage=False, catalog_path=catalog_path)
    snap = base / "checkpoint5_partial_snapshot"
    records = reconcile_continuation(base, queue)
    pairs = {
        k: _read_jsonl(snap / f"r4_pilot_reconciled_{k}.jsonl") + records[k]
        for k in ("sft", "rl", "repairs")
    }
    check_pairs(**pairs)
    if check_overlaps:
        _audit_overlaps(pairs["sft"])

    attempts = [r for r in records["state"] if r["batch_id"] == 6]
    history = _read_jsonl(queue)
    done = {r["seed_id"] for r in records["state"]}
    retired_b4 = {r["seed_id"] for r in history[1222:1248]}
    untouched_b5 = {r["seed_id"] for r in history[1272:1320]}
    eligible_b6_ids = [r["seed_id"] for r in history[1320:1440] if r["seed_id"] not in SKIP_SEED_IDS]

    ids_hash = hashlib.sha256(("\n".join(eligible_b6_ids) + "\n").encode("utf-8")).hexdigest()
    if len(eligible_b6_ids) != MAX_ATTEMPTS or ids_hash != APPROVED_117_IDS_SHA256:
        raise ValueError("Eligible 117 Batch 6 IDs mismatch")

    attempted_b6_ids = {r["seed_id"] for r in attempts}
    if attempted_b6_ids & SKIP_SEED_IDS:
        raise ValueError(f"Skipped Batch 6 seed ID was attempted: {sorted(attempted_b6_ids & SKIP_SEED_IDS)}")
    if len(attempts) > MAX_ATTEMPTS or attempted_b6_ids != set(eligible_b6_ids[: len(attempts)]):
        raise ValueError("Unexpected Batch 6 attempt history or out-of-order dispatch")

    expected_done = {r["seed_id"] for r in history[:1222]} | {r["seed_id"] for r in history[1248:1272]} | attempted_b6_ids
    if done != expected_done:
        raise ValueError("Unexpected historical attempt set or retired/untouched replay")

    excluded_ids = done | retired_b4 | untouched_b5 | set(SKIP_SEED_IDS)
    pending = load_pending_queue_items(
        queue,
        attempted_seed_ids=excluded_ids,
        pilot_roots_path=snap / "r4_pilot_roots_v1.json",
    )
    if (
        len(pending) + len(attempts) != MAX_ATTEMPTS
        or any(i.batch_id != 6 or i.seed_id in SKIP_SEED_IDS for i in pending)
        or [i.seed_id for i in pending] != eligible_b6_ids[len(attempts) :]
    ):
        raise ValueError("Unexpected pending Batch 6 operation list")

    old = read(snap / "r4_budget_state.json")
    ledger = read(base / "r4_budget_state.json")
    offset = len(_read_jsonl(snap / "r4_call_log.jsonl"))
    calls = _read_jsonl(base / "r4_call_log.jsonl")[offset:]
    if (
        round(old["usd_spent_exact"], 9) != START
        or any(c["status"] != "ok" or c["attempt"] != 1 for c in calls)
        or any(
            r["repair_attempted"] or r["status"] == "exception" or r.get("indep_status") == "skipped_budget"
            for r in attempts
        )
    ):
        raise ValueError("Unresolved Batch 6 calls or verification state")
    _check_batch_calls(attempts, calls, old, ledger, batch_id=6)
    for k in ("cache_hit_tokens", "cache_miss_tokens", "completion_tokens"):
        if ledger[k] != old[k] + sum(c[k] for c in calls):
            raise ValueError(f"Batch 6 token count mismatch for {k}")

    evidence = read(base / "checkpoint5_audit/audit_evidence.json")
    decisions = _read_jsonl(base / "checkpoint5_audit/audit_decisions.jsonl")
    b5_reviews = _read_jsonl(base / BATCH5_REVIEW)
    b6_reviews = _read_jsonl(base / REVIEW) if (base / REVIEW).exists() else []
    summary, awaiting = quality_batch6(pairs["sft"], prior_flags(base), b5_reviews, evidence, decisions, b6_reviews)

    spent = ledger["usd_spent_exact"]
    duplicates = sum(r["status"] == "dedup_dropped_r4_dup" for r in attempts)
    tripped_stop = _read_tripped_stop(base)

    # Respect catalog wave boundaries: take pending items from the earliest incomplete wave only.
    if pending:
        active_wave = _wave_index(pending[0].seed_id)
        wave_pending = [item for item in pending if _wave_index(item.seed_id) == active_wave]
    else:
        active_wave = None
        wave_pending = []

    n = wave_size(spent, len(pending), len(wave_pending), summary, awaiting, duplicates, tripped_stop=tripped_stop)

    # Determine stop reason; terminal stops are never cleared once tripped.
    computed_terminal = (
        "duplicate_limit"
        if duplicates * 10 > len(attempts)
        else "track_targets_met"
        if summary["track_minimum_met"]
        else "exhausted"
        if not pending
        else "verification_reserve"
        if (not awaiting and n == 0)
        else None
    )
    stop_reason = tripped_stop or computed_terminal or ("review_pending" if awaiting else None)

    report = {
        "batch_id": 6,
        "catalog_sha256": CATALOG_SHA256,
        "approved_117_ids_sha256": APPROVED_117_IDS_SHA256,
        "skipped_seed_ids": sorted(SKIP_SEED_IDS),
        "attempted": len(attempts),
        "remaining": len(pending),
        "active_wave": active_wave,
        "statuses": dict(Counter(r["status"] for r in attempts)),
        "calls": dict(Counter(c["role"] for c in calls)),
        "blind_passes": sum(bool(r["independently_verified"]) for r in attempts),
        "reviewed_passes": sum(r["decision"] == "accept" for r in b6_reviews),
        "awaiting_review": sorted(awaiting),
        "reviewed_inventory": summary,
        "increment_usd": round(spent - START, 9),
        "cumulative_usd": round(spent, 9),
        "ceiling_usd": CAP,
        "next_wave": n,
        "stop_reason": stop_reason,
        "tripped_stop": tripped_stop or computed_terminal,
        "duplicate_rate": round(duplicates / max(len(attempts), 1), 6),
    }
    return report, awaiting, wave_pending[:n], pairs["sft"]


def generate(base: Path, wave: list[Any], rows: list[dict[str, Any]]) -> None:
    """Execute one authorized Flash-only Batch 6 dispatch with blind verification and zero repairs/Pro calls."""
    if not wave:
        raise ValueError("No authorized Batch 6 work remaining or candidate review required")
    if any(item.seed_id in SKIP_SEED_IDS or item.batch_id != 6 or item.model != "deepseek-flash" for item in wave):
        raise ValueError("Invalid or skipped item in Batch 6 dispatch")
    safe, reason = is_off_peak_utc()
    if not safe:
        raise ValueError(reason)
    version = swift_version(image=IMAGE, backend="docker")
    if "Swift version 6.4" not in version:
        raise ValueError(version)

    public, prior, current = HeldOutDedup(), load_prior_v3_index(), CorpusDedupIndex()
    for row in rows:
        current.add_record(row, label=row["id"])

    client = _Batch4Client(
        max_budget_usd=CAP,
        off_peak_only=True,
        budget_state_path=base / "r4_budget_state.json",
        call_log_path=base / "r4_call_log.jsonl",
    )
    balance = client.get_balance()
    if not balance.get("is_available") or not any(
        item["currency"] == "USD" and float(item["total_balance"]) >= CAP - client.usage.usd_spent
        for item in balance.get("balance_infos", [])
    ):
        raise ValueError("Insufficient available balance")
    client.check_gates(additional_reserve_usd=len(wave) * BATCH4_ROOT_RESERVE)
    print(version, reason, "funds verified, roots:", len(wave), flush=True)

    lock = threading.Lock()
    with CompilePool(workers=4, image=IMAGE) as pool, ThreadPoolExecutor(max_workers=6) as executor:
        with (base / MARKER).open("x", encoding="utf-8") as f:
            json.dump([item.seed_id for item in wave], f)
        futures = [
            executor.submit(
                process_one_r4_queue_item,
                item,
                client,
                pool,
                public,
                prior,
                current,
                lock,
                max_repairs=0,
                fallback_pro_to_flash=False,
            )
            for item in wave
        ]
        try:
            for future in as_completed(futures):
                row = future.result()
                if row["status"] == "pass":
                    for kind in ("sft", "rl"):
                        append(base / f"r4_continuation_{kind}.jsonl", row.pop(kind))
                    row.pop("repair_pair")
                append(base / "r4_continuation_state.jsonl", row)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    reconcile_continuation(base, base / BATCH6_QUEUE, save=True)
    (base / MARKER).rename(base / f"r4_batch6_wave_{wave[0].seed_id}.json")


def review(base: Path, awaiting: dict[str, dict[str, Any]], plan: dict[str, list[str]]) -> None:
    """Run two isolated Docker boundary assertions per awaiting candidate. Never change source tests."""
    if not awaiting or set(plan) != set(awaiting):
        raise ValueError("Supply one disposition for every awaiting Batch 6 row")
    with CompilePool(workers=2, image=IMAGE) as pool:
        for key, row in sorted(awaiting.items()):
            note, probe = plan[key]
            if not note.strip():
                raise ValueError(f"Missing contract review note for {key}")
            status = "contract_rejected"
            if probe:
                norm = lambda s: re.sub(r"\s+", "", s)
                if not probe.startswith("assert(") or norm(probe) in norm(row["tests"]):
                    raise ValueError(f"Expected a fresh boundary assertion for {key}")
                _, status, _ = verify_in_docker_deterministic(
                    pool, row["context"], extract_code(row["assistant"]), probe, determinism_runs=2
                )
                if "compile_error" in status:
                    raise ValueError(f"Check diagnostic syntax for {key}")
            decision = "accept" if status == "pass" and row["independently_verified"] else "exclude"
            append(
                base / REVIEW,
                {
                    "id": key,
                    "family_id": row["family_id"],
                    "source_sha256": fingerprint(row),
                    "note": note,
                    "probe": probe,
                    "status": status,
                    "runs": 2 if status == "pass" else None,
                    "decision": decision,
                },
            )
            print(key, status, decision, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--authorize-paid-batch6-wave", action="store_true")
    mode.add_argument("--review", type=Path)
    mode.add_argument("--stage", action="store_true")
    args = parser.parse_args()

    with (BASE / "r4_call_log.jsonl").open("rb") as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage:
            verify_checkpoint5_base(BASE)
            batch6_queue(BASE, stage=True)
        result, awaiting, wave, rows = inspect(BASE)
        if result["tripped_stop"] in TERMINAL_STOPS:
            _record_tripped_stop(BASE, result["tripped_stop"], result)
        print(json.dumps(result), flush=True)
        if args.authorize_paid_batch6_wave:
            generate(BASE, wave, rows)
        elif args.review:
            review(BASE, awaiting, read(args.review))
        else:
            return
        result, *_ = inspect(BASE)
        if result["tripped_stop"] in TERMINAL_STOPS:
            _record_tripped_stop(BASE, result["tripped_stop"], result)
        (BASE / "r4_batch6_report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
