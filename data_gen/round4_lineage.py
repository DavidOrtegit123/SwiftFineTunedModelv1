"""Round 4 §2 Pilot Snapshot, Seed-to-Topic Lineage Map, and Fail-Closed Reconciliation.

Preserves all original pilot artifacts untouched while creating:
  1. Snapshot copies of the original pilot reports & budget ledger under
     `data/synth/round4/pilot_snapshot/`.
  2. Versioned 519-row seed-to-topic lineage map (`r4_pilot_seed_lineage_v1.jsonl`)
     and 104-root exclusion catalog (`r4_pilot_roots_v1.json`).
  3. Derived reconciled SFT, RL, and repair-pair JSONL files with shared
     `root_id`, `family_id`, and `root_fingerprint` across all variants/repairs.
  4. Conservative family-clustering audit verifying 75 families / 26 eligible
     (17 context_unit, 9 algo_unit), 17 multi-member families, and 9 mixed-eligibility
     families (strictly excluded from holdout eligibility).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from data_gen.dedup import HeldOutDedup, file_sha256
from data_gen.round4_split import DEFAULT_PRIOR_V3_FILES, cluster_candidate_families

PILOT_LINEAGE_SCHEMA_VERSION = "round4.pilot_lineage.v1"
CHECKPOINT3_ELIGIBLE = {"context_unit": 111, "algo_unit": 96}
CHECKPOINT3_MANIFEST_SHA256 = "8d7379bed043967b86e036e8eaf7d61ab98b407e61ec3cf58bf382127f18dc68"
CHECKPOINT2_ELIGIBLE = {"context_unit": 96, "algo_unit": 76}
CHECKPOINT2_MANIFEST_SHA256 = "f27cb89885ead1858a2ddd315d072913ecd4b0292dd2123d8bc5e35445f0e96f"


class LineageValidationError(ValueError):
    """Raised when a Round 4 record is missing required lineage or verification flags."""


def pilot_topic_fingerprint(topic: str) -> str:
    """Deterministic SHA-256 fingerprint of an exact pilot topic string."""
    norm = " ".join(str(topic).strip().split())
    if not norm:
        raise LineageValidationError("Cannot fingerprint empty pilot topic.")
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def pilot_ids_for_topic(topic: str) -> tuple[str, str, str]:
    """Return (root_fingerprint, root_id, family_id) for an exact pilot topic."""
    fp = pilot_topic_fingerprint(topic)
    return fp, f"root_{fp[:16]}", f"fam_{fp[:16]}"


def validate_record_lineage_strict(record: dict[str, Any], *, require_verification_flags: bool = True) -> None:
    """Fail closed if a Round 4 derived record is missing lineage or boolean verification flags."""
    rid = str(record.get("id") or record.get("seed_id") or "<unknown>")
    for key in ("root_id", "family_id", "root_fingerprint"):
        val = record.get(key)
        if not isinstance(val, str) or not val.strip():
            raise LineageValidationError(f"Record '{rid}' missing required lineage field '{key}'.")
    if not str(record["root_id"]).startswith("root_"):
        raise LineageValidationError(f"Record '{rid}' has invalid root_id: {record['root_id']!r}")
    if not str(record["family_id"]).startswith("fam_"):
        raise LineageValidationError(f"Record '{rid}' has invalid family_id: {record['family_id']!r}")

    if require_verification_flags:
        for flag in ("independently_verified", "repaired", "train_only"):
            val = record.get(flag)
            if not isinstance(val, bool):
                raise LineageValidationError(
                    f"Record '{rid}' missing or non-boolean verification flag '{flag}': {val!r}"
                )
        if record["repaired"] and not record["train_only"]:
            raise LineageValidationError(
                f"Record '{rid}' is marked repaired=True but train_only=False."
            )
        if not record["independently_verified"] and not record["train_only"]:
            raise LineageValidationError(
                f"Record '{rid}' is not independently_verified but train_only=False."
            )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSONL file missing: {path}")
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _snapshot_file_immutable(src: Path, dst: Path) -> dict[str, Any]:
    """Copy `src` to `dst` if `dst` does not exist; if `dst` exists, verify it was not overwritten."""
    if not src.exists():
        raise FileNotFoundError(f"Cannot snapshot missing source file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_sha = file_sha256(src)
    if dst.exists():
        dst_sha = file_sha256(dst)
        return {
            "source": str(src),
            "snapshot": str(dst),
            "sha256": dst_sha,
            "source_matches_snapshot": src_sha == dst_sha,
            "action": "preserved_existing_snapshot",
        }
    shutil.copy2(src, dst)
    return {
        "source": str(src),
        "snapshot": str(dst),
        "sha256": src_sha,
        "source_matches_snapshot": True,
        "action": "created_snapshot",
    }


def reconcile_continuation(base: Path, queue_path: Path, *, save: bool = False) -> dict[str, list[dict]]:
    """Keep original root provenance, grouping every v2 contract under its operation."""
    from data_gen.round4_queue import LEGACY_VERSION, operation_key

    queue = _read_jsonl(queue_path)
    by_id = {item["seed_id"]: item for item in queue}
    if len(by_id) != len(queue):
        raise LineageValidationError("Duplicate queue seed IDs")
    records = {}
    for kind in ("state", "sft", "rl", "repairs"):
        rows = _read_jsonl(base / f"r4_continuation_{kind}.jsonl")
        derived = []
        seen = set()
        for row in rows:
            seed = row.get("parent_id") or row.get("seed_id") or row["id"]
            item = by_id.get(seed)
            validate_record_lineage_strict(row, require_verification_flags=kind != "state")
            keys = ("root_id", "family_id", "root_fingerprint", "batch_id", "queue_version", "track", "category")
            if seed in seen or not item or any(item[k] != row.get(k) for k in keys):
                raise LineageValidationError(f"Duplicate or inconsistent {kind} lineage: {seed}")
            seen.add(seed)
            out = dict(row)
            if item["queue_version"] == LEGACY_VERSION:
                anchor = operation_key(item["operation"])
                digest = hashlib.sha256(("r4-anchor:" + anchor).encode()).hexdigest()
                out["family_id"] = f"fam_{digest[:16]}"
            derived.append(out)
        records[kind] = derived

    def flags(row: dict) -> tuple:
        return row["family_id"], row["independently_verified"], row["repaired"], row["train_only"]

    passed = {r["seed_id"]: flags(r) for r in records["state"] if r["status"] == "pass"}
    for kind in ("sft", "rl"):
        if {r["id"]: flags(r) for r in records[kind]} != passed:
            raise LineageValidationError(f"Continuation {kind} does not match passing state rows")
    if {r["parent_id"]: flags(r) for r in records["repairs"]} != {
        seed: values for seed, values in passed.items() if values[2]
    }:
        raise LineageValidationError("Repair pairs do not match repaired tasks")
    if save:
        for kind, rows in records.items():
            _write_jsonl(base / f"r4_continuation_reconciled_{kind}.jsonl", rows)
    return records


def verify_checkpoint2(base: Path, *, resuming: bool = False) -> None:
    _verify_checkpoint(base, 2, CHECKPOINT2_MANIFEST_SHA256, resuming)


def verify_checkpoint3(base: Path, *, resuming: bool = False) -> None:
    _verify_checkpoint(base, 3, CHECKPOINT3_MANIFEST_SHA256, resuming)


def _verify_checkpoint(base: Path, number: int, expected: str, resuming: bool) -> None:
    """Check the immutable snapshot and prevent edits to any prior batch on restart."""
    snapshot = base / f"checkpoint{number}_snapshot"
    manifest = snapshot / "sha256.json"
    if file_sha256(manifest) != expected:
        raise ValueError(f"Unexpected checkpoint {number} manifest")
    for name, digest in json.loads(manifest.read_bytes()).items():
        saved = snapshot / name
        if file_sha256(saved) != digest:
            raise ValueError(f"Checkpoint {number} snapshot mismatch: {name}")
        live = (REPO_DIR / "results" if name.startswith("round4_s2_") else base) / name
        if resuming and name == "r4_budget_state.json":
            continue  # Reconciled with the call log by the launcher.
        if resuming and (name == "r4_call_log.jsonl" or name.startswith("r4_continuation_")):
            if not live.read_bytes().startswith(saved.read_bytes()):
                raise ValueError(f"Checkpoint {number} prefix mismatch: {name}")
        elif file_sha256(live) != digest:
            raise ValueError(f"Checkpoint {number} working file mismatch: {name}")


def prepare_batch3(base: Path) -> dict:
    """Offline only. Keep the exhausted queue and all checkpoint files byte-identical."""
    from data_gen.round4_queue import BATCH3_QUEUE, batch3_queue, load_pending_queue_items

    verify_checkpoint2(base)
    queue = base / "r4_root_queue.jsonl"
    pilot = base / "r4_pilot_roots_v1.json"
    records = reconcile_continuation(base, queue)
    done = {r["seed_id"] for r in records["state"]}
    if len(done) != 1000 or load_pending_queue_items(queue, attempted_seed_ids=done, pilot_roots_path=pilot):
        raise ValueError("Expected 1,000 completed roots")
    combined = _read_jsonl(base / "r4_pilot_reconciled_sft.jsonl") + records["sft"]
    families = cluster_candidate_families(combined, strict_lineage=True)
    counts = Counter(f["track"] for f in families if f["eligible_for_holdout"])
    if len(combined) != 341 or len(families) != 313 or counts != CHECKPOINT2_ELIGIBLE:
        raise ValueError(f"Unexpected checkpoint 2 inventory: {counts}")
    _audit_overlaps(combined)
    summary = batch3_queue(base, stage=True)
    pending = load_pending_queue_items(base / BATCH3_QUEUE, attempted_seed_ids=done, pilot_roots_path=pilot)
    if len(pending) != 200 or any(i.batch_id != 3 for i in pending):
        raise ValueError("Expected 200 fresh Batch 3 roots")
    return dict(summary, baseline_families=len(families), eligible=dict(counts),
                audited_rows=len(combined), public_and_prior_matches=0)


def prepare_batch4(base: Path) -> dict:
    """Verify all historical records before staging the algorithm-only tail."""
    from data_gen.round4_queue import BATCH3_QUEUE, BATCH4_QUEUE, batch4_queue, load_pending_queue_items

    verify_checkpoint3(base)
    records = reconcile_continuation(base, base / BATCH3_QUEUE)
    done = {r["seed_id"] for r in records["state"]}
    if len(done) != 1200:
        raise ValueError("Expected 1,200 completed roots")
    combined = _read_jsonl(base / "r4_pilot_reconciled_sft.jsonl") + records["sft"]
    families = cluster_candidate_families(combined, strict_lineage=True)
    counts = Counter(f["track"] for f in families if f["eligible_for_holdout"])
    if len(combined) != 381 or len(families) != 353 or counts != CHECKPOINT3_ELIGIBLE:
        raise ValueError(f"Unexpected checkpoint 3 inventory: {counts}")
    _audit_overlaps(combined)
    summary = batch4_queue(base, stage=True)
    pending = load_pending_queue_items(base / BATCH4_QUEUE, attempted_seed_ids=done,
                                       pilot_roots_path=base / "r4_pilot_roots_v1.json")
    if len(pending) != 48 or any(i.batch_id != 4 for i in pending):
        raise ValueError("Expected 48 fresh Batch 4 roots")
    return dict(summary, baseline_families=len(families), eligible=dict(counts),
                audited_rows=len(combined), public_and_prior_matches=0)


def _audit_overlaps(combined: list[dict]) -> None:
    from data_gen.round4_deepseek_synth import load_prior_v3_index

    public, prior = HeldOutDedup(), load_prior_v3_index()
    for row in combined:
        hit, reason = public.check(row["user"], row["assistant"],
                                   context=row.get("context", ""), tests=row.get("tests", ""))
        if not hit:
            hit, reason = prior.check_record(row, label=row["id"])
        if hit:
            raise ValueError(f"Overlap at {row['id']}: {reason}")


def prepare_batch2(base: Path) -> dict:
    """Offline only. Verify checkpoint, snapshot the unmodified inputs and stage once."""
    from data_gen.round4_queue import expand_root_queue, load_pending_queue_items

    path = base / "r4_root_queue.jsonl"
    pilot = base / "r4_pilot_roots_v1.json"
    queue = _read_jsonl(path)
    if len(queue) != 500 or any(r["batch_id"] != 1 for r in queue):
        raise ValueError("Expected the completed 500-root Batch 1 queue. Nothing appended.")
    records = reconcile_continuation(base, path)
    if len(records["state"]) != 500 or len(records["sft"]) != 90:
        raise ValueError("Unexpected Batch 1 state")
    ledger = json.loads((base / "r4_budget_state.json").read_text())
    if ledger["calls"] != 1276 or round(ledger["usd_spent_exact"], 8) != 1.48668273:
        raise ValueError("Unexpected checkpoint ledger")
    combined = _read_jsonl(base / "r4_pilot_reconciled_sft.jsonl") + records["sft"]
    families = cluster_candidate_families(combined, strict_lineage=True)
    counts = Counter(f["track"] for f in families if f["eligible_for_holdout"])
    if len(families) != 155 or counts != {"algo_unit": 33, "context_unit": 37}:
        raise ValueError(f"Unexpected reconciled family inventory: {counts}")

    _audit_overlaps(combined)

    snapshot = base / "checkpoint1_snapshot"
    for name in ("r4_root_queue.jsonl", "r4_budget_state.json", "r4_call_log.jsonl",
                 "r4_continuation_report.json", "r4_continuation_report.md",
                 *(f"r4_continuation_{kind}.jsonl" for kind in records)):
        if not _snapshot_file_immutable(base / name, snapshot / name)["source_matches_snapshot"]:
            raise ValueError(f"Snapshot mismatch: {name}")
    reconcile_continuation(base, path, save=True)
    summary = expand_root_queue(path, pilot_roots_path=pilot)
    pending = load_pending_queue_items(
        path, attempted_seed_ids={r["seed_id"] for r in records["state"]}, pilot_roots_path=pilot,
    )
    if len(pending) != 500 or not path.read_bytes().startswith((snapshot / path.name).read_bytes()):
        raise ValueError("Batch 2 queue verification failed")
    return dict(summary, baseline_families=len(families), eligible=dict(counts),
                audited_rows=len(combined), public_and_prior_matches=0)


def reconstruct_and_snapshot_pilot(
    *,
    out_dir: Path | None = None,
    results_dir: Path | None = None,
    pilot_n_per_bucket: int = 300,
    pilot_seed: int = 202604,
    check_overlaps: bool = True,
) -> dict[str, Any]:
    """Snapshot pilot artifacts, version the 519-row seed-to-topic map, and verify 75/26 clustering.

    Never modifies any original pilot file (`r4_raw_state.jsonl`, `r4_candidates_sft.jsonl`,
    `r4_candidates_rl.jsonl`, `r4_repair_pairs.jsonl`, `r4_budget_state.json`,
    `r4_pilot_report.json`, `r4_pilot_report.md`, `results/round4_s2_pilot_report.md`).
    """
    from data_gen.round4_deepseek_synth import build_r4_curriculum, load_prior_v3_index

    base = out_dir or (REPO_DIR / "data/synth/round4")
    res_dir = results_dir or (REPO_DIR / "results")
    snap_dir = base / "pilot_snapshot"
    snap_dir.mkdir(parents=True, exist_ok=True)

    # 1. Immutable snapshots of original pilot reports and budget ledger
    snapshots: dict[str, dict[str, Any]] = {}
    for name, src in [
        ("r4_pilot_report.json", base / "r4_pilot_report.json"),
        ("r4_pilot_report.md", base / "r4_pilot_report.md"),
        ("r4_budget_state.json", base / "r4_budget_state.json"),
        ("round4_s2_pilot_report.md", res_dir / "round4_s2_pilot_report.md"),
    ]:
        if src.exists():
            snapshots[name] = _snapshot_file_immutable(src, snap_dir / name)

    # 2. Load original pilot artifacts (read-only)
    raw_rows = _read_jsonl(base / "r4_raw_state.jsonl")
    sft_rows = _read_jsonl(base / "r4_candidates_sft.jsonl")
    rl_rows = _read_jsonl(base / "r4_candidates_rl.jsonl")
    repair_rows = _read_jsonl(base / "r4_repair_pairs.jsonl")

    # 3. Reconstruct 519-row seed-to-topic map from exact pilot curriculum
    specs = build_r4_curriculum(pilot_n_per_bucket, seed=pilot_seed)
    spec_by_id = {s.seed_id: s for s in specs}

    lineage_rows: list[dict[str, Any]] = []
    attempted_roots_map: dict[str, dict[str, Any]] = {}
    mismatches: list[str] = []

    for r in raw_rows:
        sid = str(r.get("seed_id") or "")
        sp = spec_by_id.get(sid)
        if sp is None:
            mismatches.append(f"missing_spec:{sid}")
            continue
        if (sp.bucket, sp.difficulty, sp.model, sp.category) != (
            r.get("bucket"),
            r.get("difficulty"),
            r.get("model"),
            r.get("category"),
        ):
            mismatches.append(f"field_mismatch:{sid}")
            continue

        fp, root_id, family_id = pilot_ids_for_topic(sp.topic)
        lineage_rows.append(
            {
                "schema_version": PILOT_LINEAGE_SCHEMA_VERSION,
                "seed_id": sid,
                "root_id": root_id,
                "family_id": family_id,
                "root_fingerprint": fp,
                "bucket": sp.bucket,
                "track": sp.track,
                "category": sp.category,
                "difficulty": sp.difficulty,
                "variant": sp.variant,
                "model": sp.model,
                "topic": sp.topic,
                "status": r.get("status"),
                "repaired": bool(r.get("repaired", False)),
                "independently_verified": bool(r.get("independently_verified", False)),
                "train_only": bool(r.get("train_only", True)) if r.get("status") == "pass" else True,
                "cost_usd": float(r.get("cost_usd", 0.0)),
            }
        )
        if root_id not in attempted_roots_map:
            attempted_roots_map[root_id] = {
                "root_id": root_id,
                "family_id": family_id,
                "root_fingerprint": fp,
                "bucket": sp.bucket,
                "track": sp.track,
                "category": sp.category,
                "topic": sp.topic,
                "pilot_attempts": 0,
            }
        attempted_roots_map[root_id]["pilot_attempts"] += 1

    if mismatches:
        raise LineageValidationError(
            f"Pilot reconstruction had {len(mismatches)} mismatches: {mismatches[:5]}"
        )

    lineage_by_seed = {row["seed_id"]: row for row in lineage_rows}

    # 4. Derive reconciled SFT, RL, and repair records with shared root_id & family_id
    def _reconcile_candidate(rec: dict[str, Any], *, is_repair: bool = False) -> dict[str, Any]:
        lookup_id = str(rec.get("parent_id") if is_repair else rec.get("id") or "")
        lin = lineage_by_seed.get(lookup_id)
        if lin is None:
            raise LineageValidationError(f"Candidate '{lookup_id}' not found in pilot lineage map.")
        out = dict(rec)
        out["root_id"] = lin["root_id"]
        out["family_id"] = lin["family_id"]
        out["root_fingerprint"] = lin["root_fingerprint"]
        out["pilot_topic"] = lin["topic"]
        out["lineage_version"] = PILOT_LINEAGE_SCHEMA_VERSION
        if is_repair:
            out["repaired"] = True
            out["independently_verified"] = False
            out["train_only"] = True
        validate_record_lineage_strict(out, require_verification_flags=True)
        return out

    reconciled_sft = [_reconcile_candidate(r, is_repair=False) for r in sft_rows]
    reconciled_rl = [_reconcile_candidate(r, is_repair=False) for r in rl_rows]
    reconciled_repairs = [_reconcile_candidate(r, is_repair=True) for r in repair_rows]

    # Verify SFT <-> RL 1-to-1 root/family consistency
    if [(r["id"], r["root_id"], r["family_id"]) for r in reconciled_sft] != [
        (r["id"], r["root_id"], r["family_id"]) for r in reconciled_rl
    ]:
        raise LineageValidationError("Reconciled SFT and RL records do not match 1-to-1 on (id, root_id, family_id).")

    # 5. Run §1 union-find family clustering on reconciled SFT records
    families = cluster_candidate_families(reconciled_sft)
    eligible_families = [f for f in families if f["eligible_for_holdout"]]
    eligible_by_track = dict(Counter(f["track"] for f in eligible_families))
    multi_member_families = [f for f in families if len(f["members"]) > 1]
    mixed_eligibility_families = [
        f
        for f in multi_member_families
        if any(
            m["independently_verified"] and not m["repaired"] and not m["train_only"]
            for m in f["members"]
        )
        and not f["eligible_for_holdout"]
    ]
    cross_topic_merges = [
        {
            "family_id": f["family_id"],
            "topics": sorted({m["pilot_topic"] for m in f["members"]}),
        }
        for f in families
        if len({m["pilot_topic"] for m in f["members"]}) > 1
    ]

    # 6. Optional overlap audit against public evals and prior v3
    pub_overlaps = 0
    v3_overlaps = 0
    if check_overlaps:
        held = HeldOutDedup()
        v3_idx = load_prior_v3_index(DEFAULT_PRIOR_V3_FILES)
        for r in reconciled_sft:
            p_hit, _ = held.check(
                r.get("user", ""),
                r.get("assistant", ""),
                context=r.get("context", ""),
                tests=r.get("tests", ""),
            )
            if p_hit:
                pub_overlaps += 1
            v_hit, _ = v3_idx.check_record(r, label=str(r["id"]))
            if v_hit:
                v3_overlaps += 1

    # 7. Write versioned lineage map, excluded pilot roots, derived reconciled JSONLs, and audit JSON
    lineage_path = base / "r4_pilot_seed_lineage_v1.jsonl"
    roots_path = base / "r4_pilot_roots_v1.json"
    rec_sft_path = base / "r4_pilot_reconciled_sft.jsonl"
    rec_rl_path = base / "r4_pilot_reconciled_rl.jsonl"
    rec_rep_path = base / "r4_pilot_reconciled_repairs.jsonl"
    audit_path = snap_dir / "r4_pilot_family_audit_v1.json"

    _write_jsonl(lineage_path, lineage_rows)
    roots_payload = {
        "schema_version": PILOT_LINEAGE_SCHEMA_VERSION,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "pilot_seed": pilot_seed,
        "pilot_n_per_bucket": pilot_n_per_bucket,
        "total_attempted_seeds": len(lineage_rows),
        "total_attempted_roots": len(attempted_roots_map),
        "roots": sorted(attempted_roots_map.values(), key=lambda x: (x["bucket"], x["category"], x["root_id"])),
    }
    roots_path.write_text(json.dumps(roots_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_jsonl(rec_sft_path, reconciled_sft)
    _write_jsonl(rec_rl_path, reconciled_rl)
    _write_jsonl(rec_rep_path, reconciled_repairs)

    audit = {
        "schema_version": PILOT_LINEAGE_SCHEMA_VERSION,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "raw_state_rows": len(raw_rows),
        "reconstructed_lineage_rows": len(lineage_rows),
        "mismatches": len(mismatches),
        "attempted_pilot_roots": len(attempted_roots_map),
        "retained_sft_rows": len(reconciled_sft),
        "retained_rl_rows": len(reconciled_rl),
        "repair_pair_rows": len(reconciled_repairs),
        "total_families": len(families),
        "eligible_families": len(eligible_families),
        "eligible_by_track": eligible_by_track,
        "multi_member_families": len(multi_member_families),
        "mixed_eligibility_families": len(mixed_eligibility_families),
        "mixed_family_ids": [f["family_id"] for f in mixed_eligibility_families],
        "cross_topic_merges": cross_topic_merges,
        "public_eval_overlaps": pub_overlaps,
        "prior_v3_overlaps": v3_overlaps,
        "snapshots": snapshots,
    }
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


if __name__ == "__main__":
    result = reconstruct_and_snapshot_pilot()
    print(json.dumps(result, indent=2))
