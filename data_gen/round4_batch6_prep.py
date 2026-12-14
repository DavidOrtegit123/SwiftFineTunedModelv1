"""Offline Checkpoint 5 audit decision layer and Batch 6 catalog dry-run.

Strictly $0 offline: never calls any API, never modifies historical queues,
snapshots, flags, source data, ledger, frozen rules, or the Batch 5 launcher,
and never stages a live queue under data/synth/round4/.
"""

from __future__ import annotations

from collections import Counter
import datetime as dt
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import tempfile
from typing import Any

from data_gen.dedup import CorpusDedupIndex, HeldOutDedup, file_sha256
from data_gen.round4_batch5 import BATCH5_QUEUE, MARKER as BATCH5_MARKER, REVIEW as BATCH5_REVIEW, fingerprint, prior_flags
from data_gen.round4_deepseek_synth import load_prior_v3_index
from data_gen.round4_lineage import _audit_overlaps, _read_jsonl, reconcile_continuation
from data_gen.round4_quality import ROOT, check_pairs, review_families
from data_gen.round4_queue import (
    BATCH4_CONTRACT,
    QUEUE_SCHEMA_VERSION,
    R4QueueItem,
    _load_existing_queue,
    _norm_field,
    compute_root_fingerprint,
    ids_from_fingerprint,
    load_pending_queue_items,
    load_pilot_excluded_roots,
    operation_key,
)
from data_gen.round4_split import cluster_candidate_families, verify_manifest_integrity
from eval.round4_eval import verify_eval_config

BASE = ROOT / "data/synth/round4"
CHECKPOINT5_MANIFEST_SHA256 = "3ccd167e2d724f52400917944d9ef6511b9339381a95111b0038360302427515"
AUDIT_EVIDENCE_SHA256 = "07332960ac258fa433d100c40b830201aeeeef502b97d68917b4d63a3d49f633"
AUDIT_DECISIONS_SHA256 = "0a5163c33f073364b9e5302644124c620aa3b062d9f38eba3fdf4164f38f0c3b"
FROZEN_MANIFEST_HASH = "86727ed20ea0d847dafd7ff5ebad733d24c7b740a0db872e4b636f82178b0c6b"
FROZEN_EVAL_CONFIG_PREFIX = "e698c8361dd3b083"

BATCH6_OPERATIONS = ROOT / "configs/round4_s2_batch6_operations.json"
REVIEWED_BATCH6_OPERATIONS = ROOT / "configs/round4_s2_batch6_operations.reviewed_fc41095a.json"
ORIGINAL_BATCH6_CATALOG_SHA256 = "8db510c7f715237d7c7ed6013a1f26228963ad4d364b761238364f279090155c"
REVIEWED_BATCH6_CATALOG_SHA256 = "fc41095a5303d378e9cfd0d346821bc5bc5ffa9272fff13ffd26d5a137208fe6"
BATCH6_WAVES = 10
BATCH6_WAVE_SIZE = 12
BATCH6_TOTAL = BATCH6_WAVES * BATCH6_WAVE_SIZE
BATCH6_WAVE_MIX = {
    "Graphs, Intervals & Scheduling Boundaries": 5,
    "Boundary & Edge-Case Arrays/Strings": 4,
    "Parsing, Stacks & Tree Boundaries": 2,
    "Numeric, Bitwise & Combinatorial Boundaries": 1,
}
BATCH6_TOTAL_MIX = {cat: count * BATCH6_WAVES for cat, count in BATCH6_WAVE_MIX.items()}
BATCH6_CONTRACT = (
    BATCH4_CONTRACT
    + ". Give explicit bounded numeric and input domains, empty-input behavior, tie rules, "
    "deterministic ordering, and error precedence. Use one standalone function with a simple "
    "Equatable return type and no ambiguous sentinels or unbounded arithmetic. Trace every "
    "small example by hand before writing its assertion"
)

# Forbidden patterns in Batch 6 operations and input_structure (no parent arrays, no ASCII/text validators).
BANNED_TEXT_RE = re.compile(
    r"\b(ascii|parent|string|strings|character|characters|letter|letters|vowel|vowels|"
    r"consonant|consonants|unicode|utf8|utf-8|hexadecimal|morse|xml|csv|json|regex|"
    r"punctuation|whitespace|delimiter|quoted|backslash|roman|trigram|substring|word|words)\b",
    re.IGNORECASE,
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "both", "by", "each", "for", "from", "given",
    "in", "into", "is", "it", "its", "of", "on", "or", "per", "that", "the", "their", "them",
    "then", "this", "to", "two", "using", "when", "where", "which", "whose", "with", "without",
    "return", "compute", "find", "count", "list", "report", "determine", "check", "whether",
}


def verify_checkpoint5_snapshot(base: Path = BASE) -> dict[str, Any]:
    """Verify all 29 partial-snapshot files, matching working copies, and audit evidence."""
    snap = base / "checkpoint5_partial_snapshot"
    manifest_path = snap / "sha256.json"
    if not manifest_path.exists() or file_sha256(manifest_path) != CHECKPOINT5_MANIFEST_SHA256:
        raise ValueError("Checkpoint 5 partial snapshot manifest missing or changed")
    manifest = json.loads(manifest_path.read_bytes())
    if len(manifest) != 29:
        raise ValueError(f"Expected 29 snapshot entries, found {len(manifest)}")
    for name, expected in manifest.items():
        snap_file = snap / name
        work_file = base / "checkpoint4_review/quality_flags.jsonl" if name == "quality_flags.jsonl" else base / name
        if not snap_file.exists() or file_sha256(snap_file) != expected:
            raise ValueError(f"Snapshot file mismatch: {name}")
        if not work_file.exists() or file_sha256(work_file) != expected:
            raise ValueError(f"Working copy mismatch against checkpoint 5 snapshot: {name}")

    evidence_path = base / "checkpoint5_audit/audit_evidence.json"
    if not evidence_path.exists() or file_sha256(evidence_path) != AUDIT_EVIDENCE_SHA256:
        raise ValueError("Checkpoint 5 audit evidence missing or changed")
    if (base / BATCH5_MARKER).exists():
        raise ValueError("Unexpected in-flight Batch 5 marker")
    return {
        "snapshot_manifest_sha256": CHECKPOINT5_MANIFEST_SHA256,
        "verified_snapshot_files": len(manifest),
        "audit_evidence_sha256": AUDIT_EVIDENCE_SHA256,
    }


def verify_frozen_rules() -> dict[str, str]:
    """Verify frozen Round 4 split manifest and eval config remain unchanged and locked."""
    rules = json.loads((ROOT / "configs/round4_split_manifest.json").read_bytes())
    config = json.loads((ROOT / "configs/round4_eval_config.json").read_bytes())
    verify_manifest_integrity(rules)
    verify_eval_config(config)
    if (
        rules["manifest_hash"] != FROZEN_MANIFEST_HASH
        or rules["eval_config"]["config_hash"] != config["config_hash"]
        or not config["config_hash"].startswith(FROZEN_EVAL_CONFIG_PREFIX)
        or not rules.get("sealed_guard", {}).get("sealed_eval_locked", False)
        or rules.get("families_frozen", True)
        or rules.get("split_counts") != {"private_dev": 0, "sealed_test": 0, "train": 0}
    ):
        raise ValueError("Frozen split manifest or eval config changed")
    return {
        "manifest_hash": rules["manifest_hash"],
        "eval_config_hash": config["config_hash"],
    }


def validate_audit_decisions(
    rows: list[dict[str, Any]],
    evidence: dict[str, Any],
    decisions: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Validate the separate audit decisions fail-closed against live rows and raw audit evidence.

    Returns (actionable_flags_for_review_families, retained_decisions).
    """
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        rid = row["id"]
        if rid in by_id:
            raise ValueError(f"Duplicate source candidate ID: {rid}")
        by_id[rid] = row

    records = evidence.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Audit evidence records missing or empty")

    evidence_by_id: dict[str, dict[str, Any]] = {}
    required_ids: set[str] = set()
    for rec in records:
        rid = rec.get("id")
        if not rid or rid in evidence_by_id:
            raise ValueError(f"Missing or duplicate audit evidence record ID: {rid}")
        source = by_id.get(rid)
        if source is None:
            raise ValueError(f"Audit evidence references unknown source record: {rid}")
        if rec.get("family_id") != source["family_id"]:
            raise ValueError(f"Audit evidence family mismatch for {rid}")
        if rec.get("source_sha256") != fingerprint(source):
            raise ValueError(f"Stale or tampered source digest in audit evidence for {rid}")
        evidence_by_id[rid] = rec
        if rec.get("classification") in ("confirmed_failure", "ambiguous_contract"):
            required_ids.add(rid)

    seen_ids: set[str] = set()
    actionable: list[dict[str, str]] = []
    retained: list[dict[str, Any]] = []
    for entry in decisions:
        rid = entry.get("id")
        if not rid or rid in seen_ids:
            raise ValueError(f"Missing or duplicate decision ID: {rid}")
        seen_ids.add(rid)
        if rid not in required_ids:
            raise ValueError(f"Unexpected decision for record outside confirmed/ambiguous audit set: {rid}")
        source = by_id[rid]
        ev = evidence_by_id[rid]
        if entry.get("family_id") != source["family_id"] or entry.get("family_id") != ev["family_id"]:
            raise ValueError(f"Decision family_id mismatch for {rid}")
        if entry.get("source_sha256") != fingerprint(source) or entry.get("source_sha256") != ev["source_sha256"]:
            raise ValueError(f"Decision source_sha256 mismatch or stale evidence for {rid}")
        if entry.get("audit_classification") != ev.get("classification"):
            raise ValueError(f"Decision audit_classification mismatch for {rid}")
        reason = str(entry.get("reason") or "").strip()
        if not reason:
            raise ValueError(f"Missing decision reason for {rid}")
        decision = entry.get("decision")
        if decision == "retain":
            if entry.get("probe_disposition") != "out_of_scope_precondition":
                raise ValueError(f"Retain decision for {rid} must mark probe out_of_scope_precondition")
            if not source.get("independently_verified") or source.get("independent_status") != "indep_pass":
                raise ValueError(f"Retained record {rid} failed original independent verification")
            retained.append(dict(entry))
        elif decision in ("exclude", "quarantine"):
            if not ev.get("reproducible") or ev.get("run1_status") != "run_nonzero" or ev.get("run2_status") != "run_nonzero":
                raise ValueError(f"Actionable decision {decision} for {rid} lacks reproducible probe failure")
            actionable.append({
                "id": rid,
                "family_id": source["family_id"],
                "decision": decision,
            })
        else:
            raise ValueError(f"Unrecognized audit decision {decision!r} for {rid}")

    missing = required_ids - seen_ids
    if missing:
        raise ValueError(f"Missing audit decisions for records: {sorted(missing)}")

    return actionable, retained


def _batch5_blocked_flags(rows: list[dict[str, Any]], reviews: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Reproduce Batch 5 per-candidate review validation and return non-accepted Batch 5 flags."""
    fresh = {r["id"]: r for r in rows if r.get("batch_id") == 5}
    checked: set[str] = set()
    for review in reviews:
        key = review["id"]
        if key in checked or key not in fresh or review["source_sha256"] != fingerprint(fresh[key]):
            raise ValueError(f"Unmatched or repeated Batch 5 boundary review for {key}")
        if review["decision"] == "accept":
            if (
                not fresh[key]["independently_verified"]
                or review["status"] != "pass"
                or not review["probe"]
                or review["runs"] != 2
            ):
                raise ValueError(f"Missing blind or boundary verification for {key}")
        elif review["decision"] != "exclude":
            raise ValueError(f"Unknown Batch 5 review decision for {key}")
        checked.add(key)
    accepted = {r["id"] for r in reviews if r["decision"] == "accept"}
    return [
        {
            "id": k,
            "family_id": fresh[k]["family_id"],
            "decision": "exclude" if k in checked else "quarantine",
        }
        for k in fresh
        if k not in accepted
    ]


def apply_audit_decisions(
    rows: list[dict[str, Any]],
    earlier_flags: list[dict[str, Any]],
    batch5_reviews: list[dict[str, Any]],
    evidence: dict[str, Any],
    decisions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Cluster full input first, preserve all earlier decisions, and apply separate audit decisions."""
    actionable, retained = validate_audit_decisions(rows, evidence, decisions)
    b5_blocked = _batch5_blocked_flags(rows, batch5_reviews)
    families = cluster_candidate_families(rows, strict_lineage=True)

    base_flags = list(earlier_flags) + b5_blocked
    _, historical = review_families(families, base_flags)
    _, confirmed_only = review_families(
        families,
        base_flags + [f for f in actionable if f["decision"] == "exclude"],
    )
    kept_families, reviewed = review_families(families, base_flags + actionable)

    # Confirm retained records are still present in kept_families and eligible.
    kept_by_id = {m["id"]: fam for fam in kept_families for m in fam["members"]}
    for ret in retained:
        fam = kept_by_id.get(ret["id"])
        if fam is None or not fam["eligible_for_holdout"]:
            raise ValueError(f"Retained record {ret['id']} is not eligible after review")

    return {
        "input_rows": len(rows),
        "input_families": len(families),
        "historical_batch5": historical,
        "confirmed_exclusions_only": confirmed_only,
        "reviewed_after_audit": reviewed,
        "actionable_decisions": actionable,
        "retained_decisions": [
            {
                "id": r["id"],
                "family_id": r["family_id"],
                "decision": r["decision"],
                "probe_disposition": r["probe_disposition"],
            }
            for r in retained
        ],
    }


def recount_checkpoint5_audit(
    base: Path = BASE,
    *,
    decisions_path: Path | None = None,
    check_overlaps: bool = True,
) -> dict[str, Any]:
    """End-to-end verified recount from Checkpoint 5 partial snapshot + separate audit decisions."""
    snap_info = verify_checkpoint5_snapshot(base)
    rules_info = verify_frozen_rules()

    dec_path = decisions_path or (base / "checkpoint5_audit/audit_decisions.jsonl")
    if not dec_path.exists():
        raise FileNotFoundError(f"Missing audit decisions file: {dec_path}")
    dec_sha = file_sha256(dec_path)
    if decisions_path is None and dec_sha != AUDIT_DECISIONS_SHA256:
        raise ValueError(f"Audit decisions file digest mismatch: {dec_sha}")

    snap = base / "checkpoint5_partial_snapshot"
    records = reconcile_continuation(base, base / BATCH5_QUEUE)
    pairs = {
        k: _read_jsonl(snap / f"r4_pilot_reconciled_{k}.jsonl") + records[k]
        for k in ("sft", "rl", "repairs")
    }
    check_pairs(**pairs)

    evidence = json.loads((base / "checkpoint5_audit/audit_evidence.json").read_bytes())
    decisions = _read_jsonl(dec_path)
    b5_reviews = _read_jsonl(base / BATCH5_REVIEW)
    earlier = prior_flags(base)

    recount = apply_audit_decisions(pairs["sft"], earlier, b5_reviews, evidence, decisions)
    if check_overlaps:
        _audit_overlaps(pairs["sft"])

    return {
        **snap_info,
        **rules_info,
        "audit_decisions_sha256": dec_sha,
        "pairs": len(pairs["sft"]),
        "repairs": len(pairs["repairs"]),
        "public_and_v3_hits": 0 if check_overlaps else None,
        **recount,
    }


# ---------------------------------------------------------------------------
# Batch 6 offline catalog validation and dry-run
# ---------------------------------------------------------------------------

def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.casefold())
        if len(tok) >= 3 and tok not in STOPWORDS
    }


def _char_ngrams(text: str, n: int = 4) -> set[str]:
    norm = re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def validate_batch6_catalog(catalog_path: Path = BATCH6_OPERATIONS) -> list[dict[str, Any]]:
    """Validate the 120-operation Batch 6 catalog schema, wave mix, domains, and internal uniqueness."""
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != "round4.batch6_catalog.v1":
        raise ValueError("Unexpected Batch 6 catalog schema_version")
    waves = raw.get("waves")
    if not isinstance(waves, list) or len(waves) != BATCH6_WAVES:
        raise ValueError(f"Expected {BATCH6_WAVES} waves, found {len(waves) if isinstance(waves, list) else 0}")

    flat: list[dict[str, Any]] = []
    seen_op_keys: set[str] = set()
    for expected_idx, wave in enumerate(waves, start=1):
        if wave.get("wave") != expected_idx:
            raise ValueError(f"Wave numbering mismatch at position {expected_idx}")
        ops = wave.get("operations")
        if not isinstance(ops, list) or len(ops) != BATCH6_WAVE_SIZE:
            raise ValueError(f"Wave {expected_idx} must contain exactly {BATCH6_WAVE_SIZE} operations")
        cat_counts = Counter(o.get("category") for o in ops)
        if dict(cat_counts) != BATCH6_WAVE_MIX:
            raise ValueError(f"Wave {expected_idx} category mix mismatch: {dict(cat_counts)}")
        struct_counts = Counter(_norm_field(o.get("input_structure", "")) for o in ops)
        if len(struct_counts) < 8 or max(struct_counts.values()) > 2:
            raise ValueError(
                f"Wave {expected_idx} lacks representation variety: "
                f"{len(struct_counts)} distinct structures, max repeat {max(struct_counts.values())}"
            )
        output_kinds = {str(o.get("output_kind") or "").strip() for o in ops}
        if "" in output_kinds or len(output_kinds) < 4:
            raise ValueError(f"Wave {expected_idx} lacks output variety: {sorted(output_kinds)}")

        for entry in ops:
            category = str(entry.get("category") or "").strip()
            structure = str(entry.get("input_structure") or "").strip()
            operation = str(entry.get("operation") or "").strip()
            output_kind = str(entry.get("output_kind") or "").strip()
            difficulty = str(entry.get("difficulty") or "").strip()
            if not structure or not operation or difficulty not in ("medium", "hard"):
                raise ValueError(f"Invalid entry in wave {expected_idx}: {entry}")
            if BANNED_TEXT_RE.search(structure) or BANNED_TEXT_RE.search(operation):
                match = BANNED_TEXT_RE.search(structure) or BANNED_TEXT_RE.search(operation)
                raise ValueError(
                    f"Banned text/parent pattern {match.group(0)!r} in wave {expected_idx}: {operation}"
                )
            key = operation_key(operation)
            if key in seen_op_keys:
                raise ValueError(f"Duplicate operation inside Batch 6 catalog: {operation}")
            seen_op_keys.add(key)
            flat.append({
                "wave": expected_idx,
                "category": category,
                "input_structure": structure,
                "operation": operation,
                "output_kind": output_kind,
                "difficulty": difficulty,
            })

    if len(flat) != BATCH6_TOTAL:
        raise ValueError(f"Expected {BATCH6_TOTAL} total operations, got {len(flat)}")
    return flat


def build_batch6_dry_run_items(
    prefix_queue_path: Path,
    pilot_roots_path: Path,
    catalog_path: Path = BATCH6_OPERATIONS,
    *,
    created_utc: str = "2026-12-11T00:00:00+00:00",
) -> tuple[list[R4QueueItem], list[R4QueueItem]]:
    """Build the 120 Batch 6 R4QueueItem rows in memory without mutating any historical file."""
    existing = _load_existing_queue(prefix_queue_path)
    if len(existing) != 1320:
        raise ValueError(f"Expected 1,320 historical queue entries, found {len(existing)}")
    if existing[0].seed_id != "r4_q2_000001" or existing[-1].seed_id != "r4_q2_001320":
        raise ValueError("Historical prefix seed_id bounds mismatch")

    pilot_fps, pilot_rids, pilot_topics = load_pilot_excluded_roots(pilot_roots_path)
    pilot_topic_keys = {operation_key(t) for t in pilot_topics}
    existing_fps = {item.root_fingerprint for item in existing}
    existing_rids = {item.root_id for item in existing}
    existing_fids = {item.family_id for item in existing}
    existing_sids = {item.seed_id for item in existing}
    existing_op_keys = {operation_key(item.operation) for item in existing}

    entries = validate_batch6_catalog(catalog_path)
    new_items: list[R4QueueItem] = []
    seen_new_fps: set[str] = set()
    seen_new_rids: set[str] = set()

    for offset, entry in enumerate(entries, start=1):
        seq = len(existing) + offset
        seed_id = f"r4_q2_{seq:06d}"
        if seed_id in existing_sids:
            raise ValueError(f"Seed ID collision: {seed_id}")
        op_key = operation_key(entry["operation"])
        if op_key in pilot_topic_keys:
            raise ValueError(f"Operation collides with pilot root: {entry['operation']}")
        if op_key in existing_op_keys:
            raise ValueError(f"Operation collides with historical queue: {entry['operation']}")
        fp = compute_root_fingerprint(
            track="algo_unit",
            category=entry["category"],
            operation=entry["operation"],
            input_structure=entry["input_structure"],
            behavioral_contract=BATCH6_CONTRACT,
        )
        rid, fid = ids_from_fingerprint(fp)
        if (
            fp in pilot_fps
            or rid in pilot_rids
            or fp in existing_fps
            or rid in existing_rids
            or fid in existing_fids
            or fp in seen_new_fps
            or rid in seen_new_rids
        ):
            raise ValueError(f"Fingerprint or ID collision for {seed_id}: {entry['operation']}")
        seen_new_fps.add(fp)
        seen_new_rids.add(rid)
        new_items.append(
            R4QueueItem(
                seed_id=seed_id,
                queue_version=QUEUE_SCHEMA_VERSION,
                batch_id=6,
                bucket="algo_boundaries",
                track="algo_unit",
                category=entry["category"],
                operation=entry["operation"],
                input_structure=entry["input_structure"],
                behavioral_contract=BATCH6_CONTRACT,
                root_fingerprint=fp,
                root_id=rid,
                family_id=fid,
                difficulty=entry["difficulty"],
                model="deepseek-flash",
                created_utc=created_utc,
            )
        )

    if new_items[0].seed_id != "r4_q2_001321" or new_items[-1].seed_id != "r4_q2_001440":
        raise ValueError("Batch 6 seed_id suffix range must be 001321..001440")
    return existing, new_items


def audit_batch6_novelty(
    existing: list[R4QueueItem],
    new_items: list[R4QueueItem],
    pilot_roots_path: Path,
    *,
    token_threshold: float = 0.50,
    seq_threshold: float = 0.72,
    ngram_threshold: float = 0.50,
) -> dict[str, Any]:
    """Check semantic near-matches against 104 pilot roots, 1,320 queued items, self, and held-out eval."""
    _, _, pilot_topics = load_pilot_excluded_roots(pilot_roots_path)
    heldout = HeldOutDedup()

    hist_records: list[tuple[str, str, set[str], set[str]]] = []
    for idx, topic in enumerate(pilot_topics, start=1):
        hist_records.append((f"pilot_{idx:03d}", topic, _content_tokens(topic), _char_ngrams(topic)))
    for item in existing:
        op = item.operation
        hist_records.append((item.seed_id, op, _content_tokens(op), _char_ngrams(op)))

    new_records = [
        (item.seed_id, item.operation, _content_tokens(item.operation), _char_ngrams(item.operation))
        for item in new_items
    ]

    near_historical: list[dict[str, Any]] = []
    near_internal: list[dict[str, Any]] = []
    heldout_hits: list[dict[str, Any]] = []
    max_hist_tok = 0.0
    max_hist_seq = 0.0
    max_self_tok = 0.0
    max_self_seq = 0.0

    for sid, op, toks, ngrams in new_records:
        hit, reason = heldout.check(op)
        if hit:
            heldout_hits.append({"seed_id": sid, "operation": op, "reason": reason})
        for ref_id, ref_op, ref_toks, ref_ngrams in hist_records:
            tj = _jaccard(toks, ref_toks)
            nj = _jaccard(ngrams, ref_ngrams)
            sr = SequenceMatcher(None, op.casefold(), ref_op.casefold()).ratio()
            if tj > max_hist_tok:
                max_hist_tok = tj
            if sr > max_hist_seq:
                max_hist_seq = sr
            if tj >= token_threshold or sr >= seq_threshold or nj >= ngram_threshold:
                near_historical.append({
                    "seed_id": sid,
                    "operation": op,
                    "match_id": ref_id,
                    "match_operation": ref_op,
                    "token_jaccard": round(tj, 3),
                    "ngram_jaccard": round(nj, 3),
                    "seq_ratio": round(sr, 3),
                })

    for i in range(len(new_records)):
        sid_a, op_a, toks_a, ngrams_a = new_records[i]
        for j in range(i + 1, len(new_records)):
            sid_b, op_b, toks_b, ngrams_b = new_records[j]
            tj = _jaccard(toks_a, toks_b)
            nj = _jaccard(ngrams_a, ngrams_b)
            sr = SequenceMatcher(None, op_a.casefold(), op_b.casefold()).ratio()
            if tj > max_self_tok:
                max_self_tok = tj
            if sr > max_self_seq:
                max_self_seq = sr
            if tj >= token_threshold or sr >= seq_threshold or nj >= ngram_threshold:
                near_internal.append({
                    "seed_a": sid_a,
                    "op_a": op_a,
                    "seed_b": sid_b,
                    "op_b": op_b,
                    "token_jaccard": round(tj, 3),
                    "ngram_jaccard": round(nj, 3),
                    "seq_ratio": round(sr, 3),
                })

    return {
        "checked_against_pilot_roots": len(pilot_topics),
        "checked_against_queued_entries": len(existing),
        "new_operations": len(new_items),
        "heldout_eval_hits": heldout_hits,
        "near_historical_matches": near_historical,
        "near_internal_matches": near_internal,
        "max_historical_token_jaccard": round(max_hist_tok, 3),
        "max_historical_seq_ratio": round(max_hist_seq, 3),
        "max_internal_token_jaccard": round(max_self_tok, 3),
        "max_internal_seq_ratio": round(max_self_seq, 3),
        "clean": not (heldout_hits or near_historical or near_internal),
    }


def screen_operations_against_prompt_indexes(
    new_items: list[R4QueueItem],
    base: Path = BASE,
    *,
    v3_index: CorpusDedupIndex | None = None,
    r4_index: CorpusDedupIndex | None = None,
) -> dict[str, Any]:
    """Screen proposed operation descriptions against full v3 SFT/RL and reconciled Round 4 prompt indexes."""
    v3_idx = v3_index if v3_index is not None else load_prior_v3_index()
    if r4_index is not None:
        r4_idx = r4_index
    else:
        snap = base / "checkpoint5_partial_snapshot"
        records = reconcile_continuation(base, base / BATCH5_QUEUE)
        r4_sft = _read_jsonl(snap / "r4_pilot_reconciled_sft.jsonl") + records["sft"]
        r4_idx = CorpusDedupIndex()
        for row in r4_sft:
            r4_idx.add_record(row, label=row["id"])

    v3_hits: list[dict[str, str]] = []
    r4_hits: list[dict[str, str]] = []
    for item in new_items:
        rec = {"user": item.operation}
        v3_hit, v3_reason = v3_idx.check_record(rec, label=item.seed_id)
        if v3_hit:
            v3_hits.append({
                "seed_id": item.seed_id,
                "operation": item.operation,
                "reason": v3_reason,
            })
        r4_hit, r4_reason = r4_idx.check_record(rec, label=item.seed_id)
        if r4_hit:
            r4_hits.append({
                "seed_id": item.seed_id,
                "operation": item.operation,
                "reason": r4_reason,
            })

    return {
        "v3_entries_checked": len(v3_idx.entries),
        "r4_entries_checked": len(r4_idx.entries),
        "v3_prompt_hits": v3_hits,
        "r4_prompt_hits": r4_hits,
        "clean": not (v3_hits or r4_hits),
    }


def dry_run_batch6_queue(
    base: Path = BASE,
    catalog_path: Path = BATCH6_OPERATIONS,
    *,
    block_on_prompt_hits: bool = True,
) -> dict[str, Any]:
    """Dry-run Batch 6 staging in a temporary directory; never writes under data/synth/round4/."""
    prefix_path = base / "checkpoint5_partial_snapshot" / BATCH5_QUEUE
    pilot_roots_path = base / "checkpoint5_partial_snapshot/r4_pilot_roots_v1.json"
    existing, new_items = build_batch6_dry_run_items(prefix_path, pilot_roots_path, catalog_path)
    novelty = audit_batch6_novelty(existing, new_items, pilot_roots_path)
    prompt_screen = screen_operations_against_prompt_indexes(new_items, base=base)
    novelty["v3_entries_checked"] = prompt_screen["v3_entries_checked"]
    novelty["r4_entries_checked"] = prompt_screen["r4_entries_checked"]
    novelty["v3_prompt_hits"] = prompt_screen["v3_prompt_hits"]
    novelty["r4_prompt_hits"] = prompt_screen["r4_prompt_hits"]
    novelty["clean"] = bool(novelty["clean"] and prompt_screen["clean"])

    if block_on_prompt_hits and not prompt_screen["clean"]:
        summary = [
            f"{h['seed_id']} ({h['reason']})"
            for h in prompt_screen["v3_prompt_hits"] + prompt_screen["r4_prompt_hits"]
        ]
        raise ValueError(f"Unresolved v3/Round 4 prompt overlap hits: {', '.join(summary)}")

    # Verify prefix preservation and zero historical replay using a temporary queue file.
    prefix_bytes = prefix_path.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_queue = Path(tmp) / "r4_batch6_dry_run_queue.jsonl"
        tail = "".join(json.dumps(item.to_dict(), ensure_ascii=False) + "\n" for item in new_items)
        tmp_queue.write_bytes(prefix_bytes + tail.encode("utf-8"))
        if not tmp_queue.read_bytes().startswith(prefix_bytes):
            raise ValueError("Dry-run queue did not preserve exact 1,320-row prefix bytes")

        # All 1,320 historical seeds (attempted + 26 retired Batch 4 + 48 untouched Batch 5) are excluded.
        all_historical_seeds = {item.seed_id for item in existing}
        pending = load_pending_queue_items(
            tmp_queue,
            attempted_seed_ids=all_historical_seeds,
            pilot_roots_path=pilot_roots_path,
        )
        if [i.seed_id for i in pending] != [i.seed_id for i in new_items]:
            raise ValueError("Pending Batch 6 dry-run order or membership mismatch")

    return {
        "catalog_path": str(catalog_path.relative_to(ROOT)) if catalog_path.is_relative_to(ROOT) else str(catalog_path),
        "catalog_sha256": file_sha256(catalog_path),
        "reference_original_catalog_sha256": ORIGINAL_BATCH6_CATALOG_SHA256,
        "reference_reviewed_catalog_sha256": REVIEWED_BATCH6_CATALOG_SHA256,
        "preserved_reviewed_catalog_sha256": (
            file_sha256(REVIEWED_BATCH6_OPERATIONS) if REVIEWED_BATCH6_OPERATIONS.exists() else None
        ),
        "prefix_rows": len(existing),
        "retired_batch4_preserved": 26,
        "untouched_batch5_preserved": 48,
        "new_rows": len(new_items),
        "total_dry_run_rows": len(existing) + len(new_items),
        "seed_id_range": [new_items[0].seed_id, new_items[-1].seed_id],
        "by_category": dict(Counter(i.category for i in new_items)),
        "by_difficulty": dict(Counter(i.difficulty for i in new_items)),
        "by_model": dict(Counter(i.model for i in new_items)),
        "distinct_input_structures": len({_norm_field(i.input_structure) for i in new_items}),
        "novelty": novelty,
    }


def main() -> None:
    recount = recount_checkpoint5_audit(BASE, check_overlaps=True)
    dry_run = dry_run_batch6_queue(BASE, BATCH6_OPERATIONS) if BATCH6_OPERATIONS.exists() else None
    print(json.dumps({"recount": recount, "batch6_dry_run": dry_run}, indent=2))


if __name__ == "__main__":
    main()
