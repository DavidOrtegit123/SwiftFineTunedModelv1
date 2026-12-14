"""Offline catalog validation, novelty/prompt screening, and queue builder for Round 4 §2 Batch 7 Stage 1.

Strictly $0 offline: validates 60 fresh `context_unit` operations (5 mixed waves of 12),
screens against public eval (all 3 files), v3 SFT/RL, full Round 4 (including blocked rows),
104 pilot roots, full 1,440-row queue prefix, and within-catalog near-matches, and verifies
every framed generation request stays within the 6,000-byte Flash envelope.
"""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
from typing import Any

from data_gen.dedup import CorpusDedupIndex, HeldOutDedup, file_sha256
from data_gen.round4_batch6 import BASE, BATCH6_QUEUE
from data_gen.round4_batch6_prep import _char_ngrams, _content_tokens, _jaccard
from data_gen.round4_deepseek_synth import (
    INDEPENDENT_VERIFIER_SYSTEM_PROMPT,
    load_prior_v3_index,
)
from data_gen.round4_lineage import _read_jsonl
from data_gen.round4_quality import ROOT
from data_gen.round4_quality_gate import R4_TRACK_A_SYSTEM_PROMPT
from data_gen.round4_queue import (
    QUEUE_SCHEMA_VERSION,
    R4QueueItem,
    _load_existing_queue,
    _norm_field,
    build_queue_user_prompt,
    compute_root_fingerprint,
    ids_from_fingerprint,
    load_pilot_excluded_roots,
    operation_key,
)

BATCH7_OPERATIONS = ROOT / "configs/round4_s2_batch7_operations.json"
BATCH7_WAVES = 5
BATCH7_WAVE_SIZE = 12
BATCH7_TOTAL = BATCH7_WAVES * BATCH7_WAVE_SIZE
PREFIX_LEN = 1440
MAX_FRAMED_INPUT_BYTES = 6000

BATCH7_WAVE_MIX: dict[str, int] = {
    "Protocols, Associated Types & Scope": 3,
    "Generics & Where Constraints": 2,
    "Multi-Type Domain Contexts": 1,
    "Foundation & Codable Interop": 1,
    "Optionals, Typed Errors & Value Semantics": 2,
    "Collections, Slices & Closures": 2,
    "Unicode, String.Index & Parsing": 1,
}

BUCKET_FOR_CATEGORY: dict[str, str] = {
    "Protocols, Associated Types & Scope": "ctx_decl_protocols_codable",
    "Generics & Where Constraints": "ctx_decl_protocols_codable",
    "Multi-Type Domain Contexts": "ctx_decl_protocols_codable",
    "Foundation & Codable Interop": "ctx_decl_protocols_codable",
    "Optionals, Typed Errors & Value Semantics": "ctx_idioms_concurrency",
    "Collections, Slices & Closures": "ctx_idioms_concurrency",
    "Unicode, String.Index & Parsing": "ctx_idioms_concurrency",
}

BATCH7_CONTRACT = (
    "Declare every required protocol method and init signature with exact argument labels, defaults, "
    "mutability, and throws in ===CONTEXT=== or ===TASK===. Specify exact error precedence, tie-breaking, "
    "empty-input behavior, and small bounded integer domains (avoid Double/Float and unbounded arithmetic). "
    "Do not test undeclared initializers or helpers; include assertionFailure inside every do/catch expecting throws."
)


def prompt_version_hashes() -> dict[str, str]:
    """Return pinned SHA-256 digests for the Stage 1 generation and blind-verification prompts."""
    return {
        "r4_track_a_system_prompt_sha256": hashlib.sha256(
            R4_TRACK_A_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "r4_track_a_system_prompt_bytes": str(len(R4_TRACK_A_SYSTEM_PROMPT.encode("utf-8"))),
        "independent_verifier_system_prompt_sha256": hashlib.sha256(
            INDEPENDENT_VERIFIER_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "batch7_contract_sha256": hashlib.sha256(
            BATCH7_CONTRACT.encode("utf-8")
        ).hexdigest(),
    }


def framed_gen_request_bytes(item: R4QueueItem) -> int:
    """Exact framed UTF-8 byte count checked by the Batch 7 Flash client."""
    user_msg = build_queue_user_prompt(item)
    msgs = [
        {"role": "system", "content": R4_TRACK_A_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    return sum(len(m["content"].encode("utf-8")) + 128 for m in msgs)


def validate_batch7_catalog(catalog_path: Path = BATCH7_OPERATIONS) -> list[dict[str, Any]]:
    """Validate the 60-operation Batch 7 context catalog schema, wave mix, and internal uniqueness."""
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != "round4.batch7_catalog.v1" or raw.get("track") != "context_unit":
        raise ValueError("Unexpected Batch 7 catalog schema_version or track")
    waves = raw.get("waves")
    if not isinstance(waves, list) or len(waves) != BATCH7_WAVES:
        raise ValueError(f"Expected {BATCH7_WAVES} waves, found {len(waves) if isinstance(waves, list) else 0}")

    flat: list[dict[str, Any]] = []
    seen_op_keys: set[str] = set()
    for expected_idx, wave in enumerate(waves, start=1):
        if wave.get("wave") != expected_idx:
            raise ValueError(f"Wave numbering mismatch at position {expected_idx}")
        ops = wave.get("operations")
        if not isinstance(ops, list) or len(ops) != BATCH7_WAVE_SIZE:
            raise ValueError(f"Wave {expected_idx} must contain exactly {BATCH7_WAVE_SIZE} operations")
        cat_counts = Counter(o.get("category") for o in ops)
        if dict(cat_counts) != BATCH7_WAVE_MIX:
            raise ValueError(f"Wave {expected_idx} category mix mismatch: {dict(cat_counts)}")
        struct_counts = Counter(_norm_field(o.get("input_structure", "")) for o in ops)
        if len(struct_counts) < 8 or max(struct_counts.values()) > 2:
            raise ValueError(
                f"Wave {expected_idx} lacks input_structure variety: "
                f"{len(struct_counts)} distinct, max repeat {max(struct_counts.values())}"
            )
        for entry in ops:
            category = str(entry.get("category") or "").strip()
            bucket = str(entry.get("bucket") or "").strip()
            structure = str(entry.get("input_structure") or "").strip()
            operation = str(entry.get("operation") or "").strip()
            output_kind = str(entry.get("output_kind") or "").strip()
            difficulty = str(entry.get("difficulty") or "").strip()
            if BUCKET_FOR_CATEGORY.get(category) != bucket:
                raise ValueError(f"Bucket/category mismatch in wave {expected_idx}: {bucket} / {category}")
            if not structure or not operation or not output_kind or difficulty not in ("medium", "hard"):
                raise ValueError(f"Invalid entry in wave {expected_idx}: {entry}")
            key = operation_key(operation)
            if key in seen_op_keys:
                raise ValueError(f"Duplicate operation inside Batch 7 catalog: {operation}")
            seen_op_keys.add(key)
            flat.append({
                "wave": expected_idx,
                "bucket": bucket,
                "category": category,
                "input_structure": structure,
                "operation": operation,
                "output_kind": output_kind,
                "difficulty": difficulty,
            })

    if len(flat) != BATCH7_TOTAL:
        raise ValueError(f"Expected {BATCH7_TOTAL} total operations, got {len(flat)}")
    return flat


def build_batch7_items(
    prefix_queue_path: Path,
    pilot_roots_path: Path,
    catalog_path: Path = BATCH7_OPERATIONS,
    *,
    created_utc: str = "2026-12-12T00:00:00+00:00",
) -> tuple[list[R4QueueItem], list[R4QueueItem]]:
    """Build the 60 Batch 7 context R4QueueItem rows after the unchanged 1,440-row prefix."""
    existing = _load_existing_queue(prefix_queue_path)
    if len(existing) != PREFIX_LEN:
        raise ValueError(f"Expected {PREFIX_LEN} historical queue entries, found {len(existing)}")
    if existing[0].seed_id != "r4_q2_000001" or existing[-1].seed_id != "r4_q2_001440":
        raise ValueError("Historical prefix seed_id bounds mismatch (expected 000001..001440)")

    pilot_fps, pilot_rids, pilot_topics = load_pilot_excluded_roots(pilot_roots_path)
    pilot_topic_keys = {operation_key(t) for t in pilot_topics}
    existing_fps = {item.root_fingerprint for item in existing}
    existing_rids = {item.root_id for item in existing}
    existing_fids = {item.family_id for item in existing}
    existing_sids = {item.seed_id for item in existing}
    existing_op_keys = {operation_key(item.operation) for item in existing}

    entries = validate_batch7_catalog(catalog_path)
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
            track="context_unit",
            category=entry["category"],
            operation=entry["operation"],
            input_structure=entry["input_structure"],
            behavioral_contract=BATCH7_CONTRACT,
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
        item = R4QueueItem(
            seed_id=seed_id,
            queue_version=QUEUE_SCHEMA_VERSION,
            batch_id=7,
            bucket=entry["bucket"],
            track="context_unit",
            category=entry["category"],
            operation=entry["operation"],
            input_structure=entry["input_structure"],
            behavioral_contract=BATCH7_CONTRACT,
            root_fingerprint=fp,
            root_id=rid,
            family_id=fid,
            difficulty=entry["difficulty"],
            model="deepseek-flash",
            created_utc=created_utc,
        )
        req_bytes = framed_gen_request_bytes(item)
        if req_bytes > MAX_FRAMED_INPUT_BYTES:
            raise ValueError(f"Framed generation request exceeds 6000 bytes for {seed_id}: {req_bytes}")
        new_items.append(item)

    if new_items[0].seed_id != "r4_q2_001441" or new_items[-1].seed_id != "r4_q2_001500":
        raise ValueError("Batch 7 seed_id range must be 001441..001500")
    return existing, new_items


def screen_batch7_catalog(
    base: Path = BASE,
    catalog_path: Path = BATCH7_OPERATIONS,
    *,
    token_threshold: float = 0.50,
    seq_threshold: float = 0.72,
    ngram_threshold: float = 0.50,
) -> dict[str, Any]:
    """Full offline screen: public eval, v3, full R4 (incl. blocked), pilot, 1,440 queue, self, and sizes."""
    snap6 = base / "checkpoint6_snapshot"
    prefix_path = snap6 / BATCH6_QUEUE
    pilot_path = snap6 / "r4_pilot_roots_v1.json"
    existing, new_items = build_batch7_items(prefix_path, pilot_path, catalog_path)

    _, _, pilot_topics = load_pilot_excluded_roots(pilot_path)
    heldout = HeldOutDedup()
    v3_idx = load_prior_v3_index()

    # Load ALL 403 Checkpoint 6 Round 4 SFT rows (including blocked/excluded/quarantined rows)
    r4_sft_all = (
        _read_jsonl(snap6 / "r4_pilot_reconciled_sft.jsonl")
        + _read_jsonl(snap6 / "r4_continuation_sft.jsonl")
    )
    r4_idx = CorpusDedupIndex()
    for row in r4_sft_all:
        r4_idx.add_record(row, label=row["id"])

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

    heldout_hits: list[dict[str, Any]] = []
    v3_hits: list[dict[str, Any]] = []
    r4_hits: list[dict[str, Any]] = []
    near_historical: list[dict[str, Any]] = []
    near_internal: list[dict[str, Any]] = []
    max_hist_tok = 0.0
    max_hist_seq = 0.0
    max_self_tok = 0.0
    max_self_seq = 0.0

    for item, (sid, op, toks, ngrams) in zip(new_items, new_records):
        hit, reason = heldout.check(op)
        if hit:
            heldout_hits.append({"seed_id": sid, "operation": op, "reason": reason})
        rec = {"user": op}
        v3_hit, v3_reason = v3_idx.check_record(rec, label=sid)
        if v3_hit:
            v3_hits.append({"seed_id": sid, "operation": op, "reason": v3_reason})
        r4_hit, r4_reason = r4_idx.check_record(rec, label=sid)
        if r4_hit:
            r4_hits.append({"seed_id": sid, "operation": op, "reason": r4_reason})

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

    req_sizes = [framed_gen_request_bytes(it) for it in new_items]
    ids_hash = hashlib.sha256(
        ("\n".join(it.seed_id for it in new_items) + "\n").encode("utf-8")
    ).hexdigest()

    clean = not (heldout_hits or v3_hits or r4_hits or near_historical or near_internal)
    return {
        "catalog_sha256": file_sha256(catalog_path),
        "approved_60_ids_sha256": ids_hash,
        "prompt_versions": prompt_version_hashes(),
        "new_operations": len(new_items),
        "checked_against_pilot_roots": len(pilot_topics),
        "checked_against_queued_entries": len(existing),
        "v3_entries_checked": len(v3_idx.entries),
        "r4_entries_checked": len(r4_idx.entries),
        "min_framed_gen_bytes": min(req_sizes),
        "max_framed_gen_bytes": max(req_sizes),
        "heldout_eval_hits": heldout_hits,
        "v3_prompt_hits": v3_hits,
        "r4_prompt_hits": r4_hits,
        "near_historical_matches": near_historical,
        "near_internal_matches": near_internal,
        "max_historical_token_jaccard": round(max_hist_tok, 3),
        "max_historical_seq_ratio": round(max_hist_seq, 3),
        "max_internal_token_jaccard": round(max_self_tok, 3),
        "max_internal_seq_ratio": round(max_self_seq, 3),
        "clean": clean,
    }


if __name__ == "__main__":
    res = screen_batch7_catalog()
    print(json.dumps(res, indent=2))
    if not res["clean"]:
        raise SystemExit(1)
