"""Offline catalog validation, novelty/prompt screening, and queue builder for Round 4 §2 Batch 9.

Strictly $0 offline:
- Validates 60 fresh context-only operations (5 waves of 12).
- Exact per-wave mix across all 8 context categories:
  2 Generics, 2 Protocols, 2 Unicode, 2 Collections,
  1 Optionals, 1 Foundation, 1 Multi-Type, 1 Deterministic Concurrency.
- Appends fresh IDs (`r4_q2_001621`..`r4_q2_001680`) after the unchanged 1,620-row Batch 8 queue prefix.
- Screens against all public eval files (3 files), full v3 SFT/RL, ALL 434 Round 4 rows (including blocked),
  104 pilot roots, full 1,620-row queue prefix, and within-catalog near-matches.
- Verifies every framed generation request stays within the 6,000-byte Flash envelope and computes
  exact worst-case prompt token bounds shared with `validate_raw_usage`.
- Pins Track A revised prompt, blind verifier prompt, Batch 9 context contract, and quality-gate module hash.
"""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from data_gen.dedup import CorpusDedupIndex, HeldOutDedup, file_sha256
from data_gen.deepseek_client import (
    framed_input_bytes,
    max_prompt_tokens_bound,
)
from data_gen.round4_batch6 import BASE
from data_gen.round4_batch6_prep import _char_ngrams, _content_tokens, _jaccard
from data_gen.round4_batch7 import SFT_FILE as B7_SFT_FILE
from data_gen.round4_batch8 import BATCH8_QUEUE, SFT_FILE as B8_SFT_FILE
from data_gen.round4_batch8_prep import BUCKET_FOR_CATEGORY, MAX_FRAMED_INPUT_BYTES
from data_gen.round4_deepseek_synth import (
    DEFAULT_PRIOR_V3_FILES,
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

BATCH9_OPERATIONS = ROOT / "configs/round4_s2_batch9_operations.json"
BATCH9_WAVES = 5
BATCH9_WAVE_SIZE = 12
BATCH9_TOTAL = BATCH9_WAVES * BATCH9_WAVE_SIZE  # 60
PREFIX_LEN = 1620

CONTEXT_WAVE_MIX: dict[str, int] = {
    "Generics & Where Constraints": 2,
    "Protocols, Associated Types & Scope": 2,
    "Unicode, String.Index & Parsing": 2,
    "Collections, Slices & Closures": 2,
    "Optionals, Typed Errors & Value Semantics": 1,
    "Foundation & Codable Interop": 1,
    "Multi-Type Domain Contexts": 1,
    "Deterministic Concurrency & Synchronization": 1,
}

BATCH9_CONTEXT_CONTRACT = (
    "Keep the interface small, deterministic, and value-semantic (prefer a single struct with 2-4 "
    "methods and small bounded Int domains; avoid Double/Float and elaborate state machines). "
    "Declare every required protocol method, init signature, argument label, default, mutating "
    "keyword, and throws clause explicitly in ===CONTEXT=== or ===TASK===. State exact construction "
    "validation, mutation vs non-mutating behavior, error precedence, tie-breaking, whitespace "
    "preservation (no implicit trimming unless explicitly specified), rollback on failed mutations, "
    "and all observable state on empty and populated instances. Do not test undeclared helpers; "
    "include assertionFailure inside every do/catch expecting throws."
)


def prompt_version_hashes() -> dict[str, str]:
    """Return pinned SHA-256 digests for Track A prompt, blind verifier, Batch 9 contract, and quality gate."""
    qg_path = ROOT / "data_gen/round4_quality_gate.py"
    return {
        "r4_track_a_system_prompt_sha256": hashlib.sha256(
            R4_TRACK_A_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "independent_verifier_system_prompt_sha256": hashlib.sha256(
            INDEPENDENT_VERIFIER_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "batch9_context_contract_sha256": hashlib.sha256(
            BATCH9_CONTEXT_CONTRACT.encode("utf-8")
        ).hexdigest(),
        "quality_gate_module_sha256": file_sha256(qg_path),
    }


def framed_gen_request_bytes(item: R4QueueItem) -> int:
    """Exact framed UTF-8 byte count checked by the Batch 9 Flash client."""
    user_msg = build_queue_user_prompt(item)
    msgs = [
        {"role": "system", "content": R4_TRACK_A_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    return framed_input_bytes(msgs)


def worst_case_gen_prompt_tokens(item: R4QueueItem) -> int:
    """Shared upper bound on prompt_tokens for a Batch 9 generation request."""
    user_msg = build_queue_user_prompt(item)
    msgs = [
        {"role": "system", "content": R4_TRACK_A_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    return max_prompt_tokens_bound(msgs)


def validate_batch9_catalog(catalog_path: Path = BATCH9_OPERATIONS) -> list[dict[str, Any]]:
    """Validate the 60-operation context-only Batch 9 catalog schema, wave mix, and uniqueness."""
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != "round4.batch9_catalog.v1":
        raise ValueError("Unexpected Batch 9 catalog schema_version")
    waves = raw.get("waves")
    if not isinstance(waves, list) or len(waves) != BATCH9_WAVES:
        raise ValueError(
            f"Expected {BATCH9_WAVES} waves, found {len(waves) if isinstance(waves, list) else 0}"
        )

    flat: list[dict[str, Any]] = []
    seen_op_keys: set[str] = set()

    for expected_idx, wave in enumerate(waves, start=1):
        if wave.get("wave") != expected_idx:
            raise ValueError(f"Wave numbering mismatch at position {expected_idx}")
        if wave.get("track") != "context_unit":
            raise ValueError(
                f"Wave {expected_idx} track mismatch: got {wave.get('track')!r}, expected 'context_unit'"
            )
        ops = wave.get("operations")
        if not isinstance(ops, list) or len(ops) != BATCH9_WAVE_SIZE:
            raise ValueError(f"Wave {expected_idx} must contain exactly {BATCH9_WAVE_SIZE} operations")

        cat_counts = Counter(o.get("category") for o in ops)
        if dict(cat_counts) != CONTEXT_WAVE_MIX:
            raise ValueError(
                f"Wave {expected_idx} context category mix mismatch: got {dict(cat_counts)}, expected {CONTEXT_WAVE_MIX}"
            )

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
            if BUCKET_FOR_CATEGORY.get(category) != bucket or not bucket.startswith("ctx_"):
                raise ValueError(f"Bucket/category mismatch in wave {expected_idx}: {bucket} / {category}")
            if not structure or not operation or not output_kind or difficulty not in ("medium", "hard"):
                raise ValueError(f"Invalid entry in wave {expected_idx}: {entry}")
            key = operation_key(operation)
            if key in seen_op_keys:
                raise ValueError(f"Duplicate operation inside Batch 9 catalog: {operation}")
            seen_op_keys.add(key)
            flat.append({
                "wave": expected_idx,
                "track": "context_unit",
                "bucket": bucket,
                "category": category,
                "input_structure": structure,
                "operation": operation,
                "output_kind": output_kind,
                "difficulty": difficulty,
            })

    if len(flat) != BATCH9_TOTAL:
        raise ValueError(f"Expected {BATCH9_TOTAL} Batch 9 operations, got {len(flat)}")
    return flat


def build_batch9_items(
    prefix_queue_path: Path,
    pilot_roots_path: Path,
    catalog_path: Path = BATCH9_OPERATIONS,
    *,
    created_utc: str = "2026-12-12T00:00:00+00:00",
) -> tuple[list[R4QueueItem], list[R4QueueItem]]:
    """Build 60 Batch 9 context_unit R4QueueItem rows after the unchanged 1,620-row Batch 8 queue prefix."""
    existing = _load_existing_queue(prefix_queue_path)
    if len(existing) != PREFIX_LEN:
        raise ValueError(f"Expected {PREFIX_LEN} historical queue entries, found {len(existing)}")
    if existing[0].seed_id != "r4_q2_000001" or existing[-1].seed_id != "r4_q2_001620":
        raise ValueError("Historical prefix seed_id bounds mismatch (expected 000001..001620)")

    pilot_fps, pilot_rids, pilot_topics = load_pilot_excluded_roots(pilot_roots_path)
    pilot_topic_keys = {operation_key(t) for t in pilot_topics}
    existing_fps = {item.root_fingerprint for item in existing}
    existing_rids = {item.root_id for item in existing}
    existing_fids = {item.family_id for item in existing}
    existing_sids = {item.seed_id for item in existing}
    existing_op_keys = {operation_key(item.operation) for item in existing}

    entries = validate_batch9_catalog(catalog_path)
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
            behavioral_contract=BATCH9_CONTEXT_CONTRACT,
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
            batch_id=9,
            bucket=entry["bucket"],
            track="context_unit",
            category=entry["category"],
            operation=entry["operation"],
            input_structure=entry["input_structure"],
            behavioral_contract=BATCH9_CONTEXT_CONTRACT,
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

    if new_items[0].seed_id != "r4_q2_001621" or new_items[-1].seed_id != "r4_q2_001680":
        raise ValueError("Batch 9 seed_id range must be 001621..001680")
    return existing, new_items


_DECLARED_TYPE_RE = re.compile(r"\b(?:struct|protocol|enum|class|actor)\s+([A-Z][A-Za-z0-9_]*)\b")


def extract_declared_type_names(text: str) -> set[str]:
    """Extract declared Swift nominal type names (struct/protocol/enum/class/actor)."""
    if not text:
        return set()
    return set(_DECLARED_TYPE_RE.findall(text))


def screen_batch9_catalog(
    *,
    base: Path = BASE,
    catalog_path: Path = BATCH9_OPERATIONS,
    hist_token_threshold: float = 0.50,
    hist_char_threshold: float = 0.50,
    self_token_threshold: float = 0.50,
    self_char_threshold: float = 0.50,
) -> dict[str, Any]:
    """Fail-closed $0 screen across public evals, v3, ALL 434 R4 rows, pilot, 1,620 queue, self, and size."""
    snap6 = base / "checkpoint6_snapshot"
    snap7 = base / "checkpoint7_stage1_snapshot"
    snap8 = base / "checkpoint8_snapshot"
    prefix_path = snap8 / BATCH8_QUEUE
    pilot_path = snap6 / "r4_pilot_roots_v1.json"

    existing, new_items = build_batch9_items(prefix_path, pilot_path, catalog_path)
    heldout = HeldOutDedup()
    v3_idx = load_prior_v3_index()

    # Load ALL 434 Round 4 SFT rows (Checkpoint 6 403 + Stage 1 14 + Batch 8 17), including blocked rows!
    r4_idx = CorpusDedupIndex()
    r4_rows = (
        _read_jsonl(snap6 / "r4_pilot_reconciled_sft.jsonl")
        + _read_jsonl(snap6 / "r4_continuation_sft.jsonl")
        + _read_jsonl(snap7 / B7_SFT_FILE)
        + _read_jsonl(snap8 / B8_SFT_FILE)
    )
    if len(r4_rows) != 434:
        raise ValueError(f"Expected 434 total Round 4 SFT rows (403 + 14 + 17), got {len(r4_rows)}")
    for row in r4_rows:
        r4_idx.add_record(row, label=row["id"])

    _, _, pilot_topics = load_pilot_excluded_roots(pilot_path)
    hist_ops: list[tuple[str, str]] = []
    for idx_p, topic in enumerate(pilot_topics, start=1):
        hist_ops.append((f"pilot_{idx_p:03d}", topic))
    for row in existing:
        hist_ops.append((row.seed_id, row.operation))

    hist_prepared = [
        (label, op, _content_tokens(op), _char_ngrams(op), operation_key(op))
        for label, op in hist_ops
    ]

    public_hits: list[dict[str, Any]] = []
    v3_hits: list[dict[str, Any]] = []
    r4_hits: list[dict[str, Any]] = []
    hist_near: list[dict[str, Any]] = []
    self_near: list[dict[str, Any]] = []
    oversized: list[dict[str, Any]] = []
    framed_sizes: list[int] = []
    max_prompt_bounds: list[int] = []

    max_hist_tok = 0.0
    max_hist_chr = 0.0
    max_self_tok = 0.0
    max_self_chr = 0.0

    new_prepared = [
        (
            it.seed_id,
            it.operation,
            _content_tokens(it.operation),
            _char_ngrams(it.operation),
            operation_key(it.operation),
        )
        for it in new_items
    ]

    for it in new_items:
        fbytes = framed_gen_request_bytes(it)
        framed_sizes.append(fbytes)
        max_prompt_bounds.append(worst_case_gen_prompt_tokens(it))
        if fbytes > MAX_FRAMED_INPUT_BYTES:
            oversized.append({"seed_id": it.seed_id, "framed_bytes": fbytes})

        op_text = it.operation
        pub_hit, pub_reason = heldout.check(op_text)
        if pub_hit:
            public_hits.append({"seed_id": it.seed_id, "reason": pub_reason})
        rec = {"user": op_text}
        is_v3, v3_reason = v3_idx.check_record(rec, label=it.seed_id)
        if is_v3:
            v3_hits.append({"seed_id": it.seed_id, "reason": v3_reason})
        is_r4, r4_reason = r4_idx.check_record(rec, label=it.seed_id)
        if is_r4:
            r4_hits.append({"seed_id": it.seed_id, "reason": r4_reason})

    for sid, op, toks, cng, opk in new_prepared:
        for h_label, h_op, h_toks, h_cng, h_opk in hist_prepared:
            tj = _jaccard(toks, h_toks)
            cj = _jaccard(cng, h_cng)
            seq_r = SequenceMatcher(None, opk, h_opk).ratio()
            max_hist_tok = max(max_hist_tok, tj)
            max_hist_chr = max(max_hist_chr, cj)
            if tj >= hist_token_threshold or cj >= hist_char_threshold or seq_r >= 0.78:
                hist_near.append({
                    "seed_id": sid,
                    "hist_label": h_label,
                    "token_jaccard": round(tj, 4),
                    "char_jaccard": round(cj, 4),
                    "seq_ratio": round(seq_r, 4),
                    "new_op": op,
                    "hist_op": h_op,
                })

    for i in range(len(new_prepared)):
        sid_a, op_a, toks_a, cng_a, opk_a = new_prepared[i]
        for j in range(i + 1, len(new_prepared)):
            sid_b, op_b, toks_b, cng_b, opk_b = new_prepared[j]
            tj = _jaccard(toks_a, toks_b)
            cj = _jaccard(cng_a, cng_b)
            seq_r = SequenceMatcher(None, opk_a, opk_b).ratio()
            max_self_tok = max(max_self_tok, tj)
            max_self_chr = max(max_self_chr, cj)
            if tj >= self_token_threshold or cj >= self_char_threshold or seq_r >= 0.75:
                self_near.append({
                    "seed_a": sid_a,
                    "seed_b": sid_b,
                    "token_jaccard": round(tj, 4),
                    "char_jaccard": round(cj, 4),
                    "seq_ratio": round(seq_r, 4),
                    "op_a": op_a,
                    "op_b": op_b,
                })

    # Build declared type-name inventory from v3 SFT/RL and all 434 Round 4 rows
    prior_type_sources: dict[str, str] = {}
    for v3_name, v3_path in sorted(DEFAULT_PRIOR_V3_FILES.items()):
        if not v3_path.exists():
            raise FileNotFoundError(f"Required prior v3 corpus '{v3_name}' missing: {v3_path}")
        for idx_v3, rec in enumerate(_read_jsonl(v3_path)):
            blob = "\n".join(
                str(rec.get(k) or "") for k in ("context", "assistant", "user", "tests")
            )
            for tname in extract_declared_type_names(blob):
                prior_type_sources.setdefault(tname, f"{v3_name}:{rec.get('id', idx_v3)}")
    for row in r4_rows:
        blob = "\n".join(
            str(row.get(k) or "") for k in ("context", "assistant", "user", "tests")
        )
        for tname in extract_declared_type_names(blob):
            prior_type_sources.setdefault(tname, f"r4:{row['id']}")

    type_name_collisions: list[dict[str, Any]] = []
    self_type_name_collisions: list[dict[str, Any]] = []
    seen_b9_types: dict[str, str] = {}
    declared_types_total = 0
    for it in new_items:
        tnames = sorted(extract_declared_type_names(it.operation))
        declared_types_total += len(tnames)
        for tname in tnames:
            if tname in prior_type_sources:
                type_name_collisions.append({
                    "seed_id": it.seed_id,
                    "type_name": tname,
                    "prior_source": prior_type_sources[tname],
                })
            if tname in seen_b9_types and seen_b9_types[tname] != it.seed_id:
                self_type_name_collisions.append({
                    "seed_id": it.seed_id,
                    "other_seed_id": seen_b9_types[tname],
                    "type_name": tname,
                })
            seen_b9_types.setdefault(tname, it.seed_id)

    ids_sha256 = hashlib.sha256(
        ("\n".join(it.seed_id for it in new_items) + "\n").encode("utf-8")
    ).hexdigest()

    cat_dist = dict(Counter(it.category for it in new_items))
    diff_dist = dict(Counter(it.difficulty for it in new_items))
    result = {
        "catalog_sha256": file_sha256(catalog_path),
        "approved_60_ids_sha256": ids_sha256,
        "id_range": f"{new_items[0].seed_id}..{new_items[-1].seed_id}",
        "total_items": len(new_items),
        "prefix_rows": len(existing),
        "category_counts": cat_dist,
        "generics_count": cat_dist.get("Generics & Where Constraints", 0),
        "non_generics_count": len(new_items) - cat_dist.get("Generics & Where Constraints", 0),
        "difficulty_counts": diff_dist,
        "prompt_versions": prompt_version_hashes(),
        "framed_bytes_min": min(framed_sizes),
        "framed_bytes_max": max(framed_sizes),
        "max_framed_bytes_limit": MAX_FRAMED_INPUT_BYTES,
        "max_prompt_tokens_bound_max": max(max_prompt_bounds),
        "oversized_count": len(oversized),
        "declared_type_names_count": declared_types_total,
        "public_hits": public_hits,
        "v3_hits": v3_hits,
        "r4_434_hits": r4_hits,
        "hist_near_matches": hist_near,
        "self_near_matches": self_near,
        "type_name_collisions": type_name_collisions,
        "self_type_name_collisions": self_type_name_collisions,
        "max_hist_token_jaccard": round(max_hist_tok, 4),
        "max_hist_char_jaccard": round(max_hist_chr, 4),
        "max_self_token_jaccard": round(max_self_tok, 4),
        "max_self_char_jaccard": round(max_self_chr, 4),
        "clean": (
            not oversized
            and not public_hits
            and not v3_hits
            and not r4_hits
            and not hist_near
            and not self_near
            and not type_name_collisions
            and not self_type_name_collisions
        ),
    }
    return result


if __name__ == "__main__":
    summary = screen_batch9_catalog()
    print(json.dumps(summary, indent=2))
    if not summary["clean"]:
        raise SystemExit(1)
