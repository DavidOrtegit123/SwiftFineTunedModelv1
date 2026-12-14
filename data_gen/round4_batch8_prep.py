"""Offline catalog validation, novelty/prompt screening, and queue builder for Round 4 §2 Batch 8.

Strictly $0 offline:
- Validates 120 fresh dual-track operations (10 waves of 12 in order C,A,C,A,C,C,A,C,A,C:
  72 context_unit + 48 algo_unit).
- Appends fresh IDs (`r4_q2_001501`..`r4_q2_001620`) after the unchanged 1,500-row Stage 1 queue prefix.
- Screens against all public eval files (3 files), v3 SFT/RL, ALL 417 Round 4 rows (including blocked),
  104 pilot roots, full 1,500-row queue prefix, and within-catalog near-matches.
- Verifies every framed generation request stays within the 6,000-byte Flash envelope.
- Pins both revised Round 4 system prompts (`R4_TRACK_A_SYSTEM_PROMPT`, `R4_TRACK_B_SYSTEM_PROMPT`),
  the blind verifier prompt, both contracts, and quality-gate module hash.
"""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
from typing import Any

from data_gen.dedup import CorpusDedupIndex, HeldOutDedup, file_sha256
from data_gen.round4_batch6 import BASE
from data_gen.round4_batch6_prep import _char_ngrams, _content_tokens, _jaccard
from data_gen.round4_batch7 import BATCH7_QUEUE, SFT_FILE as B7_SFT_FILE
from data_gen.round4_deepseek_synth import (
    INDEPENDENT_VERIFIER_SYSTEM_PROMPT,
    load_prior_v3_index,
)
from data_gen.round4_lineage import _read_jsonl
from data_gen.round4_quality import ROOT
from data_gen.round4_quality_gate import (
    R4_TRACK_A_SYSTEM_PROMPT,
    R4_TRACK_B_SYSTEM_PROMPT,
)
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

BATCH8_OPERATIONS = ROOT / "configs/round4_s2_batch8_operations.json"
BATCH8_WAVES = 10
BATCH8_WAVE_SIZE = 12
BATCH8_TOTAL = BATCH8_WAVES * BATCH8_WAVE_SIZE  # 120
BATCH8_CONTEXT_TARGET = 72
BATCH8_ALGO_TARGET = 48
PREFIX_LEN = 1500
MAX_FRAMED_INPUT_BYTES = 6000

# Exact wave schedule: C, A, C, A, C, then repeat once (C, A, C, A, C)
WAVE_TRACKS: tuple[str, ...] = (
    "context_unit",
    "algo_unit",
    "context_unit",
    "algo_unit",
    "context_unit",
    "context_unit",
    "algo_unit",
    "context_unit",
    "algo_unit",
    "context_unit",
)

CONTEXT_BASE_MIX: dict[str, int] = {
    "Generics & Where Constraints": 3,
    "Protocols, Associated Types & Scope": 2,
    "Unicode, String.Index & Parsing": 2,
    "Collections, Slices & Closures": 1,
    "Optionals, Typed Errors & Value Semantics": 1,
    "Foundation & Codable Interop": 1,
    "Multi-Type Domain Contexts": 1,
}

ROTATING_CONTEXT_CATEGORIES: tuple[str, ...] = (
    "Collections, Slices & Closures",
    "Optionals, Typed Errors & Value Semantics",
    "Foundation & Codable Interop",
    "Multi-Type Domain Contexts",
    "Deterministic Concurrency & Synchronization",
)

ALGO_WAVE_MIX: dict[str, int] = {
    "Boundary & Edge-Case Arrays/Strings": 3,
    "Graphs, Intervals & Scheduling Boundaries": 3,
    "Numeric, Bitwise & Combinatorial Boundaries": 3,
    "Parsing, Stacks & Tree Boundaries": 3,
}

BUCKET_FOR_CATEGORY: dict[str, str] = {
    "Protocols, Associated Types & Scope": "ctx_decl_protocols_codable",
    "Generics & Where Constraints": "ctx_decl_protocols_codable",
    "Multi-Type Domain Contexts": "ctx_decl_protocols_codable",
    "Foundation & Codable Interop": "ctx_decl_protocols_codable",
    "Optionals, Typed Errors & Value Semantics": "ctx_idioms_concurrency",
    "Collections, Slices & Closures": "ctx_idioms_concurrency",
    "Unicode, String.Index & Parsing": "ctx_idioms_concurrency",
    "Deterministic Concurrency & Synchronization": "ctx_idioms_concurrency",
    "Boundary & Edge-Case Arrays/Strings": "algo_boundaries",
    "Graphs, Intervals & Scheduling Boundaries": "algo_boundaries",
    "Numeric, Bitwise & Combinatorial Boundaries": "algo_boundaries",
    "Parsing, Stacks & Tree Boundaries": "algo_boundaries",
}

BATCH8_CONTEXT_CONTRACT = (
    "Declare every required protocol method and init signature with exact argument labels, defaults, "
    "mutability, and throws in ===CONTEXT=== or ===TASK===. Specify exact error precedence, tie-breaking, "
    "empty-input behavior on fresh and already-used instances, rollback on failed mutations, and small "
    "bounded integer domains (avoid Double/Float and unbounded arithmetic). Do not test undeclared "
    "initializers or helpers; include assertionFailure inside every do/catch expecting throws."
)

BATCH8_ALGO_CONTRACT = (
    "State exact parameter bounds, integer overflow policy (small bounded domain or overflow-safe "
    "intermediate arithmetic), empty/single-element/duplicate rules, invalid-input precedence, and "
    "deterministic tie-breaking explicitly in ===TASK===. Avoid Double/Float unless strictly required. "
    "Include thorough assertions covering boundaries, invalid inputs, and corner cases."
)


def prompt_version_hashes() -> dict[str, str]:
    """Return pinned SHA-256 digests for both revised prompts, blind verifier, contracts, and quality gate."""
    qg_path = ROOT / "data_gen/round4_quality_gate.py"
    return {
        "r4_track_a_system_prompt_sha256": hashlib.sha256(
            R4_TRACK_A_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "r4_track_b_system_prompt_sha256": hashlib.sha256(
            R4_TRACK_B_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "independent_verifier_system_prompt_sha256": hashlib.sha256(
            INDEPENDENT_VERIFIER_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "batch8_context_contract_sha256": hashlib.sha256(
            BATCH8_CONTEXT_CONTRACT.encode("utf-8")
        ).hexdigest(),
        "batch8_algo_contract_sha256": hashlib.sha256(
            BATCH8_ALGO_CONTRACT.encode("utf-8")
        ).hexdigest(),
        "quality_gate_module_sha256": file_sha256(qg_path),
    }


def framed_gen_request_bytes(item: R4QueueItem) -> int:
    """Exact framed UTF-8 byte count checked by the Batch 8 Flash client."""
    sys_prompt = (
        R4_TRACK_A_SYSTEM_PROMPT if item.track == "context_unit" else R4_TRACK_B_SYSTEM_PROMPT
    )
    user_msg = build_queue_user_prompt(item)
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
    ]
    return sum(len(m["content"].encode("utf-8")) + 128 for m in msgs)


def validate_batch8_catalog(catalog_path: Path = BATCH8_OPERATIONS) -> list[dict[str, Any]]:
    """Validate the 120-operation dual-track Batch 8 catalog schema, wave schedule, mixes, and uniqueness."""
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != "round4.batch8_catalog.v1":
        raise ValueError("Unexpected Batch 8 catalog schema_version")
    waves = raw.get("waves")
    if not isinstance(waves, list) or len(waves) != BATCH8_WAVES:
        raise ValueError(
            f"Expected {BATCH8_WAVES} waves, found {len(waves) if isinstance(waves, list) else 0}"
        )

    flat: list[dict[str, Any]] = []
    seen_op_keys: set[str] = set()
    rotating_slots: list[str] = []

    for expected_idx, (wave, expected_track) in enumerate(zip(waves, WAVE_TRACKS), start=1):
        if wave.get("wave") != expected_idx:
            raise ValueError(f"Wave numbering mismatch at position {expected_idx}")
        if wave.get("track") != expected_track:
            raise ValueError(
                f"Wave {expected_idx} track mismatch: got {wave.get('track')!r}, expected {expected_track!r}"
            )
        ops = wave.get("operations")
        if not isinstance(ops, list) or len(ops) != BATCH8_WAVE_SIZE:
            raise ValueError(f"Wave {expected_idx} must contain exactly {BATCH8_WAVE_SIZE} operations")

        cat_counts = Counter(o.get("category") for o in ops)
        if expected_track == "context_unit":
            # Verify 11 base slots + 1 rotating coverage slot
            diff = Counter(cat_counts)
            for cat, req_n in CONTEXT_BASE_MIX.items():
                if diff[cat] < req_n:
                    raise ValueError(
                        f"Wave {expected_idx} missing base context category {cat}: "
                        f"got {diff[cat]}, need >= {req_n}"
                    )
                diff[cat] -= req_n
                if diff[cat] == 0:
                    del diff[cat]
            if sum(diff.values()) != 1 or len(diff) != 1:
                raise ValueError(f"Wave {expected_idx} rotating context slot invalid: leftover={dict(diff)}")
            rot_cat = next(iter(diff))
            if rot_cat not in ROTATING_CONTEXT_CATEGORIES:
                raise ValueError(f"Wave {expected_idx} invalid rotating context category: {rot_cat!r}")
            rotating_slots.append(rot_cat)
        else:
            if dict(cat_counts) != ALGO_WAVE_MIX:
                raise ValueError(f"Wave {expected_idx} algo category mix mismatch: {dict(cat_counts)}")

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
            expected_bucket_prefix = "algo_" if expected_track == "algo_unit" else "ctx_"
            if not bucket.startswith(expected_bucket_prefix):
                raise ValueError(f"Track/bucket mismatch in wave {expected_idx}: {expected_track} / {bucket}")
            if not structure or not operation or not output_kind or difficulty not in ("medium", "hard"):
                raise ValueError(f"Invalid entry in wave {expected_idx}: {entry}")
            key = operation_key(operation)
            if key in seen_op_keys:
                raise ValueError(f"Duplicate operation inside Batch 8 catalog: {operation}")
            seen_op_keys.add(key)
            flat.append({
                "wave": expected_idx,
                "track": expected_track,
                "bucket": bucket,
                "category": category,
                "input_structure": structure,
                "operation": operation,
                "output_kind": output_kind,
                "difficulty": difficulty,
            })

    if set(rotating_slots) != set(ROTATING_CONTEXT_CATEGORIES):
        raise ValueError(
            f"Rotating context slots across 6 context waves must cover all 5 categories; got {rotating_slots}"
        )
    ctx_n = sum(1 for e in flat if e["track"] == "context_unit")
    algo_n = sum(1 for e in flat if e["track"] == "algo_unit")
    if len(flat) != BATCH8_TOTAL or ctx_n != BATCH8_CONTEXT_TARGET or algo_n != BATCH8_ALGO_TARGET:
        raise ValueError(f"Unexpected Batch 8 totals: total={len(flat)}, ctx={ctx_n}, algo={algo_n}")
    return flat


def build_batch8_items(
    prefix_queue_path: Path,
    pilot_roots_path: Path,
    catalog_path: Path = BATCH8_OPERATIONS,
    *,
    created_utc: str = "2026-12-12T00:00:00+00:00",
) -> tuple[list[R4QueueItem], list[R4QueueItem]]:
    """Build the 120 Batch 8 dual-track R4QueueItem rows after the unchanged 1,500-row prefix."""
    existing = _load_existing_queue(prefix_queue_path)
    if len(existing) != PREFIX_LEN:
        raise ValueError(f"Expected {PREFIX_LEN} historical queue entries, found {len(existing)}")
    if existing[0].seed_id != "r4_q2_000001" or existing[-1].seed_id != "r4_q2_001500":
        raise ValueError("Historical prefix seed_id bounds mismatch (expected 000001..001500)")

    pilot_fps, pilot_rids, pilot_topics = load_pilot_excluded_roots(pilot_roots_path)
    pilot_topic_keys = {operation_key(t) for t in pilot_topics}
    existing_fps = {item.root_fingerprint for item in existing}
    existing_rids = {item.root_id for item in existing}
    existing_fids = {item.family_id for item in existing}
    existing_sids = {item.seed_id for item in existing}
    existing_op_keys = {operation_key(item.operation) for item in existing}

    entries = validate_batch8_catalog(catalog_path)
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
        contract = (
            BATCH8_CONTEXT_CONTRACT if entry["track"] == "context_unit" else BATCH8_ALGO_CONTRACT
        )
        fp = compute_root_fingerprint(
            track=entry["track"],
            category=entry["category"],
            operation=entry["operation"],
            input_structure=entry["input_structure"],
            behavioral_contract=contract,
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
            batch_id=8,
            bucket=entry["bucket"],
            track=entry["track"],
            category=entry["category"],
            operation=entry["operation"],
            input_structure=entry["input_structure"],
            behavioral_contract=contract,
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

    if new_items[0].seed_id != "r4_q2_001501" or new_items[-1].seed_id != "r4_q2_001620":
        raise ValueError("Batch 8 seed_id range must be 001501..001620")
    return existing, new_items


def screen_batch8_catalog(
    base: Path = BASE,
    catalog_path: Path = BATCH8_OPERATIONS,
    *,
    token_threshold: float = 0.50,
    seq_threshold: float = 0.72,
    ngram_threshold: float = 0.50,
) -> dict[str, Any]:
    """Full offline screen: public eval, v3, ALL 417 R4 rows (incl. blocked), pilot, 1,500 queue, self, sizes."""
    snap6 = base / "checkpoint6_snapshot"
    snap7 = base / "checkpoint7_stage1_snapshot"
    prefix_path = snap7 / BATCH7_QUEUE
    pilot_path = snap6 / "r4_pilot_roots_v1.json"
    existing, new_items = build_batch8_items(prefix_path, pilot_path, catalog_path)

    _, _, pilot_topics = load_pilot_excluded_roots(pilot_path)
    heldout = HeldOutDedup()
    v3_idx = load_prior_v3_index()

    # Load ALL 417 Round 4 SFT rows (403 Checkpoint 6 + 14 Stage 1, including all blocked rows)
    r4_sft_all = (
        _read_jsonl(snap6 / "r4_pilot_reconciled_sft.jsonl")
        + _read_jsonl(snap6 / "r4_continuation_sft.jsonl")
        + _read_jsonl(snap7 / B7_SFT_FILE)
    )
    if len(r4_sft_all) != 417:
        raise ValueError(f"Expected 417 historical Round 4 SFT rows, found {len(r4_sft_all)}")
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

        for h_id, h_op, h_toks, h_ngrams in hist_records:
            tj = _jaccard(toks, h_toks)
            nj = _jaccard(ngrams, h_ngrams)
            sr = SequenceMatcher(None, op.lower(), h_op.lower()).ratio()
            if tj > max_hist_tok:
                max_hist_tok = tj
            if sr > max_hist_seq:
                max_hist_seq = sr
            if tj >= token_threshold or nj >= ngram_threshold or sr >= seq_threshold:
                near_historical.append({
                    "seed_id": sid,
                    "against": h_id,
                    "token_jaccard": round(tj, 4),
                    "ngram_jaccard": round(nj, 4),
                    "seq_ratio": round(sr, 4),
                    "operation": op,
                    "historical_operation": h_op,
                })

    for i in range(len(new_records)):
        sid_a, op_a, toks_a, ngrams_a = new_records[i]
        for j in range(i + 1, len(new_records)):
            sid_b, op_b, toks_b, ngrams_b = new_records[j]
            tj = _jaccard(toks_a, toks_b)
            nj = _jaccard(ngrams_a, ngrams_b)
            sr = SequenceMatcher(None, op_a.lower(), op_b.lower()).ratio()
            if tj > max_self_tok:
                max_self_tok = tj
            if sr > max_self_seq:
                max_self_seq = sr
            if tj >= token_threshold or nj >= ngram_threshold or sr >= seq_threshold:
                near_internal.append({
                    "seed_a": sid_a,
                    "seed_b": sid_b,
                    "token_jaccard": round(tj, 4),
                    "ngram_jaccard": round(nj, 4),
                    "seq_ratio": round(sr, 4),
                    "op_a": op_a,
                    "op_b": op_b,
                })

    sizes_ctx = [framed_gen_request_bytes(it) for it in new_items if it.track == "context_unit"]
    sizes_algo = [framed_gen_request_bytes(it) for it in new_items if it.track == "algo_unit"]
    all_sizes = sizes_ctx + sizes_algo
    ids_hash = hashlib.sha256(
        ("\n".join(it.seed_id for it in new_items) + "\n").encode("utf-8")
    ).hexdigest()

    return {
        "catalog_path": str(catalog_path),
        "catalog_sha256": file_sha256(catalog_path),
        "approved_120_ids_sha256": ids_hash,
        "prompt_versions": prompt_version_hashes(),
        "total_operations": len(new_items),
        "context_operations": len(sizes_ctx),
        "algo_operations": len(sizes_algo),
        "seed_id_range": [new_items[0].seed_id, new_items[-1].seed_id],
        "wave_tracks": list(WAVE_TRACKS),
        "framed_bytes_context": {"min": min(sizes_ctx), "max": max(sizes_ctx)},
        "framed_bytes_algo": {"min": min(sizes_algo), "max": max(sizes_algo)},
        "framed_bytes_limit": MAX_FRAMED_INPUT_BYTES,
        "all_within_envelope": max(all_sizes) <= MAX_FRAMED_INPUT_BYTES,
        "heldout_hits": heldout_hits,
        "v3_hits": v3_hits,
        "r4_hits": r4_hits,
        "near_historical": near_historical,
        "near_internal": near_internal,
        "max_hist_token_jaccard": round(max_hist_tok, 4),
        "max_hist_seq_ratio": round(max_hist_seq, 4),
        "max_self_token_jaccard": round(max_self_tok, 4),
        "max_self_seq_ratio": round(max_self_seq, 4),
        "clean": (
            not heldout_hits
            and not v3_hits
            and not r4_hits
            and not near_historical
            and not near_internal
            and max(all_sizes) <= MAX_FRAMED_INPUT_BYTES
        ),
    }


if __name__ == "__main__":
    print(json.dumps(screen_batch8_catalog(), indent=2))
