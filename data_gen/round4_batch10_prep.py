"""Offline catalog validation, local method-signature/novelty screening, and queue builder for Round 4 §2 Batch 10.

Strictly $0 offline:
- Validates 36 fresh context-only operations (3 waves of 12) using the same 12-slot category mix
  as Batch 9 for apples-to-apples comparison:
  2 Generics, 2 Protocols, 2 Unicode, 2 Collections,
  1 Optionals, 1 Foundation, 1 Multi-Type, 1 Deterministic Concurrency.
- Appends fresh IDs (`r4_q2_001681`..`r4_q2_001716`) after the unchanged 1,680-row Batch 9 queue
  prefix (never reactivating untouched Batch 9 slots `001633..001680` or earlier queues).
- Screens descriptions, declared type names, AND expanded explicit/abbreviated method signatures
  locally against all 3 public eval files (`HeldOutDedup`), full v3 SFT/RL, ALL 438 Round 4 rows
  (including blocked rows), 104 pilot roots, all 1,680 historical queue rows, and within-catalog
  near-matches.
- Includes `verify_001622_positive_control()` confirming that Batch 9's `001622` (`BadgeTally` with
  abbreviated `mutating increment(...)`) is caught locally as a public identifier hit before any API call.
- Keeps held-out material strictly out of teacher requests.
- Enforces the 6,000-byte Flash framed request envelope and shared 6,256-token prompt bound.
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
from data_gen.round4_batch8 import SFT_FILE as B8_SFT_FILE
from data_gen.round4_batch8_prep import BUCKET_FOR_CATEGORY, MAX_FRAMED_INPUT_BYTES
from data_gen.round4_batch9 import BATCH9_QUEUE, SFT_FILE as B9_SFT_FILE
from data_gen.round4_batch9_prep import (
    BATCH9_OPERATIONS,
    CONTEXT_WAVE_MIX,
    extract_declared_type_names,
)
from data_gen.round4_batch10_gate import R4_TRACK_A_SYSTEM_PROMPT_V2
from data_gen.round4_deepseek_synth import (
    DEFAULT_PRIOR_V3_FILES,
    INDEPENDENT_VERIFIER_SYSTEM_PROMPT,
    load_prior_v3_index,
)
from data_gen.round4_lineage import _read_jsonl
from data_gen.round4_quality import ROOT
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

BATCH10_OPERATIONS = ROOT / "configs/round4_s2_batch10_operations.json"
BATCH10_WAVES = 3
BATCH10_WAVE_SIZE = 12
BATCH10_TOTAL = BATCH10_WAVES * BATCH10_WAVE_SIZE  # 36
PREFIX_LEN = 1680

BATCH10_CONTEXT_CONTRACT = (
    "Keep ===CONTEXT=== supplied declarations separate from the single requested ===ENTRYPOINT=== "
    "(all internal; never repeat supplied types or request `public` on internal protocols). Small, "
    "deterministic, value-semantic interface (2-4 methods, bounded Int domains, no Double/Float). "
    "State exact signatures, labels, defaults, mutating/throws, error order, tie-breaking, verbatim "
    "whitespace, and rollback. Type empty collections explicitly, slice ArraySlice explicitly, wrap "
    "throws in do/catch + assertionFailure, and unwrap optional tuples before asserting."
)

# Keywords that look like function calls in prose/Swift but are not method names
_NON_METHOD_NAMES = frozenset({
    "init", "if", "for", "while", "switch", "guard", "return", "catch", "where",
    "assert", "assertionFailure", "precondition", "fatalError", "print",
    "struct", "class", "enum", "protocol", "actor", "extension", "typealias",
    "Array", "String", "Int", "Bool", "Double", "Float", "Set", "Dictionary",
    "ArraySlice", "Optional", "Data", "Date", "NSLock", "DispatchQueue",
})

# Matches explicit `func name(...)` AND abbreviated `mutating/static/nonmutating name(...)`
# AND standalone `camelCaseName(...)` followed by `throws` or `->` or containing Swift param colons.
_EXPLICIT_METHOD_RE = re.compile(
    r"(?:"
    r"\b(?:(?:mutating|nonmutating|static|class|public|internal)\s+)*func\s+([a-z][A-Za-z0-9_]*)\s*(?:<[^>]+>)?\s*\(([^)\n]{0,160})\)"
    r"|"
    r"\b(?:mutating|nonmutating|static)\s+([a-z][A-Za-z0-9_]*)\s*(?:<[^>]+>)?\s*\(([^)\n]{0,160})\)"
    r"|"
    r"(?<![A-Za-z0-9_.])([a-z][A-Za-z0-9_]{2,})\s*(?:<[^>]+>)?\s*\(([^)\n]{0,160})\)\s*(?:throws\b|->)"
    r")"
)


def extract_explicit_method_signatures(text: str) -> list[tuple[str, str]]:
    """Extract (method_name, synthetic_swift_func_decl) pairs from an operation description.

    Expands abbreviated method signatures (e.g. `mutating increment(_ key: Key, by delta: Int)`
    or `leader() -> Key?`) into explicit Swift `func <name>(...)` declarations so `HeldOutDedup`
    and `CorpusDedupIndex` identifier/signature checks catch collisions locally before API calls.
    """
    if not text:
        return []
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in _EXPLICIT_METHOD_RE.finditer(text):
        if m.group(1) is not None:
            name, params = m.group(1), m.group(2)
        elif m.group(3) is not None:
            name, params = m.group(3), m.group(4)
        else:
            name, params = m.group(5), m.group(6)
        if not name or name in _NON_METHOD_NAMES:
            continue
        decl = f"func {name}({params.strip()})"
        key = (name, decl)
        if key not in seen:
            seen.add(key)
            found.append(key)
    return found


def expand_operation_for_screening(op_text: str) -> str:
    """Return operation text augmented with expanded `func <name>(...)` lines for local dedup screening."""
    sigs = extract_explicit_method_signatures(op_text)
    if not sigs:
        return op_text
    extra = "\n".join(decl for _, decl in sigs)
    return f"{op_text}\n{extra}"


def verify_001622_positive_control(
    catalog_path: Path = BATCH9_OPERATIONS,
) -> dict[str, Any]:
    """Positive control: verify local method-signature screen catches original Batch 9 `001622`."""
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    # Slot 2 of Wave 1 in Batch 9 is r4_q2_001622 (BadgeTally with `mutating increment(...)`)
    op_1622 = raw["waves"][0]["operations"][1]["operation"]
    heldout = HeldOutDedup()
    raw_hit, raw_reason = heldout.check(op_1622)
    sigs = extract_explicit_method_signatures(op_1622)
    expanded = expand_operation_for_screening(op_1622)
    exp_hit, exp_reason = heldout.check(expanded)
    if not exp_hit:
        raise ValueError(
            f"Positive control 001622 failed: expanded local screen did not catch public hit! sigs={sigs}"
        )
    return {
        "seed_id": "r4_q2_001622",
        "raw_hit": raw_hit,
        "raw_reason": raw_reason,
        "extracted_methods": [name for name, _ in sigs],
        "expanded_hit": exp_hit,
        "expanded_reason": exp_reason,
    }


def prompt_version_hashes_v2() -> dict[str, str]:
    """Return pinned SHA-256 digests for Batch 10 Track A V2 prompt, verifier, contract, and both gate modules."""
    qg_v1 = ROOT / "data_gen/round4_quality_gate.py"
    qg_v2 = ROOT / "data_gen/round4_batch10_gate.py"
    return {
        "r4_track_a_system_prompt_v2_sha256": hashlib.sha256(
            R4_TRACK_A_SYSTEM_PROMPT_V2.encode("utf-8")
        ).hexdigest(),
        "independent_verifier_system_prompt_sha256": hashlib.sha256(
            INDEPENDENT_VERIFIER_SYSTEM_PROMPT.encode("utf-8")
        ).hexdigest(),
        "batch10_context_contract_sha256": hashlib.sha256(
            BATCH10_CONTEXT_CONTRACT.encode("utf-8")
        ).hexdigest(),
        "quality_gate_v1_module_sha256": file_sha256(qg_v1),
        "quality_gate_v2_module_sha256": file_sha256(qg_v2),
    }


def framed_gen_request_bytes_v2(item: R4QueueItem) -> int:
    user_msg = build_queue_user_prompt(item)
    msgs = [
        {"role": "system", "content": R4_TRACK_A_SYSTEM_PROMPT_V2},
        {"role": "user", "content": user_msg},
    ]
    return framed_input_bytes(msgs)


def worst_case_gen_prompt_tokens_v2(item: R4QueueItem) -> int:
    user_msg = build_queue_user_prompt(item)
    msgs = [
        {"role": "system", "content": R4_TRACK_A_SYSTEM_PROMPT_V2},
        {"role": "user", "content": user_msg},
    ]
    return max_prompt_tokens_bound(msgs)


def validate_batch10_catalog(catalog_path: Path = BATCH10_OPERATIONS) -> list[dict[str, Any]]:
    """Validate the 36-operation context-only Batch 10 catalog schema, wave mix, and uniqueness."""
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != "round4.batch10_catalog.v1":
        raise ValueError("Unexpected Batch 10 catalog schema_version")
    waves = raw.get("waves")
    if not isinstance(waves, list) or len(waves) != BATCH10_WAVES:
        raise ValueError(
            f"Expected {BATCH10_WAVES} waves, found {len(waves) if isinstance(waves, list) else 0}"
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
        if not isinstance(ops, list) or len(ops) != BATCH10_WAVE_SIZE:
            raise ValueError(f"Wave {expected_idx} must contain exactly {BATCH10_WAVE_SIZE} operations")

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
            # Require explicit separation of supplied vs requested declarations in operation wording
            if "given " not in operation.lower() and "supplied " not in operation.lower():
                raise ValueError(
                    f"Batch 10 operation must explicitly separate supplied vs requested declarations: {operation[:80]}"
                )
            key = operation_key(operation)
            if key in seen_op_keys:
                raise ValueError(f"Duplicate operation inside Batch 10 catalog: {operation}")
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

    if len(flat) != BATCH10_TOTAL:
        raise ValueError(f"Expected {BATCH10_TOTAL} Batch 10 operations, got {len(flat)}")
    return flat


def build_batch10_items(
    prefix_queue_path: Path,
    pilot_roots_path: Path,
    catalog_path: Path = BATCH10_OPERATIONS,
    *,
    created_utc: str = "2026-12-12T00:00:00+00:00",
) -> tuple[list[R4QueueItem], list[R4QueueItem]]:
    """Build 36 Batch 10 context_unit R4QueueItem rows after the unchanged 1,680-row Batch 9 queue prefix."""
    existing = _load_existing_queue(prefix_queue_path)
    if len(existing) != PREFIX_LEN:
        raise ValueError(f"Expected {PREFIX_LEN} historical queue entries, found {len(existing)}")
    if existing[0].seed_id != "r4_q2_000001" or existing[-1].seed_id != "r4_q2_001680":
        raise ValueError("Historical prefix seed_id bounds mismatch (expected 000001..001680)")

    pilot_fps, pilot_rids, pilot_topics = load_pilot_excluded_roots(pilot_roots_path)
    pilot_topic_keys = {operation_key(t) for t in pilot_topics}
    existing_fps = {item.root_fingerprint for item in existing}
    existing_rids = {item.root_id for item in existing}
    existing_fids = {item.family_id for item in existing}
    existing_sids = {item.seed_id for item in existing}
    existing_op_keys = {operation_key(item.operation) for item in existing}

    entries = validate_batch10_catalog(catalog_path)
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
            behavioral_contract=BATCH10_CONTEXT_CONTRACT,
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
            batch_id=10,
            bucket=entry["bucket"],
            track="context_unit",
            category=entry["category"],
            operation=entry["operation"],
            input_structure=entry["input_structure"],
            behavioral_contract=BATCH10_CONTEXT_CONTRACT,
            root_fingerprint=fp,
            root_id=rid,
            family_id=fid,
            difficulty=entry["difficulty"],
            model="deepseek-flash",
            created_utc=created_utc,
        )
        req_bytes = framed_gen_request_bytes_v2(item)
        if req_bytes > MAX_FRAMED_INPUT_BYTES:
            raise ValueError(f"Framed generation request exceeds 6000 bytes for {seed_id}: {req_bytes}")
        new_items.append(item)

    if new_items[0].seed_id != "r4_q2_001681" or new_items[-1].seed_id != "r4_q2_001716":
        raise ValueError("Batch 10 seed_id range must be 001681..001716")
    return existing, new_items


def screen_batch10_catalog(
    *,
    base: Path = BASE,
    catalog_path: Path = BATCH10_OPERATIONS,
    hist_token_threshold: float = 0.50,
    hist_char_threshold: float = 0.50,
    self_token_threshold: float = 0.50,
    self_char_threshold: float = 0.50,
) -> dict[str, Any]:
    """Fail-closed $0 screen across public evals, v3, ALL 438 R4 rows (incl. blocked), pilot,
    1,680 queue, declared type names, explicit/abbreviated method signatures, and framed size."""
    snap6 = base / "checkpoint6_snapshot"
    snap7 = base / "checkpoint7_stage1_snapshot"
    snap8 = base / "checkpoint8_snapshot"
    snap9 = base / "checkpoint9_snapshot"
    prefix_path = snap9 / BATCH9_QUEUE
    pilot_path = snap6 / "r4_pilot_roots_v1.json"

    positive_control = verify_001622_positive_control()
    existing, new_items = build_batch10_items(prefix_path, pilot_path, catalog_path)
    heldout = HeldOutDedup()
    v3_idx = load_prior_v3_index()

    # Load ALL 438 Round 4 SFT rows (403 + 14 + 17 + 4), including ALL blocked rows!
    r4_idx = CorpusDedupIndex()
    r4_rows = (
        _read_jsonl(snap6 / "r4_pilot_reconciled_sft.jsonl")
        + _read_jsonl(snap6 / "r4_continuation_sft.jsonl")
        + _read_jsonl(snap7 / B7_SFT_FILE)
        + _read_jsonl(snap8 / B8_SFT_FILE)
        + _read_jsonl(snap9 / B9_SFT_FILE)
    )
    if len(r4_rows) != 438:
        raise ValueError(f"Expected 438 total Round 4 SFT rows (403 + 14 + 17 + 4), got {len(r4_rows)}")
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
    extracted_methods_total = 0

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
        fbytes = framed_gen_request_bytes_v2(it)
        framed_sizes.append(fbytes)
        max_prompt_bounds.append(worst_case_gen_prompt_tokens_v2(it))
        if fbytes > MAX_FRAMED_INPUT_BYTES:
            oversized.append({"seed_id": it.seed_id, "framed_bytes": fbytes})

        sigs = extract_explicit_method_signatures(it.operation)
        extracted_methods_total += len(sigs)
        expanded = expand_operation_for_screening(it.operation)

        # Screen BOTH raw operation AND expanded synthetic Swift func declarations + full teacher user prompt
        teacher_prompt = build_queue_user_prompt(it)
        for check_label, check_text in (
            ("op_expanded", expanded),
            ("teacher_prompt", teacher_prompt),
        ):
            pub_hit, pub_reason = heldout.check(check_text)
            if pub_hit:
                public_hits.append({"seed_id": it.seed_id, "surface": check_label, "reason": pub_reason})
                break

        rec = {"user": expanded}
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

    # Declared type-name inventory from v3 SFT/RL, all 438 R4 rows, and all 1,680 historical queue ops
    prior_type_sources: dict[str, str] = {}
    for v3_name, v3_path in sorted(DEFAULT_PRIOR_V3_FILES.items()):
        if not v3_path.exists():
            raise FileNotFoundError(f"Required prior v3 corpus '{v3_name}' missing: {v3_path}")
        for idx_v3, rec in enumerate(_read_jsonl(v3_path)):
            blob = "\n".join(str(rec.get(k) or "") for k in ("context", "assistant", "user", "tests"))
            for tname in extract_declared_type_names(blob):
                prior_type_sources.setdefault(tname, f"{v3_name}:{rec.get('id', idx_v3)}")
    for row in r4_rows:
        blob = "\n".join(str(row.get(k) or "") for k in ("context", "assistant", "user", "tests"))
        for tname in extract_declared_type_names(blob):
            prior_type_sources.setdefault(tname, f"r4:{row['id']}")
    for qitem in existing:
        for tname in extract_declared_type_names(qitem.operation):
            prior_type_sources.setdefault(tname, f"queue:{qitem.seed_id}")

    type_name_collisions: list[dict[str, Any]] = []
    self_type_name_collisions: list[dict[str, Any]] = []
    seen_b10_types: dict[str, str] = {}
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
            if tname in seen_b10_types and seen_b10_types[tname] != it.seed_id:
                self_type_name_collisions.append({
                    "seed_id": it.seed_id,
                    "other_seed_id": seen_b10_types[tname],
                    "type_name": tname,
                })
            seen_b10_types.setdefault(tname, it.seed_id)

    ids_sha256 = hashlib.sha256(
        ("\n".join(it.seed_id for it in new_items) + "\n").encode("utf-8")
    ).hexdigest()

    cat_dist = dict(Counter(it.category for it in new_items))
    diff_dist = dict(Counter(it.difficulty for it in new_items))
    return {
        "catalog_sha256": file_sha256(catalog_path),
        "proposed_36_ids_sha256": ids_sha256,
        "id_range": f"{new_items[0].seed_id}..{new_items[-1].seed_id}",
        "total_items": len(new_items),
        "prefix_rows": len(existing),
        "category_counts": cat_dist,
        "generics_count": cat_dist.get("Generics & Where Constraints", 0),
        "non_generics_count": len(new_items) - cat_dist.get("Generics & Where Constraints", 0),
        "difficulty_counts": diff_dist,
        "prompt_versions": prompt_version_hashes_v2(),
        "positive_control_001622": positive_control,
        "framed_bytes_min": min(framed_sizes),
        "framed_bytes_max": max(framed_sizes),
        "max_framed_bytes_limit": MAX_FRAMED_INPUT_BYTES,
        "max_prompt_tokens_bound_max": max(max_prompt_bounds),
        "oversized_count": len(oversized),
        "declared_type_names_count": declared_types_total,
        "extracted_method_signatures_count": extracted_methods_total,
        "public_hits": public_hits,
        "v3_hits": v3_hits,
        "r4_438_hits": r4_hits,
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


if __name__ == "__main__":
    summary = screen_batch10_catalog()
    print(json.dumps(summary, indent=2))
    if not summary["clean"]:
        raise SystemExit(1)
