"""Read-only, fail-closed historical v3 exposure and coverage audit.

Strictly separates **coverage validation** from **clearance**, keeping
`data_gen/round4_v3_feasibility.py` as a diagnostic scanner only.

Core guarantees (strictly $0 offline, read-only):
1. Missing archive (`sft_train.jsonl`, `sft_val.jsonl`, `rl_problems.jsonl`,
   `round3_data_report.json`) returns `status="missing_inputs"`, `coverage_valid=False`,
   `clearance_granted=False`. Never creates stand-in exports.
2. Validates file integrity (truncation/malformed JSONL/empty files), SHA-256 hashes,
   report-vs-file row counts, optional expected historical targets (5,367 / 237 / 1,184),
   per-source totals, required schema fields, and complete reference indexes:
   - All 3 public eval files (28 SwiftEval, 158 HumanEval-Swift, 183 baseline prompts)
   - All 438 paired Round 4 SFT+RL rows (including all blocked/excluded/quarantined families)
   - Both 794-row pinned DeepSeek v3 files
3. Handles all real v3 schemas and alternate wrappers:
   - DeepSeek single (SFT, RL) and joined (SFT+RL) views
   - MBPP nested `problem.prompt` and `problem.tests` plus ID-less `mbpp_swift_verified` SFT rows
     with both alternate prompt wrappers joined to MBPP RL problems
   - ID-less HF SFT rows, `messages` chat wrappers, `instruction`/`output` wrappers
   - Weighted duplicates (e.g., 2x context/split/MBPP copies in `sft_train`)
   - Derived copies (`auto_context_split` etc.) with parent resolution and ambiguous-parent blocking
4. Preserves **every** lineage link, ID, source, and split occurrence BEFORE collapsing equal content.
5. Reconciles actual exports against the pinned 794-row DeepSeek subset by BOTH ID and content,
   explaining missing/extra rows without assuming a regenerated v3 run is identical.
6. Reports historical train / validation / RL / joined / lineage-only Round 4 overlaps separately
   from public-eval hits and affected Round 4 families, and blocks all unresolved matches.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from data_gen.dedup import (
    CorpusDedupIndex,
    HeldOutDedup,
    LINEAGE_KEYS,
    RecordFingerprint,
    extract_all_fenced_or_raw,
    extract_prompt_context_and_entrypoint,
    file_sha256,
    fingerprint_record,
    normalize_swift_code,
    normalize_text,
    strip_prompt_boilerplate,
)
from data_gen.round4_quality import ROOT
from data_gen.round4_split import (
    DEFAULT_PRIOR_V3_FILES,
    DEFAULT_PUBLIC_EVAL_FILES,
    normalize_lineage_token,
)
from data_gen.round4_v3_decision import join_paired_sft_rl
from data_gen.round4_v3_feasibility import MANIFEST_PATH, verify_frozen_manifest_bindings
from scripts.augment_context_splits import extract_context_split

REQUIRED_EXPORT_FILES: tuple[str, ...] = (
    "sft_train.jsonl",
    "sft_val.jsonl",
    "rl_problems.jsonl",
    "round3_data_report.json",
)

DEFAULT_HISTORICAL_EXPORT_DIR = ROOT / "data/synth/round3/swift_data_v3"

# Documented historical v3 counts from docs/HANDOFF.md & scripts/colab_round3_data.py
EXPECTED_HISTORICAL_V3_COUNTS: dict[str, int] = {
    "sft_train_rows": 5367,
    "sft_val_rows": 237,
    "rl_problems_total": 1184,
    "rl_context_count": 303,
    "rl_algo_count": 881,
}

EXTRA_WRAPPER_PHRASES: tuple[str, ...] = (
    "Implement this Swift function according to its doc comment and signature:",
    "Provide only the complete Swift code inside one ```swift fenced block.",
    "Complete the following Swift function.",
    "Return only the complete Swift implementation (including the full function "
    "declaration and any needed imports or helpers) in a single ```swift code block.",
    "Do not include tests, assert statements, or example usage.",
)

DEEPSEEK_SOURCES: frozenset[str] = frozenset({
    "r3_deepseek_algo_unit",
    "r3_deepseek_context_unit",
})

EXTRA_LINEAGE_KEYS: tuple[str, ...] = LINEAGE_KEYS + (
    "derived_from",
    "parent_row_id",
    "source_row_id",
)

_SWIFT_FENCE_RE = re.compile(r"```(?:swift)?[^\n]*\n(.*?)```", re.S | re.I)


def _strip_all_wrappers(text: str) -> str:
    s = strip_prompt_boilerplate(text or "")
    for phrase in EXTRA_WRAPPER_PHRASES:
        s = s.replace(phrase, " ")
    return normalize_text(s)


def _strict_read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Read JSONL strictly, catching empty files, invalid UTF-8, truncated/malformed lines, and non-dict rows."""
    issues: list[str] = []
    rows: list[dict[str, Any]] = []
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return [], [f"{path.name}: read error: {exc}"]

    if not raw or not raw.strip():
        return [], [f"{path.name}: file is empty"]
    if b"\x00" in raw:
        return [], [f"{path.name}: contains NUL byte(s), possible truncation/corruption"]

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [], [f"{path.name}: invalid UTF-8: {exc}"]

    lines = text.splitlines()
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            issues.append(f"{path.name}:{lineno}: blank line in JSONL")
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            issues.append(f"{path.name}:{lineno}: malformed/truncated JSON: {exc}")
            continue
        if not isinstance(obj, dict):
            issues.append(f"{path.name}:{lineno}: JSON row must be an object, got {type(obj).__name__}")
            continue
        rows.append(obj)

    if not rows and not issues:
        issues.append(f"{path.name}: zero valid rows")
    return rows, issues


def _strict_read_json(path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return None, [f"{path.name}: read error: {exc}"]
    if not raw or not raw.strip():
        return None, [f"{path.name}: file is empty"]
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, [f"{path.name}: malformed JSON: {exc}"]
    if not isinstance(obj, dict):
        return None, [f"{path.name}: report root must be a JSON object"]
    return obj, []


def _extract_messages_fields(messages: list[Any]) -> tuple[str, str, str]:
    sys_parts: list[str] = []
    usr_parts: list[str] = []
    ast_parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip().lower()
        content = str(msg.get("content") or "")
        if role == "system":
            sys_parts.append(content)
        elif role == "user":
            usr_parts.append(content)
        elif role == "assistant":
            ast_parts.append(content)
    return "\n".join(sys_parts).strip(), "\n".join(usr_parts).strip(), "\n".join(ast_parts).strip()


def _extract_mbpp_inner_prompt(user_prompt: str, nested_prompt: str = "") -> str:
    """Extract canonical MBPP Swift prompt body across nested problem.prompt or Template 0/1 wrappers."""
    if nested_prompt and nested_prompt.strip():
        return nested_prompt.strip()
    m = _SWIFT_FENCE_RE.search(user_prompt or "")
    if m and m.group(1).strip():
        return m.group(1).strip()
    return (user_prompt or "").strip()


def normalize_export_row(
    row: dict[str, Any],
    *,
    split: str,
    row_index: int,
) -> dict[str, Any]:
    """Normalize any real v3 export row (DeepSeek, MBPP nested, HF, auto_context_split, alternate wrappers)."""
    schema_errors: list[str] = []
    source = str(row.get("source") or "").strip()
    if not source:
        schema_errors.append(f"{split}[{row_index}]: missing non-empty 'source'")

    is_rl = split == "rl_problems"
    kind = str(row.get("kind") or "").strip()

    # Detect and unpack alternate wrappers
    wrapper_style = "standard_sft" if not is_rl else "deepseek_rl"
    system_txt = ""
    user_txt = ""
    assistant_txt = ""
    context_txt = ""
    tests_txt = ""
    nested_problem: dict[str, Any] | None = None
    nested_problem_prompt = ""
    nested_problem_name = ""

    if isinstance(row.get("messages"), list):
        wrapper_style = "messages_chat"
        system_txt, user_txt, assistant_txt = _extract_messages_fields(row["messages"])
        if row.get("user") and not user_txt:
            user_txt = str(row["user"])
        if row.get("assistant") and not assistant_txt:
            assistant_txt = str(row["assistant"])
        if row.get("system") and not system_txt:
            system_txt = str(row["system"])
    else:
        system_txt = str(row.get("system") or "")
        if row.get("user") is not None:
            user_txt = str(row.get("user") or "")
        elif row.get("instruction") is not None:
            wrapper_style = "instruction_output"
            user_txt = str(row.get("instruction") or "")
        elif row.get("prompt") is not None:
            wrapper_style = "prompt_response"
            user_txt = str(row.get("prompt") or "")
        elif isinstance(row.get("problem"), str):
            wrapper_style = "problem_solution"
            user_txt = str(row.get("problem") or "")

        if row.get("assistant") is not None:
            assistant_txt = str(row.get("assistant") or "")
        elif row.get("output") is not None:
            assistant_txt = str(row.get("output") or "")
        elif row.get("response") is not None:
            assistant_txt = str(row.get("response") or "")
        elif row.get("solution") is not None:
            assistant_txt = str(row.get("solution") or "")

    # Unpack MBPP nested `problem` schema (`problem.prompt`, `problem.tests`, `problem.name`)
    if isinstance(row.get("problem"), dict):
        nested_problem = row["problem"]
        wrapper_style = "mbpp_nested_rl" if is_rl else "mbpp_nested_sft"
        nested_problem_prompt = str(nested_problem.get("prompt") or "")
        nested_problem_name = str(nested_problem.get("name") or "").strip()
        tests_txt = str(nested_problem.get("tests") or row.get("tests") or "")
    else:
        tests_txt = str(row.get("tests") or "")

    # Extract embedded context / entrypoint from prompt if explicit context is absent
    embedded_ctx, embedded_ent = extract_prompt_context_and_entrypoint(user_txt)
    explicit_ctx = str(row.get("context") or "")
    context_txt = explicit_ctx if explicit_ctx.strip() else embedded_ctx
    entrypoint_txt = str(row.get("entrypoint") or embedded_ent or "")
    if not entrypoint_txt and nested_problem_prompt.strip():
        entrypoint_txt = nested_problem_prompt.strip()

    # Combine user prompt + nested problem.prompt so nothing in problem.prompt can hide from dedup
    combined_prompt = user_txt
    if nested_problem_prompt and nested_problem_prompt.strip() not in user_txt:
        combined_prompt = f"{user_txt}\n\n{nested_problem_prompt}".strip()

    # Validate required fields per schema
    if is_rl:
        if not combined_prompt.strip():
            schema_errors.append(f"{split}[{row_index}]: missing prompt/user text")
        if kind == "multipl_e" or source == "mbpp_swift":
            if nested_problem is None:
                schema_errors.append(f"{split}[{row_index}]: MBPP RL row missing nested 'problem' dict")
            else:
                if not nested_problem_prompt.strip():
                    schema_errors.append(f"{split}[{row_index}]: MBPP RL row missing 'problem.prompt'")
                if not tests_txt.strip():
                    schema_errors.append(f"{split}[{row_index}]: MBPP RL row missing 'problem.tests'")
            if not str(row.get("id") or "").strip():
                schema_errors.append(f"{split}[{row_index}]: MBPP RL row missing 'id'")
        else:
            if not str(row.get("id") or "").strip():
                schema_errors.append(f"{split}[{row_index}]: RL row missing 'id'")
            if not tests_txt.strip():
                schema_errors.append(f"{split}[{row_index}]: RL row missing non-empty 'tests'")
            if source == "r3_deepseek_context_unit" and not explicit_ctx.strip():
                schema_errors.append(f"{split}[{row_index}]: context_unit RL row missing non-empty 'context'")
    else:
        # SFT rows: ID is optional for HF, MBPP SFT, and auto_context_split, required for DeepSeek SFT
        if not combined_prompt.strip():
            schema_errors.append(f"{split}[{row_index}]: SFT row missing non-empty user/prompt text")
        if not assistant_txt.strip():
            schema_errors.append(f"{split}[{row_index}]: SFT row missing non-empty assistant/solution text")

    # Collect EVERY ID and lineage token BEFORE any content deduplication
    raw_ids: list[str] = []
    for k in ("id", "problem_id", "seed_id"):
        v = row.get(k)
        if v is not None and str(v).strip():
            raw_ids.append(str(v).strip())
    if nested_problem_name:
        raw_ids.append(nested_problem_name)
        raw_ids.append(f"mbpp_swift:{nested_problem_name}")
    raw_ids = sorted(set(raw_ids))

    lineage_tokens: set[str] = set()
    for tok in raw_ids:
        lineage_tokens.add(tok)
        norm_tok = normalize_lineage_token(tok)
        if norm_tok:
            lineage_tokens.add(norm_tok)
    for k in EXTRA_LINEAGE_KEYS:
        v = row.get(k)
        if v is not None and str(v).strip():
            sv = str(v).strip()
            lineage_tokens.add(sv)
            norm_tok = normalize_lineage_token(sv)
            if norm_tok:
                lineage_tokens.add(norm_tok)

    # Canonical content hashes for duplicate collapse & pinned subset comparison
    code_only = extract_all_fenced_or_raw(assistant_txt)
    prompt_norm_for_key = _strip_all_wrappers(combined_prompt)
    code_norm = normalize_swift_code(code_only)
    ctx_norm = normalize_swift_code(context_txt)
    tests_norm = normalize_swift_code(tests_txt)

    content_key = hashlib.sha256(
        f"{'rl' if is_rl else 'sft'}\x00{prompt_norm_for_key}\x00{code_norm}\x00{ctx_norm}\x00{tests_norm}".encode(
            "utf-8"
        )
    ).hexdigest()

    # Exact content key preserving raw user text for strict duplicate tracking within source
    exact_row_key = hashlib.sha256(
        f"{'rl' if is_rl else 'sft'}\x00{normalize_text(combined_prompt)}\x00{code_norm}\x00{ctx_norm}\x00{tests_norm}".encode(
            "utf-8"
        )
    ).hexdigest()

    is_derived = (
        source == "auto_context_split"
        or "split" in source.lower()
        or "derived" in source.lower()
        or bool(row.get("derived_from"))
    )

    mbpp_prompt_norm = ""
    if source in ("mbpp_swift", "mbpp_swift_verified") or kind == "multipl_e":
        inner = _extract_mbpp_inner_prompt(user_txt, nested_problem_prompt)
        mbpp_prompt_norm = normalize_swift_code(inner)

    canonical_record: dict[str, Any] = {
        "id": raw_ids[0] if raw_ids else f"{split}:{row_index}",
        "source": source,
        "system": system_txt,
        "user": combined_prompt,
        "assistant": assistant_txt,
        "context": context_txt,
        "entrypoint": entrypoint_txt,
        "tests": tests_txt,
    }
    for k in LINEAGE_KEYS:
        if row.get(k) is not None and str(row.get(k)).strip():
            canonical_record[k] = str(row[k]).strip()

    return {
        "split": split,
        "row_index": row_index,
        "source": source,
        "kind": kind,
        "wrapper_style": wrapper_style,
        "has_explicit_id": bool(str(row.get("id") or "").strip()),
        "explicit_id": str(row.get("id") or "").strip(),
        "raw_ids": raw_ids,
        "lineage_tokens": sorted(lineage_tokens),
        "is_derived": is_derived,
        "explicit_parent_ids": sorted(
            {
                str(row[k]).strip()
                for k in ("parent_id", "derived_from", "origin_id", "source_id", "root_id")
                if row.get(k) is not None and str(row[k]).strip()
            }
        ),
        "has_explicit_context": bool(explicit_ctx.strip()),
        "user": combined_prompt,
        "raw_user": user_txt,
        "assistant": assistant_txt,
        "code_only": code_only,
        "context": context_txt,
        "entrypoint": entrypoint_txt,
        "tests": tests_txt,
        "prompt_norm": prompt_norm_for_key,
        "code_norm": code_norm,
        "context_norm": ctx_norm,
        "tests_norm": tests_norm,
        "mbpp_prompt_norm": mbpp_prompt_norm,
        "content_key": content_key,
        "exact_row_key": exact_row_key,
        "canonical_record": canonical_record,
        "schema_errors": schema_errors,
    }


def _build_content_clusters(
    norm_rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Collapse equal content ONLY AFTER preserving every occurrence, ID, source, split, and lineage token."""
    clusters: dict[str, dict[str, Any]] = {}
    weighted_dups_by_split: Counter[str] = Counter()
    seen_split_keys: set[tuple[str, str]] = set()

    for nr in norm_rows:
        ck = nr["content_key"]
        split = nr["split"]
        if (split, ck) in seen_split_keys:
            weighted_dups_by_split[split] += 1
        else:
            seen_split_keys.add((split, ck))

        if ck not in clusters:
            clusters[ck] = {
                "content_key": ck,
                "representative": nr,
                "occurrences": [],
                "splits": set(),
                "sources": set(),
                "explicit_ids": set(),
                "raw_ids": set(),
                "lineage_tokens": set(),
                "is_derived": False,
                "explicit_parent_ids": set(),
                "wrapper_styles": set(),
            }
        c = clusters[ck]
        c["occurrences"].append({
            "split": split,
            "row_index": nr["row_index"],
            "source": nr["source"],
            "explicit_id": nr["explicit_id"],
            "wrapper_style": nr["wrapper_style"],
        })
        c["splits"].add(split)
        c["sources"].add(nr["source"])
        if nr["explicit_id"]:
            c["explicit_ids"].add(nr["explicit_id"])
        c["raw_ids"].update(nr["raw_ids"])
        c["lineage_tokens"].update(nr["lineage_tokens"])
        c["is_derived"] = c["is_derived"] or nr["is_derived"]
        c["explicit_parent_ids"].update(nr["explicit_parent_ids"])
        c["wrapper_styles"].add(nr["wrapper_style"])

    return clusters, dict(weighted_dups_by_split)


def _fingerprint_with_preserved_lineage(
    canonical_record: dict[str, Any],
    *,
    label: str,
    preserved_ids: set[str],
    preserved_lineage: set[str],
) -> RecordFingerprint:
    base_fp = fingerprint_record(canonical_record, label=label)
    all_lineage = set(base_fp.lineage_ids) | preserved_lineage | preserved_ids
    return RecordFingerprint(
        label=base_fp.label,
        record_id=base_fp.record_id,
        family_id=base_fp.family_id,
        lineage_ids=frozenset(all_lineage),
        prompt_raw_hash=base_fp.prompt_raw_hash,
        prompt_stripped_hash=base_fp.prompt_stripped_hash,
        code_norm_hash=base_fp.code_norm_hash,
        context_norm_hash=base_fp.context_norm_hash,
        tests_norm_hash=base_fp.tests_norm_hash,
        entrypoint_norm_hash=base_fp.entrypoint_norm_hash,
        prompt_words=base_fp.prompt_words,
        prompt_ngrams=base_fp.prompt_ngrams,
        code_5grams=base_fp.code_5grams,
        code_ngrams=base_fp.code_ngrams,
        decl_signatures=base_fp.decl_signatures,
    )


def _resolve_derived_parents(
    clusters: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Resolve derived copies (e.g. `auto_context_split`) to parent SFT clusters; flag ambiguous/orphan parents."""
    sft_non_derived: list[dict[str, Any]] = []
    sft_derived: list[dict[str, Any]] = []
    by_id_or_lineage: dict[str, set[str]] = defaultdict(set)

    for ck, cl in clusters.items():
        if not (cl["splits"] & {"sft_train", "sft_val"}):
            continue
        if cl["is_derived"]:
            sft_derived.append(cl)
        else:
            sft_non_derived.append(cl)
            for tok in cl["explicit_ids"] | cl["raw_ids"] | cl["lineage_tokens"]:
                if tok:
                    by_id_or_lineage[tok].add(ck)

    # Precompute extract_context_split signature and normalized code on non-derived parents
    parent_info: list[tuple[str, dict[str, Any], str, str, str]] = []
    for pcl in sft_non_derived:
        rep = pcl["representative"]
        split_res = extract_context_split(rep["raw_user"], rep["code_only"])
        ext_ctx_norm = normalize_swift_code(split_res[1]) if split_res else ""
        ext_sol_norm = normalize_swift_code(split_res[3]) if split_res else ""
        parent_info.append((pcl["content_key"], pcl, rep["code_norm"], ext_ctx_norm, ext_sol_norm))

    resolved_links: list[dict[str, Any]] = []
    cross_split_derived_links: list[dict[str, Any]] = []
    unresolved_derived: list[dict[str, Any]] = []

    for dcl in sorted(sft_derived, key=lambda x: x["content_key"]):
        rep = dcl["representative"]
        d_ctx = rep["context_norm"]
        d_sol = rep["code_norm"]
        matched_parent_cks: set[str] = set()
        match_reasons: dict[str, str] = {}

        # 1. Explicit parent/origin/derived_from lineage match
        for pid in sorted(dcl["explicit_parent_ids"]):
            for pck in by_id_or_lineage.get(pid, set()):
                matched_parent_cks.add(pck)
                match_reasons[pck] = f"explicit_parent_id:{pid}"

        # 2. Content/split reconstruction match against non-derived SFT rows
        if d_ctx and d_sol:
            for pck, _pcl, p_code_norm, ext_ctx_norm, ext_sol_norm in parent_info:
                if ext_ctx_norm and ext_sol_norm and ext_ctx_norm == d_ctx and ext_sol_norm == d_sol:
                    matched_parent_cks.add(pck)
                    match_reasons.setdefault(pck, "exact_context_split_reconstruction")
                elif p_code_norm and (d_ctx in p_code_norm) and (d_sol in p_code_norm):
                    matched_parent_cks.add(pck)
                    match_reasons.setdefault(pck, "substring_context_and_solution_in_parent")

        if len(matched_parent_cks) == 1:
            pck = next(iter(matched_parent_cks))
            pcl = clusters[pck]
            link = {
                "derived_content_key": dcl["content_key"],
                "derived_splits": sorted(dcl["splits"]),
                "derived_sources": sorted(dcl["sources"]),
                "derived_occurrences": dcl["occurrences"],
                "parent_content_key": pck,
                "parent_splits": sorted(pcl["splits"]),
                "parent_sources": sorted(pcl["sources"]),
                "parent_ids": sorted(pcl["explicit_ids"]),
                "reason": match_reasons[pck],
            }
            resolved_links.append(link)
            if dcl["splits"] != pcl["splits"]:
                cross_split_derived_links.append(link)
        elif len(matched_parent_cks) > 1:
            unresolved_derived.append({
                "kind": "ambiguous_parent",
                "derived_content_key": dcl["content_key"],
                "derived_splits": sorted(dcl["splits"]),
                "derived_sources": sorted(dcl["sources"]),
                "derived_occurrences": dcl["occurrences"],
                "candidate_parent_content_keys": sorted(matched_parent_cks),
                "candidate_parent_reasons": {k: match_reasons[k] for k in sorted(matched_parent_cks)},
            })
        else:
            unresolved_derived.append({
                "kind": "unresolved_derived_parent",
                "derived_content_key": dcl["content_key"],
                "derived_splits": sorted(dcl["splits"]),
                "derived_sources": sorted(dcl["sources"]),
                "derived_occurrences": dcl["occurrences"],
                "note": "No matching parent SFT row found in sft_train or sft_val.",
            })

    return {
        "derived_cluster_count": len(sft_derived),
        "resolved_links": resolved_links,
        "cross_split_derived_links": cross_split_derived_links,
        "unresolved_derived": unresolved_derived,
    }


def _reconcile_against_pinned_v3(
    *,
    sft_norm_rows: list[dict[str, Any]],
    rl_norm_rows: list[dict[str, Any]],
    pinned_sft_rows: list[dict[str, Any]],
    pinned_rl_rows: list[dict[str, Any]],
    public_dedup: HeldOutDedup,
) -> dict[str, Any]:
    """Compare actual historical exports against pinned 794-row DeepSeek subset by BOTH ID and content."""
    # Precompute current public-dedup status on pinned rows (matching scripts/colab_round3_data.py lines 285-286)
    pinned_sft_public_drop: set[str] = set()
    pinned_sft_by_id: dict[str, dict[str, Any]] = {}
    pinned_sft_by_content: dict[str, list[str]] = defaultdict(list)
    for idx, r in enumerate(pinned_sft_rows):
        nr = normalize_export_row(r, split="sft_train", row_index=idx)
        rid = nr["explicit_id"]
        pinned_sft_by_id[rid] = nr
        pinned_sft_by_content[nr["content_key"]].append(rid)
        if public_dedup.check(r.get("user", ""), r.get("assistant", ""))[0]:
            pinned_sft_public_drop.add(rid)

    pinned_rl_public_drop: set[str] = set()
    pinned_rl_by_id: dict[str, dict[str, Any]] = {}
    pinned_rl_by_content: dict[str, list[str]] = defaultdict(list)
    for idx, r in enumerate(pinned_rl_rows):
        nr = normalize_export_row(r, split="rl_problems", row_index=idx)
        rid = nr["explicit_id"]
        pinned_rl_by_id[rid] = nr
        pinned_rl_by_content[nr["content_key"]].append(rid)
        if public_dedup.check(r.get("user", ""), r.get("context", ""))[0]:
            pinned_rl_public_drop.add(rid)

    def _reconcile_side(
        export_rows: list[dict[str, Any]],
        pinned_by_id: dict[str, dict[str, Any]],
        pinned_by_content: dict[str, list[str]],
        pinned_public_drop: set[str],
        side_name: str,
    ) -> dict[str, Any]:
        export_ds_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
        export_all_by_content: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for nr in export_rows:
            export_all_by_content[nr["content_key"]].append(nr)
            if nr["source"] in DEEPSEEK_SOURCES or nr["explicit_id"] in pinned_by_id:
                export_ds_by_id[nr["explicit_id"]].append(nr)

        matched_id_and_content: list[str] = []
        matched_id_content_changed: list[dict[str, Any]] = []
        matched_content_only: list[dict[str, Any]] = []
        missing_explained_public_dedup: list[str] = []
        missing_unexplained: list[str] = []
        extra_content_matched_pinned: list[dict[str, Any]] = []
        extra_unexplained: list[dict[str, Any]] = []
        multiplicity_by_id: dict[str, dict[str, int]] = {}

        for pid in sorted(pinned_by_id):
            pnr = pinned_by_id[pid]
            if pid in export_ds_by_id:
                ex_list = export_ds_by_id[pid]
                multiplicity_by_id[pid] = dict(Counter(x["split"] for x in ex_list))
                content_keys = {x["content_key"] for x in ex_list}
                if content_keys == {pnr["content_key"]}:
                    matched_id_and_content.append(pid)
                else:
                    matched_id_content_changed.append({
                        "side": side_name,
                        "id": pid,
                        "pinned_content_key": pnr["content_key"],
                        "export_content_keys": sorted(content_keys),
                        "export_splits": sorted({x["split"] for x in ex_list}),
                    })
            elif pnr["content_key"] in export_all_by_content:
                ex_list = export_all_by_content[pnr["content_key"]]
                matched_content_only.append({
                    "side": side_name,
                    "pinned_id": pid,
                    "export_ids": sorted({x["explicit_id"] for x in ex_list if x["explicit_id"]}),
                    "export_sources": sorted({x["source"] for x in ex_list}),
                    "export_splits": sorted({x["split"] for x in ex_list}),
                    "explanation": "Content matches pinned row but export ID is missing or different.",
                })
            elif pid in pinned_public_drop:
                missing_explained_public_dedup.append(pid)
            else:
                missing_unexplained.append(pid)

        # Check extra DeepSeek rows in export whose ID is not in pinned_by_id
        for eid, ex_list in sorted(export_ds_by_id.items()):
            if eid in pinned_by_id:
                continue
            cks = sorted({x["content_key"] for x in ex_list})
            matched_pinned = sorted({
                pid for ck in cks for pid in pinned_by_content.get(ck, [])
            })
            entry = {
                "side": side_name,
                "export_id": eid or "<missing_id>",
                "sources": sorted({x["source"] for x in ex_list}),
                "splits": sorted({x["split"] for x in ex_list}),
                "count": len(ex_list),
                "matched_pinned_ids_by_content": matched_pinned,
            }
            if matched_pinned:
                extra_content_matched_pinned.append(entry)
            else:
                extra_unexplained.append(entry)

        return {
            "side": side_name,
            "pinned_total": len(pinned_by_id),
            "matched_id_and_content_count": len(matched_id_and_content),
            "matched_id_content_changed": matched_id_content_changed,
            "matched_content_only": matched_content_only,
            "missing_explained_by_current_public_dedup": missing_explained_public_dedup,
            "missing_unexplained": missing_unexplained,
            "extra_content_matched_pinned": extra_content_matched_pinned,
            "extra_unexplained": extra_unexplained,
            "unique_deepseek_ids_in_export": len([k for k in export_ds_by_id if k]),
            "sft_train_copy_multiplicity_summary": (
                dict(Counter(v.get("sft_train", 0) for v in multiplicity_by_id.values()))
                if side_name == "sft"
                else None
            ),
        }

    sft_rec = _reconcile_side(
        sft_norm_rows, pinned_sft_by_id, pinned_sft_by_content, pinned_sft_public_drop, "sft"
    )
    rl_rec = _reconcile_side(
        rl_norm_rows, pinned_rl_by_id, pinned_rl_by_content, pinned_rl_public_drop, "rl"
    )
    return {
        "sft": sft_rec,
        "rl": rl_rec,
        "note": (
            "Compares actual exports against pinned 794-row DeepSeek files by both ID and content "
            "without assuming a regenerated v3 run is identical."
        ),
    }


def audit_historical_v3_exposure(
    export_dir: Path = DEFAULT_HISTORICAL_EXPORT_DIR,
    *,
    r4_sft_rows: list[dict[str, Any]] | None = None,
    r4_rl_rows: list[dict[str, Any]] | None = None,
    r4_blocked_family_ids: set[str] | None = None,
    expected_r4_pair_count: int = 438,
    expected_counts: dict[str, int] | None = EXPECTED_HISTORICAL_V3_COUNTS,
    expected_file_sha256: dict[str, str] | None = None,
    pinned_v3_sft_rows: list[dict[str, Any]] | None = None,
    pinned_v3_rl_rows: list[dict[str, Any]] | None = None,
    expected_pinned_v3_count: int = 794,
    public_eval_files: dict[str, Path] | None = None,
    verify_frozen_manifest: bool = True,
    require_exact_pinned_reconciliation: bool = True,
) -> dict[str, Any]:
    """Fail-closed, read-only historical v3 exposure and coverage audit.

    Separates `coverage_valid` and `reference_indexes_complete` from `clearance_granted`.
    Never grants clearance when any file, reference index, or schema check is incomplete,
    when any unresolved match exists, or when any unblocked Round 4 family overlaps.
    """
    # 1. Check archive presence first (read-only; never creates stand-ins)
    present_files = [name for name in REQUIRED_EXPORT_FILES if (export_dir / name).exists()]
    missing_files = [name for name in REQUIRED_EXPORT_FILES if not (export_dir / name).exists()]
    present_sha256 = {name: file_sha256(export_dir / name) for name in present_files}

    if missing_files:
        return {
            "status": "missing_inputs",
            "coverage_valid": False,
            "reference_indexes_complete": False,
            "clearance_granted": False,
            "export_dir": str(export_dir),
            "present_files": present_files,
            "missing_files": missing_files,
            "file_sha256": present_sha256,
            "coverage_issues": [f"Missing historical export file(s): {', '.join(missing_files)}"],
            "note": (
                "Full historical v3 exports under round3/swift_data_v3/ are absent locally. "
                "No clearance granted; read-only recovery requires explicit user approval."
            ),
        }

    coverage_issues: list[str] = []
    reference_issues: list[str] = []

    # 2. Verify optional pinned export file hashes
    if expected_file_sha256:
        for fname, exp_sha in sorted(expected_file_sha256.items()):
            actual = present_sha256.get(fname)
            if actual != exp_sha:
                coverage_issues.append(
                    f"Export SHA-256 mismatch for {fname}: {actual} != {exp_sha}"
                )

    # 3. Verify complete reference indexes (all 3 public eval files, all 438 R4 pairs, both pinned v3 files)
    manifest_hash: str | None = None
    if verify_frozen_manifest:
        try:
            m_info = verify_frozen_manifest_bindings(MANIFEST_PATH)
            manifest_hash = m_info["manifest_hash"]
        except Exception as exc:
            reference_issues.append(f"Frozen manifest verification failed: {exc}")

    # Public eval files (all 3 required)
    pub_files = public_eval_files if public_eval_files is not None else DEFAULT_PUBLIC_EVAL_FILES
    required_pub_keys = {"swifteval", "humaneval_swift", "baseline_prompts"}
    if not required_pub_keys.issubset(set(pub_files)):
        reference_issues.append(
            f"Incomplete public eval file set: missing {sorted(required_pub_keys - set(pub_files))}"
        )
    pub_counts: dict[str, int] = {}
    public_dedup: HeldOutDedup | None = None
    if not reference_issues or required_pub_keys.issubset(set(pub_files)):
        for k in sorted(required_pub_keys):
            p = pub_files.get(k)
            if p is None or not Path(p).exists():
                reference_issues.append(f"Missing public eval reference file: {k} ({p})")
            else:
                prows, piss = _strict_read_jsonl(Path(p))
                if piss:
                    reference_issues.append(f"Invalid public eval reference file {k}: {piss[0]}")
                pub_counts[k] = len(prows)
        if not reference_issues:
            try:
                public_dedup = HeldOutDedup(
                    swifteval_path=Path(pub_files["swifteval"]),
                    humaneval_path=Path(pub_files["humaneval_swift"]),
                    baseline_prompts_path=Path(pub_files["baseline_prompts"]),
                    require_files=True,
                )
            except Exception as exc:
                reference_issues.append(f"Failed to load HeldOutDedup: {exc}")

    # Pinned v3 files (both required)
    if pinned_v3_sft_rows is None or pinned_v3_rl_rows is None:
        psft_p = DEFAULT_PRIOR_V3_FILES["v3_deepseek_sft"]
        prl_p = DEFAULT_PRIOR_V3_FILES["v3_deepseek_rl"]
        if not psft_p.exists() or not prl_p.exists():
            reference_issues.append("Missing pinned local v3 DeepSeek SFT/RL files")
            pinned_sft_loaded: list[dict[str, Any]] = []
            pinned_rl_loaded: list[dict[str, Any]] = []
        else:
            pinned_sft_loaded, iss1 = _strict_read_jsonl(psft_p)
            pinned_rl_loaded, iss2 = _strict_read_jsonl(prl_p)
            reference_issues.extend(iss1 + iss2)
    else:
        pinned_sft_loaded = list(pinned_v3_sft_rows)
        pinned_rl_loaded = list(pinned_v3_rl_rows)

    if len(pinned_sft_loaded) != expected_pinned_v3_count or len(pinned_rl_loaded) != expected_pinned_v3_count:
        reference_issues.append(
            f"Incomplete pinned v3 subset: got {len(pinned_sft_loaded)} SFT / {len(pinned_rl_loaded)} RL, "
            f"expected {expected_pinned_v3_count}/{expected_pinned_v3_count}"
        )
    else:
        try:
            join_paired_sft_rl(pinned_sft_loaded, pinned_rl_loaded, label="pinned v3")
        except ValueError as exc:
            reference_issues.append(f"Pinned v3 pairing error: {exc}")

    # Round 4 complete paired reference index (all 438 pairs including blocked rows)
    r4_joined_rows: list[dict[str, Any]] = []
    if r4_sft_rows is None or r4_rl_rows is None:
        reference_issues.append(
            "Missing Round 4 SFT/RL reference index (must pass complete paired Round 4 rows including blocked families)"
        )
    else:
        if len(r4_sft_rows) != expected_r4_pair_count or len(r4_rl_rows) != expected_r4_pair_count:
            reference_issues.append(
                f"Incomplete Round 4 index: got {len(r4_sft_rows)} SFT / {len(r4_rl_rows)} RL, "
                f"expected {expected_r4_pair_count}/{expected_r4_pair_count}"
            )
        else:
            missing_fids = [
                r.get("id") for r in r4_sft_rows if not str(r.get("family_id") or "").strip()
            ]
            if missing_fids:
                reference_issues.append(f"Round 4 SFT rows missing family_id: {missing_fids[:5]}")
            try:
                r4_joined_rows = join_paired_sft_rl(r4_sft_rows, r4_rl_rows, label="Round 4")
            except ValueError as exc:
                reference_issues.append(f"Round 4 SFT/RL pairing error: {exc}")

    reference_indexes_complete = (len(reference_issues) == 0)

    # 4. Strict parse of all 4 historical export files
    sft_train_raw, train_parse_issues = _strict_read_jsonl(export_dir / "sft_train.jsonl")
    sft_val_raw, val_parse_issues = _strict_read_jsonl(export_dir / "sft_val.jsonl")
    rl_probs_raw, rl_parse_issues = _strict_read_jsonl(export_dir / "rl_problems.jsonl")
    report, report_parse_issues = _strict_read_json(export_dir / "round3_data_report.json")
    coverage_issues.extend(train_parse_issues + val_parse_issues + rl_parse_issues + report_parse_issues)

    # 5. Validate report counts, expected historical counts, and per-source totals
    actual_counts = {
        "sft_train_rows": len(sft_train_raw),
        "sft_val_rows": len(sft_val_raw),
        "rl_problems_total": len(rl_probs_raw),
    }
    actual_train_by_source = dict(Counter(str(r.get("source") or "") for r in sft_train_raw))
    actual_val_by_source = dict(Counter(str(r.get("source") or "") for r in sft_val_raw))
    actual_rl_by_source = dict(Counter(str(r.get("source") or "") for r in rl_probs_raw))
    actual_rl_ctx_count = sum(1 for r in rl_probs_raw if str(r.get("context") or "").strip())
    actual_rl_algo_count = len(rl_probs_raw) - actual_rl_ctx_count
    actual_counts["rl_context_count"] = actual_rl_ctx_count
    actual_counts["rl_algo_count"] = actual_rl_algo_count

    if report is not None:
        for k in ("sft_train_rows", "sft_val_rows", "rl_problems_total"):
            if k not in report or not isinstance(report[k], int):
                coverage_issues.append(f"round3_data_report.json missing integer field '{k}'")
            elif report[k] != actual_counts[k]:
                coverage_issues.append(
                    f"Report count mismatch for {k}: report={report[k]} != actual={actual_counts[k]}"
                )
        for k in ("rl_context_count", "rl_algo_count"):
            if k in report and report[k] != actual_counts[k]:
                coverage_issues.append(
                    f"Report count mismatch for {k}: report={report[k]} != actual={actual_counts[k]}"
                )
        # Source totals validation
        rep_train_src = report.get("train_by_source")
        if not isinstance(rep_train_src, dict) or not rep_train_src:
            coverage_issues.append("round3_data_report.json missing non-empty 'train_by_source'")
        else:
            if sum(rep_train_src.values()) != len(sft_train_raw):
                coverage_issues.append(
                    f"report.train_by_source sum {sum(rep_train_src.values())} != sft_train_rows {len(sft_train_raw)}"
                )
            if dict(rep_train_src) != actual_train_by_source:
                coverage_issues.append(
                    f"report.train_by_source {dict(rep_train_src)} != actual {actual_train_by_source}"
                )

        rep_rl_src = report.get("rl_by_source")
        if not isinstance(rep_rl_src, dict) or not rep_rl_src:
            coverage_issues.append("round3_data_report.json missing non-empty 'rl_by_source'")
        else:
            if sum(rep_rl_src.values()) != len(rl_probs_raw):
                coverage_issues.append(
                    f"report.rl_by_source sum {sum(rep_rl_src.values())} != rl_problems_total {len(rl_probs_raw)}"
                )
            if dict(rep_rl_src) != actual_rl_by_source:
                coverage_issues.append(
                    f"report.rl_by_source {dict(rep_rl_src)} != actual {actual_rl_by_source}"
                )

        if "val_by_source" in report and isinstance(report["val_by_source"], dict):
            if dict(report["val_by_source"]) != actual_val_by_source:
                coverage_issues.append(
                    f"report.val_by_source {dict(report['val_by_source'])} != actual {actual_val_by_source}"
                )

        if isinstance(report.get("mbpp_stats"), dict) and "rl_problems" in report["mbpp_stats"]:
            if report["mbpp_stats"]["rl_problems"] != actual_rl_by_source.get("mbpp_swift", 0):
                coverage_issues.append(
                    f"report.mbpp_stats.rl_problems={report['mbpp_stats']['rl_problems']} "
                    f"!= actual mbpp_swift RL count={actual_rl_by_source.get('mbpp_swift', 0)}"
                )

    if expected_counts is not None:
        for k, exp_val in sorted(expected_counts.items()):
            if k in actual_counts and actual_counts[k] != exp_val:
                coverage_issues.append(
                    f"Expected historical count mismatch for {k}: actual={actual_counts[k]} != expected={exp_val}"
                )

    # 6. Normalize every row across all 3 splits and validate required fields
    sft_train_norm = [
        normalize_export_row(r, split="sft_train", row_index=i) for i, r in enumerate(sft_train_raw)
    ]
    sft_val_norm = [
        normalize_export_row(r, split="sft_val", row_index=i) for i, r in enumerate(sft_val_raw)
    ]
    rl_norm = [
        normalize_export_row(r, split="rl_problems", row_index=i) for i, r in enumerate(rl_probs_raw)
    ]
    all_norm_rows = sft_train_norm + sft_val_norm + rl_norm

    schema_errors: list[str] = []
    for nr in all_norm_rows:
        schema_errors.extend(nr["schema_errors"])
    if schema_errors:
        coverage_issues.append(
            f"Schema validation failed on {len(schema_errors)} field check(s): {schema_errors[:5]}"
        )

    # Check report.auto_context_splits_unique consistency if present
    all_sft_norm = sft_train_norm + sft_val_norm
    clusters, weighted_dups_by_split = _build_content_clusters(all_norm_rows)

    if report is not None and "auto_context_splits_unique" in report:
        unique_auto_splits = sum(
            1
            for cl in clusters.values()
            if "auto_context_split" in cl["sources"] and (cl["splits"] & {"sft_train", "sft_val"})
        )
        if report["auto_context_splits_unique"] != unique_auto_splits:
            coverage_issues.append(
                f"report.auto_context_splits_unique={report['auto_context_splits_unique']} "
                f"!= actual unique auto_context_split clusters={unique_auto_splits}"
            )

    coverage_valid = (len(coverage_issues) == 0) and reference_indexes_complete

    # If coverage or reference indexes are invalid, fail closed immediately without inferring clearance!
    if not coverage_valid:
        return {
            "status": "invalid_coverage",
            "coverage_valid": False,
            "reference_indexes_complete": reference_indexes_complete,
            "clearance_granted": False,
            "export_dir": str(export_dir),
            "manifest_hash": manifest_hash,
            "file_sha256": present_sha256,
            "coverage_issues": coverage_issues,
            "reference_issues": reference_issues,
            "schema_error_count": len(schema_errors),
            "schema_errors_sample": schema_errors[:10],
            "counts_and_sources": {
                "actual_counts": actual_counts,
                "report_counts": (
                    {k: report.get(k) for k in ("sft_train_rows", "sft_val_rows", "rl_problems_total")}
                    if report
                    else None
                ),
                "expected_counts": expected_counts,
                "actual_train_by_source": actual_train_by_source,
                "actual_val_by_source": actual_val_by_source,
                "actual_rl_by_source": actual_rl_by_source,
                "weighted_duplicate_copies_by_split": weighted_dups_by_split,
                "public_eval_counts": pub_counts,
            },
        }

    assert public_dedup is not None and r4_sft_rows is not None and r4_rl_rows is not None

    # 7. Cross-split lineage, derived copy parent resolution, and SFT <-> RL joining
    unresolved_matches: list[dict[str, Any]] = []

    # 7a. Derived copy parent resolution (flags ambiguous_parent & unresolved_derived_parent)
    derived_info = _resolve_derived_parents(clusters)
    unresolved_matches.extend(derived_info["unresolved_derived"])

    # 7b. Exact train <-> val content/ID overlap tracking
    train_val_content_overlaps = sorted(
        cl["content_key"]
        for cl in clusters.values()
        if "sft_train" in cl["splits"] and "sft_val" in cl["splits"]
    )
    train_ids = {nr["explicit_id"] for nr in sft_train_norm if nr["explicit_id"]}
    val_ids = {nr["explicit_id"] for nr in sft_val_norm if nr["explicit_id"]}
    train_val_id_overlaps = sorted(train_ids & val_ids)

    # 7c. Build DeepSeek joined views (SFT across train+val joined with RL by ID, plus prompt fallback for ID-less)
    ds_sft_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ds_sft_idless: list[dict[str, Any]] = []
    for nr in all_sft_norm:
        if nr["explicit_id"] and (nr["source"] in DEEPSEEK_SOURCES or nr["explicit_id"].startswith("r3_")):
            ds_sft_by_id[nr["explicit_id"]].append(nr)
        elif not nr["explicit_id"] and nr["source"] in DEEPSEEK_SOURCES:
            ds_sft_idless.append(nr)
    ds_rl_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ds_rl_by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for nr in rl_norm:
        if nr["explicit_id"] and (nr["source"] in DEEPSEEK_SOURCES or nr["explicit_id"].startswith("r3_")):
            ds_rl_by_id[nr["explicit_id"]].append(nr)
            if nr["prompt_norm"]:
                ds_rl_by_prompt[nr["prompt_norm"]].append(nr)

    joined_deepseek_records: list[dict[str, Any]] = []
    sft_train_rl_id_links: set[str] = set()
    sft_val_rl_id_links: set[str] = set()

    for rid in sorted(set(ds_sft_by_id) & set(ds_rl_by_id)):
        sft_list = ds_sft_by_id[rid]
        rl_list = ds_rl_by_id[rid]
        sft_cks = {x["content_key"] for x in sft_list}
        rl_cks = {x["content_key"] for x in rl_list}
        if len(sft_cks) > 1 or len(rl_cks) > 1:
            unresolved_matches.append({
                "kind": "conflicting_id_content",
                "id": rid,
                "sft_content_keys": sorted(sft_cks),
                "rl_content_keys": sorted(rl_cks),
            })
            continue
        s_rep = sft_list[0]
        r_rep = rl_list[0]
        s_splits = sorted({x["split"] for x in sft_list})
        if "sft_train" in s_splits:
            sft_train_rl_id_links.add(rid)
        if "sft_val" in s_splits:
            sft_val_rl_id_links.add(rid)
        all_lineage = set(s_rep["lineage_tokens"]) | set(r_rep["lineage_tokens"])
        for x in sft_list + rl_list:
            all_lineage.update(x["lineage_tokens"])
        joined_deepseek_records.append({
            "id": rid,
            "sft_splits": s_splits,
            "sources": sorted({s_rep["source"], r_rep["source"]}),
            "lineage_tokens": sorted(all_lineage),
            "canonical_record": {
                "id": rid,
                "source": s_rep["source"],
                "system": s_rep["canonical_record"]["system"],
                "user": s_rep["user"],
                "assistant": s_rep["assistant"],
                "context": r_rep["context"] or s_rep["context"],
                "entrypoint": s_rep["entrypoint"] or r_rep["entrypoint"],
                "tests": r_rep["tests"],
            },
        })

    # Fallback join via normalized prompt for DeepSeek SFT rows WITHOUT an ID-matched RL partner:
    # ID-less rows AND rows whose ID drifted on either side (e.g. a `_w2` suffix on the SFT or RL copy).
    # Joining by exact ID alone would silently drop those pairs and hide joined-only exposure.
    ds_sft_unpaired = ds_sft_idless + [
        nr for sid in sorted(set(ds_sft_by_id) - set(ds_rl_by_id)) for nr in ds_sft_by_id[sid]
    ]
    drift_fallback_join_count = 0
    seen_idless_ds_keys: set[tuple[str, str]] = set()
    for nr in ds_sft_unpaired:
        if (nr["explicit_id"], nr["content_key"]) in seen_idless_ds_keys:
            continue
        seen_idless_ds_keys.add((nr["explicit_id"], nr["content_key"]))
        rl_cands = ds_rl_by_prompt.get(nr["prompt_norm"], [])
        cand_ids = sorted({x["explicit_id"] for x in rl_cands})
        if len(cand_ids) == 1:
            r_rep = rl_cands[0]
            rid = cand_ids[0]
            if nr["explicit_id"]:
                drift_fallback_join_count += 1
            all_lineage = set(nr["lineage_tokens"]) | set(r_rep["lineage_tokens"])
            joined_deepseek_records.append({
                "id": (
                    f"drift_joined:{nr['explicit_id']}->{rid}" if nr["explicit_id"] else f"idless_joined:{rid}"
                ),
                "sft_splits": [nr["split"]],
                "sources": sorted({nr["source"], r_rep["source"]}),
                "lineage_tokens": sorted(all_lineage),
                "canonical_record": {
                    "id": rid,
                    "source": nr["source"],
                    "system": nr["canonical_record"]["system"],
                    "user": nr["user"],
                    "assistant": nr["assistant"],
                    "context": r_rep["context"] or nr["context"],
                    "entrypoint": nr["entrypoint"] or r_rep["entrypoint"],
                    "tests": r_rep["tests"],
                },
            })
        elif len(cand_ids) > 1:
            unresolved_matches.append({
                "kind": (
                    "ambiguous_drifted_deepseek_join" if nr["explicit_id"] else "ambiguous_idless_deepseek_join"
                ),
                "sft_id": nr["explicit_id"],
                "sft_content_key": nr["content_key"],
                "candidate_rl_ids": cand_ids,
            })

    # 7d. Build MBPP joined views (ID-less `mbpp_swift_verified` SFT joined to nested `mbpp_swift` RL)
    mbpp_rl_by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for nr in rl_norm:
        if nr["source"] == "mbpp_swift" or nr["kind"] == "multipl_e":
            if nr["mbpp_prompt_norm"]:
                mbpp_rl_by_prompt[nr["mbpp_prompt_norm"]].append(nr)

    joined_mbpp_records: list[dict[str, Any]] = []
    mbpp_sft_clusters = [
        cl
        for cl in clusters.values()
        if "mbpp_swift_verified" in cl["sources"] and (cl["splits"] & {"sft_train", "sft_val"})
    ]
    for mcl in sorted(mbpp_sft_clusters, key=lambda x: x["content_key"]):
        rep = mcl["representative"]
        pnorm = rep["mbpp_prompt_norm"]
        rl_matches = mbpp_rl_by_prompt.get(pnorm, [])
        unique_rl_ids = sorted({x["explicit_id"] for x in rl_matches})
        if len(unique_rl_ids) == 1:
            r_rep = rl_matches[0]
            all_lineage = set(mcl["lineage_tokens"]) | set(r_rep["lineage_tokens"])
            joined_mbpp_records.append({
                "mbpp_id": unique_rl_ids[0],
                "sft_splits": sorted(mcl["splits"]),
                "sft_content_key": mcl["content_key"],
                "lineage_tokens": sorted(all_lineage),
                "canonical_record": {
                    "id": unique_rl_ids[0],
                    "source": "mbpp_swift_joined",
                    "system": rep["canonical_record"]["system"],
                    "user": f"{rep['user']}\n\n{r_rep['user']}".strip(),
                    "assistant": rep["assistant"],
                    "context": "",
                    "tests": r_rep["tests"],
                },
            })
        elif len(unique_rl_ids) > 1:
            unresolved_matches.append({
                "kind": "ambiguous_mbpp_join",
                "sft_content_key": mcl["content_key"],
                "sft_splits": sorted(mcl["splits"]),
                "candidate_rl_ids": unique_rl_ids,
            })
        else:
            unresolved_matches.append({
                "kind": "unresolved_mbpp_join",
                "sft_content_key": mcl["content_key"],
                "sft_splits": sorted(mcl["splits"]),
                "note": "No matching mbpp_swift RL problem found for mbpp_swift_verified SFT row.",
            })

    # 8. Reconcile actual exports with pinned 794-row DeepSeek subset by ID and content
    pinned_reconciliation = _reconcile_against_pinned_v3(
        sft_norm_rows=all_sft_norm,
        rl_norm_rows=rl_norm,
        pinned_sft_rows=pinned_sft_loaded,
        pinned_rl_rows=pinned_rl_loaded,
        public_dedup=public_dedup,
    )
    for side in ("sft", "rl"):
        rec = pinned_reconciliation[side]
        for item in rec["matched_id_content_changed"]:
            unresolved_matches.append({"kind": "pinned_id_content_changed", **item})
        if require_exact_pinned_reconciliation:
            for pid in rec["missing_unexplained"]:
                unresolved_matches.append({
                    "kind": "unexplained_missing_pinned_row",
                    "side": side,
                    "pinned_id": pid,
                })
            for item in rec["extra_unexplained"]:
                unresolved_matches.append({"kind": "unexplained_extra_deepseek_row", **item})

    # 9. Build complete Round 4 indexes (ALL 438 rows including blocked families across SFT, RL, joined)
    r4_idx_sft = CorpusDedupIndex()
    r4_idx_rl = CorpusDedupIndex()
    r4_idx_joined = CorpusDedupIndex()
    r4_meta_sft: list[dict[str, str]] = []
    r4_meta_rl: list[dict[str, str]] = []
    r4_meta_joined: list[dict[str, str]] = []

    r4_lineage_to_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    r4_members_by_family: dict[str, list[str]] = defaultdict(list)

    for r in sorted(r4_sft_rows, key=lambda x: str(x["id"])):
        meta = {"r4_id": str(r["id"]), "r4_family_id": str(r["family_id"]), "r4_track": str(r.get("track", ""))}
        r4_idx_sft.add_record(r, label=meta["r4_id"])
        r4_meta_sft.append(meta)
        r4_members_by_family[meta["r4_family_id"]].append(meta["r4_id"])
        # Collect ALL Round 4 lineage tokens for strict lineage-only hit detection
        r4_tokens = {meta["r4_id"], meta["r4_family_id"]}
        for k in EXTRA_LINEAGE_KEYS:
            v = r.get(k)
            if v is not None and str(v).strip():
                r4_tokens.add(str(v).strip())
        for tok in list(r4_tokens):
            nt = normalize_lineage_token(tok)
            if nt:
                r4_tokens.add(nt)
        for tok in r4_tokens:
            r4_lineage_to_rows[tok].append(meta)

    for r in sorted(r4_rl_rows, key=lambda x: str(x["id"])):
        meta = {"r4_id": str(r["id"]), "r4_family_id": str(r["family_id"]), "r4_track": str(r.get("track", ""))}
        r4_idx_rl.add_record(r, label=meta["r4_id"])
        r4_meta_rl.append(meta)
        for k in EXTRA_LINEAGE_KEYS:
            v = r.get(k)
            if v is not None and str(v).strip():
                sv = str(v).strip()
                if meta not in r4_lineage_to_rows[sv]:
                    r4_lineage_to_rows[sv].append(meta)
                nt = normalize_lineage_token(sv)
                if nt and meta not in r4_lineage_to_rows[nt]:
                    r4_lineage_to_rows[nt].append(meta)

    for r in sorted(r4_joined_rows, key=lambda x: str(x["id"])):
        meta = {"r4_id": str(r["id"]), "r4_family_id": str(r["family_id"]), "r4_track": str(r.get("track", ""))}
        r4_idx_joined.add_record(r, label=meta["r4_id"])
        r4_meta_joined.append(meta)

    # 10. Scan every unique content cluster (with ALL preserved lineage links) + joined views
    r4_overlaps: dict[str, list[dict[str, Any]]] = {
        "sft_train": [],
        "sft_val": [],
        "rl_problems": [],
        "joined_deepseek": [],
        "joined_mbpp": [],
        "lineage_only": [],
        "derived_propagated": [],
    }
    pub_overlaps: dict[str, list[dict[str, Any]]] = {
        "sft_train": [],
        "sft_val": [],
        "rl_problems": [],
        "joined_deepseek": [],
        "joined_mbpp": [],
    }

    affected_by_family: dict[str, dict[str, Any]] = {}

    def _record_r4_family_hit(
        r4_fam_id: str,
        r4_id: str,
        split_or_view: str,
        reason: str,
        export_ref: str,
    ) -> None:
        if r4_fam_id not in affected_by_family:
            affected_by_family[r4_fam_id] = {
                "r4_family_id": r4_fam_id,
                "r4_member_ids": sorted(set(r4_members_by_family.get(r4_fam_id, [r4_id]))),
                "matched_r4_ids": set(),
                "splits_or_views": set(),
                "reasons": set(),
                "export_refs": set(),
            }
        entry = affected_by_family[r4_fam_id]
        entry["matched_r4_ids"].add(r4_id)
        entry["splits_or_views"].add(split_or_view)
        entry["reasons"].add(reason)
        entry["export_refs"].add(export_ref)

    cluster_r4_hits: dict[str, list[dict[str, str]]] = defaultdict(list)

    # 10a. Single-split cluster scans (preserving every lineage token across collapsed duplicates!)
    for ck, cl in sorted(clusters.items()):
        rep = cl["representative"]
        fp = _fingerprint_with_preserved_lineage(
            rep["canonical_record"],
            label=f"cluster:{ck[:12]}",
            preserved_ids=cl["raw_ids"] | cl["explicit_ids"],
            preserved_lineage=cl["lineage_tokens"],
        )

        # Public eval check (pass full prompt + assistant + context + tests!)
        code_plus_ctx = "\n".join(x for x in (rep["assistant"], rep["context"]) if x)
        pub_contam, pub_reason = public_dedup.check(
            rep["user"], code_plus_ctx, tests=rep["tests"]
        )
        if pub_contam:
            for sp in sorted(cl["splits"]):
                pub_overlaps[sp].append({
                    "content_key": ck,
                    "splits": sorted(cl["splits"]),
                    "sources": sorted(cl["sources"]),
                    "explicit_ids": sorted(cl["explicit_ids"]),
                    "occurrences_count": sum(1 for o in cl["occurrences"] if o["split"] == sp),
                    "reason": pub_reason,
                })

        # Explicit lineage-only check across ALL preserved lineage tokens in this cluster
        lineage_matches: list[dict[str, str]] = []
        seen_lin_pairs: set[tuple[str, str]] = set()
        for tok in sorted(cl["lineage_tokens"]):
            for r4m in r4_lineage_to_rows.get(tok, []):
                pair = (r4m["r4_id"], tok)
                if pair not in seen_lin_pairs:
                    seen_lin_pairs.add(pair)
                    lineage_matches.append({**r4m, "reason": f"lineage_token_match:{tok}"})

        # Content + lineage match against SFT, RL, and joined Round 4 indexes
        # Also test wrapper-stripped prompt record when extra wrapper phrases are present
        fps_to_check = [fp]
        if any(phrase in rep["user"] for phrase in EXTRA_WRAPPER_PHRASES):
            unwrapped_rec = dict(rep["canonical_record"], user=rep["prompt_norm"])
            fps_to_check.append(
                _fingerprint_with_preserved_lineage(
                    unwrapped_rec,
                    label=f"cluster_unwrapped:{ck[:12]}",
                    preserved_ids=cl["raw_ids"] | cl["explicit_ids"],
                    preserved_lineage=cl["lineage_tokens"],
                )
            )
        content_matches_map: dict[tuple[str, str], dict[str, str]] = {}
        for check_fp in fps_to_check:
            for idx_obj, meta_list, r4_view in (
                (r4_idx_sft, r4_meta_sft, "r4_sft"),
                (r4_idx_rl, r4_meta_rl, "r4_rl"),
                (r4_idx_joined, r4_meta_joined, "r4_joined"),
            ):
                for mi, reason in idx_obj.find_matches(check_fp):
                    m = meta_list[mi]
                    key = (m["r4_id"], reason)
                    if key not in content_matches_map:
                        content_matches_map[key] = {**m, "r4_view": r4_view, "reason": reason}

        # Distinguish pure lineage-only hits (matched by lineage token with zero text/code content overlap)
        non_lineage_r4_ids = {
            v["r4_id"]
            for v in content_matches_map.values()
            if not v["reason"].startswith(("lineage_match:", "record_id_match:"))
        }
        pure_lineage = [lm for lm in lineage_matches if lm["r4_id"] not in non_lineage_r4_ids]
        if pure_lineage:
            r4_overlaps["lineage_only"].append({
                "content_key": ck,
                "splits": sorted(cl["splits"]),
                "sources": sorted(cl["sources"]),
                "preserved_lineage_tokens": sorted(cl["lineage_tokens"]),
                "occurrences": cl["occurrences"],
                "matches": pure_lineage,
            })
            for lm in pure_lineage:
                cluster_r4_hits[ck].append(lm)
                _record_r4_family_hit(
                    lm["r4_family_id"], lm["r4_id"], "lineage_only", lm["reason"], f"cluster:{ck[:12]}"
                )

        all_single_matches = sorted(
            content_matches_map.values(), key=lambda x: (x["r4_id"], x["reason"])
        )
        if all_single_matches:
            for sp in sorted(cl["splits"]):
                r4_overlaps[sp].append({
                    "content_key": ck,
                    "splits": sorted(cl["splits"]),
                    "sources": sorted(cl["sources"]),
                    "explicit_ids": sorted(cl["explicit_ids"]),
                    "occurrences_count": sum(1 for o in cl["occurrences"] if o["split"] == sp),
                    "matches": all_single_matches,
                })
                for m in all_single_matches:
                    cluster_r4_hits[ck].append(m)
                    _record_r4_family_hit(
                        m["r4_family_id"], m["r4_id"], sp, m["reason"], f"{sp}:{ck[:12]}"
                    )

    # 10b. Joined DeepSeek views (SFT + RL combined)
    for jrec in joined_deepseek_records:
        rec = jrec["canonical_record"]
        fp = _fingerprint_with_preserved_lineage(
            rec,
            label=f"joined_ds:{jrec['id']}",
            preserved_ids={jrec["id"]},
            preserved_lineage=set(jrec["lineage_tokens"]),
        )
        code_plus_ctx = "\n".join(x for x in (rec["assistant"], rec["context"]) if x)
        pub_contam, pub_reason = public_dedup.check(rec["user"], code_plus_ctx, tests=rec["tests"])
        if pub_contam:
            pub_overlaps["joined_deepseek"].append({
                "id": jrec["id"],
                "sft_splits": jrec["sft_splits"],
                "sources": jrec["sources"],
                "reason": pub_reason,
            })
        j_matches = [
            {**r4_meta_joined[mi], "reason": reason}
            for mi, reason in r4_idx_joined.find_matches(fp)
        ]
        if j_matches:
            r4_overlaps["joined_deepseek"].append({
                "id": jrec["id"],
                "sft_splits": jrec["sft_splits"],
                "sources": jrec["sources"],
                "matches": j_matches,
            })
            for m in j_matches:
                _record_r4_family_hit(
                    m["r4_family_id"], m["r4_id"], "joined_deepseek", m["reason"], f"joined_ds:{jrec['id']}"
                )

    # 10c. Joined MBPP views (ID-less SFT + nested RL problem.prompt & problem.tests)
    for mrec in joined_mbpp_records:
        rec = mrec["canonical_record"]
        fp = _fingerprint_with_preserved_lineage(
            rec,
            label=f"joined_mbpp:{mrec['mbpp_id']}",
            preserved_ids={mrec["mbpp_id"]},
            preserved_lineage=set(mrec["lineage_tokens"]),
        )
        pub_contam, pub_reason = public_dedup.check(rec["user"], rec["assistant"], tests=rec["tests"])
        if pub_contam:
            pub_overlaps["joined_mbpp"].append({
                "mbpp_id": mrec["mbpp_id"],
                "sft_splits": mrec["sft_splits"],
                "reason": pub_reason,
            })
        j_matches = [
            {**r4_meta_joined[mi], "reason": reason}
            for mi, reason in r4_idx_joined.find_matches(fp)
        ]
        if j_matches:
            r4_overlaps["joined_mbpp"].append({
                "mbpp_id": mrec["mbpp_id"],
                "sft_splits": mrec["sft_splits"],
                "matches": j_matches,
            })
            for m in j_matches:
                _record_r4_family_hit(
                    m["r4_family_id"], m["r4_id"], "joined_mbpp", m["reason"], f"joined_mbpp:{mrec['mbpp_id']}"
                )

    # 10d. Propagate parent <-> derived exposure (and ambiguous candidate parents!)
    for link in derived_info["resolved_links"]:
        pck = link["parent_content_key"]
        dck = link["derived_content_key"]
        p_hits = cluster_r4_hits.get(pck, [])
        d_hits = cluster_r4_hits.get(dck, [])
        if p_hits and not d_hits:
            r4_overlaps["derived_propagated"].append({
                "direction": "parent_to_derived",
                "parent_content_key": pck,
                "derived_content_key": dck,
                "derived_splits": link["derived_splits"],
                "matches": p_hits,
            })
            for m in p_hits:
                _record_r4_family_hit(
                    m["r4_family_id"], m["r4_id"], "derived_propagated", f"parent_to_derived:{m['reason']}", f"derived:{dck[:12]}"
                )
        elif d_hits and not p_hits:
            r4_overlaps["derived_propagated"].append({
                "direction": "derived_to_parent",
                "parent_content_key": pck,
                "derived_content_key": dck,
                "parent_splits": link["parent_splits"],
                "matches": d_hits,
            })
            for m in d_hits:
                _record_r4_family_hit(
                    m["r4_family_id"], m["r4_id"], "derived_propagated", f"derived_to_parent:{m['reason']}", f"parent:{pck[:12]}"
                )

    # If an ambiguous parent candidate touches a Round 4 hit, record that exposure too
    for unres in derived_info["unresolved_derived"]:
        if unres["kind"] == "ambiguous_parent":
            for pck in unres["candidate_parent_content_keys"]:
                for m in cluster_r4_hits.get(pck, []):
                    _record_r4_family_hit(
                        m["r4_family_id"],
                        m["r4_id"],
                        "ambiguous_parent_propagated",
                        f"ambiguous_parent:{m['reason']}",
                        f"derived:{unres['derived_content_key'][:12]}",
                    )

    # 11. Finalize affected Round 4 families and determine clearance (strictly fail-closed!)
    all_affected_fids = sorted(affected_by_family)
    prior_blocked = set(r4_blocked_family_ids or set())
    already_blocked_fids = sorted(fid for fid in all_affected_fids if fid in prior_blocked)
    newly_affected_surviving_fids = sorted(fid for fid in all_affected_fids if fid not in prior_blocked)

    affected_by_family_clean = {
        fid: {
            "r4_family_id": v["r4_family_id"],
            "r4_member_ids": v["r4_member_ids"],
            "matched_r4_ids": sorted(v["matched_r4_ids"]),
            "splits_or_views": sorted(v["splits_or_views"]),
            "reasons": sorted(v["reasons"]),
            "export_refs": sorted(v["export_refs"]),
            "already_blocked_in_round4": fid in prior_blocked,
        }
        for fid, v in sorted(affected_by_family.items())
    }

    # Clearance is granted ONLY when coverage is valid, all reference indexes are complete,
    # zero unresolved matches exist, AND zero unblocked Round 4 families are affected!
    has_blocking_issue = bool(unresolved_matches) or bool(newly_affected_surviving_fids)
    clearance_granted = coverage_valid and reference_indexes_complete and (not has_blocking_issue)
    status = "clear" if clearance_granted else "blocked"

    # Count unique public eval hit clusters separately from Round 4 overlaps
    pub_hit_keys: set[str] = set()
    for view_name, hits in pub_overlaps.items():
        for h in hits:
            pub_hit_keys.add(h.get("content_key") or h.get("id") or h.get("mbpp_id") or f"{view_name}")

    multi_lineage_clusters = [
        {
            "content_key": ck,
            "splits": sorted(cl["splits"]),
            "occurrence_count": len(cl["occurrences"]),
            "preserved_lineage_tokens": sorted(cl["lineage_tokens"]),
        }
        for ck, cl in sorted(clusters.items())
        if len(cl["occurrences"]) > 1 and len(cl["lineage_tokens"]) > 1
    ]

    return {
        "status": status,
        "coverage_valid": True,
        "reference_indexes_complete": True,
        "clearance_granted": clearance_granted,
        "export_dir": str(export_dir),
        "manifest_hash": manifest_hash,
        "file_sha256": present_sha256,
        "coverage_issues": [],
        "reference_issues": [],
        "counts_and_sources": {
            "actual_counts": actual_counts,
            "report_counts": {
                "sft_train_rows": report.get("sft_train_rows"),
                "sft_val_rows": report.get("sft_val_rows"),
                "rl_problems_total": report.get("rl_problems_total"),
            },
            "expected_counts": expected_counts,
            "actual_train_by_source": actual_train_by_source,
            "actual_val_by_source": actual_val_by_source,
            "actual_rl_by_source": actual_rl_by_source,
            "unique_content_clusters": len(clusters),
            "weighted_duplicate_copies_by_split": weighted_dups_by_split,
            "public_eval_counts": pub_counts,
            "round4_indexed_pairs": len(r4_joined_rows),
            "pinned_v3_indexed_pairs": len(pinned_sft_loaded),
            "idless_sft_row_count": sum(1 for nr in all_sft_norm if not nr["has_explicit_id"]),
            "wrapper_style_counts": dict(Counter(nr["wrapper_style"] for nr in all_norm_rows)),
        },
        "cross_split_lineage": {
            "train_val_exact_content_overlap_count": len(train_val_content_overlaps),
            "train_val_exact_id_overlap_count": len(train_val_id_overlaps),
            "train_val_exact_id_overlaps": train_val_id_overlaps,
            "sft_train_rl_deepseek_link_count": len(sft_train_rl_id_links),
            "sft_val_rl_deepseek_link_count": len(sft_val_rl_id_links),
            "joined_deepseek_count": len(joined_deepseek_records),
            "joined_deepseek_drift_fallback_count": drift_fallback_join_count,
            "joined_mbpp_count": len(joined_mbpp_records),
            "derived_cluster_count": derived_info["derived_cluster_count"],
            "derived_resolved_link_count": len(derived_info["resolved_links"]),
            "derived_cross_split_link_count": len(derived_info["cross_split_derived_links"]),
            "derived_cross_split_links": derived_info["cross_split_derived_links"],
            "preserved_multi_lineage_cluster_count": len(multi_lineage_clusters),
        },
        "pinned_v3_reconciliation": pinned_reconciliation,
        "historical_round4_overlaps": r4_overlaps,
        "historical_round4_overlap_counts": {k: len(v) for k, v in r4_overlaps.items()},
        "affected_round4_families": {
            "all_affected_family_ids": all_affected_fids,
            "already_blocked_family_ids": already_blocked_fids,
            "newly_affected_surviving_family_ids": newly_affected_surviving_fids,
            "by_family": affected_by_family_clean,
        },
        "historical_public_eval_overlaps": pub_overlaps,
        "historical_public_eval_overlap_counts": {k: len(v) for k, v in pub_overlaps.items()},
        "historical_public_eval_unique_hit_clusters": len(pub_hit_keys),
        "unresolved_matches": unresolved_matches,
        "unresolved_match_count": len(unresolved_matches),
    }


def materialize_exposure_readiness_evidence(
    *,
    out_dir: Path | None = None,
    bound_v3_decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write checksummed read-only diagnostic evidence for the Round 4 §2 exposure readiness milestone.

    Strictly $0 offline. Never modifies historical snapshots, frozen manifest, or creates
    stand-in historical exports.
    """
    from data_gen.round4_batch6 import BASE
    from data_gen.round4_v3_decision import validate_v3_feasibility_decision

    target_dir = out_dir if out_dir is not None else (BASE / "checkpoint9_v3_exposure_readiness")
    target_dir.mkdir(parents=True, exist_ok=True)

    bound = bound_v3_decision if bound_v3_decision is not None else validate_v3_feasibility_decision(
        check_overlaps=False
    )
    step1_summary = {
        k: v
        for k, v in bound.items()
        if k
        not in (
            "all_sft_rows",
            "all_rl_rows",
            "all_families",
            "kept_after_v3",
            "filtered_r4",
            "surviving_v3_families",
        )
    }
    step2_absent = audit_historical_v3_exposure(DEFAULT_HISTORICAL_EXPORT_DIR)
    if step2_absent["status"] != "missing_inputs" or step2_absent["clearance_granted"] is not False:
        raise ValueError(f"Unexpected local archive state during readiness check: {step2_absent}")

    manifest_info = verify_frozen_manifest_bindings(MANIFEST_PATH)
    step3_recovery_spec = {
        "purpose": "Read-only historical v3 exposure audit prior to any holdout assignment or new context acquisition",
        "recovery_authorized": False,
        "requires_explicit_user_approval": True,
        "new_spend_usd": 0,
        "drive_source_dir": "/content/drive/MyDrive/SwiftFineTunedModelv1/round3/swift_data_v3/",
        "local_readonly_target_dir": str(DEFAULT_HISTORICAL_EXPORT_DIR.relative_to(ROOT)),
        "files_requested": list(REQUIRED_EXPORT_FILES),
        "expected_historical_counts": dict(EXPECTED_HISTORICAL_V3_COUNTS),
        "frozen_manifest_hash": manifest_info["manifest_hash"],
        "frozen_reference_bindings": manifest_info["bindings"],
        "bound_round4_inventory": {
            "total_paired_rows": len(bound["all_sft_rows"]),
            "total_families": len(bound["all_families"]),
            "post_v3_decision_conservative": bound["after_v3_decision_conservative"],
            "surviving_74_algo_families_sha256": bound["surviving_74_algo_families_sha256"],
            "surviving_51_context_families_sha256": bound["surviving_51_context_families_sha256"],
            "v3_feasibility_decision_sha256": bound["v3_feasibility_decision_sha256"],
        },
        "post_recovery_checks": [
            "Compute and pin SHA-256 of all 4 downloaded files read-only before any scanning.",
            "Run audit_historical_v3_exposure() against all 438 Round 4 paired rows (including blocked families), all 3 public eval files, and both 794-row pinned v3 files.",
            "Reconcile actual exports against pinned 794-row DeepSeek files by ID and content without assuming regeneration identity.",
            "Block any newly exposed Round 4 family (whole-family across SFT, RL, repairs, holdouts) and any unresolved match (ambiguous parents, orphan derived copies, conflicting IDs).",
            "Keep full_v3_clearance=false and assignment_authorized=false until Astra reviews the post-recovery audit output.",
        ],
    }

    files_to_write = {
        "step1_v3_decision_binding.json": step1_summary,
        "step2_absent_archive_audit.json": step2_absent,
        "step3_recovery_target_spec.json": step3_recovery_spec,
    }
    manifest: dict[str, str] = {}
    for fname, payload in sorted(files_to_write.items()):
        p = target_dir / fname
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        manifest[fname] = file_sha256(p)

    manifest_path = target_dir / "sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "out_dir": str(target_dir.relative_to(ROOT)),
        "manifest_sha256": file_sha256(manifest_path),
        "file_sha256": manifest,
    }


if __name__ == "__main__":
    import sys

    if "--materialize" in sys.argv:
        print(json.dumps(materialize_exposure_readiness_evidence(), indent=2))
    else:
        res = audit_historical_v3_exposure(DEFAULT_HISTORICAL_EXPORT_DIR)
        print(json.dumps(res, indent=2))
