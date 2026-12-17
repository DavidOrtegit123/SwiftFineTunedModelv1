"""Round 4 §1 offline split-manifest, family deduplication, and leakage-audit tooling.

Enforces the Round 4 experimental controls before any paid synthesis or augmentation:
  - Deterministic, permutation-invariant family clustering (union-find over lineage
    and content collisions) so variants, repairs, context splits, and weighted copies
    stay strictly inside one family.
  - Stratified holdout-first split assignment (`private_dev` ~100, `sealed_test` ~100,
    remainder `train`) using SHA-256 sorting with a frozen salt.
  - Freeze-before-augmentation enforcement: family IDs are frozen before any variant,
    repair, context-split, or weighted-copy expansion; holdouts are strictly excluded
    from training, RL, calibration, repairs, and teacher prompts.
  - Fail-closed overlap auditing against prior v3 SFT/RL corpora and ALL THREE public
    evaluation files named in AGENTS.md (`swifteval/problems.jsonl`,
    `humaneval_swift.jsonl`, `baseline_prompts.jsonl`).
  - Sealed-test lock preventing accidental evaluation of `sealed_test` before finalists
    are locked.
  - Design A (versioned beside the frozen v1 rules): exact 25 algorithm + 25 context families each for
    private_dev and sealed_test, both raw views clustered together, explicit member flags, stop on shortage.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data_gen.dedup import (
    BASELINE_PROMPTS_PATH,
    HUMANEVAL_PATH,
    LINEAGE_KEYS,
    SWIFTEVAL_PATH,
    CorpusDedupIndex,
    HeldOutDedup,
    RecordFingerprint,
    file_sha256,
    fingerprint_record,
    text_sha256,
)

MANIFEST_SCHEMA_VERSION = "round4.split_manifest.v1"
ASSIGNMENT_ALGORITHM = "sha256_stratified_quota_v1"
DEFAULT_ASSIGNMENT_SALT = "swiftcoder-round4-split-v1"
VALID_SPLITS: tuple[str, ...] = ("private_dev", "sealed_test", "train")
HOLDOUT_SPLITS: tuple[str, ...] = ("private_dev", "sealed_test")
TRAIN_ONLY_PURPOSES: tuple[str, ...] = (
    "sft_train",
    "rl_train",
    "repair_train",
    "calibration",
    "teacher_prompt",
    "context_split_train",
)

DEFAULT_PUBLIC_EVAL_FILES: dict[str, Path] = {
    "swifteval": SWIFTEVAL_PATH,
    "humaneval_swift": HUMANEVAL_PATH,
    "baseline_prompts": BASELINE_PROMPTS_PATH,
}

DEFAULT_PRIOR_V3_FILES: dict[str, Path] = {
    "v3_deepseek_sft": REPO / "data/synth/round3/r3_deepseek_sft.jsonl",
    "v3_deepseek_rl": REPO / "data/synth/round3/r3_deepseek_rl.jsonl",
}

DEFAULT_QUOTAS: dict[str, Any] = {
    "private_dev_target": 100,
    "sealed_test_target": 100,
    "track_ratio": {"context_unit": 0.5, "algo_unit": 0.5},
    "protect_holdouts_on_low_yield": True,
}

# Design A (versioned alongside the frozen v1 manifest, which stays untouched): exactly 25 algorithm and
# 25 context families in each of private_dev and sealed_test, no borrowing across tracks, explicit flags.
DESIGN_A_SCHEMA_VERSION = "round4.split_manifest.design_a.v1"
DESIGN_A_ALGORITHM = "sha256_stratified_exact_track_quota_v2"
DESIGN_A_SALT = "swiftcoder-round4-design-a-v1"
DESIGN_A_MANIFEST_PATH = "configs/round4_split_manifest_design_a.json"
DESIGN_A_TRACK_QUOTAS: dict[str, dict[str, int]] = {
    "private_dev": {"algo_unit": 25, "context_unit": 25},
    "sealed_test": {"algo_unit": 25, "context_unit": 25},
}
DESIGN_A_VIEWS: tuple[str, ...] = ("sft", "rl")
# Flags every member row must carry with exactly these values in both views to be holdout-eligible.
DESIGN_A_REQUIRED_FLAGS: dict[str, bool] = {"independently_verified": True, "repaired": False, "train_only": False}
# Fields the SFT and RL views of one id must agree on.
DESIGN_A_PAIRED_FIELDS: tuple[str, ...] = (
    "family_id", "track", "category", "train_only", "holdout_eligible", "independently_verified", "repaired",
)
LEGACY_MANIFEST_PATH = "configs/round4_split_manifest.json"
LEGACY_MANIFEST_HASH = "86727ed20ea0d847dafd7ff5ebad733d24c7b740a0db872e4b636f82178b0c6b"
BASE_EVAL_CONFIG_V2_PATH = "configs/round4_eval_config_v2.json"
BASE_EVAL_CONFIG_V2_HASH = "c695799baa508b45a9c72a4207443919c0a8c3739fe1b38658cfac5a212d75d7"
SUPPORTED_MANIFEST_SCHEMAS: tuple[str, ...] = (MANIFEST_SCHEMA_VERSION, DESIGN_A_SCHEMA_VERSION)
# Keys that population fills in; everything else is the rule set the scoring config binds by `rules_hash`.
POPULATION_KEYS: tuple[str, ...] = (
    "status", "families_frozen", "families_frozen_utc", "population_report", "split_counts",
    "stratum_counts", "families", "manifest_hash", "rules_hash",
)

DERIVATION_SUFFIX_RE = re.compile(
    r"(?:_(?:v|var|variant|repair|fix|ctxsplit|context_split|split|copy|dup|w)\d*)+$",
    re.I,
)


class SplitManifestError(ValueError):
    """Raised when a split manifest or required reference input is missing, invalid, or unfrozen."""


class LeakageError(RuntimeError):
    """Raised when any cross-split, public-eval, or prior-v3 leakage is detected."""


class SealedEvalLockedError(PermissionError):
    """Raised when sealed_test access or scoring is attempted while the sealed lock is active."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_manifest_hash(manifest: dict[str, Any]) -> str:
    payload = {k: v for k, v in manifest.items() if k != "manifest_hash"}
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def compute_rules_hash(manifest: dict[str, Any]) -> str:
    """Hash of the rule set only: unchanged when a scaffold is populated, so a config can bind it."""
    payload = {k: v for k, v in manifest.items() if k not in POPULATION_KEYS}
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _rel_or_abs(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO.resolve()))
    except ValueError:
        return str(path.resolve())


def _resolve_repo_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO / p)


def _load_jsonl_strict(path: Path, *, label: str) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Required {label} file is missing: {path}")
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SplitManifestError(f"Invalid JSON in {path}:{lineno}: {e}") from e
    if not rows:
        raise SplitManifestError(f"Required {label} file is empty: {path}")
    return rows


def _describe_reference_files(
    files: dict[str, Path],
    *,
    require_files: bool = True,
) -> dict[str, dict[str, Any]]:
    info: dict[str, dict[str, Any]] = {}
    for name, path in sorted(files.items()):
        if not path.exists():
            if require_files:
                raise FileNotFoundError(f"Required reference corpus '{name}' is missing: {path}")
            continue
        rows = _load_jsonl_strict(path, label=name)
        info[name] = {
            "path": _rel_or_abs(path),
            "rows": len(rows),
            "sha256": file_sha256(path),
        }
    return info


def normalize_lineage_token(raw_id: str) -> str:
    """Strip variant/repair/context-split/weighted-copy suffixes from an ID."""
    s = raw_id.strip()
    if not s:
        return ""
    stripped = DERIVATION_SUFFIX_RE.sub("", s)
    return stripped or s


def derive_base_family_key(record: dict[str, Any], fp: RecordFingerprint | None = None) -> str:
    """Derive a deterministic pre-clustering family key for a record."""
    explicit = str(record.get("family_id") or "").strip()
    if explicit:
        return explicit

    for key in ("base_family_id", "root_id", "parent_id", "origin_id", "source_id"):
        val = str(record.get(key) or "").strip()
        if val:
            norm = normalize_lineage_token(val)
            return norm if norm.startswith("fam_") else f"fam_{text_sha256(f'lineage:{norm}')[:16]}"

    rec_id = str(record.get("id") or record.get("seed_id") or record.get("problem_id") or "").strip()
    if rec_id:
        norm = normalize_lineage_token(rec_id)
        return f"fam_{text_sha256(f'id:{norm}')[:16]}"

    fp_obj = fp or fingerprint_record(record)
    fallback_seed = fp_obj.prompt_stripped_hash or fp_obj.code_norm_hash or _canonical_json(record)
    return f"fam_{text_sha256(f'content:{fallback_seed}')[:16]}"


def infer_track(record: dict[str, Any]) -> str:
    track = str(record.get("track") or "").strip().lower()
    if track in ("context_unit", "context"):
        return "context_unit"
    if track in ("algo_unit", "algo", "algorithmic"):
        return "algo_unit"
    src = str(record.get("source") or "").lower()
    if "context" in src:
        return "context_unit"
    if "algo" in src:
        return "algo_unit"
    ctx = str(record.get("context") or "").strip()
    if ctx:
        return "context_unit"
    prompt = str(record.get("user") or record.get("prompt") or "")
    if "These declarations already exist." in prompt:
        return "context_unit"
    return "algo_unit"


def infer_category(record: dict[str, Any]) -> str:
    cat = str(record.get("category") or record.get("topic") or "uncategorized").strip()
    return cat or "uncategorized"


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def cluster_candidate_families(
    records: list[dict[str, Any]],
    *,
    dedup_index_kwargs: dict[str, Any] | None = None,
    strict_lineage: bool = False,
) -> list[dict[str, Any]]:
    """Cluster records into permutation-invariant canonical families.

    Merges any two records connected by explicit lineage (`family_id`, `parent_id`,
    suffix-normalized `id`) OR by content collision in `CorpusDedupIndex` (exact hashes,
    prompt/code n-grams, prompt Jaccard/containment, code 5-gram containment, or
    non-generic declaration header collision).

    When `strict_lineage=True`, fails closed if any record is missing explicit
    `root_id`/`family_id` or explicit boolean `independently_verified`/`repaired`/`train_only`.
    """
    if not records:
        return []

    if strict_lineage:
        for idx_r, r in enumerate(records):
            rid = str(r.get("id") or r.get("seed_id") or f"row_{idx_r}")
            for req_key in ("root_id", "family_id"):
                if not isinstance(r.get(req_key), str) or not str(r.get(req_key)).strip():
                    raise SplitManifestError(f"Record '{rid}' missing required lineage key '{req_key}'.")
            for req_flag in ("independently_verified", "repaired", "train_only"):
                if not isinstance(r.get(req_flag), bool):
                    raise SplitManifestError(
                        f"Record '{rid}' missing or non-boolean verification flag '{req_flag}': {r.get(req_flag)!r}"
                    )

    idx = CorpusDedupIndex(**(dedup_index_kwargs or {}))
    fps: list[RecordFingerprint] = []
    base_keys: list[str] = []
    lineage_to_indices: dict[str, list[int]] = defaultdict(list)

    for i, r in enumerate(records):
        fp = idx.add_record(r, label=str(r.get("id") or f"row_{i}"))
        fps.append(fp)
        bkey = derive_base_family_key(r, fp)
        base_keys.append(bkey)
        lineage_to_indices[bkey].append(i)
        for k in LINEAGE_KEYS:
            val = str(r.get(k) or "").strip()
            if val:
                lineage_to_indices[normalize_lineage_token(val)].append(i)
                lineage_to_indices[val].append(i)
        rid = str(r.get("id") or r.get("seed_id") or "").strip()
        if rid:
            lineage_to_indices[normalize_lineage_token(rid)].append(i)

    uf = _UnionFind(len(records))

    # 1. Union explicit/suffix lineage connections
    for indices in lineage_to_indices.values():
        if len(indices) > 1:
            first = indices[0]
            for other in indices[1:]:
                uf.union(first, other)

    # 2. Union content-based collisions (symmetric undirected graph)
    for i, fp in enumerate(fps):
        for j, _reason in idx.find_matches(fp, exclude_indices={i}):
            uf.union(i, j)

    # 3. Materialize deterministic canonical families (order-invariant)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(records)):
        groups[uf.find(i)].append(i)

    families: list[dict[str, Any]] = []
    for member_indices in groups.values():
        explicit_fams = sorted(
            {
                str(records[i].get("family_id")).strip()
                for i in member_indices
                if str(records[i].get("family_id") or "").strip()
            }
        )
        if explicit_fams:
            canon_fid = explicit_fams[0]
        else:
            # Order-invariant canonical ID from sorted member keys/hashes
            canon_tokens = sorted(
                {
                    base_keys[i]
                    for i in member_indices
                }
            )
            canon_fid = f"fam_{text_sha256('||'.join(canon_tokens))[:16]}"

        # Deterministic track & category by majority vote with lexicographic tie-break
        track_counts = Counter(infer_track(records[i]) for i in member_indices)
        track = sorted(track_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        cat_counts = Counter(infer_category(records[i]) for i in member_indices)
        category = sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

        # Holdout eligibility requires independent verification and zero non-holdout-only flags
        eligible_for_holdout = all(
            bool(records[i].get("independently_verified", True))
            and not bool(records[i].get("train_only", False))
            and not bool(records[i].get("repaired", False))
            for i in member_indices
        )

        # Deterministic member ordering inside the family
        def _member_sort_key(i: int) -> tuple[str, str, str]:
            r = records[i]
            return (
                str(r.get("id") or ""),
                fps[i].prompt_stripped_hash,
                fps[i].code_norm_hash,
            )

        ordered_idx = sorted(member_indices, key=_member_sort_key)
        families.append(
            {
                "family_id": canon_fid,
                "track": track,
                "category": category,
                "eligible_for_holdout": eligible_for_holdout,
                "members": [dict(records[i], family_id=canon_fid) for i in ordered_idx],
                "member_ids": [str(records[i].get("id") or f"row_{k}") for k, i in enumerate(ordered_idx)],
                "prompt_hashes": sorted({fps[i].prompt_stripped_hash for i in ordered_idx if fps[i].prompt_stripped_hash}),
                "code_hashes": sorted({fps[i].code_norm_hash for i in ordered_idx if fps[i].code_norm_hash}),
                "context_hashes": sorted({fps[i].context_norm_hash for i in ordered_idx if fps[i].context_norm_hash}),
                "tests_hashes": sorted({fps[i].tests_norm_hash for i in ordered_idx if fps[i].tests_norm_hash}),
                "entrypoint_hashes": sorted({fps[i].entrypoint_norm_hash for i in ordered_idx if fps[i].entrypoint_norm_hash}),
                "decl_signatures": sorted({sig for i in ordered_idx for sig in fps[i].decl_signatures}),
            }
        )

    families.sort(key=lambda f: f["family_id"])
    return families


def _largest_remainder_quotas(weights: dict[str, int], total_quota: int) -> dict[str, int]:
    """Deterministic largest-remainder allocation bounded by each stratum's available count."""
    if total_quota <= 0 or not weights:
        return {k: 0 for k in weights}
    total_avail = sum(weights.values())
    if total_avail <= total_quota:
        return dict(weights)

    exact = {k: (v * total_quota) / total_avail for k, v in weights.items()}
    alloc = {k: min(weights[k], int(exact[k])) for k in weights}
    rem = total_quota - sum(alloc.values())
    if rem > 0:
        order = sorted(
            weights.keys(),
            key=lambda k: (-(exact[k] - alloc[k]), -weights[k], k),
        )
        for k in order:
            if rem <= 0:
                break
            if alloc[k] < weights[k]:
                alloc[k] += 1
                rem -= 1
    return alloc


def _deterministic_family_key(salt: str, family_id: str, phase: str = "primary") -> str:
    return hashlib.sha256(f"{salt}:{phase}:{family_id}".encode("utf-8")).hexdigest()


def assign_family_splits(
    families: list[dict[str, Any]],
    *,
    private_dev_target: int = 100,
    sealed_test_target: int = 100,
    track_ratio: dict[str, float] | None = None,
    salt: str = DEFAULT_ASSIGNMENT_SALT,
    protect_holdouts_on_low_yield: bool = True,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Deterministically assign canonical families to private_dev, sealed_test, or train.

    Guarantees:
      - Permutation-invariant (depends only on canonical family_id, stratum, and frozen salt).
      - Stratified by (track, category).
      - Holdout-first alternating allocation protects private_dev and sealed_test equally
        when candidate yield is low.
      - Non-holdout-eligible families (e.g. teacher-repaired or train_only) go strictly to train.
    """
    if private_dev_target < 0 or sealed_test_target < 0:
        raise SplitManifestError("Holdout targets must be non-negative")

    ratio = track_ratio or {"context_unit": 0.5, "algo_unit": 0.5}
    eligible = [f for f in families if f.get("eligible_for_holdout", True)]
    train_only = [f for f in families if not f.get("eligible_for_holdout", True)]

    assignments: dict[str, str] = {f["family_id"]: "train" for f in train_only}

    # Group eligible families by track -> category
    by_track: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for f in eligible:
        by_track[f["track"]][f["category"]].append(f)

    for tr in by_track:
        for cat in by_track[tr]:
            by_track[tr][cat].sort(key=lambda f: _deterministic_family_key(salt, f["family_id"]))

    # Compute track-level holdout targets (spillover if one track has insufficient supply)
    tracks = sorted(by_track.keys())
    track_avail = {tr: sum(len(v) for v in by_track[tr].values()) for tr in tracks}
    total_holdout_target = private_dev_target + sealed_test_target

    track_holdout_quota: dict[str, int] = {}
    if not tracks or total_holdout_target == 0:
        track_holdout_quota = {tr: 0 for tr in tracks}
    else:
        raw_weights = {tr: ratio.get(tr, 1.0 / len(tracks)) for tr in tracks}
        wsum = sum(raw_weights.values()) or 1.0
        desired = {tr: int(round(total_holdout_target * (raw_weights[tr] / wsum))) for tr in tracks}
        # Reconcile rounding to exact total_holdout_target
        diff = total_holdout_target - sum(desired.values())
        for tr in tracks:
            if diff == 0:
                break
            desired[tr] += 1 if diff > 0 else -1
            diff += -1 if diff > 0 else 1

        # Clamp by availability and redistribute shortfall if protecting holdouts
        for tr in tracks:
            track_holdout_quota[tr] = min(desired[tr], track_avail[tr])
        shortfall = total_holdout_target - sum(track_holdout_quota.values())
        if shortfall > 0 and protect_holdouts_on_low_yield:
            for tr in sorted(tracks, key=lambda t: (-(track_avail[t] - track_holdout_quota[t]), t)):
                if shortfall <= 0:
                    break
                spare = track_avail[tr] - track_holdout_quota[tr]
                take = min(spare, shortfall)
                track_holdout_quota[tr] += take
                shortfall -= take

    # Within each track, allocate holdout quota proportionally across categories
    dev_count = 0
    sealed_count = 0
    remaining_eligible: list[dict[str, Any]] = []

    for tr in tracks:
        cat_counts = {cat: len(fams) for cat, fams in sorted(by_track[tr].items())}
        cat_holdout_q = _largest_remainder_quotas(cat_counts, track_holdout_quota[tr])

        for cat in sorted(by_track[tr].keys()):
            fams = by_track[tr][cat]
            q_total = cat_holdout_q[cat]
            for pos, f in enumerate(fams):
                fid = f["family_id"]
                if pos < q_total:
                    # Alternate cleanly between private_dev and sealed_test respecting global targets
                    need_dev = dev_count < private_dev_target
                    need_sealed = sealed_count < sealed_test_target
                    if need_dev and need_sealed:
                        if dev_count <= sealed_count:
                            assignments[fid] = "private_dev"
                            dev_count += 1
                        else:
                            assignments[fid] = "sealed_test"
                            sealed_count += 1
                    elif need_dev:
                        assignments[fid] = "private_dev"
                        dev_count += 1
                    elif need_sealed:
                        assignments[fid] = "sealed_test"
                        sealed_count += 1
                    else:
                        remaining_eligible.append(f)
                else:
                    remaining_eligible.append(f)

    # Top-up pass if rounding left a 1-family gap while eligible families remain
    if protect_holdouts_on_low_yield and (dev_count < private_dev_target or sealed_count < sealed_test_target):
        remaining_eligible.sort(key=lambda f: _deterministic_family_key(salt, f["family_id"], phase="topup"))
        still_remaining: list[dict[str, Any]] = []
        for f in remaining_eligible:
            fid = f["family_id"]
            if dev_count < private_dev_target and (dev_count <= sealed_count or sealed_count >= sealed_test_target):
                assignments[fid] = "private_dev"
                dev_count += 1
            elif sealed_count < sealed_test_target:
                assignments[fid] = "sealed_test"
                sealed_count += 1
            else:
                still_remaining.append(f)
        remaining_eligible = still_remaining

    for f in remaining_eligible:
        assignments[f["family_id"]] = "train"

    # Build summary stats
    split_counts = Counter(assignments.values())
    stratum_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"private_dev": 0, "sealed_test": 0, "train": 0})
    for f in families:
        key = f"{f['track']}::{f['category']}"
        stratum_counts[key][assignments[f["family_id"]]] += 1

    stats = {
        "total_families": len(families),
        "eligible_for_holdout": len(eligible),
        "train_only_families": len(train_only),
        "split_counts": {s: split_counts.get(s, 0) for s in VALID_SPLITS},
        "stratum_counts": {k: dict(v) for k, v in sorted(stratum_counts.items())},
        "holdout_targets_met": {
            "private_dev": split_counts.get("private_dev", 0) >= private_dev_target,
            "sealed_test": split_counts.get("sealed_test", 0) >= sealed_test_target,
        },
        "low_yield_warning": (
            split_counts.get("private_dev", 0) < private_dev_target
            or split_counts.get("sealed_test", 0) < sealed_test_target
        ),
    }
    return assignments, stats


def create_scaffold_manifest(
    *,
    public_eval_files: dict[str, Path] | None = None,
    prior_v3_files: dict[str, Path] | None = None,
    quotas: dict[str, Any] | None = None,
    salt: str = DEFAULT_ASSIGNMENT_SALT,
    eval_config_path: Path | None = None,
    eval_config_hash: str = "",
    require_files: bool = True,
) -> dict[str, Any]:
    """Create the pre-synthesis frozen-rules Round 4 §1 split manifest scaffold."""
    pub_files = public_eval_files or DEFAULT_PUBLIC_EVAL_FILES
    v3_files = prior_v3_files or DEFAULT_PRIOR_V3_FILES
    q = dict(DEFAULT_QUOTAS)
    if quotas:
        q.update(quotas)

    # Verify all three public eval files + prior v3 files exist and hash them (fail closed!)
    pub_info = _describe_reference_files(pub_files, require_files=require_files)
    if require_files:
        for req_name in ("swifteval", "humaneval_swift", "baseline_prompts"):
            if req_name not in pub_info:
                raise SplitManifestError(f"Missing required public eval file key: {req_name}")
    v3_info = _describe_reference_files(v3_files, require_files=require_files)

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "status": "rules_frozen_pre_synthesis",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "rules_frozen": True,
        "families_frozen": False,
        "families_frozen_utc": None,
        "assignment_rules": {
            "algorithm": ASSIGNMENT_ALGORITHM,
            "salt": salt,
            "stratify_by": ["track", "category"],
            "quotas": q,
            "family_grouping": [
                "explicit_family_id",
                "lineage_keys(base_family_id,root_id,parent_id,origin_id,source_id)",
                "derivation_suffix_normalization(v,var,variant,repair,fix,ctxsplit,split,copy,dup,w)",
                "union_find_content_collision(exact_hashes,prompt_6grams,prompt_jaccard,prompt_containment,code_7grams,code_5gram_containment,decl_signatures)",
            ],
            "holdout_eligibility": {
                "require_independent_verification": True,
                "exclude_repaired_tasks": True,
                "exclude_train_only_tasks": True,
                "exclude_public_eval_overlap": True,
                "exclude_prior_v3_overlap": True,
            },
            "holdout_isolation": {
                "forbidden_purposes": list(TRAIN_ONLY_PURPOSES),
                "freeze_ids_before_augmentation": True,
            },
        },
        "sealed_guard": {
            "sealed_eval_locked": True,
            "allow_sealed_scoring": False,
            "max_sealed_evaluations": 1,
            "requires_astra_finalist_lock": True,
        },
        "eval_config": {
            "path": _rel_or_abs(eval_config_path) if eval_config_path else "configs/round4_eval_config.json",
            "config_hash": eval_config_hash,
        },
        "reference_corpora": {
            "public_eval": pub_info,
            "prior_v3": v3_info,
        },
        "population_report": None,
        "split_counts": {s: 0 for s in VALID_SPLITS},
        "stratum_counts": {},
        "families": {},
    }
    manifest["manifest_hash"] = compute_manifest_hash(manifest)
    return manifest


def verify_manifest_integrity(
    manifest: dict[str, Any],
    *,
    verify_reference_files: bool = True,
    repo_root: Path | None = None,
) -> None:
    """Fail-closed verification of manifest schema, tamper hash, and reference corpus hashes."""
    if manifest.get("schema_version") not in SUPPORTED_MANIFEST_SCHEMAS:
        raise SplitManifestError(
            f"Unsupported manifest schema_version: {manifest.get('schema_version')!r}"
        )
    expected_hash = manifest.get("manifest_hash")
    actual_hash = compute_manifest_hash(manifest)
    if not expected_hash or expected_hash != actual_hash:
        raise SplitManifestError(
            f"Manifest tamper/hash mismatch: expected={expected_hash!r}, actual={actual_hash!r}"
        )
    if manifest.get("schema_version") == DESIGN_A_SCHEMA_VERSION:
        expected_rules, actual_rules = manifest.get("rules_hash"), compute_rules_hash(manifest)
        if not expected_rules or expected_rules != actual_rules:
            raise SplitManifestError(
                f"Design A rules hash mismatch: expected={expected_rules!r}, actual={actual_rules!r}"
            )

    ref = manifest.get("reference_corpora") or {}
    pub = ref.get("public_eval") or {}
    for req_name in ("swifteval", "humaneval_swift", "baseline_prompts"):
        if req_name not in pub:
            raise SplitManifestError(f"Manifest missing required public_eval reference: {req_name}")

    if verify_reference_files:
        base = repo_root or REPO
        for group_name in ("public_eval", "prior_v3"):
            for name, meta in (ref.get(group_name) or {}).items():
                p = Path(meta["path"])
                full = p if p.is_absolute() else (base / p)
                if not full.exists():
                    raise FileNotFoundError(
                        f"Reference corpus '{group_name}.{name}' missing at {full}"
                    )
                cur_sha = file_sha256(full)
                if cur_sha != meta["sha256"]:
                    raise SplitManifestError(
                        f"Reference corpus '{group_name}.{name}' hash drifted: "
                        f"manifest={meta['sha256']} vs disk={cur_sha}"
                    )


def populate_and_freeze_manifest(
    scaffold_manifest: dict[str, Any],
    candidate_records: list[dict[str, Any]],
    *,
    public_eval_files: dict[str, Path] | None = None,
    prior_v3_files: dict[str, Path] | None = None,
    require_files: bool = True,
    dedup_index_kwargs: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Deduplicate new candidates against public evals + prior v3, cluster families,
    assign stratified holdout-first splits, and freeze family IDs before augmentation.

    Returns (frozen_manifest, split_records_by_split).
    """
    verify_manifest_integrity(scaffold_manifest, verify_reference_files=False)
    if scaffold_manifest.get("families_frozen"):
        raise SplitManifestError("Manifest families are already frozen; refusing to re-populate.")

    pub_files = public_eval_files or DEFAULT_PUBLIC_EVAL_FILES
    v3_files = prior_v3_files or DEFAULT_PRIOR_V3_FILES

    # 1. Build fail-closed HeldOutDedup across all 3 public eval files
    held_out = HeldOutDedup(
        swifteval_path=pub_files["swifteval"],
        humaneval_path=pub_files["humaneval_swift"],
        baseline_prompts_path=pub_files["baseline_prompts"],
        require_files=require_files,
    )

    # 2. Build fail-closed CorpusDedupIndex across all prior v3 SFT/RL files
    v3_index = CorpusDedupIndex(**(dedup_index_kwargs or {}))
    v3_loaded_counts: dict[str, int] = {}
    for name, path in sorted(v3_files.items()):
        v3_loaded_counts[name] = v3_index.add_jsonl(path, prefix=name, require_file=require_files)

    # 3. Filter candidates against public evals and prior v3 (never let overlaps enter Round 4)
    clean_candidates: list[dict[str, Any]] = []
    rejected_public: list[dict[str, str]] = []
    rejected_v3: list[dict[str, str]] = []

    for i, r in enumerate(candidate_records):
        rid = str(r.get("id") or f"cand_{i}")
        prompt = str(r.get("user") or r.get("prompt") or r.get("query") or "")
        resp = str(r.get("assistant") or r.get("solution") or r.get("response") or "")
        ctx = str(r.get("context") or "")
        tests = str(r.get("tests") or "")
        entry = str(r.get("entrypoint") or "")

        is_pub, pub_reason = held_out.check(prompt, resp, context=ctx, tests=tests, entrypoint=entry)
        if is_pub:
            rejected_public.append({"id": rid, "reason": pub_reason})
            continue

        is_v3, v3_reason = v3_index.check_record(r, label=rid)
        if is_v3:
            rejected_v3.append({"id": rid, "reason": v3_reason})
            continue

        clean_candidates.append(dict(r))

    # 4. Cluster clean candidates into permutation-invariant canonical families
    families = cluster_candidate_families(clean_candidates, dedup_index_kwargs=dedup_index_kwargs)

    # 5. Deterministic stratified holdout-first split assignment
    rules = scaffold_manifest["assignment_rules"]
    quotas = rules["quotas"]
    assignments, split_stats = assign_family_splits(
        families,
        private_dev_target=int(quotas["private_dev_target"]),
        sealed_test_target=int(quotas["sealed_test_target"]),
        track_ratio=quotas.get("track_ratio"),
        salt=str(rules["salt"]),
        protect_holdouts_on_low_yield=bool(quotas.get("protect_holdouts_on_low_yield", True)),
    )

    # 6. Build frozen manifest & routed split records
    frozen = json.loads(json.dumps(scaffold_manifest))
    now = datetime.now(timezone.utc).isoformat()
    frozen["status"] = "populated_frozen"
    frozen["families_frozen"] = True
    frozen["families_frozen_utc"] = now
    frozen["split_counts"] = split_stats["split_counts"]
    frozen["stratum_counts"] = split_stats["stratum_counts"]
    frozen["population_report"] = {
        "input_candidates": len(candidate_records),
        "rejected_public_eval": len(rejected_public),
        "rejected_prior_v3": len(rejected_v3),
        "clean_candidates": len(clean_candidates),
        "canonical_families": len(families),
        "v3_reference_rows": v3_loaded_counts,
        "holdout_targets_met": split_stats["holdout_targets_met"],
        "low_yield_warning": split_stats["low_yield_warning"],
        "rejected_public_samples": rejected_public[:25],
        "rejected_v3_samples": rejected_v3[:25],
    }

    split_records: dict[str, list[dict[str, Any]]] = {s: [] for s in VALID_SPLITS}
    fam_entries: dict[str, dict[str, Any]] = {}
    suppressed_holdout_variants = 0

    for fam in families:
        fid = fam["family_id"]
        split = assignments[fid]
        fam_entries[fid] = {
            "split": split,
            "track": fam["track"],
            "category": fam["category"],
            "eligible_for_holdout": fam["eligible_for_holdout"],
            "member_ids": fam["member_ids"],
            "canonical_holdout_member_id": fam["member_ids"][0] if split in HOLDOUT_SPLITS and fam["member_ids"] else None,
            "prompt_hashes": fam["prompt_hashes"],
            "code_hashes": fam["code_hashes"],
            "context_hashes": fam["context_hashes"],
            "tests_hashes": fam["tests_hashes"],
            "entrypoint_hashes": fam["entrypoint_hashes"],
            "decl_signatures": fam["decl_signatures"],
            "frozen_utc": now,
        }
        if split in HOLDOUT_SPLITS:
            # Keep strictly ONE canonical task per family in private_dev / sealed_test so
            # clustered variants never duplicate or overweight a holdout family; all variant
            # IDs and hashes remain locked in `fam_entries[fid]` to block training leakage.
            rep = dict(fam["members"][0])
            rep["family_id"] = fid
            rep["split"] = split
            split_records[split].append(rep)
            suppressed_holdout_variants += max(0, len(fam["members"]) - 1)
        else:
            for rec in fam["members"]:
                tagged = dict(rec)
                tagged["family_id"] = fid
                tagged["split"] = split
                split_records[split].append(tagged)

    frozen["population_report"]["holdout_family_variants_suppressed"] = suppressed_holdout_variants
    frozen["families"] = fam_entries
    frozen["manifest_hash"] = compute_manifest_hash(frozen)
    return frozen, split_records


def route_augmented_records(
    manifest: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    purpose: str,
    holdout_records: list[dict[str, Any]] | None = None,
    public_eval_files: dict[str, Path] | None = None,
    prior_v3_files: dict[str, Path] | None = None,
    require_files: bool = True,
    check_prior_v3: bool = False,
) -> list[dict[str, Any]]:
    """Gate augmented/derived records (variants, repairs, context splits, weighted copies)
    using a frozen manifest.

    Fails closed if:
      - Manifest integrity fails or `families_frozen` is False (must freeze IDs before augmentation!)
      - `purpose == "sealed_test_eval"` while `sealed_eval_locked` is True
      - Any record collides with public eval files (all 3 required)
      - Any training/RL/repair/calibration/teacher_prompt/context_split record belongs to or
        collides (by lineage, hashes, n-grams, containment, or declaration header) with a
        `private_dev` or `sealed_test` family!
      - Any record has an unknown `family_id` not present in the frozen manifest.
    """
    verify_manifest_integrity(manifest, verify_reference_files=False)
    if not manifest.get("families_frozen"):
        raise SplitManifestError(
            "Manifest families are NOT frozen yet. Populate and freeze family IDs before augmentation."
        )

    valid_purposes = set(TRAIN_ONLY_PURPOSES) | {"private_dev_eval", "sealed_test_eval"}
    if purpose not in valid_purposes:
        raise SplitManifestError(f"Unknown routing purpose: {purpose!r}")

    if purpose == "sealed_test_eval":
        guard = manifest.get("sealed_guard") or {}
        if guard.get("sealed_eval_locked", True) or not guard.get("allow_sealed_scoring", False):
            raise SealedEvalLockedError(
                "sealed_test is locked in manifest. Do not score sealed tasks until finalists are locked."
            )

    pub_files = public_eval_files or DEFAULT_PUBLIC_EVAL_FILES
    held_out = HeldOutDedup(
        swifteval_path=pub_files["swifteval"],
        humaneval_path=pub_files["humaneval_swift"],
        baseline_prompts_path=pub_files["baseline_prompts"],
        require_files=require_files,
    )

    v3_index: CorpusDedupIndex | None = None
    if check_prior_v3:
        v3_index = CorpusDedupIndex()
        for name, path in sorted((prior_v3_files or DEFAULT_PRIOR_V3_FILES).items()):
            v3_index.add_jsonl(path, prefix=name, require_file=require_files)

    families = manifest.get("families") or {}
    # Map known member IDs (and suffix-normalized IDs) and hashes -> (family_id, split)
    member_to_fam: dict[str, str] = {}
    holdout_hashes: dict[str, tuple[str, str]] = {}
    holdout_decl_sigs: dict[str, tuple[str, str]] = {}
    for fid, meta in families.items():
        split = meta["split"]
        member_to_fam[fid] = fid
        for mid in meta.get("member_ids", []):
            member_to_fam[mid] = fid
            member_to_fam[normalize_lineage_token(mid)] = fid
        if split in HOLDOUT_SPLITS:
            for hk in ("prompt_hashes", "code_hashes", "context_hashes", "tests_hashes", "entrypoint_hashes"):
                for h in meta.get(hk, []):
                    holdout_hashes[h] = (fid, f"{split}:{hk}")
            for sig in meta.get("decl_signatures", []):
                holdout_decl_sigs[sig] = (fid, f"{split}:decl_sig")

    holdout_index = CorpusDedupIndex()
    for i, hr in enumerate(holdout_records or []):
        hsplit = str(hr.get("split") or "")
        hfid = str(hr.get("family_id") or "")
        if hsplit in HOLDOUT_SPLITS or (hfid in families and families[hfid]["split"] in HOLDOUT_SPLITS):
            holdout_index.add_record(hr, label=f"holdout:{hfid or i}")

    routed: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        rid = str(rec.get("id") or f"aug_{i}")
        prompt = str(rec.get("user") or rec.get("prompt") or rec.get("query") or "")
        resp = str(rec.get("assistant") or rec.get("solution") or rec.get("response") or "")
        ctx = str(rec.get("context") or "")
        tests = str(rec.get("tests") or "")
        entry = str(rec.get("entrypoint") or "")

        # 1. Public eval contamination check
        is_pub, pub_reason = held_out.check(prompt, resp, context=ctx, tests=tests, entrypoint=entry)
        if is_pub:
            raise LeakageError(f"Record '{rid}' for '{purpose}' overlaps public eval: {pub_reason}")

        # 2. Optional prior v3 overlap check
        if v3_index is not None:
            is_v3, v3_reason = v3_index.check_record(rec, label=rid)
            if is_v3:
                raise LeakageError(f"Record '{rid}' for '{purpose}' overlaps prior v3: {v3_reason}")

        fp = fingerprint_record(rec, label=rid)

        # 3. For train-only purposes, check content collision against holdouts FIRST (catches stripped lineage!)
        if purpose in TRAIN_ONLY_PURPOSES:
            for h_val in (
                fp.prompt_stripped_hash,
                fp.code_norm_hash,
                fp.context_norm_hash,
                fp.tests_norm_hash,
                fp.entrypoint_norm_hash,
            ):
                if h_val and h_val in holdout_hashes:
                    hfid, htag = holdout_hashes[h_val]
                    raise LeakageError(
                        f"Record '{rid}' for '{purpose}' matches holdout family '{hfid}' ({htag})"
                    )
            for sig in fp.decl_signatures:
                if sig in holdout_decl_sigs:
                    hfid, htag = holdout_decl_sigs[sig]
                    raise LeakageError(
                        f"Record '{rid}' for '{purpose}' matches holdout declaration '{hfid}' ({htag}: {sig})"
                    )
            if holdout_index.entries:
                hit, reason = holdout_index.check_record(rec, label=rid)
                if hit:
                    raise LeakageError(
                        f"Record '{rid}' for '{purpose}' collides with holdout content: {reason}"
                    )

        # 4. Resolve family_id via explicit lineage or known member IDs
        resolved_fid = ""
        for k in LINEAGE_KEYS:
            val = str(rec.get(k) or "").strip()
            if val in families:
                resolved_fid = val
                break
            if val in member_to_fam:
                resolved_fid = member_to_fam[val]
                break
            norm_val = normalize_lineage_token(val)
            if norm_val in member_to_fam:
                resolved_fid = member_to_fam[norm_val]
                break
        if not resolved_fid and rid:
            if rid in member_to_fam:
                resolved_fid = member_to_fam[rid]
            else:
                norm_rid = normalize_lineage_token(rid)
                if norm_rid in member_to_fam:
                    resolved_fid = member_to_fam[norm_rid]

        if not resolved_fid or resolved_fid not in families:
            raise SplitManifestError(
                f"Record '{rid}' for '{purpose}' has unknown/unfrozen family lineage "
                f"(family_id={rec.get('family_id')!r}). Freeze family IDs before augmentation."
            )

        assigned_split = families[resolved_fid]["split"]
        if purpose in TRAIN_ONLY_PURPOSES and assigned_split != "train":
            raise LeakageError(
                f"Holdout leakage blocked: record '{rid}' (family '{resolved_fid}', split='{assigned_split}') "
                f"is forbidden in purpose='{purpose}'."
            )
        if purpose == "private_dev_eval" and assigned_split != "private_dev":
            raise LeakageError(
                f"Split mismatch: record '{rid}' (family '{resolved_fid}', split='{assigned_split}') "
                f"is not in private_dev."
            )
        if purpose == "sealed_test_eval" and assigned_split != "sealed_test":
            raise LeakageError(
                f"Split mismatch: record '{rid}' (family '{resolved_fid}', split='{assigned_split}') "
                f"is not in sealed_test."
            )

        out_rec = dict(rec)
        out_rec["family_id"] = resolved_fid
        out_rec["split"] = assigned_split
        out_rec.setdefault("derivation_kind", "original")
        routed.append(out_rec)

    return routed


def audit_round4_splits(
    *,
    manifest: dict[str, Any] | None = None,
    splits: dict[str, list[dict[str, Any]]] | None = None,
    public_eval_files: dict[str, Path] | None = None,
    prior_v3_files: dict[str, Path] | None = None,
    require_files: bool = True,
    fail_closed: bool = True,
    audit_prior_v3_against_public: bool = True,
) -> dict[str, Any]:
    """Comprehensive fail-closed overlap and leakage audit across all splits and reference corpora.

    Checks:
      1. Reference file existence & manifest integrity (if manifest provided).
      2. Zero overlap between every Round 4 split (`train_sft`, `train_rl`, `train_repairs`,
         `train_calibration`, `teacher_prompts`, `private_dev`, `sealed_test`) and ALL THREE
         public eval files.
      3. Zero overlap between every Round 4 split and ALL prior v3 SFT/RL corpora.
      4. Zero cross-split overlap between any training/RL/repair/calibration/teacher_prompt
         split and `private_dev` or `sealed_test`, and zero overlap between `private_dev`
         and `sealed_test`.
      5. Manifest split conformance (every row's family matches its frozen split; weighted
         copies within train_sft are counted explicitly and permitted).
      6. Informational historical audit of existing v3 SFT/RL files against public evals
         and each other (preserving v3 untouched while documenting historical baselines).
    """
    pub_files = public_eval_files or DEFAULT_PUBLIC_EVAL_FILES
    v3_files = prior_v3_files or DEFAULT_PRIOR_V3_FILES

    if manifest is not None:
        verify_manifest_integrity(manifest, verify_reference_files=require_files)

    # 1. Fail-closed load of all 3 public eval files
    held_out = HeldOutDedup(
        swifteval_path=pub_files["swifteval"],
        humaneval_path=pub_files["humaneval_swift"],
        baseline_prompts_path=pub_files["baseline_prompts"],
        require_files=require_files,
    )

    # 2. Fail-closed load of prior v3 SFT & RL files
    v3_index = CorpusDedupIndex()
    v3_rows_by_name: dict[str, list[dict[str, Any]]] = {}
    v3_hashes: dict[str, str] = {}
    for name, path in sorted(v3_files.items()):
        rows = _load_jsonl_strict(path, label=name) if require_files or path.exists() else []
        v3_rows_by_name[name] = rows
        if path.exists():
            v3_hashes[name] = file_sha256(path)
        for i, r in enumerate(rows):
            rid = str(r.get("id") or i)
            v3_index.add_record(r, label=f"{name}:{rid}")

    # 3. Historical v3 diagnostic audit (read-only; does not fail Round 4 gate)
    v3_historical: dict[str, Any] = {
        "files": {
            name: {"rows": len(rows), "sha256": v3_hashes.get(name, "")}
            for name, rows in v3_rows_by_name.items()
        },
        "sft_vs_rl_shared_ids": 0,
        "public_eval_findings": {},
    }
    if "v3_deepseek_sft" in v3_rows_by_name and "v3_deepseek_rl" in v3_rows_by_name:
        sft_ids = {str(r.get("id")) for r in v3_rows_by_name["v3_deepseek_sft"] if r.get("id")}
        rl_ids = {str(r.get("id")) for r in v3_rows_by_name["v3_deepseek_rl"] if r.get("id")}
        v3_historical["sft_vs_rl_shared_ids"] = len(sft_ids & rl_ids)

    if audit_prior_v3_against_public:
        for name, rows in v3_rows_by_name.items():
            findings: list[dict[str, str]] = []
            for i, r in enumerate(rows):
                rid = str(r.get("id") or i)
                prompt = str(r.get("user") or "")
                resp = str(r.get("assistant") or "")
                ctx = str(r.get("context") or "")
                tests = str(r.get("tests") or "")
                hit, reason = held_out.check(prompt, resp, context=ctx, tests=tests)
                if hit:
                    findings.append({"id": rid, "reason": reason})
            v3_historical["public_eval_findings"][name] = {
                "count": len(findings),
                "samples": findings[:25],
            }

    # 4. Audit Round 4 splits (if provided)
    r4_splits = splits or {}
    violations: list[dict[str, Any]] = []
    split_summaries: dict[str, dict[str, Any]] = {}
    manifest_families = (manifest or {}).get("families") or {}

    expected_split_for_bucket = {
        "train_sft": "train",
        "train_rl": "train",
        "train_repairs": "train",
        "train_context_splits": "train",
        "train_calibration": "train",
        "teacher_prompts": "train",
        "private_dev": "private_dev",
        "sealed_test": "sealed_test",
    }

    split_indices: dict[str, CorpusDedupIndex] = {}
    for bucket, rows in sorted(r4_splits.items()):
        idx = CorpusDedupIndex()
        seen_exact_keys: Counter[tuple[str, str]] = Counter()
        fams_in_bucket: set[str] = set()
        for i, r in enumerate(rows):
            rid = str(r.get("id") or f"{bucket}_{i}")
            fid = str(r.get("family_id") or "")
            if fid:
                fams_in_bucket.add(fid)
            fp = idx.add_record(r, label=f"{bucket}:{rid}")
            seen_exact_keys[(fp.prompt_stripped_hash, fp.code_norm_hash)] += 1

            # 4a. Check against public evals (all 3 files)
            is_pub, pub_reason = held_out.check(
                str(r.get("user") or r.get("prompt") or r.get("query") or ""),
                str(r.get("assistant") or r.get("solution") or r.get("response") or ""),
                context=str(r.get("context") or ""),
                tests=str(r.get("tests") or ""),
                entrypoint=str(r.get("entrypoint") or ""),
            )
            if is_pub:
                violations.append(
                    {
                        "type": "public_eval_overlap",
                        "bucket": bucket,
                        "record_id": rid,
                        "family_id": fid,
                        "detail": pub_reason,
                    }
                )

            # 4b. Check against prior v3 SFT/RL
            is_v3, v3_reason = v3_index.check_record(r, label=f"{bucket}:{rid}")
            if is_v3:
                violations.append(
                    {
                        "type": "prior_v3_overlap",
                        "bucket": bucket,
                        "record_id": rid,
                        "family_id": fid,
                        "detail": v3_reason,
                    }
                )

            # 4c. Check against frozen manifest membership if manifest has frozen families
            if manifest and manifest.get("families_frozen"):
                exp_split = expected_split_for_bucket.get(bucket)
                if exp_split is not None:
                    if not fid or fid not in manifest_families:
                        violations.append(
                            {
                                "type": "unknown_family_id",
                                "bucket": bucket,
                                "record_id": rid,
                                "family_id": fid,
                                "detail": "Missing or unregistered family_id in frozen manifest",
                            }
                        )
                    elif manifest_families[fid]["split"] != exp_split:
                        violations.append(
                            {
                                "type": "manifest_split_violation",
                                "bucket": bucket,
                                "record_id": rid,
                                "family_id": fid,
                                "detail": (
                                    f"Manifest assigns family '{fid}' to "
                                    f"'{manifest_families[fid]['split']}', not '{exp_split}'"
                                ),
                            }
                        )

        weighted_copies = sum(cnt - 1 for cnt in seen_exact_keys.values() if cnt > 1)
        if bucket in ("private_dev", "sealed_test"):
            if weighted_copies > 0:
                violations.append(
                    {
                        "type": "duplicate_in_holdout",
                        "bucket": bucket,
                        "record_id": "",
                        "family_id": "",
                        "detail": f"Found {weighted_copies} duplicate rows inside holdout bucket '{bucket}'",
                    }
                )
            if fams_in_bucket and len(fams_in_bucket) < len(rows):
                violations.append(
                    {
                        "type": "multi_member_family_in_holdout",
                        "bucket": bucket,
                        "record_id": "",
                        "family_id": "",
                        "detail": (
                            f"Holdout bucket '{bucket}' has {len(rows)} rows across only "
                            f"{len(fams_in_bucket)} families (expected 1 canonical task per family)"
                        ),
                    }
                )

        split_indices[bucket] = idx
        split_summaries[bucket] = {
            "rows": len(rows),
            "unique_families": len(fams_in_bucket),
            "intra_bucket_weighted_copies": weighted_copies,
        }

    # 5. Cross-split pairwise checks (every train-like bucket vs holdouts, plus private_dev vs sealed_test)
    train_buckets = [
        b for b in sorted(r4_splits.keys())
        if expected_split_for_bucket.get(b) == "train"
    ]
    cross_pairs: list[tuple[str, str]] = []
    for tb in train_buckets:
        if "private_dev" in r4_splits:
            cross_pairs.append((tb, "private_dev"))
        if "sealed_test" in r4_splits:
            cross_pairs.append((tb, "sealed_test"))
    if "private_dev" in r4_splits and "sealed_test" in r4_splits:
        cross_pairs.append(("private_dev", "sealed_test"))

    pairwise_summary: dict[str, int] = {}
    for left_name, right_name in cross_pairs:
        right_idx = split_indices[right_name]
        pair_hits = 0
        for i, r in enumerate(r4_splits[left_name]):
            rid = str(r.get("id") or f"{left_name}_{i}")
            fid = str(r.get("family_id") or "")
            hit, reason = right_idx.check_record(r, label=f"{left_name}:{rid}")
            if hit:
                pair_hits += 1
                violations.append(
                    {
                        "type": "cross_split_leakage",
                        "bucket": f"{left_name} <-> {right_name}",
                        "record_id": rid,
                        "family_id": fid,
                        "detail": reason,
                    }
                )
        pairwise_summary[f"{left_name}__vs__{right_name}"] = pair_hits

    passed = len(violations) == 0
    report: dict[str, Any] = {
        "schema_version": "round4.overlap_report.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "fail_closed": fail_closed,
        "manifest_status": manifest.get("status") if manifest else None,
        "manifest_hash": manifest.get("manifest_hash") if manifest else None,
        "public_eval_reference": {
            "counts": dict(held_out.source_counts),
            "hashes": dict(held_out.source_hashes),
        },
        "v3_historical_audit": v3_historical,
        "round4_splits": split_summaries,
        "cross_split_overlaps": pairwise_summary,
        "violation_count": len(violations),
        "violations": violations[:100],
    }

    if fail_closed and not passed:
        sample = violations[0]
        raise LeakageError(
            f"Round 4 overlap audit FAILED ({len(violations)} violation(s)); "
            f"first: [{sample['type']}] {sample['bucket']} {sample['record_id']} -> {sample['detail']}"
        )
    return report


def format_overlap_report_md(report: dict[str, Any]) -> str:
    """Render a concise Markdown overlap & leakage report."""
    pub = report["public_eval_reference"]
    v3 = report["v3_historical_audit"]
    status_str = "PASS (0 Round 4 violations)" if report["passed"] else f"FAIL ({report['violation_count']} violations)"

    lines = [
        "# Round 4 §1 Overlap & Leakage Audit Report",
        "",
        f"- **Generated (UTC):** `{report['created_utc']}`",
        f"- **Audit Status:** **{status_str}**",
        f"- **Manifest Status:** `{report.get('manifest_status') or 'none'}`",
        f"- **Manifest Hash:** `{report.get('manifest_hash') or 'none'}`",
        "",
        "## 1. Public Evaluation Reference Files (Fail-Closed)",
        "",
        "| Corpus | Rows | SHA-256 (prefix) |",
        "|---|---:|---|",
    ]
    for name in sorted(pub["counts"].keys()):
        lines.append(f"| `{name}` | {pub['counts'][name]} | `{pub['hashes'].get(name, '')[:16]}` |")

    lines.extend(
        [
            "",
            "## 2. Prior Round 3 Corpus Baseline Audit (Preserved Untouched)",
            "",
            "| Corpus | Rows | SHA-256 (prefix) | Public-Eval Findings (Upgraded Filter) |",
            "|---|---:|---|---:|",
        ]
    )
    for name, meta in sorted(v3["files"].items()):
        f_cnt = v3["public_eval_findings"].get(name, {}).get("count", 0)
        lines.append(f"| `{name}` | {meta['rows']} | `{meta['sha256'][:16]}` | {f_cnt} |")

    lines.extend(
        [
            "",
            f"- **v3 SFT ↔ RL shared task IDs:** `{v3['sft_vs_rl_shared_ids']}` "
            "(confirms `ROUND4.md` note that Round 3 combined the full RL pool after splitting SFT, "
            "so v3 SFT val cannot serve as an independent post-RL selection set).",
        ]
    )

    for name, info in sorted(v3["public_eval_findings"].items()):
        if info["count"] > 0:
            lines.append(f"- **Upgraded filter findings in preserved `{name}` (`{info['count']}` rows):**")
            for s in info["samples"][:12]:
                lines.append(f"  - `{s['id']}` → `{s['reason']}`")

    lines.extend(["", "## 3. Round 4 Splits & Cross-Split Checks", ""])
    if report["round4_splits"]:
        lines.extend(
            [
                "| Split Bucket | Rows | Unique Families | Intra-Bucket Weighted Copies |",
                "|---|---:|---:|---:|",
            ]
        )
        for b, m in sorted(report["round4_splits"].items()):
            lines.append(
                f"| `{b}` | {m['rows']} | {m['unique_families']} | {m['intra_bucket_weighted_copies']} |"
            )
    else:
        lines.append("- Pre-synthesis scaffold verified: `0` Round 4 tasks populated yet (no API credits spent, no sealed tasks evaluated).")

    if report["cross_split_overlaps"]:
        lines.extend(["", "| Split Pair | Collisions |", "|---|---:|"])
        for pair, cnt in sorted(report["cross_split_overlaps"].items()):
            lines.append(f"| `{pair}` | {cnt} |")

    if report["violations"]:
        lines.extend(["", "## 4. Violations", ""])
        for v in report["violations"][:25]:
            lines.append(f"- `[{v['type']}]` `{v['bucket']}` `{v['record_id']}`: {v['detail']}")

    return "\n".join(lines) + "\n"


# ================================================================================ Design A (exact track quotas)
#
# Versioned alongside the frozen v1 manifest (`configs/round4_split_manifest.json`, hash 86727ed2…), which this
# section never touches. The rule set is hashed apart from population (`rules_hash`) so the linked scoring config
# (`configs/round4_eval_config_design_a.json`) can bind the rules before and after the families are filled in.


def design_a_row_sha256(row: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(row).encode("utf-8")).hexdigest()


def design_a_view_sha256(rows: list[dict[str, Any]]) -> str:
    """Bind all clean members of one view, independent of file and row order."""
    ordered = sorted(rows, key=lambda row: row["id"])
    return hashlib.sha256(_canonical_json(ordered).encode("utf-8")).hexdigest()


def create_design_a_scaffold(
    *,
    public_eval_files: dict[str, Path] | None = None,
    prior_v3_files: dict[str, Path] | None = None,
    require_files: bool = True,
    salt: str = DESIGN_A_SALT,
) -> dict[str, Any]:
    """Empty Design A scaffold: 25 algorithm + 25 context families each for private_dev and sealed_test."""
    m = create_scaffold_manifest(
        public_eval_files=public_eval_files,
        prior_v3_files=prior_v3_files,
        salt=salt,
        require_files=require_files,
    )
    m.pop("manifest_hash")
    m["schema_version"] = DESIGN_A_SCHEMA_VERSION
    m["status"] = "rules_frozen_pre_assignment"
    rules = m["assignment_rules"]
    rules["algorithm"] = DESIGN_A_ALGORITHM
    rules["stratify_by"] = ["track (exact quota)", "category (largest remainder within track)"]
    rules["quotas"] = {
        "private_dev_target": sum(DESIGN_A_TRACK_QUOTAS["private_dev"].values()),
        "sealed_test_target": sum(DESIGN_A_TRACK_QUOTAS["sealed_test"].values()),
        "per_track": copy.deepcopy(DESIGN_A_TRACK_QUOTAS),
        "exact": True,
        "borrow_across_tracks": False,
        "stop_on_shortage": True,
    }
    rules["family_grouping"] = rules["family_grouping"] + ["both_raw_views(sft,rl)_clustered_together"]
    rules["holdout_eligibility"].update({
        "require_explicit_member_flags": dict(DESIGN_A_REQUIRED_FLAGS),
        "exclude_holdout_eligible_false": True,
        "require_single_track_family": True,
        "require_paired_views": list(DESIGN_A_VIEWS),
        "require_paired_view_agreement": list(DESIGN_A_PAIRED_FIELDS),
        "applies_to_every_member_in_every_view": True,
    })
    rules["holdout_representatives"] = {
        "per_family": 1,
        "rule": "lowest member id; both views present",
        "bind_view_sha256": True,
    }
    rules["holdout_isolation"].update({
        "sealed_excluded_from_all_trainer_inputs": True,
        "sft_validation": "private_dev canonical representatives only",
    })
    m["eval_config"] = {
        "path": BASE_EVAL_CONFIG_V2_PATH,
        "config_hash": BASE_EVAL_CONFIG_V2_HASH,
        "role": "base scoring policy; configs/round4_eval_config_design_a.json binds this rules_hash",
    }
    m["predecessor"] = {"manifest_path": LEGACY_MANIFEST_PATH, "manifest_hash": LEGACY_MANIFEST_HASH}
    m["rules_hash"] = compute_rules_hash(m)
    m["manifest_hash"] = compute_manifest_hash(m)
    return m


def _verify_design_a_families(manifest: dict[str, Any]) -> None:
    if manifest.get("status") != "populated_frozen":
        raise SplitManifestError(f"Design A manifest status is {manifest.get('status')!r}, not populated_frozen")
    fams = manifest.get("families") or {}
    if not fams:
        raise SplitManifestError("Design A manifest is marked frozen but lists no families")
    counts: dict[str, Counter] = {s: Counter() for s in HOLDOUT_SPLITS}
    member_owner: dict[str, str] = {}
    source_owner: dict[str, str] = {}
    for fid, meta in sorted(fams.items()):
        split = meta.get("split")
        if split not in VALID_SPLITS:
            raise SplitManifestError(f"Design A family {fid} has unknown split {split!r}")
        members = meta.get("member_ids") or []
        if not members or len(set(members)) != len(members):
            raise SplitManifestError(f"Design A family {fid} has empty or duplicate member_ids")
        for mid in members:
            if member_owner.setdefault(mid, fid) != fid:
                raise SplitManifestError(f"Member {mid} is listed in families {member_owner[mid]} and {fid}")
        for sfid in meta.get("source_family_ids") or []:
            if source_owner.setdefault(sfid, fid) != fid:
                raise SplitManifestError(f"Source family {sfid} spans components {source_owner[sfid]} and {fid}")
        rep = meta.get("canonical_holdout_member_id")
        if split in HOLDOUT_SPLITS:
            if meta.get("eligible_for_holdout") is not True or meta.get("ineligibility_reasons"):
                raise SplitManifestError(f"Ineligible family {fid} assigned to {split}")
            if rep != min(members):
                raise SplitManifestError(f"Holdout family {fid} lacks a canonical representative among its members")
            if sorted((meta.get("representative_sha256") or {}).keys()) != sorted(DESIGN_A_VIEWS):
                raise SplitManifestError(f"Holdout family {fid} does not bind both representative views")
            if meta.get("track") not in DESIGN_A_TRACK_QUOTAS[split]:
                raise SplitManifestError(f"Holdout family {fid} has unknown track {meta.get('track')!r}")
            counts[split][meta["track"]] += 1
        elif rep is not None or meta.get("representative_sha256") is not None:
            raise SplitManifestError(f"Training family {fid} carries a holdout representative")
    for split, per_track in DESIGN_A_TRACK_QUOTAS.items():
        if dict(counts[split]) != per_track:
            raise SplitManifestError(f"Design A {split} quota mismatch: {dict(counts[split])} != {per_track}")


def verify_design_a_manifest(
    manifest: dict[str, Any],
    *,
    populated: bool | None = None,
    expected_rules_hash: str | None = None,
    verify_reference_files: bool = False,
) -> None:
    """Fail-closed check of a Design A scaffold or populated manifest (rules, quotas, lock, membership)."""
    verify_manifest_integrity(manifest, verify_reference_files=verify_reference_files)
    if manifest.get("schema_version") != DESIGN_A_SCHEMA_VERSION:
        raise SplitManifestError(f"Not a Design A manifest: {manifest.get('schema_version')!r}")
    rules = manifest.get("assignment_rules") or {}
    quotas = rules.get("quotas") or {}
    if (rules.get("algorithm") != DESIGN_A_ALGORITHM or quotas.get("per_track") != DESIGN_A_TRACK_QUOTAS
            or quotas.get("exact") is not True or quotas.get("borrow_across_tracks") is not False):
        raise SplitManifestError("Design A manifest quotas or algorithm differ from the implemented rules")
    elig = rules.get("holdout_eligibility") or {}
    if (elig.get("require_explicit_member_flags") != DESIGN_A_REQUIRED_FLAGS
            or elig.get("require_independent_verification") is not True):
        raise SplitManifestError("Design A manifest does not require explicit independent verification")
    guard = manifest.get("sealed_guard") or {}
    if guard.get("sealed_eval_locked") is not True or guard.get("allow_sealed_scoring") is not False:
        raise SplitManifestError("Design A manifest must keep sealed_test locked")
    if expected_rules_hash is not None and manifest.get("rules_hash") != expected_rules_hash:
        raise SplitManifestError(
            f"Design A rules hash {manifest.get('rules_hash')!r} is not the bound {expected_rules_hash!r}"
        )
    frozen = manifest.get("families_frozen")
    if populated is True and frozen is not True:
        raise SplitManifestError("Design A manifest is not populated")
    if populated is False and frozen is not False:
        raise SplitManifestError("Design A manifest is already populated")
    if frozen is True:
        _verify_design_a_families(manifest)
    elif manifest.get("families") or manifest.get("status") != "rules_frozen_pre_assignment":
        raise SplitManifestError("Design A scaffold must be empty and pre-assignment")


def pair_design_a_views(
    sft_records: list[dict[str, Any]], rl_records: list[dict[str, Any]]
) -> dict[str, dict[str, dict[str, Any]]]:
    """id -> {"sft": row, "rl": row}. Every id needs both views, once each, agreeing on lineage and flags."""
    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    problems: list[str] = []
    for view, rows in zip(DESIGN_A_VIEWS, (sft_records, rl_records)):
        for i, r in enumerate(rows):
            rid = str(r.get("id") or "").strip()
            if not rid:
                problems.append(f"{view} row {i}: missing id")
            elif view in out[rid]:
                problems.append(f"{view} {rid}: duplicate id")
            else:
                out[rid][view] = r
    for rid, views in sorted(out.items()):
        missing = [v for v in DESIGN_A_VIEWS if v not in views]
        if missing:
            problems.append(f"{rid}: missing {missing} view")
            continue
        for k in DESIGN_A_PAIRED_FIELDS:
            if views["sft"].get(k) != views["rl"].get(k):
                problems.append(f"{rid}: views disagree on {k!r}")
    if problems:
        raise SplitManifestError(f"Design A paired views refused ({len(problems)}): " + "; ".join(problems[:20]))
    return dict(out)


def design_a_ineligibility(rows: list[dict[str, Any]]) -> list[str]:
    """Reasons a family (all members, both views) may not be held out. Empty means eligible."""
    reasons: set[str] = set()
    for r in rows:
        for flag, want in DESIGN_A_REQUIRED_FLAGS.items():
            if r.get(flag) is not want:
                reasons.add(f"{flag}_not_{str(want).lower()}")
        if r.get("holdout_eligible", True) is not True:
            reasons.add("holdout_eligible_not_true")
    if len({infer_track(r) for r in rows}) != 1:
        reasons.add("mixed_track")
    return sorted(reasons)


def assign_design_a_splits(
    families: list[dict[str, Any]],
    *,
    quotas: dict[str, dict[str, int]] | None = None,
    salt: str = DESIGN_A_SALT,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Exact per-track holdout quotas. Stops on any shortage; never borrows across tracks.

    Each family needs `family_id`, `track`, `category` and `eligible_for_holdout`. Within a track, holdout slots
    are spread over categories by largest remainder, families are taken in salted SHA-256 order, and the selected
    families alternate between private_dev and sealed_test. Ineligible and unselected families go to train.
    """
    q = quotas or DESIGN_A_TRACK_QUOTAS
    tracks = sorted({t for per in q.values() for t in per})
    eligible = {t: [f for f in families if f["eligible_for_holdout"] is True and f["track"] == t] for t in tracks}
    need = {t: {s: int(q.get(s, {}).get(t, 0)) for s in HOLDOUT_SPLITS} for t in tracks}
    shortages = [f"{t}: {len(eligible[t])} eligible < {sum(need[t].values())} required"
                 for t in tracks if len(eligible[t]) < sum(need[t].values())]
    if shortages:
        raise SplitManifestError(
            "Design A quota shortage; stopping before assignment (no cross-track borrowing): " + "; ".join(shortages)
        )

    assignments = {f["family_id"]: "train" for f in families}
    for t in tracks:
        n_dev, n_sealed = need[t]["private_dev"], need[t]["sealed_test"]
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for f in eligible[t]:
            by_cat[f["category"]].append(f)
        for fams in by_cat.values():
            fams.sort(key=lambda f: _deterministic_family_key(salt, f["family_id"]))
        cat_q = _largest_remainder_quotas({c: len(v) for c, v in sorted(by_cat.items())}, n_dev + n_sealed)
        selected = [f for c in sorted(by_cat) for f in by_cat[c][:cat_q[c]]]
        dev = sealed = 0
        for f in selected:
            if dev < n_dev and (sealed >= n_sealed or dev * n_sealed <= sealed * n_dev):
                assignments[f["family_id"]] = "private_dev"
                dev += 1
            else:
                assignments[f["family_id"]] = "sealed_test"
                sealed += 1
        if (dev, sealed) != (n_dev, n_sealed):
            raise SplitManifestError(f"Design A internal quota error on {t}: dev={dev}, sealed={sealed}")

    split_counts = Counter(assignments.values())
    per_track: dict[str, dict[str, int]] = {s: dict(Counter(
        f["track"] for f in families if assignments[f["family_id"]] == s)) for s in VALID_SPLITS}
    strata: dict[str, dict[str, int]] = defaultdict(lambda: {s: 0 for s in VALID_SPLITS})
    for f in families:
        strata[f"{f['track']}::{f['category']}"][assignments[f["family_id"]]] += 1
    stats = {
        "total_families": len(families),
        "eligible_by_track": {t: len(eligible[t]) for t in tracks},
        "split_counts": {s: split_counts.get(s, 0) for s in VALID_SPLITS},
        "split_track_counts": per_track,
        "stratum_counts": {k: dict(v) for k, v in sorted(strata.items())},
    }
    return assignments, stats


def populate_design_a_manifest(
    scaffold_manifest: dict[str, Any],
    sft_records: list[dict[str, Any]],
    rl_records: list[dict[str, Any]],
    *,
    public_eval_files: dict[str, Path] | None = None,
    prior_v3_files: dict[str, Path] | None = None,
    require_files: bool = True,
    dedup_index_kwargs: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Screen both views, cluster them together into whole families, assign exact quotas and freeze.

    Returns (frozen_manifest, holdout_representatives) where the latter maps each holdout split to one
    {"family_id", "id", "sft", "rl"} entry per family. Training rows are routed later by the dataset builder.
    """
    verify_design_a_manifest(scaffold_manifest, populated=False)
    views = pair_design_a_views(sft_records, rl_records)

    pub_files = public_eval_files or DEFAULT_PUBLIC_EVAL_FILES
    held_out = HeldOutDedup(
        swifteval_path=pub_files["swifteval"],
        humaneval_path=pub_files["humaneval_swift"],
        baseline_prompts_path=pub_files["baseline_prompts"],
        require_files=require_files,
    )
    v3_index = CorpusDedupIndex(**(dedup_index_kwargs or {}))
    v3_loaded = {name: v3_index.add_jsonl(path, prefix=name, require_file=require_files)
                 for name, path in sorted((prior_v3_files or DEFAULT_PRIOR_V3_FILES).items())}

    rejected_public: list[dict[str, str]] = []
    rejected_v3: list[dict[str, str]] = []
    clean_ids: list[str] = []
    for rid in sorted(views):
        hit = None
        for view in DESIGN_A_VIEWS:
            r = views[rid][view]
            is_pub, why = held_out.check(
                str(r.get("user") or r.get("prompt") or ""), str(r.get("assistant") or ""),
                context=str(r.get("context") or ""), tests=str(r.get("tests") or ""),
                entrypoint=str(r.get("entrypoint") or ""),
            )
            if is_pub:
                hit = (rejected_public, f"{view}: {why}")
                break
            is_v3, why = v3_index.check_record(r, label=f"{rid}:{view}")
            if is_v3:
                hit = (rejected_v3, f"{view}: {why}")
                break
        if hit:
            hit[0].append({"id": rid, "reason": hit[1]})
        else:
            clean_ids.append(rid)

    combined = [views[rid][v] for rid in clean_ids for v in DESIGN_A_VIEWS]
    clusters = cluster_candidate_families(combined, dedup_index_kwargs=dedup_index_kwargs)
    infos: list[dict[str, Any]] = []
    for fam in clusters:
        ids = sorted({str(m["id"]) for m in fam["members"]})
        rows = [views[i][v] for i in ids for v in DESIGN_A_VIEWS]
        reasons = design_a_ineligibility(rows)
        infos.append({
            "cluster": fam,
            "family_id": fam["family_id"],
            "track": fam["track"],
            "category": fam["category"],
            "eligible_for_holdout": not reasons,
            "ineligibility_reasons": reasons,
            "member_ids": ids,
            "source_family_ids": sorted({str(r.get("family_id") or "").strip() for r in rows} - {""}),
        })

    rules = scaffold_manifest["assignment_rules"]
    assignments, stats = assign_design_a_splits(
        infos, quotas=rules["quotas"]["per_track"], salt=str(rules["salt"])
    )

    frozen = json.loads(json.dumps(scaffold_manifest))
    now = datetime.now(timezone.utc).isoformat()
    reps: dict[str, list[dict[str, Any]]] = {s: [] for s in HOLDOUT_SPLITS}
    fam_entries: dict[str, dict[str, Any]] = {}
    for info in infos:
        fid, fam = info["family_id"], info["cluster"]
        split = assignments[fid]
        rep_id = info["member_ids"][0] if split in HOLDOUT_SPLITS else None
        fam_entries[fid] = {
            "split": split,
            "track": info["track"],
            "category": info["category"],
            "eligible_for_holdout": info["eligible_for_holdout"],
            "ineligibility_reasons": info["ineligibility_reasons"],
            "member_ids": info["member_ids"],
            "source_family_ids": info["source_family_ids"],
            "canonical_holdout_member_id": rep_id,
            "representative_sha256": (
                {v: design_a_row_sha256(views[rep_id][v]) for v in DESIGN_A_VIEWS} if rep_id else None
            ),
            **{k: fam[k] for k in ("prompt_hashes", "code_hashes", "context_hashes", "tests_hashes",
                                    "entrypoint_hashes", "decl_signatures")},
            "frozen_utc": now,
        }
        if rep_id:
            reps[split].append({"family_id": fid, "id": rep_id, **{v: views[rep_id][v] for v in DESIGN_A_VIEWS}})

    frozen["status"] = "populated_frozen"
    frozen["families_frozen"] = True
    frozen["families_frozen_utc"] = now
    frozen["split_counts"] = stats["split_counts"]
    frozen["stratum_counts"] = stats["stratum_counts"]
    frozen["population_report"] = {
        "input_ids": len(views),
        "input_rows": {"sft": len(sft_records), "rl": len(rl_records)},
        "rejected_public_eval": len(rejected_public),
        "rejected_prior_v3": len(rejected_v3),
        "clean_ids": len(clean_ids),
        "clean_view_sha256": {
            v: design_a_view_sha256([views[i][v] for i in clean_ids]) for v in DESIGN_A_VIEWS
        },
        "canonical_families": len(infos),
        "eligible_by_track": stats["eligible_by_track"],
        "ineligibility_reasons": dict(sorted(Counter(r for i in infos for r in i["ineligibility_reasons"]).items())),
        "split_track_counts": stats["split_track_counts"],
        "v3_reference_rows": v3_loaded,
        "holdout_members_suppressed": sum(
            len(i["member_ids"]) - 1 for i in infos if assignments[i["family_id"]] in HOLDOUT_SPLITS
        ),
        "rejected_public_samples": rejected_public[:25],
        "rejected_v3_samples": rejected_v3[:25],
    }
    frozen["families"] = fam_entries
    frozen["manifest_hash"] = compute_manifest_hash(frozen)
    verify_design_a_manifest(frozen, populated=True, expected_rules_hash=scaffold_manifest["rules_hash"])
    return frozen, reps


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Round 4 §1 split-manifest & overlap-audit CLI.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    init_p = sub.add_parser("init-scaffold", help="Generate frozen pre-synthesis split manifest scaffold.")
    init_p.add_argument("--out", type=Path, default=REPO / "configs/round4_split_manifest.json")
    init_p.add_argument("--eval-config", type=Path, default=REPO / "configs/round4_eval_config.json")
    init_p.add_argument("--dev-target", type=int, default=100)
    init_p.add_argument("--sealed-target", type=int, default=100)
    init_p.add_argument("--salt", type=str, default=DEFAULT_ASSIGNMENT_SALT)

    da_p = sub.add_parser("init-design-a-scaffold", help="Write the empty Design A rules scaffold.")
    da_p.add_argument("--out", type=Path, default=REPO / DESIGN_A_MANIFEST_PATH)
    dv_p = sub.add_parser("verify-design-a", help="Verify a Design A scaffold or populated manifest.")
    dv_p.add_argument("--manifest", type=Path, default=REPO / DESIGN_A_MANIFEST_PATH)

    aud_p = sub.add_parser("audit", help="Run fail-closed overlap and manifest integrity audit.")
    aud_p.add_argument("--manifest", type=Path, default=REPO / "configs/round4_split_manifest.json")
    aud_p.add_argument("--out-json", type=Path, default=REPO / "results/round4_s1_overlap_report.json")
    aud_p.add_argument("--out-md", type=Path, default=REPO / "results/round4_s1_overlap_report.md")
    aud_p.add_argument("--split", action="append", default=[], help="Optional bucket=path.jsonl pairs to audit.")

    args = ap.parse_args()

    if args.cmd == "init-scaffold":
        eval_hash = ""
        if args.eval_config.exists():
            cfg = json.loads(args.eval_config.read_text(encoding="utf-8"))
            eval_hash = str(cfg.get("config_hash") or "")
        manifest = create_scaffold_manifest(
            quotas={
                "private_dev_target": args.dev_target,
                "sealed_test_target": args.sealed_target,
            },
            salt=args.salt,
            eval_config_path=args.eval_config,
            eval_config_hash=eval_hash,
            require_files=True,
        )
        _write_json(args.out, manifest)
        print(f"Wrote Round 4 split manifest scaffold to {args.out} (hash={manifest['manifest_hash'][:16]})")

    elif args.cmd == "init-design-a-scaffold":
        if args.out.exists():
            raise SystemExit(f"Refusing to overwrite existing Design A manifest: {args.out}")
        manifest = create_design_a_scaffold(require_files=True)
        verify_design_a_manifest(manifest, populated=False, verify_reference_files=True)
        _write_json(args.out, manifest)
        print(f"Wrote Design A scaffold to {args.out} (rules={manifest['rules_hash'][:16]}, "
              f"manifest={manifest['manifest_hash'][:16]})")

    elif args.cmd == "verify-design-a":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        verify_design_a_manifest(manifest, verify_reference_files=True)
        print(f"Design A manifest VERIFIED: {args.manifest} (status={manifest['status']}, "
              f"rules={manifest['rules_hash'][:16]})")

    elif args.cmd == "audit":
        if not args.manifest.exists():
            raise FileNotFoundError(f"Manifest not found: {args.manifest}")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        splits: dict[str, list[dict[str, Any]]] = {}
        for spec in args.split:
            if "=" not in spec:
                raise SystemExit(f"Invalid --split value (expected bucket=path): {spec}")
            bname, bpath = spec.split("=", 1)
            splits[bname.strip()] = _load_jsonl_strict(Path(bpath.strip()), label=bname.strip())
        report = audit_round4_splits(
            manifest=manifest,
            splits=splits or None,
            require_files=True,
            fail_closed=True,
        )
        _write_json(args.out_json, report)
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(format_overlap_report_md(report), encoding="utf-8")
        print(f"Audit PASSED: wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
